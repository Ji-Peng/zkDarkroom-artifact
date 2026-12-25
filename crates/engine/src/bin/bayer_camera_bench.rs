//! Bayer camera benchmark: streaming limb commitment, outer blinding and ML-DSA-65 signature of
//! one 14-bit frame.
//!
//! The frame is generated (or read from a `.zkdb` file) before timing starts and stands for the
//! sensor's DMA buffer; the signer reads it row by row. Each repetition builds a fresh signer,
//! absorbs every row, finalizes `u_0` with the blinding expanded from a 64-byte seed, encodes the
//! capture message and signs it. The binary prints the median and range over `BENCH_REPS` runs
//! after one warm-up, per stage, and the heap high-water mark of a capture with the frame
//! excluded (a counting global allocator; the baseline is taken after the frame is allocated).
//!
//! Env: `CAM_MP` (12 or 30, default 12), `CAM_THREADS` (default 4), `BENCH_REPS` (default 5),
//! `CAM_LOWMEM` (`1` selects the low-memory chunk-major path with default `col_block=64` and
//! prints `path=lowmem` in the header line; default `0` uses the host's default path),
//! `CAM_COL_BLOCK` (witness columns per line-buffer block, default 64 on the chunk-major path
//! or 128 on the slot-major path), `CAM_ZKDB` (path of a
//! `.zkdb` frame of the profile's size instead of the synthetic frame), `CAM_ABSORB` (`rows`, the
//! default, feeds the signer one sensor row per call; `frame` hands it the whole frame buffer in
//! one call, so the slot-major path can split each column block inside its workers),
//! `CAM_REF=1` (also time the
//! frame-resident signer on the same limbs, laid out as a whole witness in memory, and check that it
//! returns the same `u_0`). `ZKD_NO_AES_CE=1` selects the portable AES path.
//!
//! On Linux the binary also prints the growth of the resident set during the captures
//! (`VmHWM` at the end minus `VmRSS` before the first capture) and the final `VmHWM`.
//! `ZKD_CAM_PROF=1` adds the kernel sub-stages (`A_0` expansion wall time; pixel transforms,
//! multiply-accumulate and flushes as worker time summed over the workers).
//!
//! `CAM_MICRO=1` instead times single operations of the camera kernels on one thread (L1-hot
//! inputs): `A_0` entry expansion (AES-128-CTR), CRT-NTT transform of 2 matrix entries,
//! 4-block pixel NTT, and the 4-chunk slot-major MAC, in ns per call.
//!
//! `CAM_MEMPROBE=1` instead measures the memory system with `CAM_THREADS` threads, each on its own
//! 16 MiB buffer: streaming and scattered store patterns (16-byte stores and full 64-byte lines,
//! plain and non-temporal), and sequential and strided line reads, in GB/s summed over the
//! threads. The scattered patterns model a buffer of 128 rows with a row stride of `MEMPROBE_S`
//! bytes (default 14912) that receives one 128-byte run per row and chunk.
//!
//! With arguments, the binary runs itself once per configuration, in order, with that
//! configuration's `KEY=VALUE` environment settings added, so switches that are read once per
//! process can be compared within one invocation. Configurations are separated by a `--`
//! argument (for example `CAM_MP=30 CAM_THREADS=1 -- CAM_MP=12`); an argument may also hold
//! several space-separated settings.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use zkd_engine::bayer::BayerCameraProfile;
use zkd_engine::bayer_signer::{
    BayerCaptureMeta, BayerKernelPath, BayerSignedMsg, BayerStreamSigner, CfaPhase,
};
use zkd_engine::ring::D;
use zkd_engine::{mldsa, signer};

struct CountingAlloc;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed)
                    + (new_size - layout.size());
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(d)
}

/// Current resident set / physical footprint in KiB (Linux and macOS; 0 elsewhere).
fn rss_kib() -> usize {
    zkd_engine::multihop::procmem::rss_kib()
}

/// High-water mark in KiB (Linux `VmHWM` or macOS `ledger_phys_footprint_peak`; 0 elsewhere).
fn hwm_kib() -> usize {
    zkd_engine::multihop::procmem::hwm_kib()
}

fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let configs: Vec<String> = args
        .split(|a| a == "--")
        .map(|c| c.join(" "))
        .filter(|c| !c.trim().is_empty())
        .collect();
    if !configs.is_empty() {
        let exe = std::env::current_exe().expect("current executable");
        for cfg in &configs {
            println!("## config: {cfg}");
            let mut cmd = std::process::Command::new(&exe);
            for kv in cfg.split_whitespace() {
                let (k, v) = kv.split_once('=').expect("configuration entries are KEY=VALUE");
                cmd.env(k, v);
            }
            let status = cmd.status().expect("run configuration");
            assert!(status.success(), "configuration `{cfg}` failed: {status}");
        }
        return;
    }
    if std::env::var_os("CAM_MICRO").is_some_and(|v| v == "1") {
        micro();
        return;
    }
    if std::env::var_os("CAM_MEMPROBE").is_some_and(|v| v == "1") {
        memprobe::run(env_usize("CAM_THREADS", 4), env_usize("MEMPROBE_S", 14912));
        return;
    }
    let mp = env_usize("CAM_MP", 12);
    let threads = env_usize("CAM_THREADS", 4);
    let reps = env_usize("BENCH_REPS", 5);
    let lowmem = match std::env::var("CAM_LOWMEM").ok().as_deref() {
        None | Some("0") => false,
        Some("1") => true,
        Some(v) => panic!("CAM_LOWMEM must be 0 or 1, not {v}"),
    };
    let path = if lowmem {
        BayerKernelPath::ChunkMajor
    } else {
        BayerKernelPath::default_for_host()
    };
    let col_block = env_usize("CAM_COL_BLOCK", path.default_col_block());
    let whole_frame = match std::env::var("CAM_ABSORB").ok().as_deref() {
        None | Some("rows") => false,
        Some("frame") => true,
        Some(v) => panic!("CAM_ABSORB must be rows or frame, not {v}"),
    };
    let profile = match mp {
        12 => BayerCameraProfile::bayer_12mp_zk(),
        30 => BayerCameraProfile::bayer_30mp_zk(),
        _ => panic!("CAM_MP must be 12 or 30"),
    };
    let (w, h) = (profile.width, profile.height);
    let mut frame = match std::env::var_os("CAM_ZKDB") {
        Some(path) => {
            let file = std::fs::File::open(path).expect("open CAM_ZKDB");
            zkd_bayer::BayerFrame::read(file).expect("read CAM_ZKDB")
        }
        None => {
            zkd_bayer::BayerFrame::synthetic(w as u32, h as u32, 0x5EED).expect("synthetic frame")
        }
    };
    assert_eq!(
        (frame.width as usize, frame.height as usize),
        (w, h),
        "frame size must match the profile"
    );
    let meta = BayerCaptureMeta {
        cfa: CfaPhase::from_u8(frame.cfa as u8).expect("CFA phase"),
        bits: frame.bits,
        black: frame.black,
        white: frame.white,
        as_shot_neutral: frame.as_shot_neutral,
        color_matrix: frame.color_matrix,
    };
    let (pk, sk) = mldsa::keypair_from_seed(&[0x3Du8; mldsa::SEED_BYTES]);
    let no_ce = std::env::var_os("ZKD_NO_AES_CE").is_some_and(|v| v == "1");
    let path_label = if lowmem {
        "lowmem"
    } else {
        match path {
            BayerKernelPath::SlotMajor => "slot-major",
            BayerKernelPath::ChunkMajor => "chunk-major",
        }
    };
    println!(
        "# bayer_camera_bench mp={mp} {w}x{h} m={} r={} kappa={} kappa2={} threads={threads} col_block={col_block} reps={reps} absorb={} aes_ce={} path={path_label}",
        profile.params.m,
        profile.params.r,
        profile.params.kappa,
        profile.params.kappa2,
        if whole_frame { "frame" } else { "rows" },
        if no_ce { "off" } else { "auto" }
    );
    println!(
        "# input frame (not counted): {} bytes; analytic signer memory: {} bytes",
        frame.data.len() * 2,
        BayerStreamSigner::working_memory_bytes_for(&profile, threads, col_block, path)
    );
    if zkd_engine::multihop::procmem::peak_mode() != "phase" {
        println!("# peak_mode={}", zkd_engine::multihop::procmem::peak_mode());
    }

    let names = [
        "split",
        "kernel",
        "outer",
        "blinding",
        "wipe",
        "commit",
        "mldsa_sign",
        "total",
    ];
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    let prof_names = [
        "k_expand",
        "k_ztrans_sum",
        "k_mac_sum",
        "k_flush_sum",
    ];
    let mut prof_cols: Vec<Vec<f64>> = vec![Vec::new(); prof_names.len()];
    // The frame in a 64-byte-aligned buffer, as a sensor DMA buffer would be.
    let n_samples = frame.data.len();
    let mut dma = vec![0u16; n_samples + 32];
    let skew = (64 - (dma.as_ptr() as usize) % 64) % 64 / 2;
    dma[skew..skew + n_samples].copy_from_slice(&frame.data);
    drop(std::mem::take(&mut frame.data));
    let samples = &dma[skew..skew + n_samples];
    // Restart the peak-RSS count on Linux (`clear_refs` value 5) so `VmHWM` below covers the
    // captures with one resident frame, not the transient copy above.
    zkd_engine::multihop::procmem::reset_peak();
    let mut heap_peak = 0usize;
    let mut last = None;
    let rss_before = rss_kib();
    for rep in 0..=reps {
        let blind_seed = [rep as u8 ^ 0xA5; 64];
        let base = CURRENT.load(Ordering::Relaxed);
        PEAK.store(base, Ordering::Relaxed);
        let t0 = Instant::now();
        let mut signer = BayerStreamSigner::with_path(&profile, threads, col_block, path);
        if whole_frame {
            signer.absorb(samples);
        } else {
            for row in samples.chunks(w) {
                signer.absorb(row);
            }
        }
        let (u0, times) = signer.finish_zk_with_seed_timed(&blind_seed);
        let t_commit = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let msg = BayerSignedMsg::new(&profile, meta.clone(), u0).expect("valid message");
        let sig = msg.sign(&sk);
        let t_sign = t1.elapsed().as_secs_f64();
        let t_total = t0.elapsed().as_secs_f64();
        heap_peak = heap_peak.max(PEAK.load(Ordering::Relaxed) - base);
        if rep > 0 {
            let row = [
                times.split.as_secs_f64(),
                times.kernel.as_secs_f64(),
                times.outer.as_secs_f64(),
                times.blinding.as_secs_f64(),
                times.wipe.as_secs_f64(),
                t_commit,
                t_sign,
                t_total,
            ];
            for (c, x) in cols.iter_mut().zip(row) {
                c.push(x);
            }
            let p = times.prof;
            let prow = [
                p.expand,
                p.ztrans_sum,
                p.mac_sum,
                p.flush_sum,
            ];
            for (c, x) in prof_cols.iter_mut().zip(prow) {
                c.push(x.as_secs_f64());
            }
        }
        last = Some((msg, sig));
    }
    let rss_growth = hwm_kib().saturating_sub(rss_before);
    let (msg, sig) = last.unwrap();
    assert!(msg.verify(&pk, &sig), "signature must verify");
    println!(
        "# u0 bytes={} msg bytes={} sig bytes={}",
        msg.u0.len() * 512,
        msg.to_bytes().len(),
        sig.0.len()
    );
    println!("# heap high-water per capture (frame excluded): {heap_peak} bytes");
    println!("# resident set growth during the captures: {rss_growth} KiB");
    println!("# VmHWM at the end: {} KiB", hwm_kib());
    println!("stage,threads,median_s,min_s,max_s");
    for (name, c) in names.iter().zip(cols) {
        let (med, mn, mx) = stats(c);
        println!("{name},{threads},{med:.4},{mn:.4},{mx:.4}");
    }
    if prof_cols[0].iter().any(|&x| x > 0.0) {
        for (name, c) in prof_names.iter().zip(prof_cols) {
            let (med, mn, mx) = stats(c);
            println!("{name},{threads},{med:.4},{mn:.4},{mx:.4}");
        }
    }

    if std::env::var_os("CAM_REF").is_some_and(|v| v == "1") {
        // Whole witness in memory, chunk-major, for the frame-resident signer.
        let p = &profile.params;
        let mut flat = vec![0u8; p.m * p.r * D];
        for (s, &b) in samples.iter().enumerate() {
            let (lo, hi) = zkd_engine::bayer::split_sample(b);
            for (h, limb) in [lo, hi].into_iter().enumerate() {
                let l = 2 * s + h;
                let (i, c) = profile.layout.witness_position(l / D, p.r);
                flat[(i * p.m + c) * D + l % D] = limb;
            }
        }
        let seed = [reps as u8 ^ 0xA5; 64];
        let mut ts = Vec::new();
        for rep in 0..=reps {
            let t = Instant::now();
            let u = signer::commit_frame_fast_zk_with_seed(
                &flat,
                p,
                &profile.seed_b_blind,
                &seed,
                threads,
            );
            if rep > 0 {
                ts.push(t.elapsed().as_secs_f64());
            }
            assert!(u == msg.u0, "frame-resident signer must give the same u_0");
        }
        let (med, mn, mx) = stats(ts);
        println!("frame_resident_ref,{threads},{med:.4},{mn:.4},{mx:.4}");
    }
}

/// Median ns per call of `f` over 5 runs of `n` calls each, after one warm-up run.
fn time_ns(n: usize, mut f: impl FnMut(usize)) -> f64 {
    let mut v = Vec::new();
    for rep in 0..6 {
        let t = Instant::now();
        for i in 0..n {
            f(i);
        }
        if rep > 0 {
            v.push(t.elapsed().as_secs_f64() * 1e9 / n as f64);
        }
    }
    stats(v).0
}

fn micro() {
    use zkd_engine::mac16::crt2::{
        forward_4x_u8_into_crt2, mac_slab_crt2_acc, Crt2AccGroup, Crt2BlockA, Crt2Z, Crt2ZSlabs,
        SharedCrt2SlabA, CRT2_SLAB_COLS,
    };
    use zkd_engine::prg::Aes128Key;
    let key = Aes128Key::from_seed(0x1234_5678);
    let e = time_ns(20_000, |i| {
        std::hint::black_box(key.expand_ring_elt(i % 12, i));
    });
    println!("micro,expand_ring_elt,{e:.0}");
    let a0 = key.expand_ring_elt(0, 0);
    let a1 = key.expand_ring_elt(0, 1);
    let mut blk = Crt2BlockA::new(12, 64);
    let t = time_ns(20_000, |i| {
        blk.set_2cols(i % 12, 2 * (i % 32), &a0, &a1);
    });
    println!("micro,set_2cols,{t:.0}");
    let px: Vec<u8> = (0..4 * D).map(|i| (i * 37 % 128) as u8).collect();
    let mut z = Crt2Z::new(64);
    let f = time_ns(50_000, |i| {
        let c = 4 * (i % 16);
        forward_4x_u8_into_crt2(&px[..D], &px[D..2 * D], &px[2 * D..3 * D], &px[3 * D..], &mut z, c);
    });
    println!("micro,forward_4x_u8,{f:.0}");
    // L1-resident slot-major MAC: 8 chunks, one 32-column slab, all 128 slots.
    let (tc, cols) = (8usize, CRT2_SLAB_COLS);
    let a = SharedCrt2SlabA::new(12, cols, CRT2_SLAB_COLS);
    for c in 0..cols {
        for row in 0..12 {
            // SAFETY: single-threaded fill before any read.
            unsafe { a.set_disjoint_col(row, c, &key.expand_ring_elt(row, c)) };
        }
    }
    let mut zs = Crt2ZSlabs::new(tc, cols, CRT2_SLAB_COLS);
    let mut tmp = Crt2Z::new(cols);
    for ci in 0..tc {
        for q in 0..cols / 4 {
            forward_4x_u8_into_crt2(&px[..D], &px[D..2 * D], &px[2 * D..3 * D], &px[3 * D..], &mut tmp, 4 * q);
        }
        zs.copy_from_tmp(0, ci, 0, cols, &tmp);
    }
    let mut acc = Crt2AccGroup::new(12, tc);
    // SAFETY: all writers finished above.
    let a_ro = unsafe { a.as_ref_ro() };
    let m = time_ns(200, |_| mac_slab_crt2_acc(a_ro, &zs, cols, &mut acc, 0, tc));
    let smlal = (tc * cols * 12 * 128) as f64;
    println!("micro,mac_slab_l1_per_smlal_ns,{:.3}", m / smlal);
    // Flush of one chunk's accumulators (12 rows: reduce, 4 inverse NTTs, CRT per row).
    let mut acc1 = zkd_engine::mac16::crt2::Crt2Acc::new(12);
    let mut dst = vec![[zkd_engine::field::F::ZERO; D]; 12];
    let fl = time_ns(2_000, |_| acc1.flush_into(&mut dst));
    println!("micro,flush_chunk_kappa12,{fl:.0}");
}

/// Store and load pattern probe (see the module documentation).
mod memprobe {
    use std::sync::Barrier;
    use std::time::Instant;

    const BUF: usize = 16 << 20;
    const ROWS: usize = 128;
    const RUN: usize = 128;

    #[derive(Clone, Copy, Debug)]
    enum Pat {
        /// Sequential full lines, plain stores.
        SeqLine,
        /// Sequential full lines, non-temporal store pairs.
        SeqLineNt,
        /// Sequential 16-byte stores, one line after the other.
        SeqQ16,
        /// Per chunk: for each 16-byte quad of the run, one store to every row (row stride `S`).
        ScatterQ16,
        /// Per chunk: for each line of the run, one full line to every row.
        ScatterLine,
        /// Per chunk: the whole run of every row, row after row.
        ScatterRun,
        /// As `ScatterQ16` with the 128 rows packed at a stride of one run (one 16 KiB region per
        /// chunk).
        PackedQ16,
        /// As `ScatterLine` with each line written by four consecutive 16-byte stores.
        ScatterQ16x4,
        /// As `ScatterLine` with each line copied from an L1-resident 8 KiB source (load, store).
        CopyLine,
        /// As `ScatterRun` with each run copied from an L1-resident 16 KiB source.
        CopyRun,
        /// Sequential full-line loads.
        SeqRead,
        /// For each row: the run of every chunk, chunks one packed region apart (plus one line).
        StridedRead,
        /// For each row: the run of every chunk, rows `S` apart (current read pattern).
        RowRead,
    }

    #[inline(always)]
    unsafe fn st_line(p: *mut u8) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("stp q0, q1, [{0}]", "stp q2, q3, [{0}, #32]", in(reg) p,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, options(nostack));
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            core::ptr::write_volatile(p as *mut [u64; 8], [0; 8])
        };
    }

    #[inline(always)]
    unsafe fn st_line_nt(p: *mut u8) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("stnp q0, q1, [{0}]", "stnp q2, q3, [{0}, #32]", in(reg) p,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, options(nostack));
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            st_line(p)
        };
    }

    #[inline(always)]
    unsafe fn st_q(p: *mut u8) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("str q0, [{0}]", in(reg) p, out("v0") _, options(nostack));
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            core::ptr::write_volatile(p as *mut [u64; 2], [0; 2])
        };
    }

    #[inline(always)]
    unsafe fn ld_line(p: *const u8) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("ldp q0, q1, [{0}]", "ldp q2, q3, [{0}, #32]", in(reg) p,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, options(nostack, readonly));
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            core::hint::black_box(core::ptr::read_volatile(p as *const [u64; 8]));
        }
    }

    /// Bytes moved by one pass of `pat` over the buffer at base `b`.
    unsafe fn pass(pat: Pat, b: *mut u8, s: usize, hot: &[u8]) -> usize {
        let packed = ROWS * RUN + 64;
        let pchunks = BUF / packed;
        unsafe {
            match pat {
                Pat::SeqLine | Pat::SeqLineNt | Pat::SeqRead => {
                    let mut o = 0;
                    while o < BUF {
                        match pat {
                            Pat::SeqLine => st_line(b.add(o)),
                            Pat::SeqLineNt => st_line_nt(b.add(o)),
                            _ => ld_line(b.add(o)),
                        }
                        o += 64;
                    }
                    BUF
                }
                Pat::SeqQ16 => {
                    let mut o = 0;
                    while o < BUF {
                        st_q(b.add(o));
                        o += 16;
                    }
                    BUF
                }
                Pat::ScatterQ16
                | Pat::ScatterLine
                | Pat::ScatterRun
                | Pat::RowRead
                | Pat::ScatterQ16x4
                | Pat::CopyLine
                | Pat::CopyRun => {
                    let src = hot.as_ptr();
                    let s = s.clamp(RUN, BUF / ROWS);
                    let n = s / RUN;
                    let blocks = BUF / (ROWS * s);
                    for blk in 0..blocks {
                        let b = b.add(blk * ROWS * s);
                        if let Pat::RowRead = pat {
                            for r in 0..ROWS {
                                let mut o = 0;
                                while o < n * RUN {
                                    ld_line(b.add(r * s + o));
                                    o += 64;
                                }
                            }
                            continue;
                        }
                        for c in 0..n {
                            let base = c * RUN;
                            match pat {
                                Pat::ScatterQ16 => {
                                    for q in 0..RUN / 16 {
                                        for r in 0..ROWS {
                                            st_q(b.add(r * s + base + 16 * q));
                                        }
                                    }
                                }
                                Pat::ScatterQ16x4 => {
                                    for l in 0..RUN / 64 {
                                        for r in 0..ROWS {
                                            let p = b.add(r * s + base + 64 * l);
                                            st_q(p);
                                            st_q(p.add(16));
                                            st_q(p.add(32));
                                            st_q(p.add(48));
                                        }
                                    }
                                }
                                Pat::CopyLine => {
                                    for l in 0..RUN / 64 {
                                        for r in 0..ROWS {
                                            ld_line(src.add(64 * r));
                                            st_line(b.add(r * s + base + 64 * l));
                                        }
                                    }
                                }
                                Pat::CopyRun => {
                                    for r in 0..ROWS {
                                        for l in 0..RUN / 64 {
                                            ld_line(src.add(RUN * r + 64 * l));
                                            st_line(b.add(r * s + base + 64 * l));
                                        }
                                    }
                                }
                                Pat::ScatterLine => {
                                    for l in 0..RUN / 64 {
                                        for r in 0..ROWS {
                                            st_line(b.add(r * s + base + 64 * l));
                                        }
                                    }
                                }
                                _ => {
                                    for r in 0..ROWS {
                                        for l in 0..RUN / 64 {
                                            st_line(b.add(r * s + base + 64 * l));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    blocks * ROWS * n * RUN
                }
                Pat::PackedQ16 => {
                    for c in 0..pchunks {
                        for q in 0..RUN / 16 {
                            for r in 0..ROWS {
                                st_q(b.add(c * packed + r * RUN + 16 * q));
                            }
                        }
                    }
                    pchunks * ROWS * RUN
                }
                Pat::StridedRead => {
                    for r in 0..ROWS {
                        for c in 0..pchunks {
                            ld_line(b.add(c * packed + r * RUN));
                            ld_line(b.add(c * packed + r * RUN + 64));
                        }
                    }
                    pchunks * ROWS * RUN
                }
            }
        }
    }

    struct Ptr(*mut u8);
    // SAFETY: each thread uses only its own buffer.
    unsafe impl Send for Ptr {}
    // SAFETY: as above.
    unsafe impl Sync for Ptr {}

    pub fn run(threads: usize, s: usize) {
        let pats = [
            Pat::SeqLine,
            Pat::SeqLineNt,
            Pat::SeqQ16,
            Pat::ScatterQ16,
            Pat::ScatterLine,
            Pat::ScatterRun,
            Pat::PackedQ16,
            Pat::ScatterQ16x4,
            Pat::CopyLine,
            Pat::CopyRun,
            Pat::SeqRead,
            Pat::StridedRead,
            Pat::RowRead,
        ];
        let bufs: Vec<Vec<u8>> = (0..threads).map(|_| vec![1u8; BUF + 4096]).collect();
        let ptrs: Vec<Ptr> = bufs
            .iter()
            .map(|v| {
                let p = v.as_ptr() as usize;
                Ptr(((p + 4095) & !4095) as *mut u8)
            })
            .collect();
        println!("# memprobe threads={threads} row_stride={s} buf={BUF}");
        for pat in pats {
            let mut rates = Vec::new();
            for rep in 0..4 {
                let bar = Barrier::new(threads);
                let t = Instant::now();
                let bytes: usize = std::thread::scope(|sc| {
                    let hs: Vec<_> = ptrs
                        .iter()
                        .map(|p| {
                            let bar = &bar;
                            sc.spawn(move || {
                                bar.wait();
                                // SAFETY: every pattern stays inside the thread's 16 MiB buffer.
                                let hot = vec![3u8; ROWS * RUN];
                                unsafe { pass(pat, p.0, s, &hot) }
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).sum()
                });
                let dt = t.elapsed().as_secs_f64();
                if rep > 0 {
                    rates.push(bytes as f64 / dt / 1e9);
                }
            }
            rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("memprobe,{pat:?},{threads},{s},{:.3}", rates[rates.len() / 2]);
        }
        drop(bufs);
    }
}
