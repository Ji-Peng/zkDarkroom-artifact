//! Dudect-style fixed-vs-random statistical timing evaluation for the camera commitment kernels.
//!
//! Tests whether execution time of the camera commitment path depends on secret sensor samples
//! or secret outer blinding seeds using Reparaz-Balasch-Verbauwhede (dudect) methodology:
//!   - Two input classes: Class 0 (fixed extreme input, all-zero frame and all-zero blinding seed)
//!     versus Class 1 (fresh uniformly random 14-bit ADC words and random 64-byte blinding seed).
//!   - Randomly interleaved class schedule (50/50 balanced per run) so frequency scaling and
//!     thermal drift affect both classes symmetrically.
//!   - Welch's t-test evaluated on the uncropped sample set and across 100 dudect upper-tail
//!     percentile crops (`p_i = 1 - 0.5^(10*i/100)`), reporting `max |t|`. A value `max |t| < 4.5`
//!     indicates no timing leak detected.
//!
//! Scope note: This harness covers the camera commitment pipeline (limb splitting, 2-prime
//! CRT-NTT inner commitment on both chunk-major and slot-major paths, outer `B_0` folding,
//! outer blinding expansion `sample_cam_blinding`, and outer blinding accumulation).
//! ML-DSA-65 signing (`BayerSignedMsg::sign`) uses Fiat-Shamir with aborts (rejection sampling)
//! over a public commitment message and is intentionally out of scope here; the vendored
//! ML-DSA-65 implementation's own constant-time guarantees apply to secret-key operations.

use std::error::Error;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use zkd_engine::bayer::{
    layout_for_entries, BayerCameraProfile, BayerCameraProfileId, BayerLimbLayout, SAMPLE_MAX,
};
use zkd_engine::bayer_signer::{split_samples, BayerKernelPath, BayerStreamSigner};
use zkd_engine::field::F;
use zkd_engine::greyhound;
use zkd_engine::mac16::crt2::{
    forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_block_crt2_acc, mac_slab_crt2_acc_ext,
    Crt2Acc, Crt2AccGroup, Crt2BlockA, Crt2Z, Crt2ZSlabs, SharedCrt2SlabA, CRT2_SLAB_COLS,
};
use zkd_engine::prg::Aes128Key;
use zkd_engine::ring::D;
use zkd_engine::zk;

const DEFAULT_SAMPLES: usize = 100_000;
const DUDECT_THRESHOLD: f64 = 4.5;
const NUM_PERCENTILES: usize = 100;

/// Fast SplitMix64 PRNG for class scheduling and non-timed random test vector generation.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn fill_samples(&mut self, dst: &mut [u16]) {
        for s in dst.iter_mut() {
            *s = (self.next_u64() as u16) & SAMPLE_MAX;
        }
    }

    fn fill_limbs(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            *b = (self.next_u64() as u8) & 0x7f;
        }
    }

    fn fill_seed(&mut self, dst: &mut [u8; zk::SECRET_SEED_BYTES]) {
        for chunk in dst.as_chunks_mut::<8>().0 {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes());
        }
    }
}

/// High-resolution monotonic hardware counter read with full memory and execution barriers.
#[inline(always)]
fn read_ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_mfence();
        core::arch::x86_64::_mm_lfence();
        let t = core::arch::x86_64::_rdtsc();
        core::arch::x86_64::_mm_lfence();
        t
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let t: u64;
        core::arch::asm!(
            "dsb sy",
            "isb",
            "mrs {0}, cntvct_el0",
            "isb",
            out(reg) t,
            options(nomem, nostack, preserves_flags),
        );
        t
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        let o = ORIGIN.get_or_init(Instant::now);
        o.elapsed().as_nanos() as u64
    }
}

/// Branchlessly select between `fixed` (`class == 0`) and `rand` (`class == 1`) into `dst`,
/// ensuring identical pre-measurement instruction trace, store-buffer state, and cache address.
#[inline(never)]
fn select_u16_buf(class: u8, fixed: &[u16], rand: &[u16], dst: &mut [u16]) {
    let mask = 0u16.wrapping_sub(u16::from(class));
    for ((d, &f), &r) in dst.iter_mut().zip(fixed).zip(rand) {
        *d = (f & !mask) | (r & mask);
    }
}

#[inline(never)]
fn select_u8_buf(class: u8, fixed: &[u8], rand: &[u8], dst: &mut [u8]) {
    let mask = 0u8.wrapping_sub(class);
    for ((d, &f), &r) in dst.iter_mut().zip(fixed).zip(rand) {
        *d = (f & !mask) | (r & mask);
    }
}

fn arch_name() -> &'static str {
    std::env::consts::ARCH
}

/// Construct a small `BayerCameraProfile` using the production commitment ranks
/// (`kappa = 12`, `kappa2 = 5`) for an arbitrary even frame size `(width, height)`.
fn small_camera_profile(width: usize, height: usize) -> BayerCameraProfile {
    let (m, r) = layout_for_entries(2 * width * height);
    let params = greyhound::Params {
        kappa: 12,
        kappa2: 5,
        m,
        r,
        seed_a: 0x0123_4567_89ab_cdef,
        seed_b: 0xfedc_ba98_7654_3210,
        beta_sq: 0,
        linf_cap: 0,
    };
    BayerCameraProfile {
        id: BayerCameraProfileId::DerivedZk,
        width,
        height,
        layout: BayerLimbLayout::ColumnMajorLoHi,
        cam_seed: [0x42; 32],
        params,
        split_base_v: 1024,
        seed_b_blind: [0x7a; 32],
        digest: [0x19; 32],
    }
}

#[derive(Clone, Debug)]
struct DudectSummary {
    kernel: &'static str,
    n_samples: usize,
    n0: usize,
    n1: usize,
    mean0_ticks: f64,
    mean1_ticks: f64,
    t_uncropped: f64,
    max_abs_t: f64,
    verdict: &'static str,
}

/// Welch's two-sample t-statistic over `(c0, c1)` keeping entries `<= max_val` (if `Some`).
fn welch_t_cropped(c0: &[u64], c1: &[u64], max_val: Option<u64>) -> Option<f64> {
    let mut n0 = 0usize;
    let mut mean0 = 0.0_f64;
    let mut m2_0 = 0.0_f64;
    for &x in c0 {
        if max_val.is_some_and(|cap| x > cap) {
            continue;
        }
        n0 += 1;
        let xf = x as f64;
        let d = xf - mean0;
        mean0 += d / (n0 as f64);
        m2_0 += d * (xf - mean0);
    }

    let mut n1 = 0usize;
    let mut mean1 = 0.0_f64;
    let mut m2_1 = 0.0_f64;
    for &x in c1 {
        if max_val.is_some_and(|cap| x > cap) {
            continue;
        }
        n1 += 1;
        let xf = x as f64;
        let d = xf - mean1;
        mean1 += d / (n1 as f64);
        m2_1 += d * (xf - mean1);
    }

    if n0 < 100 || n1 < 100 {
        return None;
    }
    let var0 = m2_0 / ((n0 - 1) as f64);
    let var1 = m2_1 / ((n1 - 1) as f64);
    let denom = (var0 / (n0 as f64) + var1 / (n1 as f64)).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return Some(0.0);
    }
    Some((mean0 - mean1) / denom)
}

/// Evaluate dudect Welch t-statistics across uncropped data and 100 exponential upper percentiles.
fn analyze_dudect(kernel: &'static str, c0: &[u64], c1: &[u64]) -> DudectSummary {
    let n0 = c0.len();
    let n1 = c1.len();
    let mean0_ticks = c0.iter().map(|&x| x as f64).sum::<f64>() / (n0.max(1) as f64);
    let mean1_ticks = c1.iter().map(|&x| x as f64).sum::<f64>() / (n1.max(1) as f64);

    let mut pooled = Vec::with_capacity(n0 + n1);
    pooled.extend_from_slice(c0);
    pooled.extend_from_slice(c1);
    pooled.sort_unstable();

    let t_uncropped = welch_t_cropped(c0, c1, None).unwrap_or(0.0);
    let mut max_abs_t = t_uncropped.abs();

    let total = pooled.len();
    if total >= 200 {
        for i in 1..=NUM_PERCENTILES {
            let p = 1.0 - 0.5_f64.powf(10.0 * (i as f64) / (NUM_PERCENTILES as f64));
            let idx = ((p * (total as f64)) as usize).min(total - 1);
            let cutoff = pooled[idx];
            if let Some(t) = welch_t_cropped(c0, c1, Some(cutoff)) {
                let at = t.abs();
                if at > max_abs_t {
                    max_abs_t = at;
                }
            }
        }
    }

    let verdict = if max_abs_t < DUDECT_THRESHOLD {
        "PASS"
    } else {
        "FAIL"
    };

    DudectSummary {
        kernel,
        n_samples: n0 + n1,
        n0,
        n1,
        mean0_ticks,
        mean1_ticks,
        t_uncropped,
        max_abs_t,
        verdict,
    }
}

/// Build a balanced randomly-interleaved class schedule of length `n_samples`.
fn make_schedule(n_samples: usize, rng: &mut Rng) -> Vec<u8> {
    let mut sched = vec![0u8; n_samples];
    for slot in sched.iter_mut().skip(n_samples / 2) {
        *slot = 1;
    }
    for i in (1..n_samples).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        sched.swap(i, j);
    }
    sched
}

fn bench_limb_split(n_samples: usize, frame_samples: usize, rng: &mut Rng) -> DudectSummary {
    let fixed_in = vec![0u16; frame_samples];
    let mut rand_in = vec![0u16; frame_samples];
    let mut work_in = vec![0u16; frame_samples];
    let mut out = vec![0u8; 2 * frame_samples];
    // Batch repeated calls when the frame is small so each window clears coarse ARM timers.
    let repeats = (4096 / frame_samples.max(1)).clamp(1, 32);

    let warmup = (n_samples / 100).clamp(100, 1000);
    for _ in 0..warmup {
        rng.fill_samples(&mut rand_in);
        select_u16_buf(1, &fixed_in, &rand_in, &mut work_in);
        split_samples(black_box(&work_in), black_box(&mut out));
    }

    let sched = make_schedule(n_samples, rng);
    let mut c0 = Vec::with_capacity(n_samples / 2 + 1);
    let mut c1 = Vec::with_capacity(n_samples / 2 + 1);

    for class in sched {
        rng.fill_samples(&mut rand_in);
        select_u16_buf(class, &fixed_in, &rand_in, &mut work_in);
        let t0 = read_ticks();
        for _ in 0..repeats {
            split_samples(black_box(&work_in), black_box(&mut out));
        }
        let dt = read_ticks().wrapping_sub(t0);
        black_box(out[0]);
        if class == 0 {
            c0.push(dt);
        } else {
            c1.push(dt);
        }
    }
    analyze_dudect("limb_split", &c0, &c1)
}

fn bench_crt_inner(n_samples: usize, profile: &BayerCameraProfile, rng: &mut Rng) -> DudectSummary {
    let p = &profile.params;
    let n_cols = p.m.clamp(4, 16);
    let key_a = Aes128Key::from_seed(p.seed_a);
    let mut a_blk = Crt2BlockA::new(p.kappa, n_cols);
    for row in 0..p.kappa {
        for col in 0..n_cols {
            let a = key_a.expand_ring_elt(row, col);
            a_blk.set(row, col, &a);
        }
    }
    let fixed_limbs = vec![0u8; n_cols * D];
    let mut rand_limbs = vec![0u8; n_cols * D];
    let mut work_limbs = vec![0u8; n_cols * D];
    let mut z = Crt2Z::new(n_cols);
    let mut acc = Crt2Acc::new(p.kappa);
    let mut dst = vec![[F::ZERO; D]; p.kappa];

    let mut run_once = |limbs: &[u8]| {
        let quads = n_cols / 4;
        for q in 0..quads {
            let j = 4 * q;
            forward_4x_u8_into_crt2(
                &limbs[j * D..(j + 1) * D],
                &limbs[(j + 1) * D..(j + 2) * D],
                &limbs[(j + 2) * D..(j + 3) * D],
                &limbs[(j + 3) * D..(j + 4) * D],
                &mut z,
                j,
            );
        }
        for j in 4 * quads..n_cols {
            forward_u8_into_crt2(&limbs[j * D..(j + 1) * D], &mut z, j);
        }
        mac_block_crt2_acc(&a_blk, &z, n_cols, &mut acc);
        acc.flush_into(&mut dst);
        black_box(dst[0][0]);
    };

    let warmup = (n_samples / 100).clamp(100, 1000);
    for _ in 0..warmup {
        rng.fill_limbs(&mut rand_limbs);
        select_u8_buf(1, &fixed_limbs, &rand_limbs, &mut work_limbs);
        run_once(&work_limbs);
    }

    let sched = make_schedule(n_samples, rng);
    let mut c0 = Vec::with_capacity(n_samples / 2 + 1);
    let mut c1 = Vec::with_capacity(n_samples / 2 + 1);

    for class in sched {
        rng.fill_limbs(&mut rand_limbs);
        select_u8_buf(class, &fixed_limbs, &rand_limbs, &mut work_limbs);
        let t0 = read_ticks();
        run_once(black_box(&work_limbs));
        let dt = read_ticks().wrapping_sub(t0);
        if class == 0 {
            c0.push(dt);
        } else {
            c1.push(dt);
        }
    }
    analyze_dudect("crt_inner", &c0, &c1)
}

fn bench_crt_slot_major(
    n_samples: usize,
    profile: &BayerCameraProfile,
    rng: &mut Rng,
) -> DudectSummary {
    let p = &profile.params;
    let n_cols = p.m.clamp(4, CRT2_SLAB_COLS);
    let tc = p.r.clamp(1, 4);
    let key_a = Aes128Key::from_seed(p.seed_a);
    let a_slab = SharedCrt2SlabA::new(p.kappa, n_cols, n_cols);
    for row in 0..p.kappa {
        for col in 0..n_cols {
            let a = key_a.expand_ring_elt(row, col);
            // SAFETY: single-threaded initialization before any read.
            unsafe { a_slab.set_disjoint_col(row, col, &a) };
        }
    }
    // SAFETY: all writes completed above.
    let a_ro = unsafe { a_slab.as_ref_ro() };

    let fixed_limbs = vec![0u8; tc * n_cols * D];
    let mut rand_limbs = vec![0u8; tc * n_cols * D];
    let mut work_limbs = vec![0u8; tc * n_cols * D];
    let mut z_slabs = Crt2ZSlabs::new(tc, n_cols, n_cols);
    let mut z_tmp = Crt2Z::new(n_cols);
    let mut acc_grp = Crt2AccGroup::new(p.kappa, tc);
    let mut dst = vec![[F::ZERO; D]; p.kappa];

    let mut run_once = |limbs: &[u8]| {
        let quads = n_cols / 4;
        for ci in 0..tc {
            let base = ci * n_cols * D;
            for q in 0..quads {
                let j = 4 * q;
                forward_4x_u8_into_crt2(
                    &limbs[base + j * D..base + (j + 1) * D],
                    &limbs[base + (j + 1) * D..base + (j + 2) * D],
                    &limbs[base + (j + 2) * D..base + (j + 3) * D],
                    &limbs[base + (j + 3) * D..base + (j + 4) * D],
                    &mut z_tmp,
                    j,
                );
            }
            for j in 4 * quads..n_cols {
                forward_u8_into_crt2(&limbs[base + j * D..base + (j + 1) * D], &mut z_tmp, j);
            }
            z_slabs.copy_from_tmp(0, ci, 0, n_cols, &z_tmp);
        }
        mac_slab_crt2_acc_ext(a_ro, &z_slabs, n_cols, &mut acc_grp, 0, tc, false);
        for ci in 0..tc {
            acc_grp.flush_chunk_into(ci, &mut dst);
        }
        black_box(dst[0][0]);
    };

    let warmup = (n_samples / 100).clamp(100, 1000);
    for _ in 0..warmup {
        rng.fill_limbs(&mut rand_limbs);
        select_u8_buf(1, &fixed_limbs, &rand_limbs, &mut work_limbs);
        run_once(&work_limbs);
    }

    let sched = make_schedule(n_samples, rng);
    let mut c0 = Vec::with_capacity(n_samples / 2 + 1);
    let mut c1 = Vec::with_capacity(n_samples / 2 + 1);

    for class in sched {
        rng.fill_limbs(&mut rand_limbs);
        select_u8_buf(class, &fixed_limbs, &rand_limbs, &mut work_limbs);
        let t0 = read_ticks();
        run_once(black_box(&work_limbs));
        let dt = read_ticks().wrapping_sub(t0);
        if class == 0 {
            c0.push(dt);
        } else {
            c1.push(dt);
        }
    }
    analyze_dudect("crt_slot_major", &c0, &c1)
}

fn bench_mask_expand(n_samples: usize, kappa2: usize, rng: &mut Rng) -> DudectSummary {
    let cols = zk::cam_blind_cols(kappa2);
    let fixed_seed = [0u8; zk::SECRET_SEED_BYTES];
    let mut rand_seed = [0u8; zk::SECRET_SEED_BYTES];
    let mut work_seed = [0u8; zk::SECRET_SEED_BYTES];

    let warmup = (n_samples / 100).clamp(100, 1000);
    for _ in 0..warmup {
        rng.fill_seed(&mut rand_seed);
        select_u8_buf(1, &fixed_seed, &rand_seed, &mut work_seed);
        let r = zk::sample_cam_blinding(black_box(&work_seed), cols);
        black_box(r[0][0]);
    }

    let sched = make_schedule(n_samples, rng);
    let mut c0 = Vec::with_capacity(n_samples / 2 + 1);
    let mut c1 = Vec::with_capacity(n_samples / 2 + 1);

    for class in sched {
        rng.fill_seed(&mut rand_seed);
        select_u8_buf(class, &fixed_seed, &rand_seed, &mut work_seed);
        let t0 = read_ticks();
        let r = zk::sample_cam_blinding(black_box(&work_seed), cols);
        let dt = read_ticks().wrapping_sub(t0);
        black_box(r[0][0]);
        if class == 0 {
            c0.push(dt);
        } else {
            c1.push(dt);
        }
    }
    analyze_dudect("mask_expand", &c0, &c1)
}

fn bench_full_commit(
    n_samples: usize,
    profile: &BayerCameraProfile,
    rng: &mut Rng,
) -> DudectSummary {
    let n_pix = profile.n_samples();
    let fixed_frame = vec![0u16; n_pix];
    let fixed_seed = [0u8; zk::SECRET_SEED_BYTES];
    let mut rand_frame = vec![0u16; n_pix];
    let mut rand_seed = [0u8; zk::SECRET_SEED_BYTES];
    let mut work_frame = vec![0u16; n_pix];
    let mut work_seed = [0u8; zk::SECRET_SEED_BYTES];
    let path = BayerKernelPath::default_for_host();
    let col_block = path.default_col_block().min(profile.params.m);

    let warmup = (n_samples / 100).clamp(50, 500);
    for _ in 0..warmup {
        rng.fill_samples(&mut rand_frame);
        rng.fill_seed(&mut rand_seed);
        select_u16_buf(1, &fixed_frame, &rand_frame, &mut work_frame);
        select_u8_buf(1, &fixed_seed, &rand_seed, &mut work_seed);
        let mut signer = BayerStreamSigner::with_path(profile, 1, col_block, path);
        signer.absorb(&work_frame);
        let u0 = signer.finish_zk_with_seed(&work_seed);
        black_box(u0[0].0[0]);
    }

    let sched = make_schedule(n_samples, rng);
    let mut c0 = Vec::with_capacity(n_samples / 2 + 1);
    let mut c1 = Vec::with_capacity(n_samples / 2 + 1);

    for class in sched {
        rng.fill_samples(&mut rand_frame);
        rng.fill_seed(&mut rand_seed);
        select_u16_buf(class, &fixed_frame, &rand_frame, &mut work_frame);
        select_u8_buf(class, &fixed_seed, &rand_seed, &mut work_seed);
        let t0 = read_ticks();
        let mut signer = BayerStreamSigner::with_path(profile, 1, col_block, path);
        signer.absorb(black_box(&work_frame));
        let u0 = signer.finish_zk_with_seed(black_box(&work_seed));
        let dt = read_ticks().wrapping_sub(t0);
        black_box(u0[0].0[0]);
        if class == 0 {
            c0.push(dt);
        } else {
            c1.push(dt);
        }
    }
    analyze_dudect("full_commit", &c0, &c1)
}

fn usage() -> ! {
    eprintln!(
        "Usage: eval_ct_camera [--samples N] [--width W] [--height H] \
         [--kernels all|limb_split,crt_inner,crt_slot_major,mask_expand,full_commit] \
         [--csv <path>] [--seed <u64>]"
    );
    std::process::exit(2);
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut samples = DEFAULT_SAMPLES;
    let mut width = 16usize;
    let mut height = 16usize;
    let mut kernels_arg = "all".to_string();
    let mut csv_path: Option<PathBuf> = None;
    let mut seed = 0x2026_1127_cafe_babe_u64;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--samples" => samples = args.next().ok_or("--samples requires N")?.parse()?,
            "--width" => width = args.next().ok_or("--width requires W")?.parse()?,
            "--height" => height = args.next().ok_or("--height requires H")?.parse()?,
            "--kernels" => {
                kernels_arg = args.next().ok_or("--kernels requires a list")?;
            }
            "--csv" => csv_path = Some(PathBuf::from(args.next().ok_or("--csv requires a path")?)),
            "--seed" => seed = args.next().ok_or("--seed requires u64")?.parse()?,
            "-h" | "--help" => usage(),
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    if samples < 400 {
        return Err("--samples must be at least 400".into());
    }
    if width < 8 || height < 8 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err("width and height must be even and at least 8".into());
    }

    let selected: Vec<&str> = if kernels_arg == "all" {
        vec![
            "limb_split",
            "crt_inner",
            "crt_slot_major",
            "mask_expand",
            "full_commit",
        ]
    } else {
        kernels_arg.split(',').filter(|s| !s.is_empty()).collect()
    };

    let profile = small_camera_profile(width, height);
    let mut rng = Rng::new(seed);
    let mut results = Vec::new();

    for name in selected {
        let res = match name {
            "limb_split" => bench_limb_split(samples, width * height, &mut rng),
            "crt_inner" => bench_crt_inner(samples, &profile, &mut rng),
            "crt_slot_major" => bench_crt_slot_major(samples, &profile, &mut rng),
            "mask_expand" => bench_mask_expand(samples, profile.params.kappa2, &mut rng),
            "full_commit" => bench_full_commit(samples, &profile, &mut rng),
            other => return Err(format!("unknown kernel: {other}").into()),
        };
        println!(
            "dudect kernel={} arch={} frame={}x{} n={} mean0={:.1} mean1={:.1} \
             t_uncropped={:+.3} max_abs_t={:.3} threshold={:.1} verdict={}",
            res.kernel,
            arch_name(),
            width,
            height,
            res.n_samples,
            res.mean0_ticks,
            res.mean1_ticks,
            res.t_uncropped,
            res.max_abs_t,
            DUDECT_THRESHOLD,
            res.verdict
        );
        results.push(res);
    }

    if let Some(path) = csv_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = File::create(&path)?;
        writeln!(
            f,
            "kernel,arch,frame_w,frame_h,n_samples,n0,n1,mean0_ticks,mean1_ticks,\
             t_uncropped,max_abs_t,threshold,verdict"
        )?;
        for r in &results {
            writeln!(
                f,
                "{},{},{},{},{},{},{},{:.2},{:.2},{:.4},{:.4},{:.1},{}",
                r.kernel,
                arch_name(),
                width,
                height,
                r.n_samples,
                r.n0,
                r.n1,
                r.mean0_ticks,
                r.mean1_ticks,
                r.t_uncropped,
                r.max_abs_t,
                DUDECT_THRESHOLD,
                r.verdict
            )?;
        }
    }

    let worst = results
        .iter()
        .map(|r| r.max_abs_t)
        .fold(0.0_f64, f64::max);
    let overall = if worst < DUDECT_THRESHOLD {
        "PASS"
    } else {
        "FAIL"
    };
    println!(
        "SUMMARY eval_ct_camera: arch={} frame={}x{} kernels={} samples={} max_abs_t={:.3} verdict={}",
        arch_name(),
        width,
        height,
        results.len(),
        samples,
        worst,
        overall
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welch_t_distinguishes_equal_and_shifted_classes() {
        let mut rng = Rng::new(7);
        let mut a = Vec::with_capacity(2000);
        let mut b = Vec::with_capacity(2000);
        let mut shifted = Vec::with_capacity(2000);
        for _ in 0..2000 {
            let base = 1000 + (rng.next_u64() % 50);
            a.push(base);
            b.push(1000 + (rng.next_u64() % 50));
            shifted.push(base + 25);
        }
        let eq = analyze_dudect("eq", &a, &b);
        assert!(eq.max_abs_t < DUDECT_THRESHOLD, "equal classes had t={}", eq.max_abs_t);
        assert_eq!(eq.verdict, "PASS");

        let sh = analyze_dudect("shifted", &a, &shifted);
        assert!(sh.max_abs_t > 20.0, "shifted classes had t={}", sh.max_abs_t);
        assert_eq!(sh.verdict, "FAIL");
    }
}
