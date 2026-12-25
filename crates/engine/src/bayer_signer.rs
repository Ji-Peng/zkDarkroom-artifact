//! Streaming camera signer for 14-bit Bayer frames committed as 7-bit limbs, and the canonical
//! signed capture message.
//!
//! The camera receives sensor rows in raster order. [`BayerStreamSigner::absorb`] masks every
//! sample to 14 bits, splits it as `b = b_lo + 128 b_hi`, and writes the limbs into a line buffer
//! that holds one block of `col_block` witness columns. Under the profile's column-major limb layout
//! ([`BayerLimbLayout::ColumnMajorLoHi`]) such a block is a contiguous run of
//! `col_block * r_v * 32` samples (94 sensor rows at 12 MP and 78 at 30 MP for the default 64
//! columns), and every column of `A_0` is needed by exactly one block. When a block is full, the workers expand its `A_0`
//! columns once into 2-prime CRT-NTT form and run the unchanged `mac16::crt2` kernel for every
//! chunk, adding the exact block product into the chunk's inner commitment `t_i = A_0 f_i`.
//! [`BayerStreamSigner::finish_zk_with_seed`] folds `Dig(t_i)` through `B_0`, adds the outer
//! blinding `B_{0,blind} r_cam` with `r_cam` expanded from a 64-byte seed, and returns
//! `u_0 = B_0 Dig(A_0 f) + B_{0,blind} r_cam`, bit-identical to the frame-resident signer applied
//! to the same witness.
//!
//! Working memory is the line buffer (`col_block * r_v * 64` bytes), one block of `A_0` in CRT-NTT
//! form (`col_block * kappa * 1 KiB`), the inner commitments (`r_v * kappa * 512` bytes) and small
//! per-worker scratch. It grows with `r_v ~ sqrt(W H)`, not with the frame.
//!
//! Every loop bound, buffer offset and kernel call depends only on the public profile, the number
//! of absorbed samples and the thread count; no branch or address depends on a sample value or on
//! the blinding.

use crate::bayer::{
    split_sample, BayerCameraProfile, BayerCameraProfileId, BayerLimbLayout, SAMPLE_BITS,
};
use crate::clock::Instant;
use crate::field::{F, P};
use crate::mac16::crt2::{
    forward_4x_u8_into_crt2, forward_u8_into_crt2, in_order_arm_core, mac_block_crt2_acc,
    mac_slab_crt2_acc_ext, mac_slab_io_supported, Crt2Acc, Crt2AccGroup, Crt2BlockA, Crt2Z,
    Crt2ZLineStage, Crt2ZSlabs, SharedCrt2BlockA, SharedCrt2SlabA, CRT2_FLUSH_COLS,
    CRT2_SLAB_COLS, CRT2_SLOTS, ZLINE_COLS,
};
use crate::prg::Aes128Key;
use crate::ring::{Rq, D};
use crate::signer::{
    fold_blinding_into_outer_crt2, fold_inner_into_outer_crt2, record_inner_macs,
    record_outer_flush, DIGITS_PER_COEFF,
};
use crate::{codec, mldsa, pool, zk};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

/// Default number of witness columns per line-buffer block. Every block ends with one inverse
/// CRT-NTT flush per chunk, so larger blocks flush less often; at 64 columns the `A_0` block in
/// CRT-NTT form (`64 * kappa * 1 KiB = 768 KiB` for `kappa = 12`) still fits a 1 MiB L2 cache.
pub const DEFAULT_COL_BLOCK: usize = 64;

/// Default column block of the slot-major path: its accumulators are loaded and stored once
/// per block, so wider blocks halve that DRAM traffic at the cost of a larger transform buffer.
pub const DEFAULT_COL_BLOCK_SLOT_MAJOR: usize = 128;

/// Default column block for this host's kernel path ([`BayerKernelPath::default_for_host`]).
pub fn default_col_block() -> usize {
    BayerKernelPath::default_for_host().default_col_block()
}

/// Samples handled by one call of [`split_block`].
pub const SPLIT_BLOCK_SAMPLES: usize = 32;

/// Samples per ring element of the limb stream (two limbs per sample).
const SAMPLES_PER_RING_ELT: usize = D / 2;

/// Mask 32 raw ADC words to 14 bits and write their limbs `b_lo, b_hi` in sample order.
///
/// Straight-line code: no branch, division or data-dependent address.
#[inline(never)]
pub fn split_block(src: &[u16; SPLIT_BLOCK_SAMPLES], dst: &mut [u8; 2 * SPLIT_BLOCK_SAMPLES]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the AArch64 base ISA; every load and store stays inside the
    // fixed-size arrays (4 x 8 samples in, 4 x 16 limbs out).
    unsafe {
        use crate::bayer::{LIMB_RADIX, SAMPLE_MAX};
        use core::arch::aarch64::*;
        let sample_mask = vdupq_n_u16(SAMPLE_MAX);
        let lo_mask = vdupq_n_u16(LIMB_RADIX - 1);
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        for q in 0..SPLIT_BLOCK_SAMPLES / 8 {
            let v = vandq_u16(vld1q_u16(s.add(8 * q)), sample_mask);
            let lo = vmovn_u16(vandq_u16(v, lo_mask));
            let hi = vshrn_n_u16::<7>(v);
            vst2_u8(d.add(16 * q), uint8x8x2_t(lo, hi));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..SPLIT_BLOCK_SAMPLES {
        let (lo, hi) = split_sample(src[i]);
        dst[2 * i] = lo;
        dst[2 * i + 1] = hi;
    }
}

/// Split `src` into limbs `dst[2 i] = b_lo`, `dst[2 i + 1] = b_hi` after masking to 14 bits.
pub fn split_samples(src: &[u16], dst: &mut [u8]) {
    assert_eq!(
        dst.len(),
        2 * src.len(),
        "limb buffer must hold two limbs per sample"
    );
    let (blocks, tail) = src.as_chunks::<SPLIT_BLOCK_SAMPLES>();
    let (dst_blocks, dst_tail) = dst.as_chunks_mut::<{ 2 * SPLIT_BLOCK_SAMPLES }>();
    for (s, d) in blocks.iter().zip(dst_blocks.iter_mut()) {
        split_block(s, d);
    }
    for (i, &b) in tail.iter().enumerate() {
        let (lo, hi) = split_sample(b);
        dst_tail[2 * i] = lo;
        dst_tail[2 * i + 1] = hi;
    }
}

/// Wall-clock time spent in each stage of one capture.
#[derive(Clone, Copy, Debug, Default)]
pub struct BayerSignerTimes {
    /// Masking and limb splitting into the line buffer.
    pub split: Duration,
    /// `A_0` expansion and the `crt2` kernel over all column blocks.
    pub kernel: Duration,
    /// Base-256 decomposition of the inner commitments and the `B_0` products.
    pub outer: Duration,
    /// Expansion of `r_cam` and the `B_{0,blind}` products.
    pub blinding: Duration,
    /// Erasure of the secret working buffers (limbs, transforms, accumulators).
    pub wipe: Duration,
    /// Sub-stages of `kernel`, recorded only when `ZKD_CAM_PROF=1`: wall time of the `A_0`
    /// expansion, and worker time summed over all workers of the pixel transforms, the
    /// multiply-accumulate loops and the accumulator flushes.
    pub prof: BayerKernelProfile,
}

/// Optional sub-stage times of the kernel (see [`BayerSignerTimes::prof`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct BayerKernelProfile {
    pub expand: Duration,
    pub ztrans_sum: Duration,
    pub mac_sum: Duration,
    pub flush_sum: Duration,
}

/// Whether the kernel sub-stage profile is recorded (`ZKD_CAM_PROF=1`, read once). Timers sit only
/// at public loop boundaries.
fn cam_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZKD_CAM_PROF").is_some_and(|v| v == "1"))
}

/// Nanosecond counters shared by the workers of one block.
#[derive(Default)]
struct ProfCounters {
    ztrans: AtomicU64,
    mac: AtomicU64,
    flush: AtomicU64,
}

impl ProfCounters {
    fn add_into(&self, prof: &mut BayerKernelProfile) {
        prof.ztrans_sum += Duration::from_nanos(self.ztrans.load(Ordering::Relaxed));
        prof.mac_sum += Duration::from_nanos(self.mac.load(Ordering::Relaxed));
        prof.flush_sum += Duration::from_nanos(self.flush.load(Ordering::Relaxed));
    }
}

/// Lap timer that is a no-op unless profiling is on.
struct Lap(Option<Instant>);

impl Lap {
    fn start(on: bool) -> Self {
        Self(on.then(Instant::now))
    }

    /// Add the time since the last lap to `counter` and restart.
    fn lap(&mut self, counter: &AtomicU64) {
        if let Some(t) = self.0.as_mut() {
            let now = Instant::now();
            counter.fetch_add((now - *t).as_nanos() as u64, Ordering::Relaxed);
            *t = now;
        }
    }
}

/// Loop organization of the inner commitment over one column block. Both give the same `u_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayerKernelPath {
    /// Low-memory chunk-major path: every chunk's pixel transforms meet the whole `A_0` block in
    /// CRT-NTT form (`col_block * kappa * 1 KiB`), and the chunk's accumulator is flushed after
    /// each block without keeping per-chunk transform or accumulator buffers across chunks.
    /// Default on cores whose private L2 holds the `A_0` block, and selectable explicitly via
    /// [`BayerStreamSigner::with_path`] for minimal working memory on constrained devices.
    ChunkMajor,
    /// Slot-major path: each worker owns a fixed range of chunks, buffers the pixel transforms of
    /// all its chunks for the block, and then for every NTT slot reuses that slot's strip of
    /// `A_0` (`32 * kappa * 8` bytes per slab of 32 columns) from L1 across all its chunks. The
    /// accumulators persist across blocks and are flushed every `CRT2_FLUSH_COLS` columns.
    /// Default on small in-order Arm cores with a small shared L2 (Cortex-A35/A53/A55), where
    /// the chunk-major loop re-reads the `A_0` block from DRAM for every chunk.
    SlotMajor,
}

impl BayerKernelPath {
    /// Default path for this host: slot-major on in-order Arm cores (MIDR of CPU 0), chunk-major
    /// elsewhere.
    pub fn default_for_host() -> Self {
        if in_order_arm_core() {
            Self::SlotMajor
        } else {
            Self::ChunkMajor
        }
    }

    /// Default witness column block width for this kernel path.
    pub const fn default_col_block(self) -> usize {
        match self {
            Self::ChunkMajor => DEFAULT_COL_BLOCK,
            Self::SlotMajor => DEFAULT_COL_BLOCK_SLOT_MAJOR,
        }
    }
}

/// Prefetch hint for the cache line holding `p` (a no-op off AArch64). Never faults.
#[inline(always)]
fn prefetch_line(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `PRFM` is a hint without architectural effect and never faults.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags))
    };
    #[cfg(not(target_arch = "aarch64"))]
    let _ = p;
}

/// Expand `A_0` columns `c0 .. c0 + n_cols` into `a_slab`, claiming column pairs from `claim`
/// (shared by the workers of one phase; each pair is written by exactly one worker).
fn expand_a_cols(
    key_a: &Aes128Key,
    a_slab: &SharedCrt2SlabA,
    kappa: usize,
    c0: usize,
    n_cols: usize,
    claim: &AtomicUsize,
) {
    loop {
        let c = 2 * claim.fetch_add(1, Ordering::Relaxed);
        if c >= n_cols {
            return;
        }
        if c + 2 <= n_cols {
            for row in 0..kappa {
                let a0 = key_a.expand_ring_elt(row, c0 + c);
                let a1 = key_a.expand_ring_elt(row, c0 + c + 1);
                // SAFETY: the pair `c, c + 1` was claimed by this worker only, and no reader of
                // `a_slab` runs until the enclosing `broadcast` returns.
                unsafe { a_slab.set_disjoint_2cols(row, c, &a0, &a1) };
            }
        } else {
            for row in 0..kappa {
                let a = key_a.expand_ring_elt(row, c0 + c);
                // SAFETY: as above.
                unsafe { a_slab.set_disjoint_col(row, c, &a) };
            }
        }
    }
}

/// One worker partition of the slot-major path: chunks `lo..hi`, their pixel transforms for the
/// current block and their persistent CRT-NTT accumulators.
struct SlotPart {
    lo: usize,
    hi: usize,
    z: Crt2ZSlabs,
    z_tmp: Crt2Z,
    stage: Crt2ZLineStage,
    /// Limbs of one slab of one chunk, split from raw samples (direct block input).
    pxs: Vec<u8>,
    acc: Crt2AccGroup,
}

/// State of the slot-major path.
struct SlotMajorState {
    a: SharedCrt2SlabA,
    /// Partitions in a fixed chunk order, independent of the number of workers that run them.
    parts: Vec<Mutex<SlotPart>>,
    /// Columns accumulated since the last flush.
    since_flush: usize,
    /// `A_0` slab width in columns (the MAC keeps one slot's strip of a slab in L1).
    slab_w: usize,
}

impl SlotMajorState {
    fn new(kappa: usize, r: usize, col_block: usize, threads: usize) -> Self {
        let n_parts = threads.clamp(1, r);
        let slab_w = CRT2_SLAB_COLS.min(col_block);
        let parts = (0..n_parts)
            .map(|p| {
                let (lo, hi) = (p * r / n_parts, (p + 1) * r / n_parts);
                Mutex::new(SlotPart {
                    lo,
                    hi,
                    z: Crt2ZSlabs::new(hi - lo, col_block, slab_w),
                    z_tmp: Crt2Z::new(col_block.min(slab_w)),
                    stage: Crt2ZLineStage::new(),
                    pxs: vec![0u8; slab_w * D],
                    acc: Crt2AccGroup::new(kappa, hi - lo),
                })
            })
            .collect();
        Self {
            a: SharedCrt2SlabA::new(kappa, col_block, slab_w),
            slab_w,
            parts,
            since_flush: 0,
        }
    }

    /// Analytic bytes of the state.
    fn bytes(kappa: usize, r: usize, col_block: usize, threads: usize) -> usize {
        let n_parts = threads.clamp(1, r);
        let slab_w = CRT2_SLAB_COLS.min(col_block);
        let slab_pad = col_block.div_ceil(slab_w);
        let a = CRT2_SLOTS * kappa * 2 * 4 * (col_block + slab_pad);
        let per_chunk_z = CRT2_SLOTS * col_block.next_multiple_of(4) * 4;
        let per_chunk_acc = CRT2_SLOTS * kappa * 2 * 8;
        let z_tmp = CRT2_SLOTS * col_block.min(slab_w).next_multiple_of(4) * 4;
        a + r * (per_chunk_z + per_chunk_acc) + n_parts * (z_tmp + 2 * CRT2_SLOTS * 64 + slab_w * D)
    }
}

/// Shared base pointer of the inner commitments; partitions write disjoint chunk ranges.
#[derive(Clone, Copy)]
struct InnerPtr(*mut [F; D]);
// SAFETY: every user writes only the rows of its own disjoint chunk range.
unsafe impl Send for InnerPtr {}
// SAFETY: as above.
unsafe impl Sync for InnerPtr {}

impl InnerPtr {
    /// Pointer to row `idx`.
    ///
    /// # Safety
    /// `idx` must lie inside the allocation.
    unsafe fn at(self, idx: usize) -> *mut [F; D] {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.add(idx) }
    }
}

/// Streaming camera signer for a [`BayerCameraProfile`] (see the module documentation).
pub struct BayerStreamSigner {
    profile: BayerCameraProfile,
    threads: usize,
    col_block: usize,
    n_blocks: usize,
    key_a: Aes128Key,
    key_b: Aes128Key,
    /// Limb line buffer of one column block (`line_stride * r * D` limbs). On the slot-major
    /// path it is chunk-contiguous (ring element of chunk `i`, column `j` at `i * line_stride + j`);
    /// on the chunk-major path it is in stream order `j * r + i`.
    buf: Vec<u8>,
    /// Samples written into the current block.
    buf_samples: usize,
    /// Ring elements per chunk row of the line buffer: on the slot-major path `col_block` rounded
    /// up to an odd number so rows do not alias in cache sets; `col_block` on the chunk-major path.
    line_stride: usize,
    /// Index of the column block being filled.
    block_idx: usize,
    /// Samples absorbed so far.
    samples_in: usize,
    /// `A_0` block of the chunk-major path (empty on the slot-major path).
    a_blk: SharedCrt2BlockA,
    /// Slot-major path state (`None` on the chunk-major path).
    slot: Option<SlotMajorState>,
    /// Inner commitments `t_i`, chunk-major (`r * kappa` ring elements).
    acc: Vec<[F; D]>,
    times: BayerSignerTimes,
}

impl BayerStreamSigner {
    /// Signer for `profile` with `threads` workers and the host's default column block
    /// ([`default_col_block`]).
    pub fn new(profile: &BayerCameraProfile, threads: usize) -> Self {
        Self::with_col_block(profile, threads, default_col_block())
    }

    /// Signer for `profile` with `threads` workers and `col_block` witness columns per
    /// line-buffer block (`1 <= col_block <= 512`).
    pub fn with_col_block(profile: &BayerCameraProfile, threads: usize, col_block: usize) -> Self {
        Self::with_path(
            profile,
            threads,
            col_block,
            BayerKernelPath::default_for_host(),
        )
    }

    /// Signer with an explicit kernel loop organization (see [`BayerKernelPath`]).
    pub fn with_path(
        profile: &BayerCameraProfile,
        threads: usize,
        col_block: usize,
        path: BayerKernelPath,
    ) -> Self {
        let p = &profile.params;
        assert!(
            (1..=CRT2_FLUSH_COLS).contains(&col_block),
            "col_block must lie in 1..={CRT2_FLUSH_COLS}"
        );
        assert!(
            p.m > 0 && p.r > 0 && p.kappa > 0 && p.kappa2 > 0,
            "empty camera layout"
        );
        assert!(
            profile.n_samples() * 2 <= D * p.m * p.r,
            "frame exceeds the limb capacity of the layout"
        );
        let col_block = col_block.min(p.m);
        let threads = threads.max(1);
        let line_stride = match path {
            BayerKernelPath::SlotMajor => col_block | 1,
            BayerKernelPath::ChunkMajor => col_block,
        };
        let (a_blk, slot) = match path {
            BayerKernelPath::ChunkMajor => (SharedCrt2BlockA::new(p.kappa, col_block), None),
            BayerKernelPath::SlotMajor => (
                SharedCrt2BlockA::new(p.kappa, 0),
                Some(SlotMajorState::new(p.kappa, p.r, col_block, threads)),
            ),
        };
        Self {
            profile: profile.clone(),
            threads,
            col_block,
            n_blocks: p.m.div_ceil(col_block),
            key_a: Aes128Key::from_seed(p.seed_a),
            key_b: Aes128Key::from_seed(p.seed_b),
            buf: Vec::new(),
            buf_samples: 0,
            line_stride,
            block_idx: 0,
            samples_in: 0,
            a_blk,
            slot,
            acc: vec![[F::ZERO; D]; p.r * p.kappa],
            times: BayerSignerTimes::default(),
        }
    }

    /// Analytic working memory in bytes for `profile`, `threads` and `col_block`: line buffer,
    /// one `A_0` block in CRT-NTT form, inner commitments, and per-worker kernel scratch.
    pub fn working_memory_bytes(
        profile: &BayerCameraProfile,
        threads: usize,
        col_block: usize,
    ) -> usize {
        Self::working_memory_bytes_for(
            profile,
            threads,
            col_block,
            BayerKernelPath::default_for_host(),
        )
    }

    /// [`Self::working_memory_bytes`] for an explicit kernel path.
    pub fn working_memory_bytes_for(
        profile: &BayerCameraProfile,
        threads: usize,
        col_block: usize,
        path: BayerKernelPath,
    ) -> usize {
        let p = &profile.params;
        let cb = col_block.min(p.m);
        let line = if path == BayerKernelPath::SlotMajor {
            (cb | 1) * p.r * D
        } else {
            cb * p.r * D
        };
        let inner = p.r * p.kappa * D * 8;
        if path == BayerKernelPath::SlotMajor {
            return std::mem::size_of::<Self>()
                + line
                + inner
                + SlotMajorState::bytes(p.kappa, p.r, cb, threads.max(1));
        }
        let a_blk = CRT2_SLOTS * p.kappa * 2 * 4 * cb;
        let inner = p.r * p.kappa * D * 8;
        let worker = CRT2_SLOTS * p.kappa * 2 * 8 + CRT2_SLOTS * cb.next_multiple_of(4) * 4;
        std::mem::size_of::<Self>() + line + a_blk + inner + threads.max(1) * worker
    }

    /// Kernel loop organization selected for this signer.
    pub fn kernel_path(&self) -> BayerKernelPath {
        if self.slot.is_some() {
            BayerKernelPath::SlotMajor
        } else {
            BayerKernelPath::ChunkMajor
        }
    }

    /// Number of samples `W * H` the signer expects.
    pub fn frame_samples(&self) -> usize {
        self.profile.n_samples()
    }

    /// Witness columns of the block being filled.
    fn block_cols(&self) -> usize {
        assert!(self.block_idx < self.n_blocks, "limb capacity exhausted");
        self.col_block
            .min(self.profile.params.m - self.block_idx * self.col_block)
    }

    /// Absorb the next raster-order ADC words (any number, typically whole sensor rows).
    ///
    /// Panics if the frame would exceed `W * H` samples.
    pub fn absorb(&mut self, mut samples: &[u16]) {
        assert!(
            samples.len() <= self.frame_samples() - self.samples_in,
            "more samples than the profile's W * H"
        );
        self.samples_in += samples.len();
        let r = self.profile.params.r;
        while !samples.is_empty() {
            let cap = self.block_cols() * r * SAMPLES_PER_RING_ELT;
            if self.buf_samples == 0 && samples.len() >= cap && self.slot.is_some() {
                // A whole column block is at hand: the workers split it on the fly.
                self.process_block_slot_major(Some(&samples[..cap]));
                self.block_idx += 1;
                samples = &samples[cap..];
                continue;
            }
            self.ensure_line_buffer();
            let take = samples.len().min(cap - self.buf_samples);
            let t = Instant::now();
            if self.slot.is_some() {
                self.split_chunk_contig(&samples[..take]);
            } else {
                split_samples(
                    &samples[..take],
                    &mut self.buf[2 * self.buf_samples..2 * (self.buf_samples + take)],
                );
            }
            self.times.split += t.elapsed();
            self.buf_samples += take;
            samples = &samples[take..];
            if self.buf_samples == cap {
                self.process_block();
            }
        }
    }

    /// Allocate the line buffer on first use (whole column blocks taken straight from the
    /// caller's samples never need it).
    fn ensure_line_buffer(&mut self) {
        if self.buf.is_empty() {
            if self.slot.is_some() && self.block_idx + 1 == self.n_blocks {
                // First used by the last (narrower) block: size the rows for it alone.
                self.line_stride = self.block_cols() | 1;
            }
            self.buf = vec![0u8; self.line_stride * self.profile.params.r * D];
        }
    }

    /// Byte offset of ring element `e` (stream order within the block) in the chunk-contiguous
    /// line buffer.
    fn elt_offset(&self, e: usize) -> usize {
        let r = self.profile.params.r;
        ((e % r) * self.line_stride + e / r) * D
    }

    /// Split `src` (the next samples of the block) into the chunk-contiguous line buffer, one
    /// ring element (`D / 2` samples, one 64-byte line of limbs) at a time.
    fn split_chunk_contig(&mut self, mut src: &[u16]) {
        let mut pos = self.buf_samples;
        while !src.is_empty() {
            let (e, k) = (pos / SAMPLES_PER_RING_ELT, pos % SAMPLES_PER_RING_ELT);
            let n = (SAMPLES_PER_RING_ELT - k).min(src.len());
            let off = self.elt_offset(e) + 2 * k;
            let dst = &mut self.buf[off..off + 2 * n];
            if n == SPLIT_BLOCK_SAMPLES {
                split_block(
                    src[..n].try_into().expect("one ring element"),
                    dst.try_into().expect("one ring element"),
                );
            } else {
                split_samples(&src[..n], dst);
            }
            pos += n;
            src = &src[n..];
        }
    }

    /// Run the `crt2` kernel on the full line buffer and advance to the next column block.
    fn process_block(&mut self) {
        if self.slot.is_some() {
            self.process_block_slot_major(None);
        } else {
            self.process_block_chunk_major();
        }
        self.block_idx += 1;
        self.buf_samples = 0;
    }

    /// Slot-major block (see [`BayerKernelPath::SlotMajor`]).
    ///
    /// With `src`, the block's samples are read from `src` (stream order) and split into limbs by
    /// the workers instead of being taken from the line buffer.
    fn process_block_slot_major(&mut self, src: Option<&[u16]>) {
        let t = Instant::now();
        let (m, r, kappa) = (
            self.profile.params.m,
            self.profile.params.r,
            self.profile.params.kappa,
        );
        let c0 = self.block_idx * self.col_block;
        let n_cols = self.col_block.min(m - c0);
        let threads = self.threads;
        let last = self.block_idx + 1 == self.n_blocks;
        let st = self.slot.as_mut().expect("slot-major state");
        // A block right after a flush starts its accumulators from zero instead of loading the
        // flushed (and not cleared) values when kappa is a multiple of 12.
        let zfirst = mac_slab_io_supported(kappa);
        let zero_first = zfirst && st.since_flush == 0;
        // Flush after this block if the next one could pass the exact-accumulation bound.
        st.since_flush += n_cols;
        let flush = last || st.since_flush + self.col_block > CRT2_FLUSH_COLS;
        if flush {
            st.since_flush = 0;
        }

        // Expand the block's A_0 columns once; workers claim disjoint column pairs.
        let (key_a, a_slab) = (&self.key_a, &st.a);
        let claim = AtomicUsize::new(0);
        pool::broadcast(threads, |_, _| {
            expand_a_cols(key_a, a_slab, kappa, c0, n_cols, &claim)
        });
        let prof_on = cam_prof_enabled();
        if prof_on {
            self.times.prof.expand += t.elapsed();
        }
        // SAFETY: every writer finished inside the `broadcast` call above.
        let a_ro = unsafe { st.a.as_ref_ro() };
        let counters = ProfCounters::default();
        let buf = &self.buf;
        let cb = self.line_stride;
        let parts = &st.parts;
        let inner = InnerPtr(self.acc.as_mut_ptr());
        let slab_w = st.slab_w;
        let n_slabs = n_cols.div_ceil(slab_w);
        let direct = Crt2ZSlabs::direct_forward_available();
        // Pixel transforms of one partition's chunks for this block.
        let ztrans = |part: &mut SlotPart| {
            let (lo, tc) = (part.lo, part.hi - part.lo);
            let SlotPart {
                z,
                z_tmp,
                stage,
                pxs,
                ..
            } = part;
            // Slab-outer order so consecutive steps read adjacent source elements.
            let step_of = |step: usize| (step % tc, step / tc);
            for step in 0..tc * n_slabs {
                let (ci, slab) = step_of(step);
                let i = lo + ci;
                {
                    let k0 = slab * slab_w;
                    let n_slab = (n_cols - k0).min(slab_w);
                    if let Some(src) = src {
                        // Prefetch the raw samples of the next (chunk, slab) step.
                        if step + 1 < tc * n_slabs {
                            let (nci, nslab) = step_of(step + 1);
                            let (ni, nk0) = (lo + nci, nslab * slab_w);
                            let nn = (n_cols - nk0).min(slab_w);
                            for jj in 0..nn {
                                let s0 = ((nk0 + jj) * r + ni) * SAMPLES_PER_RING_ELT;
                                prefetch_line(src.as_ptr().wrapping_add(s0) as *const u8);
                                prefetch_line(src.as_ptr().wrapping_add(s0 + 31) as *const u8);
                            }
                        }
                        // Split this slab's ring elements of chunk `i` into the L1 scratch.
                        for jj in 0..n_slab {
                            let e = (k0 + jj) * r + i;
                            let s0 = e * SAMPLES_PER_RING_ELT;
                            split_block(
                                src[s0..s0 + SAMPLES_PER_RING_ELT]
                                    .try_into()
                                    .expect("one ring element"),
                                (&mut pxs[jj * D..(jj + 1) * D])
                                    .try_into()
                                    .expect("one ring element"),
                            );
                        }
                    }
                    let pxs = &*pxs;
                    let px = |j: usize| {
                        if src.is_some() {
                            return &pxs[(j - k0) * D..(j - k0 + 1) * D];
                        }
                        let e = i * cb + j;
                        &buf[e * D..(e + 1) * D]
                    };
                    let quads = n_slab / 4;
                    let mut q0 = 0;
                    if direct && z.line_aligned() {
                        let groups = n_slab / ZLINE_COLS;
                        for g in 0..groups {
                            let j = k0 + ZLINE_COLS * g;
                            let blocks = std::array::from_fn(|t| px(j + t));
                            z.forward_16x_u8_lines_pipelined(
                                blocks,
                                slab,
                                ci,
                                ZLINE_COLS * g,
                                stage,
                            );
                        }
                        q0 = groups * ZLINE_COLS / 4;
                    }
                    if direct {
                        for q in q0..quads {
                            let j = k0 + 4 * q;
                            let blocks = [px(j), px(j + 1), px(j + 2), px(j + 3)];
                            z.forward_4x_u8_direct(blocks, slab, ci, 4 * q, z_tmp);
                        }
                    } else {
                        for q in 0..quads {
                            let j = k0 + 4 * q;
                            forward_4x_u8_into_crt2(
                                px(j),
                                px(j + 1),
                                px(j + 2),
                                px(j + 3),
                                z_tmp,
                                4 * q,
                            );
                        }
                    }
                    for jj in 4 * quads..n_slab {
                        forward_u8_into_crt2(px(k0 + jj), z_tmp, jj);
                    }
                    let (from, n_copy) = if direct {
                        (4 * quads, n_slab - 4 * quads)
                    } else {
                        (0, n_slab)
                    };
                    if n_copy > 0 {
                        z.copy_from_tmp_at(slab, ci, from, n_copy, z_tmp, from);
                    }
                }
            }
            z.finish_lines(stage);
        };
        // Multiply-accumulate (and flush) of one partition.
        let mac = |part: &mut SlotPart, lap: &mut Lap| {
            let (lo, tc) = (part.lo, part.hi - part.lo);
            mac_slab_crt2_acc_ext(a_ro, &part.z, n_cols, &mut part.acc, 0, tc, zero_first);
            lap.lap(&counters.mac);
            if flush {
                // SAFETY: rows `lo * kappa .. (lo + tc) * kappa` belong to this partition
                // only, and `self.acc` outlives the `broadcast` call.
                let t_part =
                    unsafe { core::slice::from_raw_parts_mut(inner.at(lo * kappa), tc * kappa) };
                for (ci, t_i) in t_part.chunks_exact_mut(kappa).enumerate() {
                    if zfirst {
                        part.acc.flush_chunk_into_keep(ci, t_i);
                    } else {
                        part.acc.flush_chunk_into(ci, t_i);
                    }
                }
                lap.lap(&counters.flush);
            }
        };
        pool::broadcast(threads, |tid, nw| {
            for p in (tid..parts.len()).step_by(nw) {
                let mut guard = parts[p].lock().expect("slot-major partition");
                let mut lap = Lap::start(prof_on);
                ztrans(&mut guard);
                lap.lap(&counters.ztrans);
                mac(&mut guard, &mut lap);
            }
        });
        counters.add_into(&mut self.times.prof);
        record_inner_macs(n_cols * r * kappa);
        self.times.kernel += t.elapsed();
    }

    /// Chunk-major block (see [`BayerKernelPath::ChunkMajor`]).
    fn process_block_chunk_major(&mut self) {
        let t = Instant::now();
        let (m, r, kappa) = (
            self.profile.params.m,
            self.profile.params.r,
            self.profile.params.kappa,
        );
        let c0 = self.block_idx * self.col_block;
        let n_cols = self.col_block.min(m - c0);
        let threads = self.threads;

        // Expand the block's A_0 columns once; workers fill disjoint columns.
        let (key_a, a_blk) = (&self.key_a, &self.a_blk);
        pool::broadcast(threads, |tid, nw| {
            let lo = tid * n_cols / nw;
            let hi = (tid + 1) * n_cols / nw;
            let mut c = lo;
            while c + 2 <= hi {
                for row in 0..kappa {
                    let a0 = key_a.expand_ring_elt(row, c0 + c);
                    let a1 = key_a.expand_ring_elt(row, c0 + c + 1);
                    // SAFETY: columns `c, c + 1` belong to this worker only, and no reader runs
                    // until `broadcast` returns.
                    unsafe { a_blk.set_disjoint_2cols(row, c, &a0, &a1) };
                }
                c += 2;
            }
            if c < hi {
                for row in 0..kappa {
                    let a = key_a.expand_ring_elt(row, c0 + c);
                    // SAFETY: as above.
                    unsafe { a_blk.set_disjoint_col(row, c, &a) };
                }
            }
        });
        let prof_on = cam_prof_enabled();
        if prof_on {
            self.times.prof.expand += t.elapsed();
        }
        // SAFETY: every writer finished inside the `broadcast` call above.
        let a_ro: &Crt2BlockA = unsafe { self.a_blk.as_ref_ro() };
        let counters = ProfCounters::default();

        // Chunk i reads ring element (j * r + i) of the block for its column c0 + j.
        let buf = &self.buf;
        let col_block = self.col_block;
        let group = r.div_ceil(2 * threads).max(1);
        pool::par_chunks_mut(threads, &mut self.acc, group * kappa, |task, sub| {
            let mut z = Crt2Z::new(col_block);
            let mut tmp = Crt2Acc::new(kappa);
            let mut lap = Lap::start(prof_on);
            for (ci, t_i) in sub.chunks_exact_mut(kappa).enumerate() {
                let i = task * group + ci;
                let px = |j: usize| &buf[(j * r + i) * D..(j * r + i + 1) * D];
                let quads = n_cols / 4;
                for q in 0..quads {
                    let j = 4 * q;
                    forward_4x_u8_into_crt2(px(j), px(j + 1), px(j + 2), px(j + 3), &mut z, j);
                }
                for j in 4 * quads..n_cols {
                    forward_u8_into_crt2(px(j), &mut z, j);
                }
                lap.lap(&counters.ztrans);
                mac_block_crt2_acc(a_ro, &z, n_cols, &mut tmp);
                lap.lap(&counters.mac);
                tmp.flush_into(t_i);
                lap.lap(&counters.flush);
            }
        });
        counters.add_into(&mut self.times.prof);
        record_inner_macs(n_cols * r * kappa);
        self.times.kernel += t.elapsed();
    }

    /// Zero-pad and process the remaining column blocks (the tail of the layout's capacity).
    fn flush_blocks(&mut self) {
        assert_eq!(
            self.samples_in,
            self.frame_samples(),
            "the frame must contain exactly W * H samples"
        );
        if self.block_idx < self.n_blocks {
            self.ensure_line_buffer();
        }
        let t = Instant::now();
        while self.block_idx < self.n_blocks {
            let cap = self.block_cols() * self.profile.params.r * SAMPLES_PER_RING_ELT;
            if self.slot.is_some() {
                let first = self.buf_samples.div_ceil(SAMPLES_PER_RING_ELT);
                let k = self.buf_samples % SAMPLES_PER_RING_ELT;
                if k > 0 {
                    let off = self.elt_offset(first - 1);
                    self.buf[off + 2 * k..off + D].fill(0);
                }
                for e in first..cap / SAMPLES_PER_RING_ELT {
                    let off = self.elt_offset(e);
                    self.buf[off..off + D].fill(0);
                }
            } else {
                self.buf[2 * self.buf_samples..2 * cap].fill(0);
            }
            self.times.split += t.elapsed();
            self.process_block();
        }
    }

    /// Finalize the capture with the outer blinding expanded from `cam_blind_seed` and return
    /// `u_0` and the stage times.
    pub fn finish_zk_with_seed_timed(
        mut self,
        cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    ) -> (Vec<Rq>, BayerSignerTimes) {
        self.flush_blocks();
        let p = &self.profile.params;
        let (r, kappa, kappa2) = (p.r, p.kappa, p.kappa2);

        let t = Instant::now();
        let (key_b, acc) = (&self.key_b, &self.acc);
        let parts = pool::par_map_range(self.threads, r, |lo, hi| {
            let mut outer = vec![[F::ZERO; D]; kappa2];
            let mut outer_acc = Crt2Acc::new(kappa2);
            let mut b_blk = Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
            let mut z = Crt2Z::new(DIGITS_PER_COEFF);
            let mut since_flush = 0usize;
            for i in lo..hi {
                fold_inner_into_outer_crt2(
                    key_b,
                    kappa,
                    kappa2,
                    i,
                    &acc[i * kappa..(i + 1) * kappa],
                    &mut b_blk,
                    &mut z,
                    &mut outer_acc,
                    &mut outer,
                    &mut since_flush,
                );
            }
            if since_flush > 0 {
                outer_acc.flush_into(&mut outer);
                record_outer_flush();
            }
            outer
        });
        let mut u0 = vec![[F::ZERO; D]; kappa2];
        for part in &parts {
            for (dst, src) in u0.iter_mut().zip(part) {
                for k in 0..D {
                    dst[k] = dst[k].add(src[k]);
                }
            }
        }
        self.times.outer = t.elapsed();

        let t = Instant::now();
        let key_b_blind = Aes128Key::from_seed_256(&self.profile.seed_b_blind);
        let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, zk::cam_blind_cols(kappa2));
        fold_blinding_into_outer_crt2(&key_b_blind, kappa2, &r_cam, &mut u0);
        zk::zeroize_i16_polys(&mut r_cam);
        self.times.blinding = t.elapsed();

        // The limbs, their transforms, the accumulators and the inner commitments are secret;
        // the workers erase their own partitions.
        let t = Instant::now();
        zk::zeroize_bytes(&mut self.buf);
        if let Some(st) = self.slot.as_ref() {
            let parts = &st.parts;
            pool::broadcast(self.threads, |tid, nw| {
                for p in (tid..parts.len()).step_by(nw) {
                    let mut part = parts[p].lock().expect("slot-major partition");
                    part.z.zeroize();
                    part.z_tmp.zeroize();
                    part.stage.zeroize();
                    part.acc.zeroize();
                    zk::zeroize_bytes(&mut part.pxs);
                }
            });
        }
        for t_i in self.acc.iter_mut() {
            // SAFETY: `t_i` is a valid, aligned element of `self.acc`.
            unsafe { core::ptr::write_volatile(t_i, [F::ZERO; D]) };
        }
        self.times.wipe = t.elapsed();
        (u0.into_iter().map(Rq).collect(), self.times)
    }

    /// Finalize the capture with the outer blinding expanded from `cam_blind_seed` and return `u_0`.
    pub fn finish_zk_with_seed(self, cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES]) -> Vec<Rq> {
        self.finish_zk_with_seed_timed(cam_blind_seed).0
    }

    /// Finalize the capture from `cam_blind_seed`, build the signed message for `meta`, and sign
    /// it with ML-DSA-65 under [`BAYER_CAMERA_SIG_CTX`].
    pub fn finish_and_sign_with_seed(
        self,
        meta: &BayerCaptureMeta,
        cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
        sk: &mldsa::SecretKey,
    ) -> Result<(BayerSignedMsg, mldsa::Signature), BayerMsgError> {
        meta.validate()?;
        let profile = self.profile.clone();
        let u0 = self.finish_zk_with_seed(cam_blind_seed);
        let msg = BayerSignedMsg::new(&profile, meta.clone(), u0)?;
        let sig = msg.sign(sk);
        Ok((msg, sig))
    }

    /// Finalize the capture with a fresh OS-random blinding seed, sign it, and return the message,
    /// the signature and the seed. The camera hands the seed privately to the developing party with
    /// the frame and erases its own copy.
    pub fn finish_and_sign(
        self,
        meta: &BayerCaptureMeta,
        sk: &mldsa::SecretKey,
    ) -> Result<
        (
            BayerSignedMsg,
            mldsa::Signature,
            [u8; zk::SECRET_SEED_BYTES],
        ),
        BayerMsgError,
    > {
        let mut seed = [0u8; zk::SECRET_SEED_BYTES];
        zk::os_random_bytes(&mut seed);
        let (msg, sig) = self.finish_and_sign_with_seed(meta, &seed, sk)?;
        Ok((msg, sig, seed))
    }
}

/// Domain prefix of the canonical capture message.
pub const BAYER_MSG_DOMAIN: &[u8] = b"zkdrk-bayer-capture-msg-v1";
/// ML-DSA-65 context string of Bayer capture signatures.
pub const BAYER_CAMERA_SIG_CTX: &[u8] = b"zkdrk-bayer-camera-v1";
/// Smallest sensor bit depth the message accepts.
pub const MIN_SENSOR_BITS: u8 = 8;

/// Byte length of the message before `u_0`.
pub const BAYER_MSG_HEADER_BYTES: usize =
    BAYER_MSG_DOMAIN.len() + 1 + 1 + 32 + 4 + 4 + 1 + 1 + 8 + 2 + 24 + 72;

/// Color of the top-left 2x2 Bayer cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CfaPhase {
    Rggb = 0,
    Grbg = 1,
    Gbrg = 2,
    Bggr = 3,
}

impl CfaPhase {
    /// Phase with wire value `v`, if valid.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Rggb),
            1 => Some(Self::Grbg),
            2 => Some(Self::Gbrg),
            3 => Some(Self::Bggr),
            _ => None,
        }
    }
}

/// Sensor metadata that the developing hop interprets and the camera therefore signs.
#[derive(Clone, Debug, PartialEq)]
pub struct BayerCaptureMeta {
    pub cfa: CfaPhase,
    /// Sensor bit depth (`8..=14`).
    pub bits: u8,
    /// Black level per position of the 2x2 CFA cell, row-major.
    pub black: [u16; 4],
    /// Saturation level.
    pub white: u16,
    /// As-shot neutral (R, G, B), every entry finite and positive.
    pub as_shot_neutral: [f64; 3],
    /// Camera RGB to linear sRGB (D65), row-major, every entry finite and not `-0.0`.
    pub color_matrix: [f64; 9],
}

/// Reason a capture message or its encoding is rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayerMsgError {
    Length,
    Domain,
    ProfileId,
    Layout,
    ProfileDigest,
    Dimensions,
    Cfa,
    Bits,
    Levels,
    Neutral,
    ColorMatrix,
    Commitment,
    Signature,
}

impl BayerCaptureMeta {
    /// Check the field ranges: `bits in 8..=14`, `black[i] < white <= 2^bits - 1`, positive finite
    /// neutral, finite color matrix without negative zeros (so that equal values encode equally).
    pub fn validate(&self) -> Result<(), BayerMsgError> {
        if !(MIN_SENSOR_BITS..=SAMPLE_BITS as u8).contains(&self.bits) {
            return Err(BayerMsgError::Bits);
        }
        let max = (1u32 << self.bits) - 1;
        if u32::from(self.white) > max || self.black.iter().any(|&b| b >= self.white) {
            return Err(BayerMsgError::Levels);
        }
        if !self
            .as_shot_neutral
            .iter()
            .all(|&x| x.is_finite() && x > 0.0)
        {
            return Err(BayerMsgError::Neutral);
        }
        if !self
            .color_matrix
            .iter()
            .all(|&x| x.is_finite() && !(x == 0.0 && x.is_sign_negative()))
        {
            return Err(BayerMsgError::ColorMatrix);
        }
        Ok(())
    }
}

/// Canonical capture message signed by the camera.
///
/// Encoding (little endian, fixed length for a profile): `BAYER_MSG_DOMAIN`, profile id (u8),
/// limb layout id (u8), profile digest (32 B), `W` (u32), `H` (u32), CFA phase (u8), sensor bits
/// (u8), black levels (4 x u16), white level (u16), as-shot neutral (3 x f64), color matrix
/// (9 x f64), then the `kappa2` ring elements of `u_0` (64 canonical u64 coefficients each).
/// Decoding accepts exactly the encodings of valid messages, so every message has one encoding.
#[derive(Clone, PartialEq)]
pub struct BayerSignedMsg {
    pub profile_id: BayerCameraProfileId,
    pub layout: BayerLimbLayout,
    pub profile_digest: [u8; 32],
    pub width: u32,
    pub height: u32,
    pub meta: BayerCaptureMeta,
    pub u0: Vec<Rq>,
}

impl core::fmt::Debug for BayerSignedMsg {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BayerSignedMsg")
            .field("profile_id", &self.profile_id)
            .field("layout", &self.layout)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("meta", &self.meta)
            .field("u0_len", &self.u0.len())
            .finish_non_exhaustive()
    }
}

impl BayerSignedMsg {
    /// Message for a capture under `profile` with metadata `meta` and commitment `u0`.
    pub fn new(
        profile: &BayerCameraProfile,
        meta: BayerCaptureMeta,
        u0: Vec<Rq>,
    ) -> Result<Self, BayerMsgError> {
        let msg = Self {
            profile_id: profile.id,
            layout: profile.layout,
            profile_digest: profile.digest,
            width: u32::try_from(profile.width).map_err(|_| BayerMsgError::Dimensions)?,
            height: u32::try_from(profile.height).map_err(|_| BayerMsgError::Dimensions)?,
            meta,
            u0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Construct a message for the geometry-derived camera used by development chains.
    pub fn new_derived(
        camera: &crate::develop_proof::DevelopCamera,
        meta: BayerCaptureMeta,
        u0: Vec<Rq>,
    ) -> Result<Self, BayerMsgError> {
        let msg = Self {
            profile_id: BayerCameraProfileId::DerivedZk,
            layout: BayerLimbLayout::ColumnMajorLoHi,
            profile_digest: Self::derived_digest(
                camera.width,
                camera.height,
                camera.profile.params.kappa,
                camera.profile.params.kappa2,
            ),
            width: u32::try_from(camera.width).map_err(|_| BayerMsgError::Dimensions)?,
            height: u32::try_from(camera.height).map_err(|_| BayerMsgError::Dimensions)?,
            meta,
            u0,
        };
        msg.validate()?;
        Ok(msg)
    }

    fn derived_digest(width: usize, height: usize, kappa: usize, kappa2: usize) -> [u8; 32] {
        let mut x = crate::xof::Shake256::new();
        x.absorb(b"zkdrk-bayer-derived-profile-digest-v1");
        for v in [width, height, kappa, kappa2] {
            x.absorb(&(v as u64).to_le_bytes());
        }
        let mut digest = [0; 32];
        x.squeeze(&mut digest);
        digest
    }

    /// Check that a derived message names the actual commitment profile.
    pub fn matches_derived_camera(&self, camera: &crate::develop_proof::DevelopCamera) -> bool {
        self.profile_id == BayerCameraProfileId::DerivedZk
            && self.width as usize == camera.width
            && self.height as usize == camera.height
            && self.profile_digest
                == Self::derived_digest(
                    camera.width,
                    camera.height,
                    camera.profile.params.kappa,
                    camera.profile.params.kappa2,
                )
            && self.u0.len() == camera.profile.params.kappa2
            && *camera
                == crate::develop_proof::DevelopCamera::derived(
                    camera.width,
                    camera.height,
                    camera.profile.params.kappa,
                    camera.profile.params.kappa2,
                    true,
                )
    }

    /// Encoded length for a profile with outer rank `kappa2`.
    pub const fn encoded_len(kappa2: usize) -> usize {
        BAYER_MSG_HEADER_BYTES + kappa2 * D * 8
    }

    /// Check every field against the registered profile it names.
    pub fn validate(&self) -> Result<(), BayerMsgError> {
        if self.profile_id == BayerCameraProfileId::DerivedZk {
            if self.layout != BayerLimbLayout::ColumnMajorLoHi {
                return Err(BayerMsgError::Layout);
            }
            if self.width < 4
                || self.height < 4
                || !self.width.is_multiple_of(2)
                || !self.height.is_multiple_of(2)
            {
                return Err(BayerMsgError::Dimensions);
            }
            if !(5..=8).contains(&self.u0.len())
                || !(12..=16).any(|k| {
                    self.profile_digest
                        == Self::derived_digest(
                            self.width as usize,
                            self.height as usize,
                            k,
                            self.u0.len(),
                        )
                })
            {
                return Err(BayerMsgError::ProfileDigest);
            }
            self.meta.validate()?;
            if !self.u0.iter().all(|e| e.0.iter().all(|c| c.0 < P)) {
                return Err(BayerMsgError::Commitment);
            }
            return Ok(());
        }
        let p = BayerCameraProfile::registered(self.profile_id);
        if self.layout != p.layout {
            return Err(BayerMsgError::Layout);
        }
        if self.profile_digest != p.digest {
            return Err(BayerMsgError::ProfileDigest);
        }
        if self.width as usize != p.width || self.height as usize != p.height {
            return Err(BayerMsgError::Dimensions);
        }
        self.meta.validate()?;
        if self.u0.len() != p.params.kappa2 || !self.u0.iter().all(|e| e.0.iter().all(|c| c.0 < P))
        {
            return Err(BayerMsgError::Commitment);
        }
        Ok(())
    }

    /// Canonical encoding, or the first invalid field.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>, BayerMsgError> {
        self.validate()?;
        let mut out = Vec::with_capacity(Self::encoded_len(self.u0.len()));
        out.extend_from_slice(BAYER_MSG_DOMAIN);
        out.push(self.profile_id as u8);
        out.push(self.layout as u8);
        out.extend_from_slice(&self.profile_digest);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.push(self.meta.cfa as u8);
        out.push(self.meta.bits);
        for b in self.meta.black {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out.extend_from_slice(&self.meta.white.to_le_bytes());
        for x in self
            .meta
            .as_shot_neutral
            .iter()
            .chain(&self.meta.color_matrix)
        {
            out.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        codec::pack_rq_slice(&self.u0, &mut out);
        debug_assert_eq!(out.len(), Self::encoded_len(self.u0.len()));
        Ok(out)
    }

    /// Canonical encoding; panics on an invalid message.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes().expect("invalid Bayer capture message")
    }

    /// Decode a canonical encoding, rejecting any malformed or inconsistent field.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BayerMsgError> {
        if bytes.len() < BAYER_MSG_HEADER_BYTES {
            return Err(BayerMsgError::Length);
        }
        let (domain, rest) = bytes.split_at(BAYER_MSG_DOMAIN.len());
        if domain != BAYER_MSG_DOMAIN {
            return Err(BayerMsgError::Domain);
        }
        let profile_id = BayerCameraProfileId::from_u8(rest[0]).ok_or(BayerMsgError::ProfileId)?;
        let kappa2 = if profile_id == BayerCameraProfileId::DerivedZk {
            let n = bytes
                .len()
                .checked_sub(BAYER_MSG_HEADER_BYTES)
                .ok_or(BayerMsgError::Length)?;
            if n % (D * 8) != 0 {
                return Err(BayerMsgError::Length);
            }
            let k = n / (D * 8);
            if !(5..=8).contains(&k) {
                return Err(BayerMsgError::Length);
            }
            k
        } else {
            BayerCameraProfile::registered(profile_id).params.kappa2
        };
        if bytes.len() != Self::encoded_len(kappa2) {
            return Err(BayerMsgError::Length);
        }
        let layout = BayerLimbLayout::from_u8(rest[1]).ok_or(BayerMsgError::Layout)?;
        let mut pos = 2usize;
        let mut take = |n: usize| {
            let s = &rest[pos..pos + n];
            pos += n;
            s
        };
        let profile_digest: [u8; 32] = take(32).try_into().unwrap();
        let width = u32::from_le_bytes(take(4).try_into().unwrap());
        let height = u32::from_le_bytes(take(4).try_into().unwrap());
        let cfa = CfaPhase::from_u8(take(1)[0]).ok_or(BayerMsgError::Cfa)?;
        let bits = take(1)[0];
        let mut black = [0u16; 4];
        for b in &mut black {
            *b = u16::from_le_bytes(take(2).try_into().unwrap());
        }
        let white = u16::from_le_bytes(take(2).try_into().unwrap());
        let mut f64s = [0f64; 12];
        for x in &mut f64s {
            *x = f64::from_bits(u64::from_le_bytes(take(8).try_into().unwrap()));
        }
        let u0 = codec::unpack_rq_slice(take(kappa2 * D * 8), kappa2)
            .ok_or(BayerMsgError::Commitment)?;
        let msg = Self {
            profile_id,
            layout,
            profile_digest,
            width,
            height,
            meta: BayerCaptureMeta {
                cfa,
                bits,
                black,
                white,
                as_shot_neutral: f64s[..3].try_into().unwrap(),
                color_matrix: f64s[3..].try_into().unwrap(),
            },
            u0,
        };
        msg.validate()?;
        Ok(msg)
    }

    /// Hedged ML-DSA-65 signature under [`BAYER_CAMERA_SIG_CTX`].
    pub fn sign(&self, sk: &mldsa::SecretKey) -> mldsa::Signature {
        mldsa::sign(sk, &self.to_bytes(), BAYER_CAMERA_SIG_CTX)
    }

    /// Deterministic ML-DSA-65 signature under [`BAYER_CAMERA_SIG_CTX`].
    pub fn sign_deterministic(&self, sk: &mldsa::SecretKey) -> mldsa::Signature {
        mldsa::sign_deterministic(sk, &self.to_bytes(), BAYER_CAMERA_SIG_CTX)
    }

    /// Verify `sig` on this message; `false` if the message is invalid.
    pub fn verify(&self, pk: &mldsa::PublicKey, sig: &mldsa::Signature) -> bool {
        self.try_to_bytes()
            .is_ok_and(|bytes| mldsa::verify(pk, &bytes, BAYER_CAMERA_SIG_CTX, sig))
    }

    /// Decode `bytes` and verify `sig` on them.
    pub fn verify_bytes(
        pk: &mldsa::PublicKey,
        bytes: &[u8],
        sig: &mldsa::Signature,
    ) -> Result<Self, BayerMsgError> {
        let msg = Self::from_bytes(bytes)?;
        if mldsa::verify(pk, bytes, BAYER_CAMERA_SIG_CTX, sig) {
            Ok(msg)
        } else {
            Err(BayerMsgError::Signature)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::greyhound;
    use crate::signer::{commit_frame_fast_zk_with_seed, trace_counter, StreamSigner};

    fn lcg_samples(n: usize, seed: u64) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 40) as u16
            })
            .collect()
    }

    /// Unregistered profile with a small geometry; only the commitment fields are meaningful.
    fn small_profile(
        width: usize,
        height: usize,
        kappa: usize,
        kappa2: usize,
        m: usize,
        r: usize,
    ) -> BayerCameraProfile {
        let mut p = BayerCameraProfile::bayer_12mp_zk();
        p.width = width;
        p.height = height;
        p.params = greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: 0xBA7E_0A00 ^ (m as u64),
            seed_b: 0xBA7E_0B00 ^ (r as u64),
            beta_sq: 0,
            linf_cap: 0,
        };
        p.seed_b_blind = [0x3Cu8; 32];
        p
    }

    /// Chunk-major witness of the frame under the profile's limb layout (the straightforward map
    /// from samples to the committed vector, zero-padded to `m * r` ring elements).
    fn reference_witness(profile: &BayerCameraProfile, samples: &[u16]) -> Vec<[u8; D]> {
        let (m, r) = (profile.params.m, profile.params.r);
        let mut f = vec![[0u8; D]; m * r];
        for (s, &b) in samples.iter().enumerate() {
            let (lo, hi) = split_sample(b);
            for (h, limb) in [lo, hi].into_iter().enumerate() {
                let l = 2 * s + h;
                let (i, c) = profile.layout.witness_position(l / D, r);
                f[i * m + c][l % D] = limb;
            }
        }
        f
    }

    /// Non-streaming reference `u_0`: the scalar two-level commitment of the witness plus the
    /// blinding term computed with full ring products.
    fn reference_u0(
        profile: &BayerCameraProfile,
        samples: &[u16],
        seed: &[u8; zk::SECRET_SEED_BYTES],
    ) -> Vec<Rq> {
        let p = &profile.params;
        let f = reference_witness(profile, samples);
        let (mut u, _) = greyhound::commit_with_threads(p, &f, 1);
        let r_cam = zk::sample_cam_blinding(seed, zk::cam_blind_cols(p.kappa2));
        let key = Aes128Key::from_seed_256(&profile.seed_b_blind);
        for (col, poly) in r_cam.iter().enumerate() {
            let mut rp = [F::ZERO; D];
            for k in 0..D {
                let c = poly[k] as i64;
                rp[k] = if c < 0 {
                    F(P - (-c) as u64)
                } else {
                    F(c as u64)
                };
            }
            for (row, u_row) in u.iter_mut().enumerate() {
                *u_row = u_row.add(&key.expand_ring_elt(row, col).mul(&Rq(rp)));
            }
        }
        u
    }

    const PATHS: [BayerKernelPath; 2] = [BayerKernelPath::ChunkMajor, BayerKernelPath::SlotMajor];

    fn stream_path(
        profile: &BayerCameraProfile,
        samples: &[u16],
        threads: usize,
        col_block: usize,
        piece: usize,
        seed: &[u8; 64],
        path: BayerKernelPath,
    ) -> Vec<Rq> {
        let mut s = BayerStreamSigner::with_path(profile, threads, col_block, path);
        for part in samples.chunks(piece.max(1)) {
            s.absorb(part);
        }
        s.absorb(&[]);
        s.finish_zk_with_seed(seed)
    }

    /// `u_0` from both kernel paths, which must agree.
    fn stream(
        profile: &BayerCameraProfile,
        samples: &[u16],
        threads: usize,
        col_block: usize,
        piece: usize,
        seed: &[u8; 64],
    ) -> Vec<Rq> {
        let [a, b] =
            PATHS.map(|p| stream_path(profile, samples, threads, col_block, piece, seed, p));
        assert!(
            a == b,
            "kernel paths disagree: threads={threads} col_block={col_block} piece={piece}"
        );
        a
    }

    #[test]
    fn bayer_split_block_matches_scalar() {
        let src = lcg_samples(1000, 7);
        let mut dst = vec![0u8; 2000];
        for start in [0usize, 1, 31, 33] {
            let n = 1000 - start;
            split_samples(&src[start..], &mut dst[..2 * n]);
            for (i, &b) in src[start..].iter().enumerate() {
                let (lo, hi) = split_sample(b);
                assert_eq!((dst[2 * i], dst[2 * i + 1]), (lo, hi));
                assert_eq!(u16::from(lo) + 128 * u16::from(hi), b & 0x3fff);
            }
        }
    }

    #[test]
    fn bayer_stream_matches_nonstreaming_reference() {
        let seed = [0x42u8; zk::SECRET_SEED_BYTES];
        // (W, H, kappa, kappa2, m, r): full capacity, a padded tail, and an odd geometry.
        let cases = [
            (32usize, 35usize, 4usize, 3usize, 7usize, 5usize),
            (30, 18, 3, 2, 4, 5),
            (26, 10, 12, 5, 3, 3),
        ];
        for &(w, h, kappa, kappa2, m, r) in &cases {
            let profile = small_profile(w, h, kappa, kappa2, m, r);
            let samples = lcg_samples(w * h, (w * h) as u64);
            let expected = reference_u0(&profile, &samples, &seed);
            // Same limbs through the frame-resident signer and the scalar streaming signer.
            let flat: Vec<u8> = reference_witness(&profile, &samples).concat();
            assert!(
                commit_frame_fast_zk_with_seed(
                    &flat,
                    &profile.params,
                    &profile.seed_b_blind,
                    &seed,
                    2
                ) == expected
            );
            let mut ss = StreamSigner::new(&profile.params);
            ss.absorb(&flat);
            assert!(ss.finish_zk_with_seed(&profile.seed_b_blind, &seed) == expected);
            for threads in [1usize, 3] {
                for col_block in [1usize, 2, 4, 512] {
                    for piece in [w, 1, 37, w * h] {
                        let got = stream(&profile, &samples, threads, col_block, piece, &seed);
                        assert!(
                            got == expected,
                            "mismatch: geometry {w}x{h} m={m} r={r} threads={threads} col_block={col_block} piece={piece}"
                        );
                    }
                }
            }
            // Bits above the 14-bit sample are masked off.
            let noisy: Vec<u16> = samples.iter().map(|&b| b | 0xC000).collect();
            assert!(stream(&profile, &noisy, 2, 2, w, &seed) == expected);
        }
    }

    #[test]
    fn bayer_stream_slot_major_flush_windows() {
        // m > CRT2_FLUSH_COLS: the slot-major accumulators persist across blocks and are flushed
        // at the exact-accumulation bound, at the end, and with a padded last block; worker
        // partitions of 1 to 7 chunks (4x, 2x and 1x kernel tails) and more threads than chunks.
        let seed = [0x17u8; zk::SECRET_SEED_BYTES];
        for &(w, h, kappa, kappa2, m, r) in &[
            (320usize, 350usize, 12usize, 5usize, 600usize, 6usize),
            (290, 270, 7, 2, 530, 5),
        ] {
            let profile = small_profile(w, h, kappa, kappa2, m, r);
            let samples = lcg_samples(w * h, (m * r) as u64);
            let expected = reference_u0(&profile, &samples, &seed);
            for &(threads, col_block) in &[(1usize, 64usize), (2, 100), (4, 512), (8, 37), (3, 1)] {
                let got = stream(&profile, &samples, threads, col_block, w, &seed);
                assert!(
                    got == expected,
                    "mismatch: m={m} r={r} threads={threads} col_block={col_block}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "exactly W * H")]
    fn bayer_stream_rejects_short_frame() {
        let profile = small_profile(30, 18, 3, 2, 4, 5);
        let mut s = BayerStreamSigner::new(&profile, 1);
        s.absorb(&lcg_samples(30 * 17, 1));
        let _ = s.finish_zk_with_seed(&[0u8; 64]);
    }

    #[test]
    #[should_panic(expected = "more samples")]
    fn bayer_stream_rejects_long_frame() {
        let profile = small_profile(30, 18, 3, 2, 4, 5);
        let mut s = BayerStreamSigner::new(&profile, 1);
        s.absorb(&lcg_samples(30 * 18 + 1, 1));
    }

    #[test]
    fn bayer_slot_major_whole_block_input_matches_rows() {
        // Whole-frame input lets the slot-major path take full column blocks straight from the
        // caller's samples; the result must equal row-by-row input on both paths.
        let profile = small_profile(64, 70, 12, 5, 30, 5);
        let n = 64 * 70;
        let seed = [0x3Cu8; 64];
        for frame in [lcg_samples(n, 7), vec![0x3fffu16; n]] {
            for (threads, col_block) in [(1, 4), (3, 4), (4, 6), (2, 9)] {
                let rows = stream(&profile, &frame, threads, col_block, 64, &seed);
                let whole = stream_path(
                    &profile,
                    &frame,
                    threads,
                    col_block,
                    n,
                    &seed,
                    BayerKernelPath::SlotMajor,
                );
                assert!(whole == rows, "threads={threads} col_block={col_block}");
            }
        }
    }

    #[test]
    fn bayer_stream_constant_trace() {
        let profile = small_profile(32, 35, 12, 5, 7, 5);
        let n = 32 * 35;
        let frames = [
            vec![0u16; n],
            vec![SAMPLE_BITS as u16; n],
            vec![0x3fffu16; n],
            lcg_samples(n, 99),
        ];
        let seeds = [[0u8; 64], [0xFFu8; 64]];
        let mut snaps = Vec::new();
        for (fi, frame) in frames.iter().enumerate() {
            for path in PATHS {
                let (_, snap) = trace_counter::with_counters(|| {
                    stream_path(&profile, frame, 1, 4, 32, &seeds[fi % 2], path)
                });
                snaps.push(snap);
            }
        }
        let p = &profile.params;
        assert_eq!(snaps[0].inner_macs, (p.m * p.r * p.kappa) as u64);
        assert_eq!(
            snaps[0].outer_macs,
            (p.r * p.kappa * DIGITS_PER_COEFF * p.kappa2) as u64
        );
        assert_eq!(
            snaps[0].blind_macs,
            (zk::cam_blind_cols(p.kappa2) * p.kappa2) as u64
        );
        for s in &snaps[1..] {
            assert_eq!(*s, snaps[0]);
        }
    }

    fn sample_meta() -> BayerCaptureMeta {
        BayerCaptureMeta {
            cfa: CfaPhase::Rggb,
            bits: 14,
            black: [512, 512, 511, 513],
            white: 16_383,
            as_shot_neutral: [0.4728, 1.0, 0.6152],
            color_matrix: [1.75, -0.5, -0.25, -0.125, 1.5, -0.375, 0.0, -0.625, 1.625],
        }
    }

    fn sample_msg(profile: &BayerCameraProfile) -> BayerSignedMsg {
        let u0 = (0..profile.params.kappa2)
            .map(|i| {
                let mut c = [F::ZERO; D];
                for (k, x) in c.iter_mut().enumerate() {
                    *x = F::from_u64(
                        (i as u64 + 1)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .rotate_left(k as u32),
                    );
                }
                Rq(c)
            })
            .collect();
        BayerSignedMsg::new(profile, sample_meta(), u0).unwrap()
    }

    #[test]
    fn bayer_msg_canonical_encoding_and_rejections() {
        use BayerMsgError as E;
        for &id in crate::bayer::REGISTERED_BAYER_CAMERA_PROFILE_IDS {
            let profile = BayerCameraProfile::registered(id);
            let msg = sample_msg(&profile);
            let bytes = msg.to_bytes();
            assert_eq!(bytes.len(), BayerSignedMsg::encoded_len(5));
            assert_eq!(bytes.len(), BAYER_MSG_DOMAIN.len() + 150 + 2_560);
            let back = BayerSignedMsg::from_bytes(&bytes).unwrap();
            assert!(back == msg);
            assert_eq!(back.to_bytes(), bytes);

            let off = BAYER_MSG_DOMAIN.len();
            let patched = |at: usize, val: &[u8]| {
                let mut b = bytes.clone();
                b[at..at + val.len()].copy_from_slice(val);
                BayerSignedMsg::from_bytes(&b)
            };
            let other_id = if id as u8 == 1 { 2u8 } else { 1 };
            assert_eq!(patched(0, b"Z").unwrap_err(), E::Domain);
            assert_eq!(patched(off, &[0]).unwrap_err(), E::ProfileId);
            assert_eq!(patched(off, &[9]).unwrap_err(), E::ProfileId);
            assert_eq!(patched(off, &[other_id]).unwrap_err(), E::ProfileDigest);
            assert_eq!(patched(off + 1, &[1]).unwrap_err(), E::Layout);
            assert_eq!(patched(off + 1, &[3]).unwrap_err(), E::Layout);
            assert_eq!(
                patched(off + 2, &[profile.digest[0] ^ 1]).unwrap_err(),
                E::ProfileDigest
            );
            assert_eq!(
                patched(off + 34, &((profile.width + 2) as u32).to_le_bytes()).unwrap_err(),
                E::Dimensions
            );
            assert_eq!(
                patched(off + 38, &((profile.height - 2) as u32).to_le_bytes()).unwrap_err(),
                E::Dimensions
            );
            assert_eq!(patched(off + 42, &[4]).unwrap_err(), E::Cfa);
            assert_eq!(patched(off + 43, &[15]).unwrap_err(), E::Bits);
            assert_eq!(patched(off + 43, &[7]).unwrap_err(), E::Bits);
            assert_eq!(patched(off + 43, &[12]).unwrap_err(), E::Levels); // white 16383 > 4095
            assert_eq!(
                patched(off + 44, &16_383u16.to_le_bytes()).unwrap_err(),
                E::Levels
            );
            assert_eq!(
                patched(off + 52, &512u16.to_le_bytes()).unwrap_err(),
                E::Levels
            );
            for bad in [f64::NAN, f64::INFINITY, 0.0, -0.0, -1.0] {
                assert_eq!(
                    patched(off + 54 + 8, &bad.to_bits().to_le_bytes()).unwrap_err(),
                    E::Neutral
                );
            }
            for bad in [f64::NAN, f64::NEG_INFINITY, -0.0] {
                assert_eq!(
                    patched(off + 78 + 8 * 6, &bad.to_bits().to_le_bytes()).unwrap_err(),
                    E::ColorMatrix
                );
            }
            assert_eq!(
                patched(off + 150 + 8, &P.to_le_bytes()).unwrap_err(),
                E::Commitment
            );
            assert_eq!(
                patched(bytes.len() - 8, &u64::MAX.to_le_bytes()).unwrap_err(),
                E::Commitment
            );
            assert_eq!(
                BayerSignedMsg::from_bytes(&bytes[..bytes.len() - 1]).unwrap_err(),
                E::Length
            );
            let mut longer = bytes.clone();
            longer.push(0);
            assert_eq!(BayerSignedMsg::from_bytes(&longer).unwrap_err(), E::Length);
            assert_eq!(
                BayerSignedMsg::from_bytes(&bytes[..10]).unwrap_err(),
                E::Length
            );
            // Valid edits decode and re-encode to the same bytes.
            let ok = patched(off + 42, &[3]).unwrap();
            assert_eq!(ok.meta.cfa, CfaPhase::Bggr);
            let mut b = bytes.clone();
            b[off + 42] = 3;
            assert_eq!(ok.to_bytes(), b);

            // Constructor-side validation of the same fields.
            let mut m2 = msg.clone();
            m2.meta.black[2] = m2.meta.white;
            assert_eq!(m2.try_to_bytes().unwrap_err(), E::Levels);
            let mut m3 = msg.clone();
            m3.u0.pop();
            assert_eq!(m3.try_to_bytes().unwrap_err(), E::Commitment);
        }
    }

    #[test]
    fn bayer_msg_signature_binds_every_byte() {
        let (pk, sk) = mldsa::keypair_from_seed(&[0x17u8; mldsa::SEED_BYTES]);
        let profile = BayerCameraProfile::bayer_30mp_zk();
        let msg = sample_msg(&profile);
        let sig = msg.sign(&sk);
        assert!(msg.verify(&pk, &sig));
        let bytes = msg.to_bytes();
        assert!(BayerSignedMsg::verify_bytes(&pk, &bytes, &sig).unwrap() == msg);
        // Changing any signed field breaks the signature (and invalid fields are rejected first).
        let mut cfa_shift = msg.clone();
        cfa_shift.meta.cfa = CfaPhase::Grbg;
        assert!(!cfa_shift.verify(&pk, &sig));
        let mut wb = msg.clone();
        wb.meta.as_shot_neutral[0] = 0.5;
        assert!(!wb.verify(&pk, &sig));
        for at in [
            0usize,
            BAYER_MSG_DOMAIN.len() + 44,
            BAYER_MSG_DOMAIN.len() + 100,
            bytes.len() - 1,
        ] {
            let mut b = bytes.clone();
            b[at] ^= 1;
            assert!(BayerSignedMsg::verify_bytes(&pk, &b, &sig).is_err());
        }
        // Context separation from the RGB camera signature.
        assert!(!mldsa::verify(&pk, &bytes, mldsa::CAMERA_SIG_CTX, &sig));
        let det = msg.sign_deterministic(&sk);
        assert!(msg.verify(&pk, &det));
    }

    /// Registered 12 MP profile end to end: row-wise streaming equals the frame-resident signer
    /// on the same limbs, and the signed message verifies.
    #[test]
    fn bayer_12mp_stream_sign_verify() {
        let profile = BayerCameraProfile::bayer_12mp_zk();
        let (w, h) = (profile.width, profile.height);
        let samples = lcg_samples(w * h, 12);
        let seed = [0x5Au8; zk::SECRET_SEED_BYTES];
        let (pk, sk) = mldsa::keypair_from_seed(&[0x29u8; mldsa::SEED_BYTES]);
        let mut s = BayerStreamSigner::new(&profile, 8);
        for row in samples.chunks(w) {
            s.absorb(row);
        }
        let (msg, sig) = s
            .finish_and_sign_with_seed(&sample_meta(), &seed, &sk)
            .unwrap();
        assert!(msg.verify(&pk, &sig));
        assert_eq!(msg.to_bytes().len(), BayerSignedMsg::encoded_len(5));
        let flat: Vec<u8> = reference_witness(&profile, &samples).concat();
        let fast =
            commit_frame_fast_zk_with_seed(&flat, &profile.params, &profile.seed_b_blind, &seed, 8);
        assert!(msg.u0 == fast);
        let slot = stream_path(
            &profile,
            &samples,
            4,
            64,
            w,
            &seed,
            BayerKernelPath::SlotMajor,
        );
        assert!(slot == fast);
        // A short frame and invalid metadata are refused before signing.
        let mut bad = sample_meta();
        bad.bits = 15;
        let mut s = BayerStreamSigner::new(&profile, 8);
        s.absorb(&samples);
        assert_eq!(
            s.finish_and_sign_with_seed(&bad, &seed, &sk).unwrap_err(),
            BayerMsgError::Bits
        );
    }
}
