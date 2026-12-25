//! Streaming `SC1` source over committed Bayer limbs `b` with weights `q = T'^T eq(rho, .)`.
//!
//! Stores one weight per sample (`q` of a high limb is `128` times its low limb's).
//! - Round `0` (the limb bit) reduces algebraically to two byte-scaled dot products
//!   `S_l = sum q * b_lo` and `S_h = sum q * b_hi`: `g(0) = S_l`, `g(1) = 128 S_h`, and
//!   `g(2) = 255 (2 S_h - S_l)`.
//! - In-ring pair rounds `1..5` fuse binding round `i` with evaluating round `i + 1` on L1-sized
//!   stack tiles, folding each worker segment of `qs` in place (zero extra heap buffers during
//!   rounds `1..3`) and compacting/shrinking `qs` before any snapshot or ring-table allocation.
//! - Binding round `5` fuses the final in-ring fold and `qscale` multiplication in place inside
//!   `qs`, computes the 64-byte limb dot products into `dense_b`, and evaluates round `6`.
//! - Dense ring rounds `6..ell_v` fold `(qs, dense_b)` in place via stack tiles and evaluate
//!   round `i + 1` in the same pass, skipping trailing zero padding beyond the active ring count.

use super::{DevelopOp, LIMB_RADIX, RING_D, SAMPLES_PER_RING};
use crate::fext::{ExtField, ExtProdAcc, Fq4, Fq4Acc};
use crate::field::F;
use crate::sumcheck_ext::{eq_table_ext, Sc1Source};

/// Coefficient bits of a ring element (bound before the per-ring tables are materialized).
const IN_RING_ROUNDS: usize = 6;
/// Rings processed per L1-resident tile (`32 * 16 * 32 B = 16 KiB` per stack tile).
const RING_TILE: usize = 32;
/// Next-round pairs processed per L1-resident stack tile in dense rounds (`256 * 2 * 32 B = 16 KiB`).
const DENSE_TILE_J: usize = 256;

/// AArch64 kernel selection for `DevelopSc1`: two-lane NEON on cores with an iterative 64-bit
/// multiplier (`cfg(zkd_slow_mul64)`) and 4-way interleaved scalar (`Ilp4`) otherwise.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum A64Sc1Mode {
    #[cfg(test)]
    Old,
    Ilp4,
    Neon,
}

#[cfg(all(target_arch = "aarch64", test))]
thread_local! {
    static TEST_A64_SC1_MODE: std::cell::Cell<Option<A64Sc1Mode>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(target_arch = "aarch64", test))]
pub(crate) fn with_a64_sc1_mode<R>(mode: A64Sc1Mode, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<A64Sc1Mode>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_A64_SC1_MODE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_A64_SC1_MODE.with(|c| c.replace(Some(mode)));
    let _g = Guard(prev);
    f()
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn a64_sc1_mode() -> A64Sc1Mode {
    #[cfg(test)]
    if let Some(m) = TEST_A64_SC1_MODE.with(|c| c.get()) {
        return m;
    }
    if cfg!(zkd_slow_mul64) {
        A64Sc1Mode::Neon
    } else {
        A64Sc1Mode::Ilp4
    }
}

/// Streaming `SC1` source over the committed limbs `b` with weights `q = T'^T eq(rho, .)`.
pub struct DevelopSc1<'a> {
    f: &'a [[u8; RING_D]],
    qs: Vec<Fq4>,
    /// Six `r_0`-independent Round-0 / Round-1 limb pair sums `(A_0l, A_1l, C_l, A_0h, A_1h, C_h)`
    /// accumulated during `build_q_samples_with_r01` while `row_out` is hot in L1D.
    r01_acc: [Fq4; 6],
    /// Disjoint `(ring_lo, ring_hi, qs_offset)` segments used for in-place parallel `qs` folding.
    segs: Vec<(usize, usize, usize)>,
    /// Factor `1 + 127 r_0` of the folded weights after the limb round.
    qscale: Fq4,
    /// Last round polynomial `[g(0), g(1), g(2)]`, used to advance the running claim `g(r)`.
    last_poly: [Fq4; 3],
    /// Current round's known sum `g(0) + g(1)`, allowing rounds `>= 2` to skip evaluating `g(1)`.
    claim: Fq4,
    ell_v: usize,
    rs: Vec<Fq4>,
    /// Folded limb ring values for rounds `6..ell_v` (`qs` holds the corresponding `q` table in place).
    dense_b: Vec<Fq4>,
    dense_active: usize,
    /// Round polynomial precomputed during the preceding `bind` pass.
    cached_poly: Option<[Fq4; 3]>,
    threads: usize,
    peak: usize,
    /// Number `a` of pair bits after which the folded weights are kept, and the kept table.
    snap_bits: Option<usize>,
    snapshot: Vec<Fq4>,
}

/// Evaluate a degree-2 polynomial given by its values `[g(0), g(1), g(2)]` at point `r`.
#[inline]
pub(crate) fn eval_quad_012(g: [Fq4; 3], r: Fq4) -> Fq4 {
    const INV2: F = F(crate::field::P.div_ceil(2));
    let c2 = g[0].add(g[2]).sub(g[1].add(g[1])).mul_f(INV2);
    let c1 = g[1].sub(g[0]).sub(c2);
    g[0].add(r.mul(c1.add(r.mul(c2))))
}

#[inline]
fn sum2(parts: Vec<[Fq4; 2]>) -> [Fq4; 2] {
    parts.into_iter().fold([Fq4::ZERO; 2], |a, p| [a[0].add(p[0]), a[1].add(p[1])])
}

/// Reduce eight `u64` 32-bit-half accumulators (`[c0_lo, c0_hi, ..., c3_lo, c3_hi]`) to canonical `Fq4`.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
#[inline(always)]
fn reduce_u64_halves(h: &[u64; 8]) -> Fq4 {
    let c: [F; 4] = core::array::from_fn(|j| {
        let lo = h[2 * j] as u128;
        let hi = h[2 * j + 1] as u128;
        F(crate::field::reduce128_pub(lo + (hi << 32)))
    });
    Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
}

/// Per-task accumulator for the six `r_0`-independent Round-0 / Round-1 pair sums
/// `(A_0l, A_1l, C_l, A_0h, A_1h, C_h)` fused into `build_q_samples_with_r01`.
pub(crate) struct R01PairAcc {
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    u64_acc: [[u64; 8]; 6],
    scalar_acc: [Fq4Acc; 6],
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    tot: [Fq4; 6],
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    pairs_buf: usize,
    mode: R01AccMode,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum R01AccMode {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    Ifma,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon,
    Scalar,
}

#[inline]
fn r01_add_slice_scalar(acc: &mut [Fq4Acc; 6], qs: &[Fq4], limbs: &[u8]) {
    let n_pairs = qs.len() / 2;
    debug_assert_eq!(qs.len(), 2 * n_pairs);
    debug_assert_eq!(limbs.len(), 4 * n_pairs);
    for u in 0..n_pairs {
        let (q0, q1) = (qs[2 * u], qs[2 * u + 1]);
        let (bl0, bh0, bl1, bh1) =
            (limbs[4 * u], limbs[4 * u + 1], limbs[4 * u + 2], limbs[4 * u + 3]);
        acc[0].mac_u8(q0, bl0);
        acc[1].mac_u8(q1, bl1);
        acc[2].mac_u8(q0, bl1);
        acc[2].mac_u8(q1, bl0);
        acc[3].mac_u8(q0, bh0);
        acc[4].mac_u8(q1, bh1);
        acc[5].mac_u8(q0, bh1);
        acc[5].mac_u8(q1, bh0);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn r01_add_slice_ifma(acc: &mut [[u64; 8]; 6], qs: &[Fq4], limbs: &[u8]) {
    use core::arch::x86_64::*;
    let n_pairs = qs.len() / 2;
    debug_assert_eq!(qs.len(), 2 * n_pairs);
    assert!(limbs.len() >= 4 * n_pairs);
    let mut a0 = _mm512_loadu_si512(acc[0].as_ptr() as *const __m512i);
    let mut a1 = _mm512_loadu_si512(acc[1].as_ptr() as *const __m512i);
    let mut a2 = _mm512_loadu_si512(acc[2].as_ptr() as *const __m512i);
    let mut a3 = _mm512_loadu_si512(acc[3].as_ptr() as *const __m512i);
    let mut a4 = _mm512_loadu_si512(acc[4].as_ptr() as *const __m512i);
    let mut a5 = _mm512_loadu_si512(acc[5].as_ptr() as *const __m512i);
    let qp = qs.as_ptr() as *const __m256i;
    let lp = limbs.as_ptr();
    for u in 0..n_pairs {
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(qp.add(2 * u)));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(qp.add(2 * u + 1)));
        let bl0 = _mm512_set1_epi64(u64::from(*lp.add(4 * u)) as i64);
        let bh0 = _mm512_set1_epi64(u64::from(*lp.add(4 * u + 1)) as i64);
        let bl1 = _mm512_set1_epi64(u64::from(*lp.add(4 * u + 2)) as i64);
        let bh1 = _mm512_set1_epi64(u64::from(*lp.add(4 * u + 3)) as i64);
        a0 = _mm512_madd52lo_epu64(a0, v0, bl0);
        a1 = _mm512_madd52lo_epu64(a1, v1, bl1);
        a2 = _mm512_madd52lo_epu64(a2, v0, bl1);
        a2 = _mm512_madd52lo_epu64(a2, v1, bl0);
        a3 = _mm512_madd52lo_epu64(a3, v0, bh0);
        a4 = _mm512_madd52lo_epu64(a4, v1, bh1);
        a5 = _mm512_madd52lo_epu64(a5, v0, bh1);
        a5 = _mm512_madd52lo_epu64(a5, v1, bh0);
    }
    _mm512_storeu_si512(acc[0].as_mut_ptr() as *mut __m512i, a0);
    _mm512_storeu_si512(acc[1].as_mut_ptr() as *mut __m512i, a1);
    _mm512_storeu_si512(acc[2].as_mut_ptr() as *mut __m512i, a2);
    _mm512_storeu_si512(acc[3].as_mut_ptr() as *mut __m512i, a3);
    _mm512_storeu_si512(acc[4].as_mut_ptr() as *mut __m512i, a4);
    _mm512_storeu_si512(acc[5].as_mut_ptr() as *mut __m512i, a5);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn r01_add_slice_avx2(acc: &mut [[u64; 8]; 6], qs: &[Fq4], limbs: &[u8]) {
    use core::arch::x86_64::*;
    let n_pairs = qs.len() / 2;
    debug_assert_eq!(qs.len(), 2 * n_pairs);
    assert!(limbs.len() >= 4 * n_pairs);
    let qp = qs.as_ptr() as *const __m128i;
    let lp = limbs.as_ptr();
    // Split into two 6-accumulator passes (`k = 0..3` low limbs, `k = 3..6` high limbs) to stay
    // at 12 live YMMs (zero register spills, vs 20 live YMMs in a single pass).
    for (half, limb_off) in [(0usize, 0usize), (3usize, 1usize)] {
        let mut lo = [_mm256_setzero_si256(); 3];
        let mut hi = [_mm256_setzero_si256(); 3];
        for j in 0..3 {
            let p = acc[half + j].as_ptr() as *const __m256i;
            lo[j] = _mm256_loadu_si256(p);
            hi[j] = _mm256_loadu_si256(p.add(1));
        }
        for u in 0..n_pairs {
            let v0l = _mm256_cvtepu32_epi64(_mm_loadu_si128(qp.add(4 * u)));
            let v0h = _mm256_cvtepu32_epi64(_mm_loadu_si128(qp.add(4 * u + 1)));
            let v1l = _mm256_cvtepu32_epi64(_mm_loadu_si128(qp.add(4 * u + 2)));
            let v1h = _mm256_cvtepu32_epi64(_mm_loadu_si128(qp.add(4 * u + 3)));
            let b0 = _mm256_set1_epi32(i32::from(*lp.add(4 * u + limb_off)));
            let b1 = _mm256_set1_epi32(i32::from(*lp.add(4 * u + 2 + limb_off)));
            lo[0] = _mm256_add_epi64(lo[0], _mm256_mul_epu32(v0l, b0));
            hi[0] = _mm256_add_epi64(hi[0], _mm256_mul_epu32(v0h, b0));
            lo[1] = _mm256_add_epi64(lo[1], _mm256_mul_epu32(v1l, b1));
            hi[1] = _mm256_add_epi64(hi[1], _mm256_mul_epu32(v1h, b1));
            lo[2] = _mm256_add_epi64(lo[2], _mm256_mul_epu32(v0l, b1));
            hi[2] = _mm256_add_epi64(hi[2], _mm256_mul_epu32(v0h, b1));
            lo[2] = _mm256_add_epi64(lo[2], _mm256_mul_epu32(v1l, b0));
            hi[2] = _mm256_add_epi64(hi[2], _mm256_mul_epu32(v1h, b0));
        }
        for j in 0..3 {
            let p = acc[half + j].as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(p, lo[j]);
            _mm256_storeu_si256(p.add(1), hi[j]);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn r01_add_slice_neon(acc: &mut [[u64; 8]; 6], qs: &[Fq4], limbs: &[u8]) {
    use core::arch::aarch64::*;
    let n_pairs = qs.len() / 2;
    debug_assert_eq!(qs.len(), 2 * n_pairs);
    assert!(limbs.len() >= 4 * n_pairs);
    let mut a = [[vdupq_n_u64(0); 4]; 6];
    for k in 0..6 {
        let p = acc[k].as_ptr();
        for j in 0..4 {
            a[k][j] = vld1q_u64(p.add(2 * j));
        }
    }
    let qp = qs.as_ptr() as *const u32;
    let lp = limbs.as_ptr();
    for u in 0..n_pairs {
        let bl0 = *lp.add(4 * u) as u32;
        let bh0 = *lp.add(4 * u + 1) as u32;
        let bl1 = *lp.add(4 * u + 2) as u32;
        let bh1 = *lp.add(4 * u + 3) as u32;
        let x0 = vld1q_u32(qp.add(16 * u));
        let x1 = vld1q_u32(qp.add(16 * u + 4));
        let x0l = vget_low_u32(x0);
        let x1l = vget_low_u32(x1);
        a[0][0] = vmlal_n_u32(a[0][0], x0l, bl0);
        a[0][1] = vmlal_high_n_u32(a[0][1], x0, bl0);
        a[0][2] = vmlal_n_u32(a[0][2], x1l, bl0);
        a[0][3] = vmlal_high_n_u32(a[0][3], x1, bl0);
        a[2][0] = vmlal_n_u32(a[2][0], x0l, bl1);
        a[2][1] = vmlal_high_n_u32(a[2][1], x0, bl1);
        a[2][2] = vmlal_n_u32(a[2][2], x1l, bl1);
        a[2][3] = vmlal_high_n_u32(a[2][3], x1, bl1);
        a[3][0] = vmlal_n_u32(a[3][0], x0l, bh0);
        a[3][1] = vmlal_high_n_u32(a[3][1], x0, bh0);
        a[3][2] = vmlal_n_u32(a[3][2], x1l, bh0);
        a[3][3] = vmlal_high_n_u32(a[3][3], x1, bh0);
        a[5][0] = vmlal_n_u32(a[5][0], x0l, bh1);
        a[5][1] = vmlal_high_n_u32(a[5][1], x0, bh1);
        a[5][2] = vmlal_n_u32(a[5][2], x1l, bh1);
        a[5][3] = vmlal_high_n_u32(a[5][3], x1, bh1);

        let y0 = vld1q_u32(qp.add(16 * u + 8));
        let y1 = vld1q_u32(qp.add(16 * u + 12));
        let y0l = vget_low_u32(y0);
        let y1l = vget_low_u32(y1);
        a[1][0] = vmlal_n_u32(a[1][0], y0l, bl1);
        a[1][1] = vmlal_high_n_u32(a[1][1], y0, bl1);
        a[1][2] = vmlal_n_u32(a[1][2], y1l, bl1);
        a[1][3] = vmlal_high_n_u32(a[1][3], y1, bl1);
        a[2][0] = vmlal_n_u32(a[2][0], y0l, bl0);
        a[2][1] = vmlal_high_n_u32(a[2][1], y0, bl0);
        a[2][2] = vmlal_n_u32(a[2][2], y1l, bl0);
        a[2][3] = vmlal_high_n_u32(a[2][3], y1, bl0);
        a[4][0] = vmlal_n_u32(a[4][0], y0l, bh1);
        a[4][1] = vmlal_high_n_u32(a[4][1], y0, bh1);
        a[4][2] = vmlal_n_u32(a[4][2], y1l, bh1);
        a[4][3] = vmlal_high_n_u32(a[4][3], y1, bh1);
        a[5][0] = vmlal_n_u32(a[5][0], y0l, bh0);
        a[5][1] = vmlal_high_n_u32(a[5][1], y0, bh0);
        a[5][2] = vmlal_n_u32(a[5][2], y1l, bh0);
        a[5][3] = vmlal_high_n_u32(a[5][3], y1, bh0);
    }
    for k in 0..6 {
        let p = acc[k].as_mut_ptr();
        for j in 0..4 {
            vst1q_u64(p.add(2 * j), a[k][j]);
        }
    }
}

impl R01PairAcc {
    #[inline]
    pub(crate) fn new() -> Self {
        let mode = Self::detect_mode();
        Self::with_mode(mode)
    }

    #[inline]
    fn detect_mode() -> R01AccMode {
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            return R01AccMode::Ifma;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            return R01AccMode::Avx2;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if a64_sc1_mode() == A64Sc1Mode::Neon {
            return R01AccMode::Neon;
        }
        R01AccMode::Scalar
    }

    #[inline]
    fn with_mode(mode: R01AccMode) -> Self {
        Self {
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            u64_acc: [[0u64; 8]; 6],
            scalar_acc: [Fq4Acc::ZERO; 6],
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            tot: [Fq4::ZERO; 6],
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            pairs_buf: 0,
            mode,
        }
    }

    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    #[inline]
    fn flush_u64(&mut self) {
        if self.pairs_buf == 0 {
            return;
        }
        for k in 0..6 {
            self.tot[k] = self.tot[k].add(reduce_u64_halves(&self.u64_acc[k]));
            self.u64_acc[k] = [0u64; 8];
        }
        self.pairs_buf = 0;
    }

    #[inline]
    pub(crate) fn add_slice(&mut self, qs: &[Fq4], limbs: &[u8]) {
        let n_pairs = qs.len() / 2;
        if n_pairs == 0 {
            return;
        }
        match self.mode {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            R01AccMode::Ifma => {
                // `1024 * 510 * (2^32 - 1) < 2^51 < 2^52`: zero 52-bit overflow even for u8=255.
                const FLUSH_PAIRS: usize = 1024;
                let mut off = 0usize;
                while off < n_pairs {
                    if self.pairs_buf >= FLUSH_PAIRS {
                        self.flush_u64();
                    }
                    let take = (FLUSH_PAIRS - self.pairs_buf).min(n_pairs - off);
                    // SAFETY: `R01AccMode::Ifma` selected only when `ifma_allowed()` is true.
                    unsafe {
                        r01_add_slice_ifma(
                            &mut self.u64_acc,
                            &qs[2 * off..2 * (off + take)],
                            &limbs[4 * off..4 * (off + take)],
                        );
                    }
                    self.pairs_buf += take;
                    off += take;
                }
            }
            #[cfg(target_arch = "x86_64")]
            R01AccMode::Avx2 => {
                const FLUSH_PAIRS: usize = 1 << 20;
                if self.pairs_buf + n_pairs > FLUSH_PAIRS {
                    self.flush_u64();
                }
                // SAFETY: `R01AccMode::Avx2` selected only when `avx2_allowed()` is true.
                unsafe { r01_add_slice_avx2(&mut self.u64_acc, qs, limbs) };
                self.pairs_buf += n_pairs;
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            R01AccMode::Neon => {
                const FLUSH_PAIRS: usize = 1 << 20;
                if self.pairs_buf + n_pairs > FLUSH_PAIRS {
                    self.flush_u64();
                }
                // SAFETY: NEON is mandatory on AArch64.
                unsafe { r01_add_slice_neon(&mut self.u64_acc, qs, limbs) };
                self.pairs_buf += n_pairs;
            }
            R01AccMode::Scalar => r01_add_slice_scalar(&mut self.scalar_acc, qs, limbs),
        }
    }

    #[inline]
    pub(crate) fn finish(#[allow(unused_mut)] mut self) -> [Fq4; 6] {
        match self.mode {
            R01AccMode::Scalar => self.scalar_acc.map(Fq4Acc::reduce),
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            _ => {
                self.flush_u64();
                self.tot
            }
        }
    }
}

/// Shifted non-negative multiplier offset for `2 * b1 + IN_RING_SHIFT - b0` in factored Rounds 2–5.
/// `256` keeps the multiplier strictly positive in `[1, 766]` for any `u8` byte input.
const IN_RING_SHIFT: u64 = 256;

/// Base-field factored Round 2–5 accumulator for `W in {4, 8, 16, 32}`:
/// accumulates `T0[s] = sum q0 * b0[s]`, `T2s[s] = sum (2 q1 - q0) * (2 b1[s] + 256 - b0[s])`,
/// and `S_q2 = sum (2 q1 - q0)` across tiles of rings, replacing `O(N)` `Fq4 x Fq4` evaluations
/// with `W` final contractions against `eq_tab`.
struct InRingFactoredAcc<const W: usize> {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    ifma_t0: [[u64; 8]; W],
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    ifma_t2s: [[u64; 8]; W],
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    vec4_t0: Vec<[[u64; 4]; 8]>,
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    vec4_t2s: Vec<[[u64; 4]; 8]>,
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    tot_t0: [Fq4; W],
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    tot_t2s: [Fq4; W],
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    pairs_buf: usize,
    scalar_t0: [Fq4Acc; W],
    scalar_t2s: [Fq4Acc; W],
    sq2: Fq4Acc,
    mode: R01AccMode,
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn in_ring_add_tile_ifma<const W: usize>(
    t0: &mut [[u64; 8]; W],
    t2s: &mut [[u64; 8]; W],
    q_tile: &[Fq4],
    q2_tile: &[Fq4],
    f_rings: &[[u8; RING_D]],
) {
    use core::arch::x86_64::*;
    let per_next = RING_D / W;
    let pairs_per_ring = per_next / 2;
    let cnt = f_rings.len();
    let mut s_blk = 0usize;
    while s_blk < W {
        let s_len = (W - s_blk).min(8);
        let z = _mm512_setzero_si512();
        let mut a0 = [z; 8];
        let mut a2 = [z; 8];
        for k in 0..s_len {
            a0[k] = _mm512_loadu_si512(t0[s_blk + k].as_ptr() as *const __m512i);
            a2[k] = _mm512_loadu_si512(t2s[s_blk + k].as_ptr() as *const __m512i);
        }
        let mut pi = 0usize;
        for (t, ring) in f_rings.iter().enumerate().take(cnt) {
            let fp = ring.as_ptr();
            for u in 0..pairs_per_ring {
                let q0_p = q_tile.as_ptr().add(t * per_next + 2 * u) as *const __m256i;
                let q2_p = q2_tile.as_ptr().add(pi) as *const __m256i;
                let vq0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(q0_p));
                let vq2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(q2_p));
                let b0p = fp.add(2 * u * W + s_blk);
                let b1p = fp.add((2 * u + 1) * W + s_blk);
                for k in 0..s_len {
                    let b0 = u64::from(*b0p.add(k));
                    let b1 = u64::from(*b1p.add(k));
                    let m = 2 * b1 + IN_RING_SHIFT - b0;
                    a0[k] = _mm512_madd52lo_epu64(a0[k], vq0, _mm512_set1_epi64(b0 as i64));
                    a2[k] = _mm512_madd52lo_epu64(a2[k], vq2, _mm512_set1_epi64(m as i64));
                }
                pi += 1;
            }
        }
        for k in 0..s_len {
            _mm512_storeu_si512(t0[s_blk + k].as_mut_ptr() as *mut __m512i, a0[k]);
            _mm512_storeu_si512(t2s[s_blk + k].as_mut_ptr() as *mut __m512i, a2[k]);
        }
        s_blk += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn in_ring_add_tile_avx2<const W: usize>(
    t0: &mut [[[u64; 4]; 8]],
    t2s: &mut [[[u64; 4]; 8]],
    q_tile: &[Fq4],
    q2_tile: &[Fq4],
    f_rings: &[[u8; RING_D]],
) {
    use core::arch::x86_64::*;
    let per_next = RING_D / W;
    let pairs_per_ring = per_next / 2;
    let cnt = f_rings.len();
    let n_grp = W / 4;
    let c_shift = _mm256_set1_epi64x(IN_RING_SHIFT as i64);
    for grp in 0..n_grp {
        let s_off = grp * 4;
        // Pass 1: T0[s_off..s_off+4] += q0 * b0[s_off..s_off+4].
        let mut a = [_mm256_setzero_si256(); 8];
        for k in 0..8 {
            a[k] = _mm256_loadu_si256(t0[grp][k].as_ptr() as *const __m256i);
        }
        for (t, ring) in f_rings.iter().enumerate().take(cnt) {
            let fp = ring.as_ptr();
            for u in 0..pairs_per_ring {
                let raw0 = core::ptr::read_unaligned(fp.add(2 * u * W + s_off) as *const i32);
                let vb0 = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(raw0));
                let ep = q_tile.as_ptr().add(t * per_next + 2 * u) as *const u32;
                for k in 0..8 {
                    let ek = _mm256_set1_epi32(*ep.add(k) as i32);
                    a[k] = _mm256_add_epi64(a[k], _mm256_mul_epu32(vb0, ek));
                }
            }
        }
        for k in 0..8 {
            _mm256_storeu_si256(t0[grp][k].as_mut_ptr() as *mut __m256i, a[k]);
        }

        // Pass 2: T2s[s_off..s_off+4] += q2 * (2 * b1 + 256 - b0).
        for k in 0..8 {
            a[k] = _mm256_loadu_si256(t2s[grp][k].as_ptr() as *const __m256i);
        }
        let mut pi = 0usize;
        for ring in f_rings.iter().take(cnt) {
            let fp = ring.as_ptr();
            for u in 0..pairs_per_ring {
                let raw0 = core::ptr::read_unaligned(fp.add(2 * u * W + s_off) as *const i32);
                let raw1 = core::ptr::read_unaligned(fp.add((2 * u + 1) * W + s_off) as *const i32);
                let vb0 = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(raw0));
                let vb1 = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(raw1));
                let vm = _mm256_sub_epi64(_mm256_add_epi64(_mm256_add_epi64(vb1, vb1), c_shift), vb0);
                let ep = q2_tile.as_ptr().add(pi) as *const u32;
                for k in 0..8 {
                    let ek = _mm256_set1_epi32(*ep.add(k) as i32);
                    a[k] = _mm256_add_epi64(a[k], _mm256_mul_epu32(vm, ek));
                }
                pi += 1;
            }
        }
        for k in 0..8 {
            _mm256_storeu_si256(t2s[grp][k].as_mut_ptr() as *mut __m256i, a[k]);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn in_ring_add_tile_neon<const W: usize>(
    t0: &mut [[[u64; 4]; 8]],
    t2s: &mut [[[u64; 4]; 8]],
    q_tile: &[Fq4],
    q2_tile: &[Fq4],
    f_rings: &[[u8; RING_D]],
) {
    use core::arch::aarch64::*;
    let per_next = RING_D / W;
    let pairs_per_ring = per_next / 2;
    let cnt = f_rings.len();
    let n_grp = W / 4;
    let c_shift = vdupq_n_u32(IN_RING_SHIFT as u32);
    for grp in 0..n_grp {
        let s_off = grp * 4;
        // Pass 1: T0[s_off..s_off+4] += q0 * b0[s_off..s_off+4] (19 live Q-regs).
        let mut a0 = [vdupq_n_u64(0); 8];
        let mut a1 = [vdupq_n_u64(0); 8];
        for k in 0..8 {
            a0[k] = vld1q_u64(t0[grp][k].as_ptr());
            a1[k] = vld1q_u64(t0[grp][k].as_ptr().add(2));
        }
        for (t, ring) in f_rings.iter().enumerate().take(cnt) {
            let fp = ring.as_ptr();
            for u in 0..pairs_per_ring {
                let raw0 = core::ptr::read_unaligned(fp.add(2 * u * W + s_off) as *const u32);
                let b8 = vreinterpret_u8_u32(vdup_n_u32(raw0));
                let b32 = vmovl_u16(vget_low_u16(vmovl_u8(b8)));
                let b_lo = vget_low_u32(b32);
                let ep = q_tile.as_ptr().add(t * per_next + 2 * u) as *const u32;
                let e0 = vld1q_u32(ep);
                let e1 = vld1q_u32(ep.add(4));
                a0[0] = vmlal_laneq_u32::<0>(a0[0], b_lo, e0);
                a1[0] = vmlal_high_laneq_u32::<0>(a1[0], b32, e0);
                a0[1] = vmlal_laneq_u32::<1>(a0[1], b_lo, e0);
                a1[1] = vmlal_high_laneq_u32::<1>(a1[1], b32, e0);
                a0[2] = vmlal_laneq_u32::<2>(a0[2], b_lo, e0);
                a1[2] = vmlal_high_laneq_u32::<2>(a1[2], b32, e0);
                a0[3] = vmlal_laneq_u32::<3>(a0[3], b_lo, e0);
                a1[3] = vmlal_high_laneq_u32::<3>(a1[3], b32, e0);
                a0[4] = vmlal_laneq_u32::<0>(a0[4], b_lo, e1);
                a1[4] = vmlal_high_laneq_u32::<0>(a1[4], b32, e1);
                a0[5] = vmlal_laneq_u32::<1>(a0[5], b_lo, e1);
                a1[5] = vmlal_high_laneq_u32::<1>(a1[5], b32, e1);
                a0[6] = vmlal_laneq_u32::<2>(a0[6], b_lo, e1);
                a1[6] = vmlal_high_laneq_u32::<2>(a1[6], b32, e1);
                a0[7] = vmlal_laneq_u32::<3>(a0[7], b_lo, e1);
                a1[7] = vmlal_high_laneq_u32::<3>(a1[7], b32, e1);
            }
        }
        for k in 0..8 {
            vst1q_u64(t0[grp][k].as_mut_ptr(), a0[k]);
            vst1q_u64(t0[grp][k].as_mut_ptr().add(2), a1[k]);
        }

        // Pass 2: T2s[s_off..s_off+4] += q2 * (2 * b1 + 256 - b0) (20 live Q-regs).
        for k in 0..8 {
            a0[k] = vld1q_u64(t2s[grp][k].as_ptr());
            a1[k] = vld1q_u64(t2s[grp][k].as_ptr().add(2));
        }
        let mut pi = 0usize;
        for ring in f_rings.iter().take(cnt) {
            let fp = ring.as_ptr();
            for u in 0..pairs_per_ring {
                let raw0 = core::ptr::read_unaligned(fp.add(2 * u * W + s_off) as *const u32);
                let raw1 = core::ptr::read_unaligned(fp.add((2 * u + 1) * W + s_off) as *const u32);
                let b0_32 = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(raw0)))));
                let b1_32 = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(raw1)))));
                let m32 = vsubq_u32(vaddq_u32(vaddq_u32(b1_32, b1_32), c_shift), b0_32);
                let m_lo = vget_low_u32(m32);
                let ep = q2_tile.as_ptr().add(pi) as *const u32;
                let e0 = vld1q_u32(ep);
                let e1 = vld1q_u32(ep.add(4));
                a0[0] = vmlal_laneq_u32::<0>(a0[0], m_lo, e0);
                a1[0] = vmlal_high_laneq_u32::<0>(a1[0], m32, e0);
                a0[1] = vmlal_laneq_u32::<1>(a0[1], m_lo, e0);
                a1[1] = vmlal_high_laneq_u32::<1>(a1[1], m32, e0);
                a0[2] = vmlal_laneq_u32::<2>(a0[2], m_lo, e0);
                a1[2] = vmlal_high_laneq_u32::<2>(a1[2], m32, e0);
                a0[3] = vmlal_laneq_u32::<3>(a0[3], m_lo, e0);
                a1[3] = vmlal_high_laneq_u32::<3>(a1[3], m32, e0);
                a0[4] = vmlal_laneq_u32::<0>(a0[4], m_lo, e1);
                a1[4] = vmlal_high_laneq_u32::<0>(a1[4], m32, e1);
                a0[5] = vmlal_laneq_u32::<1>(a0[5], m_lo, e1);
                a1[5] = vmlal_high_laneq_u32::<1>(a1[5], m32, e1);
                a0[6] = vmlal_laneq_u32::<2>(a0[6], m_lo, e1);
                a1[6] = vmlal_high_laneq_u32::<2>(a1[6], m32, e1);
                a0[7] = vmlal_laneq_u32::<3>(a0[7], m_lo, e1);
                a1[7] = vmlal_high_laneq_u32::<3>(a1[7], m32, e1);
                pi += 1;
            }
        }
        for k in 0..8 {
            vst1q_u64(t2s[grp][k].as_mut_ptr(), a0[k]);
            vst1q_u64(t2s[grp][k].as_mut_ptr().add(2), a1[k]);
        }
    }
}

impl<const W: usize> InRingFactoredAcc<W> {
    #[inline]
    fn new() -> Self {
        Self::with_mode(R01PairAcc::detect_mode())
    }

    #[inline]
    fn with_mode(mode: R01AccMode) -> Self {
        const { assert!(W == 4 || W == 8 || W == 16 || W == 32) };
        #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
        let need_vec4 = {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            let is_ifma = mode == R01AccMode::Ifma;
            #[cfg(not(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            )))]
            let is_ifma = false;
            mode != R01AccMode::Scalar && !is_ifma
        };
        Self {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            ifma_t0: [[0u64; 8]; W],
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            ifma_t2s: [[0u64; 8]; W],
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            vec4_t0: if need_vec4 { vec![[[0u64; 4]; 8]; W / 4] } else { Vec::new() },
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            vec4_t2s: if need_vec4 { vec![[[0u64; 4]; 8]; W / 4] } else { Vec::new() },
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            tot_t0: [Fq4::ZERO; W],
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            tot_t2s: [Fq4::ZERO; W],
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            pairs_buf: 0,
            scalar_t0: [Fq4Acc::ZERO; W],
            scalar_t2s: [Fq4Acc::ZERO; W],
            sq2: Fq4Acc::ZERO,
            mode,
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    #[inline]
    fn flush_ifma(&mut self) {
        if self.pairs_buf == 0 {
            return;
        }
        for s in 0..W {
            self.tot_t0[s] = self.tot_t0[s].add(reduce_u64_halves(&self.ifma_t0[s]));
            self.tot_t2s[s] = self.tot_t2s[s].add(reduce_u64_halves(&self.ifma_t2s[s]));
            self.ifma_t0[s] = [0u64; 8];
            self.ifma_t2s[s] = [0u64; 8];
        }
        self.pairs_buf = 0;
    }

    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    #[inline]
    fn flush_vec4(&mut self) {
        if self.pairs_buf == 0 {
            return;
        }
        for grp in 0..(W / 4) {
            for lane in 0..4 {
                let s = grp * 4 + lane;
                let h0: [u64; 8] = core::array::from_fn(|k| self.vec4_t0[grp][k][lane]);
                let h2: [u64; 8] = core::array::from_fn(|k| self.vec4_t2s[grp][k][lane]);
                self.tot_t0[s] = self.tot_t0[s].add(reduce_u64_halves(&h0));
                self.tot_t2s[s] = self.tot_t2s[s].add(reduce_u64_halves(&h2));
            }
            self.vec4_t0[grp] = [[0u64; 4]; 8];
            self.vec4_t2s[grp] = [[0u64; 4]; 8];
        }
        self.pairs_buf = 0;
    }

    #[inline]
    fn add_tile(&mut self, q_tile: &[Fq4], f_rings: &[[u8; RING_D]]) {
        let per_next = RING_D / W;
        let pairs_per_ring = per_next / 2;
        let cnt = f_rings.len();
        let tile_pairs = cnt * pairs_per_ring;
        if tile_pairs == 0 {
            return;
        }
        debug_assert!(tile_pairs <= RING_TILE * 8);
        debug_assert_eq!(q_tile.len(), cnt * per_next);

        if self.mode == R01AccMode::Scalar {
            for (t, ring) in f_rings.iter().enumerate().take(cnt) {
                for u in 0..pairs_per_ring {
                    let q0 = q_tile[t * per_next + 2 * u];
                    let q1 = q_tile[t * per_next + 2 * u + 1];
                    let q2 = q1.add(q1).sub(q0);
                    self.sq2.add_ext(q2);
                    let b0 = &ring[2 * u * W..(2 * u + 1) * W];
                    let b1 = &ring[(2 * u + 1) * W..(2 * u + 2) * W];
                    for s in 0..W {
                        let v0 = u64::from(b0[s]);
                        let v1 = u64::from(b1[s]);
                        self.scalar_t0[s].mac_small(q0, v0);
                        self.scalar_t2s[s].mac_small(q2, 2 * v1 + IN_RING_SHIFT - v0);
                    }
                }
            }
        } else {
            // Precompute `q2 = 2 * q1 - q0` once per tile and accumulate `S_q2`.
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            {
            let mut q2_buf = [Fq4::ZERO; RING_TILE * 8];
            let mut pi = 0usize;
            for t in 0..cnt {
                for u in 0..pairs_per_ring {
                    let q0 = q_tile[t * per_next + 2 * u];
                    let q1 = q_tile[t * per_next + 2 * u + 1];
                    let q2 = q1.add(q1).sub(q0);
                    q2_buf[pi] = q2;
                    self.sq2.add_ext(q2);
                    pi += 1;
                }
            }
            let q2_tile = &q2_buf[..tile_pairs];

            match self.mode {
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                R01AccMode::Ifma => {
                    // `512 * 766 * (2^32 - 1) = 1.68e15 < 2^52 = 4.50e15`: >2.6x margin.
                    const FLUSH_PAIRS: usize = 512;
                    if self.pairs_buf + tile_pairs > FLUSH_PAIRS {
                        self.flush_ifma();
                    }
                    // SAFETY: `R01AccMode::Ifma` selected only when `ifma_allowed()` is true.
                    unsafe {
                        in_ring_add_tile_ifma::<W>(
                            &mut self.ifma_t0,
                            &mut self.ifma_t2s,
                            q_tile,
                            q2_tile,
                            f_rings,
                        );
                    }
                    self.pairs_buf += tile_pairs;
                }
                #[cfg(target_arch = "x86_64")]
                R01AccMode::Avx2 => {
                    const FLUSH_PAIRS: usize = 1 << 20;
                    if self.pairs_buf + tile_pairs > FLUSH_PAIRS {
                        self.flush_vec4();
                    }
                    // SAFETY: `R01AccMode::Avx2` selected only when `avx2_allowed()` is true.
                    unsafe {
                        in_ring_add_tile_avx2::<W>(
                            &mut self.vec4_t0,
                            &mut self.vec4_t2s,
                            q_tile,
                            q2_tile,
                            f_rings,
                        );
                    }
                    self.pairs_buf += tile_pairs;
                }
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                R01AccMode::Neon => {
                    const FLUSH_PAIRS: usize = 1 << 20;
                    if self.pairs_buf + tile_pairs > FLUSH_PAIRS {
                        self.flush_vec4();
                    }
                    // SAFETY: NEON is mandatory on AArch64.
                    unsafe {
                        in_ring_add_tile_neon::<W>(
                            &mut self.vec4_t0,
                            &mut self.vec4_t2s,
                            q_tile,
                            q2_tile,
                            f_rings,
                        );
                    }
                    self.pairs_buf += tile_pairs;
                }
                R01AccMode::Scalar => unreachable!(),
            }
            }
        }
    }

    /// Contract `(T0, T2s, S_q2)` against `eq_tab` (length `W`, summing to `1`) into `[g0, g2]`.
    #[inline]
    fn finish_contract(#[allow(unused_mut)] mut self, eq_tab: &[Fq4]) -> [Fq4; 2] {
        debug_assert_eq!(eq_tab.len(), W);
        let (t0, t2s): ([Fq4; W], [Fq4; W]) = match self.mode {
            R01AccMode::Scalar => (
                self.scalar_t0.map(Fq4Acc::reduce),
                self.scalar_t2s.map(Fq4Acc::reduce),
            ),
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            R01AccMode::Ifma => {
                self.flush_ifma();
                (self.tot_t0, self.tot_t2s)
            }
            #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
            _ => {
                self.flush_vec4();
                (self.tot_t0, self.tot_t2s)
            }
        };
        let mut g0 = Fq4::ZERO;
        let mut g2 = Fq4::ZERO;
        for s in 0..W {
            g0 = g0.add(eq_tab[s].mul(t0[s]));
            g2 = g2.add(eq_tab[s].mul(t2s[s]));
        }
        let s_q2 = self.sq2.reduce();
        // `sum_s eq_tab[s] == 1`, so subtracting `IN_RING_SHIFT * s_q2` once reverses the shift.
        g2 = g2.sub(s_q2.mul_f(F::from_u64(IN_RING_SHIFT)));
        [g0, g2]
    }
}

/// Load two non-contiguous `Fq4` elements directly into `Fq4x2` without a stack temporary.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn load_fq4x2_ptrs(
    pa: *const Fq4,
    pb: *const Fq4,
) -> crate::fext::neon::Fq4x2 {
    use core::arch::aarch64::{vld1q_u64, vtrn1q_u64, vtrn2q_u64};
    let a = pa as *const u64;
    let b = pb as *const u64;
    let a01 = vld1q_u64(a);
    let a23 = vld1q_u64(a.add(2));
    let b01 = vld1q_u64(b);
    let b23 = vld1q_u64(b.add(2));
    [vtrn1q_u64(a01, b01), vtrn1q_u64(a23, b23), vtrn2q_u64(a01, b01), vtrn2q_u64(a23, b23)]
}

/// Store `[v0.lane0, v1.lane0, v0.lane1, v1.lane1]` into four contiguous `Fq4` elements.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn store_fq4x4_interleaved_ptr(
    dst: *mut Fq4,
    v0: crate::fext::neon::Fq4x2,
    v1: crate::fext::neon::Fq4x2,
) {
    use crate::fext::neon::store_fq4x2_ptr;
    use core::arch::aarch64::{vtrn1q_u64, vtrn2q_u64};
    let lo = [
        vtrn1q_u64(v0[0], v1[0]),
        vtrn1q_u64(v0[1], v1[1]),
        vtrn1q_u64(v0[2], v1[2]),
        vtrn1q_u64(v0[3], v1[3]),
    ];
    let hi = [
        vtrn2q_u64(v0[0], v1[0]),
        vtrn2q_u64(v0[1], v1[1]),
        vtrn2q_u64(v0[2], v1[2]),
        vtrn2q_u64(v0[3], v1[3]),
    ];
    store_fq4x2_ptr(dst, lo);
    store_fq4x2_ptr(dst.add(2), hi);
}

/// Pre-expanded `eq` table for fast repeated `u8` dot products across rings.
struct LimbEqTable {
    eq_fq4: Vec<Fq4>,
    #[cfg(target_arch = "x86_64")]
    eq_exp: Vec<[u64; 8]>,
}

impl LimbEqTable {
    fn new(rs: &[Fq4]) -> Self {
        let eq_fq4 = eq_table_ext(rs);
        #[cfg(target_arch = "x86_64")]
        let eq_exp = eq_fq4
            .iter()
            .map(|e| {
                const M: u64 = 0xffff_ffff;
                let c = [e.c0.c0.0, e.c0.c1.0, e.c1.c0.0, e.c1.c1.0];
                [
                    c[0] & M,
                    c[0] >> 32,
                    c[1] & M,
                    c[1] >> 32,
                    c[2] & M,
                    c[2] >> 32,
                    c[3] & M,
                    c[3] >> 32,
                ]
            })
            .collect();
        Self {
            eq_fq4,
            #[cfg(target_arch = "x86_64")]
            eq_exp,
        }
    }

    #[inline]
    fn fold_ring(&self, ring: &[u8; RING_D], out: &mut [Fq4]) {
        let w = self.eq_fq4.len();
        debug_assert_eq!(out.len(), RING_D / w);
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            for (c, slot) in out.iter_mut().enumerate() {
                // SAFETY: `ifma_allowed()` checked above and `w <= 64`.
                *slot = unsafe {
                    crate::sc2_avx512::fq4_dot_u8_preexp_ifma(
                        &self.eq_exp,
                        &ring[c * w..(c + 1) * w],
                    )
                };
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            for (c, slot) in out.iter_mut().enumerate() {
                // SAFETY: `avx2_allowed()` checked above and `w <= 64`.
                *slot = unsafe {
                    crate::sc2_avx2::fq4_dot_u8_preexp_avx2(
                        &self.eq_exp,
                        &ring[c * w..(c + 1) * w],
                    )
                };
            }
            return;
        }
        for (c, slot) in out.iter_mut().enumerate() {
            *slot = Fq4::dot_u8(&self.eq_fq4, &ring[c * w..(c + 1) * w]);
        }
    }
}

/// Scalar `u128` fallback for Round-0 `(sum qs * b_lo, sum qs * b_hi)`.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
pub(crate) fn sc1_limb_dots_scalar(qs: &[Fq4], f: &[[u8; RING_D]]) -> (Fq4, Fq4) {
    let n_rings = f.len().min(qs.len() / SAMPLES_PER_RING);
    let mut acc_l = Fq4Acc::ZERO;
    let mut acc_h = Fq4Acc::ZERO;
    for ring in 0..n_rings {
        let q_ring = &qs[ring * SAMPLES_PER_RING..(ring + 1) * SAMPLES_PER_RING];
        let fr = &f[ring];
        for j in 0..SAMPLES_PER_RING {
            acc_l.mac_u8(q_ring[j], fr[2 * j]);
            acc_h.mac_u8(q_ring[j], fr[2 * j + 1]);
        }
    }
    (acc_l.reduce(), acc_h.reduce())
}

#[cfg(target_arch = "aarch64")]
unsafe fn sc1_limb_dots_neon(qs: &[Fq4], f: &[[u8; RING_D]]) -> (Fq4, Fq4) {
    use core::arch::aarch64::*;
    const CHUNK_RINGS: usize = 8192;
    let n_rings = f.len().min(qs.len() / SAMPLES_PER_RING);
    let mut tot_l = Fq4::ZERO;
    let mut tot_h = Fq4::ZERO;
    let mut r0 = 0usize;
    while r0 < n_rings {
        let r1 = (r0 + CHUNK_RINGS).min(n_rings);
        let z = vdupq_n_u64(0);
        let mut al = [z; 4];
        let mut ah = [z; 4];
        for ring in r0..r1 {
            let qp = qs.as_ptr().add(ring * SAMPLES_PER_RING) as *const u32;
            let fp = f.get_unchecked(ring).as_ptr();
            for j in 0..SAMPLES_PER_RING {
                let x0 = vld1q_u32(qp.add(8 * j));
                let x1 = vld1q_u32(qp.add(8 * j + 4));
                let bl = *fp.add(2 * j) as u32;
                let bh = *fp.add(2 * j + 1) as u32;
                al[0] = vmlal_n_u32(al[0], vget_low_u32(x0), bl);
                al[1] = vmlal_high_n_u32(al[1], x0, bl);
                al[2] = vmlal_n_u32(al[2], vget_low_u32(x1), bl);
                al[3] = vmlal_high_n_u32(al[3], x1, bl);
                ah[0] = vmlal_n_u32(ah[0], vget_low_u32(x0), bh);
                ah[1] = vmlal_high_n_u32(ah[1], x0, bh);
                ah[2] = vmlal_n_u32(ah[2], vget_low_u32(x1), bh);
                ah[3] = vmlal_high_n_u32(ah[3], x1, bh);
            }
        }
        let reduce4 = |v: [uint64x2_t; 4]| -> Fq4 {
            let c: [F; 4] = core::array::from_fn(|k| {
                let lo = vgetq_lane_u64::<0>(v[k]) as u128;
                let hi = vgetq_lane_u64::<1>(v[k]) as u128;
                F(crate::field::reduce128_pub(lo + (hi << 32)))
            });
            Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
        };
        tot_l = tot_l.add(reduce4(al));
        tot_h = tot_h.add(reduce4(ah));
        r0 = r1;
    }
    (tot_l, tot_h)
}

#[cfg(test)]
#[inline]
pub(crate) fn sc1_limb_dots(qs: &[Fq4], f: &[[u8; RING_D]]) -> (Fq4, Fq4) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        return unsafe { crate::sc2_avx512::sc1_limb_dots_ifma(qs, f) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe { crate::sc2_avx2::sc1_limb_dots_avx2(qs, f) };
    }
    #[cfg(target_arch = "aarch64")]
    if a64_sc1_mode() == A64Sc1Mode::Neon {
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe { sc1_limb_dots_neon(qs, f) };
    }
    sc1_limb_dots_scalar(qs, f)
}

/// Scalar 1-element fold `dst[k] = src[2*k] + r * (src[2*k + 1] - src[2*k])`.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
pub(crate) fn sc1_fold_pairs_scalar(src: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    let n = dst.len().min(src.len() / 2);
    for k in 0..n {
        let a = src[2 * k];
        let b = src[2 * k + 1];
        dst[k] = a.add(r.mul(b.sub(a)));
    }
}

/// 4-element interleaved scalar fold exposing four independent `Fq4::mul` chains per iteration.
#[inline]
pub(crate) fn sc1_fold_pairs_ilp4(src: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    let n = dst.len().min(src.len() / 2);
    let mut k = 0usize;
    while k + 4 <= n {
        let (a0, b0) = (src[2 * k], src[2 * k + 1]);
        let (a1, b1) = (src[2 * k + 2], src[2 * k + 3]);
        let (a2, b2) = (src[2 * k + 4], src[2 * k + 5]);
        let (a3, b3) = (src[2 * k + 6], src[2 * k + 7]);
        let d0 = b0.sub(a0);
        let d1 = b1.sub(a1);
        let d2 = b2.sub(a2);
        let d3 = b3.sub(a3);
        let p0 = r.mul(d0);
        let p1 = r.mul(d1);
        let p2 = r.mul(d2);
        let p3 = r.mul(d3);
        dst[k] = a0.add(p0);
        dst[k + 1] = a1.add(p1);
        dst[k + 2] = a2.add(p2);
        dst[k + 3] = a3.add(p3);
        k += 4;
    }
    while k < n {
        let a = src[2 * k];
        let b = src[2 * k + 1];
        dst[k] = a.add(r.mul(b.sub(a)));
        k += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn sc1_fold_pairs_neon(src: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let n = dst.len().min(src.len() / 2);
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let rc = Fq4ConstNeon::new(r);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= n {
        let a01 = load_fq4x2_ptrs(sp.add(2 * k), sp.add(2 * k + 2));
        let b01 = load_fq4x2_ptrs(sp.add(2 * k + 1), sp.add(2 * k + 3));
        let a23 = load_fq4x2_ptrs(sp.add(2 * k + 4), sp.add(2 * k + 6));
        let b23 = load_fq4x2_ptrs(sp.add(2 * k + 5), sp.add(2 * k + 7));
        let f01 = fq4x2_add(
            a01,
            fq4x2_mul_const_raw(fq4x2_sub(b01, a01, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        let f23 = fq4x2_add(
            a23,
            fq4x2_mul_const_raw(fq4x2_sub(b23, a23, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x2_ptr(dp.add(k), f01);
        store_fq4x2_ptr(dp.add(k + 2), f23);
        k += 4;
    }
    while k < n {
        let a = *sp.add(2 * k);
        let b = *sp.add(2 * k + 1);
        *dp.add(k) = a.add(r.mul(b.sub(a)));
        k += 1;
    }
}

#[inline]
pub(crate) fn sc1_fold_pairs(src: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        unsafe { crate::sc2_avx512::sc1_fold_pairs_ifma(src, dst, r) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        unsafe { crate::sc2_avx2::sc1_fold_pairs_avx2(src, dst, r) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc1_mode() {
        #[cfg(test)]
        A64Sc1Mode::Old => sc1_fold_pairs_scalar(src, dst, r),
        A64Sc1Mode::Ilp4 => sc1_fold_pairs_ilp4(src, dst, r),
        A64Sc1Mode::Neon => unsafe { sc1_fold_pairs_neon(src, dst, r) },
    }
    #[cfg(not(target_arch = "aarch64"))]
    sc1_fold_pairs_ilp4(src, dst, r);
}

#[inline]
pub(crate) fn sc1_scale_slice(src: &[Fq4], dst: &mut [Fq4], c: Fq4) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        unsafe { crate::sc2_avx512::sc1_scale_slice_ifma(src, dst, c) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        unsafe { crate::sc2_avx2::sc1_scale_slice_avx2(src, dst, c) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc1_mode() {
        A64Sc1Mode::Neon => unsafe {
            use crate::fext::neon::*;
            use core::arch::aarch64::vdupq_n_u64;
            let n = dst.len().min(src.len());
            let mask32 = vdupq_n_u64(MASK32);
            let v_eps = vdupq_n_u64(EPSILON);
            let cc = Fq4ConstNeon::new(c);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let mut k = 0usize;
            while k + 2 <= n {
                let v = load_fq4x2_ptr(sp.add(k));
                store_fq4x2_ptr(dp.add(k), fq4x2_mul_const_raw(v, &cc, mask32, v_eps));
                k += 2;
            }
            if k < n {
                *dp.add(k) = c.mul(*sp.add(k));
            }
        },
        A64Sc1Mode::Ilp4 => {
            let n = dst.len().min(src.len());
            let mut k = 0usize;
            while k + 4 <= n {
                let (x0, x1, x2, x3) = (src[k], src[k + 1], src[k + 2], src[k + 3]);
                dst[k] = c.mul(x0);
                dst[k + 1] = c.mul(x1);
                dst[k + 2] = c.mul(x2);
                dst[k + 3] = c.mul(x3);
                k += 4;
            }
            while k < n {
                dst[k] = c.mul(src[k]);
                k += 1;
            }
        }
        #[cfg(test)]
        A64Sc1Mode::Old => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = c.mul(s);
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let n = dst.len().min(src.len());
        let mut k = 0usize;
        while k + 4 <= n {
            let (x0, x1, x2, x3) = (src[k], src[k + 1], src[k + 2], src[k + 3]);
            dst[k] = c.mul(x0);
            dst[k + 1] = c.mul(x1);
            dst[k + 2] = c.mul(x2);
            dst[k + 3] = c.mul(x3);
            k += 4;
        }
        while k < n {
            dst[k] = c.mul(src[k]);
            k += 1;
        }
    }
}

/// Scalar delayed-reduction `round_poly` over pairs `(q[2*u], q[2*u+1])` and `(b[2*u], b[2*u+1])`.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
pub(crate) fn sc1_eval_pairs_scalar(q: &[Fq4], b: &[Fq4]) -> [Fq4; 3] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let npairs = q.len().min(b.len()) / 2;
    let mut acc = [Pa::default(); 3];
    for u in 0..npairs {
        let (q0, q1) = (q[2 * u], q[2 * u + 1]);
        let (b0, b1) = (b[2 * u], b[2 * u + 1]);
        acc[0].mac(q0, b0);
        acc[1].mac(q1, b1);
        acc[2].mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
    }
    acc.map(|a| a.reduce())
}

/// 4-element (2-pair) interleaved `round_poly` accumulator with two independent `ProdAcc` chains.
#[inline]
pub(crate) fn sc1_eval_pairs_ilp4(q: &[Fq4], b: &[Fq4]) -> [Fq4; 3] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let npairs = q.len().min(b.len()) / 2;
    let mut acc_a = [Pa::default(); 3];
    let mut acc_b = [Pa::default(); 3];
    let mut u = 0usize;
    while u + 2 <= npairs {
        let (qa0, qa1) = (q[2 * u], q[2 * u + 1]);
        let (qb0, qb1) = (q[2 * u + 2], q[2 * u + 3]);
        let (ba0, ba1) = (b[2 * u], b[2 * u + 1]);
        let (bb0, bb1) = (b[2 * u + 2], b[2 * u + 3]);
        let qa2 = qa1.add(qa1).sub(qa0);
        let qb2 = qb1.add(qb1).sub(qb0);
        let ba2 = ba1.add(ba1).sub(ba0);
        let bb2 = bb1.add(bb1).sub(bb0);
        acc_a[0].mac(qa0, ba0);
        acc_b[0].mac(qb0, bb0);
        acc_a[1].mac(qa1, ba1);
        acc_b[1].mac(qb1, bb1);
        acc_a[2].mac(qa2, ba2);
        acc_b[2].mac(qb2, bb2);
        u += 2;
    }
    if u < npairs {
        let (qa0, qa1) = (q[2 * u], q[2 * u + 1]);
        let (ba0, ba1) = (b[2 * u], b[2 * u + 1]);
        acc_a[0].mac(qa0, ba0);
        acc_a[1].mac(qa1, ba1);
        acc_a[2].mac(qa1.add(qa1).sub(qa0), ba1.add(ba1).sub(ba0));
    }
    core::array::from_fn(|t| acc_a[t].reduce().add(acc_b[t].reduce()))
}

#[cfg(target_arch = "aarch64")]
unsafe fn sc1_eval_pairs_neon(q: &[Fq4], b: &[Fq4]) -> [Fq4; 3] {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let npairs = q.len().min(b.len()) / 2;
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let mut acc0 = NeonFq4KaraProdAcc2::new();
    let mut acc1 = NeonFq4KaraProdAcc2::new();
    let mut acc2 = NeonFq4KaraProdAcc2::new();
    let qp = q.as_ptr();
    let bp = b.as_ptr();
    let mut u = 0usize;
    while u + 2 <= npairs {
        let q0 = load_fq4x2_ptrs(qp.add(2 * u), qp.add(2 * u + 2));
        let q1 = load_fq4x2_ptrs(qp.add(2 * u + 1), qp.add(2 * u + 3));
        let b0 = load_fq4x2_ptrs(bp.add(2 * u), bp.add(2 * u + 2));
        let b1 = load_fq4x2_ptrs(bp.add(2 * u + 1), bp.add(2 * u + 3));
        let q2 = fq4x2_sub(fq4x2_add(q1, q1, v_eps), q0, v_eps);
        let b2 = fq4x2_sub(fq4x2_add(b1, b1, v_eps), b0, v_eps);
        acc0.mac2(q0, b0, mask32, v_eps);
        acc1.mac2(q1, b1, mask32, v_eps);
        acc2.mac2(q2, b2, mask32, v_eps);
        u += 2;
    }
    let mut out = [acc0.reduce_sum(), acc1.reduce_sum(), acc2.reduce_sum()];
    if u < npairs {
        let (q0, q1) = (*qp.add(2 * u), *qp.add(2 * u + 1));
        let (b0, b1) = (*bp.add(2 * u), *bp.add(2 * u + 1));
        out[0] = out[0].add(q0.mul(b0));
        out[1] = out[1].add(q1.mul(b1));
        out[2] = out[2].add(q1.add(q1).sub(q0).mul(b1.add(b1).sub(b0)));
    }
    out
}

#[inline]
pub(crate) fn sc1_eval_pairs(q: &[Fq4], b: &[Fq4]) -> [Fq4; 3] {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        return unsafe { crate::sc2_avx512::sc1_eval_pairs_ifma(q, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe { crate::sc2_avx2::sc1_eval_pairs_avx2(q, b) };
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc1_mode() {
        #[cfg(test)]
        A64Sc1Mode::Old => sc1_eval_pairs_scalar(q, b),
        A64Sc1Mode::Ilp4 => sc1_eval_pairs_ilp4(q, b),
        A64Sc1Mode::Neon => unsafe { sc1_eval_pairs_neon(q, b) },
    }
    #[cfg(not(target_arch = "aarch64"))]
    sc1_eval_pairs_ilp4(q, b)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sc1_fold_eval_dense_scalar(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 3] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let pairs = active_len.div_ceil(2);
    let dst_len = q_dst.len().min(b_dst.len());
    let mut acc = [Pa::default(); 3];
    let fold_one = |src: &[Fq4], idx: usize| -> Fq4 {
        let s = 2 * idx;
        if s >= active_len {
            Fq4::ZERO
        } else {
            let a = src[s];
            let b = if s + 1 < active_len { src[s + 1] } else { Fq4::ZERO };
            a.add(r.mul(b.sub(a)))
        }
    };
    for j in j_lo..j_hi {
        let off = 2 * (j - j_lo);
        let p0 = 2 * j;
        let q0 = fold_one(q_src, p0);
        let b0 = fold_one(b_src, p0);
        if off < dst_len {
            q_dst[off] = q0;
            b_dst[off] = b0;
        }
        let (q1, b1) = if p0 + 1 < pairs {
            (fold_one(q_src, p0 + 1), fold_one(b_src, p0 + 1))
        } else {
            (Fq4::ZERO, Fq4::ZERO)
        };
        if off + 1 < dst_len {
            q_dst[off + 1] = q1;
            b_dst[off + 1] = b1;
        }
        acc[0].mac(q0, b0);
        acc[1].mac(q1, b1);
        acc[2].mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
    }
    acc.map(|a| a.reduce())
}

/// 4-element (2-pair) interleaved dense fold-and-evaluate for wide out-of-order cores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sc1_fold_eval_dense_ilp4(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 3] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let dst_len = q_dst.len().min(b_dst.len());
    let mut acc_a = [Pa::default(); 3];
    let mut acc_b = [Pa::default(); 3];
    let mut j = j_lo;
    while j + 2 <= j_hi && 4 * j + 8 <= active_len && 2 * (j - j_lo) + 4 <= dst_len {
        let off = 2 * (j - j_lo);
        let s = 4 * j;
        let (qa0, qa1) = (q_src[s], q_src[s + 1]);
        let (qa2, qa3) = (q_src[s + 2], q_src[s + 3]);
        let (qb0, qb1) = (q_src[s + 4], q_src[s + 5]);
        let (qb2, qb3) = (q_src[s + 6], q_src[s + 7]);

        let qf_a0 = qa0.add(r.mul(qa1.sub(qa0)));
        let qf_a1 = qa2.add(r.mul(qa3.sub(qa2)));
        let qf_b0 = qb0.add(r.mul(qb1.sub(qb0)));
        let qf_b1 = qb2.add(r.mul(qb3.sub(qb2)));

        let (ba0, ba1) = (b_src[s], b_src[s + 1]);
        let (ba2, ba3) = (b_src[s + 2], b_src[s + 3]);
        let (bb0, bb1) = (b_src[s + 4], b_src[s + 5]);
        let (bb2, bb3) = (b_src[s + 6], b_src[s + 7]);

        let bf_a0 = ba0.add(r.mul(ba1.sub(ba0)));
        let bf_a1 = ba2.add(r.mul(ba3.sub(ba2)));
        let bf_b0 = bb0.add(r.mul(bb1.sub(bb0)));
        let bf_b1 = bb2.add(r.mul(bb3.sub(bb2)));

        q_dst[off] = qf_a0;
        q_dst[off + 1] = qf_a1;
        q_dst[off + 2] = qf_b0;
        q_dst[off + 3] = qf_b1;

        b_dst[off] = bf_a0;
        b_dst[off + 1] = bf_a1;
        b_dst[off + 2] = bf_b0;
        b_dst[off + 3] = bf_b1;

        acc_a[0].mac(qf_a0, bf_a0);
        acc_b[0].mac(qf_b0, bf_b0);
        acc_a[1].mac(qf_a1, bf_a1);
        acc_b[1].mac(qf_b1, bf_b1);
        acc_a[2].mac(qf_a1.add(qf_a1).sub(qf_a0), bf_a1.add(bf_a1).sub(bf_a0));
        acc_b[2].mac(qf_b1.add(qf_b1).sub(qf_b0), bf_b1.add(bf_b1).sub(bf_b0));
        j += 2;
    }
    let tail = if j < j_hi {
        let base_off = 2 * (j - j_lo);
        sc1_fold_eval_dense_scalar(
            q_src,
            b_src,
            active_len,
            r,
            &mut q_dst[base_off..],
            &mut b_dst[base_off..],
            j,
            j_hi,
        )
    } else {
        [Fq4::ZERO; 3]
    };
    core::array::from_fn(|t| acc_a[t].reduce().add(acc_b[t].reduce()).add(tail[t]))
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn sc1_fold_eval_dense_neon(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 3] {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let dst_len = q_dst.len().min(b_dst.len());
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let rc = Fq4ConstNeon::new(r);
    let mut acc0 = NeonFq4KaraProdAcc2::new();
    let mut acc1 = NeonFq4KaraProdAcc2::new();
    let mut acc2 = NeonFq4KaraProdAcc2::new();
    let qsp = q_src.as_ptr();
    let bsp = b_src.as_ptr();
    let qdp = q_dst.as_mut_ptr();
    let bdp = b_dst.as_mut_ptr();

    let mut j = j_lo;
    while j + 2 <= j_hi && 4 * j + 8 <= active_len && 2 * (j - j_lo) + 4 <= dst_len {
        let off = 2 * (j - j_lo);
        let s = 4 * j;
        // Pair 0 of lane 0 and lane 1: indices s and s + 4.
        let qev0 = load_fq4x2_ptrs(qsp.add(s), qsp.add(s + 4));
        let qod0 = load_fq4x2_ptrs(qsp.add(s + 1), qsp.add(s + 5));
        let q0 = fq4x2_add(
            qev0,
            fq4x2_mul_const_raw(fq4x2_sub(qod0, qev0, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        // Pair 1 of lane 0 and lane 1: indices s + 2 and s + 6.
        let qev1 = load_fq4x2_ptrs(qsp.add(s + 2), qsp.add(s + 6));
        let qod1 = load_fq4x2_ptrs(qsp.add(s + 3), qsp.add(s + 7));
        let q1 = fq4x2_add(
            qev1,
            fq4x2_mul_const_raw(fq4x2_sub(qod1, qev1, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x4_interleaved_ptr(qdp.add(off), q0, q1);

        let bev0 = load_fq4x2_ptrs(bsp.add(s), bsp.add(s + 4));
        let bod0 = load_fq4x2_ptrs(bsp.add(s + 1), bsp.add(s + 5));
        let b0 = fq4x2_add(
            bev0,
            fq4x2_mul_const_raw(fq4x2_sub(bod0, bev0, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        let bev1 = load_fq4x2_ptrs(bsp.add(s + 2), bsp.add(s + 6));
        let bod1 = load_fq4x2_ptrs(bsp.add(s + 3), bsp.add(s + 7));
        let b1 = fq4x2_add(
            bev1,
            fq4x2_mul_const_raw(fq4x2_sub(bod1, bev1, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x4_interleaved_ptr(bdp.add(off), b0, b1);

        let q2 = fq4x2_sub(fq4x2_add(q1, q1, v_eps), q0, v_eps);
        let b2 = fq4x2_sub(fq4x2_add(b1, b1, v_eps), b0, v_eps);
        acc0.mac2(q0, b0, mask32, v_eps);
        acc1.mac2(q1, b1, mask32, v_eps);
        acc2.mac2(q2, b2, mask32, v_eps);
        j += 2;
    }
    let tail = if j < j_hi {
        let base_off = 2 * (j - j_lo);
        sc1_fold_eval_dense_scalar(
            q_src,
            b_src,
            active_len,
            r,
            &mut q_dst[base_off..],
            &mut b_dst[base_off..],
            j,
            j_hi,
        )
    } else {
        [Fq4::ZERO; 3]
    };
    [
        acc0.reduce_sum().add(tail[0]),
        acc1.reduce_sum().add(tail[1]),
        acc2.reduce_sum().add(tail[2]),
    ]
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn sc1_fold_eval_dense(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 3] {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        return unsafe {
            crate::sc2_avx512::sc1_fold_eval_dense_ifma(
                q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe {
            crate::sc2_avx2::sc1_fold_eval_dense_avx2(
                q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi,
            )
        };
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc1_mode() {
        #[cfg(test)]
        A64Sc1Mode::Old => {
            sc1_fold_eval_dense_scalar(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
        }
        A64Sc1Mode::Ilp4 => {
            sc1_fold_eval_dense_ilp4(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
        }
        A64Sc1Mode::Neon => unsafe {
            sc1_fold_eval_dense_neon(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
        },
    }
    #[cfg(not(target_arch = "aarch64"))]
    sc1_fold_eval_dense_ilp4(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
}

/// Scalar delayed-reduction `[g(0), g(2)]` pair evaluation (skipping `g(1)` via known-sum identity).
#[cfg(test)]
#[inline]
pub(crate) fn sc1_eval_pairs_02_scalar(q: &[Fq4], b: &[Fq4]) -> [Fq4; 2] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let npairs = q.len().min(b.len()) / 2;
    let mut acc = [Pa::default(); 2];
    for u in 0..npairs {
        let (q0, q1) = (q[2 * u], q[2 * u + 1]);
        let (b0, b1) = (b[2 * u], b[2 * u + 1]);
        acc[0].mac(q0, b0);
        acc[1].mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
    }
    acc.map(|a| a.reduce())
}

/// 4-element (2-pair) interleaved `[g(0), g(2)]` pair evaluation.
#[inline]
pub(crate) fn sc1_eval_pairs_02_ilp4(q: &[Fq4], b: &[Fq4]) -> [Fq4; 2] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let npairs = q.len().min(b.len()) / 2;
    let mut acc_a = [Pa::default(); 2];
    let mut acc_b = [Pa::default(); 2];
    let mut u = 0usize;
    while u + 2 <= npairs {
        let (qa0, qa1) = (q[2 * u], q[2 * u + 1]);
        let (qb0, qb1) = (q[2 * u + 2], q[2 * u + 3]);
        let (ba0, ba1) = (b[2 * u], b[2 * u + 1]);
        let (bb0, bb1) = (b[2 * u + 2], b[2 * u + 3]);
        let qa2 = qa1.add(qa1).sub(qa0);
        let qb2 = qb1.add(qb1).sub(qb0);
        let ba2 = ba1.add(ba1).sub(ba0);
        let bb2 = bb1.add(bb1).sub(bb0);
        acc_a[0].mac(qa0, ba0);
        acc_b[0].mac(qb0, bb0);
        acc_a[1].mac(qa2, ba2);
        acc_b[1].mac(qb2, bb2);
        u += 2;
    }
    if u < npairs {
        let (qa0, qa1) = (q[2 * u], q[2 * u + 1]);
        let (ba0, ba1) = (b[2 * u], b[2 * u + 1]);
        acc_a[0].mac(qa0, ba0);
        acc_a[1].mac(qa1.add(qa1).sub(qa0), ba1.add(ba1).sub(ba0));
    }
    [acc_a[0].reduce().add(acc_b[0].reduce()), acc_a[1].reduce().add(acc_b[1].reduce())]
}

#[cfg(target_arch = "aarch64")]
unsafe fn sc1_eval_pairs_02_neon(q: &[Fq4], b: &[Fq4]) -> [Fq4; 2] {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let npairs = q.len().min(b.len()) / 2;
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let mut acc0 = NeonFq4KaraProdAcc2::new();
    let mut acc2 = NeonFq4KaraProdAcc2::new();
    let qp = q.as_ptr();
    let bp = b.as_ptr();
    let mut u = 0usize;
    while u + 2 <= npairs {
        let q0 = load_fq4x2_ptrs(qp.add(2 * u), qp.add(2 * u + 2));
        let q1 = load_fq4x2_ptrs(qp.add(2 * u + 1), qp.add(2 * u + 3));
        let b0 = load_fq4x2_ptrs(bp.add(2 * u), bp.add(2 * u + 2));
        let b1 = load_fq4x2_ptrs(bp.add(2 * u + 1), bp.add(2 * u + 3));
        let q2 = fq4x2_sub(fq4x2_add(q1, q1, v_eps), q0, v_eps);
        let b2 = fq4x2_sub(fq4x2_add(b1, b1, v_eps), b0, v_eps);
        acc0.mac2(q0, b0, mask32, v_eps);
        acc2.mac2(q2, b2, mask32, v_eps);
        u += 2;
    }
    let mut out = [acc0.reduce_sum(), acc2.reduce_sum()];
    if u < npairs {
        let (q0, q1) = (*qp.add(2 * u), *qp.add(2 * u + 1));
        let (b0, b1) = (*bp.add(2 * u), *bp.add(2 * u + 1));
        out[0] = out[0].add(q0.mul(b0));
        out[1] = out[1].add(q1.add(q1).sub(q0).mul(b1.add(b1).sub(b0)));
    }
    out
}

#[inline]
pub(crate) fn sc1_eval_pairs_02(q: &[Fq4], b: &[Fq4]) -> [Fq4; 2] {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        return unsafe { crate::sc2_avx512::sc1_eval_pairs_02_ifma(q, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe { crate::sc2_avx2::sc1_eval_pairs_02_avx2(q, b) };
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc1_mode() {
        #[cfg(test)]
        A64Sc1Mode::Old => sc1_eval_pairs_02_scalar(q, b),
        A64Sc1Mode::Ilp4 => sc1_eval_pairs_02_ilp4(q, b),
        A64Sc1Mode::Neon => unsafe { sc1_eval_pairs_02_neon(q, b) },
    }
    #[cfg(not(target_arch = "aarch64"))]
    sc1_eval_pairs_02_ilp4(q, b)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sc1_fold_eval_dense_02_scalar(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 2] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let pairs = active_len.div_ceil(2);
    let dst_len = q_dst.len().min(b_dst.len());
    let mut acc = [Pa::default(); 2];
    let fold_one = |src: &[Fq4], idx: usize| -> Fq4 {
        let s = 2 * idx;
        if s >= active_len {
            Fq4::ZERO
        } else {
            let a = src[s];
            let b = if s + 1 < active_len { src[s + 1] } else { Fq4::ZERO };
            a.add(r.mul(b.sub(a)))
        }
    };
    for j in j_lo..j_hi {
        let off = 2 * (j - j_lo);
        let p0 = 2 * j;
        let q0 = fold_one(q_src, p0);
        let b0 = fold_one(b_src, p0);
        if off < dst_len {
            q_dst[off] = q0;
            b_dst[off] = b0;
        }
        let (q1, b1) = if p0 + 1 < pairs {
            (fold_one(q_src, p0 + 1), fold_one(b_src, p0 + 1))
        } else {
            (Fq4::ZERO, Fq4::ZERO)
        };
        if off + 1 < dst_len {
            q_dst[off + 1] = q1;
            b_dst[off + 1] = b1;
        }
        acc[0].mac(q0, b0);
        acc[1].mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
    }
    acc.map(|a| a.reduce())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sc1_fold_eval_dense_02_ilp4(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 2] {
    type Pa = <Fq4 as ExtField>::ProdAcc;
    let dst_len = q_dst.len().min(b_dst.len());
    let mut acc_a = [Pa::default(); 2];
    let mut acc_b = [Pa::default(); 2];
    let mut j = j_lo;
    while j + 2 <= j_hi && 4 * j + 8 <= active_len && 2 * (j - j_lo) + 4 <= dst_len {
        let off = 2 * (j - j_lo);
        let s = 4 * j;
        let (qa0, qa1) = (q_src[s], q_src[s + 1]);
        let (qa2, qa3) = (q_src[s + 2], q_src[s + 3]);
        let (qb0, qb1) = (q_src[s + 4], q_src[s + 5]);
        let (qb2, qb3) = (q_src[s + 6], q_src[s + 7]);

        let qf_a0 = qa0.add(r.mul(qa1.sub(qa0)));
        let qf_a1 = qa2.add(r.mul(qa3.sub(qa2)));
        let qf_b0 = qb0.add(r.mul(qb1.sub(qb0)));
        let qf_b1 = qb2.add(r.mul(qb3.sub(qb2)));

        let (ba0, ba1) = (b_src[s], b_src[s + 1]);
        let (ba2, ba3) = (b_src[s + 2], b_src[s + 3]);
        let (bb0, bb1) = (b_src[s + 4], b_src[s + 5]);
        let (bb2, bb3) = (b_src[s + 6], b_src[s + 7]);

        let bf_a0 = ba0.add(r.mul(ba1.sub(ba0)));
        let bf_a1 = ba2.add(r.mul(ba3.sub(ba2)));
        let bf_b0 = bb0.add(r.mul(bb1.sub(bb0)));
        let bf_b1 = bb2.add(r.mul(bb3.sub(bb2)));

        q_dst[off] = qf_a0;
        q_dst[off + 1] = qf_a1;
        q_dst[off + 2] = qf_b0;
        q_dst[off + 3] = qf_b1;

        b_dst[off] = bf_a0;
        b_dst[off + 1] = bf_a1;
        b_dst[off + 2] = bf_b0;
        b_dst[off + 3] = bf_b1;

        acc_a[0].mac(qf_a0, bf_a0);
        acc_b[0].mac(qf_b0, bf_b0);
        acc_a[1].mac(qf_a1.add(qf_a1).sub(qf_a0), bf_a1.add(bf_a1).sub(bf_a0));
        acc_b[1].mac(qf_b1.add(qf_b1).sub(qf_b0), bf_b1.add(bf_b1).sub(bf_b0));
        j += 2;
    }
    let tail = if j < j_hi {
        let base_off = 2 * (j - j_lo);
        sc1_fold_eval_dense_02_scalar(
            q_src,
            b_src,
            active_len,
            r,
            &mut q_dst[base_off..],
            &mut b_dst[base_off..],
            j,
            j_hi,
        )
    } else {
        [Fq4::ZERO; 2]
    };
    [
        acc_a[0].reduce().add(acc_b[0].reduce()).add(tail[0]),
        acc_a[1].reduce().add(acc_b[1].reduce()).add(tail[1]),
    ]
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn sc1_fold_eval_dense_02_neon(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 2] {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let dst_len = q_dst.len().min(b_dst.len());
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let rc = Fq4ConstNeon::new(r);
    let mut acc0 = NeonFq4KaraProdAcc2::new();
    let mut acc2 = NeonFq4KaraProdAcc2::new();
    let qsp = q_src.as_ptr();
    let bsp = b_src.as_ptr();
    let qdp = q_dst.as_mut_ptr();
    let bdp = b_dst.as_mut_ptr();

    let mut j = j_lo;
    while j + 2 <= j_hi && 4 * j + 8 <= active_len && 2 * (j - j_lo) + 4 <= dst_len {
        let off = 2 * (j - j_lo);
        let s = 4 * j;
        let qev0 = load_fq4x2_ptrs(qsp.add(s), qsp.add(s + 4));
        let qod0 = load_fq4x2_ptrs(qsp.add(s + 1), qsp.add(s + 5));
        let q0 = fq4x2_add(
            qev0,
            fq4x2_mul_const_raw(fq4x2_sub(qod0, qev0, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        let qev1 = load_fq4x2_ptrs(qsp.add(s + 2), qsp.add(s + 6));
        let qod1 = load_fq4x2_ptrs(qsp.add(s + 3), qsp.add(s + 7));
        let q1 = fq4x2_add(
            qev1,
            fq4x2_mul_const_raw(fq4x2_sub(qod1, qev1, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x4_interleaved_ptr(qdp.add(off), q0, q1);

        let bev0 = load_fq4x2_ptrs(bsp.add(s), bsp.add(s + 4));
        let bod0 = load_fq4x2_ptrs(bsp.add(s + 1), bsp.add(s + 5));
        let b0 = fq4x2_add(
            bev0,
            fq4x2_mul_const_raw(fq4x2_sub(bod0, bev0, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        let bev1 = load_fq4x2_ptrs(bsp.add(s + 2), bsp.add(s + 6));
        let bod1 = load_fq4x2_ptrs(bsp.add(s + 3), bsp.add(s + 7));
        let b1 = fq4x2_add(
            bev1,
            fq4x2_mul_const_raw(fq4x2_sub(bod1, bev1, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x4_interleaved_ptr(bdp.add(off), b0, b1);

        let q2 = fq4x2_sub(fq4x2_add(q1, q1, v_eps), q0, v_eps);
        let b2 = fq4x2_sub(fq4x2_add(b1, b1, v_eps), b0, v_eps);
        acc0.mac2(q0, b0, mask32, v_eps);
        acc2.mac2(q2, b2, mask32, v_eps);
        j += 2;
    }
    let tail = if j < j_hi {
        let base_off = 2 * (j - j_lo);
        sc1_fold_eval_dense_02_scalar(
            q_src,
            b_src,
            active_len,
            r,
            &mut q_dst[base_off..],
            &mut b_dst[base_off..],
            j,
            j_hi,
        )
    } else {
        [Fq4::ZERO; 2]
    };
    [acc0.reduce_sum().add(tail[0]), acc2.reduce_sum().add(tail[1])]
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn sc1_fold_eval_dense_02(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 2] {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        return unsafe {
            crate::sc2_avx512::sc1_fold_eval_dense_02_ifma(
                q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe {
            crate::sc2_avx2::sc1_fold_eval_dense_02_avx2(
                q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi,
            )
        };
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc1_mode() {
        #[cfg(test)]
        A64Sc1Mode::Old => {
            sc1_fold_eval_dense_02_scalar(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
        }
        A64Sc1Mode::Ilp4 => {
            sc1_fold_eval_dense_02_ilp4(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
        }
        A64Sc1Mode::Neon => unsafe {
            sc1_fold_eval_dense_02_neon(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
        },
    }
    #[cfg(not(target_arch = "aarch64"))]
    sc1_fold_eval_dense_02_ilp4(q_src, b_src, active_len, r, q_dst, b_dst, j_lo, j_hi)
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut Fq4);
impl SyncMutPtr {
    #[inline]
    fn ptr(self) -> *mut Fq4 {
        self.0
    }
}
// SAFETY: workers write strictly disjoint index ranges within pre-allocated buffers.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

impl<'a> DevelopSc1<'a> {
    pub fn new(
        op: &DevelopOp,
        f: &'a [[u8; RING_D]],
        rho: &[Fq4],
        ell_v: usize,
        threads: usize,
    ) -> Self {
        assert!(ell_v > IN_RING_ROUNDS && RING_D * op.m_v * op.r_v <= 1usize << ell_v);
        assert_eq!(f.len(), op.m_v * op.r_v, "limb witness length");
        let threads = threads.max(1);
        let (qs, r01_acc) = op.build_q_samples_with_r01(rho, f, threads);
        let peak = qs.len() * 32 + f.len() * RING_D;
        let n_rings = f.len();
        let n_parts = crate::pool::split_parts(n_rings, threads);
        let chunk = n_rings.div_ceil(n_parts).max(1);
        let segs = if n_rings == 0 {
            Vec::new()
        } else {
            (0..n_rings.div_ceil(chunk))
                .map(|s| {
                    let lo = s * chunk;
                    let hi = (lo + chunk).min(n_rings);
                    (lo, hi, lo * SAMPLES_PER_RING)
                })
                .collect()
        };
        Self {
            f,
            qs,
            r01_acc,
            segs,
            qscale: Fq4::ONE,
            last_poly: [Fq4::ZERO; 3],
            claim: Fq4::ZERO,
            ell_v,
            rs: Vec::new(),
            dense_b: Vec::new(),
            dense_active: 0,
            cached_poly: None,
            threads,
            peak,
            snap_bits: None,
            snapshot: Vec::new(),
        }
    }

    /// Keep the weights after the limb round and `a` pair rounds (`1 <= a <= 5`):
    /// `snap[ring 2^(5-a) + h] = L sum_{i < 2^a} eq(r_1..r_a, i) qs[32 ring + 2^a h + i]` with
    /// `L = 1 + 127 r_0`, for the delegated evaluation of `q~` ([`crate::scq`]).
    pub fn with_snapshot(mut self, a: usize) -> Self {
        assert!((1..IN_RING_ROUNDS).contains(&a), "snapshot after 1..=5 pair rounds");
        self.snap_bits = Some(a);
        self
    }

    /// The table kept by [`Self::with_snapshot`] (empty before its round).
    pub fn take_snapshot(&mut self) -> Vec<Fq4> {
        std::mem::take(&mut self.snapshot)
    }

    /// Compact per-segment `qs` slices in place to `[0 .. n_rings * per)` with zero temporary
    /// allocation, then shrink `self.qs` before any snapshot or ring-table allocation.
    ///
    /// When `segs[1].2 >= n_rings * per` (true at round `4` for up to `16` segments), every
    /// source segment `si >= 1` sits strictly at or above `n_rings * per`, completely disjoint
    /// from all destinations `[lo * per .. hi * per)`, so all segments copy in parallel.
    fn compact_qs_in_place(&mut self, per: usize) {
        let n_rings = self.f.len();
        if self.segs.len() >= 2 && self.segs[1].2 >= n_rings * per {
            let segs = &self.segs;
            let qs_ptr = SyncMutPtr(self.qs.as_mut_ptr());
            crate::pool::par_map(self.threads, segs.len() - 1, |k| {
                let (lo, hi, off) = segs[k + 1];
                let dst = lo * per;
                let len = (hi - lo) * per;
                debug_assert!(off >= n_rings * per && dst + len <= n_rings * per);
                if len > 0 {
                    // SAFETY: all sources lie at `>= n_rings * per` and all destinations lie in
                    // disjoint sub-ranges of `[0 .. n_rings * per)`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            qs_ptr.ptr().add(off),
                            qs_ptr.ptr().add(dst),
                            len,
                        );
                    }
                }
            });
            for (lo, _, off) in &mut self.segs {
                *off = *lo * per;
            }
        } else {
            for (lo, hi, off) in &mut self.segs {
                let dst = *lo * per;
                let len = (*hi - *lo) * per;
                debug_assert!(dst <= *off);
                if dst != *off && len > 0 {
                    self.qs.copy_within(*off..*off + len, dst);
                }
                *off = dst;
            }
        }
        self.qs.truncate(n_rings * per);
        self.qs.shrink_to_fit();
    }

    /// Fused `bind(r_i)` for `i in 1..5`: folds each segment of `qs` (`per_prev -> per_next`) in
    /// place inside `self.qs` (zero heap allocation while the large `qs` buffer is live),
    /// evaluates round `i + 1` via base-field factoring (`W = 2^(i+1)` in `{4, 8, 16, 32}`), and
    /// compacts/shrinks `self.qs` in place before capturing `snapshot` or entering round `5`.
    fn bind_in_ring_fused<const W: usize>(&mut self, i: usize, r: Fq4) {
        let per_prev = RING_D >> i;
        let per_next = per_prev / 2;
        debug_assert_eq!(per_next, RING_D / W);
        let n_rings = self.f.len();
        let eq_tab = eq_table_ext(&self.rs);
        let f = self.f;
        let qscale = self.qscale;
        let need_snap = self.snap_bits == Some(i);
        let compact_now = need_snap || i == IN_RING_ROUNDS - 2;
        let segs = &self.segs;
        let qs_ptr = SyncMutPtr(self.qs.as_mut_ptr());

        let parts = crate::pool::par_map(self.threads, segs.len(), |si| {
            let (lo, hi, seg_off) = segs[si];
            let mut q_tile = [Fq4::ZERO; RING_TILE * 16];
            let mut acc = InRingFactoredAcc::<W>::new();
            let mut r0 = lo;
            while r0 < hi {
                let r1 = (r0 + RING_TILE).min(hi);
                let cnt = r1 - r0;
                let src_len = cnt * per_prev;
                let dst_len = cnt * per_next;
                // SAFETY: each segment `si` owns `[seg_off .. seg_off + (hi - lo) * per_prev)`
                // disjointly; `src_sl` is read into `q_tile` before writing back.
                let src_sl = unsafe {
                    core::slice::from_raw_parts(
                        qs_ptr.ptr().add(seg_off + (r0 - lo) * per_prev),
                        src_len,
                    )
                };
                sc1_fold_pairs(src_sl, &mut q_tile[..dst_len], r);
                // SAFETY: disjoint per-segment region; write offset trails read offset
                // (`(r0 - lo) * per_next <= (r0 - lo) * per_prev`).
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        q_tile.as_ptr(),
                        qs_ptr.ptr().add(seg_off + (r0 - lo) * per_next),
                        dst_len,
                    );
                }
                acc.add_tile(&q_tile[..dst_len], &f[r0..r1]);
                r0 = r1;
            }
            acc.finish_contract(&eq_tab)
        });

        if compact_now {
            // Compact and shrink `self.qs` in place (releasing ~859 MiB at 30 MP) before any
            // snapshot allocation so `qs` never coexists with a second buffer.
            self.compact_qs_in_place(per_next);
        } else if self.segs.len() == 1 {
            self.qs.truncate(n_rings * per_next);
        }

        if need_snap {
            let snap_len = n_rings * per_next;
            // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
            let mut snap_vec: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(snap_len) };
            let qs_ref = &self.qs[..snap_len];
            crate::pool::par_chunks_mut(self.threads, &mut snap_vec, 1 << 15, |ci, dst| {
                let s0 = ci * (1 << 15);
                sc1_scale_slice(&qs_ref[s0..s0 + dst.len()], dst, qscale);
            });
            self.snapshot = snap_vec;
        }
        let g02 = sum2(parts);
        let g0 = qscale.mul(g02[0]);
        let g2 = qscale.mul(g02[1]);
        let g1 = self.claim.sub(g0);
        let poly = [g0, g1, g2];
        self.last_poly = poly;
        self.cached_poly = Some(poly);
    }

    /// Fused `bind(r_5)` (`i == 5`): folds `self.qs` (`2 -> 1` per ring) and scales by `qscale`
    /// directly into a compact buffer (no serial compaction), computes the 64-byte limb dot
    /// products into `dense_b`, and evaluates Round 6 (`[g(0), g(2)]`, recovering `g(1)`) in one pass.
    fn bind_round5_materialize_fused(&mut self, r: Fq4) {
        let n_rings = self.f.len();
        debug_assert_eq!(self.qs.len(), 2 * n_rings);
        let cap = (1usize << (self.ell_v - IN_RING_ROUNDS)).max(4);
        let npairs = n_rings.div_ceil(2);
        let active_even = (2 * npairs).max(2);
        let eq_tab = LimbEqTable::new(&self.rs);

        // Allocate `dense_b` with `cap` matching the legacy table capacity while only faulting
        // `[0 .. active_even)`, and allocate compact `q_cur` with 4 trailing zero slots so round 6
        // never reallocates.
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut b_cur: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(cap.max(active_even)) };
        b_cur.truncate(active_even);
        let q_alloc = active_even + 4;
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut q_cur: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(q_alloc) };

        if n_rings == 0 {
            self.qs = q_cur;
            self.dense_b = b_cur;
            self.dense_active = 0;
            let poly = [Fq4::ZERO; 3];
            self.last_poly = poly;
            self.cached_poly = Some(poly);
            return;
        }

        let chunk_p = crate::pool::split_len(npairs, self.threads).max(1);
        let n_chunks = npairs.div_ceil(chunk_p);
        let f = self.f;
        let qscale = self.qscale;
        let qs_src_all = &self.qs;
        let q_dst_ptr = SyncMutPtr(q_cur.as_mut_ptr());
        let b_ptr = SyncMutPtr(b_cur.as_mut_ptr());

        let parts = crate::pool::par_map(self.threads, n_chunks, |ci| {
            let p_lo = ci * chunk_p;
            let p_hi = (p_lo + chunk_p).min(npairs);
            let mut q_tmp = [Fq4::ZERO; 2 * RING_TILE];
            let mut acc = [Fq4::ZERO; 2];
            let mut p0 = p_lo;
            while p0 < p_hi {
                let p1 = (p0 + RING_TILE).min(p_hi);
                let ring_lo = 2 * p0;
                let ring_hi = (2 * p1).min(n_rings);
                let cnt = ring_hi - ring_lo;
                let pair_slots = 2 * (p1 - p0);

                sc1_fold_pairs(&qs_src_all[2 * ring_lo..2 * ring_hi], &mut q_tmp[..cnt], r);
                // SAFETY: chunks own disjoint `[2 * p_lo .. 2 * p_hi)` slices of `q_cur` and `b_cur`.
                let q_sl = unsafe {
                    core::slice::from_raw_parts_mut(q_dst_ptr.ptr().add(ring_lo), pair_slots)
                };
                sc1_scale_slice(&q_tmp[..cnt], &mut q_sl[..cnt], qscale);
                if cnt < pair_slots {
                    q_sl[cnt] = Fq4::ZERO;
                }

                let b_sl = unsafe {
                    core::slice::from_raw_parts_mut(b_ptr.ptr().add(ring_lo), pair_slots)
                };
                for t in 0..cnt {
                    eq_tab.fold_ring(&f[ring_lo + t], &mut b_sl[t..t + 1]);
                }
                if cnt < pair_slots {
                    b_sl[cnt] = Fq4::ZERO;
                }
                let p = sc1_eval_pairs_02(q_sl, b_sl);
                acc[0] = acc[0].add(p[0]);
                acc[1] = acc[1].add(p[1]);
                p0 = p1;
            }
            acc
        });

        self.qs = q_cur;
        if self.snap_bits == Some(5) {
            self.snapshot = self.qs[..n_rings].to_vec();
        }
        self.dense_b = b_cur;
        self.dense_active = n_rings;
        let g02 = sum2(parts);
        let poly = [g02[0], self.claim.sub(g02[0]), g02[1]];
        self.last_poly = poly;
        self.cached_poly = Some(poly);
    }

    /// Fused `bind(r_i)` for `i >= 6`: folds `(self.qs, self.dense_b)` and evaluates round `i + 1`
    /// (`[g(0), g(2)]`, recovering `g(1)`) in the same pass without serial compaction copies.
    fn bind_dense_fused(&mut self, i: usize, r: Fq4) {
        let threads = self.threads;
        let active = self.dense_active;
        let pairs = active.div_ceil(2);
        if i + 1 >= self.ell_v {
            if active == 0 {
                self.qs[0] = Fq4::ZERO;
                self.dense_b[0] = Fq4::ZERO;
            } else {
                let qa = self.qs[0];
                let qb = if active > 1 { self.qs[1] } else { Fq4::ZERO };
                self.qs[0] = qa.add(r.mul(qb.sub(qa)));
                let ba = self.dense_b[0];
                let bb = if active > 1 { self.dense_b[1] } else { Fq4::ZERO };
                self.dense_b[0] = ba.add(r.mul(bb.sub(ba)));
            }
            self.dense_active = pairs;
            self.cached_poly = None;
            return;
        }

        let next_pairs = pairs.div_ceil(2);
        let needed_src = (4 * next_pairs).max(4);
        if self.qs.len() < needed_src {
            self.qs.resize(needed_src, Fq4::ZERO);
        }
        if self.dense_b.len() < needed_src {
            self.dense_b.resize(needed_src, Fq4::ZERO);
        }

        let g02 = if next_pairs == 0 {
            [Fq4::ZERO; 2]
        } else if threads <= 1 || next_pairs < 512 {
            let q_ch = &mut self.qs[..4 * next_pairs];
            let b_ch = &mut self.dense_b[..4 * next_pairs];
            let mut q_tile = [Fq4::ZERO; 2 * DENSE_TILE_J];
            let mut b_tile = [Fq4::ZERO; 2 * DENSE_TILE_J];
            let mut acc = [Fq4::ZERO; 2];
            let mut j0 = 0usize;
            while j0 < next_pairs {
                let j1 = (j0 + DENSE_TILE_J).min(next_pairs);
                let slots = 2 * (j1 - j0);
                let p = sc1_fold_eval_dense_02(
                    q_ch,
                    b_ch,
                    active,
                    r,
                    &mut q_tile[..slots],
                    &mut b_tile[..slots],
                    j0,
                    j1,
                );
                q_ch[2 * j0..2 * j1].copy_from_slice(&q_tile[..slots]);
                b_ch[2 * j0..2 * j1].copy_from_slice(&b_tile[..slots]);
                acc[0] = acc[0].add(p[0]);
                acc[1] = acc[1].add(p[1]);
                j0 = j1;
            }
            let keep = (2 * next_pairs + 4).min(self.qs.len());
            self.qs[2 * next_pairs..keep].fill(Fq4::ZERO);
            self.qs.truncate(keep);
            let keep_b = (2 * next_pairs + 4).min(self.dense_b.len());
            self.dense_b[2 * next_pairs..keep_b].fill(Fq4::ZERO);
            self.dense_b.truncate(keep_b);
            acc
        } else {
            let dst_alloc = 2 * next_pairs + 4;
            // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
            let mut q_next: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(dst_alloc) };
            let mut b_next: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(dst_alloc) };
            let chunk_j = crate::pool::split_len(next_pairs, threads).max(64).next_multiple_of(8);
            let q_src_all = &self.qs[..4 * next_pairs];
            let b_src_all = &self.dense_b[..4 * next_pairs];
            let items: Vec<(&mut [Fq4], &mut [Fq4])> = q_next[..2 * next_pairs]
                .chunks_mut(2 * chunk_j)
                .zip(b_next[..2 * next_pairs].chunks_mut(2 * chunk_j))
                .collect();
            let parts = crate::pool::par_map_items(threads, items, |ci, (q_dst, b_dst)| {
                let j_lo = ci * chunk_j;
                let j_hi = (j_lo + chunk_j).min(next_pairs);
                let n_j = j_hi - j_lo;
                let ch_active = active.saturating_sub(4 * j_lo).min(4 * n_j);
                sc1_fold_eval_dense_02(
                    &q_src_all[4 * j_lo..4 * j_hi],
                    &b_src_all[4 * j_lo..4 * j_hi],
                    ch_active,
                    r,
                    q_dst,
                    b_dst,
                    0,
                    n_j,
                )
            });
            self.qs = q_next;
            self.dense_b = b_next;
            sum2(parts)
        };

        self.dense_active = pairs;
        let poly = [g02[0], self.claim.sub(g02[0]), g02[1]];
        self.last_poly = poly;
        self.cached_poly = Some(poly);
    }
}

impl Sc1Source for DevelopSc1<'_> {
    fn round_poly(&mut self) -> [Fq4; 3] {
        if let Some(poly) = self.cached_poly.take() {
            return poly;
        }
        let i = self.rs.len();
        assert_eq!(i, 0, "rounds >= 1 are pre-evaluated during bind");
        let [a0l, a1l, _, a0h, a1h, _] = self.r01_acc;
        let sl = a0l.add(a1l);
        let sh = a0h.add(a1h);
        let g0 = sl;
        let g1 = sh.mul_f(F::from_u64(LIMB_RADIX));
        let g2 = sh.add(sh).sub(sl).mul_f(F::from_u64(2 * LIMB_RADIX - 1));
        let poly = [g0, g1, g2];
        self.last_poly = poly;
        poly
    }

    fn bind(&mut self, r: Fq4) {
        let i = self.rs.len();
        self.rs.push(r);
        self.claim = eval_quad_012(self.last_poly, r);
        match i {
            0 => {
                self.qscale = Fq4::ONE.add(r.mul_f(F::from_u64(LIMB_RADIX - 1)));
                let [a0l, a1l, cl, a0h, a1h, ch] = self.r01_acc;
                let a2l = a0l
                    .add(a1l.add(a1l).add(a1l).add(a1l))
                    .sub(cl.add(cl));
                let a2h = a0h
                    .add(a1h.add(a1h).add(a1h).add(a1h))
                    .sub(ch.add(ch));
                let w0 = self.qscale.mul(Fq4::ONE.sub(r));
                let w1 = self.qscale.mul(r);
                let g0 = w0.mul(a0l).add(w1.mul(a0h));
                let g1 = w0.mul(a1l).add(w1.mul(a1h));
                debug_assert_eq!(g0.add(g1), self.claim);
                let g2 = w0.mul(a2l).add(w1.mul(a2h));
                let poly = [g0, g1, g2];
                self.last_poly = poly;
                self.cached_poly = Some(poly);
            }
            1 => self.bind_in_ring_fused::<4>(1, r),
            2 => self.bind_in_ring_fused::<8>(2, r),
            3 => self.bind_in_ring_fused::<16>(3, r),
            4 => self.bind_in_ring_fused::<32>(4, r),
            5 => self.bind_round5_materialize_fused(r),
            _ => self.bind_dense_fused(i, r),
        }
    }

    fn finals(&self) -> (Fq4, Fq4) {
        debug_assert!(!self.dense_b.is_empty(), "all rounds bound");
        (self.qs[0], self.dense_b[0])
    }

    fn peak_bytes(&self) -> usize {
        self.peak
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn bench_best_ns(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t0 = crate::clock::Instant::now();
        f();
        best = best.min(t0.elapsed().as_secs_f64() * 1e9);
    }
    best
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn bench_sc1_kernels(reps: usize) {
    use crate::rel::i64_to_f;
    use std::hint::black_box;
    #[inline]
    fn line3(a0: Fq4, a1: Fq4) -> [Fq4; 3] {
        [a0, a1, a1.add(a1).sub(a0)]
    }
    let best_ns = |f: &mut dyn FnMut()| bench_best_ns(reps, f);

    #[cfg(target_arch = "aarch64")]
    println!("KB sc1_default_mode={:?}", a64_sc1_mode());

    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut next_f = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        F::from_u64(s ^ (s >> 31))
    };
    let mut next_fq4 = || Fq4::from_base_coeffs(next_f(), next_f(), next_f(), next_f());

    // 1. Round-0 limb dot products (1024 rings = 32,768 samples).
    let n_rings = 1024usize;
    let n_samples = n_rings * SAMPLES_PER_RING;
    let qs_r0: Vec<Fq4> = (0..n_samples).map(|_| next_fq4()).collect();
    let f_r0: Vec<[u8; RING_D]> = (0..n_rings)
        .map(|i| core::array::from_fn(|k| ((i * 29 + k * 13 + 7) & 0x7f) as u8))
        .collect();
    let ns_r0_old = best_ns(&mut || {
        let mut acc = [Fq4::ZERO; 3];
        for ring in 0..n_rings {
            for j in 0..SAMPLES_PER_RING {
                let q = qs_r0[ring * SAMPLES_PER_RING + j];
                let (bl, bh) = (i64::from(f_r0[ring][2 * j]), i64::from(f_r0[ring][2 * j + 1]));
                let m = [bl, 128 * bh, 255 * (2 * bh - bl)];
                for t in 0..3 {
                    acc[t] = acc[t].add(q.mul_f(i64_to_f(m[t])));
                }
            }
        }
        black_box(acc);
    });
    println!("KB sc1_r0_limb_dots variant=old_eager ns_per_sample={:.2}", ns_r0_old / n_samples as f64);

    let ns_r0_u128 = best_ns(&mut || {
        black_box(sc1_limb_dots_scalar(black_box(&qs_r0), black_box(&f_r0)));
    });
    println!("KB sc1_r0_limb_dots variant=scalar_u128 ns_per_sample={:.2}", ns_r0_u128 / n_samples as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = best_ns(&mut || unsafe {
            black_box(crate::sc2_avx512::sc1_limb_dots_ifma(black_box(&qs_r0), black_box(&f_r0)));
        });
        println!("KB sc1_r0_limb_dots variant=ifma ns_per_sample={:.2}", ns / n_samples as f64);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let ns = best_ns(&mut || unsafe {
            black_box(crate::sc2_avx2::sc1_limb_dots_avx2(black_box(&qs_r0), black_box(&f_r0)));
        });
        println!("KB sc1_r0_limb_dots variant=avx2 ns_per_sample={:.2}", ns / n_samples as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = best_ns(&mut || unsafe {
            black_box(sc1_limb_dots_neon(black_box(&qs_r0), black_box(&f_r0)));
        });
        println!("KB sc1_r0_limb_dots variant=neon ns_per_sample={:.2}", ns / n_samples as f64);
    }

    // 2. Pair fold (`4096` pairs: `8192 -> 4096` Fq4s).
    let npairs = 4096usize;
    let src: Vec<Fq4> = (0..2 * npairs).map(|_| next_fq4()).collect();
    let b_vec: Vec<Fq4> = (0..2 * npairs).map(|_| next_fq4()).collect();
    let mut dst = vec![Fq4::ZERO; npairs];
    let mut b_dst = vec![Fq4::ZERO; npairs];
    let r = next_fq4();

    let ns = best_ns(&mut || {
        sc1_fold_pairs_scalar(black_box(&src), &mut dst, black_box(r));
        black_box(&dst);
    });
    println!("KB sc1_fold_pairs variant=old_scalar ns_per_pair={:.2}", ns / npairs as f64);

    let ns = best_ns(&mut || {
        sc1_fold_pairs_ilp4(black_box(&src), &mut dst, black_box(r));
        black_box(&dst);
    });
    println!("KB sc1_fold_pairs variant=ilp4 ns_per_pair={:.2}", ns / npairs as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = best_ns(&mut || unsafe {
            crate::sc2_avx512::sc1_fold_pairs_ifma(black_box(&src), &mut dst, black_box(r));
            black_box(&dst);
        });
        println!("KB sc1_fold_pairs variant=ifma ns_per_pair={:.2}", ns / npairs as f64);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let ns = best_ns(&mut || unsafe {
            crate::sc2_avx2::sc1_fold_pairs_avx2(black_box(&src), &mut dst, black_box(r));
            black_box(&dst);
        });
        println!("KB sc1_fold_pairs variant=avx2 ns_per_pair={:.2}", ns / npairs as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = best_ns(&mut || unsafe {
            sc1_fold_pairs_neon(black_box(&src), &mut dst, black_box(r));
            black_box(&dst);
        });
        println!("KB sc1_fold_pairs variant=neon ns_per_pair={:.2}", ns / npairs as f64);
    }

    // 3. Pair round_poly evaluation (`4096` pairs).
    let ns = best_ns(&mut || {
        let mut acc = [Fq4::ZERO; 3];
        for u in 0..npairs {
            let lq = line3(src[2 * u], src[2 * u + 1]);
            let lb = line3(b_vec[2 * u], b_vec[2 * u + 1]);
            for t in 0..3 {
                acc[t] = acc[t].add(lq[t].mul(lb[t]));
            }
        }
        black_box(acc);
    });
    println!("KB sc1_eval_pairs variant=old_eager ns_per_pair={:.2}", ns / npairs as f64);

    let ns = best_ns(&mut || {
        black_box(sc1_eval_pairs_scalar(black_box(&src), black_box(&b_vec)));
    });
    println!("KB sc1_eval_pairs variant=scalar_acc ns_per_pair={:.2}", ns / npairs as f64);

    let ns = best_ns(&mut || {
        black_box(sc1_eval_pairs_ilp4(black_box(&src), black_box(&b_vec)));
    });
    println!("KB sc1_eval_pairs variant=ilp4 ns_per_pair={:.2}", ns / npairs as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = best_ns(&mut || unsafe {
            black_box(crate::sc2_avx512::sc1_eval_pairs_ifma(black_box(&src), black_box(&b_vec)));
        });
        println!("KB sc1_eval_pairs variant=ifma ns_per_pair={:.2}", ns / npairs as f64);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let ns = best_ns(&mut || unsafe {
            black_box(crate::sc2_avx2::sc1_eval_pairs_avx2(black_box(&src), black_box(&b_vec)));
        });
        println!("KB sc1_eval_pairs variant=avx2 ns_per_pair={:.2}", ns / npairs as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = best_ns(&mut || unsafe {
            black_box(sc1_eval_pairs_neon(black_box(&src), black_box(&b_vec)));
        });
        println!("KB sc1_eval_pairs variant=neon ns_per_pair={:.2}", ns / npairs as f64);
    }

    // 4. Fused dense fold + eval (`2048` next-pairs: `8192 -> 4096` Fq4s + round_poly).
    let next_pairs = npairs / 2;
    let ns = best_ns(&mut || {
        black_box(sc1_fold_eval_dense_scalar(
            black_box(&src),
            black_box(&b_vec),
            2 * npairs,
            black_box(r),
            &mut dst,
            &mut b_dst,
            0,
            next_pairs,
        ));
    });
    println!("KB sc1_fold_eval_dense variant=old_scalar ns_per_next_pair={:.2}", ns / next_pairs as f64);

    let ns = best_ns(&mut || {
        black_box(sc1_fold_eval_dense_ilp4(
            black_box(&src),
            black_box(&b_vec),
            2 * npairs,
            black_box(r),
            &mut dst,
            &mut b_dst,
            0,
            next_pairs,
        ));
    });
    println!("KB sc1_fold_eval_dense variant=ilp4 ns_per_next_pair={:.2}", ns / next_pairs as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = best_ns(&mut || unsafe {
            black_box(crate::sc2_avx512::sc1_fold_eval_dense_ifma(
                black_box(&src),
                black_box(&b_vec),
                2 * npairs,
                black_box(r),
                &mut dst,
                &mut b_dst,
                0,
                next_pairs,
            ));
        });
        println!("KB sc1_fold_eval_dense variant=ifma ns_per_next_pair={:.2}", ns / next_pairs as f64);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let ns = best_ns(&mut || unsafe {
            black_box(crate::sc2_avx2::sc1_fold_eval_dense_avx2(
                black_box(&src),
                black_box(&b_vec),
                2 * npairs,
                black_box(r),
                &mut dst,
                &mut b_dst,
                0,
                next_pairs,
            ));
        });
        println!("KB sc1_fold_eval_dense variant=avx2 ns_per_next_pair={:.2}", ns / next_pairs as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = best_ns(&mut || unsafe {
            black_box(sc1_fold_eval_dense_neon(
                black_box(&src),
                black_box(&b_vec),
                2 * npairs,
                black_box(r),
                &mut dst,
                &mut b_dst,
                0,
                next_pairs,
            ));
        });
        println!("KB sc1_fold_eval_dense variant=neon ns_per_next_pair={:.2}", ns / next_pairs as f64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use crate::greyhound::Params;
    use crate::sumcheck_ext::{
        prove_masked_sc1_source, prove_masked_sc1_table_ext, Transcript, UniSumMask4,
    };
    use crate::xof::Shake256;
    use crate::zk::Shake256Rng;
    use zkd_dng_core::{
        CfaPhase, CropRect, DevDescriptor, RedactionBox, SiteKind, ToneParams, TonePoint,
        DEFAULT_KERNEL_SHIFT, TONE_POINT_MAX,
    };

    fn test_desc(cfa: CfaPhase, w: usize, h: usize, edited: bool) -> DevDescriptor {
        let mut wb_gains = [256u32; 4];
        for (pos, g) in wb_gains.iter_mut().enumerate() {
            *g = match cfa.site_at_pos(pos) {
                SiteKind::R => 525,
                SiteKind::Gr | SiteKind::Gb => 256,
                SiteKind::B => 397,
            };
        }
        let mut d = DevDescriptor {
            cfa,
            bits: 14,
            black: [512, 513, 512, 511],
            white: 16_383,
            wb_gains,
            wb_shift: 8,
            color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
            matrix_shift: 10,
            kernel_shift: DEFAULT_KERNEL_SHIFT,
            crop: None,
            redactions: Vec::new(),
            tone: ToneParams {
                exposure_ev_hundredths: 35,
                curve: vec![
                    TonePoint { x: 0, y: 0 },
                    TonePoint { x: 5_000, y: 5_000 },
                    TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
                ],
            },
            output_bits: 8,
        };
        if edited {
            let (cw, ch) = (w - 8, h - 8);
            d.crop = Some(CropRect { x: 4, y: 2, width: cw, height: ch });
            d.redactions = vec![RedactionBox {
                x: 2,
                y: 4,
                width: cw / 3,
                height: ch / 3,
                fill: [0, 0, 0],
            }];
        }
        d
    }

    #[test]
    fn sc1_kernels_differential_random_and_worst_case() {
        let mut xof = Shake256::new();
        xof.absorb(b"sc1-kernels-diff");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let edges = [
            Fq4::ZERO,
            Fq4::ONE,
            top,
            Fq4::from_base_coeffs(F(P - 1), F(0), F(1 << 32), F(P - 2)),
        ];

        // 1. Limb-round dot products on worst-case (`P - 1`, `127`), odd ring counts, unaligned slices.
        let total_rings = 23usize;
        let qs_full: Vec<Fq4> = (0..(total_rings + 2) * SAMPLES_PER_RING)
            .map(|i| if i < 16 { edges[i % 4] } else if i % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();
        let f_full: Vec<[u8; RING_D]> = (0..total_rings + 2)
            .map(|r| {
                let mut b = [0u8; RING_D];
                xof.squeeze(&mut b);
                for (k, v) in b.iter_mut().enumerate() {
                    *v = if r == 0 || (r + k) % 7 == 0 { 127 } else if (r + k) % 11 == 0 { 0 } else { *v & 127 };
                }
                b
            })
            .collect();

        for (off, len) in [(0usize, 1usize), (1, 3), (2, 19), (0, total_rings)] {
            let qs = &qs_full[off * SAMPLES_PER_RING..(off + len) * SAMPLES_PER_RING];
            let f = &f_full[off..off + len];
            let want = sc1_limb_dots_scalar(qs, f);
            assert_eq!(sc1_limb_dots(qs, f), want, "limb_dots off={off} len={len}");
            #[cfg(target_arch = "x86_64")]
            crate::simd::with_no_avx512_env(Some("1"), || {
                assert_eq!(sc1_limb_dots(qs, f), want, "avx2 limb_dots off={off} len={len}");
            });
            #[cfg(target_arch = "aarch64")]
            for m in [A64Sc1Mode::Old, A64Sc1Mode::Ilp4, A64Sc1Mode::Neon] {
                with_a64_sc1_mode(m, || {
                    assert_eq!(sc1_limb_dots(qs, f), want, "a64 {m:?} limb_dots off={off} len={len}");
                });
            }
        }

        // 2. Fold, eval, and fused dense fold+eval across odd lengths, unaligned offsets, and P-1.
        let big = 140usize;
        let q_buf: Vec<Fq4> = (0..big)
            .map(|i| if i < 8 { edges[i % 4] } else if i % 6 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();
        let b_buf: Vec<Fq4> = (0..big)
            .map(|i| if i < 8 { edges[(i + 1) % 4] } else if i % 7 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();
        for r in [top, Fq4::ZERO, Fq4::ONE, Fq4::sample_uniform(&mut xof)] {
            for (off, n_pairs) in [(0usize, 1usize), (1, 2), (3, 5), (2, 17), (1, 35)] {
                let src = &q_buf[off..off + 2 * n_pairs];
                let bs = &b_buf[off..off + 2 * n_pairs];
                let mut want_fold = vec![Fq4::ZERO; n_pairs];
                sc1_fold_pairs_scalar(src, &mut want_fold, r);
                let want_eval = sc1_eval_pairs_scalar(src, bs);

                assert_eq!(sc1_eval_pairs_ilp4(src, bs), want_eval);
                let mut ilp_fold = vec![Fq4::ZERO; n_pairs];
                sc1_fold_pairs_ilp4(src, &mut ilp_fold, r);
                assert_eq!(ilp_fold, want_fold);

                let mut got_fold = vec![Fq4::ZERO; n_pairs];
                sc1_fold_pairs(src, &mut got_fold, r);
                assert_eq!(got_fold, want_fold);
                assert_eq!(sc1_eval_pairs(src, bs), want_eval);

                #[cfg(target_arch = "x86_64")]
                crate::simd::with_no_avx512_env(Some("1"), || {
                    let mut avx2_fold = vec![Fq4::ZERO; n_pairs];
                    sc1_fold_pairs(src, &mut avx2_fold, r);
                    assert_eq!(avx2_fold, want_fold);
                    assert_eq!(sc1_eval_pairs(src, bs), want_eval);
                });

                #[cfg(target_arch = "aarch64")]
                for m in [A64Sc1Mode::Old, A64Sc1Mode::Ilp4, A64Sc1Mode::Neon] {
                    with_a64_sc1_mode(m, || {
                        let mut mf = vec![Fq4::ZERO; n_pairs];
                        sc1_fold_pairs(src, &mut mf, r);
                        assert_eq!(mf, want_fold, "a64 {m:?} fold");
                        assert_eq!(sc1_eval_pairs(src, bs), want_eval, "a64 {m:?} eval");
                    });
                }
            }

            for active in [1usize, 2, 3, 5, 8, 9, 15, 32, 33, 67] {
                let qs = &q_buf[1..1 + active];
                let bs = &b_buf[3..3 + active];
                let next_pairs = active.div_ceil(2).div_ceil(2);
                let mut wq = vec![Fq4::ZERO; 2 * next_pairs];
                let mut wb = vec![Fq4::ZERO; 2 * next_pairs];
                let want = sc1_fold_eval_dense_scalar(qs, bs, active, r, &mut wq, &mut wb, 0, next_pairs);

                let mut iq = vec![Fq4::ZERO; 2 * next_pairs];
                let mut ib = vec![Fq4::ZERO; 2 * next_pairs];
                let got_ilp = sc1_fold_eval_dense_ilp4(qs, bs, active, r, &mut iq, &mut ib, 0, next_pairs);
                assert_eq!((got_ilp, &iq, &ib), (want, &wq, &wb), "ilp4 active={active}");

                let mut gq = vec![Fq4::ZERO; 2 * next_pairs];
                let mut gb = vec![Fq4::ZERO; 2 * next_pairs];
                let got = sc1_fold_eval_dense(qs, bs, active, r, &mut gq, &mut gb, 0, next_pairs);
                assert_eq!((got, &gq, &gb), (want, &wq, &wb), "dispatch active={active}");

                #[cfg(target_arch = "x86_64")]
                crate::simd::with_no_avx512_env(Some("1"), || {
                    let mut aq = vec![Fq4::ZERO; 2 * next_pairs];
                    let mut ab = vec![Fq4::ZERO; 2 * next_pairs];
                    let ga = sc1_fold_eval_dense(qs, bs, active, r, &mut aq, &mut ab, 0, next_pairs);
                    assert_eq!((ga, &aq, &ab), (want, &wq, &wb), "avx2 active={active}");
                });

                #[cfg(target_arch = "aarch64")]
                for m in [A64Sc1Mode::Old, A64Sc1Mode::Ilp4, A64Sc1Mode::Neon] {
                    with_a64_sc1_mode(m, || {
                        let mut mq = vec![Fq4::ZERO; 2 * next_pairs];
                        let mut mb = vec![Fq4::ZERO; 2 * next_pairs];
                        let gm = sc1_fold_eval_dense(qs, bs, active, r, &mut mq, &mut mb, 0, next_pairs);
                        assert_eq!((gm, &mq, &mb), (want, &wq, &wb), "a64 {m:?} active={active}");
                    });
                }
            }
        }
    }

    #[test]
    fn develop_sc1_randomized_matches_dense_table_across_threads() {
        let mut xof = Shake256::new();
        xof.absorb(b"develop-sc1-rand-dense");
        let phases = [CfaPhase::Rggb, CfaPhase::Grbg, CfaPhase::Gbrg, CfaPhase::Bggr];
        // Include odd `r` (so `m * r` is odd / non-power-of-two), multiple ring tiles, crops/boxes,
        // and every `with_snapshot(1..=5)` depth across threads 1, 3, 16.
        for (case_idx, &(w, h, m, r, edited, snap_a)) in [
            (64usize, 48usize, 16usize, 7usize, false, Some(1usize)),
            (80, 56, 32, 5, true, Some(3)),
            (96, 64, 16, 13, true, Some(5)),
            (112, 72, 64, 5, false, Some(4)),
            (52, 36, 8, 9, true, None),
        ]
        .iter()
        .enumerate()
        {
            let desc = test_desc(phases[case_idx % 4], w, h, edited);
            let params = Params {
                kappa: 1,
                kappa2: 1,
                m,
                r,
                seed_a: 0,
                seed_b: 0,
                beta_sq: 0,
                linf_cap: 0,
            };
            let op = DevelopOp::new(&desc, w, h, &params).unwrap();
            let mut samples = vec![0u16; w * h];
            for s in &mut samples {
                let mut b = [0u8; 2];
                xof.squeeze(&mut b);
                *s = u16::from_le_bytes(b) & ((1 << 14) - 1);
            }
            let f = op.pack_limbs(&samples).unwrap();
            let flat: Vec<u8> = f.iter().flat_map(|ring| ring.iter().copied()).collect();
            let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
            let ell_v = (RING_D * m * r).next_power_of_two().trailing_zeros() as usize + (case_idx % 2);
            let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let q_dense = op.build_q_table(&rho, ell_v, 2);
            let mask = UniSumMask4::sample_uniform(
                &mut Shake256Rng::from_seed(b"sc1-rand-mask", &[case_idx as u8; 64]),
                ell_v,
            );
            let link = Fq4::sample_uniform(&mut xof);

            let mut tr_ref = Transcript::new(b"sc1-rand-eq");
            let want = prove_masked_sc1_table_ext(q_dense, &flat, &mask, link, &mut tr_ref, 1);
            let want_end = tr_ref.challenge_fq4(b"end");

            let want_snap = match snap_a {
                None => Vec::new(),
                Some(a) => {
                    let qs0 = op.build_q_samples(&rho, 1);
                    let l_fac = Fq4::ONE.add(want.sigma[0].mul_f(F::from_u64(LIMB_RADIX - 1)));
                    let eq_a = eq_table_ext(&want.sigma[1..1 + a]);
                    let per = SAMPLES_PER_RING >> a;
                    let step = 1usize << a;
                    let mut out = Vec::with_capacity(f.len() * per);
                    for ring in 0..f.len() {
                        for h in 0..per {
                            let base = ring * SAMPLES_PER_RING + h * step;
                            let mut s = Fq4::ZERO;
                            for i in 0..step {
                                s = s.add(eq_a[i].mul(qs0[base + i]));
                            }
                            out.push(l_fac.mul(s));
                        }
                    }
                    out
                }
            };

            for threads in [1usize, 3, 16] {
                let mut tr_new = Transcript::new(b"sc1-rand-eq");
                let mut src = DevelopSc1::new(&op, &f, &rho, ell_v, threads);
                if let Some(a) = snap_a {
                    src = src.with_snapshot(a);
                }
                let got = prove_masked_sc1_source(ell_v, &mut src, &mask, link, &mut tr_new);
                assert_eq!(got.proof, want.proof, "case={case_idx} th={threads} proof");
                assert_eq!(got.sigma, want.sigma, "case={case_idx} th={threads} sigma");
                assert_eq!(got.e_final, want.e_final, "case={case_idx} th={threads} e_final");
                assert_eq!(
                    (got.q_t_eval, got.v_eval, got.mask_eval),
                    (want.q_t_eval, want.v_eval, want.mask_eval),
                    "case={case_idx} th={threads} evals"
                );
                assert_eq!(tr_new.challenge_fq4(b"end"), want_end, "case={case_idx} th={threads} tr");
                assert_eq!(src.take_snapshot(), want_snap, "case={case_idx} th={threads} snap");

                #[cfg(target_arch = "aarch64")]
                for m_a64 in [A64Sc1Mode::Old, A64Sc1Mode::Ilp4, A64Sc1Mode::Neon] {
                    with_a64_sc1_mode(m_a64, || {
                        let mut tr_m = Transcript::new(b"sc1-rand-eq");
                        let mut src_m = DevelopSc1::new(&op, &f, &rho, ell_v, threads);
                        if let Some(a) = snap_a {
                            src_m = src_m.with_snapshot(a);
                        }
                        let gm = prove_masked_sc1_source(ell_v, &mut src_m, &mask, link, &mut tr_m);
                        assert_eq!(gm.proof, want.proof, "a64 {m_a64:?} case={case_idx} th={threads}");
                        assert_eq!(
                            (gm.q_t_eval, gm.v_eval),
                            (want.q_t_eval, want.v_eval),
                            "a64 {m_a64:?} finals"
                        );
                        assert_eq!(src_m.take_snapshot(), want_snap, "a64 {m_a64:?} snap");
                    });
                }
            }
        }
    }

    #[test]
    fn sc1_r01_and_factored_kernels_match_reference() {
        let mut xof = Shake256::new();
        xof.absorb(b"sc1-b7-diff");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));

        // 0. `eval_quad_012` matches polynomial evaluation at 0, 1, 2 and random points.
        let c0 = Fq4::sample_uniform(&mut xof);
        let c1 = Fq4::sample_uniform(&mut xof);
        let c2 = top;
        let eval_poly = |x: Fq4| c0.add(x.mul(c1.add(x.mul(c2))));
        let vals = [eval_poly(Fq4::ZERO), eval_poly(Fq4::ONE), eval_poly(Fq4::from_u64(2))];
        for x in [Fq4::ZERO, Fq4::ONE, Fq4::from_u64(2), top, Fq4::sample_uniform(&mut xof)] {
            assert_eq!(eval_quad_012(vals, x), eval_poly(x));
        }

        // 1. `R01PairAcc`: random, all-max (P-1 x 127 & P-1 x 255), all-zero, sparse, > FLUSH_PAIRS=1024.
        let all_modes = || -> Vec<R01AccMode> {
            let mut m = vec![R01AccMode::Scalar];
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                m.push(R01AccMode::Ifma);
            }
            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_allowed() {
                m.push(R01AccMode::Avx2);
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            m.push(R01AccMode::Neon);
            m
        };

        for &(n_pairs, kind) in &[
            (1usize, 0u8),
            (3, 1),
            (15, 2),
            (1025, 3), // all-max P-1 x 255 crossing IFMA flush threshold 1024
            (1050, 4), // sparse crossing flush threshold
            (2050, 0), // random crossing 2x flush threshold
        ] {
            let qs: Vec<Fq4> = match kind {
                1 => vec![Fq4::ZERO; 2 * n_pairs],
                3 => vec![top; 2 * n_pairs],
                _ => (0..2 * n_pairs)
                    .map(|i| if i % 19 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                    .collect(),
            };
            let mut limbs = vec![0u8; 4 * n_pairs];
            match kind {
                1 => {}
                2 => limbs.fill(127),
                3 => limbs.fill(255),
                4 => {
                    for u in 0..n_pairs {
                        if u % 13 == 0 {
                            limbs[4 * u + (u % 4)] = 127;
                        }
                    }
                }
                _ => {
                    xof.squeeze(&mut limbs);
                    for b in &mut limbs {
                        *b &= 127;
                    }
                }
            }
            let mut ref_acc = R01PairAcc::with_mode(R01AccMode::Scalar);
            ref_acc.add_slice(&qs, &limbs);
            let expected = ref_acc.finish();

            for mode in all_modes() {
                // Feed in odd-sized sub-slices (1, 3, 7, 16 pairs) like `row_out` flushes.
                let mut acc = R01PairAcc::with_mode(mode);
                let mut off = 0usize;
                let mut step = 1usize;
                while off < n_pairs {
                    let take = step.min(n_pairs - off);
                    acc.add_slice(&qs[2 * off..2 * (off + take)], &limbs[4 * off..4 * (off + take)]);
                    off += take;
                    step = match step {
                        1 => 3,
                        3 => 7,
                        7 => 16,
                        _ => 11,
                    };
                }
                assert_eq!(acc.finish(), expected, "r01 n_pairs={n_pairs} kind={kind}");
            }
        }

        // 2. `InRingFactoredAcc<W>` for W in {4, 8, 16, 32} across random, all-max, zero, sparse,
        //    and > FLUSH_PAIRS=512 (70 rings x 8 pairs = 560 pairs for W=4).
        fn check_factored<const W: usize>(
            xof: &mut Shake256,
            top: Fq4,
            modes: &[R01AccMode],
        ) {
            let per_next = RING_D / W;
            let k_vars = W.trailing_zeros() as usize;
            let rs: Vec<Fq4> = (0..k_vars).map(|_| Fq4::sample_uniform(xof)).collect();
            let eq_tab = eq_table_ext(&rs);

            for &(n_rings, kind) in &[(1usize, 0u8), (3, 1), (17, 2), (33, 3), (70, 3), (75, 0)] {
                let qs: Vec<Fq4> = match kind {
                    1 => vec![Fq4::ZERO; n_rings * per_next],
                    3 => vec![top; n_rings * per_next],
                    _ => (0..n_rings * per_next)
                        .map(|i| if i % 11 == 0 { top } else { Fq4::sample_uniform(xof) })
                        .collect(),
                };
                let mut f = vec![[0u8; RING_D]; n_rings];
                match kind {
                    1 => {}
                    2 => {
                        for (r, ring) in f.iter_mut().enumerate() {
                            ring[(r * 13) % RING_D] = 127;
                        }
                    }
                    3 => {
                        for ring in &mut f {
                            // Exercise both 127 (honest limb max) and 255 (worst-case u8).
                            ring.fill(if n_rings == 33 { 255 } else { 127 });
                        }
                    }
                    _ => {
                        for ring in &mut f {
                            xof.squeeze(ring);
                            for b in ring.iter_mut() {
                                *b &= 127;
                            }
                        }
                    }
                }
                // Direct reference: fold `f` with `eq_tab`, then `sc1_eval_pairs_scalar`.
                let mut b_ref = vec![Fq4::ZERO; n_rings * per_next];
                for r in 0..n_rings {
                    for p in 0..per_next {
                        b_ref[r * per_next + p] =
                            Fq4::dot_u8(&eq_tab, &f[r][p * W..(p + 1) * W]);
                    }
                }
                let p_ref = sc1_eval_pairs_scalar(&qs, &b_ref);
                let expected = [p_ref[0], p_ref[2]];

                for &mode in modes {
                    let mut acc = InRingFactoredAcc::<W>::with_mode(mode);
                    let mut r0 = 0usize;
                    while r0 < n_rings {
                        let r1 = (r0 + RING_TILE).min(n_rings);
                        acc.add_tile(&qs[r0 * per_next..r1 * per_next], &f[r0..r1]);
                        r0 = r1;
                    }
                    assert_eq!(
                        acc.finish_contract(&eq_tab),
                        expected,
                        "factored W={W} n_rings={n_rings} kind={kind}"
                    );
                }
            }
        }
        let modes = all_modes();
        check_factored::<4>(&mut xof, top, &modes);
        check_factored::<8>(&mut xof, top, &modes);
        check_factored::<16>(&mut xof, top, &modes);
        check_factored::<32>(&mut xof, top, &modes);

        // 3. `sc1_eval_pairs_02` and `sc1_fold_eval_dense_02` vs full 3-point reference.
        let q_buf: Vec<Fq4> = (0..140)
            .map(|i| if i % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();
        let b_buf: Vec<Fq4> = (0..140)
            .map(|i| if i % 7 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();
        let r = Fq4::sample_uniform(&mut xof);
        for n_pairs in [1usize, 2, 5, 17, 35] {
            let want3 = sc1_eval_pairs_scalar(&q_buf[..2 * n_pairs], &b_buf[..2 * n_pairs]);
            let want = [want3[0], want3[2]];
            assert_eq!(sc1_eval_pairs_02_scalar(&q_buf[..2 * n_pairs], &b_buf[..2 * n_pairs]), want);
            assert_eq!(sc1_eval_pairs_02_ilp4(&q_buf[..2 * n_pairs], &b_buf[..2 * n_pairs]), want);
            assert_eq!(sc1_eval_pairs_02(&q_buf[..2 * n_pairs], &b_buf[..2 * n_pairs]), want);
        }
        for active in [1usize, 2, 3, 5, 8, 9, 33, 67] {
            let next_pairs = active.div_ceil(2).div_ceil(2);
            let (mut wq, mut wb) = (vec![Fq4::ZERO; 2 * next_pairs], vec![Fq4::ZERO; 2 * next_pairs]);
            let want3 = sc1_fold_eval_dense_scalar(
                &q_buf[..active], &b_buf[..active], active, r, &mut wq, &mut wb, 0, next_pairs,
            );
            let want = [want3[0], want3[2]];
            let (mut gq, mut gb) = (vec![Fq4::ZERO; 2 * next_pairs], vec![Fq4::ZERO; 2 * next_pairs]);
            let got = sc1_fold_eval_dense_02(
                &q_buf[..active], &b_buf[..active], active, r, &mut gq, &mut gb, 0, next_pairs,
            );
            assert_eq!((got, gq, gb), (want, wq, wb), "dense_02 active={active}");
        }

        // 4. Parallel `bind_dense_fused` path (`next_pairs >= 512`, 256x288 => 2304 rings).
        let (w, h) = (256usize, 288usize);
        let desc = test_desc(CfaPhase::Rggb, w, h, false);
        let params = Params {
            kappa: 1,
            kappa2: 1,
            m: 128,
            r: 18,
            seed_a: 0,
            seed_b: 0,
            beta_sq: 0,
            linf_cap: 0,
        };
        let op = DevelopOp::new(&desc, w, h, &params).unwrap();
        let samples: Vec<u16> = (0..w * h).map(|i| ((i * 73 + 19) & 0x3fff) as u16).collect();
        let f = op.pack_limbs_par(&samples, 4).unwrap();
        let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
        let ell_v = (RING_D * 128 * 18).next_power_of_two().trailing_zeros() as usize;
        let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let mask = UniSumMask4::sample_uniform(
            &mut Shake256Rng::from_seed(b"sc1-par-dense-mask", &[0x33u8; 64]),
            ell_v,
        );
        let link = Fq4::sample_uniform(&mut xof);
        let mut tr1 = Transcript::new(b"sc1-par-dense");
        let mut src1 = DevelopSc1::new(&op, &f, &rho, ell_v, 1).with_snapshot(4);
        let p1 = prove_masked_sc1_source(ell_v, &mut src1, &mask, link, &mut tr1);
        let snap1 = src1.take_snapshot();
        for th in [3usize, 8] {
            let mut tr = Transcript::new(b"sc1-par-dense");
            let mut src = DevelopSc1::new(&op, &f, &rho, ell_v, th).with_snapshot(4);
            let p = prove_masked_sc1_source(ell_v, &mut src, &mask, link, &mut tr);
            assert_eq!(p.proof, p1.proof, "par dense th={th}");
            assert_eq!((p.q_t_eval, p.v_eval), (p1.q_t_eval, p1.v_eval));
            assert_eq!(src.take_snapshot(), snap1);
        }
    }
}
