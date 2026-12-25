//! Unified certified challenge sampler and honest-response tail bounds over
//! `R_q = Z_q[X] / (X^64 + 1)` (`D = 64`, `q = 2^64 - 2^32 - 31`).
//!
//! # Certified Challenge Family
//! Every sampled challenge `c in {-2, -1, 0, 1, 2}^64` satisfies three deterministic predicates:
//! 1. Stride-4 lane squared l2 cap: for each `a in 0..4`, `sum_{b=0}^{15} c[4*b + a]^2 <= 63`
//!    (so `||c||_2^2 <= 252`, and every nonzero difference `c - c'` has lane squared l2 norm
//!    at most `4 * 63 = 252 <= 255 < q^(1/8)`, guaranteeing invertibility in `R_q`).
//! 2. l1 norm cap: `||c||_1 = sum_{j=0}^{63} |c_j| <= 96`.
//! 3. Canonical-embedding operator-norm cap: `max_{k in 0..64} |c(zeta^(2k+1))| < 27`, certified
//!    with a floating-point-free Q48 fixed-point evaluation so every platform makes the exact
//!    same acceptance decision.
//!
//! Candidates are drawn uniformly from `{-2, -1, 0, 1, 2}^64` using unbiased per-byte rejection
//! (`v < 255`, `c_j = (v % 5) as i8 - 2`) from a `Shake256` stream and resampled until all three
//! predicates hold. By exact 10th-moment Markov + integer DP certification, the acceptance
//! probability satisfies `P_acc > 0.4209694136`, certifying cardinality `|C_acc| > 2^147.35518`.

use crate::field::{F, P};
use crate::ring::{Rq, D};
use crate::xof::Shake256;

/// Maximum squared l2 norm of each stride-4 lane `A_a(c) = (c[a], c[a+4], ..., c[a+60])`.
pub const CHALLENGE_LANE_L2_SQ_MAX: i64 = 63;
/// Maximum global squared l2 norm across all 4 lanes (`4 * 63 = 252`).
pub const CHALLENGE_L2_SQ_MAX: usize = 4 * (CHALLENGE_LANE_L2_SQ_MAX as usize);
/// Maximum l1 norm of an accepted challenge.
pub const CHALLENGE_L1_MAX: i64 = 96;
/// Strict upper bound Gamma on the canonical-embedding operator norm `max_k |c(zeta^(2k+1))|`.
pub const CHALLENGE_OP_NORM_MAX: u64 = 27;

/// Certified lower bound on `Pr[c in C_acc]` over `Unif({-2, -1, 0, 1, 2}^64)`,
/// obtained from the exact 10th-moment Markov bound (`E[|S|^10] = 3_723_330_518_912`,
/// double Q48 margin `R = 27 - 10^-11`), exact l1 tail DP (`Pr[||c||_1 >= 97] = 0.000341601...`),
/// and exact lane tail `4 * (2/5)^16`.
pub const CERTIFIED_P_ACC_LOWER_BOUND: f64 = 0.4209694136;

/// Fixed-point scale `2^48` for deterministic integer operator-norm evaluation.
const COS_Q48_SHIFT: u32 = 48;
const COS_Q48_SCALE: u128 = 1u128 << COS_Q48_SHIFT;

/// Quarter-wave table: `round(2^48 * cos(pi * m / 64))` for `m = 0..=32`.
/// Each entry has absolute rounding error `< 0.5` LSB (max error `0.4948` LSB).
const COS_Q48_QUARTER: [i64; 33] = [
    281_474_976_710_656,
    281_135_927_774_060,
    280_119_597_762_857,
    278_428_435_105_065,
    276_066_513_959_654,
    273_039_524_401_543,
    269_354_758_713_711,
    265_021_093_819_447,
    260_048_969_897_066,
    254_450_365_228_604,
    248_238_767_343_086,
    241_429_140_523_890,
    234_037_889_758_477,
    226_082_821_217_338,
    217_583_099_357_370,
    208_559_200_753_021,
    199_032_864_766_430,
    189_027_041_175_397,
    178_565_834_885_359,
    167_674_447_858_562,
    156_379_118_400_326,
    144_707_057_948_671,
    132_686_385_519_577,
    120_346_059_965_811,
    107_715_810_212_518,
    94_826_063_637_631,
    81_707_872_769_660,
    68_392_840_479_422,
    54_913_043_845_964,
    41_300_956_880_066,
    27_589_372_291_508,
    13_811_322_488_556,
    0,
];

/// Full 128-entry table of `round(2^48 * cos(pi * m / 64))` for `m = 0..128`,
/// built at compile time by exact quadrant symmetry so that:
/// - `COS_Q48[(m + 64) & 127] == -COS_Q48[m & 127]`,
/// - `COS_Q48[(128 - m) & 127] == COS_Q48[m & 127]`,
/// - `sin(pi * m / 64)` is read at `(m + 96) & 127`, with
///   `COS_Q48[(128 - m + 96) & 127] == -COS_Q48[(m + 96) & 127]`.
///
/// These exact integer symmetries make the Q48 acceptance predicate strictly invariant
/// under every Galois automorphism `X -> X^u` (`u` odd).
const fn build_cos_q48() -> [i64; 2 * D] {
    let mut table = [0i64; 2 * D];
    let mut m = 0usize;
    while m < 2 * D {
        table[m] = if m <= 32 {
            COS_Q48_QUARTER[m]
        } else if m <= 64 {
            -COS_Q48_QUARTER[64 - m]
        } else if m <= 96 {
            -COS_Q48_QUARTER[m - 64]
        } else {
            COS_Q48_QUARTER[128 - m]
        };
        m += 1;
    }
    table
}

const COS_Q48: [i64; 2 * D] = build_cos_q48();

/// Compute the conservative Q48 complex-modulus error margin `ceil(l1_bound * sqrt(2) / 2)`
/// for a polynomial with l1 norm at most `l1_bound`.
///
/// Since each `COS_Q48` entry rounds within `1/2` LSB, each component (`re`, `im`) has error
/// at most `l1_bound / 2`, so the Euclidean error is at most `(sqrt(2) / 2) * l1_bound`.
/// Using `0.707107 > sqrt(2) / 2 = 0.7071067811865475...` yields `68` at `l1_bound = 96`
/// (strictly above `48 * sqrt(2) = 67.88225...`, i.e., `2.42e-13` in unscaled units).
#[inline]
const fn q48_modulus_error_margin(l1_bound: u128) -> u128 {
    (l1_bound * 707_107).div_ceil(1_000_000)
}

/// Short zero-mean challenge ring element in `Z[X] / (X^64 + 1)` with coefficients in
/// `{-2, -1, 0, 1, 2}`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Challenge(pub [i8; D]);

impl Challenge {
    /// Embed the challenge into `R_q` (`-2 -> P - 2`, `-1 -> P - 1`, `0 -> 0`, `1 -> 1`, `2 -> 2`).
    pub fn to_rq(&self) -> Rq {
        let mut out = [F::ZERO; D];
        for k in 0..D {
            out[k] = match self.0[k] {
                -2 => F(P - 2),
                -1 => F(P - 1),
                0 => F::ZERO,
                1 => F::ONE,
                2 => F(2),
                other => panic!("challenge coefficient {other} outside {{-2, -1, 0, 1, 2}}"),
            };
        }
        Rq(out)
    }

    /// Evaluate the 32 Q48 squared complex magnitudes `re_hat_k^2 + im_hat_k^2` at the
    /// conjugate-pair representatives `zeta^(2k+1) = exp(i * pi * (2k+1) / 64)` (`k in 0..32`).
    pub fn op_norm_sq_q48_table(&self) -> [u128; D / 2] {
        let mut nz_idx = [0usize; D];
        let mut nz_val = [0i64; D];
        let mut nnz = 0usize;
        for (j, &cj) in self.0.iter().enumerate() {
            if cj != 0 {
                nz_idx[nnz] = j;
                nz_val[nnz] = cj as i64;
                nnz += 1;
            }
        }

        let mut mags_sq = [0u128; D / 2];
        for (k, slot) in mags_sq.iter_mut().enumerate() {
            let freq = 2 * k + 1;
            let mut re = 0i64;
            let mut im = 0i64;
            for p in 0..nnz {
                let angle = (freq * nz_idx[p]) & 127;
                let cv = nz_val[p];
                re += cv * COS_Q48[angle];
                im += cv * COS_Q48[(angle + 96) & 127];
            }
            let r = re.unsigned_abs() as u128;
            let i = im.unsigned_abs() as u128;
            *slot = r * r + i * i;
        }
        mags_sq
    }

    /// Deterministic floating-point-free acceptance test for all three challenge predicates:
    /// 1. Stride-4 lane squared l2 norm `sum_{b=0}^{15} c[4*b + a]^2 <= lane_l2_sq_max` for `a in 0..4`.
    /// 2. l1 norm `sum_{j=0}^{63} |c[j]| <= l1_max`.
    /// 3. Q48 fixed-point operator norm: for every `k in 0..32` (covering all 64 primitive
    ///    128-th roots by conjugate symmetry),
    ///    `re_hat_k^2 + im_hat_k^2 <= (gamma * 2^48 - err)^2`
    ///    where `err = ceil(l1_max * 0.707107)` bounds the worst-case Q48 complex-modulus
    ///    rounding error (`<= l1_max * sqrt(2) / 2`; `68` LSBs = `2.42e-13` at `l1_max = 96`).
    ///
    /// Because `|c_j| <= 128`, `|re_hat_k|, |im_hat_k| <= 8192 * 2^48 = 2^61 < i64::MAX` and
    /// `re_hat_k^2 + im_hat_k^2 <= 2^123 < u128::MAX`, so all integer operations are overflow-free.
    pub fn passes_lane_and_op_bound(&self, lane_l2_sq_max: i64, l1_max: i64, gamma: u64) -> bool {
        if lane_l2_sq_max < 0 || l1_max < 0 {
            return false;
        }

        let mut lane_sq = [0i64; 4];
        let mut l1 = 0i64;
        for (j, &cj) in self.0.iter().enumerate() {
            let v = cj as i64;
            l1 += v.abs();
            lane_sq[j & 3] += v * v;
        }
        if l1 > l1_max || lane_sq.iter().any(|&s| s > lane_l2_sq_max) {
            return false;
        }

        let err_q48 = q48_modulus_error_margin(l1_max as u128);
        let scaled_limit = (gamma as u128) * COS_Q48_SCALE;
        if err_q48 >= scaled_limit {
            return false;
        }
        let max_mag_q48 = scaled_limit - err_q48;
        let max_mag_sq_q96 = max_mag_q48 * max_mag_q48;

        let mut nz_idx = [0usize; D];
        let mut nz_val = [0i64; D];
        let mut nnz = 0usize;
        for (j, &cj) in self.0.iter().enumerate() {
            if cj != 0 {
                nz_idx[nnz] = j;
                nz_val[nnz] = cj as i64;
                nnz += 1;
            }
        }

        for k in 0..(D / 2) {
            let freq = 2 * k + 1;
            let mut re = 0i64;
            let mut im = 0i64;
            for p in 0..nnz {
                let angle = (freq * nz_idx[p]) & 127;
                let cv = nz_val[p];
                re += cv * COS_Q48[angle];
                im += cv * COS_Q48[(angle + 96) & 127];
            }
            let r = re.unsigned_abs() as u128;
            let i = im.unsigned_abs() as u128;
            if r * r + i * i > max_mag_sq_q96 {
                return false;
            }
        }
        true
    }

    /// Complete validator for the certified challenge family:
    /// checks the coefficient alphabet `c_j in {-2, -1, 0, 1, 2}` together with
    /// `lane_l2_sq <= 63`, `l1 <= 96`, and Q48 operator norm `< 27`.
    #[inline]
    pub fn is_valid_certified(&self) -> bool {
        self.0.iter().all(|&c| (-2..=2).contains(&c))
            && self.passes_lane_and_op_bound(
                CHALLENGE_LANE_L2_SQ_MAX,
                CHALLENGE_L1_MAX,
                CHALLENGE_OP_NORM_MAX,
            )
    }

    /// Sample one unfiltered candidate uniformly from `{-2, -1, 0, 1, 2}^64` via unbiased
    /// per-byte rejection (`v < 255`, `c_j = (v % 5) as i8 - 2`), squeezing up to 8 bytes per call
    /// with zero discarded stream bytes.
    pub fn sample_candidate(xof: &mut Shake256) -> Challenge {
        let mut coeffs = [0i8; D];
        let mut filled = 0usize;
        let mut buf = [0u8; 8];
        while filled < D {
            let need = (D - filled).min(buf.len());
            xof.squeeze(&mut buf[..need]);
            for &v in &buf[..need] {
                if v < 255 {
                    coeffs[filled] = (v % 5) as i8 - 2;
                    filled += 1;
                }
            }
        }
        Challenge(coeffs)
    }

    /// Sample one accepted challenge from the certified family (`lane_l2_sq <= 63`, `l1 <= 96`,
    /// `||c||_op < 27`), resampling rejected candidates from the same `Shake256` stream.
    pub fn sample_lane_from_xof(xof: &mut Shake256) -> Challenge {
        loop {
            let cand = Self::sample_candidate(xof);
            if cand.is_valid_certified() {
                return cand;
            }
        }
    }

    /// Apply the Galois automorphism `sigma_u: X -> X^u mod (X^64 + 1)` for odd `u`.
    pub fn galois_aut(&self, u: usize) -> Challenge {
        assert!(u & 1 == 1, "Galois exponent u must be odd");
        let mut out = [0i8; D];
        for (j, &cj) in self.0.iter().enumerate() {
            let exp = (u * j) & (2 * D - 1);
            if exp < D {
                out[exp] = cj;
            } else {
                out[exp - D] = -cj;
            }
        }
        Challenge(out)
    }

    /// Accumulate `acc += self * x` in `R_q` using only field additions and subtractions.
    ///
    /// On AArch64 the additions run in NEON lanes ([`Challenge::mac_rq_into_neon`]).
    #[inline]
    pub fn mac_rq_into(&self, x: &Rq, acc: &mut [F; D]) {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { self.mac_rq_into_neon(x, acc) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if crate::mac16::wasm_simd_enabled() {
                self.mac_rq_into_wasm(x, acc);
                return;
            }
            self.mac_rq_into_scalar(x, acc);
        }
    }

    /// WebAssembly SIMD128 form of the deferred-addition kernel of the AArch64 path (same
    /// windows, same split 32-bit halves in 64-bit lanes, one reduction per coefficient).
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn mac_rq_into_wasm(&self, x: &Rq, acc: &mut [F; D]) {
        use core::arch::wasm32::*;

        let mut starts = [0u16; 2 * D + 1];
        let mut n = 0usize;
        for a in 0..D {
            let start = match self.0[a] {
                0 => continue,
                1 | 2 => D - a,
                -1 | -2 => 2 * D - a,
                other => panic!("challenge coefficient {other} outside {{-2, -1, 0, 1, 2}}"),
            } as u16;
            starts[n] = start;
            n += 1;
            if self.0[a] == 2 || self.0[a] == -2 {
                starts[n] = start;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        if n % 2 == 1 {
            starts[n] = (3 * D) as u16;
            n += 1;
        }
        let mut lo = [0u32; 4 * D];
        let mut hi = [0u32; 4 * D];
        for b in 0..D {
            let v = x.0[b].0;
            let nv = P - v;
            lo[D + b] = v as u32;
            hi[D + b] = (v >> 32) as u32;
            lo[b] = nv as u32;
            hi[b] = (nv >> 32) as u32;
            lo[2 * D + b] = nv as u32;
            hi[2 * D + b] = (nv >> 32) as u32;
        }
        for t in 0..D / 4 {
            let z = u64x2_splat(0);
            let (mut l0, mut l1, mut h0, mut h1) = (z, z, z, z);
            let (mut m0, mut m1, mut g0, mut g1) = (z, z, z, z);
            for pair in starts[..n].as_chunks::<2>().0 {
                let (s0, s1) = (4 * t + pair[0] as usize, 4 * t + pair[1] as usize);
                // SAFETY: every window start is at most 3 D and `4 t + 4 <= D`, so the four
                // words read lie inside the `4 D`-word buffers; wasm loads are unaligned-safe.
                let (vl, vh, wl, wh) = unsafe {
                    (
                        v128_load(lo.as_ptr().add(s0) as *const v128),
                        v128_load(hi.as_ptr().add(s0) as *const v128),
                        v128_load(lo.as_ptr().add(s1) as *const v128),
                        v128_load(hi.as_ptr().add(s1) as *const v128),
                    )
                };
                l0 = i64x2_add(l0, u64x2_extend_low_u32x4(vl));
                l1 = i64x2_add(l1, u64x2_extend_high_u32x4(vl));
                h0 = i64x2_add(h0, u64x2_extend_low_u32x4(vh));
                h1 = i64x2_add(h1, u64x2_extend_high_u32x4(vh));
                m0 = i64x2_add(m0, u64x2_extend_low_u32x4(wl));
                m1 = i64x2_add(m1, u64x2_extend_high_u32x4(wl));
                g0 = i64x2_add(g0, u64x2_extend_low_u32x4(wh));
                g1 = i64x2_add(g1, u64x2_extend_high_u32x4(wh));
            }
            let ls = [i64x2_add(l0, m0), i64x2_add(l1, m1)];
            let hs = [i64x2_add(h0, g0), i64x2_add(h1, g1)];
            for k in 0..4 {
                let (lv, hv) = match k {
                    0 => (u64x2_extract_lane::<0>(ls[0]), u64x2_extract_lane::<0>(hs[0])),
                    1 => (u64x2_extract_lane::<1>(ls[0]), u64x2_extract_lane::<1>(hs[0])),
                    2 => (u64x2_extract_lane::<0>(ls[1]), u64x2_extract_lane::<0>(hs[1])),
                    _ => (u64x2_extract_lane::<1>(ls[1]), u64x2_extract_lane::<1>(hs[1])),
                };
                // Each half-sum is below 2^39, so the total is below 2^72.
                let v = (lv as u128) + ((hv as u128) << 32) + (acc[4 * t + k].0 as u128);
                acc[4 * t + k] = F(crate::field::reduce128_pub(v));
            }
        }
    }

    /// `acc += self * x` with all additions deferred: every non-zero challenge coefficient
    /// `c_a = +-1` selects a 64-coefficient window of the sequence `[-x, x, -x]` (the
    /// coefficients of `+-X^a x` modulo `X^64 + 1`, with `-x` stored as `P - x`), and a
    /// coefficient `+-2` selects its window twice. The low and high 32-bit halves of the
    /// selected words are summed separately in 64-bit lanes, exact for the at most 128 windows,
    /// and each output coefficient is reduced once.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn mac_rq_into_neon(&self, x: &Rq, acc: &mut [F; D]) {
        use core::arch::aarch64::*;

        let mut starts = [0u16; 2 * D + 1];
        let mut n = 0usize;
        for a in 0..D {
            let start = match self.0[a] {
                0 => continue,
                1 | 2 => D - a,
                -1 | -2 => 2 * D - a,
                other => panic!("challenge coefficient {other} outside {{-2, -1, 0, 1, 2}}"),
            } as u16;
            starts[n] = start;
            n += 1;
            if self.0[a] == 2 || self.0[a] == -2 {
                starts[n] = start;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        // An odd count is padded with a window of zeros (offset 3 D of the buffers below).
        if n % 2 == 1 {
            starts[n] = (3 * D) as u16;
            n += 1;
        }

        // Halves of [P - x, x, P - x], followed by 64 zeros for the padding window.
        let mut lo = [0u32; 4 * D];
        let mut hi = [0u32; 4 * D];
        for b in 0..D {
            let v = x.0[b].0;
            let nv = P - v;
            lo[D + b] = v as u32;
            hi[D + b] = (v >> 32) as u32;
            lo[b] = nv as u32;
            hi[b] = (nv >> 32) as u32;
            lo[2 * D + b] = nv as u32;
            hi[2 * D + b] = (nv >> 32) as u32;
        }

        for t in 0..D / 4 {
            let base_lo = lo.as_ptr().add(4 * t);
            let base_hi = hi.as_ptr().add(4 * t);
            let z = vdupq_n_u64(0);
            // Two windows per step on separate accumulators keep the add chains short.
            let (mut l0, mut l1, mut h0, mut h1) = (z, z, z, z);
            let (mut m0, mut m1, mut g0, mut g1) = (z, z, z, z);
            for pair in starts[..n].as_chunks::<2>().0 {
                let (s0, s1) = (pair[0] as usize, pair[1] as usize);
                let vl = vld1q_u32(base_lo.add(s0));
                let vh = vld1q_u32(base_hi.add(s0));
                let wl = vld1q_u32(base_lo.add(s1));
                let wh = vld1q_u32(base_hi.add(s1));
                l0 = vaddw_u32(l0, vget_low_u32(vl));
                l1 = vaddw_high_u32(l1, vl);
                h0 = vaddw_u32(h0, vget_low_u32(vh));
                h1 = vaddw_high_u32(h1, vh);
                m0 = vaddw_u32(m0, vget_low_u32(wl));
                m1 = vaddw_high_u32(m1, wl);
                g0 = vaddw_u32(g0, vget_low_u32(wh));
                g1 = vaddw_high_u32(g1, wh);
            }
            let mut ls = [0u64; 4];
            let mut hs = [0u64; 4];
            vst1q_u64(ls.as_mut_ptr(), vaddq_u64(l0, m0));
            vst1q_u64(ls.as_mut_ptr().add(2), vaddq_u64(l1, m1));
            vst1q_u64(hs.as_mut_ptr(), vaddq_u64(h0, g0));
            vst1q_u64(hs.as_mut_ptr().add(2), vaddq_u64(h1, g1));
            for k in 0..4 {
                // Each half-sum is below 2^39, so the total is below 2^72.
                let v = (ls[k] as u128) + ((hs[k] as u128) << 32) + (acc[4 * t + k].0 as u128);
                acc[4 * t + k] = F(crate::field::reduce128_pub(v));
            }
        }
    }

    /// Reference form of [`Challenge::mac_rq_into`]: one field addition or subtraction per
    /// coefficient pair.
    #[inline]
    pub fn mac_rq_into_scalar(&self, x: &Rq, acc: &mut [F; D]) {
        let xv = &x.0;
        for a in 0..D {
            let ca = self.0[a];
            if ca == 0 {
                continue;
            }
            let split = D - a;
            match ca {
                1 => {
                    for b in 0..split {
                        acc[a + b] = acc[a + b].add(xv[b]);
                    }
                    for b in split..D {
                        acc[b - split] = acc[b - split].sub(xv[b]);
                    }
                }
                -1 => {
                    for b in 0..split {
                        acc[a + b] = acc[a + b].sub(xv[b]);
                    }
                    for b in split..D {
                        acc[b - split] = acc[b - split].add(xv[b]);
                    }
                }
                2 => {
                    for b in 0..split {
                        let dbl = xv[b].add(xv[b]);
                        acc[a + b] = acc[a + b].add(dbl);
                    }
                    for b in split..D {
                        let dbl = xv[b].add(xv[b]);
                        acc[b - split] = acc[b - split].sub(dbl);
                    }
                }
                -2 => {
                    for b in 0..split {
                        let dbl = xv[b].add(xv[b]);
                        acc[a + b] = acc[a + b].sub(dbl);
                    }
                    for b in split..D {
                        let dbl = xv[b].add(xv[b]);
                        acc[b - split] = acc[b - split].add(dbl);
                    }
                }
                other => panic!("challenge coefficient {other} outside {{-2, -1, 0, 1, 2}}"),
            }
        }
    }

    /// Accumulate `acc += self * (f - 128 * 1)` over signed integers in `Z[X] / (X^D + 1)`.
    #[inline]
    pub fn mac_signed_centered_u8_into(&self, f: &[u8; D], acc: &mut [i64; D]) {
        for a in 0..D {
            let ca = self.0[a] as i64;
            if ca == 0 {
                continue;
            }
            let split = D - a;
            for b in 0..split {
                acc[a + b] += ca * ((f[b] as i64) - 128);
            }
            for b in split..D {
                acc[b - split] -= ca * ((f[b] as i64) - 128);
            }
        }
    }

    /// Accumulate `acc += self * f` over signed integers in `Z[X] / (X^D + 1)` with zero offset.
    #[inline]
    pub fn mac_signed_i16_into(&self, f: &[i16; D], acc: &mut [i64; D]) {
        for a in 0..D {
            let ca = self.0[a] as i64;
            if ca == 0 {
                continue;
            }
            let split = D - a;
            for b in 0..split {
                acc[a + b] += ca * (f[b] as i64);
            }
            for b in split..D {
                acc[b - split] -= ca * (f[b] as i64);
            }
        }
    }
}

/// Deterministic worst-case `(beta_sq, linf_cap)` for `z = sum_{i=0}^{r-1} c_i * f_i` where
/// every coefficient of `f_i` has `|f_i| <= max_abs` and `c_i` belongs to the certified family
/// (`||c_i||_1 <= 96`, `||c_i||_op < 27`).
pub fn lane_worst_case_bounds(m: usize, r: usize, max_abs: i64) -> (u128, i64) {
    assert!(max_abs >= 0, "max_abs must be non-negative");
    if m == 0 || r == 0 || max_abs == 0 {
        return (0, 0);
    }
    let linf_cap = (r as i64)
        .saturating_mul(CHALLENGE_L1_MAX)
        .saturating_mul(max_abs);
    let beta_rms = (r as u128)
        .saturating_mul(CHALLENGE_OP_NORM_MAX as u128)
        .saturating_mul(max_abs as u128);
    let beta_sq = (m as u128)
        .saturating_mul(D as u128)
        .saturating_mul(beta_rms)
        .saturating_mul(beta_rms);
    (beta_sq, linf_cap)
}

/// Rigorous honest-response tail bounds `(beta_sq, linf_cap)` for `z = sum_{i=0}^{r-1} c_i * f_i`
/// where `|f_i| <= max_abs` and `c_i` are drawn independently from the certified challenge family
/// (`lane_l2_sq <= 63`, `l1 <= 96`, `||c_i||_op < 27`), worst-case over all witness values in
/// `[-max_abs, max_abs]` with failure probability `<= 2^-46` per bound (combined `<= 2^-45 < 2^-40`).
///
/// Derivation:
/// - **Exact symmetry**: Because `COS_Q48` satisfies exact half-wave and reflection identities in
///   integers, the accepted set `C_acc` is strictly invariant under negation `c -> -c` (so
///   `E[c_i] = 0`, zero drift for every witness) and under every Galois automorphism `sigma_u`
///   (`u` odd in `(Z/128Z)^*`), which acts transitively on the 64 roots `zeta^(2k+1)` while
///   permuting the 32 Q48 squared magnitudes and the 4 lane norms bijectively. By Parseval,
///   `E[|c_i(zeta^(2k+1))|^2 | C_acc] = E[||c_i||_2^2 | C_acc] <= 252` identically for every `k`.
/// - **l2^2 cap (`beta_sq`)**: Write `z = sum_{i=0}^{r-1} Y_i` in `R^{64*m}` with independent
///   zero-mean vectors `Y_i = c_i * f_i`. Each satisfies
///   `||Y_i||_2 <= L_H = 27 * max_abs * sqrt(64 * m)` and
///   `sum_i E[||Y_i||_2^2] <= 252 * 64 * m * r * max_abs^2 =: V_H`.
///   By Pinelis's Hilbert-space Bernstein inequality with `L_2 = 47 * ln 2` (failure `<= 2^-46`,
///   no independence assumption across polynomial coordinates `j`),
///   `beta_2 = ceil(L_H * L_2 / 3 + sqrt((L_H * L_2 / 3)^2 + 2 * V_H * L_2))` and
///   `beta_sq = beta_2^2`.
/// - **l_inf cap (`linf_cap`)**: Conditioning the unconditional covariance `E[c c^T] = 2 * I_64`
///   of `Unif({-2..2}^64)` on `C_acc` (probability `P_acc >= 0.4209694136`) yields
///   `E[c c^T | C_acc] <= (2 / P_acc) * I_64`, hence per-chunk scalar variance
///   `Var((c_i * f_{i,j})_k | C_acc) <= (128 / P_acc) * max_abs^2 =: v_1_inf` with range
///   `|(c_i * f_{i,j})_k| <= M_1 = 96 * max_abs`. Scalar Bernstein plus a union bound over all
///   `64 * m` coordinates with `L_inf = 47 * ln 2 + ln(64 * m)` (failure `<= 2^-46`) gives
///   `linf_cap = ceil(M_1 * L_inf / 3 + sqrt((M_1 * L_inf / 3)^2 + 2 * r * v_1_inf * L_inf))`.
///
/// Both bounds are capped by `lane_worst_case_bounds(m, r, max_abs)`.
pub fn lane_honest_bounds(m: usize, r: usize, max_abs: i64) -> (u128, i64) {
    assert!(max_abs >= 0, "max_abs must be non-negative");
    if m == 0 || r == 0 || max_abs == 0 {
        return (0, 0);
    }
    let (wc_beta_sq, wc_linf) = lane_worst_case_bounds(m, r, max_abs);

    let b_f = max_abs as f64;
    let r_f = r as f64;
    let md = (m as f64) * (D as f64);

    // l2^2 cap via Pinelis Hilbert-space Bernstein (failure <= 2^-46).
    let l_2 = 47.0 * std::f64::consts::LN_2;
    let l_h = (CHALLENGE_OP_NORM_MAX as f64) * b_f * md.sqrt();
    let v_h = md * r_f * (CHALLENGE_L2_SQ_MAX as f64) * b_f * b_f;
    let a_2 = l_h * l_2 / 3.0;
    let beta_2 = (a_2 + (a_2 * a_2 + 2.0 * v_h * l_2).sqrt()).ceil() as u128;
    let beta_sq = beta_2.saturating_mul(beta_2).min(wc_beta_sq);

    // l_inf cap via conditioned covariance + scalar Bernstein + union bound (failure <= 2^-46).
    let l_inf = 47.0 * std::f64::consts::LN_2 + md.ln();
    let m_1 = (CHALLENGE_L1_MAX as f64) * b_f;
    let v_1_inf = (128.0 / CERTIFIED_P_ACC_LOWER_BOUND) * b_f * b_f;
    let a_inf = m_1 * l_inf / 3.0;
    let t_inf = (a_inf + (a_inf * a_inf + 2.0 * r_f * v_1_inf * l_inf).sqrt()).ceil() as i64;
    let linf_cap = t_inf.min(wc_linf);

    (beta_sq, linf_cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{public_ring_elt, splitmix64};

    /// Independent f64 evaluation of `max_{k in 0..64} |c(exp(i * pi * (2k+1) / 64))|`.
    fn op_norm_f64(c: &Challenge) -> f64 {
        let mut max_norm = 0.0f64;
        for k in 0..D {
            let theta_step = std::f64::consts::PI * ((2 * k + 1) as f64) / (D as f64);
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (j, &cj) in c.0.iter().enumerate() {
                if cj != 0 {
                    let angle = theta_step * (j as f64);
                    let cv = cj as f64;
                    re += cv * angle.cos();
                    im += cv * angle.sin();
                }
            }
            let norm = (re * re + im * im).sqrt();
            if norm > max_norm {
                max_norm = norm;
            }
        }
        max_norm
    }

    #[test]
    fn test_lane_challenge_galois_invariance_and_bounds() {
        // 1. Exact Q48 Galois invariance across all 64 odd u in (Z/128Z)^*.
        let mut xof = Shake256::new();
        xof.absorb(b"galois-invariance-test");
        let mut saw_accepted = false;
        let mut saw_rejected = false;
        for _ in 0..64 {
            let c = Challenge::sample_candidate(&mut xof);
            let base_ok = c.is_valid_certified();
            saw_accepted |= base_ok;
            saw_rejected |= !base_ok;

            let mut base_mags = c.op_norm_sq_q48_table();
            base_mags.sort_unstable();

            let mut base_lanes = [0i64; 4];
            let mut base_l1 = 0i64;
            for (j, &v) in c.0.iter().enumerate() {
                let vi = v as i64;
                base_l1 += vi.abs();
                base_lanes[j & 3] += vi * vi;
            }
            base_lanes.sort_unstable();

            for u in (1..2 * D).step_by(2) {
                let cu = c.galois_aut(u);
                assert_eq!(cu.is_valid_certified(), base_ok, "decision changed at u={u}");
                let mut mags = cu.op_norm_sq_q48_table();
                mags.sort_unstable();
                assert_eq!(mags, base_mags, "Q48 magnitudes changed at u={u}");

                let mut lanes = [0i64; 4];
                let mut l1 = 0i64;
                for (j, &v) in cu.0.iter().enumerate() {
                    let vi = v as i64;
                    l1 += vi.abs();
                    lanes[j & 3] += vi * vi;
                }
                lanes.sort_unstable();
                assert_eq!(l1, base_l1, "l1 changed at u={u}");
                assert_eq!(lanes, base_lanes, "lane norms changed at u={u}");
            }
        }
        assert!(saw_accepted && saw_rejected, "expected both accepted and rejected candidates");

        // 2. Exact certified honest bounds across canonical image and remainder geometries.
        assert_eq!(
            lane_honest_bounds(8192, 172, 128),
            (185_280_141u128 * 185_280_141u128, 524_297)
        );
        assert_eq!(
            lane_honest_bounds(16384, 203, 1),
            (2_193_692u128 * 2_193_692u128, 4_305)
        );
        assert_eq!(
            lane_honest_bounds(32768, 172, 1),
            (2_895_003u128 * 2_895_003u128, 4_193)
        );
        assert_eq!(
            lane_honest_bounds(16384, 126, 1),
            (1_803_391u128 * 1_803_391u128, 3_888)
        );

        // 3. Arithmetic consistency: mac_rq_into vs to_rq().mac_into, and mac_signed_i16_into
        //    vs mac_signed_centered_u8_into.
        let mut st = 0x1234_5678_9abc_def0u64;
        for case in 0..32 {
            let ch = Challenge::sample_lane_from_xof(&mut xof);
            let x = public_ring_elt(0x9999, case, 0);
            let mut a1 = [F::ZERO; D];
            let mut a2 = [F::ZERO; D];
            ch.mac_rq_into(&x, &mut a1);
            ch.to_rq().mac_into(&x, &mut a2);
            assert_eq!(a1, a2);

            // Dispatching and reference forms agree on a non-zero accumulator, on extreme
            // operands, and on challenges with every coefficient non-zero (+-2 included).
            let dense = Challenge(std::array::from_fn(|k| [1i8, -2, 2, -1][(k + case) % 4]));
            let extreme = Rq(std::array::from_fn(|k| match (k + case) % 4 {
                0 => F(P - 1),
                1 => F(0),
                2 => F(1),
                _ => x.0[k],
            }));
            for (c, y) in [(&ch, &x), (&ch, &extreme), (&dense, &x), (&dense, &extreme)] {
                let mut b1 = a1;
                let mut b2 = a1;
                c.mac_rq_into(y, &mut b1);
                c.mac_rq_into_scalar(y, &mut b2);
                assert_eq!(b1, b2);
                assert!(b1.iter().all(|f| f.0 < P));
            }

            let mut px = [0u8; D];
            let mut centered = [0i16; D];
            for k in 0..D {
                px[k] = (splitmix64(&mut st) >> 56) as u8;
                centered[k] = (px[k] as i16) - 128;
            }
            let mut z1 = [0i64; D];
            let mut z2 = [0i64; D];
            ch.mac_signed_centered_u8_into(&px, &mut z1);
            ch.mac_signed_i16_into(&centered, &mut z2);
            assert_eq!(z1, z2);
        }
    }

    #[test]
    fn challenge_determinism_predicates_and_unit_differences() {
        let mut xof1 = Shake256::new();
        xof1.absorb(b"unified-challenge-determinism");
        let mut xof2 = Shake256::new();
        xof2.absorb(b"unified-challenge-determinism");

        let mut samples = Vec::with_capacity(64);
        for idx in 0..64 {
            let c1 = Challenge::sample_lane_from_xof(&mut xof1);
            let c2 = Challenge::sample_lane_from_xof(&mut xof2);
            assert_eq!(c1, c2, "non-deterministic challenge at idx={idx}");
            assert!(c1.is_valid_certified());

            let mut l1 = 0i64;
            let mut lane_sq = [0i64; 4];
            for (j, &v) in c1.0.iter().enumerate() {
                assert!((-2..=2).contains(&v), "out-of-range coeff {v}");
                let vi = v as i64;
                l1 += vi.abs();
                lane_sq[j & 3] += vi * vi;
            }
            assert!(l1 <= CHALLENGE_L1_MAX);
            assert!(lane_sq.iter().all(|&s| s <= CHALLENGE_LANE_L2_SQ_MAX));
            samples.push(c1);
        }

        // Verify pairwise differences satisfy the stride-4 unit bound <= 252 <= 255 < P^(1/8).
        assert!((255u128).pow(8) < (P as u128));
        assert!((256u128).pow(8) > (P as u128));
        for i in 0..samples.len() {
            for j in (i + 1)..samples.len() {
                assert_ne!(samples[i], samples[j]);
                let mut diff_lane_sq = [0i64; 4];
                for k in 0..D {
                    let d = (samples[i].0[k] as i64) - (samples[j].0[k] as i64);
                    diff_lane_sq[k & 3] += d * d;
                }
                assert!(diff_lane_sq.iter().all(|&s| s <= 252));
            }
        }

        // Explicit boundary rejections:
        // (a) lane l2^2 == 64 (all 16 entries of lane 0 equal to 2; l1 = 32 <= 96, op norm <= 32)
        let mut bad_lane = [0i8; D];
        for b in 0..16 {
            bad_lane[4 * b] = if b % 2 == 0 { 2 } else { -2 };
        }
        assert!(!Challenge(bad_lane).is_valid_certified());

        // (b) l1 == 97 (48 entries of +-2 plus one entry of 1 -> l1 = 97, lane_sq <= 48)
        let mut bad_l1 = [0i8; D];
        for j in 0..48 {
            bad_l1[j] = if (j & 1) == 0 { 2 } else { -2 };
        }
        bad_l1[48] = 1;
        assert!(!Challenge(bad_l1).is_valid_certified());
    }

    #[test]
    fn is_valid_certified_rejects_out_of_alphabet_coefficients() {
        // Constant-3 polynomial `3` in Z[X]/(X^64 + 1) satisfies all norm bounds
        // (l1 = 3 <= 96, lane_sq = 9 <= 63, op_norm = 3 < 27) yet lies outside {-2..=2}.
        let mut const3 = [0i8; D];
        const3[0] = 3;
        let c3 = Challenge(const3);
        assert!(c3.passes_lane_and_op_bound(
            CHALLENGE_LANE_L2_SQ_MAX,
            CHALLENGE_L1_MAX,
            CHALLENGE_OP_NORM_MAX,
        ));
        assert!(!c3.is_valid_certified(), "constant-3 polynomial must fail is_valid_certified");

        // Constant -3, all-3s, and out-of-alphabet entries at any coefficient position must fail.
        let mut const_neg3 = [0i8; D];
        const_neg3[0] = -3;
        assert!(!Challenge(const_neg3).is_valid_certified());
        assert!(!Challenge([3i8; D]).is_valid_certified());

        for pos in [1usize, 17, 63] {
            for bad_val in [3i8, -3, 4, -4, i8::MAX, i8::MIN] {
                let mut coeffs = [0i8; D];
                coeffs[pos] = bad_val;
                assert!(
                    !Challenge(coeffs).is_valid_certified(),
                    "coeff {bad_val} at pos {pos} must fail is_valid_certified"
                );
            }
        }

        // Valid constant polynomials in {-2, -1, 0, 1, 2} still pass.
        for ok_val in -2i8..=2 {
            let mut coeffs = [0i8; D];
            coeffs[0] = ok_val;
            assert!(Challenge(coeffs).is_valid_certified());
        }
    }

    #[test]
    fn challenge_op_norm_matches_f64_with_margin() {
        let mut xof = Shake256::new();
        xof.absorb(b"unified-op-norm-f64-crosscheck");
        let tol = 1e-11f64;
        let mut total = 0usize;
        let mut accepted = 0usize;
        let mut op_rejected = 0usize;

        for idx in 0..2000 {
            let cand = Challenge::sample_candidate(&mut xof);
            total += 1;
            let ok = cand.is_valid_certified();
            if ok {
                accepted += 1;
            }

            // Cross-check the Q48 evaluation against independent f64 evaluation on the first 400.
            if idx < 400 {
                let mut l1 = 0i64;
                let mut lane_sq = [0i64; 4];
                for (j, &v) in cand.0.iter().enumerate() {
                    let vi = v as i64;
                    l1 += vi.abs();
                    lane_sq[j & 3] += vi * vi;
                }
                let norm_f64 = op_norm_f64(&cand);
                let max_q48_sq = cand.op_norm_sq_q48_table().into_iter().max().unwrap();
                let norm_q48 = (max_q48_sq as f64).sqrt() / (COS_Q48_SCALE as f64);
                assert!(
                    (norm_q48 - norm_f64).abs() < tol,
                    "idx={idx}: Q48={norm_q48} vs f64={norm_f64}"
                );
                if l1 <= CHALLENGE_L1_MAX && lane_sq.iter().all(|&s| s <= CHALLENGE_LANE_L2_SQ_MAX) {
                    if ok {
                        assert!(
                            norm_f64 <= (CHALLENGE_OP_NORM_MAX as f64) + tol,
                            "idx={idx}: accepted norm {norm_f64} > 27"
                        );
                    } else {
                        op_rejected += 1;
                        assert!(
                            norm_f64 >= (CHALLENGE_OP_NORM_MAX as f64) - tol,
                            "idx={idx}: rejected norm {norm_f64} < 27"
                        );
                    }
                }
            }
        }
        assert!(op_rejected > 0, "expected some operator-norm rejections among 400 samples");
        let rate = (accepted as f64) / (total as f64);
        assert!(
            rate > CERTIFIED_P_ACC_LOWER_BOUND && rate < 1.0,
            "empirical acceptance rate {rate:.4} ({accepted}/{total}) out of expected range"
        );
    }

    /// Minimal exact unsigned 192-bit integer for DP certification over `5^64 < 2^149`.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    struct U192([u64; 3]);

    impl U192 {
        const ZERO: Self = Self([0, 0, 0]);
        const ONE: Self = Self([1, 0, 0]);

        fn add(self, o: Self) -> Self {
            let (s0, c0) = self.0[0].overflowing_add(o.0[0]);
            let (t1, c1a) = self.0[1].overflowing_add(o.0[1]);
            let (s1, c1b) = t1.overflowing_add(c0 as u64);
            let (t2, c2a) = self.0[2].overflowing_add(o.0[2]);
            let (s2, c2b) = t2.overflowing_add((c1a || c1b) as u64);
            assert!(!c2a && !c2b, "U192 addition overflow");
            Self([s0, s1, s2])
        }

        fn mul_u64(self, k: u64) -> Self {
            let k = k as u128;
            let p0 = (self.0[0] as u128) * k;
            let p1 = (self.0[1] as u128) * k + (p0 >> 64);
            let p2 = (self.0[2] as u128) * k + (p1 >> 64);
            assert!((p2 >> 64) == 0, "U192 multiply overflow");
            Self([p0 as u64, p1 as u64, p2 as u64])
        }

        fn to_f64(self) -> f64 {
            (self.0[0] as f64)
                + (self.0[1] as f64) * 18446744073709551616.0
                + (self.0[2] as f64) * 340282366920938463463374607431768211456.0
        }
    }

    /// Minimal exact signed rational `num / den` for verifying the 10th-moment certificate.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Rat(i128, i128);

    fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    impl Rat {
        fn new(n: i128, d: i128) -> Self {
            assert!(d > 0);
            if n == 0 {
                return Self(0, 1);
            }
            let g = gcd_i128(n, d);
            Self(n / g, d / g)
        }
        fn add(self, o: Self) -> Self {
            Self::new(self.0 * o.1 + o.0 * self.1, self.1 * o.1)
        }
        fn sub(self, o: Self) -> Self {
            Self::new(self.0 * o.1 - o.0 * self.1, self.1 * o.1)
        }
        fn mul(self, o: Self) -> Self {
            Self::new(self.0 * o.0, self.1 * o.1)
        }
        fn div_i128(self, k: i128) -> Self {
            Self::new(self.0, self.1 * k)
        }
    }

    #[test]
    fn verify_cardinality_and_moment_certificates() {
        // 1. Verify COS_Q48_QUARTER exact symmetries and < 0.5 LSB accuracy.
        //    Evaluate cos(m*pi/64) via cos for m <= 16 and sin((32-m)*pi/64) for m > 16 so
        //    the f64 argument stays in [0, pi/4] (argument-reduction error < 0.03 LSB).
        for m in 0..=32 {
            let exact = if m <= 16 {
                (std::f64::consts::PI * (m as f64) / (D as f64)).cos()
            } else {
                (std::f64::consts::PI * ((32 - m) as f64) / (D as f64)).sin()
            } * (COS_Q48_SCALE as f64);
            let err = ((COS_Q48_QUARTER[m] as f64) - exact).abs();
            assert!(err < 0.505, "COS_Q48_QUARTER[{m}] rounding error {err} >= 0.5 LSB");
        }
        for m in 0..(2 * D) {
            assert_eq!(COS_Q48[m], -COS_Q48[(m + D) & 127]);
            assert_eq!(COS_Q48[m], COS_Q48[(2 * D - m) & 127]);
        }
        assert_eq!(q48_modulus_error_margin(CHALLENGE_L1_MAX as u128), 68);

        // 2. Exact integer DP for Pr[||c||_1 >= 97] on (1 + 2x + 2x^2)^64.
        let mut dp = [U192::ZERO; 129];
        dp[0] = U192::ONE;
        for _ in 0..D {
            let mut next = [U192::ZERO; 129];
            for s in 0..=128 {
                if dp[s] != U192::ZERO {
                    next[s] = next[s].add(dp[s]);
                    if s < 128 {
                        next[s + 1] = next[s + 1].add(dp[s].mul_u64(2));
                    }
                    if s + 2 <= 128 {
                        next[s + 2] = next[s + 2].add(dp[s].mul_u64(2));
                    }
                }
            }
            dp = next;
        }
        let mut pow5_64 = U192::ONE;
        for _ in 0..D {
            pow5_64 = pow5_64.mul_u64(5);
        }
        let mut total = U192::ZERO;
        let mut tail_l1 = U192::ZERO;
        for (s, &cnt) in dp.iter().enumerate() {
            total = total.add(cnt);
            if s > CHALLENGE_L1_MAX as usize {
                tail_l1 = tail_l1.add(cnt);
            }
        }
        assert_eq!(total, pow5_64);
        let p_l1_tail = tail_l1.to_f64() / pow5_64.to_f64();
        assert!((p_l1_tail - 0.000341601040953).abs() < 1e-14);

        // 3. Exact 64-bit integer DP for single stride-4 lane tail Pr[||A_a(c)||_2^2 > 63] == (2/5)^16.
        let mut lane_dp = [0u64; 65];
        lane_dp[0] = 1;
        for _ in 0..16 {
            let mut next = [0u64; 65];
            for s in 0..=64 {
                if lane_dp[s] != 0 {
                    next[s] += lane_dp[s];
                    if s < 64 {
                        next[s + 1] += 2 * lane_dp[s];
                    }
                    if s + 4 <= 64 {
                        next[s + 4] += 2 * lane_dp[s];
                    }
                }
            }
            lane_dp = next;
        }
        assert_eq!(lane_dp.iter().sum::<u64>(), 5u64.pow(16));
        assert_eq!(lane_dp[64], 2u64.pow(16));
        let p_lane_tail = 4.0 * (lane_dp[64] as f64) / (5u64.pow(16) as f64);

        // 4. Exact rational verification of E[|S|^10] = 3_723_330_518_912 from
        //    M(t) = (1 + 2 cosh(t) + 2 cosh(2t)) / 5 = 1 + sum_{h=1}^5 m_{2h} t^{2h}.
        let mut fact = [1i128; 11];
        for i in 1..=10 {
            fact[i] = fact[i - 1] * (i as i128);
        }
        // Even Taylor coefficients of M(t) at t^{2h} for h = 1..=5:
        // m_{2h} = (2 + 2 * 2^{2h}) / (5 * (2h)!)
        let mut m = [Rat::new(0, 1); 6];
        m[0] = Rat::new(1, 1);
        for h in 1..=5 {
            m[h] = Rat::new(2 + 2 * (1i128 << (2 * h)), 5 * fact[2 * h]);
        }
        // Cumulant power series K(t) = log(M(t)) = sum_{h=1}^5 k_h t^{2h}:
        // M'(t) = M(t) * K'(t) => h * m_h = sum_{j=1}^h j * k_j * m_{h - j}.
        let mut k_ser = [Rat::new(0, 1); 6];
        for h in 1..=5 {
            let mut rhs = m[h].mul(Rat::new(h as i128, 1));
            for j in 1..h {
                rhs = rhs.sub(k_ser[j].mul(Rat::new(j as i128, 1)).mul(m[h - j]));
            }
            k_ser[h] = rhs.div_i128(h as i128);
        }
        assert_eq!(k_ser[1], Rat::new(1, 1));
        assert_eq!(k_ser[2], Rat::new(-13, 60));
        assert_eq!(k_ser[3], Rat::new(31, 360));
        assert_eq!(k_ser[4], Rat::new(-4069, 100800));
        assert_eq!(k_ser[5], Rat::new(36991, 1814400));

        // Angular orthogonality: sum_{j=0}^{63} cos^{2h}(j*pi/64 - theta) = 64 * C(2h, h) / 4^h.
        let mut kx = [Rat::new(0, 1); 6];
        for h in 1..=5 {
            let binom_2h_h = fact[2 * h] / (fact[h] * fact[h]);
            let factor = Rat::new(64 * binom_2h_h, 1i128 << (2 * h));
            kx[h] = k_ser[h].mul(factor);
        }
        // Exponentiate E[exp(t X_theta)] = exp(sum_{h=1}^5 kx[h] t^{2h}) up to t^{10}:
        // h * e_h = sum_{j=1}^h j * kx[j] * e_{h - j}.
        let mut e_ser = [Rat::new(0, 1); 6];
        e_ser[0] = Rat::new(1, 1);
        for h in 1..=5 {
            let mut sum = Rat::new(0, 1);
            for j in 1..=h {
                sum = sum.add(kx[j].mul(Rat::new(j as i128, 1)).mul(e_ser[h - j]));
            }
            e_ser[h] = sum.div_i128(h as i128);
        }
        // E[|S|^10] = (4^5 / C(10, 5)) * 10! * e_ser[5].
        let binom_10_5 = fact[10] / (fact[5] * fact[5]);
        let e_s10 = e_ser[5].mul(Rat::new((1i128 << 10) * fact[10], binom_10_5));
        assert_eq!(e_s10, Rat::new(3_723_330_518_912, 1));

        // 5. Combined Markov + union bound certifies P_acc > 0.4209694136 and |C_acc| > 2^147.35518.
        let r_margin = (CHALLENGE_OP_NORM_MAX as f64) - 1e-11;
        let p_op_tail = 32.0 * (e_s10.0 as f64) / r_margin.powi(10);
        let p_acc_lb = 1.0 - p_op_tail - p_l1_tail - p_lane_tail;
        assert!(p_acc_lb > CERTIFIED_P_ACC_LOWER_BOUND);
        let log2_card = 64.0 * 5.0f64.log2() + p_acc_lb.log2();
        assert!(log2_card > 147.35518, "certified log2|C_acc| = {log2_card}");
    }
}
