//! Negacyclic ring R_q = Z_q[X]/(X^D + 1) over Goldilocks, D = 64.
//!
//! The signer multiplies a public ring element by a *small-coefficient* pixel block and
//! accumulates; we implement this as a schoolbook negacyclic multiply-accumulate. This is the
//! FFT-free path on purpose: the whole point of the streaming signer is to avoid an NTT. The
//! SIMD "pay-per-bit" variant (accumulating rotations selected by the small coefficients) has
//! the same arithmetic and is noted where relevant.

use crate::field::F;

pub const D: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rq(pub [F; D]);

// Each 32-by-8-bit product and each sum of 64 such products fits in a u64 lane.
// IFMA's low 52-bit result contains the complete product, so its high half is zero.
#[cfg(target_arch = "x86_64")]
macro_rules! mac_small_512 {
    ($this:ident, $b:ident, $acc:ident, $ifma:expr) => {{
        use core::arch::x86_64::*;
        let mut a = [0u64; 2 * D];
        for i in 0..D {
            a[i] = $this.0[i].0;
            a[i + D] = a[i];
        }
        for k in (0..D).step_by(8) {
            let mut pl = _mm512_setzero_si512();
            let mut ph = _mm512_setzero_si512();
            let mut nl = _mm512_setzero_si512();
            let mut nh = _mm512_setzero_si512();
            let indices = _mm512_set_epi64((k + 7) as i64, (k + 6) as i64,
                (k + 5) as i64, (k + 4) as i64, (k + 3) as i64,
                (k + 2) as i64, (k + 1) as i64, k as i64);
            for j in 0..D {
                let av = _mm512_loadu_si512(a.as_ptr().add(D + k - j) as *const __m512i);
                let bv = _mm512_set1_epi64($b[j] as i64);
                let hi = _mm512_srli_epi64(av, 32);
                let mask = if j <= k { 0 } else if j >= k + 8 { 0xff } else {
                    _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(j as i64), indices)
                };
                if $ifma {
                    let lo = _mm512_and_si512(av, _mm512_set1_epi64(0xffff_ffff));
                    pl = _mm512_mask_madd52lo_epu64(pl, !mask, lo, bv);
                    ph = _mm512_mask_madd52lo_epu64(ph, !mask, hi, bv);
                    nl = _mm512_mask_madd52lo_epu64(nl, mask, lo, bv);
                    nh = _mm512_mask_madd52lo_epu64(nh, mask, hi, bv);
                } else {
                    let lo = _mm512_mul_epu32(av, bv);
                    let hi = _mm512_mul_epu32(hi, bv);
                    pl = _mm512_mask_add_epi64(pl, !mask, pl, lo);
                    ph = _mm512_mask_add_epi64(ph, !mask, ph, hi);
                    nl = _mm512_mask_add_epi64(nl, mask, nl, lo);
                    nh = _mm512_mask_add_epi64(nh, mask, nh, hi);
                }
            }
            let mut sums = [[0u64; 8]; 4];
            _mm512_storeu_si512(sums[0].as_mut_ptr() as *mut __m512i, pl);
            _mm512_storeu_si512(sums[1].as_mut_ptr() as *mut __m512i, ph);
            _mm512_storeu_si512(sums[2].as_mut_ptr() as *mut __m512i, nl);
            _mm512_storeu_si512(sums[3].as_mut_ptr() as *mut __m512i, nh);
            for lane in 0..8 {
                let p = reduce_u128(sums[0][lane] as u128 + ((sums[1][lane] as u128) << 32));
                let n = reduce_u128(sums[2][lane] as u128 + ((sums[3][lane] as u128) << 32));
                $acc[k + lane] = $acc[k + lane].add(p).sub(n);
            }
        }
    }};
}

impl Rq {
    #[inline]
    pub fn zero() -> Rq {
        Rq([F::ZERO; D])
    }

    #[inline]
    pub fn add(&self, o: &Rq) -> Rq {
        let mut r = [F::ZERO; D];
        for k in 0..D {
            r[k] = self.0[k].add(o.0[k]);
        }
        Rq(r)
    }

    #[inline]
    pub fn sub(&self, o: &Rq) -> Rq {
        let mut r = [F::ZERO; D];
        for k in 0..D {
            r[k] = self.0[k].sub(o.0[k]);
        }
        Rq(r)
    }

    /// Full negacyclic product, returning a new ring element.
    #[inline]
    pub fn mul(&self, o: &Rq) -> Rq {
        let mut acc = [F::ZERO; D];
        self.mac_into(o, &mut acc);
        Rq(acc)
    }

    /// acc += self * b  in R_q = Z_q[X]/(X^D + 1).  (negacyclic)
    #[inline]
    pub fn mac_into(&self, b: &Rq, acc: &mut [F; D]) {
        let a = &self.0;
        let b = &b.0;
        for i in 0..D {
            let ai = a[i];
            if ai.0 == 0 {
                continue;
            }
            for j in 0..D {
                let prod = ai.mul(b[j]);
                let k = i + j;
                if k < D {
                    acc[k] = acc[k].add(prod);
                } else {
                    acc[k - D] = acc[k - D].sub(prod); // wrap with sign flip
                }
            }
        }
    }

    /// acc += self * b where b has small (e.g. 8-bit) coefficients.
    /// Same result as `mac_into`; executes unconditionally without zero-coefficient skips.
    #[inline]
    pub fn mac_small_into(&self, b_small: &[u64; D], acc: &mut [F; D]) {
        let a = &self.0;
        for i in 0..D {
            let ai = a[i];
            let split = D - i;
            for j in 0..split {
                acc[i + j] = acc[i + j].add(ai.mul_small(b_small[j]));
            }
            for j in split..D {
                acc[i + j - D] = acc[i + j - D].sub(ai.mul_small(b_small[j]));
            }
        }
    }

    /// Lazy-reduction small-coefficient MAC: accumulate the D^2 narrow products in 128-bit lanes
    /// (positive and negative parts for the negacyclic wrap), then reduce only 2D times per call
    /// instead of D^2. Each product a_i * b_j < 2^64 * 2^8 and at most D of them land in one lane,
    /// so a lane stays below 2^(72+6) = 2^78 < 2^128. Executes unconditionally without
    /// coefficient-dependent branches. Result is identical to `mac_small_into`.
    #[inline]
    pub fn mac_small_lazy(&self, b_small: &[u64; D], acc: &mut [F; D]) {
        let a = &self.0;
        let mut pos = [0u128; D];
        let mut neg = [0u128; D];
        for i in 0..D {
            let ai = a[i].0 as u128;
            let split = D - i;
            for j in 0..split {
                pos[i + j] += ai * (b_small[j] as u128);
            }
            for j in split..D {
                neg[i + j - D] += ai * (b_small[j] as u128);
            }
        }
        for k in 0..D {
            let p = reduce_u128(pos[k]);
            let n = reduce_u128(neg[k]);
            acc[k] = acc[k].add(p).sub(n);
        }
    }

    /// Multiply-accumulate with coefficients of `b_small` in 0..256.
    /// Uses AVX2 when available and the scalar implementation otherwise.
    pub fn mac_small_avx2(&self, b_small: &[u64; D], acc: &mut [F; D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 support was detected above.
            unsafe { self.mac_small_avx2_inner(b_small, acc) };
            return;
        }
        self.mac_small_lazy(b_small, acc);
    }

    /// Use NEON for 8-bit coefficients on aarch64, falling back to scalar elsewhere.
    pub fn mac_small_neon(&self, b: &[u64; D], acc: &mut [F; D]) {
        #[cfg(target_arch = "aarch64")]
        unsafe { self.mac_small_neon_inner(b, acc) };
        #[cfg(not(target_arch = "aarch64"))]
        self.mac_small_lazy(b, acc);
    }

    /// Select the fastest available implementation for 8-bit coefficients.
    pub fn mac_small(&self, b: &[u64; D], acc: &mut [F; D]) {
        #[cfg(target_arch = "aarch64")]
        self.mac_small_neon(b, acc);
        #[cfg(not(target_arch = "aarch64"))]
        self.mac_small_ifma(b, acc);
    }

    /// Constant-trace multiply-accumulate with small (e.g. 8-bit) coefficients in `b`.
    ///
    /// Executes without operand-value branches on both SIMD backends (NEON, AVX2, AVX-512, IFMA)
    /// and the portable scalar fallback.
    #[inline]
    pub fn mac_small_ct(&self, b: &[u64; D], acc: &mut [F; D]) {
        self.mac_small(b, acc);
    }

    /// Use AVX-512 IFMA when available and allowed, falling back to AVX-512, AVX2, then scalar.
    pub fn mac_small_ifma(&self, b: &[u64; D], acc: &mut [F; D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::ifma_allowed() {
            // SAFETY: AVX-512F and AVX-512IFMA support were verified above.
            unsafe { self.mac_small_ifma_inner(b, acc) };
            return;
        }
        self.mac_small_avx512(b, acc);
    }

    /// Use AVX-512 when available and allowed, falling back to AVX2, then scalar.
    pub fn mac_small_avx512(&self, b: &[u64; D], acc: &mut [F; D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F support was verified above.
            unsafe { self.mac_small_avx512_inner(b, acc) };
            return;
        }
        self.mac_small_avx2(b, acc);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn mac_small_avx512_inner(&self, b: &[u64; D], acc: &mut [F; D]) {
        mac_small_512!(self, b, acc, false);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn mac_small_ifma_inner(&self, b: &[u64; D], acc: &mut [F; D]) {
        mac_small_512!(self, b, acc, true);
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn mac_small_neon_inner(&self, b: &[u64; D], acc: &mut [F; D]) {
        use core::arch::aarch64::*;

        let mut a = [0u64; 2 * D];
        for i in 0..D {
            a[i] = self.0[i].0;
            a[i + D] = a[i];
        }
        for k in (0..D).step_by(2) {
            let mut pos_lo = vdupq_n_u64(0);
            let mut pos_hi = vdupq_n_u64(0);
            let mut neg_lo = vdupq_n_u64(0);
            let mut neg_hi = vdupq_n_u64(0);
            for j in 0..D {
                if j == k + 1 {
                    continue;
                }
                let av = vld1q_u64(a.as_ptr().add(D + k - j));
                let alo = vmovn_u64(av);
                let ahi = vshrn_n_u64::<32>(av);
                let bv = vdup_n_u32(b[j] as u32);
                if j <= k {
                    pos_lo = vmlal_u32(pos_lo, alo, bv);
                    pos_hi = vmlal_u32(pos_hi, ahi, bv);
                } else {
                    neg_lo = vmlal_u32(neg_lo, alo, bv);
                    neg_hi = vmlal_u32(neg_hi, ahi, bv);
                }
            }
            // The straddling term is negative in lane 0 and positive in lane 1.
            let bv = b[k + 1] as u128;
            let mid_neg = (a[D - 1] as u32 as u128 * bv)
                + (((a[D - 1] >> 32) as u128 * bv) << 32);
            let mid_pos = (a[D] as u32 as u128 * bv)
                + (((a[D] >> 32) as u128 * bv) << 32);
            // Each half-sum is below 64 * 255 * 2^32 and fits in a u64 lane.
            let p0 = reduce_u128(vgetq_lane_u64::<0>(pos_lo) as u128
                + ((vgetq_lane_u64::<0>(pos_hi) as u128) << 32));
            let n0 = reduce_u128(vgetq_lane_u64::<0>(neg_lo) as u128
                + ((vgetq_lane_u64::<0>(neg_hi) as u128) << 32) + mid_neg);
            let p1 = reduce_u128(vgetq_lane_u64::<1>(pos_lo) as u128
                + ((vgetq_lane_u64::<1>(pos_hi) as u128) << 32) + mid_pos);
            let n1 = reduce_u128(vgetq_lane_u64::<1>(neg_lo) as u128
                + ((vgetq_lane_u64::<1>(neg_hi) as u128) << 32));
            acc[k] = acc[k].add(p0).sub(n0);
            acc[k + 1] = acc[k + 1].add(p1).sub(n1);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn mac_small_avx2_inner(&self, b: &[u64; D], acc: &mut [F; D]) {
        use core::arch::x86_64::*;

        // Repeating a permits four consecutive cyclic indices to be loaded at once.
        let mut a = [0u64; 2 * D];
        for i in 0..D {
            a[i] = self.0[i].0;
            a[i + D] = a[i];
        }
        for k in (0..D).step_by(4) {
            let mut pos_lo = _mm256_setzero_si256();
            let mut pos_hi = _mm256_setzero_si256();
            let mut neg_lo = _mm256_setzero_si256();
            let mut neg_hi = _mm256_setzero_si256();
            let indices = _mm256_set_epi64x((k + 3) as i64, (k + 2) as i64, (k + 1) as i64, k as i64);
            for j in 0..D {
                let av = _mm256_loadu_si256(a.as_ptr().add(D + k - j) as *const __m256i);
                let bv = _mm256_set1_epi64x(b[j] as i64);
                let lo = _mm256_mul_epu32(av, bv);
                let hi = _mm256_mul_epu32(_mm256_srli_epi64(av, 32), bv);
                if j <= k {
                    pos_lo = _mm256_add_epi64(pos_lo, lo);
                    pos_hi = _mm256_add_epi64(pos_hi, hi);
                } else if j >= k + 4 {
                    neg_lo = _mm256_add_epi64(neg_lo, lo);
                    neg_hi = _mm256_add_epi64(neg_hi, hi);
                } else {
                    let negative = _mm256_cmpgt_epi64(_mm256_set1_epi64x(j as i64), indices);
                    pos_lo = _mm256_add_epi64(pos_lo, _mm256_andnot_si256(negative, lo));
                    pos_hi = _mm256_add_epi64(pos_hi, _mm256_andnot_si256(negative, hi));
                    neg_lo = _mm256_add_epi64(neg_lo, _mm256_and_si256(negative, lo));
                    neg_hi = _mm256_add_epi64(neg_hi, _mm256_and_si256(negative, hi));
                }
            }
            let mut pl = [0u64; 4];
            let mut ph = [0u64; 4];
            let mut nl = [0u64; 4];
            let mut nh = [0u64; 4];
            _mm256_storeu_si256(pl.as_mut_ptr() as *mut __m256i, pos_lo);
            _mm256_storeu_si256(ph.as_mut_ptr() as *mut __m256i, pos_hi);
            _mm256_storeu_si256(nl.as_mut_ptr() as *mut __m256i, neg_lo);
            _mm256_storeu_si256(nh.as_mut_ptr() as *mut __m256i, neg_hi);
            // Each half-sum is below 64 * 255 * 2^32, so no u64 lane overflows.
            for lane in 0..4 {
                let p = reduce_u128(pl[lane] as u128 + ((ph[lane] as u128) << 32));
                let n = reduce_u128(nl[lane] as u128 + ((nh[lane] as u128) << 32));
                acc[k + lane] = acc[k + lane].add(p).sub(n);
            }
        }
    }
}

/// Reduce an arbitrary u128 modulo P (exposed for the lazy MAC).
#[inline(always)]
pub fn reduce_u128(x: u128) -> F {
    F(crate::field::reduce128_pub(x))
}

/// Deterministic counter-mode PRG (SplitMix64) to regenerate public matrix columns on the fly,
/// so the signer never stores the full matrix.
#[inline(always)]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generate one public ring element deterministically from (seed, row, col).
#[inline]
pub fn public_ring_elt(seed: u64, row: usize, col: usize) -> Rq {
    crate::prg::public_ring_elt(seed, row, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_matches_lazy(mac: fn(&Rq, &[u64; D], &mut [F; D])) {
        fn check(a: &Rq, b: &[u64; D], initial: [F; D], mac: fn(&Rq, &[u64; D], &mut [F; D])) {
            let mut scalar = initial;
            let mut vector = initial;
            a.mac_small_lazy(b, &mut scalar);
            mac(a, b, &mut vector);
            assert_eq!(scalar, vector);
        }

        let mut state = 0x1234_5678_9abc_def0;
        for seed in [0, 1, 99, u64::MAX] {
            let a = public_ring_elt(seed, 1, 2);
            let initial = public_ring_elt(seed, 3, 4).0;
            check(&a, &[0; D], initial, mac);
            check(&a, &[255; D], initial, mac);
            for j in 0..D {
                let mut b = [0; D];
                b[j] = 255;
                check(&a, &b, initial, mac);
            }
        }
        for value in [0, 1, crate::field::P - 1] {
            check(&Rq([F(value); D]), &[255; D], [F(crate::field::P - 1); D], mac);
        }
        for case in 0..256 {
            let a = public_ring_elt(splitmix64(&mut state), case, case / 7);
            let mut b = [0u64; D];
            let mut initial = [F::ZERO; D];
            for j in 0..D {
                b[j] = splitmix64(&mut state) & 255;
                initial[j] = F::from_u64(splitmix64(&mut state));
            }
            check(&a, &b, initial, mac);
        }
    }

    #[test]
    fn simd_mac_small_matches_lazy() {
        check_matches_lazy(Rq::mac_small_avx2);
        check_matches_lazy(Rq::mac_small_avx512);
        check_matches_lazy(Rq::mac_small_ifma);
        check_matches_lazy(Rq::mac_small_ct);
        #[cfg(target_arch = "aarch64")]
        check_matches_lazy(Rq::mac_small_neon);
    }

    #[test]
    fn ring_mul_and_mac_identities() {
        // X^(D-1) * X = X^D = -1
        let mut a = [F::ZERO; D];
        a[D - 1] = F::ONE;
        let mut b = [F::ZERO; D];
        b[1] = F::ONE;
        let mut out = [F::ZERO; D];
        Rq(a).mac_into(&Rq(b), &mut out);
        assert_eq!(out[0], F::ZERO.sub(F::ONE));
        for i in 1..D {
            assert_eq!(out[i], F::ZERO);
        }

        // mac_small_lazy == mac_small_into == mac_into
        let r = public_ring_elt(99, 1, 2);
        let mut small = [0u64; D];
        let mut b_rq = [F::ZERO; D];
        for j in 0..D {
            let v = (j as u64 * 13 + 5) % 256;
            small[j] = v;
            b_rq[j] = F::from_u64(v);
        }
        let (mut acc_full, mut acc_small, mut acc_lazy) = ([F::ZERO; D], [F::ZERO; D], [F::ZERO; D]);
        r.mac_into(&Rq(b_rq), &mut acc_full);
        r.mac_small_into(&small, &mut acc_small);
        r.mac_small_lazy(&small, &mut acc_lazy);
        assert_eq!(acc_full, acc_small);
        assert_eq!(acc_small, acc_lazy);
    }

    #[test]
    fn avx512_and_fallback_dispatch_match() {
        let has_avx512 = crate::simd::with_no_avx512_env(None, crate::simd::avx512_allowed);
        if !has_avx512 {
            return;
        }
        let mut state = 0x51D0_A512_0001u64;
        for case in 0..32 {
            let a = public_ring_elt(splitmix64(&mut state), case, case + 3);
            let mut b = [0u64; D];
            let mut init = [F::ZERO; D];
            for j in 0..D {
                b[j] = splitmix64(&mut state) & 255;
                init[j] = F::from_u64(splitmix64(&mut state));
            }
            let (acc_512, acc_ifma, acc_disp) = crate::simd::with_no_avx512_env(None, || {
                let (mut a1, mut a2, mut a3) = (init, init, init);
                a.mac_small_avx512(&b, &mut a1);
                a.mac_small_ifma(&b, &mut a2);
                a.mac_small(&b, &mut a3);
                (a1, a2, a3)
            });
            let (fb_512, fb_ifma, fb_disp) = crate::simd::with_no_avx512_env(Some("1"), || {
                let (mut a1, mut a2, mut a3) = (init, init, init);
                a.mac_small_avx512(&b, &mut a1);
                a.mac_small_ifma(&b, &mut a2);
                a.mac_small(&b, &mut a3);
                (a1, a2, a3)
            });
            let mut lazy = init;
            a.mac_small_lazy(&b, &mut lazy);
            assert_eq!(acc_512, fb_512);
            assert_eq!(acc_ifma, fb_ifma);
            assert_eq!(acc_disp, fb_disp);
            assert_eq!(acc_512, lazy);
            assert_eq!(acc_ifma, lazy);
        }
    }
}
