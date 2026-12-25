//! AVX2 + BMI2 + ADX kernels for the range sum-check `sc2` (rounds R0–R7+).
//!
//! - Rounds R0–R5: branchless 256-bit 32-bit-split `Fq4` bucket accumulation ([`YmmBucket`]).
//!   Each 64-byte aligned bucket stores `[lo0, lo1, lo2, lo3]` and `[hi0, hi1, hi2, hi3]`
//!   (low and high 32-bit halves of the four `u64` coordinates of `Fq4` in memory order). Splitting
//!   via `vmovdqu` + `vpand` + `vpsrlq` avoids port-5 shuffle bottlenecks and accumulates up to
//!   `2^32` terms without inter-lane carries before reducing once via `reduce128_pub`.
//! - Dense rounds R5, R6, and R7+: 4-wide SoA `vpmuludq` (`32x32->64`) `F_{q^4}` kernels with
//!   4-limb lazy reduction, Karatsuba-9 constant folding, and operand-shared Karatsuba-9 product
//!   accumulators (`r5_seg_avx2_soa`, `r6_seg_avx2_soa`, `r7_seg_avx2_soa`).

use crate::fext::{ExtProdAcc, Fq4};
use crate::field::{reduce128_pub, F};
use core::arch::x86_64::*;

const P: u64 = crate::field::P;
const EPSILON: u64 = (1u64 << 32) + 31;
const MASK32: u64 = 0xffff_ffff;
/// 64-byte aligned 2x4x`u64` bucket accumulator for one `F_{q^4}` element in 32-bit-split form.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct YmmBucket {
    pub(crate) lo: [u64; 4],
    pub(crate) hi: [u64; 4],
}

impl YmmBucket {
    pub(crate) const ZERO: Self = Self { lo: [0u64; 4], hi: [0u64; 4] };
}

/// Row offsets for `0 <= a <= b <= 15` (`136` total entries; `a == 0` slots are dummy sinks).
const TRI16_OFF: [usize; 16] =
    [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120];

/// Row offsets for `1 <= a <= b <= 15` (`120` total entries, matching `prod_ll`/`prod_hh`/`prod_diag`).
const NIBBLE_TRI_OFF: [usize; 16] =
    [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];

#[inline(always)]
fn tri16_idx(x: usize, y: usize) -> usize {
    let (a, b) = if x <= y { (x, y) } else { (y, x) };
    TRI16_OFF[b] + a
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_from_fq4(p: *const Fq4, mask32: __m256i) -> (__m256i, __m256i) {
    let v = _mm256_loadu_si256(p as *const __m256i);
    (_mm256_and_si256(v, mask32), _mm256_srli_epi64::<32>(v))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_add_bucket(dst: *mut YmmBucket, v_lo: __m256i, v_hi: __m256i) {
    let p = dst as *mut __m256i;
    let cur_lo = _mm256_load_si256(p);
    let cur_hi = _mm256_load_si256(p.add(1));
    _mm256_store_si256(p, _mm256_add_epi64(cur_lo, v_lo));
    _mm256_store_si256(p.add(1), _mm256_add_epi64(cur_hi, v_hi));
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_pair_is_zero(lo: __m256i, hi: __m256i) -> bool {
    let any = _mm256_or_si256(lo, hi);
    _mm256_testz_si256(any, any) != 0
}

#[target_feature(enable = "avx2,bmi2,adx")]
#[inline]
unsafe fn ymm_reduce_fq4(lo: __m256i, hi: __m256i) -> Fq4 {
    let mut lo_a = [0u64; 4];
    let mut hi_a = [0u64; 4];
    _mm256_storeu_si256(lo_a.as_mut_ptr() as *mut __m256i, lo);
    _mm256_storeu_si256(hi_a.as_mut_ptr() as *mut __m256i, hi);
    let c0 = F(reduce128_pub((lo_a[0] as u128) + ((hi_a[0] as u128) << 32)));
    let c1 = F(reduce128_pub((lo_a[1] as u128) + ((hi_a[1] as u128) << 32)));
    let c2 = F(reduce128_pub((lo_a[2] as u128) + ((hi_a[2] as u128) << 32)));
    let c3 = F(reduce128_pub((lo_a[3] as u128) + ((hi_a[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

#[target_feature(enable = "avx2,bmi2,adx")]
#[inline]
unsafe fn bucket_reduce_if_nonzero(b: &YmmBucket) -> Option<Fq4> {
    let p = b as *const YmmBucket as *const __m256i;
    let lo = _mm256_load_si256(p);
    let hi = _mm256_load_si256(p.add(1));
    if ymm_pair_is_zero(lo, hi) {
        None
    } else {
        Some(ymm_reduce_fq4(lo, hi))
    }
}

/// Vectorized reduction of a small sum of `Fq4` elements (`<= 2^20` canonical terms) held in
/// 32-bit-split form `(lo_sum, hi_sum)` directly into one canonical `__m256i` (`Fq4`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_reduce_small_sum(
    lo_sum: __m256i,
    hi_sum: __m256i,
    mask32: __m256i,
    v_eps: __m256i,
    v_p: __m256i,
    v_sign: __m256i,
    v_pm1_s: __m256i,
) -> __m256i {
    let hi1 = _mm256_add_epi64(hi_sum, _mm256_srli_epi64::<32>(lo_sum));
    let lo32 = _mm256_and_si256(lo_sum, mask32);
    let carry = _mm256_srli_epi64::<32>(hi1);
    let c31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(carry), carry);
    let t0 = _mm256_add_epi64(lo32, c31);
    let t1 = _mm256_add_epi64(
        _mm256_add_epi64(_mm256_and_si256(hi1, mask32), carry),
        _mm256_srli_epi64::<32>(t0),
    );
    let c2 = _mm256_srli_epi64::<32>(t1);
    let val = _mm256_or_si256(_mm256_and_si256(t0, mask32), _mm256_slli_epi64::<32>(t1));
    let c2_mask = _mm256_sub_epi64(_mm256_setzero_si256(), c2);
    let val = _mm256_add_epi64(val, _mm256_and_si256(c2_mask, v_eps));
    let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(val, v_sign), v_pm1_s);
    _mm256_sub_epi64(val, _mm256_and_si256(gt, v_p))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_to_fq4(v: __m256i) -> Fq4 {
    let mut out = core::mem::MaybeUninit::<Fq4>::uninit();
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
    out.assume_init()
}

/// Fast AVX2 4-byte LUT decoder for Round 5 (`u32` -> canonical `__m256i`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_u32_avx2_raw(
    u: u32,
    l0r: &[Fq4; 256],
    l1r: &[Fq4; 256],
    l2r: &[Fq4; 256],
    l3r: &[Fq4; 256],
    mask32: __m256i,
    v_eps: __m256i,
    v_p: __m256i,
    v_sign: __m256i,
    v_pm1_s: __m256i,
) -> __m256i {
    let (a0, h0) = ymm_from_fq4(l0r.as_ptr().add((u & 0xff) as usize), mask32);
    let (a1, h1) = ymm_from_fq4(l1r.as_ptr().add(((u >> 8) & 0xff) as usize), mask32);
    let (a2, h2) = ymm_from_fq4(l2r.as_ptr().add(((u >> 16) & 0xff) as usize), mask32);
    let (a3, h3) = ymm_from_fq4(l3r.as_ptr().add((u >> 24) as usize), mask32);
    let lo = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let hi = _mm256_add_epi64(_mm256_add_epi64(h0, h1), _mm256_add_epi64(h2, h3));
    ymm_reduce_small_sum(lo, hi, mask32, v_eps, v_p, v_sign, v_pm1_s)
}

/// Fast AVX2 8-byte LUT word decoder for Round 6 switchover (`u64` -> canonical `__m256i`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_word_avx2_raw(
    w: u64,
    lut6: &[[Fq4; 256]; 8],
    mask32: __m256i,
    v_eps: __m256i,
    v_p: __m256i,
    v_sign: __m256i,
    v_pm1_s: __m256i,
) -> __m256i {
    if w == 0 {
        return _mm256_setzero_si256();
    }
    let (a0, h0) = ymm_from_fq4(lut6[0].as_ptr().add((w & 0xff) as usize), mask32);
    let (a1, h1) = ymm_from_fq4(lut6[1].as_ptr().add(((w >> 8) & 0xff) as usize), mask32);
    let (a2, h2) = ymm_from_fq4(lut6[2].as_ptr().add(((w >> 16) & 0xff) as usize), mask32);
    let (a3, h3) = ymm_from_fq4(lut6[3].as_ptr().add(((w >> 24) & 0xff) as usize), mask32);
    let (a4, h4) = ymm_from_fq4(lut6[4].as_ptr().add(((w >> 32) & 0xff) as usize), mask32);
    let (a5, h5) = ymm_from_fq4(lut6[5].as_ptr().add(((w >> 40) & 0xff) as usize), mask32);
    let (a6, h6) = ymm_from_fq4(lut6[6].as_ptr().add(((w >> 48) & 0xff) as usize), mask32);
    let (a7, h7) = ymm_from_fq4(lut6[7].as_ptr().add((w >> 56) as usize), mask32);
    let lo0123 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let lo4567 = _mm256_add_epi64(_mm256_add_epi64(a4, a5), _mm256_add_epi64(a6, a7));
    let hi0123 = _mm256_add_epi64(_mm256_add_epi64(h0, h1), _mm256_add_epi64(h2, h3));
    let hi4567 = _mm256_add_epi64(_mm256_add_epi64(h4, h5), _mm256_add_epi64(h6, h7));
    ymm_reduce_small_sum(
        _mm256_add_epi64(lo0123, lo4567),
        _mm256_add_epi64(hi0123, hi4567),
        mask32,
        v_eps,
        v_p,
        v_sign,
        v_pm1_s,
    )
}

/// Branchless AVX2 Round-0 segment accumulator using in-register 256-bit SIMD masks.
#[target_feature(enable = "avx2,bmi2,adx")]
pub(crate) unsafe fn r0_seg_avx2(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
) -> (Fq4, Fq4, Fq4) {
    static BIT_MASK: [i64; 2] = [0, -1];
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let mut r0_lo = _mm256_setzero_si256();
    let mut r0_hi = _mm256_setzero_si256();
    let mut r1_lo = _mm256_setzero_si256();
    let mut r1_hi = _mm256_setzero_si256();
    let mut tx_lo = _mm256_setzero_si256();
    let mut tx_hi = _mm256_setzero_si256();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 5;
        let off = j & 31;
        let take = (seg_end - j).min(32 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (2 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let m0 = _mm256_set1_epi64x(*BIT_MASK.get_unchecked((w & 1) as usize));
                let m1 = _mm256_set1_epi64x(*BIT_MASK.get_unchecked(((w >> 1) & 1) as usize));
                let mx = _mm256_xor_si256(m0, m1);
                w >>= 2;

                let vr = _mm256_loadu_si256(rho_ptr.add(lo_base + t) as *const __m256i);
                let vr_lo = _mm256_and_si256(vr, mask32);
                let vr_hi = _mm256_srli_epi64::<32>(vr);
                r0_lo = _mm256_add_epi64(r0_lo, _mm256_and_si256(vr_lo, m0));
                r0_hi = _mm256_add_epi64(r0_hi, _mm256_and_si256(vr_hi, m0));
                r1_lo = _mm256_add_epi64(r1_lo, _mm256_and_si256(vr_lo, m1));
                r1_hi = _mm256_add_epi64(r1_hi, _mm256_and_si256(vr_hi, m1));

                let vt = _mm256_and_si256(
                    _mm256_loadu_si256(tau_ptr.add(lo_base + t) as *const __m256i),
                    mx,
                );
                tx_lo = _mm256_add_epi64(tx_lo, _mm256_and_si256(vt, mask32));
                tx_hi = _mm256_add_epi64(tx_hi, _mm256_srli_epi64::<32>(vt));
            }
        }
        j += take;
    }

    let r0 = if ymm_pair_is_zero(r0_lo, r0_hi) { Fq4::ZERO } else { ymm_reduce_fq4(r0_lo, r0_hi) };
    let r1 = if ymm_pair_is_zero(r1_lo, r1_hi) { Fq4::ZERO } else { ymm_reduce_fq4(r1_lo, r1_hi) };
    let tx = if ymm_pair_is_zero(tx_lo, tx_hi) { Fq4::ZERO } else { ymm_reduce_fq4(tx_lo, tx_hi) };
    (r0, r1, tx)
}

/// Branchless AVX2 Round-1 segment accumulator (4-bit nibbles into 4/16 YMM buckets; `l1` derived).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r1_seg_avx2(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    hr: Fq4,
    ht: Fq4,
    tot_r0: &mut [Fq4; 4],
    tot_t: &mut [Fq4; 16],
) {
    let mut b_r0 = [YmmBucket::ZERO; 4];
    let mut b_t = [YmmBucket::ZERO; 16];
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_ptr = b_r0.as_mut_ptr();
    let bt_ptr = b_t.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 4;
        let off = j & 15;
        let take = (seg_end - j).min(16 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (4 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let pat = (w & 0xf) as usize;
                w >>= 4;
                let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + t), mask32);
                let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(lo_base + t), mask32);
                ymm_add_bucket(br0_ptr.add(pat & 3), vr_lo, vr_hi);
                ymm_add_bucket(bt_ptr.add(pat), vt_lo, vt_hi);
            }
        }
        j += take;
    }

    for p in 1..4 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_r0[p]) {
            tot_r0[p] = tot_r0[p].add(hr.mul(v));
        }
    }
    for pat in 1..15 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_t[pat]) {
            tot_t[pat] = tot_t[pat].add(ht.mul(v));
        }
    }
}

/// Branchless AVX2 Round-2 segment accumulator (8-bit bytes into 16/256 YMM buckets; `l1` derived).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r2_seg_avx2(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    hr: Fq4,
    ht: Fq4,
    tot_r0: &mut [Fq4; 16],
    tot_t: &mut [Fq4],
    b_t: &mut [YmmBucket; 256],
) {
    let mut b_r0 = [YmmBucket::ZERO; 16];
    let zero = _mm256_setzero_si256();
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let bt_ptr = b_t.as_mut_ptr();
    for slot in 0..256 {
        let p = bt_ptr.add(slot) as *mut __m256i;
        _mm256_store_si256(p, zero);
        _mm256_store_si256(p.add(1), zero);
    }

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_ptr = b_r0.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 3;
        let off = j & 7;
        let take = (seg_end - j).min(8 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (8 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let byte = (w & 0xff) as usize;
                w >>= 8;
                let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + t), mask32);
                let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(lo_base + t), mask32);
                ymm_add_bucket(br0_ptr.add(byte & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(bt_ptr.add(byte), vt_lo, vt_hi);
            }
        }
        j += take;
    }

    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_r0[n]) {
            tot_r0[n] = tot_r0[n].add(hr.mul(v));
        }
    }
    for byte in 1..255 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_t[byte]) {
            tot_t[byte] = tot_t[byte].add(ht.mul(v));
        }
    }
}

/// Scratch buffers for AVX2 Round-3 full-bucketed evaluation (`~50 KB` per worker; `bt1` omitted).
pub(crate) struct R3YmmScratch {
    bt0: Box<[YmmBucket; 256]>,
    c_ll: Box<[YmmBucket; 136]>,
    c_hh: Box<[YmmBucket; 136]>,
    c_lh: Box<[YmmBucket; 256]>,
}

impl R3YmmScratch {
    pub(crate) fn new() -> Self {
        Self {
            bt0: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            c_ll: vec![YmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_hh: vec![YmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_lh: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn zero_buckets(ptr: *mut YmmBucket, len: usize) {
    let zero = _mm256_setzero_si256();
    for k in 0..len {
        let p = ptr.add(k) as *mut __m256i;
        _mm256_store_si256(p, zero);
        _mm256_store_si256(p.add(1), zero);
    }
}

/// Branchless AVX2 Round-3 segment evaluator returning `(seg_l0, q0, d2 - q1)`.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r3_seg_avx2<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    v_lo: &[Fq4; 16],
    v_hi: &[Fq4; 16],
    lut8_q: &[Fq4; 256],
    prod_ll: &[Fq4; 120],
    prod_hh: &[Fq4; 120],
    prod_lh: &[Fq4; 256],
    sc: &mut R3YmmScratch,
) -> (Fq4, Fq4, Fq4) {
    let mut br0_lo = [YmmBucket::ZERO; 16];
    let mut br0_hi = [YmmBucket::ZERO; 16];
    let mut t_lo = [YmmBucket::ZERO; 16];
    let mut t_hi = [YmmBucket::ZERO; 16];

    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let bt0_ptr = sc.bt0.as_mut_ptr();
    let cll_ptr = sc.c_ll.as_mut_ptr();
    let chh_ptr = sc.c_hh.as_mut_ptr();
    let clh_ptr = sc.c_lh.as_mut_ptr();
    zero_buckets(bt0_ptr, 256);
    zero_buckets(clh_ptr, 256);
    zero_buckets(cll_ptr, 136);
    zero_buckets(chh_ptr, 136);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_lo_ptr = br0_lo.as_mut_ptr();
    let br0_hi_ptr = br0_hi.as_mut_ptr();
    let t_lo_ptr = t_lo.as_mut_ptr();
    let t_hi_ptr = t_hi.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 2;
        let off = j & 3;
        let take = (seg_end - j).min(4 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (16 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let pair = (w & 0xffff) as usize;
                w >>= 16;
                if pair != 0 {
                    let b0 = pair & 0xff;
                    let b1 = pair >> 8;
                    let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + t), mask32);
                    let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(lo_base + t), mask32);
                    let lo0 = b0 & 0xf;
                    let hi0 = b0 >> 4;
                    let lo1 = b1 & 0xf;
                    let hi1 = b1 >> 4;
                    ymm_add_bucket(br0_lo_ptr.add(lo0), vr_lo, vr_hi);
                    ymm_add_bucket(br0_hi_ptr.add(hi0), vr_lo, vr_hi);
                    ymm_add_bucket(bt0_ptr.add(b0), vt_lo, vt_hi);
                    ymm_add_bucket(t_lo_ptr.add(lo1), vt_lo, vt_hi);
                    ymm_add_bucket(t_hi_ptr.add(hi1), vt_lo, vt_hi);
                    ymm_add_bucket(cll_ptr.add(tri16_idx(lo0, lo1)), vt_lo, vt_hi);
                    ymm_add_bucket(chh_ptr.add(tri16_idx(hi0, hi1)), vt_lo, vt_hi);
                    ymm_add_bucket(clh_ptr.add((lo0 << 4) | hi1), vt_lo, vt_hi);
                    ymm_add_bucket(clh_ptr.add((lo1 << 4) | hi0), vt_lo, vt_hi);
                }
            }
        }
        j += take;
    }

    let mut seg_l0 = P::default();
    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&br0_lo[n]) {
            seg_l0.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&br0_hi[n]) {
            seg_l0.mac(v_hi[n], v);
        }
    }

    let mut seg_q0 = P::default();
    for b in 1..255 {
        let p0 = bt0_ptr.add(b) as *const __m256i;
        let v0_lo = _mm256_load_si256(p0);
        let v0_hi = _mm256_load_si256(p0.add(1));
        if !ymm_pair_is_zero(v0_lo, v0_hi) {
            seg_q0.mac(lut8_q[b], ymm_reduce_fq4(v0_lo, v0_hi));
            ymm_add_bucket(t_lo_ptr.add(b & 0xf), v0_lo, v0_hi);
            ymm_add_bucket(t_hi_ptr.add(b >> 4), v0_lo, v0_hi);
        }
    }
    let mut t_sum = Fq4::ZERO;
    if let Some(v) = bucket_reduce_if_nonzero(&sc.bt0[255]) {
        t_sum = t_sum.add(v);
    }
    let mut seg_t = P::default();
    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&t_lo[n]) {
            seg_t.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&t_hi[n]) {
            seg_t.mac(v_hi[n], v);
        }
    }
    t_sum = t_sum.add(seg_t.reduce());

    let mut seg_c01 = P::default();
    for b in 1..16 {
        let t_row = TRI16_OFF[b];
        let p_row = NIBBLE_TRI_OFF[b];
        for a in 1..=b {
            let ti = t_row + a;
            let pi = p_row + a - 1;
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_ll[ti]) {
                seg_c01.mac(prod_ll[pi], v);
            }
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_hh[ti]) {
                seg_c01.mac(prod_hh[pi], v);
            }
        }
    }
    for lo_n in 1..16 {
        let base = lo_n << 4;
        for hi_n in 1..16 {
            let idx = base | hi_n;
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_lh[idx]) {
                seg_c01.mac(prod_lh[idx], v);
            }
        }
    }

    let q0_v = seg_q0.reduce();
    let c01_v = seg_c01.reduce();
    let d2_minus_q1 = q0_v.add(t_sum).sub(c01_v.add(c01_v));
    (seg_l0.reduce(), q0_v, d2_minus_q1)
}

// ============================================================================
// AVX2 4-wide SoA F_{q^4} with 32x32->64 `vpmuludq` (R5, R6, R7+)
// ============================================================================

/// Four `F_{q^4}` elements in Structure-of-Arrays power basis of `v` (`v^4 = 3`):
/// `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`, each coordinate canonical in `[0, P)`.
pub(crate) type Fq4x4 = [__m256i; 4];

/// Broadcast constants shared across 4-wide AVX2 SoA `F_{q^4}` routines.
#[derive(Clone, Copy)]
pub(crate) struct Fq4x4Consts {
    pub(crate) mask32: __m256i,
    pub(crate) eps: __m256i,
    pub(crate) p: __m256i,
    pub(crate) sign: __m256i,
    pub(crate) pm1_s: __m256i,
}

impl Fq4x4Consts {
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        Self {
            mask32: _mm256_set1_epi64x(MASK32 as i64),
            eps: _mm256_set1_epi64x(EPSILON as i64),
            p: _mm256_set1_epi64x(P as i64),
            sign: _mm256_set1_epi64x(i64::MIN),
            pm1_s: _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn add_lazy_f4(u: __m256i, t_canon: __m256i, c: &Fq4x4Consts) -> __m256i {
    let s = _mm256_add_epi64(u, t_canon);
    // Unsigned carry iff u > s.
    let carry = _mm256_cmpgt_epi64(_mm256_xor_si256(u, c.sign), _mm256_xor_si256(s, c.sign));
    _mm256_add_epi64(s, _mm256_and_si256(carry, c.eps))
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn add_f4(x: __m256i, y: __m256i, c: &Fq4x4Consts) -> __m256i {
    // x + y mod P = x - (P - y) mod P for canonical x, y < P (7 instructions vs 10).
    sub_f4(x, _mm256_sub_epi64(c.p, y), c)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn sub_f4(x: __m256i, y: __m256i, c: &Fq4x4Consts) -> __m256i {
    let d = _mm256_sub_epi64(x, y);
    // Unsigned borrow iff y > x.
    let borrow = _mm256_cmpgt_epi64(_mm256_xor_si256(y, c.sign), _mm256_xor_si256(x, c.sign));
    _mm256_sub_epi64(d, _mm256_and_si256(borrow, c.eps))
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn mul_eta_f4(x: __m256i, c: &Fq4x4Consts) -> __m256i {
    let two = add_f4(x, x, c);
    add_f4(two, x, c)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_add(a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) -> Fq4x4 {
    [
        add_f4(a[0], b[0], c),
        add_f4(a[1], b[1], c),
        add_f4(a[2], b[2], c),
        add_f4(a[3], b[3], c),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_sub(a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) -> Fq4x4 {
    [
        sub_f4(a[0], b[0], c),
        sub_f4(a[1], b[1], c),
        sub_f4(a[2], b[2], c),
        sub_f4(a[3], b[3], c),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_is_zero(a: Fq4x4) -> bool {
    let any = _mm256_or_si256(_mm256_or_si256(a[0], a[1]), _mm256_or_si256(a[2], a[3]));
    _mm256_testz_si256(any, any) != 0
}

/// Transpose 4 `Fq4` registers (memory order `[c0.c0, c0.c1, c1.c0, c1.c1]`) into SoA power basis
/// `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn transpose_aos_to_soa(
    e0: __m256i,
    e1: __m256i,
    e2: __m256i,
    e3: __m256i,
) -> Fq4x4 {
    let t0 = _mm256_unpacklo_epi64(e0, e1);
    let t1 = _mm256_unpackhi_epi64(e0, e1);
    let t2 = _mm256_unpacklo_epi64(e2, e3);
    let t3 = _mm256_unpackhi_epi64(e2, e3);
    let p0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
    let p1 = _mm256_permute2x128_si256::<0x31>(t0, t2);
    let p2 = _mm256_permute2x128_si256::<0x20>(t1, t3);
    let p3 = _mm256_permute2x128_si256::<0x31>(t1, t3);
    [p0, p1, p2, p3]
}

/// Transpose SoA power basis `[p0, p1, p2, p3]` back to 4 `Fq4` AoS registers.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn transpose_soa_to_aos(v: Fq4x4) -> [__m256i; 4] {
    let u0 = _mm256_unpacklo_epi64(v[0], v[2]);
    let u1 = _mm256_unpackhi_epi64(v[0], v[2]);
    let u2 = _mm256_unpacklo_epi64(v[1], v[3]);
    let u3 = _mm256_unpackhi_epi64(v[1], v[3]);
    let e0 = _mm256_permute2x128_si256::<0x20>(u0, u2);
    let e1 = _mm256_permute2x128_si256::<0x20>(u1, u3);
    let e2 = _mm256_permute2x128_si256::<0x31>(u0, u2);
    let e3 = _mm256_permute2x128_si256::<0x31>(u1, u3);
    [e0, e1, e2, e3]
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn load_fq4x4(ptr: *const Fq4) -> Fq4x4 {
    let p = ptr as *const __m256i;
    transpose_aos_to_soa(
        _mm256_loadu_si256(p),
        _mm256_loadu_si256(p.add(1)),
        _mm256_loadu_si256(p.add(2)),
        _mm256_loadu_si256(p.add(3)),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn load_fq4x4_strided(ptr: *const Fq4, stride: usize) -> Fq4x4 {
    let p = ptr as *const __m256i;
    transpose_aos_to_soa(
        _mm256_loadu_si256(p),
        _mm256_loadu_si256(p.add(stride)),
        _mm256_loadu_si256(p.add(2 * stride)),
        _mm256_loadu_si256(p.add(3 * stride)),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn load_fq4x4_stride4(ptr: *const Fq4) -> Fq4x4 {
    load_fq4x4_strided(ptr, 4)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn store_fq4x4_stride2(ptr: *mut Fq4, v: Fq4x4) {
    let p = ptr as *mut __m256i;
    let [e0, e1, e2, e3] = transpose_soa_to_aos(v);
    _mm256_storeu_si256(p, e0);
    _mm256_storeu_si256(p.add(2), e1);
    _mm256_storeu_si256(p.add(4), e2);
    _mm256_storeu_si256(p.add(6), e3);
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn store_fq4x4(ptr: *mut Fq4, v: Fq4x4) {
    let p = ptr as *mut __m256i;
    let [e0, e1, e2, e3] = transpose_soa_to_aos(v);
    _mm256_storeu_si256(p, e0);
    _mm256_storeu_si256(p.add(1), e1);
    _mm256_storeu_si256(p.add(2), e2);
    _mm256_storeu_si256(p.add(3), e3);
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn deinterleave_fq4x4(a: Fq4x4, b: Fq4x4) -> (Fq4x4, Fq4x4) {
    let mut ev = [_mm256_setzero_si256(); 4];
    let mut od = [_mm256_setzero_si256(); 4];
    for k in 0..4 {
        let t0 = _mm256_permute4x64_epi64::<0xD8>(a[k]);
        let t1 = _mm256_permute4x64_epi64::<0xD8>(b[k]);
        ev[k] = _mm256_permute2x128_si256::<0x20>(t0, t1);
        od[k] = _mm256_permute2x128_si256::<0x31>(t0, t1);
    }
    (ev, od)
}

/// 4-wide 64x64->128 multiply-accumulate into four 32-bit-radix `u64` limbs (`r0..r3`).
/// `u, v` carry their low 32 bits in each `u64` lane; `uh = u >> 32`, `vh = v >> 32`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn avx2_mac_4limb(
    r0: &mut __m256i,
    r1: &mut __m256i,
    r2: &mut __m256i,
    r3: &mut __m256i,
    u: __m256i,
    uh: __m256i,
    v: __m256i,
    vh: __m256i,
    mask32: __m256i,
) {
    let p_ll = _mm256_mul_epu32(u, v);
    let p_lh = _mm256_mul_epu32(u, vh);
    let p_hl = _mm256_mul_epu32(uh, v);
    let p_hh = _mm256_mul_epu32(uh, vh);

    *r0 = _mm256_add_epi64(*r0, _mm256_and_si256(p_ll, mask32));
    let m1 = _mm256_add_epi64(
        _mm256_srli_epi64::<32>(p_ll),
        _mm256_add_epi64(_mm256_and_si256(p_lh, mask32), _mm256_and_si256(p_hl, mask32)),
    );
    *r1 = _mm256_add_epi64(*r1, m1);
    let m2 = _mm256_add_epi64(
        _mm256_and_si256(p_hh, mask32),
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p_lh), _mm256_srli_epi64::<32>(p_hl)),
    );
    *r2 = _mm256_add_epi64(*r2, m2);
    *r3 = _mm256_add_epi64(*r3, _mm256_srli_epi64::<32>(p_hh));
}

/// 4-wide 64x64->128 squaring accumulate into four 32-bit-radix `u64` limbs (3 `vpmuludq`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_sqr_4limb(
    r0: &mut __m256i,
    r1: &mut __m256i,
    r2: &mut __m256i,
    r3: &mut __m256i,
    u: __m256i,
    uh: __m256i,
    mask32: __m256i,
) {
    let p_ll = _mm256_mul_epu32(u, u);
    let p_lh = _mm256_mul_epu32(u, uh);
    let p_hh = _mm256_mul_epu32(uh, uh);

    *r0 = _mm256_add_epi64(*r0, _mm256_and_si256(p_ll, mask32));
    let lh_lo = _mm256_and_si256(p_lh, mask32);
    let lh_hi = _mm256_srli_epi64::<32>(p_lh);
    *r1 = _mm256_add_epi64(
        *r1,
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p_ll), _mm256_add_epi64(lh_lo, lh_lo)),
    );
    *r2 = _mm256_add_epi64(
        *r2,
        _mm256_add_epi64(_mm256_and_si256(p_hh, mask32), _mm256_add_epi64(lh_hi, lh_hi)),
    );
    *r3 = _mm256_add_epi64(*r3, _mm256_srli_epi64::<32>(p_hh));
}

/// 4-wide 64x64->128 product returning four 32-bit-radix `u64` limbs.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_mul_4limb(
    u: __m256i,
    uh: __m256i,
    v: __m256i,
    vh: __m256i,
    mask32: __m256i,
) -> [__m256i; 4] {
    let p_ll = _mm256_mul_epu32(u, v);
    let p_lh = _mm256_mul_epu32(u, vh);
    let p_hl = _mm256_mul_epu32(uh, v);
    let p_hh = _mm256_mul_epu32(uh, vh);

    let r0 = _mm256_and_si256(p_ll, mask32);
    let r1 = _mm256_add_epi64(
        _mm256_srli_epi64::<32>(p_ll),
        _mm256_add_epi64(_mm256_and_si256(p_lh, mask32), _mm256_and_si256(p_hl, mask32)),
    );
    let r2 = _mm256_add_epi64(
        _mm256_and_si256(p_hh, mask32),
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p_lh), _mm256_srli_epi64::<32>(p_hl)),
    );
    let r3 = _mm256_srli_epi64::<32>(p_hh);
    [r0, r1, r2, r3]
}

/// Fold four 32-bit-radix limbs `(r0..r3)` into two 32-bit-radix limbs `(a0, a1)` modulo `P`.
/// Uses `2^64 ≡ 2^32 + 31` and `2^96 ≡ 32 * 2^32 + 31 (mod P)`.
/// For a single 64x64 product: `a0 < 125 * 2^32 < 2^39`, `a1 < 38 * 2^32 < 2^38`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fold_4to2(r0: __m256i, r1: __m256i, r2: __m256i, r3: __m256i) -> [__m256i; 2] {
    let s23 = _mm256_add_epi64(r2, r3);
    let t31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(s23), s23);
    let a0 = _mm256_add_epi64(r0, t31);
    let a1 = _mm256_add_epi64(_mm256_add_epi64(r1, r2), _mm256_slli_epi64::<5>(r3));
    [a0, a1]
}

/// 4-wide 64x64->128 product pre-folded into two 32-bit-radix `u64` limbs `(a0, a1)`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_mul_2limb(
    u: __m256i,
    uh: __m256i,
    v: __m256i,
    vh: __m256i,
    mask32: __m256i,
) -> [__m256i; 2] {
    let [r0, r1, r2, r3] = avx2_mul_4limb(u, uh, v, vh, mask32);
    fold_4to2(r0, r1, r2, r3)
}

/// Reduce 4 lanes of `a0 + a1 * 2^32` modulo `P` into canonical `[0, P)`.
/// Exact whenever `a0, a1 < 2^54`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn reduce2_f4(a0: __m256i, a1: __m256i, c: &Fq4x4Consts) -> __m256i {
    let a1 = _mm256_add_epi64(a1, _mm256_srli_epi64::<32>(a0));
    let lo32 = _mm256_and_si256(a0, c.mask32);
    let hi = _mm256_srli_epi64::<32>(a1);

    let h31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(hi), hi);
    let t0 = _mm256_add_epi64(lo32, h31);
    let t1 = _mm256_add_epi64(
        _mm256_add_epi64(_mm256_and_si256(a1, c.mask32), hi),
        _mm256_srli_epi64::<32>(t0),
    );
    let c2 = _mm256_srli_epi64::<32>(t1);
    let val = _mm256_or_si256(_mm256_and_si256(t0, c.mask32), _mm256_slli_epi64::<32>(t1));
    let c2_mask = _mm256_sub_epi64(_mm256_setzero_si256(), c2);
    let val = _mm256_add_epi64(val, _mm256_and_si256(c2_mask, c.eps));
    let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(val, c.sign), c.pm1_s);
    _mm256_sub_epi64(val, _mm256_and_si256(gt, c.p))
}

/// Reduce 4 lanes of `r0 + r1 * 2^32 + r2 * 2^64 + r3 * 2^96` modulo `P` into canonical `[0, P)`.
/// Valid whenever each limb is `< 2^40` (covers sums of up to 64 products / Karatsuba-9 biased folds).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn reduce4_f4(
    r0: __m256i,
    r1: __m256i,
    r2: __m256i,
    r3: __m256i,
    c: &Fq4x4Consts,
) -> __m256i {
    let [a0, a1] = fold_4to2(r0, r1, r2, r3);
    reduce2_f4(a0, a1, c)
}

/// 4-wide AVX2 `Fq4::square` using the 10-product lazy formula (4 modular reductions total).
/// High 32-bit halves are shifted on demand to stay within 16 YMM registers.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fq4x4_square(p: Fq4x4, c: &Fq4x4Consts) -> Fq4x4 {
    let d1 = add_f4(p[1], p[1], c);
    let t3 = mul_eta_f4(p[3], c);
    let z = _mm256_setzero_si256();
    let m = c.mask32;

    // r0 = p0*p0 + d1*t3 + p2*t2
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    avx2_sqr_4limb(&mut a0, &mut a1, &mut a2, &mut a3, p[0], _mm256_srli_epi64::<32>(p[0]), m);
    avx2_mac_4limb(
        &mut a0,
        &mut a1,
        &mut a2,
        &mut a3,
        d1,
        _mm256_srli_epi64::<32>(d1),
        t3,
        _mm256_srli_epi64::<32>(t3),
        m,
    );
    let t2 = mul_eta_f4(p[2], c);
    avx2_mac_4limb(
        &mut a0,
        &mut a1,
        &mut a2,
        &mut a3,
        p[2],
        _mm256_srli_epi64::<32>(p[2]),
        t2,
        _mm256_srli_epi64::<32>(t2),
        m,
    );
    let r0 = reduce4_f4(a0, a1, a2, a3, c);

    // r1 = d0*p1 + d2*t3
    let d0 = add_f4(p[0], p[0], c);
    let d2 = add_f4(p[2], p[2], c);
    let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
    avx2_mac_4limb(
        &mut b0,
        &mut b1,
        &mut b2,
        &mut b3,
        d0,
        _mm256_srli_epi64::<32>(d0),
        p[1],
        _mm256_srli_epi64::<32>(p[1]),
        m,
    );
    avx2_mac_4limb(
        &mut b0,
        &mut b1,
        &mut b2,
        &mut b3,
        d2,
        _mm256_srli_epi64::<32>(d2),
        t3,
        _mm256_srli_epi64::<32>(t3),
        m,
    );
    let r1 = reduce4_f4(b0, b1, b2, b3, c);

    // r2 = d0*p2 + p1*p1 + p3*t3
    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
    avx2_mac_4limb(
        &mut c0,
        &mut c1,
        &mut c2,
        &mut c3,
        d0,
        _mm256_srli_epi64::<32>(d0),
        p[2],
        _mm256_srli_epi64::<32>(p[2]),
        m,
    );
    avx2_sqr_4limb(&mut c0, &mut c1, &mut c2, &mut c3, p[1], _mm256_srli_epi64::<32>(p[1]), m);
    avx2_mac_4limb(
        &mut c0,
        &mut c1,
        &mut c2,
        &mut c3,
        p[3],
        _mm256_srli_epi64::<32>(p[3]),
        t3,
        _mm256_srli_epi64::<32>(t3),
        m,
    );
    let r2 = reduce4_f4(c0, c1, c2, c3, c);

    // r3 = d0*p3 + d1*p2
    let (mut e0, mut e1, mut e2, mut e3) = (z, z, z, z);
    avx2_mac_4limb(
        &mut e0,
        &mut e1,
        &mut e2,
        &mut e3,
        d0,
        _mm256_srli_epi64::<32>(d0),
        p[3],
        _mm256_srli_epi64::<32>(p[3]),
        m,
    );
    avx2_mac_4limb(
        &mut e0,
        &mut e1,
        &mut e2,
        &mut e3,
        d1,
        _mm256_srli_epi64::<32>(d1),
        p[2],
        _mm256_srli_epi64::<32>(p[2]),
        m,
    );
    let r3 = reduce4_f4(e0, e1, e2, e3, c);

    [r0, r1, r2, r3]
}

/// Pre-broadcast Karatsuba-9 operands of a scalar `Fq4` constant `r` for 4-wide AVX2 multiplication.
pub(crate) struct Fq4ConstAvx2 {
    pub(crate) q: [__m256i; 9],
    pub(crate) qh: [__m256i; 9],
}

impl Fq4ConstAvx2 {
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn new(r: Fq4) -> Self {
        #[inline(always)]
        fn add_lazy(u: u64, t: u64) -> u64 {
            let (s, c) = u.overflowing_add(t);
            if c { s.wrapping_add(EPSILON) } else { s }
        }
        let (q0, q1, q2, q3) = (r.c0.c0.0, r.c1.c0.0, r.c0.c1.0, r.c1.c1.0);
        let q01 = add_lazy(q0, q1);
        let q23 = add_lazy(q2, q3);
        let q02 = add_lazy(q0, q2);
        let q13 = add_lazy(q1, q3);
        let q0123 = add_lazy(add_lazy(q01, q2), q3);
        let vals = [q0, q1, q01, q2, q3, q23, q02, q13, q0123];
        Self {
            q: core::array::from_fn(|k| _mm256_set1_epi64x(vals[k] as i64)),
            qh: core::array::from_fn(|k| _mm256_set1_epi64x((vals[k] >> 32) as i64)),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_2l(a: &mut [__m256i; 2], b: [__m256i; 2]) {
    a[0] = _mm256_add_epi64(a[0], b[0]);
    a[1] = _mm256_add_epi64(a[1], b[1]);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sub_2l(a: &mut [__m256i; 2], b: [__m256i; 2]) {
    a[0] = _mm256_sub_epi64(a[0], b[0]);
    a[1] = _mm256_sub_epi64(a[1], b[1]);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn triple_2l(a: [__m256i; 2]) -> [__m256i; 2] {
    [
        _mm256_add_epi64(a[0], _mm256_slli_epi64::<1>(a[0])),
        _mm256_add_epi64(a[1], _mm256_slli_epi64::<1>(a[1])),
    ]
}

/// Accumulate one 2-limb Karatsuba-9 channel `p` directly into the four 2-limb output coordinates
/// `r[0..4]` (8 YMM registers total), avoiding any intermediate `k[9]` array spills.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kara9_accum_ch_2l(ch: usize, p: [__m256i; 2], r: &mut [[__m256i; 2]; 4]) {
    match ch {
        0 => {
            add_2l(&mut r[0], p);
            sub_2l(&mut r[1], p);
            sub_2l(&mut r[2], p);
            add_2l(&mut r[3], p);
        }
        1 => {
            sub_2l(&mut r[1], p);
            add_2l(&mut r[2], p);
            add_2l(&mut r[3], p);
            let p3 = triple_2l(p);
            sub_2l(&mut r[0], p3);
        }
        2 => {
            add_2l(&mut r[1], p);
            sub_2l(&mut r[3], p);
        }
        3 => {
            sub_2l(&mut r[2], p);
            add_2l(&mut r[3], p);
            let p3 = triple_2l(p);
            add_2l(&mut r[0], p3);
            sub_2l(&mut r[1], p3);
        }
        4 => {
            add_2l(&mut r[3], p);
            let p3 = triple_2l(p);
            sub_2l(&mut r[0], p3);
            sub_2l(&mut r[1], p3);
            add_2l(&mut r[2], p3);
        }
        5 => {
            sub_2l(&mut r[3], p);
            let p3 = triple_2l(p);
            add_2l(&mut r[1], p3);
        }
        6 => {
            add_2l(&mut r[2], p);
            sub_2l(&mut r[3], p);
        }
        7 => {
            sub_2l(&mut r[3], p);
            let p3 = triple_2l(p);
            add_2l(&mut r[0], p3);
        }
        _ => {
            add_2l(&mut r[3], p);
        }
    }
}

/// Build biased 2-limb zero `K * P = K * ((2^32 - 31) + (2^32 - 2) * 2^32) ≡ 0 (mod P)`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kara9_bias_2l(k_mul: u64) -> [[__m256i; 2]; 4] {
    let b0 = _mm256_set1_epi64x((k_mul * ((1u64 << 32) - 31)) as i64);
    let b1 = _mm256_set1_epi64x((k_mul * ((1u64 << 32) - 2)) as i64);
    [[b0, b1]; 4]
}

/// 4-wide AVX2 Karatsuba-9 multiplication from pre-expanded `Kara9Vec` and pre-broadcast constant.
/// Accumulates each 2-limb channel directly into 8 output YMMs (zero intermediate `k[9]` spills).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_mul_const_kara(
    pa: &Kara9Vec,
    rc: &Fq4ConstAvx2,
    c: &Fq4x4Consts,
) -> Fq4x4 {
    let m = c.mask32;
    // Max subtracted a0 is 8 * 125 * 2^32 = 1000 * 2^32 < 1024 * (2^32 - 31).
    let mut r = kara9_bias_2l(1024);
    for ch in 0..9 {
        let ph = _mm256_srli_epi64::<32>(pa.v[ch]);
        let p = avx2_mul_2limb(pa.v[ch], ph, rc.q[ch], rc.qh[ch], m);
        kara9_accum_ch_2l(ch, p, &mut r);
    }
    [
        reduce2_f4(r[0][0], r[0][1], c),
        reduce2_f4(r[1][0], r[1][1], c),
        reduce2_f4(r[2][0], r[2][1], c),
        reduce2_f4(r[3][0], r[3][1], c),
    ]
}

/// 4-wide AVX2 Karatsuba-9 multiplication of `p` by a pre-broadcast constant `rc`
/// (36 `vpmuludq` + 4 modular reductions total).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_mul_const(p: Fq4x4, rc: &Fq4ConstAvx2, c: &Fq4x4Consts) -> Fq4x4 {
    let pa = Kara9Vec::new(p, c);
    fq4x4_mul_const_kara(&pa, rc, c)
}

/// 4-wide AVX2 Karatsuba-9 product `a * b` from pre-expanded `Kara9Vec`s (4 reductions).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_mul_kara(
    pa: &Kara9Vec,
    pb: &Kara9Vec,
    c: &Fq4x4Consts,
) -> Fq4x4 {
    let m = c.mask32;
    let mut r = kara9_bias_2l(1024);
    for ch in 0..9 {
        let ah = _mm256_srli_epi64::<32>(pa.v[ch]);
        let bh = _mm256_srli_epi64::<32>(pb.v[ch]);
        let p = avx2_mul_2limb(pa.v[ch], ah, pb.v[ch], bh, m);
        kara9_accum_ch_2l(ch, p, &mut r);
    }
    [
        reduce2_f4(r[0][0], r[0][1], c),
        reduce2_f4(r[1][0], r[1][1], c),
        reduce2_f4(r[2][0], r[2][1], c),
        reduce2_f4(r[3][0], r[3][1], c),
    ]
}

/// 4-wide AVX2 Karatsuba-9 dual product sum `a * b + d * e` with only 4 modular reductions.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4x4_mul2_sum_kara(
    pa: &Kara9Vec,
    pb: &Kara9Vec,
    pd: &Kara9Vec,
    pe: &Kara9Vec,
    c: &Fq4x4Consts,
) -> Fq4x4 {
    let m = c.mask32;
    // Max subtracted a0 is 8 * 250 * 2^32 = 2000 * 2^32 < 2048 * (2^32 - 31).
    let mut r = kara9_bias_2l(2048);
    for ch in 0..9 {
        let ah = _mm256_srli_epi64::<32>(pa.v[ch]);
        let bh = _mm256_srli_epi64::<32>(pb.v[ch]);
        let [mut l0, mut l1, mut l2, mut l3] = avx2_mul_4limb(pa.v[ch], ah, pb.v[ch], bh, m);
        let dh = _mm256_srli_epi64::<32>(pd.v[ch]);
        let eh = _mm256_srli_epi64::<32>(pe.v[ch]);
        avx2_mac_4limb(&mut l0, &mut l1, &mut l2, &mut l3, pd.v[ch], dh, pe.v[ch], eh, m);
        let p = fold_4to2(l0, l1, l2, l3);
        kara9_accum_ch_2l(ch, p, &mut r);
    }
    [
        reduce2_f4(r[0][0], r[0][1], c),
        reduce2_f4(r[1][0], r[1][1], c),
        reduce2_f4(r[2][0], r[2][1], c),
        reduce2_f4(r[3][0], r[3][1], c),
    ]
}

/// Pre-expanded Karatsuba-9 operand (`9` values) for sharing across multiple [`Avx2Fq4ProdAcc`]s.
pub(crate) struct Kara9Vec {
    pub(crate) v: [__m256i; 9],
}

impl Kara9Vec {
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn new(a: Fq4x4, c: &Fq4x4Consts) -> Self {
        let p0 = a[0];
        let p1 = a[1];
        let p2 = a[2];
        let p3 = a[3];
        let p01 = add_lazy_f4(p0, p1, c);
        let p23 = add_lazy_f4(p2, p3, c);
        let p02 = add_lazy_f4(p0, p2, c);
        let p13 = add_lazy_f4(p1, p3, c);
        let p0123 = add_lazy_f4(add_lazy_f4(p01, p2, c), p3, c);
        Self { v: [p0, p1, p01, p2, p3, p23, p02, p13, p0123] }
    }
}

/// 4-wide AVX2 Karatsuba-9 product accumulator (`sum_i a_i * b_i` in `F_{q^4}`).
///
/// Each channel accumulates 4 parallel pre-folded 2-limb products (`a0 + a1 * 2^32 (mod P)`) in
/// `[u64; 4]` limbs (`576 B` total), exact for over `34M` batches (`137M` pairs) without flushing.
#[repr(C, align(32))]
pub(crate) struct Avx2Fq4ProdAcc {
    a0: [[u64; 4]; 9],
    a1: [[u64; 4]; 9],
}

impl Avx2Fq4ProdAcc {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            a0: [[0u64; 4]; 9],
            a1: [[0u64; 4]; 9],
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_ch(
        &mut self,
        ch: usize,
        u: __m256i,
        uh: __m256i,
        v: __m256i,
        mask32: __m256i,
    ) {
        let vh = _mm256_srli_epi64::<32>(v);
        let [p0, p1] = avx2_mul_2limb(u, uh, v, vh, mask32);
        let r0 = _mm256_add_epi64(_mm256_load_si256(self.a0[ch].as_ptr() as *const __m256i), p0);
        let r1 = _mm256_add_epi64(_mm256_load_si256(self.a1[ch].as_ptr() as *const __m256i), p1);
        _mm256_store_si256(self.a0[ch].as_mut_ptr() as *mut __m256i, r0);
        _mm256_store_si256(self.a1[ch].as_mut_ptr() as *mut __m256i, r1);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_ch_vh(
        &mut self,
        ch: usize,
        u: __m256i,
        uh: __m256i,
        v: __m256i,
        vh: __m256i,
        mask32: __m256i,
    ) {
        let [p0, p1] = avx2_mul_2limb(u, uh, v, vh, mask32);
        let r0 = _mm256_add_epi64(_mm256_load_si256(self.a0[ch].as_ptr() as *const __m256i), p0);
        let r1 = _mm256_add_epi64(_mm256_load_si256(self.a1[ch].as_ptr() as *const __m256i), p1);
        _mm256_store_si256(self.a0[ch].as_mut_ptr() as *mut __m256i, r0);
        _mm256_store_si256(self.a1[ch].as_mut_ptr() as *mut __m256i, r1);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mac4_kara(&mut self, pa: &Kara9Vec, pb: &Kara9Vec, mask32: __m256i) {
        for ch in 0..9 {
            let u = pa.v[ch];
            let uh = _mm256_srli_epi64::<32>(u);
            self.mac4_ch(ch, u, uh, pb.v[ch], mask32);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mac4_const(&mut self, pa: &Kara9Vec, rc: &Fq4ConstAvx2, mask32: __m256i) {
        for ch in 0..9 {
            let u = pa.v[ch];
            let uh = _mm256_srli_epi64::<32>(u);
            self.mac4_ch_vh(ch, u, uh, rc.q[ch], rc.qh[ch], mask32);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mac4(&mut self, a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) {
        let pa = Kara9Vec::new(a, c);
        let pb = Kara9Vec::new(b, c);
        self.mac4_kara(&pa, &pb, c.mask32);
    }

    /// Reduce per-lane into 4 independent canonical `Fq4` elements (`<= 64` terms accumulated),
    /// recombining the 9 channels in biased 2-limb form so only 4 modular reductions run.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn reduce_lanes(&self, c: &Fq4x4Consts) -> Fq4x4 {
        // Max subtracted a0 for <= 64 terms is 8 * 64 * 125 * 2^32 = 64,000 * 2^32 < 65,536 * (2^32 - 31).
        let mut r = kara9_bias_2l(65_536);
        for ch in 0..9 {
            let p0 = _mm256_load_si256(self.a0[ch].as_ptr() as *const __m256i);
            let p1 = _mm256_load_si256(self.a1[ch].as_ptr() as *const __m256i);
            kara9_accum_ch_2l(ch, [p0, p1], &mut r);
        }
        [
            reduce2_f4(r[0][0], r[0][1], c),
            reduce2_f4(r[1][0], r[1][1], c),
            reduce2_f4(r[2][0], r[2][1], c),
            reduce2_f4(r[3][0], r[3][1], c),
        ]
    }

    /// Accumulate `acc0 += a * b0` and `acc1 += a * b1`, sharing the Karatsuba expansion of `a`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_pair(
        acc0: &mut Self,
        acc1: &mut Self,
        a: Fq4x4,
        b0: Fq4x4,
        b1: Fq4x4,
        c: &Fq4x4Consts,
    ) {
        let pa = Kara9Vec::new(a, c);
        let pb0 = Kara9Vec::new(b0, c);
        let pb1 = Kara9Vec::new(b1, c);
        let m = c.mask32;
        for ch in 0..9 {
            let u = pa.v[ch];
            let uh = _mm256_srli_epi64::<32>(u);
            acc0.mac4_ch(ch, u, uh, pb0.v[ch], m);
            acc1.mac4_ch(ch, u, uh, pb1.v[ch], m);
        }
    }

    #[inline]
    pub(crate) fn reduce(self) -> Fq4 {
        let mut c = [F::ZERO; 9];
        for ch in 0..9 {
            let mut s0 = 0u128;
            let mut s1 = 0u128;
            for lane in 0..4 {
                s0 += self.a0[ch][lane] as u128;
                s1 += self.a1[ch][lane] as u128;
            }
            let total = s0 + (s1 << 32);
            c[ch] = F(reduce128_pub(total));
        }
        let d1 = c[2].sub(c[0]).sub(c[1]);
        let d5 = c[5].sub(c[3]).sub(c[4]);
        let d2 = c[1].add(c[6]).sub(c[0]).sub(c[3]);
        let d4 = c[3].add(c[7]).sub(c[1]).sub(c[4]);
        let d3 = c[8].sub(c[6]).sub(c[7]).sub(d1).sub(d5);
        let r0 = c[0].add(d4.mul_eta());
        let r1 = d1.add(d5.mul_eta());
        let r2 = d2.add(c[4].mul_eta());
        let r3 = d3;
        Fq4::from_base_coeffs(r0, r2, r1, r3)
    }
}

/// Single-pass AVX2 4-wide SoA Round-4 segment evaluator: decodes `(h0, h1)` from L1D byte LUTs
/// `(lut_lo, lut_hi)` and accumulates `(L0, L1, Q0, Q1, D2)` 4 pairs at a time in registers.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r4_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    lut_lo: &[Fq4; 256],
    lut_hi: &[Fq4; 256],
) -> (Fq4, Fq4, Fq4) {
    let mut acc_l0 = Avx2Fq4ProdAcc::new();
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let zero = _mm256_setzero_si256();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dec16_ymm = |h: usize| -> __m256i {
        if h == 0 {
            zero
        } else {
            let v0 = _mm256_loadu_si256(&lut_lo[h & 0xff] as *const Fq4 as *const __m256i);
            let v1 = _mm256_loadu_si256(&lut_hi[h >> 8] as *const Fq4 as *const __m256i);
            add_f4(v0, v1, &c)
        }
    };

    let mut j = j_start;
    if (j & 1) != 0 && j < seg_end {
        let pair = ((*plane.get_unchecked(j >> 1) >> 32) & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
            let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
            if h0 != 0 {
                tail_l0.mac(er_l, b0);
                if h0 != 0xffff {
                    tail_q0.mac(et_l, b0.square().sub(b0));
                }
            }
            if h0 != h1 {
                tail_d2.mac(et_l, b1.sub(b0).square());
            }
        }
        j += 1;
    }

    while j + 4 <= seg_end {
        let wp = plane.as_ptr().add(j >> 1);
        let w0 = *wp;
        let w1 = *wp.add(1);
        if (w0 | w1) != 0 {
            let pairs = [w0 as u32, (w0 >> 32) as u32, w1 as u32, (w1 >> 32) as u32];
            let mut r_b0 = [zero; 4];
            let mut r_b1 = [zero; 4];
            for lane in 0..4 {
                let p = pairs[lane];
                if p != 0 {
                    r_b0[lane] = dec16_ymm((p & 0xffff) as usize);
                    r_b1[lane] = dec16_ymm((p >> 16) as usize);
                }
            }
            let lo_base = j & mask;
            let b0 = transpose_aos_to_soa(r_b0[0], r_b0[1], r_b0[2], r_b0[3]);
            let b1 = transpose_aos_to_soa(r_b1[0], r_b1[1], r_b1[2], r_b1[3]);
            let er = load_fq4x4(rho_ptr.add(lo_base));
            let et = load_fq4x4(tau_ptr.add(lo_base));

            let b0_sq = fq4x4_square(b0, &c);
            let q0_t = fq4x4_sub(b0_sq, b0, &c);
            let diff = fq4x4_sub(b1, b0, &c);
            let d_sq = fq4x4_square(diff, &c);

            acc_l0.mac4(er, b0, &c);
            Avx2Fq4ProdAcc::mac4_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, &c);
        }
        j += 4;
    }

    while j < seg_end {
        let pair = ((*plane.get_unchecked(j >> 1) >> (32 * (j & 1))) & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
            let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
            if h0 != 0 {
                tail_l0.mac(er_l, b0);
                if h0 != 0xffff {
                    tail_q0.mac(et_l, b0.square().sub(b0));
                }
            }
            if h0 != h1 {
                tail_d2.mac(et_l, b1.sub(b0).square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX2 4-wide SoA Round-5 segment evaluator: branchless YMM nibble buckets for `L0` plus
/// 4-wide `vpmuludq` `fq4x4_square` and `Avx2Fq4ProdAcc` for `Q0/D2` (`L1/Q1` derived).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r5_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    l0r: &[Fq4; 256],
    l1r: &[Fq4; 256],
    l2r: &[Fq4; 256],
    l3r: &[Fq4; 256],
    nib5: &[[Fq4; 16]; 8],
) -> (Fq4, Fq4, Fq4) {
    let mut br0 = [[YmmBucket::ZERO; 16]; 8];
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let zero = _mm256_setzero_si256();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();

    let mut j = j_start;
    while j + 4 <= seg_end {
        let lo_base = j & mask;
        let mut r_b0 = [zero; 4];
        let mut r_b1 = [zero; 4];
        for lane in 0..4 {
            let w = *plane.get_unchecked(j + lane);
            if w != 0 {
                let u0 = w as u32;
                let u1 = (w >> 32) as u32;
                if u0 != 0 {
                    let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + lane), c.mask32);
                    let mut t = u0;
                    for k in 0..8 {
                        let n = (t & 0xf) as usize;
                        t >>= 4;
                        ymm_add_bucket(br0[k].as_mut_ptr().add(n), vr_lo, vr_hi);
                    }
                    r_b0[lane] = decode_u32_avx2_raw(
                        u0, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                    );
                }
                if u1 != 0 {
                    r_b1[lane] = decode_u32_avx2_raw(
                        u1, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                    );
                }
            }
        }
        let b0 = transpose_aos_to_soa(r_b0[0], r_b0[1], r_b0[2], r_b0[3]);
        let b1 = transpose_aos_to_soa(r_b1[0], r_b1[1], r_b1[2], r_b1[3]);
        let et = load_fq4x4(tau_ptr.add(lo_base));

        let b0_sq = fq4x4_square(b0, &c);
        let q0_t = fq4x4_sub(b0_sq, b0, &c);
        let diff = fq4x4_sub(b1, b0, &c);
        let d_sq = fq4x4_square(diff, &c);

        Avx2Fq4ProdAcc::mac4_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, &c);
        j += 4;
    }

    while j < seg_end {
        let w = *plane.get_unchecked(j);
        if w != 0 {
            let u0 = w as u32;
            let u1 = (w >> 32) as u32;
            let lo_idx = j & mask;
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if u0 == 0 {
                Fq4::ZERO
            } else {
                let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_idx), c.mask32);
                let mut t = u0;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    ymm_add_bucket(br0[k].as_mut_ptr().add(n), vr_lo, vr_hi);
                }
                ymm_to_fq4(decode_u32_avx2_raw(
                    u0, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                ))
            };
            let b1 = if u1 == 0 {
                Fq4::ZERO
            } else {
                ymm_to_fq4(decode_u32_avx2_raw(
                    u1, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                ))
            };
            if u0 != 0 && u0 != u32::MAX {
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if u0 != u1 {
                let d = b1.sub(b0);
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    let mut seg_l0 = P::default();
    for k in 0..8 {
        for n in 1..16 {
            if let Some(v) = bucket_reduce_if_nonzero(&br0[k][n]) {
                seg_l0.mac(nib5[k][n], v);
            }
        }
    }
    (
        seg_l0.reduce(),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX2 4-wide SoA Round-6 switchover segment evaluator: decodes `src` words into `dst_sl` and
/// accumulates `(seg_l0, seg_q0, seg_d2)` 4 pairs at a time (`l1`/`q1` derived).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r6_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    src: &[u64],
    dst_sl: &mut [core::mem::MaybeUninit<Fq4>],
    j_lo: usize,
    j_start: usize,
    seg_end: usize,
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    lut6: &[[Fq4; 256]; 8],
) -> (Fq4, Fq4, Fq4) {
    let sl_len = dst_sl.len();
    let mut acc_l0 = Avx2Fq4ProdAcc::new();
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut __m256i;

    let z = _mm256_setzero_si256();
    let mut j = j_start;
    while j + 4 <= seg_end && 2 * (j - j_lo) + 8 <= sl_len {
        let off = j - j_lo;
        let i0 = 2 * j;
        let dst_base = dst_ptr.add(2 * off);
        let wy0 = _mm256_loadu_si256(src.as_ptr().add(i0) as *const __m256i);
        let wy1 = _mm256_loadu_si256(src.as_ptr().add(i0 + 4) as *const __m256i);
        let any_w = _mm256_or_si256(wy0, wy1);
        if _mm256_testz_si256(any_w, any_w) != 0 {
            for zk in 0..8 {
                _mm256_storeu_si256(dst_base.add(zk), z);
            }
            j += 4;
            continue;
        }
        let w0 = decode_word_avx2_raw(*src.get_unchecked(i0), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w1 = decode_word_avx2_raw(*src.get_unchecked(i0 + 1), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w2 = decode_word_avx2_raw(*src.get_unchecked(i0 + 2), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w3 = decode_word_avx2_raw(*src.get_unchecked(i0 + 3), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w4 = decode_word_avx2_raw(*src.get_unchecked(i0 + 4), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w5 = decode_word_avx2_raw(*src.get_unchecked(i0 + 5), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w6 = decode_word_avx2_raw(*src.get_unchecked(i0 + 6), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w7 = decode_word_avx2_raw(*src.get_unchecked(i0 + 7), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);

        _mm256_storeu_si256(dst_base, w0);
        _mm256_storeu_si256(dst_base.add(1), w1);
        _mm256_storeu_si256(dst_base.add(2), w2);
        _mm256_storeu_si256(dst_base.add(3), w3);
        _mm256_storeu_si256(dst_base.add(4), w4);
        _mm256_storeu_si256(dst_base.add(5), w5);
        _mm256_storeu_si256(dst_base.add(6), w6);
        _mm256_storeu_si256(dst_base.add(7), w7);

        let b0 = transpose_aos_to_soa(w0, w2, w4, w6);
        let b1 = transpose_aos_to_soa(w1, w3, w5, w7);

        let lo_base = j & mask;
        let er = load_fq4x4(rho_ptr.add(lo_base));
        let et = load_fq4x4(tau_ptr.add(lo_base));

        let b0_sq = fq4x4_square(b0, &c);
        let q0_t = fq4x4_sub(b0_sq, b0, &c);
        let diff = fq4x4_sub(b1, b0, &c);
        let d_sq = fq4x4_square(diff, &c);

        acc_l0.mac4(er, b0, &c);
        Avx2Fq4ProdAcc::mac4_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, &c);
        j += 4;
    }

    while j < seg_end {
        let off = j - j_lo;
        let i0 = 2 * j;
        let b0 = ymm_to_fq4(decode_word_avx2_raw(
            *src.get_unchecked(i0),
            lut6,
            c.mask32,
            c.eps,
            c.p,
            c.sign,
            c.pm1_s,
        ));
        dst_sl[2 * off].write(b0);
        let b1 = if 2 * off + 1 < sl_len {
            let v = ymm_to_fq4(decode_word_avx2_raw(
                *src.get_unchecked(i0 + 1),
                lut6,
                c.mask32,
                c.eps,
                c.p,
                c.sign,
                c.pm1_s,
            ));
            dst_sl[2 * off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };
        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            if !b0.is_zero() {
                tail_l0.mac(er_l, b0);
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX2 4-wide SoA dense Round-7+ segment evaluator: folds `src` into `dst_sl` and evaluates
/// `(seg_l0, seg_q0, seg_d2)` 4 pairs (`16` source elements) at a time (`l1`/`q1` derived).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r7_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    src: &[Fq4],
    active_len: usize,
    r: Fq4,
    one_minus_r: Fq4,
    dst_sl: &mut [core::mem::MaybeUninit<Fq4>],
    j_lo: usize,
    j_start: usize,
    seg_end: usize,
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
) -> (Fq4, Fq4, Fq4) {
    let sl_len = dst_sl.len();
    let mut acc_l0 = Avx2Fq4ProdAcc::new();
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let r_const = Fq4ConstAvx2::new(r);
    let src_ptr = src.as_ptr();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

    let z = _mm256_setzero_si256();
    let mut j = j_start;
    while j + 4 <= seg_end && 2 * (j - j_lo) + 8 <= sl_len && 4 * j + 16 <= active_len {
        let off = j - j_lo;
        let s0 = 4 * j;
        let dst_base = dst_ptr.add(2 * off);
        // Load 16 source elements directly into (ev0, od0) for b0 and (ev1, od1) for b1.
        let ev0 = load_fq4x4_stride4(src_ptr.add(s0));
        let od0 = load_fq4x4_stride4(src_ptr.add(s0 + 1));
        let ev1 = load_fq4x4_stride4(src_ptr.add(s0 + 2));
        let od1 = load_fq4x4_stride4(src_ptr.add(s0 + 3));
        let any0 = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(ev0[0], ev0[1]), _mm256_or_si256(ev0[2], ev0[3])),
            _mm256_or_si256(_mm256_or_si256(od0[0], od0[1]), _mm256_or_si256(od0[2], od0[3])),
        );
        let any1 = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(ev1[0], ev1[1]), _mm256_or_si256(ev1[2], ev1[3])),
            _mm256_or_si256(_mm256_or_si256(od1[0], od1[1]), _mm256_or_si256(od1[2], od1[3])),
        );
        let any = _mm256_or_si256(any0, any1);
        if _mm256_testz_si256(any, any) != 0 {
            let z_ptr = dst_base as *mut __m256i;
            for zk in 0..8 {
                _mm256_storeu_si256(z_ptr.add(zk), z);
            }
            j += 4;
            continue;
        }
        let d0 = fq4x4_sub(od0, ev0, &c);
        let b0 = fq4x4_add(ev0, fq4x4_mul_const(d0, &r_const, &c), &c);

        let d1 = fq4x4_sub(od1, ev1, &c);
        let b1 = fq4x4_add(ev1, fq4x4_mul_const(d1, &r_const, &c), &c);

        store_fq4x4_stride2(dst_base, b0);
        store_fq4x4_stride2(dst_base.add(1), b1);

        let lo_base = j & mask;
        let er = load_fq4x4(rho_ptr.add(lo_base));
        let et = load_fq4x4(tau_ptr.add(lo_base));

        let b0_sq = fq4x4_square(b0, &c);
        let q0_t = fq4x4_sub(b0_sq, b0, &c);
        let diff = fq4x4_sub(b1, b0, &c);
        let d_sq = fq4x4_square(diff, &c);

        acc_l0.mac4(er, b0, &c);
        Avx2Fq4ProdAcc::mac4_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, &c);
        j += 4;
    }

    while j < seg_end {
        let off = j - j_lo;
        let p0 = 2 * j;
        let s0 = 2 * p0;
        let a0 = *src_ptr.add(s0);
        let b0 = if s0 + 1 < active_len {
            a0.add(r.mul((*src_ptr.add(s0 + 1)).sub(a0)))
        } else {
            a0.mul(one_minus_r)
        };
        dst_sl[2 * off].write(b0);

        let b1 = if 2 * off + 1 < sl_len {
            let s1 = s0 + 2;
            let a1 = *src_ptr.add(s1);
            let v = if s1 + 1 < active_len {
                a1.add(r.mul((*src_ptr.add(s1 + 1)).sub(a1)))
            } else {
                a1.mul(one_minus_r)
            };
            dst_sl[2 * off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };

        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            if !b0.is_zero() {
                tail_l0.mac(er_l, b0);
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// Reduce two 256-bit accumulators holding interleaved 32-bit halves
/// `[c0_lo, c0_hi, c1_lo, c1_hi]` and `[c2_lo, c2_hi, c3_lo, c3_hi]` into a canonical `Fq4`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_fq4_ymm2_avx2(lo: __m256i, hi: __m256i) -> Fq4 {
    let mut a = [0u64; 4];
    let mut b = [0u64; 4];
    _mm256_storeu_si256(a.as_mut_ptr() as *mut __m256i, lo);
    _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, hi);
    let c0 = F(reduce128_pub((a[0] as u128) + ((a[1] as u128) << 32)));
    let c1 = F(reduce128_pub((a[2] as u128) + ((a[3] as u128) << 32)));
    let c2 = F(reduce128_pub((b[0] as u128) + ((b[1] as u128) << 32)));
    let c3 = F(reduce128_pub((b[2] as u128) + ((b[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

/// Exact `u8` dot product against pre-expanded 32-bit-split `Fq4` weights (`[u64; 8]` per element),
/// avoiding per-element `vpmovzxdq` zero-extension inside hot AVX2 streaming loops.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_preexp_avx2(eq_exp: &[[u64; 8]], bytes: &[u8]) -> Fq4 {
    let n = eq_exp.len().min(bytes.len());
    debug_assert!(n <= (1 << 23));
    let ep = eq_exp.as_ptr() as *const __m256i;
    let bp = bytes.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let a_lo = _mm256_loadu_si256(ep.add(2 * s));
        let a_hi = _mm256_loadu_si256(ep.add(2 * s + 1));
        let b_lo = _mm256_loadu_si256(ep.add(2 * s + 2));
        let b_hi = _mm256_loadu_si256(ep.add(2 * s + 3));
        let c0 = _mm256_set1_epi64x(*bp.add(s) as i64);
        let c1 = _mm256_set1_epi64x(*bp.add(s + 1) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, c1));
        s += 2;
    }
    if s < n {
        let a_lo = _mm256_loadu_si256(ep.add(2 * s));
        let a_hi = _mm256_loadu_si256(ep.add(2 * s + 1));
        let c0 = _mm256_set1_epi64x(*bp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
    }
    reduce_fq4_ymm2_avx2(_mm256_add_epi64(l0, l1), _mm256_add_epi64(h0, h1))
}

/// 4-wide AVX2 box-blur streaming run accumulator over a constant-`split.hi` run of
/// `run` pair-blocks (`bconv[lo0 + t * 2 * span]` paired with 1, 2, or 3 `g_ring` rows).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_blur_run_prod_avx2(
    bconv: &[Fq4],
    lo0: usize,
    span: usize,
    ga: &[Fq4],
    gb: Option<&[Fq4]>,
    gc: Option<&[Fq4]>,
    h_base: usize,
    run: usize,
) -> [Fq4; 3] {
    let pair_span = span << 1;
    let c = Fq4x4Consts::new();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let bptr = bconv.as_ptr();
    let gap = ga.as_ptr();
    let gbp = gb.map(|s| s.as_ptr());
    let gcp = gc.map(|s| s.as_ptr());

    let mut t = 0usize;
    while t + 4 <= run {
        let lo = lo0 + t * pair_span;
        let r0 = load_fq4x4_strided(bptr.add(lo), pair_span);
        let r1 = load_fq4x4_strided(bptr.add(lo + span), pair_span);
        let r2 = fq4x4_sub(fq4x4_add(r1, r1, &c), r0, &c);

        let h = h_base + 2 * t;
        let mut g0 = load_fq4x4_strided(gap.add(h), 2);
        let mut g1 = load_fq4x4_strided(gap.add(h + 1), 2);
        if let Some(p) = gbp {
            g0 = fq4x4_add(g0, load_fq4x4_strided(p.add(h), 2), &c);
            g1 = fq4x4_add(g1, load_fq4x4_strided(p.add(h + 1), 2), &c);
        }
        if let Some(p) = gcp {
            g0 = fq4x4_add(g0, load_fq4x4_strided(p.add(h), 2), &c);
            g1 = fq4x4_add(g1, load_fq4x4_strided(p.add(h + 1), 2), &c);
        }
        let g2 = fq4x4_sub(fq4x4_add(g1, g1, &c), g0, &c);

        acc0.mac4(r0, g0, &c);
        acc1.mac4(r1, g1, &c);
        acc2.mac4(r2, g2, &c);
        t += 4;
    }

    while t < run {
        let lo = lo0 + t * pair_span;
        let r0 = *bptr.add(lo);
        let r1 = *bptr.add(lo + span);
        let r2 = r1.add(r1).sub(r0);
        let h = h_base + 2 * t;
        let mut g0 = *gap.add(h);
        let mut g1 = *gap.add(h + 1);
        if let Some(p) = gbp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        if let Some(p) = gcp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        let g2 = g1.add(g1).sub(g0);
        tail0.mac(r0, g0);
        tail1.mac(r1, g1);
        tail2.mac(r2, g2);
        t += 1;
    }

    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// 4-wide AVX2 interior run kernel for switchover round `b = 5` (or general `eval_pairs`):
/// evaluates `f0, f1` via Karatsuba-9 `fq4x4_mul_const`, optionally writes `(out0, out1)`,
/// evaluates `g0, g1` with pre-expanded `eq_r`, and accumulates `[e0, e1, e2]` in `Avx2Fq4ProdAcc`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_r5_interior_run_avx2(
    bconv: &[Fq4],
    hi_vals: &[Fq4],
    lo_starts: &[usize],
    span: usize,
    g_bytes: &[u8],
    eq_exp: &[[u64; 8]],
    mut out0: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    mut out1: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    vec_pairs: usize,
) -> [Fq4; 3] {
    let n_rows = hi_vals.len();
    debug_assert!((1..=3).contains(&n_rows));
    debug_assert_eq!(lo_starts.len(), n_rows);
    debug_assert_eq!(vec_pairs % 4, 0);

    let pair_span = span << 1;
    let c = Fq4x4Consts::new();
    let c_hi = [
        Fq4ConstAvx2::new(hi_vals[0]),
        Fq4ConstAvx2::new(hi_vals[1.min(n_rows - 1)]),
        Fq4ConstAvx2::new(hi_vals[2.min(n_rows - 1)]),
    ];

    let bptr = bconv.as_ptr();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();

    let mut t = 0usize;
    while t < vec_pairs {
        let lo0 = lo_starts[0] + t * pair_span;
        let mut f0 = fq4x4_mul_const(load_fq4x4_strided(bptr.add(lo0), pair_span), &c_hi[0], &c);
        let mut f1 =
            fq4x4_mul_const(load_fq4x4_strided(bptr.add(lo0 + span), pair_span), &c_hi[0], &c);
        for row_i in 1..n_rows {
            let lo = lo_starts[row_i] + t * pair_span;
            let p0 =
                fq4x4_mul_const(load_fq4x4_strided(bptr.add(lo), pair_span), &c_hi[row_i], &c);
            let p1 = fq4x4_mul_const(
                load_fq4x4_strided(bptr.add(lo + span), pair_span),
                &c_hi[row_i],
                &c,
            );
            f0 = fq4x4_add(f0, p0, &c);
            f1 = fq4x4_add(f1, p1, &c);
        }

        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
            store_fq4x4((s0.as_mut_ptr() as *mut Fq4).add(t), f0);
            store_fq4x4((s1.as_mut_ptr() as *mut Fq4).add(t), f1);
        }

        let mut g0_arr = [Fq4::ZERO; 4];
        let mut g1_arr = [Fq4::ZERO; 4];
        for lane in 0..4 {
            let base = (t + lane) * pair_span;
            g0_arr[lane] = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[base..base + span]);
            g1_arr[lane] = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[base + span..base + pair_span]);
        }
        let g0 = load_fq4x4(g0_arr.as_ptr());
        let g1 = load_fq4x4(g1_arr.as_ptr());
        let f2 = fq4x4_sub(fq4x4_add(f1, f1, &c), f0, &c);
        let g2 = fq4x4_sub(fq4x4_add(g1, g1, &c), g0, &c);

        acc0.mac4(f0, g0, &c);
        acc1.mac4(f1, g1, &c);
        acc2.mac4(f2, g2, &c);
        t += 4;
    }

    [acc0.reduce(), acc1.reduce(), acc2.reduce()]
}

/// Exact AVX2 Round-0 box-blur pair-dot over `npairs` column-sum pairs `(col[2t], col[2t+1])`
/// using precomputed canonical `blur_sum[t] = blur_lo[2t] + blur_lo[2t+1]` (`6` `vpmuludq` per
/// pair = 2x fewer than `dot_u16x3_avx2`, working set `<= 384 KiB` in L2).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_r0_blur_pairs_avx2(
    blur_lo: &[Fq4],
    blur_sum: &[Fq4],
    col: &[u16],
) -> [Fq4; 3] {
    let npairs = (blur_lo.len() / 2).min(blur_sum.len()).min(col.len() / 2);
    if npairs > (1 << 16) {
        let mid_p = npairs / 2;
        let mid = 2 * mid_p;
        let a = sc1_r0_blur_pairs_avx2(&blur_lo[..mid], &blur_sum[..mid_p], &col[..mid]);
        let b = sc1_r0_blur_pairs_avx2(
            &blur_lo[mid..2 * npairs],
            &blur_sum[mid_p..npairs],
            &col[mid..2 * npairs],
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }
    let bp = blur_lo.as_ptr() as *const __m128i;
    let sp = blur_sum.as_ptr() as *const __m128i;
    let cp = col.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut ls, mut hs) = (z, z, z, z, z, z);
    for t in 0..npairs {
        let c0 = *cp.add(2 * t) as i64;
        let c1 = *cp.add(2 * t + 1) as i64;
        let vc0 = _mm256_set1_epi64x(c0);
        let vc1 = _mm256_set1_epi64x(c1);
        let vcs = _mm256_set1_epi64x(c0 + c1);

        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t + 1)));
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, vc0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, vc0));

        let b_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t + 2)));
        let b_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t + 3)));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, vc1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, vc1));

        let s_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(sp.add(2 * t)));
        let s_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(sp.add(2 * t + 1)));
        ls = _mm256_add_epi64(ls, _mm256_mul_epu32(s_lo, vcs));
        hs = _mm256_add_epi64(hs, _mm256_mul_epu32(s_hi, vcs));
    }
    [
        reduce_fq4_ymm2_avx2(l0, h0),
        reduce_fq4_ymm2_avx2(l1, h1),
        reduce_fq4_ymm2_avx2(ls, hs),
    ]
}

/// Reduce split low/high 32-bit half accumulators `[c0, c1, c2, c3]` into a canonical `Fq4`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_split4_ymm(lo: __m256i, hi: __m256i) -> Fq4 {
    let mut a = [0u64; 4];
    let mut b = [0u64; 4];
    _mm256_storeu_si256(a.as_mut_ptr() as *mut __m256i, lo);
    _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, hi);
    let c0 = F(reduce128_pub((a[0] as u128) + ((b[0] as u128) << 32)));
    let c1 = F(reduce128_pub((a[1] as u128) + ((b[1] as u128) << 32)));
    let c2 = F(reduce128_pub((a[2] as u128) + ((b[2] as u128) << 32)));
    let c3 = F(reduce128_pub((a[3] as u128) + ((b[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

/// Simultaneous AVX2 `u8` dot products `(sum qs[s] * bl[s], sum qs[s] * bh[s])` over `f.len()`
/// rings (`32` samples per ring, `bl, bh < 128`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_limb_dots_avx2(qs: &[Fq4], f: &[[u8; 64]]) -> (Fq4, Fq4) {
    const CHUNK_RINGS: usize = 8192;
    let n_rings = f.len().min(qs.len() / 32);
    let mut tot_l = Fq4::ZERO;
    let mut tot_h = Fq4::ZERO;
    let mut r0 = 0usize;
    while r0 < n_rings {
        let r1 = (r0 + CHUNK_RINGS).min(n_rings);
        let z = _mm256_setzero_si256();
        let (mut ll, mut lh, mut hl, mut hh) = (z, z, z, z);
        for ring in r0..r1 {
            let qp = qs.as_ptr().add(ring * 32) as *const __m256i;
            let fp = f.get_unchecked(ring).as_ptr();
            for j in 0..32 {
                let v = _mm256_loadu_si256(qp.add(j));
                let vh = _mm256_srli_epi64::<32>(v);
                let vbl = _mm256_set1_epi64x(*fp.add(2 * j) as i64);
                let vbh = _mm256_set1_epi64x(*fp.add(2 * j + 1) as i64);
                ll = _mm256_add_epi64(ll, _mm256_mul_epu32(v, vbl));
                lh = _mm256_add_epi64(lh, _mm256_mul_epu32(vh, vbl));
                hl = _mm256_add_epi64(hl, _mm256_mul_epu32(v, vbh));
                hh = _mm256_add_epi64(hh, _mm256_mul_epu32(vh, vbh));
            }
        }
        tot_l = tot_l.add(reduce_split4_ymm(ll, lh));
        tot_h = tot_h.add(reduce_split4_ymm(hl, hh));
        r0 = r1;
    }
    (tot_l, tot_h)
}

/// 4-wide AVX2 linear interpolation `dst[k] = src[2*k] + r * (src[2*k + 1] - src[2*k])`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_fold_pairs_avx2(src: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    let n = dst.len().min(src.len() / 2);
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= n {
        let p = sp.add(2 * k) as *const __m256i;
        let ev = transpose_aos_to_soa(
            _mm256_loadu_si256(p),
            _mm256_loadu_si256(p.add(2)),
            _mm256_loadu_si256(p.add(4)),
            _mm256_loadu_si256(p.add(6)),
        );
        let od = transpose_aos_to_soa(
            _mm256_loadu_si256(p.add(1)),
            _mm256_loadu_si256(p.add(3)),
            _mm256_loadu_si256(p.add(5)),
            _mm256_loadu_si256(p.add(7)),
        );
        let d = fq4x4_sub(od, ev, &c);
        store_fq4x4(dp.add(k), fq4x4_add(ev, fq4x4_mul_const(d, &rc, &c), &c));
        k += 4;
    }
    while k < n {
        let a = *sp.add(2 * k);
        let b = *sp.add(2 * k + 1);
        *dp.add(k) = a.add(r.mul(b.sub(a)));
        k += 1;
    }
}

/// 4-wide AVX2 constant scaling `dst[k] = s * src[k]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_scale_slice_avx2(src: &[Fq4], dst: &mut [Fq4], s: Fq4) {
    let n = dst.len().min(src.len());
    let c = Fq4x4Consts::new();
    let sc = Fq4ConstAvx2::new(s);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= n {
        let v = load_fq4x4(sp.add(k));
        store_fq4x4(dp.add(k), fq4x4_mul_const(v, &sc, &c));
        k += 4;
    }
    while k < n {
        *dp.add(k) = s.mul(*sp.add(k));
        k += 1;
    }
}

/// 4-wide AVX2 degree-2 round polynomial `[sum q0*b0, sum q1*b1, sum (2*q1-q0)*(2*b1-b0)]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_eval_pairs_avx2(q: &[Fq4], b: &[Fq4]) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let npairs = q.len().min(b.len()) / 2;
    let c = Fq4x4Consts::new();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail1 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let qp = q.as_ptr();
    let bp = b.as_ptr();
    let mut u = 0usize;
    while u + 4 <= npairs {
        let qv = qp.add(2 * u) as *const __m256i;
        let q0 = transpose_aos_to_soa(
            _mm256_loadu_si256(qv),
            _mm256_loadu_si256(qv.add(2)),
            _mm256_loadu_si256(qv.add(4)),
            _mm256_loadu_si256(qv.add(6)),
        );
        let q1 = transpose_aos_to_soa(
            _mm256_loadu_si256(qv.add(1)),
            _mm256_loadu_si256(qv.add(3)),
            _mm256_loadu_si256(qv.add(5)),
            _mm256_loadu_si256(qv.add(7)),
        );
        let bv = bp.add(2 * u) as *const __m256i;
        let b0 = transpose_aos_to_soa(
            _mm256_loadu_si256(bv),
            _mm256_loadu_si256(bv.add(2)),
            _mm256_loadu_si256(bv.add(4)),
            _mm256_loadu_si256(bv.add(6)),
        );
        let b1 = transpose_aos_to_soa(
            _mm256_loadu_si256(bv.add(1)),
            _mm256_loadu_si256(bv.add(3)),
            _mm256_loadu_si256(bv.add(5)),
            _mm256_loadu_si256(bv.add(7)),
        );
        let q2 = fq4x4_sub(fq4x4_add(q1, q1, &c), q0, &c);
        let b2 = fq4x4_sub(fq4x4_add(b1, b1, &c), b0, &c);
        acc0.mac4(q0, b0, &c);
        acc1.mac4(q1, b1, &c);
        acc2.mac4(q2, b2, &c);
        u += 4;
    }
    while u < npairs {
        let q0 = *qp.add(2 * u);
        let q1 = *qp.add(2 * u + 1);
        let b0 = *bp.add(2 * u);
        let b1 = *bp.add(2 * u + 1);
        tail0.mac(q0, b0);
        tail1.mac(q1, b1);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        u += 1;
    }
    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// 4-wide AVX2 `[g(0), g(2)]` pair evaluation (skips `g(1)` via the known-sum identity, saving
/// 33% of `Fq4` product MACs).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_eval_pairs_02_avx2(q: &[Fq4], b: &[Fq4]) -> [Fq4; 2] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let npairs = q.len().min(b.len()) / 2;
    let c = Fq4x4Consts::new();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let qp = q.as_ptr();
    let bp = b.as_ptr();
    let mut u = 0usize;
    while u + 4 <= npairs {
        let qv = qp.add(2 * u) as *const __m256i;
        let q0 = transpose_aos_to_soa(
            _mm256_loadu_si256(qv),
            _mm256_loadu_si256(qv.add(2)),
            _mm256_loadu_si256(qv.add(4)),
            _mm256_loadu_si256(qv.add(6)),
        );
        let q1 = transpose_aos_to_soa(
            _mm256_loadu_si256(qv.add(1)),
            _mm256_loadu_si256(qv.add(3)),
            _mm256_loadu_si256(qv.add(5)),
            _mm256_loadu_si256(qv.add(7)),
        );
        let bv = bp.add(2 * u) as *const __m256i;
        let b0 = transpose_aos_to_soa(
            _mm256_loadu_si256(bv),
            _mm256_loadu_si256(bv.add(2)),
            _mm256_loadu_si256(bv.add(4)),
            _mm256_loadu_si256(bv.add(6)),
        );
        let b1 = transpose_aos_to_soa(
            _mm256_loadu_si256(bv.add(1)),
            _mm256_loadu_si256(bv.add(3)),
            _mm256_loadu_si256(bv.add(5)),
            _mm256_loadu_si256(bv.add(7)),
        );
        let q2 = fq4x4_sub(fq4x4_add(q1, q1, &c), q0, &c);
        let b2 = fq4x4_sub(fq4x4_add(b1, b1, &c), b0, &c);
        acc0.mac4(q0, b0, &c);
        acc2.mac4(q2, b2, &c);
        u += 4;
    }
    while u < npairs {
        let q0 = *qp.add(2 * u);
        let q1 = *qp.add(2 * u + 1);
        let b0 = *bp.add(2 * u);
        let b1 = *bp.add(2 * u + 1);
        tail0.mac(q0, b0);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        u += 1;
    }
    [acc0.reduce().add(tail0.reduce()), acc2.reduce().add(tail2.reduce())]
}

/// Fused 4-wide AVX2 dense bind-and-evaluate for `SC1` computing only `[g(0), g(2)]` (skips
/// `g(1)` via the known-sum identity, saving 33% of evaluation product MACs).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_eval_dense_02_avx2(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 2] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let pairs = active_len.div_ceil(2);
    let dst_len = q_dst.len().min(b_dst.len());
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let qsp = q_src.as_ptr();
    let bsp = b_src.as_ptr();
    let qdp = q_dst.as_mut_ptr();
    let bdp = b_dst.as_mut_ptr();

    let mut j = j_lo;
    while j + 4 <= j_hi && 4 * j + 16 <= active_len && 2 * (j - j_lo) + 8 <= dst_len {
        let off = 2 * (j - j_lo);
        let s0 = 4 * j;

        let qev0 = load_fq4x4_stride4(qsp.add(s0));
        let qod0 = load_fq4x4_stride4(qsp.add(s0 + 1));
        let q0 = fq4x4_add(qev0, fq4x4_mul_const(fq4x4_sub(qod0, qev0, &c), &rc, &c), &c);
        let qev1 = load_fq4x4_stride4(qsp.add(s0 + 2));
        let qod1 = load_fq4x4_stride4(qsp.add(s0 + 3));
        let q1 = fq4x4_add(qev1, fq4x4_mul_const(fq4x4_sub(qod1, qev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(qdp.add(off), q0);
        store_fq4x4_stride2(qdp.add(off + 1), q1);

        let bev0 = load_fq4x4_stride4(bsp.add(s0));
        let bod0 = load_fq4x4_stride4(bsp.add(s0 + 1));
        let b0 = fq4x4_add(bev0, fq4x4_mul_const(fq4x4_sub(bod0, bev0, &c), &rc, &c), &c);
        let bev1 = load_fq4x4_stride4(bsp.add(s0 + 2));
        let bod1 = load_fq4x4_stride4(bsp.add(s0 + 3));
        let b1 = fq4x4_add(bev1, fq4x4_mul_const(fq4x4_sub(bod1, bev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(bdp.add(off), b0);
        store_fq4x4_stride2(bdp.add(off + 1), b1);

        let q2 = fq4x4_sub(fq4x4_add(q1, q1, &c), q0, &c);
        let b2 = fq4x4_sub(fq4x4_add(b1, b1, &c), b0, &c);
        acc0.mac4(q0, b0, &c);
        acc2.mac4(q2, b2, &c);
        j += 4;
    }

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
    while j < j_hi {
        let off = 2 * (j - j_lo);
        let p0 = 2 * j;
        let q0 = fold_one(q_src, p0);
        let b0 = fold_one(b_src, p0);
        if off < dst_len {
            *qdp.add(off) = q0;
            *bdp.add(off) = b0;
        }
        let (q1, b1) = if p0 + 1 < pairs {
            (fold_one(q_src, p0 + 1), fold_one(b_src, p0 + 1))
        } else {
            (Fq4::ZERO, Fq4::ZERO)
        };
        if off + 1 < dst_len {
            *qdp.add(off + 1) = q1;
            *bdp.add(off + 1) = b1;
        }
        tail0.mac(q0, b0);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        j += 1;
    }
    [acc0.reduce().add(tail0.reduce()), acc2.reduce().add(tail2.reduce())]
}

/// 4-wide AVX2 cubic dense sum-check evaluation for segmented norm at `t in {0, 2, 3}`:
/// `sum_{i in lo..hi} y(t) * (a(t) * y(t) + b(t))`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn segnorm_dense_eval_023_avx2(
    y_tab: &[Fq4],
    a_tab: &[Fq4],
    b_tab: &[Fq4],
    lo: usize,
    hi: usize,
) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let c = Fq4x4Consts::new();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut acc3 = Avx2Fq4ProdAcc::new();
    let mut tail = [Fq4KaraProdAcc::default(); 3];

    let yp = y_tab.as_ptr();
    let ap = a_tab.as_ptr();
    let bp = b_tab.as_ptr();
    let mut i = lo;
    while i + 4 <= hi {
        let yv = yp.add(2 * i) as *const __m256i;
        let y0 = transpose_aos_to_soa(
            _mm256_loadu_si256(yv),
            _mm256_loadu_si256(yv.add(2)),
            _mm256_loadu_si256(yv.add(4)),
            _mm256_loadu_si256(yv.add(6)),
        );
        let y1 = transpose_aos_to_soa(
            _mm256_loadu_si256(yv.add(1)),
            _mm256_loadu_si256(yv.add(3)),
            _mm256_loadu_si256(yv.add(5)),
            _mm256_loadu_si256(yv.add(7)),
        );
        let av = ap.add(2 * i) as *const __m256i;
        let a0 = transpose_aos_to_soa(
            _mm256_loadu_si256(av),
            _mm256_loadu_si256(av.add(2)),
            _mm256_loadu_si256(av.add(4)),
            _mm256_loadu_si256(av.add(6)),
        );
        let a1 = transpose_aos_to_soa(
            _mm256_loadu_si256(av.add(1)),
            _mm256_loadu_si256(av.add(3)),
            _mm256_loadu_si256(av.add(5)),
            _mm256_loadu_si256(av.add(7)),
        );
        let bv = bp.add(2 * i) as *const __m256i;
        let b0 = transpose_aos_to_soa(
            _mm256_loadu_si256(bv),
            _mm256_loadu_si256(bv.add(2)),
            _mm256_loadu_si256(bv.add(4)),
            _mm256_loadu_si256(bv.add(6)),
        );
        let b1 = transpose_aos_to_soa(
            _mm256_loadu_si256(bv.add(1)),
            _mm256_loadu_si256(bv.add(3)),
            _mm256_loadu_si256(bv.add(5)),
            _mm256_loadu_si256(bv.add(7)),
        );

        let ky0 = Kara9Vec::new(y0, &c);
        let ka0 = Kara9Vec::new(a0, &c);
        let r0 = fq4x4_add(fq4x4_mul_kara(&ka0, &ky0, &c), b0, &c);
        acc0.mac4_kara(&ky0, &Kara9Vec::new(r0, &c), c.mask32);

        let dy = fq4x4_sub(y1, y0, &c);
        let da = fq4x4_sub(a1, a0, &c);
        let db = fq4x4_sub(b1, b0, &c);

        let y2 = fq4x4_add(y1, dy, &c);
        let a2 = fq4x4_add(a1, da, &c);
        let b2 = fq4x4_add(b1, db, &c);
        let ky2 = Kara9Vec::new(y2, &c);
        let ka2 = Kara9Vec::new(a2, &c);
        let r2 = fq4x4_add(fq4x4_mul_kara(&ka2, &ky2, &c), b2, &c);
        acc2.mac4_kara(&ky2, &Kara9Vec::new(r2, &c), c.mask32);

        let y3 = fq4x4_add(y2, dy, &c);
        let a3 = fq4x4_add(a2, da, &c);
        let b3 = fq4x4_add(b2, db, &c);
        let ky3 = Kara9Vec::new(y3, &c);
        let ka3 = Kara9Vec::new(a3, &c);
        let r3 = fq4x4_add(fq4x4_mul_kara(&ka3, &ky3, &c), b3, &c);
        acc3.mac4_kara(&ky3, &Kara9Vec::new(r3, &c), c.mask32);

        i += 4;
    }
    while i < hi {
        let (y0, y1) = (*yp.add(2 * i), *yp.add(2 * i + 1));
        let (a0, a1) = (*ap.add(2 * i), *ap.add(2 * i + 1));
        let (b0, b1) = (*bp.add(2 * i), *bp.add(2 * i + 1));
        let (dy, da, db) = (y1.sub(y0), a1.sub(a0), b1.sub(b0));
        if !y0.is_zero() {
            tail[0].mac(y0, a0.mul(y0).add(b0));
        }
        let (y2, a2, b2) = (y1.add(dy), a1.add(da), b1.add(db));
        if !y2.is_zero() {
            tail[1].mac(y2, a2.mul(y2).add(b2));
        }
        let (y3, a3, b3) = (y2.add(dy), a2.add(da), b2.add(db));
        if !y3.is_zero() {
            tail[2].mac(y3, a3.mul(y3).add(b3));
        }
        i += 1;
    }
    [
        acc0.reduce().add(tail[0].reduce()),
        acc2.reduce().add(tail[1].reduce()),
        acc3.reduce().add(tail[2].reduce()),
    ]
}

/// Fused 4-wide AVX2 fold-and-evaluate for segmented norm dense rounds at `t in {0, 2, 3}`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn segnorm_dense_fold_eval_023_avx2(
    oy: &[Fq4],
    oa: &[Fq4],
    ob: &[Fq4],
    r: Fq4,
    dy_out: &mut [Fq4],
    da_out: &mut [Fq4],
    db_out: &mut [Fq4],
    pair_lo: usize,
) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let npairs = dy_out.len() / 2;
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut acc3 = Avx2Fq4ProdAcc::new();
    let mut tail = [Fq4KaraProdAcc::default(); 3];

    let ysp = oy.as_ptr();
    let asp = oa.as_ptr();
    let bsp = ob.as_ptr();
    let ydp = dy_out.as_mut_ptr();
    let adp = da_out.as_mut_ptr();
    let bdp = db_out.as_mut_ptr();

    let mut k = 0usize;
    while k + 4 <= npairs {
        let s0 = 4 * (pair_lo + k);
        let off = 2 * k;

        let yev0 = load_fq4x4_stride4(ysp.add(s0));
        let yod0 = load_fq4x4_stride4(ysp.add(s0 + 1));
        let y0 = fq4x4_add(yev0, fq4x4_mul_const(fq4x4_sub(yod0, yev0, &c), &rc, &c), &c);
        let yev1 = load_fq4x4_stride4(ysp.add(s0 + 2));
        let yod1 = load_fq4x4_stride4(ysp.add(s0 + 3));
        let y1 = fq4x4_add(yev1, fq4x4_mul_const(fq4x4_sub(yod1, yev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(ydp.add(off), y0);
        store_fq4x4_stride2(ydp.add(off + 1), y1);

        let aev0 = load_fq4x4_stride4(asp.add(s0));
        let aod0 = load_fq4x4_stride4(asp.add(s0 + 1));
        let a0 = fq4x4_add(aev0, fq4x4_mul_const(fq4x4_sub(aod0, aev0, &c), &rc, &c), &c);
        let aev1 = load_fq4x4_stride4(asp.add(s0 + 2));
        let aod1 = load_fq4x4_stride4(asp.add(s0 + 3));
        let a1 = fq4x4_add(aev1, fq4x4_mul_const(fq4x4_sub(aod1, aev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(adp.add(off), a0);
        store_fq4x4_stride2(adp.add(off + 1), a1);

        let bev0 = load_fq4x4_stride4(bsp.add(s0));
        let bod0 = load_fq4x4_stride4(bsp.add(s0 + 1));
        let b0 = fq4x4_add(bev0, fq4x4_mul_const(fq4x4_sub(bod0, bev0, &c), &rc, &c), &c);
        let bev1 = load_fq4x4_stride4(bsp.add(s0 + 2));
        let bod1 = load_fq4x4_stride4(bsp.add(s0 + 3));
        let b1 = fq4x4_add(bev1, fq4x4_mul_const(fq4x4_sub(bod1, bev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(bdp.add(off), b0);
        store_fq4x4_stride2(bdp.add(off + 1), b1);

        let ky0 = Kara9Vec::new(y0, &c);
        let ka0 = Kara9Vec::new(a0, &c);
        let r0 = fq4x4_add(fq4x4_mul_kara(&ka0, &ky0, &c), b0, &c);
        acc0.mac4_kara(&ky0, &Kara9Vec::new(r0, &c), c.mask32);

        let dy = fq4x4_sub(y1, y0, &c);
        let da = fq4x4_sub(a1, a0, &c);
        let db = fq4x4_sub(b1, b0, &c);

        let y2 = fq4x4_add(y1, dy, &c);
        let a2 = fq4x4_add(a1, da, &c);
        let b2 = fq4x4_add(b1, db, &c);
        let ky2 = Kara9Vec::new(y2, &c);
        let ka2 = Kara9Vec::new(a2, &c);
        let r2 = fq4x4_add(fq4x4_mul_kara(&ka2, &ky2, &c), b2, &c);
        acc2.mac4_kara(&ky2, &Kara9Vec::new(r2, &c), c.mask32);

        let y3 = fq4x4_add(y2, dy, &c);
        let a3 = fq4x4_add(a2, da, &c);
        let b3 = fq4x4_add(b2, db, &c);
        let ky3 = Kara9Vec::new(y3, &c);
        let ka3 = Kara9Vec::new(a3, &c);
        let r3 = fq4x4_add(fq4x4_mul_kara(&ka3, &ky3, &c), b3, &c);
        acc3.mac4_kara(&ky3, &Kara9Vec::new(r3, &c), c.mask32);

        k += 4;
    }
    let fold2 = |v: &[Fq4], j: usize| {
        let (x0, x1) = (v[2 * j], v[2 * j + 1]);
        if x0 == x1 { x0 } else { x0.add(r.mul(x1.sub(x0))) }
    };
    while k < npairs {
        let i = pair_lo + k;
        let y0 = fold2(oy, 2 * i);
        let y1 = fold2(oy, 2 * i + 1);
        let a0 = fold2(oa, 2 * i);
        let a1 = fold2(oa, 2 * i + 1);
        let b0 = fold2(ob, 2 * i);
        let b1 = fold2(ob, 2 * i + 1);
        *ydp.add(2 * k) = y0;
        *ydp.add(2 * k + 1) = y1;
        *adp.add(2 * k) = a0;
        *adp.add(2 * k + 1) = a1;
        *bdp.add(2 * k) = b0;
        *bdp.add(2 * k + 1) = b1;
        let (dy, da, db) = (y1.sub(y0), a1.sub(a0), b1.sub(b0));
        if !y0.is_zero() {
            tail[0].mac(y0, a0.mul(y0).add(b0));
        }
        let (y2, a2, b2) = (y1.add(dy), a1.add(da), b1.add(db));
        if !y2.is_zero() {
            tail[1].mac(y2, a2.mul(y2).add(b2));
        }
        let (y3, a3, b3) = (y2.add(dy), a2.add(da), b2.add(db));
        if !y3.is_zero() {
            tail[2].mac(y3, a3.mul(y3).add(b3));
        }
        k += 1;
    }
    [
        acc0.reduce().add(tail[0].reduce()),
        acc2.reduce().add(tail[1].reduce()),
        acc3.reduce().add(tail[2].reduce()),
    ]
}

/// Fused 4-wide AVX2 dense bind-and-evaluate for `SC1`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_eval_dense_avx2(
    q_src: &[Fq4],
    b_src: &[Fq4],
    active_len: usize,
    r: Fq4,
    q_dst: &mut [Fq4],
    b_dst: &mut [Fq4],
    j_lo: usize,
    j_hi: usize,
) -> [Fq4; 3] {
    use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
    let pairs = active_len.div_ceil(2);
    let dst_len = q_dst.len().min(b_dst.len());
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = Fq4KaraProdAcc::default();
    let mut tail1 = Fq4KaraProdAcc::default();
    let mut tail2 = Fq4KaraProdAcc::default();

    let qsp = q_src.as_ptr();
    let bsp = b_src.as_ptr();
    let qdp = q_dst.as_mut_ptr();
    let bdp = b_dst.as_mut_ptr();

    let mut j = j_lo;
    while j + 4 <= j_hi && 4 * j + 16 <= active_len && 2 * (j - j_lo) + 8 <= dst_len {
        let off = 2 * (j - j_lo);
        let s0 = 4 * j;

        let qev0 = load_fq4x4_stride4(qsp.add(s0));
        let qod0 = load_fq4x4_stride4(qsp.add(s0 + 1));
        let q0 = fq4x4_add(qev0, fq4x4_mul_const(fq4x4_sub(qod0, qev0, &c), &rc, &c), &c);
        let qev1 = load_fq4x4_stride4(qsp.add(s0 + 2));
        let qod1 = load_fq4x4_stride4(qsp.add(s0 + 3));
        let q1 = fq4x4_add(qev1, fq4x4_mul_const(fq4x4_sub(qod1, qev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(qdp.add(off), q0);
        store_fq4x4_stride2(qdp.add(off + 1), q1);

        let bev0 = load_fq4x4_stride4(bsp.add(s0));
        let bod0 = load_fq4x4_stride4(bsp.add(s0 + 1));
        let b0 = fq4x4_add(bev0, fq4x4_mul_const(fq4x4_sub(bod0, bev0, &c), &rc, &c), &c);
        let bev1 = load_fq4x4_stride4(bsp.add(s0 + 2));
        let bod1 = load_fq4x4_stride4(bsp.add(s0 + 3));
        let b1 = fq4x4_add(bev1, fq4x4_mul_const(fq4x4_sub(bod1, bev1, &c), &rc, &c), &c);
        store_fq4x4_stride2(bdp.add(off), b0);
        store_fq4x4_stride2(bdp.add(off + 1), b1);

        let q2 = fq4x4_sub(fq4x4_add(q1, q1, &c), q0, &c);
        let b2 = fq4x4_sub(fq4x4_add(b1, b1, &c), b0, &c);
        acc0.mac4(q0, b0, &c);
        acc1.mac4(q1, b1, &c);
        acc2.mac4(q2, b2, &c);
        j += 4;
    }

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
    while j < j_hi {
        let off = 2 * (j - j_lo);
        let p0 = 2 * j;
        let q0 = fold_one(q_src, p0);
        let b0 = fold_one(b_src, p0);
        if off < dst_len {
            *qdp.add(off) = q0;
            *bdp.add(off) = b0;
        }
        let (q1, b1) = if p0 + 1 < pairs {
            (fold_one(q_src, p0 + 1), fold_one(b_src, p0 + 1))
        } else {
            (Fq4::ZERO, Fq4::ZERO)
        };
        if off + 1 < dst_len {
            *qdp.add(off + 1) = q1;
            *bdp.add(off + 1) = b1;
        }
        tail0.mac(q0, b0);
        tail1.mac(q1, b1);
        tail2.mac(q1.add(q1).sub(q0), b1.add(b1).sub(b0));
        j += 1;
    }
    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// Fast AVX2 8-byte LUT word decoder for Round 6/7 switchover.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn decode_word_avx2(w: u64, lut6: &[[Fq4; 256]; 8]) -> Fq4 {
    if w == 0 {
        return Fq4::ZERO;
    }
    let c = Fq4x4Consts::new();
    ymm_to_fq4(decode_word_avx2_raw(w, lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_word_pair_avx2_raw(
    w0: u64,
    w1: u64,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
    c: &Fq4x4Consts,
) -> __m256i {
    if (w0 | w1) == 0 {
        return _mm256_setzero_si256();
    }
    if w1 == 0 {
        return decode_word_avx2_raw(w0, dtab0, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
    }
    if w0 == 0 {
        return decode_word_avx2_raw(w1, dtab1, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
    }
    let (mut lo, mut hi) = ymm_from_fq4(&dtab0[0][(w0 & 0xff) as usize], c.mask32);
    let (l1, h1) = ymm_from_fq4(&dtab1[0][(w1 & 0xff) as usize], c.mask32);
    lo = _mm256_add_epi64(lo, l1);
    hi = _mm256_add_epi64(hi, h1);
    for pos in 1..8 {
        let (xl, xh) = ymm_from_fq4(&dtab0[pos][((w0 >> (8 * pos)) & 0xff) as usize], c.mask32);
        let (yl, yh) = ymm_from_fq4(&dtab1[pos][((w1 >> (8 * pos)) & 0xff) as usize], c.mask32);
        lo = _mm256_add_epi64(lo, _mm256_add_epi64(xl, yl));
        hi = _mm256_add_epi64(hi, _mm256_add_epi64(xh, yh));
    }
    ymm_reduce_small_sum(lo, hi, c.mask32, c.eps, c.p, c.sign, c.pm1_s)
}

/// Decode `(1 - r) * word(w0) + r * word(w1)` from pre-scaled 8-byte LUTs `(dtab0, dtab1)` with
/// a single vectorized reduction and zero field multiplications.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn decode_word_pair_avx2(
    w0: u64,
    w1: u64,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
) -> Fq4 {
    if (w0 | w1) == 0 {
        return Fq4::ZERO;
    }
    let c = Fq4x4Consts::new();
    ymm_to_fq4(decode_word_pair_avx2_raw(w0, w1, dtab0, dtab1, &c))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn gather_bytes4(tbl: &[Fq4], bytes: *const u8, pos: usize) -> Fq4x4 {
    let p0 = tbl.as_ptr().add(*bytes.add(pos) as usize) as *const __m256i;
    let p1 = tbl.as_ptr().add(*bytes.add(8 + pos) as usize) as *const __m256i;
    let p2 = tbl.as_ptr().add(*bytes.add(16 + pos) as usize) as *const __m256i;
    let p3 = tbl.as_ptr().add(*bytes.add(24 + pos) as usize) as *const __m256i;
    transpose_aos_to_soa(
        _mm256_loadu_si256(p0),
        _mm256_loadu_si256(p1),
        _mm256_loadu_si256(p2),
        _mm256_loadu_si256(p3),
    )
}

/// Gather and sum `N` byte-LUT entries per lane in AoS split-32 form, reducing once per lane and
/// performing a single 4x4 AoS-to-SoA transpose (instead of `N` transposes and `N-1` modular adds).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn gather_sum_bytes4<const N: usize>(
    tbls: &[&[Fq4]],
    bytes: *const u8,
    pos: &[usize; N],
    c: &Fq4x4Consts,
) -> Fq4x4 {
    if N <= 2 {
        let mut v = gather_bytes4(tbls[0], bytes, pos[0]);
        for j in 1..N {
            v = fq4x4_add(v, gather_bytes4(tbls[j], bytes, pos[j]), c);
        }
        return v;
    }
    let mut v = [_mm256_setzero_si256(); 4];
    for (k, dst) in v.iter_mut().enumerate() {
        let bptr = bytes.add(8 * k);
        let (mut lo, mut hi) =
            ymm_from_fq4(tbls[0].as_ptr().add(*bptr.add(pos[0]) as usize), c.mask32);
        for j in 1..N {
            let (jl, jh) =
                ymm_from_fq4(tbls[j].as_ptr().add(*bptr.add(pos[j]) as usize), c.mask32);
            lo = _mm256_add_epi64(lo, jl);
            hi = _mm256_add_epi64(hi, jh);
        }
        *dst = ymm_reduce_small_sum(lo, hi, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
    }
    transpose_aos_to_soa(v[0], v[1], v[2], v[3])
}

/// Vectorized AVX2 byte histogram chunk for `fw_hist` in block-weighted `SC2`: accumulates
/// booleanity (`eth`) and 2-class linear (`er`) weights into 64-byte aligned `YmmBucket`s via
/// two `vpaddq` per non-zero byte, returning canonical reduced `[Fq4]` tables (`2048` + `4096`).
#[target_feature(enable = "avx2,bmi2,adx")]
pub(crate) unsafe fn fw_hist_chunk_avx2(
    pl: &[u64],
    eth: &[Fq4],
    er: &[Fq4],
    lo: usize,
    hi: usize,
) -> (Vec<Fq4>, Vec<Fq4>) {
    const NBYTE: usize = 8 * 256;
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let mut hb = vec![YmmBucket::ZERO; NBYTE];
    let mut ha = vec![YmmBucket::ZERO; 2 * NBYTE];
    let hb_ptr = hb.as_mut_ptr();
    let ha_ptr = ha.as_mut_ptr();
    let pl_ptr = pl.as_ptr();
    let eth_ptr = eth.as_ptr();
    let er_ptr = er.as_ptr();

    let mut rem6 = lo % 6;
    for blk in lo..hi {
        let cls = usize::from(rem6 >= 4);
        rem6 += 1;
        if rem6 == 6 {
            rem6 = 0;
        }
        let w = *pl_ptr.add(blk);
        if w == 0 {
            continue;
        }
        let (ew_lo, ew_hi) = ymm_from_fq4(eth_ptr.add(blk), mask32);
        let (rw_lo, rw_hi) = ymm_from_fq4(er_ptr.add(blk), mask32);
        let ha_c = ha_ptr.add(cls * NBYTE);
        for pos in 0..8 {
            let b = ((w >> (8 * pos)) & 0xff) as usize;
            if b != 0 {
                let i = pos * 256 + b;
                ymm_add_bucket(hb_ptr.add(i), ew_lo, ew_hi);
                ymm_add_bucket(ha_c.add(i), rw_lo, rw_hi);
            }
        }
    }

    let mut out_hb = vec![Fq4::ZERO; NBYTE];
    let mut out_ha = vec![Fq4::ZERO; 2 * NBYTE];
    for i in 0..NBYTE {
        if i & 0xff == 0 {
            continue;
        }
        let p = hb_ptr.add(i) as *const __m256i;
        let (l, h) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
        if !ymm_pair_is_zero(l, h) {
            out_hb[i] = ymm_reduce_fq4(l, h);
        }
        for ch in 0..2 {
            let idx = ch * NBYTE + i;
            let pa = ha_ptr.add(idx) as *const __m256i;
            let (la, ha_v) = (_mm256_load_si256(pa), _mm256_load_si256(pa.add(1)));
            if !ymm_pair_is_zero(la, ha_v) {
                out_ha[idx] = ymm_reduce_fq4(la, ha_v);
            }
        }
    }
    (out_hb, out_ha)
}

/// L1D-resident nibble-pair bucketed Round-3 cross-sum kernel for x86 AVX2 / AVX-512.
///
/// Accumulates `et[blk]` into `ll[120]`, `hh[120]`, `lh[256]` (`31.7 KiB` total `YmmBucket`s)
/// over L2-resident `16,384`-block tiles, eliminating all `Fq4` multiplications from the inner
/// block loop and removing per-plane `v3s` byte tables.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r3_cross_sums_bucket_avx2(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    beta_pows: &[Fq4],
    prod_ll: &[Fq4; 120],
    prod_hh: &[Fq4; 120],
    prod_lh: &[Fq4; 256],
    et: &[Fq4],
) -> [Fq4; 4] {
    const BLK_TILE: usize = 16_384;

    #[inline(always)]
    fn tri_nib(a: usize, b: usize) -> usize {
        if a <= b {
            NIBBLE_TRI_OFF[b] + a - 1
        } else {
            NIBBLE_TRI_OFF[a] + b - 1
        }
    }

    let c = Fq4x4Consts::new();
    let mask32 = c.mask32;
    let mut ll: Box<[YmmBucket; 120]> =
        vec![YmmBucket::ZERO; 120].into_boxed_slice().try_into().ok().unwrap();
    let mut hh: Box<[YmmBucket; 120]> =
        vec![YmmBucket::ZERO; 120].into_boxed_slice().try_into().ok().unwrap();
    let mut lh: Box<[YmmBucket; 256]> =
        vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap();
    let mut out = [Fq4::ZERO; 4];

    let mut tile_lo = blk_lo;
    while tile_lo < blk_hi {
        let tile_hi = (tile_lo + BLK_TILE).min(blk_hi);
        for (l, pl) in planes.iter().enumerate() {
            let bp = beta_pows[l];
            let pl_ptr = pl.as_ptr();
            let et_ptr = et.as_ptr();
            for g in 0..4 {
                core::ptr::write_bytes(ll.as_mut_ptr(), 0, 120);
                core::ptr::write_bytes(hh.as_mut_ptr(), 0, 120);
                core::ptr::write_bytes(lh.as_mut_ptr(), 0, 256);
                let shift = 16 * g;
                let mut any = false;
                for blk in tile_lo..tile_hi {
                    let word = (*pl_ptr.add(blk) >> shift) & 0xffff;
                    let a = (word & 0xff) as usize;
                    let b = (word >> 8) as usize;
                    if a == 0 || b == 0 {
                        continue;
                    }
                    any = true;
                    let (ev_lo, ev_hi) = ymm_from_fq4(et_ptr.add(blk), mask32);
                    let (alo, ahi) = (a & 0xf, a >> 4);
                    let (blo, bhi) = (b & 0xf, b >> 4);
                    if alo != 0 && blo != 0 {
                        ymm_add_bucket(ll.as_mut_ptr().add(tri_nib(alo, blo)), ev_lo, ev_hi);
                    }
                    if ahi != 0 && bhi != 0 {
                        ymm_add_bucket(hh.as_mut_ptr().add(tri_nib(ahi, bhi)), ev_lo, ev_hi);
                    }
                    if alo != 0 && bhi != 0 {
                        ymm_add_bucket(lh.as_mut_ptr().add((alo << 4) | bhi), ev_lo, ev_hi);
                    }
                    if blo != 0 && ahi != 0 {
                        ymm_add_bucket(lh.as_mut_ptr().add((blo << 4) | ahi), ev_lo, ev_hi);
                    }
                }
                if !any {
                    continue;
                }
                let mut acc = Avx2Fq4ProdAcc::new();
                let mut lut_buf = [Fq4::ZERO; 4];
                let mut val_buf = [Fq4::ZERO; 4];
                let mut pend = 0usize;
                macro_rules! push_term {
                    ($lut:expr, $val:expr) => {{
                        lut_buf[pend] = $lut;
                        val_buf[pend] = $val;
                        pend += 1;
                        if pend == 4 {
                            acc.mac4(
                                load_fq4x4(lut_buf.as_ptr()),
                                load_fq4x4(val_buf.as_ptr()),
                                &c,
                            );
                            pend = 0;
                        }
                    }};
                }
                for (idx, bkt) in ll.iter().enumerate() {
                    let p = bkt as *const YmmBucket as *const __m256i;
                    let (lo_v, hi_v) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
                    if !ymm_pair_is_zero(lo_v, hi_v) {
                        push_term!(prod_ll[idx], ymm_reduce_fq4(lo_v, hi_v));
                    }
                }
                for (idx, bkt) in hh.iter().enumerate() {
                    let p = bkt as *const YmmBucket as *const __m256i;
                    let (lo_v, hi_v) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
                    if !ymm_pair_is_zero(lo_v, hi_v) {
                        push_term!(prod_hh[idx], ymm_reduce_fq4(lo_v, hi_v));
                    }
                }
                for lo_n in 1..16 {
                    let row = lo_n << 4;
                    for hi_n in 1..16 {
                        let idx = row | hi_n;
                        let p = &lh[idx] as *const YmmBucket as *const __m256i;
                        let (lo_v, hi_v) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
                        if !ymm_pair_is_zero(lo_v, hi_v) {
                            push_term!(prod_lh[idx], ymm_reduce_fq4(lo_v, hi_v));
                        }
                    }
                }
                let mut sum_lg = acc.reduce();
                for j in 0..pend {
                    sum_lg = sum_lg.add(lut_buf[j].mul(val_buf[j]));
                }
                out[g] = out[g].add(bp.mul(sum_lg));
            }
        }
        tile_lo = tile_hi;
    }
    out
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn line023_x4(a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) -> [Fq4x4; 3] {
    let d = fq4x4_sub(b, a, c);
    let p2 = fq4x4_add(b, d, c);
    let p3 = fq4x4_add(p2, d, c);
    [a, p2, p3]
}

/// 4-wide AVX2 cross-sum kernel for block-weighted `SC2` rounds R3--R5 (`planes.len() <= 33`).
/// Tiles plane-outer so each plane's byte LUTs and the per-lane `Avx2Fq4ProdAcc` tile accumulators
/// stay resident in L1D (`<= 9.2 KiB`).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc2_cross_sums_avx2<const M: usize, const NX: usize, const NY: usize>(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    xpos: &[[usize; NX]; M],
    ypos: &[[usize; NY]; M],
    xt: &[&[Fq4]],
    yt: &[&[Fq4]],
    et: &[Fq4],
) -> [Fq4; M] {
    const MAX_TILE_G4: usize = 16;
    debug_assert!(planes.len() <= 33 && (blk_hi - blk_lo).is_multiple_of(4));
    let c = Fq4x4Consts::new();

    let xmask: [u64; M] =
        core::array::from_fn(|m| (0..NX).fold(0u64, |a, j| a | (0xffu64 << (8 * xpos[m][j]))));
    let ymask: [u64; M] =
        core::array::from_fn(|m| (0..NY).fold(0u64, |a, j| a | (0xffu64 << (8 * ypos[m][j]))));

    let t_cap = (16 / M.max(1)).clamp(4, MAX_TILE_G4);
    let mut acc_tile: [[Avx2Fq4ProdAcc; MAX_TILE_G4]; M] =
        core::array::from_fn(|_| core::array::from_fn(|_| Avx2Fq4ProdAcc::new()));
    let mut active_tile = [[false; MAX_TILE_G4]; M];
    let mut out: [Avx2Fq4ProdAcc; M] = core::array::from_fn(|_| Avx2Fq4ProdAcc::new());

    let mut tile_base = blk_lo;
    while tile_base < blk_hi {
        let t_groups = ((blk_hi - tile_base) / 4).min(t_cap);
        for m in 0..M {
            for t in 0..t_groups {
                acc_tile[m][t] = Avx2Fq4ProdAcc::new();
                active_tile[m][t] = false;
            }
        }

        for (l, pl) in planes.iter().enumerate() {
            let pl_ptr = pl.as_ptr().add(tile_base);
            for t in 0..t_groups {
                let words = pl_ptr.add(4 * t);
                let w: [u64; 4] = core::array::from_fn(|k| *words.add(k));
                if (w[0] | w[1] | w[2] | w[3]) == 0 {
                    continue;
                }
                let bytes = w.as_ptr() as *const u8;
                for m in 0..M {
                    let xm = xmask[m];
                    let ym = ymask[m];
                    let mut m_any = false;
                    for &wk in &w {
                        if (wk & xm) != 0 && (wk & ym) != 0 {
                            m_any = true;
                            break;
                        }
                    }
                    if !m_any {
                        continue;
                    }
                    let base_xt = (l * M + m) * NX;
                    let x = gather_sum_bytes4(&xt[base_xt..base_xt + NX], bytes, &xpos[m], &c);
                    let base_yt = m * NY;
                    let y = gather_sum_bytes4(&yt[base_yt..base_yt + NY], bytes, &ypos[m], &c);
                    acc_tile[m][t].mac4(x, y, &c);
                    active_tile[m][t] = true;
                }
            }
        }

        for t in 0..t_groups {
            let mut any_m = false;
            for m in 0..M {
                if active_tile[m][t] {
                    any_m = true;
                    break;
                }
            }
            if !any_m {
                continue;
            }
            let e = load_fq4x4(et.as_ptr().add(tile_base + 4 * t));
            let pe = Kara9Vec::new(e, &c);
            for m in 0..M {
                if active_tile[m][t] {
                    let a = acc_tile[m][t].reduce_lanes(&c);
                    let pa = Kara9Vec::new(a, &c);
                    out[m].mac4_kara(&pe, &pa, c.mask32);
                }
            }
        }
        tile_base += 4 * t_groups;
    }
    out.map(|a| a.reduce())
}

/// 4-pair (`8`-block) Round-6 AVX2 kernel for block-weighted `SC2`: decodes blocks via shared
/// `dtab`, shares `Kara9Vec` across `(beta_pows[l], u0[l], u1[l])`, and accumulates `(s0, sd)`
/// for booleanity and `x in {0, 2, 3}` for the linear part.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blockw_r6_chunk_avx2(
    packed_planes: &[&[u64]],
    nb: usize,
    pair_lo: usize,
    pair_hi: usize,
    dtab: &[[Fq4; 256]; 8],
    beta_pows: &[Fq4],
    u0: &[Fq4],
    u1: &[Fq4],
    et: &[Fq4],
    er: &[Fq4],
    out: &mut [[Fq4; 2]],
) -> ([Fq4; 2], [Fq4; 3]) {
    debug_assert!(packed_planes.len() <= 33);
    let c = Fq4x4Consts::new();
    let z = _mm256_setzero_si256();

    let bp_c: Vec<Fq4ConstAvx2> = beta_pows.iter().map(|&x| Fq4ConstAvx2::new(x)).collect();
    let u0_c: Vec<Fq4ConstAvx2> = u0.iter().map(|&x| Fq4ConstAvx2::new(x)).collect();
    let u1_c: Vec<Fq4ConstAvx2> = u1.iter().map(|&x| Fq4ConstAvx2::new(x)).collect();

    let mut at0 = Avx2Fq4ProdAcc::new();
    let mut at1 = Avx2Fq4ProdAcc::new();
    let mut al: [Avx2Fq4ProdAcc; 3] = core::array::from_fn(|_| Avx2Fq4ProdAcc::new());

    let mut et_buf = [Fq4::ZERO; 8];
    let mut er_buf = [Fq4::ZERO; 8];
    let mut n00_arr = [Fq4::ZERO; 4];
    let mut n10_arr = [Fq4::ZERO; 4];
    let mut n01_arr = [Fq4::ZERO; 4];
    let mut n11_arr = [Fq4::ZERO; 4];

    let mut p0 = pair_lo;
    while p0 < pair_hi {
        let valid = (pair_hi - p0).min(4);
        let mut q0 = Avx2Fq4ProdAcc::new();
        let mut qd = Avx2Fq4ProdAcc::new();
        let mut sz0 = [z; 4];
        let mut nz00 = Avx2Fq4ProdAcc::new();
        let mut nz10 = Avx2Fq4ProdAcc::new();
        let mut nz01 = Avx2Fq4ProdAcc::new();
        let mut nz11 = Avx2Fq4ProdAcc::new();

        for (l, pl) in packed_planes.iter().enumerate() {
            let bpc = &bp_c[l];
            let u0c = &u0_c[l];
            let u1c = &u1_c[l];
            let mut any_ev = 0u64;
            let mut any_od = 0u64;
            let mut w_raw = [0u64; 8];
            for k in 0..valid {
                let a = 2 * (p0 + k);
                let b = a + 1;
                let wa = *pl.get_unchecked(a);
                let wb = if b < nb { *pl.get_unchecked(b) } else { 0 };
                w_raw[2 * k] = wa;
                w_raw[2 * k + 1] = wb;
                any_ev |= wa;
                any_od |= wb;
            }
            if (any_ev | any_od) == 0 {
                continue;
            }
            let dec = |idx: usize| -> __m256i {
                if idx < 2 * valid {
                    decode_word_avx2_raw(w_raw[idx], dtab, c.mask32, c.eps, c.p, c.sign, c.pm1_s)
                } else {
                    z
                }
            };
            let v0 = if any_ev != 0 {
                transpose_aos_to_soa(dec(0), dec(2), dec(4), dec(6))
            } else {
                [z; 4]
            };
            let v1 = if any_od != 0 {
                transpose_aos_to_soa(dec(1), dec(3), dec(5), dec(7))
            } else {
                [z; 4]
            };

            if any_ev != 0 {
                let pv0 = Kara9Vec::new(v0, &c);
                let c0 = fq4x4_mul_const_kara(&pv0, bpc, &c);
                sz0 = fq4x4_add(sz0, c0, &c);
                nz00.mac4_const(&pv0, u0c, c.mask32);
                nz01.mac4_const(&pv0, u1c, c.mask32);
                let pc0 = Kara9Vec::new(c0, &c);
                q0.mac4_kara(&pc0, &pv0, c.mask32);
                if any_od == 0 {
                    qd.mac4_kara(&pc0, &pv0, c.mask32);
                }
            }
            if any_od != 0 {
                let pv1 = Kara9Vec::new(v1, &c);
                nz10.mac4_const(&pv1, u0c, c.mask32);
                nz11.mac4_const(&pv1, u1c, c.mask32);
                if any_ev != 0 {
                    let dv = fq4x4_sub(v1, v0, &c);
                    let pdv = Kara9Vec::new(dv, &c);
                    let cd = fq4x4_mul_const_kara(&pdv, bpc, &c);
                    let pcd = Kara9Vec::new(cd, &c);
                    qd.mac4_kara(&pcd, &pdv, c.mask32);
                } else {
                    let cd = fq4x4_mul_const_kara(&pv1, bpc, &c);
                    let pcd = Kara9Vec::new(cd, &c);
                    qd.mac4_kara(&pcd, &pv1, c.mask32);
                }
            }
        }

        let g0 = fq4x4_sub(q0.reduce_lanes(&c), sz0, &c);
        let gd = qd.reduce_lanes(&c);

        let n00 = nz00.reduce_lanes(&c);
        let n10 = nz10.reduce_lanes(&c);
        let n01 = nz01.reduce_lanes(&c);
        let n11 = nz11.reduce_lanes(&c);

        store_fq4x4(n00_arr.as_mut_ptr(), n00);
        store_fq4x4(n10_arr.as_mut_ptr(), n10);
        store_fq4x4(n01_arr.as_mut_ptr(), n01);
        store_fq4x4(n11_arr.as_mut_ptr(), n11);

        let mut cls_arr = [0i64; 4];
        for k in 0..4 {
            if k < valid {
                let i = p0 + k;
                let (a, b) = (2 * i, 2 * i + 1);
                et_buf[2 * k] = *et.get_unchecked(a);
                et_buf[2 * k + 1] = *et.get_unchecked(b);
                er_buf[2 * k] = *er.get_unchecked(a);
                er_buf[2 * k + 1] = if b < nb { *er.get_unchecked(b) } else { Fq4::ZERO };
                if a % 6 >= 4 {
                    cls_arr[k] = -1;
                }
                let o_idx = 2 * (i - pair_lo);
                out[o_idx] = [n00_arr[k], n01_arr[k]];
                if b < nb {
                    out[o_idx + 1] = [n10_arr[k], n11_arr[k]];
                }
            } else {
                et_buf[2 * k] = Fq4::ZERO;
                et_buf[2 * k + 1] = Fq4::ZERO;
                er_buf[2 * k] = Fq4::ZERO;
                er_buf[2 * k + 1] = Fq4::ZERO;
            }
        }

        let et0 = load_fq4x4_strided(et_buf.as_ptr(), 2);
        let et1 = load_fq4x4_strided(et_buf.as_ptr().add(1), 2);
        let w_pair = fq4x4_add(et0, et1, &c);
        Avx2Fq4ProdAcc::mac4_pair(&mut at0, &mut at1, w_pair, g0, gd, &c);

        let er0 = load_fq4x4_strided(er_buf.as_ptr(), 2);
        let er1 = load_fq4x4_strided(er_buf.as_ptr().add(1), 2);
        let ew = line023_x4(er0, er1, &c);
        let cls_v = _mm256_loadu_si256(cls_arr.as_ptr() as *const __m256i);
        let na: Fq4x4 = core::array::from_fn(|k| _mm256_blendv_epi8(n00[k], n01[k], cls_v));
        let nb_v: Fq4x4 = core::array::from_fn(|k| _mm256_blendv_epi8(n10[k], n11[k], cls_v));
        let nl = line023_x4(na, nb_v, &c);
        for x in 0..3 {
            al[x].mac4(ew[x], nl[x], &c);
        }

        p0 += valid;
    }

    ([at0.reduce(), at1.reduce()], al.map(|a| a.reduce()))
}

/// 4-pair (`16`-block) Round-7 fused decode-fold-and-evaluate AVX2 kernel for block-weighted `SC2`
/// writing directly into contiguous column-major (`SoA`) output slices `out_cols[0..l_planes+4]`.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blockw_r7_soa_avx2(
    packed_planes: &[&[u64]],
    nb: usize,
    n_dst: usize,
    pair_lo: usize,
    pair_hi: usize,
    r: Fq4,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
    n_tab: &[[Fq4; 2]],
    er: &[Fq4],
    beta_pows: &[Fq4],
    et_k: Option<&[Fq4]>,
    out_cols: &mut [&mut [Fq4]],
) -> (usize, [Fq4; 2], [Fq4; 3]) {
    let l_planes = packed_planes.len();
    debug_assert!(l_planes <= 33 && out_cols.len() == l_planes + 4);
    let (c_n0, c_el) = (l_planes, l_planes + 2);

    let c = Fq4x4Consts::new();
    let z = _mm256_setzero_si256();
    let rc = Fq4ConstAvx2::new(r);
    let bp_c: Vec<Fq4ConstAvx2> = beta_pows.iter().map(|&x| Fq4ConstAvx2::new(x)).collect();

    let mut at0 = Avx2Fq4ProdAcc::new();
    let mut at1 = Avx2Fq4ProdAcc::new();
    let mut al: [Avx2Fq4ProdAcc; 3] = core::array::from_fn(|_| Avx2Fq4ProdAcc::new());

    let mut a_meta = [[Fq4::ZERO; 4]; 3];
    let mut b_meta = [[Fq4::ZERO; 4]; 3];
    let mut f_meta = [Fq4::ZERO; 4];
    let mut i = pair_lo;
    while i + 4 <= pair_hi {
        let out_off = 2 * (i - pair_lo);
        let mut q0 = Avx2Fq4ProdAcc::new();
        let mut qd = Avx2Fq4ProdAcc::new();
        let mut sz0 = [z; 4];

        for (l, pl) in packed_planes.iter().enumerate() {
            let dst = out_cols[l].as_mut_ptr().add(out_off) as *mut __m256i;
            let mut d0_v = [z; 4];
            let mut d1_v = [z; 4];
            let mut any0 = false;
            let mut any1 = false;
            for k in 0..4 {
                let ik = i + k;
                let b00 = 4 * ik;
                let w00 = if b00 < nb { *pl.get_unchecked(b00) } else { 0 };
                let w01 = if b00 + 1 < nb { *pl.get_unchecked(b00 + 1) } else { 0 };
                let r0 = decode_word_pair_avx2_raw(w00, w01, dtab0, dtab1, &c);
                _mm256_storeu_si256(dst.add(2 * k), r0);
                d0_v[k] = r0;
                any0 |= (w00 | w01) != 0;

                let r1 = if 2 * ik + 1 < n_dst {
                    let b10 = b00 + 2;
                    let w10 = if b10 < nb { *pl.get_unchecked(b10) } else { 0 };
                    let w11 = if b10 + 1 < nb { *pl.get_unchecked(b10 + 1) } else { 0 };
                    any1 |= (w10 | w11) != 0;
                    decode_word_pair_avx2_raw(w10, w11, dtab0, dtab1, &c)
                } else {
                    z
                };
                _mm256_storeu_si256(dst.add(2 * k + 1), r1);
                d1_v[k] = r1;
            }
            if et_k.is_some() && (any0 || any1) {
                let bpc = &bp_c[l];
                let v0 = if any0 {
                    transpose_aos_to_soa(d0_v[0], d0_v[1], d0_v[2], d0_v[3])
                } else {
                    [z; 4]
                };
                let v1 = if any1 {
                    transpose_aos_to_soa(d1_v[0], d1_v[1], d1_v[2], d1_v[3])
                } else {
                    [z; 4]
                };
                if any0 {
                    let pv0 = Kara9Vec::new(v0, &c);
                    let c0 = fq4x4_mul_const_kara(&pv0, bpc, &c);
                    sz0 = fq4x4_add(sz0, c0, &c);
                    let pc0 = Kara9Vec::new(c0, &c);
                    q0.mac4_kara(&pc0, &pv0, c.mask32);
                    if !any1 {
                        qd.mac4_kara(&pc0, &pv0, c.mask32);
                    }
                }
                if any1 {
                    let dv = if any0 { fq4x4_sub(v1, v0, &c) } else { v1 };
                    let pdv = Kara9Vec::new(dv, &c);
                    let cd = fq4x4_mul_const_kara(&pdv, bpc, &c);
                    let pcd = Kara9Vec::new(cd, &c);
                    qd.mac4_kara(&pcd, &pdv, c.mask32);
                }
            }
        }

        let n0_dst = out_cols[c_n0].as_mut_ptr().add(out_off);
        let n1_dst = out_cols[c_n0 + 1].as_mut_ptr().add(out_off);
        let el_dst = out_cols[c_el].as_mut_ptr().add(out_off);
        let ec_dst = out_cols[c_el + 1].as_mut_ptr().add(out_off);
        for half in 0..2 {
            let row_base = 4 * half;
            for r_off in 0..4 {
                let row = row_base + r_off;
                let dst_idx = 2 * i + row;
                if dst_idx >= n_dst {
                    a_meta[0][r_off] = Fq4::ZERO;
                    b_meta[0][r_off] = Fq4::ZERO;
                    a_meta[1][r_off] = Fq4::ZERO;
                    b_meta[1][r_off] = Fq4::ZERO;
                    a_meta[2][r_off] = Fq4::ZERO;
                    b_meta[2][r_off] = Fq4::ZERO;
                } else {
                    let a = 2 * dst_idx;
                    let b = a + 1;
                    let na = if a < nb { n_tab[a] } else { [Fq4::ZERO; 2] };
                    let nb_v = if b < nb { n_tab[b] } else { [Fq4::ZERO; 2] };
                    a_meta[0][r_off] = na[0];
                    b_meta[0][r_off] = nb_v[0];
                    a_meta[1][r_off] = na[1];
                    b_meta[1][r_off] = nb_v[1];
                    a_meta[2][r_off] = if a < nb { er[a] } else { Fq4::ZERO };
                    b_meta[2][r_off] = if b < nb { er[b] } else { Fq4::ZERO };
                }
            }
            for col in 0..3 {
                let va = load_fq4x4(a_meta[col].as_ptr());
                let vb = load_fq4x4(b_meta[col].as_ptr());
                let d = fq4x4_mul_const(fq4x4_sub(vb, va, &c), &rc, &c);
                let folded = fq4x4_add(va, d, &c);
                match col {
                    0 => store_fq4x4(n0_dst.add(row_base), folded),
                    1 => store_fq4x4(n1_dst.add(row_base), folded),
                    _ => store_fq4x4(f_meta.as_mut_ptr(), folded),
                }
            }
            for r_off in 0..4 {
                let row = row_base + r_off;
                let dst_idx = 2 * i + row;
                if (2 * dst_idx) % 6 >= 4 {
                    *el_dst.add(row) = Fq4::ZERO;
                    *ec_dst.add(row) = f_meta[r_off];
                } else {
                    *el_dst.add(row) = f_meta[r_off];
                    *ec_dst.add(row) = Fq4::ZERO;
                }
            }
        }

        if let Some(et_s) = et_k {
            let g0 = fq4x4_sub(q0.reduce_lanes(&c), sz0, &c);
            let gd = qd.reduce_lanes(&c);

            let ep = et_s.as_ptr().add(2 * i);
            let et0 = load_fq4x4_strided(ep, 2);
            let et1 = load_fq4x4_strided(ep.add(1), 2);
            let w_pair = fq4x4_add(et0, et1, &c);
            Avx2Fq4ProdAcc::mac4_pair(&mut at0, &mut at1, w_pair, g0, gd, &c);

            let n0 = line023_x4(load_fq4x4_strided(n0_dst, 2), load_fq4x4_strided(n0_dst.add(1), 2), &c);
            let n1 = line023_x4(load_fq4x4_strided(n1_dst, 2), load_fq4x4_strided(n1_dst.add(1), 2), &c);
            let el = line023_x4(load_fq4x4_strided(el_dst, 2), load_fq4x4_strided(el_dst.add(1), 2), &c);
            let ec = line023_x4(load_fq4x4_strided(ec_dst, 2), load_fq4x4_strided(ec_dst.add(1), 2), &c);
            for x in 0..3 {
                al[x].mac4(el[x], n0[x], &c);
                al[x].mac4(ec[x], n1[x], &c);
            }
        }
        i += 4;
    }

    (i, [at0.reduce(), at1.reduce()], al.map(|a| a.reduce()))
}

/// 4-pair (`16`-row) Round-8+ fused SoA column-fold and evaluate AVX2 kernel for block-weighted
/// `SC2`. Loads stride-4 directly into `(even, odd)` pairs so zero deinterleave permutes are
/// needed.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn blockw_rk_soa_avx2(
    src_cols: &[&[Fq4]],
    n_src: usize,
    pair_lo: usize,
    pair_hi: usize,
    l_planes: usize,
    r: Fq4,
    beta_pows: &[Fq4],
    et_k: Option<&[Fq4]>,
    out_cols: &mut [&mut [Fq4]],
) -> (usize, [Fq4; 2], [Fq4; 3]) {
    debug_assert!(
        l_planes <= 33 && src_cols.len() == l_planes + 4 && out_cols.len() == l_planes + 4
    );
    let (c_n0, c_el) = (l_planes, l_planes + 2);

    let c = Fq4x4Consts::new();
    let z = _mm256_setzero_si256();
    let rc = Fq4ConstAvx2::new(r);
    let bp_c: Vec<Fq4ConstAvx2> = beta_pows.iter().map(|&x| Fq4ConstAvx2::new(x)).collect();

    let mut at0 = Avx2Fq4ProdAcc::new();
    let mut at1 = Avx2Fq4ProdAcc::new();
    let mut al: [Avx2Fq4ProdAcc; 3] = core::array::from_fn(|_| Avx2Fq4ProdAcc::new());

    let mut i = pair_lo;
    while i + 4 <= pair_hi && 4 * i + 16 <= n_src {
        let src_off = 4 * i;
        let out_off = 2 * (i - pair_lo);
        let mut q0 = Avx2Fq4ProdAcc::new();
        let mut qd = Avx2Fq4ProdAcc::new();
        let mut sz0 = [z; 4];

        for (l, bpc) in bp_c.iter().enumerate() {
            let sp = src_cols[l].as_ptr().add(src_off);
            let dp = out_cols[l].as_mut_ptr().add(out_off);
            let s00 = load_fq4x4_stride4(sp);
            let s01 = load_fq4x4_stride4(sp.add(1));
            let s10 = load_fq4x4_stride4(sp.add(2));
            let s11 = load_fq4x4_stride4(sp.add(3));
            let z0 = fq4x4_is_zero(s00) && fq4x4_is_zero(s01);
            let z1 = fq4x4_is_zero(s10) && fq4x4_is_zero(s11);
            if z0 && z1 {
                store_fq4x4(dp, [z; 4]);
                store_fq4x4(dp.add(4), [z; 4]);
                continue;
            }
            let v0 = if z0 {
                [z; 4]
            } else {
                let d0 = fq4x4_mul_const(fq4x4_sub(s01, s00, &c), &rc, &c);
                fq4x4_add(s00, d0, &c)
            };
            let v1 = if z1 {
                [z; 4]
            } else {
                let d1 = fq4x4_mul_const(fq4x4_sub(s11, s10, &c), &rc, &c);
                fq4x4_add(s10, d1, &c)
            };
            store_fq4x4_stride2(dp, v0);
            store_fq4x4_stride2(dp.add(1), v1);

            if et_k.is_some() {
                if !z0 {
                    let pv0 = Kara9Vec::new(v0, &c);
                    let c0 = fq4x4_mul_const_kara(&pv0, bpc, &c);
                    sz0 = fq4x4_add(sz0, c0, &c);
                    let pc0 = Kara9Vec::new(c0, &c);
                    q0.mac4_kara(&pc0, &pv0, c.mask32);
                    if z1 {
                        qd.mac4_kara(&pc0, &pv0, c.mask32);
                    }
                }
                if !z1 {
                    let dv = if !z0 { fq4x4_sub(v1, v0, &c) } else { v1 };
                    let pdv = Kara9Vec::new(dv, &c);
                    let cd = fq4x4_mul_const_kara(&pdv, bpc, &c);
                    let pcd = Kara9Vec::new(cd, &c);
                    qd.mac4_kara(&pcd, &pdv, c.mask32);
                }
            }
        }

        let mut meta_pairs: [(Fq4x4, Fq4x4); 4] = [([z; 4], [z; 4]); 4];
        for (mc, col) in [c_n0, c_n0 + 1, c_el, c_el + 1].into_iter().enumerate() {
            let sp = src_cols[col].as_ptr().add(src_off);
            let dp = out_cols[col].as_mut_ptr().add(out_off);
            let s00 = load_fq4x4_stride4(sp);
            let s01 = load_fq4x4_stride4(sp.add(1));
            let s10 = load_fq4x4_stride4(sp.add(2));
            let s11 = load_fq4x4_stride4(sp.add(3));
            let v0 = fq4x4_add(s00, fq4x4_mul_const(fq4x4_sub(s01, s00, &c), &rc, &c), &c);
            let v1 = fq4x4_add(s10, fq4x4_mul_const(fq4x4_sub(s11, s10, &c), &rc, &c), &c);
            store_fq4x4_stride2(dp, v0);
            store_fq4x4_stride2(dp.add(1), v1);
            if et_k.is_some() {
                meta_pairs[mc] = (v0, v1);
            }
        }

        if let Some(et_s) = et_k {
            let g0 = fq4x4_sub(q0.reduce_lanes(&c), sz0, &c);
            let gd = qd.reduce_lanes(&c);

            let ep = et_s.as_ptr().add(2 * i);
            let et0 = load_fq4x4_strided(ep, 2);
            let et1 = load_fq4x4_strided(ep.add(1), 2);
            let w_pair = fq4x4_add(et0, et1, &c);
            Avx2Fq4ProdAcc::mac4_pair(&mut at0, &mut at1, w_pair, g0, gd, &c);

            let n0 = line023_x4(meta_pairs[0].0, meta_pairs[0].1, &c);
            let n1 = line023_x4(meta_pairs[1].0, meta_pairs[1].1, &c);
            let el = line023_x4(meta_pairs[2].0, meta_pairs[2].1, &c);
            let ec = line023_x4(meta_pairs[3].0, meta_pairs[3].1, &c);
            for x in 0..3 {
                al[x].mac4(el[x], n0[x], &c);
                al[x].mac4(ec[x], n1[x], &c);
            }
        }
        i += 4;
    }

    (i, [at0.reduce(), at1.reduce()], al.map(|a| a.reduce()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xof::Shake256;

    #[test]
    fn avx2_fq4x4_ops_and_prod_acc_match_scalar_exact() {
        if !crate::simd::avx2_bmi2_adx_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-avx2-fq4x4-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let edge0 = [Fq4::ZERO, Fq4::ONE, Fq4::U, top];
        let edge1 = [
            Fq4::V,
            Fq4::UV,
            Fq4::from_base_coeffs(F(P - 1), F(0), F(1 << 32), F(P - 2)),
            Fq4::sample_uniform(&mut xof),
        ];
        // SAFETY: `avx2_bmi2_adx_allowed()` checked above.
        unsafe {
            verify_avx2_ops(&edge0, &edge1, &mut xof);
        }
    }

    #[target_feature(enable = "avx2,bmi2,adx")]
    unsafe fn verify_avx2_ops(edge0: &[Fq4; 4], edge1: &[Fq4; 4], xof: &mut Shake256) {
        let c = Fq4x4Consts::new();

        // 1. Load/store roundtrip, add, sub, square, mul_const (AVX2 & scalar) on edge + random.
        for batch in 0..64usize {
            let xs: [Fq4; 4] = match batch {
                0 => *edge0,
                1 => *edge1,
                _ => core::array::from_fn(|_| Fq4::sample_uniform(xof)),
            };
            let ys: [Fq4; 4] = match batch {
                0 => *edge1,
                1 => *edge0,
                _ => core::array::from_fn(|_| Fq4::sample_uniform(xof)),
            };
            let r = if batch == 0 { edge0[3] } else { Fq4::sample_uniform(xof) };

            let vx = load_fq4x4(xs.as_ptr());
            let vy = load_fq4x4(ys.as_ptr());
            let mut rt = [Fq4::ZERO; 4];
            store_fq4x4(rt.as_mut_ptr(), vx);
            assert_eq!(rt, xs, "load/store roundtrip batch={batch}");

            let mut add_out = [Fq4::ZERO; 4];
            store_fq4x4(add_out.as_mut_ptr(), fq4x4_add(vx, vy, &c));
            let mut sub_out = [Fq4::ZERO; 4];
            store_fq4x4(sub_out.as_mut_ptr(), fq4x4_sub(vx, vy, &c));
            for k in 0..4 {
                assert_eq!(add_out[k], xs[k].add(ys[k]), "add batch={batch} lane={k}");
                assert_eq!(sub_out[k], xs[k].sub(ys[k]), "sub batch={batch} lane={k}");
            }

            let sq = fq4x4_square(vx, &c);
            let mut sq_out = [Fq4::ZERO; 4];
            store_fq4x4(sq_out.as_mut_ptr(), sq);
            for k in 0..4 {
                assert_eq!(sq_out[k], xs[k].square(), "square batch={batch} lane={k}");
            }

            let rc = Fq4ConstAvx2::new(r);
            let prod = fq4x4_mul_const(vx, &rc, &c);
            let mut prod_out = [Fq4::ZERO; 4];
            store_fq4x4(prod_out.as_mut_ptr(), prod);
            for k in 0..4 {
                let want = xs[k].mul(r);
                assert_eq!(prod_out[k], want, "mul_const_avx2 batch={batch} lane={k}");
            }

            let px = Kara9Vec::new(vx, &c);
            let py = Kara9Vec::new(vy, &c);
            let mul_xy = fq4x4_mul_kara(&px, &py, &c);
            let mut xy_out = [Fq4::ZERO; 4];
            store_fq4x4(xy_out.as_mut_ptr(), mul_xy);
            let m2 = fq4x4_mul2_sum_kara(&px, &py, &py, &px, &c);
            let mut m2_out = [Fq4::ZERO; 4];
            store_fq4x4(m2_out.as_mut_ptr(), m2);
            let (ev, od) = deinterleave_fq4x4(vx, vy);
            let mut ev_out = [Fq4::ZERO; 4];
            let mut od_out = [Fq4::ZERO; 4];
            store_fq4x4(ev_out.as_mut_ptr(), ev);
            store_fq4x4(od_out.as_mut_ptr(), od);
            assert_eq!(ev_out, [xs[0], xs[2], ys[0], ys[2]]);
            assert_eq!(od_out, [xs[1], xs[3], ys[1], ys[3]]);
            let mut lane_acc = Avx2Fq4ProdAcc::new();
            for _ in 0..33 {
                lane_acc.mac4_kara(&px, &py, c.mask32);
            }
            let mut la_out = [Fq4::ZERO; 4];
            store_fq4x4(la_out.as_mut_ptr(), lane_acc.reduce_lanes(&c));
            for k in 0..4 {
                let want = xs[k].mul(ys[k]);
                assert_eq!(xy_out[k], want, "mul_kara batch={batch} lane={k}");
                assert_eq!(m2_out[k], want.add(want), "mul2_sum batch={batch} lane={k}");
                assert_eq!(la_out[k], want.mul_f(F(33)), "reduce_lanes batch={batch} lane={k}");
            }
        }

        // 2. Vectorized small-sum reducer (8 copies of P-1 and random 8-LUT decodes).
        let top = edge0[3];
        let mut lut = [[Fq4::ZERO; 256]; 8];
        for t in 0..8 {
            lut[t][255] = top;
            for b in 1..255 {
                lut[t][b] = Fq4::sample_uniform(xof);
            }
        }
        for w in [0u64, u64::MAX, 0x0102_0304_0506_0708, 0xff00_ff00_00ff_ffff, 0xdead_beef_cafe_1234] {
            let got = ymm_to_fq4(decode_word_avx2_raw(w, &lut, c.mask32, c.eps, c.p, c.sign, c.pm1_s));
            let mut want = Fq4::ZERO;
            for t in 0..8 {
                want = want.add(lut[t][((w >> (8 * t)) & 0xff) as usize]);
            }
            assert_eq!(got, want, "decode_word_avx2_raw mismatch w={w:#x}");
        }

        // 3. Avx2Fq4ProdAcc stress test (1200 batches = 4800 terms, including all P-1).
        let mut acc = Avx2Fq4ProdAcc::new();
        let mut want = Fq4::ZERO;
        let top4 = [top; 4];
        let v_top = load_fq4x4(top4.as_ptr());
        for b in 0..1200usize {
            if b % 5 == 0 {
                acc.mac4(v_top, v_top, &c);
                for _ in 0..4 {
                    want = want.add(top.mul(top));
                }
            } else {
                let xs: [Fq4; 4] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let ys: [Fq4; 4] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                acc.mac4(load_fq4x4(xs.as_ptr()), load_fq4x4(ys.as_ptr()), &c);
                for k in 0..4 {
                    want = want.add(xs[k].mul(ys[k]));
                }
            }
        }
        assert_eq!(acc.reduce(), want, "Avx2Fq4ProdAcc 4800-term stress mismatch");
    }
}
