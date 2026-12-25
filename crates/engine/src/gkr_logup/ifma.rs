//! Eight-lane x86-64 AVX-512 IFMA kernels for GKR-LogUp sum-check evaluation and fused
//! multilinear binding.
//!
//! Represents eight `F_{q^4}` elements in structure-of-arrays power basis `[1, v, u, u*v]`
//! (`v^4 = 3`) across four `__m512i` registers. Dual products `p_L * q_R + q_L * w` accumulate
//! in unreduced 52-bit limbs before a single modular reduction per coordinate, and fused
//! bind-and-evaluate passes feed folded pairs directly from ZMM registers into the Karatsuba-9
//! summand accumulators without intermediate reloads or AoS-to-SoA transposes.

use core::arch::x86_64::*;

use super::{lerp, mul_u, summand, Fraction, KEY_MASK, PACKED_VALUE_SHIFT, PAD};
use crate::fext::Fq4;
use crate::field::{reduce128_pub, F, P};

const EPSILON: u64 = (1u64 << 32) + 31;
const MASK52: u64 = (1u64 << 52) - 1;
const K104: u64 = (1u64 << 45) + 7936;
const IFMA_FLUSH_LIMIT: u32 = 512;

/// Zero-modulo-`P` 3-limb bias `(KARA_BIAS0 + KARA_BIAS1 * 2^52 + KARA_BIAS2 * 2^104 ≡ 0 mod P)`
/// keeping every limb strictly non-negative during pre-reduction Karatsuba-9 recombination of up
/// to two accumulated `Fq4` products (at most 16 subtracted base-field products per coordinate).
const KARA_Q2: u64 = 1u64 << 29;
const KARA_COMP: u64 = P - (((KARA_Q2 as u128) * (K104 as u128)) % (P as u128)) as u64;
const KARA_P0: u64 = P & MASK52;
const KARA_P1: u64 = P >> 52;
const KARA_BIAS0: u64 = 32 * KARA_P0 + (KARA_COMP & MASK52);
const KARA_BIAS1: u64 = 32 * KARA_P1 + 64 * KARA_P0 + (KARA_COMP >> 52);
const KARA_BIAS2: u64 = 64 * KARA_P1 + KARA_Q2;

const _: () = assert!(
    ((KARA_BIAS0 as u128)
        + ((KARA_BIAS1 as u128) << 52)
        + (KARA_BIAS2 as u128) * (K104 as u128))
        .is_multiple_of(P as u128)
);

/// Eight `F_{q^4}` elements in power basis `[1, v, u, u*v]`, canonical per 64-bit lane.
type Fq4x8 = [__m512i; 4];

/// Eight `F_{q^2}` elements `[c0, c1]` (`c0 + c1 u`).
type Fq2x8 = [__m512i; 2];

/// Broadcast 52-bit limbs of the power-basis coordinates of an `F_{q^4}` constant.
type Fq4Limbs = [(__m512i, __m512i); 4];

#[inline]
fn fq4_coords(x: Fq4) -> [u64; 4] {
    [x.c0.c0.0, x.c1.c0.0, x.c0.c1.0, x.c1.c1.0]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_f8(x: __m512i, y: __m512i, v_eps: __m512i, v_p: __m512i) -> __m512i {
    let s = _mm512_add_epi64(x, y);
    let c = _mm512_cmplt_epu64_mask(s, x);
    let s = _mm512_mask_add_epi64(s, c, s, v_eps);
    let ge = _mm512_cmpge_epu64_mask(s, v_p);
    _mm512_mask_sub_epi64(s, ge, s, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_lazy_f8(u: __m512i, t_canon: __m512i, v_eps: __m512i) -> __m512i {
    let s = _mm512_add_epi64(u, t_canon);
    let c = _mm512_cmplt_epu64_mask(s, u);
    _mm512_mask_add_epi64(s, c, s, v_eps)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn sub_f8(x: __m512i, y: __m512i, v_eps: __m512i) -> __m512i {
    let d = _mm512_sub_epi64(x, y);
    let b = _mm512_cmplt_epu64_mask(x, y);
    _mm512_mask_sub_epi64(d, b, d, v_eps)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_add(a: Fq4x8, b: Fq4x8, v_eps: __m512i, v_p: __m512i) -> Fq4x8 {
    [
        add_f8(a[0], b[0], v_eps, v_p),
        add_f8(a[1], b[1], v_eps, v_p),
        add_f8(a[2], b[2], v_eps, v_p),
        add_f8(a[3], b[3], v_eps, v_p),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_sub(a: Fq4x8, b: Fq4x8, v_eps: __m512i) -> Fq4x8 {
    [
        sub_f8(a[0], b[0], v_eps),
        sub_f8(a[1], b[1], v_eps),
        sub_f8(a[2], b[2], v_eps),
        sub_f8(a[3], b[3], v_eps),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn split52(x: __m512i, v_mask52: __m512i) -> (__m512i, __m512i) {
    (_mm512_and_si512(x, v_mask52), _mm512_srli_epi64::<52>(x))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_pair_zmm(a: *const Fq4, b: *const Fq4) -> __m512i {
    let lo = _mm256_loadu_si256(a as *const __m256i);
    let hi = _mm256_loadu_si256(b as *const __m256i);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Load 8 contiguous `Fq4` elements into SoA power basis `[1, v, u, u*v]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8(ptr: *const Fq4, idx01: __m512i, idx23: __m512i) -> Fq4x8 {
    let p = ptr as *const u64;
    let z0 = _mm512_loadu_si512(p as *const __m512i);
    let z1 = _mm512_loadu_si512(p.add(8) as *const __m512i);
    let z2 = _mm512_loadu_si512(p.add(16) as *const __m512i);
    let z3 = _mm512_loadu_si512(p.add(24) as *const __m512i);

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    [
        _mm512_shuffle_i64x2::<0x44>(t0, t2),
        _mm512_shuffle_i64x2::<0x44>(t1, t3),
        _mm512_shuffle_i64x2::<0xEE>(t0, t2),
        _mm512_shuffle_i64x2::<0xEE>(t1, t3),
    ]
}

/// Load 8 strided `Fq4` elements (`ptr.add(k * stride)` for `k in 0..8`) into SoA power basis.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8_strided(
    ptr: *const Fq4,
    stride: usize,
    idx01: __m512i,
    idx23: __m512i,
) -> Fq4x8 {
    let z0 = load_pair_zmm(ptr, ptr.add(stride));
    let z1 = load_pair_zmm(ptr.add(2 * stride), ptr.add(3 * stride));
    let z2 = load_pair_zmm(ptr.add(4 * stride), ptr.add(5 * stride));
    let z3 = load_pair_zmm(ptr.add(6 * stride), ptr.add(7 * stride));

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    [
        _mm512_shuffle_i64x2::<0x44>(t0, t2),
        _mm512_shuffle_i64x2::<0x44>(t1, t3),
        _mm512_shuffle_i64x2::<0xEE>(t0, t2),
        _mm512_shuffle_i64x2::<0xEE>(t1, t3),
    ]
}

/// Convert SoA power basis `[p0, p1, p2, p3]` into four ZMMs `[e01, e23, e45, e67]` holding pairs
/// of serialized `Fq4` elements (`[c0.c0, c0.c1, c1.c0, c1.c1]`).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn pack_fq4x8_pairs(v: Fq4x8) -> [__m512i; 4] {
    let lo_c0 = _mm512_unpacklo_epi64(v[0], v[2]);
    let hi_c0 = _mm512_unpackhi_epi64(v[0], v[2]);
    let lo_c1 = _mm512_unpacklo_epi64(v[1], v[3]);
    let hi_c1 = _mm512_unpackhi_epi64(v[1], v[3]);

    let a0 = _mm512_shuffle_i64x2::<0x44>(lo_c0, lo_c1);
    let a1 = _mm512_shuffle_i64x2::<0x44>(hi_c0, hi_c1);
    let a2 = _mm512_shuffle_i64x2::<0xEE>(lo_c0, lo_c1);
    let a3 = _mm512_shuffle_i64x2::<0xEE>(hi_c0, hi_c1);

    [
        _mm512_shuffle_i64x2::<0x88>(a0, a1),
        _mm512_shuffle_i64x2::<0xDD>(a0, a1),
        _mm512_shuffle_i64x2::<0x88>(a2, a3),
        _mm512_shuffle_i64x2::<0xDD>(a2, a3),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_fq4x8(ptr: *mut Fq4, v: Fq4x8) {
    let p = pack_fq4x8_pairs(v);
    let dst = ptr as *mut __m512i;
    _mm512_storeu_si512(dst, p[0]);
    _mm512_storeu_si512(dst.add(1), p[1]);
    _mm512_storeu_si512(dst.add(2), p[2]);
    _mm512_storeu_si512(dst.add(3), p[3]);
}

/// Load 8 `Fq4` elements from two 4-element contiguous blocks `a[0..4]` and `b[0..4]` into SoA.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8_two4(a: *const Fq4, b: *const Fq4, idx01: __m512i, idx23: __m512i) -> Fq4x8 {
    let pa = a as *const u64;
    let pb = b as *const u64;
    let z0 = _mm512_loadu_si512(pa as *const __m512i);
    let z1 = _mm512_loadu_si512(pa.add(8) as *const __m512i);
    let z2 = _mm512_loadu_si512(pb as *const __m512i);
    let z3 = _mm512_loadu_si512(pb.add(8) as *const __m512i);

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    [
        _mm512_shuffle_i64x2::<0x44>(t0, t2),
        _mm512_shuffle_i64x2::<0x44>(t1, t3),
        _mm512_shuffle_i64x2::<0xEE>(t0, t2),
        _mm512_shuffle_i64x2::<0xEE>(t1, t3),
    ]
}

/// Load 8 contiguous `Fraction` values into SoA `(numerator, denominator)`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_frac8(src: *const Fraction, idx01: __m512i, idx23: __m512i) -> (Fq4x8, Fq4x8) {
    let base = src as *const Fq4;
    (
        load_fq4x8_strided(base, 2, idx01, idx23),
        load_fq4x8_strided(base.add(1), 2, idx01, idx23),
    )
}

/// Store 8 `(numerator, denominator)` fractions directly into `dst[0..8]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_frac8(dst: *mut Fraction, p: Fq4x8, q: Fq4x8) {
    let pp = pack_fq4x8_pairs(p);
    let qq = pack_fq4x8_pairs(q);
    let out = dst as *mut __m512i;
    for g in 0..4 {
        _mm512_storeu_si512(out.add(2 * g), _mm512_shuffle_i64x2::<0x44>(pp[g], qq[g]));
        _mm512_storeu_si512(out.add(2 * g + 1), _mm512_shuffle_i64x2::<0xEE>(pp[g], qq[g]));
    }
}

/// Combine `out.len()` consecutive pairs `prev[2*(first_out+k) .. 2*(first_out+k)+2]` into `out`
/// using 8-lane IFMA Karatsuba-9.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn combine_slice_ifma(
    prev: &[Fraction],
    first_out: usize,
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);

    let plen = prev.len();
    let dst = out.as_mut_ptr() as *mut Fraction;
    let mut k = 0usize;
    while k + 8 <= out.len() && 2 * (first_out + k) + 16 <= plen {
        let src = prev.as_ptr().add(2 * (first_out + k));
        let (p0, q0) = load_frac8(src, idx01, idx23);
        let (p1, q1) = load_frac8(src.add(8), idx01, idx23);
        let (pl, pr) = deinterleave_fq4x8(p0, p1, idx_even, idx_odd);
        let (ql, qr) = deinterleave_fq4x8(q0, q1, idx_even, idx_odd);
        let (p, q) = combine8_ifma(pl, ql, pr, qr, v_mask52, v_k104, v_eps, v_p, v_one);
        store_frac8(dst.add(k), p, q);
        k += 8;
    }
    while k < out.len() {
        let base = 2 * (first_out + k);
        let a = prev[base];
        let b = prev.get(base + 1).copied().unwrap_or(Fraction::ZERO);
        out[k].write(if a == Fraction::ZERO && b == Fraction::ZERO {
            Fraction::ZERO
        } else {
            super::combine(a, b)
        });
        k += 1;
    }
}

/// Build two consecutive tree levels (`mid_out` and `top_out`) from `prev` in a single pass using
/// 8-lane IFMA Karatsuba-9.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn build_two_levels_chunk_ifma(
    prev: &[Fraction],
    top_first: usize,
    mid_out: &mut [core::mem::MaybeUninit<Fraction>],
    top_out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);

    let plen = prev.len();
    let mlen = mid_out.len();
    let mid_ptr = mid_out.as_mut_ptr() as *mut Fraction;
    let top_ptr = top_out.as_mut_ptr() as *mut Fraction;
    let mut t = 0usize;
    while t + 8 <= top_out.len() && 2 * t + 16 <= mlen && 4 * (top_first + t) + 32 <= plen {
        let src = prev.as_ptr().add(4 * (top_first + t));
        let (p0, q0) = load_frac8(src, idx01, idx23);
        let (p1, q1) = load_frac8(src.add(8), idx01, idx23);
        let (pl0, pr0) = deinterleave_fq4x8(p0, p1, idx_even, idx_odd);
        let (ql0, qr0) = deinterleave_fq4x8(q0, q1, idx_even, idx_odd);
        let (mp0, mq0) = combine8_ifma(pl0, ql0, pr0, qr0, v_mask52, v_k104, v_eps, v_p, v_one);
        store_frac8(mid_ptr.add(2 * t), mp0, mq0);

        let (p2, q2) = load_frac8(src.add(16), idx01, idx23);
        let (p3, q3) = load_frac8(src.add(24), idx01, idx23);
        let (pl1, pr1) = deinterleave_fq4x8(p2, p3, idx_even, idx_odd);
        let (ql1, qr1) = deinterleave_fq4x8(q2, q3, idx_even, idx_odd);
        let (mp1, mq1) = combine8_ifma(pl1, ql1, pr1, qr1, v_mask52, v_k104, v_eps, v_p, v_one);
        store_frac8(mid_ptr.add(2 * t + 8), mp1, mq1);

        let (tpl, tpr) = deinterleave_fq4x8(mp0, mp1, idx_even, idx_odd);
        let (tql, tqr) = deinterleave_fq4x8(mq0, mq1, idx_even, idx_odd);
        let (tp, tq) = combine8_ifma(tpl, tql, tpr, tqr, v_mask52, v_k104, v_eps, v_p, v_one);
        store_frac8(top_ptr.add(t), tp, tq);
        t += 8;
    }
    while t < top_out.len() {
        let m0_idx = 2 * t;
        let p0_base = 4 * (top_first + t);
        let a0 = prev[p0_base];
        let b0 = prev.get(p0_base + 1).copied().unwrap_or(Fraction::ZERO);
        let m0 = if a0 == Fraction::ZERO && b0 == Fraction::ZERO {
            Fraction::ZERO
        } else {
            super::combine(a0, b0)
        };
        mid_out[m0_idx].write(m0);
        let m1 = if m0_idx + 1 < mlen {
            let a1 = prev[p0_base + 2];
            let b1 = prev.get(p0_base + 3).copied().unwrap_or(Fraction::ZERO);
            let v = if a1 == Fraction::ZERO && b1 == Fraction::ZERO {
                Fraction::ZERO
            } else {
                super::combine(a1, b1)
            };
            mid_out[m0_idx + 1].write(v);
            v
        } else {
            Fraction::ZERO
        };
        top_out[t].write(if m0 == Fraction::ZERO && m1 == Fraction::ZERO {
            Fraction::ZERO
        } else {
            super::combine(m0, m1)
        });
        t += 1;
    }
}

/// Compute `out.len()` `[sum e_b p_L, sum e_b p_R, sum e_b q_L, sum e_b q_R]` blocks from
/// `vals` (`block = 2 << rs.len()` fractions per output) via 8-lane IFMA multilinear lerp
/// (2 output blocks per SIMD pass). Supports `rs.len() == 1` and `rs.len() == 2`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn block_sums_lerp_ifma(
    vals: &[Fraction],
    rs: &[Fq4],
    out: &mut [core::mem::MaybeUninit<[Fq4; 4]>],
) {
    debug_assert!(rs.len() == 1 || rs.len() == 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);

    let r0c = Fq4ConstIfma::new(rs[0]);
    let dst = out.as_mut_ptr() as *mut Fq4;
    let mut k = 0usize;
    if rs.len() == 1 {
        debug_assert!(vals.len() >= 4 * out.len());
        while k + 2 <= out.len() {
            let p0 = vals.as_ptr().add(4 * k) as *const Fq4;
            let p1 = vals.as_ptr().add(4 * k + 4) as *const Fq4;
            let v0 = load_fq4x8_two4(p0, p1, idx01, idx23);
            let v1 = load_fq4x8_two4(p0.add(4), p1.add(4), idx01, idx23);
            let d = fq4x8_sub(v1, v0, v_eps);
            let prod = fq4x8_mul_const(d, &r0c, v_mask52, v_k104, v_eps, v_p, v_one);
            let res = fq4x8_add(v0, prod, v_eps, v_p);
            let swapped = [
                _mm512_permutex_epi64::<0xD8>(res[0]),
                _mm512_permutex_epi64::<0xD8>(res[1]),
                _mm512_permutex_epi64::<0xD8>(res[2]),
                _mm512_permutex_epi64::<0xD8>(res[3]),
            ];
            store_fq4x8(dst.add(4 * k), swapped);
            k += 2;
        }
        if k < out.len() {
            let ch = &vals[4 * k..4 * k + 4];
            let r0 = rs[0];
            out[k].write([
                lerp(ch[0].numerator, ch[2].numerator, r0),
                lerp(ch[1].numerator, ch[3].numerator, r0),
                lerp(ch[0].denominator, ch[2].denominator, r0),
                lerp(ch[1].denominator, ch[3].denominator, r0),
            ]);
        }
    } else {
        debug_assert!(vals.len() >= 8 * out.len());
        let r1c = Fq4ConstIfma::new(rs[1]);
        while k + 2 <= out.len() {
            let p0 = vals.as_ptr().add(8 * k) as *const Fq4;
            let p1 = vals.as_ptr().add(8 * k + 8) as *const Fq4;
            let v0 = load_fq4x8_two4(p0, p1, idx01, idx23);
            let v1 = load_fq4x8_two4(p0.add(4), p1.add(4), idx01, idx23);
            let l0 = fq4x8_add(
                v0,
                fq4x8_mul_const(fq4x8_sub(v1, v0, v_eps), &r0c, v_mask52, v_k104, v_eps, v_p, v_one),
                v_eps,
                v_p,
            );
            let v2 = load_fq4x8_two4(p0.add(8), p1.add(8), idx01, idx23);
            let v3 = load_fq4x8_two4(p0.add(12), p1.add(12), idx01, idx23);
            let l1 = fq4x8_add(
                v2,
                fq4x8_mul_const(fq4x8_sub(v3, v2, v_eps), &r0c, v_mask52, v_k104, v_eps, v_p, v_one),
                v_eps,
                v_p,
            );
            let res = fq4x8_add(
                l0,
                fq4x8_mul_const(fq4x8_sub(l1, l0, v_eps), &r1c, v_mask52, v_k104, v_eps, v_p, v_one),
                v_eps,
                v_p,
            );
            let swapped = [
                _mm512_permutex_epi64::<0xD8>(res[0]),
                _mm512_permutex_epi64::<0xD8>(res[1]),
                _mm512_permutex_epi64::<0xD8>(res[2]),
                _mm512_permutex_epi64::<0xD8>(res[3]),
            ];
            store_fq4x8(dst.add(4 * k), swapped);
            k += 2;
        }
        if k < out.len() {
            let ch = &vals[8 * k..8 * k + 8];
            let (r0, r1) = (rs[0], rs[1]);
            out[k].write([
                lerp(lerp(ch[0].numerator, ch[2].numerator, r0), lerp(ch[4].numerator, ch[6].numerator, r0), r1),
                lerp(lerp(ch[1].numerator, ch[3].numerator, r0), lerp(ch[5].numerator, ch[7].numerator, r0), r1),
                lerp(lerp(ch[0].denominator, ch[2].denominator, r0), lerp(ch[4].denominator, ch[6].denominator, r0), r1),
                lerp(lerp(ch[1].denominator, ch[3].denominator, r0), lerp(ch[5].denominator, ch[7].denominator, r0), r1),
            ]);
        }
    }
}

/// `r += a * e` for `a < 2^38` in every lane and a broadcast canonical `e = lo + 2^52 hi`:
/// `a * hi < 2^50 < 2^52`, so the high limb of `a * hi` is always zero.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn mac_small2(r0: &mut __m512i, r1: &mut __m512i, a: __m512i, lo: __m512i, hi: __m512i) {
    *r0 = _mm512_madd52lo_epu64(*r0, a, lo);
    *r1 = _mm512_madd52hi_epu64(*r1, a, lo);
    *r1 = _mm512_madd52lo_epu64(*r1, a, hi);
}

/// `r += a * e` for `a < 2^52` in every lane and a broadcast canonical `e = lo + 2^52 hi`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn mac_small3(
    r0: &mut __m512i,
    r1: &mut __m512i,
    r2: &mut __m512i,
    a: __m512i,
    lo: __m512i,
    hi: __m512i,
) {
    *r0 = _mm512_madd52lo_epu64(*r0, a, lo);
    *r1 = _mm512_madd52hi_epu64(*r1, a, lo);
    *r1 = _mm512_madd52lo_epu64(*r1, a, hi);
    *r2 = _mm512_madd52hi_epu64(*r2, a, hi);
}

/// Store 8 `[Fq4; 4]` entries (`w[j]` = component `j` across 8 lanes `l = 0..8`) into
/// `dst.add(l * stride_entries)` using two 512-bit stores per entry.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_entry4x8_strided(dst: *mut [Fq4; 4], stride_entries: usize, w: &[Fq4x8; 4]) {
    let c0 = pack_fq4x8_pairs(w[0]);
    let c1 = pack_fq4x8_pairs(w[1]);
    let c2 = pack_fq4x8_pairs(w[2]);
    let c3 = pack_fq4x8_pairs(w[3]);

    for g in 0..4 {
        let p_even = dst.add(2 * g * stride_entries) as *mut __m512i;
        let p_odd = dst.add((2 * g + 1) * stride_entries) as *mut __m512i;
        _mm512_storeu_si512(p_even, _mm512_shuffle_i64x2::<0x44>(c0[g], c1[g]));
        _mm512_storeu_si512(p_even.add(1), _mm512_shuffle_i64x2::<0x44>(c2[g], c3[g]));
        _mm512_storeu_si512(p_odd, _mm512_shuffle_i64x2::<0xEE>(c0[g], c1[g]));
        _mm512_storeu_si512(p_odd.add(1), _mm512_shuffle_i64x2::<0xEE>(c2[g], c3[g]));
    }
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_mac_3limb(
    r0: &mut __m512i,
    r1: &mut __m512i,
    r2: &mut __m512i,
    u0: __m512i,
    u1: __m512i,
    v0: __m512i,
    v1: __m512i,
) {
    *r0 = _mm512_madd52lo_epu64(*r0, u0, v0);
    *r1 = _mm512_madd52hi_epu64(*r1, u0, v0);
    *r1 = _mm512_madd52lo_epu64(*r1, u0, v1);
    *r2 = _mm512_madd52hi_epu64(*r2, u0, v1);
    *r1 = _mm512_madd52lo_epu64(*r1, u1, v0);
    *r2 = _mm512_madd52hi_epu64(*r2, u1, v0);
    *r2 = _mm512_madd52lo_epu64(*r2, u1, v1);
}

/// Reduce 8 lanes of `r0 + r1 * 2^52 + r2 * 2^104` modulo `P` into canonical `[0, P)`.
/// Exact for up to 8 accumulated products of `< 2^64` operands (`r0 < 2^55`, `r1 < 2^57`,
/// `r2 < 2^27`, so `t1 >> 12 < 2^46 < 2^52`).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn reduce3_f8(
    r0: __m512i,
    r1: __m512i,
    r2: __m512i,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> __m512i {
    let zero = _mm512_setzero_si512();
    let t0 = _mm512_madd52lo_epu64(r0, r2, v_k104);
    let t1 = _mm512_madd52hi_epu64(r1, r2, v_k104);
    let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64::<52>(t0));
    let t0 = _mm512_and_si512(t0, v_mask52);

    let lo64 = _mm512_or_si512(t0, _mm512_slli_epi64::<52>(t1));
    let hi = _mm512_srli_epi64::<12>(t1);

    let e0 = _mm512_madd52lo_epu64(zero, hi, v_eps);
    let e1 = _mm512_madd52hi_epu64(zero, hi, v_eps);
    let e_lo64 = _mm512_or_si512(e0, _mm512_slli_epi64::<52>(e1));
    let e_hi = _mm512_srli_epi64::<12>(e1);

    let s1 = _mm512_add_epi64(lo64, e_lo64);
    let c1 = _mm512_cmplt_epu64_mask(s1, lo64);
    let hi2 = _mm512_mask_add_epi64(e_hi, c1, e_hi, v_one);

    let fold2 = _mm512_madd52lo_epu64(zero, hi2, v_eps);
    let s2 = _mm512_add_epi64(s1, fold2);
    let c2 = _mm512_cmplt_epu64_mask(s2, s1);
    let s3 = _mm512_mask_add_epi64(s2, c2, s2, v_eps);
    let ge = _mm512_cmpge_epu64_mask(s3, v_p);
    _mm512_mask_sub_epi64(s3, ge, s3, v_p)
}

/// Split eight `Fq4` power-basis lanes into the nine 52-bit-limb Karatsuba channels
/// `[a0, a1, a0+a1, a2, a3, a2+a3, a0+a2, a1+a3, a0+a1+a2+a3]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn kara9_splits_f8(
    a: Fq4x8,
    v_mask52: __m512i,
    v_eps: __m512i,
) -> [(__m512i, __m512i); 9] {
    let p01 = add_lazy_f8(a[0], a[1], v_eps);
    let p23 = add_lazy_f8(a[2], a[3], v_eps);
    let p02 = add_lazy_f8(a[0], a[2], v_eps);
    let p13 = add_lazy_f8(a[1], a[3], v_eps);
    let p0123 = add_lazy_f8(add_lazy_f8(p01, a[2], v_eps), a[3], v_eps);
    [
        split52(a[0], v_mask52),
        split52(a[1], v_mask52),
        split52(p01, v_mask52),
        split52(a[2], v_mask52),
        split52(a[3], v_mask52),
        split52(p23, v_mask52),
        split52(p02, v_mask52),
        split52(p13, v_mask52),
        split52(p0123, v_mask52),
    ]
}

/// Recombine nine unreduced 3-limb Karatsuba channels (each holding at most two accumulated
/// base-field products) into four canonical power-basis coordinates `[1, v, u, u*v]` with only
/// four modular reductions.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn kara9_fold_ifma(
    c: &[(__m512i, __m512i, __m512i); 9],
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let b0 = _mm512_set1_epi64(KARA_BIAS0 as i64);
    let b1 = _mm512_set1_epi64(KARA_BIAS1 as i64);
    let b2 = _mm512_set1_epi64(KARA_BIAS2 as i64);
    let add3 = |x: (__m512i, __m512i, __m512i), y: (__m512i, __m512i, __m512i)| {
        (
            _mm512_add_epi64(x.0, y.0),
            _mm512_add_epi64(x.1, y.1),
            _mm512_add_epi64(x.2, y.2),
        )
    };
    let sub3 = |x: (__m512i, __m512i, __m512i), y: (__m512i, __m512i, __m512i)| {
        (
            _mm512_sub_epi64(x.0, y.0),
            _mm512_sub_epi64(x.1, y.1),
            _mm512_sub_epi64(x.2, y.2),
        )
    };
    let mul3 = |x: (__m512i, __m512i, __m512i)| {
        let two = add3(x, x);
        add3(two, x)
    };
    let bias = (b0, b1, b2);

    let c01 = add3(c[0], c[1]);
    let c34 = add3(c[3], c[4]);
    let c34x3 = mul3(c34);
    let c14x3 = mul3(add3(c[1], c[4]));

    // R0 = c0 + 3*(c3 + c7) - 3*(c1 + c4)
    let r0 = sub3(add3(add3(c[0], mul3(add3(c[3], c[7]))), bias), c14x3);
    // R1 = c2 + 3*c5 - (c0 + c1 + 3*(c3 + c4))
    let r1 = sub3(add3(add3(c[2], mul3(c[5])), bias), add3(c01, c34x3));
    // R2 = c1 + c6 + 3*c4 - (c0 + c3)
    let r2 = sub3(add3(add3(add3(c[1], c[6]), mul3(c[4])), bias), add3(c[0], c[3]));
    // R3 = c8 + c0 + c1 + c3 + c4 - (c2 + c5 + c6 + c7)
    let r3 = sub3(
        add3(add3(c[8], add3(c01, c34)), bias),
        add3(add3(c[2], c[5]), add3(c[6], c[7])),
    );

    [
        reduce3_f8(r0.0, r0.1, r0.2, v_mask52, v_k104, v_eps, v_p, v_one),
        reduce3_f8(r1.0, r1.1, r1.2, v_mask52, v_k104, v_eps, v_p, v_one),
        reduce3_f8(r2.0, r2.1, r2.2, v_mask52, v_k104, v_eps, v_p, v_one),
        reduce3_f8(r3.0, r3.1, r3.2, v_mask52, v_k104, v_eps, v_p, v_one),
    ]
}

/// Pre-split nine-channel Karatsuba representation of a broadcast `Fq4` constant.
struct Fq4ConstIfma {
    ql: [__m512i; 9],
    qh: [__m512i; 9],
}

impl Fq4ConstIfma {
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn new(q: Fq4) -> Self {
        let f = [q.c0.c0, q.c1.c0, q.c0.c1, q.c1.c1];
        let f01 = f[0].add(f[1]);
        let f23 = f[2].add(f[3]);
        let f02 = f[0].add(f[2]);
        let f13 = f[1].add(f[3]);
        let f0123 = f01.add(f23);
        let ch = [
            f[0].0, f[1].0, f01.0, f[2].0, f[3].0, f23.0, f02.0, f13.0, f0123.0,
        ];
        Self {
            ql: core::array::from_fn(|k| _mm512_set1_epi64((ch[k] & MASK52) as i64)),
            qh: core::array::from_fn(|k| _mm512_set1_epi64((ch[k] >> 52) as i64)),
        }
    }
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fq4x8_mul_const_splits(
    ps: &[(__m512i, __m512i); 9],
    c: &Fq4ConstIfma,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let z = _mm512_setzero_si512();
    let mut ch = [(z, z, z); 9];
    for k in 0..9 {
        let (mut r0, mut r1, mut r2) = (z, z, z);
        ifma_mac_3limb(&mut r0, &mut r1, &mut r2, ps[k].0, ps[k].1, c.ql[k], c.qh[k]);
        ch[k] = (r0, r1, r2);
    }
    kara9_fold_ifma(&ch, v_mask52, v_k104, v_eps, v_p, v_one)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn fq4x8_mul_const(
    p: Fq4x8,
    c: &Fq4ConstIfma,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let ps = kara9_splits_f8(p, v_mask52, v_eps);
    fq4x8_mul_const_splits(&ps, c, v_mask52, v_k104, v_eps, v_p, v_one)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fq4x8_mul_splits(
    ps: &[(__m512i, __m512i); 9],
    qs: &[(__m512i, __m512i); 9],
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let z = _mm512_setzero_si512();
    let mut ch = [(z, z, z); 9];
    for k in 0..9 {
        let (mut r0, mut r1, mut r2) = (z, z, z);
        ifma_mac_3limb(&mut r0, &mut r1, &mut r2, ps[k].0, ps[k].1, qs[k].0, qs[k].1);
        ch[k] = (r0, r1, r2);
    }
    kara9_fold_ifma(&ch, v_mask52, v_k104, v_eps, v_p, v_one)
}

/// Eight-lane Karatsuba-9 dual product `a0 * b0 + a1 * b1` using pre-split `b0_k`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fq4x8_mul2_sum_splits(
    a0_k: &[(__m512i, __m512i); 9],
    b0_k: &[(__m512i, __m512i); 9],
    a1_k: &[(__m512i, __m512i); 9],
    b1_k: &[(__m512i, __m512i); 9],
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let z = _mm512_setzero_si512();
    let mut ch = [(z, z, z); 9];
    for k in 0..9 {
        let (mut r0, mut r1, mut r2) = (z, z, z);
        ifma_mac_3limb(&mut r0, &mut r1, &mut r2, a0_k[k].0, a0_k[k].1, b0_k[k].0, b0_k[k].1);
        ifma_mac_3limb(&mut r0, &mut r1, &mut r2, a1_k[k].0, a1_k[k].1, b1_k[k].0, b1_k[k].1);
        ch[k] = (r0, r1, r2);
    }
    kara9_fold_ifma(&ch, v_mask52, v_k104, v_eps, v_p, v_one)
}

#[repr(C, align(64))]
struct IfmaFq4ProdAcc {
    a0: [[u64; 8]; 9],
    a1: [[u64; 8]; 9],
    a2: [[u64; 8]; 9],
    flushed: [F; 9],
    count: u32,
}

impl IfmaFq4ProdAcc {
    #[inline]
    fn new() -> Self {
        Self {
            a0: [[0u64; 8]; 9],
            a1: [[0u64; 8]; 9],
            a2: [[0u64; 8]; 9],
            flushed: [F::ZERO; 9],
            count: 0,
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        for ch in 0..9 {
            let mut sum = 0u128;
            for lane in 0..8 {
                sum += (self.a0[ch][lane] as u128)
                    + ((self.a1[ch][lane] as u128) << 52)
                    + (self.a2[ch][lane] as u128) * (K104 as u128);
            }
            self.flushed[ch] = self.flushed[ch].add(F(reduce128_pub(sum)));
            self.a0[ch] = [0u64; 8];
            self.a1[ch] = [0u64; 8];
            self.a2[ch] = [0u64; 8];
        }
        self.count = 0;
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac8_splits(
        &mut self,
        pa: &[(__m512i, __m512i); 9],
        b: Fq4x8,
        v_mask52: __m512i,
        v_eps: __m512i,
    ) {
        let pb = kara9_splits_f8(b, v_mask52, v_eps);
        for ch in 0..9 {
            let mut r0 = _mm512_load_si512(self.a0[ch].as_ptr() as *const __m512i);
            let mut r1 = _mm512_load_si512(self.a1[ch].as_ptr() as *const __m512i);
            let mut r2 = _mm512_load_si512(self.a2[ch].as_ptr() as *const __m512i);
            ifma_mac_3limb(&mut r0, &mut r1, &mut r2, pa[ch].0, pa[ch].1, pb[ch].0, pb[ch].1);
            _mm512_store_si512(self.a0[ch].as_mut_ptr() as *mut __m512i, r0);
            _mm512_store_si512(self.a1[ch].as_mut_ptr() as *mut __m512i, r1);
            _mm512_store_si512(self.a2[ch].as_mut_ptr() as *mut __m512i, r2);
        }

        self.count += 1;
        if self.count == IFMA_FLUSH_LIMIT {
            self.flush();
        }
    }

    #[inline]
    fn reduce(mut self) -> Fq4 {
        if self.count > 0 {
            self.flush();
        }
        let c = self.flushed;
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

/// Eight-lane AVX-512 IFMA GKR cubic summand accumulator with single-reduction dual products.
pub(crate) struct GkrSummandIfma8 {
    acc: [IfmaFq4ProdAcc; 3],
    alpha: Fq4ConstIfma,
}

impl GkrSummandIfma8 {
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new(alpha: Fq4) -> Self {
        Self {
            acc: [IfmaFq4ProdAcc::new(), IfmaFq4ProdAcc::new(), IfmaFq4ProdAcc::new()],
            alpha: Fq4ConstIfma::new(alpha),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accum_t(
        &mut self,
        t: usize,
        pe: &[(__m512i, __m512i); 9],
        v: &[Fq4x8; 4],
        v_mask52: __m512i,
        v_k104: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
        v_one: __m512i,
    ) {
        let v3_k = kara9_splits_f8(v[3], v_mask52, v_eps);
        let aq = fq4x8_mul_const_splits(&v3_k, &self.alpha, v_mask52, v_k104, v_eps, v_p, v_one);
        let w = fq4x8_add(v[1], aq, v_eps, v_p);
        let v0_k = kara9_splits_f8(v[0], v_mask52, v_eps);
        let v2_k = kara9_splits_f8(v[2], v_mask52, v_eps);
        let w_k = kara9_splits_f8(w, v_mask52, v_eps);
        let sum_pq =
            fq4x8_mul2_sum_splits(&v0_k, &v3_k, &v2_k, &w_k, v_mask52, v_k104, v_eps, v_p, v_one);
        self.acc[t].mac8_splits(pe, sum_pq, v_mask52, v_eps);
    }

    /// Accumulate eight pairs already in SoA `Fq4x8` register form.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add8_soa(
        &mut self,
        ev: Fq4x8,
        a: &[Fq4x8; 4],
        b: &[Fq4x8; 4],
        skip1: bool,
        v_mask52: __m512i,
        v_k104: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
        v_one: __m512i,
    ) {
        let pe = kara9_splits_f8(ev, v_mask52, v_eps);
        self.accum_t(0, &pe, a, v_mask52, v_k104, v_eps, v_p, v_one);
        if !skip1 {
            self.accum_t(1, &pe, b, v_mask52, v_k104, v_eps, v_p, v_one);
        }
        let c = [
            fq4x8_sub(fq4x8_add(b[0], b[0], v_eps, v_p), a[0], v_eps),
            fq4x8_sub(fq4x8_add(b[1], b[1], v_eps, v_p), a[1], v_eps),
            fq4x8_sub(fq4x8_add(b[2], b[2], v_eps, v_p), a[2], v_eps),
            fq4x8_sub(fq4x8_add(b[3], b[3], v_eps, v_p), a[3], v_eps),
        ];
        self.accum_t(2, &pe, &c, v_mask52, v_k104, v_eps, v_p, v_one);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn add8(
        &mut self,
        e: &[Fq4; 8],
        v0: &[[Fq4; 8]; 4],
        v1: &[[Fq4; 8]; 4],
        skip1: bool,
    ) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let ev = load_fq4x8(e.as_ptr(), idx01, idx23);
        let a: [Fq4x8; 4] = core::array::from_fn(|j| load_fq4x8(v0[j].as_ptr(), idx01, idx23));
        let b: [Fq4x8; 4] = core::array::from_fn(|j| load_fq4x8(v1[j].as_ptr(), idx01, idx23));
        self.add8_soa(ev, &a, &b, skip1, v_mask52, v_k104, v_eps, v_p, v_one);
    }

    pub(crate) fn take(&mut self) -> [Fq4; 3] {
        core::array::from_fn(|t| core::mem::replace(&mut self.acc[t], IfmaFq4ProdAcc::new()).reduce())
    }
}

/// Evaluate the GKR cubic round summand over `pairs_cnt` pairs in `elems[..n_elems]` (padding a
/// trailing odd entry with [`PAD`]) weighted by `eq_lo[..pairs_cnt]`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn eval_block_ifma(
    elems: &[[Fq4; 4]],
    n_elems: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(n_elems <= elems.len() && pairs_cnt <= n_elems.div_ceil(2) + 1);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let mut kern = GkrSummandIfma8::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut u = 0usize;
    let base_ptr = elems.as_ptr() as *const Fq4;

    while u + 8 <= pairs_cnt && 2 * (u + 8) <= n_elems {
        let ep = eq_lo.as_ptr().add(u);
        for l in 0..8 {
            ei = ei.add(*ep.add(l));
        }
        let ev = load_fq4x8(ep, idx01, idx23);
        let p0 = base_ptr.add(8 * u);
        let a: [Fq4x8; 4] =
            core::array::from_fn(|j| load_fq4x8_strided(p0.add(j), 8, idx01, idx23));
        let b: [Fq4x8; 4] =
            core::array::from_fn(|j| load_fq4x8_strided(p0.add(4 + j), 8, idx01, idx23));
        kern.add8_soa(ev, &a, &b, skip1, v_mask52, v_k104, v_eps, v_p, v_one);
        u += 8;
    }

    let mut gi = kern.take();
    while u < pairs_cnt {
        let e = eq_lo[u];
        ei = ei.add(e);
        let v0 = if 2 * u < n_elems { elems[2 * u] } else { PAD };
        let v1 = if 2 * u + 1 < n_elems { elems[2 * u + 1] } else { PAD };
        let v2: [Fq4; 4] = core::array::from_fn(|j| v1[j] + v1[j] - v0[j]);
        gi[0] = gi[0] + summand(alpha, e, v0);
        if !skip1 {
            gi[1] = gi[1] + summand(alpha, e, v1);
        }
        gi[2] = gi[2] + summand(alpha, e, v2);
        u += 1;
    }
    (gi, ei)
}

/// Fused single-pass multilinear bind + next-round summand evaluation for one `SplitEq` `hi`-block
/// covering next-round pair indices `u_base .. u_base + eq_lo.len()`.
///
/// Reads `src[4 * u_base ..]` (clamped to `n_src` with [`PAD`]), writes folded entries into
/// `dst_block` (`dst[2 * u_base .. (2 * (u_base + eq_lo.len())).min(half)]`), and accumulates the
/// cubic round summands directly from ZMM registers.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gkr_bind_and_eval_block_ifma(
    src: &[[Fq4; 4]],
    n_src: usize,
    r: Fq4,
    dst_block: &mut [[Fq4; 4]],
    u_base: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    let half = n_src.div_ceil(2);
    let dst_elem_lo = 2 * u_base;
    debug_assert!(n_src <= src.len());
    debug_assert_eq!(dst_block.len(), (2 * (u_base + pairs_cnt)).min(half).saturating_sub(dst_elem_lo));

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rc = Fq4ConstIfma::new(r);
    let mut kern = GkrSummandIfma8::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = dst_block.as_mut_ptr();

    while off + 8 <= pairs_cnt && 4 * (u_base + off + 8) <= n_src {
        let u = u_base + off;
        let p_src = src_ptr.add(16 * u);
        let z = _mm512_setzero_si512();
        let mut w0 = [[z; 4]; 4];
        let mut w1 = [[z; 4]; 4];

        for j in 0..4 {
            let s0 = load_fq4x8_strided(p_src.add(j), 16, idx01, idx23);
            let s1 = load_fq4x8_strided(p_src.add(4 + j), 16, idx01, idx23);
            let d0 = fq4x8_mul_const(fq4x8_sub(s1, s0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w0[j] = fq4x8_add(s0, d0, v_eps, v_p);

            let s2 = load_fq4x8_strided(p_src.add(8 + j), 16, idx01, idx23);
            let s3 = load_fq4x8_strided(p_src.add(12 + j), 16, idx01, idx23);
            let d1 = fq4x8_mul_const(fq4x8_sub(s3, s2, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w1[j] = fq4x8_add(s2, d1, v_eps, v_p);
        }

        store_entry4x8_strided(dst_ptr.add(2 * off), 2, &w0);
        store_entry4x8_strided(dst_ptr.add(2 * off + 1), 2, &w1);

        let ep = eq_lo.as_ptr().add(off);
        for l in 0..8 {
            ei = ei.add(*ep.add(l));
        }
        let ev = load_fq4x8(ep, idx01, idx23);
        kern.add8_soa(ev, &w0, &w1, skip1, v_mask52, v_k104, v_eps, v_p, v_one);
        off += 8;
    }

    let mut gi = kern.take();
    let fold_one = |k: usize| -> [Fq4; 4] {
        let a = src[2 * k];
        let b = if 2 * k + 1 < n_src { src[2 * k + 1] } else { PAD };
        core::array::from_fn(|j| lerp(a[j], b[j], r))
    };
    while off < pairs_cnt {
        let u = u_base + off;
        let k0 = 2 * u;
        let w0 = if k0 < half {
            let v = fold_one(k0);
            dst_block[k0 - dst_elem_lo] = v;
            v
        } else {
            PAD
        };
        let w1 = if k0 + 1 < half {
            let v = fold_one(k0 + 1);
            dst_block[k0 + 1 - dst_elem_lo] = v;
            v
        } else {
            PAD
        };
        let e = eq_lo[off];
        ei = ei.add(e);
        let w2: [Fq4; 4] = core::array::from_fn(|j| w1[j] + w1[j] - w0[j]);
        gi[0] = gi[0] + summand(alpha, e, w0);
        if !skip1 {
            gi[1] = gi[1] + summand(alpha, e, w1);
        }
        gi[2] = gi[2] + summand(alpha, e, w2);
        off += 1;
    }
    (gi, ei)
}

/// Fused in-place split-half fold `a[k] = lerp(a[k], b[k], r)` + round summand evaluation for one
/// `SplitEq` `hi`-block (`a.len() == b.len() <= 2 * eq_lo.len()`).
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn gkr_fold_two_and_eval_block_ifma(
    a: &mut [[Fq4; 4]],
    b: &[[Fq4; 4]],
    r: Fq4,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let n = a.len();
    let pairs_cnt = eq_lo.len();
    debug_assert_eq!(n, b.len());

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rc = Fq4ConstIfma::new(r);
    let mut kern = GkrSummandIfma8::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let pa = a.as_mut_ptr();
    let pb = b.as_ptr() as *const Fq4;

    while off + 8 <= pairs_cnt && 2 * (off + 8) <= n {
        let pa_f = pa.add(2 * off) as *const Fq4;
        let pb_f = pb.add(8 * off);
        let z = _mm512_setzero_si512();
        let mut w0 = [[z; 4]; 4];
        let mut w1 = [[z; 4]; 4];

        for j in 0..4 {
            let a0 = load_fq4x8_strided(pa_f.add(j), 8, idx01, idx23);
            let b0 = load_fq4x8_strided(pb_f.add(j), 8, idx01, idx23);
            let d0 = fq4x8_mul_const(fq4x8_sub(b0, a0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w0[j] = fq4x8_add(a0, d0, v_eps, v_p);

            let a1 = load_fq4x8_strided(pa_f.add(4 + j), 8, idx01, idx23);
            let b1 = load_fq4x8_strided(pb_f.add(4 + j), 8, idx01, idx23);
            let d1 = fq4x8_mul_const(fq4x8_sub(b1, a1, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w1[j] = fq4x8_add(a1, d1, v_eps, v_p);
        }

        store_entry4x8_strided(pa.add(2 * off), 2, &w0);
        store_entry4x8_strided(pa.add(2 * off + 1), 2, &w1);

        let ep = eq_lo.as_ptr().add(off);
        for l in 0..8 {
            ei = ei.add(*ep.add(l));
        }
        let ev = load_fq4x8(ep, idx01, idx23);
        kern.add8_soa(ev, &w0, &w1, skip1, v_mask52, v_k104, v_eps, v_p, v_one);
        off += 8;
    }

    let mut gi = kern.take();
    while off < pairs_cnt {
        let k0 = 2 * off;
        let w0 = if k0 < n {
            let v = core::array::from_fn(|j| lerp(a[k0][j], b[k0][j], r));
            a[k0] = v;
            v
        } else {
            PAD
        };
        let w1 = if k0 + 1 < n {
            let v = core::array::from_fn(|j| lerp(a[k0 + 1][j], b[k0 + 1][j], r));
            a[k0 + 1] = v;
            v
        } else {
            PAD
        };
        let e = eq_lo[off];
        ei = ei.add(e);
        let w2: [Fq4; 4] = core::array::from_fn(|j| w1[j] + w1[j] - w0[j]);
        gi[0] = gi[0] + summand(alpha, e, w0);
        if !skip1 {
            gi[1] = gi[1] + summand(alpha, e, w1);
        }
        gi[2] = gi[2] + summand(alpha, e, w2);
        off += 1;
    }
    (gi, ei)
}

/// Multilinear pair bind `out[k] = src[2k] + r * (src[2k+1] - src[2k])` using Karatsuba-9 IFMA.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn gkr_fold_pairs_ifma(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);
    let pairs = out.len().min(src.len() / 2);
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = out.as_mut_ptr();
    let mut k = 0usize;
    while k + 8 <= pairs {
        let p = src_ptr.add(8 * k);
        let z = _mm512_setzero_si512();
        let mut w = [[z; 4]; 4];
        for j in 0..4 {
            let a = load_fq4x8_strided(p.add(j), 8, idx01, idx23);
            let b = load_fq4x8_strided(p.add(4 + j), 8, idx01, idx23);
            let d = fq4x8_mul_const(fq4x8_sub(b, a, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w[j] = fq4x8_add(a, d, v_eps, v_p);
        }
        store_entry4x8_strided(dst_ptr.add(k), 1, &w);
        k += 8;
    }
    while k < pairs {
        let a = src[2 * k];
        let b = src[2 * k + 1];
        out[k] = core::array::from_fn(|j| lerp(a[j], b[j], r));
        k += 1;
    }
}

/// In-place split-half multilinear bind `a[k] = a[k] + r * (b[k] - a[k])` using Karatsuba-9 IFMA.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn gkr_fold_two_in_place_ifma(a: &mut [[Fq4; 4]], b: &[[Fq4; 4]], r: Fq4) {
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);
    let n = a.len().min(b.len());
    let pa = a.as_mut_ptr();
    let pb = b.as_ptr() as *const Fq4;
    let mut k = 0usize;
    while k + 8 <= n {
        let pa_f = pa.add(k) as *const Fq4;
        let pb_f = pb.add(4 * k);
        let z = _mm512_setzero_si512();
        let mut w = [[z; 4]; 4];
        for j in 0..4 {
            let va = load_fq4x8_strided(pa_f.add(j), 4, idx01, idx23);
            let vb = load_fq4x8_strided(pb_f.add(j), 4, idx01, idx23);
            let d = fq4x8_mul_const(fq4x8_sub(vb, va, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w[j] = fq4x8_add(va, d, v_eps, v_p);
        }
        store_entry4x8_strided(pa.add(k), 1, &w);
        k += 8;
    }
    while k < n {
        let ak = a[k];
        let bk = b[k];
        a[k] = core::array::from_fn(|j| lerp(ak[j], bk[j], r));
        k += 1;
    }
}

/// Pre-split powers of `gamma` for degree-4 IFMA node evaluation (`Q(X) = X^4 - c3 X^3 + c2 X^2 - c1 X + c0`).
pub(crate) struct GkrGammaLimbsIfma {
    neg_pw1: Fq4Limbs,
    neg_upw1: Fq4Limbs,
    pw2: Fq4Limbs,
    upw2: Fq4Limbs,
    neg_pw3: Fq4Limbs,
    neg_upw3: Fq4Limbs,
    pw4: Fq4x8,
    dpw2: Fq4Limbs,
    udpw2: Fq4Limbs,
    neg_dpw3: Fq4Limbs,
    neg_udpw3: Fq4Limbs,
    dpw4: Fq4x8,
}

impl GkrGammaLimbsIfma {
    /// From `pw[j] = gamma^j` and `dpw[j] = j * gamma^(j - 1)` (`j <= 4`).
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new(pw: &[Fq4], dpw: &[Fq4]) -> Self {
        let limbs = |x: Fq4| -> Fq4Limbs {
            let v = fq4_coords(x);
            core::array::from_fn(|k| {
                (
                    _mm512_set1_epi64((v[k] & MASK52) as i64),
                    _mm512_set1_epi64((v[k] >> 52) as i64),
                )
            })
        };
        let bcast = |x: Fq4| -> Fq4x8 {
            let v = fq4_coords(x);
            core::array::from_fn(|k| _mm512_set1_epi64(v[k] as i64))
        };
        let neg_pw1 = Fq4::ZERO - pw[1];
        let neg_pw3 = Fq4::ZERO - pw[3];
        let neg_dpw3 = Fq4::ZERO - dpw[3];
        Self {
            neg_pw1: limbs(neg_pw1),
            neg_upw1: limbs(mul_u(neg_pw1)),
            pw2: limbs(pw[2]),
            upw2: limbs(mul_u(pw[2])),
            neg_pw3: limbs(neg_pw3),
            neg_upw3: limbs(mul_u(neg_pw3)),
            pw4: bcast(pw[4]),
            dpw2: limbs(dpw[2]),
            udpw2: limbs(mul_u(dpw[2])),
            neg_dpw3: limbs(neg_dpw3),
            neg_udpw3: limbs(mul_u(neg_dpw3)),
            dpw4: bcast(dpw[4]),
        }
    }
}

/// Evaluate eight consecutive degree-4 (level-2) node fractions `(Q'(gamma), Q(gamma))` over
/// `keys[0..32]` directly into SoA `Fq4x8` registers, transposing keys in ZMM registers, skipping
/// the `j = 0` (`Q`) and `j = 1` (`Q'`) multiplications, and using single-limb MACs for `j = 2, 3`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_quartic8(
    keys: *const u32,
    g: &GkrGammaLimbsIfma,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> (Fq4x8, Fq4x8) {
    let z = _mm512_setzero_si512();
    let z0 = _mm512_loadu_si512(keys as *const __m512i);
    let z1 = _mm512_loadu_si512(keys.add(16) as *const __m512i);
    let is_small_x = _mm512_test_epi32_mask(
        _mm512_or_si512(z0, z1),
        _mm512_set1_epi32(super::avx2::SMALL_X_FORBID as i32),
    ) == 0;
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let ev = _mm512_permutex2var_epi64(z0, idx_even, z1);
    let od = _mm512_permutex2var_epi64(z0, idx_odd, z1);

    let v_key_mask = _mm512_set1_epi64(KEY_MASK as i64);
    let v_byte_mask = _mm512_set1_epi64(0xFF);
    let three = |x: __m512i| _mm512_add_epi64(x, _mm512_add_epi64(x, x));

    let quad_from_packed = |pk: __m512i| -> (Fq2x8, Fq2x8) {
        let xa = _mm512_and_si512(pk, v_key_mask);
        let wa = _mm512_and_si512(_mm512_srli_epi64::<PACKED_VALUE_SHIFT>(pk), v_byte_mask);
        let hi = _mm512_srli_epi64::<32>(pk);
        let xb = _mm512_and_si512(hi, v_key_mask);
        let wb = _mm512_srli_epi64::<PACKED_VALUE_SHIFT>(hi);
        let ww = _mm512_mul_epu32(wa, wb);
        (
            [_mm512_add_epi64(xa, xb), _mm512_add_epi64(wa, wb)],
            [
                _mm512_add_epi64(_mm512_mul_epu32(xa, xb), three(ww)),
                _mm512_add_epi64(_mm512_mul_epu32(xa, wb), _mm512_mul_epu32(xb, wa)),
            ],
        )
    };
    let (sa, pa) = quad_from_packed(ev);
    let (sb, pb) = quad_from_packed(od);

    let c2_0 = _mm512_add_epi64(
        _mm512_add_epi64(
            _mm512_mul_epu32(sa[0], sb[0]),
            three(_mm512_mul_epu32(sa[1], sb[1])),
        ),
        _mm512_add_epi64(pa[0], pb[0]),
    );
    let c2_1 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_mul_epu32(sa[0], sb[1]), _mm512_mul_epu32(sa[1], sb[0])),
        _mm512_add_epi64(pa[1], pb[1]),
    );
    let c3_0 = _mm512_add_epi64(sa[0], sb[0]);
    let c3_1 = _mm512_add_epi64(sa[1], sb[1]);

    if is_small_x {
        // For x < 2^14, w < 2^8: c0 < 2^57 < P, c1_pos[0] < 2^45 < 2^52, c1_pos[1] < 8.22e11
        // (so c1_pos[1] * 4095 < 2^52 -> mac_small2), c2_0 < 2^31 < 2^38 -> mac_small2.
        let c0 = [
            _mm512_add_epi64(
                _mm512_mul_epu32(pa[0], pb[0]),
                three(_mm512_mul_epu32(pa[1], pb[1])),
            ),
            _mm512_add_epi64(_mm512_mul_epu32(pa[0], pb[1]), _mm512_mul_epu32(pa[1], pb[0])),
        ];
        let c1_pos = [
            _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epu32(sa[0], pb[0]), _mm512_mul_epu32(sb[0], pa[0])),
                three(_mm512_add_epi64(
                    _mm512_mul_epu32(sa[1], pb[1]),
                    _mm512_mul_epu32(sb[1], pa[1]),
                )),
            ),
            _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epu32(sa[0], pb[1]), _mm512_mul_epu32(sb[0], pa[1])),
                _mm512_add_epi64(_mm512_mul_epu32(sa[1], pb[0]), _mm512_mul_epu32(sb[1], pa[0])),
            ),
        ];

        let mut vq = [z; 4];
        let mut vp = [z; 4];
        for k in 0..4 {
            let (mut q0, mut q1, mut q2) = (z, z, z);
            mac_small3(&mut q0, &mut q1, &mut q2, c1_pos[0], g.neg_pw1[k].0, g.neg_pw1[k].1);
            mac_small2(&mut q0, &mut q1, c1_pos[1], g.neg_upw1[k].0, g.neg_upw1[k].1);
            mac_small2(&mut q0, &mut q1, c2_0, g.pw2[k].0, g.pw2[k].1);
            mac_small2(&mut q0, &mut q1, c2_1, g.upw2[k].0, g.upw2[k].1);
            mac_small2(&mut q0, &mut q1, c3_0, g.neg_pw3[k].0, g.neg_pw3[k].1);
            mac_small2(&mut q0, &mut q1, c3_1, g.neg_upw3[k].0, g.neg_upw3[k].1);
            vq[k] = add_f8(
                reduce3_f8(q0, q1, q2, v_mask52, v_k104, v_eps, v_p, v_one),
                g.pw4[k],
                v_eps,
                v_p,
            );

            let (mut p0, mut p1) = (z, z);
            mac_small2(&mut p0, &mut p1, c2_0, g.dpw2[k].0, g.dpw2[k].1);
            mac_small2(&mut p0, &mut p1, c2_1, g.udpw2[k].0, g.udpw2[k].1);
            mac_small2(&mut p0, &mut p1, c3_0, g.neg_dpw3[k].0, g.neg_dpw3[k].1);
            mac_small2(&mut p0, &mut p1, c3_1, g.neg_udpw3[k].0, g.neg_udpw3[k].1);
            vp[k] = add_f8(
                reduce3_f8(p0, p1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                g.dpw4[k],
                v_eps,
                v_p,
            );
        }
        vq[0] = add_f8(vq[0], c0[0], v_eps, v_p);
        vq[2] = add_f8(vq[2], c0[1], v_eps, v_p);
        vp[0] = sub_f8(vp[0], c1_pos[0], v_eps);
        vp[2] = sub_f8(vp[2], c1_pos[1], v_eps);
        return (vp, vq);
    }

    let mul2 = |acc: &mut [(__m512i, __m512i); 2], a: Fq2x8, b: Fq2x8| {
        let a1t = three(a[1]);
        acc[0].0 = _mm512_madd52lo_epu64(acc[0].0, a[0], b[0]);
        acc[0].1 = _mm512_madd52hi_epu64(acc[0].1, a[0], b[0]);
        acc[0].0 = _mm512_madd52lo_epu64(acc[0].0, a1t, b[1]);
        acc[0].1 = _mm512_madd52hi_epu64(acc[0].1, a1t, b[1]);
        acc[1].0 = _mm512_madd52lo_epu64(acc[1].0, a[0], b[1]);
        acc[1].1 = _mm512_madd52hi_epu64(acc[1].1, a[0], b[1]);
        acc[1].0 = _mm512_madd52lo_epu64(acc[1].0, a[1], b[0]);
        acc[1].1 = _mm512_madd52hi_epu64(acc[1].1, a[1], b[0]);
    };
    let red2 = |acc: [(__m512i, __m512i); 2]| -> Fq2x8 {
        [
            reduce3_f8(acc[0].0, acc[0].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
            reduce3_f8(acc[1].0, acc[1].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
        ]
    };

    let mut c0_acc = [(z, z); 2];
    mul2(&mut c0_acc, pa, pb);
    let c0 = red2(c0_acc);

    let mut c1_acc = [(z, z); 2];
    mul2(&mut c1_acc, sa, pb);
    mul2(&mut c1_acc, sb, pa);
    let c1_pos = red2(c1_acc);

    let (c1_0l, c1_0h) = split52(c1_pos[0], v_mask52);
    let (c1_1l, c1_1h) = split52(c1_pos[1], v_mask52);

    let mut vq = [z; 4];
    let mut vp = [z; 4];
    for k in 0..4 {
        let (mut q0, mut q1, mut q2) = (z, z, z);
        ifma_mac_3limb(&mut q0, &mut q1, &mut q2, c1_0l, c1_0h, g.neg_pw1[k].0, g.neg_pw1[k].1);
        ifma_mac_3limb(&mut q0, &mut q1, &mut q2, c1_1l, c1_1h, g.neg_upw1[k].0, g.neg_upw1[k].1);
        mac_small3(&mut q0, &mut q1, &mut q2, c2_0, g.pw2[k].0, g.pw2[k].1);
        mac_small2(&mut q0, &mut q1, c2_1, g.upw2[k].0, g.upw2[k].1);
        mac_small2(&mut q0, &mut q1, c3_0, g.neg_pw3[k].0, g.neg_pw3[k].1);
        mac_small2(&mut q0, &mut q1, c3_1, g.neg_upw3[k].0, g.neg_upw3[k].1);
        vq[k] = add_f8(
            reduce3_f8(q0, q1, q2, v_mask52, v_k104, v_eps, v_p, v_one),
            g.pw4[k],
            v_eps,
            v_p,
        );

        let (mut p0, mut p1, mut p2) = (z, z, z);
        mac_small3(&mut p0, &mut p1, &mut p2, c2_0, g.dpw2[k].0, g.dpw2[k].1);
        mac_small2(&mut p0, &mut p1, c2_1, g.udpw2[k].0, g.udpw2[k].1);
        mac_small2(&mut p0, &mut p1, c3_0, g.neg_dpw3[k].0, g.neg_dpw3[k].1);
        mac_small2(&mut p0, &mut p1, c3_1, g.neg_udpw3[k].0, g.neg_udpw3[k].1);
        vp[k] = add_f8(
            reduce3_f8(p0, p1, p2, v_mask52, v_k104, v_eps, v_p, v_one),
            g.dpw4[k],
            v_eps,
            v_p,
        );
    }
    // `j = 0` in `Q(gamma)`: add `c0 = c0[0] + c0[1] * u` (power-basis slots 0 and 2).
    vq[0] = add_f8(vq[0], c0[0], v_eps, v_p);
    vq[2] = add_f8(vq[2], c0[1], v_eps, v_p);
    // `j = 1` in `Q'(gamma)`: subtract `c1_pos = c1_pos[0] + c1_pos[1] * u`.
    vp[0] = sub_f8(vp[0], c1_pos[0], v_eps);
    vp[2] = sub_f8(vp[2], c1_pos[1], v_eps);
    (vp, vq)
}

/// Combine eight SoA fraction pairs `(pl/ql, pr/qr) -> (pl*qr + pr*ql, ql*qr)` via Karatsuba-9,
/// sharing the nine-channel splits of `ql` and `qr`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn combine8_ifma(
    pl: Fq4x8,
    ql: Fq4x8,
    pr: Fq4x8,
    qr: Fq4x8,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> (Fq4x8, Fq4x8) {
    let ql_k = kara9_splits_f8(ql, v_mask52, v_eps);
    let qr_k = kara9_splits_f8(qr, v_mask52, v_eps);
    let den = fq4x8_mul_splits(&ql_k, &qr_k, v_mask52, v_k104, v_eps, v_p, v_one);
    let pl_k = kara9_splits_f8(pl, v_mask52, v_eps);
    let pr_k = kara9_splits_f8(pr, v_mask52, v_eps);
    let num = fq4x8_mul2_sum_splits(&pl_k, &qr_k, &pr_k, &ql_k, v_mask52, v_k104, v_eps, v_p, v_one);
    (num, den)
}

/// De-interleave two consecutive 8-lane SoA batches `[0..8]` and `[8..16]` into even lanes
/// `[0, 2, 4, 6, 8, 10, 12, 14]` and odd lanes `[1, 3, 5, 7, 9, 11, 13, 15]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn deinterleave_fq4x8(
    a: Fq4x8,
    b: Fq4x8,
    idx_even: __m512i,
    idx_odd: __m512i,
) -> (Fq4x8, Fq4x8) {
    (
        core::array::from_fn(|k| _mm512_permutex2var_epi64(a[k], idx_even, b[k])),
        core::array::from_fn(|k| _mm512_permutex2var_epi64(a[k], idx_odd, b[k])),
    )
}

/// Evaluate eight consecutive `level`-deep subtrees (`level >= 2`, `8 << level` contiguous keys)
/// in persistent SoA `Fq4x8` registers using `base = 2` quartics and Karatsuba-9 combination.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_subtree8_ifma(
    keys: *const u32,
    level: usize,
    g: &GkrGammaLimbsIfma,
    idx_even: __m512i,
    idx_odd: __m512i,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> (Fq4x8, Fq4x8) {
    if level == 2 {
        return eval_quartic8(keys, g, v_mask52, v_k104, v_eps, v_p, v_one);
    }
    let half_keys = 4usize << level;
    let (p0, q0) = eval_subtree8_ifma(
        keys,
        level - 1,
        g,
        idx_even,
        idx_odd,
        v_mask52,
        v_k104,
        v_eps,
        v_p,
        v_one,
    );
    let (p1, q1) = eval_subtree8_ifma(
        keys.add(half_keys),
        level - 1,
        g,
        idx_even,
        idx_odd,
        v_mask52,
        v_k104,
        v_eps,
        v_p,
        v_one,
    );
    let (pl, pr) = deinterleave_fq4x8(p0, p1, idx_even, idx_odd);
    let (ql, qr) = deinterleave_fq4x8(q0, q1, idx_even, idx_odd);
    combine8_ifma(pl, ql, pr, qr, v_mask52, v_k104, v_eps, v_p, v_one)
}

/// Write `keys.len() >> level` node fractions at `level >= 2` directly into `out`, evaluating
/// persistent 8-lane subtrees from `base = 2` quartics without intermediate heap buffers.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn node_values_ifma_into(
    keys: &[u32],
    level: usize,
    g: &GkrGammaLimbsIfma,
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let out_cnt = keys.len() >> level;
    debug_assert!(level >= 2 && out.len() >= out_cnt);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let span = 1usize << level;
    let dst_ptr = out.as_mut_ptr() as *mut Fraction;
    let mut m = 0usize;
    while m + 8 <= out_cnt {
        let (p, q) = eval_subtree8_ifma(
            keys.as_ptr().add(m * span),
            level,
            g,
            idx_even,
            idx_odd,
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        store_frac8(dst_ptr.add(m), p, q);
        m += 8;
    }
    let rem = out_cnt - m;
    if rem > 0 {
        let mut tmp = [Fraction::ZERO; 8];
        if level <= 5 {
            let mut tail = [0u32; 256];
            let n_keys = rem * span;
            tail[..n_keys].copy_from_slice(&keys[m * span..m * span + n_keys]);
            let (p, q) = eval_subtree8_ifma(
                tail.as_ptr(),
                level,
                g,
                idx_even,
                idx_odd,
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            store_frac8(tmp.as_mut_ptr(), p, q);
            for (i, f) in tmp[..rem].iter().enumerate() {
                dst_ptr.add(m + i).write(*f);
            }
        } else {
            let sub_cnt = rem << (level - 5);
            let mut sub = vec![Fraction::ZERO; sub_cnt];
            // SAFETY: `MaybeUninit<Fraction>` has identical layout to `Fraction`.
            let sub_uninit = core::slice::from_raw_parts_mut(
                sub.as_mut_ptr() as *mut core::mem::MaybeUninit<Fraction>,
                sub_cnt,
            );
            node_values_ifma_into(&keys[m * span..out_cnt * span], 5, g, sub_uninit);
            super::ilp::reduce_in_place_ilp4(&mut sub, level - 5);
            for (i, f) in sub[..rem].iter().enumerate() {
                dst_ptr.add(m + i).write(*f);
            }
        }
    }
}

/// Write `out_cnt = keys.len() >> level` parent fractions at `level >= 3` into `out` AND the
/// corresponding `2 * out_cnt` child fractions at `level - 1` into `sub_out` in one pass,
/// storing the register-resident child batches directly before combining them into `out`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn node_values_ifma_with_sub_into(
    keys: &[u32],
    level: usize,
    g: &GkrGammaLimbsIfma,
    sub_out: &mut [core::mem::MaybeUninit<Fraction>],
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let out_cnt = keys.len() >> level;
    debug_assert!(level >= 3 && out.len() >= out_cnt && sub_out.len() >= 2 * out_cnt);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let span = 1usize << level;
    let half_keys = 4usize << level;
    let sub_ptr = sub_out.as_mut_ptr() as *mut Fraction;
    let dst_ptr = out.as_mut_ptr() as *mut Fraction;
    let mut m = 0usize;
    while m + 8 <= out_cnt {
        let base_keys = keys.as_ptr().add(m * span);
        let (p0, q0) = eval_subtree8_ifma(
            base_keys,
            level - 1,
            g,
            idx_even,
            idx_odd,
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        store_frac8(sub_ptr.add(2 * m), p0, q0);
        let (p1, q1) = eval_subtree8_ifma(
            base_keys.add(half_keys),
            level - 1,
            g,
            idx_even,
            idx_odd,
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        store_frac8(sub_ptr.add(2 * m + 8), p1, q1);
        let (pl, pr) = deinterleave_fq4x8(p0, p1, idx_even, idx_odd);
        let (ql, qr) = deinterleave_fq4x8(q0, q1, idx_even, idx_odd);
        let (p, q) = combine8_ifma(pl, ql, pr, qr, v_mask52, v_k104, v_eps, v_p, v_one);
        store_frac8(dst_ptr.add(m), p, q);
        m += 8;
    }
    if m < out_cnt {
        node_values_ifma_into(
            &keys[m * span..out_cnt * span],
            level - 1,
            g,
            &mut sub_out[2 * m..2 * out_cnt],
        );
        for k in m..out_cnt {
            let l = *sub_ptr.add(2 * k);
            let r = *sub_ptr.add(2 * k + 1);
            dst_ptr.add(k).write(super::combine(l, r));
        }
    }
}

/// Broadcast 52-bit limbs of the power-basis coordinates of `e` and of `u * e`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn eq_limbs(e: Fq4) -> [Fq4Limbs; 2] {
    let ev = [fq4_coords(e), fq4_coords(mul_u(e))];
    core::array::from_fn(|s| {
        core::array::from_fn(|c| {
            (
                _mm512_set1_epi64((ev[s][c] & MASK52) as i64),
                _mm512_set1_epi64((ev[s][c] >> 52) as i64),
            )
        })
    })
}

/// Load eight pairs `(keys[off(l)], keys[off(l) + 1])` using one 64-bit load per lane and unpack
/// `(x0, w0, x1, w1)` in registers.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_key_pairs8(
    keys: &[u32],
    off: impl Fn(usize) -> usize,
    v_key_mask: __m512i,
    v_byte_mask: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let ptr = keys.as_ptr();
    let pairs: [u64; 8] = core::array::from_fn(|l| {
        core::ptr::read_unaligned(ptr.add(off(l)) as *const u64)
    });
    let pk = _mm512_loadu_si512(pairs.as_ptr() as *const __m512i);
    let x0 = _mm512_and_si512(pk, v_key_mask);
    let w0 = _mm512_and_si512(_mm512_srli_epi64::<PACKED_VALUE_SHIFT>(pk), v_byte_mask);
    let hi = _mm512_srli_epi64::<32>(pk);
    let x1 = _mm512_and_si512(hi, v_key_mask);
    let w1 = _mm512_srli_epi64::<PACKED_VALUE_SHIFT>(hi);
    (x0, w0, x1, w1)
}

/// Hoisted 52-bit limb weights for `gkr_leaf_sums8_ifma` and `gkr_level1_sums8_ifma`.
pub(crate) struct LeafWeightsIfma {
    pub(crate) s: Fq4,
    pub(crate) gs: Fq4,
    el: Vec<[Fq4Limbs; 2]>,
    ngel: Vec<[Fq4Limbs; 2]>,
    two_gs: Fq4x8,
    g2s: Fq4x8,
    gc: Fq4ConstIfma,
}

impl LeafWeightsIfma {
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new(eqr: &[Fq4], gamma: Fq4) -> Self {
        let s = eqr.iter().fold(Fq4::ZERO, |a, &e| a + e);
        let gs = gamma * s;
        let two_gs_v = fq4_coords(gs + gs);
        let g2s_v = fq4_coords(gamma * gs);
        let two_gs = [
            _mm512_set1_epi64(two_gs_v[0] as i64),
            _mm512_set1_epi64(two_gs_v[1] as i64),
            _mm512_set1_epi64(two_gs_v[2] as i64),
            _mm512_set1_epi64(two_gs_v[3] as i64),
        ];
        let g2s = [
            _mm512_set1_epi64(g2s_v[0] as i64),
            _mm512_set1_epi64(g2s_v[1] as i64),
            _mm512_set1_epi64(g2s_v[2] as i64),
            _mm512_set1_epi64(g2s_v[3] as i64),
        ];
        let el = eqr.iter().map(|&e| eq_limbs(e)).collect();
        let ngel = if eqr.len() <= 2 {
            eqr.iter().map(|&e| eq_limbs(Fq4::ZERO - gamma * e)).collect()
        } else {
            Vec::new()
        };
        Self { s, gs, el, ngel, two_gs, g2s, gc: Fq4ConstIfma::new(gamma) }
    }

    #[inline]
    pub(crate) fn nb(&self) -> usize {
        self.el.len()
    }
}

/// GKR leaf sums of eight half-blocks using hoisted [`LeafWeightsIfma`].
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn gkr_leaf_sums8_ifma_with_weights(
    keys: &[u32],
    lw: &LeafWeightsIfma,
    a: &mut [[Fq4; 8]; 2],
) {
    let nb = lw.el.len();
    debug_assert!(nb <= 32 && keys.len() >= 16 * nb);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let v_key_mask = _mm512_set1_epi64(KEY_MASK as i64);
    let v_byte_mask = _mm512_set1_epi64(0xFF);
    let z = _mm512_setzero_si512();
    let mut r0 = [[z; 4]; 2];
    let mut r1 = [[z; 4]; 2];
    for (b, el) in lw.el.iter().enumerate() {
        let (xl, wl, xr, wr) = load_key_pairs8(keys, |l| l * 2 * nb + 2 * b, v_key_mask, v_byte_mask);
        for c in 0..4 {
            let ((lo, hi), (ulo, uhi)) = (el[0][c], el[1][c]);
            mac_small2(&mut r0[0][c], &mut r1[0][c], xl, lo, hi);
            mac_small2(&mut r0[0][c], &mut r1[0][c], wl, ulo, uhi);
            mac_small2(&mut r0[1][c], &mut r1[1][c], xr, lo, hi);
            mac_small2(&mut r0[1][c], &mut r1[1][c], wr, ulo, uhi);
        }
    }
    for side in 0..2 {
        let mut v = [z; 4];
        for c in 0..4 {
            v[c] = reduce3_f8(r0[side][c], r1[side][c], z, v_mask52, v_k104, v_eps, v_p, v_one);
        }
        store_fq4x8(a[side].as_mut_ptr(), v);
    }
}

/// GKR level-1 sums of eight half-blocks using hoisted [`LeafWeightsIfma`].
/// When `small_x` (`x < 2^14`), `px < 2^29 < 2^38` uses 3-IFMA `mac_small2` and drops `p2`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn gkr_level1_sums8_ifma_with_weights(
    keys: &[u32],
    lw: &LeafWeightsIfma,
    small_x: bool,
    out: &mut [[Fq4; 8]; 4],
) {
    let nb = lw.el.len();
    debug_assert!(nb <= 32 && keys.len() >= 32 * nb);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let v_key_mask = _mm512_set1_epi64(KEY_MASK as i64);
    let v_byte_mask = _mm512_set1_epi64(0xFF);
    let z = _mm512_setzero_si512();
    let three = |x: __m512i| _mm512_add_epi64(x, _mm512_add_epi64(x, x));

    let mut s0 = [[z; 4]; 2];
    let mut s1 = [[z; 4]; 2];
    let mut p0 = [[z; 4]; 2];
    let mut p1 = [[z; 4]; 2];
    let mut p2 = [[z; 4]; 2];

    if nb <= 2 {
        for b in 0..nb {
            let el = &lw.el[b];
            let ngel = &lw.ngel[b];
            for side in 0..2 {
                let (xa, wa, xb, wb) = load_key_pairs8(
                    keys,
                    |l| l * 4 * nb + 4 * b + 2 * side,
                    v_key_mask,
                    v_byte_mask,
                );
                let sx = _mm512_add_epi64(xa, xb);
                let sw = _mm512_add_epi64(wa, wb);
                let ww = _mm512_mul_epu32(wa, wb);
                let px = _mm512_add_epi64(_mm512_mul_epu32(xa, xb), three(ww));
                let pw = _mm512_add_epi64(_mm512_mul_epu32(xa, wb), _mm512_mul_epu32(xb, wa));
                for c in 0..4 {
                    let ((lo, hi), (ulo, uhi)) = (el[0][c], el[1][c]);
                    let ((glo, ghi), (gulo, guhi)) = (ngel[0][c], ngel[1][c]);
                    mac_small2(&mut s0[side][c], &mut s1[side][c], sx, lo, hi);
                    mac_small2(&mut s0[side][c], &mut s1[side][c], sw, ulo, uhi);
                    mac_small2(&mut p0[side][c], &mut p1[side][c], sx, glo, ghi);
                    mac_small2(&mut p0[side][c], &mut p1[side][c], sw, gulo, guhi);
                    if small_x {
                        mac_small2(&mut p0[side][c], &mut p1[side][c], px, lo, hi);
                    } else {
                        mac_small3(&mut p0[side][c], &mut p1[side][c], &mut p2[side][c], px, lo, hi);
                    }
                    mac_small2(&mut p0[side][c], &mut p1[side][c], pw, ulo, uhi);
                }
            }
        }
        for side in 0..2 {
            let mut a1 = [z; 4];
            let mut q_off = [z; 4];
            for c in 0..4 {
                a1[c] = reduce3_f8(s0[side][c], s1[side][c], z, v_mask52, v_k104, v_eps, v_p, v_one);
                q_off[c] = reduce3_f8(
                    p0[side][c],
                    p1[side][c],
                    if small_x { z } else { p2[side][c] },
                    v_mask52,
                    v_k104,
                    v_eps,
                    v_p,
                    v_one,
                );
            }
            let pv = fq4x8_sub(lw.two_gs, a1, v_eps);
            let qv = fq4x8_add(lw.g2s, q_off, v_eps, v_p);
            store_fq4x8(out[side].as_mut_ptr(), pv);
            store_fq4x8(out[2 + side].as_mut_ptr(), qv);
        }
        return;
    }

    for (b, el) in lw.el.iter().enumerate() {
        for side in 0..2 {
            let (xa, wa, xb, wb) = load_key_pairs8(
                keys,
                |l| l * 4 * nb + 4 * b + 2 * side,
                v_key_mask,
                v_byte_mask,
            );
            let sx = _mm512_add_epi64(xa, xb);
            let sw = _mm512_add_epi64(wa, wb);
            let ww = _mm512_mul_epu32(wa, wb);
            let px = _mm512_add_epi64(_mm512_mul_epu32(xa, xb), three(ww));
            let pw = _mm512_add_epi64(_mm512_mul_epu32(xa, wb), _mm512_mul_epu32(xb, wa));
            for c in 0..4 {
                let ((lo, hi), (ulo, uhi)) = (el[0][c], el[1][c]);
                mac_small2(&mut s0[side][c], &mut s1[side][c], sx, lo, hi);
                mac_small2(&mut s0[side][c], &mut s1[side][c], sw, ulo, uhi);
                if small_x {
                    mac_small2(&mut p0[side][c], &mut p1[side][c], px, lo, hi);
                } else {
                    mac_small3(&mut p0[side][c], &mut p1[side][c], &mut p2[side][c], px, lo, hi);
                }
                mac_small2(&mut p0[side][c], &mut p1[side][c], pw, ulo, uhi);
            }
        }
    }
    for side in 0..2 {
        let mut a1 = [z; 4];
        let mut a2 = [z; 4];
        for c in 0..4 {
            a1[c] = reduce3_f8(s0[side][c], s1[side][c], z, v_mask52, v_k104, v_eps, v_p, v_one);
            a2[c] = reduce3_f8(
                p0[side][c],
                p1[side][c],
                if small_x { z } else { p2[side][c] },
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
        }
        let ga1 = fq4x8_mul_const(a1, &lw.gc, v_mask52, v_k104, v_eps, v_p, v_one);
        let pv = fq4x8_sub(lw.two_gs, a1, v_eps);
        let qv = fq4x8_add(fq4x8_sub(lw.g2s, ga1, v_eps), a2, v_eps, v_p);
        store_fq4x8(out[side].as_mut_ptr(), pv);
        store_fq4x8(out[2 + side].as_mut_ptr(), qv);
    }
}

/// Calls between folds in [`GkrRound0SumsIfma8`]: at most 256 calls stay well below `u64` limits.
const ROUND0_IFMA_FOLD: usize = 256;

/// Round-0 polynomial accumulator for implicit layers at `level` `0` or `1` (`n = 2^level`), eight
/// `u` per call, keeping small keys and sums un-negated (with constant bias at `t = 2`) so
/// single-limb MACs replace general 64-bit polynomial multiplication.
pub(crate) struct GkrRound0SumsIfma8 {
    n: usize,
    has1: bool,
    acc: [[[[__m512i; 3]; 4]; 8]; 3],
    sum: [[[__m512i; 4]; 8]; 3],
    e_sum: Fq4x8,
    pending: usize,
}

impl GkrRound0SumsIfma8 {
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new(level: usize) -> Self {
        debug_assert!(level <= 1);
        let z = _mm512_setzero_si512();
        Self {
            n: 1 << level,
            has1: false,
            acc: [[[[z; 3]; 4]; 8]; 3],
            sum: [[[z; 4]; 8]; 3],
            e_sum: [z; 4],
            pending: 0,
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac_slot_small2(
        &mut self,
        t: usize,
        slot: usize,
        val: __m512i,
        el: &[(__m512i, __m512i); 4],
    ) {
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1) = (a[0], a[1]);
            mac_small2(&mut r0, &mut r1, val, lo, hi);
            a[0] = r0;
            a[1] = r1;
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac_slot_small3(
        &mut self,
        t: usize,
        slot: usize,
        val: __m512i,
        el: &[(__m512i, __m512i); 4],
    ) {
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2) = (a[0], a[1], a[2]);
            mac_small3(&mut r0, &mut r1, &mut r2, val, lo, hi);
            *a = [r0, r1, r2];
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac_slot_full(
        &mut self,
        t: usize,
        slot: usize,
        val: __m512i,
        el: &[(__m512i, __m512i); 4],
        v_mask52: __m512i,
    ) {
        let (vl, vh) = split52(val, v_mask52);
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2) = (a[0], a[1], a[2]);
            ifma_mac_3limb(&mut r0, &mut r1, &mut r2, vl, vh, lo, hi);
            *a = [r0, r1, r2];
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn add8(&mut self, keys: &[u32], e: &[Fq4], with1: bool) {
        let n = self.n;
        debug_assert!(keys.len() >= 32 * n && e.len() >= 8);
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let v_key_mask = _mm512_set1_epi64(KEY_MASK as i64);
        let v_byte_mask = _mm512_set1_epi64(0xFF);
        let z = _mm512_setzero_si512();
        let three = |x: __m512i| _mm512_add_epi64(x, _mm512_add_epi64(x, x));

        if with1 {
            self.has1 = true;
        }
        let ev = load_fq4x8(e.as_ptr(), idx01, idx23);
        self.e_sum = fq4x8_add(self.e_sum, ev, v_eps, v_p);
        let el: [(__m512i, __m512i); 4] = core::array::from_fn(|k| split52(ev[k], v_mask52));

        let unpack_pair = |pk: __m512i| -> (__m512i, __m512i, __m512i, __m512i) {
            let xa = _mm512_and_si512(pk, v_key_mask);
            let wa = _mm512_and_si512(_mm512_srli_epi64::<PACKED_VALUE_SHIFT>(pk), v_byte_mask);
            let hi = _mm512_srli_epi64::<32>(pk);
            let xb = _mm512_and_si512(hi, v_key_mask);
            let wb = _mm512_srli_epi64::<PACKED_VALUE_SHIFT>(hi);
            (xa, wa, xb, wb)
        };

        if n == 1 {
            let z0 = _mm512_loadu_si512(keys.as_ptr() as *const __m512i);
            let z1 = _mm512_loadu_si512(keys.as_ptr().add(16) as *const __m512i);
            let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
            let (x0, w0, x1, w1) = unpack_pair(_mm512_permutex2var_epi64(z0, idx_even, z1));
            let (x2, w2, x3, w3) = unpack_pair(_mm512_permutex2var_epi64(z0, idx_odd, z1));

            // t = 0: R0 = X^2 - (k0 + k1) X + k0 * k1
            let p0_re = _mm512_add_epi64(_mm512_mul_epu32(x0, x1), three(_mm512_mul_epu32(w0, w1)));
            let p0_im = _mm512_add_epi64(_mm512_mul_epu32(x0, w1), _mm512_mul_epu32(x1, w0));
            let s0_re = _mm512_add_epi64(x0, x1);
            let s0_im = _mm512_add_epi64(w0, w1);
            self.mac_slot_small3(0, 0, p0_re, &el);
            self.mac_slot_small2(0, 1, p0_im, &el);
            self.mac_slot_small2(0, 2, s0_re, &el);
            self.mac_slot_small2(0, 3, s0_im, &el);

            let s1_re = _mm512_add_epi64(x2, x3);
            let s1_im = _mm512_add_epi64(w2, w3);
            if with1 {
                let p1_re =
                    _mm512_add_epi64(_mm512_mul_epu32(x2, x3), three(_mm512_mul_epu32(w2, w3)));
                let p1_im = _mm512_add_epi64(_mm512_mul_epu32(x2, w3), _mm512_mul_epu32(x3, w2));
                self.mac_slot_small3(1, 0, p1_re, &el);
                self.mac_slot_small2(1, 1, p1_im, &el);
                self.mac_slot_small2(1, 2, s1_re, &el);
                self.mac_slot_small2(1, 3, s1_im, &el);
            }

            // t = 2: a' = 2*k2 - k0, b' = 2*k3 - k1 (signed i32 products, biased to non-negative).
            let xa = _mm512_sub_epi64(_mm512_add_epi64(x2, x2), x0);
            let xb = _mm512_sub_epi64(_mm512_add_epi64(x3, x3), x1);
            let wa = _mm512_sub_epi64(_mm512_add_epi64(w2, w2), w0);
            let wb = _mm512_sub_epi64(_mm512_add_epi64(w3, w3), w1);
            let p2_re = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epi32(xa, xb), three(_mm512_mul_epi32(wa, wb))),
                _mm512_set1_epi64(1i64 << 50),
            );
            let p2_im = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epi32(xa, wb), _mm512_mul_epi32(xb, wa)),
                _mm512_set1_epi64(1i64 << 35),
            );
            let s2_re = _mm512_add_epi64(
                _mm512_sub_epi64(_mm512_add_epi64(s1_re, s1_re), s0_re),
                _mm512_set1_epi64(1i64 << 25),
            );
            let s2_im = _mm512_add_epi64(
                _mm512_sub_epi64(_mm512_add_epi64(s1_im, s1_im), s0_im),
                _mm512_set1_epi64(1i64 << 9),
            );
            self.mac_slot_small3(2, 0, p2_re, &el);
            self.mac_slot_small2(2, 1, p2_im, &el);
            self.mac_slot_small2(2, 2, s2_re, &el);
            self.mac_slot_small2(2, 3, s2_im, &el);
        } else {
            // Level 1: 64 keys = 8 nodes of 4 child quadratics c[0..4].
            let z0 = _mm512_loadu_si512(keys.as_ptr() as *const __m512i);
            let z1 = _mm512_loadu_si512(keys.as_ptr().add(16) as *const __m512i);
            let z2 = _mm512_loadu_si512(keys.as_ptr().add(32) as *const __m512i);
            let z3 = _mm512_loadu_si512(keys.as_ptr().add(48) as *const __m512i);
            let idx_a = _mm512_set_epi64(14, 10, 6, 2, 12, 8, 4, 0);
            let idx_b = _mm512_set_epi64(15, 11, 7, 3, 13, 9, 5, 1);
            let p0 = _mm512_permutex2var_epi64(z0, idx_a, z1);
            let p1 = _mm512_permutex2var_epi64(z2, idx_a, z3);
            let q0 = _mm512_permutex2var_epi64(z0, idx_b, z1);
            let q1 = _mm512_permutex2var_epi64(z2, idx_b, z3);
            let pks = [
                _mm512_shuffle_i64x2::<0x44>(p0, p1),
                _mm512_shuffle_i64x2::<0x44>(q0, q1),
                _mm512_shuffle_i64x2::<0xEE>(p0, p1),
                _mm512_shuffle_i64x2::<0xEE>(q0, q1),
            ];
            let mut cs = [[z; 2]; 4];
            let mut cp = [[z; 2]; 4];
            for q in 0..4 {
                let (xa, wa, xb, wb) = unpack_pair(pks[q]);
                let ww = _mm512_mul_epu32(wa, wb);
                cs[q] = [_mm512_add_epi64(xa, xb), _mm512_add_epi64(wa, wb)];
                cp[q] = [
                    _mm512_add_epi64(_mm512_mul_epu32(xa, xb), three(ww)),
                    _mm512_add_epi64(_mm512_mul_epu32(xa, wb), _mm512_mul_epu32(xb, wa)),
                ];
            }

            let mul2_u = |acc: &mut [(__m512i, __m512i); 2], a: Fq2x8, b: Fq2x8| {
                let a1t = three(a[1]);
                acc[0].0 = _mm512_madd52lo_epu64(acc[0].0, a[0], b[0]);
                acc[0].1 = _mm512_madd52hi_epu64(acc[0].1, a[0], b[0]);
                acc[0].0 = _mm512_madd52lo_epu64(acc[0].0, a1t, b[1]);
                acc[0].1 = _mm512_madd52hi_epu64(acc[0].1, a1t, b[1]);
                acc[1].0 = _mm512_madd52lo_epu64(acc[1].0, a[0], b[1]);
                acc[1].1 = _mm512_madd52hi_epu64(acc[1].1, a[0], b[1]);
                acc[1].0 = _mm512_madd52lo_epu64(acc[1].0, a[1], b[0]);
                acc[1].1 = _mm512_madd52hi_epu64(acc[1].1, a[1], b[0]);
            };
            let red2 = |acc: [(__m512i, __m512i); 2]| -> Fq2x8 {
                [
                    reduce3_f8(acc[0].0, acc[0].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                    reduce3_f8(acc[1].0, acc[1].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                ]
            };

            // t = 0 and optionally t = 1 (all unsigned small integers).
            for t in 0..2 {
                if t == 1 && !with1 {
                    continue;
                }
                let (sa, pa, sb, pb) = (cs[2 * t], cp[2 * t], cs[2 * t + 1], cp[2 * t + 1]);
                let mut c0_acc = [(z, z); 2];
                mul2_u(&mut c0_acc, pa, pb);
                let c0 = red2(c0_acc);
                let mut c1_acc = [(z, z); 2];
                mul2_u(&mut c1_acc, sa, pb);
                mul2_u(&mut c1_acc, sb, pa);
                let c1 = red2(c1_acc);
                let c2_0 = _mm512_add_epi64(
                    _mm512_add_epi64(
                        _mm512_mul_epu32(sa[0], sb[0]),
                        three(_mm512_mul_epu32(sa[1], sb[1])),
                    ),
                    _mm512_add_epi64(pa[0], pb[0]),
                );
                let c2_1 = _mm512_add_epi64(
                    _mm512_add_epi64(
                        _mm512_mul_epu32(sa[0], sb[1]),
                        _mm512_mul_epu32(sa[1], sb[0]),
                    ),
                    _mm512_add_epi64(pa[1], pb[1]),
                );
                let c3_0 = _mm512_add_epi64(sa[0], sb[0]);
                let c3_1 = _mm512_add_epi64(sa[1], sb[1]);
                self.mac_slot_full(t, 0, c0[0], &el, v_mask52);
                self.mac_slot_full(t, 1, c0[1], &el, v_mask52);
                self.mac_slot_full(t, 2, c1[0], &el, v_mask52);
                self.mac_slot_full(t, 3, c1[1], &el, v_mask52);
                self.mac_slot_small3(t, 4, c2_0, &el);
                self.mac_slot_small2(t, 5, c2_1, &el);
                self.mac_slot_small2(t, 6, c3_0, &el);
                self.mac_slot_small2(t, 7, c3_1, &el);
            }

            // t = 2: signed child diffs `2*c2 - c0` and `2*c3 - c1`.
            let lin2 = |a: Fq2x8, b: Fq2x8| -> Fq2x8 {
                [
                    _mm512_sub_epi64(_mm512_add_epi64(a[0], a[0]), b[0]),
                    _mm512_sub_epi64(_mm512_add_epi64(a[1], a[1]), b[1]),
                ]
            };
            let sa = lin2(cs[2], cs[0]);
            let sb = lin2(cs[3], cs[1]);
            let pa = lin2(cp[2], cp[0]);
            let pb = lin2(cp[3], cp[1]);

            let mul_signed_acc = |pos: &mut (__m512i, __m512i),
                                  neg: &mut (__m512i, __m512i),
                                  x: __m512i,
                                  y: __m512i| {
                let is_neg = _mm512_cmplt_epi64_mask(_mm512_xor_si512(x, y), z);
                let is_pos = !is_neg;
                let ax = _mm512_abs_epi64(x);
                let ay = _mm512_abs_epi64(y);
                pos.0 = _mm512_mask_madd52lo_epu64(pos.0, is_pos, ax, ay);
                pos.1 = _mm512_mask_madd52hi_epu64(pos.1, is_pos, ax, ay);
                neg.0 = _mm512_mask_madd52lo_epu64(neg.0, is_neg, ax, ay);
                neg.1 = _mm512_mask_madd52hi_epu64(neg.1, is_neg, ax, ay);
            };
            let mul2_s =
                |pos: &mut [(__m512i, __m512i); 2], neg: &mut [(__m512i, __m512i); 2], a: Fq2x8, b: Fq2x8| {
                    let a1t = three(a[1]);
                    mul_signed_acc(&mut pos[0], &mut neg[0], a[0], b[0]);
                    mul_signed_acc(&mut pos[0], &mut neg[0], a1t, b[1]);
                    mul_signed_acc(&mut pos[1], &mut neg[1], a[0], b[1]);
                    mul_signed_acc(&mut pos[1], &mut neg[1], a[1], b[0]);
                };
            let red2_s = |pos: [(__m512i, __m512i); 2], neg: [(__m512i, __m512i); 2]| -> Fq2x8 {
                [
                    sub_f8(
                        reduce3_f8(pos[0].0, pos[0].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                        reduce3_f8(neg[0].0, neg[0].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                        v_eps,
                    ),
                    sub_f8(
                        reduce3_f8(pos[1].0, pos[1].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                        reduce3_f8(neg[1].0, neg[1].1, z, v_mask52, v_k104, v_eps, v_p, v_one),
                        v_eps,
                    ),
                ]
            };

            let (mut c0p, mut c0n) = ([(z, z); 2], [(z, z); 2]);
            mul2_s(&mut c0p, &mut c0n, pa, pb);
            let c0 = red2_s(c0p, c0n);

            let (mut c1p, mut c1n) = ([(z, z); 2], [(z, z); 2]);
            mul2_s(&mut c1p, &mut c1n, sa, pb);
            mul2_s(&mut c1p, &mut c1n, sb, pa);
            let c1 = red2_s(c1p, c1n);

            let c2_0_s = _mm512_add_epi64(
                _mm512_add_epi64(
                    _mm512_mul_epi32(sa[0], sb[0]),
                    three(_mm512_mul_epi32(sa[1], sb[1])),
                ),
                _mm512_add_epi64(pa[0], pb[0]),
            );
            let c2_0_neg = _mm512_cmplt_epi64_mask(c2_0_s, z);
            let c2_0 = _mm512_mask_add_epi64(c2_0_s, c2_0_neg, c2_0_s, v_p);
            let c2_1 = _mm512_add_epi64(
                _mm512_add_epi64(
                    _mm512_add_epi64(
                        _mm512_mul_epi32(sa[0], sb[1]),
                        _mm512_mul_epi32(sa[1], sb[0]),
                    ),
                    _mm512_add_epi64(pa[1], pb[1]),
                ),
                _mm512_set1_epi64(1i64 << 37),
            );
            let c3_0 =
                _mm512_add_epi64(_mm512_add_epi64(sa[0], sb[0]), _mm512_set1_epi64(1i64 << 26));
            let c3_1 =
                _mm512_add_epi64(_mm512_add_epi64(sa[1], sb[1]), _mm512_set1_epi64(1i64 << 10));

            self.mac_slot_full(2, 0, c0[0], &el, v_mask52);
            self.mac_slot_full(2, 1, c0[1], &el, v_mask52);
            self.mac_slot_full(2, 2, c1[0], &el, v_mask52);
            self.mac_slot_full(2, 3, c1[1], &el, v_mask52);
            self.mac_slot_full(2, 4, c2_0, &el, v_mask52);
            self.mac_slot_small2(2, 5, c2_1, &el);
            self.mac_slot_small2(2, 6, c3_0, &el);
            self.mac_slot_small2(2, 7, c3_1, &el);
        }

        self.pending += 1;
        if self.pending == ROUND0_IFMA_FOLD {
            self.fold();
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn fold(&mut self) {
        if self.pending == 0 {
            return;
        }
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let z = _mm512_setzero_si512();
        for t in 0..3 {
            if t == 1 && !self.has1 {
                continue;
            }
            for v in 0..4 * self.n {
                for k in 0..4 {
                    let a = self.acc[t][v][k];
                    let r = reduce3_f8(a[0], a[1], a[2], v_mask52, v_k104, v_eps, v_p, v_one);
                    self.sum[t][v][k] = add_f8(self.sum[t][v][k], r, v_eps, v_p);
                    self.acc[t][v][k] = [z; 3];
                }
            }
        }
        self.pending = 0;
    }

    /// Lane-summed totals `[t][j][part]` since the last call, as `F_{q^4}` elements; resets.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn take(&mut self) -> [[[Fq4; 2]; 4]; 3] {
        self.fold();
        let z = _mm512_setzero_si512();
        let sum_fq4x8 = |v: Fq4x8| -> Fq4 {
            let mut c = [F::ZERO; 4];
            for k in 0..4 {
                let mut lanes = [0u64; 8];
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v[k]);
                c[k] = lanes.iter().fold(F::ZERO, |a, &x| a.add(F(x)));
            }
            Fq4::from_base_coeffs(c[0], c[2], c[1], c[3])
        };
        let e_tot = sum_fq4x8(self.e_sum);
        self.e_sum = [z; 4];

        let mut out = [[[Fq4::ZERO; 2]; 4]; 3];
        for (t, ot) in out.iter_mut().enumerate() {
            if t == 1 && !self.has1 {
                continue;
            }
            for v in 0..4 * self.n {
                let fv = [
                    self.sum[t][v][0],
                    self.sum[t][v][1],
                    self.sum[t][v][2],
                    self.sum[t][v][3],
                ];
                self.sum[t][v] = [z; 4];
                let mut val = sum_fq4x8(fv);
                let j = v / 2;
                let part = v % 2;
                if t == 2 {
                    let bias = if self.n == 1 {
                        match (j, part) {
                            (0, 0) => 1u64 << 50,
                            (0, 1) => 1u64 << 35,
                            (1, 0) => 1u64 << 25,
                            (1, 1) => 1u64 << 9,
                            _ => 0,
                        }
                    } else {
                        match (j, part) {
                            (2, 1) => 1u64 << 37,
                            (3, 0) => 1u64 << 26,
                            (3, 1) => 1u64 << 10,
                            _ => 0,
                        }
                    };
                    if bias != 0 {
                        val = val - e_tot.mul_f(F(bias));
                    }
                }
                if j % 2 == 1 {
                    val = Fq4::ZERO - val;
                }
                ot[j][part] = val;
            }
        }
        self.has1 = false;
        out
    }
}

/// Bias added to `p01_re = (x0'*x3' + x2'*x1') + 3*(w0'*w3' + w2'*w1')` at `t = 2` in level-0
/// round-1 bilinear accumulation so the biased value lies in `[2^20, 3*2^50 + 2^22) < 2^52`.
const R1L0_BIAS_P01_RE: u64 = (1u64 << 50) + (1u64 << 21);

/// Calls between folds in [`GkrRound1Level0Ifma8`]: every accumulated value is `< 2^52`, so 256
/// calls keep `r0 < 2^60`, `r1 < 2^61`, `r2 < 2^20`.
const ROUND1_L0_IFMA_FOLD: usize = 256;

/// Eight-lane IFMA accumulator for level-0 round 1 (`rs = [r_0]`) small-integer bilinear
/// expansion: accumulates the 5 `F_{q^2}` terms `[a0+b0, a1+b1, a0*b0, a0*b1 + a1*b0, a1*b1]`
/// (10 `F_q` slots) weighted by `eq_lo[u]` with zero `Fq4 x Fq4` multiplications.
pub(crate) struct GkrRound1Level0Ifma8 {
    small_x: bool,
    has1: bool,
    acc: [[[[__m512i; 3]; 4]; 10]; 3],
    sum: [[[__m512i; 4]; 10]; 3],
    e_sum: Fq4x8,
    pending: usize,
}

impl GkrRound1Level0Ifma8 {
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new_with_small(small_x: bool) -> Self {
        let z = _mm512_setzero_si512();
        Self {
            small_x,
            has1: false,
            acc: [[[[z; 3]; 4]; 10]; 3],
            sum: [[[z; 4]; 10]; 3],
            e_sum: [z; 4],
            pending: 0,
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac_small2_slot(
        &mut self,
        t: usize,
        slot: usize,
        val: __m512i,
        el: &[(__m512i, __m512i); 4],
    ) {
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1) = (a[0], a[1]);
            mac_small2(&mut r0, &mut r1, val, lo, hi);
            a[0] = r0;
            a[1] = r1;
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac_small3_slot(
        &mut self,
        t: usize,
        slot: usize,
        val: __m512i,
        el: &[(__m512i, __m512i); 4],
    ) {
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2) = (a[0], a[1], a[2]);
            mac_small3(&mut r0, &mut r1, &mut r2, val, lo, hi);
            *a = [r0, r1, r2];
        }
    }

    /// Add eight `u` (`64` consecutive packed keys `keys[0..64]`) with weights `e[0..8]`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn add8(&mut self, keys: &[u32], e: &[Fq4], with1: bool) {
        debug_assert!(keys.len() >= 64 && e.len() >= 8);
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_key_mask = _mm512_set1_epi64(KEY_MASK as i64);
        let v_byte_mask = _mm512_set1_epi64(0xFF);
        let three = |x: __m512i| _mm512_add_epi64(x, _mm512_add_epi64(x, x));

        if with1 {
            self.has1 = true;
        }
        let ev = load_fq4x8(e.as_ptr(), idx01, idx23);
        self.e_sum = fq4x8_add(self.e_sum, ev, v_eps, v_p);
        let el: [(__m512i, __m512i); 4] = core::array::from_fn(|k| split52(ev[k], v_mask52));

        // Load 64 keys (8 `u` x 8 keys) and transpose into 4 pair vectors:
        // pks[0] = (k0, k1), pks[1] = (k2, k3), pks[2] = (k4, k5), pks[3] = (k6, k7).
        let z0 = _mm512_loadu_si512(keys.as_ptr() as *const __m512i);
        let z1 = _mm512_loadu_si512(keys.as_ptr().add(16) as *const __m512i);
        let z2 = _mm512_loadu_si512(keys.as_ptr().add(32) as *const __m512i);
        let z3 = _mm512_loadu_si512(keys.as_ptr().add(48) as *const __m512i);
        let idx_a = _mm512_set_epi64(14, 10, 6, 2, 12, 8, 4, 0);
        let idx_b = _mm512_set_epi64(15, 11, 7, 3, 13, 9, 5, 1);
        let p0 = _mm512_permutex2var_epi64(z0, idx_a, z1);
        let p1 = _mm512_permutex2var_epi64(z2, idx_a, z3);
        let q0 = _mm512_permutex2var_epi64(z0, idx_b, z1);
        let q1 = _mm512_permutex2var_epi64(z2, idx_b, z3);

        let unpack = |pk: __m512i| -> (__m512i, __m512i, __m512i, __m512i) {
            let xa = _mm512_and_si512(pk, v_key_mask);
            let wa = _mm512_and_si512(_mm512_srli_epi64::<PACKED_VALUE_SHIFT>(pk), v_byte_mask);
            let hi = _mm512_srli_epi64::<32>(pk);
            let xb = _mm512_and_si512(hi, v_key_mask);
            let wb = _mm512_srli_epi64::<PACKED_VALUE_SHIFT>(hi);
            (xa, wa, xb, wb)
        };
        let (x0, w0, x1, w1) = unpack(_mm512_shuffle_i64x2::<0x44>(p0, p1));
        let (x2, w2, x3, w3) = unpack(_mm512_shuffle_i64x2::<0x44>(q0, q1));
        let (x4, w4, x5, w5) = unpack(_mm512_shuffle_i64x2::<0xEE>(p0, p1));
        let (x6, w6, x7, w7) = unpack(_mm512_shuffle_i64x2::<0xEE>(q0, q1));

        // t = 0: (a0, b0, a1, b1) = (k0, k1, k2, k3), all unsigned.
        let t0_s0_re = _mm512_add_epi64(x0, x1);
        let t0_s0_im = _mm512_add_epi64(w0, w1);
        let t0_s1_re = _mm512_add_epi64(x2, x3);
        let t0_s1_im = _mm512_add_epi64(w2, w3);
        let t0_p00_re = _mm512_add_epi64(_mm512_mul_epu32(x0, x1), three(_mm512_mul_epu32(w0, w1)));
        let t0_p00_im = _mm512_add_epi64(_mm512_mul_epu32(x0, w1), _mm512_mul_epu32(x1, w0));
        let t0_p01_re = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epu32(x0, x3), _mm512_mul_epu32(x2, x1)),
            three(_mm512_add_epi64(_mm512_mul_epu32(w0, w3), _mm512_mul_epu32(w2, w1))),
        );
        let t0_p01_im = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epu32(x0, w3), _mm512_mul_epu32(x3, w0)),
            _mm512_add_epi64(_mm512_mul_epu32(x2, w1), _mm512_mul_epu32(x1, w2)),
        );
        let t0_p11_re = _mm512_add_epi64(_mm512_mul_epu32(x2, x3), three(_mm512_mul_epu32(w2, w3)));
        let t0_p11_im = _mm512_add_epi64(_mm512_mul_epu32(x2, w3), _mm512_mul_epu32(x3, w2));
        self.mac_small2_slot(0, 0, t0_s0_re, &el);
        self.mac_small2_slot(0, 1, t0_s0_im, &el);
        self.mac_small2_slot(0, 2, t0_s1_re, &el);
        self.mac_small2_slot(0, 3, t0_s1_im, &el);
        if self.small_x {
            self.mac_small2_slot(0, 4, t0_p00_re, &el);
            self.mac_small2_slot(0, 6, t0_p01_re, &el);
            self.mac_small2_slot(0, 8, t0_p11_re, &el);
        } else {
            self.mac_small3_slot(0, 4, t0_p00_re, &el);
            self.mac_small3_slot(0, 6, t0_p01_re, &el);
            self.mac_small3_slot(0, 8, t0_p11_re, &el);
        }
        self.mac_small2_slot(0, 5, t0_p00_im, &el);
        self.mac_small2_slot(0, 7, t0_p01_im, &el);
        self.mac_small2_slot(0, 9, t0_p11_im, &el);

        let t1_s0_re = _mm512_add_epi64(x4, x5);
        let t1_s0_im = _mm512_add_epi64(w4, w5);
        let t1_s1_re = _mm512_add_epi64(x6, x7);
        let t1_s1_im = _mm512_add_epi64(w6, w7);
        if with1 {
            let t1_p00_re =
                _mm512_add_epi64(_mm512_mul_epu32(x4, x5), three(_mm512_mul_epu32(w4, w5)));
            let t1_p00_im = _mm512_add_epi64(_mm512_mul_epu32(x4, w5), _mm512_mul_epu32(x5, w4));
            let t1_p01_re = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epu32(x4, x7), _mm512_mul_epu32(x6, x5)),
                three(_mm512_add_epi64(_mm512_mul_epu32(w4, w7), _mm512_mul_epu32(w6, w5))),
            );
            let t1_p01_im = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epu32(x4, w7), _mm512_mul_epu32(x7, w4)),
                _mm512_add_epi64(_mm512_mul_epu32(x6, w5), _mm512_mul_epu32(x5, w6)),
            );
            let t1_p11_re =
                _mm512_add_epi64(_mm512_mul_epu32(x6, x7), three(_mm512_mul_epu32(w6, w7)));
            let t1_p11_im = _mm512_add_epi64(_mm512_mul_epu32(x6, w7), _mm512_mul_epu32(x7, w6));
            self.mac_small2_slot(1, 0, t1_s0_re, &el);
            self.mac_small2_slot(1, 1, t1_s0_im, &el);
            self.mac_small2_slot(1, 2, t1_s1_re, &el);
            self.mac_small2_slot(1, 3, t1_s1_im, &el);
            if self.small_x {
                self.mac_small2_slot(1, 4, t1_p00_re, &el);
                self.mac_small2_slot(1, 6, t1_p01_re, &el);
                self.mac_small2_slot(1, 8, t1_p11_re, &el);
            } else {
                self.mac_small3_slot(1, 4, t1_p00_re, &el);
                self.mac_small3_slot(1, 6, t1_p01_re, &el);
                self.mac_small3_slot(1, 8, t1_p11_re, &el);
            }
            self.mac_small2_slot(1, 5, t1_p00_im, &el);
            self.mac_small2_slot(1, 7, t1_p01_im, &el);
            self.mac_small2_slot(1, 9, t1_p11_im, &el);
        }

        // t = 2: signed diffs `2 * k_{j+4} - k_j`, biased into single non-negative limbs.
        let lin = |hi: __m512i, lo: __m512i| _mm512_sub_epi64(_mm512_add_epi64(hi, hi), lo);
        let a0x = lin(x4, x0);
        let a0w = lin(w4, w0);
        let b0x = lin(x5, x1);
        let b0w = lin(w5, w1);
        let a1x = lin(x6, x2);
        let a1w = lin(w6, w2);
        let b1x = lin(x7, x3);
        let b1w = lin(w7, w3);

        let bias_p00 = if self.small_x { 1i64 << 30 } else { 1i64 << 50 };
        let bias_p01 = if self.small_x { 1i64 << 31 } else { R1L0_BIAS_P01_RE as i64 };
        let t2_s0_re = _mm512_add_epi64(lin(t1_s0_re, t0_s0_re), _mm512_set1_epi64(1i64 << 25));
        let t2_s0_im = _mm512_add_epi64(lin(t1_s0_im, t0_s0_im), _mm512_set1_epi64(1i64 << 9));
        let t2_s1_re = _mm512_add_epi64(lin(t1_s1_re, t0_s1_re), _mm512_set1_epi64(1i64 << 25));
        let t2_s1_im = _mm512_add_epi64(lin(t1_s1_im, t0_s1_im), _mm512_set1_epi64(1i64 << 9));
        let t2_p00_re = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epi32(a0x, b0x), three(_mm512_mul_epi32(a0w, b0w))),
            _mm512_set1_epi64(bias_p00),
        );
        let t2_p00_im = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epi32(a0x, b0w), _mm512_mul_epi32(b0x, a0w)),
            _mm512_set1_epi64(1i64 << 35),
        );
        let t2_p01_re = _mm512_add_epi64(
            _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epi32(a0x, b1x), _mm512_mul_epi32(a1x, b0x)),
                three(_mm512_add_epi64(_mm512_mul_epi32(a0w, b1w), _mm512_mul_epi32(a1w, b0w))),
            ),
            _mm512_set1_epi64(bias_p01),
        );
        let t2_p01_im = _mm512_add_epi64(
            _mm512_add_epi64(
                _mm512_add_epi64(_mm512_mul_epi32(a0x, b1w), _mm512_mul_epi32(b1x, a0w)),
                _mm512_add_epi64(_mm512_mul_epi32(a1x, b0w), _mm512_mul_epi32(b0x, a1w)),
            ),
            _mm512_set1_epi64(1i64 << 35),
        );
        let t2_p11_re = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epi32(a1x, b1x), three(_mm512_mul_epi32(a1w, b1w))),
            _mm512_set1_epi64(bias_p00),
        );
        let t2_p11_im = _mm512_add_epi64(
            _mm512_add_epi64(_mm512_mul_epi32(a1x, b1w), _mm512_mul_epi32(b1x, a1w)),
            _mm512_set1_epi64(1i64 << 35),
        );

        self.mac_small2_slot(2, 0, t2_s0_re, &el);
        self.mac_small2_slot(2, 1, t2_s0_im, &el);
        self.mac_small2_slot(2, 2, t2_s1_re, &el);
        self.mac_small2_slot(2, 3, t2_s1_im, &el);
        if self.small_x {
            self.mac_small2_slot(2, 4, t2_p00_re, &el);
            self.mac_small2_slot(2, 6, t2_p01_re, &el);
            self.mac_small2_slot(2, 8, t2_p11_re, &el);
        } else {
            self.mac_small3_slot(2, 4, t2_p00_re, &el);
            self.mac_small3_slot(2, 6, t2_p01_re, &el);
            self.mac_small3_slot(2, 8, t2_p11_re, &el);
        }
        self.mac_small2_slot(2, 5, t2_p00_im, &el);
        self.mac_small2_slot(2, 7, t2_p01_im, &el);
        self.mac_small2_slot(2, 9, t2_p11_im, &el);

        self.pending += 1;
        if self.pending == ROUND1_L0_IFMA_FOLD {
            self.fold();
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn fold(&mut self) {
        if self.pending == 0 {
            return;
        }
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let z = _mm512_setzero_si512();
        for t in 0..3 {
            if t == 1 && !self.has1 {
                continue;
            }
            for s in 0..10 {
                for k in 0..4 {
                    let a = self.acc[t][s][k];
                    let r = reduce3_f8(a[0], a[1], a[2], v_mask52, v_k104, v_eps, v_p, v_one);
                    self.sum[t][s][k] = add_f8(self.sum[t][s][k], r, v_eps, v_p);
                    self.acc[t][s][k] = [z; 3];
                }
            }
        }
        self.pending = 0;
    }

    /// Lane-summed totals `[t][term][part]` for `term in 0..5` (`[s0, s1, p00, p01, p11]`); resets.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn take(&mut self) -> [[[Fq4; 2]; 5]; 3] {
        self.fold();
        let has1 = self.has1;
        self.has1 = false;
        let z = _mm512_setzero_si512();
        let sum_fq4x8 = |v: Fq4x8| -> Fq4 {
            let mut c = [F::ZERO; 4];
            for k in 0..4 {
                let mut lanes = [0u64; 8];
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v[k]);
                c[k] = lanes.iter().fold(F::ZERO, |a, &x| a.add(F(x)));
            }
            Fq4::from_base_coeffs(c[0], c[2], c[1], c[3])
        };
        let e_tot = sum_fq4x8(self.e_sum);
        self.e_sum = [z; 4];

        let t2_biases: [u64; 10] = [
            1u64 << 25,
            1u64 << 9,
            1u64 << 25,
            1u64 << 9,
            if self.small_x { 1u64 << 30 } else { 1u64 << 50 },
            1u64 << 35,
            if self.small_x { 1u64 << 31 } else { R1L0_BIAS_P01_RE },
            1u64 << 35,
            if self.small_x { 1u64 << 30 } else { 1u64 << 50 },
            1u64 << 35,
        ];
        let mut out = [[[Fq4::ZERO; 2]; 5]; 3];
        for (t, ot) in out.iter_mut().enumerate() {
            if t == 1 && !has1 {
                continue;
            }
            for s in 0..10 {
                let fv = [
                    self.sum[t][s][0],
                    self.sum[t][s][1],
                    self.sum[t][s][2],
                    self.sum[t][s][3],
                ];
                self.sum[t][s] = [z; 4];
                let mut val = sum_fq4x8(fv);
                if t == 2 {
                    val = val - e_tot.mul_f(F(t2_biases[s]));
                }
                ot[s / 2][s % 2] = val;
            }
        }
        out
    }
}

/// Eight-lane AVX-512 IFMA GKR cubic summand accumulator specialized for unit numerators
/// (`p_L = p_R = 1`): uses `q_L + q_R + alpha * q_L * q_R = alpha * (q_L + alpha^-1)(q_R + alpha^-1) - alpha^-1`,
/// halving the `Fq4 x Fq4` products from 4 to 2 per evaluation point `t`.
pub(crate) struct GkrSummandUnitIfma8 {
    acc: [IfmaFq4ProdAcc; 3],
    alpha: Fq4,
    inv_alpha: Fq4,
    inv_alpha_vec: Fq4x8,
    e_sum: Fq4,
}

impl GkrSummandUnitIfma8 {
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn new(alpha: Fq4) -> Self {
        debug_assert!(!alpha.is_zero());
        let inv_alpha = alpha.inv();
        let v = fq4_coords(inv_alpha);
        Self {
            acc: [IfmaFq4ProdAcc::new(), IfmaFq4ProdAcc::new(), IfmaFq4ProdAcc::new()],
            alpha,
            inv_alpha,
            inv_alpha_vec: core::array::from_fn(|k| _mm512_set1_epi64(v[k] as i64)),
            e_sum: Fq4::ZERO,
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accum_t(
        &mut self,
        t: usize,
        pe: &[(__m512i, __m512i); 9],
        v: &[Fq4x8; 2],
        v_mask52: __m512i,
        v_k104: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
        v_one: __m512i,
    ) {
        let vl = kara9_splits_f8(v[0], v_mask52, v_eps);
        let vr = kara9_splits_f8(v[1], v_mask52, v_eps);
        let prod = fq4x8_mul_splits(&vl, &vr, v_mask52, v_k104, v_eps, v_p, v_one);
        self.acc[t].mac8_splits(pe, prod, v_mask52, v_eps);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add8_soa(
        &mut self,
        ev: Fq4x8,
        e_chunk_sum: Fq4,
        q0: &[Fq4x8; 2],
        q1: &[Fq4x8; 2],
        skip1: bool,
        v_mask52: __m512i,
        v_k104: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
        v_one: __m512i,
    ) {
        self.e_sum = self.e_sum.add(e_chunk_sum);
        let a = [
            fq4x8_add(q0[0], self.inv_alpha_vec, v_eps, v_p),
            fq4x8_add(q0[1], self.inv_alpha_vec, v_eps, v_p),
        ];
        let b = [
            fq4x8_add(q1[0], self.inv_alpha_vec, v_eps, v_p),
            fq4x8_add(q1[1], self.inv_alpha_vec, v_eps, v_p),
        ];
        let pe = kara9_splits_f8(ev, v_mask52, v_eps);
        self.accum_t(0, &pe, &a, v_mask52, v_k104, v_eps, v_p, v_one);
        if !skip1 {
            self.accum_t(1, &pe, &b, v_mask52, v_k104, v_eps, v_p, v_one);
        }
        let c = [
            fq4x8_sub(fq4x8_add(b[0], b[0], v_eps, v_p), a[0], v_eps),
            fq4x8_sub(fq4x8_add(b[1], b[1], v_eps, v_p), a[1], v_eps),
        ];
        self.accum_t(2, &pe, &c, v_mask52, v_k104, v_eps, v_p, v_one);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn add8(
        &mut self,
        e: &[Fq4; 8],
        q0: &[[Fq4; 8]; 2],
        q1: &[[Fq4; 8]; 2],
        skip1: bool,
    ) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let e_chunk = e.iter().fold(Fq4::ZERO, |s, &x| s.add(x));
        let ev = load_fq4x8(e.as_ptr(), idx01, idx23);
        let a = [
            load_fq4x8(q0[0].as_ptr(), idx01, idx23),
            load_fq4x8(q0[1].as_ptr(), idx01, idx23),
        ];
        let b = [
            load_fq4x8(q1[0].as_ptr(), idx01, idx23),
            load_fq4x8(q1[1].as_ptr(), idx01, idx23),
        ];
        self.add8_soa(ev, e_chunk, &a, &b, skip1, v_mask52, v_k104, v_eps, v_p, v_one);
    }

    pub(crate) fn take(&mut self, skip1: bool) -> [Fq4; 3] {
        let e_tot = core::mem::replace(&mut self.e_sum, Fq4::ZERO);
        let corr = self.inv_alpha * e_tot;
        core::array::from_fn(|t| {
            let s = core::mem::replace(&mut self.acc[t], IfmaFq4ProdAcc::new()).reduce();
            if t == 1 && skip1 {
                Fq4::ZERO
            } else {
                self.alpha * s - corr
            }
        })
    }
}

/// Evaluate unit-numerator pair-packed `[q_L0, q_R0, q_L1, q_R1]` entries (`full_pairs` full pairs,
/// plus at most one trailing partial/boundary pair handled by the caller) weighted by `eq_lo`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn eval_unit_pairs_ifma(
    pairs_buf: &[[Fq4; 4]],
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(pairs_cnt <= pairs_buf.len() && !alpha.is_zero());
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let mut kern = GkrSummandUnitIfma8::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut u = 0usize;
    let base_ptr = pairs_buf.as_ptr() as *const Fq4;

    while u + 8 <= pairs_cnt {
        let ep = eq_lo.as_ptr().add(u);
        let mut e8 = Fq4::ZERO;
        for l in 0..8 {
            e8 = e8.add(*ep.add(l));
        }
        ei = ei.add(e8);
        let ev = load_fq4x8(ep, idx01, idx23);
        let p0 = base_ptr.add(4 * u);
        let q0 = [
            load_fq4x8_strided(p0, 4, idx01, idx23),
            load_fq4x8_strided(p0.add(1), 4, idx01, idx23),
        ];
        let q1 = [
            load_fq4x8_strided(p0.add(2), 4, idx01, idx23),
            load_fq4x8_strided(p0.add(3), 4, idx01, idx23),
        ];
        kern.add8_soa(ev, e8, &q0, &q1, skip1, v_mask52, v_k104, v_eps, v_p, v_one);
        u += 8;
    }

    let mut gi = kern.take(skip1);
    while u < pairs_cnt {
        let e = eq_lo[u];
        ei = ei.add(e);
        let p = pairs_buf[u];
        let v0 = [Fq4::ONE, Fq4::ONE, p[0], p[1]];
        let v1 = [Fq4::ONE, Fq4::ONE, p[2], p[3]];
        let v2 = [Fq4::ONE, Fq4::ONE, p[2] + p[2] - p[0], p[3] + p[3] - p[1]];
        gi[0] = gi[0] + summand(alpha, e, v0);
        if !skip1 {
            gi[1] = gi[1] + summand(alpha, e, v1);
        }
        gi[2] = gi[2] + summand(alpha, e, v2);
        u += 1;
    }
    (gi, ei)
}

/// Fused bind + unit-numerator summand evaluation on pair-packed `[q_L0, q_R0, q_L1, q_R1]` arrays:
/// folds `src[2*(u_base+off)]` -> `(nq_L0, nq_R0)` and `src[2*(u_base+off)+1]` -> `(nq_L1, nq_R1)`,
/// writes `[nq_L0, nq_R0, nq_L1, nq_R1]` to `dst_block[off]`, and accumulates unit summands.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gkr_bind_and_eval_unit_pairs_ifma(
    src: &[[Fq4; 4]],
    r: Fq4,
    dst_block: &mut [[Fq4; 4]],
    u_base: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(dst_block.len() >= pairs_cnt && 2 * (u_base + pairs_cnt) <= src.len());
    debug_assert!(!alpha.is_zero());

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rc = Fq4ConstIfma::new(r);
    let mut kern = GkrSummandUnitIfma8::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = dst_block.as_mut_ptr();

    while off + 8 <= pairs_cnt {
        let p_src = src_ptr.add(8 * (u_base + off));
        let mut w = [[[v_one; 4]; 4]; 1];
        for j in 0..2 {
            let s0 = load_fq4x8_strided(p_src.add(j), 8, idx01, idx23);
            let s1 = load_fq4x8_strided(p_src.add(2 + j), 8, idx01, idx23);
            let d0 = fq4x8_mul_const(fq4x8_sub(s1, s0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w[0][j] = fq4x8_add(s0, d0, v_eps, v_p);

            let s2 = load_fq4x8_strided(p_src.add(4 + j), 8, idx01, idx23);
            let s3 = load_fq4x8_strided(p_src.add(6 + j), 8, idx01, idx23);
            let d1 = fq4x8_mul_const(fq4x8_sub(s3, s2, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w[0][2 + j] = fq4x8_add(s2, d1, v_eps, v_p);
        }
        store_entry4x8_strided(dst_ptr.add(off), 1, &w[0]);

        let ep = eq_lo.as_ptr().add(off);
        let mut e8 = Fq4::ZERO;
        for l in 0..8 {
            e8 = e8.add(*ep.add(l));
        }
        ei = ei.add(e8);
        let ev = load_fq4x8(ep, idx01, idx23);
        kern.add8_soa(
            ev,
            e8,
            &[w[0][0], w[0][1]],
            &[w[0][2], w[0][3]],
            skip1,
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        off += 8;
    }

    let mut gi = kern.take(skip1);
    while off < pairs_cnt {
        let s0 = src[2 * (u_base + off)];
        let s1 = src[2 * (u_base + off) + 1];
        let p = [
            lerp(s0[0], s0[2], r),
            lerp(s0[1], s0[3], r),
            lerp(s1[0], s1[2], r),
            lerp(s1[1], s1[3], r),
        ];
        dst_block[off] = p;
        let e = eq_lo[off];
        ei = ei.add(e);
        let v0 = [Fq4::ONE, Fq4::ONE, p[0], p[1]];
        let v1 = [Fq4::ONE, Fq4::ONE, p[2], p[3]];
        let v2 = [Fq4::ONE, Fq4::ONE, p[2] + p[2] - p[0], p[3] + p[3] - p[1]];
        gi[0] = gi[0] + summand(alpha, e, v0);
        if !skip1 {
            gi[1] = gi[1] + summand(alpha, e, v1);
        }
        gi[2] = gi[2] + summand(alpha, e, v2);
        off += 1;
    }
    (gi, ei)
}

/// Bind pair-packed unit-numerator entries: `out[u] = [lerp(s0[0..2], s0[2..4], r), lerp(s1[0..2], s1[2..4], r)]`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn gkr_fold_unit_pairs_ifma(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let pairs = out.len().min(src.len() / 2);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = out.as_mut_ptr();
    let mut u = 0usize;
    while u + 8 <= pairs {
        let p_src = src_ptr.add(8 * u);
        let mut w = [[v_one; 4]; 4];
        for j in 0..2 {
            let s0 = load_fq4x8_strided(p_src.add(j), 8, idx01, idx23);
            let s1 = load_fq4x8_strided(p_src.add(2 + j), 8, idx01, idx23);
            let d0 = fq4x8_mul_const(fq4x8_sub(s1, s0, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w[j] = fq4x8_add(s0, d0, v_eps, v_p);

            let s2 = load_fq4x8_strided(p_src.add(4 + j), 8, idx01, idx23);
            let s3 = load_fq4x8_strided(p_src.add(6 + j), 8, idx01, idx23);
            let d1 = fq4x8_mul_const(fq4x8_sub(s3, s2, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            w[2 + j] = fq4x8_add(s2, d1, v_eps, v_p);
        }
        store_entry4x8_strided(dst_ptr.add(u), 1, &w);
        u += 8;
    }
    while u < pairs {
        let s0 = src[2 * u];
        let s1 = src[2 * u + 1];
        out[u] = [
            lerp(s0[0], s0[2], r),
            lerp(s0[1], s0[3], r),
            lerp(s1[0], s1[2], r),
            lerp(s1[1], s1[3], r),
        ];
        u += 1;
    }
}
