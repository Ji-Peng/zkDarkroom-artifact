//! 4-lane AVX2 + BMI2 + ADX kernels for streaming GKR-LogUp.
//!
//! Mirrors `ifma.rs` using 32-bit-radix `vpmuludq` (`32x32->64`) and 4-limb lazy Solinas
//! reduction from `crate::sc2_avx2`. Small-key inner loops (`< 2^20`) accumulate directly into
//! unsplit 64-bit products without per-step masking or shifting, reducing once at block end.

use super::{
    combine, lerp, summand, Fraction, KEY_MASK, PAD, PACKED_VALUE_SHIFT,
};
use crate::fext::Fq4;
use crate::field::F;
use crate::sc2_avx2::{
    add_f4, avx2_mac_4limb, deinterleave_fq4x4, fq4x4_add, fq4x4_mul2_sum_kara, fq4x4_mul_const,
    fq4x4_mul_const_kara, fq4x4_mul_kara, fq4x4_sub, load_fq4x4, load_fq4x4_strided, reduce4_f4,
    store_fq4x4, sub_f4, transpose_soa_to_aos, Avx2Fq4ProdAcc, Fq4ConstAvx2, Fq4x4, Fq4x4Consts,
    Kara9Vec,
};
use core::arch::x86_64::*;

/// Four `F_{q^2}` elements in SoA `[re, im]`.
type Fq2x4 = [__m256i; 2];

/// Pre-split broadcast 32-bit limbs `(lo, hi)` of four power-basis coordinates of an `Fq4`.
type Fq4Limbs32 = [(__m256i, __m256i); 4];

/// Power-basis coordinates `[c0.c0, c1.c0, c0.c1, c1.c1]` of `x`.
#[inline(always)]
fn fq4_coords(x: Fq4) -> [u64; 4] {
    [x.c0.c0.0, x.c1.c0.0, x.c0.c1.0, x.c1.c1.0]
}

/// Multiply an `Fq4` by the quadratic subfield generator `u` (`u^2 = 3`).
#[inline(always)]
fn mul_u(x: Fq4) -> Fq4 {
    Fq4::from_base_coeffs(x.c0.c1.mul_eta(), x.c0.c0, x.c1.c1.mul_eta(), x.c1.c0)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn three_v(x: __m256i) -> __m256i {
    _mm256_add_epi64(x, _mm256_add_epi64(x, x))
}

/// Transpose 4×4 `u64` matrix held in 4 YMM registers: `r_k = [a_{k,0..4}]` -> `c_j = [a_{0..4,j}]`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_4x4_u64(
    r0: __m256i,
    r1: __m256i,
    r2: __m256i,
    r3: __m256i,
) -> [__m256i; 4] {
    let t0 = _mm256_unpacklo_epi64(r0, r1);
    let t1 = _mm256_unpackhi_epi64(r0, r1);
    let t2 = _mm256_unpacklo_epi64(r2, r3);
    let t3 = _mm256_unpackhi_epi64(r2, r3);
    [
        _mm256_permute2x128_si256::<0x20>(t0, t2),
        _mm256_permute2x128_si256::<0x20>(t1, t3),
        _mm256_permute2x128_si256::<0x31>(t0, t2),
        _mm256_permute2x128_si256::<0x31>(t1, t3),
    ]
}

/// Store 4 SoA `[Fq4; 4]` entries (`w[0..4]`) to `dst[0]`, `dst[stride]`, `dst[2*stride]`, `dst[3*stride]`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_entry4x4_strided(dst: *mut [Fq4; 4], stride: usize, w: &[Fq4x4; 4]) {
    let a: [[__m256i; 4]; 4] = core::array::from_fn(|j| transpose_soa_to_aos(w[j]));
    for l in 0..4 {
        let p = dst.add(l * stride) as *mut __m256i;
        _mm256_storeu_si256(p, a[0][l]);
        _mm256_storeu_si256(p.add(1), a[1][l]);
        _mm256_storeu_si256(p.add(2), a[2][l]);
        _mm256_storeu_si256(p.add(3), a[3][l]);
    }
}

/// Load 4 contiguous `Fraction` values into SoA `(numerator, denominator)`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_frac4(src: *const Fraction) -> (Fq4x4, Fq4x4) {
    let base = src as *const Fq4;
    (load_fq4x4_strided(base, 2), load_fq4x4_strided(base.add(1), 2))
}

/// Store 4 SoA `Fraction` values `(p, q)` into contiguous `dst[0..4]`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_frac4(dst: *mut Fraction, p: Fq4x4, q: Fq4x4) {
    let pa = transpose_soa_to_aos(p);
    let qa = transpose_soa_to_aos(q);
    for l in 0..4 {
        let fp = dst.add(l) as *mut __m256i;
        _mm256_storeu_si256(fp, pa[l]);
        _mm256_storeu_si256(fp.add(1), qa[l]);
    }
}

/// Combine `out.len()` consecutive pairs `prev[2*(first_out+k) .. 2*(first_out+k)+2]` into `out`
/// using 4-lane AVX2 Karatsuba-9.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn combine_slice_avx2(
    prev: &[Fraction],
    first_out: usize,
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let c = Fq4x4Consts::new();
    let plen = prev.len();
    let dst = out.as_mut_ptr() as *mut Fraction;
    let mut k = 0usize;
    while k + 4 <= out.len() && 2 * (first_out + k) + 8 <= plen {
        let base = 2 * (first_out + k);
        let src = prev.as_ptr().add(base);
        let (p0, q0) = load_frac4(src);
        let (p1, q1) = load_frac4(src.add(4));
        let (pl, pr) = deinterleave_fq4x4(p0, p1);
        let (ql, qr) = deinterleave_fq4x4(q0, q1);
        let (p, q) = combine4_avx2(pl, ql, pr, qr, &c);
        store_frac4(dst.add(k), p, q);
        k += 4;
    }
    while k < out.len() {
        let base = 2 * (first_out + k);
        let a = prev[base];
        let b = prev.get(base + 1).copied().unwrap_or(Fraction::ZERO);
        out[k].write(if a == Fraction::ZERO && b == Fraction::ZERO {
            Fraction::ZERO
        } else {
            combine(a, b)
        });
        k += 1;
    }
}

/// Build two consecutive tree levels (`mid_out` and `top_out`) from `prev` in a single pass using
/// 4-lane AVX2 Karatsuba-9, halving memory traffic and parallel barriers.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn build_two_levels_chunk_avx2(
    prev: &[Fraction],
    top_first: usize,
    mid_out: &mut [core::mem::MaybeUninit<Fraction>],
    top_out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let c = Fq4x4Consts::new();
    let plen = prev.len();
    let mlen = mid_out.len();
    let mid_ptr = mid_out.as_mut_ptr() as *mut Fraction;
    let top_ptr = top_out.as_mut_ptr() as *mut Fraction;
    let mut t = 0usize;
    while t + 4 <= top_out.len() && 2 * t + 8 <= mlen && 4 * (top_first + t) + 16 <= plen {
        let src = prev.as_ptr().add(4 * (top_first + t));
        let (p0, q0) = load_frac4(src);
        let (p1, q1) = load_frac4(src.add(4));
        let (pl0, pr0) = deinterleave_fq4x4(p0, p1);
        let (ql0, qr0) = deinterleave_fq4x4(q0, q1);
        let (mp0, mq0) = combine4_avx2(pl0, ql0, pr0, qr0, &c);
        store_frac4(mid_ptr.add(2 * t), mp0, mq0);

        let (p2, q2) = load_frac4(src.add(8));
        let (p3, q3) = load_frac4(src.add(12));
        let (pl1, pr1) = deinterleave_fq4x4(p2, p3);
        let (ql1, qr1) = deinterleave_fq4x4(q2, q3);
        let (mp1, mq1) = combine4_avx2(pl1, ql1, pr1, qr1, &c);
        store_frac4(mid_ptr.add(2 * t + 4), mp1, mq1);

        let (tpl, tpr) = deinterleave_fq4x4(mp0, mp1);
        let (tql, tqr) = deinterleave_fq4x4(mq0, mq1);
        let (tp, tq) = combine4_avx2(tpl, tql, tpr, tqr, &c);
        store_frac4(top_ptr.add(t), tp, tq);
        t += 4;
    }
    while t < top_out.len() {
        let m0_idx = 2 * t;
        let p0_base = 4 * (top_first + t);
        let a0 = prev[p0_base];
        let b0 = prev.get(p0_base + 1).copied().unwrap_or(Fraction::ZERO);
        let m0 = if a0 == Fraction::ZERO && b0 == Fraction::ZERO {
            Fraction::ZERO
        } else {
            combine(a0, b0)
        };
        mid_out[m0_idx].write(m0);
        let m1 = if m0_idx + 1 < mlen {
            let a1 = prev[p0_base + 2];
            let b1 = prev.get(p0_base + 3).copied().unwrap_or(Fraction::ZERO);
            let v = if a1 == Fraction::ZERO && b1 == Fraction::ZERO {
                Fraction::ZERO
            } else {
                combine(a1, b1)
            };
            mid_out[m0_idx + 1].write(v);
            v
        } else {
            Fraction::ZERO
        };
        top_out[t].write(if m0 == Fraction::ZERO && m1 == Fraction::ZERO {
            Fraction::ZERO
        } else {
            combine(m0, m1)
        });
        t += 1;
    }
}

/// Compute `out.len()` `[sum e_b p_L, sum e_b p_R, sum e_b q_L, sum e_b q_R]` blocks from
/// `vals` (`block = 2 << rs.len()` fractions per output) via 4-lane AVX2 multilinear lerp.
/// Supports `rs.len() == 1` (1 `fq4x4_mul_const`/block) and `rs.len() == 2` (3 muls/block).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn block_sums_lerp_avx2(
    vals: &[Fraction],
    rs: &[Fq4],
    out: &mut [core::mem::MaybeUninit<[Fq4; 4]>],
) {
    debug_assert!(rs.len() == 1 || rs.len() == 2);
    let c = Fq4x4Consts::new();
    let r0c = Fq4ConstAvx2::new(rs[0]);
    let dst = out.as_mut_ptr() as *mut Fq4;
    if rs.len() == 1 {
        debug_assert!(vals.len() >= 4 * out.len());
        let mut src = vals.as_ptr() as *const Fq4;
        for k in 0..out.len() {
            let v0 = load_fq4x4(src);
            let v1 = load_fq4x4(src.add(4));
            let res = fq4x4_add(v0, fq4x4_mul_const(fq4x4_sub(v1, v0, &c), &r0c, &c), &c);
            let swapped = [
                _mm256_permute4x64_epi64::<0xD8>(res[0]),
                _mm256_permute4x64_epi64::<0xD8>(res[1]),
                _mm256_permute4x64_epi64::<0xD8>(res[2]),
                _mm256_permute4x64_epi64::<0xD8>(res[3]),
            ];
            store_fq4x4(dst.add(4 * k), swapped);
            src = src.add(8);
        }
    } else {
        debug_assert!(vals.len() >= 8 * out.len());
        let r1c = Fq4ConstAvx2::new(rs[1]);
        let mut src = vals.as_ptr() as *const Fq4;
        for k in 0..out.len() {
            let v0 = load_fq4x4(src);
            let v1 = load_fq4x4(src.add(4));
            let l0 = fq4x4_add(v0, fq4x4_mul_const(fq4x4_sub(v1, v0, &c), &r0c, &c), &c);
            let v2 = load_fq4x4(src.add(8));
            let v3 = load_fq4x4(src.add(12));
            let l1 = fq4x4_add(v2, fq4x4_mul_const(fq4x4_sub(v3, v2, &c), &r0c, &c), &c);
            let res = fq4x4_add(l0, fq4x4_mul_const(fq4x4_sub(l1, l0, &c), &r1c, &c), &c);
            let swapped = [
                _mm256_permute4x64_epi64::<0xD8>(res[0]),
                _mm256_permute4x64_epi64::<0xD8>(res[1]),
                _mm256_permute4x64_epi64::<0xD8>(res[2]),
                _mm256_permute4x64_epi64::<0xD8>(res[3]),
            ];
            store_fq4x4(dst.add(4 * k), swapped);
            src = src.add(16);
        }
    }
}

/// Multiply-accumulate `val * (lo + hi * 2^32)` where `val < 2^32` (single 32-bit limb) into
/// 3-limb accumulator `(r0, r1, r2)` (`r3 = 0`). Uses only 2 `vpmuludq`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mac_u32_3limb(
    r0: &mut __m256i,
    r1: &mut __m256i,
    r2: &mut __m256i,
    val: __m256i,
    lo: __m256i,
    hi: __m256i,
    mask32: __m256i,
) {
    let p0 = _mm256_mul_epu32(val, lo);
    let p1 = _mm256_mul_epu32(val, hi);
    *r0 = _mm256_add_epi64(*r0, _mm256_and_si256(p0, mask32));
    *r1 = _mm256_add_epi64(
        *r1,
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p0), _mm256_and_si256(p1, mask32)),
    );
    *r2 = _mm256_add_epi64(*r2, _mm256_srli_epi64::<32>(p1));
}

/// Broadcast 32-bit limbs of `e` and `u * e`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eq_limbs32(e: Fq4) -> [Fq4Limbs32; 2] {
    let ev = [fq4_coords(e), fq4_coords(mul_u(e))];
    core::array::from_fn(|s| {
        core::array::from_fn(|c| {
            (
                _mm256_set1_epi64x((ev[s][c] & 0xffff_ffff) as i64),
                _mm256_set1_epi64x((ev[s][c] >> 32) as i64),
            )
        })
    })
}

/// Load 4 pairs `(keys[off(l)], keys[off(l) + 1])` via 64-bit loads and unpack `(x0, w0, x1, w1)`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_key_pairs4(
    keys: &[u32],
    off: impl Fn(usize) -> usize,
    v_key_mask: __m256i,
    v_byte_mask: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let ptr = keys.as_ptr();
    let pairs: [u64; 4] = core::array::from_fn(|l| {
        core::ptr::read_unaligned(ptr.add(off(l)) as *const u64)
    });
    let pk = _mm256_loadu_si256(pairs.as_ptr() as *const __m256i);
    unpack_pair4(pk, v_key_mask, v_byte_mask)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_pair4(
    pk: __m256i,
    v_key_mask: __m256i,
    v_byte_mask: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    const VALUE_SHIFT_I32: i32 = PACKED_VALUE_SHIFT as i32;
    let x0 = _mm256_and_si256(pk, v_key_mask);
    let w0 = _mm256_and_si256(_mm256_srli_epi64::<VALUE_SHIFT_I32>(pk), v_byte_mask);
    let hi = _mm256_srli_epi64::<32>(pk);
    let x1 = _mm256_and_si256(hi, v_key_mask);
    let w1 = _mm256_srli_epi64::<VALUE_SHIFT_I32>(hi);
    (x0, w0, x1, w1)
}

/// Reduce unsplit 2-limb sum `(s0, s1)` representing `s0 + s1 * 2^32` (each `< 2^64`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_unsplit2_f4(s0: __m256i, s1: __m256i, c: &Fq4x4Consts) -> __m256i {
    let r0 = _mm256_and_si256(s0, c.mask32);
    let r1 = _mm256_add_epi64(_mm256_srli_epi64::<32>(s0), _mm256_and_si256(s1, c.mask32));
    let r2 = _mm256_srli_epi64::<32>(s1);
    reduce4_f4(r0, r1, r2, _mm256_setzero_si256(), c)
}

/// Horizontal sum of 4 `Fq4` lanes in SoA `Fq4x4`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum_fq4x4(v: Fq4x4) -> Fq4 {
    let mut c = [F::ZERO; 4];
    for k in 0..4 {
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v[k]);
        c[k] = lanes.iter().fold(F::ZERO, |a, &x| a.add(F(x)));
    }
    Fq4::from_base_coeffs(c[0], c[2], c[1], c[3])
}

// ============================================================================
// GKR Cubic Summand, Eval, Bind-and-Eval, Fold (4-lane AVX2)
// ============================================================================

/// Four-lane AVX2 GKR cubic summand accumulator with Karatsuba-9 dual products.
pub(crate) struct GkrSummandAvx2 {
    acc: [Avx2Fq4ProdAcc; 3],
    alpha: Fq4ConstAvx2,
}

impl GkrSummandAvx2 {
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn new(alpha: Fq4) -> Self {
        Self {
            acc: [Avx2Fq4ProdAcc::new(), Avx2Fq4ProdAcc::new(), Avx2Fq4ProdAcc::new()],
            alpha: Fq4ConstAvx2::new(alpha),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn accum_t(
        &mut self,
        t: usize,
        pe: &Kara9Vec,
        v: &[Fq4x4; 4],
        c: &Fq4x4Consts,
    ) {
        let v3_k = Kara9Vec::new(v[3], c);
        let aq = fq4x4_mul_const_kara(&v3_k, &self.alpha, c);
        let w = fq4x4_add(v[1], aq, c);
        let v0_k = Kara9Vec::new(v[0], c);
        let v2_k = Kara9Vec::new(v[2], c);
        let w_k = Kara9Vec::new(w, c);
        let sum_pq = fq4x4_mul2_sum_kara(&v0_k, &v3_k, &v2_k, &w_k, c);
        let ps = Kara9Vec::new(sum_pq, c);
        self.acc[t].mac4_kara(pe, &ps, c.mask32);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn add4_soa(
        &mut self,
        ev: Fq4x4,
        a: &[Fq4x4; 4],
        b: &[Fq4x4; 4],
        skip1: bool,
        c: &Fq4x4Consts,
    ) {
        let pe = Kara9Vec::new(ev, c);
        self.accum_t(0, &pe, a, c);
        if !skip1 {
            self.accum_t(1, &pe, b, c);
        }
        let v2 = [
            fq4x4_sub(fq4x4_add(b[0], b[0], c), a[0], c),
            fq4x4_sub(fq4x4_add(b[1], b[1], c), a[1], c),
            fq4x4_sub(fq4x4_add(b[2], b[2], c), a[2], c),
            fq4x4_sub(fq4x4_add(b[3], b[3], c), a[3], c),
        ];
        self.accum_t(2, &pe, &v2, c);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add4(
        &mut self,
        e: &[Fq4; 4],
        v0: &[[Fq4; 4]; 4],
        v1: &[[Fq4; 4]; 4],
        skip1: bool,
    ) {
        let c = Fq4x4Consts::new();
        let ev = load_fq4x4(e.as_ptr());
        let a: [Fq4x4; 4] = core::array::from_fn(|j| load_fq4x4(v0[j].as_ptr()));
        let b: [Fq4x4; 4] = core::array::from_fn(|j| load_fq4x4(v1[j].as_ptr()));
        self.add4_soa(ev, &a, &b, skip1, &c);
    }

    pub(crate) fn take(&mut self) -> [Fq4; 3] {
        core::array::from_fn(|t| {
            core::mem::replace(&mut self.acc[t], Avx2Fq4ProdAcc::new()).reduce()
        })
    }
}

/// Evaluate the GKR cubic round summand over `pairs_cnt` pairs in `elems[..n_elems]`.
#[target_feature(enable = "avx2,bmi2,adx")]
pub(crate) unsafe fn eval_block_avx2(
    elems: &[[Fq4; 4]],
    n_elems: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(n_elems <= elems.len() && pairs_cnt <= n_elems.div_ceil(2) + 1);
    let c = Fq4x4Consts::new();
    let mut kern = GkrSummandAvx2::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut u = 0usize;
    let base_ptr = elems.as_ptr() as *const Fq4;

    while u + 4 <= pairs_cnt && 2 * (u + 4) <= n_elems {
        let ep = eq_lo.as_ptr().add(u);
        for l in 0..4 {
            ei = ei.add(*ep.add(l));
        }
        let ev = load_fq4x4(ep);
        let p0 = base_ptr.add(8 * u);
        let a: [Fq4x4; 4] = core::array::from_fn(|j| load_fq4x4_strided(p0.add(j), 8));
        let b: [Fq4x4; 4] = core::array::from_fn(|j| load_fq4x4_strided(p0.add(4 + j), 8));
        kern.add4_soa(ev, &a, &b, skip1, &c);
        u += 4;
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

/// Fused single-pass multilinear bind + next-round summand evaluation (4-lane AVX2).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gkr_bind_and_eval_block_avx2(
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
    debug_assert_eq!(
        dst_block.len(),
        (2 * (u_base + pairs_cnt)).min(half).saturating_sub(dst_elem_lo)
    );

    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let mut kern = GkrSummandAvx2::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = dst_block.as_mut_ptr();
    let z = _mm256_setzero_si256();

    while off + 4 <= pairs_cnt && 4 * (u_base + off + 4) <= n_src {
        let u = u_base + off;
        let p_src = src_ptr.add(16 * u);
        let mut w0 = [[z; 4]; 4];
        let mut w1 = [[z; 4]; 4];
        for j in 0..4 {
            let s0 = load_fq4x4_strided(p_src.add(j), 16);
            let s1 = load_fq4x4_strided(p_src.add(4 + j), 16);
            let d0 = fq4x4_mul_const(fq4x4_sub(s1, s0, &c), &rc, &c);
            w0[j] = fq4x4_add(s0, d0, &c);

            let s2 = load_fq4x4_strided(p_src.add(8 + j), 16);
            let s3 = load_fq4x4_strided(p_src.add(12 + j), 16);
            let d1 = fq4x4_mul_const(fq4x4_sub(s3, s2, &c), &rc, &c);
            w1[j] = fq4x4_add(s2, d1, &c);
        }
        store_entry4x4_strided(dst_ptr.add(2 * off), 2, &w0);
        store_entry4x4_strided(dst_ptr.add(2 * off + 1), 2, &w1);

        let ep = eq_lo.as_ptr().add(off);
        for l in 0..4 {
            ei = ei.add(*ep.add(l));
        }
        let ev = load_fq4x4(ep);
        kern.add4_soa(ev, &w0, &w1, skip1, &c);
        off += 4;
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

/// Fused in-place split-half fold `a[k] = lerp(a[k], b[k], r)` + round summand evaluation.
#[target_feature(enable = "avx2,bmi2,adx")]
pub(crate) unsafe fn gkr_fold_two_and_eval_block_avx2(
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
    debug_assert!(pairs_cnt <= n.div_ceil(2) + 1);

    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let mut kern = GkrSummandAvx2::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr() as *const Fq4;
    let z = _mm256_setzero_si256();

    while off + 4 <= pairs_cnt && 2 * (off + 4) <= n {
        let pa = a_ptr.add(2 * off) as *const Fq4;
        let pb = b_ptr.add(8 * off);
        let mut w0 = [[z; 4]; 4];
        let mut w1 = [[z; 4]; 4];
        for j in 0..4 {
            let a0 = load_fq4x4_strided(pa.add(j), 8);
            let b0 = load_fq4x4_strided(pb.add(j), 8);
            w0[j] = fq4x4_add(a0, fq4x4_mul_const(fq4x4_sub(b0, a0, &c), &rc, &c), &c);

            let a1 = load_fq4x4_strided(pa.add(4 + j), 8);
            let b1 = load_fq4x4_strided(pb.add(4 + j), 8);
            w1[j] = fq4x4_add(a1, fq4x4_mul_const(fq4x4_sub(b1, a1, &c), &rc, &c), &c);
        }
        store_entry4x4_strided(a_ptr.add(2 * off), 2, &w0);
        store_entry4x4_strided(a_ptr.add(2 * off + 1), 2, &w1);

        let ep = eq_lo.as_ptr().add(off);
        for l in 0..4 {
            ei = ei.add(*ep.add(l));
        }
        let ev = load_fq4x4(ep);
        kern.add4_soa(ev, &w0, &w1, skip1, &c);
        off += 4;
    }

    let mut gi = kern.take();
    while off < pairs_cnt {
        let k0 = 2 * off;
        let w0 = if k0 < n {
            let v: [Fq4; 4] = core::array::from_fn(|j| lerp(a[k0][j], b[k0][j], r));
            a[k0] = v;
            v
        } else {
            PAD
        };
        let w1 = if k0 + 1 < n {
            let v: [Fq4; 4] = core::array::from_fn(|j| lerp(a[k0 + 1][j], b[k0 + 1][j], r));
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

/// Fold adjacent pairs `out[i][j] = lerp(src[2*i][j], src[2*i+1][j], r)`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gkr_fold_pairs_avx2(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let n = out.len().min(src.len() / 2);
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = out.as_mut_ptr();
    let z = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 4 <= n {
        let p = src_ptr.add(8 * i);
        let mut w = [[z; 4]; 4];
        for j in 0..4 {
            let s0 = load_fq4x4_strided(p.add(j), 8);
            let s1 = load_fq4x4_strided(p.add(4 + j), 8);
            w[j] = fq4x4_add(s0, fq4x4_mul_const(fq4x4_sub(s1, s0, &c), &rc, &c), &c);
        }
        store_entry4x4_strided(dst_ptr.add(i), 1, &w);
        i += 4;
    }
    while i < n {
        let (a, b) = (src[2 * i], src[2 * i + 1]);
        out[i] = core::array::from_fn(|j| lerp(a[j], b[j], r));
        i += 1;
    }
}

/// In-place fold `a[i][j] = lerp(a[i][j], b[i][j], r)`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gkr_fold_two_in_place_avx2(a: &mut [[Fq4; 4]], b: &[[Fq4; 4]], r: Fq4) {
    let n = a.len().min(b.len());
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr() as *const Fq4;
    let z = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 4 <= n {
        let pa = a_ptr.add(i) as *const Fq4;
        let pb = b_ptr.add(4 * i);
        let mut w = [[z; 4]; 4];
        for j in 0..4 {
            let va = load_fq4x4_strided(pa.add(j), 4);
            let vb = load_fq4x4_strided(pb.add(j), 4);
            w[j] = fq4x4_add(va, fq4x4_mul_const(fq4x4_sub(vb, va, &c), &rc, &c), &c);
        }
        store_entry4x4_strided(a_ptr.add(i), 1, &w);
        i += 4;
    }
    while i < n {
        let (va, vb) = (a[i], b[i]);
        a[i] = core::array::from_fn(|j| lerp(va[j], vb[j], r));
        i += 1;
    }
}

// ============================================================================
// Persistent Subtree Evaluation (node_values_avx2_into / with_sub_into)
// ============================================================================

/// Pre-split powers of `gamma` for degree-4 AVX2 node evaluation.
pub(crate) struct GkrGammaLimbsAvx2 {
    neg_pw1: Fq4Limbs32,
    neg_upw1: Fq4Limbs32,
    pw2: Fq4Limbs32,
    upw2: Fq4Limbs32,
    neg_pw3: Fq4Limbs32,
    neg_upw3: Fq4Limbs32,
    pw4: Fq4x4,
    dpw2: Fq4Limbs32,
    udpw2: Fq4Limbs32,
    neg_dpw3: Fq4Limbs32,
    neg_udpw3: Fq4Limbs32,
    dpw4: Fq4x4,
}

impl GkrGammaLimbsAvx2 {
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn new(pw: &[Fq4], dpw: &[Fq4]) -> Self {
        let limbs = |x: Fq4| -> Fq4Limbs32 {
            let v = fq4_coords(x);
            core::array::from_fn(|k| {
                (
                    _mm256_set1_epi64x((v[k] & 0xffff_ffff) as i64),
                    _mm256_set1_epi64x((v[k] >> 32) as i64),
                )
            })
        };
        let bcast = |x: Fq4| -> Fq4x4 {
            let v = fq4_coords(x);
            core::array::from_fn(|k| _mm256_set1_epi64x(v[k] as i64))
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

/// Multiply two unsigned small `Fq2x4` elements `(a0 < 2^35, a1 < 2^26)` and `(b0 < 2^35, b1 < 2^26)`
/// and accumulate into two 4-limb accumulators (`acc[0]` for real, `acc[1]` for imag).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul2_small_u_acc(
    acc: &mut [[__m256i; 4]; 2],
    a: Fq2x4,
    b: Fq2x4,
    mask32: __m256i,
) {
    let a0h = _mm256_srli_epi64::<32>(a[0]);
    let b0h = _mm256_srli_epi64::<32>(b[0]);
    let a1h = _mm256_srli_epi64::<32>(a[1]);
    let b1h = _mm256_srli_epi64::<32>(b[1]);
    let [a00, a01, a02, a03] = &mut acc[0];
    // acc[0] += a0 * b0 + 3 * (a1 * b1). Note `a1, b1` can reach ~2^33 for quadratic `pa[1], pb[1]`.
    avx2_mac_4limb(a00, a01, a02, a03, a[0], a0h, b[0], b0h, mask32);
    let a1_3 = three_v(a[1]);
    let a1_3h = _mm256_srli_epi64::<32>(a1_3);
    avx2_mac_4limb(a00, a01, a02, a03, a1_3, a1_3h, b[1], b1h, mask32);

    // acc[1] += a0 * b1 + a1 * b0.
    let [a10, a11, a12, a13] = &mut acc[1];
    avx2_mac_4limb(a10, a11, a12, a13, a[0], a0h, b[1], b1h, mask32);
    avx2_mac_4limb(a10, a11, a12, a13, a[1], a1h, b[0], b0h, mask32);
}

/// Mask of forbidden bits `14..23` for `x < 2^14` packed keys (`(key & SMALL_X_FORBID) == 0`).
pub(crate) const SMALL_X_FORBID: u32 = 0x00FF_C000;

/// Pre-broadcast weights for `gkr_leaf_sums4_avx2` and `gkr_level1_sums4_avx2`, hoisted out of
/// the 4-lane inner loop to avoid recomputing `mul_u(e)`, `gamma * s`, and `-gamma * e`.
pub(crate) struct LeafWeightsAvx2 {
    pub(crate) s: Fq4,
    pub(crate) gs: Fq4,
    el: Vec<[Fq4Limbs32; 2]>,
    ngel: Vec<[Fq4Limbs32; 2]>,
    two_gs: Fq4x4,
    g2s: Fq4x4,
    gc: Fq4ConstAvx2,
}

impl LeafWeightsAvx2 {
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn new(eqr: &[Fq4], gamma: Fq4) -> Self {
        let s = eqr.iter().fold(Fq4::ZERO, |a, &e| a + e);
        let gs = gamma * s;
        let two_gs_v = fq4_coords(gs + gs);
        let g2s_v = fq4_coords(gamma * gs);
        let two_gs = [
            _mm256_set1_epi64x(two_gs_v[0] as i64),
            _mm256_set1_epi64x(two_gs_v[1] as i64),
            _mm256_set1_epi64x(two_gs_v[2] as i64),
            _mm256_set1_epi64x(two_gs_v[3] as i64),
        ];
        let g2s = [
            _mm256_set1_epi64x(g2s_v[0] as i64),
            _mm256_set1_epi64x(g2s_v[1] as i64),
            _mm256_set1_epi64x(g2s_v[2] as i64),
            _mm256_set1_epi64x(g2s_v[3] as i64),
        ];
        let el = eqr.iter().map(|&e| eq_limbs32(e)).collect();
        let ngel = if eqr.len() <= 2 {
            eqr.iter().map(|&e| eq_limbs32(Fq4::ZERO - gamma * e)).collect()
        } else {
            Vec::new()
        };
        Self { s, gs, el, ngel, two_gs, g2s, gc: Fq4ConstAvx2::new(gamma) }
    }

    #[inline]
    pub(crate) fn nb(&self) -> usize {
        self.el.len()
    }
}

/// Evaluate 4 consecutive degree-4 (level-2) node fractions `(Q'(gamma), Q(gamma))` over `keys[0..16]`.
/// Automatically takes the `x < 2^14` fast path (43% fewer multiplies, 33% fewer reductions,
/// unsplit 2-limb derivative accumulators) whenever bits `14..23` of all 16 keys are zero.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eval_quartic4(
    keys: *const u32,
    g: &GkrGammaLimbsAvx2,
    c: &Fq4x4Consts,
) -> (Fq4x4, Fq4x4) {
    let z = _mm256_setzero_si256();
    let y0 = _mm256_loadu_si256(keys as *const __m256i);
    let y1 = _mm256_loadu_si256(keys.add(8) as *const __m256i);
    let is_small_x = _mm256_testz_si256(
        _mm256_or_si256(y0, y1),
        _mm256_set1_epi32(SMALL_X_FORBID as i32),
    ) != 0;
    let t0 = _mm256_permute4x64_epi64::<0xD8>(y0);
    let t1 = _mm256_permute4x64_epi64::<0xD8>(y1);
    let ev = _mm256_permute2x128_si256::<0x20>(t0, t1);
    let od = _mm256_permute2x128_si256::<0x31>(t0, t1);

    let v_key_mask = _mm256_set1_epi64x(KEY_MASK as i64);
    let v_byte_mask = _mm256_set1_epi64x(0xFF);

    let (xa, wa, xb, wb) = unpack_pair4(ev, v_key_mask, v_byte_mask);
    let wwa = _mm256_mul_epu32(wa, wb);
    let sa = [_mm256_add_epi64(xa, xb), _mm256_add_epi64(wa, wb)];
    let pa = [
        _mm256_add_epi64(_mm256_mul_epu32(xa, xb), three_v(wwa)),
        _mm256_add_epi64(_mm256_mul_epu32(xa, wb), _mm256_mul_epu32(xb, wa)),
    ];

    let (xc, wc, xd, wd) = unpack_pair4(od, v_key_mask, v_byte_mask);
    let wwb = _mm256_mul_epu32(wc, wd);
    let sb = [_mm256_add_epi64(xc, xd), _mm256_add_epi64(wc, wd)];
    let pb = [
        _mm256_add_epi64(_mm256_mul_epu32(xc, xd), three_v(wwb)),
        _mm256_add_epi64(_mm256_mul_epu32(xc, wd), _mm256_mul_epu32(xd, wc)),
    ];

    let c2_0 = _mm256_add_epi64(
        _mm256_add_epi64(
            _mm256_mul_epu32(sa[0], sb[0]),
            three_v(_mm256_mul_epu32(sa[1], sb[1])),
        ),
        _mm256_add_epi64(pa[0], pb[0]),
    );
    let c2_1 = _mm256_add_epi64(
        _mm256_add_epi64(_mm256_mul_epu32(sa[0], sb[1]), _mm256_mul_epu32(sa[1], sb[0])),
        _mm256_add_epi64(pa[1], pb[1]),
    );
    let c3_0 = _mm256_add_epi64(sa[0], sb[0]);
    let c3_1 = _mm256_add_epi64(sa[1], sb[1]);

    let m = c.mask32;
    if is_small_x {
        // For x < 2^14, w < 2^8: pa0,pb0 < 2^29, pa1,pb1 < 2^23, so c0 < 2^57 < P and
        // c1_pos < 2^45 < P compute directly in single u32x32->64 products with zero reductions,
        // and c2_0 + c2_1 + c3_0 + c3_1 < 1.7e9 < 2^31 fits in unsplit 2-limb 64-bit accumulators.
        let c0 = [
            _mm256_add_epi64(
                _mm256_mul_epu32(pa[0], pb[0]),
                three_v(_mm256_mul_epu32(pa[1], pb[1])),
            ),
            _mm256_add_epi64(_mm256_mul_epu32(pa[0], pb[1]), _mm256_mul_epu32(pa[1], pb[0])),
        ];
        let c1_pos = [
            _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(sa[0], pb[0]), _mm256_mul_epu32(sb[0], pa[0])),
                three_v(_mm256_add_epi64(
                    _mm256_mul_epu32(sa[1], pb[1]),
                    _mm256_mul_epu32(sb[1], pa[1]),
                )),
            ),
            _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(sa[0], pb[1]), _mm256_mul_epu32(sb[0], pa[1])),
                _mm256_add_epi64(_mm256_mul_epu32(sa[1], pb[0]), _mm256_mul_epu32(sb[1], pa[0])),
            ),
        ];
        let c1_0h = _mm256_srli_epi64::<32>(c1_pos[0]);
        let c1_1h = _mm256_srli_epi64::<32>(c1_pos[1]);

        let mut vq = [z; 4];
        let mut vp = [z; 4];
        for k in 0..4 {
            let (mut q0, mut q1, mut q2, mut q3) = (z, z, z, z);
            avx2_mac_4limb(&mut q0, &mut q1, &mut q2, &mut q3, c1_pos[0], c1_0h, g.neg_pw1[k].0, g.neg_pw1[k].1, m);
            avx2_mac_4limb(&mut q0, &mut q1, &mut q2, &mut q3, c1_pos[1], c1_1h, g.neg_upw1[k].0, g.neg_upw1[k].1, m);
            let ul0 = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(c2_0, g.pw2[k].0), _mm256_mul_epu32(c2_1, g.upw2[k].0)),
                _mm256_add_epi64(_mm256_mul_epu32(c3_0, g.neg_pw3[k].0), _mm256_mul_epu32(c3_1, g.neg_upw3[k].0)),
            );
            let ul1 = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(c2_0, g.pw2[k].1), _mm256_mul_epu32(c2_1, g.upw2[k].1)),
                _mm256_add_epi64(_mm256_mul_epu32(c3_0, g.neg_pw3[k].1), _mm256_mul_epu32(c3_1, g.neg_upw3[k].1)),
            );
            q0 = _mm256_add_epi64(q0, _mm256_and_si256(ul0, m));
            q1 = _mm256_add_epi64(q1, _mm256_add_epi64(_mm256_srli_epi64::<32>(ul0), _mm256_and_si256(ul1, m)));
            q2 = _mm256_add_epi64(q2, _mm256_srli_epi64::<32>(ul1));
            vq[k] = add_f4(reduce4_f4(q0, q1, q2, q3, c), g.pw4[k], c);

            let p0 = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(c2_0, g.dpw2[k].0), _mm256_mul_epu32(c2_1, g.udpw2[k].0)),
                _mm256_add_epi64(_mm256_mul_epu32(c3_0, g.neg_dpw3[k].0), _mm256_mul_epu32(c3_1, g.neg_udpw3[k].0)),
            );
            let p1 = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(c2_0, g.dpw2[k].1), _mm256_mul_epu32(c2_1, g.udpw2[k].1)),
                _mm256_add_epi64(_mm256_mul_epu32(c3_0, g.neg_dpw3[k].1), _mm256_mul_epu32(c3_1, g.neg_udpw3[k].1)),
            );
            vp[k] = add_f4(reduce_unsplit2_f4(p0, p1, c), g.dpw4[k], c);
        }
        vq[0] = add_f4(vq[0], c0[0], c);
        vq[2] = add_f4(vq[2], c0[1], c);
        vp[0] = sub_f4(vp[0], c1_pos[0], c);
        vp[2] = sub_f4(vp[2], c1_pos[1], c);
        return (vp, vq);
    }

    let mut c0_acc = [[z; 4]; 2];
    mul2_small_u_acc(&mut c0_acc, pa, pb, m);
    let c0 = [
        reduce4_f4(c0_acc[0][0], c0_acc[0][1], c0_acc[0][2], c0_acc[0][3], c),
        reduce4_f4(c0_acc[1][0], c0_acc[1][1], c0_acc[1][2], c0_acc[1][3], c),
    ];

    let mut c1_acc = [[z; 4]; 2];
    mul2_small_u_acc(&mut c1_acc, sa, pb, m);
    mul2_small_u_acc(&mut c1_acc, sb, pa, m);
    let c1_pos = [
        reduce4_f4(c1_acc[0][0], c1_acc[0][1], c1_acc[0][2], c1_acc[0][3], c),
        reduce4_f4(c1_acc[1][0], c1_acc[1][1], c1_acc[1][2], c1_acc[1][3], c),
    ];

    let c1_0h = _mm256_srli_epi64::<32>(c1_pos[0]);
    let c1_1h = _mm256_srli_epi64::<32>(c1_pos[1]);
    let c2_0h = _mm256_srli_epi64::<32>(c2_0);
    let c2_1h = _mm256_srli_epi64::<32>(c2_1);

    let mut vq = [z; 4];
    let mut vp = [z; 4];
    for k in 0..4 {
        let (mut q0, mut q1, mut q2, mut q3) = (z, z, z, z);
        avx2_mac_4limb(&mut q0, &mut q1, &mut q2, &mut q3, c1_pos[0], c1_0h, g.neg_pw1[k].0, g.neg_pw1[k].1, m);
        avx2_mac_4limb(&mut q0, &mut q1, &mut q2, &mut q3, c1_pos[1], c1_1h, g.neg_upw1[k].0, g.neg_upw1[k].1, m);
        avx2_mac_4limb(&mut q0, &mut q1, &mut q2, &mut q3, c2_0, c2_0h, g.pw2[k].0, g.pw2[k].1, m);
        avx2_mac_4limb(&mut q0, &mut q1, &mut q2, &mut q3, c2_1, c2_1h, g.upw2[k].0, g.upw2[k].1, m);
        mac_u32_3limb(&mut q0, &mut q1, &mut q2, c3_0, g.neg_pw3[k].0, g.neg_pw3[k].1, m);
        mac_u32_3limb(&mut q0, &mut q1, &mut q2, c3_1, g.neg_upw3[k].0, g.neg_upw3[k].1, m);
        vq[k] = add_f4(reduce4_f4(q0, q1, q2, q3, c), g.pw4[k], c);

        let (mut p0, mut p1, mut p2, mut p3) = (z, z, z, z);
        avx2_mac_4limb(&mut p0, &mut p1, &mut p2, &mut p3, c2_0, c2_0h, g.dpw2[k].0, g.dpw2[k].1, m);
        avx2_mac_4limb(&mut p0, &mut p1, &mut p2, &mut p3, c2_1, c2_1h, g.udpw2[k].0, g.udpw2[k].1, m);
        mac_u32_3limb(&mut p0, &mut p1, &mut p2, c3_0, g.neg_dpw3[k].0, g.neg_dpw3[k].1, m);
        mac_u32_3limb(&mut p0, &mut p1, &mut p2, c3_1, g.neg_udpw3[k].0, g.neg_udpw3[k].1, m);
        vp[k] = add_f4(reduce4_f4(p0, p1, p2, p3, c), g.dpw4[k], c);
    }
    vq[0] = add_f4(vq[0], c0[0], c);
    vq[2] = add_f4(vq[2], c0[1], c);
    vp[0] = sub_f4(vp[0], c1_pos[0], c);
    vp[2] = sub_f4(vp[2], c1_pos[1], c);
    (vp, vq)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn combine4_avx2(
    pl: Fq4x4,
    ql: Fq4x4,
    pr: Fq4x4,
    qr: Fq4x4,
    c: &Fq4x4Consts,
) -> (Fq4x4, Fq4x4) {
    let ql_k = Kara9Vec::new(ql, c);
    let qr_k = Kara9Vec::new(qr, c);
    let den = fq4x4_mul_kara(&ql_k, &qr_k, c);
    let pl_k = Kara9Vec::new(pl, c);
    let pr_k = Kara9Vec::new(pr, c);
    let num = fq4x4_mul2_sum_kara(&pl_k, &qr_k, &pr_k, &ql_k, c);
    (num, den)
}

#[target_feature(enable = "avx2")]
unsafe fn eval_subtree4_avx2(
    keys: *const u32,
    level: usize,
    g: &GkrGammaLimbsAvx2,
    c: &Fq4x4Consts,
) -> (Fq4x4, Fq4x4) {
    if level == 2 {
        return eval_quartic4(keys, g, c);
    }
    let half_keys = 2usize << level;
    let (p0, q0) = eval_subtree4_avx2(keys, level - 1, g, c);
    let (p1, q1) = eval_subtree4_avx2(keys.add(half_keys), level - 1, g, c);
    let (pl, pr) = deinterleave_fq4x4(p0, p1);
    let (ql, qr) = deinterleave_fq4x4(q0, q1);
    combine4_avx2(pl, ql, pr, qr, c)
}

/// Write `keys.len() >> level` node fractions at `level >= 2` directly into `out`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn node_values_avx2_into(
    keys: &[u32],
    level: usize,
    g: &GkrGammaLimbsAvx2,
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let out_cnt = keys.len() >> level;
    debug_assert!(level >= 2 && out.len() >= out_cnt);
    let c = Fq4x4Consts::new();
    let span = 1usize << level;
    let dst_ptr = out.as_mut_ptr() as *mut Fraction;
    let mut m = 0usize;
    while m + 4 <= out_cnt {
        let (p, q) = eval_subtree4_avx2(keys.as_ptr().add(m * span), level, g, &c);
        store_frac4(dst_ptr.add(m), p, q);
        m += 4;
    }
    let rem = out_cnt - m;
    if rem > 0 {
        let mut tmp = [Fraction::ZERO; 4];
        if level <= 5 {
            let mut tail = [0u32; 128];
            let n_keys = rem * span;
            tail[..n_keys].copy_from_slice(&keys[m * span..m * span + n_keys]);
            let (p, q) = eval_subtree4_avx2(tail.as_ptr(), level, g, &c);
            store_frac4(tmp.as_mut_ptr(), p, q);
            for (i, f) in tmp[..rem].iter().enumerate() {
                dst_ptr.add(m + i).write(*f);
            }
        } else {
            let sub_cnt = rem << (level - 5);
            let mut sub = vec![Fraction::ZERO; sub_cnt];
            let sub_uninit = core::slice::from_raw_parts_mut(
                sub.as_mut_ptr() as *mut core::mem::MaybeUninit<Fraction>,
                sub_cnt,
            );
            node_values_avx2_into(&keys[m * span..out_cnt * span], 5, g, sub_uninit);
            super::ilp::reduce_in_place_ilp4(&mut sub, level - 5);
            for (i, f) in sub[..rem].iter().enumerate() {
                dst_ptr.add(m + i).write(*f);
            }
        }
    }
}

/// Write `out_cnt = keys.len() >> level` parent fractions at `level >= 3` into `out` AND the
/// corresponding `2 * out_cnt` child fractions at `level - 1` into `sub_out` in one pass.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn node_values_avx2_with_sub_into(
    keys: &[u32],
    level: usize,
    g: &GkrGammaLimbsAvx2,
    sub_out: &mut [core::mem::MaybeUninit<Fraction>],
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let out_cnt = keys.len() >> level;
    debug_assert!(level >= 3 && out.len() >= out_cnt && sub_out.len() >= 2 * out_cnt);
    let c = Fq4x4Consts::new();
    let span = 1usize << level;
    let half_keys = 2usize << level;
    let sub_ptr = sub_out.as_mut_ptr() as *mut Fraction;
    let dst_ptr = out.as_mut_ptr() as *mut Fraction;
    let mut m = 0usize;
    while m + 4 <= out_cnt {
        let base_keys = keys.as_ptr().add(m * span);
        let (p0, q0) = eval_subtree4_avx2(base_keys, level - 1, g, &c);
        store_frac4(sub_ptr.add(2 * m), p0, q0);
        let (p1, q1) = eval_subtree4_avx2(base_keys.add(half_keys), level - 1, g, &c);
        store_frac4(sub_ptr.add(2 * m + 4), p1, q1);
        let (pl, pr) = deinterleave_fq4x4(p0, p1);
        let (ql, qr) = deinterleave_fq4x4(q0, q1);
        let (p, q) = combine4_avx2(pl, ql, pr, qr, &c);
        store_frac4(dst_ptr.add(m), p, q);
        m += 4;
    }
    if m < out_cnt {
        node_values_avx2_into(
            &keys[m * span..out_cnt * span],
            level - 1,
            g,
            &mut sub_out[2 * m..2 * out_cnt],
        );
        for k in m..out_cnt {
            let l = *sub_ptr.add(2 * k);
            let r = *sub_ptr.add(2 * k + 1);
            dst_ptr.add(k).write(combine(l, r));
        }
    }
}

// ============================================================================
// Leaf & Level-1 Half-Block Sums (4-lane AVX2, unsplit 64-bit fast path)
// ============================================================================

/// GKR leaf sums of 4 half-blocks (`nb = lw.el.len() <= 32`) using hoisted [`LeafWeightsAvx2`].
/// Processes coordinates in 2-coord passes (`k_base = 0, 2`) to keep peak register pressure `<= 16` YMMs.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gkr_leaf_sums4_avx2_with_weights(
    keys: &[u32],
    lw: &LeafWeightsAvx2,
    a: &mut [[Fq4; 4]; 2],
) {
    let nb = lw.el.len();
    debug_assert!(nb <= 32 && keys.len() >= 8 * nb);
    let c = Fq4x4Consts::new();
    let v_key_mask = _mm256_set1_epi64x(KEY_MASK as i64);
    let v_byte_mask = _mm256_set1_epi64x(0xFF);
    let z = _mm256_setzero_si256();
    let mut v_out = [[z; 4]; 2];
    for k_base in [0usize, 2usize] {
        let (mut l0_0, mut l1_0, mut l0_1, mut l1_1) = (z, z, z, z);
        let (mut r0_0, mut r1_0, mut r0_1, mut r1_1) = (z, z, z, z);
        for (b, el) in lw.el.iter().enumerate() {
            let (xl, wl, xr, wr) =
                load_key_pairs4(keys, |l| l * 2 * nb + 2 * b, v_key_mask, v_byte_mask);
            let ((lo0, hi0), (ulo0, uhi0)) = (el[0][k_base], el[1][k_base]);
            l0_0 = _mm256_add_epi64(l0_0, _mm256_add_epi64(_mm256_mul_epu32(xl, lo0), _mm256_mul_epu32(wl, ulo0)));
            l1_0 = _mm256_add_epi64(l1_0, _mm256_add_epi64(_mm256_mul_epu32(xl, hi0), _mm256_mul_epu32(wl, uhi0)));
            r0_0 = _mm256_add_epi64(r0_0, _mm256_add_epi64(_mm256_mul_epu32(xr, lo0), _mm256_mul_epu32(wr, ulo0)));
            r1_0 = _mm256_add_epi64(r1_0, _mm256_add_epi64(_mm256_mul_epu32(xr, hi0), _mm256_mul_epu32(wr, uhi0)));

            let ((lo1, hi1), (ulo1, uhi1)) = (el[0][k_base + 1], el[1][k_base + 1]);
            l0_1 = _mm256_add_epi64(l0_1, _mm256_add_epi64(_mm256_mul_epu32(xl, lo1), _mm256_mul_epu32(wl, ulo1)));
            l1_1 = _mm256_add_epi64(l1_1, _mm256_add_epi64(_mm256_mul_epu32(xl, hi1), _mm256_mul_epu32(wl, uhi1)));
            r0_1 = _mm256_add_epi64(r0_1, _mm256_add_epi64(_mm256_mul_epu32(xr, lo1), _mm256_mul_epu32(wr, ulo1)));
            r1_1 = _mm256_add_epi64(r1_1, _mm256_add_epi64(_mm256_mul_epu32(xr, hi1), _mm256_mul_epu32(wr, uhi1)));
        }
        v_out[0][k_base] = reduce_unsplit2_f4(l0_0, l1_0, &c);
        v_out[0][k_base + 1] = reduce_unsplit2_f4(l0_1, l1_1, &c);
        v_out[1][k_base] = reduce_unsplit2_f4(r0_0, r1_0, &c);
        v_out[1][k_base + 1] = reduce_unsplit2_f4(r0_1, r1_1, &c);
    }
    store_fq4x4(a[0].as_mut_ptr(), v_out[0]);
    store_fq4x4(a[1].as_mut_ptr(), v_out[1]);
}

/// GKR level-1 sums of 4 half-blocks (`nb = lw.el.len() <= 32`) using hoisted [`LeafWeightsAvx2`].
/// When `small_x` (`x < 2^14`) and `nb <= 8`, `px < 2^29` and `pw < 2^23` accumulate directly in
/// unsplit 2-limb 64-bit registers (`< 9.6e18 < 2^64`) with half the multiplies and zero spills.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gkr_level1_sums4_avx2_with_weights(
    keys: &[u32],
    lw: &LeafWeightsAvx2,
    small_x: bool,
    out: &mut [[Fq4; 4]; 4],
) {
    let nb = lw.el.len();
    debug_assert!(nb <= 32 && keys.len() >= 16 * nb);
    let c = Fq4x4Consts::new();
    let m = c.mask32;
    let v_key_mask = _mm256_set1_epi64x(KEY_MASK as i64);
    let v_byte_mask = _mm256_set1_epi64x(0xFF);
    let z = _mm256_setzero_si256();

    if small_x && nb <= 8 {
        for side in 0..2 {
            let mut a1_v = [z; 4];
            let mut p_v = [z; 4];
            if nb <= 2 {
                // Fold `(-gamma * e_b) * s_b + e_b * p_b` directly in unsplit 2-limb accumulators.
                let (mut s0, mut s1) = ([z; 4], [z; 4]);
                let (mut p0, mut p1) = ([z; 4], [z; 4]);
                for b in 0..nb {
                    let el = &lw.el[b];
                    let ngel = &lw.ngel[b];
                    let (xa, wa, xb, wb) = load_key_pairs4(
                        keys,
                        |l| l * 4 * nb + 4 * b + 2 * side,
                        v_key_mask,
                        v_byte_mask,
                    );
                    let sx = _mm256_add_epi64(xa, xb);
                    let sw = _mm256_add_epi64(wa, wb);
                    let ww = _mm256_mul_epu32(wa, wb);
                    let px = _mm256_add_epi64(_mm256_mul_epu32(xa, xb), three_v(ww));
                    let pw = _mm256_add_epi64(_mm256_mul_epu32(xa, wb), _mm256_mul_epu32(xb, wa));
                    for k in 0..4 {
                        let ((lo, hi), (ulo, uhi)) = (el[0][k], el[1][k]);
                        let ((glo, ghi), (gulo, guhi)) = (ngel[0][k], ngel[1][k]);
                        s0[k] = _mm256_add_epi64(s0[k], _mm256_add_epi64(_mm256_mul_epu32(sx, lo), _mm256_mul_epu32(sw, ulo)));
                        s1[k] = _mm256_add_epi64(s1[k], _mm256_add_epi64(_mm256_mul_epu32(sx, hi), _mm256_mul_epu32(sw, uhi)));
                        p0[k] = _mm256_add_epi64(
                            p0[k],
                            _mm256_add_epi64(
                                _mm256_add_epi64(_mm256_mul_epu32(sx, glo), _mm256_mul_epu32(sw, gulo)),
                                _mm256_add_epi64(_mm256_mul_epu32(px, lo), _mm256_mul_epu32(pw, ulo)),
                            ),
                        );
                        p1[k] = _mm256_add_epi64(
                            p1[k],
                            _mm256_add_epi64(
                                _mm256_add_epi64(_mm256_mul_epu32(sx, ghi), _mm256_mul_epu32(sw, guhi)),
                                _mm256_add_epi64(_mm256_mul_epu32(px, hi), _mm256_mul_epu32(pw, uhi)),
                            ),
                        );
                    }
                }
                for k in 0..4 {
                    a1_v[k] = reduce_unsplit2_f4(s0[k], s1[k], &c);
                    p_v[k] = reduce_unsplit2_f4(p0[k], p1[k], &c);
                }
                let pv = fq4x4_sub(lw.two_gs, a1_v, &c);
                let qv = fq4x4_add(lw.g2s, p_v, &c);
                store_fq4x4(out[side].as_mut_ptr(), pv);
                store_fq4x4(out[2 + side].as_mut_ptr(), qv);
            } else {
                // `nb in 3..=8`: process 2 coords per pass so 8 accumulators + keys fit in 16 YMMs.
                for k_base in [0usize, 2usize] {
                    let (mut s0_0, mut s1_0, mut s0_1, mut s1_1) = (z, z, z, z);
                    let (mut p0_0, mut p1_0, mut p0_1, mut p1_1) = (z, z, z, z);
                    for (b, el) in lw.el.iter().enumerate() {
                        let (xa, wa, xb, wb) = load_key_pairs4(
                            keys,
                            |l| l * 4 * nb + 4 * b + 2 * side,
                            v_key_mask,
                            v_byte_mask,
                        );
                        let sx = _mm256_add_epi64(xa, xb);
                        let sw = _mm256_add_epi64(wa, wb);
                        let ww = _mm256_mul_epu32(wa, wb);
                        let px = _mm256_add_epi64(_mm256_mul_epu32(xa, xb), three_v(ww));
                        let pw = _mm256_add_epi64(_mm256_mul_epu32(xa, wb), _mm256_mul_epu32(xb, wa));

                        let ((lo0, hi0), (ulo0, uhi0)) = (el[0][k_base], el[1][k_base]);
                        s0_0 = _mm256_add_epi64(s0_0, _mm256_add_epi64(_mm256_mul_epu32(sx, lo0), _mm256_mul_epu32(sw, ulo0)));
                        s1_0 = _mm256_add_epi64(s1_0, _mm256_add_epi64(_mm256_mul_epu32(sx, hi0), _mm256_mul_epu32(sw, uhi0)));
                        p0_0 = _mm256_add_epi64(p0_0, _mm256_add_epi64(_mm256_mul_epu32(px, lo0), _mm256_mul_epu32(pw, ulo0)));
                        p1_0 = _mm256_add_epi64(p1_0, _mm256_add_epi64(_mm256_mul_epu32(px, hi0), _mm256_mul_epu32(pw, uhi0)));

                        let ((lo1, hi1), (ulo1, uhi1)) = (el[0][k_base + 1], el[1][k_base + 1]);
                        s0_1 = _mm256_add_epi64(s0_1, _mm256_add_epi64(_mm256_mul_epu32(sx, lo1), _mm256_mul_epu32(sw, ulo1)));
                        s1_1 = _mm256_add_epi64(s1_1, _mm256_add_epi64(_mm256_mul_epu32(sx, hi1), _mm256_mul_epu32(sw, uhi1)));
                        p0_1 = _mm256_add_epi64(p0_1, _mm256_add_epi64(_mm256_mul_epu32(px, lo1), _mm256_mul_epu32(pw, ulo1)));
                        p1_1 = _mm256_add_epi64(p1_1, _mm256_add_epi64(_mm256_mul_epu32(px, hi1), _mm256_mul_epu32(pw, uhi1)));
                    }
                    a1_v[k_base] = reduce_unsplit2_f4(s0_0, s1_0, &c);
                    a1_v[k_base + 1] = reduce_unsplit2_f4(s0_1, s1_1, &c);
                    p_v[k_base] = reduce_unsplit2_f4(p0_0, p1_0, &c);
                    p_v[k_base + 1] = reduce_unsplit2_f4(p0_1, p1_1, &c);
                }
                let ga1 = fq4x4_mul_const(a1_v, &lw.gc, &c);
                let pv = fq4x4_sub(lw.two_gs, a1_v, &c);
                let qv = fq4x4_add(fq4x4_sub(lw.g2s, ga1, &c), p_v, &c);
                store_fq4x4(out[side].as_mut_ptr(), pv);
                store_fq4x4(out[2 + side].as_mut_ptr(), qv);
            }
        }
        return;
    }

    let mut s0 = [[z; 4]; 2];
    let mut s1 = [[z; 4]; 2];
    let mut p0 = [[z; 4]; 2];
    let mut p1 = [[z; 4]; 2];
    let mut p2 = [[z; 4]; 2];
    let mut p3 = [[z; 4]; 2];

    if nb <= 2 {
        for b in 0..nb {
            let el = &lw.el[b];
            let ngel = &lw.ngel[b];
            for side in 0..2 {
                let (xa, wa, xb, wb) = load_key_pairs4(
                    keys,
                    |l| l * 4 * nb + 4 * b + 2 * side,
                    v_key_mask,
                    v_byte_mask,
                );
                let sx = _mm256_add_epi64(xa, xb);
                let sw = _mm256_add_epi64(wa, wb);
                let ww = _mm256_mul_epu32(wa, wb);
                let px = _mm256_add_epi64(_mm256_mul_epu32(xa, xb), three_v(ww));
                let pxh = _mm256_srli_epi64::<32>(px);
                let pw = _mm256_add_epi64(_mm256_mul_epu32(xa, wb), _mm256_mul_epu32(xb, wa));
                let pwh = _mm256_srli_epi64::<32>(pw);
                for k in 0..4 {
                    let ((lo, hi), (ulo, uhi)) = (el[0][k], el[1][k]);
                    let ((glo, ghi), (gulo, guhi)) = (ngel[0][k], ngel[1][k]);
                    s0[side][k] = _mm256_add_epi64(
                        s0[side][k],
                        _mm256_add_epi64(_mm256_mul_epu32(sx, lo), _mm256_mul_epu32(sw, ulo)),
                    );
                    s1[side][k] = _mm256_add_epi64(
                        s1[side][k],
                        _mm256_add_epi64(_mm256_mul_epu32(sx, hi), _mm256_mul_epu32(sw, uhi)),
                    );
                    mac_u32_3limb(&mut p0[side][k], &mut p1[side][k], &mut p2[side][k], sx, glo, ghi, m);
                    mac_u32_3limb(&mut p0[side][k], &mut p1[side][k], &mut p2[side][k], sw, gulo, guhi, m);
                    avx2_mac_4limb(
                        &mut p0[side][k],
                        &mut p1[side][k],
                        &mut p2[side][k],
                        &mut p3[side][k],
                        px,
                        pxh,
                        lo,
                        hi,
                        m,
                    );
                    avx2_mac_4limb(
                        &mut p0[side][k],
                        &mut p1[side][k],
                        &mut p2[side][k],
                        &mut p3[side][k],
                        pw,
                        pwh,
                        ulo,
                        uhi,
                        m,
                    );
                }
            }
        }
        for side in 0..2 {
            let a1 = [
                reduce_unsplit2_f4(s0[side][0], s1[side][0], &c),
                reduce_unsplit2_f4(s0[side][1], s1[side][1], &c),
                reduce_unsplit2_f4(s0[side][2], s1[side][2], &c),
                reduce_unsplit2_f4(s0[side][3], s1[side][3], &c),
            ];
            let q_off = [
                reduce4_f4(p0[side][0], p1[side][0], p2[side][0], p3[side][0], &c),
                reduce4_f4(p0[side][1], p1[side][1], p2[side][1], p3[side][1], &c),
                reduce4_f4(p0[side][2], p1[side][2], p2[side][2], p3[side][2], &c),
                reduce4_f4(p0[side][3], p1[side][3], p2[side][3], p3[side][3], &c),
            ];
            let pv = fq4x4_sub(lw.two_gs, a1, &c);
            let qv = fq4x4_add(lw.g2s, q_off, &c);
            store_fq4x4(out[side].as_mut_ptr(), pv);
            store_fq4x4(out[2 + side].as_mut_ptr(), qv);
        }
        return;
    }

    for (b, el) in lw.el.iter().enumerate() {
        for side in 0..2 {
            let (xa, wa, xb, wb) = load_key_pairs4(
                keys,
                |l| l * 4 * nb + 4 * b + 2 * side,
                v_key_mask,
                v_byte_mask,
            );
            let sx = _mm256_add_epi64(xa, xb);
            let sw = _mm256_add_epi64(wa, wb);
            let ww = _mm256_mul_epu32(wa, wb);
            let px = _mm256_add_epi64(_mm256_mul_epu32(xa, xb), three_v(ww));
            let pxh = _mm256_srli_epi64::<32>(px);
            let pw = _mm256_add_epi64(_mm256_mul_epu32(xa, wb), _mm256_mul_epu32(xb, wa));
            let pwh = _mm256_srli_epi64::<32>(pw);
            for k in 0..4 {
                let ((lo, hi), (ulo, uhi)) = (el[0][k], el[1][k]);
                s0[side][k] = _mm256_add_epi64(
                    s0[side][k],
                    _mm256_add_epi64(_mm256_mul_epu32(sx, lo), _mm256_mul_epu32(sw, ulo)),
                );
                s1[side][k] = _mm256_add_epi64(
                    s1[side][k],
                    _mm256_add_epi64(_mm256_mul_epu32(sx, hi), _mm256_mul_epu32(sw, uhi)),
                );
                avx2_mac_4limb(
                    &mut p0[side][k],
                    &mut p1[side][k],
                    &mut p2[side][k],
                    &mut p3[side][k],
                    px,
                    pxh,
                    lo,
                    hi,
                    m,
                );
                avx2_mac_4limb(
                    &mut p0[side][k],
                    &mut p1[side][k],
                    &mut p2[side][k],
                    &mut p3[side][k],
                    pw,
                    pwh,
                    ulo,
                    uhi,
                    m,
                );
            }
        }
    }
    for side in 0..2 {
        let a1 = [
            reduce_unsplit2_f4(s0[side][0], s1[side][0], &c),
            reduce_unsplit2_f4(s0[side][1], s1[side][1], &c),
            reduce_unsplit2_f4(s0[side][2], s1[side][2], &c),
            reduce_unsplit2_f4(s0[side][3], s1[side][3], &c),
        ];
        let a2 = [
            reduce4_f4(p0[side][0], p1[side][0], p2[side][0], p3[side][0], &c),
            reduce4_f4(p0[side][1], p1[side][1], p2[side][1], p3[side][1], &c),
            reduce4_f4(p0[side][2], p1[side][2], p2[side][2], p3[side][2], &c),
            reduce4_f4(p0[side][3], p1[side][3], p2[side][3], p3[side][3], &c),
        ];
        let ga1 = fq4x4_mul_const(a1, &lw.gc, &c);
        let pv = fq4x4_sub(lw.two_gs, a1, &c);
        let qv = fq4x4_add(fq4x4_sub(lw.g2s, ga1, &c), a2, &c);
        store_fq4x4(out[side].as_mut_ptr(), pv);
        store_fq4x4(out[2 + side].as_mut_ptr(), qv);
    }
}

// ============================================================================
// Round-0 and Round-1 Level-0 Small-Integer Accumulators (4-lane AVX2)
// ============================================================================

/// Calls between folds: 2048 calls keep `a0 <= 256,000 * 2^32 < 2^50 << 2^54`, exact in `reduce4_f4`.
const ROUND0_AVX2_FOLD: usize = 2048;

/// Round-0 polynomial accumulator for implicit layers at `level` 0 or 1, 4 `u` per call.
pub(crate) struct GkrRound0SumsAvx2 {
    n: usize,
    small_x: bool,
    has1: bool,
    acc: [[[[__m256i; 4]; 4]; 8]; 3],
    sum: [[[__m256i; 4]; 8]; 3],
    e_sum: Fq4x4,
    pending: usize,
}

impl GkrRound0SumsAvx2 {
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn new_with_small(level: usize, small_x: bool) -> Self {
        debug_assert!(level <= 1);
        let z = _mm256_setzero_si256();
        Self {
            n: 1 << level,
            small_x,
            has1: false,
            acc: [[[[z; 4]; 4]; 8]; 3],
            sum: [[[z; 4]; 8]; 3],
            e_sum: [z; 4],
            pending: 0,
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac_slot_u32(
        &mut self,
        t: usize,
        slot: usize,
        val: __m256i,
        el: &Fq4Limbs32,
        mask32: __m256i,
    ) {
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2) = (a[0], a[1], a[2]);
            mac_u32_3limb(&mut r0, &mut r1, &mut r2, val, lo, hi, mask32);
            a[0] = r0;
            a[1] = r1;
            a[2] = r2;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac_slot_full(
        &mut self,
        t: usize,
        slot: usize,
        val: __m256i,
        el: &Fq4Limbs32,
        mask32: __m256i,
    ) {
        let vh = _mm256_srli_epi64::<32>(val);
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2, mut r3) = (a[0], a[1], a[2], a[3]);
            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, val, vh, lo, hi, mask32);
            *a = [r0, r1, r2, r3];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add4(&mut self, keys: &[u32], e: &[Fq4], with1: bool) {
        let n = self.n;
        debug_assert!(keys.len() >= 16 * n && e.len() >= 4);
        let c = Fq4x4Consts::new();
        let m = c.mask32;
        let z = _mm256_setzero_si256();
        let v_key_mask = _mm256_set1_epi64x(KEY_MASK as i64);
        let v_byte_mask = _mm256_set1_epi64x(0xFF);

        if with1 {
            self.has1 = true;
        }
        let ev = load_fq4x4(e.as_ptr());
        self.e_sum = fq4x4_add(self.e_sum, ev, &c);
        let el: Fq4Limbs32 = [
            (ev[0], _mm256_srli_epi64::<32>(ev[0])),
            (ev[1], _mm256_srli_epi64::<32>(ev[1])),
            (ev[2], _mm256_srli_epi64::<32>(ev[2])),
            (ev[3], _mm256_srli_epi64::<32>(ev[3])),
        ];

        if n == 1 {
            let y0 = _mm256_loadu_si256(keys.as_ptr() as *const __m256i);
            let y1 = _mm256_loadu_si256(keys.as_ptr().add(8) as *const __m256i);
            let t0 = _mm256_permute4x64_epi64::<0xD8>(y0);
            let t1 = _mm256_permute4x64_epi64::<0xD8>(y1);
            let (x0, w0, x1, w1) = unpack_pair4(
                _mm256_permute2x128_si256::<0x20>(t0, t1),
                v_key_mask,
                v_byte_mask,
            );
            let (x2, w2, x3, w3) = unpack_pair4(
                _mm256_permute2x128_si256::<0x31>(t0, t1),
                v_key_mask,
                v_byte_mask,
            );

            let p0_re = _mm256_add_epi64(_mm256_mul_epu32(x0, x1), three_v(_mm256_mul_epu32(w0, w1)));
            let p0_im = _mm256_add_epi64(_mm256_mul_epu32(x0, w1), _mm256_mul_epu32(x1, w0));
            let s0_re = _mm256_add_epi64(x0, x1);
            let s0_im = _mm256_add_epi64(w0, w1);
            if self.small_x {
                self.mac_slot_u32(0, 0, p0_re, &el, m);
                self.mac_slot_u32(0, 1, p0_im, &el, m);
            } else {
                self.mac_slot_full(0, 0, p0_re, &el, m);
                self.mac_slot_full(0, 1, p0_im, &el, m);
            }
            self.mac_slot_u32(0, 2, s0_re, &el, m);
            self.mac_slot_u32(0, 3, s0_im, &el, m);

            let s1_re = _mm256_add_epi64(x2, x3);
            let s1_im = _mm256_add_epi64(w2, w3);
            if with1 {
                let p1_re =
                    _mm256_add_epi64(_mm256_mul_epu32(x2, x3), three_v(_mm256_mul_epu32(w2, w3)));
                let p1_im = _mm256_add_epi64(_mm256_mul_epu32(x2, w3), _mm256_mul_epu32(x3, w2));
                if self.small_x {
                    self.mac_slot_u32(1, 0, p1_re, &el, m);
                    self.mac_slot_u32(1, 1, p1_im, &el, m);
                } else {
                    self.mac_slot_full(1, 0, p1_re, &el, m);
                    self.mac_slot_full(1, 1, p1_im, &el, m);
                }
                self.mac_slot_u32(1, 2, s1_re, &el, m);
                self.mac_slot_u32(1, 3, s1_im, &el, m);
            }

            let xa = _mm256_sub_epi64(_mm256_add_epi64(x2, x2), x0);
            let xb = _mm256_sub_epi64(_mm256_add_epi64(x3, x3), x1);
            let wa = _mm256_sub_epi64(_mm256_add_epi64(w2, w2), w0);
            let wb = _mm256_sub_epi64(_mm256_add_epi64(w3, w3), w1);
            let (b_re, b_im) = if self.small_x { (1i64 << 30, 1i64 << 26) } else { (1i64 << 50, 1i64 << 35) };
            let p2_re = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(xa, xb), three_v(_mm256_mul_epi32(wa, wb))),
                _mm256_set1_epi64x(b_re),
            );
            let p2_im = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(xa, wb), _mm256_mul_epi32(xb, wa)),
                _mm256_set1_epi64x(b_im),
            );
            let s2_re = _mm256_add_epi64(
                _mm256_sub_epi64(_mm256_add_epi64(s1_re, s1_re), s0_re),
                _mm256_set1_epi64x(1i64 << 25),
            );
            let s2_im = _mm256_add_epi64(
                _mm256_sub_epi64(_mm256_add_epi64(s1_im, s1_im), s0_im),
                _mm256_set1_epi64x(1i64 << 9),
            );
            if self.small_x {
                self.mac_slot_u32(2, 0, p2_re, &el, m);
                self.mac_slot_u32(2, 1, p2_im, &el, m);
            } else {
                self.mac_slot_full(2, 0, p2_re, &el, m);
                self.mac_slot_full(2, 1, p2_im, &el, m);
            }
            self.mac_slot_u32(2, 2, s2_re, &el, m);
            self.mac_slot_u32(2, 3, s2_im, &el, m);
        } else {
            // Level 1: 32 keys = 4 nodes of 4 child quadratics.
            let pks = transpose_4x4_u64(
                _mm256_loadu_si256(keys.as_ptr() as *const __m256i),
                _mm256_loadu_si256(keys.as_ptr().add(8) as *const __m256i),
                _mm256_loadu_si256(keys.as_ptr().add(16) as *const __m256i),
                _mm256_loadu_si256(keys.as_ptr().add(24) as *const __m256i),
            );
            let mut cs = [[z; 2]; 4];
            let mut cp = [[z; 2]; 4];
            for q in 0..4 {
                let (xa, wa, xb, wb) = unpack_pair4(pks[q], v_key_mask, v_byte_mask);
                let ww = _mm256_mul_epu32(wa, wb);
                cs[q] = [_mm256_add_epi64(xa, xb), _mm256_add_epi64(wa, wb)];
                cp[q] = [
                    _mm256_add_epi64(_mm256_mul_epu32(xa, xb), three_v(ww)),
                    _mm256_add_epi64(_mm256_mul_epu32(xa, wb), _mm256_mul_epu32(xb, wa)),
                ];
            }

            if self.small_x {
                for t in 0..2 {
                    if t == 1 && !with1 {
                        continue;
                    }
                    let (sa, pa, sb, pb) = (cs[2 * t], cp[2 * t], cs[2 * t + 1], cp[2 * t + 1]);
                    let c0_0 = _mm256_add_epi64(
                        _mm256_mul_epu32(pa[0], pb[0]),
                        three_v(_mm256_mul_epu32(pa[1], pb[1])),
                    );
                    let c0_1 = _mm256_add_epi64(
                        _mm256_mul_epu32(pa[0], pb[1]),
                        _mm256_mul_epu32(pa[1], pb[0]),
                    );
                    let c1_0 = _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(sa[0], pb[0]), _mm256_mul_epu32(sb[0], pa[0])),
                        three_v(_mm256_add_epi64(
                            _mm256_mul_epu32(sa[1], pb[1]),
                            _mm256_mul_epu32(sb[1], pa[1]),
                        )),
                    );
                    let c1_1 = _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(sa[0], pb[1]), _mm256_mul_epu32(sb[0], pa[1])),
                        _mm256_add_epi64(_mm256_mul_epu32(sa[1], pb[0]), _mm256_mul_epu32(sb[1], pa[0])),
                    );
                    let c2_0 = _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(sa[0], sb[0]),
                            three_v(_mm256_mul_epu32(sa[1], sb[1])),
                        ),
                        _mm256_add_epi64(pa[0], pb[0]),
                    );
                    let c2_1 = _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(sa[0], sb[1]), _mm256_mul_epu32(sa[1], sb[0])),
                        _mm256_add_epi64(pa[1], pb[1]),
                    );
                    let c3_0 = _mm256_add_epi64(sa[0], sb[0]);
                    let c3_1 = _mm256_add_epi64(sa[1], sb[1]);
                    self.mac_slot_full(t, 0, c0_0, &el, m);
                    self.mac_slot_full(t, 1, c0_1, &el, m);
                    self.mac_slot_full(t, 2, c1_0, &el, m);
                    self.mac_slot_full(t, 3, c1_1, &el, m);
                    self.mac_slot_u32(t, 4, c2_0, &el, m);
                    self.mac_slot_u32(t, 5, c2_1, &el, m);
                    self.mac_slot_u32(t, 6, c3_0, &el, m);
                    self.mac_slot_u32(t, 7, c3_1, &el, m);
                }

                let sa0 = _mm256_sub_epi64(_mm256_add_epi64(cs[2][0], cs[2][0]), cs[0][0]);
                let sa1 = _mm256_sub_epi64(_mm256_add_epi64(cs[2][1], cs[2][1]), cs[0][1]);
                let sb0 = _mm256_sub_epi64(_mm256_add_epi64(cs[3][0], cs[3][0]), cs[1][0]);
                let sb1 = _mm256_sub_epi64(_mm256_add_epi64(cs[3][1], cs[3][1]), cs[1][1]);
                let pa0 = _mm256_sub_epi64(_mm256_add_epi64(cp[2][0], cp[2][0]), cp[0][0]);
                let pa1 = _mm256_sub_epi64(_mm256_add_epi64(cp[2][1], cp[2][1]), cp[0][1]);
                let pb0 = _mm256_sub_epi64(_mm256_add_epi64(cp[3][0], cp[3][0]), cp[1][0]);
                let pb1 = _mm256_sub_epi64(_mm256_add_epi64(cp[3][1], cp[3][1]), cp[1][1]);

                let c0_0_s = _mm256_add_epi64(
                    _mm256_mul_epi32(pa0, pb0),
                    three_v(_mm256_mul_epi32(pa1, pb1)),
                );
                let c0_1_s = _mm256_add_epi64(_mm256_mul_epi32(pa0, pb1), _mm256_mul_epi32(pa1, pb0));
                let c1_0_s = _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epi32(sa0, pb0), _mm256_mul_epi32(sb0, pa0)),
                    three_v(_mm256_add_epi64(_mm256_mul_epi32(sa1, pb1), _mm256_mul_epi32(sb1, pa1))),
                );
                let c1_1_s = _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epi32(sa0, pb1), _mm256_mul_epi32(sb0, pa1)),
                    _mm256_add_epi64(_mm256_mul_epi32(sa1, pb0), _mm256_mul_epi32(sb1, pa0)),
                );
                let c0_0 = _mm256_add_epi64(c0_0_s, _mm256_and_si256(_mm256_cmpgt_epi64(z, c0_0_s), c.p));
                let c0_1 = _mm256_add_epi64(c0_1_s, _mm256_and_si256(_mm256_cmpgt_epi64(z, c0_1_s), c.p));
                let c1_0 = _mm256_add_epi64(c1_0_s, _mm256_and_si256(_mm256_cmpgt_epi64(z, c1_0_s), c.p));
                let c1_1 = _mm256_add_epi64(c1_1_s, _mm256_and_si256(_mm256_cmpgt_epi64(z, c1_1_s), c.p));

                let c2_0_s = _mm256_add_epi64(
                    _mm256_add_epi64(_mm256_mul_epi32(sa0, sb0), three_v(_mm256_mul_epi32(sa1, sb1))),
                    _mm256_add_epi64(pa0, pb0),
                );
                let c2_0 = _mm256_add_epi64(c2_0_s, _mm256_and_si256(_mm256_cmpgt_epi64(z, c2_0_s), c.p));
                let c2_1 = _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epi32(sa0, sb1), _mm256_mul_epi32(sa1, sb0)),
                        _mm256_add_epi64(pa1, pb1),
                    ),
                    _mm256_set1_epi64x(1i64 << 28),
                );
                let c3_0 = _mm256_add_epi64(_mm256_add_epi64(sa0, sb0), _mm256_set1_epi64x(1i64 << 26));
                let c3_1 = _mm256_add_epi64(_mm256_add_epi64(sa1, sb1), _mm256_set1_epi64x(1i64 << 10));

                self.mac_slot_full(2, 0, c0_0, &el, m);
                self.mac_slot_full(2, 1, c0_1, &el, m);
                self.mac_slot_full(2, 2, c1_0, &el, m);
                self.mac_slot_full(2, 3, c1_1, &el, m);
                self.mac_slot_full(2, 4, c2_0, &el, m);
                self.mac_slot_u32(2, 5, c2_1, &el, m);
                self.mac_slot_u32(2, 6, c3_0, &el, m);
                self.mac_slot_u32(2, 7, c3_1, &el, m);
            } else {
                for t in 0..2 {
                    if t == 1 && !with1 {
                        continue;
                    }
                    let (sa, pa, sb, pb) = (cs[2 * t], cp[2 * t], cs[2 * t + 1], cp[2 * t + 1]);
                    let mut c0_acc = [[z; 4]; 2];
                    mul2_small_u_acc(&mut c0_acc, pa, pb, m);
                    let c0 = [
                        reduce4_f4(c0_acc[0][0], c0_acc[0][1], c0_acc[0][2], c0_acc[0][3], &c),
                        reduce4_f4(c0_acc[1][0], c0_acc[1][1], c0_acc[1][2], c0_acc[1][3], &c),
                    ];
                    let mut c1_acc = [[z; 4]; 2];
                    mul2_small_u_acc(&mut c1_acc, sa, pb, m);
                    mul2_small_u_acc(&mut c1_acc, sb, pa, m);
                    let c1 = [
                        reduce4_f4(c1_acc[0][0], c1_acc[0][1], c1_acc[0][2], c1_acc[0][3], &c),
                        reduce4_f4(c1_acc[1][0], c1_acc[1][1], c1_acc[1][2], c1_acc[1][3], &c),
                    ];
                    let c2_0 = _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(sa[0], sb[0]),
                            three_v(_mm256_mul_epu32(sa[1], sb[1])),
                        ),
                        _mm256_add_epi64(pa[0], pb[0]),
                    );
                    let c2_1 = _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(sa[0], sb[1]),
                            _mm256_mul_epu32(sa[1], sb[0]),
                        ),
                        _mm256_add_epi64(pa[1], pb[1]),
                    );
                    let c3_0 = _mm256_add_epi64(sa[0], sb[0]);
                    let c3_1 = _mm256_add_epi64(sa[1], sb[1]);
                    self.mac_slot_full(t, 0, c0[0], &el, m);
                    self.mac_slot_full(t, 1, c0[1], &el, m);
                    self.mac_slot_full(t, 2, c1[0], &el, m);
                    self.mac_slot_full(t, 3, c1[1], &el, m);
                    self.mac_slot_full(t, 4, c2_0, &el, m);
                    self.mac_slot_full(t, 5, c2_1, &el, m);
                    self.mac_slot_u32(t, 6, c3_0, &el, m);
                    self.mac_slot_u32(t, 7, c3_1, &el, m);
                }

                // t = 2: signed child diffs `2 * c2 - c0` and `2 * c3 - c1`.
                let lin2 = |a: Fq2x4, b: Fq2x4| -> Fq2x4 {
                    [
                        _mm256_sub_epi64(_mm256_add_epi64(a[0], a[0]), b[0]),
                        _mm256_sub_epi64(_mm256_add_epi64(a[1], a[1]), b[1]),
                    ]
                };
                let sa = lin2(cs[2], cs[0]);
                let sb = lin2(cs[3], cs[1]);
                let pa = lin2(cp[2], cp[0]);
                let pb = lin2(cp[3], cp[1]);

                let mul_signed_acc =
                    |pos: &mut [__m256i; 4], neg: &mut [__m256i; 4], x: __m256i, y: __m256i| {
                        let sx = _mm256_cmpgt_epi64(z, x);
                        let sy = _mm256_cmpgt_epi64(z, y);
                        let ax = _mm256_sub_epi64(_mm256_xor_si256(x, sx), sx);
                        let ay = _mm256_sub_epi64(_mm256_xor_si256(y, sy), sy);
                        let is_neg = _mm256_xor_si256(sx, sy);
                        let axh = _mm256_srli_epi64::<32>(ax);
                        let ayh = _mm256_srli_epi64::<32>(ay);
                        let (mut p0, mut p1, mut p2, mut p3) = (z, z, z, z);
                        avx2_mac_4limb(&mut p0, &mut p1, &mut p2, &mut p3, ax, axh, ay, ayh, m);
                        let p = [p0, p1, p2, p3];
                        for l in 0..4 {
                            pos[l] = _mm256_add_epi64(pos[l], _mm256_andnot_si256(is_neg, p[l]));
                            neg[l] = _mm256_add_epi64(neg[l], _mm256_and_si256(is_neg, p[l]));
                        }
                    };
                let mul2_s =
                    |pos: &mut [[__m256i; 4]; 2], neg: &mut [[__m256i; 4]; 2], a: Fq2x4, b: Fq2x4| {
                        let a1t = three_v(a[1]);
                        mul_signed_acc(&mut pos[0], &mut neg[0], a[0], b[0]);
                        mul_signed_acc(&mut pos[0], &mut neg[0], a1t, b[1]);
                        mul_signed_acc(&mut pos[1], &mut neg[1], a[0], b[1]);
                        mul_signed_acc(&mut pos[1], &mut neg[1], a[1], b[0]);
                    };
                let red2_s = |pos: [[__m256i; 4]; 2], neg: [[__m256i; 4]; 2]| -> Fq2x4 {
                    [
                        sub_f4(
                            reduce4_f4(pos[0][0], pos[0][1], pos[0][2], pos[0][3], &c),
                            reduce4_f4(neg[0][0], neg[0][1], neg[0][2], neg[0][3], &c),
                            &c,
                        ),
                        sub_f4(
                            reduce4_f4(pos[1][0], pos[1][1], pos[1][2], pos[1][3], &c),
                            reduce4_f4(neg[1][0], neg[1][1], neg[1][2], neg[1][3], &c),
                            &c,
                        ),
                    ]
                };

                let (mut c0p, mut c0n) = ([[z; 4]; 2], [[z; 4]; 2]);
                mul2_s(&mut c0p, &mut c0n, pa, pb);
                let c0 = red2_s(c0p, c0n);

                let (mut c1p, mut c1n) = ([[z; 4]; 2], [[z; 4]; 2]);
                mul2_s(&mut c1p, &mut c1n, sa, pb);
                mul2_s(&mut c1p, &mut c1n, sb, pa);
                let c1 = red2_s(c1p, c1n);

                let c2_0_s = _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_mul_epi32(sa[0], sb[0]),
                        three_v(_mm256_mul_epi32(sa[1], sb[1])),
                    ),
                    _mm256_add_epi64(pa[0], pb[0]),
                );
                let c2_0_neg = _mm256_cmpgt_epi64(z, c2_0_s);
                let c2_0 = _mm256_add_epi64(c2_0_s, _mm256_and_si256(c2_0_neg, c.p));
                let c2_1 = _mm256_add_epi64(
                    _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epi32(sa[0], sb[1]),
                            _mm256_mul_epi32(sa[1], sb[0]),
                        ),
                        _mm256_add_epi64(pa[1], pb[1]),
                    ),
                    _mm256_set1_epi64x(1i64 << 37),
                );
                let c3_0 =
                    _mm256_add_epi64(_mm256_add_epi64(sa[0], sb[0]), _mm256_set1_epi64x(1i64 << 26));
                let c3_1 =
                    _mm256_add_epi64(_mm256_add_epi64(sa[1], sb[1]), _mm256_set1_epi64x(1i64 << 10));

                self.mac_slot_full(2, 0, c0[0], &el, m);
                self.mac_slot_full(2, 1, c0[1], &el, m);
                self.mac_slot_full(2, 2, c1[0], &el, m);
                self.mac_slot_full(2, 3, c1[1], &el, m);
                self.mac_slot_full(2, 4, c2_0, &el, m);
                self.mac_slot_full(2, 5, c2_1, &el, m);
                self.mac_slot_u32(2, 6, c3_0, &el, m);
                self.mac_slot_u32(2, 7, c3_1, &el, m);
            }
        }

        self.pending += 1;
        if self.pending == ROUND0_AVX2_FOLD {
            self.fold();
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fold(&mut self) {
        if self.pending == 0 {
            return;
        }
        let c = Fq4x4Consts::new();
        let z = _mm256_setzero_si256();
        for t in 0..3 {
            if t == 1 && !self.has1 {
                continue;
            }
            for v in 0..4 * self.n {
                for k in 0..4 {
                    let a = self.acc[t][v][k];
                    let r = reduce4_f4(a[0], a[1], a[2], a[3], &c);
                    self.sum[t][v][k] = add_f4(self.sum[t][v][k], r, &c);
                    self.acc[t][v][k] = [z; 4];
                }
            }
        }
        self.pending = 0;
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn take(&mut self) -> [[[Fq4; 2]; 4]; 3] {
        self.fold();
        let z = _mm256_setzero_si256();
        let e_tot = sum_fq4x4(self.e_sum);
        self.e_sum = [z; 4];

        let mut out = [[[Fq4::ZERO; 2]; 4]; 3];
        for (t, ot) in out.iter_mut().enumerate() {
            if t == 1 && !self.has1 {
                continue;
            }
            for v in 0..4 * self.n {
                let fv = self.sum[t][v];
                self.sum[t][v] = [z; 4];
                let mut val = sum_fq4x4(fv);
                let j = v / 2;
                let part = v % 2;
                if t == 2 {
                    let bias = if self.n == 1 {
                        match (j, part) {
                            (0, 0) => if self.small_x { 1u64 << 30 } else { 1u64 << 50 },
                            (0, 1) => if self.small_x { 1u64 << 26 } else { 1u64 << 35 },
                            (1, 0) => 1u64 << 25,
                            (1, 1) => 1u64 << 9,
                            _ => 0,
                        }
                    } else {
                        match (j, part) {
                            (2, 1) => if self.small_x { 1u64 << 28 } else { 1u64 << 37 },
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

const R1L0_BIAS_P01_RE: u64 = (1u64 << 50) + (1u64 << 21);
const R1L0_SMALL_BIAS_P01_RE: u64 = (1u64 << 30) + (1u64 << 20);
const ROUND1_L0_AVX2_FOLD: usize = 2048;

/// Four-lane AVX2 accumulator for level-0 round 1 (`rs = [r_0]`) small-integer bilinear expansion.
pub(crate) struct GkrRound1Level0Avx2 {
    small_x: bool,
    has1: bool,
    acc: [[[[__m256i; 4]; 4]; 10]; 3],
    sum: [[[__m256i; 4]; 10]; 3],
    e_sum: Fq4x4,
    pending: usize,
}

impl GkrRound1Level0Avx2 {
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn new_with_small(small_x: bool) -> Self {
        let z = _mm256_setzero_si256();
        Self {
            small_x,
            has1: false,
            acc: [[[[z; 4]; 4]; 10]; 3],
            sum: [[[z; 4]; 10]; 3],
            e_sum: [z; 4],
            pending: 0,
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac_u32_slot(
        &mut self,
        t: usize,
        slot: usize,
        val: __m256i,
        el: &Fq4Limbs32,
        mask32: __m256i,
    ) {
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2) = (a[0], a[1], a[2]);
            mac_u32_3limb(&mut r0, &mut r1, &mut r2, val, lo, hi, mask32);
            a[0] = r0;
            a[1] = r1;
            a[2] = r2;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac_full_slot(
        &mut self,
        t: usize,
        slot: usize,
        val: __m256i,
        el: &Fq4Limbs32,
        mask32: __m256i,
    ) {
        let vh = _mm256_srli_epi64::<32>(val);
        for (k, &(lo, hi)) in el.iter().enumerate() {
            let a = &mut self.acc[t][slot][k];
            let (mut r0, mut r1, mut r2, mut r3) = (a[0], a[1], a[2], a[3]);
            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, val, vh, lo, hi, mask32);
            *a = [r0, r1, r2, r3];
        }
    }

    /// Add 4 `u` (`32` consecutive packed keys `keys[0..32]`) with weights `e[0..4]`.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add4(&mut self, keys: &[u32], e: &[Fq4], with1: bool) {
        debug_assert!(keys.len() >= 32 && e.len() >= 4);
        let c = Fq4x4Consts::new();
        let m = c.mask32;
        let v_key_mask = _mm256_set1_epi64x(KEY_MASK as i64);
        let v_byte_mask = _mm256_set1_epi64x(0xFF);

        if with1 {
            self.has1 = true;
        }
        let ev = load_fq4x4(e.as_ptr());
        self.e_sum = fq4x4_add(self.e_sum, ev, &c);
        let el: Fq4Limbs32 = [
            (ev[0], _mm256_srli_epi64::<32>(ev[0])),
            (ev[1], _mm256_srli_epi64::<32>(ev[1])),
            (ev[2], _mm256_srli_epi64::<32>(ev[2])),
            (ev[3], _mm256_srli_epi64::<32>(ev[3])),
        ];

        let pks = transpose_4x4_u64(
            _mm256_loadu_si256(keys.as_ptr() as *const __m256i),
            _mm256_loadu_si256(keys.as_ptr().add(8) as *const __m256i),
            _mm256_loadu_si256(keys.as_ptr().add(16) as *const __m256i),
            _mm256_loadu_si256(keys.as_ptr().add(24) as *const __m256i),
        );
        let (x0, w0, x1, w1) = unpack_pair4(pks[0], v_key_mask, v_byte_mask);
        let (x2, w2, x3, w3) = unpack_pair4(pks[1], v_key_mask, v_byte_mask);
        let (x4, w4, x5, w5) = unpack_pair4(pks[2], v_key_mask, v_byte_mask);
        let (x6, w6, x7, w7) = unpack_pair4(pks[3], v_key_mask, v_byte_mask);

        let t0_s0_re = _mm256_add_epi64(x0, x1);
        let t0_s0_im = _mm256_add_epi64(w0, w1);
        let t0_s1_re = _mm256_add_epi64(x2, x3);
        let t0_s1_im = _mm256_add_epi64(w2, w3);
        let t0_p00_re = _mm256_add_epi64(_mm256_mul_epu32(x0, x1), three_v(_mm256_mul_epu32(w0, w1)));
        let t0_p00_im = _mm256_add_epi64(_mm256_mul_epu32(x0, w1), _mm256_mul_epu32(x1, w0));
        let t0_p01_re = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epu32(x0, x3), _mm256_mul_epu32(x2, x1)),
            three_v(_mm256_add_epi64(_mm256_mul_epu32(w0, w3), _mm256_mul_epu32(w2, w1))),
        );
        let t0_p01_im = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epu32(x0, w3), _mm256_mul_epu32(x3, w0)),
            _mm256_add_epi64(_mm256_mul_epu32(x2, w1), _mm256_mul_epu32(x1, w2)),
        );
        let t0_p11_re = _mm256_add_epi64(_mm256_mul_epu32(x2, x3), three_v(_mm256_mul_epu32(w2, w3)));
        let t0_p11_im = _mm256_add_epi64(_mm256_mul_epu32(x2, w3), _mm256_mul_epu32(x3, w2));
        self.mac_u32_slot(0, 0, t0_s0_re, &el, m);
        self.mac_u32_slot(0, 1, t0_s0_im, &el, m);
        self.mac_u32_slot(0, 2, t0_s1_re, &el, m);
        self.mac_u32_slot(0, 3, t0_s1_im, &el, m);
        if self.small_x {
            self.mac_u32_slot(0, 4, t0_p00_re, &el, m);
            self.mac_u32_slot(0, 5, t0_p00_im, &el, m);
            self.mac_u32_slot(0, 6, t0_p01_re, &el, m);
            self.mac_u32_slot(0, 7, t0_p01_im, &el, m);
            self.mac_u32_slot(0, 8, t0_p11_re, &el, m);
            self.mac_u32_slot(0, 9, t0_p11_im, &el, m);
        } else {
            self.mac_full_slot(0, 4, t0_p00_re, &el, m);
            self.mac_full_slot(0, 5, t0_p00_im, &el, m);
            self.mac_full_slot(0, 6, t0_p01_re, &el, m);
            self.mac_full_slot(0, 7, t0_p01_im, &el, m);
            self.mac_full_slot(0, 8, t0_p11_re, &el, m);
            self.mac_full_slot(0, 9, t0_p11_im, &el, m);
        }

        let t1_s0_re = _mm256_add_epi64(x4, x5);
        let t1_s0_im = _mm256_add_epi64(w4, w5);
        let t1_s1_re = _mm256_add_epi64(x6, x7);
        let t1_s1_im = _mm256_add_epi64(w6, w7);
        if with1 {
            let t1_p00_re =
                _mm256_add_epi64(_mm256_mul_epu32(x4, x5), three_v(_mm256_mul_epu32(w4, w5)));
            let t1_p00_im = _mm256_add_epi64(_mm256_mul_epu32(x4, w5), _mm256_mul_epu32(x5, w4));
            let t1_p01_re = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(x4, x7), _mm256_mul_epu32(x6, x5)),
                three_v(_mm256_add_epi64(_mm256_mul_epu32(w4, w7), _mm256_mul_epu32(w6, w5))),
            );
            let t1_p01_im = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epu32(x4, w7), _mm256_mul_epu32(x7, w4)),
                _mm256_add_epi64(_mm256_mul_epu32(x6, w5), _mm256_mul_epu32(x5, w6)),
            );
            let t1_p11_re =
                _mm256_add_epi64(_mm256_mul_epu32(x6, x7), three_v(_mm256_mul_epu32(w6, w7)));
            let t1_p11_im = _mm256_add_epi64(_mm256_mul_epu32(x6, w7), _mm256_mul_epu32(x7, w6));
            self.mac_u32_slot(1, 0, t1_s0_re, &el, m);
            self.mac_u32_slot(1, 1, t1_s0_im, &el, m);
            self.mac_u32_slot(1, 2, t1_s1_re, &el, m);
            self.mac_u32_slot(1, 3, t1_s1_im, &el, m);
            if self.small_x {
                self.mac_u32_slot(1, 4, t1_p00_re, &el, m);
                self.mac_u32_slot(1, 5, t1_p00_im, &el, m);
                self.mac_u32_slot(1, 6, t1_p01_re, &el, m);
                self.mac_u32_slot(1, 7, t1_p01_im, &el, m);
                self.mac_u32_slot(1, 8, t1_p11_re, &el, m);
                self.mac_u32_slot(1, 9, t1_p11_im, &el, m);
            } else {
                self.mac_full_slot(1, 4, t1_p00_re, &el, m);
                self.mac_full_slot(1, 5, t1_p00_im, &el, m);
                self.mac_full_slot(1, 6, t1_p01_re, &el, m);
                self.mac_full_slot(1, 7, t1_p01_im, &el, m);
                self.mac_full_slot(1, 8, t1_p11_re, &el, m);
                self.mac_full_slot(1, 9, t1_p11_im, &el, m);
            }
        }

        let lin = |hi: __m256i, lo: __m256i| _mm256_sub_epi64(_mm256_add_epi64(hi, hi), lo);
        let a0x = lin(x4, x0);
        let a0w = lin(w4, w0);
        let b0x = lin(x5, x1);
        let b0w = lin(w5, w1);
        let a1x = lin(x6, x2);
        let a1w = lin(w6, w2);
        let b1x = lin(x7, x3);
        let b1w = lin(w7, w3);

        let (b_p00_re, b_p01_re, b_im) = if self.small_x {
            (1i64 << 30, R1L0_SMALL_BIAS_P01_RE as i64, 1i64 << 27)
        } else {
            (1i64 << 50, R1L0_BIAS_P01_RE as i64, 1i64 << 35)
        };
        let t2_s0_re = _mm256_add_epi64(lin(t1_s0_re, t0_s0_re), _mm256_set1_epi64x(1i64 << 25));
        let t2_s0_im = _mm256_add_epi64(lin(t1_s0_im, t0_s0_im), _mm256_set1_epi64x(1i64 << 9));
        let t2_s1_re = _mm256_add_epi64(lin(t1_s1_re, t0_s1_re), _mm256_set1_epi64x(1i64 << 25));
        let t2_s1_im = _mm256_add_epi64(lin(t1_s1_im, t0_s1_im), _mm256_set1_epi64x(1i64 << 9));
        let t2_p00_re = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(a0x, b0x), three_v(_mm256_mul_epi32(a0w, b0w))),
            _mm256_set1_epi64x(b_p00_re),
        );
        let t2_p00_im = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(a0x, b0w), _mm256_mul_epi32(b0x, a0w)),
            _mm256_set1_epi64x(b_im),
        );
        let t2_p01_re = _mm256_add_epi64(
            _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(a0x, b1x), _mm256_mul_epi32(a1x, b0x)),
                three_v(_mm256_add_epi64(_mm256_mul_epi32(a0w, b1w), _mm256_mul_epi32(a1w, b0w))),
            ),
            _mm256_set1_epi64x(b_p01_re),
        );
        let t2_p01_im = _mm256_add_epi64(
            _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(a0x, b1w), _mm256_mul_epi32(b1x, a0w)),
                _mm256_add_epi64(_mm256_mul_epi32(a1x, b0w), _mm256_mul_epi32(b0x, a1w)),
            ),
            _mm256_set1_epi64x(b_im),
        );
        let t2_p11_re = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(a1x, b1x), three_v(_mm256_mul_epi32(a1w, b1w))),
            _mm256_set1_epi64x(b_p00_re),
        );
        let t2_p11_im = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(a1x, b1w), _mm256_mul_epi32(b1x, a1w)),
            _mm256_set1_epi64x(b_im),
        );

        self.mac_u32_slot(2, 0, t2_s0_re, &el, m);
        self.mac_u32_slot(2, 1, t2_s0_im, &el, m);
        self.mac_u32_slot(2, 2, t2_s1_re, &el, m);
        self.mac_u32_slot(2, 3, t2_s1_im, &el, m);
        if self.small_x {
            self.mac_u32_slot(2, 4, t2_p00_re, &el, m);
            self.mac_u32_slot(2, 5, t2_p00_im, &el, m);
            self.mac_u32_slot(2, 6, t2_p01_re, &el, m);
            self.mac_u32_slot(2, 7, t2_p01_im, &el, m);
            self.mac_u32_slot(2, 8, t2_p11_re, &el, m);
            self.mac_u32_slot(2, 9, t2_p11_im, &el, m);
        } else {
            self.mac_full_slot(2, 4, t2_p00_re, &el, m);
            self.mac_full_slot(2, 5, t2_p00_im, &el, m);
            self.mac_full_slot(2, 6, t2_p01_re, &el, m);
            self.mac_full_slot(2, 7, t2_p01_im, &el, m);
            self.mac_full_slot(2, 8, t2_p11_re, &el, m);
            self.mac_full_slot(2, 9, t2_p11_im, &el, m);
        }

        self.pending += 1;
        if self.pending == ROUND1_L0_AVX2_FOLD {
            self.fold();
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fold(&mut self) {
        if self.pending == 0 {
            return;
        }
        let c = Fq4x4Consts::new();
        let z = _mm256_setzero_si256();
        for t in 0..3 {
            if t == 1 && !self.has1 {
                continue;
            }
            for s in 0..10 {
                for k in 0..4 {
                    let a = self.acc[t][s][k];
                    let r = reduce4_f4(a[0], a[1], a[2], a[3], &c);
                    self.sum[t][s][k] = add_f4(self.sum[t][s][k], r, &c);
                    self.acc[t][s][k] = [z; 4];
                }
            }
        }
        self.pending = 0;
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn take(&mut self) -> [[[Fq4; 2]; 5]; 3] {
        self.fold();
        let z = _mm256_setzero_si256();
        let e_tot = sum_fq4x4(self.e_sum);
        self.e_sum = [z; 4];

        const T2_BIASES: [u64; 10] = [
            1u64 << 25,
            1u64 << 9,
            1u64 << 25,
            1u64 << 9,
            1u64 << 50,
            1u64 << 35,
            R1L0_BIAS_P01_RE,
            1u64 << 35,
            1u64 << 50,
            1u64 << 35,
        ];
        const T2_SMALL_BIASES: [u64; 10] = [
            1u64 << 25,
            1u64 << 9,
            1u64 << 25,
            1u64 << 9,
            1u64 << 30,
            1u64 << 27,
            R1L0_SMALL_BIAS_P01_RE,
            1u64 << 27,
            1u64 << 30,
            1u64 << 27,
        ];
        let biases = if self.small_x { &T2_SMALL_BIASES } else { &T2_BIASES };
        let mut out = [[[Fq4::ZERO; 2]; 5]; 3];
        for (t, ot) in out.iter_mut().enumerate() {
            if t == 1 && !self.has1 {
                continue;
            }
            for s in 0..10 {
                let fv = self.sum[t][s];
                self.sum[t][s] = [z; 4];
                let mut val = sum_fq4x4(fv);
                if t == 2 {
                    val = val - e_tot.mul_f(F(biases[s]));
                }
                ot[s / 2][s % 2] = val;
            }
        }
        self.has1 = false;
        out
    }
}

// ============================================================================
// Unit-Numerator GKR Summand, Eval, Bind-and-Eval, Fold (4-lane AVX2)
// ============================================================================

/// Four-lane AVX2 GKR cubic summand accumulator specialized for unit numerators (`p_L = p_R = 1`).
pub(crate) struct GkrSummandUnitAvx2 {
    acc: [Avx2Fq4ProdAcc; 3],
    alpha: Fq4,
    inv_alpha: Fq4,
    inv_alpha_vec: Fq4x4,
    e_sum: Fq4,
}

impl GkrSummandUnitAvx2 {
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn new(alpha: Fq4) -> Self {
        debug_assert!(!alpha.is_zero());
        let inv_alpha = alpha.inv();
        let v = fq4_coords(inv_alpha);
        Self {
            acc: [Avx2Fq4ProdAcc::new(), Avx2Fq4ProdAcc::new(), Avx2Fq4ProdAcc::new()],
            alpha,
            inv_alpha,
            inv_alpha_vec: core::array::from_fn(|k| _mm256_set1_epi64x(v[k] as i64)),
            e_sum: Fq4::ZERO,
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn add4_soa(
        &mut self,
        ev: Fq4x4,
        e_chunk_sum: Fq4,
        q0: &[Fq4x4; 2],
        q1: &[Fq4x4; 2],
        skip1: bool,
        c: &Fq4x4Consts,
    ) {
        self.e_sum = self.e_sum.add(e_chunk_sum);
        let a = [
            fq4x4_add(q0[0], self.inv_alpha_vec, c),
            fq4x4_add(q0[1], self.inv_alpha_vec, c),
        ];
        let b = [
            fq4x4_add(q1[0], self.inv_alpha_vec, c),
            fq4x4_add(q1[1], self.inv_alpha_vec, c),
        ];
        let pe = Kara9Vec::new(ev, c);
        self.accum_t(0, &pe, &a, c);
        if !skip1 {
            self.accum_t(1, &pe, &b, c);
        }
        let v2 = [
            fq4x4_sub(fq4x4_add(b[0], b[0], c), a[0], c),
            fq4x4_sub(fq4x4_add(b[1], b[1], c), a[1], c),
        ];
        self.accum_t(2, &pe, &v2, c);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn accum_t(
        &mut self,
        t: usize,
        pe: &Kara9Vec,
        v: &[Fq4x4; 2],
        c: &Fq4x4Consts,
    ) {
        let vl = Kara9Vec::new(v[0], c);
        let vr = Kara9Vec::new(v[1], c);
        let prod = fq4x4_mul_kara(&vl, &vr, c);
        let pp = Kara9Vec::new(prod, c);
        self.acc[t].mac4_kara(pe, &pp, c.mask32);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add4(
        &mut self,
        e: &[Fq4; 4],
        q0: &[[Fq4; 4]; 2],
        q1: &[[Fq4; 4]; 2],
        skip1: bool,
    ) {
        let c = Fq4x4Consts::new();
        let e_chunk = e.iter().fold(Fq4::ZERO, |s, &x| s.add(x));
        let ev = load_fq4x4(e.as_ptr());
        let a = [load_fq4x4(q0[0].as_ptr()), load_fq4x4(q0[1].as_ptr())];
        let b = [load_fq4x4(q1[0].as_ptr()), load_fq4x4(q1[1].as_ptr())];
        self.add4_soa(ev, e_chunk, &a, &b, skip1, &c);
    }

    pub(crate) fn take(&mut self, skip1: bool) -> [Fq4; 3] {
        let e_tot = core::mem::replace(&mut self.e_sum, Fq4::ZERO);
        let corr = self.inv_alpha * e_tot;
        core::array::from_fn(|t| {
            let s = core::mem::replace(&mut self.acc[t], Avx2Fq4ProdAcc::new()).reduce();
            if t == 1 && skip1 {
                Fq4::ZERO
            } else {
                self.alpha * s - corr
            }
        })
    }
}

/// Evaluate unit-numerator pair-packed `[q_L0, q_R0, q_L1, q_R1]` entries (4-lane AVX2).
#[target_feature(enable = "avx2,bmi2,adx")]
pub(crate) unsafe fn eval_unit_pairs_avx2(
    pairs_buf: &[[Fq4; 4]],
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(pairs_cnt <= pairs_buf.len() && !alpha.is_zero());
    let c = Fq4x4Consts::new();
    let mut kern = GkrSummandUnitAvx2::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut u = 0usize;
    let base_ptr = pairs_buf.as_ptr() as *const Fq4;

    while u + 4 <= pairs_cnt {
        let ep = eq_lo.as_ptr().add(u);
        let mut e4 = Fq4::ZERO;
        for l in 0..4 {
            e4 = e4.add(*ep.add(l));
        }
        ei = ei.add(e4);
        let ev = load_fq4x4(ep);
        let p0 = base_ptr.add(4 * u);
        let q0 = [load_fq4x4_strided(p0, 4), load_fq4x4_strided(p0.add(1), 4)];
        let q1 = [load_fq4x4_strided(p0.add(2), 4), load_fq4x4_strided(p0.add(3), 4)];
        kern.add4_soa(ev, e4, &q0, &q1, skip1, &c);
        u += 4;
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

/// Fused bind + unit-numerator summand evaluation on pair-packed arrays (4-lane AVX2).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gkr_bind_and_eval_unit_pairs_avx2(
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

    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let mut kern = GkrSummandUnitAvx2::new(alpha);
    let mut ei = Fq4::ZERO;
    let mut off = 0usize;
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = dst_block.as_mut_ptr();
    let z = _mm256_setzero_si256();

    while off + 4 <= pairs_cnt {
        let p_src = src_ptr.add(8 * (u_base + off));
        let mut w = [[z; 4]; 4];
        for j in 0..2 {
            let s0 = load_fq4x4_strided(p_src.add(j), 8);
            let s1 = load_fq4x4_strided(p_src.add(2 + j), 8);
            w[j] = fq4x4_add(s0, fq4x4_mul_const(fq4x4_sub(s1, s0, &c), &rc, &c), &c);

            let s2 = load_fq4x4_strided(p_src.add(4 + j), 8);
            let s3 = load_fq4x4_strided(p_src.add(6 + j), 8);
            w[2 + j] = fq4x4_add(s2, fq4x4_mul_const(fq4x4_sub(s3, s2, &c), &rc, &c), &c);
        }
        store_entry4x4_strided(dst_ptr.add(off), 1, &w);

        let ep = eq_lo.as_ptr().add(off);
        let mut e4 = Fq4::ZERO;
        for l in 0..4 {
            e4 = e4.add(*ep.add(l));
        }
        ei = ei.add(e4);
        let ev = load_fq4x4(ep);
        kern.add4_soa(ev, e4, &[w[0], w[1]], &[w[2], w[3]], skip1, &c);
        off += 4;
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

/// Bind pair-packed unit-numerator entries (4-lane AVX2).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn gkr_fold_unit_pairs_avx2(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let pairs = out.len().min(src.len() / 2);
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);
    let src_ptr = src.as_ptr() as *const Fq4;
    let dst_ptr = out.as_mut_ptr();
    let z = _mm256_setzero_si256();
    let mut u = 0usize;
    while u + 4 <= pairs {
        let p_src = src_ptr.add(8 * u);
        let mut w = [[z; 4]; 4];
        for j in 0..2 {
            let s0 = load_fq4x4_strided(p_src.add(j), 8);
            let s1 = load_fq4x4_strided(p_src.add(2 + j), 8);
            w[j] = fq4x4_add(s0, fq4x4_mul_const(fq4x4_sub(s1, s0, &c), &rc, &c), &c);

            let s2 = load_fq4x4_strided(p_src.add(4 + j), 8);
            let s3 = load_fq4x4_strided(p_src.add(6 + j), 8);
            w[2 + j] = fq4x4_add(s2, fq4x4_mul_const(fq4x4_sub(s3, s2, &c), &rc, &c), &c);
        }
        store_entry4x4_strided(dst_ptr.add(u), 1, &w);
        u += 4;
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
