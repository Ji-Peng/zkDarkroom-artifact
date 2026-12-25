//! Two-lane AArch64 NEON kernels for the streaming GKR-LogUp prover.
//!
//! Covers packed-key leaf and level-1 `eq`-weighted sums, degree-4 and degree-8 monic node
//! polynomials over `F_{q^2}`, pair combination of node fractions, round-0 polynomial
//! accumulations, cubic sum-check summands, and multilinear pair folding.



use core::arch::aarch64::*;

use super::{combine, kxw, lerp, mul_u, summand, Fraction, KEY_MASK, PACKED_VALUE_SHIFT, PAD};
use crate::fext::neon::{
    add_fqx2, add_lazy_fqx2, bcast_fq4, fq2x2_add, fq2x2_mul_raw, fq4x2_add, fq4x2_mul2_sum,
    fq4x2_mul_const_raw, fq4x2_mul_kara_raw, fq4x2_sub, kara9_fold_lh, kara9_splits, load_fq4x2,
    load_fq4x2_ptr, mac4_u64x2, mul_wide_u64x2, reduce4_u64x2, reduce_lh_u64x2, split32,
    store_fq4x2, store_fq4x2_ptr, sub_fqx2, wide_to_lh, Fq2x2, Fq4ConstNeon, Fq4x2, Fqx2,
    LimbPair, NeonFq4KaraProdAcc2, EPSILON, MASK32, P_HI32, P_LO32,
};
use crate::fext::Fq4;
use crate::field::F;

/// Load two non-contiguous `Fq4` values into power-basis `[1, v, u, u*v]` `Fq4x2` without a
/// temporary stack `[Fq4; 2]` copy.
#[inline(always)]
unsafe fn load_fq4x2_pair(a: *const Fq4, b: *const Fq4) -> Fq4x2 {
    let pa = a as *const u64;
    let pb = b as *const u64;
    let a01 = vld1q_u64(pa);
    let a23 = vld1q_u64(pa.add(2));
    let b01 = vld1q_u64(pb);
    let b23 = vld1q_u64(pb.add(2));
    [vtrn1q_u64(a01, b01), vtrn1q_u64(a23, b23), vtrn2q_u64(a01, b01), vtrn2q_u64(a23, b23)]
}

/// Store power-basis `[1, v, u, u*v]` `Fq4x2` into two non-contiguous `Fq4` slots.
#[inline(always)]
unsafe fn store_fq4x2_pair(a: *mut Fq4, b: *mut Fq4, v: Fq4x2) {
    let pa = a as *mut u64;
    let pb = b as *mut u64;
    vst1q_u64(pa, vtrn1q_u64(v[0], v[2]));
    vst1q_u64(pa.add(2), vtrn1q_u64(v[1], v[3]));
    vst1q_u64(pb, vtrn2q_u64(v[0], v[2]));
    vst1q_u64(pb.add(2), vtrn2q_u64(v[1], v[3]));
}

const VAL_SHIFT: i32 = PACKED_VALUE_SHIFT as i32;

/// Broadcast 32-bit-split power-basis coordinates `[1, v, u, u*v]` of an `F_{q^4}` element.
pub(crate) type Fq4SplitBcast = [LimbPair; 4];

#[inline(always)]
unsafe fn split_bcast(x: Fq4) -> Fq4SplitBcast {
    let b = bcast_fq4(x);
    [split32(b[0]), split32(b[1]), split32(b[2]), split32(b[3])]
}

/// Precomputed `eqr` weights and `gamma` multiples for leaf (`level = 0`) and level-1 blocks.
pub(crate) struct LeafWeightsNeon {
    eqr: Vec<Fq4>,
    ueqr: Vec<Fq4>,
    pub s: Fq4,
    pub gs: Fq4,
    pub two_gs: Fq4,
    pub g2s: Fq4,
    pub gamma_c: Fq4ConstNeon,
    pub two24_c: Fq4ConstNeon,
}

impl LeafWeightsNeon {
    pub(crate) fn new(eqr: &[Fq4], gamma: Fq4) -> Self {
        let mut s = Fq4::ZERO;
        let mut ueqr = Vec::with_capacity(eqr.len());
        for &e in eqr {
            s = s + e;
            ueqr.push(mul_u(e));
        }
        let gs = gamma * s;
        Self {
            eqr: eqr.to_vec(),
            ueqr,
            s,
            gs,
            two_gs: (gamma + gamma) * s,
            g2s: gamma * gs,
            gamma_c: Fq4ConstNeon::new(gamma),
            two24_c: Fq4ConstNeon::new(Fq4::from_base(F(1u64 << 24))),
        }
    }
}

/// Reduce two `[lo_k, hi_k]` half-limb accumulators (`a_l`, `a_r`, each coordinate bounded by
/// `<= 2^63 + 2^47`) into power-basis `Fq4x2` (lane 0 = `a_l`, lane 1 = `a_r`).
///
/// Memory order of `Fq4` is `[c0.c0, c0.c1, c1.c0, c1.c1]` (`[1, u, v, u*v]`), while `Fq4x2`
/// uses power-basis `[1, v, u, u*v]`, so coordinates `1` and `2` swap here.
#[inline(always)]
unsafe fn reduce_half_pair(
    al: &[uint64x2_t; 4],
    ar: &[uint64x2_t; 4],
    v_eps: uint64x2_t,
) -> Fq4x2 {
    let red = |k: usize| -> Fqx2 {
        let lo = vtrn1q_u64(al[k], ar[k]);
        let hi = vtrn2q_u64(al[k], ar[k]);
        reduce_lh_u64x2(lo, hi, v_eps)
    };
    [red(0), red(2), red(1), red(3)]
}

/// `[sum_b e_b p_L, sum_b e_b p_R, sum_b e_b q_L, sum_b e_b q_R]` for `nb = lw.eqr.len() <= 128`
/// pairs of packed leaf keys `keys[0..2*nb]`.
pub(crate) fn leaf_block_neon(keys: &[u32], lw: &LeafWeightsNeon) -> [Fq4; 4] {
    let nb = lw.eqr.len();
    debug_assert!(nb <= 128 && keys.len() >= 2 * nb);
    // SAFETY: NEON is mandatory on AArch64; slice lengths checked by assertion and loop bounds.
    unsafe {
        let v_eps = vdupq_n_u64(EPSILON);
        let z = vdupq_n_u64(0);
        let mut al = [z; 4];
        let mut ar = [z; 4];
        let ep = lw.eqr.as_ptr() as *const u32;
        let up = lw.ueqr.as_ptr() as *const u32;
        for b in 0..nb {
            let e0 = vld1q_u32(ep.add(8 * b));
            let e1 = vld1q_u32(ep.add(8 * b + 4));
            let u0 = vld1q_u32(up.add(8 * b));
            let u1 = vld1q_u32(up.add(8 * b + 4));

            let kl = *keys.get_unchecked(2 * b);
            let (xl, wl) = (kl & KEY_MASK, kl >> PACKED_VALUE_SHIFT);
            al[0] = vmlal_n_u32(vmlal_n_u32(al[0], vget_low_u32(e0), xl), vget_low_u32(u0), wl);
            al[1] = vmlal_high_n_u32(vmlal_high_n_u32(al[1], e0, xl), u0, wl);
            al[2] = vmlal_n_u32(vmlal_n_u32(al[2], vget_low_u32(e1), xl), vget_low_u32(u1), wl);
            al[3] = vmlal_high_n_u32(vmlal_high_n_u32(al[3], e1, xl), u1, wl);

            let kr = *keys.get_unchecked(2 * b + 1);
            let (xr, wr) = (kr & KEY_MASK, kr >> PACKED_VALUE_SHIFT);
            ar[0] = vmlal_n_u32(vmlal_n_u32(ar[0], vget_low_u32(e0), xr), vget_low_u32(u0), wr);
            ar[1] = vmlal_high_n_u32(vmlal_high_n_u32(ar[1], e0, xr), u0, wr);
            ar[2] = vmlal_n_u32(vmlal_n_u32(ar[2], vget_low_u32(e1), xr), vget_low_u32(u1), wr);
            ar[3] = vmlal_high_n_u32(vmlal_high_n_u32(ar[3], e1, xr), u1, wr);
        }
        let a_lr = reduce_half_pair(&al, &ar, v_eps);
        let q_lr = fq4x2_sub(bcast_fq4(lw.gs), a_lr, v_eps);
        let [q0, q1] = store_fq4x2(q_lr);
        [lw.s, lw.s, q0, q1]
    }
}

/// `[sum_b e_b p_L, sum_b e_b p_R, sum_b e_b q_L, sum_b e_b q_R]` for `nb = lw.eqr.len() <= 128`
/// pairs of level-1 nodes over `keys[0..4*nb]`.
///
/// Splits `p0 = xa*xb + 3*wa*wb < 2^48` and `p1 = xa*wb + xb*wa < 2^33` at bit 24 so every scalar
/// multiplier fits in 25 bits and chunks of 64 pairs accumulate without `u64` overflow.
pub(crate) fn level1_block_neon(keys: &[u32], lw: &LeafWeightsNeon) -> [Fq4; 4] {
    let nb = lw.eqr.len();
    debug_assert!(nb <= 128 && keys.len() >= 4 * nb);
    // SAFETY: NEON is mandatory on AArch64; slice accesses stay within `4 * nb`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let z = vdupq_n_u64(0);
        let mut sum_a = [z; 4];
        let mut sum_plo = [z; 4];
        let mut sum_phi = [z; 4];
        let ep = lw.eqr.as_ptr() as *const u32;
        let up = lw.ueqr.as_ptr() as *const u32;

        let mut start = 0usize;
        while start < nb {
            let end = (start + 64).min(nb);
            // Accumulate left (`side = 0`) and right (`side = 1`) children in separate passes
            // over the L1-resident `<= 64`-pair chunk so only 12 accumulator Q-registers are live
            // per pass, keeping the inner loop register-resident on AArch64 without dropping
            // `p1_hi`.
            let side_pass = |side: usize| -> ([uint64x2_t; 4], [uint64x2_t; 4], [uint64x2_t; 4]) {
                let mut acc_s = [z; 4];
                let mut acc_pl = [z; 4];
                let mut acc_ph = [z; 4];
                for b in start..end {
                    let e0 = vld1q_u32(ep.add(8 * b));
                    let e1 = vld1q_u32(ep.add(8 * b + 4));
                    let u0 = vld1q_u32(up.add(8 * b));
                    let u1 = vld1q_u32(up.add(8 * b + 4));

                    let (xa, wa) = kxw(*keys.get_unchecked(4 * b + 2 * side));
                    let (xb, wb) = kxw(*keys.get_unchecked(4 * b + 2 * side + 1));
                    let s0 = (xa + xb) as u32;
                    let s1 = (wa + wb) as u32;
                    let p0 = xa * xb + 3 * wa * wb;
                    let p1 = xa * wb + xb * wa;
                    let p0_lo = (p0 & 0xFF_FFFF) as u32;
                    let p0_hi = (p0 >> 24) as u32;
                    let p1_lo = (p1 & 0xFF_FFFF) as u32;
                    let p1_hi = (p1 >> 24) as u32;

                    acc_s[0] = vmlal_n_u32(vmlal_n_u32(acc_s[0], vget_low_u32(e0), s0), vget_low_u32(u0), s1);
                    acc_s[1] = vmlal_high_n_u32(vmlal_high_n_u32(acc_s[1], e0, s0), u0, s1);
                    acc_s[2] = vmlal_n_u32(vmlal_n_u32(acc_s[2], vget_low_u32(e1), s0), vget_low_u32(u1), s1);
                    acc_s[3] = vmlal_high_n_u32(vmlal_high_n_u32(acc_s[3], e1, s0), u1, s1);

                    acc_pl[0] = vmlal_n_u32(vmlal_n_u32(acc_pl[0], vget_low_u32(e0), p0_lo), vget_low_u32(u0), p1_lo);
                    acc_pl[1] = vmlal_high_n_u32(vmlal_high_n_u32(acc_pl[1], e0, p0_lo), u0, p1_lo);
                    acc_pl[2] = vmlal_n_u32(vmlal_n_u32(acc_pl[2], vget_low_u32(e1), p0_lo), vget_low_u32(u1), p1_lo);
                    acc_pl[3] = vmlal_high_n_u32(vmlal_high_n_u32(acc_pl[3], e1, p0_lo), u1, p1_lo);

                    acc_ph[0] = vmlal_n_u32(vmlal_n_u32(acc_ph[0], vget_low_u32(e0), p0_hi), vget_low_u32(u0), p1_hi);
                    acc_ph[1] = vmlal_high_n_u32(vmlal_high_n_u32(acc_ph[1], e0, p0_hi), u0, p1_hi);
                    acc_ph[2] = vmlal_n_u32(vmlal_n_u32(acc_ph[2], vget_low_u32(e1), p0_hi), vget_low_u32(u1), p1_hi);
                    acc_ph[3] = vmlal_high_n_u32(vmlal_high_n_u32(acc_ph[3], e1, p0_hi), u1, p1_hi);
                }
                (acc_s, acc_pl, acc_ph)
            };
            let (sl, pll, phl) = side_pass(0);
            let (sr, plr, phr) = side_pass(1);
            sum_a = fq4x2_add(sum_a, reduce_half_pair(&sl, &sr, v_eps), v_eps);
            sum_plo = fq4x2_add(sum_plo, reduce_half_pair(&pll, &plr, v_eps), v_eps);
            sum_phi = fq4x2_add(sum_phi, reduce_half_pair(&phl, &phr, v_eps), v_eps);
            start = end;
        }

        let sum_b = fq4x2_add(
            sum_plo,
            fq4x2_mul_const_raw(sum_phi, &lw.two24_c, mask32, v_eps),
            v_eps,
        );
        let ga = fq4x2_mul_const_raw(sum_a, &lw.gamma_c, mask32, v_eps);
        let p_lr = fq4x2_sub(bcast_fq4(lw.two_gs), sum_a, v_eps);
        let q_lr = fq4x2_add(fq4x2_sub(bcast_fq4(lw.g2s), ga, v_eps), sum_b, v_eps);
        let [p0, p1] = store_fq4x2(p_lr);
        let [q0, q1] = store_fq4x2(q_lr);
        [p0, p1, q0, q1]
    }
}

/// Low coefficients of the product of two degree-`M` monic polynomials over `F_{q^2}` on two
/// lanes (`M` in `{1, 2, 4}`), using Karatsuba-3 per `(x, y)` pair and two reductions per `k`.
#[inline(always)]
unsafe fn monic_mul2_fq2<const M: usize>(
    a: &[Fq2x2],
    b: &[Fq2x2],
    r: &mut [Fq2x2],
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) {
    let z = vdupq_n_u64(0);
    let zp = (vdup_n_u32(0), vdup_n_u32(0));
    let mut al = [[zp; 3]; 4];
    let mut bl = [[zp; 3]; 4];
    for x in 0..M {
        al[x] = [split32(a[x][0]), split32(a[x][1]), split32(add_lazy_fqx2(a[x][0], a[x][1], v_eps))];
        bl[x] = [split32(b[x][0]), split32(b[x][1]), split32(add_lazy_fqx2(b[x][0], b[x][1], v_eps))];
    }
    for k in 0..(2 * M - 1) {
        let mut re = (z, z);
        let mut uu = (z, z);
        let mut ss = (z, z);
        let lo_x = k.saturating_sub(M - 1);
        let hi_x = k.min(M - 1);
        let cnt = (hi_x - lo_x + 1) as u64;
        for x in lo_x..=hi_x {
            let y = k - x;
            let (lo0, hi0) = mul_wide_u64x2(al[x][0], bl[y][0], mask32);
            let (l0, h0) = wide_to_lh(lo0, hi0, mask32);
            let (lo1, hi1) = mul_wide_u64x2(al[x][1], bl[y][1], mask32);
            let (l1, h1) = wide_to_lh(lo1, hi1, mask32);
            let (lo2, hi2) = mul_wide_u64x2(al[x][2], bl[y][2], mask32);
            let (l2, h2) = wide_to_lh(lo2, hi2, mask32);
            re = (vaddq_u64(re.0, l0), vaddq_u64(re.1, h0));
            uu = (vaddq_u64(uu.0, l1), vaddq_u64(uu.1, h1));
            ss = (vaddq_u64(ss.0, l2), vaddq_u64(ss.1, h2));
        }
        let c0_l = vaddq_u64(re.0, vaddq_u64(uu.0, vshlq_n_u64::<1>(uu.0)));
        let c0_h = vaddq_u64(re.1, vaddq_u64(uu.1, vshlq_n_u64::<1>(uu.1)));
        let bl_bias = vdupq_n_u64(128 * cnt * P_LO32);
        let bh_bias = vdupq_n_u64(128 * cnt * P_HI32);
        let c1_l = vsubq_u64(vaddq_u64(ss.0, bl_bias), vaddq_u64(re.0, uu.0));
        let c1_h = vsubq_u64(vaddq_u64(ss.1, bh_bias), vaddq_u64(re.1, uu.1));
        r[k] = [reduce_lh_u64x2(c0_l, c0_h, v_eps), reduce_lh_u64x2(c1_l, c1_h, v_eps)];
    }
    r[2 * M - 1] = [z, z];
    for j in 0..M {
        r[j + M] = fq2x2_add(r[j + M], fq2x2_add(a[j], b[j], v_eps), v_eps);
    }
}

/// Monic degree-`2^level` polynomial `prod (X - x - u w)` over `F_{q^2}` for two nodes (`keys0`
/// and `keys1`, each of length `n = 2^level`, `level` in `{2, 3}`).
#[inline(always)]
unsafe fn monic_poly2_neon(
    keys0: &[u32],
    keys1: &[u32],
    level: usize,
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) -> [Fq2x2; 8] {
    let n = 1usize << level;
    debug_assert!((2..=3).contains(&level) && keys0.len() >= n && keys1.len() >= n);
    let z = vdupq_n_u64(0);
    let mask24 = vdup_n_u32(KEY_MASK);

    // Pair `i`: `(sa, pa)` for `X^2 - sa X + pa` across lane 0 (`keys0`) and lane 1 (`keys1`).
    let quad = |i: usize| -> (Fq2x2, Fq2x2) {
        let ka = vld1_u32([*keys0.get_unchecked(2 * i), *keys1.get_unchecked(2 * i)].as_ptr());
        let kb =
            vld1_u32([*keys0.get_unchecked(2 * i + 1), *keys1.get_unchecked(2 * i + 1)].as_ptr());
        let xa = vand_u32(ka, mask24);
        let wa = vshr_n_u32::<VAL_SHIFT>(ka);
        let xb = vand_u32(kb, mask24);
        let wb = vshr_n_u32::<VAL_SHIFT>(kb);

        let sx = vaddl_u32(xa, xb);
        let sw = vaddl_u32(wa, wb);
        let ww = vmull_u32(wa, wb);
        let ww3 = vaddq_u64(ww, vshlq_n_u64::<1>(ww));
        let px = vmlal_u32(ww3, xa, xb);
        let pw = vmlal_u32(vmull_u32(xa, wb), xb, wa);
        ([sx, sw], [px, pw])
    };

    // Multiply `(sa0 + u sa1) * (pb0 + u pb1)` where `sa0 < 2^25`, `sa1 < 2^9`, `pb0 < 2^48`,
    // `pb1 < 2^33`: `3 * sa1 < 2^11`, so every product uses at most two `32x32` multiplies.
    let mul_small_fq2 = |sa: Fq2x2, pb: Fq2x2| -> Fq2x2 {
        let sa0 = vmovn_u64(sa[0]);
        let sa1 = vmovn_u64(sa[1]);
        let sa1x3 = vadd_u32(sa1, vshl_n_u32::<1>(sa1));
        let (pb0_lo, pb0_hi) = split32(pb[0]);
        let (pb1_lo, pb1_hi) = split32(pb[1]);

        let r0_l = vmlal_u32(vmull_u32(sa0, pb0_lo), sa1x3, pb1_lo);
        let r0_h = vmlal_u32(vmull_u32(sa0, pb0_hi), sa1x3, pb1_hi);
        let r1_l = vmlal_u32(vmull_u32(sa0, pb1_lo), sa1, pb0_lo);
        let r1_h = vmlal_u32(vmull_u32(sa0, pb1_hi), sa1, pb0_hi);
        [reduce_lh_u64x2(r0_l, r0_h, v_eps), reduce_lh_u64x2(r1_l, r1_h, v_eps)]
    };

    let mut quart = [[[z; 2]; 4]; 2];
    for (q_idx, qt) in quart.iter_mut().enumerate().take(n / 4) {
        let (sa, pa) = quad(2 * q_idx);
        let (sb, pb) = quad(2 * q_idx + 1);
        let c0 = fq2x2_mul_raw(pa, pb, mask32, v_eps);
        let c1_pos = fq2x2_add(mul_small_fq2(sa, pb), mul_small_fq2(sb, pa), v_eps);
        let sa0 = vmovn_u64(sa[0]);
        let sa1 = vmovn_u64(sa[1]);
        let sb0 = vmovn_u64(sb[0]);
        let sb1 = vmovn_u64(sb[1]);
        let ss11 = vmull_u32(sa1, sb1);
        let ss0 = vmlal_u32(vaddq_u64(ss11, vshlq_n_u64::<1>(ss11)), sa0, sb0);
        let ss1 = vmlal_u32(vmull_u32(sa0, sb1), sa1, sb0);
        *qt = [
            c0,
            [sub_fqx2(z, c1_pos[0], v_eps), sub_fqx2(z, c1_pos[1], v_eps)],
            [
                vaddq_u64(ss0, vaddq_u64(pa[0], pb[0])),
                vaddq_u64(ss1, vaddq_u64(pa[1], pb[1])),
            ],
            [
                sub_fqx2(z, vaddq_u64(sa[0], sb[0]), v_eps),
                sub_fqx2(z, vaddq_u64(sa[1], sb[1]), v_eps),
            ],
        ];
    }

    let mut c = [[z; 2]; 8];
    if level == 3 {
        monic_mul2_fq2::<4>(&quart[0], &quart[1], &mut c, mask32, v_eps);
    } else {
        c[..4].copy_from_slice(&quart[0]);
    }
    c
}

/// Pre-split powers of `gamma` for the degree-4 (`base = 2`) NEON node-value kernel.
///
/// Odd-degree terms (`j = 1, 3`) store negated powers so the quartic evaluation uses the
/// positive magnitudes `c1_pos` and `c3_pos` directly without negating polynomial coefficients.
pub(crate) struct GkrGammaLimbsNeon {
    neg_pw1: Fq4SplitBcast,
    neg_upw1: Fq4SplitBcast,
    pw2: Fq4SplitBcast,
    upw2: Fq4SplitBcast,
    neg_pw3: Fq4SplitBcast,
    neg_upw3: Fq4SplitBcast,
    pw4: Fq4x2,
    dpw2: Fq4SplitBcast,
    udpw2: Fq4SplitBcast,
    neg_dpw3: Fq4SplitBcast,
    neg_udpw3: Fq4SplitBcast,
    dpw4: Fq4x2,
}

impl GkrGammaLimbsNeon {
    pub(crate) fn new(pw: &[Fq4], dpw: &[Fq4]) -> Self {
        let neg = |x: Fq4| Fq4::ZERO - x;
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            Self {
                neg_pw1: split_bcast(neg(pw[1])),
                neg_upw1: split_bcast(neg(mul_u(pw[1]))),
                pw2: split_bcast(pw[2]),
                upw2: split_bcast(mul_u(pw[2])),
                neg_pw3: split_bcast(neg(pw[3])),
                neg_upw3: split_bcast(neg(mul_u(pw[3]))),
                pw4: bcast_fq4(pw[4]),
                dpw2: split_bcast(dpw[2]),
                udpw2: split_bcast(mul_u(dpw[2])),
                neg_dpw3: split_bcast(neg(dpw[3])),
                neg_udpw3: split_bcast(neg(mul_u(dpw[3]))),
                dpw4: bcast_fq4(dpw[4]),
            }
        }
    }
}

/// Accumulate `s += a_lo * (b.0 + 2^32 * b.1)` for a single 32-bit-limb multiplier `a_lo` into a
/// four-limb [`mac4_u64x2`] accumulator (called after all full `mac4_u64x2` terms and before
/// [`reduce4_u64x2`]).
#[inline(always)]
unsafe fn mac4_u32_u64x2(
    s: &mut [uint64x2_t; 4],
    a_lo: uint32x2_t,
    b: LimbPair,
    mask32: uint64x2_t,
) {
    let t0 = vmlal_u32(s[0], a_lo, b.0);
    s[0] = vandq_u64(t0, mask32);
    let t1 = vmlal_u32(vsraq_n_u64::<32>(s[1], t0), a_lo, b.1);
    s[1] = vandq_u64(t1, mask32);
    s[2] = vsraq_n_u64::<32>(s[2], t1);
}

/// Two node fractions `(numerator, denominator)` kept in power-basis SoA `Fq4x2` registers across
/// multi-level tree reductions without AoS pack/unpack between levels.
#[derive(Clone, Copy)]
struct Frac2Neon {
    num: Fq4x2,
    den: Fq4x2,
}

#[inline(always)]
unsafe fn store_frac2(v: Frac2Neon) -> [Fraction; 2] {
    let [p0, p1] = store_fq4x2(v.num);
    let [q0, q1] = store_fq4x2(v.den);
    [
        Fraction { numerator: p0, denominator: q0 },
        Fraction { numerator: p1, denominator: q1 },
    ]
}

#[inline(always)]
unsafe fn store_frac2_pair(a: *mut Fraction, b: *mut Fraction, v: Frac2Neon) {
    store_fq4x2_pair(&raw mut (*a).numerator, &raw mut (*b).numerator, v.num);
    store_fq4x2_pair(&raw mut (*a).denominator, &raw mut (*b).denominator, v.den);
}

/// Combine two register-resident 2-lane fractions `(a, b) -> (a.num * b.den + b.num * a.den, a.den * b.den)`,
/// sharing the Karatsuba-9 splits of `a.den` and `b.den` across numerator and denominator.
#[inline(always)]
unsafe fn combine2_nonunit_raw(
    a: Frac2Neon,
    b: Frac2Neon,
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) -> Frac2Neon {
    let qa_k = kara9_splits(a.den, v_eps);
    let qb_k = kara9_splits(b.den, v_eps);
    let mut dl = [vdupq_n_u64(0); 9];
    let mut dh = [vdupq_n_u64(0); 9];
    for k in 0..9 {
        let (lo, hi) = mul_wide_u64x2(qa_k[k], qb_k[k], mask32);
        (dl[k], dh[k]) = wide_to_lh(lo, hi, mask32);
    }
    let den = kara9_fold_lh(&dl, &dh, 1, v_eps);

    let pa_k = kara9_splits(a.num, v_eps);
    let pb_k = kara9_splits(b.num, v_eps);
    let mut nl = [vdupq_n_u64(0); 9];
    let mut nh = [vdupq_n_u64(0); 9];
    for k in 0..9 {
        let (lo0, hi0) = mul_wide_u64x2(pa_k[k], qb_k[k], mask32);
        let (l0, h0) = wide_to_lh(lo0, hi0, mask32);
        let (lo1, hi1) = mul_wide_u64x2(pb_k[k], qa_k[k], mask32);
        let (l1, h1) = wide_to_lh(lo1, hi1, mask32);
        nl[k] = vaddq_u64(l0, l1);
        nh[k] = vaddq_u64(h0, h1);
    }
    let num = kara9_fold_lh(&nl, &nh, 2, v_eps);
    Frac2Neon { num, den }
}

/// Load two pairs of `Fraction`s `(a0, b0)` (lane 0) and `(a1, b1)` (lane 1) and combine them into
/// register-resident `Frac2Neon`, fast-pathing unit numerators (`1 / q`).
#[inline(always)]
unsafe fn combine2_leaf_ptrs_raw(
    a0: *const Fraction,
    b0: *const Fraction,
    a1: *const Fraction,
    b1: *const Fraction,
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) -> Frac2Neon {
    let qa = load_fq4x2_pair(&raw const (*a0).denominator, &raw const (*a1).denominator);
    let qb = load_fq4x2_pair(&raw const (*b0).denominator, &raw const (*b1).denominator);
    if (*a0).numerator == Fq4::ONE
        && (*b0).numerator == Fq4::ONE
        && (*a1).numerator == Fq4::ONE
        && (*b1).numerator == Fq4::ONE
    {
        let den = fq4x2_mul_kara_raw(qa, qb, mask32, v_eps);
        let num = fq4x2_add(qa, qb, v_eps);
        Frac2Neon { num, den }
    } else {
        let pa = load_fq4x2_pair(&raw const (*a0).numerator, &raw const (*a1).numerator);
        let pb = load_fq4x2_pair(&raw const (*b0).numerator, &raw const (*b1).numerator);
        combine2_nonunit_raw(Frac2Neon { num: pa, den: qa }, Frac2Neon { num: pb, den: qb }, mask32, v_eps)
    }
}

/// Evaluate `(Q'(gamma), Q(gamma))` for two degree-4 (`level = 2`) nodes (`keys0` on lane 0,
/// `keys1` on lane 1) directly into SoA `Frac2Neon` registers:
/// `Q(X) = X^4 - c3_pos X^3 + c2 X^2 - c1_pos X + c0`.
///
/// Exploits `gamma^0 = 1` for `c0`, `dpw[1] = 1` for `-c1_pos`, pre-negated odd-degree powers in
/// `g`, and single-limb `mac4_u32_u64x2` for `c3_pos` (`< 2^26` and `< 2^10`).
#[inline(always)]
unsafe fn eval_quartic2_raw(
    keys0: &[u32],
    keys1: &[u32],
    g: &GkrGammaLimbsNeon,
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) -> Frac2Neon {
    debug_assert!(keys0.len() >= 4 && keys1.len() >= 4);
    let z = vdupq_n_u64(0);
    let mask24 = vdup_n_u32(KEY_MASK);

    // Pair `i`: `(s_x, s_w)` in 32-bit limbs (`< 2^25`, `< 2^9`) and `p = [px, pw]` (`< 2^48`, `< 2^33`).
    let quad = |i: usize| -> (uint32x2_t, uint32x2_t, Fq2x2) {
        let ka = vld1_u32([*keys0.get_unchecked(2 * i), *keys1.get_unchecked(2 * i)].as_ptr());
        let kb =
            vld1_u32([*keys0.get_unchecked(2 * i + 1), *keys1.get_unchecked(2 * i + 1)].as_ptr());
        let xa = vand_u32(ka, mask24);
        let wa = vshr_n_u32::<VAL_SHIFT>(ka);
        let xb = vand_u32(kb, mask24);
        let wb = vshr_n_u32::<VAL_SHIFT>(kb);

        let sx = vadd_u32(xa, xb);
        let sw = vadd_u32(wa, wb);
        let ww = vmull_u32(wa, wb);
        let ww3 = vaddq_u64(ww, vshlq_n_u64::<1>(ww));
        let px = vmlal_u32(ww3, xa, xb);
        let pw = vmlal_u32(vmull_u32(xa, wb), xb, wa);
        (sx, sw, [px, pw])
    };

    let mul_small_fq2 = |s0: uint32x2_t, s1: uint32x2_t, pb: Fq2x2| -> Fq2x2 {
        let s1x3 = vadd_u32(s1, vshl_n_u32::<1>(s1));
        let (pb0_lo, pb0_hi) = split32(pb[0]);
        let (pb1_lo, pb1_hi) = split32(pb[1]);

        let r0_l = vmlal_u32(vmull_u32(s0, pb0_lo), s1x3, pb1_lo);
        let r0_h = vmlal_u32(vmull_u32(s0, pb0_hi), s1x3, pb1_hi);
        let r1_l = vmlal_u32(vmull_u32(s0, pb1_lo), s1, pb0_lo);
        let r1_h = vmlal_u32(vmull_u32(s0, pb1_hi), s1, pb0_hi);
        [reduce_lh_u64x2(r0_l, r0_h, v_eps), reduce_lh_u64x2(r1_l, r1_h, v_eps)]
    };

    let (sa0, sa1, pa) = quad(0);
    let (sb0, sb1, pb) = quad(1);

    let c0 = fq2x2_mul_raw(pa, pb, mask32, v_eps);
    let c1_pos = fq2x2_add(mul_small_fq2(sa0, sa1, pb), mul_small_fq2(sb0, sb1, pa), v_eps);
    let ss11 = vmull_u32(sa1, sb1);
    let ss0 = vmlal_u32(vaddq_u64(ss11, vshlq_n_u64::<1>(ss11)), sa0, sb0);
    let ss1 = vmlal_u32(vmull_u32(sa0, sb1), sa1, sb0);
    // `c2[0] < 2^51 < P`, `c2[1] < 2^36 < P`; `c3_0 < 2^26`, `c3_1 < 2^10`.
    let c2_0 = vaddq_u64(ss0, vaddq_u64(pa[0], pb[0]));
    let c2_1 = vaddq_u64(ss1, vaddq_u64(pa[1], pb[1]));
    let c3_0 = vadd_u32(sa0, sb0);
    let c3_1 = vadd_u32(sa1, sb1);

    let c1_l0 = split32(c1_pos[0]);
    let c1_l1 = split32(c1_pos[1]);
    let c2_l0 = split32(c2_0);
    let c2_l1 = split32(c2_1);

    let mut vq = [z; 4];
    let mut vp = [z; 4];
    for k in 0..4 {
        let mut sq = [z; 4];
        mac4_u64x2(&mut sq, c1_l0, g.neg_pw1[k], mask32);
        mac4_u64x2(&mut sq, c1_l1, g.neg_upw1[k], mask32);
        mac4_u64x2(&mut sq, c2_l0, g.pw2[k], mask32);
        mac4_u64x2(&mut sq, c2_l1, g.upw2[k], mask32);
        mac4_u32_u64x2(&mut sq, c3_0, g.neg_pw3[k], mask32);
        mac4_u32_u64x2(&mut sq, c3_1, g.neg_upw3[k], mask32);
        vq[k] = add_fqx2(reduce4_u64x2(sq, v_eps), g.pw4[k], v_eps);

        let mut sp = [z; 4];
        mac4_u64x2(&mut sp, c2_l0, g.dpw2[k], mask32);
        mac4_u64x2(&mut sp, c2_l1, g.udpw2[k], mask32);
        mac4_u32_u64x2(&mut sp, c3_0, g.neg_dpw3[k], mask32);
        mac4_u32_u64x2(&mut sp, c3_1, g.neg_udpw3[k], mask32);
        vp[k] = add_fqx2(reduce4_u64x2(sp, v_eps), g.dpw4[k], v_eps);
    }
    // `Fq4x2` power-basis order is `[1, v, u, u*v]`, so `c0 = c0[0] + u c0[1]` hits `[0, 2]` and
    // `-c1_pos = -(c1_pos[0] + u c1_pos[1])` hits `[0, 2]`.
    vq[0] = add_fqx2(vq[0], c0[0], v_eps);
    vq[2] = add_fqx2(vq[2], c0[1], v_eps);
    vp[0] = sub_fqx2(vp[0], c1_pos[0], v_eps);
    vp[2] = sub_fqx2(vp[2], c1_pos[1], v_eps);
    Frac2Neon { num: vp, den: vq }
}

/// Evaluate two `rem`-level subtrees rooted above degree-4 (`base = 2`) polynomial nodes in
/// persistent 2-lane `Frac2Neon` form (`keys0` on lane 0, `keys1` on lane 1).
#[inline]
unsafe fn eval_subtree2_raw(
    keys0: &[u32],
    keys1: &[u32],
    rem: usize,
    g: &GkrGammaLimbsNeon,
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) -> Frac2Neon {
    match rem {
        0 => eval_quartic2_raw(keys0, keys1, g, mask32, v_eps),
        1 => {
            let l = eval_quartic2_raw(&keys0[..4], &keys1[..4], g, mask32, v_eps);
            let r = eval_quartic2_raw(&keys0[4..8], &keys1[4..8], g, mask32, v_eps);
            combine2_nonunit_raw(l, r, mask32, v_eps)
        }
        2 => {
            let l0 = eval_quartic2_raw(&keys0[..4], &keys1[..4], g, mask32, v_eps);
            let r0 = eval_quartic2_raw(&keys0[4..8], &keys1[4..8], g, mask32, v_eps);
            let p0 = combine2_nonunit_raw(l0, r0, mask32, v_eps);
            let l1 = eval_quartic2_raw(&keys0[8..12], &keys1[8..12], g, mask32, v_eps);
            let r1 = eval_quartic2_raw(&keys0[12..16], &keys1[12..16], g, mask32, v_eps);
            let p1 = combine2_nonunit_raw(l1, r1, mask32, v_eps);
            combine2_nonunit_raw(p0, p1, mask32, v_eps)
        }
        _ => {
            let half = 1usize << (2 + rem - 1);
            let l = eval_subtree2_raw(&keys0[..half], &keys1[..half], rem - 1, g, mask32, v_eps);
            let r = eval_subtree2_raw(
                &keys0[half..2 * half],
                &keys1[half..2 * half],
                rem - 1,
                g,
                mask32,
                v_eps,
            );
            combine2_nonunit_raw(l, r, mask32, v_eps)
        }
    }
}

/// Combine two pairs of fractions `(a[0], b[0])` and `(a[1], b[1])` across two NEON lanes.
#[inline]
pub(crate) fn combine2_neon(a: [Fraction; 2], b: [Fraction; 2]) -> [Fraction; 2] {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        store_frac2(combine2_leaf_ptrs_raw(&a[0], &b[0], &a[1], &b[1], mask32, v_eps))
    }
}

/// Reduce two `levels`-deep subtrees (`s0` on lane 0, `s1` on lane 1, each of length `1 << levels`)
/// in persistent 2-lane `Frac2Neon` registers without intermediate AoS pack/unpack.
#[inline]
unsafe fn reduce_subtree2_raw(
    s0: &[Fraction],
    s1: &[Fraction],
    levels: usize,
    mask32: uint64x2_t,
    v_eps: uint64x2_t,
) -> Frac2Neon {
    debug_assert!(levels >= 1 && s0.len() >= (1 << levels) && s1.len() >= (1 << levels));
    match levels {
        1 => combine2_leaf_ptrs_raw(
            s0.get_unchecked(0),
            s0.get_unchecked(1),
            s1.get_unchecked(0),
            s1.get_unchecked(1),
            mask32,
            v_eps,
        ),
        2 => {
            let l = combine2_leaf_ptrs_raw(
                s0.get_unchecked(0),
                s0.get_unchecked(1),
                s1.get_unchecked(0),
                s1.get_unchecked(1),
                mask32,
                v_eps,
            );
            let r = combine2_leaf_ptrs_raw(
                s0.get_unchecked(2),
                s0.get_unchecked(3),
                s1.get_unchecked(2),
                s1.get_unchecked(3),
                mask32,
                v_eps,
            );
            combine2_nonunit_raw(l, r, mask32, v_eps)
        }
        _ => {
            let half = 1usize << (levels - 1);
            let l = reduce_subtree2_raw(&s0[..half], &s1[..half], levels - 1, mask32, v_eps);
            let r = reduce_subtree2_raw(&s0[half..2 * half], &s1[half..2 * half], levels - 1, mask32, v_eps);
            combine2_nonunit_raw(l, r, mask32, v_eps)
        }
    }
}

/// Combine `buf` in place `levels` times using persistent two-lane `Frac2Neon` subtree reduction.
pub(crate) fn reduce_in_place_neon(buf: &mut [Fraction], levels: usize) {
    if levels == 0 {
        return;
    }
    // SAFETY: NEON is mandatory on AArch64; slice indices bounded by `out_cnt * (1 << levels) <= buf.len()`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        if levels == 1 {
            let n = buf.len() / 2;
            let ptr = buf.as_mut_ptr();
            let mut i = 0usize;
            while i + 2 <= n {
                let v = combine2_leaf_ptrs_raw(
                    ptr.add(2 * i),
                    ptr.add(2 * i + 1),
                    ptr.add(2 * i + 2),
                    ptr.add(2 * i + 3),
                    mask32,
                    v_eps,
                );
                store_frac2_pair(ptr.add(i), ptr.add(i + 1), v);
                i += 2;
            }
            if i < n {
                *ptr.add(i) = combine(*ptr.add(2 * i), *ptr.add(2 * i + 1));
            }
            return;
        }

        let span = 1usize << levels;
        let out_cnt = buf.len() >> levels;
        let mut m = 0usize;
        while m + 2 <= out_cnt {
            let v = {
                let s0 = &buf[m * span..(m + 1) * span];
                let s1 = &buf[(m + 1) * span..(m + 2) * span];
                reduce_subtree2_raw(s0, s1, levels, mask32, v_eps)
            };
            let ptr = buf.as_mut_ptr();
            store_frac2_pair(ptr.add(m), ptr.add(m + 1), v);
            m += 2;
        }
        if m < out_cnt {
            let half = span / 2;
            let [l, r] = {
                let sub = &buf[m * span..(m + 1) * span];
                store_frac2(reduce_subtree2_raw(&sub[..half], &sub[half..], levels - 1, mask32, v_eps))
            };
            buf[m] = combine(l, r);
        }
    }
}

/// Fuse two adjacent stored-tree levels (`prev -> mid -> top`) for `top[top_first .. top_first + top_out.len()]`
/// and `mid[2 * top_first .. 2 * top_first + mid_out.len()]`, keeping the intermediate `mid` pairs
/// in persistent 2-lane `Frac2Neon` registers instead of re-reading and transposing `mid`.
pub(crate) fn build_two_levels_chunk_neon(
    prev: &[Fraction],
    top_first: usize,
    mid_out: &mut [core::mem::MaybeUninit<Fraction>],
    top_out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let mid_len = prev.len().div_ceil(2);
    debug_assert_eq!(
        mid_out.len(),
        (2 * (top_first + top_out.len())).min(mid_len).saturating_sub(2 * top_first)
    );
    // SAFETY: NEON is mandatory on AArch64; fast-path loop bounds verify `8 * (top_first + k + 1) + 8 <= prev.len()`
    // and `2 * k + 4 <= mid_out.len()`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let p_ptr = prev.as_ptr();
        let m_ptr = mid_out.as_mut_ptr() as *mut Fraction;
        let t_ptr = top_out.as_mut_ptr() as *mut Fraction;
        let mut k = 0usize;
        while k + 2 <= top_out.len()
            && 2 * k + 4 <= mid_out.len()
            && 4 * (top_first + k + 2) <= prev.len()
        {
            let p0 = p_ptr.add(4 * (top_first + k));
            let p1 = p_ptr.add(4 * (top_first + k + 1));
            let z = Fraction::ZERO;
            let all_zero = (*p0 == z && *p0.add(1) == z && *p0.add(2) == z && *p0.add(3) == z)
                && (*p1 == z && *p1.add(1) == z && *p1.add(2) == z && *p1.add(3) == z);
            if all_zero {
                for j in 0..4 {
                    m_ptr.add(2 * k + j).write(z);
                }
                t_ptr.add(k).write(z);
                t_ptr.add(k + 1).write(z);
            } else {
                let m_left = combine2_leaf_ptrs_raw(p0, p0.add(1), p1, p1.add(1), mask32, v_eps);
                let m_right =
                    combine2_leaf_ptrs_raw(p0.add(2), p0.add(3), p1.add(2), p1.add(3), mask32, v_eps);
                store_frac2_pair(m_ptr.add(2 * k), m_ptr.add(2 * k + 2), m_left);
                store_frac2_pair(m_ptr.add(2 * k + 1), m_ptr.add(2 * k + 3), m_right);
                let top_v = combine2_nonunit_raw(m_left, m_right, mask32, v_eps);
                store_frac2_pair(t_ptr.add(k), t_ptr.add(k + 1), top_v);
            }
            k += 2;
        }
        let pair_prev = |idx: usize| -> Fraction {
            let a = prev[2 * idx];
            let b = prev.get(2 * idx + 1).copied().unwrap_or(Fraction::ZERO);
            if a == Fraction::ZERO && b == Fraction::ZERO {
                Fraction::ZERO
            } else {
                combine(a, b)
            }
        };
        while k < top_out.len() {
            let t = top_first + k;
            let m0 = pair_prev(2 * t);
            mid_out[2 * k].write(m0);
            let m1 = if 2 * t + 1 < mid_len {
                let v = pair_prev(2 * t + 1);
                mid_out[2 * k + 1].write(v);
                v
            } else {
                Fraction::ZERO
            };
            top_out[k].write(if m0 == Fraction::ZERO && m1 == Fraction::ZERO {
                Fraction::ZERO
            } else {
                combine(m0, m1)
            });
            k += 1;
        }
    }
}

/// Write `keys.len() >> level` node fractions at `level >= 2` directly into `out` without
/// intermediate heap buffers or per-level AoS pack/unpack, starting from degree-4 (`base = 2`)
/// quartics and combining upward in persistent two-lane `Frac2Neon` registers.
pub(crate) fn node_values_neon_into(
    keys: &[u32],
    level: usize,
    gl: &GkrGammaLimbsNeon,
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let rem = level - 2;
    let span = 1usize << level;
    let out_cnt = keys.len() >> level;
    debug_assert!(level >= 2 && out.len() >= out_cnt);
    // SAFETY: NEON is mandatory on AArch64; slice accesses stay within `out_cnt * span <= keys.len()`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let dst_ptr = out.as_mut_ptr() as *mut Fraction;
        let mut m = 0usize;
        while m + 2 <= out_cnt {
            let k0 = m * span;
            let v = eval_subtree2_raw(
                &keys[k0..k0 + span],
                &keys[k0 + span..k0 + 2 * span],
                rem,
                gl,
                mask32,
                v_eps,
            );
            store_frac2_pair(dst_ptr.add(m), dst_ptr.add(m + 1), v);
            m += 2;
        }
        if m < out_cnt {
            let ks = &keys[m * span..(m + 1) * span];
            if rem >= 1 {
                let half = span / 2;
                let [l, r] = store_frac2(eval_subtree2_raw(
                    &ks[..half],
                    &ks[half..],
                    rem - 1,
                    gl,
                    mask32,
                    v_eps,
                ));
                dst_ptr.add(m).write(combine(l, r));
            } else {
                let mut tail = [0u32; 8];
                tail[..4].copy_from_slice(ks);
                let [r0, _] = store_frac2(eval_quartic2_raw(
                    &tail[..4],
                    &tail[4..8],
                    gl,
                    mask32,
                    v_eps,
                ));
                dst_ptr.add(m).write(r0);
            }
        }
    }
}

/// Write `out_cnt = keys.len() >> level` parent fractions at `level >= 3` into `out` AND the
/// corresponding `2 * out_cnt` child fractions at `level - 1` into `sub_out` in one pass,
/// storing the register-resident child pairs before combining them into `out`.
pub(crate) fn node_values_neon_with_sub_into(
    keys: &[u32],
    level: usize,
    gl: &GkrGammaLimbsNeon,
    sub_out: &mut [core::mem::MaybeUninit<Fraction>],
    out: &mut [core::mem::MaybeUninit<Fraction>],
) {
    let rem_sub = level - 3;
    let span = 1usize << level;
    let half = span / 2;
    let out_cnt = keys.len() >> level;
    debug_assert!(level >= 3 && out.len() >= out_cnt && sub_out.len() >= 2 * out_cnt);
    // SAFETY: NEON is mandatory on AArch64; slice accesses stay within `out_cnt * span <= keys.len()`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let sub_ptr = sub_out.as_mut_ptr() as *mut Fraction;
        let dst_ptr = out.as_mut_ptr() as *mut Fraction;
        let mut m = 0usize;
        while m + 2 <= out_cnt {
            let k0 = m * span;
            let l = eval_subtree2_raw(
                &keys[k0..k0 + half],
                &keys[k0 + span..k0 + span + half],
                rem_sub,
                gl,
                mask32,
                v_eps,
            );
            let r = eval_subtree2_raw(
                &keys[k0 + half..k0 + span],
                &keys[k0 + span + half..k0 + 2 * span],
                rem_sub,
                gl,
                mask32,
                v_eps,
            );
            store_frac2_pair(sub_ptr.add(2 * m), sub_ptr.add(2 * m + 2), l);
            store_frac2_pair(sub_ptr.add(2 * m + 1), sub_ptr.add(2 * m + 3), r);
            let top = combine2_nonunit_raw(l, r, mask32, v_eps);
            store_frac2_pair(dst_ptr.add(m), dst_ptr.add(m + 1), top);
            m += 2;
        }
        if m < out_cnt {
            let ks = &keys[m * span..(m + 1) * span];
            let [l, r] = store_frac2(eval_subtree2_raw(
                &ks[..half],
                &ks[half..],
                rem_sub,
                gl,
                mask32,
                v_eps,
            ));
            sub_ptr.add(2 * m).write(l);
            sub_ptr.add(2 * m + 1).write(r);
            dst_ptr.add(m).write(combine(l, r));
        }
    }
}

/// Nodes at `level >= 2` over `keys` (multiple of `2^level` real keys): evaluates subtrees in
/// persistent two-lane `Frac2Neon` registers from degree-4 (`base = 2`) quartics up to `level`.
pub(crate) fn node_values_neon(
    keys: &[u32],
    level: usize,
    gl: &GkrGammaLimbsNeon,
) -> Vec<Fraction> {
    let out_cnt = keys.len() >> level;
    let mut out = crate::pool::alloc_uninit_vec(out_cnt);
    node_values_neon_into(keys, level, gl, &mut out);
    // SAFETY: `node_values_neon_into` initialized all `0..out_cnt` entries.
    unsafe { crate::pool::assume_init_vec(out) }
}

/// Pre-split NEON weights for [`poly_block_neon`] (`level` in `{2, 3}`, `eqr.len() <= 4096`).
pub(crate) struct PolyWeightsNeon {
    pub n: usize,
    wq: Vec<Fq4SplitBcast>,
    wp: Vec<Fq4SplitBcast>,
    wqu: Vec<Fq4SplitBcast>,
    wpu: Vec<Fq4SplitBcast>,
    sp: Fq4,
    sq: Fq4,
}

impl PolyWeightsNeon {
    pub(crate) fn from_poly_weights(w: &super::PolyWeights) -> Option<Self> {
        if !(w.n == 4 || w.n == 8) || w.wq.len() > (1 << 16) {
            return None;
        }
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            Some(Self {
                n: w.n,
                wq: w.wq.iter().map(|&x| split_bcast(x)).collect(),
                wp: w.wp.iter().map(|&x| split_bcast(x)).collect(),
                wqu: w.wqu.iter().map(|&x| split_bcast(x)).collect(),
                wpu: w.wpu.iter().map(|&x| split_bcast(x)).collect(),
                sp: w.sp,
                sq: w.sq,
            })
        }
    }
}

/// Two-lane NEON [`super::ImageLeaves::poly_block`] for `level` in `{2, 3}` (`n = 4` or `8`):
/// lane 0 evaluates left children `first + 2*b`, lane 1 evaluates right children `first + 2*b + 1`,
/// tiling chunks of `PAIR_CHUNK` pairs and accumulating one `F_{q^4}` coordinate `k` at a time so
/// only 8 accumulator Q-registers (`sq_k` and `sp_k`) are live in the inner MAC loop.
pub(crate) fn poly_block_neon(keys: &[u32], first: usize, w: &PolyWeightsNeon) -> [Fq4; 4] {
    const PAIR_CHUNK: usize = 8;
    let n = w.n;
    let level = n.trailing_zeros() as usize;
    let pairs = w.wq.len() / n;
    // SAFETY: NEON is mandatory on AArch64; `pairs * 2 * n <= 2^17` stays well below `2^20`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let z = vdupq_n_u64(0);
        let zp = (vdup_n_u32(0), vdup_n_u32(0));
        let mut sq = [[z; 4]; 4];
        let mut sp = [[z; 4]; 4];
        let mut cl_buf = [[[zp; 2]; 8]; PAIR_CHUNK];

        let mut b0 = 0usize;
        while b0 < pairs {
            let cnt = (pairs - b0).min(PAIR_CHUNK);
            for (i, cl_i) in cl_buf[..cnt].iter_mut().enumerate() {
                let ch0 = first + 2 * (b0 + i);
                let k0 = ch0 * n;
                let c = monic_poly2_neon(
                    &keys[k0..k0 + n],
                    &keys[k0 + n..k0 + 2 * n],
                    level,
                    mask32,
                    v_eps,
                );
                for j in 0..n {
                    cl_i[j] = [split32(c[j][0]), split32(c[j][1])];
                }
            }
            for k in 0..4 {
                let mut sq_k = sq[k];
                let mut sp_k = sp[k];
                for (i, cl_i) in cl_buf[..cnt].iter().enumerate() {
                    let base = (b0 + i) * n;
                    mac4_u64x2(&mut sq_k, cl_i[0][0], w.wq[base][k], mask32);
                    mac4_u64x2(&mut sq_k, cl_i[0][1], w.wqu[base][k], mask32);
                    for j in 1..n {
                        let c0 = cl_i[j][0];
                        let c1 = cl_i[j][1];
                        mac4_u64x2(&mut sq_k, c0, w.wq[base + j][k], mask32);
                        mac4_u64x2(&mut sq_k, c1, w.wqu[base + j][k], mask32);
                        mac4_u64x2(&mut sp_k, c0, w.wp[base + j][k], mask32);
                        mac4_u64x2(&mut sp_k, c1, w.wpu[base + j][k], mask32);
                    }
                }
                sq[k] = sq_k;
                sp[k] = sp_k;
            }
            b0 += cnt;
        }
        let vp = fq4x2_add(
            [
                reduce4_u64x2(sp[0], v_eps),
                reduce4_u64x2(sp[1], v_eps),
                reduce4_u64x2(sp[2], v_eps),
                reduce4_u64x2(sp[3], v_eps),
            ],
            bcast_fq4(w.sp),
            v_eps,
        );
        let vq = fq4x2_add(
            [
                reduce4_u64x2(sq[0], v_eps),
                reduce4_u64x2(sq[1], v_eps),
                reduce4_u64x2(sq[2], v_eps),
                reduce4_u64x2(sq[3], v_eps),
            ],
            bcast_fq4(w.sq),
            v_eps,
        );
        let [p0, p1] = store_fq4x2(vp);
        let [q0, q1] = store_fq4x2(vq);
        [p0, p1, q0, q1]
    }
}

/// Two-lane NEON `[sum_b e_b p_L, sum_b e_b p_R, sum_b e_b q_L, sum_b e_b q_R]` over `ch`.
pub(crate) fn block_sums_neon(ch: &[Fraction], eqr: &[Fq4]) -> [Fq4; 4] {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let mut acc_p = NeonFq4KaraProdAcc2::new();
        let mut acc_q = NeonFq4KaraProdAcc2::new();
        for (b, &e) in eqr.iter().enumerate() {
            let ve = bcast_fq4(e);
            let vp = load_fq4x2_pair(&ch[2 * b].numerator, &ch[2 * b + 1].numerator);
            let vq = load_fq4x2_pair(&ch[2 * b].denominator, &ch[2 * b + 1].denominator);
            acc_p.mac2(vp, ve, mask32, v_eps);
            acc_q.mac2(vq, ve, mask32, v_eps);
        }
        let [p0, p1] = store_fq4x2(acc_p.reduce2());
        let [q0, q1] = store_fq4x2(acc_q.reduce2());
        [p0, p1, q0, q1]
    }
}

/// Two GKR sum-check pairs at a time on NEON: accumulates
/// `e * (p_L q_R + q_L (p_R + alpha q_R))` at `t = 0, [1], 2`.
pub(crate) struct GkrSummand2 {
    acc: [NeonFq4KaraProdAcc2; 3],
    alpha: Fq4ConstNeon,
}

impl GkrSummand2 {
    pub(crate) fn new(alpha: Fq4) -> Self {
        Self {
            acc: [
                NeonFq4KaraProdAcc2::new(),
                NeonFq4KaraProdAcc2::new(),
                NeonFq4KaraProdAcc2::new(),
            ],
            alpha: Fq4ConstNeon::new(alpha),
        }
    }

    /// Accumulate one evaluation point `t` (`0`, `1`, or `2`) so only one `[Fq4x2; 4]` vector
    /// (16 Q-registers) is live during the inner Karatsuba multiply-accumulate.
    #[inline(always)]
    unsafe fn add2_one(
        &mut self,
        t: usize,
        ev: Fq4x2,
        v: &[Fq4x2; 4],
        mask32: uint64x2_t,
        v_eps: uint64x2_t,
    ) {
        let aq = fq4x2_mul_const_raw(v[3], &self.alpha, mask32, v_eps);
        let w = fq4x2_add(v[1], aq, v_eps);
        let sum_pq = fq4x2_mul2_sum(v[0], v[3], v[2], w, mask32, v_eps);
        self.acc[t].mac2(ev, sum_pq, mask32, v_eps);
    }

    #[inline]
    pub(crate) fn add2(
        &mut self,
        e: &[Fq4; 2],
        v0: &[[Fq4; 2]; 4],
        v1: &[[Fq4; 2]; 4],
        skip1: bool,
    ) {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            let mask32 = vdupq_n_u64(MASK32);
            let v_eps = vdupq_n_u64(EPSILON);
            let ev = load_fq4x2(e);
            let a: [Fq4x2; 4] = core::array::from_fn(|j| load_fq4x2(&v0[j]));
            self.add2_one(0, ev, &a, mask32, v_eps);
            if !skip1 {
                let b: [Fq4x2; 4] = core::array::from_fn(|j| load_fq4x2(&v1[j]));
                self.add2_one(1, ev, &b, mask32, v_eps);
            }
            let c: [Fq4x2; 4] = core::array::from_fn(|j| {
                let aj = load_fq4x2(&v0[j]);
                let bj = load_fq4x2(&v1[j]);
                fq4x2_sub(fq4x2_add(bj, bj, v_eps), aj, v_eps)
            });
            self.add2_one(2, ev, &c, mask32, v_eps);
        }
    }

    pub(crate) fn take(&mut self) -> [Fq4; 3] {
        core::array::from_fn(|t| core::mem::take(&mut self.acc[t]).reduce_sum())
    }
}

/// Evaluate the GKR cubic round summand over `eq_lo.len()` pairs of `elems[..n_elems]` on NEON.
pub(crate) fn eval_block_neon(
    elems: &[[Fq4; 4]],
    n_elems: usize,
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(n_elems <= elems.len());
    // SAFETY: NEON is mandatory on AArch64; indices bounded by `n_elems` and `pairs_cnt`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let mut kern = GkrSummand2::new(alpha);
        let mut ei = Fq4::ZERO;
        let mut u = 0usize;
        while u + 2 <= pairs_cnt && 2 * (u + 2) <= n_elems {
            let e0 = *eq_lo.get_unchecked(u);
            let e1 = *eq_lo.get_unchecked(u + 1);
            ei = ei.add(e0).add(e1);
            let ev = load_fq4x2_ptr(eq_lo.as_ptr().add(u));
            let p0 = elems.get_unchecked(2 * u).as_ptr();
            let p1 = elems.get_unchecked(2 * u + 1).as_ptr();
            let p2 = elems.get_unchecked(2 * u + 2).as_ptr();
            let p3 = elems.get_unchecked(2 * u + 3).as_ptr();
            let a: [Fq4x2; 4] = core::array::from_fn(|j| load_fq4x2_pair(p0.add(j), p2.add(j)));
            kern.add2_one(0, ev, &a, mask32, v_eps);
            if !skip1 {
                let b: [Fq4x2; 4] = core::array::from_fn(|j| load_fq4x2_pair(p1.add(j), p3.add(j)));
                kern.add2_one(1, ev, &b, mask32, v_eps);
            }
            let c: [Fq4x2; 4] = core::array::from_fn(|j| {
                let aj = load_fq4x2_pair(p0.add(j), p2.add(j));
                let bj = load_fq4x2_pair(p1.add(j), p3.add(j));
                fq4x2_sub(fq4x2_add(bj, bj, v_eps), aj, v_eps)
            });
            kern.add2_one(2, ev, &c, mask32, v_eps);
            u += 2;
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
}

/// Fused single-pass multilinear bind + next-round summand evaluation on NEON for one `SplitEq`
/// `hi`-block (`u_base .. u_base + eq_lo.len()`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gkr_bind_and_eval_block_neon(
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

    let rc = Fq4ConstNeon::new(r);
    // SAFETY: NEON is mandatory on AArch64; slice accesses stay within `n_src` and `dst_block`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let z = [vdupq_n_u64(0); 4];
        let mut kern = GkrSummand2::new(alpha);
        let mut ei = Fq4::ZERO;
        let mut off = 0usize;

        while off + 2 <= pairs_cnt && 4 * (u_base + off + 2) <= n_src {
            let u0 = u_base + off;
            let u1 = u0 + 1;

            let s0_0 = src.get_unchecked(4 * u0).as_ptr();
            let s1_0 = src.get_unchecked(4 * u0 + 1).as_ptr();
            let s2_0 = src.get_unchecked(4 * u0 + 2).as_ptr();
            let s3_0 = src.get_unchecked(4 * u0 + 3).as_ptr();
            let s0_1 = src.get_unchecked(4 * u1).as_ptr();
            let s1_1 = src.get_unchecked(4 * u1 + 1).as_ptr();
            let s2_1 = src.get_unchecked(4 * u1 + 2).as_ptr();
            let s3_1 = src.get_unchecked(4 * u1 + 3).as_ptr();

            let d0_0 = dst_block.get_unchecked_mut(2 * off).as_mut_ptr();
            let d1_0 = dst_block.get_unchecked_mut(2 * off + 1).as_mut_ptr();
            let d0_1 = dst_block.get_unchecked_mut(2 * off + 2).as_mut_ptr();
            let d1_1 = dst_block.get_unchecked_mut(2 * off + 3).as_mut_ptr();

            let e0 = *eq_lo.get_unchecked(off);
            let e1 = *eq_lo.get_unchecked(off + 1);
            ei = ei.add(e0).add(e1);
            let ev = load_fq4x2_ptr(eq_lo.as_ptr().add(off));

            let mut w0 = [z; 4];
            for j in 0..4 {
                let va = load_fq4x2_pair(s0_0.add(j), s0_1.add(j));
                let vb = load_fq4x2_pair(s1_0.add(j), s1_1.add(j));
                let d0 = fq4x2_mul_const_raw(fq4x2_sub(vb, va, v_eps), &rc, mask32, v_eps);
                w0[j] = fq4x2_add(va, d0, v_eps);
                store_fq4x2_pair(d0_0.add(j), d0_1.add(j), w0[j]);
            }
            kern.add2_one(0, ev, &w0, mask32, v_eps);

            let mut w1 = [z; 4];
            for j in 0..4 {
                let vc = load_fq4x2_pair(s2_0.add(j), s2_1.add(j));
                let vd = load_fq4x2_pair(s3_0.add(j), s3_1.add(j));
                let d1 = fq4x2_mul_const_raw(fq4x2_sub(vd, vc, v_eps), &rc, mask32, v_eps);
                w1[j] = fq4x2_add(vc, d1, v_eps);
                store_fq4x2_pair(d1_0.add(j), d1_1.add(j), w1[j]);
            }
            if !skip1 {
                kern.add2_one(1, ev, &w1, mask32, v_eps);
            }
            let c: [Fq4x2; 4] = core::array::from_fn(|j| {
                let w0j = load_fq4x2_pair(d0_0.add(j), d0_1.add(j));
                fq4x2_sub(fq4x2_add(w1[j], w1[j], v_eps), w0j, v_eps)
            });
            kern.add2_one(2, ev, &c, mask32, v_eps);
            off += 2;
        }

        let mut gi = kern.take();
        let fold_one = |k: usize| -> [Fq4; 4] {
            let a = src[2 * k];
            let b = if 2 * k + 1 < n_src { src[2 * k + 1] } else { PAD };
            let mut out = [Fq4::ZERO; 4];
            for off_j in [0usize, 2] {
                let va = load_fq4x2_ptr(a.as_ptr().add(off_j));
                let vb = load_fq4x2_ptr(b.as_ptr().add(off_j));
                let d = fq4x2_mul_const_raw(fq4x2_sub(vb, va, v_eps), &rc, mask32, v_eps);
                store_fq4x2_ptr(out.as_mut_ptr().add(off_j), fq4x2_add(va, d, v_eps));
            }
            out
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
}

/// Fused in-place split-half fold `a[k] = lerp(a[k], b[k], r)` + round summand evaluation on NEON.
pub(crate) fn gkr_fold_two_and_eval_block_neon(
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

    let rc = Fq4ConstNeon::new(r);
    // SAFETY: NEON is mandatory on AArch64; slice accesses stay within `n` and `pairs_cnt`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let z = [vdupq_n_u64(0); 4];
        let mut kern = GkrSummand2::new(alpha);
        let mut ei = Fq4::ZERO;
        let mut off = 0usize;

        while off + 2 <= pairs_cnt && 2 * (off + 2) <= n {
            let pa0 = a.get_unchecked_mut(2 * off).as_mut_ptr();
            let pa1 = a.get_unchecked_mut(2 * off + 1).as_mut_ptr();
            let pa2 = a.get_unchecked_mut(2 * off + 2).as_mut_ptr();
            let pa3 = a.get_unchecked_mut(2 * off + 3).as_mut_ptr();
            let pb0 = b.get_unchecked(2 * off).as_ptr();
            let pb1 = b.get_unchecked(2 * off + 1).as_ptr();
            let pb2 = b.get_unchecked(2 * off + 2).as_ptr();
            let pb3 = b.get_unchecked(2 * off + 3).as_ptr();

            let e0 = *eq_lo.get_unchecked(off);
            let e1 = *eq_lo.get_unchecked(off + 1);
            ei = ei.add(e0).add(e1);
            let ev = load_fq4x2_ptr(eq_lo.as_ptr().add(off));

            let mut w0 = [z; 4];
            for j in 0..4 {
                let va = load_fq4x2_pair(pa0.add(j), pa2.add(j));
                let vb = load_fq4x2_pair(pb0.add(j), pb2.add(j));
                let d0 = fq4x2_mul_const_raw(fq4x2_sub(vb, va, v_eps), &rc, mask32, v_eps);
                w0[j] = fq4x2_add(va, d0, v_eps);
                store_fq4x2_pair(pa0.add(j), pa2.add(j), w0[j]);
            }
            kern.add2_one(0, ev, &w0, mask32, v_eps);

            let mut w1 = [z; 4];
            for j in 0..4 {
                let vc = load_fq4x2_pair(pa1.add(j), pa3.add(j));
                let vd = load_fq4x2_pair(pb1.add(j), pb3.add(j));
                let d1 = fq4x2_mul_const_raw(fq4x2_sub(vd, vc, v_eps), &rc, mask32, v_eps);
                w1[j] = fq4x2_add(vc, d1, v_eps);
                store_fq4x2_pair(pa1.add(j), pa3.add(j), w1[j]);
            }
            if !skip1 {
                kern.add2_one(1, ev, &w1, mask32, v_eps);
            }
            let c: [Fq4x2; 4] = core::array::from_fn(|j| {
                let w0j = load_fq4x2_pair(pa0.add(j), pa2.add(j));
                fq4x2_sub(fq4x2_add(w1[j], w1[j], v_eps), w0j, v_eps)
            });
            kern.add2_one(2, ev, &c, mask32, v_eps);
            off += 2;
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
}

/// GKR multilinear bind on NEON: `out[k] = src[2k] + r (src[2k+1] - src[2k])` per component.
pub(crate) fn gkr_fold_pairs_neon(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let paired = out.len().min(src.len() / 2);
    let rc = Fq4ConstNeon::new(r);
    // SAFETY: NEON is mandatory on AArch64; each `[Fq4; 4]` has two pairs of contiguous `Fq4`s.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        for (k, dst) in out[..paired].iter_mut().enumerate() {
            let p0 = src[2 * k].as_ptr();
            let p1 = src[2 * k + 1].as_ptr();
            let dp = dst.as_mut_ptr();
            for off in [0usize, 2] {
                let va = load_fq4x2_ptr(p0.add(off));
                let vb = load_fq4x2_ptr(p1.add(off));
                let d = fq4x2_mul_const_raw(fq4x2_sub(vb, va, v_eps), &rc, mask32, v_eps);
                store_fq4x2_ptr(dp.add(off), fq4x2_add(va, d, v_eps));
            }
        }
    }
}

/// In-place GKR multilinear bind over split halves on NEON: `a[k] = a[k] + r (b[k] - a[k])`.
pub(crate) fn gkr_fold_two_in_place_neon(a: &mut [[Fq4; 4]], b: &[[Fq4; 4]], r: Fq4) {
    let n = a.len().min(b.len());
    let rc = Fq4ConstNeon::new(r);
    // SAFETY: NEON is mandatory on AArch64; each `[Fq4; 4]` has two pairs of contiguous `Fq4`s.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        for (ak, bk) in a[..n].iter_mut().zip(&b[..n]) {
            let pa = ak.as_mut_ptr();
            let pb = bk.as_ptr();
            for off in [0usize, 2] {
                let va = load_fq4x2_ptr(pa.add(off));
                let vb = load_fq4x2_ptr(pb.add(off));
                let d = fq4x2_mul_const_raw(fq4x2_sub(vb, va, v_eps), &rc, mask32, v_eps);
                store_fq4x2_ptr(pa.add(off), fq4x2_add(va, d, v_eps));
            }
        }
    }
}

/// Round-0 polynomial accumulator for implicit layers at `level` `0` or `1`, two `u` per call.
pub(crate) struct GkrRound0Sums2 {
    n: usize,
    acc: [[[[uint64x2_t; 4]; 4]; 8]; 3],
    sum: [[[uint64x2_t; 4]; 8]; 3],
    pending: usize,
}

const ROUND0_FOLD_NEON: usize = 1 << 16;

impl GkrRound0Sums2 {
    pub(crate) fn new(level: usize) -> Self {
        debug_assert!(level <= 1);
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            let z = vdupq_n_u64(0);
            Self {
                n: 1 << level,
                acc: [[[[z; 4]; 4]; 8]; 3],
                sum: [[[z; 4]; 8]; 3],
                pending: 0,
            }
        }
    }

    #[inline]
    pub(crate) fn add2(&mut self, keys: &[u32], e: &[Fq4], with1: bool) {
        let n = self.n;
        debug_assert!(keys.len() >= 8 * n && e.len() >= 2);
        // SAFETY: NEON is mandatory on AArch64; slice lengths checked above.
        unsafe {
            let mask32 = vdupq_n_u64(MASK32);
            let v_eps = vdupq_n_u64(EPSILON);
            let z = vdupq_n_u64(0);
            let mask24 = vdup_n_u32(KEY_MASK);

            let child = |q: usize| -> [Fq2x2; 2] {
                if n == 1 {
                    let k = vld1_u32([*keys.get_unchecked(q), *keys.get_unchecked(4 + q)].as_ptr());
                    let x = vmovl_u32(vand_u32(k, mask24));
                    let w = vmovl_u32(vshr_n_u32::<VAL_SHIFT>(k));
                    [[sub_fqx2(z, x, v_eps), sub_fqx2(z, w, v_eps)], [z, z]]
                } else {
                    let ka = vld1_u32(
                        [*keys.get_unchecked(2 * q), *keys.get_unchecked(8 + 2 * q)].as_ptr(),
                    );
                    let kb = vld1_u32(
                        [*keys.get_unchecked(2 * q + 1), *keys.get_unchecked(8 + 2 * q + 1)]
                            .as_ptr(),
                    );
                    let xa = vand_u32(ka, mask24);
                    let wa = vshr_n_u32::<VAL_SHIFT>(ka);
                    let xb = vand_u32(kb, mask24);
                    let wb = vshr_n_u32::<VAL_SHIFT>(kb);
                    let sx = vaddl_u32(xa, xb);
                    let sw = vaddl_u32(wa, wb);
                    let ww = vmull_u32(wa, wb);
                    let px = vmlal_u32(vaddq_u64(ww, vshlq_n_u64::<1>(ww)), xa, xb);
                    let pw = vmlal_u32(vmull_u32(xa, wb), xb, wa);
                    [[px, pw], [sub_fqx2(z, sx, v_eps), sub_fqx2(z, sw, v_eps)]]
                }
            };
            let c: [[Fq2x2; 2]; 4] = core::array::from_fn(child);
            let lin2 = |c1: [Fq2x2; 2], c0: [Fq2x2; 2]| -> [Fq2x2; 2] {
                core::array::from_fn(|j| {
                    core::array::from_fn(|p| {
                        sub_fqx2(add_fqx2(c1[j][p], c1[j][p], v_eps), c0[j][p], v_eps)
                    })
                })
            };

            let ev = load_fq4x2(&[e[0], e[1]]);
            let el = [split32(ev[0]), split32(ev[1]), split32(ev[2]), split32(ev[3])];

            for t in 0..3 {
                if t == 1 && !with1 {
                    continue;
                }
                let (l, r) = match t {
                    0 => (c[0], c[1]),
                    1 => (c[2], c[3]),
                    _ => (lin2(c[2], c[0]), lin2(c[3], c[1])),
                };
                let mut prod = [[z; 2]; 4];
                if n == 1 {
                    monic_mul2_fq2::<1>(&l[..1], &r[..1], &mut prod, mask32, v_eps);
                } else {
                    monic_mul2_fq2::<2>(&l, &r, &mut prod, mask32, v_eps);
                }
                for j in 0..(2 * n) {
                    for part in 0..2 {
                        let pv = split32(prod[j][part]);
                        for (k, &ek) in el.iter().enumerate() {
                            mac4_u64x2(&mut self.acc[t][2 * j + part][k], pv, ek, mask32);
                        }
                    }
                }
            }
            self.pending += 1;
            if self.pending == ROUND0_FOLD_NEON {
                self.fold();
            }
        }
    }

    #[inline(never)]
    unsafe fn fold(&mut self) {
        if self.pending == 0 {
            return;
        }
        let v_eps = vdupq_n_u64(EPSILON);
        let z = vdupq_n_u64(0);
        for t in 0..3 {
            for v in 0..(4 * self.n) {
                for k in 0..4 {
                    let r = reduce4_u64x2(self.acc[t][v][k], v_eps);
                    self.sum[t][v][k] = add_fqx2(self.sum[t][v][k], r, v_eps);
                    self.acc[t][v][k] = [z; 4];
                }
            }
        }
        self.pending = 0;
    }

    pub(crate) fn take(&mut self) -> [[[Fq4; 2]; 4]; 3] {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            self.fold();
            let z = vdupq_n_u64(0);
            let mut out = [[[Fq4::ZERO; 2]; 4]; 3];
            for (t, ot) in out.iter_mut().enumerate() {
                for v in 0..(4 * self.n) {
                    let fv = [
                        self.sum[t][v][0],
                        self.sum[t][v][1],
                        self.sum[t][v][2],
                        self.sum[t][v][3],
                    ];
                    let [a, b] = store_fq4x2(fv);
                    ot[v / 2][v % 2] = a + b;
                    self.sum[t][v] = [z; 4];
                }
            }
            out
        }
    }
}

/// Two-lane NEON GKR summand accumulator specialized for unit numerators (`p_L = p_R = 1`):
/// halves `Fq4 x Fq4` multiplications from 4 to 2 per evaluation point `t`.
pub(crate) struct GkrSummandUnit2 {
    acc: [NeonFq4KaraProdAcc2; 3],
    alpha: Fq4,
    inv_alpha: Fq4,
    inv_alpha_vec: Fq4x2,
    e_sum: Fq4,
}

impl GkrSummandUnit2 {
    pub(crate) fn new(alpha: Fq4) -> Self {
        debug_assert!(!alpha.is_zero());
        let inv_alpha = alpha.inv();
        let inv_alpha_vec = bcast_fq4(inv_alpha);
        Self {
            acc: [
                NeonFq4KaraProdAcc2::new(),
                NeonFq4KaraProdAcc2::new(),
                NeonFq4KaraProdAcc2::new(),
            ],
            alpha,
            inv_alpha,
            inv_alpha_vec,
            e_sum: Fq4::ZERO,
        }
    }

    #[inline(always)]
    unsafe fn add2_soa(
        &mut self,
        ev: Fq4x2,
        e_chunk_sum: Fq4,
        q0: &[Fq4x2; 2],
        q1: &[Fq4x2; 2],
        skip1: bool,
        mask32: uint64x2_t,
        v_eps: uint64x2_t,
    ) {
        self.e_sum = self.e_sum.add(e_chunk_sum);
        let a = [
            fq4x2_add(q0[0], self.inv_alpha_vec, v_eps),
            fq4x2_add(q0[1], self.inv_alpha_vec, v_eps),
        ];
        let b = [
            fq4x2_add(q1[0], self.inv_alpha_vec, v_eps),
            fq4x2_add(q1[1], self.inv_alpha_vec, v_eps),
        ];
        let p0 = fq4x2_mul_kara_raw(a[0], a[1], mask32, v_eps);
        self.acc[0].mac2(ev, p0, mask32, v_eps);
        if !skip1 {
            let p1 = fq4x2_mul_kara_raw(b[0], b[1], mask32, v_eps);
            self.acc[1].mac2(ev, p1, mask32, v_eps);
        }
        let c0 = fq4x2_sub(fq4x2_add(b[0], b[0], v_eps), a[0], v_eps);
        let c1 = fq4x2_sub(fq4x2_add(b[1], b[1], v_eps), a[1], v_eps);
        let p2 = fq4x2_mul_kara_raw(c0, c1, mask32, v_eps);
        self.acc[2].mac2(ev, p2, mask32, v_eps);
    }

    #[inline]
    pub(crate) fn add2(
        &mut self,
        e: &[Fq4; 2],
        q0: &[[Fq4; 2]; 2],
        q1: &[[Fq4; 2]; 2],
        skip1: bool,
    ) {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            let mask32 = vdupq_n_u64(MASK32);
            let v_eps = vdupq_n_u64(EPSILON);
            let ev = load_fq4x2(e);
            let a = [load_fq4x2(&q0[0]), load_fq4x2(&q0[1])];
            let b = [load_fq4x2(&q1[0]), load_fq4x2(&q1[1])];
            self.add2_soa(ev, e[0].add(e[1]), &a, &b, skip1, mask32, v_eps);
        }
    }

    pub(crate) fn take(&mut self, skip1: bool) -> [Fq4; 3] {
        let e_tot = core::mem::replace(&mut self.e_sum, Fq4::ZERO);
        let corr = self.inv_alpha * e_tot;
        core::array::from_fn(|t| {
            let s = core::mem::take(&mut self.acc[t]).reduce_sum();
            if t == 1 && skip1 {
                Fq4::ZERO
            } else {
                self.alpha * s - corr
            }
        })
    }
}

/// Evaluate unit-numerator pair-packed `[q_L0, q_R0, q_L1, q_R1]` entries on NEON.
pub(crate) fn eval_unit_pairs_neon(
    pairs_buf: &[[Fq4; 4]],
    eq_lo: &[Fq4],
    alpha: Fq4,
    skip1: bool,
) -> ([Fq4; 3], Fq4) {
    let pairs_cnt = eq_lo.len();
    debug_assert!(pairs_cnt <= pairs_buf.len() && !alpha.is_zero());
    // SAFETY: NEON is mandatory on AArch64; indices bounded by `pairs_cnt`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let mut kern = GkrSummandUnit2::new(alpha);
        let mut ei = Fq4::ZERO;
        let mut u = 0usize;
        while u + 2 <= pairs_cnt {
            let e0 = *eq_lo.get_unchecked(u);
            let e1 = *eq_lo.get_unchecked(u + 1);
            let es = e0.add(e1);
            ei = ei.add(es);
            let ev = load_fq4x2_ptr(eq_lo.as_ptr().add(u));
            let p0 = pairs_buf.get_unchecked(u).as_ptr();
            let p1 = pairs_buf.get_unchecked(u + 1).as_ptr();
            let q0 = [load_fq4x2_pair(p0, p1), load_fq4x2_pair(p0.add(1), p1.add(1))];
            let q1 = [load_fq4x2_pair(p0.add(2), p1.add(2)), load_fq4x2_pair(p0.add(3), p1.add(3))];
            kern.add2_soa(ev, es, &q0, &q1, skip1, mask32, v_eps);
            u += 2;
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
}

/// Fused bind + unit-numerator summand evaluation on pair-packed `[q_L0, q_R0, q_L1, q_R1]` arrays on NEON.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gkr_bind_and_eval_unit_pairs_neon(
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
    let rc = Fq4ConstNeon::new(r);
    // SAFETY: NEON is mandatory on AArch64; slice accesses stay within bounds.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let mut kern = GkrSummandUnit2::new(alpha);
        let mut ei = Fq4::ZERO;
        let mut off = 0usize;
        while off + 2 <= pairs_cnt {
            let u0 = u_base + off;
            let u1 = u0 + 1;
            let s0_0 = src.get_unchecked(2 * u0).as_ptr();
            let s1_0 = src.get_unchecked(2 * u0 + 1).as_ptr();
            let s0_1 = src.get_unchecked(2 * u1).as_ptr();
            let s1_1 = src.get_unchecked(2 * u1 + 1).as_ptr();
            let d0 = dst_block.get_unchecked_mut(off).as_mut_ptr();
            let d1 = dst_block.get_unchecked_mut(off + 1).as_mut_ptr();

            let mut q0 = [[vdupq_n_u64(0); 4]; 2];
            let mut q1 = [[vdupq_n_u64(0); 4]; 2];
            for j in 0..2 {
                let va = load_fq4x2_pair(s0_0.add(j), s0_1.add(j));
                let vb = load_fq4x2_pair(s0_0.add(2 + j), s0_1.add(2 + j));
                let diff0 = fq4x2_mul_const_raw(fq4x2_sub(vb, va, v_eps), &rc, mask32, v_eps);
                q0[j] = fq4x2_add(va, diff0, v_eps);
                store_fq4x2_pair(d0.add(j), d1.add(j), q0[j]);

                let vc = load_fq4x2_pair(s1_0.add(j), s1_1.add(j));
                let vd = load_fq4x2_pair(s1_0.add(2 + j), s1_1.add(2 + j));
                let diff1 = fq4x2_mul_const_raw(fq4x2_sub(vd, vc, v_eps), &rc, mask32, v_eps);
                q1[j] = fq4x2_add(vc, diff1, v_eps);
                store_fq4x2_pair(d0.add(2 + j), d1.add(2 + j), q1[j]);
            }

            let e0 = *eq_lo.get_unchecked(off);
            let e1 = *eq_lo.get_unchecked(off + 1);
            let es = e0.add(e1);
            ei = ei.add(es);
            let ev = load_fq4x2_ptr(eq_lo.as_ptr().add(off));
            kern.add2_soa(ev, es, &q0, &q1, skip1, mask32, v_eps);
            off += 2;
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
}

/// Bind pair-packed unit-numerator entries on NEON.
pub(crate) fn gkr_fold_unit_pairs_neon(src: &[[Fq4; 4]], r: Fq4, out: &mut [[Fq4; 4]]) {
    let pairs = out.len().min(src.len() / 2);
    let rc = Fq4ConstNeon::new(r);
    // SAFETY: NEON is mandatory on AArch64; each `[Fq4; 4]` holds `[q_L0, q_R0, q_L1, q_R1]`.
    unsafe {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        for (u, dst) in out[..pairs].iter_mut().enumerate() {
            let s0 = src[2 * u].as_ptr();
            let s1 = src[2 * u + 1].as_ptr();
            let dp = dst.as_mut_ptr();
            let va0 = load_fq4x2_ptr(s0);
            let vb0 = load_fq4x2_ptr(s0.add(2));
            let d0 = fq4x2_mul_const_raw(fq4x2_sub(vb0, va0, v_eps), &rc, mask32, v_eps);
            store_fq4x2_ptr(dp, fq4x2_add(va0, d0, v_eps));

            let va1 = load_fq4x2_ptr(s1);
            let vb1 = load_fq4x2_ptr(s1.add(2));
            let d1 = fq4x2_mul_const_raw(fq4x2_sub(vb1, va1, v_eps), &rc, mask32, v_eps);
            store_fq4x2_ptr(dp.add(2), fq4x2_add(va1, d1, v_eps));
        }
    }
}
