//! AArch64 NEON + scalar M-pipe hybrid CRT-NTT kernels for the binary inner commitment
//! `t[i][row] = sum_col A[row, col] * b_{col, i}` with `b_{col, i} in {0, 1}^64` given as
//! column-major bitmasks.
//!
//! Layout: chunks are processed in groups of 4, one chunk per 32-bit lane of `int32x4_t`.
//! Within each `CRT2_FLUSH_COLS = 512` column window (`8` panels of `COLB = 64` columns):
//! 1. Matrix entries are expanded once across the 512-column window in pairs of rows (`2 rows x 2
//!    limbs = 4 lanes`), transformed across both primes via the hybrid `V0 + M` radix-8 forward
//!    NTT (`split_2cols_neon` + `ntt4x_pass1_reduce_hybrid` + `ntt4x_pass2_z_hybrid`).
//! 2. Each `(window, group)` worker scans `col_masks` once per 64-column panel, skips all-zero
//!    columns, evaluates layers 0..2 (`First3Bits`) for both primes, runs Pass 2 (layers 3..5 +
//!    shift-add Barrett reduction) jointly across both primes via `ntt4x_pass2_z_hybrid`, and
//!    accumulates into `(group, prime)` `i64` accumulators using 9-stream (`6` NEON + `3` scalar)
//!    and 6-stream (`4` NEON + `2` scalar) hybrid `smlal` + `smaddl` tiles (`3.0` 32x32->64 MACs
//!    per cycle on dual-pipe cores such as Neoverse-N1).
//! 3. Exact integer limb sums are reconstructed via 4-lane inverse NTT + Garner CRT once every
//!    `CRT_COLS = 131_072` columns.

use super::{
    in_order_arm_core, ntt4x_pass1_reduce_hybrid, ntt4x_pass1_reduce_neon_fast,
    ntt4x_pass2_z_hybrid, ntt4x_pass2_z_neon, ntt_fwd_64, split_2cols_neon, Crt2KernelTimings,
    NttTables, Radix8Twiddles, ScalarR8Twiddles, ScratchBuf, ZQuad, C1_POW32, C2_POW32,
    CRT2_FLUSH_COLS, EPSILON_GOLD, HALF_P1, HALF_P2, INV_P1_MOD_P2_C, INV_P1_MOD_P2_HI, M_CRT,
    M_CRT_HALF, P1, P2, T1, T2,
};
use crate::clock::Instant;
use crate::field::{F, P};
use crate::ring::{Rq, D};
use core::arch::aarch64::*;
use core::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Columns per L2-resident panel (`divides CRT2_FLUSH_COLS`).
const COLB: usize = 64;
/// Panels per 512-column reduction window.
const PANELS_PER_WIN: usize = CRT2_FLUSH_COLS / COLB;
/// Anti-aliasing padding (`16 B`) on matrix and `z_panel` slot strides so slot stores distribute
/// across L1D/L2 sets instead of colliding on 4 KiB boundaries.
const A_STRIDE_PAD: usize = 4;
const Z_PANEL_STRIDE: usize = COLB + 1;
/// Chunks per 128-bit NEON vector (`int32x4_t`).
const LANES: usize = 4;
/// Slots across both primes (`0..64` mod `P1`, `64..128` mod `P2`).
const SLOTS: usize = 2 * D;
/// Columns between two exact CRT reconstructions (`CRT_COLS * 2^37 < P1 * P2 / 2`).
pub const CRT_COLS: usize = 131_072;
const CRT_WINS: usize = CRT_COLS / CRT2_FLUSH_COLS;
/// Largest stream count per pure-NEON fallback tile (`in_order_arm_core()`).
const MAX_TILE_NEON: usize = 12;
/// Maximum number of 4-chunk groups processed together per worker batch so each 64-col `A` slot
/// slice (`<= 7.68 KiB`) stays in L1D across the batch while per-worker L2 scratch stays `< 500 KiB`.
const MAX_G_BLK: usize = 16;

const _: () = assert!(CRT2_FLUSH_COLS.is_multiple_of(COLB));
const _: () = assert!(CRT_COLS.is_multiple_of(CRT2_FLUSH_COLS));
const _: () = assert!((CRT_COLS as u128) * (1u128 << 37) < (P1 as u128) * (P2 as u128) / 2);

static ZERO_RQ: Rq = Rq([F::ZERO; D]);

/// Pairing schedule `(neon_prime, neon_subblock, scalar_prime, scalar_subblock, scalar_lane0)`
/// covering all 16 radix-8 sub-blocks across `P1` and `P2` in 10 hybrid (`1` NEON + `2` scalar
/// lanes) calls plus 1 pure-NEON call on `(1, 4)`.
static HYBRID_PAIRS: [(u8, u8, u8, u8, u8); 10] = [
    (0, 0, 0, 6, 0),
    (0, 1, 0, 6, 2),
    (0, 2, 0, 7, 0),
    (0, 3, 0, 7, 2),
    (0, 4, 1, 5, 0),
    (0, 5, 1, 5, 2),
    (1, 0, 1, 6, 0),
    (1, 1, 1, 6, 2),
    (1, 2, 1, 7, 0),
    (1, 3, 1, 7, 2),
];

/// 16-byte-aligned 4-lane `i32` vector (one slot of one column for 4 chunks).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct V4([i32; 4]);

/// 16-byte-aligned 2-lane `i64` accumulator.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct V2([i64; 2]);

struct SyncPtr<T>(*mut T);
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}
// SAFETY: workers access disjoint index ranges separated by pool barriers.
unsafe impl<T> Send for SyncPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SyncPtr<T> {}

/// Lane-wise `a * wc - sqrdmulh(a, whi) * p` matching `mul_twiddle_scalar`.
#[inline(always)]
unsafe fn mul_tw_4x(a: int32x4_t, wc: int32x4_t, whi: int32x4_t, p: int32x4_t) -> int32x4_t {
    let q = vqrdmulhq_s32(a, whi);
    vmlsq_s32(vmulq_s32(a, wc), q, p)
}

/// Lane-wise centered Barrett reduction into `[-t.half, +t.half]`, matching `barrett_center_scalar`.
#[inline(always)]
unsafe fn barrett_center_4x(a: int32x4_t, t: &NttTables) -> int32x4_t {
    let p = vdupq_n_s32(t.p);
    let p_u32 = vreinterpretq_u32_s32(p);
    let half = vdupq_n_s32(t.half);
    let nhalf = vdupq_n_s32(-t.half);
    let q = vqrdmulhq_s32(a, vdupq_n_s32(t.bhi));
    let r = vmlsq_s32(a, q, p);
    let r = vsubq_s32(r, vreinterpretq_s32_u32(vandq_u32(vcgtq_s32(r, half), p_u32)));
    vaddq_s32(r, vreinterpretq_s32_u32(vandq_u32(vcltq_s32(r, nhalf), p_u32)))
}

/// Forward NTT layers from butterfly half `half0` (twiddle index `k0`) down to `1`, followed by
/// centered Barrett reduction (used on in-order cores and unit tests).
#[inline]
unsafe fn ntt_layers_from_4x(x: &mut [int32x4_t; D], t: &NttTables, k0: usize, half0: usize) {
    let p = vdupq_n_s32(t.p);
    let mut k = k0;
    let mut half = half0;
    while half >= 1 {
        let mut start = 0usize;
        while start < D {
            let wc = vdupq_n_s32(t.fwd_w[k]);
            let whi = vdupq_n_s32(t.fwd_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let tr = mul_tw_4x(x[j + half], wc, whi, p);
                x[j] = vaddq_s32(u, tr);
                x[j + half] = vsubq_s32(u, tr);
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    for v in x.iter_mut() {
        *v = barrett_center_4x(*v, t);
    }
}

/// 4-lane forward 64-point NTT with input reduction, matching `ntt_fwd_64(_, t, true)` lane by lane.
#[inline]
unsafe fn ntt_fwd_reduce_4x(x: &mut [int32x4_t; D], t: &NttTables) {
    for v in x.iter_mut() {
        *v = barrett_center_4x(*v, t);
    }
    let p = vdupq_n_s32(t.p);
    let wc = vdupq_n_s32(t.fwd_w[1]);
    let whi = vdupq_n_s32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw_4x(x[j + 32], wc, whi, p);
        x[j] = vaddq_s32(u, tr);
        x[j + 32] = vsubq_s32(u, tr);
    }
    ntt_layers_from_4x(x, t, 2, 16);
}

/// Factored centered coefficients for the first three forward-NTT layers on binary inputs.
#[cfg(test)]
struct First3Bits {
    w1: i32,
    w2: i32,
    w2_w1: i32,
    w3: i32,
    neg_w3_w1: i32,
    odd: [[i32; 4]; 4],
}

#[cfg(test)]
fn build_first3_bits(t: &NttTables) -> First3Bits {
    let p = t.p as i64;
    let mut c = [[0i64; 8]; 8];
    for (q, row) in c.iter_mut().enumerate() {
        row[q] = 1;
    }
    let mut k = 1usize;
    let mut half = 4usize;
    while half >= 1 {
        let mut start = 0usize;
        while start < 8 {
            let w = t.fwd_w[k] as i64;
            k += 1;
            for q in start..start + half {
                for i in 0..8 {
                    let u = c[q][i];
                    let v = (c[q + half][i] * w).rem_euclid(p);
                    c[q][i] = (u + v).rem_euclid(p);
                    c[q + half][i] = (u - v).rem_euclid(p);
                }
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    let center = |v: i64| -> i32 {
        if v > p / 2 {
            (v - p) as i32
        } else {
            v as i32
        }
    };
    let mut odd = [[0i32; 4]; 4];
    for q in 0..4 {
        let r = 2 * q;
        odd[q] = [
            center(c[r][1]),
            center(c[r][3]),
            center(c[r][5]),
            center(c[r][7]),
        ];
    }
    First3Bits {
        w1: center(c[0][4]),
        w2: center(c[0][2]),
        w2_w1: center(c[0][6]),
        w3: center(c[4][2]),
        neg_w3_w1: center(c[4][6]),
        odd,
    }
}

/// Evaluate layers 0..2 (`First3Bits`) on 4-lane binary masks `(lo, hi)` into `dst` (`[ZQuad; D]`)
/// with `|dst[k]| <= 3.5 p + 1 < 4 p`.
#[cfg(test)]
#[inline(always)]
unsafe fn eval_first3_bits_4x(
    lo: uint32x4_t,
    hi: uint32x4_t,
    f3: &First3Bits,
    dst: *mut ZQuad,
) {
    let v_w1 = vdupq_n_s32(f3.w1);
    let v_w2 = vdupq_n_s32(f3.w2);
    let v_w2_w1 = vdupq_n_s32(f3.w2_w1);
    let v_w3 = vdupq_n_s32(f3.w3);
    let v_neg_w3_w1 = vdupq_n_s32(f3.neg_w3_w1);
    let mut lo_s = lo;
    let mut hi_s = hi;
    let out = dst as *mut i32;

    for j in (0..8).rev() {
        let b0 = vreinterpretq_s32_u32(vshrq_n_u32::<31>(vshlq_n_u32::<24>(lo_s)));
        let m1 = vshrq_n_s32::<31>(vshlq_n_s32::<16>(vreinterpretq_s32_u32(lo_s)));
        let m2 = vshrq_n_s32::<31>(vshlq_n_s32::<8>(vreinterpretq_s32_u32(lo_s)));
        let m3 = vshrq_n_s32::<31>(vreinterpretq_s32_u32(lo_s));
        let m4 = vshrq_n_s32::<31>(vshlq_n_s32::<24>(vreinterpretq_s32_u32(hi_s)));
        let m5 = vshrq_n_s32::<31>(vshlq_n_s32::<16>(vreinterpretq_s32_u32(hi_s)));
        let m6 = vshrq_n_s32::<31>(vshlq_n_s32::<8>(vreinterpretq_s32_u32(hi_s)));
        let m7 = vshrq_n_s32::<31>(vreinterpretq_s32_u32(hi_s));

        let t4 = vandq_s32(m4, v_w1);
        let x0 = vaddq_s32(b0, t4);
        let x4 = vsubq_s32(b0, t4);

        let u02 = vaddq_s32(vandq_s32(m2, v_w2), vandq_s32(m6, v_w2_w1));
        let u46 = vaddq_s32(vandq_s32(m2, v_w3), vandq_s32(m6, v_neg_w3_w1));

        let y = [
            vaddq_s32(x0, u02),
            vsubq_s32(x0, u02),
            vaddq_s32(x4, u46),
            vsubq_s32(x4, u46),
        ];

        for q in 0..4 {
            let c = &f3.odd[q];
            let s01 = vaddq_s32(
                vandq_s32(m1, vdupq_n_s32(c[0])),
                vandq_s32(m3, vdupq_n_s32(c[1])),
            );
            let s23 = vaddq_s32(
                vandq_s32(m5, vdupq_n_s32(c[2])),
                vandq_s32(m7, vdupq_n_s32(c[3])),
            );
            let v = vaddq_s32(s01, s23);
            vst1q_s32(out.add((j + 16 * q) * 4), vaddq_s32(y[q], v));
            vst1q_s32(out.add((j + 16 * q + 8) * 4), vsubq_s32(y[q], v));
        }

        if j > 0 {
            lo_s = vshlq_n_u32::<1>(lo_s);
            hi_s = vshlq_n_u32::<1>(hi_s);
        }
    }
}

/// 4-lane forward NTT of binary vectors (`lo` holds bits `0..31`, `hi` holds bits `32..63`).
#[cfg(test)]
#[inline]
unsafe fn ntt_fwd_bits_4x(
    lo: uint32x4_t,
    hi: uint32x4_t,
    x: &mut [int32x4_t; D],
    t: &NttTables,
    f3: &First3Bits,
) {
    eval_first3_bits_4x(lo, hi, f3, x.as_mut_ptr() as *mut ZQuad);
    ntt_layers_from_4x(x, t, 8, 4);
}

/// 4-lane Gentleman-Sande inverse 64-point NTT outputting canonical `[0, t.p)` per lane,
/// matching `ntt_inv_64` lane by lane.
#[inline]
unsafe fn ntt_inv_4x(x: &mut [int32x4_t; D], t: &NttTables) {
    let p = vdupq_n_s32(t.p);
    let p_u32 = vreinterpretq_u32_s32(p);
    let mut half = 1usize;
    let mut k_base = 32usize;
    while half <= 16 {
        let mut k = k_base;
        let mut start = 0usize;
        while start < D {
            let wc = vdupq_n_s32(t.inv_w[k]);
            let whi = vdupq_n_s32(t.inv_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let v = x[j + half];
                x[j] = vaddq_s32(u, v);
                x[j + half] = mul_tw_4x(vsubq_s32(u, v), wc, whi, p);
            }
            start += 2 * half;
        }
        if half == 4 {
            for v in x.iter_mut() {
                *v = barrett_center_4x(*v, t);
            }
        }
        half <<= 1;
        k_base >>= 1;
    }
    let w64 = vdupq_n_s32(t.inv64_w);
    let whi64 = vdupq_n_s32(t.inv64_whi);
    let w0 = vdupq_n_s32(t.inv0_w);
    let whi0 = vdupq_n_s32(t.inv0_whi);
    for j in 0..32 {
        let u = x[j];
        let v = x[j + 32];
        let r0 = mul_tw_4x(vaddq_s32(u, v), w64, whi64, p);
        let r1 = mul_tw_4x(vsubq_s32(u, v), w0, whi0, p);
        x[j] = vaddq_s32(r0, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(r0), p_u32)));
        x[j + 32] = vaddq_s32(r1, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(r1), p_u32)));
    }
}

/// Transform `1` or `2` matrix entries `rows[0..nrows]` (one column) and store limb `limb` of
/// slot `s` at `a_out[s * a_slot_stride + 2 * rr + limb]` for both primes.
///
/// On out-of-order cores (`!in_order`), uses the hybrid `V0 + M` radix-8 Pass 1 + Pass 2 kernels
/// (`split_2cols_neon` + `ntt4x_pass1_reduce_hybrid` + `ntt4x_pass2_z_hybrid`). Note that those
/// kernels leave residues in `(-p, p)` (`|a| < 0.501 p`), which stays strictly within the 512-col
/// `i64` exactness bound (`512 * (0.501 p)^2 < 5.95e18 < i64::MAX`) and is congruent mod `p`.
#[inline(never)]
unsafe fn transform_a_rows_2x(
    rows: &[Rq],
    a_out: *mut i32,
    a_slot_stride: usize,
    in_order: bool,
) {
    let nrows = rows.len();
    debug_assert!((1..=2).contains(&nrows));
    let r0 = &rows[0];
    let r1 = if nrows == 2 { &rows[1] } else { &ZERO_RQ };

    let mut in_vecs = [MaybeUninit::<ZQuad>::uninit(); D];
    let in_ptr = in_vecs.as_mut_ptr() as *mut ZQuad;
    split_2cols_neon(r0, r1, in_ptr);

    if in_order {
        let mut x: [int32x4_t; D] = core::mem::transmute_copy(&in_vecs);
        let mut y = x;
        ntt_fwd_reduce_4x(&mut x, &T1);
        ntt_fwd_reduce_4x(&mut y, &T2);
        if nrows == 2 {
            for s in 0..D {
                vst1q_s32(a_out.add(s * a_slot_stride), x[s]);
                vst1q_s32(a_out.add((D + s) * a_slot_stride), y[s]);
            }
        } else {
            for s in 0..D {
                vst1_s32(a_out.add(s * a_slot_stride), vget_low_s32(x[s]));
                vst1_s32(a_out.add((D + s) * a_slot_stride), vget_low_s32(y[s]));
            }
        }
        return;
    }

    let mut tmp1 = [MaybeUninit::<ZQuad>::uninit(); D];
    let mut tmp2 = [MaybeUninit::<ZQuad>::uninit(); D];
    let in_ro = in_ptr as *const ZQuad;
    let tmp1_ptr = tmp1.as_mut_ptr() as *mut ZQuad;
    let tmp2_ptr = tmp2.as_mut_ptr() as *mut ZQuad;
    let tmp_ptrs = [tmp1_ptr, tmp2_ptr];
    let tw_p1 = [
        &T1.r8_pass1 as *const Radix8Twiddles,
        &T2.r8_pass1 as *const Radix8Twiddles,
    ];
    let tw_p1_sc = [
        &T1.r8_pass1_sc as *const ScalarR8Twiddles,
        &T2.r8_pass1_sc as *const ScalarR8Twiddles,
    ];

    let pairs: &[(u8, u8, u8, u8, u8)] = core::hint::black_box(&HYBRID_PAIRS);
    for &(np, nj, sp, sj, sl0) in pairs {
        let np_u = np as usize;
        let nj_u = nj as usize;
        let sp_u = sp as usize;
        let sj_u = sj as usize;
        let l0 = sl0 as usize;
        ntt4x_pass1_reduce_hybrid(
            in_ro.add(nj_u),
            (*tmp_ptrs.get_unchecked(np_u)).add(nj_u),
            *tw_p1.get_unchecked(np_u),
            (in_ro.add(sj_u) as *const i32).add(l0),
            ((*tmp_ptrs.get_unchecked(sp_u)).add(sj_u) as *mut i32).add(l0),
            *tw_p1_sc.get_unchecked(sp_u),
        );
    }
    ntt4x_pass1_reduce_neon_fast(in_ro.add(4), tmp2_ptr.add(4), &T2.r8_pass1);

    let tw_p2 = [T1.r8_pass2.as_ptr(), T2.r8_pass2.as_ptr()];
    let tw_p2_sc = [T1.r8_pass2_sc.as_ptr(), T2.r8_pass2_sc.as_ptr()];

    if nrows == 2 {
        let st_bytes = a_slot_stride * 4;
        let z_p = [a_out as *mut u8, a_out.add(D * a_slot_stride) as *mut u8];
        for &(np, nb, sp, sb, sl0) in pairs {
            let np_u = np as usize;
            let nb_u = nb as usize;
            let sp_u = sp as usize;
            let sb_u = sb as usize;
            let l0 = sl0 as usize;
            ntt4x_pass2_z_hybrid(
                (*tmp_ptrs.get_unchecked(np_u)).add(nb_u * 8) as *const ZQuad,
                (*z_p.get_unchecked(np_u)).add((nb_u * 8) * st_bytes),
                (*tw_p2.get_unchecked(np_u)).add(nb_u),
                ((*tmp_ptrs.get_unchecked(sp_u)).add(sb_u * 8) as *const i32).add(l0),
                (*z_p.get_unchecked(sp_u)).add((sb_u * 8) * st_bytes + l0 * 4),
                (*tw_p2_sc.get_unchecked(sp_u)).add(sb_u),
                st_bytes,
            );
        }
        ntt4x_pass2_z_neon(
            tmp2_ptr.add(4 * 8) as *const ZQuad,
            z_p[1].add((4 * 8) * st_bytes),
            st_bytes,
            &T2.r8_pass2[4],
        );
    } else {
        let mut tail_out = [MaybeUninit::<ZQuad>::uninit(); SLOTS];
        let base = tail_out.as_mut_ptr() as *mut u8;
        let z_p = [base, base.add(D * 16)];
        for &(np, nb, sp, sb, sl0) in pairs {
            let np_u = np as usize;
            let nb_u = nb as usize;
            let sp_u = sp as usize;
            let sb_u = sb as usize;
            let l0 = sl0 as usize;
            ntt4x_pass2_z_hybrid(
                (*tmp_ptrs.get_unchecked(np_u)).add(nb_u * 8) as *const ZQuad,
                (*z_p.get_unchecked(np_u)).add((nb_u * 8) * 16),
                (*tw_p2.get_unchecked(np_u)).add(nb_u),
                ((*tmp_ptrs.get_unchecked(sp_u)).add(sb_u * 8) as *const i32).add(l0),
                (*z_p.get_unchecked(sp_u)).add((sb_u * 8) * 16 + l0 * 4),
                (*tw_p2_sc.get_unchecked(sp_u)).add(sb_u),
                16,
            );
        }
        ntt4x_pass2_z_neon(
            tmp2_ptr.add(4 * 8) as *const ZQuad,
            z_p[1].add((4 * 8) * 16),
            16,
            &T2.r8_pass2[4],
        );
        let tail_i32 = tail_out.as_ptr() as *const i32;
        for s in 0..D {
            vst1_s32(
                a_out.add(s * a_slot_stride),
                vld1_s32(tail_i32.add(s * 4)),
            );
            vst1_s32(
                a_out.add((D + s) * a_slot_stride),
                vld1_s32(tail_i32.add((D + s) * 4)),
            );
        }
    }
}

/// Precomputed full-64-slot forward NTT table for 8-bit binary chunks (16 blocks of 4 slots).
/// Each 4-slot block occupies `8 * 256 * 16 B = 32 KiB`, staying resident in a 64 KiB L1D cache
/// across all panels and group-batch members.
struct BitsNttLut8 {
    blocks: Box<[[[V4; 256]; 8]; 16]>,
}

#[inline]
fn center_add_mod(a: i32, b: i32, p: i32, half: i32) -> i32 {
    let s = a + b;
    if s > half {
        s - p
    } else if s < -half {
        s + p
    } else {
        s
    }
}

fn build_bits_ntt_lut8(t: &NttTables) -> BitsNttLut8 {
    let mut basis = [[0i32; D]; D];
    for (bit, dst) in basis.iter_mut().enumerate() {
        dst[bit] = 1;
        ntt_fwd_64(dst, t, false);
    }
    let mut blocks = Box::new([[[V4([0; 4]); 256]; 8]; 16]);
    for c in 0..8 {
        for v in 1..256usize {
            let lsb = v.trailing_zeros() as usize;
            let prev = v & (v - 1);
            let b = &basis[8 * c + lsb];
            for sb in 0..16 {
                for sl in 0..4 {
                    blocks[sb][c][v].0[sl] =
                        center_add_mod(blocks[sb][c][prev].0[sl], b[4 * sb + sl], t.p, t.half);
                }
            }
        }
    }
    BitsNttLut8 { blocks }
}

fn bits_ntt_luts() -> &'static [BitsNttLut8; 2] {
    static LUTS: OnceLock<[BitsNttLut8; 2]> = OnceLock::new();
    LUTS.get_or_init(|| [build_bits_ntt_lut8(&T1), build_bits_ntt_lut8(&T2)])
}

/// Evaluate 4 NTT slots `[4 * sb .. 4 * sb + 4]` for `nnz` (`<= COLB`) compacted 4-chunk binary
/// columns via the 8-bit chunk LUT and 2-instruction unclamped NEON Barrett reduction (`|s| <= 4 p`,
/// `|z| < 0.5001 p`), transposing into `z_sb[s_local * Z_PANEL_STRIDE + k]`.
#[inline]
unsafe fn transform_bits_4slots_lut(
    masks_panel: *const [u64; LANES],
    nnz: usize,
    lut_sb: &[[V4; 256]; 8],
    v_bhi: int32x4_t,
    v_p: int32x4_t,
    z_sb: *mut V4,
) {
    let zero = vdupq_n_s32(0);
    for k in 0..nnz {
        let masks = *masks_panel.add(k);
        let mut r = [zero; LANES];
        for (l, dst) in r.iter_mut().enumerate() {
            let m = masks[l];
            if m == 0 {
                continue;
            }
            let b0 = (m & 0xFF) as usize;
            let b1 = ((m >> 8) & 0xFF) as usize;
            let b2 = ((m >> 16) & 0xFF) as usize;
            let b3 = ((m >> 24) & 0xFF) as usize;
            let b4 = ((m >> 32) & 0xFF) as usize;
            let b5 = ((m >> 40) & 0xFF) as usize;
            let b6 = ((m >> 48) & 0xFF) as usize;
            let b7 = (m >> 56) as usize;
            let s01 = vaddq_s32(
                vld1q_s32(lut_sb[0].get_unchecked(b0).0.as_ptr()),
                vld1q_s32(lut_sb[1].get_unchecked(b1).0.as_ptr()),
            );
            let s23 = vaddq_s32(
                vld1q_s32(lut_sb[2].get_unchecked(b2).0.as_ptr()),
                vld1q_s32(lut_sb[3].get_unchecked(b3).0.as_ptr()),
            );
            let s45 = vaddq_s32(
                vld1q_s32(lut_sb[4].get_unchecked(b4).0.as_ptr()),
                vld1q_s32(lut_sb[5].get_unchecked(b5).0.as_ptr()),
            );
            let s67 = vaddq_s32(
                vld1q_s32(lut_sb[6].get_unchecked(b6).0.as_ptr()),
                vld1q_s32(lut_sb[7].get_unchecked(b7).0.as_ptr()),
            );
            let s = vaddq_s32(vaddq_s32(s01, s23), vaddq_s32(s45, s67));
            let q = vqrdmulhq_s32(s, v_bhi);
            *dst = vmlsq_s32(s, q, v_p);
        }
        let t0 = vtrn1q_s32(r[0], r[1]);
        let t1 = vtrn2q_s32(r[0], r[1]);
        let t2 = vtrn1q_s32(r[2], r[3]);
        let t3 = vtrn2q_s32(r[2], r[3]);
        let z0 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let z1 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        let z2 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let z3 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        vst1q_s32(z_sb.add(k) as *mut i32, z0);
        vst1q_s32(z_sb.add(Z_PANEL_STRIDE + k) as *mut i32, z1);
        vst1q_s32(z_sb.add(2 * Z_PANEL_STRIDE + k) as *mut i32, z2);
        vst1q_s32(z_sb.add(3 * Z_PANEL_STRIDE + k) as *mut i32, z3);
    }
}

/// Scan `n_cols` (`<= COLB`) binary witness columns once for up to 4 chunks, skipping all-zero
/// columns, running `First3Bits` + Pass 2 jointly across both primes into `z_p1` and `z_p2`
/// (`slot * Z_PANEL_STRIDE + k`), and writing `col_byte_off[k] = col * a_stride_bytes`.
#[cfg(test)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_bits_z_panel_dual(
    masks: *const u64,
    r: usize,
    nch: usize,
    n_cols: usize,
    f3: &[First3Bits; 2],
    z_p1: *mut V4,
    z_p2: *mut V4,
    a_stride_bytes: usize,
    col_byte_off: &mut [u32; COLB],
    in_order: bool,
) -> usize {
    let mut tmp1 = [MaybeUninit::<ZQuad>::uninit(); D];
    let mut tmp2 = [MaybeUninit::<ZQuad>::uninit(); D];
    let tmp1_ptr = tmp1.as_mut_ptr() as *mut ZQuad;
    let tmp2_ptr = tmp2.as_mut_ptr() as *mut ZQuad;
    let tmp_ptrs = [tmp1_ptr, tmp2_ptr];
    let tw_p2 = [T1.r8_pass2.as_ptr(), T2.r8_pass2.as_ptr()];
    let tw_p2_sc = [T1.r8_pass2_sc.as_ptr(), T2.r8_pass2_sc.as_ptr()];
    let st_bytes = Z_PANEL_STRIDE * 16;
    let pairs: &[(u8, u8, u8, u8, u8)] = core::hint::black_box(&HYBRID_PAIRS);

    let mut nnz = 0usize;
    for col in 0..n_cols {
        let base = masks.add(col * r);
        let (q0, q1) = if nch == LANES {
            (vld1q_u64(base), vld1q_u64(base.add(2)))
        } else {
            let mut tmp = [0u64; LANES];
            core::ptr::copy_nonoverlapping(base, tmp.as_mut_ptr(), nch);
            (vld1q_u64(tmp.as_ptr()), vld1q_u64(tmp.as_ptr().add(2)))
        };
        let any = vorrq_u64(q0, q1);
        if vmaxvq_u32(vreinterpretq_u32_u64(any)) == 0 {
            continue;
        }
        let lo = vuzp1q_u32(vreinterpretq_u32_u64(q0), vreinterpretq_u32_u64(q1));
        let hi = vuzp2q_u32(vreinterpretq_u32_u64(q0), vreinterpretq_u32_u64(q1));

        eval_first3_bits_4x(lo, hi, &f3[0], tmp1_ptr);
        eval_first3_bits_4x(lo, hi, &f3[1], tmp2_ptr);

        if in_order {
            let x1 = &mut *(tmp1_ptr as *mut [int32x4_t; D]);
            let x2 = &mut *(tmp2_ptr as *mut [int32x4_t; D]);
            ntt_layers_from_4x(x1, &T1, 8, 4);
            ntt_layers_from_4x(x2, &T2, 8, 4);
            for s in 0..D {
                vst1q_s32(z_p1.add(s * Z_PANEL_STRIDE + nnz) as *mut i32, x1[s]);
                vst1q_s32(z_p2.add(s * Z_PANEL_STRIDE + nnz) as *mut i32, x2[s]);
            }
        } else {
            let z_p = [z_p1.add(nnz) as *mut u8, z_p2.add(nnz) as *mut u8];
            for &(np, nb, sp, sb, sl0) in pairs {
                let np_u = np as usize;
                let nb_u = nb as usize;
                let sp_u = sp as usize;
                let sb_u = sb as usize;
                let l0 = sl0 as usize;
                ntt4x_pass2_z_hybrid(
                    (*tmp_ptrs.get_unchecked(np_u)).add(nb_u * 8) as *const ZQuad,
                    (*z_p.get_unchecked(np_u)).add((nb_u * 8) * st_bytes),
                    (*tw_p2.get_unchecked(np_u)).add(nb_u),
                    ((*tmp_ptrs.get_unchecked(sp_u)).add(sb_u * 8) as *const i32).add(l0),
                    (*z_p.get_unchecked(sp_u)).add((sb_u * 8) * st_bytes + l0 * 4),
                    (*tw_p2_sc.get_unchecked(sp_u)).add(sb_u),
                    st_bytes,
                );
            }
            ntt4x_pass2_z_neon(
                tmp2_ptr.add(4 * 8) as *const ZQuad,
                z_p[1].add((4 * 8) * st_bytes),
                st_bytes,
                &T2.r8_pass2[4],
            );
        }

        col_byte_off[nnz] = (col * a_stride_bytes) as u32;
        nnz += 1;
    }
    nnz
}

/// Two-fold congruence reduction of 2 `i64` accumulators modulo `P1` (`C1_POW32`) or `P2`
/// (`C2_POW32`), shrinking any `|v| < 2^63` to `|result| < 6.7e9 < 32 p`.
#[inline(always)]
unsafe fn reduce_i64_neon(v: int64x2_t, cv: int32x2_t) -> int64x2_t {
    let vh = vmovn_s64(vshrq_n_s64::<32>(v));
    let vl = vmovn_u64(vreinterpretq_u64_s64(v));
    let t = vreinterpretq_s64_u64(vaddw_u32(vreinterpretq_u64_s64(vmull_s32(vh, cv)), vl));
    let th = vmovn_s64(vshrq_n_s64::<32>(t));
    let tl = vmovn_u64(vreinterpretq_u64_s64(t));
    vreinterpretq_s64_u64(vaddw_u32(vreinterpretq_u64_s64(vmull_s32(th, cv)), tl))
}

/// Hybrid `V0 + M` 9-stream (`6` NEON streams in `q16..q27` + `3` scalar streams in 12 GPRs)
/// 4-chunk sparse MAC kernel (`36` 32x32->64 MACs in `12` V0 / `12` M cycles = `3.0` MACs/cycle).
#[inline(always)]
unsafe fn mac_tile9_sparse_hybrid(
    z: *const V4,
    a: *const i32,
    col_byte_off: &[u32],
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    let nnz = col_byte_off.len();
    debug_assert!(nnz > 0);
    if zero_first {
        let z0 = vdupq_n_s64(0);
        for idx in 0..18 {
            vst1q_s64(acc.add(idx) as *mut i64, z0);
        }
    }

    let zp = z as *const u8;
    let offp = col_byte_off.as_ptr();
    let abase = a as *const u8;
    let accp = acc as *mut u8;

    core::arch::asm!(
        "ldp q16, q22, [{accp}]",
        "ldp q17, q23, [{accp}, #32]",
        "ldp q18, q24, [{accp}, #64]",
        "ldp q19, q25, [{accp}, #96]",
        "ldp q20, q26, [{accp}, #128]",
        "ldp q21, q27, [{accp}, #160]",
        "ldp {c00}, {c01}, [{accp}, #192]",
        "ldp {c02}, {c03}, [{accp}, #208]",
        "ldp {c10}, {c11}, [{accp}, #224]",
        "ldp {c12}, {c13}, [{accp}, #240]",
        "ldp {c20}, {c21}, [{accp}, #256]",
        "ldp {c22}, {c23}, [{accp}, #272]",
        "2:",
        "ldr    {ap:w}, [{offp}], #4",
        "ldr    q0, [{zp}], #16",
        "add    {ap}, {abase}, {ap}",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-16]",
        "ldp    q1, q2, [{ap}]",
        "ldp    {a6:w}, {a7:w}, [{ap}, #24]",
        "smlal  v16.2d, v0.2s, v1.s[0]",
        "smaddl {c00}, {z0:w}, {a6:w}, {c00}",
        "smlal2 v22.2d, v0.4s, v1.s[0]",
        "smaddl {c01}, {z1:w}, {a6:w}, {c01}",
        "smlal  v17.2d, v0.2s, v1.s[1]",
        "smaddl {c10}, {z0:w}, {a7:w}, {c10}",
        "smlal2 v23.2d, v0.4s, v1.s[1]",
        "smaddl {c11}, {z1:w}, {a7:w}, {c11}",
        "ldr    {a6:w}, [{ap}, #32]",
        "smlal  v18.2d, v0.2s, v1.s[2]",
        "smaddl {c20}, {z0:w}, {a6:w}, {c20}",
        "smlal2 v24.2d, v0.4s, v1.s[2]",
        "smaddl {c21}, {z1:w}, {a6:w}, {c21}",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-8]",
        "ldr    {a7:w}, [{ap}, #24]",
        "smlal  v19.2d, v0.2s, v1.s[3]",
        "smaddl {c02}, {z0:w}, {a7:w}, {c02}",
        "smlal2 v25.2d, v0.4s, v1.s[3]",
        "smaddl {c03}, {z1:w}, {a7:w}, {c03}",
        "ldr    {a7:w}, [{ap}, #28]",
        "smlal  v20.2d, v0.2s, v2.s[0]",
        "smaddl {c12}, {z0:w}, {a7:w}, {c12}",
        "smlal2 v26.2d, v0.4s, v2.s[0]",
        "smaddl {c13}, {z1:w}, {a7:w}, {c13}",
        "smlal  v21.2d, v0.2s, v2.s[1]",
        "smaddl {c22}, {z0:w}, {a6:w}, {c22}",
        "smlal2 v27.2d, v0.4s, v2.s[1]",
        "smaddl {c23}, {z1:w}, {a6:w}, {c23}",
        "subs   {cnt}, {cnt}, #1",
        "b.ne   2b",
        "stp q16, q22, [{accp}]",
        "stp q17, q23, [{accp}, #32]",
        "stp q18, q24, [{accp}, #64]",
        "stp q19, q25, [{accp}, #96]",
        "stp q20, q26, [{accp}, #128]",
        "stp q21, q27, [{accp}, #160]",
        "stp {c00}, {c01}, [{accp}, #192]",
        "stp {c02}, {c03}, [{accp}, #208]",
        "stp {c10}, {c11}, [{accp}, #224]",
        "stp {c12}, {c13}, [{accp}, #240]",
        "stp {c20}, {c21}, [{accp}, #256]",
        "stp {c22}, {c23}, [{accp}, #272]",
        zp = inout(reg) zp => _,
        offp = inout(reg) offp => _,
        cnt = inout(reg) nnz => _,
        abase = in(reg) abase,
        accp = in(reg) accp,
        ap = out(reg) _,
        z0 = out(reg) _,
        z1 = out(reg) _,
        a6 = out(reg) _,
        a7 = out(reg) _,
        c00 = out(reg) _, c01 = out(reg) _, c02 = out(reg) _, c03 = out(reg) _,
        c10 = out(reg) _, c11 = out(reg) _, c12 = out(reg) _, c13 = out(reg) _,
        c20 = out(reg) _, c21 = out(reg) _, c22 = out(reg) _, c23 = out(reg) _,
        out("v0") _, out("v1") _, out("v2") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
        out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
        options(nostack),
    );

    if let Some(c_pow32) = reduce_c {
        let cv = vdup_n_s32(c_pow32);
        for idx in 0..18 {
            let v = vld1q_s64(acc.add(idx) as *const i64);
            vst1q_s64(acc.add(idx) as *mut i64, reduce_i64_neon(v, cv));
        }
    }
}

/// Hybrid `V0 + M` 6-stream (`4` NEON streams in `q16..q19, q22..q25` + `2` scalar streams in
/// 8 GPRs) 4-chunk sparse MAC kernel (`24` 32x32->64 MACs in `8` V0 / `8` M cycles = `3.0` MACs/cycle).
#[inline(always)]
unsafe fn mac_tile6_sparse_hybrid(
    z: *const V4,
    a: *const i32,
    col_byte_off: &[u32],
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    let nnz = col_byte_off.len();
    debug_assert!(nnz > 0);
    if zero_first {
        let z0 = vdupq_n_s64(0);
        for idx in 0..12 {
            vst1q_s64(acc.add(idx) as *mut i64, z0);
        }
    }

    let zp = z as *const u8;
    let offp = col_byte_off.as_ptr();
    let abase = a as *const u8;
    let accp = acc as *mut u8;

    core::arch::asm!(
        "ldp q16, q22, [{accp}]",
        "ldp q17, q23, [{accp}, #32]",
        "ldp q18, q24, [{accp}, #64]",
        "ldp q19, q25, [{accp}, #96]",
        "ldp {c00}, {c01}, [{accp}, #128]",
        "ldp {c02}, {c03}, [{accp}, #144]",
        "ldp {c10}, {c11}, [{accp}, #160]",
        "ldp {c12}, {c13}, [{accp}, #176]",
        "2:",
        "ldr    {ap:w}, [{offp}], #4",
        "ldr    q0, [{zp}], #16",
        "add    {ap}, {abase}, {ap}",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-16]",
        "ldr    q1, [{ap}]",
        "ldp    {a4:w}, {a5:w}, [{ap}, #16]",
        "smlal  v16.2d, v0.2s, v1.s[0]",
        "smaddl {c00}, {z0:w}, {a4:w}, {c00}",
        "smlal2 v22.2d, v0.4s, v1.s[0]",
        "smaddl {c01}, {z1:w}, {a4:w}, {c01}",
        "smlal  v17.2d, v0.2s, v1.s[1]",
        "smaddl {c10}, {z0:w}, {a5:w}, {c10}",
        "smlal2 v23.2d, v0.4s, v1.s[1]",
        "smaddl {c11}, {z1:w}, {a5:w}, {c11}",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-8]",
        "smlal  v18.2d, v0.2s, v1.s[2]",
        "smaddl {c02}, {z0:w}, {a4:w}, {c02}",
        "smlal2 v24.2d, v0.4s, v1.s[2]",
        "smaddl {c03}, {z1:w}, {a4:w}, {c03}",
        "smlal  v19.2d, v0.2s, v1.s[3]",
        "smaddl {c12}, {z0:w}, {a5:w}, {c12}",
        "smlal2 v25.2d, v0.4s, v1.s[3]",
        "smaddl {c13}, {z1:w}, {a5:w}, {c13}",
        "subs   {cnt}, {cnt}, #1",
        "b.ne   2b",
        "stp q16, q22, [{accp}]",
        "stp q17, q23, [{accp}, #32]",
        "stp q18, q24, [{accp}, #64]",
        "stp q19, q25, [{accp}, #96]",
        "stp {c00}, {c01}, [{accp}, #128]",
        "stp {c02}, {c03}, [{accp}, #144]",
        "stp {c10}, {c11}, [{accp}, #160]",
        "stp {c12}, {c13}, [{accp}, #176]",
        zp = inout(reg) zp => _,
        offp = inout(reg) offp => _,
        cnt = inout(reg) nnz => _,
        abase = in(reg) abase,
        accp = in(reg) accp,
        ap = out(reg) _,
        z0 = out(reg) _,
        z1 = out(reg) _,
        a4 = out(reg) _,
        a5 = out(reg) _,
        c00 = out(reg) _, c01 = out(reg) _, c02 = out(reg) _, c03 = out(reg) _,
        c10 = out(reg) _, c11 = out(reg) _, c12 = out(reg) _, c13 = out(reg) _,
        out("v0") _, out("v1") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v22") _, out("v23") _, out("v24") _, out("v25") _,
        options(nostack),
    );

    if let Some(c_pow32) = reduce_c {
        let cv = vdup_n_s32(c_pow32);
        for idx in 0..12 {
            let v = vld1q_s64(acc.add(idx) as *const i64);
            vst1q_s64(acc.add(idx) as *mut i64, reduce_i64_neon(v, cv));
        }
    }
}

/// Pure-NEON sparse MAC tile used on in-order cores and `1..=5` ragged stream tails.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_sparse_neon<const R: usize>(
    z: *const V4,
    a: *const i32,
    col_byte_off: &[u32],
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    let mut alo = [vdupq_n_s64(0); R];
    let mut ahi = [vdupq_n_s64(0); R];
    if !zero_first {
        for j in 0..R {
            alo[j] = vld1q_s64(acc.add(2 * j) as *const i64);
            ahi[j] = vld1q_s64(acc.add(2 * j + 1) as *const i64);
        }
    }
    let abase = a as *const u8;
    let quads = R / 4;
    for (k, &off_b) in col_byte_off.iter().enumerate() {
        let zv = vld1q_s32(z.add(k) as *const i32);
        let z_lo = vget_low_s32(zv);
        let ap = abase.add(off_b as usize) as *const i32;
        for q in 0..quads {
            let b = 4 * q;
            let av = vld1q_s32(ap.add(b));
            alo[b] = vmlal_laneq_s32::<0>(alo[b], z_lo, av);
            ahi[b] = vmlal_high_laneq_s32::<0>(ahi[b], zv, av);
            alo[b + 1] = vmlal_laneq_s32::<1>(alo[b + 1], z_lo, av);
            ahi[b + 1] = vmlal_high_laneq_s32::<1>(ahi[b + 1], zv, av);
            alo[b + 2] = vmlal_laneq_s32::<2>(alo[b + 2], z_lo, av);
            ahi[b + 2] = vmlal_high_laneq_s32::<2>(ahi[b + 2], zv, av);
            alo[b + 3] = vmlal_laneq_s32::<3>(alo[b + 3], z_lo, av);
            ahi[b + 3] = vmlal_high_laneq_s32::<3>(ahi[b + 3], zv, av);
        }
        for j in (4 * quads)..R {
            let s = *ap.add(j);
            alo[j] = vmlal_n_s32(alo[j], z_lo, s);
            ahi[j] = vmlal_high_n_s32(ahi[j], zv, s);
        }
    }
    if let Some(c_pow32) = reduce_c {
        let cv = vdup_n_s32(c_pow32);
        for j in 0..R {
            vst1q_s64(acc.add(2 * j) as *mut i64, reduce_i64_neon(alo[j], cv));
            vst1q_s64(acc.add(2 * j + 1) as *mut i64, reduce_i64_neon(ahi[j], cv));
        }
    } else {
        for j in 0..R {
            vst1q_s64(acc.add(2 * j) as *mut i64, alo[j]);
            vst1q_s64(acc.add(2 * j + 1) as *mut i64, ahi[j]);
        }
    }
}

/// Hybrid `V0 + M` 9-stream dense MAC kernel (sequential `a` stride, no indirect column table).
#[inline(always)]
unsafe fn mac_tile9_dense_hybrid(
    z: *const V4,
    a: *const i32,
    a_stride_bytes: usize,
    n_cols: usize,
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    debug_assert!(n_cols > 0);
    if zero_first {
        let z0 = vdupq_n_s64(0);
        for idx in 0..18 {
            vst1q_s64(acc.add(idx) as *mut i64, z0);
        }
    }

    let zp = z as *const u8;
    let ap = a as *const u8;
    let accp = acc as *mut u8;

    core::arch::asm!(
        "ldp q16, q22, [{accp}]",
        "ldp q17, q23, [{accp}, #32]",
        "ldp q18, q24, [{accp}, #64]",
        "ldp q19, q25, [{accp}, #96]",
        "ldp q20, q26, [{accp}, #128]",
        "ldp q21, q27, [{accp}, #160]",
        "ldp {c00}, {c01}, [{accp}, #192]",
        "ldp {c02}, {c03}, [{accp}, #208]",
        "ldp {c10}, {c11}, [{accp}, #224]",
        "ldp {c12}, {c13}, [{accp}, #240]",
        "ldp {c20}, {c21}, [{accp}, #256]",
        "ldp {c22}, {c23}, [{accp}, #272]",
        "2:",
        "ldr    q0, [{zp}], #16",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-16]",
        "ldp    q1, q2, [{ap}]",
        "ldp    {a6:w}, {a7:w}, [{ap}, #24]",
        "smlal  v16.2d, v0.2s, v1.s[0]",
        "smaddl {c00}, {z0:w}, {a6:w}, {c00}",
        "smlal2 v22.2d, v0.4s, v1.s[0]",
        "smaddl {c01}, {z1:w}, {a6:w}, {c01}",
        "smlal  v17.2d, v0.2s, v1.s[1]",
        "smaddl {c10}, {z0:w}, {a7:w}, {c10}",
        "smlal2 v23.2d, v0.4s, v1.s[1]",
        "smaddl {c11}, {z1:w}, {a7:w}, {c11}",
        "ldr    {a6:w}, [{ap}, #32]",
        "smlal  v18.2d, v0.2s, v1.s[2]",
        "smaddl {c20}, {z0:w}, {a6:w}, {c20}",
        "smlal2 v24.2d, v0.4s, v1.s[2]",
        "smaddl {c21}, {z1:w}, {a6:w}, {c21}",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-8]",
        "ldr    {a7:w}, [{ap}, #24]",
        "smlal  v19.2d, v0.2s, v1.s[3]",
        "smaddl {c02}, {z0:w}, {a7:w}, {c02}",
        "smlal2 v25.2d, v0.4s, v1.s[3]",
        "smaddl {c03}, {z1:w}, {a7:w}, {c03}",
        "ldr    {a7:w}, [{ap}, #28]",
        "add    {ap}, {ap}, {stride}",
        "smlal  v20.2d, v0.2s, v2.s[0]",
        "smaddl {c12}, {z0:w}, {a7:w}, {c12}",
        "smlal2 v26.2d, v0.4s, v2.s[0]",
        "smaddl {c13}, {z1:w}, {a7:w}, {c13}",
        "smlal  v21.2d, v0.2s, v2.s[1]",
        "smaddl {c22}, {z0:w}, {a6:w}, {c22}",
        "smlal2 v27.2d, v0.4s, v2.s[1]",
        "smaddl {c23}, {z1:w}, {a6:w}, {c23}",
        "subs   {cnt}, {cnt}, #1",
        "b.ne   2b",
        "stp q16, q22, [{accp}]",
        "stp q17, q23, [{accp}, #32]",
        "stp q18, q24, [{accp}, #64]",
        "stp q19, q25, [{accp}, #96]",
        "stp q20, q26, [{accp}, #128]",
        "stp q21, q27, [{accp}, #160]",
        "stp {c00}, {c01}, [{accp}, #192]",
        "stp {c02}, {c03}, [{accp}, #208]",
        "stp {c10}, {c11}, [{accp}, #224]",
        "stp {c12}, {c13}, [{accp}, #240]",
        "stp {c20}, {c21}, [{accp}, #256]",
        "stp {c22}, {c23}, [{accp}, #272]",
        zp = inout(reg) zp => _,
        ap = inout(reg) ap => _,
        cnt = inout(reg) n_cols => _,
        stride = in(reg) a_stride_bytes,
        accp = in(reg) accp,
        z0 = out(reg) _,
        z1 = out(reg) _,
        a6 = out(reg) _,
        a7 = out(reg) _,
        c00 = out(reg) _, c01 = out(reg) _, c02 = out(reg) _, c03 = out(reg) _,
        c10 = out(reg) _, c11 = out(reg) _, c12 = out(reg) _, c13 = out(reg) _,
        c20 = out(reg) _, c21 = out(reg) _, c22 = out(reg) _, c23 = out(reg) _,
        out("v0") _, out("v1") _, out("v2") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
        out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
        options(nostack),
    );

    if let Some(c_pow32) = reduce_c {
        let cv = vdup_n_s32(c_pow32);
        for idx in 0..18 {
            let v = vld1q_s64(acc.add(idx) as *const i64);
            vst1q_s64(acc.add(idx) as *mut i64, reduce_i64_neon(v, cv));
        }
    }
}

/// Hybrid `V0 + M` 6-stream dense MAC kernel (sequential `a` stride, no indirect column table).
#[inline(always)]
unsafe fn mac_tile6_dense_hybrid(
    z: *const V4,
    a: *const i32,
    a_stride_bytes: usize,
    n_cols: usize,
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    debug_assert!(n_cols > 0);
    if zero_first {
        let z0 = vdupq_n_s64(0);
        for idx in 0..12 {
            vst1q_s64(acc.add(idx) as *mut i64, z0);
        }
    }

    let zp = z as *const u8;
    let ap = a as *const u8;
    let accp = acc as *mut u8;

    core::arch::asm!(
        "ldp q16, q22, [{accp}]",
        "ldp q17, q23, [{accp}, #32]",
        "ldp q18, q24, [{accp}, #64]",
        "ldp q19, q25, [{accp}, #96]",
        "ldp {c00}, {c01}, [{accp}, #128]",
        "ldp {c02}, {c03}, [{accp}, #144]",
        "ldp {c10}, {c11}, [{accp}, #160]",
        "ldp {c12}, {c13}, [{accp}, #176]",
        "2:",
        "ldr    q0, [{zp}], #16",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-16]",
        "ldr    q1, [{ap}]",
        "ldp    {a4:w}, {a5:w}, [{ap}, #16]",
        "add    {ap}, {ap}, {stride}",
        "smlal  v16.2d, v0.2s, v1.s[0]",
        "smaddl {c00}, {z0:w}, {a4:w}, {c00}",
        "smlal2 v22.2d, v0.4s, v1.s[0]",
        "smaddl {c01}, {z1:w}, {a4:w}, {c01}",
        "smlal  v17.2d, v0.2s, v1.s[1]",
        "smaddl {c10}, {z0:w}, {a5:w}, {c10}",
        "smlal2 v23.2d, v0.4s, v1.s[1]",
        "smaddl {c11}, {z1:w}, {a5:w}, {c11}",
        "ldp    {z0:w}, {z1:w}, [{zp}, #-8]",
        "smlal  v18.2d, v0.2s, v1.s[2]",
        "smaddl {c02}, {z0:w}, {a4:w}, {c02}",
        "smlal2 v24.2d, v0.4s, v1.s[2]",
        "smaddl {c03}, {z1:w}, {a4:w}, {c03}",
        "smlal  v19.2d, v0.2s, v1.s[3]",
        "smaddl {c12}, {z0:w}, {a5:w}, {c12}",
        "smlal2 v25.2d, v0.4s, v1.s[3]",
        "smaddl {c13}, {z1:w}, {a5:w}, {c13}",
        "subs   {cnt}, {cnt}, #1",
        "b.ne   2b",
        "stp q16, q22, [{accp}]",
        "stp q17, q23, [{accp}, #32]",
        "stp q18, q24, [{accp}, #64]",
        "stp q19, q25, [{accp}, #96]",
        "stp {c00}, {c01}, [{accp}, #128]",
        "stp {c02}, {c03}, [{accp}, #144]",
        "stp {c10}, {c11}, [{accp}, #160]",
        "stp {c12}, {c13}, [{accp}, #176]",
        zp = inout(reg) zp => _,
        ap = inout(reg) ap => _,
        cnt = inout(reg) n_cols => _,
        stride = in(reg) a_stride_bytes,
        accp = in(reg) accp,
        z0 = out(reg) _,
        z1 = out(reg) _,
        a4 = out(reg) _,
        a5 = out(reg) _,
        c00 = out(reg) _, c01 = out(reg) _, c02 = out(reg) _, c03 = out(reg) _,
        c10 = out(reg) _, c11 = out(reg) _, c12 = out(reg) _, c13 = out(reg) _,
        out("v0") _, out("v1") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v22") _, out("v23") _, out("v24") _, out("v25") _,
        options(nostack),
    );

    if let Some(c_pow32) = reduce_c {
        let cv = vdup_n_s32(c_pow32);
        for idx in 0..12 {
            let v = vld1q_s64(acc.add(idx) as *const i64);
            vst1q_s64(acc.add(idx) as *mut i64, reduce_i64_neon(v, cv));
        }
    }
}

/// Pure-NEON dense MAC tile used on in-order cores and `1..=5` ragged stream tails.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_dense_neon<const R: usize>(
    z: *const V4,
    a: *const i32,
    a_stride_bytes: usize,
    n_cols: usize,
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    let mut alo = [vdupq_n_s64(0); R];
    let mut ahi = [vdupq_n_s64(0); R];
    if !zero_first {
        for j in 0..R {
            alo[j] = vld1q_s64(acc.add(2 * j) as *const i64);
            ahi[j] = vld1q_s64(acc.add(2 * j + 1) as *const i64);
        }
    }
    let mut ap_bytes = a as *const u8;
    let quads = R / 4;
    for k in 0..n_cols {
        let zv = vld1q_s32(z.add(k) as *const i32);
        let z_lo = vget_low_s32(zv);
        let ap = ap_bytes as *const i32;
        for q in 0..quads {
            let b = 4 * q;
            let av = vld1q_s32(ap.add(b));
            alo[b] = vmlal_laneq_s32::<0>(alo[b], z_lo, av);
            ahi[b] = vmlal_high_laneq_s32::<0>(ahi[b], zv, av);
            alo[b + 1] = vmlal_laneq_s32::<1>(alo[b + 1], z_lo, av);
            ahi[b + 1] = vmlal_high_laneq_s32::<1>(ahi[b + 1], zv, av);
            alo[b + 2] = vmlal_laneq_s32::<2>(alo[b + 2], z_lo, av);
            ahi[b + 2] = vmlal_high_laneq_s32::<2>(ahi[b + 2], zv, av);
            alo[b + 3] = vmlal_laneq_s32::<3>(alo[b + 3], z_lo, av);
            ahi[b + 3] = vmlal_high_laneq_s32::<3>(ahi[b + 3], zv, av);
        }
        for j in (4 * quads)..R {
            let s = *ap.add(j);
            alo[j] = vmlal_n_s32(alo[j], z_lo, s);
            ahi[j] = vmlal_high_n_s32(ahi[j], zv, s);
        }
        ap_bytes = ap_bytes.add(a_stride_bytes);
    }
    if let Some(c_pow32) = reduce_c {
        let cv = vdup_n_s32(c_pow32);
        for j in 0..R {
            vst1q_s64(acc.add(2 * j) as *mut i64, reduce_i64_neon(alo[j], cv));
            vst1q_s64(acc.add(2 * j + 1) as *mut i64, reduce_i64_neon(ahi[j], cv));
        }
    } else {
        for j in 0..R {
            vst1q_s64(acc.add(2 * j) as *mut i64, alo[j]);
            vst1q_s64(acc.add(2 * j + 1) as *mut i64, ahi[j]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_dense_dyn(
    w: usize,
    z: *const V4,
    a: *const i32,
    a_stride_bytes: usize,
    n_cols: usize,
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
    in_order: bool,
) {
    if !in_order {
        if w == 9 {
            mac_tile9_dense_hybrid(z, a, a_stride_bytes, n_cols, acc, zero_first, reduce_c);
            return;
        }
        if w == 6 {
            mac_tile6_dense_hybrid(z, a, a_stride_bytes, n_cols, acc, zero_first, reduce_c);
            return;
        }
    }
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile_dense_neon::<$n>(z, a, a_stride_bytes, n_cols, acc, zero_first, reduce_c),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
}

#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_sparse_dyn(
    w: usize,
    z: *const V4,
    a: *const i32,
    col_byte_off: &[u32],
    acc: *mut V2,
    zero_first: bool,
    reduce_c: Option<i32>,
    in_order: bool,
) {
    if !in_order {
        if w == 9 {
            mac_tile9_sparse_hybrid(z, a, col_byte_off, acc, zero_first, reduce_c);
            return;
        }
        if w == 6 {
            mac_tile6_sparse_hybrid(z, a, col_byte_off, acc, zero_first, reduce_c);
            return;
        }
    }
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile_sparse_neon::<$n>(z, a, col_byte_off, acc, zero_first, reduce_c),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
}

/// Partition `ns = 2 * kappa` streams into hybrid 9- and 6-stream tiles on out-of-order cores
/// (covering `ns = 24 -> [9,9,6]`, `ns = 30 -> [9,9,6,6]`, `ns = 36 -> [9,9,9,9]` with zero tail),
/// or balanced `<= 12`-stream pure-NEON tiles on in-order cores.
fn build_stream_tiles(ns: usize, in_order: bool) -> Vec<(usize, usize)> {
    if in_order {
        let n_tiles = ns.div_ceil(MAX_TILE_NEON);
        return (0..n_tiles)
            .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
            .collect();
    }
    let mut tiles = Vec::new();
    let mut cur = 0usize;
    while cur < ns {
        let rem = ns - cur;
        let step = if rem >= 9 && rem != 12 {
            9
        } else if rem >= 6 {
            6
        } else {
            rem
        };
        tiles.push((cur, cur + step));
        cur += step;
    }
    tiles
}

/// Center `(alo, ahi)` (`[chunk 0, chunk 1]` and `[chunk 2, chunk 3]`) modulo `P1` or `P2` into
/// `[-HALF_P_i, +HALF_P_i]`, matching `center_i64_mod_p1` / `_p2` bit-for-bit across all `i64`.
#[inline(always)]
unsafe fn center_pair_4x<const IS_P1: bool>(alo: int64x2_t, ahi: int64x2_t) -> int32x4_t {
    let (c_i, p_i, half_i) = if IS_P1 {
        (C1_POW32, P1, HALF_P1)
    } else {
        (C2_POW32, P2, HALF_P2)
    };
    super::center_4x_neon::<IS_P1>(
        alo,
        ahi,
        vdup_n_s32(c_i),
        vdup_n_s32(p_i),
        vreinterpretq_u32_s32(vdupq_n_s32(p_i)),
        vdupq_n_s32(half_i),
        vdupq_n_s32(-half_i),
    )
}

/// Reconstruct `(s_lo + 2^32 s_hi) mod P in [0, P)` for 2 chunks from `(r1, k_pos)` pairs.
#[inline(always)]
unsafe fn crt_half_to_mod_p_2x(
    r1_lo_2: int32x2_t,
    k_lo_2: int32x2_t,
    r1_hi_2: int32x2_t,
    k_hi_2: int32x2_t,
    v_p1_2: int32x2_t,
    v_mhalf: int64x2_t,
    v_mcrt: uint64x2_t,
) -> uint64x2_t {
    let v_p_gold = vdupq_n_u64(P);
    let v_eps = vdupq_n_u64(EPSILON_GOLD);

    let v_lo = vmlal_s32(vmovl_s32(r1_lo_2), k_lo_2, v_p1_2);
    let s_lo = vsubq_s64(
        v_lo,
        vreinterpretq_s64_u64(vandq_u64(vcgtq_s64(v_lo, v_mhalf), v_mcrt)),
    );

    let v_hi = vmlal_s32(vmovl_s32(r1_hi_2), k_hi_2, v_p1_2);
    let s_hi = vsubq_s64(
        v_hi,
        vreinterpretq_s64_u64(vandq_u64(vcgtq_s64(v_hi, v_mhalf), v_mcrt)),
    );

    let hi_top = vshrq_n_s64::<32>(s_hi);
    let b0 = vshlq_n_u64::<32>(vreinterpretq_u64_s64(s_hi));
    let t32 = vshlq_n_s64::<32>(hi_top);
    let t31 = vsubq_s64(vshlq_n_s64::<5>(hi_top), hi_top);
    let a0 = vaddq_s64(vaddq_s64(s_lo, t32), t31);
    let a0_u = vaddq_u64(
        vreinterpretq_u64_s64(a0),
        vandq_u64(vcltzq_s64(a0), v_p_gold),
    );
    let s1 = vaddq_u64(a0_u, b0);
    let s2 = vaddq_u64(s1, vandq_u64(vcltq_u64(s1, a0_u), v_eps));
    vsubq_u64(s2, vandq_u64(vcgeq_u64(s2, v_p_gold), v_p_gold))
}

#[inline(always)]
unsafe fn add_mod_p_2x(
    dst: uint64x2_t,
    delta: uint64x2_t,
    v_p: uint64x2_t,
    v_eps: uint64x2_t,
) -> uint64x2_t {
    let s1 = vaddq_u64(dst, delta);
    let s2 = vaddq_u64(s1, vandq_u64(vcltq_u64(s1, dst), v_eps));
    vsubq_u64(s2, vandq_u64(vcgeq_u64(s2, v_p), v_p))
}

unsafe fn extract_row_and_crt_flush_4x(
    acc_p1: Option<*const V2>,
    acc_p2: Option<*const V2>,
    ns: usize,
    row: usize,
    dst_row_ptrs: &[*mut [F; D]; LANES],
    nch: usize,
) {
    let mut r1_lo = [vdupq_n_s32(0); D];
    let mut r1_hi = [vdupq_n_s32(0); D];
    let mut r2_lo = [vdupq_n_s32(0); D];
    let mut r2_hi = [vdupq_n_s32(0); D];

    if let Some(p1) = acc_p1 {
        for s in 0..D {
            let base = p1.add((s * ns + 2 * row) * 2);
            r1_lo[s] = center_pair_4x::<true>(
                vld1q_s64(base as *const i64),
                vld1q_s64(base.add(1) as *const i64),
            );
            r1_hi[s] = center_pair_4x::<true>(
                vld1q_s64(base.add(2) as *const i64),
                vld1q_s64(base.add(3) as *const i64),
            );
        }
    }
    if let Some(p2) = acc_p2 {
        for s in 0..D {
            let base = p2.add((s * ns + 2 * row) * 2);
            r2_lo[s] = center_pair_4x::<false>(
                vld1q_s64(base as *const i64),
                vld1q_s64(base.add(1) as *const i64),
            );
            r2_hi[s] = center_pair_4x::<false>(
                vld1q_s64(base.add(2) as *const i64),
                vld1q_s64(base.add(3) as *const i64),
            );
        }
    }

    ntt_inv_4x(&mut r1_lo, &T1);
    ntt_inv_4x(&mut r1_hi, &T1);
    ntt_inv_4x(&mut r2_lo, &T2);
    ntt_inv_4x(&mut r2_hi, &T2);

    let v_inv_c = vdupq_n_s32(INV_P1_MOD_P2_C);
    let v_inv_hi = vdupq_n_s32(INV_P1_MOD_P2_HI);
    let v_p2 = vdupq_n_s32(P2);
    let v_p2_u32 = vreinterpretq_u32_s32(v_p2);
    let v_p1_2 = vdup_n_s32(P1);
    let v_mhalf = vdupq_n_s64(M_CRT_HALF as i64);
    let v_mcrt = vdupq_n_u64(M_CRT);
    let v_p = vdupq_n_u64(P);
    let v_eps = vdupq_n_u64(EPSILON_GOLD);

    let n_lo = nch.min(2);
    let n_hi = nch.saturating_sub(2);

    for k0 in (0..D).step_by(2) {
        let mut blk_lo = [vdupq_n_u64(0); 2];
        let mut blk_hi = [vdupq_n_u64(0); 2];
        for dk in 0..2 {
            let k = k0 + dk;
            let d_lo = vsubq_s32(r2_lo[k], r1_lo[k]);
            let kl = mul_tw_4x(d_lo, v_inv_c, v_inv_hi, v_p2);
            let kl_pos = vaddq_s32(kl, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(kl), v_p2_u32)));

            let d_hi = vsubq_s32(r2_hi[k], r1_hi[k]);
            let kh = mul_tw_4x(d_hi, v_inv_c, v_inv_hi, v_p2);
            let kh_pos = vaddq_s32(kh, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(kh), v_p2_u32)));

            blk_lo[dk] = crt_half_to_mod_p_2x(
                vget_low_s32(r1_lo[k]),
                vget_low_s32(kl_pos),
                vget_low_s32(r1_hi[k]),
                vget_low_s32(kh_pos),
                v_p1_2,
                v_mhalf,
                v_mcrt,
            );
            if n_hi > 0 {
                blk_hi[dk] = crt_half_to_mod_p_2x(
                    vget_high_s32(r1_lo[k]),
                    vget_high_s32(kl_pos),
                    vget_high_s32(r1_hi[k]),
                    vget_high_s32(kh_pos),
                    v_p1_2,
                    v_mhalf,
                    v_mcrt,
                );
            }
        }
        let c0_vec = vtrn1q_u64(blk_lo[0], blk_lo[1]);
        let c1_vec = vtrn2q_u64(blk_lo[0], blk_lo[1]);
        let tr_lo = [c0_vec, c1_vec];
        for (l, &delta) in tr_lo.iter().enumerate().take(n_lo) {
            let dp = ((*dst_row_ptrs[l]).as_mut_ptr() as *mut u64).add(k0);
            let cur = vld1q_u64(dp);
            vst1q_u64(dp, add_mod_p_2x(cur, delta, v_p, v_eps));
        }
        if n_hi > 0 {
            let tr_hi = [
                vtrn1q_u64(blk_hi[0], blk_hi[1]),
                vtrn2q_u64(blk_hi[0], blk_hi[1]),
            ];
            for (l, &delta) in tr_hi.iter().enumerate().take(n_hi) {
                let dp = ((*dst_row_ptrs[2 + l]).as_mut_ptr() as *mut u64).add(k0);
                let cur = vld1q_u64(dp);
                vst1q_u64(dp, add_mod_p_2x(cur, delta, v_p, v_eps));
            }
        }
    }
}

/// Inner binary commitment `t[i][row] = sum_col A[row, col] * b_{col, i}` for `row < kappa`,
/// `i < r`, from `col_masks[col * r + i]` (bit `k` is coefficient `k`); `expand(row, col)`
/// returns the matrix entry. Exact modulo `P` for every thread count.
pub fn inner_bits_col_masks<E>(
    kappa: usize,
    m: usize,
    r: usize,
    expand: E,
    col_masks: &[u64],
    threads: usize,
) -> Vec<Vec<[F; D]>>
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    inner_bits_col_masks_timed(kappa, m, r, expand, col_masks, threads, false).0
}

/// [`inner_bits_col_masks`] variant optionally collecting stage timings when `timing` is true.
pub fn inner_bits_col_masks_timed<E>(
    kappa: usize,
    m: usize,
    r: usize,
    expand: E,
    col_masks: &[u64],
    threads: usize,
    timing: bool,
) -> (Vec<Vec<[F; D]>>, Crt2KernelTimings)
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    inner_bits_col_masks_inner(kappa, m, r, expand, col_masks, threads, timing, in_order_arm_core())
}

#[allow(clippy::too_many_arguments)]
fn inner_bits_col_masks_inner<E>(
    kappa: usize,
    m: usize,
    r: usize,
    expand: E,
    col_masks: &[u64],
    threads: usize,
    timing: bool,
    in_order: bool,
) -> (Vec<Vec<[F; D]>>, Crt2KernelTimings)
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let mut timings = Crt2KernelTimings::default();
    let threads = threads.max(1);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];
    if m == 0 || r == 0 || kappa == 0 {
        return (t_acc, timings);
    }

    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(2);
    let n_wins = m.div_ceil(CRT2_FLUSH_COLS);
    let n_teams = if groups >= threads {
        1
    } else {
        threads.div_ceil(groups).clamp(1, n_wins).min(4)
    };

    let a_col_stride = ns;
    let a_stride_bytes = a_col_stride * 4;
    let a_slot_stride = COLB * ns + A_STRIDE_PAD;
    let a_panel_elems = SLOTS * a_slot_stride;
    let a_win_elems = PANELS_PER_WIN * a_panel_elems;
    let mut a_batch = ScratchBuf::<i32>::new_uninit(n_teams * a_win_elems);

    let acc_prime_len = D * ns * 2;
    let mut acc = ScratchBuf::<V2>::new_uninit(n_teams * groups * 2 * acc_prime_len);
    let mut gp_zero = vec![true; n_teams * groups * 2];

    let max_g_cnt = groups.min(MAX_G_BLK);
    let max_mac_workers = threads.min((n_teams * groups).max(1));
    let worker_mask_stride = PANELS_PER_WIN * max_g_cnt * COLB;
    let worker_off_stride = PANELS_PER_WIN * max_g_cnt * COLB;
    let worker_z_stride = max_g_cnt * 4 * Z_PANEL_STRIDE;
    let mut mask_scratch = ScratchBuf::<[u64; LANES]>::new_uninit(max_mac_workers * worker_mask_stride);
    let mut off_scratch = ScratchBuf::<u32>::new_uninit(max_mac_workers * worker_off_stride);
    let mut z_scratch = ScratchBuf::<V4>::new_uninit(max_mac_workers * worker_z_stride);

    let tiles = build_stream_tiles(ns, in_order);
    let luts = bits_ntt_luts();

    let a_ptr = SyncPtr(a_batch.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let mask_scr_ptr = SyncPtr(mask_scratch.as_mut_ptr());
    let off_scr_ptr = SyncPtr(off_scratch.as_mut_ptr());
    let z_scr_ptr = SyncPtr(z_scratch.as_mut_ptr());
    let zero_ptr = SyncPtr(gp_zero.as_mut_ptr());
    let masks_ptr = SyncPtr(col_masks.as_ptr() as *mut u64);
    let t_ptrs: Vec<SyncPtr<[F; D]>> = t_acc
        .iter_mut()
        .map(|ti| SyncPtr(ti.as_mut_ptr()))
        .collect();

    let z_ns_sum = AtomicU64::new(0);
    let mac_ns_sum = AtomicU64::new(0);
    let flush_ns_sum = AtomicU64::new(0);

    let expand = &expand;
    let tiles = &tiles;
    let t_ptrs = &t_ptrs;

    let mut epoch_win0 = 0usize;
    while epoch_win0 < n_wins {
        let epoch_win_end = (epoch_win0 + CRT_WINS).min(n_wins);
        gp_zero.fill(true);

        let mut win0 = epoch_win0;
        while win0 < epoch_win_end {
            let b_wins = n_teams.min(epoch_win_end - win0);

            // Phase 1: expand `b_wins` 512-column windows (`8` panels of `64` cols) in one join.
            let base_col = win0 * CRT2_FLUSH_COLS;
            let total_cols = ((win0 + b_wins) * CRT2_FLUSH_COLS).min(m) - base_col;
            let exp_total = total_cols * row_groups;
            let next_exp = AtomicUsize::new(0);
            let next_exp_ref = &next_exp;
            let t_exp = timing.then(Instant::now);
            crate::pool::broadcast(threads.min(exp_total.max(1)), |_, _| {
                let mut rows = [Rq::zero(); 2];
                loop {
                    let idx = next_exp_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= exp_total {
                        break;
                    }
                    let batch_col = idx / row_groups;
                    let row0 = (idx % row_groups) * 2;
                    let abs_col = base_col + batch_col;
                    let w = batch_col / CRT2_FLUSH_COLS;
                    let w_col = batch_col % CRT2_FLUSH_COLS;
                    let p = w_col / COLB;
                    let col = w_col % COLB;
                    let nrows = (kappa - row0).min(2);
                    for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                        *dst = expand(row0 + rr, abs_col);
                    }
                    let panel_base = (w * PANELS_PER_WIN + p) * a_panel_elems;
                    // SAFETY: NEON baseline on AArch64; disjoint `(w, p, col, row0)` writes.
                    unsafe {
                        transform_a_rows_2x(
                            &rows[..nrows],
                            a_ptr.get().add(panel_base + col * a_col_stride + 2 * row0),
                            a_slot_stride,
                            in_order,
                        );
                    }
                }
            });
            if let Some(t0) = t_exp {
                timings.a_exp_s += t0.elapsed().as_secs_f64();
            }

            // Phase 2: panel/slot-outer batch processing (`prime -> 4-slot block -> panel -> slot ->
            // group`) so each `32 KiB` 4-slot NTT LUT and each `7.68 KiB` `A[p][prime][s]` slice
            // stays in L1D across the entire `<= 16`-group batch.
            let g_batches = threads
                .div_ceil(b_wins)
                .max(groups.div_ceil(MAX_G_BLK))
                .min(groups);
            let mac_tasks = b_wins * g_batches;
            let mac_workers = threads.min(mac_tasks.max(1));
            let next_mac = AtomicUsize::new(0);
            let next_mac_ref = &next_mac;
            let z_ns_ref = &z_ns_sum;
            let mac_ns_ref = &mac_ns_sum;
            let t_work = timing.then(Instant::now);
            crate::pool::broadcast(mac_workers, |tid, _| {
                // SAFETY: `tid < mac_workers <= max_mac_workers` owns disjoint scratch buffers.
                let worker_masks = unsafe { mask_scr_ptr.get().add(tid * worker_mask_stride) };
                let worker_offs = unsafe { off_scr_ptr.get().add(tid * worker_off_stride) };
                let worker_z = unsafe { z_scr_ptr.get().add(tid * worker_z_stride) };
                let mut local_z_ns = 0u64;
                let mut local_mac_ns = 0u64;
                loop {
                    let task = next_mac_ref.fetch_add(1, Ordering::Relaxed);
                    if task >= mac_tasks {
                        break;
                    }
                    let w = task / g_batches;
                    let gb = task % g_batches;
                    let g_lo = gb * groups / g_batches;
                    let g_hi = (gb + 1) * groups / g_batches;
                    let g_cnt = g_hi - g_lo;
                    let w_c0 = (win0 + w) * CRT2_FLUSH_COLS;
                    let w_cols = CRT2_FLUSH_COLS.min(m - w_c0);
                    let n_panels = w_cols.div_ceil(COLB);

                    // Step 1: compact non-zero column masks once per `(w, gb)` with contiguous reads.
                    let mut panel_nnz = [[0u8; MAX_G_BLK]; PANELS_PER_WIN];
                    let mut last_nz_p = [u8::MAX; MAX_G_BLK];
                    let mut any_nz = false;
                    let tz0 = timing.then(Instant::now);
                    for p in 0..n_panels {
                        let p_c0 = w_c0 + p * COLB;
                        let n_cols = COLB.min(w_c0 + w_cols - p_c0);
                        let mut nnz_arr = [0usize; MAX_G_BLK];
                        for col in 0..n_cols {
                            let col_off_bytes = (col * a_stride_bytes) as u32;
                            // SAFETY: `p_c0 + col < m` and `masks_ptr` covers `m * r`.
                            let row_base = unsafe { masks_ptr.get().add((p_c0 + col) * r) };
                            for (lg, nnz_slot) in nnz_arr.iter_mut().enumerate().take(g_cnt) {
                                let g = g_lo + lg;
                                let nch = LANES.min(r - g * LANES);
                                // SAFETY: `g * LANES + nch <= r`; NEON baseline on AArch64.
                                unsafe {
                                    let base = row_base.add(g * LANES);
                                    let (q0, q1) = if nch == LANES {
                                        (vld1q_u64(base), vld1q_u64(base.add(2)))
                                    } else {
                                        let mut tmp = [0u64; LANES];
                                        core::ptr::copy_nonoverlapping(base, tmp.as_mut_ptr(), nch);
                                        (vld1q_u64(tmp.as_ptr()), vld1q_u64(tmp.as_ptr().add(2)))
                                    };
                                    let any = vorrq_u64(q0, q1);
                                    if vmaxvq_u32(vreinterpretq_u32_u64(any)) == 0 {
                                        continue;
                                    }
                                    let nnz = *nnz_slot;
                                    let idx = (p * max_g_cnt + lg) * COLB + nnz;
                                    let mp = worker_masks.add(idx) as *mut u64;
                                    vst1q_u64(mp, q0);
                                    vst1q_u64(mp.add(2), q1);
                                    *worker_offs.add(idx) = col_off_bytes;
                                    *nnz_slot = nnz + 1;
                                }
                            }
                        }
                        for (lg, &nnz) in nnz_arr.iter().enumerate().take(g_cnt) {
                            panel_nnz[p][lg] = nnz as u8;
                            if nnz > 0 {
                                last_nz_p[lg] = p as u8;
                                any_nz = true;
                            }
                        }
                    }
                    if let Some(t0) = tz0 {
                        local_z_ns += t0.elapsed().as_nanos() as u64;
                    }
                    if !any_nz {
                        continue;
                    }

                    // Step 2: `prime -> 4-slot block -> panel -> [z_fwd batch] + [slot-outer MAC]`.
                    for prime in 0..2 {
                        let lut_p = &luts[prime];
                        let c_pow32 = if prime == 0 { C1_POW32 } else { C2_POW32 };
                        let (p_i32, bhi_i32) = if prime == 0 {
                            (P1, T1.bhi)
                        } else {
                            (P2, T2.bhi)
                        };
                        let v_bhi = unsafe { vdupq_n_s32(bhi_i32) };
                        let v_p = unsafe { vdupq_n_s32(p_i32) };
                        let a_prime_off = prime * D * a_slot_stride;

                        let mut init_zero = [false; MAX_G_BLK];
                        for (lg, dst) in init_zero.iter_mut().enumerate().take(g_cnt) {
                            let acc_idx = (w * groups + g_lo + lg) * 2 + prime;
                            // SAFETY: `(w, g_lo + lg, prime)` uniquely belongs to this task.
                            *dst = unsafe { *zero_ptr.get().add(acc_idx) };
                        }

                        for sb in 0..16 {
                            let lut_sb = &lut_p.blocks[sb];
                            let mut zero_sb = init_zero;

                            for p in 0..n_panels {
                                let n_cols_p = COLB.min(w_cols - p * COLB);
                                let tz = timing.then(Instant::now);
                                for lg in 0..g_cnt {
                                    let nnz = panel_nnz[p][lg] as usize;
                                    if nnz == 0 {
                                        continue;
                                    }
                                    // SAFETY: `worker_masks` and `worker_z` belong exclusively to `tid`.
                                    unsafe {
                                        transform_bits_4slots_lut(
                                            worker_masks.add((p * max_g_cnt + lg) * COLB),
                                            nnz,
                                            lut_sb,
                                            v_bhi,
                                            v_p,
                                            worker_z.add(lg * 4 * Z_PANEL_STRIDE),
                                        );
                                    }
                                }
                                if let Some(t0) = tz {
                                    local_z_ns += t0.elapsed().as_nanos() as u64;
                                }

                                let tm_t = timing.then(Instant::now);
                                let a_panel = unsafe {
                                    a_ptr
                                        .get()
                                        .add((w * PANELS_PER_WIN + p) * a_panel_elems + a_prime_off)
                                };
                                for s_local in 0..4 {
                                    let s = 4 * sb + s_local;
                                    let a_slot = unsafe { a_panel.add(s * a_slot_stride) };
                                    for lg in 0..g_cnt {
                                        let nnz = panel_nnz[p][lg] as usize;
                                        if nnz == 0 {
                                            continue;
                                        }
                                        let g = g_lo + lg;
                                        let acc_idx = (w * groups + g) * 2 + prime;
                                        let acc_slot = unsafe {
                                            acc_ptr
                                                .get()
                                                .add(acc_idx * acc_prime_len + s * ns * 2)
                                        };
                                        let z_slot = unsafe {
                                            worker_z.add((lg * 4 + s_local) * Z_PANEL_STRIDE)
                                        };
                                        let red = (p == last_nz_p[lg] as usize).then_some(c_pow32);
                                        let dense = nnz == n_cols_p;
                                        let off_slice = unsafe {
                                            core::slice::from_raw_parts(
                                                worker_offs.add((p * max_g_cnt + lg) * COLB),
                                                nnz,
                                            )
                                        };
                                        for &(lo, hi) in tiles.iter() {
                                            // SAFETY: disjoint `acc_slot` per `(w, g, prime, s)`.
                                            unsafe {
                                                if dense {
                                                    mac_tile_dense_dyn(
                                                        hi - lo,
                                                        z_slot,
                                                        a_slot.add(lo),
                                                        a_stride_bytes,
                                                        nnz,
                                                        acc_slot.add(lo * 2),
                                                        zero_sb[lg],
                                                        red,
                                                        in_order,
                                                    );
                                                } else {
                                                    mac_tile_sparse_dyn(
                                                        hi - lo,
                                                        z_slot,
                                                        a_slot.add(lo),
                                                        off_slice,
                                                        acc_slot.add(lo * 2),
                                                        zero_sb[lg],
                                                        red,
                                                        in_order,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                for (lg, zflag) in zero_sb.iter_mut().enumerate().take(g_cnt) {
                                    if panel_nnz[p][lg] > 0 {
                                        *zflag = false;
                                    }
                                }
                                if let Some(t0) = tm_t {
                                    local_mac_ns += t0.elapsed().as_nanos() as u64;
                                }
                            }
                        }

                        for (lg, &last_p) in last_nz_p.iter().enumerate().take(g_cnt) {
                            if last_p != u8::MAX {
                                let acc_idx = (w * groups + g_lo + lg) * 2 + prime;
                                // SAFETY: `(w, g_lo + lg, prime)` uniquely belongs to this task.
                                unsafe { *zero_ptr.get().add(acc_idx) = false };
                            }
                        }
                    }
                }
                if timing {
                    z_ns_ref.fetch_add(local_z_ns, Ordering::Relaxed);
                    mac_ns_ref.fetch_add(local_mac_ns, Ordering::Relaxed);
                }
            });
            if let Some(t0) = t_work {
                timings.work_s += t0.elapsed().as_secs_f64();
            }

            win0 += b_wins;
        }

        let flush_tasks = groups * kappa;
        let next_fl = AtomicUsize::new(0);
        let next_fl_ref = &next_fl;
        let flush_ns_ref = &flush_ns_sum;
        let gp_zero_ro = &gp_zero;
        let t_fl_wall = timing.then(Instant::now);
        crate::pool::broadcast(threads.min(flush_tasks.max(1)), |_, _| {
            let mut local_fl_ns = 0u64;
            loop {
                let ft = next_fl_ref.fetch_add(1, Ordering::Relaxed);
                if ft >= flush_tasks {
                    break;
                }
                let tf = timing.then(Instant::now);
                let g = ft / kappa;
                let row = ft % kappa;
                let nch = LANES.min(r - g * LANES);
                let mut dst_row_ptrs = [core::ptr::null_mut::<[F; D]>(); LANES];
                for (l, slot) in dst_row_ptrs.iter_mut().enumerate().take(nch) {
                    // SAFETY: each `(g, row)` exclusively accesses `t_acc[g * LANES + l][row]`.
                    *slot = unsafe { t_ptrs[g * LANES + l].get().add(row) };
                }
                for team in 0..n_teams {
                    let idx_p1 = (team * groups + g) * 2;
                    let idx_p2 = idx_p1 + 1;
                    let z1 = gp_zero_ro[idx_p1];
                    let z2 = gp_zero_ro[idx_p2];
                    if z1 && z2 {
                        continue;
                    }
                    // SAFETY: NEON baseline; `acc` is read-only during Phase 3.
                    unsafe {
                        let p1 =
                            (!z1).then(|| acc_ptr.get().add(idx_p1 * acc_prime_len) as *const V2);
                        let p2 =
                            (!z2).then(|| acc_ptr.get().add(idx_p2 * acc_prime_len) as *const V2);
                        extract_row_and_crt_flush_4x(p1, p2, ns, row, &dst_row_ptrs, nch);
                    }
                }
                if let Some(t0) = tf {
                    local_fl_ns += t0.elapsed().as_nanos() as u64;
                }
            }
            if timing {
                flush_ns_ref.fetch_add(local_fl_ns, Ordering::Relaxed);
            }
        });
        if let Some(t0) = t_fl_wall {
            timings.work_s += t0.elapsed().as_secs_f64();
        }

        epoch_win0 = epoch_win_end;
    }

    if timing {
        let eff_mac = threads.min((n_teams * groups).max(1)) as f64;
        let eff_fl = threads.min((groups * kappa).max(1)) as f64;
        timings.z_fwd_s = (z_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_mac;
        timings.mac_s = (mac_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_mac;
        timings.flush_s = (flush_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_fl;
    }

    (t_acc, timings)
}

/// Legacy group-outer + `First3Bits` + Pass-2 hybrid driver kept under `#[cfg(test)]` for
/// differential verification against the panel-outer + LUT default path.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn inner_bits_col_masks_legacy<E>(
    kappa: usize,
    m: usize,
    r: usize,
    expand: E,
    col_masks: &[u64],
    threads: usize,
    timing: bool,
    in_order: bool,
) -> (Vec<Vec<[F; D]>>, Crt2KernelTimings)
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let mut timings = Crt2KernelTimings::default();
    let threads = threads.max(1);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];
    if m == 0 || r == 0 || kappa == 0 {
        return (t_acc, timings);
    }

    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(2);
    let n_wins = m.div_ceil(CRT2_FLUSH_COLS);
    let n_teams = if groups >= threads {
        1
    } else {
        threads.div_ceil(groups).clamp(1, n_wins).min(4)
    };

    let a_col_stride = ns;
    let a_stride_bytes = a_col_stride * 4;
    let a_slot_stride = COLB * ns + A_STRIDE_PAD;
    let a_panel_elems = SLOTS * a_slot_stride;
    let a_win_elems = PANELS_PER_WIN * a_panel_elems;
    let mut a_batch = ScratchBuf::<i32>::new_uninit(n_teams * a_win_elems);

    let acc_prime_len = D * ns * 2;
    let mut acc = ScratchBuf::<V2>::new_uninit(n_teams * groups * 2 * acc_prime_len);
    let mut gp_zero = vec![true; n_teams * groups * 2];

    let max_mac_workers = threads.min((n_teams * groups).max(1));
    let worker_z_stride = 2 * D * Z_PANEL_STRIDE;
    let mut z_scratch = ScratchBuf::<V4>::new_uninit(max_mac_workers * worker_z_stride);

    let tiles = build_stream_tiles(ns, in_order);
    let f3 = [build_first3_bits(&T1), build_first3_bits(&T2)];

    let a_ptr = SyncPtr(a_batch.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let z_scr_ptr = SyncPtr(z_scratch.as_mut_ptr());
    let zero_ptr = SyncPtr(gp_zero.as_mut_ptr());
    let masks_ptr = SyncPtr(col_masks.as_ptr() as *mut u64);
    let t_ptrs: Vec<SyncPtr<[F; D]>> = t_acc
        .iter_mut()
        .map(|ti| SyncPtr(ti.as_mut_ptr()))
        .collect();

    let z_ns_sum = AtomicU64::new(0);
    let mac_ns_sum = AtomicU64::new(0);
    let flush_ns_sum = AtomicU64::new(0);

    let expand = &expand;
    let tiles = &tiles;
    let f3 = &f3;
    let t_ptrs = &t_ptrs;

    let mut epoch_win0 = 0usize;
    while epoch_win0 < n_wins {
        let epoch_win_end = (epoch_win0 + CRT_WINS).min(n_wins);
        gp_zero.fill(true);

        let mut win0 = epoch_win0;
        while win0 < epoch_win_end {
            let b_wins = n_teams.min(epoch_win_end - win0);

            // Phase 1: expand `b_wins` 512-column windows (`8` panels of `64` cols) in one join.
            let base_col = win0 * CRT2_FLUSH_COLS;
            let total_cols = ((win0 + b_wins) * CRT2_FLUSH_COLS).min(m) - base_col;
            let exp_total = total_cols * row_groups;
            let next_exp = AtomicUsize::new(0);
            let next_exp_ref = &next_exp;
            let t_exp = timing.then(Instant::now);
            crate::pool::broadcast(threads.min(exp_total.max(1)), |_, _| {
                let mut rows = [Rq::zero(); 2];
                loop {
                    let idx = next_exp_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= exp_total {
                        break;
                    }
                    let batch_col = idx / row_groups;
                    let row0 = (idx % row_groups) * 2;
                    let abs_col = base_col + batch_col;
                    let w = batch_col / CRT2_FLUSH_COLS;
                    let w_col = batch_col % CRT2_FLUSH_COLS;
                    let p = w_col / COLB;
                    let col = w_col % COLB;
                    let nrows = (kappa - row0).min(2);
                    for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                        *dst = expand(row0 + rr, abs_col);
                    }
                    let panel_base = (w * PANELS_PER_WIN + p) * a_panel_elems;
                    // SAFETY: NEON baseline on AArch64; disjoint `(w, p, col, row0)` writes.
                    unsafe {
                        transform_a_rows_2x(
                            &rows[..nrows],
                            a_ptr.get().add(panel_base + col * a_col_stride + 2 * row0),
                            a_slot_stride,
                            in_order,
                        );
                    }
                }
            });
            if let Some(t0) = t_exp {
                timings.a_exp_s += t0.elapsed().as_secs_f64();
            }

            // Phase 2: per-`(w, g)` 512-column windowed dual-prime witness NTT + hybrid `V0+M` MAC
            // without per-panel broadcast barriers.
            let mac_tasks = b_wins * groups;
            let mac_workers = threads.min(mac_tasks.max(1));
            let next_mac = AtomicUsize::new(0);
            let next_mac_ref = &next_mac;
            let z_ns_ref = &z_ns_sum;
            let mac_ns_ref = &mac_ns_sum;
            let t_work = timing.then(Instant::now);
            crate::pool::broadcast(mac_workers, |tid, _| {
                // SAFETY: `tid < mac_workers <= max_mac_workers` owns disjoint `z_p1, z_p2`.
                let z_p1 = unsafe { z_scr_ptr.get().add(tid * worker_z_stride) };
                let z_p2 = unsafe { z_p1.add(D * Z_PANEL_STRIDE) };
                let mut col_byte_off = [0u32; COLB];
                let mut local_z_ns = 0u64;
                let mut local_mac_ns = 0u64;
                loop {
                    let task = next_mac_ref.fetch_add(1, Ordering::Relaxed);
                    if task >= mac_tasks {
                        break;
                    }
                    let w = task / groups;
                    let g = task % groups;
                    let nch = LANES.min(r - g * LANES);
                    let w_c0 = (win0 + w) * CRT2_FLUSH_COLS;
                    let w_cols = CRT2_FLUSH_COLS.min(m - w_c0);
                    let n_panels = w_cols.div_ceil(COLB);

                    let acc_idx_p1 = (w * groups + g) * 2;
                    let acc_idx_p2 = acc_idx_p1 + 1;
                    // SAFETY: `(w, g)` uniquely owns `acc_idx_p1` and `acc_idx_p2`.
                    let mut zero_acc = unsafe { *zero_ptr.get().add(acc_idx_p1) };
                    let acc_p1 = unsafe { acc_ptr.get().add(acc_idx_p1 * acc_prime_len) };
                    let acc_p2 = unsafe { acc_ptr.get().add(acc_idx_p2 * acc_prime_len) };
                    let mut touched_in_win = false;

                    for p in 0..n_panels {
                        let p_c0 = w_c0 + p * COLB;
                        let n_cols = COLB.min(w_c0 + w_cols - p_c0);
                        let is_last = p + 1 == n_panels;

                        let tz = timing.then(Instant::now);
                        // SAFETY: NEON baseline; `z_p1` and `z_p2` belong exclusively to `tid`.
                        let nnz = unsafe {
                            transform_bits_z_panel_dual(
                                masks_ptr.get().add(p_c0 * r + g * LANES),
                                r,
                                nch,
                                n_cols,
                                f3,
                                z_p1,
                                z_p2,
                                a_stride_bytes,
                                &mut col_byte_off,
                                in_order,
                            )
                        };
                        if let Some(t0) = tz {
                            local_z_ns += t0.elapsed().as_nanos() as u64;
                        }

                        if nnz > 0 {
                            let tm_t = timing.then(Instant::now);
                            let off_slice = &col_byte_off[..nnz];
                            let a_p1 = unsafe {
                                a_ptr.get().add((w * PANELS_PER_WIN + p) * a_panel_elems)
                            };
                            let a_p2 = unsafe { a_p1.add(D * a_slot_stride) };
                            let red_p1 = is_last.then_some(C1_POW32);
                            let red_p2 = is_last.then_some(C2_POW32);

                            for s in 0..D {
                                for &(lo, hi) in tiles.iter() {
                                    // SAFETY: NEON baseline; disjoint `acc_p1` per `(w, g)`.
                                    unsafe {
                                        mac_tile_sparse_dyn(
                                            hi - lo,
                                            z_p1.add(s * Z_PANEL_STRIDE),
                                            a_p1.add(s * a_slot_stride + lo),
                                            off_slice,
                                            acc_p1.add((s * ns + lo) * 2),
                                            zero_acc,
                                            red_p1,
                                            in_order,
                                        );
                                    }
                                }
                            }
                            for s in 0..D {
                                for &(lo, hi) in tiles.iter() {
                                    // SAFETY: NEON baseline; disjoint `acc_p2` per `(w, g)`.
                                    unsafe {
                                        mac_tile_sparse_dyn(
                                            hi - lo,
                                            z_p2.add(s * Z_PANEL_STRIDE),
                                            a_p2.add(s * a_slot_stride + lo),
                                            off_slice,
                                            acc_p2.add((s * ns + lo) * 2),
                                            zero_acc,
                                            red_p2,
                                            in_order,
                                        );
                                    }
                                }
                            }
                            if let Some(t0) = tm_t {
                                local_mac_ns += t0.elapsed().as_nanos() as u64;
                            }
                            zero_acc = false;
                            touched_in_win = true;
                        } else if is_last && touched_in_win {
                            let tm_t = timing.then(Instant::now);
                            // SAFETY: NEON baseline; `acc_p1, acc_p2` belong to `(w, g)`.
                            unsafe {
                                let cv1 = vdup_n_s32(C1_POW32);
                                let cv2 = vdup_n_s32(C2_POW32);
                                for idx in 0..acc_prime_len {
                                    let v1 = vld1q_s64(acc_p1.add(idx) as *const i64);
                                    vst1q_s64(
                                        acc_p1.add(idx) as *mut i64,
                                        reduce_i64_neon(v1, cv1),
                                    );
                                    let v2 = vld1q_s64(acc_p2.add(idx) as *const i64);
                                    vst1q_s64(
                                        acc_p2.add(idx) as *mut i64,
                                        reduce_i64_neon(v2, cv2),
                                    );
                                }
                            }
                            if let Some(t0) = tm_t {
                                local_mac_ns += t0.elapsed().as_nanos() as u64;
                            }
                        }
                    }

                    // SAFETY: `(w, g)` uniquely owns `gp_zero[acc_idx_p1..=acc_idx_p2]`.
                    unsafe {
                        *zero_ptr.get().add(acc_idx_p1) = zero_acc;
                        *zero_ptr.get().add(acc_idx_p2) = zero_acc;
                    }
                }
                if timing {
                    z_ns_ref.fetch_add(local_z_ns, Ordering::Relaxed);
                    mac_ns_ref.fetch_add(local_mac_ns, Ordering::Relaxed);
                }
            });
            if let Some(t0) = t_work {
                timings.work_s += t0.elapsed().as_secs_f64();
            }

            win0 += b_wins;
        }

        let flush_tasks = groups * kappa;
        let next_fl = AtomicUsize::new(0);
        let next_fl_ref = &next_fl;
        let flush_ns_ref = &flush_ns_sum;
        let gp_zero_ro = &gp_zero;
        let t_fl_wall = timing.then(Instant::now);
        crate::pool::broadcast(threads.min(flush_tasks.max(1)), |_, _| {
            let mut local_fl_ns = 0u64;
            loop {
                let ft = next_fl_ref.fetch_add(1, Ordering::Relaxed);
                if ft >= flush_tasks {
                    break;
                }
                let tf = timing.then(Instant::now);
                let g = ft / kappa;
                let row = ft % kappa;
                let nch = LANES.min(r - g * LANES);
                let mut dst_row_ptrs = [core::ptr::null_mut::<[F; D]>(); LANES];
                for (l, slot) in dst_row_ptrs.iter_mut().enumerate().take(nch) {
                    // SAFETY: each `(g, row)` exclusively accesses `t_acc[g * LANES + l][row]`.
                    *slot = unsafe { t_ptrs[g * LANES + l].get().add(row) };
                }
                for team in 0..n_teams {
                    let idx_p1 = (team * groups + g) * 2;
                    let idx_p2 = idx_p1 + 1;
                    let z1 = gp_zero_ro[idx_p1];
                    let z2 = gp_zero_ro[idx_p2];
                    if z1 && z2 {
                        continue;
                    }
                    // SAFETY: NEON baseline; `acc` is read-only during Phase 3.
                    unsafe {
                        let p1 =
                            (!z1).then(|| acc_ptr.get().add(idx_p1 * acc_prime_len) as *const V2);
                        let p2 =
                            (!z2).then(|| acc_ptr.get().add(idx_p2 * acc_prime_len) as *const V2);
                        extract_row_and_crt_flush_4x(p1, p2, ns, row, &dst_row_ptrs, nch);
                    }
                }
                if let Some(t0) = tf {
                    local_fl_ns += t0.elapsed().as_nanos() as u64;
                }
            }
            if timing {
                flush_ns_ref.fetch_add(local_fl_ns, Ordering::Relaxed);
            }
        });
        if let Some(t0) = t_fl_wall {
            timings.work_s += t0.elapsed().as_secs_f64();
        }

        epoch_win0 = epoch_win_end;
    }

    if timing {
        let eff_mac = threads.min((n_teams * groups).max(1)) as f64;
        let eff_fl = threads.min((groups * kappa).max(1)) as f64;
        timings.z_fwd_s = (z_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_mac;
        timings.mac_s = (mac_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_mac;
        timings.flush_s = (flush_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_fl;
    }

    (t_acc, timings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{center_i64_mod_p1, center_i64_mod_p2, ntt_fwd_64, ntt_inv_64, HALF_P_GOLD};

    #[cfg(target_os = "linux")]
    const _: () = {
        #[cfg(not(zkd_slow_mul64))]
        panic!("Linux AArch64 default build must enable cfg(zkd_slow_mul64)");
    };

    fn splitmix(st: &mut u64) -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn neon_ntt_reduce_center_and_inv_match_scalar() {
        let mut st = 0x9E04_1234_5678_ABCDu64;
        for (t, is_p1, c_pow32) in [(&T1, true, C1_POW32), (&T2, false, C2_POW32)] {
            for case in 0..5 {
                let mut lanes = [[0i32; D]; LANES];
                for (l, lane) in lanes.iter_mut().enumerate() {
                    for (k, v) in lane.iter_mut().enumerate() {
                        *v = match case {
                            0 => splitmix(&mut st) as i32,
                            1 => i32::MIN + (l as i32),
                            2 => i32::MAX - (k as i32),
                            3 => if (k + l) % 2 == 0 { i32::MIN } else { i32::MAX },
                            _ => (splitmix(&mut st) as i32) >> 7,
                        };
                    }
                }
                let mut x = [[0i32; LANES]; D];
                for l in 0..LANES {
                    for k in 0..D {
                        x[k][l] = lanes[l][k];
                    }
                }
                let got: [[i32; LANES]; D] = unsafe {
                    let mut v: [int32x4_t; D] = core::mem::transmute(x);
                    ntt_fwd_reduce_4x(&mut v, t);
                    core::mem::transmute(v)
                };
                for (l, lane) in lanes.iter_mut().enumerate() {
                    ntt_fwd_64(lane, t, true);
                    for s in 0..D {
                        assert_eq!(got[s][l], lane[s], "fwd_reduce case={case} lane={l} s={s}");
                    }
                }
            }

            let f3 = build_first3_bits(t);
            for case in 0..4 {
                let masks: [u64; LANES] = core::array::from_fn(|l| match case {
                    0 => splitmix(&mut st),
                    1 => u64::MAX,
                    2 => 0,
                    _ => 1u64 << (l * 15 + 3),
                });
                let lo_arr: [u32; LANES] = core::array::from_fn(|l| masks[l] as u32);
                let hi_arr: [u32; LANES] = core::array::from_fn(|l| (masks[l] >> 32) as u32);
                let got: [[i32; LANES]; D] = unsafe {
                    let mut v = [vdupq_n_s32(0); D];
                    ntt_fwd_bits_4x(
                        vld1q_u32(lo_arr.as_ptr()),
                        vld1q_u32(hi_arr.as_ptr()),
                        &mut v,
                        t,
                        &f3,
                    );
                    core::mem::transmute(v)
                };
                for l in 0..LANES {
                    let mut want = [0i32; D];
                    for (k, dst) in want.iter_mut().enumerate() {
                        *dst = ((masks[l] >> k) & 1) as i32;
                    }
                    ntt_fwd_64(&mut want, t, false);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "fwd_bits case={case} lane={l} s={s}");
                    }
                }
            }

            let samples: [i64; 16] = [
                0,
                1,
                -1,
                i64::MIN,
                i64::MAX,
                i64::MIN + 1,
                i64::MAX - 1,
                5_950_000_000_000_000_000,
                -5_950_000_000_000_000_000,
                1i64 << 62,
                -(1i64 << 62),
                (1i64 << 32) - 1,
                -(1i64 << 32),
                splitmix(&mut st) as i64,
                splitmix(&mut st) as i64,
                splitmix(&mut st) as i64,
            ];
            for chunk in samples.as_chunks::<4>().0 {
                let (red, cen): ([i64; 4], [i32; 4]) = unsafe {
                    let v0 = vld1q_s64(chunk.as_ptr());
                    let v1 = vld1q_s64(chunk.as_ptr().add(2));
                    let cv = vdup_n_s32(c_pow32);
                    let r0 = reduce_i64_neon(v0, cv);
                    let r1 = reduce_i64_neon(v1, cv);
                    let mut r_out = [0i64; 4];
                    vst1q_s64(r_out.as_mut_ptr(), r0);
                    vst1q_s64(r_out.as_mut_ptr().add(2), r1);
                    let c = if is_p1 {
                        center_pair_4x::<true>(v0, v1)
                    } else {
                        center_pair_4x::<false>(v0, v1)
                    };
                    (r_out, core::mem::transmute::<int32x4_t, [i32; 4]>(c))
                };
                for l in 0..4 {
                    assert!(red[l].abs() < 32 * (t.p as i64));
                    assert_eq!(
                        (red[l] as i128).rem_euclid(t.p as i128),
                        (chunk[l] as i128).rem_euclid(t.p as i128)
                    );
                    let want_c = if is_p1 {
                        center_i64_mod_p1(chunk[l])
                    } else {
                        center_i64_mod_p2(chunk[l])
                    };
                    assert_eq!(cen[l], want_c, "center_pair_4x p={} l={l}", t.p);
                }
            }

            let mut lanes = [[0i32; D]; LANES];
            for lane in &mut lanes {
                for v in lane.iter_mut() {
                    let raw = (splitmix(&mut st) % (t.p as u64)) as i32;
                    *v = if raw > t.half { raw - t.p } else { raw };
                }
            }
            let mut x = [[0i32; LANES]; D];
            for l in 0..LANES {
                for s in 0..D {
                    x[s][l] = lanes[l][s];
                }
            }
            let got_inv: [[i32; LANES]; D] = unsafe {
                let mut v: [int32x4_t; D] = core::mem::transmute(x);
                ntt_inv_4x(&mut v, t);
                core::mem::transmute(v)
            };
            for (l, lane) in lanes.iter_mut().enumerate() {
                ntt_inv_64(lane, t);
                for s in 0..D {
                    assert_eq!(got_inv[s][l], lane[s], "ntt_inv_4x p={} l={l} s={s}", t.p);
                }
            }
        }
    }

    #[test]
    fn neon_hybrid_tiles_match_pure_neon_and_scalar() {
        let mut st = 0xA64_0906_BEEF_CAFEu64;
        let edges = [
            0i32,
            1,
            -1,
            HALF_P1,
            -HALF_P1,
            P1 - 1,
            -(P1 - 1),
            i32::MAX,
            i32::MIN,
            i32::MIN + 1,
        ];
        for nnz in [1usize, 2, 7, 16, 64] {
            let mut z = [V4([0; 4]); Z_PANEL_STRIDE];
            let mut a = vec![0i32; COLB * 12];
            let mut col_off = [0u32; COLB];
            for k in 0..nnz {
                let col = (k * 3 + 1) % COLB;
                col_off[k] = (col * 12 * 4) as u32;
                z[k] = V4(core::array::from_fn(|l| {
                    if k % 3 == 0 {
                        edges[(k + l) % edges.len()]
                    } else {
                        (splitmix(&mut st) % (P1 as u64)) as i32 - HALF_P1
                    }
                }));
            }
            for (idx, dst) in a.iter_mut().enumerate() {
                *dst = if idx % 5 == 0 {
                    edges[idx % edges.len()]
                } else {
                    (splitmix(&mut st) % (P1 as u64)) as i32 - HALF_P1
                };
            }
            for &w in &[6usize, 9] {
                for zero_first in [true, false] {
                    for red in [None, Some(C1_POW32), Some(C2_POW32)] {
                        let init: Vec<V2> = (0..2 * w)
                            .map(|_| V2([(splitmix(&mut st) as i64) >> 10, (splitmix(&mut st) as i64) >> 10]))
                            .collect();
                        let mut acc_hyb = init.clone();
                        let mut acc_ref = init.clone();
                        unsafe {
                            mac_tile_sparse_dyn(
                                w,
                                z.as_ptr(),
                                a.as_ptr(),
                                &col_off[..nnz],
                                acc_hyb.as_mut_ptr(),
                                zero_first,
                                red,
                                false,
                            );
                            mac_tile_sparse_dyn(
                                w,
                                z.as_ptr(),
                                a.as_ptr(),
                                &col_off[..nnz],
                                acc_ref.as_mut_ptr(),
                                zero_first,
                                red,
                                true,
                            );
                        }
                        for idx in 0..2 * w {
                            assert_eq!(
                                acc_hyb[idx].0, acc_ref[idx].0,
                                "hybrid mac mismatch w={w} nnz={nnz} zf={zero_first} red={red:?} idx={idx}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neon_inner_bits_matches_schoolbook() {
        let entry = |seed: u64, row: usize, col: usize, case: usize| -> Rq {
            let mut st = seed ^ ((row as u64) << 32) ^ (col as u64);
            let mut a = Rq::zero();
            for (k, c) in a.0.iter_mut().enumerate() {
                let v = match case {
                    0 => splitmix(&mut st) % P,
                    1 => P - 1,
                    2 => HALF_P_GOLD + ((k + row + col) as u64 % 2),
                    _ => [0, 1, P - 1, HALF_P_GOLD, HALF_P_GOLD + 1, 1u64 << 63][(k + col) % 6],
                };
                *c = F(v);
            }
            a
        };
        let schoolbook = |kappa: usize, m: usize, r: usize, case: usize, masks: &[u64]| {
            let mut t = vec![vec![[F::ZERO; D]; kappa]; r];
            for row in 0..kappa {
                for col in 0..m {
                    let a = entry(17, row, col, case);
                    for (i, t_i) in t.iter_mut().enumerate() {
                        let mask = masks[col * r + i];
                        for b in 0..D {
                            if (mask >> b) & 1 == 0 {
                                continue;
                            }
                            for k in 0..D {
                                let (idx, neg) = if k + b < D {
                                    (k + b, false)
                                } else {
                                    (k + b - D, true)
                                };
                                let v = a.0[k];
                                t_i[row][idx] = if neg {
                                    t_i[row][idx].sub(v)
                                } else {
                                    t_i[row][idx].add(v)
                                };
                            }
                        }
                    }
                }
            }
            t
        };
        let shapes = [
            (1usize, 5usize, 7usize),
            (3, 9, 1),
            (5, 65, 3),
            (12, 576, 19),
            (15, 70, 35),
            (15, 1100, 5),
        ];
        for (si, &(kappa, m, r)) in shapes.iter().enumerate() {
            for case in 0..5 {
                let mut st = 42 + si as u64 * 17 + case as u64;
                let masks: Vec<u64> = (0..m * r)
                    .map(|j| {
                        let col = j / r;
                        if case == 4 && (512..1024).contains(&col) {
                            return 0;
                        }
                        match (case + j) % 5 {
                            0 | 1 => splitmix(&mut st),
                            2 => u64::MAX,
                            3 => 0,
                            _ => 1u64 << (j % 64),
                        }
                    })
                    .map(|v| {
                        if case == 1 {
                            u64::MAX
                        } else if case == 3 && si == 1 {
                            0
                        } else {
                            v
                        }
                    })
                    .collect();
                let want = schoolbook(kappa, m, r, case, &masks);
                for in_order in [false, true] {
                    for th in [1usize, 3, 8] {
                        let (got, _) = inner_bits_col_masks_inner(
                            kappa,
                            m,
                            r,
                            |row, col| entry(17, row, col, case),
                            &masks,
                            th,
                            false,
                            in_order,
                        );
                        assert!(
                            got == want,
                            "neon bits kappa={kappa} m={m} r={r} case={case} io={in_order} th={th}"
                        );
                        if th == 3 {
                            let (leg, _) = inner_bits_col_masks_legacy(
                                kappa,
                                m,
                                r,
                                |row, col| entry(17, row, col, case),
                                &masks,
                                th,
                                false,
                                in_order,
                            );
                            assert!(
                                got == leg,
                                "neon bits vs legacy kappa={kappa} m={m} r={r} case={case} io={in_order}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neon_bits_lut8_all_chunks_and_extremes_match_ntt() {
        let luts = bits_ntt_luts();
        let f3s = [build_first3_bits(&T1), build_first3_bits(&T2)];
        // Exhaustively cover every 8-bit chunk value across all 8 byte positions plus extremes.
        let mut all_masks = Vec::with_capacity(8 * 256 + 64);
        for c in 0..8 {
            for v in 0..256u64 {
                all_masks.push(v << (8 * c));
            }
        }
        all_masks.push(0);
        all_masks.push(u64::MAX);
        all_masks.push(0x5555_5555_5555_5555);
        all_masks.push(0xAAAA_AAAA_AAAA_AAAA);
        let mut st = 0x9E04_8B17_C0DE_4321u64;
        for _ in 0..60 {
            all_masks.push(splitmix(&mut st));
        }

        let mut z_sb = [V4([0; 4]); 4 * Z_PANEL_STRIDE];
        for (prime, t) in [&T1, &T2].into_iter().enumerate() {
            let lut_p = &luts[prime];
            let v_bhi = unsafe { vdupq_n_s32(t.bhi) };
            let v_p = unsafe { vdupq_n_s32(t.p) };
            let bound = t.half + 20_000;
            for chunk in all_masks.chunks(LANES) {
                let mut col_buf = [0u64; LANES];
                col_buf[..chunk.len()].copy_from_slice(chunk);
                let lo_arr: [u32; LANES] = core::array::from_fn(|l| col_buf[l] as u32);
                let hi_arr: [u32; LANES] = core::array::from_fn(|l| (col_buf[l] >> 32) as u32);
                let mut ref_vecs = unsafe { [vdupq_n_s32(0); D] };
                unsafe {
                    let lo = vld1q_u32(lo_arr.as_ptr());
                    let hi = vld1q_u32(hi_arr.as_ptr());
                    ntt_fwd_bits_4x(lo, hi, &mut ref_vecs, t, &f3s[prime]);
                }
                let ref_arr: [[i32; LANES]; D] = unsafe { core::mem::transmute(ref_vecs) };
                for sb in 0..16 {
                    unsafe {
                        transform_bits_4slots_lut(
                            &col_buf as *const [u64; LANES],
                            1,
                            &lut_p.blocks[sb],
                            v_bhi,
                            v_p,
                            z_sb.as_mut_ptr(),
                        );
                    }
                    for l in 0..LANES {
                        for s_local in 0..4 {
                            let s = 4 * sb + s_local;
                            let got = z_sb[s_local * Z_PANEL_STRIDE].0[l];
                            let want = ref_arr[s][l];
                            assert!(
                                got.abs() <= bound,
                                "bound prime={prime} mask={:#x} s={s} got={got}",
                                col_buf[l]
                            );
                            assert_eq!(
                                (got as i64 - want as i64).rem_euclid(t.p as i64),
                                0,
                                "prime={prime} mask={:#x} s={s} got={got} want={want}",
                                col_buf[l]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neon_dense_mac_matches_sparse_mac() {
        let mut st = 0xDE45_E001_CAFE_BABEu64;
        for w in 1..=12usize {
            for n_cols in [1usize, 7, 16, 64] {
                let stride = 30usize;
                let a_stride_bytes = stride * 4;
                let z: Vec<V4> = (0..n_cols)
                    .map(|_| {
                        V4(core::array::from_fn(|_| {
                            (splitmix(&mut st) as i32) % HALF_P1
                        }))
                    })
                    .collect();
                let a: Vec<i32> = (0..n_cols * stride)
                    .map(|_| (splitmix(&mut st) as i32) % HALF_P1)
                    .collect();
                let col_off: Vec<u32> = (0..n_cols).map(|c| (c * a_stride_bytes) as u32).collect();
                for in_order in [false, true] {
                    for zero_first in [true, false] {
                        for red in [None, Some(C1_POW32), Some(C2_POW32)] {
                            let init: Vec<V2> = (0..2 * w)
                                .map(|_| {
                                    V2([
                                        (splitmix(&mut st) as i64) >> 10,
                                        (splitmix(&mut st) as i64) >> 10,
                                    ])
                                })
                                .collect();
                            let mut acc_dense = init.clone();
                            let mut acc_sparse = init.clone();
                            unsafe {
                                mac_tile_dense_dyn(
                                    w,
                                    z.as_ptr(),
                                    a.as_ptr(),
                                    a_stride_bytes,
                                    n_cols,
                                    acc_dense.as_mut_ptr(),
                                    zero_first,
                                    red,
                                    in_order,
                                );
                                mac_tile_sparse_dyn(
                                    w,
                                    z.as_ptr(),
                                    a.as_ptr(),
                                    &col_off,
                                    acc_sparse.as_mut_ptr(),
                                    zero_first,
                                    red,
                                    in_order,
                                );
                            }
                            for idx in 0..2 * w {
                                assert_eq!(
                                    acc_dense[idx].0, acc_sparse[idx].0,
                                    "dense mac mismatch w={w} n={n_cols} io={in_order} zf={zero_first} red={red:?} idx={idx}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
