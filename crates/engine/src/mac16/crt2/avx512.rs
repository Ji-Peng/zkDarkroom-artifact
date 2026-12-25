//! AVX-512 CRT-NTT kernels for the binary inner commitment
//! `t[i][row] = sum_col A[row, col] * b_{col, i}` with `b_{col, i} in {0, 1}^64` given as
//! column-major bitmasks.
//!
//! Layout: chunks are processed in groups of 16, one chunk per 32-bit lane. The forward NTT of
//! a binary column runs on 16 chunks at once; each matrix entry is split into balanced 32-bit
//! limbs and 8 rows x 2 limbs share one 16-lane NTT. The multiply-accumulate step broadcasts one
//! transformed matrix limb and multiplies it by the even and odd chunk lanes of `z` with
//! `vpmuldq` (signed 32 x 32 -> 64), accumulating into `i64` lanes that stay in registers across
//! a column block.
//!
//! Exactness. Forward NTT outputs are centered (`|x| <= (P_i - 1) / 2`), so one product is at
//! most `((P_i - 1) / 2)^2 < 1.16e16`. Every `CRT2_FLUSH_COLS = 512` columns each `i64` lane is
//! reduced modulo its prime to `|x| <= 1.5 P_i`, so a lane never exceeds
//! `512 * 1.16e16 + 3.3e8 < 5.95e18 < i64::MAX`. The integer limb sums need CRT recovery only
//! once per `CRT_COLS` columns: with binary coefficients and `|limb| <= 2^31`, each coefficient
//! of an exact limb sum over `n` columns is at most `n * 64 * 2^31`, and
//! `CRT_COLS * 2^37 = 1.80e16 < P1 * P2 / 2 = 2.31e16`. The result is therefore the exact sum
//! modulo `P`, identical to every other inner-commitment path.

use super::{
    ntt_fwd_64, Crt2KernelTimings, NttTables, ScratchBuf, CRT2_FLUSH_COLS, EPSILON_GOLD,
    HALF_P_GOLD, INV_P1_MOD_P2_C, INV_P1_MOD_P2_HI, M_CRT, M_CRT_HALF, P1, P2, T1, T2,
};
#[cfg(test)]
use super::{center_i64_mod_p1, center_i64_mod_p2, ntt_inv_64};
use crate::clock::Instant;
use crate::field::{F, P};
use crate::ring::{Rq, D};
use core::arch::x86_64::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Columns transformed and accumulated per block (divides `CRT2_FLUSH_COLS`).
const COLB: usize = 64;
/// Chunks per lane group (one chunk per 32-bit lane).
const LANES: usize = 16;
/// Slots across both primes (`0..64` mod `P1`, `64..128` mod `P2`).
const SLOTS: usize = 2 * D;
/// Columns between two exact CRT reconstructions (see the module bound).
pub const CRT_COLS: usize = 131_072;
/// Largest number of `(row, limb)` streams kept in registers by one kernel call.
const MAX_TILE: usize = 12;

const _: () = assert!(CRT2_FLUSH_COLS.is_multiple_of(COLB));
const _: () = assert!(CRT_COLS.is_multiple_of(CRT2_FLUSH_COLS));
const _: () = assert!((CRT_COLS as u128) * (1u128 << 37) < (P1 as u128) * (P2 as u128) / 2);

/// 64-byte-aligned 16-lane `i32` vector (one slot of one column for 16 chunks).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct V16([i32; 16]);

/// 64-byte-aligned 8-lane `i64` accumulator.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct V8([i64; 8]);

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
// SAFETY: workers write disjoint index ranges; phases are separated by the pool's join.
unsafe impl<T> Send for SyncPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SyncPtr<T> {}

/// Whether the AVX-512 kernels may run (AVX-512F/BW/DQ present and AVX-512 not disabled).
pub fn enabled() -> bool {
    crate::simd::avx512_allowed()
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512bw")
}

/// Lane-wise `round(a * b / 2^31)` (low 32 bits), as ARMv8 `SQRDMULH`; `b` is a broadcast.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn sqrdmulh(a: __m512i, b: __m512i) -> __m512i {
    let rnd = _mm512_set1_epi64(1 << 30);
    let pe = _mm512_add_epi64(_mm512_mul_epi32(a, b), rnd);
    let po = _mm512_add_epi64(_mm512_mul_epi32(_mm512_srli_epi64::<32>(a), b), rnd);
    // Bits 31..62 of each product: low dword for even lanes, high dword for odd lanes.
    _mm512_mask_blend_epi32(
        0xAAAA,
        _mm512_srli_epi64::<31>(pe),
        _mm512_slli_epi64::<1>(po),
    )
}

/// Lane-wise `a * w - sqrdmulh(a, whi) * p` (wrapping), as the scalar twiddle product.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn mul_tw(a: __m512i, wc: __m512i, whi: __m512i, p: __m512i) -> __m512i {
    let q = sqrdmulh(a, whi);
    _mm512_sub_epi32(_mm512_mullo_epi32(a, wc), _mm512_mullo_epi32(q, p))
}

/// Lane-wise centered Barrett reduction, as the scalar `barrett_center_scalar`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn barrett_center(a: __m512i, t: &NttTables) -> __m512i {
    let p = _mm512_set1_epi32(t.p);
    let half = _mm512_set1_epi32(t.half);
    let nhalf = _mm512_set1_epi32(-t.half);
    let q = sqrdmulh(a, _mm512_set1_epi32(t.bhi));
    let r = _mm512_sub_epi32(a, _mm512_mullo_epi32(q, p));
    let r = _mm512_mask_sub_epi32(r, _mm512_cmpgt_epi32_mask(r, half), r, p);
    _mm512_mask_add_epi32(r, _mm512_cmplt_epi32_mask(r, nhalf), r, p)
}

/// In-register radix-8 forward NTT Pass 2 (layers `half = 4, 2, 1`) plus centered Barrett
/// reduction on one 8-slot sub-block `b` (`0..8`), avoiding stack spills across all 64 slots.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_subblock8(x: &mut [__m512i; 8], b: usize, t: &NttTables) {
    let p = _mm512_set1_epi32(t.p);
    let mut x0 = x[0];
    let mut x1 = x[1];
    let mut x2 = x[2];
    let mut x3 = x[3];
    let mut x4 = x[4];
    let mut x5 = x[5];
    let mut x6 = x[6];
    let mut x7 = x[7];

    // Layer 3 (half = 4).
    let wc3 = _mm512_set1_epi32(t.fwd_w[8 + b]);
    let whi3 = _mm512_set1_epi32(t.fwd_whi[8 + b]);
    let t0 = mul_tw(x4, wc3, whi3, p);
    let t1 = mul_tw(x5, wc3, whi3, p);
    let t2 = mul_tw(x6, wc3, whi3, p);
    let t3 = mul_tw(x7, wc3, whi3, p);
    x4 = _mm512_sub_epi32(x0, t0);
    x0 = _mm512_add_epi32(x0, t0);
    x5 = _mm512_sub_epi32(x1, t1);
    x1 = _mm512_add_epi32(x1, t1);
    x6 = _mm512_sub_epi32(x2, t2);
    x2 = _mm512_add_epi32(x2, t2);
    x7 = _mm512_sub_epi32(x3, t3);
    x3 = _mm512_add_epi32(x3, t3);

    // Layer 4 (half = 2).
    let wc4a = _mm512_set1_epi32(t.fwd_w[16 + 2 * b]);
    let whi4a = _mm512_set1_epi32(t.fwd_whi[16 + 2 * b]);
    let wc4b = _mm512_set1_epi32(t.fwd_w[17 + 2 * b]);
    let whi4b = _mm512_set1_epi32(t.fwd_whi[17 + 2 * b]);
    let u0 = mul_tw(x2, wc4a, whi4a, p);
    let u1 = mul_tw(x3, wc4a, whi4a, p);
    let u2 = mul_tw(x6, wc4b, whi4b, p);
    let u3 = mul_tw(x7, wc4b, whi4b, p);
    x2 = _mm512_sub_epi32(x0, u0);
    x0 = _mm512_add_epi32(x0, u0);
    x3 = _mm512_sub_epi32(x1, u1);
    x1 = _mm512_add_epi32(x1, u1);
    x6 = _mm512_sub_epi32(x4, u2);
    x4 = _mm512_add_epi32(x4, u2);
    x7 = _mm512_sub_epi32(x5, u3);
    x5 = _mm512_add_epi32(x5, u3);

    // Layer 5 (half = 1) + centered Barrett reduction.
    let k5 = 32 + 4 * b;
    let v0 = mul_tw(x1, _mm512_set1_epi32(t.fwd_w[k5]), _mm512_set1_epi32(t.fwd_whi[k5]), p);
    let v1 = mul_tw(
        x3,
        _mm512_set1_epi32(t.fwd_w[k5 + 1]),
        _mm512_set1_epi32(t.fwd_whi[k5 + 1]),
        p,
    );
    let v2 = mul_tw(
        x5,
        _mm512_set1_epi32(t.fwd_w[k5 + 2]),
        _mm512_set1_epi32(t.fwd_whi[k5 + 2]),
        p,
    );
    let v3 = mul_tw(
        x7,
        _mm512_set1_epi32(t.fwd_w[k5 + 3]),
        _mm512_set1_epi32(t.fwd_whi[k5 + 3]),
        p,
    );
    x[0] = barrett_center(_mm512_add_epi32(x0, v0), t);
    x[1] = barrett_center(_mm512_sub_epi32(x0, v0), t);
    x[2] = barrett_center(_mm512_add_epi32(x2, v1), t);
    x[3] = barrett_center(_mm512_sub_epi32(x2, v1), t);
    x[4] = barrett_center(_mm512_add_epi32(x4, v2), t);
    x[5] = barrett_center(_mm512_sub_epi32(x4, v2), t);
    x[6] = barrett_center(_mm512_add_epi32(x6, v3), t);
    x[7] = barrett_center(_mm512_sub_epi32(x6, v3), t);
}

/// NTT layers from butterfly half `half0` (twiddle index `k0`) down to half 1, followed by the
/// final centered reduction; this continues the scalar forward NTT lane by lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_layers_from(x: &mut [__m512i; D], t: &NttTables, k0: usize, half0: usize) {
    let p = _mm512_set1_epi32(t.p);
    let mut k = k0;
    let mut half = half0;
    while half >= 8 {
        let mut start = 0usize;
        while start < D {
            let wc = _mm512_set1_epi32(t.fwd_w[k]);
            let whi = _mm512_set1_epi32(t.fwd_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let tr = mul_tw(x[j + half], wc, whi, p);
                x[j] = _mm512_add_epi32(u, tr);
                x[j + half] = _mm512_sub_epi32(u, tr);
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    debug_assert_eq!(half, 4);
    for b in 0..8 {
        let sub: &mut [__m512i; 8] = (&mut x[8 * b..8 * b + 8]).try_into().unwrap();
        ntt_subblock8(sub, b, t);
    }
}

/// Linear map of the first three forward-NTT layers on a stride-8 group: after those layers
/// `x[j + 8q] = sum_i C[q][i] * x_in[j + 8i] (mod p)` for every `j < 8`, with centered `C`.
#[cfg(test)]
fn first3_matrix(t: &NttTables) -> [[i32; 8]; 8] {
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
    let mut out = [[0i32; 8]; 8];
    for q in 0..8 {
        for i in 0..8 {
            let v = c[q][i];
            out[q][i] = if v > p / 2 { (v - p) as i32 } else { v as i32 };
        }
    }
    out
}

/// 16-lane forward NTT with input reduction, identical lane by lane to the scalar forward NTT
/// with `reduce_input = true`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_fwd_reduce(x: &mut [__m512i; D], t: &NttTables) {
    for v in x.iter_mut() {
        *v = barrett_center(*v, t);
    }
    let p = _mm512_set1_epi32(t.p);
    let wc = _mm512_set1_epi32(t.fwd_w[1]);
    let whi = _mm512_set1_epi32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw(x[j + 32], wc, whi, p);
        x[j] = _mm512_add_epi32(u, tr);
        x[j + 32] = _mm512_sub_epi32(u, tr);
    }
    ntt_layers_from(x, t, 2, 16);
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
    let c = first3_matrix(t);
    let mut odd = [[0i32; 4]; 4];
    for q in 0..4 {
        let r = 2 * q;
        odd[q] = [c[r][1], c[r][3], c[r][5], c[r][7]];
    }
    First3Bits {
        w1: c[0][4],
        w2: c[0][2],
        w2_w1: c[0][6],
        w3: c[4][2],
        neg_w3_w1: c[4][6],
        odd,
    }
}

/// 16-lane forward NTT of binary vectors using the factored [`First3Bits`] butterfly tree for
/// layers 0..2 (halving masked-addition count vs the dense `8x8` map) and matching `ntt_fwd_bits`
/// bit-for-bit.
#[cfg(test)]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_fwd_bits_fast(
    lo: __m512i,
    hi: __m512i,
    x: &mut [__m512i; D],
    t: &NttTables,
    f3: &First3Bits,
) {
    let one = _mm512_set1_epi32(1);
    let v_w1 = _mm512_set1_epi32(f3.w1);
    let v_w2 = _mm512_set1_epi32(f3.w2);
    let v_w2_w1 = _mm512_set1_epi32(f3.w2_w1);
    let v_w3 = _mm512_set1_epi32(f3.w3);
    let v_neg_w3_w1 = _mm512_set1_epi32(f3.neg_w3_w1);

    for j in 0..8 {
        let k0 = _mm512_test_epi32_mask(lo, _mm512_set1_epi32(1i32 << j));
        let k1 = _mm512_test_epi32_mask(lo, _mm512_set1_epi32(1i32 << (j + 8)));
        let k2 = _mm512_test_epi32_mask(lo, _mm512_set1_epi32(1i32 << (j + 16)));
        let k3 = _mm512_test_epi32_mask(lo, _mm512_set1_epi32(1i32 << (j + 24)));
        let k4 = _mm512_test_epi32_mask(hi, _mm512_set1_epi32(1i32 << j));
        let k5 = _mm512_test_epi32_mask(hi, _mm512_set1_epi32(1i32 << (j + 8)));
        let k6 = _mm512_test_epi32_mask(hi, _mm512_set1_epi32(1i32 << (j + 16)));
        let k7 = _mm512_test_epi32_mask(hi, _mm512_set1_epi32(1i32 << (j + 24)));

        let b0 = _mm512_maskz_mov_epi32(k0, one);
        let t4 = _mm512_maskz_mov_epi32(k4, v_w1);
        let x0 = _mm512_add_epi32(b0, t4);
        let x4 = _mm512_sub_epi32(b0, t4);

        let b2_w2 = _mm512_maskz_mov_epi32(k2, v_w2);
        let u02 = _mm512_mask_add_epi32(b2_w2, k6, b2_w2, v_w2_w1);
        let b2_w3 = _mm512_maskz_mov_epi32(k2, v_w3);
        let u46 = _mm512_mask_add_epi32(b2_w3, k6, b2_w3, v_neg_w3_w1);

        let y = [
            _mm512_add_epi32(x0, u02),
            _mm512_sub_epi32(x0, u02),
            _mm512_add_epi32(x4, u46),
            _mm512_sub_epi32(x4, u46),
        ];

        for q in 0..4 {
            let c = &f3.odd[q];
            let mut v = _mm512_maskz_mov_epi32(k1, _mm512_set1_epi32(c[0]));
            v = _mm512_mask_add_epi32(v, k3, v, _mm512_set1_epi32(c[1]));
            v = _mm512_mask_add_epi32(v, k5, v, _mm512_set1_epi32(c[2]));
            v = _mm512_mask_add_epi32(v, k7, v, _mm512_set1_epi32(c[3]));
            x[j + 16 * q] = _mm512_add_epi32(y[q], v);
            x[j + 16 * q + 8] = _mm512_sub_epi32(y[q], v);
        }
    }
    ntt_layers_from(x, t, 8, 4);
}

/// 16-lane forward NTT of binary vectors: lane `l` holds the polynomial whose coefficient `k`
/// is bit `k` of `lo[l]` (`k < 32`) or bit `k - 32` of `hi[l]` (`k >= 32`). The first three
/// layers are the linear map `c3` (from [`first3_matrix`]) applied with masked additions, so
/// they need no multiplication; the intermediate values stay below `4 p` in absolute value and
/// the final centered reduction makes the output equal to the scalar forward NTT.
#[cfg(test)]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_fwd_bits(lo: __m512i, hi: __m512i, x: &mut [__m512i; D], t: &NttTables, c3: &[[i32; 8]; 8]) {
    for j in 0..8 {
        let mut km = [0 as __mmask16; 8];
        for (i, k) in km.iter_mut().enumerate() {
            let src = if i < 4 { lo } else { hi };
            *k = _mm512_test_epi32_mask(src, _mm512_set1_epi32(1i32 << (j + 8 * (i % 4))));
        }
        for q in 0..8 {
            let row = &c3[q];
            let mut v = _mm512_maskz_mov_epi32(km[0], _mm512_set1_epi32(row[0]));
            for i in 1..8 {
                v = _mm512_mask_add_epi32(v, km[i], v, _mm512_set1_epi32(row[i]));
            }
            x[j + 8 * q] = v;
        }
    }
    ntt_layers_from(x, t, 8, 4);
}

/// Transform the matrix entries `rows[rr]` (`rr < 8`, one column) and store limb `limb` of slot
/// `s` at `a_out[s * a_slot_stride + 2 * rr + limb]` for both primes.
///
/// # Safety
/// `a_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transform_a_rows(rows: &[Rq], a_out: *mut i32, a_slot_stride: usize) {
    let nrows = rows.len();
    debug_assert!((1..=8).contains(&nrows));
    // Coefficient-major transpose `tr[k][rr]`.
    let mut tr = [[0u64; 8]; D];
    for (rr, a) in rows.iter().enumerate() {
        for k in 0..D {
            tr[k][rr] = a.0[k].0;
        }
    }
    let half_p = _mm512_set1_epi64(HALF_P_GOLD as i64);
    let pp = _mm512_set1_epi64(P as i64);
    let low = _mm512_set1_epi64(0xFFFF_FFFF);
    let mut x = [_mm512_setzero_si512(); D];
    for k in 0..D {
        let v = _mm512_loadu_si512(tr[k].as_ptr() as *const _);
        // Center: `x > (P - 1) / 2` becomes `x - P`.
        let gt = _mm512_cmpgt_epu64_mask(v, half_p);
        let v = _mm512_mask_sub_epi64(v, gt, v, pp);
        // Balanced limbs `lo = (i32) v`, `hi = (v - lo) >> 32`, packed as dwords `[lo, hi]`:
        // `v - sext(lo)` is `hi * 2^32`, and adding `zext(lo)` fills the low dword.
        let sext = _mm512_srai_epi64::<32>(_mm512_slli_epi64::<32>(v));
        x[k] = _mm512_add_epi64(_mm512_sub_epi64(v, sext), _mm512_and_si512(v, low));
    }
    let mut y = x;
    let store_mask: __mmask16 = if nrows == 8 {
        0xFFFF
    } else {
        (1u16 << (2 * nrows)) - 1
    };
    ntt_fwd_reduce(&mut x, &T1);
    ntt_fwd_reduce(&mut y, &T2);
    for s in 0..D {
        _mm512_mask_storeu_epi32(a_out.add(s * a_slot_stride), store_mask, x[s]);
        _mm512_mask_storeu_epi32(a_out.add((D + s) * a_slot_stride), store_mask, y[s]);
    }
}

/// Lane-wise `v - round(v / p) * p` for `|v| < 2^63`: the `f64` quotient is within 1 of
/// `v / p`, so the result is congruent to `v` with `|result| <= 1.5 p`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn reduce_i64(v: __m512i, pv: __m512i, inv: __m512d) -> __m512i {
    let d = _mm512_mul_pd(_mm512_cvtepi64_pd(v), inv);
    let q = _mm512_cvtpd_epi64(_mm512_roundscale_pd::<0x08>(d));
    _mm512_sub_epi64(v, _mm512_mullo_epi64(q, pv))
}

// ---------------------------------------------------------------------------------------------
// Panelized byte-witness inner commitment (`[u8; 64]` rings, exact CRT flush every 512 columns)
// ---------------------------------------------------------------------------------------------

const ZERO_U8_POLY: [u8; D] = [0u8; D];
const PANELS_PER_WIN: usize = CRT2_FLUSH_COLS / COLB;
const MAX_U8_BATCH_BYTES: usize = 18 * 1024 * 1024;

/// 16-lane forward NTT on non-negative small inputs (`|x[k]| <= 255`), skipping input Barrett
/// reduction and matching `ntt_fwd_64(_, t, false)` lane by lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_fwd_u8(x: &mut [__m512i; D], t: &NttTables) {
    let p = _mm512_set1_epi32(t.p);
    let wc = _mm512_set1_epi32(t.fwd_w[1]);
    let whi = _mm512_set1_epi32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw(x[j + 32], wc, whi, p);
        x[j] = _mm512_add_epi32(u, tr);
        x[j + 32] = _mm512_sub_epi32(u, tr);
    }
    ntt_layers_from(x, t, 2, 16);
}

/// 16-lane Gentleman-Sande inverse 64-point NTT outputting canonical `[0, t.p)` per lane,
/// matching `ntt_inv_64` lane by lane for centered inputs `|x[s]| <= t.half`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
pub(super) fn ntt_inv_16x(x: &mut [__m512i; D], t: &NttTables) {
    let p = _mm512_set1_epi32(t.p);
    let zero = _mm512_setzero_si512();
    let mut half = 1usize;
    let mut k_base = 32usize;
    while half <= 16 {
        let mut k = k_base;
        let mut start = 0usize;
        while start < D {
            let wc = _mm512_set1_epi32(t.inv_w[k]);
            let whi = _mm512_set1_epi32(t.inv_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let v = x[j + half];
                x[j] = _mm512_add_epi32(u, v);
                x[j + half] = mul_tw(_mm512_sub_epi32(u, v), wc, whi, p);
            }
            start += 2 * half;
        }
        if half == 4 {
            for v in x.iter_mut() {
                *v = barrett_center(*v, t);
            }
        }
        half <<= 1;
        k_base >>= 1;
    }
    let w64 = _mm512_set1_epi32(t.inv64_w);
    let whi64 = _mm512_set1_epi32(t.inv64_whi);
    let w0 = _mm512_set1_epi32(t.inv0_w);
    let whi0 = _mm512_set1_epi32(t.inv0_whi);
    for j in 0..32 {
        let u = x[j];
        let v = x[j + 32];
        let r0 = mul_tw(_mm512_add_epi32(u, v), w64, whi64, p);
        let r1 = mul_tw(_mm512_sub_epi32(u, v), w0, whi0, p);
        x[j] = _mm512_mask_add_epi32(r0, _mm512_cmplt_epi32_mask(r0, zero), r0, p);
        x[j + 32] = _mm512_mask_add_epi32(r1, _mm512_cmplt_epi32_mask(r1, zero), r1, p);
    }
}

/// Reduce even (`ae`) and odd (`ao`) 8-lane `i64` accumulators (`|v| < 2^63`) modulo `t.p` and
/// pack the 16 centered residues in `[-t.half, +t.half]` into one 16-lane `i32` vector.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
pub(super) fn center_pair_16x(
    ae: __m512i,
    ao: __m512i,
    pv: __m512i,
    inv: __m512d,
    t: &NttTables,
) -> __m512i {
    let re = reduce_i64(ae, pv, inv);
    let ro = reduce_i64(ao, pv, inv);
    let packed = _mm512_mask_blend_epi32(0xAAAA, re, _mm512_slli_epi64::<32>(ro));
    barrett_center(packed, t)
}

/// In-place `8 x 8` matrix transpose of `u64` lanes across 8 ZMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
fn transpose_8x8_u64(r: &mut [__m512i; 8]) {
    let u0 = _mm512_unpacklo_epi64(r[0], r[1]);
    let u1 = _mm512_unpackhi_epi64(r[0], r[1]);
    let u2 = _mm512_unpacklo_epi64(r[2], r[3]);
    let u3 = _mm512_unpackhi_epi64(r[2], r[3]);
    let u4 = _mm512_unpacklo_epi64(r[4], r[5]);
    let u5 = _mm512_unpackhi_epi64(r[4], r[5]);
    let u6 = _mm512_unpacklo_epi64(r[6], r[7]);
    let u7 = _mm512_unpackhi_epi64(r[6], r[7]);

    let v0 = _mm512_shuffle_i64x2::<0x88>(u0, u2);
    let v2 = _mm512_shuffle_i64x2::<0xDD>(u0, u2);
    let v1 = _mm512_shuffle_i64x2::<0x88>(u1, u3);
    let v3 = _mm512_shuffle_i64x2::<0xDD>(u1, u3);
    let v4 = _mm512_shuffle_i64x2::<0x88>(u4, u6);
    let v6 = _mm512_shuffle_i64x2::<0xDD>(u4, u6);
    let v5 = _mm512_shuffle_i64x2::<0x88>(u5, u7);
    let v7 = _mm512_shuffle_i64x2::<0xDD>(u5, u7);

    r[0] = _mm512_shuffle_i64x2::<0x88>(v0, v4);
    r[4] = _mm512_shuffle_i64x2::<0xDD>(v0, v4);
    r[1] = _mm512_shuffle_i64x2::<0x88>(v1, v5);
    r[5] = _mm512_shuffle_i64x2::<0xDD>(v1, v5);
    r[2] = _mm512_shuffle_i64x2::<0x88>(v2, v6);
    r[6] = _mm512_shuffle_i64x2::<0xDD>(v2, v6);
    r[3] = _mm512_shuffle_i64x2::<0x88>(v3, v7);
    r[7] = _mm512_shuffle_i64x2::<0xDD>(v3, v7);
}

/// Reconstruct 8 chunks' canonical residue `(s_lo + 2^32 s_hi) mod P in [0, P)` from 8 lanes of
/// `(r1_lo, k_lo)` and `(r1_hi, k_hi)` where `k = (r2 - r1) * P1^{-1} mod P2 in [0, P2)`.
#[inline]
#[target_feature(enable = "avx512f")]
fn crt_half_to_mod_p_8x(
    r1_lo_256: __m256i,
    k_lo_256: __m256i,
    r1_hi_256: __m256i,
    k_hi_256: __m256i,
    v_p1_32: __m512i,
    v_mhalf: __m512i,
    v_mcrt: __m512i,
) -> __m512i {
    let zero = _mm512_setzero_si512();
    let v_p = _mm512_set1_epi64(P as i64);
    let v_eps = _mm512_set1_epi64(EPSILON_GOLD as i64);

    let val_lo = _mm512_add_epi64(
        _mm512_cvtepi32_epi64(r1_lo_256),
        _mm512_mul_epi32(_mm512_cvtepi32_epi64(k_lo_256), v_p1_32),
    );
    let s_lo = _mm512_mask_sub_epi64(
        val_lo,
        _mm512_cmpgt_epi64_mask(val_lo, v_mhalf),
        val_lo,
        v_mcrt,
    );

    let val_hi = _mm512_add_epi64(
        _mm512_cvtepi32_epi64(r1_hi_256),
        _mm512_mul_epi32(_mm512_cvtepi32_epi64(k_hi_256), v_p1_32),
    );
    let s_hi = _mm512_mask_sub_epi64(
        val_hi,
        _mm512_cmpgt_epi64_mask(val_hi, v_mhalf),
        val_hi,
        v_mcrt,
    );

    let hi_top = _mm512_srai_epi64::<32>(s_hi);
    let b0 = _mm512_slli_epi64::<32>(s_hi);
    let t32 = _mm512_slli_epi64::<32>(hi_top);
    let t31 = _mm512_sub_epi64(_mm512_slli_epi64::<5>(hi_top), hi_top);
    let a0 = _mm512_add_epi64(_mm512_add_epi64(s_lo, t32), t31);
    let a0_u = _mm512_mask_add_epi64(a0, _mm512_cmplt_epi64_mask(a0, zero), a0, v_p);
    let s1 = _mm512_add_epi64(a0_u, b0);
    let s2 = _mm512_mask_add_epi64(s1, _mm512_cmplt_epu64_mask(s1, a0_u), s1, v_eps);
    _mm512_mask_sub_epi64(s2, _mm512_cmpge_epu64_mask(s2, v_p), s2, v_p)
}

/// Add canonical `delta` (`< P`) into `dst` (`< P`) across 8 `u64` lanes modulo `P`.
#[inline]
#[target_feature(enable = "avx512f")]
fn add_mod_p_8x(dst: __m512i, delta: __m512i, v_p: __m512i, v_eps: __m512i) -> __m512i {
    let s1 = _mm512_add_epi64(dst, delta);
    let s2 = _mm512_mask_add_epi64(s1, _mm512_cmplt_epu64_mask(s1, dst), s1, v_eps);
    _mm512_mask_sub_epi64(s2, _mm512_cmpge_epu64_mask(s2, v_p), s2, v_p)
}

/// Run inverse NTTs + 16-lane Garner CRT on centered `(r1_lo, r1_hi, r2_lo, r2_hi)` for one row
/// of up to 16 chunks (`nch <= 16`) and add the exact ring sums into `dst_row_ptrs[0..nch]`.
///
/// # Safety
/// Each pointer in `dst_row_ptrs[..nch]` must point to a valid, disjoint `[F; D]`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
pub(super) unsafe fn crt_flush_row_16x(
    r1_lo: &mut [__m512i; D],
    r1_hi: &mut [__m512i; D],
    r2_lo: &mut [__m512i; D],
    r2_hi: &mut [__m512i; D],
    dst_row_ptrs: &[*mut [F; D]; LANES],
    nch: usize,
) {
    ntt_inv_16x(r1_lo, &T1);
    ntt_inv_16x(r1_hi, &T1);
    ntt_inv_16x(r2_lo, &T2);
    ntt_inv_16x(r2_hi, &T2);

    let zero = _mm512_setzero_si512();
    let v_inv_c = _mm512_set1_epi32(INV_P1_MOD_P2_C);
    let v_inv_hi = _mm512_set1_epi32(INV_P1_MOD_P2_HI);
    let v_p2 = _mm512_set1_epi32(P2);
    let v_p1_32 = _mm512_set1_epi32(P1);
    let v_mhalf = _mm512_set1_epi64(M_CRT_HALF as i64);
    let v_mcrt = _mm512_set1_epi64(M_CRT as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_eps = _mm512_set1_epi64(EPSILON_GOLD as i64);

    let n_lo = nch.min(8);
    let n_hi = nch.saturating_sub(8);

    for k0 in (0..D).step_by(8) {
        let mut blk_lo = [_mm512_setzero_si512(); 8];
        let mut blk_hi = [_mm512_setzero_si512(); 8];
        for dk in 0..8 {
            let k = k0 + dk;
            let d_lo = _mm512_sub_epi32(r2_lo[k], r1_lo[k]);
            let kl = mul_tw(d_lo, v_inv_c, v_inv_hi, v_p2);
            let kl_pos = _mm512_mask_add_epi32(kl, _mm512_cmplt_epi32_mask(kl, zero), kl, v_p2);

            let d_hi = _mm512_sub_epi32(r2_hi[k], r1_hi[k]);
            let kh = mul_tw(d_hi, v_inv_c, v_inv_hi, v_p2);
            let kh_pos = _mm512_mask_add_epi32(kh, _mm512_cmplt_epi32_mask(kh, zero), kh, v_p2);

            blk_lo[dk] = crt_half_to_mod_p_8x(
                _mm512_castsi512_si256(r1_lo[k]),
                _mm512_castsi512_si256(kl_pos),
                _mm512_castsi512_si256(r1_hi[k]),
                _mm512_castsi512_si256(kh_pos),
                v_p1_32,
                v_mhalf,
                v_mcrt,
            );
            if n_hi > 0 {
                blk_hi[dk] = crt_half_to_mod_p_8x(
                    _mm512_extracti64x4_epi64::<1>(r1_lo[k]),
                    _mm512_extracti64x4_epi64::<1>(kl_pos),
                    _mm512_extracti64x4_epi64::<1>(r1_hi[k]),
                    _mm512_extracti64x4_epi64::<1>(kh_pos),
                    v_p1_32,
                    v_mhalf,
                    v_mcrt,
                );
            }
        }
        transpose_8x8_u64(&mut blk_lo);
        for (l, &delta) in blk_lo.iter().enumerate().take(n_lo) {
            let dp = ((*dst_row_ptrs[l]).as_mut_ptr() as *mut u64).add(k0) as *mut __m512i;
            let cur = _mm512_loadu_si512(dp);
            _mm512_storeu_si512(dp, add_mod_p_8x(cur, delta, v_p, v_eps));
        }
        if n_hi > 0 {
            transpose_8x8_u64(&mut blk_hi);
            for (l, &delta) in blk_hi.iter().enumerate().take(n_hi) {
                let dp = ((*dst_row_ptrs[8 + l]).as_mut_ptr() as *mut u64).add(k0) as *mut __m512i;
                let cur = _mm512_loadu_si512(dp);
                _mm512_storeu_si512(dp, add_mod_p_8x(cur, delta, v_p, v_eps));
            }
        }
    }
}

/// Transpose 8 bytes `[k0..k0+8]` from each of 8 byte slices into four 128-bit registers holding
/// `[b_k(c0..c7) | b_{k+1}(c0..c7)]`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transpose_8x8_u8_half(ptrs: &[*const u8], k0: usize) -> [__m128i; 4] {
    let r0 = _mm_loadl_epi64(ptrs[0].add(k0) as *const __m128i);
    let r1 = _mm_loadl_epi64(ptrs[1].add(k0) as *const __m128i);
    let r2 = _mm_loadl_epi64(ptrs[2].add(k0) as *const __m128i);
    let r3 = _mm_loadl_epi64(ptrs[3].add(k0) as *const __m128i);
    let r4 = _mm_loadl_epi64(ptrs[4].add(k0) as *const __m128i);
    let r5 = _mm_loadl_epi64(ptrs[5].add(k0) as *const __m128i);
    let r6 = _mm_loadl_epi64(ptrs[6].add(k0) as *const __m128i);
    let r7 = _mm_loadl_epi64(ptrs[7].add(k0) as *const __m128i);

    let a0 = _mm_unpacklo_epi8(r0, r1);
    let a1 = _mm_unpacklo_epi8(r2, r3);
    let a2 = _mm_unpacklo_epi8(r4, r5);
    let a3 = _mm_unpacklo_epi8(r6, r7);

    let b0 = _mm_unpacklo_epi16(a0, a1);
    let b1 = _mm_unpackhi_epi16(a0, a1);
    let b2 = _mm_unpacklo_epi16(a2, a3);
    let b3 = _mm_unpackhi_epi16(a2, a3);

    [
        _mm_unpacklo_epi32(b0, b2),
        _mm_unpackhi_epi32(b0, b2),
        _mm_unpacklo_epi32(b1, b3),
        _mm_unpackhi_epi32(b1, b3),
    ]
}

/// Sub-tile width for byte-witness transforms (`64 * 17 * 64 B = 69.6 KiB` per prime, coprime
/// slot stride to avoid 4 KiB L1D set-aliasing across slots).
const U8_COL_TILE: usize = 16;
const U8_Z_STRIDE: usize = U8_COL_TILE + 1;
/// Anti-aliasing padding (`64 B` = one cache line) added to `COLB * ns` per matrix slot.
const A_STRIDE_PAD: usize = 16;

/// Gather and transpose `n_cols` (`<= U8_COL_TILE`) columns of up to 16 byte-witness chunks once,
/// run the 16-lane forward NTT for both primes, and store slot `s` at `z_p1[s * U8_Z_STRIDE + col]`
/// and `z_p2[s * U8_Z_STRIDE + col]`.
///
/// # Safety
/// `z_p1` and `z_p2` must each be valid for `D * U8_Z_STRIDE` aligned `V16` writes.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_u8_z_tile_dual(
    f: &[[u8; D]],
    m: usize,
    r: usize,
    g: usize,
    c0: usize,
    n_cols: usize,
    z_p1: *mut V16,
    z_p2: *mut V16,
) {
    let mut x1 = [_mm512_setzero_si512(); D];
    for col in 0..n_cols {
        let ptrs: [*const u8; LANES] = core::array::from_fn(|l| {
            let chunk = g * LANES + l;
            if chunk < r {
                f[chunk * m + c0 + col].as_ptr()
            } else {
                ZERO_U8_POLY.as_ptr()
            }
        });
        for blk in 0..8 {
            let k0 = blk * 8;
            let lo = transpose_8x8_u8_half(&ptrs[0..8], k0);
            let hi = transpose_8x8_u8_half(&ptrs[8..16], k0);
            for p in 0..4 {
                x1[k0 + 2 * p] = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(lo[p], hi[p]));
                x1[k0 + 2 * p + 1] = _mm512_cvtepu8_epi32(_mm_unpackhi_epi64(lo[p], hi[p]));
            }
        }
        let mut x2 = x1;
        ntt_fwd_u8(&mut x1, &T1);
        ntt_fwd_u8(&mut x2, &T2);
        for s in 0..D {
            _mm512_store_si512(z_p1.add(s * U8_Z_STRIDE + col) as *mut _, x1[s]);
            _mm512_store_si512(z_p2.add(s * U8_Z_STRIDE + col) as *mut _, x2[s]);
        }
    }
}

/// [`mac_tile`] variant supporting `zero_first` (initializing accumulators to zero on the first
/// panel of a window instead of loading prior memory contents).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn mac_tile_panel<const R: usize>(
    z: *const V16,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V8,
    zero_first: bool,
    reduce_p: Option<i32>,
) {
    let mut ae = [_mm512_setzero_si512(); R];
    let mut ao = [_mm512_setzero_si512(); R];
    if !zero_first {
        for j in 0..R {
            ae[j] = _mm512_load_si512(acc.add(2 * j) as *const _);
            ao[j] = _mm512_load_si512(acc.add(2 * j + 1) as *const _);
        }
    }
    for c in 0..n_cols {
        let ze = _mm512_load_si512(z.add(c) as *const _);
        let zo = _mm512_srli_epi64::<32>(ze);
        let ap = a.add(c * a_col_stride);
        for j in 0..R {
            let av = _mm512_set1_epi32(*ap.add(j));
            ae[j] = _mm512_add_epi64(ae[j], _mm512_mul_epi32(ze, av));
            ao[j] = _mm512_add_epi64(ao[j], _mm512_mul_epi32(zo, av));
        }
    }
    if let Some(p) = reduce_p {
        let pv = _mm512_set1_epi64(p as i64);
        let inv = _mm512_set1_pd(1.0 / p as f64);
        for j in 0..R {
            ae[j] = reduce_i64(ae[j], pv, inv);
            ao[j] = reduce_i64(ao[j], pv, inv);
        }
    }
    for j in 0..R {
        _mm512_store_si512(acc.add(2 * j) as *mut _, ae[j]);
        _mm512_store_si512(acc.add(2 * j + 1) as *mut _, ao[j]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_panel_dyn(
    w: usize,
    z: *const V16,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V8,
    zero_first: bool,
    reduce_p: Option<i32>,
) {
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile_panel::<$n>(z, a, a_col_stride, n_cols, acc, zero_first, reduce_p),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
}

/// Center all `D` slots x `ns` streams of `local_acc` (`[slot][stream][parity]`) modulo `t.p` and
/// store into `centered_out` (`[stream][slot]`, `ns * D` vectors).
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn center_acc_prime_16x(
    local_acc: *const V8,
    ns: usize,
    t: &NttTables,
    centered_out: *mut V16,
) {
    let pv = _mm512_set1_epi64(t.p as i64);
    let inv = _mm512_set1_pd(1.0 / t.p as f64);
    for s in 0..D {
        let base = local_acc.add(s * ns * 2);
        for st in 0..ns {
            let ae = _mm512_load_si512(base.add(2 * st) as *const _);
            let ao = _mm512_load_si512(base.add(2 * st + 1) as *const _);
            let c = center_pair_16x(ae, ao, pv, inv, t);
            _mm512_store_si512(centered_out.add(st * D + s) as *mut _, c);
        }
    }
}

/// Panelized AVX-512 byte-witness inner commitment `t[i][row] = sum_col A[row, col] * f[i * m + col]`
/// (`f` entries in `[0, 255]^64`), exact modulo `P` for every thread count.
pub fn inner_u8_commits<E>(
    kappa: usize,
    m: usize,
    r: usize,
    expand: E,
    f: &[[u8; D]],
    threads: usize,
    timing: bool,
) -> (Vec<Vec<Rq>>, Crt2KernelTimings)
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    assert!(enabled(), "AVX-512 CRT kernels unavailable");
    assert_eq!(f.len(), m * r, "witness length must equal m * r");
    let mut timings = Crt2KernelTimings::default();
    if r == 0 || m == 0 || kappa == 0 {
        return (vec![vec![Rq::zero(); kappa]; r], timings);
    }
    let threads = threads.max(1);
    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(8);
    let n_wins = m.div_ceil(CRT2_FLUSH_COLS);

    let a_col_stride = ns;
    let a_slot_stride = COLB * ns + A_STRIDE_PAD;
    let a_panel_elems = SLOTS * a_slot_stride;
    let a_win_elems = PANELS_PER_WIN * a_panel_elems;
    let a_win_bytes = a_win_elems * core::mem::size_of::<i32>();
    let max_b_wins = if groups >= 2 * threads {
        1
    } else {
        (MAX_U8_BATCH_BYTES / a_win_bytes.max(1)).clamp(1, n_wins)
    };

    let mut a_batch = ScratchBuf::<i32>::new_uninit(max_b_wins * a_win_elems);
    // Centered per-window `(w, g, prime)` `[stream][slot]` buffer (`ns * D` `V16`s per `(w, g, prime)`).
    let centered_stride = ns * D;
    let mut centered_buf =
        ScratchBuf::<V16>::new_uninit(max_b_wins * groups * 2 * centered_stride);
    // Main-thread per-worker scratch (`z_p1`, `z_p2`, `local_acc_p1`, `local_acc_p2`).
    let max_mac_workers = threads.min((max_b_wins * groups).max(1));
    let worker_z_stride = 2 * D * U8_Z_STRIDE;
    let worker_acc_stride = 2 * D * ns * 2;
    let mut z_scratch = ScratchBuf::<V16>::new_uninit(max_mac_workers * worker_z_stride);
    let mut acc_scratch = ScratchBuf::<V8>::new_uninit(max_mac_workers * worker_acc_stride);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];

    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();

    let a_ptr = SyncPtr(a_batch.as_mut_ptr());
    let c_ptr = SyncPtr(centered_buf.as_mut_ptr());
    let z_scr_ptr = SyncPtr(z_scratch.as_mut_ptr());
    let acc_scr_ptr = SyncPtr(acc_scratch.as_mut_ptr());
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

    let mut win0 = 0usize;
    while win0 < n_wins {
        let b_wins = max_b_wins.min(n_wins - win0);

        // Phase 1: expand and NTT-transform `A` for all `b_wins` windows (`<= 512` cols each).
        let base_col = win0 * CRT2_FLUSH_COLS;
        let total_cols = ((win0 + b_wins) * CRT2_FLUSH_COLS).min(m) - base_col;
        let exp_total = total_cols * row_groups;
        let next_exp = AtomicUsize::new(0);
        let next_exp_ref = &next_exp;
        let t_exp = timing.then(Instant::now);
        crate::pool::broadcast(threads.min(exp_total.max(1)), |_, _| {
            let mut rows = [Rq::zero(); 8];
            loop {
                let idx = next_exp_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= exp_total {
                    break;
                }
                let batch_col = idx / row_groups;
                let row0 = (idx % row_groups) * 8;
                let abs_col = base_col + batch_col;
                let w = batch_col / CRT2_FLUSH_COLS;
                let w_col = batch_col % CRT2_FLUSH_COLS;
                let p = w_col / COLB;
                let col = w_col % COLB;
                let nrows = (kappa - row0).min(8);
                for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                    *dst = expand(row0 + rr, abs_col);
                }
                let panel_base = (w * PANELS_PER_WIN + p) * a_panel_elems;
                // SAFETY: AVX-512 checked; each `(w, p, col, row0)` writes disjoint stream lanes.
                unsafe {
                    transform_a_rows(
                        &rows[..nrows],
                        a_ptr.get().add(panel_base + col * a_col_stride + 2 * row0),
                        a_slot_stride,
                    );
                }
            }
        });
        if let Some(t0) = t_exp {
            timings.a_exp_s += t0.elapsed().as_secs_f64();
        }

        // Phase 2: per-`(w, g)` shared byte transpose + dual-prime witness NTT + MAC + centering.
        let mac_tasks = b_wins * groups;
        let mac_workers = threads.min(mac_tasks.max(1));
        let next_mac = AtomicUsize::new(0);
        let next_mac_ref = &next_mac;
        let z_ns_ref = &z_ns_sum;
        let mac_ns_ref = &mac_ns_sum;
        let t_work = timing.then(Instant::now);
        crate::pool::broadcast(mac_workers, |tid, _| {
            // SAFETY: `tid < mac_workers <= max_mac_workers` owns disjoint scratch slices.
            let z_p1 = unsafe { z_scr_ptr.get().add(tid * worker_z_stride) };
            let z_p2 = unsafe { z_p1.add(D * U8_Z_STRIDE) };
            let acc_p1 = unsafe { acc_scr_ptr.get().add(tid * worker_acc_stride) };
            let acc_p2 = unsafe { acc_p1.add(D * ns * 2) };
            let mut local_z_ns = 0u64;
            let mut local_mac_ns = 0u64;
            loop {
                let task = next_mac_ref.fetch_add(1, Ordering::Relaxed);
                if task >= mac_tasks {
                    break;
                }
                let w = task / groups;
                let g = task % groups;
                let w_c0 = (win0 + w) * CRT2_FLUSH_COLS;
                let w_cols = CRT2_FLUSH_COLS.min(m - w_c0);
                let n_panels = w_cols.div_ceil(COLB);
                let mut zero_acc = true;

                for p in 0..n_panels {
                    let p_c0 = w_c0 + p * COLB;
                    let n_cols = COLB.min(w_c0 + w_cols - p_c0);
                    let mut c_off = 0usize;
                    while c_off < n_cols {
                        let sub_n = U8_COL_TILE.min(n_cols - c_off);
                        let tz = timing.then(Instant::now);
                        // SAFETY: AVX-512 checked; `z_p1` and `z_p2` are exclusive to `tid`.
                        unsafe {
                            transform_u8_z_tile_dual(
                                f,
                                m,
                                r,
                                g,
                                p_c0 + c_off,
                                sub_n,
                                z_p1,
                                z_p2,
                            );
                        }
                        if let Some(t0) = tz {
                            local_z_ns += t0.elapsed().as_nanos() as u64;
                        }

                        let tm = timing.then(Instant::now);
                        let a_base_p1 = unsafe {
                            a_ptr
                                .get()
                                .add((w * PANELS_PER_WIN + p) * a_panel_elems + c_off * a_col_stride)
                        };
                        let a_base_p2 = unsafe { a_base_p1.add(D * a_slot_stride) };
                        for s in 0..D {
                            for &(lo, hi) in tiles.iter() {
                                // SAFETY: AVX-512 checked; `z_p1/p2` and `acc_p1/p2` belong to `tid`.
                                unsafe {
                                    mac_tile_panel_dyn(
                                        hi - lo,
                                        z_p1.add(s * U8_Z_STRIDE),
                                        a_base_p1.add(s * a_slot_stride + lo),
                                        a_col_stride,
                                        sub_n,
                                        acc_p1.add((s * ns + lo) * 2),
                                        zero_acc,
                                        None,
                                    );
                                    mac_tile_panel_dyn(
                                        hi - lo,
                                        z_p2.add(s * U8_Z_STRIDE),
                                        a_base_p2.add(s * a_slot_stride + lo),
                                        a_col_stride,
                                        sub_n,
                                        acc_p2.add((s * ns + lo) * 2),
                                        zero_acc,
                                        None,
                                    );
                                }
                            }
                        }
                        zero_acc = false;
                        if let Some(t0) = tm {
                            local_mac_ns += t0.elapsed().as_nanos() as u64;
                        }
                        c_off += sub_n;
                    }
                }

                let tm = timing.then(Instant::now);
                let base_task = (w * groups + g) * 2;
                // SAFETY: AVX-512 checked; `(w, g)` owns `base_task` and `base_task + 1`.
                unsafe {
                    center_acc_prime_16x(
                        acc_p1,
                        ns,
                        &T1,
                        c_ptr.get().add(base_task * centered_stride),
                    );
                    center_acc_prime_16x(
                        acc_p2,
                        ns,
                        &T2,
                        c_ptr.get().add((base_task + 1) * centered_stride),
                    );
                }
                if let Some(t0) = tm {
                    local_mac_ns += t0.elapsed().as_nanos() as u64;
                }
            }
            if timing {
                z_ns_ref.fetch_add(local_z_ns, Ordering::Relaxed);
                mac_ns_ref.fetch_add(local_mac_ns, Ordering::Relaxed);
            }
        });

        // Phase 3: lock-free 16-lane inverse NTT + Garner CRT flush per `(g, row)`.
        let flush_tasks = groups * kappa;
        let flush_workers = threads.min(flush_tasks.max(1));
        let next_fl = AtomicUsize::new(0);
        let next_fl_ref = &next_fl;
        let flush_ns_ref = &flush_ns_sum;
        crate::pool::broadcast(flush_workers, |_, _| {
            let mut r1_lo = [V16([0; 16]); D];
            let mut r1_hi = [V16([0; 16]); D];
            let mut r2_lo = [V16([0; 16]); D];
            let mut r2_hi = [V16([0; 16]); D];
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
                for w in 0..b_wins {
                    let c_p1 = ((w * groups + g) * 2) * centered_stride + (2 * row) * D;
                    let c_p2 = ((w * groups + g) * 2 + 1) * centered_stride + (2 * row) * D;
                    // SAFETY: AVX-512 checked; `centered_buf` is read-only in Phase 3 and `V16`
                    // has identical 64-byte size and alignment to `__m512i`.
                    unsafe {
                        let p1_lo = c_ptr.get().add(c_p1);
                        let p2_lo = c_ptr.get().add(c_p2);
                        core::ptr::copy_nonoverlapping(p1_lo, r1_lo.as_mut_ptr(), D);
                        core::ptr::copy_nonoverlapping(p1_lo.add(D), r1_hi.as_mut_ptr(), D);
                        core::ptr::copy_nonoverlapping(p2_lo, r2_lo.as_mut_ptr(), D);
                        core::ptr::copy_nonoverlapping(p2_lo.add(D), r2_hi.as_mut_ptr(), D);
                        crt_flush_row_16x(
                            &mut *(r1_lo.as_mut_ptr() as *mut [__m512i; D]),
                            &mut *(r1_hi.as_mut_ptr() as *mut [__m512i; D]),
                            &mut *(r2_lo.as_mut_ptr() as *mut [__m512i; D]),
                            &mut *(r2_hi.as_mut_ptr() as *mut [__m512i; D]),
                            &dst_row_ptrs,
                            nch,
                        );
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
        if let Some(t0) = t_work {
            timings.work_s += t0.elapsed().as_secs_f64();
        }

        win0 += b_wins;
    }

    if timing {
        let eff_mac = threads.min((max_b_wins.min(n_wins) * groups).max(1)) as f64;
        let eff_fl = threads.min((groups * kappa).max(1)) as f64;
        timings.z_fwd_s = (z_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_mac;
        timings.mac_s = (mac_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_mac;
        timings.flush_s = (flush_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_fl;
    }

    let out = t_acc
        .into_iter()
        .map(|ti| ti.into_iter().map(Rq).collect())
        .collect();
    (out, timings)
}

// ---------------------------------------------------------------------------------------------
// Quarter-tiled binary inner commitment (`col_masks`, zero-multiply full-NTT chunk LUT)
// ---------------------------------------------------------------------------------------------

const CRT_WINS: usize = CRT_COLS / CRT2_FLUSH_COLS;
/// Non-zero column tile width for binary commitments (`COLB = 64`), matching a full panel so
/// each 16-slot quarter sweeps its `60 KiB` accumulator slice once per panel instead of 4 times.
const BITS_Z_TILE: usize = COLB;
const BITS_Z_STRIDE: usize = BITS_Z_TILE + 1;
/// Entries per 16-slot quarter for `12` 5-bit chunks (`32` entries each) plus `1` 4-bit top chunk
/// (`16` entries): `400 * 64 B = 25.0 KiB` per quarter fits in L1D across all panels of a window.
const BITS_LUT5_ENTRIES: usize = 12 * 32 + 16;

/// Precomputed full-64-slot forward NTT table for 5-bit binary chunks (4 quarters of 16 slots),
/// together with a 16-entry `q * p` table indexed by the 4-bit two's-complement quotient `q in [-6, 6]`.
struct BitsNttLut5 {
    quarters: Box<[[V16; BITS_LUT5_ENTRIES]; 4]>,
    vp_lut: V16,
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

fn build_bits_ntt_lut5(t: &NttTables) -> BitsNttLut5 {
    let mut basis = [[0i32; D]; D];
    for (bit, dst) in basis.iter_mut().enumerate() {
        dst[bit] = 1;
        ntt_fwd_64(dst, t, false);
    }
    let mut quarters = Box::new([[V16([0; 16]); BITS_LUT5_ENTRIES]; 4]);
    for c in 0..12 {
        let off = c * 32;
        for v in 1..32usize {
            let lsb = v.trailing_zeros() as usize;
            let prev = v & (v - 1);
            let b = &basis[5 * c + lsb];
            for q in 0..4 {
                for sl in 0..16 {
                    quarters[q][off + v].0[sl] =
                        center_add_mod(quarters[q][off + prev].0[sl], b[16 * q + sl], t.p, t.half);
                }
            }
        }
    }
    let off = 12 * 32;
    for v in 1..16usize {
        let lsb = v.trailing_zeros() as usize;
        let prev = v & (v - 1);
        let b = &basis[60 + lsb];
        for q in 0..4 {
            for sl in 0..16 {
                quarters[q][off + v].0[sl] =
                    center_add_mod(quarters[q][off + prev].0[sl], b[16 * q + sl], t.p, t.half);
            }
        }
    }
    let p = t.p;
    let vp_lut = V16([
        0, p, 2 * p, 3 * p, 4 * p, 5 * p, 6 * p, 7 * p, -8 * p, -7 * p, -6 * p, -5 * p, -4 * p,
        -3 * p, -2 * p, -p,
    ]);
    BitsNttLut5 { quarters, vp_lut }
}

fn bits_ntt_luts() -> &'static [BitsNttLut5; 2] {
    static LUTS: OnceLock<[BitsNttLut5; 2]> = OnceLock::new();
    LUTS.get_or_init(|| [build_bits_ntt_lut5(&T1), build_bits_ntt_lut5(&T2)])
}

/// In-register `16 x 16` transpose of 32-bit lanes (`r[row][col] -> r[col][row]`).
#[inline]
#[target_feature(enable = "avx512f")]
fn transpose_16x16_epi32(r: &mut [__m512i; 16]) {
    let mut a = [_mm512_setzero_si512(); 16];
    for i in 0..8 {
        a[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        a[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    let mut b = [_mm512_setzero_si512(); 16];
    for q in 0..4 {
        b[4 * q] = _mm512_unpacklo_epi64(a[4 * q], a[4 * q + 2]);
        b[4 * q + 1] = _mm512_unpackhi_epi64(a[4 * q], a[4 * q + 2]);
        b[4 * q + 2] = _mm512_unpacklo_epi64(a[4 * q + 1], a[4 * q + 3]);
        b[4 * q + 3] = _mm512_unpackhi_epi64(a[4 * q + 1], a[4 * q + 3]);
    }
    for c in 0..4 {
        let t0 = _mm512_shuffle_i32x4::<0x44>(b[c], b[4 + c]);
        let t1 = _mm512_shuffle_i32x4::<0xEE>(b[c], b[4 + c]);
        let t2 = _mm512_shuffle_i32x4::<0x44>(b[8 + c], b[12 + c]);
        let t3 = _mm512_shuffle_i32x4::<0xEE>(b[8 + c], b[12 + c]);
        r[c] = _mm512_shuffle_i32x4::<0x88>(t0, t2);
        r[4 + c] = _mm512_shuffle_i32x4::<0xDD>(t0, t2);
        r[8 + c] = _mm512_shuffle_i32x4::<0x88>(t1, t3);
        r[12 + c] = _mm512_shuffle_i32x4::<0xDD>(t1, t3);
    }
}

/// Scan one 512-column window of `col_masks` once for chunk group `g`, skipping all-zero columns
/// and packing the raw `16` chunk `u64` masks (`2` `V16`s per non-zero column, unused lanes zeroed)
/// for reuse across both CRT primes.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn extract_bits_window_16x(
    masks: *const u64,
    r: usize,
    g: usize,
    w_c0: usize,
    w_cols: usize,
    nch: usize,
    packed_win: *mut V16,
    col_idx_win: &mut [u8; CRT2_FLUSH_COLS],
    panel_nnz: &mut [u8; PANELS_PER_WIN],
) -> usize {
    let m_lo: __mmask8 = if nch >= 8 { 0xFF } else { ((1u16 << nch) - 1) as u8 };
    let m_hi: __mmask8 = if nch >= 16 {
        0xFF
    } else if nch > 8 {
        ((1u16 << (nch - 8)) - 1) as u8
    } else {
        0
    };

    let n_panels = w_cols.div_ceil(COLB);
    let mut total_nnz = 0usize;
    for p in 0..n_panels {
        let p_c0 = w_c0 + p * COLB;
        let n_cols = COLB.min(w_c0 + w_cols - p_c0);
        let panel_packed = packed_win.add(p * COLB * 2);
        let panel_idx_base = p * COLB;
        let mut nnz = 0usize;
        for col in 0..n_cols {
            let base = masks.add((p_c0 + col) * r + g * LANES);
            let q0 = _mm512_maskz_loadu_epi64(m_lo, base as *const _);
            let q1 = _mm512_maskz_loadu_epi64(m_hi, base.add(8) as *const _);
            let any = _mm512_or_si512(q0, q1);
            if _mm512_test_epi64_mask(any, any) == 0 {
                continue;
            }
            _mm512_store_si512(panel_packed.add(2 * nnz) as *mut _, q0);
            _mm512_store_si512(panel_packed.add(2 * nnz + 1) as *mut _, q1);
            col_idx_win[panel_idx_base + nnz] = col as u8;
            nnz += 1;
        }
        panel_nnz[p] = nnz as u8;
        total_nnz += nnz;
    }
    total_nnz
}

/// Evaluate the 16 NTT slots `[16 * q .. 16 * q + 16]` for `sub_n` (`<= BITS_Z_TILE`) non-zero
/// binary columns via the 5-bit chunk LUT and unclamped shift-add Barrett reduction (zero
/// multiplies, exact mod `p` with `|z| < 0.5002 p`), storing into `z_q` (`16 * BITS_Z_STRIDE`).
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transform_bits_quarter_lut(
    masks_panel: *const u64,
    sub_n: usize,
    nch: usize,
    lut_q: &[V16; BITS_LUT5_ENTRIES],
    vp_lut: __m512i,
    z_q: *mut V16,
) {
    let zero = _mm512_setzero_si512();
    let bias = _mm512_set1_epi32(1 << 27);
    let tbl = lut_q.as_ptr();
    for k in 0..sub_n {
        let mp = masks_panel.add(k * LANES);
        let mut r = [zero; LANES];
        for (l, dst) in r.iter_mut().enumerate().take(nch) {
            let m = *mp.add(l);
            if m == 0 {
                continue;
            }
            let s0 = _mm512_add_epi32(
                _mm512_load_si512(tbl.add((m & 31) as usize) as *const _),
                _mm512_load_si512(tbl.add(32 + ((m >> 5) & 31) as usize) as *const _),
            );
            let s1 = _mm512_add_epi32(
                _mm512_load_si512(tbl.add(64 + ((m >> 10) & 31) as usize) as *const _),
                _mm512_load_si512(tbl.add(96 + ((m >> 15) & 31) as usize) as *const _),
            );
            let s2 = _mm512_add_epi32(
                _mm512_load_si512(tbl.add(128 + ((m >> 20) & 31) as usize) as *const _),
                _mm512_load_si512(tbl.add(160 + ((m >> 25) & 31) as usize) as *const _),
            );
            let s3 = _mm512_add_epi32(
                _mm512_load_si512(tbl.add(192 + ((m >> 30) & 31) as usize) as *const _),
                _mm512_load_si512(tbl.add(224 + ((m >> 35) & 31) as usize) as *const _),
            );
            let s4 = _mm512_add_epi32(
                _mm512_load_si512(tbl.add(256 + ((m >> 40) & 31) as usize) as *const _),
                _mm512_load_si512(tbl.add(288 + ((m >> 45) & 31) as usize) as *const _),
            );
            let s5 = _mm512_add_epi32(
                _mm512_load_si512(tbl.add(320 + ((m >> 50) & 31) as usize) as *const _),
                _mm512_load_si512(tbl.add(352 + ((m >> 55) & 31) as usize) as *const _),
            );
            let s6 = _mm512_load_si512(tbl.add(384 + (m >> 60) as usize) as *const _);
            let s01 = _mm512_add_epi32(s0, s1);
            let s23 = _mm512_add_epi32(s2, s3);
            let s456 = _mm512_add_epi32(_mm512_add_epi32(s4, s5), s6);
            let s = _mm512_add_epi32(_mm512_add_epi32(s01, s23), s456);
            // `|s| <= 6.5 (p - 1)`, so `s + (s >> 2) + 2^27` fits in `i32` and `q in [-6, +6]`.
            let t = _mm512_add_epi32(s, _mm512_srai_epi32::<2>(s));
            let q = _mm512_srai_epi32::<28>(_mm512_add_epi32(t, bias));
            *dst = _mm512_sub_epi32(s, _mm512_permutexvar_epi32(q, vp_lut));
        }
        transpose_16x16_epi32(&mut r);
        for (s_local, &zv) in r.iter().enumerate() {
            _mm512_store_si512(z_q.add(s_local * BITS_Z_STRIDE + k) as *mut _, zv);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_sparse<const R: usize>(
    z: *const V16,
    a: *const i32,
    a_col_stride: usize,
    col_idx: &[u8],
    acc: *mut V8,
    zero_first: bool,
    reduce_p: Option<i32>,
) {
    let mut ae = [_mm512_setzero_si512(); R];
    let mut ao = [_mm512_setzero_si512(); R];
    if !zero_first {
        for j in 0..R {
            ae[j] = _mm512_load_si512(acc.add(2 * j) as *const _);
            ao[j] = _mm512_load_si512(acc.add(2 * j + 1) as *const _);
        }
    }
    for (k, &col_b) in col_idx.iter().enumerate() {
        let ze = _mm512_load_si512(z.add(k) as *const _);
        let zo = _mm512_srli_epi64::<32>(ze);
        let ap = a.add((col_b as usize) * a_col_stride);
        for j in 0..R {
            let av = _mm512_set1_epi32(*ap.add(j));
            ae[j] = _mm512_add_epi64(ae[j], _mm512_mul_epi32(ze, av));
            ao[j] = _mm512_add_epi64(ao[j], _mm512_mul_epi32(zo, av));
        }
    }
    if let Some(p) = reduce_p {
        let pv = _mm512_set1_epi64(p as i64);
        let inv = _mm512_set1_pd(1.0 / p as f64);
        for j in 0..R {
            ae[j] = reduce_i64(ae[j], pv, inv);
            ao[j] = reduce_i64(ao[j], pv, inv);
        }
    }
    for j in 0..R {
        _mm512_store_si512(acc.add(2 * j) as *mut _, ae[j]);
        _mm512_store_si512(acc.add(2 * j + 1) as *mut _, ao[j]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_sparse_dyn(
    w: usize,
    z: *const V16,
    a: *const i32,
    a_col_stride: usize,
    col_idx: &[u8],
    acc: *mut V8,
    zero_first: bool,
    reduce_p: Option<i32>,
) {
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile_sparse::<$n>(z, a, a_col_stride, col_idx, acc, zero_first, reduce_p),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn extract_row_and_crt_flush_16x(
    acc_p1: Option<*const V8>,
    acc_p2: Option<*const V8>,
    ns: usize,
    row: usize,
    dst_row_ptrs: &[*mut [F; D]; LANES],
    nch: usize,
) {
    let mut r1_lo = [_mm512_setzero_si512(); D];
    let mut r1_hi = [_mm512_setzero_si512(); D];
    let mut r2_lo = [_mm512_setzero_si512(); D];
    let mut r2_hi = [_mm512_setzero_si512(); D];
    if let Some(p1) = acc_p1 {
        let pv1 = _mm512_set1_epi64(P1 as i64);
        let inv1 = _mm512_set1_pd(1.0 / P1 as f64);
        for s in 0..D {
            let base = p1.add((s * ns + 2 * row) * 2);
            r1_lo[s] = center_pair_16x(
                _mm512_load_si512(base as *const _),
                _mm512_load_si512(base.add(1) as *const _),
                pv1,
                inv1,
                &T1,
            );
            r1_hi[s] = center_pair_16x(
                _mm512_load_si512(base.add(2) as *const _),
                _mm512_load_si512(base.add(3) as *const _),
                pv1,
                inv1,
                &T1,
            );
        }
    }
    if let Some(p2) = acc_p2 {
        let pv2 = _mm512_set1_epi64(P2 as i64);
        let inv2 = _mm512_set1_pd(1.0 / P2 as f64);
        for s in 0..D {
            let base = p2.add((s * ns + 2 * row) * 2);
            r2_lo[s] = center_pair_16x(
                _mm512_load_si512(base as *const _),
                _mm512_load_si512(base.add(1) as *const _),
                pv2,
                inv2,
                &T2,
            );
            r2_hi[s] = center_pair_16x(
                _mm512_load_si512(base.add(2) as *const _),
                _mm512_load_si512(base.add(3) as *const _),
                pv2,
                inv2,
                &T2,
            );
        }
    }
    crt_flush_row_16x(&mut r1_lo, &mut r1_hi, &mut r2_lo, &mut r2_hi, dst_row_ptrs, nch);
}

/// Inner binary commitment `t[i][row] = sum_col A[row, col] * b_{col, i}` for `row < kappa`,
/// `i < r`, from `col_masks[col * r + i]` (bit `k` is coefficient `k`); `expand(row, col)`
/// returns the matrix entry. Expands `A` once in 512-column L3 windows (`64`-column panels),
/// compacts non-zero column masks once per window, sweeps each 16-slot quarter across all panels
/// using a 5-bit chunk NTT LUT with dense/sparse MAC dispatch, and flushes via 16-lane inverse
/// NTT + Garner CRT. Exact modulo `P` for every thread count.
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

/// [`inner_bits_col_masks`] variant optionally collecting stage timings (`a_exp_s`, `work_s`,
/// `z_fwd_s`, `mac_s`, `flush_s`) when `timing` is true.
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
    assert!(enabled(), "AVX-512 CRT kernels unavailable");
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let mut timings = Crt2KernelTimings::default();
    let threads = threads.max(1);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];
    if m == 0 || r == 0 || kappa == 0 {
        return (t_acc, timings);
    }

    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(8);
    let n_wins = m.div_ceil(CRT2_FLUSH_COLS);
    let n_teams = if groups >= threads {
        1
    } else {
        threads.div_ceil(groups).clamp(1, n_wins).min(4)
    };

    let a_col_stride = ns;
    let a_slot_stride = COLB * ns + A_STRIDE_PAD;
    let a_panel_elems = SLOTS * a_slot_stride;
    let a_win_elems = PANELS_PER_WIN * a_panel_elems;
    let mut a_batch = ScratchBuf::<i32>::new_uninit(n_teams * a_win_elems);

    // Accumulators `[team][group][prime][slot][stream][par]` (`acc_prime_len = D * ns * 2` `V8`s).
    let acc_prime_len = D * ns * 2;
    let mut acc = ScratchBuf::<V8>::new_uninit(n_teams * groups * 2 * acc_prime_len);
    let mut gp_zero = vec![true; n_teams * groups * 2];

    // Main-thread per-worker scratch: `packed_win` (`2 * 512` `V16`s = 64 KiB) + `z_q` (`16 * 65`
    // `V16`s = 66.6 KiB), eliminating per-worker heap allocations.
    let max_mac_workers = threads.min((n_teams * groups).max(1));
    let worker_packed_elems = 2 * CRT2_FLUSH_COLS;
    let worker_zq_elems = 16 * BITS_Z_STRIDE;
    let worker_stride = worker_packed_elems + worker_zq_elems;
    let mut worker_scratch = ScratchBuf::<V16>::new_uninit(max_mac_workers * worker_stride);

    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();
    let luts = bits_ntt_luts();

    let a_ptr = SyncPtr(a_batch.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let w_scr_ptr = SyncPtr(worker_scratch.as_mut_ptr());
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

            // Phase 1: expand `b_wins` 512-column windows of `A`.
            let base_col = win0 * CRT2_FLUSH_COLS;
            let total_cols = ((win0 + b_wins) * CRT2_FLUSH_COLS).min(m) - base_col;
            let exp_total = total_cols * row_groups;
            let next_exp = AtomicUsize::new(0);
            let next_exp_ref = &next_exp;
            let t_exp = timing.then(Instant::now);
            crate::pool::broadcast(threads.min(exp_total.max(1)), |_, _| {
                let mut rows = [Rq::zero(); 8];
                loop {
                    let idx = next_exp_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= exp_total {
                        break;
                    }
                    let batch_col = idx / row_groups;
                    let row0 = (idx % row_groups) * 8;
                    let abs_col = base_col + batch_col;
                    let w = batch_col / CRT2_FLUSH_COLS;
                    let w_col = batch_col % CRT2_FLUSH_COLS;
                    let p = w_col / COLB;
                    let col = w_col % COLB;
                    let nrows = (kappa - row0).min(8);
                    for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                        *dst = expand(row0 + rr, abs_col);
                    }
                    let panel_base = (w * PANELS_PER_WIN + p) * a_panel_elems;
                    // SAFETY: AVX-512 checked; disjoint `(w, p, col, row0)` writes.
                    unsafe {
                        transform_a_rows(
                            &rows[..nrows],
                            a_ptr.get().add(panel_base + col * a_col_stride + 2 * row0),
                            a_slot_stride,
                        );
                    }
                }
            });
            if let Some(t0) = t_exp {
                timings.a_exp_s += t0.elapsed().as_secs_f64();
            }

            // Phase 2: shared bit extraction per `(w, g)` + L1D-tiled `z_q` + sparse MAC for both primes.
            let mac_tasks = b_wins * groups;
            let mac_workers = threads.min(mac_tasks.max(1));
            let next_mac = AtomicUsize::new(0);
            let next_mac_ref = &next_mac;
            let z_ns_ref = &z_ns_sum;
            let mac_ns_ref = &mac_ns_sum;
            let t_work = timing.then(Instant::now);
            crate::pool::broadcast(mac_workers, |tid, _| {
                // SAFETY: `tid < mac_workers <= max_mac_workers` owns a disjoint slice.
                let packed_win = unsafe { w_scr_ptr.get().add(tid * worker_stride) };
                let z_q = unsafe { packed_win.add(worker_packed_elems) };
                let mut col_idx_win = [0u8; CRT2_FLUSH_COLS];
                let mut panel_nnz = [0u8; PANELS_PER_WIN];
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

                    let tz0 = timing.then(Instant::now);
                    // SAFETY: AVX-512 checked; `masks_ptr` covers `m * r`; `packed_win` belongs to `tid`.
                    let total_win_nnz = unsafe {
                        extract_bits_window_16x(
                            masks_ptr.get(),
                            r,
                            g,
                            w_c0,
                            w_cols,
                            nch,
                            packed_win,
                            &mut col_idx_win,
                            &mut panel_nnz,
                        )
                    };
                    if let Some(t0) = tz0 {
                        local_z_ns += t0.elapsed().as_nanos() as u64;
                    }
                    if total_win_nnz == 0 {
                        continue;
                    }

                    let last_nz_p = (0..n_panels)
                        .rev()
                        .find(|&p| panel_nnz[p] > 0)
                        .expect("total_win_nnz > 0");

                    for prime in 0..2 {
                        let acc_idx = (w * groups + g) * 2 + prime;
                        let p_i32 = if prime == 0 { P1 } else { P2 };
                        let slot_off = prime * D;
                        let lut_p = &luts[prime];
                        // SAFETY: AVX-512 checked; `vp_lut` is 64-byte aligned.
                        let vp_lut =
                            unsafe { _mm512_load_si512(lut_p.vp_lut.0.as_ptr() as *const _) };
                        // SAFETY: `(w, g, prime)` uniquely owns `acc_idx` in `gp_zero` and `acc`.
                        let init_zero = unsafe { *zero_ptr.get().add(acc_idx) };
                        let acc_slice = unsafe { acc_ptr.get().add(acc_idx * acc_prime_len) };

                        for q in 0..4 {
                            let lut_q = &lut_p.quarters[q];
                            let mut zero_q = init_zero;
                            for p in 0..n_panels {
                                let nnz = panel_nnz[p] as usize;
                                if nnz == 0 {
                                    continue;
                                }
                                let n_cols_p = COLB.min(w_cols - p * COLB);
                                let red = (p == last_nz_p).then_some(p_i32);
                                let a_panel_ptr = unsafe {
                                    a_ptr.get().add(
                                        (w * PANELS_PER_WIN + p) * a_panel_elems
                                            + slot_off * a_slot_stride,
                                    )
                                };
                                let masks_panel =
                                    unsafe { packed_win.add(p * COLB * 2) as *const u64 };
                                let tz = timing.then(Instant::now);
                                // SAFETY: AVX-512 checked; `z_q` is private to `tid`.
                                unsafe {
                                    transform_bits_quarter_lut(
                                        masks_panel,
                                        nnz,
                                        nch,
                                        lut_q,
                                        vp_lut,
                                        z_q,
                                    );
                                }
                                if let Some(t0) = tz {
                                    local_z_ns += t0.elapsed().as_nanos() as u64;
                                }

                                let tm_t = timing.then(Instant::now);
                                let dense = nnz == n_cols_p;
                                let idx_slice = &col_idx_win[p * COLB..p * COLB + nnz];
                                for s_local in 0..16 {
                                    let s = 16 * q + s_local;
                                    for &(lo, hi) in tiles.iter() {
                                        // SAFETY: AVX-512 checked; disjoint `acc_slice` per `acc_idx`.
                                        unsafe {
                                            if dense {
                                                mac_tile_panel_dyn(
                                                    hi - lo,
                                                    z_q.add(s_local * BITS_Z_STRIDE),
                                                    a_panel_ptr.add(s * a_slot_stride + lo),
                                                    a_col_stride,
                                                    nnz,
                                                    acc_slice.add((s * ns + lo) * 2),
                                                    zero_q,
                                                    red,
                                                );
                                            } else {
                                                mac_tile_sparse_dyn(
                                                    hi - lo,
                                                    z_q.add(s_local * BITS_Z_STRIDE),
                                                    a_panel_ptr.add(s * a_slot_stride + lo),
                                                    a_col_stride,
                                                    idx_slice,
                                                    acc_slice.add((s * ns + lo) * 2),
                                                    zero_q,
                                                    red,
                                                );
                                            }
                                        }
                                    }
                                }
                                if let Some(t0) = tm_t {
                                    local_mac_ns += t0.elapsed().as_nanos() as u64;
                                }
                                zero_q = false;
                            }
                        }
                        // SAFETY: `(w, g, prime)` uniquely owns `gp_zero[acc_idx]`.
                        unsafe { *zero_ptr.get().add(acc_idx) = false };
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

        // Phase 3: lock-free 16-lane inverse NTT + Garner CRT flush per `(g, row)`.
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
                    // SAFETY: AVX-512 checked; `acc` is read-only during Phase 3.
                    unsafe {
                        let p1 =
                            (!z1).then(|| acc_ptr.get().add(idx_p1 * acc_prime_len) as *const V8);
                        let p2 =
                            (!z2).then(|| acc_ptr.get().add(idx_p2 * acc_prime_len) as *const V8);
                        extract_row_and_crt_flush_16x(p1, p2, ns, row, &dst_row_ptrs, nch);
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

// ---------------------------------------------------------------------------------------------
// Products of full-size ring elements with a small-coefficient witness (16-lane AVX-512)
// ---------------------------------------------------------------------------------------------

const ZERO_I16_POLY: [i16; D] = [0i16; D];
const SMALL_Z_STRIDE: usize = COLB + 1;

/// Largest `sum over columns of max_i ||y_{i, col}||_1` between two exact CRT reconstructions
/// of [`rows_times_small_witness`]: with `|limb| <= 2^31`, every coefficient of an exact limb sum
/// is at most `2^31 * sum ||y||_1` in absolute value, which must stay within `(P1 * P2 - 1) / 2`.
pub const SMALL_L1_BUDGET: u64 = (((P1 as u64) * (P2 as u64) - 1) / 2) >> 31;

/// Per-block witness bounds for [`rows_times_small_witness`]: entry `b` is the largest over
/// chunks `i < r` of `sum_{col in block b} ||y_{i, col}||_1`. Returns `None` when a single
/// `COLB`-column block exceeds [`SMALL_L1_BUDGET`].
pub fn small_witness_block_l1(
    y: &[[i16; D]],
    r: usize,
    m: usize,
    threads: usize,
) -> Option<Vec<u64>> {
    let n_blocks = m.div_ceil(COLB);
    let parts = crate::pool::par_map_range(threads, n_blocks, |lo, hi| {
        let mut out = Vec::with_capacity(hi - lo);
        for b in lo..hi {
            let c_lo = b * COLB;
            let c_hi = (c_lo + COLB).min(m);
            let mut worst = 0u64;
            for i in 0..r {
                let lo_i = (i * m + c_lo).min(y.len());
                let hi_i = (i * m + c_hi).min(y.len());
                let s: u64 = y[lo_i..hi_i]
                    .iter()
                    .map(|p| p.iter().map(|v| v.unsigned_abs() as u64).sum::<u64>())
                    .sum();
                worst = worst.max(s);
            }
            out.push(worst);
        }
        out
    });
    let bounds: Vec<u64> = parts.into_iter().flatten().collect();
    bounds.iter().all(|&b| b <= SMALL_L1_BUDGET).then_some(bounds)
}

/// Transpose 8 signed `i16` coefficients `[k0..k0+8]` from 8 witness chunks into 8 128-bit rows.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transpose_8x8_i16_half(ptrs: &[*const i16], k0: usize) -> [__m128i; 8] {
    let r0 = _mm_loadu_si128(ptrs[0].add(k0) as *const __m128i);
    let r1 = _mm_loadu_si128(ptrs[1].add(k0) as *const __m128i);
    let r2 = _mm_loadu_si128(ptrs[2].add(k0) as *const __m128i);
    let r3 = _mm_loadu_si128(ptrs[3].add(k0) as *const __m128i);
    let r4 = _mm_loadu_si128(ptrs[4].add(k0) as *const __m128i);
    let r5 = _mm_loadu_si128(ptrs[5].add(k0) as *const __m128i);
    let r6 = _mm_loadu_si128(ptrs[6].add(k0) as *const __m128i);
    let r7 = _mm_loadu_si128(ptrs[7].add(k0) as *const __m128i);

    let u0 = _mm_unpacklo_epi16(r0, r1);
    let u1 = _mm_unpackhi_epi16(r0, r1);
    let u2 = _mm_unpacklo_epi16(r2, r3);
    let u3 = _mm_unpackhi_epi16(r2, r3);
    let u4 = _mm_unpacklo_epi16(r4, r5);
    let u5 = _mm_unpackhi_epi16(r4, r5);
    let u6 = _mm_unpacklo_epi16(r6, r7);
    let u7 = _mm_unpackhi_epi16(r6, r7);

    let v0 = _mm_unpacklo_epi32(u0, u2);
    let v1 = _mm_unpackhi_epi32(u0, u2);
    let v2 = _mm_unpacklo_epi32(u4, u6);
    let v3 = _mm_unpackhi_epi32(u4, u6);
    let v4 = _mm_unpacklo_epi32(u1, u3);
    let v5 = _mm_unpackhi_epi32(u1, u3);
    let v6 = _mm_unpacklo_epi32(u5, u7);
    let v7 = _mm_unpackhi_epi32(u5, u7);

    [
        _mm_unpacklo_epi64(v0, v2),
        _mm_unpackhi_epi64(v0, v2),
        _mm_unpacklo_epi64(v1, v3),
        _mm_unpackhi_epi64(v1, v3),
        _mm_unpacklo_epi64(v4, v6),
        _mm_unpackhi_epi64(v4, v6),
        _mm_unpacklo_epi64(v5, v7),
        _mm_unpackhi_epi64(v5, v7),
    ]
}

/// Transform `run` columns `c0 + col0 ..` of the 16 witness chunks `g * 16 .. g * 16 + 16`
/// (missing chunks and entries beyond `y` are zero) modulo both primes, storing slot `s` of
/// column `col` at `z_out[s * SMALL_Z_STRIDE + col]` (`s < 2 D`, primes `P1` then `P2`).
///
/// # Safety
/// `z_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_small_z_cols(
    y: &[[i16; D]],
    r: usize,
    m: usize,
    g: usize,
    c0: usize,
    col0: usize,
    run: usize,
    z_out: *mut V16,
) {
    let mut x1 = [_mm512_setzero_si512(); D];
    for col in col0..col0 + run {
        let ptrs: [*const i16; LANES] = core::array::from_fn(|l| {
            let i = g * LANES + l;
            let idx = i * m + c0 + col;
            if i < r && idx < y.len() {
                y[idx].as_ptr()
            } else {
                ZERO_I16_POLY.as_ptr()
            }
        });
        for blk in 0..8 {
            let k0 = blk * 8;
            let lo = transpose_8x8_i16_half(&ptrs[0..8], k0);
            let hi = transpose_8x8_i16_half(&ptrs[8..16], k0);
            for dk in 0..8 {
                let v256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo[dk]), hi[dk]);
                x1[k0 + dk] = _mm512_cvtepi16_epi32(v256);
            }
        }
        let mut x2 = x1;
        // `i16` coefficients lie strictly inside `[-half, +half]`, so input Barrett reduction is
        // the exact identity and `ntt_fwd_u8` matches `ntt_fwd_reduce` bit-for-bit.
        ntt_fwd_u8(&mut x1, &T1);
        ntt_fwd_u8(&mut x2, &T2);
        for s in 0..D {
            _mm512_store_si512(z_out.add(s * SMALL_Z_STRIDE + col) as *mut _, x1[s]);
            _mm512_store_si512(z_out.add((D + s) * SMALL_Z_STRIDE + col) as *mut _, x2[s]);
        }
    }
}

/// `out[i * n_rows + a] = sum_c entry(a, c) * y_i[c]` in `R_q` for every chunk `i < r` of `y`
/// (chunk `i` is `y[i * m ..]`, at most `m` elements) and every row `a < n_rows`, where
/// `entry(a, c)` is the full-size ring element of row `a` at chunk-local column `c < m`.
/// `block_l1` comes from [`small_witness_block_l1`] for the same `(y, r, m)`.
///
/// Chunks occupy the 32-bit lanes of 16-chunk ZMM groups: double-buffered `COLB`-column blocks of
/// witness chunks and 8-row matrix groups are transformed in parallel while the previous block is
/// multiplied out with `vpmuldq`, and exact limb sums are recovered via 16-lane vectorized inverse
/// NTT + Garner CRT before `sum ||y||_1` would exceed [`SMALL_L1_BUDGET`].
pub fn rows_times_small_witness<E>(
    n_rows: usize,
    y: &[[i16; D]],
    r: usize,
    m: usize,
    block_l1: &[u64],
    entry: E,
    threads: usize,
) -> Vec<Rq>
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    assert!(enabled(), "AVX-512 CRT kernels unavailable");
    let threads = threads.max(1);
    let n_blocks = m.div_ceil(COLB);
    assert_eq!(block_l1.len(), n_blocks, "one witness bound per block");
    if m == 0 || r == 0 || n_rows == 0 {
        return vec![Rq::zero(); r * n_rows];
    }
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; n_rows]; r];

    let ns = 2 * n_rows;
    let groups = r.div_ceil(LANES);
    let row_groups = n_rows.div_ceil(8);

    let a_col_stride = ns;
    let a_slot_stride = COLB * ns + A_STRIDE_PAD;
    let a_set = SLOTS * a_slot_stride;
    let mut a_buf = ScratchBuf::<i32>::new_uninit(2 * a_set);

    let z_set = groups * SLOTS * SMALL_Z_STRIDE;
    let mut z_buf = ScratchBuf::<V16>::new_uninit(2 * z_set);

    let mut acc = ScratchBuf::<V8>::new_uninit(groups * SLOTS * ns * 2);

    let a_ptr = SyncPtr(a_buf.as_mut_ptr());
    let z_ptr = SyncPtr(z_buf.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let t_ptrs: Vec<SyncPtr<[F; D]>> = t_acc
        .iter_mut()
        .map(|ti| SyncPtr(ti.as_mut_ptr()))
        .collect();
    let t_ptrs = &t_ptrs;

    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();
    let slot_parts = (threads * 4).div_ceil(groups).clamp(1, SLOTS);
    let slot_chunk = SLOTS.div_ceil(slot_parts);
    let slot_parts = SLOTS.div_ceil(slot_chunk);
    let n_tasks = groups * slot_parts;

    let split = |n_cols: usize| -> (usize, Vec<(usize, usize)>) {
        let n_z = groups * n_cols;
        let n_items = n_z + n_cols * row_groups;
        let weight = |i: usize| if i < n_z { 4u64 } else { 5u64 };
        let total: u64 = 4 * n_z as u64 + 5 * (n_items - n_z) as u64;
        let mut ranges = Vec::with_capacity(n_tasks);
        let mut i = 0usize;
        let mut cum = 0u64;
        for k in 0..n_tasks {
            let lo = i;
            let target = total * (k as u64 + 1) / n_tasks as u64;
            while i < n_items && cum + weight(i) / 2 < target {
                cum += weight(i);
                i += 1;
            }
            if k + 1 == n_tasks {
                i = n_items;
            }
            ranges.push((lo, i));
        }
        (n_z, ranges)
    };
    let full_split = split(COLB);

    let entry = &entry;
    let tiles = &tiles;
    let mut since_reduce = 0usize;
    let mut crt_used = 0u64;
    let mut zero_acc = true;

    for step in 0..=n_blocks {
        let tb = (step < n_blocks).then_some(step);
        let mb = step.checked_sub(1);
        let tail_split;
        let (n_z, ranges) = match tb {
            Some(b) if COLB.min(m - b * COLB) < COLB => {
                tail_split = split(m - b * COLB);
                (tail_split.0, &tail_split.1)
            }
            _ => (full_split.0, &full_split.1),
        };
        let mut reduce = false;
        let zero_this_block = zero_acc;
        if let Some(b) = mb {
            since_reduce += COLB.min(m - b * COLB);
            reduce = since_reduce >= CRT2_FLUSH_COLS;
            crt_used += block_l1[b];
        }
        crate::pool::par_map(threads, n_tasks, |task| {
            if let Some(b) = tb {
                let c0 = b * COLB;
                let n_cols = COLB.min(m - c0);
                let set = b % 2;
                let (lo, hi) = ranges[task];
                let mut item = lo;
                while item < hi {
                    if item < n_z {
                        let g = item / n_cols;
                        let col0 = item % n_cols;
                        let g_end = ((g + 1) * n_cols).min(hi).min(n_z);
                        let run = g_end - item;
                        // SAFETY: AVX-512 checked; this task alone writes `col0..col0 + run` of `(set, g)`.
                        unsafe {
                            transform_small_z_cols(
                                y,
                                r,
                                m,
                                g,
                                c0,
                                col0,
                                run,
                                z_ptr.get().add(set * z_set + g * SLOTS * SMALL_Z_STRIDE),
                            );
                        }
                        item = g_end;
                    } else {
                        let col = (item - n_z) / row_groups;
                        let row0 = ((item - n_z) % row_groups) * 8;
                        let nrows = (n_rows - row0).min(8);
                        let mut rows = [Rq::zero(); 8];
                        for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                            *dst = entry(row0 + rr, c0 + col);
                        }
                        // SAFETY: AVX-512 checked; this item alone writes streams `2*row0..2*(row0+nrows)`.
                        unsafe {
                            transform_a_rows(
                                &rows[..nrows],
                                a_ptr.get().add(set * a_set + col * a_col_stride + 2 * row0),
                                a_slot_stride,
                            );
                        }
                        item += 1;
                    }
                }
            }
            if let Some(b) = mb {
                let n_cols = COLB.min(m - b * COLB);
                let set = b % 2;
                let g = task / slot_parts;
                let sp = task % slot_parts;
                for s in sp * slot_chunk..SLOTS.min((sp + 1) * slot_chunk) {
                    let reduce_p = reduce.then_some(if s < D { P1 } else { P2 });
                    for &(lo, hi) in tiles.iter() {
                        // SAFETY: AVX-512 checked; set `set` was finished in the previous join,
                        // and this task alone owns the accumulators of `(g, s)`.
                        unsafe {
                            mac_tile_panel_dyn(
                                hi - lo,
                                z_ptr.get().add(set * z_set + (g * SLOTS + s) * SMALL_Z_STRIDE),
                                a_ptr.get().add(set * a_set + s * a_slot_stride + lo),
                                a_col_stride,
                                n_cols,
                                acc_ptr.get().add(((g * SLOTS + s) * ns + lo) * 2),
                                zero_this_block,
                                reduce_p,
                            );
                        }
                    }
                }
            }
        });
        if mb.is_some() {
            zero_acc = false;
        }
        if reduce {
            since_reduce = 0;
        }
        if let Some(b) = mb {
            let last = b + 1 == n_blocks;
            if last || crt_used + block_l1[b + 1] > SMALL_L1_BUDGET {
                let flush_tasks = groups * n_rows;
                let next_fl = AtomicUsize::new(0);
                let next_fl_ref = &next_fl;
                crate::pool::broadcast(threads.min(flush_tasks.max(1)), |_, _| loop {
                    let ft = next_fl_ref.fetch_add(1, Ordering::Relaxed);
                    if ft >= flush_tasks {
                        break;
                    }
                    let g = ft / n_rows;
                    let row = ft % n_rows;
                    let nch = LANES.min(r - g * LANES);
                    let mut dst_row_ptrs = [core::ptr::null_mut::<[F; D]>(); LANES];
                    for (l, slot) in dst_row_ptrs.iter_mut().enumerate().take(nch) {
                        // SAFETY: each `(g, row)` exclusively accesses `t_acc[g * LANES + l][row]`.
                        *slot = unsafe { t_ptrs[g * LANES + l].get().add(row) };
                    }
                    // SAFETY: AVX-512 checked; `acc` is read-only during this flush barrier.
                    unsafe {
                        let p1 = acc_ptr.get().add(g * SLOTS * ns * 2) as *const V8;
                        let p2 = p1.add(D * ns * 2);
                        extract_row_and_crt_flush_16x(
                            Some(p1),
                            Some(p2),
                            ns,
                            row,
                            &dst_row_ptrs,
                            nch,
                        );
                    }
                });
                crt_used = 0;
                since_reduce = 0;
                zero_acc = true;
            }
        }
    }

    let mut out = Vec::with_capacity(r * n_rows);
    for t_i in t_acc {
        out.extend(t_i.into_iter().map(Rq));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix(st: &mut u64) -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Lane-by-lane agreement of the vector forward NTTs with the scalar forward NTT.
    #[test]
    fn avx512_ntt_matches_scalar() {
        if !enabled() {
            return;
        }
        let mut st = 7u64;
        for t in [&T1, &T2] {
            for case in 0..6 {
                let mut lanes = [[0i32; D]; 16];
                for (l, lane) in lanes.iter_mut().enumerate() {
                    for (k, v) in lane.iter_mut().enumerate() {
                        let w = splitmix(&mut st) as u32 as i32;
                        *v = match case {
                            0 => w,
                            1 => i32::MIN + (l as i32),
                            2 => i32::MAX - (k as i32),
                            3 => {
                                if (k + l) % 2 == 0 {
                                    i32::MIN
                                } else {
                                    i32::MAX
                                }
                            }
                            _ => w >> (case * 3),
                        };
                    }
                }
                let mut x = [[0i32; 16]; D];
                for (l, lane) in lanes.iter().enumerate() {
                    for k in 0..D {
                        x[k][l] = lane[k];
                    }
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v: [__m512i; D] = core::mem::transmute(x);
                    ntt_fwd_reduce(&mut v, t);
                    core::mem::transmute::<[__m512i; D], [[i32; 16]; D]>(v)
                };
                for (l, lane) in lanes.iter().enumerate() {
                    let mut want = *lane;
                    super::super::ntt_fwd_64(&mut want, t, true);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "reduce case {case} lane {l} slot {s}");
                    }
                }
            }
            for case in 0..4 {
                let mut lo = [0u32; 16];
                let mut hi = [0u32; 16];
                for l in 0..16 {
                    let w = splitmix(&mut st);
                    let w = match case {
                        0 => w,
                        1 => u64::MAX,
                        2 => 0,
                        _ => 1u64 << (l * 4 + 3),
                    };
                    lo[l] = w as u32;
                    hi[l] = (w >> 32) as u32;
                }
                // SAFETY: features checked above.
                let (got, got_fast) = unsafe {
                    let mut v = [_mm512_setzero_si512(); D];
                    let mut vf = [_mm512_setzero_si512(); D];
                    let lo_v = _mm512_loadu_si512(lo.as_ptr() as *const _);
                    let hi_v = _mm512_loadu_si512(hi.as_ptr() as *const _);
                    ntt_fwd_bits(lo_v, hi_v, &mut v, t, &first3_matrix(t));
                    ntt_fwd_bits_fast(lo_v, hi_v, &mut vf, t, &build_first3_bits(t));
                    (
                        core::mem::transmute::<[__m512i; D], [[i32; 16]; D]>(v),
                        core::mem::transmute::<[__m512i; D], [[i32; 16]; D]>(vf),
                    )
                };
                assert_eq!(got, got_fast, "ntt_fwd_bits_fast mismatch case {case}");
                for l in 0..16 {
                    let w = (lo[l] as u64) | ((hi[l] as u64) << 32);
                    let mut want = [0i32; D];
                    for (k, v) in want.iter_mut().enumerate() {
                        *v = ((w >> k) & 1) as i32;
                    }
                    super::super::ntt_fwd_64(&mut want, t, false);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "bits case {case} lane {l} slot {s}");
                    }
                }
            }
        }
    }

    /// The commitment equals the schoolbook sum mod `P` for random and extreme matrices and
    /// masks, odd shapes, and several thread counts, including more than `CRT2_FLUSH_COLS`
    /// columns (lane reductions) with all-ones masks and maximal limbs.
    #[test]
    fn avx512_inner_matches_schoolbook() {
        if !enabled() {
            return;
        }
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
                    let a = entry(11, row, col, case);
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
            (15usize, 70usize, 19usize),
            (3, 9, 1),
            (8, 130, 33),
            (15, 1100, 5),
            (16, 1100, 17),
        ];
        for (si, &(kappa, m, r)) in shapes.iter().enumerate() {
            for case in 0..5 {
                let mut st = 99 + si as u64 * 13 + case as u64;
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
                    .map(|v| if case == 1 { u64::MAX } else { v })
                    .collect();
                let want = schoolbook(kappa, m, r, case, &masks);
                for th in [1usize, 3, 16] {
                    let got = inner_bits_col_masks(
                        kappa,
                        m,
                        r,
                        |row, col| entry(11, row, col, case),
                        &masks,
                        th,
                    );
                    assert!(got == want, "kappa={kappa} m={m} r={r} case={case} th={th}");
                }
            }
        }
    }

    #[test]
    fn avx512_quarter_tile_bits_matches_scalar_ntt() {
        if !enabled() {
            return;
        }
        let mut st = 0x711E_5120_ABCD_EF01u64;
        let luts = bits_ntt_luts();
        for nch in [1usize, 7, 8, 9, 15, 16] {
            let m = 23usize;
            let r = nch + 3;
            let mut col_masks = vec![0u64; m * r];
            for col in 0..m {
                if col % 5 == 2 {
                    continue;
                }
                for i in 0..r {
                    col_masks[col * r + i] = match (col + i) % 4 {
                        0 => splitmix(&mut st),
                        1 => u64::MAX,
                        2 => 1u64 << ((col * 7 + i * 11) % 64),
                        _ => 0,
                    };
                }
            }
            let mut packed = vec![V16([0; 16]); 2 * CRT2_FLUSH_COLS];
            let mut col_idx = [0u8; CRT2_FLUSH_COLS];
            let mut panel_nnz = [0u8; PANELS_PER_WIN];
            let nnz = unsafe {
                extract_bits_window_16x(
                    col_masks.as_ptr(),
                    r,
                    0,
                    0,
                    m,
                    nch,
                    packed.as_mut_ptr(),
                    &mut col_idx,
                    &mut panel_nnz,
                )
            };
            assert_eq!(nnz, panel_nnz[0] as usize);
            let mut z_q = [V16([0; 16]); 16 * BITS_Z_STRIDE];
            for (prime, t) in [&T1, &T2].into_iter().enumerate() {
                let lut_p = &luts[prime];
                let vp_lut = unsafe { _mm512_load_si512(lut_p.vp_lut.0.as_ptr() as *const _) };
                let bound = t.half + 25_000;
                for q in 0..4 {
                    unsafe {
                        transform_bits_quarter_lut(
                            packed.as_ptr() as *const u64,
                            nnz,
                            nch,
                            &lut_p.quarters[q],
                            vp_lut,
                            z_q.as_mut_ptr(),
                        );
                    }
                    for k in 0..nnz {
                        let col = col_idx[k] as usize;
                        for l in 0..LANES {
                            let w = if l < nch { col_masks[col * r + l] } else { 0 };
                            let mut want = [0i32; D];
                            for (b, dst) in want.iter_mut().enumerate() {
                                *dst = ((w >> b) & 1) as i32;
                            }
                            super::super::ntt_fwd_64(&mut want, t, false);
                            for s_local in 0..16 {
                                let s = 16 * q + s_local;
                                let got = z_q[s_local * BITS_Z_STRIDE + k].0[l];
                                assert!(
                                    got.abs() <= bound,
                                    "bound nch={nch} prime={prime} col={col} l={l} s={s} got={got}"
                                );
                                assert_eq!(
                                    (got as i64 - want[s] as i64).rem_euclid(t.p as i64),
                                    0,
                                    "nch={nch} prime={prime} col={col} l={l} s={s} got={got} want={}",
                                    want[s]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn avx512_bits_lut5_all_chunks_and_extremes_match_ntt() {
        if !enabled() {
            return;
        }
        let luts = bits_ntt_luts();
        let f3s = [build_first3_bits(&T1), build_first3_bits(&T2)];
        // Exhaustively cover every 5-bit/4-bit chunk value plus full-width extremes and randoms.
        let mut all_masks = Vec::with_capacity(BITS_LUT5_ENTRIES + 64);
        for c in 0..12 {
            for v in 0..32u64 {
                all_masks.push(v << (5 * c));
            }
        }
        for v in 0..16u64 {
            all_masks.push(v << 60);
        }
        all_masks.push(0);
        all_masks.push(u64::MAX);
        all_masks.push(0x5555_5555_5555_5555);
        all_masks.push(0xAAAA_AAAA_AAAA_AAAA);
        let mut st = 0x512F_5B17_C0DE_1234u64;
        for _ in 0..60 {
            all_masks.push(splitmix(&mut st));
        }

        let mut z_q = [V16([0; 16]); 16 * BITS_Z_STRIDE];
        for (prime, t) in [&T1, &T2].into_iter().enumerate() {
            let lut_p = &luts[prime];
            let vp_lut = unsafe { _mm512_load_si512(lut_p.vp_lut.0.as_ptr() as *const _) };
            let bound = t.half + 25_000;
            for chunk in all_masks.chunks(LANES) {
                let mut col_buf = [0u64; LANES];
                col_buf[..chunk.len()].copy_from_slice(chunk);
                let lo_arr: [i32; LANES] = core::array::from_fn(|l| col_buf[l] as i32);
                let hi_arr: [i32; LANES] = core::array::from_fn(|l| (col_buf[l] >> 32) as i32);
                let mut ref_vecs = unsafe { [_mm512_setzero_si512(); D] };
                unsafe {
                    let lo = _mm512_loadu_si512(lo_arr.as_ptr() as *const _);
                    let hi = _mm512_loadu_si512(hi_arr.as_ptr() as *const _);
                    ntt_fwd_bits_fast(lo, hi, &mut ref_vecs, t, &f3s[prime]);
                }
                let ref_arr: [[i32; LANES]; D] = unsafe { core::mem::transmute(ref_vecs) };
                for q in 0..4 {
                    unsafe {
                        transform_bits_quarter_lut(
                            col_buf.as_ptr(),
                            1,
                            chunk.len(),
                            &lut_p.quarters[q],
                            vp_lut,
                            z_q.as_mut_ptr(),
                        );
                    }
                    for l in 0..LANES {
                        for s_local in 0..16 {
                            let s = 16 * q + s_local;
                            let got = z_q[s_local * BITS_Z_STRIDE].0[l];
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
    fn avx512_inv_center_and_u8_commits_match_schoolbook() {
        if !enabled() {
            return;
        }
        let mut st = 0x5120_BEEFu64;
        for (t, is_p1) in [(&T1, true), (&T2, false)] {
            let pv = unsafe { _mm512_set1_epi64(t.p as i64) };
            let inv = unsafe { _mm512_set1_pd(1.0 / t.p as f64) };
            for case in 0..8 {
                let mut vals = [0i64; 16];
                for (l, dst) in vals.iter_mut().enumerate() {
                    *dst = match (case + l) % 7 {
                        0 => splitmix(&mut st) as i64,
                        1 => 5_950_000_000_000_000_000,
                        2 => -5_950_000_000_000_000_000,
                        3 => i64::MAX >> 1,
                        4 => i64::MIN >> 1,
                        5 => 0,
                        _ => (splitmix(&mut st) as i64) >> 10,
                    };
                }
                let ae_arr: [i64; 8] = core::array::from_fn(|q| vals[2 * q]);
                let ao_arr: [i64; 8] = core::array::from_fn(|q| vals[2 * q + 1]);
                let got_c: [i32; 16] = unsafe {
                    let ae = _mm512_loadu_si512(ae_arr.as_ptr() as *const _);
                    let ao = _mm512_loadu_si512(ao_arr.as_ptr() as *const _);
                    core::mem::transmute(center_pair_16x(ae, ao, pv, inv, t))
                };
                for l in 0..16 {
                    let want = if is_p1 {
                        center_i64_mod_p1(vals[l])
                    } else {
                        center_i64_mod_p2(vals[l])
                    };
                    assert_eq!(got_c[l], want, "center_pair_16x p={} lane={l}", t.p);
                }
            }

            let mut lanes = [[0i32; D]; 16];
            for lane in &mut lanes {
                for v in lane.iter_mut() {
                    let raw = (splitmix(&mut st) % (t.p as u64)) as i32;
                    *v = if raw > t.half { raw - t.p } else { raw };
                }
            }
            let mut x = [[0i32; 16]; D];
            for l in 0..16 {
                for s in 0..D {
                    x[s][l] = lanes[l][s];
                }
            }
            let got_inv: [[i32; 16]; D] = unsafe {
                let mut v: [__m512i; D] = core::mem::transmute(x);
                ntt_inv_16x(&mut v, t);
                core::mem::transmute(v)
            };
            for (l, lane) in lanes.iter_mut().enumerate() {
                ntt_inv_64(lane, t);
                for s in 0..D {
                    assert_eq!(got_inv[s][l], lane[s], "ntt_inv_16x p={} lane={l} s={s}", t.p);
                }
            }
        }

        let entry = |row: usize, col: usize, case: usize| -> Rq {
            let mut s = 0x7788 ^ ((row as u64) << 32) ^ (col as u64);
            let mut a = Rq::zero();
            for (k, c) in a.0.iter_mut().enumerate() {
                *c = F(match case {
                    0 => splitmix(&mut s) % P,
                    1 => P - 1,
                    _ => [0, 1, P - 1, HALF_P_GOLD, HALF_P_GOLD + 1][(k + col) % 5],
                });
            }
            a
        };
        for &(kappa, m, r) in &[(5usize, 65usize, 1usize), (12, 576, 19), (17, 1100, 3)] {
            for case in 0..3 {
                let f: Vec<[u8; D]> = (0..m * r)
                    .map(|idx| {
                        core::array::from_fn(|k| match case {
                            0 => (splitmix(&mut st) >> 56) as u8,
                            1 => 255,
                            _ => if (idx + k) % 3 == 0 { 0 } else { 255 },
                        })
                    })
                    .collect();
                let mut want = vec![vec![Rq::zero(); kappa]; r];
                for (i, w_i) in want.iter_mut().enumerate() {
                    for (row, dst) in w_i.iter_mut().enumerate() {
                        let mut acc = [F::ZERO; D];
                        for col in 0..m {
                            let u64s = f[i * m + col].map(|b| b as u64);
                            entry(row, col, case).mac_small(&u64s, &mut acc);
                        }
                        *dst = Rq(acc);
                    }
                }
                for th in [1usize, 3, 16] {
                    let (got, _) = inner_u8_commits(
                        kappa,
                        m,
                        r,
                        |row, col| entry(row, col, case),
                        &f,
                        th,
                        true,
                    );
                    assert!(got == want, "u8 avx512 kappa={kappa} m={m} r={r} case={case} th={th}");
                }
            }
        }
    }

    #[test]
    fn avx512_small_witness_matches_schoolbook_and_avx2() {
        if !enabled() {
            return;
        }
        let entry = |a: usize, col: usize, case: usize| -> Rq {
            let mut st = 0x5125_AA11 ^ ((a as u64) << 32) ^ (col as u64);
            let mut r = Rq::zero();
            for (k, c) in r.0.iter_mut().enumerate() {
                *c = F(match case {
                    0 => splitmix(&mut st) % P,
                    1 => P - 1,
                    2 => HALF_P_GOLD + ((k + a + col) as u64 % 2),
                    _ => [0, 1, P - 1, HALF_P_GOLD, HALF_P_GOLD + 1, 1u64 << 63][(k + col) % 6],
                });
            }
            r
        };
        let shapes: [(usize, usize, usize, usize, i16); 6] = [
            (9, 19, 70, 1300, 300),
            (3, 1, 5, 5, 32_767),
            (17, 33, 130, 4200, 1200),
            (5, 16, 64, 1024, 2000),
            (4, 3, 1100, 3300, 500),
            (7, 18, 3, 50, i16::MIN),
        ];
        for (si, &(n_rows, r, m, n, bound)) in shapes.iter().enumerate() {
            for case in 0..3 {
                let mut st = 0x9988_7766 + si as u64 * 31 + case as u64;
                let y: Vec<[i16; D]> = (0..n)
                    .map(|idx| {
                        core::array::from_fn(|k| {
                            if bound == i16::MIN {
                                return match (idx + k) % 4 {
                                    0 => i16::MIN,
                                    1 => i16::MAX,
                                    2 => 0,
                                    _ => -1,
                                };
                            }
                            if case == 1 {
                                return if (idx + k) % 2 == 0 { bound } else { -bound };
                            }
                            let span = 2 * (bound as u64) + 1;
                            ((splitmix(&mut st) % span) as i64 - bound as i64) as i16
                        })
                    })
                    .collect();
                let block_l1 =
                    small_witness_block_l1(&y, r, m, 4).expect("test shape fits SMALL_L1_BUDGET");
                let mut want = vec![Rq::zero(); r * n_rows];
                for i in 0..r {
                    let lo = (i * m).min(y.len());
                    let len = (y.len() - lo).min(m);
                    for a in 0..n_rows {
                        let dst = &mut want[i * n_rows + a].0;
                        for c in 0..len {
                            let e = entry(a, c, case);
                            let w = &y[lo + c];
                            for (b, &wb) in w.iter().enumerate() {
                                if wb == 0 {
                                    continue;
                                }
                                let wf = if wb < 0 {
                                    F(P - wb.unsigned_abs() as u64)
                                } else {
                                    F(wb as u64)
                                };
                                for k in 0..D {
                                    let prod = e.0[k].mul(wf);
                                    if k + b < D {
                                        dst[k + b] = dst[k + b].add(prod);
                                    } else {
                                        dst[k + b - D] = dst[k + b - D].sub(prod);
                                    }
                                }
                            }
                        }
                    }
                }
                let got_avx2 = super::super::avx2::rows_times_small_witness(
                    n_rows,
                    &y,
                    r,
                    m,
                    &block_l1,
                    |a, c| entry(a, c, case),
                    4,
                );
                assert!(got_avx2 == want, "avx2 ref mismatch shape {si} case {case}");
                for th in [1usize, 3, 16] {
                    let got = rows_times_small_witness(
                        n_rows,
                        &y,
                        r,
                        m,
                        &block_l1,
                        |a, c| entry(a, c, case),
                        th,
                    );
                    assert!(got == want, "avx512 small witness shape {si} case {case} th {th}");
                }
            }
        }
    }
}
