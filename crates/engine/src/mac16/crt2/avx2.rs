//! AVX2 CRT-NTT kernels for the binary inner commitment
//! `t[i][row] = sum_col A[row, col] * b_{col, i}` with `b_{col, i} in {0, 1}^64` given as
//! column-major bitmasks.
//!
//! Layout: chunks are processed in groups of 8, one chunk per 32-bit lane. The forward NTT of
//! a binary column runs on 8 chunks at once; each matrix entry is split into balanced 32-bit
//! limbs and 4 rows x 2 limbs share one 8-lane NTT. The multiply-accumulate step broadcasts one
//! transformed matrix limb and multiplies it by the even and odd chunk lanes of `z` with
//! `vpmuldq` (signed 32 x 32 -> 64), accumulating into `i64` lanes that stay in registers across
//! a column block.
//!
//! Exactness. Forward NTT outputs are centered (`|x| <= (P_i - 1) / 2`), so one product is at
//! most `((P_i - 1) / 2)^2 < 1.16e16`. Every `CRT2_FLUSH_COLS = 512` columns each `i64` lane is
//! folded modulo its prime via `2^32 == C_i (mod P_i)` twice, reducing any `|v| < 2^63` to
//! `|x| < 6.7e9 < 32 P_i`, so a lane never exceeds `512 * 1.16e16 + 6.7e9 < 5.95e18 < i64::MAX`.
//! The integer limb sums need CRT recovery only once per `CRT_COLS` columns: with binary
//! coefficients and `|limb| <= 2^31`, each coefficient of an exact limb sum over `n` columns is
//! at most `n * 64 * 2^31`, and `CRT_COLS * 2^37 = 1.80e16 < P1 * P2 / 2 = 2.31e16`. The result
//! is therefore the exact sum modulo `P`, identical to every other inner-commitment path.

use super::{
    ntt_fwd_64, Crt2KernelTimings, NttTables, ScratchBuf, C1_POW32, C2_POW32, CRT2_FLUSH_COLS,
    EPSILON_GOLD, HALF_P1, HALF_P2, HALF_P_GOLD, INV_P1_MOD_P2_C, INV_P1_MOD_P2_HI, M_CRT,
    M_CRT_HALF, P1, P2, T1, T2,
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
const LANES: usize = 8;
/// Slots across both primes (`0..64` mod `P1`, `64..128` mod `P2`).
const SLOTS: usize = 2 * D;
/// Columns between two exact CRT reconstructions (see the module bound).
pub const CRT_COLS: usize = 131_072;
/// Largest number of `(row, limb)` streams kept in registers by one kernel call
/// (`2 * MAX_TILE = 12` accumulator registers out of 16 YMM registers).
const MAX_TILE: usize = 6;

const _: () = assert!(CRT2_FLUSH_COLS.is_multiple_of(COLB));
const _: () = assert!(CRT_COLS.is_multiple_of(CRT2_FLUSH_COLS));
const _: () = assert!((CRT_COLS as u128) * (1u128 << 37) < (P1 as u128) * (P2 as u128) / 2);

/// 32-byte-aligned 8-lane `i32` vector (one slot of one column for 8 chunks).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct V8([i32; 8]);

/// 32-byte-aligned 4-lane `i64` accumulator.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct V4([i64; 4]);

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

/// Whether the AVX2 kernels may run (AVX2 present on the host).
pub fn enabled() -> bool {
    crate::simd::avx2_allowed()
}

/// Lane-wise `round(a * b / 2^31)` (low 32 bits), as ARMv8 `SQRDMULH`; `b` is a broadcast.
#[inline]
#[target_feature(enable = "avx2")]
fn sqrdmulh(a: __m256i, b: __m256i) -> __m256i {
    let rnd = _mm256_set1_epi64x(1 << 30);
    let pe = _mm256_add_epi64(_mm256_mul_epi32(a, b), rnd);
    let po = _mm256_add_epi64(_mm256_mul_epi32(_mm256_shuffle_epi32::<0xF5>(a), b), rnd);
    // Bits 31..62 of each product: low dword for even lanes, high dword for odd lanes.
    _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<31>(pe), _mm256_slli_epi64::<1>(po))
}

/// Lane-wise `a * w - sqrdmulh(a, whi) * p` (wrapping), as the scalar twiddle product.
#[inline]
#[target_feature(enable = "avx2")]
fn mul_tw(a: __m256i, wc: __m256i, whi: __m256i, p: __m256i) -> __m256i {
    let q = sqrdmulh(a, whi);
    _mm256_sub_epi32(_mm256_mullo_epi32(a, wc), _mm256_mullo_epi32(q, p))
}

/// Lane-wise centered Barrett reduction, as the scalar `barrett_center_scalar`.
#[inline]
#[target_feature(enable = "avx2")]
fn barrett_center(a: __m256i, t: &NttTables) -> __m256i {
    let p = _mm256_set1_epi32(t.p);
    let half = _mm256_set1_epi32(t.half);
    let nhalf = _mm256_set1_epi32(-t.half);
    let q = sqrdmulh(a, _mm256_set1_epi32(t.bhi));
    let r = _mm256_sub_epi32(a, _mm256_mullo_epi32(q, p));
    let gt = _mm256_cmpgt_epi32(r, half);
    let r = _mm256_sub_epi32(r, _mm256_and_si256(gt, p));
    let lt = _mm256_cmpgt_epi32(nhalf, r);
    _mm256_add_epi32(r, _mm256_and_si256(lt, p))
}

/// In-register radix-8 forward NTT Pass 2 (layers `half = 4, 2, 1`) plus centered Barrett
/// reduction on one 8-slot sub-block `b` (`0..8`), keeping all 8 slot vectors in YMM registers.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_subblock8(x: &mut [__m256i; 8], b: usize, t: &NttTables) {
    let p = _mm256_set1_epi32(t.p);
    let mut x0 = x[0];
    let mut x1 = x[1];
    let mut x2 = x[2];
    let mut x3 = x[3];
    let mut x4 = x[4];
    let mut x5 = x[5];
    let mut x6 = x[6];
    let mut x7 = x[7];

    // Layer 3 (half = 4).
    let wc3 = _mm256_set1_epi32(t.fwd_w[8 + b]);
    let whi3 = _mm256_set1_epi32(t.fwd_whi[8 + b]);
    let t0 = mul_tw(x4, wc3, whi3, p);
    x4 = _mm256_sub_epi32(x0, t0);
    x0 = _mm256_add_epi32(x0, t0);
    let t1 = mul_tw(x5, wc3, whi3, p);
    x5 = _mm256_sub_epi32(x1, t1);
    x1 = _mm256_add_epi32(x1, t1);
    let t2 = mul_tw(x6, wc3, whi3, p);
    x6 = _mm256_sub_epi32(x2, t2);
    x2 = _mm256_add_epi32(x2, t2);
    let t3 = mul_tw(x7, wc3, whi3, p);
    x7 = _mm256_sub_epi32(x3, t3);
    x3 = _mm256_add_epi32(x3, t3);

    // Layer 4 (half = 2).
    let wc4a = _mm256_set1_epi32(t.fwd_w[16 + 2 * b]);
    let whi4a = _mm256_set1_epi32(t.fwd_whi[16 + 2 * b]);
    let u0 = mul_tw(x2, wc4a, whi4a, p);
    x2 = _mm256_sub_epi32(x0, u0);
    x0 = _mm256_add_epi32(x0, u0);
    let u1 = mul_tw(x3, wc4a, whi4a, p);
    x3 = _mm256_sub_epi32(x1, u1);
    x1 = _mm256_add_epi32(x1, u1);

    let wc4b = _mm256_set1_epi32(t.fwd_w[17 + 2 * b]);
    let whi4b = _mm256_set1_epi32(t.fwd_whi[17 + 2 * b]);
    let u2 = mul_tw(x6, wc4b, whi4b, p);
    x6 = _mm256_sub_epi32(x4, u2);
    x4 = _mm256_add_epi32(x4, u2);
    let u3 = mul_tw(x7, wc4b, whi4b, p);
    x7 = _mm256_sub_epi32(x5, u3);
    x5 = _mm256_add_epi32(x5, u3);

    // Layer 5 (half = 1) + centered Barrett reduction.
    let k5 = 32 + 4 * b;
    let v0 = mul_tw(x1, _mm256_set1_epi32(t.fwd_w[k5]), _mm256_set1_epi32(t.fwd_whi[k5]), p);
    x[0] = barrett_center(_mm256_add_epi32(x0, v0), t);
    x[1] = barrett_center(_mm256_sub_epi32(x0, v0), t);
    let v1 = mul_tw(
        x3,
        _mm256_set1_epi32(t.fwd_w[k5 + 1]),
        _mm256_set1_epi32(t.fwd_whi[k5 + 1]),
        p,
    );
    x[2] = barrett_center(_mm256_add_epi32(x2, v1), t);
    x[3] = barrett_center(_mm256_sub_epi32(x2, v1), t);
    let v2 = mul_tw(
        x5,
        _mm256_set1_epi32(t.fwd_w[k5 + 2]),
        _mm256_set1_epi32(t.fwd_whi[k5 + 2]),
        p,
    );
    x[4] = barrett_center(_mm256_add_epi32(x4, v2), t);
    x[5] = barrett_center(_mm256_sub_epi32(x4, v2), t);
    let v3 = mul_tw(
        x7,
        _mm256_set1_epi32(t.fwd_w[k5 + 3]),
        _mm256_set1_epi32(t.fwd_whi[k5 + 3]),
        p,
    );
    x[6] = barrett_center(_mm256_add_epi32(x6, v3), t);
    x[7] = barrett_center(_mm256_sub_epi32(x6, v3), t);
}

/// NTT layers from butterfly half `half0` (twiddle index `k0`) down to half 1, followed by the
/// final centered reduction; this continues the scalar forward NTT lane by lane.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_layers_from(x: &mut [__m256i; D], t: &NttTables, k0: usize, half0: usize) {
    let p = _mm256_set1_epi32(t.p);
    let mut k = k0;
    let mut half = half0;
    while half >= 8 {
        let mut start = 0usize;
        while start < D {
            let wc = _mm256_set1_epi32(t.fwd_w[k]);
            let whi = _mm256_set1_epi32(t.fwd_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let tr = mul_tw(x[j + half], wc, whi, p);
                x[j] = _mm256_add_epi32(u, tr);
                x[j + half] = _mm256_sub_epi32(u, tr);
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    debug_assert_eq!(half, 4);
    for b in 0..8 {
        let sub: &mut [__m256i; 8] = (&mut x[8 * b..8 * b + 8]).try_into().unwrap();
        ntt_subblock8(sub, b, t);
    }
}

/// Factored centered coefficients for the first three forward-NTT layers on binary inputs.
///
/// For any `j < 8` and 8 binary coefficients `b[i] = x_in[j + 8 * i] in {0, 1}`:
/// - Even-bit pairs:
///   `x0 = b0 + w1 * b4`, `x4 = b0 - w1 * b4`,
///   `u02 = w2 * b2 + w2_w1 * b6`, `u46 = w3 * b2 + neg_w3_w1 * b6`,
///   `y = [x0 + u02, x0 - u02, x4 + u46, x4 - u46]`.
/// - Odd-bit sums: `v[q] = odd[q][0] * b1 + odd[q][1] * b3 + odd[q][2] * b5 + odd[q][3] * b7`.
/// - Outputs after layer 2: `x[j + 16 * q] = y[q] + v[q]`, `x[j + 16 * q + 8] = y[q] - v[q]`.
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

/// 8-lane forward NTT with input reduction, identical lane by lane to the scalar forward NTT
/// with `reduce_input = true`.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_fwd_reduce(x: &mut [__m256i; D], t: &NttTables) {
    for v in x.iter_mut() {
        *v = barrett_center(*v, t);
    }
    let p = _mm256_set1_epi32(t.p);
    let wc = _mm256_set1_epi32(t.fwd_w[1]);
    let whi = _mm256_set1_epi32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw(x[j + 32], wc, whi, p);
        x[j] = _mm256_add_epi32(u, tr);
        x[j + 32] = _mm256_sub_epi32(u, tr);
    }
    ntt_layers_from(x, t, 2, 16);
}

/// 8-lane forward NTT of binary vectors: lane `l` holds the polynomial whose coefficient `k`
/// is bit `k` of `lo[l]` (`k < 32`) or bit `k - 32` of `hi[l]` (`k >= 32`). The first three
/// layers apply the factored linear map [`First3Bits`] with bitwise masks and additions (no
/// multiplications); intermediate values satisfy `|x| <= 3.5 p + 1 < 4 p`, so the remaining
/// three layers and final centered reduction match the scalar forward NTT identically.
#[cfg(test)]
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_fwd_bits(lo: __m256i, hi: __m256i, x: &mut [__m256i; D], t: &NttTables, f3: &First3Bits) {
    let mut lo_s = lo;
    let mut hi_s = hi;
    for j in (0..8).rev() {
        // Even-bit contributions `y0, y2, y4, y6` from bits `(j, j+16, j+32, j+48)`.
        let b0 = _mm256_srli_epi32::<31>(_mm256_slli_epi32::<24>(lo_s));
        let m2 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<8>(lo_s));
        let m4 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<24>(hi_s));
        let m6 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<8>(hi_s));

        let t4 = _mm256_and_si256(m4, _mm256_set1_epi32(f3.w1));
        let x0 = _mm256_add_epi32(b0, t4);
        let x4 = _mm256_sub_epi32(b0, t4);

        let u02 = _mm256_add_epi32(
            _mm256_and_si256(m2, _mm256_set1_epi32(f3.w2)),
            _mm256_and_si256(m6, _mm256_set1_epi32(f3.w2_w1)),
        );
        let u46 = _mm256_add_epi32(
            _mm256_and_si256(m2, _mm256_set1_epi32(f3.w3)),
            _mm256_and_si256(m6, _mm256_set1_epi32(f3.neg_w3_w1)),
        );
        let y = [
            _mm256_add_epi32(x0, u02),
            _mm256_sub_epi32(x0, u02),
            _mm256_add_epi32(x4, u46),
            _mm256_sub_epi32(x4, u46),
        ];

        // Odd-bit contributions `v0..v3` from bits `(j+8, j+24, j+40, j+56)`.
        let m1 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(lo_s));
        let m3 = _mm256_srai_epi32::<31>(lo_s);
        let m5 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(hi_s));
        let m7 = _mm256_srai_epi32::<31>(hi_s);

        for q in 0..4 {
            let c = &f3.odd[q];
            let s01 = _mm256_add_epi32(
                _mm256_and_si256(m1, _mm256_set1_epi32(c[0])),
                _mm256_and_si256(m3, _mm256_set1_epi32(c[1])),
            );
            let s23 = _mm256_add_epi32(
                _mm256_and_si256(m5, _mm256_set1_epi32(c[2])),
                _mm256_and_si256(m7, _mm256_set1_epi32(c[3])),
            );
            let v = _mm256_add_epi32(s01, s23);
            x[j + 16 * q] = _mm256_add_epi32(y[q], v);
            x[j + 16 * q + 8] = _mm256_sub_epi32(y[q], v);
        }

        lo_s = _mm256_slli_epi32::<1>(lo_s);
        hi_s = _mm256_slli_epi32::<1>(hi_s);
    }
    ntt_layers_from(x, t, 8, 4);
}

/// Store the first `2 * nrows` (`1 <= nrows <= 4`) 32-bit lanes of `v` to `dst`.
///
/// # Safety
/// `dst` must be valid for `2 * nrows` `i32` writes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_a_lanes(dst: *mut i32, v: __m256i, nrows: usize) {
    match nrows {
        4 => _mm256_storeu_si256(dst as *mut __m256i, v),
        3 => {
            _mm_storeu_si128(dst as *mut __m128i, _mm256_castsi256_si128(v));
            let hi = _mm256_extracti128_si256::<1>(v);
            (dst.add(4) as *mut i64).write_unaligned(_mm_cvtsi128_si64(hi));
        }
        2 => _mm_storeu_si128(dst as *mut __m128i, _mm256_castsi256_si128(v)),
        1 => (dst as *mut i64).write_unaligned(_mm_cvtsi128_si64(_mm256_castsi256_si128(v))),
        _ => unreachable!(),
    }
}

/// Transform the matrix entries `rows[rr]` (`rr < 4`, one column) and store limb `limb` of slot
/// `s` at `a_out[s * a_slot_stride + 2 * rr + limb]` for both primes.
///
/// # Safety
/// `a_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx2")]
unsafe fn transform_a_rows(rows: &[Rq], a_out: *mut i32, a_slot_stride: usize) {
    let nrows = rows.len();
    debug_assert!((1..=4).contains(&nrows));
    let sign = _mm256_set1_epi64x(i64::MIN);
    let half_p_bias = _mm256_set1_epi64x((HALF_P_GOLD ^ (1u64 << 63)) as i64);
    let pp = _mm256_set1_epi64x(P as i64);
    let carry_bit31 = _mm256_set1_epi64x(0x8000_0000);
    let mut x = core::mem::MaybeUninit::<[__m256i; D]>::uninit();
    let xp = x.as_mut_ptr() as *mut __m256i;
    macro_rules! pack_centered_limbs {
        ($v:expr) => {{
            let gt = _mm256_cmpgt_epi64(_mm256_xor_si256($v, sign), half_p_bias);
            let vc = _mm256_sub_epi64($v, _mm256_and_si256(gt, pp));
            let v_adj = _mm256_add_epi64(vc, carry_bit31);
            _mm256_blend_epi32::<0xAA>(vc, v_adj)
        }};
    }
    if nrows == 4 {
        let p0 = rows[0].0.as_ptr() as *const __m256i;
        let p1 = rows[1].0.as_ptr() as *const __m256i;
        let p2 = rows[2].0.as_ptr() as *const __m256i;
        let p3 = rows[3].0.as_ptr() as *const __m256i;
        for q in 0..(D / 4) {
            let r0 = _mm256_loadu_si256(p0.add(q));
            let r1 = _mm256_loadu_si256(p1.add(q));
            let r2 = _mm256_loadu_si256(p2.add(q));
            let r3 = _mm256_loadu_si256(p3.add(q));
            let t0 = _mm256_unpacklo_epi64(r0, r1);
            let t1 = _mm256_unpackhi_epi64(r0, r1);
            let t2 = _mm256_unpacklo_epi64(r2, r3);
            let t3 = _mm256_unpackhi_epi64(r2, r3);
            let v0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
            let v1 = _mm256_permute2x128_si256::<0x20>(t1, t3);
            let v2 = _mm256_permute2x128_si256::<0x31>(t0, t2);
            let v3 = _mm256_permute2x128_si256::<0x31>(t1, t3);
            let k = 4 * q;
            xp.add(k).write(pack_centered_limbs!(v0));
            xp.add(k + 1).write(pack_centered_limbs!(v1));
            xp.add(k + 2).write(pack_centered_limbs!(v2));
            xp.add(k + 3).write(pack_centered_limbs!(v3));
        }
    } else {
        for k in 0..D {
            let mut lane = [0i64; 4];
            for (rr, a) in rows.iter().enumerate() {
                lane[rr] = a.0[k].0 as i64;
            }
            let v = _mm256_loadu_si256(lane.as_ptr() as *const __m256i);
            xp.add(k).write(pack_centered_limbs!(v));
        }
    }
    let mut x = x.assume_init();
    let mut y = x;
    ntt_fwd_reduce(&mut x, &T1);
    ntt_fwd_reduce(&mut y, &T2);
    for s in 0..D {
        store_a_lanes(a_out.add(s * a_slot_stride), x[s], nrows);
        store_a_lanes(a_out.add((D + s) * a_slot_stride), y[s], nrows);
    }
}

/// Lane-wise pure-integer congruence reduction of four `i64` accumulators modulo `P1`
/// (`cv = broadcast(C1_POW32)`) or `P2` (`cv = broadcast(C2_POW32)`): two folds using
/// `2^32 == c (mod p)` shrink any `|v| < 2^63` to `|result| < 6.7e9 < 32 p`.
#[inline]
#[target_feature(enable = "avx2")]
fn reduce_i64(v: __m256i, cv: __m256i, low32: __m256i) -> __m256i {
    // `_mm256_srli_epi64::<32>` moves the signed high dword into bits `0..31`;
    // `_mm256_mul_epi32` multiplies signed low dwords `vh * c -> i64`.
    let vh = _mm256_srli_epi64::<32>(v);
    let vl = _mm256_and_si256(v, low32);
    let t = _mm256_add_epi64(_mm256_mul_epi32(vh, cv), vl);
    let th = _mm256_srli_epi64::<32>(t);
    let tl = _mm256_and_si256(t, low32);
    _mm256_add_epi64(_mm256_mul_epi32(th, cv), tl)
}

// ---------------------------------------------------------------------------------------------
// Panelized byte-witness inner commitment (`[u8; 64]` rings, exact CRT flush every 512 columns)
// ---------------------------------------------------------------------------------------------

const ZERO_U8_POLY: [u8; D] = [0u8; D];
const PANELS_PER_WIN: usize = CRT2_FLUSH_COLS / COLB;
const MAX_U8_BATCH_BYTES: usize = 18 * 1024 * 1024;

/// Exact arithmetic right shift `x >> K` on 4 signed 64-bit lanes for `|x| < 2^52`.
#[inline]
#[target_feature(enable = "avx2")]
fn sra64_bounded<const K: i32>(x: __m256i) -> __m256i {
    let bias = _mm256_set1_epi64x(1i64 << 52);
    let bias_sh = _mm256_set1_epi64x((1i64 << 52) >> K);
    _mm256_sub_epi64(_mm256_srli_epi64::<K>(_mm256_add_epi64(x, bias)), bias_sh)
}

/// 8-lane forward NTT on non-negative small inputs (`|x[k]| <= 255`), skipping input Barrett
/// reduction and matching `ntt_fwd_64(_, t, false)` lane by lane.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_fwd_u8(x: &mut [__m256i; D], t: &NttTables) {
    let p = _mm256_set1_epi32(t.p);
    let wc = _mm256_set1_epi32(t.fwd_w[1]);
    let whi = _mm256_set1_epi32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw(x[j + 32], wc, whi, p);
        x[j] = _mm256_add_epi32(u, tr);
        x[j + 32] = _mm256_sub_epi32(u, tr);
    }
    ntt_layers_from(x, t, 2, 16);
}

/// 8-lane Gentleman-Sande inverse 64-point NTT outputting canonical `[0, t.p)` per lane,
/// matching `ntt_inv_64` lane by lane for centered inputs `|x[s]| <= t.half`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn ntt_inv_8x(x: &mut [__m256i; D], t: &NttTables) {
    let p = _mm256_set1_epi32(t.p);
    let mut half = 1usize;
    let mut k_base = 32usize;
    while half <= 16 {
        let mut k = k_base;
        let mut start = 0usize;
        while start < D {
            let wc = _mm256_set1_epi32(t.inv_w[k]);
            let whi = _mm256_set1_epi32(t.inv_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let v = x[j + half];
                x[j] = _mm256_add_epi32(u, v);
                x[j + half] = mul_tw(_mm256_sub_epi32(u, v), wc, whi, p);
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
    let w64 = _mm256_set1_epi32(t.inv64_w);
    let whi64 = _mm256_set1_epi32(t.inv64_whi);
    let w0 = _mm256_set1_epi32(t.inv0_w);
    let whi0 = _mm256_set1_epi32(t.inv0_whi);
    for j in 0..32 {
        let u = x[j];
        let v = x[j + 32];
        let r0 = mul_tw(_mm256_add_epi32(u, v), w64, whi64, p);
        let r1 = mul_tw(_mm256_sub_epi32(u, v), w0, whi0, p);
        x[j] = _mm256_add_epi32(r0, _mm256_and_si256(_mm256_srai_epi32::<31>(r0), p));
        x[j + 32] = _mm256_add_epi32(r1, _mm256_and_si256(_mm256_srai_epi32::<31>(r1), p));
    }
}

/// Center any 4 `i64` even lanes (`ae`) and 4 `i64` odd lanes (`ao`) modulo `P1` (`IS_P1 = true`)
/// or `P2` (`IS_P1 = false`) into `[-HALF_P_i, +HALF_P_i]`, matching `center_i64_mod_p1` / `_p2`
/// bit-for-bit across all `i64::MIN..=i64::MAX`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn center_pair_8x<const IS_P1: bool>(ae: __m256i, ao: __m256i) -> __m256i {
    let (c_pow32, p_i32, half_i32) = if IS_P1 {
        (C1_POW32, P1, HALF_P1)
    } else {
        (C2_POW32, P2, HALF_P2)
    };
    let v_c = _mm256_set1_epi32(c_pow32);
    let v_p32 = _mm256_set1_epi32(p_i32);
    let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
    let round29 = _mm256_set1_epi64x(1i64 << 29);

    let reduce_half = |v: __m256i| -> __m256i {
        let vh = _mm256_srli_epi64::<32>(v);
        let vl = _mm256_and_si256(v, low32);
        let t = _mm256_add_epi64(_mm256_mul_epi32(vh, v_c), vl);
        let t5 = _mm256_add_epi64(t, _mm256_slli_epi64::<2>(t));
        let tc = if IS_P1 {
            _mm256_add_epi64(t5, sra64_bounded::<14>(t))
        } else {
            _mm256_add_epi64(t5, sra64_bounded::<16>(t5))
        };
        let q = sra64_bounded::<30>(_mm256_add_epi64(tc, round29));
        _mm256_sub_epi64(t, _mm256_mul_epi32(q, v_p32))
    };

    let re = reduce_half(ae);
    let ro = reduce_half(ao);
    let r = _mm256_blend_epi32::<0xAA>(re, _mm256_slli_epi64::<32>(ro));
    let v_half = _mm256_set1_epi32(half_i32);
    let v_nhalf = _mm256_set1_epi32(-half_i32);
    let gt = _mm256_cmpgt_epi32(r, v_half);
    let r = _mm256_sub_epi32(r, _mm256_and_si256(gt, v_p32));
    let lt = _mm256_cmpgt_epi32(v_nhalf, r);
    _mm256_add_epi32(r, _mm256_and_si256(lt, v_p32))
}

/// In-place `4 x 4` matrix transpose of `u64` lanes across 4 YMM registers.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose_4x4_u64(r: &mut [__m256i; 4]) {
    let u0 = _mm256_unpacklo_epi64(r[0], r[1]);
    let u1 = _mm256_unpackhi_epi64(r[0], r[1]);
    let u2 = _mm256_unpacklo_epi64(r[2], r[3]);
    let u3 = _mm256_unpackhi_epi64(r[2], r[3]);

    r[0] = _mm256_permute2x128_si256::<0x20>(u0, u2);
    r[2] = _mm256_permute2x128_si256::<0x31>(u0, u2);
    r[1] = _mm256_permute2x128_si256::<0x20>(u1, u3);
    r[3] = _mm256_permute2x128_si256::<0x31>(u1, u3);
}

/// Reconstruct 4 chunks' canonical residue `(s_lo + 2^32 s_hi) mod P in [0, P)` from 4 lanes of
/// `(r1_lo, k_lo)` and `(r1_hi, k_hi)` where `k = (r2 - r1) * P1^{-1} mod P2 in [0, P2)`.
#[inline]
#[target_feature(enable = "avx2")]
fn crt_half_to_mod_p_4x(
    r1_lo_128: __m128i,
    k_lo_128: __m128i,
    r1_hi_128: __m128i,
    k_hi_128: __m128i,
    v_p1_32: __m256i,
    v_mhalf: __m256i,
    v_mcrt: __m256i,
) -> __m256i {
    let zero = _mm256_setzero_si256();
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON_GOLD as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);

    let val_lo = _mm256_add_epi64(
        _mm256_cvtepi32_epi64(r1_lo_128),
        _mm256_mul_epi32(_mm256_cvtepi32_epi64(k_lo_128), v_p1_32),
    );
    let s_lo = _mm256_sub_epi64(val_lo, _mm256_and_si256(_mm256_cmpgt_epi64(val_lo, v_mhalf), v_mcrt));

    let val_hi = _mm256_add_epi64(
        _mm256_cvtepi32_epi64(r1_hi_128),
        _mm256_mul_epi32(_mm256_cvtepi32_epi64(k_hi_128), v_p1_32),
    );
    let s_hi = _mm256_sub_epi64(val_hi, _mm256_and_si256(_mm256_cmpgt_epi64(val_hi, v_mhalf), v_mcrt));

    let hi_top = _mm256_blend_epi32::<0xAA>(
        _mm256_shuffle_epi32::<0xF5>(s_hi),
        _mm256_srai_epi32::<31>(s_hi),
    );
    let b0 = _mm256_slli_epi64::<32>(s_hi);
    let t32 = _mm256_slli_epi64::<32>(hi_top);
    let t31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(hi_top), hi_top);
    let a0 = _mm256_add_epi64(_mm256_add_epi64(s_lo, t32), t31);
    let a0_u = _mm256_add_epi64(a0, _mm256_and_si256(_mm256_cmpgt_epi64(zero, a0), v_p));

    let s1 = _mm256_add_epi64(a0_u, b0);
    let c1 = _mm256_cmpgt_epi64(_mm256_xor_si256(a0_u, v_sign), _mm256_xor_si256(s1, v_sign));
    let s2 = _mm256_add_epi64(s1, _mm256_and_si256(c1, v_eps));
    let ge_p = _mm256_cmpgt_epi64(_mm256_xor_si256(s2, v_sign), v_pm1_sign);
    _mm256_sub_epi64(s2, _mm256_and_si256(ge_p, v_p))
}

#[inline]
#[target_feature(enable = "avx2")]
fn add_mod_p_4x(
    dst: __m256i,
    delta: __m256i,
    v_p: __m256i,
    v_eps: __m256i,
    v_sign: __m256i,
    v_pm1_sign: __m256i,
) -> __m256i {
    let s1 = _mm256_add_epi64(dst, delta);
    let c1 = _mm256_cmpgt_epi64(_mm256_xor_si256(dst, v_sign), _mm256_xor_si256(s1, v_sign));
    let s2 = _mm256_add_epi64(s1, _mm256_and_si256(c1, v_eps));
    let ge_p = _mm256_cmpgt_epi64(_mm256_xor_si256(s2, v_sign), v_pm1_sign);
    _mm256_sub_epi64(s2, _mm256_and_si256(ge_p, v_p))
}

/// Run inverse NTTs + 8-lane Garner CRT on centered `(r1_lo, r1_hi, r2_lo, r2_hi)` for one row
/// of up to 8 chunks (`nch <= 8`) and add the exact ring sums into `dst_row_ptrs[0..nch]`.
///
/// # Safety
/// Each pointer in `dst_row_ptrs[..nch]` must point to a valid, disjoint `[F; D]`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn crt_flush_row_8x(
    r1_lo: &mut [__m256i; D],
    r1_hi: &mut [__m256i; D],
    r2_lo: &mut [__m256i; D],
    r2_hi: &mut [__m256i; D],
    dst_row_ptrs: &[*mut [F; D]; LANES],
    nch: usize,
) {
    ntt_inv_8x(r1_lo, &T1);
    ntt_inv_8x(r1_hi, &T1);
    ntt_inv_8x(r2_lo, &T2);
    ntt_inv_8x(r2_hi, &T2);

    let v_inv_c = _mm256_set1_epi32(INV_P1_MOD_P2_C);
    let v_inv_hi = _mm256_set1_epi32(INV_P1_MOD_P2_HI);
    let v_p2 = _mm256_set1_epi32(P2);
    let v_p1_32 = _mm256_set1_epi32(P1);
    let v_mhalf = _mm256_set1_epi64x(M_CRT_HALF as i64);
    let v_mcrt = _mm256_set1_epi64x(M_CRT as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON_GOLD as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);

    let n_lo = nch.min(4);
    let n_hi = nch.saturating_sub(4);

    for k0 in (0..D).step_by(4) {
        let mut blk_lo = [_mm256_setzero_si256(); 4];
        let mut blk_hi = [_mm256_setzero_si256(); 4];
        for dk in 0..4 {
            let k = k0 + dk;
            let d_lo = _mm256_sub_epi32(r2_lo[k], r1_lo[k]);
            let kl = mul_tw(d_lo, v_inv_c, v_inv_hi, v_p2);
            let kl_pos = _mm256_add_epi32(kl, _mm256_and_si256(_mm256_srai_epi32::<31>(kl), v_p2));

            let d_hi = _mm256_sub_epi32(r2_hi[k], r1_hi[k]);
            let kh = mul_tw(d_hi, v_inv_c, v_inv_hi, v_p2);
            let kh_pos = _mm256_add_epi32(kh, _mm256_and_si256(_mm256_srai_epi32::<31>(kh), v_p2));

            blk_lo[dk] = crt_half_to_mod_p_4x(
                _mm256_castsi256_si128(r1_lo[k]),
                _mm256_castsi256_si128(kl_pos),
                _mm256_castsi256_si128(r1_hi[k]),
                _mm256_castsi256_si128(kh_pos),
                v_p1_32,
                v_mhalf,
                v_mcrt,
            );
            if n_hi > 0 {
                blk_hi[dk] = crt_half_to_mod_p_4x(
                    _mm256_extracti128_si256::<1>(r1_lo[k]),
                    _mm256_extracti128_si256::<1>(kl_pos),
                    _mm256_extracti128_si256::<1>(r1_hi[k]),
                    _mm256_extracti128_si256::<1>(kh_pos),
                    v_p1_32,
                    v_mhalf,
                    v_mcrt,
                );
            }
        }
        transpose_4x4_u64(&mut blk_lo);
        for (l, &delta) in blk_lo.iter().enumerate().take(n_lo) {
            let dp = ((*dst_row_ptrs[l]).as_mut_ptr() as *mut u64).add(k0) as *mut __m256i;
            let cur = _mm256_loadu_si256(dp);
            _mm256_storeu_si256(dp, add_mod_p_4x(cur, delta, v_p, v_eps, v_sign, v_pm1_sign));
        }
        if n_hi > 0 {
            transpose_4x4_u64(&mut blk_hi);
            for (l, &delta) in blk_hi.iter().enumerate().take(n_hi) {
                let dp = ((*dst_row_ptrs[4 + l]).as_mut_ptr() as *mut u64).add(k0) as *mut __m256i;
                let cur = _mm256_loadu_si256(dp);
                _mm256_storeu_si256(dp, add_mod_p_4x(cur, delta, v_p, v_eps, v_sign, v_pm1_sign));
            }
        }
    }
}

/// Sub-tile width for byte-witness transforms (`64 * 17 * 32 B = 34.8 KiB` per prime, coprime
/// slot stride to avoid 4 KiB L1D set-aliasing across slots).
const U8_COL_TILE: usize = 16;
const U8_Z_STRIDE: usize = U8_COL_TILE + 1;
/// Anti-aliasing padding (`64 B` = one cache line) added to `COLB * ns` per matrix slot.
const A_STRIDE_PAD: usize = 16;

/// Gather and transpose `n_cols` (`<= U8_COL_TILE`) columns of up to 8 byte-witness chunks once,
/// run the 8-lane forward NTT for both primes, and store slot `s` at `z_p1[s * U8_Z_STRIDE + col]`
/// and `z_p2[s * U8_Z_STRIDE + col]`.
///
/// # Safety
/// `z_p1` and `z_p2` must each be valid for `D * U8_Z_STRIDE` aligned `V8` writes.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_u8_z_tile_dual(
    f: &[[u8; D]],
    m: usize,
    r: usize,
    g: usize,
    c0: usize,
    n_cols: usize,
    z_p1: *mut V8,
    z_p2: *mut V8,
) {
    let mut x1 = [_mm256_setzero_si256(); D];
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

            let d = [
                _mm_unpacklo_epi32(b0, b2),
                _mm_unpackhi_epi32(b0, b2),
                _mm_unpacklo_epi32(b1, b3),
                _mm_unpackhi_epi32(b1, b3),
            ];
            for p in 0..4 {
                x1[k0 + 2 * p] = _mm256_cvtepu8_epi32(d[p]);
                x1[k0 + 2 * p + 1] = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(d[p]));
            }
        }
        let mut x2 = x1;
        ntt_fwd_u8(&mut x1, &T1);
        ntt_fwd_u8(&mut x2, &T2);
        for s in 0..D {
            _mm256_store_si256(z_p1.add(s * U8_Z_STRIDE + col) as *mut __m256i, x1[s]);
            _mm256_store_si256(z_p2.add(s * U8_Z_STRIDE + col) as *mut __m256i, x2[s]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mac_tile_panel<const R: usize>(
    z: *const V8,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V4,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    let mut ae = [_mm256_setzero_si256(); R];
    let mut ao = [_mm256_setzero_si256(); R];
    if !zero_first {
        for j in 0..R {
            ae[j] = _mm256_load_si256(acc.add(2 * j) as *const __m256i);
            ao[j] = _mm256_load_si256(acc.add(2 * j + 1) as *const __m256i);
        }
    }
    for c in 0..n_cols {
        let ze = _mm256_load_si256(z.add(c) as *const __m256i);
        let zo = _mm256_shuffle_epi32::<0xF5>(ze);
        let ap = a.add(c * a_col_stride);
        for j in 0..R {
            let av = _mm256_set1_epi32(*ap.add(j));
            ae[j] = _mm256_add_epi64(ae[j], _mm256_mul_epi32(ze, av));
            ao[j] = _mm256_add_epi64(ao[j], _mm256_mul_epi32(zo, av));
        }
    }
    if let Some(c_pow32) = reduce_c {
        let cv = _mm256_set1_epi32(c_pow32);
        let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
        for j in 0..R {
            _mm256_store_si256(acc.add(2 * j) as *mut __m256i, reduce_i64(ae[j], cv, low32));
            _mm256_store_si256(
                acc.add(2 * j + 1) as *mut __m256i,
                reduce_i64(ao[j], cv, low32),
            );
        }
    } else {
        for j in 0..R {
            _mm256_store_si256(acc.add(2 * j) as *mut __m256i, ae[j]);
            _mm256_store_si256(acc.add(2 * j + 1) as *mut __m256i, ao[j]);
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_panel_dyn(
    w: usize,
    z: *const V8,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V4,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile_panel::<$n>(z, a, a_col_stride, n_cols, acc, zero_first, reduce_c),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6)
}

#[target_feature(enable = "avx2")]
unsafe fn center_acc_prime_8x<const IS_P1: bool>(
    local_acc: *const V4,
    ns: usize,
    centered_out: *mut V8,
) {
    for s in 0..D {
        let base = local_acc.add(s * ns * 2);
        for st in 0..ns {
            let ae = _mm256_load_si256(base.add(2 * st) as *const __m256i);
            let ao = _mm256_load_si256(base.add(2 * st + 1) as *const __m256i);
            let c = center_pair_8x::<IS_P1>(ae, ao);
            _mm256_store_si256(centered_out.add(st * D + s) as *mut __m256i, c);
        }
    }
}

/// Panelized AVX2 byte-witness inner commitment `t[i][row] = sum_col A[row, col] * f[i * m + col]`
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
    assert!(enabled(), "AVX2 CRT kernels unavailable");
    assert_eq!(f.len(), m * r, "witness length must equal m * r");
    let mut timings = Crt2KernelTimings::default();
    if r == 0 || m == 0 || kappa == 0 {
        return (vec![vec![Rq::zero(); kappa]; r], timings);
    }
    let threads = threads.max(1);
    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(4);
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
    let centered_stride = ns * D;
    let mut centered_buf =
        ScratchBuf::<V8>::new_uninit(max_b_wins * groups * 2 * centered_stride);
    let max_mac_workers = threads.min((max_b_wins * groups).max(1));
    let worker_z_stride = 2 * D * U8_Z_STRIDE;
    let worker_acc_stride = 2 * D * ns * 2;
    let mut z_scratch = ScratchBuf::<V8>::new_uninit(max_mac_workers * worker_z_stride);
    let mut acc_scratch = ScratchBuf::<V4>::new_uninit(max_mac_workers * worker_acc_stride);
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

        let base_col = win0 * CRT2_FLUSH_COLS;
        let total_cols = ((win0 + b_wins) * CRT2_FLUSH_COLS).min(m) - base_col;
        let exp_total = total_cols * row_groups;
        let next_exp = AtomicUsize::new(0);
        let next_exp_ref = &next_exp;
        let t_exp = timing.then(Instant::now);
        crate::pool::broadcast(threads.min(exp_total.max(1)), |_, _| {
            let mut rows = [Rq::zero(); 4];
            loop {
                let idx = next_exp_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= exp_total {
                    break;
                }
                let batch_col = idx / row_groups;
                let row0 = (idx % row_groups) * 4;
                let abs_col = base_col + batch_col;
                let w = batch_col / CRT2_FLUSH_COLS;
                let w_col = batch_col % CRT2_FLUSH_COLS;
                let p = w_col / COLB;
                let col = w_col % COLB;
                let nrows = (kappa - row0).min(4);
                for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                    *dst = expand(row0 + rr, abs_col);
                }
                let panel_base = (w * PANELS_PER_WIN + p) * a_panel_elems;
                // SAFETY: AVX2 checked; each `(w, p, col, row0)` writes disjoint stream lanes.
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
                        // SAFETY: AVX2 checked; `z_p1` and `z_p2` belong exclusively to `tid`.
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
                                // SAFETY: AVX2 checked; `z_p1/p2` and `acc_p1/p2` belong to `tid`.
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
                // SAFETY: AVX2 checked; `(w, g)` owns `base_task` and `base_task + 1`.
                unsafe {
                    center_acc_prime_8x::<true>(
                        acc_p1,
                        ns,
                        c_ptr.get().add(base_task * centered_stride),
                    );
                    center_acc_prime_8x::<false>(
                        acc_p2,
                        ns,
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

        let flush_tasks = groups * kappa;
        let flush_workers = threads.min(flush_tasks.max(1));
        let next_fl = AtomicUsize::new(0);
        let next_fl_ref = &next_fl;
        let flush_ns_ref = &flush_ns_sum;
        crate::pool::broadcast(flush_workers, |_, _| {
            let mut r1_lo = [V8([0; 8]); D];
            let mut r1_hi = [V8([0; 8]); D];
            let mut r2_lo = [V8([0; 8]); D];
            let mut r2_hi = [V8([0; 8]); D];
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
                    // SAFETY: AVX2 checked; `centered_buf` is read-only in Phase 3 and `V8`
                    // has identical 32-byte size and alignment to `__m256i`.
                    unsafe {
                        let p1_lo = c_ptr.get().add(c_p1);
                        let p2_lo = c_ptr.get().add(c_p2);
                        core::ptr::copy_nonoverlapping(p1_lo, r1_lo.as_mut_ptr(), D);
                        core::ptr::copy_nonoverlapping(p1_lo.add(D), r1_hi.as_mut_ptr(), D);
                        core::ptr::copy_nonoverlapping(p2_lo, r2_lo.as_mut_ptr(), D);
                        core::ptr::copy_nonoverlapping(p2_lo.add(D), r2_hi.as_mut_ptr(), D);
                        crt_flush_row_8x(
                            &mut *(r1_lo.as_mut_ptr() as *mut [__m256i; D]),
                            &mut *(r1_hi.as_mut_ptr() as *mut [__m256i; D]),
                            &mut *(r2_lo.as_mut_ptr() as *mut [__m256i; D]),
                            &mut *(r2_hi.as_mut_ptr() as *mut [__m256i; D]),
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
// Block-tiled binary inner commitment (`col_masks`, zero-twiddle-multiply full-NTT chunk LUT)
// ---------------------------------------------------------------------------------------------

const CRT_WINS: usize = CRT_COLS / CRT2_FLUSH_COLS;
/// Non-zero column tile width for AVX2 binary commitments (`COLB = 64`), holding an entire panel
/// in `8 slots * 65 cols * 32 B = 16.64 KiB` so each 8-slot block sweeps its accumulator slice
/// once per panel instead of twice.
const BITS_Z_TILE: usize = COLB;
const BITS_Z_STRIDE: usize = BITS_Z_TILE + 1;
/// Entries per 8-slot block for `12` 5-bit chunks (`32` entries each) plus `1` 4-bit top chunk
/// (`16` entries): `400 * 32 B = 12.5 KiB` per 8-slot block fits in L1D across all panels.
const BITS_LUT5_ENTRIES: usize = 12 * 32 + 16;

/// Precomputed full-64-slot forward NTT table for 5-bit binary chunks (8 blocks of 8 slots).
struct BitsNttLut5 {
    blocks: Box<[[V8; BITS_LUT5_ENTRIES]; 8]>,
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
    let mut blocks = Box::new([[V8([0; 8]); BITS_LUT5_ENTRIES]; 8]);
    for c in 0..12 {
        let off = c * 32;
        for v in 1..32usize {
            let lsb = v.trailing_zeros() as usize;
            let prev = v & (v - 1);
            let b = &basis[5 * c + lsb];
            for sb in 0..8 {
                for sl in 0..8 {
                    blocks[sb][off + v].0[sl] =
                        center_add_mod(blocks[sb][off + prev].0[sl], b[8 * sb + sl], t.p, t.half);
                }
            }
        }
    }
    let off = 12 * 32;
    for v in 1..16usize {
        let lsb = v.trailing_zeros() as usize;
        let prev = v & (v - 1);
        let b = &basis[60 + lsb];
        for sb in 0..8 {
            for sl in 0..8 {
                blocks[sb][off + v].0[sl] =
                    center_add_mod(blocks[sb][off + prev].0[sl], b[8 * sb + sl], t.p, t.half);
            }
        }
    }
    BitsNttLut5 { blocks }
}

fn bits_ntt_luts() -> &'static [BitsNttLut5; 2] {
    static LUTS: OnceLock<[BitsNttLut5; 2]> = OnceLock::new();
    LUTS.get_or_init(|| [build_bits_ntt_lut5(&T1), build_bits_ntt_lut5(&T2)])
}

/// In-register `8 x 8` transpose of 32-bit lanes (`r[row][col] -> r[col][row]`).
#[inline]
#[target_feature(enable = "avx2")]
fn transpose_8x8_epi32(r: &mut [__m256i; 8]) {
    let a0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let a1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let a2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let a3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let a4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let a5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let a6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let a7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let b0 = _mm256_unpacklo_epi64(a0, a2);
    let b1 = _mm256_unpackhi_epi64(a0, a2);
    let b2 = _mm256_unpacklo_epi64(a1, a3);
    let b3 = _mm256_unpackhi_epi64(a1, a3);
    let b4 = _mm256_unpacklo_epi64(a4, a6);
    let b5 = _mm256_unpackhi_epi64(a4, a6);
    let b6 = _mm256_unpacklo_epi64(a5, a7);
    let b7 = _mm256_unpackhi_epi64(a5, a7);

    r[0] = _mm256_permute2x128_si256::<0x20>(b0, b4);
    r[1] = _mm256_permute2x128_si256::<0x20>(b1, b5);
    r[2] = _mm256_permute2x128_si256::<0x20>(b2, b6);
    r[3] = _mm256_permute2x128_si256::<0x20>(b3, b7);
    r[4] = _mm256_permute2x128_si256::<0x31>(b0, b4);
    r[5] = _mm256_permute2x128_si256::<0x31>(b1, b5);
    r[6] = _mm256_permute2x128_si256::<0x31>(b2, b6);
    r[7] = _mm256_permute2x128_si256::<0x31>(b3, b7);
}

/// Scan one 512-column window of `col_masks` once for 8-chunk group `g`, skipping zero columns
/// and storing the raw `8` chunk `u64` masks (`2` `V8`s per non-zero column, unused lanes zeroed)
/// for reuse across both CRT primes.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn extract_bits_window_8x(
    masks: *const u64,
    r: usize,
    g: usize,
    w_c0: usize,
    w_cols: usize,
    nch: usize,
    packed_win: *mut V8,
    col_idx_win: &mut [u8; CRT2_FLUSH_COLS],
    panel_nnz: &mut [u8; PANELS_PER_WIN],
) -> usize {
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
            let (q0, q1) = if nch == LANES {
                (
                    _mm256_loadu_si256(base as *const __m256i),
                    _mm256_loadu_si256(base.add(4) as *const __m256i),
                )
            } else {
                let mut tmp = [0u64; LANES];
                core::ptr::copy_nonoverlapping(base, tmp.as_mut_ptr(), nch);
                (
                    _mm256_loadu_si256(tmp.as_ptr() as *const __m256i),
                    _mm256_loadu_si256(tmp.as_ptr().add(4) as *const __m256i),
                )
            };
            let any = _mm256_or_si256(q0, q1);
            if _mm256_testz_si256(any, any) != 0 {
                continue;
            }
            _mm256_store_si256(panel_packed.add(2 * nnz) as *mut __m256i, q0);
            _mm256_store_si256(panel_packed.add(2 * nnz + 1) as *mut __m256i, q1);
            col_idx_win[panel_idx_base + nnz] = col as u8;
            nnz += 1;
        }
        panel_nnz[p] = nnz as u8;
        total_nnz += nnz;
    }
    total_nnz
}

/// Evaluate the 8 NTT slots `[8 * sb .. 8 * sb + 8]` for `sub_n` (`<= BITS_Z_TILE`) non-zero
/// binary columns via the 5-bit chunk LUT and unclamped shift-add Barrett reduction (exact mod
/// `p` with `|z| < 0.5002 p`), storing into L1D-resident `z_b` (`8 * BITS_Z_STRIDE` vectors).
#[target_feature(enable = "avx2")]
unsafe fn transform_bits_block8_lut(
    masks_panel: *const u64,
    sub_n: usize,
    nch: usize,
    lut_b: &[V8; BITS_LUT5_ENTRIES],
    p_i32: i32,
    z_b: *mut V8,
) {
    let zero = _mm256_setzero_si256();
    let bias = _mm256_set1_epi32(1 << 27);
    let vp = _mm256_set1_epi32(p_i32);
    let tbl = lut_b.as_ptr();
    for k in 0..sub_n {
        let mp = masks_panel.add(k * LANES);
        let mut r = [zero; LANES];
        for (l, dst) in r.iter_mut().enumerate().take(nch) {
            let m = *mp.add(l);
            if m == 0 {
                continue;
            }
            let s0 = _mm256_add_epi32(
                _mm256_load_si256(tbl.add((m & 31) as usize) as *const __m256i),
                _mm256_load_si256(tbl.add(32 + ((m >> 5) & 31) as usize) as *const __m256i),
            );
            let s1 = _mm256_add_epi32(
                _mm256_load_si256(tbl.add(64 + ((m >> 10) & 31) as usize) as *const __m256i),
                _mm256_load_si256(tbl.add(96 + ((m >> 15) & 31) as usize) as *const __m256i),
            );
            let s2 = _mm256_add_epi32(
                _mm256_load_si256(tbl.add(128 + ((m >> 20) & 31) as usize) as *const __m256i),
                _mm256_load_si256(tbl.add(160 + ((m >> 25) & 31) as usize) as *const __m256i),
            );
            let s3 = _mm256_add_epi32(
                _mm256_load_si256(tbl.add(192 + ((m >> 30) & 31) as usize) as *const __m256i),
                _mm256_load_si256(tbl.add(224 + ((m >> 35) & 31) as usize) as *const __m256i),
            );
            let s4 = _mm256_add_epi32(
                _mm256_load_si256(tbl.add(256 + ((m >> 40) & 31) as usize) as *const __m256i),
                _mm256_load_si256(tbl.add(288 + ((m >> 45) & 31) as usize) as *const __m256i),
            );
            let s5 = _mm256_add_epi32(
                _mm256_load_si256(tbl.add(320 + ((m >> 50) & 31) as usize) as *const __m256i),
                _mm256_load_si256(tbl.add(352 + ((m >> 55) & 31) as usize) as *const __m256i),
            );
            let s6 = _mm256_load_si256(tbl.add(384 + (m >> 60) as usize) as *const __m256i);
            let s01 = _mm256_add_epi32(s0, s1);
            let s23 = _mm256_add_epi32(s2, s3);
            let s456 = _mm256_add_epi32(_mm256_add_epi32(s4, s5), s6);
            let s = _mm256_add_epi32(_mm256_add_epi32(s01, s23), s456);
            // `|s| <= 6.5 (p - 1)`, so `s + (s >> 2) + 2^27` fits in `i32` and `q in [-6, +6]`.
            let t = _mm256_add_epi32(s, _mm256_srai_epi32::<2>(s));
            let q = _mm256_srai_epi32::<28>(_mm256_add_epi32(t, bias));
            *dst = _mm256_sub_epi32(s, _mm256_mullo_epi32(q, vp));
        }
        transpose_8x8_epi32(&mut r);
        for (s_local, &zv) in r.iter().enumerate() {
            _mm256_store_si256(z_b.add(s_local * BITS_Z_STRIDE + k) as *mut __m256i, zv);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_sparse<const R: usize>(
    z: *const V8,
    a: *const i32,
    a_col_stride: usize,
    col_idx: &[u8],
    acc: *mut V4,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    let mut ae = [_mm256_setzero_si256(); R];
    let mut ao = [_mm256_setzero_si256(); R];
    if !zero_first {
        for j in 0..R {
            ae[j] = _mm256_load_si256(acc.add(2 * j) as *const __m256i);
            ao[j] = _mm256_load_si256(acc.add(2 * j + 1) as *const __m256i);
        }
    }
    for (k, &col_b) in col_idx.iter().enumerate() {
        let ze = _mm256_load_si256(z.add(k) as *const __m256i);
        let zo = _mm256_shuffle_epi32::<0xF5>(ze);
        let ap = a.add((col_b as usize) * a_col_stride);
        for j in 0..R {
            let av = _mm256_set1_epi32(*ap.add(j));
            ae[j] = _mm256_add_epi64(ae[j], _mm256_mul_epi32(ze, av));
            ao[j] = _mm256_add_epi64(ao[j], _mm256_mul_epi32(zo, av));
        }
    }
    if let Some(c_pow32) = reduce_c {
        let cv = _mm256_set1_epi32(c_pow32);
        let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
        for j in 0..R {
            _mm256_store_si256(acc.add(2 * j) as *mut __m256i, reduce_i64(ae[j], cv, low32));
            _mm256_store_si256(
                acc.add(2 * j + 1) as *mut __m256i,
                reduce_i64(ao[j], cv, low32),
            );
        }
    } else {
        for j in 0..R {
            _mm256_store_si256(acc.add(2 * j) as *mut __m256i, ae[j]);
            _mm256_store_si256(acc.add(2 * j + 1) as *mut __m256i, ao[j]);
        }
    }
}

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_tile_sparse_dyn(
    w: usize,
    z: *const V8,
    a: *const i32,
    a_col_stride: usize,
    col_idx: &[u8],
    acc: *mut V4,
    zero_first: bool,
    reduce_c: Option<i32>,
) {
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile_sparse::<$n>(z, a, a_col_stride, col_idx, acc, zero_first, reduce_c),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6)
}

#[target_feature(enable = "avx2")]
unsafe fn extract_row_and_crt_flush_8x(
    acc_p1: Option<*const V4>,
    acc_p2: Option<*const V4>,
    ns: usize,
    row: usize,
    dst_row_ptrs: &[*mut [F; D]; LANES],
    nch: usize,
) {
    let mut r1_lo = [_mm256_setzero_si256(); D];
    let mut r1_hi = [_mm256_setzero_si256(); D];
    let mut r2_lo = [_mm256_setzero_si256(); D];
    let mut r2_hi = [_mm256_setzero_si256(); D];
    if let Some(p1) = acc_p1 {
        for s in 0..D {
            let base = p1.add((s * ns + 2 * row) * 2);
            r1_lo[s] = center_pair_8x::<true>(
                _mm256_load_si256(base as *const __m256i),
                _mm256_load_si256(base.add(1) as *const __m256i),
            );
            r1_hi[s] = center_pair_8x::<true>(
                _mm256_load_si256(base.add(2) as *const __m256i),
                _mm256_load_si256(base.add(3) as *const __m256i),
            );
        }
    }
    if let Some(p2) = acc_p2 {
        for s in 0..D {
            let base = p2.add((s * ns + 2 * row) * 2);
            r2_lo[s] = center_pair_8x::<false>(
                _mm256_load_si256(base as *const __m256i),
                _mm256_load_si256(base.add(1) as *const __m256i),
            );
            r2_hi[s] = center_pair_8x::<false>(
                _mm256_load_si256(base.add(2) as *const __m256i),
                _mm256_load_si256(base.add(3) as *const __m256i),
            );
        }
    }
    crt_flush_row_8x(&mut r1_lo, &mut r1_hi, &mut r2_lo, &mut r2_hi, dst_row_ptrs, nch);
}

/// Inner binary commitment `t[i][row] = sum_col A[row, col] * b_{col, i}` for `row < kappa`,
/// `i < r`, from `col_masks[col * r + i]` (bit `k` is coefficient `k`); `expand(row, col)`
/// returns the matrix entry. Expands `A` once in 512-column L3 windows (`64`-column panels),
/// compacts non-zero column masks once per window, sweeps each 8-slot block across all panels
/// using a 5-bit chunk NTT LUT with dense/sparse MAC dispatch, and flushes via 8-lane inverse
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
    assert!(enabled(), "AVX2 CRT kernels unavailable");
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let mut timings = Crt2KernelTimings::default();
    let threads = threads.max(1);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];
    if m == 0 || r == 0 || kappa == 0 {
        return (t_acc, timings);
    }

    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(4);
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

    let acc_prime_len = D * ns * 2;
    let mut acc = ScratchBuf::<V4>::new_uninit(n_teams * groups * 2 * acc_prime_len);
    let mut gp_zero = vec![true; n_teams * groups * 2];

    let max_mac_workers = threads.min((n_teams * groups).max(1));
    let worker_packed_elems = 2 * CRT2_FLUSH_COLS;
    let worker_zb_elems = 8 * BITS_Z_STRIDE;
    let worker_stride = worker_packed_elems + worker_zb_elems;
    let mut worker_scratch = ScratchBuf::<V8>::new_uninit(max_mac_workers * worker_stride);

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

            let base_col = win0 * CRT2_FLUSH_COLS;
            let total_cols = ((win0 + b_wins) * CRT2_FLUSH_COLS).min(m) - base_col;
            let exp_total = total_cols * row_groups;
            let next_exp = AtomicUsize::new(0);
            let next_exp_ref = &next_exp;
            let t_exp = timing.then(Instant::now);
            crate::pool::broadcast(threads.min(exp_total.max(1)), |_, _| {
                let mut rows = [Rq::zero(); 4];
                loop {
                    let idx = next_exp_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= exp_total {
                        break;
                    }
                    let batch_col = idx / row_groups;
                    let row0 = (idx % row_groups) * 4;
                    let abs_col = base_col + batch_col;
                    let w = batch_col / CRT2_FLUSH_COLS;
                    let w_col = batch_col % CRT2_FLUSH_COLS;
                    let p = w_col / COLB;
                    let col = w_col % COLB;
                    let nrows = (kappa - row0).min(4);
                    for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                        *dst = expand(row0 + rr, abs_col);
                    }
                    let panel_base = (w * PANELS_PER_WIN + p) * a_panel_elems;
                    // SAFETY: AVX2 checked; disjoint `(w, p, col, row0)` writes.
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
                    // SAFETY: AVX2 checked; `masks_ptr` covers `m * r`; `packed_win` belongs to `tid`.
                    let total_win_nnz = unsafe {
                        extract_bits_window_8x(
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
                        let c_pow32 = if prime == 0 { C1_POW32 } else { C2_POW32 };
                        let slot_off = prime * D;
                        let lut_p = &luts[prime];
                        // SAFETY: `(w, g, prime)` uniquely owns `acc_idx` in `gp_zero` and `acc`.
                        let init_zero = unsafe { *zero_ptr.get().add(acc_idx) };
                        let acc_slice = unsafe { acc_ptr.get().add(acc_idx * acc_prime_len) };

                        for sb in 0..8 {
                            let lut_b = &lut_p.blocks[sb];
                            let mut zero_b = init_zero;
                            for p in 0..n_panels {
                                let nnz = panel_nnz[p] as usize;
                                if nnz == 0 {
                                    continue;
                                }
                                let n_cols_p = COLB.min(w_cols - p * COLB);
                                let red = (p == last_nz_p).then_some(c_pow32);
                                let a_panel_ptr = unsafe {
                                    a_ptr.get().add(
                                        (w * PANELS_PER_WIN + p) * a_panel_elems
                                            + slot_off * a_slot_stride,
                                    )
                                };
                                let masks_panel =
                                    unsafe { packed_win.add(p * COLB * 2) as *const u64 };
                                let tz = timing.then(Instant::now);
                                // SAFETY: AVX2 checked; `z_q` is private to `tid`.
                                unsafe {
                                    transform_bits_block8_lut(
                                        masks_panel,
                                        nnz,
                                        nch,
                                        lut_b,
                                        p_i32,
                                        z_q,
                                    );
                                }
                                if let Some(t0) = tz {
                                    local_z_ns += t0.elapsed().as_nanos() as u64;
                                }

                                let tm_t = timing.then(Instant::now);
                                let dense = nnz == n_cols_p;
                                let idx_slice = &col_idx_win[p * COLB..p * COLB + nnz];
                                for s_local in 0..8 {
                                    let s = 8 * sb + s_local;
                                    for &(lo, hi) in tiles.iter() {
                                        // SAFETY: AVX2 checked; disjoint `acc_slice` per `acc_idx`.
                                        unsafe {
                                            if dense {
                                                mac_tile_panel_dyn(
                                                    hi - lo,
                                                    z_q.add(s_local * BITS_Z_STRIDE),
                                                    a_panel_ptr.add(s * a_slot_stride + lo),
                                                    a_col_stride,
                                                    nnz,
                                                    acc_slice.add((s * ns + lo) * 2),
                                                    zero_b,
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
                                                    zero_b,
                                                    red,
                                                );
                                            }
                                        }
                                    }
                                }
                                if let Some(t0) = tm_t {
                                    local_mac_ns += t0.elapsed().as_nanos() as u64;
                                }
                                zero_b = false;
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
                    // SAFETY: AVX2 checked; `acc` is read-only during Phase 3.
                    unsafe {
                        let p1 =
                            (!z1).then(|| acc_ptr.get().add(idx_p1 * acc_prime_len) as *const V4);
                        let p2 =
                            (!z2).then(|| acc_ptr.get().add(idx_p2 * acc_prime_len) as *const V4);
                        extract_row_and_crt_flush_8x(p1, p2, ns, row, &dst_row_ptrs, nch);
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
// Products of full-size ring elements with a small-coefficient witness
// ---------------------------------------------------------------------------------------------

/// Largest `sum over columns of max_i ||y_{i, col}||_1` between two exact CRT reconstructions
/// of [`rows_times_small_witness`]: with `|limb| <= 2^31`, every coefficient of an exact limb sum
/// is at most `2^31 * sum ||y||_1` in absolute value, which must not exceed `(P1 * P2 - 1) / 2`.
pub const SMALL_L1_BUDGET: u64 = (((P1 as u64) * (P2 as u64) - 1) / 2) >> 31;

/// Per-block witness bounds for [`rows_times_small_witness`]: entry `b` is the largest over
/// chunks `i` of `sum_{col in block b} ||y_{i, col}||_1` (chunk `i` is `y[i * m ..]`, at most
/// `m` elements; blocks have `COLB` columns). Returns `None` when one block alone exceeds
/// [`SMALL_L1_BUDGET`].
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

/// Transform `run` columns `c0 + col0 ..` of the 8 witness chunks `g * 8 .. g * 8 + 8` (missing
/// chunks and entries beyond `y` are zero) modulo both primes, storing slot `s` of column `col`
/// at `z_out[s * COLB + col]` (`s < 2 D`, primes `P1` then `P2`).
///
/// # Safety
/// `z_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_small_z_cols(
    y: &[[i16; D]],
    r: usize,
    m: usize,
    g: usize,
    c0: usize,
    col0: usize,
    run: usize,
    z_out: *mut V8,
) {
    const ZERO_I16_POLY: [i16; D] = [0i16; D];
    let z = _mm256_setzero_si256();
    for col in col0..col0 + run {
        let mut ptrs = [ZERO_I16_POLY.as_ptr(); LANES];
        for (l, slot) in ptrs.iter_mut().enumerate() {
            let i = g * LANES + l;
            let idx = i * m + c0 + col;
            if i < r && idx < y.len() {
                *slot = y[idx].as_ptr();
            }
        }
        let mut x = [z; D];
        for k_blk in 0..8 {
            let k0 = 8 * k_blk;
            let mut blk: [__m256i; 8] = core::array::from_fn(|l| {
                _mm256_cvtepi16_epi32(_mm_loadu_si128(ptrs[l].add(k0) as *const __m128i))
            });
            transpose_8x8_epi32(&mut blk);
            x[k0..k0 + 8].copy_from_slice(&blk);
        }
        let mut x2 = x;
        // `i16` coefficients lie strictly inside `[-half, +half]`, so input Barrett reduction is
        // the exact identity and `ntt_fwd_u8` matches `ntt_fwd_reduce` bit-for-bit.
        ntt_fwd_u8(&mut x, &T1);
        ntt_fwd_u8(&mut x2, &T2);
        for s in 0..D {
            _mm256_store_si256(z_out.add(s * COLB + col) as *mut __m256i, x[s]);
            _mm256_store_si256(z_out.add((D + s) * COLB + col) as *mut __m256i, x2[s]);
        }
    }
}

/// `out[i * n_rows + a] = sum_c entry(a, c) * y_i[c]` in `R_q` for every chunk `i < r` of `y`
/// (chunk `i` is `y[i * m ..]`, at most `m` elements) and every row `a < n_rows`, where
/// `entry(a, c)` is the full-size ring element of row `a` at chunk-local column `c < m`.
/// `block_l1` comes from [`small_witness_block_l1`] for the same `(y, r, m)`.
///
/// Chunks occupy the 32-bit lanes of 8-chunk groups, as in [`inner_bits_col_masks`]: blocks of
/// `COLB` columns are transformed (witness columns and matrix entries, in parallel) and then
/// multiplied out with one broadcast matrix limb per `vpmuldq` pair. Each exact limb sum is
/// recovered by CRT before the accumulated `sum ||y||_1` of the next block would exceed
/// [`SMALL_L1_BUDGET`], so the result is the exact sum modulo `P` for every thread count and
/// equals the NTT-domain inner products.
///
/// # Panics
/// If [`enabled`] is false or `block_l1` does not have one entry per block.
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
    assert!(enabled(), "AVX2 CRT kernels unavailable");
    let threads = threads.max(1);
    let n_blocks = m.div_ceil(COLB);
    assert_eq!(block_l1.len(), n_blocks, "one witness bound per block");
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; n_rows]; r];
    if m == 0 || r == 0 || n_rows == 0 {
        return vec![Rq::zero(); r * n_rows];
    }
    let ns = 2 * n_rows;
    let groups = r.div_ceil(LANES);
    let row_groups = n_rows.div_ceil(4);
    // Two buffer sets: block `b` is transformed into set `b % 2` while block `b - 1` is
    // multiplied out of the other set, so each block costs one fork-join.
    // Matrix block `[slot][col][stream]`, stream = `2 * row + limb`.
    let a_col_stride = ns;
    let a_slot_stride = COLB * ns + A_STRIDE_PAD;
    let a_set = SLOTS * a_slot_stride;
    let mut a_buf = ScratchBuf::<i32>::new_uninit(2 * a_set);
    // Witness block `[group][slot][col]`.
    let z_set = groups * SLOTS * COLB;
    let mut z_buf = ScratchBuf::<V8>::new_uninit(2 * z_set);
    // Accumulators `[group][slot][stream][parity]`, lazily zeroed via `zero_acc` on the first
    // block after creation or CRT flush.
    let mut acc = ScratchBuf::<V4>::new_uninit(groups * SLOTS * ns * 2);
    let a_ptr = SyncPtr(a_buf.as_mut_ptr());
    let z_ptr = SyncPtr(z_buf.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let t_ptrs: Vec<SyncPtr<[F; D]>> = t_acc.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
    let t_ptrs = &t_ptrs;

    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();
    let slot_parts = (threads * 4).div_ceil(groups).clamp(1, SLOTS);
    let slot_chunk = SLOTS.div_ceil(slot_parts);
    let slot_parts = SLOTS.div_ceil(slot_chunk);
    let n_tasks = groups * slot_parts;

    // Transform items of a block with `n_cols` columns: `(group, col)` witness columns (both
    // primes) first, then `(col, row group)` matrix entries, split into contiguous ranges of
    // near-equal estimated cost.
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
        if let Some(b) = mb {
            since_reduce += COLB.min(m - b * COLB);
            reduce = since_reduce >= CRT2_FLUSH_COLS;
            crt_used += block_l1[b];
        }
        let zero_this = zero_acc;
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
                        // SAFETY: features checked; this task alone writes columns
                        // `col0..col0 + run` of group `g` of set `set`.
                        unsafe {
                            transform_small_z_cols(
                                y,
                                r,
                                m,
                                g,
                                c0,
                                col0,
                                run,
                                z_ptr.get().add(set * z_set + g * SLOTS * COLB),
                            );
                        }
                        item = g_end;
                    } else {
                        let col = (item - n_z) / row_groups;
                        let row0 = ((item - n_z) % row_groups) * 4;
                        let nrows = (n_rows - row0).min(4);
                        let mut rows = [Rq::zero(); 4];
                        for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                            *dst = entry(row0 + rr, c0 + col);
                        }
                        // SAFETY: features checked; this item alone writes streams
                        // `2 * row0..2 * (row0 + nrows)` of column `col` of set `set`.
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
                    let reduce_c = reduce.then_some(if s < D { C1_POW32 } else { C2_POW32 });
                    for &(lo, hi) in tiles.iter() {
                        // SAFETY: features checked; offsets lie in the buffers sized above;
                        // set `set` was completed by the previous fork-join; this task alone
                        // touches the accumulators of `(g, s)`.
                        unsafe {
                            mac_tile_panel_dyn(
                                hi - lo,
                                z_ptr.get().add(set * z_set + (g * SLOTS + s) * COLB),
                                a_ptr.get().add(set * a_set + s * a_slot_stride + lo),
                                a_col_stride,
                                n_cols,
                                acc_ptr.get().add(((g * SLOTS + s) * ns + lo) * 2),
                                zero_this,
                                reduce_c,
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
                let p_stride = D * ns * 2;
                crate::pool::par_map(threads.min(flush_tasks.max(1)), flush_tasks, |ft| {
                    let g = ft / n_rows;
                    let row = ft % n_rows;
                    let nch = LANES.min(r - g * LANES);
                    let mut dst_row_ptrs = [core::ptr::null_mut::<[F; D]>(); LANES];
                    for (l, slot) in dst_row_ptrs.iter_mut().enumerate().take(nch) {
                        // SAFETY: each `(g, row)` exclusively accesses `t_acc[g * LANES + l][row]`.
                        *slot = unsafe { t_ptrs[g * LANES + l].get().add(row) };
                    }
                    // SAFETY: AVX2 checked; `acc` is read-only during CRT flush.
                    unsafe {
                        let base = acc_ptr.get().add(g * SLOTS * ns * 2) as *const V4;
                        extract_row_and_crt_flush_8x(
                            Some(base),
                            Some(base.add(p_stride)),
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

    /// Lane-by-lane agreement of the AVX2 vector forward NTTs with the scalar forward NTT.
    #[test]
    fn avx2_ntt_matches_scalar() {
        if !enabled() {
            return;
        }
        let mut st = 7u64;
        for t in [&T1, &T2] {
            for case in 0..6 {
                let mut lanes = [[0i32; D]; LANES];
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
                let mut x = [[0i32; LANES]; D];
                for (l, lane) in lanes.iter().enumerate() {
                    for k in 0..D {
                        x[k][l] = lane[k];
                    }
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v: [__m256i; D] = core::mem::transmute(x);
                    ntt_fwd_reduce(&mut v, t);
                    core::mem::transmute::<[__m256i; D], [[i32; LANES]; D]>(v)
                };
                for (l, lane) in lanes.iter().enumerate() {
                    let mut want = *lane;
                    super::super::ntt_fwd_64(&mut want, t, true);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "reduce case {case} lane {l} slot {s}");
                    }
                }
            }
            let f3 = build_first3_bits(t);
            for case in 0..4 {
                let mut lo = [0u32; LANES];
                let mut hi = [0u32; LANES];
                for l in 0..LANES {
                    let w = splitmix(&mut st);
                    let w = match case {
                        0 => w,
                        1 => u64::MAX,
                        2 => 0,
                        _ => 1u64 << (l * 8 + 3),
                    };
                    lo[l] = w as u32;
                    hi[l] = (w >> 32) as u32;
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v = [_mm256_setzero_si256(); D];
                    ntt_fwd_bits(
                        _mm256_loadu_si256(lo.as_ptr() as *const __m256i),
                        _mm256_loadu_si256(hi.as_ptr() as *const __m256i),
                        &mut v,
                        t,
                        &f3,
                    );
                    core::mem::transmute::<[__m256i; D], [[i32; LANES]; D]>(v)
                };
                for l in 0..LANES {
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

    /// `reduce_i64` preserves congruence mod `P1` / `P2` and bounds output magnitude across the
    /// full `i64` range (including `i64::MIN` and `i64::MAX`).
    #[test]
    fn avx2_reduce_i64_exact_and_bounded() {
        if !enabled() {
            return;
        }
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let samples: Vec<i64> = [
            0,
            1,
            -1,
            i64::MIN,
            i64::MAX,
            i64::MIN + 1,
            i64::MAX - 1,
            -(1i64 << 62),
            1i64 << 62,
            5_950_000_000_000_000_000,
            -5_950_000_000_000_000_000,
            (1i64 << 32) - 1,
            -(1i64 << 32),
        ]
        .into_iter()
        .chain((0..203).map(|_| splitmix(&mut st) as i64))
        .collect();

        for (c_pow32, p) in [(C1_POW32, P1 as i64), (C2_POW32, P2 as i64)] {
            for &arr in samples.as_chunks::<4>().0 {
                // SAFETY: features checked above.
                let out = unsafe {
                    let v = _mm256_loadu_si256(arr.as_ptr() as *const __m256i);
                    let cv = _mm256_set1_epi32(c_pow32);
                    let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
                    let r = reduce_i64(v, cv, low32);
                    let mut dst = [0i64; 4];
                    _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, r);
                    dst
                };
                for (&orig, &red) in arr.iter().zip(out.iter()) {
                    assert!(red.abs() < 32 * p, "bound exceeded: orig={orig} red={red} p={p}");
                    let m_orig = (orig as i128).rem_euclid(p as i128);
                    let m_red = (red as i128).rem_euclid(p as i128);
                    assert_eq!(m_orig, m_red, "congruence failed: orig={orig} red={red} p={p}");
                }
            }
        }
    }

    /// The commitment equals the schoolbook sum mod `P` for random and extreme matrices and
    /// masks, odd shapes, and several thread counts, including more than `CRT2_FLUSH_COLS`
    /// columns (lane reductions) with all-ones masks and maximal limbs.
    #[test]
    fn avx2_inner_matches_schoolbook() {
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
            (1, 5, 7),
            (2, 64, 8),
            (4, 130, 17),
            (15, 1100, 5),
            (16, 1100, 9),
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
    fn avx2_quarter_tile_bits_matches_scalar_ntt() {
        if !enabled() {
            return;
        }
        let mut st = 0x711E_2560_1234_5678u64;
        let luts = bits_ntt_luts();
        for nch in [1usize, 3, 4, 7, 8] {
            let m = 37usize;
            let r = nch + 2;
            let mut col_masks = vec![0u64; m * r];
            for col in 0..m {
                if col % 4 == 1 {
                    continue;
                }
                for i in 0..r {
                    col_masks[col * r + i] = match (col + i) % 4 {
                        0 => splitmix(&mut st),
                        1 => u64::MAX,
                        2 => 1u64 << ((col * 5 + i * 13) % 64),
                        _ => 0,
                    };
                }
            }
            let mut packed = vec![V8([0; 8]); 2 * CRT2_FLUSH_COLS];
            let mut col_idx = [0u8; CRT2_FLUSH_COLS];
            let mut panel_nnz = [0u8; PANELS_PER_WIN];
            let nnz = unsafe {
                extract_bits_window_8x(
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
            let mut z_b = [V8([0; 8]); 8 * BITS_Z_STRIDE];
            for (prime, t) in [&T1, &T2].into_iter().enumerate() {
                let lut_p = &luts[prime];
                let bound = t.half + 25_000;
                for sb in 0..8 {
                    unsafe {
                        transform_bits_block8_lut(
                            packed.as_ptr() as *const u64,
                            nnz,
                            nch,
                            &lut_p.blocks[sb],
                            t.p,
                            z_b.as_mut_ptr(),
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
                            for s_local in 0..8 {
                                let s = 8 * sb + s_local;
                                let got = z_b[s_local * BITS_Z_STRIDE + k].0[l];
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
    fn avx2_bits_lut5_all_chunks_and_extremes_match_ntt() {
        if !enabled() {
            return;
        }
        let luts = bits_ntt_luts();
        let f3s = [build_first3_bits(&T1), build_first3_bits(&T2)];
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
        let mut st = 0x256F_5B17_C0DE_5678u64;
        for _ in 0..60 {
            all_masks.push(splitmix(&mut st));
        }

        let mut z_b = [V8([0; 8]); 8 * BITS_Z_STRIDE];
        for (prime, t) in [&T1, &T2].into_iter().enumerate() {
            let lut_p = &luts[prime];
            let bound = t.half + 25_000;
            for chunk in all_masks.chunks(LANES) {
                let mut col_buf = [0u64; LANES];
                col_buf[..chunk.len()].copy_from_slice(chunk);
                let lo_arr: [i32; LANES] = core::array::from_fn(|l| col_buf[l] as i32);
                let hi_arr: [i32; LANES] = core::array::from_fn(|l| (col_buf[l] >> 32) as i32);
                let mut ref_vecs = unsafe { [_mm256_setzero_si256(); D] };
                unsafe {
                    let lo = _mm256_loadu_si256(lo_arr.as_ptr() as *const __m256i);
                    let hi = _mm256_loadu_si256(hi_arr.as_ptr() as *const __m256i);
                    ntt_fwd_bits(lo, hi, &mut ref_vecs, t, &f3s[prime]);
                }
                let ref_arr: [[i32; LANES]; D] = unsafe { core::mem::transmute(ref_vecs) };
                for sb in 0..8 {
                    unsafe {
                        transform_bits_block8_lut(
                            col_buf.as_ptr(),
                            1,
                            chunk.len(),
                            &lut_p.blocks[sb],
                            t.p,
                            z_b.as_mut_ptr(),
                        );
                    }
                    for l in 0..LANES {
                        for s_local in 0..8 {
                            let s = 8 * sb + s_local;
                            let got = z_b[s_local * BITS_Z_STRIDE].0[l];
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

    /// The small-witness products equal the schoolbook sums mod `P` for random and extreme
    /// matrices and witnesses, chunk counts around the 8-lane groups, short and empty last
    /// chunks, witnesses that force a CRT reconstruction after every block or after several,
    /// more than `CRT2_FLUSH_COLS` columns, and several thread counts.
    #[test]
    fn avx2_small_witness_matches_schoolbook() {
        if !enabled() {
            return;
        }
        let entry = |row: usize, col: usize, case: usize| -> Rq {
            let mut st = 0xA5A5 ^ ((row as u64) << 32) ^ (col as u64) ^ ((case as u64) << 48);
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
        // (rows, chunks, chunk width, witness length, coefficient bound)
        let shapes: [(usize, usize, usize, usize, i16); 7] = [
            (5, 3, 37, 100, 1024),
            (1, 9, 70, 600, 512),
            (13, 8, 64, 512, 2500),
            (4, 17, 130, 2000, 300),
            (2, 2, 1100, 2200, 4),
            (3, 1, 5, 5, 32_767),
            (6, 31, 40, 1210, 1024),
        ];
        for (si, &(n_rows, r, m, n, bound)) in shapes.iter().enumerate() {
            for case in 0..4 {
                let mut st = 7 + si as u64 * 31 + case as u64;
                let y: Vec<[i16; D]> = (0..n)
                    .map(|col| {
                        std::array::from_fn(|k| {
                            if case == 1 || col % 7 == 0 {
                                if (k + col) % 2 == 0 { bound } else { -bound }
                            } else {
                                let span = 2 * bound as u64 + 1;
                                ((splitmix(&mut st) % span) as i64 - bound as i64) as i16
                            }
                        })
                    })
                    .collect();
                let Some(block_l1) = small_witness_block_l1(&y, r, m, 2) else {
                    assert!(bound as u64 * 64 * 64 > SMALL_L1_BUDGET, "shape {si}");
                    continue;
                };
                let mut want = vec![Rq::zero(); r * n_rows];
                for i in 0..r {
                    let lo = (i * m).min(n);
                    let len = (n - lo).min(m);
                    for a in 0..n_rows {
                        let dst = &mut want[i * n_rows + a].0;
                        for c in 0..len {
                            let e = entry(a, c, case);
                            let w = &y[lo + c];
                            for (b, &wb) in w.iter().enumerate() {
                                if wb == 0 {
                                    continue;
                                }
                                let wf = if wb < 0 { F(P - wb.unsigned_abs() as u64) } else { F(wb as u64) };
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
                    assert!(got == want, "shape {si} case {case} threads {th}");
                }
            }
        }
    }

    #[test]
    fn avx2_inv_center_and_u8_commits_match_schoolbook() {
        if !enabled() {
            return;
        }
        let mut st = 0x2560_CAFEu64;
        for (t, is_p1) in [(&T1, true), (&T2, false)] {
            for case in 0..8 {
                let vals: [i64; 8] = core::array::from_fn(|l| match (case + l) % 7 {
                    0 => splitmix(&mut st) as i64,
                    1 => i64::MAX,
                    2 => i64::MIN,
                    3 => 5_950_000_000_000_000_000,
                    4 => -5_950_000_000_000_000_000,
                    5 => 0,
                    _ => (splitmix(&mut st) as i64) >> 12,
                });
                let ae_arr: [i64; 4] = core::array::from_fn(|q| vals[2 * q]);
                let ao_arr: [i64; 4] = core::array::from_fn(|q| vals[2 * q + 1]);
                let got_c: [i32; 8] = unsafe {
                    let ae = _mm256_loadu_si256(ae_arr.as_ptr() as *const __m256i);
                    let ao = _mm256_loadu_si256(ao_arr.as_ptr() as *const __m256i);
                    let c = if is_p1 {
                        center_pair_8x::<true>(ae, ao)
                    } else {
                        center_pair_8x::<false>(ae, ao)
                    };
                    core::mem::transmute(c)
                };
                for l in 0..8 {
                    let want = if is_p1 {
                        center_i64_mod_p1(vals[l])
                    } else {
                        center_i64_mod_p2(vals[l])
                    };
                    assert_eq!(got_c[l], want, "center_pair_8x p={} lane={l} v={}", t.p, vals[l]);
                }
            }

            let mut lanes = [[0i32; D]; 8];
            for lane in &mut lanes {
                for v in lane.iter_mut() {
                    let raw = (splitmix(&mut st) % (t.p as u64)) as i32;
                    *v = if raw > t.half { raw - t.p } else { raw };
                }
            }
            let mut x = [[0i32; 8]; D];
            for l in 0..8 {
                for s in 0..D {
                    x[s][l] = lanes[l][s];
                }
            }
            let got_inv: [[i32; 8]; D] = unsafe {
                let mut v: [__m256i; D] = core::mem::transmute(x);
                ntt_inv_8x(&mut v, t);
                core::mem::transmute(v)
            };
            for (l, lane) in lanes.iter_mut().enumerate() {
                ntt_inv_64(lane, t);
                for s in 0..D {
                    assert_eq!(got_inv[s][l], lane[s], "ntt_inv_8x p={} lane={l} s={s}", t.p);
                }
            }
        }

        let entry = |row: usize, col: usize, case: usize| -> Rq {
            let mut s = 0x3344 ^ ((row as u64) << 32) ^ (col as u64);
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
        for &(kappa, m, r) in &[(5usize, 65usize, 1usize), (12, 576, 11), (17, 1100, 3)] {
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
                    assert!(got == want, "u8 avx2 kappa={kappa} m={m} r={r} case={case} th={th}");
                }
            }
        }
    }
}
