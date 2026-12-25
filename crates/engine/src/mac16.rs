//! Lazy-reduction signed-`i16` multiply-accumulate and 4-layer incomplete negacyclic NTT
//! over `R_q = Z_q[X]/(X^64 + 1)`, `q = 2^64 - 2^32 - 31`.
//!
//! Two complementary primitives are provided:
//! - [`Mac16Acc`]: lazy-reduction signed-`i16` multiply-accumulate delegating to `Rq::mac_small`.
//!   Witness blocks with all coefficients in `[-128, 127]` use a single `Rq::mac_small` call via
//!   a `+128` shift; general `i16` blocks decompose `(s + 32768)` into `(lo8, hi8)` bytes for
//!   two `Rq::mac_small` calls. All centering biases are merged and subtracted once at `finish()`.
//! - [`RqNtt`] and [`RqNttAcc`]: exact 4-layer radix-2 incomplete negacyclic NTT splitting
//!   `R_q ≅ prod_{s=0}^{15} F_q[X]/(X^4 - psi_s)` (since `32 | (q - 1)` and `64 ∤ (q - 1)`).
//!   Accumulating degree-4 slot products in unreduced degree-6 `(lo: u128, hi: u64)` lanes defers
//!   both modular reduction and `psi_s` folding to a single `finish` call per inner product.

use crate::field::{reduce128_pub, F, P};
use crate::ring::{reduce_u128, Rq, D};
#[cfg(not(target_arch = "aarch64"))]
use std::thread;

const EPSILON: u64 = (1u64 << 32) + 31;
/// Exact residue `2^128 mod P = (2^32 + 31)^2 mod P = 63 * 2^32 + 992`.
const EPSILON_SQ_MOD_P: u128 = 63 * (1u128 << 32) + 992;

#[inline(always)]
const fn canon_const(x: u64) -> u64 {
    if x >= P {
        x - P
    } else {
        x
    }
}

#[inline(always)]
const fn reduce128_const(x: u128) -> u64 {
    let t = (x as u64 as u128) + (x >> 64) * (EPSILON as u128);
    let t = (t as u64 as u128) + (t >> 64) * (EPSILON as u128);
    let (lo, carry) = (t as u64).overflowing_add((t >> 64) as u64 * EPSILON);
    canon_const(if carry { lo + EPSILON } else { lo })
}

#[inline(always)]
const fn mul_const(a: u64, b: u64) -> u64 {
    reduce128_const(crate::field::mul_wide(a, b))
}

#[inline(always)]
const fn pow_const(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_const(acc, base);
        }
        base = mul_const(base, base);
        exp >>= 1;
    }
    acc
}

/// Primitive 32nd root of unity `zeta = 3^((P - 1) / 32) mod P` (`zeta^16 == -1 mod P`).
const ZETA: u64 = pow_const(3, (P - 1) / 32);

/// Multiplicative inverse of 16 modulo `P`.
const INV_16: F = F(pow_const(16, P - 2));

/// Multiplicative inverses for 7-point Toom-4 interpolation modulo `P`.
const INV_2: F = F(pow_const(2, P - 2));
const INV_3: F = F(pow_const(3, P - 2));
const INV_4: F = F(pow_const(4, P - 2));
const INV_45: F = F(pow_const(45, P - 2));

/// Constants for balanced signed 22-bit Toom-3 limb multiplication modulo `P`.
const HALF_P: u64 = (P - 1) / 2;
/// `2^88 mod P = 2^24 * EPSILON = 2^56 + 31 * 2^24`.
const POW2_88_MOD_P: i128 = (1i128 << 56) + (31i128 << 24);
/// Exact inverse of 3 modulo `2^64` for exact signed division by 3 in Toom-3 interpolation.
const INV3_MOD_2_64: i64 = 0xAAAA_AAAA_AAAA_AAABu64 as i64;
/// Positive multiple of `P` (`2^62 * P < 2^126`) shifting signed Toom-3 sums into `[0, 2^127)`.
const TOOM3_I128_BIAS: i128 = (1i128 << 62) * (P as i128);

const fn build_u8_mul_lut(w: F) -> [F; 256] {
    let mut out = [F::ZERO; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = F(mul_const(i as u64, w.0));
        i += 1;
    }
    out
}

/// 2 KB L1D-resident lookup tables for multiplication of an 8-bit pixel by the radix-4 NTT
/// twiddles `zeta^4`, `zeta^8`, `zeta^12` (eliminates all 64 multiplications in layers 0 and 1).
const LUT_Z4: [F; 256] = build_u8_mul_lut(ZETA_POW[4]);
const LUT_Z8: [F; 256] = build_u8_mul_lut(ZETA_POW[8]);
const LUT_Z12: [F; 256] = build_u8_mul_lut(ZETA_POW[12]);

const fn build_zeta_pows() -> [F; 32] {
    let mut out = [F::ZERO; 32];
    let mut cur = 1u64;
    let mut i = 0;
    while i < 32 {
        out[i] = F(cur);
        cur = mul_const(cur, ZETA);
        i += 1;
    }
    out
}

const ZETA_POW: [F; 32] = build_zeta_pows();

const fn bitrev(x: usize, bits: usize) -> usize {
    let mut r = 0usize;
    let mut i = 0;
    while i < bits {
        r = (r << 1) | ((x >> i) & 1);
        i += 1;
    }
    r
}

/// Forward NTT butterfly twiddles for layers 0..4 (1, 2, 4, 8 twiddles).
const FWD_L0: F = ZETA_POW[8];
const FWD_L1: [F; 2] = [ZETA_POW[4], ZETA_POW[12]];
const FWD_L2: [F; 4] = [ZETA_POW[2], ZETA_POW[10], ZETA_POW[6], ZETA_POW[14]];
const FWD_L3: [F; 8] = [
    ZETA_POW[1],
    ZETA_POW[9],
    ZETA_POW[5],
    ZETA_POW[13],
    ZETA_POW[3],
    ZETA_POW[11],
    ZETA_POW[7],
    ZETA_POW[15],
];

/// Inverse NTT butterfly twiddles `w^{-1} = zeta^{32 - e}` for layers 3, 2, 1, and `INV_16 * w_0^{-1}`.
const INV_L3: [F; 8] = [
    ZETA_POW[31],
    ZETA_POW[23],
    ZETA_POW[27],
    ZETA_POW[19],
    ZETA_POW[29],
    ZETA_POW[21],
    ZETA_POW[25],
    ZETA_POW[17],
];
const INV_L2: [F; 4] = [ZETA_POW[30], ZETA_POW[22], ZETA_POW[26], ZETA_POW[18]];
const INV_L1: [F; 2] = [ZETA_POW[28], ZETA_POW[20]];
const INV_L0_SCALED: F = F(mul_const(INV_16.0, ZETA_POW[24].0));

const fn build_slot_psis() -> [F; 16] {
    let mut out = [F::ZERO; 16];
    let mut s = 0;
    while s < 16 {
        let exp = (2 * bitrev(s, 4) + 1) & 31;
        out[s] = ZETA_POW[exp];
        s += 1;
    }
    out
}

/// Degree-4 slot moduli `psi_s` such that slot `s` represents `F_q[X]/(X^4 - psi_s)`.
const SLOT_PSIS: [F; 16] = build_slot_psis();

/// Multiplier by a fixed field element `w`. On AArch64 it also carries `w` in Montgomery form
/// (`wr = w * 2^64 mod P`) and `wq = wr * P^{-1} mod 2^64`, which turn the product and its
/// reduction into three multiply instructions (see [`tw_mul`]).
#[derive(Clone, Copy)]
struct Tw {
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    w: F,
    #[cfg(target_arch = "aarch64")]
    wr: u64,
    #[cfg(target_arch = "aarch64")]
    wq: u64,
}

/// `P^{-1} mod 2^64` by Newton iteration (each step doubles the number of correct low bits).
#[cfg(target_arch = "aarch64")]
const P_INV_MOD_2_64: u64 = {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(P.wrapping_mul(inv)));
        i += 1;
    }
    inv
};

#[cfg(target_arch = "aarch64")]
const _: () = assert!(P.wrapping_mul(P_INV_MOD_2_64) == 1);

const fn tw(w: F) -> Tw {
    #[cfg(target_arch = "aarch64")]
    {
        let wr = mul_const(w.0, EPSILON);
        Tw { w, wr, wq: wr.wrapping_mul(P_INV_MOD_2_64) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Tw { w }
    }
}

const fn tw_array<const N: usize>(ws: [F; N]) -> [Tw; N] {
    let mut out = [tw(F::ZERO); N];
    let mut i = 0;
    while i < N {
        out[i] = tw(ws[i]);
        i += 1;
    }
    out
}

/// Canonical `x * w mod P` for any `x in [0, 2^64)`.
///
/// AArch64: with `m = x * wq mod 2^64`, the low halves of `x * wr` and `m * P` agree, so
/// `x * w = (x * wr - m * P) / 2^64 = hi(x * wr) - hi(m * P) (mod P)`, a value in `(-P, P)`
/// that one conditional addition makes canonical. Other targets use [`F::mul`]; both return
/// the same canonical residue.
#[inline(always)]
fn tw_mul(x: u64, t: &Tw) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let m = x.wrapping_mul(t.wq);
        let hi_xw = ((x as u128 * t.wr as u128) >> 64) as u64;
        let hi_mp = ((m as u128 * P as u128) >> 64) as u64;
        let (d, borrow) = hi_xw.overflowing_sub(hi_mp);
        if borrow {
            d.wrapping_add(P)
        } else {
            d
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        F(x).mul(t.w).0
    }
}

/// Canonical residue of `w0 + w1 * 2^64 + w2 * 2^128` for `w2 < 2^24`: the fold
/// `w2 * (2^128 mod P) = w2 * (63 * 2^32 + 992) < 2^62` is formed with shifts (in assembly, so
/// that the compiler cannot turn it back into a multiplication) and added to the low two
/// words; a carry out of them is one more `2^128`, added to a then-small value. The 128-bit
/// reduction follows.
#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
#[inline(always)]
fn reduce192_small_shift(w0: u64, w1: u64, w2: u64) -> u64 {
    debug_assert!(w2 < (1 << 24));
    let lo: u64;
    let hi: u64;
    // SAFETY: pure arithmetic on general-purpose registers, no memory access.
    unsafe {
        core::arch::asm!(
            "lsl   {f}, {w2}, #6",
            "sub   {f}, {f}, {w2}",
            "lsl   {f}, {f}, #32",
            "lsl   {g}, {w2}, #10",
            "lsl   {t}, {w2}, #5",
            "sub   {g}, {g}, {t}",
            "add   {f}, {f}, {g}",
            "adds  {lo}, {w0}, {f}",
            "adcs  {hi}, {w1}, xzr",
            "csel  {t}, {e2}, xzr, cs",
            "adds  {lo}, {lo}, {t}",
            "adc   {hi}, {hi}, xzr",
            w0 = in(reg) w0,
            w1 = in(reg) w1,
            w2 = in(reg) w2,
            e2 = in(reg) EPSILON_SQ_MOD_P as u64,
            f = out(reg) _,
            g = out(reg) _,
            t = out(reg) _,
            lo = out(reg) lo,
            hi = out(reg) hi,
            options(pure, nomem, nostack),
        );
    }
    reduce128_pub((lo as u128) | ((hi as u128) << 64))
}

const FWD_L0_TW: Tw = tw(FWD_L0);
const FWD_L1_TW: [Tw; 2] = tw_array(FWD_L1);
const FWD_L2_TW: [Tw; 4] = tw_array(FWD_L2);
const FWD_L3_TW: [Tw; 8] = tw_array(FWD_L3);
const INV_L3_TW: [Tw; 8] = tw_array(INV_L3);
const INV_L2_TW: [Tw; 4] = tw_array(INV_L2);
const INV_L1_TW: [Tw; 2] = tw_array(INV_L1);
const INV_L0_SCALED_TW: Tw = tw(INV_L0_SCALED);
const INV_16_TW: Tw = tw(INV_16);
const SLOT_PSIS_TW: [Tw; 16] = tw_array(SLOT_PSIS);

/// Lazy addition modulo `P`: given arbitrary `u in [0, 2^64)` and canonical `t < P`,
/// returns `r in [0, 2^64)` congruent to `u + t (mod P)` without a final `canon` compare.
#[inline(always)]
fn add_lazy(u: u64, t_canon: u64) -> u64 {
    let (s, c) = u.overflowing_add(t_canon);
    if c { s.wrapping_add(EPSILON) } else { s }
}

/// Lazy subtraction modulo `P`: given arbitrary `u in [0, 2^64)` and canonical `t < P`,
/// returns `r in [0, 2^64)` congruent to `u - t (mod P)` without a final `canon` compare.
#[inline(always)]
fn sub_lazy(u: u64, t_canon: u64) -> u64 {
    let (d, b) = u.overflowing_sub(t_canon);
    if b { d.wrapping_sub(EPSILON) } else { d }
}

/// Convert a signed `i16` to its canonical residue in `F_q`.
#[inline(always)]
fn i16_to_f(v: i16) -> F {
    if v >= 0 {
        F(v as u64)
    } else {
        F(P - (v.unsigned_abs() as u64))
    }
}

/// Convert a signed `i64` to its canonical residue in `F_q`.
#[inline(always)]
fn i64_to_f_fast(v: i64) -> F {
    if v >= 0 {
        F::from_u64(v as u64)
    } else {
        F::from_u64(v.unsigned_abs()).neg()
    }
}

/// Add `prod: u128` into a 192-bit accumulator `(lo: u128, hi: u64)`.
#[inline(always)]
fn add_u192(lo: &mut u128, hi: &mut u64, prod: u128) {
    let (next, carry) = lo.overflowing_add(prod);
    *lo = next;
    *hi = hi.wrapping_add(carry as u64);
}

/// Reduce a 192-bit integer `lo + hi * 2^128` modulo `P` (exact for all `(lo, hi)`).
///
/// Using `2^64 ≡ EPSILON` and `2^128 ≡ EPSILON_SQ_MOD_P (mod P)`:
/// `t = lo0 + lo1 * EPSILON + hi * EPSILON_SQ_MOD_P < 2^103` (never overflows `u128` even at
/// `lo = u128::MAX, hi = u64::MAX`), so one more 64-bit fold reduces `t >> 64` to `<= 65`.
#[inline(always)]
fn reduce_u192(lo: u128, hi: u64) -> F {
    let t = (lo as u64 as u128)
        + (lo >> 64) * (EPSILON as u128)
        + (hi as u128) * EPSILON_SQ_MOD_P;
    let t2 = (t as u64 as u128) + (t >> 64) * (EPSILON as u128);
    let (r, carry) = (t2 as u64).overflowing_add((t2 >> 64) as u64 * EPSILON);
    F(canon_const(if carry { r + EPSILON } else { r }))
}

/// Zero-MUL reduction of `lo0 + lo1 * 2^64 + hi * 2^128` modulo `P` when `hi < (1 << 24)`.
///
/// Exploits `2^128 ≡ 63 * 2^32 + 992 = ((1<<6) - 1) * 2^32 + ((1<<10) - (1<<5)) (mod P)` so
/// `hi * EPSILON_SQ_MOD_P < 2^62` fits in `u64` using only shifts and subtracts.
#[inline(always)]
fn reduce_u192_small(lo0: u64, lo1: u64, hi: u64) -> F {
    debug_assert!(hi < (1 << 24));
    let hi_fold = (((hi << 6) - hi) << 32) + ((hi << 10) - (hi << 5));
    let (s0, c0) = lo0.overflowing_add(hi_fold);
    let (s1, c1) = lo1.overflowing_add(c0 as u64);
    let (s0, c2) = if c1 {
        s0.overflowing_add(EPSILON_SQ_MOD_P as u64)
    } else {
        (s0, false)
    };
    let s1 = s1 + (c2 as u64);
    F(reduce128_pub((s0 as u128) | ((s1 as u128) << 64)))
}

/// Lazy-reduction signed-`i16` ring multiply-accumulator backed by `Rq::mac_small`.
///
/// Accumulates `sum_j a_j * s_j` in `R_q` for arbitrary `a_j: &Rq` and `s_j: &[i16; 64]`.
/// Entries whose coefficients all lie in `[-128, 127]` take a single `Rq::mac_small` pass;
/// general `i16` entries split `(s + 32768)` into `(lo8, hi8)` bytes for two `Rq::mac_small`
/// passes. Centering biases are folded once in `finish()`.
#[derive(Clone)]
pub struct Mac16Acc {
    acc_lo: [F; D],
    acc_hi: [F; D],
    bias128_sum: [u128; D],
    bias32768_sum: [u128; D],
    has_hi: bool,
    has_bias128: bool,
    has_bias32768: bool,
}

impl Default for Mac16Acc {
    fn default() -> Self {
        Self::new()
    }
}

impl Mac16Acc {
    /// Create a zero-initialized signed-`i16` accumulator.
    #[inline]
    pub fn new() -> Self {
        Self {
            acc_lo: [F::ZERO; D],
            acc_hi: [F::ZERO; D],
            bias128_sum: [0u128; D],
            bias32768_sum: [0u128; D],
            has_hi: false,
            has_bias128: false,
            has_bias32768: false,
        }
    }

    /// Accumulate `a * s` when the caller knows every entry of `s` lies in `[-128, 127]`.
    #[inline]
    pub fn mac_i8_range(&mut self, a: &Rq, s: &[i16; D]) {
        let mut shifted = [0u64; D];
        for k in 0..D {
            debug_assert!((-128..=127).contains(&s[k]));
            shifted[k] = (s[k] as i32 + 128) as u64;
        }
        a.mac_small(&shifted, &mut self.acc_lo);
        for k in 0..D {
            self.bias128_sum[k] += a.0[k].0 as u128;
        }
        self.has_bias128 = true;
    }

    /// Accumulate `a * s` for an arbitrary signed `s: &[i16; D]`, automatically taking the
    /// single-call `[-128, 127]` fast path when `s` fits in signed 8 bits.
    #[inline]
    pub fn mac_i16(&mut self, a: &Rq, s: &[i16; D]) {
        let mut oob = 0i32;
        for &v in s {
            oob |= (v as i32 + 128) & !0xff;
        }
        if oob == 0 {
            self.mac_i8_range(a, s);
            return;
        }
        let mut lo = [0u64; D];
        let mut hi = [0u64; D];
        for k in 0..D {
            let u = (s[k] as u16) ^ 0x8000;
            lo[k] = (u & 0xff) as u64;
            hi[k] = (u >> 8) as u64;
        }
        a.mac_small(&lo, &mut self.acc_lo);
        a.mac_small(&hi, &mut self.acc_hi);
        for k in 0..D {
            self.bias32768_sum[k] += a.0[k].0 as u128;
        }
        self.has_hi = true;
        self.has_bias32768 = true;
    }

    /// Finalize the accumulated ring element `sum_j a_j * s_j` in `R_q`.
    pub fn finish(&self) -> Rq {
        let mut out = self.acc_lo;
        let f256 = F(256);
        if self.has_hi {
            for k in 0..D {
                out[k] = out[k].add(self.acc_hi[k].mul(f256));
            }
        }
        if self.has_bias128 || self.has_bias32768 {
            let mut bias_sum = [F::ZERO; D];
            for k in 0..D {
                let mut v = F::ZERO;
                if self.has_bias128 {
                    v = reduce_u128(self.bias128_sum[k]);
                }
                if self.has_bias32768 {
                    v = v.add(reduce_u128(self.bias32768_sum[k]).mul(f256));
                }
                bias_sum[k] = v;
            }
            let ones128 = [128u64; D];
            let mut bias_prod = [F::ZERO; D];
            Rq(bias_sum).mac_small(&ones128, &mut bias_prod);
            for k in 0..D {
                out[k] = out[k].sub(bias_prod[k]);
            }
        }
        Rq(out)
    }
}

/// Accumulate a single signed-`i16` ring product `acc += a * s` using `Mac16Acc`.
#[inline]
pub fn mac_i16_into(a: &Rq, s: &[i16; D], acc: &mut [F; D]) {
    let mut m = Mac16Acc::new();
    m.mac_i16(a, s);
    let prod = m.finish();
    for k in 0..D {
        acc[k] = acc[k].add(prod.0[k]);
    }
}

/// Compute `<row, y>` in `R_q` using `Mac16Acc` (single-threaded).
pub fn inner_product_rq_i16_mac16(row: &[Rq], y: &[[i16; D]]) -> Rq {
    assert_eq!(row.len(), y.len(), "inner product lengths must match");
    let mut acc = Mac16Acc::new();
    for (a, s) in row.iter().zip(y.iter()) {
        acc.mac_i16(a, s);
    }
    acc.finish()
}

/// Degree-4 incomplete negacyclic NTT representation of an element of `R_q = Z_q[X]/(X^64 + 1)`.
///
/// Layout: `16` consecutive 4-coefficient slots where slot `s` (`0..16`, coefficients `4*s..4*s+4`)
/// holds `a(X) mod (X^4 - SLOT_PSIS[s])`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RqNtt(pub [F; D]);

impl RqNtt {
    /// Zero element in NTT domain.
    #[inline]
    pub const fn zero() -> Self {
        Self([F::ZERO; D])
    }

    /// Forward 4-layer radix-2 negacyclic NTT: `Rq -> RqNtt` (128 `F::mul`s).
    ///
    /// Dispatches to AVX-512F (8 lanes), AVX2 (4 lanes), 2-lane NEON on AArch64 cores with slow
    /// scalar 64-bit multiplication, or scalar, producing bit-identical canonical outputs in `[0, P)`.
    #[inline]
    pub fn forward(a: &Rq) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::avx512_allowed() {
                // SAFETY: AVX-512F support was verified above.
                return unsafe { forward_avx512f(a) };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: AVX2 support was verified above.
                return unsafe { forward_avx2(a) };
            }
        }
        #[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
        if crate::greyhound::a64_commit_kernel_on(crate::greyhound::A64_K_RQ_NTT)
            && !crt2::in_order_arm_core()
        {
            // SAFETY: NEON is baseline on AArch64.
            return unsafe { forward_neon(a) };
        }
        Self::forward_scalar(a)
    }

    /// Scalar reference forward 4-layer radix-2 negacyclic NTT.
    ///
    /// Layers 0..2 use 3-instruction `add_lazy`/`sub_lazy` (outputs in `[0, 2^64)`, since `F::mul`
    /// reduces any `u64` input to canonical `< P`); layer 3 canonicalizes to `[0, P)`.
    #[inline]
    pub(crate) fn forward_scalar(a: &Rq) -> Self {
        let mut x = [0u64; D];
        for k in 0..D {
            x[k] = a.0[k].0;
        }

        // Layer 0: half = 32, 1 block.
        let w = &FWD_L0_TW;
        for j in 0..32 {
            let u = x[j];
            let t = tw_mul(x[j + 32], w);
            x[j] = add_lazy(u, t);
            x[j + 32] = sub_lazy(u, t);
        }

        // Layer 1: half = 16, 2 blocks.
        for b in 0..2 {
            let start = b * 32;
            let w = &FWD_L1_TW[b];
            for j in start..start + 16 {
                let u = x[j];
                let t = tw_mul(x[j + 16], w);
                x[j] = add_lazy(u, t);
                x[j + 16] = sub_lazy(u, t);
            }
        }

        // Layer 2: half = 8, 4 blocks.
        for b in 0..4 {
            let start = b * 16;
            let w = &FWD_L2_TW[b];
            for j in start..start + 8 {
                let u = x[j];
                let t = tw_mul(x[j + 8], w);
                x[j] = add_lazy(u, t);
                x[j + 8] = sub_lazy(u, t);
            }
        }

        // Layer 3: half = 4, 8 blocks (canonical outputs in [0, P)).
        let mut out = [F::ZERO; D];
        for b in 0..8 {
            let start = b * 8;
            let w = &FWD_L3_TW[b];
            for j in start..start + 4 {
                let u = x[j];
                let t = tw_mul(x[j + 4], w);
                out[j] = F(canon_const(add_lazy(u, t)));
                out[j + 4] = F(canon_const(sub_lazy(u, t)));
            }
        }

        Self(out)
    }

    /// Lift unsigned `u8` coefficients into `F_q` and run the forward 4-layer NTT using
    /// multiplication-free radix-4 LUT butterflies for layers 0 and 1 (64 `F::mul`s total).
    #[inline]
    pub fn forward_u8(px: &[u8; D]) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::avx512_allowed() {
                // SAFETY: AVX-512F support was verified above.
                return unsafe { forward_u8_avx512f(px) };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: AVX2 support was verified above.
                return unsafe { forward_u8_avx2(px) };
            }
        }
        #[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
        if crate::greyhound::a64_commit_kernel_on(crate::greyhound::A64_K_RQ_NTT)
            && !crt2::in_order_arm_core()
        {
            // SAFETY: NEON is baseline on AArch64.
            return unsafe { forward_u8_neon(px) };
        }
        Self::forward_u8_scalar(px)
    }

    #[inline]
    fn forward_u8_scalar(px: &[u8; D]) -> Self {
        let mut x = [0u64; D];
        for j in 0..16 {
            let x0 = px[j] as u64;
            let b1 = px[j + 16] as usize;
            let b2 = px[j + 32] as usize;
            let b3 = px[j + 48] as usize;
            let p2 = LUT_Z8[b2].0;
            let a0 = add_lazy(x0, p2);
            let a2 = sub_lazy(x0, p2);
            let t0 = LUT_Z4[b1].add(LUT_Z12[b3]).0;
            let t1 = LUT_Z12[b1].add(LUT_Z4[b3]).0;
            x[j] = add_lazy(a0, t0);
            x[j + 16] = sub_lazy(a0, t0);
            x[j + 32] = add_lazy(a2, t1);
            x[j + 48] = sub_lazy(a2, t1);
        }
        for b in 0..4 {
            let start = b * 16;
            let w = FWD_L2[b];
            for j in start..start + 8 {
                let u = x[j];
                let t = F(x[j + 8]).mul(w).0;
                x[j] = add_lazy(u, t);
                x[j + 8] = sub_lazy(u, t);
            }
        }
        let mut out = [F::ZERO; D];
        for b in 0..8 {
            let start = b * 8;
            let w = FWD_L3[b];
            for j in start..start + 4 {
                let u = x[j];
                let t = F(x[j + 4]).mul(w).0;
                out[j] = F(canon_const(add_lazy(u, t)));
                out[j + 4] = F(canon_const(sub_lazy(u, t)));
            }
        }
        Self(out)
    }

    /// Lift signed `i16` coefficients into `F_q` and run the forward 4-layer NTT.
    #[inline]
    pub fn forward_i16(s: &[i16; D]) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::avx512_allowed() {
                // SAFETY: AVX-512F support was verified above.
                return unsafe { forward_i16_avx512f(s) };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: AVX2 support was verified above.
                return unsafe { forward_i16_avx2(s) };
            }
        }
        #[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
        if crate::greyhound::a64_commit_kernel_on(crate::greyhound::A64_K_RQ_NTT)
            && !crt2::in_order_arm_core()
        {
            // SAFETY: NEON is baseline on AArch64.
            return unsafe { forward_i16_neon(s) };
        }
        Self::forward_i16_scalar(s)
    }

    #[inline]
    fn forward_i16_scalar(s: &[i16; D]) -> Self {
        let mut coeffs = [F::ZERO; D];
        for k in 0..D {
            coeffs[k] = i16_to_f(s[k]);
        }
        Self::forward_scalar(&Rq(coeffs))
    }

    /// Lift signed `i64` coefficients into `F_q` and run the forward 4-layer NTT.
    #[inline]
    pub fn forward_i64(z: &[i64; D]) -> Self {
        let mut coeffs = [F::ZERO; D];
        for k in 0..D {
            coeffs[k] = i64_to_f_fast(z[k]);
        }
        Self::forward(&Rq(coeffs))
    }

    /// Inverse 4-layer Gentleman--Sande negacyclic NTT: `RqNtt -> Rq` (160 `F::mul`s).
    #[inline]
    pub fn inverse(&self) -> Rq {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::avx512_allowed() {
                // SAFETY: AVX-512F support was verified above.
                return unsafe { inverse_avx512f(self) };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: AVX2 support was verified above.
                return unsafe { inverse_avx2(self) };
            }
        }
        #[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
        if crate::greyhound::a64_commit_kernel_on(crate::greyhound::A64_K_RQ_NTT)
            && !crt2::in_order_arm_core()
        {
            // SAFETY: NEON is baseline on AArch64.
            return unsafe { inverse_neon(self) };
        }
        self.inverse_scalar()
    }

    #[inline]
    pub(crate) fn inverse_scalar(&self) -> Rq {
        let mut x = self.0;

        // Layer 3 inverse: half = 4, 8 blocks.
        for b in 0..8 {
            let start = b * 8;
            let w_inv = &INV_L3_TW[b];
            for j in start..start + 4 {
                let u = x[j];
                let v = x[j + 4];
                x[j] = u.add(v);
                x[j + 4] = F(tw_mul(u.sub(v).0, w_inv));
            }
        }

        // Layer 2 inverse: half = 8, 4 blocks.
        for b in 0..4 {
            let start = b * 16;
            let w_inv = &INV_L2_TW[b];
            for j in start..start + 8 {
                let u = x[j];
                let v = x[j + 8];
                x[j] = u.add(v);
                x[j + 8] = F(tw_mul(u.sub(v).0, w_inv));
            }
        }

        // Layer 1 inverse: half = 16, 2 blocks.
        for b in 0..2 {
            let start = b * 32;
            let w_inv = &INV_L1_TW[b];
            for j in start..start + 16 {
                let u = x[j];
                let v = x[j + 16];
                x[j] = u.add(v);
                x[j + 16] = F(tw_mul(u.sub(v).0, w_inv));
            }
        }

        // Layer 0 inverse folded with 1/16: half = 32, 1 block.
        for j in 0..32 {
            let u = x[j];
            let v = x[j + 32];
            x[j] = F(tw_mul(u.add(v).0, &INV_16_TW));
            x[j + 32] = F(tw_mul(u.sub(v).0, &INV_L0_SCALED_TW));
        }

        Rq(x)
    }

    /// Scale all 64 NTT coefficients by a base-field scalar `s in F_q`.
    #[inline]
    pub fn scale(&self, s: F) -> Self {
        if s == F::ONE {
            return *self;
        }
        if s == F::ZERO {
            return Self::zero();
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::avx512_allowed() {
                // SAFETY: AVX-512F support was verified above.
                return unsafe { scale_avx512f(self, s) };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: AVX2 support was verified above.
                return unsafe { scale_avx2(self, s) };
            }
        }
        #[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
        if crate::greyhound::a64_commit_kernel_on(crate::greyhound::A64_K_RQ_NTT)
            && !crt2::in_order_arm_core()
        {
            // SAFETY: NEON is baseline on AArch64.
            return unsafe { scale_neon(self, s) };
        }
        self.scale_scalar(s)
    }

    #[inline]
    fn scale_scalar(&self, s: F) -> Self {
        let mut out = [F::ZERO; D];
        for k in 0..D {
            out[k] = self.0[k].mul(s);
        }
        Self(out)
    }

    /// Pointwise degree-4 slot multiplication in `prod_{s=0}^{15} F_q[X]/(X^4 - psi_s)`.
    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut acc = RqNttAcc::new();
        acc.mac(self, rhs);
        acc.finish_ntt()
    }
}

// ============================================================================
// AArch64 2-lane NEON RqNtt kernels using 32-bit `vmull_u32` limb folding
// ============================================================================

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
#[inline]
unsafe fn mul_mod_p_neon(
    a: core::arch::aarch64::uint64x2_t,
    w_lo: core::arch::aarch64::uint32x2_t,
    w_hi: core::arch::aarch64::uint32x2_t,
    v_mask32: core::arch::aarch64::uint64x2_t,
    v_eps: core::arch::aarch64::uint64x2_t,
    v_p: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;

    let a_lo = vmovn_u64(a);
    let a_hi = vshrn_n_u64::<32>(a);
    let m0 = vmull_u32(a_lo, w_lo);
    let m1 = vmull_u32(a_lo, w_hi);
    let m2 = vmull_u32(a_hi, w_lo);
    let m3 = vmull_u32(a_hi, w_hi);

    let m0_lo = vandq_u64(m0, v_mask32);
    let m0_hi = vshrq_n_u64::<32>(m0);
    let m1_lo = vandq_u64(m1, v_mask32);
    let m1_hi = vshrq_n_u64::<32>(m1);
    let m2_lo = vandq_u64(m2, v_mask32);
    let m2_hi = vshrq_n_u64::<32>(m2);
    let m3_lo = vandq_u64(m3, v_mask32);
    let m3_hi = vshrq_n_u64::<32>(m3);

    let s32 = vaddq_u64(vaddq_u64(m0_hi, m1_lo), m2_lo);
    let s64 = vaddq_u64(vaddq_u64(m1_hi, m2_hi), m3_lo);
    let mid = vaddq_u64(vaddq_u64(s32, s64), vshlq_n_u64::<5>(m3_hi));
    let mid_lo = vandq_u64(mid, v_mask32);
    let mid_hi = vshrq_n_u64::<32>(mid);

    let k31 = vaddq_u64(vaddq_u64(s64, m3_hi), mid_hi);
    let low2 = vaddq_u64(m0_lo, vsubq_u64(vshlq_n_u64::<5>(k31), k31));
    let hi2 = vaddq_u64(vaddq_u64(mid_lo, mid_hi), vshrq_n_u64::<32>(low2));
    // `hi2 <= 2^32 + 161`, so `hi2 >= 2^32` iff `hi2 > 0xFFFF_FFFF`.
    let c_mask = vcgtq_u64(hi2, v_mask32);
    let res0 = vorrq_u64(vshlq_n_u64::<32>(hi2), vandq_u64(low2, v_mask32));
    let res = vaddq_u64(res0, vandq_u64(c_mask, v_eps));
    let ge_p = vcgeq_u64(res, v_p);
    vsubq_u64(res, vandq_u64(ge_p, v_p))
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
#[inline]
unsafe fn add_sub_lazy_neon(
    u: core::arch::aarch64::uint64x2_t,
    t_canon: core::arch::aarch64::uint64x2_t,
    v_eps: core::arch::aarch64::uint64x2_t,
) -> (core::arch::aarch64::uint64x2_t, core::arch::aarch64::uint64x2_t) {
    use core::arch::aarch64::*;

    let s = vaddq_u64(u, t_canon);
    let c = vcltq_u64(s, u);
    let sum = vaddq_u64(s, vandq_u64(c, v_eps));

    let d = vsubq_u64(u, t_canon);
    let b = vcltq_u64(u, t_canon);
    let diff = vsubq_u64(d, vandq_u64(b, v_eps));
    (sum, diff)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
#[inline]
unsafe fn canon_neon(
    x: core::arch::aarch64::uint64x2_t,
    v_p: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    let ge_p = vcgeq_u64(x, v_p);
    vsubq_u64(x, vandq_u64(ge_p, v_p))
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
#[inline]
unsafe fn forward_layers23_neon(x: &mut [u64; D]) -> RqNtt {
    use core::arch::aarch64::*;

    let v_mask32 = vdupq_n_u64(0xFFFF_FFFF);
    let v_eps = vdupq_n_u64(EPSILON);
    let v_p = vdupq_n_u64(P);
    let xp = x.as_mut_ptr();

    for b in 0..4 {
        let start = b * 16;
        let w = FWD_L2[b].0;
        let w_lo = vdup_n_u32(w as u32);
        let w_hi = vdup_n_u32((w >> 32) as u32);
        for k in (0..8).step_by(2) {
            let p_u = xp.add(start + k);
            let p_v = xp.add(start + k + 8);
            let u = vld1q_u64(p_u);
            let v = vld1q_u64(p_v);
            let t = mul_mod_p_neon(v, w_lo, w_hi, v_mask32, v_eps, v_p);
            let (s, d) = add_sub_lazy_neon(u, t, v_eps);
            vst1q_u64(p_u, s);
            vst1q_u64(p_v, d);
        }
    }

    let mut out = [F::ZERO; D];
    let op = out.as_mut_ptr() as *mut u64;
    for b in 0..8 {
        let start = b * 8;
        let w = FWD_L3[b].0;
        let w_lo = vdup_n_u32(w as u32);
        let w_hi = vdup_n_u32((w >> 32) as u32);
        for k in (0..4).step_by(2) {
            let u = vld1q_u64(xp.add(start + k));
            let v = vld1q_u64(xp.add(start + k + 4));
            let t = mul_mod_p_neon(v, w_lo, w_hi, v_mask32, v_eps, v_p);
            let (s, d) = add_sub_lazy_neon(u, t, v_eps);
            vst1q_u64(op.add(start + k), canon_neon(s, v_p));
            vst1q_u64(op.add(start + k + 4), canon_neon(d, v_p));
        }
    }
    RqNtt(out)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
#[inline]
unsafe fn forward_from_u64_neon(x: &mut [u64; D]) -> RqNtt {
    use core::arch::aarch64::*;

    let v_mask32 = vdupq_n_u64(0xFFFF_FFFF);
    let v_eps = vdupq_n_u64(EPSILON);
    let v_p = vdupq_n_u64(P);
    let xp = x.as_mut_ptr();

    let w0 = FWD_L0.0;
    let w0_lo = vdup_n_u32(w0 as u32);
    let w0_hi = vdup_n_u32((w0 >> 32) as u32);
    for k in (0..32).step_by(2) {
        let p_u = xp.add(k);
        let p_v = xp.add(k + 32);
        let u = vld1q_u64(p_u);
        let v = vld1q_u64(p_v);
        let t = mul_mod_p_neon(v, w0_lo, w0_hi, v_mask32, v_eps, v_p);
        let (s, d) = add_sub_lazy_neon(u, t, v_eps);
        vst1q_u64(p_u, s);
        vst1q_u64(p_v, d);
    }

    for b in 0..2 {
        let start = b * 32;
        let w = FWD_L1[b].0;
        let w_lo = vdup_n_u32(w as u32);
        let w_hi = vdup_n_u32((w >> 32) as u32);
        for k in (0..16).step_by(2) {
            let p_u = xp.add(start + k);
            let p_v = xp.add(start + k + 16);
            let u = vld1q_u64(p_u);
            let v = vld1q_u64(p_v);
            let t = mul_mod_p_neon(v, w_lo, w_hi, v_mask32, v_eps, v_p);
            let (s, d) = add_sub_lazy_neon(u, t, v_eps);
            vst1q_u64(p_u, s);
            vst1q_u64(p_v, d);
        }
    }

    forward_layers23_neon(x)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
unsafe fn forward_neon(a: &Rq) -> RqNtt {
    let mut x = [0u64; D];
    for k in 0..D {
        x[k] = a.0[k].0;
    }
    forward_from_u64_neon(&mut x)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
unsafe fn forward_u8_neon(px: &[u8; D]) -> RqNtt {
    let mut x = [0u64; D];
    for j in 0..16 {
        let x0 = px[j] as u64;
        let b1 = px[j + 16] as usize;
        let b2 = px[j + 32] as usize;
        let b3 = px[j + 48] as usize;
        let p2 = LUT_Z8[b2].0;
        let a0 = add_lazy(x0, p2);
        let a2 = sub_lazy(x0, p2);
        let t0 = LUT_Z4[b1].add(LUT_Z12[b3]).0;
        let t1 = LUT_Z12[b1].add(LUT_Z4[b3]).0;
        x[j] = add_lazy(a0, t0);
        x[j + 16] = sub_lazy(a0, t0);
        x[j + 32] = add_lazy(a2, t1);
        x[j + 48] = sub_lazy(a2, t1);
    }
    forward_layers23_neon(&mut x)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
unsafe fn forward_i16_neon(s: &[i16; D]) -> RqNtt {
    use core::arch::aarch64::*;
    let mut x = [0u64; D];
    let v_p = vdupq_n_u64(P);
    let sp = s.as_ptr();
    let xp = x.as_mut_ptr();
    for k in (0..D).step_by(4) {
        let v16 = vld1_s16(sp.add(k));
        let v32 = vmovl_s16(v16);
        let v0 = vmovl_s32(vget_low_s32(v32));
        let v1 = vmovl_high_s32(v32);
        let f0 = vaddq_u64(vreinterpretq_u64_s64(v0), vandq_u64(vcltzq_s64(v0), v_p));
        let f1 = vaddq_u64(vreinterpretq_u64_s64(v1), vandq_u64(vcltzq_s64(v1), v_p));
        vst1q_u64(xp.add(k), f0);
        vst1q_u64(xp.add(k + 2), f1);
    }
    forward_from_u64_neon(&mut x)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
unsafe fn inverse_neon(src: &RqNtt) -> Rq {
    use core::arch::aarch64::*;

    let v_mask32 = vdupq_n_u64(0xFFFF_FFFF);
    let v_eps = vdupq_n_u64(EPSILON);
    let v_p = vdupq_n_u64(P);

    let mut x = [0u64; D];
    let sp = src.0.as_ptr() as *const u64;
    let xp = x.as_mut_ptr();

    for b in 0..8 {
        let start = b * 8;
        let w = INV_L3[b].0;
        let w_lo = vdup_n_u32(w as u32);
        let w_hi = vdup_n_u32((w >> 32) as u32);
        for k in (0..4).step_by(2) {
            let u = vld1q_u64(sp.add(start + k));
            let v = vld1q_u64(sp.add(start + k + 4));
            let (s, d) = add_sub_lazy_neon(u, v, v_eps);
            vst1q_u64(xp.add(start + k), canon_neon(s, v_p));
            vst1q_u64(
                xp.add(start + k + 4),
                mul_mod_p_neon(d, w_lo, w_hi, v_mask32, v_eps, v_p),
            );
        }
    }

    for b in 0..4 {
        let start = b * 16;
        let w = INV_L2[b].0;
        let w_lo = vdup_n_u32(w as u32);
        let w_hi = vdup_n_u32((w >> 32) as u32);
        for k in (0..8).step_by(2) {
            let p_u = xp.add(start + k);
            let p_v = xp.add(start + k + 8);
            let u = vld1q_u64(p_u);
            let v = vld1q_u64(p_v);
            let (s, d) = add_sub_lazy_neon(u, v, v_eps);
            vst1q_u64(p_u, canon_neon(s, v_p));
            vst1q_u64(p_v, mul_mod_p_neon(d, w_lo, w_hi, v_mask32, v_eps, v_p));
        }
    }

    for b in 0..2 {
        let start = b * 32;
        let w = INV_L1[b].0;
        let w_lo = vdup_n_u32(w as u32);
        let w_hi = vdup_n_u32((w >> 32) as u32);
        for k in (0..16).step_by(2) {
            let p_u = xp.add(start + k);
            let p_v = xp.add(start + k + 16);
            let u = vld1q_u64(p_u);
            let v = vld1q_u64(p_v);
            let (s, d) = add_sub_lazy_neon(u, v, v_eps);
            vst1q_u64(p_u, canon_neon(s, v_p));
            vst1q_u64(p_v, mul_mod_p_neon(d, w_lo, w_hi, v_mask32, v_eps, v_p));
        }
    }

    let inv16_lo = vdup_n_u32(INV_16.0 as u32);
    let inv16_hi = vdup_n_u32((INV_16.0 >> 32) as u32);
    let inv0_lo = vdup_n_u32(INV_L0_SCALED.0 as u32);
    let inv0_hi = vdup_n_u32((INV_L0_SCALED.0 >> 32) as u32);
    let mut out = [F::ZERO; D];
    let op = out.as_mut_ptr() as *mut u64;
    for k in (0..32).step_by(2) {
        let u = vld1q_u64(xp.add(k));
        let v = vld1q_u64(xp.add(k + 32));
        let (s, d) = add_sub_lazy_neon(u, v, v_eps);
        vst1q_u64(
            op.add(k),
            mul_mod_p_neon(s, inv16_lo, inv16_hi, v_mask32, v_eps, v_p),
        );
        vst1q_u64(
            op.add(k + 32),
            mul_mod_p_neon(d, inv0_lo, inv0_hi, v_mask32, v_eps, v_p),
        );
    }
    Rq(out)
}

#[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
unsafe fn scale_neon(src: &RqNtt, s: F) -> RqNtt {
    use core::arch::aarch64::*;
    let v_mask32 = vdupq_n_u64(0xFFFF_FFFF);
    let v_eps = vdupq_n_u64(EPSILON);
    let v_p = vdupq_n_u64(P);
    let w_lo = vdup_n_u32(s.0 as u32);
    let w_hi = vdup_n_u32((s.0 >> 32) as u32);
    let mut out = [F::ZERO; D];
    let sp = src.0.as_ptr() as *const u64;
    let op = out.as_mut_ptr() as *mut u64;
    for k in (0..D).step_by(2) {
        let v = vld1q_u64(sp.add(k));
        vst1q_u64(op.add(k), mul_mod_p_neon(v, w_lo, w_hi, v_mask32, v_eps, v_p));
    }
    RqNtt(out)
}

// ============================================================================
// x86-64 SIMD RqNtt kernels (AVX2 4-lane and AVX-512F 8-lane)
// ============================================================================

#[cfg(target_arch = "x86_64")]
const MASK32: u64 = 0xFFFF_FFFF;
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
const MASK52: u64 = (1u64 << 52) - 1;
/// Exact residue `2^104 mod P = (1 << 45) + 7936` (`< 2^46 < 2^52`) for 52-bit IFMA reduction.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
const K104: u64 = (1u64 << 45) + 7936;

/// Vectorized `a * w mod P` for 4 lanes (`u64` in `[0, 2^64)` times canonical `w < P`) using
/// AVX2 `vpmuludq` and carry-free 32-bit-limb folding (`2^64 == 2^32 + 31`, `2^96 == 32*2^32 + 31`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul_mod_p_avx2(
    a: core::arch::x86_64::__m256i,
    w_lo: core::arch::x86_64::__m256i,
    w_hi: core::arch::x86_64::__m256i,
    v_mask32: core::arch::x86_64::__m256i,
    v_eps: core::arch::x86_64::__m256i,
    v_p: core::arch::x86_64::__m256i,
    v_sign: core::arch::x86_64::__m256i,
    v_pm1_sign: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let a_hi = _mm256_srli_epi64::<32>(a);
    let m0 = _mm256_mul_epu32(a, w_lo);
    let m1 = _mm256_mul_epu32(a, w_hi);
    let m2 = _mm256_mul_epu32(a_hi, w_lo);
    let m3 = _mm256_mul_epu32(a_hi, w_hi);

    let m0_lo = _mm256_and_si256(m0, v_mask32);
    let m0_hi = _mm256_srli_epi64::<32>(m0);
    let m1_lo = _mm256_and_si256(m1, v_mask32);
    let m1_hi = _mm256_srli_epi64::<32>(m1);
    let m2_lo = _mm256_and_si256(m2, v_mask32);
    let m2_hi = _mm256_srli_epi64::<32>(m2);
    let m3_lo = _mm256_and_si256(m3, v_mask32);
    let m3_hi = _mm256_srli_epi64::<32>(m3);

    let s32 = _mm256_add_epi64(_mm256_add_epi64(m0_hi, m1_lo), m2_lo);
    let s64 = _mm256_add_epi64(_mm256_add_epi64(m1_hi, m2_hi), m3_lo);
    let mid = _mm256_add_epi64(_mm256_add_epi64(s32, s64), _mm256_slli_epi64::<5>(m3_hi));
    let mid_lo = _mm256_and_si256(mid, v_mask32);
    let mid_hi = _mm256_srli_epi64::<32>(mid); // <= 37

    let k31 = _mm256_add_epi64(_mm256_add_epi64(s64, m3_hi), mid_hi);
    let low2 = _mm256_add_epi64(
        m0_lo,
        _mm256_sub_epi64(_mm256_slli_epi64::<5>(k31), k31),
    );
    let hi2 = _mm256_add_epi64(_mm256_add_epi64(mid_lo, mid_hi), _mm256_srli_epi64::<32>(low2));
    // hi2 <= 2^32 + 161 -> carry c = hi2 >> 32 is strictly 0 or 1.
    let c = _mm256_srli_epi64::<32>(hi2);
    let c_mask = _mm256_sub_epi64(_mm256_setzero_si256(), c);
    let res0 = _mm256_or_si256(_mm256_slli_epi64::<32>(hi2), _mm256_and_si256(low2, v_mask32));
    let res = _mm256_add_epi64(res0, _mm256_and_si256(c_mask, v_eps));
    let ge_p = _mm256_cmpgt_epi64(_mm256_xor_si256(res, v_sign), v_pm1_sign);
    _mm256_sub_epi64(res, _mm256_and_si256(ge_p, v_p))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_sub_lazy_avx2(
    u: core::arch::x86_64::__m256i,
    t_canon: core::arch::x86_64::__m256i,
    v_eps: core::arch::x86_64::__m256i,
    v_sign: core::arch::x86_64::__m256i,
) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
    use core::arch::x86_64::*;

    let u_s = _mm256_xor_si256(u, v_sign);
    let s = _mm256_add_epi64(u, t_canon);
    let c = _mm256_cmpgt_epi64(u_s, _mm256_xor_si256(s, v_sign));
    let sum = _mm256_add_epi64(s, _mm256_and_si256(c, v_eps));

    let d = _mm256_sub_epi64(u, t_canon);
    let b = _mm256_cmpgt_epi64(_mm256_xor_si256(t_canon, v_sign), u_s);
    let diff = _mm256_sub_epi64(d, _mm256_and_si256(b, v_eps));
    (sum, diff)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn canon_avx2(
    x: core::arch::x86_64::__m256i,
    v_p: core::arch::x86_64::__m256i,
    v_sign: core::arch::x86_64::__m256i,
    v_pm1_sign: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let ge_p = _mm256_cmpgt_epi64(_mm256_xor_si256(x, v_sign), v_pm1_sign);
    _mm256_sub_epi64(x, _mm256_and_si256(ge_p, v_p))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn forward_layers23_avx2(x: &[u64; D]) -> RqNtt {
    use core::arch::x86_64::*;

    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    let xp = x.as_ptr();
    let mut out = [F::ZERO; D];
    let op = out.as_mut_ptr() as *mut u64;

    // Fuse Layers 2 and 3 in registers: each 16-lane block stays in 4 YMMs with zero stack spills.
    for b in 0..4 {
        let start = b * 16;
        let x0 = _mm256_loadu_si256(xp.add(start) as *const __m256i);
        let x1 = _mm256_loadu_si256(xp.add(start + 4) as *const __m256i);
        let x2 = _mm256_loadu_si256(xp.add(start + 8) as *const __m256i);
        let x3 = _mm256_loadu_si256(xp.add(start + 12) as *const __m256i);

        let w2 = FWD_L2[b].0;
        let w2_lo = _mm256_set1_epi64x((w2 & MASK32) as i64);
        let w2_hi = _mm256_set1_epi64x((w2 >> 32) as i64);
        let t2 = mul_mod_p_avx2(x2, w2_lo, w2_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let t3 = mul_mod_p_avx2(x3, w2_lo, w2_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (a0, a2) = add_sub_lazy_avx2(x0, t2, v_eps, v_sign);
        let (a1, a3) = add_sub_lazy_avx2(x1, t3, v_eps, v_sign);

        let w3a = FWD_L3[2 * b].0;
        let w3a_lo = _mm256_set1_epi64x((w3a & MASK32) as i64);
        let w3a_hi = _mm256_set1_epi64x((w3a >> 32) as i64);
        let u1 = mul_mod_p_avx2(a1, w3a_lo, w3a_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (y0, y1) = add_sub_lazy_avx2(a0, u1, v_eps, v_sign);
        _mm256_storeu_si256(
            op.add(start) as *mut __m256i,
            canon_avx2(y0, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            op.add(start + 4) as *mut __m256i,
            canon_avx2(y1, v_p, v_sign, v_pm1_sign),
        );

        let w3b = FWD_L3[2 * b + 1].0;
        let w3b_lo = _mm256_set1_epi64x((w3b & MASK32) as i64);
        let w3b_hi = _mm256_set1_epi64x((w3b >> 32) as i64);
        let u3 = mul_mod_p_avx2(a3, w3b_lo, w3b_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (y2, y3) = add_sub_lazy_avx2(a2, u3, v_eps, v_sign);
        _mm256_storeu_si256(
            op.add(start + 8) as *mut __m256i,
            canon_avx2(y2, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            op.add(start + 12) as *mut __m256i,
            canon_avx2(y3, v_p, v_sign, v_pm1_sign),
        );
    }
    RqNtt(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn forward_from_ptr_avx2(src: *const u64) -> RqNtt {
    use core::arch::x86_64::*;

    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);

    let mut x = core::mem::MaybeUninit::<[u64; D]>::uninit();
    let xp = x.as_mut_ptr() as *mut u64;

    // Fuse Layers 0 and 1 in registers across 4 groups of 4 YMMs (`k, k+16, k+32, k+48`).
    let w0 = FWD_L0.0;
    let w0_lo = _mm256_set1_epi64x((w0 & MASK32) as i64);
    let w0_hi = _mm256_set1_epi64x((w0 >> 32) as i64);
    let w1a = FWD_L1[0].0;
    let w1a_lo = _mm256_set1_epi64x((w1a & MASK32) as i64);
    let w1a_hi = _mm256_set1_epi64x((w1a >> 32) as i64);
    let w1b = FWD_L1[1].0;
    let w1b_lo = _mm256_set1_epi64x((w1b & MASK32) as i64);
    let w1b_hi = _mm256_set1_epi64x((w1b >> 32) as i64);
    for k in (0..16).step_by(4) {
        let x0 = _mm256_loadu_si256(src.add(k) as *const __m256i);
        let x1 = _mm256_loadu_si256(src.add(k + 16) as *const __m256i);
        let x2 = _mm256_loadu_si256(src.add(k + 32) as *const __m256i);
        let x3 = _mm256_loadu_si256(src.add(k + 48) as *const __m256i);

        let t2 = mul_mod_p_avx2(x2, w0_lo, w0_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let t3 = mul_mod_p_avx2(x3, w0_lo, w0_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (a0, a2) = add_sub_lazy_avx2(x0, t2, v_eps, v_sign);
        let (a1, a3) = add_sub_lazy_avx2(x1, t3, v_eps, v_sign);

        let u1 = mul_mod_p_avx2(a1, w1a_lo, w1a_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (b0, b1) = add_sub_lazy_avx2(a0, u1, v_eps, v_sign);
        _mm256_storeu_si256(xp.add(k) as *mut __m256i, b0);
        _mm256_storeu_si256(xp.add(k + 16) as *mut __m256i, b1);

        let u3 = mul_mod_p_avx2(a3, w1b_lo, w1b_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (b2, b3) = add_sub_lazy_avx2(a2, u3, v_eps, v_sign);
        _mm256_storeu_si256(xp.add(k + 32) as *mut __m256i, b2);
        _mm256_storeu_si256(xp.add(k + 48) as *mut __m256i, b3);
    }

    let x = x.assume_init();
    forward_layers23_avx2(&x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_avx2(a: &Rq) -> RqNtt {
    forward_from_ptr_avx2(a.0.as_ptr() as *const u64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_u8_avx2(px: &[u8; D]) -> RqNtt {
    let mut x = [0u64; D];
    for j in 0..16 {
        let x0 = px[j] as u64;
        let b1 = px[j + 16] as usize;
        let b2 = px[j + 32] as usize;
        let b3 = px[j + 48] as usize;
        let p2 = LUT_Z8[b2].0;
        let a0 = add_lazy(x0, p2);
        let a2 = sub_lazy(x0, p2);
        let t0 = LUT_Z4[b1].add(LUT_Z12[b3]).0;
        let t1 = LUT_Z12[b1].add(LUT_Z4[b3]).0;
        x[j] = add_lazy(a0, t0);
        x[j + 16] = sub_lazy(a0, t0);
        x[j + 32] = add_lazy(a2, t1);
        x[j + 48] = sub_lazy(a2, t1);
    }
    forward_layers23_avx2(&x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_i16_avx2(s: &[i16; D]) -> RqNtt {
    use core::arch::x86_64::*;

    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    let v_zero = _mm256_setzero_si256();
    let sp = s.as_ptr();
    let mut x = core::mem::MaybeUninit::<[u64; D]>::uninit();
    let xp = x.as_mut_ptr() as *mut u64;

    let w0 = FWD_L0.0;
    let w0_lo = _mm256_set1_epi64x((w0 & MASK32) as i64);
    let w0_hi = _mm256_set1_epi64x((w0 >> 32) as i64);
    let w1a = FWD_L1[0].0;
    let w1a_lo = _mm256_set1_epi64x((w1a & MASK32) as i64);
    let w1a_hi = _mm256_set1_epi64x((w1a >> 32) as i64);
    let w1b = FWD_L1[1].0;
    let w1b_lo = _mm256_set1_epi64x((w1b & MASK32) as i64);
    let w1b_hi = _mm256_set1_epi64x((w1b >> 32) as i64);
    for k in (0..16).step_by(4) {
        macro_rules! ld_i16 {
            ($off:expr) => {{
                let v = _mm256_cvtepi16_epi64(_mm_loadl_epi64(sp.add($off) as *const __m128i));
                let neg = _mm256_cmpgt_epi64(v_zero, v);
                _mm256_add_epi64(v, _mm256_and_si256(neg, v_p))
            }};
        }
        let x0 = ld_i16!(k);
        let x1 = ld_i16!(k + 16);
        let x2 = ld_i16!(k + 32);
        let x3 = ld_i16!(k + 48);

        let t2 = mul_mod_p_avx2(x2, w0_lo, w0_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let t3 = mul_mod_p_avx2(x3, w0_lo, w0_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (a0, a2) = add_sub_lazy_avx2(x0, t2, v_eps, v_sign);
        let (a1, a3) = add_sub_lazy_avx2(x1, t3, v_eps, v_sign);

        let u1 = mul_mod_p_avx2(a1, w1a_lo, w1a_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (b0, b1) = add_sub_lazy_avx2(a0, u1, v_eps, v_sign);
        _mm256_storeu_si256(xp.add(k) as *mut __m256i, b0);
        _mm256_storeu_si256(xp.add(k + 16) as *mut __m256i, b1);

        let u3 = mul_mod_p_avx2(a3, w1b_lo, w1b_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        let (b2, b3) = add_sub_lazy_avx2(a2, u3, v_eps, v_sign);
        _mm256_storeu_si256(xp.add(k + 32) as *mut __m256i, b2);
        _mm256_storeu_si256(xp.add(k + 48) as *mut __m256i, b3);
    }
    let x = x.assume_init();
    forward_layers23_avx2(&x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn inverse_avx2(src: &RqNtt) -> Rq {
    use core::arch::x86_64::*;

    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);

    let mut x = core::mem::MaybeUninit::<[u64; D]>::uninit();
    let sp = src.0.as_ptr() as *const u64;
    let xp = x.as_mut_ptr() as *mut u64;

    // Fuse Layers 3 and 2 inverse in registers across 4 blocks of 16 lanes.
    for b in 0..4 {
        let start = b * 16;
        let u0 = _mm256_loadu_si256(sp.add(start) as *const __m256i);
        let u1 = _mm256_loadu_si256(sp.add(start + 4) as *const __m256i);
        let u2 = _mm256_loadu_si256(sp.add(start + 8) as *const __m256i);
        let u3 = _mm256_loadu_si256(sp.add(start + 12) as *const __m256i);

        let w3a = INV_L3[2 * b].0;
        let w3a_lo = _mm256_set1_epi64x((w3a & MASK32) as i64);
        let w3a_hi = _mm256_set1_epi64x((w3a >> 32) as i64);
        let (s0, d0) = add_sub_lazy_avx2(u0, u1, v_eps, v_sign);
        let a0 = canon_avx2(s0, v_p, v_sign, v_pm1_sign);
        let a1 = mul_mod_p_avx2(d0, w3a_lo, w3a_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);

        let w3b = INV_L3[2 * b + 1].0;
        let w3b_lo = _mm256_set1_epi64x((w3b & MASK32) as i64);
        let w3b_hi = _mm256_set1_epi64x((w3b >> 32) as i64);
        let (s1, d1) = add_sub_lazy_avx2(u2, u3, v_eps, v_sign);
        let a2 = canon_avx2(s1, v_p, v_sign, v_pm1_sign);
        let a3 = mul_mod_p_avx2(d1, w3b_lo, w3b_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);

        let w2 = INV_L2[b].0;
        let w2_lo = _mm256_set1_epi64x((w2 & MASK32) as i64);
        let w2_hi = _mm256_set1_epi64x((w2 >> 32) as i64);
        let (p0, q0) = add_sub_lazy_avx2(a0, a2, v_eps, v_sign);
        let (p1, q1) = add_sub_lazy_avx2(a1, a3, v_eps, v_sign);
        _mm256_storeu_si256(
            xp.add(start) as *mut __m256i,
            canon_avx2(p0, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            xp.add(start + 4) as *mut __m256i,
            canon_avx2(p1, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            xp.add(start + 8) as *mut __m256i,
            mul_mod_p_avx2(q0, w2_lo, w2_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            xp.add(start + 12) as *mut __m256i,
            mul_mod_p_avx2(q1, w2_lo, w2_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
        );
    }

    // Fuse Layers 1 and 0 inverse (with 1/16 scale) in registers across 4 groups of 4 YMMs.
    let w1a = INV_L1[0].0;
    let w1a_lo = _mm256_set1_epi64x((w1a & MASK32) as i64);
    let w1a_hi = _mm256_set1_epi64x((w1a >> 32) as i64);
    let w1b = INV_L1[1].0;
    let w1b_lo = _mm256_set1_epi64x((w1b & MASK32) as i64);
    let w1b_hi = _mm256_set1_epi64x((w1b >> 32) as i64);
    let inv16_lo = _mm256_set1_epi64x((INV_16.0 & MASK32) as i64);
    let inv16_hi = _mm256_set1_epi64x((INV_16.0 >> 32) as i64);
    let inv0_lo = _mm256_set1_epi64x((INV_L0_SCALED.0 & MASK32) as i64);
    let inv0_hi = _mm256_set1_epi64x((INV_L0_SCALED.0 >> 32) as i64);
    let mut out = [F::ZERO; D];
    let op = out.as_mut_ptr() as *mut u64;
    for k in (0..16).step_by(4) {
        let x0 = _mm256_loadu_si256(xp.add(k) as *const __m256i);
        let x1 = _mm256_loadu_si256(xp.add(k + 16) as *const __m256i);
        let x2 = _mm256_loadu_si256(xp.add(k + 32) as *const __m256i);
        let x3 = _mm256_loadu_si256(xp.add(k + 48) as *const __m256i);

        let (s0, d0) = add_sub_lazy_avx2(x0, x1, v_eps, v_sign);
        let a0 = canon_avx2(s0, v_p, v_sign, v_pm1_sign);
        let a1 = mul_mod_p_avx2(d0, w1a_lo, w1a_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);

        let (s1, d1) = add_sub_lazy_avx2(x2, x3, v_eps, v_sign);
        let a2 = canon_avx2(s1, v_p, v_sign, v_pm1_sign);
        let a3 = mul_mod_p_avx2(d1, w1b_lo, w1b_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);

        let (p0, q0) = add_sub_lazy_avx2(a0, a2, v_eps, v_sign);
        let (p1, q1) = add_sub_lazy_avx2(a1, a3, v_eps, v_sign);
        _mm256_storeu_si256(
            op.add(k) as *mut __m256i,
            mul_mod_p_avx2(p0, inv16_lo, inv16_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            op.add(k + 16) as *mut __m256i,
            mul_mod_p_avx2(p1, inv16_lo, inv16_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            op.add(k + 32) as *mut __m256i,
            mul_mod_p_avx2(q0, inv0_lo, inv0_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
        );
        _mm256_storeu_si256(
            op.add(k + 48) as *mut __m256i,
            mul_mod_p_avx2(q1, inv0_lo, inv0_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign),
        );
    }
    Rq(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_avx2(src: &RqNtt, s: F) -> RqNtt {
    use core::arch::x86_64::*;

    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    let w_lo = _mm256_set1_epi64x((s.0 & MASK32) as i64);
    let w_hi = _mm256_set1_epi64x((s.0 >> 32) as i64);

    let mut out = [F::ZERO; D];
    let sp = src.0.as_ptr() as *const u64;
    let op = out.as_mut_ptr() as *mut u64;
    for k in (0..D).step_by(4) {
        let v = _mm256_loadu_si256(sp.add(k) as *const __m256i);
        let r = mul_mod_p_avx2(v, w_lo, w_hi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
        _mm256_storeu_si256(op.add(k) as *mut __m256i, r);
    }
    RqNtt(out)
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2")]
unsafe fn forward_rq_slice_avx2(src: &[Rq], dst: &mut [RqNtt]) {
    for (d, a) in dst.iter_mut().zip(src.iter()) {
        *d = forward_avx2(a);
    }
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2")]
unsafe fn forward_i16_slice_avx2(src: &[[i16; D]], dst: &mut [RqNtt]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = forward_i16_avx2(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_rq_slice_avx2_uninit(src: &[Rq], dst: &mut [core::mem::MaybeUninit<RqNtt>]) {
    for (d, a) in dst.iter_mut().zip(src.iter()) {
        d.write(forward_avx2(a));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_i16_slice_avx2_uninit(
    src: &[[i16; D]],
    dst: &mut [core::mem::MaybeUninit<RqNtt>],
) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        d.write(forward_i16_avx2(s));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_sub_lazy_avx512(
    u: core::arch::x86_64::__m512i,
    t_canon: core::arch::x86_64::__m512i,
    v_eps: core::arch::x86_64::__m512i,
) -> (core::arch::x86_64::__m512i, core::arch::x86_64::__m512i) {
    use core::arch::x86_64::*;

    let s = _mm512_add_epi64(u, t_canon);
    let c = _mm512_cmplt_epu64_mask(s, u);
    let sum = _mm512_mask_add_epi64(s, c, s, v_eps);

    let d = _mm512_sub_epi64(u, t_canon);
    let b = _mm512_cmplt_epu64_mask(u, t_canon);
    let diff = _mm512_mask_sub_epi64(d, b, d, v_eps);
    (sum, diff)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn canon_avx512(
    x: core::arch::x86_64::__m512i,
    v_p: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;

    let ge_p = _mm512_cmpge_epu64_mask(x, v_p);
    _mm512_mask_sub_epi64(x, ge_p, x, v_p)
}

/// Vectorized `a * w mod P` for 8 lanes (`u64` in `[0, 2^64)` times canonical `w < P`) using
/// AVX-512F `vpmuludq` and carry-free 32-bit-limb folding (`4` multiplies per 8 field elements).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mul_mod_p_avx512f(
    a: core::arch::x86_64::__m512i,
    w_lo: core::arch::x86_64::__m512i,
    w_hi: core::arch::x86_64::__m512i,
    v_mask32: core::arch::x86_64::__m512i,
    v_eps: core::arch::x86_64::__m512i,
    v_p: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;

    let a_hi = _mm512_srli_epi64::<32>(a);
    let m0 = _mm512_mul_epu32(a, w_lo);
    let m1 = _mm512_mul_epu32(a, w_hi);
    let m2 = _mm512_mul_epu32(a_hi, w_lo);
    let m3 = _mm512_mul_epu32(a_hi, w_hi);

    let m0_lo = _mm512_and_si512(m0, v_mask32);
    let m0_hi = _mm512_srli_epi64::<32>(m0);
    let m1_lo = _mm512_and_si512(m1, v_mask32);
    let m1_hi = _mm512_srli_epi64::<32>(m1);
    let m2_lo = _mm512_and_si512(m2, v_mask32);
    let m2_hi = _mm512_srli_epi64::<32>(m2);
    let m3_lo = _mm512_and_si512(m3, v_mask32);
    let m3_hi = _mm512_srli_epi64::<32>(m3);

    let s32 = _mm512_add_epi64(_mm512_add_epi64(m0_hi, m1_lo), m2_lo);
    let s64 = _mm512_add_epi64(_mm512_add_epi64(m1_hi, m2_hi), m3_lo);
    let mid = _mm512_add_epi64(_mm512_add_epi64(s32, s64), _mm512_slli_epi64::<5>(m3_hi));
    let mid_lo = _mm512_and_si512(mid, v_mask32);
    let mid_hi = _mm512_srli_epi64::<32>(mid);

    let k31 = _mm512_add_epi64(_mm512_add_epi64(s64, m3_hi), mid_hi);
    let low2 = _mm512_add_epi64(
        m0_lo,
        _mm512_sub_epi64(_mm512_slli_epi64::<5>(k31), k31),
    );
    let hi2 = _mm512_add_epi64(_mm512_add_epi64(mid_lo, mid_hi), _mm512_srli_epi64::<32>(low2));
    let c_mask = _mm512_cmpneq_epu64_mask(_mm512_srli_epi64::<32>(hi2), _mm512_setzero_si512());
    let res0 = _mm512_or_si512(_mm512_slli_epi64::<32>(hi2), _mm512_and_si512(low2, v_mask32));
    let res = _mm512_mask_add_epi64(res0, c_mask, res0, v_eps);
    let ge_p = _mm512_cmpge_epu64_mask(res, v_p);
    _mm512_mask_sub_epi64(res, ge_p, res, v_p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn forward_regs_layers23_avx512f(
    mut r: [core::arch::x86_64::__m512i; 8],
    v_mask32: core::arch::x86_64::__m512i,
    v_eps: core::arch::x86_64::__m512i,
    v_p: core::arch::x86_64::__m512i,
) -> RqNtt {
    use core::arch::x86_64::*;

    for b in 0..4 {
        let w = FWD_L2[b].0;
        let w_lo = _mm512_set1_epi64((w & MASK32) as i64);
        let w_hi = _mm512_set1_epi64((w >> 32) as i64);
        let t = mul_mod_p_avx512f(r[2 * b + 1], w_lo, w_hi, v_mask32, v_eps, v_p);
        let (s, d) = add_sub_lazy_avx512(r[2 * b], t, v_eps);
        r[2 * b] = s;
        r[2 * b + 1] = d;
    }

    let mut out = [F::ZERO; D];
    let op = out.as_mut_ptr() as *mut u64;
    for pair in 0..4 {
        let a = r[2 * pair];
        let b = r[2 * pair + 1];
        let u = _mm512_shuffle_i64x2::<0x44>(a, b);
        let v = _mm512_shuffle_i64x2::<0xEE>(a, b);
        let w0 = FWD_L3[2 * pair].0;
        let w1 = FWD_L3[2 * pair + 1].0;
        let w_lo = _mm512_set_epi64(
            (w1 & MASK32) as i64,
            (w1 & MASK32) as i64,
            (w1 & MASK32) as i64,
            (w1 & MASK32) as i64,
            (w0 & MASK32) as i64,
            (w0 & MASK32) as i64,
            (w0 & MASK32) as i64,
            (w0 & MASK32) as i64,
        );
        let w_hi = _mm512_set_epi64(
            (w1 >> 32) as i64,
            (w1 >> 32) as i64,
            (w1 >> 32) as i64,
            (w1 >> 32) as i64,
            (w0 >> 32) as i64,
            (w0 >> 32) as i64,
            (w0 >> 32) as i64,
            (w0 >> 32) as i64,
        );
        let t = mul_mod_p_avx512f(v, w_lo, w_hi, v_mask32, v_eps, v_p);
        let (s, d) = add_sub_lazy_avx512(u, t, v_eps);
        let sc = canon_avx512(s, v_p);
        let dc = canon_avx512(d, v_p);
        _mm512_storeu_si512(
            op.add(pair * 16) as *mut __m512i,
            _mm512_shuffle_i64x2::<0x44>(sc, dc),
        );
        _mm512_storeu_si512(
            op.add(pair * 16 + 8) as *mut __m512i,
            _mm512_shuffle_i64x2::<0xEE>(sc, dc),
        );
    }
    RqNtt(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn forward_regs_avx512f(mut r: [core::arch::x86_64::__m512i; 8]) -> RqNtt {
    use core::arch::x86_64::*;

    let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let w0_lo = _mm512_set1_epi64((FWD_L0.0 & MASK32) as i64);
    let w0_hi = _mm512_set1_epi64((FWD_L0.0 >> 32) as i64);
    for k in 0..4 {
        let t = mul_mod_p_avx512f(r[k + 4], w0_lo, w0_hi, v_mask32, v_eps, v_p);
        let (s, d) = add_sub_lazy_avx512(r[k], t, v_eps);
        r[k] = s;
        r[k + 4] = d;
    }

    for b in 0..2 {
        let w = FWD_L1[b].0;
        let w_lo = _mm512_set1_epi64((w & MASK32) as i64);
        let w_hi = _mm512_set1_epi64((w >> 32) as i64);
        let base = b * 4;
        for k in 0..2 {
            let t = mul_mod_p_avx512f(r[base + k + 2], w_lo, w_hi, v_mask32, v_eps, v_p);
            let (s, d) = add_sub_lazy_avx512(r[base + k], t, v_eps);
            r[base + k] = s;
            r[base + k + 2] = d;
        }
    }

    forward_regs_layers23_avx512f(r, v_mask32, v_eps, v_p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn forward_avx512f(a: &Rq) -> RqNtt {
    use core::arch::x86_64::*;

    let ap = a.0.as_ptr() as *const u64;
    let r = [
        _mm512_loadu_si512(ap as *const __m512i),
        _mm512_loadu_si512(ap.add(8) as *const __m512i),
        _mm512_loadu_si512(ap.add(16) as *const __m512i),
        _mm512_loadu_si512(ap.add(24) as *const __m512i),
        _mm512_loadu_si512(ap.add(32) as *const __m512i),
        _mm512_loadu_si512(ap.add(40) as *const __m512i),
        _mm512_loadu_si512(ap.add(48) as *const __m512i),
        _mm512_loadu_si512(ap.add(56) as *const __m512i),
    ];
    forward_regs_avx512f(r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn forward_u8_avx512f(px: &[u8; D]) -> RqNtt {
    use core::arch::x86_64::*;

    let mut x = [0u64; D];
    for j in 0..16 {
        let x0 = px[j] as u64;
        let b1 = px[j + 16] as usize;
        let b2 = px[j + 32] as usize;
        let b3 = px[j + 48] as usize;
        let p2 = LUT_Z8[b2].0;
        let a0 = add_lazy(x0, p2);
        let a2 = sub_lazy(x0, p2);
        let t0 = LUT_Z4[b1].add(LUT_Z12[b3]).0;
        let t1 = LUT_Z12[b1].add(LUT_Z4[b3]).0;
        x[j] = add_lazy(a0, t0);
        x[j + 16] = sub_lazy(a0, t0);
        x[j + 32] = add_lazy(a2, t1);
        x[j + 48] = sub_lazy(a2, t1);
    }
    let xp = x.as_ptr();
    let r = [
        _mm512_loadu_si512(xp as *const __m512i),
        _mm512_loadu_si512(xp.add(8) as *const __m512i),
        _mm512_loadu_si512(xp.add(16) as *const __m512i),
        _mm512_loadu_si512(xp.add(24) as *const __m512i),
        _mm512_loadu_si512(xp.add(32) as *const __m512i),
        _mm512_loadu_si512(xp.add(40) as *const __m512i),
        _mm512_loadu_si512(xp.add(48) as *const __m512i),
        _mm512_loadu_si512(xp.add(56) as *const __m512i),
    ];
    let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    forward_regs_layers23_avx512f(r, v_mask32, v_eps, v_p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn forward_i16_avx512f(s: &[i16; D]) -> RqNtt {
    use core::arch::x86_64::*;

    let v_zero = _mm512_setzero_si512();
    let v_p = _mm512_set1_epi64(P as i64);
    let sp = s.as_ptr();
    let lift = |off: usize| -> __m512i {
        let v = _mm512_cvtepi16_epi64(_mm_loadu_si128(sp.add(off) as *const __m128i));
        let neg = _mm512_cmplt_epi64_mask(v, v_zero);
        _mm512_mask_add_epi64(v, neg, v, v_p)
    };
    let r = [
        lift(0),
        lift(8),
        lift(16),
        lift(24),
        lift(32),
        lift(40),
        lift(48),
        lift(56),
    ];
    forward_regs_avx512f(r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn inverse_avx512f(src: &RqNtt) -> Rq {
    use core::arch::x86_64::*;

    let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let sp = src.0.as_ptr() as *const u64;
    let mut r = [
        _mm512_loadu_si512(sp as *const __m512i),
        _mm512_loadu_si512(sp.add(8) as *const __m512i),
        _mm512_loadu_si512(sp.add(16) as *const __m512i),
        _mm512_loadu_si512(sp.add(24) as *const __m512i),
        _mm512_loadu_si512(sp.add(32) as *const __m512i),
        _mm512_loadu_si512(sp.add(40) as *const __m512i),
        _mm512_loadu_si512(sp.add(48) as *const __m512i),
        _mm512_loadu_si512(sp.add(56) as *const __m512i),
    ];

    for pair in 0..4 {
        let a = r[2 * pair];
        let b = r[2 * pair + 1];
        let u = _mm512_shuffle_i64x2::<0x44>(a, b);
        let v = _mm512_shuffle_i64x2::<0xEE>(a, b);
        let w0 = INV_L3[2 * pair].0;
        let w1 = INV_L3[2 * pair + 1].0;
        let w_lo = _mm512_set_epi64(
            (w1 & MASK32) as i64,
            (w1 & MASK32) as i64,
            (w1 & MASK32) as i64,
            (w1 & MASK32) as i64,
            (w0 & MASK32) as i64,
            (w0 & MASK32) as i64,
            (w0 & MASK32) as i64,
            (w0 & MASK32) as i64,
        );
        let w_hi = _mm512_set_epi64(
            (w1 >> 32) as i64,
            (w1 >> 32) as i64,
            (w1 >> 32) as i64,
            (w1 >> 32) as i64,
            (w0 >> 32) as i64,
            (w0 >> 32) as i64,
            (w0 >> 32) as i64,
            (w0 >> 32) as i64,
        );
        let (s, d) = add_sub_lazy_avx512(u, v, v_eps);
        let sc = canon_avx512(s, v_p);
        let dm = mul_mod_p_avx512f(d, w_lo, w_hi, v_mask32, v_eps, v_p);
        r[2 * pair] = _mm512_shuffle_i64x2::<0x44>(sc, dm);
        r[2 * pair + 1] = _mm512_shuffle_i64x2::<0xEE>(sc, dm);
    }

    for b in 0..4 {
        let w = INV_L2[b].0;
        let w_lo = _mm512_set1_epi64((w & MASK32) as i64);
        let w_hi = _mm512_set1_epi64((w >> 32) as i64);
        let (s, d) = add_sub_lazy_avx512(r[2 * b], r[2 * b + 1], v_eps);
        r[2 * b] = canon_avx512(s, v_p);
        r[2 * b + 1] = mul_mod_p_avx512f(d, w_lo, w_hi, v_mask32, v_eps, v_p);
    }

    for b in 0..2 {
        let w = INV_L1[b].0;
        let w_lo = _mm512_set1_epi64((w & MASK32) as i64);
        let w_hi = _mm512_set1_epi64((w >> 32) as i64);
        let base = b * 4;
        for k in 0..2 {
            let (s, d) = add_sub_lazy_avx512(r[base + k], r[base + k + 2], v_eps);
            r[base + k] = canon_avx512(s, v_p);
            r[base + k + 2] = mul_mod_p_avx512f(d, w_lo, w_hi, v_mask32, v_eps, v_p);
        }
    }

    let inv16_lo = _mm512_set1_epi64((INV_16.0 & MASK32) as i64);
    let inv16_hi = _mm512_set1_epi64((INV_16.0 >> 32) as i64);
    let inv0_lo = _mm512_set1_epi64((INV_L0_SCALED.0 & MASK32) as i64);
    let inv0_hi = _mm512_set1_epi64((INV_L0_SCALED.0 >> 32) as i64);
    let mut out = [F::ZERO; D];
    let op = out.as_mut_ptr() as *mut u64;
    for k in 0..4 {
        let (s, d) = add_sub_lazy_avx512(r[k], r[k + 4], v_eps);
        let lo = mul_mod_p_avx512f(s, inv16_lo, inv16_hi, v_mask32, v_eps, v_p);
        let hi = mul_mod_p_avx512f(d, inv0_lo, inv0_hi, v_mask32, v_eps, v_p);
        _mm512_storeu_si512(op.add(k * 8) as *mut __m512i, lo);
        _mm512_storeu_si512(op.add((k + 4) * 8) as *mut __m512i, hi);
    }
    Rq(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scale_avx512f(src: &RqNtt, s: F) -> RqNtt {
    use core::arch::x86_64::*;

    let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let w_lo = _mm512_set1_epi64((s.0 & MASK32) as i64);
    let w_hi = _mm512_set1_epi64((s.0 >> 32) as i64);

    let mut out = [F::ZERO; D];
    let sp = src.0.as_ptr() as *const u64;
    let op = out.as_mut_ptr() as *mut u64;
    for k in (0..D).step_by(8) {
        let v = _mm512_loadu_si512(sp.add(k) as *const __m512i);
        let r = mul_mod_p_avx512f(v, w_lo, w_hi, v_mask32, v_eps, v_p);
        _mm512_storeu_si512(op.add(k) as *mut __m512i, r);
    }
    RqNtt(out)
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx512f")]
unsafe fn forward_rq_slice_avx512f(src: &[Rq], dst: &mut [RqNtt]) {
    for (d, a) in dst.iter_mut().zip(src.iter()) {
        *d = forward_avx512f(a);
    }
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx512f")]
unsafe fn forward_i16_slice_avx512f(src: &[[i16; D]], dst: &mut [RqNtt]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = forward_i16_avx512f(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn forward_rq_slice_avx512f_uninit(src: &[Rq], dst: &mut [core::mem::MaybeUninit<RqNtt>]) {
    for (d, a) in dst.iter_mut().zip(src.iter()) {
        d.write(forward_avx512f(a));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn forward_i16_slice_avx512f_uninit(
    src: &[[i16; D]],
    dst: &mut [core::mem::MaybeUninit<RqNtt>],
) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        d.write(forward_i16_avx512f(s));
    }
}

#[inline]
fn forward_rq_slice_into_uninit(src: &[Rq], dst: &mut [core::mem::MaybeUninit<RqNtt>]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F support was verified above.
            unsafe { forward_rq_slice_avx512f_uninit(src, dst) };
            return;
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 support was verified above.
            unsafe { forward_rq_slice_avx2_uninit(src, dst) };
            return;
        }
    }
    for (d, a) in dst.iter_mut().zip(src.iter()) {
        d.write(RqNtt::forward_scalar(a));
    }
}

#[inline]
fn forward_i16_slice_into_uninit(src: &[[i16; D]], dst: &mut [core::mem::MaybeUninit<RqNtt>]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F support was verified above.
            unsafe { forward_i16_slice_avx512f_uninit(src, dst) };
            return;
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: AVX2 support was verified above.
            unsafe { forward_i16_slice_avx2_uninit(src, dst) };
            return;
        }
    }
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        d.write(RqNtt::forward_i16_scalar(s));
    }
}

/// Scalar degree-6 accumulator over the 16 degree-4 NTT slots.
///
/// Each `mac(a, b)` executes 256 raw `u64 * u64 -> u128` products with 192-bit carry tracking
/// and zero modular reductions or `psi_s` multiplications; reduction and `X^4 = psi_s` folding
/// occur once in `finish_ntt()` / `finish_rq()`.
#[derive(Clone)]
struct ScalarNttAcc {
    lo: [[u128; 7]; 16],
    hi: [[u64; 7]; 16],
}

impl ScalarNttAcc {
    #[inline]
    fn new() -> Self {
        Self { lo: [[0u128; 7]; 16], hi: [[0u64; 7]; 16] }
    }

    #[inline]
    fn mac(&mut self, a: &RqNtt, b: &RqNtt) {
        for s in 0..16 {
            let base = s * 4;
            let a0 = a.0[base].0;
            let a1 = a.0[base + 1].0;
            let a2 = a.0[base + 2].0;
            let a3 = a.0[base + 3].0;
            let b0 = b.0[base].0;
            let b1 = b.0[base + 1].0;
            let b2 = b.0[base + 2].0;
            let b3 = b.0[base + 3].0;

            let lo = &mut self.lo[s];
            let hi = &mut self.hi[s];

            add_u192(&mut lo[0], &mut hi[0], crate::field::mul_wide(a0, b0));

            let (mut l1, mut h1) = (lo[1], hi[1]);
            add_u192(&mut l1, &mut h1, crate::field::mul_wide(a0, b1));
            add_u192(&mut l1, &mut h1, crate::field::mul_wide(a1, b0));
            lo[1] = l1;
            hi[1] = h1;

            let (mut l2, mut h2) = (lo[2], hi[2]);
            add_u192(&mut l2, &mut h2, crate::field::mul_wide(a0, b2));
            add_u192(&mut l2, &mut h2, crate::field::mul_wide(a1, b1));
            add_u192(&mut l2, &mut h2, crate::field::mul_wide(a2, b0));
            lo[2] = l2;
            hi[2] = h2;

            let (mut l3, mut h3) = (lo[3], hi[3]);
            add_u192(&mut l3, &mut h3, crate::field::mul_wide(a0, b3));
            add_u192(&mut l3, &mut h3, crate::field::mul_wide(a1, b2));
            add_u192(&mut l3, &mut h3, crate::field::mul_wide(a2, b1));
            add_u192(&mut l3, &mut h3, crate::field::mul_wide(a3, b0));
            lo[3] = l3;
            hi[3] = h3;

            let (mut l4, mut h4) = (lo[4], hi[4]);
            add_u192(&mut l4, &mut h4, crate::field::mul_wide(a1, b3));
            add_u192(&mut l4, &mut h4, crate::field::mul_wide(a2, b2));
            add_u192(&mut l4, &mut h4, crate::field::mul_wide(a3, b1));
            lo[4] = l4;
            hi[4] = h4;

            let (mut l5, mut h5) = (lo[5], hi[5]);
            add_u192(&mut l5, &mut h5, crate::field::mul_wide(a2, b3));
            add_u192(&mut l5, &mut h5, crate::field::mul_wide(a3, b2));
            lo[5] = l5;
            hi[5] = h5;

            add_u192(&mut lo[6], &mut hi[6], crate::field::mul_wide(a3, b3));
        }
    }

    #[inline]
    fn finish_ntt(&self) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let base = s * 4;
            #[cfg(not(target_arch = "aarch64"))]
            let red = |k: usize| reduce_u192(self.lo[s][k], self.hi[s][k]);
            #[cfg(target_arch = "aarch64")]
            let red = |k: usize| {
                reduce_w192(&[self.lo[s][k] as u64, (self.lo[s][k] >> 64) as u64, self.hi[s][k]])
            };
            let (d0, d1, d2, d3, d4, d5, d6) = (red(0), red(1), red(2), red(3), red(4), red(5), red(6));
            let psi = &SLOT_PSIS_TW[s];
            out[base] = d0.add(F(tw_mul(d4.0, psi)));
            out[base + 1] = d1.add(F(tw_mul(d5.0, psi)));
            out[base + 2] = d2.add(F(tw_mul(d6.0, psi)));
            out[base + 3] = d3;
        }
        RqNtt(out)
    }
}

/// Multiplication kernel of the AArch64 slot accumulator.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64NttMac {
    /// Sixteen products per slot in seven unreduced channels.
    Schoolbook,
    /// Nine products per slot (two-level Karatsuba, operand sums formed in registers).
    Karatsuba,
}

/// Kernel selected for [`RqNttAcc`] on AArch64: `ZKD_NTT_MAC` = `school` or `kara`.
///
/// Both kernels return the same canonical residues. The default follows the integer
/// multiplier. Neoverse-N1 and Cortex-A cores (`zkd_slow_mul64`) have an iterative 64-bit
/// multiplier (on N1 a `mul`/`umulh` pair takes 7 cycles of the single multiplier pipe), so the
/// kernel with nine products per slot wins there. Builds for cores that issue several
/// 64-bit multiplies per cycle keep the schoolbook kernel.
#[cfg(target_arch = "aarch64")]
pub fn a64_ntt_mac() -> A64NttMac {
    static KIND: std::sync::OnceLock<A64NttMac> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("ZKD_NTT_MAC").ok().as_deref() {
        Some("school") => A64NttMac::Schoolbook,
        Some("kara") => A64NttMac::Karatsuba,
        _ => {
            if cfg!(zkd_slow_mul64) {
                A64NttMac::Karatsuba
            } else {
                A64NttMac::Schoolbook
            }
        }
    })
}

/// Canonical residue of `w0 + w1 * 2^64 + w2 * 2^128`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn reduce_w192(w: &[u64; 3]) -> F {
    #[cfg(zkd_slow_mul64)]
    {
        if w[2] < (1 << 24) {
            F(reduce192_small_shift(w[0], w[1], w[2]))
        } else {
            let top = reduce128_pub((w[1] as u128) | ((w[2] as u128) << 64));
            F(reduce128_pub((w[0] as u128) | ((top as u128) << 64)))
        }
    }
    #[cfg(not(zkd_slow_mul64))]
    {
        reduce_u192((w[0] as u128) | ((w[1] as u128) << 64), w[2])
    }
}

/// Two-level Karatsuba accumulator over the 16 degree-4 NTT slots on AArch64.
///
/// Per slot, nine 192-bit channels collect the products
/// `a0 b0, a1 b1, (a0+a1)(b0+b1), a2 b2, a3 b3, (a2+a3)(b2+b3), (a0+a2)(b0+b2),
/// (a1+a3)(b1+b3), (a0+a1+a2+a3)(b0+b1+b2+b3)`.
/// The operand sums are taken modulo `P` with a lazy carry fold, so they stay below `2^64`
/// and are congruent to the true sums; each product is below `2^128` and a channel holds
/// `2^64` of them. `finish_ntt` reduces the channels and interpolates the seven coefficients
/// modulo `P`, which gives the same canonical residues as the schoolbook accumulator.
#[cfg(target_arch = "aarch64")]
#[derive(Clone)]
struct Kara9NttAcc {
    w: [[[u64; 3]; 9]; 16],
}

#[cfg(target_arch = "aarch64")]
impl Kara9NttAcc {
    #[inline]
    fn new() -> Self {
        Self { w: [[[0u64; 3]; 9]; 16] }
    }

    #[inline(always)]
    fn mac(&mut self, a: &RqNtt, b: &RqNtt) {
        #[inline(always)]
        fn mac1(w: &mut [u64; 3], x: u64, y: u64) {
            let p = crate::field::mul_wide(x, y);
            let (s0, c0) = w[0].overflowing_add(p as u64);
            let (s1, c1a) = w[1].overflowing_add((p >> 64) as u64);
            let (s1, c1b) = s1.overflowing_add(c0 as u64);
            w[0] = s0;
            w[1] = s1;
            w[2] = w[2].wrapping_add(c1a as u64 + c1b as u64);
        }
        for s in 0..16 {
            let base = s * 4;
            let (a0, a1, a2, a3) = (a.0[base].0, a.0[base + 1].0, a.0[base + 2].0, a.0[base + 3].0);
            let (b0, b1, b2, b3) = (b.0[base].0, b.0[base + 1].0, b.0[base + 2].0, b.0[base + 3].0);
            let a01 = add_lazy(a0, a1);
            let a23 = add_lazy(a2, a3);
            let a02 = add_lazy(a0, a2);
            let a13 = add_lazy(a1, a3);
            let a0123 = add_lazy(add_lazy(a01, a2), a3);
            let b01 = add_lazy(b0, b1);
            let b23 = add_lazy(b2, b3);
            let b02 = add_lazy(b0, b2);
            let b13 = add_lazy(b1, b3);
            let b0123 = add_lazy(add_lazy(b01, b2), b3);

            let w = &mut self.w[s];
            mac1(&mut w[0], a0, b0);
            mac1(&mut w[1], a1, b1);
            mac1(&mut w[2], a01, b01);
            mac1(&mut w[3], a2, b2);
            mac1(&mut w[4], a3, b3);
            mac1(&mut w[5], a23, b23);
            mac1(&mut w[6], a02, b02);
            mac1(&mut w[7], a13, b13);
            mac1(&mut w[8], a0123, b0123);
        }
    }

    fn mac_slice(&mut self, a: &[RqNtt], b: &[RqNtt]) {
        for (ai, bi) in a.iter().zip(b.iter()) {
            self.mac(ai, bi);
        }
    }

    fn finish_ntt(&self) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let c: [F; 9] = std::array::from_fn(|ch| reduce_w192(&self.w[s][ch]));
            let pl1 = c[2].sub(c[0]).sub(c[1]);
            let ph1 = c[5].sub(c[3]).sub(c[4]);
            let pm1 = c[8].sub(c[6]).sub(c[7]);
            let d2 = c[1].add(c[6]).sub(c[0]).sub(c[3]);
            let d3 = pm1.sub(pl1).sub(ph1);
            let d4 = c[3].add(c[7]).sub(c[1]).sub(c[4]);
            let psi = &SLOT_PSIS_TW[s];
            let base = s * 4;
            out[base] = c[0].add(F(tw_mul(d4.0, psi)));
            out[base + 1] = pl1.add(F(tw_mul(ph1.0, psi)));
            out[base + 2] = d2.add(F(tw_mul(c[4].0, psi)));
            out[base + 3] = d3;
        }
        RqNtt(out)
    }
}

/// Interpolate the 9 accumulated Karatsuba channels for one degree-4 slot modulo `(P, X^4 - psi)`.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn karatsuba9_finish_slot(c: [F; 9], psi: F) -> [F; 4] {
    let pl1 = c[2].sub(c[0]).sub(c[1]);
    let ph1 = c[5].sub(c[3]).sub(c[4]);
    let pm1 = c[8].sub(c[6]).sub(c[7]);
    let d0 = c[0];
    let d1 = pl1;
    let d2 = c[1].add(c[6]).sub(c[0]).sub(c[3]);
    let d3 = pm1.sub(pl1).sub(ph1);
    let d4 = c[3].add(c[7]).sub(c[1]).sub(c[4]);
    let d5 = ph1;
    let d6 = c[4];
    [
        d0.add(psi.mul(d4)),
        d1.add(psi.mul(d5)),
        d2.add(psi.mul(d6)),
        d3,
    ]
}

/// Maximum `mac` calls before flushing `Limb2NttAcc` (`< 2^24 * 125 * 2^32 < 2^63 < 2^64`).
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
const LIMB2_FLUSH_LIMIT: u32 = 1 << 24;

/// 2-limb Karatsuba-9 NTT slot accumulator for AVX2 (4 slots/vec) and AVX-512F (8 slots/vec).
///
/// Each channel `k in 0..9` accumulates `lo + mid * 2^32 (mod P)` across all 16 slots by folding
/// `2^64 == 2^32 + 31` and `2^96 == 32*2^32 + 31` during `mac`, avoiding carry tracking for up to
/// `16_777_216` terms before flushing into `flushed`. WebAssembly SIMD128 uses the same layout
/// with two slots per vector.
#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[repr(C, align(64))]
#[derive(Clone)]
struct Limb2NttAcc {
    lo: [[u64; 16]; 9],
    mid: [[u64; 16]; 9],
    flushed: [[F; 16]; 9],
    count: u32,
    has_flushed: bool,
}

#[cfg(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
impl Limb2NttAcc {
    #[inline]
    fn new() -> Self {
        Self {
            lo: [[0u64; 16]; 9],
            mid: [[0u64; 16]; 9],
            flushed: [[F::ZERO; 16]; 9],
            count: 0,
            has_flushed: false,
        }
    }

    #[cold]
    #[inline(never)]
    fn flush(&mut self) {
        for ch in 0..9 {
            for s in 0..16 {
                let v = F(reduce128_pub(
                    (self.lo[ch][s] as u128) + ((self.mid[ch][s] as u128) << 32),
                ));
                self.flushed[ch][s] = if self.has_flushed {
                    self.flushed[ch][s].add(v)
                } else {
                    v
                };
                self.lo[ch][s] = 0;
                self.mid[ch][s] = 0;
            }
        }
        self.count = 0;
        self.has_flushed = true;
    }

    #[inline]
    fn finish_ntt(&self) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let mut c = [F::ZERO; 9];
            for ch in 0..9 {
                let v = F(reduce128_pub(
                    (self.lo[ch][s] as u128) + ((self.mid[ch][s] as u128) << 32),
                ));
                c[ch] = if self.has_flushed {
                    self.flushed[ch][s].add(v)
                } else {
                    v
                };
            }
            let r = karatsuba9_finish_slot(c, SLOT_PSIS[s]);
            let base = s * 4;
            out[base] = r[0];
            out[base + 1] = r[1];
            out[base + 2] = r[2];
            out[base + 3] = r[3];
        }
        RqNtt(out)
    }
}

/// Maximum `mac` calls before flushing `IfmaNttAcc` (`1024 * 3 * 2^52 < 2^64`).
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
const IFMA_FLUSH_LIMIT: u32 = 1024;

/// 3-limb 52-bit Karatsuba-9 NTT slot accumulator for AVX-512IFMA (8 slots/vec).
///
/// Each channel `k in 0..9` accumulates exact 52-bit radix limbs `a0 + a1*2^52 + a2*2^104`
/// via fused `vpmadd52luq`/`vpmadd52huq` (`63` IFMA instructions per 8 slots) and flushes every
/// `1024` calls (`a0 + (a1 << 52) + a2 * K104 < 2^117 < 2^128`).
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[repr(C, align(64))]
#[derive(Clone)]
struct IfmaNttAcc {
    a0: [[u64; 16]; 9],
    a1: [[u64; 16]; 9],
    a2: [[u64; 16]; 9],
    flushed: [[F; 16]; 9],
    count: u32,
    has_flushed: bool,
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
impl IfmaNttAcc {
    #[inline]
    fn new() -> Self {
        Self {
            a0: [[0u64; 16]; 9],
            a1: [[0u64; 16]; 9],
            a2: [[0u64; 16]; 9],
            flushed: [[F::ZERO; 16]; 9],
            count: 0,
            has_flushed: false,
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        for ch in 0..9 {
            for s in 0..16 {
                let sum = (self.a0[ch][s] as u128)
                    + ((self.a1[ch][s] as u128) << 52)
                    + crate::field::mul_wide(self.a2[ch][s], K104);
                let v = F(reduce128_pub(sum));
                self.flushed[ch][s] = if self.has_flushed {
                    self.flushed[ch][s].add(v)
                } else {
                    v
                };
                self.a0[ch][s] = 0;
                self.a1[ch][s] = 0;
                self.a2[ch][s] = 0;
            }
        }
        self.count = 0;
        self.has_flushed = true;
    }

    #[inline]
    fn finish_ntt(&self) -> RqNtt {
        let mut out = [F::ZERO; D];
        for s in 0..16 {
            let mut c = [F::ZERO; 9];
            for ch in 0..9 {
                let sum = (self.a0[ch][s] as u128)
                    + ((self.a1[ch][s] as u128) << 52)
                    + crate::field::mul_wide(self.a2[ch][s], K104);
                let v = F(reduce128_pub(sum));
                c[ch] = if self.has_flushed {
                    self.flushed[ch][s].add(v)
                } else {
                    v
                };
            }
            let r = karatsuba9_finish_slot(c, SLOT_PSIS[s]);
            let base = s * 4;
            out[base] = r[0];
            out[base + 1] = r[1];
            out[base + 2] = r[2];
            out[base + 3] = r[3];
        }
        RqNtt(out)
    }
}

// --- AVX2 4-slot 2-limb Karatsuba-9 MAC ---

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_lazy_avx2(
    u: core::arch::x86_64::__m256i,
    t_canon: core::arch::x86_64::__m256i,
    v_eps: core::arch::x86_64::__m256i,
    v_sign: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let s = _mm256_add_epi64(u, t_canon);
    let c = _mm256_cmpgt_epi64(
        _mm256_xor_si256(u, v_sign),
        _mm256_xor_si256(s, v_sign),
    );
    _mm256_add_epi64(s, _mm256_and_si256(c, v_eps))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_transpose_4slots_avx2(
    ptr: *const u64,
) -> (
    core::arch::x86_64::__m256i,
    core::arch::x86_64::__m256i,
    core::arch::x86_64::__m256i,
    core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;

    let r0 = _mm256_loadu_si256(ptr as *const __m256i);
    let r1 = _mm256_loadu_si256(ptr.add(4) as *const __m256i);
    let r2 = _mm256_loadu_si256(ptr.add(8) as *const __m256i);
    let r3 = _mm256_loadu_si256(ptr.add(12) as *const __m256i);

    let t0 = _mm256_unpacklo_epi64(r0, r1);
    let t1 = _mm256_unpackhi_epi64(r0, r1);
    let t2 = _mm256_unpacklo_epi64(r2, r3);
    let t3 = _mm256_unpackhi_epi64(r2, r3);

    (
        _mm256_permute2x128_si256::<0x20>(t0, t2),
        _mm256_permute2x128_si256::<0x20>(t1, t3),
        _mm256_permute2x128_si256::<0x31>(t0, t2),
        _mm256_permute2x128_si256::<0x31>(t1, t3),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn limb2_mac_prod_avx2(
    x: core::arch::x86_64::__m256i,
    y: core::arch::x86_64::__m256i,
    v_mask32: core::arch::x86_64::__m256i,
    lo_ptr: *mut u64,
    mid_ptr: *mut u64,
) {
    use core::arch::x86_64::*;

    let x_hi = _mm256_srli_epi64::<32>(x);
    let y_hi = _mm256_srli_epi64::<32>(y);
    let p0 = _mm256_mul_epu32(x, y);
    let p1 = _mm256_mul_epu32(x, y_hi);
    let p2 = _mm256_mul_epu32(x_hi, y);
    let p3 = _mm256_mul_epu32(x_hi, y_hi);

    let p0_lo = _mm256_and_si256(p0, v_mask32);
    let p0_hi = _mm256_srli_epi64::<32>(p0);
    let p1_lo = _mm256_and_si256(p1, v_mask32);
    let p1_hi = _mm256_srli_epi64::<32>(p1);
    let p2_lo = _mm256_and_si256(p2, v_mask32);
    let p2_hi = _mm256_srli_epi64::<32>(p2);
    let p3_lo = _mm256_and_si256(p3, v_mask32);
    let p3_hi = _mm256_srli_epi64::<32>(p3);

    let s64 = _mm256_add_epi64(_mm256_add_epi64(p1_hi, p2_hi), p3_lo);
    let s64_96 = _mm256_add_epi64(s64, p3_hi);
    let d_lo = _mm256_add_epi64(
        p0_lo,
        _mm256_sub_epi64(_mm256_slli_epi64::<5>(s64_96), s64_96),
    );
    let s32 = _mm256_add_epi64(_mm256_add_epi64(p0_hi, p1_lo), p2_lo);
    let d_mid = _mm256_add_epi64(_mm256_add_epi64(s32, s64), _mm256_slli_epi64::<5>(p3_hi));

    let cur_lo = _mm256_load_si256(lo_ptr as *const __m256i);
    let cur_mid = _mm256_load_si256(mid_ptr as *const __m256i);
    _mm256_store_si256(lo_ptr as *mut __m256i, _mm256_add_epi64(cur_lo, d_lo));
    _mm256_store_si256(mid_ptr as *mut __m256i, _mm256_add_epi64(cur_mid, d_mid));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mac_group_avx2(
    acc: &mut Limb2NttAcc,
    g: usize,
    a: &RqNtt,
    b: &RqNtt,
    v_mask32: core::arch::x86_64::__m256i,
    v_eps: core::arch::x86_64::__m256i,
    v_p: core::arch::x86_64::__m256i,
    v_sign: core::arch::x86_64::__m256i,
    v_pm1_sign: core::arch::x86_64::__m256i,
) {
    let slot_off = g * 4;
    let coeff_off = g * 16;
    let (a0, a1, a2, a3) = load_transpose_4slots_avx2((a.0.as_ptr() as *const u64).add(coeff_off));
    let (b0, b1, b2, b3) = load_transpose_4slots_avx2((b.0.as_ptr() as *const u64).add(coeff_off));

    // Compute Karatsuba sums on the fly to avoid spilling 18 YMM operands to the stack.
    limb2_mac_prod_avx2(
        a0,
        b0,
        v_mask32,
        acc.lo[0].as_mut_ptr().add(slot_off),
        acc.mid[0].as_mut_ptr().add(slot_off),
    );
    limb2_mac_prod_avx2(
        a1,
        b1,
        v_mask32,
        acc.lo[1].as_mut_ptr().add(slot_off),
        acc.mid[1].as_mut_ptr().add(slot_off),
    );
    let a01 = add_lazy_avx2(a0, a1, v_eps, v_sign);
    let b01 = add_lazy_avx2(b0, b1, v_eps, v_sign);
    limb2_mac_prod_avx2(
        a01,
        b01,
        v_mask32,
        acc.lo[2].as_mut_ptr().add(slot_off),
        acc.mid[2].as_mut_ptr().add(slot_off),
    );

    limb2_mac_prod_avx2(
        a2,
        b2,
        v_mask32,
        acc.lo[3].as_mut_ptr().add(slot_off),
        acc.mid[3].as_mut_ptr().add(slot_off),
    );
    limb2_mac_prod_avx2(
        a3,
        b3,
        v_mask32,
        acc.lo[4].as_mut_ptr().add(slot_off),
        acc.mid[4].as_mut_ptr().add(slot_off),
    );
    let a23 = add_lazy_avx2(a2, a3, v_eps, v_sign);
    let b23 = add_lazy_avx2(b2, b3, v_eps, v_sign);
    limb2_mac_prod_avx2(
        a23,
        b23,
        v_mask32,
        acc.lo[5].as_mut_ptr().add(slot_off),
        acc.mid[5].as_mut_ptr().add(slot_off),
    );

    let a0123 = add_lazy_avx2(a01, canon_avx2(a23, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
    let b0123 = add_lazy_avx2(b01, canon_avx2(b23, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
    limb2_mac_prod_avx2(
        a0123,
        b0123,
        v_mask32,
        acc.lo[8].as_mut_ptr().add(slot_off),
        acc.mid[8].as_mut_ptr().add(slot_off),
    );

    let a02 = add_lazy_avx2(a0, a2, v_eps, v_sign);
    let b02 = add_lazy_avx2(b0, b2, v_eps, v_sign);
    limb2_mac_prod_avx2(
        a02,
        b02,
        v_mask32,
        acc.lo[6].as_mut_ptr().add(slot_off),
        acc.mid[6].as_mut_ptr().add(slot_off),
    );

    let a13 = add_lazy_avx2(a1, a3, v_eps, v_sign);
    let b13 = add_lazy_avx2(b1, b3, v_eps, v_sign);
    limb2_mac_prod_avx2(
        a13,
        b13,
        v_mask32,
        acc.lo[7].as_mut_ptr().add(slot_off),
        acc.mid[7].as_mut_ptr().add(slot_off),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mac_avx2(acc: &mut Limb2NttAcc, a: &RqNtt, b: &RqNtt) {
    use core::arch::x86_64::*;

    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    for g in 0..4 {
        mac_group_avx2(acc, g, a, b, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
    }
    acc.count += 1;
    if acc.count == LIMB2_FLUSH_LIMIT {
        acc.flush();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fill_ntt_tile_avx2(
    tile: *mut [core::arch::x86_64::__m256i; 16],
    t: usize,
    ptr: *const u64,
    v_eps: core::arch::x86_64::__m256i,
    v_p: core::arch::x86_64::__m256i,
    v_sign: core::arch::x86_64::__m256i,
    v_pm1_sign: core::arch::x86_64::__m256i,
) {
    let (x0, x1, x2, x3) = load_transpose_4slots_avx2(ptr);
    let x01 = add_lazy_avx2(x0, x1, v_eps, v_sign);
    let x23 = add_lazy_avx2(x2, x3, v_eps, v_sign);
    let x02 = add_lazy_avx2(x0, x2, v_eps, v_sign);
    let x13 = add_lazy_avx2(x1, x3, v_eps, v_sign);
    let x0123 = add_lazy_avx2(x02, canon_avx2(x13, v_p, v_sign, v_pm1_sign), v_eps, v_sign);
    (*tile.add(0))[t] = x0;
    (*tile.add(1))[t] = x1;
    (*tile.add(2))[t] = x01;
    (*tile.add(3))[t] = x2;
    (*tile.add(4))[t] = x3;
    (*tile.add(5))[t] = x23;
    (*tile.add(6))[t] = x02;
    (*tile.add(7))[t] = x13;
    (*tile.add(8))[t] = x0123;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mac_slice_avx2(acc: &mut Limb2NttAcc, a: &[RqNtt], b: &[RqNtt]) {
    use core::arch::x86_64::*;
    use crate::sc2_avx2::{add_f4, avx2_mac_4limb, reduce4_f4, Fq4x4Consts};

    let len = a.len();
    if len == 0 {
        return;
    }
    let v_mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let v_eps = _mm256_set1_epi64x(EPSILON as i64);
    let v_p = _mm256_set1_epi64x(P as i64);
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);

    if len < 4 {
        let mut pos = 0usize;
        while pos < len {
            let room = (LIMB2_FLUSH_LIMIT - acc.count) as usize;
            let take = (len - pos).min(room);
            let a_sl = &a[pos..pos + take];
            let b_sl = &b[pos..pos + take];
            for col in 0..take {
                let ai = a_sl.get_unchecked(col);
                let bi = b_sl.get_unchecked(col);
                for g in 0..4 {
                    mac_group_avx2(acc, g, ai, bi, v_mask32, v_eps, v_p, v_sign, v_pm1_sign);
                }
            }
            acc.count += take as u32;
            if acc.count == LIMB2_FLUSH_LIMIT {
                acc.flush();
            }
            pos += take;
        }
        return;
    }

    const TILE: usize = 16;
    const SAFE_CHUNK: usize = 1 << 20;
    let consts = Fq4x4Consts::new();
    let m = consts.mask32;
    let z = _mm256_setzero_si256();
    let had_flushed = acc.has_flushed;

    let mut a_tile = core::mem::MaybeUninit::<[[__m256i; TILE]; 9]>::uninit();
    let mut b_tile = core::mem::MaybeUninit::<[[__m256i; TILE]; 9]>::uninit();
    let at = a_tile.as_mut_ptr() as *mut [__m256i; TILE];
    let bt = b_tile.as_mut_ptr() as *mut [__m256i; TILE];

    for g in 0..4 {
        let slot_off = g * 4;
        let coeff_off = g * 16;
        let mut group_has = had_flushed;
        let mut chunk_start = 0usize;
        while chunk_start < len {
            let chunk_end = (chunk_start + SAFE_CHUNK).min(len);
            let chunk_len = chunk_end - chunk_start;
            if chunk_len <= TILE {
                for t in 0..chunk_len {
                    fill_ntt_tile_avx2(
                        at,
                        t,
                        (a.get_unchecked(chunk_start + t).0.as_ptr() as *const u64).add(coeff_off),
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                    fill_ntt_tile_avx2(
                        bt,
                        t,
                        (b.get_unchecked(chunk_start + t).0.as_ptr() as *const u64).add(coeff_off),
                        v_eps,
                        v_p,
                        v_sign,
                        v_pm1_sign,
                    );
                }
                for ch in 0..9 {
                    let (mut r0, mut r1, mut r2, mut r3) = (z, z, z, z);
                    let arow = &*at.add(ch);
                    let brow = &*bt.add(ch);
                    for t in 0..chunk_len {
                        let av = arow[t];
                        let bv = brow[t];
                        let ah = _mm256_srli_epi64::<32>(av);
                        let bh = _mm256_srli_epi64::<32>(bv);
                        avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                    }
                    let sum = reduce4_f4(r0, r1, r2, r3, &consts);
                    let fp = acc.flushed[ch].as_mut_ptr().add(slot_off) as *mut __m256i;
                    let val = if group_has {
                        add_f4(_mm256_loadu_si256(fp as *const __m256i), sum, &consts)
                    } else {
                        sum
                    };
                    _mm256_storeu_si256(fp, val);
                }
            } else {
                let mut acc_all = [[z; 4]; 9];
                let mut base = chunk_start;
                while base < chunk_end {
                    let tlen = (chunk_end - base).min(TILE);
                    for t in 0..tlen {
                        fill_ntt_tile_avx2(
                            at,
                            t,
                            (a.get_unchecked(base + t).0.as_ptr() as *const u64).add(coeff_off),
                            v_eps,
                            v_p,
                            v_sign,
                            v_pm1_sign,
                        );
                        fill_ntt_tile_avx2(
                            bt,
                            t,
                            (b.get_unchecked(base + t).0.as_ptr() as *const u64).add(coeff_off),
                            v_eps,
                            v_p,
                            v_sign,
                            v_pm1_sign,
                        );
                    }
                    for ch in 0..9 {
                        let [mut r0, mut r1, mut r2, mut r3] = acc_all[ch];
                        let arow = &*at.add(ch);
                        let brow = &*bt.add(ch);
                        for t in 0..tlen {
                            let av = arow[t];
                            let bv = brow[t];
                            let ah = _mm256_srli_epi64::<32>(av);
                            let bh = _mm256_srli_epi64::<32>(bv);
                            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, av, ah, bv, bh, m);
                        }
                        acc_all[ch] = [r0, r1, r2, r3];
                    }
                    base += tlen;
                }
                for ch in 0..9 {
                    let [r0, r1, r2, r3] = acc_all[ch];
                    let sum = reduce4_f4(r0, r1, r2, r3, &consts);
                    let fp = acc.flushed[ch].as_mut_ptr().add(slot_off) as *mut __m256i;
                    let val = if group_has {
                        add_f4(_mm256_loadu_si256(fp as *const __m256i), sum, &consts)
                    } else {
                        sum
                    };
                    _mm256_storeu_si256(fp, val);
                }
            }
            group_has = true;
            chunk_start = chunk_end;
        }
    }
    acc.has_flushed = true;
}

// --- AVX-512 8-slot transpose + AVX-512F 2-limb Karatsuba-9 MAC ---

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_transpose_8slots_avx512(
    ptr: *const u64,
    idx01: core::arch::x86_64::__m512i,
    idx23: core::arch::x86_64::__m512i,
) -> (
    core::arch::x86_64::__m512i,
    core::arch::x86_64::__m512i,
    core::arch::x86_64::__m512i,
    core::arch::x86_64::__m512i,
) {
    use core::arch::x86_64::*;

    let z0 = _mm512_loadu_si512(ptr as *const __m512i);
    let z1 = _mm512_loadu_si512(ptr.add(8) as *const __m512i);
    let z2 = _mm512_loadu_si512(ptr.add(16) as *const __m512i);
    let z3 = _mm512_loadu_si512(ptr.add(24) as *const __m512i);

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    (
        _mm512_shuffle_i64x2::<0x44>(t0, t2),
        _mm512_shuffle_i64x2::<0xEE>(t0, t2),
        _mm512_shuffle_i64x2::<0x44>(t1, t3),
        _mm512_shuffle_i64x2::<0xEE>(t1, t3),
    )
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_lazy_avx512(
    u: core::arch::x86_64::__m512i,
    t_canon: core::arch::x86_64::__m512i,
    v_eps: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;

    let s = _mm512_add_epi64(u, t_canon);
    let c = _mm512_cmplt_epu64_mask(s, u);
    _mm512_mask_add_epi64(s, c, s, v_eps)
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn limb2_step_group_avx512f(
    lo: &mut [core::arch::x86_64::__m512i; 9],
    mid: &mut [core::arch::x86_64::__m512i; 9],
    a_ptr: *const u64,
    b_ptr: *const u64,
    idx01: core::arch::x86_64::__m512i,
    idx23: core::arch::x86_64::__m512i,
    v_mask32: core::arch::x86_64::__m512i,
    v_eps: core::arch::x86_64::__m512i,
    v_p: core::arch::x86_64::__m512i,
) {
    use core::arch::x86_64::*;

    let (a0, a1, a2, a3) = load_transpose_8slots_avx512(a_ptr, idx01, idx23);
    let (b0, b1, b2, b3) = load_transpose_8slots_avx512(b_ptr, idx01, idx23);

    let a01 = add_lazy_avx512(a0, a1, v_eps);
    let a23 = add_lazy_avx512(a2, a3, v_eps);
    let a02 = add_lazy_avx512(a0, a2, v_eps);
    let a13 = add_lazy_avx512(a1, a3, v_eps);
    let a0123 = add_lazy_avx512(a01, canon_avx512(a23, v_p), v_eps);

    let b01 = add_lazy_avx512(b0, b1, v_eps);
    let b23 = add_lazy_avx512(b2, b3, v_eps);
    let b02 = add_lazy_avx512(b0, b2, v_eps);
    let b13 = add_lazy_avx512(b1, b3, v_eps);
    let b0123 = add_lazy_avx512(b01, canon_avx512(b23, v_p), v_eps);

    let xs = [a0, a1, a01, a2, a3, a23, a02, a13, a0123];
    let ys = [b0, b1, b01, b2, b3, b23, b02, b13, b0123];
    for ch in 0..9 {
        let x = xs[ch];
        let y = ys[ch];
        let x_hi = _mm512_srli_epi64::<32>(x);
        let y_hi = _mm512_srli_epi64::<32>(y);
        let p0 = _mm512_mul_epu32(x, y);
        let p1 = _mm512_mul_epu32(x, y_hi);
        let p2 = _mm512_mul_epu32(x_hi, y);
        let p3 = _mm512_mul_epu32(x_hi, y_hi);

        let p0_lo = _mm512_and_si512(p0, v_mask32);
        let p0_hi = _mm512_srli_epi64::<32>(p0);
        let p1_lo = _mm512_and_si512(p1, v_mask32);
        let p1_hi = _mm512_srli_epi64::<32>(p1);
        let p2_lo = _mm512_and_si512(p2, v_mask32);
        let p2_hi = _mm512_srli_epi64::<32>(p2);
        let p3_lo = _mm512_and_si512(p3, v_mask32);
        let p3_hi = _mm512_srli_epi64::<32>(p3);

        let s64 = _mm512_add_epi64(_mm512_add_epi64(p1_hi, p2_hi), p3_lo);
        let s64_96 = _mm512_add_epi64(s64, p3_hi);
        let d_lo = _mm512_add_epi64(
            p0_lo,
            _mm512_sub_epi64(_mm512_slli_epi64::<5>(s64_96), s64_96),
        );
        let s32 = _mm512_add_epi64(_mm512_add_epi64(p0_hi, p1_lo), p2_lo);
        let d_mid = _mm512_add_epi64(_mm512_add_epi64(s32, s64), _mm512_slli_epi64::<5>(p3_hi));

        lo[ch] = _mm512_add_epi64(lo[ch], d_lo);
        mid[ch] = _mm512_add_epi64(mid[ch], d_mid);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn mac_avx512f(acc: &mut Limb2NttAcc, a: &RqNtt, b: &RqNtt) {
    use core::arch::x86_64::*;

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    for g in 0..2 {
        let slot_off = g * 8;
        let coeff_off = g * 32;
        let mut lo: [__m512i; 9] = std::array::from_fn(|ch| {
            _mm512_load_si512(acc.lo[ch].as_ptr().add(slot_off) as *const __m512i)
        });
        let mut mid: [__m512i; 9] = std::array::from_fn(|ch| {
            _mm512_load_si512(acc.mid[ch].as_ptr().add(slot_off) as *const __m512i)
        });
        limb2_step_group_avx512f(
            &mut lo,
            &mut mid,
            (a.0.as_ptr() as *const u64).add(coeff_off),
            (b.0.as_ptr() as *const u64).add(coeff_off),
            idx01,
            idx23,
            v_mask32,
            v_eps,
            v_p,
        );
        for ch in 0..9 {
            _mm512_store_si512(acc.lo[ch].as_mut_ptr().add(slot_off) as *mut __m512i, lo[ch]);
            _mm512_store_si512(acc.mid[ch].as_mut_ptr().add(slot_off) as *mut __m512i, mid[ch]);
        }
    }
    acc.count += 1;
    if acc.count == LIMB2_FLUSH_LIMIT {
        acc.flush();
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn mac_slice_avx512f(acc: &mut Limb2NttAcc, a: &[RqNtt], b: &[RqNtt]) {
    use core::arch::x86_64::*;

    const TILE: usize = 64;
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask32 = _mm512_set1_epi64(MASK32 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let mut pos = 0usize;
    let len = a.len();
    while pos < len {
        let room = (LIMB2_FLUSH_LIMIT - acc.count) as usize;
        let take = (len - pos).min(TILE).min(room);
        let a_tile = &a[pos..pos + take];
        let b_tile = &b[pos..pos + take];
        for g in 0..2 {
            let slot_off = g * 8;
            let coeff_off = g * 32;
            let mut lo: [__m512i; 9] = std::array::from_fn(|ch| {
                _mm512_load_si512(acc.lo[ch].as_ptr().add(slot_off) as *const __m512i)
            });
            let mut mid: [__m512i; 9] = std::array::from_fn(|ch| {
                _mm512_load_si512(acc.mid[ch].as_ptr().add(slot_off) as *const __m512i)
            });
            for col in 0..take {
                limb2_step_group_avx512f(
                    &mut lo,
                    &mut mid,
                    (a_tile.get_unchecked(col).0.as_ptr() as *const u64).add(coeff_off),
                    (b_tile.get_unchecked(col).0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask32,
                    v_eps,
                    v_p,
                );
            }
            for ch in 0..9 {
                _mm512_store_si512(acc.lo[ch].as_mut_ptr().add(slot_off) as *mut __m512i, lo[ch]);
                _mm512_store_si512(acc.mid[ch].as_mut_ptr().add(slot_off) as *mut __m512i, mid[ch]);
            }
        }
        acc.count += take as u32;
        if acc.count == LIMB2_FLUSH_LIMIT {
            acc.flush();
        }
        pos += take;
    }
}

// --- AVX-512IFMA 8-slot 3-limb 52-bit Karatsuba-9 MAC ---

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn add52_avx512(
    x_lo: core::arch::x86_64::__m512i,
    x_hi: core::arch::x86_64::__m512i,
    y_lo: core::arch::x86_64::__m512i,
    y_hi: core::arch::x86_64::__m512i,
    v_mask52: core::arch::x86_64::__m512i,
) -> (core::arch::x86_64::__m512i, core::arch::x86_64::__m512i) {
    use core::arch::x86_64::*;

    let s_lo = _mm512_add_epi64(x_lo, y_lo);
    let lo = _mm512_and_si512(s_lo, v_mask52);
    let hi = _mm512_add_epi64(_mm512_add_epi64(x_hi, y_hi), _mm512_srli_epi64::<52>(s_lo));
    (lo, hi)
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_mac_chan(
    r0: &mut core::arch::x86_64::__m512i,
    r1: &mut core::arch::x86_64::__m512i,
    r2: &mut core::arch::x86_64::__m512i,
    u0: core::arch::x86_64::__m512i,
    u1: core::arch::x86_64::__m512i,
    v0: core::arch::x86_64::__m512i,
    v1: core::arch::x86_64::__m512i,
) {
    use core::arch::x86_64::*;

    *r0 = _mm512_madd52lo_epu64(*r0, u0, v0);
    *r1 = _mm512_madd52hi_epu64(*r1, u0, v0);
    *r1 = _mm512_madd52lo_epu64(*r1, u0, v1);
    *r2 = _mm512_madd52hi_epu64(*r2, u0, v1);
    *r1 = _mm512_madd52lo_epu64(*r1, u1, v0);
    *r2 = _mm512_madd52hi_epu64(*r2, u1, v0);
    *r2 = _mm512_madd52lo_epu64(*r2, u1, v1);
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_step_group(
    acc0: &mut [core::arch::x86_64::__m512i; 9],
    acc1: &mut [core::arch::x86_64::__m512i; 9],
    acc2: &mut [core::arch::x86_64::__m512i; 9],
    a_ptr: *const u64,
    b_ptr: *const u64,
    idx01: core::arch::x86_64::__m512i,
    idx23: core::arch::x86_64::__m512i,
    v_mask52: core::arch::x86_64::__m512i,
) {
    use core::arch::x86_64::*;

    let (a0, a1, a2, a3) = load_transpose_8slots_avx512(a_ptr, idx01, idx23);
    let (b0, b1, b2, b3) = load_transpose_8slots_avx512(b_ptr, idx01, idx23);

    // Split and form Karatsuba sums on the fly to minimize ZMM spills alongside 27 live accumulators.
    let a0l = _mm512_and_si512(a0, v_mask52);
    let a0h = _mm512_srli_epi64::<52>(a0);
    let b0l = _mm512_and_si512(b0, v_mask52);
    let b0h = _mm512_srli_epi64::<52>(b0);
    ifma_mac_chan(&mut acc0[0], &mut acc1[0], &mut acc2[0], a0l, a0h, b0l, b0h);

    let a1l = _mm512_and_si512(a1, v_mask52);
    let a1h = _mm512_srli_epi64::<52>(a1);
    let b1l = _mm512_and_si512(b1, v_mask52);
    let b1h = _mm512_srli_epi64::<52>(b1);
    ifma_mac_chan(&mut acc0[1], &mut acc1[1], &mut acc2[1], a1l, a1h, b1l, b1h);

    let (a01l, a01h) = add52_avx512(a0l, a0h, a1l, a1h, v_mask52);
    let (b01l, b01h) = add52_avx512(b0l, b0h, b1l, b1h, v_mask52);
    ifma_mac_chan(&mut acc0[2], &mut acc1[2], &mut acc2[2], a01l, a01h, b01l, b01h);

    let a2l = _mm512_and_si512(a2, v_mask52);
    let a2h = _mm512_srli_epi64::<52>(a2);
    let b2l = _mm512_and_si512(b2, v_mask52);
    let b2h = _mm512_srli_epi64::<52>(b2);
    ifma_mac_chan(&mut acc0[3], &mut acc1[3], &mut acc2[3], a2l, a2h, b2l, b2h);

    let (a02l, a02h) = add52_avx512(a0l, a0h, a2l, a2h, v_mask52);
    let (b02l, b02h) = add52_avx512(b0l, b0h, b2l, b2h, v_mask52);
    ifma_mac_chan(&mut acc0[6], &mut acc1[6], &mut acc2[6], a02l, a02h, b02l, b02h);

    let a3l = _mm512_and_si512(a3, v_mask52);
    let a3h = _mm512_srli_epi64::<52>(a3);
    let b3l = _mm512_and_si512(b3, v_mask52);
    let b3h = _mm512_srli_epi64::<52>(b3);
    ifma_mac_chan(&mut acc0[4], &mut acc1[4], &mut acc2[4], a3l, a3h, b3l, b3h);

    let (a13l, a13h) = add52_avx512(a1l, a1h, a3l, a3h, v_mask52);
    let (b13l, b13h) = add52_avx512(b1l, b1h, b3l, b3h, v_mask52);
    ifma_mac_chan(&mut acc0[7], &mut acc1[7], &mut acc2[7], a13l, a13h, b13l, b13h);

    let (a23l, a23h) = add52_avx512(a2l, a2h, a3l, a3h, v_mask52);
    let (b23l, b23h) = add52_avx512(b2l, b2h, b3l, b3h, v_mask52);
    ifma_mac_chan(&mut acc0[5], &mut acc1[5], &mut acc2[5], a23l, a23h, b23l, b23h);

    let (a4l, a4h) = add52_avx512(a01l, a01h, a23l, a23h, v_mask52);
    let (b4l, b4h) = add52_avx512(b01l, b01h, b23l, b23h, v_mask52);
    ifma_mac_chan(&mut acc0[8], &mut acc1[8], &mut acc2[8], a4l, a4h, b4l, b4h);
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_ifma(acc: &mut IfmaNttAcc, a: &RqNtt, b: &RqNtt) {
    use core::arch::x86_64::*;

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);

    for g in 0..2 {
        let slot_off = g * 8;
        let coeff_off = g * 32;
        let mut r0: [__m512i; 9] = std::array::from_fn(|ch| {
            _mm512_load_si512(acc.a0[ch].as_ptr().add(slot_off) as *const __m512i)
        });
        let mut r1: [__m512i; 9] = std::array::from_fn(|ch| {
            _mm512_load_si512(acc.a1[ch].as_ptr().add(slot_off) as *const __m512i)
        });
        let mut r2: [__m512i; 9] = std::array::from_fn(|ch| {
            _mm512_load_si512(acc.a2[ch].as_ptr().add(slot_off) as *const __m512i)
        });
        ifma_step_group(
            &mut r0,
            &mut r1,
            &mut r2,
            (a.0.as_ptr() as *const u64).add(coeff_off),
            (b.0.as_ptr() as *const u64).add(coeff_off),
            idx01,
            idx23,
            v_mask52,
        );
        for ch in 0..9 {
            _mm512_store_si512(acc.a0[ch].as_mut_ptr().add(slot_off) as *mut __m512i, r0[ch]);
            _mm512_store_si512(acc.a1[ch].as_mut_ptr().add(slot_off) as *mut __m512i, r1[ch]);
            _mm512_store_si512(acc.a2[ch].as_mut_ptr().add(slot_off) as *mut __m512i, r2[ch]);
        }
    }
    acc.count += 1;
    if acc.count == IFMA_FLUSH_LIMIT {
        acc.flush();
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_slice_ifma(acc: &mut IfmaNttAcc, a: &[RqNtt], b: &[RqNtt]) {
    use core::arch::x86_64::*;

    const TILE: usize = 64;
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);

    let mut pos = 0usize;
    let len = a.len();
    while pos < len {
        let room = (IFMA_FLUSH_LIMIT - acc.count) as usize;
        let take = (len - pos).min(TILE).min(room);
        let a_tile = &a[pos..pos + take];
        let b_tile = &b[pos..pos + take];
        for g in 0..2 {
            let slot_off = g * 8;
            let coeff_off = g * 32;
            let mut r0: [__m512i; 9] = std::array::from_fn(|ch| {
                _mm512_load_si512(acc.a0[ch].as_ptr().add(slot_off) as *const __m512i)
            });
            let mut r1: [__m512i; 9] = std::array::from_fn(|ch| {
                _mm512_load_si512(acc.a1[ch].as_ptr().add(slot_off) as *const __m512i)
            });
            let mut r2: [__m512i; 9] = std::array::from_fn(|ch| {
                _mm512_load_si512(acc.a2[ch].as_ptr().add(slot_off) as *const __m512i)
            });
            for col in 0..take {
                ifma_step_group(
                    &mut r0,
                    &mut r1,
                    &mut r2,
                    (a_tile.get_unchecked(col).0.as_ptr() as *const u64).add(coeff_off),
                    (b_tile.get_unchecked(col).0.as_ptr() as *const u64).add(coeff_off),
                    idx01,
                    idx23,
                    v_mask52,
                );
            }
            for ch in 0..9 {
                _mm512_store_si512(acc.a0[ch].as_mut_ptr().add(slot_off) as *mut __m512i, r0[ch]);
                _mm512_store_si512(acc.a1[ch].as_mut_ptr().add(slot_off) as *mut __m512i, r1[ch]);
                _mm512_store_si512(acc.a2[ch].as_mut_ptr().add(slot_off) as *mut __m512i, r2[ch]);
            }
        }
        acc.count += take as u32;
        if acc.count == IFMA_FLUSH_LIMIT {
            acc.flush();
        }
        pos += take;
    }
}

/// WebAssembly SIMD128 kernel of the 2-limb Karatsuba-9 slot accumulator: two slots per
/// vector, 32 x 32 -> 64-bit products from `extmul`, the same channel sums as the AVX2 path.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_mac {
    use super::{Limb2NttAcc, RqNtt, EPSILON, LIMB2_FLUSH_LIMIT};
    const MASK32: u64 = 0xFFFF_FFFF;
    use crate::field::P;
    use core::arch::wasm32::*;

    thread_local! {
        static ON: core::cell::Cell<bool> = const { core::cell::Cell::new(true) };
    }

    /// Whether new accumulators use the SIMD128 kernel (the scalar one otherwise).
    pub(super) fn enabled() -> bool {
        ON.with(|c| c.get())
    }

    /// Select the SIMD128 (`true`, default) or the scalar accumulator for new accumulators.
    pub(super) fn set_enabled(on: bool) {
        ON.with(|c| c.set(on));
    }

    #[inline(always)]
    fn add_lazy(u: v128, t: v128, eps: v128, sign: v128) -> v128 {
        let s = i64x2_add(u, t);
        let c = i64x2_gt(v128_xor(u, sign), v128_xor(s, sign));
        i64x2_add(s, v128_and(c, eps))
    }

    #[inline(always)]
    fn canon(x: v128, p: v128, sign: v128, pm1_sign: v128) -> v128 {
        let ge = i64x2_gt(v128_xor(x, sign), pm1_sign);
        i64x2_sub(x, v128_and(ge, p))
    }

    /// `x * y` (two 64-bit lanes) folded into `lo + mid * 2^32` with `2^64 = 2^32 + 31`, added to
    /// the accumulators at `lo_ptr` / `mid_ptr`.
    #[inline(always)]
    unsafe fn prod(x: v128, y: v128, mask: v128, lo_ptr: *mut u64, mid_ptr: *mut u64) {
        let xs = i32x4_shuffle::<0, 2, 1, 3>(x, x);
        let ys = i32x4_shuffle::<0, 2, 1, 3>(y, y);
        let yw = i32x4_shuffle::<2, 3, 0, 1>(ys, ys);
        let p0 = u64x2_extmul_low_u32x4(xs, ys);
        let p3 = u64x2_extmul_high_u32x4(xs, ys);
        let p1 = u64x2_extmul_low_u32x4(xs, yw);
        let p2 = u64x2_extmul_high_u32x4(xs, yw);
        let p0_lo = v128_and(p0, mask);
        let p0_hi = u64x2_shr(p0, 32);
        let p1_lo = v128_and(p1, mask);
        let p1_hi = u64x2_shr(p1, 32);
        let p2_lo = v128_and(p2, mask);
        let p2_hi = u64x2_shr(p2, 32);
        let p3_lo = v128_and(p3, mask);
        let p3_hi = u64x2_shr(p3, 32);
        let s64 = i64x2_add(i64x2_add(p1_hi, p2_hi), p3_lo);
        let s64_96 = i64x2_add(s64, p3_hi);
        let d_lo = i64x2_add(p0_lo, i64x2_sub(i64x2_shl(s64_96, 5), s64_96));
        let s32 = i64x2_add(i64x2_add(p0_hi, p1_lo), p2_lo);
        let d_mid = i64x2_add(i64x2_add(s32, s64), i64x2_shl(p3_hi, 5));
        let lo_v = lo_ptr as *mut v128;
        let mid_v = mid_ptr as *mut v128;
        v128_store(lo_v, i64x2_add(v128_load(lo_v), d_lo));
        v128_store(mid_v, i64x2_add(v128_load(mid_v), d_mid));
    }

    /// Coefficient `c` of slots `2g` and `2g + 1` as one vector.
    #[inline(always)]
    unsafe fn load_pair(ptr: *const u64) -> (v128, v128, v128, v128) {
        let r0 = v128_load(ptr as *const v128);
        let r1 = v128_load(ptr.add(2) as *const v128);
        let r2 = v128_load(ptr.add(4) as *const v128);
        let r3 = v128_load(ptr.add(6) as *const v128);
        (
            i64x2_shuffle::<0, 2>(r0, r2),
            i64x2_shuffle::<1, 3>(r0, r2),
            i64x2_shuffle::<0, 2>(r1, r3),
            i64x2_shuffle::<1, 3>(r1, r3),
        )
    }

    #[inline]
    pub(super) fn mac(acc: &mut Limb2NttAcc, a: &RqNtt, b: &RqNtt) {
        let mask = u64x2_splat(MASK32);
        let eps = u64x2_splat(EPSILON);
        let p = u64x2_splat(P);
        let sign = u64x2_splat(1u64 << 63);
        let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));
        let ap = a.0.as_ptr() as *const u64;
        let bp = b.0.as_ptr() as *const u64;
        for g in 0..8 {
            // SAFETY: `RqNtt` is 64 consecutive `u64` values (slots `2g`, `2g + 1` at `8g..8g+8`),
            // and each accumulator row has 16 lanes (`2g + 1 < 16`); loads and stores are
            // unaligned-safe in WebAssembly.
            unsafe {
                let (a0, a1, a2, a3) = load_pair(ap.add(8 * g));
                let (b0, b1, b2, b3) = load_pair(bp.add(8 * g));
                let off = 2 * g;
                let ch = |acc: &mut Limb2NttAcc, k: usize| {
                    (acc.lo[k].as_mut_ptr().add(off), acc.mid[k].as_mut_ptr().add(off))
                };
                let (l, m) = ch(acc, 0);
                prod(a0, b0, mask, l, m);
                let (l, m) = ch(acc, 1);
                prod(a1, b1, mask, l, m);
                let a01 = add_lazy(a0, a1, eps, sign);
                let b01 = add_lazy(b0, b1, eps, sign);
                let (l, m) = ch(acc, 2);
                prod(a01, b01, mask, l, m);
                let (l, m) = ch(acc, 3);
                prod(a2, b2, mask, l, m);
                let (l, m) = ch(acc, 4);
                prod(a3, b3, mask, l, m);
                let a23 = add_lazy(a2, a3, eps, sign);
                let b23 = add_lazy(b2, b3, eps, sign);
                let (l, m) = ch(acc, 5);
                prod(a23, b23, mask, l, m);
                let a0123 = add_lazy(a01, canon(a23, p, sign, pm1_sign), eps, sign);
                let b0123 = add_lazy(b01, canon(b23, p, sign, pm1_sign), eps, sign);
                let (l, m) = ch(acc, 8);
                prod(a0123, b0123, mask, l, m);
                let a02 = add_lazy(a0, a2, eps, sign);
                let b02 = add_lazy(b0, b2, eps, sign);
                let (l, m) = ch(acc, 6);
                prod(a02, b02, mask, l, m);
                let a13 = add_lazy(a1, a3, eps, sign);
                let b13 = add_lazy(b1, b3, eps, sign);
                let (l, m) = ch(acc, 7);
                prod(a13, b13, mask, l, m);
            }
        }
        acc.count += 1;
        if acc.count == LIMB2_FLUSH_LIMIT {
            acc.flush();
        }
    }
}

/// Whether the WebAssembly SIMD128 kernels (slot accumulator, small-challenge products) are on.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) fn wasm_simd_enabled() -> bool {
    wasm_mac::enabled()
}

/// Select the WebAssembly SIMD128 slot accumulator (`true`, default) or the scalar one for
/// accumulators created afterwards on this thread (no effect on other targets).
pub fn set_simd_ntt_mac(on: bool) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    wasm_mac::set_enabled(on);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let _ = on;
}

/// Self-test of the slot accumulator in use: `count` multiply-accumulates of pseudo-random
/// `RqNtt` pairs (including values near `P`) against the exact slot products.
pub fn ntt_mac_selftest(seed: u64, count: usize) -> bool {
    let mut st = seed ^ 0x51CE_5EED;
    let mut next = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut acc = RqNttAcc::new();
    let mut want = [F::ZERO; D];
    for i in 0..count {
        let a = RqNtt(std::array::from_fn(|_| F(if i % 3 == 0 { P - 1 - next() % 4 } else { next() % P })));
        let b = RqNtt(std::array::from_fn(|_| F(if i % 5 == 0 { P - 1 } else { next() % P })));
        acc.mac(&a, &b);
        let prod = a.mul(&b);
        for k in 0..D {
            want[k] = want[k].add(prod.0[k]);
        }
    }
    acc.finish_ntt() == RqNtt(want)
}

// One accumulator lives per worker thread, so the size gap between variants
// costs little; boxing the large one would add an indirection to the hot loop.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
enum RqNttAccInner {
    Scalar(ScalarNttAcc),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm(Limb2NttAcc),
    #[cfg(target_arch = "aarch64")]
    Kara(Kara9NttAcc),
    #[cfg(target_arch = "x86_64")]
    Avx2(Limb2NttAcc),
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    Avx512f(Limb2NttAcc),
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    Ifma(IfmaNttAcc),
}

/// Lazy NTT slot multiply-accumulator over the 16 degree-4 slots of `R_q`.
///
/// Dispatches to AVX-512IFMA (8-slot 52-bit Karatsuba-9), AVX-512F (8-slot 2-limb Karatsuba-9),
/// AVX2 (4-slot 2-limb Karatsuba-9), the AArch64 192-bit Karatsuba-9 accumulator (see
/// [`a64_ntt_mac`]), or scalar 192-bit degree-6 accumulation, producing bit-identical canonical
/// residues in `finish_ntt()` / `finish_rq()`.
#[derive(Clone)]
pub struct RqNttAcc {
    inner: RqNttAccInner,
}

impl Default for RqNttAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl RqNttAcc {
    /// Create a zero-initialized NTT accumulator selecting the fastest allowed SIMD backend.
    #[inline]
    pub fn new() -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        {
            if crate::simd::ifma_allowed() {
                return Self { inner: RqNttAccInner::Ifma(IfmaNttAcc::new()) };
            }
            if crate::simd::avx512_allowed() {
                return Self { inner: RqNttAccInner::Avx512f(Limb2NttAcc::new()) };
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            return Self { inner: RqNttAccInner::Avx2(Limb2NttAcc::new()) };
        }
        #[cfg(target_arch = "aarch64")]
        match a64_ntt_mac() {
            A64NttMac::Schoolbook => {}
            A64NttMac::Karatsuba => return Self { inner: RqNttAccInner::Kara(Kara9NttAcc::new()) },
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if wasm_mac::enabled() {
            return Self { inner: RqNttAccInner::Wasm(Limb2NttAcc::new()) };
        }
        Self { inner: RqNttAccInner::Scalar(ScalarNttAcc::new()) }
    }

    /// Accumulate `a * b` in NTT domain without reducing modulo `P` or folding `X^4 = psi_s`.
    #[inline]
    pub fn mac(&mut self, a: &RqNtt, b: &RqNtt) {
        match &mut self.inner {
            RqNttAccInner::Scalar(acc) => acc.mac(a, b),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            RqNttAccInner::Wasm(acc) => wasm_mac::mac(acc, a, b),
            #[cfg(target_arch = "aarch64")]
            RqNttAccInner::Kara(acc) => acc.mac(a, b),
            #[cfg(target_arch = "x86_64")]
            RqNttAccInner::Avx2(acc) => {
                // SAFETY: `Avx2` variant is constructed only when `crate::simd::avx2_allowed()`.
                unsafe { mac_avx2(acc, a, b) };
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            RqNttAccInner::Avx512f(acc) => {
                // SAFETY: `Avx512f` variant is constructed only when `crate::simd::avx512_allowed()`.
                unsafe { mac_avx512f(acc, a, b) };
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            RqNttAccInner::Ifma(acc) => {
                // SAFETY: `Ifma` variant is constructed only when `crate::simd::ifma_allowed()`.
                unsafe { mac_ifma(acc, a, b) };
            }
        }
    }

    /// Accumulate `sum_i a[i] * b[i]` in NTT domain, keeping slot accumulators resident across
    /// L2-sized tiles. Panics if `a.len() != b.len()`.
    #[inline]
    pub fn mac_slice(&mut self, a: &[RqNtt], b: &[RqNtt]) {
        assert_eq!(a.len(), b.len(), "RqNttAcc::mac_slice lengths must match");
        if a.is_empty() {
            return;
        }
        match &mut self.inner {
            RqNttAccInner::Scalar(acc) => {
                for (ai, bi) in a.iter().zip(b.iter()) {
                    acc.mac(ai, bi);
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            RqNttAccInner::Wasm(acc) => {
                for (ai, bi) in a.iter().zip(b.iter()) {
                    wasm_mac::mac(acc, ai, bi);
                }
            }
            #[cfg(target_arch = "aarch64")]
            RqNttAccInner::Kara(acc) => acc.mac_slice(a, b),
            #[cfg(target_arch = "x86_64")]
            RqNttAccInner::Avx2(acc) => {
                // SAFETY: `Avx2` variant is constructed only when `crate::simd::avx2_allowed()`.
                unsafe { mac_slice_avx2(acc, a, b) };
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            RqNttAccInner::Avx512f(acc) => {
                // SAFETY: `Avx512f` variant is constructed only when `crate::simd::avx512_allowed()`.
                unsafe { mac_slice_avx512f(acc, a, b) };
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            RqNttAccInner::Ifma(acc) => {
                // SAFETY: `Ifma` variant is constructed only when `crate::simd::ifma_allowed()`.
                unsafe { mac_slice_ifma(acc, a, b) };
            }
        }
    }

    /// Reduce all 16 slots modulo `(P, X^4 - psi_s)` and return the resulting `RqNtt`.
    #[inline]
    pub fn finish_ntt(&self) -> RqNtt {
        match &self.inner {
            RqNttAccInner::Scalar(acc) => acc.finish_ntt(),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            RqNttAccInner::Wasm(acc) => acc.finish_ntt(),
            #[cfg(target_arch = "aarch64")]
            RqNttAccInner::Kara(acc) => acc.finish_ntt(),
            #[cfg(target_arch = "x86_64")]
            RqNttAccInner::Avx2(acc) => acc.finish_ntt(),
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            RqNttAccInner::Avx512f(acc) => acc.finish_ntt(),
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            RqNttAccInner::Ifma(acc) => acc.finish_ntt(),
        }
    }

    /// Reduce all 16 slots and apply the inverse NTT to produce the canonical `Rq` sum.
    #[inline]
    pub fn finish_rq(&self) -> Rq {
        self.finish_ntt().inverse()
    }
}

/// Batch forward-NTT of an `i16` witness vector in parallel.
pub fn forward_i16_slice_par(y: &[[i16; D]], threads: usize) -> Vec<RqNtt> {
    if y.is_empty() {
        return Vec::new();
    }
    let workers = threads.max(1).min(y.len());
    let mut out = crate::pool::alloc_uninit_vec::<RqNtt>(y.len());
    if workers <= 1 || y.len() < 128 {
        forward_i16_slice_into_uninit(y, &mut out);
    } else {
        let chunk = crate::pool::split_len(y.len(), workers);
        crate::pool::par_chunks_mut(workers, &mut out, chunk, |c, dst| {
            let lo = c * chunk;
            forward_i16_slice_into_uninit(&y[lo..lo + dst.len()], dst);
        });
    }
    // SAFETY: Every slot in `out` was unconditionally written by `forward_i16_slice_into_uninit`.
    unsafe { crate::pool::assume_init_vec(out) }
}

/// Batch forward-NTT of an `Rq` slice in parallel.
pub fn forward_rq_slice_par(v: &[Rq], threads: usize) -> Vec<RqNtt> {
    if v.is_empty() {
        return Vec::new();
    }
    let workers = threads.max(1).min(v.len());
    let mut out = crate::pool::alloc_uninit_vec::<RqNtt>(v.len());
    if workers <= 1 || v.len() < 128 {
        forward_rq_slice_into_uninit(v, &mut out);
    } else {
        let chunk = crate::pool::split_len(v.len(), workers);
        crate::pool::par_chunks_mut(workers, &mut out, chunk, |c, dst| {
            let lo = c * chunk;
            forward_rq_slice_into_uninit(&v[lo..lo + dst.len()], dst);
        });
    }
    // SAFETY: Every slot in `out` was unconditionally written by `forward_rq_slice_into_uninit`.
    unsafe { crate::pool::assume_init_vec(out) }
}

/// Compute inner product `<a, b_ntt>` where `a: &[Rq]` and `b_ntt: &[RqNtt]` in parallel.
pub fn inner_product_rq_with_ntt_par(a: &[Rq], b_ntt: &[RqNtt], threads: usize) -> Rq {
    assert_eq!(a.len(), b_ntt.len(), "inner product lengths must match");
    if a.is_empty() {
        return Rq::zero();
    }
    let workers = threads.max(1).min(a.len());
    if workers <= 1 || a.len() < 256 {
        let mut acc = RqNttAcc::new();
        for (ai, bi) in a.iter().zip(b_ntt.iter()) {
            acc.mac(&RqNtt::forward(ai), bi);
        }
        return acc.finish_rq();
    }
    // Partial sums are canonical NTT-domain elements added modulo `P`, so the result does not
    // depend on how the range is split.
    #[cfg(target_arch = "aarch64")]
    let partials: Vec<RqNtt> = crate::pool::par_map_range(workers, a.len(), |lo, hi| {
        let mut acc = RqNttAcc::new();
        for (ai, bi) in a[lo..hi].iter().zip(b_ntt[lo..hi].iter()) {
            acc.mac(&RqNtt::forward(ai), bi);
        }
        acc.finish_ntt()
    });
    #[cfg(not(target_arch = "aarch64"))]
    let chunk = a.len().div_ceil(workers);
    #[cfg(not(target_arch = "aarch64"))]
    let partials: Vec<RqNtt> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (a_sl, b_sl) in a.chunks(chunk).zip(b_ntt.chunks(chunk)) {
            handles.push(scope.spawn(move || {
                let mut acc = RqNttAcc::new();
                for (ai, bi) in a_sl.iter().zip(b_sl.iter()) {
                    acc.mac(&RqNtt::forward(ai), bi);
                }
                acc.finish_ntt()
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut sum = [F::ZERO; D];
    for p in &partials {
        for k in 0..D {
            sum[k] = sum[k].add(p.0[k]);
        }
    }
    RqNtt(sum).inverse()
}

// ============================================================================
// Camera-signer MAC kernel (tuned for Cortex-A35 in-order and Neoverse-N1 OoO)
// ============================================================================
//
// ARMv8-A instruction timing summary (latency / throughput in insns per cycle):
//
// Target camera CPU: Cortex-A35 (8-stage in-order, partial dual-issue; shares
// LLVM AArch64SchedA53.td / Cortex-A53/A55 in-order lineage; 64-bit NEON datapath):
//   - MUL (64-bit X):       lat 3-4 cyc (A55: 2-3 cyc), thr 1/2..1 (1 MAC pipe, single-issue)
//   - UMULH (64x64->hi64):  lat 4-6 cyc,                thr 1/3..1/2 (multi-cycle MAC pipe)
//   - ADDS / ADCS / ADC:    lat 1 cyc,                  thr 1 (serializes on carry chain; avoid
//                           back-to-back flag interlocks by interleaving independent chains)
//   - LDP / STP (X pair):   lat 3-4 cyc (L1 hit),       thr 1/2 (64-bit L1 data path -> 2 cyc/pair;
//                           prefer 16B-aligned non-writeback LDP/STP over paired LDR/STR)
//   - NEON UMULL/UMLAL/SMLAL (2D <- 2S x 2S, 128-bit):
//                           lat 3-5 cyc (1 cyc acc fwd), thr 1/2 (64-bit NEON datapath -> 1 32x32
//                           MAC/cyc; 2 cyc per 128-bit instruction)
//
// Benchmark CPU: Neoverse-N1 (4-wide OoO; 2 simple ALU I0/I1, 1 mul pipe M, 2 LSU L0/L1,
// 2 ASIMD V0/V1 with integer mul on V0 only):
//   - MUL (64-bit X):       lat 2-4 cyc,                thr 1/2 (pipe M)
//   - UMULH:                lat 5 cyc,                  thr 1/3 (pipe M, stalls M for 3 cyc)
//   - ADDS / ADCS / ADC:    lat 1 cyc,                  thr 2-3 (pipes I0/I1/M; flag-renamed across
//                           independent chains, 1 cyc/limb within one carry chain)
//   - LDP / STP (X pair):   lat 4 cyc (L1 hit),         thr 1-2 (pipes L0/L1)
//   - NEON UMULL/UMLAL/SMLAL (2D <- 2S x 2S, vector or by-element):
//                           lat 4 cyc (1 cyc acc fwd),  thr 1 (pipe V0 -> 2 32x32 MACs/cyc)
//
// Design consequences for BOTH cores:
//   1. Keep accumulators in registers across a column block (no per-product acc loads/stores).
//   2. Interleave independent multiply-accumulate chains so MUL/UMULH latency (4-6 cyc) is
//      hidden even on the strict in-order A35 pipeline without relying on OoO scheduling.
//   3. Lay out transformed matrix blocks contiguously by slot for streaming aligned LDP reads.

/// Number of 7-point Toom-4 evaluation coordinates across all 16 degree-4 NTT slots (`16 * 7`).
pub const TOOM4_POINTS: usize = 16 * 7;

/// Fold `x < 32 * 2^64` modulo `P` into a `u64` residue in `[0, 2^64)` (congruent mod `P`,
/// not necessarily `< P`, which is exact as an input to the lazy 192-bit dot-product accumulators).
#[inline(always)]
fn fold_small_u64(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let fold = (hi << 32) + (hi << 5) - hi;
    let (r, c) = lo.overflowing_add(fold);
    if c { r.wrapping_add(EPSILON) } else { r }
}

/// Evaluate a degree-3 slot polynomial `a0 + a1*X + a2*X^2 + a3*X^3` (`a_i < P`) at the 7 Toom-4
/// points `{0, +1, -1, +2, -2, (1, 2), inf}`, returning residues in `[0, 2^64)` congruent mod `P`.
#[inline(always)]
fn toom4_eval_slot(a0: F, a1: F, a2: F, a3: F) -> [u64; 7] {
    let (a0w, a1w, a2w, a3w) = (a0.0 as u128, a1.0 as u128, a2.0 as u128, a3.0 as u128);
    let s02 = a0w + a2w;
    let s13 = a1w + a3w;
    let p1 = fold_small_u64(s02 + s13);
    let p2 = fold_small_u64(s02 + (2 * P as u128) - s13);

    let e2 = a0w + (a2w << 2);
    let o2 = (a1w << 1) + (a3w << 3);
    let p3 = fold_small_u64(e2 + o2);
    let p4 = fold_small_u64(e2 + (10 * P as u128) - o2);

    let p5 = fold_small_u64((a0w << 3) + (a1w << 2) + (a2w << 1) + a3w);
    [a0.0, p1, p2, p3, p4, p5, a3.0]
}

/// 4-row 192-bit dot product: computes `sum_{i=0..len} a[i][r] * z[i]` for `r in 0..4`.
///
/// On AArch64, uses an unrolled 2-column loop scheduled for both Cortex-A35 (in-order) and
/// Neoverse-N1 (OoO): non-writeback `LDP`s avoid address-register interlocks, all `MUL`/`UMULH`
/// results are consumed >= 6 instructions later (hiding 4-6 cycle latency without OoO), and
/// all four 192-bit accumulators live in 12 GP registers with zero spills.
#[inline(always)]
fn dot4_u192(a: &[[u64; 4]], z: &[u64]) -> [(u64, u64, u64); 4] {
    let n = a.len();
    debug_assert_eq!(n, z.len());
    #[cfg(target_arch = "aarch64")]
    {
        let mut l0: u64 = 0;
        let mut m0: u64 = 0;
        let mut h0: u64 = 0;
        let mut l1: u64 = 0;
        let mut m1: u64 = 0;
        let mut h1: u64 = 0;
        let mut l2: u64 = 0;
        let mut m2: u64 = 0;
        let mut h2: u64 = 0;
        let mut l3: u64 = 0;
        let mut m3: u64 = 0;
        let mut h3: u64 = 0;

        let pairs = n >> 1;
        if pairs > 0 {
            let a_ptr = a.as_ptr() as *const u64;
            let z_ptr = z.as_ptr();
            let cnt = pairs;
            // SAFETY: `a` has `n >= 2 * pairs` elements of `[u64; 4]` (32 B each) and `z` has
            // `n >= 2 * pairs` elements of `u64` (8 B each). Each iteration reads 64 B from
            // `a_ptr` and 16 B from `z_ptr` and advances both pointers accordingly.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "ldp {z0}, {z1}, [{zp}], #16",
                    "ldp {a0}, {a1}, [{ap}]",
                    "ldp {a2}, {a3}, [{ap}, #16]",
                    "mul   {p0l}, {a0}, {z0}",
                    "umulh {p0h}, {a0}, {z0}",
                    "mul   {p1l}, {a1}, {z0}",
                    "umulh {p1h}, {a1}, {z0}",
                    "mul   {a0},  {a2}, {z0}",
                    "umulh {a2},  {a2}, {z0}",
                    "adds  {l0},  {l0}, {p0l}",
                    "adcs  {m0},  {m0}, {p0h}",
                    "adc   {h0},  {h0}, xzr",
                    "mul   {a1},  {a3}, {z0}",
                    "umulh {a3},  {a3}, {z0}",
                    "adds  {l1},  {l1}, {p1l}",
                    "adcs  {m1},  {m1}, {p1h}",
                    "adc   {h1},  {h1}, xzr",
                    "ldp   {p0l}, {p0h}, [{ap}, #32]",
                    "adds  {l2},  {l2}, {a0}",
                    "adcs  {m2},  {m2}, {a2}",
                    "adc   {h2},  {h2}, xzr",
                    "ldp   {p1l}, {p1h}, [{ap}, #48]",
                    "adds  {l3},  {l3}, {a1}",
                    "adcs  {m3},  {m3}, {a3}",
                    "adc   {h3},  {h3}, xzr",
                    "add   {ap},  {ap}, #64",
                    "mul   {a0},  {p0l}, {z1}",
                    "umulh {p0l}, {p0l}, {z1}",
                    "mul   {a1},  {p0h}, {z1}",
                    "umulh {p0h}, {p0h}, {z1}",
                    "mul   {a2},  {p1l}, {z1}",
                    "umulh {p1l}, {p1l}, {z1}",
                    "adds  {l0},  {l0}, {a0}",
                    "adcs  {m0},  {m0}, {p0l}",
                    "adc   {h0},  {h0}, xzr",
                    "mul   {a3},  {p1h}, {z1}",
                    "umulh {p1h}, {p1h}, {z1}",
                    "adds  {l1},  {l1}, {a1}",
                    "adcs  {m1},  {m1}, {p0h}",
                    "adc   {h1},  {h1}, xzr",
                    "adds  {l2},  {l2}, {a2}",
                    "adcs  {m2},  {m2}, {p1l}",
                    "adc   {h2},  {h2}, xzr",
                    "adds  {l3},  {l3}, {a3}",
                    "adcs  {m3},  {m3}, {p1h}",
                    "adc   {h3},  {h3}, xzr",
                    "subs  {cnt}, {cnt}, #1",
                    "b.ne  2b",
                    ap = inout(reg) a_ptr => _,
                    zp = inout(reg) z_ptr => _,
                    cnt = inout(reg) cnt => _,
                    l0 = inout(reg) l0,
                    m0 = inout(reg) m0,
                    h0 = inout(reg) h0,
                    l1 = inout(reg) l1,
                    m1 = inout(reg) m1,
                    h1 = inout(reg) h1,
                    l2 = inout(reg) l2,
                    m2 = inout(reg) m2,
                    h2 = inout(reg) h2,
                    l3 = inout(reg) l3,
                    m3 = inout(reg) m3,
                    h3 = inout(reg) h3,
                    z0 = out(reg) _,
                    z1 = out(reg) _,
                    a0 = out(reg) _,
                    a1 = out(reg) _,
                    a2 = out(reg) _,
                    a3 = out(reg) _,
                    p0l = out(reg) _,
                    p0h = out(reg) _,
                    p1l = out(reg) _,
                    p1h = out(reg) _,
                    options(nostack, readonly),
                );
            }
        }
        if (n & 1) != 0 {
            let av = &a[n - 1];
            let zv = z[n - 1] as u128;
            let mut w0 = (l0 as u128) | ((m0 as u128) << 64);
            let mut w1 = (l1 as u128) | ((m1 as u128) << 64);
            let mut w2 = (l2 as u128) | ((m2 as u128) << 64);
            let mut w3 = (l3 as u128) | ((m3 as u128) << 64);
            add_u192(&mut w0, &mut h0, (av[0] as u128) * zv);
            add_u192(&mut w1, &mut h1, (av[1] as u128) * zv);
            add_u192(&mut w2, &mut h2, (av[2] as u128) * zv);
            add_u192(&mut w3, &mut h3, (av[3] as u128) * zv);
            l0 = w0 as u64;
            m0 = (w0 >> 64) as u64;
            l1 = w1 as u64;
            m1 = (w1 >> 64) as u64;
            l2 = w2 as u64;
            m2 = (w2 >> 64) as u64;
            l3 = w3 as u64;
            m3 = (w3 >> 64) as u64;
        }
        [(l0, m0, h0), (l1, m1, h1), (l2, m2, h2), (l3, m3, h3)]
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let (mut l0, mut h0) = (0u128, 0u64);
        let (mut l1, mut h1) = (0u128, 0u64);
        let (mut l2, mut h2) = (0u128, 0u64);
        let (mut l3, mut h3) = (0u128, 0u64);
        for (av, &zv) in a.iter().zip(z.iter()) {
            let p0 = crate::field::mul_wide(av[0], zv);
            let p1 = crate::field::mul_wide(av[1], zv);
            let p2 = crate::field::mul_wide(av[2], zv);
            let p3 = crate::field::mul_wide(av[3], zv);
            add_u192(&mut l0, &mut h0, p0);
            add_u192(&mut l1, &mut h1, p1);
            add_u192(&mut l2, &mut h2, p2);
            add_u192(&mut l3, &mut h3, p3);
        }
        [
            (l0 as u64, (l0 >> 64) as u64, h0),
            (l1 as u64, (l1 >> 64) as u64, h1),
            (l2 as u64, (l2 >> 64) as u64, h2),
            (l3 as u64, (l3 >> 64) as u64, h3),
        ]
    }
}

/// Interpolate a degree-6 slot product from its 7 Toom-4 evaluations and fold `X^4 = psi`.
#[inline(always)]
fn toom4_interp_fold_slot(y: &[F; 7], psi: F) -> [F; 4] {
    let c0 = y[0];
    let c6 = y[6];

    let e1 = y[1].add(y[2]).mul(INV_2).sub(c0).sub(c6);
    let e2 = y[3].add(y[4]).mul(INV_2).sub(c0).sub(c6.mul(F(64)));
    let c4 = e2.mul(INV_4).sub(e1).mul(INV_3);
    let c2 = e1.sub(c4);

    let o1 = y[1].sub(y[2]).mul(INV_2);
    let u2 = y[3].sub(y[4]).mul(INV_4);
    let even5 = c0.mul(F(64)).add(c2.mul(F(16))).add(c4.mul(F(4))).add(c6);
    let o3 = y[5].sub(even5).mul(INV_2);

    let o1_20 = o1.mul(F(20));
    let c5 = u2.mul(F(4)).add(o3).sub(o1_20).mul(INV_45);
    let c1 = u2.add(o3.mul(F(4))).sub(o1_20).mul(INV_45);
    let c3 = o1.sub(c1).sub(c5);

    [
        c0.add(psi.mul(c4)),
        c1.add(psi.mul(c5)),
        c2.add(psi.mul(c6)),
        c3,
    ]
}

/// Convert an accumulated 112-point Toom-4 evaluation sum back to a reduced `RqNtt`.
#[inline]
pub fn toom4_evals_to_ntt(evals: &[F; TOOM4_POINTS]) -> RqNtt {
    let mut out = [F::ZERO; D];
    for s in 0..16 {
        let e: &[F; 7] = evals[s * 7..s * 7 + 7].try_into().unwrap();
        let folded = toom4_interp_fold_slot(e, SLOT_PSIS[s]);
        let base = s * 4;
        out[base..base + 4].copy_from_slice(&folded);
    }
    RqNtt(out)
}

/// 7-point Toom-4 transformed matrix block grouped in 4-row panels for 4-way scalar ILP.
///
/// Reduces each degree-4 slot product from 16 to 7 `u64 * u64 -> u128` multiplications (the
/// Winograd lower bound `2*4 - 1 = 7` over `F_q`) and decouples all `16 * 7 = 112` coordinates
/// into independent scalar dot products. Keeping 4 rows' 192-bit accumulators live requires only
/// 12 registers (zero register spills on AArch64) and hides `MUL`/`UMULH` latency on in-order cores.
pub struct Toom4BlockA {
    kappa: usize,
    n_groups: usize,
    stride: usize,
    /// Full 4-row panels indexed as `((j * n_groups + g) * stride + col)` -> `[u64; 4]`.
    panels4: Vec<[u64; 4]>,
    /// Remainder rows (`4 * n_groups .. kappa`) indexed as `((j * rem + r) * stride + col)`.
    tail: Vec<u64>,
}

impl Toom4BlockA {
    /// Allocate a reusable Toom-4 matrix block for `kappa` rows and up to `max_cols` columns.
    pub fn new(kappa: usize, max_cols: usize) -> Self {
        let n_groups = kappa / 4;
        let rem = kappa % 4;
        Self {
            kappa,
            n_groups,
            stride: max_cols,
            panels4: vec![[0u64; 4]; TOOM4_POINTS * n_groups * max_cols],
            tail: vec![0u64; TOOM4_POINTS * rem * max_cols],
        }
    }

    /// Evaluate and store one `RqNtt` matrix entry at `(row, col_in_blk)`.
    #[inline]
    pub fn set(&mut self, row: usize, col_in_blk: usize, a_ntt: &RqNtt) {
        debug_assert!(row < self.kappa && col_in_blk < self.stride);
        let g = row / 4;
        let lane = row % 4;
        let in_panel = g < self.n_groups;
        let rem = self.kappa - self.n_groups * 4;
        for s in 0..16 {
            let base = s * 4;
            let pts = toom4_eval_slot(
                a_ntt.0[base],
                a_ntt.0[base + 1],
                a_ntt.0[base + 2],
                a_ntt.0[base + 3],
            );
            let j_base = s * 7;
            if in_panel {
                for p in 0..7 {
                    let idx = ((j_base + p) * self.n_groups + g) * self.stride + col_in_blk;
                    self.panels4[idx][lane] = pts[p];
                }
            } else {
                let tr = row - self.n_groups * 4;
                for p in 0..7 {
                    let idx = ((j_base + p) * rem + tr) * self.stride + col_in_blk;
                    self.tail[idx] = pts[p];
                }
            }
        }
    }
}

/// Accumulate `sum_{col=0..n_cols} A[row][col] * z_evals[j][col]` into `acc_evals[row]` using
/// pre-evaluated `z_evals` (flat `[TOOM4_POINTS][n_cols]`).
pub fn mac_block_toom4_evals(
    a_blk: &Toom4BlockA,
    z_evals: &[u64],
    n_cols: usize,
    acc_evals: &mut [[F; TOOM4_POINTS]],
) {
    let kappa = a_blk.kappa;
    debug_assert_eq!(acc_evals.len(), kappa);
    debug_assert!(n_cols <= a_blk.stride);
    debug_assert!(z_evals.len() >= TOOM4_POINTS * n_cols);
    if n_cols == 0 {
        return;
    }

    let n_groups = a_blk.n_groups;
    let stride = a_blk.stride;
    for j in 0..TOOM4_POINTS {
        let z_j = &z_evals[j * n_cols..(j + 1) * n_cols];
        for g in 0..n_groups {
            let a_start = (j * n_groups + g) * stride;
            let a_jg = &a_blk.panels4[a_start..a_start + n_cols];
            let sums = dot4_u192(a_jg, z_j);
            let r0 = g * 4;
            acc_evals[r0][j] = acc_evals[r0][j].add(reduce_u192_small(sums[0].0, sums[0].1, sums[0].2));
            acc_evals[r0 + 1][j] =
                acc_evals[r0 + 1][j].add(reduce_u192_small(sums[1].0, sums[1].1, sums[1].2));
            acc_evals[r0 + 2][j] =
                acc_evals[r0 + 2][j].add(reduce_u192_small(sums[2].0, sums[2].1, sums[2].2));
            acc_evals[r0 + 3][j] =
                acc_evals[r0 + 3][j].add(reduce_u192_small(sums[3].0, sums[3].1, sums[3].2));
        }

        let rem = kappa - n_groups * 4;
        for tr in 0..rem {
            let a_start = (j * rem + tr) * stride;
            let a_jr = &a_blk.tail[a_start..a_start + n_cols];
            let (mut l, mut h) = (0u128, 0u64);
            for (&av, &zv) in a_jr.iter().zip(z_j.iter()) {
                add_u192(&mut l, &mut h, crate::field::mul_wide(av, zv));
            }
            let row = n_groups * 4 + tr;
            acc_evals[row][j] =
                acc_evals[row][j].add(reduce_u192_small(l as u64, (l >> 64) as u64, h));
        }
    }
}

/// Evaluate `z_blk` (`n_cols` `RqNtt` pixel blocks) into a reusable flat `[TOOM4_POINTS][n_cols]`
/// scratch buffer and accumulate `sum_col A[row][col] * Z[col]` into `acc_evals[row]` for all
/// `row in 0..kappa`.
pub fn mac_block_toom4(
    a_blk: &Toom4BlockA,
    z_blk: &[RqNtt],
    z_evals: &mut Vec<u64>,
    acc_evals: &mut [[F; TOOM4_POINTS]],
) {
    let n_cols = z_blk.len();
    if n_cols == 0 {
        return;
    }
    z_evals.resize(TOOM4_POINTS * n_cols, 0u64);
    for (col, z) in z_blk.iter().enumerate() {
        for s in 0..16 {
            let base = s * 4;
            let pts = toom4_eval_slot(z.0[base], z.0[base + 1], z.0[base + 2], z.0[base + 3]);
            let j_base = s * 7;
            for p in 0..7 {
                z_evals[(j_base + p) * n_cols + col] = pts[p];
            }
        }
    }
    mac_block_toom4_evals(a_blk, z_evals, n_cols, acc_evals);
}

/// Split any `u64` residue `x` (congruent mod `P`) into 3 balanced signed 22-bit limbs
/// `v = d0 + d1 * 2^22 + d2 * 2^44` (`|v| <= (P-1)/2`, `|d0|, |d1| <= 2^21`, `|d2| <= 2^19`)
/// and evaluate at the 5 Toom-3 points `{0, +1, -1, +2, inf}`.
///
/// Every output lies in `[-5 * 2^21, 5 * 2^21]` (`< 2^24`), so products are `< 2^47` and up to
/// `83,886` terms accumulate in signed `i64` lanes via NEON `smlal`/`smlal2` with zero carries
/// and zero overflow checks.
#[inline(always)]
fn toom3_split(x: u64) -> [i32; 5] {
    let v = if x > HALF_P {
        x.wrapping_sub(P) as i64
    } else {
        x as i64
    };
    let d0 = ((v << 42) >> 42) as i32;
    let q1 = (v - (d0 as i64)) >> 22;
    let d1 = ((q1 << 42) >> 42) as i32;
    let d2 = ((q1 - (d1 as i64)) >> 22) as i32;
    let s02 = d0 + d2;
    [d0, s02 + d1, s02 - d1, d0 + (d1 << 1) + (d2 << 2), d2]
}

/// Interpolate 5 accumulated Toom-3 `i64` sums back to a canonical element of `F_q`.
///
/// Exact for any accumulation of up to 8192 products of balanced 22-bit limbs.
#[inline(always)]
fn toom3_interp_mod_p(y: [i64; 5]) -> F {
    let c0 = y[0];
    let c4 = y[4];
    let c2 = ((y[1] + y[2]) >> 1) - c0 - c4;
    let o1 = (y[1] - y[2]) >> 1;
    let t3 = ((y[3] - c0 - (c2 << 2) - (c4 << 4)) >> 1) - o1;
    let c3 = t3.wrapping_mul(INV3_MOD_2_64);
    let c1 = o1 - c3;
    let s: i128 = (c0 as i128)
        + ((c1 as i128) << 22)
        + ((c2 as i128) << 44)
        + ((c3 as i128) << 66)
        + (c4 as i128) * POW2_88_MOD_P;
    F(reduce128_pub((s + TOOM3_I128_BIAS) as u128))
}

/// 16-byte-aligned 4-row panel of 5 Toom-3 `i32` evaluations (`80 B` = 5 x 128-bit NEON vectors).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Panel4Limbs([[i32; 4]; 5]);

impl Panel4Limbs {
    const ZERO: Self = Self([[0i32; 4]; 5]);
}

/// 16-byte-aligned 4-element `i32` vector holding Toom-3 limbs `e0..e3` of one `z` evaluation.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Vec4I32(pub [i32; 4]);

impl Vec4I32 {
    pub const ZERO: Self = Self([0i32; 4]);
}

/// Reusable scratch buffers holding Toom-4 x Toom-3 evaluations of `n_cols` pixel blocks.
pub struct Toom4NeonZ {
    pub z03: Vec<Vec4I32>,
    pub z4: Vec<i32>,
}

impl Toom4NeonZ {
    pub fn new(max_cols: usize) -> Self {
        Self {
            z03: vec![Vec4I32::ZERO; TOOM4_POINTS * max_cols],
            z4: vec![0i32; TOOM4_POINTS * max_cols],
        }
    }

    #[inline]
    fn ensure(&mut self, n_cols: usize) {
        let need = TOOM4_POINTS * n_cols;
        if self.z03.len() < need {
            self.z03.resize(need, Vec4I32::ZERO);
            self.z4.resize(need, 0i32);
        }
    }
}

/// 7-point Toom-4 x 5-point 22-bit Toom-3 transformed matrix block for the NEON `smlal` kernel.
///
/// Each 64x64->128 product executes as 2.5 `smlal`/`smlal2` instructions (5 for 2 rows) with zero
/// carries, zero overflow checks, and zero `MUL`/`UMULH`:
/// - Neoverse-N1 (`V0` thr 1/cyc): 2.5 cyc/product vs ~7.0 cyc/product scalar `MUL+UMULH`.
/// - Cortex-A35 (64-bit NEON datapath -> 2 cyc/128-bit `smlal`): 5.0 cyc/product vs ~6-8 cyc/product
///   scalar `MUL+UMULH+ADDS+ADCS+ADC`, with lower instruction count and zero carry chains.
pub struct Toom4NeonBlockA {
    kappa: usize,
    n_groups: usize,
    stride: usize,
    panels4: Vec<Panel4Limbs>,
    tail: Vec<[i32; 5]>,
}

impl Toom4NeonBlockA {
    pub fn new(kappa: usize, max_cols: usize) -> Self {
        let n_groups = kappa / 4;
        let rem = kappa % 4;
        Self {
            kappa,
            n_groups,
            stride: max_cols,
            panels4: vec![Panel4Limbs::ZERO; TOOM4_POINTS * n_groups * max_cols],
            tail: vec![[0i32; 5]; TOOM4_POINTS * rem * max_cols],
        }
    }

    #[inline]
    pub fn set(&mut self, row: usize, col_in_blk: usize, a_ntt: &RqNtt) {
        debug_assert!(row < self.kappa && col_in_blk < self.stride);
        let g = row / 4;
        let lane = row % 4;
        let in_panel = g < self.n_groups;
        let rem = self.kappa - self.n_groups * 4;
        for s in 0..16 {
            let base = s * 4;
            let pts = toom4_eval_slot(
                a_ntt.0[base],
                a_ntt.0[base + 1],
                a_ntt.0[base + 2],
                a_ntt.0[base + 3],
            );
            let j_base = s * 7;
            if in_panel {
                for p in 0..7 {
                    let limbs = toom3_split(pts[p]);
                    let idx = ((j_base + p) * self.n_groups + g) * self.stride + col_in_blk;
                    let dst = &mut self.panels4[idx].0;
                    dst[0][lane] = limbs[0];
                    dst[1][lane] = limbs[1];
                    dst[2][lane] = limbs[2];
                    dst[3][lane] = limbs[3];
                    dst[4][lane] = limbs[4];
                }
            } else {
                let tr = row - self.n_groups * 4;
                for p in 0..7 {
                    let idx = ((j_base + p) * rem + tr) * self.stride + col_in_blk;
                    self.tail[idx] = toom3_split(pts[p]);
                }
            }
        }
    }
}

/// Maximum number of columns accumulated in `Toom4NeonAcc` before flushing via `toom3_interp_mod_p`.
///
/// With canonical `A` (`|a.e3| <= 5*2^21`) and split-first `Z` (`|z.e3| <= 75*2^21`), `2048`
/// columns keep every `i64` accumulator below `3.38e18 < 2^63`, every Toom-3 interpolation
/// intermediate below `4.46e18 < 2^63`, and every `i128` combination below `2^122 < TOOM3_I128_BIAS`.
pub const TOOM4_NEON_FLUSH_COLS: usize = 2048;

/// 16-byte-aligned 4-row accumulator holding 5 Toom-3 `i64` sums for 4 rows (`160 B`).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Panel4Acc([i64; 20]);

impl Panel4Acc {
    const ZERO: Self = Self([0i64; 20]);
}

/// Persistent `i64` Toom-4 x Toom-3 accumulator for one chunk across up to `TOOM4_NEON_FLUSH_COLS`
/// columns (`53.76 KB` at `kappa = 12`), eliminating per-`COL_BLOCK` `toom3_interp_mod_p` and
/// `reduce128` overhead.
#[derive(Clone)]
pub struct Toom4NeonAcc {
    kappa: usize,
    n_groups: usize,
    panels4: Vec<Panel4Acc>,
    tail: Vec<[i64; 5]>,
}

impl Toom4NeonAcc {
    pub fn new(kappa: usize) -> Self {
        let n_groups = kappa / 4;
        let rem = kappa % 4;
        Self {
            kappa,
            n_groups,
            panels4: vec![Panel4Acc::ZERO; TOOM4_POINTS * n_groups],
            tail: vec![[0i64; 5]; TOOM4_POINTS * rem],
        }
    }

    /// Interpolate and reduce all accumulated `i64` lanes into `dst[0..kappa]` and reset to zero.
    pub fn flush_into(&mut self, dst: &mut [[F; TOOM4_POINTS]]) {
        debug_assert_eq!(dst.len(), self.kappa);
        let n_groups = self.n_groups;
        let rem = self.kappa - n_groups * 4;
        for j in 0..TOOM4_POINTS {
            for g in 0..n_groups {
                let p = &mut self.panels4[j * n_groups + g];
                let r0 = g * 4;
                for r in 0..4 {
                    let y = [p.0[r], p.0[4 + r], p.0[8 + r], p.0[12 + r], p.0[16 + r]];
                    dst[r0 + r][j] = dst[r0 + r][j].add(toom3_interp_mod_p(y));
                }
                *p = Panel4Acc::ZERO;
            }
            for tr in 0..rem {
                let t = &mut self.tail[j * rem + tr];
                let row = n_groups * 4 + tr;
                dst[row][j] = dst[row][j].add(toom3_interp_mod_p(*t));
                *t = [0i64; 5];
            }
        }
    }
}

/// Split 4 slot coefficients `(c0, c1, c2, c3)` into balanced 22-bit Toom-3 limbs first (4 splits
/// instead of 7), then apply the 7-point Toom-4 linear combinations directly on `i32` limbs using
/// NEON `int32x4_t` vectors (zero `u128` arithmetic or modular reductions).
#[inline(always)]
fn eval_slot_split_first_into_neon(
    c0: F,
    c1: F,
    c2: F,
    c3: F,
    out: &mut Toom4NeonZ,
    j_base: usize,
    col: usize,
    n_cols: usize,
) {
    let l0 = toom3_split(c0.0);
    let l1 = toom3_split(c1.0);
    let l2 = toom3_split(c2.0);
    let l3 = toom3_split(c3.0);

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on AArch64; `l0..l3` each have 5 `i32`s so reading 4 is in bounds;
        // `out.z03` and `out.z4` have length `>= (j_base + 7) * n_cols`.
        unsafe {
            let v0 = vld1q_s32(l0.as_ptr());
            let v1 = vld1q_s32(l1.as_ptr());
            let v2 = vld1q_s32(l2.as_ptr());
            let v3 = vld1q_s32(l3.as_ptr());

            let s02 = vaddq_s32(v0, v2);
            let s13 = vaddq_s32(v1, v3);
            let p1 = vaddq_s32(s02, s13);
            let p2 = vsubq_s32(s02, s13);

            let e2 = vaddq_s32(v0, vshlq_n_s32::<2>(v2));
            let o2 = vaddq_s32(vshlq_n_s32::<1>(v1), vshlq_n_s32::<3>(v3));
            let p3 = vaddq_s32(e2, o2);
            let p4 = vsubq_s32(e2, o2);

            let p5 = vaddq_s32(
                vaddq_s32(vshlq_n_s32::<3>(v0), vshlq_n_s32::<2>(v1)),
                vaddq_s32(vshlq_n_s32::<1>(v2), v3),
            );

            let base_idx = j_base * n_cols + col;
            let z03_ptr = out.z03.as_mut_ptr();
            vst1q_s32((*z03_ptr.add(base_idx)).0.as_mut_ptr(), v0);
            vst1q_s32((*z03_ptr.add(base_idx + n_cols)).0.as_mut_ptr(), p1);
            vst1q_s32((*z03_ptr.add(base_idx + 2 * n_cols)).0.as_mut_ptr(), p2);
            vst1q_s32((*z03_ptr.add(base_idx + 3 * n_cols)).0.as_mut_ptr(), p3);
            vst1q_s32((*z03_ptr.add(base_idx + 4 * n_cols)).0.as_mut_ptr(), p4);
            vst1q_s32((*z03_ptr.add(base_idx + 5 * n_cols)).0.as_mut_ptr(), p5);
            vst1q_s32((*z03_ptr.add(base_idx + 6 * n_cols)).0.as_mut_ptr(), v3);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut p = [[0i32; 4]; 7];
        for k in 0..4 {
            let (a0, a1, a2, a3) = (l0[k], l1[k], l2[k], l3[k]);
            let s02 = a0 + a2;
            let s13 = a1 + a3;
            let e2 = a0 + (a2 << 2);
            let o2 = (a1 << 1) + (a3 << 3);
            p[0][k] = a0;
            p[1][k] = s02 + s13;
            p[2][k] = s02 - s13;
            p[3][k] = e2 + o2;
            p[4][k] = e2 - o2;
            p[5][k] = (a0 << 3) + (a1 << 2) + (a2 << 1) + a3;
            p[6][k] = a3;
        }
        for pt in 0..7 {
            out.z03[(j_base + pt) * n_cols + col] = Vec4I32(p[pt]);
        }
    }

    let (t0, t1, t2, t3) = (l0[4], l1[4], l2[4], l3[4]);
    let ts02 = t0 + t2;
    let ts13 = t1 + t3;
    let te2 = t0 + (t2 << 2);
    let to2 = (t1 << 1) + (t3 << 3);
    let base_idx = j_base * n_cols + col;
    out.z4[base_idx] = t0;
    out.z4[base_idx + n_cols] = ts02 + ts13;
    out.z4[base_idx + 2 * n_cols] = ts02 - ts13;
    out.z4[base_idx + 3 * n_cols] = te2 + to2;
    out.z4[base_idx + 4 * n_cols] = te2 - to2;
    out.z4[base_idx + 5 * n_cols] = (t0 << 3) + (t1 << 2) + (t2 << 1) + t3;
    out.z4[base_idx + 6 * n_cols] = t3;
}

/// 4-row Toom-3 multiply-accumulate directly into a persistent `Panel4Acc` using NEON
/// `smlal`/`smlal2` on AArch64 (portable fallback elsewhere).
///
/// Loads `v21..v30` from `acc`, unrolls 2 columns per iteration (8 64x64 products in 31
/// instructions = 20 `smlal`/`smlal2` + 8 loads + 3 loop ops), and stores `v21..v30` back.
/// Zero callee-saved NEON registers touched (`v8..v15` untouched); zero reductions per block.
#[inline(always)]
fn dot4_toom3_neon_acc(a: &[Panel4Limbs], z03: &[Vec4I32], z4: &[i32], acc: &mut Panel4Acc) {
    let n = a.len();
    debug_assert_eq!(n, z03.len());
    debug_assert_eq!(n, z4.len());

    #[cfg(target_arch = "aarch64")]
    {
        let pairs = n >> 1;
        if pairs > 0 {
            let ap = a.as_ptr() as *const u8;
            let z03p = z03.as_ptr() as *const u8;
            let z4p = z4.as_ptr() as *const u8;
            let accp = acc.0.as_mut_ptr() as *mut u8;
            let cnt = pairs;
            // SAFETY: `a` has `n >= 2 * pairs` 16B-aligned 80B elements, `z03` has `n` 16B-aligned
            // 16B elements, `z4` has `n` 4B elements, and `acc.0` is 16B-aligned 160B read-write.
            // Only caller-saved NEON registers `v0..v7` and `v16..v30` are clobbered.
            unsafe {
                core::arch::asm!(
                    "ldp q21, q22, [{accp}]",
                    "ldp q23, q24, [{accp}, #32]",
                    "ldp q25, q26, [{accp}, #64]",
                    "ldp q27, q28, [{accp}, #96]",
                    "ldp q29, q30, [{accp}, #128]",
                    "2:",
                    "ldp q0, q1, [{z03p}], #32",
                    "ldp q3, q4, [{ap}]",
                    "ldp q5, q6, [{ap}, #32]",
                    "ldr q7, [{ap}, #64]",
                    "ldr d2, [{z4p}], #8",
                    "smlal  v21.2d, v3.2s, v0.s[0]",
                    "smlal2 v22.2d, v3.4s, v0.s[0]",
                    "ldp q16, q17, [{ap}, #80]",
                    "smlal  v23.2d, v4.2s, v0.s[1]",
                    "smlal2 v24.2d, v4.4s, v0.s[1]",
                    "ldp q18, q19, [{ap}, #112]",
                    "smlal  v25.2d, v5.2s, v0.s[2]",
                    "smlal2 v26.2d, v5.4s, v0.s[2]",
                    "ldr q20, [{ap}, #144]",
                    "smlal  v27.2d, v6.2s, v0.s[3]",
                    "smlal2 v28.2d, v6.4s, v0.s[3]",
                    "add {ap}, {ap}, #160",
                    "smlal  v29.2d, v7.2s, v2.s[0]",
                    "smlal2 v30.2d, v7.4s, v2.s[0]",
                    "smlal  v21.2d, v16.2s, v1.s[0]",
                    "smlal2 v22.2d, v16.4s, v1.s[0]",
                    "smlal  v23.2d, v17.2s, v1.s[1]",
                    "smlal2 v24.2d, v17.4s, v1.s[1]",
                    "smlal  v25.2d, v18.2s, v1.s[2]",
                    "smlal2 v26.2d, v18.4s, v1.s[2]",
                    "smlal  v27.2d, v19.2s, v1.s[3]",
                    "smlal2 v28.2d, v19.4s, v1.s[3]",
                    "smlal  v29.2d, v20.2s, v2.s[1]",
                    "smlal2 v30.2d, v20.4s, v2.s[1]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q21, q22, [{accp}]",
                    "stp q23, q24, [{accp}, #32]",
                    "stp q25, q26, [{accp}, #64]",
                    "stp q27, q28, [{accp}, #96]",
                    "stp q29, q30, [{accp}, #128]",
                    ap = inout(reg) ap => _,
                    z03p = inout(reg) z03p => _,
                    z4p = inout(reg) z4p => _,
                    accp = in(reg) accp,
                    cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _, out("v30") _,
                    options(nostack),
                );
            }
        }
        if (n & 1) != 0 {
            let av = &a[n - 1].0;
            let zv = &z03[n - 1].0;
            let z4v = z4[n - 1] as i64;
            for r in 0..4 {
                acc.0[r] += (av[0][r] as i64) * (zv[0] as i64);
                acc.0[4 + r] += (av[1][r] as i64) * (zv[1] as i64);
                acc.0[8 + r] += (av[2][r] as i64) * (zv[2] as i64);
                acc.0[12 + r] += (av[3][r] as i64) * (zv[3] as i64);
                acc.0[16 + r] += (av[4][r] as i64) * z4v;
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for col in 0..n {
            let av = &a[col].0;
            let zv = &z03[col].0;
            let z4v = z4[col] as i64;
            for r in 0..4 {
                acc.0[r] += (av[0][r] as i64) * (zv[0] as i64);
                acc.0[4 + r] += (av[1][r] as i64) * (zv[1] as i64);
                acc.0[8 + r] += (av[2][r] as i64) * (zv[2] as i64);
                acc.0[12 + r] += (av[3][r] as i64) * (zv[3] as i64);
                acc.0[16 + r] += (av[4][r] as i64) * z4v;
            }
        }
    }
}

/// Accumulate `sum_{col=0..n_cols} A[row][col] * z_neon[j][col]` directly into a persistent
/// `Toom4NeonAcc` without per-block Toom-3 interpolation or modular reduction.
pub fn mac_block_toom4_neon_acc(
    a_blk: &Toom4NeonBlockA,
    z_neon: &Toom4NeonZ,
    n_cols: usize,
    acc: &mut Toom4NeonAcc,
) {
    let kappa = a_blk.kappa;
    debug_assert_eq!(acc.kappa, kappa);
    debug_assert!(n_cols <= a_blk.stride);
    if n_cols == 0 {
        return;
    }

    let n_groups = a_blk.n_groups;
    let stride = a_blk.stride;
    let rem = kappa - n_groups * 4;
    for j in 0..TOOM4_POINTS {
        let z03_j = &z_neon.z03[j * n_cols..(j + 1) * n_cols];
        let z4_j = &z_neon.z4[j * n_cols..(j + 1) * n_cols];
        for g in 0..n_groups {
            let a_start = (j * n_groups + g) * stride;
            let a_jg = &a_blk.panels4[a_start..a_start + n_cols];
            dot4_toom3_neon_acc(a_jg, z03_j, z4_j, &mut acc.panels4[j * n_groups + g]);
        }

        for tr in 0..rem {
            let a_start = (j * rem + tr) * stride;
            let a_jr = &a_blk.tail[a_start..a_start + n_cols];
            let dst = &mut acc.tail[j * rem + tr];
            for col in 0..n_cols {
                let av = &a_jr[col];
                let zv = &z03_j[col].0;
                dst[0] += (av[0] as i64) * (zv[0] as i64);
                dst[1] += (av[1] as i64) * (zv[1] as i64);
                dst[2] += (av[2] as i64) * (zv[2] as i64);
                dst[3] += (av[3] as i64) * (zv[3] as i64);
                dst[4] += (av[4] as i64) * (z4_j[col] as i64);
            }
        }
    }
}

/// Evaluate `z_blk` (`RqNtt` slice) into `z_neon` using split-first NEON Toom-4 and accumulate
/// into a persistent `Toom4NeonAcc`.
pub fn mac_block_toom4_neon_into_acc(
    a_blk: &Toom4NeonBlockA,
    z_blk: &[RqNtt],
    z_neon: &mut Toom4NeonZ,
    acc: &mut Toom4NeonAcc,
) {
    let n_cols = z_blk.len();
    if n_cols == 0 {
        return;
    }
    z_neon.ensure(n_cols);
    for (col, z) in z_blk.iter().enumerate() {
        for s in 0..16 {
            let base = s * 4;
            eval_slot_split_first_into_neon(
                z.0[base], z.0[base + 1], z.0[base + 2], z.0[base + 3], z_neon, s * 7, col, n_cols,
            );
        }
    }
    mac_block_toom4_neon_acc(a_blk, z_neon, n_cols, acc);
}

// ============================================================================
// 2-Prime 28-Bit Complete 64-Point CRT-NTT Camera MAC Kernel
// ============================================================================
//
// Exploits the 8-bit pixel range (`z_c[k] in [0, 255]`) to replace the 4-layer
// incomplete 64-bit NTT + 7-point Toom-4 x 5-point Toom-3 (280 `smlal`s per ring
// product, ~7000 insns per pixel NTT) with a COMPLETE 6-layer 64-point 32-bit NTT
// over two 28-bit NTT-friendly primes `P1 = 214_745_473` (`128 * 1_677_699 + 1`),
// `P2 = 214_744_961` (`128 * 1_677_695 + 1`), both satisfying `128 | (P_i - 1)`:
//
//   - Split each centered 64-bit matrix entry `A_c[k] in [-P/2, P/2]` into two
//     balanced signed 32-bit limbs `a0 + a1 * 2^32` (`|a0| <= 2^31`, `|a1| < 2^31`).
//   - Over `CRT2_FLUSH_COLS = 512` columns with raw `u8` pixels `[0, 255]`:
//       * Exact negacyclic sum per limb: `<= 512 * 64 * 2^31 * 255 = 1.794e16`
//         `< 2.306e16 = (P1 * P2) / 2` (1.28x CRT margin; no pixel centering needed).
//       * Pointwise `i64` accumulator per `(prime, slot)`:
//         `<= 512 * ((P1 - 1) / 2)^2 = 5.903e18 < 9.223e18 = i64::MAX` (1.56x margin).
//   - MAC work drops from 280 to 128 `smlal`/`smlal2` instructions per ring product
//     (2.19x fewer on BOTH Neoverse-N1 and Cortex-A35's 64-bit NEON datapath).
//   - All `2 * 12 = 24` `(row, limb)` accumulators for `kappa = 12` stay live in
//     12 caller-saved NEON registers (`v20..v31`) across the entire column block,
//     sharing one `ldr q` of 4 columns of `z` across all 24 accumulators (64 insns
//     for 96 MACs, >= 10-insn load-to-use and 15-insn acc-to-acc spacing for A35).
//   - Forward/inverse 64-point 32-bit NTT uses 3-instruction NEON `vqrdmulhq_s32`
//     Barrett butterflies (~350 NEON insns per prime, >10x smaller than 64-bit NTT).

pub mod crt2 {
    use crate::field::{F, P};
    use crate::ring::{Rq, D};

    // Two 28-bit NTT primes (`128 | (P_i - 1)`) chosen immediately below `2^31 / 10 = 214_748_364`
    // so `bhi = round(2^31 / P_i) = 10` has relative error < 1.6e-4: a single 2-instruction
    // Barrett reduction `x - sqrdmulh(x, 10) * P_i` lands within +/-3 of `P_i / 2` for every
    // `|x| <= 7 * P_i` (no branch or conditional clamp needed).
    pub const P1: i32 = 214_745_473;
    pub const PSI1: u64 = 208_632_535;
    pub const P2: i32 = 214_744_961;
    pub const PSI2: u64 = 169_988_417;
    const HALF_P1: i32 = P1 / 2;
    const HALF_P2: i32 = P2 / 2;
    // `2^32 = 20 * P_i + C_i`: `C1 = 57_836`, `C2 = 68_076` (both < 2^17).
    const C1_POW32: i32 = ((1u64 << 32) % (P1 as u64)) as i32;
    const C2_POW32: i32 = ((1u64 << 32) % (P2 as u64)) as i32;
    const M_CRT: u64 = (P1 as u64) * (P2 as u64);
    const M_CRT_HALF: u64 = M_CRT / 2;
    const INV_P1_MOD_P2: u64 = 160_639_297;
    // Centered inverse of P1 mod P2: `INV_P1_MOD_P2 - P2 = -54_105_664` (`|INV_C| < 0.252 * P2`),
    // paired with its `SQRDMULH` multiplier `round((INV_C << 31) / P2) = -541_065_216`
    // (since `512 * INV_C == 1 - 129 * P2`, `(INV_C << 31) / P2 = -129 * 2^22 + 2^22 / P2 = -541_065_215.9805`).
    const INV_P1_MOD_P2_C: i32 = (INV_P1_MOD_P2 as i64 - P2 as i64) as i32;
    const INV_P1_MOD_P2_HI: i32 = twiddle_hi(INV_P1_MOD_P2_C, P2);

    const HALF_P_GOLD: u64 = (P - 1) / 2;
    const EPSILON_GOLD: u64 = (1u64 << 32) + 31; // 2^64 mod P
    #[cfg(test)]
    const CRT_I128_BIAS: i128 = (1i128 << 62) * (P as i128);

    /// Flush interval in columns: guarantees both `|acc_i64| < 5.91e18 < i64::MAX` and exact
    /// signed CRT recovery (`|sum| < 1.80e16 < (P1 * P2) / 2`) for raw `u8` pixels `[0, 255]`.
    pub const CRT2_FLUSH_COLS: usize = 512;

    /// Total NTT slots across both primes (`64` for `P1` followed by `64` for `P2`).
    pub const CRT2_SLOTS: usize = 2 * D;

    /// Stage timing breakdown collected inside a CRT2 inner-commitment kernel when `vtime` is active.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Crt2KernelTimings {
        pub a_exp_s: f64,
        pub work_s: f64,
        pub z_fwd_s: f64,
        pub mac_s: f64,
        pub flush_s: f64,
    }

    /// Contiguous main-thread scratch allocation for CRT2 commitment and small-witness kernels.
    ///
    /// On 64-bit Linux (outside `mem-trace`), allocations of at least `1 MiB` are mapped directly
    /// with `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` and unmapped on `Drop` via `munmap`. Pages are
    /// demand-zeroed on first touch by the workers that write them and returned directly to the
    /// kernel on drop, avoiding serial main-thread zero-fills, avoiding faulting untouched slices,
    /// and keeping the C allocator's dynamic mmap threshold uninflated so per-thread arenas do not
    /// retain freed multi-megabyte buffers. Smaller allocations and other targets use `std::alloc`.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    struct ScratchBuf<T: Copy> {
        ptr: core::ptr::NonNull<T>,
        len: usize,
        #[cfg_attr(
            not(all(
                target_os = "linux",
                not(feature = "mem-trace"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            )),
            allow(dead_code)
        )]
        mmap_bytes: usize,
    }

    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    impl<T: Copy> ScratchBuf<T> {
        fn alloc_inner(len: usize, zeroed: bool) -> Self {
            const {
                assert!(core::mem::size_of::<T>() > 0);
                assert!(core::mem::align_of::<T>() <= 4096);
                assert!(!core::mem::needs_drop::<T>());
            }
            if len == 0 {
                return Self {
                    ptr: core::ptr::NonNull::dangling(),
                    len: 0,
                    mmap_bytes: 0,
                };
            }
            let layout =
                std::alloc::Layout::array::<T>(len).expect("ScratchBuf size overflows isize");
            #[cfg(all(
                target_os = "linux",
                not(feature = "mem-trace"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                const SCRATCH_MMAP_MIN_BYTES: usize = 1 << 20;
                const PROT_RW: i32 = 0x1 | 0x2;
                const MAP_PRIV_ANON: i32 = 0x02 | 0x20;
                extern "C" {
                    fn mmap(
                        addr: *mut core::ffi::c_void,
                        len: usize,
                        prot: i32,
                        flags: i32,
                        fd: i32,
                        offset: i64,
                    ) -> *mut core::ffi::c_void;
                }
                let bytes = layout.size();
                if bytes >= SCRATCH_MMAP_MIN_BYTES {
                    // SAFETY: anonymous private mapping with `fd = -1, offset = 0` creates fresh
                    // zero-filled pages without aliasing existing memory.
                    let raw = unsafe {
                        mmap(
                            core::ptr::null_mut(),
                            bytes,
                            PROT_RW,
                            MAP_PRIV_ANON,
                            -1,
                            0,
                        )
                    };
                    if raw != usize::MAX as *mut core::ffi::c_void && !raw.is_null() {
                        // SAFETY: `raw` is non-null and page-aligned (`>= 4096 >= align_of::<T>()`).
                        return Self {
                            ptr: unsafe { core::ptr::NonNull::new_unchecked(raw as *mut T) },
                            len,
                            mmap_bytes: bytes,
                        };
                    }
                }
            }
            // SAFETY: `layout` has non-zero size; null return is handled below.
            let raw = unsafe {
                if zeroed {
                    std::alloc::alloc_zeroed(layout)
                } else {
                    std::alloc::alloc(layout)
                }
            } as *mut T;
            if raw.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: `raw` is non-null and aligned for `T`.
            Self {
                ptr: unsafe { core::ptr::NonNull::new_unchecked(raw) },
                len,
                mmap_bytes: 0,
            }
        }

        /// Allocate `len` elements without eagerly initializing heap-backed memory; callers must
        /// initialize every element they read.
        #[inline]
        pub(self) fn new_uninit(len: usize) -> Self {
            Self::alloc_inner(len, false)
        }

        /// Allocate `len` elements initialized to the all-zero byte pattern.
        ///
        /// # Safety
        /// All-zero bytes must be a valid representation of `T`.
        #[allow(dead_code)]
        #[inline]
        pub(self) unsafe fn new_zeroed(len: usize) -> Self {
            Self::alloc_inner(len, true)
        }

        #[inline]
        pub(self) fn as_mut_ptr(&mut self) -> *mut T {
            self.ptr.as_ptr()
        }
    }

    impl<T: Copy> Drop for ScratchBuf<T> {
        fn drop(&mut self) {
            if self.len == 0 {
                return;
            }
            #[cfg(all(
                target_os = "linux",
                not(feature = "mem-trace"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if self.mmap_bytes != 0 {
                extern "C" {
                    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
                }
                // SAFETY: `self.ptr` and `self.mmap_bytes` came from `mmap` in `alloc_inner`.
                unsafe {
                    let _ = munmap(self.ptr.as_ptr() as *mut core::ffi::c_void, self.mmap_bytes);
                }
                return;
            }
            let layout =
                std::alloc::Layout::array::<T>(self.len).expect("valid ScratchBuf layout");
            // SAFETY: `self.ptr` came from `std::alloc::alloc` or `alloc_zeroed` with `layout`.
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }

    const fn pow_mod(mut base: u64, mut exp: u64, m: u64) -> u64 {
        let mut acc = 1u64;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = (acc * base) % m;
            }
            base = (base * base) % m;
            exp >>= 1;
        }
        acc
    }

    const fn bitrev6(x: usize) -> usize {
        let mut r = 0usize;
        let mut i = 0;
        while i < 6 {
            r = (r << 1) | ((x >> i) & 1);
            i += 1;
        }
        r
    }

    const fn center_u64(x: u64, p: i32) -> i32 {
        let pu = p as u64;
        let r = x % pu;
        if r > (pu / 2) {
            (r as i64 - pu as i64) as i32
        } else {
            r as i32
        }
    }

    const fn round_div_p(num: i64, p: i64) -> i32 {
        if num >= 0 {
            ((num + p / 2) / p) as i32
        } else {
            ((num - p / 2) / p) as i32
        }
    }

    const fn twiddle_hi(wc: i32, p: i32) -> i32 {
        round_div_p((wc as i64) << 31, p as i64)
    }

    /// 16-byte-aligned 7-twiddle packet for a 3-layer radix-8 NEON butterfly pass:
    /// `w01 = [w0, w1a, w1b, p]`, `whi01 = [whi0, whi1a, whi1b, bhi]`,
    /// `w2 = [w2a, w2b, w2c, w2d]`, `whi2 = [whi2a, whi2b, whi2c, whi2d]`.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Radix8Twiddles {
        w01: [i32; 4],
        whi01: [i32; 4],
        w2: [i32; 4],
        whi2: [i32; 4],
    }

    /// 64-byte scalar-paired radix-8 twiddle packet for single-instruction `ldp w, w` loads:
    /// `pairs = [[w0, whi0], [w1a, whi1a], [w1b, whi1b], [w2a, whi2a], [w2b, whi2b], [w2c, whi2c], [w2d, whi2d]]`,
    /// followed by `[p, 0]` at byte offset 56.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct ScalarR8Twiddles {
        pairs: [[i32; 2]; 7],
        p: i32,
        _pad: i32,
    }

    impl ScalarR8Twiddles {
        const ZERO: Self = Self {
            pairs: [[0; 2]; 7],
            p: 0,
            _pad: 0,
        };

        const fn from_r8(tw: Radix8Twiddles) -> Self {
            Self {
                pairs: [
                    [tw.w01[0], tw.whi01[0]],
                    [tw.w01[1], tw.whi01[1]],
                    [tw.w01[2], tw.whi01[2]],
                    [tw.w2[0], tw.whi2[0]],
                    [tw.w2[1], tw.whi2[1]],
                    [tw.w2[2], tw.whi2[2]],
                    [tw.w2[3], tw.whi2[3]],
                ],
                p: tw.w01[3],
                _pad: 0,
            }
        }
    }

    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    struct NttTables {
        p: i32,
        half: i32,
        bhi: i32,
        fwd_w: [i32; 64],
        fwd_whi: [i32; 64],
        inv_w: [i32; 64],
        inv_whi: [i32; 64],
        inv64_w: i32,
        inv64_whi: i32,
        inv0_w: i32,
        inv0_whi: i32,
        // Pre-packed layer-4 / layer-5 twiddles for single-block NEON forward NTT.
        fwd_l4_w: [[i32; 4]; 8],
        fwd_l4_whi: [[i32; 4]; 8],
        fwd_l5_w: [[i32; 4]; 8],
        fwd_l5_whi: [[i32; 4]; 8],
        // Pre-packed layer-1 twiddles for single-block NEON inverse NTT.
        inv_l1_w: [[i32; 4]; 8],
        inv_l1_whi: [[i32; 4]; 8],
        // Pre-packed radix-8 twiddle packets for 4-block batched NEON forward NTT:
        // pass1 covers layers 0..2; pass2[b] covers layers 3..5 for sub-block b in 0..8.
        r8_pass1: Radix8Twiddles,
        r8_pass2: [Radix8Twiddles; 8],
        r8_pass1_sc: ScalarR8Twiddles,
        r8_pass2_sc: [ScalarR8Twiddles; 8],
    }

    const fn build_ntt_tables(p: i32, psi: u64) -> NttTables {
        let pu = p as u64;
        let bhi = round_div_p(1i64 << 31, p as i64);
        let mut fwd_w = [0i32; 64];
        let mut fwd_whi = [0i32; 64];
        let mut inv_w = [0i32; 64];
        let mut inv_whi = [0i32; 64];
        let mut k = 1usize;
        while k < 64 {
            let e = bitrev6(k) as u64;
            let w = pow_mod(psi, e, pu);
            let wi = pow_mod(w, pu - 2, pu);
            let wc = center_u64(w, p);
            let wic = center_u64(wi, p);
            fwd_w[k] = wc;
            fwd_whi[k] = twiddle_hi(wc, p);
            inv_w[k] = wic;
            inv_whi[k] = twiddle_hi(wic, p);
            k += 1;
        }
        let inv64 = pow_mod(64, pu - 2, pu);
        let inv64_w = center_u64(inv64, p);
        let inv64_whi = twiddle_hi(inv64_w, p);
        let w0_inv = pow_mod(psi, 128 - 32, pu);
        let inv0_w = center_u64((inv64 * w0_inv) % pu, p);
        let inv0_whi = twiddle_hi(inv0_w, p);

        let mut fwd_l4_w = [[0i32; 4]; 8];
        let mut fwd_l4_whi = [[0i32; 4]; 8];
        let mut fwd_l5_w = [[0i32; 4]; 8];
        let mut fwd_l5_whi = [[0i32; 4]; 8];
        let mut inv_l1_w = [[0i32; 4]; 8];
        let mut inv_l1_whi = [[0i32; 4]; 8];
        let r8_pass1 = Radix8Twiddles {
            w01: [fwd_w[1], fwd_w[2], fwd_w[3], p],
            whi01: [fwd_whi[1], fwd_whi[2], fwd_whi[3], bhi],
            w2: [fwd_w[4], fwd_w[5], fwd_w[6], fwd_w[7]],
            whi2: [fwd_whi[4], fwd_whi[5], fwd_whi[6], fwd_whi[7]],
        };
        let mut r8_pass2 = [Radix8Twiddles {
            w01: [0; 4],
            whi01: [0; 4],
            w2: [0; 4],
            whi2: [0; 4],
        }; 8];
        let r8_pass1_sc = ScalarR8Twiddles::from_r8(r8_pass1);
        let mut r8_pass2_sc = [ScalarR8Twiddles::ZERO; 8];
        let mut b = 0usize;
        while b < 8 {
            let k4 = 16 + 2 * b;
            fwd_l4_w[b] = [fwd_w[k4], fwd_w[k4], fwd_w[k4 + 1], fwd_w[k4 + 1]];
            fwd_l4_whi[b] = [fwd_whi[k4], fwd_whi[k4], fwd_whi[k4 + 1], fwd_whi[k4 + 1]];
            inv_l1_w[b] = [inv_w[k4], inv_w[k4], inv_w[k4 + 1], inv_w[k4 + 1]];
            inv_l1_whi[b] = [inv_whi[k4], inv_whi[k4], inv_whi[k4 + 1], inv_whi[k4 + 1]];
            let k5 = 32 + 4 * b;
            fwd_l5_w[b] = [fwd_w[k5], fwd_w[k5 + 2], fwd_w[k5 + 1], fwd_w[k5 + 3]];
            fwd_l5_whi[b] = [fwd_whi[k5], fwd_whi[k5 + 2], fwd_whi[k5 + 1], fwd_whi[k5 + 3]];
            r8_pass2[b] = Radix8Twiddles {
                w01: [fwd_w[8 + b], fwd_w[16 + 2 * b], fwd_w[17 + 2 * b], p],
                whi01: [fwd_whi[8 + b], fwd_whi[16 + 2 * b], fwd_whi[17 + 2 * b], bhi],
                w2: [fwd_w[k5], fwd_w[k5 + 1], fwd_w[k5 + 2], fwd_w[k5 + 3]],
                whi2: [fwd_whi[k5], fwd_whi[k5 + 1], fwd_whi[k5 + 2], fwd_whi[k5 + 3]],
            };
            r8_pass2_sc[b] = ScalarR8Twiddles::from_r8(r8_pass2[b]);
            b += 1;
        }

        NttTables {
            p,
            half: p / 2,
            bhi,
            fwd_w,
            fwd_whi,
            inv_w,
            inv_whi,
            inv64_w,
            inv64_whi,
            inv0_w,
            inv0_whi,
            fwd_l4_w,
            fwd_l4_whi,
            fwd_l5_w,
            fwd_l5_whi,
            inv_l1_w,
            inv_l1_whi,
            r8_pass1,
            r8_pass2,
            r8_pass1_sc,
            r8_pass2_sc,
        }
    }

    static T1: NttTables = build_ntt_tables(P1, PSI1);
    static T2: NttTables = build_ntt_tables(P2, PSI2);

    /// Constant-time 64-bit mask from a carry or borrow flag: `0` for `false`, `u64::MAX` for
    /// `true`. The optimization barrier keeps the backend from folding `mask & C` into a select
    /// that lowers to a conditional jump on x86-64.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn ct_mask_u64(flag: bool) -> u64 {
        core::hint::black_box(0u64.wrapping_sub(flag as u64))
    }

    /// Constant-time sign mask of a signed 32-bit integer: `0` for `x >= 0`, `-1` for `x < 0`.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn ct_sign_mask_i32(x: i32) -> i32 {
        core::hint::black_box(x >> 31)
    }

    /// Constant-time sign mask of a signed 64-bit integer: `0` for `x >= 0`, `u64::MAX` for `x < 0`.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn ct_sign_mask_i64(x: i64) -> u64 {
        core::hint::black_box((x >> 63) as u64)
    }

    /// Exact ARMv8 `SQRDMULH` semantics: `round((a * b) / 2^31)` for `|b| <= 2^30`.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn sqrdmulh_s32(a: i32, b: i32) -> i32 {
        (((a as i64) * (b as i64) + (1i64 << 30)) >> 31) as i32
    }

    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn mul_twiddle_scalar(a: i32, wc: i32, whi: i32, p: i32) -> i32 {
        let q = sqrdmulh_s32(a, whi);
        a.wrapping_mul(wc).wrapping_sub(q.wrapping_mul(p))
    }

    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn barrett_center_scalar(a: i32, p: i32, half: i32, bhi: i32) -> i32 {
        let q = sqrdmulh_s32(a, bhi);
        let mut r = a.wrapping_sub(q.wrapping_mul(p));
        r = r.wrapping_sub(ct_sign_mask_i32(half.wrapping_sub(r)) & p);
        r = r.wrapping_add(ct_sign_mask_i32(r.wrapping_add(half)) & p);
        r
    }

    /// Forward 64-point negacyclic NTT mod `t.p`, outputting centered residues in `[-(p-1)/2, (p-1)/2]`.
    #[cfg(target_arch = "aarch64")]
    fn ntt_fwd_64(x: &mut [i32; D], t: &NttTables, reduce_input: bool) {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on AArch64; `x` has 64 `i32`s = 16 `int32x4_t` vectors.
        unsafe {
            let v_p = vdupq_n_s32(t.p);
            let v_p_u32 = vreinterpretq_u32_s32(v_p);
            let v_half = vdupq_n_s32(t.half);
            let v_neg_half = vdupq_n_s32(-t.half);
            let v_bhi = vdupq_n_s32(t.bhi);

            let mut v = [vdupq_n_s32(0); 16];
            for i in 0..16 {
                let mut cur = vld1q_s32(x.as_ptr().add(i * 4));
                if reduce_input {
                    let q = vqrdmulhq_s32(cur, v_bhi);
                    cur = vmlsq_s32(cur, q, v_p);
                }
                v[i] = cur;
            }

            #[inline(always)]
            unsafe fn bfly(
                u: &mut int32x4_t,
                lo: &mut int32x4_t,
                w: int32x4_t,
                whi: int32x4_t,
                v_p: int32x4_t,
            ) {
                let a = *lo;
                let q = vqrdmulhq_s32(a, whi);
                let prod = vmulq_s32(a, w);
                let tr = vmlsq_s32(prod, q, v_p);
                let uv = *u;
                *u = vaddq_s32(uv, tr);
                *lo = vsubq_s32(uv, tr);
            }

            // Layer 0: half = 32 (8 vectors), k = 1
            let w0 = vdupq_n_s32(t.fwd_w[1]);
            let whi0 = vdupq_n_s32(t.fwd_whi[1]);
            for j in 0..8 {
                let (head, tail) = v.split_at_mut(8);
                bfly(&mut head[j], &mut tail[j], w0, whi0, v_p);
            }

            // Layer 1: half = 16 (4 vectors), k = 2, 3
            for b in 0..2 {
                let w = vdupq_n_s32(t.fwd_w[2 + b]);
                let whi = vdupq_n_s32(t.fwd_whi[2 + b]);
                let base = b * 8;
                for j in 0..4 {
                    let mut u = v[base + j];
                    let mut lo = v[base + j + 4];
                    bfly(&mut u, &mut lo, w, whi, v_p);
                    v[base + j] = u;
                    v[base + j + 4] = lo;
                }
            }

            // Layer 2: half = 8 (2 vectors), k = 4..8
            for b in 0..4 {
                let w = vdupq_n_s32(t.fwd_w[4 + b]);
                let whi = vdupq_n_s32(t.fwd_whi[4 + b]);
                let base = b * 4;
                for j in 0..2 {
                    let mut u = v[base + j];
                    let mut lo = v[base + j + 2];
                    bfly(&mut u, &mut lo, w, whi, v_p);
                    v[base + j] = u;
                    v[base + j + 2] = lo;
                }
            }

            // Layer 3: half = 4 (1 vector), k = 8..16
            for b in 0..8 {
                let w = vdupq_n_s32(t.fwd_w[8 + b]);
                let whi = vdupq_n_s32(t.fwd_whi[8 + b]);
                let base = b * 2;
                let mut u = v[base];
                let mut lo = v[base + 1];
                bfly(&mut u, &mut lo, w, whi, v_p);
                v[base] = u;
                v[base + 1] = lo;
            }

            // Fused Layer 4 (half = 2) + Layer 5 (half = 1) + final centered Barrett reduction.
            for b in 0..8 {
                let va = v[b * 2];
                let vb = v[b * 2 + 1];
                // u4 = [x0, x1, x4, x5], lo4 = [x2, x3, x6, x7]
                let mut u4 = vreinterpretq_s32_s64(vtrn1q_s64(
                    vreinterpretq_s64_s32(va),
                    vreinterpretq_s64_s32(vb),
                ));
                let mut lo4 = vreinterpretq_s32_s64(vtrn2q_s64(
                    vreinterpretq_s64_s32(va),
                    vreinterpretq_s64_s32(vb),
                ));
                let w4 = vld1q_s32(t.fwd_l4_w[b].as_ptr());
                let whi4 = vld1q_s32(t.fwd_l4_whi[b].as_ptr());
                bfly(&mut u4, &mut lo4, w4, whi4, v_p);

                // u5 = [y0, y4, y2, y6], lo5 = [y1, y5, y3, y7]
                let mut u5 = vuzp1q_s32(u4, lo4);
                let mut lo5 = vuzp2q_s32(u4, lo4);
                let w5 = vld1q_s32(t.fwd_l5_w[b].as_ptr());
                let whi5 = vld1q_s32(t.fwd_l5_whi[b].as_ptr());
                bfly(&mut u5, &mut lo5, w5, whi5, v_p);

                // Re-interleave into [z0, z1, z2, z3] and [z4, z5, z6, z7].
                let p0 = vzip1q_s32(u5, lo5); // [z0, z1, z4, z5]
                let p1 = vzip2q_s32(u5, lo5); // [z2, z3, z6, z7]
                let r0 = vreinterpretq_s32_s64(vtrn1q_s64(
                    vreinterpretq_s64_s32(p0),
                    vreinterpretq_s64_s32(p1),
                ));
                let r1 = vreinterpretq_s32_s64(vtrn2q_s64(
                    vreinterpretq_s64_s32(p0),
                    vreinterpretq_s64_s32(p1),
                ));

                // Final centered reduction into [-(p-1)/2, +(p-1)/2].
                let q0 = vqrdmulhq_s32(r0, v_bhi);
                let c0 = vmlsq_s32(r0, q0, v_p);
                let c0 = vsubq_s32(c0, vreinterpretq_s32_u32(vandq_u32(vcgtq_s32(c0, v_half), v_p_u32)));
                let c0 = vaddq_s32(c0, vreinterpretq_s32_u32(vandq_u32(vcltq_s32(c0, v_neg_half), v_p_u32)));

                let q1 = vqrdmulhq_s32(r1, v_bhi);
                let c1 = vmlsq_s32(r1, q1, v_p);
                let c1 = vsubq_s32(c1, vreinterpretq_s32_u32(vandq_u32(vcgtq_s32(c1, v_half), v_p_u32)));
                let c1 = vaddq_s32(c1, vreinterpretq_s32_u32(vandq_u32(vcltq_s32(c1, v_neg_half), v_p_u32)));

                vst1q_s32(x.as_mut_ptr().add(b * 8), c0);
                vst1q_s32(x.as_mut_ptr().add(b * 8 + 4), c1);
            }
        }
    }

    /// Portable forward 64-point negacyclic NTT mod `t.p`.
    #[cfg(not(target_arch = "aarch64"))]
    fn ntt_fwd_64(x: &mut [i32; D], t: &NttTables, reduce_input: bool) {
        if reduce_input {
            for v in x.iter_mut() {
                *v = barrett_center_scalar(*v, t.p, t.half, t.bhi);
            }
        }
        let mut k = 1usize;
        let mut half = 32usize;
        while half >= 1 {
            let mut start = 0usize;
            while start < D {
                let wc = t.fwd_w[k];
                let whi = t.fwd_whi[k];
                k += 1;
                for j in start..start + half {
                    let u = x[j];
                    let tr = mul_twiddle_scalar(x[j + half], wc, whi, t.p);
                    x[j] = u + tr;
                    x[j + half] = u - tr;
                }
                start += 2 * half;
            }
            half >>= 1;
        }
        for v in x.iter_mut() {
            *v = barrett_center_scalar(*v, t.p, t.half, t.bhi);
        }
    }

    /// Inverse 64-point Gentleman-Sande negacyclic NTT mod `t.p` outputting canonical `[0, p)`.
    ///
    /// Expects inputs in `[-(p-1)/2, +(p-1)/2]`. Fuses layers 0..2 with a 2-instruction Barrett
    /// midpoint reduction (`vqrdmulhq_s32 + vmlsq_s32`, leaving `|x| <= 0.50007 * p`), then runs
    /// shuffle-free layers 3..5 in 16 NEON vectors with branchless canonicalization into `[0, p)`.
    #[cfg(target_arch = "aarch64")]
    fn ntt_inv_64(x: &mut [i32; D], t: &NttTables) {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on AArch64; `x` holds 64 `i32`s = 16 `int32x4_t` vectors.
        unsafe {
            let v_p = vdupq_n_s32(t.p);
            let v_p_u32 = vreinterpretq_u32_s32(v_p);
            let v_bhi = vdupq_n_s32(t.bhi);

            #[inline(always)]
            unsafe fn gs_bfly(
                u: &mut int32x4_t,
                lo: &mut int32x4_t,
                w: int32x4_t,
                whi: int32x4_t,
                v_p: int32x4_t,
            ) {
                let a = *u;
                let b = *lo;
                let diff = vsubq_s32(a, b);
                let q = vqrdmulhq_s32(diff, whi);
                let prod = vmulq_s32(diff, w);
                *u = vaddq_s32(a, b);
                *lo = vmlsq_s32(prod, q, v_p);
            }

            let mut v = [core::mem::MaybeUninit::<int32x4_t>::uninit(); 16];

            // Fused Layers 0 (half=1), 1 (half=2), 2 (half=4) + midpoint 2-insn Barrett reduction.
            // Max magnitude entering layer 2 is <= 2*p, exiting layer 2 is <= 4*p (< 2^30);
            // Barrett with `bhi = 10` reduces every lane to `|r| <= 0.50007 * p`.
            for b in 0..8 {
                let va = vld1q_s32(x.as_ptr().add(b * 8));
                let vb = vld1q_s32(x.as_ptr().add(b * 8 + 4));

                // Layer 0 (half = 1): u0 = [x0,x2,x4,x6], lo0 = [x1,x3,x5,x7].
                let mut u0 = vuzp1q_s32(va, vb);
                let mut lo0 = vuzp2q_s32(va, vb);
                let w0 = vld1q_s32(t.inv_w.as_ptr().add(32 + b * 4));
                let whi0 = vld1q_s32(t.inv_whi.as_ptr().add(32 + b * 4));
                gs_bfly(&mut u0, &mut lo0, w0, whi0, v_p);

                // Re-interleave for Layer 1 (half = 2): u1 = [y0,y1,y4,y5], lo1 = [y2,y3,y6,y7].
                let p0 = vzip1q_s32(u0, lo0);
                let p1 = vzip2q_s32(u0, lo0);
                let mut u1 = vreinterpretq_s32_s64(vtrn1q_s64(
                    vreinterpretq_s64_s32(p0),
                    vreinterpretq_s64_s32(p1),
                ));
                let mut lo1 = vreinterpretq_s32_s64(vtrn2q_s64(
                    vreinterpretq_s64_s32(p0),
                    vreinterpretq_s64_s32(p1),
                ));
                let w1 = vld1q_s32(t.inv_l1_w[b].as_ptr());
                let whi1 = vld1q_s32(t.inv_l1_whi[b].as_ptr());
                gs_bfly(&mut u1, &mut lo1, w1, whi1, v_p);

                // Re-interleave for Layer 2 (half = 4): u2 = [z0,z1,z2,z3], lo2 = [z4,z5,z6,z7].
                let mut u2 = vreinterpretq_s32_s64(vtrn1q_s64(
                    vreinterpretq_s64_s32(u1),
                    vreinterpretq_s64_s32(lo1),
                ));
                let mut lo2 = vreinterpretq_s32_s64(vtrn2q_s64(
                    vreinterpretq_s64_s32(u1),
                    vreinterpretq_s64_s32(lo1),
                ));
                let w2 = vdupq_n_s32(t.inv_w[8 + b]);
                let whi2 = vdupq_n_s32(t.inv_whi[8 + b]);
                gs_bfly(&mut u2, &mut lo2, w2, whi2, v_p);

                // Midpoint 2-instruction Barrett reduction into |r| <= 0.50007 * p.
                let q0 = vqrdmulhq_s32(u2, v_bhi);
                v[b * 2].write(vmlsq_s32(u2, q0, v_p));
                let q1 = vqrdmulhq_s32(lo2, v_bhi);
                v[b * 2 + 1].write(vmlsq_s32(lo2, q1, v_p));
            }

            // SAFETY: the loop above initialized all 16 elements of `v`.
            let mut v: [int32x4_t; 16] = core::array::from_fn(|i| v[i].assume_init());

            // Layer 3 (half = 8, 2 vectors per half), k = 4..8.
            for b in 0..4 {
                let w = vdupq_n_s32(t.inv_w[4 + b]);
                let whi = vdupq_n_s32(t.inv_whi[4 + b]);
                let base = b * 4;
                for j in 0..2 {
                    let mut u = v[base + j];
                    let mut lo = v[base + j + 2];
                    gs_bfly(&mut u, &mut lo, w, whi, v_p);
                    v[base + j] = u;
                    v[base + j + 2] = lo;
                }
            }

            // Layer 4 (half = 16, 4 vectors per half), k = 2, 3.
            for b in 0..2 {
                let w = vdupq_n_s32(t.inv_w[2 + b]);
                let whi = vdupq_n_s32(t.inv_whi[2 + b]);
                let base = b * 8;
                for j in 0..4 {
                    let mut u = v[base + j];
                    let mut lo = v[base + j + 4];
                    gs_bfly(&mut u, &mut lo, w, whi, v_p);
                    v[base + j] = u;
                    v[base + j + 4] = lo;
                }
            }

            // Layer 5 (half = 32, 8 vectors per half): scale by inv64 / inv0 and map (-p, p) -> [0, p).
            // Before layer 5, `|v[j]| <= 2.0004 * p`, so `|u +/- lo| <= 4.0008 * p < 2^30`, and
            // `|r0|, |r1| <= 0.5*p + 4.0008*p*(0.5/2^31)*p <= 0.701 * p < p`.
            let w64 = vdupq_n_s32(t.inv64_w);
            let whi64 = vdupq_n_s32(t.inv64_whi);
            let w0 = vdupq_n_s32(t.inv0_w);
            let whi0 = vdupq_n_s32(t.inv0_whi);
            for j in 0..8 {
                let u = v[j];
                let lo = v[j + 8];
                let sum = vaddq_s32(u, lo);
                let diff = vsubq_s32(u, lo);

                let q0 = vqrdmulhq_s32(sum, whi64);
                let r0 = vmlsq_s32(vmulq_s32(sum, w64), q0, v_p);
                let c0 = vaddq_s32(r0, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(r0), v_p_u32)));

                let q1 = vqrdmulhq_s32(diff, whi0);
                let r1 = vmlsq_s32(vmulq_s32(diff, w0), q1, v_p);
                let c1 = vaddq_s32(r1, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(r1), v_p_u32)));

                vst1q_s32(x.as_mut_ptr().add(j * 4), c0);
                vst1q_s32(x.as_mut_ptr().add((j + 8) * 4), c1);
            }
        }
    }

    /// Portable inverse 64-point Gentleman-Sande negacyclic NTT mod `t.p` outputting canonical `[0, p)`.
    #[cfg(not(target_arch = "aarch64"))]
    fn ntt_inv_64(x: &mut [i32; D], t: &NttTables) {
        let mut half = 1usize;
        let mut k_base = 32usize;
        while half <= 16 {
            let mut k = k_base;
            let mut start = 0usize;
            while start < D {
                let wc = t.inv_w[k];
                let whi = t.inv_whi[k];
                k += 1;
                for j in start..start + half {
                    let u = x[j];
                    let v = x[j + half];
                    x[j] = u + v;
                    x[j + half] = mul_twiddle_scalar(u - v, wc, whi, t.p);
                }
                start += 2 * half;
            }
            if half == 4 {
                for v in x.iter_mut() {
                    *v = barrett_center_scalar(*v, t.p, t.half, t.bhi);
                }
            }
            half <<= 1;
            k_base >>= 1;
        }
        for j in 0..32 {
            let u = x[j];
            let v = x[j + 32];
            let r0 = mul_twiddle_scalar(u + v, t.inv64_w, t.inv64_whi, t.p);
            let r1 = mul_twiddle_scalar(u - v, t.inv0_w, t.inv0_whi, t.p);
            x[j] = r0.wrapping_add(ct_sign_mask_i32(r0) & t.p);
            x[j + 32] = r1.wrapping_add(ct_sign_mask_i32(r1) & t.p);
        }
    }

    /// Branchless 2-prime Garner CRT reconstructing the unique centered integer in
    /// `[-M_CRT_HALF, +M_CRT_HALF]` from canonical residues `r1 in [0, P1)`, `r2 in [0, P2)`.
    ///
    /// Uses 32-bit `SQRDMULH` modular multiplication with `INV_P1_MOD_P2_C = INV_P1_MOD_P2 - P2`
    /// (`|INV_C| = 54_105_664 < 0.252 * P2`), so `|k| <= 0.5 * P2 + (P1 - 1) * (0.02 / 2^31) * P2
    /// <= 107_802_000 < P2`. One mask-add brings `k` into `[0, P2)`, a single 32x32->64 product
    /// forms `val = r1 + k * P1 in [0, M_CRT - 1] < 2^56`, and a borrow mask centers into
    /// `[-M_CRT_HALF, +M_CRT_HALF]`. Zero 64x64 multiplies, zero divisions, zero branches.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn crt_signed_i64(r1: i32, r2: i32) -> i64 {
        let d = r2.wrapping_sub(r1);
        let q = sqrdmulh_s32(d, INV_P1_MOD_P2_HI);
        let k = d.wrapping_mul(INV_P1_MOD_P2_C).wrapping_sub(q.wrapping_mul(P2));
        let k_pos = k.wrapping_add(ct_sign_mask_i32(k) & P2);
        let val = (r1 as u64).wrapping_add((k_pos as u64).wrapping_mul(P1 as u64));
        let (_, over) = M_CRT_HALF.overflowing_sub(val);
        val.wrapping_sub(ct_mask_u64(over) & M_CRT) as i64
    }

    /// Branchlessly fold `dst + s_lo + s_hi * 2^32 (mod P)` for `dst in [0, P)` and
    /// `s_lo, s_hi in [-M_CRT_HALF, +M_CRT_HALF]` (`M_CRT_HALF < 2^55`) without 128-bit arithmetic
    /// or multiplies.
    ///
    /// Writes `s_hi = hi_top * 2^32 + hi_bot` with `hi_top = s_hi >> 32 in [-5_368_552, 5_368_551]`
    /// and `hi_bot = s_hi as u32 in [0, 2^32)`. Using `2^64 == EPSILON_GOLD = 2^32 + 31 (mod P)`:
    /// `a0 = s_lo + (hi_top << 32) + ((hi_top << 5) - hi_top)` satisfies `|a0| <= 4.612e16 < 2^56`,
    /// so `a0_u = a0 + ((a0 < 0) & P)` lies in `[0, P)`. Adding `dst + a0_u + (hi_bot << 32)` with
    /// carry folding into `EPSILON_GOLD` yields `s4 < 2^64`, and one overflow-masked add of
    /// `EPSILON_GOLD` (equivalent to subtracting `P = 2^64 - EPSILON_GOLD` when `s4 >= P`)
    /// produces the canonical residue in `[0, P)`.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn combine_add_mod_p(dst: F, s_lo: i64, s_hi: i64) -> F {
        let hi_top = s_hi >> 32;
        let b0 = (s_hi as u64) << 32;
        let a0 = s_lo
            .wrapping_add(hi_top << 32)
            .wrapping_add((hi_top << 5).wrapping_sub(hi_top));
        let a0_neg = ct_sign_mask_i64(a0);
        let a0_u = (a0 as u64).wrapping_add(a0_neg & P);

        let (s1, c1) = dst.0.overflowing_add(a0_u);
        let (s2, c2) = s1.overflowing_add(b0);
        let adj = (ct_mask_u64(c1) & EPSILON_GOLD).wrapping_add(ct_mask_u64(c2) & EPSILON_GOLD);
        let (s3, c3) = s2.overflowing_add(adj);
        let s4 = s3.wrapping_add(ct_mask_u64(c3) & EPSILON_GOLD);
        let (_, ge_p) = s4.overflowing_add(EPSILON_GOLD);
        F(s4.wrapping_add(ct_mask_u64(ge_p) & EPSILON_GOLD))
    }

    /// 16-byte-aligned 24-stream (`12` rows x `2` limbs) matrix panel (`96 B`).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Panel24I32([i32; 24]);
    impl Panel24I32 {
        const ZERO: Self = Self([0i32; 24]);
    }

    /// 16-byte-aligned 8-stream (`4` rows x `2` limbs) matrix panel (`32 B`).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Panel8I32([i32; 8]);
    impl Panel8I32 {
        const ZERO: Self = Self([0i32; 8]);
    }

    /// 16-byte-aligned 24-stream `i64` accumulator (`192 B` = 12 `int64x2_t`).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Acc24I64([i64; 24]);
    impl Acc24I64 {
        const ZERO: Self = Self([0i64; 24]);
    }

    /// 16-byte-aligned 8-stream `i64` accumulator (`64 B` = 4 `int64x2_t`).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Acc8I64([i64; 8]);
    impl Acc8I64 {
        const ZERO: Self = Self([0i64; 8]);
    }

    /// 16-byte-aligned 4-column chunk of `z` NTT evaluations for one `(prime, slot)`.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct ZQuad([i32; 4]);
    impl ZQuad {
        const ZERO: Self = Self([0i32; 4]);
    }

    /// Reusable transposed pixel NTT buffer: `128` slots (`64` mod `P1`, `64` mod `P2`) x `stride`
    /// columns, 16-byte aligned per slot so `ldr q` loads 4 columns at once.
    pub struct Crt2Z {
        stride: usize,
        quads: Vec<ZQuad>,
    }

    impl Crt2Z {
        pub fn new(max_cols: usize) -> Self {
            let stride = (max_cols + 3) & !3;
            Self {
                stride,
                quads: vec![ZQuad::ZERO; CRT2_SLOTS * (stride / 4)],
            }
        }

        /// Overwrite every entry with zero through volatile stores (for buffers holding
        /// transforms of secret data).
        pub fn zeroize(&mut self) {
            for q in self.quads.iter_mut() {
                // SAFETY: `q` is a valid, aligned element of `self.quads`.
                unsafe { core::ptr::write_volatile(q, ZQuad::ZERO) };
            }
        }

        #[inline]
        fn as_slice(&self) -> &[i32] {
            // SAFETY: `ZQuad` is `#[repr(C, align(16))]` wrapping `[i32; 4]`.
            unsafe { core::slice::from_raw_parts(self.quads.as_ptr() as *const i32, self.quads.len() * 4) }
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [i32] {
            // SAFETY: `ZQuad` is `#[repr(C, align(16))]` wrapping `[i32; 4]`.
            unsafe {
                core::slice::from_raw_parts_mut(self.quads.as_mut_ptr() as *mut i32, self.quads.len() * 4)
            }
        }
    }

    /// Transform one raw `u8` pixel block (zero-padded if `< D`) into column `col` of `Crt2Z`.
    pub fn forward_u8_into_crt2(px: &[u8], out: &mut Crt2Z, col: usize) {
        let mut x1 = [0i32; D];
        let mut x2 = [0i32; D];
        let len = px.len().min(D);
        for k in 0..len {
            let b = px[k] as i32;
            x1[k] = b;
            x2[k] = b;
        }
        ntt_fwd_64(&mut x1, &T1, false);
        ntt_fwd_64(&mut x2, &T2, false);

        let stride = out.stride;
        let dst = out.as_mut_slice();
        for s in 0..D {
            dst[s * stride + col] = x1[s];
        }
        for s in 0..D {
            dst[(D + s) * stride + col] = x2[s];
        }
    }

    /// Transform one signed `i16` small-coefficient ring element (e.g., coefficients in
    /// `A_4 = {-2, -1, 0, 1}`) into column `col` of `Crt2Z`.
    ///
    /// Executes unconditionally without coefficient-dependent branches. Caller must keep
    /// `|poly[k]| <= 255` so accumulation up to `CRT2_FLUSH_COLS = 512` columns recovers exact
    /// signed integer sums via 2-prime CRT.
    pub fn forward_i16_into_crt2(poly: &[i16; D], out: &mut Crt2Z, col: usize) {
        debug_assert!(col < out.stride);
        let mut x1 = [0i32; D];
        let mut x2 = [0i32; D];
        for k in 0..D {
            let b = poly[k] as i32;
            x1[k] = b;
            x2[k] = b;
        }
        ntt_fwd_64(&mut x1, &T1, false);
        ntt_fwd_64(&mut x2, &T2, false);

        let stride = out.stride;
        let dst = out.as_mut_slice();
        for s in 0..D {
            dst[s * stride + col] = x1[s];
        }
        for s in 0..D {
            dst[(D + s) * stride + col] = x2[s];
        }
    }

    /// Pass 1 of the 4-block batched 64-point NEON forward NTT reading 32 packed `u8` bytes
    /// (`m = 0..8`, 4 lanes per `m`) directly from `u8_src` and zero-extending in registers
    /// (zero 1 KB `in_vecs` buffer, zero spills).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass1_u8_neon(u8_src: *const u8, dst: *mut ZQuad, tw: &Radix8Twiddles) {
        let twp = tw as *const Radix8Twiddles as *const u8;
        core::arch::asm!(
            "ldp q0, q1, [{twp}]",
            "ldp q2, q3, [{twp}, #32]",
            "ldp q4, q5, [{u8p}]",
            "ushll  v16.8h, v4.8b, #0",
            "ushll2 v18.8h, v4.16b, #0",
            "ushll  v20.8h, v5.8b, #0",
            "ushll2 v22.8h, v5.16b, #0",
            "ushll2 v17.4s, v16.8h, #0",
            "ushll  v16.4s, v16.4h, #0",
            "ushll2 v19.4s, v18.8h, #0",
            "ushll  v18.4s, v18.4h, #0",
            "ushll2 v21.4s, v20.8h, #0",
            "ushll  v20.4s, v20.4h, #0",
            "ushll2 v23.4s, v22.8h, #0",
            "ushll  v22.4s, v22.4h, #0",
            // Layer 0 (half = 32)
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            // Layer 1 (half = 16)
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            // Layer 2 (half = 8)
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            "str q16, [{dstp}]",
            "str q17, [{dstp}, #128]",
            "str q18, [{dstp}, #256]",
            "str q19, [{dstp}, #384]",
            "str q20, [{dstp}, #512]",
            "str q21, [{dstp}, #640]",
            "str q22, [{dstp}, #768]",
            "str q23, [{dstp}, #896]",
            u8p = in(reg) u8_src,
            dstp = in(reg) dst,
            twp = in(reg) twp,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Hybrid NEON + scalar Pass 1 for `forward_4x_u8_into_crt2`: 1 NEON radix-8 sub-block
    /// (72 V0 cycles, unpacking 32 packed `u8` bytes in registers) interleaved with 2 scalar
    /// radix-8 lanes (72 M-pipe cycles) loaded directly from the raw `u8` pixel blocks.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass1_u8_hybrid(
        u8_src: *const u8,
        dst_n: *mut ZQuad,
        tw_n: *const Radix8Twiddles,
        px_a: *const u8,
        px_b: *const u8,
        dst_s: *mut i32,
        tw_s: *const ScalarR8Twiddles,
    ) {
        core::arch::asm!(
            "ldp q0, q1, [{twn}]",
            "ldp q2, q3, [{twn}, #32]",
            "ldp q4, q5, [{u8p}]",
            "movz {xb:w}, #0x4000, lsl #16",
            "ldr  {wp:w}, [{tws}, #56]",
            "ushll  v16.8h, v4.8b, #0",
            "ldrb {s0:w}, [{pxa}]",
            "ushll2 v18.8h, v4.16b, #0",
            "ldrb {s1:w}, [{pxa}, #8]",
            "ushll  v20.8h, v5.8b, #0",
            "ldrb {s2:w}, [{pxa}, #16]",
            "ushll2 v22.8h, v5.16b, #0",
            "ldrb {s3:w}, [{pxa}, #24]",
            "ushll2 v17.4s, v16.8h, #0",
            "ldrb {s4:w}, [{pxa}, #32]",
            "ushll  v16.4s, v16.4h, #0",
            "ldrb {s5:w}, [{pxa}, #40]",
            "ushll2 v19.4s, v18.8h, #0",
            "ldrb {s6:w}, [{pxa}, #48]",
            "ushll  v18.4s, v18.4h, #0",
            "ldrb {s7:w}, [{pxa}, #56]",
            "ushll2 v21.4s, v20.8h, #0",
            "ldp  {u8p:w}, {twn:w}, [{tws}]",
            "ushll  v20.4s, v20.4h, #0",
            "ushll2 v23.4s, v22.8h, #0",
            "ushll  v22.4s, v22.4h, #0",

            // === Phase 1 (24 V0 vs 24 M): NEON L0 <-> Scalar Lane 0 L0 + L1(lo) ===
            "mul      v24.4s, v20.4s, v0.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {u8p:w}",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {u8p:w}",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {u8p:w}",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {u8p:w}",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {u8p:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {u8p:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #16]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",

            // === Phase 2 (24 V0 vs 24 M): NEON L1 <-> Scalar Lane 0 L1(hi)+L2 + Store ===
            "mul      v24.4s, v18.4s, v0.s[1]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {u8p:w}",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {u8p:w}",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #24]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {u8p:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #32]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {u8p:w}",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #40]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {u8p:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #48]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {u8p:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "str      {s0:w}, [{dsts}]",
            "str      {s1:w}, [{dsts}, #128]",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "str      {s2:w}, [{dsts}, #256]",
            "str      {s3:w}, [{dsts}, #384]",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "str      {s4:w}, [{dsts}, #512]",
            "str      {s5:w}, [{dsts}, #640]",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            "str      {s6:w}, [{dsts}, #768]",
            "str      {s7:w}, [{dsts}, #896]",

            // === Phase 3: NEON L2+Store <-> Scalar Lane 1 Load+L0+L1+L2+Store ===
            "ldrb     {s0:w}, [{pxb}]",
            "ldrb     {s1:w}, [{pxb}, #8]",
            "ldrb     {s2:w}, [{pxb}, #16]",
            "ldrb     {s3:w}, [{pxb}, #24]",
            "ldrb     {s4:w}, [{pxb}, #32]",
            "ldrb     {s5:w}, [{pxb}, #40]",
            "ldrb     {s6:w}, [{pxb}, #48]",
            "ldrb     {s7:w}, [{pxb}, #56]",
            "ldp      {u8p:w}, {twn:w}, [{tws}]",
            "mul      v24.4s, v17.4s, v2.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {u8p:w}",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {u8p:w}",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {u8p:w}",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {u8p:w}",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {u8p:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {u8p:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #16]",
            "str      q16, [{dstn}]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {u8p:w}",
            "str      q17, [{dstn}, #128]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {u8p:w}",
            "str      q18, [{dstn}, #256]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "str      q19, [{dstn}, #384]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #24]",
            "str      q20, [{dstn}, #512]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {u8p:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #32]",
            "str      q21, [{dstn}, #640]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {u8p:w}",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #40]",
            "str      q22, [{dstn}, #768]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {u8p:w}",
            "ldp      {u8p:w}, {twn:w}, [{tws}, #48]",
            "str      q23, [{dstn}, #896]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {u8p:w}",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "str      {s0:w}, [{dsts}, #4]",
            "str      {s1:w}, [{dsts}, #132]",
            "str      {s2:w}, [{dsts}, #260]",
            "str      {s3:w}, [{dsts}, #388]",
            "str      {s4:w}, [{dsts}, #516]",
            "str      {s5:w}, [{dsts}, #644]",
            "str      {s6:w}, [{dsts}, #772]",
            "str      {s7:w}, [{dsts}, #900]",
            u8p = inout(reg) u8_src => _,
            twn = inout(reg) tw_n => _,
            dstn = in(reg) dst_n,
            pxa = in(reg) px_a,
            pxb = in(reg) px_b,
            dsts = in(reg) dst_s,
            tws = in(reg) tw_s,
            s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _, s3 = out(reg) _,
            s4 = out(reg) _, s5 = out(reg) _, s6 = out(reg) _, s7 = out(reg) _,
            q0 = out(reg) _, q1 = out(reg) _, t0 = out(reg) _, t1 = out(reg) _,
            wp = out(reg) _, xb = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Pass 2 of the 4-block batched 64-point NEON forward NTT using zero-V0-mul Barrett
    /// quotient estimation (`sshr #2 + shadd + srshr #27 == sqrdmulh(x, 10)` bit-for-bit).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass2_z_neon(
        src: *const ZQuad,
        dst: *mut u8,
        dst_stride_bytes: usize,
        tw: &Radix8Twiddles,
    ) {
        let twp = tw as *const Radix8Twiddles as *const u8;
        core::arch::asm!(
            "ldp q0, q1, [{twp}]",
            "ldp q2, q3, [{twp}, #32]",
            "ldp q16, q17, [{srcp}]",
            "ldp q18, q19, [{srcp}, #32]",
            "ldp q20, q21, [{srcp}, #64]",
            "ldp q22, q23, [{srcp}, #96]",
            // Layer 3
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            // Layer 4
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            // Layer 5
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            // Exact shift-add sqrdmulh(x, 10) on V1 + mls on V0
            "sshr     v24.4s, v16.4s, #2",
            "sshr     v25.4s, v17.4s, #2",
            "sshr     v26.4s, v18.4s, #2",
            "sshr     v27.4s, v19.4s, #2",
            "shadd    v24.4s, v24.4s, v16.4s",
            "shadd    v25.4s, v25.4s, v17.4s",
            "shadd    v26.4s, v26.4s, v18.4s",
            "shadd    v27.4s, v27.4s, v19.4s",
            "srshr    v24.4s, v24.4s, #27",
            "srshr    v25.4s, v25.4s, #27",
            "srshr    v26.4s, v26.4s, #27",
            "srshr    v27.4s, v27.4s, #27",
            "sshr     v28.4s, v20.4s, #2",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "sshr     v29.4s, v21.4s, #2",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "sshr     v30.4s, v22.4s, #2",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "sshr     v31.4s, v23.4s, #2",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "shadd    v28.4s, v28.4s, v20.4s",
            "shadd    v29.4s, v29.4s, v21.4s",
            "shadd    v30.4s, v30.4s, v22.4s",
            "shadd    v31.4s, v31.4s, v23.4s",
            "srshr    v28.4s, v28.4s, #27",
            "srshr    v29.4s, v29.4s, #27",
            "srshr    v30.4s, v30.4s, #27",
            "srshr    v31.4s, v31.4s, #27",
            "str      q16, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q17, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "str      q18, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "str      q19, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "str      q20, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q21, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q22, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q23, [{dstp}]",
            srcp = in(reg) src,
            dstp = inout(reg) dst => _,
            st = in(reg) dst_stride_bytes,
            twp = in(reg) twp,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Hybrid NEON + scalar Pass 2 writing directly into `Crt2Z`: 1 NEON radix-8 sub-block
    /// interleaved with 2 adjacent scalar lanes (`ldp` scalar twiddles, 6 shift-add + 2 `sqrdmulh`
    /// NEON Barrett quotients to balance V0 and 4-wide decode).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass2_z_hybrid(
        src_n: *const ZQuad,
        dst_n: *mut u8,
        tw_n: *const Radix8Twiddles,
        src_s: *const i32,
        dst_s: *mut u8,
        tw_s: *const ScalarR8Twiddles,
        dst_stride_bytes: usize,
    ) {
        core::arch::asm!(
            "ldp q0, q1, [{twn}]",
            "ldp q2, q3, [{twn}, #32]",
            "ldp q16, q17, [{srcn}]",
            "ldp q18, q19, [{srcn}, #32]",
            "ldp q20, q21, [{srcn}, #64]",
            "ldp q22, q23, [{srcn}, #96]",
            "movz {xb:w}, #0x4000, lsl #16",
            "ldr  {wp:w}, [{tws}, #56]",
            "ldr  {s0:w}, [{srcs}]",
            "ldr  {s1:w}, [{srcs}, #16]",
            "ldr  {s2:w}, [{srcs}, #32]",
            "ldr  {s3:w}, [{srcs}, #48]",
            "ldr  {s4:w}, [{srcs}, #64]",
            "ldr  {s5:w}, [{srcs}, #80]",
            "ldr  {s6:w}, [{srcs}, #96]",
            "ldr  {s7:w}, [{srcs}, #112]",
            "ldp  {srcn:w}, {twn:w}, [{tws}]",

            // === Phase 1: NEON L3 <-> Scalar Lane 0 L3 + L4(lo) ===
            "mul      v24.4s, v20.4s, v0.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {srcn:w}",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {srcn:w}",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {srcn:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #16]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",

            // === Phase 2: NEON L4 <-> Scalar Lane 0 L4(hi)+L5 + Barrett + Store ===
            "mul      v24.4s, v18.4s, v0.s[1]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #24]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #32]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #40]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #48]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            // Scalar Lane 0 final Barrett + Store
            "lsr      {xb:w}, {xb:w}, #3",
            "add      {q0:w}, {s0:w}, {s0:w}, asr #2",
            "add      {q1:w}, {s1:w}, {s1:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s0:w}, {q0:w}, {wp:w}, {s0:w}",
            "msub     {s1:w}, {q1:w}, {wp:w}, {s1:w}",
            "add      {q0:w}, {s2:w}, {s2:w}, asr #2",
            "add      {q1:w}, {s3:w}, {s3:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s2:w}, {q0:w}, {wp:w}, {s2:w}",
            "msub     {s3:w}, {q1:w}, {wp:w}, {s3:w}",
            "add      {q0:w}, {s4:w}, {s4:w}, asr #2",
            "add      {q1:w}, {s5:w}, {s5:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s4:w}, {q0:w}, {wp:w}, {s4:w}",
            "msub     {s5:w}, {q1:w}, {wp:w}, {s5:w}",
            "add      {q0:w}, {s6:w}, {s6:w}, asr #2",
            "add      {q1:w}, {s7:w}, {s7:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s6:w}, {q0:w}, {wp:w}, {s6:w}",
            "msub     {s7:w}, {q1:w}, {wp:w}, {s7:w}",
            "lsl      {xb:w}, {xb:w}, #3",
            "mov      {q0:x}, {dsts}",
            "lsl      {q1:x}, {st}, #1",
            "add      {t0:x}, {q1:x}, {st}",
            "str      {s0:w}, [{q0:x}]",
            "str      {s1:w}, [{q0:x}, {st}]",
            "str      {s2:w}, [{q0:x}, {q1:x}]",
            "str      {s3:w}, [{q0:x}, {t0:x}]",
            "add      {q0:x}, {q0:x}, {st}, lsl #2",
            "str      {s4:w}, [{q0:x}]",
            "str      {s5:w}, [{q0:x}, {st}]",
            "str      {s6:w}, [{q0:x}, {q1:x}]",
            "str      {s7:w}, [{q0:x}, {t0:x}]",

            // === Phase 3: NEON L5 <-> Scalar Lane 1 Load + L3 + L4(lo) ===
            "ldr      {s0:w}, [{srcs}, #4]",
            "ldr      {s1:w}, [{srcs}, #20]",
            "ldr      {s2:w}, [{srcs}, #36]",
            "ldr      {s3:w}, [{srcs}, #52]",
            "ldr      {s4:w}, [{srcs}, #68]",
            "ldr      {s5:w}, [{srcs}, #84]",
            "ldr      {s6:w}, [{srcs}, #100]",
            "ldr      {s7:w}, [{srcs}, #116]",
            "ldp      {srcn:w}, {twn:w}, [{tws}]",
            "mul      v24.4s, v17.4s, v2.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {srcn:w}",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {srcn:w}",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {srcn:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",

            // === Phase 4: NEON Barrett+Store <-> Scalar Lane 1 L4(hi)+L5+Barrett+Store ===
            "ldp      {srcn:w}, {twn:w}, [{tws}, #16]",
            "sshr     v24.4s, v16.4s, #2",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sshr     v25.4s, v17.4s, #2",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "sshr     v26.4s, v18.4s, #2",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sshr     v27.4s, v19.4s, #2",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "shadd    v24.4s, v24.4s, v16.4s",
            "shadd    v25.4s, v25.4s, v17.4s",
            "shadd    v26.4s, v26.4s, v18.4s",
            "shadd    v27.4s, v27.4s, v19.4s",
            "srshr    v24.4s, v24.4s, #27",
            "srshr    v25.4s, v25.4s, #27",
            "srshr    v26.4s, v26.4s, #27",
            "srshr    v27.4s, v27.4s, #27",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #24]",
            "sshr     v28.4s, v20.4s, #2",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #32]",
            "sshr     v29.4s, v21.4s, #2",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "sqrdmulh v30.4s, v22.4s, v1.s[3]",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[3]",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "shadd    v28.4s, v28.4s, v20.4s",
            "shadd    v29.4s, v29.4s, v21.4s",
            "srshr    v28.4s, v28.4s, #27",
            "srshr    v29.4s, v29.4s, #27",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #40]",
            "str      q16, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #48]",
            "str      q17, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "str      q18, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "str      q19, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "str      q20, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "lsr      {xb:w}, {xb:w}, #3",
            "add      {q0:w}, {s0:w}, {s0:w}, asr #2",
            "add      {q1:w}, {s1:w}, {s1:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s0:w}, {q0:w}, {wp:w}, {s0:w}",
            "msub     {s1:w}, {q1:w}, {wp:w}, {s1:w}",
            "str      q21, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "add      {q0:w}, {s2:w}, {s2:w}, asr #2",
            "add      {q1:w}, {s3:w}, {s3:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s2:w}, {q0:w}, {wp:w}, {s2:w}",
            "msub     {s3:w}, {q1:w}, {wp:w}, {s3:w}",
            "str      q22, [{dstn}]",
            "add      {dstn}, {dstn}, {st}",
            "add      {q0:w}, {s4:w}, {s4:w}, asr #2",
            "add      {q1:w}, {s5:w}, {s5:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s4:w}, {q0:w}, {wp:w}, {s4:w}",
            "msub     {s5:w}, {q1:w}, {wp:w}, {s5:w}",
            "str      q23, [{dstn}]",
            "add      {q0:w}, {s6:w}, {s6:w}, asr #2",
            "add      {q1:w}, {s7:w}, {s7:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s6:w}, {q0:w}, {wp:w}, {s6:w}",
            "msub     {s7:w}, {q1:w}, {wp:w}, {s7:w}",
            "add      {q0:x}, {dsts}, #4",
            "lsl      {q1:x}, {st}, #1",
            "add      {t0:x}, {q1:x}, {st}",
            "str      {s0:w}, [{q0:x}]",
            "str      {s1:w}, [{q0:x}, {st}]",
            "str      {s2:w}, [{q0:x}, {q1:x}]",
            "str      {s3:w}, [{q0:x}, {t0:x}]",
            "add      {q0:x}, {q0:x}, {st}, lsl #2",
            "str      {s4:w}, [{q0:x}]",
            "str      {s5:w}, [{q0:x}, {st}]",
            "str      {s6:w}, [{q0:x}, {q1:x}]",
            "str      {s7:w}, [{q0:x}, {t0:x}]",
            srcn = inout(reg) src_n => _,
            twn = inout(reg) tw_n => _,
            dstn = inout(reg) dst_n => _,
            srcs = in(reg) src_s,
            dsts = in(reg) dst_s,
            tws = in(reg) tw_s,
            st = in(reg) dst_stride_bytes,
            s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _, s3 = out(reg) _,
            s4 = out(reg) _, s5 = out(reg) _, s6 = out(reg) _, s7 = out(reg) _,
            q0 = out(reg) _, q1 = out(reg) _, t0 = out(reg) _, t1 = out(reg) _,
            wp = out(reg) _, xb = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Transpose 4 x 64 `u8` pixel blocks into 6 packed 32-byte slices (`u8_by_j[0..6]`,
    /// where `u8_by_j[j][4*m + l] = p_l[8*m + j]`) for the 11 NEON Pass-1 sub-blocks.
    /// `j = 6, 7` are handled purely by the scalar M pipe directly from `p0..p3`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn transpose_u8_4x64_for_neon(
        p0: &[u8; D],
        p1: &[u8; D],
        p2: &[u8; D],
        p3: &[u8; D],
        out: *mut [u8; 32],
    ) {
        use core::arch::aarch64::*;
        for half in 0..2usize {
            let mut row03 = [vdupq_n_u32(0); 4];
            let mut row45 = [vdup_n_u32(0); 4];
            for m in 0..4usize {
                let off = (half * 4 + m) * 8;
                let d0 = vld1_u8(p0.as_ptr().add(off));
                let d1 = vld1_u8(p1.as_ptr().add(off));
                let d2 = vld1_u8(p2.as_ptr().add(off));
                let d3 = vld1_u8(p3.as_ptr().add(off));
                let ab_lo = vreinterpret_u16_u8(vzip1_u8(d0, d1));
                let ab_hi = vreinterpret_u16_u8(vzip2_u8(d0, d1));
                let cd_lo = vreinterpret_u16_u8(vzip1_u8(d2, d3));
                let cd_hi = vreinterpret_u16_u8(vzip2_u8(d2, d3));
                let j01 = vreinterpret_u32_u16(vzip1_u16(ab_lo, cd_lo));
                let j23 = vreinterpret_u32_u16(vzip2_u16(ab_lo, cd_lo));
                let j45 = vreinterpret_u32_u16(vzip1_u16(ab_hi, cd_hi));
                row03[m] = vcombine_u32(j01, j23);
                row45[m] = j45;
            }
            let t0 = vtrn1q_u32(row03[0], row03[1]);
            let t1 = vtrn2q_u32(row03[0], row03[1]);
            let t2 = vtrn1q_u32(row03[2], row03[3]);
            let t3 = vtrn2q_u32(row03[2], row03[3]);
            let c0 = vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(t0),
                vreinterpretq_u64_u32(t2),
            ));
            let c1 = vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(t1),
                vreinterpretq_u64_u32(t3),
            ));
            let c2 = vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(t0),
                vreinterpretq_u64_u32(t2),
            ));
            let c3 = vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(t1),
                vreinterpretq_u64_u32(t3),
            ));

            let u0 = vtrn1_u32(row45[0], row45[1]);
            let u1 = vtrn2_u32(row45[0], row45[1]);
            let u2 = vtrn1_u32(row45[2], row45[3]);
            let u3 = vtrn2_u32(row45[2], row45[3]);
            let c4 = vreinterpretq_u8_u32(vcombine_u32(u0, u2));
            let c5 = vreinterpretq_u8_u32(vcombine_u32(u1, u3));

            let h_off = half * 16;
            vst1q_u8((out.add(0) as *mut u8).add(h_off), c0);
            vst1q_u8((out.add(1) as *mut u8).add(h_off), c1);
            vst1q_u8((out.add(2) as *mut u8).add(h_off), c2);
            vst1q_u8((out.add(3) as *mut u8).add(h_off), c3);
            vst1q_u8((out.add(4) as *mut u8).add(h_off), c4);
            vst1q_u8((out.add(5) as *mut u8).add(h_off), c5);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(never)]
    fn forward_4x_u8_into_crt2_full_opt(
        p0: &[u8; D],
        p1: &[u8; D],
        p2: &[u8; D],
        p3: &[u8; D],
        out: &mut Crt2Z,
        col: usize,
    ) {
        use core::mem::MaybeUninit;
        let mut u8_by_j = [MaybeUninit::<[u8; 32]>::uninit(); 6];
        let mut tmp1 = [MaybeUninit::<ZQuad>::uninit(); D];
        let mut tmp2 = [MaybeUninit::<ZQuad>::uninit(); D];
        // SAFETY: NEON is mandatory on AArch64; every element of `u8_by_j`, `tmp1`, `tmp2` is
        // written before read; `col + 4 <= out.stride` is enforced by the caller contract.
        unsafe {
            let u8_ptr = u8_by_j.as_mut_ptr() as *mut [u8; 32];
            transpose_u8_4x64_for_neon(p0, p1, p2, p3, u8_ptr);

            let tmp1_ptr = tmp1.as_mut_ptr() as *mut ZQuad;
            let tmp2_ptr = tmp2.as_mut_ptr() as *mut ZQuad;
            let tmp_ptrs = [tmp1_ptr, tmp2_ptr];
            let tw_p1 = [&T1.r8_pass1 as *const Radix8Twiddles, &T2.r8_pass1 as *const Radix8Twiddles];
            let tw_p1_sc = [
                &T1.r8_pass1_sc as *const ScalarR8Twiddles,
                &T2.r8_pass1_sc as *const ScalarR8Twiddles,
            ];
            let p_ptrs = [p0.as_ptr(), p1.as_ptr(), p2.as_ptr(), p3.as_ptr()];

            // Pass 1 across both primes: 10 paired (1 NEON + 2 scalar lanes) + 1 NEON.
            // Keep the loop rolled via `black_box` so each ~375-insn hybrid asm block is
            // emitted once (~3 KB total) instead of unrolled 10x into L1 I-cache bloat.
            static PAIRS: [(u8, u8, u8, u8, u8); 10] = [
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
            let pairs: &[(u8, u8, u8, u8, u8)] = core::hint::black_box(&PAIRS);
            for &(np, nj, sp, sj, sl0) in pairs {
                let np_u = np as usize;
                let nj_u = nj as usize;
                let sp_u = sp as usize;
                let sj_u = sj as usize;
                let l0 = sl0 as usize;
                ntt4x_pass1_u8_hybrid(
                    u8_ptr.add(nj_u) as *const u8,
                    (*tmp_ptrs.get_unchecked(np_u)).add(nj_u),
                    *tw_p1.get_unchecked(np_u),
                    (*p_ptrs.get_unchecked(l0)).add(sj_u),
                    (*p_ptrs.get_unchecked(l0 + 1)).add(sj_u),
                    ((*tmp_ptrs.get_unchecked(sp_u)).add(sj_u) as *mut i32).add(l0),
                    *tw_p1_sc.get_unchecked(sp_u),
                );
            }
            ntt4x_pass1_u8_neon(u8_ptr.add(4) as *const u8, tmp2_ptr.add(4), &T2.r8_pass1);

            let stride_bytes = out.stride * 4;
            let col_byte_off = col * 4;
            let z_base = out.quads.as_mut_ptr() as *mut u8;
            let z_p = [
                z_base.add(col_byte_off),
                z_base.add(D * stride_bytes + col_byte_off),
            ];
            let tw_p2 = [T1.r8_pass2.as_ptr(), T2.r8_pass2.as_ptr()];
            let tw_p2_sc = [T1.r8_pass2_sc.as_ptr(), T2.r8_pass2_sc.as_ptr()];

            // Pass 2 across both primes: 10 paired (1 NEON + 2 scalar lanes) + 1 NEON.
            for &(np, nb, sp, sb, sl0) in pairs {
                let np_u = np as usize;
                let nb_u = nb as usize;
                let sp_u = sp as usize;
                let sb_u = sb as usize;
                let l0 = sl0 as usize;
                ntt4x_pass2_z_hybrid(
                    (*tmp_ptrs.get_unchecked(np_u)).add(nb_u * 8) as *const ZQuad,
                    (*z_p.get_unchecked(np_u)).add((nb_u * 8) * stride_bytes),
                    (*tw_p2.get_unchecked(np_u)).add(nb_u),
                    ((*tmp_ptrs.get_unchecked(sp_u)).add(sb_u * 8) as *const i32).add(l0),
                    (*z_p.get_unchecked(sp_u)).add((sb_u * 8) * stride_bytes + l0 * 4),
                    (*tw_p2_sc.get_unchecked(sp_u)).add(sb_u),
                    stride_bytes,
                );
            }
            ntt4x_pass2_z_neon(
                tmp2_ptr.add(4 * 8) as *const ZQuad,
                z_p[1].add((4 * 8) * stride_bytes),
                stride_bytes,
                &T2.r8_pass2[4],
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[cold]
    #[inline(never)]
    fn forward_4x_u8_into_crt2_partial_opt(
        px0: &[u8],
        px1: &[u8],
        px2: &[u8],
        px3: &[u8],
        out: &mut Crt2Z,
        col: usize,
    ) {
        let mut pad0 = [0u8; D];
        let mut pad1 = [0u8; D];
        let mut pad2 = [0u8; D];
        let mut pad3 = [0u8; D];
        let p0: &[u8; D] = if px0.len() >= D {
            px0[..D].try_into().unwrap()
        } else {
            pad0[..px0.len()].copy_from_slice(px0);
            &pad0
        };
        let p1: &[u8; D] = if px1.len() >= D {
            px1[..D].try_into().unwrap()
        } else {
            pad1[..px1.len()].copy_from_slice(px1);
            &pad1
        };
        let p2: &[u8; D] = if px2.len() >= D {
            px2[..D].try_into().unwrap()
        } else {
            pad2[..px2.len()].copy_from_slice(px2);
            &pad2
        };
        let p3: &[u8; D] = if px3.len() >= D {
            px3[..D].try_into().unwrap()
        } else {
            pad3[..px3.len()].copy_from_slice(px3);
            &pad3
        };
        forward_4x_u8_into_crt2_full_opt(p0, p1, p2, p3, out, col);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn forward_4x_u8_into_crt2_opt(
        px0: &[u8],
        px1: &[u8],
        px2: &[u8],
        px3: &[u8],
        out: &mut Crt2Z,
        col: usize,
    ) {
        if px0.len() >= D && px1.len() >= D && px2.len() >= D && px3.len() >= D {
            // SAFETY: Length checks above guarantee each slice has at least `D` bytes.
            let p0: &[u8; D] = unsafe { &*(px0.as_ptr() as *const [u8; D]) };
            let p1: &[u8; D] = unsafe { &*(px1.as_ptr() as *const [u8; D]) };
            let p2: &[u8; D] = unsafe { &*(px2.as_ptr() as *const [u8; D]) };
            let p3: &[u8; D] = unsafe { &*(px3.as_ptr() as *const [u8; D]) };
            forward_4x_u8_into_crt2_full_opt(p0, p1, p2, p3, out, col);
        } else {
            forward_4x_u8_into_crt2_partial_opt(px0, px1, px2, px3, out, col);
        }
    }

    /// Transpose four 64-byte pixel blocks into eight 32-byte packets (`j = 0..8`, each holding
    /// `[p0[8*m+j], p1[8*m+j], p2[8*m+j], p3[8*m+j]]` for `m = 0..8`).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn transpose_u8_4x64_all8(
        p0: &[u8; D],
        p1: &[u8; D],
        p2: &[u8; D],
        p3: &[u8; D],
        out: *mut [u8; 32],
    ) {
        use core::arch::aarch64::*;
        for half in 0..2usize {
            let mut row03 = [vdupq_n_u32(0); 4];
            let mut row47 = [vdupq_n_u32(0); 4];
            for m in 0..4usize {
                let off = (half * 4 + m) * 8;
                let d0 = vld1_u8(p0.as_ptr().add(off));
                let d1 = vld1_u8(p1.as_ptr().add(off));
                let d2 = vld1_u8(p2.as_ptr().add(off));
                let d3 = vld1_u8(p3.as_ptr().add(off));
                let ab_lo = vreinterpret_u16_u8(vzip1_u8(d0, d1));
                let ab_hi = vreinterpret_u16_u8(vzip2_u8(d0, d1));
                let cd_lo = vreinterpret_u16_u8(vzip1_u8(d2, d3));
                let cd_hi = vreinterpret_u16_u8(vzip2_u8(d2, d3));
                let j01 = vreinterpret_u32_u16(vzip1_u16(ab_lo, cd_lo));
                let j23 = vreinterpret_u32_u16(vzip2_u16(ab_lo, cd_lo));
                let j45 = vreinterpret_u32_u16(vzip1_u16(ab_hi, cd_hi));
                let j67 = vreinterpret_u32_u16(vzip2_u16(ab_hi, cd_hi));
                row03[m] = vcombine_u32(j01, j23);
                row47[m] = vcombine_u32(j45, j67);
            }
            let t0 = vtrn1q_u32(row03[0], row03[1]);
            let t1 = vtrn2q_u32(row03[0], row03[1]);
            let t2 = vtrn1q_u32(row03[2], row03[3]);
            let t3 = vtrn2q_u32(row03[2], row03[3]);
            let c0 = vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(t0),
                vreinterpretq_u64_u32(t2),
            ));
            let c1 = vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(t1),
                vreinterpretq_u64_u32(t3),
            ));
            let c2 = vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(t0),
                vreinterpretq_u64_u32(t2),
            ));
            let c3 = vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(t1),
                vreinterpretq_u64_u32(t3),
            ));

            let u0 = vtrn1q_u32(row47[0], row47[1]);
            let u1 = vtrn2q_u32(row47[0], row47[1]);
            let u2 = vtrn1q_u32(row47[2], row47[3]);
            let u3 = vtrn2q_u32(row47[2], row47[3]);
            let c4 = vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(u0),
                vreinterpretq_u64_u32(u2),
            ));
            let c5 = vreinterpretq_u8_u64(vtrn1q_u64(
                vreinterpretq_u64_u32(u1),
                vreinterpretq_u64_u32(u3),
            ));
            let c6 = vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(u0),
                vreinterpretq_u64_u32(u2),
            ));
            let c7 = vreinterpretq_u8_u64(vtrn2q_u64(
                vreinterpretq_u64_u32(u1),
                vreinterpretq_u64_u32(u3),
            ));

            let h_off = half * 16;
            vst1q_u8((out.add(0) as *mut u8).add(h_off), c0);
            vst1q_u8((out.add(1) as *mut u8).add(h_off), c1);
            vst1q_u8((out.add(2) as *mut u8).add(h_off), c2);
            vst1q_u8((out.add(3) as *mut u8).add(h_off), c3);
            vst1q_u8((out.add(4) as *mut u8).add(h_off), c4);
            vst1q_u8((out.add(5) as *mut u8).add(h_off), c5);
            vst1q_u8((out.add(6) as *mut u8).add(h_off), c6);
            vst1q_u8((out.add(7) as *mut u8).add(h_off), c7);
        }
    }

    /// In-order-scheduled Pass 1 (`j = 0..8`) for 4-block batched `u8` CRT2 forward NTT.
    ///
    /// Keeps twiddles `v0..v3` resident across all 8 sub-blocks, widens `v20..v23` ahead of
    /// `v16..v19`, and orders every layer's butterflies so every producer-to-consumer gap is at
    /// least 4 NEON instructions (>= 8 cycles on Cortex-A35).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass1_u8_a35_all8(
        u8_base: *const [u8; 32],
        dst_base: *mut ZQuad,
        tw: &Radix8Twiddles,
    ) {
        let twp = tw as *const Radix8Twiddles as *const u8;
        let cnt: usize = 8;
        core::arch::asm!(
            "ldp q0, q1, [{twp}]",
            "ldp q2, q3, [{twp}, #32]",
            "2:",
            "ldp q4, q5, [{u8p}], #32",
            "ushll  v20.8h, v5.8b, #0",
            "ushll2 v22.8h, v5.16b, #0",
            "ushll  v16.8h, v4.8b, #0",
            "ushll2 v18.8h, v4.16b, #0",
            "ushll2 v21.4s, v20.8h, #0",
            "ushll  v20.4s, v20.4h, #0",
            "ushll2 v23.4s, v22.8h, #0",
            "ushll  v22.4s, v22.4h, #0",
            "ushll2 v17.4s, v16.8h, #0",
            "ushll  v16.4s, v16.4h, #0",
            "ushll2 v19.4s, v18.8h, #0",
            "ushll  v18.4s, v18.4h, #0",
            // Layer 0 (half = 32): produce (v18,v22),(v19,v23) first so Layer 1 reads them >=8c later.
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            // Layer 1 (half = 16): produce (v17,v19),(v21,v23) first so Layer 2 reads them >=8c later.
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            // Layer 2 (half = 8)
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            "str q16, [{dstp}]",
            "str q17, [{dstp}, #128]",
            "str q18, [{dstp}, #256]",
            "str q19, [{dstp}, #384]",
            "str q20, [{dstp}, #512]",
            "str q21, [{dstp}, #640]",
            "str q22, [{dstp}, #768]",
            "str q23, [{dstp}, #896]",
            "add {dstp}, {dstp}, #16",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            u8p = inout(reg) u8_base => _,
            dstp = inout(reg) dst_base => _,
            twp = in(reg) twp,
            cnt = inout(reg) cnt => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// In-order-scheduled Pass 2 (`b = 0..8`) for 4-block batched CRT2 forward NTT storing into
    /// `Crt2Z` with 2-instruction `sqrdmulh + mls` Barrett reduction.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass2_z_a35_all8(
        src_base: *const ZQuad,
        dst_base: *mut u8,
        dst_stride_bytes: usize,
        tw_base: *const Radix8Twiddles,
    ) {
        let cnt: usize = 8;
        core::arch::asm!(
            "2:",
            // Load q20..q23 and q0..q1 first so they are >=13 cycles ahead of Layer 3 muls.
            "ldp q20, q21, [{srcp}, #64]",
            "ldp q22, q23, [{srcp}, #96]",
            "ldp q0, q1, [{twp}]",
            "ldp q16, q17, [{srcp}]",
            "ldp q18, q19, [{srcp}, #32]",
            "ldp q2, q3, [{twp}, #32]",
            "add {srcp}, {srcp}, #128",
            "add {twp}, {twp}, #64",
            // Layer 3 (half = 4): produce (v18,v22),(v19,v23) first for Layer 4.
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            // Layer 4 (half = 2): produce (v17,v19),(v21,v23) first for Layer 5.
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            // Layer 5 (half = 1)
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            // Final 2-instruction Barrett reduction (all 8 sqrdmulh before 8 mls -> >=16c gap).
            "sqrdmulh v24.4s, v16.4s, v1.s[3]",
            "sqrdmulh v25.4s, v17.4s, v1.s[3]",
            "sqrdmulh v26.4s, v18.4s, v1.s[3]",
            "sqrdmulh v27.4s, v19.4s, v1.s[3]",
            "sqrdmulh v28.4s, v20.4s, v1.s[3]",
            "sqrdmulh v29.4s, v21.4s, v1.s[3]",
            "sqrdmulh v30.4s, v22.4s, v1.s[3]",
            "sqrdmulh v31.4s, v23.4s, v1.s[3]",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "str      q16, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q17, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q18, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q19, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q20, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q21, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q22, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "str      q23, [{dstp}]",
            "add      {dstp}, {dstp}, {st}",
            "subs     {cnt}, {cnt}, #1",
            "b.ne     2b",
            srcp = inout(reg) src_base => _,
            dstp = inout(reg) dst_base => _,
            st = in(reg) dst_stride_bytes,
            twp = inout(reg) tw_base => _,
            cnt = inout(reg) cnt => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(never)]
    fn forward_4x_u8_into_crt2_full_a35(
        p0: &[u8; D],
        p1: &[u8; D],
        p2: &[u8; D],
        p3: &[u8; D],
        out: &mut Crt2Z,
        col: usize,
    ) {
        // SAFETY: `col + 4 <= out.stride` is enforced by the caller contract, so all 128 slot
        // rows of 4 columns lie inside `out.quads`; `col` is a multiple of 4 (16-byte aligned).
        unsafe {
            let z_base = (out.quads.as_mut_ptr() as *mut u8).add(col * 4);
            forward_4x_u8_raw_a35(p0, p1, p2, p3, z_base, out.stride * 4);
        }
    }

    /// In-order-scheduled 4-block pixel NTT writing slot `s` (`0..128`) of the 4 blocks as one
    /// 16-byte quad at `z_base + s * stride_bytes`.
    ///
    /// # Safety
    /// `z_base` must be 16-byte aligned and valid for 16-byte writes at every
    /// `z_base + s * stride_bytes`, `s < CRT2_SLOTS`.
    #[cfg(target_arch = "aarch64")]
    #[inline(never)]
    unsafe fn forward_4x_u8_raw_a35(
        p0: &[u8; D],
        p1: &[u8; D],
        p2: &[u8; D],
        p3: &[u8; D],
        z_base: *mut u8,
        stride_bytes: usize,
    ) {
        use core::mem::MaybeUninit;
        let mut u8_by_j = [MaybeUninit::<[u8; 32]>::uninit(); 8];
        let mut tmp = [MaybeUninit::<ZQuad>::uninit(); D];
        // SAFETY: NEON is mandatory on AArch64; `u8_by_j` and `tmp` are fully written before
        // read; the destination contract is the caller's.
        unsafe {
            let u8_ptr = u8_by_j.as_mut_ptr() as *mut [u8; 32];
            transpose_u8_4x64_all8(p0, p1, p2, p3, u8_ptr);

            let tmp_ptr = tmp.as_mut_ptr() as *mut ZQuad;

            // Prime 1 (slots 0..64)
            ntt4x_pass1_u8_a35_all8(u8_ptr as *const [u8; 32], tmp_ptr, &T1.r8_pass1);
            ntt4x_pass2_z_a35_all8(
                tmp_ptr as *const ZQuad,
                z_base,
                stride_bytes,
                T1.r8_pass2.as_ptr(),
            );

            // Prime 2 (slots 64..128)
            ntt4x_pass1_u8_a35_all8(u8_ptr as *const [u8; 32], tmp_ptr, &T2.r8_pass1);
            ntt4x_pass2_z_a35_all8(
                tmp_ptr as *const ZQuad,
                z_base.add(D * stride_bytes),
                stride_bytes,
                T2.r8_pass2.as_ptr(),
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[cold]
    #[inline(never)]
    fn forward_4x_u8_into_crt2_partial_a35(
        px0: &[u8],
        px1: &[u8],
        px2: &[u8],
        px3: &[u8],
        out: &mut Crt2Z,
        col: usize,
    ) {
        let mut pad0 = [0u8; D];
        let mut pad1 = [0u8; D];
        let mut pad2 = [0u8; D];
        let mut pad3 = [0u8; D];
        let p0: &[u8; D] = if px0.len() >= D {
            px0[..D].try_into().unwrap()
        } else {
            pad0[..px0.len()].copy_from_slice(px0);
            &pad0
        };
        let p1: &[u8; D] = if px1.len() >= D {
            px1[..D].try_into().unwrap()
        } else {
            pad1[..px1.len()].copy_from_slice(px1);
            &pad1
        };
        let p2: &[u8; D] = if px2.len() >= D {
            px2[..D].try_into().unwrap()
        } else {
            pad2[..px2.len()].copy_from_slice(px2);
            &pad2
        };
        let p3: &[u8; D] = if px3.len() >= D {
            px3[..D].try_into().unwrap()
        } else {
            pad3[..px3.len()].copy_from_slice(px3);
            &pad3
        };
        forward_4x_u8_into_crt2_full_a35(p0, p1, p2, p3, out, col);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn forward_4x_u8_into_crt2_a35(
        px0: &[u8],
        px1: &[u8],
        px2: &[u8],
        px3: &[u8],
        out: &mut Crt2Z,
        col: usize,
    ) {
        if px0.len() >= D && px1.len() >= D && px2.len() >= D && px3.len() >= D {
            // SAFETY: Length checks above guarantee each slice has at least `D` bytes.
            let p0: &[u8; D] = unsafe { &*(px0.as_ptr() as *const [u8; D]) };
            let p1: &[u8; D] = unsafe { &*(px1.as_ptr() as *const [u8; D]) };
            let p2: &[u8; D] = unsafe { &*(px2.as_ptr() as *const [u8; D]) };
            let p3: &[u8; D] = unsafe { &*(px3.as_ptr() as *const [u8; D]) };
            forward_4x_u8_into_crt2_full_a35(p0, p1, p2, p3, out, col);
        } else {
            forward_4x_u8_into_crt2_partial_a35(px0, px1, px2, px3, out, col);
        }
    }

    /// Transform 4 consecutive `u8` pixel blocks directly into aligned columns `col..col+4`
    /// (`col` must be a multiple of 4) of `Crt2Z` using 4-block batched 2-pass radix-8 NTT.
    ///
    /// On AArch64, in-order Arm cores use the pure-NEON in-order-scheduled kernel and
    /// out-of-order cores use the hybrid NEON + scalar multiply-pipe kernel.
    pub fn forward_4x_u8_into_crt2(
        px0: &[u8],
        px1: &[u8],
        px2: &[u8],
        px3: &[u8],
        out: &mut Crt2Z,
        col: usize,
    ) {
        debug_assert!(col.is_multiple_of(4) && col + 4 <= out.stride);
        #[cfg(target_arch = "aarch64")]
        {
            if in_order_arm_core() {
                forward_4x_u8_into_crt2_a35(px0, px1, px2, px3, out, col);
            } else {
                forward_4x_u8_into_crt2_opt(px0, px1, px2, px3, out, col);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            forward_u8_into_crt2(px0, out, col);
            forward_u8_into_crt2(px1, out, col + 1);
            forward_u8_into_crt2(px2, out, col + 2);
            forward_u8_into_crt2(px3, out, col + 3);
        }
    }

    /// In-order-scheduled Pass 1 (`j = 0..8`) with 2-instruction Barrett input reduction for
    /// 4-way batched `A` limb transforms (`[a0.lo, a0.hi, a1.lo, a1.hi]`).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass1_reduce_a35_all8(
        src_base: *const ZQuad,
        dst_base: *mut ZQuad,
        tw: &Radix8Twiddles,
    ) {
        let twp = tw as *const Radix8Twiddles as *const u8;
        let cnt: usize = 8;
        core::arch::asm!(
            "ldp q0, q1, [{twp}]",
            "ldp q2, q3, [{twp}, #32]",
            "2:",
            // Load q20..q23 first so they are well ahead of Barrett reduction and Layer 0.
            "ldr q20, [{srcp}, #512]",
            "ldr q21, [{srcp}, #640]",
            "ldr q22, [{srcp}, #768]",
            "ldr q23, [{srcp}, #896]",
            "ldr q16, [{srcp}]",
            "ldr q17, [{srcp}, #128]",
            "ldr q18, [{srcp}, #256]",
            "ldr q19, [{srcp}, #384]",
            "add {srcp}, {srcp}, #16",
            // 8-way interleaved 2-instruction Barrett input reduction: reduce v20..v23 first
            // so Layer 0 sees >= 8 cycles after mls v20..v23.
            "sqrdmulh v28.4s, v20.4s, v1.s[3]",
            "sqrdmulh v29.4s, v21.4s, v1.s[3]",
            "sqrdmulh v30.4s, v22.4s, v1.s[3]",
            "sqrdmulh v31.4s, v23.4s, v1.s[3]",
            "sqrdmulh v24.4s, v16.4s, v1.s[3]",
            "sqrdmulh v25.4s, v17.4s, v1.s[3]",
            "sqrdmulh v26.4s, v18.4s, v1.s[3]",
            "sqrdmulh v27.4s, v19.4s, v1.s[3]",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "mls      v19.4s, v27.4s, v0.s[3]",
            // Layer 0 (half = 32): produce (v18,v22),(v19,v23) first for Layer 1.
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            // Layer 1 (half = 16): produce (v17,v19),(v21,v23) first for Layer 2.
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            // Layer 2 (half = 8)
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            "str q16, [{dstp}]",
            "str q17, [{dstp}, #128]",
            "str q18, [{dstp}, #256]",
            "str q19, [{dstp}, #384]",
            "str q20, [{dstp}, #512]",
            "str q21, [{dstp}, #640]",
            "str q22, [{dstp}, #768]",
            "str q23, [{dstp}, #896]",
            "add {dstp}, {dstp}, #16",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            srcp = inout(reg) src_base => _,
            dstp = inout(reg) dst_base => _,
            twp = in(reg) twp,
            cnt = inout(reg) cnt => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// In-order-scheduled Pass 2 (`b = 0..8`) with 2-instruction `sqrdmulh + mls` Barrett
    /// reduction storing `[a0.lo, a0.hi]` and `[a1.lo, a1.hi]` directly into two panel columns.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass2_panel_a35_all8(
        src_base: *const ZQuad,
        dst0_base: *mut u8,
        dst1_base: *mut u8,
        slot_stride_bytes: usize,
        tw_base: *const Radix8Twiddles,
    ) {
        let cnt: usize = 8;
        core::arch::asm!(
            "2:",
            "ldp q20, q21, [{srcp}, #64]",
            "ldp q22, q23, [{srcp}, #96]",
            "ldp q0, q1, [{twp}]",
            "ldp q16, q17, [{srcp}]",
            "ldp q18, q19, [{srcp}, #32]",
            "ldp q2, q3, [{twp}, #32]",
            "add {srcp}, {srcp}, #128",
            "add {twp}, {twp}, #64",
            // Layer 3
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            // Layer 4
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            // Layer 5
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            // Final 2-instruction Barrett reduction + direct panel stores
            "sqrdmulh v24.4s, v16.4s, v1.s[3]",
            "sqrdmulh v25.4s, v17.4s, v1.s[3]",
            "sqrdmulh v26.4s, v18.4s, v1.s[3]",
            "sqrdmulh v27.4s, v19.4s, v1.s[3]",
            "sqrdmulh v28.4s, v20.4s, v1.s[3]",
            "sqrdmulh v29.4s, v21.4s, v1.s[3]",
            "sqrdmulh v30.4s, v22.4s, v1.s[3]",
            "sqrdmulh v31.4s, v23.4s, v1.s[3]",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "st1      {{v16.d}}[0], [{d0}], {st}",
            "st1      {{v16.d}}[1], [{d1}], {st}",
            "st1      {{v17.d}}[0], [{d0}], {st}",
            "st1      {{v17.d}}[1], [{d1}], {st}",
            "st1      {{v18.d}}[0], [{d0}], {st}",
            "st1      {{v18.d}}[1], [{d1}], {st}",
            "st1      {{v19.d}}[0], [{d0}], {st}",
            "st1      {{v19.d}}[1], [{d1}], {st}",
            "st1      {{v20.d}}[0], [{d0}], {st}",
            "st1      {{v20.d}}[1], [{d1}], {st}",
            "st1      {{v21.d}}[0], [{d0}], {st}",
            "st1      {{v21.d}}[1], [{d1}], {st}",
            "st1      {{v22.d}}[0], [{d0}], {st}",
            "st1      {{v22.d}}[1], [{d1}], {st}",
            "st1      {{v23.d}}[0], [{d0}], {st}",
            "st1      {{v23.d}}[1], [{d1}], {st}",
            "subs     {cnt}, {cnt}, #1",
            "b.ne     2b",
            srcp = inout(reg) src_base => _,
            d0 = inout(reg) dst0_base => _,
            d1 = inout(reg) dst1_base => _,
            st = in(reg) slot_stride_bytes,
            twp = inout(reg) tw_base => _,
            cnt = inout(reg) cnt => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Vectorized NEON balanced 32-bit limb split for two `Rq` entries `(a0, a1)` into
    /// `[lo0, hi0, lo1, hi1]` `ZQuad`s without zero-initialization or branches.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn split_2cols_neon(a0: &Rq, a1: &Rq, dst: *mut ZQuad) {
        use core::arch::aarch64::*;
        let v_half = vdupq_n_u64(HALF_P_GOLD);
        let v_eps = vdupq_n_u64((1u64 << 32) + 31); // 2^64 - P
        let v_half32 = vdupq_n_u64(0x8000_0000);
        let p0 = a0.0.as_ptr() as *const u64;
        let p1 = a1.0.as_ptr() as *const u64;
        let out = dst as *mut i32;
        for i in 0..(D / 2) {
            let x0 = vld1q_u64(p0.add(i * 2));
            let x1 = vld1q_u64(p1.add(i * 2));
            let m0 = vcgtq_u64(x0, v_half);
            let m1 = vcgtq_u64(x1, v_half);
            let v0 = vaddq_u64(x0, vandq_u64(m0, v_eps));
            let v1 = vaddq_u64(x1, vandq_u64(m1, v_eps));
            let h0 = vaddq_u64(v0, v_half32);
            let h1 = vaddq_u64(v1, v_half32);
            let lo = vuzp1q_s32(vreinterpretq_s32_u64(v0), vreinterpretq_s32_u64(v1));
            let hi = vuzp2q_s32(vreinterpretq_s32_u64(h0), vreinterpretq_s32_u64(h1));
            let q0 = vtrn1q_s32(lo, hi);
            let q1 = vtrn2q_s32(lo, hi);
            vst1q_s32(out.add(i * 8), q0);
            vst1q_s32(out.add(i * 8 + 4), q1);
        }
    }

    /// Pass 1 for `set_disjoint_2cols` (1 NEON sub-block) using zero-V0-mul input Barrett
    /// quotient estimation (`sshr #2 + shadd + srshr #27 == sqrdmulh(x, 10)` across all `i32`).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass1_reduce_neon_fast(
        src: *const ZQuad,
        dst: *mut ZQuad,
        tw: &Radix8Twiddles,
    ) {
        let twp = tw as *const Radix8Twiddles as *const u8;
        core::arch::asm!(
            "ldp q0, q1, [{twp}]",
            "ldp q2, q3, [{twp}, #32]",
            "ldr q16, [{srcp}]",
            "ldr q17, [{srcp}, #128]",
            "ldr q18, [{srcp}, #256]",
            "ldr q19, [{srcp}, #384]",
            "ldr q20, [{srcp}, #512]",
            "ldr q21, [{srcp}, #640]",
            "ldr q22, [{srcp}, #768]",
            "ldr q23, [{srcp}, #896]",
            // Shift-add sqrdmulh(x, 10) on V1 + mls on V0 (exact for all i32)
            "sshr     v24.4s, v16.4s, #2",
            "sshr     v25.4s, v17.4s, #2",
            "sshr     v26.4s, v18.4s, #2",
            "sshr     v27.4s, v19.4s, #2",
            "shadd    v24.4s, v24.4s, v16.4s",
            "shadd    v25.4s, v25.4s, v17.4s",
            "shadd    v26.4s, v26.4s, v18.4s",
            "shadd    v27.4s, v27.4s, v19.4s",
            "srshr    v24.4s, v24.4s, #27",
            "srshr    v25.4s, v25.4s, #27",
            "srshr    v26.4s, v26.4s, #27",
            "srshr    v27.4s, v27.4s, #27",
            "sshr     v28.4s, v20.4s, #2",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "sshr     v29.4s, v21.4s, #2",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "sshr     v30.4s, v22.4s, #2",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "sshr     v31.4s, v23.4s, #2",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "shadd    v28.4s, v28.4s, v20.4s",
            "shadd    v29.4s, v29.4s, v21.4s",
            "shadd    v30.4s, v30.4s, v22.4s",
            "shadd    v31.4s, v31.4s, v23.4s",
            "srshr    v28.4s, v28.4s, #27",
            "srshr    v29.4s, v29.4s, #27",
            "srshr    v30.4s, v30.4s, #27",
            "srshr    v31.4s, v31.4s, #27",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "mls      v23.4s, v31.4s, v0.s[3]",
            // Layer 0 (half = 32)
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            // Layer 1 (half = 16)
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            // Layer 2 (half = 8)
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            "str q16, [{dstp}]",
            "str q17, [{dstp}, #128]",
            "str q18, [{dstp}, #256]",
            "str q19, [{dstp}, #384]",
            "str q20, [{dstp}, #512]",
            "str q21, [{dstp}, #640]",
            "str q22, [{dstp}, #768]",
            "str q23, [{dstp}, #896]",
            srcp = in(reg) src,
            dstp = in(reg) dst,
            twp = in(reg) twp,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Hybrid NEON + scalar Pass 1 with input Barrett reduction for `set_disjoint_2cols`:
    /// 1 NEON sub-block (88 V0 cycles) interleaved with 2 adjacent scalar lanes (88 M cycles),
    /// using 64-bit sign-extended `ldrsw` + shift-add `sqrdmulh(x, 10)` and `ldp` scalar twiddles.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass1_reduce_hybrid(
        src_n: *const ZQuad,
        dst_n: *mut ZQuad,
        tw_n: *const Radix8Twiddles,
        src_s: *const i32,
        dst_s: *mut i32,
        tw_s: *const ScalarR8Twiddles,
    ) {
        core::arch::asm!(
            "ldp q0, q1, [{twn}]",
            "ldp q2, q3, [{twn}, #32]",
            "ldr q16, [{srcn}]",
            "ldr q17, [{srcn}, #128]",
            "ldr q18, [{srcn}, #256]",
            "ldr q19, [{srcn}, #384]",
            "ldr q20, [{srcn}, #512]",
            "ldr q21, [{srcn}, #640]",
            "ldr q22, [{srcn}, #768]",
            "ldr q23, [{srcn}, #896]",
            "movz {xb:w}, #0x0800, lsl #16",
            "ldr  {wp:w}, [{tws}, #56]",

            // === Phase 1: NEON input reduction <-> Scalar Lane 0 input reduction + L0(lo) ===
            "ldrsw {s0:x}, [{srcs}]",
            "sshr  v24.4s, v16.4s, #2",
            "ldrsw {s1:x}, [{srcs}, #128]",
            "sshr  v25.4s, v17.4s, #2",
            "ldrsw {s2:x}, [{srcs}, #256]",
            "sshr  v26.4s, v18.4s, #2",
            "ldrsw {s3:x}, [{srcs}, #384]",
            "sshr  v27.4s, v19.4s, #2",
            "shadd v24.4s, v24.4s, v16.4s",
            "add   {q0:x}, {s0:x}, {s0:x}, asr #2",
            "add   {q1:x}, {s1:x}, {s1:x}, asr #2",
            "shadd v25.4s, v25.4s, v17.4s",
            "add   {q0:x}, {q0:x}, {xb:x}",
            "add   {q1:x}, {q1:x}, {xb:x}",
            "shadd v26.4s, v26.4s, v18.4s",
            "asr   {q0:x}, {q0:x}, #28",
            "asr   {q1:x}, {q1:x}, #28",
            "shadd v27.4s, v27.4s, v19.4s",
            "msub  {s0:w}, {q0:w}, {wp:w}, {s0:w}",
            "msub  {s1:w}, {q1:w}, {wp:w}, {s1:w}",
            "srshr v24.4s, v24.4s, #27",
            "add   {q0:x}, {s2:x}, {s2:x}, asr #2",
            "add   {q1:x}, {s3:x}, {s3:x}, asr #2",
            "srshr v25.4s, v25.4s, #27",
            "add   {q0:x}, {q0:x}, {xb:x}",
            "add   {q1:x}, {q1:x}, {xb:x}",
            "srshr v26.4s, v26.4s, #27",
            "asr   {q0:x}, {q0:x}, #28",
            "asr   {q1:x}, {q1:x}, #28",
            "srshr v27.4s, v27.4s, #27",
            "msub  {s2:w}, {q0:w}, {wp:w}, {s2:w}",
            "msub  {s3:w}, {q1:w}, {wp:w}, {s3:w}",
            "ldrsw {s4:x}, [{srcs}, #512]",
            "sshr  v28.4s, v20.4s, #2",
            "mls   v16.4s, v24.4s, v0.s[3]",
            "ldrsw {s5:x}, [{srcs}, #640]",
            "sshr  v29.4s, v21.4s, #2",
            "mls   v17.4s, v25.4s, v0.s[3]",
            "ldrsw {s6:x}, [{srcs}, #768]",
            "sshr  v30.4s, v22.4s, #2",
            "mls   v18.4s, v26.4s, v0.s[3]",
            "ldrsw {s7:x}, [{srcs}, #896]",
            "sshr  v31.4s, v23.4s, #2",
            "mls   v19.4s, v27.4s, v0.s[3]",
            "shadd v28.4s, v28.4s, v20.4s",
            "add   {q0:x}, {s4:x}, {s4:x}, asr #2",
            "add   {q1:x}, {s5:x}, {s5:x}, asr #2",
            "shadd v29.4s, v29.4s, v21.4s",
            "add   {q0:x}, {q0:x}, {xb:x}",
            "add   {q1:x}, {q1:x}, {xb:x}",
            "shadd v30.4s, v30.4s, v22.4s",
            "asr   {q0:x}, {q0:x}, #28",
            "asr   {q1:x}, {q1:x}, #28",
            "shadd v31.4s, v31.4s, v23.4s",
            "msub  {s4:w}, {q0:w}, {wp:w}, {s4:w}",
            "msub  {s5:w}, {q1:w}, {wp:w}, {s5:w}",
            "srshr v28.4s, v28.4s, #27",
            "add   {q0:x}, {s6:x}, {s6:x}, asr #2",
            "add   {q1:x}, {s7:x}, {s7:x}, asr #2",
            "srshr v29.4s, v29.4s, #27",
            "add   {q0:x}, {q0:x}, {xb:x}",
            "add   {q1:x}, {q1:x}, {xb:x}",
            "srshr v30.4s, v30.4s, #27",
            "asr   {q0:x}, {q0:x}, #28",
            "asr   {q1:x}, {q1:x}, #28",
            "srshr v31.4s, v31.4s, #27",
            "msub  {s6:w}, {q0:w}, {wp:w}, {s6:w}",
            "msub  {s7:w}, {q1:w}, {wp:w}, {s7:w}",
            "lsl   {xb:w}, {xb:w}, #3",
            "ldp   {srcn:w}, {twn:w}, [{tws}]",
            "mls   v20.4s, v28.4s, v0.s[3]",
            "smaddl {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul    {t0:w}, {s4:w}, {srcn:w}",
            "mls   v21.4s, v29.4s, v0.s[3]",
            "smaddl {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul    {t1:w}, {s5:w}, {srcn:w}",
            "mls   v22.4s, v30.4s, v0.s[3]",
            "asr    {q0:x}, {q0:x}, #31",
            "msub   {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls   v23.4s, v31.4s, v0.s[3]",
            "asr    {q1:x}, {q1:x}, #31",
            "msub   {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub    {s4:w}, {s0:w}, {t0:w}",
            "add    {s0:w}, {s0:w}, {t0:w}",
            "sub    {s5:w}, {s1:w}, {t1:w}",
            "add    {s1:w}, {s1:w}, {t1:w}",

            // === Phase 2: NEON L0 <-> Scalar Lane 0 L0(hi)+L1 ===
            "mul      v24.4s, v20.4s, v0.s[0]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #8]",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {srcn:w}",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #16]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",

            // === Phase 3: NEON L1 <-> Scalar Lane 0 L2+Store + Lane 1 input reduction ===
            "ldp      {srcn:w}, {twn:w}, [{tws}, #24]",
            "mul      v24.4s, v18.4s, v0.s[1]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #32]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #40]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #48]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "str      {s0:w}, [{dsts}]",
            "str      {s1:w}, [{dsts}, #128]",
            "str      {s2:w}, [{dsts}, #256]",
            "str      {s3:w}, [{dsts}, #384]",
            "str      {s4:w}, [{dsts}, #512]",
            "str      {s5:w}, [{dsts}, #640]",
            "str      {s6:w}, [{dsts}, #768]",
            "str      {s7:w}, [{dsts}, #896]",
            "lsr      {xb:w}, {xb:w}, #3",
            "ldrsw    {s0:x}, [{srcs}, #4]",
            "ldrsw    {s1:x}, [{srcs}, #132]",
            "ldrsw    {s2:x}, [{srcs}, #260]",
            "ldrsw    {s3:x}, [{srcs}, #388]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "add      {q0:x}, {s0:x}, {s0:x}, asr #2",
            "add      {q1:x}, {s1:x}, {s1:x}, asr #2",
            "add      {q0:x}, {q0:x}, {xb:x}",
            "add      {q1:x}, {q1:x}, {xb:x}",
            "asr      {q0:x}, {q0:x}, #28",
            "asr      {q1:x}, {q1:x}, #28",
            "msub     {s0:w}, {q0:w}, {wp:w}, {s0:w}",
            "msub     {s1:w}, {q1:w}, {wp:w}, {s1:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "add      {q0:x}, {s2:x}, {s2:x}, asr #2",
            "add      {q1:x}, {s3:x}, {s3:x}, asr #2",
            "add      {q0:x}, {q0:x}, {xb:x}",
            "add      {q1:x}, {q1:x}, {xb:x}",
            "asr      {q0:x}, {q0:x}, #28",
            "asr      {q1:x}, {q1:x}, #28",
            "msub     {s2:w}, {q0:w}, {wp:w}, {s2:w}",
            "msub     {s3:w}, {q1:w}, {wp:w}, {s3:w}",
            "ldrsw    {s4:x}, [{srcs}, #516]",
            "ldrsw    {s5:x}, [{srcs}, #644]",
            "ldrsw    {s6:x}, [{srcs}, #772]",
            "ldrsw    {s7:x}, [{srcs}, #900]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "add      {q0:x}, {s4:x}, {s4:x}, asr #2",
            "add      {q1:x}, {s5:x}, {s5:x}, asr #2",
            "add      {q0:x}, {q0:x}, {xb:x}",
            "add      {q1:x}, {q1:x}, {xb:x}",
            "asr      {q0:x}, {q0:x}, #28",
            "asr      {q1:x}, {q1:x}, #28",
            "msub     {s4:w}, {q0:w}, {wp:w}, {s4:w}",
            "msub     {s5:w}, {q1:w}, {wp:w}, {s5:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "add      {q0:x}, {s6:x}, {s6:x}, asr #2",
            "add      {q1:x}, {s7:x}, {s7:x}, asr #2",
            "add      {q0:x}, {q0:x}, {xb:x}",
            "add      {q1:x}, {q1:x}, {xb:x}",
            "asr      {q0:x}, {q0:x}, #28",
            "asr      {q1:x}, {q1:x}, #28",
            "msub     {s6:w}, {q0:w}, {wp:w}, {s6:w}",
            "msub     {s7:w}, {q1:w}, {wp:w}, {s7:w}",
            "lsl      {xb:w}, {xb:w}, #3",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",

            // === Phase 4: NEON L2+Store <-> Scalar Lane 1 L0+L1+L2+Store ===
            "ldp      {srcn:w}, {twn:w}, [{tws}]",
            "mul      v24.4s, v17.4s, v2.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {srcn:w}",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {srcn:w}",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {srcn:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #16]",
            "str      q16, [{dstn}]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "str      q17, [{dstn}, #128]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "str      q18, [{dstn}, #256]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "str      q19, [{dstn}, #384]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #24]",
            "str      q20, [{dstn}, #512]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #32]",
            "str      q21, [{dstn}, #640]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #40]",
            "str      q22, [{dstn}, #768]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #48]",
            "str      q23, [{dstn}, #896]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "str      {s0:w}, [{dsts}, #4]",
            "str      {s1:w}, [{dsts}, #132]",
            "str      {s2:w}, [{dsts}, #260]",
            "str      {s3:w}, [{dsts}, #388]",
            "str      {s4:w}, [{dsts}, #516]",
            "str      {s5:w}, [{dsts}, #644]",
            "str      {s6:w}, [{dsts}, #772]",
            "str      {s7:w}, [{dsts}, #900]",
            srcn = inout(reg) src_n => _,
            twn = inout(reg) tw_n => _,
            dstn = in(reg) dst_n,
            srcs = in(reg) src_s,
            dsts = in(reg) dst_s,
            tws = in(reg) tw_s,
            s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _, s3 = out(reg) _,
            s4 = out(reg) _, s5 = out(reg) _, s6 = out(reg) _, s7 = out(reg) _,
            q0 = out(reg) _, q1 = out(reg) _, t0 = out(reg) _, t1 = out(reg) _,
            wp = out(reg) _, xb = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Pass 2 for `set_disjoint_2cols` (1 NEON sub-block) using zero-V0-mul Barrett quotient
    /// estimation and writing `[a0.lo, a0.hi]` / `[a1.lo, a1.hi]` directly into the panel
    /// layout via post-indexed `st1 {v.d}[0/1]` (eliminating `out1`/`out2` and the scatter loop).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass2_panel_neon(
        src: *const ZQuad,
        dst0: *mut u8,
        dst1: *mut u8,
        slot_stride_bytes: usize,
        tw: &Radix8Twiddles,
    ) {
        let twp = tw as *const Radix8Twiddles as *const u8;
        core::arch::asm!(
            "ldp q0, q1, [{twp}]",
            "ldp q2, q3, [{twp}, #32]",
            "ldp q16, q17, [{srcp}]",
            "ldp q18, q19, [{srcp}, #32]",
            "ldp q20, q21, [{srcp}, #64]",
            "ldp q22, q23, [{srcp}, #96]",
            // Layer 3
            "mul      v24.4s, v20.4s, v0.s[0]",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",
            // Layer 4
            "mul      v24.4s, v18.4s, v0.s[1]",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            // Layer 5
            "mul      v24.4s, v17.4s, v2.s[0]",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",
            // Shift-add sqrdmulh(x, 10) + mls + direct panel stores
            "sshr     v24.4s, v16.4s, #2",
            "sshr     v25.4s, v17.4s, #2",
            "sshr     v26.4s, v18.4s, #2",
            "sshr     v27.4s, v19.4s, #2",
            "shadd    v24.4s, v24.4s, v16.4s",
            "shadd    v25.4s, v25.4s, v17.4s",
            "shadd    v26.4s, v26.4s, v18.4s",
            "shadd    v27.4s, v27.4s, v19.4s",
            "srshr    v24.4s, v24.4s, #27",
            "srshr    v25.4s, v25.4s, #27",
            "srshr    v26.4s, v26.4s, #27",
            "srshr    v27.4s, v27.4s, #27",
            "sshr     v28.4s, v20.4s, #2",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "sshr     v29.4s, v21.4s, #2",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "sshr     v30.4s, v22.4s, #2",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "sshr     v31.4s, v23.4s, #2",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "shadd    v28.4s, v28.4s, v20.4s",
            "shadd    v29.4s, v29.4s, v21.4s",
            "shadd    v30.4s, v30.4s, v22.4s",
            "shadd    v31.4s, v31.4s, v23.4s",
            "srshr    v28.4s, v28.4s, #27",
            "srshr    v29.4s, v29.4s, #27",
            "srshr    v30.4s, v30.4s, #27",
            "srshr    v31.4s, v31.4s, #27",
            "st1      {{v16.d}}[0], [{d0}], {st}",
            "st1      {{v16.d}}[1], [{d1}], {st}",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "st1      {{v17.d}}[0], [{d0}], {st}",
            "st1      {{v17.d}}[1], [{d1}], {st}",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "st1      {{v18.d}}[0], [{d0}], {st}",
            "st1      {{v18.d}}[1], [{d1}], {st}",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "st1      {{v19.d}}[0], [{d0}], {st}",
            "st1      {{v19.d}}[1], [{d1}], {st}",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "st1      {{v20.d}}[0], [{d0}], {st}",
            "st1      {{v20.d}}[1], [{d1}], {st}",
            "st1      {{v21.d}}[0], [{d0}], {st}",
            "st1      {{v21.d}}[1], [{d1}], {st}",
            "st1      {{v22.d}}[0], [{d0}], {st}",
            "st1      {{v22.d}}[1], [{d1}], {st}",
            "st1      {{v23.d}}[0], [{d0}], {st}",
            "st1      {{v23.d}}[1], [{d1}], {st}",
            srcp = in(reg) src,
            d0 = inout(reg) dst0 => _,
            d1 = inout(reg) dst1 => _,
            st = in(reg) slot_stride_bytes,
            twp = in(reg) twp,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// Hybrid NEON + scalar Pass 2 writing directly into `Crt2BlockA` panels (`pan12`/`pan4`/`tail`):
    /// 1 NEON sub-block writing `[col0, col1]` via `st1 {v.d}[0/1]` interleaved with 2 adjacent
    /// scalar lanes (`[lo, hi]` of one column, 88 M-pipe cycles, `ldp` scalar twiddles).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ntt4x_pass2_panel_hybrid(
        src_n: *const ZQuad,
        dst_n0: *mut u8,
        dst_n1: *mut u8,
        tw_n: *const Radix8Twiddles,
        src_s: *const i32,
        dst_s: *mut u8,
        tw_s: *const ScalarR8Twiddles,
        slot_stride_bytes: usize,
    ) {
        core::arch::asm!(
            "ldp q0, q1, [{twn}]",
            "ldp q2, q3, [{twn}, #32]",
            "ldp q16, q17, [{srcn}]",
            "ldp q18, q19, [{srcn}, #32]",
            "ldp q20, q21, [{srcn}, #64]",
            "ldp q22, q23, [{srcn}, #96]",
            "movz {xb:w}, #0x4000, lsl #16",
            "ldr  {wp:w}, [{tws}, #56]",
            "ldr  {s0:w}, [{srcs}]",
            "ldr  {s1:w}, [{srcs}, #16]",
            "ldr  {s2:w}, [{srcs}, #32]",
            "ldr  {s3:w}, [{srcs}, #48]",
            "ldr  {s4:w}, [{srcs}, #64]",
            "ldr  {s5:w}, [{srcs}, #80]",
            "ldr  {s6:w}, [{srcs}, #96]",
            "ldr  {s7:w}, [{srcs}, #112]",
            "ldp  {srcn:w}, {twn:w}, [{tws}]",

            // === Phase 1: NEON L3 <-> Scalar Lane 0 L3 + L4(lo) ===
            "mul      v24.4s, v20.4s, v0.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {srcn:w}",
            "sqrdmulh v28.4s, v20.4s, v1.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {srcn:w}",
            "mul      v25.4s, v21.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v21.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v22.4s, v0.s[0]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v30.4s, v22.4s, v1.s[0]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v0.s[0]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[0]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {srcn:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v20.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v21.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #16]",
            "sub      v22.4s, v18.4s, v26.4s",
            "add      v18.4s, v18.4s, v26.4s",
            "sub      v23.4s, v19.4s, v27.4s",
            "add      v19.4s, v19.4s, v27.4s",

            // === Phase 2: NEON L4 <-> Scalar Lane 0 L4(hi)+L5 + Barrett + Store ===
            "mul      v24.4s, v18.4s, v0.s[1]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v28.4s, v18.4s, v1.s[1]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v25.4s, v19.4s, v0.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v1.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #24]",
            "mul      v26.4s, v22.4s, v0.s[2]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #32]",
            "sqrdmulh v30.4s, v22.4s, v1.s[2]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v0.s[2]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[2]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #40]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #48]",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "sub      v18.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v17.4s, v25.4s",
            "add      v17.4s, v17.4s, v25.4s",
            "sub      v22.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v21.4s, v27.4s",
            "add      v21.4s, v21.4s, v27.4s",
            // Scalar Lane 0 final Barrett + Store
            "lsr      {xb:w}, {xb:w}, #3",
            "add      {q0:w}, {s0:w}, {s0:w}, asr #2",
            "add      {q1:w}, {s1:w}, {s1:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s0:w}, {q0:w}, {wp:w}, {s0:w}",
            "msub     {s1:w}, {q1:w}, {wp:w}, {s1:w}",
            "add      {q0:w}, {s2:w}, {s2:w}, asr #2",
            "add      {q1:w}, {s3:w}, {s3:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s2:w}, {q0:w}, {wp:w}, {s2:w}",
            "msub     {s3:w}, {q1:w}, {wp:w}, {s3:w}",
            "add      {q0:w}, {s4:w}, {s4:w}, asr #2",
            "add      {q1:w}, {s5:w}, {s5:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s4:w}, {q0:w}, {wp:w}, {s4:w}",
            "msub     {s5:w}, {q1:w}, {wp:w}, {s5:w}",
            "add      {q0:w}, {s6:w}, {s6:w}, asr #2",
            "add      {q1:w}, {s7:w}, {s7:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s6:w}, {q0:w}, {wp:w}, {s6:w}",
            "msub     {s7:w}, {q1:w}, {wp:w}, {s7:w}",
            "lsl      {xb:w}, {xb:w}, #3",
            "mov      {q0:x}, {dsts}",
            "lsl      {q1:x}, {st}, #1",
            "add      {t0:x}, {q1:x}, {st}",
            "str      {s0:w}, [{q0:x}]",
            "str      {s1:w}, [{q0:x}, {st}]",
            "str      {s2:w}, [{q0:x}, {q1:x}]",
            "str      {s3:w}, [{q0:x}, {t0:x}]",
            "add      {q0:x}, {q0:x}, {st}, lsl #2",
            "str      {s4:w}, [{q0:x}]",
            "str      {s5:w}, [{q0:x}, {st}]",
            "str      {s6:w}, [{q0:x}, {q1:x}]",
            "str      {s7:w}, [{q0:x}, {t0:x}]",

            // === Phase 3: NEON L5 <-> Scalar Lane 1 Load + L3 + L4(lo) ===
            "ldr      {s0:w}, [{srcs}, #4]",
            "ldr      {s1:w}, [{srcs}, #20]",
            "ldr      {s2:w}, [{srcs}, #36]",
            "ldr      {s3:w}, [{srcs}, #52]",
            "ldr      {s4:w}, [{srcs}, #68]",
            "ldr      {s5:w}, [{srcs}, #84]",
            "ldr      {s6:w}, [{srcs}, #100]",
            "ldr      {s7:w}, [{srcs}, #116]",
            "ldp      {srcn:w}, {twn:w}, [{tws}]",
            "mul      v24.4s, v17.4s, v2.s[0]",
            "smaddl   {q0:x}, {s4:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s4:w}, {srcn:w}",
            "sqrdmulh v28.4s, v17.4s, v3.s[0]",
            "smaddl   {q1:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s5:w}, {srcn:w}",
            "mul      v25.4s, v19.4s, v2.s[1]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v29.4s, v19.4s, v3.s[1]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s4:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s5:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "mul      v26.4s, v21.4s, v2.s[2]",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sqrdmulh v30.4s, v21.4s, v3.s[2]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "mul      v27.4s, v23.4s, v2.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v3.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s2:w}, {t0:w}",
            "add      {s2:w}, {s2:w}, {t0:w}",
            "sub      {s7:w}, {s3:w}, {t1:w}",
            "add      {s3:w}, {s3:w}, {t1:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #8]",
            "mls      v24.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s2:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s2:w}, {srcn:w}",
            "mls      v25.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "mls      v26.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "mls      v27.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s2:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s1:w}, {t1:w}",
            "add      {s1:w}, {s1:w}, {t1:w}",
            "sub      v17.4s, v16.4s, v24.4s",
            "add      v16.4s, v16.4s, v24.4s",
            "sub      v19.4s, v18.4s, v25.4s",
            "add      v18.4s, v18.4s, v25.4s",
            "sub      v21.4s, v20.4s, v26.4s",
            "add      v20.4s, v20.4s, v26.4s",
            "sub      v23.4s, v22.4s, v27.4s",
            "add      v22.4s, v22.4s, v27.4s",

            // === Phase 4: NEON Barrett+Panel Store <-> Scalar Lane 1 L4(hi)+L5+Barrett+Store ===
            // Balance V0 vs decode: 6 shift-add quotients + 2 sqrdmulh quotients (92 V0 vs 92.5 decode).
            "ldp      {srcn:w}, {twn:w}, [{tws}, #16]",
            "sshr     v24.4s, v16.4s, #2",
            "smaddl   {q0:x}, {s6:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s6:w}, {srcn:w}",
            "sshr     v25.4s, v17.4s, #2",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "sshr     v26.4s, v18.4s, #2",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sshr     v27.4s, v19.4s, #2",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s6:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s5:w}, {t1:w}",
            "add      {s5:w}, {s5:w}, {t1:w}",
            "shadd    v24.4s, v24.4s, v16.4s",
            "shadd    v25.4s, v25.4s, v17.4s",
            "shadd    v26.4s, v26.4s, v18.4s",
            "shadd    v27.4s, v27.4s, v19.4s",
            "srshr    v24.4s, v24.4s, #27",
            "srshr    v25.4s, v25.4s, #27",
            "srshr    v26.4s, v26.4s, #27",
            "srshr    v27.4s, v27.4s, #27",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #24]",
            "sshr     v28.4s, v20.4s, #2",
            "mls      v16.4s, v24.4s, v0.s[3]",
            "smaddl   {q0:x}, {s1:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s1:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #32]",
            "sshr     v29.4s, v21.4s, #2",
            "mls      v17.4s, v25.4s, v0.s[3]",
            "smaddl   {q1:x}, {s3:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s3:w}, {srcn:w}",
            "sqrdmulh v30.4s, v22.4s, v1.s[3]",
            "mls      v18.4s, v26.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "sqrdmulh v31.4s, v23.4s, v1.s[3]",
            "mls      v19.4s, v27.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s1:w}, {s0:w}, {t0:w}",
            "add      {s0:w}, {s0:w}, {t0:w}",
            "sub      {s3:w}, {s2:w}, {t1:w}",
            "add      {s2:w}, {s2:w}, {t1:w}",
            "shadd    v28.4s, v28.4s, v20.4s",
            "shadd    v29.4s, v29.4s, v21.4s",
            "srshr    v28.4s, v28.4s, #27",
            "srshr    v29.4s, v29.4s, #27",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #40]",
            "st1      {{v16.d}}[0], [{dn0}], {st}",
            "st1      {{v16.d}}[1], [{dn1}], {st}",
            "mls      v20.4s, v28.4s, v0.s[3]",
            "smaddl   {q0:x}, {s5:w}, {twn:w}, {xb:x}",
            "mul      {t0:w}, {s5:w}, {srcn:w}",
            "ldp      {srcn:w}, {twn:w}, [{tws}, #48]",
            "st1      {{v17.d}}[0], [{dn0}], {st}",
            "st1      {{v17.d}}[1], [{dn1}], {st}",
            "mls      v21.4s, v29.4s, v0.s[3]",
            "smaddl   {q1:x}, {s7:w}, {twn:w}, {xb:x}",
            "mul      {t1:w}, {s7:w}, {srcn:w}",
            "st1      {{v18.d}}[0], [{dn0}], {st}",
            "st1      {{v18.d}}[1], [{dn1}], {st}",
            "mls      v22.4s, v30.4s, v0.s[3]",
            "asr      {q0:x}, {q0:x}, #31",
            "msub     {t0:w}, {q0:w}, {wp:w}, {t0:w}",
            "st1      {{v19.d}}[0], [{dn0}], {st}",
            "st1      {{v19.d}}[1], [{dn1}], {st}",
            "mls      v23.4s, v31.4s, v0.s[3]",
            "asr      {q1:x}, {q1:x}, #31",
            "msub     {t1:w}, {q1:w}, {wp:w}, {t1:w}",
            "sub      {s5:w}, {s4:w}, {t0:w}",
            "add      {s4:w}, {s4:w}, {t0:w}",
            "sub      {s7:w}, {s6:w}, {t1:w}",
            "add      {s6:w}, {s6:w}, {t1:w}",
            "st1      {{v20.d}}[0], [{dn0}], {st}",
            "st1      {{v20.d}}[1], [{dn1}], {st}",
            "lsr      {xb:w}, {xb:w}, #3",
            "add      {q0:w}, {s0:w}, {s0:w}, asr #2",
            "add      {q1:w}, {s1:w}, {s1:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s0:w}, {q0:w}, {wp:w}, {s0:w}",
            "msub     {s1:w}, {q1:w}, {wp:w}, {s1:w}",
            "st1      {{v21.d}}[0], [{dn0}], {st}",
            "st1      {{v21.d}}[1], [{dn1}], {st}",
            "add      {q0:w}, {s2:w}, {s2:w}, asr #2",
            "add      {q1:w}, {s3:w}, {s3:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s2:w}, {q0:w}, {wp:w}, {s2:w}",
            "msub     {s3:w}, {q1:w}, {wp:w}, {s3:w}",
            "st1      {{v22.d}}[0], [{dn0}], {st}",
            "st1      {{v22.d}}[1], [{dn1}], {st}",
            "add      {q0:w}, {s4:w}, {s4:w}, asr #2",
            "add      {q1:w}, {s5:w}, {s5:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s4:w}, {q0:w}, {wp:w}, {s4:w}",
            "msub     {s5:w}, {q1:w}, {wp:w}, {s5:w}",
            "st1      {{v23.d}}[0], [{dn0}], {st}",
            "st1      {{v23.d}}[1], [{dn1}], {st}",
            "add      {q0:w}, {s6:w}, {s6:w}, asr #2",
            "add      {q1:w}, {s7:w}, {s7:w}, asr #2",
            "add      {q0:w}, {q0:w}, {xb:w}",
            "add      {q1:w}, {q1:w}, {xb:w}",
            "asr      {q0:w}, {q0:w}, #28",
            "asr      {q1:w}, {q1:w}, #28",
            "msub     {s6:w}, {q0:w}, {wp:w}, {s6:w}",
            "msub     {s7:w}, {q1:w}, {wp:w}, {s7:w}",
            "add      {q0:x}, {dsts}, #4",
            "lsl      {q1:x}, {st}, #1",
            "add      {t0:x}, {q1:x}, {st}",
            "str      {s0:w}, [{q0:x}]",
            "str      {s1:w}, [{q0:x}, {st}]",
            "str      {s2:w}, [{q0:x}, {q1:x}]",
            "str      {s3:w}, [{q0:x}, {t0:x}]",
            "add      {q0:x}, {q0:x}, {st}, lsl #2",
            "str      {s4:w}, [{q0:x}]",
            "str      {s5:w}, [{q0:x}, {st}]",
            "str      {s6:w}, [{q0:x}, {q1:x}]",
            "str      {s7:w}, [{q0:x}, {t0:x}]",
            srcn = inout(reg) src_n => _,
            twn = inout(reg) tw_n => _,
            dn0 = inout(reg) dst_n0 => _,
            dn1 = inout(reg) dst_n1 => _,
            srcs = in(reg) src_s,
            dsts = in(reg) dst_s,
            tws = in(reg) tw_s,
            st = in(reg) slot_stride_bytes,
            s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _, s3 = out(reg) _,
            s4 = out(reg) _, s5 = out(reg) _, s6 = out(reg) _, s7 = out(reg) _,
            q0 = out(reg) _, q1 = out(reg) _, t0 = out(reg) _, t1 = out(reg) _,
            wp = out(reg) _, xb = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// 2-prime CRT-NTT transformed matrix block grouped into 12-row (`24`-stream) panels,
    /// 4-row (`8`-stream) panels, and scalar remainder rows (`kappa % 4`).
    pub struct Crt2BlockA {
        kappa: usize,
        n_pan12: usize,
        n_pan4: usize,
        rem: usize,
        stride: usize,
        pan12: Vec<Panel24I32>,
        pan4: Vec<Panel8I32>,
        tail: Vec<[i32; 2]>,
    }

    impl Crt2BlockA {
        pub fn new(kappa: usize, max_cols: usize) -> Self {
            let n_pan12 = kappa / 12;
            let rem12 = kappa % 12;
            let n_pan4 = rem12 / 4;
            let rem = rem12 % 4;
            Self {
                kappa,
                n_pan12,
                n_pan4,
                rem,
                stride: max_cols,
                pan12: vec![Panel24I32::ZERO; CRT2_SLOTS * n_pan12 * max_cols],
                pan4: vec![Panel8I32::ZERO; CRT2_SLOTS * n_pan4 * max_cols],
                tail: vec![[0i32; 2]; CRT2_SLOTS * rem * max_cols],
            }
        }

        /// Transform one `Rq` matrix entry into balanced 32-bit limbs `(lo, hi)` and forward-NTT
        /// both limbs modulo `P1` and `P2`, storing at `(row, col_in_blk)`.
        ///
        /// # Safety
        /// Caller must ensure no other thread concurrently accesses `col_in_blk` across any `row`.
        pub unsafe fn set_disjoint_col(&self, row: usize, col_in_blk: usize, a: &Rq) {
            debug_assert!(row < self.kappa && col_in_blk < self.stride);
            let mut lo1 = [0i32; D];
            let mut hi1 = [0i32; D];
            for k in 0..D {
                let x = a.0[k].0;
                let v = if x > HALF_P_GOLD {
                    x.wrapping_sub(P) as i64
                } else {
                    x as i64
                };
                let lo = v as i32;
                let hi = ((v - (lo as i64)) >> 32) as i32;
                lo1[k] = lo;
                hi1[k] = hi;
            }
            let mut lo2 = lo1;
            let mut hi2 = hi1;
            ntt_fwd_64(&mut lo1, &T1, true);
            ntt_fwd_64(&mut hi1, &T1, true);
            ntt_fwd_64(&mut lo2, &T2, true);
            ntt_fwd_64(&mut hi2, &T2, true);

            let pan12_rows = self.n_pan12 * 12;
            let pan4_end = pan12_rows + self.n_pan4 * 4;
            let stride = self.stride;

            if row < pan12_rows {
                let p = row / 12;
                let lane = (row % 12) * 2;
                let ptr = self.pan12.as_ptr() as *mut Panel24I32;
                for s in 0..D {
                    let idx1 = (s * self.n_pan12 + p) * stride + col_in_blk;
                    let d1 = &mut (*ptr.add(idx1)).0;
                    d1[lane] = lo1[s];
                    d1[lane + 1] = hi1[s];
                    let idx2 = ((D + s) * self.n_pan12 + p) * stride + col_in_blk;
                    let d2 = &mut (*ptr.add(idx2)).0;
                    d2[lane] = lo2[s];
                    d2[lane + 1] = hi2[s];
                }
            } else if row < pan4_end {
                let p = (row - pan12_rows) / 4;
                let lane = ((row - pan12_rows) % 4) * 2;
                let ptr = self.pan4.as_ptr() as *mut Panel8I32;
                for s in 0..D {
                    let idx1 = (s * self.n_pan4 + p) * stride + col_in_blk;
                    let d1 = &mut (*ptr.add(idx1)).0;
                    d1[lane] = lo1[s];
                    d1[lane + 1] = hi1[s];
                    let idx2 = ((D + s) * self.n_pan4 + p) * stride + col_in_blk;
                    let d2 = &mut (*ptr.add(idx2)).0;
                    d2[lane] = lo2[s];
                    d2[lane + 1] = hi2[s];
                }
            } else {
                let tr = row - pan4_end;
                let ptr = self.tail.as_ptr() as *mut [i32; 2];
                for s in 0..D {
                    let idx1 = (s * self.rem + tr) * stride + col_in_blk;
                    *ptr.add(idx1) = [lo1[s], hi1[s]];
                    let idx2 = ((D + s) * self.rem + tr) * stride + col_in_blk;
                    *ptr.add(idx2) = [lo2[s], hi2[s]];
                }
            }
        }

        /// Optimized AArch64 `set_disjoint_2cols`: vectorized NEON limb split, zero `memset`,
        /// hybrid NEON + scalar M-pipe NTT with shift-add Barrett quotient, and direct panel writes.
        #[cfg(target_arch = "aarch64")]
        #[inline(never)]
        unsafe fn set_disjoint_2cols_opt(&self, row: usize, col0: usize, a0: &Rq, a1: &Rq) {
            use core::mem::MaybeUninit;
            let mut in_vecs = [MaybeUninit::<ZQuad>::uninit(); D];
            let mut tmp1 = [MaybeUninit::<ZQuad>::uninit(); D];
            let mut tmp2 = [MaybeUninit::<ZQuad>::uninit(); D];

            let in_ptr = in_vecs.as_mut_ptr() as *mut ZQuad;
            split_2cols_neon(a0, a1, in_ptr);

            let in_ro = in_ptr as *const ZQuad;
            let tmp1_ptr = tmp1.as_mut_ptr() as *mut ZQuad;
            let tmp2_ptr = tmp2.as_mut_ptr() as *mut ZQuad;
            let tmp_ptrs = [tmp1_ptr, tmp2_ptr];
            let tw_p1 = [&T1.r8_pass1 as *const Radix8Twiddles, &T2.r8_pass1 as *const Radix8Twiddles];
            let tw_p1_sc = [
                &T1.r8_pass1_sc as *const ScalarR8Twiddles,
                &T2.r8_pass1_sc as *const ScalarR8Twiddles,
            ];

            // Pass 1 across both primes: 10 paired (1 NEON + 2 scalar lanes) + 1 NEON.
            // Keep the loop rolled via `black_box` to avoid 10x unrolling of ~375-insn asm blocks.
            static PAIRS: [(u8, u8, u8, u8, u8); 10] = [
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
            let pairs: &[(u8, u8, u8, u8, u8)] = core::hint::black_box(&PAIRS);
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

            // Compute panel layout parameters once for direct Pass-2 stores (pan12 / pan4 / tail).
            let pan12_rows = self.n_pan12 * 12;
            let pan4_end = pan12_rows + self.n_pan4 * 4;
            let stride = self.stride;
            let (p1_base, slot_stride_bytes, col1_off_bytes): (*mut u8, usize, usize) =
                if row < pan12_rows {
                    let p = row / 12;
                    let lane = (row % 12) * 2;
                    let elem_bytes = core::mem::size_of::<Panel24I32>(); // 96
                    let base = (self.pan12.as_ptr() as *mut u8)
                        .add((p * stride + col0) * elem_bytes + lane * 4);
                    (base, self.n_pan12 * stride * elem_bytes, elem_bytes)
                } else if row < pan4_end {
                    let p = (row - pan12_rows) / 4;
                    let lane = ((row - pan12_rows) % 4) * 2;
                    let elem_bytes = core::mem::size_of::<Panel8I32>(); // 32
                    let base = (self.pan4.as_ptr() as *mut u8)
                        .add((p * stride + col0) * elem_bytes + lane * 4);
                    (base, self.n_pan4 * stride * elem_bytes, elem_bytes)
                } else {
                    let tr = row - pan4_end;
                    let elem_bytes = core::mem::size_of::<[i32; 2]>(); // 8
                    let base = (self.tail.as_ptr() as *mut u8)
                        .add((tr * stride + col0) * elem_bytes);
                    (base, self.rem * stride * elem_bytes, elem_bytes)
                };
            let p2_base = p1_base.add(D * slot_stride_bytes);
            let p_bases = [p1_base, p2_base];
            let tw_p2 = [T1.r8_pass2.as_ptr(), T2.r8_pass2.as_ptr()];
            let tw_p2_sc = [T1.r8_pass2_sc.as_ptr(), T2.r8_pass2_sc.as_ptr()];

            // Pass 2 across both primes: 10 paired (1 NEON + 2 scalar lanes) + 1 NEON.
            for &(np, nb, sp, sb, sl0) in pairs {
                let np_u = np as usize;
                let nb_u = nb as usize;
                let sp_u = sp as usize;
                let sb_u = sb as usize;
                let l0 = sl0 as usize;
                let dst_n0 = (*p_bases.get_unchecked(np_u)).add((nb_u * 8) * slot_stride_bytes);
                let sc_col_off = (l0 >> 1) * col1_off_bytes;
                ntt4x_pass2_panel_hybrid(
                    (*tmp_ptrs.get_unchecked(np_u)).add(nb_u * 8) as *const ZQuad,
                    dst_n0,
                    dst_n0.add(col1_off_bytes),
                    (*tw_p2.get_unchecked(np_u)).add(nb_u),
                    ((*tmp_ptrs.get_unchecked(sp_u)).add(sb_u * 8) as *const i32).add(l0),
                    (*p_bases.get_unchecked(sp_u)).add((sb_u * 8) * slot_stride_bytes + sc_col_off),
                    (*tw_p2_sc.get_unchecked(sp_u)).add(sb_u),
                    slot_stride_bytes,
                );
            }
            let d0 = p2_base.add((4 * 8) * slot_stride_bytes);
            ntt4x_pass2_panel_neon(
                tmp2_ptr.add(4 * 8) as *const ZQuad,
                d0,
                d0.add(col1_off_bytes),
                slot_stride_bytes,
                &T2.r8_pass2[4],
            );
        }

        /// In-order-scheduled pure-NEON `set_disjoint_2cols` for in-order Arm cores.
        #[cfg(target_arch = "aarch64")]
        #[inline(never)]
        unsafe fn set_disjoint_2cols_a35(&self, row: usize, col0: usize, a0: &Rq, a1: &Rq) {
            use core::mem::MaybeUninit;
            let mut in_vecs = [MaybeUninit::<ZQuad>::uninit(); D];
            let mut tmp = [MaybeUninit::<ZQuad>::uninit(); D];

            let in_ptr = in_vecs.as_mut_ptr() as *mut ZQuad;
            split_2cols_neon(a0, a1, in_ptr);

            let pan12_rows = self.n_pan12 * 12;
            let pan4_end = pan12_rows + self.n_pan4 * 4;
            let stride = self.stride;
            let (p1_base, slot_stride_bytes, col1_off_bytes): (*mut u8, usize, usize) =
                if row < pan12_rows {
                    let p = row / 12;
                    let lane = (row % 12) * 2;
                    let elem_bytes = core::mem::size_of::<Panel24I32>();
                    let base = (self.pan12.as_ptr() as *mut u8)
                        .add((p * stride + col0) * elem_bytes + lane * 4);
                    (base, self.n_pan12 * stride * elem_bytes, elem_bytes)
                } else if row < pan4_end {
                    let p = (row - pan12_rows) / 4;
                    let lane = ((row - pan12_rows) % 4) * 2;
                    let elem_bytes = core::mem::size_of::<Panel8I32>();
                    let base = (self.pan4.as_ptr() as *mut u8)
                        .add((p * stride + col0) * elem_bytes + lane * 4);
                    (base, self.n_pan4 * stride * elem_bytes, elem_bytes)
                } else {
                    let tr = row - pan4_end;
                    let elem_bytes = core::mem::size_of::<[i32; 2]>();
                    let base = (self.tail.as_ptr() as *mut u8)
                        .add((tr * stride + col0) * elem_bytes);
                    (base, self.rem * stride * elem_bytes, elem_bytes)
                };
            let p2_base = p1_base.add(D * slot_stride_bytes);

            let in_ro = in_ptr as *const ZQuad;
            let tmp_ptr = tmp.as_mut_ptr() as *mut ZQuad;
            let tmp_ro = tmp_ptr as *const ZQuad;

            ntt4x_pass1_reduce_a35_all8(in_ro, tmp_ptr, &T1.r8_pass1);
            ntt4x_pass2_panel_a35_all8(
                tmp_ro,
                p1_base,
                p1_base.add(col1_off_bytes),
                slot_stride_bytes,
                T1.r8_pass2.as_ptr(),
            );

            ntt4x_pass1_reduce_a35_all8(in_ro, tmp_ptr, &T2.r8_pass1);
            ntt4x_pass2_panel_a35_all8(
                tmp_ro,
                p2_base,
                p2_base.add(col1_off_bytes),
                slot_stride_bytes,
                T2.r8_pass2.as_ptr(),
            );
        }

        /// Transform 2 consecutive matrix entries `(a0, a1)` at `(row, col0..col0+2)` in one
        /// 4-way batched NTT per prime (`[a0.lo, a0.hi, a1.lo, a1.hi]`).
        ///
        /// On AArch64, in-order Arm cores use `set_disjoint_2cols_a35` and out-of-order cores
        /// use `set_disjoint_2cols_opt`.
        ///
        /// # Safety
        /// Caller must ensure no other thread concurrently accesses `col0` or `col0 + 1`.
        pub unsafe fn set_disjoint_2cols(&self, row: usize, col0: usize, a0: &Rq, a1: &Rq) {
            debug_assert!(row < self.kappa && col0 + 2 <= self.stride);
            #[cfg(target_arch = "aarch64")]
            {
                if in_order_arm_core() {
                    self.set_disjoint_2cols_a35(row, col0, a0, a1);
                } else {
                    self.set_disjoint_2cols_opt(row, col0, a0, a1);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                self.set_disjoint_col(row, col0, a0);
                self.set_disjoint_col(row, col0 + 1, a1);
            }
        }

        pub fn set(&mut self, row: usize, col_in_blk: usize, a: &Rq) {
            // SAFETY: `&mut self` guarantees exclusive access.
            unsafe { self.set_disjoint_col(row, col_in_blk, a) };
        }

        pub fn set_2cols(&mut self, row: usize, col0: usize, a0: &Rq, a1: &Rq) {
            // SAFETY: `&mut self` guarantees exclusive access.
            unsafe { self.set_disjoint_2cols(row, col0, a0, a1) };
        }
    }

    /// Shared `Crt2BlockA` populated in parallel by workers across disjoint `col_in_blk` ranges
    /// separated by thread barriers.
    pub struct SharedCrt2BlockA(core::cell::UnsafeCell<Crt2BlockA>);

    // SAFETY: Disjoint column writes and read-only MAC phases are separated by barriers.
    unsafe impl Sync for SharedCrt2BlockA {}

    impl SharedCrt2BlockA {
        pub fn new(kappa: usize, max_cols: usize) -> Self {
            Self(core::cell::UnsafeCell::new(Crt2BlockA::new(kappa, max_cols)))
        }

        /// # Safety
        /// No other thread may concurrently access `col_in_blk`.
        #[inline]
        pub unsafe fn set_disjoint_col(&self, row: usize, col_in_blk: usize, a: &Rq) {
            (*self.0.get()).set_disjoint_col(row, col_in_blk, a);
        }

        /// # Safety
        /// No other thread may concurrently access `col0` or `col0 + 1`.
        #[inline]
        pub unsafe fn set_disjoint_2cols(&self, row: usize, col0: usize, a0: &Rq, a1: &Rq) {
            (*self.0.get()).set_disjoint_2cols(row, col0, a0, a1);
        }

        /// # Safety
        /// All writers must have synchronized via barrier before reading.
        #[inline]
        pub unsafe fn as_ref_ro(&self) -> &Crt2BlockA {
            &*self.0.get()
        }
    }

    /// Column slab width for the L1D-resident slabbed camera MAC path.
    ///
    /// At `kappa = 12`, one slot of a `32`-column slab occupies `32 * 96 B = 3.0 KiB` in L1D, and
    /// padding even slab widths by `+1` column (`33 * 96 B = 3,168 B` per slot, `396 KiB` = `99`
    /// 4-KiB pages per slab) eliminates both L1D/L2 set-aliasing across 128 slots and L2 TLB
    /// thrashing during parallel matrix expansion.
    pub const CRT2_SLAB_COLS: usize = 32;

    /// Slabbed matrix-A block composed of `ceil(max_cols / slab_cols)` independent
    /// [`SharedCrt2BlockA`] slabs, each padded to an odd column stride to eliminate power-of-two
    /// cache-set aliasing across the `128` CRT2 NTT slots.
    pub struct SharedCrt2SlabA {
        kappa: usize,
        slab_cols: usize,
        max_cols: usize,
        slabs: Vec<SharedCrt2BlockA>,
    }

    /// Read-only view of a [`SharedCrt2SlabA`] after the parallel expansion barrier.
    #[derive(Clone, Copy)]
    pub struct Crt2SlabARef<'a>(&'a SharedCrt2SlabA);

    impl SharedCrt2SlabA {
        pub fn new(kappa: usize, max_cols: usize, slab_cols: usize) -> Self {
            let max_cols = max_cols.max(1);
            let slab_cols = slab_cols.max(1);
            let n_slabs = max_cols.div_ceil(slab_cols);
            let slabs = (0..n_slabs)
                .map(|s_idx| {
                    let s_cols = (max_cols - s_idx * slab_cols).min(slab_cols);
                    let padded_cols = if s_cols.is_multiple_of(2) {
                        s_cols + 1
                    } else {
                        s_cols
                    };
                    SharedCrt2BlockA::new(kappa, padded_cols)
                })
                .collect();
            Self {
                kappa,
                slab_cols,
                max_cols,
                slabs,
            }
        }

        #[inline]
        pub fn kappa(&self) -> usize {
            self.kappa
        }

        #[inline]
        pub fn slab_cols(&self) -> usize {
            self.slab_cols
        }

        #[inline]
        pub fn max_cols(&self) -> usize {
            self.max_cols
        }

        /// # Safety
        /// No other thread may concurrently access `col_in_blk`.
        #[inline]
        pub unsafe fn set_disjoint_col(&self, row: usize, col_in_blk: usize, a: &Rq) {
            debug_assert!(col_in_blk < self.max_cols);
            let slab = col_in_blk / self.slab_cols;
            let local = col_in_blk % self.slab_cols;
            self.slabs[slab].set_disjoint_col(row, local, a);
        }

        /// # Safety
        /// No other thread may concurrently access `col0` or `col0 + 1`.
        #[inline]
        pub unsafe fn set_disjoint_2cols(&self, row: usize, col0: usize, a0: &Rq, a1: &Rq) {
            debug_assert!(col0 + 2 <= self.max_cols);
            let slab = col0 / self.slab_cols;
            let local = col0 % self.slab_cols;
            if local + 2 <= self.slab_cols {
                self.slabs[slab].set_disjoint_2cols(row, local, a0, a1);
            } else {
                self.set_disjoint_col(row, col0, a0);
                self.set_disjoint_col(row, col0 + 1, a1);
            }
        }

        /// # Safety
        /// All writers must have synchronized via barrier before reading.
        #[inline]
        pub unsafe fn as_ref_ro(&self) -> Crt2SlabARef<'_> {
            Crt2SlabARef(self)
        }
    }

    impl<'a> Crt2SlabARef<'a> {
        #[inline]
        fn slab(&self, idx: usize) -> &'a Crt2BlockA {
            // SAFETY: `Crt2SlabARef` is only constructed after the writer barrier.
            unsafe { self.0.slabs[idx].as_ref_ro() }
        }
    }

    /// Persistent `i64` CRT-NTT accumulator for one chunk across up to `CRT2_FLUSH_COLS = 512`
    /// columns (`24.5 KB` per chunk at `kappa = 12`).
    #[derive(Clone)]
    pub struct Crt2Acc {
        kappa: usize,
        n_pan12: usize,
        n_pan4: usize,
        rem: usize,
        pan12: Vec<Acc24I64>,
        pan4: Vec<Acc8I64>,
        tail: Vec<[i64; 2]>,
    }

    impl Crt2Acc {
        pub fn new(kappa: usize) -> Self {
            let n_pan12 = kappa / 12;
            let rem12 = kappa % 12;
            let n_pan4 = rem12 / 4;
            let rem = rem12 % 4;
            Self {
                kappa,
                n_pan12,
                n_pan4,
                rem,
                pan12: vec![Acc24I64::ZERO; CRT2_SLOTS * n_pan12],
                pan4: vec![Acc8I64::ZERO; CRT2_SLOTS * n_pan4],
                tail: vec![[0i64; 2]; CRT2_SLOTS * rem],
            }
        }

        /// Reduce all accumulated `i64` NTT lanes mod `(P1, P2)`, run inverse 64-point NTTs,
        /// reconstruct exact signed 32-bit limb sums via CRT, add into `dst[0..kappa]` mod `P`,
        /// and reset the accumulator to zero.
        pub fn flush_into(&mut self, dst: &mut [[F; D]]) {
            assert_eq!(dst.len(), self.kappa);
            assert_eq!(self.pan12.len(), CRT2_SLOTS * self.n_pan12);
            assert_eq!(self.pan4.len(), CRT2_SLOTS * self.n_pan4);
            assert_eq!(self.tail.len(), CRT2_SLOTS * self.rem);

            let mut row = 0usize;

            let stride12 = self.n_pan12 * core::mem::size_of::<Acc24I64>();
            let p2_off12 = D * stride12;
            for p in 0..self.n_pan12 {
                for r in 0..12 {
                    // SAFETY: `p < self.n_pan12`, `r * 2 + 2 <= 24`, and `self.pan12` has `2 * D * n_pan12` entries.
                    unsafe {
                        let p1_base = (self.pan12.as_mut_ptr().add(p) as *mut i64).add(r * 2);
                        let p2_base = p1_base.byte_add(p2_off12);
                        flush_row_strided::<true>(p1_base, p2_base, stride12, &mut dst[row]);
                    }
                    row += 1;
                }
            }

            let stride4 = self.n_pan4 * core::mem::size_of::<Acc8I64>();
            let p2_off4 = D * stride4;
            for p in 0..self.n_pan4 {
                for r in 0..4 {
                    // SAFETY: `p < self.n_pan4`, `r * 2 + 2 <= 8`, and `self.pan4` has `2 * D * n_pan4` entries.
                    unsafe {
                        let p1_base = (self.pan4.as_mut_ptr().add(p) as *mut i64).add(r * 2);
                        let p2_base = p1_base.byte_add(p2_off4);
                        flush_row_strided::<true>(p1_base, p2_base, stride4, &mut dst[row]);
                    }
                    row += 1;
                }
            }

            let stride_tail = self.rem * core::mem::size_of::<[i64; 2]>();
            let p2_off_tail = D * stride_tail;
            for tr in 0..self.rem {
                // SAFETY: `tr < self.rem` and `self.tail` has `2 * D * rem` entries.
                unsafe {
                    let p1_base = self.tail.as_mut_ptr().add(tr) as *mut i64;
                    let p2_base = p1_base.byte_add(p2_off_tail);
                    flush_row_strided::<true>(p1_base, p2_base, stride_tail, &mut dst[row]);
                }
                row += 1;
            }
        }
    }

    impl Crt2AccGroup {
        /// Overwrite every accumulator with zero through volatile stores.
        pub fn zeroize(&mut self) {
            for a in self.pan12.iter_mut() {
                // SAFETY: valid, aligned element.
                unsafe { core::ptr::write_volatile(a, Acc24I64::ZERO) };
            }
            for a in self.pan4.iter_mut() {
                // SAFETY: valid, aligned element.
                unsafe { core::ptr::write_volatile(a, Acc8I64::ZERO) };
            }
            for a in self.tail.iter_mut() {
                // SAFETY: valid, aligned element.
                unsafe { core::ptr::write_volatile(a, [0i64; 2]) };
            }
        }
    }

    /// Flush one row whose `D` `(lo, hi)` `i64` accumulator pairs for `P1` and `P2` lie at
    /// `p1_base + s * slot_stride_bytes` and `p2_base + s * slot_stride_bytes` (`s in 0..D`).
    #[inline(never)]
    unsafe fn flush_row_strided<const RESET: bool>(
        p1_base: *mut i64,
        p2_base: *mut i64,
        slot_stride_bytes: usize,
        out_row: &mut [F; D],
    ) {
        #[cfg(target_arch = "aarch64")]
        {
            let mut r1_lo = core::mem::MaybeUninit::<[i32; D]>::uninit();
            let mut r1_hi = core::mem::MaybeUninit::<[i32; D]>::uninit();
            let mut r2_lo = core::mem::MaybeUninit::<[i32; D]>::uninit();
            let mut r2_hi = core::mem::MaybeUninit::<[i32; D]>::uninit();
            extract_and_center_row_neon::<RESET>(
                p1_base,
                p2_base,
                slot_stride_bytes,
                r1_lo.as_mut_ptr() as *mut i32,
                r1_hi.as_mut_ptr() as *mut i32,
                r2_lo.as_mut_ptr() as *mut i32,
                r2_hi.as_mut_ptr() as *mut i32,
            );
            let r1_lo = r1_lo.assume_init_mut();
            let r1_hi = r1_hi.assume_init_mut();
            let r2_lo = r2_lo.assume_init_mut();
            let r2_hi = r2_hi.assume_init_mut();

            ntt_inv_64(r1_lo, &T1);
            ntt_inv_64(r1_hi, &T1);
            ntt_inv_64(r2_lo, &T2);
            ntt_inv_64(r2_hi, &T2);

            crt_combine_add_row_neon(r1_lo, r1_hi, r2_lo, r2_hi, out_row);
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut r1_lo = [0i32; D];
            let mut r1_hi = [0i32; D];
            let mut r2_lo = [0i32; D];
            let mut r2_hi = [0i32; D];

            for s in 0..D {
                let a1 = p1_base.byte_add(s * slot_stride_bytes);
                let v1_lo = *a1;
                let v1_hi = *a1.add(1);
                if RESET {
                    *a1 = 0;
                    *a1.add(1) = 0;
                }
                r1_lo[s] = center_i64_mod_p1(v1_lo);
                r1_hi[s] = center_i64_mod_p1(v1_hi);

                let a2 = p2_base.byte_add(s * slot_stride_bytes);
                let v2_lo = *a2;
                let v2_hi = *a2.add(1);
                if RESET {
                    *a2 = 0;
                    *a2.add(1) = 0;
                }
                r2_lo[s] = center_i64_mod_p2(v2_lo);
                r2_hi[s] = center_i64_mod_p2(v2_hi);
            }

            ntt_inv_64(&mut r1_lo, &T1);
            ntt_inv_64(&mut r1_hi, &T1);
            ntt_inv_64(&mut r2_lo, &T2);
            ntt_inv_64(&mut r2_hi, &T2);

            for k in 0..D {
                let s_lo = crt_signed_i64(r1_lo[k], r2_lo[k]);
                let s_hi = crt_signed_i64(r1_hi[k], r2_hi[k]);
                out_row[k] = combine_add_mod_p(out_row[k], s_lo, s_hi);
            }
        }
    }

    /// Branchlessly center any signed 64-bit integer `v` into `[-(P1 - 1)/2, +(P1 - 1)/2]`
    /// using only 32x32->64 multiplies and shifts (zero 64x64 multiplies, zero divisions, zero branches).
    ///
    /// Proof for all `v in [i64::MIN, i64::MAX]`:
    /// 1. `v = vh * 2^32 + vl` with `vh = (v >> 32) as i32 in [-2^31, 2^31 - 1]`, `vl = v as u32 in [0, 2^32 - 1]`.
    /// 2. With `2^32 = 20 * P1 + C1_POW32` (`C1_POW32 = 57_836`), `t = vh * C1_POW32 + vl == v (mod P1)`
    ///    and `|t| <= 2^31 * 57_836 + (2^32 - 1) = 124_206_159_831_039 < 2^47`.
    /// 3. `t5 = 5 * t` (`|t5| < 2^50`), `tc = t5 + (t >> 14)`, `q = (tc + 2^29) >> 30` (`|q| <= 578_405`, fits in `i32`).
    ///    Since `2^44 - (5 * 2^14 + 1) * P1 = 22_150_783`, the remainder `r = t - q * P1` satisfies
    ///    `|r| <= |t| * 22_150_783 / 2^44 + 0.5 * P1 + 1 <= 263_763_938 < 322_118_209 = P1 + HALF_P1`.
    /// 4. One branchless subtract of `P1` if `r > HALF_P1` and one add of `P1` if `r < -HALF_P1`
    ///    lands strictly in `[-HALF_P1, +HALF_P1]`.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn center_i64_mod_p1(v: i64) -> i32 {
        let vh = (v >> 32) as i32;
        let vl = (v as u32) as i64;
        let t = (vh as i64) * (C1_POW32 as i64) + vl;
        let t5 = t + (t << 2);
        let tc = t5 + (t >> 14);
        let q = ((tc + (1i64 << 29)) >> 30) as i32;
        let mut r = (t - (q as i64) * (P1 as i64)) as i32;
        r = r.wrapping_sub(ct_sign_mask_i32(HALF_P1.wrapping_sub(r)) & P1);
        r = r.wrapping_add(ct_sign_mask_i32(r.wrapping_add(HALF_P1)) & P1);
        r
    }

    /// Branchlessly center any signed 64-bit integer `v` into `[-(P2 - 1)/2, +(P2 - 1)/2]`
    /// using only 32x32->64 multiplies and shifts (zero 64x64 multiplies, zero divisions, zero branches).
    ///
    /// Proof for all `v in [i64::MIN, i64::MAX]`:
    /// 1. `t = vh * C2_POW32 + vl == v (mod P2)` with `C2_POW32 = 68_076` gives
    ///    `|t| <= 2^31 * 68_076 + (2^32 - 1) = 146_196_391_821_311 < 2^48`.
    /// 2. `t5 = 5 * t` (`|t5| < 2^50`), `tc = t5 + (t5 >> 16)`, `q = (tc + 2^29) >> 30` (`|q| <= 680_794`).
    ///    Since `2^46 - (5 * 2^16 + 5) * P2 = 40_562_379`, the remainder `r = t - q * P2` satisfies
    ///    `|r| <= |t| * 40_562_379 / 2^46 + 0.5 * P2 + 1 <= 191_643_941 < P2 < P2 + HALF_P2`.
    /// 3. One branchless clamp lands strictly in `[-HALF_P2, +HALF_P2]`.
    #[cfg(any(not(target_arch = "aarch64"), test))]
    #[inline(always)]
    fn center_i64_mod_p2(v: i64) -> i32 {
        let vh = (v >> 32) as i32;
        let vl = (v as u32) as i64;
        let t = (vh as i64) * (C2_POW32 as i64) + vl;
        let t5 = t + (t << 2);
        let tc = t5 + (t5 >> 16);
        let q = ((tc + (1i64 << 29)) >> 30) as i32;
        let mut r = (t - (q as i64) * (P2 as i64)) as i32;
        r = r.wrapping_sub(ct_sign_mask_i32(HALF_P2.wrapping_sub(r)) & P2);
        r = r.wrapping_add(ct_sign_mask_i32(r.wrapping_add(HALF_P2)) & P2);
        r
    }

    /// 4-lane NEON `center_i64_mod` for `P1` (`IS_P1 = true`) or `P2` (`IS_P1 = false`).
    /// Bit-identical to [`center_i64_mod_p1`] / [`center_i64_mod_p2`] for every `i64`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn center_4x_neon<const IS_P1: bool>(
        a: core::arch::aarch64::int64x2_t,
        b: core::arch::aarch64::int64x2_t,
        v_c: core::arch::aarch64::int32x2_t,
        v_p2: core::arch::aarch64::int32x2_t,
        v_p4: core::arch::aarch64::uint32x4_t,
        v_half: core::arch::aarch64::int32x4_t,
        v_neg_half: core::arch::aarch64::int32x4_t,
    ) -> core::arch::aarch64::int32x4_t {
        use core::arch::aarch64::*;
        // Little-endian AArch64: even 32-bit lanes hold low u32 words, odd lanes hold high i32 words.
        let vl = vuzp1q_u32(vreinterpretq_u32_s64(a), vreinterpretq_u32_s64(b));
        let vh = vuzp2q_s32(vreinterpretq_s32_s64(a), vreinterpretq_s32_s64(b));

        // First fold: `t = vh * C_i + vl` via widening 32x32->64 `smull` + `uaddw`.
        let p0 = vmull_s32(vget_low_s32(vh), v_c);
        let p1 = vmull_high_s32(vh, vcombine_s32(v_c, v_c));
        let t0 = vreinterpretq_s64_u64(vaddw_u32(vreinterpretq_u64_s64(p0), vget_low_u32(vl)));
        let t1 = vreinterpretq_s64_u64(vaddw_high_u32(vreinterpretq_u64_s64(p1), vl));

        // Shift-add quotient approximation: `5 * t + corr` then `rshrn #30`.
        let t5_0 = vaddq_s64(t0, vshlq_n_s64(t0, 2));
        let t5_1 = vaddq_s64(t1, vshlq_n_s64(t1, 2));
        let (tc0, tc1) = if IS_P1 {
            (vsraq_n_s64(t5_0, t0, 14), vsraq_n_s64(t5_1, t1, 14))
        } else {
            (vsraq_n_s64(t5_0, t5_0, 16), vsraq_n_s64(t5_1, t5_1, 16))
        };
        let q0 = vrshrn_n_s64(tc0, 30);
        let q1 = vrshrn_n_s64(tc1, 30);

        // Remainder `r = (t - q * P_i) as i32` (`|r| < P_i + HALF_P_i`).
        let r0 = vmlsl_s32(t0, q0, v_p2);
        let r1 = vmlsl_s32(t1, q1, v_p2);
        let r = vmovn_high_s64(vmovn_s64(r0), r1);

        // Branchless centered clamp into `[-HALF_P_i, +HALF_P_i]`.
        let r = vsubq_s32(r, vreinterpretq_s32_u32(vandq_u32(vcgtq_s32(r, v_half), v_p4)));
        vaddq_s32(r, vreinterpretq_s32_u32(vandq_u32(vcltq_s32(r, v_neg_half), v_p4)))
    }

    /// Load, zero, center mod `(P1, P2)`, and de-interleave all `64` `(lo, hi)` accumulator pairs
    /// for one row into `r1_lo`, `r1_hi`, `r2_lo`, `r2_hi`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn extract_and_center_row_neon<const RESET: bool>(
        p1_base: *mut i64,
        p2_base: *mut i64,
        slot_stride_bytes: usize,
        r1_lo: *mut i32,
        r1_hi: *mut i32,
        r2_lo: *mut i32,
        r2_hi: *mut i32,
    ) {
        use core::arch::aarch64::*;
        let zero = vdupq_n_s64(0);

        let v_c1 = vdup_n_s32(C1_POW32);
        let v_p1_2 = vdup_n_s32(P1);
        let v_p1_4 = vreinterpretq_u32_s32(vdupq_n_s32(P1));
        let v_half1 = vdupq_n_s32(HALF_P1);
        let v_nhalf1 = vdupq_n_s32(-HALF_P1);

        let v_c2 = vdup_n_s32(C2_POW32);
        let v_p2_2 = vdup_n_s32(P2);
        let v_p2_4 = vreinterpretq_u32_s32(vdupq_n_s32(P2));
        let v_half2 = vdupq_n_s32(HALF_P2);
        let v_nhalf2 = vdupq_n_s32(-HALF_P2);

        let mut p1 = p1_base;
        let mut p2 = p2_base;
        for g in 0..(D / 4) {
            // Prime 1: 4 consecutive slots `[lo, hi]`, zeroing each pair immediately after load.
            let a0 = vld1q_s64(p1);
            if RESET {
                vst1q_s64(p1, zero);
            }
            p1 = p1.byte_add(slot_stride_bytes);
            let a1 = vld1q_s64(p1);
            if RESET {
                vst1q_s64(p1, zero);
            }
            p1 = p1.byte_add(slot_stride_bytes);
            let a2 = vld1q_s64(p1);
            if RESET {
                vst1q_s64(p1, zero);
            }
            p1 = p1.byte_add(slot_stride_bytes);
            let a3 = vld1q_s64(p1);
            if RESET {
                vst1q_s64(p1, zero);
            }
            p1 = p1.byte_add(slot_stride_bytes);

            let c1_01 = center_4x_neon::<true>(a0, a1, v_c1, v_p1_2, v_p1_4, v_half1, v_nhalf1);
            let c1_23 = center_4x_neon::<true>(a2, a3, v_c1, v_p1_2, v_p1_4, v_half1, v_nhalf1);
            vst1q_s32(r1_lo.add(g * 4), vuzp1q_s32(c1_01, c1_23));
            vst1q_s32(r1_hi.add(g * 4), vuzp2q_s32(c1_01, c1_23));

            // Prime 2: 4 consecutive slots `[lo, hi]`, zeroing each pair immediately after load.
            let b0 = vld1q_s64(p2);
            if RESET {
                vst1q_s64(p2, zero);
            }
            p2 = p2.byte_add(slot_stride_bytes);
            let b1 = vld1q_s64(p2);
            if RESET {
                vst1q_s64(p2, zero);
            }
            p2 = p2.byte_add(slot_stride_bytes);
            let b2 = vld1q_s64(p2);
            if RESET {
                vst1q_s64(p2, zero);
            }
            p2 = p2.byte_add(slot_stride_bytes);
            let b3 = vld1q_s64(p2);
            if RESET {
                vst1q_s64(p2, zero);
            }
            p2 = p2.byte_add(slot_stride_bytes);

            let c2_01 = center_4x_neon::<false>(b0, b1, v_c2, v_p2_2, v_p2_4, v_half2, v_nhalf2);
            let c2_23 = center_4x_neon::<false>(b2, b3, v_c2, v_p2_2, v_p2_4, v_half2, v_nhalf2);
            vst1q_s32(r2_lo.add(g * 4), vuzp1q_s32(c2_01, c2_23));
            vst1q_s32(r2_hi.add(g * 4), vuzp2q_s32(c2_01, c2_23));
        }
    }

    /// 4-lane NEON Garner CRT + 2x2-lane shift-add fold + canonical field add into `out_row[0..D]`.
    /// Zero 64x64 multiplies, zero divisions, zero branches.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn crt_combine_add_row_neon(
        r1_lo: &[i32; D],
        r1_hi: &[i32; D],
        r2_lo: &[i32; D],
        r2_hi: &[i32; D],
        out_row: &mut [F; D],
    ) {
        use core::arch::aarch64::*;
        let v_inv = vdupq_n_s32(INV_P1_MOD_P2_C);
        let v_inv_hi = vdupq_n_s32(INV_P1_MOD_P2_HI);
        let v_p2 = vdupq_n_s32(P2);
        let v_p2_u32 = vreinterpretq_u32_s32(v_p2);
        let v_p1_2 = vdup_n_s32(P1);
        let v_p1_4 = vdupq_n_s32(P1);
        let v_mhalf = vdupq_n_s64(M_CRT_HALF as i64);
        let v_mcrt = vdupq_n_u64(M_CRT);
        let v_p_gold = vdupq_n_u64(P);
        let v_eps = vdupq_n_u64(EPSILON_GOLD);

        #[inline(always)]
        unsafe fn crt_4x_neon(
            r1: int32x4_t,
            r2: int32x4_t,
            v_inv: int32x4_t,
            v_inv_hi: int32x4_t,
            v_p2: int32x4_t,
            v_p2_u32: uint32x4_t,
            v_p1_2: int32x2_t,
            v_p1_4: int32x4_t,
            v_mhalf: int64x2_t,
            v_mcrt: uint64x2_t,
        ) -> (int64x2_t, int64x2_t) {
            let d = vsubq_s32(r2, r1);
            let q = vqrdmulhq_s32(d, v_inv_hi);
            let k = vmlsq_s32(vmulq_s32(d, v_inv), q, v_p2);
            let k_pos = vaddq_s32(k, vreinterpretq_s32_u32(vandq_u32(vcltzq_s32(k), v_p2_u32)));

            let v0 = vmlal_s32(vmovl_s32(vget_low_s32(r1)), vget_low_s32(k_pos), v_p1_2);
            let v1 = vmlal_high_s32(vmovl_high_s32(r1), k_pos, v_p1_4);

            let m0 = vreinterpretq_s64_u64(vandq_u64(vcgtq_s64(v0, v_mhalf), v_mcrt));
            let m1 = vreinterpretq_s64_u64(vandq_u64(vcgtq_s64(v1, v_mhalf), v_mcrt));
            (vsubq_s64(v0, m0), vsubq_s64(v1, m1))
        }

        #[inline(always)]
        unsafe fn combine_add_2x_neon(
            dst: uint64x2_t,
            s_lo: int64x2_t,
            s_hi: int64x2_t,
            v_p_gold: uint64x2_t,
            v_eps: uint64x2_t,
        ) -> uint64x2_t {
            let hi_top = vshrq_n_s64(s_hi, 32);
            let b0 = vshlq_n_u64(vreinterpretq_u64_s64(s_hi), 32);
            let t32 = vshlq_n_s64(hi_top, 32);
            let t31 = vsubq_s64(vshlq_n_s64(hi_top, 5), hi_top);
            let a0 = vaddq_s64(vaddq_s64(s_lo, t32), t31);
            let a0_u = vaddq_u64(
                vreinterpretq_u64_s64(a0),
                vandq_u64(vcltzq_s64(a0), v_p_gold),
            );

            let s1 = vaddq_u64(dst, a0_u);
            let c1 = vcgtq_u64(dst, s1);
            let s2 = vaddq_u64(s1, b0);
            let c2 = vcgtq_u64(s1, s2);
            let adj = vaddq_u64(vandq_u64(c1, v_eps), vandq_u64(c2, v_eps));
            let s3 = vaddq_u64(s2, adj);
            let c3 = vcgtq_u64(s2, s3);
            let s4 = vaddq_u64(s3, vandq_u64(c3, v_eps));
            let ge_p = vcgeq_u64(s4, v_p_gold);
            vsubq_u64(s4, vandq_u64(ge_p, v_p_gold))
        }

        let dst_ptr = out_row.as_mut_ptr() as *mut u64;
        for g in 0..(D / 4) {
            let off = g * 4;
            let (lo_01, lo_23) = crt_4x_neon(
                vld1q_s32(r1_lo.as_ptr().add(off)),
                vld1q_s32(r2_lo.as_ptr().add(off)),
                v_inv,
                v_inv_hi,
                v_p2,
                v_p2_u32,
                v_p1_2,
                v_p1_4,
                v_mhalf,
                v_mcrt,
            );
            let (hi_01, hi_23) = crt_4x_neon(
                vld1q_s32(r1_hi.as_ptr().add(off)),
                vld1q_s32(r2_hi.as_ptr().add(off)),
                v_inv,
                v_inv_hi,
                v_p2,
                v_p2_u32,
                v_p1_2,
                v_p1_4,
                v_mhalf,
                v_mcrt,
            );

            let d01 = vld1q_u64(dst_ptr.add(off));
            let d23 = vld1q_u64(dst_ptr.add(off + 2));
            let o01 = combine_add_2x_neon(d01, lo_01, hi_01, v_p_gold, v_eps);
            let o23 = combine_add_2x_neon(d23, lo_23, hi_23, v_p_gold, v_eps);
            vst1q_u64(dst_ptr.add(off), o01);
            vst1q_u64(dst_ptr.add(off + 2), o23);
        }
    }

    /// True when CPU 0 reports an Arm Ltd. in-order application core (MIDR part number
    /// 0xD04 Cortex-A35, 0xD03 Cortex-A53, 0xD05 Cortex-A55), read from the Linux sysfs MIDR
    /// register file; unconditionally false on macOS (Apple cores are out-of-order) and elsewhere.
    pub(crate) fn in_order_arm_core() -> bool {
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            static IN_ORDER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *IN_ORDER.get_or_init(|| {
                let path = "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1";
                let Ok(text) = std::fs::read_to_string(path) else {
                    return false;
                };
                let Ok(midr) = u64::from_str_radix(text.trim().trim_start_matches("0x"), 16) else {
                    return false;
                };
                let implementer = (midr >> 24) & 0xff;
                let part = (midr >> 4) & 0xfff;
                implementer == 0x41 && matches!(part, 0xd03..=0xd05)
            })
        }
        #[cfg(target_os = "macos")]
        {
            false
        }
        #[cfg(not(any(all(target_arch = "aarch64", target_os = "linux"), target_os = "macos")))]
        {
            false
        }
    }

    /// Pure-NEON 24-stream (12 matrix rows x 2 limbs) `smlal`/`smlal2` kernel keeping all 12
    /// `int64x2_t` accumulators in caller-saved `v20..v31` and unrolling 4 columns per iteration.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot24_crt2_acc_neon(a: &[Panel24I32], z: &[i32], acc: &mut Acc24I64) {
        let n = a.len();
        debug_assert_eq!(n, z.len());
        let quads = n >> 2;
        if quads > 0 {
            let ap = a.as_ptr() as *const u8;
            let zp = z.as_ptr() as *const u8;
            let accp = acc.0.as_mut_ptr() as *mut u8;
            let cnt = quads;
            // SAFETY: `a` has `n >= 4 * quads` 16B-aligned 96B elements, `z` has `n` 4B elements,
            // `acc` is 16B-aligned 192B read-write; touches only caller-saved NEON regs `v0..v7`
            // and `v16..v31`.
            unsafe {
                core::arch::asm!(
                    "ldp q20, q21, [{accp}]",
                    "ldp q22, q23, [{accp}, #32]",
                    "ldp q24, q25, [{accp}, #64]",
                    "ldp q26, q27, [{accp}, #96]",
                    "ldp q28, q29, [{accp}, #128]",
                    "ldp q30, q31, [{accp}, #160]",
                    "2:",
                    "ldr q0, [{zp}], #16",
                    "ldp q1, q2, [{ap}]",
                    "ldp q3, q4, [{ap}, #32]",
                    "ldp q5, q6, [{ap}, #64]",
                    "smlal  v20.2d, v1.2s, v0.s[0]",
                    "smlal2 v21.2d, v1.4s, v0.s[0]",
                    "smlal  v22.2d, v2.2s, v0.s[0]",
                    "smlal2 v23.2d, v2.4s, v0.s[0]",
                    "ldp q7, q16, [{ap}, #96]",
                    "smlal  v24.2d, v3.2s, v0.s[0]",
                    "smlal2 v25.2d, v3.4s, v0.s[0]",
                    "smlal  v26.2d, v4.2s, v0.s[0]",
                    "smlal2 v27.2d, v4.4s, v0.s[0]",
                    "ldp q17, q18, [{ap}, #128]",
                    "smlal  v28.2d, v5.2s, v0.s[0]",
                    "smlal2 v29.2d, v5.4s, v0.s[0]",
                    "smlal  v30.2d, v6.2s, v0.s[0]",
                    "smlal2 v31.2d, v6.4s, v0.s[0]",
                    "ldp q19, q1, [{ap}, #160]",
                    "smlal  v20.2d, v7.2s, v0.s[1]",
                    "smlal2 v21.2d, v7.4s, v0.s[1]",
                    "smlal  v22.2d, v16.2s, v0.s[1]",
                    "smlal2 v23.2d, v16.4s, v0.s[1]",
                    "ldp q2, q3, [{ap}, #192]",
                    "smlal  v24.2d, v17.2s, v0.s[1]",
                    "smlal2 v25.2d, v17.4s, v0.s[1]",
                    "smlal  v26.2d, v18.2s, v0.s[1]",
                    "smlal2 v27.2d, v18.4s, v0.s[1]",
                    "ldp q4, q5, [{ap}, #224]",
                    "smlal  v28.2d, v19.2s, v0.s[1]",
                    "smlal2 v29.2d, v19.4s, v0.s[1]",
                    "smlal  v30.2d, v1.2s, v0.s[1]",
                    "smlal2 v31.2d, v1.4s, v0.s[1]",
                    "ldp q6, q7, [{ap}, #256]",
                    "smlal  v20.2d, v2.2s, v0.s[2]",
                    "smlal2 v21.2d, v2.4s, v0.s[2]",
                    "smlal  v22.2d, v3.2s, v0.s[2]",
                    "smlal2 v23.2d, v3.4s, v0.s[2]",
                    "ldp q16, q17, [{ap}, #288]",
                    "smlal  v24.2d, v4.2s, v0.s[2]",
                    "smlal2 v25.2d, v4.4s, v0.s[2]",
                    "smlal  v26.2d, v5.2s, v0.s[2]",
                    "smlal2 v27.2d, v5.4s, v0.s[2]",
                    "ldp q18, q19, [{ap}, #320]",
                    "smlal  v28.2d, v6.2s, v0.s[2]",
                    "smlal2 v29.2d, v6.4s, v0.s[2]",
                    "smlal  v30.2d, v7.2s, v0.s[2]",
                    "smlal2 v31.2d, v7.4s, v0.s[2]",
                    "ldp q1, q2, [{ap}, #352]",
                    "add {ap}, {ap}, #384",
                    "smlal  v20.2d, v16.2s, v0.s[3]",
                    "smlal2 v21.2d, v16.4s, v0.s[3]",
                    "smlal  v22.2d, v17.2s, v0.s[3]",
                    "smlal2 v23.2d, v17.4s, v0.s[3]",
                    "smlal  v24.2d, v18.2s, v0.s[3]",
                    "smlal2 v25.2d, v18.4s, v0.s[3]",
                    "smlal  v26.2d, v19.2s, v0.s[3]",
                    "smlal2 v27.2d, v19.4s, v0.s[3]",
                    "smlal  v28.2d, v1.2s, v0.s[3]",
                    "smlal2 v29.2d, v1.4s, v0.s[3]",
                    "smlal  v30.2d, v2.2s, v0.s[3]",
                    "smlal2 v31.2d, v2.4s, v0.s[3]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q20, q21, [{accp}]",
                    "stp q22, q23, [{accp}, #32]",
                    "stp q24, q25, [{accp}, #64]",
                    "stp q26, q27, [{accp}, #96]",
                    "stp q28, q29, [{accp}, #128]",
                    "stp q30, q31, [{accp}, #160]",
                    ap = inout(reg) ap => _,
                    zp = inout(reg) zp => _,
                    accp = in(reg) accp,
                    cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                    options(nostack),
                );
            }
        }
        for col in (quads << 2)..n {
            let zv = z[col] as i64;
            let av = &a[col].0;
            for r in 0..24 {
                acc.0[r] += (av[r] as i64) * zv;
            }
        }
    }

    /// Hybrid scalar+NEON 24-stream multiply-accumulate kernel unrolled 4 columns per iteration.
    ///
    /// Per column, lanes `0..15` (first 64 B of `Panel24I32`) accumulate via 8 NEON
    /// `smlal`/`smlal2` instructions on the vector multiply pipe into `v24..v31`, while lanes
    /// `16..23` (last 32 B) accumulate via 8 scalar `smaddl` instructions on the integer multiply
    /// pipe into 8 general-purpose 64-bit accumulators. Vector and scalar multiply-accumulates
    /// alternate 1-for-1 with preloaded inputs to co-issue across both pipes without data-dependent
    /// branches or addresses.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot24_crt2_acc_hybrid(a: &[Panel24I32], z: &[i32], acc: &mut Acc24I64) {
        let n = a.len();
        debug_assert_eq!(n, z.len());
        let quads = n >> 2;
        if quads > 0 {
            let ap = a.as_ptr() as *const u8;
            let zp = z.as_ptr() as *const u8;
            let accp = acc.0.as_mut_ptr() as *mut u8;
            let cnt = quads;
            // SAFETY: `a` has `n >= 4 * quads` 16B-aligned 96B elements (`384 * quads` B read),
            // `z` has `n` 4B elements (`16 * quads` B read), and `acc` is 16B-aligned 192B
            // read-write. Only caller-saved NEON regs `v0..v4`, `v16..v19`, `v24..v31` are
            // clobbered; all touched GPRs are declared as explicit operands/clobbers.
            unsafe {
                core::arch::asm!(
                    "ldp q24, q25, [x2]",
                    "ldp q26, q27, [x2, #32]",
                    "ldp q28, q29, [x2, #64]",
                    "ldp q30, q31, [x2, #96]",
                    "ldp x8,  x9,  [x2, #128]",
                    "ldp x10, x11, [x2, #144]",
                    "ldp x12, x13, [x2, #160]",
                    "ldp x14, x15, [x2, #176]",
                    "2:",
                    // Load z[0..4] for both scalar and NEON paths and preload column 0.
                    "ldp w4, w5, [x1]",
                    "ldp w6, w7, [x1, #8]",
                    "ldr q0, [x1], #16",
                    "ldp q1, q2, [x0]",
                    "ldp w16, w17, [x0, #64]",
                    "ldp w20, w21, [x0, #72]",
                    "ldp q3, q4, [x0, #32]",
                    "ldp w22, w23, [x0, #80]",
                    "ldp w24, w25, [x0, #88]",
                    // Column 0 (v1..v4, w16..w25, w4) while preloading column 1.
                    "smlal  v24.2d, v1.2s, v0.s[0]",
                    "smaddl x8,  w16, w4, x8",
                    "ldp q16, q17, [x0, #96]",
                    "smlal2 v25.2d, v1.4s, v0.s[0]",
                    "smaddl x9,  w17, w4, x9",
                    "ldp w16, w17, [x0, #160]",
                    "smlal  v26.2d, v2.2s, v0.s[0]",
                    "smaddl x10, w20, w4, x10",
                    "smlal2 v27.2d, v2.4s, v0.s[0]",
                    "smaddl x11, w21, w4, x11",
                    "ldp w20, w21, [x0, #168]",
                    "smlal  v28.2d, v3.2s, v0.s[0]",
                    "smaddl x12, w22, w4, x12",
                    "ldp q18, q19, [x0, #128]",
                    "smlal2 v29.2d, v3.4s, v0.s[0]",
                    "smaddl x13, w23, w4, x13",
                    "ldp w22, w23, [x0, #176]",
                    "smlal  v30.2d, v4.2s, v0.s[0]",
                    "smaddl x14, w24, w4, x14",
                    "smlal2 v31.2d, v4.4s, v0.s[0]",
                    "smaddl x15, w25, w4, x15",
                    "ldp w24, w25, [x0, #184]",
                    "add x0, x0, #192",
                    // Column 1 (v16..v19, w16..w25, w5) while preloading column 2.
                    "smlal  v24.2d, v16.2s, v0.s[1]",
                    "smaddl x8,  w16, w5, x8",
                    "ldp q1, q2, [x0]",
                    "smlal2 v25.2d, v16.4s, v0.s[1]",
                    "smaddl x9,  w17, w5, x9",
                    "ldp w16, w17, [x0, #64]",
                    "smlal  v26.2d, v17.2s, v0.s[1]",
                    "smaddl x10, w20, w5, x10",
                    "smlal2 v27.2d, v17.4s, v0.s[1]",
                    "smaddl x11, w21, w5, x11",
                    "ldp w20, w21, [x0, #72]",
                    "smlal  v28.2d, v18.2s, v0.s[1]",
                    "smaddl x12, w22, w5, x12",
                    "ldp q3, q4, [x0, #32]",
                    "smlal2 v29.2d, v18.4s, v0.s[1]",
                    "smaddl x13, w23, w5, x13",
                    "ldp w22, w23, [x0, #80]",
                    "smlal  v30.2d, v19.2s, v0.s[1]",
                    "smaddl x14, w24, w5, x14",
                    "smlal2 v31.2d, v19.4s, v0.s[1]",
                    "smaddl x15, w25, w5, x15",
                    "ldp w24, w25, [x0, #88]",
                    // Column 2 (v1..v4, w16..w25, w6) while preloading column 3.
                    "smlal  v24.2d, v1.2s, v0.s[2]",
                    "smaddl x8,  w16, w6, x8",
                    "ldp q16, q17, [x0, #96]",
                    "smlal2 v25.2d, v1.4s, v0.s[2]",
                    "smaddl x9,  w17, w6, x9",
                    "ldp w16, w17, [x0, #160]",
                    "smlal  v26.2d, v2.2s, v0.s[2]",
                    "smaddl x10, w20, w6, x10",
                    "smlal2 v27.2d, v2.4s, v0.s[2]",
                    "smaddl x11, w21, w6, x11",
                    "ldp w20, w21, [x0, #168]",
                    "smlal  v28.2d, v3.2s, v0.s[2]",
                    "smaddl x12, w22, w6, x12",
                    "ldp q18, q19, [x0, #128]",
                    "smlal2 v29.2d, v3.4s, v0.s[2]",
                    "smaddl x13, w23, w6, x13",
                    "ldp w22, w23, [x0, #176]",
                    "smlal  v30.2d, v4.2s, v0.s[2]",
                    "smaddl x14, w24, w6, x14",
                    "smlal2 v31.2d, v4.4s, v0.s[2]",
                    "smaddl x15, w25, w6, x15",
                    "ldp w24, w25, [x0, #184]",
                    "add x0, x0, #192",
                    // Column 3 (v16..v19, w16..w25, w7); load pipes stay free for next iteration.
                    "smlal  v24.2d, v16.2s, v0.s[3]",
                    "smaddl x8,  w16, w7, x8",
                    "smlal2 v25.2d, v16.4s, v0.s[3]",
                    "smaddl x9,  w17, w7, x9",
                    "smlal  v26.2d, v17.2s, v0.s[3]",
                    "smaddl x10, w20, w7, x10",
                    "smlal2 v27.2d, v17.4s, v0.s[3]",
                    "smaddl x11, w21, w7, x11",
                    "smlal  v28.2d, v18.2s, v0.s[3]",
                    "smaddl x12, w22, w7, x12",
                    "smlal2 v29.2d, v18.4s, v0.s[3]",
                    "smaddl x13, w23, w7, x13",
                    "smlal  v30.2d, v19.2s, v0.s[3]",
                    "smaddl x14, w24, w7, x14",
                    "smlal2 v31.2d, v19.4s, v0.s[3]",
                    "smaddl x15, w25, w7, x15",
                    "subs x3, x3, #1",
                    "b.ne 2b",
                    "stp q24, q25, [x2]",
                    "stp q26, q27, [x2, #32]",
                    "stp q28, q29, [x2, #64]",
                    "stp q30, q31, [x2, #96]",
                    "stp x8,  x9,  [x2, #128]",
                    "stp x10, x11, [x2, #144]",
                    "stp x12, x13, [x2, #160]",
                    "stp x14, x15, [x2, #176]",
                    inout("x0") ap => _,
                    inout("x1") zp => _,
                    in("x2") accp,
                    inout("x3") cnt => _,
                    out("x4") _, out("x5") _, out("x6") _, out("x7") _,
                    out("x8") _, out("x9") _, out("x10") _, out("x11") _,
                    out("x12") _, out("x13") _, out("x14") _, out("x15") _,
                    out("x16") _, out("x17") _,
                    out("x20") _, out("x21") _, out("x22") _, out("x23") _,
                    out("x24") _, out("x25") _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                    options(nostack),
                );
            }
        }
        for col in (quads << 2)..n {
            let zv = z[col] as i64;
            let av = &a[col].0;
            for r in 0..24 {
                acc.0[r] += (av[r] as i64) * zv;
            }
        }
    }

    /// 24-stream (12 matrix rows x 2 limbs) multiply-accumulate kernel.
    ///
    /// On AArch64, in-order Arm cores use the pure-NEON kernel and out-of-order cores use the
    /// hybrid scalar+NEON kernel.
    #[inline]
    fn dot24_crt2_acc(a: &[Panel24I32], z: &[i32], acc: &mut Acc24I64) {
        #[cfg(target_arch = "aarch64")]
        {
            if in_order_arm_core() {
                dot24_crt2_acc_neon(a, z, acc);
            } else {
                dot24_crt2_acc_hybrid(a, z, acc);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let n = a.len();
            debug_assert_eq!(n, z.len());
            for col in 0..n {
                let zv = z[col] as i64;
                let av = &a[col].0;
                for r in 0..24 {
                    acc.0[r] += (av[r] as i64) * zv;
                }
            }
        }
    }

    /// 8-stream (4 matrix rows x 2 limbs) NEON `smlal`/`smlal2` kernel for non-multiple-of-12 `kappa`.
    #[inline]
    fn dot8_crt2_acc(a: &[Panel8I32], z: &[i32], acc: &mut Acc8I64) {
        let n = a.len();
        debug_assert_eq!(n, z.len());
        #[cfg(target_arch = "aarch64")]
        {
            let quads = n >> 2;
            if quads > 0 {
                let ap = a.as_ptr() as *const u8;
                let zp = z.as_ptr() as *const u8;
                let accp = acc.0.as_mut_ptr() as *mut u8;
                let cnt = quads;
                // SAFETY: `a` has `n >= 4 * quads` 16B-aligned 32B elements, `z` is 16B-aligned,
                // `acc` is 16B-aligned 64B read-write.
                unsafe {
                    core::arch::asm!(
                        "ldp q24, q25, [{accp}]",
                        "ldp q26, q27, [{accp}, #32]",
                        "2:",
                        "ldr q0, [{zp}], #16",
                        "ldp q1, q2, [{ap}]",
                        "ldp q3, q4, [{ap}, #32]",
                        "smlal  v24.2d, v1.2s, v0.s[0]",
                        "smlal2 v25.2d, v1.4s, v0.s[0]",
                        "smlal  v26.2d, v2.2s, v0.s[0]",
                        "smlal2 v27.2d, v2.4s, v0.s[0]",
                        "ldp q5, q6, [{ap}, #64]",
                        "smlal  v24.2d, v3.2s, v0.s[1]",
                        "smlal2 v25.2d, v3.4s, v0.s[1]",
                        "smlal  v26.2d, v4.2s, v0.s[1]",
                        "smlal2 v27.2d, v4.4s, v0.s[1]",
                        "ldp q1, q2, [{ap}, #96]",
                        "add {ap}, {ap}, #128",
                        "smlal  v24.2d, v5.2s, v0.s[2]",
                        "smlal2 v25.2d, v5.4s, v0.s[2]",
                        "smlal  v26.2d, v6.2s, v0.s[2]",
                        "smlal2 v27.2d, v6.4s, v0.s[2]",
                        "smlal  v24.2d, v1.2s, v0.s[3]",
                        "smlal2 v25.2d, v1.4s, v0.s[3]",
                        "smlal  v26.2d, v2.2s, v0.s[3]",
                        "smlal2 v27.2d, v2.4s, v0.s[3]",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        "stp q24, q25, [{accp}]",
                        "stp q26, q27, [{accp}, #32]",
                        ap = inout(reg) ap => _,
                        zp = inout(reg) zp => _,
                        accp = in(reg) accp,
                        cnt = inout(reg) cnt => _,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _,
                        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                        options(nostack),
                    );
                }
            }
            for col in (quads << 2)..n {
                let zv = z[col] as i64;
                let av = &a[col].0;
                for r in 0..8 {
                    acc.0[r] += (av[r] as i64) * zv;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for col in 0..n {
                let zv = z[col] as i64;
                let av = &a[col].0;
                for r in 0..8 {
                    acc.0[r] += (av[r] as i64) * zv;
                }
            }
        }
    }

    /// Accumulate `sum_{col=0..n_cols} A[row][col] * z[col]` into `acc` across all `128` CRT-NTT slots.
    pub fn mac_block_crt2_acc(a_blk: &Crt2BlockA, z: &Crt2Z, n_cols: usize, acc: &mut Crt2Acc) {
        debug_assert_eq!(acc.kappa, a_blk.kappa);
        debug_assert!(n_cols <= a_blk.stride && n_cols <= z.stride);
        if n_cols == 0 {
            return;
        }
        let z_data = z.as_slice();
        let z_stride = z.stride;
        let a_stride = a_blk.stride;
        let n_pan12 = a_blk.n_pan12;
        let n_pan4 = a_blk.n_pan4;
        let rem = a_blk.rem;

        for s in 0..CRT2_SLOTS {
            let z_s = &z_data[s * z_stride..s * z_stride + n_cols];
            for p in 0..n_pan12 {
                let a_start = (s * n_pan12 + p) * a_stride;
                let a_sp = &a_blk.pan12[a_start..a_start + n_cols];
                dot24_crt2_acc(a_sp, z_s, &mut acc.pan12[s * n_pan12 + p]);
            }
            for p in 0..n_pan4 {
                let a_start = (s * n_pan4 + p) * a_stride;
                let a_sp = &a_blk.pan4[a_start..a_start + n_cols];
                dot8_crt2_acc(a_sp, z_s, &mut acc.pan4[s * n_pan4 + p]);
            }
            for tr in 0..rem {
                let a_start = (s * rem + tr) * a_stride;
                let a_sr = &a_blk.tail[a_start..a_start + n_cols];
                let dst = &mut acc.tail[s * rem + tr];
                for col in 0..n_cols {
                    let zv = z_s[col] as i64;
                    dst[0] += (a_sr[col][0] as i64) * zv;
                    dst[1] += (a_sr[col][1] as i64) * zv;
                }
            }
        }
    }

    /// Columns of one slot in one 64-byte line of a [`Crt2ZSlabs`] row.
    pub const ZLINE_COLS: usize = 16;

    /// L1-resident double-buffered staging of 16 transformed columns for all `CRT2_SLOTS` slots
    /// (one 64-byte line per slot), used by [`Crt2ZSlabs::forward_16x_u8_lines_pipelined`].
    pub struct Crt2ZLineStage {
        lines: Vec<ZLine>,
        /// Half of `lines` that the next transform group fills (pipelined mode).
        #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
        cur: usize,
        /// `Crt2ZSlabs` offset (in `i32`) of the group waiting in the other half.
        #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
        pending: Option<usize>,
    }

    impl Default for Crt2ZLineStage {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Crt2ZLineStage {
        pub fn new() -> Self {
            Self {
                lines: vec![ZLine([0i32; 16]); 2 * CRT2_SLOTS],
                cur: 0,
                pending: None,
            }
        }

        /// Overwrite every entry with zero through volatile stores.
        pub fn zeroize(&mut self) {
            for l in self.lines.iter_mut() {
                // SAFETY: `l` is a valid, aligned element of `self.lines`.
                unsafe { core::ptr::write_volatile(l, ZLine([0i32; 16])) };
            }
        }
    }

    /// Copy `n` 64-byte lines from the contiguous `src` to `dst + k * dst_stride` (`k < n`),
    /// two lines per step, each line written by two consecutive 32-byte store pairs.
    ///
    /// # Safety
    /// `src` must be valid for `64 n` bytes of reads; every destination line must be valid for
    /// writes and 16-byte aligned; `n` must be even.
    #[cfg(target_arch = "aarch64")]
    #[inline(never)]
    unsafe fn copy_lines_strided(src: *const u8, dst: *mut u8, dst_stride: usize, n: usize) {
        debug_assert!(n.is_multiple_of(2) && n > 0);
        // SAFETY: guaranteed by the caller.
        unsafe {
            core::arch::asm!(
                "2:",
                "ldp q0, q1, [{s}]",
                "ldp q2, q3, [{s}, #32]",
                "ldp q4, q5, [{s}, #64]",
                "ldp q6, q7, [{s}, #96]",
                "add {s}, {s}, #128",
                "stp q0, q1, [{d}]",
                "stp q2, q3, [{d}, #32]",
                "add {d}, {d}, {st}",
                "stp q4, q5, [{d}]",
                "stp q6, q7, [{d}, #32]",
                "add {d}, {d}, {st}",
                "subs {c}, {c}, #2",
                "b.ne 2b",
                s = inout(reg) src => _,
                d = inout(reg) dst => _,
                st = in(reg) dst_stride,
                c = inout(reg) n => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                options(nostack),
            );
        }
    }

    /// One 64-byte cache line of `i32` NTT values (keeps every chunk's slab row line-aligned).
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct ZLine([i32; 16]);

    /// Slot-outer slabbed pixel NTT buffer laid out as `[slot][slab][chunk][col_in_slab]`.
    ///
    /// Placing `slot` outermost lets [`mac_slab_crt2_acc`] consume the entire buffer as one single
    /// linear forward stream across `slot -> slab -> chunk`, while padding `slot_stride` to an odd
    /// multiple of 64 bytes eliminates L1D and L2 set-aliasing across the 128 slots.
    pub struct Crt2ZSlabs {
        tc_cap: usize,
        slab_cols: usize,
        n_slabs_cap: usize,
        sub_stride: usize,
        slab_stride: usize,
        slot_stride: usize,
        lines: Vec<ZLine>,
    }

    impl Crt2ZSlabs {
        /// Allocate a reusable slot-outer slabbed pixel NTT buffer for up to `tc_cap` chunks and
        /// `max_cols` columns split into slabs of width `slab_cols`.
        pub fn new(tc_cap: usize, max_cols: usize, slab_cols: usize) -> Self {
            let tc_cap = tc_cap.max(1);
            let max_cols = max_cols.max(1);
            let slab_cols = slab_cols.max(1);
            let sub_cols_cap = max_cols.min(slab_cols);
            let sub_stride = (sub_cols_cap + 3) & !3;
            let n_slabs_cap = max_cols.div_ceil(slab_cols);
            let slab_stride = tc_cap * sub_stride;
            let raw_slot_stride = (n_slabs_cap * slab_stride).next_multiple_of(16);
            // Ensure `slot_stride` (in `i32`s) is never an even multiple of 16 `i32`s (`64 B`),
            // preventing power-of-two L1D (`8 KiB` way) and L2 (`16 KiB` way) set-aliasing.
            let slot_stride = if raw_slot_stride.is_multiple_of(32) {
                raw_slot_stride + 16
            } else {
                raw_slot_stride
            };
            Self {
                tc_cap,
                slab_cols,
                n_slabs_cap,
                sub_stride,
                slab_stride,
                slot_stride,
                lines: vec![ZLine([0i32; 16]); CRT2_SLOTS * (slot_stride / 16)],
            }
        }

        /// Overwrite every entry with zero through volatile stores (for buffers holding
        /// transforms of secret data).
        pub fn zeroize(&mut self) {
            for l in self.lines.iter_mut() {
                // SAFETY: `l` is a valid, aligned element of `self.lines`.
                unsafe { core::ptr::write_volatile(l, ZLine([0i32; 16])) };
            }
        }

        #[inline]
        fn as_slice(&self) -> &[i32] {
            // SAFETY: `ZLine` is `#[repr(C, align(64))]` wrapping `[i32; 16]`.
            unsafe {
                core::slice::from_raw_parts(self.lines.as_ptr() as *const i32, self.lines.len() * 16)
            }
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [i32] {
            // SAFETY: `ZLine` is `#[repr(C, align(64))]` wrapping `[i32; 16]`.
            unsafe {
                core::slice::from_raw_parts_mut(
                    self.lines.as_mut_ptr() as *mut i32,
                    self.lines.len() * 16,
                )
            }
        }

        /// Whether [`Self::forward_4x_u8_direct`] writes straight into the buffer on this host
        /// (the in-order-scheduled NEON pixel transform is active).
        pub fn direct_forward_available() -> bool {
            in_order_arm_core()
        }

        /// Transform 4 consecutive `u8` pixel blocks (zero-padded if shorter than `D`) into
        /// columns `col..col + 4` of chunk `ci` in slab `slab`, bit-identical to transforming
        /// them into a staging [`Crt2Z`] and copying with [`Self::copy_from_tmp`]. Writes
        /// directly when [`Self::direct_forward_available`], else stages through `z_tmp`.
        #[allow(clippy::too_many_arguments)]
        pub fn forward_4x_u8_direct(
            &mut self,
            px: [&[u8]; 4],
            slab: usize,
            ci: usize,
            col: usize,
            z_tmp: &mut Crt2Z,
        ) {
            self.forward_4x_u8_direct_mode(px, slab, ci, col, z_tmp, in_order_arm_core());
        }

        /// [`Self::forward_4x_u8_direct`] with the direct store chosen by `direct` (ignored off
        /// AArch64).
        pub(crate) fn forward_4x_u8_direct_mode(
            &mut self,
            px: [&[u8]; 4],
            slab: usize,
            ci: usize,
            col: usize,
            z_tmp: &mut Crt2Z,
            #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] direct: bool,
        ) {
            assert!(slab < self.n_slabs_cap && ci < self.tc_cap);
            assert!(col.is_multiple_of(4) && col + 4 <= self.sub_stride);
            #[cfg(target_arch = "aarch64")]
            if direct && px.iter().all(|p| p.len() >= D) {
                let off = slab * self.slab_stride + ci * self.sub_stride + col;
                debug_assert!((CRT2_SLOTS - 1) * self.slot_stride + off + 4 <= self.lines.len() * 16);
                // SAFETY: each slice holds at least `D` bytes; `off` is a multiple of 4 `i32`s
                // (16-byte aligned) and every slot row `off + s * slot_stride .. + 4` lies inside
                // `self.lines` by the bounds asserted above.
                unsafe {
                    let a: [&[u8; D]; 4] = px.map(|p| &*(p.as_ptr() as *const [u8; D]));
                    let z_base = (self.lines.as_mut_ptr() as *mut u8).add(off * 4);
                    forward_4x_u8_raw_a35(a[0], a[1], a[2], a[3], z_base, self.slot_stride * 4);
                }
                return;
            }
            forward_4x_u8_into_crt2(px[0], px[1], px[2], px[3], z_tmp, 0);
            self.copy_from_tmp_at(slab, ci, col, 4, z_tmp, 0);
        }

        /// Whether [`Self::forward_16x_u8_lines_pipelined`] can store whole lines: every
        /// 16-column group of a chunk's slab row starts on a 64-byte line.
        pub fn line_aligned(&self) -> bool {
            self.sub_stride.is_multiple_of(ZLINE_COLS)
                && self.slab_stride.is_multiple_of(ZLINE_COLS)
                && self.slot_stride.is_multiple_of(ZLINE_COLS)
        }

        /// Transform 16 consecutive `u8` pixel blocks (each at least `D` bytes) into columns
        /// `col..col + 16` of chunk `ci` in slab `slab`, bit-identical to four
        /// [`Self::forward_4x_u8_direct`] calls.
        ///
        /// Transforms go to the L1-resident `stage` first and each group's whole 64-byte line
        /// stores are spread over the next group's transforms: after each 4-column transform, a
        /// quarter of the previous group's lines is written out, so stores overlap compute and
        /// write whole lines without read-for-ownership. The last group stays in `stage` until
        /// [`Self::finish_lines`], which must run before the buffer is read. `col` must be a
        /// multiple of 16 and [`Self::line_aligned`] must hold.
        pub fn forward_16x_u8_lines_pipelined(
            &mut self,
            px: [&[u8]; ZLINE_COLS],
            slab: usize,
            ci: usize,
            col: usize,
            stage: &mut Crt2ZLineStage,
        ) {
            assert!(slab < self.n_slabs_cap && ci < self.tc_cap);
            assert!(col.is_multiple_of(ZLINE_COLS) && col + ZLINE_COLS <= self.sub_stride);
            assert!(self.line_aligned() && px.iter().all(|p| p.len() >= D));
            let off = slab * self.slab_stride + ci * self.sub_stride + col;
            debug_assert!((CRT2_SLOTS - 1) * self.slot_stride + off + ZLINE_COLS <= self.lines.len() * 16);
            #[cfg(target_arch = "aarch64")]
            {
                let quarter = CRT2_SLOTS / 4;
                // SAFETY: each block holds at least `D` bytes; `stage` holds two halves of
                // `CRT2_SLOTS` 64-byte lines; destination lines `off + s * slot_stride .. + 16`
                // are 64-byte aligned (`line_aligned`) and inside `self.lines`; any pending
                // offset was checked when it was recorded.
                unsafe {
                    let base = stage.lines.as_mut_ptr() as *mut u8;
                    let cur = base.add(stage.cur * CRT2_SLOTS * 64);
                    let prev = base.add((1 - stage.cur) * CRT2_SLOTS * 64);
                    let zb = self.lines.as_mut_ptr() as *mut u8;
                    let st = self.slot_stride * 4;
                    for q in 0..4 {
                        let a: [&[u8; D]; 4] =
                            core::array::from_fn(|t| &*(px[4 * q + t].as_ptr() as *const [u8; D]));
                        forward_4x_u8_raw_a35(a[0], a[1], a[2], a[3], cur.add(16 * q), 64);
                        if let Some(p_off) = stage.pending {
                            let s0 = q * quarter;
                            copy_lines_strided(
                                prev.add(64 * s0),
                                zb.add(p_off * 4 + s0 * st),
                                st,
                                quarter,
                            );
                        }
                    }
                }
                stage.pending = Some(off);
                stage.cur = 1 - stage.cur;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut tmp = Crt2Z::new(ZLINE_COLS);
                for q in 0..4 {
                    forward_4x_u8_into_crt2(
                        px[4 * q],
                        px[4 * q + 1],
                        px[4 * q + 2],
                        px[4 * q + 3],
                        &mut tmp,
                        4 * q,
                    );
                }
                self.copy_from_tmp_at(slab, ci, col, ZLINE_COLS, &tmp, 0);
                let _ = (off, stage);
            }
        }

        /// Write out the group still held by `stage` after
        /// [`Self::forward_16x_u8_lines_pipelined`] (a no-op if none is pending).
        pub fn finish_lines(&mut self, stage: &mut Crt2ZLineStage) {
            #[cfg(target_arch = "aarch64")]
            if let Some(p_off) = stage.pending.take() {
                // SAFETY: the pending offset was bounds-checked when it was recorded; the
                // other half of `stage` holds `CRT2_SLOTS` lines.
                unsafe {
                    let prev = (stage.lines.as_ptr() as *const u8).add((1 - stage.cur) * CRT2_SLOTS * 64);
                    let st = self.slot_stride * 4;
                    let zb = self.lines.as_mut_ptr() as *mut u8;
                    copy_lines_strided(prev, zb.add(p_off * 4), st, CRT2_SLOTS);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = stage;
        }

        /// Copy `copy_cols` columns across all `CRT2_SLOTS` slots from a compact staging `Crt2Z`
        /// into `(slot, slab, ci, col_off_in_slab..col_off_in_slab + copy_cols)`.
        #[inline]
        pub fn copy_from_tmp(
            &mut self,
            slab: usize,
            ci: usize,
            col_off_in_slab: usize,
            copy_cols: usize,
            z_tmp: &Crt2Z,
        ) {
            debug_assert!(slab < self.n_slabs_cap && ci < self.tc_cap);
            debug_assert!(
                col_off_in_slab + copy_cols <= self.sub_stride && copy_cols <= z_tmp.stride
            );
            let src = z_tmp.as_slice();
            let src_stride = z_tmp.stride;
            let slot_stride = self.slot_stride;
            let slab_ci_off = slab * self.slab_stride + ci * self.sub_stride + col_off_in_slab;
            let dst = self.as_mut_slice();
            for s in 0..CRT2_SLOTS {
                let s_off = s * src_stride;
                let d_off = s * slot_stride + slab_ci_off;
                dst[d_off..d_off + copy_cols].copy_from_slice(&src[s_off..s_off + copy_cols]);
            }
        }

        /// Copy `copy_cols` columns starting at column `src_col` of `z_tmp` into
        /// `(slot, slab, ci, col_off_in_slab..)`.
        pub fn copy_from_tmp_at(
            &mut self,
            slab: usize,
            ci: usize,
            col_off_in_slab: usize,
            copy_cols: usize,
            z_tmp: &Crt2Z,
            src_col: usize,
        ) {
            let src = z_tmp.as_slice();
            let src_stride = z_tmp.stride;
            let slot_stride = self.slot_stride;
            let slab_ci_off = slab * self.slab_stride + ci * self.sub_stride + col_off_in_slab;
            let dst = self.as_mut_slice();
            for s in 0..CRT2_SLOTS {
                let s_off = s * src_stride + src_col;
                let d_off = s * slot_stride + slab_ci_off;
                dst[d_off..d_off + copy_cols].copy_from_slice(&src[s_off..s_off + copy_cols]);
            }
        }
    }

    /// Slot-major group of `tc_cap` persistent `i64` CRT-NTT accumulators laid out as
    /// `[slot][panel][chunk]`, keeping all chunks for a fixed slot contiguous in L1D during
    /// [`mac_slab_crt2_acc`].
    pub struct Crt2AccGroup {
        kappa: usize,
        tc_cap: usize,
        n_pan12: usize,
        n_pan4: usize,
        rem: usize,
        pan12: Vec<Acc24I64>,
        pan4: Vec<Acc8I64>,
        tail: Vec<[i64; 2]>,
    }

    impl Crt2AccGroup {
        /// Allocate zero-initialized slot-major accumulators for `tc_cap` chunks and `kappa` rows.
        pub fn new(kappa: usize, tc_cap: usize) -> Self {
            let tc_cap = tc_cap.max(1);
            let n_pan12 = kappa / 12;
            let rem12 = kappa % 12;
            let n_pan4 = rem12 / 4;
            let rem = rem12 % 4;
            Self {
                kappa,
                tc_cap,
                n_pan12,
                n_pan4,
                rem,
                pan12: vec![Acc24I64::ZERO; CRT2_SLOTS * n_pan12 * tc_cap],
                pan4: vec![Acc8I64::ZERO; CRT2_SLOTS * n_pan4 * tc_cap],
                tail: vec![[0i64; 2]; CRT2_SLOTS * rem * tc_cap],
            }
        }

        /// Flush chunk `ci` into `dst[0..kappa]` mod `P` and reset its slots to zero, producing
        /// output bit-identical to [`Crt2Acc::flush_into`].
        pub fn flush_chunk_into(&mut self, ci: usize, dst: &mut [[F; D]]) {
            self.flush_chunk_impl::<true>(ci, dst);
        }

        /// [`Self::flush_chunk_into`] that leaves chunk `ci`'s accumulators unchanged, for a
        /// next block that starts from zero (`zero_first` of [`mac_slab_crt2_acc_ext`]); whole
        /// 12-row panels only.
        pub fn flush_chunk_into_keep(&mut self, ci: usize, dst: &mut [[F; D]]) {
            assert!(self.n_pan4 == 0 && self.rem == 0, "whole 12-row panels only");
            self.flush_chunk_impl::<false>(ci, dst);
        }

        fn flush_chunk_impl<const RESET: bool>(&mut self, ci: usize, dst: &mut [[F; D]]) {
            assert_eq!(dst.len(), self.kappa);
            assert!(ci < self.tc_cap);
            assert_eq!(self.pan12.len(), CRT2_SLOTS * self.n_pan12 * self.tc_cap);
            assert_eq!(self.pan4.len(), CRT2_SLOTS * self.n_pan4 * self.tc_cap);
            assert_eq!(self.tail.len(), CRT2_SLOTS * self.rem * self.tc_cap);

            let mut row = 0usize;

            let stride12 = self.n_pan12 * self.tc_cap * core::mem::size_of::<Acc24I64>();
            let p2_off12 = D * stride12;
            #[cfg(target_arch = "aarch64")]
            let pf = in_order_arm_core();
            for p in 0..self.n_pan12 {
                for r in 0..12 {
                    #[cfg(target_arch = "aarch64")]
                    if pf && r % 4 == 0 {
                        // Rows `r..r + 4` of all 128 slots share one line per slot: request
                        // this group's lines (and the next group's) together instead of
                        // missing on them one by one.
                        let e0 = self.pan12.as_ptr().wrapping_add(p * self.tc_cap + ci) as *const u8;
                        for g in [r / 4, r / 4 + 1] {
                            // Past the last group: the first group of the next chunk.
                            let (eg, gg) = if g < 3 { (e0, g) } else { (e0.wrapping_add(192), 0) };
                            if g < 3 || ci + 1 < self.tc_cap {
                                for slot in 0..CRT2_SLOTS {
                                    prefetch_lines(eg.wrapping_add(slot * stride12 + 64 * gg), 64);
                                }
                            }
                        }
                    }
                    // SAFETY: `p < self.n_pan12`, `ci < self.tc_cap`, `r * 2 + 2 <= 24`, and
                    // `self.pan12` holds `2 * D * n_pan12 * tc_cap` entries.
                    unsafe {
                        let p1_base =
                            (self.pan12.as_mut_ptr().add(p * self.tc_cap + ci) as *mut i64).add(r * 2);
                        let p2_base = p1_base.byte_add(p2_off12);
                        flush_row_strided::<RESET>(p1_base, p2_base, stride12, &mut dst[row]);
                    }
                    row += 1;
                }
            }

            let stride4 = self.n_pan4 * self.tc_cap * core::mem::size_of::<Acc8I64>();
            let p2_off4 = D * stride4;
            for p in 0..self.n_pan4 {
                for r in 0..4 {
                    // SAFETY: `p < self.n_pan4`, `ci < self.tc_cap`, `r * 2 + 2 <= 8`, and
                    // `self.pan4` holds `2 * D * n_pan4 * tc_cap` entries.
                    unsafe {
                        let p1_base =
                            (self.pan4.as_mut_ptr().add(p * self.tc_cap + ci) as *mut i64).add(r * 2);
                        let p2_base = p1_base.byte_add(p2_off4);
                        flush_row_strided::<true>(p1_base, p2_base, stride4, &mut dst[row]);
                    }
                    row += 1;
                }
            }

            let stride_tail = self.rem * self.tc_cap * core::mem::size_of::<[i64; 2]>();
            let p2_off_tail = D * stride_tail;
            for tr in 0..self.rem {
                // SAFETY: `tr < self.rem`, `ci < self.tc_cap`, and `self.tail` holds
                // `2 * D * rem * tc_cap` entries.
                unsafe {
                    let p1_base = self.tail.as_mut_ptr().add(tr * self.tc_cap + ci) as *mut i64;
                    let p2_base = p1_base.byte_add(p2_off_tail);
                    flush_row_strided::<true>(p1_base, p2_base, stride_tail, &mut dst[row]);
                }
                row += 1;
            }
        }
    }

    /// 2-chunk x 24-stream (12 rows x 2 limbs) software-pipelined NEON MAC kernel for in-order Arm cores.
    ///
    /// Holds 24 `int64x2_t` accumulators in `v8..v31` (12 per chunk), 2 `z` vectors in `v0..v1`,
    /// and 6 `A` vectors in `v2..v7`, cutting `A` loads per `smlal` in half and scheduling every
    /// `A` load 16 `smlal`s ahead of use.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot24_crt2_acc_2x_a35(
        a: &[Panel24I32],
        z0: &[i32],
        z1: &[i32],
        acc0: &mut Acc24I64,
        acc1: &mut Acc24I64,
    ) {
        let n = a.len();
        debug_assert_eq!(n, z0.len());
        debug_assert_eq!(n, z1.len());
        let quads = n >> 2;
        if quads > 0 {
            let ap = a.as_ptr() as *const u8;
            let z0p = z0.as_ptr() as *const u8;
            let z1p = z1.as_ptr() as *const u8;
            let acc0p = acc0.0.as_mut_ptr() as *mut u8;
            let acc1p = acc1.0.as_mut_ptr() as *mut u8;
            let cnt = quads;
            // SAFETY: `a` has `>= 4 * quads` 16B-aligned 96B entries; `z0`, `z1` have `>= 4 * quads`
            // 4B entries with 16B base alignment; `acc0`, `acc1` are disjoint 16B-aligned 192B buffers.
            unsafe {
                core::arch::asm!(
                    "ldp q8,  q9,  [{acc0p}]",
                    "ldp q10, q11, [{acc0p}, #32]",
                    "ldp q12, q13, [{acc0p}, #64]",
                    "ldp q14, q15, [{acc0p}, #96]",
                    "ldp q16, q17, [{acc0p}, #128]",
                    "ldp q18, q19, [{acc0p}, #160]",
                    "ldp q20, q21, [{acc1p}]",
                    "ldp q22, q23, [{acc1p}, #32]",
                    "ldp q24, q25, [{acc1p}, #64]",
                    "ldp q26, q27, [{acc1p}, #96]",
                    "ldp q28, q29, [{acc1p}, #128]",
                    "ldp q30, q31, [{acc1p}, #160]",
                    "2:",
                    "ldp q2, q3, [{ap}]",
                    "ldp q4, q5, [{ap}, #32]",
                    "ldp q6, q7, [{ap}, #64]",
                    "ldr q0, [{z0p}], #16",
                    "ldr q1, [{z1p}], #16",
                    // Col 0 (s[0]), prefetching Col 1 (+96, +128, +160)
                    "smlal  v8.2d,  v2.2s, v0.s[0]",
                    "smlal2 v9.2d,  v2.4s, v0.s[0]",
                    "smlal  v20.2d, v2.2s, v1.s[0]",
                    "smlal2 v21.2d, v2.4s, v1.s[0]",
                    "smlal  v10.2d, v3.2s, v0.s[0]",
                    "smlal2 v11.2d, v3.4s, v0.s[0]",
                    "smlal  v22.2d, v3.2s, v1.s[0]",
                    "smlal2 v23.2d, v3.4s, v1.s[0]",
                    "ldp q2, q3, [{ap}, #96]",
                    "smlal  v12.2d, v4.2s, v0.s[0]",
                    "smlal2 v13.2d, v4.4s, v0.s[0]",
                    "smlal  v24.2d, v4.2s, v1.s[0]",
                    "smlal2 v25.2d, v4.4s, v1.s[0]",
                    "smlal  v14.2d, v5.2s, v0.s[0]",
                    "smlal2 v15.2d, v5.4s, v0.s[0]",
                    "smlal  v26.2d, v5.2s, v1.s[0]",
                    "smlal2 v27.2d, v5.4s, v1.s[0]",
                    "ldp q4, q5, [{ap}, #128]",
                    "smlal  v16.2d, v6.2s, v0.s[0]",
                    "smlal2 v17.2d, v6.4s, v0.s[0]",
                    "smlal  v28.2d, v6.2s, v1.s[0]",
                    "smlal2 v29.2d, v6.4s, v1.s[0]",
                    "smlal  v18.2d, v7.2s, v0.s[0]",
                    "smlal2 v19.2d, v7.4s, v0.s[0]",
                    "smlal  v30.2d, v7.2s, v1.s[0]",
                    "smlal2 v31.2d, v7.4s, v1.s[0]",
                    "ldp q6, q7, [{ap}, #160]",
                    // Col 1 (s[1]), prefetching Col 2 (+192, +224, +256)
                    "smlal  v8.2d,  v2.2s, v0.s[1]",
                    "smlal2 v9.2d,  v2.4s, v0.s[1]",
                    "smlal  v20.2d, v2.2s, v1.s[1]",
                    "smlal2 v21.2d, v2.4s, v1.s[1]",
                    "smlal  v10.2d, v3.2s, v0.s[1]",
                    "smlal2 v11.2d, v3.4s, v0.s[1]",
                    "smlal  v22.2d, v3.2s, v1.s[1]",
                    "smlal2 v23.2d, v3.4s, v1.s[1]",
                    "ldp q2, q3, [{ap}, #192]",
                    "smlal  v12.2d, v4.2s, v0.s[1]",
                    "smlal2 v13.2d, v4.4s, v0.s[1]",
                    "smlal  v24.2d, v4.2s, v1.s[1]",
                    "smlal2 v25.2d, v4.4s, v1.s[1]",
                    "smlal  v14.2d, v5.2s, v0.s[1]",
                    "smlal2 v15.2d, v5.4s, v0.s[1]",
                    "smlal  v26.2d, v5.2s, v1.s[1]",
                    "smlal2 v27.2d, v5.4s, v1.s[1]",
                    "ldp q4, q5, [{ap}, #224]",
                    "smlal  v16.2d, v6.2s, v0.s[1]",
                    "smlal2 v17.2d, v6.4s, v0.s[1]",
                    "smlal  v28.2d, v6.2s, v1.s[1]",
                    "smlal2 v29.2d, v6.4s, v1.s[1]",
                    "smlal  v18.2d, v7.2s, v0.s[1]",
                    "smlal2 v19.2d, v7.4s, v0.s[1]",
                    "smlal  v30.2d, v7.2s, v1.s[1]",
                    "smlal2 v31.2d, v7.4s, v1.s[1]",
                    "ldp q6, q7, [{ap}, #256]",
                    // Col 2 (s[2]), prefetching Col 3 (+288, +320, +352)
                    "smlal  v8.2d,  v2.2s, v0.s[2]",
                    "smlal2 v9.2d,  v2.4s, v0.s[2]",
                    "smlal  v20.2d, v2.2s, v1.s[2]",
                    "smlal2 v21.2d, v2.4s, v1.s[2]",
                    "smlal  v10.2d, v3.2s, v0.s[2]",
                    "smlal2 v11.2d, v3.4s, v0.s[2]",
                    "smlal  v22.2d, v3.2s, v1.s[2]",
                    "smlal2 v23.2d, v3.4s, v1.s[2]",
                    "ldp q2, q3, [{ap}, #288]",
                    "smlal  v12.2d, v4.2s, v0.s[2]",
                    "smlal2 v13.2d, v4.4s, v0.s[2]",
                    "smlal  v24.2d, v4.2s, v1.s[2]",
                    "smlal2 v25.2d, v4.4s, v1.s[2]",
                    "smlal  v14.2d, v5.2s, v0.s[2]",
                    "smlal2 v15.2d, v5.4s, v0.s[2]",
                    "smlal  v26.2d, v5.2s, v1.s[2]",
                    "smlal2 v27.2d, v5.4s, v1.s[2]",
                    "ldp q4, q5, [{ap}, #320]",
                    "smlal  v16.2d, v6.2s, v0.s[2]",
                    "smlal2 v17.2d, v6.4s, v0.s[2]",
                    "smlal  v28.2d, v6.2s, v1.s[2]",
                    "smlal2 v29.2d, v6.4s, v1.s[2]",
                    "smlal  v18.2d, v7.2s, v0.s[2]",
                    "smlal2 v19.2d, v7.4s, v0.s[2]",
                    "smlal  v30.2d, v7.2s, v1.s[2]",
                    "smlal2 v31.2d, v7.4s, v1.s[2]",
                    "ldp q6, q7, [{ap}, #352]",
                    "add {ap}, {ap}, #384",
                    // Col 3 (s[3])
                    "smlal  v8.2d,  v2.2s, v0.s[3]",
                    "smlal2 v9.2d,  v2.4s, v0.s[3]",
                    "smlal  v20.2d, v2.2s, v1.s[3]",
                    "smlal2 v21.2d, v2.4s, v1.s[3]",
                    "smlal  v10.2d, v3.2s, v0.s[3]",
                    "smlal2 v11.2d, v3.4s, v0.s[3]",
                    "smlal  v22.2d, v3.2s, v1.s[3]",
                    "smlal2 v23.2d, v3.4s, v1.s[3]",
                    "smlal  v12.2d, v4.2s, v0.s[3]",
                    "smlal2 v13.2d, v4.4s, v0.s[3]",
                    "smlal  v24.2d, v4.2s, v1.s[3]",
                    "smlal2 v25.2d, v4.4s, v1.s[3]",
                    "smlal  v14.2d, v5.2s, v0.s[3]",
                    "smlal2 v15.2d, v5.4s, v0.s[3]",
                    "smlal  v26.2d, v5.2s, v1.s[3]",
                    "smlal2 v27.2d, v5.4s, v1.s[3]",
                    "smlal  v16.2d, v6.2s, v0.s[3]",
                    "smlal2 v17.2d, v6.4s, v0.s[3]",
                    "smlal  v28.2d, v6.2s, v1.s[3]",
                    "smlal2 v29.2d, v6.4s, v1.s[3]",
                    "smlal  v18.2d, v7.2s, v0.s[3]",
                    "smlal2 v19.2d, v7.4s, v0.s[3]",
                    "smlal  v30.2d, v7.2s, v1.s[3]",
                    "smlal2 v31.2d, v7.4s, v1.s[3]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q8,  q9,  [{acc0p}]",
                    "stp q10, q11, [{acc0p}, #32]",
                    "stp q12, q13, [{acc0p}, #64]",
                    "stp q14, q15, [{acc0p}, #96]",
                    "stp q16, q17, [{acc0p}, #128]",
                    "stp q18, q19, [{acc0p}, #160]",
                    "stp q20, q21, [{acc1p}]",
                    "stp q22, q23, [{acc1p}, #32]",
                    "stp q24, q25, [{acc1p}, #64]",
                    "stp q26, q27, [{acc1p}, #96]",
                    "stp q28, q29, [{acc1p}, #128]",
                    "stp q30, q31, [{acc1p}, #160]",
                    ap = inout(reg) ap => _,
                    z0p = inout(reg) z0p => _,
                    z1p = inout(reg) z1p => _,
                    acc0p = in(reg) acc0p,
                    acc1p = in(reg) acc1p,
                    cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                    options(nostack),
                );
            }
        }
        for col in (quads << 2)..n {
            let av = &a[col].0;
            let zv0 = z0[col] as i64;
            let zv1 = z1[col] as i64;
            for r in 0..24 {
                let a_val = av[r] as i64;
                acc0.0[r] += a_val * zv0;
                acc1.0[r] += a_val * zv1;
            }
        }
    }

    /// Half-panel (6 rows = 12 streams = 48 B of `Panel24I32`) 4-chunk software-pipelined NEON
    /// MAC kernel: reuses each `16 B` `A` vector across 4 chunks (`8` `smlal`s per `ldr q`,
    /// `0.167` total `ldr q` per `smlal`), with 4 rotating `A` registers (`v4..v7`), 4 `z`
    /// registers (`v0..v3`), and 24 accumulators (`v8..v31`).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn dot12_half_4x_a35(
        ap: *const u8,
        z0p: *const u8,
        z1p: *const u8,
        z2p: *const u8,
        z3p: *const u8,
        acc0p: *mut u8,
        acc1p: *mut u8,
        acc2p: *mut u8,
        acc3p: *mut u8,
        quads: usize,
    ) {
        // SAFETY: forwarded caller contract (loads and stores at the same accumulators).
        unsafe {
            dot12_half_4x_a35_io(
                ap, z0p, z1p, z2p, z3p, acc0p, acc1p, acc2p, acc3p, acc0p, acc1p, acc2p, acc3p,
                quads,
            )
        }
    }

    /// [`dot12_half_4x_a35`] loading the accumulators from `ld0p..ld3p` and storing the results
    /// to `acc0p..acc3p` (equal pointers for in-place accumulation).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dot12_half_4x_a35_io(
        ap: *const u8,
        z0p: *const u8,
        z1p: *const u8,
        z2p: *const u8,
        z3p: *const u8,
        ld0p: *const u8,
        ld1p: *const u8,
        ld2p: *const u8,
        ld3p: *const u8,
        acc0p: *mut u8,
        acc1p: *mut u8,
        acc2p: *mut u8,
        acc3p: *mut u8,
        quads: usize,
    ) {
        core::arch::asm!(
            "ldp q8,  q9,  [{ld0p}]",
            "ldp q10, q11, [{ld0p}, #32]",
            "ldp q12, q13, [{ld0p}, #64]",
            "ldp q14, q15, [{ld1p}]",
            "ldp q16, q17, [{ld1p}, #32]",
            "ldp q18, q19, [{ld1p}, #64]",
            "ldp q20, q21, [{ld2p}]",
            "ldp q22, q23, [{ld2p}, #32]",
            "ldp q24, q25, [{ld2p}, #64]",
            "ldp q26, q27, [{ld3p}]",
            "ldp q28, q29, [{ld3p}, #32]",
            "ldp q30, q31, [{ld3p}, #64]",
            "2:",
            "ldr q4, [{ap}]",
            "ldr q5, [{ap}, #16]",
            "ldr q6, [{ap}, #32]",
            "ldr q0, [{z0p}], #16",
            "ldr q1, [{z1p}], #16",
            "ldr q2, [{z2p}], #16",
            "ldr q3, [{z3p}], #16",
            // Col 0 (s[0]): A in (v4, v5, v6), prefetch Col 1 (+96, +112, +128) into (v7, v4, v5)
            "smlal  v8.2d,  v4.2s, v0.s[0]",
            "smlal2 v9.2d,  v4.4s, v0.s[0]",
            "smlal  v14.2d, v4.2s, v1.s[0]",
            "smlal2 v15.2d, v4.4s, v1.s[0]",
            "smlal  v20.2d, v4.2s, v2.s[0]",
            "smlal2 v21.2d, v4.4s, v2.s[0]",
            "smlal  v26.2d, v4.2s, v3.s[0]",
            "smlal2 v27.2d, v4.4s, v3.s[0]",
            "ldr q7, [{ap}, #96]",
            "smlal  v10.2d, v5.2s, v0.s[0]",
            "smlal2 v11.2d, v5.4s, v0.s[0]",
            "smlal  v16.2d, v5.2s, v1.s[0]",
            "smlal2 v17.2d, v5.4s, v1.s[0]",
            "smlal  v22.2d, v5.2s, v2.s[0]",
            "smlal2 v23.2d, v5.4s, v2.s[0]",
            "smlal  v28.2d, v5.2s, v3.s[0]",
            "smlal2 v29.2d, v5.4s, v3.s[0]",
            "ldr q4, [{ap}, #112]",
            "smlal  v12.2d, v6.2s, v0.s[0]",
            "smlal2 v13.2d, v6.4s, v0.s[0]",
            "smlal  v18.2d, v6.2s, v1.s[0]",
            "smlal2 v19.2d, v6.4s, v1.s[0]",
            "smlal  v24.2d, v6.2s, v2.s[0]",
            "smlal2 v25.2d, v6.4s, v2.s[0]",
            "smlal  v30.2d, v6.2s, v3.s[0]",
            "smlal2 v31.2d, v6.4s, v3.s[0]",
            "ldr q5, [{ap}, #128]",
            // Col 1 (s[1]): A in (v7, v4, v5), prefetch Col 2 (+192, +208, +224) into (v6, v7, v4)
            "smlal  v8.2d,  v7.2s, v0.s[1]",
            "smlal2 v9.2d,  v7.4s, v0.s[1]",
            "smlal  v14.2d, v7.2s, v1.s[1]",
            "smlal2 v15.2d, v7.4s, v1.s[1]",
            "smlal  v20.2d, v7.2s, v2.s[1]",
            "smlal2 v21.2d, v7.4s, v2.s[1]",
            "smlal  v26.2d, v7.2s, v3.s[1]",
            "smlal2 v27.2d, v7.4s, v3.s[1]",
            "ldr q6, [{ap}, #192]",
            "smlal  v10.2d, v4.2s, v0.s[1]",
            "smlal2 v11.2d, v4.4s, v0.s[1]",
            "smlal  v16.2d, v4.2s, v1.s[1]",
            "smlal2 v17.2d, v4.4s, v1.s[1]",
            "smlal  v22.2d, v4.2s, v2.s[1]",
            "smlal2 v23.2d, v4.4s, v2.s[1]",
            "smlal  v28.2d, v4.2s, v3.s[1]",
            "smlal2 v29.2d, v4.4s, v3.s[1]",
            "ldr q7, [{ap}, #208]",
            "smlal  v12.2d, v5.2s, v0.s[1]",
            "smlal2 v13.2d, v5.4s, v0.s[1]",
            "smlal  v18.2d, v5.2s, v1.s[1]",
            "smlal2 v19.2d, v5.4s, v1.s[1]",
            "smlal  v24.2d, v5.2s, v2.s[1]",
            "smlal2 v25.2d, v5.4s, v2.s[1]",
            "smlal  v30.2d, v5.2s, v3.s[1]",
            "smlal2 v31.2d, v5.4s, v3.s[1]",
            "ldr q4, [{ap}, #224]",
            // Col 2 (s[2]): A in (v6, v7, v4), prefetch Col 3 (+288, +304, +320) into (v5, v6, v7)
            "smlal  v8.2d,  v6.2s, v0.s[2]",
            "smlal2 v9.2d,  v6.4s, v0.s[2]",
            "smlal  v14.2d, v6.2s, v1.s[2]",
            "smlal2 v15.2d, v6.4s, v1.s[2]",
            "smlal  v20.2d, v6.2s, v2.s[2]",
            "smlal2 v21.2d, v6.4s, v2.s[2]",
            "smlal  v26.2d, v6.2s, v3.s[2]",
            "smlal2 v27.2d, v6.4s, v3.s[2]",
            "ldr q5, [{ap}, #288]",
            "smlal  v10.2d, v7.2s, v0.s[2]",
            "smlal2 v11.2d, v7.4s, v0.s[2]",
            "smlal  v16.2d, v7.2s, v1.s[2]",
            "smlal2 v17.2d, v7.4s, v1.s[2]",
            "smlal  v22.2d, v7.2s, v2.s[2]",
            "smlal2 v23.2d, v7.4s, v2.s[2]",
            "smlal  v28.2d, v7.2s, v3.s[2]",
            "smlal2 v29.2d, v7.4s, v3.s[2]",
            "ldr q6, [{ap}, #304]",
            "smlal  v12.2d, v4.2s, v0.s[2]",
            "smlal2 v13.2d, v4.4s, v0.s[2]",
            "smlal  v18.2d, v4.2s, v1.s[2]",
            "smlal2 v19.2d, v4.4s, v1.s[2]",
            "smlal  v24.2d, v4.2s, v2.s[2]",
            "smlal2 v25.2d, v4.4s, v2.s[2]",
            "smlal  v30.2d, v4.2s, v3.s[2]",
            "smlal2 v31.2d, v4.4s, v3.s[2]",
            "ldr q7, [{ap}, #320]",
            "add {ap}, {ap}, #384",
            // Col 3 (s[3]): A in (v5, v6, v7)
            "smlal  v8.2d,  v5.2s, v0.s[3]",
            "smlal2 v9.2d,  v5.4s, v0.s[3]",
            "smlal  v14.2d, v5.2s, v1.s[3]",
            "smlal2 v15.2d, v5.4s, v1.s[3]",
            "smlal  v20.2d, v5.2s, v2.s[3]",
            "smlal2 v21.2d, v5.4s, v2.s[3]",
            "smlal  v26.2d, v5.2s, v3.s[3]",
            "smlal2 v27.2d, v5.4s, v3.s[3]",
            "smlal  v10.2d, v6.2s, v0.s[3]",
            "smlal2 v11.2d, v6.4s, v0.s[3]",
            "smlal  v16.2d, v6.2s, v1.s[3]",
            "smlal2 v17.2d, v6.4s, v1.s[3]",
            "smlal  v22.2d, v6.2s, v2.s[3]",
            "smlal2 v23.2d, v6.4s, v2.s[3]",
            "smlal  v28.2d, v6.2s, v3.s[3]",
            "smlal2 v29.2d, v6.4s, v3.s[3]",
            "smlal  v12.2d, v7.2s, v0.s[3]",
            "smlal2 v13.2d, v7.4s, v0.s[3]",
            "smlal  v18.2d, v7.2s, v1.s[3]",
            "smlal2 v19.2d, v7.4s, v1.s[3]",
            "smlal  v24.2d, v7.2s, v2.s[3]",
            "smlal2 v25.2d, v7.4s, v2.s[3]",
            "smlal  v30.2d, v7.2s, v3.s[3]",
            "smlal2 v31.2d, v7.4s, v3.s[3]",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            "stp q8,  q9,  [{acc0p}]",
            "stp q10, q11, [{acc0p}, #32]",
            "stp q12, q13, [{acc0p}, #64]",
            "stp q14, q15, [{acc1p}]",
            "stp q16, q17, [{acc1p}, #32]",
            "stp q18, q19, [{acc1p}, #64]",
            "stp q20, q21, [{acc2p}]",
            "stp q22, q23, [{acc2p}, #32]",
            "stp q24, q25, [{acc2p}, #64]",
            "stp q26, q27, [{acc3p}]",
            "stp q28, q29, [{acc3p}, #32]",
            "stp q30, q31, [{acc3p}, #64]",
            ap = inout(reg) ap => _,
            z0p = inout(reg) z0p => _,
            z1p = inout(reg) z1p => _,
            z2p = inout(reg) z2p => _,
            z3p = inout(reg) z3p => _,
            ld0p = in(reg) ld0p,
            ld1p = in(reg) ld1p,
            ld2p = in(reg) ld2p,
            ld3p = in(reg) ld3p,
            acc0p = in(reg) acc0p,
            acc1p = in(reg) acc1p,
            acc2p = in(reg) acc2p,
            acc3p = in(reg) acc3p,
            cnt = inout(reg) quads => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }

    /// 4-chunk x 24-stream software-pipelined NEON MAC kernel for Cortex-A35 (two 6-row halves).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot24_crt2_acc_4x_a35(
        a: &[Panel24I32],
        z0: &[i32],
        z1: &[i32],
        z2: &[i32],
        z3: &[i32],
        acc0: &mut Acc24I64,
        acc1: &mut Acc24I64,
        acc2: &mut Acc24I64,
        acc3: &mut Acc24I64,
    ) {
        let n = a.len();
        debug_assert_eq!(n, z0.len());
        debug_assert_eq!(n, z1.len());
        debug_assert_eq!(n, z2.len());
        debug_assert_eq!(n, z3.len());
        let quads = n >> 2;
        if quads > 0 {
            let ap = a.as_ptr() as *const u8;
            let z0p = z0.as_ptr() as *const u8;
            let z1p = z1.as_ptr() as *const u8;
            let z2p = z2.as_ptr() as *const u8;
            let z3p = z3.as_ptr() as *const u8;
            let acc0p = acc0.0.as_mut_ptr() as *mut u8;
            let acc1p = acc1.0.as_mut_ptr() as *mut u8;
            let acc2p = acc2.0.as_mut_ptr() as *mut u8;
            let acc3p = acc3.0.as_mut_ptr() as *mut u8;
            // SAFETY: `a` holds `>= 4 * quads` 96B entries (48B per half); `z0..z3` hold
            // `>= 4 * quads` 4B entries (16B aligned); `acc0..acc3` are disjoint 192B buffers
            // (96B per half).
            unsafe {
                dot12_half_4x_a35(ap, z0p, z1p, z2p, z3p, acc0p, acc1p, acc2p, acc3p, quads);
                dot12_half_4x_a35(
                    ap.add(48),
                    z0p,
                    z1p,
                    z2p,
                    z3p,
                    acc0p.add(96),
                    acc1p.add(96),
                    acc2p.add(96),
                    acc3p.add(96),
                    quads,
                );
            }
        }
        for col in (quads << 2)..n {
            let av = &a[col].0;
            let zv0 = z0[col] as i64;
            let zv1 = z1[col] as i64;
            let zv2 = z2[col] as i64;
            let zv3 = z3[col] as i64;
            for r in 0..24 {
                let a_val = av[r] as i64;
                acc0.0[r] += a_val * zv0;
                acc1.0[r] += a_val * zv1;
                acc2.0[r] += a_val * zv2;
                acc3.0[r] += a_val * zv3;
            }
        }
    }

    /// Zero accumulator used as the load source when a block starts from zero.
    #[cfg(target_arch = "aarch64")]
    static ZERO_ACC24: Acc24I64 = Acc24I64::ZERO;

    /// [`dot24_crt2_acc_4x_a35`] reading the 4 accumulators from `ld` and writing the results
    /// to `st` (no other access to either while it runs).
    ///
    /// # Safety
    /// Every pointer must be valid and 16-byte aligned; `st[k]` must be writable and distinct
    /// from `st[j]` for `j != k`; `ld[k]` may equal `st[k]`.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn dot24_crt2_acc_4x_a35_io(
        a: &[Panel24I32],
        z: [&[i32]; 4],
        ld: [*const Acc24I64; 4],
        st: [*mut Acc24I64; 4],
    ) {
        let n = a.len();
        debug_assert!(z.iter().all(|zk| zk.len() == n));
        let quads = n >> 2;
        // SAFETY: caller contract; `a` holds `>= 4 * quads` 96-byte entries and each `z[k]`
        // `>= 4 * quads` entries.
        unsafe {
            if quads > 0 {
                let ap = a.as_ptr() as *const u8;
                let zp = z.map(|zk| zk.as_ptr() as *const u8);
                let l = ld.map(|p| p as *const u8);
                let o = st.map(|p| p as *mut u8);
                dot12_half_4x_a35_io(
                    ap, zp[0], zp[1], zp[2], zp[3], l[0], l[1], l[2], l[3], o[0], o[1], o[2], o[3],
                    quads,
                );
                dot12_half_4x_a35_io(
                    ap.add(48),
                    zp[0],
                    zp[1],
                    zp[2],
                    zp[3],
                    l[0].add(96),
                    l[1].add(96),
                    l[2].add(96),
                    l[3].add(96),
                    o[0].add(96),
                    o[1].add(96),
                    o[2].add(96),
                    o[3].add(96),
                    quads,
                );
            } else {
                for k in 0..4 {
                    *st[k] = *ld[k];
                }
            }
            for col in (quads << 2)..n {
                let av = &a[col].0;
                for k in 0..4 {
                    let zv = z[k][col] as i64;
                    let acc = &mut *st[k];
                    for r in 0..24 {
                        acc.0[r] += (av[r] as i64) * zv;
                    }
                }
            }
        }
    }

    /// Prefetch hint (`PRFM PLDL1KEEP`) for every 64-byte line of `bytes` bytes from `p`.
    /// Prefetches never fault, so `p` may point past the end of an allocation.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn prefetch_lines(p: *const u8, bytes: usize) {
        let mut off = 0usize;
        while off < bytes {
            // SAFETY: `PRFM` is a hint that never faults and has no architectural effect.
            unsafe {
                core::arch::asm!(
                    "prfm pldl1keep, [{0}]",
                    in(reg) p.wrapping_add(off),
                    options(nostack, readonly, preserves_flags)
                )
            };
            off += 64;
        }
    }

    /// Slabbed L1D-resident slot-major multiply-accumulate of `n_cols` columns across `tc` chunks,
    /// accumulating into `acc_grp` at chunk offset `acc_ci_offset..acc_ci_offset + tc`.
    ///
    /// Loops `slot -> slab -> chunk` over padded `SharedCrt2SlabA` slabs and slot-outer
    /// `Crt2ZSlabs`, keeping each `<= 3 KiB` `A` strip, `acc_grp` slot slice, and linear `z`
    /// stream simultaneously L1D-resident. Control flow and memory addresses depend only on
    /// public dimensions.
    pub fn mac_slab_crt2_acc(
        a_slabs: Crt2SlabARef<'_>,
        z_slabs: &Crt2ZSlabs,
        n_cols: usize,
        acc_grp: &mut Crt2AccGroup,
        acc_ci_offset: usize,
        tc: usize,
    ) {
        mac_slab_crt2_acc_inner(
            a_slabs,
            z_slabs,
            n_cols,
            acc_grp,
            acc_ci_offset,
            tc,
            in_order_arm_core(),
            false,
        );
    }

    /// Slabbed L1D-resident slot-major multiply-accumulate where, with `zero_first`, the first
    /// slab starts every accumulator from zero instead of loading `acc_grp` (whose contents are
    /// then ignored), so a flush need not clear them. Needs [`mac_slab_io_supported`] for
    /// `zero_first`. The result equals [`mac_slab_crt2_acc`] after zeroing `acc_grp`.
    #[allow(clippy::too_many_arguments)]
    pub fn mac_slab_crt2_acc_ext(
        a_slabs: Crt2SlabARef<'_>,
        z_slabs: &Crt2ZSlabs,
        n_cols: usize,
        acc_grp: &mut Crt2AccGroup,
        acc_ci_offset: usize,
        tc: usize,
        zero_first: bool,
    ) {
        mac_slab_crt2_acc_inner(
            a_slabs,
            z_slabs,
            n_cols,
            acc_grp,
            acc_ci_offset,
            tc,
            in_order_arm_core(),
            zero_first,
        );
    }

    /// Whether [`mac_slab_crt2_acc_ext`] supports `zero_first` for `kappa` (whole 12-row panels
    /// only).
    pub fn mac_slab_io_supported(kappa: usize) -> bool {
        kappa.is_multiple_of(12) && kappa > 0
    }

    #[allow(clippy::too_many_arguments)]
    fn mac_slab_crt2_acc_inner(
        a_slabs: Crt2SlabARef<'_>,
        z_slabs: &Crt2ZSlabs,
        n_cols: usize,
        acc_grp: &mut Crt2AccGroup,
        acc_ci_offset: usize,
        tc: usize,
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] in_order: bool,
        zero_first: bool,
    ) {
        let slab_cols = a_slabs.0.slab_cols;
        assert!(
            !zero_first || mac_slab_io_supported(acc_grp.kappa),
            "zero_first needs whole 12-row panels"
        );
        debug_assert_eq!(acc_grp.kappa, a_slabs.0.kappa);
        debug_assert_eq!(z_slabs.slab_cols, slab_cols);
        debug_assert!(n_cols <= a_slabs.0.max_cols);
        debug_assert!(tc <= z_slabs.tc_cap && acc_ci_offset + tc <= acc_grp.tc_cap);
        if n_cols == 0 || tc == 0 {
            return;
        }
        let z_data = z_slabs.as_slice();
        let z_slot_stride = z_slabs.slot_stride;
        let z_slab_stride = z_slabs.slab_stride;
        let z_sub_stride = z_slabs.sub_stride;
        let acc_cap = acc_grp.tc_cap;
        let n_pan12 = acc_grp.n_pan12;
        let n_pan4 = acc_grp.n_pan4;
        let rem = acc_grp.rem;
        let n_slabs = n_cols.div_ceil(slab_cols);
        debug_assert!(n_slabs <= z_slabs.n_slabs_cap && n_slabs <= a_slabs.0.slabs.len());

        for s in 0..CRT2_SLOTS {
            let z_slot_base = s * z_slot_stride;
            for slab in 0..n_slabs {
                let k0 = slab * slab_cols;
                let n_slab = (n_cols - k0).min(slab_cols);
                let a_blk = a_slabs.slab(slab);
                let a_stride = a_blk.stride;
                let z_slab_base = z_slot_base + slab * z_slab_stride;

                for p in 0..n_pan12 {
                    let a_start = (s * n_pan12 + p) * a_stride;
                    let a_sp = &a_blk.pan12[a_start..a_start + n_slab];
                    let acc_base = (s * n_pan12 + p) * acc_cap + acc_ci_offset;
                    let acc_slice = &mut acc_grp.pan12[acc_base..acc_base + tc];
                    let zf = zero_first && slab == 0;
                    if zf {
                        // First slab after a flush: the 4-chunk kernel loads the zero
                        // accumulator instead of `acc_slice`; the 1-3 remaining chunks are
                        // cleared first.
                        #[allow(unused_mut)]
                        let mut ci = 0usize;
                        #[cfg(target_arch = "aarch64")]
                        if in_order {
                            let acc_base_ptr = acc_slice.as_mut_ptr();
                            while ci + 4 <= tc {
                                let zk: [&[i32]; 4] = core::array::from_fn(|k| {
                                    let off = z_slab_base + (ci + k) * z_sub_stride;
                                    &z_data[off..off + n_slab]
                                });
                                let ld = [&ZERO_ACC24 as *const Acc24I64; 4];
                                // SAFETY (pointer arithmetic): `ci + k < tc`, inside `acc_slice`.
                                let st: [*mut Acc24I64; 4] =
                                    core::array::from_fn(|k| unsafe { acc_base_ptr.add(ci + k) });
                                let z0_off = z_slab_base + ci * z_sub_stride;
                                let zp = z_data.as_ptr().wrapping_add(z0_off + 4 * z_sub_stride);
                                prefetch_lines(zp as *const u8, 16 * z_sub_stride);
                                // SAFETY: the 4 stores go to distinct chunks `ci..ci + 4` of
                                // `acc_slice` (borrowed mutably here); loads come from the zero
                                // accumulator.
                                unsafe { dot24_crt2_acc_4x_a35_io(a_sp, zk, ld, st) };
                                ci += 4;
                            }
                        }
                        for cj in ci..tc {
                            acc_slice[cj] = Acc24I64::ZERO;
                            let off = z_slab_base + cj * z_sub_stride;
                            dot24_crt2_acc(a_sp, &z_data[off..off + n_slab], &mut acc_slice[cj]);
                        }
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if in_order {
                        let mut ci = 0usize;
                        while ci + 4 <= tc {
                            let z0_off = z_slab_base + ci * z_sub_stride;
                            let z1_off = z0_off + z_sub_stride;
                            let z2_off = z1_off + z_sub_stride;
                            let z3_off = z2_off + z_sub_stride;
                            // The next 4 chunks' z rows and accumulators follow these in
                            // memory (and at the slab end, the next slab or slot's).
                            let zp = z_data
                                .as_ptr()
                                .wrapping_add(z0_off + 4 * z_sub_stride);
                            prefetch_lines(zp as *const u8, 16 * z_sub_stride);
                            let ap = acc_slice.as_ptr().wrapping_add(ci + 4);
                            prefetch_lines(ap as *const u8, 4 * core::mem::size_of::<Acc24I64>());
                            let (a0, rest) = acc_slice[ci..ci + 4].split_at_mut(1);
                            let (a1, rest) = rest.split_at_mut(1);
                            let (a2, a3) = rest.split_at_mut(1);
                            dot24_crt2_acc_4x_a35(
                                a_sp,
                                &z_data[z0_off..z0_off + n_slab],
                                &z_data[z1_off..z1_off + n_slab],
                                &z_data[z2_off..z2_off + n_slab],
                                &z_data[z3_off..z3_off + n_slab],
                                &mut a0[0],
                                &mut a1[0],
                                &mut a2[0],
                                &mut a3[0],
                            );
                            ci += 4;
                        }
                        if ci + 2 <= tc {
                            let z0_off = z_slab_base + ci * z_sub_stride;
                            let z1_off = z0_off + z_sub_stride;
                            let (a0, a1) = acc_slice[ci..ci + 2].split_at_mut(1);
                            dot24_crt2_acc_2x_a35(
                                a_sp,
                                &z_data[z0_off..z0_off + n_slab],
                                &z_data[z1_off..z1_off + n_slab],
                                &mut a0[0],
                                &mut a1[0],
                            );
                            ci += 2;
                        }
                        if ci < tc {
                            let z_off = z_slab_base + ci * z_sub_stride;
                            dot24_crt2_acc(
                                a_sp,
                                &z_data[z_off..z_off + n_slab],
                                &mut acc_slice[ci],
                            );
                        }
                        continue;
                    }
                    for (ci, acc_entry) in acc_slice.iter_mut().enumerate() {
                        let z_off = z_slab_base + ci * z_sub_stride;
                        let z_s = &z_data[z_off..z_off + n_slab];
                        dot24_crt2_acc(a_sp, z_s, acc_entry);
                    }
                }
                for p in 0..n_pan4 {
                    let a_start = (s * n_pan4 + p) * a_stride;
                    let a_sp = &a_blk.pan4[a_start..a_start + n_slab];
                    let acc_base = (s * n_pan4 + p) * acc_cap + acc_ci_offset;
                    let acc_slice = &mut acc_grp.pan4[acc_base..acc_base + tc];
                    for (ci, acc_entry) in acc_slice.iter_mut().enumerate() {
                        let z_off = z_slab_base + ci * z_sub_stride;
                        let z_s = &z_data[z_off..z_off + n_slab];
                        dot8_crt2_acc(a_sp, z_s, acc_entry);
                    }
                }
                for tr in 0..rem {
                    let a_start = (s * rem + tr) * a_stride;
                    let a_sr = &a_blk.tail[a_start..a_start + n_slab];
                    let acc_base = (s * rem + tr) * acc_cap + acc_ci_offset;
                    let acc_slice = &mut acc_grp.tail[acc_base..acc_base + tc];
                    for (ci, dst) in acc_slice.iter_mut().enumerate() {
                        let z_off = z_slab_base + ci * z_sub_stride;
                        let z_s = &z_data[z_off..z_off + n_slab];
                        for col in 0..n_slab {
                            let zv = z_s[col] as i64;
                            dst[0] += (a_sr[col][0] as i64) * zv;
                            dst[1] += (a_sr[col][1] as i64) * zv;
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Products of full-size ring elements with a small-coefficient witness
    // ------------------------------------------------------------------------

    /// Columns per tile of [`SmallWitnessTiles`] and of the matrix blocks built against them.
    /// A 28-row block of 16 columns is 459 KiB and stays in a 1 MiB L2 cache next to the
    /// witness tile and the accumulator in use.
    pub const SMALL_TILE_COLS: usize = 16;

    /// Largest `sum over accumulated columns of max|y|` between two flushes of an accumulator.
    /// Every coefficient of the exact integer sum of one 32-bit limb is at most
    /// `64 * 2^31 * sum(max|y|)` in absolute value, which must stay below
    /// `P1 * P2 / 2 = 2.3058e16`: `sum(max|y|) <= 167_770`.
    const SMALL_FLUSH_BUDGET: u64 = 160_000;

    /// Largest number of columns between two flushes: the pointwise `i64` accumulators hold
    /// `800` products of centered residues (`800 * ((P1 + 7) / 2)^2 < 2^63`).
    const SMALL_FLUSH_COLS: usize = 512;

    /// Whether products with small-coefficient witnesses use the CRT kernels instead of the
    /// NTT-domain products. Enabled on AArch64 (NEON kernels) and on x86-64 whenever the AVX-512
    /// or AVX2 CRT kernels are available.
    pub fn small_witness_kernels_enabled() -> bool {
        cfg!(target_arch = "aarch64")
            || avx512_small_kernels_available()
            || avx2_small_kernels_available()
    }

    /// Whether the AVX-512 small-witness kernels may run on this host.
    fn avx512_small_kernels_available() -> bool {
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        {
            avx512::enabled()
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        )))]
        {
            false
        }
    }

    /// Whether the AVX2 small-witness kernels may run on this host.
    fn avx2_small_kernels_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            avx2::enabled()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// A witness of `r` chunks of `m` small-coefficient ring elements (the last chunks may be
    /// short or empty) prepared for [`rows_times_small_witness_par`]: on x86-64 with AVX-512 or
    /// AVX2 the witness itself with per-block bounds (transformed block by block), otherwise
    /// 2-prime CRT-NTT tiles.
    pub struct SmallWitnessTiles<'a> {
        r: usize,
        m: usize,
        #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
        y: &'a [[i16; D]],
        kind: SmallWitnessKind,
    }

    enum SmallWitnessKind {
        Tiles(CrtTiles),
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        Avx512 { block_l1: Vec<u64> },
        #[cfg(target_arch = "x86_64")]
        Avx2 { block_l1: Vec<u64> },
    }

    /// The witness in 2-prime CRT-NTT form, cut into tiles of [`SMALL_TILE_COLS`] columns per
    /// chunk, with the largest absolute coefficient of every tile.
    struct CrtTiles {
        tiles_per_chunk: usize,
        tiles: Vec<Crt2Z>,
        cols: Vec<u16>,
        max_abs: Vec<u32>,
    }

    impl<'a> SmallWitnessTiles<'a> {
        /// Prepare `y` (chunk `i` is `y[i * m ..]`, at most `m` elements). The AVX-512 / AVX2
        /// block-bound form is used when every block is within `SMALL_L1_BUDGET`, otherwise the
        /// tile form. Returns `None` when a tile is too large for one exact accumulation
        /// (`columns * max|y| > SMALL_FLUSH_BUDGET`); callers then use the NTT-domain path.
        pub fn build_par(y: &'a [[i16; D]], r: usize, m: usize, threads: usize) -> Option<Self> {
            if r == 0 || m == 0 || y.len() > r * m {
                return None;
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if avx512::enabled() {
                if let Some(block_l1) = avx512::small_witness_block_l1(y, r, m, threads) {
                    return Some(Self { r, m, y, kind: SmallWitnessKind::Avx512 { block_l1 } });
                }
            }
            #[cfg(target_arch = "x86_64")]
            if avx2::enabled() {
                if let Some(block_l1) = avx2::small_witness_block_l1(y, r, m, threads) {
                    return Some(Self { r, m, y, kind: SmallWitnessKind::Avx2 { block_l1 } });
                }
            }
            let tiles = CrtTiles::build_par(y, r, m, threads)?;
            Some(Self { r, m, y, kind: SmallWitnessKind::Tiles(tiles) })
        }

        /// Number of chunks.
        pub fn chunks(&self) -> usize {
            self.r
        }

        /// Chunk width.
        pub fn chunk_width(&self) -> usize {
            self.m
        }
    }

    impl CrtTiles {
        fn build_par(y: &[[i16; D]], r: usize, m: usize, threads: usize) -> Option<Self> {
            let tiles_per_chunk = m.div_ceil(SMALL_TILE_COLS);
            let total = r * tiles_per_chunk;
            let parts = crate::pool::par_map_range(threads, total, |lo, hi| {
                let mut out = Vec::with_capacity(hi - lo);
                for idx in lo..hi {
                    let (chunk, tile) = (idx / tiles_per_chunk, idx % tiles_per_chunk);
                    let chunk_lo = (chunk * m).min(y.len());
                    let chunk_len = (y.len() - chunk_lo).min(m);
                    let col_lo = (tile * SMALL_TILE_COLS).min(chunk_len);
                    let n = (chunk_len - col_lo).min(SMALL_TILE_COLS);
                    let mut z = Crt2Z::new(SMALL_TILE_COLS);
                    let mut max_abs = 0u32;
                    for (c, poly) in y[chunk_lo + col_lo..chunk_lo + col_lo + n].iter().enumerate() {
                        for &v in poly.iter() {
                            max_abs = max_abs.max(v.unsigned_abs() as u32);
                        }
                        forward_i16_into_crt2(poly, &mut z, c);
                    }
                    out.push((z, n as u16, max_abs));
                }
                out
            });
            let mut tiles = Vec::with_capacity(total);
            let mut cols = Vec::with_capacity(total);
            let mut max_abs = Vec::with_capacity(total);
            for (z, n, a) in parts.into_iter().flatten() {
                if (n as u64) * (a as u64) > SMALL_FLUSH_BUDGET {
                    return None;
                }
                tiles.push(z);
                cols.push(n);
                max_abs.push(a);
            }
            Some(Self { tiles_per_chunk, tiles, cols, max_abs })
        }
    }

    /// `out[i * n_rows + a] = sum_c entry(a, c) * y_i[c]` in `R_q` for every chunk `i` of `y`
    /// and every row `a < n_rows`, where `entry(a, c)` is the full-size ring element of row `a`
    /// at chunk-local column `c < m`.
    ///
    /// Each worker owns a range of column tiles. Per tile it transforms the `n_rows` entries
    /// once into a [`Crt2BlockA`] (two 32-bit limbs, two primes) and multiplies the block with
    /// the witness tile of every chunk through [`mac_block_crt2_acc`]. The sums are exact
    /// integers: an accumulator is flushed (inverse transforms, CRT, reduction modulo `P`)
    /// before its bound on `columns * max|y|` or its column count would be exceeded. Partial
    /// results of the workers are added modulo `P`, so the output does not depend on the
    /// number of threads and equals the NTT-domain inner products.
    pub fn rows_times_small_witness_par<E>(
        n_rows: usize,
        y: &SmallWitnessTiles<'_>,
        entry: E,
        threads: usize,
    ) -> Vec<Rq>
    where
        E: Fn(usize, usize) -> Rq + Sync,
    {
        let (r, m) = (y.r, y.m);
        #[cfg_attr(
            not(target_arch = "x86_64"),
            allow(clippy::infallible_destructuring_match)
        )]
        let yt = match &y.kind {
            SmallWitnessKind::Tiles(t) => t,
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            SmallWitnessKind::Avx512 { block_l1 } => {
                return avx512::rows_times_small_witness(
                    n_rows, y.y, r, m, block_l1, entry, threads,
                );
            }
            #[cfg(target_arch = "x86_64")]
            SmallWitnessKind::Avx2 { block_l1 } => {
                return avx2::rows_times_small_witness(n_rows, y.y, r, m, block_l1, entry, threads);
            }
        };
        let tpc = yt.tiles_per_chunk;
        // Rows are padded to a multiple of four so that every row runs in a NEON panel.
        let kpad = n_rows.div_ceil(4) * 4;
        let parts = crate::pool::par_map_range(threads, tpc, |t_lo, t_hi| {
            let mut blk = Crt2BlockA::new(kpad, SMALL_TILE_COLS);
            let mut accs: Vec<Crt2Acc> = (0..r).map(|_| Crt2Acc::new(kpad)).collect();
            let mut budget = vec![0u64; r];
            let mut acc_cols = vec![0usize; r];
            let mut dst = vec![[F::ZERO; D]; r * kpad];
            for t in t_lo..t_hi {
                let col_lo = t * SMALL_TILE_COLS;
                let n_blk = (m - col_lo).min(SMALL_TILE_COLS);
                for a in 0..n_rows {
                    let mut c = 0;
                    while c + 2 <= n_blk {
                        blk.set_2cols(a, c, &entry(a, col_lo + c), &entry(a, col_lo + c + 1));
                        c += 2;
                    }
                    if c < n_blk {
                        blk.set(a, c, &entry(a, col_lo + c));
                    }
                }
                for i in 0..r {
                    let idx = i * tpc + t;
                    let n = yt.cols[idx] as usize;
                    if n == 0 {
                        continue;
                    }
                    let need = (n as u64) * (yt.max_abs[idx] as u64);
                    if budget[i] + need > SMALL_FLUSH_BUDGET || acc_cols[i] + n > SMALL_FLUSH_COLS {
                        accs[i].flush_into(&mut dst[i * kpad..(i + 1) * kpad]);
                        budget[i] = 0;
                        acc_cols[i] = 0;
                    }
                    mac_block_crt2_acc(&blk, &yt.tiles[idx], n, &mut accs[i]);
                    budget[i] += need;
                    acc_cols[i] += n;
                }
            }
            for i in 0..r {
                if acc_cols[i] > 0 {
                    accs[i].flush_into(&mut dst[i * kpad..(i + 1) * kpad]);
                }
            }
            dst
        });
        let mut out = vec![Rq::zero(); r * n_rows];
        for part in &parts {
            for i in 0..r {
                for a in 0..n_rows {
                    let src = &part[i * kpad + a];
                    let dst = &mut out[i * n_rows + a].0;
                    for k in 0..D {
                        dst[k] = dst[k].add(src[k]);
                    }
                }
            }
        }
        out
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    #[test]
    fn dot24_crt2_acc_hybrid_matches_neon() {
        use crate::ring::splitmix64;

        let half_p1 = (P1 - 1) / 2;
        let span = P1 as u64; // [-half_p1, +half_p1] has 2 * half_p1 + 1 = P1 values
        let mut st = 0x57E1_E240_A640_0001u64;

        let scalar_ref = |a: &[Panel24I32], z: &[i32], acc: &mut Acc24I64| {
            for col in 0..a.len() {
                let zv = z[col] as i64;
                let av = &a[col].0;
                for r in 0..24 {
                    acc.0[r] = acc.0[r].wrapping_add((av[r] as i64).wrapping_mul(zv));
                }
            }
        };

        // Sweep n = 0..=70 on random centered residues in [-(P1-1)/2, (P1-1)/2] with both zero
        // and non-zero initial accumulators.
        for n in 0..=70usize {
            let a: Vec<Panel24I32> = (0..n)
                .map(|_| {
                    Panel24I32(std::array::from_fn(|_| {
                        (splitmix64(&mut st) % span) as i32 - half_p1
                    }))
                })
                .collect();
            let z: Vec<i32> = (0..n)
                .map(|_| (splitmix64(&mut st) % span) as i32 - half_p1)
                .collect();

            for init_nonzero in [false, true] {
                let init = if init_nonzero {
                    Acc24I64(std::array::from_fn(|_| (splitmix64(&mut st) as i64) >> 8))
                } else {
                    Acc24I64::ZERO
                };

                let mut acc_hyb = init;
                let mut acc_neon = init;
                let mut acc_ref = init;
                dot24_crt2_acc_hybrid(&a, &z, &mut acc_hyb);
                dot24_crt2_acc_neon(&a, &z, &mut acc_neon);
                scalar_ref(&a, &z, &mut acc_ref);

                assert_eq!(
                    acc_hyb.0, acc_neon.0,
                    "hybrid != neon on random n={n} init_nonzero={init_nonzero}"
                );
                assert_eq!(
                    acc_hyb.0, acc_ref.0,
                    "hybrid != scalar on random n={n} init_nonzero={init_nonzero}"
                );
            }
        }

        // Extreme values with |a|, |z| up to (P1-1)/2 across n = 1..=70.
        let extremes = [half_p1, -half_p1, half_p1 - 1, -(half_p1 - 1), 1, -1, 0];
        for n in 1..=70usize {
            let a_max: Vec<Panel24I32> = (0..n)
                .map(|c| {
                    Panel24I32(std::array::from_fn(|r| {
                        extremes[(c * 29 + r * 7) % extremes.len()]
                    }))
                })
                .collect();
            let z_max: Vec<i32> = (0..n)
                .map(|c| extremes[(c * 13 + 3) % extremes.len()])
                .collect();

            let mut acc_hyb = Acc24I64(std::array::from_fn(|r| {
                if r % 2 == 0 {
                    1i64 << 50
                } else {
                    -(1i64 << 50)
                }
            }));
            let mut acc_neon = acc_hyb;
            let mut acc_ref = acc_hyb;
            dot24_crt2_acc_hybrid(&a_max, &z_max, &mut acc_hyb);
            dot24_crt2_acc_neon(&a_max, &z_max, &mut acc_neon);
            scalar_ref(&a_max, &z_max, &mut acc_ref);

            assert_eq!(acc_hyb.0, acc_neon.0, "hybrid != neon on extreme n={n}");
            assert_eq!(acc_hyb.0, acc_ref.0, "hybrid != scalar on extreme n={n}");

            // All-same maximum magnitude (+half_p1 * +half_p1 and +half_p1 * -half_p1) at n=70.
            if n == 70 {
                for sign in [1i32, -1i32] {
                    let a_all = vec![Panel24I32([half_p1; 24]); n];
                    let z_all = vec![sign * half_p1; n];
                    let mut h = Acc24I64::ZERO;
                    let mut o = Acc24I64::ZERO;
                    let mut s = Acc24I64::ZERO;
                    dot24_crt2_acc_hybrid(&a_all, &z_all, &mut h);
                    dot24_crt2_acc_neon(&a_all, &z_all, &mut o);
                    scalar_ref(&a_all, &z_all, &mut s);
                    assert_eq!(h.0, o.0, "hybrid != neon on uniform extreme sign={sign}");
                    assert_eq!(h.0, s.0, "hybrid != scalar on uniform extreme sign={sign}");
                }
            }
        }

        // Full i32 sign-bit boundary check (i32::MIN / i32::MAX) for smaddl vs smlal.
        let i32_edges = [i32::MIN, i32::MAX, i32::MIN + 1, i32::MAX - 1, -1, 0, 1];
        let small_z = [1i32, -1, 3, -3, 7, -7, 0, 2, -2];
        for n in 1..=9usize {
            let a: Vec<Panel24I32> = (0..n)
                .map(|c| {
                    Panel24I32(std::array::from_fn(|r| {
                        i32_edges[(c * 5 + r * 3) % i32_edges.len()]
                    }))
                })
                .collect();
            let z: Vec<i32> = (0..n).map(|c| small_z[c % small_z.len()]).collect();
            let mut h = Acc24I64::ZERO;
            let mut o = Acc24I64::ZERO;
            let mut s = Acc24I64::ZERO;
            dot24_crt2_acc_hybrid(&a, &z, &mut h);
            dot24_crt2_acc_neon(&a, &z, &mut o);
            scalar_ref(&a, &z, &mut s);
            assert_eq!(h.0, o.0, "hybrid != neon on i32 edge a n={n}");
            assert_eq!(h.0, s.0, "hybrid != scalar on i32 edge a n={n}");

            // Swapped: extreme i32::MIN/MAX in z, small signed values in a.
            let a_sw: Vec<Panel24I32> = (0..n)
                .map(|c| {
                    Panel24I32(std::array::from_fn(|r| {
                        small_z[(c * 3 + r) % small_z.len()]
                    }))
                })
                .collect();
            let z_sw: Vec<i32> = (0..n).map(|c| i32_edges[c % i32_edges.len()]).collect();
            let mut h2 = Acc24I64::ZERO;
            let mut o2 = Acc24I64::ZERO;
            let mut s2 = Acc24I64::ZERO;
            dot24_crt2_acc_hybrid(&a_sw, &z_sw, &mut h2);
            dot24_crt2_acc_neon(&a_sw, &z_sw, &mut o2);
            scalar_ref(&a_sw, &z_sw, &mut s2);
            assert_eq!(h2.0, o2.0, "hybrid != neon on i32 edge z n={n}");
            assert_eq!(h2.0, s2.0, "hybrid != scalar on i32 edge z n={n}");
        }
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    #[test]
    fn forward_4x_u8_into_crt2_opt_matches_a35_and_scalar() {
        use crate::ring::splitmix64;

        let check_congruent = |batched: &Crt2Z, scalar: &Crt2Z, tag: &str| {
            let b = batched.as_slice();
            let s = scalar.as_slice();
            assert_eq!(b.len(), s.len());
            let stride = batched.stride;
            for slot in 0..CRT2_SLOTS {
                let p = if slot < D { P1 } else { P2 };
                // The vector kernels return lazily reduced residues in (-p, p); only congruence
                // with the scalar reference and bit equality between the two kernels are required.
                let lim = p - 1;
                for col in 0..stride {
                    let bv = b[slot * stride + col];
                    let sv = s[slot * stride + col];
                    assert!(bv.abs() <= lim, "{tag}: slot={slot} col={col} |{bv}| > {lim}");
                    assert_eq!(
                        (bv as i64 - sv as i64).rem_euclid(p as i64),
                        0,
                        "{tag}: slot={slot} col={col} {bv} != {sv} mod {p}"
                    );
                }
            }
        };

        let mut st = 0x57E1_EC47_0001_u64;
        // 1. Extreme full-length 64-byte pixel blocks: all-0, all-255, alternating, impulses.
        let all0 = [0u8; D];
        let all255 = [255u8; D];
        let alt01: [u8; D] = std::array::from_fn(|i| if i % 2 == 0 { 0 } else { 255 });
        let alt10: [u8; D] = std::array::from_fn(|i| if i % 2 == 0 { 255 } else { 0 });
        let ramp: [u8; D] = std::array::from_fn(|i| (i * 4) as u8);
        let imp0: [u8; D] = std::array::from_fn(|i| if i == 0 { 255 } else { 0 });
        let imp63: [u8; D] = std::array::from_fn(|i| if i == D - 1 { 255 } else { 0 });
        let ones = [1u8; D];

        let extreme_quads: [(&[u8], &[u8], &[u8], &[u8]); 4] = [
            (&all0, &all0, &all0, &all0),
            (&all255, &all255, &all255, &all255),
            (&all0, &all255, &alt01, &alt10),
            (&ramp, &imp0, &imp63, &ones),
        ];

        let mut z_opt = Crt2Z::new(64);
        let mut z_a35 = Crt2Z::new(64);
        let mut z_ref = Crt2Z::new(64);
        for (q, &(p0, p1, p2, p3)) in extreme_quads.iter().enumerate() {
            let col = q * 4;
            forward_4x_u8_into_crt2_opt(p0, p1, p2, p3, &mut z_opt, col);
            forward_4x_u8_into_crt2_a35(p0, p1, p2, p3, &mut z_a35, col);
            for (k, px) in [p0, p1, p2, p3].into_iter().enumerate() {
                forward_u8_into_crt2(px, &mut z_ref, col + k);
            }
        }
        assert_eq!(
            z_opt.as_slice(),
            z_a35.as_slice(),
            "forward_4x_u8_into_crt2 opt != a35 on extreme blocks"
        );
        check_congruent(&z_opt, &z_ref, "extreme");

        // 2. Partial-length trailing blocks mixed with full blocks.
        let partials: Vec<Vec<u8>> = [0usize, 1, 7, 8, 31, 32, 63, 64]
            .into_iter()
            .map(|len| (0..len).map(|_| (splitmix64(&mut st) >> 33) as u8).collect())
            .collect();
        let mut zp_opt = Crt2Z::new(12);
        let mut zp_a35 = Crt2Z::new(12);
        let mut zp_ref = Crt2Z::new(12);
        let partial_quads: [(&[u8], &[u8], &[u8], &[u8]); 3] = [
            (&partials[0], &partials[1], &partials[2], &partials[3]),
            (&partials[4], &partials[5], &partials[6], &partials[7]),
            (&all255, &partials[6], &all0, &partials[1]),
        ];
        for (q, &(p0, p1, p2, p3)) in partial_quads.iter().enumerate() {
            let col = q * 4;
            forward_4x_u8_into_crt2_opt(p0, p1, p2, p3, &mut zp_opt, col);
            forward_4x_u8_into_crt2_a35(p0, p1, p2, p3, &mut zp_a35, col);
            for (k, px) in [p0, p1, p2, p3].into_iter().enumerate() {
                forward_u8_into_crt2(px, &mut zp_ref, col + k);
            }
        }
        assert_eq!(
            zp_opt.as_slice(),
            zp_a35.as_slice(),
            "forward_4x_u8_into_crt2 opt != a35 on partial blocks"
        );
        check_congruent(&zp_opt, &zp_ref, "partial");

        // 3. Random pixel blocks across multiple strides and column offsets.
        for &max_cols in &[4usize, 12, 64] {
            let mut zr_opt = Crt2Z::new(max_cols);
            let mut zr_a35 = Crt2Z::new(max_cols);
            let mut zr_ref = Crt2Z::new(max_cols);
            let quads = max_cols / 4;
            for q in 0..quads {
                let b: [[u8; D]; 4] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| (splitmix64(&mut st) >> 33) as u8)
                });
                forward_4x_u8_into_crt2_opt(&b[0], &b[1], &b[2], &b[3], &mut zr_opt, q * 4);
                forward_4x_u8_into_crt2_a35(&b[0], &b[1], &b[2], &b[3], &mut zr_a35, q * 4);
                for k in 0..4 {
                    forward_u8_into_crt2(&b[k], &mut zr_ref, q * 4 + k);
                }
            }
            assert_eq!(
                zr_opt.as_slice(),
                zr_a35.as_slice(),
                "forward_4x_u8_into_crt2 opt != a35 on random max_cols={max_cols}"
            );
            check_congruent(&zr_opt, &zr_ref, "random");
        }
    }

    #[test]
    fn zslabs_direct_forward_matches_staged_copy() {
        let mut st = 0x2D1Eu64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u8
        };
        let (tc, cols, slab_cols) = (5usize, 70usize, 32usize);
        let blocks: Vec<Vec<u8>> = (0..tc * cols).map(|_| (0..D).map(|_| next()).collect()).collect();
        let mut staged = Crt2ZSlabs::new(tc, cols, slab_cols);
        let mut direct = Crt2ZSlabs::new(tc, cols, slab_cols);
        let mut z_tmp = Crt2Z::new(slab_cols);
        let mut z_one = Crt2Z::new(4);
        for ci in 0..tc {
            for slab in 0..cols.div_ceil(slab_cols) {
                let k0 = slab * slab_cols;
                let n = (cols - k0).min(slab_cols);
                for q in 0..n / 4 {
                    let b = |t: usize| blocks[ci * cols + k0 + 4 * q + t].as_slice();
                    forward_4x_u8_into_crt2(b(0), b(1), b(2), b(3), &mut z_tmp, 4 * q);
                    direct.forward_4x_u8_direct_mode([b(0), b(1), b(2), b(3)], slab, ci, 4 * q, &mut z_one, true);
                }
                staged.copy_from_tmp(slab, ci, 0, 4 * (n / 4), &z_tmp);
            }
        }
        assert!(staged.as_slice() == direct.as_slice());
        // Pipelined whole-line stores give the same buffer once finished.
        let mut piped = Crt2ZSlabs::new(tc, cols, slab_cols);
        let mut stage = Crt2ZLineStage::new();
        assert!(piped.line_aligned());
        for ci in 0..tc {
            for slab in 0..cols.div_ceil(slab_cols) {
                let k0 = slab * slab_cols;
                let n = (cols - k0).min(slab_cols);
                let groups = n / ZLINE_COLS;
                for g in 0..groups {
                    let px = std::array::from_fn(|t| blocks[ci * cols + k0 + ZLINE_COLS * g + t].as_slice());
                    piped.forward_16x_u8_lines_pipelined(px, slab, ci, ZLINE_COLS * g, &mut stage);
                }
                for q in groups * ZLINE_COLS / 4..n / 4 {
                    let b = |t: usize| blocks[ci * cols + k0 + 4 * q + t].as_slice();
                    piped.forward_4x_u8_direct_mode([b(0), b(1), b(2), b(3)], slab, ci, 4 * q, &mut z_one, true);
                }
            }
        }
        piped.finish_lines(&mut stage);
        assert!(piped.as_slice() == direct.as_slice());
        // The staged contents equal the scalar transform of each block.
        for ci in 0..tc {
            for col in 0..4 * (cols / 4).min(slab_cols / 4) {
                let mut one = Crt2Z::new(4);
                forward_u8_into_crt2(&blocks[ci * cols + col], &mut one, 0);
                for s in 0..CRT2_SLOTS {
                    let got = staged.as_slice()[s * staged.slot_stride + ci * staged.sub_stride + col];
                    assert_eq!(got, one.as_slice()[s * one.stride]);
                }
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn mac_slab_crt2_acc_matches_block() {
        use crate::prg::Aes128Key;
        use crate::ring::splitmix64;

        let key_a = Aes128Key::from_seed(0xA35_0005);
        let mut st = 0x57E1_51AB_0001_u64;
        #[cfg(target_arch = "aarch64")]
        let modes = [false, true];
        #[cfg(not(target_arch = "aarch64"))]
        let modes = [false];

        for &(kappa, n_cols, tc, slab_cols) in &[
            (12usize, 1usize, 1usize, CRT2_SLAB_COLS),
            (12, 7, 2, CRT2_SLAB_COLS),
            (12, 32, 4, CRT2_SLAB_COLS),
            (12, 33, 5, CRT2_SLAB_COLS),
            (12, 64, 6, CRT2_SLAB_COLS),
            (12, 70, 7, CRT2_SLAB_COLS),
            (17, 69, 9, CRT2_SLAB_COLS),
            (12, 35, 5, 16),
            (17, 25, 4, 15),
        ] {
            let mut a_blk = Crt2BlockA::new(kappa, n_cols);
            let a_slabs = SharedCrt2SlabA::new(kappa, n_cols, slab_cols);
            let mut col = 0usize;
            while col + 2 <= n_cols {
                for row in 0..kappa {
                    let a0 = key_a.expand_ring_elt(row, col);
                    let a1 = key_a.expand_ring_elt(row, col + 1);
                    a_blk.set_2cols(row, col, &a0, &a1);
                    // SAFETY: Single-threaded test with exclusive access.
                    unsafe { a_slabs.set_disjoint_2cols(row, col, &a0, &a1) };
                }
                col += 2;
            }
            if col < n_cols {
                for row in 0..kappa {
                    let a0 = key_a.expand_ring_elt(row, col);
                    a_blk.set(row, col, &a0);
                    // SAFETY: Single-threaded test with exclusive access.
                    unsafe { a_slabs.set_disjoint_col(row, col, &a0) };
                }
            }

            let mut z_slabs = Crt2ZSlabs::new(tc, n_cols, slab_cols);
            let mut z_tmp = Crt2Z::new(slab_cols.min(n_cols));
            let mut ref_accs: Vec<Crt2Acc> = (0..tc).map(|_| Crt2Acc::new(kappa)).collect();
            let mut z_full = Crt2Z::new(n_cols);
            let n_slabs = n_cols.div_ceil(slab_cols);

            for ci in 0..tc {
                for slab in 0..n_slabs {
                    let k0 = slab * slab_cols;
                    let n_slab = (n_cols - k0).min(slab_cols);
                    for j in 0..n_slab {
                        let px: [u8; D] =
                            std::array::from_fn(|_| (splitmix64(&mut st) >> 33) as u8);
                        forward_u8_into_crt2(&px, &mut z_tmp, j);
                        forward_u8_into_crt2(&px, &mut z_full, k0 + j);
                    }
                    z_slabs.copy_from_tmp(slab, ci, 0, n_slab, &z_tmp);
                }
                mac_block_crt2_acc(&a_blk, &z_full, n_cols, &mut ref_accs[ci]);
            }

            // SAFETY: All writes to `a_slabs` completed above.
            let a_ref = unsafe { a_slabs.as_ref_ro() };
            if mac_slab_io_supported(kappa) {
                // Zero start over stale accumulators; flush without clearing.
                for in_order in modes {
                    let mut acc_grp = Crt2AccGroup::new(kappa, tc);
                    for a in acc_grp.pan12.iter_mut() {
                        for v in a.0.iter_mut() {
                            *v = (splitmix64(&mut st) >> 8) as i64;
                        }
                    }
                    mac_slab_crt2_acc_inner(
                        a_ref,
                        &z_slabs,
                        n_cols,
                        &mut acc_grp,
                        0,
                        tc,
                        in_order,
                        true,
                    );
                    for ci in 0..tc {
                        let mut dst_got = vec![[F::ZERO; D]; kappa];
                        let mut dst_ref = vec![[F::ZERO; D]; kappa];
                        acc_grp.flush_chunk_into_keep(ci, &mut dst_got);
                        let mut ref_clone = ref_accs[ci].clone();
                        ref_clone.flush_into(&mut dst_ref);
                        assert_eq!(dst_got, dst_ref, "zero_first kappa={kappa} n_cols={n_cols} tc={tc} in_order={in_order} ci={ci}");
                    }
                }
            }
            for in_order in modes {
                let mut acc_grp = Crt2AccGroup::new(kappa, tc);
                mac_slab_crt2_acc_inner(
                    a_ref,
                    &z_slabs,
                    n_cols,
                    &mut acc_grp,
                    0,
                    tc,
                    in_order,
                    false,
                );
                for ci in 0..tc {
                    let mut dst_got = vec![[F::ZERO; D]; kappa];
                    let mut dst_ref = vec![[F::ZERO; D]; kappa];
                    acc_grp.flush_chunk_into(ci, &mut dst_got);
                    let mut ref_clone = ref_accs[ci].clone();
                    ref_clone.flush_into(&mut dst_ref);
                    assert_eq!(
                        dst_got, dst_ref,
                        "mac_slab_crt2_acc mismatch kappa={kappa} n_cols={n_cols} tc={tc} slab_cols={slab_cols} in_order={in_order} ci={ci}"
                    );
                }
            }
        }
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    #[test]
    fn set_disjoint_2cols_opt_matches_a35_and_scalar() {
        use crate::ring::splitmix64;

        let mut st = 0x57E1_EA2C_0002_u64;
        let half_p = (P - 1) / 2;
        let edge_vals = [
            0u64,
            1,
            2,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xFFFF_FFFF,
            half_p - 1,
            half_p,
            half_p + 1,
            half_p + 2,
            P - 2,
            P - 1,
        ];

        let make_const = |v: u64| Rq([F(v); D]);
        let make_pattern = |shift: usize| {
            Rq(std::array::from_fn(|k| {
                F(edge_vals[(k + shift) % edge_vals.len()])
            }))
        };
        let make_rand = |st: &mut u64| {
            Rq(std::array::from_fn(|_| {
                let x = splitmix64(st);
                F(if x >= P { x - P } else { x })
            }))
        };

        // kappa = 19 exercises pan12 (rows 0..12), pan4 (rows 12..16), and tail (rows 16..19).
        let kappa = 19usize;
        let max_cols = 12usize;
        let a_opt = Crt2BlockA::new(kappa, max_cols);
        let a_a35 = Crt2BlockA::new(kappa, max_cols);
        let a_ref = Crt2BlockA::new(kappa, max_cols);

        let extreme_pairs: [(Rq, Rq); 4] = [
            (make_const(0), make_const(P - 1)),
            (make_const(half_p), make_const(half_p + 1)),
            (make_const(0x8000_0000), make_const(P - 0x8000_0000)),
            (make_pattern(0), make_pattern(5)),
        ];

        for row in 0..kappa {
            for (pair_idx, (e0, e1)) in extreme_pairs.iter().enumerate() {
                let col0 = pair_idx * 2;
                // SAFETY: Single-threaded test with exclusive access to all three blocks.
                unsafe {
                    a_opt.set_disjoint_2cols_opt(row, col0, e0, e1);
                    a_a35.set_disjoint_2cols_a35(row, col0, e0, e1);
                    a_ref.set_disjoint_col(row, col0, e0);
                    a_ref.set_disjoint_col(row, col0 + 1, e1);
                }
            }
            for col0 in (8..max_cols).step_by(2) {
                let r0 = make_rand(&mut st);
                let r1 = make_rand(&mut st);
                // SAFETY: Single-threaded test with exclusive access to all three blocks.
                unsafe {
                    a_opt.set_disjoint_2cols_opt(row, col0, &r0, &r1);
                    a_a35.set_disjoint_2cols_a35(row, col0, &r0, &r1);
                    a_ref.set_disjoint_col(row, col0, &r0);
                    a_ref.set_disjoint_col(row, col0 + 1, &r1);
                }
            }
        }

        let check_slice = |got: &[i32], want: &[i32], slot: usize, tag: &str| {
            let p = if slot < D { P1 } else { P2 };
            let lim = p / 2 + 3;
            for (k, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(g.abs() <= lim, "{tag}: slot={slot} k={k} |{g}| > {lim}");
                assert_eq!(
                    (g as i64 - w as i64).rem_euclid(p as i64),
                    0,
                    "{tag}: slot={slot} k={k} {g} != {w} mod {p}"
                );
            }
        };

        for (i, ((p_opt, p_a35), p_ref)) in a_opt
            .pan12
            .iter()
            .zip(a_a35.pan12.iter())
            .zip(a_ref.pan12.iter())
            .enumerate()
        {
            assert_eq!(p_opt.0, p_a35.0, "set_disjoint_2cols pan12 opt != a35 at {i}");
            let slot = i / (a_opt.n_pan12 * a_opt.stride);
            check_slice(&p_opt.0, &p_ref.0, slot, "pan12");
        }
        for (i, ((p_opt, p_a35), p_ref)) in a_opt
            .pan4
            .iter()
            .zip(a_a35.pan4.iter())
            .zip(a_ref.pan4.iter())
            .enumerate()
        {
            assert_eq!(p_opt.0, p_a35.0, "set_disjoint_2cols pan4 opt != a35 at {i}");
            let slot = i / (a_opt.n_pan4 * a_opt.stride);
            check_slice(&p_opt.0, &p_ref.0, slot, "pan4");
        }
        assert_eq!(a_opt.tail, a_a35.tail, "set_disjoint_2cols tail opt != a35");
        for (i, (t_opt, t_ref)) in a_opt.tail.iter().zip(a_ref.tail.iter()).enumerate() {
            let slot = i / (a_opt.rem * a_opt.stride);
            check_slice(t_opt, t_ref, slot, "tail");
        }
    }

    #[cfg(test)]
    pub(crate) mod flush_ref {
        use super::*;
        use crate::field::reduce128_pub;

        fn center_i64_mod_ref(v: i64, p: i32) -> i32 {
            let p64 = p as i64;
            let mut r = v % p64;
            let half = (p / 2) as i64;
            if r > half {
                r -= p64;
            } else if r < -half {
                r += p64;
            }
            r as i32
        }

        fn crt_signed_i64_ref(r1: i32, r2: i32) -> i64 {
            let r1_m = if r1 >= P2 { r1 - P2 } else { r1 };
            let mut diff = r2 - r1_m;
            if diff < 0 {
                diff += P2;
            }
            let k = ((diff as u64) * INV_P1_MOD_P2) % (P2 as u64);
            let val = (r1 as u64) + k * (P1 as u64);
            if val > M_CRT_HALF {
                val.wrapping_sub(M_CRT) as i64
            } else {
                val as i64
            }
        }

        fn combine_add_mod_p_ref(dst: F, s_lo: i64, s_hi: i64) -> F {
            let comb = (s_lo as i128) + ((s_hi as i128) << 32) + CRT_I128_BIAS;
            let f = F(reduce128_pub(comb as u128));
            dst.add(f)
        }

        fn ntt_inv_64_ref(x: &mut [i32; D], t: &NttTables) {
            let mut half = 1usize;
            let mut k_base = 32usize;
            while half <= 16 {
                let mut k = k_base;
                let mut start = 0usize;
                while start < D {
                    let wc = t.inv_w[k];
                    let whi = t.inv_whi[k];
                    k += 1;
                    for j in start..start + half {
                        let u = x[j];
                        let v = x[j + half];
                        x[j] = u + v;
                        x[j + half] = mul_twiddle_scalar(u - v, wc, whi, t.p);
                    }
                    start += 2 * half;
                }
                if half == 4 {
                    for v in x.iter_mut() {
                        *v = barrett_center_scalar(*v, t.p, t.half, t.bhi);
                    }
                }
                half <<= 1;
                k_base >>= 1;
            }
            for j in 0..32 {
                let u = x[j];
                let v = x[j + 32];
                let r0 = mul_twiddle_scalar(u + v, t.inv64_w, t.inv64_whi, t.p);
                let r1 = mul_twiddle_scalar(u - v, t.inv0_w, t.inv0_whi, t.p);
                x[j] = if r0 < 0 { r0 + t.p } else { r0 };
                x[j + 32] = if r1 < 0 { r1 + t.p } else { r1 };
            }
        }

        fn flush_into_ref(acc: &mut Crt2Acc, dst: &mut [[F; D]]) {
            assert_eq!(dst.len(), acc.kappa);
            let pan12_rows = acc.n_pan12 * 12;
            let pan4_end = pan12_rows + acc.n_pan4 * 4;

            for row in 0..acc.kappa {
                let mut r1_lo = [0i32; D];
                let mut r1_hi = [0i32; D];
                let mut r2_lo = [0i32; D];
                let mut r2_hi = [0i32; D];

                if row < pan12_rows {
                    let p = row / 12;
                    let lane = (row % 12) * 2;
                    for s in 0..D {
                        let a1 = &mut acc.pan12[s * acc.n_pan12 + p].0;
                        let v1_lo = a1[lane];
                        let v1_hi = a1[lane + 1];
                        a1[lane] = 0;
                        a1[lane + 1] = 0;
                        r1_lo[s] = center_i64_mod_ref(v1_lo, P1);
                        r1_hi[s] = center_i64_mod_ref(v1_hi, P1);

                        let a2 = &mut acc.pan12[(D + s) * acc.n_pan12 + p].0;
                        let v2_lo = a2[lane];
                        let v2_hi = a2[lane + 1];
                        a2[lane] = 0;
                        a2[lane + 1] = 0;
                        r2_lo[s] = center_i64_mod_ref(v2_lo, P2);
                        r2_hi[s] = center_i64_mod_ref(v2_hi, P2);
                    }
                } else if row < pan4_end {
                    let p = (row - pan12_rows) / 4;
                    let lane = ((row - pan12_rows) % 4) * 2;
                    for s in 0..D {
                        let a1 = &mut acc.pan4[s * acc.n_pan4 + p].0;
                        let v1_lo = a1[lane];
                        let v1_hi = a1[lane + 1];
                        a1[lane] = 0;
                        a1[lane + 1] = 0;
                        r1_lo[s] = center_i64_mod_ref(v1_lo, P1);
                        r1_hi[s] = center_i64_mod_ref(v1_hi, P1);

                        let a2 = &mut acc.pan4[(D + s) * acc.n_pan4 + p].0;
                        let v2_lo = a2[lane];
                        let v2_hi = a2[lane + 1];
                        a2[lane] = 0;
                        a2[lane + 1] = 0;
                        r2_lo[s] = center_i64_mod_ref(v2_lo, P2);
                        r2_hi[s] = center_i64_mod_ref(v2_hi, P2);
                    }
                } else {
                    let tr = row - pan4_end;
                    for s in 0..D {
                        let a1 = &mut acc.tail[s * acc.rem + tr];
                        let (v1_lo, v1_hi) = (a1[0], a1[1]);
                        *a1 = [0, 0];
                        r1_lo[s] = center_i64_mod_ref(v1_lo, P1);
                        r1_hi[s] = center_i64_mod_ref(v1_hi, P1);

                        let a2 = &mut acc.tail[(D + s) * acc.rem + tr];
                        let (v2_lo, v2_hi) = (a2[0], a2[1]);
                        *a2 = [0, 0];
                        r2_lo[s] = center_i64_mod_ref(v2_lo, P2);
                        r2_hi[s] = center_i64_mod_ref(v2_hi, P2);
                    }
                }

                ntt_inv_64_ref(&mut r1_lo, &T1);
                ntt_inv_64_ref(&mut r1_hi, &T1);
                ntt_inv_64_ref(&mut r2_lo, &T2);
                ntt_inv_64_ref(&mut r2_hi, &T2);

                let out_row = &mut dst[row];
                for k in 0..D {
                    let s_lo = crt_signed_i64_ref(r1_lo[k], r2_lo[k]);
                    let s_hi = crt_signed_i64_ref(r1_hi[k], r2_hi[k]);
                    out_row[k] = combine_add_mod_p_ref(out_row[k], s_lo, s_hi);
                }
            }
        }

        fn set_acc_lane(
            acc: &mut Crt2Acc,
            row: usize,
            slot: usize,
            v_lo: i64,
            v_hi: i64,
        ) {
            let pan12_rows = acc.n_pan12 * 12;
            let pan4_end = pan12_rows + acc.n_pan4 * 4;
            if row < pan12_rows {
                let p = row / 12;
                let lane = (row % 12) * 2;
                let a = &mut acc.pan12[slot * acc.n_pan12 + p].0;
                a[lane] = v_lo;
                a[lane + 1] = v_hi;
            } else if row < pan4_end {
                let p = (row - pan12_rows) / 4;
                let lane = ((row - pan12_rows) % 4) * 2;
                let a = &mut acc.pan4[slot * acc.n_pan4 + p].0;
                a[lane] = v_lo;
                a[lane + 1] = v_hi;
            } else {
                let tr = row - pan4_end;
                acc.tail[slot * acc.rem + tr] = [v_lo, v_hi];
            }
        }

        fn acc_is_zero(acc: &Crt2Acc) -> bool {
            acc.pan12.iter().all(|p| p.0.iter().all(|&x| x == 0))
                && acc.pan4.iter().all(|p| p.0.iter().all(|&x| x == 0))
                && acc.tail.iter().all(|p| p[0] == 0 && p[1] == 0)
        }

        pub(crate) fn run_flush_helper_differential_checks(seed: u64) {
            let mut st = seed;
            let mut next_u64 = || -> u64 {
                st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            };

            // 1. Differential test of center_i64_mod_p1 / center_i64_mod_p2 on extreme values,
            //    documented accumulator bounds (+-5.91e18), i64::MIN/MAX, 0, and +-P_i multiples.
            let acc_bound: i64 = 512 * (((P1 - 1) / 2) as i64) * (((P1 - 1) / 2) as i64);
            let mut center_cases: Vec<i64> = vec![
                0,
                1,
                -1,
                i64::MIN,
                i64::MIN + 1,
                i64::MAX,
                i64::MAX - 1,
                acc_bound,
                -acc_bound,
                acc_bound + 1,
                -acc_bound - 1,
                1i64 << 31,
                -(1i64 << 31),
                1i64 << 32,
                -(1i64 << 32),
                (1i64 << 32) - 1,
                -(1i64 << 32) + 1,
                1i64 << 62,
                -(1i64 << 62),
            ];
            for &p in &[P1 as i64, P2 as i64] {
                let half = p / 2;
                for mult in [0i64, 1, 2, 10, 20, 1_000_000, acc_bound / p, i64::MAX / p] {
                    for &delta in &[-half - 1, -half, -half + 1, -1, 0, 1, half - 1, half, half + 1] {
                        if let Some(v) = mult.checked_mul(p).and_then(|x| x.checked_add(delta)) {
                            center_cases.push(v);
                        }
                        if let Some(v) = (-mult).checked_mul(p).and_then(|x| x.checked_add(delta)) {
                            center_cases.push(v);
                        }
                    }
                }
            }
            for _ in 0..100_000 {
                let raw = next_u64() as i64;
                center_cases.push(raw);
                center_cases.push(raw % (acc_bound + 1));
            }
            for &v in &center_cases {
                assert_eq!(center_i64_mod_p1(v), center_i64_mod_ref(v, P1), "center P1 v={v}");
                assert_eq!(center_i64_mod_p2(v), center_i64_mod_ref(v, P2), "center P2 v={v}");
            }

            // 2. Differential test of crt_signed_i64 on boundary and random residue pairs.
            let r1_edges = [
                0,
                1,
                2,
                HALF_P1 - 1,
                HALF_P1,
                HALF_P1 + 1,
                P2 - 1,
                P2,
                P2 + 1,
                P1 - 2,
                P1 - 1,
            ];
            let r2_edges = [
                0,
                1,
                2,
                HALF_P2 - 1,
                HALF_P2,
                HALF_P2 + 1,
                P2 - 2,
                P2 - 1,
            ];
            for &r1 in &r1_edges {
                for &r2 in &r2_edges {
                    assert_eq!(crt_signed_i64(r1, r2), crt_signed_i64_ref(r1, r2), "crt edge ({r1},{r2})");
                }
            }
            // Boundary values near +-M_CRT_HALF and 0, +-1.
            for &target in &[
                0i64,
                1,
                -1,
                M_CRT_HALF as i64,
                M_CRT_HALF as i64 - 1,
                -(M_CRT_HALF as i64),
                -(M_CRT_HALF as i64) + 1,
                P1 as i64,
                P2 as i64,
                -(P1 as i64),
                -(P2 as i64),
            ] {
                let u = if target < 0 {
                    (target + M_CRT as i64) as u64
                } else {
                    target as u64
                };
                let r1 = (u % (P1 as u64)) as i32;
                let r2 = (u % (P2 as u64)) as i32;
                assert_eq!(crt_signed_i64(r1, r2), crt_signed_i64_ref(r1, r2), "crt target={target}");
            }
            for _ in 0..100_000 {
                let r1 = (next_u64() % (P1 as u64)) as i32;
                let r2 = (next_u64() % (P2 as u64)) as i32;
                assert_eq!(crt_signed_i64(r1, r2), crt_signed_i64_ref(r1, r2), "crt rand ({r1},{r2})");
            }

            // 3. Differential test of combine_add_mod_p on extremes and randoms.
            let mh = M_CRT_HALF as i64;
            let dst_edges = [0u64, 1, 2, 31, 32, HALF_P_GOLD, HALF_P_GOLD + 1, P - 2, P - 1];
            let s_edges = [
                0i64,
                1,
                -1,
                mh,
                mh - 1,
                -mh,
                -mh + 1,
                0xFFFF_FFFF,
                -0xFFFF_FFFF,
                1i64 << 32,
                -(1i64 << 32),
                (1i64 << 32) - 1,
                -((1i64 << 32) - 1),
                (mh & !0xFFFF_FFFF) | 0xFFFF_FFFF,
                (-mh & !0xFFFF_FFFF) | 0xFFFF_FFFF,
            ];
            for &d in &dst_edges {
                for &lo in &s_edges {
                    for &hi in &s_edges {
                        assert_eq!(
                            combine_add_mod_p(F(d), lo, hi),
                            combine_add_mod_p_ref(F(d), lo, hi),
                            "combine edge d={d} lo={lo} hi={hi}"
                        );
                    }
                }
            }
            for _ in 0..100_000 {
                let d = next_u64() % P;
                let lo = ((next_u64() % M_CRT) as i64) - mh;
                let hi = ((next_u64() % M_CRT) as i64) - mh;
                assert_eq!(
                    combine_add_mod_p(F(d), lo, hi),
                    combine_add_mod_p_ref(F(d), lo, hi),
                    "combine rand d={d} lo={lo} hi={hi}"
                );
            }
            // Targeted carry and canonicalization boundary tests: drive s3/s4 across 2^64 and P.
            for &delta in &[-2i64, -1, 0, 1, 2] {
                for &d in &[0u64, 1, EPSILON_GOLD, P - EPSILON_GOLD, P - 2, P - 1] {
                    for &hi in &[
                        0i64,
                        1,
                        -1,
                        0xFFFF_FFFFi64,
                        -0xFFFF_FFFFi64,
                        (1i64 << 32) - 1,
                        -((1i64 << 32) - 1),
                    ] {
                        let lo_vals = [
                            delta,
                            delta.wrapping_sub(EPSILON_GOLD as i64),
                            delta.wrapping_add(EPSILON_GOLD as i64),
                            mh.wrapping_sub(delta.unsigned_abs() as i64),
                            (-mh).wrapping_add(delta.unsigned_abs() as i64),
                        ];
                        for lo in lo_vals {
                            if (-mh..=mh).contains(&lo) {
                                assert_eq!(
                                    combine_add_mod_p(F(d), lo, hi),
                                    combine_add_mod_p_ref(F(d), lo, hi),
                                    "combine carry boundary d={d} lo={lo} hi={hi}"
                                );
                            }
                        }
                    }
                }
            }

            // 4. Differential test of ntt_inv_64 on extreme centered polynomials.
            for t in [&T1, &T2] {
                let half = t.half;
                let mut polys: Vec<[i32; D]> = vec![
                    [0; D],
                    [1; D],
                    [-1; D],
                    [half; D],
                    [-half; D],
                    std::array::from_fn(|k| if k % 2 == 0 { half } else { -half }),
                ];
                for _ in 0..64 {
                    polys.push(std::array::from_fn(|_| {
                        ((next_u64() % (t.p as u64)) as i32) - half
                    }));
                }
                for (idx, p_in) in polys.iter().enumerate() {
                    let mut got = *p_in;
                    let mut expected = *p_in;
                    ntt_inv_64(&mut got, t);
                    ntt_inv_64_ref(&mut expected, t);
                    assert_eq!(got, expected, "ntt_inv_64 p={} idx={idx}", t.p);
                }
            }

            // 5. Differential test of full Crt2Acc::flush_into across pan12, pan4, and tail rows
            //    (kappa = 19 -> 1 pan12 + 1 pan4 + 3 tail rows) with extreme & random accumulators
            //    and non-zero initial dst.
            for &kappa in &[1usize, 3, 4, 7, 12, 16, 19, 28] {
                for pattern in 0..6usize {
                    let mut acc_fast = Crt2Acc::new(kappa);
                    let mut acc_ref = Crt2Acc::new(kappa);
                    let mut dst_fast: Vec<[F; D]> = (0..kappa)
                        .map(|_| {
                            std::array::from_fn(|k| match (pattern + k) % 5 {
                                0 => F(0),
                                1 => F(P - 1),
                                2 => F(HALF_P_GOLD),
                                _ => F(next_u64() % P),
                            })
                        })
                        .collect();
                    let mut dst_ref = dst_fast.clone();

                    for row in 0..kappa {
                        for slot in 0..CRT2_SLOTS {
                            let p = if slot < D { P1 as i64 } else { P2 as i64 };
                            let (v_lo, v_hi) = match pattern {
                                0 => (0, 0),
                                1 => (acc_bound, -acc_bound),
                                2 => (-acc_bound, acc_bound),
                                3 => {
                                    let m = ((row as i64 + 1) * (slot as i64 + 1) * 997) % (acc_bound / p);
                                    let d = if slot % 2 == 0 { p / 2 } else { -(p / 2) };
                                    (m * p + d, -m * p - d)
                                }
                                4 => (i64::MAX, i64::MIN),
                                _ => {
                                    let r0 = (next_u64() as i64) % (acc_bound + 1);
                                    let r1 = (next_u64() as i64) % (acc_bound + 1);
                                    (r0, r1)
                                }
                            };
                            set_acc_lane(&mut acc_fast, row, slot, v_lo, v_hi);
                            set_acc_lane(&mut acc_ref, row, slot, v_lo, v_hi);
                        }
                    }

                    acc_fast.flush_into(&mut dst_fast);
                    flush_into_ref(&mut acc_ref, &mut dst_ref);
                    assert_eq!(dst_fast, dst_ref, "flush_into diff kappa={kappa} pattern={pattern}");
                    assert!(acc_is_zero(&acc_fast), "flush_into did not zero acc kappa={kappa}");
                }
            }

            // 6. Differential test of Crt2AccGroup::flush_chunk_into (RESET=true) and
            //    flush_chunk_into_keep (RESET=false) against flush_into_ref across multiple chunks.
            for &(kappa, tc) in &[(12usize, 3usize), (24, 2), (19, 3)] {
                let mut grp = Crt2AccGroup::new(kappa, tc);
                let mut ref_accs: Vec<Crt2Acc> = (0..tc).map(|_| Crt2Acc::new(kappa)).collect();
                let dst_init: Vec<Vec<[F; D]>> = (0..tc)
                    .map(|_| {
                        (0..kappa)
                            .map(|_| std::array::from_fn(|_| F(next_u64() % P)))
                            .collect()
                    })
                    .collect();

                let pan12_rows = grp.n_pan12 * 12;
                let pan4_end = pan12_rows + grp.n_pan4 * 4;
                for ci in 0..tc {
                    for row in 0..kappa {
                        for slot in 0..CRT2_SLOTS {
                            let (v_lo, v_hi) = match (ci + row + slot) % 5 {
                                0 => (0, 0),
                                1 => (acc_bound, -acc_bound),
                                2 => (-acc_bound, acc_bound),
                                3 => (i64::MAX, i64::MIN),
                                _ => (
                                    (next_u64() as i64) % (acc_bound + 1),
                                    (next_u64() as i64) % (acc_bound + 1),
                                ),
                            };
                            set_acc_lane(&mut ref_accs[ci], row, slot, v_lo, v_hi);
                            if row < pan12_rows {
                                let p = row / 12;
                                let lane = (row % 12) * 2;
                                let a = &mut grp.pan12[(slot * grp.n_pan12 + p) * tc + ci].0;
                                a[lane] = v_lo;
                                a[lane + 1] = v_hi;
                            } else if row < pan4_end {
                                let p = (row - pan12_rows) / 4;
                                let lane = ((row - pan12_rows) % 4) * 2;
                                let a = &mut grp.pan4[(slot * grp.n_pan4 + p) * tc + ci].0;
                                a[lane] = v_lo;
                                a[lane + 1] = v_hi;
                            } else {
                                let tr = row - pan4_end;
                                grp.tail[(slot * grp.rem + tr) * tc + ci] = [v_lo, v_hi];
                            }
                        }
                    }
                }

                for ci in 0..tc {
                    let mut dst_ref = dst_init[ci].clone();
                    flush_into_ref(&mut ref_accs[ci], &mut dst_ref);

                    if kappa.is_multiple_of(12) {
                        let mut dst_keep = dst_init[ci].clone();
                        grp.flush_chunk_into_keep(ci, &mut dst_keep);
                        assert_eq!(dst_keep, dst_ref, "flush_chunk_into_keep diff kappa={kappa} ci={ci}");
                    }

                    let mut dst_reset = dst_init[ci].clone();
                    grp.flush_chunk_into(ci, &mut dst_reset);
                    assert_eq!(dst_reset, dst_ref, "flush_chunk_into diff kappa={kappa} ci={ci}");
                }
                assert!(
                    grp.pan12.iter().all(|p| p.0.iter().all(|&x| x == 0))
                        && grp.pan4.iter().all(|p| p.0.iter().all(|&x| x == 0))
                        && grp.tail.iter().all(|p| p[0] == 0 && p[1] == 0),
                    "flush_chunk_into did not zero group kappa={kappa}"
                );
            }
        }
    }

    /// AVX2 kernels for the binary-witness commitment (x86-64 only).
    #[cfg(target_arch = "x86_64")]
    pub mod avx2;

    /// AVX-512 kernels for the binary-witness commitment (x86-64 only).
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    pub mod avx512;

    /// NEON kernels for the binary-witness commitment (AArch64 only).
    #[cfg(target_arch = "aarch64")]
    pub mod neon;
}

/// Slot-major transformed matrix block for `commit_frame_fast`.
///
/// Stores `max_cols * kappa` `RqNtt` entries transposed as `[slot 0..16][row 0..kappa][col 0..n_cols]`
/// of 4 `u64` coefficients each, so each `(slot, row)` inner loop streams sequentially over `col`.
pub struct SlotBlockA {
    kappa: usize,
    stride: usize,
    /// Flat storage indexed as `((s * kappa + row) * stride + col)` -> `[u64; 4]`.
    data: Vec<[u64; 4]>,
}

impl SlotBlockA {
    /// Allocate a reusable slot-major block for up to `max_cols` columns and `kappa` rows.
    pub fn new(kappa: usize, max_cols: usize) -> Self {
        Self {
            kappa,
            stride: max_cols,
            data: vec![[0u64; 4]; 16 * kappa * max_cols],
        }
    }

    /// Store one transformed matrix entry `a_ntt` at `(row, col_in_blk)`.
    #[inline]
    pub fn set(&mut self, row: usize, col_in_blk: usize, a_ntt: &RqNtt) {
        debug_assert!(row < self.kappa && col_in_blk < self.stride);
        for s in 0..16 {
            let base = s * 4;
            let idx = (s * self.kappa + row) * self.stride + col_in_blk;
            self.data[idx] = [
                a_ntt.0[base].0,
                a_ntt.0[base + 1].0,
                a_ntt.0[base + 2].0,
                a_ntt.0[base + 3].0,
            ];
        }
    }

    #[inline(always)]
    fn slice(&self, s: usize, row: usize, n_cols: usize) -> &[[u64; 4]] {
        let start = (s * self.kappa + row) * self.stride;
        &self.data[start..start + n_cols]
    }
}

/// Accumulate `sum_{col=0..n_cols} a_blk[row][col] * z_blk[col]` into `acc[row]` for all
/// `row in 0..kappa` using a slot-major, register-resident schoolbook kernel.
///
/// `z_slots` is a caller-owned reusable scratch buffer (resized if needed) so the hot chunk loop
/// performs zero heap allocations. For each slot `s`, every row streams linearly through `z_slot`
/// and `a_slot` while holding all 7 192-bit lanes in registers across the column block. Inside
/// each column, the four products for a single `z_k` target four distinct accumulator lanes to
/// expose ILP on in-order pipelines.
pub fn mac_block_schoolbook(
    a_blk: &SlotBlockA,
    z_blk: &[RqNtt],
    z_slots: &mut Vec<[u64; 4]>,
    acc: &mut [RqNtt],
) {
    let n_cols = z_blk.len();
    let kappa = a_blk.kappa;
    debug_assert_eq!(acc.len(), kappa);
    debug_assert!(n_cols <= a_blk.stride);
    if n_cols == 0 {
        return;
    }

    z_slots.resize(16 * n_cols, [0u64; 4]);
    for (col, z) in z_blk.iter().enumerate() {
        for s in 0..16 {
            let base = s * 4;
            z_slots[s * n_cols + col] = [
                z.0[base].0,
                z.0[base + 1].0,
                z.0[base + 2].0,
                z.0[base + 3].0,
            ];
        }
    }

    for s in 0..16 {
        let z_s = &z_slots[s * n_cols..(s + 1) * n_cols];
        let psi = SLOT_PSIS[s];
        let base = s * 4;
        for row in 0..kappa {
            let a_sr = a_blk.slice(s, row, n_cols);
            let (mut l0, mut h0) = (0u128, 0u64);
            let (mut l1, mut h1) = (0u128, 0u64);
            let (mut l2, mut h2) = (0u128, 0u64);
            let (mut l3, mut h3) = (0u128, 0u64);
            let (mut l4, mut h4) = (0u128, 0u64);
            let (mut l5, mut h5) = (0u128, 0u64);
            let (mut l6, mut h6) = (0u128, 0u64);

            for (a, z) in a_sr.iter().zip(z_s.iter()) {
                let a0 = a[0] as u128;
                let a1 = a[1] as u128;
                let a2 = a[2] as u128;
                let a3 = a[3] as u128;

                // Four independent products per z_k targeting four distinct accumulator lanes.
                let z0 = z[0] as u128;
                let p0 = a0 * z0;
                let p1 = a1 * z0;
                let p2 = a2 * z0;
                let p3 = a3 * z0;
                add_u192(&mut l0, &mut h0, p0);
                add_u192(&mut l1, &mut h1, p1);
                add_u192(&mut l2, &mut h2, p2);
                add_u192(&mut l3, &mut h3, p3);

                let z1 = z[1] as u128;
                let p0 = a0 * z1;
                let p1 = a1 * z1;
                let p2 = a2 * z1;
                let p3 = a3 * z1;
                add_u192(&mut l1, &mut h1, p0);
                add_u192(&mut l2, &mut h2, p1);
                add_u192(&mut l3, &mut h3, p2);
                add_u192(&mut l4, &mut h4, p3);

                let z2 = z[2] as u128;
                let p0 = a0 * z2;
                let p1 = a1 * z2;
                let p2 = a2 * z2;
                let p3 = a3 * z2;
                add_u192(&mut l2, &mut h2, p0);
                add_u192(&mut l3, &mut h3, p1);
                add_u192(&mut l4, &mut h4, p2);
                add_u192(&mut l5, &mut h5, p3);

                let z3 = z[3] as u128;
                let p0 = a0 * z3;
                let p1 = a1 * z3;
                let p2 = a2 * z3;
                let p3 = a3 * z3;
                add_u192(&mut l3, &mut h3, p0);
                add_u192(&mut l4, &mut h4, p1);
                add_u192(&mut l5, &mut h5, p2);
                add_u192(&mut l6, &mut h6, p3);
            }

            let d0 = reduce_u192(l0, h0);
            let d1 = reduce_u192(l1, h1);
            let d2 = reduce_u192(l2, h2);
            let d3 = reduce_u192(l3, h3);
            let d4 = reduce_u192(l4, h4);
            let d5 = reduce_u192(l5, h5);
            let d6 = reduce_u192(l6, h6);
            let dst = &mut acc[row].0;
            dst[base] = dst[base].add(d0.add(psi.mul(d4)));
            dst[base + 1] = dst[base + 1].add(d1.add(psi.mul(d5)));
            dst[base + 2] = dst[base + 2].add(d2.add(psi.mul(d6)));
            dst[base + 3] = dst[base + 3].add(d3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp;
    use crate::ring::splitmix64;

    fn random_rq(st: &mut u64) -> Rq {
        let mut coeffs = [F::ZERO; D];
        for c in &mut coeffs {
            *c = F::from_u64(splitmix64(st));
        }
        Rq(coeffs)
    }

    /// The fixed-multiplier product equals `F::mul` for canonical, non-canonical and extreme
    /// left operands and every twiddle table.
    #[test]
    fn tw_mul_matches_field_mul() {
        let mut st = 0x7717_AB1E_5EED_0001u64;
        let mut tws: Vec<Tw> = vec![FWD_L0_TW, INV_L0_SCALED_TW, INV_16_TW, tw(F::ZERO), tw(F::ONE), tw(F(P - 1))];
        tws.extend_from_slice(&FWD_L1_TW);
        tws.extend_from_slice(&FWD_L2_TW);
        tws.extend_from_slice(&FWD_L3_TW);
        tws.extend_from_slice(&INV_L3_TW);
        tws.extend_from_slice(&INV_L2_TW);
        tws.extend_from_slice(&INV_L1_TW);
        tws.extend_from_slice(&SLOT_PSIS_TW);
        for _ in 0..64 {
            tws.push(tw(F::from_u64(crate::ring::splitmix64(&mut st))));
        }
        let mut xs = vec![0u64, 1, 2, P - 1, P, P + 1, u64::MAX - 1, u64::MAX, 1 << 32, (1 << 32) + 31];
        for _ in 0..2000 {
            xs.push(crate::ring::splitmix64(&mut st));
        }
        for t in &tws {
            for &x in &xs {
                let got = tw_mul(x, t);
                assert!(got < P);
                assert_eq!(got, F(x).mul(t.w).0, "x={x} w={}", t.w.0);
            }
        }
    }

    #[test]
    fn ntt_constants_and_roundtrip_axioms() {
        let zeta = F(ZETA);
        assert_eq!(zeta.pow(16), F(P - 1));
        assert_eq!(zeta.pow(32), F::ONE);
        assert_ne!(zeta.pow(8), F(P - 1));
        assert_ne!(zeta.pow(8), F::ONE);
        assert_eq!(F(16).mul(INV_16), F::ONE);
        assert_eq!(F(1u64 << 32).add(F(31)).pow(2), F(EPSILON_SQ_MOD_P as u64));

        // Verify all 16 slot moduli are distinct roots of X^16 + 1 == 0.
        for s in 0..16 {
            assert_eq!(SLOT_PSIS[s].pow(16), F(P - 1));
            for t in (s + 1)..16 {
                assert_ne!(SLOT_PSIS[s], SLOT_PSIS[t]);
            }
        }

        let mut st = 0x1234_5678_ABCD_EF01u64;
        for _ in 0..64 {
            let a = random_rq(&mut st);
            let a_ntt = RqNtt::forward(&a);
            let back = a_ntt.inverse();
            assert_eq!(back.0, a.0);
        }
    }

    #[test]
    fn mac16_matches_schoolbook_rq_mul_all_regimes() {
        let mut st = 0xCAFE_BABE_9988_7766u64;

        // 1. Single products: [-128, 127], [-1024, 1023], full i16, and extremes.
        for &(bound, count) in &[(127i32, 32usize), (1024, 32), (32767, 32)] {
            let span = (2 * bound + 1) as u64;
            for _ in 0..count {
                let a = random_rq(&mut st);
                let mut s = [0i16; D];
                for c in &mut s {
                    *c = ((splitmix64(&mut st) % span) as i32 - bound) as i16;
                }
                let mut got = [F::ZERO; D];
                mac_i16_into(&a, &s, &mut got);
                let expected = a.mul(&decomp::i16_poly_to_rq(&s));
                assert_eq!(got, expected.0);
            }
        }

        // 2. Multi-element inner product mixing [-128, 127], full i16, i16::MIN, i16::MAX, and P-1.
        let n = 48usize;
        let mut row: Vec<Rq> = (0..n).map(|_| random_rq(&mut st)).collect();
        row[0] = Rq([F(P - 1); D]);
        row[1] = Rq([F(P - 1); D]);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let mut poly = [0i16; D];
            match i % 4 {
                0 => {
                    for c in &mut poly {
                        *c = ((splitmix64(&mut st) % 256) as i32 - 128) as i16;
                    }
                }
                1 => {
                    for c in &mut poly {
                        *c = splitmix64(&mut st) as i16;
                    }
                }
                2 => poly = [i16::MIN; D],
                _ => poly = [i16::MAX; D],
            }
            y.push(poly);
        }
        let got = inner_product_rq_i16_mac16(&row, &y);
        let mut expected = [F::ZERO; D];
        for (a, s) in row.iter().zip(y.iter()) {
            a.mac_into(&decomp::i16_poly_to_rq(s), &mut expected);
        }
        assert_eq!(got.0, expected);
    }

    #[test]
    fn ntt_mul_and_lazy_acc_match_schoolbook_rq_mul() {
        let mut st = 0xDEAD_BEEF_1357_2468u64;

        // Single products.
        for _ in 0..64 {
            let a = random_rq(&mut st);
            let b = random_rq(&mut st);
            let got = RqNtt::forward(&a).mul(&RqNtt::forward(&b)).inverse();
            let expected = a.mul(&b);
            assert_eq!(got.0, expected.0);
        }

        // Multi-term lazy u192 stress test forcing hi > 0 carries (all coeffs near P - 1).
        let n = 64usize;
        let mut a_vec: Vec<Rq> = (0..n).map(|_| random_rq(&mut st)).collect();
        let mut b_vec: Vec<Rq> = (0..n).map(|_| random_rq(&mut st)).collect();
        for i in 0..8 {
            a_vec[i] = Rq([F(P - 1); D]);
            b_vec[i] = Rq([F(P - 1); D]);
        }
        let mut acc = RqNttAcc::new();
        let mut expected = [F::ZERO; D];
        for (a, b) in a_vec.iter().zip(b_vec.iter()) {
            acc.mac(&RqNtt::forward(a), &RqNtt::forward(b));
            a.mac_into(b, &mut expected);
        }
        let got = acc.finish_rq();
        assert_eq!(got.0, expected);

        // Signed i16 and i64 forward NTT equivalence + parallel helper.
        let y: Vec<[i16; D]> = (0..300)
            .map(|i| {
                if i == 0 {
                    [i16::MIN; D]
                } else if i == 1 {
                    [i16::MAX; D]
                } else {
                    let mut p = [0i16; D];
                    for c in &mut p {
                        *c = splitmix64(&mut st) as i16;
                    }
                    p
                }
            })
            .collect();
        let rows: Vec<Rq> = (0..300).map(|_| random_rq(&mut st)).collect();
        let y_ntt = forward_i16_slice_par(&y, 4);
        for th in [1usize, 3, 16] {
            let got = forward_i16_slice_par(&y, th);
            assert!(got.len() == y.len(), "len th={th}");
            for (g, s) in got.iter().zip(y.iter()) {
                assert!(*g == RqNtt::forward_i16(s), "th={th}");
            }
        }
        assert!(forward_i16_slice_par(&[], 4).is_empty());
        let got_par = inner_product_rq_with_ntt_par(&rows, &y_ntt, 4);
        let mut expected_y = [F::ZERO; D];
        for (a, s) in rows.iter().zip(y.iter()) {
            a.mac_into(&decomp::i16_poly_to_rq(s), &mut expected_y);
        }
        assert_eq!(got_par.0, expected_y);

        // Signed i64 forward NTT with large negative and positive values.
        let a_big = random_rq(&mut st);
        let mut z_big = [0i64; D];
        for k in 0..D {
            z_big[k] = if k % 2 == 0 {
                (splitmix64(&mut st) & 0x00FF_FFFF_FFFF) as i64
            } else {
                -((splitmix64(&mut st) & 0x00FF_FFFF_FFFF) as i64)
            };
        }
        let mut z_rq = [F::ZERO; D];
        for k in 0..D {
            z_rq[k] = i64_to_f_fast(z_big[k]);
        }
        let got_z = RqNtt::forward(&a_big).mul(&RqNtt::forward_i64(&z_big)).inverse();
        assert_eq!(got_z.0, a_big.mul(&Rq(z_rq)).0);
    }

    #[test]
    fn reduce_u192_exact_extremes_and_random() {
        use crate::field::reduce128_pub;
        let ref_u192 = |lo: u128, hi: u64| -> F {
            let r_lo = F(reduce128_pub(lo));
            let r_hi = F(reduce128_pub((hi as u128) * EPSILON_SQ_MOD_P));
            r_lo.add(r_hi)
        };
        for &(lo, hi) in &[
            (0u128, 0u64),
            (u128::MAX, 0),
            (0, u64::MAX),
            (u128::MAX, 1),
            (u128::MAX, u64::MAX),
            (u128::MAX - 1, u64::MAX - 1),
            (P as u128, u64::MAX),
        ] {
            assert_eq!(reduce_u192(lo, hi), ref_u192(lo, hi), "lo={lo} hi={hi}");
        }
        let mut st = 0x5555_AAAA_1234_9876u64;
        for _ in 0..10_000 {
            let lo = (splitmix64(&mut st) as u128) | ((splitmix64(&mut st) as u128) << 64);
            let hi = splitmix64(&mut st);
            assert_eq!(reduce_u192(lo, hi), ref_u192(lo, hi));
        }
    }

    #[test]
    fn slot_kernel_matches_rqnttacc_random_max_and_long() {
        let mut st = 0x1122_3344_5566_7788u64;

        // 1. Random inputs across varied kappa and block sizes.
        for &(kappa, n_cols) in &[(1usize, 1usize), (3, 7), (4, 16), (12, 32), (13, 35)] {
            let mut a_blk = SlotBlockA::new(kappa, n_cols);
            let mut a_raw = vec![RqNtt::zero(); n_cols * kappa];
            let mut z_blk = vec![RqNtt::zero(); n_cols];
            for col in 0..n_cols {
                z_blk[col] = RqNtt::forward(&random_rq(&mut st));
                for row in 0..kappa {
                    let a = RqNtt::forward(&random_rq(&mut st));
                    a_raw[col * kappa + row] = a;
                    a_blk.set(row, col, &a);
                }
            }
            let mut got = vec![RqNtt::zero(); kappa];
            let mut z_scratch = Vec::new();
            mac_block_schoolbook(&a_blk, &z_blk, &mut z_scratch, &mut got);

            let mut ref_acc = vec![RqNttAcc::new(); kappa];
            for col in 0..n_cols {
                for row in 0..kappa {
                    ref_acc[row].mac(&a_raw[col * kappa + row], &z_blk[col]);
                }
            }
            for row in 0..kappa {
                assert_eq!(got[row].0, ref_acc[row].finish_ntt().0, "kappa={kappa} n_cols={n_cols} row={row}");
            }
        }

        // 2. Maximal values (all coefficients = P - 1) and long accumulations (>= 8192 terms).
        const BLOCK: usize = 32;
        const LONG_N: usize = 8192 + 19;
        let kappa = 5usize;
        let max_elt = RqNtt([F(P - 1); D]);

        let mut got_max = vec![RqNtt::zero(); kappa];
        let mut ref_max = vec![RqNttAcc::new(); kappa];
        let mut a_blk_max = SlotBlockA::new(kappa, BLOCK);
        for col in 0..BLOCK {
            for row in 0..kappa {
                a_blk_max.set(row, col, &max_elt);
            }
        }
        let z_max = vec![max_elt; BLOCK];
        let mut z_scratch = Vec::new();
        let mut rem = LONG_N;
        while rem > 0 {
            let take = rem.min(BLOCK);
            mac_block_schoolbook(&a_blk_max, &z_max[..take], &mut z_scratch, &mut got_max);
            for _ in 0..take {
                for row in 0..kappa {
                    ref_max[row].mac(&max_elt, &max_elt);
                }
            }
            rem -= take;
        }
        for row in 0..kappa {
            assert_eq!(got_max[row].0, ref_max[row].finish_ntt().0, "long max row={row}");
        }

        // 3. Long random accumulation (>= 8192 terms) across multiple blocks.
        let mut got_long = vec![RqNtt::zero(); kappa];
        let mut ref_long = vec![RqNttAcc::new(); kappa];
        let mut a_blk = SlotBlockA::new(kappa, BLOCK);
        let mut z_blk = vec![RqNtt::zero(); BLOCK];
        let mut done = 0;
        while done < LONG_N {
            let take = (LONG_N - done).min(BLOCK);
            for col in 0..take {
                let mut z = [F::ZERO; D];
                for k in 0..D {
                    z[k] = F::from_u64(splitmix64(&mut st));
                }
                z_blk[col] = RqNtt(z);
                for row in 0..kappa {
                    let mut a = [F::ZERO; D];
                    for k in 0..D {
                        a[k] = F::from_u64(splitmix64(&mut st));
                    }
                    let a_ntt = RqNtt(a);
                    a_blk.set(row, col, &a_ntt);
                    ref_long[row].mac(&a_ntt, &z_blk[col]);
                }
            }
            mac_block_schoolbook(&a_blk, &z_blk[..take], &mut z_scratch, &mut got_long);
            done += take;
        }
        for row in 0..kappa {
            assert_eq!(got_long[row].0, ref_long[row].finish_ntt().0, "long random row={row}");
        }
    }

    #[test]
    fn toom4_kernel_matches_rqnttacc_random_max_and_long() {
        let mut st = 0x9988_7766_5544_3322u64;

        // 1. Random inputs across varied kappa (including non-multiples of 4) and block sizes.
        for &(kappa, n_cols) in &[(1usize, 1usize), (2, 5), (3, 7), (4, 16), (5, 19), (12, 32), (13, 37)] {
            let mut a_blk = Toom4BlockA::new(kappa, n_cols);
            let mut a_raw = vec![RqNtt::zero(); n_cols * kappa];
            let mut z_blk = vec![RqNtt::zero(); n_cols];
            for col in 0..n_cols {
                z_blk[col] = RqNtt::forward(&random_rq(&mut st));
                for row in 0..kappa {
                    let a = RqNtt::forward(&random_rq(&mut st));
                    a_raw[col * kappa + row] = a;
                    a_blk.set(row, col, &a);
                }
            }
            let mut acc_evals = vec![[F::ZERO; TOOM4_POINTS]; kappa];
            let mut z_scratch = Vec::new();
            mac_block_toom4(&a_blk, &z_blk, &mut z_scratch, &mut acc_evals);

            let mut ref_acc = vec![RqNttAcc::new(); kappa];
            for col in 0..n_cols {
                for row in 0..kappa {
                    ref_acc[row].mac(&a_raw[col * kappa + row], &z_blk[col]);
                }
            }
            for row in 0..kappa {
                let got = toom4_evals_to_ntt(&acc_evals[row]);
                assert_eq!(got.0, ref_acc[row].finish_ntt().0, "kappa={kappa} n_cols={n_cols} row={row}");
            }
        }

        // 2. Maximal values (all coefficients = P - 1) and long accumulations (>= 8192 terms).
        const BLOCK: usize = 32;
        const LONG_N: usize = 8192 + 23;
        let kappa = 9usize; // 2 full 4-row panels + 1 tail row
        let max_elt = RqNtt([F(P - 1); D]);

        let mut acc_max = vec![[F::ZERO; TOOM4_POINTS]; kappa];
        let mut ref_max = vec![RqNttAcc::new(); kappa];
        let mut a_blk_max = Toom4BlockA::new(kappa, BLOCK);
        for col in 0..BLOCK {
            for row in 0..kappa {
                a_blk_max.set(row, col, &max_elt);
            }
        }
        let z_max = vec![max_elt; BLOCK];
        let mut z_scratch = Vec::new();
        let mut rem = LONG_N;
        while rem > 0 {
            let take = rem.min(BLOCK);
            mac_block_toom4(&a_blk_max, &z_max[..take], &mut z_scratch, &mut acc_max);
            for _ in 0..take {
                for row in 0..kappa {
                    ref_max[row].mac(&max_elt, &max_elt);
                }
            }
            rem -= take;
        }
        for row in 0..kappa {
            let got = toom4_evals_to_ntt(&acc_max[row]);
            assert_eq!(got.0, ref_max[row].finish_ntt().0, "toom4 long max row={row}");
        }

        // 3. Long random accumulation (>= 8192 terms) across multiple blocks.
        let mut acc_long = vec![[F::ZERO; TOOM4_POINTS]; kappa];
        let mut ref_long = vec![RqNttAcc::new(); kappa];
        let mut a_blk = Toom4BlockA::new(kappa, BLOCK);
        let mut z_blk = vec![RqNtt::zero(); BLOCK];
        let mut done = 0;
        while done < LONG_N {
            let take = (LONG_N - done).min(BLOCK);
            for col in 0..take {
                let mut z = [F::ZERO; D];
                for k in 0..D {
                    z[k] = F::from_u64(splitmix64(&mut st));
                }
                z_blk[col] = RqNtt(z);
                for row in 0..kappa {
                    let mut a = [F::ZERO; D];
                    for k in 0..D {
                        a[k] = F::from_u64(splitmix64(&mut st));
                    }
                    let a_ntt = RqNtt(a);
                    a_blk.set(row, col, &a_ntt);
                    ref_long[row].mac(&a_ntt, &z_blk[col]);
                }
            }
            mac_block_toom4(&a_blk, &z_blk[..take], &mut z_scratch, &mut acc_long);
            done += take;
        }
        for row in 0..kappa {
            let got = toom4_evals_to_ntt(&acc_long[row]);
            assert_eq!(got.0, ref_long[row].finish_ntt().0, "toom4 long random row={row}");
        }
    }

    #[test]
    fn toom4_neon_kernel_matches_rqnttacc_random_extremes_and_long() {
        let mut st = 0xCAFE_1234_5678_9ABCu64;

        // 1. Random inputs across varied kappa (including non-multiples of 4) and odd/even n_cols.
        for &(kappa, n_cols) in &[(1usize, 1usize), (2, 5), (3, 7), (4, 16), (5, 19), (12, 32), (13, 37)] {
            let mut a_blk = Toom4NeonBlockA::new(kappa, n_cols);
            let mut a_raw = vec![RqNtt::zero(); n_cols * kappa];
            let mut z_blk = vec![RqNtt::zero(); n_cols];
            for col in 0..n_cols {
                z_blk[col] = RqNtt::forward(&random_rq(&mut st));
                for row in 0..kappa {
                    let a = RqNtt::forward(&random_rq(&mut st));
                    a_raw[col * kappa + row] = a;
                    a_blk.set(row, col, &a);
                }
            }
            let mut acc_evals = vec![[F::ZERO; TOOM4_POINTS]; kappa];
            let mut acc_i64 = Toom4NeonAcc::new(kappa);
            let mut z_neon = Toom4NeonZ::new(n_cols);
            mac_block_toom4_neon_into_acc(&a_blk, &z_blk, &mut z_neon, &mut acc_i64);
            acc_i64.flush_into(&mut acc_evals);

            let mut ref_acc = vec![RqNttAcc::new(); kappa];
            for col in 0..n_cols {
                for row in 0..kappa {
                    ref_acc[row].mac(&a_raw[col * kappa + row], &z_blk[col]);
                }
            }
            for row in 0..kappa {
                let got = toom4_evals_to_ntt(&acc_evals[row]);
                assert_eq!(got.0, ref_acc[row].finish_ntt().0, "neon kappa={kappa} n_cols={n_cols} row={row}");
            }
        }

        // 2. Extremal values (P-1, HALF_P, HALF_P+1, and maximal positive/negative balanced 22-bit
        //    limbs) over >= 8192 terms, flushing only at TOOM4_NEON_FLUSH_COLS = 2048.
        const BLOCK: usize = 32;
        const LONG_N: usize = 8192 + 23;
        let kappa = 9usize; // 2 full 4-row panels + 1 tail row
        let worst_pos: u64 = ((1u64 << 21) - 1)
            + (((1u64 << 21) - 1) << 22)
            + (((1u64 << 19) - 1) << 44);
        let worst_neg: u64 = P - worst_pos;
        for &val in &[P - 1, HALF_P, HALF_P + 1, worst_pos, worst_neg] {
            let elt = RqNtt([F(val); D]);
            let mut acc_ext = vec![[F::ZERO; TOOM4_POINTS]; kappa];
            let mut acc_i64 = Toom4NeonAcc::new(kappa);
            let mut ref_ext = vec![RqNttAcc::new(); kappa];
            let mut a_blk = Toom4NeonBlockA::new(kappa, BLOCK);
            for col in 0..BLOCK {
                for row in 0..kappa {
                    a_blk.set(row, col, &elt);
                }
            }
            let z_ext = vec![elt; BLOCK];
            let mut z_neon = Toom4NeonZ::new(BLOCK);
            let mut rem = LONG_N;
            let mut since_flush = 0usize;
            while rem > 0 {
                let take = rem.min(BLOCK);
                mac_block_toom4_neon_into_acc(&a_blk, &z_ext[..take], &mut z_neon, &mut acc_i64);
                since_flush += take;
                if since_flush >= TOOM4_NEON_FLUSH_COLS {
                    acc_i64.flush_into(&mut acc_ext);
                    since_flush = 0;
                }
                for _ in 0..take {
                    for row in 0..kappa {
                        ref_ext[row].mac(&elt, &elt);
                    }
                }
                rem -= take;
            }
            if since_flush > 0 {
                acc_i64.flush_into(&mut acc_ext);
            }
            for row in 0..kappa {
                let got = toom4_evals_to_ntt(&acc_ext[row]);
                assert_eq!(got.0, ref_ext[row].finish_ntt().0, "neon long ext val={val} row={row}");
            }
        }

        // 3. Long random accumulation (>= 8192 terms) across multiple blocks with 2048-col flushes.
        let mut acc_long = vec![[F::ZERO; TOOM4_POINTS]; kappa];
        let mut acc_i64 = Toom4NeonAcc::new(kappa);
        let mut ref_long = vec![RqNttAcc::new(); kappa];
        let mut a_blk = Toom4NeonBlockA::new(kappa, BLOCK);
        let mut z_blk = vec![RqNtt::zero(); BLOCK];
        let mut z_neon = Toom4NeonZ::new(BLOCK);
        let mut done = 0;
        let mut since_flush = 0usize;
        while done < LONG_N {
            let take = (LONG_N - done).min(BLOCK);
            for col in 0..take {
                let mut z = [F::ZERO; D];
                for k in 0..D {
                    z[k] = F::from_u64(splitmix64(&mut st));
                }
                z_blk[col] = RqNtt(z);
                for row in 0..kappa {
                    let mut a = [F::ZERO; D];
                    for k in 0..D {
                        a[k] = F::from_u64(splitmix64(&mut st));
                    }
                    let a_ntt = RqNtt(a);
                    a_blk.set(row, col, &a_ntt);
                    ref_long[row].mac(&a_ntt, &z_blk[col]);
                }
            }
            mac_block_toom4_neon_into_acc(&a_blk, &z_blk[..take], &mut z_neon, &mut acc_i64);
            since_flush += take;
            if since_flush >= TOOM4_NEON_FLUSH_COLS {
                acc_i64.flush_into(&mut acc_long);
                since_flush = 0;
            }
            done += take;
        }
        if since_flush > 0 {
            acc_i64.flush_into(&mut acc_long);
        }
        for row in 0..kappa {
            let got = toom4_evals_to_ntt(&acc_long[row]);
            assert_eq!(got.0, ref_long[row].finish_ntt().0, "neon long random row={row}");
        }
    }

    #[test]
    fn crt2_kernel_matches_rqnttacc_random_extremes_and_long() {
        use super::crt2::*;
        let mut st = 0xBEEF_CAFE_0123_4567u64;

        // 1. Random inputs across varied kappa (1..17 covering pan12, pan4, and tail) and odd/even n_cols.
        for &(kappa, n_cols) in &[(1usize, 1usize), (3, 5), (4, 7), (5, 16), (12, 32), (13, 35), (17, 37)] {
            let mut a_blk = Crt2BlockA::new(kappa, n_cols);
            let mut z_buf = Crt2Z::new(n_cols);
            let mut ref_acc = vec![RqNttAcc::new(); kappa];
            for col in 0..n_cols {
                let mut px = [0u8; D];
                for k in 0..D {
                    px[k] = (splitmix64(&mut st) >> 33) as u8;
                }
                forward_u8_into_crt2(&px, &mut z_buf, col);
                let z_ntt = RqNtt::forward_u8(&px);
                for row in 0..kappa {
                    let a = random_rq(&mut st);
                    a_blk.set(row, col, &a);
                    ref_acc[row].mac(&RqNtt::forward(&a), &z_ntt);
                }
            }
            let mut acc_i64 = Crt2Acc::new(kappa);
            mac_block_crt2_acc(&a_blk, &z_buf, n_cols, &mut acc_i64);
            let mut got = vec![[F::ZERO; D]; kappa];
            acc_i64.flush_into(&mut got);
            for row in 0..kappa {
                assert_eq!(got[row], ref_acc[row].finish_rq().0, "crt2 kappa={kappa} n_cols={n_cols} row={row}");
            }
        }

        // 2. Extremal values (P-1, HALF_P, HALF_P+1, and i32::MIN low-limb) with all-255 pixels
        //    over >= 8192 terms, flushing only at CRT2_FLUSH_COLS = 512.
        const BLOCK: usize = 32;
        const LONG_N: usize = 8192 + 23;
        let kappa = 17usize; // 1 pan12 + 1 pan4 + 1 tail row
        let i32_min_limb: u64 = 0x0000_0000_8000_0000;
        let max_px = [255u8; D];
        let max_z_ntt = RqNtt::forward_u8(&max_px);
        let mut z_buf = Crt2Z::new(BLOCK);
        for col in 0..BLOCK {
            forward_u8_into_crt2(&max_px, &mut z_buf, col);
        }

        for &val in &[P - 1, HALF_P, HALF_P + 1, i32_min_limb, P - i32_min_limb] {
            let a_elt = Rq([F(val); D]);
            let a_ntt = RqNtt::forward(&a_elt);
            let mut a_blk = Crt2BlockA::new(kappa, BLOCK);
            for col in 0..BLOCK {
                for row in 0..kappa {
                    a_blk.set(row, col, &a_elt);
                }
            }
            let mut got = vec![[F::ZERO; D]; kappa];
            let mut acc_i64 = Crt2Acc::new(kappa);
            let mut ref_acc = vec![RqNttAcc::new(); kappa];
            let mut rem = LONG_N;
            let mut since_flush = 0usize;
            while rem > 0 {
                let take = rem.min(BLOCK);
                mac_block_crt2_acc(&a_blk, &z_buf, take, &mut acc_i64);
                since_flush += take;
                if since_flush >= CRT2_FLUSH_COLS {
                    acc_i64.flush_into(&mut got);
                    since_flush = 0;
                }
                for _ in 0..take {
                    for row in 0..kappa {
                        ref_acc[row].mac(&a_ntt, &max_z_ntt);
                    }
                }
                rem -= take;
            }
            if since_flush > 0 {
                acc_i64.flush_into(&mut got);
            }
            for row in 0..kappa {
                assert_eq!(got[row], ref_acc[row].finish_rq().0, "crt2 long ext val={val} row={row}");
            }
        }

        // 3. Long random accumulation (>= 8192 terms) across blocks with 512-col flushes.
        let mut got = vec![[F::ZERO; D]; kappa];
        let mut acc_i64 = Crt2Acc::new(kappa);
        let mut ref_acc = vec![RqNttAcc::new(); kappa];
        let mut a_blk = Crt2BlockA::new(kappa, BLOCK);
        let mut done = 0usize;
        let mut since_flush = 0usize;
        while done < LONG_N {
            let take = (LONG_N - done).min(BLOCK);
            for col in 0..take {
                let mut px = [0u8; D];
                for k in 0..D {
                    px[k] = (splitmix64(&mut st) >> 33) as u8;
                }
                forward_u8_into_crt2(&px, &mut z_buf, col);
                let z_ntt = RqNtt::forward_u8(&px);
                for row in 0..kappa {
                    let a = random_rq(&mut st);
                    a_blk.set(row, col, &a);
                    ref_acc[row].mac(&RqNtt::forward(&a), &z_ntt);
                }
            }
            mac_block_crt2_acc(&a_blk, &z_buf, take, &mut acc_i64);
            since_flush += take;
            if since_flush >= CRT2_FLUSH_COLS {
                acc_i64.flush_into(&mut got);
                since_flush = 0;
            }
            done += take;
        }
        if since_flush > 0 {
            acc_i64.flush_into(&mut got);
        }
        for row in 0..kappa {
            assert_eq!(got[row], ref_acc[row].finish_rq().0, "crt2 long random row={row}");
        }

        // 4. Verify 4-block batched forward_4x_u8_into_crt2 matches 4 scalar forward_u8_into_crt2
        //    bit-identically (including full blocks, partial slices, empty slices, and all-255).
        let mut z_batched = Crt2Z::new(12);
        let mut z_single = Crt2Z::new(12);
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        for i in 0..12 {
            let len = match i {
                0 => 0,
                1 => 1,
                2 => 37,
                3 => 63,
                4 => 64,
                _ => 64,
            };
            let mut v = vec![0u8; len];
            for b in v.iter_mut() {
                *b = if i == 5 { 255 } else { (splitmix64(&mut st) >> 33) as u8 };
            }
            blocks.push(v);
        }
        for q in 0..3 {
            let col = q * 4;
            forward_4x_u8_into_crt2(
                &blocks[col],
                &blocks[col + 1],
                &blocks[col + 2],
                &blocks[col + 3],
                &mut z_batched,
                col,
            );
            for k in 0..4 {
                forward_u8_into_crt2(&blocks[col + k], &mut z_single, col + k);
            }
        }
        let mut a_chk = Crt2BlockA::new(17, 12);
        let mut a_chk2 = Crt2BlockA::new(17, 12);
        for pair in 0..6 {
            let col = pair * 2;
            for row in 0..17 {
                let a0 = random_rq(&mut st);
                let a1 = random_rq(&mut st);
                a_chk.set(row, col, &a0);
                a_chk.set(row, col + 1, &a1);
                a_chk2.set_2cols(row, col, &a0, &a1);
            }
        }
        let mut acc_b = Crt2Acc::new(17);
        let mut acc_s = Crt2Acc::new(17);
        mac_block_crt2_acc(&a_chk2, &z_batched, 12, &mut acc_b);
        mac_block_crt2_acc(&a_chk, &z_single, 12, &mut acc_s);
        let mut out_b = vec![[F::ZERO; D]; 17];
        let mut out_s = vec![[F::ZERO; D]; 17];
        acc_b.flush_into(&mut out_b);
        acc_s.flush_into(&mut out_s);
        assert_eq!(out_b, out_s, "forward_4x_u8_into_crt2 / set_2cols mismatch");
    }

    #[test]
    fn crt2_forward_i16_a4_matches_schoolbook() {
        use super::crt2::*;
        let mut st = 0xA4A4_1234_5678_9ABCu64;

        // 1. Random A_4 = {-2, -1, 0, 1} across varied kappa and column counts including 165.
        for &(kappa, n_cols) in &[(1usize, 1usize), (2, 5), (4, 8), (5, 165), (12, 37), (13, 19)] {
            const BLK: usize = 8;
            let mut a_blk = Crt2BlockA::new(kappa, BLK);
            let mut z_buf = Crt2Z::new(BLK);
            let mut acc_i64 = Crt2Acc::new(kappa);
            let mut got = vec![[F::ZERO; D]; kappa];
            let mut ref_out = vec![[F::ZERO; D]; kappa];

            let mut c0 = 0usize;
            let mut since_flush = 0usize;
            while c0 < n_cols {
                let take = (n_cols - c0).min(BLK);
                let mut r_blk = [[0i16; D]; BLK];
                for j in 0..take {
                    let col = c0 + j;
                    for k in 0..D {
                        r_blk[j][k] = match col {
                            0 => -2,
                            1 => -1,
                            2 => 0,
                            3 => 1,
                            _ => ((splitmix64(&mut st) & 3) as i16) - 2,
                        };
                    }
                    forward_i16_into_crt2(&r_blk[j], &mut z_buf, j);
                }
                for row in 0..kappa {
                    let mut j = 0usize;
                    while j + 2 <= take {
                        let a0 = random_rq(&mut st);
                        let a1 = random_rq(&mut st);
                        a_blk.set_2cols(row, j, &a0, &a1);
                        a0.mac_into(&decomp::i16_poly_to_rq(&r_blk[j]), &mut ref_out[row]);
                        a1.mac_into(&decomp::i16_poly_to_rq(&r_blk[j + 1]), &mut ref_out[row]);
                        j += 2;
                    }
                    if j < take {
                        let a0 = random_rq(&mut st);
                        a_blk.set(row, j, &a0);
                        a0.mac_into(&decomp::i16_poly_to_rq(&r_blk[j]), &mut ref_out[row]);
                    }
                }
                mac_block_crt2_acc(&a_blk, &z_buf, take, &mut acc_i64);
                since_flush += take;
                if since_flush >= CRT2_FLUSH_COLS {
                    acc_i64.flush_into(&mut got);
                    since_flush = 0;
                }
                c0 += take;
            }
            if since_flush > 0 {
                acc_i64.flush_into(&mut got);
            }
            assert_eq!(got, ref_out, "crt2 A_4 mismatch for kappa={kappa}, n_cols={n_cols}");
        }

        // 2. Extremal matrix values with all-(-2) blinding over > 512 columns.
        const BLK: usize = 8;
        let kappa = 5usize;
        let all_neg2 = [-2i16; D];
        let all_neg2_rq = decomp::i16_poly_to_rq(&all_neg2);
        let mut z_buf = Crt2Z::new(BLK);
        for j in 0..BLK {
            forward_i16_into_crt2(&all_neg2, &mut z_buf, j);
        }
        let i32_min_limb: u64 = 0x0000_0000_8000_0000;
        for &val in &[P - 1, HALF_P, HALF_P + 1, i32_min_limb, P - i32_min_limb] {
            let a_elt = Rq([F(val); D]);
            let mut a_blk = Crt2BlockA::new(kappa, BLK);
            for row in 0..kappa {
                for pair in 0..(BLK / 2) {
                    a_blk.set_2cols(row, pair * 2, &a_elt, &a_elt);
                }
            }
            let mut got = vec![[F::ZERO; D]; kappa];
            let mut ref_out = vec![[F::ZERO; D]; kappa];
            let mut acc_i64 = Crt2Acc::new(kappa);
            let mut rem = 533usize;
            let mut since_flush = 0usize;
            while rem > 0 {
                let take = rem.min(BLK);
                mac_block_crt2_acc(&a_blk, &z_buf, take, &mut acc_i64);
                since_flush += take;
                if since_flush >= CRT2_FLUSH_COLS {
                    acc_i64.flush_into(&mut got);
                    since_flush = 0;
                }
                for _ in 0..take {
                    for row in 0..kappa {
                        a_elt.mac_into(&all_neg2_rq, &mut ref_out[row]);
                    }
                }
                rem -= take;
            }
            if since_flush > 0 {
                acc_i64.flush_into(&mut got);
            }
            assert_eq!(got, ref_out, "crt2 extremal A_4 mismatch val={val}");
        }
    }

    #[test]
    fn crt2_flush_helpers_match_reference_extremes_and_random() {
        super::crt2::flush_ref::run_flush_helper_differential_checks(0xF105_4C27_BEEF_9911);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rq_ntt_simd_matches_scalar_random_and_extremes() {
        let mut st = 0x51D0_0777_1234_5678u64;
        let mut rq_cases: Vec<Rq> = vec![
            Rq::zero(),
            Rq([F::ONE; D]),
            Rq([F(P - 1); D]),
            Rq([F(P - 2); D]),
            Rq([F(HALF_P); D]),
            Rq([F(HALF_P + 1); D]),
            Rq([F(EPSILON); D]),
            Rq([F(1u64 << 32); D]),
            Rq([F((1u64 << 52) - 1); D]),
            Rq([F(1u64 << 52); D]),
            Rq(std::array::from_fn(|k| if k % 2 == 0 { F(P - 1) } else { F::ONE })),
            Rq(std::array::from_fn(|k| if k % 2 == 0 { F(P - 1) } else { F::ZERO })),
        ];
        for k in 0..D {
            let mut c = [F::ZERO; D];
            c[k] = F(P - 1);
            rq_cases.push(Rq(c));
        }
        for _ in 0..256 {
            rq_cases.push(random_rq(&mut st));
        }

        let scales = [F::ZERO, F::ONE, F(2), F(P - 1), F(EPSILON), F::from_u64(splitmix64(&mut st))];

        for (i, a) in rq_cases.iter().enumerate() {
            let ref_fwd = RqNtt::forward_scalar(a);
            let ref_inv = ref_fwd.inverse_scalar();
            assert_eq!(ref_inv.0, a.0, "scalar roundtrip i={i}");

            let disp_fwd = RqNtt::forward(a);
            assert_eq!(disp_fwd.0, ref_fwd.0, "dispatch forward i={i}");
            assert_eq!(disp_fwd.inverse().0, a.0, "dispatch inverse i={i}");

            let no512_fwd = crate::simd::with_no_avx512_env(Some("1"), || RqNtt::forward(a));
            assert_eq!(no512_fwd.0, ref_fwd.0, "no-avx512 forward i={i}");
            let no512_inv = crate::simd::with_no_avx512_env(Some("1"), || ref_fwd.inverse());
            assert_eq!(no512_inv.0, ref_inv.0, "no-avx512 inverse i={i}");

            if crate::simd::avx2_allowed() {
                let got_f = unsafe { forward_avx2(a) };
                assert_eq!(got_f.0, ref_fwd.0, "avx2 forward i={i}");
                let got_i = unsafe { inverse_avx2(&ref_fwd) };
                assert_eq!(got_i.0, ref_inv.0, "avx2 inverse i={i}");
                for &sc in &scales {
                    if sc != F::ZERO && sc != F::ONE {
                        assert_eq!(
                            unsafe { scale_avx2(&ref_fwd, sc) }.0,
                            ref_fwd.scale_scalar(sc).0,
                            "avx2 scale i={i}"
                        );
                    }
                }
            }
            if crate::simd::avx512_allowed() {
                let got_f = unsafe { forward_avx512f(a) };
                assert_eq!(got_f.0, ref_fwd.0, "avx512f forward i={i}");
                let got_i = unsafe { inverse_avx512f(&ref_fwd) };
                assert_eq!(got_i.0, ref_inv.0, "avx512f inverse i={i}");
                for &sc in &scales {
                    if sc != F::ZERO && sc != F::ONE {
                        assert_eq!(
                            unsafe { scale_avx512f(&ref_fwd, sc) }.0,
                            ref_fwd.scale_scalar(sc).0,
                            "avx512f scale i={i}"
                        );
                    }
                }
            }
        }

        // forward_i16 and forward_u8 extremes + random.
        let mut i16_cases: Vec<[i16; D]> = vec![
            [0; D],
            [1; D],
            [-1; D],
            [i16::MIN; D],
            [i16::MAX; D],
            std::array::from_fn(|k| if k % 2 == 0 { i16::MIN } else { i16::MAX }),
        ];
        for _ in 0..64 {
            i16_cases.push(std::array::from_fn(|_| splitmix64(&mut st) as i16));
        }
        for (i, s) in i16_cases.iter().enumerate() {
            let ref_f = RqNtt::forward_i16_scalar(s);
            assert_eq!(RqNtt::forward_i16(s).0, ref_f.0, "dispatch forward_i16 i={i}");
            if crate::simd::avx2_allowed() {
                assert_eq!(unsafe { forward_i16_avx2(s) }.0, ref_f.0, "avx2 forward_i16 i={i}");
            }
            if crate::simd::avx512_allowed() {
                assert_eq!(unsafe { forward_i16_avx512f(s) }.0, ref_f.0, "avx512f forward_i16 i={i}");
            }
        }

        let mut u8_cases: Vec<[u8; D]> = vec![[0; D], [1; D], [255; D]];
        for _ in 0..32 {
            u8_cases.push(std::array::from_fn(|_| (splitmix64(&mut st) >> 33) as u8));
        }
        for (i, px) in u8_cases.iter().enumerate() {
            let ref_f = RqNtt::forward_u8_scalar(px);
            assert_eq!(RqNtt::forward_u8(px).0, ref_f.0, "dispatch forward_u8 i={i}");
            if crate::simd::avx2_allowed() {
                assert_eq!(unsafe { forward_u8_avx2(px) }.0, ref_f.0, "avx2 forward_u8 i={i}");
            }
            if crate::simd::avx512_allowed() {
                assert_eq!(unsafe { forward_u8_avx512f(px) }.0, ref_f.0, "avx512f forward_u8 i={i}");
            }
        }

        // Batch slice helpers across odd/even/above-threshold lengths.
        for &len in &[0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 129] {
            let rq_sl: Vec<Rq> = (0..len).map(|_| random_rq(&mut st)).collect();
            let got = forward_rq_slice_par(&rq_sl, 2);
            let got_no512 = crate::simd::with_no_avx512_env(Some("1"), || {
                forward_rq_slice_par(&rq_sl, 2)
            });
            for (j, a) in rq_sl.iter().enumerate() {
                let r = RqNtt::forward_scalar(a);
                assert_eq!(got[j].0, r.0, "forward_rq_slice_par len={len} j={j}");
                assert_eq!(got_no512[j].0, r.0, "forward_rq_slice_par no512 len={len} j={j}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_rqntt_local() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut st = 0x1357_9BDF_2468_ACE0u64;
        let n = 50_000usize;
        let rqs: Vec<Rq> = (0..n).map(|_| random_rq(&mut st)).collect();
        let i16s: Vec<[i16; D]> =
            (0..n).map(|_| std::array::from_fn(|_| splitmix64(&mut st) as i16)).collect();
        let mut out = vec![RqNtt::zero(); n];

        let t0 = Instant::now();
        for (d, a) in out.iter_mut().zip(rqs.iter()) {
            *d = RqNtt::forward_scalar(a);
        }
        let dt_fwd_s = t0.elapsed().as_secs_f64();
        black_box(out[0].0[0]);

        let t0 = Instant::now();
        let mut inv_xor = 0u64;
        for a in &out {
            inv_xor ^= a.inverse_scalar().0[0].0;
        }
        let dt_inv_s = t0.elapsed().as_secs_f64();
        black_box(inv_xor);

        let mut out_i16 = vec![RqNtt::zero(); n];
        let t0 = Instant::now();
        for (d, s) in out_i16.iter_mut().zip(i16s.iter()) {
            *d = RqNtt::forward_i16_scalar(s);
        }
        let dt_i16_s = t0.elapsed().as_secs_f64();
        black_box(out_i16[0].0[0]);

        eprintln!(
            "RqNtt::forward     (50k) scalar : {:.2} ms ({:.1} ns/elt)",
            dt_fwd_s * 1e3,
            dt_fwd_s * 1e9 / n as f64
        );
        eprintln!(
            "RqNtt::forward_i16 (50k) scalar : {:.2} ms ({:.1} ns/elt)",
            dt_i16_s * 1e3,
            dt_i16_s * 1e9 / n as f64
        );
        eprintln!(
            "RqNtt::inverse     (50k) scalar : {:.2} ms ({:.1} ns/elt)",
            dt_inv_s * 1e3,
            dt_inv_s * 1e9 / n as f64
        );

        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            let mut out_a = vec![RqNtt::zero(); n];
            let t0 = Instant::now();
            unsafe { forward_rq_slice_avx2(&rqs, &mut out_a) };
            let dt_fwd_a = t0.elapsed().as_secs_f64();
            assert_eq!(out_a[0].0, out[0].0);

            let t0 = Instant::now();
            unsafe { forward_i16_slice_avx2(&i16s, &mut out_a) };
            let dt_i16_a = t0.elapsed().as_secs_f64();
            assert_eq!(out_a[0].0, out_i16[0].0);

            let t0 = Instant::now();
            let mut x = 0u64;
            for a in &out {
                x ^= unsafe { inverse_avx2(a) }.0[0].0;
            }
            let dt_inv_a = t0.elapsed().as_secs_f64();
            assert_eq!(x, inv_xor);

            eprintln!(
                "RqNtt::forward     (50k) avx2   : {:.2} ms ({:.1} ns/elt, {:.2}x vs scalar)",
                dt_fwd_a * 1e3,
                dt_fwd_a * 1e9 / n as f64,
                dt_fwd_s / dt_fwd_a
            );
            eprintln!(
                "RqNtt::forward_i16 (50k) avx2   : {:.2} ms ({:.1} ns/elt, {:.2}x vs scalar)",
                dt_i16_a * 1e3,
                dt_i16_a * 1e9 / n as f64,
                dt_i16_s / dt_i16_a
            );
            eprintln!(
                "RqNtt::inverse     (50k) avx2   : {:.2} ms ({:.1} ns/elt, {:.2}x vs scalar)",
                dt_inv_a * 1e3,
                dt_inv_a * 1e9 / n as f64,
                dt_inv_s / dt_inv_a
            );
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx512_allowed() {
            let mut out_a = vec![RqNtt::zero(); n];
            let t0 = Instant::now();
            unsafe { forward_rq_slice_avx512f(&rqs, &mut out_a) };
            let dt_fwd_a = t0.elapsed().as_secs_f64();
            assert_eq!(out_a[0].0, out[0].0);

            let t0 = Instant::now();
            unsafe { forward_i16_slice_avx512f(&i16s, &mut out_a) };
            let dt_i16_a = t0.elapsed().as_secs_f64();
            assert_eq!(out_a[0].0, out_i16[0].0);

            let t0 = Instant::now();
            let mut x = 0u64;
            for a in &out {
                x ^= unsafe { inverse_avx512f(a) }.0[0].0;
            }
            let dt_inv_a = t0.elapsed().as_secs_f64();
            assert_eq!(x, inv_xor);

            eprintln!(
                "RqNtt::forward     (50k) avx512f: {:.2} ms ({:.1} ns/elt, {:.2}x vs scalar)",
                dt_fwd_a * 1e3,
                dt_fwd_a * 1e9 / n as f64,
                dt_fwd_s / dt_fwd_a
            );
            eprintln!(
                "RqNtt::forward_i16 (50k) avx512f: {:.2} ms ({:.1} ns/elt, {:.2}x vs scalar)",
                dt_i16_a * 1e3,
                dt_i16_a * 1e9 / n as f64,
                dt_i16_s / dt_i16_a
            );
            eprintln!(
                "RqNtt::inverse     (50k) avx512f: {:.2} ms ({:.1} ns/elt, {:.2}x vs scalar)",
                dt_inv_a * 1e3,
                dt_inv_a * 1e9 / n as f64,
                dt_inv_s / dt_inv_a
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rq_ntt_acc_simd_matches_scalar_random_extremes_and_flush() {
        let mut st = 0xACC0_51D0_9876_5432u64;

        // 1. Extremal single and multi-term stress crossing TILE=64 and IFMA_FLUSH_LIMIT=1024 twice.
        let extreme_vals = [
            0u64,
            1,
            P - 1,
            P - 2,
            HALF_P,
            HALF_P + 1,
            (1u64 << 52) - 1,
            1u64 << 52,
        ];
        for &val in &extreme_vals {
            let e = RqNtt([F(val); D]);
            let a_sl = vec![e; 2100];
            let b_sl = vec![RqNtt([F(P - 1); D]); 2100];

            let mut ref_acc = ScalarNttAcc::new();
            for (ai, bi) in a_sl.iter().zip(b_sl.iter()) {
                ref_acc.mac(ai, bi);
            }
            let expected = ref_acc.finish_ntt();

            let mut disp = RqNttAcc::new();
            disp.mac_slice(&a_sl, &b_sl);
            assert_eq!(disp.finish_ntt().0, expected.0, "dispatch mac_slice val={val}");

            let no512 = crate::simd::with_no_avx512_env(Some("1"), || {
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&a_sl, &b_sl);
                acc.finish_ntt()
            });
            assert_eq!(no512.0, expected.0, "no-avx512 mac_slice val={val}");

            if crate::simd::avx2_allowed() {
                let mut a2_single = Limb2NttAcc::new();
                for (ai, bi) in a_sl.iter().zip(b_sl.iter()) {
                    unsafe { mac_avx2(&mut a2_single, ai, bi) };
                }
                assert_eq!(a2_single.finish_ntt().0, expected.0, "avx2 mac val={val}");

                let mut a2_sl = Limb2NttAcc::new();
                unsafe { mac_slice_avx2(&mut a2_sl, &a_sl, &b_sl) };
                assert_eq!(a2_sl.finish_ntt().0, expected.0, "avx2 mac_slice val={val}");
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::avx512_allowed() {
                let mut a5_single = Limb2NttAcc::new();
                for (ai, bi) in a_sl.iter().zip(b_sl.iter()) {
                    unsafe { mac_avx512f(&mut a5_single, ai, bi) };
                }
                assert_eq!(a5_single.finish_ntt().0, expected.0, "avx512f mac val={val}");

                let mut a5_sl = Limb2NttAcc::new();
                unsafe { mac_slice_avx512f(&mut a5_sl, &a_sl, &b_sl) };
                assert_eq!(a5_sl.finish_ntt().0, expected.0, "avx512f mac_slice val={val}");
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                let mut ai_single = IfmaNttAcc::new();
                for (ai, bi) in a_sl.iter().zip(b_sl.iter()) {
                    unsafe { mac_ifma(&mut ai_single, ai, bi) };
                }
                assert_eq!(ai_single.finish_ntt().0, expected.0, "ifma mac val={val}");

                let mut ai_sl = IfmaNttAcc::new();
                unsafe { mac_slice_ifma(&mut ai_sl, &a_sl, &b_sl) };
                assert_eq!(ai_sl.finish_ntt().0, expected.0, "ifma mac_slice val={val}");
            }
        }

        // 2. Random inputs across varied lengths (0, odd/even, tile boundaries, flush boundaries)
        //    plus mixed `mac` + `mac_slice` usage.
        let max_len = 2100usize;
        let a_rand: Vec<RqNtt> = (0..max_len)
            .map(|_| RqNtt(std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))))
            .collect();
        let b_rand: Vec<RqNtt> = (0..max_len)
            .map(|_| RqNtt(std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))))
            .collect();

        for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 2100] {
            let a_sl = &a_rand[..len];
            let b_sl = &b_rand[..len];
            let mut ref_acc = ScalarNttAcc::new();
            for (ai, bi) in a_sl.iter().zip(b_sl.iter()) {
                ref_acc.mac(ai, bi);
            }
            let expected = ref_acc.finish_ntt();

            let mut disp = RqNttAcc::new();
            if len > 10 {
                for i in 0..5 {
                    disp.mac(&a_sl[i], &b_sl[i]);
                }
                disp.mac_slice(&a_sl[5..len - 3], &b_sl[5..len - 3]);
                for i in (len - 3)..len {
                    disp.mac(&a_sl[i], &b_sl[i]);
                }
            } else {
                disp.mac_slice(a_sl, b_sl);
            }
            assert_eq!(disp.finish_ntt().0, expected.0, "mixed dispatch len={len}");

            if crate::simd::avx2_allowed() {
                let mut acc = Limb2NttAcc::new();
                unsafe { mac_slice_avx2(&mut acc, a_sl, b_sl) };
                assert_eq!(acc.finish_ntt().0, expected.0, "avx2 rand len={len}");
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::avx512_allowed() {
                let mut acc = Limb2NttAcc::new();
                unsafe { mac_slice_avx512f(&mut acc, a_sl, b_sl) };
                assert_eq!(acc.finish_ntt().0, expected.0, "avx512f rand len={len}");
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                let mut acc = IfmaNttAcc::new();
                unsafe { mac_slice_ifma(&mut acc, a_sl, b_sl) };
                assert_eq!(acc.finish_ntt().0, expected.0, "ifma rand len={len}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a64_karatsuba_acc_matches_schoolbook() {
        let mut st = 0x1357_9BDF_0246_8ACEu64;
        // Random elements plus the extreme canonical values, which make every lazy operand sum
        // wrap and every channel carry.
        let mut a: Vec<RqNtt> = (0..300)
            .map(|_| RqNtt(std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))))
            .collect();
        let mut b: Vec<RqNtt> = (0..300)
            .map(|_| RqNtt(std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))))
            .collect();
        for &v in &[P - 1, P - 2, 0, 1, (P - 1) / 2, 0xFFFF_FFFF, 1u64 << 63] {
            for _ in 0..40 {
                a.push(RqNtt([F(v); D]));
                b.push(RqNtt([F(P - 1); D]));
                a.push(RqNtt(std::array::from_fn(|k| if k % 2 == 0 { F(v) } else { F(P - 1) })));
                b.push(RqNtt(std::array::from_fn(|k| if k % 3 == 0 { F(P - 1) } else { F(v) })));
            }
        }
        for &len in &[0usize, 1, 2, 17, 300, a.len()] {
            let mut reference = ScalarNttAcc::new();
            for (x, y) in a[..len].iter().zip(b[..len].iter()) {
                reference.mac(x, y);
            }
            let expected = reference.finish_ntt();
            {
                let mut acc = Kara9NttAcc::new();
                acc.mac_slice(&a[..len / 2], &b[..len / 2]);
                for (x, y) in a[len / 2..len].iter().zip(b[len / 2..len].iter()) {
                    acc.mac(x, y);
                }
                assert_eq!(acc.finish_ntt().0, expected.0, "len={len}");
            }
        }
        let reference_w192 = |w: &[u64; 3]| reduce_u192((w[0] as u128) | ((w[1] as u128) << 64), w[2]);
        let mut pairs: Vec<(u64, u64)> =
            vec![(u64::MAX, u64::MAX), (u64::MAX, 1), (0xFFFF_FFFF, u64::MAX), (0, u64::MAX), (P - 1, P - 1)];
        let mut words: Vec<[u64; 3]> = vec![
            [u64::MAX; 3],
            [u64::MAX, u64::MAX, (1 << 24) - 1],
            [u64::MAX, u64::MAX, 1 << 24],
            [0, 0, u64::MAX],
            [P - 1, P - 1, 0],
            [0; 3],
        ];
        for _ in 0..4000 {
            pairs.push((splitmix64(&mut st), splitmix64(&mut st)));
            let w2 = splitmix64(&mut st);
            words.push([splitmix64(&mut st), splitmix64(&mut st), w2]);
            words.push([splitmix64(&mut st), splitmix64(&mut st), w2 >> 44]);
            words.push([u64::MAX - (w2 & 0xFF), u64::MAX, w2 >> 40]);
        }
        for &(x, _) in &pairs {
            for t in SLOT_PSIS_TW.iter().chain(FWD_L3_TW.iter()) {
                let expect = (crate::field::mul_wide(x, t.w.0) % (P as u128)) as u64;
                assert_eq!(tw_mul(x, t), expect, "tw_mul {x}");
            }
        }
        for w in &words {
            assert_eq!(reduce_w192(w), reference_w192(w), "reduce_w192 {w:?}");
        }
    }

    #[test]
    fn small_witness_tiles_match_ntt_inner_products() {
        use super::crt2::{rows_times_small_witness_par, SmallWitnessTiles};
        let mut st = 0x5EED_0123_4567_89ABu64;
        // (chunks, chunk width, witness length, coefficient bound): full and short last chunks,
        // an empty chunk, widths around the tile size, and bounds that force a flush after every
        // tile, after a few tiles, or never.
        let cases: [(usize, usize, usize, i16); 6] = [
            (3, 37, 111, 255),
            (3, 37, 100, 1024),
            (4, 16, 40, 4095),
            (2, 300, 600, 9000),
            (5, 7, 30, 1),
            (2, 1200, 2400, 600),
        ];
        for &(r, m, n, bound) in &cases {
            let y: Vec<[i16; D]> = (0..n)
                .map(|col| {
                    std::array::from_fn(|k| {
                        let v = (splitmix64(&mut st) % (2 * bound as u64 + 1)) as i64 - bound as i64;
                        // A few extreme columns exercise the exactness bound.
                        if col % 11 == 0 {
                            if k % 2 == 0 { bound } else { -bound }
                        } else {
                            v as i16
                        }
                    })
                })
                .collect();
            let n_rows = 5usize;
            let rows: Vec<Vec<Rq>> = (0..n_rows)
                .map(|a| {
                    (0..m)
                        .map(|c| {
                            Rq(std::array::from_fn(|k| match (a + c + k) % 7 {
                                0 => F(P - 1),
                                1 => F((P - 1) / 2),
                                2 => F(P.div_ceil(2)),
                                _ => F::from_u64(splitmix64(&mut st)),
                            }))
                        })
                        .collect()
                })
                .collect();
            let mut expected = vec![Rq::zero(); r * n_rows];
            for i in 0..r {
                let lo = (i * m).min(n);
                let len = (n - lo).min(m);
                for a in 0..n_rows {
                    let mut acc = ScalarNttAcc::new();
                    for c in 0..len {
                        acc.mac(&RqNtt::forward(&rows[a][c]), &RqNtt::forward_i16(&y[lo + c]));
                    }
                    expected[i * n_rows + a] = acc.finish_ntt().inverse();
                }
            }
            for threads in [1usize, 3] {
                let tiles = SmallWitnessTiles::build_par(&y, r, m, threads).expect("within the bound");
                assert_eq!((tiles.chunks(), tiles.chunk_width()), (r, m));
                let got = rows_times_small_witness_par(n_rows, &tiles, |a, c| rows[a][c], threads);
                assert_eq!(got.len(), expected.len());
                for (idx, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(g.0, e.0, "r={r} m={m} n={n} bound={bound} threads={threads} idx={idx}");
                }
            }
        }
        // Coefficients too large for one exact tile are rejected.
        let big = vec![[30_000i16; D]; 16];
        assert!(SmallWitnessTiles::build_par(&big, 1, 16, 1).is_none());
        assert!(SmallWitnessTiles::build_par(&big, 1, 8, 1).is_none());
    }

    #[test]
    #[ignore]
    fn bench_rqnttacc_local() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut st = 0xA55A_5AA5_1122_3344u64;
        let len = 4096usize;
        let reps = 20usize;
        let total = len * reps;
        let a: Vec<RqNtt> = (0..len)
            .map(|_| RqNtt(std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))))
            .collect();
        let b: Vec<RqNtt> = (0..len)
            .map(|_| RqNtt(std::array::from_fn(|_| F::from_u64(splitmix64(&mut st)))))
            .collect();

        let t0 = Instant::now();
        let mut ref_res = RqNtt::zero();
        for _ in 0..reps {
            let mut acc = ScalarNttAcc::new();
            for i in 0..len {
                acc.mac(&a[i], &b[i]);
            }
            ref_res = acc.finish_ntt();
        }
        let dt_s = t0.elapsed().as_secs_f64();
        black_box(ref_res);
        eprintln!(
            "RqNttAcc (20x4096) scalar       : {:.2} ms ({:.1} ns/mac)",
            dt_s * 1e3,
            dt_s * 1e9 / total as f64
        );

        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            let t0 = Instant::now();
            let mut res = RqNtt::zero();
            for _ in 0..reps {
                let mut acc = Limb2NttAcc::new();
                for i in 0..len {
                    unsafe { mac_avx2(&mut acc, &a[i], &b[i]) };
                }
                res = acc.finish_ntt();
            }
            let dt_m = t0.elapsed().as_secs_f64();
            assert_eq!(res.0, ref_res.0);

            let t0 = Instant::now();
            let mut res2 = RqNtt::zero();
            for _ in 0..reps {
                let mut acc = Limb2NttAcc::new();
                unsafe { mac_slice_avx2(&mut acc, &a, &b) };
                res2 = acc.finish_ntt();
            }
            let dt_sl = t0.elapsed().as_secs_f64();
            assert_eq!(res2.0, ref_res.0);

            eprintln!(
                "RqNttAcc (20x4096) avx2 mac     : {:.2} ms ({:.1} ns/mac, {:.2}x vs scalar)",
                dt_m * 1e3,
                dt_m * 1e9 / total as f64,
                dt_s / dt_m
            );
            eprintln!(
                "RqNttAcc (20x4096) avx2 slice   : {:.2} ms ({:.1} ns/mac, {:.2}x vs scalar)",
                dt_sl * 1e3,
                dt_sl * 1e9 / total as f64,
                dt_s / dt_sl
            );
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::avx512_allowed() {
            let t0 = Instant::now();
            let mut res = RqNtt::zero();
            for _ in 0..reps {
                let mut acc = Limb2NttAcc::new();
                for i in 0..len {
                    unsafe { mac_avx512f(&mut acc, &a[i], &b[i]) };
                }
                res = acc.finish_ntt();
            }
            let dt_m = t0.elapsed().as_secs_f64();
            assert_eq!(res.0, ref_res.0);

            let t0 = Instant::now();
            let mut res2 = RqNtt::zero();
            for _ in 0..reps {
                let mut acc = Limb2NttAcc::new();
                unsafe { mac_slice_avx512f(&mut acc, &a, &b) };
                res2 = acc.finish_ntt();
            }
            let dt_sl = t0.elapsed().as_secs_f64();
            assert_eq!(res2.0, ref_res.0);

            eprintln!(
                "RqNttAcc (20x4096) avx512f mac  : {:.2} ms ({:.1} ns/mac, {:.2}x vs scalar)",
                dt_m * 1e3,
                dt_m * 1e9 / total as f64,
                dt_s / dt_m
            );
            eprintln!(
                "RqNttAcc (20x4096) avx512f slice: {:.2} ms ({:.1} ns/mac, {:.2}x vs scalar)",
                dt_sl * 1e3,
                dt_sl * 1e9 / total as f64,
                dt_s / dt_sl
            );
        }

        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            let t0 = Instant::now();
            let mut res = RqNtt::zero();
            for _ in 0..reps {
                let mut acc = IfmaNttAcc::new();
                for i in 0..len {
                    unsafe { mac_ifma(&mut acc, &a[i], &b[i]) };
                }
                res = acc.finish_ntt();
            }
            let dt_m = t0.elapsed().as_secs_f64();
            assert_eq!(res.0, ref_res.0);

            let t0 = Instant::now();
            let mut res2 = RqNtt::zero();
            for _ in 0..reps {
                let mut acc = IfmaNttAcc::new();
                unsafe { mac_slice_ifma(&mut acc, &a, &b) };
                res2 = acc.finish_ntt();
            }
            let dt_sl = t0.elapsed().as_secs_f64();
            assert_eq!(res2.0, ref_res.0);

            eprintln!(
                "RqNttAcc (20x4096) ifma mac     : {:.2} ms ({:.1} ns/mac, {:.2}x vs scalar)",
                dt_m * 1e3,
                dt_m * 1e9 / total as f64,
                dt_s / dt_m
            );
            eprintln!(
                "RqNttAcc (20x4096) ifma slice   : {:.2} ms ({:.1} ns/mac, {:.2}x vs scalar)",
                dt_sl * 1e3,
                dt_sl * 1e9 / total as f64,
                dt_s / dt_sl
            );
        }
    }

    #[test]
    fn forward_slice_par_uninit_matches_legacy_exact() {
        let mut st = 0x51a7_9c03_1122_3344u64;
        for &n in &[0usize, 1, 7, 127, 128, 129, 513] {
            let y_i16: Vec<[i16; D]> = (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (st >> 48) as i16
                    })
                })
                .collect();
            let v_rq: Vec<Rq> = (0..n).map(|_| random_rq(&mut st)).collect();
            for &th in &[1usize, 4] {
                let got_i16 = forward_i16_slice_par(&y_i16, th);
                assert_eq!(got_i16.len(), n);
                for (i, s) in y_i16.iter().enumerate() {
                    assert_eq!(got_i16[i].0, RqNtt::forward_i16(s).0, "i16 mismatch n={n} th={th} i={i}");
                }
                let got_rq = forward_rq_slice_par(&v_rq, th);
                assert_eq!(got_rq.len(), n);
                for (i, a) in v_rq.iter().enumerate() {
                    assert_eq!(got_rq[i].0, RqNtt::forward(a).0, "rq mismatch n={n} th={th} i={i}");
                }
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", zkd_slow_mul64))]
    #[test]
    fn rq_ntt_neon_matches_scalar() {
        let mut st = 0xAA64_0001_55AA_99CCu64;
        for case in 0..32 {
            let rq = if case == 0 {
                Rq([F(P - 1); D])
            } else if case == 1 {
                Rq([F::ZERO; D])
            } else {
                random_rq(&mut st)
            };
            let ntt_sc = RqNtt::forward_scalar(&rq);
            let ntt_ne = unsafe { forward_neon(&rq) };
            assert_eq!(ntt_ne.0, ntt_sc.0, "forward_neon case {case}");

            let inv_sc = ntt_sc.inverse_scalar();
            let inv_ne = unsafe { inverse_neon(&ntt_sc) };
            assert_eq!(inv_ne.0, inv_sc.0, "inverse_neon case {case}");

            let px: [u8; D] = core::array::from_fn(|k| match case {
                0 => 255,
                1 => 0,
                _ => {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (st >> 56) as u8 ^ (k as u8)
                }
            });
            let u8_sc = RqNtt::forward_u8_scalar(&px);
            let u8_ne = unsafe { forward_u8_neon(&px) };
            assert_eq!(u8_ne.0, u8_sc.0, "forward_u8_neon case {case}");

            let s16: [i16; D] = core::array::from_fn(|_| match case {
                0 => i16::MIN,
                1 => i16::MAX,
                _ => {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (st >> 48) as i16
                }
            });
            let i16_sc = RqNtt::forward_i16_scalar(&s16);
            let i16_ne = unsafe { forward_i16_neon(&s16) };
            assert_eq!(i16_ne.0, i16_sc.0, "forward_i16_neon case {case}");

            let sc_f = F(if case == 0 { P - 1 } else { st % P });
            assert_eq!(
                unsafe { scale_neon(&ntt_sc, sc_f) }.0,
                ntt_sc.scale_scalar(sc_f).0,
                "scale_neon case {case}"
            );
        }
    }
}

#[cfg(test)]
mod selftest_tests {
    #[test]
    fn ntt_mac_selftest_passes() {
        for seed in [1u64, 7, 12345] {
            assert!(super::ntt_mac_selftest(seed, 300));
        }
    }
}
