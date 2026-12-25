//! Almost-Goldilocks field: p = 2^64 - 2^32 - 31.
//!
//! Self-contained (no external crates) so the artifact builds offline. The reduction
//! folds powers of 2^64 using their residue modulo P and is checked against a u128 reference.

pub const P: u64 = 0xFFFF_FFFE_FFFF_FFE1; // 2^64 - 2^32 - 31
const EPSILON: u64 = (1u64 << 32) + 31; // 2^64 mod P

/// A field element stored in canonical form in [0, P).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct F(pub u64);

#[inline(always)]
fn canon(x: u64) -> u64 {
    if x >= P {
        x - P
    } else {
        x
    }
}

/// Reduce any 128-bit integer modulo P.
///
/// On AArch64, folds `2^64 ≡ EPSILON = 2^32 + 31 (mod P)` using shifts and adds only so reduction
/// avoids the single integer multiplier pipe on Neoverse-N1 and Cortex-A35. On other targets
/// (x86_64 with 1-cycle pipelined `mul`/`mulx`), the direct 3-fold `u128` form is faster and
/// avoids deep `overflowing_add`/`overflowing_sub` carry chains in LLVM's Zen 4/5 SelectionDAG.
#[inline(always)]
fn reduce128(x: u128) -> u64 {
    // WebAssembly has no 64 x 64 -> 128 multiply (a `u128` product is a library call), so it
    // takes the multiplication-free folding as well.
    #[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
    {
        let lo = x as u64;
        let hi = (x >> 64) as u64;
        // Exact 97-bit product hi * (2^32 + 31):
        //   hi * 2^32 = (hi << 32) + (hi >> 32) * 2^64
        //   hi * 31   = (hi << 5) - hi + (hi >> 59 - borrow) * 2^64
        let (s1, c1) = lo.overflowing_add(hi << 32);
        let (p31_lo, b) = (hi << 5).overflowing_sub(hi);
        let p31_hi = (hi >> 59) - (b as u64);
        let (s2, c2) = s1.overflowing_add(p31_lo);
        let t_hi = (hi >> 32) + p31_hi + (c1 as u64) + (c2 as u64); // <= 2^32 + 31
        // Fold t_hi * 2^64 ≡ t_hi * (2^32 + 31) (mod P); 31 * t_hi < 2^37 fits in u64.
        let (s3, c3) = s2.overflowing_add(t_hi << 32);
        let (s4, c4) = s3.overflowing_add((t_hi << 5) - t_hi);
        let f_hi = (t_hi >> 32) + (c3 as u64) + (c4 as u64); // <= 3
        let (r, c5) = s4.overflowing_add((f_hi << 32) + (f_hi << 5) - f_hi);
        canon(if c5 { r + EPSILON } else { r })
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "wasm32")))]
    {
        let t = (x as u64 as u128) + (x >> 64) * (EPSILON as u128);
        let t = (t as u64 as u128) + (t >> 64) * (EPSILON as u128);
        let (lo, carry) = (t as u64).overflowing_add((t >> 64) as u64 * EPSILON);
        // The second fold's high limb is at most 2; a carry leaves lo below 2*EPSILON.
        canon(if carry { lo + EPSILON } else { lo })
    }
}

/// Full product `a * b` as `u128`. On WebAssembly it is formed from four `32 x 32 -> 64`
/// products (native `i64.mul`) instead of the generic 128-bit multiplication routine.
#[inline(always)]
pub const fn mul_wide(a: u64, b: u64) -> u128 {
    #[cfg(target_arch = "wasm32")]
    {
        mul_wide_limbs(a, b)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        (a as u128) * (b as u128)
    }
}

/// Schoolbook `64 x 64 -> 128` product from `32`-bit limbs.
#[inline(always)]
#[cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]
const fn mul_wide_limbs(a: u64, b: u64) -> u128 {
    const M: u64 = 0xffff_ffff;
    let (a0, a1, b0, b1) = (a & M, a >> 32, b & M, b >> 32);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 32) + (p01 & M) + (p10 & M);
    let lo = (p00 & M) | (mid << 32);
    let hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    ((hi as u128) << 64) | lo as u128
}

/// Public wrapper for the 128-bit reduction (used by the lazy ring MAC).
#[inline(always)]
pub fn reduce128_pub(x: u128) -> u64 {
    reduce128(x)
}

impl F {
    pub const ZERO: F = F(0);
    pub const ONE: F = F(1);

    #[inline(always)]
    pub fn from_u64(x: u64) -> F {
        F(x % P)
    }

    #[inline(always)]
    pub fn add(self, o: F) -> F {
        let (s, c) = self.0.overflowing_add(o.0);
        // s + c*2^64 ; 2^64 ≡ EPSILON (mod P)
        let s = if c { s.wrapping_add(EPSILON) } else { s };
        F(canon(s))
    }

    #[inline(always)]
    pub fn sub(self, o: F) -> F {
        let (d, b) = self.0.overflowing_sub(o.0);
        let d = if b { d.wrapping_sub(EPSILON) } else { d };
        F(canon(d))
    }

    #[inline(always)]
    pub fn mul(self, o: F) -> F {
        #[cfg(target_arch = "aarch64")]
        {
            // Keep 64x64->128 multiply + zero-MUL shift-add reduction strictly in scalar GP
            // registers so LLVM's SLP vectorizer cannot emit GPR<->NEON fmov ping-pong in NTT
            // butterfly loops (which stalls Cortex-A35's in-order pipeline and bloats N1 insns).
            let r: u64;
            let eps: u64 = EPSILON;
            // SAFETY: pure arithmetic on GP registers, no memory access.
            unsafe {
                core::arch::asm!(
                    "mul   {lo}, {a}, {b}",
                    "umulh {hi}, {a}, {b}",
                    "lsl   {t0}, {hi}, #32",
                    "adds  {lo}, {lo}, {t0}",
                    "lsr   {thi}, {hi}, #32",
                    "adc   {thi}, {thi}, xzr",
                    "lsl   {t1}, {hi}, #5",
                    "subs  {t1}, {t1}, {hi}",
                    "lsr   {t2}, {hi}, #59",
                    "sbc   {t2}, {t2}, xzr",
                    "adds  {lo}, {lo}, {t1}",
                    "adc   {thi}, {thi}, {t2}",
                    "lsl   {t0}, {thi}, #32",
                    "adds  {lo}, {lo}, {t0}",
                    "lsr   {fhi}, {thi}, #32",
                    "adc   {fhi}, {fhi}, xzr",
                    "lsl   {t1}, {thi}, #5",
                    "sub   {t1}, {t1}, {thi}",
                    "adds  {lo}, {lo}, {t1}",
                    "adc   {fhi}, {fhi}, xzr",
                    "lsl   {t0}, {fhi}, #5",
                    "sub   {t0}, {t0}, {fhi}",
                    "add   {t0}, {t0}, {fhi}, lsl #32",
                    "adds  {lo}, {lo}, {t0}",
                    "add   {t2}, {lo}, {eps}",
                    "csel  {lo}, {t2}, {lo}, cs",
                    "adds  {t2}, {lo}, {eps}",
                    "csel  {out}, {t2}, {lo}, cs",
                    a = in(reg) self.0,
                    b = in(reg) o.0,
                    eps = in(reg) eps,
                    lo = out(reg) _,
                    hi = out(reg) _,
                    thi = out(reg) _,
                    fhi = out(reg) _,
                    t0 = out(reg) _,
                    t1 = out(reg) _,
                    t2 = out(reg) _,
                    out = lateout(reg) r,
                    options(pure, nomem, nostack),
                );
            }
            F(r)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            F(reduce128(crate::field::mul_wide(self.0, o.0)))
        }
    }

    /// Multiply by a small (e.g. 8-bit pixel) scalar without a full 128-bit multiply when it fits.
    #[inline(always)]
    pub fn mul_small(self, s: u64) -> F {
        F(reduce128(crate::field::mul_wide(self.0, s)))
    }

    pub fn pow(self, mut e: u64) -> F {
        let mut base = self;
        let mut acc = F::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.mul(base);
            e >>= 1;
        }
        acc
    }

    /// Inverse via Fermat: a^(p-2).
    pub fn inv(self) -> F {
        assert!(self.0 != 0, "inverse of zero");
        self.pow(P - 2)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wide_product_from_limbs() {
        let mut x = 0x0123_4567_89ab_cdefu64;
        for _ in 0..10_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let y = x.rotate_left(23) ^ 0x5555_5555_5555_5555;
            assert_eq!(mul_wide_limbs(x, y), (x as u128) * (y as u128));
        }
        for (a, b) in [(u64::MAX, u64::MAX), (0, u64::MAX), (1 << 32, 1 << 32), (u64::MAX, 1)] {
            assert_eq!(mul_wide_limbs(a, b), (a as u128) * (b as u128));
        }
    }

    use super::*;

    fn ref_mul(a: u64, b: u64) -> u64 {
        (((a as u128) * (b as u128)) % (P as u128)) as u64
    }
    fn ref_add(a: u64, b: u64) -> u64 {
        (((a as u128) + (b as u128)) % (P as u128)) as u64
    }

    #[test]
    fn field_arithmetic_identities() {
        let samples = [0u64, 1, 2, P - 1, P - 2, 1 << 32, EPSILON, 0x1234_5678_9abc_def0];
        for &a in &samples {
            for &b in &samples {
                let (a, b) = (a % P, b % P);
                assert_eq!(F(a).mul(F(b)).0, ref_mul(a, b), "mul {a} {b}");
                assert_eq!(F(a).add(F(b)).0, ref_add(a, b), "add {a} {b}");
            }
        }
        let mut x = F::from_u64(123456789);
        let y = F::from_u64(0xdead_beef_cafe);
        assert_eq!(x.add(y).sub(y), x);
        x = F(P - 1);
        assert_eq!(x.add(F::ONE), F::ZERO);
        for a in [1u64, 2, 3, 1234567, P - 1] {
            let f = F(a);
            assert_eq!(f.mul(f.inv()), F::ONE, "inv {a}");
        }
    }

    // deterministic pseudo-random stress test
    #[test]
    fn stress_mul() {
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..10_000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = s % P;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = s % P;
            assert_eq!(F(a).mul(F(b)).0, ref_mul(a, b));
            assert_eq!(F(a).add(F(b)).0, ref_add(a, b));
            assert_eq!(F(a).sub(F(b)).0, ((a as u128 + P as u128 - b as u128) % P as u128) as u64);
            let x = ((a as u128) << 64) | b as u128;
            assert_eq!(reduce128_pub(x), (x % P as u128) as u64);
        }
        for x in [0, P as u128, u64::MAX as u128, 1u128 << 64, u128::MAX, u128::MAX - 1] {
            assert_eq!(reduce128_pub(x), (x % P as u128) as u64);
        }
        // Verify F::mul produces canonical results even when the left input is in [P, 2^64).
        for a in [P, P + 1, P + 31, u64::MAX - 1, u64::MAX] {
            for b in [0u64, 1, 2, P - 1, 0x1234_5678_9abc_def0 % P] {
                assert_eq!(F(a).mul(F(b)).0, ref_mul(a % P, b));
            }
        }
    }
}
