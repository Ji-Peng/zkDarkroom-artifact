//! Single-pass 2-pair ILP and AArch64 NEON segment kernels for bit-packed cubic `SC2`.
//!
//! - Cross-platform 2-pair ILP kernels (`r4_seg_ilp`, `r5_seg_ilp`, `r6_seg_ilp`, `r7_seg_ilp`)
//!   replace Round 4's multi-pass L2 bucket scatter with single-pass L1D-resident evaluation and
//!   expose two independent `ExtProdAcc` chains per iteration for dual-multiplier cores.
//! - AArch64 NEON kernels (`r0_seg_neon`..`r7_seg_neon`) accumulate bucket rounds `R0..R3` and
//!   linear nibble buckets in 32-bit-split `[uint64x2_t; 4]` registers via `vaddw_u32` (reduced
//!   in pure NEON via `reduce_lh_u64x2`), square two `F_{q^4}` lanes at a time in 27 `umull`
//!   instructions (`fq4x2_square`), and share the Karatsuba-9 split of `er` / `et` across
//!   `(L0, L1)` and `(Q0, Q1, D2)`.

use crate::fext::{ExtProdAcc, Fq4, Fq4Acc};

/// AArch64 kernel selection for bit-packed cubic `SC2`.
///
/// Selects `Neon` on iterative-multiplier cores (`cfg(zkd_slow_mul64)`) and `Ilp` otherwise.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum A64Sc2DenseMode {
    #[cfg(test)]
    Old,
    Ilp,
    Neon,
}

#[cfg(all(target_arch = "aarch64", test))]
thread_local! {
    static TEST_A64_SC2_DENSE_MODE: std::cell::Cell<Option<A64Sc2DenseMode>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(target_arch = "aarch64", test))]
pub(crate) fn with_a64_sc2_dense_mode<R>(mode: A64Sc2DenseMode, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<A64Sc2DenseMode>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_A64_SC2_DENSE_MODE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_A64_SC2_DENSE_MODE.with(|c| c.replace(Some(mode)));
    let _g = Guard(prev);
    f()
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn a64_sc2_dense_mode() -> A64Sc2DenseMode {
    #[cfg(test)]
    if let Some(m) = TEST_A64_SC2_DENSE_MODE.with(|c| c.get()) {
        return m;
    }
    if cfg!(zkd_slow_mul64) {
        A64Sc2DenseMode::Neon
    } else {
        A64Sc2DenseMode::Ilp
    }
}

// ============================================================================
// Cross-platform 2-pair ILP single-pass kernels (R4, R5, R6, R7+)
// ============================================================================

/// Single-pass 2-pair interleaved Round-4 segment evaluator.
///
/// Uses L1D-resident nibble buckets (`4 KiB`) for `L0` on segments of `>= 512` pairs and two
/// independent `P` accumulator chains for `Q0, D2` (`L1, Q1` derived; 16 KiB byte LUTs `lut_lo`, `lut_hi`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn r4_seg_ilp<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    lut_lo: &[Fq4; 256],
    lut_hi: &[Fq4; 256],
    w_nib: &[[Fq4; 16]; 4],
) -> (Fq4, Fq4, Fq4) {
    let use_nib = seg_end - j_start >= 512;
    let mut br0 = [[Fq4Acc::ZERO; 16]; 4];
    let (mut l0a, mut l0b) = (P::default(), P::default());
    let (mut q0a, mut q0b) = (P::default(), P::default());
    let (mut d2a, mut d2b) = (P::default(), P::default());

    let add_nib = |br: &mut [[Fq4Acc; 16]; 4], h: usize, er: Fq4| {
        let n0 = h & 0xf;
        let n1 = (h >> 4) & 0xf;
        let n2 = (h >> 8) & 0xf;
        let n3 = h >> 12;
        if n0 != 0 {
            br[0][n0].add_ext(er);
        }
        if n1 != 0 {
            br[1][n1].add_ext(er);
        }
        if n2 != 0 {
            br[2][n2].add_ext(er);
        }
        if n3 != 0 {
            br[3][n3].add_ext(er);
        }
    };
    let dec16 = |h: usize| -> Fq4 {
        if h == 0 {
            Fq4::ZERO
        } else {
            lut_lo[h & 0xff].add(lut_hi[h >> 8])
        }
    };

    let mut j = j_start;
    if (j & 1) != 0 && j < seg_end {
        let pair = ((plane[j >> 1] >> 32) & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let er_l = rho_lo[lo_idx];
            let et_l = tau_lo[lo_idx];
            let b0 = dec16(h0);
            let b1 = dec16(h1);
            if h0 != 0 {
                if use_nib {
                    add_nib(&mut br0, h0, er_l);
                } else {
                    l0a.mac(er_l, b0);
                }
                if h0 != 0xffff {
                    q0a.mac(et_l, b0.square().sub(b0));
                }
            }
            if h0 != h1 {
                let d = b1.sub(b0);
                d2a.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    while j + 2 <= seg_end {
        let w = plane[j >> 1];
        if w != 0 {
            let p_a = w as u32;
            let p_b = (w >> 32) as u32;
            let lo_base = j & mask;
            if p_a != 0 {
                let h0 = (p_a & 0xffff) as usize;
                let h1 = (p_a >> 16) as usize;
                let er_a = rho_lo[lo_base];
                let et_a = tau_lo[lo_base];
                let b0 = dec16(h0);
                let b1 = dec16(h1);
                if h0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, h0, er_a);
                    } else {
                        l0a.mac(er_a, b0);
                    }
                    if h0 != 0xffff {
                        q0a.mac(et_a, b0.square().sub(b0));
                    }
                }
                if h0 != h1 {
                    let d = b1.sub(b0);
                    d2a.mac(et_a, d.square());
                }
            }
            if p_b != 0 {
                let h0 = (p_b & 0xffff) as usize;
                let h1 = (p_b >> 16) as usize;
                let er_b = rho_lo[lo_base + 1];
                let et_b = tau_lo[lo_base + 1];
                let b0 = dec16(h0);
                let b1 = dec16(h1);
                if h0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, h0, er_b);
                    } else {
                        l0b.mac(er_b, b0);
                    }
                    if h0 != 0xffff {
                        q0b.mac(et_b, b0.square().sub(b0));
                    }
                }
                if h0 != h1 {
                    let d = b1.sub(b0);
                    d2b.mac(et_b, d.square());
                }
            }
        }
        j += 2;
    }

    if j < seg_end {
        let pair = (plane[j >> 1] & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let er_l = rho_lo[lo_idx];
            let et_l = tau_lo[lo_idx];
            let b0 = dec16(h0);
            let b1 = dec16(h1);
            if h0 != 0 {
                if use_nib {
                    add_nib(&mut br0, h0, er_l);
                } else {
                    l0a.mac(er_l, b0);
                }
                if h0 != 0xffff {
                    q0a.mac(et_l, b0.square().sub(b0));
                }
            }
            if h0 != h1 {
                let d = b1.sub(b0);
                d2a.mac(et_l, d.square());
            }
        }
    }

    let seg_l0 = if use_nib {
        let mut s0 = P::default();
        for p in 0..4 {
            for n in 1..16 {
                if !br0[p][n].is_zero() {
                    s0.mac(w_nib[p][n], br0[p][n].reduce());
                }
            }
        }
        s0.reduce()
    } else {
        l0a.reduce().add(l0b.reduce())
    };

    (
        seg_l0,
        q0a.reduce().add(q0b.reduce()),
        d2a.reduce().add(d2b.reduce()),
    )
}

/// Single-pass 2-pair interleaved Round-5 segment evaluator returning `(l0, q0, d2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn r5_seg_ilp<P: ExtProdAcc<Fq4>>(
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
    let use_nib = seg_end - j_start >= 512;
    let mut br0 = [[Fq4Acc::ZERO; 16]; 8];
    let (mut l0a, mut l0b) = (P::default(), P::default());
    let (mut q0a, mut q0b) = (P::default(), P::default());
    let (mut d2a, mut d2b) = (P::default(), P::default());

    let dec32 = |u: u32| -> Fq4 {
        if u == 0 {
            Fq4::ZERO
        } else {
            l0r[(u & 0xff) as usize]
                .add(l1r[((u >> 8) & 0xff) as usize])
                .add(l2r[((u >> 16) & 0xff) as usize])
                .add(l3r[(u >> 24) as usize])
        }
    };
    let add_nib = |br: &mut [[Fq4Acc; 16]; 8], mut t: u32, er: Fq4| {
        for slot in br.iter_mut() {
            let n = (t & 0xf) as usize;
            t >>= 4;
            if n != 0 {
                slot[n].add_ext(er);
            }
        }
    };

    let mut j = j_start;
    while j + 2 <= seg_end {
        let wa = plane[j];
        let wb = plane[j + 1];
        if (wa | wb) != 0 {
            let lo_base = j & mask;
            if wa != 0 {
                let (u0, u1) = (wa as u32, (wa >> 32) as u32);
                let er = rho_lo[lo_base];
                let et = tau_lo[lo_base];
                let b0 = dec32(u0);
                let b1 = dec32(u1);
                if u0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, u0, er);
                    } else {
                        l0a.mac(er, b0);
                    }
                    if u0 != u32::MAX {
                        q0a.mac(et, b0.square().sub(b0));
                    }
                }
                if u0 != u1 {
                    let d = b1.sub(b0);
                    d2a.mac(et, d.square());
                }
            }
            if wb != 0 {
                let (u0, u1) = (wb as u32, (wb >> 32) as u32);
                let er = rho_lo[(j + 1) & mask];
                let et = tau_lo[(j + 1) & mask];
                let b0 = dec32(u0);
                let b1 = dec32(u1);
                if u0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, u0, er);
                    } else {
                        l0b.mac(er, b0);
                    }
                    if u0 != u32::MAX {
                        q0b.mac(et, b0.square().sub(b0));
                    }
                }
                if u0 != u1 {
                    let d = b1.sub(b0);
                    d2b.mac(et, d.square());
                }
            }
        }
        j += 2;
    }

    if j < seg_end {
        let w = plane[j];
        if w != 0 {
            let (u0, u1) = (w as u32, (w >> 32) as u32);
            let lo_idx = j & mask;
            let er = rho_lo[lo_idx];
            let et = tau_lo[lo_idx];
            let b0 = dec32(u0);
            let b1 = dec32(u1);
            if u0 != 0 {
                if use_nib {
                    add_nib(&mut br0, u0, er);
                } else {
                    l0a.mac(er, b0);
                }
                if u0 != u32::MAX {
                    q0a.mac(et, b0.square().sub(b0));
                }
            }
            if u0 != u1 {
                let d = b1.sub(b0);
                d2a.mac(et, d.square());
            }
        }
    }

    let seg_l0 = if use_nib {
        let mut s0 = P::default();
        for k in 0..8 {
            for n in 1..16 {
                if !br0[k][n].is_zero() {
                    s0.mac(nib5[k][n], br0[k][n].reduce());
                }
            }
        }
        s0.reduce()
    } else {
        l0a.reduce().add(l0b.reduce())
    };

    (
        seg_l0,
        q0a.reduce().add(q0b.reduce()),
        d2a.reduce().add(d2b.reduce()),
    )
}

/// 2-pair interleaved Round-6 switchover evaluator returning `(l0, q0, d2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn r6_seg_ilp<P: ExtProdAcc<Fq4>>(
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
    let (mut l0a, mut l0b) = (P::default(), P::default());
    let (mut q0a, mut q0b) = (P::default(), P::default());
    let (mut d2a, mut d2b) = (P::default(), P::default());

    let dec64 = |w: u64| -> Fq4 {
        if w == 0 {
            Fq4::ZERO
        } else {
            lut6[0][(w & 0xff) as usize]
                .add(lut6[1][((w >> 8) & 0xff) as usize])
                .add(lut6[2][((w >> 16) & 0xff) as usize])
                .add(lut6[3][((w >> 24) & 0xff) as usize])
                .add(lut6[4][((w >> 32) & 0xff) as usize])
                .add(lut6[5][((w >> 40) & 0xff) as usize])
                .add(lut6[6][((w >> 48) & 0xff) as usize])
                .add(lut6[7][(w >> 56) as usize])
        }
    };

    let mut j = j_start;
    while j + 2 <= seg_end && 2 * (j - j_lo) + 4 <= sl_len {
        let off = 2 * (j - j_lo);
        let i0 = 2 * j;
        let b0a = dec64(src[i0]);
        let b1a = dec64(src[i0 + 1]);
        let b0b = dec64(src[i0 + 2]);
        let b1b = dec64(src[i0 + 3]);
        dst_sl[off].write(b0a);
        dst_sl[off + 1].write(b1a);
        dst_sl[off + 2].write(b0b);
        dst_sl[off + 3].write(b1b);

        if !(b0a.is_zero() && b1a.is_zero()) {
            let la = j & mask;
            let (er, et) = (rho_lo[la], tau_lo[la]);
            if !b0a.is_zero() {
                l0a.mac(er, b0a);
                q0a.mac(et, b0a.square().sub(b0a));
            }
            let d = b1a.sub(b0a);
            if !d.is_zero() {
                d2a.mac(et, d.square());
            }
        }
        if !(b0b.is_zero() && b1b.is_zero()) {
            let lb = (j + 1) & mask;
            let (er, et) = (rho_lo[lb], tau_lo[lb]);
            if !b0b.is_zero() {
                l0b.mac(er, b0b);
                q0b.mac(et, b0b.square().sub(b0b));
            }
            let d = b1b.sub(b0b);
            if !d.is_zero() {
                d2b.mac(et, d.square());
            }
        }
        j += 2;
    }

    while j < seg_end {
        let off = 2 * (j - j_lo);
        let i0 = 2 * j;
        let b0 = dec64(src[i0]);
        dst_sl[off].write(b0);
        let b1 = if off + 1 < sl_len {
            let v = dec64(src[i0 + 1]);
            dst_sl[off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };
        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let (er, et) = (rho_lo[lo_idx], tau_lo[lo_idx]);
            if !b0.is_zero() {
                l0a.mac(er, b0);
                q0a.mac(et, b0.square().sub(b0));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                d2a.mac(et, d.square());
            }
        }
        j += 1;
    }

    (
        l0a.reduce().add(l0b.reduce()),
        q0a.reduce().add(q0b.reduce()),
        d2a.reduce().add(d2b.reduce()),
    )
}

/// 2-pair interleaved Round-7+ fused fold-and-evaluate kernel returning `(l0, q0, d2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn r7_seg_ilp<P: ExtProdAcc<Fq4>>(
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
    let (mut l0a, mut l0b) = (P::default(), P::default());
    let (mut q0a, mut q0b) = (P::default(), P::default());
    let (mut d2a, mut d2b) = (P::default(), P::default());

    let mut j = j_start;
    while j + 2 <= seg_end && 2 * (j - j_lo) + 4 <= sl_len && 4 * j + 8 <= active_len {
        let off = 2 * (j - j_lo);
        let s = 4 * j;
        let (a0, a1) = (src[s], src[s + 1]);
        let (a2, a3) = (src[s + 2], src[s + 3]);
        let (a4, a5) = (src[s + 4], src[s + 5]);
        let (a6, a7) = (src[s + 6], src[s + 7]);

        let b0a = if a0.is_zero() && a1.is_zero() { Fq4::ZERO } else { a0.add(r.mul(a1.sub(a0))) };
        let b1a = if a2.is_zero() && a3.is_zero() { Fq4::ZERO } else { a2.add(r.mul(a3.sub(a2))) };
        let b0b = if a4.is_zero() && a5.is_zero() { Fq4::ZERO } else { a4.add(r.mul(a5.sub(a4))) };
        let b1b = if a6.is_zero() && a7.is_zero() { Fq4::ZERO } else { a6.add(r.mul(a7.sub(a6))) };

        dst_sl[off].write(b0a);
        dst_sl[off + 1].write(b1a);
        dst_sl[off + 2].write(b0b);
        dst_sl[off + 3].write(b1b);

        if b0a.is_zero() && b1a.is_zero() && b0b.is_zero() && b1b.is_zero() {
            j += 2;
            continue;
        }

        let la = j & mask;
        let lb = (j + 1) & mask;
        let (era, eta) = (rho_lo[la], tau_lo[la]);
        let (erb, etb) = (rho_lo[lb], tau_lo[lb]);

        if !b0a.is_zero() {
            l0a.mac(era, b0a);
            q0a.mac(eta, b0a.square().sub(b0a));
        }
        if !b0b.is_zero() {
            l0b.mac(erb, b0b);
            q0b.mac(etb, b0b.square().sub(b0b));
        }
        let da = b1a.sub(b0a);
        let db = b1b.sub(b0b);
        if !da.is_zero() {
            d2a.mac(eta, da.square());
        }
        if !db.is_zero() {
            d2b.mac(etb, db.square());
        }
        j += 2;
    }

    while j < seg_end {
        let off = 2 * (j - j_lo);
        let s0 = 4 * j;
        let a0 = src[s0];
        let b0 = if s0 + 1 < active_len {
            a0.add(r.mul(src[s0 + 1].sub(a0)))
        } else {
            a0.mul(one_minus_r)
        };
        dst_sl[off].write(b0);

        let b1 = if off + 1 < sl_len {
            let s1 = s0 + 2;
            let a1 = src[s1];
            let v = if s1 + 1 < active_len {
                a1.add(r.mul(src[s1 + 1].sub(a1)))
            } else {
                a1.mul(one_minus_r)
            };
            dst_sl[off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };

        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let (er, et) = (rho_lo[lo_idx], tau_lo[lo_idx]);
            if !b0.is_zero() {
                l0a.mac(er, b0);
                q0a.mac(et, b0.square().sub(b0));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                d2a.mac(et, d.square());
            }
        }
        j += 1;
    }

    (
        l0a.reduce().add(l0b.reduce()),
        q0a.reduce().add(q0b.reduce()),
        d2a.reduce().add(d2b.reduce()),
    )
}

// ============================================================================
// AArch64 NEON bucket and 2-lane Karatsuba segment kernels (R0..R7+)
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon_impl {
    use crate::fext::neon::*;
    use crate::fext::{ExtProdAcc, Fq4};
    use crate::field::F;
    use core::arch::aarch64::*;

    const FLUSH_LIMIT: u32 = 1 << 16;

    /// 64-byte aligned 32-bit-split `Fq4` bucket (`4 x uint64x2_t`), exact up to `2^27` additions.
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    pub(crate) struct NeonBucket(pub(crate) [[u64; 2]; 4]);

    impl NeonBucket {
        pub(crate) const ZERO: Self = Self([[0u64; 2]; 4]);
    }

    const TRI16_OFF: [usize; 16] =
        [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120];
    const NIBBLE_TRI_OFF: [usize; 16] =
        [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];

    #[inline(always)]
    fn tri16_idx(x: usize, y: usize) -> usize {
        let (a, b) = if x <= y { (x, y) } else { (y, x) };
        TRI16_OFF[b] + a
    }

    #[inline(always)]
    pub(crate) unsafe fn neon_from_fq4(p: *const Fq4) -> (uint32x4_t, uint32x4_t) {
        let q = p as *const u32;
        (vld1q_u32(q), vld1q_u32(q.add(4)))
    }

    #[inline(always)]
    pub(crate) unsafe fn neon_zero_bucket(dst: *mut NeonBucket) {
        let z = vdupq_n_u64(0);
        let dp = dst as *mut u64;
        vst1q_u64(dp, z);
        vst1q_u64(dp.add(2), z);
        vst1q_u64(dp.add(4), z);
        vst1q_u64(dp.add(6), z);
    }

    #[inline(always)]
    pub(crate) unsafe fn neon_add_bucket(dst: *mut NeonBucket, x: (uint32x4_t, uint32x4_t)) {
        let dp = dst as *mut u64;
        let b0 = vaddw_u32(vld1q_u64(dp), vget_low_u32(x.0));
        let b1 = vaddw_high_u32(vld1q_u64(dp.add(2)), x.0);
        let b2 = vaddw_u32(vld1q_u64(dp.add(4)), vget_low_u32(x.1));
        let b3 = vaddw_high_u32(vld1q_u64(dp.add(6)), x.1);
        vst1q_u64(dp, b0);
        vst1q_u64(dp.add(2), b1);
        vst1q_u64(dp.add(4), b2);
        vst1q_u64(dp.add(6), b3);
    }

    #[inline(always)]
    pub(crate) unsafe fn neon_regs_to_fq4(
        b0: uint64x2_t,
        b1: uint64x2_t,
        b2: uint64x2_t,
        b3: uint64x2_t,
        v_eps: uint64x2_t,
    ) -> Fq4 {
        let r01 = reduce_lh_u64x2(vuzp1q_u64(b0, b1), vuzp2q_u64(b0, b1), v_eps);
        let r23 = reduce_lh_u64x2(vuzp1q_u64(b2, b3), vuzp2q_u64(b2, b3), v_eps);
        Fq4::from_base_coeffs(
            F(vgetq_lane_u64::<0>(r01)),
            F(vgetq_lane_u64::<1>(r01)),
            F(vgetq_lane_u64::<0>(r23)),
            F(vgetq_lane_u64::<1>(r23)),
        )
    }

    #[inline(always)]
    pub(crate) unsafe fn neon_bucket_reduce_if_nonzero(
        b: &NeonBucket,
        v_eps: uint64x2_t,
    ) -> Option<Fq4> {
        let dp = b as *const NeonBucket as *const u64;
        let b0 = vld1q_u64(dp);
        let b1 = vld1q_u64(dp.add(2));
        let b2 = vld1q_u64(dp.add(4));
        let b3 = vld1q_u64(dp.add(6));
        let any = vorrq_u64(vorrq_u64(b0, b1), vorrq_u64(b2, b3));
        if (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) == 0 {
            None
        } else {
            Some(neon_regs_to_fq4(b0, b1, b2, b3, v_eps))
        }
    }

    /// Decode a 64-bit word across eight 256-entry `Fq4` byte LUTs using NEON `vaddw_u32` and a
    /// single multiplication-free modular reduction.
    #[inline(always)]
    pub(crate) unsafe fn decode_word_neon(
        w: u64,
        lut6: &[[Fq4; 256]; 8],
        v_eps: uint64x2_t,
    ) -> Fq4 {
        if w == 0 {
            return Fq4::ZERO;
        }
        let z = vdupq_n_u64(0);
        let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
        for (k, tab) in lut6.iter().enumerate() {
            let idx = ((w >> (8 * k)) & 0xff) as usize;
            if idx != 0 {
                let (x0, x1) = neon_from_fq4(&tab[idx]);
                b0 = vaddw_u32(b0, vget_low_u32(x0));
                b1 = vaddw_high_u32(b1, x0);
                b2 = vaddw_u32(b2, vget_low_u32(x1));
                b3 = vaddw_high_u32(b3, x1);
            }
        }
        neon_regs_to_fq4(b0, b1, b2, b3, v_eps)
    }

    /// Decode `(1 - r) * word(w0) + r * word(w1)` from pre-scaled byte LUTs `(dtab0, dtab1)`
    /// using NEON `vaddw_u32` and a single multiplication-free modular reduction.
    #[inline(always)]
    pub(crate) unsafe fn decode_word_pair_neon(
        w0: u64,
        w1: u64,
        dtab0: &[[Fq4; 256]; 8],
        dtab1: &[[Fq4; 256]; 8],
        v_eps: uint64x2_t,
    ) -> Fq4 {
        if (w0 | w1) == 0 {
            return Fq4::ZERO;
        }
        if w1 == 0 {
            return decode_word_neon(w0, dtab0, v_eps);
        }
        if w0 == 0 {
            return decode_word_neon(w1, dtab1, v_eps);
        }
        let z = vdupq_n_u64(0);
        let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
        for k in 0..8 {
            let idx0 = ((w0 >> (8 * k)) & 0xff) as usize;
            if idx0 != 0 {
                let (x0, x1) = neon_from_fq4(&dtab0[k][idx0]);
                b0 = vaddw_u32(b0, vget_low_u32(x0));
                b1 = vaddw_high_u32(b1, x0);
                b2 = vaddw_u32(b2, vget_low_u32(x1));
                b3 = vaddw_high_u32(b3, x1);
            }
            let idx1 = ((w1 >> (8 * k)) & 0xff) as usize;
            if idx1 != 0 {
                let (y0, y1) = neon_from_fq4(&dtab1[k][idx1]);
                b0 = vaddw_u32(b0, vget_low_u32(y0));
                b1 = vaddw_high_u32(b1, y0);
                b2 = vaddw_u32(b2, vget_low_u32(y1));
                b3 = vaddw_high_u32(b3, y1);
            }
        }
        neon_regs_to_fq4(b0, b1, b2, b3, v_eps)
    }

    /// Decode a 32-bit word across four 256-entry `Fq4` byte LUTs using NEON `vaddw_u32`.
    #[inline(always)]
    unsafe fn decode_u32_neon(
        u: u32,
        l0r: &[Fq4; 256],
        l1r: &[Fq4; 256],
        l2r: &[Fq4; 256],
        l3r: &[Fq4; 256],
        v_eps: uint64x2_t,
    ) -> Fq4 {
        if u == 0 {
            return Fq4::ZERO;
        }
        let z = vdupq_n_u64(0);
        let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
        for (tab, b) in [
            (l0r, (u & 0xff) as usize),
            (l1r, ((u >> 8) & 0xff) as usize),
            (l2r, ((u >> 16) & 0xff) as usize),
            (l3r, (u >> 24) as usize),
        ] {
            if b != 0 {
                let (x0, x1) = neon_from_fq4(&tab[b]);
                b0 = vaddw_u32(b0, vget_low_u32(x0));
                b1 = vaddw_high_u32(b1, x0);
                b2 = vaddw_u32(b2, vget_low_u32(x1));
                b3 = vaddw_high_u32(b3, x1);
            }
        }
        neon_regs_to_fq4(b0, b1, b2, b3, v_eps)
    }

    /// Exact two-lane `64 x 64 -> 128` squaring from 32-bit limbs using 3 `vmull_u32` ops.
    #[inline(always)]
    unsafe fn sqr_wide_u64x2(a: LimbPair, mask32: uint64x2_t) -> (uint64x2_t, uint64x2_t) {
        let p0 = vmull_u32(a.0, a.0);
        let pm = vmull_u32(a.0, a.1);
        let p2 = vmull_u32(a.1, a.1);
        let pm_lo = vandq_u64(pm, mask32);
        let pm_hi = vshrq_n_u64::<32>(pm);
        let m = vsraq_n_u64::<32>(vshlq_n_u64::<1>(pm_lo), p0);
        let lo64 = vsliq_n_u64::<32>(p0, m);
        let hi64 = vsraq_n_u64::<32>(vaddq_u64(p2, vshlq_n_u64::<1>(pm_hi)), m);
        (lo64, hi64)
    }

    /// Two-lane Karatsuba-9 `F_{q^4}` squaring (`27` `umull` instructions, `4` reductions).
    #[inline(always)]
    pub(crate) unsafe fn fq4x2_square(
        a: Fq4x2,
        mask32: uint64x2_t,
        v_eps: uint64x2_t,
    ) -> Fq4x2 {
        let pa = kara9_splits(a, v_eps);
        let mut cl = [vdupq_n_u64(0); 9];
        let mut ch = [vdupq_n_u64(0); 9];
        for k in 0..9 {
            let (lo, hi) = sqr_wide_u64x2(pa[k], mask32);
            let (l, h) = wide_to_lh(lo, hi, mask32);
            cl[k] = l;
            ch[k] = h;
        }
        kara9_fold_lh(&cl, &ch, 1, v_eps)
    }

    /// Two-lane Karatsuba-9 accumulator supporting shared left-operand `kara9_splits`.
    #[derive(Clone, Copy)]
    pub(crate) struct KaraAcc2 {
        cl: [uint64x2_t; 9],
        ch: [uint64x2_t; 9],
        flushed: Fq4x2,
        pending: u32,
        has_flushed: bool,
    }

    impl KaraAcc2 {
        #[inline(always)]
        pub(crate) unsafe fn new() -> Self {
            let z = vdupq_n_u64(0);
            Self { cl: [z; 9], ch: [z; 9], flushed: [z; 4], pending: 0, has_flushed: false }
        }

        #[inline(always)]
        pub(crate) unsafe fn mac2(
            &mut self,
            a: Fq4x2,
            b: Fq4x2,
            mask32: uint64x2_t,
            v_eps: uint64x2_t,
        ) {
            let pa = kara9_splits(a, v_eps);
            let qb = kara9_splits(b, v_eps);
            self.mac_splits(&pa, &qb, mask32, v_eps);
        }

        #[inline(always)]
        pub(crate) unsafe fn mac_splits(
            &mut self,
            pa: &[LimbPair; 9],
            qb: &[LimbPair; 9],
            mask32: uint64x2_t,
            v_eps: uint64x2_t,
        ) {
            for k in 0..9 {
                let (lo, hi) = mul_wide_u64x2(pa[k], qb[k], mask32);
                let (l, h) = wide_to_lh(lo, hi, mask32);
                self.cl[k] = vaddq_u64(self.cl[k], l);
                self.ch[k] = vaddq_u64(self.ch[k], h);
            }
            self.pending += 1;
            if self.pending == FLUSH_LIMIT {
                self.flush_inner(v_eps);
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn mac2_pair(
            acc0: &mut Self,
            acc1: &mut Self,
            a: Fq4x2,
            b0: Fq4x2,
            b1: Fq4x2,
            mask32: uint64x2_t,
            v_eps: uint64x2_t,
        ) {
            let pa = kara9_splits(a, v_eps);
            let qb0 = kara9_splits(b0, v_eps);
            let qb1 = kara9_splits(b1, v_eps);
            acc0.mac_splits(&pa, &qb0, mask32, v_eps);
            acc1.mac_splits(&pa, &qb1, mask32, v_eps);
        }

        #[inline(never)]
        unsafe fn flush_inner(&mut self, v_eps: uint64x2_t) {
            if self.pending == 0 {
                return;
            }
            let r = kara9_fold_lh(&self.cl, &self.ch, self.pending as u64, v_eps);
            self.flushed = if self.has_flushed {
                fq4x2_add(self.flushed, r, v_eps)
            } else {
                self.has_flushed = true;
                r
            };
            let z = vdupq_n_u64(0);
            self.cl = [z; 9];
            self.ch = [z; 9];
            self.pending = 0;
        }

        #[inline(always)]
        pub(crate) unsafe fn reduce2_vec(self, v_eps: uint64x2_t) -> Fq4x2 {
            if self.pending > 0 {
                let r = kara9_fold_lh(&self.cl, &self.ch, self.pending as u64, v_eps);
                if self.has_flushed {
                    fq4x2_add(self.flushed, r, v_eps)
                } else {
                    r
                }
            } else if self.has_flushed {
                self.flushed
            } else {
                [vdupq_n_u64(0); 4]
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn reduce2_arr(self, v_eps: uint64x2_t) -> [Fq4; 2] {
            store_fq4x2(self.reduce2_vec(v_eps))
        }

        #[inline(always)]
        pub(crate) unsafe fn reduce_sum(self, v_eps: uint64x2_t) -> Fq4 {
            hsum_fq4x2(self.reduce2_vec(v_eps))
        }
    }

    /// Multiply two pre-split Karatsuba-9 2-lane operands.
    #[inline(always)]
    pub(crate) unsafe fn fq4x2_mul_splits_raw(
        pa: &[LimbPair; 9],
        qb: &[LimbPair; 9],
        mask32: uint64x2_t,
        v_eps: uint64x2_t,
    ) -> Fq4x2 {
        let mut cl = [vdupq_n_u64(0); 9];
        let mut ch = [vdupq_n_u64(0); 9];
        for k in 0..9 {
            let (lo, hi) = mul_wide_u64x2(pa[k], qb[k], mask32);
            let (l, h) = wide_to_lh(lo, hi, mask32);
            cl[k] = l;
            ch[k] = h;
        }
        kara9_fold_lh(&cl, &ch, 1, v_eps)
    }

    /// True iff both `F_{q^4}` lanes of `v` are identically zero.
    #[inline(always)]
    pub(crate) unsafe fn fq4x2_is_zero(v: Fq4x2) -> bool {
        let o = vorrq_u64(vorrq_u64(v[0], v[1]), vorrq_u64(v[2], v[3]));
        (vgetq_lane_u64::<0>(o) | vgetq_lane_u64::<1>(o)) == 0
    }

    /// Accumulate a list of `(lut, bucket_sum)` pairs on 2-lane NEON (`NeonFq4KaraProdAcc2`).
    #[inline]
    unsafe fn dot_pairs_neon(pairs: &[(Fq4, Fq4)], mask32: uint64x2_t, v_eps: uint64x2_t) -> Fq4 {
        let mut acc = NeonFq4KaraProdAcc2::new();
        let mut i = 0usize;
        while i + 2 <= pairs.len() {
            let a = load_fq4x2(&[pairs[i].0, pairs[i + 1].0]);
            let b = load_fq4x2(&[pairs[i].1, pairs[i + 1].1]);
            acc.mac2(a, b, mask32, v_eps);
            i += 2;
        }
        let mut out = acc.reduce_sum();
        if i < pairs.len() {
            out = out.add(pairs[i].0.mul(pairs[i].1));
        }
        out
    }

    /// NEON Round-0 segment accumulator.
    pub(crate) unsafe fn r0_seg_neon(
        plane: &[u64],
        rho_lo: &[Fq4],
        tau_lo: &[Fq4],
        mask: usize,
        j_start: usize,
        seg_end: usize,
    ) -> (Fq4, Fq4, Fq4) {
        let v_eps = vdupq_n_u64(EPSILON);
        let mut br0 = NeonBucket::ZERO;
        let mut br1 = NeonBucket::ZERO;
        let mut btx = NeonBucket::ZERO;
        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();

        let mut j = j_start;
        while j < seg_end {
            let wi = j >> 5;
            let off = j & 31;
            let take = (seg_end - j).min(32 - off);
            let raw = *plane.get_unchecked(wi);
            if raw != 0 {
                let shifted = raw >> (2 * off);
                let w = if take == 32 { shifted } else { shifted & ((1u64 << (2 * take)) - 1) };
                let mut m0 = w & 0x5555_5555_5555_5555;
                let mut m1 = (w >> 1) & 0x5555_5555_5555_5555;
                let mut mx = m0 ^ m1;
                let lo_base = j & mask;
                while m0 != 0 {
                    let p = (m0.trailing_zeros() >> 1) as usize;
                    neon_add_bucket(&mut br0, neon_from_fq4(rho_ptr.add(lo_base + p)));
                    m0 &= m0 - 1;
                }
                while m1 != 0 {
                    let p = (m1.trailing_zeros() >> 1) as usize;
                    neon_add_bucket(&mut br1, neon_from_fq4(rho_ptr.add(lo_base + p)));
                    m1 &= m1 - 1;
                }
                while mx != 0 {
                    let p = (mx.trailing_zeros() >> 1) as usize;
                    neon_add_bucket(&mut btx, neon_from_fq4(tau_ptr.add(lo_base + p)));
                    mx &= mx - 1;
                }
            }
            j += take;
        }
        (
            neon_bucket_reduce_if_nonzero(&br0, v_eps).unwrap_or(Fq4::ZERO),
            neon_bucket_reduce_if_nonzero(&br1, v_eps).unwrap_or(Fq4::ZERO),
            neon_bucket_reduce_if_nonzero(&btx, v_eps).unwrap_or(Fq4::ZERO),
        )
    }

    /// NEON Round-1 segment accumulator (`4/16` L1D buckets; `l1` derived).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r1_seg_neon(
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
        let v_eps = vdupq_n_u64(EPSILON);
        let mut b_r0 = [NeonBucket::ZERO; 4];
        let mut b_t = [NeonBucket::ZERO; 16];
        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();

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
                    if pat != 0 {
                        let p0 = pat & 3;
                        if p0 != 0 {
                            neon_add_bucket(&mut b_r0[p0], neon_from_fq4(rho_ptr.add(lo_base + t)));
                        }
                        if pat != 15 {
                            neon_add_bucket(&mut b_t[pat], neon_from_fq4(tau_ptr.add(lo_base + t)));
                        }
                    }
                }
            }
            j += take;
        }
        for p in 1..4 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&b_r0[p], v_eps) {
                tot_r0[p] = tot_r0[p].add(hr.mul(v));
            }
        }
        for pat in 1..15 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&b_t[pat], v_eps) {
                tot_t[pat] = tot_t[pat].add(ht.mul(v));
            }
        }
    }

    /// NEON Round-2 segment accumulator (`16/256` L1D buckets; `l1` derived).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r2_seg_neon(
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
        b_t: &mut [NeonBucket; 256],
    ) {
        let v_eps = vdupq_n_u64(EPSILON);
        let mut b_r0 = [NeonBucket::ZERO; 16];
        let bt_ptr = b_t.as_mut_ptr();
        for b in 1..255 {
            neon_zero_bucket(bt_ptr.add(b));
        }
        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();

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
                    if byte != 0 {
                        let n0 = byte & 0xf;
                        if n0 != 0 {
                            neon_add_bucket(&mut b_r0[n0], neon_from_fq4(rho_ptr.add(lo_base + t)));
                        }
                        if byte != 255 {
                            neon_add_bucket(
                                bt_ptr.add(byte),
                                neon_from_fq4(tau_ptr.add(lo_base + t)),
                            );
                        }
                    }
                }
            }
            j += take;
        }
        for n in 1..16 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&b_r0[n], v_eps) {
                tot_r0[n] = tot_r0[n].add(hr.mul(v));
            }
        }
        for byte in 1..255 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&b_t[byte], v_eps) {
                tot_t[byte] = tot_t[byte].add(ht.mul(v));
            }
        }
    }

    pub(crate) struct R3NeonScratch {
        bt0: Box<[NeonBucket; 256]>,
        c_ll: Box<[NeonBucket; 136]>,
        c_hh: Box<[NeonBucket; 136]>,
        c_lh: Box<[NeonBucket; 256]>,
        pairs_buf: Vec<(Fq4, Fq4)>,
    }

    impl R3NeonScratch {
        pub(crate) fn new() -> Self {
            let box256 = || {
                vec![NeonBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap()
            };
            let box136 = || {
                vec![NeonBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap()
            };
            Self {
                bt0: box256(),
                c_ll: box136(),
                c_hh: box136(),
                c_lh: box256(),
                pairs_buf: Vec::with_capacity(512),
            }
        }
    }

    /// NEON Round-3 bucketed segment evaluator returning `(l0, q0, d2 - q1)` with `53.4 KiB` L1D scratch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r3_seg_neon(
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
        sc: &mut R3NeonScratch,
    ) -> (Fq4, Fq4, Fq4) {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let mut br0_lo = [NeonBucket::ZERO; 16];
        let mut br0_hi = [NeonBucket::ZERO; 16];
        let mut t_lo = [NeonBucket::ZERO; 16];
        let mut t_hi = [NeonBucket::ZERO; 16];

        let bt0_ptr = sc.bt0.as_mut_ptr();
        let cll_ptr = sc.c_ll.as_mut_ptr();
        let chh_ptr = sc.c_hh.as_mut_ptr();
        let clh_ptr = sc.c_lh.as_mut_ptr();

        for b in 0..256 {
            neon_zero_bucket(bt0_ptr.add(b));
            neon_zero_bucket(clh_ptr.add(b));
        }
        for k in 0..136 {
            neon_zero_bucket(cll_ptr.add(k));
            neon_zero_bucket(chh_ptr.add(k));
        }

        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();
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
                        let vr = neon_from_fq4(rho_ptr.add(lo_base + t));
                        let vt = neon_from_fq4(tau_ptr.add(lo_base + t));
                        let lo0 = b0 & 0xf;
                        let hi0 = b0 >> 4;
                        let lo1 = b1 & 0xf;
                        let hi1 = b1 >> 4;
                        neon_add_bucket(br0_lo.as_mut_ptr().add(lo0), vr);
                        neon_add_bucket(br0_hi.as_mut_ptr().add(hi0), vr);
                        neon_add_bucket(bt0_ptr.add(b0), vt);
                        neon_add_bucket(t_lo.as_mut_ptr().add(lo1), vt);
                        neon_add_bucket(t_hi.as_mut_ptr().add(hi1), vt);
                        if b0 != 0 && b1 != 0 {
                            neon_add_bucket(cll_ptr.add(tri16_idx(lo0, lo1)), vt);
                            neon_add_bucket(chh_ptr.add(tri16_idx(hi0, hi1)), vt);
                            neon_add_bucket(clh_ptr.add((lo0 << 4) | hi1), vt);
                            neon_add_bucket(clh_ptr.add((lo1 << 4) | hi0), vt);
                        }
                    }
                }
            }
            j += take;
        }

        sc.pairs_buf.clear();
        for n in 1..16 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&br0_lo[n], v_eps) {
                sc.pairs_buf.push((v_lo[n], v));
            }
            if let Some(v) = neon_bucket_reduce_if_nonzero(&br0_hi[n], v_eps) {
                sc.pairs_buf.push((v_hi[n], v));
            }
        }
        let l0_v = dot_pairs_neon(&sc.pairs_buf, mask32, v_eps);

        sc.pairs_buf.clear();
        for b in 1..255 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&sc.bt0[b], v_eps) {
                sc.pairs_buf.push((lut8_q[b], v));
                let vv = neon_from_fq4(&v);
                neon_add_bucket(t_lo.as_mut_ptr().add(b & 0xf), vv);
                neon_add_bucket(t_hi.as_mut_ptr().add(b >> 4), vv);
            }
        }
        let q0_v = dot_pairs_neon(&sc.pairs_buf, mask32, v_eps);

        let mut t_sum = Fq4::ZERO;
        if let Some(v) = neon_bucket_reduce_if_nonzero(&sc.bt0[255], v_eps) {
            t_sum = t_sum.add(v);
        }
        sc.pairs_buf.clear();
        for n in 1..16 {
            if let Some(v) = neon_bucket_reduce_if_nonzero(&t_lo[n], v_eps) {
                sc.pairs_buf.push((v_lo[n], v));
            }
            if let Some(v) = neon_bucket_reduce_if_nonzero(&t_hi[n], v_eps) {
                sc.pairs_buf.push((v_hi[n], v));
            }
        }
        t_sum = t_sum.add(dot_pairs_neon(&sc.pairs_buf, mask32, v_eps));

        sc.pairs_buf.clear();
        for b in 1..16 {
            let tri_row = TRI16_OFF[b];
            let p_row = NIBBLE_TRI_OFF[b];
            for a in 1..=b {
                if let Some(v) = neon_bucket_reduce_if_nonzero(&sc.c_ll[tri_row + a], v_eps) {
                    sc.pairs_buf.push((prod_ll[p_row + a - 1], v));
                }
                if let Some(v) = neon_bucket_reduce_if_nonzero(&sc.c_hh[tri_row + a], v_eps) {
                    sc.pairs_buf.push((prod_hh[p_row + a - 1], v));
                }
            }
        }
        for lo_n in 1..16 {
            let base = lo_n << 4;
            for hi_n in 1..16 {
                let idx = base | hi_n;
                if let Some(v) = neon_bucket_reduce_if_nonzero(&sc.c_lh[idx], v_eps) {
                    sc.pairs_buf.push((prod_lh[idx], v));
                }
            }
        }
        let c01_v = dot_pairs_neon(&sc.pairs_buf, mask32, v_eps);
        let d2_minus_q1 = q0_v.add(t_sum).sub(c01_v.add(c01_v));
        (l0_v, q0_v, d2_minus_q1)
    }

    /// Single-pass 2-lane NEON Round-4 segment evaluator returning `(l0, q0, d2)`.
    ///
    /// Uses L1D nibble buckets (`4 KiB`) for `L0`, 16 KiB byte LUTs `(lut_lo, lut_hi)`, 27-`umull`
    /// 2-lane `fq4x2_square`, and `et`-shared `KaraAcc2::mac2_pair` for `Q0, D2`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r4_seg_neon<P: ExtProdAcc<Fq4>>(
        plane: &[u64],
        rho_lo: &[Fq4],
        tau_lo: &[Fq4],
        mask: usize,
        j_start: usize,
        seg_end: usize,
        lut_lo: &[Fq4; 256],
        lut_hi: &[Fq4; 256],
        w_nib: &[[Fq4; 16]; 4],
    ) -> (Fq4, Fq4, Fq4) {
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let use_nib = seg_end - j_start >= 512;
        let mut br0 = [[NeonBucket::ZERO; 16]; 4];
        let mut acc_l0 = KaraAcc2::new();
        let mut acc_q0 = KaraAcc2::new();
        let mut acc_d2 = KaraAcc2::new();
        let mut tail_l0 = P::default();
        let mut tail_q0 = P::default();
        let mut tail_d2 = P::default();

        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();
        let add_nib = |br: &mut [[NeonBucket; 16]; 4], h: usize, vr: (uint32x4_t, uint32x4_t)| {
            neon_add_bucket(br[0].as_mut_ptr().add(h & 0xf), vr);
            neon_add_bucket(br[1].as_mut_ptr().add((h >> 4) & 0xf), vr);
            neon_add_bucket(br[2].as_mut_ptr().add((h >> 8) & 0xf), vr);
            neon_add_bucket(br[3].as_mut_ptr().add(h >> 12), vr);
        };
        let dec16 = |h: usize| -> Fq4 {
            if h == 0 {
                Fq4::ZERO
            } else {
                lut_lo[h & 0xff].add(lut_hi[h >> 8])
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
                let b0 = dec16(h0);
                let b1 = dec16(h1);
                if h0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, h0, neon_from_fq4(rho_ptr.add(lo_idx)));
                    } else {
                        tail_l0.mac(er_l, b0);
                    }
                    if h0 != 0xffff {
                        tail_q0.mac(et_l, b0.square().sub(b0));
                    }
                }
                if h0 != h1 {
                    let d = b1.sub(b0);
                    tail_d2.mac(et_l, d.square());
                }
            }
            j += 1;
        }

        while j + 2 <= seg_end {
            let w = *plane.get_unchecked(j >> 1);
            if w != 0 {
                let p_a = w as u32;
                let p_b = (w >> 32) as u32;
                let lo_base = j & mask;
                let (h0a, h1a) = ((p_a & 0xffff) as usize, (p_a >> 16) as usize);
                let (h0b, h1b) = ((p_b & 0xffff) as usize, (p_b >> 16) as usize);
                if use_nib {
                    if h0a != 0 {
                        add_nib(&mut br0, h0a, neon_from_fq4(rho_ptr.add(lo_base)));
                    }
                    if h0b != 0 {
                        add_nib(&mut br0, h0b, neon_from_fq4(rho_ptr.add(lo_base + 1)));
                    }
                }
                let (d0a, d0b) = (dec16(h0a), dec16(h0b));
                let (d1a, d1b) = (dec16(h1a), dec16(h1b));
                let b0 = crate::develop::develop_sc1::load_fq4x2_ptrs(&d0a, &d0b);
                let b1 = crate::develop::develop_sc1::load_fq4x2_ptrs(&d1a, &d1b);
                if !use_nib {
                    let er = load_fq4x2_ptr(rho_ptr.add(lo_base));
                    acc_l0.mac2(er, b0, mask32, v_eps);
                }
                let et = load_fq4x2_ptr(tau_ptr.add(lo_base));
                let b0_sq = fq4x2_square(b0, mask32, v_eps);
                let q0_t = fq4x2_sub(b0_sq, b0, v_eps);
                let diff = fq4x2_sub(b1, b0, v_eps);
                let d_sq = fq4x2_square(diff, mask32, v_eps);
                KaraAcc2::mac2_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, mask32, v_eps);
            }
            j += 2;
        }

        if j < seg_end {
            let pair = (*plane.get_unchecked(j >> 1) & 0xffff_ffff) as u32;
            if pair != 0 {
                let h0 = (pair & 0xffff) as usize;
                let h1 = (pair >> 16) as usize;
                let lo_idx = j & mask;
                let er_l = *rho_ptr.add(lo_idx);
                let et_l = *tau_ptr.add(lo_idx);
                let b0 = dec16(h0);
                let b1 = dec16(h1);
                if h0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, h0, neon_from_fq4(rho_ptr.add(lo_idx)));
                    } else {
                        tail_l0.mac(er_l, b0);
                    }
                    if h0 != 0xffff {
                        tail_q0.mac(et_l, b0.square().sub(b0));
                    }
                }
                if h0 != h1 {
                    let d = b1.sub(b0);
                    tail_d2.mac(et_l, d.square());
                }
            }
        }

        let seg_l0 = if use_nib {
            let mut pairs0 = Vec::with_capacity(60);
            for p in 0..4 {
                for n in 1..16 {
                    if let Some(v) = neon_bucket_reduce_if_nonzero(&br0[p][n], v_eps) {
                        pairs0.push((w_nib[p][n], v));
                    }
                }
            }
            dot_pairs_neon(&pairs0, mask32, v_eps)
        } else {
            acc_l0.reduce_sum(v_eps).add(tail_l0.reduce())
        };

        (
            seg_l0,
            acc_q0.reduce_sum(v_eps).add(tail_q0.reduce()),
            acc_d2.reduce_sum(v_eps).add(tail_d2.reduce()),
        )
    }

    /// Single-pass 2-lane NEON Round-5 segment evaluator returning `(l0, q0, d2)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r5_seg_neon<P: ExtProdAcc<Fq4>>(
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
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let use_nib = seg_end - j_start >= 512;
        let mut br0 = [[NeonBucket::ZERO; 16]; 8];
        let mut acc_l0 = KaraAcc2::new();
        let mut acc_q0 = KaraAcc2::new();
        let mut acc_d2 = KaraAcc2::new();
        let mut tail_l0 = P::default();
        let mut tail_q0 = P::default();
        let mut tail_d2 = P::default();

        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();
        let add_nib = |br: &mut [[NeonBucket; 16]; 8], mut t: u32, vr: (uint32x4_t, uint32x4_t)| {
            for slot in br.iter_mut() {
                let n = (t & 0xf) as usize;
                t >>= 4;
                neon_add_bucket(slot.as_mut_ptr().add(n), vr);
            }
        };

        let mut j = j_start;
        while j + 2 <= seg_end {
            let wa = *plane.get_unchecked(j);
            let wb = *plane.get_unchecked(j + 1);
            if (wa | wb) != 0 {
                let lo_base = j & mask;
                let (u0a, u1a) = (wa as u32, (wa >> 32) as u32);
                let (u0b, u1b) = (wb as u32, (wb >> 32) as u32);
                if use_nib {
                    if u0a != 0 {
                        add_nib(&mut br0, u0a, neon_from_fq4(rho_ptr.add(lo_base)));
                    }
                    if u0b != 0 {
                        add_nib(&mut br0, u0b, neon_from_fq4(rho_ptr.add((j + 1) & mask)));
                    }
                }
                let d0a = decode_u32_neon(u0a, l0r, l1r, l2r, l3r, v_eps);
                let d0b = decode_u32_neon(u0b, l0r, l1r, l2r, l3r, v_eps);
                let d1a = decode_u32_neon(u1a, l0r, l1r, l2r, l3r, v_eps);
                let d1b = decode_u32_neon(u1b, l0r, l1r, l2r, l3r, v_eps);
                let b0 = crate::develop::develop_sc1::load_fq4x2_ptrs(&d0a, &d0b);
                let b1 = crate::develop::develop_sc1::load_fq4x2_ptrs(&d1a, &d1b);
                if !use_nib {
                    let er = crate::develop::develop_sc1::load_fq4x2_ptrs(
                        rho_ptr.add(lo_base),
                        rho_ptr.add((j + 1) & mask),
                    );
                    acc_l0.mac2(er, b0, mask32, v_eps);
                }
                let et = crate::develop::develop_sc1::load_fq4x2_ptrs(
                    tau_ptr.add(lo_base),
                    tau_ptr.add((j + 1) & mask),
                );
                let b0_sq = fq4x2_square(b0, mask32, v_eps);
                let q0_t = fq4x2_sub(b0_sq, b0, v_eps);
                let diff = fq4x2_sub(b1, b0, v_eps);
                let d_sq = fq4x2_square(diff, mask32, v_eps);
                KaraAcc2::mac2_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, mask32, v_eps);
            }
            j += 2;
        }

        if j < seg_end {
            let w = *plane.get_unchecked(j);
            if w != 0 {
                let (u0, u1) = (w as u32, (w >> 32) as u32);
                let lo_idx = j & mask;
                let er_l = *rho_ptr.add(lo_idx);
                let et_l = *tau_ptr.add(lo_idx);
                let b0 = decode_u32_neon(u0, l0r, l1r, l2r, l3r, v_eps);
                let b1 = decode_u32_neon(u1, l0r, l1r, l2r, l3r, v_eps);
                if u0 != 0 {
                    if use_nib {
                        add_nib(&mut br0, u0, neon_from_fq4(rho_ptr.add(lo_idx)));
                    } else {
                        tail_l0.mac(er_l, b0);
                    }
                    if u0 != u32::MAX {
                        tail_q0.mac(et_l, b0.square().sub(b0));
                    }
                }
                if u0 != u1 {
                    let d = b1.sub(b0);
                    tail_d2.mac(et_l, d.square());
                }
            }
        }

        let seg_l0 = if use_nib {
            let mut pairs0 = Vec::with_capacity(120);
            for k in 0..8 {
                for n in 1..16 {
                    if let Some(v) = neon_bucket_reduce_if_nonzero(&br0[k][n], v_eps) {
                        pairs0.push((nib5[k][n], v));
                    }
                }
            }
            dot_pairs_neon(&pairs0, mask32, v_eps)
        } else {
            acc_l0.reduce_sum(v_eps).add(tail_l0.reduce())
        };

        (
            seg_l0,
            acc_q0.reduce_sum(v_eps).add(tail_q0.reduce()),
            acc_d2.reduce_sum(v_eps).add(tail_d2.reduce()),
        )
    }

    /// 2-lane NEON Round-6 switchover segment evaluator returning `(l0, q0, d2)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r6_seg_neon<P: ExtProdAcc<Fq4>>(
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
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let mut acc_l0 = KaraAcc2::new();
        let mut acc_q0 = KaraAcc2::new();
        let mut acc_d2 = KaraAcc2::new();
        let mut tail_l0 = P::default();
        let mut tail_q0 = P::default();
        let mut tail_d2 = P::default();

        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();
        let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

        let mut j = j_start;
        while j + 2 <= seg_end && 2 * (j - j_lo) + 4 <= sl_len {
            let off = 2 * (j - j_lo);
            let i0 = 2 * j;
            let w0 = *src.get_unchecked(i0);
            let w1 = *src.get_unchecked(i0 + 1);
            let w2 = *src.get_unchecked(i0 + 2);
            let w3 = *src.get_unchecked(i0 + 3);
            if (w0 | w1 | w2 | w3) == 0 {
                dst_ptr.add(off).write(Fq4::ZERO);
                dst_ptr.add(off + 1).write(Fq4::ZERO);
                dst_ptr.add(off + 2).write(Fq4::ZERO);
                dst_ptr.add(off + 3).write(Fq4::ZERO);
                j += 2;
                continue;
            }
            let b0a = decode_word_neon(w0, lut6, v_eps);
            let b1a = decode_word_neon(w1, lut6, v_eps);
            let b0b = decode_word_neon(w2, lut6, v_eps);
            let b1b = decode_word_neon(w3, lut6, v_eps);
            dst_ptr.add(off).write(b0a);
            dst_ptr.add(off + 1).write(b1a);
            dst_ptr.add(off + 2).write(b0b);
            dst_ptr.add(off + 3).write(b1b);

            let b0 = crate::develop::develop_sc1::load_fq4x2_ptrs(&b0a, &b0b);
            let b1 = crate::develop::develop_sc1::load_fq4x2_ptrs(&b1a, &b1b);
            let er = crate::develop::develop_sc1::load_fq4x2_ptrs(
                rho_ptr.add(j & mask),
                rho_ptr.add((j + 1) & mask),
            );
            let et = crate::develop::develop_sc1::load_fq4x2_ptrs(
                tau_ptr.add(j & mask),
                tau_ptr.add((j + 1) & mask),
            );

            let b0_sq = fq4x2_square(b0, mask32, v_eps);
            let q0_t = fq4x2_sub(b0_sq, b0, v_eps);
            let diff = fq4x2_sub(b1, b0, v_eps);
            let d_sq = fq4x2_square(diff, mask32, v_eps);

            acc_l0.mac2(er, b0, mask32, v_eps);
            KaraAcc2::mac2_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, mask32, v_eps);
            j += 2;
        }

        while j < seg_end {
            let off = 2 * (j - j_lo);
            let i0 = 2 * j;
            let b0 = decode_word_neon(*src.get_unchecked(i0), lut6, v_eps);
            dst_sl[off].write(b0);
            let b1 = if off + 1 < sl_len {
                let v = decode_word_neon(*src.get_unchecked(i0 + 1), lut6, v_eps);
                dst_sl[off + 1].write(v);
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
            acc_l0.reduce_sum(v_eps).add(tail_l0.reduce()),
            acc_q0.reduce_sum(v_eps).add(tail_q0.reduce()),
            acc_d2.reduce_sum(v_eps).add(tail_d2.reduce()),
        )
    }

    /// 2-lane NEON Round-7+ fused fold-and-evaluate segment kernel returning `(l0, q0, d2)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn r7_seg_neon<P: ExtProdAcc<Fq4>>(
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
        let mask32 = vdupq_n_u64(MASK32);
        let v_eps = vdupq_n_u64(EPSILON);
        let rc = Fq4ConstNeon::new(r);
        let mut acc_l0 = KaraAcc2::new();
        let mut acc_q0 = KaraAcc2::new();
        let mut acc_d2 = KaraAcc2::new();
        let mut tail_l0 = P::default();
        let mut tail_q0 = P::default();
        let mut tail_d2 = P::default();

        let src_ptr = src.as_ptr();
        let rho_ptr = rho_lo.as_ptr();
        let tau_ptr = tau_lo.as_ptr();
        let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

        let z = vdupq_n_u64(0);
        let mut j = j_start;
        while j + 2 <= seg_end && 2 * (j - j_lo) + 4 <= sl_len && 4 * j + 8 <= active_len {
            let off = 2 * (j - j_lo);
            let s0 = 4 * j;
            let ev0 = crate::develop::develop_sc1::load_fq4x2_ptrs(
                src_ptr.add(s0),
                src_ptr.add(s0 + 4),
            );
            let od0 = crate::develop::develop_sc1::load_fq4x2_ptrs(
                src_ptr.add(s0 + 1),
                src_ptr.add(s0 + 5),
            );
            let ev1 = crate::develop::develop_sc1::load_fq4x2_ptrs(
                src_ptr.add(s0 + 2),
                src_ptr.add(s0 + 6),
            );
            let od1 = crate::develop::develop_sc1::load_fq4x2_ptrs(
                src_ptr.add(s0 + 3),
                src_ptr.add(s0 + 7),
            );
            let any0 = vorrq_u64(
                vorrq_u64(vorrq_u64(ev0[0], ev0[1]), vorrq_u64(ev0[2], ev0[3])),
                vorrq_u64(vorrq_u64(od0[0], od0[1]), vorrq_u64(od0[2], od0[3])),
            );
            let any1 = vorrq_u64(
                vorrq_u64(vorrq_u64(ev1[0], ev1[1]), vorrq_u64(ev1[2], ev1[3])),
                vorrq_u64(vorrq_u64(od1[0], od1[1]), vorrq_u64(od1[2], od1[3])),
            );
            let any = vorrq_u64(any0, any1);
            if (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) == 0 {
                let dp = dst_ptr.add(off) as *mut u64;
                for zk in 0..8 {
                    vst1q_u64(dp.add(2 * zk), z);
                }
                j += 2;
                continue;
            }
            let b0 = fq4x2_add(
                ev0,
                fq4x2_mul_const_raw(fq4x2_sub(od0, ev0, v_eps), &rc, mask32, v_eps),
                v_eps,
            );
            let b1 = fq4x2_add(
                ev1,
                fq4x2_mul_const_raw(fq4x2_sub(od1, ev1, v_eps), &rc, mask32, v_eps),
                v_eps,
            );

            crate::develop::develop_sc1::store_fq4x4_interleaved_ptr(dst_ptr.add(off), b0, b1);

            let er = crate::develop::develop_sc1::load_fq4x2_ptrs(
                rho_ptr.add(j & mask),
                rho_ptr.add((j + 1) & mask),
            );
            let et = crate::develop::develop_sc1::load_fq4x2_ptrs(
                tau_ptr.add(j & mask),
                tau_ptr.add((j + 1) & mask),
            );

            let b0_sq = fq4x2_square(b0, mask32, v_eps);
            let q0_t = fq4x2_sub(b0_sq, b0, v_eps);
            let diff = fq4x2_sub(b1, b0, v_eps);
            let d_sq = fq4x2_square(diff, mask32, v_eps);

            acc_l0.mac2(er, b0, mask32, v_eps);
            KaraAcc2::mac2_pair(&mut acc_q0, &mut acc_d2, et, q0_t, d_sq, mask32, v_eps);
            j += 2;
        }

        while j < seg_end {
            let off = 2 * (j - j_lo);
            let s0 = 4 * j;
            let a0 = *src_ptr.add(s0);
            let b0 = if s0 + 1 < active_len {
                a0.add(r.mul((*src_ptr.add(s0 + 1)).sub(a0)))
            } else {
                a0.mul(one_minus_r)
            };
            dst_sl[off].write(b0);

            let b1 = if off + 1 < sl_len {
                let s1 = s0 + 2;
                let a1 = *src_ptr.add(s1);
                let v = if s1 + 1 < active_len {
                    a1.add(r.mul((*src_ptr.add(s1 + 1)).sub(a1)))
                } else {
                    a1.mul(one_minus_r)
                };
                dst_sl[off + 1].write(v);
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
            acc_l0.reduce_sum(v_eps).add(tail_l0.reduce()),
            acc_q0.reduce_sum(v_eps).add(tail_q0.reduce()),
            acc_d2.reduce_sum(v_eps).add(tail_d2.reduce()),
        )
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon_impl::*;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn bench_dev_sc2_kernels(reps: usize) {
    use super::{build_byte_lut_ext, build_nibble_lut_ext, ExtField, F};
    use std::hint::black_box;
    type Pa = <Fq4 as ExtField>::ProdAcc;
    fn run_best(reps: usize, mut f: impl FnMut()) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = crate::clock::Instant::now();
            f();
            best = best.min(t0.elapsed().as_secs_f64() * 1e9);
        }
        best
    }

    #[cfg(target_arch = "aarch64")]
    println!("KB dev_sc2_default_mode={:?}", a64_sc2_dense_mode());

    let mut s = 0x243f_6a88_85a3_08d3u64;
    fn lcg_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }
    fn lcg_fq4(s: &mut u64) -> Fq4 {
        Fq4::from_base_coeffs(
            F::from_u64(lcg_u64(s)),
            F::from_u64(lcg_u64(s)),
            F::from_u64(lcg_u64(s)),
            F::from_u64(lcg_u64(s)),
        )
    }

    // 1. Development SC2 Round-4 8192-pair segment (`SEG_PAIRS = 8192`, `mask = 511`).
    let seg_pairs = 8192usize;
    let mask = 511usize;
    let plane_r4: Vec<u64> = (0..seg_pairs / 2).map(|_| lcg_u64(&mut s)).collect();
    let rho_lo: Vec<Fq4> = (0..=mask).map(|_| lcg_fq4(&mut s)).collect();
    let tau_lo: Vec<Fq4> = (0..=mask).map(|_| lcg_fq4(&mut s)).collect();
    let w16: [Fq4; 16] = core::array::from_fn(|_| lcg_fq4(&mut s));
    let lut_lo = build_byte_lut_ext(&w16[..8]);
    let lut_hi = build_byte_lut_ext(&w16[8..16]);
    let w_nib: [[Fq4; 16]; 4] = core::array::from_fn(|g| build_nibble_lut_ext(&w16[4 * g..4 * g + 4]));

    // Previous 4-pass 96 KiB `[Fq4Acc; 256]` bucketed Round 4.
    let mut bk_scratch = vec![[Fq4Acc::ZERO; 256]; 6];
    let ns_r4_old = run_best(reps, || {
        for b in &mut bk_scratch {
            b.fill(Fq4Acc::ZERO);
        }
        for j in 0..seg_pairs {
            let pair = ((plane_r4[j >> 1] >> (32 * (j & 1))) & 0xffff_ffff) as u32;
            if pair == 0 {
                continue;
            }
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo = j & mask;
            let (er, et) = (rho_lo[lo], tau_lo[lo]);
            let (b00, b01) = (h0 & 0xff, h0 >> 8);
            let (b10, b11) = (h1 & 0xff, h1 >> 8);
            if b00 != 0 {
                bk_scratch[0][b00].add_ext(er);
                bk_scratch[2][b00].add_ext(et);
            }
            if b01 != 0 {
                bk_scratch[1][b01].add_ext(er);
                bk_scratch[3][b01].add_ext(et);
            }
            if b10 != 0 {
                bk_scratch[4][b10].add_ext(er);
            }
            if b11 != 0 {
                bk_scratch[5][b11].add_ext(et);
            }
        }
        let (mut c0, mut c1, mut cm) = (Pa::default(), Pa::default(), Pa::default());
        for j in 0..seg_pairs {
            let pair = ((plane_r4[j >> 1] >> (32 * (j & 1))) & 0xffff_ffff) as u32;
            if pair == 0 {
                continue;
            }
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let et = tau_lo[j & mask];
            let b0 = lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]);
            let b1 = lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]);
            c0.mac(et, lut_lo[h0 & 0xff].mul(lut_hi[h0 >> 8]));
            c1.mac(et, lut_lo[h1 & 0xff].mul(lut_hi[h1 >> 8]));
            cm.mac(et, b0.mul(b1));
        }
        let mut s = c0.reduce().add(c1.reduce()).add(cm.reduce());
        for b in &bk_scratch {
            for k in 1..256 {
                s = s.add(b[k].reduce().mul(lut_lo[k]));
            }
        }
        black_box(s);
    });
    println!("KB dev_sc2_r4_seg variant=old_bucket4p ns_per_pair={:.2}", ns_r4_old / seg_pairs as f64);

    let ns_r4_ilp = run_best(reps, || {
        black_box(r4_seg_ilp::<Pa>(
            black_box(&plane_r4),
            &rho_lo,
            &tau_lo,
            mask,
            0,
            seg_pairs,
            &lut_lo,
            &lut_hi,
            &w_nib,
        ));
    });
    println!("KB dev_sc2_r4_seg variant=ilp_1pass ns_per_pair={:.2}", ns_r4_ilp / seg_pairs as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = run_best(reps, || unsafe {
            black_box(crate::sc2_avx512::r4_seg_ifma::<Pa>(
                black_box(&plane_r4),
                &rho_lo,
                &tau_lo,
                mask,
                0,
                seg_pairs,
                &lut_lo,
                &lut_hi,
            ));
        });
        println!("KB dev_sc2_r4_seg variant=ifma_1pass ns_per_pair={:.2}", ns / seg_pairs as f64);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_bmi2_adx_allowed() {
        let ns = run_best(reps, || unsafe {
            black_box(crate::sc2_avx2::r4_seg_avx2_soa::<Pa>(
                black_box(&plane_r4),
                &rho_lo,
                &tau_lo,
                mask,
                0,
                seg_pairs,
                &lut_lo,
                &lut_hi,
            ));
        });
        println!("KB dev_sc2_r4_seg variant=avx2_soa_1pass ns_per_pair={:.2}", ns / seg_pairs as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = run_best(reps, || unsafe {
            black_box(r4_seg_neon::<Pa>(
                black_box(&plane_r4),
                &rho_lo,
                &tau_lo,
                mask,
                0,
                seg_pairs,
                &lut_lo,
                &lut_hi,
                &w_nib,
            ));
        });
        println!("KB dev_sc2_r4_seg variant=neon_1pass ns_per_pair={:.2}", ns / seg_pairs as f64);
    }

    // 2. Development SC2 Round-6 switchover (`4096` pairs = `8192` u64 words).
    let np6 = 4096usize;
    let src6: Vec<u64> = (0..2 * np6).map(|_| lcg_u64(&mut s)).collect();
    let mut dst6: Vec<core::mem::MaybeUninit<Fq4>> =
        (0..2 * np6).map(|_| core::mem::MaybeUninit::uninit()).collect();
    let w64: [Fq4; 64] = core::array::from_fn(|_| lcg_fq4(&mut s));
    let lut6: [[Fq4; 256]; 8] = core::array::from_fn(|g| build_byte_lut_ext(&w64[8 * g..8 * g + 8]));

    let ns_r6_old = run_best(reps, || {
        let (mut l0, mut l1, mut q0, mut q1, mut d2) =
            (Pa::default(), Pa::default(), Pa::default(), Pa::default(), Pa::default());
        for j in 0..np6 {
            let dec = |w: u64| -> Fq4 {
                if w == 0 {
                    Fq4::ZERO
                } else {
                    (0..8).fold(Fq4::ZERO, |a, g| a.add(lut6[g][((w >> (8 * g)) & 0xff) as usize]))
                }
            };
            let b0 = dec(src6[2 * j]);
            let b1 = dec(src6[2 * j + 1]);
            dst6[2 * j].write(b0);
            dst6[2 * j + 1].write(b1);
            let lo = j & mask;
            let (er, et) = (rho_lo[lo], tau_lo[lo]);
            l0.mac(er, b0);
            l1.mac(er, b1);
            q0.mac(et, b0.square().sub(b0));
            q1.mac(et, b1.square().sub(b1));
            d2.mac(et, b1.sub(b0).square());
        }
        black_box((l0.reduce(), l1.reduce(), q0.reduce(), q1.reduce(), d2.reduce()));
    });
    println!("KB dev_sc2_r6_seg variant=old_scalar ns_per_pair={:.2}", ns_r6_old / np6 as f64);

    let ns_r6_ilp = run_best(reps, || {
        black_box(r6_seg_ilp::<Pa>(
            black_box(&src6),
            &mut dst6,
            0,
            0,
            np6,
            &rho_lo,
            &tau_lo,
            mask,
            &lut6,
        ));
    });
    println!("KB dev_sc2_r6_seg variant=ilp2 ns_per_pair={:.2}", ns_r6_ilp / np6 as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = run_best(reps, || unsafe {
            black_box(crate::sc2_avx512::r6_seg_ifma::<Pa>(
                black_box(&src6),
                &mut dst6,
                0,
                0,
                np6,
                &rho_lo,
                &tau_lo,
                mask,
                &lut6,
            ));
        });
        println!("KB dev_sc2_r6_seg variant=ifma ns_per_pair={:.2}", ns / np6 as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = run_best(reps, || unsafe {
            black_box(r6_seg_neon::<Pa>(
                black_box(&src6),
                &mut dst6,
                0,
                0,
                np6,
                &rho_lo,
                &tau_lo,
                mask,
                &lut6,
            ));
        });
        println!("KB dev_sc2_r6_seg variant=neon ns_per_pair={:.2}", ns / np6 as f64);
    }

    // 3. Development SC2 Round-7+ dense fold + eval (`4096` pairs: `16,384 -> 8192` Fq4s).
    let np7 = 4096usize;
    let src7: Vec<Fq4> = (0..4 * np7).map(|_| lcg_fq4(&mut s)).collect();
    let mut dst7: Vec<core::mem::MaybeUninit<Fq4>> =
        (0..2 * np7).map(|_| core::mem::MaybeUninit::uninit()).collect();
    let r = lcg_fq4(&mut s);
    let omr = Fq4::ONE.sub(r);

    let ns_r7_old = run_best(reps, || {
        let (mut l0, mut l1, mut q0, mut q1, mut d2) =
            (Pa::default(), Pa::default(), Pa::default(), Pa::default(), Pa::default());
        for j in 0..np7 {
            let s0 = 4 * j;
            let b0 = omr.mul(src7[s0]).add(r.mul(src7[s0 + 1]));
            let b1 = omr.mul(src7[s0 + 2]).add(r.mul(src7[s0 + 3]));
            dst7[2 * j].write(b0);
            dst7[2 * j + 1].write(b1);
            let lo = j & mask;
            let (er, et) = (rho_lo[lo], tau_lo[lo]);
            l0.mac(er, b0);
            l1.mac(er, b1);
            q0.mac(et, b0.square().sub(b0));
            q1.mac(et, b1.square().sub(b1));
            d2.mac(et, b1.sub(b0).square());
        }
        black_box((l0.reduce(), l1.reduce(), q0.reduce(), q1.reduce(), d2.reduce()));
    });
    println!("KB dev_sc2_r7_seg variant=old_scalar ns_per_pair={:.2}", ns_r7_old / np7 as f64);

    let ns_r7_ilp = run_best(reps, || {
        black_box(r7_seg_ilp::<Pa>(
            black_box(&src7),
            4 * np7,
            r,
            omr,
            &mut dst7,
            0,
            0,
            np7,
            &rho_lo,
            &tau_lo,
            mask,
        ));
    });
    println!("KB dev_sc2_r7_seg variant=ilp2 ns_per_pair={:.2}", ns_r7_ilp / np7 as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = run_best(reps, || unsafe {
            black_box(crate::sc2_avx512::r7_seg_ifma::<Pa>(
                black_box(&src7),
                4 * np7,
                r,
                omr,
                &mut dst7,
                0,
                0,
                np7,
                &rho_lo,
                &tau_lo,
                mask,
            ));
        });
        println!("KB dev_sc2_r7_seg variant=ifma ns_per_pair={:.2}", ns / np7 as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = run_best(reps, || unsafe {
            black_box(r7_seg_neon::<Pa>(
                black_box(&src7),
                4 * np7,
                r,
                omr,
                &mut dst7,
                0,
                0,
                np7,
                &rho_lo,
                &tau_lo,
                mask,
            ));
        });
        println!("KB dev_sc2_r7_seg variant=neon ns_per_pair={:.2}", ns / np7 as f64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fext::ExtField;
    use crate::field::{F, P};
    use crate::sumcheck_ext::{
        build_byte_lut_ext, build_nibble_lut_ext, eq_table_ext, prove_fused_range_cubic_ext,
        prove_fused_range_cubic_packed_ext, Transcript,
    };
    use crate::xof::Shake256;

    #[test]
    fn sc2_single_pass_r4_and_dense_kernels_differential() {
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-r4-neon-ilp-diff");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));

        // 1. Direct Round-4 segment kernel differential check on worst-case (`P - 1`, `u64::MAX`,
        //    `0`, odd `j_start`, odd `seg_end`, `< 512` and `>= 512` segments).
        let challenges: [Fq4; 4] = [
            top,
            Fq4::sample_uniform(&mut xof),
            Fq4::from_base_coeffs(F(P - 1), F(0), F(1 << 32), F(P - 2)),
            Fq4::sample_uniform(&mut xof),
        ];
        let eq4 = eq_table_ext(&challenges);
        let lut_lo = build_byte_lut_ext(&eq4[0..8]);
        let lut_hi = build_byte_lut_ext(&eq4[8..16]);
        let w_nib: [[Fq4; 16]; 4] = [
            build_nibble_lut_ext(&eq4[0..4]),
            build_nibble_lut_ext(&eq4[4..8]),
            build_nibble_lut_ext(&eq4[8..12]),
            build_nibble_lut_ext(&eq4[12..16]),
        ];

        let n_pairs = 600usize;
        let plane: Vec<u64> = (0..n_pairs.div_ceil(2))
            .map(|i| match i % 9 {
                0 => 0,
                1 => u64::MAX,
                2 => 0xffff_0000_0000_ffff,
                _ => {
                    let mut b = [0u8; 8];
                    xof.squeeze(&mut b);
                    u64::from_le_bytes(b)
                }
            })
            .collect();
        let mask = 511usize;
        let rho_lo: Vec<Fq4> = (0..=mask)
            .map(|i| if i % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();
        let tau_lo: Vec<Fq4> = (0..=mask)
            .map(|i| if i % 6 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
            .collect();

        type Pa = <Fq4 as ExtField>::ProdAcc;
        for (j_start, seg_end) in [(0usize, 1usize), (1, 8), (3, 37), (1, 511), (0, 512), (513, 599)] {
            let mut wl0 = Pa::default();
            let mut wq0 = Pa::default();
            let mut wd2 = Pa::default();
            for j in j_start..seg_end {
                let pair = ((plane[j >> 1] >> (32 * (j & 1))) & 0xffff_ffff) as u32;
                if pair != 0 {
                    let h0 = (pair & 0xffff) as usize;
                    let h1 = (pair >> 16) as usize;
                    let lo_idx = j & mask;
                    let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
                    let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
                    wl0.mac(rho_lo[lo_idx], b0);
                    wq0.mac(tau_lo[lo_idx], b0.square().sub(b0));
                    wd2.mac(tau_lo[lo_idx], b1.sub(b0).square());
                }
            }
            let want = (wl0.reduce(), wq0.reduce(), wd2.reduce());

            let got_ilp = r4_seg_ilp::<Pa>(
                &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &lut_lo, &lut_hi, &w_nib,
            );
            assert_eq!(got_ilp, want, "r4_seg_ilp [{j_start}..{seg_end})");

            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                let got_ifma = unsafe {
                    crate::sc2_avx512::r4_seg_ifma::<Pa>(
                        &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &lut_lo, &lut_hi,
                    )
                };
                assert_eq!(got_ifma, want, "r4_seg_ifma [{j_start}..{seg_end})");
            }
            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_bmi2_adx_allowed() {
                let got_avx2 = unsafe {
                    crate::sc2_avx2::r4_seg_avx2_soa::<Pa>(
                        &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &lut_lo, &lut_hi,
                    )
                };
                assert_eq!(got_avx2, want, "r4_seg_avx2_soa [{j_start}..{seg_end})");
            }
            #[cfg(target_arch = "aarch64")]
            {
                let got_neon = unsafe {
                    r4_seg_neon::<Pa>(
                        &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &lut_lo, &lut_hi, &w_nib,
                    )
                };
                assert_eq!(got_neon, want, "r4_seg_neon [{j_start}..{seg_end})");
            }
        }

        // 1b. Direct Round-3 segment kernel differential check (`l0, q0, d2 - q1`) on worst-case inputs.
        {
            let eq3 = eq_table_ext(&challenges[..3]);
            let v_lo = build_nibble_lut_ext(&eq3[0..4]);
            let v_hi = build_nibble_lut_ext(&eq3[4..8]);
            let lut8 = build_byte_lut_ext(&eq3);
            let mut lut8_q = [Fq4::ZERO; 256];
            for b in 1..255 {
                lut8_q[b] = lut8[b].mul(lut8[b].sub(Fq4::ONE));
            }
            const NIBBLE_TRI_OFF: [usize; 16] =
                [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];
            let mut prod_ll = [Fq4::ZERO; 120];
            let mut prod_hh = [Fq4::ZERO; 120];
            for b in 1..16 {
                let row = NIBBLE_TRI_OFF[b];
                for a in 1..=b {
                    prod_ll[row + a - 1] = v_lo[a].mul(v_lo[b]);
                    prod_hh[row + a - 1] = v_hi[a].mul(v_hi[b]);
                }
            }
            let mut prod_lh = [Fq4::ZERO; 256];
            for lo in 1..16 {
                for hi_n in 1..16 {
                    prod_lh[(lo << 4) | hi_n] = v_lo[lo].mul(v_hi[hi_n]);
                }
            }
            for (j_start, seg_end) in [(0usize, 1usize), (1, 17), (3, 511), (0, 512)] {
                let mut wl0 = Pa::default();
                let mut wq0 = Pa::default();
                let mut wq1 = Pa::default();
                let mut wd2 = Pa::default();
                for j in j_start..seg_end {
                    let pair = ((plane[j >> 2] >> (16 * (j & 3))) & 0xffff) as usize;
                    if pair != 0 {
                        let b0 = pair & 0xff;
                        let b1 = pair >> 8;
                        let lo_idx = j & mask;
                        if b0 != 0 {
                            wl0.mac(rho_lo[lo_idx], lut8[b0]);
                            if b0 != 255 {
                                wq0.mac(tau_lo[lo_idx], lut8_q[b0]);
                            }
                        }
                        if b1 != 0 && b1 != 255 {
                            wq1.mac(tau_lo[lo_idx], lut8_q[b1]);
                        }
                        if b0 != b1 {
                            wd2.mac(tau_lo[lo_idx], lut8[b1].sub(lut8[b0]).square());
                        }
                    }
                }
                let want = (wl0.reduce(), wq0.reduce(), wd2.reduce().sub(wq1.reduce()));

                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::avx512_allowed() {
                    let mut sc = crate::sc2_avx512::R3ZmmScratch::new();
                    let got = unsafe {
                        crate::sc2_avx512::r3_seg_avx512::<Pa>(
                            &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &v_lo, &v_hi,
                            &lut8_q, &prod_ll, &prod_hh, &prod_lh, &mut sc,
                        )
                    };
                    assert_eq!(got, want, "r3_seg_avx512 [{j_start}..{seg_end})");
                }
                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_bmi2_adx_allowed() {
                    let mut sc = crate::sc2_avx2::R3YmmScratch::new();
                    let got = unsafe {
                        crate::sc2_avx2::r3_seg_avx2::<Pa>(
                            &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &v_lo, &v_hi,
                            &lut8_q, &prod_ll, &prod_hh, &prod_lh, &mut sc,
                        )
                    };
                    assert_eq!(got, want, "r3_seg_avx2 [{j_start}..{seg_end})");
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let mut sc = R3NeonScratch::new();
                    let got = unsafe {
                        r3_seg_neon(
                            &plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &v_lo, &v_hi,
                            &lut8_q, &prod_ll, &prod_hh, &prod_lh, &mut sc,
                        )
                    };
                    assert_eq!(got, want, "r3_seg_neon [{j_start}..{seg_end})");
                }
            }
        }

        // 2. End-to-end `prove_fused_range_cubic_packed_ext` differential check against the
        //    unpacked reference prover (`prove_fused_range_cubic_ext`) and AArch64 `Old` / `Ilp` /
        //    `Neon` (covering R0..R17+, `lo_bits >= 12.min(rem_vars)` single-segment SIMD through
        //    the final small-`rem_vars` rounds, long all-zero redacted runs, odd `m_w`, `P - 1`,
        //    `u64::MAX`, and threads 1, 3, 16).
        for &(num_vars, m_w, n_planes) in &[
            (10usize, 701usize, 3usize),
            (16, 45_123, 2),
            (17, 98_305, 3),
        ] {
            let n_words = m_w.div_ceil(64);
            let planes: Vec<Vec<u64>> = (0..n_planes)
                .map(|l| {
                    let mut v: Vec<u64> = (0..n_words)
                        .map(|i| {
                            // Include contiguous 64-word all-zero runs to exercise R6/R7+ zero-skip paths.
                            if (64..128).contains(&(i % 256)) {
                                return 0;
                            }
                            match (l + i) % 11 {
                                0 => 0,
                                1 => u64::MAX,
                                _ => {
                                    let mut b = [0u8; 8];
                                    xof.squeeze(&mut b);
                                    u64::from_le_bytes(b)
                                }
                            }
                        })
                        .collect();
                    let rem = m_w % 64;
                    if rem != 0 {
                        if let Some(last) = v.last_mut() {
                            *last &= (1u64 << rem) - 1;
                        }
                    }
                    v
                })
                .collect();
            let weights: Vec<u64> = (0..n_planes).map(|l| 1u64 << l).collect();
            let rho_w: Vec<Fq4> = (0..num_vars)
                .map(|i| if i % 4 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let tau_w: Vec<Fq4> = (0..num_vars)
                .map(|i| if i % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let gamma = top;
            let beta = Fq4::sample_uniform(&mut xof);

            let compact_planes: Vec<Vec<u8>> = (0..n_planes)
                .map(|l| (0..m_w).map(|i| ((planes[l][i / 64] >> (i % 64)) & 1) as u8).collect())
                .collect();
            let want = {
                let mut tr = Transcript::new(b"sc2-diff");
                prove_fused_range_cubic_ext(
                    &compact_planes, m_w, num_vars, &weights, &rho_w, &tau_w, gamma, beta, &mut tr,
                    1,
                )
            };

            for th in [1usize, 3, 16] {
                let mut tr = Transcript::new(b"sc2-diff");
                let got = prove_fused_range_cubic_packed_ext(
                    &planes, m_w, num_vars, &weights, &rho_w, &tau_w, gamma, beta, &mut tr, th,
                );
                assert_eq!(got.0, want.0, "nv={num_vars} th={th} proof");
                assert_eq!((&got.1, &got.2), (&want.1, &want.2), "nv={num_vars} th={th} finals");

                #[cfg(target_arch = "x86_64")]
                crate::simd::with_no_avx512_env(Some("1"), || {
                    let mut tr2 = Transcript::new(b"sc2-diff");
                    let g2 = prove_fused_range_cubic_packed_ext(
                        &planes, m_w, num_vars, &weights, &rho_w, &tau_w, gamma, beta, &mut tr2, th,
                    );
                    assert_eq!((&g2.0, &g2.1, &g2.2), (&want.0, &want.1, &want.2));
                });

                #[cfg(target_arch = "aarch64")]
                for mode in [A64Sc2DenseMode::Old, A64Sc2DenseMode::Ilp, A64Sc2DenseMode::Neon] {
                    with_a64_sc2_dense_mode(mode, || {
                        let mut tr_m = Transcript::new(b"sc2-diff");
                        let gm = prove_fused_range_cubic_packed_ext(
                            &planes, m_w, num_vars, &weights, &rho_w, &tau_w, gamma, beta,
                            &mut tr_m, th,
                        );
                        assert_eq!(gm.0, want.0, "a64 {mode:?} nv={num_vars} th={th} proof");
                        assert_eq!(
                            (&gm.1, &gm.2),
                            (&want.1, &want.2),
                            "a64 {mode:?} nv={num_vars} th={th} finals"
                        );
                    });
                }
            }
        }
    }
}
