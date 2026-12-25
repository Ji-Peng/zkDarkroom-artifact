//! Streaming prover of the block-and-frequency-weighted fused cubic `SC2` over bit-packed planes.
//!
//! The statement is the one of the dense reference prover in the parent module: over
//! `y = (f, blk)` (`f` the 6 frequency bits, `blk` the block index) and planes `l`,
//! `sum_l er(blk) U_l(ch(blk), f) b_l(y) + gamma eq(tau, y) beta^l b_l(y) (b_l(y) - 1)`.
//! Every round polynomial, challenge and final plane value equals the reference exactly; only
//! the order of the field operations differs, which leaves every canonical value unchanged.
//!
//! Frequency rounds. The linear part is a 64-entry sum-check per plane and class over the
//! aggregates `A_l[ch][f] = sum_{blk of class ch} er(blk) b_l(blk, f)`, read from per-plane byte
//! histograms. In round `k` the booleanity sum depends on each word only through its groups of
//! `2^(k+1)` bits: with the earlier variables bound to `sigma`, a group with halves `lo`, `hi`
//! takes the value `b(X) = (1 - X) T(lo) + X T(hi)`, `T` the subset sum of `eq(sigma_<k, .)`
//! over the set bits of the half, and contributes `w (b(X)^2 - b(X))` with the word weight
//! `w = gamma eq(tau_hi, blk) beta^l`.
//! - Rounds 0, 1 and 2 have groups inside one byte: they read the byte histograms
//!   `H[pos][byte] = sum_l beta^l sum_{words with byte pos = byte} gamma eq(tau_hi, blk)`.
//! - Round 3 (groups = 16-bit chunks, halves = bytes) takes the squares and the linear terms of
//!   both halves from `H` and the cross sums `sum w T(lo) T(hi)` from one pass over the words.
//! - Round 4 (halves = chunks) gets the squares of the chunk values from the round-3 sums
//!   (`T4(c) = (1 - sigma_3) T3(lo) + sigma_3 T3(hi)`) and its two cross sums from one pass;
//!   round 5 gets its squares from the round-4 sums and its one cross sum from one more pass.
//!   The plane weight `beta^l` sits in per-plane copies of the byte tables. On x86 with
//!   AVX-512IFMA the three cross passes run eight blocks at a time; on AArch64 NEON they run two
//!   blocks at a time.
//!
//! Block rounds. From round 6 on every (block, plane) has one value
//! `b_l(sigma_0..5, blk) = sum_f eq(sigma_0..5, f) b_l(blk, f)`, a sum of eight byte-table
//! entries. Round 6 stores compact 32-byte `Fq4` byte tables (`64 KiB` `dtab` + `192 KiB` per
//! plane) and tiles plane-outer over L2-resident tiles of `64` block pairs (`128` blocks) so each
//! plane's `256 KiB` table set stays hot in 1 MiB L2 instead of streaming `8.65 MiB` per pair;
//! later rounds fold rows of the plane values and linear columns with SIMD/ILP lerps and products.

use super::*;

/// AArch64 kernel selection for block-weighted `SC2`.
///
/// Selects `Neon` on iterative-multiplier cores (`cfg(zkd_slow_mul64)`) and `Ilp` otherwise.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum A64Sc2BwMode {
    #[cfg(test)]
    Old,
    Ilp,
    Neon,
}

#[cfg(all(target_arch = "aarch64", test))]
thread_local! {
    static TEST_A64_SC2_BW_MODE: std::cell::Cell<Option<A64Sc2BwMode>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(target_arch = "aarch64", test))]
pub(crate) fn with_a64_sc2_bw_mode<R>(mode: A64Sc2BwMode, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<A64Sc2BwMode>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_A64_SC2_BW_MODE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_A64_SC2_BW_MODE.with(|c| c.replace(Some(mode)));
    let _g = Guard(prev);
    f()
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn a64_sc2_bw_mode() -> A64Sc2BwMode {
    #[cfg(test)]
    if let Some(m) = TEST_A64_SC2_BW_MODE.with(|c| c.get()) {
        return m;
    }
    if cfg!(zkd_slow_mul64) {
        A64Sc2BwMode::Neon
    } else {
        A64Sc2BwMode::Ilp
    }
}

/// Multiplication-free evaluation of `sum w (b(X)^2 - b(X))` at `X = 0..3` from
/// `(s00, s01, s11, s0, s1)` via constant second differences (`10` additions/subtractions).
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn bool_line4_fast(s00: Fq4, s01: Fq4, s11: Fq4, s0: Fq4, s1: Fq4) -> [Fq4; 4] {
    let g0 = s00.sub(s0);
    let g1 = s11.sub(s1);
    let d2 = s00.sub(s01).add(s11.sub(s01));
    let two_d2 = d2.add(d2);
    let dg1 = g1.sub(g0).add(two_d2);
    let g2 = g1.add(dg1);
    let g3 = g2.add(dg1.add(two_d2));
    [g0, g1, g2, g3]
}

/// Reconstruct the degree-3 booleanity round evaluations `[st(0), st(1), st(2), st(3)]` from
/// pair-weighted sums `(s0, sd)` and optional `s1` (derived from `st_running` when `tau_k != 0`).
#[inline]
fn finish_blockw_bool_round(
    s0: Fq4,
    s1_direct: Option<Fq4>,
    sd: Fq4,
    tau_k: Fq4,
    st_running: Fq4,
) -> [Fq4; 4] {
    let s1 = match s1_direct {
        Some(v) => v,
        None => derive_eval_at_1(st_running, s0, tau_k),
    };
    let two_sd = sd.add(sd);
    let dg1 = s1.sub(s0).add(two_sd);
    let g2 = s1.add(dg1);
    let g3 = g2.add(dg1.add(two_sd));
    let e0 = Fq4::ONE.sub(tau_k);
    let e1 = tau_k;
    let de = e1.sub(e0);
    let e2 = e1.add(de);
    let e3 = e2.add(de);
    [e0.mul(s0), e1.mul(s1), e2.mul(g2), e3.mul(g3)]
}

/// Linear extrapolation at `x in {0, 2, 3}` (`x = 1` derived from running linear sum).
#[inline(always)]
fn line023(a: Fq4, b: Fq4) -> [Fq4; 3] {
    let d = b.sub(a);
    let p2 = b.add(d);
    [a, p2, p2.add(d)]
}

/// `F_{q^4}` element in 32-bit split form: lane `2 i` holds the low and lane `2 i + 1` the high
/// 32 bits of coordinate `i`. Lane-wise sums of up to `2^32` such values do not overflow.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Lz([u64; 8]);

impl Lz {
    const ZERO: Lz = Lz([0; 8]);

    #[inline(always)]
    fn of(x: Fq4) -> Lz {
        const M: u64 = 0xffff_ffff;
        let c = [x.c0.c0.0, x.c0.c1.0, x.c1.c0.0, x.c1.c1.0];
        Lz([c[0] & M, c[0] >> 32, c[1] & M, c[1] >> 32, c[2] & M, c[2] >> 32, c[3] & M, c[3] >> 32])
    }

    #[inline(always)]
    fn add(&mut self, o: &Lz) {
        for i in 0..8 {
            self.0[i] += o.0[i];
        }
    }

    /// Canonical value of a sum of at most 16 split values (every coordinate below `2^68`).
    #[inline(always)]
    fn reduce_short(&self) -> Fq4 {
        const EPS: u64 = (1u64 << 32) + 31;
        let c = |i: usize| {
            let (lo, hi) = (self.0[2 * i], self.0[2 * i + 1]);
            debug_assert!(lo < 1 << 36 && hi < 1 << 36);
            // x = lo + hi 2^32 = s + top 2^64 with top < 16, and 2^64 = EPS (mod P).
            let (s, c0) = lo.overflowing_add(hi << 32);
            let top = (hi >> 32) + u64::from(c0);
            let (s, c1) = s.overflowing_add(top * EPS);
            let s = if c1 { s + EPS } else { s };
            F(if s >= crate::field::P { s - crate::field::P } else { s })
        };
        Fq4::from_base_coeffs(c(0), c(1), c(2), c(3))
    }

    /// Canonical value of the accumulated sum.
    #[inline(always)]
    fn reduce(&self) -> Fq4 {
        let c = |i: usize| F(reduce128_pub((self.0[2 * i] as u128) + ((self.0[2 * i + 1] as u128) << 32)));
        Fq4::from_base_coeffs(c(0), c(1), c(2), c(3))
    }
}

#[inline(always)]
fn byte_of(w: u64, pos: usize) -> usize {
    ((w >> (8 * pos)) & 0xff) as usize
}

/// `scale * eq_table_ext(rho)`, built in parallel from a low and a high half table.
fn eq_table_scaled_par(rho: &[Fq4], scale: Fq4, threads: usize) -> Vec<Fq4> {
    let n = rho.len();
    let k = n / 2;
    let lo_len = 1usize << k;
    let mut lo = eq_table_ext(&rho[..k]);
    for e in &mut lo {
        *e = e.mul(scale);
    }
    let hi = eq_table_ext(&rho[k..]);
    let mut out = vec![Fq4::ZERO; 1usize << n];
    let (lo_r, hi_r) = (&lo, &hi);
    crate::pool::par_chunks_mut(threads, &mut out, 1 << 14, |ci, o| {
        let base = ci << 14;
        if lo_len < 8 {
            for (j, x) in o.iter_mut().enumerate() {
                let i = base + j;
                *x = lo_r[i & (lo_len - 1)].mul(hi_r[i >> k]);
            }
        } else {
            let mut done = 0usize;
            while done < o.len() {
                let i = base + done;
                let lo_idx = i & (lo_len - 1);
                let hi_idx = i >> k;
                let run = (o.len() - done).min(lo_len - lo_idx);
                crate::develop::qeq_scale_run(
                    &lo_r[lo_idx..lo_idx + run],
                    &mut o[done..done + run],
                    hi_r[hi_idx],
                );
                done += run;
            }
        }
    });
    out
}

/// Unreduced 2-lane Karatsuba-9 tile cell (`<= 256` planes) for plane-outer NEON cross sums.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct RawKara2 {
    cl: [core::arch::aarch64::uint64x2_t; 9],
    ch: [core::arch::aarch64::uint64x2_t; 9],
    count: u32,
}

#[cfg(target_arch = "aarch64")]
impl RawKara2 {
    #[inline(always)]
    unsafe fn zero() -> Self {
        let z = core::arch::aarch64::vdupq_n_u64(0);
        Self { cl: [z; 9], ch: [z; 9], count: 0 }
    }

    #[inline(always)]
    unsafe fn mac_xy(
        &mut self,
        x: crate::fext::neon::Fq4x2,
        y: crate::fext::neon::Fq4x2,
        mask32: core::arch::aarch64::uint64x2_t,
        v_eps: core::arch::aarch64::uint64x2_t,
    ) {
        use crate::fext::neon::{kara9_splits, mul_wide_u64x2, wide_to_lh};
        use core::arch::aarch64::vaddq_u64;
        let pa = kara9_splits(x, v_eps);
        let qb = kara9_splits(y, v_eps);
        if self.count == 0 {
            for k in 0..9 {
                let (lo, hi) = mul_wide_u64x2(pa[k], qb[k], mask32);
                let (l, h) = wide_to_lh(lo, hi, mask32);
                self.cl[k] = l;
                self.ch[k] = h;
            }
        } else {
            for k in 0..9 {
                let (lo, hi) = mul_wide_u64x2(pa[k], qb[k], mask32);
                let (l, h) = wide_to_lh(lo, hi, mask32);
                self.cl[k] = vaddq_u64(self.cl[k], l);
                self.ch[k] = vaddq_u64(self.ch[k], h);
            }
        }
        self.count += 1;
    }
}

/// 2-block AArch64 NEON plane-outer L1D-tiled cross-sum kernel for frequency rounds `R3`..`R5`.
///
/// Tiles `32` 2-block groups (`64` blocks) so each plane's byte LUT (`8..32 KiB`) and the tile
/// accumulators stay resident in L1D while keeping live register pressure to a single `(x, y)`
/// Karatsuba product with zero stack spills.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn sc2_cross_sums_neon<const M: usize, const NX: usize, const NY: usize>(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    xpos: &[[usize; NX]; M],
    ypos: &[[usize; NY]; M],
    xt: &[&[Fq4]],
    yt: &[&[Fq4]],
    et: &[Fq4],
) -> [Fq4; M] {
    use crate::develop::develop_sc1::load_fq4x2_ptrs;
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    const TILE_G2: usize = 16;
    debug_assert!(planes.len() <= 256 && (blk_hi - blk_lo).is_multiple_of(2));
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);

    let xmask: [u64; M] =
        core::array::from_fn(|m| (0..NX).fold(0u64, |a, j| a | (0xffu64 << (8 * xpos[m][j]))));
    let ymask: [u64; M] =
        core::array::from_fn(|m| (0..NY).fold(0u64, |a, j| a | (0xffu64 << (8 * ypos[m][j]))));

    let mut tile_acc = [[RawKara2::zero(); TILE_G2]; M];
    let mut out: [NeonFq4KaraProdAcc2; M] = core::array::from_fn(|_| NeonFq4KaraProdAcc2::new());

    let mut tile_base = blk_lo;
    while tile_base < blk_hi {
        let t_groups = ((blk_hi - tile_base) / 2).min(TILE_G2);
        for m in 0..M {
            for t in 0..t_groups {
                tile_acc[m][t].count = 0;
            }
        }

        for (l, pl) in planes.iter().enumerate() {
            let pl_ptr = pl.as_ptr().add(tile_base);
            for t in 0..t_groups {
                let w0 = *pl_ptr.add(2 * t);
                let w1 = *pl_ptr.add(2 * t + 1);
                if (w0 | w1) == 0 {
                    continue;
                }
                for m in 0..M {
                    let xm = xmask[m];
                    let ym = ymask[m];
                    let act0 = (w0 & xm) != 0 && (w0 & ym) != 0;
                    let act1 = (w1 & xm) != 0 && (w1 & ym) != 0;
                    if !act0 && !act1 {
                        continue;
                    }
                    let base_xt = (l * M + m) * NX;
                    let t0 = xt[base_xt].as_ptr();
                    let mut x = load_fq4x2_ptrs(
                        t0.add(byte_of(w0, xpos[m][0])),
                        t0.add(byte_of(w1, xpos[m][0])),
                    );
                    for j in 1..NX {
                        let tj = xt[base_xt + j].as_ptr();
                        let xj = load_fq4x2_ptrs(
                            tj.add(byte_of(w0, xpos[m][j])),
                            tj.add(byte_of(w1, xpos[m][j])),
                        );
                        x = fq4x2_add(x, xj, v_eps);
                    }
                    let base_yt = m * NY;
                    let u0 = yt[base_yt].as_ptr();
                    let mut y = load_fq4x2_ptrs(
                        u0.add(byte_of(w0, ypos[m][0])),
                        u0.add(byte_of(w1, ypos[m][0])),
                    );
                    for j in 1..NY {
                        let uj = yt[base_yt + j].as_ptr();
                        let yj = load_fq4x2_ptrs(
                            uj.add(byte_of(w0, ypos[m][j])),
                            uj.add(byte_of(w1, ypos[m][j])),
                        );
                        y = fq4x2_add(y, yj, v_eps);
                    }
                    tile_acc[m][t].mac_xy(x, y, mask32, v_eps);
                }
            }
        }

        for t in 0..t_groups {
            let mut any_m = false;
            for m in 0..M {
                if tile_acc[m][t].count > 0 {
                    any_m = true;
                    break;
                }
            }
            if !any_m {
                continue;
            }
            let e = load_fq4x2_ptr(et.as_ptr().add(tile_base + 2 * t));
            for m in 0..M {
                let c = tile_acc[m][t].count;
                if c > 0 {
                    let r = kara9_fold_lh(&tile_acc[m][t].cl, &tile_acc[m][t].ch, c as u64, v_eps);
                    out[m].mac2(e, r, mask32, v_eps);
                }
            }
        }
        tile_base += 2 * t_groups;
    }
    out.map(|a| a.reduce_sum())
}

/// L1D-resident nibble-pair bucketed Round-3 cross-sum kernel for AArch64 NEON.
///
/// Accumulates `et_hi[blk]` into `ll[120]`, `hh[120]`, `lh[256]` (`31.7 KiB` total) over
/// L2-resident `16,384`-block tiles (`512 KiB` of `et_hi`), eliminating `Fq4` multiplications
/// from the inner block loop and removing per-plane `v3s` byte tables.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn r3_cross_sums_bucket_neon(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    beta_pows: &[Fq4],
    prod_ll: &[Fq4; 120],
    prod_hh: &[Fq4; 120],
    prod_lh: &[Fq4; 256],
    et: &[Fq4],
) -> [Fq4; 4] {
    use crate::develop::develop_sc1::load_fq4x2_ptrs;
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    use super::sc2_neon::{
        neon_add_bucket, neon_bucket_reduce_if_nonzero, neon_from_fq4, neon_zero_bucket,
        NeonBucket,
    };
    const NIBBLE_TRI_OFF: [usize; 16] =
        [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];
    const BLK_TILE: usize = 16_384;

    #[inline(always)]
    fn tri_nib(a: usize, b: usize) -> usize {
        if a <= b {
            NIBBLE_TRI_OFF[b] + a - 1
        } else {
            NIBBLE_TRI_OFF[a] + b - 1
        }
    }

    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let mut ll: Box<[NeonBucket; 120]> =
        vec![NeonBucket::ZERO; 120].into_boxed_slice().try_into().ok().unwrap();
    let mut hh: Box<[NeonBucket; 120]> =
        vec![NeonBucket::ZERO; 120].into_boxed_slice().try_into().ok().unwrap();
    let mut lh: Box<[NeonBucket; 256]> =
        vec![NeonBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap();
    let mut out = [Fq4::ZERO; 4];

    let mut tile_lo = blk_lo;
    while tile_lo < blk_hi {
        let tile_hi = (tile_lo + BLK_TILE).min(blk_hi);
        for (l, pl) in planes.iter().enumerate() {
            let bp = beta_pows[l];
            let pl_ptr = pl.as_ptr();
            let et_ptr = et.as_ptr();
            for g in 0..4 {
                for b in ll.iter_mut() {
                    neon_zero_bucket(b);
                }
                for b in hh.iter_mut() {
                    neon_zero_bucket(b);
                }
                for b in lh.iter_mut() {
                    neon_zero_bucket(b);
                }
                let shift = 16 * g;
                let mut any = false;
                for blk in tile_lo..tile_hi {
                    let c = (*pl_ptr.add(blk) >> shift) & 0xffff;
                    let a = (c & 0xff) as usize;
                    let b = (c >> 8) as usize;
                    if a == 0 || b == 0 {
                        continue;
                    }
                    any = true;
                    let ev = neon_from_fq4(et_ptr.add(blk));
                    let (alo, ahi) = (a & 0xf, a >> 4);
                    let (blo, bhi) = (b & 0xf, b >> 4);
                    if alo != 0 && blo != 0 {
                        neon_add_bucket(ll.as_mut_ptr().add(tri_nib(alo, blo)), ev);
                    }
                    if ahi != 0 && bhi != 0 {
                        neon_add_bucket(hh.as_mut_ptr().add(tri_nib(ahi, bhi)), ev);
                    }
                    if alo != 0 && bhi != 0 {
                        neon_add_bucket(lh.as_mut_ptr().add((alo << 4) | bhi), ev);
                    }
                    if blo != 0 && ahi != 0 {
                        neon_add_bucket(lh.as_mut_ptr().add((blo << 4) | ahi), ev);
                    }
                }
                if !any {
                    continue;
                }
                let mut acc = NeonFq4KaraProdAcc2::new();
                let mut p_lut = Fq4::ZERO;
                let mut p_val = Fq4::ZERO;
                let mut has_pending = false;
                let mut push_term = |lut: Fq4, val: Fq4| {
                    if has_pending {
                        acc.mac2(
                            load_fq4x2_ptrs(&p_lut, &lut),
                            load_fq4x2_ptrs(&p_val, &val),
                            mask32,
                            v_eps,
                        );
                        has_pending = false;
                    } else {
                        p_lut = lut;
                        p_val = val;
                        has_pending = true;
                    }
                };
                for idx in 0..120 {
                    if let Some(v) = neon_bucket_reduce_if_nonzero(&ll[idx], v_eps) {
                        push_term(prod_ll[idx], v);
                    }
                }
                for idx in 0..120 {
                    if let Some(v) = neon_bucket_reduce_if_nonzero(&hh[idx], v_eps) {
                        push_term(prod_hh[idx], v);
                    }
                }
                for lo_n in 1..16 {
                    let row = lo_n << 4;
                    for hi_n in 1..16 {
                        let idx = row | hi_n;
                        if let Some(v) = neon_bucket_reduce_if_nonzero(&lh[idx], v_eps) {
                            push_term(prod_lh[idx], v);
                        }
                    }
                }
                let mut sum_lg = acc.reduce_sum();
                if has_pending {
                    sum_lg = sum_lg.add(p_lut.mul(p_val));
                }
                out[g] = out[g].add(bp.mul(sum_lg));
            }
        }
        tile_lo = tile_hi;
    }
    out
}

/// Compact nibble-LUT Round-5 cross-sum kernel for AArch64 NEON (`12.9 KiB` L1D working set:
/// `4 KiB` `et5_nib` + `4 KiB` `et5s_nib[l]` + `4.9 KiB` `tile_acc`).
#[cfg(target_arch = "aarch64")]
unsafe fn sc2_cross_sums_r5_nib_neon(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    et5s_nib: &[[[Fq4; 16]; 8]],
    et5_nib: &[[Fq4; 16]; 8],
    et: &[Fq4],
) -> Fq4 {
    use crate::develop::develop_sc1::load_fq4x2_ptrs;
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    const TILE_G2: usize = 16;
    debug_assert!(planes.len() <= 256 && (blk_hi - blk_lo).is_multiple_of(2));
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);

    let mut tile_acc = [RawKara2::zero(); TILE_G2];
    let mut out = NeonFq4KaraProdAcc2::new();

    let mut tile_base = blk_lo;
    while tile_base < blk_hi {
        let t_groups = ((blk_hi - tile_base) / 2).min(TILE_G2);
        for acc in tile_acc.iter_mut().take(t_groups) {
            acc.count = 0;
        }
        for (l, pl) in planes.iter().enumerate() {
            let pl_ptr = pl.as_ptr().add(tile_base);
            let xt = &et5s_nib[l];
            for t in 0..t_groups {
                let w0 = *pl_ptr.add(2 * t);
                let w1 = *pl_ptr.add(2 * t + 1);
                let act0 = (w0 & 0xffff_ffff) != 0 && (w0 >> 32) != 0;
                let act1 = (w1 & 0xffff_ffff) != 0 && (w1 >> 32) != 0;
                if !act0 && !act1 {
                    continue;
                }
                let mut x = load_fq4x2_ptrs(
                    xt[0].as_ptr().add((w0 & 0xf) as usize),
                    xt[0].as_ptr().add((w1 & 0xf) as usize),
                );
                for n in 1..8 {
                    let s = 4 * n;
                    let xn = load_fq4x2_ptrs(
                        xt[n].as_ptr().add(((w0 >> s) & 0xf) as usize),
                        xt[n].as_ptr().add(((w1 >> s) & 0xf) as usize),
                    );
                    x = fq4x2_add(x, xn, v_eps);
                }
                let mut y = load_fq4x2_ptrs(
                    et5_nib[0].as_ptr().add(((w0 >> 32) & 0xf) as usize),
                    et5_nib[0].as_ptr().add(((w1 >> 32) & 0xf) as usize),
                );
                for n in 1..8 {
                    let s = 32 + 4 * n;
                    let yn = load_fq4x2_ptrs(
                        et5_nib[n].as_ptr().add(((w0 >> s) & 0xf) as usize),
                        et5_nib[n].as_ptr().add(((w1 >> s) & 0xf) as usize),
                    );
                    y = fq4x2_add(y, yn, v_eps);
                }
                tile_acc[t].mac_xy(x, y, mask32, v_eps);
            }
        }
        for t in 0..t_groups {
            let c = tile_acc[t].count;
            if c > 0 {
                let e = load_fq4x2_ptr(et.as_ptr().add(tile_base + 2 * t));
                let r = kara9_fold_lh(&tile_acc[t].cl, &tile_acc[t].ch, c as u64, v_eps);
                out.mac2(e, r, mask32, v_eps);
            }
        }
        tile_base += 2 * t_groups;
    }
    out.reduce_sum()
}

/// Plane-outer L1D-tiled generic `ExtProdAcc` cross-sum kernel (`64`-block tiles).
#[allow(clippy::too_many_arguments)]
fn sc2_cross_sums_ilp<Pa: ExtProdAcc<Fq4>, const M: usize, const NX: usize, const NY: usize>(
    planes: &[&[u64]],
    blk_lo: usize,
    blk_hi: usize,
    xpos: &[[usize; NX]; M],
    ypos: &[[usize; NY]; M],
    xt: &[&[Fq4]],
    yt: &[&[Fq4]],
    et: &[Fq4],
) -> [Fq4; M] {
    const TILE_BLK: usize = 64;
    let xmask: [u64; M] =
        core::array::from_fn(|m| (0..NX).fold(0u64, |a, j| a | (0xffu64 << (8 * xpos[m][j]))));
    let ymask: [u64; M] =
        core::array::from_fn(|m| (0..NY).fold(0u64, |a, j| a | (0xffu64 << (8 * ypos[m][j]))));
    let mut tile_y = [[Pa::default(); TILE_BLK]; M];
    let mut tile_any = [[false; TILE_BLK]; M];
    let mut out = [Pa::default(); M];

    let mut tile_base = blk_lo;
    while tile_base < blk_hi {
        let tlen = (blk_hi - tile_base).min(TILE_BLK);
        for m in 0..M {
            for t in 0..tlen {
                tile_any[m][t] = false;
            }
        }
        for (l, pl) in planes.iter().enumerate() {
            let sl = &pl[tile_base..tile_base + tlen];
            for (t, &w) in sl.iter().enumerate() {
                if w == 0 {
                    continue;
                }
                for m in 0..M {
                    if (w & xmask[m]) == 0 || (w & ymask[m]) == 0 {
                        continue;
                    }
                    let base_xt = (l * M + m) * NX;
                    let mut vx = xt[base_xt][byte_of(w, xpos[m][0])];
                    for j in 1..NX {
                        vx = vx.add(xt[base_xt + j][byte_of(w, xpos[m][j])]);
                    }
                    let base_yt = m * NY;
                    let mut vy = yt[base_yt][byte_of(w, ypos[m][0])];
                    for j in 1..NY {
                        vy = vy.add(yt[base_yt + j][byte_of(w, ypos[m][j])]);
                    }
                    if !tile_any[m][t] {
                        tile_y[m][t] = Pa::default();
                        tile_any[m][t] = true;
                    }
                    tile_y[m][t].mac(vx, vy);
                }
            }
        }
        for t in 0..tlen {
            let e = et[tile_base + t];
            for m in 0..M {
                if tile_any[m][t] {
                    out[m].mac(e, tile_y[m][t].reduce());
                }
            }
        }
        tile_base += tlen;
    }
    out.map(|a| a.reduce())
}

/// Cross sums of the blocks `[lo, start)` with the 8-wide IFMA, 2-wide NEON, or plane-outer ILP
/// kernel; the caller sums `[start, hi)`.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_bw_enabled() -> bool {
    static ALLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_ok = *ALLOW.get_or_init(|| {
        std::env::var("ZKD_NO_AVX2_BLOCKW").map_or(true, |v| v != "1")
    });
    env_ok && crate::simd::avx2_bmi2_adx_allowed()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn ifma_bw_enabled() -> bool {
    #[cfg(all(
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        crate::simd::ifma_allowed()
    }
    #[cfg(any(
        feature = "no-avx512",
        all(target_feature = "avx2", not(target_feature = "avx512f"))
    ))]
    {
        false
    }
}

fn cross_sums_fast<const M: usize, const NX: usize, const NY: usize>(
    planes: &[&[u64]],
    lo: usize,
    hi: usize,
    xpos: &[[usize; NX]; M],
    ypos: &[[usize; NY]; M],
    xt: &[&[Fq4]],
    yt: &[&[Fq4]],
    et: &[Fq4],
) -> ([Fq4; M], usize) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() && planes.len() <= 33 {
        let mid = lo + (hi - lo) / 8 * 8;
        // SAFETY: AVX-512F and AVX-512IFMA are available, every table has 256 entries, the
        // planes and `et` cover `[lo, mid)` and `mid - lo` is a multiple of 8.
        let s = unsafe {
            crate::sc2_avx512::sc2_cross_sums_ifma::<M, NX, NY>(
                planes, lo, mid, xpos, ypos, xt, yt, et,
            )
        };
        return (s, mid);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_bw_enabled() && planes.len() <= 33 {
        let mid = lo + (hi - lo) / 4 * 4;
        // SAFETY: AVX2 + BMI2 + ADX are available, every table has 256 entries, the planes
        // and `et` cover `[lo, mid)` and `mid - lo` is a multiple of 4.
        let s = unsafe {
            crate::sc2_avx2::sc2_cross_sums_avx2::<M, NX, NY>(
                planes, lo, mid, xpos, ypos, xt, yt, et,
            )
        };
        return (s, mid);
    }
    #[cfg(target_arch = "aarch64")]
    match a64_sc2_bw_mode() {
        #[cfg(test)]
        A64Sc2BwMode::Old => return ([Fq4::ZERO; M], lo),
        A64Sc2BwMode::Neon if planes.len() <= 256 => {
            let mid = lo + (hi - lo) / 2 * 2;
            // SAFETY: NEON is mandatory on AArch64 and `[lo, mid)` has even length within bounds.
            let s = unsafe {
                sc2_cross_sums_neon::<M, NX, NY>(planes, lo, mid, xpos, ypos, xt, yt, et)
            };
            return (s, mid);
        }
        A64Sc2BwMode::Ilp | A64Sc2BwMode::Neon => {}
    }
    let s = sc2_cross_sums_ilp::<<Fq4 as ExtField>::ProdAcc, M, NX, NY>(
        planes, lo, hi, xpos, ypos, xt, yt, et,
    );
    (s, hi)
}

/// Decode one `u64` word from an 8 x 256 `Fq4` byte LUT (`w == 0` -> `Fq4::ZERO`).
#[inline(always)]
fn decode_word_compact(w: u64, dtab: &[[Fq4; 256]; 8]) -> Fq4 {
    if w == 0 {
        return Fq4::ZERO;
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512_allowed() {
        // SAFETY: `avx512_allowed()` verified AVX-512F.
        return unsafe { crate::sc2_avx512::decode_word_avx512(w, dtab) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe { crate::sc2_avx2::decode_word_avx2(w, dtab) };
    }
    #[cfg(target_arch = "aarch64")]
    if a64_sc2_bw_mode() == A64Sc2BwMode::Neon {
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe {
            super::sc2_neon::decode_word_neon(
                w,
                dtab,
                core::arch::aarch64::vdupq_n_u64(crate::fext::neon::EPSILON),
            )
        };
    }
    dtab[0][byte_of(w, 0)]
        .add(dtab[1][byte_of(w, 1)])
        .add(dtab[2][byte_of(w, 2)])
        .add(dtab[3][byte_of(w, 3)])
        .add(dtab[4][byte_of(w, 4)])
        .add(dtab[5][byte_of(w, 5)])
        .add(dtab[6][byte_of(w, 6)])
        .add(dtab[7][byte_of(w, 7)])
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn decode_word_pair_scalar(
    w0: u64,
    w1: u64,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
) -> Fq4 {
    if (w0 | w1) == 0 {
        return Fq4::ZERO;
    }
    let mut z = Lz::ZERO;
    for pos in 0..8 {
        let i0 = byte_of(w0, pos);
        if i0 != 0 {
            z.add(&Lz::of(dtab0[pos][i0]));
        }
        let i1 = byte_of(w1, pos);
        if i1 != 0 {
            z.add(&Lz::of(dtab1[pos][i1]));
        }
    }
    z.reduce_short()
}

/// Decode `(1 - r) * word(w0) + r * word(w1)` from pre-scaled 8 x 256 byte LUTs `(dtab0, dtab1)`.
#[inline(always)]
fn decode_word_pair(
    w0: u64,
    w1: u64,
    dtab0: &[[Fq4; 256]; 8],
    dtab1: &[[Fq4; 256]; 8],
) -> Fq4 {
    if (w0 | w1) == 0 {
        return Fq4::ZERO;
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512_allowed() {
        // SAFETY: `avx512_allowed()` verified AVX-512F.
        return unsafe { crate::sc2_avx512::decode_word_pair_avx512(w0, w1, dtab0, dtab1) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe { crate::sc2_avx2::decode_word_pair_avx2(w0, w1, dtab0, dtab1) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(test)]
        if a64_sc2_bw_mode() == A64Sc2BwMode::Old {
            return decode_word_pair_scalar(w0, w1, dtab0, dtab1);
        }
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            super::sc2_neon::decode_word_pair_neon(
                w0,
                w1,
                dtab0,
                dtab1,
                core::arch::aarch64::vdupq_n_u64(crate::fext::neon::EPSILON),
            )
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    decode_word_pair_scalar(w0, w1, dtab0, dtab1)
}

/// Decode `(v, beta^l v)` via NEON while accumulating `(beta^l v, U_l(0) v, U_l(1) v)` directly
/// into unreduced `NeonBucket`s (`2` reductions instead of `4` per nonzero word).
#[cfg(all(target_arch = "aarch64", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn decode_word_quad_neon_bucket(
    w: u64,
    dtab: &[[Fq4; 256]; 8],
    ptab: &[[[Fq4; 3]; 256]; 8],
    sz_b: &mut super::sc2_neon::NeonBucket,
    nz0_b: &mut super::sc2_neon::NeonBucket,
    nz1_b: &mut super::sc2_neon::NeonBucket,
) -> (Fq4, Fq4) {
    use core::arch::aarch64::*;
    let z = vdupq_n_u64(0);
    let v_eps = vdupq_n_u64(crate::fext::neon::EPSILON);
    let (mut v0, mut v1, mut v2, mut v3) = (z, z, z, z);
    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
    for pos in 0..8 {
        let idx = byte_of(w, pos);
        if idx != 0 {
            let dv = super::sc2_neon::neon_from_fq4(&dtab[pos][idx]);
            v0 = vaddw_u32(v0, vget_low_u32(dv.0));
            v1 = vaddw_high_u32(v1, dv.0);
            v2 = vaddw_u32(v2, vget_low_u32(dv.1));
            v3 = vaddw_high_u32(v3, dv.1);

            let p = &ptab[pos][idx];
            let cv = super::sc2_neon::neon_from_fq4(&p[0]);
            c0 = vaddw_u32(c0, vget_low_u32(cv.0));
            c1 = vaddw_high_u32(c1, cv.0);
            c2 = vaddw_u32(c2, vget_low_u32(cv.1));
            c3 = vaddw_high_u32(c3, cv.1);
            super::sc2_neon::neon_add_bucket(sz_b, cv);
            super::sc2_neon::neon_add_bucket(nz0_b, super::sc2_neon::neon_from_fq4(&p[1]));
            super::sc2_neon::neon_add_bucket(nz1_b, super::sc2_neon::neon_from_fq4(&p[2]));
        }
    }
    (
        super::sc2_neon::neon_regs_to_fq4(v0, v1, v2, v3, v_eps),
        super::sc2_neon::neon_regs_to_fq4(c0, c1, c2, c3, v_eps),
    )
}

#[cfg(all(target_arch = "aarch64", not(target_arch = "wasm32")))]
#[inline(always)]
unsafe fn decode_word_quad_neon(
    w: u64,
    dtab: &[[Fq4; 256]; 8],
    ptab: &[[[Fq4; 3]; 256]; 8],
) -> (Fq4, Fq4, Fq4, Fq4) {
    let mut sz = super::sc2_neon::NeonBucket::ZERO;
    let mut n0 = super::sc2_neon::NeonBucket::ZERO;
    let mut n1 = super::sc2_neon::NeonBucket::ZERO;
    let (v, cz) = decode_word_quad_neon_bucket(w, dtab, ptab, &mut sz, &mut n0, &mut n1);
    let v_eps = core::arch::aarch64::vdupq_n_u64(crate::fext::neon::EPSILON);
    (
        v,
        cz,
        super::sc2_neon::neon_bucket_reduce_if_nonzero(&n0, v_eps).unwrap_or(Fq4::ZERO),
        super::sc2_neon::neon_bucket_reduce_if_nonzero(&n1, v_eps).unwrap_or(Fq4::ZERO),
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn decode_word_quad_scalar(
    w: u64,
    dtab: &[[Fq4; 256]; 8],
    ptab: &[[[Fq4; 3]; 256]; 8],
) -> (Fq4, Fq4, Fq4, Fq4) {
    let mut zv = Lz::ZERO;
    let mut zc = Lz::ZERO;
    let mut zn0 = Lz::ZERO;
    let mut zn1 = Lz::ZERO;
    for pos in 0..8 {
        let idx = byte_of(w, pos);
        if idx != 0 {
            zv.add(&Lz::of(dtab[pos][idx]));
            let p = &ptab[pos][idx];
            zc.add(&Lz::of(p[0]));
            zn0.add(&Lz::of(p[1]));
            zn1.add(&Lz::of(p[2]));
        }
    }
    (zv.reduce_short(), zc.reduce_short(), zn0.reduce_short(), zn1.reduce_short())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn fold_two_slices_ilp4(x0: &[Fq4], x1: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    let n = dst.len().min(x0.len()).min(x1.len());
    let mut k = 0usize;
    while k + 4 <= n {
        let (a0, b0) = (x0[k], x1[k]);
        let (a1, b1) = (x0[k + 1], x1[k + 1]);
        let (a2, b2) = (x0[k + 2], x1[k + 2]);
        let (a3, b3) = (x0[k + 3], x1[k + 3]);
        dst[k] = if a0.is_zero() && b0.is_zero() { Fq4::ZERO } else { a0.add(r.mul(b0.sub(a0))) };
        dst[k + 1] =
            if a1.is_zero() && b1.is_zero() { Fq4::ZERO } else { a1.add(r.mul(b1.sub(a1))) };
        dst[k + 2] =
            if a2.is_zero() && b2.is_zero() { Fq4::ZERO } else { a2.add(r.mul(b2.sub(a2))) };
        dst[k + 3] =
            if a3.is_zero() && b3.is_zero() { Fq4::ZERO } else { a3.add(r.mul(b3.sub(a3))) };
        k += 4;
    }
    while k < n {
        let (a, b) = (x0[k], x1[k]);
        dst[k] = if a.is_zero() && b.is_zero() { Fq4::ZERO } else { a.add(r.mul(b.sub(a))) };
        k += 1;
    }
}

#[cfg(all(target_arch = "aarch64", not(target_arch = "wasm32")))]
#[inline]
unsafe fn fold_two_slices_neon(x0: &[Fq4], x1: &[Fq4], dst: &mut [Fq4], r: Fq4) {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let n = dst.len().min(x0.len()).min(x1.len());
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let rc = Fq4ConstNeon::new(r);
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= n {
        let a01 = load_fq4x2_ptr(p0.add(k));
        let b01 = load_fq4x2_ptr(p1.add(k));
        let f01 = fq4x2_add(
            a01,
            fq4x2_mul_const_raw(fq4x2_sub(b01, a01, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        let a23 = load_fq4x2_ptr(p0.add(k + 2));
        let b23 = load_fq4x2_ptr(p1.add(k + 2));
        let f23 = fq4x2_add(
            a23,
            fq4x2_mul_const_raw(fq4x2_sub(b23, a23, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x2_ptr(dp.add(k), f01);
        store_fq4x2_ptr(dp.add(k + 2), f23);
        k += 4;
    }
    if k + 2 <= n {
        let a01 = load_fq4x2_ptr(p0.add(k));
        let b01 = load_fq4x2_ptr(p1.add(k));
        let f01 = fq4x2_add(
            a01,
            fq4x2_mul_const_raw(fq4x2_sub(b01, a01, v_eps), &rc, mask32, v_eps),
            v_eps,
        );
        store_fq4x2_ptr(dp.add(k), f01);
        k += 2;
    }
    if k < n {
        let (a, b) = (*p0.add(k), *p1.add(k));
        *dp.add(k) = if a.is_zero() && b.is_zero() { Fq4::ZERO } else { a.add(r.mul(b.sub(a))) };
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn bool_pair_ilp2<Pa: ExtProdAcc<Fq4>>(b0: &[Fq4], b1: &[Fq4], beta_pows: &[Fq4]) -> [Fq4; 4] {
    let n = beta_pows.len().min(b0.len()).min(b1.len());
    let mut qa = [Pa::default(); 3];
    let mut qb = [Pa::default(); 3];
    let (mut s0a, mut s0b) = (Fq4::ZERO, Fq4::ZERO);
    let (mut s1a, mut s1b) = (Fq4::ZERO, Fq4::ZERO);
    let mut l = 0usize;
    while l + 2 <= n {
        let (v0a, v1a, bpa) = (b0[l], b1[l], beta_pows[l]);
        let (v0b, v1b, bpb) = (b0[l + 1], b1[l + 1], beta_pows[l + 1]);
        if !v0a.is_zero() {
            let c0a = bpa.mul(v0a);
            qa[0].mac(c0a, v0a);
            s0a = s0a.add(c0a);
            if !v1a.is_zero() {
                qa[1].mac(c0a, v1a);
            }
        }
        if !v0b.is_zero() {
            let c0b = bpb.mul(v0b);
            qb[0].mac(c0b, v0b);
            s0b = s0b.add(c0b);
            if !v1b.is_zero() {
                qb[1].mac(c0b, v1b);
            }
        }
        if !v1a.is_zero() {
            let c1a = bpa.mul(v1a);
            qa[2].mac(c1a, v1a);
            s1a = s1a.add(c1a);
        }
        if !v1b.is_zero() {
            let c1b = bpb.mul(v1b);
            qb[2].mac(c1b, v1b);
            s1b = s1b.add(c1b);
        }
        l += 2;
    }
    if l < n {
        let (v0, v1, bp) = (b0[l], b1[l], beta_pows[l]);
        if !v0.is_zero() {
            let c0 = bp.mul(v0);
            qa[0].mac(c0, v0);
            s0a = s0a.add(c0);
            if !v1.is_zero() {
                qa[1].mac(c0, v1);
            }
        }
        if !v1.is_zero() {
            let c1 = bp.mul(v1);
            qa[2].mac(c1, v1);
            s1a = s1a.add(c1);
        }
    }
    bool_line4_fast(
        qa[0].reduce().add(qb[0].reduce()),
        qa[1].reduce().add(qb[1].reduce()),
        qa[2].reduce().add(qb[2].reduce()),
        s0a.add(s0b),
        s1a.add(s1b),
    )
}

#[cfg(all(target_arch = "aarch64", not(target_arch = "wasm32")))]
#[inline]
unsafe fn bool_pair_neon(b0: &[Fq4], b1: &[Fq4], beta_pows: &[Fq4]) -> [Fq4; 4] {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let n = beta_pows.len().min(b0.len()).min(b1.len());
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let z = vdupq_n_u64(0);
    let mut q0 = super::sc2_neon::KaraAcc2::new();
    let mut q1 = super::sc2_neon::KaraAcc2::new();
    let mut q2 = super::sc2_neon::KaraAcc2::new();
    let mut vs0 = [z; 4];
    let mut vs1 = [z; 4];
    let p0 = b0.as_ptr();
    let p1 = b1.as_ptr();
    let bp = beta_pows.as_ptr();

    let mut l = 0usize;
    while l + 2 <= n {
        let v0 = load_fq4x2_ptr(p0.add(l));
        let v1 = load_fq4x2_ptr(p1.add(l));
        let w = load_fq4x2_ptr(bp.add(l));
        let c0 = fq4x2_mul_kara_raw(w, v0, mask32, v_eps);
        let c1 = fq4x2_mul_kara_raw(w, v1, mask32, v_eps);
        vs0 = fq4x2_add(vs0, c0, v_eps);
        vs1 = fq4x2_add(vs1, c1, v_eps);
        super::sc2_neon::KaraAcc2::mac2_pair(&mut q0, &mut q1, c0, v0, v1, mask32, v_eps);
        q2.mac2(c1, v1, mask32, v_eps);
        l += 2;
    }

    let mut s0 = hsum_fq4x2(vs0);
    let mut s1 = hsum_fq4x2(vs1);
    let mut q0_v = q0.reduce_sum(v_eps);
    let mut q1_v = q1.reduce_sum(v_eps);
    let mut q2_v = q2.reduce_sum(v_eps);

    if l < n {
        let (v0, v1, w) = (*p0.add(l), *p1.add(l), *bp.add(l));
        if !v0.is_zero() {
            let c0 = w.mul(v0);
            q0_v = q0_v.add(c0.mul(v0));
            s0 = s0.add(c0);
            if !v1.is_zero() {
                q1_v = q1_v.add(c0.mul(v1));
            }
        }
        if !v1.is_zero() {
            let c1 = w.mul(v1);
            q2_v = q2_v.add(c1.mul(v1));
            s1 = s1.add(c1);
        }
    }
    bool_line4_fast(q0_v, q1_v, q2_v, s0, s1)
}

/// Prover entry point; arguments and outputs as for the dense reference prover.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove<S: Sc2RoundSink<Fq4>>(
    packed_planes: &[Vec<u64>],
    num_blocks: usize,
    num_vars: usize,
    freq_weights: &[[[u64; 64]; 2]],
    rho_lo: &[Fq4],
    block_weights: &[Fq4],
    tau_w: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
    tr: &mut Transcript,
    sink: &mut S,
    threads: usize,
) -> (Vec<[Fq4; 3]>, Vec<Fq4>, Vec<Fq4>) {
    let slices: Vec<&[u64]> = packed_planes.iter().map(Vec::as_slice).collect();
    prove_slices(
        &slices,
        num_blocks,
        num_vars,
        freq_weights,
        rho_lo,
        block_weights,
        tau_w,
        gamma,
        beta_bit,
        tr,
        sink,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prove_slices<S: Sc2RoundSink<Fq4>>(
    packed_planes: &[&[u64]],
    num_blocks: usize,
    num_vars: usize,
    freq_weights: &[[[u64; 64]; 2]],
    rho_lo: &[Fq4],
    block_weights: &[Fq4],
    tau_w: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
    tr: &mut Transcript,
    sink: &mut S,
    threads: usize,
) -> (Vec<[Fq4; 3]>, Vec<Fq4>, Vec<Fq4>) {
    prove_with::<S, <Fq4 as ExtField>::ProdAcc>(
        packed_planes,
        num_blocks,
        num_vars,
        freq_weights,
        rho_lo,
        block_weights,
        tau_w,
        gamma,
        beta_bit,
        tr,
        sink,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_with<S: Sc2RoundSink<Fq4>, Pa: ExtProdAcc<Fq4> + Send>(
    packed_planes: &[&[u64]],
    num_blocks: usize,
    num_vars: usize,
    freq_weights: &[[[u64; 64]; 2]],
    rho_lo: &[Fq4],
    block_weights: &[Fq4],
    tau_w: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
    tr: &mut Transcript,
    sink: &mut S,
    threads: usize,
) -> (Vec<[Fq4; 3]>, Vec<Fq4>, Vec<Fq4>) {
    let threads = threads.max(1);
    let l_planes = packed_planes.len();
    assert!(l_planes >= 1 && freq_weights.len() == l_planes);
    assert!(
        num_vars >= 6
            && rho_lo.len() == 6
            && block_weights.len() >= num_blocks
            && tau_w.len() == num_vars
    );
    assert!(num_blocks <= 1usize << (num_vars - 6));
    for pl in packed_planes {
        assert!(pl.len() >= num_blocks);
    }
    let nb = num_blocks;
    let mut beta_pows = Vec::with_capacity(l_planes);
    let mut bp = Fq4::ONE;
    for _ in 0..l_planes {
        beta_pows.push(bp);
        bp = bp.mul(beta_bit);
    }
    let er = &block_weights[..nb];
    let eq_t_hi = eq_table_scaled_par(&tau_w[6..], gamma, threads);
    let class = |blk: usize| usize::from(blk % 6 >= 4);

    // Linear weights U_l[ch][f], index (l * 2 + ch) * 64 + f.
    let eq_r_lo = eq_table_ext(rho_lo);
    let mut u_tab = vec![Fq4::ZERO; l_planes * 128];
    for (l, fw) in freq_weights.iter().enumerate() {
        for ch in 0..2 {
            for f in 0..64 {
                if fw[ch][f] != 0 {
                    u_tab[(l * 2 + ch) * 64 + f] = eq_r_lo[f].mul_f(F::from_u64(fw[ch][f]));
                }
            }
        }
    }

    // Byte histograms, one task per (plane, block range): booleanity weights `gamma eq(tau_hi, blk)`
    // and linear weights `er(blk)` per class, accumulated in split form (L2-resident tables).
    let sp = crate::vtime::span("fw_hist");
    const NBYTE: usize = 8 * 256;
    let nsplit = if threads == 1 { 1 } else { (2 * threads).div_ceil(l_planes) }.clamp(1, nb.max(1));
    let per = nb.div_ceil(nsplit).max(1);
    let eth = &eq_t_hi;
    let bpr = &beta_pows;
    #[cfg(target_arch = "x86_64")]
    let use_hist_avx2 = avx2_bw_enabled();
    #[cfg(not(target_arch = "x86_64"))]
    let use_hist_avx2 = false;
    let per_plane: Vec<(Vec<Fq4>, Vec<Fq4>)> = if use_hist_avx2 {
        #[cfg(target_arch = "x86_64")]
        {
            let parts = crate::pool::par_map(threads, l_planes * nsplit, |t| {
                let (l, s) = (t / nsplit, t % nsplit);
                let (lo, hi) = (s * per, ((s + 1) * per).min(nb));
                // SAFETY: `avx2_bw_enabled()` verified AVX2 + BMI2 + ADX.
                unsafe { crate::sc2_avx2::fw_hist_chunk_avx2(packed_planes[l], eth, er, lo, hi) }
            });
            let parts_r = &parts;
            crate::pool::par_map(threads, l_planes, |l| {
                let mut hb = vec![Fq4::ZERO; NBYTE];
                let mut a = vec![Fq4::ZERO; 128];
                for i in 0..NBYTE {
                    if i % 256 == 0 {
                        continue;
                    }
                    let mut v = Fq4::ZERO;
                    for s in 0..nsplit {
                        v = v.add(parts_r[l * nsplit + s].0[i]);
                    }
                    if !v.is_zero() {
                        hb[i] = v.mul(bpr[l]);
                    }
                    for ch in 0..2 {
                        let mut va = Fq4::ZERO;
                        for s in 0..nsplit {
                            va = va.add(parts_r[l * nsplit + s].1[ch * NBYTE + i]);
                        }
                        if va.is_zero() {
                            continue;
                        }
                        let (pos, mut b) = (i / 256, i % 256);
                        while b != 0 {
                            let k = b.trailing_zeros() as usize;
                            let e = &mut a[ch * 64 + 8 * pos + k];
                            *e = e.add(va);
                            b &= b - 1;
                        }
                    }
                }
                (hb, a)
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!()
    } else {
        let parts = crate::pool::par_map(threads, l_planes * nsplit, |t| {
            let (l, s) = (t / nsplit, t % nsplit);
            let (lo, hi) = (s * per, ((s + 1) * per).min(nb));
            let mut hb = vec![Lz::ZERO; NBYTE];
            let mut ha = vec![Lz::ZERO; 2 * NBYTE];
            let pl = &packed_planes[l];
            let mut rem6 = lo % 6;
            for blk in lo..hi {
                let cls = usize::from(rem6 >= 4);
                rem6 += 1;
                if rem6 == 6 {
                    rem6 = 0;
                }
                let w = pl[blk];
                if w == 0 {
                    continue;
                }
                let (ew, rw) = (Lz::of(eth[blk]), Lz::of(er[blk]));
                let ha_c = &mut ha[cls * NBYTE..(cls + 1) * NBYTE];
                for pos in 0..8 {
                    let b = byte_of(w, pos);
                    if b != 0 {
                        let i = pos * 256 + b;
                        hb[i].add(&ew);
                        ha_c[i].add(&rw);
                    }
                }
            }
            (hb, ha)
        });
        let parts_r = &parts;
        crate::pool::par_map(threads, l_planes, |l| {
            let mut hb = vec![Fq4::ZERO; NBYTE];
            let mut a = vec![Fq4::ZERO; 128];
            for i in 0..NBYTE {
                if i % 256 == 0 {
                    continue;
                }
                let mut z = Lz::ZERO;
                for s in 0..nsplit {
                    z.add(&parts_r[l * nsplit + s].0[i]);
                }
                let v = z.reduce();
                if !v.is_zero() {
                    hb[i] = v.mul(bpr[l]);
                }
                for ch in 0..2 {
                    let mut z = Lz::ZERO;
                    for s in 0..nsplit {
                        z.add(&parts_r[l * nsplit + s].1[ch * NBYTE + i]);
                    }
                    let v = z.reduce();
                    if v.is_zero() {
                        continue;
                    }
                    let (pos, mut b) = (i / 256, i % 256);
                    while b != 0 {
                        let k = b.trailing_zeros() as usize;
                        let e = &mut a[ch * 64 + 8 * pos + k];
                        *e = e.add(v);
                        b &= b - 1;
                    }
                }
            }
            (hb, a)
        })
    };
    let mut hist = vec![Fq4::ZERO; NBYTE];
    let mut a_tab = vec![Fq4::ZERO; l_planes * 128];
    for (l, (hb, a)) in per_plane.into_iter().enumerate() {
        for (d, s) in hist.iter_mut().zip(&hb) {
            *d = d.add(*s);
        }
        a_tab[l * 128..(l + 1) * 128].copy_from_slice(&a);
    }
    sp.stop();
    let sp_r = crate::vtime::span("fw_r0_5");

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut sigma: Vec<Fq4> = Vec::with_capacity(num_vars);
    let tau_lo = &tau_w[..6];
    let mut flen = 64usize;
    let lin_round = |u: &[Fq4], a: &[Fq4], flen: usize| -> [Fq4; 4] {
        let mut acc = [Fq4::ZERO; 4];
        for (uc, ac) in u.chunks(flen).zip(a.chunks(flen)) {
            for i in 0..flen / 2 {
                if ac[2 * i].is_zero() && ac[2 * i + 1].is_zero() {
                    continue;
                }
                let (lu, la) = (line4(uc[2 * i], uc[2 * i + 1]), line4(ac[2 * i], ac[2 * i + 1]));
                for x in 0..4 {
                    acc[x] = acc[x].add(lu[x].mul(la[x]));
                }
            }
        }
        acc
    };
    let fold_chunks = |t: &mut Vec<Fq4>, flen: usize, r: Fq4| {
        let half = flen / 2;
        let mut out = Vec::with_capacity(t.len() / 2);
        for c in t.chunks(flen) {
            for i in 0..half {
                out.push(c[2 * i].add(r.mul(c[2 * i + 1].sub(c[2 * i]))));
            }
        }
        *t = out;
    };
    // Round-3 sums per chunk g: S00 = sum w T(lo)^2, S01 = sum w T(lo) T(hi), S11, S0, S1.
    let mut s3 = [[Fq4::ZERO; 5]; 4];
    let mut cross01_23 = [Fq4::ZERO; 2];
    #[cfg(target_arch = "aarch64")]
    let mut eq3_keep: Vec<Fq4> = Vec::new();
    let mut v3_keep: Vec<Fq4> = Vec::new();
    let (mut q_sq, mut m_lin) = ([Fq4::ZERO; 4], [Fq4::ZERO; 4]);
    let mut r5_lin = [Fq4::ZERO; 4];
    let mut r5_g = [Fq4::ZERO; 4];
    for k in 0..6 {
        let lin = lin_round(&u_tab, &a_tab, flen);
        let e_pre = (0..k).fold(Fq4::ONE, |acc, i| acc.mul(eq1(tau_lo[i], sigma[i])));
        let eq_x = line4(Fq4::ONE.sub(tau_lo[k]), tau_lo[k]);
        let boolv: [Fq4; 4] = if k < 3 {
            // Groups of 2^(k+1) bits inside one byte.
            let half_bits = 1usize << k;
            let group_bits = 2 * half_bits;
            let nsub = 8 / group_bits;
            let v = subset_sums(&eq_table_ext(&sigma[..k]));
            let gmask = (1usize << group_bits) - 1;
            let hmask = (1usize << half_bits) - 1;
            let phi: Vec<[Fq4; 4]> = (0..=gmask)
                .map(|q| {
                    let bx = line4(v[q & hmask], v[q >> half_bits]);
                    bx.map(|b| b.mul(b.sub(Fq4::ONE)))
                })
                .collect();
            let eq_rest = eq_table_ext(&tau_lo[k + 1..]);
            let mut acc = [Fq4::ZERO; 4];
            let mut w = vec![Fq4::ZERO; gmask + 1];
            for pos in 0..8 {
                for j in 0..nsub {
                    w.iter_mut().for_each(|x| *x = Fq4::ZERO);
                    for byte in 1..256 {
                        let hv = hist[pos * 256 + byte];
                        if !hv.is_zero() {
                            let q = (byte >> (j * group_bits)) & gmask;
                            w[q] = w[q].add(hv);
                        }
                    }
                    let mut sacc = [Fq4::ZERO; 4];
                    for (q, &wq) in w.iter().enumerate().skip(1) {
                        if !wq.is_zero() {
                            for x in 0..4 {
                                sacc[x] = sacc[x].add(wq.mul(phi[q][x]));
                            }
                        }
                    }
                    let e = eq_rest[pos * nsub + j];
                    for x in 0..4 {
                        acc[x] = acc[x].add(sacc[x].mul(e));
                    }
                }
            }
            std::array::from_fn(|x| e_pre.mul(eq_x[x]).mul(acc[x]))
        } else if k == 3 {
            // Groups = 16-bit chunks, halves = bytes.
            let eq3 = eq_table_ext(&sigma[..3]);
            v3_keep = subset_sums(&eq3);
            let v3 = &v3_keep;
            for g in 0..4 {
                for (h, (sq, li)) in [(0usize, (0usize, 3usize)), (1, (2, 4))] {
                    let row = &hist[(2 * g + h) * 256..(2 * g + h + 1) * 256];
                    let (mut a2, mut a1) = (Fq4::ZERO, Fq4::ZERO);
                    for byte in 1..256 {
                        if !row[byte].is_zero() {
                            let t = row[byte].mul(v3[byte]);
                            a1 = a1.add(t);
                            a2 = a2.add(t.mul(v3[byte]));
                        }
                    }
                    s3[g][sq] = a2;
                    s3[g][li] = a1;
                }
            }
            let _sp3 = crate::vtime::span("fw_r3_cross");
            #[cfg(target_arch = "aarch64")]
            let use_r3_bucket = a64_sc2_bw_mode() == A64Sc2BwMode::Neon;
            #[cfg(target_arch = "x86_64")]
            let use_r3_bucket = !ifma_bw_enabled() && avx2_bw_enabled();
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let use_r3_bucket = false;

            let parts: Vec<[Fq4; 4]> = if use_r3_bucket {
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                {
                    const NIBBLE_TRI_OFF: [usize; 16] =
                        [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];
                    let v_lo = build_nibble_lut_ext(&eq3[0..4]);
                    let v_hi = build_nibble_lut_ext(&eq3[4..8]);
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
                    for lo_n in 1..16 {
                        for hi_n in 1..16 {
                            prod_lh[(lo_n << 4) | hi_n] = v_lo[lo_n].mul(v_hi[hi_n]);
                        }
                    }
                    let (pll_r, phh_r, plh_r, bp_r) = (&prod_ll, &prod_hh, &prod_lh, &beta_pows);
                    crate::pool::par_map_range(threads, nb, |lo, hi| {
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            r3_cross_sums_bucket_neon(
                                packed_planes,
                                lo,
                                hi,
                                bp_r,
                                pll_r,
                                phh_r,
                                plh_r,
                                eth,
                            )
                        }
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            crate::sc2_avx2::r3_cross_sums_bucket_avx2(
                                packed_planes,
                                lo,
                                hi,
                                bp_r,
                                pll_r,
                                phh_r,
                                plh_r,
                                eth,
                            )
                        }
                    })
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                unreachable!()
            } else {
                let v3s: Vec<Vec<Fq4>> =
                    beta_pows.iter().map(|b| v3.iter().map(|t| t.mul(*b)).collect()).collect();
                let (v3r, v3sr) = (v3, &v3s);
                let xt: Vec<&[Fq4]> = v3s.iter().flat_map(|t| [&t[..]; 4]).collect();
                let yt: Vec<&[Fq4]> = vec![&v3[..]; 4];
                crate::pool::par_map_range(threads, nb, |lo, hi| {
                    let (fast, start) = cross_sums_fast::<4, 1, 1>(
                        packed_planes,
                        lo,
                        hi,
                        &[[0], [2], [4], [6]],
                        &[[1], [3], [5], [7]],
                        &xt,
                        &yt,
                        eth,
                    );
                    let mut z = [Pa::default(); 4];
                    for blk in start..hi {
                        let mut y = [Pa::default(); 4];
                        let mut any = [false; 4];
                        for (l, pl) in packed_planes.iter().enumerate() {
                            let w = pl[blk];
                            if w == 0 {
                                continue;
                            }
                            let ts = &v3sr[l];
                            for g in 0..4 {
                                let (a, b) = (byte_of(w, 2 * g), byte_of(w, 2 * g + 1));
                                if a != 0 && b != 0 {
                                    y[g].mac(ts[a], v3r[b]);
                                    any[g] = true;
                                }
                            }
                        }
                        for g in 0..4 {
                            if any[g] {
                                z[g].mac(eth[blk], y[g].reduce());
                            }
                        }
                    }
                    std::array::from_fn::<Fq4, 4, _>(|g| z[g].reduce().add(fast[g]))
                })
            };
            for p in parts {
                for g in 0..4 {
                    s3[g][1] = s3[g][1].add(p[g]);
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                eq3_keep = eq3;
            }
            let eq_rest = eq_table_ext(&tau_lo[4..]);
            let mut acc = [Fq4::ZERO; 4];
            for g in 0..4 {
                let b = bool_line4(s3[g][0], s3[g][1], s3[g][2], s3[g][3], s3[g][4]);
                for x in 0..4 {
                    acc[x] = acc[x].add(b[x].mul(eq_rest[g]));
                }
            }
            std::array::from_fn(|x| e_pre.mul(eq_x[x]).mul(acc[x]))
        } else if k == 4 {
            // Chunk squares and linear terms from the round-3 sums.
            let r3 = sigma[3];
            let al = Fq4::ONE.sub(r3);
            let (al2, ar, r2) = (al.square(), al.mul(r3), r3.square());
            let two = F::from_u64(2);
            for c in 0..4 {
                q_sq[c] = al2.mul(s3[c][0]).add(ar.mul(s3[c][1]).mul_f(two)).add(r2.mul(s3[c][2]));
                m_lin[c] = al.mul(s3[c][3]).add(r3.mul(s3[c][4]));
            }
            let _sp4 = crate::vtime::span("fw_r4_cross");
            let v3 = &v3_keep;
            let lo4: Vec<Fq4> = v3.iter().map(|t| t.mul(al)).collect();
            let hi4: Vec<Fq4> = v3.iter().map(|t| t.mul(r3)).collect();
            let sc4: Vec<(Vec<Fq4>, Vec<Fq4>)> = crate::pool::par_map(threads, l_planes, |l| {
                let b = beta_pows[l];
                (lo4.iter().map(|t| t.mul(b)).collect(), hi4.iter().map(|t| t.mul(b)).collect())
            });
            let (lo4r, hi4r, sc4r) = (&lo4, &hi4, &sc4);
            #[cfg(target_arch = "aarch64")]
            let use_r4_m_outer =
                a64_sc2_bw_mode() == A64Sc2BwMode::Neon && l_planes <= 256;
            #[cfg(not(target_arch = "aarch64"))]
            let use_r4_m_outer = false;

            let xt_m1: Vec<&[Fq4]> = if use_r4_m_outer {
                sc4.iter().flat_map(|(a, b)| [&a[..], &b[..]]).collect()
            } else {
                Vec::new()
            };
            let yt_m1: [&[Fq4]; 2] = [&lo4[..], &hi4[..]];
            let xt: Vec<&[Fq4]> = if use_r4_m_outer {
                Vec::new()
            } else {
                sc4.iter().flat_map(|(a, b)| [&a[..], &b[..], &a[..], &b[..]]).collect()
            };
            let yt: Vec<&[Fq4]> = vec![&lo4[..], &hi4[..], &lo4[..], &hi4[..]];
            let parts = crate::pool::par_map_range(threads, nb, |lo, hi| {
                let (fast, start) = if use_r4_m_outer {
                    #[cfg(target_arch = "aarch64")]
                    {
                        let mid = lo + (hi - lo) / 2 * 2;
                        let s0 = unsafe {
                            sc2_cross_sums_neon::<1, 2, 2>(
                                packed_planes,
                                lo,
                                mid,
                                &[[0, 1]],
                                &[[2, 3]],
                                &xt_m1,
                                &yt_m1,
                                eth,
                            )
                        };
                        let s1 = unsafe {
                            sc2_cross_sums_neon::<1, 2, 2>(
                                packed_planes,
                                lo,
                                mid,
                                &[[4, 5]],
                                &[[6, 7]],
                                &xt_m1,
                                &yt_m1,
                                eth,
                            )
                        };
                        ([s0[0], s1[0]], mid)
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = (&xt_m1, &yt_m1);
                        unreachable!()
                    }
                } else {
                    cross_sums_fast::<2, 2, 2>(
                        packed_planes,
                        lo,
                        hi,
                        &[[0, 1], [4, 5]],
                        &[[2, 3], [6, 7]],
                        &xt,
                        &yt,
                        eth,
                    )
                };
                let mut z = [Pa::default(); 2];
                for blk in start..hi {
                    let mut y = [Pa::default(); 2];
                    let mut any = [false; 2];
                    for (l, pl) in packed_planes.iter().enumerate() {
                        let w = pl[blk];
                        if w == 0 {
                            continue;
                        }
                        let (sl, sh) = (&sc4r[l].0, &sc4r[l].1);
                        for (h, acc) in y.iter_mut().enumerate() {
                            let (c0, c1) =
                                ((w >> (32 * h)) & 0xffff, (w >> (32 * h + 16)) & 0xffff);
                            if c0 != 0 && c1 != 0 {
                                let b = |p: usize| byte_of(w, 4 * h + p);
                                acc.mac(sl[b(0)].add(sh[b(1)]), lo4r[b(2)].add(hi4r[b(3)]));
                                any[h] = true;
                            }
                        }
                    }
                    for h in 0..2 {
                        if any[h] {
                            z[h].mac(eth[blk], y[h].reduce());
                        }
                    }
                }
                std::array::from_fn::<Fq4, 2, _>(|h| z[h].reduce().add(fast[h]))
            });
            let s = parts
                .into_iter()
                .fold([Fq4::ZERO; 2], |a, p| std::array::from_fn(|i| a[i].add(p[i])));
            cross01_23 = s;
            let eq5 = [Fq4::ONE.sub(tau_lo[5]), tau_lo[5]];
            let g0 = bool_line4(q_sq[0], s[0], q_sq[1], m_lin[0], m_lin[1]);
            let g1 = bool_line4(q_sq[2], s[1], q_sq[3], m_lin[2], m_lin[3]);
            std::array::from_fn(|x| {
                e_pre.mul(eq_x[x]).mul(eq5[0].mul(g0[x]).add(eq5[1].mul(g1[x])))
            })
        } else {
            let (r3, r4) = (sigma[3], sigma[4]);
            let al = Fq4::ONE.sub(r4);
            let (al2, ar, r2) = (al.square(), al.mul(r4), r4.square());
            let two = F::from_u64(2);
            let b00 = al2.mul(q_sq[0]).add(ar.mul(cross01_23[0]).mul_f(two)).add(r2.mul(q_sq[1]));
            let b11 = al2.mul(q_sq[2]).add(ar.mul(cross01_23[1]).mul_f(two)).add(r2.mul(q_sq[3]));
            let _sp5 = crate::vtime::span("fw_r5_cross");
            let r3m = Fq4::ONE.sub(r3);
            let coef = [al.mul(r3m), al.mul(r3), r4.mul(r3m), r4.mul(r3)];
            #[cfg(target_arch = "aarch64")]
            let use_r5_nib = a64_sc2_bw_mode() == A64Sc2BwMode::Neon && l_planes <= 256;
            #[cfg(not(target_arch = "aarch64"))]
            let use_r5_nib = false;

            let parts: Vec<Fq4> = if use_r5_nib {
                #[cfg(target_arch = "aarch64")]
                {
                    let v_lo = build_nibble_lut_ext(&eq3_keep[0..4]);
                    let v_hi = build_nibble_lut_ext(&eq3_keep[4..8]);
                    let mut et5_nib = [[Fq4::ZERO; 16]; 8];
                    for p in 0..4 {
                        for n in 1..16 {
                            et5_nib[2 * p][n] = v_lo[n].mul(coef[p]);
                            et5_nib[2 * p + 1][n] = v_hi[n].mul(coef[p]);
                        }
                    }
                    let et5s_nib: Vec<[[Fq4; 16]; 8]> = crate::pool::par_map(threads, l_planes, |l| {
                        let b = beta_pows[l];
                        let mut t = [[Fq4::ZERO; 16]; 8];
                        for k_n in 0..8 {
                            for n in 1..16 {
                                t[k_n][n] = et5_nib[k_n][n].mul(b);
                            }
                        }
                        t
                    });
                    let (en_r, ens_r) = (&et5_nib, &et5s_nib);
                    crate::pool::par_map_range(threads, nb, |lo, hi| {
                        let mid = lo + (hi - lo) / 2 * 2;
                        let fast = unsafe {
                            sc2_cross_sums_r5_nib_neon(packed_planes, lo, mid, ens_r, en_r, eth)
                        };
                        let mut z = Pa::default();
                        for blk in mid..hi {
                            let mut y = Pa::default();
                            let mut any = false;
                            for (l, pl) in packed_planes.iter().enumerate() {
                                let w = pl[blk];
                                if w & 0xffff_ffff == 0 || w >> 32 == 0 {
                                    continue;
                                }
                                let es = &ens_r[l];
                                let mut v0 = es[0][(w & 0xf) as usize];
                                let mut v1 = en_r[0][((w >> 32) & 0xf) as usize];
                                for n in 1..8 {
                                    v0 = v0.add(es[n][((w >> (4 * n)) & 0xf) as usize]);
                                    v1 = v1.add(en_r[n][((w >> (32 + 4 * n)) & 0xf) as usize]);
                                }
                                y.mac(v0, v1);
                                any = true;
                            }
                            if any {
                                z.mac(eth[blk], y.reduce());
                            }
                        }
                        z.reduce().add(fast)
                    })
                }
                #[cfg(not(target_arch = "aarch64"))]
                unreachable!()
            } else {
                let et5: Vec<Fq4> =
                    (0..4).flat_map(|p| v3_keep.iter().map(move |t| t.mul(coef[p]))).collect();
                let et5s: Vec<Vec<Fq4>> = crate::pool::par_map(threads, l_planes, |l| {
                    et5.iter().map(|t| t.mul(beta_pows[l])).collect()
                });
                let (e5r, e5sr) = (&et5, &et5s);
                let xt: Vec<&[Fq4]> = et5s
                    .iter()
                    .flat_map(|t| (0..4).map(move |p| &t[p * 256..(p + 1) * 256]))
                    .collect();
                let yt: Vec<&[Fq4]> = (0..4).map(|p| &et5[p * 256..(p + 1) * 256]).collect();
                crate::pool::par_map_range(threads, nb, |lo, hi| {
                    let (fast, start) = cross_sums_fast::<1, 4, 4>(
                        packed_planes,
                        lo,
                        hi,
                        &[[0, 1, 2, 3]],
                        &[[4, 5, 6, 7]],
                        &xt,
                        &yt,
                        eth,
                    );
                    let mut z = Pa::default();
                    for blk in start..hi {
                        let mut y = Pa::default();
                        let mut any = false;
                        for (l, pl) in packed_planes.iter().enumerate() {
                            let w = pl[blk];
                            if w & 0xffff_ffff == 0 || w >> 32 == 0 {
                                continue;
                            }
                            let es = &e5sr[l];
                            let mut v0 = es[byte_of(w, 0)];
                            let mut v1 = e5r[byte_of(w, 4)];
                            for p in 1..4 {
                                v0 = v0.add(es[p * 256 + byte_of(w, p)]);
                                v1 = v1.add(e5r[p * 256 + byte_of(w, 4 + p)]);
                            }
                            y.mac(v0, v1);
                            any = true;
                        }
                        if any {
                            z.mac(eth[blk], y.reduce());
                        }
                    }
                    z.reduce().add(fast[0])
                })
            };
            let b01 = parts.into_iter().fold(Fq4::ZERO, |a, p| a.add(p));
            let b0 = al.mul(m_lin[0]).add(r4.mul(m_lin[1]));
            let b1 = al.mul(m_lin[2]).add(r4.mul(m_lin[3]));
            let g = bool_line4(b00, b01, b11, b0, b1);
            r5_lin = lin;
            r5_g = g;
            std::array::from_fn(|x| e_pre.mul(eq_x[x]).mul(g[x]))
        };
        let poly: [Fq4; 4] = std::array::from_fn(|x| lin[x].add(boolv[x]));
        let (p_out, r) = if k == 0 {
            sink.on_round0(tr, num_vars, l_planes, poly)
        } else {
            sink.on_round(tr, k, poly)
        };
        round_polys.push(p_out);
        sigma.push(r);
        fold_chunks(&mut u_tab, flen, r);
        fold_chunks(&mut a_tab, flen, r);
        flen /= 2;
    }
    drop(hist);
    sp_r.stop();

    // ------------------------------------------------------------------------
    // Table-free register-scaled Round 6 and SoA Rounds 7+
    // ------------------------------------------------------------------------

    let sp = crate::vtime::span("fw_vals");
    let eq6 = eq_table_ext(&sigma[..6]);
    let mut dtab_box: Box<[[Fq4; 256]; 8]> =
        vec![[Fq4::ZERO; 256]; 8].into_boxed_slice().try_into().ok().unwrap();
    for pos in 0..8 {
        dtab_box[pos] = build_byte_lut_ext(&eq6[8 * pos..8 * pos + 8]);
    }
    let dtab_ref: &[[Fq4; 256]; 8] = &dtab_box;
    let e6 = (0..6).fold(Fq4::ONE, |acc, i| acc.mul(eq1(tau_lo[i], sigma[i])));
    let u0: Vec<Fq4> = (0..l_planes).map(|l| u_tab[l * 2]).collect();
    let u1: Vec<Fq4> = (0..l_planes).map(|l| u_tab[l * 2 + 1]).collect();
    sp.stop();
    if num_vars == 6 {
        let nu_bits = packed_planes
            .iter()
            .map(|pl| if nb == 0 { Fq4::ZERO } else { decode_word_compact(pl[0], dtab_ref) })
            .collect();
        return (round_polys, sigma, nu_bits);
    }

    let mut sl_running = eval_quad_012(r5_lin[0], r5_lin[1], r5_lin[2], sigma[5]);
    let mut st_running = eval_quad_012(r5_g[0], r5_g[1], r5_g[2], sigma[5]);

    let _sp_b = crate::vtime::span("fw_blocks");
    let red3 = |a: [Pa; 3]| a.map(|x| x.reduce());
    let sum3 = |parts: &[[Fq4; 3]]| {
        parts.iter().fold([Fq4::ZERO; 3], |a, p| std::array::from_fn(|x| a[x].add(p[x])))
    };
    let mut et = eq_t_hi;
    let fold_et = |t: &mut Vec<Fq4>, r: Fq4| {
        let half = t.len() / 2;
        // SAFETY: `Fq4::ZERO` is all-zero bytes; every slot is overwritten below.
        let mut out: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(half) };
        let src = &*t;
        crate::pool::par_chunks_mut(threads, &mut out, 1 << 14, |ci, o| {
            let s0 = ci * (1 << 14) * 2;
            crate::develop::develop_sc1::sc1_fold_pairs(&src[s0..s0 + 2 * o.len()], o, r);
        });
        *t = out;
    };

    const CH: usize = 1 << 11;
    let npairs6 = nb.div_ceil(2);
    let sp6 = crate::vtime::span("fw_r6");

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_ifma_bw = crate::simd::ifma_allowed() && l_planes <= 33;
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    #[allow(unused_variables)]
    let use_ifma_bw = false;
    #[cfg(target_arch = "x86_64")]
    let use_avx2_bw = !use_ifma_bw && avx2_bw_enabled() && l_planes <= 33;

    let derive_s1_r6 = !tau_w[6].is_zero();

    #[cfg(target_arch = "aarch64")]
    let neon_consts_r6: Option<(
        Vec<crate::fext::neon::Fq4ConstNeon>,
        Vec<crate::fext::neon::Fq4ConstNeon>,
        Vec<crate::fext::neon::Fq4ConstNeon>,
    )> = (a64_sc2_bw_mode() == A64Sc2BwMode::Neon && derive_s1_r6).then(|| {
        (
            beta_pows.iter().map(|&x| crate::fext::neon::Fq4ConstNeon::new(x)).collect(),
            u0.iter().map(|&x| crate::fext::neon::Fq4ConstNeon::new(x)).collect(),
            u1.iter().map(|&x| crate::fext::neon::Fq4ConstNeon::new(x)).collect(),
        )
    });
    #[cfg(target_arch = "aarch64")]
    let neon_consts_r6_ref = neon_consts_r6.as_ref();

    // SAFETY: `Fq4::ZERO` is all-zero bytes.
    let mut n_tab: Vec<[Fq4; 2]> = unsafe { crate::pool::zeroed_vec(nb) };
    let etr = &et;
    let items: Vec<&mut [[Fq4; 2]]> = n_tab.chunks_mut(2 * CH).collect();
    let parts = crate::pool::par_map_items(threads, items, |c, out| {
        let pair_lo = c * CH;
        let pair_hi = ((c + 1) * CH).min(npairs6);

        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if use_ifma_bw && derive_s1_r6 {
            // SAFETY: `use_ifma_bw` checked `ifma_allowed()` and `l_planes <= 33`.
            let ([s0, sd], al023) = unsafe {
                crate::sc2_avx512::blockw_r6_chunk_ifma(
                    packed_planes,
                    nb,
                    pair_lo,
                    pair_hi,
                    dtab_ref,
                    &beta_pows,
                    &u0,
                    &u1,
                    etr,
                    er,
                    out,
                )
            };
            return ([s0, Fq4::ZERO, sd], al023);
        }

        #[cfg(target_arch = "x86_64")]
        if use_avx2_bw && derive_s1_r6 {
            // SAFETY: `use_avx2_bw` checked `avx2_bmi2_adx_allowed()` and `l_planes <= 33`.
            let ([s0, sd], al023) = unsafe {
                crate::sc2_avx2::blockw_r6_chunk_avx2(
                    packed_planes,
                    nb,
                    pair_lo,
                    pair_hi,
                    dtab_ref,
                    &beta_pows,
                    &u0,
                    &u1,
                    etr,
                    er,
                    out,
                )
            };
            return ([s0, Fq4::ZERO, sd], al023);
        }

        #[cfg(target_arch = "aarch64")]
        if let Some((bp_c, u0_c, u1_c)) = neon_consts_r6_ref {
            // SAFETY: NEON is mandatory on AArch64.
            return unsafe {
                use crate::develop::develop_sc1::load_fq4x2_ptrs;
                use crate::fext::neon::*;
                use core::arch::aarch64::vdupq_n_u64;
                use super::sc2_neon::{decode_word_neon, fq4x2_mul_splits_raw, KaraAcc2};
                let mask32 = vdupq_n_u64(MASK32);
                let v_eps = vdupq_n_u64(EPSILON);
                let z = vdupq_n_u64(0);
                let mut at_s0 = NeonFq4KaraProdAcc2::new();
                let mut at_sd = NeonFq4KaraProdAcc2::new();
                let mut al0 = NeonFq4KaraProdAcc2::new();
                let mut al2 = NeonFq4KaraProdAcc2::new();
                let mut al3 = NeonFq4KaraProdAcc2::new();

                let mut p0 = pair_lo;
                while p0 < pair_hi {
                    let valid = (pair_hi - p0).min(2);
                    let mut q0 = KaraAcc2::new();
                    let mut qd = KaraAcc2::new();
                    let mut nz00 = KaraAcc2::new();
                    let mut nz10 = KaraAcc2::new();
                    let mut nz01 = KaraAcc2::new();
                    let mut nz11 = KaraAcc2::new();
                    let mut sz0 = [z; 4];

                    let a0 = 2 * p0;
                    let b0_idx = a0 + 1;
                    let a1 = a0 + 2;
                    let b1_idx = a0 + 3;

                    for (l, pl) in packed_planes.iter().enumerate() {
                        let w0a = *pl.get_unchecked(a0);
                        let w1a = if b0_idx < nb { *pl.get_unchecked(b0_idx) } else { 0 };
                        let (w0b, w1b) = if valid == 2 {
                            (
                                *pl.get_unchecked(a1),
                                if b1_idx < nb { *pl.get_unchecked(b1_idx) } else { 0 },
                            )
                        } else {
                            (0, 0)
                        };
                        let ev_or = w0a | w0b;
                        let od_or = w1a | w1b;
                        if (ev_or | od_or) == 0 {
                            continue;
                        }
                        let bpk = &bp_c[l].kara;
                        let u0k = &u0_c[l].kara;
                        let u1k = &u1_c[l].kara;

                        let v0 = if ev_or != 0 {
                            let v0a = if w0a != 0 {
                                decode_word_neon(w0a, dtab_ref, v_eps)
                            } else {
                                Fq4::ZERO
                            };
                            let v0b = if w0b != 0 {
                                decode_word_neon(w0b, dtab_ref, v_eps)
                            } else {
                                Fq4::ZERO
                            };
                            let v0 = load_fq4x2_ptrs(&v0a, &v0b);
                            let pv0 = kara9_splits(v0, v_eps);
                            let c0 = fq4x2_mul_splits_raw(&pv0, bpk, mask32, v_eps);
                            sz0 = fq4x2_add(sz0, c0, v_eps);
                            nz00.mac_splits(&pv0, u0k, mask32, v_eps);
                            nz01.mac_splits(&pv0, u1k, mask32, v_eps);
                            let pc0 = kara9_splits(c0, v_eps);
                            q0.mac_splits(&pc0, &pv0, mask32, v_eps);
                            if od_or == 0 {
                                qd.mac_splits(&pc0, &pv0, mask32, v_eps);
                            }
                            v0
                        } else {
                            [z; 4]
                        };
                        if od_or != 0 {
                            let v1a = if w1a != 0 {
                                decode_word_neon(w1a, dtab_ref, v_eps)
                            } else {
                                Fq4::ZERO
                            };
                            let v1b = if w1b != 0 {
                                decode_word_neon(w1b, dtab_ref, v_eps)
                            } else {
                                Fq4::ZERO
                            };
                            let v1 = load_fq4x2_ptrs(&v1a, &v1b);
                            let pv1 = kara9_splits(v1, v_eps);
                            nz10.mac_splits(&pv1, u0k, mask32, v_eps);
                            nz11.mac_splits(&pv1, u1k, mask32, v_eps);
                            if ev_or != 0 {
                                let dv = fq4x2_sub(v1, v0, v_eps);
                                let pdv = kara9_splits(dv, v_eps);
                                let cd = fq4x2_mul_splits_raw(&pdv, bpk, mask32, v_eps);
                                let pcd = kara9_splits(cd, v_eps);
                                qd.mac_splits(&pcd, &pdv, mask32, v_eps);
                            } else {
                                let cd = fq4x2_mul_splits_raw(&pv1, bpk, mask32, v_eps);
                                let pcd = kara9_splits(cd, v_eps);
                                qd.mac_splits(&pcd, &pv1, mask32, v_eps);
                            }
                        }
                    }

                    let g0 = fq4x2_sub(q0.reduce2_vec(v_eps), sz0, v_eps);
                    let gd = qd.reduce2_vec(v_eps);
                    let wp0 = (*etr.get_unchecked(a0)).add(*etr.get_unchecked(b0_idx));
                    let wp1 = if valid == 2 {
                        (*etr.get_unchecked(a1)).add(*etr.get_unchecked(b1_idx))
                    } else {
                        Fq4::ZERO
                    };
                    let w_pair = load_fq4x2_ptrs(&wp0, &wp1);
                    at_s0.mac2(w_pair, g0, mask32, v_eps);
                    at_sd.mac2(w_pair, gd, mask32, v_eps);

                    let n00 = nz00.reduce2_arr(v_eps);
                    let n10 = nz10.reduce2_arr(v_eps);
                    let n01 = nz01.reduce2_arr(v_eps);
                    let n11 = nz11.reduce2_arr(v_eps);

                    let o_idx = 2 * (p0 - pair_lo);
                    out[o_idx] = [n00[0], n01[0]];
                    if b0_idx < nb {
                        out[o_idx + 1] = [n10[0], n11[0]];
                    }
                    let (ea0, eb0) =
                        (*er.get_unchecked(a0), if b0_idx < nb { *er.get_unchecked(b0_idx) } else { Fq4::ZERO });
                    let (na0, nb0) =
                        if class(a0) == 0 { (n00[0], n10[0]) } else { (n01[0], n11[0]) };

                    let (ea1, eb1, na1, nb1) = if valid == 2 {
                        out[o_idx + 2] = [n00[1], n01[1]];
                        if b1_idx < nb {
                            out[o_idx + 3] = [n10[1], n11[1]];
                        }
                        let (na, nb_v) =
                            if class(a1) == 0 { (n00[1], n10[1]) } else { (n01[1], n11[1]) };
                        (
                            *er.get_unchecked(a1),
                            if b1_idx < nb { *er.get_unchecked(b1_idx) } else { Fq4::ZERO },
                            na,
                            nb_v,
                        )
                    } else {
                        (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO, Fq4::ZERO)
                    };

                    let ea = load_fq4x2_ptrs(&ea0, &ea1);
                    let eb = load_fq4x2_ptrs(&eb0, &eb1);
                    let de = fq4x2_sub(eb, ea, v_eps);
                    let ew2 = fq4x2_add(eb, de, v_eps);
                    let ew3 = fq4x2_add(ew2, de, v_eps);

                    let na = load_fq4x2_ptrs(&na0, &na1);
                    let nb_v = load_fq4x2_ptrs(&nb0, &nb1);
                    let dn = fq4x2_sub(nb_v, na, v_eps);
                    let nl2 = fq4x2_add(nb_v, dn, v_eps);
                    let nl3 = fq4x2_add(nl2, dn, v_eps);

                    al0.mac2(ea, na, mask32, v_eps);
                    al2.mac2(ew2, nl2, mask32, v_eps);
                    al3.mac2(ew3, nl3, mask32, v_eps);

                    p0 += valid;
                }

                (
                    [at_s0.reduce_sum(), Fq4::ZERO, at_sd.reduce_sum()],
                    [al0.reduce_sum(), al2.reduce_sum(), al3.reduce_sum()],
                )
            };
        }

        // Generic / AVX2 / ILP / `tau_w[6] == 0` fallback: decodes from shared `64 KiB` `dtab`
        // without allocating per-plane `ptabs`.
        let (mut at, mut al) = ([Pa::default(); 3], [Pa::default(); 3]);
        for i in pair_lo..pair_hi {
            let (a, b) = (2 * i, 2 * i + 1);
            let hb = b < nb;
            let mut q0 = Pa::default();
            let mut q2 = Pa::default();
            let mut qd = Pa::default();
            let mut sz0 = Fq4::ZERO;
            let mut sz1 = Fq4::ZERO;
            let mut nz = [Pa::default(); 4];
            for (l, pl) in packed_planes.iter().enumerate() {
                let w0 = pl[a];
                let w1 = if hb { pl[b] } else { 0 };
                if (w0 | w1) == 0 {
                    continue;
                }
                let bp = beta_pows[l];
                let (u0l, u1l) = (u0[l], u1[l]);
                let v0 = if w0 != 0 {
                    let v = decode_word_compact(w0, dtab_ref);
                    let c0 = bp.mul(v);
                    sz0 = sz0.add(c0);
                    q0.mac(c0, v);
                    nz[0].mac(u0l, v);
                    nz[2].mac(u1l, v);
                    if w1 == 0 {
                        qd.mac(c0, v);
                    }
                    v
                } else {
                    Fq4::ZERO
                };
                if w1 != 0 {
                    let v1 = decode_word_compact(w1, dtab_ref);
                    nz[1].mac(u0l, v1);
                    nz[3].mac(u1l, v1);
                    if !derive_s1_r6 {
                        let c1 = bp.mul(v1);
                        sz1 = sz1.add(c1);
                        q2.mac(c1, v1);
                    }
                    let dv = if w0 != 0 { v1.sub(v0) } else { v1 };
                    qd.mac(bp.mul(dv), dv);
                }
            }
            let w_pair = etr[a].add(etr[b]);
            at[0].mac(w_pair, q0.reduce().sub(sz0));
            if !derive_s1_r6 {
                at[1].mac(w_pair, q2.reduce().sub(sz1));
            }
            at[2].mac(w_pair, qd.reduce());

            let n = nz.map(|acc| acc.reduce());
            let erb = if hb { er[b] } else { Fq4::ZERO };
            let ew = line023(er[a], erb);
            let nl = if class(a) == 0 { line023(n[0], n[1]) } else { line023(n[2], n[3]) };
            for x in 0..3 {
                al[x].mac(ew[x], nl[x]);
            }
            let o = &mut out[2 * (i - pair_lo)..];
            o[0] = [n[0], n[2]];
            if hb {
                o[1] = [n[1], n[3]];
            }
        }
        (red3(at), red3(al))
    });
    let (pt, pl): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
    let (s_bool, s_lin) = (sum3(&pt), sum3(&pl));
    let st = finish_blockw_bool_round(
        s_bool[0],
        (!derive_s1_r6).then_some(s_bool[1]),
        s_bool[2],
        tau_w[6],
        st_running,
    );
    let sl = [s_lin[0], sl_running.sub(s_lin[0]), s_lin[1], s_lin[2]];
    let poly: [Fq4; 4] = std::array::from_fn(|x| e6.mul(st[x]).add(sl[x]));
    sp6.stop();
    let (p_out, mut r) = sink.on_round(tr, 6, poly);
    round_polys.push(p_out);
    sigma.push(r);
    st_running = eval_deg3_ext(&st, r);
    sl_running = eval_quad_012(sl[0], sl[1], sl[2], r);

    // Column-major (SoA) state for rounds 7..=num_vars: `l_planes` plane columns, followed by
    // `N_0`, `N_1`, and class weights `el`, `ec`.
    // On Round 7, pre-scale `dtab` once into `((1 - r) * dtab, r * dtab)` (`128 KiB`) so every
    // folded plane value decodes directly from `(w_{2k}, w_{2k+1})` with zero `Fq4::mul`s.
    let wr = l_planes + 4;
    let (c_n0, c_el) = (l_planes, l_planes + 2);
    let mut dtab0_box: Box<[[Fq4; 256]; 8]> =
        vec![[Fq4::ZERO; 256]; 8].into_boxed_slice().try_into().ok().unwrap();
    let mut dtab1_box: Box<[[Fq4; 256]; 8]> =
        vec![[Fq4::ZERO; 256]; 8].into_boxed_slice().try_into().ok().unwrap();
    let r6_omr = Fq4::ONE.sub(r);
    for pos in 0..8 {
        crate::develop::qeq_scale_run(&dtab_box[pos], &mut dtab0_box[pos], r6_omr);
        crate::develop::qeq_scale_run(&dtab_box[pos], &mut dtab1_box[pos], r);
    }
    drop(dtab_box);
    let mut r7_tabs = Some((dtab0_box, dtab1_box, n_tab));

    #[cfg(target_arch = "aarch64")]
    let neon_bp_c: Option<Vec<crate::fext::neon::Fq4ConstNeon>> =
        (a64_sc2_bw_mode() == A64Sc2BwMode::Neon)
            .then(|| beta_pows.iter().map(|&x| crate::fext::neon::Fq4ConstNeon::new(x)).collect());
    #[cfg(target_arch = "aarch64")]
    let neon_bp_c_ref = neon_bp_c.as_deref();

    let mut n_cur = nb;
    let mut cur_stride = 0usize;
    let mut cur: Vec<Fq4> = Vec::new();
    let mut nxt: Vec<Fq4> = Vec::new();
    for round in 7..=num_vars {
        fold_et(&mut et, r);
        let n_dst = n_cur.div_ceil(2);
        let et_k = (round < num_vars).then_some(&et[..]);
        let derive_s1 = round < num_vars && !tau_w[round].is_zero();
        let npairs = n_dst.div_ceil(2);
        let nxt_stride = 2 * npairs;
        if nxt.len() < wr * nxt_stride {
            // SAFETY: all-zero bytes are `Fq4::ZERO`.
            nxt = unsafe { crate::pool::zeroed_vec(wr * nxt_stride) };
        }
        let _spk = crate::vtime::span(if round == 7 { "fw_r7" } else { "fw_rk" });
        let src_cols: Option<Vec<&[Fq4]>> = (round > 7).then(|| {
            (0..wr).map(|col| &cur[col * cur_stride..col * cur_stride + n_cur]).collect()
        });
        let src_cols_ref = src_cols.as_deref();
        let r7_ref = r7_tabs.as_ref();

        let ch = npairs.div_ceil(4 * threads).clamp(64, CH);
        let nchunks = npairs.div_ceil(ch);
        let mut col_chunks: Vec<Vec<&mut [Fq4]>> =
            (0..nchunks).map(|_| Vec::with_capacity(wr)).collect();
        if nxt_stride > 0 {
            for col_buf in nxt[..wr * nxt_stride].chunks_mut(nxt_stride) {
                for (ci, sl) in col_buf.chunks_mut(2 * ch).enumerate() {
                    col_chunks[ci].push(sl);
                }
            }
        }
        let parts = crate::pool::par_map_items(threads, col_chunks, |c, mut out_cols| {
            let pair_lo = c * ch;
            let pair_hi = ((c + 1) * ch).min(npairs);

            #[allow(unused_mut)]
            let (mut i_start, mut at_vec, mut al_vec) =
                (pair_lo, [Fq4::ZERO; 3], [Fq4::ZERO; 3]);

            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if use_ifma_bw && (et_k.is_none() || derive_s1) {
                // SAFETY: `use_ifma_bw` checked `ifma_allowed()` and `l_planes <= 33`.
                let (next_i, [s0, sd], al023) = unsafe {
                    match src_cols_ref {
                        None => {
                            let (d0, d1, nt) = r7_ref.unwrap();
                            crate::sc2_avx512::blockw_r7_soa_ifma(
                                packed_planes,
                                nb,
                                n_dst,
                                pair_lo,
                                pair_hi,
                                r,
                                d0,
                                d1,
                                nt,
                                er,
                                &beta_pows,
                                et_k,
                                &mut out_cols,
                            )
                        }
                        Some(sc) => crate::sc2_avx512::blockw_rk_soa_ifma(
                            sc,
                            n_cur,
                            pair_lo,
                            pair_hi,
                            l_planes,
                            r,
                            &beta_pows,
                            et_k,
                            &mut out_cols,
                        ),
                    }
                };
                i_start = next_i;
                at_vec = [s0, Fq4::ZERO, sd];
                al_vec = al023;
            }

            #[cfg(target_arch = "x86_64")]
            if use_avx2_bw && (et_k.is_none() || derive_s1) {
                // SAFETY: `use_avx2_bw` checked `avx2_bmi2_adx_allowed()` and `l_planes <= 33`.
                let (next_i, [s0, sd], al023) = unsafe {
                    match src_cols_ref {
                        None => {
                            let (d0, d1, nt) = r7_ref.unwrap();
                            crate::sc2_avx2::blockw_r7_soa_avx2(
                                packed_planes,
                                nb,
                                n_dst,
                                pair_lo,
                                pair_hi,
                                r,
                                d0,
                                d1,
                                nt,
                                er,
                                &beta_pows,
                                et_k,
                                &mut out_cols,
                            )
                        }
                        Some(sc) => crate::sc2_avx2::blockw_rk_soa_avx2(
                            sc,
                            n_cur,
                            pair_lo,
                            pair_hi,
                            l_planes,
                            r,
                            &beta_pows,
                            et_k,
                            &mut out_cols,
                        ),
                    }
                };
                i_start = next_i;
                at_vec = [s0, Fq4::ZERO, sd];
                al_vec = al023;
            }

            #[cfg(target_arch = "aarch64")]
            if let Some(bp_c) = neon_bp_c_ref.filter(|_| et_k.is_none() || derive_s1) {
                // SAFETY: NEON is mandatory on AArch64.
                let (next_i, [s0, sd], al023) = unsafe {
                    use crate::develop::develop_sc1::load_fq4x2_ptrs;
                    use crate::fext::neon::*;
                    use core::arch::aarch64::{vdupq_n_u64, vtrn1q_u64, vtrn2q_u64};
                    use super::sc2_neon::{
                        decode_word_pair_neon, fq4x2_is_zero, fq4x2_mul_splits_raw, KaraAcc2,
                    };
                    let mask32 = vdupq_n_u64(MASK32);
                    let v_eps = vdupq_n_u64(EPSILON);
                    let z = vdupq_n_u64(0);
                    let rc = Fq4ConstNeon::new(r);
                    let mut at_s0 = NeonFq4KaraProdAcc2::new();
                    let mut at_sd = NeonFq4KaraProdAcc2::new();
                    let mut al0 = NeonFq4KaraProdAcc2::new();
                    let mut al2 = NeonFq4KaraProdAcc2::new();
                    let mut al3 = NeonFq4KaraProdAcc2::new();
                    let mut i = pair_lo;

                    match src_cols_ref {
                        None => {
                            let (d0, d1, nt) = r7_ref.unwrap();
                            while i < pair_hi {
                                let valid = (pair_hi - i).min(2);
                                let out_off = 2 * (i - pair_lo);
                                let mut q0 = KaraAcc2::new();
                                let mut qd = KaraAcc2::new();
                                let mut sz0 = [z; 4];

                                for (l, pl) in packed_planes.iter().enumerate() {
                                    let dst = out_cols[l].as_mut_ptr().add(out_off);
                                    let b00 = 4 * i;
                                    let w00a = if b00 < nb { *pl.get_unchecked(b00) } else { 0 };
                                    let w01a = if b00 + 1 < nb { *pl.get_unchecked(b00 + 1) } else { 0 };
                                    let d0a = decode_word_pair_neon(w00a, w01a, d0, d1, v_eps);
                                    *dst = d0a;
                                    let (w10a, w11a, d1a) = if 2 * i + 1 < n_dst {
                                        let w10 = if b00 + 2 < nb { *pl.get_unchecked(b00 + 2) } else { 0 };
                                        let w11 = if b00 + 3 < nb { *pl.get_unchecked(b00 + 3) } else { 0 };
                                        (w10, w11, decode_word_pair_neon(w10, w11, d0, d1, v_eps))
                                    } else {
                                        (0, 0, Fq4::ZERO)
                                    };
                                    *dst.add(1) = d1a;

                                    let (w00b, w01b, w10b, w11b, d0b, d1b) = if valid == 2 {
                                        let b10 = 4 * (i + 1);
                                        let w00 = if b10 < nb { *pl.get_unchecked(b10) } else { 0 };
                                        let w01 = if b10 + 1 < nb { *pl.get_unchecked(b10 + 1) } else { 0 };
                                        let d0v = decode_word_pair_neon(w00, w01, d0, d1, v_eps);
                                        *dst.add(2) = d0v;
                                        let (w10, w11, d1v) = if 2 * (i + 1) + 1 < n_dst {
                                            let a = if b10 + 2 < nb { *pl.get_unchecked(b10 + 2) } else { 0 };
                                            let b = if b10 + 3 < nb { *pl.get_unchecked(b10 + 3) } else { 0 };
                                            (a, b, decode_word_pair_neon(a, b, d0, d1, v_eps))
                                        } else {
                                            (0, 0, Fq4::ZERO)
                                        };
                                        *dst.add(3) = d1v;
                                        (w00, w01, w10, w11, d0v, d1v)
                                    } else {
                                        (0, 0, 0, 0, Fq4::ZERO, Fq4::ZERO)
                                    };

                                    if et_k.is_some() {
                                        let ev_or = w00a | w01a | w00b | w01b;
                                        let od_or = w10a | w11a | w10b | w11b;
                                        if (ev_or | od_or) == 0 {
                                            continue;
                                        }
                                        let bpk = &bp_c[l].kara;
                                        let v0 = load_fq4x2_ptrs(&d0a, &d0b);
                                        let v1 = load_fq4x2_ptrs(&d1a, &d1b);
                                        if ev_or != 0 {
                                            let pv0 = kara9_splits(v0, v_eps);
                                            let c0 = fq4x2_mul_splits_raw(&pv0, bpk, mask32, v_eps);
                                            sz0 = fq4x2_add(sz0, c0, v_eps);
                                            let pc0 = kara9_splits(c0, v_eps);
                                            q0.mac_splits(&pc0, &pv0, mask32, v_eps);
                                            if od_or == 0 {
                                                qd.mac_splits(&pc0, &pv0, mask32, v_eps);
                                            }
                                        }
                                        if od_or != 0 {
                                            let dv = if ev_or != 0 { fq4x2_sub(v1, v0, v_eps) } else { v1 };
                                            let pdv = kara9_splits(dv, v_eps);
                                            let cd = fq4x2_mul_splits_raw(&pdv, bpk, mask32, v_eps);
                                            let pcd = kara9_splits(cd, v_eps);
                                            qd.mac_splits(&pcd, &pdv, mask32, v_eps);
                                        }
                                    }
                                }

                                let lerp = |x: Fq4, y: Fq4| {
                                    if x.is_zero() && y.is_zero() {
                                        Fq4::ZERO
                                    } else {
                                        x.add(r.mul(y.sub(x)))
                                    }
                                };
                                for row_off in 0..2 * valid {
                                    let dst_idx = 2 * i + row_off;
                                    let idx = out_off + row_off;
                                    if dst_idx >= n_dst {
                                        out_cols[c_n0][idx] = Fq4::ZERO;
                                        out_cols[c_n0 + 1][idx] = Fq4::ZERO;
                                        out_cols[c_el][idx] = Fq4::ZERO;
                                        out_cols[c_el + 1][idx] = Fq4::ZERO;
                                    } else {
                                        let a = 2 * dst_idx;
                                        let b = a + 1;
                                        let na = if a < nb { nt[a] } else { [Fq4::ZERO; 2] };
                                        let nb_v = if b < nb { nt[b] } else { [Fq4::ZERO; 2] };
                                        let era = if a < nb { er[a] } else { Fq4::ZERO };
                                        let erb = if b < nb { er[b] } else { Fq4::ZERO };
                                        out_cols[c_n0][idx] = lerp(na[0], nb_v[0]);
                                        out_cols[c_n0 + 1][idx] = lerp(na[1], nb_v[1]);
                                        let ch_c = class(a);
                                        out_cols[c_el + ch_c][idx] = lerp(era, erb);
                                        out_cols[c_el + 1 - ch_c][idx] = Fq4::ZERO;
                                    }
                                }

                                if let Some(et_s) = et_k {
                                    let g0 = fq4x2_sub(q0.reduce2_vec(v_eps), sz0, v_eps);
                                    let gd = qd.reduce2_vec(v_eps);
                                    let wp0 = (*et_s.get_unchecked(2 * i))
                                        .add(*et_s.get_unchecked(2 * i + 1));
                                    let wp1 = if valid == 2 {
                                        (*et_s.get_unchecked(2 * i + 2))
                                            .add(*et_s.get_unchecked(2 * i + 3))
                                    } else {
                                        Fq4::ZERO
                                    };
                                    let w_pair = load_fq4x2_ptrs(&wp0, &wp1);
                                    at_s0.mac2(w_pair, g0, mask32, v_eps);
                                    at_sd.mac2(w_pair, gd, mask32, v_eps);

                                    let load_pair = |col: usize| -> (Fq4x2, Fq4x2) {
                                        let sl = &out_cols[col];
                                        let a0 = sl[out_off];
                                        let b0 = sl[out_off + 1];
                                        let (a1, b1) = if valid == 2 {
                                            (sl[out_off + 2], sl[out_off + 3])
                                        } else {
                                            (Fq4::ZERO, Fq4::ZERO)
                                        };
                                        (load_fq4x2_ptrs(&a0, &a1), load_fq4x2_ptrs(&b0, &b1))
                                    };
                                    let (n0_0, n0_1) = load_pair(c_n0);
                                    let (n1_0, n1_1) = load_pair(c_n0 + 1);
                                    let (el_0, el_1) = load_pair(c_el);
                                    let (ec_0, ec_1) = load_pair(c_el + 1);

                                    let dn0 = fq4x2_sub(n0_1, n0_0, v_eps);
                                    let n0_2 = fq4x2_add(n0_1, dn0, v_eps);
                                    let n0_3 = fq4x2_add(n0_2, dn0, v_eps);
                                    let del = fq4x2_sub(el_1, el_0, v_eps);
                                    let el_2 = fq4x2_add(el_1, del, v_eps);
                                    let el_3 = fq4x2_add(el_2, del, v_eps);
                                    al0.mac2(el_0, n0_0, mask32, v_eps);
                                    al2.mac2(el_2, n0_2, mask32, v_eps);
                                    al3.mac2(el_3, n0_3, mask32, v_eps);

                                    let dn1 = fq4x2_sub(n1_1, n1_0, v_eps);
                                    let n1_2 = fq4x2_add(n1_1, dn1, v_eps);
                                    let n1_3 = fq4x2_add(n1_2, dn1, v_eps);
                                    let dec = fq4x2_sub(ec_1, ec_0, v_eps);
                                    let ec_2 = fq4x2_add(ec_1, dec, v_eps);
                                    let ec_3 = fq4x2_add(ec_2, dec, v_eps);
                                    al0.mac2(ec_0, n1_0, mask32, v_eps);
                                    al2.mac2(ec_2, n1_2, mask32, v_eps);
                                    al3.mac2(ec_3, n1_3, mask32, v_eps);
                                }
                                i += valid;
                            }
                        }
                        Some(sc) => {
                            while i + 2 <= pair_hi && 4 * i + 8 <= n_cur {
                                let src_off = 4 * i;
                                let out_off = 2 * (i - pair_lo);
                                let mut q0 = KaraAcc2::new();
                                let mut qd = KaraAcc2::new();
                                let mut sz0 = [z; 4];

                                for (l, bpc) in bp_c.iter().enumerate() {
                                    let sp = sc[l].as_ptr().add(src_off);
                                    let dp = out_cols[l].as_mut_ptr().add(out_off);
                                    let s0 = load_fq4x2_ptrs(sp, sp.add(2));
                                    let s1 = load_fq4x2_ptrs(sp.add(1), sp.add(3));
                                    let s2 = load_fq4x2_ptrs(sp.add(4), sp.add(6));
                                    let s3 = load_fq4x2_ptrs(sp.add(5), sp.add(7));
                                    let z01 = fq4x2_is_zero(s0) && fq4x2_is_zero(s1);
                                    let z23 = fq4x2_is_zero(s2) && fq4x2_is_zero(s3);
                                    if z01 && z23 {
                                        store_fq4x2_ptr(dp, [z; 4]);
                                        store_fq4x2_ptr(dp.add(2), [z; 4]);
                                        continue;
                                    }
                                    let f01 = if z01 {
                                        [z; 4]
                                    } else {
                                        fq4x2_add(
                                            s0,
                                            fq4x2_mul_const_raw(
                                                fq4x2_sub(s1, s0, v_eps),
                                                &rc,
                                                mask32,
                                                v_eps,
                                            ),
                                            v_eps,
                                        )
                                    };
                                    let f23 = if z23 {
                                        [z; 4]
                                    } else {
                                        fq4x2_add(
                                            s2,
                                            fq4x2_mul_const_raw(
                                                fq4x2_sub(s3, s2, v_eps),
                                                &rc,
                                                mask32,
                                                v_eps,
                                            ),
                                            v_eps,
                                        )
                                    };
                                    store_fq4x2_ptr(dp, f01);
                                    store_fq4x2_ptr(dp.add(2), f23);

                                    if et_k.is_some() {
                                        let v0: Fq4x2 = core::array::from_fn(|c_i| {
                                            vtrn1q_u64(f01[c_i], f23[c_i])
                                        });
                                        let v1: Fq4x2 = core::array::from_fn(|c_i| {
                                            vtrn2q_u64(f01[c_i], f23[c_i])
                                        });
                                        let bpk = &bpc.kara;
                                        let pv0 = kara9_splits(v0, v_eps);
                                        let c0 = fq4x2_mul_splits_raw(&pv0, bpk, mask32, v_eps);
                                        sz0 = fq4x2_add(sz0, c0, v_eps);
                                        let pc0 = kara9_splits(c0, v_eps);
                                        q0.mac_splits(&pc0, &pv0, mask32, v_eps);
                                        let dv = fq4x2_sub(v1, v0, v_eps);
                                        let pdv = kara9_splits(dv, v_eps);
                                        let cd = fq4x2_mul_splits_raw(&pdv, bpk, mask32, v_eps);
                                        let pcd = kara9_splits(cd, v_eps);
                                        qd.mac_splits(&pcd, &pdv, mask32, v_eps);
                                    }
                                }

                                let mut mp: [(Fq4x2, Fq4x2); 4] = [([z; 4], [z; 4]); 4];
                                for (mc, col) in
                                    [c_n0, c_n0 + 1, c_el, c_el + 1].into_iter().enumerate()
                                {
                                    let sp = sc[col].as_ptr().add(src_off);
                                    let dp = out_cols[col].as_mut_ptr().add(out_off);
                                    let s0 = load_fq4x2_ptrs(sp, sp.add(2));
                                    let s1 = load_fq4x2_ptrs(sp.add(1), sp.add(3));
                                    let s2 = load_fq4x2_ptrs(sp.add(4), sp.add(6));
                                    let s3 = load_fq4x2_ptrs(sp.add(5), sp.add(7));
                                    let f01 = fq4x2_add(
                                        s0,
                                        fq4x2_mul_const_raw(
                                            fq4x2_sub(s1, s0, v_eps),
                                            &rc,
                                            mask32,
                                            v_eps,
                                        ),
                                        v_eps,
                                    );
                                    let f23 = fq4x2_add(
                                        s2,
                                        fq4x2_mul_const_raw(
                                            fq4x2_sub(s3, s2, v_eps),
                                            &rc,
                                            mask32,
                                            v_eps,
                                        ),
                                        v_eps,
                                    );
                                    store_fq4x2_ptr(dp, f01);
                                    store_fq4x2_ptr(dp.add(2), f23);
                                    if et_k.is_some() {
                                        mp[mc] = (
                                            core::array::from_fn(|c_i| {
                                                vtrn1q_u64(f01[c_i], f23[c_i])
                                            }),
                                            core::array::from_fn(|c_i| {
                                                vtrn2q_u64(f01[c_i], f23[c_i])
                                            }),
                                        );
                                    }
                                }

                                if let Some(et_s) = et_k {
                                    let g0 = fq4x2_sub(q0.reduce2_vec(v_eps), sz0, v_eps);
                                    let gd = qd.reduce2_vec(v_eps);
                                    let wp0 = (*et_s.get_unchecked(2 * i))
                                        .add(*et_s.get_unchecked(2 * i + 1));
                                    let wp1 = (*et_s.get_unchecked(2 * i + 2))
                                        .add(*et_s.get_unchecked(2 * i + 3));
                                    let w_pair = load_fq4x2_ptrs(&wp0, &wp1);
                                    at_s0.mac2(w_pair, g0, mask32, v_eps);
                                    at_sd.mac2(w_pair, gd, mask32, v_eps);

                                    let (n0_0, n0_1) = mp[0];
                                    let (n1_0, n1_1) = mp[1];
                                    let (el_0, el_1) = mp[2];
                                    let (ec_0, ec_1) = mp[3];

                                    let dn0 = fq4x2_sub(n0_1, n0_0, v_eps);
                                    let n0_2 = fq4x2_add(n0_1, dn0, v_eps);
                                    let n0_3 = fq4x2_add(n0_2, dn0, v_eps);
                                    let del = fq4x2_sub(el_1, el_0, v_eps);
                                    let el_2 = fq4x2_add(el_1, del, v_eps);
                                    let el_3 = fq4x2_add(el_2, del, v_eps);
                                    al0.mac2(el_0, n0_0, mask32, v_eps);
                                    al2.mac2(el_2, n0_2, mask32, v_eps);
                                    al3.mac2(el_3, n0_3, mask32, v_eps);

                                    let dn1 = fq4x2_sub(n1_1, n1_0, v_eps);
                                    let n1_2 = fq4x2_add(n1_1, dn1, v_eps);
                                    let n1_3 = fq4x2_add(n1_2, dn1, v_eps);
                                    let dec = fq4x2_sub(ec_1, ec_0, v_eps);
                                    let ec_2 = fq4x2_add(ec_1, dec, v_eps);
                                    let ec_3 = fq4x2_add(ec_2, dec, v_eps);
                                    al0.mac2(ec_0, n1_0, mask32, v_eps);
                                    al2.mac2(ec_2, n1_2, mask32, v_eps);
                                    al3.mac2(ec_3, n1_3, mask32, v_eps);
                                }
                                i += 2;
                            }
                        }
                    }

                    (
                        i,
                        [at_s0.reduce_sum(), at_sd.reduce_sum()],
                        [al0.reduce_sum(), al2.reduce_sum(), al3.reduce_sum()],
                    )
                };
                i_start = next_i;
                at_vec = [s0, Fq4::ZERO, sd];
                al_vec = al023;
            }

            let (mut at, mut al) = ([Pa::default(); 3], [Pa::default(); 3]);
            let lerp = |x: Fq4, y: Fq4| {
                if x.is_zero() && y.is_zero() {
                    Fq4::ZERO
                } else {
                    x.add(r.mul(y.sub(x)))
                }
            };
            for i in i_start..pair_hi {
                let out_off = 2 * (i - pair_lo);
                let nrows = if 2 * i + 1 < n_dst { 2 } else { 1 };
                let mut q0 = Pa::default();
                let mut q2 = Pa::default();
                let mut qd = Pa::default();
                let mut sz0 = Fq4::ZERO;
                let mut sz1 = Fq4::ZERO;

                match src_cols_ref {
                    Some(sc) => {
                        let base = 4 * i;
                        for (l, &bp) in beta_pows.iter().enumerate() {
                            let sl = sc[l];
                            let a0 = if base < n_cur { sl[base] } else { Fq4::ZERO };
                            let b0 = if base + 1 < n_cur { sl[base + 1] } else { Fq4::ZERO };
                            let v0 = lerp(a0, b0);
                            out_cols[l][out_off] = v0;
                            let v1 = if nrows == 2 {
                                let a1 = if base + 2 < n_cur { sl[base + 2] } else { Fq4::ZERO };
                                let b1 = if base + 3 < n_cur { sl[base + 3] } else { Fq4::ZERO };
                                lerp(a1, b1)
                            } else {
                                Fq4::ZERO
                            };
                            out_cols[l][out_off + 1] = v1;
                            if et_k.is_some() && (!v0.is_zero() || !v1.is_zero()) {
                                if !v0.is_zero() {
                                    let c0 = bp.mul(v0);
                                    sz0 = sz0.add(c0);
                                    q0.mac(c0, v0);
                                    if v1.is_zero() {
                                        qd.mac(c0, v0);
                                    }
                                }
                                if !v1.is_zero() {
                                    if !derive_s1 {
                                        let c1 = bp.mul(v1);
                                        sz1 = sz1.add(c1);
                                        q2.mac(c1, v1);
                                    }
                                    let dv = if !v0.is_zero() { v1.sub(v0) } else { v1 };
                                    qd.mac(bp.mul(dv), dv);
                                }
                            }
                        }
                        for col in [c_n0, c_n0 + 1, c_el, c_el + 1] {
                            let sl = sc[col];
                            let a0 = if base < n_cur { sl[base] } else { Fq4::ZERO };
                            let b0 = if base + 1 < n_cur { sl[base + 1] } else { Fq4::ZERO };
                            out_cols[col][out_off] = lerp(a0, b0);
                            out_cols[col][out_off + 1] = if nrows == 2 {
                                let a1 = if base + 2 < n_cur { sl[base + 2] } else { Fq4::ZERO };
                                let b1 = if base + 3 < n_cur { sl[base + 3] } else { Fq4::ZERO };
                                lerp(a1, b1)
                            } else {
                                Fq4::ZERO
                            };
                        }
                    }
                    None => {
                        let (d0, d1, nt) = r7_ref.unwrap();
                        let b00 = 4 * i;
                        for (l, pl) in packed_planes.iter().enumerate() {
                            let w00 = if b00 < nb { pl[b00] } else { 0 };
                            let w01 = if b00 + 1 < nb { pl[b00 + 1] } else { 0 };
                            let v0 = decode_word_pair(w00, w01, d0, d1);
                            out_cols[l][out_off] = v0;
                            let v1 = if nrows == 2 {
                                let w10 = if b00 + 2 < nb { pl[b00 + 2] } else { 0 };
                                let w11 = if b00 + 3 < nb { pl[b00 + 3] } else { 0 };
                                decode_word_pair(w10, w11, d0, d1)
                            } else {
                                Fq4::ZERO
                            };
                            out_cols[l][out_off + 1] = v1;
                            if et_k.is_some() && (!v0.is_zero() || !v1.is_zero()) {
                                let bp = beta_pows[l];
                                if !v0.is_zero() {
                                    let c0 = bp.mul(v0);
                                    sz0 = sz0.add(c0);
                                    q0.mac(c0, v0);
                                    if v1.is_zero() {
                                        qd.mac(c0, v0);
                                    }
                                }
                                if !v1.is_zero() {
                                    if !derive_s1 {
                                        let c1 = bp.mul(v1);
                                        sz1 = sz1.add(c1);
                                        q2.mac(c1, v1);
                                    }
                                    let dv = if !v0.is_zero() { v1.sub(v0) } else { v1 };
                                    qd.mac(bp.mul(dv), dv);
                                }
                            }
                        }
                        for h in 0..2 {
                            let idx = out_off + h;
                            if h < nrows {
                                let dst_idx = 2 * i + h;
                                let a = 2 * dst_idx;
                                let b = a + 1;
                                let na = if a < nb { nt[a] } else { [Fq4::ZERO; 2] };
                                let nb_v = if b < nb { nt[b] } else { [Fq4::ZERO; 2] };
                                let era = if a < nb { er[a] } else { Fq4::ZERO };
                                let erb = if b < nb { er[b] } else { Fq4::ZERO };
                                out_cols[c_n0][idx] = lerp(na[0], nb_v[0]);
                                out_cols[c_n0 + 1][idx] = lerp(na[1], nb_v[1]);
                                let ch_c = class(a);
                                out_cols[c_el + ch_c][idx] = lerp(era, erb);
                                out_cols[c_el + 1 - ch_c][idx] = Fq4::ZERO;
                            } else {
                                out_cols[c_n0][idx] = Fq4::ZERO;
                                out_cols[c_n0 + 1][idx] = Fq4::ZERO;
                                out_cols[c_el][idx] = Fq4::ZERO;
                                out_cols[c_el + 1][idx] = Fq4::ZERO;
                            }
                        }
                    }
                }

                let Some(et_k) = et_k else { continue };
                let w_pair = et_k[2 * i].add(et_k[2 * i + 1]);
                at[0].mac(w_pair, q0.reduce().sub(sz0));
                if !derive_s1 {
                    at[1].mac(w_pair, q2.reduce().sub(sz1));
                }
                at[2].mac(w_pair, qd.reduce());

                let el = line023(out_cols[c_el][out_off], out_cols[c_el][out_off + 1]);
                let ec = line023(out_cols[c_el + 1][out_off], out_cols[c_el + 1][out_off + 1]);
                let n0 = line023(out_cols[c_n0][out_off], out_cols[c_n0][out_off + 1]);
                let n1 = line023(out_cols[c_n0 + 1][out_off], out_cols[c_n0 + 1][out_off + 1]);
                for x in 0..3 {
                    al[x].mac(el[x], n0[x]);
                    al[x].mac(ec[x], n1[x]);
                }
            }
            let rt = red3(at);
            let rl = red3(al);
            (
                std::array::from_fn(|x| at_vec[x].add(rt[x])),
                std::array::from_fn(|x| al_vec[x].add(rl[x])),
            )
        });
        if round == 7 {
            r7_tabs = None;
        }
        let (pt, pl): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        let (s_bool, s_lin) = (sum3(&pt), sum3(&pl));
        std::mem::swap(&mut cur, &mut nxt);
        cur_stride = nxt_stride;
        n_cur = n_dst;
        if round == num_vars {
            break;
        }
        let st = finish_blockw_bool_round(
            s_bool[0],
            (!derive_s1).then_some(s_bool[1]),
            s_bool[2],
            tau_w[round],
            st_running,
        );
        let sl = [s_lin[0], sl_running.sub(s_lin[0]), s_lin[1], s_lin[2]];
        let poly: [Fq4; 4] = std::array::from_fn(|x| e6.mul(st[x]).add(sl[x]));
        let (p_out, rr) = sink.on_round(tr, round, poly);
        round_polys.push(p_out);
        sigma.push(rr);
        st_running = eval_deg3_ext(&st, rr);
        sl_running = eval_quad_012(sl[0], sl[1], sl[2], rr);
        r = rr;
    }
    let nu_bits: Vec<Fq4> =
        (0..l_planes).map(|l| if n_cur == 0 { Fq4::ZERO } else { cur[l * cur_stride] }).collect();
    (round_polys, sigma, nu_bits)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn bench_blockw_kernels(reps: usize) {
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
    println!("KB bw_sc2_default_mode={:?}", a64_sc2_bw_mode());

    let mut s = 0x1319_8a2e_0370_7344u64;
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

    // Real 22-plane DCT `SC2_rem` shape (`CH = 2048` pairs = `4096` blocks x `22` planes).
    let l_planes = 22usize;
    let npairs = 2048usize;
    let nb = 2 * npairs;
    let planes: Vec<Vec<u64>> = (0..l_planes)
        .map(|_| (0..nb).map(|b| if b % 5 == 0 { 0 } else { lcg_u64(&mut s) }).collect())
        .collect();
    let eq6: Vec<Fq4> = (0..64).map(|_| lcg_fq4(&mut s)).collect();
    let beta_pows: Vec<Fq4> = (0..l_planes).map(|_| lcg_fq4(&mut s)).collect();
    let u0: Vec<Fq4> = (0..l_planes).map(|_| lcg_fq4(&mut s)).collect();
    let u1: Vec<Fq4> = (0..l_planes).map(|_| lcg_fq4(&mut s)).collect();
    let eth: Vec<Fq4> = (0..nb).map(|_| lcg_fq4(&mut s)).collect();
    let er: Vec<Fq4> = (0..nb).map(|_| lcg_fq4(&mut s)).collect();

    // 1. Round-3 frequency cross-sum pass (`4096` blocks x `22` planes).
    let v3: Vec<Fq4> = (0..256).map(|i| if i == 0 { Fq4::ZERO } else { lcg_fq4(&mut s) }).collect();
    let v3s: Vec<Vec<Fq4>> =
        beta_pows.iter().map(|b| v3.iter().map(|t| t.mul(*b)).collect()).collect();
    let xt: Vec<&[Fq4]> = v3s.iter().flat_map(|t| [&t[..]; 4]).collect();
    let yt: Vec<&[Fq4]> = vec![&v3[..]; 4];
    let _ = (&xt, &yt);
    let bp_units = (nb * l_planes) as f64;

    let ns_r3_old = run_best(reps, || {
        let mut z = [Pa::default(); 4];
        for blk in 0..nb {
            let mut cs = [Fq4::ZERO; 4];
            for (l, pl) in planes.iter().enumerate() {
                let w = pl[blk];
                if w == 0 {
                    continue;
                }
                let t = &v3s[l];
                for g in 0..4 {
                    let (a, b) = (byte_of(w, 2 * g), byte_of(w, 2 * g + 1));
                    if a != 0 && b != 0 {
                        cs[g] = cs[g].add(t[a].mul(v3[b]));
                    }
                }
            }
            for g in 0..4 {
                if !cs[g].is_zero() {
                    z[g].mac(eth[blk], cs[g]);
                }
            }
        }
        black_box(z.map(|a| a.reduce()));
    });
    println!("KB bw_sc2_r3_cross variant=old_scalar ns_per_blk_plane={:.2}", ns_r3_old / bp_units);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let plane_slices: Vec<&[u64]> = planes.iter().map(Vec::as_slice).collect();
        let ns_r3_ifma = run_best(reps, || unsafe {
            black_box(crate::sc2_avx512::sc2_cross_sums_ifma::<4, 1, 1>(
                black_box(&plane_slices),
                0,
                nb,
                &[[0], [2], [4], [6]],
                &[[1], [3], [5], [7]],
                &xt,
                &yt,
                &eth,
            ));
        });
        println!("KB bw_sc2_r3_cross variant=ifma ns_per_blk_plane={:.2}", ns_r3_ifma / bp_units);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let plane_slices: Vec<&[u64]> = planes.iter().map(Vec::as_slice).collect();
        let ns_r3_neon = run_best(reps, || unsafe {
            black_box(sc2_cross_sums_neon::<4, 1, 1>(
                black_box(&plane_slices),
                0,
                nb,
                &[[0], [2], [4], [6]],
                &[[1], [3], [5], [7]],
                &xt,
                &yt,
                &eth,
            ));
        });
        println!("KB bw_sc2_r3_cross variant=neon ns_per_blk_plane={:.2}", ns_r3_neon / bp_units);
    }

    // 2. Round-6 (`2048` pairs x `22` planes): `8.65 MiB` `Lz` pair-outer vs L2-tiled `192 KiB` `Fq4`.
    let dtab_lz: Vec<Lz> = (0..8)
        .flat_map(|pos| subset_sums(&eq6[8 * pos..8 * pos + 8]).into_iter().map(Lz::of))
        .collect();
    let scaled_tab = |c: Fq4| -> Vec<Lz> {
        (0..8)
            .flat_map(|pos| {
                let e: Vec<Fq4> = eq6[8 * pos..8 * pos + 8].iter().map(|x| x.mul(c)).collect();
                subset_sums(&e).into_iter().map(Lz::of)
            })
            .collect()
    };
    let ptabs_lz: Vec<[Vec<Lz>; 3]> =
        (0..l_planes).map(|l| [scaled_tab(beta_pows[l]), scaled_tab(u0[l]), scaled_tab(u1[l])]).collect();
    let pp_units = (npairs * l_planes) as f64;

    let ns_r6_old = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for i in 0..npairs {
            let (a, b) = (2 * i, 2 * i + 1);
            let mut q = [Pa::default(); 3];
            let mut sz = [Lz::ZERO; 2];
            let mut nz = [Lz::ZERO; 4];
            for (l, pl) in planes.iter().enumerate() {
                let (w0, w1) = (pl[a], pl[b]);
                if (w0 | w1) == 0 {
                    continue;
                }
                let t = &ptabs_lz[l];
                let mut vc = [[Fq4::ZERO; 2]; 2];
                for (h, w) in [w0, w1].into_iter().enumerate() {
                    if w == 0 {
                        continue;
                    }
                    let (mut v, mut cz) = (Lz::ZERO, Lz::ZERO);
                    for pos in 0..8 {
                        let k = pos * 256 + byte_of(w, pos);
                        v.add(&dtab_lz[k]);
                        cz.add(&t[0][k]);
                        nz[h].add(&t[1][k]);
                        nz[2 + h].add(&t[2][k]);
                    }
                    sz[h].add(&cz);
                    vc[h] = [v.reduce_short(), cz.reduce_short()];
                }
                if w0 != 0 {
                    q[0].mac(vc[0][1], vc[0][0]);
                    if w1 != 0 {
                        q[1].mac(vc[0][1], vc[1][0]);
                    }
                }
                if w1 != 0 {
                    q[2].mac(vc[1][1], vc[1][0]);
                }
            }
            acc = acc.add(q[0].reduce()).add(sz[0].reduce()).add(nz[0].reduce());
        }
        black_box(acc);
    });
    drop(ptabs_lz);
    drop(dtab_lz);
    println!("KB bw_sc2_r6 variant=old_pair_outer_lz ns_per_pair_plane={:.2}", ns_r6_old / pp_units);

    let mut dtab_box: Box<[[Fq4; 256]; 8]> =
        vec![[Fq4::ZERO; 256]; 8].into_boxed_slice().try_into().ok().unwrap();
    for pos in 0..8 {
        dtab_box[pos] = build_byte_lut_ext(&eq6[8 * pos..8 * pos + 8]);
    }
    let ptabs_fq4: Vec<Box<[[[Fq4; 3]; 256]; 8]>> = (0..l_planes)
        .map(|l| {
            let mut tab: Box<[[[Fq4; 3]; 256]; 8]> =
                vec![[[Fq4::ZERO; 3]; 256]; 8].into_boxed_slice().try_into().ok().unwrap();
            for pos in 0..8 {
                for byte in 1..256 {
                    let d = dtab_box[pos][byte];
                    tab[pos][byte] = [beta_pows[l].mul(d), u0[l].mul(d), u1[l].mul(d)];
                }
            }
            tab
        })
        .collect();

    const TILE: usize = 64;
    let ns_r6_tiled_generic = run_best(reps, || {
        let mut q_tile = [[Pa::default(); 3]; TILE];
        let mut sz_tile = [[Fq4::ZERO; 2]; TILE];
        let mut nz_tile = [[Fq4::ZERO; 4]; TILE];
        let mut acc = Fq4::ZERO;
        let mut tile_base = 0usize;
        while tile_base < npairs {
            let tlen = TILE.min(npairs - tile_base);
            for t in 0..tlen {
                q_tile[t] = [Pa::default(); 3];
                sz_tile[t] = [Fq4::ZERO; 2];
                nz_tile[t] = [Fq4::ZERO; 4];
            }
            for (l, pl) in planes.iter().enumerate() {
                let ptab = &*ptabs_fq4[l];
                for t in 0..tlen {
                    let i = tile_base + t;
                    let (w0, w1) = (pl[2 * i], pl[2 * i + 1]);
                    if (w0 | w1) == 0 {
                        continue;
                    }
                    let (v0, c0) = if w0 != 0 {
                        let (v, cz, n0, n1) = decode_word_quad_scalar(w0, &dtab_box, ptab);
                        sz_tile[t][0] = sz_tile[t][0].add(cz);
                        nz_tile[t][0] = nz_tile[t][0].add(n0);
                        nz_tile[t][2] = nz_tile[t][2].add(n1);
                        (v, cz)
                    } else {
                        (Fq4::ZERO, Fq4::ZERO)
                    };
                    let (v1, c1) = if w1 != 0 {
                        let (v, cz, n0, n1) = decode_word_quad_scalar(w1, &dtab_box, ptab);
                        sz_tile[t][1] = sz_tile[t][1].add(cz);
                        nz_tile[t][1] = nz_tile[t][1].add(n0);
                        nz_tile[t][3] = nz_tile[t][3].add(n1);
                        (v, cz)
                    } else {
                        (Fq4::ZERO, Fq4::ZERO)
                    };
                    if w0 != 0 {
                        q_tile[t][0].mac(c0, v0);
                        if w1 != 0 {
                            q_tile[t][1].mac(c0, v1);
                        }
                    }
                    if w1 != 0 {
                        q_tile[t][2].mac(c1, v1);
                    }
                }
            }
            for t in 0..tlen {
                acc = acc
                    .add(q_tile[t][0].reduce())
                    .add(sz_tile[t][0])
                    .add(nz_tile[t][0]);
            }
            tile_base += tlen;
        }
        black_box(acc);
    });
    println!(
        "KB bw_sc2_r6 variant=l2_tiled_prodacc ns_per_pair_plane={:.2}",
        ns_r6_tiled_generic / pp_units
    );

    #[cfg(target_arch = "aarch64")]
    {
        let ns_r6_neon = run_best(reps, || unsafe {
            use crate::fext::neon::*;
            use core::arch::aarch64::vdupq_n_u64;
            let mask32 = vdupq_n_u64(MASK32);
            let v_eps = vdupq_n_u64(EPSILON);
            let mut sz = [[Fq4::ZERO; 2]; TILE];
            let mut nz = [[Fq4::ZERO; 4]; TILE];
            let mut q0 = [super::sc2_neon::KaraAcc2::new(); TILE / 2];
            let mut q1 = [super::sc2_neon::KaraAcc2::new(); TILE / 2];
            let mut q2 = [super::sc2_neon::KaraAcc2::new(); TILE / 2];
            let mut acc = Fq4::ZERO;
            let mut tile_base = 0usize;
            while tile_base < npairs {
                let tlen = TILE.min(npairs - tile_base);
                let t_groups = tlen / 2;
                for t in 0..tlen {
                    sz[t] = [Fq4::ZERO; 2];
                    nz[t] = [Fq4::ZERO; 4];
                }
                for g in 0..t_groups {
                    q0[g] = super::sc2_neon::KaraAcc2::new();
                    q1[g] = super::sc2_neon::KaraAcc2::new();
                    q2[g] = super::sc2_neon::KaraAcc2::new();
                }
                for (l, pl) in planes.iter().enumerate() {
                    let ptab = &*ptabs_fq4[l];
                    for g in 0..t_groups {
                        let t0 = 2 * g;
                        let t1 = t0 + 1;
                        let (i0, i1) = (tile_base + t0, tile_base + t1);
                        let (w0a, w1a) = (pl[2 * i0], pl[2 * i0 + 1]);
                        let (w0b, w1b) = (pl[2 * i1], pl[2 * i1 + 1]);
                        if (w0a | w1a | w0b | w1b) == 0 {
                            continue;
                        }
                        let (v0a, c0a) = if w0a != 0 {
                            let (v, cz, n0, n1) = decode_word_quad_neon(w0a, &dtab_box, ptab);
                            sz[t0][0] = sz[t0][0].add(cz);
                            nz[t0][0] = nz[t0][0].add(n0);
                            nz[t0][2] = nz[t0][2].add(n1);
                            (v, cz)
                        } else {
                            (Fq4::ZERO, Fq4::ZERO)
                        };
                        let (v1a, c1a) = if w1a != 0 {
                            let (v, cz, n0, n1) = decode_word_quad_neon(w1a, &dtab_box, ptab);
                            sz[t0][1] = sz[t0][1].add(cz);
                            nz[t0][1] = nz[t0][1].add(n0);
                            nz[t0][3] = nz[t0][3].add(n1);
                            (v, cz)
                        } else {
                            (Fq4::ZERO, Fq4::ZERO)
                        };
                        let (v0b, c0b) = if w0b != 0 {
                            let (v, cz, n0, n1) = decode_word_quad_neon(w0b, &dtab_box, ptab);
                            sz[t1][0] = sz[t1][0].add(cz);
                            nz[t1][0] = nz[t1][0].add(n0);
                            nz[t1][2] = nz[t1][2].add(n1);
                            (v, cz)
                        } else {
                            (Fq4::ZERO, Fq4::ZERO)
                        };
                        let (v1b, c1b) = if w1b != 0 {
                            let (v, cz, n0, n1) = decode_word_quad_neon(w1b, &dtab_box, ptab);
                            sz[t1][1] = sz[t1][1].add(cz);
                            nz[t1][1] = nz[t1][1].add(n0);
                            nz[t1][3] = nz[t1][3].add(n1);
                            (v, cz)
                        } else {
                            (Fq4::ZERO, Fq4::ZERO)
                        };
                        let c0 = load_fq4x2(&[c0a, c0b]);
                        let v0 = load_fq4x2(&[v0a, v0b]);
                        let v1 = load_fq4x2(&[v1a, v1b]);
                        if (w0a | w0b) != 0 {
                            if (w1a | w1b) != 0 {
                                super::sc2_neon::KaraAcc2::mac2_pair(
                                    &mut q0[g], &mut q1[g], c0, v0, v1, mask32, v_eps,
                                );
                            } else {
                                q0[g].mac2(c0, v0, mask32, v_eps);
                            }
                        }
                        if (w1a | w1b) != 0 {
                            let c1 = load_fq4x2(&[c1a, c1b]);
                            q2[g].mac2(c1, v1, mask32, v_eps);
                        }
                    }
                }
                for g in 0..t_groups {
                    let q0_p = q0[g].reduce2_arr(v_eps);
                    acc = acc.add(q0_p[0]).add(q0_p[1]).add(sz[2 * g][0]);
                }
                tile_base += tlen;
            }
            black_box(acc);
        });
        println!("KB bw_sc2_r6 variant=l2_tiled_neon ns_per_pair_plane={:.2}", ns_r6_neon / pp_units);
    }

    // 3. Round-7+ row fold + booleanity pair evaluation (`1024` pairs x `22` planes, `wr = 26`).
    let wr = l_planes + 4;
    let np7 = 1024usize;
    let rows_src: Vec<Fq4> = (0..4 * np7 * wr).map(|_| lcg_fq4(&mut s)).collect();
    let mut rows_dst = vec![Fq4::ZERO; 2 * np7 * wr];
    let r = lcg_fq4(&mut s);
    let _ = &er;

    let ns_r7_old = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for i in 0..np7 {
            let s = &rows_src[4 * i * wr..(4 * i + 4) * wr];
            let o = &mut rows_dst[2 * i * wr..(2 * i + 2) * wr];
            for h in 0..2 {
                let (x0, x1) = (&s[2 * h * wr..(2 * h + 1) * wr], &s[(2 * h + 1) * wr..(2 * h + 2) * wr]);
                for (e, d) in o[h * wr..(h + 1) * wr].iter_mut().enumerate() {
                    let (a, b) = (x0[e], x1[e]);
                    *d = a.add(r.mul(b.sub(a)));
                }
            }
            let mut q = [Pa::default(); 3];
            let (mut s0, mut s1) = (Fq4::ZERO, Fq4::ZERO);
            for (l, &bp) in beta_pows.iter().enumerate() {
                let (v0, v1) = (o[l], o[wr + l]);
                let c0 = bp.mul(v0);
                let c1 = bp.mul(v1);
                q[0].mac(c0, v0);
                q[1].mac(c0, v1);
                q[2].mac(c1, v1);
                s0 = s0.add(c0);
                s1 = s1.add(c1);
            }
            let g = bool_line4(q[0].reduce(), q[1].reduce(), q[2].reduce(), s0, s1);
            acc = acc.add(g[0]).add(g[3]);
        }
        black_box(acc);
    });
    println!("KB bw_sc2_r7_pair variant=old_scalar ns_per_pair={:.2}", ns_r7_old / np7 as f64);

    let ns_r7_ilp = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for i in 0..np7 {
            let s = &rows_src[4 * i * wr..(4 * i + 4) * wr];
            let o = &mut rows_dst[2 * i * wr..(2 * i + 2) * wr];
            for h in 0..2 {
                fold_two_slices_ilp4(&s[2 * h * wr..(2 * h + 1) * wr], &s[(2 * h + 1) * wr..(2 * h + 2) * wr], &mut o[h * wr..(h + 1) * wr], r);
            }
            let g = bool_pair_ilp2::<Pa>(&o[..l_planes], &o[wr..wr + l_planes], &beta_pows);
            acc = acc.add(g[0]).add(g[3]);
        }
        black_box(acc);
    });
    println!("KB bw_sc2_r7_pair variant=ilp2 ns_per_pair={:.2}", ns_r7_ilp / np7 as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for i in 0..np7 {
                let s = &rows_src[4 * i * wr..(4 * i + 4) * wr];
                let o = &mut rows_dst[2 * i * wr..(2 * i + 2) * wr];
                for h in 0..2 {
                    crate::sc2_avx512::fold_two_slices_ifma(
                        &s[2 * h * wr..(2 * h + 1) * wr],
                        &s[(2 * h + 1) * wr..(2 * h + 2) * wr],
                        &mut o[h * wr..(h + 1) * wr],
                        r,
                    );
                }
                let (q0, q1, q2, s0, s1) = crate::sc2_avx512::blockw_bool_pair_ifma(
                    &o[..l_planes],
                    &o[wr..wr + l_planes],
                    &beta_pows,
                );
                let g = bool_line4(q0, q1, q2, s0, s1);
                acc = acc.add(g[0]).add(g[3]);
            }
            black_box(acc);
        });
        println!("KB bw_sc2_r7_pair variant=ifma ns_per_pair={:.2}", ns / np7 as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for i in 0..np7 {
                let s = &rows_src[4 * i * wr..(4 * i + 4) * wr];
                let o = &mut rows_dst[2 * i * wr..(2 * i + 2) * wr];
                for h in 0..2 {
                    fold_two_slices_neon(
                        &s[2 * h * wr..(2 * h + 1) * wr],
                        &s[(2 * h + 1) * wr..(2 * h + 2) * wr],
                        &mut o[h * wr..(h + 1) * wr],
                        r,
                    );
                }
                let g = bool_pair_neon(&o[..l_planes], &o[wr..wr + l_planes], &beta_pows);
                acc = acc.add(g[0]).add(g[3]);
            }
            black_box(acc);
        });
        println!("KB bw_sc2_r7_pair variant=neon ns_per_pair={:.2}", ns / np7 as f64);
    }
}

#[cfg(test)]
mod bw_diff_tests {
    use super::*;
    use crate::field::P;
    use crate::xof::Shake256;

    #[test]
    fn block_weighted_sc2_tiled_and_modes_differential() {
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-blockw-tiled-diff");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));

        // Cover `num_vars == 6`, `num_vars == 7`, multi-tile `num_vars == 14` (`nb = 165`, `11`
        // planes), `22` planes (DCT `SC2_rem` shape), and `33` planes (`SC2_q` max-plane limit,
        // `nb = 291` crossing multiple L1/L2 tiles and 8-pair groups, odd tail, `P - 1`, `0`,
        // `u64::MAX`, and partial-halfword words).
        for &(num_vars, nb, l_planes) in &[
            (6usize, 1usize, 3usize),
            (7, 2, 5),
            (14, 165, 11),
            (15, 291, 22),
            (15, 259, 33),
        ] {
            let planes: Vec<Vec<u64>> = (0..l_planes)
                .map(|l| {
                    (0..nb)
                        .map(|b| match (l + b) % 11 {
                            0 => 0,
                            1 => u64::MAX,
                            2 => 0x0000_ffff_0000_ffff,
                            3 => 0x0000_0000_ffff_0000,
                            _ => {
                                let mut raw = [0u8; 8];
                                xof.squeeze(&mut raw);
                                u64::from_le_bytes(raw)
                            }
                        })
                        .collect()
                })
                .collect();
            let fw: Vec<[[u64; 64]; 2]> = (0..l_planes)
                .map(|l| {
                    std::array::from_fn(|ch| {
                        std::array::from_fn(|f| {
                            if (l + ch + f) % 7 == 0 {
                                0
                            } else {
                                ((l as u64 + 1) * 131 + (ch as u64 * 17) + f as u64) & 0x3fff_ffff
                            }
                        })
                    })
                })
                .collect();
            let rho_lo: Vec<Fq4> = (0..6)
                .map(|i| if i == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let bw: Vec<Fq4> = (0..nb)
                .map(|i| if i % 6 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let tau_w: Vec<Fq4> = (0..num_vars)
                .map(|i| if i % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let gamma = top;
            let beta = Fq4::sample_uniform(&mut xof);

            let run = |th: usize| {
                let mut tr = Transcript::new(b"bw-diff");
                let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
                let out = prove(
                    &planes, nb, num_vars, &fw, &rho_lo, &bw, &tau_w, gamma, beta, &mut tr,
                    &mut sink, th,
                );
                (sink.claim, out)
            };

            let want = {
                let mut tr = Transcript::new(b"bw-diff");
                let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
                let out = prove_freq_weighted_sc2_with_sink(
                    &planes, nb, num_vars, &fw, &rho_lo, &bw, &tau_w, gamma, beta, &mut tr,
                    &mut sink,
                );
                (sink.claim, out)
            };

            for th in [1usize, 3, 16] {
                let got = run(th);
                assert_eq!(got, want, "nv={num_vars} nb={nb} th={th}");

                #[cfg(target_arch = "x86_64")]
                crate::simd::with_no_avx512_env(Some("1"), || {
                    let g2 = run(th);
                    assert_eq!(g2, want, "avx2 nv={num_vars} nb={nb} th={th}");
                });

                #[cfg(target_arch = "aarch64")]
                for mode in [A64Sc2BwMode::Old, A64Sc2BwMode::Ilp, A64Sc2BwMode::Neon] {
                    with_a64_sc2_bw_mode(mode, || {
                        let gm = run(th);
                        assert_eq!(gm, want, "a64 {mode:?} nv={num_vars} nb={nb} th={th}");
                    });
                }
            }
        }
    }

    #[test]
    fn block_weighted_sc2_edge_cases_match_ref_exact() {
        struct ForcedBwSink<'a> {
            claim: Fq4,
            forced: &'a [Fq4],
        }
        impl<'a> Sc2RoundSink<Fq4> for ForcedBwSink<'a> {
            fn on_zero_vars(&mut self, tr: &mut Transcript, num_planes: usize, raw_claim: Fq4) {
                self.claim = raw_claim;
                absorb_cubic_range_header(tr, 0, num_planes, self.claim);
            }
            fn on_round0(
                &mut self,
                tr: &mut Transcript,
                num_vars: usize,
                num_planes: usize,
                f_poly0: [Fq4; 4],
            ) -> ([Fq4; 3], Fq4) {
                self.claim = f_poly0[0].add(f_poly0[1]);
                absorb_cubic_range_header(tr, num_vars, num_planes, self.claim);
                tr.absorb_cubic_round_poly_ext(&f_poly0);
                let _ = tr.challenge_ext::<Fq4>(SC2_ROUND_LABEL);
                ([f_poly0[0], f_poly0[2], f_poly0[3]], self.forced[0])
            }
            fn on_round(
                &mut self,
                tr: &mut Transcript,
                round: usize,
                f_poly: [Fq4; 4],
            ) -> ([Fq4; 3], Fq4) {
                tr.absorb_cubic_round_poly_ext(&f_poly);
                let _ = tr.challenge_ext::<Fq4>(SC2_ROUND_LABEL);
                ([f_poly[0], f_poly[2], f_poly[3]], self.forced[round])
            }
        }

        let mut xof = Shake256::new();
        xof.absorb(b"sc2-blockw-edge-cases");
        let num_vars = 13usize;
        let nb = 109usize;
        let l_planes = 11usize;
        let planes: Vec<Vec<u64>> = (0..l_planes)
            .map(|l| {
                (0..nb)
                    .map(|b| match (l + b) % 9 {
                        0 => 0,
                        1 => u64::MAX,
                        2 => 0x00ff_0000_ff00_00ff,
                        _ => {
                            let mut raw = [0u8; 8];
                            xof.squeeze(&mut raw);
                            u64::from_le_bytes(raw)
                        }
                    })
                    .collect()
            })
            .collect();
        let fw: Vec<[[u64; 64]; 2]> = (0..l_planes)
            .map(|l| {
                std::array::from_fn(|ch| {
                    std::array::from_fn(|f| ((l as u64 + 1) * 73 + ch as u64 * 19 + f as u64) & 0xfff)
                })
            })
            .collect();
        let rho_lo: Vec<Fq4> = (0..6).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let bw: Vec<Fq4> = (0..nb).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let base_tau: Vec<Fq4> = (0..num_vars).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let gamma = Fq4::sample_uniform(&mut xof);
        let beta = Fq4::sample_uniform(&mut xof);

        // 1. Degenerate `tau_w[k] in {0, 1}` across R6..R12 (exercises fallback & non-singular edge).
        let mut tau_zero = base_tau.clone();
        for &k in &[6usize, 7, 8, 10, 12] {
            tau_zero[k] = Fq4::ZERO;
        }
        let mut tau_one = base_tau.clone();
        for &k in &[6usize, 7, 9, 11] {
            tau_one[k] = Fq4::ONE;
        }
        let mut tau_alt = base_tau.clone();
        for k in 0..num_vars {
            tau_alt[k] = if k & 1 == 0 { Fq4::ZERO } else { Fq4::ONE };
        }

        for (label, tau_w) in [
            ("tau_zero", &tau_zero),
            ("tau_one", &tau_one),
            ("tau_alt", &tau_alt),
        ] {
            let want = {
                let mut tr = Transcript::new(b"bw-edge");
                let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
                let out = prove_freq_weighted_sc2_with_sink(
                    &planes, nb, num_vars, &fw, &rho_lo, &bw, tau_w, gamma, beta, &mut tr,
                    &mut sink,
                );
                (sink.claim, out)
            };
            for th in [1usize, 4] {
                let run = || {
                    let mut tr = Transcript::new(b"bw-edge");
                    let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
                    let out = prove(
                        &planes, nb, num_vars, &fw, &rho_lo, &bw, tau_w, gamma, beta, &mut tr,
                        &mut sink, th,
                    );
                    (sink.claim, out)
                };
                assert_eq!(run(), want, "{label} th={th}");
                #[cfg(target_arch = "x86_64")]
                crate::simd::with_no_avx512_env(Some("1"), || {
                    assert_eq!(run(), want, "{label} avx2 th={th}");
                });
            }
        }

        // 2. Forced round challenges r_k in {0, 1} (all-0, all-1, alternating).
        let forced0 = vec![Fq4::ZERO; num_vars];
        let forced1 = vec![Fq4::ONE; num_vars];
        let forced_alt: Vec<Fq4> =
            (0..num_vars).map(|k| if k & 1 == 0 { Fq4::ZERO } else { Fq4::ONE }).collect();
        for (label, forced, tau_w) in [
            ("r=0", &forced0, &base_tau),
            ("r=1", &forced1, &base_tau),
            ("r=alt", &forced_alt, &base_tau),
            ("r=alt_tau0", &forced_alt, &tau_zero),
        ] {
            let want = {
                let mut tr = Transcript::new(b"bw-forced");
                let mut sink = ForcedBwSink { claim: Fq4::ZERO, forced };
                let out = prove_freq_weighted_sc2_with_sink(
                    &planes, nb, num_vars, &fw, &rho_lo, &bw, tau_w, gamma, beta, &mut tr,
                    &mut sink,
                );
                (sink.claim, out)
            };
            let got = {
                let mut tr = Transcript::new(b"bw-forced");
                let mut sink = ForcedBwSink { claim: Fq4::ZERO, forced };
                let out = prove(
                    &planes, nb, num_vars, &fw, &rho_lo, &bw, tau_w, gamma, beta, &mut tr,
                    &mut sink, 4,
                );
                (sink.claim, out)
            };
            assert_eq!(got, want, "{label}");
        }

        // 3. Corner witness shapes: empty (`nb = 0`), single block, all-zeros, all-ones, sparse.
        for &(c_nv, c_nb, mode) in &[
            (8usize, 0usize, 0u8),
            (8, 1, 1),
            (12, 33, 0),
            (12, 33, 1),
            (12, 35, 2),
        ] {
            let c_planes: Vec<Vec<u64>> = (0..5)
                .map(|l| {
                    (0..c_nb)
                        .map(|b| match mode {
                            0 => 0u64,
                            1 => u64::MAX,
                            _ => if (l + b) % 7 == 0 { 1u64 << ((l + b) & 63) } else { 0u64 },
                        })
                        .collect()
                })
                .collect();
            let c_fw = &fw[..5];
            let c_bw = &bw[..c_nb];
            let c_tau = &base_tau[..c_nv];
            let want = {
                let mut tr = Transcript::new(b"bw-corner");
                let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
                let out = prove_freq_weighted_sc2_with_sink(
                    &c_planes, c_nb, c_nv, c_fw, &rho_lo, c_bw, c_tau, gamma, beta, &mut tr,
                    &mut sink,
                );
                (sink.claim, out)
            };
            let got = {
                let mut tr = Transcript::new(b"bw-corner");
                let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
                let out = prove(
                    &c_planes, c_nb, c_nv, c_fw, &rho_lo, c_bw, c_tau, gamma, beta, &mut tr,
                    &mut sink, 4,
                );
                (sink.claim, out)
            };
            assert_eq!(got, want, "corner nv={c_nv} nb={c_nb} mode={mode}");
        }
    }
}
