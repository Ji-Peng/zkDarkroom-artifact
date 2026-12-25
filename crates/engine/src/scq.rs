//! Delegated evaluation of the development weight `q~(sigma)` (`SC_q`).
//!
//! The development `SC1` ends with a claim on `q~(sigma)`, where `q = T'^T eq(rho, .)` is the
//! fused development operator transposed onto the committed limb layout. Evaluating it directly
//! reads every output value and tap. Here the prover states `v = q~(sigma)` and proves it with
//! three unmasked degree-2 sum-checks whose summands are public functions of the descriptor and
//! the transcript points `(rho, sigma)`. Each sum-check moves the claim across one index map whose
//! multilinear extension the verifier evaluates with a small automaton ([`crate::mle_fst`]):
//!
//! 1. `SC_s` over raster sample groups `x = s >> a`: the committed layout (sample `s` in ring
//!    `chunk m_v + col` with `(col, chunk) = divmod(s >> 5, r_v)`) becomes the raster order
//!    (long division by `r_v`). The first `1 + a` variables are bound by `SC1` itself
//!    (limb and the low `a` pair bits), so the summand table has `N / 2^a` entries.
//! 2. `SC_f` over frame coordinates `(fy, fx >> a)`: the raster index `fy W_0 / 2^a + (fx >> a)`
//!    becomes two separate coordinates (multiplication by `W_0 / 2^a` with a ripple carry).
//! 3. `SC_m` over the MCU index `m`: output value `768 m + w` with `w < 768` in the MCU, so
//!    `eq(rho, y) = eq(rho_lo, w mod 256) eq(rho_hi, 3 m + (w >> 8))`; the in-MCU taps against
//!    the separable frame point are a `20 x 20` table per output row and column of MCUs.
//!
//! The protocol applies when the developed image consists of whole `16 x 16` MCUs.
//!
//! Zero knowledge: every summand is fixed by public data (descriptor, frame geometry, `rho`,
//! `sigma` and the challenges of the three sum-checks), and `v = q~(sigma)` is a public function
//! of the same data. The transcripts are therefore deterministic functions of the public view and
//! the simulator computes them exactly. Soundness: a false `v` passes the three sum-checks and
//! the exact final evaluation with probability at most `2 (ell_x + ell_f + ell_m) / q^4` per
//! oracle query.

use crate::develop::DevelopOp;
use crate::fext::Fq4;
use crate::field::F;
use crate::mle_fst::{div_rem_weights, eq_bit};
use crate::rel::i64_to_f;
use crate::sumcheck_ext::{eq_table_ext, eval_deg2_ext, Transcript};
use std::collections::HashMap;
use zkd_dng_core::{reflect_101, CfaPhase};

/// Side of an MCU in pixels.
const MCU: usize = 16;
/// Output values of one MCU (`16 x 16` pixels, three channels).
const MCU_VALUES: usize = 3 * MCU * MCU;
/// Low output-index bits inside an MCU (`768 = 3 * 2^8`).
const MCU_LO_BITS: usize = 8;
/// Coefficient-pair bits of a committed ring (32 samples per ring).
const PAIR_BITS: usize = 5;
/// Frame rows (columns) read by one MCU row (column): `16 + 4`.
const SPAN: usize = MCU + 4;
/// Weight of a high limb.
const LIMB_RADIX: u64 = 128;

/// Transcript labels of the three sum-checks.
const LABEL_S: &[u8] = b"scq-s";
const LABEL_F: &[u8] = b"scq-f";
const LABEL_M: &[u8] = b"scq-m";

/// Delegated evaluation proof: the claimed `q~(sigma)`, the two intermediate claims and the
/// round polynomials `[g(0), g(2)]` of the three sum-checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScqProof {
    pub q_val: Fq4,
    pub a_val: Fq4,
    pub f_val: Fq4,
    pub rounds_s: Vec<[Fq4; 2]>,
    pub rounds_f: Vec<[Fq4; 2]>,
    pub rounds_m: Vec<[Fq4; 2]>,
}

impl ScqProof {
    /// Serialized size in bytes (32 per `F_{q^4}` element).
    pub fn serialized_bytes(&self) -> usize {
        32 * (3 + 2 * (self.rounds_s.len() + self.rounds_f.len() + self.rounds_m.len()))
    }
}

/// `ceil(log2 n)` (0 for `n <= 1`).
fn bits(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// `eq(a, b) = (1 - a)(1 - b) + a b`.
#[inline]
fn eq2(a: Fq4, b: Fq4) -> Fq4 {
    Fq4::ONE.sub(a).mul(Fq4::ONE.sub(b)).add(a.mul(b))
}

/// Public geometry of the delegated evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScqGeom {
    /// Raster bits bound by `SC1` (`min(5, v2(W_0))`).
    pub a: usize,
    /// `W_0 / 2^a`.
    pub w0h: usize,
    /// Variables of `SC_s`.
    pub ell_x: usize,
    /// Variables of the column part of `SC_f`.
    pub ell_fxh: usize,
    /// Variables of the row part of `SC_f`.
    pub ell_fy: usize,
    /// MCU columns and rows of the developed image.
    pub wm: usize,
    pub hm: usize,
    /// Variables of `SC_m`.
    pub ell_m: usize,
    /// `log2 m_v`.
    lm: usize,
    ell_v: usize,
    ell_w: usize,
}

impl ScqGeom {
    /// Geometry for `op` with `SC1` over `ell_v` and the image point over `ell_w` variables, or
    /// `None` when the developed image is not made of whole MCUs (the verifier then evaluates
    /// `q~(sigma)` directly).
    pub fn new(op: &DevelopOp, ell_v: usize, ell_w: usize) -> Option<Self> {
        let (w0, h0) = (op.frame_w, op.frame_h);
        if op.out_w == 0
            || op.out_h == 0
            || !op.out_w.is_multiple_of(MCU)
            || !op.out_h.is_multiple_of(MCU)
            || w0 < MCU
            || h0 < MCU
            || !w0.is_multiple_of(2)
            || !op.m_v.is_power_of_two()
            || op.r_v == 0
        {
            return None;
        }
        let lm = op.m_v.trailing_zeros() as usize;
        if ell_v < 1 + PAIR_BITS + lm
            || (ell_v - 1 - PAIR_BITS - lm) >= usize::BITS as usize
            || op.r_v > 1usize << (ell_v - 1 - PAIR_BITS - lm)
            || ell_w < MCU_LO_BITS
            || 3 * op.out_w * op.out_h > 1usize << ell_w.min(62)
        {
            return None;
        }
        let a = (w0.trailing_zeros() as usize).min(PAIR_BITS);
        let w0h = w0 >> a;
        let ell_x = bits((w0 * h0) >> a).max(PAIR_BITS - a);
        let (wm, hm) = (op.out_w / MCU, op.out_h / MCU);
        Some(Self {
            a,
            w0h,
            ell_x,
            ell_fxh: bits(w0h),
            ell_fy: bits(h0),
            wm,
            hm,
            ell_m: bits(wm * hm),
            lm,
            ell_v,
            ell_w,
        })
    }

    /// Number of MCUs.
    pub fn nmcu(&self) -> usize {
        self.wm * self.hm
    }

    /// Round counts `(SC_s, SC_f, SC_m)`.
    pub fn rounds(&self) -> (usize, usize, usize) {
        (self.ell_x, self.ell_fxh + self.ell_fy, self.ell_m)
    }

    /// Bytes of a proof for this geometry.
    pub fn proof_bytes(&self) -> usize {
        let (s, f, m) = self.rounds();
        32 * (3 + 2 * (s + f + m))
    }
}

/// Limb factor `L = 1 + 127 sigma_0` of a sample weight (low limb weight 1, high limb 128).
fn limb_factor(sigma0: Fq4) -> Fq4 {
    Fq4::ONE.add(sigma0.mul_f(F::from_u64(LIMB_RADIX - 1)))
}

#[derive(Clone, Copy)]
struct SyncFq4MutPtr(*mut Fq4);
// SAFETY: workers write strictly disjoint index ranges within pre-allocated buffers.
unsafe impl Send for SyncFq4MutPtr {}
unsafe impl Sync for SyncFq4MutPtr {}

/// Exact 32-bit unsigned division and remainder by a fixed positive divisor `d` using a 64-bit
/// reciprocal multiply-high (`floor(n / d) = (c * n) >> 64` for `n <= u32::MAX`).
#[derive(Clone, Copy)]
struct FastDiv {
    c: u64,
    d: usize,
}

impl FastDiv {
    #[inline]
    fn new(d: usize) -> Self {
        assert!(d > 0);
        let c = if d == 1 || d > u32::MAX as usize { 0 } else { u64::MAX / (d as u64) + 1 };
        Self { c, d }
    }

    #[inline(always)]
    fn div_rem(self, n: usize) -> (usize, usize) {
        if self.d == 1 {
            (n, 0)
        } else if self.c != 0 && n <= u32::MAX as usize {
            let q = ((u128::from(self.c) * (n as u128)) >> 64) as usize;
            (q, n - q * self.d)
        } else {
            (n / self.d, n % self.d)
        }
    }
}

/// Parallel SIMD `eq_table_ext` over the active prefix `[0 .. prefix_len.min(1 << r.len()))`:
/// factors `r` into `(r_lo, r_hi)` and scales each `lo_tab` slice via SIMD/ILP.
pub(crate) fn eq_table_prefix_par(r: &[Fq4], prefix_len: usize, threads: usize) -> Vec<Fq4> {
    let full = 1usize << r.len();
    let len = prefix_len.min(full);
    if len == 0 {
        return Vec::new();
    }
    if r.len() < 10 {
        let mut t = eq_table_ext(r);
        t.truncate(len);
        return t;
    }
    let hi_bits = if threads <= 1 { r.len() - 8 } else { 6.min(r.len() - 8) };
    let split = r.len() - hi_bits;
    let lo_tab = eq_table_prefix_par(&r[..split], 1usize << split, 1);
    let hi_tab = eq_table_prefix_par(&r[split..], len.div_ceil(lo_tab.len()), 1);
    // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
    let mut out: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(len) };
    if threads <= 1 {
        for (hi_idx, dst) in out.chunks_mut(lo_tab.len()).enumerate() {
            crate::develop::develop_sc1::sc1_scale_slice(&lo_tab[..dst.len()], dst, hi_tab[hi_idx]);
        }
    } else {
        crate::pool::par_chunks_mut(threads, &mut out, lo_tab.len(), |hi_idx, dst| {
            crate::develop::develop_sc1::sc1_scale_slice(&lo_tab[..dst.len()], dst, hi_tab[hi_idx]);
        });
    }
    out
}

fn eq_table_par(r: &[Fq4], threads: usize) -> Vec<Fq4> {
    eq_table_prefix_par(r, 1usize << r.len(), threads)
}

// ------------------------------------------------------------------------------------------------
// Sum-check rounds
// ------------------------------------------------------------------------------------------------

/// Pairs processed per stack tile during in-place fused bind + evaluate passes.
const SCQ_TILE_PAIRS: usize = 256;

#[inline]
fn sum3(parts: Vec<[Fq4; 3]>) -> [Fq4; 3] {
    let mut acc = [Fq4::ZERO; 3];
    for p in parts {
        acc[0] = acc[0].add(p[0]);
        acc[1] = acc[1].add(p[1]);
        acc[2] = acc[2].add(p[2]);
    }
    acc
}

#[inline]
fn sum2(parts: Vec<[Fq4; 2]>) -> [Fq4; 2] {
    let mut acc = [Fq4::ZERO; 2];
    for p in parts {
        acc[0] = acc[0].add(p[0]);
        acc[1] = acc[1].add(p[1]);
    }
    acc
}

/// Evaluate `[g(0), g(1), g(2)]` of `sum_{i < pairs} (f[2i..], g[2i..])` using SIMD/ILP kernels.
fn eval_pairs_par(f: &[Fq4], g: &[Fq4], pairs: usize, threads: usize) -> [Fq4; 3] {
    if pairs == 0 {
        return [Fq4::ZERO; 3];
    }
    let len = 2 * pairs;
    if threads <= 1 || pairs < 1024 {
        return crate::develop::develop_sc1::sc1_eval_pairs(&f[..len], &g[..len]);
    }
    let chunk_p = crate::pool::split_len(pairs, threads).max(256).next_multiple_of(8);
    let n_chunks = pairs.div_ceil(chunk_p);
    let parts = crate::pool::par_map(threads, n_chunks, |ci| {
        let p0 = ci * chunk_p;
        let p1 = (p0 + chunk_p).min(pairs);
        crate::develop::develop_sc1::sc1_eval_pairs(&f[2 * p0..2 * p1], &g[2 * p0..2 * p1])
    });
    sum3(parts)
}

/// Evaluate `[g(0), g(2)]` of `sum_{i < pairs} (f[2i..], g[2i..])` using 2-point SIMD/ILP kernels.
fn eval_pairs_02_par(f: &[Fq4], g: &[Fq4], pairs: usize, threads: usize) -> [Fq4; 2] {
    if pairs == 0 {
        return [Fq4::ZERO; 2];
    }
    let len = 2 * pairs;
    if threads <= 1 || pairs < 1024 {
        return crate::develop::develop_sc1::sc1_eval_pairs_02(&f[..len], &g[..len]);
    }
    let chunk_p = crate::pool::split_len(pairs, threads).max(256).next_multiple_of(8);
    let n_chunks = pairs.div_ceil(chunk_p);
    let parts = crate::pool::par_map(threads, n_chunks, |ci| {
        let p0 = ci * chunk_p;
        let p1 = (p0 + chunk_p).min(pairs);
        crate::develop::develop_sc1::sc1_eval_pairs_02(&f[2 * p0..2 * p1], &g[2 * p0..2 * p1])
    });
    sum2(parts)
}

/// Fold `(f_src, g_src)` over `[0..active)` at `r` directly into `(f_dst, g_dst)` while
/// simultaneously evaluating the next round's `[g(0), g(2)]` polynomial.
fn fold_eval_02_into_bufs(
    f_src: &[Fq4],
    g_src: &[Fq4],
    active: usize,
    r: Fq4,
    f_dst: &mut Vec<Fq4>,
    g_dst: &mut Vec<Fq4>,
    threads: usize,
) -> [Fq4; 2] {
    let pairs = active.div_ceil(2);
    let next_pairs = pairs.div_ceil(2);
    let dst_alloc = (4 * next_pairs.div_ceil(2)).max(4).next_multiple_of(8);
    if f_dst.len() < dst_alloc {
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        *f_dst = unsafe { crate::pool::zeroed_vec(dst_alloc) };
    }
    if g_dst.len() < dst_alloc {
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        *g_dst = unsafe { crate::pool::zeroed_vec(dst_alloc) };
    }
    if next_pairs == 0 {
        f_dst[0] = Fq4::ZERO;
        g_dst[0] = Fq4::ZERO;
        return [Fq4::ZERO; 2];
    }
    debug_assert!(f_src.len() >= 4 * next_pairs && g_src.len() >= 4 * next_pairs);
    if threads <= 1 || next_pairs < 512 {
        crate::develop::develop_sc1::sc1_fold_eval_dense_02(
            f_src,
            g_src,
            active,
            r,
            &mut f_dst[..2 * next_pairs],
            &mut g_dst[..2 * next_pairs],
            0,
            next_pairs,
        )
    } else {
        let chunk_j = crate::pool::split_len(next_pairs, threads).max(64).next_multiple_of(8);
        let items: Vec<(&mut [Fq4], &mut [Fq4])> = f_dst[..2 * next_pairs]
            .chunks_mut(2 * chunk_j)
            .zip(g_dst[..2 * next_pairs].chunks_mut(2 * chunk_j))
            .collect();
        let parts = crate::pool::par_map_items(threads, items, |ci, (fd, gd)| {
            let j0 = ci * chunk_j;
            let j1 = (j0 + chunk_j).min(next_pairs);
            crate::develop::develop_sc1::sc1_fold_eval_dense_02(
                f_src, g_src, active, r, fd, gd, j0, j1,
            )
        });
        sum2(parts)
    }
}

/// Fold `(f_ch, g_ch)` in place over `n_j` output pairs (`ch_active` active input elements) and
/// accumulate the next round's `[g(0), g(2)]` polynomial within a single row.
#[inline]
fn fold_eval_02_slice_in_place(
    f_ch: &mut [Fq4],
    g_ch: &mut [Fq4],
    ch_active: usize,
    n_j: usize,
    r: Fq4,
) -> [Fq4; 2] {
    let mut f_tile = [Fq4::ZERO; 2 * SCQ_TILE_PAIRS];
    let mut g_tile = [Fq4::ZERO; 2 * SCQ_TILE_PAIRS];
    let mut acc = [Fq4::ZERO; 2];
    let mut j0 = 0usize;
    while j0 < n_j {
        let j1 = (j0 + SCQ_TILE_PAIRS).min(n_j);
        let slots = 2 * (j1 - j0);
        let p = crate::develop::develop_sc1::sc1_fold_eval_dense_02(
            f_ch,
            g_ch,
            ch_active,
            r,
            &mut f_tile[..slots],
            &mut g_tile[..slots],
            j0,
            j1,
        );
        f_ch[2 * j0..2 * j1].copy_from_slice(&f_tile[..slots]);
        g_ch[2 * j0..2 * j1].copy_from_slice(&g_tile[..slots]);
        acc[0] = acc[0].add(p[0]);
        acc[1] = acc[1].add(p[1]);
        j0 = j1;
    }
    acc
}

/// Fold `(f_buf, g_buf)` over `[0..active)` at `r` using reusable scratch buffers while
/// evaluating the next round's `[g(0), g(2)]` polynomial.
fn fold_eval_02_swap(
    f_buf: &mut Vec<Fq4>,
    g_buf: &mut Vec<Fq4>,
    f_scratch: &mut Vec<Fq4>,
    g_scratch: &mut Vec<Fq4>,
    active: usize,
    r: Fq4,
    threads: usize,
) -> [Fq4; 2] {
    let pairs = active.div_ceil(2);
    let next_pairs = pairs.div_ceil(2);
    if next_pairs == 0 {
        return [Fq4::ZERO; 2];
    }
    let needed = (4 * next_pairs).max(4);
    if f_buf.len() < needed {
        f_buf.resize(needed, Fq4::ZERO);
    }
    if g_buf.len() < needed {
        g_buf.resize(needed, Fq4::ZERO);
    }
    let poly = fold_eval_02_into_bufs(f_buf, g_buf, active, r, f_scratch, g_scratch, threads);
    std::mem::swap(f_buf, f_scratch);
    std::mem::swap(g_buf, g_scratch);
    poly
}

/// Run `n` sum-check rounds on `(f_buf, g_buf)` over `[0..active)` given `claim` and pre-evaluated
/// `[g(0), g(2)]` for Round 0. When `fold_final_f` is set, folds `f~(point)` into `f_buf[0]`.
#[allow(clippy::too_many_arguments)]
fn prove_pair_active_with_g0(
    f_buf: &mut Vec<Fq4>,
    g_buf: &mut Vec<Fq4>,
    mut active: usize,
    n: usize,
    mut claim: Fq4,
    mut g02: [Fq4; 2],
    fold_final_f: bool,
    label: &[u8],
    tr: &mut Transcript,
    threads: usize,
) -> (Vec<[Fq4; 2]>, Vec<Fq4>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut rounds = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut f_scratch = Vec::new();
    let mut g_scratch = Vec::new();
    for round_idx in 0..n {
        let g_cur = [g02[0], claim.sub(g02[0]), g02[1]];
        tr.absorb_round_poly_ext(&g_cur);
        let r = tr.challenge_ext::<Fq4>(label);
        rounds.push([g_cur[0], g_cur[2]]);
        point.push(r);
        if round_idx + 1 == n {
            if fold_final_f {
                if f_buf.is_empty() {
                    f_buf.push(Fq4::ZERO);
                }
                if active == 0 {
                    f_buf[0] = Fq4::ZERO;
                } else {
                    let a = f_buf[0];
                    let b = if active > 1 { f_buf[1] } else { Fq4::ZERO };
                    f_buf[0] = a.add(r.mul(b.sub(a)));
                }
            }
            break;
        }
        claim = eval_deg2_ext(&g_cur, r);
        g02 =
            fold_eval_02_swap(f_buf, g_buf, &mut f_scratch, &mut g_scratch, active, r, threads);
        active = active.div_ceil(2);
    }
    (rounds, point)
}

/// Prove `sum_{m < 2^n} sum_{u < 3} P_u(m) Q_u(m)` over the active prefix `[0..active)` using
/// fused 2-point bind + evaluation after Round 0.
fn prove_3pairs_active_in_place(
    p: &mut [Vec<Fq4>; 3],
    q: &mut [Vec<Fq4>; 3],
    mut active: usize,
    n: usize,
    label: &[u8],
    tr: &mut Transcript,
    threads: usize,
) -> Vec<[Fq4; 2]> {
    if n == 0 {
        return Vec::new();
    }
    let pairs0 = active.div_ceil(2);
    let mut g_cur = [Fq4::ZERO; 3];
    for u in 0..3 {
        let gu = eval_pairs_par(&p[u], &q[u], pairs0, threads);
        g_cur[0] = g_cur[0].add(gu[0]);
        g_cur[1] = g_cur[1].add(gu[1]);
        g_cur[2] = g_cur[2].add(gu[2]);
    }
    let mut rounds = Vec::with_capacity(n);
    let mut p_scratch = Vec::new();
    let mut q_scratch = Vec::new();
    for round_idx in 0..n {
        tr.absorb_round_poly_ext(&g_cur);
        let r = tr.challenge_ext::<Fq4>(label);
        rounds.push([g_cur[0], g_cur[2]]);
        if round_idx + 1 == n {
            break;
        }
        let claim = eval_deg2_ext(&g_cur, r);
        let mut g_next02 = [Fq4::ZERO; 2];
        for u in 0..3 {
            let gu = fold_eval_02_swap(
                &mut p[u],
                &mut q[u],
                &mut p_scratch,
                &mut q_scratch,
                active,
                r,
                threads,
            );
            g_next02[0] = g_next02[0].add(gu[0]);
            g_next02[1] = g_next02[1].add(gu[1]);
        }
        g_cur = [g_next02[0], claim.sub(g_next02[0]), g_next02[1]];
        active = active.div_ceil(2);
    }
    rounds
}

/// Verify the rounds of a degree-2 sum-check of `claim`; returns the final claimed value of the
/// summand at the challenge point, and the point.
fn verify_rounds(
    rounds: &[[Fq4; 2]],
    claim: Fq4,
    label: &[u8],
    tr: &mut Transcript,
) -> Option<(Fq4, Vec<Fq4>)> {
    let mut expected = claim;
    let mut point = Vec::with_capacity(rounds.len());
    for p in rounds {
        if !p[0].is_canonical() || !p[1].is_canonical() {
            return None;
        }
        let full = [p[0], expected.sub(p[0]), p[1]];
        tr.absorb_round_poly_ext(&full);
        let r = tr.challenge_ext::<Fq4>(label);
        expected = eval_deg2_ext(&full, r);
        point.push(r);
    }
    Some((expected, point))
}

// ------------------------------------------------------------------------------------------------
// SC_s: committed rings -> raster sample groups
// ------------------------------------------------------------------------------------------------

/// Ring-layout weight `B(x) = eq(sigma_pair_hi, x mod 2^(5-a)) [col < m_v] eq(sigma_col, col)
/// eq(sigma_chunk, chunk)` with `(col, chunk) = divmod(x >> (5 - a), r_v)`, for `x < 2^ell_x`.
#[cfg(test)]
fn ring_weight_table(op: &DevelopOp, g: &ScqGeom, sigma: &[Fq4]) -> Vec<Fq4> {
    ring_weight_table_active_par(op, g, sigma, 1usize << g.ell_x, 1)
}

fn ring_weight_table_active_par(
    op: &DevelopOp,
    g: &ScqGeom,
    sigma: &[Fq4],
    alloc_len: usize,
    threads: usize,
) -> Vec<Fq4> {
    let hb = PAIR_BITS - g.a;
    let epair = eq_table_ext(&sigma[1 + g.a..1 + PAIR_BITS]);
    let ecol = eq_table_ext(&sigma[1 + PAIR_BITS..1 + PAIR_BITS + g.lm]);
    let echunk = eq_table_par(&sigma[1 + PAIR_BITS + g.lm..g.ell_v], threads);
    let total = 1usize << g.ell_x;
    let e_limit = (op.m_v * op.r_v).min(total >> hb);
    let active = e_limit << hb;
    // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
    let mut out: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(alloc_len.max(active)) };
    if e_limit == 0 {
        return out;
    }
    let r_v = op.r_v;
    let chunk_groups = crate::pool::split_len(e_limit, threads.max(1)).max(256);
    let chunk_len = chunk_groups << hb;
    crate::pool::par_chunks_mut(threads.max(1), &mut out[..active], chunk_len, |ci, dst| {
        let e0 = ci * chunk_groups;
        let n_e = dst.len() >> hb;
        let (mut col, mut chunk) = (e0 / r_v, e0 % r_v);
        if hb == 0 {
            let mut off = 0usize;
            while off < n_e {
                let take = (r_v - chunk).min(n_e - off);
                crate::develop::develop_sc1::sc1_scale_slice(
                    &echunk[chunk..chunk + take],
                    &mut dst[off..off + take],
                    ecol[col],
                );
                off += take;
                chunk += take;
                if chunk == r_v {
                    chunk = 0;
                    col += 1;
                }
            }
        } else {
            let span = 1usize << hb;
            for de in 0..n_e {
                let h = ecol[col].mul(echunk[chunk]);
                let sub = &mut dst[de << hb..(de + 1) << hb];
                for (lo, slot) in sub.iter_mut().enumerate().take(span) {
                    *slot = epair[lo].mul(h);
                }
                chunk += 1;
                if chunk == r_v {
                    chunk = 0;
                    col += 1;
                }
            }
        }
    });
    out
}

/// Multilinear extension of `ring_weight_table` at `r_x` (long division by `r_v`).
fn ring_weight_eval(op: &DevelopOp, g: &ScqGeom, sigma: &[Fq4], r_x: &[Fq4]) -> Fq4 {
    let hb = PAIR_BITS - g.a;
    let mut acc = Fq4::ONE;
    for t in 0..hb {
        acc = acc.mul(eq2(sigma[1 + g.a + t], r_x[t]));
    }
    let qw: Vec<[Fq4; 2]> =
        sigma[1 + PAIR_BITS..1 + PAIR_BITS + g.lm].iter().map(|&s| eq_bit(s)).collect();
    let v = div_rem_weights(&r_x[hb..], op.r_v, &qw, op.m_v);
    let echunk = eq_table_ext(&sigma[1 + PAIR_BITS + g.lm..g.ell_v]);
    let gsum = v.iter().zip(&echunk).fold(Fq4::ZERO, |s, (a, b)| s.add(a.mul(*b)));
    acc.mul(gsum)
}

/// Raster table `A(x) = L sum_{i < 2^a} eq(sigma[1..1+a], i) qs(2^a x + i)` from the `SC1`
/// snapshot `snap[ring 2^(5-a) + h]` (taken after `1 + a` rounds).
#[cfg(test)]
fn raster_table(op: &DevelopOp, g: &ScqGeom, snap: &[Fq4]) -> Vec<Fq4> {
    raster_table_active_par(op, g, snap, 1usize << g.ell_x, 1)
}

fn raster_table_active_par(
    op: &DevelopOp,
    g: &ScqGeom,
    snap: &[Fq4],
    alloc_len: usize,
    threads: usize,
) -> Vec<Fq4> {
    let hb = PAIR_BITS - g.a;
    let nx = (op.frame_w * op.frame_h) >> g.a;
    assert_eq!(snap.len(), (op.m_v * op.r_v) << hb, "SC1 snapshot length");
    // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
    let mut t: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(alloc_len.max(nx)) };
    if nx == 0 {
        return t;
    }
    let r_div = FastDiv::new(op.r_v);
    let lo_mask = (1usize << hb) - 1;
    let chunk_len = crate::pool::split_len(nx, threads.max(1)).max(512);
    crate::pool::par_chunks_mut(threads.max(1), &mut t[..nx], chunk_len, |ci, dst| {
        let x0 = ci * chunk_len;
        for (i, slot) in dst.iter_mut().enumerate() {
            let x = x0 + i;
            let (col, chunk) = r_div.div_rem(x >> hb);
            let ring = chunk * op.m_v + col;
            *slot = snap[(ring << hb) | (x & lo_mask)];
        }
    });
    t
}

// ------------------------------------------------------------------------------------------------
// SC_f: raster sample groups -> frame coordinates
// ------------------------------------------------------------------------------------------------

/// `I(z) = [fy < H_0][fxh < W_0 / 2^a] eq(r_x, fy W_0 / 2^a + fxh)` with `z = fxh + 2^ell_fxh fy`.
#[cfg(test)]
fn raster_map_table(op: &DevelopOp, g: &ScqGeom, r_x: &[Fq4]) -> Vec<Fq4> {
    let ex = eq_table_ext(r_x);
    let mut t = vec![Fq4::ZERO; 1usize << (g.ell_fxh + g.ell_fy)];
    for fy in 0..op.frame_h {
        for fxh in 0..g.w0h {
            t[fxh | (fy << g.ell_fxh)] = ex[fy * g.w0h + fxh];
        }
    }
    t
}

/// Prove `SC_f` (`ell_fxh` column rounds followed by `ell_fy` row rounds) directly from the
/// contiguous `a_tab[..frame_h * w0h]` raster buffer without allocating `frame_h << ell_fxh`
/// row-padded copies or `1 << ell_fy` row-padded tails.
#[allow(clippy::too_many_arguments)]
fn prove_sc_f(
    op: &DevelopOp,
    g: &ScqGeom,
    mut a_tab: Vec<Fq4>,
    r_x: &[Fq4],
    mut claim: Fq4,
    tr: &mut Transcript,
    threads: usize,
) -> (Vec<[Fq4; 2]>, Vec<Fq4>, Fq4) {
    let fh = op.frame_h;
    let w0h = g.w0h;
    let nx = fh * w0h;

    let sp = crate::vtime::span("scq_f_i_tab");
    let mut ex = eq_table_prefix_par(r_x, nx, threads);
    sp.stop();

    let sp = crate::vtime::span("scq_rounds_f");
    let out = if g.ell_fxh == 0 {
        // `w0h == 1`: `a_tab[..fh]` and `ex[..fh]` are already 1-per-row tables.
        if g.ell_fy == 0 {
            let f_val = if nx > 0 { a_tab[0] } else { Fq4::ZERO };
            (Vec::new(), Vec::new(), f_val)
        } else {
            let min_len = (2 * fh.div_ceil(2)).max(4);
            if a_tab.len() < min_len {
                a_tab.resize(min_len, Fq4::ZERO);
            }
            if ex.len() < min_len {
                ex.resize(min_len, Fq4::ZERO);
            }
            let g02 = eval_pairs_02_par(&a_tab, &ex, fh.div_ceil(2), threads);
            let (rounds_f, r_f) = prove_pair_active_with_g0(
                &mut a_tab, &mut ex, fh, g.ell_fy, claim, g02, true, LABEL_F, tr, threads,
            );
            (rounds_f, r_f, a_tab[0])
        }
    } else if g.ell_fxh == 1 {
        // `w0h == 2`: `z = fxh + 2 * fy` matches `2 * fy + fxh` with zero per-row padding.
        let active = 2 * fh;
        let min_len = active.max(4);
        if a_tab.len() < min_len {
            a_tab.resize(min_len, Fq4::ZERO);
        }
        if ex.len() < min_len {
            ex.resize(min_len, Fq4::ZERO);
        }
        let g02 = eval_pairs_02_par(&a_tab, &ex, fh, threads);
        let (rounds_f, r_f) = prove_pair_active_with_g0(
            &mut a_tab,
            &mut ex,
            active,
            1 + g.ell_fy,
            claim,
            g02,
            true,
            LABEL_F,
            tr,
            threads,
        );
        (rounds_f, r_f, a_tab[0])
    } else {
        let mut rounds_f = Vec::with_capacity(g.ell_fxh + g.ell_fy);
        let mut r_f = Vec::with_capacity(g.ell_fxh + g.ell_fy);

        // Column Round 0: evaluate `[g(0), g(2)]` directly on `a_tab[..nx]` and `ex[..nx]`.
        let even_w = w0h & !1;
        let g02 = if fh == 0 {
            [Fq4::ZERO; 2]
        } else {
            let parts = crate::pool::par_map_range(threads, fh, |lo, hi| {
                let mut acc = [Fq4::ZERO; 2];
                for fy in lo..hi {
                    let a_row = &a_tab[fy * w0h..(fy + 1) * w0h];
                    let i_row = &ex[fy * w0h..(fy + 1) * w0h];
                    if even_w > 0 {
                        let p = crate::develop::develop_sc1::sc1_eval_pairs_02(
                            &a_row[..even_w],
                            &i_row[..even_w],
                        );
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                    }
                    if w0h & 1 == 1 {
                        let prod = a_row[even_w].mul(i_row[even_w]);
                        acc[0] = acc[0].add(prod);
                        acc[1] = acc[1].add(prod);
                    }
                }
                acc
            });
            sum2(parts)
        };
        let g0 = [g02[0], claim.sub(g02[0]), g02[1]];
        tr.absorb_round_poly_ext(&g0);
        let r0 = tr.challenge_ext::<Fq4>(LABEL_F);
        rounds_f.push([g0[0], g0[2]]);
        r_f.push(r0);
        claim = eval_deg2_ext(&g0, r0);

        // Fused Column Round 0 fold + Column Round 1 evaluation into compact row-strided buffers.
        let mut w_cur = w0h.div_ceil(2);
        let stride = (4 * w_cur.div_ceil(4)).max(4);
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut f_buf: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(fh * stride) };
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut i_buf: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(fh * stride) };
        let j_full = w0h / 4;
        let j_tot = w_cur.div_ceil(2);
        let rows_per = crate::pool::split_len(fh.max(1), threads).max(1);
        let mut g_cur02 = if fh == 0 {
            [Fq4::ZERO; 2]
        } else {
            let items: Vec<(&mut [Fq4], &mut [Fq4])> = f_buf
                .chunks_mut(rows_per * stride)
                .zip(i_buf.chunks_mut(rows_per * stride))
                .collect();
            let parts = crate::pool::par_map_items(threads, items, |ci, (f_ch, i_ch)| {
                let fy0 = ci * rows_per;
                let n_rows = f_ch.len() / stride;
                let mut acc = [Fq4::ZERO; 2];
                for rl in 0..n_rows {
                    let fy = fy0 + rl;
                    let a_row = &a_tab[fy * w0h..(fy + 1) * w0h];
                    let i_row = &ex[fy * w0h..(fy + 1) * w0h];
                    let fd = &mut f_ch[rl * stride..(rl + 1) * stride];
                    let id = &mut i_ch[rl * stride..(rl + 1) * stride];
                    if j_full > 0 {
                        let p = crate::develop::develop_sc1::sc1_fold_eval_dense_02(
                            a_row,
                            i_row,
                            w0h,
                            r0,
                            &mut fd[..2 * j_full],
                            &mut id[..2 * j_full],
                            0,
                            j_full,
                        );
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                    }
                    if j_tot > j_full {
                        let base = 4 * j_full;
                        let rem = w0h - base;
                        let mut qa = [Fq4::ZERO; 4];
                        let mut ia = [Fq4::ZERO; 4];
                        qa[..rem].copy_from_slice(&a_row[base..]);
                        ia[..rem].copy_from_slice(&i_row[base..]);
                        let p = crate::develop::develop_sc1::sc1_fold_eval_dense_02(
                            &qa,
                            &ia,
                            rem,
                            r0,
                            &mut fd[2 * j_full..2 * j_tot],
                            &mut id[2 * j_full..2 * j_tot],
                            0,
                            1,
                        );
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                    }
                }
                acc
            });
            sum2(parts)
        };
        drop(a_tab);
        drop(ex);

        // Column Rounds `1 .. ell_fxh`: in-place fused bind + evaluate per row, compacting into
        // 1-per-row `(f_rows, i_rows)` on the final column round while fusing Row Round 0.
        let mut f_rows = Vec::new();
        let mut i_rows = Vec::new();
        let mut g_fy0 = [Fq4::ZERO; 2];
        for col_r in 1..g.ell_fxh {
            let g_cur = [g_cur02[0], claim.sub(g_cur02[0]), g_cur02[1]];
            tr.absorb_round_poly_ext(&g_cur);
            let rc = tr.challenge_ext::<Fq4>(LABEL_F);
            rounds_f.push([g_cur[0], g_cur[2]]);
            r_f.push(rc);
            claim = eval_deg2_ext(&g_cur, rc);
            if col_r + 1 < g.ell_fxh {
                let w_next = w_cur.div_ceil(2);
                let j_next = w_next.div_ceil(2);
                g_cur02 = if fh == 0 {
                    [Fq4::ZERO; 2]
                } else {
                    let items: Vec<(&mut [Fq4], &mut [Fq4])> = f_buf
                        .chunks_mut(rows_per * stride)
                        .zip(i_buf.chunks_mut(rows_per * stride))
                        .collect();
                    let parts = crate::pool::par_map_items(threads, items, |_, (f_ch, i_ch)| {
                        let n_rows = f_ch.len() / stride;
                        let mut acc = [Fq4::ZERO; 2];
                        for rl in 0..n_rows {
                            let fd = &mut f_ch[rl * stride..rl * stride + 4 * j_next];
                            let id = &mut i_ch[rl * stride..rl * stride + 4 * j_next];
                            let p = fold_eval_02_slice_in_place(fd, id, w_cur, j_next, rc);
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                        }
                        acc
                    });
                    sum2(parts)
                };
                w_cur = w_next;
            } else {
                let pair_rows = fh.div_ceil(2);
                let alloc_fy = (4 * pair_rows.div_ceil(2)).max(4).next_multiple_of(8);
                // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
                f_rows = unsafe { crate::pool::zeroed_vec(alloc_fy) };
                // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
                i_rows = unsafe { crate::pool::zeroed_vec(alloc_fy) };
                if pair_rows > 0 {
                    let chunk_pr = crate::pool::split_len(pair_rows, threads).max(64);
                    let items: Vec<(&mut [Fq4], &mut [Fq4])> = f_rows[..2 * pair_rows]
                        .chunks_mut(2 * chunk_pr)
                        .zip(i_rows[..2 * pair_rows].chunks_mut(2 * chunk_pr))
                        .collect();
                    let (f_src, i_src) = (&f_buf, &i_buf);
                    let eval_fy = g.ell_fy > 0;
                    let parts = crate::pool::par_map_items(threads, items, |ci, (fr_d, ir_d)| {
                        let fy0 = 2 * ci * chunk_pr;
                        let cnt = fh.saturating_sub(fy0).min(fr_d.len());
                        for k in 0..cnt {
                            let base = (fy0 + k) * stride;
                            let fa = f_src[base];
                            let fb = if w_cur > 1 { f_src[base + 1] } else { Fq4::ZERO };
                            let ia = i_src[base];
                            let ib = if w_cur > 1 { i_src[base + 1] } else { Fq4::ZERO };
                            fr_d[k] = fa.add(rc.mul(fb.sub(fa)));
                            ir_d[k] = ia.add(rc.mul(ib.sub(ia)));
                        }
                        if eval_fy {
                            crate::develop::develop_sc1::sc1_eval_pairs_02(fr_d, ir_d)
                        } else {
                            [Fq4::ZERO; 2]
                        }
                    });
                    g_fy0 = sum2(parts);
                }
                drop(f_buf);
                drop(i_buf);
                break;
            }
        }

        if g.ell_fy == 0 {
            let f_val = if fh > 0 { f_rows[0] } else { Fq4::ZERO };
            (rounds_f, r_f, f_val)
        } else {
            let (mut rem_rounds, mut rem_r) = prove_pair_active_with_g0(
                &mut f_rows,
                &mut i_rows,
                fh,
                g.ell_fy,
                claim,
                g_fy0,
                true,
                LABEL_F,
                tr,
                threads,
            );
            rounds_f.append(&mut rem_rounds);
            r_f.append(&mut rem_r);
            (rounds_f, r_f, f_rows[0])
        }
    };
    sp.stop();
    out
}

/// Multilinear extension of [`raster_map_table`] at `(r_fxh, r_fy)`: least-significant-bit
/// automaton for `X = fy W' + fxh` (pending carry in `[0, W' + 1]`) with the comparison flags
/// `fxh < W'` and `fy < H_0`.
fn raster_map_eval(op: &DevelopOp, g: &ScqGeom, r_x: &[Fq4], r_fxh: &[Fq4], r_fy: &[Fq4]) -> Fq4 {
    let w = g.w0h;
    let h = op.frame_h;
    let n_acc = w + 2;
    // State: acc * 4 + ltw * 2 + lth.
    let mut st = vec![Fq4::ZERO; 4 * n_acc];
    st[0] = Fq4::ONE;
    let steps = g.ell_x.max(g.ell_fxh).max(g.ell_fy) + bits(w + 1) + 2;
    let one_zero = [Fq4::ONE, Fq4::ZERO];
    let mut nst = vec![Fq4::ZERO; 4 * n_acc];
    for t in 0..steps {
        let ex = r_fxh.get(t).map_or(one_zero, |&r| eq_bit(r));
        let ey = r_fy.get(t).map_or(one_zero, |&r| eq_bit(r));
        let eo = r_x.get(t).map_or(one_zero, |&r| eq_bit(r));
        let (wb, hbit) = if t < 63 { ((w >> t) & 1, (h >> t) & 1) } else { (0, 0) };
        // Weight of inputs (xb, yb) and output bit ob.
        let wt: [[[Fq4; 2]; 2]; 2] =
            std::array::from_fn(|xb| std::array::from_fn(|yb| std::array::from_fn(|ob| ex[xb].mul(ey[yb]).mul(eo[ob]))));
        nst.fill(Fq4::ZERO);
        for (s, &v) in st.iter().enumerate() {
            if v.is_zero() {
                continue;
            }
            let (acc, ltw, lth) = (s >> 2, (s >> 1) & 1, s & 1);
            for xb in 0..2 {
                if ex[xb].is_zero() {
                    continue;
                }
                let ltw2 = usize::from(xb < wb || (xb == wb && ltw == 1));
                for yb in 0..2 {
                    if ey[yb].is_zero() {
                        continue;
                    }
                    let lth2 = usize::from(yb < hbit || (yb == hbit && lth == 1));
                    let sum = acc + xb + yb * w;
                    let (ob, acc2) = (sum & 1, sum >> 1);
                    let f = wt[xb][yb][ob];
                    if f.is_zero() {
                        continue;
                    }
                    let s2 = acc2 * 4 + ltw2 * 2 + lth2;
                    nst[s2] = nst[s2].add(v.mul(f));
                }
            }
        }
        std::mem::swap(&mut st, &mut nst);
    }
    st[3]
}

// ------------------------------------------------------------------------------------------------
// SC_m: MCU index -> output values and taps
// ------------------------------------------------------------------------------------------------

/// `P_u(m) = eq(rho_hi, 3 m + u)` for `m < 2^ell_m` (zero when `3 m + u` exceeds `rho_hi`).
#[cfg(test)]
fn mcu_index_table(g: &ScqGeom, rho_hi: &[Fq4], u: usize) -> Vec<Fq4> {
    let e = eq_table_ext(rho_hi);
    (0..1usize << g.ell_m).map(|m| e.get(3 * m + u).copied().unwrap_or(Fq4::ZERO)).collect()
}

/// Build all three `P_u(m)` (`u in 0..3`) tables over their active prefix in parallel from a
/// single `eq(rho_hi, .)` table.
fn mcu_index_tables_par(
    g: &ScqGeom,
    rho_hi: &[Fq4],
    alloc_len: usize,
    threads: usize,
) -> ([Vec<Fq4>; 3], usize) {
    let e = eq_table_par(rho_hi, threads);
    let max_m = e.len().div_ceil(3).min(1usize << g.ell_m);
    let cap = alloc_len.max(max_m);
    // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
    let mut p: [Vec<Fq4>; 3] = std::array::from_fn(|_| unsafe { crate::pool::zeroed_vec(cap) });
    if max_m > 0 {
        let ptrs = [
            SyncFq4MutPtr(p[0].as_mut_ptr()),
            SyncFq4MutPtr(p[1].as_mut_ptr()),
            SyncFq4MutPtr(p[2].as_mut_ptr()),
        ];
        let ptrs = &ptrs;
        crate::pool::par_map_range(threads.max(1), max_m, |lo, hi| {
            for m in lo..hi {
                let base = 3 * m;
                for u in 0..3 {
                    if let Some(&v) = e.get(base + u) {
                        // SAFETY: workers own disjoint `m` ranges `[lo, hi)` within `0..cap`.
                        unsafe {
                            *ptrs[u].0.add(m) = v;
                        }
                    }
                }
            }
        });
    }
    (p, max_m)
}

/// Multilinear extension of [`mcu_index_table`] at `r_m` (carry automaton of `3 m + u`).
fn mcu_index_eval(r_m: &[Fq4], rho_hi: &[Fq4], u: usize) -> Fq4 {
    let one_zero = [Fq4::ONE, Fq4::ZERO];
    let steps = (r_m.len() + 2).max(rho_hi.len());
    let mut w = [Fq4::ZERO; 3];
    w[u] = Fq4::ONE;
    for t in 0..steps {
        let em = r_m.get(t).map_or(one_zero, |&r| eq_bit(r));
        let eo = rho_hi.get(t).map_or(one_zero, |&r| eq_bit(r));
        let mut nw = [Fq4::ZERO; 3];
        for (acc, &v) in w.iter().enumerate() {
            if v.is_zero() {
                continue;
            }
            for (mb, &e) in em.iter().enumerate() {
                let s = acc + 3 * mb;
                let f = e.mul(eo[s & 1]);
                if !f.is_zero() {
                    nw[s >> 1] = nw[s >> 1].add(v.mul(f));
                }
            }
        }
        w = nw;
    }
    w[0]
}

/// Redacted pixels of one MCU: bit `px` of row `py` is set when the pixel lies in a box.
type McuMask = [u16; MCU];

/// Masks of every MCU that meets a redaction box, keyed by MCU index.
fn mcu_masks(op: &DevelopOp, g: &ScqGeom) -> HashMap<usize, McuMask> {
    let mut out: HashMap<usize, McuMask> = HashMap::new();
    for b in &op.kernels.redactions {
        let (x0, y0) = (b.x.min(op.out_w), b.y.min(op.out_h));
        let (x1, y1) = (b.x.saturating_add(b.width).min(op.out_w), b.y.saturating_add(b.height).min(op.out_h));
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        for mr in y0 / MCU..y1.div_ceil(MCU) {
            for mc in x0 / MCU..x1.div_ceil(MCU) {
                let mask = out.entry(mr * g.wm + mc).or_insert([0; MCU]);
                for (py, row) in mask.iter_mut().enumerate() {
                    let oy = mr * MCU + py;
                    if oy < y0 || oy >= y1 {
                        continue;
                    }
                    for px in 0..MCU {
                        let ox = mc * MCU + px;
                        if ox >= x0 && ox < x1 {
                            *row |= 1 << px;
                        }
                    }
                }
            }
        }
    }
    out
}

/// In-MCU tap table `Lam[j][i] = sum coef[w] k_{p,c}[tr][tc]` over unmasked pixels `(py, px)`,
/// channels `c` and taps with `j = py + tr`, `i = px + tc` (`w = 48 py + 3 px + c`).
fn lambda(op: &DevelopOp, coef: &[Fq4], mask: Option<&McuMask>) -> [[Fq4; SPAN]; SPAN] {
    let mut lam = [[Fq4::ZERO; SPAN]; SPAN];
    for py in 0..MCU {
        for px in 0..MCU {
            if mask.is_some_and(|m| (m[py] >> px) & 1 == 1) {
                continue;
            }
            let p = CfaPhase::pos(op.crop_y + py, op.crop_x + px);
            for c in 0..3 {
                let cf = coef[48 * py + 3 * px + c];
                if cf.is_zero() {
                    continue;
                }
                let k = &op.kernels.taps[p][c];
                for tr in 0..5 {
                    for tc in 0..5 {
                        let kv = k[5 * tr + tc];
                        if kv != 0 {
                            let e = &mut lam[py + tr][px + tc];
                            *e = e.add(cf.mul_f(i64_to_f(kv)));
                        }
                    }
                }
            }
        }
    }
    lam
}

/// Frame-side weights of the MCU taps: `eq(r_fy, refl(cy + 16 mr + j - 2))` and the same for
/// columns, with the reflect-101 border of the frame.
struct FrameWeights {
    eqy: Vec<Fq4>,
    eqx: Vec<Fq4>,
}

impl FrameWeights {
    fn new(r_fy: &[Fq4], r_fx: &[Fq4]) -> Self {
        Self { eqy: eq_table_ext(r_fy), eqx: eq_table_ext(r_fx) }
    }

    fn rows(&self, op: &DevelopOp, mr: usize) -> [Fq4; SPAN] {
        std::array::from_fn(|j| {
            let z = (op.crop_y + MCU * mr + j) as isize - 2;
            self.eqy[reflect_101(z, op.frame_h)]
        })
    }

    fn cols(&self, op: &DevelopOp, mc: usize) -> [Fq4; SPAN] {
        std::array::from_fn(|i| {
            let z = (op.crop_x + MCU * mc + i) as isize - 2;
            self.eqx[reflect_101(z, op.frame_w)]
        })
    }
}

fn mat_vec(lam: &[[Fq4; SPAN]; SPAN], v: &[Fq4; SPAN]) -> [Fq4; SPAN] {
    std::array::from_fn(|j| lam[j].iter().zip(v).fold(Fq4::ZERO, |s, (a, b)| s.add(a.mul(*b))))
}

fn dot(a: &[Fq4; SPAN], b: &[Fq4; SPAN]) -> Fq4 {
    a.iter().zip(b).fold(Fq4::ZERO, |s, (x, y)| s.add(x.mul(*y)))
}

/// In-MCU coefficients `[w >> 8 = u] eq(rho_lo, w mod 256)` scaled by `scale[u]`.
fn mcu_coefs(rho_lo: &[Fq4], scale: [Fq4; 3]) -> Vec<Fq4> {
    let e = eq_table_ext(rho_lo);
    (0..MCU_VALUES).map(|w| scale[w >> MCU_LO_BITS].mul(e[w & 0xff])).collect()
}

/// Frame point split `(r_fy, r_fx)` from the `SC_f` point `(r_fxh, r_fy)`: the column point is
/// `(sigma[1..1+a], r_fxh)`.
fn frame_point(g: &ScqGeom, sigma: &[Fq4], r_f: &[Fq4]) -> (Vec<Fq4>, Vec<Fq4>) {
    let mut r_fx = sigma[1..1 + g.a].to_vec();
    r_fx.extend_from_slice(&r_f[..g.ell_fxh]);
    (r_f[g.ell_fxh..].to_vec(), r_fx)
}

/// Prover tables `Q_u(m) = L sum_{unmasked in-MCU taps} ...` for `u < 3`, `m < 2^ell_m`.
#[cfg(test)]
fn mcu_tap_tables(
    op: &DevelopOp,
    g: &ScqGeom,
    rho_lo: &[Fq4],
    r_fy: &[Fq4],
    fw: &FrameWeights,
    l: Fq4,
    threads: usize,
) -> [Vec<Fq4>; 3] {
    mcu_tap_tables_active(op, g, rho_lo, r_fy, fw, l, 1usize << g.ell_m, threads)
}

/// Prover tables `Q_u(m) = L sum_{unmasked in-MCU taps} ...` for `u < 3`, `m < nmcu`.
///
/// Regular rows whose 20 frame offsets lie strictly inside `[0, frame_h)` factor `fw.rows(mr)` via
/// [`offset_classes`], reducing each unmasked MCU evaluation from 20 to at most 3 `Fq4` products.
#[allow(clippy::too_many_arguments)]
fn mcu_tap_tables_active(
    op: &DevelopOp,
    g: &ScqGeom,
    rho_lo: &[Fq4],
    r_fy: &[Fq4],
    fw: &FrameWeights,
    l: Fq4,
    alloc_len: usize,
    threads: usize,
) -> [Vec<Fq4>; 3] {
    let unit = |u: usize| std::array::from_fn(|k| if k == u { Fq4::ONE } else { Fq4::ZERO });
    let coefs: [Vec<Fq4>; 3] = std::array::from_fn(|u| mcu_coefs(rho_lo, unit(u)));
    let lams: [[[Fq4; SPAN]; SPAN]; 3] = std::array::from_fn(|u| lambda(op, &coefs[u], None));

    let cols: Vec<[[Fq4; SPAN]; 3]> = crate::pool::par_map(threads.max(1), g.wm, |mc| {
        let x = fw.cols(op, mc);
        std::array::from_fn(|u| mat_vec(&lams[u], &x))
    });
    let masks = mcu_masks(op, g);
    let mut row_has_mask = vec![false; g.hm];
    for &m in masks.keys() {
        let mr = m / g.wm;
        if mr < g.hm {
            row_has_mask[mr] = true;
        }
    }
    // Partially redacted border MCUs share a handful of distinct bitmasks across the image,
    // while interior MCUs of a redaction box have `mask == [u16::MAX; MCU]` and evaluate to zero.
    let mut mask_lams: HashMap<McuMask, [[[Fq4; SPAN]; SPAN]; 3]> = HashMap::new();
    for &mask in masks.values() {
        if mask == [u16::MAX; MCU] || mask_lams.contains_key(&mask) {
            continue;
        }
        let triple = std::array::from_fn(|u| lambda(op, &coefs[u], Some(&mask)));
        mask_lams.insert(mask, triple);
    }

    // Factor regular row weights `eq(r_fy, crop_y + 16 mr + j - 2) = eq_lo[lo] * eq_hi[mr + hi]`.
    let y_cls = if r_fy.len() >= 4 { offset_classes(op.crop_y) } else { Vec::new() };
    let n_cls = y_cls.len();
    let (ey_hi, zp_cols): (Vec<Fq4>, Vec<[[Fq4; 4]; 3]>) = if n_cls > 0 && n_cls <= 4 {
        let ey_lo = eq_table_ext(&r_fy[..4]);
        let ey_hi = eq_table_ext(&r_fy[4..]);
        let zp: Vec<[[Fq4; 4]; 3]> = cols
            .iter()
            .map(|z| {
                std::array::from_fn(|u| {
                    let mut c_arr = [Fq4::ZERO; 4];
                    for (ci, (_, members)) in y_cls.iter().enumerate() {
                        c_arr[ci] = members
                            .iter()
                            .fold(Fq4::ZERO, |s, &(j, lo)| s.add(ey_lo[lo].mul(z[u][j])));
                    }
                    c_arr
                })
            })
            .collect();
        (ey_hi, zp)
    } else {
        (Vec::new(), Vec::new())
    };
    let y_hi_offs: [i64; 4] = std::array::from_fn(|c| y_cls.get(c).map_or(0, |x| x.0));
    let use_factored = !zp_cols.is_empty();

    let cap = alloc_len.max(g.nmcu());
    // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
    let mut q: [Vec<Fq4>; 3] = std::array::from_fn(|_| unsafe { crate::pool::zeroed_vec(cap) });
    if g.hm > 0 && g.wm > 0 {
        let ptrs = [
            SyncFq4MutPtr(q[0].as_mut_ptr()),
            SyncFq4MutPtr(q[1].as_mut_ptr()),
            SyncFq4MutPtr(q[2].as_mut_ptr()),
        ];
        let ptrs = &ptrs;
        let (cols, masks, mask_lams, row_has_mask, ey_hi, zp_cols) =
            (&cols, &masks, &mask_lams, &row_has_mask, &ey_hi, &zp_cols);
        crate::pool::par_map_range(threads.max(1), g.hm, |lo, hi| {
            for mr in lo..hi {
                let row_base = mr * g.wm;
                let base_y = op.crop_y + MCU * mr;
                let regular = use_factored && base_y >= 2 && base_y + SPAN - 2 <= op.frame_h;
                let has_mask = row_has_mask[mr];
                if regular && !has_mask {
                    let mut wh = [Fq4::ZERO; 4];
                    for c in 0..n_cls {
                        wh[c] = l.mul(ey_hi[(mr as i64 + y_hi_offs[c]) as usize]);
                    }
                    for (mc, zp) in zp_cols.iter().enumerate() {
                        let m_idx = row_base + mc;
                        for u in 0..3 {
                            let mut val = wh[0].mul(zp[u][0]);
                            for c in 1..n_cls {
                                val = val.add(wh[c].mul(zp[u][c]));
                            }
                            // SAFETY: workers write disjoint MCU rows `mr in lo..hi`.
                            unsafe {
                                *ptrs[u].0.add(m_idx) = val;
                            }
                        }
                    }
                    continue;
                }
                let yl: [Fq4; SPAN] = fw.rows(op, mr).map(|v| l.mul(v));
                if regular {
                    let mut wh = [Fq4::ZERO; 4];
                    for c in 0..n_cls {
                        wh[c] = l.mul(ey_hi[(mr as i64 + y_hi_offs[c]) as usize]);
                    }
                    for (mc, zp) in zp_cols.iter().enumerate() {
                        let m_idx = row_base + mc;
                        match masks.get(&m_idx) {
                            None => {
                                for u in 0..3 {
                                    let mut val = wh[0].mul(zp[u][0]);
                                    for c in 1..n_cls {
                                        val = val.add(wh[c].mul(zp[u][c]));
                                    }
                                    // SAFETY: workers write disjoint MCU rows `mr in lo..hi`.
                                    unsafe {
                                        *ptrs[u].0.add(m_idx) = val;
                                    }
                                }
                            }
                            Some(mask) => {
                                if *mask == [u16::MAX; MCU] {
                                    continue;
                                }
                                let x = fw.cols(op, mc);
                                let lms = &mask_lams[mask];
                                for u in 0..3 {
                                    let val = dot(&yl, &mat_vec(&lms[u], &x));
                                    // SAFETY: workers write disjoint MCU rows `mr in lo..hi`.
                                    unsafe {
                                        *ptrs[u].0.add(m_idx) = val;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (mc, z) in cols.iter().enumerate() {
                        let m_idx = row_base + mc;
                        match if has_mask { masks.get(&m_idx) } else { None } {
                            None => {
                                for u in 0..3 {
                                    let val = dot(&yl, &z[u]);
                                    // SAFETY: workers write disjoint MCU rows `mr in lo..hi`.
                                    unsafe {
                                        *ptrs[u].0.add(m_idx) = val;
                                    }
                                }
                            }
                            Some(mask) => {
                                if *mask == [u16::MAX; MCU] {
                                    continue;
                                }
                                let x = fw.cols(op, mc);
                                let lms = &mask_lams[mask];
                                for u in 0..3 {
                                    let val = dot(&yl, &mat_vec(&lms[u], &x));
                                    // SAFETY: workers write disjoint MCU rows `mr in lo..hi`.
                                    unsafe {
                                        *ptrs[u].0.add(m_idx) = val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }
    q
}

/// Classes of the 20 frame offsets `j` of an MCU row by the high part of `c0 + j - 2`:
/// `(high offset, [(j, low 4 bits)])`.
fn offset_classes(c0: usize) -> Vec<(i64, Vec<(usize, usize)>)> {
    let mut out: Vec<(i64, Vec<(usize, usize)>)> = Vec::new();
    for j in 0..SPAN {
        let v = c0 as i64 + j as i64 - 2;
        let (hi, lo) = (v >> 4, (v & 15) as usize);
        match out.iter_mut().find(|c| c.0 == hi) {
            Some(c) => c.1.push((j, lo)),
            None => out.push((hi, vec![(j, lo)])),
        }
    }
    out
}

/// Verifier evaluation `L sum_u phat[u] Q_u~(r_m)` of the tap tables.
///
/// Rows and columns of MCUs whose 20 frame offsets all lie inside the frame use the product form
/// `eq(r, z) = eq(r_lo, z mod 16) eq(r_hi, z >> 4)`: per MCU the row weight is a sum of at most
/// four terms `eq(r_fy_hi, mr + o)` times per-column aggregates. Border rows and columns and MCUs
/// meeting a redaction box use the explicit `20`-point weights.
fn mcu_tap_eval(
    op: &DevelopOp,
    g: &ScqGeom,
    rho_lo: &[Fq4],
    phat: [Fq4; 3],
    r_fy: &[Fq4],
    r_fx: &[Fq4],
    r_m: &[Fq4],
    l: Fq4,
) -> Fq4 {
    let fw = FrameWeights::new(r_fy, r_fx);
    let coef = mcu_coefs(rho_lo, phat);
    let lam = lambda(op, &coef, None);
    // Column aggregates Z[mc] = Lam x(mc).
    let x_cls = offset_classes(op.crop_x);
    let ex_lo = eq_table_ext(&r_fx[..4]);
    let ex_hi = eq_table_ext(&r_fx[4..]);
    let lam_b: Vec<[Fq4; SPAN]> = x_cls
        .iter()
        .map(|(_, members)| {
            std::array::from_fn(|j| {
                members.iter().fold(Fq4::ZERO, |s, &(i, lo)| s.add(lam[j][i].mul(ex_lo[lo])))
            })
        })
        .collect();
    let col_regular = |mc: usize| {
        let base = op.crop_x + MCU * mc;
        base >= 2 && base + SPAN - 2 <= op.frame_w
    };
    let zc: Vec<[Fq4; SPAN]> = (0..g.wm)
        .map(|mc| {
            if col_regular(mc) {
                let mut z = [Fq4::ZERO; SPAN];
                for ((hi, _), lb) in x_cls.iter().zip(&lam_b) {
                    let w = ex_hi[(mc as i64 + hi) as usize];
                    for (zj, lj) in z.iter_mut().zip(lb) {
                        *zj = zj.add(w.mul(*lj));
                    }
                }
                z
            } else {
                mat_vec(&lam, &fw.cols(op, mc))
            }
        })
        .collect();
    // Row classes and per-column class aggregates for regular rows.
    let y_cls = offset_classes(op.crop_y);
    let ey_lo = eq_table_ext(&r_fy[..4]);
    let ey_hi = eq_table_ext(&r_fy[4..]);
    let zp: Vec<Vec<Fq4>> = zc
        .iter()
        .map(|z| {
            y_cls
                .iter()
                .map(|(_, members)| members.iter().fold(Fq4::ZERO, |s, &(j, lo)| s.add(ey_lo[lo].mul(z[j]))))
                .collect()
        })
        .collect();
    let row_regular = |mr: usize| {
        let base = op.crop_y + MCU * mr;
        base >= 2 && base + SPAN - 2 <= op.frame_h
    };
    // eq(r_m, m) by two half tables.
    let lo_bits = g.ell_m / 2;
    let em_lo = eq_table_ext(&r_m[..lo_bits]);
    let em_hi = eq_table_ext(&r_m[lo_bits..]);
    let lo_mask = (1usize << lo_bits) - 1;
    let eqm = |m: usize| em_lo[m & lo_mask].mul(em_hi[m >> lo_bits]);
    let masks = mcu_masks(op, g);
    // Masked MCUs per row: the sorted columns and a membership flag per column.
    let mut masked_rows: HashMap<usize, (Vec<usize>, Vec<bool>)> = HashMap::new();
    for &m in masks.keys() {
        let e = masked_rows.entry(m / g.wm).or_insert_with(|| (Vec::new(), vec![false; g.wm]));
        e.0.push(m % g.wm);
        e.1[m % g.wm] = true;
    }
    let mut total = Fq4::ZERO;
    let mut cache: HashMap<McuMask, [[Fq4; SPAN]; SPAN]> = HashMap::new();
    for mr in 0..g.hm {
        let skip = masked_rows.get(&mr);
        let is_skipped = |mc: usize| skip.is_some_and(|s| s.1[mc]);
        if row_regular(mr) {
            let mut acc = vec![Fq4::ZERO; y_cls.len()];
            for (mc, zpc) in zp.iter().enumerate() {
                if skip.is_some() && is_skipped(mc) {
                    continue;
                }
                let e = eqm(mr * g.wm + mc);
                for (a, z) in acc.iter_mut().zip(zpc) {
                    *a = a.add(e.mul(*z));
                }
            }
            for ((hi, _), a) in y_cls.iter().zip(&acc) {
                total = total.add(ey_hi[(mr as i64 + hi) as usize].mul(*a));
            }
        } else {
            let y = fw.rows(op, mr);
            for (mc, z) in zc.iter().enumerate() {
                if skip.is_some() && is_skipped(mc) {
                    continue;
                }
                total = total.add(eqm(mr * g.wm + mc).mul(dot(&y, z)));
            }
        }
        if let Some((list, _)) = skip {
            let y = fw.rows(op, mr);
            for &mc in list {
                let m = mr * g.wm + mc;
                let mask = &masks[&m];
                if mask.iter().all(|&r| r == u16::MAX) {
                    continue;
                }
                let lm = cache.entry(*mask).or_insert_with(|| lambda(op, &coef, Some(mask)));
                total = total.add(eqm(m).mul(dot(&y, &mat_vec(lm, &fw.cols(op, mc)))));
            }
        }
    }
    l.mul(total)
}

// ------------------------------------------------------------------------------------------------
// Prover and verifier
// ------------------------------------------------------------------------------------------------

/// Prove `q~(sigma)` after `SC1`. `snap` is the `SC1` weight table after `1 + a` rounds
/// ([`crate::develop::DevelopSc1::take_snapshot`]); `rho` is the image point (`ell_w`
/// coordinates) and `sigma` the `SC1` point.
pub fn prove(
    op: &DevelopOp,
    g: &ScqGeom,
    rho: &[Fq4],
    sigma: &[Fq4],
    snap: &[Fq4],
    tr: &mut Transcript,
    threads: usize,
) -> ScqProof {
    assert_eq!((rho.len(), sigma.len()), (g.ell_w, g.ell_v), "point lengths");
    let threads = threads.max(1);
    let l = limb_factor(sigma[0]);

    // SC_s: allocate only the active prefix `max(nx, active_b)` (skipping the zero tail up to
    // `1 << ell_x`), keep `a_tab` unmutated across Round 0 for `SC_f`, and fuse bind + evaluate.
    let hb = PAIR_BITS - g.a;
    let nx = (op.frame_w * op.frame_h) >> g.a;
    let active_b = ((op.m_v * op.r_v).min((1usize << g.ell_x) >> hb)) << hb;
    let active_s = nx.max(active_b);
    let alloc_s = (4 * active_s.div_ceil(4)).max(4).next_multiple_of(8);

    let sp = crate::vtime::span("scq_a_tab");
    let a_tab = raster_table_active_par(op, g, snap, alloc_s, threads);
    sp.stop();
    let sp = crate::vtime::span("scq_b_tab");
    let b_tab = ring_weight_table_active_par(op, g, sigma, alloc_s, threads);
    sp.stop();
    let sp = crate::vtime::span("scq_rounds_s");
    let (q_val, rounds_s, r_x, a_val) = if g.ell_x == 0 {
        let qv = if nx > 0 && active_b > 0 { a_tab[0].mul(b_tab[0]) } else { Fq4::ZERO };
        let av = if nx > 0 { a_tab[0] } else { Fq4::ZERO };
        tr.absorb_ext(qv);
        drop(b_tab);
        (qv, Vec::new(), Vec::new(), av)
    } else {
        let g0 = eval_pairs_par(&a_tab, &b_tab, active_s.div_ceil(2), threads);
        let qv = g0[0].add(g0[1]);
        tr.absorb_ext(qv);
        tr.absorb_round_poly_ext(&g0);
        let r0 = tr.challenge_ext::<Fq4>(LABEL_S);
        if g.ell_x == 1 {
            drop(b_tab);
            let a0 = if nx > 0 { a_tab[0] } else { Fq4::ZERO };
            let a1 = if nx > 1 { a_tab[1] } else { Fq4::ZERO };
            let av = a0.add(r0.mul(a1.sub(a0)));
            (qv, vec![[g0[0], g0[2]]], vec![r0], av)
        } else {
            let mut a_cur = Vec::new();
            let mut b_cur = Vec::new();
            let claim1 = eval_deg2_ext(&g0, r0);
            let g1_02 = fold_eval_02_into_bufs(
                &a_tab,
                &b_tab,
                active_s,
                r0,
                &mut a_cur,
                &mut b_cur,
                threads,
            );
            drop(b_tab);
            let (mut rem_rounds, mut rem_r) = prove_pair_active_with_g0(
                &mut a_cur,
                &mut b_cur,
                active_s.div_ceil(2),
                g.ell_x - 1,
                claim1,
                g1_02,
                true,
                LABEL_S,
                tr,
                threads,
            );
            let mut rounds_s = Vec::with_capacity(g.ell_x);
            rounds_s.push([g0[0], g0[2]]);
            rounds_s.append(&mut rem_rounds);
            let mut r_x = Vec::with_capacity(g.ell_x);
            r_x.push(r0);
            r_x.append(&mut rem_r);
            (qv, rounds_s, r_x, a_cur[0])
        }
    };
    tr.absorb_ext(a_val);
    sp.stop();

    // SC_f: evaluate and fold directly over active `(w0h, frame_h)` bounds without padded copies.
    let (rounds_f, r_f, f_val) = prove_sc_f(op, g, a_tab, &r_x, a_val, tr, threads);
    tr.absorb_ext(f_val);

    // SC_m: allocate only the active MCU prefix and fuse bind + evaluate across the 3 pairs.
    let sp = crate::vtime::span("scq_m_tab");
    let (r_fy, r_fx) = frame_point(g, sigma, &r_f);
    let fw = FrameWeights {
        eqy: eq_table_par(&r_fy, threads),
        eqx: eq_table_par(&r_fx, threads),
    };
    let (rho_lo, rho_hi) = rho.split_at(MCU_LO_BITS);
    let max_m_est = (1usize << rho_hi.len()).div_ceil(3).min(1usize << g.ell_m);
    let active_m_est = g.nmcu().max(max_m_est);
    let alloc_m = (4 * active_m_est.div_ceil(4)).max(4).next_multiple_of(8);
    let mut q = mcu_tap_tables_active(op, g, rho_lo, &r_fy, &fw, l, alloc_m, threads);
    let (mut p_tabs, max_m) = mcu_index_tables_par(g, rho_hi, alloc_m, threads);
    sp.stop();
    let sp = crate::vtime::span("scq_rounds_m");
    let rounds_m = prove_3pairs_active_in_place(
        &mut p_tabs,
        &mut q,
        g.nmcu().max(max_m),
        g.ell_m,
        LABEL_M,
        tr,
        threads,
    );
    sp.stop();
    ScqProof { q_val, a_val, f_val, rounds_s, rounds_f, rounds_m }
}

/// Verify a delegated evaluation; returns `q~(sigma)` on success.
pub fn verify(
    op: &DevelopOp,
    g: &ScqGeom,
    rho: &[Fq4],
    sigma: &[Fq4],
    proof: &ScqProof,
    tr: &mut Transcript,
) -> Option<Fq4> {
    let (ns, nf, nm) = g.rounds();
    if (rho.len(), sigma.len()) != (g.ell_w, g.ell_v)
        || proof.rounds_s.len() != ns
        || proof.rounds_f.len() != nf
        || proof.rounds_m.len() != nm
        || ![proof.q_val, proof.a_val, proof.f_val].iter().all(|v| v.is_canonical())
    {
        return None;
    }
    let l = limb_factor(sigma[0]);
    tr.absorb_ext(proof.q_val);
    let (fin, r_x) = verify_rounds(&proof.rounds_s, proof.q_val, LABEL_S, tr)?;
    if fin != proof.a_val.mul(ring_weight_eval(op, g, sigma, &r_x)) {
        return None;
    }
    tr.absorb_ext(proof.a_val);
    let (fin, r_f) = verify_rounds(&proof.rounds_f, proof.a_val, LABEL_F, tr)?;
    let (r_fxh, r_fy) = r_f.split_at(g.ell_fxh);
    if fin != proof.f_val.mul(raster_map_eval(op, g, &r_x, r_fxh, r_fy)) {
        return None;
    }
    tr.absorb_ext(proof.f_val);
    let (fin, r_m) = verify_rounds(&proof.rounds_m, proof.f_val, LABEL_M, tr)?;
    let (r_fy, r_fx) = frame_point(g, sigma, &r_f);
    let (rho_lo, rho_hi) = rho.split_at(MCU_LO_BITS);
    let phat: [Fq4; 3] = std::array::from_fn(|u| mcu_index_eval(&r_m, rho_hi, u));
    let want = mcu_tap_eval(op, g, rho_lo, phat, &r_fy, &r_fx, &r_m, l);
    (fin == want).then_some(proof.q_val)
}

#[cfg(test)]
#[path = "scq_tests.rs"]
mod tests;

#[cfg(test)]
mod par_tests {
    use super::*;
    use crate::greyhound::Params;
    use crate::ring::D as RING_D;
    use zkd_dng_core::{
        CfaPhase as Cfa, CropRect, DevDescriptor, RedactionBox, ToneParams, TonePoint,
        DEFAULT_KERNEL_SHIFT, TONE_POINT_MAX,
    };

    #[test]
    fn scq_prover_deterministic_across_threads() {
        let mut d = DevDescriptor {
            cfa: Cfa::Gbrg,
            bits: 14,
            black: [512, 513, 512, 511],
            white: 16_383,
            wb_gains: [525, 256, 256, 397],
            wb_shift: 8,
            color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
            matrix_shift: 10,
            kernel_shift: DEFAULT_KERNEL_SHIFT,
            crop: Some(CropRect { x: 2, y: 4, width: 96, height: 64 }),
            redactions: vec![
                RedactionBox { x: 16, y: 16, width: 48, height: 32, fill: [0, 0, 0] },
                RedactionBox { x: 3, y: 5, width: 40, height: 30, fill: [0, 0, 0] },
            ],
            tone: ToneParams {
                exposure_ev_hundredths: 35,
                curve: vec![
                    TonePoint { x: 0, y: 0 },
                    TonePoint { x: 5_000, y: 5_000 },
                    TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
                ],
            },
            output_bits: 8,
        };
        for (w, h, m, r, crop) in [
            (102usize, 70usize, 32usize, 7usize, Some((2, 4, 96, 64))),
            (128, 96, 64, 6, None),
        ] {
            d.crop = crop.map(|(x, y, width, height)| CropRect { x, y, width, height });
            let params =
                Params { kappa: 1, kappa2: 1, m, r, seed_a: 0, seed_b: 0, beta_sq: 0, linf_cap: 0 };
            let op = DevelopOp::new(&d, w, h, &params).unwrap();
            let ell_v = bits(RING_D * m * r);
            let ell_w = bits(op.output_len());
            let g = ScqGeom::new(&op, ell_v, ell_w).unwrap();
            let mut tc = Transcript::new(b"scq-par-chal");
            tc.absorb_u64(b"w", w as u64);
            let sigma = tc.challenge_vec_fq4(b"sigma", ell_v);
            let rho = tc.challenge_vec_fq4(b"rho", ell_w);
            let snap = tc.challenge_vec_fq4(b"snap", (m * r) << (PAIR_BITS - g.a));

            let (ref_pf, ref_end) = {
                let mut tr = Transcript::new(b"scq-par-run");
                let pf = prove(&op, &g, &rho, &sigma, &snap, &mut tr, 1);
                (pf, tr.challenge_fq4(b"end"))
            };

            for th in [3usize, 16] {
                let mut tr = Transcript::new(b"scq-par-run");
                let pf = prove(&op, &g, &rho, &sigma, &snap, &mut tr, th);
                assert_eq!(pf, ref_pf, "w={w} th={th}");
                assert_eq!(tr.challenge_fq4(b"end"), ref_end, "w={w} th={th} tr");
            }
        }
    }

    fn ref_prove_explicit_padded(
        op: &DevelopOp,
        g: &ScqGeom,
        rho: &[Fq4],
        sigma: &[Fq4],
        snap: &[Fq4],
        tr: &mut Transcript,
    ) -> ScqProof {
        let round_poly_ref = |pairs: &[(&[Fq4], &[Fq4])]| -> [Fq4; 3] {
            let half = pairs[0].0.len() / 2;
            let mut acc = [Fq4::ZERO; 3];
            for (f, gt) in pairs {
                for i in 0..half {
                    let (f0, f1, g0, g1) = (f[2 * i], f[2 * i + 1], gt[2 * i], gt[2 * i + 1]);
                    acc[0] = acc[0].add(f0.mul(g0));
                    acc[1] = acc[1].add(f1.mul(g1));
                    acc[2] = acc[2].add(f1.add(f1).sub(f0).mul(g1.add(g1).sub(g0)));
                }
            }
            acc
        };
        let fold_vec = |t: &mut Vec<Fq4>, r: Fq4| {
            let half = t.len() / 2;
            for i in 0..half {
                let (a, b) = (t[2 * i], t[2 * i + 1]);
                t[i] = a.add(r.mul(b.sub(a)));
            }
            t.truncate(half);
        };
        let prove_rounds_ref = |tables: &mut [(Vec<Fq4>, Vec<Fq4>)],
                                n: usize,
                                label: &[u8],
                                tr: &mut Transcript|
         -> (Vec<[Fq4; 2]>, Vec<Fq4>) {
            let mut rounds = Vec::with_capacity(n);
            let mut point = Vec::with_capacity(n);
            for _ in 0..n {
                let pairs: Vec<(&[Fq4], &[Fq4])> =
                    tables.iter().map(|(f, gt)| (f.as_slice(), gt.as_slice())).collect();
                let gp = round_poly_ref(&pairs);
                tr.absorb_round_poly_ext(&gp);
                let r = tr.challenge_ext::<Fq4>(label);
                for (f, gt) in tables.iter_mut() {
                    fold_vec(f, r);
                    fold_vec(gt, r);
                }
                rounds.push([gp[0], gp[2]]);
                point.push(r);
            }
            (rounds, point)
        };

        let l = limb_factor(sigma[0]);
        let a_tab = raster_table(op, g, snap);
        let b_tab = ring_weight_table(op, g, sigma);
        let q_val: Fq4 = a_tab.iter().zip(&b_tab).fold(Fq4::ZERO, |s, (&a, &b)| s.add(a.mul(b)));
        tr.absorb_ext(q_val);
        let mut s_tabs = vec![(a_tab.clone(), b_tab)];
        let (rounds_s, r_x) = prove_rounds_ref(&mut s_tabs, g.ell_x, LABEL_S, tr);
        let a_val = s_tabs[0].0[0];
        tr.absorb_ext(a_val);

        let mut f_full = vec![Fq4::ZERO; 1usize << (g.ell_fxh + g.ell_fy)];
        for fy in 0..op.frame_h {
            for fxh in 0..g.w0h {
                f_full[fxh | (fy << g.ell_fxh)] = a_tab[fy * g.w0h + fxh];
            }
        }
        let i_full = raster_map_table(op, g, &r_x);
        let mut f_tabs = vec![(f_full, i_full)];
        let (rounds_f, r_f) =
            prove_rounds_ref(&mut f_tabs, g.ell_fxh + g.ell_fy, LABEL_F, tr);
        let f_val = f_tabs[0].0[0];
        tr.absorb_ext(f_val);

        let (r_fy, r_fx) = frame_point(g, sigma, &r_f);
        let fw = FrameWeights { eqy: eq_table_ext(&r_fy), eqx: eq_table_ext(&r_fx) };
        let (rho_lo, rho_hi) = rho.split_at(MCU_LO_BITS);
        let q_tabs = mcu_tap_tables(op, g, rho_lo, &r_fy, &fw, l, 1);
        let p_tabs: [Vec<Fq4>; 3] = std::array::from_fn(|u| mcu_index_table(g, rho_hi, u));
        let mut m_tabs: Vec<(Vec<Fq4>, Vec<Fq4>)> = p_tabs.into_iter().zip(q_tabs).collect();
        let (rounds_m, _) = prove_rounds_ref(&mut m_tabs, g.ell_m, LABEL_M, tr);
        ScqProof { q_val, a_val, f_val, rounds_s, rounds_f, rounds_m }
    }

    #[test]
    fn scq_active_fused_matches_padded_reference_random_and_worst_case() {
        use crate::field::P;
        use crate::xof::Shake256;

        let mut d = DevDescriptor {
            cfa: Cfa::Rggb,
            bits: 14,
            black: [512, 513, 512, 511],
            white: 16_383,
            wb_gains: [525, 256, 256, 397],
            wb_shift: 8,
            color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
            matrix_shift: 10,
            kernel_shift: DEFAULT_KERNEL_SHIFT,
            crop: None,
            redactions: vec![
                RedactionBox { x: 0, y: 0, width: 16, height: 16, fill: [12, 34, 56] },
                RedactionBox { x: 10, y: 12, width: 20, height: 18, fill: [0, 0, 0] },
            ],
            tone: ToneParams {
                exposure_ev_hundredths: 0,
                curve: vec![
                    TonePoint { x: 0, y: 0 },
                    TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
                ],
            },
            output_bits: 8,
        };

        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let mut xof = Shake256::new();
        xof.absorb(b"scq-active-fused-diff");

        // Cover `ell_fxh == 0` (`w0h == 1`), `ell_fxh == 1` (`w0h == 2`), small odd `w0h == 3`,
        // larger odd `w0h == 55` with non-power-of-two `frame_h = 70` and `nmcu = 18`, plus `ell_m == 0`.
        let cases = [
            (16usize, 16usize, 16usize, 2usize, None),
            (32, 20, 16, 3, Some((0usize, 2usize, 32usize, 16usize))),
            (64, 36, 32, 4, Some((0, 4, 64, 32))),
            (48, 36, 32, 3, Some((0, 4, 48, 32))),
            (110, 70, 32, 9, Some((2, 4, 96, 48))),
        ];

        for (case_idx, &(w, h, m, r, crop)) in cases.iter().enumerate() {
            d.crop = crop.map(|(x, y, width, height)| CropRect { x, y, width, height });
            let params =
                Params { kappa: 1, kappa2: 1, m, r, seed_a: 0, seed_b: 0, beta_sq: 0, linf_cap: 0 };
            let op = DevelopOp::new(&d, w, h, &params).unwrap();
            let ell_v = bits(RING_D * m * r);
            let ell_w = bits(op.output_len());
            let g = ScqGeom::new(&op, ell_v, ell_w).unwrap();
            let snap_len = (m * r) << (PAIR_BITS - g.a);

            let sigma: Vec<Fq4> = (0..ell_v)
                .map(|i| if (case_idx + i) % 5 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let rho: Vec<Fq4> = (0..ell_w)
                .map(|i| if (case_idx + i) % 6 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let snap: Vec<Fq4> = (0..snap_len)
                .map(|i| match (case_idx + i) % 7 {
                    0 => Fq4::ZERO,
                    1 => top,
                    _ => Fq4::sample_uniform(&mut xof),
                })
                .collect();

            let (want_pf, want_end) = {
                let mut tr = Transcript::new(b"scq-diff-tr");
                let pf = ref_prove_explicit_padded(&op, &g, &rho, &sigma, &snap, &mut tr);
                (pf, tr.challenge_fq4(b"end"))
            };

            for th in [1usize, 3, 16] {
                let mut tr = Transcript::new(b"scq-diff-tr");
                let got_pf = prove(&op, &g, &rho, &sigma, &snap, &mut tr, th);
                assert_eq!(got_pf, want_pf, "case={case_idx} w={w} h={h} th={th}");
                assert_eq!(tr.challenge_fq4(b"end"), want_end, "case={case_idx} th={th} tr");
            }
        }
    }
}
