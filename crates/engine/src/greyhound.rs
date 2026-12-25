//! Square-root amortized polynomial/inner-product opening over R_q = Z_q[X]/(X^64 + 1).
//!
//! A witness `f` of `n = m * r` small-coefficient (8-bit) ring elements is split into `r`
//! chunks `f_0, ..., f_{r-1}` of `m` ring elements each:
//! - Inner commitment: `t_i = A0 * f_i in R_q^kappa` using a shared `kappa x m` public matrix `A0`.
//! - Outer commitment: `u = B * Dig(t_0, ..., t_{r-1}) in R_q^kappa2`, where `Dig` decomposes every
//!   64-bit coefficient into 8 base-256 digits (so `B` also multiplies 8-bit operands).
//!
//! For a tensor-structured linear claim `sum_i bout[i] * <f_i, bin> = y`:
//! - The prover computes `w_i = <f_i, bin>`, derives challenges `c_0, ..., c_{r-1}` from the
//!   certified zero-mean family (`c in {-2, -1, 0, 1, 2}^64`, stride-4 lane `l2^2 <= 63`,
//!   `||c||_1 <= 96`, operator norm `< 27`) via SHAKE256 Fiat--Shamir, and outputs `(t, w, z)`
//!   where `z = sum_i c_i * (f_i - 128 * J)` is computed over the integers in `Z[X]/(X^64 + 1)`
//!   with `J` the all-ones vector (centering pixel coefficients into `[-128, 127]`).
//! - The verifier checks canonicality (`< q`), `B * Dig(t) == u`, recomputes `c`, checks
//!   `||z||_2^2 <= beta_sq` and `||z||_inf <= linf_cap`, checks
//!   `A0 * z == sum_i c_i * (t_i - 128 * A0 * J)`, `<z, bin> == sum_i c_i * (w_i - 128 * <J, bin>)`,
//!   and `sum_i bout[i] * w_i == y` in `O(kappa * m + kappa * r)` ring products.

pub use crate::challenge::{
    lane_honest_bounds, lane_worst_case_bounds, Challenge, CHALLENGE_L1_MAX, CHALLENGE_L2_SQ_MAX,
    CHALLENGE_LANE_L2_SQ_MAX, CHALLENGE_OP_NORM_MAX,
};
use crate::field::{F, P};
use crate::mac16::{RqNtt, RqNttAcc};
use crate::prg::Aes128Key;
use crate::rel::MatrixDomain;
use crate::ring::{reduce_u128, Rq, D};
use crate::xof::Shake256;
use std::thread;

const TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-greyhound-fs-v4";
/// Number of base-256 digits per 64-bit field coefficient.
const DIGITS_PER_COEFF: usize = 8;
/// Pixel centering offset: maps `[0, 255]` into `[-128, 127]`.
const PIXEL_CENTER: i64 = 128;
/// Upper bound on |z_k| for overflow-free lazy u128 ring accumulation:
/// D * (P - 1) * (2^57 - 1) < 2^6 * 2^64 * 2^57 = 2^127 < u128::MAX.
const LAZY_SIGNED_LIMIT: u64 = 1u64 << 57;

/// Public parameters for the two-level commitment and amortized opening.
#[derive(Clone, Debug)]
pub struct Params {
    pub kappa: usize,
    pub kappa2: usize,
    pub m: usize,
    pub r: usize,
    pub seed_a: u64,
    pub seed_b: u64,
    pub beta_sq: u128,
    pub linf_cap: i64,
}

impl Params {
    /// Deterministic worst-case `(beta_sq, linf_cap)` satisfied by every 8-bit witness
    /// (centered to `[-128, 127]`) and every challenge in the certified family
    /// (`||c||_1 <= 96`, `||c||_op < 27`).
    pub fn worst_case_bounds(m: usize, r: usize) -> (u128, i64) {
        lane_worst_case_bounds(m, r, PIXEL_CENTER)
    }

    /// Rigorous honest-response tail bounds `(beta_sq, linf_cap)` for a centered 8-bit witness
    /// `z = sum_i c_i * (f_i - 128*J)` under the certified challenge family, worst-case over all
    /// pixel values in `[0, 255]` (failure `<= 2^-46` per bound, combined `<= 2^-45 < 2^-40`).
    pub fn honest_bounds(m: usize, r: usize) -> (u128, i64) {
        lane_honest_bounds(m, r, PIXEL_CENTER)
    }

    /// Total number of ring elements in the witness (`m * r`).
    pub fn n_ring(&self) -> usize {
        self.m * self.r
    }
}

/// Amortized opening proof `(t, w, z)`.
#[derive(Clone)]
pub struct Proof {
    pub t: Vec<Vec<Rq>>,
    pub w: Vec<Rq>,
    pub z: Vec<[i64; D]>,
}

/// Convert a signed integer polynomial in `Z[X]/(X^D + 1)` to `R_q`.
/// Negative `x` maps to `P - (|x| mod P)`.
#[inline]
pub fn signed_to_rq(poly: &[i64; D]) -> Rq {
    let mut out = [F::ZERO; D];
    for k in 0..D {
        let x = poly[k];
        out[k] = if x >= 0 {
            F::from_u64(x as u64)
        } else {
            let mag = x.unsigned_abs() % P;
            if mag == 0 {
                F::ZERO
            } else {
                F(P - mag)
            }
        };
    }
    Rq(out)
}

/// Compute `(max_abs, l2_sq)` of a signed polynomial vector `z` (using saturating addition).
pub fn z_norms(z: &[[i64; D]]) -> (u64, u128) {
    let mut max_abs = 0u64;
    let mut l2_sq = 0u128;
    for poly in z {
        for &coeff in poly {
            let a = coeff.unsigned_abs();
            if a > max_abs {
                max_abs = a;
            }
            l2_sq = l2_sq.saturating_add((a as u128) * (a as u128));
        }
    }
    (max_abs, l2_sq)
}

/// Lazy-reduction negacyclic multiply-accumulate `acc += a * z` for signed `z` with
/// `max |z_j| < 2^57`. Matches `a.mac_into(&signed_to_rq(z), acc)` exactly.
#[inline]
fn mac_signed_lazy(a: &Rq, z: &[i64; D], acc: &mut [F; D]) {
    let mut pos = [0u128; D];
    let mut neg = [0u128; D];
    for i in 0..D {
        let ai = a.0[i].0 as u128;
        if ai == 0 {
            continue;
        }
        let split = D - i;
        for j in 0..split {
            let zj = z[j];
            if zj > 0 {
                pos[i + j] += ai * (zj as u128);
            } else if zj < 0 {
                neg[i + j] += ai * (zj.unsigned_abs() as u128);
            }
        }
        for j in split..D {
            let zj = z[j];
            if zj > 0 {
                neg[j - split] += ai * (zj as u128);
            } else if zj < 0 {
                pos[j - split] += ai * (zj.unsigned_abs() as u128);
            }
        }
    }
    for k in 0..D {
        let p = reduce_u128(pos[k]);
        let n = reduce_u128(neg[k]);
        acc[k] = acc[k].add(p).sub(n);
    }
}

/// Exact `acc += a * signed_to_rq(z)`, using lazy reduction when `max_abs < 2^57`.
#[inline]
fn mac_signed_rq(a: &Rq, z: &[i64; D], max_abs: u64, acc: &mut [F; D]) {
    if max_abs < LAZY_SIGNED_LIMIT {
        mac_signed_lazy(a, z, acc);
    } else {
        a.mac_into(&signed_to_rq(z), acc);
    }
}

/// Inner commitment for one chunk `f_chunk` of `m` small ring elements: `t_i = A0 * f_i`.
pub fn inner_commit(params: &Params, f_chunk: &[[u8; D]]) -> Vec<Rq> {
    let key_a = Aes128Key::from_seed(params.seed_a);
    inner_commit_with_key(params.kappa, params.m, &key_a, f_chunk)
}

fn inner_commit_with_key(
    kappa: usize,
    m: usize,
    key_a: &Aes128Key,
    f_chunk: &[[u8; D]],
) -> Vec<Rq> {
    assert_eq!(f_chunk.len(), m, "inner_commit chunk length must equal params.m");
    let mut acc = vec![[F::ZERO; D]; kappa];
    let mut block = [0u64; D];
    for (col, elem) in f_chunk.iter().enumerate() {
        for k in 0..D {
            block[k] = elem[k] as u64;
        }
        for row in 0..kappa {
            key_a.expand_ring_elt(row, col).mac_small(&block, &mut acc[row]);
        }
    }
    acc.into_iter().map(Rq).collect()
}

/// Fold one chunk's inner commitment `t_i` (length `kappa`) into an outer accumulator `u_acc`.
/// Column index in `B` is `(chunk_idx * kappa + j) * 8 + digit`.
fn outer_commit_chunk_with_key(
    kappa: usize,
    kappa2: usize,
    key_b: &Aes128Key,
    chunk_idx: usize,
    t_i: &[Rq],
    u_acc: &mut [[F; D]],
) {
    assert_eq!(t_i.len(), kappa);
    let mut digit_block = [0u64; D];
    for (j, tj) in t_i.iter().enumerate() {
        let col_base = (chunk_idx * kappa + j) * DIGITS_PER_COEFF;
        for d in 0..DIGITS_PER_COEFF {
            let shift = 8 * d;
            for k in 0..D {
                digit_block[k] = (tj.0[k].0 >> shift) & 0xff;
            }
            let col = col_base + d;
            for row in 0..kappa2 {
                key_b
                    .expand_ring_elt(row, col)
                    .mac_small(&digit_block, &mut u_acc[row]);
            }
        }
    }
}

/// Outer commitment `u = B * Dig(t_0, ..., t_{r-1}) in R_q^kappa2`.
/// Each 64-bit coefficient is decomposed into 8 base-256 digits and multiplied by `B`
/// with the narrow-operand `mac_small` kernel.
pub fn outer_commit(params: &Params, t: &[Vec<Rq>]) -> Vec<Rq> {
    assert_eq!(t.len(), params.r, "outer_commit expects params.r inner commitments");
    let key_b = Aes128Key::from_seed(params.seed_b);
    let mut acc = vec![[F::ZERO; D]; params.kappa2];
    for (i, t_i) in t.iter().enumerate() {
        outer_commit_chunk_with_key(params.kappa, params.kappa2, &key_b, i, t_i, &mut acc);
    }
    acc.into_iter().map(Rq).collect()
}

/// Parallel outer commitment `u = B * Dig(t_0, ..., t_{r-1})` using `std::thread::scope`.
/// Produces bit-identical output to `outer_commit`.
pub(crate) fn outer_commit_par(params: &Params, t: &[Vec<Rq>], threads: usize) -> Vec<Rq> {
    assert_eq!(t.len(), params.r, "outer_commit_par expects params.r inner commitments");
    if params.r == 0 {
        return vec![Rq::zero(); params.kappa2];
    }
    let threads = threads.max(1).min(params.r);
    outer_commit_crt2_par(params, t, threads)
}

/// Outer commitment `u = B * Dig(t)` with the 2-prime CRT-NTT kernel (all 8 base-256 digits of
/// an inner row per kernel call), parallel over chunks; equal to [`outer_commit`].
fn outer_commit_crt2_par(params: &Params, t: &[Vec<Rq>], threads: usize) -> Vec<Rq> {
    use crate::mac16::crt2::{Crt2Acc, Crt2BlockA, Crt2Z};
    use crate::signer::{fold_inner_into_outer_crt2, DIGITS_PER_COEFF};
    let (kappa, kappa2) = (params.kappa, params.kappa2);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let parts = crate::pool::par_map_range(threads, params.r, |lo, hi| {
        let mut outer = vec![[F::ZERO; D]; kappa2];
        let mut outer_acc = Crt2Acc::new(kappa2);
        let mut b_blk = Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
        let mut z = Crt2Z::new(DIGITS_PER_COEFF);
        let mut since_flush = 0usize;
        let mut inner = vec![[F::ZERO; D]; kappa];
        for (i, t_i) in t.iter().enumerate().take(hi).skip(lo) {
            assert_eq!(t_i.len(), kappa);
            for (dst, src) in inner.iter_mut().zip(t_i) {
                *dst = src.0;
            }
            fold_inner_into_outer_crt2(
                &key_b,
                kappa,
                kappa2,
                i,
                &inner,
                &mut b_blk,
                &mut z,
                &mut outer_acc,
                &mut outer,
                &mut since_flush,
            );
        }
        if since_flush > 0 {
            outer_acc.flush_into(&mut outer);
        }
        outer
    });
    let mut u_acc = vec![[F::ZERO; D]; kappa2];
    for part in &parts {
        add_acc(&mut u_acc, part);
    }
    u_acc.into_iter().map(Rq).collect()
}

/// Outer commitment `u = B * Dig_u8(t)` for a public matrix `B` sampled directly in the
/// evaluation (`RqNtt`) domain (`Aes128Key::from_seed_ntt(params.seed_b)`).
fn outer_commit_ntt_par(params: &Params, t: &[Vec<Rq>], threads: usize) -> Vec<Rq> {
    assert_eq!(t.len(), params.r, "outer_commit_ntt_par expects params.r inner commitments");
    let (kappa, kappa2) = (params.kappa, params.kappa2);
    if params.r == 0 || kappa2 == 0 {
        return vec![Rq::zero(); kappa2];
    }
    let key_b = Aes128Key::from_seed_ntt(params.seed_b);
    let key_ref = &key_b;
    let workers = threads.max(1).min(params.r);
    let eval_range = |lo: usize, hi: usize| -> Vec<RqNtt> {
        let mut accs = vec![RqNttAcc::new(); kappa2];
        let mut digit_bytes = [0u8; D];
        for (i, t_i) in t.iter().enumerate().take(hi).skip(lo) {
            assert_eq!(t_i.len(), kappa);
            for (j, tj) in t_i.iter().enumerate() {
                let col_base = (i * kappa + j) * DIGITS_PER_COEFF;
                for d in 0..DIGITS_PER_COEFF {
                    let shift = 8 * d;
                    for k in 0..D {
                        digit_bytes[k] = ((tj.0[k].0 >> shift) & 0xff) as u8;
                    }
                    let d_ntt = RqNtt::forward_u8(&digit_bytes);
                    let col = col_base + d;
                    for (row, acc) in accs.iter_mut().enumerate() {
                        acc.mac(&key_ref.expand_rq_ntt(row, col), &d_ntt);
                    }
                }
            }
        }
        accs.iter().map(RqNttAcc::finish_ntt).collect()
    };
    if workers <= 1 {
        return eval_range(0, params.r).into_iter().map(|v| v.inverse()).collect();
    }
    let parts = crate::pool::par_map_range(workers, params.r, eval_range);
    let mut out = Vec::with_capacity(kappa2);
    for row in 0..kappa2 {
        let mut sum = [F::ZERO; D];
        for part in &parts {
            for k in 0..D {
                sum[k] = sum[k].add(part[row].0[k]);
            }
        }
        out.push(RqNtt(sum).inverse());
    }
    out
}

/// Two-level commitment `(u, t)` over an 8-bit witness `f` of `m * r` ring elements where both
/// `A` (`params.seed_a`) and `B` (`params.seed_b`) are sampled directly in the `RqNtt` domain.
pub fn commit_ntt_with_threads(
    params: &Params,
    f: &[[u8; D]],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>) {
    const COL_BLOCK: usize = 64;
    let (m, r, kappa, kappa2) = (params.m, params.r, params.kappa, params.kappa2);
    assert_eq!(f.len(), m * r, "witness length must equal m * r");
    if r == 0 {
        return (vec![Rq::zero(); kappa2], Vec::new());
    }
    let workers = threads.max(1);
    let key_a = Aes128Key::from_seed_ntt(params.seed_a);
    let mut accs = vec![RqNttAcc::new(); r * kappa];
    let col_block = COL_BLOCK.min(m.max(1));
    let mut a_tile = vec![RqNtt::zero(); kappa * col_block];
    let mut c0 = 0usize;
    while c0 < m {
        let n_cols = col_block.min(m - c0);
        let tile_total = kappa * n_cols;
        let a_slice = &mut a_tile[..tile_total];
        let exp_workers = workers.min(tile_total.max(1));
        if exp_workers <= 1 || tile_total < 128 {
            for row in 0..kappa {
                let dst = &mut a_slice[row * n_cols..(row + 1) * n_cols];
                for (off, slot) in dst.iter_mut().enumerate() {
                    *slot = key_a.expand_rq_ntt(row, c0 + off);
                }
            }
        } else {
            let chunk = crate::pool::split_len(tile_total, exp_workers);
            crate::pool::par_chunks_mut(exp_workers, a_slice, chunk, |idx, dst| {
                let lo = idx * chunk;
                for (off, slot) in dst.iter_mut().enumerate() {
                    let flat = lo + off;
                    let row = flat / n_cols;
                    let col_off = flat % n_cols;
                    *slot = key_a.expand_rq_ntt(row, c0 + col_off);
                }
            });
        }
        let a_ref: &[RqNtt] = &a_tile[..tile_total];
        let chunk_workers = workers.min(r);
        let chunks_per = crate::pool::split_len(r, chunk_workers);
        crate::pool::par_chunks_mut(chunk_workers, &mut accs, chunks_per * kappa, |w, sub| {
            let chunk_lo = w * chunks_per;
            let mut f_ntt = vec![RqNtt::zero(); n_cols];
            for (ci, acc_chunk) in sub.chunks_exact_mut(kappa).enumerate() {
                let i = chunk_lo + ci;
                let f_base = i * m + c0;
                for off in 0..n_cols {
                    f_ntt[off] = RqNtt::forward_u8(&f[f_base + off]);
                }
                for (row, acc) in acc_chunk.iter_mut().enumerate() {
                    acc.mac_slice(&a_ref[row * n_cols..(row + 1) * n_cols], &f_ntt);
                }
            }
        });
        c0 += n_cols;
    }
    let t: Vec<Vec<Rq>> = accs
        .chunks_exact(kappa)
        .map(|chunk| chunk.iter().map(RqNttAcc::finish_rq).collect())
        .collect();
    let u = outer_commit_ntt_par(params, &t, workers);
    (u, t)
}

fn add_acc(dst: &mut [[F; D]], src: &[[F; D]]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        for k in 0..D {
            d[k] = d[k].add(s[k]);
        }
    }
}

fn add_poly(dst: &mut [F; D], src: &[F; D]) {
    for k in 0..D {
        dst[k] = dst[k].add(src[k]);
    }
}

fn default_threads() -> usize {
    std::env::var("GH_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

/// Two-level commitment `(u, t)` over a witness `f` of `m * r` small ring elements,
/// parallelized over chunks with `std::thread::scope`.
pub fn commit(params: &Params, f: &[[u8; D]]) -> (Vec<Rq>, Vec<Vec<Rq>>) {
    commit_with_threads(params, f, default_threads())
}

/// Two-level commitment `(u, t)` using at most `threads` worker threads.
pub fn commit_with_threads(
    params: &Params,
    f: &[[u8; D]],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>) {
    assert_eq!(f.len(), params.m * params.r, "witness length must equal m * r");
    if params.r == 0 {
        return (vec![Rq::zero(); params.kappa2], Vec::new());
    }

    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let threads = threads.max(1).min(params.r);
    let chunk_per_thread = crate::pool::split_len(params.r, threads);
    let mut t: Vec<Vec<Rq>> = vec![Vec::new(); params.r];
    let mut u_acc = vec![[F::ZERO; D]; params.kappa2];

    let items: Vec<&mut [Vec<Rq>]> = t.chunks_mut(chunk_per_thread).collect();
    let partials = crate::pool::par_map_items(threads, items, |idx, t_slice| {
        let lo = idx * chunk_per_thread;
        let mut local_u = vec![[F::ZERO; D]; params.kappa2];
        for (offset, slot) in t_slice.iter_mut().enumerate() {
            let i = lo + offset;
            let f_i = &f[i * params.m..(i + 1) * params.m];
            let t_i = inner_commit_with_key(params.kappa, params.m, &key_a, f_i);
            outer_commit_chunk_with_key(
                params.kappa,
                params.kappa2,
                &key_b,
                i,
                &t_i,
                &mut local_u,
            );
            *slot = t_i;
        }
        local_u
    });
    for part in partials {
        add_acc(&mut u_acc, &part);
    }

    let u = u_acc.into_iter().map(Rq).collect();
    (u, t)
}

/// Two-level commitment `(u, t)` of a byte witness under matrices sampled directly in the
/// evaluation domain (`A = from_seed_ntt(seed_a)`, `B = from_seed_ntt(seed_b)`), with the inner
/// commitments by the CRT kernel of [`inner_commits_crt2_with_domain`] and the parallel outer
/// commitment.
pub fn commit_u8_crt2_ntt(params: &Params, f: &[[u8; D]], threads: usize) -> (Vec<Rq>, Vec<Vec<Rq>>) {
    let sp_in = crate::vtime::span("crt2_inner");
    let t = inner_commits_crt2_with_domain(params, MatrixDomain::Ntt, f, threads);
    sp_in.stop();
    let _sp_out = crate::vtime::span("crt2_outer");
    let u = outer_commit_ntt_par(params, &t, threads);
    (u, t)
}

/// Outer commitment `u = B * Dig_u8(t)` with `B` sampled in the evaluation domain.
pub fn outer_commit_ntt_threads(params: &Params, t: &[Vec<Rq>], threads: usize) -> Vec<Rq> {
    let _sp = crate::vtime::span("crt2_outer");
    outer_commit_ntt_par(params, t, threads)
}

/// [`inner_commits_crt2`] for the camera matrix `A_0` (coefficient-domain sampling).
pub fn inner_commits_crt2(params: &Params, f: &[[u8; D]], threads: usize) -> Vec<Vec<Rq>> {
    let _sp = crate::vtime::span("crt2_inner");
    inner_commits_crt2_with_domain(params, MatrixDomain::Coeff, f, threads)
}

/// Optional AArch64 2-lane NEON `RqNtt` forward/inverse/scale kernel flag.
pub const A64_K_RQ_NTT: u8 = 1 << 0;
/// Optional AArch64 single-panel 512-column-flush CRT2 byte commitment kernel flag.
pub const A64_K_BYTE_PANEL: u8 = 1 << 1;
/// Optional AArch64 4-chunk NEON CRT2 bit-plane commitment kernel flag.
pub const A64_K_BITS_NEON: u8 = 1 << 2;
/// Optional AArch64 NEON bit-plane transpose kernel flag (`rangeproof` and `hop2`).
pub const A64_K_TRANSPOSE: u8 = 1 << 3;
/// Mask enabling all optional AArch64 commitment kernels.
pub const A64_K_ALL: u8 = A64_K_RQ_NTT | A64_K_BYTE_PANEL | A64_K_BITS_NEON | A64_K_TRANSPOSE;

static A64_COMMIT_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0xFF);

/// Parse a comma- or `+`-separated AArch64 commitment kernel selector string (`none`/`old`,
/// `rq_ntt`, `byte_panel`, `bits_neon`, `transpose`, `all`). Unknown tokens are ignored.
pub fn parse_a64_commit_kernels(spec: &str) -> u8 {
    let mut mask = 0u8;
    for raw in spec.split([',', '+']) {
        match raw.trim() {
            "" | "0" | "none" | "old" => {}
            "rq_ntt" => mask |= A64_K_RQ_NTT,
            "byte_panel" => mask |= A64_K_BYTE_PANEL,
            "bits_neon" => mask |= A64_K_BITS_NEON,
            "transpose" => mask |= A64_K_TRANSPOSE,
            "all" | "1" => mask |= A64_K_ALL,
            _ => {}
        }
    }
    mask
}

/// Default AArch64 kernel set when `ZKD_A64_COMMIT_KERNELS` is unset. On cores with a slow 64-bit
/// multiplier (the `zkd_slow_mul64` targets) the byte-commitment panel, windowed NEON bit-plane
/// panel, and NEON bit transposes are enabled by default; other AArch64 targets keep the baseline
/// paths unless selected explicitly.
#[cfg(zkd_slow_mul64)]
const A64_DEFAULT_MASK: u8 = A64_K_BYTE_PANEL | A64_K_BITS_NEON | A64_K_TRANSPOSE;
#[cfg(not(zkd_slow_mul64))]
const A64_DEFAULT_MASK: u8 = 0;

/// Active mask of optional AArch64 commitment kernels: `A64_DEFAULT_MASK` unless
/// `ZKD_A64_COMMIT_KERNELS` or [`set_a64_commit_kernels_mask`] selects the kernels.
#[inline]
pub fn a64_commit_kernels_mask() -> u8 {
    use std::sync::atomic::Ordering;
    let cur = A64_COMMIT_MASK.load(Ordering::Relaxed);
    if cur != 0xFF {
        return cur;
    }
    let init = std::env::var("ZKD_A64_COMMIT_KERNELS")
        .ok()
        .map_or(A64_DEFAULT_MASK, |v| parse_a64_commit_kernels(&v));
    match A64_COMMIT_MASK.compare_exchange(0xFF, init, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => init,
        Err(actual) => actual,
    }
}

/// Override the active AArch64 commitment kernel mask in the current process (used by
/// `kernel_bench` to compare individual kernels against the default baseline on the same data).
pub fn set_a64_commit_kernels_mask(mask: u8) {
    A64_COMMIT_MASK.store(mask & A64_K_ALL, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
pub(crate) fn a64_commit_kernel_on(bit: u8) -> bool {
    (a64_commit_kernels_mask() & bit) != 0
}

#[inline]
fn record_crt2_timings(tm: crate::mac16::crt2::Crt2KernelTimings) {
    crate::vtime::add("crt2_a_exp", tm.a_exp_s);
    crate::vtime::add("crt2_work", tm.work_s);
    crate::vtime::add("crt2_z_fwd", tm.z_fwd_s);
    crate::vtime::add("crt2_mac", tm.mac_s);
    crate::vtime::add("crt2_flush", tm.flush_s);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn record_bits_timings(tm: crate::mac16::crt2::Crt2KernelTimings) {
    crate::vtime::add("bits_a_exp", tm.a_exp_s);
    crate::vtime::add("bits_work", tm.work_s);
    crate::vtime::add("bits_z_fwd", tm.z_fwd_s);
    crate::vtime::add("bits_mac", tm.mac_s);
    crate::vtime::add("bits_flush", tm.flush_s);
}

/// Inner commitments `t_i = A f_i` of every chunk for `A` sampled in `domain` (identical to the
/// `t` of [`commit_with_threads`] for `MatrixDomain::Coeff`, of [`commit_ntt_with_threads`] for
/// `MatrixDomain::Ntt`). Columns of `A` are expanded once into 2-prime CRT-NTT panels and shared
/// across chunks, flushing exact integer sums modulo `q` once every `CRT2_FLUSH_COLS = 512` columns.
pub fn inner_commits_crt2_with_domain(
    params: &Params,
    domain: MatrixDomain,
    f: &[[u8; D]],
    threads: usize,
) -> Vec<Vec<Rq>> {
    let (m, r, kappa) = (params.m, params.r, params.kappa);
    assert_eq!(f.len(), m * r, "witness length must equal m * r");
    if r == 0 || m == 0 {
        return vec![vec![Rq::zero(); kappa]; r];
    }
    let threads = threads.max(1);
    let timing = crate::vtime::enabled();
    let key_a = domain.key_from_seed(params.seed_a);
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::mac16::crt2::avx512::enabled() {
        let key_ref = &key_a;
        let (out, tm) = crate::mac16::crt2::avx512::inner_u8_commits(
            kappa,
            m,
            r,
            |row, col| domain.expand_rq(key_ref, row, col),
            f,
            threads,
            timing,
        );
        if timing {
            record_crt2_timings(tm);
        }
        return out;
    }

    #[cfg(target_arch = "x86_64")]
    if crate::mac16::crt2::avx2::enabled() {
        let key_ref = &key_a;
        let (out, tm) = crate::mac16::crt2::avx2::inner_u8_commits(
            kappa,
            m,
            r,
            |row, col| domain.expand_rq(key_ref, row, col),
            f,
            threads,
            timing,
        );
        if timing {
            record_crt2_timings(tm);
        }
        return out;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if a64_commit_kernel_on(A64_K_BYTE_PANEL) && !crate::mac16::crt2::in_order_arm_core() {
            inner_commits_crt2_panel_portable(params, domain, &key_a, f, threads, timing)
        } else {
            inner_commits_crt2_per_block(params, domain, f, threads, timing)
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    inner_commits_crt2_panel_portable(params, domain, &key_a, f, threads, timing)
}

/// L2-resident single-panel (`COL_BLOCK = 64`) byte commitment path using `set_disjoint_2cols`
/// and persistent per-chunk `Crt2Acc` accumulators flushed once every `CRT2_FLUSH_COLS = 512`
/// columns (`8x` fewer inverse NTTs and Garner CRTs than per-block flushing, while keeping the
/// `<= 655 KiB` matrix panel inside a 1 MiB private L2 cache).
fn inner_commits_crt2_panel_portable(
    params: &Params,
    domain: MatrixDomain,
    key_a: &Aes128Key,
    f: &[[u8; D]],
    threads: usize,
    timing: bool,
) -> Vec<Vec<Rq>> {
    use crate::clock::Instant;
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2BlockA,
        Crt2KernelTimings, Crt2Z, SharedCrt2BlockA, CRT2_FLUSH_COLS,
    };
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};

    const COL_BLOCK: usize = 64;
    thread_local! {
        static U8_ZBUF: RefCell<Option<Crt2Z>> = const { RefCell::new(None) };
    }

    let (m, r, kappa) = (params.m, params.r, params.kappa);
    let col_block = COL_BLOCK.min(m);
    let kp = kappa.next_multiple_of(4);
    let a_blk = SharedCrt2BlockA::new(kp, col_block);
    let mut accs: Vec<Crt2Acc> = (0..r).map(|_| Crt2Acc::new(kp)).collect();
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kp]; r];
    let group = (r / (4 * threads)).max(1);
    let n_chunk_tasks = r.div_ceil(group).max(1);
    let eff_workers = threads.min(n_chunk_tasks) as f64;
    let mut tm = Crt2KernelTimings::default();
    let z_ns_sum = AtomicU64::new(0);
    let mac_ns_sum = AtomicU64::new(0);
    let flush_ns_sum = AtomicU64::new(0);

    let mut since_flush = 0usize;
    let mut c0 = 0usize;
    while c0 < m {
        let n_cols = col_block.min(m - c0);
        let t_exp = timing.then(Instant::now);
        let a_ref = &a_blk;
        crate::pool::par_map(threads, n_cols.div_ceil(2), |pair| {
            let col_rel = 2 * pair;
            for row in 0..kappa {
                let a0 = domain.expand_rq(key_a, row, c0 + col_rel);
                if col_rel + 1 < n_cols {
                    let a1 = domain.expand_rq(key_a, row, c0 + col_rel + 1);
                    // SAFETY: `(col_rel, col_rel + 1)` belongs exclusively to `pair`.
                    unsafe { a_ref.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                } else {
                    // SAFETY: `col_rel` belongs exclusively to `pair`.
                    unsafe { a_ref.set_disjoint_col(row, col_rel, &a0) };
                }
            }
        });
        if let Some(t0) = t_exp {
            tm.a_exp_s += t0.elapsed().as_secs_f64();
        }

        // SAFETY: all writers completed before `par_map` returned.
        let a_ro: &Crt2BlockA = unsafe { a_blk.as_ref_ro() };
        let flush = since_flush + n_cols >= CRT2_FLUSH_COLS || c0 + n_cols == m;
        let z_ns_ref = &z_ns_sum;
        let mac_ns_ref = &mac_ns_sum;
        let flush_ns_ref = &flush_ns_sum;

        let t_work = timing.then(Instant::now);
        let items: Vec<(&mut [Crt2Acc], &mut [Vec<[F; D]>])> =
            accs.chunks_mut(group).zip(t_acc.chunks_mut(group)).collect();
        crate::pool::par_for_each(threads, items, |task, (acc_grp, t_grp)| {
            let mut local_z_ns = 0u64;
            let mut local_mac_ns = 0u64;
            let mut local_flush_ns = 0u64;
            U8_ZBUF.with(|cell| {
                let mut slot = cell.borrow_mut();
                let z = slot.get_or_insert_with(|| Crt2Z::new(COL_BLOCK));
                for (ci, (acc_i, t_i)) in acc_grp.iter_mut().zip(t_grp.iter_mut()).enumerate() {
                    let i = task * group + ci;
                    let px = |j: usize| &f[i * m + c0 + j][..];
                    let tz = timing.then(Instant::now);
                    let quads = n_cols / 4;
                    for q in 0..quads {
                        let j = 4 * q;
                        forward_4x_u8_into_crt2(px(j), px(j + 1), px(j + 2), px(j + 3), z, j);
                    }
                    for j in 4 * quads..n_cols {
                        forward_u8_into_crt2(px(j), z, j);
                    }
                    if let Some(t0) = tz {
                        local_z_ns += t0.elapsed().as_nanos() as u64;
                    }
                    let tm_t = timing.then(Instant::now);
                    mac_block_crt2_acc(a_ro, z, n_cols, acc_i);
                    if let Some(t0) = tm_t {
                        local_mac_ns += t0.elapsed().as_nanos() as u64;
                    }
                    if flush {
                        let tf = timing.then(Instant::now);
                        acc_i.flush_into(t_i);
                        if let Some(t0) = tf {
                            local_flush_ns += t0.elapsed().as_nanos() as u64;
                        }
                    }
                }
            });
            if timing {
                z_ns_ref.fetch_add(local_z_ns, Ordering::Relaxed);
                mac_ns_ref.fetch_add(local_mac_ns, Ordering::Relaxed);
                flush_ns_ref.fetch_add(local_flush_ns, Ordering::Relaxed);
            }
        });
        if let Some(t0) = t_work {
            tm.work_s += t0.elapsed().as_secs_f64();
        }
        since_flush = if flush { 0 } else { since_flush + n_cols };
        c0 += n_cols;
    }

    if timing {
        tm.z_fwd_s = (z_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_workers;
        tm.mac_s = (mac_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_workers;
        tm.flush_s = (flush_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_workers;
        record_crt2_timings(tm);
    }

    t_acc
        .into_iter()
        .map(|mut t_i| {
            t_i.truncate(kappa);
            t_i.into_iter().map(Rq).collect()
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn inner_commits_crt2_per_block(
    params: &Params,
    domain: MatrixDomain,
    f: &[[u8; D]],
    threads: usize,
    timing: bool,
) -> Vec<Vec<Rq>> {
    use crate::clock::Instant;
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2BlockA,
        Crt2Z, SharedCrt2BlockA,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
    const COL_BLOCK: usize = 64;
    let (m, r, kappa) = (params.m, params.r, params.kappa);
    let col_block = COL_BLOCK.min(m);
    let key_a = domain.key_from_seed(params.seed_a);
    // Rows beyond `kappa` up to a multiple of 4 stay zero, so every row runs in a vector panel
    // (a ragged tail of 1 to 3 rows would take the scalar path); their outputs are dropped.
    let kp = kappa.next_multiple_of(4);
    let a_blk = SharedCrt2BlockA::new(kp, col_block);
    let mut acc = vec![[F::ZERO; D]; r * kappa];
    let group = (r / (4 * threads)).max(1);
    let n_chunk_tasks = r.div_ceil(group).max(1);
    let eff_workers = threads.min(n_chunk_tasks) as f64;
    let mut a_exp_s = 0.0f64;
    let mut work_s = 0.0f64;
    let z_ns_sum = AtomicU64::new(0);
    let mac_ns_sum = AtomicU64::new(0);
    let flush_ns_sum = AtomicU64::new(0);
    let mut c0 = 0;
    while c0 < m {
        let n_cols = col_block.min(m - c0);
        let t_exp = timing.then(Instant::now);
        crate::pool::broadcast(threads, |tid, nw| {
            let lo = tid * n_cols / nw;
            let hi = (tid + 1) * n_cols / nw;
            for c in lo..hi {
                for row in 0..kappa {
                    let a = domain.expand_rq(&key_a, row, c0 + c);
                    // SAFETY: column `c` belongs to this worker only, and no reader runs until
                    // `broadcast` returns.
                    unsafe { a_blk.set_disjoint_col(row, c, &a) };
                }
            }
        });
        if let Some(t0) = t_exp {
            a_exp_s += t0.elapsed().as_secs_f64();
        }
        // SAFETY: every writer finished inside the `broadcast` call above.
        let a_ro: &Crt2BlockA = unsafe { a_blk.as_ref_ro() };
        let t_work = timing.then(Instant::now);
        let z_ns_ref = &z_ns_sum;
        let mac_ns_ref = &mac_ns_sum;
        let flush_ns_ref = &flush_ns_sum;
        crate::pool::par_chunks_mut(threads, &mut acc, group * kappa, |task, sub| {
            let mut z = Crt2Z::new(col_block);
            let mut tmp = Crt2Acc::new(kp);
            let mut wide = vec![[F::ZERO; D]; kp];
            let mut local_z_ns = 0u64;
            let mut local_mac_ns = 0u64;
            let mut local_flush_ns = 0u64;
            for (ci, t_i) in sub.chunks_exact_mut(kappa).enumerate() {
                let i = task * group + ci;
                let px = |j: usize| &f[i * m + c0 + j][..];
                let tz = timing.then(Instant::now);
                let quads = n_cols / 4;
                for q in 0..quads {
                    let j = 4 * q;
                    forward_4x_u8_into_crt2(px(j), px(j + 1), px(j + 2), px(j + 3), &mut z, j);
                }
                for j in 4 * quads..n_cols {
                    forward_u8_into_crt2(px(j), &mut z, j);
                }
                if let Some(t0) = tz {
                    local_z_ns += t0.elapsed().as_nanos() as u64;
                }
                let tm = timing.then(Instant::now);
                mac_block_crt2_acc(a_ro, &z, n_cols, &mut tmp);
                if let Some(t0) = tm {
                    local_mac_ns += t0.elapsed().as_nanos() as u64;
                }
                let tf = timing.then(Instant::now);
                if kp == kappa {
                    tmp.flush_into(t_i);
                } else {
                    wide.iter_mut().for_each(|w| *w = [F::ZERO; D]);
                    tmp.flush_into(&mut wide);
                    for (dst, src) in t_i.iter_mut().zip(&wide) {
                        for (d, s) in dst.iter_mut().zip(src) {
                            *d = d.add(*s);
                        }
                    }
                }
                if let Some(t0) = tf {
                    local_flush_ns += t0.elapsed().as_nanos() as u64;
                }
            }
            if timing {
                z_ns_ref.fetch_add(local_z_ns, Ordering::Relaxed);
                mac_ns_ref.fetch_add(local_mac_ns, Ordering::Relaxed);
                flush_ns_ref.fetch_add(local_flush_ns, Ordering::Relaxed);
            }
        });
        if let Some(t0) = t_work {
            work_s += t0.elapsed().as_secs_f64();
        }
        c0 += n_cols;
    }
    if timing {
        crate::vtime::add("crt2_a_exp", a_exp_s);
        crate::vtime::add("crt2_work", work_s);
        crate::vtime::add(
            "crt2_z_fwd",
            (z_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_workers,
        );
        crate::vtime::add(
            "crt2_mac",
            (mac_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_workers,
        );
        crate::vtime::add(
            "crt2_flush",
            (flush_ns_sum.load(Ordering::Relaxed) as f64 * 1e-9) / eff_workers,
        );
    }
    acc.chunks_exact(kappa)
        .map(|t_i| t_i.iter().map(|&c| Rq(c)).collect())
        .collect()
}

/// Pack a 64-coefficient binary polynomial (`coeff in {0, 1}`) into a `u64` bitmask.
/// Panics if any coefficient exceeds `1`.
#[inline]
fn pack_binary_poly(poly: &[u8; D]) -> u64 {
    let mut mask = 0u64;
    let mut bad = 0u8;
    for k in 0..D {
        let b = poly[k];
        bad |= b & !1u8;
        mask |= ((b & 1) as u64) << k;
    }
    assert_eq!(bad, 0, "commit_bits_with_threads requires binary coefficients in {{0, 1}}");
    mask
}

/// Static 4-bit nibble window schedule covering all 64 coefficients, pairing each bit shift
/// with its negacyclic table offset `D - shift`.
const NIBBLE_WINDOWS: [(u32, usize); 16] = [
    (0, 64),
    (4, 60),
    (8, 56),
    (12, 52),
    (16, 48),
    (20, 44),
    (24, 40),
    (28, 36),
    (32, 32),
    (36, 28),
    (40, 24),
    (44, 20),
    (48, 16),
    (52, 12),
    (56, 8),
    (60, 4),
];

/// Precompute the 4-bit Four Russians negacyclic lookup tables `(t_lo, t_hi)` for one ring
/// element `a` (`t_lo[v][0..2*D]` and `t_hi[v][0..2*D]` store the low/high 32-bit limbs of
/// `[-T_v, +T_v]` where `T_v(X) = a(X) * sum_{s=0}^3 bit_s(v) * X^s mod (X^D + 1)`).
/// Storing 16 entries as `u32` limbs keeps the total table footprint at 16 KiB (L1-resident
/// even under 2-way SMT).
#[inline]
pub(crate) fn build_nibble_tables(
    a: &Rq,
    t_lo: &mut [[u32; 2 * D]; 16],
    t_hi: &mut [[u32; 2 * D]; 16],
) {
    let mut a_rot = [[F::ZERO; D]; 4];
    a_rot[0] = a.0;
    for s in 1..4 {
        for k in 0..s {
            let v = a.0[D + k - s].0;
            a_rot[s][k] = if v == 0 { F::ZERO } else { F(P - v) };
        }
        for k in s..D {
            a_rot[s][k] = a.0[k - s];
        }
    }

    let mut tv = [[F::ZERO; D]; 16];
    for v in 1..16usize {
        let s = v.trailing_zeros() as usize;
        let prev = v ^ (1usize << s);
        for k in 0..D {
            tv[v][k] = tv[prev][k].add(a_rot[s][k]);
        }
        for k in 0..D {
            let pos = tv[v][k].0;
            let neg = if pos == 0 { 0 } else { P - pos };
            t_lo[v][k] = neg as u32;
            t_hi[v][k] = (neg >> 32) as u32;
            t_lo[v][D + k] = pos as u32;
            t_hi[v][D + k] = (pos >> 32) as u32;
        }
    }
}

/// Accumulate `X^(4*n) * T_{nibble_n}(X) mod (X^D + 1)` for all 16 nibbles of `mask` into
/// unreduced 32-bit-split `u64` lanes `(acc_lo, acc_hi)` (no overflow for up to `2^28` calls).
#[inline(always)]
fn acc_bit_mask_nibbles_scalar(
    mask: u64,
    t_lo: &[[u32; 2 * D]; 16],
    t_hi: &[[u32; 2 * D]; 16],
    acc_lo: &mut [u64; D],
    acc_hi: &mut [u64; D],
) {
    let mut lo = *acc_lo;
    let mut hi = *acc_hi;
    for &(shift, base) in &NIBBLE_WINDOWS {
        let v = ((mask >> shift) & 0xf) as usize;
        if v != 0 {
            let lo_s = &t_lo[v][base..base + D];
            let hi_s = &t_hi[v][base..base + D];
            for k in 0..D {
                lo[k] += lo_s[k] as u64;
                hi[k] += hi_s[k] as u64;
            }
        }
    }
    *acc_lo = lo;
    *acc_hi = hi;
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn acc_col_bit_masks_avx512(
    col_slice: &[u64],
    t_lo: &[[u32; 2 * D]; 16],
    t_hi: &[[u32; 2 * D]; 16],
    row_lo: &mut [[u64; D]],
    row_hi: &mut [[u64; D]],
) {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_epi64, _mm512_cvtepu32_epi64,
        _mm512_loadu_si512, _mm512_storeu_si512,
    };

    for (i, &mask) in col_slice.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        let dst_lo = row_lo[i].as_mut_ptr() as *mut __m512i;
        let dst_hi = row_hi[i].as_mut_ptr() as *mut __m512i;
        let mut l0 = _mm512_loadu_si512(dst_lo);
        let mut l1 = _mm512_loadu_si512(dst_lo.add(1));
        let mut l2 = _mm512_loadu_si512(dst_lo.add(2));
        let mut l3 = _mm512_loadu_si512(dst_lo.add(3));
        let mut l4 = _mm512_loadu_si512(dst_lo.add(4));
        let mut l5 = _mm512_loadu_si512(dst_lo.add(5));
        let mut l6 = _mm512_loadu_si512(dst_lo.add(6));
        let mut l7 = _mm512_loadu_si512(dst_lo.add(7));

        let mut h0 = _mm512_loadu_si512(dst_hi);
        let mut h1 = _mm512_loadu_si512(dst_hi.add(1));
        let mut h2 = _mm512_loadu_si512(dst_hi.add(2));
        let mut h3 = _mm512_loadu_si512(dst_hi.add(3));
        let mut h4 = _mm512_loadu_si512(dst_hi.add(4));
        let mut h5 = _mm512_loadu_si512(dst_hi.add(5));
        let mut h6 = _mm512_loadu_si512(dst_hi.add(6));
        let mut h7 = _mm512_loadu_si512(dst_hi.add(7));

        for &(shift, base) in &NIBBLE_WINDOWS {
            let v = ((mask >> shift) & 0xf) as usize;
            if v != 0 {
                let lp = t_lo[v].as_ptr().add(base) as *const __m256i;
                let hp = t_hi[v].as_ptr().add(base) as *const __m256i;
                l0 = _mm512_add_epi64(l0, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp)));
                l1 = _mm512_add_epi64(l1, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(1))));
                l2 = _mm512_add_epi64(l2, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(2))));
                l3 = _mm512_add_epi64(l3, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(3))));
                l4 = _mm512_add_epi64(l4, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(4))));
                l5 = _mm512_add_epi64(l5, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(5))));
                l6 = _mm512_add_epi64(l6, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(6))));
                l7 = _mm512_add_epi64(l7, _mm512_cvtepu32_epi64(_mm256_loadu_si256(lp.add(7))));

                h0 = _mm512_add_epi64(h0, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp)));
                h1 = _mm512_add_epi64(h1, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(1))));
                h2 = _mm512_add_epi64(h2, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(2))));
                h3 = _mm512_add_epi64(h3, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(3))));
                h4 = _mm512_add_epi64(h4, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(4))));
                h5 = _mm512_add_epi64(h5, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(5))));
                h6 = _mm512_add_epi64(h6, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(6))));
                h7 = _mm512_add_epi64(h7, _mm512_cvtepu32_epi64(_mm256_loadu_si256(hp.add(7))));
            }
        }

        _mm512_storeu_si512(dst_lo, l0);
        _mm512_storeu_si512(dst_lo.add(1), l1);
        _mm512_storeu_si512(dst_lo.add(2), l2);
        _mm512_storeu_si512(dst_lo.add(3), l3);
        _mm512_storeu_si512(dst_lo.add(4), l4);
        _mm512_storeu_si512(dst_lo.add(5), l5);
        _mm512_storeu_si512(dst_lo.add(6), l6);
        _mm512_storeu_si512(dst_lo.add(7), l7);

        _mm512_storeu_si512(dst_hi, h0);
        _mm512_storeu_si512(dst_hi.add(1), h1);
        _mm512_storeu_si512(dst_hi.add(2), h2);
        _mm512_storeu_si512(dst_hi.add(3), h3);
        _mm512_storeu_si512(dst_hi.add(4), h4);
        _mm512_storeu_si512(dst_hi.add(5), h5);
        _mm512_storeu_si512(dst_hi.add(6), h6);
        _mm512_storeu_si512(dst_hi.add(7), h7);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn acc_col_bit_masks_avx2(
    col_slice: &[u64],
    t_lo: &[[u32; 2 * D]; 16],
    t_hi: &[[u32; 2 * D]; 16],
    row_lo: &mut [[u64; D]],
    row_hi: &mut [[u64; D]],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi64, _mm256_cvtepu32_epi64, _mm256_loadu_si256,
        _mm256_storeu_si256, _mm_loadu_si128,
    };

    for (i, &mask) in col_slice.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        let mut ptrs = [(core::ptr::null::<u32>(), core::ptr::null::<u32>()); 16];
        let mut n = 0usize;
        for &(shift, base) in &NIBBLE_WINDOWS {
            let v = ((mask >> shift) & 0xf) as usize;
            if v != 0 {
                ptrs[n] = (t_lo[v].as_ptr().add(base), t_hi[v].as_ptr().add(base));
                n += 1;
            }
        }

        let dst_lo_base = row_lo[i].as_mut_ptr();
        let dst_hi_base = row_hi[i].as_mut_ptr();
        for stripe in (0..D).step_by(16) {
            let dst_lo = dst_lo_base.add(stripe) as *mut __m256i;
            let dst_hi = dst_hi_base.add(stripe) as *mut __m256i;
            let mut l0 = _mm256_loadu_si256(dst_lo);
            let mut l1 = _mm256_loadu_si256(dst_lo.add(1));
            let mut l2 = _mm256_loadu_si256(dst_lo.add(2));
            let mut l3 = _mm256_loadu_si256(dst_lo.add(3));
            let mut h0 = _mm256_loadu_si256(dst_hi);
            let mut h1 = _mm256_loadu_si256(dst_hi.add(1));
            let mut h2 = _mm256_loadu_si256(dst_hi.add(2));
            let mut h3 = _mm256_loadu_si256(dst_hi.add(3));

            for &(lp0, hp0) in &ptrs[..n] {
                let lp = lp0.add(stripe) as *const __m128i;
                let hp = hp0.add(stripe) as *const __m128i;
                l0 = _mm256_add_epi64(l0, _mm256_cvtepu32_epi64(_mm_loadu_si128(lp)));
                l1 = _mm256_add_epi64(l1, _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(1))));
                l2 = _mm256_add_epi64(l2, _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(2))));
                l3 = _mm256_add_epi64(l3, _mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(3))));
                h0 = _mm256_add_epi64(h0, _mm256_cvtepu32_epi64(_mm_loadu_si128(hp)));
                h1 = _mm256_add_epi64(h1, _mm256_cvtepu32_epi64(_mm_loadu_si128(hp.add(1))));
                h2 = _mm256_add_epi64(h2, _mm256_cvtepu32_epi64(_mm_loadu_si128(hp.add(2))));
                h3 = _mm256_add_epi64(h3, _mm256_cvtepu32_epi64(_mm_loadu_si128(hp.add(3))));
            }

            _mm256_storeu_si256(dst_lo, l0);
            _mm256_storeu_si256(dst_lo.add(1), l1);
            _mm256_storeu_si256(dst_lo.add(2), l2);
            _mm256_storeu_si256(dst_lo.add(3), l3);
            _mm256_storeu_si256(dst_hi, h0);
            _mm256_storeu_si256(dst_hi.add(1), h1);
            _mm256_storeu_si256(dst_hi.add(2), h2);
            _mm256_storeu_si256(dst_hi.add(3), h3);
        }
    }
}

/// Accumulate one column of packed 64-bit binary polynomials `col_slice[0..r]` against the
/// precomputed 4-bit Four Russians tables `(t_lo, t_hi)` into `(row_lo, row_hi)`.
#[inline]
pub(crate) fn acc_col_bit_masks(
    col_slice: &[u64],
    t_lo: &[[u32; 2 * D]; 16],
    t_hi: &[[u32; 2 * D]; 16],
    row_lo: &mut [[u64; D]],
    row_hi: &mut [[u64; D]],
) {
    debug_assert_eq!(row_lo.len(), col_slice.len());
    debug_assert_eq!(row_hi.len(), col_slice.len());

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512_allowed() {
        // SAFETY: `avx512_allowed()` checks AVX-512F support and tier policy; slice lengths match.
        unsafe {
            acc_col_bit_masks_avx512(col_slice, t_lo, t_hi, row_lo, row_hi);
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` checks AVX2 support; slice lengths match.
        unsafe {
            acc_col_bit_masks_avx2(col_slice, t_lo, t_hi, row_lo, row_hi);
        }
        return;
    }

    for (i, &mask) in col_slice.iter().enumerate() {
        if mask != 0 {
            acc_bit_mask_nibbles_scalar(mask, t_lo, t_hi, &mut row_lo[i], &mut row_hi[i]);
        }
    }
}

/// Whether binary inner commitments use the 2-prime CRT-NTT kernel
/// ([`inner_bits_col_masks_crt2`]) instead of 4-bit Four-Russians tables. Both give identical
/// outputs. Enabled on AArch64 (where the table path has no SIMD kernel) and on x86-64 with
/// AVX-512 or AVX2 (where the CRT-NTT kernel has SIMD forms); non-AVX2 x86-64 keeps the tables.
#[inline]
pub(crate) fn bits_crt2_enabled() -> bool {
    cfg!(target_arch = "aarch64") || crt2_avx512_enabled() || crt2_avx2_enabled()
}

/// Whether the AVX-512 kernels of the CRT-NTT binary commitment may run.
fn crt2_avx512_enabled() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    {
        crate::mac16::crt2::avx512::enabled()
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

/// Whether the AVX2 kernels of the CRT-NTT binary commitment may run.
fn crt2_avx2_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::mac16::crt2::avx2::enabled()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Columns of `A0` held in CRT-NTT form at once by [`inner_bits_col_masks_crt2`]
/// (`128 slots * 32 cols * 128 B = 512 KiB` at 16 padded rows, shared by all workers).
const BITS_CRT2_COL_BLOCK: usize = 32;

/// Inner binary commitment `t[i][row] = sum_col A0[row, col] * b_{col, i}` from column-major
/// masks, using the 2-prime 28-bit CRT-NTT multiply-accumulate kernel of the camera signer.
///
/// Each matrix entry is centered, split into two signed 32-bit limbs and transformed once per
/// column block; each binary chunk column is transformed once and multiplied pointwise against
/// all rows. With `0/1` coefficients the exact per-limb sums over `CRT2_FLUSH_COLS` columns are
/// far inside the CRT range, so the result is exact modulo `q` and identical to the table path.
/// Rows are padded with zero rows to a multiple of 4 so every row uses the NEON panels. With
/// AVX-512 or AVX2 the computation runs in `mac16::crt2::{avx512,avx2}` instead (same exact
/// result).
pub(crate) fn inner_bits_col_masks_crt2_with_domain(
    params: &Params,
    domain: MatrixDomain,
    col_masks: &[u64],
    threads: usize,
) -> Vec<Vec<[F; D]>> {
    let (m, r) = (params.m, params.r);
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (kappa, timing) = (params.kappa, crate::vtime::enabled());
    let key_a = domain.key_from_seed(params.seed_a);
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::mac16::crt2::avx512::enabled() {
        let key_ref = &key_a;
        let (out, tm) = crate::mac16::crt2::avx512::inner_bits_col_masks_timed(
            kappa,
            m,
            r,
            |row, col| domain.expand_rq(key_ref, row, col),
            col_masks,
            threads,
            timing,
        );
        if timing {
            record_bits_timings(tm);
        }
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::mac16::crt2::avx2::enabled() {
        let key_ref = &key_a;
        let (out, tm) = crate::mac16::crt2::avx2::inner_bits_col_masks_timed(
            kappa,
            m,
            r,
            |row, col| domain.expand_rq(key_ref, row, col),
            col_masks,
            threads,
            timing,
        );
        if timing {
            record_bits_timings(tm);
        }
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    if a64_commit_kernel_on(A64_K_BITS_NEON) && !crate::mac16::crt2::in_order_arm_core() {
        let key_ref = &key_a;
        let (out, tm) = crate::mac16::crt2::neon::inner_bits_col_masks_timed(
            kappa,
            m,
            r,
            |row, col| domain.expand_rq(key_ref, row, col),
            col_masks,
            threads,
            timing,
        );
        if timing {
            record_bits_timings(tm);
        }
        return out;
    }
    inner_bits_col_masks_crt2_portable(params, domain, &key_a, col_masks, threads)
}

fn inner_bits_col_masks_crt2_portable(
    params: &Params,
    domain: MatrixDomain,
    key_a: &Aes128Key,
    col_masks: &[u64],
    threads: usize,
) -> Vec<Vec<[F; D]>> {
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2Z,
        SharedCrt2BlockA, CRT2_FLUSH_COLS,
    };
    use std::cell::RefCell;
    const COLB: usize = BITS_CRT2_COL_BLOCK;
    thread_local! {
        static ZBUF: RefCell<Option<Crt2Z>> = const { RefCell::new(None) };
    }
    let (m, r, kappa) = (params.m, params.r, params.kappa);
    let kpad = (kappa + 3) & !3;
    let shared_a = SharedCrt2BlockA::new(kpad, COLB);
    let mut accs: Vec<Crt2Acc> = (0..r).map(|_| Crt2Acc::new(kpad)).collect();
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kpad]; r];
    let threads = threads.max(1);

    let bits_to_bytes = |mask: u64, out: &mut [u8; D]| {
        for (t, b) in out.iter_mut().enumerate() {
            *b = ((mask >> t) & 1) as u8;
        }
    };

    let mut since_flush = 0usize;
    let mut c0 = 0usize;
    while c0 < m {
        let n_cols = COLB.min(m - c0);
        // Phase 1: expand and transform the column block; tasks own disjoint column pairs.
        let shared_ref = &shared_a;
        crate::pool::par_map(threads, n_cols.div_ceil(2), |pair| {
            let col_rel = 2 * pair;
            for row in 0..kappa {
                let a0 = domain.expand_rq(key_a, row, c0 + col_rel);
                if col_rel + 1 < n_cols {
                    let a1 = domain.expand_rq(key_a, row, c0 + col_rel + 1);
                    // SAFETY: columns `col_rel, col_rel + 1` belong to this task only; readers
                    // start after `par_map` returns.
                    unsafe { shared_ref.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                } else {
                    // SAFETY: as above.
                    unsafe { shared_ref.set_disjoint_col(row, col_rel, &a0) };
                }
            }
        });
        // SAFETY: all writers of this block finished inside the completed `par_map`.
        let a_blk = unsafe { shared_a.as_ref_ro() };
        let flush = since_flush + n_cols >= CRT2_FLUSH_COLS || c0 + n_cols == m;

        // Phase 2: every chunk transforms its block columns and accumulates against all rows.
        let items: Vec<(&mut Crt2Acc, &mut Vec<[F; D]>)> =
            accs.iter_mut().zip(t_acc.iter_mut()).collect();
        crate::pool::par_for_each(threads, items, |i, (acc, t_i)| {
            ZBUF.with(|cell| {
                let mut slot = cell.borrow_mut();
                let z = slot.get_or_insert_with(|| Crt2Z::new(COLB));
                let mut px = [[0u8; D]; 4];
                let quads = n_cols / 4;
                for q in 0..quads {
                    for (k, p) in px.iter_mut().enumerate() {
                        bits_to_bytes(col_masks[(c0 + 4 * q + k) * r + i], p);
                    }
                    forward_4x_u8_into_crt2(&px[0], &px[1], &px[2], &px[3], z, 4 * q);
                }
                for col_rel in 4 * quads..n_cols {
                    bits_to_bytes(col_masks[(c0 + col_rel) * r + i], &mut px[0]);
                    forward_u8_into_crt2(&px[0], z, col_rel);
                }
                mac_block_crt2_acc(a_blk, z, n_cols, acc);
            });
            if flush {
                acc.flush_into(t_i);
            }
        });
        since_flush = if flush { 0 } else { since_flush + n_cols };
        c0 += n_cols;
    }
    for t_i in &mut t_acc {
        t_i.truncate(kappa);
    }
    t_acc
}

/// Binary-witness two-level commitment directly from column-major `u64` bitmasks
/// `col_masks[col * params.r + chunk]`, returning `(u, t, inner_s, outer_s)`.
pub fn commit_bits_col_masks_with_timings(
    params: &Params,
    col_masks: &[u64],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>, f64, f64) {
    commit_bits_col_masks_with_domain_and_timings(params, MatrixDomain::Coeff, col_masks, threads)
}

/// Binary-witness two-level commitment from column-major `u64` bitmasks where both `A` and `B`
/// are sampled directly in the `RqNtt` domain.
pub fn commit_bits_col_masks_ntt_with_timings(
    params: &Params,
    col_masks: &[u64],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>, f64, f64) {
    commit_bits_col_masks_with_domain_and_timings(params, MatrixDomain::Ntt, col_masks, threads)
}

fn commit_bits_col_masks_with_domain_and_timings(
    params: &Params,
    domain: MatrixDomain,
    col_masks: &[u64],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>, f64, f64) {
    use crate::clock::Instant;

    assert_eq!(col_masks.len(), params.m * params.r, "col_masks length must equal m * r");
    if params.r == 0 {
        return (vec![Rq::zero(); params.kappa2], Vec::new(), 0.0, 0.0);
    }

    let t0_in = Instant::now();
    if bits_crt2_enabled() && params.m > 0 {
        let t: Vec<Vec<Rq>> =
            inner_bits_col_masks_crt2_with_domain(params, domain, col_masks, threads)
                .into_iter()
                .map(|ti| ti.into_iter().map(Rq).collect())
                .collect();
        let inner_s = t0_in.elapsed().as_secs_f64();
        let t0_out = Instant::now();
        let u = match domain {
            MatrixDomain::Coeff => outer_commit_par(params, &t, threads),
            MatrixDomain::Ntt => outer_commit_ntt_par(params, &t, threads),
        };
        let outer_s = t0_out.elapsed().as_secs_f64();
        if crate::vtime::enabled() {
            crate::vtime::add("bits_inner", inner_s);
            crate::vtime::add("bits_outer", outer_s);
        }
        return (u, t, inner_s, outer_s);
    }
    let m = params.m;
    let r = params.r;
    let kappa = params.kappa;
    let key_a = domain.key_from_seed(params.seed_a);
    let workers = threads.max(1).min(m.max(1));

    // Parallel column-partitioned inner commitment: each worker expands `A0[row, col]` once for
    // its column slice and accumulates across all `r` chunks using 16 KiB 4-bit lookup tables.
    let mut t_acc = vec![vec![[F::ZERO; D]; kappa]; r];

    let run_cols = |col_lo: usize, col_hi: usize, dst: &mut [Vec<[F; D]>]| {
        let mut t_lo = vec![[0u32; 2 * D]; 16];
        let mut t_hi = vec![[0u32; 2 * D]; 16];
        let t_lo_arr: &mut [[u32; 2 * D]; 16] = t_lo.as_mut_slice().try_into().unwrap();
        let t_hi_arr: &mut [[u32; 2 * D]; 16] = t_hi.as_mut_slice().try_into().unwrap();
        let mut row_lo = vec![[0u64; D]; r];
        let mut row_hi = vec![[0u64; D]; r];

        for row in 0..kappa {
            for i in 0..r {
                row_lo[i] = [0u64; D];
                row_hi[i] = [0u64; D];
            }
            for col in col_lo..col_hi {
                let col_slice = &col_masks[col * r..(col + 1) * r];
                if col_slice.iter().all(|&w| w == 0) {
                    continue;
                }
                let a = domain.expand_rq(&key_a, row, col);
                build_nibble_tables(&a, t_lo_arr, t_hi_arr);
                acc_col_bit_masks(col_slice, t_lo_arr, t_hi_arr, &mut row_lo, &mut row_hi);
            }
            for i in 0..r {
                for k in 0..D {
                    let combined = (row_lo[i][k] as u128) + ((row_hi[i][k] as u128) << 32);
                    dst[i][row][k] = reduce_u128(combined);
                }
            }
        }
    };

    if workers <= 1 {
        run_cols(0, m, &mut t_acc);
    } else {
        let partials = crate::pool::par_map_range(workers, m, |col_lo, col_hi| {
            let mut local_t = vec![vec![[F::ZERO; D]; kappa]; r];
            run_cols(col_lo, col_hi, &mut local_t);
            local_t
        });
        for part in partials {
            for i in 0..r {
                add_acc(&mut t_acc[i], &part[i]);
            }
        }
    }

    let t: Vec<Vec<Rq>> =
        t_acc.into_iter().map(|ti| ti.into_iter().map(Rq).collect()).collect();
    let inner_s = t0_in.elapsed().as_secs_f64();

    let t0_out = Instant::now();
    let u = match domain {
        MatrixDomain::Coeff => outer_commit_par(params, &t, threads),
        MatrixDomain::Ntt => outer_commit_ntt_par(params, &t, threads),
    };
    let outer_s = t0_out.elapsed().as_secs_f64();
    if crate::vtime::enabled() {
        crate::vtime::add("bits_inner", inner_s);
        crate::vtime::add("bits_outer", outer_s);
    }

    (u, t, inner_s, outer_s)
}

/// Two-level commitment `(u, t)` specialized for binary (`{0, 1}`) witnesses `f_bits` of length
/// `params.m * params.r`, producing bit-for-bit identical output to `commit_with_threads`.
///
/// Inverts the inner loop so each public matrix entry `A0[row, col]` is expanded from AES-CTR
/// once and shared across all `params.r` chunks via 4-bit Four Russians negacyclic additions
/// with delayed `u64` limb accumulation, then runs parallel `outer_commit_par`.
pub fn commit_bits_with_threads(
    params: &Params,
    f_bits: &[[u8; D]],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>) {
    let (u, t, _, _) = commit_bits_with_timings(params, f_bits, threads);
    (u, t)
}

/// Binary-witness two-level commitment returning `(u, t, inner_s, outer_s)`.
pub fn commit_bits_with_timings(
    params: &Params,
    f_bits: &[[u8; D]],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>, f64, f64) {
    commit_bits_with_domain_and_timings(params, MatrixDomain::Coeff, f_bits, threads)
}

/// Binary-witness two-level commitment where both `A` and `B` are sampled directly in the `RqNtt`
/// domain, returning `(u, t, inner_s, outer_s)`.
pub fn commit_bits_ntt_with_timings(
    params: &Params,
    f_bits: &[[u8; D]],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>, f64, f64) {
    commit_bits_with_domain_and_timings(params, MatrixDomain::Ntt, f_bits, threads)
}

fn commit_bits_with_domain_and_timings(
    params: &Params,
    domain: MatrixDomain,
    f_bits: &[[u8; D]],
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>, f64, f64) {
    use crate::clock::Instant;

    assert_eq!(f_bits.len(), params.m * params.r, "witness length must equal m * r");
    if params.r == 0 {
        return (vec![Rq::zero(); params.kappa2], Vec::new(), 0.0, 0.0);
    }

    let t0_pack = Instant::now();
    let m = params.m;
    let r = params.r;
    let workers = threads.max(1).min(m.max(1));

    // Pack binary witness polynomials (validating `coeff in {0, 1}` in parallel) into column-major
    // `u64` masks `[col * r + chunk]` using 16-column tiled transposition for sequential reads.
    let mut col_masks = vec![0u64; m * r];
    if workers <= 1 || m * r < 4096 {
        for col_base in (0..m).step_by(16) {
            let col_end = (col_base + 16).min(m);
            for i in 0..r {
                let f_base = i * m;
                for col in col_base..col_end {
                    col_masks[col * r + i] = pack_binary_poly(&f_bits[f_base + col]);
                }
            }
        }
    } else {
        let cols_per = crate::pool::split_len(m, workers);
        crate::pool::par_chunks_mut(workers, &mut col_masks, cols_per * r, |tid, dst_chunk| {
            let col_lo = tid * cols_per;
            let cols = dst_chunk.len() / r;
            for off_base in (0..cols).step_by(16) {
                let off_end = (off_base + 16).min(cols);
                for i in 0..r {
                    let f_base = i * m + col_lo;
                    for off in off_base..off_end {
                        dst_chunk[off * r + i] = pack_binary_poly(&f_bits[f_base + off]);
                    }
                }
            }
        });
    }
    let pack_s = t0_pack.elapsed().as_secs_f64();

    let (u, t, inner_core_s, outer_s) =
        commit_bits_col_masks_with_domain_and_timings(params, domain, &col_masks, threads);
    (u, t, pack_s + inner_core_s, outer_s)
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn fold_col_bits_avx512(
    col_slice: &[u64],
    c_dbl: &[[i32; 2 * D]],
    constant_time: bool,
) -> [i32; D] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi32, _mm512_and_si512, _mm512_loadu_si512, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_storeu_si512,
    };

    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();

    if constant_time {
        for (cd, &word) in c_dbl.iter().zip(col_slice.iter()) {
            let base_ptr = cd.as_ptr();
            for b in 0..D {
                let m = _mm512_set1_epi32(0i32.wrapping_sub(((word >> b) & 1) as i32));
                let p = base_ptr.add(D - b);
                a0 = _mm512_add_epi32(a0, _mm512_and_si512(_mm512_loadu_si512(p as *const _), m));
                a1 = _mm512_add_epi32(
                    a1,
                    _mm512_and_si512(_mm512_loadu_si512(p.add(16) as *const _), m),
                );
                a2 = _mm512_add_epi32(
                    a2,
                    _mm512_and_si512(_mm512_loadu_si512(p.add(32) as *const _), m),
                );
                a3 = _mm512_add_epi32(
                    a3,
                    _mm512_and_si512(_mm512_loadu_si512(p.add(48) as *const _), m),
                );
            }
        }
    } else {
        for (cd, &word) in c_dbl.iter().zip(col_slice.iter()) {
            let mut w = word;
            let base_ptr = cd.as_ptr();
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                let p = base_ptr.add(D - b);
                a0 = _mm512_add_epi32(a0, _mm512_loadu_si512(p as *const _));
                a1 = _mm512_add_epi32(a1, _mm512_loadu_si512(p.add(16) as *const _));
                a2 = _mm512_add_epi32(a2, _mm512_loadu_si512(p.add(32) as *const _));
                a3 = _mm512_add_epi32(a3, _mm512_loadu_si512(p.add(48) as *const _));
            }
        }
    }

    let mut out = [0i32; D];
    let dst = out.as_mut_ptr() as *mut __m512i;
    _mm512_storeu_si512(dst, a0);
    _mm512_storeu_si512(dst.add(1), a1);
    _mm512_storeu_si512(dst.add(2), a2);
    _mm512_storeu_si512(dst.add(3), a3);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_col_bits_avx2(
    col_slice: &[u64],
    c_dbl: &[[i32; 2 * D]],
    constant_time: bool,
) -> [i32; D] {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_loadu_si256, _mm256_set1_epi32,
        _mm256_setzero_si256, _mm256_storeu_si256,
    };

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut a4 = _mm256_setzero_si256();
    let mut a5 = _mm256_setzero_si256();
    let mut a6 = _mm256_setzero_si256();
    let mut a7 = _mm256_setzero_si256();

    if constant_time {
        for (cd, &word) in c_dbl.iter().zip(col_slice.iter()) {
            let base_ptr = cd.as_ptr();
            for b in 0..D {
                let m = _mm256_set1_epi32(0i32.wrapping_sub(((word >> b) & 1) as i32));
                let p = base_ptr.add(D - b);
                a0 = _mm256_add_epi32(a0, _mm256_and_si256(_mm256_loadu_si256(p as *const _), m));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(8) as *const _), m),
                );
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(16) as *const _), m),
                );
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(24) as *const _), m),
                );
                a4 = _mm256_add_epi32(
                    a4,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(32) as *const _), m),
                );
                a5 = _mm256_add_epi32(
                    a5,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(40) as *const _), m),
                );
                a6 = _mm256_add_epi32(
                    a6,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(48) as *const _), m),
                );
                a7 = _mm256_add_epi32(
                    a7,
                    _mm256_and_si256(_mm256_loadu_si256(p.add(56) as *const _), m),
                );
            }
        }
    } else {
        for (cd, &word) in c_dbl.iter().zip(col_slice.iter()) {
            let mut w = word;
            let base_ptr = cd.as_ptr();
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                let p = base_ptr.add(D - b);
                a0 = _mm256_add_epi32(a0, _mm256_loadu_si256(p as *const _));
                a1 = _mm256_add_epi32(a1, _mm256_loadu_si256(p.add(8) as *const _));
                a2 = _mm256_add_epi32(a2, _mm256_loadu_si256(p.add(16) as *const _));
                a3 = _mm256_add_epi32(a3, _mm256_loadu_si256(p.add(24) as *const _));
                a4 = _mm256_add_epi32(a4, _mm256_loadu_si256(p.add(32) as *const _));
                a5 = _mm256_add_epi32(a5, _mm256_loadu_si256(p.add(40) as *const _));
                a6 = _mm256_add_epi32(a6, _mm256_loadu_si256(p.add(48) as *const _));
                a7 = _mm256_add_epi32(a7, _mm256_loadu_si256(p.add(56) as *const _));
            }
        }
    }

    let mut out = [0i32; D];
    let dst = out.as_mut_ptr() as *mut __m256i;
    _mm256_storeu_si256(dst, a0);
    _mm256_storeu_si256(dst.add(1), a1);
    _mm256_storeu_si256(dst.add(2), a2);
    _mm256_storeu_si256(dst.add(3), a3);
    _mm256_storeu_si256(dst.add(4), a4);
    _mm256_storeu_si256(dst.add(5), a5);
    _mm256_storeu_si256(dst.add(6), a6);
    _mm256_storeu_si256(dst.add(7), a7);
    out
}

fn fold_col_bits_scalar(
    col_slice: &[u64],
    c_dbl: &[[i32; 2 * D]],
    constant_time: bool,
) -> [i32; D] {
    let mut acc = [0i32; D];
    if constant_time {
        for (cd, &word) in c_dbl.iter().zip(col_slice.iter()) {
            for b in 0..D {
                let m = 0i32.wrapping_sub(((word >> b) & 1) as i32);
                let src = &cd[D - b..2 * D - b];
                for k in 0..D {
                    acc[k] += src[k] & m;
                }
            }
        }
    } else {
        for (cd, &word) in c_dbl.iter().zip(col_slice.iter()) {
            let mut w = word;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                let src = &cd[D - b..2 * D - b];
                for k in 0..D {
                    acc[k] += src[k];
                }
            }
        }
    }
    acc
}

/// Maximum number of chunks accumulated in `i16` per pass before flushing into `i64`: every
/// challenge has coefficients in `{-2..=2}` (`||c||_1 <= 128`), so `255 * 128 = 32_640 <= i16::MAX`
/// guarantees zero `i16` overflow while capping the shared 4-bit LUT table to `<= 4.1 MiB`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const FOLD_BITS_I16_MAX_BLOCK: usize = (i16::MAX as usize) / (2 * D);

/// 16 KiB 4-bit nibble lookup table for one public challenge `c in {-2..=2}^64`:
/// `lut[g][k][nib]` holds the signed sum of the 4 challenge coefficients selected by nibble `g`
/// (bits `4g..4g+4`) at output coefficient `k`, bounded in `[-8, 8]`. Stored so four consecutive
/// coefficients `k = 4*kg..4*kg+4` occupy one contiguous 64-byte ZMM register (two consecutive
/// coefficients in one 32-byte YMM register, and one coefficient in one 16-byte NEON register) for
/// constant-time register LUT lookup (`vpshufb` / `vqtbl1q_s8`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
type FoldBitsNibbleLut = [[[i8; 16]; D]; 16];

/// Build the 16 KiB 4-bit LUT for public challenge `c` and report whether `||c||_1 <= 127` (so
/// all 16 nibble sums for a single chunk fit directly in `i8` before widening to `i16`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn build_fold_bits_nibble_lut(c: &Challenge) -> (FoldBitsNibbleLut, bool) {
    let mut c_dbl = [0i8; 2 * D];
    let mut l1 = 0usize;
    for k in 0..D {
        let v = c.0[k];
        l1 += (v as i32).unsigned_abs() as usize;
        c_dbl[k] = -v;
        c_dbl[D + k] = v;
    }
    let mut lut = [[[0i8; 16]; D]; 16];
    for g in 0..16 {
        let b0 = 4 * g;
        let p0 = D - b0;
        let p1 = D - (b0 + 1);
        let p2 = D - (b0 + 2);
        let p3 = D - (b0 + 3);
        let lut_g = &mut lut[g];
        for k in 0..D {
            let v0 = c_dbl[p0 + k];
            let v1 = c_dbl[p1 + k];
            let v2 = c_dbl[p2 + k];
            let v3 = c_dbl[p3 + k];
            let t = &mut lut_g[k];
            t[0] = 0;
            t[1] = v0;
            t[2] = v1;
            t[3] = v1 + v0;
            t[4] = v2;
            t[5] = v2 + v0;
            t[6] = v2 + v1;
            t[7] = v2 + v1 + v0;
            t[8] = v3;
            t[9] = v3 + v0;
            t[10] = v3 + v1;
            t[11] = v3 + v1 + v0;
            t[12] = v3 + v2;
            t[13] = v3 + v2 + v0;
            t[14] = v3 + v2 + v1;
            t[15] = v3 + v2 + v1 + v0;
        }
    }
    (lut, l1 <= i8::MAX as usize)
}

/// Constant-time AVX-512BW kernel for 16 binary columns and one chunk `i`:
/// extracts all 16 nibble vectors across the 16 `u64` masks in registers (no branches, no
/// secret-indexed loads), evaluates all 64 output coefficients via in-register `vpshufb` + `vpaddb`
/// (16 ZMM accumulators, 4 coeffs × 16 columns per ZMM), and widens into `acc16: [[i16; 16]; 64]`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fold_batch16_bits_avx512bw(
    words: &[u64; 16],
    lut: &FoldBitsNibbleLut,
    l1_fits_i8: bool,
    acc16: &mut [[i16; 16]; D],
) {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi16, _mm512_add_epi8, _mm512_and_si512, _mm512_castsi512_si256,
        _mm512_cvtepi8_epi16, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_permutexvar_epi16, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8,
        _mm512_shuffle_i32x4, _mm512_srli_epi16, _mm512_storeu_si512, _mm512_unpackhi_epi64,
        _mm512_unpacklo_epi64,
    };

    // Transpose 16 x u64 into four ZMMs whose 128-bit lanes hold the 16 nibble index vectors:
    //   lo_even: lanes 0..3 = nibbles [0, 4, 8, 12]
    //   lo_odd : lanes 0..3 = nibbles [1, 5, 9, 13]
    //   hi_even: lanes 0..3 = nibbles [2, 6, 10, 14]
    //   hi_odd : lanes 0..3 = nibbles [3, 7, 11, 15]
    const SHUF_PAIR: [u8; 64] = [
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    ];
    const PERM_W: [i16; 32] = [
        0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
        4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31,
    ];
    let shuf = _mm512_loadu_si512(SHUF_PAIR.as_ptr() as *const _);
    let perm = _mm512_loadu_si512(PERM_W.as_ptr() as *const _);
    let mask0f = _mm512_set1_epi8(0x0F);

    let v0 = _mm512_loadu_si512(words.as_ptr() as *const _);
    let v1 = _mm512_loadu_si512(words.as_ptr().add(8) as *const _);
    let p0 = _mm512_permutexvar_epi16(perm, _mm512_shuffle_epi8(v0, shuf));
    let p1 = _mm512_permutexvar_epi16(perm, _mm512_shuffle_epi8(v1, shuf));
    let lo = _mm512_unpacklo_epi64(p0, p1);
    let hi = _mm512_unpackhi_epi64(p0, p1);

    let lo_even = _mm512_and_si512(lo, mask0f);
    let lo_odd = _mm512_and_si512(_mm512_srli_epi16(lo, 4), mask0f);
    let hi_even = _mm512_and_si512(hi, mask0f);
    let hi_odd = _mm512_and_si512(_mm512_srli_epi16(hi, 4), mask0f);

    let idxs: [__m512i; 16] = [
        _mm512_shuffle_i32x4::<0x00>(lo_even, lo_even),
        _mm512_shuffle_i32x4::<0x00>(lo_odd, lo_odd),
        _mm512_shuffle_i32x4::<0x00>(hi_even, hi_even),
        _mm512_shuffle_i32x4::<0x00>(hi_odd, hi_odd),
        _mm512_shuffle_i32x4::<0x55>(lo_even, lo_even),
        _mm512_shuffle_i32x4::<0x55>(lo_odd, lo_odd),
        _mm512_shuffle_i32x4::<0x55>(hi_even, hi_even),
        _mm512_shuffle_i32x4::<0x55>(hi_odd, hi_odd),
        _mm512_shuffle_i32x4::<0xAA>(lo_even, lo_even),
        _mm512_shuffle_i32x4::<0xAA>(lo_odd, lo_odd),
        _mm512_shuffle_i32x4::<0xAA>(hi_even, hi_even),
        _mm512_shuffle_i32x4::<0xAA>(hi_odd, hi_odd),
        _mm512_shuffle_i32x4::<0xFF>(lo_even, lo_even),
        _mm512_shuffle_i32x4::<0xFF>(lo_odd, lo_odd),
        _mm512_shuffle_i32x4::<0xFF>(hi_even, hi_even),
        _mm512_shuffle_i32x4::<0xFF>(hi_odd, hi_odd),
    ];

    let lut_base = lut.as_ptr() as *const i8;
    let ap = acc16.as_mut_ptr() as *mut i16;

    macro_rules! run_nibble_range {
        ($g_lo:expr, $g_hi:expr) => {{
            let z = _mm512_setzero_si512();
            let mut a0 = z;
            let mut a1 = z;
            let mut a2 = z;
            let mut a3 = z;
            let mut a4 = z;
            let mut a5 = z;
            let mut a6 = z;
            let mut a7 = z;
            let mut a8 = z;
            let mut a9 = z;
            let mut a10 = z;
            let mut a11 = z;
            let mut a12 = z;
            let mut a13 = z;
            let mut a14 = z;
            let mut a15 = z;
            for g in $g_lo..$g_hi {
                let idx_g = idxs[g];
                let lg = lut_base.add(g * D * 16);
                macro_rules! step {
                    ($kg:expr, $acc:expr) => {
                        let tab = _mm512_loadu_si512(lg.add($kg * 64) as *const _);
                        $acc = _mm512_add_epi8($acc, _mm512_shuffle_epi8(tab, idx_g));
                    };
                }
                step!(0, a0);
                step!(1, a1);
                step!(2, a2);
                step!(3, a3);
                step!(4, a4);
                step!(5, a5);
                step!(6, a6);
                step!(7, a7);
                step!(8, a8);
                step!(9, a9);
                step!(10, a10);
                step!(11, a11);
                step!(12, a12);
                step!(13, a13);
                step!(14, a14);
                step!(15, a15);
            }
            macro_rules! widen {
                ($kg:expr, $acc:expr) => {
                    let w_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256($acc));
                    let w_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>($acc));
                    let dst0 = ap.add((2 * $kg) * 32);
                    let dst1 = ap.add((2 * $kg + 1) * 32);
                    _mm512_storeu_si512(
                        dst0 as *mut _,
                        _mm512_add_epi16(_mm512_loadu_si512(dst0 as *const _), w_lo),
                    );
                    _mm512_storeu_si512(
                        dst1 as *mut _,
                        _mm512_add_epi16(_mm512_loadu_si512(dst1 as *const _), w_hi),
                    );
                };
            }
            widen!(0, a0);
            widen!(1, a1);
            widen!(2, a2);
            widen!(3, a3);
            widen!(4, a4);
            widen!(5, a5);
            widen!(6, a6);
            widen!(7, a7);
            widen!(8, a8);
            widen!(9, a9);
            widen!(10, a10);
            widen!(11, a11);
            widen!(12, a12);
            widen!(13, a13);
            widen!(14, a14);
            widen!(15, a15);
        }};
    }

    if l1_fits_i8 {
        run_nibble_range!(0, 16);
    } else {
        run_nibble_range!(0, 8);
        run_nibble_range!(8, 16);
    }
}

/// Constant-time AVX2 kernel for 16 binary columns and one chunk `i`: shares the same 16 KiB
/// 4-bit LUT and `acc16: [[i16; 16]; 64]` layout, running `vpshufb` + `vpaddb` across 4 passes
/// of 8 YMM accumulators (`16` output coefficients per pass).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_batch16_bits_avx2(
    words: &[u64; 16],
    lut: &FoldBitsNibbleLut,
    l1_fits_i8: bool,
    acc16: &mut [[i16; 16]; D],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi16, _mm256_add_epi8, _mm256_and_si256,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256,
        _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_permute4x64_epi64, _mm256_set1_epi8,
        _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpacklo_epi16,
        _mm256_unpacklo_epi32, _mm_loadu_si128,
    };

    // Transpose 16 x u64 (16 rows x 8 bytes) directly in AVX2 registers into 8 byte-rows
    // broadcast across both 128-bit lanes, then split into 16 nibble index vectors.
    let wp = words.as_ptr() as *const __m128i;
    let load_pair = |lo: usize, hi: usize| -> __m256i {
        _mm256_inserti128_si256::<1>(
            core::arch::x86_64::_mm256_castsi128_si256(_mm_loadu_si128(wp.add(lo))),
            _mm_loadu_si128(wp.add(hi)),
        )
    };
    let a0 = load_pair(0, 4); // [u0, u1 | u8, u9]
    let a1 = load_pair(1, 5); // [u2, u3 | u10, u11]
    let a2 = load_pair(2, 6); // [u4, u5 | u12, u13]
    let a3 = load_pair(3, 7); // [u6, u7 | u14, u15]
    let shuf_pair = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, //
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
    );
    let s0 = _mm256_shuffle_epi8(a0, shuf_pair);
    let s1 = _mm256_shuffle_epi8(a1, shuf_pair);
    let s2 = _mm256_shuffle_epi8(a2, shuf_pair);
    let s3 = _mm256_shuffle_epi8(a3, shuf_pair);
    let t0 = _mm256_unpacklo_epi16(s0, s1);
    let t1 = _mm256_unpackhi_epi16(s0, s1);
    let t2 = _mm256_unpacklo_epi16(s2, s3);
    let t3 = _mm256_unpackhi_epi16(s2, s3);
    let r01 = _mm256_unpacklo_epi32(t0, t2);
    let r23 = _mm256_unpackhi_epi32(t0, t2);
    let r45 = _mm256_unpacklo_epi32(t1, t3);
    let r67 = _mm256_unpackhi_epi32(t1, t3);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let b0 = _mm256_permute4x64_epi64::<0x88>(r01);
    let b1 = _mm256_permute4x64_epi64::<0xDD>(r01);
    let b2 = _mm256_permute4x64_epi64::<0x88>(r23);
    let b3 = _mm256_permute4x64_epi64::<0xDD>(r23);
    let b4 = _mm256_permute4x64_epi64::<0x88>(r45);
    let b5 = _mm256_permute4x64_epi64::<0xDD>(r45);
    let b6 = _mm256_permute4x64_epi64::<0x88>(r67);
    let b7 = _mm256_permute4x64_epi64::<0xDD>(r67);
    let idxs: [__m256i; 16] = [
        _mm256_and_si256(b0, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b0), mask_0f),
        _mm256_and_si256(b1, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
        _mm256_and_si256(b2, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b2), mask_0f),
        _mm256_and_si256(b3, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b3), mask_0f),
        _mm256_and_si256(b4, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b4), mask_0f),
        _mm256_and_si256(b5, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b5), mask_0f),
        _mm256_and_si256(b6, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b6), mask_0f),
        _mm256_and_si256(b7, mask_0f),
        _mm256_and_si256(_mm256_srli_epi16::<4>(b7), mask_0f),
    ];

    let lut_base = lut.as_ptr() as *const i8;
    let ap = acc16.as_mut_ptr() as *mut i16;

    macro_rules! run_pass_range {
        ($pass:expr, $g_lo:expr, $g_hi:expr) => {{
            let yg_base = $pass * 8;
            let z = _mm256_setzero_si256();
            let mut a0: __m256i = z;
            let mut a1: __m256i = z;
            let mut a2: __m256i = z;
            let mut a3: __m256i = z;
            let mut a4: __m256i = z;
            let mut a5: __m256i = z;
            let mut a6: __m256i = z;
            let mut a7: __m256i = z;
            for g in $g_lo..$g_hi {
                let idx_g = idxs[g];
                let lg = lut_base.add(g * D * 16 + yg_base * 32);
                macro_rules! step {
                    ($u:expr, $acc:expr) => {
                        let tab = _mm256_loadu_si256(lg.add($u * 32) as *const _);
                        $acc = _mm256_add_epi8($acc, _mm256_shuffle_epi8(tab, idx_g));
                    };
                }
                step!(0, a0);
                step!(1, a1);
                step!(2, a2);
                step!(3, a3);
                step!(4, a4);
                step!(5, a5);
                step!(6, a6);
                step!(7, a7);
            }
            macro_rules! widen {
                ($u:expr, $acc:expr) => {
                    let w_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128($acc));
                    let w_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>($acc));
                    let k_base = (yg_base + $u) * 2;
                    let dst0 = ap.add(k_base * 16);
                    let dst1 = ap.add((k_base + 1) * 16);
                    _mm256_storeu_si256(
                        dst0 as *mut _,
                        _mm256_add_epi16(_mm256_loadu_si256(dst0 as *const _), w_lo),
                    );
                    _mm256_storeu_si256(
                        dst1 as *mut _,
                        _mm256_add_epi16(_mm256_loadu_si256(dst1 as *const _), w_hi),
                    );
                };
            }
            widen!(0, a0);
            widen!(1, a1);
            widen!(2, a2);
            widen!(3, a3);
            widen!(4, a4);
            widen!(5, a5);
            widen!(6, a6);
            widen!(7, a7);
        }};
    }

    for pass in 0..4 {
        if l1_fits_i8 {
            run_pass_range!(pass, 0, 16);
        } else {
            run_pass_range!(pass, 0, 8);
            run_pass_range!(pass, 8, 16);
        }
    }
}

/// Constant-time AArch64 NEON kernel for 16 binary columns and one chunk `i`: transposes the 16
/// `u64` masks into 16 nibble index vectors in registers, evaluates 16 output coefficients per
/// pass via `vqtbl1q_s8` + `vaddq_s8`, and widens into `acc16: [[i16; 16]; 64]` with `vaddw_s8` /
/// `vaddw_high_s8`.
#[cfg(target_arch = "aarch64")]
unsafe fn fold_batch16_bits_neon(
    words: &[u64; 16],
    lut: &FoldBitsNibbleLut,
    l1_fits_i8: bool,
    acc16: &mut [[i16; 16]; D],
) {
    use core::arch::aarch64::{
        int8x16_t, uint8x8_t, vaddq_s8, vaddw_high_s8, vaddw_s8, vandq_u8, vcombine_u8,
        vdupq_n_s8, vdupq_n_u8, vget_low_s8, vld1_u8, vld1q_s16, vld1q_s8, vqtbl1q_s8,
        vreinterpret_u16_u8, vreinterpret_u32_u16, vreinterpret_u8_u32, vshrq_n_u8, vst1q_s16,
        vzip1_u16, vzip1_u32, vzip1_u8, vzip2_u16, vzip2_u32, vzip2_u8,
    };

    #[inline(always)]
    unsafe fn transpose_8x8_u8(wp: *const u64) -> [uint8x8_t; 8] {
        let bp = wp as *const u8;
        let d0 = vld1_u8(bp);
        let d1 = vld1_u8(bp.add(8));
        let d2 = vld1_u8(bp.add(16));
        let d3 = vld1_u8(bp.add(24));
        let d4 = vld1_u8(bp.add(32));
        let d5 = vld1_u8(bp.add(40));
        let d6 = vld1_u8(bp.add(48));
        let d7 = vld1_u8(bp.add(56));

        let a0 = vreinterpret_u16_u8(vzip1_u8(d0, d1));
        let b0 = vreinterpret_u16_u8(vzip2_u8(d0, d1));
        let a1 = vreinterpret_u16_u8(vzip1_u8(d2, d3));
        let b1 = vreinterpret_u16_u8(vzip2_u8(d2, d3));
        let a2 = vreinterpret_u16_u8(vzip1_u8(d4, d5));
        let b2 = vreinterpret_u16_u8(vzip2_u8(d4, d5));
        let a3 = vreinterpret_u16_u8(vzip1_u8(d6, d7));
        let b3 = vreinterpret_u16_u8(vzip2_u8(d6, d7));

        let c0 = vreinterpret_u32_u16(vzip1_u16(a0, a1));
        let c1 = vreinterpret_u32_u16(vzip2_u16(a0, a1));
        let c2 = vreinterpret_u32_u16(vzip1_u16(a2, a3));
        let c3 = vreinterpret_u32_u16(vzip2_u16(a2, a3));

        let e0 = vreinterpret_u32_u16(vzip1_u16(b0, b1));
        let e1 = vreinterpret_u32_u16(vzip2_u16(b0, b1));
        let e2 = vreinterpret_u32_u16(vzip1_u16(b2, b3));
        let e3 = vreinterpret_u32_u16(vzip2_u16(b2, b3));

        [
            vreinterpret_u8_u32(vzip1_u32(c0, c2)),
            vreinterpret_u8_u32(vzip2_u32(c0, c2)),
            vreinterpret_u8_u32(vzip1_u32(c1, c3)),
            vreinterpret_u8_u32(vzip2_u32(c1, c3)),
            vreinterpret_u8_u32(vzip1_u32(e0, e2)),
            vreinterpret_u8_u32(vzip2_u32(e0, e2)),
            vreinterpret_u8_u32(vzip1_u32(e1, e3)),
            vreinterpret_u8_u32(vzip2_u32(e1, e3)),
        ]
    }

    let lo8 = transpose_8x8_u8(words.as_ptr());
    let hi8 = transpose_8x8_u8(words.as_ptr().add(8));
    let mask0f = vdupq_n_u8(0x0F);
    let mut idxs = [mask0f; 16];
    for b in 0..8 {
        let full = vcombine_u8(lo8[b], hi8[b]);
        idxs[2 * b] = vandq_u8(full, mask0f);
        idxs[2 * b + 1] = vshrq_n_u8::<4>(full);
    }

    let lut_base = lut.as_ptr() as *const i8;
    let ap = acc16.as_mut_ptr() as *mut i16;

    macro_rules! run_pass_range {
        ($pass:expr, $g_lo:expr, $g_hi:expr) => {{
            let k_base = $pass * 16;
            let z: int8x16_t = vdupq_n_s8(0);
            let mut a0 = z;
            let mut a1 = z;
            let mut a2 = z;
            let mut a3 = z;
            let mut a4 = z;
            let mut a5 = z;
            let mut a6 = z;
            let mut a7 = z;
            let mut a8 = z;
            let mut a9 = z;
            let mut a10 = z;
            let mut a11 = z;
            let mut a12 = z;
            let mut a13 = z;
            let mut a14 = z;
            let mut a15 = z;
            for g in $g_lo..$g_hi {
                let idx_g = idxs[g];
                let lg = lut_base.add((g * D + k_base) * 16);
                macro_rules! step {
                    ($u:expr, $acc:expr) => {
                        let tab = vld1q_s8(lg.add($u * 16));
                        $acc = vaddq_s8($acc, vqtbl1q_s8(tab, idx_g));
                    };
                }
                step!(0, a0);
                step!(1, a1);
                step!(2, a2);
                step!(3, a3);
                step!(4, a4);
                step!(5, a5);
                step!(6, a6);
                step!(7, a7);
                step!(8, a8);
                step!(9, a9);
                step!(10, a10);
                step!(11, a11);
                step!(12, a12);
                step!(13, a13);
                step!(14, a14);
                step!(15, a15);
            }
            macro_rules! widen {
                ($u:expr, $acc:expr) => {
                    let dst = ap.add((k_base + $u) * 16);
                    vst1q_s16(dst, vaddw_s8(vld1q_s16(dst), vget_low_s8($acc)));
                    vst1q_s16(dst.add(8), vaddw_high_s8(vld1q_s16(dst.add(8)), $acc));
                };
            }
            widen!(0, a0);
            widen!(1, a1);
            widen!(2, a2);
            widen!(3, a3);
            widen!(4, a4);
            widen!(5, a5);
            widen!(6, a6);
            widen!(7, a7);
            widen!(8, a8);
            widen!(9, a9);
            widen!(10, a10);
            widen!(11, a11);
            widen!(12, a12);
            widen!(13, a13);
            widen!(14, a14);
            widen!(15, a15);
        }};
    }

    for pass in 0..4 {
        if l1_fits_i8 {
            run_pass_range!(pass, 0, 16);
        } else {
            run_pass_range!(pass, 0, 8);
            run_pass_range!(pass, 8, 16);
        }
    }
}

/// Fast constant-time SIMD driver for [`fold_bits_col_masks_par`] (`x86_64` and `aarch64`): builds
/// 16 KiB 4-bit LUTs per public challenge in blocks of at most 255 chunks (exact in `i16`), reads
/// `col_masks` sequentially in 128-column L1/L2 tiles, and evaluates 16 columns at a time with
/// register byte-table lookups (`vpshufb` / `vqtbl1q_s8`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn fold_bits_col_masks_fast(
    col_masks: &[u64],
    m: usize,
    r: usize,
    challenges: &[Challenge],
    bias: &[i64; D],
    threads: usize,
    z: &mut [[i64; D]],
) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_avx512bw = crate::simd::avx512bw_allowed();

    let workers = threads.max(1).min(m);
    let chunk_m = crate::pool::split_len(m, workers).min(128);

    let mut i_lo = 0usize;
    while i_lo < r {
        let i_hi = (i_lo + FOLD_BITS_I16_MAX_BLOCK).min(r);
        let blk_r = i_hi - i_lo;
        let first_block = i_lo == 0;

        let luts: Vec<(FoldBitsNibbleLut, bool)> = crate::pool::par_map(
            threads.max(1).min(blk_r),
            blk_r,
            |off| build_fold_bits_nibble_lut(&challenges[i_lo + off]),
        );
        let luts_ref = &luts;

        crate::pool::par_chunks_mut(workers, z, chunk_m, |idx, z_slice| {
            let j_lo = idx * chunk_m;
            let len = z_slice.len();
            let n_batches = len.div_ceil(16);
            let mut chunk_masks = vec![[0u64; 16]; blk_r * n_batches];
            for b in 0..n_batches {
                let b_len = (len - b * 16).min(16);
                for u in 0..b_len {
                    let row = &col_masks[(j_lo + b * 16 + u) * r + i_lo..(j_lo + b * 16 + u) * r + i_hi];
                    for i_off in 0..blk_r {
                        chunk_masks[i_off * n_batches + b][u] = row[i_off];
                    }
                }
            }

            let mut acc16 = vec![[[0i16; 16]; D]; n_batches];
            for i_off in 0..blk_r {
                let (ref lut_i, l1_fits_i8) = luts_ref[i_off];
                for b in 0..n_batches {
                    let words = &chunk_masks[i_off * n_batches + b];
                    #[cfg(target_arch = "x86_64")]
                    {
                        #[cfg(all(
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_avx512bw {
                            // SAFETY: `avx512bw_allowed()` verified AVX-512F + AVX-512BW and tier
                            // policy.
                            unsafe {
                                fold_batch16_bits_avx512bw(words, lut_i, l1_fits_i8, &mut acc16[b]);
                            }
                            continue;
                        }
                        // SAFETY: Caller enters this function on x86-64 only when
                        // `avx512bw_allowed()` or `avx2_allowed()` is true.
                        unsafe {
                            fold_batch16_bits_avx2(words, lut_i, l1_fits_i8, &mut acc16[b]);
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: NEON (`vqtbl1q_s8`) is baseline on AArch64.
                        unsafe {
                            fold_batch16_bits_neon(words, lut_i, l1_fits_i8, &mut acc16[b]);
                        }
                    }
                }
            }

            for b in 0..n_batches {
                let b_len = (len - b * 16).min(16);
                for u in 0..b_len {
                    let dst = &mut z_slice[b * 16 + u];
                    if first_block {
                        for k in 0..D {
                            dst[k] = bias[k] + (acc16[b][k][u] as i64);
                        }
                    } else {
                        for k in 0..D {
                            dst[k] += acc16[b][k][u] as i64;
                        }
                    }
                }
            }
        });

        i_lo = i_hi;
    }
}

/// Parallel Stage-1 response folding `z[j] = sum_i c[i] * (b_i[j] [- 128*J])` over `Z[X]/(X^64 + 1)`
/// directly from column-major `u64` masks `col_masks[j * r + i]`.
///
/// When `constant_time` is `true`, executes with zero branches or memory-address dependencies on
/// secret witness bits (used by ZK mode).
pub(crate) fn fold_bits_col_masks_par(
    col_masks: &[u64],
    m: usize,
    r: usize,
    challenges: &[Challenge],
    centered: bool,
    constant_time: bool,
    threads: usize,
) -> Vec<[i64; D]> {
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    assert_eq!(challenges.len(), r, "challenges length must equal r");
    assert!(r <= 16_000_000, "r exceeds i32 accumulation headroom");

    let mut z = vec![[0i64; D]; m];
    if m == 0 || r == 0 {
        return z;
    }

    let mut bias = [0i64; D];
    if centered {
        let zeros = [0u8; D];
        for c in challenges {
            c.mac_signed_centered_u8_into(&zeros, &mut bias);
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        let simd_lut_ok = crate::simd::avx512bw_allowed() || crate::simd::avx2_allowed();
        #[cfg(target_arch = "aarch64")]
        let simd_lut_ok = true;

        if simd_lut_ok && challenges.iter().all(|c| c.0.iter().all(|&v| (-2..=2).contains(&v))) {
            fold_bits_col_masks_fast(col_masks, m, r, challenges, &bias, threads, &mut z);
            return z;
        }
    }

    let mut c_dbl = vec![[0i32; 2 * D]; r];
    for (dst, c) in c_dbl.iter_mut().zip(challenges.iter()) {
        for k in 0..D {
            let v = c.0[k] as i32;
            dst[k] = -v;
            dst[D + k] = v;
        }
    }

    let eval_chunk = |j_lo: usize, z_slice: &mut [[i64; D]]| {
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let use_avx512 = crate::simd::avx512_allowed();
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = crate::simd::avx2_allowed();

        for (off, dst) in z_slice.iter_mut().enumerate() {
            let j = j_lo + off;
            let col_slice = &col_masks[j * r..(j + 1) * r];
            let acc: [i32; D] = {
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if use_avx512 {
                    // SAFETY: `avx512_allowed()` verified AVX-512F and tier policy.
                    unsafe { fold_col_bits_avx512(col_slice, &c_dbl, constant_time) }
                } else if use_avx2 {
                    // SAFETY: `avx2_allowed()` verified AVX2 support.
                    unsafe { fold_col_bits_avx2(col_slice, &c_dbl, constant_time) }
                } else {
                    fold_col_bits_scalar(col_slice, &c_dbl, constant_time)
                }

                #[cfg(all(
                    target_arch = "x86_64",
                    any(
                        feature = "no-avx512",
                        all(target_feature = "avx2", not(target_feature = "avx512f"))
                    )
                ))]
                if use_avx2 {
                    // SAFETY: `avx2_allowed()` verified AVX2 support.
                    unsafe { fold_col_bits_avx2(col_slice, &c_dbl, constant_time) }
                } else {
                    fold_col_bits_scalar(col_slice, &c_dbl, constant_time)
                }

                #[cfg(not(target_arch = "x86_64"))]
                {
                    fold_col_bits_scalar(col_slice, &c_dbl, constant_time)
                }
            };
            for k in 0..D {
                dst[k] = bias[k] + (acc[k] as i64);
            }
        }
    };

    let workers = threads.max(1).min(m);
    if workers <= 1 || m < 64 {
        eval_chunk(0, &mut z);
        return z;
    }

    let chunk_m = crate::pool::split_len(m, workers);
    let eval_ref = &eval_chunk;
    crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
        eval_ref(idx * chunk_m, z_slice);
    });
    z
}

/// Prove `sum_i bout[i] * <f_i, bin> = y` directly from column-major `u64` binary witness masks
/// `col_masks[col * params.r + chunk]`, producing bit-identical output to `prove_with_threads`.
#[allow(clippy::too_many_arguments)]
pub fn prove_bits_col_masks_with_threads(
    params: &Params,
    u: &[Rq],
    col_masks: &[u64],
    t: &[Vec<Rq>],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    threads: usize,
) -> Proof {
    assert_eq!(u.len(), params.kappa2);
    assert_eq!(col_masks.len(), params.m * params.r);
    assert_eq!(t.len(), params.r);
    assert!(t.iter().all(|ti| ti.len() == params.kappa));
    assert_eq!(bout.len(), params.r);
    assert_eq!(bin.len(), params.m);

    // 1. Compute w_i = <f_i, bin> directly from column-major bitmasks using 4-bit Four Russians tables.
    let m = params.m;
    let r = params.r;
    let mut w = vec![Rq::zero(); r];
    if r > 0 && m > 0 {
        let run_range = |j_lo: usize, j_hi: usize| -> Vec<[F; D]> {
            let mut t_lo = vec![[0u32; 2 * D]; 16];
            let mut t_hi = vec![[0u32; 2 * D]; 16];
            let t_lo_arr: &mut [[u32; 2 * D]; 16] = t_lo.as_mut_slice().try_into().unwrap();
            let t_hi_arr: &mut [[u32; 2 * D]; 16] = t_hi.as_mut_slice().try_into().unwrap();
            let mut row_lo = vec![[0u64; D]; r];
            let mut row_hi = vec![[0u64; D]; r];
            for j in j_lo..j_hi {
                let col_slice = &col_masks[j * r..(j + 1) * r];
                if col_slice.iter().all(|&word| word == 0) {
                    continue;
                }
                build_nibble_tables(&bin[j], t_lo_arr, t_hi_arr);
                acc_col_bit_masks(col_slice, t_lo_arr, t_hi_arr, &mut row_lo, &mut row_hi);
            }
            let mut out = vec![[F::ZERO; D]; r];
            for i in 0..r {
                for k in 0..D {
                    let combined = (row_lo[i][k] as u128) + ((row_hi[i][k] as u128) << 32);
                    out[i][k] = reduce_u128(combined);
                }
            }
            out
        };

        let workers = threads.max(1).min(m);
        if workers <= 1 {
            let part = run_range(0, m);
            for i in 0..r {
                w[i] = Rq(part[i]);
            }
        } else {
            let mut acc = vec![[F::ZERO; D]; r];
            let partials = crate::pool::par_map_range(workers, m, run_range);
            for part in partials {
                add_acc(&mut acc, &part);
            }
            for i in 0..r {
                w[i] = Rq(acc[i]);
            }
        }
    }

    // 2. Derive challenges c_0..c_{r-1} via SHAKE256 Fiat--Shamir.
    let challenges = derive_challenges(params, u, t, &w, bout, bin, y);

    // 3. Fold z = sum_i c_i * (f_i - 128*J) over signed integers (i64, negacyclic) directly from masks.
    let z = fold_bits_col_masks_par(col_masks, m, r, &challenges, true, false, threads);

    Proof { t: t.to_vec(), w, z }
}

fn absorb_u64(xof: &mut Shake256, v: u64) {
    xof.absorb(&v.to_le_bytes());
}

fn absorb_rq(xof: &mut Shake256, r: &Rq) {
    let mut buf = [0u8; D * 8];
    for k in 0..D {
        buf[k * 8..(k + 1) * 8].copy_from_slice(&r.0[k].0.to_le_bytes());
    }
    xof.absorb(&buf);
}

/// Derive `params.r` accepted challenges from the certified family (`lane_l2_sq <= 63`,
/// `||c||_1 <= 96`, operator norm `< 27`) via SHAKE256 Fiat--Shamir over domain tag, parameters
/// (`kappa`, `kappa2`, `m`, `r`, `seed_a`, `seed_b`, `beta_sq`, `linf_cap`),
/// `u`, `t`, `w`, `y`, `bout`, and `bin`.
pub fn derive_challenges(
    params: &Params,
    u: &[Rq],
    t: &[Vec<Rq>],
    w: &[Rq],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
) -> Vec<Challenge> {
    let mut xof = Shake256::new();
    xof.absorb(TRANSCRIPT_DOMAIN);
    absorb_u64(&mut xof, params.kappa as u64);
    absorb_u64(&mut xof, params.kappa2 as u64);
    absorb_u64(&mut xof, params.m as u64);
    absorb_u64(&mut xof, params.r as u64);
    absorb_u64(&mut xof, params.seed_a);
    absorb_u64(&mut xof, params.seed_b);
    xof.absorb(&params.beta_sq.to_le_bytes());
    xof.absorb(&params.linf_cap.to_le_bytes());
    for elem in u {
        absorb_rq(&mut xof, elem);
    }
    for t_i in t {
        for elem in t_i {
            absorb_rq(&mut xof, elem);
        }
    }
    for elem in w {
        absorb_rq(&mut xof, elem);
    }
    absorb_rq(&mut xof, y);
    for elem in bout {
        absorb_rq(&mut xof, elem);
    }
    for elem in bin {
        absorb_rq(&mut xof, elem);
    }

    let mut out = Vec::with_capacity(params.r);
    for _ in 0..params.r {
        out.push(Challenge::sample_lane_from_xof(&mut xof));
    }
    out
}

/// Compute `w_i = <f_i, bin>` for a single chunk `f_i` using the 8-bit `mac_small` kernel.
fn inner_product_chunk(f_i: &[[u8; D]], bin: &[Rq]) -> Rq {
    let mut acc = [F::ZERO; D];
    let mut block = [0u64; D];
    for (elem, bj) in f_i.iter().zip(bin.iter()) {
        for k in 0..D {
            block[k] = elem[k] as u64;
        }
        bj.mac_small(&block, &mut acc);
    }
    Rq(acc)
}

/// Evaluate the tensor-structured claim `y = sum_i bout[i] * <f_i, bin>`.
pub fn eval(params: &Params, f: &[[u8; D]], bout: &[Rq], bin: &[Rq]) -> Rq {
    assert_eq!(f.len(), params.m * params.r);
    assert_eq!(bout.len(), params.r);
    assert_eq!(bin.len(), params.m);
    let mut y = [F::ZERO; D];
    for i in 0..params.r {
        let f_i = &f[i * params.m..(i + 1) * params.m];
        let w_i = inner_product_chunk(f_i, bin);
        bout[i].mac_into(&w_i, &mut y);
    }
    Rq(y)
}

/// Prove `sum_i bout[i] * <f_i, bin> = y` for a committed witness `(u, t)` of `f`.
///
/// Both the inner-product pass `w_i = <f_i, bin>` and the signed integer folding
/// `z = sum_i c_i * (f_i - 128*J)` are parallelized with `std::thread::scope`.
pub fn prove(
    params: &Params,
    u: &[Rq],
    f: &[[u8; D]],
    t: &[Vec<Rq>],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
) -> Proof {
    prove_with_threads(params, u, f, t, bout, bin, y, default_threads())
}

/// Prove `sum_i bout[i] * <f_i, bin> = y` using at most `threads` worker threads.
pub fn prove_with_threads(
    params: &Params,
    u: &[Rq],
    f: &[[u8; D]],
    t: &[Vec<Rq>],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    threads: usize,
) -> Proof {
    assert_eq!(u.len(), params.kappa2);
    assert_eq!(f.len(), params.m * params.r);
    assert_eq!(t.len(), params.r);
    assert!(t.iter().all(|ti| ti.len() == params.kappa));
    assert_eq!(bout.len(), params.r);
    assert_eq!(bin.len(), params.m);

    // 1. Compute w_i = <f_i, bin> across chunks in parallel.
    let mut w = vec![Rq::zero(); params.r];
    if params.r > 0 {
        let workers = threads.max(1).min(params.r);
        let chunk_r = crate::pool::split_len(params.r, workers);
        crate::pool::par_chunks_mut(workers, &mut w, chunk_r, |idx, w_slice| {
            let lo = idx * chunk_r;
            for (offset, slot) in w_slice.iter_mut().enumerate() {
                let i = lo + offset;
                let f_i = &f[i * params.m..(i + 1) * params.m];
                *slot = inner_product_chunk(f_i, bin);
            }
        });
    }

    // 2. Derive challenges c_0..c_{r-1} via SHAKE256 Fiat--Shamir.
    let challenges = derive_challenges(params, u, t, &w, bout, bin, y);

    // 3. Fold z = sum_i c_i * (f_i - 128*J) over signed integers (i64, negacyclic) in parallel.
    let mut z = vec![[0i64; D]; params.m];
    if params.m > 0 && params.r > 0 {
        let workers = threads.max(1).min(params.m);
        let chunk_m = crate::pool::split_len(params.m, workers);
        let m = params.m;
        let r = params.r;
        let ch_ref = &challenges;
        crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
            let j_lo = idx * chunk_m;
            let j_hi = j_lo + z_slice.len();
            for i in 0..r {
                let c = &ch_ref[i];
                let f_slice = &f[i * m + j_lo..i * m + j_hi];
                for (acc, fi) in z_slice.iter_mut().zip(f_slice.iter()) {
                    c.mac_signed_centered_u8_into(fi, acc);
                }
            }
        });
    }

    Proof { t: t.to_vec(), w, z }
}

/// Multiply a ring element by `128 * (1 + X + ... + X^(D-1))` in `R_q`.
#[inline]
fn mul_by_center_ones(x: &Rq) -> Rq {
    let center_block = [PIXEL_CENTER as u64; D];
    let mut acc = [F::ZERO; D];
    x.mac_small(&center_block, &mut acc);
    Rq(acc)
}

/// Parallel computation of `A0 * z` and the public centering correction `128 * A0 * J`
/// in a single pass over `A0`, using `128 * A0 * J = (sum_col A0[:, col]) * (128 * 1)`.
fn matvec_a0_z_and_bias_par(
    params: &Params,
    z: &[[i64; D]],
    max_abs: u64,
    threads: usize,
) -> (Vec<[F; D]>, Vec<Rq>) {
    let mut lhs_a = vec![[F::ZERO; D]; params.kappa];
    let mut sum_a = vec![[F::ZERO; D]; params.kappa];
    if params.m == 0 || params.kappa == 0 {
        return (lhs_a, vec![Rq::zero(); params.kappa]);
    }
    let key_a = Aes128Key::from_seed(params.seed_a);
    let threads = threads.max(1).min(params.m);
    if threads == 1 {
        for (col, zj) in z.iter().enumerate() {
            for row in 0..params.kappa {
                let a_rc = key_a.expand_ring_elt(row, col);
                mac_signed_rq(&a_rc, zj, max_abs, &mut lhs_a[row]);
                add_poly(&mut sum_a[row], &a_rc.0);
            }
        }
    } else {
        let partials = crate::pool::par_map_range(threads, params.m, |col_lo, col_hi| {
            let mut local_lhs = vec![[F::ZERO; D]; params.kappa];
            let mut local_sum = vec![[F::ZERO; D]; params.kappa];
            for (offset, zj) in z[col_lo..col_hi].iter().enumerate() {
                let col = col_lo + offset;
                for row in 0..params.kappa {
                    let a_rc = key_a.expand_ring_elt(row, col);
                    mac_signed_rq(&a_rc, zj, max_abs, &mut local_lhs[row]);
                    add_poly(&mut local_sum[row], &a_rc.0);
                }
            }
            (local_lhs, local_sum)
        });
        for (part_lhs, part_sum) in partials {
            add_acc(&mut lhs_a, &part_lhs);
            add_acc(&mut sum_a, &part_sum);
        }
    }
    let bias_a: Vec<Rq> = sum_a.into_iter().map(|s| mul_by_center_ones(&Rq(s))).collect();
    (lhs_a, bias_a)
}

/// Parallel NTT-domain computation of `A0 * z` and `128 * A0 * J` when `A0` is sampled directly
/// in `RqNtt`. Both the matrix-vector product and row sums are accumulated in `RqNtt`, requiring
/// only `2 * kappa` inverse NTTs total.
fn matvec_a0_z_and_bias_ntt_par(
    params: &Params,
    z: &[[i64; D]],
    threads: usize,
) -> (Vec<[F; D]>, Vec<Rq>) {
    if params.m == 0 || params.kappa == 0 {
        return (vec![[F::ZERO; D]; params.kappa], vec![Rq::zero(); params.kappa]);
    }
    let key_a = Aes128Key::from_seed_ntt(params.seed_a);
    let threads = threads.max(1).min(params.m);
    let run_range = |col_lo: usize, col_hi: usize| -> (Vec<[F; D]>, Vec<[F; D]>) {
        let mut local_lhs = vec![RqNttAcc::new(); params.kappa];
        let mut local_sum = vec![[F::ZERO; D]; params.kappa];
        for (offset, zj) in z[col_lo..col_hi].iter().enumerate() {
            let col = col_lo + offset;
            let z_ntt = RqNtt::forward_i64(zj);
            for row in 0..params.kappa {
                let a_ntt = key_a.expand_rq_ntt(row, col);
                local_lhs[row].mac(&a_ntt, &z_ntt);
                add_poly(&mut local_sum[row], &a_ntt.0);
            }
        }
        let lhs_rq = local_lhs.into_iter().map(|acc| acc.finish_rq().0).collect();
        (lhs_rq, local_sum)
    };
    let (lhs_a, sum_ntt) = if threads == 1 {
        run_range(0, params.m)
    } else {
        let mut lhs_a = vec![[F::ZERO; D]; params.kappa];
        let mut sum_ntt = vec![[F::ZERO; D]; params.kappa];
        let partials = crate::pool::par_map_range(threads, params.m, run_range);
        for (part_lhs, part_sum) in partials {
            add_acc(&mut lhs_a, &part_lhs);
            add_acc(&mut sum_ntt, &part_sum);
        }
        (lhs_a, sum_ntt)
    };
    let bias_a: Vec<Rq> = sum_ntt
        .into_iter()
        .map(|s| mul_by_center_ones(&RqNtt(s).inverse()))
        .collect();
    (lhs_a, bias_a)
}

/// Parallel computation of `<z, bin>` and the public centering correction `128 * <J, bin>`
/// in a single pass over `bin`, using `128 * <J, bin> = (sum_j bin[j]) * (128 * 1)`.
fn inner_z_bin_and_bias_par(
    z: &[[i64; D]],
    bin: &[Rq],
    max_abs: u64,
    threads: usize,
) -> ([F; D], Rq) {
    let mut lhs_w = [F::ZERO; D];
    let mut sum_bin = [F::ZERO; D];
    if z.is_empty() {
        return (lhs_w, Rq::zero());
    }
    let threads = threads.max(1).min(z.len());
    if threads == 1 {
        for (zj, bj) in z.iter().zip(bin.iter()) {
            mac_signed_rq(bj, zj, max_abs, &mut lhs_w);
            add_poly(&mut sum_bin, &bj.0);
        }
    } else {
        let partials = crate::pool::par_map_range(threads, z.len(), |lo, hi| {
            let mut local_lhs = [F::ZERO; D];
            let mut local_sum = [F::ZERO; D];
            for (zj, bj) in z[lo..hi].iter().zip(bin[lo..hi].iter()) {
                mac_signed_rq(bj, zj, max_abs, &mut local_lhs);
                add_poly(&mut local_sum, &bj.0);
            }
            (local_lhs, local_sum)
        });
        for (part_lhs, part_sum) in partials {
            add_poly(&mut lhs_w, &part_lhs);
            add_poly(&mut sum_bin, &part_sum);
        }
    }
    let bias_w = mul_by_center_ones(&Rq(sum_bin));
    (lhs_w, bias_w)
}

/// Verify an amortized opening proof against outer commitment `u` and claim `(bout, bin, y)`,
/// parallelizing checks 1, 4, and 5 across all available cores.
pub fn verify(
    params: &Params,
    u: &[Rq],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    proof: &Proof,
) -> bool {
    verify_with_threads(params, u, bout, bin, y, proof, default_threads())
}

/// Check that every coefficient of `r` is in canonical range `[0, P)`.
#[inline]
fn is_canonical_rq(r: &Rq) -> bool {
    r.0.iter().all(|c| c.0 < P)
}

/// Verify an amortized opening proof using at most `threads` worker threads.
pub fn verify_with_threads(
    params: &Params,
    u: &[Rq],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    proof: &Proof,
    threads: usize,
) -> bool {
    verify_with_domain_and_threads(params, MatrixDomain::Coeff, u, bout, bin, y, proof, threads)
}

/// Verify an amortized opening proof against matrices sampled directly in `RqNtt`.
pub fn verify_ntt_with_threads(
    params: &Params,
    u: &[Rq],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    proof: &Proof,
    threads: usize,
) -> bool {
    verify_with_domain_and_threads(params, MatrixDomain::Ntt, u, bout, bin, y, proof, threads)
}

#[allow(clippy::too_many_arguments)]
fn verify_with_domain_and_threads(
    params: &Params,
    domain: MatrixDomain,
    u: &[Rq],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    proof: &Proof,
    threads: usize,
) -> bool {
    // Structural checks
    if u.len() != params.kappa2
        || bout.len() != params.r
        || bin.len() != params.m
        || proof.t.len() != params.r
        || proof.t.iter().any(|ti| ti.len() != params.kappa)
        || proof.w.len() != params.r
        || proof.z.len() != params.m
        || params.linf_cap < 0
    {
        return false;
    }

    // Canonicality check: every received coefficient in `t` and `w` must satisfy `< P`,
    // ensuring injectivity of base-256 decomposition `Dig` on `R_q`.
    if !proof.t.iter().all(|ti| ti.iter().all(is_canonical_rq))
        || !proof.w.iter().all(is_canonical_rq)
    {
        return false;
    }

    // 1. B * Dig(t) == u (parallelized over chunks)
    let u_check = match domain {
        MatrixDomain::Coeff => outer_commit_par(params, &proof.t, threads),
        MatrixDomain::Ntt => outer_commit_ntt_par(params, &proof.t, threads),
    };
    if u_check != u {
        return false;
    }

    // 2. Recompute challenges c_0..c_{r-1}
    let challenges = derive_challenges(params, u, &proof.t, &proof.w, bout, bin, y);

    // 3. ||z||_2^2 <= beta_sq and ||z||_inf <= linf_cap
    let cap = params.linf_cap as u64;
    let mut max_abs = 0u64;
    let mut l2_sq = 0u128;
    for poly in &proof.z {
        for &coeff in poly {
            let a = coeff.unsigned_abs();
            if a > cap {
                return false;
            }
            if a > max_abs {
                max_abs = a;
            }
            let sq = (a as u128) * (a as u128);
            match l2_sq.checked_add(sq) {
                Some(next) if next <= params.beta_sq => l2_sq = next,
                _ => return false,
            }
        }
    }

    // 4. A0 * z == sum_i c_i * (t_i - 128 * A0 * J)
    let (lhs_a, bias_a) = match domain {
        MatrixDomain::Coeff => matvec_a0_z_and_bias_par(params, &proof.z, max_abs, threads),
        MatrixDomain::Ntt => matvec_a0_z_and_bias_ntt_par(params, &proof.z, threads),
    };
    let mut rhs_a = vec![[F::ZERO; D]; params.kappa];
    for i in 0..params.r {
        let ci = &challenges[i];
        for row in 0..params.kappa {
            let shifted = proof.t[i][row].sub(&bias_a[row]);
            ci.mac_rq_into(&shifted, &mut rhs_a[row]);
        }
    }
    if lhs_a != rhs_a {
        return false;
    }

    // 5. <z, bin> == sum_i c_i * (w_i - 128 * <J, bin>)
    let (lhs_w, bias_w) = inner_z_bin_and_bias_par(&proof.z, bin, max_abs, threads);
    let mut rhs_w = [F::ZERO; D];
    for (ci, wi) in challenges.iter().zip(proof.w.iter()) {
        let shifted = wi.sub(&bias_w);
        ci.mac_rq_into(&shifted, &mut rhs_w);
    }
    if lhs_w != rhs_w {
        return false;
    }

    // 6. sum_i bout[i] * w_i == y
    let mut y_check = [F::ZERO; D];
    for (bi, wi) in bout.iter().zip(proof.w.iter()) {
        bi.mac_into(wi, &mut y_check);
    }
    Rq(y_check) == *y
}

/// Sequential reference verifier used to verify bit-identity of the parallel path.
#[cfg(test)]
fn verify_seq(
    params: &Params,
    u: &[Rq],
    bout: &[Rq],
    bin: &[Rq],
    y: &Rq,
    proof: &Proof,
) -> bool {
    if u.len() != params.kappa2
        || bout.len() != params.r
        || bin.len() != params.m
        || proof.t.len() != params.r
        || proof.t.iter().any(|ti| ti.len() != params.kappa)
        || proof.w.len() != params.r
        || proof.z.len() != params.m
        || params.linf_cap < 0
    {
        return false;
    }

    if !proof.t.iter().all(|ti| ti.iter().all(is_canonical_rq))
        || !proof.w.iter().all(is_canonical_rq)
    {
        return false;
    }

    // 1. B * Dig(t) == u
    if outer_commit(params, &proof.t) != u {
        return false;
    }

    // 2. Recompute challenges c_0..c_{r-1}
    let challenges = derive_challenges(params, u, &proof.t, &proof.w, bout, bin, y);

    // 3. ||z||_2^2 <= beta_sq and ||z||_inf <= linf_cap
    let cap = params.linf_cap as u64;
    let mut max_abs = 0u64;
    let mut l2_sq = 0u128;
    for poly in &proof.z {
        for &coeff in poly {
            let a = coeff.unsigned_abs();
            if a > cap {
                return false;
            }
            if a > max_abs {
                max_abs = a;
            }
            let sq = (a as u128) * (a as u128);
            match l2_sq.checked_add(sq) {
                Some(next) if next <= params.beta_sq => l2_sq = next,
                _ => return false,
            }
        }
    }

    // 4. A0 * z == sum_i c_i * (t_i - 128 * A0 * J)
    let center_j = vec![[PIXEL_CENTER as u8; D]; params.m];
    let bias_a = inner_commit(params, &center_j);
    let key_a = Aes128Key::from_seed(params.seed_a);
    let mut lhs_a = vec![[F::ZERO; D]; params.kappa];
    for (col, zj) in proof.z.iter().enumerate() {
        for row in 0..params.kappa {
            let a_rc = key_a.expand_ring_elt(row, col);
            mac_signed_rq(&a_rc, zj, max_abs, &mut lhs_a[row]);
        }
    }
    let mut rhs_a = vec![[F::ZERO; D]; params.kappa];
    for i in 0..params.r {
        let ci = &challenges[i];
        for row in 0..params.kappa {
            let shifted = proof.t[i][row].sub(&bias_a[row]);
            ci.mac_rq_into(&shifted, &mut rhs_a[row]);
        }
    }
    if lhs_a != rhs_a {
        return false;
    }

    // 5. <z, bin> == sum_i c_i * (w_i - 128 * <J, bin>)
    let bias_w = inner_product_chunk(&center_j, bin);
    let mut lhs_w = [F::ZERO; D];
    for (zj, bj) in proof.z.iter().zip(bin.iter()) {
        mac_signed_rq(bj, zj, max_abs, &mut lhs_w);
    }
    let mut rhs_w = [F::ZERO; D];
    for (ci, wi) in challenges.iter().zip(proof.w.iter()) {
        let shifted = wi.sub(&bias_w);
        ci.mac_rq_into(&shifted, &mut rhs_w);
    }
    if lhs_w != rhs_w {
        return false;
    }

    // 6. sum_i bout[i] * w_i == y
    let mut y_check = [F::ZERO; D];
    for (bi, wi) in bout.iter().zip(proof.w.iter()) {
        bi.mac_into(wi, &mut y_check);
    }
    Rq(y_check) == *y
}

/// Component-wise serialized proof size breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofSize {
    pub t_bytes: usize,
    pub w_bytes: usize,
    pub z_bytes: usize,
    pub z_bits_per_coeff: usize,
    pub total_bytes: usize,
}

/// Serialized proof size breakdown:
/// - `t` and `w` at 8 bytes per coefficient (`D * 8 = 512` bytes per ring element),
/// - `z` bit-packed at `ceil(log2(2 * max|z| + 1))` bits per coefficient.
pub fn proof_size_breakdown(proof: &Proof) -> ProofSize {
    let t_ring_elts: usize = proof.t.iter().map(Vec::len).sum();
    let t_bytes = t_ring_elts * D * 8;
    let w_bytes = proof.w.len() * D * 8;

    let (max_abs, _) = z_norms(&proof.z);
    let alphabet = 2u128 * (max_abs as u128) + 1;
    let z_bits_per_coeff = (128 - (alphabet - 1).leading_zeros()) as usize;
    let z_bits = proof.z.len() * D * z_bits_per_coeff;
    let z_bytes = z_bits.div_ceil(8);

    ProofSize {
        t_bytes,
        w_bytes,
        z_bytes,
        z_bits_per_coeff,
        total_bytes: t_bytes + w_bytes + z_bytes,
    }
}

/// Total serialized proof size in bytes.
pub fn proof_bytes(proof: &Proof) -> usize {
    proof_size_breakdown(proof).total_bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{public_ring_elt, splitmix64};

    fn sample_witness(n_ring: usize, mut seed: u64) -> Vec<[u8; D]> {
        (0..n_ring)
            .map(|_| {
                let mut elem = [0u8; D];
                for c in &mut elem {
                    *c = (splitmix64(&mut seed) >> 56) as u8;
                }
                elem
            })
            .collect()
    }

    fn sample_rq_vec(len: usize, seed: u64, row: usize) -> Vec<Rq> {
        (0..len).map(|col| public_ring_elt(seed, row, col)).collect()
    }

    struct Fixture {
        params: Params,
        f: Vec<[u8; D]>,
        bout: Vec<Rq>,
        bin: Vec<Rq>,
        u: Vec<Rq>,
        t: Vec<Vec<Rq>>,
        y: Rq,
        proof: Proof,
    }

    fn build_fixture(kappa: usize, kappa2: usize, m: usize, r: usize) -> Fixture {
        let (beta_sq, linf_cap) = Params::worst_case_bounds(m, r);
        let params = Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: 0xA0_1234,
            seed_b: 0xB0_5678,
            beta_sq,
            linf_cap,
        };
        let f = sample_witness(m * r, 0xCAFE_BABE);
        let bout = sample_rq_vec(r, 0x1111, 0);
        let bin = sample_rq_vec(m, 0x2222, 1);
        let (u, t) = commit(&params, &f);
        let y = eval(&params, &f, &bout, &bin);
        let proof = prove(&params, &u, &f, &t, &bout, &bin, &y);
        Fixture { params, f, bout, bin, u, t, y, proof }
    }

    /// The CRT-NTT inner commitments and the byte commitment equal the reference commitments for
    /// ranks with and without a ragged row tail, full bytes, partial column blocks and several
    /// thread counts.
    #[test]
    fn crt2_byte_commitment_matches_schoolbook() {
        for (kappa, m, r) in [
            (5usize, 64usize, 3usize),
            (12, 128, 5),
            (17, 96, 7),
            (18, 256, 2),
            (20, 64, 9),
            (12, 576, 17),
            (17, 1100, 3),
        ] {
            let params = Params { kappa, kappa2: 6, m, r, seed_a: 0xA1, seed_b: 0xB2, beta_sq: 0, linf_cap: 0 };
            let f = sample_witness(m * r, 0x5EED ^ kappa as u64 ^ (m as u64));
            let (_, t) = commit_with_threads(&params, &f, 1);
            let (u_n, t_n) = commit_ntt_with_threads(&params, &f, 1);
            let key_coeff = MatrixDomain::Coeff.key_from_seed(params.seed_a);
            #[cfg(target_arch = "aarch64")]
            assert!(
                inner_commits_crt2_per_block(&params, MatrixDomain::Coeff, &f, 3, false) == t,
                "kappa {kappa} m {m}: per-block path"
            );
            assert!(
                inner_commits_crt2_panel_portable(&params, MatrixDomain::Coeff, &key_coeff, &f, 3, false) == t,
                "kappa {kappa} m {m}: portable panel"
            );
            for threads in [1usize, 3, 16] {
                assert!(inner_commits_crt2(&params, &f, threads) == t, "kappa {kappa} m {m}: inner");
                assert!(commit_u8_crt2_ntt(&params, &f, threads) == (u_n.clone(), t_n.clone()), "kappa {kappa} m {m}: ntt");
            }
            crate::simd::with_no_avx512_env(Some("1"), || {
                assert!(inner_commits_crt2(&params, &f, 4) == t, "kappa {kappa} m {m}: no-avx512");
                assert!(commit_u8_crt2_ntt(&params, &f, 4) == (u_n.clone(), t_n.clone()), "kappa {kappa} m {m}: no-avx512 ntt");
            });
        }

        // Extreme all-0 and all-255 witnesses across >512 columns (`CRT2_FLUSH_COLS` boundary).
        let p_ext = Params { kappa: 15, kappa2: 6, m: 576, r: 19, seed_a: 0xA5, seed_b: 0xB5, beta_sq: 0, linf_cap: 0 };
        for val in [0u8, 255u8] {
            let f_ext = vec![[val; D]; p_ext.m * p_ext.r];
            let (_, t_ref) = commit_with_threads(&p_ext, &f_ext, 1);
            assert!(inner_commits_crt2(&p_ext, &f_ext, 16) == t_ref, "extreme byte {val}");
        }

        // Verify stage spans populate under `vtime` without affecting commitments.
        let params = Params { kappa: 17, kappa2: 6, m: 512, r: 68, seed_a: 0xA9, seed_b: 0xB9, beta_sq: 0, linf_cap: 0 };
        let f = sample_witness(params.m * params.r, 0x51A6_E001);
        let (u_ref, t_ref) = commit_ntt_with_threads(&params, &f, 4);
        crate::vtime::start();
        let (u_got, t_got) = commit_u8_crt2_ntt(&params, &f, 16);
        let rows = crate::vtime::take();
        assert!(u_got == u_ref && t_got == t_ref, "byte commitment mismatch");
        for key in ["crt2_inner", "crt2_a_exp", "crt2_work", "crt2_z_fwd", "crt2_mac", "crt2_flush", "crt2_outer"] {
            assert!(rows.iter().any(|(k, _)| k == key), "missing stage span {key} in {rows:?}");
        }
    }

    #[test]
    fn a64_commit_kernels_default_and_selectable() {
        if std::env::var_os("ZKD_A64_COMMIT_KERNELS").is_none() {
            assert_eq!(a64_commit_kernels_mask(), A64_DEFAULT_MASK, "default AArch64 kernel set");
        }
        assert_eq!(parse_a64_commit_kernels("none"), 0);
        assert_eq!(parse_a64_commit_kernels("rq_ntt,byte_panel+bits_neon,transpose"), A64_K_ALL);
        assert_eq!(parse_a64_commit_kernels("all"), A64_K_ALL);

        let saved = a64_commit_kernels_mask();
        let params = Params { kappa: 13, kappa2: 6, m: 576, r: 9, seed_a: 0xC1, seed_b: 0xD2, beta_sq: 0, linf_cap: 0 };
        let f = sample_witness(params.m * params.r, 0xA640_0001);
        let masks: Vec<u64> = (0..params.m * params.r)
            .map(|idx| (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();

        set_a64_commit_kernels_mask(0);
        let ref_u8 = commit_u8_crt2_ntt(&params, &f, 3);
        let (ref_bu, ref_bt, _, _) = commit_bits_col_masks_ntt_with_timings(&params, &masks, 3);

        for mask in [A64_K_RQ_NTT, A64_K_BYTE_PANEL, A64_K_BITS_NEON, A64_K_TRANSPOSE, A64_K_ALL] {
            set_a64_commit_kernels_mask(mask);
            assert!(commit_u8_crt2_ntt(&params, &f, 3) == ref_u8, "mask 0x{mask:02x} u8 mismatch");
            let (bu, bt, _, _) = commit_bits_col_masks_ntt_with_timings(&params, &masks, 3);
            assert!(bu == ref_bu && bt == ref_bt, "mask 0x{mask:02x} bits mismatch");
        }
        set_a64_commit_kernels_mask(saved);
    }

    #[test]
    fn completeness_commit_and_proof_size() {
        let fx = build_fixture(4, 6, 32, 16);
        assert!(verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &fx.proof));
        for i in 0..fx.params.r {
            let chunk = &fx.f[i * fx.params.m..(i + 1) * fx.params.m];
            assert!(fx.t[i] == inner_commit(&fx.params, chunk), "inner mismatch at chunk {i}");
        }
        assert!(fx.u == outer_commit(&fx.params, &fx.t), "outer commitment mismatch");

        // Also check non-power-of-two dimensions.
        let fx2 = build_fixture(5, 3, 13, 7);
        assert!(verify(&fx2.params, &fx2.u, &fx2.bout, &fx2.bin, &fx2.y, &fx2.proof));

        // Proof size breakdown formula.
        let mut z = vec![[0i64; D]; 4];
        z[0][0] = -3;
        let p = Proof {
            t: vec![vec![Rq::zero(); 2]; 3],
            w: vec![Rq::zero(); 3],
            z,
        };
        let ps = proof_size_breakdown(&p);
        assert_eq!((ps.t_bytes, ps.w_bytes, ps.z_bytes, ps.z_bits_per_coeff), (3072, 1536, 96, 3));
        assert_eq!(ps.total_bytes, 3072 + 1536 + 96);
        assert_eq!(proof_bytes(&p), ps.total_bytes);

        let mut z2 = vec![[0i64; D]; 4];
        z2[0][0] = 4;
        let p2 = Proof { t: p.t.clone(), w: p.w.clone(), z: z2 };
        let ps2 = proof_size_breakdown(&p2);
        assert_eq!((ps2.z_bits_per_coeff, ps2.z_bytes, proof_bytes(&p2)), (4, 128, 3072 + 1536 + 128));
    }

    #[test]
    fn rejects_tampered_proof_fields_and_malformed_lengths() {
        let fx = build_fixture(4, 5, 32, 16);

        let mut bad_y = fx.y;
        bad_y.0[0] = bad_y.0[0].add(F::ONE);
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &bad_y, &fx.proof));

        let mut bad_t = fx.proof.clone();
        bad_t.t[5][2].0[17] = bad_t.t[5][2].0[17].add(F::ONE);
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_t));

        let mut bad_w = fx.proof.clone();
        bad_w.w[3].0[9] = bad_w.w[3].0[9].add(F::ONE);
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_w));

        let mut bad_z = fx.proof.clone();
        bad_z.z[7][3] += 1;
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_z));

        let mut short_t = fx.proof.clone();
        short_t.t.pop();
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &short_t));

        let mut short_w = fx.proof.clone();
        short_w.w.pop();
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &short_w));

        let mut short_z = fx.proof.clone();
        short_z.z.pop();
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &short_z));
    }

    #[test]
    fn rejects_z_exceeding_norm_bound() {
        let fx = build_fixture(4, 5, 32, 16);
        assert!(verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &fx.proof));

        // Prove under a tight l2 bound (loose linf_cap) so challenges and linear checks 1, 4, 5, 6
        // match between prover and verifier, isolating check 3's l2 rejection.
        let mut tight_l2 = fx.params.clone();
        tight_l2.beta_sq = 1;
        let proof_l2 = prove(&tight_l2, &fx.u, &fx.f, &fx.t, &fx.bout, &fx.bin, &fx.y);
        assert!(z_norms(&proof_l2.z).1 > 1);
        assert!(!verify(&tight_l2, &fx.u, &fx.bout, &fx.bin, &fx.y, &proof_l2));

        // Prove under a tight linf_cap (loose beta_sq) to isolate check 3's l_inf rejection.
        let mut tight_inf = fx.params.clone();
        tight_inf.linf_cap = 1;
        let proof_inf = prove(&tight_inf, &fx.u, &fx.f, &fx.t, &fx.bout, &fx.bin, &fx.y);
        assert!(z_norms(&proof_inf.z).0 > 1);
        assert!(!verify(&tight_inf, &fx.u, &fx.bout, &fx.bin, &fx.y, &proof_inf));
    }

    #[test]
    fn changing_beta_sq_changes_challenges() {
        let fx = build_fixture(4, 5, 32, 16);
        let c1 = derive_challenges(
            &fx.params,
            &fx.u,
            &fx.proof.t,
            &fx.proof.w,
            &fx.bout,
            &fx.bin,
            &fx.y,
        );

        let mut p_beta = fx.params.clone();
        p_beta.beta_sq = p_beta.beta_sq.wrapping_add(1);
        let c2 = derive_challenges(
            &p_beta,
            &fx.u,
            &fx.proof.t,
            &fx.proof.w,
            &fx.bout,
            &fx.bin,
            &fx.y,
        );
        assert_ne!(c1, c2, "changing beta_sq must change derived challenges");

        let mut p_inf = fx.params.clone();
        p_inf.linf_cap += 1;
        let c3 = derive_challenges(
            &p_inf,
            &fx.u,
            &fx.proof.t,
            &fx.proof.w,
            &fx.bout,
            &fx.bin,
            &fx.y,
        );
        assert_ne!(c1, c3, "changing linf_cap must change derived challenges");
    }

    #[test]
    fn rejects_non_canonical_proof_coefficients() {
        let fx = build_fixture(4, 5, 32, 16);

        // Replace a `t` coefficient with non-canonical `x + P` (x < 2^32).
        let x_t: u64 = 12_345;
        assert!(x_t < (1u64 << 32));
        let mut bad_t = fx.proof.clone();
        bad_t.t[2][1].0[7] = F(x_t + P);
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_t));
        assert!(!verify_seq(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_t));

        // Even if `u` and `z` are recomputed consistently on non-canonical `t` (so checks 1..=6
        // would otherwise pass modulo P), the canonicality check must still reject.
        let f_zero = vec![[0u8; D]; fx.params.n_ring()];
        let (u_zero, mut t_noncanon) = commit(&fx.params, &f_zero);
        let y_zero = eval(&fx.params, &f_zero, &fx.bout, &fx.bin);
        assert_eq!(t_noncanon[0][0].0[0], F::ZERO);
        t_noncanon[0][0].0[0] = F(P); // x = 0 < 2^32, congruent to 0 mod P
        let u_noncanon = outer_commit(&fx.params, &t_noncanon);
        assert!(u_noncanon != u_zero);
        let proof_noncanon = prove(
            &fx.params,
            &u_noncanon,
            &f_zero,
            &t_noncanon,
            &fx.bout,
            &fx.bin,
            &y_zero,
        );
        assert!(!verify(&fx.params, &u_noncanon, &fx.bout, &fx.bin, &y_zero, &proof_noncanon));
        assert!(!verify_seq(&fx.params, &u_noncanon, &fx.bout, &fx.bin, &y_zero, &proof_noncanon));

        // Non-canonical `w` coefficient (`x + P`, x < 2^32) must also be rejected.
        let x_w: u64 = 7;
        let mut bad_w = fx.proof.clone();
        bad_w.w[1].0[3] = F(x_w + P);
        assert!(!verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_w));
        assert!(!verify_seq(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_w));
    }

    #[test]
    fn signed_and_challenge_helpers_match_reference() {
        // Negative mapping: x < 0 -> P - |x|
        let poly = [-1i64, -2, 0, 1, 2, -123456, 123456, i64::MIN];
        let mut full = [0i64; D];
        full[..poly.len()].copy_from_slice(&poly);
        let rq = signed_to_rq(&full);
        assert_eq!(rq.0[0], F(P - 1));
        assert_eq!(rq.0[1], F(P - 2));
        assert_eq!(rq.0[2], F::ZERO);
        assert_eq!(rq.0[3], F::ONE);
        assert_eq!(rq.0[4], F(2));
        assert_eq!(rq.0[5], F(P - 123456));
        assert_eq!(rq.0[6], F(123456));
        assert_eq!(rq.0[7], F(P - (1u64 << 63)));

        // Challenge::mac_rq_into matches Challenge::to_rq().mac_into over {-2, -1, 0, 1, 2}
        let mut st = 0x5555_aaaa_1234_5678u64;
        for case in 0..32 {
            let mut coeffs = [0i8; D];
            for c in &mut coeffs {
                *c = ((splitmix64(&mut st) % 5) as i8) - 2;
            }
            let ch = Challenge(coeffs);
            let x = public_ring_elt(0x9999, case, 0);
            let mut a1 = [F::ZERO; D];
            let mut a2 = [F::ZERO; D];
            ch.mac_rq_into(&x, &mut a1);
            ch.to_rq().mac_into(&x, &mut a2);
            assert_eq!(a1, a2);

            // mac_signed_lazy matches mac_into(&signed_to_rq(z))
            let mut z = [0i64; D];
            for zk in &mut z {
                let raw = splitmix64(&mut st) as i64;
                *zk = raw >> 20; // signed values spanning ~[-2^43, 2^43]
            }
            let mut b1 = [F::ZERO; D];
            let mut b2 = [F::ZERO; D];
            mac_signed_lazy(&x, &z, &mut b1);
            x.mac_into(&signed_to_rq(&z), &mut b2);
            assert_eq!(b1, b2);
        }
    }

    #[test]
    fn parallel_verify_matches_sequential_bit_identically() {
        let fx = build_fixture(5, 6, 47, 23);
        let (max_abs, _) = z_norms(&fx.proof.z);

        // Bit-identical intermediate vectors across multiple thread counts.
        let u_seq = outer_commit(&fx.params, &fx.proof.t);
        let center_j = vec![[PIXEL_CENTER as u8; D]; fx.params.m];
        let direct_bias_a = inner_commit(&fx.params, &center_j);
        let direct_bias_w = inner_product_chunk(&center_j, &fx.bin);
        let (lhs_a_seq, bias_a_seq) = matvec_a0_z_and_bias_par(&fx.params, &fx.proof.z, max_abs, 1);
        let (lhs_w_seq, bias_w_seq) = inner_z_bin_and_bias_par(&fx.proof.z, &fx.bin, max_abs, 1);
        assert!(bias_a_seq == direct_bias_a, "factored 128*A0*J mismatch");
        assert!(bias_w_seq == direct_bias_w, "factored 128*<J,bin> mismatch");

        for th in [1usize, 2, 3, 7, 16] {
            assert!(outer_commit_par(&fx.params, &fx.proof.t, th) == u_seq, "outer th={th}");
            let (lhs_a, bias_a) = matvec_a0_z_and_bias_par(&fx.params, &fx.proof.z, max_abs, th);
            let (lhs_w, bias_w) = inner_z_bin_and_bias_par(&fx.proof.z, &fx.bin, max_abs, th);
            assert_eq!(lhs_a, lhs_a_seq, "a0*z th={th}");
            assert!(bias_a == bias_a_seq, "bias_a th={th}");
            assert_eq!(lhs_w, lhs_w_seq, "<z,bin> th={th}");
            assert!(bias_w == bias_w_seq, "bias_w th={th}");
            assert_eq!(
                verify_with_threads(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &fx.proof, th),
                verify_seq(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &fx.proof),
                "verify valid th={th}"
            );
        }
        assert!(verify_seq(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &fx.proof));

        // Extreme constant images (all-0 -> -128, all-255 -> +127, all-128 -> 0).
        for pixel_val in [0u8, 128u8, 255u8] {
            let f_const = vec![[pixel_val; D]; fx.params.n_ring()];
            let (u, t) = commit(&fx.params, &f_const);
            let y = eval(&fx.params, &f_const, &fx.bout, &fx.bin);
            let proof = prove(&fx.params, &u, &f_const, &t, &fx.bout, &fx.bin, &y);
            if pixel_val == 128 {
                assert_eq!(z_norms(&proof.z), (0, 0), "all-128 image must center to zero z");
            }
            assert!(verify(&fx.params, &u, &fx.bout, &fx.bin, &y, &proof));
            assert!(verify_seq(&fx.params, &u, &fx.bout, &fx.bin, &y, &proof));
        }

        // Also confirm agreement on tampered proofs (checks 1, 4, 5, 6).
        let mut bad_t = fx.proof.clone();
        bad_t.t[10][2].0[5] = bad_t.t[10][2].0[5].add(F::ONE);
        assert_eq!(
            verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_t),
            verify_seq(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_t)
        );
        let mut bad_z = fx.proof.clone();
        bad_z.z[19][11] -= 1;
        assert_eq!(
            verify(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_z),
            verify_seq(&fx.params, &fx.u, &fx.bout, &fx.bin, &fx.y, &bad_z)
        );
    }

    #[test]
    fn twenty_random_instances_satisfy_honest_bounds() {
        // Honest bounds must be strictly tighter than deterministic worst-case at realistic sizes.
        let (hb_sq, hb_inf) = Params::honest_bounds(8192, 172);
        let (wc_sq, wc_inf) = Params::worst_case_bounds(8192, 172);
        assert!(hb_sq < wc_sq);
        assert!(hb_inf < wc_inf);

        // Use (m=16, r=64) so both honest bounds sit strictly inside the non-trivial tail regime.
        let (m, r) = (16, 64);
        let (beta_sq, linf_cap) = Params::honest_bounds(m, r);
        let (wc_test_sq, wc_test_inf) = Params::worst_case_bounds(m, r);
        assert!(beta_sq < wc_test_sq, "beta_sq should be strictly tighter than worst-case");
        assert!(linf_cap < wc_test_inf, "linf_cap should be strictly tighter than worst-case");

        for inst in 0..20u64 {
            let params = Params {
                kappa: 4,
                kappa2: 5,
                m,
                r,
                seed_a: 0xA0_0000 + inst,
                seed_b: 0xB0_0000 + inst,
                beta_sq,
                linf_cap,
            };
            let f = sample_witness(m * r, 0x1234_5678 ^ (inst.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let bout = sample_rq_vec(r, 0x3000 + inst, 0);
            let bin = sample_rq_vec(m, 0x4000 + inst, 1);
            let (u, t) = commit(&params, &f);
            let y = eval(&params, &f, &bout, &bin);
            let proof = prove(&params, &u, &f, &t, &bout, &bin, &y);
            let (max_abs, l2_sq) = z_norms(&proof.z);
            assert!(max_abs <= linf_cap as u64, "inst={inst}: max_abs={max_abs} > {linf_cap}");
            assert!(l2_sq <= beta_sq, "inst={inst}: l2_sq={l2_sq} > {beta_sq}");
            assert!(verify(&params, &u, &bout, &bin, &y, &proof), "inst={inst} verify failed");
        }

        // Worst-case extreme pixel values (all-0 -> -128, all-255 -> +127) also satisfy honest_bounds.
        let params = Params {
            kappa: 4,
            kappa2: 5,
            m,
            r,
            seed_a: 0xA0_EEEE,
            seed_b: 0xB0_FFFF,
            beta_sq,
            linf_cap,
        };
        let bout = sample_rq_vec(r, 0x5111, 0);
        let bin = sample_rq_vec(m, 0x5222, 1);
        for pixel_val in [0u8, 255u8] {
            let f = vec![[pixel_val; D]; m * r];
            let (u, t) = commit(&params, &f);
            let y = eval(&params, &f, &bout, &bin);
            let proof = prove(&params, &u, &f, &t, &bout, &bin, &y);
            assert!(
                verify(&params, &u, &bout, &bin, &y, &proof),
                "extreme pixel {pixel_val} failed honest_bounds"
            );
        }
    }

    #[test]
    fn commit_bits_matches_commit_exact_across_geometries_and_threads() {
        let mut seed = 0xB17C_0001u64;
        for &(kappa, kappa2, m, r) in &[
            (4usize, 5usize, 1usize, 3usize),
            (5, 6, 8, 7),
            (7, 4, 32, 19),
            (3, 2, 4, 130),
            (15, 6, 1100, 3),
            (16, 2, 70, 5),
        ] {
            let (beta_sq, linf_cap) = Params::honest_bounds(m, r);
            let params = Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0xA0_B170 + m as u64,
                seed_b: 0xB0_B170 + r as u64,
                beta_sq,
                linf_cap,
            };

            // Test random binary, all-zero, all-one, and sparse-with-zero-tail patterns.
            let rand_bits: Vec<[u8; D]> = (0..m * r)
                .map(|_| {
                    let mut p = [0u8; D];
                    for c in &mut p {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        *c = ((seed >> 63) & 1) as u8;
                    }
                    p
                })
                .collect();
            let zeros = vec![[0u8; D]; m * r];
            let ones = vec![[1u8; D]; m * r];
            let mut sparse = vec![[0u8; D]; m * r];
            sparse[0][0] = 1;
            sparse[0][63] = 1;
            if m * r > 1 {
                sparse[m * r - 1][31] = 1;
            }

            for (case_idx, f_bits) in [&rand_bits, &zeros, &ones, &sparse].into_iter().enumerate() {
                let (u_ref, t_ref) = commit_with_threads(&params, f_bits, 1);
                let (u_ntt_ref, t_ntt_ref) = commit_ntt_with_threads(&params, f_bits, 1);
                let mut col_masks = vec![0u64; m * r];
                for i in 0..r {
                    for col in 0..m {
                        col_masks[col * r + i] = pack_binary_poly(&f_bits[i * m + col]);
                    }
                }
                let key_coeff = MatrixDomain::Coeff.key_from_seed(params.seed_a);
                let t_port: Vec<Vec<Rq>> =
                    inner_bits_col_masks_crt2_portable(&params, MatrixDomain::Coeff, &key_coeff, &col_masks, 3)
                        .into_iter()
                        .map(|ti| ti.into_iter().map(Rq).collect())
                        .collect();
                assert!(t_port == t_ref, "portable bits mismatch (m={m} r={r} case={case_idx})");
                for &th in &[1usize, 2, 3, 7, 16] {
                    let (u_got, t_got) = commit_bits_with_threads(&params, f_bits, th);
                    assert!(
                        u_got == u_ref,
                        "commit_bits u mismatch (m={m} r={r} case={case_idx} th={th})"
                    );
                    assert!(
                        t_got == t_ref,
                        "commit_bits t mismatch (m={m} r={r} case={case_idx} th={th})"
                    );
                    let (u_cm, t_cm, _, _) =
                        commit_bits_col_masks_with_timings(&params, &col_masks, th);
                    assert!(u_cm == u_ref);
                    assert!(t_cm == t_ref);
                    let (u_ntt, t_ntt, _, _) =
                        commit_bits_col_masks_ntt_with_timings(&params, &col_masks, th);
                    assert!(u_ntt == u_ntt_ref, "ntt bits u mismatch (m={m} r={r} case={case_idx} th={th})");
                    assert!(t_ntt == t_ntt_ref, "ntt bits t mismatch (m={m} r={r} case={case_idx} th={th})");
                    // The CRT-NTT inner path directly (whatever the default dispatch).
                    let t_crt: Vec<Vec<Rq>> =
                        inner_bits_col_masks_crt2_with_domain(&params, MatrixDomain::Coeff, &col_masks, th)
                            .into_iter()
                            .map(|ti| ti.into_iter().map(Rq).collect())
                            .collect();
                    assert!(t_crt == t_ref, "crt2 t mismatch (m={m} r={r} case={case_idx} th={th})");
                }

                // Verify AVX-512 vs AVX2/scalar parity for both commit and response folding.
                crate::simd::with_no_avx512_env(Some("1"), || {
                    let (u_no512, t_no512, _, _) =
                        commit_bits_col_masks_with_timings(&params, &col_masks, 2);
                    assert!(u_no512 == u_ref);
                    assert!(t_no512 == t_ref);
                });

                // Verify `prove_bits_col_masks_with_threads` and `fold_bits_col_masks_par`
                // (centered/uncentered, CT/non-CT, AVX-512/fallback) match references bit-for-bit.
                let mut xof = Shake256::new();
                xof.absorb(b"col-masks-prove-test");
                xof.absorb(&(m as u64).to_le_bytes());
                xof.absorb(&(r as u64).to_le_bytes());
                xof.absorb(&(case_idx as u64).to_le_bytes());
                let sample_rq = |x: &mut Shake256| -> Rq {
                    let mut coeffs = [F::ZERO; D];
                    for c in &mut coeffs {
                        let mut buf = [0u8; 8];
                        x.squeeze(&mut buf);
                        *c = F::from_u64(u64::from_le_bytes(buf) % P);
                    }
                    Rq(coeffs)
                };
                let bout: Vec<Rq> = (0..r).map(|_| sample_rq(&mut xof)).collect();
                let bin: Vec<Rq> = (0..m).map(|_| sample_rq(&mut xof)).collect();
                let mut y = Rq::zero();
                for i in 0..r {
                    let wi = inner_product_chunk(&f_bits[i * m..(i + 1) * m], &bin);
                    y = y.add(&bout[i].mul(&wi));
                }
                let pf_ref = prove_with_threads(&params, &u_ref, f_bits, &t_ref, &bout, &bin, &y, 1);
                for &th in &[1usize, 3] {
                    let pf_cm = prove_bits_col_masks_with_threads(
                        &params, &u_ref, &col_masks, &t_ref, &bout, &bin, &y, th,
                    );
                    assert!(pf_cm.w == pf_ref.w);
                    assert_eq!(pf_cm.z, pf_ref.z);
                }

                let ch = derive_challenges(&params, &u_ref, &t_ref, &pf_ref.w, &bout, &bin, &y);
                let mut z_uncentered_ref = vec![[0i64; D]; m];
                for i in 0..r {
                    for col in 0..m {
                        let poly_i16 = f_bits[i * m + col].map(|b| b as i16);
                        ch[i].mac_signed_i16_into(&poly_i16, &mut z_uncentered_ref[col]);
                    }
                }
                for &ct in &[false, true] {
                    for &th in &[1usize, 3] {
                        let z_got = fold_bits_col_masks_par(&col_masks, m, r, &ch, false, ct, th);
                        assert_eq!(z_got, z_uncentered_ref);
                        let z_c = fold_bits_col_masks_par(&col_masks, m, r, &ch, true, ct, th);
                        assert_eq!(z_c, pf_ref.z);
                    }
                    crate::simd::with_no_avx512_env(Some("1"), || {
                        let z_no512 = fold_bits_col_masks_par(&col_masks, m, r, &ch, false, ct, 2);
                        assert_eq!(z_no512, z_uncentered_ref);
                    });
                }
            }
        }
    }

    /// Stress-test `fold_bits_col_masks_par` across non-multiple-of-16 column counts, multi-block
    /// `r > 255` (`i16` flush boundary), maximal `l1 = 128` challenges (`i8` split path), all-0 /
    /// all-1 masks, centered/uncentered, CT/non-CT, and AVX-512 vs `ZKD_NO_AVX512=1`.
    #[test]
    fn fold_bits_col_masks_fast_matches_reference_edge_cases() {
        for &(m, r, all_ones) in &[(1usize, 1usize, true), (15, 7, false), (17, 260, true), (130, 172, false)] {
            let mut s = 0xD1B5_4A32_D192_ED03u64 ^ ((m as u64) << 16) ^ (r as u64);
            let col_masks: Vec<u64> = (0..m * r)
                .map(|idx| {
                    if all_ones {
                        match idx % 6 {
                            0 => 0,
                            1 => 1u64 << (idx % D),
                            _ => u64::MAX,
                        }
                    } else {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        s
                    }
                })
                .collect();
            let ch: Vec<Challenge> = (0..r)
                .map(|i| {
                    let mut c = [0i8; D];
                    if i % 7 == 0 {
                        // Maximal l1 = 128: every coefficient is ±2 (exercises i8 split path).
                        for (k, x) in c.iter_mut().enumerate() {
                            *x = if (k + i) % 2 == 0 { 2 } else { -2 };
                        }
                    } else {
                        for x in &mut c {
                            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            *x = ((s >> 60) % 5) as i8 - 2;
                        }
                    }
                    Challenge(c)
                })
                .collect();

            // Scalar reference via `fold_col_bits_scalar`.
            let mut c_dbl = vec![[0i32; 2 * D]; r];
            for (dst, c) in c_dbl.iter_mut().zip(ch.iter()) {
                for k in 0..D {
                    let v = c.0[k] as i32;
                    dst[k] = -v;
                    dst[D + k] = v;
                }
            }
            let mut z_ref = vec![[0i64; D]; m];
            for j in 0..m {
                let acc = fold_col_bits_scalar(&col_masks[j * r..(j + 1) * r], &c_dbl, true);
                for k in 0..D {
                    z_ref[j][k] = acc[k] as i64;
                }
            }
            let mut bias = [0i64; D];
            let zeros = [0u8; D];
            for c in &ch {
                c.mac_signed_centered_u8_into(&zeros, &mut bias);
            }
            let z_centered_ref: Vec<[i64; D]> = z_ref
                .iter()
                .map(|col| core::array::from_fn(|k| col[k] + bias[k]))
                .collect();

            for &ct in &[false, true] {
                for &th in &[1usize, 3] {
                    assert_eq!(
                        fold_bits_col_masks_par(&col_masks, m, r, &ch, false, ct, th),
                        z_ref,
                        "m={m} r={r} ct={ct} th={th}"
                    );
                    assert_eq!(
                        fold_bits_col_masks_par(&col_masks, m, r, &ch, true, ct, th),
                        z_centered_ref,
                        "centered m={m} r={r} ct={ct} th={th}"
                    );
                }
                crate::simd::with_no_avx512_env(Some("1"), || {
                    assert_eq!(
                        fold_bits_col_masks_par(&col_masks, m, r, &ch, false, ct, 2),
                        z_ref,
                        "m={m} r={r} ct={ct} ZKD_NO_AVX512=1"
                    );
                    assert_eq!(
                        fold_bits_col_masks_par(&col_masks, m, r, &ch, true, ct, 2),
                        z_centered_ref,
                        "centered m={m} r={r} ct={ct} ZKD_NO_AVX512=1"
                    );
                });
            }
        }
    }
}
