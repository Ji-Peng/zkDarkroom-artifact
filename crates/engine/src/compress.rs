//! Root witness builder and structured root relation compiler for crop proof compression.
//!
//! Bridges the uncompressed single-pass `F_{q^4}` crop proof (`e2e`) and the succinct Stage-1
//! crop header into the recursive linear-only folding engine (`rel` / `fold`):
//! - Encodes the root witness `Y_0 = (t_centered, w_hat, z0, z1)` of length
//!   `N_0 = 8 * kappa * r + 32 * r + 2 * m` in `Vec<[i16; 64]>`:
//!   - `t_centered`: unsigned little-endian bytes of `t` recentered by `-128` into `[-128, 127]`
//!     in `(chunk i, row a, digit d)` order;
//!   - `w_hat`: balanced base-256 digits (`decomp::dig_balanced(_, 8, 8)`) of all four base-ring
//!     partial-evaluation vectors in `(limb s, chunk i, digit d)` order;
//!   - `z0, z1`: balanced split `z = z0 + split_base * z1` (`split_base = 1024` by default).
//! - Compiles the structured root `LinearRelation` (`kappa2 + kappa_dw + kappa + 8` full-ring
//!   rows, `0` constant-term rows) using streaming AES-128-CTR matrix rows, implicit `O(log m)`
//!   quartic tensor evaluation rows, and sparse gadget rows.

use crate::bridge::{build_ring_eval_vectors_fq4, conjugate_fq4, Rq4};
use crate::challenge::{lane_honest_bounds, Challenge, CHALLENGE_OP_NORM_MAX};
use crate::codec::{self, Decoder};
use crate::decomp;
use crate::e2e::{
    self, eval_crop_transpose_bilinear_par, eval_mle_u8_par, extract_crop_from_packed, CropProof,
    CropRect, EditProof, E2E_EXT_DEGREE,
};
use crate::edit::{eval_mle_ones_ext, EditDesc};
use crate::fext::Fq4;
use crate::field::{F, P};
use crate::fold::{
    try_prove_folds_derived_with_detailed_timings, try_prove_folds_zk_derived_with_threads,
    try_prove_terminal_derived_with_threads, verify_folds_derived_with_detailed_timings_and_cache,
    verify_folds_zk_derived_with_threads_and_cache, verify_terminal_derived_with_threads_and_cache,
    FoldProveError, FoldProveStepTimings, FoldVerifyStepTimings, LevelParams, LevelProof,
    PreAbsorbedRelation, Schedule, TerminalMode, TerminalProof, ZkFoldProveStepTimings,
    ZkIncomingNormSpec, ZkLevelProof, ZkNormMaskOpening, ZkTerminalProof, ZkTerminalProveTimings,
    ZkTerminalVerifyTimings, MAX_FOLD_LEVELS, MAX_LEVEL_RANK, MAX_PROOF_BYTES, MAX_WITNESS_LEN,
};
use crate::greyhound;
use crate::jl::{self, BimodalJlParams, JL_LIFTS, JL_MAPS, JL_ROWS};
use crate::mac16::{forward_i16_slice_par, Mac16Acc, RqNtt, RqNttAcc};
use crate::mldsa;
use crate::prg::Aes128Key;
pub use crate::profile::{
    registered_camera_profile, registered_camera_profile_by_digest, registered_edit_profile,
    registered_edit_profile_by_digest, select_registered_camera_profile,
    select_registered_camera_profile_zk, select_registered_edit_profile,
    select_registered_edit_profile_for_camera, select_registered_edit_profile_zk, CameraProfile, CameraProfileId, CameraSignedMsg,
    EditKind, EditProfile, PixelFormat, ProfileId, HC_CROP_12MP_MAX_INPUT_BYTES,
    HC_CROP_30MP_MAX_INPUT_BYTES, HC_CROP_3MP_MAX_INPUT_BYTES, REGISTERED_CAMERA_PROFILE_IDS,
    REGISTERED_EDIT_PROFILE_IDS,
};
use crate::rangeproof::{
    build_col_masks_from_packed_planes, build_compact_planes_eval_vectors_fq4_par,
    compact_planes_bout_fq4,
    combine_folded_nu_evals, nu_bits_quadratic_coeffs, nu_bits_schnorr_ct_rows, overlap_weights,
    pack_compact_bit_planes_u64_par, pack_compact_planes_from_bits, prove_nu_bits_schnorr,
    verify_nu_bits_schnorr, NuBitsSchnorrLinearClaim4, NuBitsSchnorrMask4, NuBitsSchnorrProof4,
};
use crate::rel::{
    ceil_isqrt, derive_matrix_seed_256_ntt, expand_col_major_ntt_and_row_sums_par,
    expand_col_major_ntt_par, expand_row_major_ntt_par, fq4_limb_weights,
    gadget_weighted_packed_fq4_term, i64_to_f, is_canonical_rq, neg_rq, pack_fq4_scalars,
    packed_fq4_rings, CachedNttMatrix, CachedNttMatrix256, CachedRowMajorMatrix,
    CachedRowMajorMatrix256, CtRow, LinearRelation, LinearRow, MatrixDomain, PackedFq4GadgetSpec,
    PrgMatrixCache, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    build_norm_slack_ring_i16, eq_table_ext, exact_norm_num_vars, prove_edit_sc1_single_ext,
    prove_fused_range_cubic_ext, prove_fused_range_cubic_packed_ext,
    prove_masked_fused_range_cubic_ext, prove_masked_fused_range_cubic_packed_ext,
    prove_masked_sc1_ext, prove_selection_u8_single_ext, sample_fq4_from_rng,
    verify_fused_range_cubic_ext, verify_masked_fused_range_cubic_ext, verify_masked_sc1_ext,
    verify_sumcheck_ext, CubicSumcheckProof4, CubicUniSumMask4, MaskedSc1Proof4, MaskedSc2Proof4,
    StridedSelection, SumcheckProof4, Transcript, UniSumMask4,
};
use crate::xof::{shake256_tree_hash, Shake256};
use crate::zk::{self, OsRng, Shake256Rng, ZkRng};
use std::thread;
use crate::clock::Instant;

/// Pixel centering offset mapping unsigned bytes `[0, 255]` into `[-128, 127]`.
pub const PIXEL_CENTER: i64 = 128;
/// Base-256 log-base for root decompositions of `t` and `w`.
pub const BYTE_LOG_BASE: u32 = 8;
/// Digit count per 64-bit coefficient for base-256 root decompositions.
pub const BYTE_DIGITS: usize = 8;
/// Default Stage-1 response split base `b_{z,0}` for crop/image witnesses.
pub const CROP_Z_SPLIT_BASE: i64 = 1024;
/// Default Stage-1 response split base `b_{z,rem}` for binary remainder witnesses.
pub const REM_Z_SPLIT_BASE: i64 = 64;
/// Default rank `kappa_{D,w}` of the Round-1 partial-evaluation commitment matrix `D_w`.
pub const DEFAULT_KAPPA_DW: usize = 6;
/// Default rank `kappa_alg` of the zero-knowledge root algebraic mask commitment matrix `D_alg`.
pub const DEFAULT_KAPPA_ALG: usize = 6;
/// Default higher-radix Vandermonde-CRT blinding bit width `ell_b = 8` for root editor
/// commitments `u_alg` (`m = 69` at rank 6) and `v_w` (`m = 69` at rank 6).
pub const ROOT_BLIND_BITS: u32 = 8;
/// Default inner commitment rank `kappa_rem` for editor-formed remainder commitments.
pub const DEFAULT_KAPPA_REM: usize = 15;
/// Default outer commitment rank `kappa_{B,rem}` for editor-formed remainder commitments.
pub const DEFAULT_KAPPA_BREM: usize = 6;
/// Default partial-evaluation commitment rank `kappa_{D,rem}` for remainder openings.
pub const DEFAULT_KAPPA_DREM: usize = 6;
/// Affine recentering scalar `128 * sum_{d=0}^7 256^d = 0x8080_8080_8080_8080 mod P`.
pub const C_BIAS_256: F = F(0x8080_8080_8080_8080);

/// Transcript domain and output-hash domain mirroring `e2e.rs` (kept private there).
const E2E_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-e2e-crop-fq4-v3";
const E2E_W_HASH_DOMAIN: &[u8] = b"zkdrk-e2e-crop-w-v2";

/// Transcript domain and output-hash domain for the succinct compressed crop root header.
const COMPRESSED_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-nonzk-e2e-v5";
/// Transcript domain for compressed proofs of general canonical edits (crop + remainder edits).
const COMPRESSED_EDIT_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-nonzk-edit-v3";
const COMPRESSED_W_HASH_DOMAIN: &[u8] = b"zkdrk-w-pixels-v4";
/// Transcript domain for zero-knowledge compressed edit proofs.
const COMPRESSED_ZK_EDIT_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-zk-edit-v1";
/// Output pixel digest domain for zero-knowledge compressed edit proofs.
const COMPRESSED_ZK_W_HASH_DOMAIN: &[u8] = b"zkdrk-w-pixels-zk-v1";
/// Domain-separation prefix for hedging the 64-byte ZK prover seed with the statement digest.
const COMPRESSED_ZK_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-zk-hedged-rng-v1";

/// Public ring element `b_256 = C_BIAS_256 * (1 + X + ... + X^{63})` satisfying
/// `G_{256,8}(Dig_u8(x) - 128) + b_256 == x (mod P)` for every canonical `x in R_q`.
#[inline]
pub fn b_256_rq() -> Rq {
    Rq([C_BIAS_256; D])
}

/// Checked root witness length `N_0 = 8 * kappa * r + 32 * r + 2 * m` in ring elements for crop.
#[inline]
pub fn checked_crop_root_witness_len(kappa: usize, r: usize, m: usize) -> Option<usize> {
    let t_len = BYTE_DIGITS.checked_mul(kappa)?.checked_mul(r)?;
    let w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(r)?;
    let z_len = 2usize.checked_mul(m)?;
    let total = t_len.checked_add(w_len)?.checked_add(z_len)?;
    if total > MAX_WITNESS_LEN {
        return None;
    }
    Some(total)
}

/// Exact root witness length `N_0 = 8 * kappa * r + 32 * r + 2 * m` in ring elements for crop.
#[inline]
pub const fn crop_root_witness_len(kappa: usize, r: usize, m: usize) -> usize {
    8 * kappa * r + 32 * r + 2 * m
}

/// Exact root full-ring row count `K_0 = kappa_bv + kappa_dw + kappa_cam + 8` for crop.
#[inline]
pub const fn crop_root_row_count(kappa_cam: usize, kappa_bv: usize, kappa_dw: usize) -> usize {
    kappa_bv + kappa_dw + kappa_cam + 8
}

/// Squared Euclidean norm contribution for one Stage-1 opening side `(t_c, w_hat, z0, z1)`
/// with inner commitment rank `kappa`, chunk count `r`, chunk width `m`, split base `split_base`,
/// and Stage-1 response l2 bound `beta_2`.
fn root_side_l2_sq_bound(
    kappa: usize,
    r: usize,
    m: usize,
    split_base: i64,
    beta_2: u64,
) -> u128 {
    let t_sq = 8u128 * (kappa as u128) * (r as u128) * (D as u128) * 128 * 128;
    let w_sq = 32u128 * (r as u128) * (D as u128) * 128 * 128;
    let (lo, hi) = decomp::split_z_low_range(split_base);
    let z0_abs = (lo.unsigned_abs().max(hi.unsigned_abs())) as u128;
    let z0_sq = (m as u128) * (D as u128) * z0_abs * z0_abs;
    let z0_norm_f = (z0_sq as f64).sqrt();
    let z1_norm_f = ((beta_2 as f64) + z0_norm_f) / (split_base as f64);
    let z1_sq = (z1_norm_f * z1_norm_f).ceil() as u128;
    t_sq + w_sq + z0_sq + z1_sq
}

/// Exact root Euclidean norm bound `beta_0` for a crop witness `Y_0 = (t_c, w_hat, z0, z1)`
/// given Stage-1 response l2 bound `beta_2_v` (`sqrt(params.beta_sq)`) and split base `split_base`.
pub fn crop_root_beta0(
    kappa: usize,
    r: usize,
    m: usize,
    split_base: i64,
    beta_2_v: u64,
) -> u64 {
    ceil_isqrt(root_side_l2_sq_bound(kappa, r, m, split_base, beta_2_v)) as u64
}

/// Checked root witness length in ring elements for a general edit:
/// `N_0 = (8 * kappa_v * r_v + 32 * r_v + 2 * m_v) + [8 * kappa_rem * r_rem + 32 * r_rem + 2 * m_rem]`.
#[inline]
pub fn checked_edit_root_witness_len(
    kappa_v: usize,
    r_v: usize,
    m_v: usize,
    rem: Option<(usize, usize, usize)>,
) -> Option<usize> {
    let v_len = checked_crop_root_witness_len(kappa_v, r_v, m_v)?;
    let total = match rem {
        None => v_len,
        Some((kappa_rem, r_rem, m_rem)) => {
            let rem_len = checked_crop_root_witness_len(kappa_rem, r_rem, m_rem)?;
            v_len.checked_add(rem_len)?
        }
    };
    if total > MAX_WITNESS_LEN {
        return None;
    }
    Some(total)
}

/// Exact root witness length `N_0` in ring elements for a general edit (crop or remainder edit).
#[inline]
pub const fn edit_root_witness_len(
    kappa_v: usize,
    r_v: usize,
    m_v: usize,
    rem: Option<(usize, usize, usize)>,
) -> usize {
    let v_len = crop_root_witness_len(kappa_v, r_v, m_v);
    match rem {
        None => v_len,
        Some((kappa_rem, r_rem, m_rem)) => v_len + crop_root_witness_len(kappa_rem, r_rem, m_rem),
    }
}

/// Exact root full-ring row count `K_0` for a general edit:
/// `kappa_bv + kappa_dw + kappa_v + 8` for crop (`31` / `38`), plus
/// `kappa_brem + kappa_drem + kappa_rem + 8` (`+35` -> `66` / `73`) for remainder edits.
#[inline]
pub const fn edit_root_row_count(
    kappa_v: usize,
    kappa_bv: usize,
    kappa_dw: usize,
    rem: Option<(usize, usize, usize)>,
) -> usize {
    let v_rows = crop_root_row_count(kappa_v, kappa_bv, kappa_dw);
    match rem {
        None => v_rows,
        Some((kappa_rem, kappa_brem, kappa_drem)) => {
            v_rows + crop_root_row_count(kappa_rem, kappa_brem, kappa_drem)
        }
    }
}

/// Exact root Euclidean norm bound `beta_0` for a combined edit witness `Y_0`:
/// `ceil(sqrt(side_sq(v) + [side_sq(rem)]))`.
pub fn edit_root_beta0(
    kappa_v: usize,
    r_v: usize,
    m_v: usize,
    split_base_v: i64,
    beta_2_v: u64,
    rem: Option<(usize, usize, usize, i64, u64)>,
) -> u64 {
    let mut sq = root_side_l2_sq_bound(kappa_v, r_v, m_v, split_base_v, beta_2_v);
    if let Some((kappa_rem, r_rem, m_rem, split_base_rem, beta_2_rem)) = rem {
        sq += root_side_l2_sq_bound(kappa_rem, r_rem, m_rem, split_base_rem, beta_2_rem);
    }
    ceil_isqrt(sq) as u64
}

/// Compute `beta_0` from `greyhound::Params`, using `ceil_isqrt(params_v.beta_sq)` for centered
/// image bytes (`max_abs = 128`) and `ceil_isqrt(lane_honest_bounds(m_rem, r_rem, 1).0)` for
/// literal `{0, 1}` remainder bit-planes (`max_abs = 1`).
pub fn edit_root_beta0_from_params(
    params_v: &greyhound::Params,
    split_base_v: i64,
    params_rem: Option<(&greyhound::Params, i64)>,
) -> u64 {
    let beta_2_v = ceil_isqrt(params_v.beta_sq) as u64;
    let rem_spec = params_rem.map(|(pr, sb_rem)| {
        let (rem_beta_sq, _) = lane_honest_bounds(pr.m, pr.r, 1);
        let beta_2_rem = ceil_isqrt(rem_beta_sq) as u64;
        (pr.kappa, pr.r, pr.m, sb_rem, beta_2_rem)
    });
    edit_root_beta0(
        params_v.kappa,
        params_v.r,
        params_v.m,
        split_base_v,
        beta_2_v,
        rem_spec,
    )
}

/// Recenter unsigned little-endian base-256 digits of `t` (`r x kappa`) into `[-128, 127]`
/// in `(chunk i, row a, digit d)` order (`8 * kappa * r` ring elements).
///
/// Returns `None` if `t` is ragged or any coefficient is non-canonical (`>= P`).
pub fn center_u8_digits(t: &[Vec<Rq>]) -> Option<Vec<[i16; D]>> {
    if t.is_empty() {
        return Some(Vec::new());
    }
    let kappa = t[0].len();
    if t.iter().any(|ti| ti.len() != kappa) {
        return None;
    }
    let mut out = Vec::with_capacity(BYTE_DIGITS * kappa * t.len());
    for ti in t {
        for elem in ti {
            if !is_canonical_rq(elem) {
                return None;
            }
            for d in 0..BYTE_DIGITS {
                let shift = 8 * d;
                let mut block = [0i16; D];
                for k in 0..D {
                    let byte = ((elem.0[k].0 >> shift) & 0xff) as i16;
                    block[k] = byte - (PIXEL_CENTER as i16);
                }
                out.push(block);
            }
        }
    }
    Some(out)
}

/// Decompose the four base-ring chunk inner-product vectors `w_evals[0..4]` (each of length `r`)
/// using balanced base-256 (`decomp::dig_balanced(_, 8, 8)`) in `(limb s, chunk i, digit d)` order
/// (`32 * r` ring elements total).
///
/// Returns `None` if the four vectors have mismatched lengths or any coefficient is non-canonical.
pub fn decompose_w_evals_balanced(w_evals: &[Vec<Rq>; 4]) -> Option<Vec<[i16; D]>> {
    let r = w_evals[0].len();
    if w_evals.iter().any(|comp| comp.len() != r) {
        return None;
    }
    let mut out = Vec::with_capacity(4 * BYTE_DIGITS * r);
    for comp in w_evals {
        for elem in comp {
            if !is_canonical_rq(elem) {
                return None;
            }
            let digits = decomp::dig_balanced(elem, BYTE_LOG_BASE, BYTE_DIGITS);
            out.extend_from_slice(&digits);
        }
    }
    Some(out)
}

/// Check that every coefficient of `z` splits under `base` with quotient fitting in `i16`,
/// returning `(z0, z1)` on success or `None` on overflow or invalid `base`.
pub fn split_z_vec(z: &[[i64; D]], split_base: i64) -> Option<(Vec<[i16; D]>, Vec<[i16; D]>)> {
    let mut z0 = Vec::with_capacity(z.len());
    let mut z1 = Vec::with_capacity(z.len());
    for poly in z {
        let (low, high) = decomp::try_split_z(poly, split_base)?;
        z0.push(low);
        z1.push(high);
    }
    Some((z0, z1))
}

/// Compute Round-1 commitment `v_w = D_w * w_hat in R_q^{kappa_dw}` for an NTT-domain PRG matrix
/// (`seed_dw`), parallelized across `(row, col_tile)` work items.
pub fn commit_w_hat_par(
    seed_dw: u64,
    kappa_dw: usize,
    w_hat: &[[i16; D]],
    threads: usize,
) -> Vec<Rq> {
    if kappa_dw == 0 {
        return Vec::new();
    }
    if w_hat.is_empty() {
        return vec![Rq::zero(); kappa_dw];
    }
    let key = Aes128Key::from_seed_ntt(seed_dw);
    let workers = threads.max(1);
    let w_ntt = forward_i16_slice_par(w_hat, workers);
    if workers <= 1 || w_hat.len() < 128 {
        let mut out = Vec::with_capacity(kappa_dw);
        for row in 0..kappa_dw {
            let mut acc = RqNttAcc::new();
            for (col, wn) in w_ntt.iter().enumerate() {
                acc.mac(&key.expand_rq_ntt(row, col), wn);
            }
            out.push(acc.finish_rq());
        }
        return out;
    }

    let col_tiles = workers.div_ceil(kappa_dw).min(w_hat.len().max(1));
    let total_tasks = kappa_dw * col_tiles;
    let tile_len = w_hat.len().div_ceil(col_tiles);
    let key_ref = &key;
    let w_ntt_ref = &w_ntt;
    let partials: Vec<RqNtt> = crate::pool::par_map(workers, total_tasks, |task| {
        let row = task / col_tiles;
        let t = task % col_tiles;
        let lo = t * tile_len;
        let hi = (lo + tile_len).min(w_ntt_ref.len());
        let mut acc = RqNttAcc::new();
        for col in lo..hi {
            acc.mac(&key_ref.expand_rq_ntt(row, col), &w_ntt_ref[col]);
        }
        acc.finish_ntt()
    });

    let mut out = Vec::with_capacity(kappa_dw);
    for row in 0..kappa_dw {
        let mut sum = [F::ZERO; D];
        for t in 0..col_tiles {
            let p = &partials[row * col_tiles + t];
            for k in 0..D {
                sum[k] = sum[k].add(p.0[k]);
            }
        }
        out.push(RqNtt(sum).inverse());
    }
    out
}

/// Compute Round-1 commitment `v_w = D_w * w_hat in R_q^{kappa_dw}` using streaming AES-128-CTR.
pub fn commit_w_hat(seed_dw: u64, kappa_dw: usize, w_hat: &[[i16; D]]) -> Vec<Rq> {
    commit_w_hat_par(seed_dw, kappa_dw, w_hat, 1)
}

/// Compute `M * v in R_q^{rows}` for a 256-bit SHAKE256-seeded coefficient-domain AES-128-CTR PRG
/// matrix (used for camera blinding `B_{v,blind}`), parallelized across `(row, col_tile)` work items.
pub(crate) fn commit_i16_256_par(
    seed: &[u8; 32],
    rows: usize,
    v: &[[i16; D]],
    threads: usize,
) -> Vec<Rq> {
    if rows == 0 {
        return Vec::new();
    }
    if v.is_empty() {
        return vec![Rq::zero(); rows];
    }
    let key = Aes128Key::from_seed_256(seed);
    let workers = threads.max(1);
    if workers <= 1 || v.len() < 128 {
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut acc = Mac16Acc::new();
            for (col, s) in v.iter().enumerate() {
                let a = key.expand_ring_elt(row, col);
                acc.mac_i16(&a, s);
            }
            out.push(acc.finish());
        }
        return out;
    }

    let col_tiles = workers.div_ceil(rows).min(v.len().max(1));
    let total_tasks = rows * col_tiles;
    let tile_len = v.len().div_ceil(col_tiles);
    let key_ref = &key;
    let partials: Vec<Rq> = crate::pool::par_map(workers, total_tasks, |task| {
        let row = task / col_tiles;
        let t = task % col_tiles;
        let lo = t * tile_len;
        let hi = (lo + tile_len).min(v.len());
        let mut acc = Mac16Acc::new();
        for col in lo..hi {
            let a = key_ref.expand_ring_elt(row, col);
            acc.mac_i16(&a, &v[col]);
        }
        acc.finish()
    });

    let mut out = vec![Rq::zero(); rows];
    for row in 0..rows {
        let mut sum = Rq::zero();
        for t in 0..col_tiles {
            sum = sum.add(&partials[row * col_tiles + t]);
        }
        out[row] = sum;
    }
    out
}

/// Compute `M * v in R_q^{rows}` for a 256-bit SHAKE256-seeded NTT-domain AES-128-CTR PRG matrix
/// and signed `i16` vector `v`, parallelized across `(row, col_tile)` work items.
pub(crate) fn commit_i16_256_ntt_par(
    seed: &[u8; 32],
    rows: usize,
    v: &[[i16; D]],
    threads: usize,
) -> Vec<Rq> {
    if rows == 0 {
        return Vec::new();
    }
    if v.is_empty() {
        return vec![Rq::zero(); rows];
    }
    let key = Aes128Key::from_seed_256_ntt(seed);
    let workers = threads.max(1);
    let v_ntt = forward_i16_slice_par(v, workers);
    if workers <= 1 || v.len() < 128 {
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut acc = RqNttAcc::new();
            for (col, vn) in v_ntt.iter().enumerate() {
                acc.mac(&key.expand_rq_ntt(row, col), vn);
            }
            out.push(acc.finish_rq());
        }
        return out;
    }

    let col_tiles = workers.div_ceil(rows).min(v.len().max(1));
    let total_tasks = rows * col_tiles;
    let tile_len = v.len().div_ceil(col_tiles);
    let key_ref = &key;
    let v_ntt_ref = &v_ntt;
    let partials: Vec<RqNtt> = crate::pool::par_map(workers, total_tasks, |task| {
        let row = task / col_tiles;
        let t = task % col_tiles;
        let lo = t * tile_len;
        let hi = (lo + tile_len).min(v_ntt_ref.len());
        let mut acc = RqNttAcc::new();
        for col in lo..hi {
            acc.mac(&key_ref.expand_rq_ntt(row, col), &v_ntt_ref[col]);
        }
        acc.finish_ntt()
    });

    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut sum = [F::ZERO; D];
        for t in 0..col_tiles {
            let p = &partials[row * col_tiles + t];
            for k in 0..D {
                sum[k] = sum[k].add(p.0[k]);
            }
        }
        out.push(RqNtt(sum).inverse());
    }
    out
}

/// Profile-dispatched two-level camera commitment returning `(u_v, t_v)` for an explicit optional
/// 64-byte camera blinding seed.
///
/// When `camera.zk == true`, requires `Some(cam_blind_seed)` and adds `B_{v,blind} * r_cam (mod q)`
/// to `B_v * Dig_u8(t_v)` (bit-identical to `signer::commit_frame_fast_zk_with_seed`).
/// When `camera.zk == false`, requires `None` and runs unblinded `greyhound::commit_with_threads`.
pub fn commit_camera_for_profile_with_seed_and_threads(
    camera: &CameraProfile,
    f: &[[u8; D]],
    cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    threads: usize,
) -> (Vec<Rq>, Vec<Vec<Rq>>) {
    let use_crt2_bytes = if cfg!(target_arch = "aarch64") {
        greyhound::a64_commit_kernel_on(greyhound::A64_K_BYTE_PANEL)
    } else {
        true
    };
    let (mut u_v, t_v) = if !use_crt2_bytes {
        greyhound::commit_with_threads(&camera.params, f, threads)
    } else {
        let t = greyhound::inner_commits_crt2(&camera.params, f, threads);
        let u = greyhound::outer_commit_par(&camera.params, &t, threads);
        (u, t)
    };
    if camera.zk {
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let blind_seed = cam_blind_seed.expect("ZK CameraProfile requires cam_blind_seed");
        let mut r_cam = zk::sample_cam_blinding(blind_seed, camera.blind_cols());
        let blind_term = commit_i16_256_par(seed_b_blind, camera.params.kappa2, &r_cam, threads);
        zk::zeroize_i16_polys(&mut r_cam);
        for (dst, b) in u_v.iter_mut().zip(blind_term.iter()) {
            *dst = dst.add(b);
        }
    } else {
        assert!(
            cam_blind_seed.is_none(),
            "non-ZK CameraProfile does not accept a camera blinding seed"
        );
    }
    (u_v, t_v)
}

/// Assembled crop root witness `Y_0 = (t_centered, w_hat, z0, z1)` in `Vec<[i16; 64]>`.
#[derive(Clone)]
pub struct CropRootWitness {
    pub y0: Vec<[i16; D]>,
    pub t_len: usize,
    pub w_len: usize,
    pub m: usize,
}

impl CropRootWitness {
    #[inline]
    pub fn t_centered(&self) -> &[[i16; D]] {
        &self.y0[0..self.t_len]
    }

    #[inline]
    pub fn w_hat(&self) -> &[[i16; D]] {
        &self.y0[self.t_len..self.t_len + self.w_len]
    }

    #[inline]
    pub fn z0(&self) -> &[[i16; D]] {
        let off = self.t_len + self.w_len;
        &self.y0[off..off + self.m]
    }

    #[inline]
    pub fn z1(&self) -> &[[i16; D]] {
        let off = self.t_len + self.w_len + self.m;
        &self.y0[off..off + self.m]
    }
}

/// Build the crop root witness `Y_0 = (t_centered, w_hat, z0, z1)` from `(t, w_evals, z)`
/// and response split base `split_base`.
///
/// Returns `None` if dimensions are inconsistent, any coefficient of `t` or `w_evals` is
/// non-canonical, or `split_z` overflows `i16`.
pub fn build_root_witness_crop(
    t: &[Vec<Rq>],
    w_evals: &[Vec<Rq>; 4],
    z: &[[i64; D]],
    split_base: i64,
) -> Option<CropRootWitness> {
    let r = t.len();
    if w_evals.iter().any(|comp| comp.len() != r) {
        return None;
    }
    let t_centered = center_u8_digits(t)?;
    let w_hat = decompose_w_evals_balanced(w_evals)?;
    let (z0, z1) = split_z_vec(z, split_base)?;

    let t_len = t_centered.len();
    let w_len = w_hat.len();
    let m = z.len();
    let mut y0 = Vec::with_capacity(t_len + w_len + 2 * m);
    y0.extend_from_slice(&t_centered);
    y0.extend_from_slice(&w_hat);
    y0.extend_from_slice(&z0);
    y0.extend_from_slice(&z1);
    Some(CropRootWitness { y0, t_len, w_len, m })
}

/// Stage-1 data and root witness extracted from an uncompressed `e2e::CropProof`.
#[derive(Clone)]
pub struct E2eStage1Extraction {
    /// True iff `sumcheck.claim == w~(tau)` and `q_t_val * y_v.ct() == expected_final`.
    pub header_valid: bool,
    pub ell_v: usize,
    pub ell_w: usize,
    pub tau: Vec<Fq4>,
    pub rho: Vec<Fq4>,
    pub expected_final: Fq4,
    pub q_t_val: Fq4,
    pub y_v: Rq4,
    pub c_v: Vec<Challenge>,
    pub witness: CropRootWitness,
    pub tr_after_sumcheck: Transcript,
}

/// Validate `(params, rect)` geometry and return `(ell_v, ell_w)` (mirroring `e2e.rs`).
pub(crate) fn validate_crop_geometry(
    params: &greyhound::Params,
    rect: &CropRect,
) -> Option<(usize, usize)> {
    if !rect.is_valid()
        || !params.m.is_power_of_two()
        || params.r == 0
        || params.kappa == 0
        || params.kappa2 == 0
        || params.linf_cap < 0
    {
        return None;
    }
    let n_v = rect.input_len()?;
    let m_w = rect.output_len()?;
    let n_cap = D.checked_mul(params.m)?.checked_mul(params.r)?;
    if n_v > n_cap {
        return None;
    }
    let ell_m = params.m.trailing_zeros() as usize;
    let ell_r = params.r.next_power_of_two().trailing_zeros() as usize;
    let ell_v = 6 + ell_m + ell_r;
    let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
    if ell_v >= usize::BITS as usize || ell_w >= usize::BITS as usize {
        return None;
    }
    Some((ell_v, ell_w))
}

fn absorb_rq_raw(tr: &mut Transcript, r: &Rq) {
    let mut buf = [0u8; D * 8];
    for k in 0..D {
        buf[k * 8..(k + 1) * 8].copy_from_slice(&r.0[k].0.to_le_bytes());
    }
    tr.absorb_raw(&buf);
}

fn e2e_challenge_rq(tr: &mut Transcript, label: &[u8]) -> Rq {
    tr.absorb_bytes(b"rq-chal", label);
    let mut xof = tr.clone_xof();
    let mut coeffs = [F::ZERO; D];
    for c in &mut coeffs {
        *c = F::sample_uniform(&mut xof);
    }
    let r = Rq(coeffs);
    absorb_rq_raw(tr, &r);
    r
}

fn hash_w_pub_e2e(w: &[u8], threads: usize) -> [u8; 32] {
    shake256_tree_hash(E2E_W_HASH_DOMAIN, w, threads)
}

pub(crate) fn init_e2e_transcript(
    params: &greyhound::Params,
    u: &[Rq],
    rect: &CropRect,
    w_pub: &[u8],
    ell_v: usize,
    ell_w: usize,
) -> Transcript {
    let w_digest = hash_w_pub_e2e(w_pub, 1);
    let mut tr = Transcript::new(E2E_TRANSCRIPT_DOMAIN);
    tr.absorb_u64(b"kappa", params.kappa as u64);
    tr.absorb_u64(b"kappa2", params.kappa2 as u64);
    tr.absorb_u64(b"m", params.m as u64);
    tr.absorb_u64(b"r", params.r as u64);
    tr.absorb_u64(b"seed_a", params.seed_a);
    tr.absorb_u64(b"seed_b", params.seed_b);
    tr.absorb_bytes(b"beta_sq", &params.beta_sq.to_le_bytes());
    tr.absorb_bytes(b"linf_cap", &params.linf_cap.to_le_bytes());

    tr.absorb_u64(b"img_w", rect.img_w as u64);
    tr.absorb_u64(b"img_h", rect.img_h as u64);
    tr.absorb_u64(b"channels", rect.channels as u64);
    tr.absorb_u64(b"x0", rect.x0 as u64);
    tr.absorb_u64(b"y0", rect.y0 as u64);
    tr.absorb_u64(b"crop_w", rect.crop_w as u64);
    tr.absorb_u64(b"crop_h", rect.crop_h as u64);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    tr.absorb_u64(b"ext_degree", E2E_EXT_DEGREE as u64);

    tr.absorb_bytes(b"w_hash", &w_digest);

    tr.absorb_u64(b"u_len", u.len() as u64);
    for elem in u {
        absorb_rq_raw(&mut tr, elem);
    }
    tr
}

/// Combine outer weights `bout[0..r]` with `w_evals[0..4][0..r]` to produce `y_v in R_{F_{q^4}}`.
pub fn combine_outer_w_evals(bout: &[Fq4], w_evals: &[Vec<Rq>; 4]) -> Rq4 {
    let r = bout.len();
    assert!(w_evals.iter().all(|c| c.len() == r));
    let mut y_v = Rq4::zero();
    for i in 0..r {
        let w_i = Rq4 {
            c: [w_evals[0][i], w_evals[1][i], w_evals[2][i], w_evals[3][i]],
        };
        y_v = y_v.add(&w_i.scale_fq4(bout[i]));
    }
    y_v
}

/// Extract Stage-1 challenges, transcript state, ring output `y_v`, and root witness `Y_0`
/// from a real uncompressed `e2e::CropProof`.
///
/// Returns `None` if geometry/lengths/canonicality fail, the sum-check round consistency fails,
/// or `proof.z` cannot split into `i16` under `split_base`.
pub fn extract_root_witness_from_e2e_proof(
    params: &greyhound::Params,
    u: &[Rq],
    rect: &CropRect,
    w_pub: &[u8],
    proof: &CropProof,
    split_base: i64,
) -> Option<E2eStage1Extraction> {
    let (ell_v, ell_w) = validate_crop_geometry(params, rect)?;
    let m_w = rect.output_len()?;
    if w_pub.len() != m_w
        || u.len() != params.kappa2
        || proof.t.len() != params.r
        || proof.t.iter().any(|ti| ti.len() != params.kappa)
        || proof.w_evals.iter().any(|comp| comp.len() != params.r)
        || proof.z.len() != params.m
    {
        return None;
    }
    if !u.iter().all(is_canonical_rq) {
        return None;
    }

    let witness = build_root_witness_crop(&proof.t, &proof.w_evals, &proof.z, split_base)?;

    let mut tr = init_e2e_transcript(params, u, rect, w_pub, ell_v, ell_w);
    let tau = tr.challenge_vec_fq4(b"tau_w", ell_w);
    let w_eval_claim = eval_mle_u8_par(w_pub, &tau, 1);

    let (expected_final, rho) = verify_sumcheck_ext(&proof.sumcheck, ell_v, &mut tr)?;
    let tr_after_sumcheck = tr.clone();

    let q_t_val = eval_crop_transpose_bilinear_par(rect, &tau, &rho, 1);
    let (bout, bins) = build_ring_eval_vectors_fq4(&rho, params.m, params.r);
    let y_v = combine_outer_w_evals(&bout, &proof.w_evals);

    let header_valid = (proof.sumcheck.claim == w_eval_claim)
        && !q_t_val.is_zero()
        && (q_t_val.mul(y_v.ct()) == expected_final);

    // Replay e2e.rs batching to recover the exact Greyhound challenges `c_v` used for `proof.z`.
    for ti in &proof.t {
        for elem in ti {
            absorb_rq_raw(&mut tr, elem);
        }
    }
    for comp in &proof.w_evals {
        for elem in comp {
            absorb_rq_raw(&mut tr, elem);
        }
    }
    let gammas = [
        e2e_challenge_rq(&mut tr, b"batch-gamma-1"),
        e2e_challenge_rq(&mut tr, b"batch-gamma-2"),
        e2e_challenge_rq(&mut tr, b"batch-gamma-3"),
    ];
    let bout_scalar = e2e_challenge_rq(&mut tr, b"batch-bout-bind");

    let mut bin_comb = Vec::with_capacity(params.m);
    for j in 0..params.m {
        let mut acc = bins[0][j].0;
        gammas[0].mac_into(&bins[1][j], &mut acc);
        gammas[1].mac_into(&bins[2][j], &mut acc);
        gammas[2].mac_into(&bins[3][j], &mut acc);
        bin_comb.push(Rq(acc));
    }
    let mut w_comb = Vec::with_capacity(params.r);
    let mut w_sum = Rq::zero();
    for i in 0..params.r {
        let mut acc = proof.w_evals[0][i].0;
        gammas[0].mac_into(&proof.w_evals[1][i], &mut acc);
        gammas[1].mac_into(&proof.w_evals[2][i], &mut acc);
        gammas[2].mac_into(&proof.w_evals[3][i], &mut acc);
        let wi = Rq(acc);
        w_sum = w_sum.add(&wi);
        w_comb.push(wi);
    }
    let bout_comb = vec![bout_scalar; params.r];
    let y_comb = bout_scalar.mul(&w_sum);

    let c_v = greyhound::derive_challenges(
        params,
        u,
        &proof.t,
        &w_comb,
        &bout_comb,
        &bin_comb,
        &y_comb,
    );

    Some(E2eStage1Extraction {
        header_valid,
        ell_v,
        ell_w,
        tau,
        rho,
        expected_final,
        q_t_val,
        y_v,
        c_v,
        witness,
        tr_after_sumcheck,
    })
}

/// Configuration for the crop root relation `R_0` beyond `greyhound::Params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropRootConfig {
    /// Rank `kappa_{D,w}` of the Round-1 partial-evaluation commitment matrix `D_w`.
    pub kappa_dw: usize,
    /// AES-128-CTR PRG seed for `D_w`.
    pub seed_dw: u64,
    /// Balanced split base `b_{z,0}` for `z_v = z_{v,0} + b_{z,0} * z_{v,1}` (default `1024`).
    pub split_base: i64,
    /// Target Euclidean norm bound `beta_0` on the root witness `Y_0`.
    pub beta_0: u64,
}

impl CropRootConfig {
    /// Construct a `CropRootConfig` computing `beta_0` directly from `params` and `split_base`.
    pub fn for_params(
        params: &greyhound::Params,
        kappa_dw: usize,
        seed_dw: u64,
        split_base: i64,
    ) -> Self {
        let beta_2_v = ceil_isqrt(params.beta_sq) as u64;
        let beta_0 = crop_root_beta0(params.kappa, params.r, params.m, split_base, beta_2_v);
        Self { kappa_dw, seed_dw, split_base, beta_0 }
    }
}

/// Compact public proof header for compressed crop proofs (contains no raw `t`, `w`, or `z`).
#[derive(Clone, PartialEq, Eq)]
pub struct CropRootHeader {
    pub sumcheck: SumcheckProof4,
    pub v_w: Vec<Rq>,
    pub y_v: Rq4,
}

impl CropRootHeader {
    /// Serialized byte size of the crop proof header:
    /// `v_w` (`512 * kappa_dw`) + `y_v` (`4 * 512`) + `sumcheck` (`32 + 64 * ell_v`).
    pub fn serialized_bytes(&self) -> usize {
        self.v_w.len() * D * 8
            + 4 * D * 8
            + 32
            + self.sumcheck.round_polys.len() * (2 * 32)
    }
}

/// Multiply a ring element by `128 * (1 + X + ... + X^{63})` in `R_q`.
#[inline]
pub(crate) fn mul_by_center_ones(x: &Rq) -> Rq {
    let center_block = [PIXEL_CENTER as u64; D];
    let mut acc = [F::ZERO; D];
    x.mac_small(&center_block, &mut acc);
    Rq(acc)
}

/// Build the conjugated quartic coefficient ring vector `g = conjugate_fq4(eq(rho[0..6]))` as `Rq4`.
pub(crate) fn build_g_rq4(rho_coeff: &[Fq4]) -> Rq4 {
    assert_eq!(rho_coeff.len(), 6);
    let e_coeff_vec = eq_table_ext(rho_coeff);
    let mut e_coeff = [Fq4::ZERO; D];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g_arr = conjugate_fq4(&e_coeff);
    let mut g_c = [[F::ZERO; D]; 4];
    for k in 0..D {
        let limbs = g_arr[k].to_base_coeffs();
        for s in 0..4 {
            g_c[s][k] = limbs[s];
        }
    }
    Rq4 { c: [Rq(g_c[0]), Rq(g_c[1]), Rq(g_c[2]), Rq(g_c[3])] }
}

/// Parallel row-wise sum `out[a] = sum_{col=0}^{len-1} M[a, col]` over a streaming PRG matrix.
///
/// The sums depend only on `(seed, rows, len)` (the centering biases of public commitment
/// matrices); the most recent ones are kept, so repeated verifications under the same profiles
/// expand each matrix for its row sums once.
pub(crate) fn prg_row_sums_par(
    seed: u64,
    domain: MatrixDomain,
    rows: usize,
    len: usize,
    threads: usize,
) -> Vec<Rq> {
    use std::sync::Mutex;
    const KEPT: usize = 64;
    type RowSumKey = (u64, MatrixDomain, usize, usize);
    static MEMO: Mutex<Vec<(RowSumKey, Vec<Rq>)>> = Mutex::new(Vec::new());
    let _sp = crate::vtime::span("bias");
    let key = (seed, domain, rows, len);
    if let Some(v) = MEMO
        .lock()
        .ok()
        .and_then(|m| m.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()))
    {
        return v;
    }
    let out = prg_row_sums_expand(seed, domain, rows, len, threads);
    if let Ok(mut m) = MEMO.lock() {
        if m.len() >= KEPT {
            m.remove(0);
        }
        m.push((key, out.clone()));
    }
    out
}

fn prg_row_sums_expand(
    seed: u64,
    domain: MatrixDomain,
    rows: usize,
    len: usize,
    threads: usize,
) -> Vec<Rq> {
    if rows == 0 {
        return Vec::new();
    }
    let key = domain.key_from_seed(seed);
    let workers = threads.max(1);
    if workers <= 1 || len < 256 {
        let mut out = Vec::with_capacity(rows);
        for a in 0..rows {
            let mut sum = [F::ZERO; D];
            match domain {
                MatrixDomain::Ntt => {
                    for col in 0..len {
                        let elt = key.expand_rq_ntt(a, col);
                        for k in 0..D {
                            sum[k] = sum[k].add(elt.0[k]);
                        }
                    }
                    out.push(RqNtt(sum).inverse());
                }
                MatrixDomain::Coeff => {
                    for col in 0..len {
                        let elt = key.expand_ring_elt(a, col);
                        for k in 0..D {
                            sum[k] = sum[k].add(elt.0[k]);
                        }
                    }
                    out.push(Rq(sum));
                }
            }
        }
        return out;
    }

    let col_tiles = workers.div_ceil(rows).min(len.max(1));
    let total_tasks = rows * col_tiles;
    let tile_len = len.div_ceil(col_tiles);
    let key_ref = &key;
    let partials: Vec<[F; D]> = crate::pool::par_map(workers, total_tasks, |task| {
        let a = task / col_tiles;
        let t = task % col_tiles;
        let lo = t * tile_len;
        let hi = (lo + tile_len).min(len);
        let mut sum = [F::ZERO; D];
        match domain {
            MatrixDomain::Ntt => {
                for col in lo..hi {
                    let elt = key_ref.expand_rq_ntt(a, col);
                    for k in 0..D {
                        sum[k] = sum[k].add(elt.0[k]);
                    }
                }
            }
            MatrixDomain::Coeff => {
                for col in lo..hi {
                    let elt = key_ref.expand_ring_elt(a, col);
                    for k in 0..D {
                        sum[k] = sum[k].add(elt.0[k]);
                    }
                }
            }
        }
        sum
    });

    let mut out = vec![Rq::zero(); rows];
    for a in 0..rows {
        let mut acc = [F::ZERO; D];
        for t in 0..col_tiles {
            let p = &partials[a * col_tiles + t];
            for k in 0..D {
                acc[k] = acc[k].add(p[k]);
            }
        }
        out[a] = match domain {
            MatrixDomain::Ntt => RqNtt(acc).inverse(),
            MatrixDomain::Coeff => Rq(acc),
        };
    }
    out
}

/// Compile the structured crop root relation `R_0` solely from public parameters, proof header
/// `(v_w, y_v)`, sum-check evaluation point `rho`, and Stage-1 challenges `c_v`, parallelizing
/// the public bias sums `B_v * J` and `A_0 * J` across `threads`.
///
/// Produces `kappa2 + kappa_dw + kappa + 8` full-ring rows and `0` constant-term rows using
/// matrix-free `PrgMatrixRow`/`PrgMatrixRowSplit`, implicit `O(log m)` `TensorEvalFq4Split`,
/// and sparse gadget rows.
#[allow(clippy::too_many_arguments)]
pub fn compile_root_relation_crop_with_threads(
    params: &greyhound::Params,
    cfg: &CropRootConfig,
    u_v: &[Rq],
    v_w: &[Rq],
    y_v: &Rq4,
    rho: &[Fq4],
    c_v: &[Challenge],
    threads: usize,
) -> LinearRelation {
    assert!(params.m.is_power_of_two(), "m must be a power of two");
    assert_eq!(u_v.len(), params.kappa2, "u_v length must equal params.kappa2");
    assert_eq!(v_w.len(), cfg.kappa_dw, "v_w length must equal cfg.kappa_dw");
    assert_eq!(c_v.len(), params.r, "c_v length must equal params.r");

    let kappa = params.kappa;
    let kappa2 = params.kappa2;
    let m = params.m;
    let r = params.r;
    let ell_m = m.trailing_zeros() as usize;
    assert!(rho.len() >= 6 + ell_m, "rho length too short for m={m}");

    let t_off = 0usize;
    let t_len = BYTE_DIGITS * kappa * r;
    let w_off = t_off + t_len;
    let w_len = 4 * BYTE_DIGITS * r;
    let z0_off = w_off + w_len;
    let z1_off = z0_off + m;
    let num_vars = crop_root_witness_len(kappa, r, m);

    let bz_f = i64_to_f(cfg.split_base);
    let b256 = b_256_rq();
    let c_rq: Vec<Rq> = c_v.iter().map(Challenge::to_rq).collect();
    let mut sum_c = Rq::zero();
    for ci in &c_rq {
        sum_c = sum_c.add(ci);
    }
    let neg_sum_c = neg_rq(&sum_c);

    let mut rows = Vec::with_capacity(crop_root_row_count(kappa, kappa2, cfg.kappa_dw));

    // 1. Camera outer commitment (kappa2 rows): B_v * t_hat_c == u_v - 128 * B_v * J.
    let sums_b = prg_row_sums_par(params.seed_b, MatrixDomain::Coeff, kappa2, t_len, threads);
    for a in 0..kappa2 {
        let bias_b = mul_by_center_ones(&sums_b[a]);
        let rhs = u_v[a].sub(&bias_b);
        rows.push(LinearRow::new(
            vec![RowTerm::PrgMatrixRow {
                seed: params.seed_b,
                domain: MatrixDomain::Coeff,
                row_idx: a,
                offset: t_off,
                len: t_len,
                scale: F::ONE,
            }],
            rhs,
        ));
    }

    // 2. Round-1 partial-evaluation commitment (kappa_dw rows): D_w * w_hat == v_w.
    for a in 0..cfg.kappa_dw {
        rows.push(LinearRow::new(
            vec![RowTerm::PrgMatrixRow {
                seed: cfg.seed_dw,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: w_off,
                len: w_len,
                scale: F::ONE,
            }],
            v_w[a],
        ));
    }

    // 3. Camera inner response (kappa rows):
    //    A_0 * (z0 + b_z * z1) - sum_i c_i * G_{256,8}(t_hat_c[i, a]) == (sum_i c_i) * (b_256 - a_bias[a]).
    let sums_a = prg_row_sums_par(params.seed_a, MatrixDomain::Coeff, kappa, m, threads);
    for a in 0..kappa {
        let a_bias = mul_by_center_ones(&sums_a[a]);
        let rhs = sum_c.mul(&b256.sub(&a_bias));
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| (t_off + (i * kappa + a) * BYTE_DIGITS, neg_rq(&c_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRowSplit {
                    seed: params.seed_a,
                    domain: MatrixDomain::Coeff,
                    row_idx: a,
                    offset0: z0_off,
                    offset1: z1_off,
                    len: m,
                    scale1: bz_f,
                },
                RowTerm::GadgetWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                },
            ],
            rhs,
        ));
    }

    // 4. Inner evaluation consistency (4 rows, s in 0..4):
    //    <z0 + b_z * z1, bin[s]> - sum_i c_i * G_{256,8}(w_hat[s, i]) == -(sum_i c_i) * w_bias[s].
    //    Because sum_{j=0}^{m-1} eq(rho_in, j) == 1 in F_{q^4}, sum_j bin[s][j] == g_rq4.c[s],
    //    giving w_bias[s] = 128 * 1_Rq * g_rq4.c[s] in O(1) time.
    let g_rq4 = build_g_rq4(&rho[0..6]);
    let rho_in = rho[6..6 + ell_m].to_vec();
    for s in 0..4 {
        let w_bias = mul_by_center_ones(&g_rq4.c[s]);
        let rhs = neg_sum_c.mul(&w_bias);
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| (w_off + (s * r + i) * BYTE_DIGITS, neg_rq(&c_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::TensorEvalFq4Split {
                    g: g_rq4,
                    rho_in: rho_in.clone(),
                    limb: s as u8,
                    offset0: z0_off,
                    offset1: z1_off,
                    scale1: bz_f,
                },
                RowTerm::GadgetWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                },
            ],
            rhs,
        ));
    }

    // 5. Outer evaluation consistency (4 rows, s in 0..4):
    //    sum_i (bout[i] * G_{256,8}(w_hat[0..4, i]))_s == y_v.c[s].
    let bout = &eq_table_ext(&rho[6 + ell_m..])[0..r];
    for s in 0..4 {
        let mut entries = Vec::with_capacity(4 * r);
        for i in 0..r {
            let lw = fq4_limb_weights(bout[i], s as u8);
            for a in 0..4 {
                entries.push((w_off + (a * r + i) * BYTE_DIGITS, lw[a]));
            }
        }
        rows.push(LinearRow::new(
            vec![RowTerm::GadgetScalarWeighted {
                log_base: BYTE_LOG_BASE,
                digits: BYTE_DIGITS,
                entries,
            }],
            y_v.c[s],
        ));
    }

    LinearRelation {
        num_vars,
        beta_l2: cfg.beta_0,
        rows,
        ct_rows: Vec::new(),
    }
}

/// Compile the structured crop root relation `R_0` (single-threaded wrapper).
pub fn compile_root_relation_crop(
    params: &greyhound::Params,
    cfg: &CropRootConfig,
    u_v: &[Rq],
    v_w: &[Rq],
    y_v: &Rq4,
    rho: &[Fq4],
    c_v: &[Challenge],
) -> LinearRelation {
    compile_root_relation_crop_with_threads(params, cfg, u_v, v_w, y_v, rho, c_v, 1)
}

fn hash_w_pub_compressed(w: &[u8], threads: usize) -> [u8; 32] {
    shake256_tree_hash(COMPRESSED_W_HASH_DOMAIN, w, threads)
}

/// Initialize the compressed crop Fiat--Shamir transcript rooted in the canonical
/// `CameraSignedMsg::digest()` (binding `profile_id`, `pp_digest`, `width`, `height`, `channels`,
/// `m_v`, `r_v`, and `u_v`), followed by the crop edit descriptor, output digest, and root config.
fn init_compressed_crop_transcript(
    cam_msg_digest: &[u8; 32],
    params: &greyhound::Params,
    cfg: &CropRootConfig,
    rect: &CropRect,
    w_pub: &[u8],
    ell_v: usize,
    ell_w: usize,
    threads: usize,
) -> Transcript {
    let w_digest = hash_w_pub_compressed(w_pub, threads);
    let mut tr = Transcript::new(COMPRESSED_TRANSCRIPT_DOMAIN);
    tr.absorb_bytes(b"cam_msg_digest", cam_msg_digest);

    tr.absorb_u64(b"img_w", rect.img_w as u64);
    tr.absorb_u64(b"img_h", rect.img_h as u64);
    tr.absorb_u64(b"channels", rect.channels as u64);
    tr.absorb_u64(b"x0", rect.x0 as u64);
    tr.absorb_u64(b"y0", rect.y0 as u64);
    tr.absorb_u64(b"crop_w", rect.crop_w as u64);
    tr.absorb_u64(b"crop_h", rect.crop_h as u64);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    tr.absorb_bytes(b"w_hash", &w_digest);

    tr.absorb_u64(b"kappa", params.kappa as u64);
    tr.absorb_u64(b"kappa2", params.kappa2 as u64);
    tr.absorb_u64(b"m", params.m as u64);
    tr.absorb_u64(b"r", params.r as u64);
    tr.absorb_u64(b"seed_a", params.seed_a);
    tr.absorb_u64(b"seed_b", params.seed_b);
    tr.absorb_u64(b"kappa_dw", cfg.kappa_dw as u64);
    tr.absorb_u64(b"seed_dw", cfg.seed_dw);
    tr.absorb_u64(b"split_base", cfg.split_base as u64);
    tr.absorb_u64(b"beta_0", cfg.beta_0);
    tr
}

/// Deterministic fallback parameter digest for standalone root-only callers without a `Schedule`.
fn standalone_root_digest(params: &greyhound::Params, cfg: &CropRootConfig) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-standalone-root-digest-v2");
    xof.absorb(&(params.kappa as u64).to_le_bytes());
    xof.absorb(&(params.kappa2 as u64).to_le_bytes());
    xof.absorb(&(params.m as u64).to_le_bytes());
    xof.absorb(&(params.r as u64).to_le_bytes());
    xof.absorb(&params.seed_a.to_le_bytes());
    xof.absorb(&params.seed_b.to_le_bytes());
    xof.absorb(&params.beta_sq.to_le_bytes());
    xof.absorb(&params.linf_cap.to_le_bytes());
    xof.absorb(&(cfg.kappa_dw as u64).to_le_bytes());
    xof.absorb(&cfg.seed_dw.to_le_bytes());
    xof.absorb(&cfg.split_base.to_le_bytes());
    xof.absorb(&cfg.beta_0.to_le_bytes());
    let mut out = [0u8; 32];
    xof.squeeze(&mut out);
    out
}

fn absorb_header_commitments(tr: &mut Transcript, v_w: &[Rq], y_v: &Rq4) {
    let mut vw_bytes = Vec::with_capacity(v_w.len() * D * 8);
    for elem in v_w {
        for c in &elem.0 {
            vw_bytes.extend_from_slice(&c.0.to_le_bytes());
        }
    }
    tr.absorb_bytes(b"stage1-v-w", &vw_bytes);

    let mut yv_bytes = Vec::with_capacity(4 * D * 8);
    for elem in &y_v.c {
        for c in &elem.0 {
            yv_bytes.extend_from_slice(&c.0.to_le_bytes());
        }
    }
    tr.absorb_bytes(b"stage1-y-v", &yv_bytes);
}

/// Draw `count` Stage-1 challenges from `tr` using the certified `Challenge::sample_lane_from_xof`.
fn squeeze_stage1_challenges(tr: &mut Transcript, count: usize) -> Vec<Challenge> {
    tr.absorb_bytes(b"stage1_c_v", b"draw");
    tr.absorb_u64(b"count", count as u64);
    let mut xof = tr.clone_xof();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let c = Challenge::sample_lane_from_xof(&mut xof);
        let mut bytes = [0u8; D];
        for k in 0..D {
            bytes[k] = c.0[k] as u8;
        }
        tr.absorb_raw(&bytes);
        out.push(c);
    }
    out
}

/// Prover-side succinct crop root builder: runs the single-pass `F_{q^4}` sum-check, computes
/// `w_hat`, commits `v_w = D_w * w_hat` and `y_v`, absorbs `(v_w, y_v)` into the transcript,
/// draws Stage-1 challenges `c_v`, folds `z`, builds `Y_0`, and compiles `R_0`.
///
/// Typed error returned by compressed provers when caller inputs violate profile preconditions or
/// when an execution hits a probabilistic completeness or rejection-sampling tail condition.
///
/// In deterministic non-ZK mode, all Fiat--Shamir challenges are deterministic functions of the
/// public statement; if a statement falls into the rare (`<= 2^-44`) tail where Stage-1 response
/// splitting, JL projection nonces, or folded/terminal norm bounds overflow, the prover returns
/// `Err` instead of panicking. In zero-knowledge mode, exhaustion of the local `Rej_0` or `Rej_1`
/// retry budgets likewise returns `Err` instead of panicking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProveError {
    /// Invalid profile, edit descriptor, witness dimensions, or missing/extraneous blinding seed.
    InvalidInput(&'static str),
    /// Stage-1 response split, canonical digit decomposition, or root norm-slack bound failed
    /// (`<= 2^-44` completeness tail in deterministic non-ZK mode).
    RootCompleteness,
    /// Recursive fold level `level` (`1`-indexed) exhausted its JL projection retry budget,
    /// response split capacity, or outgoing norm-slack bound.
    FoldCompleteness { level: usize },
    /// Terminal opening exhausted its JL projection or `Rej_1` retry budget, or exceeded its
    /// Euclidean / infinity norm bound.
    TerminalCompleteness,
}

impl std::fmt::Display for ProveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid prover input: {msg}"),
            Self::RootCompleteness => {
                write!(f, "prover completeness failure at root Stage-1 witness construction")
            }
            Self::FoldCompleteness { level } => {
                write!(f, "prover completeness failure at recursive fold level {level}")
            }
            Self::TerminalCompleteness => {
                write!(f, "prover completeness failure at terminal opening")
            }
        }
    }
}

impl std::error::Error for ProveError {}

/// Returns `Ok((header, rel0, y0, transcript_after_root))` where `transcript_after_root` is ready
/// to feed directly into `fold::prove_fold`, or `Err(ProveError)` if inputs are invalid or the
/// Stage-1 response split hits the `<= 2^-44` completeness tail.
pub fn prove_crop_root(
    params: &greyhound::Params,
    cfg: &CropRootConfig,
    f: &[[u8; D]],
    u_v: &[Rq],
    t: &[Vec<Rq>],
    rect: &CropRect,
) -> Result<(CropRootHeader, LinearRelation, Vec<[i16; D]>, Transcript), ProveError> {
    let (ell_v, ell_w) = validate_crop_geometry(params, rect)
        .ok_or(ProveError::InvalidInput("invalid params or crop geometry"))?;
    if f.len() != params.m * params.r
        || u_v.len() != params.kappa2
        || t.len() != params.r
        || t.iter().any(|ti| ti.len() != params.kappa)
    {
        return Err(ProveError::InvalidInput("witness or commitment dimension mismatch"));
    }

    let w_pub = extract_crop_from_packed(f, rect);
    let root_digest = standalone_root_digest(params, cfg);
    let tmp_cam = CameraProfile::insecure_test(root_digest, params.clone());
    let cam_msg_digest = CameraSignedMsg::digest_from_camera_parts(
        &tmp_cam,
        rect.img_w,
        rect.img_h,
        rect.channels,
        u_v,
    )
    .ok_or(ProveError::InvalidInput("crop geometry exceeds CameraSignedMsg integer bounds"))?;
    let mut tr =
        init_compressed_crop_transcript(&cam_msg_digest, params, cfg, rect, &w_pub, ell_v, ell_w, 1);

    let tau = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let sel = StridedSelection {
        in_start: (rect.y0 * rect.img_w + rect.x0) * rect.channels,
        in_stride: rect.img_w * rect.channels,
        row_len: rect.crop_w * rect.channels,
        num_rows: rect.crop_h,
    };
    let f_bytes: Vec<u8> = f.iter().flat_map(|p| p.iter().copied()).collect();
    let (sumcheck, rho, _final_evals, _peak) =
        prove_selection_u8_single_ext(sel, &tau, &f_bytes, ell_v, &mut tr, 1);

    let (bout, bins) = build_ring_eval_vectors_fq4(&rho, params.m, params.r);
    let mut w_evals = [
        vec![Rq::zero(); params.r],
        vec![Rq::zero(); params.r],
        vec![Rq::zero(); params.r],
        vec![Rq::zero(); params.r],
    ];
    let mut block = [0u64; D];
    for i in 0..params.r {
        let f_i = &f[i * params.m..(i + 1) * params.m];
        let mut accs = [[F::ZERO; D]; 4];
        for (j, elem) in f_i.iter().enumerate() {
            for k in 0..D {
                block[k] = elem[k] as u64;
            }
            for s in 0..4 {
                bins[s][j].mac_small(&block, &mut accs[s]);
            }
        }
        for s in 0..4 {
            w_evals[s][i] = Rq(accs[s]);
        }
    }

    let y_v = combine_outer_w_evals(&bout, &w_evals);
    let w_hat = decompose_w_evals_balanced(&w_evals).ok_or(ProveError::RootCompleteness)?;
    let v_w = commit_w_hat(cfg.seed_dw, cfg.kappa_dw, &w_hat);

    absorb_header_commitments(&mut tr, &v_w, &y_v);
    let c_v = squeeze_stage1_challenges(&mut tr, params.r);

    let mut z = vec![[0i64; D]; params.m];
    for i in 0..params.r {
        let f_i = &f[i * params.m..(i + 1) * params.m];
        for (j, elem) in f_i.iter().enumerate() {
            c_v[i].mac_signed_centered_u8_into(elem, &mut z[j]);
        }
    }

    let witness =
        build_root_witness_crop(t, &w_evals, &z, cfg.split_base).ok_or(ProveError::RootCompleteness)?;
    let rel0 = compile_root_relation_crop(params, cfg, u_v, &v_w, &y_v, &rho, &c_v);
    let header = CropRootHeader { sumcheck, v_w, y_v };
    Ok((header, rel0, witness.y0, tr))
}

/// Verifier-side succinct crop root compiler using PUBLIC DATA and `header` only (zero access to
/// `f`, `t`, `w_evals`, or `z`).
///
/// Verifies canonicality, `sumcheck.claim == w~(tau)`, sum-check rounds, and the zero-safe
/// multiplicative constant-term check `q_t_val * header.y_v.ct() == expected_final`, then
/// derives `c_v` from the transcript and compiles `R_0`. Returns `Some((rel0, tr))` ready to
/// pass straight into `fold::verify_fold`.
pub fn verify_crop_root_header(
    params: &greyhound::Params,
    cfg: &CropRootConfig,
    u_v: &[Rq],
    rect: &CropRect,
    w_pub: &[u8],
    header: &CropRootHeader,
) -> Option<(LinearRelation, Transcript)> {
    let (ell_v, ell_w) = validate_crop_geometry(params, rect)?;
    let m_w = rect.output_len()?;
    if w_pub.len() != m_w
        || u_v.len() != params.kappa2
        || header.v_w.len() != cfg.kappa_dw
        || !(2..=65536).contains(&cfg.split_base)
    {
        return None;
    }
    if !u_v.iter().all(is_canonical_rq)
        || !header.v_w.iter().all(is_canonical_rq)
        || !header.y_v.is_canonical()
    {
        return None;
    }

    let root_digest = standalone_root_digest(params, cfg);
    let tmp_cam = CameraProfile::insecure_test(root_digest, params.clone());
    let cam_msg_digest = CameraSignedMsg::digest_from_camera_parts(
        &tmp_cam,
        rect.img_w,
        rect.img_h,
        rect.channels,
        u_v,
    )?;
    let mut tr =
        init_compressed_crop_transcript(&cam_msg_digest, params, cfg, rect, w_pub, ell_v, ell_w, 1);
    let tau = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let w_eval_claim = eval_mle_u8_par(w_pub, &tau, 1);
    if header.sumcheck.claim != w_eval_claim {
        return None;
    }

    let (expected_final, rho) = verify_sumcheck_ext(&header.sumcheck, ell_v, &mut tr)?;
    let q_t_val = eval_crop_transpose_bilinear_par(rect, &tau, &rho, 1);
    if q_t_val.mul(header.y_v.ct()) != expected_final {
        return None;
    }

    absorb_header_commitments(&mut tr, &header.v_w, &header.y_v);
    let c_v = squeeze_stage1_challenges(&mut tr, params.r);

    let rel0 = compile_root_relation_crop(params, cfg, u_v, &header.v_w, &header.y_v, &rho, &c_v);
    Some((rel0, tr))
}

/// Compile `(rel0, y0, header_valid)` directly from an uncompressed `e2e::CropProof` for
/// cross-checking equivalence with `e2e::verify_crop`.
pub fn compile_root_from_e2e_proof(
    params: &greyhound::Params,
    cfg: &CropRootConfig,
    u_v: &[Rq],
    rect: &CropRect,
    w_pub: &[u8],
    proof: &CropProof,
) -> Option<(bool, LinearRelation, Vec<[i16; D]>, Vec<Rq>, Rq4, Vec<Fq4>, Vec<Challenge>)> {
    let ext = extract_root_witness_from_e2e_proof(params, u_v, rect, w_pub, proof, cfg.split_base)?;
    let v_w = commit_w_hat(cfg.seed_dw, cfg.kappa_dw, ext.witness.w_hat());
    let rel0 = compile_root_relation_crop(
        params,
        cfg,
        u_v,
        &v_w,
        &ext.y_v,
        &ext.rho,
        &ext.c_v,
    );
    Some((ext.header_valid, rel0, ext.witness.y0, v_w, ext.y_v, ext.rho, ext.c_v))
}

// ============================================================================
// General edit (crop + remainder-carrying edits) root witness & root relation
// ============================================================================

/// Remainder-side root configuration for non-crop edits (`divisor > 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemRootConfig {
    /// Rank `kappa_{D,rem}` of the remainder partial-evaluation commitment matrix `D_rem`.
    pub kappa_drem: usize,
    /// AES-128-CTR PRG seed for `D_rem`.
    pub seed_drem: u64,
    /// Balanced split base `b_{z,rem}` for `z_rem = z_{rem,0} + b_{z,rem} * z_{rem,1}` (default `64`).
    pub split_base: i64,
}

/// Zero-knowledge remainder-side root parameters attached to [`ZkEditRootConfig`] when `D_div > 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkRemRootConfig {
    /// Vandermonde-CRT blinding radix `ell_b` for `u_rem` (default `8`, giving `m = 69` at rank `6`).
    pub blind_bits_brem: u32,
    /// Vandermonde-CRT blinding radix `ell_b` for `v_rem` (default `8`, giving `m = 69` at rank `6`).
    pub blind_bits_vrem: u32,
    /// Locked `SC2` hypercube dimension `ell_w = 6 + log2(m_rem) + ceil(log2(r_plane))`.
    pub ell_w: usize,
    /// Locked remainder bit-plane count `L = overlap_weights(D_div).len()`.
    pub l_planes: usize,
    /// 256-bit SHAKE256 PRG matrix seed for `B_{rem,blind}`.
    pub seed_brem_blind_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_rem`.
    pub seed_drem_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_{rem,blind}`.
    pub seed_drem_blind_256: [u8; 32],
}

/// Commitment parameters of an internal byte commitment (the fields of [`greyhound::Params`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkByteParams {
    pub kappa: usize,
    pub kappa2: usize,
    pub m: usize,
    pub r: usize,
    pub seed_a: u64,
    pub seed_b: u64,
    pub beta_sq: u128,
    pub linf_cap: i64,
}

impl ZkByteParams {
    pub fn from_params(p: &greyhound::Params) -> Self {
        Self {
            kappa: p.kappa,
            kappa2: p.kappa2,
            m: p.m,
            r: p.r,
            seed_a: p.seed_a,
            seed_b: p.seed_b,
            beta_sq: p.beta_sq,
            linf_cap: p.linf_cap,
        }
    }

    pub fn to_params(&self) -> greyhound::Params {
        greyhound::Params {
            kappa: self.kappa,
            kappa2: self.kappa2,
            m: self.m,
            r: self.r,
            seed_a: self.seed_a,
            seed_b: self.seed_b,
            beta_sq: self.beta_sq,
            linf_cap: self.linf_cap,
        }
    }
}

/// Zero-knowledge root parameters of an internal byte commitment
/// `u_b = B_b Dig(A_b f_i)_i + B_{b,blind} r_b` to a byte vector `f in [0, 255]^{64 m r}` (chunk
/// `i` is `f[i m .. (i + 1) m]`, entry `k` of ring `i m + j` is vector position
/// `64 (i m + j) + k`), opened at one point of its multilinear extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkByteRootConfig {
    /// Inner matrix `A_b` (rank `kappa`, `m` columns), outer matrix `B_b` (rank `kappa2`) and
    /// chunk count `r`.
    pub params: ZkByteParams,
    /// Rank of the partial-evaluation commitment matrix `D_b`.
    pub kappa_d: usize,
    /// Balanced split base of the Stage-1 response `z_b = z_{b,0} + b * z_{b,1}`.
    pub split_base: i64,
    /// Vandermonde-CRT blinding radix of `u_b`.
    pub blind_bits_b: u32,
    /// Vandermonde-CRT blinding radix of `v_b`.
    pub blind_bits_v: u32,
    /// 256-bit SHAKE256 PRG matrix seed for `B_{b,blind}`.
    pub seed_b_blind_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_b`.
    pub seed_d_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_{b,blind}`.
    pub seed_d_blind_256: [u8; 32],
}

/// Zero-knowledge root parameters attached to [`EditRootConfig`] when `zk == true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkEditRootConfig {
    /// Rank `kappa_alg` of the root algebraic mask commitment `u_alg` (default `5`).
    pub kappa_alg: usize,
    /// Vandermonde-CRT blinding radix `ell_b` for `v_w` (default `8`, giving `m = 69` at rank `6`).
    pub blind_bits_vw: u32,
    /// Vandermonde-CRT blinding radix `ell_b` for `u_alg` (default `8`, giving `m = 61` at rank `5`).
    pub blind_bits_alg: u32,
    /// Locked `SC1` hypercube dimension `ell_v = 6 + log2(m_v) + ceil(log2(r_v))`.
    pub ell_v: usize,
    /// Locked Level-0 exact-norm hypercube dimension `ell_norm_0` covering `64 * N_0 <= 2^{ell_norm_0}`.
    pub ell_norm_0: usize,
    /// 256-bit SHAKE256 PRG matrix seed for `D_w`.
    pub seed_dw_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_{w,blind}`.
    pub seed_dw_blind_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_alg`.
    pub seed_dalg_256: [u8; 32],
    /// 256-bit SHAKE256 PRG matrix seed for `D_{alg,blind}`.
    pub seed_dalg_blind_256: [u8; 32],
    /// Optional remainder-side ZK root parameters (`Some` iff `D_div > 1`).
    pub rem: Option<ZkRemRootConfig>,
    /// Optional table-lookup block of `u_alg` (masks of the zero-knowledge lookup argument and
    /// the coefficient-packed lookup multiplicities).
    pub lookup: Option<ZkLookupRootSpec>,
    /// Optional internal byte commitment opened in the root (the developed image of a
    /// development proof).
    pub w1: Option<ZkByteRootConfig>,
    /// Optional uplink DCT block (a Hop 1 root: development and DCT in one relation, the DCT
    /// reading the byte commitment at a second point; Level-0 norm checked per segment).
    pub dct: Option<crate::hop1_dct::ZkDctRootConfig>,
}

/// Size of the table-lookup block of `u_alg`: `mask_scalars` `F_{q^4}` scalars appended to the
/// algebraic masks, and `mult_len` base-field multiplicities packed one per ring coefficient in
/// `MULT_DIGITS` balanced base-256 digits after the mask digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkLookupRootSpec {
    pub mask_scalars: usize,
    pub mult_len: usize,
}

/// Digits per multiplicity coefficient (balanced base 256).
pub const MULT_DIGITS: usize = 4;
/// Largest committed multiplicity: the top balanced digit stays below `66` in magnitude.
pub const MULT_MAX: u64 = (1 << 30) - 1;

/// Deterministic remainder-side witness block offsets inside a zero-knowledge root witness `Y_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkRemRootLayout {
    pub t_off: usize,
    pub t_len: usize,
    pub w_off: usize,
    pub w_len: usize,
    pub z0_off: usize,
    pub z1_off: usize,
    pub m_rem: usize,
    pub r_brem_off: usize,
    pub m_brem_blind: usize,
    pub r_vrem_off: usize,
    pub m_vrem_blind: usize,
    pub ell_w: usize,
    pub l_planes: usize,
    pub sc2_alg_scalar_base: usize,
    pub sc2_alg_scalars: usize,
}

/// Witness block offsets of an internal byte commitment inside a zero-knowledge root witness:
/// `(t_b_c, w_hat_b, z_b0, z_b1, r_b, r_vb)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkByteRootLayout {
    pub t_off: usize,
    pub t_len: usize,
    pub w_off: usize,
    pub w_len: usize,
    pub z0_off: usize,
    pub z1_off: usize,
    pub m: usize,
    pub r: usize,
    pub r_b_off: usize,
    pub m_b_blind: usize,
    pub r_v_off: usize,
    pub m_v_blind: usize,
}

/// Deterministic witness block offsets for any zero-knowledge edit root witness
/// `Y_0 = (t_v_c, w_hat_v, z_v0, z_v1, r_cam, r_vw [, t_rem_c, w_hat_rem, z_rem0, z_rem1, r_brem, r_vrem], m_alg_hat, r_alg, x_slack_0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkEditRootLayout {
    pub v_t_off: usize,
    pub v_t_len: usize,
    pub v_w_off: usize,
    pub v_w_len: usize,
    pub v_z0_off: usize,
    pub v_z1_off: usize,
    pub m_v: usize,
    pub r_cam_off: usize,
    pub m_cam_blind: usize,
    pub r_vw_off: usize,
    pub m_vw_blind: usize,
    pub rem: Option<ZkRemRootLayout>,
    /// Internal byte commitment block after the remainder block.
    pub w1: Option<ZkByteRootLayout>,
    /// Uplink DCT block after the slack ring `x_slack_off` (then `num_vars` ends the block).
    pub dct: Option<crate::hop1_dct::ZkDctRootLayout>,
    pub m_alg_off: usize,
    pub sc1_mask_scalars: usize,
    pub norm0_mask_scalars: usize,
    /// Lookup mask scalars after the remainder block.
    pub lookup_scalars: usize,
    pub k_alg: usize,
    pub m_alg_rings: usize,
    /// Witness offset of the multiplicity digits (`MULT_DIGITS` rings per packed ring).
    pub mult_off: usize,
    /// Packed multiplicity rings (`ceil(mult_len / 64)`).
    pub mult_rings: usize,
    pub m_alg_hat_len: usize,
    pub r_alg_off: usize,
    pub m_alg_blind: usize,
    pub x_slack_off: usize,
    pub num_vars: usize,
    pub ell_v: usize,
    pub ell_norm_0: usize,
}

impl ZkEditRootLayout {
    /// Compute the deterministic ZK root layout for any canonical edit (either `rem_spec == None`
    /// for `D = 1` edits `Crop`/`Redact`/`CropRedact`, or `rem_spec == Some((params_rem, r_plane,
    /// l_planes, kappa_drem, blind_bits_brem, blind_bits_vrem))` for remainder edits).
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        params_v: &greyhound::Params,
        kappa_dw: usize,
        kappa_alg: usize,
        blind_bits_vw: u32,
        blind_bits_alg: u32,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, u32, u32)>,
        explicit_ell_norm_0: Option<usize>,
    ) -> Option<Self> {
        Self::compute_with_lookup(
            params_v,
            kappa_dw,
            kappa_alg,
            blind_bits_vw,
            blind_bits_alg,
            rem_spec,
            explicit_ell_norm_0,
            None,
        )
    }

    /// [`Self::compute`] with a table-lookup block in `u_alg`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_lookup(
        params_v: &greyhound::Params,
        kappa_dw: usize,
        kappa_alg: usize,
        blind_bits_vw: u32,
        blind_bits_alg: u32,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, u32, u32)>,
        explicit_ell_norm_0: Option<usize>,
        lookup: Option<ZkLookupRootSpec>,
    ) -> Option<Self> {
        Self::compute_full(
            params_v,
            kappa_dw,
            kappa_alg,
            blind_bits_vw,
            blind_bits_alg,
            rem_spec,
            explicit_ell_norm_0,
            lookup,
            None,
        )
    }

    /// [`Self::compute_with_lookup`] with an internal byte commitment block
    /// `w1_spec = (params_b, kappa_d, blind_bits_b, blind_bits_v)` after the remainder block.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_full(
        params_v: &greyhound::Params,
        kappa_dw: usize,
        kappa_alg: usize,
        blind_bits_vw: u32,
        blind_bits_alg: u32,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, u32, u32)>,
        explicit_ell_norm_0: Option<usize>,
        lookup: Option<ZkLookupRootSpec>,
        w1_spec: Option<(&ZkByteParams, usize, u32, u32)>,
    ) -> Option<Self> {
        Self::compute_full_dct(
            params_v,
            kappa_dw,
            kappa_alg,
            blind_bits_vw,
            blind_bits_alg,
            rem_spec,
            explicit_ell_norm_0,
            lookup,
            w1_spec,
            None,
        )
    }

    /// [`Self::compute_full`] with an uplink DCT block after the slack ring (requires the byte
    /// commitment block, which the DCT block opens at a second point).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_full_dct(
        params_v: &greyhound::Params,
        kappa_dw: usize,
        kappa_alg: usize,
        blind_bits_vw: u32,
        blind_bits_alg: u32,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, u32, u32)>,
        explicit_ell_norm_0: Option<usize>,
        lookup: Option<ZkLookupRootSpec>,
        w1_spec: Option<(&ZkByteParams, usize, u32, u32)>,
        dct: Option<&crate::hop1_dct::ZkDctRootConfig>,
    ) -> Option<Self> {
        let dct_len = match (dct, &w1_spec) {
            (Some(dc), Some((pb, kd, _, bv))) => {
                crate::hop1_dct::ZkDctRootLayout::compute(0, dc, pb.r, *kd, *bv)?.block_len()
            }
            (Some(_), None) => return None,
            (None, _) => 0,
        };
        let (lookup_scalars, mult_rings) = match lookup {
            Some(l) if l.mask_scalars > 0 && l.mult_len > 0 => (l.mask_scalars, l.mult_len.div_ceil(D)),
            Some(_) => return None,
            None => (0, 0),
        };
        let mult_digits = MULT_DIGITS.checked_mul(mult_rings)?;
        if !params_v.m.is_power_of_two()
            || params_v.r == 0
            || params_v.kappa == 0
            || params_v.kappa > MAX_LEVEL_RANK
            || params_v.kappa2 == 0
            || params_v.kappa2 > MAX_LEVEL_RANK
            || kappa_dw == 0
            || kappa_dw > MAX_LEVEL_RANK
            || kappa_alg == 0
            || kappa_alg > MAX_LEVEL_RANK
            || !(2..=16).contains(&blind_bits_vw)
            || !(2..=16).contains(&blind_bits_alg)
        {
            return None;
        }
        let ell_m = params_v.m.trailing_zeros() as usize;
        let ell_r = params_v.r.checked_next_power_of_two()?.trailing_zeros() as usize;
        let ell_v = 6usize.checked_add(ell_m)?.checked_add(ell_r)?;
        if ell_v >= usize::BITS as usize {
            return None;
        }

        let v_t_len = BYTE_DIGITS.checked_mul(params_v.kappa)?.checked_mul(params_v.r)?;
        let v_w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(params_v.r)?;
        let m_v = params_v.m;
        let z_total = 2usize.checked_mul(m_v)?;
        let m_cam_blind = zk::cam_blind_cols(params_v.kappa2);
        let m_vw_blind = zk::crt_blind_cols(kappa_dw, blind_bits_vw);
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, blind_bits_alg);
        let sc1_mask_scalars = 1usize.checked_add(2usize.checked_mul(ell_v)?)?;

        let v_t_off = 0usize;
        let v_w_off = v_t_off.checked_add(v_t_len)?;
        let v_z0_off = v_w_off.checked_add(v_w_len)?;
        let v_z1_off = v_z0_off.checked_add(m_v)?;
        let r_cam_off = v_z1_off.checked_add(m_v)?;
        let r_vw_off = r_cam_off.checked_add(m_cam_blind)?;
        let after_v_off = r_vw_off.checked_add(m_vw_blind)?;

        let (rem_partial, sc2_alg_scalars, after_rem_off) = if let Some((
            pr,
            r_plane,
            l_planes,
            kappa_drem,
            blind_bits_brem,
            blind_bits_vrem,
        )) = rem_spec
        {
            if !pr.m.is_power_of_two()
                || pr.r == 0
                || pr.kappa == 0
                || pr.kappa > MAX_LEVEL_RANK
                || pr.kappa2 == 0
                || pr.kappa2 > MAX_LEVEL_RANK
                || r_plane == 0
                || l_planes == 0
                || l_planes > 64
                || pr.r != l_planes.checked_mul(r_plane)?
                || kappa_drem == 0
                || kappa_drem > MAX_LEVEL_RANK
                || !(2..=16).contains(&blind_bits_brem)
                || !(2..=16).contains(&blind_bits_vrem)
            {
                return None;
            }
            let ell_m_rem = pr.m.trailing_zeros() as usize;
            let ell_rp = r_plane.checked_next_power_of_two()?.trailing_zeros() as usize;
            let ell_w = 6usize.checked_add(ell_m_rem)?.checked_add(ell_rp)?;
            if ell_w >= usize::BITS as usize {
                return None;
            }
            let t_off = after_v_off;
            let t_len = BYTE_DIGITS.checked_mul(pr.kappa)?.checked_mul(pr.r)?;
            let w_off = t_off.checked_add(t_len)?;
            let w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(pr.r)?;
            let z0_off = w_off.checked_add(w_len)?;
            let z1_off = z0_off.checked_add(pr.m)?;
            let r_brem_off = z1_off.checked_add(pr.m)?;
            let m_brem_blind = zk::crt_blind_cols(pr.kappa2, blind_bits_brem);
            let r_vrem_off = r_brem_off.checked_add(m_brem_blind)?;
            let m_vrem_blind = zk::crt_blind_cols(kappa_drem, blind_bits_vrem);
            let end_rem = r_vrem_off.checked_add(m_vrem_blind)?;
            let sc2_scalars = 4usize
                .checked_add(3usize.checked_mul(ell_w)?)?
                .checked_add(l_planes)?;
            (
                Some((
                    t_off,
                    t_len,
                    w_off,
                    w_len,
                    z0_off,
                    z1_off,
                    pr.m,
                    r_brem_off,
                    m_brem_blind,
                    r_vrem_off,
                    m_vrem_blind,
                    ell_w,
                    l_planes,
                )),
                sc2_scalars,
                end_rem,
            )
        } else {
            (None, 0usize, after_v_off)
        };

        let (w1, after_w1_off) = match w1_spec {
            Some((pb, kappa_d, blind_bits_b, blind_bits_v)) => {
                if !pb.m.is_power_of_two()
                    || pb.r == 0
                    || pb.kappa == 0
                    || pb.kappa > MAX_LEVEL_RANK
                    || pb.kappa2 == 0
                    || pb.kappa2 > MAX_LEVEL_RANK
                    || kappa_d == 0
                    || kappa_d > MAX_LEVEL_RANK
                    || !(2..=16).contains(&blind_bits_b)
                    || !(2..=16).contains(&blind_bits_v)
                {
                    return None;
                }
                let t_off = after_rem_off;
                let t_len = BYTE_DIGITS.checked_mul(pb.kappa)?.checked_mul(pb.r)?;
                let w_off = t_off.checked_add(t_len)?;
                let w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(pb.r)?;
                let z0_off = w_off.checked_add(w_len)?;
                let z1_off = z0_off.checked_add(pb.m)?;
                let r_b_off = z1_off.checked_add(pb.m)?;
                let m_b_blind = zk::crt_blind_cols(pb.kappa2, blind_bits_b);
                let r_v_off = r_b_off.checked_add(m_b_blind)?;
                let m_v_blind = zk::crt_blind_cols(kappa_d, blind_bits_v);
                let end = r_v_off.checked_add(m_v_blind)?;
                (
                    Some(ZkByteRootLayout {
                        t_off,
                        t_len,
                        w_off,
                        w_len,
                        z0_off,
                        z1_off,
                        m: pb.m,
                        r: pb.r,
                        r_b_off,
                        m_b_blind,
                        r_v_off,
                        m_v_blind,
                    }),
                    end,
                )
            }
            None => (None, after_rem_off),
        };

        let base_n0 = after_w1_off.checked_add(m_alg_blind)?.checked_add(1)?.checked_add(dct_len)?;

        let (ell_norm_0, norm0_mask_scalars, k_alg, m_alg_rings, m_alg_hat_len, num_vars) =
            if let Some(ell) = explicit_ell_norm_0 {
                if !(6..usize::BITS as usize).contains(&ell) {
                    return None;
                }
                let norm0_scalars = 4usize.checked_add(3usize.checked_mul(ell)?)?;
                let k_alg = sc1_mask_scalars
                    .checked_add(norm0_scalars)?
                    .checked_add(sc2_alg_scalars)?
                    .checked_add(lookup_scalars)?;
                let m_alg_rings = packed_fq4_rings(k_alg);
                let m_alg_hat_len = BYTE_DIGITS.checked_mul(m_alg_rings)?.checked_add(mult_digits)?;
                let n_tot = base_n0.checked_add(m_alg_hat_len)?;
                if n_tot > MAX_WITNESS_LEN || n_tot.checked_mul(D)? > (1usize << ell) {
                    return None;
                }
                (ell, norm0_scalars, k_alg, m_alg_rings, m_alg_hat_len, n_tot)
            } else {
                let mut ell = exact_norm_num_vars(base_n0);
                loop {
                    if ell >= usize::BITS as usize {
                        return None;
                    }
                    let norm0_scalars = 4usize.checked_add(3usize.checked_mul(ell)?)?;
                    let k_alg = sc1_mask_scalars
                        .checked_add(norm0_scalars)?
                        .checked_add(sc2_alg_scalars)?
                        .checked_add(lookup_scalars)?;
                    let m_alg_rings = packed_fq4_rings(k_alg);
                    let m_alg_hat_len =
                        BYTE_DIGITS.checked_mul(m_alg_rings)?.checked_add(mult_digits)?;
                    let n_tot = base_n0.checked_add(m_alg_hat_len)?;
                    if n_tot > MAX_WITNESS_LEN {
                        return None;
                    }
                    if n_tot.checked_mul(D)? <= (1usize << ell) {
                        break (ell, norm0_scalars, k_alg, m_alg_rings, m_alg_hat_len, n_tot);
                    }
                    ell += 1;
                }
            };

        let rem = rem_partial.map(
            |(
                t_off,
                t_len,
                w_off,
                w_len,
                z0_off,
                z1_off,
                m_rem,
                r_brem_off,
                m_brem_blind,
                r_vrem_off,
                m_vrem_blind,
                ell_w,
                l_planes,
            )| ZkRemRootLayout {
                t_off,
                t_len,
                w_off,
                w_len,
                z0_off,
                z1_off,
                m_rem,
                r_brem_off,
                m_brem_blind,
                r_vrem_off,
                m_vrem_blind,
                ell_w,
                l_planes,
                sc2_alg_scalar_base: sc1_mask_scalars + norm0_mask_scalars,
                sc2_alg_scalars,
            },
        );

        let m_alg_off = after_w1_off;
        let mult_off = m_alg_off.checked_add(BYTE_DIGITS * m_alg_rings)?;
        let r_alg_off = m_alg_off.checked_add(m_alg_hat_len)?;
        let x_slack_off = r_alg_off.checked_add(m_alg_blind)?;
        debug_assert_eq!(x_slack_off + 1 + dct_len, num_vars);
        let dct_layout = match (dct, &w1_spec) {
            (Some(dc), Some((pb, kd, _, bv))) => {
                let l = crate::hop1_dct::ZkDctRootLayout::compute(x_slack_off + 1, dc, pb.r, *kd, *bv)?;
                debug_assert_eq!(l.end, num_vars);
                Some(l)
            }
            _ => None,
        };
        debug_assert_eq!(v_t_len + v_w_len + z_total + m_cam_blind + m_vw_blind, after_v_off);

        Some(Self {
            v_t_off,
            v_t_len,
            v_w_off,
            v_w_len,
            v_z0_off,
            v_z1_off,
            m_v,
            r_cam_off,
            m_cam_blind,
            r_vw_off,
            m_vw_blind,
            rem,
            w1,
            dct: dct_layout,
            m_alg_off,
            sc1_mask_scalars,
            norm0_mask_scalars,
            lookup_scalars,
            k_alg,
            m_alg_rings,
            mult_off,
            mult_rings,
            m_alg_hat_len,
            r_alg_off,
            m_alg_blind,
            x_slack_off,
            num_vars,
            ell_v,
            ell_norm_0,
        })
    }

    /// Compute and validate the ZK root layout directly from `(params_v, params_rem, r_plane, l_planes, cfg)`.
    pub fn from_config(
        params_v: &greyhound::Params,
        params_rem: Option<&greyhound::Params>,
        r_plane: usize,
        l_planes: usize,
        cfg: &EditRootConfig,
    ) -> Option<Self> {
        if !cfg.zk {
            return None;
        }
        let zc = cfg.zk_cfg.as_ref()?;
        let rem_spec = match (params_rem, cfg.rem, zc.rem) {
            (Some(pr), Some(rc), Some(zrc)) => Some((
                pr,
                r_plane,
                l_planes,
                rc.kappa_drem,
                zrc.blind_bits_brem,
                zrc.blind_bits_vrem,
            )),
            (None, None, None) if r_plane == 0 && l_planes == 0 => None,
            _ => return None,
        };
        let layout = Self::compute_full_dct(
            params_v,
            cfg.kappa_dw,
            zc.kappa_alg,
            zc.blind_bits_vw,
            zc.blind_bits_alg,
            rem_spec,
            Some(zc.ell_norm_0),
            zc.lookup,
            zc.w1.as_ref().map(|b| (&b.params, b.kappa_d, b.blind_bits_b, b.blind_bits_v)),
            zc.dct.as_ref(),
        )?;
        if layout.ell_v != zc.ell_v {
            return None;
        }
        if let (Some(rl), Some(zrc)) = (layout.rem, zc.rem) {
            if rl.ell_w != zrc.ell_w || rl.l_planes != zrc.l_planes {
                return None;
            }
        }
        Some(layout)
    }

    /// Packed `F_{q^4}` gadget spec addressing the entire `k_alg` algebraic mask block inside `m_alg_hat`.
    #[inline]
    pub fn full_alg_spec(&self) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: 0,
            num_scalars: self.k_alg,
        }
    }

    /// Packed `F_{q^4}` gadget spec addressing the `1 + 2 * ell_v` scalars of `g_sc1` inside `m_alg_hat`.
    #[inline]
    pub fn sc1_mask_spec(&self) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: 0,
            num_scalars: self.sc1_mask_scalars,
        }
    }

    /// Public descriptor locating `SC_norm^(0)` and `Y_0`-Schnorr mask scalars inside `m_alg_hat`
    /// immediately after `g_sc1`, handed to Level 1 of `prove_folds_zk` / `verify_folds_zk`.
    #[inline]
    pub fn incoming_norm0_spec(&self) -> ZkIncomingNormSpec {
        ZkIncomingNormSpec {
            norm_num_vars: self.ell_norm_0,
            mask_spec: PackedFq4GadgetSpec {
                offset: self.m_alg_off,
                log_base: BYTE_LOG_BASE,
                digits: BYTE_DIGITS,
                scalar_base: self.sc1_mask_scalars,
                num_scalars: self.norm0_mask_scalars,
            },
        }
    }

    /// Packed `F_{q^4}` gadget spec addressing `[delta_link, g_sc2, delta_nu, mu_Q0, mu_Q1]`
    /// (`4 + 3 * ell_w + L` scalars) inside `m_alg_hat` when `rem` is `Some`.
    #[inline]
    pub fn sc2_alg_spec(&self) -> Option<PackedFq4GadgetSpec> {
        let rl = self.rem?;
        Some(PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: rl.sc2_alg_scalar_base,
            num_scalars: rl.sc2_alg_scalars,
        })
    }

    /// Scalar index of `delta_link` within `m_alg_hat` (`Some` iff `rem` is `Some`).
    #[inline]
    pub fn delta_link_scalar_idx(&self) -> Option<usize> {
        self.rem.map(|rl| rl.sc2_alg_scalar_base)
    }

    /// End of the camera opening blocks `(t_v_c, w_hat_v, z_v0, z_v1, r_cam, r_vw)`.
    #[inline]
    pub fn camera_end(&self) -> usize {
        self.r_vw_off + self.m_vw_blind
    }

    /// Level-0 norm segments of a root with an uplink DCT block (`None` without one).
    pub fn norm_segments(&self, zc: &ZkEditRootConfig) -> Option<crate::sumcheck_ext::NormSegments> {
        let (lay, dc) = (self.dct.as_ref()?, zc.dct.as_ref()?);
        let sg = lay.norm_segments(self.camera_end(), self.x_slack_off, &dc.seg_beta);
        (sg.is_valid() && sg.num_ring_elems == self.num_vars).then_some(sg)
    }

    /// Scalar index of the first lookup mask within `m_alg_hat`, if a lookup block is present.
    #[inline]
    pub fn lookup_scalar_base(&self) -> Option<usize> {
        (self.lookup_scalars > 0).then(|| {
            self.sc1_mask_scalars
                + self.norm0_mask_scalars
                + self.rem.map_or(0, |rl| rl.sc2_alg_scalars)
        })
    }
}

/// Deterministic zero-abort Euclidean norm bound `beta_0` on any zero-knowledge root witness `Y_0`.
///
/// Uses worst-case Stage-1 response norms (`||z_v||_2 <= ceil(27 * r_v * 128 * sqrt(64 * m_v))`
/// and `||z_rem||_2 <= ceil(27 * r_rem * sqrt(64 * m_rem))`) so Stage-1 splitting (`split_base_v =
/// 1024`, `split_base_rem = 64`) and Level-0 binary slack succeed with probability `1`.
pub fn zk_edit_root_beta0(
    params_v: &greyhound::Params,
    rem_params: Option<(&greyhound::Params, i64, u32, u32)>,
    layout: &ZkEditRootLayout,
    split_base_v: i64,
    blind_bits_vw: u32,
    blind_bits_alg: u32,
) -> u64 {
    zk_edit_root_beta0_centered(
        params_v,
        rem_params,
        layout,
        split_base_v,
        blind_bits_vw,
        blind_bits_alg,
        PIXEL_CENTER as u128,
    )
}

/// [`zk_edit_root_beta0`] for a camera witness whose centered entries satisfy
/// `|f - center| <= center`, so the worst-case Stage-1 response norm is
/// `||z_v||_2 <= ceil(27 * r_v * center * sqrt(64 * m_v))` (`center = 128` for 8-bit pixels,
/// `64` for 7-bit Bayer limbs).
pub fn zk_edit_root_beta0_centered(
    params_v: &greyhound::Params,
    rem_params: Option<(&greyhound::Params, i64, u32, u32)>,
    layout: &ZkEditRootLayout,
    split_base_v: i64,
    blind_bits_vw: u32,
    blind_bits_alg: u32,
    center: u128,
) -> u64 {
    ceil_isqrt(zk_edit_root_norm_sq_centered(
        params_v,
        rem_params,
        layout,
        split_base_v,
        blind_bits_vw,
        blind_bits_alg,
        center,
    )) as u64
}

/// Worst-case squared Euclidean norm of a byte-commitment block of a zero-knowledge root witness
/// (`t_b_c`, `w_hat_b`, the split Stage-1 response of centered bytes `|f - 128| <= 128`, and both
/// blinding vectors), by the rules of [`zk_edit_root_beta0`].
pub fn zk_byte_block_norm_sq(cfg: &ZkByteRootConfig, bl: &ZkByteRootLayout) -> u128 {
    assert!((2..=65536).contains(&cfg.split_base), "invalid byte split base");
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    let per_coeff_sq = ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs;
    let d = D as u128;
    let t_sq = (bl.t_len as u128) * d * 128 * 128;
    let w_sq = (4 * bl.r as u128) * d * per_coeff_sq;
    let op = CHALLENGE_OP_NORM_MAX as u128;
    let (r, m) = (bl.r as u128, bl.m as u128);
    let z_unsplit = ceil_isqrt((op * r * 128) * (op * r * 128) * (m * d));
    let (lo, hi) = decomp::split_z_low_range(cfg.split_base);
    let z0_abs = lo.unsigned_abs().max(hi.unsigned_abs()) as u128;
    let z0_sq = m * d * z0_abs * z0_abs;
    let z1_norm = (z_unsplit + ceil_isqrt(z0_sq)).div_ceil(cfg.split_base as u128);
    let half_b = 1u128 << (cfg.blind_bits_b - 1);
    let half_v = 1u128 << (cfg.blind_bits_v - 1);
    let r_b_sq = (bl.m_b_blind as u128) * d * half_b * half_b;
    let r_v_sq = (bl.m_v_blind as u128) * d * half_v * half_v;
    t_sq + w_sq + z0_sq + z1_norm * z1_norm + r_b_sq + r_v_sq
}

/// Squared form of [`zk_edit_root_beta0_centered`] (before the square root).
pub fn zk_edit_root_norm_sq_centered(
    params_v: &greyhound::Params,
    rem_params: Option<(&greyhound::Params, i64, u32, u32)>,
    layout: &ZkEditRootLayout,
    split_base_v: i64,
    blind_bits_vw: u32,
    blind_bits_alg: u32,
    center: u128,
) -> u128 {
    let cam_sq =
        zk_edit_root_camera_norm_sq(params_v, layout, split_base_v, blind_bits_vw, center);
    cam_sq + zk_edit_root_rest_norm_sq(rem_params, layout, blind_bits_alg)
}

/// Worst-case squared norm of the camera opening blocks `(t_v_c, w_hat_v, z_v0, z_v1, r_cam,
/// r_vw)` of a zero-knowledge root witness, by the rules of [`zk_edit_root_norm_sq_centered`].
pub fn zk_edit_root_camera_norm_sq(
    params_v: &greyhound::Params,
    layout: &ZkEditRootLayout,
    split_base_v: i64,
    blind_bits_vw: u32,
    center: u128,
) -> u128 {
    assert!((2..=65536).contains(&split_base_v), "invalid split_base_v");
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    let per_coeff_sq = ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs;

    let t_sq = (layout.v_t_len as u128) * (D as u128) * 128 * 128;
    let w_sq = (4 * params_v.r as u128) * (D as u128) * per_coeff_sq;

    let op = CHALLENGE_OP_NORM_MAX as u128;
    let r_v = params_v.r as u128;
    let m_v = params_v.m as u128;
    let z_unsplit_sq = (op * r_v * center) * (op * r_v * center) * (m_v * (D as u128));
    let beta_2_v_wc = ceil_isqrt(z_unsplit_sq);

    let (lo, hi) = decomp::split_z_low_range(split_base_v);
    let z0_abs = lo.unsigned_abs().max(hi.unsigned_abs()) as u128;
    let z0_sq = m_v * (D as u128) * z0_abs * z0_abs;
    let z1_norm = (beta_2_v_wc + ceil_isqrt(z0_sq)).div_ceil(split_base_v as u128);
    let z1_sq = z1_norm * z1_norm;

    let r_cam_sq = (layout.m_cam_blind as u128) * (D as u128) * 4;
    let half_vw = 1u128 << (blind_bits_vw - 1);
    let r_vw_sq = (layout.m_vw_blind as u128) * (D as u128) * half_vw * half_vw;
    t_sq + w_sq + z0_sq + z1_sq + r_cam_sq + r_vw_sq
}

/// Worst-case squared norm of the algebraic mask block and (if present) the remainder block of a
/// zero-knowledge root witness (everything but the camera opening, the byte commitment and an
/// uplink DCT block).
fn zk_edit_root_rest_norm_sq(
    rem_params: Option<(&greyhound::Params, i64, u32, u32)>,
    layout: &ZkEditRootLayout,
    blind_bits_alg: u32,
) -> u128 {
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    let per_coeff_sq = ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs;
    let op = CHALLENGE_OP_NORM_MAX as u128;
    let half_mult = (MULT_MAX >> (BYTE_LOG_BASE * (MULT_DIGITS as u32 - 1))) as u128 + 2;
    let mult_coeff_sq = ((MULT_DIGITS - 1) as u128) * half8 * half8 + half_mult * half_mult;
    let m_alg_sq = (layout.m_alg_rings as u128) * (D as u128) * per_coeff_sq
        + (layout.mult_rings as u128) * (D as u128) * mult_coeff_sq;
    let half_alg = 1u128 << (blind_bits_alg - 1);
    let r_alg_sq = (layout.m_alg_blind as u128) * (D as u128) * half_alg * half_alg;

    let mut total_sq = m_alg_sq + r_alg_sq;

    if let (Some((pr, split_base_rem, blind_bits_brem, blind_bits_vrem)), Some(rl)) =
        (rem_params, layout.rem)
    {
        assert!((2..=65536).contains(&split_base_rem), "invalid split_base_rem");
        let rem_t_sq = (rl.t_len as u128) * (D as u128) * 128 * 128;
        let rem_w_sq = (4 * pr.r as u128) * (D as u128) * per_coeff_sq;

        let r_rem = pr.r as u128;
        let m_rem = pr.m as u128;
        let z_rem_unsplit_sq = (op * r_rem) * (op * r_rem) * (m_rem * (D as u128));
        let beta_2_rem_wc = ceil_isqrt(z_rem_unsplit_sq);
        let (rlo, rhi) = decomp::split_z_low_range(split_base_rem);
        let rz0_abs = rlo.unsigned_abs().max(rhi.unsigned_abs()) as u128;
        let rz0_sq = m_rem * (D as u128) * rz0_abs * rz0_abs;
        let rz1_norm = (beta_2_rem_wc + ceil_isqrt(rz0_sq)).div_ceil(split_base_rem as u128);
        let rz1_sq = rz1_norm * rz1_norm;

        let half_brem = 1u128 << (blind_bits_brem - 1);
        let r_brem_sq = (rl.m_brem_blind as u128) * (D as u128) * half_brem * half_brem;
        let half_vrem = 1u128 << (blind_bits_vrem - 1);
        let r_vrem_sq = (rl.m_vrem_blind as u128) * (D as u128) * half_vrem * half_vrem;

        total_sq += rem_t_sq + rem_w_sq + rz0_sq + rz1_sq + r_brem_sq + r_vrem_sq;
    }

    total_sq
}

/// Deterministic witness block offsets for a zero-knowledge crop root witness
/// `Y_0 = (t_v_c, w_hat_v, z_v0, z_v1, r_cam, r_vw, m_alg_hat, r_alg, x_slack_0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkCropRootLayout {
    pub v_t_off: usize,
    pub v_t_len: usize,
    pub v_w_off: usize,
    pub v_w_len: usize,
    pub v_z0_off: usize,
    pub v_z1_off: usize,
    pub m_v: usize,
    pub r_cam_off: usize,
    pub m_cam_blind: usize,
    pub r_vw_off: usize,
    pub m_vw_blind: usize,
    pub m_alg_off: usize,
    pub sc1_mask_scalars: usize,
    pub norm0_mask_scalars: usize,
    pub k_alg: usize,
    pub m_alg_rings: usize,
    pub m_alg_hat_len: usize,
    pub r_alg_off: usize,
    pub m_alg_blind: usize,
    pub x_slack_off: usize,
    pub num_vars: usize,
    pub ell_v: usize,
    pub ell_norm_0: usize,
}

impl ZkCropRootLayout {
    /// Compute the deterministic ZK crop root layout for `(params_v, kappa_dw, kappa_alg,
    /// blind_bits_vw, blind_bits_alg)` with either an explicit `ell_norm_0` or the minimal fixed
    /// point satisfying `64 * N_0 <= 2^{ell_norm_0}`.
    pub fn compute(
        params_v: &greyhound::Params,
        kappa_dw: usize,
        kappa_alg: usize,
        blind_bits_vw: u32,
        blind_bits_alg: u32,
        explicit_ell_norm_0: Option<usize>,
    ) -> Option<Self> {
        if !params_v.m.is_power_of_two()
            || params_v.r == 0
            || params_v.kappa == 0
            || params_v.kappa > MAX_LEVEL_RANK
            || params_v.kappa2 == 0
            || params_v.kappa2 > MAX_LEVEL_RANK
            || kappa_dw == 0
            || kappa_dw > MAX_LEVEL_RANK
            || kappa_alg == 0
            || kappa_alg > MAX_LEVEL_RANK
            || !(2..=16).contains(&blind_bits_vw)
            || !(2..=16).contains(&blind_bits_alg)
        {
            return None;
        }
        let ell_m = params_v.m.trailing_zeros() as usize;
        let ell_r = params_v.r.checked_next_power_of_two()?.trailing_zeros() as usize;
        let ell_v = 6usize.checked_add(ell_m)?.checked_add(ell_r)?;
        if ell_v >= usize::BITS as usize {
            return None;
        }

        let v_t_len = BYTE_DIGITS.checked_mul(params_v.kappa)?.checked_mul(params_v.r)?;
        let v_w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(params_v.r)?;
        let m_v = params_v.m;
        let z_total = 2usize.checked_mul(m_v)?;
        let m_cam_blind = zk::cam_blind_cols(params_v.kappa2);
        let m_vw_blind = zk::crt_blind_cols(kappa_dw, blind_bits_vw);
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, blind_bits_alg);
        let sc1_mask_scalars = 1usize.checked_add(2usize.checked_mul(ell_v)?)?;

        let base_n0 = v_t_len
            .checked_add(v_w_len)?
            .checked_add(z_total)?
            .checked_add(m_cam_blind)?
            .checked_add(m_vw_blind)?
            .checked_add(m_alg_blind)?
            .checked_add(1)?;

        let (ell_norm_0, norm0_mask_scalars, k_alg, m_alg_rings, m_alg_hat_len, num_vars) =
            if let Some(ell) = explicit_ell_norm_0 {
                if !(6..usize::BITS as usize).contains(&ell) {
                    return None;
                }
                let norm0_scalars = 4usize.checked_add(3usize.checked_mul(ell)?)?;
                let k_alg = sc1_mask_scalars.checked_add(norm0_scalars)?;
                let m_alg_rings = packed_fq4_rings(k_alg);
                let m_alg_hat_len = BYTE_DIGITS.checked_mul(m_alg_rings)?;
                let n_tot = base_n0.checked_add(m_alg_hat_len)?;
                if n_tot > MAX_WITNESS_LEN || n_tot.checked_mul(D)? > (1usize << ell) {
                    return None;
                }
                (ell, norm0_scalars, k_alg, m_alg_rings, m_alg_hat_len, n_tot)
            } else {
                let mut ell = exact_norm_num_vars(base_n0);
                loop {
                    if ell >= usize::BITS as usize {
                        return None;
                    }
                    let norm0_scalars = 4usize.checked_add(3usize.checked_mul(ell)?)?;
                    let k_alg = sc1_mask_scalars.checked_add(norm0_scalars)?;
                    let m_alg_rings = packed_fq4_rings(k_alg);
                    let m_alg_hat_len = BYTE_DIGITS.checked_mul(m_alg_rings)?;
                    let n_tot = base_n0.checked_add(m_alg_hat_len)?;
                    if n_tot > MAX_WITNESS_LEN {
                        return None;
                    }
                    if n_tot.checked_mul(D)? <= (1usize << ell) {
                        break (ell, norm0_scalars, k_alg, m_alg_rings, m_alg_hat_len, n_tot);
                    }
                    ell += 1;
                }
            };

        let v_t_off = 0usize;
        let v_w_off = v_t_off.checked_add(v_t_len)?;
        let v_z0_off = v_w_off.checked_add(v_w_len)?;
        let v_z1_off = v_z0_off.checked_add(m_v)?;
        let r_cam_off = v_z1_off.checked_add(m_v)?;
        let r_vw_off = r_cam_off.checked_add(m_cam_blind)?;
        let m_alg_off = r_vw_off.checked_add(m_vw_blind)?;
        let r_alg_off = m_alg_off.checked_add(m_alg_hat_len)?;
        let x_slack_off = r_alg_off.checked_add(m_alg_blind)?;
        debug_assert_eq!(x_slack_off + 1, num_vars);

        Some(Self {
            v_t_off,
            v_t_len,
            v_w_off,
            v_w_len,
            v_z0_off,
            v_z1_off,
            m_v,
            r_cam_off,
            m_cam_blind,
            r_vw_off,
            m_vw_blind,
            m_alg_off,
            sc1_mask_scalars,
            norm0_mask_scalars,
            k_alg,
            m_alg_rings,
            m_alg_hat_len,
            r_alg_off,
            m_alg_blind,
            x_slack_off,
            num_vars,
            ell_v,
            ell_norm_0,
        })
    }

    /// Compute and validate the layout directly from `(params_v, cfg)`.
    pub fn from_config(params_v: &greyhound::Params, cfg: &EditRootConfig) -> Option<Self> {
        if !cfg.zk || cfg.rem.is_some() {
            return None;
        }
        let zc = cfg.zk_cfg.as_ref()?;
        let layout = Self::compute(
            params_v,
            cfg.kappa_dw,
            zc.kappa_alg,
            zc.blind_bits_vw,
            zc.blind_bits_alg,
            Some(zc.ell_norm_0),
        )?;
        if layout.ell_v != zc.ell_v {
            return None;
        }
        Some(layout)
    }

    /// Packed `F_{q^4}` gadget spec addressing the `1 + 2 * ell_v` scalars of `g_sc1` inside `m_alg_hat`.
    #[inline]
    pub fn sc1_mask_spec(&self) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: 0,
            num_scalars: self.sc1_mask_scalars,
        }
    }

    /// Public descriptor locating `SC_norm^(0)` and `Y_0`-Schnorr mask scalars inside `m_alg_hat`
    /// immediately after `g_sc1`, handed to Level 1 of `prove_folds_zk` / `verify_folds_zk`.
    #[inline]
    pub fn incoming_norm0_spec(&self) -> ZkIncomingNormSpec {
        ZkIncomingNormSpec {
            norm_num_vars: self.ell_norm_0,
            mask_spec: PackedFq4GadgetSpec {
                offset: self.m_alg_off,
                log_base: BYTE_LOG_BASE,
                digits: BYTE_DIGITS,
                scalar_base: self.sc1_mask_scalars,
                num_scalars: self.norm0_mask_scalars,
            },
        }
    }
}

/// Root relation configuration for any canonical edit (`Crop`, `Grayscale`, `BoxBlur`, `Resize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditRootConfig {
    /// Rank `kappa_{D,w}` of the camera partial-evaluation commitment matrix `D_w`.
    pub kappa_dw: usize,
    /// AES-128-CTR PRG seed for `D_w` (non-ZK path).
    pub seed_dw: u64,
    /// Balanced split base `b_{z,v}` for `z_v = z_{v,0} + b_{z,v} * z_{v,1}` (default `1024`).
    pub split_base_v: i64,
    /// Optional remainder-side root configuration (`None` for crop, `Some` for remainder edits).
    pub rem: Option<RemRootConfig>,
    /// Target Euclidean norm bound `beta_0` on the combined root witness `Y_0`.
    pub beta_0: u64,
    /// When `true`, gates the root relation and wire codec into zero-knowledge mode.
    pub zk: bool,
    /// Zero-knowledge root commitment/mask configuration (`Some` iff `zk == true`).
    pub zk_cfg: Option<ZkEditRootConfig>,
}

impl EditRootConfig {
    /// Construct a non-ZK `EditRootConfig` computing `beta_0` directly from `params_v` and optional
    /// remainder parameters `(params_rem, kappa_drem, seed_drem, split_base_rem)`.
    pub fn for_params(
        params_v: &greyhound::Params,
        kappa_dw: usize,
        seed_dw: u64,
        split_base_v: i64,
        rem_spec: Option<(&greyhound::Params, usize, u64, i64)>,
    ) -> Self {
        let beta_0 = edit_root_beta0_from_params(
            params_v,
            split_base_v,
            rem_spec.map(|(pr, _, _, sb)| (pr, sb)),
        );
        let rem = rem_spec.map(|(_, kappa_drem, seed_drem, split_base)| RemRootConfig {
            kappa_drem,
            seed_drem,
            split_base,
        });
        Self { kappa_dw, seed_dw, split_base_v, rem, beta_0, zk: false, zk_cfg: None }
    }

    /// Construct a zero-knowledge crop / `D = 1` `EditRootConfig` (`divisor == 1`) with 256-bit
    /// PRG seeds derived from `edit_seed`, higher-radix blinding (`ell_b = 8`), and deterministic
    /// zero-abort `beta_0`.
    pub fn for_crop_zk(
        params_v: &greyhound::Params,
        edit_seed: &[u8; 32],
        kappa_dw: usize,
        kappa_alg: usize,
        split_base_v: i64,
    ) -> Self {
        Self::for_edit_zk(params_v, edit_seed, kappa_dw, kappa_alg, split_base_v, None, None)
    }

    /// Construct a zero-knowledge `EditRootConfig` for any canonical edit (either `rem_spec == None`
    /// for `D = 1` edits `Crop`/`Redact`/`CropRedact`, or `rem_spec == Some((params_rem, r_plane,
    /// l_planes, kappa_drem, split_base_rem))` for remainder edits `Grayscale`/`BoxBlur`/`Resize`),
    /// with optional explicit `ell_norm_0` override (`None` selects the minimal fixed point).
    #[allow(clippy::too_many_arguments)]
    pub fn for_edit_zk(
        params_v: &greyhound::Params,
        edit_seed: &[u8; 32],
        kappa_dw: usize,
        kappa_alg: usize,
        split_base_v: i64,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, i64)>,
        explicit_ell_norm_0: Option<usize>,
    ) -> Self {
        Self::for_edit_zk_with_lookup(
            params_v,
            edit_seed,
            kappa_dw,
            kappa_alg,
            split_base_v,
            rem_spec,
            explicit_ell_norm_0,
            None,
        )
    }

    /// [`Self::for_edit_zk`] with an optional table-lookup block in `u_alg`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_edit_zk_with_lookup(
        params_v: &greyhound::Params,
        edit_seed: &[u8; 32],
        kappa_dw: usize,
        kappa_alg: usize,
        split_base_v: i64,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, i64)>,
        explicit_ell_norm_0: Option<usize>,
        lookup: Option<ZkLookupRootSpec>,
    ) -> Self {
        Self::for_develop_zk(
            params_v,
            edit_seed,
            kappa_dw,
            kappa_alg,
            split_base_v,
            rem_spec,
            explicit_ell_norm_0,
            lookup,
            None,
            None,
        )
    }

    /// [`Self::for_edit_zk_with_lookup`] with an optional internal byte commitment
    /// `w1_spec = (params_b, kappa_d, split_base_b)` (matrix seeds of the blinding and
    /// partial-evaluation commitments derived from `edit_seed`).
    #[allow(clippy::too_many_arguments)]
    pub fn for_develop_zk(
        params_v: &greyhound::Params,
        edit_seed: &[u8; 32],
        kappa_dw: usize,
        kappa_alg: usize,
        split_base_v: i64,
        rem_spec: Option<(&greyhound::Params, usize, usize, usize, i64)>,
        explicit_ell_norm_0: Option<usize>,
        lookup: Option<ZkLookupRootSpec>,
        w1_spec: Option<(greyhound::Params, usize, i64)>,
        dct: Option<crate::hop1_dct::ZkDctRootConfig>,
    ) -> Self {
        let layout_rem = rem_spec.map(|(pr, r_plane, l_planes, kappa_drem, _)| {
            (pr, r_plane, l_planes, kappa_drem, ROOT_BLIND_BITS, ROOT_BLIND_BITS)
        });
        let w1 = w1_spec.map(|(params, kappa_d, split_base)| ZkByteRootConfig {
            params: ZkByteParams::from_params(&params),
            kappa_d,
            split_base,
            blind_bits_b: ROOT_BLIND_BITS,
            blind_bits_v: ROOT_BLIND_BITS,
            seed_b_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Bw1_blind"),
            seed_d_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Dw1"),
            seed_d_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Dw1_blind"),
        });
        let mut dct = dct;
        let layout = ZkEditRootLayout::compute_full_dct(
            params_v,
            kappa_dw,
            kappa_alg,
            ROOT_BLIND_BITS,
            ROOT_BLIND_BITS,
            layout_rem,
            explicit_ell_norm_0,
            lookup,
            w1.as_ref().map(|b| (&b.params, b.kappa_d, b.blind_bits_b, b.blind_bits_v)),
            dct.as_ref(),
        )
        .expect("invalid ZK edit root parameters");
        let beta_rem = rem_spec.map(|(pr, _, _, _, split_base_rem)| {
            (pr, split_base_rem, ROOT_BLIND_BITS, ROOT_BLIND_BITS)
        });
        let mut norm_sq = zk_edit_root_norm_sq_centered(
            params_v,
            beta_rem,
            &layout,
            split_base_v,
            ROOT_BLIND_BITS,
            ROOT_BLIND_BITS,
            PIXEL_CENTER as u128,
        );
        if let (Some(b), Some(bl)) = (&w1, &layout.w1) {
            norm_sq += zk_byte_block_norm_sq(b, bl);
        }
        let mut beta_0 = ceil_isqrt(norm_sq) as u64;
        // With an uplink DCT block the Level-0 norm is checked per segment: camera opening,
        // development blocks, the four parts of the output block, DCT blocks; `beta_0` is their
        // combined bound.
        if let (Some(dc), Some(dl), Some(b)) = (dct.as_mut(), layout.dct.as_ref(), w1.as_ref()) {
            let cam_sq = zk_edit_root_camera_norm_sq(
                params_v,
                &layout,
                split_base_v,
                ROOT_BLIND_BITS,
                PIXEL_CENTER as u128,
            );
            let (out_sq, dct_sq) = crate::hop1_dct::dct_block_norms_sq(dc, dl, b);
            let [tw_sq, z0_sq, z1_sq, r_sq] = out_sq;
            dc.seg_beta = [cam_sq, norm_sq - cam_sq, tw_sq, z0_sq, z1_sq, r_sq, dct_sq].map(|v| ceil_isqrt(v) as u64);
            let tot: u128 = dc.seg_beta.iter().map(|&b| (b as u128) * (b as u128)).sum();
            beta_0 = ceil_isqrt(tot) as u64;
        }
        let (rem, zk_rem) = match (rem_spec, layout.rem) {
            (Some((_, _, _, kappa_drem, split_base_rem)), Some(rl)) => (
                Some(RemRootConfig {
                    kappa_drem,
                    seed_drem: 0,
                    split_base: split_base_rem,
                }),
                Some(ZkRemRootConfig {
                    blind_bits_brem: ROOT_BLIND_BITS,
                    blind_bits_vrem: ROOT_BLIND_BITS,
                    ell_w: rl.ell_w,
                    l_planes: rl.l_planes,
                    seed_brem_blind_256: derive_matrix_seed_256_ntt(
                        edit_seed,
                        0,
                        b"zk_ed_Brem_blind",
                    ),
                    seed_drem_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Drem"),
                    seed_drem_blind_256: derive_matrix_seed_256_ntt(
                        edit_seed,
                        0,
                        b"zk_ed_Drem_blind",
                    ),
                }),
            ),
            (None, None) => (None, None),
            _ => unreachable!(),
        };
        Self {
            kappa_dw,
            seed_dw: 0,
            split_base_v,
            rem,
            beta_0,
            zk: true,
            zk_cfg: Some(ZkEditRootConfig {
                kappa_alg,
                blind_bits_vw: ROOT_BLIND_BITS,
                blind_bits_alg: ROOT_BLIND_BITS,
                ell_v: layout.ell_v,
                ell_norm_0: layout.ell_norm_0,
                seed_dw_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Dw"),
                seed_dw_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Dw_blind"),
                seed_dalg_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Dalg"),
                seed_dalg_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_ed_Dalg_blind"),
                rem: zk_rem,
                lookup,
                w1,
                dct,
            }),
        }
    }
}

/// Combined root witness `Y_0 = (t_v_c, w_hat_v, z_v0, z_v1 [, t_rem_c, w_hat_rem, z_rem0, z_rem1])`
/// in `Vec<[i16; 64]>`.
#[derive(Clone)]
pub struct EditRootWitness {
    pub y0: Vec<[i16; D]>,
    pub v_t_len: usize,
    pub v_w_len: usize,
    pub v_m: usize,
    pub rem_t_len: usize,
    pub rem_w_len: usize,
    pub rem_m: usize,
}

impl EditRootWitness {
    #[inline]
    pub fn v_w_hat(&self) -> &[[i16; D]] {
        &self.y0[self.v_t_len..self.v_t_len + self.v_w_len]
    }

    #[inline]
    pub fn rem_offset(&self) -> usize {
        self.v_t_len + self.v_w_len + 2 * self.v_m
    }

    #[inline]
    pub fn rem_w_hat(&self) -> &[[i16; D]] {
        let off = self.rem_offset() + self.rem_t_len;
        &self.y0[off..off + self.rem_w_len]
    }
}

/// Build the combined root witness `Y_0` concatenating the camera image blocks
/// `(t_v_c, w_hat_v, z_v0, z_v1)` and (when `rem.is_some()`) the remainder bit-plane blocks
/// `(t_rem_c, w_hat_rem, z_rem0, z_rem1)`.
///
/// The remainder response `z_rem` must be the literal `{0, 1}` folded response
/// `sum_i c_rem[i] * b_rem[i]` over `Z[X]/(X^64 + 1)` with zero centering offset.
#[allow(clippy::type_complexity)]
pub fn build_root_witness_edit(
    t_v: &[Vec<Rq>],
    w_evals_v: &[Vec<Rq>; 4],
    z_v: &[[i64; D]],
    split_base_v: i64,
    rem: Option<(&[Vec<Rq>], &[Vec<Rq>; 4], &[[i64; D]], i64)>,
) -> Option<EditRootWitness> {
    let v_part = build_root_witness_crop(t_v, w_evals_v, z_v, split_base_v)?;
    let (v_t_len, v_w_len, v_m) = (v_part.t_len, v_part.w_len, v_part.m);
    let mut y0 = v_part.y0;
    if let Some((t_rem, w_evals_rem, z_rem, split_base_rem)) = rem {
        let rem_part = build_root_witness_crop(t_rem, w_evals_rem, z_rem, split_base_rem)?;
        let (rem_t_len, rem_w_len, rem_m) = (rem_part.t_len, rem_part.w_len, rem_part.m);
        y0.reserve_exact(rem_part.y0.len());
        y0.extend_from_slice(&rem_part.y0);
        Some(EditRootWitness { y0, v_t_len, v_w_len, v_m, rem_t_len, rem_w_len, rem_m })
    } else {
        Some(EditRootWitness { y0, v_t_len, v_w_len, v_m, rem_t_len: 0, rem_w_len: 0, rem_m: 0 })
    }
}

/// Public remainder-side inputs to [`compile_root_relation_edit_with_threads`] (present iff `divisor > 1`).
pub struct RemRelationInputs<'a> {
    pub params_rem: &'a greyhound::Params,
    pub r_plane: usize,
    pub l_planes: usize,
    pub u_rem: &'a [Rq],
    pub v_rem: &'a [Rq],
    pub y_rem: &'a Rq4,
    pub sigma_rem: &'a [Fq4],
    pub eta_fold: Fq4,
    pub c_rem: &'a [Challenge],
}

/// Compile the structured root relation `R_0` for any canonical edit solely from public
/// parameters, proof header commitments, sum-check evaluation points, and Stage-1 challenges.
///
/// Produces `kappa_bv + kappa_dw + kappa_v + 8` full-ring rows for crop (`31` / `38`), plus
/// `kappa_brem + kappa_drem + kappa_rem + 8` remainder rows (`+35`, total `66` / `73`) when
/// `rem` is `Some`, and `0` constant-term rows.
///
/// Camera rows `1..=5` include the `-128` byte centering bias on `(B_v, A_0, bin_v)`. Remainder
/// rows `6..=10` apply `-128` affine recentering only on outer-commitment digits `t_rem_c`
/// (`B_rem`), while inner commitment (`A_rem`) and inner evaluation (`bin_rem`) operate directly
/// on literal `{0, 1}` remainder bit-planes with zero input-centering offset.
#[allow(clippy::too_many_arguments)]
pub fn compile_root_relation_edit_with_threads(
    params_v: &greyhound::Params,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    v_w: &[Rq],
    y_v: &Rq4,
    sigma_v: &[Fq4],
    c_v: &[Challenge],
    rem: Option<&RemRelationInputs<'_>>,
    threads: usize,
) -> LinearRelation {
    compile_root_relation_edit_inner(params_v, cfg, u_v, v_w, y_v, sigma_v, c_v, rem, None, threads)
}

#[allow(clippy::too_many_arguments)]
fn compile_root_relation_edit_inner(
    params_v: &greyhound::Params,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    v_w: &[Rq],
    y_v: &Rq4,
    sigma_v: &[Fq4],
    c_v: &[Challenge],
    rem: Option<&RemRelationInputs<'_>>,
    vk: Option<&VerifierKey>,
    threads: usize,
) -> LinearRelation {
    assert_eq!(cfg.rem.is_some(), rem.is_some(), "cfg.rem presence must match rem inputs");
    assert!(params_v.m.is_power_of_two(), "m_v must be a power of two");
    assert_eq!(u_v.len(), params_v.kappa2, "u_v length must equal params_v.kappa2");
    assert_eq!(v_w.len(), cfg.kappa_dw, "v_w length must equal cfg.kappa_dw");
    assert_eq!(c_v.len(), params_v.r, "c_v length must equal params_v.r");

    let kappa_v = params_v.kappa;
    let kappa_bv = params_v.kappa2;
    let m_v = params_v.m;
    let r_v = params_v.r;
    let ell_m_v = m_v.trailing_zeros() as usize;
    assert!(sigma_v.len() >= 6 + ell_m_v, "sigma_v too short for m_v={m_v}");

    let v_t_off = 0usize;
    let v_t_len = BYTE_DIGITS * kappa_v * r_v;
    let v_w_off = v_t_off + v_t_len;
    let v_w_len = 4 * BYTE_DIGITS * r_v;
    let v_z0_off = v_w_off + v_w_len;
    let v_z1_off = v_z0_off + m_v;
    let v_total_len = crop_root_witness_len(kappa_v, r_v, m_v);

    let (num_vars, row_cap) = match (cfg.rem, rem) {
        (Some(rc), Some(ri)) => (
            edit_root_witness_len(
                kappa_v,
                r_v,
                m_v,
                Some((ri.params_rem.kappa, ri.params_rem.r, ri.params_rem.m)),
            ),
            edit_root_row_count(
                kappa_v,
                kappa_bv,
                cfg.kappa_dw,
                Some((ri.params_rem.kappa, ri.params_rem.kappa2, rc.kappa_drem)),
            ),
        ),
        (None, None) => (v_total_len, crop_root_row_count(kappa_v, kappa_bv, cfg.kappa_dw)),
        _ => unreachable!(),
    };

    let bz_v_f = i64_to_f(cfg.split_base_v);
    let b256 = b_256_rq();
    let c_v_rq: Vec<Rq> = c_v.iter().map(Challenge::to_rq).collect();
    let mut sum_c_v = Rq::zero();
    for ci in &c_v_rq {
        sum_c_v = sum_c_v.add(ci);
    }
    let neg_sum_c_v = neg_rq(&sum_c_v);

    let mut rows = Vec::with_capacity(row_cap);

    // Row 1 (kappa_bv rows): B_v * t_v_c == u_v - 128 * B_v * J.
    let pre_bias_bv = vk.map(|k| k.bias_bv.as_slice()).filter(|v| v.len() == kappa_bv);
    let computed_sums_bv;
    let sums_bv_opt = if pre_bias_bv.is_some() {
        None
    } else {
        computed_sums_bv =
            prg_row_sums_par(params_v.seed_b, MatrixDomain::Coeff, kappa_bv, v_t_len, threads);
        Some(computed_sums_bv.as_slice())
    };
    for a in 0..kappa_bv {
        let bias_b = match pre_bias_bv {
            Some(pre) => pre[a],
            None => mul_by_center_ones(&sums_bv_opt.unwrap()[a]),
        };
        let rhs = u_v[a].sub(&bias_b);
        rows.push(LinearRow::new(
            vec![RowTerm::PrgMatrixRow {
                seed: params_v.seed_b,
                domain: MatrixDomain::Coeff,
                row_idx: a,
                offset: v_t_off,
                len: v_t_len,
                scale: F::ONE,
            }],
            rhs,
        ));
    }

    // Row 2 (kappa_dw rows): D_w * w_hat_v == v_w.
    for a in 0..cfg.kappa_dw {
        rows.push(LinearRow::new(
            vec![RowTerm::PrgMatrixRow {
                seed: cfg.seed_dw,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: v_w_off,
                len: v_w_len,
                scale: F::ONE,
            }],
            v_w[a],
        ));
    }

    // Row 3 (kappa_v rows): A_0 * (z_v0 + b_{z,v} * z_v1) - sum_i c_v[i] * G(t_v_c[i,a])
    //   == (sum_i c_v[i]) * (b_256 - 128 * A_0 * J).
    let pre_a0_rhs = vk.map(|k| k.a0_bias_rhs.as_slice()).filter(|v| v.len() == kappa_v);
    let computed_sums_av;
    let sums_av_opt = if pre_a0_rhs.is_some() {
        None
    } else {
        computed_sums_av =
            prg_row_sums_par(params_v.seed_a, MatrixDomain::Coeff, kappa_v, m_v, threads);
        Some(computed_sums_av.as_slice())
    };
    for a in 0..kappa_v {
        let base_rhs = match pre_a0_rhs {
            Some(pre) => pre[a],
            None => b256.sub(&mul_by_center_ones(&sums_av_opt.unwrap()[a])),
        };
        let rhs = sum_c_v.mul(&base_rhs);
        let entries: Vec<(usize, Rq)> = (0..r_v)
            .map(|i| (v_t_off + (i * kappa_v + a) * BYTE_DIGITS, neg_rq(&c_v_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRowSplit {
                    seed: params_v.seed_a,
                    domain: MatrixDomain::Coeff,
                    row_idx: a,
                    offset0: v_z0_off,
                    offset1: v_z1_off,
                    len: m_v,
                    scale1: bz_v_f,
                },
                RowTerm::GadgetWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                },
            ],
            rhs,
        ));
    }

    // Row 4 (4 rows): <z_v0 + b_{z,v} * z_v1, bin_v[s]> - sum_i c_v[i] * G(w_hat_v[s,i])
    //   == -(sum_i c_v[i]) * (128 * 1_Rq * g_v.c[s]).
    let g_v = build_g_rq4(&sigma_v[0..6]);
    let sigma_v_in = sigma_v[6..6 + ell_m_v].to_vec();
    for s in 0..4 {
        let w_bias = mul_by_center_ones(&g_v.c[s]);
        let rhs = neg_sum_c_v.mul(&w_bias);
        let entries: Vec<(usize, Rq)> = (0..r_v)
            .map(|i| (v_w_off + (s * r_v + i) * BYTE_DIGITS, neg_rq(&c_v_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::TensorEvalFq4Split {
                    g: g_v,
                    rho_in: sigma_v_in.clone(),
                    limb: s as u8,
                    offset0: v_z0_off,
                    offset1: v_z1_off,
                    scale1: bz_v_f,
                },
                RowTerm::GadgetWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                },
            ],
            rhs,
        ));
    }

    // Row 5 (4 rows): sum_i (bout_v[i] * G(w_hat_v[0..4, i]))_s == y_v.c[s].
    let bout_v = &eq_table_ext(&sigma_v[6 + ell_m_v..])[0..r_v];
    for s in 0..4 {
        let mut entries = Vec::with_capacity(4 * r_v);
        for i in 0..r_v {
            let lw = fq4_limb_weights(bout_v[i], s as u8);
            for a in 0..4 {
                entries.push((v_w_off + (a * r_v + i) * BYTE_DIGITS, lw[a]));
            }
        }
        rows.push(LinearRow::new(
            vec![RowTerm::GadgetScalarWeighted {
                log_base: BYTE_LOG_BASE,
                digits: BYTE_DIGITS,
                entries,
            }],
            y_v.c[s],
        ));
    }

    // Rows 6..=10: remainder side (present iff divisor > 1).
    if let (Some(rc), Some(ri)) = (cfg.rem, rem) {
        let pr = ri.params_rem;
        let kappa_rem = pr.kappa;
        let kappa_brem = pr.kappa2;
        let m_rem = pr.m;
        let r_rem = pr.r;
        assert!(m_rem.is_power_of_two(), "m_rem must be a power of two");
        assert_eq!(r_rem, ri.l_planes * ri.r_plane, "r_rem must equal l_planes * r_plane");
        assert_eq!(ri.u_rem.len(), kappa_brem, "u_rem length must equal params_rem.kappa2");
        assert_eq!(ri.v_rem.len(), rc.kappa_drem, "v_rem length must equal kappa_drem");
        assert_eq!(ri.c_rem.len(), r_rem, "c_rem length must equal r_rem");

        let ell_m_rem = m_rem.trailing_zeros() as usize;
        assert!(ri.sigma_rem.len() >= 6 + ell_m_rem, "sigma_rem too short for m_rem={m_rem}");

        let rem_t_off = v_total_len;
        let rem_t_len = BYTE_DIGITS * kappa_rem * r_rem;
        let rem_w_off = rem_t_off + rem_t_len;
        let rem_w_len = 4 * BYTE_DIGITS * r_rem;
        let rem_z0_off = rem_w_off + rem_w_len;
        let rem_z1_off = rem_z0_off + m_rem;

        let bz_rem_f = i64_to_f(rc.split_base);
        let c_rem_rq: Vec<Rq> = ri.c_rem.iter().map(Challenge::to_rq).collect();
        let mut sum_c_rem = Rq::zero();
        for ci in &c_rem_rq {
            sum_c_rem = sum_c_rem.add(ci);
        }

        // Row 6 (kappa_brem rows): B_rem * t_rem_c == u_rem - 128 * B_rem * J.
        let pre_bias_brem = vk
            .and_then(|k| k.bias_brem.as_deref())
            .filter(|v| v.len() == kappa_brem);
        let computed_sums_brem;
        let sums_brem_opt = if pre_bias_brem.is_some() {
            None
        } else {
            computed_sums_brem =
                prg_row_sums_par(pr.seed_b, MatrixDomain::Ntt, kappa_brem, rem_t_len, threads);
            Some(computed_sums_brem.as_slice())
        };
        for a in 0..kappa_brem {
            let bias_b = match pre_bias_brem {
                Some(pre) => pre[a],
                None => mul_by_center_ones(&sums_brem_opt.unwrap()[a]),
            };
            let rhs = ri.u_rem[a].sub(&bias_b);
            rows.push(LinearRow::new(
                vec![RowTerm::PrgMatrixRow {
                    seed: pr.seed_b,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: rem_t_off,
                    len: rem_t_len,
                    scale: F::ONE,
                }],
                rhs,
            ));
        }

        // Row 7 (kappa_drem rows): D_rem * w_hat_rem == v_rem.
        for a in 0..rc.kappa_drem {
            rows.push(LinearRow::new(
                vec![RowTerm::PrgMatrixRow {
                    seed: rc.seed_drem,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: rem_w_off,
                    len: rem_w_len,
                    scale: F::ONE,
                }],
                ri.v_rem[a],
            ));
        }

        // Row 8 (kappa_rem rows): literal {0, 1} bits (zero centering offset on b_rem):
        //   A_rem * (z_rem0 + b_{z,rem} * z_rem1) - sum_i c_rem[i] * G(t_rem_c[i,a])
        //     == (sum_i c_rem[i]) * b_256.
        let rhs_a_rem = sum_c_rem.mul(&b256);
        for a in 0..kappa_rem {
            let entries: Vec<(usize, Rq)> = (0..r_rem)
                .map(|i| (rem_t_off + (i * kappa_rem + a) * BYTE_DIGITS, neg_rq(&c_rem_rq[i])))
                .collect();
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRowSplit {
                        seed: pr.seed_a,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset0: rem_z0_off,
                        offset1: rem_z1_off,
                        len: m_rem,
                        scale1: bz_rem_f,
                    },
                    RowTerm::GadgetWeighted {
                        log_base: BYTE_LOG_BASE,
                        digits: BYTE_DIGITS,
                        entries,
                    },
                ],
                rhs_a_rem,
            ));
        }

        // Row 9 (4 rows): literal {0, 1} bits -> zero RHS bias:
        //   <z_rem0 + b_{z,rem} * z_rem1, bin_rem[s]> - sum_i c_rem[i] * G(w_hat_rem[s,i]) == 0.
        let g_rem = build_g_rq4(&ri.sigma_rem[0..6]);
        let sigma_rem_in = ri.sigma_rem[6..6 + ell_m_rem].to_vec();
        for s in 0..4 {
            let entries: Vec<(usize, Rq)> = (0..r_rem)
                .map(|i| (rem_w_off + (s * r_rem + i) * BYTE_DIGITS, neg_rq(&c_rem_rq[i])))
                .collect();
            rows.push(LinearRow::new(
                vec![
                    RowTerm::TensorEvalFq4Split {
                        g: g_rem,
                        rho_in: sigma_rem_in.clone(),
                        limb: s as u8,
                        offset0: rem_z0_off,
                        offset1: rem_z1_off,
                        scale1: bz_rem_f,
                    },
                    RowTerm::GadgetWeighted {
                        log_base: BYTE_LOG_BASE,
                        digits: BYTE_DIGITS,
                        entries,
                    },
                ],
                Rq::zero(),
            ));
        }

        // Row 10 (4 rows): power-weighted compact-plane outer combination:
        //   sum_{l, i} (eta_fold^l * bout_plane[i] * G(w_hat_rem[0..4, l*r_plane + i]))_s == y_rem.c[s].
        let bout_plane = &eq_table_ext(&ri.sigma_rem[6 + ell_m_rem..])[0..ri.r_plane];
        let mut bout_rem = Vec::with_capacity(r_rem);
        let mut eta_pow = Fq4::ONE;
        for _ in 0..ri.l_planes {
            for &bp in bout_plane {
                bout_rem.push(eta_pow.mul(bp));
            }
            eta_pow = eta_pow.mul(ri.eta_fold);
        }
        for s in 0..4 {
            let mut entries = Vec::with_capacity(4 * r_rem);
            for idx in 0..r_rem {
                let lw = fq4_limb_weights(bout_rem[idx], s as u8);
                for a in 0..4 {
                    entries.push((rem_w_off + (a * r_rem + idx) * BYTE_DIGITS, lw[a]));
                }
            }
            rows.push(LinearRow::new(
                vec![RowTerm::GadgetScalarWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                }],
                ri.y_rem.c[s],
            ));
        }
    }

    LinearRelation { num_vars, beta_l2: cfg.beta_0, rows, ct_rows: Vec::new() }
}

/// Compile the structured root relation `R_0` for any canonical edit (single-threaded wrapper).
#[allow(clippy::too_many_arguments)]
pub fn compile_root_relation_edit(
    params_v: &greyhound::Params,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    v_w: &[Rq],
    y_v: &Rq4,
    sigma_v: &[Fq4],
    c_v: &[Challenge],
    rem: Option<&RemRelationInputs<'_>>,
) -> LinearRelation {
    compile_root_relation_edit_with_threads(params_v, cfg, u_v, v_w, y_v, sigma_v, c_v, rem, 1)
}

/// Public remainder-side inputs to [`compile_root_relation_edit_zk_with_threads`] (present iff `D_div > 1`).
pub struct ZkRemRelationInputs<'a> {
    pub params_rem: &'a greyhound::Params,
    pub r_plane: usize,
    pub l_planes: usize,
    pub u_rem: &'a [Rq],
    pub v_rem: &'a [Rq],
    pub sigma_rem: &'a [Fq4],
    pub rho_sc2: Fq4,
    pub nu_claim: &'a NuBitsSchnorrLinearClaim4,
    pub c_rem: &'a [Challenge],
}

/// Compile the zero-knowledge root relation `R_0^ZK` for any canonical edit (`Crop`, `Redact`,
/// `CropRedact`, `Grayscale`, `BoxBlur`, `Resize`) plus the Level-0 incoming norm spec locating
/// `SC_norm^(0)` and `Y_0`-Schnorr masks inside `u_alg`.
///
/// Produces `4` root `ct_rows` (`m_ct,1 = 12` after `SC_norm^(0)`) for `D = 1` edits and `12` root
/// `ct_rows` (`m_ct,1 = 20` after `SC_norm^(0)`) for remainder edits (`D > 1`).
#[allow(clippy::too_many_arguments)]
pub fn compile_root_relation_edit_zk_with_threads(
    camera: &CameraProfile,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    u_alg: &[Rq],
    v_w: &[Rq],
    sigma_v: &[Fq4],
    q_t_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_v: &[Challenge],
    rem: Option<&ZkRemRelationInputs<'_>>,
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    compile_root_relation_edit_zk_inner(
        camera, cfg, u_v, u_alg, v_w, sigma_v, q_t_val, rho_sc1, e_final1, c_v, rem, None, None,
        None, None, threads,
    )
}

/// Public inputs of the internal byte commitment block of a zero-knowledge root relation.
pub struct ZkByteRelationInputs<'a> {
    /// Blinded outer commitment `u_b in R_q^{kappa2}`.
    pub u: &'a [Rq],
    /// Blinded Stage-1 partial-evaluation commitment `v_b in R_q^{kappa_d}`.
    pub v: &'a [Rq],
    /// Opening point: 6 coefficient coordinates, `log2(m)` column coordinates, then the chunk
    /// coordinates (`2^(len - 6 - log2(m)) >= r`).
    pub point: &'a [Fq4],
    /// Stage-1 challenges (one per chunk).
    pub c: &'a [Challenge],
    /// Coefficient of the hidden evaluation at `point` in the `SC1` constant-term rows.
    pub sc1_coeff: Fq4,
}

/// Linear claims on the table-lookup block of `u_alg` (mask indices local to the lookup masks).
#[derive(Clone, Debug, Default)]
pub struct ZkLookupRelationInputs {
    /// Extra terms of the hidden `SC1` link: the masked claim exceeds the true sum by
    /// `delta_link + sum c * s[i]`.
    pub sc1_link: Vec<(usize, Fq4)>,
    /// One batched claim `sum c * s[i] + sum_t e_t * m_t == rhs` over the lookup masks `s` and the
    /// multiplicities `m`.
    pub masks: Vec<(usize, Fq4)>,
    pub mult_weights: Vec<Fq4>,
    pub rhs: Fq4,
}

/// [`compile_root_relation_edit_zk_with_threads`] for a remainder edit with a table-lookup block.
#[allow(clippy::too_many_arguments)]
pub fn compile_root_relation_lookup_zk_with_threads(
    camera: &CameraProfile,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    u_alg: &[Rq],
    v_w: &[Rq],
    sigma_v: &[Fq4],
    q_t_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_v: &[Challenge],
    rem: &ZkRemRelationInputs<'_>,
    lookup: &ZkLookupRelationInputs,
    w1: Option<&ZkByteRelationInputs<'_>>,
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    compile_root_relation_edit_zk_inner(
        camera,
        cfg,
        u_v,
        u_alg,
        v_w,
        sigma_v,
        q_t_val,
        rho_sc1,
        e_final1,
        c_v,
        Some(rem),
        Some(lookup),
        w1,
        None,
        None,
        threads,
    )
}

/// [`compile_root_relation_lookup_zk_with_threads`] for a Hop 1 root with an uplink DCT block.
#[allow(clippy::too_many_arguments)]
pub fn compile_root_relation_hop1_zk_with_threads(
    camera: &CameraProfile,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    u_alg: &[Rq],
    v_w: &[Rq],
    sigma_v: &[Fq4],
    q_t_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_v: &[Challenge],
    rem: &ZkRemRelationInputs<'_>,
    lookup: &ZkLookupRelationInputs,
    w1: &ZkByteRelationInputs<'_>,
    dct: &crate::hop1_dct::ZkDctRelationInputs<'_>,
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    compile_root_relation_edit_zk_inner(
        camera,
        cfg,
        u_v,
        u_alg,
        v_w,
        sigma_v,
        q_t_val,
        rho_sc1,
        e_final1,
        c_v,
        Some(rem),
        Some(lookup),
        Some(w1),
        Some(dct),
        None,
        threads,
    )
}

/// Constant-term term `sum_t w_t * m_t` over coefficient-packed multiplicity digits at `off`.
fn mult_ct_term(off: usize, weights: &[F]) -> RowTerm {
    let entries = weights
        .chunks(D)
        .enumerate()
        .map(|(r, ws)| {
            let mut c = Rq::zero();
            for (k, &w) in ws.iter().enumerate() {
                if k == 0 {
                    c.0[0] = c.0[0].add(w);
                } else {
                    c.0[D - k] = c.0[D - k].sub(w);
                }
            }
            (off + r * MULT_DIGITS, c)
        })
        .collect();
    RowTerm::GadgetWeighted { log_base: BYTE_LOG_BASE, digits: MULT_DIGITS, entries }
}

#[allow(clippy::too_many_arguments)]
fn compile_root_relation_edit_zk_inner(
    camera: &CameraProfile,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    u_alg: &[Rq],
    v_w: &[Rq],
    sigma_v: &[Fq4],
    q_t_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_v: &[Challenge],
    rem: Option<&ZkRemRelationInputs<'_>>,
    lookup: Option<&ZkLookupRelationInputs>,
    w1: Option<&ZkByteRelationInputs<'_>>,
    dct: Option<&crate::hop1_dct::ZkDctRelationInputs<'_>>,
    vk: Option<&VerifierKey>,
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    assert!(camera.zk, "ZK edit root relation requires camera.zk == true");
    assert_eq!(
        cfg.zk_cfg.as_ref().is_some_and(|z| z.lookup.is_some()),
        lookup.is_some(),
        "lookup inputs must match the lookup block"
    );
    assert!(cfg.zk, "ZK edit root relation requires cfg.zk == true");
    assert_eq!(cfg.rem.is_some(), rem.is_some(), "cfg.rem presence must match rem inputs");
    assert_eq!(
        cfg.zk_cfg.as_ref().is_some_and(|z| z.w1.is_some()),
        w1.is_some(),
        "byte commitment inputs must match the byte block"
    );
    assert_eq!(
        cfg.zk_cfg.as_ref().is_some_and(|z| z.dct.is_some()),
        dct.is_some(),
        "uplink DCT inputs must match the DCT block"
    );
    let seed_b_blind = camera
        .seed_b_blind
        .expect("ZK CameraProfile must define seed_b_blind");
    let zc = cfg
        .zk_cfg
        .as_ref()
        .expect("ZK EditRootConfig must define zk_cfg");
    let pv = &camera.params;
    let (pr_opt, r_plane, l_planes) = match rem {
        Some(ri) => (Some(ri.params_rem), ri.r_plane, ri.l_planes),
        None => (None, 0, 0),
    };
    let layout = ZkEditRootLayout::from_config(pv, pr_opt, r_plane, l_planes, cfg)
        .expect("invalid ZK edit root layout");

    assert_eq!(u_v.len(), pv.kappa2, "u_v length must equal kappa2");
    assert_eq!(u_alg.len(), zc.kappa_alg, "u_alg length must equal kappa_alg");
    assert_eq!(v_w.len(), cfg.kappa_dw, "v_w length must equal kappa_dw");
    assert_eq!(sigma_v.len(), layout.ell_v, "sigma_v length must equal ell_v");
    assert_eq!(c_v.len(), pv.r, "c_v length must equal r_v");

    let kappa_v = pv.kappa;
    let kappa_bv = pv.kappa2;
    let m_v = pv.m;
    let r_v = pv.r;
    let ell_m_v = m_v.trailing_zeros() as usize;

    let bz_v_f = i64_to_f(cfg.split_base_v);
    let b256 = b_256_rq();
    let c_v_rq: Vec<Rq> = c_v.iter().map(Challenge::to_rq).collect();
    let mut sum_c_v = Rq::zero();
    for ci in &c_v_rq {
        sum_c_v = sum_c_v.add(ci);
    }
    let neg_sum_c_v = neg_rq(&sum_c_v);

    let rem_row_extra = match (cfg.rem, rem) {
        (Some(rc), Some(ri)) => ri.params_rem.kappa2 + rc.kappa_drem + ri.params_rem.kappa + 4,
        (None, None) => 0,
        _ => unreachable!(),
    };
    let row_cap = kappa_bv + cfg.kappa_dw + zc.kappa_alg + kappa_v + 4 + rem_row_extra;
    let mut rows = Vec::with_capacity(row_cap);

    // Row 1 (kappa_bv rows): B_v * t_v_c + B_{v,blind} * r_cam == u_v - 128 * B_v * J.
    let pre_bias_bv = vk.map(|k| k.bias_bv.as_slice()).filter(|v| v.len() == kappa_bv);
    let computed_sums_bv;
    let sums_bv_opt = if pre_bias_bv.is_some() {
        None
    } else {
        computed_sums_bv =
            prg_row_sums_par(pv.seed_b, MatrixDomain::Coeff, kappa_bv, layout.v_t_len, threads);
        Some(computed_sums_bv.as_slice())
    };
    for a in 0..kappa_bv {
        let bias_b = match pre_bias_bv {
            Some(pre) => pre[a],
            None => mul_by_center_ones(&sums_bv_opt.unwrap()[a]),
        };
        let rhs = u_v[a].sub(&bias_b);
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow {
                    seed: pv.seed_b,
                    domain: MatrixDomain::Coeff,
                    row_idx: a,
                    offset: layout.v_t_off,
                    len: layout.v_t_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: seed_b_blind,
                    domain: MatrixDomain::Coeff,
                    row_idx: a,
                    offset: layout.r_cam_off,
                    len: layout.m_cam_blind,
                    scale: F::ONE,
                },
            ],
            rhs,
        ));
    }

    // Row 2 (kappa_dw rows): D_w * w_hat_v + D_{w,blind} * r_vw == v_w.
    for a in 0..cfg.kappa_dw {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: zc.seed_dw_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.v_w_off,
                    len: layout.v_w_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: zc.seed_dw_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.r_vw_off,
                    len: layout.m_vw_blind,
                    scale: F::ONE,
                },
            ],
            v_w[a],
        ));
    }

    // Row 3 (kappa_alg rows): D_alg * m_alg_hat + D_{alg,blind} * r_alg == u_alg.
    for a in 0..zc.kappa_alg {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: zc.seed_dalg_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.m_alg_off,
                    len: layout.m_alg_hat_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: zc.seed_dalg_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.r_alg_off,
                    len: layout.m_alg_blind,
                    scale: F::ONE,
                },
            ],
            u_alg[a],
        ));
    }

    // Row 4 (kappa_v rows): A_0 * (z_v0 + b_{z,v} * z_v1) - sum_i c_v[i] * G(t_v_c[i,a])
    //   == (sum_i c_v[i]) * (b_256 - 128 * A_0 * J).
    let pre_a0_rhs = vk.map(|k| k.a0_bias_rhs.as_slice()).filter(|v| v.len() == kappa_v);
    let computed_sums_av;
    let sums_av_opt = if pre_a0_rhs.is_some() {
        None
    } else {
        computed_sums_av =
            prg_row_sums_par(pv.seed_a, MatrixDomain::Coeff, kappa_v, m_v, threads);
        Some(computed_sums_av.as_slice())
    };
    for a in 0..kappa_v {
        let base_rhs = match pre_a0_rhs {
            Some(pre) => pre[a],
            None => b256.sub(&mul_by_center_ones(&sums_av_opt.unwrap()[a])),
        };
        let rhs = sum_c_v.mul(&base_rhs);
        let entries: Vec<(usize, Rq)> = (0..r_v)
            .map(|i| (layout.v_t_off + (i * kappa_v + a) * BYTE_DIGITS, neg_rq(&c_v_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRowSplit {
                    seed: pv.seed_a,
                    domain: MatrixDomain::Coeff,
                    row_idx: a,
                    offset0: layout.v_z0_off,
                    offset1: layout.v_z1_off,
                    len: m_v,
                    scale1: bz_v_f,
                },
                RowTerm::GadgetWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                },
            ],
            rhs,
        ));
    }

    // Row 5 (4 rows): <z_v0 + b_{z,v} * z_v1, bin_v[s]> - sum_i c_v[i] * G(w_hat_v[s,i])
    //   == -(sum_i c_v[i]) * (128 * 1_Rq * g_v.c[s]).
    let g_v = build_g_rq4(&sigma_v[0..6]);
    let sigma_v_in = sigma_v[6..6 + ell_m_v].to_vec();
    for s in 0..4 {
        let w_bias = mul_by_center_ones(&g_v.c[s]);
        let rhs = neg_sum_c_v.mul(&w_bias);
        let entries: Vec<(usize, Rq)> = (0..r_v)
            .map(|i| (layout.v_w_off + (s * r_v + i) * BYTE_DIGITS, neg_rq(&c_v_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::TensorEvalFq4Split {
                    g: g_v,
                    rho_in: sigma_v_in.clone(),
                    limb: s as u8,
                    offset0: layout.v_z0_off,
                    offset1: layout.v_z1_off,
                    scale1: bz_v_f,
                },
                RowTerm::GadgetWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                },
            ],
            rhs,
        ));
    }

    // Rows 6..=9: remainder side (present iff D_div > 1; y_rem omitted & moved into ct_rows).
    if let (Some(rc), Some(zrc), Some(rl), Some(ri)) = (cfg.rem, zc.rem, layout.rem, rem) {
        let pr = ri.params_rem;
        let kappa_rem = pr.kappa;
        let kappa_brem = pr.kappa2;
        let m_rem = pr.m;
        let r_rem = pr.r;
        assert_eq!(ri.u_rem.len(), kappa_brem, "u_rem length must equal kappa2_rem");
        assert_eq!(ri.v_rem.len(), rc.kappa_drem, "v_rem length must equal kappa_drem");
        assert_eq!(ri.c_rem.len(), r_rem, "c_rem length must equal r_rem");
        assert_eq!(ri.sigma_rem.len(), rl.ell_w, "sigma_rem length must equal ell_w");

        let ell_m_rem = m_rem.trailing_zeros() as usize;
        let bz_rem_f = i64_to_f(rc.split_base);
        let c_rem_rq: Vec<Rq> = ri.c_rem.iter().map(Challenge::to_rq).collect();
        let mut sum_c_rem = Rq::zero();
        for ci in &c_rem_rq {
            sum_c_rem = sum_c_rem.add(ci);
        }

        // Row 6 (kappa_brem rows): B_rem * t_rem_c + B_{rem,blind} * r_brem == u_rem - 128 * B_rem * J.
        let pre_bias_brem = vk
            .and_then(|k| k.bias_brem.as_deref())
            .filter(|v| v.len() == kappa_brem);
        let computed_sums_brem;
        let sums_brem_opt = if pre_bias_brem.is_some() {
            None
        } else {
            computed_sums_brem =
                prg_row_sums_par(pr.seed_b, MatrixDomain::Ntt, kappa_brem, rl.t_len, threads);
            Some(computed_sums_brem.as_slice())
        };
        for a in 0..kappa_brem {
            let bias_b = match pre_bias_brem {
                Some(pre) => pre[a],
                None => mul_by_center_ones(&sums_brem_opt.unwrap()[a]),
            };
            let rhs = ri.u_rem[a].sub(&bias_b);
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRow {
                        seed: pr.seed_b,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset: rl.t_off,
                        len: rl.t_len,
                        scale: F::ONE,
                    },
                    RowTerm::PrgMatrixRow256 {
                        seed: zrc.seed_brem_blind_256,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset: rl.r_brem_off,
                        len: rl.m_brem_blind,
                        scale: F::ONE,
                    },
                ],
                rhs,
            ));
        }

        // Row 7 (kappa_drem rows): D_rem * w_hat_rem + D_{rem,blind} * r_vrem == v_rem.
        for a in 0..rc.kappa_drem {
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRow256 {
                        seed: zrc.seed_drem_256,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset: rl.w_off,
                        len: rl.w_len,
                        scale: F::ONE,
                    },
                    RowTerm::PrgMatrixRow256 {
                        seed: zrc.seed_drem_blind_256,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset: rl.r_vrem_off,
                        len: rl.m_vrem_blind,
                        scale: F::ONE,
                    },
                ],
                ri.v_rem[a],
            ));
        }

        // Row 8 (kappa_rem rows): literal {0, 1} bits (zero centering offset on b_rem):
        //   A_rem * (z_rem0 + b_{z,rem} * z_rem1) - sum_i c_rem[i] * G(t_rem_c[i,a])
        //     == (sum_i c_rem[i]) * b_256.
        let rhs_a_rem = sum_c_rem.mul(&b256);
        for a in 0..kappa_rem {
            let entries: Vec<(usize, Rq)> = (0..r_rem)
                .map(|i| (rl.t_off + (i * kappa_rem + a) * BYTE_DIGITS, neg_rq(&c_rem_rq[i])))
                .collect();
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRowSplit {
                        seed: pr.seed_a,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset0: rl.z0_off,
                        offset1: rl.z1_off,
                        len: m_rem,
                        scale1: bz_rem_f,
                    },
                    RowTerm::GadgetWeighted {
                        log_base: BYTE_LOG_BASE,
                        digits: BYTE_DIGITS,
                        entries,
                    },
                ],
                rhs_a_rem,
            ));
        }

        // Row 9 (4 rows): literal {0, 1} bits -> zero RHS bias:
        //   <z_rem0 + b_{z,rem} * z_rem1, bin_rem[s]> - sum_i c_rem[i] * G(w_hat_rem[s,i]) == 0.
        let g_rem = build_g_rq4(&ri.sigma_rem[0..6]);
        let sigma_rem_in = ri.sigma_rem[6..6 + ell_m_rem].to_vec();
        for s in 0..4 {
            let entries: Vec<(usize, Rq)> = (0..r_rem)
                .map(|i| (rl.w_off + (s * r_rem + i) * BYTE_DIGITS, neg_rq(&c_rem_rq[i])))
                .collect();
            rows.push(LinearRow::new(
                vec![
                    RowTerm::TensorEvalFq4Split {
                        g: g_rem,
                        rho_in: sigma_rem_in.clone(),
                        limb: s as u8,
                        offset0: rl.z0_off,
                        offset1: rl.z1_off,
                        scale1: bz_rem_f,
                    },
                    RowTerm::GadgetWeighted {
                        log_base: BYTE_LOG_BASE,
                        digits: BYTE_DIGITS,
                        entries,
                    },
                ],
                Rq::zero(),
            ));
        }
    }

    // Byte commitment block (present iff the configuration has one), the camera rows 1, 2, 4
    // and 5 for the internal byte commitment opened at `w1.point`:
    //   B_b * t_b_c + B_{b,blind} * r_b == u_b - 128 * B_b * J,
    //   D_b * w_hat_b + D_{b,blind} * r_vb == v_b,
    //   A_b * (z_b0 + b_{z,b} * z_b1) - sum_i c_b[i] * G(t_b_c[i,a]) == (sum_i c_b[i]) * (b_256 - 128 * A_b * J),
    //   <z_b0 + b_{z,b} * z_b1, bin_b[s]> - sum_i c_b[i] * G(w_hat_b[s,i]) == -(sum_i c_b[i]) * (128 * 1_Rq * g_b.c[s]).
    let mut w1_ct: Option<(&ZkByteRootLayout, Vec<Fq4>, Fq4)> = None;
    if let (Some(bc), Some(bl), Some(bi)) = (zc.w1.as_ref(), layout.w1.as_ref(), w1) {
        let pb = &bc.params;
        let ell_m_b = pb.m.trailing_zeros() as usize;
        assert_eq!(bi.u.len(), pb.kappa2, "u_b length must equal kappa2");
        assert_eq!(bi.v.len(), bc.kappa_d, "v_b length must equal kappa_d");
        assert_eq!(bi.c.len(), pb.r, "c_b length must equal r");
        assert!(
            bi.point.len() >= 6 + ell_m_b && (pb.r as u128) <= 1u128 << (bi.point.len() - 6 - ell_m_b),
            "byte opening point too short"
        );
        let bz_b = i64_to_f(bc.split_base);
        let c_b: Vec<Rq> = bi.c.iter().map(Challenge::to_rq).collect();
        let mut sum_c_b = Rq::zero();
        for ci in &c_b {
            sum_c_b = sum_c_b.add(ci);
        }
        let sums_b = prg_row_sums_par(pb.seed_b, MatrixDomain::Ntt, pb.kappa2, bl.t_len, threads);
        for a in 0..pb.kappa2 {
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRow {
                        domain: MatrixDomain::Ntt,
                        seed: pb.seed_b,
                        row_idx: a,
                        offset: bl.t_off,
                        len: bl.t_len,
                        scale: F::ONE,
                    },
                    RowTerm::PrgMatrixRow256 {
                        domain: MatrixDomain::Ntt,
                        seed: bc.seed_b_blind_256,
                        row_idx: a,
                        offset: bl.r_b_off,
                        len: bl.m_b_blind,
                        scale: F::ONE,
                    },
                ],
                bi.u[a].sub(&mul_by_center_ones(&sums_b[a])),
            ));
        }
        for a in 0..bc.kappa_d {
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRow256 {
                        domain: MatrixDomain::Ntt,
                        seed: bc.seed_d_256,
                        row_idx: a,
                        offset: bl.w_off,
                        len: bl.w_len,
                        scale: F::ONE,
                    },
                    RowTerm::PrgMatrixRow256 {
                        domain: MatrixDomain::Ntt,
                        seed: bc.seed_d_blind_256,
                        row_idx: a,
                        offset: bl.r_v_off,
                        len: bl.m_v_blind,
                        scale: F::ONE,
                    },
                ],
                bi.v[a],
            ));
        }
        let sums_a = prg_row_sums_par(pb.seed_a, MatrixDomain::Ntt, pb.kappa, pb.m, threads);
        for a in 0..pb.kappa {
            let rhs = sum_c_b.mul(&b256.sub(&mul_by_center_ones(&sums_a[a])));
            let entries: Vec<(usize, Rq)> = (0..pb.r)
                .map(|i| (bl.t_off + (i * pb.kappa + a) * BYTE_DIGITS, neg_rq(&c_b[i])))
                .collect();
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRowSplit {
                        domain: MatrixDomain::Ntt,
                        seed: pb.seed_a,
                        row_idx: a,
                        offset0: bl.z0_off,
                        offset1: bl.z1_off,
                        len: pb.m,
                        scale1: bz_b,
                    },
                    RowTerm::GadgetWeighted {
                        log_base: BYTE_LOG_BASE,
                        digits: BYTE_DIGITS,
                        entries,
                    },
                ],
                rhs,
            ));
        }
        let g_b = build_g_rq4(&bi.point[0..6]);
        let point_in = bi.point[6..6 + ell_m_b].to_vec();
        let neg_sum_c_b = neg_rq(&sum_c_b);
        for s in 0..4 {
            let entries: Vec<(usize, Rq)> = (0..pb.r)
                .map(|i| (bl.w_off + (s * pb.r + i) * BYTE_DIGITS, neg_rq(&c_b[i])))
                .collect();
            rows.push(LinearRow::new(
                vec![
                    RowTerm::TensorEvalFq4Split {
                        g: g_b,
                        rho_in: point_in.clone(),
                        limb: s as u8,
                        offset0: bl.z0_off,
                        offset1: bl.z1_off,
                        scale1: bz_b,
                    },
                    RowTerm::GadgetWeighted {
                        log_base: BYTE_LOG_BASE,
                        digits: BYTE_DIGITS,
                        entries,
                    },
                ],
                neg_sum_c_b.mul(&mul_by_center_ones(&g_b.c[s])),
            ));
        }
        let bout_b = eq_table_ext(&bi.point[6 + ell_m_b..])[0..pb.r].to_vec();
        w1_ct = Some((bl, bout_b, bi.sc1_coeff));
    }

    // Constant-term rows:
    // - Always 4 rows for hidden final SC1 evaluation claim:
    //     Q_T(rho_w, sigma_v) * ct(y_v(w_hat_v)) + 1_{D > 1} * 2^{-ell_v} * delta_link
    //       + rho_sc1 * g_sc1(sigma_v) == e_final1.
    // - Plus 8 rows when D > 1 for masked SC2 + nu_bits Schnorr linearization (m_ct,1 = 20).
    let bout_v = &eq_table_ext(&sigma_v[6 + ell_m_v..])[0..r_v];
    let full_alg_spec = layout.full_alg_spec();
    let sc1_weights = UniSumMask4::eval_weights(sigma_v);
    let mut sc1_weighted_terms: Vec<(usize, Fq4)> = sc1_weights
        .iter()
        .enumerate()
        .map(|(idx, &w)| (idx, rho_sc1.mul(w)))
        .collect();
    if let Some(delta_idx) = layout.delta_link_scalar_idx() {
        let two_inv = F(P.div_ceil(2));
        sc1_weighted_terms.push((delta_idx, Fq4::from_base(two_inv.pow(layout.ell_v as u64))));
    }
    if let (Some(base), Some(lk)) = (layout.lookup_scalar_base(), lookup) {
        let two_inv = F(P.div_ceil(2));
        let scale = two_inv.pow(layout.ell_v as u64);
        for &(i, c) in &lk.sc1_link {
            assert!(i < layout.lookup_scalars, "lookup mask index out of range");
            sc1_weighted_terms.push((base + i, c.mul_f(scale)));
        }
    }
    let e_final1_limbs = e_final1.to_base_coeffs();

    let mut ct_rows = Vec::with_capacity(if rem.is_some() { 12 } else { 4 });
    for s in 0..4 {
        let mut yv_entries = Vec::with_capacity(4 * r_v);
        for i in 0..r_v {
            let lam = q_t_val.mul(bout_v[i]);
            let lw = fq4_limb_weights(lam, s as u8);
            for a in 0..4 {
                if lw[a] != F::ZERO {
                    yv_entries.push((layout.v_w_off + (a * r_v + i) * BYTE_DIGITS, lw[a]));
                }
            }
        }
        if let Some((bl, bout_b, coeff)) = &w1_ct {
            for (i, &bo) in bout_b.iter().enumerate() {
                let lw = fq4_limb_weights(coeff.mul(bo), s as u8);
                for a in 0..4 {
                    if lw[a] != F::ZERO {
                        yv_entries.push((bl.w_off + (a * bl.r + i) * BYTE_DIGITS, lw[a]));
                    }
                }
            }
        }
        let yv_term = RowTerm::GadgetScalarWeighted {
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            entries: yv_entries,
        };
        let mask_term = gadget_weighted_packed_fq4_term(&full_alg_spec, &sc1_weighted_terms, s as u8);
        ct_rows.push(CtRow::new(vec![yv_term, mask_term], e_final1_limbs[s]));
    }

    if let (Some(rl), Some(ri)) = (layout.rem, rem) {
        let sc2_spec = layout.sc2_alg_spec().expect("rem layout must provide sc2_alg_spec");
        let sc2_ct = nu_bits_schnorr_ct_rows(
            rl.w_off,
            ri.params_rem.m,
            ri.r_plane,
            ri.l_planes,
            BYTE_LOG_BASE,
            BYTE_DIGITS,
            ri.sigma_rem,
            ri.rho_sc2,
            &sc2_spec,
            ri.nu_claim,
        );
        ct_rows.extend_from_slice(&sc2_ct);
    }

    if let (Some(base), Some(lk)) = (layout.lookup_scalar_base(), lookup) {
        let n_mult = zc.lookup.map_or(0, |l| l.mult_len);
        assert_eq!(lk.mult_weights.len(), n_mult, "multiplicity weights length");
        let terms: Vec<(usize, Fq4)> = lk
            .masks
            .iter()
            .map(|&(i, c)| {
                assert!(i < layout.lookup_scalars, "lookup mask index out of range");
                (base + i, c)
            })
            .collect();
        let rhs = lk.rhs.to_base_coeffs();
        for s in 0..4 {
            let limb: Vec<F> = lk.mult_weights.iter().map(|w| w.to_base_coeffs()[s]).collect();
            ct_rows.push(CtRow::new(
                vec![
                    gadget_weighted_packed_fq4_term(&full_alg_spec, &terms, s as u8),
                    mult_ct_term(layout.mult_off, &limb),
                ],
                rhs[s],
            ));
        }
    }

    if let (Some(dc), Some(dl), Some(di)) = (zc.dct.as_ref(), layout.dct.as_ref(), dct) {
        let (bc, bl, bi) = (
            zc.w1.as_ref().expect("uplink DCT block needs the byte commitment"),
            layout.w1.as_ref().expect("uplink DCT block needs the byte commitment"),
            w1.expect("uplink DCT block needs the byte commitment"),
        );
        crate::hop1_dct::push_dct_rows(&mut rows, &mut ct_rows, dc, dl, bc, bl, bi.c, di, threads);
    }

    let rel0 = LinearRelation {
        num_vars: layout.num_vars,
        beta_l2: cfg.beta_0,
        rows,
        ct_rows,
    };
    (rel0, layout.incoming_norm0_spec())
}

/// Stage-1 data and combined root witness extracted from an uncompressed `e2e::EditProof`.
#[derive(Clone)]
pub struct E2eEditStage1Extraction {
    /// True iff no-wrap check, `SC2`, `SC1`, `q_T * y_v.ct() == e_final1`, and
    /// `y_rem.ct() == sum_l eta_fold^l * nu_bits[l]` all hold.
    pub header_valid: bool,
    pub ell_v: usize,
    pub ell_w: usize,
    pub r_plane: usize,
    pub l_planes: usize,
    pub sigma_v: Vec<Fq4>,
    pub y_v: Rq4,
    pub c_v: Vec<Challenge>,
    pub sigma_rem: Option<Vec<Fq4>>,
    pub eta_fold: Option<Fq4>,
    pub y_rem: Option<Rq4>,
    pub c_rem: Option<Vec<Challenge>>,
    pub witness: EditRootWitness,
}

/// Extract Stage-1 challenges, ring outputs `(y_v, y_rem)`, and combined root witness `Y_0` from
/// an uncompressed `e2e::EditProof` (supporting crop, grayscale, 3x3 box blur, and bilinear resize).
///
/// Uncompressed `e2e::prove_edit` uses `-128`-centered `greyhound::prove` on `b_rem`, so the
/// remainder response is shifted back over `Z[X]/(X^64 + 1)` by
/// `+ sum_i c_rem[i] * [128; 64]` to obtain the exact literal `{0, 1}` response `z_rem`
/// required by the compressed root relation.
pub fn extract_root_witness_from_e2e_edit_proof(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    u_v: &[Rq],
    desc: &EditDesc,
    w_pub: &[u8],
    proof: &EditProof,
    split_base_v: i64,
    split_base_rem: i64,
) -> Option<E2eEditStage1Extraction> {
    if !desc.validate_no_wrap(w_pub) {
        return None;
    }
    let (ell_v, ell_w, r_plane) = e2e::validate_edit_geometry(params_v, params_rem, desc)?;
    let m_w = desc.output_len()?;
    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    if u_v.len() != params_v.kappa2
        || proof.t_v.len() != params_v.r
        || proof.t_v.iter().any(|ti| ti.len() != params_v.kappa)
        || proof.w_evals_v.iter().any(|comp| comp.len() != params_v.r)
        || proof.z_v.len() != params_v.m
        || !u_v.iter().all(is_canonical_rq)
    {
        return None;
    }

    if divisor == 1 {
        if proof.rem.is_some() {
            return None;
        }
    } else {
        let (pr, rem) = (params_rem?, proof.rem.as_ref()?);
        if rem.u_rem.len() != pr.kappa2
            || rem.nu_bits.len() != l_planes
            || rem.t_rem.len() != pr.r
            || rem.t_rem.iter().any(|ti| ti.len() != pr.kappa)
            || rem.w_evals_rem.iter().any(|comp| comp.len() != pr.r)
            || rem.z_rem.len() != pr.m
            || !rem.u_rem.iter().all(is_canonical_rq)
        {
            return None;
        }
    }

    let w_digest = e2e::hash_edit_w_pub(w_pub, 1);
    let mut tr =
        e2e::init_edit_transcript(params_v, params_rem, u_v, desc, &w_digest, ell_v, ell_w);
    if let Some(rem) = &proof.rem {
        tr.absorb_u64(b"u_rem_len", rem.u_rem.len() as u64);
        for elem in &rem.u_rem {
            e2e::absorb_rq(&mut tr, elem);
        }
    }

    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let w_eval = eval_mle_u8_par(w_pub, &rho_w, 1);
    let ones_eval = eval_mle_ones_ext(m_w, &rho_w);

    let mut header_valid = true;
    let (rem_eval, rem_sc2_ctx) = if let (Some(pr), Some(rem)) = (params_rem, &proof.rem) {
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let (sc2_claim, sigma_rem) = verify_fused_range_cubic_ext(
            &rem.sc2,
            &rem.nu_bits,
            ell_w,
            &weights,
            &rho_w,
            &tau_w,
            gamma,
            beta_bit,
            &mut tr,
        )?;
        for &nu in &rem.nu_bits {
            tr.absorb_ext(nu);
        }
        let eta_fold = tr.challenge_fq4(b"eta_fold");
        let expected_rem_ct = combine_folded_nu_evals(&rem.nu_bits, eta_fold);
        (sc2_claim, Some((pr, rem, sigma_rem, eta_fold, expected_rem_ct)))
    } else {
        (Fq4::ZERO, None)
    };

    let required_sc1_claim = w_eval
        .mul_f(F::from_u64(divisor))
        .add(rem_eval)
        .sub(ones_eval.mul_f(F::from_u64(desc.shift())))
        .sub(desc.eval_redact_offset_ext(&rho_w));
    if proof.sc1.claim != required_sc1_claim {
        header_valid = false;
    }

    let (e_final1, sigma_v) = verify_sumcheck_ext(&proof.sc1, ell_v, &mut tr)?;
    let q_t_val = desc.eval_q_t_fq4(&rho_w, &sigma_v, 1);

    let (bout_v, bins_v) =
        e2e::build_ring_eval_vectors_fq4_par(&sigma_v, params_v.m, params_v.r, 1);
    let y_v = combine_outer_w_evals(&bout_v, &proof.w_evals_v);
    if q_t_val.mul(y_v.ct()) != e_final1 {
        header_valid = false;
    }

    for ti in &proof.t_v {
        for elem in ti {
            e2e::absorb_rq(&mut tr, elem);
        }
    }
    for comp in &proof.w_evals_v {
        for elem in comp {
            e2e::absorb_rq(&mut tr, elem);
        }
    }
    let gammas_v = [
        e2e::challenge_rq(&mut tr, b"batch-v-gamma-1"),
        e2e::challenge_rq(&mut tr, b"batch-v-gamma-2"),
        e2e::challenge_rq(&mut tr, b"batch-v-gamma-3"),
    ];
    let bout_scalar_v = e2e::challenge_rq(&mut tr, b"batch-v-bout-bind");
    let bin_comb_v = e2e::combine_four_bins_par(&bins_v, &gammas_v, 1);
    let w_comb_v = e2e::combine_four_ws(&proof.w_evals_v, &gammas_v);
    let mut w_sum_v = Rq::zero();
    for wi in &w_comb_v {
        w_sum_v = w_sum_v.add(wi);
    }
    let bout_comb_v = vec![bout_scalar_v; params_v.r];
    let y_comb_v = bout_scalar_v.mul(&w_sum_v);
    let c_v = greyhound::derive_challenges(
        params_v,
        u_v,
        &proof.t_v,
        &w_comb_v,
        &bout_comb_v,
        &bin_comb_v,
        &y_comb_v,
    );

    let (sigma_rem_out, eta_fold_out, y_rem_out, c_rem_out, z_rem_literal_opt) =
        if let Some((pr, rem, sigma_rem, eta_fold, expected_rem_ct)) = rem_sc2_ctx {
            let (bout_rem, bins_rem) = build_compact_planes_eval_vectors_fq4_par(
                &sigma_rem, eta_fold, pr.m, r_plane, l_planes, 1,
            );
            let y_rem = combine_outer_w_evals(&bout_rem, &rem.w_evals_rem);
            if y_rem.ct() != expected_rem_ct {
                header_valid = false;
            }

            for ti in &rem.t_rem {
                for elem in ti {
                    e2e::absorb_rq(&mut tr, elem);
                }
            }
            for comp in &rem.w_evals_rem {
                for elem in comp {
                    e2e::absorb_rq(&mut tr, elem);
                }
            }
            let gammas_rem = [
                e2e::challenge_rq(&mut tr, b"batch-rem-gamma-1"),
                e2e::challenge_rq(&mut tr, b"batch-rem-gamma-2"),
                e2e::challenge_rq(&mut tr, b"batch-rem-gamma-3"),
            ];
            let bout_scalar_rem = e2e::challenge_rq(&mut tr, b"batch-rem-bout-bind");
            let bin_comb_rem = e2e::combine_four_bins_par(&bins_rem, &gammas_rem, 1);
            let w_comb_rem = e2e::combine_four_ws(&rem.w_evals_rem, &gammas_rem);
            let mut w_sum_rem = Rq::zero();
            for wi in &w_comb_rem {
                w_sum_rem = w_sum_rem.add(wi);
            }
            let bout_comb_rem = vec![bout_scalar_rem; pr.r];
            let y_comb_rem = bout_scalar_rem.mul(&w_sum_rem);
            let c_rem = greyhound::derive_challenges(
                pr,
                &rem.u_rem,
                &rem.t_rem,
                &w_comb_rem,
                &bout_comb_rem,
                &bin_comb_rem,
                &y_comb_rem,
            );

            // Exact integer conversion from `-128`-centered `greyhound::prove` response
            // `z_rem_e2e = sum_i c_rem[i] * (b_rem[i] - [128; 64])` to literal `{0, 1}` response
            // `z_rem_literal = sum_i c_rem[i] * b_rem[i]`.
            let center_128 = [PIXEL_CENTER as i16; D];
            let mut center_delta = [0i64; D];
            for ci in &c_rem {
                ci.mac_signed_i16_into(&center_128, &mut center_delta);
            }
            let mut z_rem_literal = Vec::with_capacity(rem.z_rem.len());
            for poly in &rem.z_rem {
                let mut shifted = [0i64; D];
                for k in 0..D {
                    shifted[k] = poly[k].checked_add(center_delta[k])?;
                }
                z_rem_literal.push(shifted);
            }

            (
                Some(sigma_rem),
                Some(eta_fold),
                Some(y_rem),
                Some(c_rem),
                Some(z_rem_literal),
            )
        } else {
            (None, None, None, None, None)
        };

    let witness = if let (Some(rem), Some(ref z_rem_lit)) = (&proof.rem, &z_rem_literal_opt) {
        build_root_witness_edit(
            &proof.t_v,
            &proof.w_evals_v,
            &proof.z_v,
            split_base_v,
            Some((&rem.t_rem, &rem.w_evals_rem, z_rem_lit.as_slice(), split_base_rem)),
        )?
    } else {
        build_root_witness_edit(&proof.t_v, &proof.w_evals_v, &proof.z_v, split_base_v, None)?
    };

    Some(E2eEditStage1Extraction {
        header_valid,
        ell_v,
        ell_w,
        r_plane,
        l_planes,
        sigma_v,
        y_v,
        c_v,
        sigma_rem: sigma_rem_out,
        eta_fold: eta_fold_out,
        y_rem: y_rem_out,
        c_rem: c_rem_out,
        witness,
    })
}

/// Compile `(header_valid, rel0, y0)` directly from an uncompressed `e2e::EditProof` for
/// equivalence cross-checking against `e2e::verify_edit`.
pub fn compile_root_from_e2e_edit_proof(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    cfg: &EditRootConfig,
    u_v: &[Rq],
    desc: &EditDesc,
    w_pub: &[u8],
    proof: &EditProof,
) -> Option<(bool, LinearRelation, Vec<[i16; D]>)> {
    let split_base_rem = cfg.rem.map_or(REM_Z_SPLIT_BASE, |rc| rc.split_base);
    let ext = extract_root_witness_from_e2e_edit_proof(
        params_v,
        params_rem,
        u_v,
        desc,
        w_pub,
        proof,
        cfg.split_base_v,
        split_base_rem,
    )?;
    let v_w = commit_w_hat(cfg.seed_dw, cfg.kappa_dw, ext.witness.v_w_hat());
    let v_rem_opt = cfg
        .rem
        .map(|rc| commit_w_hat(rc.seed_drem, rc.kappa_drem, ext.witness.rem_w_hat()));

    let rem_inputs = match (params_rem, &proof.rem, &v_rem_opt) {
        (Some(pr), Some(rem_part), Some(v_rem)) => Some(RemRelationInputs {
            params_rem: pr,
            r_plane: ext.r_plane,
            l_planes: ext.l_planes,
            u_rem: &rem_part.u_rem,
            v_rem: v_rem.as_slice(),
            y_rem: ext.y_rem.as_ref().unwrap(),
            sigma_rem: ext.sigma_rem.as_deref().unwrap(),
            eta_fold: ext.eta_fold.unwrap(),
            c_rem: ext.c_rem.as_deref().unwrap(),
        }),
        (None, None, None) => None,
        _ => return None,
    };

    let rel0 = compile_root_relation_edit(
        params_v,
        cfg,
        u_v,
        &v_w,
        &ext.y_v,
        &ext.sigma_v,
        &ext.c_v,
        rem_inputs.as_ref(),
    );
    Some((ext.header_valid, rel0, ext.witness.y0))
}

fn default_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Flatten `&[[u8; D]]` into a contiguous byte slice without copying.
#[inline]
pub(crate) fn packed_as_flat_bytes(f: &[[u8; D]]) -> &[u8] {
    // SAFETY: `[u8; D]` has alignment 1 and size `D` with no padding.
    unsafe { core::slice::from_raw_parts(f.as_ptr() as *const u8, f.len() * D) }
}

/// Parallel Stage-1 response folding `z[j] = sum_i c_v[i] * (f[i*m + j] - 128)`.
pub(crate) fn fold_stage1_z_par(
    f: &[[u8; D]],
    m: usize,
    r: usize,
    c_v: &[Challenge],
    threads: usize,
) -> Vec<[i64; D]> {
    let mut z = vec![[0i64; D]; m];
    if m == 0 || r == 0 {
        return z;
    }
    let workers = threads.max(1).min(m);
    let chunk_m = crate::pool::split_len(m, workers);
    #[cfg(target_arch = "aarch64")]
    if r <= FOLD_Z_SIMD_MAX_CHUNKS {
        // Smaller column slices than one per worker keep the i32 accumulators in L1/L2 and let
        // dynamic scheduling balance uneven cores.
        let chunk_m = chunk_m.min(256);
        crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
            let j_lo = idx * chunk_m;
            let mut acc32 = vec![[0i32; D]; z_slice.len()];
            for i in 0..r {
                let f_slice = &f[i * m + j_lo..i * m + j_lo + z_slice.len()];
                for (acc, elem) in acc32.iter_mut().zip(f_slice.iter()) {
                    // SAFETY: NEON is mandatory on AArch64.
                    unsafe { mac_centered_u8_challenge_neon(&c_v[i].0, elem, acc) };
                }
            }
            for (dst, src) in z_slice.iter_mut().zip(acc32.iter()) {
                for k in 0..D {
                    dst[k] = src[k] as i64;
                }
            }
        });
        return z;
    }
    #[cfg(target_arch = "x86_64")]
    if r <= FOLD_Z_SIMD_MAX_CHUNKS {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let use_avx512bw = crate::simd::avx512bw_allowed();
        #[cfg(any(
            feature = "no-avx512",
            all(target_feature = "avx2", not(target_feature = "avx512f"))
        ))]
        let use_avx512bw = false;
        let use_avx2 = crate::simd::avx2_allowed();
        if use_avx512bw || use_avx2 {
            if let Some(indexed) =
                c_v.iter().take(r).map(IndexedChallenge::from_challenge).collect::<Option<Vec<_>>>()
            {
                // Keep per-slice `acc32` (<= 32 KiB) and the batched `fext` scratch (4 KiB) in
                // L1/L2 cache while exposing fine-grained tasks to the worker pool.
                let chunk_m = chunk_m.min(128);
                let indexed_ref = &indexed;
                crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
                    let j_lo = idx * chunk_m;
                    let len = z_slice.len();
                    let mut acc32 = vec![[0i32; D]; len];
                    let mut fext_buf = [[0i16; 2 * D]; FOLD_Z_X86_BATCH];
                    for (i, ic) in indexed_ref.iter().enumerate() {
                        let f_slice = &f[i * m + j_lo..i * m + j_lo + len];
                        let mut b0 = 0usize;
                        while b0 < len {
                            let blen = (len - b0).min(FOLD_Z_X86_BATCH);
                            #[cfg(all(
                                not(feature = "no-avx512"),
                                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                            ))]
                            if use_avx512bw {
                                // SAFETY: `avx512bw_allowed()` verified AVX-512F + AVX-512BW and
                                // tier policy.
                                unsafe {
                                    fold_batch_centered_u8_avx512bw(
                                        ic,
                                        &f_slice[b0..b0 + blen],
                                        &mut acc32[b0..b0 + blen],
                                        &mut fext_buf[..blen],
                                    );
                                }
                                b0 += blen;
                                continue;
                            }
                            // SAFETY: `use_avx2` verified AVX2 support (entered only when
                            // `use_avx512bw || use_avx2`).
                            unsafe {
                                fold_batch_centered_u8_avx2(
                                    ic,
                                    &f_slice[b0..b0 + blen],
                                    &mut acc32[b0..b0 + blen],
                                    &mut fext_buf[..blen],
                                );
                            }
                            b0 += blen;
                        }
                    }
                    for (dst, src) in z_slice.iter_mut().zip(acc32.iter()) {
                        for k in 0..D {
                            dst[k] = src[k] as i64;
                        }
                    }
                });
                return z;
            }
        }
    }
    if workers <= 1 || m < 64 {
        for i in 0..r {
            let f_i = &f[i * m..(i + 1) * m];
            for (j, elem) in f_i.iter().enumerate() {
                c_v[i].mac_signed_centered_u8_into(elem, &mut z[j]);
            }
        }
        return z;
    }
    crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
        let j_lo = idx * chunk_m;
        let j_hi = j_lo + z_slice.len();
        for i in 0..r {
            let f_slice = &f[i * m + j_lo..i * m + j_hi];
            for (acc, elem) in z_slice.iter_mut().zip(f_slice.iter()) {
                c_v[i].mac_signed_centered_u8_into(elem, acc);
            }
        }
    });
    z
}

/// Largest chunk count for the SIMD `i16`/`i32` fold: every challenge has coefficients in
/// `{-2, ..., 2}` (`||c||_1 <= 128`, certified `<= 96`), so each chunk adds at most
/// `128 * 128 = 16_384 < i16::MAX` per coefficient; `i32` accumulators are exact up to
/// `131_071` chunks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const FOLD_Z_SIMD_MAX_CHUNKS: usize = (i32::MAX as usize) / (128 * 128);

/// Batch size for expanding `[-(f - 128), f - 128]` into L1D before unaligned window loads on
/// x86-64, separating writes from straddling reads to avoid store-to-load forwarding stalls.
#[cfg(target_arch = "x86_64")]
const FOLD_Z_X86_BATCH: usize = 16;

/// Public challenge `c in {-2, -1, 0, 1, 2}^64` partitioned by non-zero coefficient value so the
/// hot fold loop uses pure `i16` additions/subtractions with a single shift for `±2` terms.
#[cfg(target_arch = "x86_64")]
struct IndexedChallenge {
    pos1: [u8; D],
    neg1: [u8; D],
    pos2: [u8; D],
    neg2: [u8; D],
    n_pos1: usize,
    n_neg1: usize,
    n_pos2: usize,
    n_neg2: usize,
}

#[cfg(target_arch = "x86_64")]
impl IndexedChallenge {
    fn from_challenge(c: &Challenge) -> Option<Self> {
        let mut out = Self {
            pos1: [0; D],
            neg1: [0; D],
            pos2: [0; D],
            neg2: [0; D],
            n_pos1: 0,
            n_neg1: 0,
            n_pos2: 0,
            n_neg2: 0,
        };
        for (a, &ca) in c.0.iter().enumerate() {
            match ca {
                0 => {}
                1 => {
                    out.pos1[out.n_pos1] = a as u8;
                    out.n_pos1 += 1;
                }
                -1 => {
                    out.neg1[out.n_neg1] = a as u8;
                    out.n_neg1 += 1;
                }
                2 => {
                    out.pos2[out.n_pos2] = a as u8;
                    out.n_pos2 += 1;
                }
                -2 => {
                    out.neg2[out.n_neg2] = a as u8;
                    out.n_neg2 += 1;
                }
                _ => return None,
            }
        }
        Some(out)
    }
}

/// AVX-512BW batch kernel for [`fold_stage1_z_par`]: expands `f_batch` into `fext_buf` (`4 KiB`
/// in L1D), then accumulates `acc[b] += ic * (f_batch[b] - 128)` using 2 ZMMs (`32 x i16` each)
/// for `±1` and `±2` terms, combining `p1 + (p2 << 1)` (exact in `i16`: `|p1| <= 8192`,
/// `|p2 << 1| <= 16384`, `|p1 + (p2 << 1)| <= 16384 < i16::MAX`) before widening to `i32`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fold_batch_centered_u8_avx512bw(
    ic: &IndexedChallenge,
    f_batch: &[[u8; D]],
    acc_batch: &mut [[i32; D]],
    fext_buf: &mut [[i16; 2 * D]],
) {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm512_add_epi16, _mm512_add_epi32, _mm512_castsi512_si256,
        _mm512_cvtepi16_epi32, _mm512_cvtepu8_epi16, _mm512_extracti64x4_epi64,
        _mm512_loadu_si512, _mm512_set1_epi16, _mm512_setzero_si512, _mm512_slli_epi16,
        _mm512_storeu_si512, _mm512_sub_epi16,
    };
    let n = f_batch.len();
    assert_eq!(acc_batch.len(), n);
    assert_eq!(fext_buf.len(), n);

    let bias = _mm512_set1_epi16(128);
    let zero = _mm512_setzero_si512();
    for (f, fext) in f_batch.iter().zip(fext_buf.iter_mut()) {
        let fp = f.as_ptr();
        let v0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(fp as *const _)), bias);
        let v1 = _mm512_sub_epi16(
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(fp.add(32) as *const _)),
            bias,
        );
        let dp = fext.as_mut_ptr();
        _mm512_storeu_si512(dp.add(D) as *mut _, v0);
        _mm512_storeu_si512(dp.add(D + 32) as *mut _, v1);
        _mm512_storeu_si512(dp as *mut _, _mm512_sub_epi16(zero, v0));
        _mm512_storeu_si512(dp.add(32) as *mut _, _mm512_sub_epi16(zero, v1));
    }

    let pos1 = &ic.pos1[..ic.n_pos1];
    let neg1 = &ic.neg1[..ic.n_neg1];
    let pos2 = &ic.pos2[..ic.n_pos2];
    let neg2 = &ic.neg2[..ic.n_neg2];

    for (fext, acc) in fext_buf.iter().zip(acc_batch.iter_mut()) {
        let base_ptr = fext.as_ptr();
        let mut p1_0 = zero;
        let mut p1_1 = zero;
        for &a in pos1 {
            let p = base_ptr.add(D - a as usize);
            p1_0 = _mm512_add_epi16(p1_0, _mm512_loadu_si512(p as *const _));
            p1_1 = _mm512_add_epi16(p1_1, _mm512_loadu_si512(p.add(32) as *const _));
        }
        for &a in neg1 {
            let p = base_ptr.add(D - a as usize);
            p1_0 = _mm512_sub_epi16(p1_0, _mm512_loadu_si512(p as *const _));
            p1_1 = _mm512_sub_epi16(p1_1, _mm512_loadu_si512(p.add(32) as *const _));
        }

        let mut p2_0 = zero;
        let mut p2_1 = zero;
        for &a in pos2 {
            let p = base_ptr.add(D - a as usize);
            p2_0 = _mm512_add_epi16(p2_0, _mm512_loadu_si512(p as *const _));
            p2_1 = _mm512_add_epi16(p2_1, _mm512_loadu_si512(p.add(32) as *const _));
        }
        for &a in neg2 {
            let p = base_ptr.add(D - a as usize);
            p2_0 = _mm512_sub_epi16(p2_0, _mm512_loadu_si512(p as *const _));
            p2_1 = _mm512_sub_epi16(p2_1, _mm512_loadu_si512(p.add(32) as *const _));
        }

        let p0 = _mm512_add_epi16(p1_0, _mm512_slli_epi16(p2_0, 1));
        let p1 = _mm512_add_epi16(p1_1, _mm512_slli_epi16(p2_1, 1));

        let ap = acc.as_mut_ptr();
        let w0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(p0));
        let w1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(p0));
        let w2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(p1));
        let w3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(p1));
        _mm512_storeu_si512(
            ap as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap as *const _), w0),
        );
        _mm512_storeu_si512(
            ap.add(16) as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap.add(16) as *const _), w1),
        );
        _mm512_storeu_si512(
            ap.add(32) as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap.add(32) as *const _), w2),
        );
        _mm512_storeu_si512(
            ap.add(48) as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap.add(48) as *const _), w3),
        );
    }
}

/// AVX2 batch kernel for [`fold_stage1_z_par`]: same `±1`/`±2` `i16` formulation in 4 YMMs
/// (`16 x i16` each) widened into 8 YMMs of `i32` accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_batch_centered_u8_avx2(
    ic: &IndexedChallenge,
    f_batch: &[[u8; D]],
    acc_batch: &mut [[i32; D]],
    fext_buf: &mut [[i16; 2 * D]],
) {
    use core::arch::x86_64::{
        _mm256_add_epi16, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi16_epi32,
        _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_slli_epi16, _mm256_storeu_si256, _mm256_sub_epi16,
        _mm_loadu_si128,
    };
    let n = f_batch.len();
    assert_eq!(acc_batch.len(), n);
    assert_eq!(fext_buf.len(), n);

    let bias = _mm256_set1_epi16(128);
    let zero = _mm256_setzero_si256();
    for (f, fext) in f_batch.iter().zip(fext_buf.iter_mut()) {
        let fp = f.as_ptr();
        let dp = fext.as_mut_ptr();
        for g in 0..4 {
            let v = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm_loadu_si128(fp.add(16 * g) as *const _)),
                bias,
            );
            _mm256_storeu_si256(dp.add(D + 16 * g) as *mut _, v);
            _mm256_storeu_si256(dp.add(16 * g) as *mut _, _mm256_sub_epi16(zero, v));
        }
    }

    let pos1 = &ic.pos1[..ic.n_pos1];
    let neg1 = &ic.neg1[..ic.n_neg1];
    let pos2 = &ic.pos2[..ic.n_pos2];
    let neg2 = &ic.neg2[..ic.n_neg2];

    for (fext, acc) in fext_buf.iter().zip(acc_batch.iter_mut()) {
        let base_ptr = fext.as_ptr();
        let mut p1_0 = zero;
        let mut p1_1 = zero;
        let mut p1_2 = zero;
        let mut p1_3 = zero;
        for &a in pos1 {
            let p = base_ptr.add(D - a as usize);
            p1_0 = _mm256_add_epi16(p1_0, _mm256_loadu_si256(p as *const _));
            p1_1 = _mm256_add_epi16(p1_1, _mm256_loadu_si256(p.add(16) as *const _));
            p1_2 = _mm256_add_epi16(p1_2, _mm256_loadu_si256(p.add(32) as *const _));
            p1_3 = _mm256_add_epi16(p1_3, _mm256_loadu_si256(p.add(48) as *const _));
        }
        for &a in neg1 {
            let p = base_ptr.add(D - a as usize);
            p1_0 = _mm256_sub_epi16(p1_0, _mm256_loadu_si256(p as *const _));
            p1_1 = _mm256_sub_epi16(p1_1, _mm256_loadu_si256(p.add(16) as *const _));
            p1_2 = _mm256_sub_epi16(p1_2, _mm256_loadu_si256(p.add(32) as *const _));
            p1_3 = _mm256_sub_epi16(p1_3, _mm256_loadu_si256(p.add(48) as *const _));
        }

        let mut p2_0 = zero;
        let mut p2_1 = zero;
        let mut p2_2 = zero;
        let mut p2_3 = zero;
        for &a in pos2 {
            let p = base_ptr.add(D - a as usize);
            p2_0 = _mm256_add_epi16(p2_0, _mm256_loadu_si256(p as *const _));
            p2_1 = _mm256_add_epi16(p2_1, _mm256_loadu_si256(p.add(16) as *const _));
            p2_2 = _mm256_add_epi16(p2_2, _mm256_loadu_si256(p.add(32) as *const _));
            p2_3 = _mm256_add_epi16(p2_3, _mm256_loadu_si256(p.add(48) as *const _));
        }
        for &a in neg2 {
            let p = base_ptr.add(D - a as usize);
            p2_0 = _mm256_sub_epi16(p2_0, _mm256_loadu_si256(p as *const _));
            p2_1 = _mm256_sub_epi16(p2_1, _mm256_loadu_si256(p.add(16) as *const _));
            p2_2 = _mm256_sub_epi16(p2_2, _mm256_loadu_si256(p.add(32) as *const _));
            p2_3 = _mm256_sub_epi16(p2_3, _mm256_loadu_si256(p.add(48) as *const _));
        }

        let ps = [
            _mm256_add_epi16(p1_0, _mm256_slli_epi16(p2_0, 1)),
            _mm256_add_epi16(p1_1, _mm256_slli_epi16(p2_1, 1)),
            _mm256_add_epi16(p1_2, _mm256_slli_epi16(p2_2, 1)),
            _mm256_add_epi16(p1_3, _mm256_slli_epi16(p2_3, 1)),
        ];

        let ap = acc.as_mut_ptr();
        for (g, &pv) in ps.iter().enumerate() {
            let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(pv));
            let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(pv));
            _mm256_storeu_si256(
                ap.add(16 * g) as *mut _,
                _mm256_add_epi32(_mm256_loadu_si256(ap.add(16 * g) as *const _), lo),
            );
            _mm256_storeu_si256(
                ap.add(16 * g + 8) as *mut _,
                _mm256_add_epi32(_mm256_loadu_si256(ap.add(16 * g + 8) as *const _), hi),
            );
        }
    }
}

/// `acc += c * (f - 128)` in `Z[X] / (X^64 + 1)` for a certified challenge `c` (coefficients in
/// `{-2, ..., 2}`, `||c||_1 <= 96`). Every coefficient of the product is at most
/// `96 * 128 = 12_288` in absolute value, so it is formed exactly in `i16` lanes (`mla` by a
/// broadcast challenge coefficient over a sliding window of `[-(f - 128), f - 128]`) and then
/// widened into the `i32` accumulator.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mac_centered_u8_challenge_neon(c: &[i8; D], f: &[u8; D], acc: &mut [i32; D]) {
    use core::arch::aarch64::*;
    debug_assert!(c.iter().map(|&x| (x as i32).abs()).sum::<i32>() <= 96);
    // fext[64 + b] = f[b] - 128 and fext[b] = -(f[b] - 128): window `fext[64 - a ..]` holds the
    // coefficients of X^a * (f - 128) mod X^64 + 1.
    let mut fext = [0i16; 2 * D];
    let bias = vdupq_n_u8(128);
    for g in 0..D / 16 {
        let v = vld1q_u8(f.as_ptr().add(16 * g));
        let lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(v), vget_low_u8(bias)));
        let hi = vreinterpretq_s16_u16(vsubl_high_u8(v, bias));
        vst1q_s16(fext.as_mut_ptr().add(D + 16 * g), lo);
        vst1q_s16(fext.as_mut_ptr().add(D + 16 * g + 8), hi);
        vst1q_s16(fext.as_mut_ptr().add(16 * g), vnegq_s16(lo));
        vst1q_s16(fext.as_mut_ptr().add(16 * g + 8), vnegq_s16(hi));
    }
    let mut p = [vdupq_n_s16(0); 8];
    for (a, &ca) in c.iter().enumerate() {
        if ca == 0 {
            continue;
        }
        let base = fext.as_ptr().add(D - a);
        let cv = ca as i16;
        p[0] = vmlaq_n_s16(p[0], vld1q_s16(base), cv);
        p[1] = vmlaq_n_s16(p[1], vld1q_s16(base.add(8)), cv);
        p[2] = vmlaq_n_s16(p[2], vld1q_s16(base.add(16)), cv);
        p[3] = vmlaq_n_s16(p[3], vld1q_s16(base.add(24)), cv);
        p[4] = vmlaq_n_s16(p[4], vld1q_s16(base.add(32)), cv);
        p[5] = vmlaq_n_s16(p[5], vld1q_s16(base.add(40)), cv);
        p[6] = vmlaq_n_s16(p[6], vld1q_s16(base.add(48)), cv);
        p[7] = vmlaq_n_s16(p[7], vld1q_s16(base.add(56)), cv);
    }
    let ap = acc.as_mut_ptr();
    for (t, pv) in p.iter().enumerate() {
        let lo = vaddw_s16(vld1q_s32(ap.add(8 * t)), vget_low_s16(*pv));
        let hi = vaddw_high_s16(vld1q_s32(ap.add(8 * t + 4)), *pv);
        vst1q_s32(ap.add(8 * t), lo);
        vst1q_s32(ap.add(8 * t + 4), hi);
    }
}

// ============================================================================
// Compressed end-to-end proofs for general edits (crop, grayscale, blur, resize)
// ============================================================================

/// Validate `(params_v, params_rem, r_plane, l_planes, desc)` geometry for a compressed edit
/// proof, returning `(ell_v, ell_w)` on success.
///
/// Allows any image whose input byte count fits `D * params_v.m * params_v.r` and whose output
/// length fits `D * params_rem.m * r_plane` (with `params_rem.r == l_planes * r_plane` and
/// `l_planes == overlap_weights(desc.divisor()).len()`), using
/// `ell_w = max(ceil(log2(m_w)), 6 + log2(m_rem) + ceil(log2(r_plane)))` so fixed registered
/// profiles have a constant wire length across all admitted images.
pub(crate) fn validate_compressed_edit_geometry(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    r_plane: usize,
    l_planes: usize,
    desc: &EditDesc,
) -> Option<(usize, usize)> {
    if !desc.is_valid()
        || !params_v.m.is_power_of_two()
        || params_v.r == 0
        || params_v.kappa == 0
        || params_v.kappa2 == 0
        || params_v.linf_cap < 0
    {
        return None;
    }
    let n_v = desc.input_len()?;
    let m_w = desc.output_len()?;
    let n_cap = D.checked_mul(params_v.m)?.checked_mul(params_v.r)?;
    if n_v > n_cap {
        return None;
    }
    let ell_m_v = params_v.m.trailing_zeros() as usize;
    let ell_r_v = params_v.r.next_power_of_two().trailing_zeros() as usize;
    let ell_v = 6 + ell_m_v + ell_r_v;
    let base_ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

    if desc.divisor() == 1 {
        if params_rem.is_some() || r_plane != 0 || l_planes != 0 {
            return None;
        }
        if ell_v >= usize::BITS as usize || base_ell_w >= usize::BITS as usize {
            return None;
        }
        return Some((ell_v, base_ell_w));
    }

    let pr = params_rem?;
    if !pr.m.is_power_of_two()
        || pr.r == 0
        || pr.kappa == 0
        || pr.kappa2 == 0
        || pr.linf_cap < 0
    {
        return None;
    }
    let desc_l = overlap_weights(desc.divisor()).len();
    if l_planes != desc_l || r_plane == 0 || pr.r != l_planes.checked_mul(r_plane)? {
        return None;
    }
    let rem_cap = D.checked_mul(pr.m)?.checked_mul(r_plane)?;
    if m_w > rem_cap {
        return None;
    }
    let min_ell_rem =
        6 + (pr.m.trailing_zeros() as usize) + (r_plane.next_power_of_two().trailing_zeros() as usize);
    let ell_w = base_ell_w.max(min_ell_rem);
    if ell_v >= usize::BITS as usize || ell_w >= usize::BITS as usize {
        return None;
    }
    Some((ell_v, ell_w))
}

/// Remainder-side public proof header for compressed non-crop edits (`divisor > 1`).
#[derive(Clone, PartialEq, Eq)]
pub struct RemRootHeader {
    pub u_rem: Vec<Rq>,
    pub sc2: CubicSumcheckProof4,
    pub nu_bits: Vec<Fq4>,
    pub v_rem: Vec<Rq>,
    pub y_rem: Rq4,
}

/// Compact public proof header for compressed proofs of any canonical edit.
#[derive(Clone, PartialEq, Eq)]
pub struct EditRootHeader {
    pub sc1: SumcheckProof4,
    pub v_w: Vec<Rq>,
    pub y_v: Rq4,
    pub rem: Option<RemRootHeader>,
}

/// Remainder-side public proof header for zero-knowledge compressed edits (`D_div > 1`).
///
/// Omits `nu_bits` (hidden via `(C_0, C_1, z_nu)`) and `y_rem` (discharged via
/// `RowTerm::GadgetScalarWeighted` inside root `ct_rows`).
#[derive(Clone, PartialEq, Eq)]
pub struct ZkRemRootHeader {
    /// Blinded remainder outer commitment `u_rem in R_q^{kappa2_rem}` (`3,072 B`).
    pub u_rem: Vec<Rq>,
    /// Libra-masked cubic fused range sum-check `SC2` (`s_rem_hat`, `G_2`, `ell_w` cubic rounds).
    pub sc2: MaskedSc2Proof4,
    /// Schnorr linearization `(C_0, C_1, z_nu[0..L])` hiding `nu_bits` (`64 + 32 * L` bytes).
    pub nu_schnorr: NuBitsSchnorrProof4,
    /// Blinded Stage-1 remainder partial-evaluation commitment `v_rem in R_q^{kappa_drem}` (`3,072 B`).
    pub v_rem: Vec<Rq>,
}

/// Compact public proof header for zero-knowledge compressed proofs of any canonical edit.
///
/// Omits `sc1.claim` (reconstructed deterministically from `(w, desc, rho_w, [s_rem_hat])`),
/// omits `y_v` and `y_rem` (discharged via `RowTerm::GadgetScalarWeighted` inside root `ct_rows`),
/// and hides `nu_bits` behind `nu_schnorr` when `D_div > 1`.
#[derive(Clone, PartialEq, Eq)]
pub struct ZkEditRootHeader {
    /// Blinded rank-5 algebraic mask commitment `u_alg in R_q^{kappa_alg}` (`2,560 B`).
    pub u_alg: Vec<Rq>,
    /// Libra-masked degree-2 `SC1` proof (`G_1` + `ell_v` round polynomials; `sc1.claim` omitted).
    pub sc1: MaskedSc1Proof4,
    /// Blinded Stage-1 partial-evaluation commitment `v_w in R_q^{kappa_dw}` (`3,072 B`).
    pub v_w: Vec<Rq>,
    /// Optional remainder-side ZK header (`Some` iff `D_div > 1`).
    pub rem: Option<ZkRemRootHeader>,
}

/// Complete zero-knowledge compressed edit proof (`profile.is_zk() == true`).
#[derive(Clone, PartialEq, Eq)]
pub struct ZkCompressedEditProof {
    pub header: ZkEditRootHeader,
    pub folds: Vec<ZkLevelProof>,
    pub terminal: ZkTerminalProof,
}

/// Complete compressed edit proof: Stage-1 `F_{q^4}` sum-check and commitment header,
/// non-terminal folding proofs (`folds`), and terminal proof (`terminal`), or the zero-knowledge
/// payload in `zk` when produced under a `zk == true` profile.
#[derive(Clone, PartialEq, Eq)]
pub struct CompressedEditProof {
    pub header: EditRootHeader,
    pub folds: Vec<LevelProof>,
    pub terminal: TerminalProof,
    /// Present iff this proof was produced or decoded under a `zk == true` profile.
    pub zk: Option<ZkCompressedEditProof>,
}

/// Component-wise serialized byte breakdown for a `CompressedEditProof`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressedEditProofSize {
    pub u_alg_bytes: usize,
    pub u_rem_bytes: usize,
    pub sc2_bytes: usize,
    pub nu_bits_bytes: usize,
    pub sc1_bytes: usize,
    pub v_w_bytes: usize,
    pub y_v_bytes: usize,
    pub v_rem_bytes: usize,
    pub y_rem_bytes: usize,
    pub header_bytes: usize,
    /// Total serialized bytes of all `SC_norm` + `Y`-Schnorr sub-proofs across levels `0..=6`
    /// (`0` for non-ZK; included inside `folds_bytes` + `terminal_bytes` for ZK).
    pub sc_norm_bytes: usize,
    pub folds_bytes: usize,
    pub terminal_bytes: usize,
    pub total_bytes: usize,
}

/// Detailed prover wall-clock timing breakdown for compressed edit proofs (in seconds).
#[derive(Clone, Debug)]
pub struct CompressedEditProveTimings {
    pub apply_s: f64,
    pub rem_pack_s: f64,
    pub rem_inner_s: f64,
    pub rem_outer_s: f64,
    pub sc2_s: f64,
    pub sc1_s: f64,
    pub stage1_v_s: f64,
    pub stage1_rem_s: f64,
    pub root_build_s: f64,
    pub folds_s: Vec<f64>,
    pub fold_steps: Vec<FoldProveStepTimings>,
    pub terminal_s: f64,
    pub total_s: f64,
    pub peak_table_bytes: usize,
    /// Per-fold bimodal `Rej_0` JL attempt counts across ZK levels `1..=6` (empty in non-ZK).
    pub zk_jl_tries: Vec<usize>,
    /// Terminal Level-7 bimodal `Rej_0` JL attempt count (`0` in non-ZK).
    pub zk_terminal_jl_tries: usize,
    /// Terminal Level-7 joint 2-vector `Rej_1` attempt counts `(step1, step2)` (`(0, 0)` in non-ZK).
    pub zk_terminal_rej1_tries: (usize, usize),
    /// Root algebraic mask sampling + blinding + `u_alg` commitment time (ZK only).
    pub zk_root_u_alg_s: f64,
    /// Root `v_w` decomposition + blinding + commitment time within `stage1_v_s` (ZK only).
    pub zk_root_v_w_s: f64,
    /// Root CRT blinding sampling time across `r_brem`, `r_alg`, `r_vw`, `r_vrem` (ZK only).
    pub zk_root_blind_sample_s: f64,
    /// Root witness assembly + `x_slack` + `compile_root_relation_edit_zk_inner` time (ZK only).
    pub zk_root_compile_s: f64,
    /// Per-fold detailed ZK prover breakdown across levels `1..=6` (empty in non-ZK).
    pub zk_fold_steps: Vec<ZkFoldProveStepTimings>,
    /// Terminal Level-7 detailed ZK prover breakdown (default zeros in non-ZK).
    pub zk_terminal_timings: ZkTerminalProveTimings,
}

/// Detailed verifier wall-clock timing breakdown for compressed edit proofs (in seconds).
#[derive(Clone, Debug)]
pub struct CompressedEditVerifyTimings {
    pub sig_verify_s: f64,
    pub decode_s: f64,
    pub pub_image_s: f64,
    pub sc2_verify_s: f64,
    pub sc1_verify_s: f64,
    pub root_compile_s: f64,
    pub folds_s: Vec<f64>,
    pub fold_steps: Vec<FoldVerifyStepTimings>,
    pub terminal_s: f64,
    pub zk_terminal_timings: ZkTerminalVerifyTimings,
    pub total_s: f64,
}

fn empty_edit_verify_timings(decode_s: f64, total_s: f64) -> CompressedEditVerifyTimings {
    CompressedEditVerifyTimings {
        sig_verify_s: 0.0,
        decode_s,
        pub_image_s: 0.0,
        sc2_verify_s: 0.0,
        sc1_verify_s: 0.0,
        root_compile_s: 0.0,
        folds_s: Vec::new(),
        fold_steps: Vec::new(),
        terminal_s: 0.0,
        zk_terminal_timings: ZkTerminalVerifyTimings::default(),
        total_s,
    }
}

/// Checked canonical wire byte size computation for a `CompressedEditProof`, enforcing overflow
/// safety and upper caps before decoding any bytes.
///
/// `rem_dims` is `Some((kappa_brem, l_planes))` for remainder-carrying edits and `None` for crop.
pub fn checked_expected_compressed_edit_size(
    ell_v: usize,
    ell_w: usize,
    cfg: &EditRootConfig,
    rem_dims: Option<(usize, usize)>,
    n_0: usize,
    schedule: &Schedule,
) -> Option<CompressedEditProofSize> {
    if ell_v > 64 || ell_w > 64 || cfg.kappa_dw == 0 || cfg.kappa_dw > MAX_LEVEL_RANK {
        return None;
    }
    if cfg.rem.is_some() != rem_dims.is_some() {
        return None;
    }
    if cfg.zk != schedule.zk {
        return None;
    }
    if schedule.levels.len() > MAX_FOLD_LEVELS {
        return None;
    }

    if cfg.zk {
        if !schedule.is_valid_zk() {
            return None;
        }
        let zc = cfg.zk_cfg.as_ref()?;
        if zc.ell_v != ell_v
            || zc.kappa_alg == 0
            || zc.kappa_alg > MAX_LEVEL_RANK
            || !(2..=16).contains(&zc.blind_bits_vw)
            || !(2..=16).contains(&zc.blind_bits_alg)
        {
            return None;
        }
        let (u_rem_bytes, sc2_bytes, nu_bits_bytes, v_rem_bytes) =
            match (cfg.rem, zc.rem, rem_dims) {
                (Some(rc), Some(zrc), Some((kappa_brem, l_planes))) => {
                    if kappa_brem == 0
                        || kappa_brem > MAX_LEVEL_RANK
                        || rc.kappa_drem == 0
                        || rc.kappa_drem > MAX_LEVEL_RANK
                        || l_planes == 0
                        || l_planes > 64
                        || zrc.l_planes != l_planes
                        || zrc.ell_w != ell_w
                        || !(2..=16).contains(&zrc.blind_bits_brem)
                        || !(2..=16).contains(&zrc.blind_bits_vrem)
                    {
                        return None;
                    }
                    let u_b = kappa_brem.checked_mul(D * 8)?;
                    let sc2_b = 64usize.checked_add(ell_w.checked_mul(3 * 32)?)?;
                    let nu_b = 64usize.checked_add(l_planes.checked_mul(32)?)?;
                    let v_b = rc.kappa_drem.checked_mul(D * 8)?;
                    (u_b, sc2_b, nu_b, v_b)
                }
                (None, None, None) => (0, 0, 0, 0),
                _ => return None,
            };
        let u_alg_bytes = zc.kappa_alg.checked_mul(D * 8)?;
        let sc1_bytes = 32usize.checked_add(ell_v.checked_mul(2 * 32)?)?;
        let v_w_bytes = cfg.kappa_dw.checked_mul(D * 8)?;
        let header_bytes = u_alg_bytes
            .checked_add(u_rem_bytes)?
            .checked_add(sc2_bytes)?
            .checked_add(nu_bits_bytes)?
            .checked_add(sc1_bytes)?
            .checked_add(v_w_bytes)?
            .checked_add(v_rem_bytes)?;

        let folds_bytes =
            schedule.checked_zk_expected_folds_bytes(n_0, cfg.beta_0, zc.ell_norm_0)?;
        let terminal_bytes = schedule.checked_zk_expected_terminal_bytes(n_0, cfg.beta_0)?;

        // Sum SC_norm + Y-Schnorr bytes across levels 0..=L (informational breakdown).
        let mut sc_norm_bytes = 0usize;
        let mut n_cur = n_0;
        let mut ell_cur = zc.ell_norm_0;
        for (idx, lvl) in schedule.levels.iter().enumerate() {
            let norm_b = 32usize
                .checked_add(ell_cur.checked_mul(3 * 32)?)?
                .checked_add(3 * 32)?;
            sc_norm_bytes = sc_norm_bytes.checked_add(norm_b)?;
            let layout = lvl.zk_layout(n_cur)?;
            n_cur = layout.num_vars;
            if idx + 1 < schedule.levels.len() {
                ell_cur = layout.next_norm_num_vars?;
            }
        }
        let zk_term = schedule.zk_terminal.as_ref()?;
        let term_layout = zk_term.checked_layout(n_cur)?;
        let term_norm_b = 32usize
            .checked_add(term_layout.ell_norm_6.checked_mul(3 * 32)?)?
            .checked_add(3 * 32)?;
        sc_norm_bytes = sc_norm_bytes.checked_add(term_norm_b)?;

        let total_bytes = header_bytes.checked_add(folds_bytes)?.checked_add(terminal_bytes)?;
        if total_bytes > MAX_PROOF_BYTES {
            return None;
        }
        return Some(CompressedEditProofSize {
            u_alg_bytes,
            u_rem_bytes,
            sc2_bytes,
            nu_bits_bytes,
            sc1_bytes,
            v_w_bytes,
            y_v_bytes: 0,
            v_rem_bytes,
            y_rem_bytes: 0,
            header_bytes,
            sc_norm_bytes,
            folds_bytes,
            terminal_bytes,
            total_bytes,
        });
    }

    if cfg.zk_cfg.is_some() || schedule.terminal_mode != TerminalMode::Simultaneous {
        return None;
    }
    for lvl in &schedule.levels {
        if lvl.zk || !lvl.is_valid() {
            return None;
        }
    }
    if !schedule.terminal.is_valid() {
        return None;
    }

    let (u_rem_bytes, sc2_bytes, nu_bits_bytes, v_rem_bytes, y_rem_bytes) =
        match (cfg.rem, rem_dims) {
            (Some(rc), Some((kappa_brem, l_planes))) => {
                if kappa_brem == 0
                    || kappa_brem > MAX_LEVEL_RANK
                    || rc.kappa_drem == 0
                    || rc.kappa_drem > MAX_LEVEL_RANK
                    || l_planes == 0
                    || l_planes > 64
                {
                    return None;
                }
                let u_b = kappa_brem.checked_mul(D * 8)?;
                let sc2_b = 32usize.checked_add(ell_w.checked_mul(3 * 32)?)?;
                let nu_b = l_planes.checked_mul(32)?;
                let v_b = rc.kappa_drem.checked_mul(D * 8)?;
                let y_b = 4 * D * 8;
                (u_b, sc2_b, nu_b, v_b, y_b)
            }
            (None, None) => (0, 0, 0, 0, 0),
            _ => return None,
        };

    let sc1_bytes = 32usize.checked_add(ell_v.checked_mul(2 * 32)?)?;
    let v_w_bytes = cfg.kappa_dw.checked_mul(D * 8)?;
    let y_v_bytes = 4 * D * 8;
    let header_bytes = u_rem_bytes
        .checked_add(sc2_bytes)?
        .checked_add(nu_bits_bytes)?
        .checked_add(sc1_bytes)?
        .checked_add(v_w_bytes)?
        .checked_add(y_v_bytes)?
        .checked_add(v_rem_bytes)?
        .checked_add(y_rem_bytes)?;
    let folds_bytes = schedule.checked_expected_folds_bytes(cfg.beta_0)?;
    let terminal_bytes = schedule.checked_expected_terminal_bytes(n_0, cfg.beta_0)?;
    let total_bytes = header_bytes.checked_add(folds_bytes)?.checked_add(terminal_bytes)?;
    if total_bytes > MAX_PROOF_BYTES {
        return None;
    }
    Some(CompressedEditProofSize {
        u_alg_bytes: 0,
        u_rem_bytes,
        sc2_bytes,
        nu_bits_bytes,
        sc1_bytes,
        v_w_bytes,
        y_v_bytes,
        v_rem_bytes,
        y_rem_bytes,
        header_bytes,
        sc_norm_bytes: 0,
        folds_bytes,
        terminal_bytes,
        total_bytes,
    })
}

impl CompressedEditProof {
    /// Wrap a zero-knowledge compressed proof payload inside [`CompressedEditProof`].
    pub fn from_zk(zk_proof: ZkCompressedEditProof) -> Self {
        Self {
            header: EditRootHeader {
                sc1: SumcheckProof4 { claim: Fq4::ZERO, round_polys: Vec::new() },
                v_w: Vec::new(),
                y_v: Rq4::zero(),
                rem: None,
            },
            folds: Vec::new(),
            terminal: TerminalProof {
                nonces: [0u8; JL_MAPS],
                t_term: Vec::new(),
                p_jl: [[0i64; JL_ROWS]; JL_MAPS],
                b_lifts: [Rq::zero(); JL_LIFTS],
                h_polys: Vec::new(),
                z_term: Vec::new(),
            },
            zk: Some(zk_proof),
        }
    }

    /// Returns `true` iff this proof carries a zero-knowledge payload.
    #[inline]
    pub fn is_zk(&self) -> bool {
        self.zk.is_some()
    }

    /// Component-wise serialized byte breakdown of this proof under `profile`.
    pub fn size_breakdown(&self, profile: &EditProfile) -> CompressedEditProofSize {
        if let Some(zk_p) = &self.zk {
            assert!(profile.is_zk(), "ZK proof requires a ZK EditProfile");
            let u_alg_bytes = zk_p.header.u_alg.len() * D * 8;
            let (u_rem_bytes, sc2_bytes, nu_bits_bytes, v_rem_bytes) = match &zk_p.header.rem {
                Some(rem) => (
                    rem.u_rem.len() * D * 8,
                    rem.sc2.serialized_bytes(),
                    rem.nu_schnorr.serialized_bytes(),
                    rem.v_rem.len() * D * 8,
                ),
                None => (0, 0, 0, 0),
            };
            let sc1_bytes = 32 + zk_p.header.sc1.round_polys.len() * (2 * 32);
            let v_w_bytes = zk_p.header.v_w.len() * D * 8;
            let header_bytes = u_alg_bytes
                + u_rem_bytes
                + sc2_bytes
                + nu_bits_bytes
                + sc1_bytes
                + v_w_bytes
                + v_rem_bytes;

            let layout = ZkEditRootLayout::from_config(
                profile.params_v(),
                profile.params_rem.as_ref(),
                profile.r_plane,
                profile.l_planes,
                &profile.root_cfg,
            )
            .expect("invalid ZK EditProfile root layout");
            let mut n_cur = layout.num_vars;
            let mut beta_cur = profile.root_cfg.beta_0;
            let mut folds_bytes = 0usize;
            let mut sc_norm_bytes = 0usize;
            for (lvl, fp) in profile.schedule.levels.iter().zip(zk_p.folds.iter()) {
                let lcfg = lvl.zk_config.as_ref().expect("ZK level missing zk_config");
                let jl_params =
                    lcfg.jl_params(beta_cur)
                        .expect("invalid ZK fold JL params");
                folds_bytes += fp.serialized_bytes(&jl_params);
                sc_norm_bytes += 32 + fp.norm_proof.sumcheck.round_polys.len() * 3 * 32 + 3 * 32;
                n_cur = lvl.next_witness_len(n_cur);
                beta_cur = lvl.beta_out;
            }
            let zk_term = profile
                .schedule
                .zk_terminal
                .as_ref()
                .expect("ZK schedule missing zk_terminal");
            let jl_term =
                BimodalJlParams::try_new(beta_cur, zk_term.jl_gamma_num, zk_term.jl_gamma_den)
                    .expect("invalid ZK terminal JL params");
            let term_bounds = zk_term
                .checked_bounds(n_cur, beta_cur)
                .expect("invalid ZK terminal bounds");
            let terminal_bytes = zk_p.terminal.serialized_bytes(&jl_term, &term_bounds);
            sc_norm_bytes +=
                32 + zk_p.terminal.norm_proof.sumcheck.round_polys.len() * 3 * 32 + 3 * 32;
            return CompressedEditProofSize {
                u_alg_bytes,
                u_rem_bytes,
                sc2_bytes,
                nu_bits_bytes,
                sc1_bytes,
                v_w_bytes,
                y_v_bytes: 0,
                v_rem_bytes,
                y_rem_bytes: 0,
                header_bytes,
                sc_norm_bytes,
                folds_bytes,
                terminal_bytes,
                total_bytes: header_bytes + folds_bytes + terminal_bytes,
            };
        }

        assert!(!profile.is_zk(), "non-ZK proof cannot be measured under a ZK EditProfile");
        let (u_rem_bytes, sc2_bytes, nu_bits_bytes, v_rem_bytes, y_rem_bytes) =
            match &self.header.rem {
                Some(rem) => (
                    rem.u_rem.len() * D * 8,
                    32 + rem.sc2.round_polys.len() * (3 * 32),
                    rem.nu_bits.len() * 32,
                    rem.v_rem.len() * D * 8,
                    4 * D * 8,
                ),
                None => (0, 0, 0, 0, 0),
            };
        let sc1_bytes = 32 + self.header.sc1.round_polys.len() * (2 * 32);
        let v_w_bytes = self.header.v_w.len() * D * 8;
        let y_v_bytes = 4 * D * 8;
        let header_bytes = u_rem_bytes
            + sc2_bytes
            + nu_bits_bytes
            + sc1_bytes
            + v_w_bytes
            + y_v_bytes
            + v_rem_bytes
            + y_rem_bytes;

        let mut beta_cur = profile.root_cfg.beta_0;
        let mut folds_bytes = 0usize;
        for (lvl, fp) in profile.schedule.levels.iter().zip(self.folds.iter()) {
            folds_bytes += fp.serialized_bytes(beta_cur);
            beta_cur = lvl.beta_out;
        }
        let terminal_bytes = self.terminal.serialized_bytes(&profile.schedule.terminal, beta_cur);
        CompressedEditProofSize {
            u_alg_bytes: 0,
            u_rem_bytes,
            sc2_bytes,
            nu_bits_bytes,
            sc1_bytes,
            v_w_bytes,
            y_v_bytes,
            v_rem_bytes,
            y_rem_bytes,
            header_bytes,
            sc_norm_bytes: 0,
            folds_bytes,
            terminal_bytes,
            total_bytes: header_bytes + folds_bytes + terminal_bytes,
        }
    }

    /// Serialized byte size of every fold level, in order (levels `1..=5` non-ZK, `1..=6` ZK),
    /// computed exactly as in [`Self::size_breakdown`]; the entries sum to its `folds_bytes`.
    pub fn fold_level_bytes(&self, profile: &EditProfile) -> Vec<usize> {
        let mut beta_cur = profile.root_cfg.beta_0;
        let mut out = Vec::with_capacity(profile.schedule.levels.len());
        if let Some(zk_p) = &self.zk {
            for (lvl, fp) in profile.schedule.levels.iter().zip(zk_p.folds.iter()) {
                let lcfg = lvl.zk_config.as_ref().expect("ZK level missing zk_config");
                let jl_params =
                    lcfg.jl_params(beta_cur)
                        .expect("invalid ZK fold JL params");
                out.push(fp.serialized_bytes(&jl_params));
                beta_cur = lvl.beta_out;
            }
        } else {
            for (lvl, fp) in profile.schedule.levels.iter().zip(self.folds.iter()) {
                out.push(fp.serialized_bytes(beta_cur));
                beta_cur = lvl.beta_out;
            }
        }
        out
    }

    /// Serialize this proof into canonical wire bytes in strict causal transcript order:
    /// - Non-ZK: `[u_rem, sc2, nu_bits] -> sc1 -> v_w -> y_v -> [v_rem, y_rem] -> folds -> terminal`.
    /// - ZK Crop: `u_alg -> sc1(G_1, rounds) -> v_w -> zk_folds(1..=6) -> zk_terminal(7)`.
    pub fn to_bytes(&self, profile: &EditProfile) -> Vec<u8> {
        let sz = self.size_breakdown(profile);
        let mut out = Vec::with_capacity(sz.total_bytes);

        if let Some(zk_p) = &self.zk {
            assert!(profile.is_zk(), "ZK proof requires a ZK EditProfile");
            let zc = profile.root_cfg.zk_cfg.as_ref().expect("ZK profile missing zk_cfg");
            let layout = ZkEditRootLayout::from_config(
                profile.params_v(),
                profile.params_rem.as_ref(),
                profile.r_plane,
                profile.l_planes,
                &profile.root_cfg,
            )
            .expect("invalid ZK root layout");
            assert_eq!(zk_p.header.u_alg.len(), zc.kappa_alg);
            assert_eq!(zk_p.header.v_w.len(), profile.root_cfg.kappa_dw);
            assert_eq!(zk_p.header.rem.is_some(), profile.params_rem.is_some());
            assert_eq!(zk_p.folds.len(), profile.schedule.levels.len());

            // 1. Optional blinded remainder outer commitment u_rem, then u_alg (causal order).
            if let Some(rem) = &zk_p.header.rem {
                let pr = profile.params_rem.as_ref().unwrap();
                assert_eq!(rem.u_rem.len(), pr.kappa2);
                codec::pack_rq_slice(&rem.u_rem, &mut out);
            }
            codec::pack_rq_slice(&zk_p.header.u_alg, &mut out);

            // 2. Optional masked cubic SC2 + nu_bits Schnorr linearization.
            if let Some(rem) = &zk_p.header.rem {
                codec::pack_fq4(rem.sc2.s_rem_hat, &mut out);
                codec::pack_fq4(rem.sc2.mask_sum, &mut out);
                for poly in &rem.sc2.round_polys {
                    for &eval in poly {
                        codec::pack_fq4(eval, &mut out);
                    }
                }
                codec::pack_fq4(rem.nu_schnorr.c0, &mut out);
                codec::pack_fq4(rem.nu_schnorr.c1, &mut out);
                assert_eq!(rem.nu_schnorr.z_nu.len(), profile.l_planes);
                for &z in &rem.nu_schnorr.z_nu {
                    codec::pack_fq4(z, &mut out);
                }
            }

            // 3. Masked SC1 (mask_sum G_1 + ell_v degree-2 round polynomials; sc1.claim omitted).
            codec::pack_fq4(zk_p.header.sc1.mask_sum, &mut out);
            for poly in &zk_p.header.sc1.round_polys {
                codec::pack_fq4(poly[0], &mut out);
                codec::pack_fq4(poly[1], &mut out);
            }

            // 4. Blinded Stage-1 partial-evaluation commitments v_w and [v_rem] (y_v, y_rem omitted).
            codec::pack_rq_slice(&zk_p.header.v_w, &mut out);
            if let Some(rem) = &zk_p.header.rem {
                let rc = profile.root_cfg.rem.unwrap();
                assert_eq!(rem.v_rem.len(), rc.kappa_drem);
                codec::pack_rq_slice(&rem.v_rem, &mut out);
            }

            // 5. Non-terminal HVZK folds in causal order.
            let mut n_cur = layout.num_vars;
            let mut beta_cur = profile.root_cfg.beta_0;
            for (lvl, fp) in profile.schedule.levels.iter().zip(zk_p.folds.iter()) {
                let lcfg = lvl.zk_config.as_ref().expect("ZK level missing zk_config");
                let jl_params =
                    lcfg.jl_params(beta_cur)
                        .expect("invalid ZK fold JL params");
                out.extend_from_slice(&fp.to_bytes(&jl_params));
                n_cur = lvl.next_witness_len(n_cur);
                beta_cur = lvl.beta_out;
            }

            // 6. Amortized Level-7 ZK terminal proof.
            let zk_term = profile
                .schedule
                .zk_terminal
                .as_ref()
                .expect("ZK schedule missing zk_terminal");
            let jl_term =
                BimodalJlParams::try_new(beta_cur, zk_term.jl_gamma_num, zk_term.jl_gamma_den)
                    .expect("invalid ZK terminal JL params");
            let term_bounds = zk_term
                .checked_bounds(n_cur, beta_cur)
                .expect("invalid ZK terminal bounds");
            out.extend_from_slice(&zk_p.terminal.to_bytes(&jl_term, &term_bounds));

            debug_assert_eq!(out.len(), sz.total_bytes);
            return out;
        }

        assert!(!profile.is_zk(), "non-ZK proof cannot be serialized under a ZK EditProfile");
        // 1. Remainder pre-sumcheck commitment & cubic range sum-check (when divisor > 1).
        if let Some(rem) = &self.header.rem {
            codec::pack_rq_slice(&rem.u_rem, &mut out);
            codec::pack_fq4(rem.sc2.claim, &mut out);
            for poly in &rem.sc2.round_polys {
                for &eval in poly {
                    codec::pack_fq4(eval, &mut out);
                }
            }
            for &nu in &rem.nu_bits {
                codec::pack_fq4(nu, &mut out);
            }
        }

        // 2. Degree-2 edit-projection sum-check SC1.
        codec::pack_fq4(self.header.sc1.claim, &mut out);
        for poly in &self.header.sc1.round_polys {
            codec::pack_fq4(poly[0], &mut out);
            codec::pack_fq4(poly[1], &mut out);
        }

        // 3. Stage-1 partial-evaluation commitments and ring outputs.
        codec::pack_rq_slice(&self.header.v_w, &mut out);
        codec::pack_rq_slice(&self.header.y_v.c, &mut out);
        if let Some(rem) = &self.header.rem {
            codec::pack_rq_slice(&rem.v_rem, &mut out);
            codec::pack_rq_slice(&rem.y_rem.c, &mut out);
        }

        // 4. Non-terminal folds in causal order.
        let schedule = &profile.schedule;
        assert_eq!(self.folds.len(), schedule.levels.len());
        let mut beta_cur = profile.root_cfg.beta_0;
        for (lvl, fp) in schedule.levels.iter().zip(self.folds.iter()) {
            assert_eq!(fp.u1.len(), lvl.kappa_b);
            assert_eq!(fp.u2.len(), lvl.kappa_d);
            codec::pack_rq_slice(&fp.u1, &mut out);
            out.extend_from_slice(&fp.nonces);
            let m_jl = jl::jl_coord_cap(beta_cur);
            codec::pack_signed(&fp.p_jl[0], m_jl, &mut out);
            codec::pack_signed(&fp.p_jl[1], m_jl, &mut out);
            codec::pack_rq_slice(&fp.b_lifts, &mut out);
            codec::pack_rq_slice(&fp.u2, &mut out);
            beta_cur = lvl.beta_out;
        }

        // 5. Terminal proof in causal order.
        let tp = &self.terminal;
        assert_eq!(tp.t_term.len(), schedule.terminal.r_term);
        for ti in &tp.t_term {
            assert_eq!(ti.len(), schedule.terminal.kappa_term);
            codec::pack_rq_slice(ti, &mut out);
        }
        out.extend_from_slice(&tp.nonces);
        let m_jl_term = jl::jl_coord_cap(beta_cur);
        codec::pack_signed(&tp.p_jl[0], m_jl_term, &mut out);
        codec::pack_signed(&tp.p_jl[1], m_jl_term, &mut out);
        codec::pack_rq_slice(&tp.b_lifts, &mut out);
        assert_eq!(tp.h_polys.len(), schedule.terminal.h_count());
        codec::pack_rq_slice(&tp.h_polys, &mut out);

        let mut z_flat = Vec::with_capacity(tp.z_term.len() * D);
        for poly in &tp.z_term {
            z_flat.extend_from_slice(poly);
        }
        codec::pack_signed(&z_flat, schedule.terminal.beta_term_inf, &mut out);

        debug_assert_eq!(out.len(), sz.total_bytes);
        out
    }

    /// Strictly decode canonical wire bytes via `codec::Decoder`, rejecting any non-canonical
    /// field limb (`>= P`), out-of-cap signed integer, non-zero trailing bit, truncation, or
    /// trailing byte beyond EOF. Dispatches on `profile.is_zk()`.
    pub fn from_bytes(bytes: &[u8], profile: &EditProfile, desc: &EditDesc) -> Option<Self> {
        let pv = profile.params_v();
        let (ell_v, ell_w) = validate_compressed_edit_geometry(
            pv,
            profile.params_rem.as_ref(),
            profile.r_plane,
            profile.l_planes,
            desc,
        )?;
        if pv.kappa > MAX_LEVEL_RANK || pv.kappa2 > MAX_LEVEL_RANK {
            return None;
        }

        if profile.is_zk() {
            if !profile.camera.zk {
                return None;
            }
            let zc = profile.root_cfg.zk_cfg.as_ref()?;
            let layout = ZkEditRootLayout::from_config(
                pv,
                profile.params_rem.as_ref(),
                profile.r_plane,
                profile.l_planes,
                &profile.root_cfg,
            )?;
            if layout.ell_v != ell_v {
                return None;
            }
            if let Some(rl) = layout.rem {
                if rl.ell_w != ell_w || desc.divisor() <= 1 {
                    return None;
                }
            } else if desc.divisor() != 1 {
                return None;
            }
            let rem_dims = profile.params_rem.as_ref().map(|pr| (pr.kappa2, profile.l_planes));
            let expected_sz = checked_expected_compressed_edit_size(
                ell_v,
                ell_w,
                &profile.root_cfg,
                rem_dims,
                layout.num_vars,
                &profile.schedule,
            )?;
            if bytes.len() != expected_sz.total_bytes {
                return None;
            }

            let mut dec = Decoder::new(bytes);
            let u_rem_opt = if let Some(pr) = &profile.params_rem {
                Some(dec.read_rq_slice(pr.kappa2)?)
            } else {
                None
            };
            let u_alg = dec.read_rq_slice(zc.kappa_alg)?;

            let rem_sc2_opt = if u_rem_opt.is_some() {
                let s_rem_hat = dec.read_fq4()?;
                let sc2_mask_sum = dec.read_fq4()?;
                let mut sc2_polys = Vec::with_capacity(ell_w);
                for _ in 0..ell_w {
                    let g0 = dec.read_fq4()?;
                    let g2 = dec.read_fq4()?;
                    let g3 = dec.read_fq4()?;
                    sc2_polys.push([g0, g2, g3]);
                }
                let sc2 = MaskedSc2Proof4 {
                    s_rem_hat,
                    mask_sum: sc2_mask_sum,
                    round_polys: sc2_polys,
                };
                let c0 = dec.read_fq4()?;
                let c1 = dec.read_fq4()?;
                let mut z_nu = Vec::with_capacity(profile.l_planes);
                for _ in 0..profile.l_planes {
                    z_nu.push(dec.read_fq4()?);
                }
                let nu_schnorr = NuBitsSchnorrProof4 { c0, c1, z_nu };
                Some((sc2, nu_schnorr))
            } else {
                None
            };

            let mask_sum = dec.read_fq4()?;
            let mut sc1_polys = Vec::with_capacity(ell_v);
            for _ in 0..ell_v {
                let g0 = dec.read_fq4()?;
                let g2 = dec.read_fq4()?;
                sc1_polys.push([g0, g2]);
            }
            let sc1 = MaskedSc1Proof4 { mask_sum, round_polys: sc1_polys };
            let v_w = dec.read_rq_slice(profile.root_cfg.kappa_dw)?;

            let rem = match (u_rem_opt, rem_sc2_opt, profile.root_cfg.rem) {
                (Some(u_rem), Some((sc2, nu_schnorr)), Some(rc)) => {
                    let v_rem = dec.read_rq_slice(rc.kappa_drem)?;
                    Some(ZkRemRootHeader { u_rem, sc2, nu_schnorr, v_rem })
                }
                (None, None, None) => None,
                _ => return None,
            };

            let mut folds = Vec::with_capacity(profile.schedule.levels.len());
            let mut n_cur = layout.num_vars;
            let mut beta_cur = profile.root_cfg.beta_0;
            let mut ell_cur = zc.ell_norm_0;
            for (idx, lvl) in profile.schedule.levels.iter().enumerate() {
                let lvl_bytes = ZkLevelProof::checked_expected_bytes(lvl, beta_cur, ell_cur)?;
                let slice = dec.read_u8_slice(lvl_bytes)?;
                let fp = ZkLevelProof::from_bytes(slice, lvl, beta_cur, ell_cur)?;
                folds.push(fp);
                let l_layout = lvl.zk_layout(n_cur)?;
                n_cur = l_layout.num_vars;
                beta_cur = lvl.beta_out;
                if idx + 1 < profile.schedule.levels.len() {
                    ell_cur = l_layout.next_norm_num_vars?;
                }
            }

            let zk_term = profile.schedule.zk_terminal.as_ref()?;
            let term_bytes = zk_term.checked_expected_proof_bytes(n_cur, beta_cur)?;
            let term_slice = dec.read_u8_slice(term_bytes)?;
            let terminal = ZkTerminalProof::from_bytes(term_slice, zk_term, n_cur, beta_cur)?;

            if !dec.finish() {
                return None;
            }
            return Some(Self::from_zk(ZkCompressedEditProof {
                header: ZkEditRootHeader { u_alg, sc1, v_w, rem },
                folds,
                terminal,
            }));
        }

        if let Some(pr) = &profile.params_rem {
            if pr.kappa > MAX_LEVEL_RANK || pr.kappa2 > MAX_LEVEL_RANK {
                return None;
            }
        }
        let n_0 = checked_edit_root_witness_len(
            pv.kappa,
            pv.r,
            pv.m,
            profile.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
        )?;
        let rem_dims = profile.params_rem.as_ref().map(|pr| (pr.kappa2, profile.l_planes));
        let expected_sz = checked_expected_compressed_edit_size(
            ell_v,
            ell_w,
            &profile.root_cfg,
            rem_dims,
            n_0,
            &profile.schedule,
        )?;
        if bytes.len() != expected_sz.total_bytes {
            return None;
        }

        let mut dec = Decoder::new(bytes);

        // 1. Optional remainder pre-sumcheck commitment & cubic range sum-check.
        let rem_pre = if let Some(pr) = &profile.params_rem {
            let u_rem = dec.read_rq_slice(pr.kappa2)?;
            let sc2_claim = dec.read_fq4()?;
            let mut sc2_polys = Vec::with_capacity(ell_w);
            for _ in 0..ell_w {
                let g0 = dec.read_fq4()?;
                let g2 = dec.read_fq4()?;
                let g3 = dec.read_fq4()?;
                sc2_polys.push([g0, g2, g3]);
            }
            let sc2 = CubicSumcheckProof4 { claim: sc2_claim, round_polys: sc2_polys };
            let mut nu_bits = Vec::with_capacity(profile.l_planes);
            for _ in 0..profile.l_planes {
                nu_bits.push(dec.read_fq4()?);
            }
            Some((u_rem, sc2, nu_bits))
        } else {
            None
        };

        // 2. Degree-2 SC1.
        let sc1_claim = dec.read_fq4()?;
        let mut sc1_polys = Vec::with_capacity(ell_v);
        for _ in 0..ell_v {
            let g0 = dec.read_fq4()?;
            let g2 = dec.read_fq4()?;
            sc1_polys.push([g0, g2]);
        }
        let sc1 = SumcheckProof4 { claim: sc1_claim, round_polys: sc1_polys };

        // 3. Stage-1 partial-evaluation commitments and ring outputs.
        let v_w = dec.read_rq_slice(profile.root_cfg.kappa_dw)?;
        let y_v_vec = dec.read_rq_slice(4)?;
        let y_v = Rq4 { c: [y_v_vec[0], y_v_vec[1], y_v_vec[2], y_v_vec[3]] };
        let rem = match (rem_pre, profile.root_cfg.rem) {
            (Some((u_rem, sc2, nu_bits)), Some(rc)) => {
                let v_rem = dec.read_rq_slice(rc.kappa_drem)?;
                let y_rem_vec = dec.read_rq_slice(4)?;
                let y_rem = Rq4 {
                    c: [y_rem_vec[0], y_rem_vec[1], y_rem_vec[2], y_rem_vec[3]],
                };
                Some(RemRootHeader { u_rem, sc2, nu_bits, v_rem, y_rem })
            }
            (None, None) => None,
            _ => return None,
        };
        let header = EditRootHeader { sc1, v_w, y_v, rem };

        // 4. Non-terminal folds.
        let schedule = &profile.schedule;
        let mut folds = Vec::with_capacity(schedule.levels.len());
        let mut beta_cur = profile.root_cfg.beta_0;
        let mut n_cur = n_0;
        for lvl in &schedule.levels {
            let u1 = dec.read_rq_slice(lvl.kappa_b)?;
            let nonce_slice = dec.read_u8_slice(JL_MAPS)?;
            let nonces = [nonce_slice[0], nonce_slice[1]];
            let m_jl = jl::jl_coord_cap(beta_cur);
            let p0_vec = dec.read_signed(JL_ROWS, m_jl)?;
            let p1_vec = dec.read_signed(JL_ROWS, m_jl)?;
            let p_jl = [p0_vec.try_into().ok()?, p1_vec.try_into().ok()?];
            let lifts_vec = dec.read_rq_slice(JL_LIFTS)?;
            let b_lifts = [lifts_vec[0], lifts_vec[1], lifts_vec[2]];
            let u2 = dec.read_rq_slice(lvl.kappa_d)?;
            folds.push(LevelProof { nonces, u1, p_jl, b_lifts, u2 });
            n_cur = lvl.next_witness_len(n_cur);
            beta_cur = lvl.beta_out;
        }

        // 5. Terminal proof.
        let r_term = schedule.terminal.r_term;
        let kappa_term = schedule.terminal.kappa_term;
        let mut t_term = Vec::with_capacity(r_term);
        for _ in 0..r_term {
            t_term.push(dec.read_rq_slice(kappa_term)?);
        }
        let nonce_slice = dec.read_u8_slice(JL_MAPS)?;
        let nonces = [nonce_slice[0], nonce_slice[1]];
        let m_jl_term = jl::jl_coord_cap(beta_cur);
        let p0_vec = dec.read_signed(JL_ROWS, m_jl_term)?;
        let p1_vec = dec.read_signed(JL_ROWS, m_jl_term)?;
        let p_jl = [p0_vec.try_into().ok()?, p1_vec.try_into().ok()?];
        let lifts_vec = dec.read_rq_slice(JL_LIFTS)?;
        let b_lifts = [lifts_vec[0], lifts_vec[1], lifts_vec[2]];
        let h_polys = dec.read_rq_slice(schedule.terminal.h_count())?;

        let m_term = schedule.terminal.chunk_width(n_cur);
        let z_flat = dec.read_signed(m_term * D, schedule.terminal.beta_term_inf)?;
        let mut z_term = Vec::with_capacity(m_term);
        for chunk in z_flat.as_chunks::<D>().0 {
            z_term.push(*chunk);
        }
        let terminal = TerminalProof { nonces, t_term, p_jl, b_lifts, h_polys, z_term };

        if !dec.finish() {
            return None;
        }
        Some(CompressedEditProof { header, folds, terminal, zk: None })
    }
}

/// Parallel Stage-1 remainder response folding `z_rem[j] = sum_i c_rem[i] * b_rem[i*m + j]`
/// over `Z[X]/(X^64 + 1)` with ZERO centering offset.
///
/// Uses a fast bit-skipping negacyclic add/sub loop when `all_binary` is true (always true for
/// honest provers) and falls back to general `i16` negacyclic MAC otherwise.
fn fold_stage1_z_bits_par(
    b_rem: &[[u8; D]],
    m_rem: usize,
    r_rem: usize,
    c_rem: &[Challenge],
    all_binary: bool,
    threads: usize,
) -> Vec<[i64; D]> {
    let mut z = vec![[0i64; D]; m_rem];
    if m_rem == 0 || r_rem == 0 {
        return z;
    }

    #[inline(always)]
    fn mac_one_bit_poly(c: &Challenge, elem: &[u8; D], acc: &mut [i64; D]) {
        for b in 0..D {
            if elem[b] == 0 {
                continue;
            }
            let split = D - b;
            for a in 0..split {
                acc[a + b] += c.0[a] as i64;
            }
            for a in split..D {
                acc[a - split] -= c.0[a] as i64;
            }
        }
    }

    #[inline(always)]
    fn mac_one_u8_poly(c: &Challenge, elem: &[u8; D], acc: &mut [i64; D]) {
        let mut poly_i16 = [0i16; D];
        for k in 0..D {
            poly_i16[k] = elem[k] as i16;
        }
        c.mac_signed_i16_into(&poly_i16, acc);
    }

    let workers = threads.max(1).min(m_rem);
    if workers <= 1 || m_rem < 64 {
        for i in 0..r_rem {
            let b_i = &b_rem[i * m_rem..(i + 1) * m_rem];
            let ci = &c_rem[i];
            if all_binary {
                for (acc, elem) in z.iter_mut().zip(b_i.iter()) {
                    mac_one_bit_poly(ci, elem, acc);
                }
            } else {
                for (acc, elem) in z.iter_mut().zip(b_i.iter()) {
                    mac_one_u8_poly(ci, elem, acc);
                }
            }
        }
        return z;
    }

    let chunk_m = crate::pool::split_len(m_rem, workers);
    crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
        let j_lo = idx * chunk_m;
        let j_hi = j_lo + z_slice.len();
        for i in 0..r_rem {
            let b_slice = &b_rem[i * m_rem + j_lo..i * m_rem + j_hi];
            let ci = &c_rem[i];
            if all_binary {
                for (acc, elem) in z_slice.iter_mut().zip(b_slice.iter()) {
                    mac_one_bit_poly(ci, elem, acc);
                }
            } else {
                for (acc, elem) in z_slice.iter_mut().zip(b_slice.iter()) {
                    mac_one_u8_poly(ci, elem, acc);
                }
            }
        }
    });
    z
}

/// Branchless parallel Stage-1 remainder response folding `z_rem[j] = sum_i c_rem[i] * b_rem[i*m + j]`
/// over `Z[X]/(X^64 + 1)` with ZERO centering offset and zero secret-bit branches (used by ZK mode).
fn fold_stage1_z_bits_ct_par(
    b_rem: &[[u8; D]],
    m_rem: usize,
    r_rem: usize,
    c_rem: &[Challenge],
    all_binary: bool,
    threads: usize,
) -> Vec<[i64; D]> {
    if !all_binary {
        return fold_stage1_z_bits_par(b_rem, m_rem, r_rem, c_rem, false, threads);
    }
    let mut z = vec![[0i64; D]; m_rem];
    if m_rem == 0 || r_rem == 0 {
        return z;
    }

    #[inline(always)]
    fn mac_one_bit_poly_ct(c: &Challenge, elem: &[u8; D], acc: &mut [i64; D]) {
        for b in 0..D {
            let mask = 0i64.wrapping_sub((elem[b] & 1) as i64);
            let split = D - b;
            for a in 0..split {
                acc[a + b] += (c.0[a] as i64) & mask;
            }
            for a in split..D {
                acc[a - split] -= (c.0[a] as i64) & mask;
            }
        }
    }

    let workers = threads.max(1).min(m_rem);
    if workers <= 1 || m_rem < 64 {
        for i in 0..r_rem {
            let b_i = &b_rem[i * m_rem..(i + 1) * m_rem];
            let ci = &c_rem[i];
            for (acc, elem) in z.iter_mut().zip(b_i.iter()) {
                mac_one_bit_poly_ct(ci, elem, acc);
            }
        }
        return z;
    }

    let chunk_m = crate::pool::split_len(m_rem, workers);
    crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
        let j_lo = idx * chunk_m;
        let j_hi = j_lo + z_slice.len();
        for i in 0..r_rem {
            let b_slice = &b_rem[i * m_rem + j_lo..i * m_rem + j_hi];
            let ci = &c_rem[i];
            for (acc, elem) in z_slice.iter_mut().zip(b_slice.iter()) {
                mac_one_bit_poly_ct(ci, elem, acc);
            }
        }
    });
    z
}

pub(crate) fn absorb_rq_slice_labeled(tr: &mut Transcript, label: &[u8], elts: &[Rq]) {
    let mut bytes = Vec::with_capacity(elts.len() * D * 8);
    for elem in elts {
        for c in &elem.0 {
            bytes.extend_from_slice(&c.0.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &bytes);
}

pub(crate) fn squeeze_stage1_challenges_labeled(
    tr: &mut Transcript,
    label: &[u8],
    count: usize,
) -> Vec<Challenge> {
    tr.absorb_bytes(label, b"draw");
    tr.absorb_u64(b"count", count as u64);
    let mut xof = tr.clone_xof();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let c = Challenge::sample_lane_from_xof(&mut xof);
        let mut bytes = [0u8; D];
        for k in 0..D {
            bytes[k] = c.0[k] as u8;
        }
        tr.absorb_raw(&bytes);
        out.push(c);
    }
    out
}

/// Domain-separation prefix for 64-byte SHAKE256 digests of ML-DSA-65 camera verification keys.
const CAMERA_VK_DIGEST_DOMAIN: &[u8] = b"zkdrk-cam-vk-digest-v1";
/// Domain-separation prefix for 64-byte SHAKE256 digests of encoded ML-DSA-65 camera signatures.
const CAMERA_SIG_DIGEST_DOMAIN: &[u8] = b"zkdrk-cam-sig-digest-v1";

pub(crate) fn hash_camera_pk(camera_pk: &mldsa::PublicKey) -> [u8; 64] {
    let mut xof = Shake256::new();
    xof.absorb(CAMERA_VK_DIGEST_DOMAIN);
    xof.absorb(camera_pk.as_bytes());
    let mut out = [0u8; 64];
    xof.squeeze(&mut out);
    out
}

pub(crate) fn hash_camera_sig(camera_sig: &mldsa::Signature) -> [u8; 64] {
    let mut xof = Shake256::new();
    xof.absorb(CAMERA_SIG_DIGEST_DOMAIN);
    xof.absorb(camera_sig.as_bytes());
    let mut out = [0u8; 64];
    xof.squeeze(&mut out);
    out
}

/// Initialize the compressed edit Fiat--Shamir transcript rooted in the signed camera message
/// digest, 64-byte domain-separated digests of the camera verification key and signature, and the
/// edit-profile digest, followed by the edit descriptor, output digest, and locked root parameters.
#[allow(clippy::too_many_arguments)]
fn init_compressed_edit_transcript(
    cam_msg_digest: &[u8; 32],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    profile: &EditProfile,
    desc: &EditDesc,
    w_pub: &[u8],
    ell_v: usize,
    ell_w: usize,
    threads: usize,
) -> Transcript {
    let w_digest = hash_w_pub_compressed(w_pub, threads);
    let cam_vk_digest = hash_camera_pk(camera_pk);
    let cam_sig_digest = hash_camera_sig(camera_sig);
    let mut tr = Transcript::new(COMPRESSED_EDIT_TRANSCRIPT_DOMAIN);
    tr.absorb_bytes(b"cam_msg_digest", cam_msg_digest);
    tr.absorb_bytes(b"cam_vk_digest", &cam_vk_digest);
    tr.absorb_bytes(b"cam_sig_digest", &cam_sig_digest);
    tr.absorb_bytes(b"edit_profile_digest", &profile.edit_digest);
    e2e::absorb_edit_desc(&mut tr, desc);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    tr.absorb_bytes(b"w_hash", &w_digest);

    let pv = profile.params_v();
    tr.absorb_u64(b"kappa_v", pv.kappa as u64);
    tr.absorb_u64(b"kappa2_v", pv.kappa2 as u64);
    tr.absorb_u64(b"m_v", pv.m as u64);
    tr.absorb_u64(b"r_v", pv.r as u64);
    tr.absorb_u64(b"seed_a_v", pv.seed_a);
    tr.absorb_u64(b"seed_b_v", pv.seed_b);
    tr.absorb_u64(b"kappa_dw", profile.root_cfg.kappa_dw as u64);
    tr.absorb_u64(b"seed_dw", profile.root_cfg.seed_dw);
    tr.absorb_u64(b"split_base_v", profile.root_cfg.split_base_v as u64);

    match (&profile.params_rem, profile.root_cfg.rem) {
        (Some(pr), Some(rc)) => {
            tr.absorb_u64(b"has_rem", 1);
            tr.absorb_u64(b"kappa_rem", pr.kappa as u64);
            tr.absorb_u64(b"kappa2_rem", pr.kappa2 as u64);
            tr.absorb_u64(b"m_rem", pr.m as u64);
            tr.absorb_u64(b"r_rem", pr.r as u64);
            tr.absorb_u64(b"r_plane", profile.r_plane as u64);
            tr.absorb_u64(b"l_planes", profile.l_planes as u64);
            tr.absorb_u64(b"seed_a_rem", pr.seed_a);
            tr.absorb_u64(b"seed_b_rem", pr.seed_b);
            tr.absorb_u64(b"kappa_drem", rc.kappa_drem as u64);
            tr.absorb_u64(b"seed_drem", rc.seed_drem);
            tr.absorb_u64(b"split_base_rem", rc.split_base as u64);
        }
        _ => tr.absorb_u64(b"has_rem", 0),
    }
    tr.absorb_u64(b"beta_0", profile.root_cfg.beta_0);
    tr
}

fn hash_w_pub_zk(w: &[u8], threads: usize) -> [u8; 64] {
    shake256_tree_hash(COMPRESSED_ZK_W_HASH_DOMAIN, w, threads)
}

/// Initialize the zero-knowledge compressed edit Fiat--Shamir transcript under domain
/// `"zkdrk-zk-edit-v1"`, rooted in `cam_msg.digest()`, 64-byte domain-separated digests of
/// `camera_pk` and `camera_sig`, `profile.edit_digest`, `desc`, the 64-byte parallel SHAKE256
/// tree digest of `w` under `"zkdrk-w-pixels-zk-v1"`, and all public camera/root parameters.
#[allow(clippy::too_many_arguments)]
fn init_zk_edit_transcript(
    cam_msg_digest: &[u8; 32],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    profile: &EditProfile,
    desc: &EditDesc,
    w_pub: &[u8],
    ell_v: usize,
    ell_w: usize,
    threads: usize,
) -> Transcript {
    let w_digest = hash_w_pub_zk(w_pub, threads);
    let cam_vk_digest = hash_camera_pk(camera_pk);
    let cam_sig_digest = hash_camera_sig(camera_sig);
    let mut tr = Transcript::new(COMPRESSED_ZK_EDIT_TRANSCRIPT_DOMAIN);
    tr.absorb_bytes(b"cam_msg_digest", cam_msg_digest);
    tr.absorb_bytes(b"cam_vk_digest", &cam_vk_digest);
    tr.absorb_bytes(b"cam_sig_digest", &cam_sig_digest);
    tr.absorb_bytes(b"edit_profile_digest", &profile.edit_digest);
    e2e::absorb_edit_desc(&mut tr, desc);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    tr.absorb_bytes(b"w_hash_zk", &w_digest);

    let pv = profile.params_v();
    let seed_b_blind = profile
        .camera
        .seed_b_blind
        .expect("ZK CameraProfile must define seed_b_blind");
    let zc = profile
        .root_cfg
        .zk_cfg
        .as_ref()
        .expect("ZK EditRootConfig must define zk_cfg");
    tr.absorb_u64(b"kappa_v", pv.kappa as u64);
    tr.absorb_u64(b"kappa2_v", pv.kappa2 as u64);
    tr.absorb_u64(b"m_v", pv.m as u64);
    tr.absorb_u64(b"r_v", pv.r as u64);
    tr.absorb_u64(b"seed_a_v", pv.seed_a);
    tr.absorb_u64(b"seed_b_v", pv.seed_b);
    tr.absorb_bytes(b"seed_b_blind_v", &seed_b_blind);
    tr.absorb_u64(b"kappa_dw", profile.root_cfg.kappa_dw as u64);
    tr.absorb_u64(b"blind_bits_vw", zc.blind_bits_vw as u64);
    tr.absorb_bytes(b"seed_dw_256", &zc.seed_dw_256);
    tr.absorb_bytes(b"seed_dw_blind_256", &zc.seed_dw_blind_256);
    tr.absorb_u64(b"kappa_alg", zc.kappa_alg as u64);
    tr.absorb_u64(b"blind_bits_alg", zc.blind_bits_alg as u64);
    tr.absorb_bytes(b"seed_dalg_256", &zc.seed_dalg_256);
    tr.absorb_bytes(b"seed_dalg_blind_256", &zc.seed_dalg_blind_256);
    tr.absorb_u64(b"split_base_v", profile.root_cfg.split_base_v as u64);
    if let (Some(pr), Some(rc), Some(zrc)) = (&profile.params_rem, profile.root_cfg.rem, zc.rem) {
        tr.absorb_u64(b"has_rem", 1);
        tr.absorb_u64(b"kappa_rem", pr.kappa as u64);
        tr.absorb_u64(b"kappa2_rem", pr.kappa2 as u64);
        tr.absorb_u64(b"m_rem", pr.m as u64);
        tr.absorb_u64(b"r_rem", pr.r as u64);
        tr.absorb_u64(b"r_plane", profile.r_plane as u64);
        tr.absorb_u64(b"l_planes", profile.l_planes as u64);
        tr.absorb_u64(b"seed_a_rem", pr.seed_a);
        tr.absorb_u64(b"seed_b_rem", pr.seed_b);
        tr.absorb_u64(b"blind_bits_brem", zrc.blind_bits_brem as u64);
        tr.absorb_bytes(b"seed_brem_blind_256", &zrc.seed_brem_blind_256);
        tr.absorb_u64(b"kappa_drem", rc.kappa_drem as u64);
        tr.absorb_u64(b"blind_bits_vrem", zrc.blind_bits_vrem as u64);
        tr.absorb_bytes(b"seed_drem_256", &zrc.seed_drem_256);
        tr.absorb_bytes(b"seed_drem_blind_256", &zrc.seed_drem_blind_256);
        tr.absorb_u64(b"split_base_rem", rc.split_base as u64);
    } else {
        tr.absorb_u64(b"has_rem", 0);
    }
    tr.absorb_u64(b"ell_norm_0", zc.ell_norm_0 as u64);
    tr.absorb_u64(b"beta_0", profile.root_cfg.beta_0);
    tr
}

/// Core zero-knowledge compressed edit prover (`profile.is_zk() == true`) supporting all six
/// canonical edit kinds (`Crop`, `Redact`, `CropRedact`, `Grayscale`, `BoxBlur`, `Resize`) over
/// the full 7-level causal transcript (`"zkdrk-zk-edit-v1"`):
/// `[u_rem] -> u_alg -> rho_w -> [masked SC2 + nu_bits Schnorr] -> masked SC1 -> blinded v_w [, v_rem]
/// -> c_v [, c_rem] -> R_0^ZK -> 6 HVZK folds -> ZkAmortized terminal`.
#[allow(clippy::too_many_arguments)]
fn prove_edit_compressed_zk_inner<R: ZkRng>(
    cam_msg_digest: &[u8; 32],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    r_cam: &[[i16; D]],
    desc: &EditDesc,
    w_pub: &[u8],
    rem_vals: Vec<u64>,
    custom_planes: Option<Vec<Vec<u8>>>,
    rng: &mut R,
    threads: usize,
    apply_s: f64,
    total_t0: Instant,
) -> Result<(CompressedEditProof, CompressedEditProveTimings), ProveError> {
    if !profile.is_zk() || !profile.camera.zk {
        return Err(ProveError::InvalidInput("ZK prover requires a ZK EditProfile"));
    }
    let threads = threads.max(1);
    let pv = profile.params_v();
    let (ell_v, ell_w) = validate_compressed_edit_geometry(
        pv,
        profile.params_rem.as_ref(),
        profile.r_plane,
        profile.l_planes,
        desc,
    )
    .ok_or(ProveError::InvalidInput("invalid ZK EditProfile or edit geometry"))?;
    let zc = profile
        .root_cfg
        .zk_cfg
        .as_ref()
        .ok_or(ProveError::InvalidInput("ZK EditRootConfig must define zk_cfg"))?;
    let layout = ZkEditRootLayout::from_config(
        pv,
        profile.params_rem.as_ref(),
        profile.r_plane,
        profile.l_planes,
        &profile.root_cfg,
    )
    .ok_or(ProveError::InvalidInput("invalid ZK edit root layout"))?;
    if layout.ell_v != ell_v {
        return Err(ProveError::InvalidInput("profile ell_v mismatch"));
    }
    if let Some(rl) = layout.rem {
        if rl.ell_w != ell_w {
            return Err(ProveError::InvalidInput("profile ell_w mismatch"));
        }
    }
    if f.len() != pv.m * pv.r
        || u_v.len() != pv.kappa2
        || t_v.len() != pv.r
        || t_v.iter().any(|ti| ti.len() != pv.kappa)
        || r_cam.len() != layout.m_cam_blind
        || !r_cam.iter().all(|p| p.iter().all(|&c| (-2..=1).contains(&c)))
    {
        return Err(ProveError::InvalidInput(
            "packed image, camera commitment, or camera blinding mismatch",
        ));
    }

    let m_w = desc
        .output_len()
        .ok_or(ProveError::InvalidInput("edit output length overflow"))?;
    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    // Initialize the ZK Fiat--Shamir transcript over the complete public statement first, and
    // derive the per-proof hedged RNG seed as SHAKE256(domain || 64-byte seed || statement_digest)
    // before sampling any blinding vector or Libra/Schnorr mask. Reusing a caller-supplied RNG
    // state across distinct statements therefore never repeats masks, while identical
    // (seed, statement) pairs remain deterministic across thread counts.
    let mut tr = init_zk_edit_transcript(
        cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        desc,
        w_pub,
        ell_v,
        ell_w,
        threads,
    );
    let mut init_stmt_digest = [0u8; 64];
    tr.clone_xof().squeeze(&mut init_stmt_digest);
    let mut raw_seed = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw_seed);
    let mut hedge_xof = Shake256::new();
    hedge_xof.absorb(COMPRESSED_ZK_HEDGED_RNG_DOMAIN);
    hedge_xof.absorb(&raw_seed);
    hedge_xof.absorb(&init_stmt_digest);
    let mut hedged_seed = [0u8; zk::SECRET_SEED_BYTES];
    hedge_xof.squeeze(&mut hedged_seed);
    zk::zeroize_bytes(&mut raw_seed);
    hedge_xof.zeroize();
    let mut hedged_rng = Shake256Rng::from_seed(COMPRESSED_ZK_HEDGED_RNG_DOMAIN, &hedged_seed);
    zk::zeroize_bytes(&mut hedged_seed);
    let rng = &mut hedged_rng;

    enum ZkSc2Planes {
        Packed(Vec<Vec<u64>>),
        Custom(Vec<Vec<u8>>),
    }

    enum RemWitness {
        PackedColMasks(Vec<u64>),
        ExplicitBytes(Vec<[u8; D]>, bool),
    }

    // Phase 0 (D_div > 1): Branchless bit-plane packing & blinded outer commitment u_rem BEFORE rho_w.
    let mut rem_pack_s = 0.0f64;
    let mut rem_inner_s = 0.0f64;
    let mut rem_outer_s = 0.0f64;
    let mut zk_root_blind_sample_s = 0.0f64;
    let mut rem_commit_state = if divisor > 1 {
        let pr = profile
            .params_rem
            .as_ref()
            .ok_or(ProveError::InvalidInput("missing params_rem for remainder edit"))?;
        let rc = profile
            .root_cfg
            .rem
            .ok_or(ProveError::InvalidInput("missing root_cfg.rem for remainder edit"))?;
        let zrc = zc
            .rem
            .ok_or(ProveError::InvalidInput("missing zk_cfg.rem for remainder edit"))?;
        let rl = layout
            .rem
            .ok_or(ProveError::InvalidInput("missing layout.rem for remainder edit"))?;
        let pk_t0 = Instant::now();
        let (rem_wit, sc2_planes) = if let Some(planes) = custom_planes {
            let all_bin = planes.iter().all(|pl| pl.iter().all(|&b| b <= 1));
            let b_rem = pack_compact_planes_from_bits(&planes, pr.m, profile.r_plane);
            drop(rem_vals);
            (RemWitness::ExplicitBytes(b_rem, all_bin), ZkSc2Planes::Custom(planes))
        } else {
            let (packed_u64, actual_r_plane) =
                pack_compact_bit_planes_u64_par(&rem_vals, divisor, pr.m, threads);
            if actual_r_plane > profile.r_plane {
                return Err(ProveError::InvalidInput(
                    "remainder plane chunks exceed profile r_plane",
                ));
            }
            drop(rem_vals);
            let col_masks =
                build_col_masks_from_packed_planes(&packed_u64, pr.m, profile.r_plane, threads);
            (RemWitness::PackedColMasks(col_masks), ZkSc2Planes::Packed(packed_u64))
        };
        rem_pack_s = pk_t0.elapsed().as_secs_f64();

        let (mut u_rem, t_rem) = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) => {
                let (u, t, in_s, out_s) =
                    greyhound::commit_bits_col_masks_ntt_with_timings(pr, col_masks, threads);
                rem_inner_s = in_s;
                rem_outer_s = out_s;
                (u, t)
            }
            RemWitness::ExplicitBytes(b_rem, true) => {
                let (u, t, in_s, out_s) =
                    greyhound::commit_bits_ntt_with_timings(pr, b_rem, threads);
                rem_inner_s = in_s;
                rem_outer_s = out_s;
                (u, t)
            }
            RemWitness::ExplicitBytes(b_rem, false) => {
                let ct0 = Instant::now();
                let use_crt2 = if cfg!(target_arch = "aarch64") {
                    greyhound::a64_commit_kernel_on(greyhound::A64_K_BYTE_PANEL)
                } else {
                    true
                };
                let (u, t) = if !use_crt2 {
                    greyhound::commit_ntt_with_threads(pr, b_rem, threads)
                } else {
                    greyhound::commit_u8_crt2_ntt(pr, b_rem, threads)
                };
                rem_inner_s = ct0.elapsed().as_secs_f64();
                rem_outer_s = 0.0;
                (u, t)
            }
        };
        let blind_t0 = Instant::now();
        let r_brem = zk::sample_crt_blinding_i16(rng, zrc.blind_bits_brem, rl.m_brem_blind);
        zk_root_blind_sample_s += blind_t0.elapsed().as_secs_f64();
        let u_rem_blind =
            commit_i16_256_ntt_par(&zrc.seed_brem_blind_256, pr.kappa2, &r_brem, threads);
        for (dst, b) in u_rem.iter_mut().zip(u_rem_blind.iter()) {
            *dst = dst.add(b);
        }
        rem_outer_s += blind_t0.elapsed().as_secs_f64();

        Some((pr, rc, zrc, rl, rem_wit, Some(sc2_planes), u_rem, t_rem, r_brem))
    } else {
        drop(rem_vals);
        None
    };

    // Phase 1: Sample SC1 quadratic mask + Level-0 SC_norm/Y_0-Schnorr masks (+ delta_link,
    // SC2 cubic mask, nu_bits Schnorr mask when D_div > 1), pack into u_alg with uniform trailing
    // F_q limbs, and commit u_alg = D_alg * m_alg_hat + D_{alg,blind} * r_alg BEFORE squeezing rho_w.
    let root_mask_t0 = Instant::now();
    let sc1_mask = UniSumMask4::sample_uniform(rng, ell_v);
    let norm_opening0 = ZkNormMaskOpening::sample_uniform(rng, layout.ell_norm_0);
    let rem_masks = if divisor > 1 {
        let delta_link = sample_fq4_from_rng(rng);
        let sc2_mask = CubicUniSumMask4::sample_uniform(rng, ell_w);
        let nu_mask = NuBitsSchnorrMask4::sample_uniform(rng, l_planes);
        Some((delta_link, sc2_mask, nu_mask))
    } else {
        None
    };
    let mut alg_scalars = Vec::with_capacity(layout.m_alg_rings * (D / 4));
    alg_scalars.extend_from_slice(&sc1_mask.to_scalars());
    alg_scalars.extend_from_slice(&norm_opening0.to_scalars());
    if let Some((delta_link, ref sc2_mask, ref nu_mask)) = rem_masks {
        alg_scalars.push(delta_link);
        alg_scalars.extend_from_slice(&sc2_mask.to_scalars());
        alg_scalars.extend_from_slice(&nu_mask.to_scalars());
    }
    debug_assert_eq!(alg_scalars.len(), layout.k_alg);
    while alg_scalars.len() < layout.m_alg_rings * (D / 4) {
        alg_scalars.push(sample_fq4_from_rng(rng));
    }
    let m_alg_rings = pack_fq4_scalars(&alg_scalars);
    debug_assert_eq!(m_alg_rings.len(), layout.m_alg_rings);
    let mut m_alg_hat = Vec::with_capacity(layout.m_alg_hat_len);
    for elem in &m_alg_rings {
        let digits = decomp::dig_balanced(elem, BYTE_LOG_BASE, BYTE_DIGITS);
        m_alg_hat.extend_from_slice(&digits);
    }
    let tb_alg = Instant::now();
    let mut r_alg = zk::sample_crt_blinding_i16(rng, zc.blind_bits_alg, layout.m_alg_blind);
    zk_root_blind_sample_s += tb_alg.elapsed().as_secs_f64();
    let mut u_alg = commit_i16_256_ntt_par(&zc.seed_dalg_256, zc.kappa_alg, &m_alg_hat, threads);
    let u_alg_blind =
        commit_i16_256_ntt_par(&zc.seed_dalg_blind_256, zc.kappa_alg, &r_alg, threads);
    for (dst, b) in u_alg.iter_mut().zip(u_alg_blind.iter()) {
        *dst = dst.add(b);
    }
    let zk_root_u_alg_s = root_mask_t0.elapsed().as_secs_f64();
    let mut root_build_s = zk_root_u_alg_s;

    // Phase 2: Absorb [u_rem] and u_alg into the statement-initialized ZK transcript, then squeeze rho_w.
    if let Some((_, _, _, _, _, _, ref u_rem, _, _)) = rem_commit_state {
        absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-rem", u_rem);
    }
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-alg", &u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);

    // Phase 3a (D_div > 1): Masked cubic SC2 + nu_bits Schnorr linearization -> eta_fold.
    let mut sc2_s = 0.0f64;
    let mut peak_table_bytes = 0usize;
    let sc2_state = if let (
        Some((_, _, _, _, _, ref mut sc2_planes_opt, _, _, _)),
        Some((delta_link, ref sc2_mask, ref nu_mask)),
    ) = (&mut rem_commit_state, &rem_masks)
    {
        let sc2_t0 = Instant::now();
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let sc2_planes = sc2_planes_opt.take().unwrap();
        let sc2_out = match &sc2_planes {
            ZkSc2Planes::Packed(packed) => prove_masked_fused_range_cubic_packed_ext(
                packed,
                m_w,
                ell_w,
                &weights,
                &rho_w,
                &tau_w,
                gamma,
                beta_bit,
                sc2_mask,
                *delta_link,
                &mut tr,
                threads,
            ),
            ZkSc2Planes::Custom(compact) => prove_masked_fused_range_cubic_ext(
                compact,
                m_w,
                ell_w,
                &weights,
                &rho_w,
                &tau_w,
                gamma,
                beta_bit,
                sc2_mask,
                *delta_link,
                &mut tr,
                threads,
            ),
        };
        drop(sc2_planes);
        peak_table_bytes = peak_table_bytes.max(sc2_out.peak_table_bytes);

        let (a_c, b_c) = nu_bits_quadratic_coeffs(
            &weights,
            &rho_w,
            &tau_w,
            &sc2_out.sigma,
            gamma,
            beta_bit,
        );
        let (nu_schnorr, chi, eta_fold) =
            prove_nu_bits_schnorr(&a_c, &b_c, &sc2_out.nu_bits, nu_mask, &mut tr);
        let chi_sq = chi.square();
        let mut quad_sum = Fq4::ZERO;
        for l in 0..l_planes {
            let z = nu_schnorr.z_nu[l];
            quad_sum = quad_sum
                .add(a_c[l].mul(z.square()))
                .add(chi.mul(b_c[l]).mul(z));
        }
        let quad_rhs = quad_sum
            .sub(nu_schnorr.c0)
            .sub(chi.mul(nu_schnorr.c1))
            .sub(chi_sq.mul(sc2_out.e_final));
        let bind_rhs = combine_folded_nu_evals(&nu_schnorr.z_nu, eta_fold);
        let nu_claim = NuBitsSchnorrLinearClaim4 {
            chi,
            chi_sq,
            quad_rhs,
            eta_fold,
            bind_rhs,
        };
        sc2_s = sc2_t0.elapsed().as_secs_f64();
        Some((sc2_out, nu_schnorr, nu_claim))
    } else {
        None
    };

    // Phase 3b: Masked degree-2 SC1 (sc1.claim omitted; delta_link cancels against S_hat_rem).
    let sc1_t0 = Instant::now();
    let sc1_delta_link = rem_masks.as_ref().map_or(Fq4::ZERO, |(d, _, _)| *d);
    let f_bytes = packed_as_flat_bytes(f);
    let sc1_out = prove_masked_sc1_ext(
        desc,
        &rho_w,
        f_bytes,
        ell_v,
        &sc1_mask,
        sc1_delta_link,
        &mut tr,
        threads,
    );
    peak_table_bytes = peak_table_bytes.max(sc1_out.peak_table_bytes);
    let sc1_s = sc1_t0.elapsed().as_secs_f64();
    debug_assert_eq!(sc1_out.q_t_eval, desc.eval_q_t_fq4(&rho_w, &sc1_out.sigma, threads));

    // Phase 4a: Camera-side Stage-1 bridge partial evals & blinded commitment v_w (y_v omitted).
    let s1v_t0 = Instant::now();
    let (_bout_v, w_evals_v) =
        e2e::stage1_bridge_w_evals_par(&sc1_out.sigma, f, pv.m, pv.r, threads);
    let vw_t0 = Instant::now();
    let w_hat_v = decompose_w_evals_balanced(&w_evals_v).ok_or(ProveError::RootCompleteness)?;
    let tb_vw = Instant::now();
    let mut r_vw = zk::sample_crt_blinding_i16(rng, zc.blind_bits_vw, layout.m_vw_blind);
    zk_root_blind_sample_s += tb_vw.elapsed().as_secs_f64();
    let mut v_w =
        commit_i16_256_ntt_par(&zc.seed_dw_256, profile.root_cfg.kappa_dw, &w_hat_v, threads);
    let v_w_blind =
        commit_i16_256_ntt_par(&zc.seed_dw_blind_256, profile.root_cfg.kappa_dw, &r_vw, threads);
    for (dst, b) in v_w.iter_mut().zip(v_w_blind.iter()) {
        *dst = dst.add(b);
    }
    let zk_root_v_w_s = vw_t0.elapsed().as_secs_f64();
    let mut stage1_v_s = s1v_t0.elapsed().as_secs_f64();

    // Phase 4b (D_div > 1): Remainder-side Stage-1 bridge partial evals & blinded v_rem (y_rem omitted).
    let mut stage1_rem_s = 0.0f64;
    let mut rem_stage1 = if let (
        Some((pr, rc, zrc, rl, rem_wit, _, u_rem, t_rem, r_brem)),
        Some((sc2_out, nu_schnorr, nu_claim)),
    ) = (rem_commit_state, sc2_state)
    {
        let s1r_t0 = Instant::now();
        let w_evals_rem = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) if e2e::bridge_direct_enabled() => {
                e2e::compute_four_chunk_inner_products_col_masks_direct_par(
                    &sc2_out.sigma, col_masks, pr.m, pr.r, threads,
                )
            }
            _ => {
                let (_bout_rem, bins_rem) = build_compact_planes_eval_vectors_fq4_par(
                    &sc2_out.sigma,
                    nu_claim.eta_fold,
                    pr.m,
                    profile.r_plane,
                    l_planes,
                    threads,
                );
                match &rem_wit {
                    RemWitness::PackedColMasks(col_masks) => {
                        e2e::compute_four_chunk_inner_products_col_masks_par(
                            col_masks, pr.m, pr.r, &bins_rem, threads,
                        )
                    }
                    RemWitness::ExplicitBytes(b_rem, true) => {
                        e2e::compute_four_chunk_inner_products_bits_par(
                            b_rem, pr.m, pr.r, &bins_rem, threads,
                        )
                    }
                    RemWitness::ExplicitBytes(b_rem, false) => {
                        e2e::compute_four_chunk_inner_products_par(
                            b_rem, pr.m, pr.r, &bins_rem, threads,
                        )
                    }
                }
            }
        };
        let w_hat_rem =
            decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
        let tb_vrem = Instant::now();
        let r_vrem = zk::sample_crt_blinding_i16(rng, zrc.blind_bits_vrem, rl.m_vrem_blind);
        zk_root_blind_sample_s += tb_vrem.elapsed().as_secs_f64();
        let mut v_rem =
            commit_i16_256_ntt_par(&zrc.seed_drem_256, rc.kappa_drem, &w_hat_rem, threads);
        let v_rem_blind =
            commit_i16_256_ntt_par(&zrc.seed_drem_blind_256, rc.kappa_drem, &r_vrem, threads);
        for (dst, b) in v_rem.iter_mut().zip(v_rem_blind.iter()) {
            *dst = dst.add(b);
        }
        stage1_rem_s += s1r_t0.elapsed().as_secs_f64();
        Some((
            pr,
            rc,
            rem_wit,
            u_rem,
            t_rem,
            r_brem,
            sc2_out,
            nu_schnorr,
            nu_claim,
            w_hat_rem,
            r_vrem,
            v_rem,
        ))
    } else {
        None
    };

    // Phase 5: Absorb v_w and [v_rem], squeeze Stage-1 challenges c_v and [c_rem], fold z_v and [z_rem].
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w", &v_w);
    if let Some((_, _, _, _, _, _, _, _, _, _, _, ref v_rem)) = rem_stage1 {
        absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-rem", v_rem);
    }
    let c_v = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_v", pv.r);
    let c_rem_opt = rem_stage1
        .as_ref()
        .map(|(pr, ..)| squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_rem", pr.r));

    let zv_t0 = Instant::now();
    let z_v = fold_stage1_z_par(f, pv.m, pv.r, &c_v, threads);
    stage1_v_s += zv_t0.elapsed().as_secs_f64();

    let z_rem_opt = if let (Some((pr, _, ref rem_wit, ..)), Some(ref c_rem)) =
        (&rem_stage1, &c_rem_opt)
    {
        let zr_t0 = Instant::now();
        let z_rem = match rem_wit {
            RemWitness::PackedColMasks(col_masks) => greyhound::fold_bits_col_masks_par(
                col_masks, pr.m, pr.r, c_rem, false, true, threads,
            ),
            RemWitness::ExplicitBytes(b_rem, all_binary) => {
                fold_stage1_z_bits_ct_par(b_rem, pr.m, pr.r, c_rem, *all_binary, threads)
            }
        };
        stage1_rem_s += zr_t0.elapsed().as_secs_f64();
        Some(z_rem)
    } else {
        None
    };

    // Phase 6: Assemble root witness Y_0 (with trailing x_slack^(0)) and compile R_0^ZK.
    let root_t0 = Instant::now();
    let t_v_c = center_u8_digits(t_v).ok_or(ProveError::RootCompleteness)?;
    let (z_v0, z_v1) = split_z_vec(&z_v, profile.root_cfg.split_base_v)
        .ok_or(ProveError::RootCompleteness)?;

    let mut y0 = Vec::with_capacity(layout.num_vars);
    y0.extend_from_slice(&t_v_c);
    y0.extend_from_slice(&w_hat_v);
    y0.extend_from_slice(&z_v0);
    y0.extend_from_slice(&z_v1);
    y0.extend_from_slice(r_cam);
    y0.extend_from_slice(&r_vw);
    zk::zeroize_i16_polys(&mut r_vw);

    if let (
        Some((_, rc, _, _, ref t_rem, ref mut r_brem, _, _, _, ref w_hat_rem, ref mut r_vrem, _)),
        Some(ref z_rem),
    ) = (&mut rem_stage1, &z_rem_opt)
    {
        let t_rem_c = center_u8_digits(t_rem).ok_or(ProveError::RootCompleteness)?;
        let (z_rem0, z_rem1) =
            split_z_vec(z_rem, rc.split_base).ok_or(ProveError::RootCompleteness)?;
        y0.extend_from_slice(&t_rem_c);
        y0.extend_from_slice(w_hat_rem);
        y0.extend_from_slice(&z_rem0);
        y0.extend_from_slice(&z_rem1);
        y0.extend_from_slice(r_brem);
        y0.extend_from_slice(r_vrem);
        zk::zeroize_i16_polys(r_brem);
        zk::zeroize_i16_polys(r_vrem);
    }

    y0.extend_from_slice(&m_alg_hat);
    y0.extend_from_slice(&r_alg);
    zk::zeroize_i16_polys(&mut r_alg);
    debug_assert_eq!(y0.len(), layout.x_slack_off);
    let x_slack_0 = build_norm_slack_ring_i16(&y0, profile.root_cfg.beta_0)
        .ok_or(ProveError::RootCompleteness)?;
    y0.push(x_slack_0);
    debug_assert_eq!(y0.len(), layout.num_vars);

    let rem_rel_inputs = match (&rem_stage1, &c_rem_opt) {
        (
            Some((pr, _, _, ref u_rem, _, _, ref sc2_out, _, ref nu_claim, _, _, ref v_rem)),
            Some(ref c_rem),
        ) => Some(ZkRemRelationInputs {
            params_rem: pr,
            r_plane: profile.r_plane,
            l_planes,
            u_rem: u_rem.as_slice(),
            v_rem: v_rem.as_slice(),
            sigma_rem: sc2_out.sigma.as_slice(),
            rho_sc2: sc2_out.rho,
            nu_claim,
            c_rem: c_rem.as_slice(),
        }),
        (None, None) => None,
        _ => unreachable!(),
    };

    let (rel0, incoming_norm0) = compile_root_relation_edit_zk_inner(
        &profile.camera,
        &profile.root_cfg,
        u_v,
        &u_alg,
        &v_w,
        &sc1_out.sigma,
        sc1_out.q_t_eval,
        sc1_out.rho,
        sc1_out.e_final,
        &c_v,
        rem_rel_inputs.as_ref(),
        None,
        None,
        None,
        None,
        threads,
    );
    debug_assert!(rel0.check_witness(&y0), "honest ZK edit root witness must satisfy R_0^ZK");
    let zk_root_compile_s = root_t0.elapsed().as_secs_f64();
    root_build_s += zk_root_compile_s;

    // Release large remainder buffers before entering recursive folds.
    let rem_header = rem_stage1.map(
        |(_, _, _, u_rem, _, _, sc2_out, nu_schnorr, _, _, _, v_rem)| ZkRemRootHeader {
            u_rem,
            sc2: sc2_out.proof,
            nu_schnorr,
            v_rem,
        },
    );

    // Phase 7: Chained 6 HVZK folds + Level-7 amortized ZK terminal under PreAbsorbedRelation.
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let root_token = PreAbsorbedRelation::new(stmt_digest, 1);

    let mut stage2 = try_prove_folds_zk_derived_with_threads(
        &profile.schedule,
        &rel0,
        y0,
        &incoming_norm0,
        norm_opening0,
        &mut tr,
        rng,
        root_token,
        threads,
    )
    .map_err(|err| match err {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    stage2.final_y.zeroize();
    let total_s = total_t0.elapsed().as_secs_f64();

    let proof = CompressedEditProof::from_zk(ZkCompressedEditProof {
        header: ZkEditRootHeader { u_alg, sc1: sc1_out.proof, v_w, rem: rem_header },
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    });
    let timings = CompressedEditProveTimings {
        apply_s,
        rem_pack_s,
        rem_inner_s,
        rem_outer_s,
        sc2_s,
        sc1_s,
        stage1_v_s,
        stage1_rem_s,
        root_build_s,
        folds_s: stage2.per_level_s,
        fold_steps: Vec::new(),
        terminal_s: stage2.terminal_s,
        total_s,
        peak_table_bytes,
        zk_jl_tries: stage2.jl_tries,
        zk_terminal_jl_tries: stage2.terminal_jl_tries,
        zk_terminal_rej1_tries: stage2.terminal_rej1_tries,
        zk_root_u_alg_s,
        zk_root_v_w_s,
        zk_root_blind_sample_s,
        zk_root_compile_s,
        zk_fold_steps: stage2.fold_steps,
        zk_terminal_timings: stage2.terminal_timings,
    };
    Ok((proof, timings))
}

#[allow(clippy::too_many_arguments)]
fn prove_edit_compressed_from_witness_inner(
    cam_msg_digest: &[u8; 32],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    desc: &EditDesc,
    w_pub: &[u8],
    rem_vals: Vec<u64>,
    custom_planes: Option<Vec<Vec<u8>>>,
    threads: usize,
    apply_s: f64,
    total_t0: Instant,
) -> Result<(CompressedEditProof, CompressedEditProveTimings), ProveError> {
    let threads = threads.max(1);
    let pv = profile.params_v();
    let (ell_v, ell_w) = validate_compressed_edit_geometry(
        pv,
        profile.params_rem.as_ref(),
        profile.r_plane,
        profile.l_planes,
        desc,
    )
    .ok_or(ProveError::InvalidInput("invalid EditProfile or edit geometry"))?;
    if f.len() != pv.m * pv.r
        || u_v.len() != pv.kappa2
        || t_v.len() != pv.r
        || t_v.iter().any(|ti| ti.len() != pv.kappa)
    {
        return Err(ProveError::InvalidInput(
            "packed image or camera commitment dimension mismatch",
        ));
    }

    let m_w = desc
        .output_len()
        .ok_or(ProveError::InvalidInput("edit output length overflow"))?;
    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    enum Sc2Planes {
        Packed(Vec<Vec<u64>>),
        Custom(Vec<Vec<u8>>),
    }

    enum RemWitness {
        PackedColMasks(Vec<u64>),
        ExplicitBytes(Vec<[u8; D]>, bool),
    }

    // Phase 1: Pack & commit compact remainder bit-planes (when divisor > 1) BEFORE sum-check.
    let mut rem_pack_s = 0.0f64;
    let mut rem_inner_s = 0.0f64;
    let mut rem_outer_s = 0.0f64;
    let mut rem_commit_state = if divisor > 1 {
        let pr = profile
            .params_rem
            .as_ref()
            .ok_or(ProveError::InvalidInput("missing params_rem for remainder edit"))?;
        let rc = profile
            .root_cfg
            .rem
            .ok_or(ProveError::InvalidInput("missing root_cfg.rem for remainder edit"))?;
        let pk_t0 = Instant::now();
        let (rem_wit, sc2_planes) = if let Some(planes) = custom_planes {
            let all_bin = planes.iter().all(|pl| pl.iter().all(|&b| b <= 1));
            let b_rem = pack_compact_planes_from_bits(&planes, pr.m, profile.r_plane);
            drop(rem_vals);
            (RemWitness::ExplicitBytes(b_rem, all_bin), Sc2Planes::Custom(planes))
        } else {
            let (packed_u64, actual_r_plane) =
                pack_compact_bit_planes_u64_par(&rem_vals, divisor, pr.m, threads);
            if actual_r_plane > profile.r_plane {
                return Err(ProveError::InvalidInput(
                    "remainder plane chunks exceed profile r_plane",
                ));
            }
            drop(rem_vals);
            let col_masks =
                build_col_masks_from_packed_planes(&packed_u64, pr.m, profile.r_plane, threads);
            (RemWitness::PackedColMasks(col_masks), Sc2Planes::Packed(packed_u64))
        };
        rem_pack_s = pk_t0.elapsed().as_secs_f64();

        let (u_rem, t_rem) = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) => {
                let (u, t, in_s, out_s) =
                    greyhound::commit_bits_col_masks_ntt_with_timings(pr, col_masks, threads);
                rem_inner_s = in_s;
                rem_outer_s = out_s;
                (u, t)
            }
            RemWitness::ExplicitBytes(b_rem, true) => {
                let (u, t, in_s, out_s) =
                    greyhound::commit_bits_ntt_with_timings(pr, b_rem, threads);
                rem_inner_s = in_s;
                rem_outer_s = out_s;
                (u, t)
            }
            RemWitness::ExplicitBytes(b_rem, false) => {
                let ct0 = Instant::now();
                let use_crt2 = if cfg!(target_arch = "aarch64") {
                    greyhound::a64_commit_kernel_on(greyhound::A64_K_BYTE_PANEL)
                } else {
                    true
                };
                let (u, t) = if !use_crt2 {
                    greyhound::commit_ntt_with_threads(pr, b_rem, threads)
                } else {
                    greyhound::commit_u8_crt2_ntt(pr, b_rem, threads)
                };
                rem_inner_s = ct0.elapsed().as_secs_f64();
                rem_outer_s = 0.0;
                (u, t)
            }
        };
        Some((pr, rc, rem_wit, Some(sc2_planes), u_rem, t_rem))
    } else {
        drop(rem_vals);
        None
    };

    // Phase 2: Initialize transcript rooted in cam_msg_digest, camera_pk, camera_sig and bind u_rem before rho_w.
    let mut tr = init_compressed_edit_transcript(
        cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        desc,
        w_pub,
        ell_v,
        ell_w,
        threads,
    );
    if let Some((_, _, _, _, ref u_rem, _)) = rem_commit_state {
        absorb_rq_slice_labeled(&mut tr, b"stage1-u-rem", u_rem);
    }

    // Phase 3a: Zero-check point rho_w and optional cubic fused range sum-check SC2.
    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let mut sc2_s = 0.0f64;
    let mut peak_table_bytes = 0usize;
    let sc2_out = if let Some((_, _, _, ref mut sc2_planes_opt, _, _)) = rem_commit_state {
        let sc2_t0 = Instant::now();
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let sc2_planes = sc2_planes_opt.take().unwrap();
        let (sc2_proof, sigma_rem, nu_bits, sc2_peak) = match &sc2_planes {
            Sc2Planes::Packed(packed) => prove_fused_range_cubic_packed_ext(
                packed, m_w, ell_w, &weights, &rho_w, &tau_w, gamma, beta_bit, &mut tr, threads,
            ),
            Sc2Planes::Custom(compact) => prove_fused_range_cubic_ext(
                compact, m_w, ell_w, &weights, &rho_w, &tau_w, gamma, beta_bit, &mut tr, threads,
            ),
        };
        drop(sc2_planes);
        peak_table_bytes = peak_table_bytes.max(sc2_peak);

        for &nu in &nu_bits {
            tr.absorb_ext(nu);
        }
        let eta_fold = tr.challenge_fq4(b"eta_fold");
        sc2_s = sc2_t0.elapsed().as_secs_f64();
        Some((sc2_proof, sigma_rem, nu_bits, eta_fold))
    } else {
        None
    };

    // Phase 3b: Degree-2 edit-projection sum-check SC1 over F_{q^4}.
    let sc1_t0 = Instant::now();
    let f_bytes = packed_as_flat_bytes(f);
    let (sc1_proof, sigma_v, _sc1_evals, sc1_peak) =
        prove_edit_sc1_single_ext(desc, &rho_w, f_bytes, ell_v, &mut tr, threads);
    peak_table_bytes = peak_table_bytes.max(sc1_peak);
    let sc1_s = sc1_t0.elapsed().as_secs_f64();

    // Phase 4a: Camera-side Stage-1 bridge partial evals, commitment v_w, y_v.
    let s1v_t0 = Instant::now();
    let (bout_v, w_evals_v) = e2e::stage1_bridge_w_evals_par(&sigma_v, f, pv.m, pv.r, threads);
    let y_v = combine_outer_w_evals(&bout_v, &w_evals_v);
    let w_hat_v = decompose_w_evals_balanced(&w_evals_v).ok_or(ProveError::RootCompleteness)?;
    let v_w = commit_w_hat_par(profile.root_cfg.seed_dw, profile.root_cfg.kappa_dw, &w_hat_v, threads);
    let mut stage1_v_s = s1v_t0.elapsed().as_secs_f64();

    // Phase 4b: Remainder-side Stage-1 bridge partial evals, commitment v_rem, y_rem.
    let mut stage1_rem_s = 0.0f64;
    let rem_stage1 = if let (
        Some((pr, rc, rem_wit, _, u_rem, t_rem)),
        Some((sc2_proof, sigma_rem, nu_bits, eta_fold)),
    ) = (rem_commit_state, sc2_out)
    {
        let s1r_t0 = Instant::now();
        let (bout_rem, w_evals_rem) = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) if e2e::bridge_direct_enabled() => (
                compact_planes_bout_fq4(&sigma_rem, eta_fold, pr.m, profile.r_plane, l_planes),
                e2e::compute_four_chunk_inner_products_col_masks_direct_par(
                    &sigma_rem, col_masks, pr.m, pr.r, threads,
                ),
            ),
            _ => {
                let (bout_rem, bins_rem) = build_compact_planes_eval_vectors_fq4_par(
                    &sigma_rem,
                    eta_fold,
                    pr.m,
                    profile.r_plane,
                    l_planes,
                    threads,
                );
                let w = match &rem_wit {
                    RemWitness::PackedColMasks(col_masks) => {
                        e2e::compute_four_chunk_inner_products_col_masks_par(
                            col_masks, pr.m, pr.r, &bins_rem, threads,
                        )
                    }
                    RemWitness::ExplicitBytes(b_rem, true) => {
                        e2e::compute_four_chunk_inner_products_bits_par(
                            b_rem, pr.m, pr.r, &bins_rem, threads,
                        )
                    }
                    RemWitness::ExplicitBytes(b_rem, false) => {
                        e2e::compute_four_chunk_inner_products_par(
                            b_rem, pr.m, pr.r, &bins_rem, threads,
                        )
                    }
                };
                (bout_rem, w)
            }
        };
        let y_rem = combine_outer_w_evals(&bout_rem, &w_evals_rem);
        let w_hat_rem =
            decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
        let v_rem = commit_w_hat_par(rc.seed_drem, rc.kappa_drem, &w_hat_rem, threads);
        stage1_rem_s += s1r_t0.elapsed().as_secs_f64();
        Some((
            pr,
            rc,
            rem_wit,
            u_rem,
            t_rem,
            sc2_proof,
            sigma_rem,
            nu_bits,
            eta_fold,
            w_evals_rem,
            v_rem,
            y_rem,
        ))
    } else {
        None
    };

    // Phase 5: Absorb Stage-1 commitments in causal order, then squeeze c_v and optional c_rem.
    absorb_rq_slice_labeled(&mut tr, b"stage1-v-w", &v_w);
    absorb_rq_slice_labeled(&mut tr, b"stage1-y-v", &y_v.c);
    if let Some((_, _, _, _, _, _, _, _, _, _, ref v_rem, ref y_rem)) = rem_stage1 {
        absorb_rq_slice_labeled(&mut tr, b"stage1-v-rem", v_rem);
        absorb_rq_slice_labeled(&mut tr, b"stage1-y-rem", &y_rem.c);
    }

    let c_v = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_v", pv.r);
    let c_rem_opt = rem_stage1
        .as_ref()
        .map(|(pr, ..)| squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_rem", pr.r));

    // Fold Stage-1 responses z_v (centered -128) and optional z_rem (literal {0, 1}).
    let zv_t0 = Instant::now();
    let z_v = fold_stage1_z_par(f, pv.m, pv.r, &c_v, threads);
    stage1_v_s += zv_t0.elapsed().as_secs_f64();

    let z_rem_opt = if let (Some((pr, _, ref rem_wit, ..)), Some(ref c_rem)) =
        (&rem_stage1, &c_rem_opt)
    {
        let zr_t0 = Instant::now();
        let z_rem = match rem_wit {
            RemWitness::PackedColMasks(col_masks) => greyhound::fold_bits_col_masks_par(
                col_masks, pr.m, pr.r, c_rem, false, false, threads,
            ),
            RemWitness::ExplicitBytes(b_rem, all_binary) => {
                fold_stage1_z_bits_par(b_rem, pr.m, pr.r, c_rem, *all_binary, threads)
            }
        };
        stage1_rem_s += zr_t0.elapsed().as_secs_f64();
        Some(z_rem)
    } else {
        None
    };

    // Phase 6: Assemble root witness Y_0 and compile structured root relation R_0.
    let root_t0 = Instant::now();
    let witness = match (&rem_stage1, &z_rem_opt) {
        (Some((_, rc, _, _, ref t_rem, _, _, _, _, ref w_evals_rem, _, _)), Some(ref z_rem)) => {
            build_root_witness_edit(
                t_v,
                &w_evals_v,
                &z_v,
                profile.root_cfg.split_base_v,
                Some((t_rem.as_slice(), w_evals_rem, z_rem.as_slice(), rc.split_base)),
            )
            .ok_or(ProveError::RootCompleteness)?
        }
        (None, None) => {
            build_root_witness_edit(t_v, &w_evals_v, &z_v, profile.root_cfg.split_base_v, None)
                .ok_or(ProveError::RootCompleteness)?
        }
        _ => unreachable!(),
    };

    let rem_rel_inputs = match (&rem_stage1, &c_rem_opt) {
        (
            Some((pr, _, _, ref u_rem, _, _, ref sigma_rem, _, eta_fold, _, ref v_rem, ref y_rem)),
            Some(ref c_rem),
        ) => Some(RemRelationInputs {
            params_rem: pr,
            r_plane: profile.r_plane,
            l_planes,
            u_rem: u_rem.as_slice(),
            v_rem: v_rem.as_slice(),
            y_rem,
            sigma_rem: sigma_rem.as_slice(),
            eta_fold: *eta_fold,
            c_rem: c_rem.as_slice(),
        }),
        (None, None) => None,
        _ => unreachable!(),
    };

    let rel0 = compile_root_relation_edit_with_threads(
        pv,
        &profile.root_cfg,
        u_v,
        &v_w,
        &y_v,
        &sigma_v,
        &c_v,
        rem_rel_inputs.as_ref(),
        threads,
    );
    let root_build_s = root_t0.elapsed().as_secs_f64();

    // Release large intermediate remainder buffers before entering recursive folds.
    let rem_header = rem_stage1.map(
        |(_, _, _, u_rem, _, sc2, _, nu_bits, _, _, v_rem, y_rem)| RemRootHeader {
            u_rem,
            sc2,
            nu_bits,
            v_rem,
            y_rem,
        },
    );

    // Phase 7 & 8: Chained non-terminal folds + terminal under PreAbsorbedRelation.
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let root_token = PreAbsorbedRelation::new(stmt_digest, 1);

    let (folds, final_rel, final_y, fold_steps, term_token) =
        try_prove_folds_derived_with_detailed_timings(
            &profile.schedule,
            &rel0,
            witness.y0,
            &mut tr,
            root_token,
            threads,
        )
        .map_err(|level| ProveError::FoldCompleteness { level })?;
    let folds_s: Vec<f64> = fold_steps.iter().map(|s| s.total_s).collect();

    let term_t0 = Instant::now();
    let terminal = try_prove_terminal_derived_with_threads(
        &final_rel,
        &final_y,
        &profile.schedule.terminal,
        &mut tr,
        term_token,
        threads,
    )
    .ok_or(ProveError::TerminalCompleteness)?;
    let terminal_s = term_t0.elapsed().as_secs_f64();
    let total_s = total_t0.elapsed().as_secs_f64();

    let header = EditRootHeader { sc1: sc1_proof, v_w, y_v, rem: rem_header };
    Ok((
        CompressedEditProof { header, folds, terminal, zk: None },
        CompressedEditProveTimings {
            apply_s,
            rem_pack_s,
            rem_inner_s,
            rem_outer_s,
            sc2_s,
            sc1_s,
            stage1_v_s,
            stage1_rem_s,
            root_build_s,
            folds_s,
            fold_steps,
            terminal_s,
            total_s,
            peak_table_bytes,
            zk_jl_tries: Vec::new(),
            zk_terminal_jl_tries: 0,
            zk_terminal_rej1_tries: (0, 0),
            zk_root_u_alg_s: 0.0,
            zk_root_v_w_s: 0.0,
            zk_root_blind_sample_s: 0.0,
            zk_root_compile_s: 0.0,
            zk_fold_steps: Vec::new(),
            zk_terminal_timings: ZkTerminalProveTimings::default(),
        },
    ))
}

/// Complete compressed edit prover locked to `profile`, dispatching on `profile.is_zk()` with an
/// explicit optional 64-byte camera blinding seed (`Some` iff `profile.is_zk()`), authenticated
/// camera verification key and signature bound into the Fiat--Shamir transcript, custom RNG
/// (used only in ZK mode), explicit thread count, and timing breakdown.
///
/// # Errors
///
/// Returns [`ProveError::InvalidInput`] if `profile`, `desc`, witness dimensions, or `cam_blind_seed`
/// presence is invalid, or [`ProveError::RootCompleteness`] / [`ProveError::FoldCompleteness`] /
/// [`ProveError::TerminalCompleteness`] in the rare event that deterministic non-ZK proving hits
/// its `<= 2^-44` completeness tail or ZK rejection-sampling retries exhaust their cap.
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_with_blinding_rng_and_timings<R: ZkRng>(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    rng: &mut R,
    threads: usize,
) -> Result<(Vec<u8>, CompressedEditProof, CompressedEditProveTimings), ProveError> {
    let total_t0 = Instant::now();
    if !profile.validate(desc) {
        return Err(ProveError::InvalidInput(
            "invalid EditProfile or unsupported edit geometry",
        ));
    }
    let threads = threads.max(1);
    let n_v = desc
        .input_len()
        .ok_or(ProveError::InvalidInput("edit input length overflow"))?;
    if f.len().saturating_mul(D) < n_v {
        return Err(ProveError::InvalidInput(
            "packed image capacity smaller than input image",
        ));
    }

    let ap_t0 = Instant::now();
    let v_slice = &packed_as_flat_bytes(f)[..n_v];
    let (w_pub, rem_vals) = desc.apply_with_threads(v_slice, threads);
    let apply_s = ap_t0.elapsed().as_secs_f64();

    let cam_msg_digest = CameraSignedMsg::digest_from_edit_parts(&profile.camera, desc, u_v)
        .ok_or(ProveError::InvalidInput(
            "edit geometry exceeds CameraSignedMsg integer bounds",
        ))?;

    if profile.is_zk() {
        let blind_seed = cam_blind_seed.ok_or(ProveError::InvalidInput(
            "ZK EditProfile requires the camera's 64-byte cam_blind_seed",
        ))?;
        let mut r_cam = zk::sample_cam_blinding(blind_seed, profile.camera.blind_cols());
        let res = prove_edit_compressed_zk_inner(
            &cam_msg_digest,
            camera_pk,
            camera_sig,
            profile,
            f,
            u_v,
            t_v,
            &r_cam,
            desc,
            &w_pub,
            rem_vals,
            None,
            rng,
            threads,
            apply_s,
            total_t0,
        );
        zk::zeroize_i16_polys(&mut r_cam);
        let (proof, timings) = res?;
        return Ok((w_pub, proof, timings));
    }

    if cam_blind_seed.is_some() {
        return Err(ProveError::InvalidInput(
            "non-ZK EditProfile does not accept a camera blinding seed",
        ));
    }
    let (proof, timings) = prove_edit_compressed_from_witness_inner(
        &cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        f,
        u_v,
        t_v,
        desc,
        &w_pub,
        rem_vals,
        None,
        threads,
        apply_s,
        total_t0,
    )?;
    Ok((w_pub, proof, timings))
}

/// Complete compressed edit prover locked to `profile`, dispatching on `profile.is_zk()` with an
/// explicit optional 64-byte camera blinding seed (`Some` iff `profile.is_zk()`), camera
/// verification key and signature, fresh 64-byte OS-seeded hedged SHAKE256 randomness for ZK,
/// explicit thread count, and timings.
///
/// # Errors
///
/// Returns [`ProveError`] if caller inputs violate profile preconditions or if proving hits the
/// deterministic non-ZK completeness tail (`<= 2^-44`) or ZK retry cap.
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_with_blinding_timings(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    threads: usize,
) -> Result<(Vec<u8>, CompressedEditProof, CompressedEditProveTimings), ProveError> {
    let mut rng = OsRng;
    prove_edit_compressed_with_blinding_rng_and_timings(
        profile,
        f,
        u_v,
        t_v,
        cam_blind_seed,
        camera_pk,
        camera_sig,
        desc,
        &mut rng,
        threads,
    )
}

/// Complete compressed edit prover locked to `profile`, dispatching on `profile.is_zk()` with an
/// explicit optional 64-byte camera blinding seed, camera verification key and signature, and
/// default thread count.
///
/// # Errors
///
/// Returns [`ProveError`] if caller inputs violate profile preconditions or if proving hits the
/// deterministic non-ZK completeness tail (`<= 2^-44`) or ZK retry cap.
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_with_blinding(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
) -> Result<(Vec<u8>, CompressedEditProof), ProveError> {
    let (w_pub, proof, _) = prove_edit_compressed_with_blinding_timings(
        profile,
        f,
        u_v,
        t_v,
        cam_blind_seed,
        camera_pk,
        camera_sig,
        desc,
        default_threads(),
    )?;
    Ok((w_pub, proof))
}

/// Zero-knowledge compressed edit prover with caller-supplied 64-byte `cam_blind_seed`, camera
/// verification key and signature, RNG, and threads.
///
/// # Errors
///
/// Returns [`ProveError`] if `profile.is_zk()` is `false`, inputs are invalid, or local `Rej_0` /
/// `Rej_1` rejection-sampling retries exhaust their cap.
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_zk_with_rng_and_timings<R: ZkRng>(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    rng: &mut R,
    threads: usize,
) -> Result<(Vec<u8>, CompressedEditProof, CompressedEditProveTimings), ProveError> {
    if !profile.is_zk() {
        return Err(ProveError::InvalidInput(
            "prove_edit_compressed_zk requires profile.is_zk() == true",
        ));
    }
    prove_edit_compressed_with_blinding_rng_and_timings(
        profile,
        f,
        u_v,
        t_v,
        Some(cam_blind_seed),
        camera_pk,
        camera_sig,
        desc,
        rng,
        threads,
    )
}

/// Zero-knowledge compressed edit prover using fresh 64-byte OS-seeded SHAKE256 randomness and
/// explicit threads.
///
/// # Errors
///
/// Returns [`ProveError`] if `profile.is_zk()` is `false`, inputs are invalid, or local `Rej_0` /
/// `Rej_1` rejection-sampling retries exhaust their cap.
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_zk_with_timings(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    threads: usize,
) -> Result<(Vec<u8>, CompressedEditProof, CompressedEditProveTimings), ProveError> {
    if !profile.is_zk() {
        return Err(ProveError::InvalidInput(
            "prove_edit_compressed_zk requires profile.is_zk() == true",
        ));
    }
    prove_edit_compressed_with_blinding_timings(
        profile,
        f,
        u_v,
        t_v,
        Some(cam_blind_seed),
        camera_pk,
        camera_sig,
        desc,
        threads,
    )
}

/// Zero-knowledge compressed edit prover using fresh 64-byte OS-seeded SHAKE256 randomness and
/// default threads.
///
/// # Errors
///
/// Returns [`ProveError`] if `profile.is_zk()` is `false`, inputs are invalid, or local `Rej_0` /
/// `Rej_1` rejection-sampling retries exhaust their cap.
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_zk(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
) -> Result<(Vec<u8>, CompressedEditProof), ProveError> {
    let (w_pub, proof, _) = prove_edit_compressed_zk_with_timings(
        profile,
        f,
        u_v,
        t_v,
        cam_blind_seed,
        camera_pk,
        camera_sig,
        desc,
        default_threads(),
    )?;
    Ok((w_pub, proof))
}

/// Complete non-ZK compressed edit prover locked to `profile` with explicit thread count and
/// timings, supporting `Crop`, `Grayscale`, `BoxBlur`, `Resize`, `Downscale2x`, `Redact`, and
/// `CropRedact`.
///
/// For `profile.is_zk() == true`, use [`prove_edit_compressed_with_blinding_timings`] or
/// [`prove_edit_compressed_zk_with_timings`] to supply the camera's secret 64-byte `cam_blind_seed`.
///
/// # Errors
///
/// Because the non-ZK prover is deterministic (no prover randomness or salt), statements falling
/// in the rare (`<= 2^-44`) statistical tail of Stage-1 response splitting, JL projection nonces,
/// or folded/terminal Euclidean and infinity norm caps cannot be proven and return
/// [`ProveError::RootCompleteness`], [`ProveError::FoldCompleteness`], or
/// [`ProveError::TerminalCompleteness`] instead of panicking. Invalid caller inputs return
/// [`ProveError::InvalidInput`].
#[allow(clippy::too_many_arguments)]
pub fn prove_edit_compressed_with_timings(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    threads: usize,
) -> Result<(Vec<u8>, CompressedEditProof, CompressedEditProveTimings), ProveError> {
    prove_edit_compressed_with_blinding_timings(
        profile,
        f,
        u_v,
        t_v,
        None,
        camera_pk,
        camera_sig,
        desc,
        threads,
    )
}

/// Complete non-ZK compressed edit prover locked to `profile` using the default thread count.
///
/// # Errors
///
/// Returns [`ProveError`] if caller inputs are invalid or if deterministic non-ZK proving lands
/// in its `<= 2^-44` completeness tail (`RootCompleteness`, `FoldCompleteness`, or
/// `TerminalCompleteness`) rather than panicking.
pub fn prove_edit_compressed(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
) -> Result<(Vec<u8>, CompressedEditProof), ProveError> {
    let (w_pub, proof, _) = prove_edit_compressed_with_timings(
        profile,
        f,
        u_v,
        t_v,
        camera_pk,
        camera_sig,
        desc,
        default_threads(),
    )?;
    Ok((w_pub, proof))
}

/// Test-only compressed prover entry point permitting custom forged `(w_pub, planes)` for
/// out-of-range remainder forgery tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_edit_compressed_from_witness_for_test(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    rem_vals: Vec<u64>,
    custom_planes: Option<Vec<Vec<u8>>>,
    threads: usize,
) -> CompressedEditProof {
    let cam_msg_digest = CameraSignedMsg::digest_from_edit_parts(&profile.camera, desc, u_v)
        .expect("edit geometry exceeds CameraSignedMsg integer bounds");
    prove_edit_compressed_from_witness_inner(
        &cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        f,
        u_v,
        t_v,
        desc,
        w_pub,
        rem_vals,
        custom_planes,
        threads,
        0.0,
        Instant::now(),
    )
    .expect("test compressed prover witness failed")
    .0
}

/// Test-only ZK compressed prover entry point permitting custom forged `(w_pub, planes)` for
/// out-of-range remainder and tampered-output forgery tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_edit_compressed_zk_from_witness_for_test<R: ZkRng>(
    profile: &EditProfile,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    rem_vals: Vec<u64>,
    custom_planes: Option<Vec<Vec<u8>>>,
    rng: &mut R,
    threads: usize,
) -> CompressedEditProof {
    let total_t0 = Instant::now();
    let cam_msg_digest = CameraSignedMsg::digest_from_edit_parts(&profile.camera, desc, u_v)
        .expect("edit geometry exceeds CameraSignedMsg integer bounds");
    let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, profile.camera.blind_cols());
    let res = prove_edit_compressed_zk_inner(
        &cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        f,
        u_v,
        t_v,
        &r_cam,
        desc,
        w_pub,
        rem_vals,
        custom_planes,
        rng,
        threads,
        0.0,
        total_t0,
    );
    zk::zeroize_i16_polys(&mut r_cam);
    res.expect("test ZK compressed prover witness failed").0
}

/// Default memory cap (`64 MB`) for a [`VerifierKey`] built via [`VerifierKey::new`], chosen so a
/// single precomputed profile key fits comfortably on phones and browsers.
///
/// Full uncompressed NTT expansion of all public matrices in a registered profile ranges from
/// `102 MB` (3 MP crop) to `542 MB` (30 MP box blur). Within this `64 MB` cap, [`VerifierKey`]
/// always precomputes the tiny (~9–12 KB) root centering bias vectors (`128 * B_v * J`,
/// `b_256 - 128 * A_0 * J`, `128 * B_rem * J`), all pre-expanded AES-128 round keys, the entire
/// terminal matrix `A_term` (~1.5 MB), and as many column-major NTT fold/root matrices as fit
/// starting from the deepest fold levels (`L_last .. L_1`) before root matrices.
pub const DEFAULT_VERIFIER_KEY_BUDGET_BYTES: usize = 64_000_000;

/// Reusable profile-dependent verification key built once per [`EditProfile`] and shared across
/// proofs.
///
/// Precomputes everything the verifier needs that depends solely on `EditProfile`:
/// - static registry/digest validation flags (`is_registered`, `is_valid_static`) and root witness
///   length `n_0`;
/// - precomputed public root centering bias vectors (`bias_bv`, `a0_bias_rhs`, `bias_brem`),
///   eliminating 100% of AES-CTR expansion during `compile_root_relation_edit` (~9–12 KB total);
/// - pre-expanded `Aes128Key` round keys for every public matrix seed;
/// - precomputed `RqNtt` entries (row-major `A_term` and column-major fold/root matrices) up to
///   the memory budget (`64 MB` by default), eliminating both AES-CTR expansion and forward NTTs
///   for all cached entries while streaming any uncached tail bit-identically.
#[derive(Clone)]
pub struct VerifierKey {
    profile: EditProfile,
    is_registered: bool,
    is_valid_static: bool,
    n_0: usize,
    bias_bv: Vec<Rq>,
    a0_bias_rhs: Vec<Rq>,
    bias_brem: Option<Vec<Rq>>,
    matrix_cache: PrgMatrixCache,
}

impl VerifierKey {
    /// Build a reusable `VerifierKey` for `profile` under [`DEFAULT_VERIFIER_KEY_BUDGET_BYTES`]
    /// (`64 MB`) using the default thread count.
    pub fn new(profile: &EditProfile) -> Self {
        Self::with_budget_bytes(profile, DEFAULT_VERIFIER_KEY_BUDGET_BYTES, default_threads())
    }

    /// Build a reusable `VerifierKey` for `profile` under [`DEFAULT_VERIFIER_KEY_BUDGET_BYTES`]
    /// (`64 MB`) using up to `threads` worker threads.
    pub fn new_with_threads(profile: &EditProfile, threads: usize) -> Self {
        Self::with_budget_bytes(profile, DEFAULT_VERIFIER_KEY_BUDGET_BYTES, threads)
    }

    /// Build a reusable `VerifierKey` for `profile` capped at `max_bytes` total memory (excluding
    /// tiny fixed metadata/bias vectors when `max_bytes` is smaller than them) using up to
    /// `threads` worker threads.
    ///
    /// Never panics on malformed, unregistered, or overflowing `EditProfile` instances; such keys
    /// record `is_registered == false` and are rejected by [`verify_edit_compressed_with_key`].
    pub fn with_budget_bytes(profile: &EditProfile, max_bytes: usize, threads: usize) -> Self {
        let threads = threads.max(1);
        let camera_registered = profile.camera.is_registered();
        let edit_registered = profile.is_registered();
        let camera_valid = profile.camera.validate();
        let expected_digest = EditProfile::compute_digest(
            profile.id,
            profile.edit_kind,
            profile.camera.id,
            &profile.camera.camera_digest,
            &profile.edit_seed,
            profile.params_rem.as_ref(),
            profile.r_plane,
            profile.l_planes,
            &profile.root_cfg,
            &profile.schedule,
        );
        let digest_valid = profile.edit_digest == expected_digest;

        let pv = profile.params_v();
        let is_zk = profile.is_zk();
        let mut static_ok = camera_valid
            && digest_valid
            && profile.camera.zk == is_zk
            && profile.schedule.zk == is_zk
            && pv.kappa <= MAX_LEVEL_RANK
            && pv.kappa2 <= MAX_LEVEL_RANK
            && profile.root_cfg.kappa_dw > 0
            && profile.root_cfg.kappa_dw <= MAX_LEVEL_RANK
            && (2..=65536).contains(&profile.root_cfg.split_base_v)
            && profile.root_cfg.beta_0 != 0
            && profile.schedule.levels.len() <= MAX_FOLD_LEVELS;

        if is_zk {
            static_ok = static_ok
                && profile.camera.seed_b_blind.is_some()
                && profile.schedule.is_valid_zk();
        } else {
            static_ok = static_ok
                && profile.root_cfg.zk_cfg.is_none()
                && profile.schedule.terminal_mode == TerminalMode::Simultaneous
                && profile.schedule.levels.iter().all(|l| !l.zk && l.is_valid())
                && profile.schedule.terminal.is_valid();
        }

        match (&profile.params_rem, profile.root_cfg.rem) {
            (Some(pr), Some(rc)) => {
                if !pr.m.is_power_of_two()
                    || pr.r == 0
                    || pr.kappa == 0
                    || pr.kappa > MAX_LEVEL_RANK
                    || pr.kappa2 == 0
                    || pr.kappa2 > MAX_LEVEL_RANK
                    || rc.kappa_drem == 0
                    || rc.kappa_drem > MAX_LEVEL_RANK
                    || !(2..=65536).contains(&rc.split_base)
                {
                    static_ok = false;
                }
            }
            (None, None) => {}
            _ => static_ok = false,
        }

        if profile.id != ProfileId::InsecureTestOnly && (!camera_registered || !edit_registered) {
            static_ok = false;
        }

        let zk_root_layout_opt = if static_ok && is_zk {
            ZkEditRootLayout::from_config(
                pv,
                profile.params_rem.as_ref(),
                profile.r_plane,
                profile.l_planes,
                &profile.root_cfg,
            )
        } else {
            None
        };
        let n_0_opt = if static_ok {
            if is_zk {
                zk_root_layout_opt.map(|l| l.num_vars)
            } else {
                checked_edit_root_witness_len(
                    pv.kappa,
                    pv.r,
                    pv.m,
                    profile.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
                )
            }
        } else {
            None
        };
        let zk_fold_layouts_opt = if is_zk {
            n_0_opt.and_then(|n0| {
                let mut cur = n0;
                let mut layouts = Vec::with_capacity(profile.schedule.levels.len());
                for lvl in &profile.schedule.levels {
                    let lay = lvl.zk_layout(cur)?;
                    cur = lay.num_vars;
                    layouts.push(lay);
                }
                Some((layouts, cur))
            })
        } else {
            None
        };
        let n_fin_opt = if is_zk {
            zk_fold_layouts_opt.as_ref().map(|&(_, nf)| nf)
        } else {
            n_0_opt.and_then(|n0| profile.schedule.checked_final_witness_len(n0))
        };
        let zk_term_layout_opt = if is_zk {
            n_fin_opt.and_then(|nf| {
                profile
                    .schedule
                    .zk_terminal
                    .as_ref()
                    .and_then(|zt| zt.checked_layout(nf))
            })
        } else {
            None
        };
        let m_term_opt = if is_zk {
            zk_term_layout_opt.map(|l| l.m_term)
        } else {
            n_fin_opt.and_then(|nf| profile.schedule.terminal.checked_chunk_width(nf))
        };
        let stage2_ok = n_0_opt.is_some_and(|n0| {
            if is_zk {
                profile.root_cfg.zk_cfg.as_ref().is_some_and(|zc| {
                    profile
                        .schedule
                        .checked_zk_expected_stage2_bytes(n0, profile.root_cfg.beta_0, zc.ell_norm_0)
                        .is_some()
                })
            } else {
                profile
                    .schedule
                    .checked_expected_stage2_bytes(n0, profile.root_cfg.beta_0)
                    .is_some()
            }
        });

        let (Some(n_0), Some(m_term)) = (n_0_opt, m_term_opt) else {
            return Self {
                profile: profile.clone(),
                is_registered: false,
                is_valid_static: false,
                n_0: 0,
                bias_bv: Vec::new(),
                a0_bias_rhs: Vec::new(),
                bias_brem: None,
                matrix_cache: PrgMatrixCache::default(),
            };
        };
        if !stage2_ok {
            return Self {
                profile: profile.clone(),
                is_registered: false,
                is_valid_static: false,
                n_0: 0,
                bias_bv: Vec::new(),
                a0_bias_rhs: Vec::new(),
                bias_brem: None,
                matrix_cache: PrgMatrixCache::default(),
            };
        }

        let is_valid_static = true;
        let is_registered = camera_registered && edit_registered && is_valid_static;

        // Collect all public PRG matrix specifications (64-bit camera/non-ZK matrices plus
        // 256-bit-seeded ZK terminal, fold 6..1, and root matrices).
        let v_t_len = BYTE_DIGITS * pv.kappa * pv.r;
        let v_w_len = 4 * BYTE_DIGITS * pv.r;
        let rem_dims = match (&profile.params_rem, profile.root_cfg.rem) {
            (Some(pr), Some(rc)) => {
                let rem_t_len = BYTE_DIGITS * pr.kappa * pr.r;
                let rem_w_len = 4 * BYTE_DIGITS * pr.r;
                Some((pr, rc, rem_t_len, rem_w_len))
            }
            _ => None,
        };

        struct Spec256 {
            seed: [u8; 32],
            domain: MatrixDomain,
            rows: usize,
            total_cols: usize,
            cached_cols: usize,
        }

        let mut term_specs_256: Vec<Spec256> = Vec::new();
        let mut col_specs_256: Vec<Spec256> = Vec::new();
        let mut fold_specs: Vec<(u64, usize, usize)> = Vec::new();

        if is_zk {
            let zt = profile
                .schedule
                .zk_terminal
                .as_ref()
                .expect("validated ZK schedule must define zk_terminal");
            let zt_lay = zk_term_layout_opt.expect("validated ZK terminal layout");
            // 1. Terminal Level 7 row-major matrices: [A_term | E_term], [D_term | E_{D,term}].
            term_specs_256.push(Spec256 {
                seed: zt.seed_a_term_256,
                domain: MatrixDomain::Ntt,
                rows: zt.kappa_term,
                total_cols: zt_lay.m_term,
                cached_cols: 0,
            });
            term_specs_256.push(Spec256 {
                seed: zt.seed_e_term_256,
                domain: MatrixDomain::Ntt,
                rows: zt.kappa_term,
                total_cols: zt_lay.m_bt,
                cached_cols: 0,
            });
            term_specs_256.push(Spec256 {
                seed: zt.seed_d_term_256,
                domain: MatrixDomain::Ntt,
                rows: zt.kappa_mu,
                total_cols: zt_lay.mu_hat_len,
                cached_cols: 0,
            });
            term_specs_256.push(Spec256 {
                seed: zt.seed_e_d_term_256,
                domain: MatrixDomain::Ntt,
                rows: zt.kappa_mu,
                total_cols: zt_lay.m_bmu,
                cached_cols: 0,
            });

            // 2. Fold levels 6..1 (deepest-first): [B_l | B_{l,blind}], [D_l | D_{l,blind}],
            //    [B_{JL,1} | B_{JL,1,blind}], A_l.
            let (zk_fold_layouts, _) = zk_fold_layouts_opt.expect("validated ZK fold layouts");
            for (lvl, lay) in profile
                .schedule
                .levels
                .iter()
                .zip(zk_fold_layouts.iter())
                .rev()
            {
                let lcfg = lvl
                    .zk_config
                    .as_ref()
                    .expect("validated ZK fold level must define zk_config");
                col_specs_256.push(Spec256 {
                    seed: lcfg.seed_b_256,
                    domain: MatrixDomain::Ntt,
                    rows: lvl.kappa_b,
                    total_cols: lay.u1_msg_len,
                    cached_cols: 0,
                });
                col_specs_256.push(Spec256 {
                    seed: lcfg.seed_b_blind_256,
                    domain: MatrixDomain::Ntt,
                    rows: lvl.kappa_b,
                    total_cols: lay.r_b_len,
                    cached_cols: 0,
                });
                col_specs_256.push(Spec256 {
                    seed: lcfg.seed_d_256,
                    domain: MatrixDomain::Ntt,
                    rows: lvl.kappa_d,
                    total_cols: lay.h_hat_len,
                    cached_cols: 0,
                });
                col_specs_256.push(Spec256 {
                    seed: lcfg.seed_d_blind_256,
                    domain: MatrixDomain::Ntt,
                    rows: lvl.kappa_d,
                    total_cols: lay.r_d_len,
                    cached_cols: 0,
                });
                if lcfg.separate_u_jl {
                    col_specs_256.push(Spec256 {
                        seed: lcfg
                            .seed_b_jl_256
                            .expect("separate_u_jl requires seed_b_jl_256"),
                        domain: MatrixDomain::Ntt,
                        rows: lvl.kappa_b,
                        total_cols: lay.ujl_msg_len,
                        cached_cols: 0,
                    });
                    col_specs_256.push(Spec256 {
                        seed: lcfg
                            .seed_b_jl_blind_256
                            .expect("separate_u_jl requires seed_b_jl_blind_256"),
                        domain: MatrixDomain::Ntt,
                        rows: lvl.kappa_b,
                        total_cols: lay.r_jl_len,
                        cached_cols: 0,
                    });
                }
                col_specs_256.push(Spec256 {
                    seed: lcfg.seed_a_256,
                    domain: MatrixDomain::Ntt,
                    rows: lvl.kappa_a,
                    total_cols: lay.m,
                    cached_cols: 0,
                });
            }

            // 3. Root 256-bit matrices: [D_alg | D_{alg,blind}], [D_w | D_{w,blind}],
            //    [D_rem | D_{rem,blind}], [B_{rem,blind}], [B_{v,blind} (camera, Coeff)].
            let zc = profile
                .root_cfg
                .zk_cfg
                .as_ref()
                .expect("validated ZK root config must define zk_cfg");
            let rl = zk_root_layout_opt.expect("validated ZK root layout");
            col_specs_256.push(Spec256 {
                seed: zc.seed_dalg_256,
                domain: MatrixDomain::Ntt,
                rows: zc.kappa_alg,
                total_cols: rl.m_alg_hat_len,
                cached_cols: 0,
            });
            col_specs_256.push(Spec256 {
                seed: zc.seed_dalg_blind_256,
                domain: MatrixDomain::Ntt,
                rows: zc.kappa_alg,
                total_cols: rl.m_alg_blind,
                cached_cols: 0,
            });
            col_specs_256.push(Spec256 {
                seed: zc.seed_dw_256,
                domain: MatrixDomain::Ntt,
                rows: profile.root_cfg.kappa_dw,
                total_cols: rl.v_w_len,
                cached_cols: 0,
            });
            col_specs_256.push(Spec256 {
                seed: zc.seed_dw_blind_256,
                domain: MatrixDomain::Ntt,
                rows: profile.root_cfg.kappa_dw,
                total_cols: rl.m_vw_blind,
                cached_cols: 0,
            });
            if let (Some((pr, rc, _, _)), Some(zrc), Some(rl_rem)) = (rem_dims, zc.rem, rl.rem) {
                col_specs_256.push(Spec256 {
                    seed: zrc.seed_drem_256,
                    domain: MatrixDomain::Ntt,
                    rows: rc.kappa_drem,
                    total_cols: rl_rem.w_len,
                    cached_cols: 0,
                });
                col_specs_256.push(Spec256 {
                    seed: zrc.seed_drem_blind_256,
                    domain: MatrixDomain::Ntt,
                    rows: rc.kappa_drem,
                    total_cols: rl_rem.m_vrem_blind,
                    cached_cols: 0,
                });
                col_specs_256.push(Spec256 {
                    seed: zrc.seed_brem_blind_256,
                    domain: MatrixDomain::Ntt,
                    rows: pr.kappa2,
                    total_cols: rl_rem.m_brem_blind,
                    cached_cols: 0,
                });
            }
            col_specs_256.push(Spec256 {
                seed: profile
                    .camera
                    .seed_b_blind
                    .expect("validated ZK camera must define seed_b_blind"),
                domain: MatrixDomain::Coeff,
                rows: pv.kappa2,
                total_cols: rl.m_cam_blind,
                cached_cols: 0,
            });
        } else {
            fold_specs.reserve(profile.schedule.levels.len() * 3);
            let mut n_cur = n_0;
            let mut level_triples: Vec<[(u64, usize, usize); 3]> =
                Vec::with_capacity(profile.schedule.levels.len());
            for lvl in &profile.schedule.levels {
                let m = lvl.chunk_width(n_cur);
                let t_hat = lvl.t_hat_len();
                let h_hat = lvl.h_hat_len();
                level_triples.push([
                    (lvl.seed_d, lvl.kappa_d, h_hat),
                    (lvl.seed_b, lvl.kappa_b, t_hat),
                    (lvl.seed_a, lvl.kappa_a, m),
                ]);
                n_cur = lvl.next_witness_len(n_cur);
            }
            // Prioritize deepest (smallest) fold levels first so terminal & late folds stay 100% cached.
            for triple in level_triples.iter().rev() {
                fold_specs.extend_from_slice(triple);
            }
        }

        // Pre-expand all unique 64-bit and 256-bit AES-128 round keys once.
        let mut keys: Vec<((u64, MatrixDomain), Aes128Key)> = Vec::new();
        let mut intern_key = |seed: u64, domain: MatrixDomain| {
            if !keys.iter().any(|&((s, d), _)| s == seed && d == domain) {
                keys.push(((seed, domain), domain.key_from_seed(seed)));
            }
        };
        if !is_zk {
            intern_key(profile.schedule.terminal.seed_a, MatrixDomain::Ntt);
            for &(seed, _, _) in &fold_specs {
                intern_key(seed, MatrixDomain::Ntt);
            }
            intern_key(profile.root_cfg.seed_dw, MatrixDomain::Ntt);
        }
        intern_key(pv.seed_a, MatrixDomain::Coeff);
        intern_key(pv.seed_b, MatrixDomain::Coeff);
        if let Some((pr, rc, _, _)) = rem_dims {
            if !is_zk {
                intern_key(rc.seed_drem, MatrixDomain::Ntt);
            }
            intern_key(pr.seed_b, MatrixDomain::Ntt);
            intern_key(pr.seed_a, MatrixDomain::Ntt);
        }
        let get_key = |seed: u64, domain: MatrixDomain| -> Aes128Key {
            keys.iter()
                .find(|&&((s, d), _)| s == seed && d == domain)
                .map(|&(_, k)| k)
                .expect("interned PRG key missing")
        };

        let mut keys_256: Vec<(([u8; 32], MatrixDomain), Aes128Key)> =
            Vec::with_capacity(term_specs_256.len() + col_specs_256.len());
        let mut intern_key_256 = |seed: &[u8; 32], domain: MatrixDomain| {
            if !keys_256.iter().any(|((s, d), _)| s == seed && *d == domain) {
                keys_256.push(((*seed, domain), domain.key_from_seed_256(seed)));
            }
        };
        for spec in &term_specs_256 {
            intern_key_256(&spec.seed, spec.domain);
        }
        for spec in &col_specs_256 {
            intern_key_256(&spec.seed, spec.domain);
        }
        let get_key_256 = |seed: &[u8; 32], domain: MatrixDomain| -> Aes128Key {
            keys_256
                .iter()
                .find(|((s, d), _)| s == seed && *d == domain)
                .map(|&(_, k)| k)
                .expect("interned 256-bit PRG key missing")
        };

        // Build priority order for 64-bit column-major matrices: folds (L_last..L_1, non-ZK) then
        // root matrices (`A_0`, `B_v`, optional `B_rem`, `A_rem`, plus non-ZK `D_w`/`D_rem`).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BiasRole {
            None,
            Bv,
            A0,
            Brem,
        }
        struct ColSpec {
            seed: u64,
            domain: MatrixDomain,
            rows: usize,
            total_cols: usize,
            bias_role: BiasRole,
            cached_cols: usize,
        }

        let mut col_specs: Vec<ColSpec> = Vec::with_capacity(fold_specs.len() + 6);
        for &(seed, rows, total_cols) in &fold_specs {
            col_specs.push(ColSpec {
                seed,
                domain: MatrixDomain::Ntt,
                rows,
                total_cols,
                bias_role: BiasRole::None,
                cached_cols: 0,
            });
        }
        col_specs.push(ColSpec {
            seed: pv.seed_a,
            domain: MatrixDomain::Coeff,
            rows: pv.kappa,
            total_cols: pv.m,
            bias_role: BiasRole::A0,
            cached_cols: 0,
        });
        if !is_zk {
            col_specs.push(ColSpec {
                seed: profile.root_cfg.seed_dw,
                domain: MatrixDomain::Ntt,
                rows: profile.root_cfg.kappa_dw,
                total_cols: v_w_len,
                bias_role: BiasRole::None,
                cached_cols: 0,
            });
            if let Some((_, rc, _, rem_w_len)) = rem_dims {
                col_specs.push(ColSpec {
                    seed: rc.seed_drem,
                    domain: MatrixDomain::Ntt,
                    rows: rc.kappa_drem,
                    total_cols: rem_w_len,
                    bias_role: BiasRole::None,
                    cached_cols: 0,
                });
            }
        }
        col_specs.push(ColSpec {
            seed: pv.seed_b,
            domain: MatrixDomain::Coeff,
            rows: pv.kappa2,
            total_cols: v_t_len,
            bias_role: BiasRole::Bv,
            cached_cols: 0,
        });
        if let Some((pr, _, rem_t_len, _)) = rem_dims {
            col_specs.push(ColSpec {
                seed: pr.seed_b,
                domain: MatrixDomain::Ntt,
                rows: pr.kappa2,
                total_cols: rem_t_len,
                bias_role: BiasRole::Brem,
                cached_cols: 0,
            });
            col_specs.push(ColSpec {
                seed: pr.seed_a,
                domain: MatrixDomain::Ntt,
                rows: pr.kappa,
                total_cols: pr.m,
                bias_role: BiasRole::None,
                cached_cols: 0,
            });
        }

        let entry_bytes = std::mem::size_of::<RqNtt>();
        let term = &profile.schedule.terminal;
        let term_entries = if is_zk {
            term_specs_256
                .iter()
                .map(|s| s.rows * s.total_cols)
                .sum::<usize>()
        } else {
            term.kappa_term * m_term
        };
        let col256_entries: usize = col_specs_256.iter().map(|s| s.rows * s.total_cols).sum();
        let col_u64_entries: usize = col_specs.iter().map(|s| s.rows * s.total_cols).sum();
        let total_entries = term_entries + col256_entries + col_u64_entries;

        // Reserve exact fixed overhead so total `size_bytes()` stays strictly <= `max_bytes`.
        let bias_rq_count =
            pv.kappa2 + pv.kappa + rem_dims.map_or(0, |(pr, _, _, _)| pr.kappa2);
        let fixed_bytes = std::mem::size_of::<Self>()
            + profile.schedule.levels.len() * std::mem::size_of::<LevelParams>()
            + bias_rq_count * std::mem::size_of::<Rq>()
            + keys.len() * std::mem::size_of::<((u64, MatrixDomain), Aes128Key)>()
            + keys_256.len() * std::mem::size_of::<(([u8; 32], MatrixDomain), Aes128Key)>();
        let mut rem_bytes = max_bytes.saturating_sub(fixed_bytes);

        // 1. Allocate terminal matrices first (row-major):
        //    - Non-ZK: A_term.
        //    - ZK: [A_term | E_term], [D_term | E_{D,term}].
        let term_col_bytes = if is_zk { 0 } else { term.kappa_term.saturating_mul(entry_bytes) };
        let term_cached_cols = match rem_bytes.checked_div(term_col_bytes) {
            Some(cols) => cols.min(m_term),
            None => 0,
        };
        rem_bytes = rem_bytes.saturating_sub(term_cached_cols * term_col_bytes);

        let mut planned_row256_seeds: Vec<([u8; 32], MatrixDomain)> =
            Vec::with_capacity(term_specs_256.len());
        let row256_meta_bytes = std::mem::size_of::<CachedRowMajorMatrix256>();
        for spec in &mut term_specs_256 {
            if planned_row256_seeds.contains(&(spec.seed, spec.domain)) {
                continue;
            }
            let col_bytes = spec.rows.saturating_mul(entry_bytes);
            if col_bytes == 0 || rem_bytes <= row256_meta_bytes {
                continue;
            }
            let avail = rem_bytes - row256_meta_bytes;
            let cols = (avail / col_bytes).min(spec.total_cols);
            if cols > 0 {
                spec.cached_cols = cols;
                planned_row256_seeds.push((spec.seed, spec.domain));
                rem_bytes = avail - cols * col_bytes;
            }
        }

        // 2. Allocate 256-bit column-major NTT matrices deepest-first (fold 6..1 then ZK root),
        //    deduplicating by (seed, domain).
        let mut planned_col256_seeds: Vec<([u8; 32], MatrixDomain)> =
            Vec::with_capacity(col_specs_256.len());
        let col256_meta_bytes = std::mem::size_of::<CachedNttMatrix256>();
        for spec in &mut col_specs_256 {
            if planned_col256_seeds.contains(&(spec.seed, spec.domain)) {
                continue;
            }
            let col_bytes = spec.rows.saturating_mul(entry_bytes);
            if col_bytes == 0 || rem_bytes <= col256_meta_bytes {
                continue;
            }
            let avail = rem_bytes - col256_meta_bytes;
            let cols = (avail / col_bytes).min(spec.total_cols);
            if cols > 0 {
                spec.cached_cols = cols;
                planned_col256_seeds.push((spec.seed, spec.domain));
                rem_bytes = avail - cols * col_bytes;
            }
        }

        // 3. Allocate 64-bit column-major NTT matrices in priority order, deduplicating by (seed, domain).
        let mut planned_seeds: Vec<(u64, MatrixDomain)> = Vec::with_capacity(col_specs.len());
        let meta_bytes = std::mem::size_of::<CachedNttMatrix>();
        for spec in &mut col_specs {
            if planned_seeds.contains(&(spec.seed, spec.domain)) {
                continue;
            }
            let col_bytes = spec.rows.saturating_mul(entry_bytes);
            if col_bytes == 0 || rem_bytes <= meta_bytes {
                continue;
            }
            let avail = rem_bytes - meta_bytes;
            let cols = (avail / col_bytes).min(spec.total_cols);
            if cols > 0 {
                spec.cached_cols = cols;
                planned_seeds.push((spec.seed, spec.domain));
                rem_bytes = avail - cols * col_bytes;
            }
        }

        // 4. Materialize terminal caches, 256-bit fold/root caches, root biases (fused with
        //    64-bit cached NTTs), and all budgeted 64-bit column-major NTT matrices.
        let mut cached_entries = 0usize;
        let term_a = if term_cached_cols > 0 {
            let key = get_key(term.seed_a, MatrixDomain::Ntt);
            let data = expand_row_major_ntt_par(
                &key,
                MatrixDomain::Ntt,
                term.kappa_term,
                term_cached_cols,
                threads,
            );
            cached_entries += data.len();
            Some(CachedRowMajorMatrix {
                seed: term.seed_a,
                domain: MatrixDomain::Ntt,
                rows: term.kappa_term,
                total_cols: m_term,
                cached_cols: term_cached_cols,
                data,
            })
        } else {
            None
        };

        let mut row_major_256: Vec<CachedRowMajorMatrix256> = Vec::new();
        for spec in &term_specs_256 {
            if spec.cached_cols > 0 {
                let key = get_key_256(&spec.seed, spec.domain);
                let data = expand_row_major_ntt_par(
                    &key,
                    spec.domain,
                    spec.rows,
                    spec.cached_cols,
                    threads,
                );
                cached_entries += data.len();
                row_major_256.push(CachedRowMajorMatrix256 {
                    seed: spec.seed,
                    domain: spec.domain,
                    rows: spec.rows,
                    total_cols: spec.total_cols,
                    cached_cols: spec.cached_cols,
                    data,
                });
            }
        }

        let mut col_major_256: Vec<CachedNttMatrix256> = Vec::new();
        for spec in &col_specs_256 {
            if spec.cached_cols > 0 {
                let key = get_key_256(&spec.seed, spec.domain);
                let data = expand_col_major_ntt_par(
                    &key,
                    spec.domain,
                    spec.rows,
                    spec.cached_cols,
                    threads,
                );
                cached_entries += data.len();
                col_major_256.push(CachedNttMatrix256 {
                    seed: spec.seed,
                    domain: spec.domain,
                    rows: spec.rows,
                    total_cols: spec.total_cols,
                    cached_cols: spec.cached_cols,
                    data,
                });
            }
        }

        let mut col_major: Vec<CachedNttMatrix> = Vec::new();
        let mut bias_bv = Vec::new();
        let mut a0_bias_rhs = Vec::new();
        let mut bias_brem: Option<Vec<Rq>> = None;
        let b256 = b_256_rq();

        for spec in &col_specs {
            let key = get_key(spec.seed, spec.domain);
            match spec.bias_role {
                BiasRole::Bv => {
                    let (data, sums) = expand_col_major_ntt_and_row_sums_par(
                        &key,
                        spec.domain,
                        spec.rows,
                        spec.total_cols,
                        spec.cached_cols,
                        threads,
                    );
                    bias_bv = sums.iter().map(mul_by_center_ones).collect();
                    if spec.cached_cols > 0 {
                        cached_entries += data.len();
                        col_major.push(CachedNttMatrix {
                            seed: spec.seed,
                            domain: spec.domain,
                            rows: spec.rows,
                            total_cols: spec.total_cols,
                            cached_cols: spec.cached_cols,
                            data,
                        });
                    }
                }
                BiasRole::A0 => {
                    let (data, sums) = expand_col_major_ntt_and_row_sums_par(
                        &key,
                        spec.domain,
                        spec.rows,
                        spec.total_cols,
                        spec.cached_cols,
                        threads,
                    );
                    a0_bias_rhs = sums
                        .iter()
                        .map(|s| b256.sub(&mul_by_center_ones(s)))
                        .collect();
                    if spec.cached_cols > 0 {
                        cached_entries += data.len();
                        col_major.push(CachedNttMatrix {
                            seed: spec.seed,
                            domain: spec.domain,
                            rows: spec.rows,
                            total_cols: spec.total_cols,
                            cached_cols: spec.cached_cols,
                            data,
                        });
                    }
                }
                BiasRole::Brem => {
                    let (data, sums) = expand_col_major_ntt_and_row_sums_par(
                        &key,
                        spec.domain,
                        spec.rows,
                        spec.total_cols,
                        spec.cached_cols,
                        threads,
                    );
                    bias_brem = Some(sums.iter().map(mul_by_center_ones).collect());
                    if spec.cached_cols > 0 {
                        cached_entries += data.len();
                        col_major.push(CachedNttMatrix {
                            seed: spec.seed,
                            domain: spec.domain,
                            rows: spec.rows,
                            total_cols: spec.total_cols,
                            cached_cols: spec.cached_cols,
                            data,
                        });
                    }
                }
                BiasRole::None => {
                    if spec.cached_cols > 0 {
                        let data = expand_col_major_ntt_par(
                            &key,
                            spec.domain,
                            spec.rows,
                            spec.cached_cols,
                            threads,
                        );
                        cached_entries += data.len();
                        col_major.push(CachedNttMatrix {
                            seed: spec.seed,
                            domain: spec.domain,
                            rows: spec.rows,
                            total_cols: spec.total_cols,
                            cached_cols: spec.cached_cols,
                            data,
                        });
                    }
                }
            }
        }

        let matrix_cache = PrgMatrixCache {
            keys,
            keys_256,
            col_major,
            col_major_256,
            term_a,
            row_major_256,
            total_entries,
            cached_entries,
        };

        Self {
            profile: profile.clone(),
            is_registered,
            is_valid_static,
            n_0,
            bias_bv,
            a0_bias_rhs,
            bias_brem,
            matrix_cache,
        }
    }

    /// Borrow the underlying [`EditProfile`] bound to this key.
    #[inline]
    pub fn profile(&self) -> &EditProfile {
        &self.profile
    }

    /// Returns `true` iff this key was constructed from a valid registered production profile.
    #[inline]
    pub fn is_registered(&self) -> bool {
        self.is_registered
    }

    /// Total in-memory size of this `VerifierKey` in bytes (struct + precomputed biases + keys +
    /// cached NTT matrices).
    pub fn size_bytes(&self) -> usize {
        let levels_b = self.profile.schedule.levels.len() * std::mem::size_of::<LevelParams>();
        let biases_b = (self.bias_bv.len()
            + self.a0_bias_rhs.len()
            + self.bias_brem.as_ref().map_or(0, Vec::len))
            * std::mem::size_of::<Rq>();
        std::mem::size_of::<Self>() + levels_b + biases_b + self.matrix_cache.heap_bytes()
    }

    /// Number of `RqNtt` matrix entries precomputed in this key.
    #[inline]
    pub fn cached_matrix_entries(&self) -> usize {
        self.matrix_cache.cached_entries
    }

    /// Total number of `RqNtt` matrix entries across all root, fold, and terminal matrices.
    #[inline]
    pub fn total_matrix_entries(&self) -> usize {
        self.matrix_cache.total_entries
    }

    /// Bytes occupied by precomputed `RqNtt` matrix entries in this key.
    #[inline]
    pub fn cached_matrix_bytes(&self) -> usize {
        self.matrix_cache.matrix_data_bytes()
    }

    /// Total bytes required to store every root, fold, and terminal matrix in NTT form.
    #[inline]
    pub fn total_matrix_bytes(&self) -> usize {
        self.matrix_cache.total_entries * std::mem::size_of::<RqNtt>()
    }

    /// Returns `true` iff every PRG matrix entry in the profile is cached in NTT form.
    #[inline]
    pub fn is_full_cache(&self) -> bool {
        self.is_valid_static
            && self.matrix_cache.cached_entries == self.matrix_cache.total_entries
    }

    /// Fast per-proof equivalent of `EditProfile::validate_registered(desc)`, reusing the
    /// pre-validated static registry/digest checks cached at key construction time.
    fn validate_registered_for_desc(&self, desc: &EditDesc) -> bool {
        if !self.is_registered || !self.is_valid_static {
            return false;
        }
        if EditKind::from_desc(desc) != self.profile.edit_kind {
            return false;
        }
        let pv = self.profile.params_v();
        let Some((ell_v, ell_w)) = validate_compressed_edit_geometry(
            pv,
            self.profile.params_rem.as_ref(),
            self.profile.r_plane,
            self.profile.l_planes,
            desc,
        ) else {
            return false;
        };
        let rem_dims = self
            .profile
            .params_rem
            .as_ref()
            .map(|pr| (pr.kappa2, self.profile.l_planes));
        checked_expected_compressed_edit_size(
            ell_v,
            ell_w,
            &self.profile.root_cfg,
            rem_dims,
            self.n_0,
            &self.profile.schedule,
        )
        .is_some()
    }
}

/// Internal algebraic zero-knowledge compressed edit verifier initialized from `cam_msg_digest`,
/// supporting all six canonical edit kinds (`Crop`, `Redact`, `CropRedact`, `Grayscale`,
/// `BoxBlur`, `Resize`).
#[allow(clippy::too_many_arguments)]
fn verify_edit_compressed_zk_struct_inner(
    cam_msg_digest: &[u8; 32],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    profile: &EditProfile,
    vk: Option<&VerifierKey>,
    u_v: &[Rq],
    desc: &EditDesc,
    w_pub: &[u8],
    zk_proof: &ZkCompressedEditProof,
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    let total_t0 = Instant::now();
    let threads = threads.max(1);
    let mut timings = empty_edit_verify_timings(0.0, 0.0);

    if !profile.is_zk()
        || !profile.camera.zk
        || profile.camera.seed_b_blind.is_none()
        || !profile.schedule.is_valid_zk()
        || !desc.validate_no_wrap(w_pub)
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    let pv = profile.params_v();
    let Some((ell_v, ell_w)) = validate_compressed_edit_geometry(
        pv,
        profile.params_rem.as_ref(),
        profile.r_plane,
        profile.l_planes,
        desc,
    ) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let Some(zc) = profile.root_cfg.zk_cfg.as_ref() else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let Some(layout) = ZkEditRootLayout::from_config(
        pv,
        profile.params_rem.as_ref(),
        profile.r_plane,
        profile.l_planes,
        &profile.root_cfg,
    ) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    if layout.ell_v != ell_v {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    let zk_hdr = &zk_proof.header;
    if u_v.len() != pv.kappa2
        || zk_hdr.u_alg.len() != zc.kappa_alg
        || zk_hdr.v_w.len() != profile.root_cfg.kappa_dw
        || zk_proof.folds.len() != profile.schedule.levels.len()
        || !(2..=65536).contains(&profile.root_cfg.split_base_v)
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    if !u_v.iter().all(is_canonical_rq)
        || !zk_hdr.u_alg.iter().all(is_canonical_rq)
        || !zk_hdr.v_w.iter().all(is_canonical_rq)
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    if divisor == 1 {
        if zk_hdr.rem.is_some()
            || profile.params_rem.is_some()
            || profile.root_cfg.rem.is_some()
            || layout.rem.is_some()
        {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    } else {
        let (Some(pr), Some(rc), Some(rl), Some(rem_hdr)) =
            (&profile.params_rem, profile.root_cfg.rem, layout.rem, &zk_hdr.rem)
        else {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };
        if rl.ell_w != ell_w
            || rem_hdr.u_rem.len() != pr.kappa2
            || rem_hdr.nu_schnorr.z_nu.len() != l_planes
            || rem_hdr.v_rem.len() != rc.kappa_drem
            || !(2..=65536).contains(&rc.split_base)
            || !rem_hdr.u_rem.iter().all(is_canonical_rq)
            || !rem_hdr.v_rem.iter().all(is_canonical_rq)
        {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    }

    let m_w = desc.output_len().unwrap();

    // 1. Transcript init ("zkdrk-zk-edit-v1"), absorb [u_rem] and u_alg before rho_w, evaluate public w~(rho_w).
    let pub_t0 = Instant::now();
    let mut tr = init_zk_edit_transcript(
        cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        desc,
        w_pub,
        ell_v,
        ell_w,
        threads,
    );
    if let Some(rem_hdr) = &zk_hdr.rem {
        absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-rem", &rem_hdr.u_rem);
    }
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-alg", &zk_hdr.u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let w_eval = eval_mle_u8_par(w_pub, &rho_w, threads);
    let ones_eval = eval_mle_ones_ext(m_w, &rho_w);
    timings.pub_image_s = pub_t0.elapsed().as_secs_f64();

    // 2. Verify masked cubic SC2 + nu_bits Schnorr (when D_div > 1) -> (s_rem_hat, nu_claim).
    let sc2_t0 = Instant::now();
    let (s_rem_hat, rem_sc2_ctx) = if let (Some(pr), Some(rem_hdr)) =
        (&profile.params_rem, &zk_hdr.rem)
    {
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let Some(sc2_claim) =
            verify_masked_fused_range_cubic_ext(&rem_hdr.sc2, ell_w, l_planes, &mut tr)
        else {
            timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };
        let (a_c, b_c) = nu_bits_quadratic_coeffs(
            &weights,
            &rho_w,
            &tau_w,
            &sc2_claim.sigma,
            gamma,
            beta_bit,
        );
        let Some(nu_claim) =
            verify_nu_bits_schnorr(&rem_hdr.nu_schnorr, &a_c, &b_c, sc2_claim.e_final, &mut tr)
        else {
            timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };
        let s_hat = sc2_claim.s_rem_hat;
        (s_hat, Some((pr, rem_hdr, sc2_claim, nu_claim)))
    } else {
        (Fq4::ZERO, None)
    };
    timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();

    // 3. Reconstruct S_hat_sc1 (delta_link cancels identically against s_rem_hat) and verify masked SC1.
    let sc1_t0 = Instant::now();
    let required_sc1_sum = w_eval
        .mul_f(F::from_u64(divisor))
        .add(s_rem_hat)
        .sub(ones_eval.mul_f(F::from_u64(desc.shift())))
        .sub(desc.eval_redact_offset_ext(&rho_w));
    let Some(sc1_claim) = verify_masked_sc1_ext(&zk_hdr.sc1, ell_v, required_sc1_sum, &mut tr) else {
        timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let q_t_val = desc.eval_q_t_fq4(&rho_w, &sc1_claim.sigma, threads);
    timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();

    // 4. Absorb blinded v_w and [v_rem] (y_v, y_rem omitted), squeeze c_v and [c_rem], compile R_0^ZK.
    let root_t0 = Instant::now();
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w", &zk_hdr.v_w);
    if let Some((_, rem_hdr, _, _)) = &rem_sc2_ctx {
        absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-rem", &rem_hdr.v_rem);
    }
    let c_v = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_v", pv.r);
    let c_rem_opt = rem_sc2_ctx
        .as_ref()
        .map(|(pr, ..)| squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_rem", pr.r));

    let rem_rel_inputs = match (&rem_sc2_ctx, &c_rem_opt) {
        (Some((pr, rem_hdr, sc2_claim, nu_claim)), Some(ref c_rem)) => Some(ZkRemRelationInputs {
            params_rem: pr,
            r_plane: profile.r_plane,
            l_planes,
            u_rem: rem_hdr.u_rem.as_slice(),
            v_rem: rem_hdr.v_rem.as_slice(),
            sigma_rem: sc2_claim.sigma.as_slice(),
            rho_sc2: sc2_claim.rho,
            nu_claim,
            c_rem: c_rem.as_slice(),
        }),
        (None, None) => None,
        _ => unreachable!(),
    };

    let (rel0, incoming_norm0) = compile_root_relation_edit_zk_inner(
        &profile.camera,
        &profile.root_cfg,
        u_v,
        &zk_hdr.u_alg,
        &zk_hdr.v_w,
        &sc1_claim.sigma,
        q_t_val,
        sc1_claim.rho,
        sc1_claim.e_final,
        &c_v,
        rem_rel_inputs.as_ref(),
        None,
        None,
        None,
        vk,
        threads,
    );
    timings.root_compile_s = root_t0.elapsed().as_secs_f64();

    // 5. Verify 6 HVZK folds + Level-7 amortized ZK terminal under PreAbsorbedRelation.
    let cache = vk.map(|k| &k.matrix_cache);
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let root_token = PreAbsorbedRelation::new(stmt_digest, 1);
    let Some(stage2) = verify_folds_zk_derived_with_threads_and_cache(
        &profile.schedule,
        &rel0,
        &incoming_norm0,
        &zk_proof.folds,
        &zk_proof.terminal,
        &mut tr,
        root_token,
        cache,
        threads,
    ) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    timings.folds_s = stage2.per_level_s;
    timings.fold_steps = stage2.fold_steps;
    timings.terminal_s = stage2.terminal_s;
    timings.zk_terminal_timings = stage2.terminal_timings;
    timings.total_s = total_t0.elapsed().as_secs_f64();
    (true, timings)
}

/// Internal algebraic compressed edit verifier initialized from `(cam_msg_digest, camera_pk, camera_sig)`,
/// dispatching on `profile.is_zk()`.
#[allow(clippy::too_many_arguments)]
fn verify_edit_compressed_struct_inner(
    cam_msg_digest: &[u8; 32],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    profile: &EditProfile,
    vk: Option<&VerifierKey>,
    u_v: &[Rq],
    desc: &EditDesc,
    w_pub: &[u8],
    proof: &CompressedEditProof,
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    if profile.is_zk() {
        let Some(zk_proof) = proof.zk.as_ref() else {
            return (false, empty_edit_verify_timings(0.0, 0.0));
        };
        return verify_edit_compressed_zk_struct_inner(
            cam_msg_digest,
            camera_pk,
            camera_sig,
            profile,
            vk,
            u_v,
            desc,
            w_pub,
            zk_proof,
            threads,
        );
    }
    if proof.zk.is_some() {
        return (false, empty_edit_verify_timings(0.0, 0.0));
    }
    let total_t0 = Instant::now();
    let threads = threads.max(1);
    let mut timings = empty_edit_verify_timings(0.0, 0.0);

    if !desc.validate_no_wrap(w_pub) {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    let pv = profile.params_v();
    let Some((ell_v, ell_w)) = validate_compressed_edit_geometry(
        pv,
        profile.params_rem.as_ref(),
        profile.r_plane,
        profile.l_planes,
        desc,
    ) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let m_w = desc.output_len().unwrap();
    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    if u_v.len() != pv.kappa2
        || proof.header.v_w.len() != profile.root_cfg.kappa_dw
        || proof.folds.len() != profile.schedule.levels.len()
        || !(2..=65536).contains(&profile.root_cfg.split_base_v)
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    if !u_v.iter().all(is_canonical_rq)
        || !proof.header.v_w.iter().all(is_canonical_rq)
        || !proof.header.y_v.is_canonical()
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    if divisor == 1 {
        if proof.header.rem.is_some() || profile.params_rem.is_some() || profile.root_cfg.rem.is_some() {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    } else {
        let (Some(pr), Some(rc), Some(rem_hdr)) =
            (&profile.params_rem, profile.root_cfg.rem, &proof.header.rem)
        else {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };
        if rem_hdr.u_rem.len() != pr.kappa2
            || rem_hdr.nu_bits.len() != l_planes
            || rem_hdr.v_rem.len() != rc.kappa_drem
            || !(2..=65536).contains(&rc.split_base)
        {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
        if !rem_hdr.u_rem.iter().all(is_canonical_rq)
            || !rem_hdr.v_rem.iter().all(is_canonical_rq)
            || !rem_hdr.y_rem.is_canonical()
        {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    }

    // 1. Transcript init, absorb u_rem before rho_w, evaluate w~(rho_w) and ones~(rho_w).
    let pub_t0 = Instant::now();
    let mut tr = init_compressed_edit_transcript(
        cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        desc,
        w_pub,
        ell_v,
        ell_w,
        threads,
    );
    if let Some(rem_hdr) = &proof.header.rem {
        absorb_rq_slice_labeled(&mut tr, b"stage1-u-rem", &rem_hdr.u_rem);
    }
    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let w_eval = eval_mle_u8_par(w_pub, &rho_w, threads);
    let ones_eval = eval_mle_ones_ext(m_w, &rho_w);
    timings.pub_image_s = pub_t0.elapsed().as_secs_f64();

    // 2. Verify cubic fused range sum-check SC2 (when divisor > 1) and alias rem_eval := sc2.claim.
    let sc2_t0 = Instant::now();
    let (rem_eval, rem_sc2_ctx) = if let (Some(pr), Some(rem_hdr)) =
        (&profile.params_rem, &proof.header.rem)
    {
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let Some((sc2_claim, sigma_rem)) = verify_fused_range_cubic_ext(
            &rem_hdr.sc2,
            &rem_hdr.nu_bits,
            ell_w,
            &weights,
            &rho_w,
            &tau_w,
            gamma,
            beta_bit,
            &mut tr,
        ) else {
            timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };
        for &nu in &rem_hdr.nu_bits {
            tr.absorb_ext(nu);
        }
        let eta_fold = tr.challenge_fq4(b"eta_fold");
        let expected_rem_ct = combine_folded_nu_evals(&rem_hdr.nu_bits, eta_fold);
        (sc2_claim, Some((pr, rem_hdr, sigma_rem, eta_fold, expected_rem_ct)))
    } else {
        (Fq4::ZERO, None)
    };
    timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();

    // 3. Verify SC1 claim link, degree-2 SC1 rounds, q_T * y_v.ct() == e_final1, and y_rem.ct().
    let sc1_t0 = Instant::now();
    let required_sc1_claim = w_eval
        .mul_f(F::from_u64(divisor))
        .add(rem_eval)
        .sub(ones_eval.mul_f(F::from_u64(desc.shift())))
        .sub(desc.eval_redact_offset_ext(&rho_w));
    if proof.header.sc1.claim != required_sc1_claim {
        timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    let Some((e_final1, sigma_v)) = verify_sumcheck_ext(&proof.header.sc1, ell_v, &mut tr) else {
        timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let q_t_val = desc.eval_q_t_fq4(&rho_w, &sigma_v, threads);
    if q_t_val.mul(proof.header.y_v.ct()) != e_final1 {
        timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    if let Some((_, rem_hdr, _, _, expected_rem_ct)) = &rem_sc2_ctx {
        if rem_hdr.y_rem.ct() != *expected_rem_ct {
            timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    }
    timings.sc1_verify_s = sc1_t0.elapsed().as_secs_f64();

    // 4. Absorb Stage-1 commitments in causal order, squeeze c_v / c_rem, and compile R_0.
    let root_t0 = Instant::now();
    absorb_rq_slice_labeled(&mut tr, b"stage1-v-w", &proof.header.v_w);
    absorb_rq_slice_labeled(&mut tr, b"stage1-y-v", &proof.header.y_v.c);
    if let Some((_, rem_hdr, ..)) = &rem_sc2_ctx {
        absorb_rq_slice_labeled(&mut tr, b"stage1-v-rem", &rem_hdr.v_rem);
        absorb_rq_slice_labeled(&mut tr, b"stage1-y-rem", &rem_hdr.y_rem.c);
    }

    let c_v = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_v", pv.r);
    let c_rem_opt = rem_sc2_ctx
        .as_ref()
        .map(|(pr, ..)| squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_rem", pr.r));

    let rem_rel_inputs = match (&rem_sc2_ctx, &c_rem_opt) {
        (Some((pr, rem_hdr, sigma_rem, eta_fold, _)), Some(ref c_rem)) => {
            Some(RemRelationInputs {
                params_rem: pr,
                r_plane: profile.r_plane,
                l_planes,
                u_rem: &rem_hdr.u_rem,
                v_rem: &rem_hdr.v_rem,
                y_rem: &rem_hdr.y_rem,
                sigma_rem: sigma_rem.as_slice(),
                eta_fold: *eta_fold,
                c_rem: c_rem.as_slice(),
            })
        }
        (None, None) => None,
        _ => unreachable!(),
    };

    let rel0 = compile_root_relation_edit_inner(
        pv,
        &profile.root_cfg,
        u_v,
        &proof.header.v_w,
        &proof.header.y_v,
        &sigma_v,
        &c_v,
        rem_rel_inputs.as_ref(),
        vk,
        threads,
    );
    timings.root_compile_s = root_t0.elapsed().as_secs_f64();

    // 5. Replay non-terminal folds under PreAbsorbedRelation.
    let cache = vk.map(|k| &k.matrix_cache);
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let root_token = PreAbsorbedRelation::new(stmt_digest, 1);
    let Some((final_rel, fold_steps, term_token)) =
        verify_folds_derived_with_detailed_timings_and_cache(
            &profile.schedule,
            &rel0,
            &proof.folds,
            &mut tr,
            root_token,
            cache,
            threads,
        )
    else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    timings.folds_s = fold_steps.iter().map(|s| s.total_s).collect();
    timings.fold_steps = fold_steps;

    // 6. Verify terminal level checks 1..=4.
    let term_t0 = Instant::now();
    let ok = verify_terminal_derived_with_threads_and_cache(
        &final_rel,
        &profile.schedule.terminal,
        &proof.terminal,
        &mut tr,
        term_token,
        cache,
        threads,
    );
    timings.terminal_s = term_t0.elapsed().as_secs_f64();
    timings.total_s = total_t0.elapsed().as_secs_f64();
    (ok, timings)
}

#[allow(clippy::too_many_arguments)]
fn verify_edit_compressed_auth_inner(
    profile: &EditProfile,
    vk: Option<&VerifierKey>,
    cam_msg: &CameraSignedMsg,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    let total_t0 = Instant::now();
    let sig_t0 = Instant::now();
    if !cam_msg.verify(camera_pk, camera_sig) {
        let mut t = empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64());
        t.sig_verify_s = sig_t0.elapsed().as_secs_f64();
        return (false, t);
    }
    let sig_verify_s = sig_t0.elapsed().as_secs_f64();
    let profile_ok = match vk {
        Some(key) => key.validate_registered_for_desc(desc),
        None => profile.validate_registered(desc),
    };
    if !profile_ok || !desc.validate_no_wrap(w_pub) {
        let mut t = empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64());
        t.sig_verify_s = sig_verify_s;
        return (false, t);
    }
    let (w_in, h_in, ch_in) = desc.input_dims();
    let cam = &profile.camera;
    if cam_msg.camera_profile_id != cam.id
        || cam_msg.camera_digest != cam.camera_digest
        || cam_msg.pixel_format != cam.pixel_format
        || (cam_msg.width as usize) != w_in
        || (cam_msg.height as usize) != h_in
        || (cam_msg.channels as usize) != ch_in
        || (cam_msg.m_v as usize) != cam.params.m
        || (cam_msg.r_v as usize) != cam.params.r
        || cam_msg.u_v.len() != cam.params.kappa2
        || !cam_msg.u_v.iter().all(is_canonical_rq)
    {
        let mut t = empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64());
        t.sig_verify_s = sig_verify_s;
        return (false, t);
    }
    let cam_msg_digest = cam_msg.digest();
    let dec_t0 = Instant::now();
    let Some(proof) = CompressedEditProof::from_bytes(proof_bytes, profile, desc) else {
        let mut t = empty_edit_verify_timings(
            dec_t0.elapsed().as_secs_f64(),
            total_t0.elapsed().as_secs_f64(),
        );
        t.sig_verify_s = sig_verify_s;
        return (false, t);
    };
    let decode_s = dec_t0.elapsed().as_secs_f64();
    let (ok, mut timings) = verify_edit_compressed_struct_inner(
        &cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        vk,
        &cam_msg.u_v,
        desc,
        w_pub,
        &proof,
        threads,
    );
    timings.sig_verify_s = sig_verify_s;
    timings.decode_s = decode_s;
    timings.total_s = total_t0.elapsed().as_secs_f64();
    (ok, timings)
}

/// Top-level authenticated application verifier using a precomputed [`VerifierKey`] with explicit
/// thread count and timings.
///
/// Accepts the exact same set of `(cam_msg, camera_pk, camera_sig, desc, w_pub, proof_bytes)`
/// tuples as [`verify_edit_compressed_with_timings`] while reusing the precomputed biases, keys,
/// and NTT matrices in `vk`.
#[allow(clippy::too_many_arguments)]
pub fn verify_edit_compressed_with_key_timings(
    vk: &VerifierKey,
    cam_msg: &CameraSignedMsg,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    verify_edit_compressed_auth_inner(
        &vk.profile,
        Some(vk),
        cam_msg,
        camera_pk,
        camera_sig,
        desc,
        w_pub,
        proof_bytes,
        threads,
    )
}

/// Top-level authenticated application verifier using a precomputed [`VerifierKey`] and default
/// thread count. Accepts the exact same proofs as [`verify_edit_compressed`].
pub fn verify_edit_compressed_with_key(
    vk: &VerifierKey,
    cam_msg: &CameraSignedMsg,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
) -> bool {
    verify_edit_compressed_with_key_timings(
        vk,
        cam_msg,
        camera_pk,
        camera_sig,
        desc,
        w_pub,
        proof_bytes,
        default_threads(),
    )
    .0
}

/// Top-level authenticated application verifier for compressed proofs of any canonical edit
/// (`Crop`, `Grayscale`, `BoxBlur`, `Resize`) with explicit thread count and timings.
///
/// Enforces the complete camera-authentication and split-registry boundary:
/// 1. First (before anything else), verifies `camera_sig` against `camera_pk` over the canonical
///    encoding of `cam_msg` with ML-DSA-65 under [`mldsa::CAMERA_SIG_CTX`].
/// 2. Validates that `profile` and its compatible `profile.camera` are in the trusted production
///    registries (`profile.validate_registered(desc)`) and admit `desc`.
/// 3. Validates `desc.validate_no_wrap(w_pub)`.
/// 4. Explicitly cross-checks `cam_msg` (`camera_profile_id`, `camera_digest`, `pixel_format`,
///    `width`, `height`, `channels`, `m_v`, `r_v`, canonical `u_v`) against `profile.camera` and
///    `desc.input_dims()`.
/// 5. Strictly decodes `proof_bytes` against `profile` and verifies the proof with the
///    Fiat--Shamir transcript initialized from `cam_msg.digest()` followed by `profile.edit_digest`.
#[allow(clippy::too_many_arguments)]
pub fn verify_edit_compressed_with_timings(
    profile: &EditProfile,
    cam_msg: &CameraSignedMsg,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    verify_edit_compressed_auth_inner(
        profile,
        None,
        cam_msg,
        camera_pk,
        camera_sig,
        desc,
        w_pub,
        proof_bytes,
        threads,
    )
}

/// Top-level authenticated application verifier for compressed edit proofs using default threads.
pub fn verify_edit_compressed(
    profile: &EditProfile,
    cam_msg: &CameraSignedMsg,
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
) -> bool {
    verify_edit_compressed_with_timings(
        profile,
        cam_msg,
        camera_pk,
        camera_sig,
        desc,
        w_pub,
        proof_bytes,
        default_threads(),
    )
    .0
}

/// Low-level relation verifier on an already-decoded `CompressedEditProof` under a caller-supplied
/// `EditProfile` (explicit thread count).
///
/// **Does NOT authenticate the camera source, signature, or trusted profile registry** (though
/// `camera_pk` and `camera_sig` are absorbed into the Fiat--Shamir transcript).
/// Use [`verify_edit_compressed`] at the application boundary.
#[allow(clippy::too_many_arguments)]
pub fn verify_edit_relation_unauthenticated_struct(
    profile: &EditProfile,
    u_v: &[Rq],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof: &CompressedEditProof,
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    let total_t0 = Instant::now();
    if !profile.validate(desc) {
        return (false, empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64()));
    }
    let Some(cam_msg_digest) = CameraSignedMsg::digest_from_edit_parts(&profile.camera, desc, u_v)
    else {
        return (false, empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64()));
    };
    verify_edit_compressed_struct_inner(
        &cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        None,
        u_v,
        desc,
        w_pub,
        proof,
        threads,
    )
}

/// Low-level relation verifier decoding raw bytes under a caller-supplied `EditProfile`
/// (explicit thread count and timings).
///
/// **Does NOT authenticate the camera source, signature, or trusted profile registry** (though
/// `camera_pk` and `camera_sig` are absorbed into the Fiat--Shamir transcript).
/// Use [`verify_edit_compressed_with_timings`] at the application boundary.
#[allow(clippy::too_many_arguments)]
pub fn verify_edit_relation_unauthenticated_timings(
    profile: &EditProfile,
    u_v: &[Rq],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
    threads: usize,
) -> (bool, CompressedEditVerifyTimings) {
    let total_t0 = Instant::now();
    if !profile.validate(desc) {
        return (false, empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64()));
    }
    let Some(cam_msg_digest) = CameraSignedMsg::digest_from_edit_parts(&profile.camera, desc, u_v)
    else {
        return (false, empty_edit_verify_timings(0.0, total_t0.elapsed().as_secs_f64()));
    };
    let dec_t0 = Instant::now();
    let Some(proof) = CompressedEditProof::from_bytes(proof_bytes, profile, desc) else {
        return (
            false,
            empty_edit_verify_timings(
                dec_t0.elapsed().as_secs_f64(),
                total_t0.elapsed().as_secs_f64(),
            ),
        );
    };
    let decode_s = dec_t0.elapsed().as_secs_f64();
    let (ok, mut timings) = verify_edit_compressed_struct_inner(
        &cam_msg_digest,
        camera_pk,
        camera_sig,
        profile,
        None,
        u_v,
        desc,
        w_pub,
        &proof,
        threads,
    );
    timings.decode_s = decode_s;
    timings.total_s = total_t0.elapsed().as_secs_f64();
    (ok, timings)
}

/// Low-level relation verifier decoding raw bytes under a caller-supplied `EditProfile`
/// (default threads).
///
/// **Does NOT authenticate the camera source, signature, or trusted profile registry** (though
/// `camera_pk` and `camera_sig` are absorbed into the Fiat--Shamir transcript).
/// Use [`verify_edit_compressed`] at the application boundary.
pub fn verify_edit_relation_unauthenticated(
    profile: &EditProfile,
    u_v: &[Rq],
    camera_pk: &mldsa::PublicKey,
    camera_sig: &mldsa::Signature,
    desc: &EditDesc,
    w_pub: &[u8],
    proof_bytes: &[u8],
) -> bool {
    verify_edit_relation_unauthenticated_timings(
        profile,
        u_v,
        camera_pk,
        camera_sig,
        desc,
        w_pub,
        proof_bytes,
        default_threads(),
    )
    .0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e2e::{apply_crop, default_params_for_image, pack_image, prove_crop, verify_crop};
    use crate::jl::witness_l2_sq;
    use crate::ring::splitmix64;

    fn sample_image(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len).map(|_| (splitmix64(&mut seed) >> 56) as u8).collect()
    }

    #[test]
    fn root_witness_layout_and_frozen_n0_beta0_formulas() {
        // Frozen 30 MP crop profiles:
        // Profile (a): kappa=12, kappa_bv=5, kappa_dw=6, m=8192, r=172, beta_2_v=185_280_141
        assert_eq!(crop_root_witness_len(12, 172, 8192), 38_400);
        assert_eq!(crop_root_row_count(12, 5, 6), 31);
        assert_eq!(crop_root_beta0(12, 172, 8192, 1024, 185_280_141), 439_766);

        // Profile (b): kappa=18, kappa_bv=6, kappa_dw=6, m=8192, r=172, beta_2_v=185_280_141
        assert_eq!(crop_root_witness_len(18, 172, 8192), 46_656);
        assert_eq!(crop_root_row_count(18, 6, 6), 38);
        assert_eq!(crop_root_beta0(18, 172, 8192, 1024, 185_280_141), 449_501);

        // Real small 64x48 RGB crop proof from e2e::prove_crop.
        let rect = CropRect::new(64, 48, 3, 12, 9, 32, 24);
        let params = default_params_for_image(&rect, 4, 5, 0xA0_1111, 0xB0_2222);
        let v = sample_image(rect.input_len().unwrap(), 0x1234_5678);
        let w_pub = apply_crop(&v, &rect);
        let f = pack_image(&v, &params);
        let (u, t) = greyhound::commit(&params, &f);
        let proof = prove_crop(&params, &f, &u, &t, &rect);
        assert!(verify_crop(&params, &u, &rect, &w_pub, &proof));

        let ext = extract_root_witness_from_e2e_proof(
            &params,
            &u,
            &rect,
            &w_pub,
            &proof,
            CROP_Z_SPLIT_BASE,
        )
        .expect("extraction from honest e2e proof must succeed");
        assert!(ext.header_valid);
        assert_eq!(
            ext.witness.y0.len(),
            crop_root_witness_len(params.kappa, params.r, params.m)
        );

        // Verify affine recentering G_{256,8}(t_centered) + b_256 == t.
        let b256 = b_256_rq();
        let tc = ext.witness.t_centered();
        for i in 0..params.r {
            for a in 0..params.kappa {
                let off = (i * params.kappa + a) * BYTE_DIGITS;
                let rec = decomp::recompose(&tc[off..off + BYTE_DIGITS], BYTE_LOG_BASE).add(&b256);
                assert_eq!(rec.0, proof.t[i][a].0, "t recentering mismatch at ({i},{a})");
            }
        }

        // Verify balanced base-256 recomposition of w_hat == w_evals in (s, i, d) order.
        let wh = ext.witness.w_hat();
        for s in 0..4 {
            for i in 0..params.r {
                let off = (s * params.r + i) * BYTE_DIGITS;
                let rec = decomp::recompose(&wh[off..off + BYTE_DIGITS], BYTE_LOG_BASE);
                assert_eq!(rec.0, proof.w_evals[s][i].0, "w_hat mismatch at ({s},{i})");
            }
        }

        // Verify split z0 + 1024 * z1 == z.
        for j in 0..params.m {
            let rec_z = decomp::recompose_z(
                &ext.witness.z0()[j],
                &ext.witness.z1()[j],
                CROP_Z_SPLIT_BASE,
            );
            assert_eq!(rec_z, proof.z[j], "z split mismatch at j={j}");
        }

        // Verify root norm bound beta_0 holds on honest witness.
        let beta_2_v = params.beta_sq.isqrt() as u64;
        let beta0 = crop_root_beta0(params.kappa, params.r, params.m, CROP_Z_SPLIT_BASE, beta_2_v);
        assert!(witness_l2_sq(&ext.witness.y0) <= (beta0 as u128) * (beta0 as u128));
    }

    /// Compute a SHAKE256 digest of `(num_vars, beta_l2, rows.len(), all rhs, all row.eval(v_t))`
    /// evaluated across 3 independent random witness vectors `v_0, v_1, v_2`.
    fn relation_action_digest(rel: &LinearRelation, probe_seed: u64) -> [u8; 32] {
        let mut st = probe_seed;
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-rel-action-digest-v2");
        xof.absorb(&(rel.num_vars as u64).to_le_bytes());
        xof.absorb(&rel.beta_l2.to_le_bytes());
        xof.absorb(&(rel.rows.len() as u64).to_le_bytes());
        xof.absorb(&(rel.ct_rows.len() as u64).to_le_bytes());
        for row in &rel.rows {
            for c in &row.rhs.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
        for _ in 0..3 {
            let v: Vec<[i16; D]> = (0..rel.num_vars)
                .map(|_| {
                    let mut p = [0i16; D];
                    for c in &mut p {
                        *c = ((splitmix64(&mut st) % 1025) as i64 - 512) as i16;
                    }
                    p
                })
                .collect();
            for row in &rel.rows {
                let val = row.eval(&v);
                for c in &val.0 {
                    xof.absorb(&c.0.to_le_bytes());
                }
            }
        }
        let mut out = [0u8; 32];
        xof.squeeze(&mut out);
        out
    }

    #[test]
    fn honest_crop_root_satisfies_relation_and_counts() {
        let rect = CropRect::new(64, 48, 3, 12, 9, 32, 24);
        let v = sample_image(rect.input_len().unwrap(), 0x2468_ACE0);
        let w_pub = apply_crop(&v, &rect);

        // 1. Small ranks (kappa=4, kappa2=5, kappa_dw=6 -> 23 rows, N_0 = 608)
        //    via BOTH e2e::prove_crop and succinct prove_crop_root.
        let params = default_params_for_image(&rect, 4, 5, 0xA0_1111, 0xB0_2222);
        let cfg = CropRootConfig::for_params(&params, DEFAULT_KAPPA_DW, 0xD0_3333, CROP_Z_SPLIT_BASE);
        let f = pack_image(&v, &params);
        let (u, t) = greyhound::commit(&params, &f);

        // Path A: from real uncompressed e2e::prove_crop
        let proof = prove_crop(&params, &f, &u, &t, &rect);
        assert!(verify_crop(&params, &u, &rect, &w_pub, &proof));
        let (header_ok, rel0_e2e, y0_e2e, _vw, _yv, rho_e2e, _cv) =
            compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &proof)
                .expect("compile_root_from_e2e_proof must succeed");
        assert!(header_ok);
        assert_eq!(y0_e2e.len(), crop_root_witness_len(params.kappa, params.r, params.m));
        assert_eq!(rel0_e2e.num_vars, y0_e2e.len());
        assert_eq!(rel0_e2e.rows.len(), crop_root_row_count(params.kappa, params.kappa2, cfg.kappa_dw));
        assert!(rel0_e2e.ct_rows.is_empty());
        assert!(rel0_e2e.check_witness(&y0_e2e));

        // Explicitly confirm the O(1) w_bias identity: sum_j bins[s][j] == g_rq4.c[s].
        let (_bout, bins) = build_ring_eval_vectors_fq4(&rho_e2e, params.m, params.r);
        let g_rq4 = build_g_rq4(&rho_e2e[0..6]);
        for s in 0..4 {
            let mut sum_bin = Rq::zero();
            for bj in &bins[s] {
                sum_bin = sum_bin.add(bj);
            }
            assert_eq!(sum_bin.0, g_rq4.c[s].0, "sum_j bins[{s}][j] must equal g[{s}]");
        }

        // Path B: succinct prove_crop_root -> public-data-only verify_crop_root_header
        let (header, rel0_p, y0_p, _tr_p) =
            prove_crop_root(&params, &cfg, &f, &u, &t, &rect).unwrap();
        assert_eq!(y0_p.len(), crop_root_witness_len(params.kappa, params.r, params.m));
        assert_eq!(rel0_p.rows.len(), 23);
        assert!(rel0_p.check_witness(&y0_p));
        let (rel0_v, _tr_v) = verify_crop_root_header(&params, &cfg, &u, &rect, &w_pub, &header)
            .expect("honest crop root header must verify");
        assert!(rel0_p == rel0_v);
        assert!(rel0_v.check_witness(&y0_p));

        // 2. Profile (a) ranks (12, 5, 6 -> 31 rows) and Profile (b) ranks (18, 6, 6 -> 38 rows)
        //    on the same 64x48 RGB image (m=16, r=9).
        for &(kappa, kappa2, expected_rows, expected_n0) in &[
            (12usize, 5usize, 31usize, crop_root_witness_len(12, 9, 16)),
            (18usize, 6usize, 38usize, crop_root_witness_len(18, 9, 16)),
        ] {
            let p_prof = default_params_for_image(&rect, kappa, kappa2, 0xA0_5555, 0xB0_6666);
            let cfg_prof =
                CropRootConfig::for_params(&p_prof, DEFAULT_KAPPA_DW, 0xD0_7777, CROP_Z_SPLIT_BASE);
            let (u_prof, t_prof) = greyhound::commit(&p_prof, &f);
            let (hdr, r_p, y_p, _) =
                prove_crop_root(&p_prof, &cfg_prof, &f, &u_prof, &t_prof, &rect).unwrap();
            assert_eq!(r_p.rows.len(), expected_rows);
            assert_eq!(y_p.len(), expected_n0);
            assert!(r_p.check_witness(&y_p));
            let (r_v, _) =
                verify_crop_root_header(&p_prof, &cfg_prof, &u_prof, &rect, &w_pub, &hdr)
                    .expect("profile root header must verify");
            assert!(r_p == r_v);
        }
    }

    #[test]
    fn root_relation_equivalent_to_uncompressed_verifier_on_tampered_proofs() {
        let rect = CropRect::new(64, 48, 3, 12, 9, 32, 24);
        let params = default_params_for_image(&rect, 4, 5, 0xA0_1111, 0xB0_2222);
        let cfg = CropRootConfig::for_params(&params, DEFAULT_KAPPA_DW, 0xD0_3333, CROP_Z_SPLIT_BASE);
        let v = sample_image(rect.input_len().unwrap(), 0x5555_AAAA);
        let w_pub = apply_crop(&v, &rect);
        let f = pack_image(&v, &params);
        let (u, t) = greyhound::commit(&params, &f);
        let proof = prove_crop(&params, &f, &u, &t, &rect);

        // Honest baseline passes both uncompressed verifier and root relation.
        assert!(verify_crop(&params, &u, &rect, &w_pub, &proof));
        let (honest_hdr_ok, honest_rel, honest_y0, honest_vw, honest_yv, honest_rho, honest_cv) =
            compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &proof)
                .expect("honest compile must succeed");
        assert!(honest_hdr_ok);
        assert!(honest_rel.check_witness(&honest_y0));

        // Helper: for any tampered (w_test, proof_test), verify_crop rejects AND the root
        // compilation either aborts or fails header_ok / rel.check_witness(&y0).
        let assert_both_reject = |w_test: &[u8], bad_proof: &CropProof, label: &str| {
            assert!(!verify_crop(&params, &u, &rect, w_test, bad_proof), "{label}: e2e must reject");
            if let Some((hdr_ok, rel_bad, y_bad, _, _, _, _)) =
                compile_root_from_e2e_proof(&params, &cfg, &u, &rect, w_test, bad_proof)
            {
                assert!(
                    !hdr_ok || !rel_bad.check_witness(&y_bad),
                    "{label}: root relation unexpectedly accepted tampered proof"
                );
            }
        };

        // 1. Tampered t: breaks Row 1 (B_v * t_c) and Row 3 (A_0 * z); check_witness must fail directly.
        {
            let mut bad = proof.clone();
            bad.t[3][1].0[11] = bad.t[3][1].0[11].add(F::ONE);
            assert_both_reject(&w_pub, &bad, "tampered t");
            let (_, rel_bad, y_bad, _, _, _, _) =
                compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &bad).unwrap();
            assert!(!rel_bad.check_witness(&y_bad), "tampered t must fail check_witness");
        }

        // 2a. Tampered w_evals (non-constant coeff): breaks Row 4 directly.
        {
            let mut bad = proof.clone();
            bad.w_evals[2][4].0[7] = bad.w_evals[2][4].0[7].add(F::ONE);
            assert_both_reject(&w_pub, &bad, "tampered w non-ct");
            let (_, rel_bad, y_bad, _, _, _, _) =
                compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &bad).unwrap();
            assert!(!rel_bad.check_witness(&y_bad), "tampered w non-ct must fail check_witness");
            // Also check against fixed honest relation (breaks Rows 2, 4, 5).
            assert!(!honest_rel.check_witness(&y_bad));
        }

        // 2b. Tampered w_evals (constant coeff): breaks header ct check AND check_witness.
        {
            let mut bad = proof.clone();
            bad.w_evals[0][0].0[0] = bad.w_evals[0][0].0[0].add(F::ONE);
            assert_both_reject(&w_pub, &bad, "tampered w ct");
            let (hdr_ok, rel_bad, y_bad, _, _, _, _) =
                compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &bad).unwrap();
            assert!(!hdr_ok);
            assert!(!rel_bad.check_witness(&y_bad));
        }

        // 3. Tampered z (single-coeff linear violation): breaks Rows 3 and 4 directly.
        {
            let mut bad = proof.clone();
            bad.z[5][13] += 1;
            assert_both_reject(&w_pub, &bad, "tampered z linear");
            let (_, rel_bad, y_bad, _, _, _, _) =
                compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &bad).unwrap();
            assert!(!rel_bad.check_witness(&y_bad), "tampered z must fail check_witness");
        }

        // 4. Tampered z (norm violation exceeding beta_0 while still fitting i16 split):
        //    +2_000_000 per coord shifts z1 by ~1953 -> ||z1||_2 ~ 62_500 > beta_0 (~29_565).
        {
            let mut bad = proof.clone();
            for poly in &mut bad.z {
                for coeff in poly.iter_mut() {
                    *coeff += 2_000_000;
                }
            }
            assert_both_reject(&w_pub, &bad, "tampered z norm");
            let (_, rel_bad, y_bad, _, _, _, _) =
                compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &bad).unwrap();
            assert!(witness_l2_sq(&y_bad) > (cfg.beta_0 as u128) * (cfg.beta_0 as u128));
            assert!(!rel_bad.check_witness(&y_bad));

            // Pure norm rejection with all linear equations still satisfied:
            let mut rel_tight = honest_rel.clone();
            rel_tight.beta_l2 = (witness_l2_sq(&honest_y0).isqrt() as u64).saturating_sub(1);
            assert!(rel_tight.check_linear_only(&honest_y0));
            assert!(!rel_tight.check_witness(&honest_y0));
        }

        // 5. Changed output pixel w_pub: rejected by verify_crop, compile_root_from_e2e_proof,
        //    and verify_crop_root_header.
        {
            let mut bad_w = w_pub.clone();
            bad_w[17] ^= 1;
            assert_both_reject(&bad_w, &proof, "changed output pixel");

            let (hdr, _, _, _) = prove_crop_root(&params, &cfg, &f, &u, &t, &rect).unwrap();
            assert!(verify_crop_root_header(&params, &cfg, &u, &rect, &bad_w, &hdr).is_none());
        }

        // 6. Wrong claimed value:
        //    (a) mutating sumcheck.claim fails verify_crop and sumcheck verification;
        //    (b) mutating y_v to a wrong target breaks Row 5 directly on honest_y0.
        {
            let mut bad_claim = proof.clone();
            bad_claim.sumcheck.claim = bad_claim.sumcheck.claim.add(Fq4::ONE);
            assert_both_reject(&w_pub, &bad_claim, "wrong sumcheck claim");
            assert!(
                !compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &bad_claim)
                    .is_some_and(|(hdr_ok, ..)| hdr_ok)
            );

            let mut bad_yv = honest_yv;
            bad_yv.c[0].0[0] = bad_yv.c[0].0[0].add(F::ONE);
            let rel_bad_yv = compile_root_relation_crop(
                &params,
                &cfg,
                &u,
                &honest_vw,
                &bad_yv,
                &honest_rho,
                &honest_cv,
            );
            assert!(!rel_bad_yv.check_witness(&honest_y0), "forged y_v must fail Row 5");
        }
    }

    #[test]
    fn prover_and_verifier_compile_identical_root_relations_by_random_probe_digest() {
        let rect = CropRect::new(64, 48, 3, 10, 7, 32, 24);
        let params = default_params_for_image(&rect, 4, 5, 0xA0_4242, 0xB0_4343);
        let cfg = CropRootConfig::for_params(&params, DEFAULT_KAPPA_DW, 0xD0_4444, CROP_Z_SPLIT_BASE);
        let v = sample_image(rect.input_len().unwrap(), 0x7777_8888);
        let w_pub = apply_crop(&v, &rect);
        let f = pack_image(&v, &params);
        let (u, t) = greyhound::commit(&params, &f);

        // 1. Succinct compressed path: prover vs public-data-only verifier.
        let (header, rel_p, y0_p, _) = prove_crop_root(&params, &cfg, &f, &u, &t, &rect).unwrap();
        let (rel_v, _) = verify_crop_root_header(&params, &cfg, &u, &rect, &w_pub, &header)
            .expect("verifier header check must pass");
        assert!(rel_p == rel_v);
        assert_eq!(
            relation_action_digest(&rel_p, 0x1111_2222),
            relation_action_digest(&rel_v, 0x1111_2222)
        );
        assert!(rel_v.check_witness(&y0_p));

        // 2. Uncompressed e2e path: prover compilation vs public-data-only verifier re-derivation.
        let proof = prove_crop(&params, &f, &u, &t, &rect);
        let (hdr_ok, rel_e2e_p, y0_e2e, vw, yv, rho_p, cv_p) =
            compile_root_from_e2e_proof(&params, &cfg, &u, &rect, &w_pub, &proof).unwrap();
        assert!(hdr_ok);

        // Re-derive rho strictly from public inputs + proof.sumcheck.
        let (ell_v, ell_w) = validate_crop_geometry(&params, &rect).unwrap();
        let mut tr_v = init_e2e_transcript(&params, &u, &rect, &w_pub, ell_v, ell_w);
        let _tau_v = tr_v.challenge_vec_fq4(b"tau_w", ell_w);
        let (_, rho_v) = verify_sumcheck_ext(&proof.sumcheck, ell_v, &mut tr_v).unwrap();
        assert_eq!(rho_p, rho_v);
        let rel_e2e_v = compile_root_relation_crop(&params, &cfg, &u, &vw, &yv, &rho_v, &cv_p);
        assert!(rel_e2e_p == rel_e2e_v);
        assert_eq!(
            relation_action_digest(&rel_e2e_p, 0x3333_4444),
            relation_action_digest(&rel_e2e_v, 0x3333_4444)
        );
        assert!(rel_e2e_v.check_witness(&y0_e2e));
    }

    #[test]
    fn one_fold_applied_to_real_crop_root() {
        use crate::challenge::CHALLENGE_OP_NORM_MAX;
        use crate::fold::{prove_fold, verify_fold, LevelParams};
        use crate::rel::derive_matrix_seed;

        let pp_seed = [0x42u8; 32];
        let rect = CropRect::new(64, 48, 3, 12, 9, 32, 24);
        let seed_a = derive_matrix_seed(&pp_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&pp_seed, 0, b"cam_Bv");
        let seed_dw = derive_matrix_seed(&pp_seed, 0, b"ed_Dw");

        let params = default_params_for_image(&rect, 4, 5, seed_a, seed_b);
        let cfg = CropRootConfig::for_params(&params, DEFAULT_KAPPA_DW, seed_dw, CROP_Z_SPLIT_BASE);
        let v = sample_image(rect.input_len().unwrap(), 0xFEED_FACE);
        let w_pub = apply_crop(&v, &rect);
        let f = pack_image(&v, &params);
        let (u, t) = greyhound::commit(&params, &f);

        // 1. Succinct root header -> fold::prove_fold / fold::verify_fold over shared transcript.
        let (header, rel0_p, y0_p, mut tr_p) =
            prove_crop_root(&params, &cfg, &f, &u, &t, &rect).unwrap();
        let (rel0_v, mut tr_v) = verify_crop_root_header(&params, &cfg, &u, &rect, &w_pub, &header)
            .expect("honest crop header must verify");
        assert!(rel0_p == rel0_v);
        assert!(rel0_p.check_witness(&y0_p));
        assert_eq!(y0_p.len(), 608);

        let mut lvl1 = LevelParams::with_internal_digits(
            4,
            4,
            3,
            3,
            derive_matrix_seed(&pp_seed, 1, b"fold_A"),
            derive_matrix_seed(&pp_seed, 1, b"fold_B"),
            derive_matrix_seed(&pp_seed, 1, b"fold_D"),
            Some(2048),
            0,
        );
        lvl1.beta_out = lvl1.deterministic_beta_out(
            rel0_p.num_vars,
            rel0_p.beta_l2,
            CHALLENGE_OP_NORM_MAX,
        );
        // N_1 = 2 * ceil(608 / 4) + 6 * 4 * 4 + 3 * 4 * 5 = 304 + 96 + 60 = 460
        assert_eq!(lvl1.next_witness_len(608), 460);

        let (fold_proof, rel1_p, y1) = prove_fold(&rel0_p, &y0_p, &lvl1, &mut tr_p);
        let rel1_v = verify_fold(&rel0_v, &lvl1, &fold_proof, &mut tr_v)
            .expect("level-1 fold over real crop root must verify");
        assert!(rel1_p == rel1_v);
        assert_eq!(
            relation_action_digest(&rel1_p, 0x9090_A0A0),
            relation_action_digest(&rel1_v, 0x9090_A0A0)
        );
        assert_eq!(y1.len(), 460);
        assert_eq!(rel1_v.rows.len(), lvl1.next_row_count());
        assert!(rel1_p.check_witness(&y1));
        assert!(rel1_v.check_witness(&y1));

        // 2. Real e2e::prove_crop root -> fold::prove_fold / fold::verify_fold.
        let proof = prove_crop(&params, &f, &u, &t, &rect);
        assert!(verify_crop(&params, &u, &rect, &w_pub, &proof));
        let ext = extract_root_witness_from_e2e_proof(
            &params,
            &u,
            &rect,
            &w_pub,
            &proof,
            cfg.split_base,
        )
        .unwrap();
        assert!(ext.header_valid);
        let vw = commit_w_hat(cfg.seed_dw, cfg.kappa_dw, ext.witness.w_hat());
        let rel0_e2e = compile_root_relation_crop(
            &params,
            &cfg,
            &u,
            &vw,
            &ext.y_v,
            &ext.rho,
            &ext.c_v,
        );
        assert!(rel0_e2e.check_witness(&ext.witness.y0));

        let mut tr_e2e_p = ext.tr_after_sumcheck.clone();
        let mut tr_e2e_v = ext.tr_after_sumcheck;
        let (fold_proof_e2e, rel1_e2e_p, y1_e2e) =
            prove_fold(&rel0_e2e, &ext.witness.y0, &lvl1, &mut tr_e2e_p);
        let rel1_e2e_v = verify_fold(&rel0_e2e, &lvl1, &fold_proof_e2e, &mut tr_e2e_v)
            .expect("level-1 fold over e2e crop root must verify");
        assert!(rel1_e2e_p == rel1_e2e_v);
        assert_eq!(y1_e2e.len(), 460);
        assert!(rel1_e2e_v.check_witness(&y1_e2e));
    }

    #[test]
    fn compressed_crop_completeness_sizes_and_byte_roundtrip() {
        let pp_seed = [0x55u8; 32];
        let cases = [
            (
                EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 },
                0x1010u64,
            ),
            (
                EditDesc::Crop { w_in: 17, h_in: 13, channels: 3, x0: 5, y0: 4, cw: 7, ch: 5 },
                0x2020u64,
            ),
            (
                EditDesc::Crop { w_in: 64, h_in: 48, channels: 1, x0: 31, y0: 23, cw: 1, ch: 1 },
                0x3030u64,
            ),
            (
                EditDesc::Crop { w_in: 96, h_in: 64, channels: 3, x0: 24, y0: 16, cw: 48, ch: 32 },
                0x4040u64,
            ),
        ];

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x55u8; mldsa::SEED_BYTES]);
        for &(desc, img_seed) in &cases {
            let prof = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);
            let v = sample_image(desc.input_len().unwrap(), img_seed);
            let f = pack_image(&v, prof.params_v());
            let (u, t) = greyhound::commit(prof.params_v(), &f);
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);

            let (w_pub, proof) =
                prove_edit_compressed(&prof, &f, &u, &t, &cam_pk, &cam_sig, &desc).unwrap();
            let bytes = proof.to_bytes(&prof);

            let expected_sz = prof.expected_proof_size(&desc).unwrap();
            let actual_sz = proof.size_breakdown(&prof);
            assert_eq!(actual_sz, expected_sz);
            assert_eq!(bytes.len(), expected_sz.total_bytes);

            let decoded = CompressedEditProof::from_bytes(&bytes, &prof, &desc)
                .expect("canonical round-trip decode must succeed");
            assert!(decoded == proof);

            assert!(verify_edit_relation_unauthenticated(
                &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));
        }
    }

    #[test]
    fn compressed_crop_rejects_statement_header_fold_and_terminal_tampering() {
        let pp_seed = [0x66u8; 32];
        let desc = EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 };
        let prof = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);
        assert!(!prof.schedule.levels.is_empty());

        let v = sample_image(desc.input_len().unwrap(), 0x8888_4444);
        let f = pack_image(&v, prof.params_v());
        let (u, t) = greyhound::commit(prof.params_v(), &f);
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x66u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        let (w_pub, proof) =
            prove_edit_compressed(&prof, &f, &u, &t, &cam_pk, &cam_sig, &desc).unwrap();
        let bytes = proof.to_bytes(&prof);
        assert!(verify_edit_relation_unauthenticated(
            &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
        ));

        // 1. Statement-level rejections.
        {
            let mut bad_w = w_pub.clone();
            bad_w[23] ^= 1;
            assert!(!verify_edit_relation_unauthenticated(
                &prof, &u, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
            ));
        }
        {
            let shifted =
                EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 13, y0: 9, cw: 32, ch: 24 };
            assert!(!verify_edit_relation_unauthenticated(
                &prof, &u, &cam_pk, &cam_sig, &shifted, &w_pub, &bytes
            ));
        }
        {
            let mut v2 = v.clone();
            v2[0] ^= 1;
            let f2 = pack_image(&v2, prof.params_v());
            let (u2, _) = greyhound::commit(prof.params_v(), &f2);
            assert!(!verify_edit_relation_unauthenticated(
                &prof, &u2, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));
        }
        {
            let mut u_bad = u.clone();
            u_bad[0].0[0] = u_bad[0].0[0].add(F::ONE);
            assert!(!verify_edit_relation_unauthenticated(
                &prof, &u_bad, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));
        }

        let assert_mutated_rejects = |mutated: &CompressedEditProof, label: &str| {
            let b = mutated.to_bytes(&prof);
            assert!(
                !verify_edit_relation_unauthenticated(
                    &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &b
                ),
                "{label}: tampered proof must be rejected"
            );
        };

        // 2. Header field tampers.
        {
            let mut p = proof.clone();
            p.header.sc1.claim = p.header.sc1.claim.add(Fq4::ONE);
            assert_mutated_rejects(&p, "sc1.claim");
        }
        {
            let mut p = proof.clone();
            p.header.sc1.round_polys[0][1] = p.header.sc1.round_polys[0][1].add(Fq4::ONE);
            assert_mutated_rejects(&p, "sc1.round_polys[0][1]");
        }
        {
            let mut p = proof.clone();
            let last = p.header.sc1.round_polys.len() - 1;
            p.header.sc1.round_polys[last][1] = p.header.sc1.round_polys[last][1].add(Fq4::ONE);
            assert_mutated_rejects(&p, "sc1.round_polys[last][1]");
        }
        {
            let mut p = proof.clone();
            p.header.v_w[0].0[3] = p.header.v_w[0].0[3].add(F::ONE);
            assert_mutated_rejects(&p, "header.v_w");
        }
        {
            let mut p = proof.clone();
            p.header.y_v.c[0].0[0] = p.header.y_v.c[0].0[0].add(F::ONE);
            assert_mutated_rejects(&p, "header.y_v ct");
        }
        {
            let mut p = proof.clone();
            p.header.y_v.c[2].0[5] = p.header.y_v.c[2].0[5].add(F::ONE);
            assert_mutated_rejects(&p, "header.y_v non-ct");
        }

        // 3. Every field of every non-terminal level proof tampered.
        for lvl_idx in 0..proof.folds.len() {
            {
                let mut p = proof.clone();
                p.folds[lvl_idx].u1[0].0[0] = p.folds[lvl_idx].u1[0].0[0].add(F::ONE);
                assert_mutated_rejects(&p, "fold.u1");
            }
            for iota in 0..JL_MAPS {
                let mut p = proof.clone();
                p.folds[lvl_idx].nonces[iota] = p.folds[lvl_idx].nonces[iota].wrapping_add(1);
                assert_mutated_rejects(&p, "fold.nonces");

                let mut p2 = proof.clone();
                p2.folds[lvl_idx].p_jl[iota][0] = if p2.folds[lvl_idx].p_jl[iota][0] > 0 {
                    p2.folds[lvl_idx].p_jl[iota][0] - 1
                } else {
                    p2.folds[lvl_idx].p_jl[iota][0] + 1
                };
                assert_mutated_rejects(&p2, "fold.p_jl");
            }
            {
                let mut p = proof.clone();
                p.folds[lvl_idx].b_lifts[0].0[0] = p.folds[lvl_idx].b_lifts[0].0[0].add(F::ONE);
                assert_mutated_rejects(&p, "fold.b_lifts ct");
            }
            {
                let mut p = proof.clone();
                p.folds[lvl_idx].b_lifts[1].0[4] = p.folds[lvl_idx].b_lifts[1].0[4].add(F::ONE);
                assert_mutated_rejects(&p, "fold.b_lifts non-ct");
            }
            {
                let mut p = proof.clone();
                p.folds[lvl_idx].u2[0].0[0] = p.folds[lvl_idx].u2[0].0[0].add(F::ONE);
                assert_mutated_rejects(&p, "fold.u2");
            }
        }

        // 4. Every field of the terminal proof tampered.
        {
            let mut p = proof.clone();
            p.terminal.t_term[0][0].0[0] = p.terminal.t_term[0][0].0[0].add(F::ONE);
            assert_mutated_rejects(&p, "terminal.t_term");
        }
        {
            let mut p = proof.clone();
            p.terminal.nonces[0] = p.terminal.nonces[0].wrapping_add(1);
            assert_mutated_rejects(&p, "terminal.nonces");
        }
        {
            let mut p = proof.clone();
            p.terminal.p_jl[0][0] = if p.terminal.p_jl[0][0] > 0 {
                p.terminal.p_jl[0][0] - 1
            } else {
                p.terminal.p_jl[0][0] + 1
            };
            assert_mutated_rejects(&p, "terminal.p_jl");
        }
        {
            let mut p = proof.clone();
            p.terminal.b_lifts[2].0[0] = p.terminal.b_lifts[2].0[0].add(F::ONE);
            assert_mutated_rejects(&p, "terminal.b_lifts ct");
        }
        {
            let mut p = proof.clone();
            p.terminal.b_lifts[0].0[7] = p.terminal.b_lifts[0].0[7].add(F::ONE);
            assert_mutated_rejects(&p, "terminal.b_lifts non-ct");
        }
        {
            let mut p = proof.clone();
            p.terminal.h_polys[0].0[0] = p.terminal.h_polys[0].0[0].add(F::ONE);
            assert_mutated_rejects(&p, "terminal.h_polys diag");
        }
        {
            let mut p = proof.clone();
            p.terminal.h_polys[1].0[2] = p.terminal.h_polys[1].0[2].add(F::ONE);
            assert_mutated_rejects(&p, "terminal.h_polys off-diag");
        }
        {
            let mut p = proof.clone();
            p.terminal.z_term[0][0] = if p.terminal.z_term[0][0] > 0 {
                p.terminal.z_term[0][0] - 1
            } else {
                p.terminal.z_term[0][0] + 1
            };
            assert_mutated_rejects(&p, "terminal.z_term");
        }
        {
            let mut p = proof.clone();
            p.terminal.z_term[0][0] = (prof.schedule.terminal.beta_term_inf as i64) + 1;
            let (ok, _) = verify_edit_relation_unauthenticated_struct(
                &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &p, 1,
            );
            assert!(!ok, "terminal.z_term out-of-norm must reject");
        }
    }

    #[test]
    fn compressed_crop_rejects_malformed_and_non_canonical_bytes() {
        use crate::field::P;

        let pp_seed = [0x77u8; 32];
        let desc = EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 };
        let prof = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);
        let (ell_v, _) = validate_compressed_edit_geometry(prof.params_v(), None, 0, 0, &desc).unwrap();

        let v = sample_image(desc.input_len().unwrap(), 0x1122_9988);
        let f = pack_image(&v, prof.params_v());
        let (u, t) = greyhound::commit(prof.params_v(), &f);
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x77u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        let (w_pub, proof) =
            prove_edit_compressed(&prof, &f, &u, &t, &cam_pk, &cam_sig, &desc).unwrap();
        let bytes = proof.to_bytes(&prof);
        assert!(verify_edit_relation_unauthenticated(
            &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
        ));

        // Truncated (empty, -1 byte, -32 bytes).
        assert!(CompressedEditProof::from_bytes(&[], &prof, &desc).is_none());
        assert!(!verify_edit_relation_unauthenticated(
            &prof,
            &u,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &bytes[..bytes.len() - 1]
        ));
        assert!(!verify_edit_relation_unauthenticated(
            &prof,
            &u,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &bytes[..bytes.len() - 32]
        ));

        // Extended (+1 trailing zero byte).
        let mut extended = bytes.clone();
        extended.push(0u8);
        assert!(CompressedEditProof::from_bytes(&extended, &prof, &desc).is_none());
        assert!(!verify_edit_relation_unauthenticated(
            &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &extended
        ));

        // Non-canonical F(P) injected into sc1.claim, v_w, folds[0].u1, and terminal.t_term.
        let sz = proof.size_breakdown(&prof);
        let offsets = [
            0usize,                            // sc1.claim limb 0
            sz.sc1_bytes,                      // header.v_w[0] coeff 0
            sz.header_bytes,                   // folds[0].u1[0] coeff 0
            sz.header_bytes + sz.folds_bytes,  // terminal.t_term[0][0] coeff 0
        ];
        let p_bytes = P.to_le_bytes();
        for &off in &offsets {
            let mut bad = bytes.clone();
            bad[off..off + 8].copy_from_slice(&p_bytes);
            assert!(
                CompressedEditProof::from_bytes(&bad, &prof, &desc).is_none(),
                "non-canonical limb at offset {off} must fail decode"
            );
            assert!(
                !verify_edit_relation_unauthenticated(
                    &prof, &u, &cam_pk, &cam_sig, &desc, &w_pub, &bad
                ),
                "non-canonical limb at offset {off} must fail verify"
            );
        }
        assert_eq!(sz.sc1_bytes, 32 + ell_v * 64);
    }

    #[test]
    fn profile_lock_and_verify_edit_compressed_crop_rejections() {
        use crate::field::P;

        // 1. Registered 30 MP crop profile size invariants and registry gate.
        let desc_30mp = EditDesc::Crop {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            x0: 1488,
            y0: 1248,
            cw: 3008,
            ch: 2512,
        };
        let prof_30mp = select_registered_edit_profile(&desc_30mp)
            .expect("6000x5000x3 must select registered 30 MP crop profile");
        assert_eq!(prof_30mp.id, ProfileId::HonestCameraCrop30Mp);
        assert!(prof_30mp.validate_registered(&desc_30mp));
        assert_eq!(prof_30mp.expected_proof_size(&desc_30mp).unwrap().total_bytes, 130_476);

        // 2. End-to-end profile lock + verify_edit_compressed on the registered 3 MP crop profile.
        let desc = EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 };
        let profile = select_registered_edit_profile(&desc)
            .expect("64x48x3 must select registered 3 MP crop profile");
        assert_eq!(profile.id, ProfileId::HonestCameraCrop3Mp);
        assert!(profile.validate_registered(&desc));

        let v = sample_image(desc.input_len().unwrap(), 0xABCD_1234);
        let f = pack_image(&v, profile.params_v());
        let (u, t) = greyhound::commit(profile.params_v(), &f);

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x11u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_edit_profile(&profile, &desc, u.clone());
        let valid_sig = cam_msg.sign_deterministic(&cam_sk);

        let (w_pub, proof) =
            prove_edit_compressed(&profile, &f, &u, &t, &cam_pk, &valid_sig, &desc).unwrap();
        let bytes = proof.to_bytes(&profile);
        assert!(verify_edit_relation_unauthenticated(
            &profile, &u, &cam_pk, &valid_sig, &desc, &w_pub, &bytes
        ));

        assert!(verify_edit_compressed(
            &profile,
            &cam_msg,
            &cam_pk,
            &valid_sig,
            &desc,
            &w_pub,
            &bytes,
        ));

        // 2a. Unregistered / mutated profile rejections:
        {
            let test_prof =
                EditProfile::insecure_test_edit_profile(&desc, [0x33u8; 32], 4, 5, 5, 4, 2);
            let f_t = pack_image(&v, test_prof.params_v());
            let (u_t, t_t) = greyhound::commit(test_prof.params_v(), &f_t);
            let msg_t = CameraSignedMsg::from_edit_profile(&test_prof, &desc, u_t.clone());
            let sig_t = msg_t.sign_deterministic(&cam_sk);
            let (w_t, p_t) =
                prove_edit_compressed(&test_prof, &f_t, &u_t, &t_t, &cam_pk, &sig_t, &desc)
                    .unwrap();
            let b_t = p_t.to_bytes(&test_prof);
            assert!(verify_edit_relation_unauthenticated(
                &test_prof, &u_t, &cam_pk, &sig_t, &desc, &w_t, &b_t
            ));
            assert!(
                !verify_edit_compressed(&test_prof, &msg_t, &cam_pk, &sig_t, &desc, &w_t, &b_t),
                "verify_edit_compressed must reject unregistered test-only profiles"
            );

            let alt_prof =
                EditProfile::insecure_test_edit_profile(&desc, [0x34u8; 32], 4, 5, 5, 4, 2);
            assert!(!verify_edit_relation_unauthenticated(
                &alt_prof, &msg_t.u_v, &cam_pk, &sig_t, &desc, &w_t, &b_t
            ));
            let mut bad_prof = test_prof.clone();
            bad_prof.edit_digest[31] ^= 1;
            assert!(!verify_edit_relation_unauthenticated(
                &bad_prof, &msg_t.u_v, &cam_pk, &sig_t, &desc, &w_t, &b_t
            ));
        }

        // Registered 30 MP crop profile rejects 3 MP proof.
        assert!(!verify_edit_compressed(
            &prof_30mp,
            &cam_msg,
            &cam_pk,
            &valid_sig,
            &desc,
            &w_pub,
            &bytes,
        ));
        // Tampered edit_digest on registered profile rejected.
        {
            let mut bad = profile.clone();
            bad.edit_digest[0] ^= 1;
            assert!(!verify_edit_compressed(&bad, &cam_msg, &cam_pk, &valid_sig, &desc, &w_pub, &bytes));
        }

        // 2b. Statement & signature rejections:
        {
            let mut flipped_sig = valid_sig.clone();
            flipped_sig.0[0] ^= 1;
            assert!(!verify_edit_compressed(
                &profile,
                &cam_msg,
                &cam_pk,
                &flipped_sig,
                &desc,
                &w_pub,
                &bytes,
            ));
        }
        {
            let mut m = cam_msg.clone();
            m.camera_profile_id = CameraProfileId::HonestCamera30Mp;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.camera_digest[0] ^= 1;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.width += 1;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.height += 1;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.channels = 1;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.m_v *= 2;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.r_v += 1;
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.u_v.pop();
            let s = m.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &s, &desc, &w_pub, &bytes));
        }
        {
            let mut m = cam_msg.clone();
            m.u_v[0].0[0] = F(P);
            assert!(!verify_edit_compressed(&profile, &m, &cam_pk, &valid_sig, &desc, &w_pub, &bytes));
        }
        {
            let mut bad_bytes = bytes.clone();
            let last = bad_bytes.len() - 1;
            bad_bytes[last] ^= 1;
            assert!(!verify_edit_compressed(
                &profile,
                &cam_msg,
                &cam_pk,
                &valid_sig,
                &desc,
                &w_pub,
                &bad_bytes,
            ));
        }
    }

    /// The parallel Stage-1 fold (NEON `i16`/`i32` kernel on AArch64) must equal the scalar
    /// `i64` reference, including all-0 / all-255 pixels and maximal-l1 challenges.
    #[test]
    fn fold_stage1_z_par_matches_scalar_reference() {
        let mut xof = Shake256::new();
        xof.absorb(b"fold-stage1-z-test");
        for &(m, r, case) in &[(300usize, 7usize, 0u8), (64, 3, 1), (1024, 2, 2), (130, 172, 0)] {
            let f: Vec<[u8; D]> = (0..m * r)
                .map(|idx| {
                    let mut out = [0u8; D];
                    let mut s = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ case as u64;
                    for b in &mut out {
                        *b = match case {
                            1 => 255,
                            2 => 0,
                            _ => (crate::ring::splitmix64(&mut s) >> 56) as u8,
                        };
                    }
                    out
                })
                .collect();
            let c_v: Vec<Challenge> = (0..r)
                .map(|i| {
                    if i % 3 == 1 {
                        // Maximal l1 norm: 48 coefficients of magnitude 2.
                        let mut c = [0i8; D];
                        for (k, x) in c.iter_mut().enumerate().take(48) {
                            *x = if k % 2 == 0 { 2 } else { -2 };
                        }
                        Challenge(c)
                    } else {
                        loop {
                            let c = Challenge::sample_candidate(&mut xof);
                            if c.is_valid_certified() {
                                break c;
                            }
                        }
                    }
                })
                .collect();
            let mut z_ref = vec![[0i64; D]; m];
            for i in 0..r {
                for j in 0..m {
                    c_v[i].mac_signed_centered_u8_into(&f[i * m + j], &mut z_ref[j]);
                }
            }
            for th in [1usize, 3, 8] {
                assert!(fold_stage1_z_par(&f, m, r, &c_v, th) == z_ref, "m={m} r={r} th={th}");
            }
            crate::simd::with_no_avx512_env(Some("1"), || {
                for th in [1usize, 4] {
                    assert!(
                        fold_stage1_z_par(&f, m, r, &c_v, th) == z_ref,
                        "m={m} r={r} th={th} ZKD_NO_AVX512=1"
                    );
                }
            });
        }
    }

    #[test]
    fn golden_compressed_crop_proof_digests() {
        let pp_seed = [0x91u8; 32];
        let desc = EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 };
        let v = sample_image(desc.input_len().unwrap(), 0xCAFE_BABE_1234_5678);

        let profile = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);
        let f = pack_image(&v, profile.params_v());
        let (u, t) = greyhound::commit(profile.params_v(), &f);
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x91u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_edit_profile(&profile, &desc, u.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);
        let (w_pub, proof, _) =
            prove_edit_compressed_with_timings(&profile, &f, &u, &t, &cam_pk, &cam_sig, &desc, 1)
                .unwrap();
        let bytes = proof.to_bytes(&profile);
        assert!(
            verify_edit_relation_unauthenticated_timings(
                &profile, &u, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, 1
            )
            .0
        );
        // Multi-threaded execution must produce bit-identical bytes.
        let (w_mt, proof_mt, _) =
            prove_edit_compressed_with_timings(&profile, &f, &u, &t, &cam_pk, &cam_sig, &desc, 4)
                .unwrap();
        assert_eq!(w_pub, w_mt);
        assert_eq!(bytes, proof_mt.to_bytes(&profile));
        assert!(
            verify_edit_relation_unauthenticated_timings(
                &profile, &u, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, 4
            )
            .0
        );

        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-golden-proof-digest-v2");
        xof.absorb(&bytes);
        let mut digest = [0u8; 32];
        xof.squeeze(&mut digest);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();

        const GOLDEN_HEX: &str =
            "147fd7b0e3bb47ace780e790b44cf7a8b66c45ad8bf16cae7dbaebb09124531a";
        assert_eq!(bytes.len(), 51_142);
        if hex != GOLDEN_HEX {
            eprintln!(
                "GOLDEN-MISMATCH golden_compressed_crop_proof_digests expected={GOLDEN_HEX} actual={hex}"
            );
        }
        assert_eq!(hex, GOLDEN_HEX);
    }

    #[test]
    fn hash_w_pub_variants_thread_count_invariance() {
        let len = 3 * crate::xof::TREE_LEAF_BYTES + 5_432;
        let w: Vec<u8> = (0..len).map(|i| ((i * 53 + 7) & 0xff) as u8).collect();
        let ref_e2e = hash_w_pub_e2e(&w, 1);
        let ref_comp = hash_w_pub_compressed(&w, 1);
        let ref_zk = hash_w_pub_zk(&w, 1);
        assert_ne!(ref_e2e, ref_comp);
        assert_ne!(&ref_comp[..], &ref_zk[..32]);
        for &th in &[2usize, 4, 8] {
            assert_eq!(hash_w_pub_e2e(&w, th), ref_e2e);
            assert_eq!(hash_w_pub_compressed(&w, th), ref_comp);
            assert_eq!(hash_w_pub_zk(&w, th), ref_zk);
        }
    }

    #[test]
    fn rejects_unauthenticated_attacker_image_and_geometry_reinterpretation() {
        let profile = registered_edit_profile(ProfileId::HonestCameraCrop3Mp)
            .expect("3 MP crop edit profile must be registered");

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x22u8; mldsa::SEED_BYTES]);
        let (att_pk, att_sk) = mldsa::keypair_from_seed(&[0xEEu8; mldsa::SEED_BYTES]);

        // 1. Attacker-committed image attack.
        {
            let desc_att =
                EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 };
            let v_att = sample_image(desc_att.input_len().unwrap(), 0xBAD0_C0DE);
            let f_att = pack_image(&v_att, profile.params_v());
            let (u_att, t_att) = greyhound::commit(profile.params_v(), &f_att);
            let forged_msg = CameraSignedMsg::from_edit_profile(&profile, &desc_att, u_att.clone());
            assert_eq!(
                forged_msg.digest(),
                CameraSignedMsg::digest_from_edit_parts(&profile.camera, &desc_att, &forged_msg.u_v)
                    .unwrap()
            );
            let forged_sig = forged_msg.sign_deterministic(&att_sk);
            let (w_att, proof_att) = prove_edit_compressed(
                &profile,
                &f_att,
                &u_att,
                &t_att,
                &att_pk,
                &forged_sig,
                &desc_att,
            )
            .unwrap();
            let bytes_att = proof_att.to_bytes(&profile);

            assert!(verify_edit_relation_unauthenticated(
                &profile,
                &u_att,
                &att_pk,
                &forged_sig,
                &desc_att,
                &w_att,
                &bytes_att
            ));

            assert!(!verify_edit_compressed(
                &profile,
                &forged_msg,
                &cam_pk,
                &forged_sig,
                &desc_att,
                &w_att,
                &bytes_att,
            ));
        }

        // 2. Geometry-reinterpretation attack (2x2 one-channel image reinterpreted as 1x4).
        let v_2x2 = vec![10u8, 20u8, 30u8, 40u8];
        let desc_2x2 = EditDesc::Crop { w_in: 2, h_in: 2, channels: 1, x0: 0, y0: 1, cw: 1, ch: 1 };
        let desc_1x4 = EditDesc::Crop { w_in: 1, h_in: 4, channels: 1, x0: 0, y0: 1, cw: 1, ch: 1 };

        let f_cam = pack_image(&v_2x2, profile.params_v());
        let (u_cam, t_cam) = greyhound::commit(profile.params_v(), &f_cam);

        let cam_msg_2x2 = CameraSignedMsg::from_edit_profile(&profile, &desc_2x2, u_cam.clone());
        let sig_2x2 = cam_msg_2x2.sign_deterministic(&cam_sk);

        let (w_auth, proof_2x2) = prove_edit_compressed(
            &profile,
            &f_cam,
            &u_cam,
            &t_cam,
            &cam_pk,
            &sig_2x2,
            &desc_2x2,
        )
        .unwrap();
        assert_eq!(w_auth, vec![30u8]);
        let bytes_2x2 = proof_2x2.to_bytes(&profile);
        assert!(verify_edit_compressed(
            &profile,
            &cam_msg_2x2,
            &cam_pk,
            &sig_2x2,
            &desc_2x2,
            &w_auth,
            &bytes_2x2,
        ));

        let (w_reinterp, proof_1x4) = prove_edit_compressed(
            &profile,
            &f_cam,
            &u_cam,
            &t_cam,
            &cam_pk,
            &sig_2x2,
            &desc_1x4,
        )
        .unwrap();
        assert_eq!(w_reinterp, vec![20u8]);
        let bytes_1x4 = proof_1x4.to_bytes(&profile);
        assert!(verify_edit_relation_unauthenticated(
            &profile,
            &u_cam,
            &cam_pk,
            &sig_2x2,
            &desc_1x4,
            &w_reinterp,
            &bytes_1x4
        ));

        // 2a. Authentic 2x2x1 signed message with desc_1x4 rejected.
        assert!(!verify_edit_compressed(
            &profile,
            &cam_msg_2x2,
            &cam_pk,
            &sig_2x2,
            &desc_1x4,
            &w_reinterp,
            &bytes_1x4,
        ));

        // 2b. Mutating cam_msg to claim 1x4x1 breaks the camera signature.
        let cam_msg_1x4 = CameraSignedMsg::from_edit_profile(&profile, &desc_1x4, u_cam);
        assert_ne!(cam_msg_1x4.digest(), cam_msg_2x2.digest());
        assert!(!verify_edit_compressed(
            &profile,
            &cam_msg_1x4,
            &cam_pk,
            &sig_2x2,
            &desc_1x4,
            &w_reinterp,
            &bytes_1x4,
        ));

        // 2c. Presenting the 1x4 proof under desc_2x2 rejected.
        assert!(!verify_edit_compressed(
            &profile,
            &cam_msg_2x2,
            &cam_pk,
            &sig_2x2,
            &desc_2x2,
            &w_reinterp,
            &bytes_1x4,
        ));
        assert!(!verify_edit_compressed(
            &profile,
            &cam_msg_2x2,
            &cam_pk,
            &sig_2x2,
            &desc_2x2,
            &w_auth,
            &bytes_1x4,
        ));
    }

    #[test]
    fn rejects_overflowing_and_oversized_parameters_without_panicking() {
        let desc = EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 12, y0: 9, cw: 32, ch: 24 };
        let pp_seed = [0x44u8; 32];
        let base_prof = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);
        let empty = &[];

        // 1. Overflowing JL threshold beta = u64::MAX must return None/false without panicking.
        assert!(jl::checked_jl_l2_sq_bound(u64::MAX).is_none());
        assert!(jl::checked_jl_coord_cap(u64::MAX).is_none());
        assert!(!jl::check_projection_norm(&[0i64; JL_ROWS], u64::MAX));
        {
            let mut bad = base_prof.clone();
            bad.root_cfg.beta_0 = u64::MAX;
            assert!(CompressedEditProof::from_bytes(empty, &bad, &desc).is_none());
        }

        // 2. Overflowing LevelParams chunk/rank counts must return None without panicking.
        {
            let mut bad = base_prof.clone();
            bad.schedule.levels[0].r = usize::MAX;
            assert!(bad.schedule.levels[0].checked_h_count().is_none());
            assert!(bad.schedule.checked_final_witness_len(608).is_none());
            assert!(CompressedEditProof::from_bytes(empty, &bad, &desc).is_none());
        }
        {
            let mut bad = base_prof.clone();
            bad.schedule.levels[0].kappa_b = usize::MAX / 4;
            assert!(
                bad.schedule.levels[0]
                    .checked_expected_proof_bytes(base_prof.root_cfg.beta_0)
                    .is_none()
            );
            assert!(CompressedEditProof::from_bytes(empty, &bad, &desc).is_none());
        }
        {
            let mut bad = base_prof.clone();
            bad.schedule.terminal.r_term = usize::MAX;
            assert!(bad.schedule.terminal.checked_h_count().is_none());
            assert!(CompressedEditProof::from_bytes(empty, &bad, &desc).is_none());
        }
        {
            let mut bad = base_prof.clone();
            bad.camera.params.kappa = usize::MAX / 4;
            assert!(
                checked_crop_root_witness_len(
                    bad.camera.params.kappa,
                    bad.camera.params.r,
                    bad.camera.params.m
                )
                .is_none()
            );
            assert!(CompressedEditProof::from_bytes(empty, &bad, &desc).is_none());
        }
        // 3. Oversized schedule depth (> MAX_FOLD_LEVELS) rejected before decoding.
        {
            let mut bad = base_prof.clone();
            let lvl = bad.schedule.levels[0].clone();
            while bad.schedule.levels.len() <= MAX_FOLD_LEVELS {
                bad.schedule.levels.push(lvl.clone());
            }
            assert!(CompressedEditProof::from_bytes(empty, &bad, &desc).is_none());
        }
    }

    #[test]
    fn edit_root_witness_layout_counts_and_frozen_beta0_formulas() {
        let (v_beta_sq, _) = greyhound::Params::honest_bounds(8_192, 172);
        let beta_2_v = ceil_isqrt(v_beta_sq) as u64;
        assert_eq!(beta_2_v, 185_280_141);

        // Frozen 30 MP Profile (a) honest-camera ranks (12, 5, 6) and remainder ranks (15, 6, 6).
        // 1. Crop
        assert_eq!(edit_root_witness_len(12, 172, 8_192, None), 38_400);
        assert_eq!(edit_root_row_count(12, 5, 6, None), 31);
        assert_eq!(edit_root_beta0(12, 172, 8_192, 1024, beta_2_v, None), 439_766);

        // 2. Grayscale: m_rem=16384, r_plane=29, L=7, r_rem=203
        let beta_2_gray = ceil_isqrt(lane_honest_bounds(16_384, 203, 1).0) as u64;
        assert_eq!(edit_root_witness_len(12, 172, 8_192, Some((15, 203, 16_384))), 102_024);
        assert_eq!(edit_root_row_count(12, 5, 6, Some((15, 6, 6))), 66);
        assert_eq!(
            edit_root_beta0(12, 172, 8_192, 1024, beta_2_v, Some((15, 203, 16_384, 64, beta_2_gray))),
            477_528
        );

        // 3. 3x3 BoxBlur RGB: m_rem=32768, r_plane=43, L=4, r_rem=172
        let beta_2_blur = ceil_isqrt(lane_honest_bounds(32_768, 172, 1).0) as u64;
        assert_eq!(edit_root_witness_len(12, 172, 8_192, Some((15, 172, 32_768))), 130_080);
        assert_eq!(edit_root_row_count(12, 5, 6, Some((15, 6, 6))), 66);
        assert_eq!(
            edit_root_beta0(12, 172, 8_192, 1024, beta_2_v, Some((15, 172, 32_768, 64, beta_2_blur))),
            474_413
        );

        // 4. Bilinear Resize 1080p: m_rem=16384, r_plane=6, L=21, r_rem=126
        let beta_2_res = ceil_isqrt(lane_honest_bounds(16_384, 126, 1).0) as u64;
        assert_eq!(edit_root_witness_len(12, 172, 8_192, Some((15, 126, 16_384))), 90_320);
        assert_eq!(edit_root_row_count(12, 5, 6, Some((15, 6, 6))), 66);
        assert_eq!(
            edit_root_beta0(12, 172, 8_192, 1024, beta_2_v, Some((15, 126, 16_384, 64, beta_2_res))),
            464_084
        );

        // Profile (b) arbitrary-commitment camera ranks (18, 6, 6) + remainder ranks (15, 6, 6).
        assert_eq!(edit_root_row_count(18, 6, 6, None), 38);
        assert_eq!(edit_root_row_count(18, 6, 6, Some((15, 6, 6))), 73);
        assert_eq!(edit_root_witness_len(18, 172, 8_192, Some((15, 203, 16_384))), 110_280);
        assert_eq!(edit_root_witness_len(18, 172, 8_192, Some((15, 172, 32_768))), 138_336);
        assert_eq!(edit_root_witness_len(18, 172, 8_192, Some((15, 126, 16_384))), 98_576);
    }

    #[test]
    fn edit_root_relation_equivalent_to_uncompressed_e2e_verifier() {
        use crate::e2e::{
            default_params_for_edit, default_rem_params_for_edit, prove_edit, verify_edit,
        };
        use crate::field::P;
        use crate::rangeproof::decompose_remainders_compact;

        let edits: [(&str, EditDesc); 3] = [
            ("grayscale", EditDesc::Grayscale { w_in: 48, h_in: 36 }),
            ("boxblur", EditDesc::BoxBlur { w_in: 34, h_in: 26, channels: 3 }),
            ("resize", EditDesc::Resize { w_in: 40, h_in: 30, channels: 3, w_out: 21, h_out: 17 }),
        ];

        // Check both Profile (a) ranks (12,5,6)+(15,6,6) -> 66 rows and
        // Profile (b) ranks (18,6,6)+(15,6,6) -> 73 rows (using small image so it runs quickly).
        for &(label, desc) in &edits {
            let v = sample_image(desc.input_len().unwrap(), 0x5EED_0001 ^ desc.divisor());

            // Full-rank row-count + completeness check on Profile (a) and Profile (b).
            for &(kv, kbv, expected_rows) in &[(12usize, 5usize, 66usize), (18usize, 6usize, 73usize)] {
                let pv = default_params_for_edit(&desc, kv, kbv, 0xA0_0101, 0xB0_0202);
                let pr = default_rem_params_for_edit(
                    &desc,
                    DEFAULT_KAPPA_REM,
                    DEFAULT_KAPPA_BREM,
                    0xA1_0303,
                    0xB1_0404,
                )
                .unwrap();
                let cfg = EditRootConfig::for_params(
                    &pv,
                    DEFAULT_KAPPA_DW,
                    0xD0_0505,
                    CROP_Z_SPLIT_BASE,
                    Some((&pr, DEFAULT_KAPPA_DREM, 0xD1_0606, REM_Z_SPLIT_BASE)),
                );
                let f = pack_image(&v, &pv);
                let (u_v, t_v) = greyhound::commit(&pv, &f);
                let (w_pub, proof) = prove_edit(&pv, Some(&pr), &f, &u_v, &t_v, &desc);
                assert!(verify_edit(&pv, Some(&pr), &u_v, &desc, &w_pub, &proof));

                let (hdr_ok, rel0, y0) = compile_root_from_e2e_edit_proof(
                    &pv,
                    Some(&pr),
                    &cfg,
                    &u_v,
                    &desc,
                    &w_pub,
                    &proof,
                )
                .expect("honest edit proof root compilation must succeed");
                assert!(hdr_ok, "{label}: header check failed for kv={kv}");
                assert_eq!(rel0.rows.len(), expected_rows, "{label}: row count mismatch");
                assert_eq!(rel0.ct_rows.len(), 0);
                assert_eq!(
                    y0.len(),
                    edit_root_witness_len(kv, pv.r, pv.m, Some((pr.kappa, pr.r, pr.m))),
                    "{label}: witness length N_0 mismatch"
                );
                assert!(rel0.check_witness(&y0), "{label}: honest witness failed R_0 for kv={kv}");

                // Run full negative tamper equivalence matrix on Profile (a) ranks.
                if kv != 12 {
                    continue;
                }

                let check_rejected = |tag: &str, w_try: &[u8], p_try: &EditProof| {
                    let e2e_ok = verify_edit(&pv, Some(&pr), &u_v, &desc, w_try, p_try);
                    let root_ok = compile_root_from_e2e_edit_proof(
                        &pv,
                        Some(&pr),
                        &cfg,
                        &u_v,
                        &desc,
                        w_try,
                        p_try,
                    )
                    .is_some_and(|(h, r, y)| h && r.check_witness(&y));
                    assert!(!e2e_ok, "{label}/{tag}: uncompressed e2e verifier unexpectedly accepted");
                    assert!(!root_ok, "{label}/{tag}: root relation unexpectedly accepted");
                };

                // 1. Tampered public output pixel w_pub.
                {
                    let mut bad_w = w_pub.clone();
                    bad_w[0] ^= 1;
                    check_rejected("bad_w_pub", &bad_w, &proof);
                }
                // 2. Tampered u_rem.
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().u_rem[0].0[0] =
                        bad.rem.as_ref().unwrap().u_rem[0].0[0].add(F::ONE);
                    check_rejected("bad_u_rem", &w_pub, &bad);
                }
                // 3. Tampered sc2 round poly & claim.
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().sc2.round_polys[0][0] =
                        bad.rem.as_ref().unwrap().sc2.round_polys[0][0].add(Fq4::ONE);
                    check_rejected("bad_sc2_poly", &w_pub, &bad);
                }
                // 4. Tampered nu_bits.
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().nu_bits[0] =
                        bad.rem.as_ref().unwrap().nu_bits[0].add(Fq4::ONE);
                    check_rejected("bad_nu_bits", &w_pub, &bad);
                }
                // 5. Tampered sc1 claim.
                {
                    let mut bad = proof.clone();
                    bad.sc1.claim = bad.sc1.claim.add(Fq4::ONE);
                    check_rejected("bad_sc1_claim", &w_pub, &bad);
                }
                // 6. Tampered t_v (outer + inner commitment mismatch).
                {
                    let mut bad = proof.clone();
                    bad.t_v[0][0].0[0] = bad.t_v[0][0].0[0].add(F::ONE);
                    check_rejected("bad_t_v", &w_pub, &bad);
                }
                // 7. Tampered w_evals_v.
                {
                    let mut bad = proof.clone();
                    bad.w_evals_v[0][0].0[0] = bad.w_evals_v[0][0].0[0].add(F::ONE);
                    check_rejected("bad_w_evals_v", &w_pub, &bad);
                }
                // 8. Tampered z_v (linear violation + norm overflow).
                {
                    let mut bad = proof.clone();
                    bad.z_v[0][0] += 1;
                    check_rejected("bad_z_v_linear", &w_pub, &bad);
                }
                {
                    let mut bad = proof.clone();
                    bad.z_v[0][0] += pv.linf_cap * 4 + 10_000_000;
                    check_rejected("bad_z_v_norm", &w_pub, &bad);
                }
                // 9. Tampered t_rem (Rows 6 & 8).
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().t_rem[0][0].0[0] =
                        bad.rem.as_ref().unwrap().t_rem[0][0].0[0].add(F::ONE);
                    check_rejected("bad_t_rem", &w_pub, &bad);
                }
                // 10. Tampered w_evals_rem (Rows 9 & 10).
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().w_evals_rem[1][0].0[0] =
                        bad.rem.as_ref().unwrap().w_evals_rem[1][0].0[0].add(F::ONE);
                    check_rejected("bad_w_evals_rem", &w_pub, &bad);
                }
                // 11. Tampered z_rem (Rows 8 & 9 linear violation + norm violation).
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().z_rem[0][0] += 1;
                    check_rejected("bad_z_rem_linear", &w_pub, &bad);
                }
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().z_rem[0][0] += pr.linf_cap * 4 + 10_000_000;
                    check_rejected("bad_z_rem_norm", &w_pub, &bad);
                }
                // 12. Non-canonical coefficient in u_rem.
                {
                    let mut bad = proof.clone();
                    bad.rem.as_mut().unwrap().u_rem[0].0[0] = F(P);
                    check_rejected("non_canonical_u_rem", &w_pub, &bad);
                }
                // 13. Out-of-range remainder forgery: decrement one output pixel `w_k -> w_k - 1`
                //     and add `D` to `rem_k` via non-binary bit-plane entry so `SC1` linear equation
                //     `D*(w_k-1) + (rem_k+D) == D*w_k + rem_k` STILL holds while `SC2` fails!
                {
                    let (mut forged_w, rem_vals) = desc.apply_with_threads(&v, 1);
                    let target_k = forged_w.iter().position(|&px| px >= 1).unwrap();
                    forged_w[target_k] -= 1;
                    let mut forged_planes = decompose_remainders_compact(&rem_vals, desc.divisor());
                    // Add `D` = `(sum_l w_l) + 1` by bumping plane 0 by +2 and all other planes by +1
                    // so `sum_l w_l * b'_l = rem_k + D` (non-binary bit-plane entries).
                    forged_planes[0][target_k] += 2;
                    for pl in forged_planes.iter_mut().skip(1) {
                        pl[target_k] += 1;
                    }
                    let (ell_v, ell_w, r_plane) =
                        e2e::validate_edit_geometry(&pv, Some(&pr), &desc).unwrap();
                    let (forged_proof, _) = e2e::prove_edit_from_witness(
                        &pv,
                        Some(&pr),
                        &f,
                        &u_v,
                        &t_v,
                        &desc,
                        &forged_w,
                        rem_vals,
                        Some(forged_planes),
                        ell_v,
                        ell_w,
                        r_plane,
                        1,
                        Instant::now(),
                    );
                    check_rejected("out_of_range_rem_forgery", &forged_w, &forged_proof);
                }
            }
        }
    }

    #[test]
    fn compressed_edit_completeness_roundtrip_and_thread_invariance() {
        let edits: [(&str, EditDesc); 5] = [
            (
                "crop",
                EditDesc::Crop { w_in: 50, h_in: 38, channels: 3, x0: 7, y0: 5, cw: 29, ch: 21 },
            ),
            ("grayscale", EditDesc::Grayscale { w_in: 50, h_in: 38 }),
            ("boxblur", EditDesc::BoxBlur { w_in: 37, h_in: 29, channels: 3 }),
            (
                "resize",
                EditDesc::Resize { w_in: 41, h_in: 31, channels: 3, w_out: 23, h_out: 17 },
            ),
            ("downscale2x", EditDesc::Downscale2x { w_in: 40, h_in: 30, channels: 3 }),
        ];

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x60u8; mldsa::SEED_BYTES]);
        for (idx, &(label, desc)) in edits.iter().enumerate() {
            let pp_seed = [0x60u8 + idx as u8; 32];
            let v = sample_image(desc.input_len().unwrap(), 0xACE0_1000 + idx as u64);

            let prof_sim = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);

            let f = pack_image(&v, prof_sim.params_v());
            let (u_v, t_v) = greyhound::commit(prof_sim.params_v(), &f);
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof_sim, &desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);

            // Single-threaded prove + strict wire round-trip + verify.
            let (w_pub, proof_1, _pt1) = prove_edit_compressed_with_timings(
                &prof_sim, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc, 1,
            )
            .unwrap();
            let bytes_1 = proof_1.to_bytes(&prof_sim);
            let exp_sim = prof_sim.expected_proof_size(&desc).unwrap();
            assert_eq!(bytes_1.len(), exp_sim.total_bytes, "{label}: simultaneous wire size mismatch");
            assert_eq!(proof_1.size_breakdown(&prof_sim), exp_sim, "{label}: breakdown mismatch");

            let decoded = CompressedEditProof::from_bytes(&bytes_1, &prof_sim, &desc)
                .expect("strict canonical decode must succeed");
            assert!(decoded == proof_1, "{label}: decoded proof differs from original");
            assert!(
                verify_edit_relation_unauthenticated_timings(
                    &prof_sim, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &bytes_1, 1
                )
                .0,
                "{label}: single-threaded verification failed"
            );

            // Multi-threaded (4 threads) must produce bit-identical bytes and verify cleanly.
            let (w_pub_4, proof_4, _pt4) = prove_edit_compressed_with_timings(
                &prof_sim, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc, 4,
            )
            .unwrap();
            assert_eq!(w_pub, w_pub_4, "{label}: w_pub differs across thread counts");
            let bytes_4 = proof_4.to_bytes(&prof_sim);
            assert_eq!(bytes_1, bytes_4, "{label}: wire bytes differ between 1 and 4 threads");
            assert!(
                verify_edit_relation_unauthenticated_timings(
                    &prof_sim, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &bytes_4, 4
                )
                .0,
                "{label}: multi-threaded verification failed"
            );
        }
    }

    #[test]
    fn compressed_edit_rejects_output_forgery_out_of_range_rem_and_all_tampers() {
        use crate::field::P;
        use crate::rangeproof::decompose_remainders_compact;

        let edits: [(&str, EditDesc); 4] = [
            ("grayscale", EditDesc::Grayscale { w_in: 36, h_in: 28 }),
            ("boxblur", EditDesc::BoxBlur { w_in: 30, h_in: 24, channels: 3 }),
            (
                "resize",
                EditDesc::Resize { w_in: 32, h_in: 24, channels: 3, w_out: 17, h_out: 13 },
            ),
            ("downscale2x", EditDesc::Downscale2x { w_in: 32, h_in: 24, channels: 3 }),
        ];

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x70u8; mldsa::SEED_BYTES]);
        for (idx, &(label, desc)) in edits.iter().enumerate() {
            let pp_seed = [0x70u8 + idx as u8; 32];
            let prof = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 4, 5, 5, 4, 2);
            let v = sample_image(desc.input_len().unwrap(), 0xDEAD_BEEF_0001 + idx as u64);
            let f = pack_image(&v, prof.params_v());
            let (u_v, t_v) = greyhound::commit(prof.params_v(), &f);
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);

            let (w_pub, proof, _) = prove_edit_compressed_with_timings(
                &prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc, 1,
            )
            .unwrap();
            let bytes = proof.to_bytes(&prof);
            assert!(
                verify_edit_relation_unauthenticated_timings(
                    &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, 1
                )
                .0
            );

            // 1. Changed output pixel w_pub.
            {
                let mut bad_w = w_pub.clone();
                bad_w[0] ^= 1;
                assert!(
                    !verify_edit_relation_unauthenticated_timings(
                        &prof, &u_v, &cam_pk, &cam_sig, &desc, &bad_w, &bytes, 1
                    )
                    .0,
                    "{label}: accepted tampered w_pub"
                );
            }

            // 2a. Out-of-range remainder forgery (Flavor 1): decrement w_k by 1 and add D to rem_k
            //     via non-binary bit-planes so SC1's linear relation D*(w_k-1) + (rem_k+D) == D*w_k + rem_k
            //     still holds identically while SC2 Booleanity fails.
            {
                let (mut forged_w, rem_vals) = desc.apply_with_threads(&v, 1);
                let target_k = forged_w.iter().position(|&px| px >= 1).unwrap();
                forged_w[target_k] -= 1;
                let mut forged_planes = decompose_remainders_compact(&rem_vals, desc.divisor());
                forged_planes[0][target_k] += 2;
                for pl in forged_planes.iter_mut().skip(1) {
                    pl[target_k] += 1;
                }
                let forged_proof = prove_edit_compressed_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_pk,
                    &cam_sig,
                    &desc,
                    &forged_w,
                    rem_vals,
                    Some(forged_planes),
                    1,
                );
                let forged_bytes = forged_proof.to_bytes(&prof);
                assert!(
                    !verify_edit_relation_unauthenticated_timings(
                        &prof, &u_v, &cam_pk, &cam_sig, &desc, &forged_w, &forged_bytes, 1
                    )
                    .0,
                    "{label}: accepted SC1-preserving out-of-range remainder forgery (rem_k + D)"
                );
            }

            // 2b. Out-of-range remainder forgery (Flavor 2): literal rem_k' = D (plane 0 = 2,
            //     planes 1..L = 1 so sum_l w_l b_l = D) with w_k decremented by 1.
            {
                let (mut forged_w, rem_vals) = desc.apply_with_threads(&v, 1);
                let target_k = forged_w.iter().position(|&px| px >= 1).unwrap();
                forged_w[target_k] -= 1;
                let mut forged_planes = decompose_remainders_compact(&rem_vals, desc.divisor());
                forged_planes[0][target_k] = 2;
                for pl in forged_planes.iter_mut().skip(1) {
                    pl[target_k] = 1;
                }
                let forged_proof = prove_edit_compressed_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_pk,
                    &cam_sig,
                    &desc,
                    &forged_w,
                    rem_vals,
                    Some(forged_planes),
                    1,
                );
                let forged_bytes = forged_proof.to_bytes(&prof);
                assert!(
                    !verify_edit_relation_unauthenticated_timings(
                        &prof, &u_v, &cam_pk, &cam_sig, &desc, &forged_w, &forged_bytes, 1
                    )
                    .0,
                    "{label}: accepted out-of-range remainder forgery (rem_k = D)"
                );
            }

            // Helper checking rejection of a mutated proof struct (both direct and via wire bytes).
            let assert_mutated_rejected = |tag: &str, mutator: &dyn Fn(&mut CompressedEditProof)| {
                let mut bad = proof.clone();
                mutator(&mut bad);
                assert!(
                    !verify_edit_relation_unauthenticated_struct(
                        &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &bad, 1
                    )
                    .0,
                    "{label}/{tag}: struct verifier accepted tampered proof"
                );
            };

            // 3. Every header field tampered.
            assert_mutated_rejected("u_rem", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.u_rem[0].0[0] = r.u_rem[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("sc2_claim", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.sc2.claim = r.sc2.claim.add(Fq4::ONE);
            });
            assert_mutated_rejected("sc2_poly", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.sc2.round_polys[0][0] = r.sc2.round_polys[0][0].add(Fq4::ONE);
            });
            assert_mutated_rejected("nu_bits", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.nu_bits[0] = r.nu_bits[0].add(Fq4::ONE);
            });
            assert_mutated_rejected("sc1_claim", &|p| {
                p.header.sc1.claim = p.header.sc1.claim.add(Fq4::ONE);
            });
            assert_mutated_rejected("sc1_poly", &|p| {
                p.header.sc1.round_polys[0][0] = p.header.sc1.round_polys[0][0].add(Fq4::ONE);
            });
            assert_mutated_rejected("v_w", &|p| {
                p.header.v_w[0].0[0] = p.header.v_w[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("y_v_ct", &|p| {
                p.header.y_v.c[0].0[0] = p.header.y_v.c[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("y_v_non_ct", &|p| {
                p.header.y_v.c[0].0[1] = p.header.y_v.c[0].0[1].add(F::ONE);
            });
            assert_mutated_rejected("v_rem", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.v_rem[0].0[0] = r.v_rem[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("y_rem_ct", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.y_rem.c[0].0[0] = r.y_rem.c[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("y_rem_non_ct", &|p| {
                let r = p.header.rem.as_mut().unwrap();
                r.y_rem.c[0].0[1] = r.y_rem.c[0].0[1].add(F::ONE);
            });

            // 4. Every non-terminal fold field tampered.
            assert_mutated_rejected("fold_u1", &|p| {
                p.folds[0].u1[0].0[0] = p.folds[0].u1[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("fold_nonce", &|p| {
                p.folds[0].nonces[0] = p.folds[0].nonces[0].wrapping_add(1);
            });
            assert_mutated_rejected("fold_p_jl", &|p| {
                p.folds[0].p_jl[0][0] += 1;
            });
            assert_mutated_rejected("fold_b_lifts", &|p| {
                p.folds[0].b_lifts[0].0[0] = p.folds[0].b_lifts[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("fold_u2", &|p| {
                p.folds[0].u2[0].0[0] = p.folds[0].u2[0].0[0].add(F::ONE);
            });

            // 5. Every terminal field tampered.
            assert_mutated_rejected("term_t", &|p| {
                p.terminal.t_term[0][0].0[0] = p.terminal.t_term[0][0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("term_nonce", &|p| {
                p.terminal.nonces[1] = p.terminal.nonces[1].wrapping_add(1);
            });
            assert_mutated_rejected("term_p_jl", &|p| {
                p.terminal.p_jl[1][0] += 1;
            });
            assert_mutated_rejected("term_b_lifts", &|p| {
                p.terminal.b_lifts[1].0[0] = p.terminal.b_lifts[1].0[0].add(F::ONE);
            });
            assert_mutated_rejected("term_h", &|p| {
                p.terminal.h_polys[0].0[0] = p.terminal.h_polys[0].0[0].add(F::ONE);
            });
            assert_mutated_rejected("term_z_linear", &|p| {
                p.terminal.z_term[0][0] += 1;
            });
            assert_mutated_rejected("term_z_norm", &|p| {
                p.terminal.z_term[0][0] = (prof.schedule.terminal.beta_term_inf as i64) + 1;
            });

            // 6. Wire truncation, trailing byte, and non-canonical field limb (F(P)).
            assert!(
                CompressedEditProof::from_bytes(&bytes[..bytes.len() - 1], &prof, &desc).is_none(),
                "{label}: decoded truncated proof"
            );
            let mut extended = bytes.clone();
            extended.push(0);
            assert!(
                CompressedEditProof::from_bytes(&extended, &prof, &desc).is_none(),
                "{label}: decoded proof with trailing byte"
            );
            let sz = prof.expected_proof_size(&desc).unwrap();
            let non_canon_offsets = [
                0usize,                                                     // u_rem[0].0[0]
                sz.u_rem_bytes,                                             // sc2.claim limb 0
                sz.u_rem_bytes + sz.sc2_bytes + sz.nu_bits_bytes,           // sc1.claim limb 0
                sz.u_rem_bytes + sz.sc2_bytes + sz.nu_bits_bytes + sz.sc1_bytes, // v_w[0].0[0]
                sz.header_bytes,                                            // folds[0].u1[0].0[0]
                sz.header_bytes + sz.folds_bytes,                           // terminal.t_term[0][0].0[0]
            ];
            for &off in &non_canon_offsets {
                let mut bad_bytes = bytes.clone();
                bad_bytes[off..off + 8].copy_from_slice(&P.to_le_bytes());
                assert!(
                    CompressedEditProof::from_bytes(&bad_bytes, &prof, &desc).is_none(),
                    "{label}: decoded non-canonical F(P) at wire offset {off}"
                );
                assert!(
                    !verify_edit_relation_unauthenticated_timings(
                        &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &bad_bytes, 1
                    )
                    .0,
                    "{label}: accepted non-canonical F(P) at wire offset {off}"
                );
            }
        }
    }

    #[test]
    fn compressed_edit_authenticated_verifier_rejects_unregistered_bad_sig_and_geometry_mismatch() {
        use crate::field::P;

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x33u8; mldsa::SEED_BYTES]);
        let (other_pk, other_sk) = mldsa::keypair_from_seed(&[0x44u8; mldsa::SEED_BYTES]);

        // 1. Positive end-to-end authenticated check using registered HonestCameraCrop3Mp
        //    through the unified verify_edit_compressed entry point.
        let reg_crop = registered_edit_profile(ProfileId::HonestCameraCrop3Mp).unwrap();
        let desc_crop = EditDesc::Crop {
            w_in: 64,
            h_in: 48,
            channels: 3,
            x0: 12,
            y0: 9,
            cw: 32,
            ch: 24,
        };
        let v_crop = sample_image(desc_crop.input_len().unwrap(), 0x5151_2026);
        let f_crop = pack_image(&v_crop, reg_crop.params_v());
        let (u_crop, t_crop) = greyhound::commit(reg_crop.params_v(), &f_crop);
        let cam_msg = CameraSignedMsg::from_edit_profile(&reg_crop, &desc_crop, u_crop.clone());
        let valid_sig = cam_msg.sign_deterministic(&cam_sk);
        let (w_crop, proof_crop) = prove_edit_compressed(
            &reg_crop,
            &f_crop,
            &u_crop,
            &t_crop,
            &cam_pk,
            &valid_sig,
            &desc_crop,
        )
        .unwrap();
        let bytes_crop = proof_crop.to_bytes(&reg_crop);

        assert!(verify_edit_compressed(
            &reg_crop,
            &cam_msg,
            &cam_pk,
            &valid_sig,
            &desc_crop,
            &w_crop,
            &bytes_crop,
        ));

        // 1a. Wrong key / flipped camera signature / rogue-key re-signing / signature
        //     re-randomization MUST all be rejected.
        assert!(!verify_edit_compressed(
            &reg_crop,
            &cam_msg,
            &other_pk,
            &valid_sig,
            &desc_crop,
            &w_crop,
            &bytes_crop,
        ));
        let rogue_sig = cam_msg.sign_deterministic(&other_sk);
        assert!(
            !verify_edit_compressed(
                &reg_crop,
                &cam_msg,
                &other_pk,
                &rogue_sig,
                &desc_crop,
                &w_crop,
                &bytes_crop,
            ),
            "rogue-key re-signing of victim cam_msg must be rejected by transcript vk/sig binding"
        );
        let rerandomized_sig = cam_msg.sign(&cam_sk);
        assert_ne!(rerandomized_sig, valid_sig);
        assert!(
            !verify_edit_compressed(
                &reg_crop,
                &cam_msg,
                &cam_pk,
                &rerandomized_sig,
                &desc_crop,
                &w_crop,
                &bytes_crop,
            ),
            "re-randomized signature under same camera key must be rejected by transcript sig binding"
        );
        let mut wrong_sig = valid_sig.clone();
        wrong_sig.0[100] ^= 0x01;
        assert!(!verify_edit_compressed(
            &reg_crop,
            &cam_msg,
            &cam_pk,
            &wrong_sig,
            &desc_crop,
            &w_crop,
            &bytes_crop,
        ));

        // 1b. Every camera-message vs descriptor/profile geometry mismatch rejected.
        let bad_msgs: [(&str, fn(&mut CameraSignedMsg)); 9] = [
            ("camera_profile_id", |m| m.camera_profile_id = CameraProfileId::HonestCamera30Mp),
            ("camera_digest", |m| m.camera_digest[0] ^= 1),
            ("width", |m| m.width += 1),
            ("height", |m| m.height += 1),
            ("channels", |m| m.channels = 1),
            ("m_v", |m| m.m_v *= 2),
            ("r_v", |m| m.r_v += 1),
            ("u_v_len", |m| {
                m.u_v.pop();
            }),
            ("u_v_non_canon", |m| m.u_v[0].0[0] = F(P)),
        ];
        for (tag, mutate) in bad_msgs {
            let mut m = cam_msg.clone();
            mutate(&mut m);
            let sig_m = if m.try_to_bytes().is_some() {
                m.sign_deterministic(&cam_sk)
            } else {
                valid_sig.clone()
            };
            assert!(
                !verify_edit_compressed(
                    &reg_crop,
                    &m,
                    &cam_pk,
                    &sig_m,
                    &desc_crop,
                    &w_crop,
                    &bytes_crop,
                ),
                "verify_edit_compressed accepted mismatched cam_msg.{tag}"
            );
        }

        // 2. For all three remainder edits: an unregistered test profile proof that passes the
        //    unauthenticated relation verifier MUST be rejected by verify_edit_compressed even
        //    with a valid camera signature, AND registered 30 MP profiles reject bad sigs,
        //    wrong edit descriptors, and geometry mismatches.
        let rem_cases: [(ProfileId, EditDesc, EditDesc); 3] = [
            (
                ProfileId::HonestCameraGrayscale30Mp,
                EditDesc::Grayscale { w_in: 32, h_in: 24 },
                EditDesc::Grayscale { w_in: 6000, h_in: 5000 },
            ),
            (
                ProfileId::HonestCameraBoxBlur30Mp,
                EditDesc::BoxBlur { w_in: 28, h_in: 22, channels: 3 },
                EditDesc::BoxBlur { w_in: 6000, h_in: 5000, channels: 3 },
            ),
            (
                ProfileId::HonestCameraResize1080p30Mp,
                EditDesc::Resize { w_in: 32, h_in: 24, channels: 3, w_out: 17, h_out: 13 },
                EditDesc::Resize {
                    w_in: 6000,
                    h_in: 5000,
                    channels: 3,
                    w_out: 1920,
                    h_out: 1080,
                },
            ),
        ];

        for (idx, (reg_id, small_desc, desc_30mp)) in rem_cases.iter().enumerate() {
            let test_prof = EditProfile::insecure_test_edit_profile(
                small_desc,
                [0x80u8 + idx as u8; 32],
                4,
                5,
                5,
                4,
                2,
            );
            let v = sample_image(small_desc.input_len().unwrap(), 0x7777_0001 + idx as u64);
            let f = pack_image(&v, test_prof.params_v());
            let (u_v, t_v) = greyhound::commit(test_prof.params_v(), &f);
            let test_msg = CameraSignedMsg::from_edit_profile(&test_prof, small_desc, u_v.clone());
            let test_sig = test_msg.sign_deterministic(&cam_sk);
            let (w_pub, proof) = prove_edit_compressed(
                &test_prof, &f, &u_v, &t_v, &cam_pk, &test_sig, small_desc,
            )
            .unwrap();
            let bytes = proof.to_bytes(&test_prof);

            // Low-level unauthenticated verifier accepts the test profile proof.
            assert!(verify_edit_relation_unauthenticated(
                &test_prof, &u_v, &cam_pk, &test_sig, small_desc, &w_pub, &bytes
            ));

            // Authenticated verifier MUST reject unregistered InsecureTestOnly profile.
            assert!(!verify_edit_compressed(
                &test_prof,
                &test_msg,
                &cam_pk,
                &test_sig,
                small_desc,
                &w_pub,
                &bytes,
            ));

            // Registered 30 MP profile rejects wrong signature and mismatched geometry
            // without needing to run a 30 MP prover.
            let reg_prof = registered_edit_profile(*reg_id).unwrap();
            assert!(reg_prof.validate_registered(desc_30mp));
            let reg_msg = CameraSignedMsg::from_edit_profile(
                &reg_prof,
                desc_30mp,
                vec![Rq::zero(); reg_prof.params_v().kappa2],
            );
            let dummy_w = vec![0u8; desc_30mp.output_len().unwrap().min(64)];
            assert!(!verify_edit_compressed(
                &reg_prof,
                &reg_msg,
                &cam_pk,
                &wrong_sig,
                desc_30mp,
                &dummy_w,
                &[],
            ));
            let mut bad_geom_msg = reg_msg.clone();
            bad_geom_msg.width = 4000;
            let bad_geom_sig = bad_geom_msg.sign_deterministic(&cam_sk);
            assert!(!verify_edit_compressed(
                &reg_prof,
                &bad_geom_msg,
                &cam_pk,
                &bad_geom_sig,
                desc_30mp,
                &dummy_w,
                &[],
            ));
        }
    }

    #[test]
    fn frozen_30mp_all_four_edits_size_formulas_match_spec_exact() {
        struct Expected {
            id: ProfileId,
            desc: EditDesc,
            n_0: usize,
            k_0: usize,
            beta_0: u64,
            m_term: usize,
            u_rem_b: usize,
            sc2_b: usize,
            nu_b: usize,
            sc1_b: usize,
            v_w_b: usize,
            y_v_b: usize,
            v_rem_b: usize,
            y_rem_b: usize,
            header_b: usize,
            fold_bs: [usize; 5],
            folds_b: usize,
            term_sim_b: usize,
            total_sim_b: usize,
        }

        let table = [
            Expected {
                id: ProfileId::HonestCameraCrop30Mp,
                desc: EditDesc::Crop {
                    w_in: 6000,
                    h_in: 5000,
                    channels: 3,
                    x0: 1488,
                    y0: 1248,
                    cw: 3008,
                    ch: 2512,
                },
                n_0: 38_400,
                k_0: 31,
                beta_0: 439_766,
                m_term: 246,
                u_rem_b: 0,
                sc2_b: 0,
                nu_b: 0,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 0,
                y_rem_b: 0,
                header_b: 6_880,
                fold_bs: [9_218, 9_218, 8_194, 8_130, 8_130],
                folds_b: 42_890,
                term_sim_b: 80_706,
                total_sim_b: 130_476,
            },
            Expected {
                id: ProfileId::HonestCameraGrayscale30Mp,
                desc: EditDesc::Grayscale { w_in: 6000, h_in: 5000 },
                n_0: 102_024,
                k_0: 66,
                beta_0: 439_785,
                m_term: 265,
                u_rem_b: 3_072,
                sc2_b: 2_432,
                nu_b: 224,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_728,
                fold_bs: [9_218, 9_282, 9_218, 8_130, 8_130],
                folds_b: 43_978,
                term_sim_b: 83_746,
                total_sim_b: 145_452,
            },
            Expected {
                id: ProfileId::HonestCameraBoxBlur30Mp,
                desc: EditDesc::BoxBlur { w_in: 6000, h_in: 5000, channels: 3 },
                n_0: 130_080,
                k_0: 66,
                beta_0: 436_401,
                m_term: 270,
                u_rem_b: 3_072,
                sc2_b: 2_624,
                nu_b: 128,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_824,
                fold_bs: [9_218, 9_282, 9_218, 8_130, 8_130],
                folds_b: 43_978,
                term_sim_b: 84_546,
                total_sim_b: 146_348,
            },
            Expected {
                id: ProfileId::HonestCameraResize1080p30Mp,
                desc: EditDesc::Resize {
                    w_in: 6000,
                    h_in: 5000,
                    channels: 3,
                    w_out: 1920,
                    h_out: 1080,
                },
                n_0: 90_320,
                k_0: 66,
                beta_0: 425_148,
                m_term: 261,
                u_rem_b: 3_072,
                sc2_b: 2_240,
                nu_b: 672,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_984,
                fold_bs: [9_218, 9_282, 9_218, 8_130, 8_130],
                folds_b: 43_978,
                term_sim_b: 83_106,
                total_sim_b: 145_068,
            },
            Expected {
                id: ProfileId::HonestCameraRedact30Mp,
                desc: EditDesc::redact_mid_grey(6000, 5000, 3, 2048, 1712, 1904, 1584),
                n_0: 38_400,
                k_0: 31,
                beta_0: 439_766,
                m_term: 246,
                u_rem_b: 0,
                sc2_b: 0,
                nu_b: 0,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 0,
                y_rem_b: 0,
                header_b: 6_880,
                fold_bs: [9_218, 9_218, 8_194, 8_130, 8_130],
                folds_b: 42_890,
                term_sim_b: 80_706,
                total_sim_b: 130_476,
            },
            Expected {
                id: ProfileId::HonestCameraCropRedact30Mp,
                desc: EditDesc::crop_redact_mid_grey(
                    6000, 5000, 3, 1488, 1248, 3008, 2512, 560, 464, 1904, 1584,
                ),
                n_0: 38_400,
                k_0: 31,
                beta_0: 439_766,
                m_term: 246,
                u_rem_b: 0,
                sc2_b: 0,
                nu_b: 0,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 0,
                y_rem_b: 0,
                header_b: 6_880,
                fold_bs: [9_218, 9_218, 8_194, 8_130, 8_130],
                folds_b: 42_890,
                term_sim_b: 80_706,
                total_sim_b: 130_476,
            },
            Expected {
                id: ProfileId::HonestCameraDownscale2x30Mp,
                desc: EditDesc::Downscale2x { w_in: 6000, h_in: 5000, channels: 3 },
                n_0: 67_856,
                k_0: 66,
                beta_0: 416_321,
                m_term: 252,
                u_rem_b: 3_072,
                sc2_b: 2_432,
                nu_b: 64,
                sc1_b: 1_760,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_568,
                fold_bs: [9_218, 9_218, 9_218, 8_130, 8_130],
                folds_b: 43_914,
                term_sim_b: 81_666,
                total_sim_b: 143_148,
            },
        ];

        for exp in &table {
            let prof = registered_edit_profile(exp.id).unwrap();
            let pv = prof.params_v();
            let n_0 = edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                prof.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            );
            let k_0 = edit_root_row_count(
                pv.kappa,
                pv.kappa2,
                prof.root_cfg.kappa_dw,
                prof.params_rem
                    .as_ref()
                    .map(|pr| (pr.kappa, pr.kappa2, prof.root_cfg.rem.unwrap().kappa_drem)),
            );
            assert_eq!(n_0, exp.n_0);
            assert_eq!(k_0, exp.k_0);
            assert_eq!(prof.root_cfg.beta_0, exp.beta_0);

            let n_fin = prof.schedule.final_witness_len(n_0);
            assert_eq!(prof.schedule.terminal.chunk_width(n_fin), exp.m_term);

            // Check per-level fold bytes.
            let mut beta_cur = prof.root_cfg.beta_0;
            for (lvl, &exp_fb) in prof.schedule.levels.iter().zip(exp.fold_bs.iter()) {
                assert_eq!(lvl.expected_proof_bytes(beta_cur), exp_fb);
                beta_cur = lvl.beta_out;
            }

            // Normative Simultaneous mode size breakdown.
            let sz_sim = prof.expected_proof_size(&exp.desc).unwrap();
            assert_eq!(sz_sim.u_rem_bytes, exp.u_rem_b);
            assert_eq!(sz_sim.sc2_bytes, exp.sc2_b);
            assert_eq!(sz_sim.nu_bits_bytes, exp.nu_b);
            assert_eq!(sz_sim.sc1_bytes, exp.sc1_b);
            assert_eq!(sz_sim.v_w_bytes, exp.v_w_b);
            assert_eq!(sz_sim.y_v_bytes, exp.y_v_b);
            assert_eq!(sz_sim.v_rem_bytes, exp.v_rem_b);
            assert_eq!(sz_sim.y_rem_bytes, exp.y_rem_b);
            assert_eq!(sz_sim.header_bytes, exp.header_b);
            assert_eq!(sz_sim.folds_bytes, exp.folds_b);
            assert_eq!(sz_sim.terminal_bytes, exp.term_sim_b);
            assert_eq!(sz_sim.total_bytes, exp.total_sim_b);
        }
    }

    #[test]
    fn frozen_12mp_all_four_edits_size_formulas_match_spec_exact() {
        struct Expected {
            id: ProfileId,
            desc: EditDesc,
            n_0: usize,
            k_0: usize,
            beta_0: u64,
            m_term: usize,
            u_rem_b: usize,
            sc2_b: usize,
            nu_b: usize,
            sc1_b: usize,
            v_w_b: usize,
            y_v_b: usize,
            v_rem_b: usize,
            y_rem_b: usize,
            header_b: usize,
            fold_bs: [usize; 5],
            folds_b: usize,
            term_sim_b: usize,
            total_sim_b: usize,
        }

        let table = [
            Expected {
                id: ProfileId::HonestCameraCrop12Mp,
                desc: EditDesc::Crop {
                    w_in: 4000,
                    h_in: 3000,
                    channels: 3,
                    x0: 992,
                    y0: 752,
                    cw: 2000,
                    ch: 1504,
                },
                n_0: 25_856,
                k_0: 31,
                beta_0: 317_758,
                m_term: 239,
                u_rem_b: 0,
                sc2_b: 0,
                nu_b: 0,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 0,
                y_rem_b: 0,
                header_b: 6_816,
                fold_bs: [9_154, 9_218, 8_130, 8_130, 8_130],
                folds_b: 42_762,
                term_sim_b: 79_586,
                total_sim_b: 129_164,
            },
            Expected {
                id: ProfileId::HonestCameraGrayscale12Mp,
                desc: EditDesc::Grayscale { w_in: 4000, h_in: 3000 },
                n_0: 66_712,
                k_0: 66,
                beta_0: 357_307,
                m_term: 254,
                u_rem_b: 3_072,
                sc2_b: 2_336,
                nu_b: 224,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_568,
                fold_bs: [9_154, 9_218, 9_218, 8_130, 8_130],
                folds_b: 43_850,
                term_sim_b: 81_986,
                total_sim_b: 143_404,
            },
            Expected {
                id: ProfileId::HonestCameraBoxBlur12Mp,
                desc: EditDesc::BoxBlur { w_in: 4000, h_in: 3000, channels: 3 },
                n_0: 79_904,
                k_0: 66,
                beta_0: 353_910,
                m_term: 259,
                u_rem_b: 3_072,
                sc2_b: 2_528,
                nu_b: 128,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_664,
                fold_bs: [9_154, 9_282, 9_218, 8_130, 8_130],
                folds_b: 43_914,
                term_sim_b: 82_786,
                total_sim_b: 144_364,
            },
            Expected {
                id: ProfileId::HonestCameraResize1080p12Mp,
                desc: EditDesc::Resize {
                    w_in: 4000,
                    h_in: 3000,
                    channels: 3,
                    w_out: 1920,
                    h_out: 1080,
                },
                n_0: 77_776,
                k_0: 66,
                beta_0: 350_642,
                m_term: 259,
                u_rem_b: 3_072,
                sc2_b: 2_240,
                nu_b: 672,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_920,
                fold_bs: [9_154, 9_218, 9_218, 8_130, 8_130],
                folds_b: 43_850,
                term_sim_b: 82_786,
                total_sim_b: 144_556,
            },
            Expected {
                id: ProfileId::HonestCameraRedact12Mp,
                desc: EditDesc::redact_mid_grey(4000, 3000, 3, 1360, 1024, 1264, 944),
                n_0: 25_856,
                k_0: 31,
                beta_0: 317_758,
                m_term: 239,
                u_rem_b: 0,
                sc2_b: 0,
                nu_b: 0,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 0,
                y_rem_b: 0,
                header_b: 6_816,
                fold_bs: [9_154, 9_218, 8_130, 8_130, 8_130],
                folds_b: 42_762,
                term_sim_b: 79_586,
                total_sim_b: 129_164,
            },
            Expected {
                id: ProfileId::HonestCameraCropRedact12Mp,
                desc: EditDesc::crop_redact_mid_grey(
                    4000, 3000, 3, 992, 752, 2000, 1504, 368, 272, 1264, 944,
                ),
                n_0: 25_856,
                k_0: 31,
                beta_0: 317_758,
                m_term: 239,
                u_rem_b: 0,
                sc2_b: 0,
                nu_b: 0,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 0,
                y_rem_b: 0,
                header_b: 6_816,
                fold_bs: [9_154, 9_218, 8_130, 8_130, 8_130],
                folds_b: 42_762,
                term_sim_b: 79_586,
                total_sim_b: 129_164,
            },
            Expected {
                id: ProfileId::HonestCameraDownscale2x12Mp,
                desc: EditDesc::Downscale2x { w_in: 4000, h_in: 3000, channels: 3 },
                n_0: 44_688,
                k_0: 66,
                beta_0: 335_452,
                m_term: 245,
                u_rem_b: 3_072,
                sc2_b: 2_336,
                nu_b: 64,
                sc1_b: 1_696,
                v_w_b: 3_072,
                y_v_b: 2_048,
                v_rem_b: 3_072,
                y_rem_b: 2_048,
                header_b: 17_408,
                fold_bs: [9_154, 9_218, 9_218, 8_130, 8_130],
                folds_b: 43_850,
                term_sim_b: 80_546,
                total_sim_b: 141_804,
            },
        ];

        let cam12 = registered_camera_profile(CameraProfileId::HonestCamera12Mp).unwrap();
        let cam30 = registered_camera_profile(CameraProfileId::HonestCamera30Mp).unwrap();
        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp).unwrap();

        for exp in &table {
            let prof = registered_edit_profile(exp.id).unwrap();
            assert!(prof.validate_registered(&exp.desc));
            assert!(prof.is_compatible_with_camera(&cam12));
            assert!(!prof.is_compatible_with_camera(&cam30));
            assert!(!prof.is_compatible_with_camera(&cam3));
            assert_eq!(select_registered_edit_profile(&exp.desc), Some(prof.clone()));

            let pv = prof.params_v();
            let n_0 = edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                prof.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            );
            let k_0 = edit_root_row_count(
                pv.kappa,
                pv.kappa2,
                prof.root_cfg.kappa_dw,
                prof.params_rem
                    .as_ref()
                    .map(|pr| (pr.kappa, pr.kappa2, prof.root_cfg.rem.unwrap().kappa_drem)),
            );
            assert_eq!(n_0, exp.n_0);
            assert_eq!(k_0, exp.k_0);
            assert_eq!(prof.root_cfg.beta_0, exp.beta_0);

            let n_fin = prof.schedule.final_witness_len(n_0);
            assert_eq!(prof.schedule.terminal.chunk_width(n_fin), exp.m_term);

            // Check per-level fold bytes.
            let mut beta_cur = prof.root_cfg.beta_0;
            for (lvl, &exp_fb) in prof.schedule.levels.iter().zip(exp.fold_bs.iter()) {
                assert_eq!(lvl.expected_proof_bytes(beta_cur), exp_fb);
                beta_cur = lvl.beta_out;
            }

            // Normative Simultaneous mode size breakdown.
            let sz_sim = prof.expected_proof_size(&exp.desc).unwrap();
            assert_eq!(sz_sim.u_rem_bytes, exp.u_rem_b);
            assert_eq!(sz_sim.sc2_bytes, exp.sc2_b);
            assert_eq!(sz_sim.nu_bits_bytes, exp.nu_b);
            assert_eq!(sz_sim.sc1_bytes, exp.sc1_b);
            assert_eq!(sz_sim.v_w_bytes, exp.v_w_b);
            assert_eq!(sz_sim.y_v_bytes, exp.y_v_b);
            assert_eq!(sz_sim.v_rem_bytes, exp.v_rem_b);
            assert_eq!(sz_sim.y_rem_bytes, exp.y_rem_b);
            assert_eq!(sz_sim.header_bytes, exp.header_b);
            assert_eq!(sz_sim.folds_bytes, exp.folds_b);
            assert_eq!(sz_sim.terminal_bytes, exp.term_sim_b);
            assert_eq!(sz_sim.total_bytes, exp.total_sim_b);
        }
    }

    #[test]
    fn one_capture_any_edit_registered_3mp_and_incompatible_camera_rejection() {
        // Capture-time ML-DSA-65 hardware signing key covering ONLY the camera message
        // (independent of any future edit).
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x55u8; mldsa::SEED_BYTES]);

        // 1. Commit and sign ONCE under registered CameraProfile::hc_3mp() for a 64x48x3 capture.
        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp)
            .expect("3 MP camera profile must be registered");
        let (w_in, h_in, ch) = (64usize, 48usize, 3usize);
        let v = sample_image(w_in * h_in * ch, 0x01CA_9702_2026);
        let f = pack_image(&v, &cam3.params);
        let (u_v, t_v) = greyhound::commit(&cam3.params, &f);
        let cam_msg = CameraSignedMsg::from_camera_profile(&cam3, w_in, h_in, ch, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        // 2. From that SINGLE signed camera commitment, prove and verify ALL FOUR edits
        //    (crop, grayscale, 3x3 box blur, and bilinear resize -> 1024x768) under their
        //    respective registered 3 MP edit profiles.
        let edits: [(&str, ProfileId, EditDesc); 4] = [
            (
                "crop",
                ProfileId::HonestCameraCrop3Mp,
                EditDesc::Crop { w_in, h_in, channels: ch, x0: 12, y0: 9, cw: 32, ch: 24 },
            ),
            (
                "grayscale",
                ProfileId::HonestCameraGrayscale3Mp,
                EditDesc::Grayscale { w_in, h_in },
            ),
            (
                "boxblur",
                ProfileId::HonestCameraBoxBlur3Mp,
                EditDesc::BoxBlur { w_in, h_in, channels: ch },
            ),
            (
                "resize",
                ProfileId::HonestCameraResize3Mp,
                EditDesc::Resize { w_in, h_in, channels: ch, w_out: 1024, h_out: 768 },
            ),
        ];

        let mut proofs_by_edit: Vec<(EditProfile, EditDesc, Vec<u8>, Vec<u8>)> = Vec::new();
        for &(label, edit_id, desc) in &edits {
            let edit_prof = registered_edit_profile(edit_id).unwrap();
            assert!(
                edit_prof.is_compatible_with_camera(&cam3),
                "{label}: 3 MP edit profile must share CameraProfile::hc_3mp"
            );
            let (w_pub, proof) =
                prove_edit_compressed(&edit_prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc)
                    .unwrap();
            let bytes = proof.to_bytes(&edit_prof);
            assert!(
                verify_edit_compressed(
                    &edit_prof,
                    &cam_msg,
                    &cam_pk,
                    &cam_sig,
                    &desc,
                    &w_pub,
                    &bytes,
                ),
                "{label}: one-capture verification failed under shared CameraProfile::hc_3mp"
            );
            proofs_by_edit.push((edit_prof, desc, w_pub, bytes));
        }

        // 3. Incompatible camera/edit profile MUST be rejected:
        //    Presenting the HonestCamera3Mp-signed commitment under a 30 MP edit profile
        //    (HonestCameraCrop30Mp / HonestCameraGrayscale30Mp / HonestCameraBoxBlur30Mp)
        //    must fail even with a valid ML-DSA-65 camera signature.
        let crop30 = registered_edit_profile(ProfileId::HonestCameraCrop30Mp).unwrap();
        let gray30 = registered_edit_profile(ProfileId::HonestCameraGrayscale30Mp).unwrap();
        let blur30 = registered_edit_profile(ProfileId::HonestCameraBoxBlur30Mp).unwrap();
        assert!(!crop30.is_compatible_with_camera(&cam3));
        assert!(!verify_edit_compressed(
            &crop30,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &proofs_by_edit[0].1,
            &proofs_by_edit[0].2,
            &proofs_by_edit[0].3,
        ));
        assert!(!verify_edit_compressed(
            &gray30,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &proofs_by_edit[1].1,
            &proofs_by_edit[1].2,
            &proofs_by_edit[1].3,
        ));
        assert!(!verify_edit_compressed(
            &blur30,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &proofs_by_edit[2].1,
            &proofs_by_edit[2].2,
            &proofs_by_edit[2].3,
        ));

        // 4. Cross-edit replay: presenting the grayscale proof bytes under the box-blur edit
        //    profile (or mutating edit_digest) must be rejected.
        assert!(!verify_edit_compressed(
            &proofs_by_edit[2].0,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &proofs_by_edit[2].1,
            &proofs_by_edit[2].2,
            &proofs_by_edit[1].3,
        ));
        let mut tampered_prof = proofs_by_edit[0].0.clone();
        tampered_prof.edit_digest[0] ^= 1;
        assert!(!verify_edit_compressed(
            &tampered_prof,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &proofs_by_edit[0].1,
            &proofs_by_edit[0].2,
            &proofs_by_edit[0].3,
        ));
    }

    #[test]
    fn verifier_key_3mp_completeness_budget_and_tamper_equivalence() {
        use crate::field::P;

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x77u8; mldsa::SEED_BYTES]);
        let (other_pk, _) = mldsa::keypair_from_seed(&[0x88u8; mldsa::SEED_BYTES]);

        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp)
            .expect("3 MP camera profile must be registered");
        let (w_in, h_in, ch) = (64usize, 48usize, 3usize);
        let v = sample_image(w_in * h_in * ch, 0x057E_1E00_2026);
        let f = pack_image(&v, &cam3.params);
        let (u_v, t_v) = greyhound::commit(&cam3.params, &f);
        let cam_msg = CameraSignedMsg::from_camera_profile(&cam3, w_in, h_in, ch, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        let edits: [(&str, ProfileId, EditDesc); 4] = [
            (
                "crop",
                ProfileId::HonestCameraCrop3Mp,
                EditDesc::Crop { w_in, h_in, channels: ch, x0: 12, y0: 9, cw: 32, ch: 24 },
            ),
            (
                "grayscale",
                ProfileId::HonestCameraGrayscale3Mp,
                EditDesc::Grayscale { w_in, h_in },
            ),
            (
                "boxblur",
                ProfileId::HonestCameraBoxBlur3Mp,
                EditDesc::BoxBlur { w_in, h_in, channels: ch },
            ),
            (
                "resize",
                ProfileId::HonestCameraResize3Mp,
                EditDesc::Resize { w_in, h_in, channels: ch, w_out: 1024, h_out: 768 },
            ),
        ];

        let mut proofs: Vec<(EditProfile, VerifierKey, EditDesc, Vec<u8>, Vec<u8>)> = Vec::new();
        for &(label, edit_id, desc) in &edits {
            let prof = registered_edit_profile(edit_id).unwrap();
            let (w_pub, proof) =
                prove_edit_compressed(&prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc).unwrap();
            let bytes = proof.to_bytes(&prof);

            // Baseline unkeyed verifier accepts (timed at 1T for diagnostic visibility).
            let (ok_unkeyed_1t, vt_unkeyed_1t) = verify_edit_compressed_with_timings(
                &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, 1,
            );
            assert!(ok_unkeyed_1t, "{label}: unkeyed verifier (1T) failed");
            assert!(
                verify_edit_compressed(&prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes),
                "{label}: unkeyed verifier failed"
            );

            // Default 64 MB phone-budget VerifierKey accepts at both 1 thread and default threads.
            let vk_t0 = Instant::now();
            let vk = VerifierKey::new(&prof);
            let vk_build_s = vk_t0.elapsed().as_secs_f64();
            assert!(vk.is_registered(), "{label}: registered profile must yield registered vk");
            assert!(
                vk.size_bytes() <= DEFAULT_VERIFIER_KEY_BUDGET_BYTES,
                "{label}: vk_bytes={} exceeded 64 MB cap",
                vk.size_bytes()
            );
            assert!(
                vk.cached_matrix_entries() > 0 && vk.cached_matrix_entries() <= vk.total_matrix_entries(),
                "{label}: unexpected cached entry count"
            );
            assert!(
                verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
                ),
                "{label}: keyed verifier (default threads) failed"
            );
            let (ok_1t, vt_1t) = verify_edit_compressed_with_key_timings(
                &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, 1,
            );
            assert!(ok_1t, "{label}: keyed verifier (1 thread) failed");
            eprintln!(
                "3mp_{label}: vk_build={vk_build_s:.4}s vk_bytes={} ({:.1}MB / {:.1}MB total mats) \
                 unkeyed_1t={:.4}s (root={:.4}s f1={:.4}s f2..5={:.4}s term={:.4}s) -> \
                 keyed_1t={:.4}s (root={:.6}s f1={:.4}s f2..5={:.4}s term={:.4}s)",
                vk.size_bytes(),
                vk.cached_matrix_bytes() as f64 / 1e6,
                vk.total_matrix_bytes() as f64 / 1e6,
                vt_unkeyed_1t.total_s,
                vt_unkeyed_1t.root_compile_s,
                vt_unkeyed_1t.folds_s.first().copied().unwrap_or(0.0),
                vt_unkeyed_1t.folds_s.iter().skip(1).sum::<f64>(),
                vt_unkeyed_1t.terminal_s,
                vt_1t.total_s,
                vt_1t.root_compile_s,
                vt_1t.folds_s.first().copied().unwrap_or(0.0),
                vt_1t.folds_s.iter().skip(1).sum::<f64>(),
                vt_1t.terminal_s,
            );

            proofs.push((prof, vk, desc, w_pub, bytes));
        }

        // Test partial-budget (16 MB) and bias-only (0 B) VerifierKeys on 3 MP crop to verify
        // partial-column fallback and streaming tail match unkeyed verification identically.
        {
            let (prof, _, desc, w_pub, bytes) = &proofs[0];
            let vk_bias_only = VerifierKey::with_budget_bytes(prof, 0, default_threads());
            assert_eq!(vk_bias_only.cached_matrix_entries(), 0);
            assert!(vk_bias_only.size_bytes() < 64_000);
            assert!(verify_edit_compressed_with_key_timings(
                &vk_bias_only,
                &cam_msg,
                &cam_pk,
                &cam_sig,
                desc,
                w_pub,
                bytes,
                1,
            )
            .0);

            let vk_partial = VerifierKey::with_budget_bytes(prof, 16_000_000, default_threads());
            assert!(vk_partial.size_bytes() <= 16_000_000);
            assert!(vk_partial.cached_matrix_entries() > 0);
            assert!(!vk_partial.is_full_cache());
            assert!(verify_edit_compressed_with_key_timings(
                &vk_partial,
                &cam_msg,
                &cam_pk,
                &cam_sig,
                desc,
                w_pub,
                bytes,
                1,
            )
            .0);
        }

        // Tamper & rejection equivalence on 3 MP crop (reusing the full rejection matrix).
        let (crop_prof, crop_vk, crop_desc, crop_w, crop_bytes) = &proofs[0];

        // Wrong camera pk / flipped camera signature.
        assert!(!verify_edit_compressed_with_key(
            crop_vk, &cam_msg, &other_pk, &cam_sig, crop_desc, crop_w, crop_bytes
        ));
        let mut bad_sig = cam_sig.clone();
        bad_sig.0[42] ^= 1;
        assert!(!verify_edit_compressed_with_key(
            crop_vk, &cam_msg, &cam_pk, &bad_sig, crop_desc, crop_w, crop_bytes
        ));

        // Every mutated CameraSignedMsg field rejected.
        let bad_msgs: [(&str, fn(&mut CameraSignedMsg)); 9] = [
            ("camera_profile_id", |m| m.camera_profile_id = CameraProfileId::HonestCamera30Mp),
            ("camera_digest", |m| m.camera_digest[0] ^= 1),
            ("width", |m| m.width += 1),
            ("height", |m| m.height += 1),
            ("channels", |m| m.channels = 1),
            ("m_v", |m| m.m_v *= 2),
            ("r_v", |m| m.r_v += 1),
            ("u_v_len", |m| {
                m.u_v.pop();
            }),
            ("u_v_non_canon", |m| m.u_v[0].0[0] = F(P)),
        ];
        for (tag, mutate) in bad_msgs {
            let mut m = cam_msg.clone();
            mutate(&mut m);
            let sig_m = if m.try_to_bytes().is_some() {
                m.sign_deterministic(&cam_sk)
            } else {
                cam_sig.clone()
            };
            assert!(
                !verify_edit_compressed_with_key(
                    crop_vk, &m, &cam_pk, &sig_m, crop_desc, crop_w, crop_bytes
                ),
                "keyed verifier accepted mutated cam_msg.{tag}"
            );
        }

        // Output pixel tamper, header/fold/terminal byte tampers, and truncation rejected across
        // both crop (divisor == 1) and grayscale (divisor > 1).
        for idx in [0usize, 1usize] {
            let (_, vk, desc, w_pub, bytes) = &proofs[idx];
            let mut bad_w = w_pub.clone();
            bad_w[0] ^= 1;
            assert!(!verify_edit_compressed_with_key(
                vk, &cam_msg, &cam_pk, &cam_sig, desc, &bad_w, bytes
            ));

            for pos in [0usize, bytes.len() / 2, bytes.len() - 1] {
                let mut bad_b = bytes.clone();
                bad_b[pos] ^= 1;
                assert!(!verify_edit_compressed_with_key(
                    vk, &cam_msg, &cam_pk, &cam_sig, desc, w_pub, &bad_b
                ));
            }
            assert!(!verify_edit_compressed_with_key(
                vk,
                &cam_msg,
                &cam_pk,
                &cam_sig,
                desc,
                w_pub,
                &bytes[..bytes.len() - 1],
            ));
        }

        // Cross-edit replay: grayscale proof bytes under boxblur VerifierKey rejected.
        assert!(!verify_edit_compressed_with_key(
            &proofs[2].1,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &proofs[2].2,
            &proofs[2].3,
            &proofs[1].4,
        ));

        // Incompatible camera/edit profile (30 MP crop VerifierKey rejects 3 MP proof).
        let crop30 = registered_edit_profile(ProfileId::HonestCameraCrop30Mp).unwrap();
        let crop30_vk = VerifierKey::with_budget_bytes(&crop30, 0, default_threads());
        assert!(!verify_edit_compressed_with_key(
            &crop30_vk, &cam_msg, &cam_pk, &cam_sig, crop_desc, crop_w, crop_bytes
        ));

        // Tampered edit_digest on registered profile rejected without panicking.
        let mut tampered_prof = crop_prof.clone();
        tampered_prof.edit_digest[0] ^= 1;
        let tampered_vk = VerifierKey::new(&tampered_prof);
        assert!(!tampered_vk.is_registered());
        assert!(!verify_edit_compressed_with_key(
            &tampered_vk, &cam_msg, &cam_pk, &cam_sig, crop_desc, crop_w, crop_bytes
        ));

        // Unregistered InsecureTestOnly profile rejected by keyed authenticated verifier.
        let test_prof =
            EditProfile::insecure_test_edit_profile(crop_desc, [0x99u8; 32], 4, 5, 5, 4, 2);
        let f_t = pack_image(&v, test_prof.params_v());
        let (u_t, t_t) = greyhound::commit(test_prof.params_v(), &f_t);
        let msg_t = CameraSignedMsg::from_edit_profile(&test_prof, crop_desc, u_t.clone());
        let sig_t = msg_t.sign_deterministic(&cam_sk);
        let (w_t, p_t) =
            prove_edit_compressed(&test_prof, &f_t, &u_t, &t_t, &cam_pk, &sig_t, crop_desc)
                .unwrap();
        let b_t = p_t.to_bytes(&test_prof);
        let test_vk = VerifierKey::with_budget_bytes(&test_prof, 0, default_threads());
        assert!(!test_vk.is_registered());
        assert!(!verify_edit_compressed_with_key(
            &test_vk, &msg_t, &cam_pk, &sig_t, crop_desc, &w_t, &b_t
        ));

        // Overflowing/malformed profile never panics in VerifierKey::new and is rejected.
        let mut bad_overflow = crop_prof.clone();
        bad_overflow.camera.params.kappa = usize::MAX / 4;
        let bad_vk = VerifierKey::new(&bad_overflow);
        assert!(!bad_vk.is_registered());
        assert!(!verify_edit_compressed_with_key(
            &bad_vk, &cam_msg, &cam_pk, &cam_sig, crop_desc, crop_w, crop_bytes
        ));
    }

    #[test]
    fn redact_profile_sizes_3mp_12mp_30mp_match_exact() {
        let cases: [(ProfileId, EditDesc, usize, u64, usize, usize, usize, usize); 3] = [
            (
                ProfileId::HonestCameraRedact3Mp,
                EditDesc::redact_mid_grey(2048, 1536, 3, 704, 528, 640, 480),
                20_480,
                200_149,
                6_688,
                42_698,
                79_746,
                129_132,
            ),
            (
                ProfileId::HonestCameraRedact12Mp,
                EditDesc::redact_mid_grey(4000, 3000, 3, 1360, 1024, 1264, 944),
                25_856,
                317_758,
                6_816,
                42_762,
                79_586,
                129_164,
            ),
            (
                ProfileId::HonestCameraRedact30Mp,
                EditDesc::redact_mid_grey(6000, 5000, 3, 2048, 1712, 1904, 1584),
                38_400,
                439_766,
                6_880,
                42_890,
                80_706,
                130_476,
            ),
        ];
        for (id, desc, exp_n0, exp_beta0, exp_hdr, exp_folds, exp_term, exp_total) in cases {
            let prof = registered_edit_profile(id).expect("redact profile must be registered");
            assert!(prof.validate_registered(&desc));
            assert_eq!(prof.root_cfg.beta_0, exp_beta0);
            let pv = prof.params_v();
            assert_eq!(edit_root_witness_len(pv.kappa, pv.r, pv.m, None), exp_n0);
            let sz = prof.expected_proof_size(&desc).expect("size formula must succeed");
            assert_eq!(sz.u_rem_bytes, 0);
            assert_eq!(sz.sc2_bytes, 0);
            assert_eq!(sz.nu_bits_bytes, 0);
            assert_eq!(sz.v_rem_bytes, 0);
            assert_eq!(sz.y_rem_bytes, 0);
            assert_eq!(sz.header_bytes, exp_hdr);
            assert_eq!(sz.folds_bytes, exp_folds);
            assert_eq!(sz.terminal_bytes, exp_term);
            assert_eq!(sz.total_bytes, exp_total);
        }
    }

    #[test]
    fn compressed_redact_3mp_end_to_end_and_tampers() {
        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp).unwrap();
        let prof = registered_edit_profile(ProfileId::HonestCameraRedact3Mp).unwrap();
        assert!(prof.is_compatible_with_camera(&cam3));
        let vk = VerifierKey::with_budget_bytes(&prof, 0, default_threads());
        assert!(vk.is_registered());

        let (w_in, h_in, ch) = (64usize, 48usize, 3usize);
        let v = sample_image(w_in * h_in * ch, 0x5EED_8ED4);
        let f = pack_image(&v, &cam3.params);
        let (u_v, t_v) = greyhound::commit_with_threads(&cam3.params, &f, default_threads());
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x5Au8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_camera_profile(&cam3, w_in, h_in, ch, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        // Test both default black (color = 0) and a non-zero public constant colour (color = 173).
        let descs = [
            EditDesc::redact_black(w_in, h_in, ch, 16, 12, 32, 24),
            EditDesc::Redact { w_in, h_in, channels: ch, x0: 16, y0: 12, rw: 32, rh: 24, color: 173 },
        ];

        for desc in descs {
            assert!(prof.validate_registered(&desc));
            let (w_pub, proof) =
                prove_edit_compressed(&prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc).unwrap();
            let bytes = proof.to_bytes(&prof);
            let exp_sz = prof.expected_proof_size(&desc).unwrap();
            assert_eq!(bytes.len(), exp_sz.total_bytes);
            assert_eq!(bytes.len(), 129_132);
            assert!(verify_edit_compressed(&prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes));
            assert!(verify_edit_compressed_with_key(
                &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));

            // 1. Changing one outside pixel must be rejected.
            {
                let mut bad_w = w_pub.clone();
                bad_w[0] ^= 1; // (x=0, y=0) is outside [16, 48) x [12, 36)
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
            }

            // 2. Changing one inside pixel must be rejected.
            {
                let mut bad_w = w_pub.clone();
                let inside = (12 * w_in + 16) * ch;
                bad_w[inside] ^= 1;
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
            }

            // 3. Changing the redaction box (shifted or resized) must be rejected — both against
            //    the original output image and against an output image repainted to the new box.
            let EditDesc::Redact { x0, y0, rw, rh, color, .. } = desc else { unreachable!() };
            let alt_boxes = [
                EditDesc::Redact { w_in, h_in, channels: ch, x0: x0 + 1, y0, rw, rh, color },
                EditDesc::Redact { w_in, h_in, channels: ch, x0, y0, rw: rw - 1, rh, color },
                EditDesc::Redact { w_in, h_in, channels: ch, x0, y0: y0 + 1, rw, rh: rh - 1, color },
            ];
            for alt_desc in alt_boxes {
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_pub, &bytes
                ));
                let (w_alt, _) = alt_desc.apply(&v);
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_alt, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_alt, &bytes
                ));
            }

            // 4. Changing the constant colour must be rejected — both with original w_pub and with
            //    w_pub repainted to the altered colour.
            let alt_color_desc = EditDesc::Redact {
                w_in,
                h_in,
                channels: ch,
                x0,
                y0,
                rw,
                rh,
                color: color.wrapping_add(1),
            };
            assert!(!verify_edit_compressed(
                &prof, &cam_msg, &cam_pk, &cam_sig, &alt_color_desc, &w_pub, &bytes
            ));
            let (w_alt_color, _) = alt_color_desc.apply(&v);
            assert!(!verify_edit_compressed(
                &prof, &cam_msg, &cam_pk, &cam_sig, &alt_color_desc, &w_alt_color, &bytes
            ));
            assert!(!verify_edit_compressed_with_key(
                &vk, &cam_msg, &cam_pk, &cam_sig, &alt_color_desc, &w_alt_color, &bytes
            ));

            // 5. Forging a fresh proof for a tampered outside pixel must fail verification.
            {
                let mut forged_w = w_pub.clone();
                forged_w[0] ^= 1;
                let forged_proof = prove_edit_compressed_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_pk,
                    &cam_sig,
                    &desc,
                    &forged_w,
                    vec![0u64; forged_w.len()],
                    None,
                    default_threads(),
                );
                let forged_bytes = forged_proof.to_bytes(&prof);
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &forged_w, &forged_bytes
                ));
            }

            // 6. Cross-edit replay: redaction proof rejected under crop profile.
            let crop_prof = registered_edit_profile(ProfileId::HonestCameraCrop3Mp).unwrap();
            assert!(!verify_edit_compressed(
                &crop_prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));
        }
    }

    #[test]
    fn crop_redact_profile_sizes_3mp_12mp_30mp_match_exact() {
        let cases: [(ProfileId, EditDesc, usize, u64, usize, usize, usize, usize); 3] = [
            (
                ProfileId::HonestCameraCropRedact3Mp,
                EditDesc::crop_redact_mid_grey(
                    2048, 1536, 3, 512, 384, 1024, 768, 192, 144, 640, 480,
                ),
                20_480,
                200_149,
                6_688,
                42_698,
                79_746,
                129_132,
            ),
            (
                ProfileId::HonestCameraCropRedact12Mp,
                EditDesc::crop_redact_mid_grey(
                    4000, 3000, 3, 992, 752, 2000, 1504, 368, 272, 1264, 944,
                ),
                25_856,
                317_758,
                6_816,
                42_762,
                79_586,
                129_164,
            ),
            (
                ProfileId::HonestCameraCropRedact30Mp,
                EditDesc::crop_redact_mid_grey(
                    6000, 5000, 3, 1488, 1248, 3008, 2512, 560, 464, 1904, 1584,
                ),
                38_400,
                439_766,
                6_880,
                42_890,
                80_706,
                130_476,
            ),
        ];
        for (id, desc, exp_n0, exp_beta0, exp_hdr, exp_folds, exp_term, exp_total) in cases {
            let prof =
                registered_edit_profile(id).expect("crop-redact profile must be registered");
            assert!(prof.validate_registered(&desc));
            assert_eq!(prof.root_cfg.beta_0, exp_beta0);
            let pv = prof.params_v();
            assert_eq!(edit_root_witness_len(pv.kappa, pv.r, pv.m, None), exp_n0);
            let sz = prof.expected_proof_size(&desc).expect("size formula must succeed");
            assert_eq!(sz.u_rem_bytes, 0);
            assert_eq!(sz.sc2_bytes, 0);
            assert_eq!(sz.nu_bits_bytes, 0);
            assert_eq!(sz.v_rem_bytes, 0);
            assert_eq!(sz.y_rem_bytes, 0);
            assert_eq!(sz.header_bytes, exp_hdr);
            assert_eq!(sz.folds_bytes, exp_folds);
            assert_eq!(sz.terminal_bytes, exp_term);
            assert_eq!(sz.total_bytes, exp_total);
        }
    }

    #[test]
    fn compressed_crop_redact_3mp_end_to_end_and_tampers() {
        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp).unwrap();
        let prof = registered_edit_profile(ProfileId::HonestCameraCropRedact3Mp).unwrap();
        assert!(prof.is_compatible_with_camera(&cam3));
        let vk = VerifierKey::with_budget_bytes(&prof, 0, default_threads());
        assert!(vk.is_registered());

        let crop_prof = registered_edit_profile(ProfileId::HonestCameraCrop3Mp).unwrap();
        let redact_prof = registered_edit_profile(ProfileId::HonestCameraRedact3Mp).unwrap();

        let (w_in, h_in, ch) = (64usize, 48usize, 3usize);
        let v = sample_image(w_in * h_in * ch, 0x5EED_C90D);
        let f = pack_image(&v, &cam3.params);
        let (u_v, t_v) = greyhound::commit_with_threads(&cam3.params, &f, default_threads());
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x5Bu8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_camera_profile(&cam3, w_in, h_in, ch, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        // Test both default black (color = 0) and a non-zero public constant colour (color = 173).
        let descs = [
            EditDesc::crop_redact_black(w_in, h_in, ch, 12, 8, 36, 28, 8, 6, 16, 12),
            EditDesc::CropRedact {
                w_in,
                h_in,
                channels: ch,
                crop_x0: 12,
                crop_y0: 8,
                cw: 36,
                ch: 28,
                box_x0: 8,
                box_y0: 6,
                rw: 16,
                rh: 12,
                color: 173,
            },
        ];

        for desc in descs {
            assert!(prof.validate_registered(&desc));
            let (w_pub, proof) =
                prove_edit_compressed(&prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc).unwrap();
            let bytes = proof.to_bytes(&prof);
            let exp_sz = prof.expected_proof_size(&desc).unwrap();
            assert_eq!(bytes.len(), exp_sz.total_bytes);
            assert_eq!(bytes.len(), 129_132);
            assert!(verify_edit_compressed(&prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes));
            assert!(verify_edit_compressed_with_key(
                &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));

            let EditDesc::CropRedact {
                crop_x0,
                crop_y0,
                cw,
                ch: crop_h,
                box_x0,
                box_y0,
                rw,
                rh,
                color,
                ..
            } = desc
            else {
                unreachable!()
            };

            // 1. Changing one outside pixel (inside crop, outside box) must be rejected.
            {
                let mut bad_w = w_pub.clone();
                bad_w[0] ^= 1; // (x=0, y=0) in crop is outside box [8, 24) x [6, 18)
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
            }

            // 2. Changing one inside box pixel must be rejected.
            {
                let mut bad_w = w_pub.clone();
                let inside = (box_y0 * cw + box_x0) * ch;
                bad_w[inside] ^= 1;
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes
                ));
            }

            // 3. Shifting or resizing the crop rectangle must be rejected — both against the
            //    original output image and against an output image recomputed for the shifted crop.
            let alt_crops = [
                EditDesc::CropRedact {
                    w_in,
                    h_in,
                    channels: ch,
                    crop_x0: crop_x0 + 1,
                    crop_y0,
                    cw,
                    ch: crop_h,
                    box_x0,
                    box_y0,
                    rw,
                    rh,
                    color,
                },
                EditDesc::CropRedact {
                    w_in,
                    h_in,
                    channels: ch,
                    crop_x0,
                    crop_y0: crop_y0 + 1,
                    cw,
                    ch: crop_h,
                    box_x0,
                    box_y0,
                    rw,
                    rh,
                    color,
                },
                EditDesc::CropRedact {
                    w_in,
                    h_in,
                    channels: ch,
                    crop_x0,
                    crop_y0,
                    cw: cw - 1,
                    ch: crop_h,
                    box_x0,
                    box_y0,
                    rw,
                    rh,
                    color,
                },
            ];
            for alt_desc in alt_crops {
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_pub, &bytes
                ));
                let (w_alt, _) = alt_desc.apply(&v);
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_alt, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_alt, &bytes
                ));
            }

            // 4. Shifting or resizing the redaction box must be rejected — both against original
            //    w_pub and against w_alt repainted to the shifted box.
            let alt_boxes = [
                EditDesc::CropRedact {
                    w_in,
                    h_in,
                    channels: ch,
                    crop_x0,
                    crop_y0,
                    cw,
                    ch: crop_h,
                    box_x0: box_x0 + 1,
                    box_y0,
                    rw,
                    rh,
                    color,
                },
                EditDesc::CropRedact {
                    w_in,
                    h_in,
                    channels: ch,
                    crop_x0,
                    crop_y0,
                    cw,
                    ch: crop_h,
                    box_x0,
                    box_y0: box_y0 + 1,
                    rw,
                    rh,
                    color,
                },
                EditDesc::CropRedact {
                    w_in,
                    h_in,
                    channels: ch,
                    crop_x0,
                    crop_y0,
                    cw,
                    ch: crop_h,
                    box_x0,
                    box_y0,
                    rw: rw - 1,
                    rh: rh - 1,
                    color,
                },
            ];
            for alt_desc in alt_boxes {
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_pub, &bytes
                ));
                let (w_alt, _) = alt_desc.apply(&v);
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_alt, &bytes
                ));
                assert!(!verify_edit_compressed_with_key(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &alt_desc, &w_alt, &bytes
                ));
            }

            // 5. Changing the constant colour must be rejected — both with original w_pub and with
            //    w_pub repainted to the altered colour.
            let alt_color_desc = EditDesc::CropRedact {
                w_in,
                h_in,
                channels: ch,
                crop_x0,
                crop_y0,
                cw,
                ch: crop_h,
                box_x0,
                box_y0,
                rw,
                rh,
                color: color.wrapping_add(1),
            };
            assert!(!verify_edit_compressed(
                &prof, &cam_msg, &cam_pk, &cam_sig, &alt_color_desc, &w_pub, &bytes
            ));
            let (w_alt_color, _) = alt_color_desc.apply(&v);
            assert!(!verify_edit_compressed(
                &prof, &cam_msg, &cam_pk, &cam_sig, &alt_color_desc, &w_alt_color, &bytes
            ));
            assert!(!verify_edit_compressed_with_key(
                &vk, &cam_msg, &cam_pk, &cam_sig, &alt_color_desc, &w_alt_color, &bytes
            ));

            // 6. Forging a fresh proof for a tampered outside pixel must fail verification.
            {
                let mut forged_w = w_pub.clone();
                forged_w[0] ^= 1;
                let forged_proof = prove_edit_compressed_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_pk,
                    &cam_sig,
                    &desc,
                    &forged_w,
                    vec![0u64; forged_w.len()],
                    None,
                    default_threads(),
                );
                let forged_bytes = forged_proof.to_bytes(&prof);
                assert!(!verify_edit_compressed(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &forged_w, &forged_bytes
                ));
            }

            // 7. Replay as plain Crop must be rejected (both under CropRedact desc and matching Crop desc).
            let plain_crop = EditDesc::Crop {
                w_in,
                h_in,
                channels: ch,
                x0: crop_x0,
                y0: crop_y0,
                cw,
                ch: crop_h,
            };
            let (w_plain_crop, _) = plain_crop.apply(&v);
            assert!(!verify_edit_compressed(
                &crop_prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));
            assert!(!verify_edit_compressed(
                &crop_prof, &cam_msg, &cam_pk, &cam_sig, &plain_crop, &w_pub, &bytes
            ));
            assert!(!verify_edit_compressed(
                &crop_prof, &cam_msg, &cam_pk, &cam_sig, &plain_crop, &w_plain_crop, &bytes
            ));

            // 8. Replay as plain Redact must be rejected (both under CropRedact desc and matching Redact desc).
            let plain_redact = EditDesc::Redact {
                w_in,
                h_in,
                channels: ch,
                x0: crop_x0 + box_x0,
                y0: crop_y0 + box_y0,
                rw,
                rh,
                color,
            };
            let (w_plain_redact, _) = plain_redact.apply(&v);
            assert!(!verify_edit_compressed(
                &redact_prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ));
            assert!(!verify_edit_compressed(
                &redact_prof, &cam_msg, &cam_pk, &cam_sig, &plain_redact, &w_pub, &bytes
            ));
            assert!(!verify_edit_compressed(
                &redact_prof, &cam_msg, &cam_pk, &cam_sig, &plain_redact, &w_plain_redact, &bytes
            ));
        }
    }

    #[test]
    fn zk_crop_root_layout_and_small_e2e_completeness_and_tamper() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        // 1. Check exact ZK crop root layouts on 30 MP, 12 MP, and 3 MP cameras.
        for (cam, exp_ell_v, exp_ell0, exp_k_alg, exp_m_alg, exp_n0) in [
            (CameraProfile::hc_cam_30mp_zk(), 27usize, 22usize, 125usize, 8usize, 38_768usize),
            (CameraProfile::hc_cam_12mp_zk(), 26usize, 21usize, 120usize, 8usize, 26_224usize),
            (CameraProfile::hc_cam_3mp_zk(), 24usize, 21usize, 116usize, 8usize, 20_848usize),
        ] {
            let layout = ZkCropRootLayout::compute(
                &cam.params,
                DEFAULT_KAPPA_DW,
                DEFAULT_KAPPA_ALG,
                ROOT_BLIND_BITS,
                ROOT_BLIND_BITS,
                None,
            )
            .expect("ZK crop root layout");
            assert_eq!(layout.ell_v, exp_ell_v);
            assert_eq!(layout.ell_norm_0, exp_ell0);
            assert_eq!(layout.k_alg, exp_k_alg);
            assert_eq!(layout.m_alg_rings, exp_m_alg);
            assert_eq!(layout.m_cam_blind, 165);
            assert_eq!(layout.m_vw_blind, 69);
            assert_eq!(layout.m_alg_blind, 69);
            assert_eq!(layout.num_vars, exp_n0);
        }

        // 2. End-to-end ZK crop on a small 6-level insecure test profile (fast local test).
        let desc = EditDesc::Crop {
            w_in: 16,
            h_in: 12,
            channels: 3,
            x0: 4,
            y0: 3,
            cw: 8,
            ch: 6,
        };
        let pp_seed = [0x5Au8; 32];
        let prof = EditProfile::insecure_test_crop_zk_profile(
            &desc,
            pp_seed,
            2,
            2,
            2,
            2,
            [6, 4, 3, 3, 3, 3],
            [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)],
            3,
            3,
        );
        assert!(prof.is_zk());
        assert!(prof.validate(&desc));
        assert!(!prof.is_registered());

        let v = sample_image(desc.input_len().unwrap(), 0x57E1_E20B);
        let f = pack_image(&v, prof.params_v());
        let cam_blind_seed = [0xC3u8; zk::SECRET_SEED_BYTES];
        let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
            &prof.camera,
            &f,
            Some(&cam_blind_seed),
            1,
        );
        // Must match signer::commit_frame_fast_for_profile_with_seed bit-for-bit.
        let u_fast = crate::signer::commit_frame_fast_for_profile_with_seed(
            &v,
            &prof.camera,
            Some(&cam_blind_seed),
            1,
        );
        assert!(u_v == u_fast, "ZK camera commitment must match commit_frame_fast_for_profile_with_seed");

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x99u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);
        let mut rng = Shake256Rng::from_seed(b"test-zk-crop-small", &[0x99u8; zk::SECRET_SEED_BYTES]);
        let (w_pub, proof, timings) = prove_edit_compressed_zk_with_rng_and_timings(
            &prof,
            &f,
            &u_v,
            &t_v,
            &cam_blind_seed,
            &cam_pk,
            &cam_sig,
            &desc,
            &mut rng,
            2,
        )
        .unwrap();
        assert!(proof.is_zk());
        assert_eq!(timings.zk_jl_tries.len(), 6);
        assert!(timings.zk_terminal_jl_tries >= 1);
        assert!(timings.zk_terminal_rej1_tries.0 >= 1);
        assert!(timings.zk_terminal_rej1_tries.1 >= 1);

        let bytes = proof.to_bytes(&prof);
        let exp_sz = prof.expected_proof_size(&desc).expect("expected size");
        assert_eq!(bytes.len(), exp_sz.total_bytes);
        assert_eq!(proof.size_breakdown(&prof), exp_sz);
        assert_eq!(exp_sz.y_v_bytes, 0);
        assert_eq!(exp_sz.u_alg_bytes, 2 * D * 8);

        let decoded = CompressedEditProof::from_bytes(&bytes, &prof, &desc)
            .expect("canonical ZK proof must decode");
        assert!(decoded == proof);

        assert!(
            verify_edit_relation_unauthenticated(
                &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
            ),
            "honest small ZK crop proof must verify"
        );
        assert!(
            verify_edit_relation_unauthenticated_struct(
                &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &proof, 2
            )
            .0,
            "honest small ZK crop struct must verify"
        );

        // 3. Tamper every wire component of the ZK proof.
        let assert_bad = |label: &str, mutator: &dyn Fn(&mut ZkCompressedEditProof)| {
            let mut p = proof.clone();
            mutator(p.zk.as_mut().unwrap());
            let b = p.to_bytes(&prof);
            assert!(
                !verify_edit_relation_unauthenticated(
                    &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &b
                ),
                "{label}: tampered ZK proof must be rejected"
            );
        };
        assert_bad("u_alg", &|z| z.header.u_alg[0].0[0] = z.header.u_alg[0].0[0].add(F::ONE));
        assert_bad("sc1.mask_sum", &|z| {
            z.header.sc1.mask_sum = z.header.sc1.mask_sum.add(Fq4::ONE)
        });
        assert_bad("sc1.round_poly", &|z| {
            z.header.sc1.round_polys[0][1] = z.header.sc1.round_polys[0][1].add(Fq4::ONE)
        });
        assert_bad("v_w", &|z| z.header.v_w[0].0[0] = z.header.v_w[0].0[0].add(F::ONE));
        assert_bad("fold1.u1", &|z| z.folds[0].u1[0].0[0] = z.folds[0].u1[0].0[0].add(F::ONE));
        assert!(proof.zk.as_ref().unwrap().folds[0].u_jl.is_none());
        assert_bad("fold1.p_jl", &|z| z.folds[0].p_jl[0] ^= 1);
        assert_bad("fold1.sign_schnorr", &|z| {
            { let sg = z.folds[0].sign_schnorr.as_mut().unwrap(); sg.z = sg.z.add(Fq4::ONE) }
        });
        assert_bad("fold1.norm_proof", &|z| {
            z.folds[0].norm_proof.sumcheck.mask_sum =
                z.folds[0].norm_proof.sumcheck.mask_sum.add(Fq4::ONE)
        });
        assert_bad("fold1.b_lifts", &|z| {
            z.folds[0].b_lifts[0].0[1] = z.folds[0].b_lifts[0].0[1].add(F::ONE)
        });
        assert_bad("fold1.u2", &|z| z.folds[0].u2[0].0[0] = z.folds[0].u2[0].0[0].add(F::ONE));
        assert_bad("term.t_term", &|z| {
            z.terminal.t_term[0][0].0[0] = z.terminal.t_term[0][0].0[0].add(F::ONE)
        });
        assert_bad("term.u_mu", &|z| {
            z.terminal.u_mu[0].0[0] = z.terminal.u_mu[0].0[0].add(F::ONE)
        });
        assert_bad("term.h_wire", &|z| {
            z.terminal.h_wire[0].0[0] = z.terminal.h_wire[0].0[0].add(F::ONE)
        });
        assert_bad("term.g1_tilde", &|z| {
            z.terminal.g1_tilde[0].0[0] = z.terminal.g1_tilde[0].0[0].add(F::ONE)
        });
        assert_bad("term.z_s", &|z| z.terminal.z_s[0][0] ^= 1);
        assert_bad("term.z_mu", &|z| z.terminal.z_mu[0][0] ^= 1);

        // Tamper public statement (u_v, w_pub), truncation, trailing byte, cross-mode replay.
        let mut u_bad = u_v.clone();
        u_bad[0].0[0] = u_bad[0].0[0].add(F::ONE);
        assert!(!verify_edit_relation_unauthenticated(
            &prof, &u_bad, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
        ));
        let mut w_bad = w_pub.clone();
        w_bad[0] ^= 1;
        assert!(!verify_edit_relation_unauthenticated(
            &prof, &u_v, &cam_pk, &cam_sig, &desc, &w_bad, &bytes
        ));
        assert!(CompressedEditProof::from_bytes(&bytes[..bytes.len() - 1], &prof, &desc).is_none());
        let mut ext = bytes.clone();
        ext.push(0);
        assert!(CompressedEditProof::from_bytes(&ext, &prof, &desc).is_none());

        // Cross-mode: non-ZK profile rejects ZK bytes and ZK struct.
        let nonzk_prof = EditProfile::insecure_test_edit_profile(&desc, pp_seed, 2, 2, 2, 2, 3);
        assert!(CompressedEditProof::from_bytes(&bytes, &nonzk_prof, &desc).is_none());
        assert!(
            !verify_edit_relation_unauthenticated_struct(
                &nonzk_prof, &u_v, &cam_pk, &cam_sig, &desc, &w_pub, &proof, 1
            )
            .0
        );
    }

    #[test]
    fn zk_crop_3mp_authenticated_e2e_completeness_tamper_and_cross_mode() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        let threads = default_threads();
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x3Au8; mldsa::SEED_BYTES]);
        let (other_pk, other_sk) = mldsa::keypair_from_seed(&[0x3Bu8; mldsa::SEED_BYTES]);

        let prof_zk = registered_edit_profile(ProfileId::HonestCameraCrop3MpZk)
            .expect("hc_crop_3mp_zk must be registered");
        let prof_nonzk = registered_edit_profile(ProfileId::HonestCameraCrop3Mp)
            .expect("hc_crop_3mp must be registered");

        // Full 3 MP RGB image (2048 x 1536 x 3 = 9,437,184 B) cropped to 1024 x 768 x 3.
        let desc = EditDesc::Crop {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            x0: 512,
            y0: 384,
            cw: 1024,
            ch: 768,
        };
        assert!(prof_zk.validate_registered(&desc));
        assert!(prof_nonzk.validate_registered(&desc));

        let v = sample_image(desc.input_len().unwrap(), 0x3A00_2026_57E1);
        let f = pack_image(&v, prof_zk.params_v());
        let cam_blind_seed = [0xE7u8; zk::SECRET_SEED_BYTES];

        // 1. Camera capture under hc_cam_3mp_zk + ML-DSA-65 signature.
        let (u_v_zk, t_v_zk) = commit_camera_for_profile_with_seed_and_threads(
            &prof_zk.camera,
            &f,
            Some(&cam_blind_seed),
            threads,
        );
        let u_fast = crate::signer::commit_frame_fast_for_profile_with_seed(
            &v,
            &prof_zk.camera,
            Some(&cam_blind_seed),
            threads,
        );
        assert!(u_v_zk == u_fast, "3 MP ZK camera commitment must match commit_frame_fast_zk");

        let cam_msg_zk = CameraSignedMsg::from_edit_profile(&prof_zk, &desc, u_v_zk.clone());
        let cam_sig_zk = cam_msg_zk.sign_deterministic(&cam_sk);
        assert_eq!(cam_msg_zk.commitment_bytes(), 2_560);

        // 2. Prove 3 MP ZK crop + measure prove/verify timings and exact wire size.
        let mut rng = Shake256Rng::from_seed(b"test-3mp-zk-crop", &[0x5Eu8; zk::SECRET_SEED_BYTES]);
        let (w_pub, proof_zk, pt) = prove_edit_compressed_zk_with_rng_and_timings(
            &prof_zk,
            &f,
            &u_v_zk,
            &t_v_zk,
            &cam_blind_seed,
            &cam_pk,
            &cam_sig_zk,
            &desc,
            &mut rng,
            threads,
        )
        .unwrap();
        let bytes_zk = proof_zk.to_bytes(&prof_zk);
        assert_eq!(bytes_zk.len(), 285_592, "3 MP ZK crop exact proof bytes");
        assert_eq!(proof_zk.size_breakdown(&prof_zk).total_bytes, 285_592);

        let (ok_cold, vt_cold) = verify_edit_compressed_with_timings(
            &prof_zk,
            &cam_msg_zk,
            &cam_pk,
            &cam_sig_zk,
            &desc,
            &w_pub,
            &bytes_zk,
            threads,
        );
        assert!(ok_cold, "3 MP authenticated ZK crop verification failed (cold)");

        // 3. VerifierKey path accepts identically and stays within budget.
        let vk_zk = VerifierKey::new_with_threads(&prof_zk, threads);
        assert!(vk_zk.is_registered());
        assert!(vk_zk.size_bytes() <= DEFAULT_VERIFIER_KEY_BUDGET_BYTES);
        let (ok_vk, vt_vk) = verify_edit_compressed_with_key_timings(
            &vk_zk,
            &cam_msg_zk,
            &cam_pk,
            &cam_sig_zk,
            &desc,
            &w_pub,
            &bytes_zk,
            threads,
        );
        assert!(ok_vk, "3 MP authenticated ZK crop verification failed (VerifierKey)");
        eprintln!(
            "3MP_ZK_CROP threads={threads} bytes={} prove_s={:.4} (sc1={:.4} s1v={:.4} root={:.4} folds={:?} term={:.4}) verify_cold_s={:.4} verify_vk_s={:.4} jl_tries={:?} term_jl={} rej1={:?}",
            bytes_zk.len(),
            pt.total_s - pt.apply_s,
            pt.sc1_s,
            pt.stage1_v_s,
            pt.root_build_s,
            pt.folds_s.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
            pt.terminal_s,
            vt_cold.total_s,
            vt_vk.total_s,
            pt.zk_jl_tries,
            pt.zk_terminal_jl_tries,
            pt.zk_terminal_rej1_tries,
        );

        // 4. Tamper rejection of every single wire part on the authenticated 3 MP ZK proof.
        let assert_mutated_rejects =
            |label: &str, mutator: &dyn Fn(&mut ZkCompressedEditProof)| {
                let mut mutated = proof_zk.clone();
                mutator(mutated.zk.as_mut().unwrap());
                let bad_bytes = mutated.to_bytes(&prof_zk);
                assert!(
                    !verify_edit_compressed_with_timings(
                        &prof_zk,
                        &cam_msg_zk,
                        &cam_pk,
                        &cam_sig_zk,
                        &desc,
                        &w_pub,
                        &bad_bytes,
                        threads,
                    )
                    .0,
                    "{label}: cold verifier accepted tampered 3 MP ZK proof"
                );
                assert!(
                    !verify_edit_compressed_with_key_timings(
                        &vk_zk,
                        &cam_msg_zk,
                        &cam_pk,
                        &cam_sig_zk,
                        &desc,
                        &w_pub,
                        &bad_bytes,
                        threads,
                    )
                    .0,
                    "{label}: VerifierKey accepted tampered 3 MP ZK proof"
                );
            };

        // Header fields.
        assert_mutated_rejects("u_alg", &|z| {
            z.header.u_alg[0].0[0] = z.header.u_alg[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("sc1.mask_sum", &|z| {
            z.header.sc1.mask_sum = z.header.sc1.mask_sum.add(Fq4::ONE)
        });
        assert_mutated_rejects("sc1.round_poly[0]", &|z| {
            z.header.sc1.round_polys[0][1] = z.header.sc1.round_polys[0][1].add(Fq4::ONE)
        });
        assert_mutated_rejects("sc1.round_poly[last]", &|z| {
            let last = z.header.sc1.round_polys.len() - 1;
            z.header.sc1.round_polys[last][1] = z.header.sc1.round_polys[last][1].add(Fq4::ONE);
        });
        assert_mutated_rejects("v_w", &|z| {
            z.header.v_w[0].0[0] = z.header.v_w[0].0[0].add(F::ONE)
        });

        // Fold fields (Level 1 merged u_1, and Level 6 unsplit i32 handoff).
        assert!(proof_zk.zk.as_ref().unwrap().folds[0].u_jl.is_none());
        for idx in [0usize, 5usize] {
            assert_mutated_rejects(&format!("fold{}.u1", idx + 1), &|z| {
                z.folds[idx].u1[0].0[0] = z.folds[idx].u1[0].0[0].add(F::ONE)
            });
            assert_mutated_rejects(&format!("fold{}.p_jl", idx + 1), &|z| {
                z.folds[idx].p_jl[0] ^= 1
            });
            assert_mutated_rejects(&format!("fold{}.sign_schnorr", idx + 1), &|z| {
                { let sg = z.folds[idx].sign_schnorr.as_mut().unwrap(); sg.c0 = sg.c0.add(Fq4::ONE) }
            });
            assert_mutated_rejects(&format!("fold{}.norm_proof", idx + 1), &|z| {
                z.folds[idx].norm_proof.schnorr.z = z.folds[idx].norm_proof.schnorr.z.add(Fq4::ONE)
            });
            assert_mutated_rejects(&format!("fold{}.b_lifts", idx + 1), &|z| {
                z.folds[idx].b_lifts[0].0[3] = z.folds[idx].b_lifts[0].0[3].add(F::ONE)
            });
            assert_mutated_rejects(&format!("fold{}.u2", idx + 1), &|z| {
                z.folds[idx].u2[0].0[0] = z.folds[idx].u2[0].0[0].add(F::ONE)
            });
        }

        // Terminal Level 7 fields (every wire part).
        assert_mutated_rejects("term.t_term", &|z| {
            z.terminal.t_term[0][0].0[0] = z.terminal.t_term[0][0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("term.p_jl", &|z| z.terminal.p_jl[0] ^= 1);
        assert_mutated_rejects("term.sign_schnorr", &|z| {
            z.terminal.sign_schnorr.z = z.terminal.sign_schnorr.z.add(Fq4::ONE)
        });
        assert_mutated_rejects("term.norm_proof", &|z| {
            z.terminal.norm_proof.sumcheck.mask_sum =
                z.terminal.norm_proof.sumcheck.mask_sum.add(Fq4::ONE)
        });
        assert_mutated_rejects("term.b_lifts", &|z| {
            z.terminal.b_lifts[1].0[2] = z.terminal.b_lifts[1].0[2].add(F::ONE)
        });
        assert_mutated_rejects("term.u_mu", &|z| {
            z.terminal.u_mu[0].0[0] = z.terminal.u_mu[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("term.h_wire", &|z| {
            z.terminal.h_wire[0].0[0] = z.terminal.h_wire[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("term.g1_tilde", &|z| {
            z.terminal.g1_tilde[0].0[0] = z.terminal.g1_tilde[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("term.c", &|z| {
            z.terminal.c[0].0[0] = if z.terminal.c[0].0[0] == 0 { 1 } else { 0 };
        });
        assert_mutated_rejects("term.z_s", &|z| z.terminal.z_s[0][0] ^= 1);
        assert_mutated_rejects("term.z_rt", &|z| z.terminal.z_rt[0][0] ^= 1);
        assert_mutated_rejects("term.d_term", &|z| {
            z.terminal.d_term.0[0] = if z.terminal.d_term.0[0] == 0 { 1 } else { 0 };
        });
        assert_mutated_rejects("term.z_mu", &|z| z.terminal.z_mu[0][0] ^= 1);
        assert_mutated_rejects("term.z_rmu", &|z| z.terminal.z_rmu[0][0] ^= 1);

        // Camera signature, wrong camera PK, rogue-key re-signing, hedged re-randomization,
        // public output tamper, truncation, trailing byte.
        let mut bad_sig = cam_sig_zk.clone();
        bad_sig.0[0] ^= 1;
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_zk, &cam_pk, &bad_sig, &desc, &w_pub, &bytes_zk));
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_zk, &other_pk, &cam_sig_zk, &desc, &w_pub, &bytes_zk));
        let rogue_sig_zk = cam_msg_zk.sign_deterministic(&other_sk);
        assert!(
            !verify_edit_compressed(&prof_zk, &cam_msg_zk, &other_pk, &rogue_sig_zk, &desc, &w_pub, &bytes_zk),
            "rogue-key re-signing of ZK capture must be rejected"
        );
        let rerandomized_sig_zk = cam_msg_zk.sign(&cam_sk);
        assert_ne!(rerandomized_sig_zk, cam_sig_zk);
        assert!(
            !verify_edit_compressed(&prof_zk, &cam_msg_zk, &cam_pk, &rerandomized_sig_zk, &desc, &w_pub, &bytes_zk),
            "re-randomized signature of ZK capture must be rejected"
        );
        let mut w_bad = w_pub.clone();
        w_bad[0] ^= 1;
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_zk, &cam_pk, &cam_sig_zk, &desc, &w_bad, &bytes_zk));
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_zk, &cam_pk, &cam_sig_zk, &desc, &w_pub, &bytes_zk[..bytes_zk.len() - 1]));

        // 5. Cross-mode replay: ZK vs non-ZK must be rejected in BOTH directions!
        let (u_v_nonzk, t_v_nonzk) = greyhound::commit_with_threads(prof_nonzk.params_v(), &f, threads);
        let cam_msg_nonzk = CameraSignedMsg::from_edit_profile(&prof_nonzk, &desc, u_v_nonzk.clone());
        let cam_sig_nonzk = cam_msg_nonzk.sign_deterministic(&cam_sk);
        let (w_nonzk, proof_nonzk, _) = prove_edit_compressed_with_timings(
            &prof_nonzk,
            &f,
            &u_v_nonzk,
            &t_v_nonzk,
            &cam_pk,
            &cam_sig_nonzk,
            &desc,
            threads,
        )
        .unwrap();
        assert_eq!(w_nonzk, w_pub);
        let bytes_nonzk = proof_nonzk.to_bytes(&prof_nonzk);
        assert_eq!(bytes_nonzk.len(), 129_132, "non-ZK 3 MP crop exact proof bytes");
        assert!(verify_edit_compressed(&prof_nonzk, &cam_msg_nonzk, &cam_pk, &cam_sig_nonzk, &desc, &w_nonzk, &bytes_nonzk));

        let vk_nonzk = VerifierKey::new_with_threads(&prof_nonzk, threads);
        // (a) ZK proof bytes under non-ZK profile (with either non-ZK or ZK camera message).
        assert!(!verify_edit_compressed(&prof_nonzk, &cam_msg_nonzk, &cam_pk, &cam_sig_nonzk, &desc, &w_pub, &bytes_zk));
        assert!(!verify_edit_compressed(&prof_nonzk, &cam_msg_zk, &cam_pk, &cam_sig_zk, &desc, &w_pub, &bytes_zk));
        assert!(!verify_edit_compressed_with_key(&vk_nonzk, &cam_msg_nonzk, &cam_pk, &cam_sig_nonzk, &desc, &w_pub, &bytes_zk));
        // (b) Non-ZK proof bytes under ZK profile (with either ZK or non-ZK camera message).
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_zk, &cam_pk, &cam_sig_zk, &desc, &w_pub, &bytes_nonzk));
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_nonzk, &cam_pk, &cam_sig_nonzk, &desc, &w_pub, &bytes_nonzk));
        assert!(!verify_edit_compressed_with_key(&vk_zk, &cam_msg_zk, &cam_pk, &cam_sig_zk, &desc, &w_pub, &bytes_nonzk));
        // (c) ZK proof with non-ZK camera message rejected under ZK profile.
        assert!(!verify_edit_compressed(&prof_zk, &cam_msg_nonzk, &cam_pk, &cam_sig_nonzk, &desc, &w_pub, &bytes_zk));
        assert!(!verify_edit_compressed_with_key(&vk_zk, &cam_msg_nonzk, &cam_pk, &cam_sig_nonzk, &desc, &w_pub, &bytes_zk));
    }

    #[test]
    fn zk_crop_3mp_golden_digest() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        let prof_zk = registered_edit_profile(ProfileId::HonestCameraCrop3MpZk)
            .expect("hc_crop_3mp_zk must be registered");
        let desc = EditDesc::Crop {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            x0: 512,
            y0: 384,
            cw: 1024,
            ch: 768,
        };
        assert!(prof_zk.validate_registered(&desc));

        let v = sample_image(desc.input_len().unwrap(), 0x3A00_2026_57E1);
        let f = pack_image(&v, prof_zk.params_v());
        let cam_blind_seed = [0xE7u8; zk::SECRET_SEED_BYTES];
        let (u_v_zk, t_v_zk) = commit_camera_for_profile_with_seed_and_threads(
            &prof_zk.camera,
            &f,
            Some(&cam_blind_seed),
            4,
        );
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x3Au8; mldsa::SEED_BYTES]);
        let cam_msg_zk = CameraSignedMsg::from_edit_profile(&prof_zk, &desc, u_v_zk.clone());
        let cam_sig_zk = cam_msg_zk.sign_deterministic(&cam_sk);

        let hash_bytes = |label: &[u8], bytes: &[u8]| -> String {
            let mut xof = Shake256::new();
            xof.absorb(label);
            xof.absorb(bytes);
            let mut d = [0u8; 32];
            xof.squeeze(&mut d);
            d.iter().map(|b| format!("{b:02x}")).collect()
        };

        // Fixed seed with 32 and 4 threads.
        const GOLDEN_HEX: &str =
            "052462db6fc8af0ba30d9d4130463c3f7e6078fe16e69cca4dbb8d19d762b3b5";
        let mut mismatches = 0usize;
        for &th in &[32usize, 4usize] {
            let mut rng =
                Shake256Rng::from_seed(b"golden-3mp-zk-crop-v1", &[0x5Eu8; zk::SECRET_SEED_BYTES]);
            let (w_pub, proof_zk, _) = prove_edit_compressed_zk_with_rng_and_timings(
                &prof_zk,
                &f,
                &u_v_zk,
                &t_v_zk,
                &cam_blind_seed,
                &cam_pk,
                &cam_sig_zk,
                &desc,
                &mut rng,
                th,
            )
            .unwrap();
            let bytes_zk = proof_zk.to_bytes(&prof_zk);
            assert_eq!(bytes_zk.len(), 285_592, "3 MP ZK crop exact proof bytes");
            assert!(
                verify_edit_compressed_with_timings(
                    &prof_zk,
                    &cam_msg_zk,
                    &cam_pk,
                    &cam_sig_zk,
                    &desc,
                    &w_pub,
                    &bytes_zk,
                    1,
                )
                .0,
                "3 MP ZK golden proof failed 1T verification (th={th})"
            );
            let hex = hash_bytes(b"zkdrk-zk-crop-3mp-golden-v1", &bytes_zk);
            if hex != GOLDEN_HEX {
                eprintln!(
                    "GOLDEN-MISMATCH zk_crop_3mp_golden_digest(threads={th}) expected={GOLDEN_HEX} actual={hex}"
                );
                mismatches += 1;
            }
        }
        assert_eq!(mismatches, 0, "3 MP ZK crop golden digest changed");
    }

    #[test]
    fn pool_thread_count_invariance_3mp_crop_zk_and_blur_nonzk() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        let hash_bytes = |label: &[u8], bytes: &[u8]| -> String {
            let mut xof = Shake256::new();
            xof.absorb(label);
            xof.absorb(bytes);
            let mut d = [0u8; 32];
            xof.squeeze(&mut d);
            d.iter().map(|b| format!("{b:02x}")).collect()
        };

        // 1. 3 MP Crop ZK invariance across 1, 3, 32 threads (must match golden digest identically).
        const ZK_CROP_3MP_GOLDEN_HEX: &str =
            "052462db6fc8af0ba30d9d4130463c3f7e6078fe16e69cca4dbb8d19d762b3b5";
        let zk_crop_hex = {
            let prof_zk = registered_edit_profile(ProfileId::HonestCameraCrop3MpZk)
                .expect("hc_crop_3mp_zk must be registered");
            let desc = EditDesc::Crop {
                w_in: 2048,
                h_in: 1536,
                channels: 3,
                x0: 512,
                y0: 384,
                cw: 1024,
                ch: 768,
            };
            let v = sample_image(desc.input_len().unwrap(), 0x3A00_2026_57E1);
            let f = pack_image(&v, prof_zk.params_v());
            let cam_blind_seed = [0xE7u8; zk::SECRET_SEED_BYTES];
            let (u_v_zk, t_v_zk) = commit_camera_for_profile_with_seed_and_threads(
                &prof_zk.camera,
                &f,
                Some(&cam_blind_seed),
                4,
            );
            let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x3Au8; mldsa::SEED_BYTES]);
            let cam_msg_zk = CameraSignedMsg::from_edit_profile(&prof_zk, &desc, u_v_zk.clone());
            let cam_sig_zk = cam_msg_zk.sign_deterministic(&cam_sk);

            let mut ref_w: Option<Vec<u8>> = None;
            let mut ref_bytes: Option<Vec<u8>> = None;
            let mut ref_hex: Option<String> = None;
            for &th in &[1usize, 3usize, 32usize] {
                let mut rng = Shake256Rng::from_seed(
                    b"golden-3mp-zk-crop-v1",
                    &[0x5Eu8; zk::SECRET_SEED_BYTES],
                );
                let (w_pub, proof_zk, _) = prove_edit_compressed_zk_with_rng_and_timings(
                    &prof_zk,
                    &f,
                    &u_v_zk,
                    &t_v_zk,
                    &cam_blind_seed,
                    &cam_pk,
                    &cam_sig_zk,
                    &desc,
                    &mut rng,
                    th,
                )
                .unwrap();
                let bytes = proof_zk.to_bytes(&prof_zk);
                let hex = hash_bytes(b"zkdrk-zk-crop-3mp-golden-v1", &bytes);
                if let Some(ref rw) = ref_w {
                    assert_eq!(&w_pub, rw, "3 MP ZK crop w_pub mismatch at threads={th}");
                } else {
                    ref_w = Some(w_pub.clone());
                }
                if let Some(ref rb) = ref_bytes {
                    assert_eq!(&bytes, rb, "3 MP ZK crop bytes mismatch at threads={th}");
                } else {
                    ref_bytes = Some(bytes.clone());
                }
                if let Some(ref rh) = ref_hex {
                    assert_eq!(&hex, rh, "3 MP ZK crop digest mismatch at threads={th}");
                } else {
                    ref_hex = Some(hex);
                }
                assert!(
                    verify_edit_compressed_with_timings(
                        &prof_zk,
                        &cam_msg_zk,
                        &cam_pk,
                        &cam_sig_zk,
                        &desc,
                        &w_pub,
                        &bytes,
                        th,
                    )
                    .0,
                    "3 MP ZK crop verify failed at threads={th}"
                );
            }
            ref_hex.unwrap()
        };

        // 2. 3 MP Blur Non-ZK invariance across 1, 3, 32 threads.
        {
            let prof_blur = registered_edit_profile(ProfileId::HonestCameraBoxBlur3Mp)
                .expect("hc_boxblur_3mp must be registered");
            let desc = EditDesc::BoxBlur { w_in: 2048, h_in: 1536, channels: 3 };
            assert!(prof_blur.validate_registered(&desc));
            let v = sample_image(desc.input_len().unwrap(), 0xB100_2026_57E1);
            let f = pack_image(&v, prof_blur.params_v());
            let (u_v, t_v) = greyhound::commit_with_threads(prof_blur.params_v(), &f, 4);
            let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x3Bu8; mldsa::SEED_BYTES]);
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof_blur, &desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);

            let mut ref_w: Option<Vec<u8>> = None;
            let mut ref_hex: Option<String> = None;
            let mut ref_bytes: Option<Vec<u8>> = None;
            for &th in &[1usize, 3usize, 32usize] {
                let (w_pub, proof, _) = prove_edit_compressed_with_timings(
                    &prof_blur, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc, th,
                )
                .unwrap();
                let bytes = proof.to_bytes(&prof_blur);
                let hex = hash_bytes(b"zkdrk-blur-3mp-nonzk-invariance-v1", &bytes);
                if let Some(ref rw) = ref_w {
                    assert_eq!(&w_pub, rw, "3 MP Blur Non-ZK w_pub mismatch at threads={th}");
                } else {
                    ref_w = Some(w_pub.clone());
                }
                if let Some(ref rh) = ref_hex {
                    assert_eq!(&hex, rh, "3 MP Blur Non-ZK digest mismatch at threads={th}");
                } else {
                    ref_hex = Some(hex);
                }
                if let Some(ref rb) = ref_bytes {
                    assert_eq!(&bytes, rb, "3 MP Blur Non-ZK bytes mismatch at threads={th}");
                } else {
                    ref_bytes = Some(bytes.clone());
                }
                assert!(
                    verify_edit_compressed_with_timings(
                        &prof_blur,
                        &cam_msg,
                        &cam_pk,
                        &cam_sig,
                        &desc,
                        &w_pub,
                        &bytes,
                        th,
                    )
                    .0,
                    "3 MP Blur Non-ZK verify failed at threads={th}"
                );
            }
        }

        if zk_crop_hex != ZK_CROP_3MP_GOLDEN_HEX {
            eprintln!(
                "GOLDEN-MISMATCH pool_thread_count_invariance_3mp_crop_zk_and_blur_nonzk expected={ZK_CROP_3MP_GOLDEN_HEX} actual={zk_crop_hex}"
            );
        }
        assert_eq!(zk_crop_hex, ZK_CROP_3MP_GOLDEN_HEX, "3 MP ZK crop golden digest mismatch");
    }

    #[test]
    fn zk_crop_simulator_style_indistinguishability() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        // Two-sample Kolmogorov-Smirnov statistic D_KS on two equal-size f64 samples.
        fn ks_two_sample(a: &[f64], b: &[f64]) -> f64 {
            assert_eq!(a.len(), b.len());
            let n = a.len() as f64;
            let mut sa = a.to_vec();
            let mut sb = b.to_vec();
            sa.sort_by(|x, y| x.total_cmp(y));
            sb.sort_by(|x, y| x.total_cmp(y));
            let (mut i, mut j) = (0usize, 0usize);
            let mut d_max = 0.0f64;
            while i < sa.len() && j < sb.len() {
                let x = sa[i].min(sb[j]);
                while i < sa.len() && sa[i] <= x {
                    i += 1;
                }
                while j < sb.len() && sb[j] <= x {
                    j += 1;
                }
                let diff = ((i as f64) - (j as f64)).abs() / n;
                if diff > d_max {
                    d_max = diff;
                }
            }
            d_max
        }

        // Two-sample Pearson chi-square statistic over equal-total histograms.
        fn chi2_two_sample(ha: &[u64], hb: &[u64]) -> f64 {
            assert_eq!(ha.len(), hb.len());
            let mut stat = 0.0f64;
            for (&a, &b) in ha.iter().zip(hb.iter()) {
                let sum = (a + b) as f64;
                if sum > 0.0 {
                    let diff = (a as f64) - (b as f64);
                    stat += (diff * diff) / sum;
                }
            }
            stat
        }

        // Reduced 6-level + ZkAmortized ZK crop profile exercising the full 7-level protocol
        // (blinded u_v, u_alg, masked SC1, blinded v_w, 6 HVZK folds, amortized r_term=3 terminal)
        // fast enough to run 200 vs 200 = 400 independent full proofs well under the local budget.
        let desc = EditDesc::Crop {
            w_in: 16,
            h_in: 12,
            channels: 3,
            x0: 4,
            y0: 3,
            cw: 8,
            ch: 6,
        };
        let pp_seed = [0x6Du8; 32];
        let prof = EditProfile::insecure_test_crop_zk_profile(
            &desc,
            pp_seed,
            2,
            2,
            2,
            2,
            [6, 4, 3, 3, 3, 3],
            [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)],
            3,
            3,
        );
        let exp_sz = prof.expected_proof_size(&desc).expect("size");

        // Construct two radically different hidden source images sharing the EXACT same crop w_pub:
        // - v_a: solid 0x00 outside the crop, structured pattern inside the crop.
        // - v_b: high-contrast alternating 0xFF/0xAA outside the crop, identical inside the crop.
        let n_v = desc.input_len().unwrap();
        let mut v_a = vec![0x00u8; n_v];
        let mut v_b: Vec<u8> = (0..n_v).map(|i| if (i & 1) == 0 { 0xFF } else { 0xAA }).collect();
        for dy in 0..6usize {
            for dx in 0..8usize {
                let off = ((3 + dy) * 16 + (4 + dx)) * 3;
                let px = [
                    ((dx * 29 + dy * 17) & 0xff) as u8,
                    ((dx * 13 + dy * 43 + 7) & 0xff) as u8,
                    ((dx * 5 + dy * 61 + 99) & 0xff) as u8,
                ];
                v_a[off..off + 3].copy_from_slice(&px);
                v_b[off..off + 3].copy_from_slice(&px);
            }
        }
        assert_ne!(v_a, v_b);
        let (w_a, _) = desc.apply(&v_a);
        let (w_b, _) = desc.apply(&v_b);
        assert_eq!(w_a, w_b, "both hidden images must yield the identical public crop");

        let f_a = pack_image(&v_a, prof.params_v());
        let f_b = pack_image(&v_b, prof.params_v());
        // Precompute inner commitments t_v once per image (deterministic A_0 * f), then add fresh
        // camera outer blinding B_{v,blind} * r_cam per capture just like a real camera.
        let (u_base_a, t_a) = greyhound::commit_with_threads(prof.params_v(), &f_a, 1);
        let (u_base_b, t_b) = greyhound::commit_with_threads(prof.params_v(), &f_b, 1);
        assert!(u_base_a != u_base_b, "unblinded commitments must differ (sanity check)");

        let seed_b_blind = prof.camera.seed_b_blind.unwrap();
        let blind_cols = prof.camera.blind_cols();
        let kappa2 = prof.params_v().kappa2;

        const SAMPLES: usize = if cfg!(feature = "slow-tests") { 200 } else { 64 };

        struct DistStats {
            hist_uv: [u64; 256],
            hist_hdr: [u64; 256],
            hist_folds: [u64; 256],
            hist_term: [u64; 256],
            uv_limb0: Vec<f64>,
            ualg_limb0: Vec<f64>,
            sc1_limb0: Vec<f64>,
            vw_limb0: Vec<f64>,
            pjl_coord0: Vec<f64>,
            zs_coord0: Vec<f64>,
            proof_mean_byte: Vec<f64>,
        }
        impl DistStats {
            fn new() -> Self {
                Self {
                    hist_uv: [0u64; 256],
                    hist_hdr: [0u64; 256],
                    hist_folds: [0u64; 256],
                    hist_term: [0u64; 256],
                    uv_limb0: Vec::with_capacity(SAMPLES),
                    ualg_limb0: Vec::with_capacity(SAMPLES),
                    sc1_limb0: Vec::with_capacity(SAMPLES),
                    vw_limb0: Vec::with_capacity(SAMPLES),
                    pjl_coord0: Vec::with_capacity(SAMPLES),
                    zs_coord0: Vec::with_capacity(SAMPLES),
                    proof_mean_byte: Vec::with_capacity(SAMPLES),
                }
            }
            fn merge(&mut self, other: &Self) {
                for i in 0..256 {
                    self.hist_uv[i] += other.hist_uv[i];
                    self.hist_hdr[i] += other.hist_hdr[i];
                    self.hist_folds[i] += other.hist_folds[i];
                    self.hist_term[i] += other.hist_term[i];
                }
                self.uv_limb0.extend_from_slice(&other.uv_limb0);
                self.ualg_limb0.extend_from_slice(&other.ualg_limb0);
                self.sc1_limb0.extend_from_slice(&other.sc1_limb0);
                self.vw_limb0.extend_from_slice(&other.vw_limb0);
                self.pjl_coord0.extend_from_slice(&other.pjl_coord0);
                self.zs_coord0.extend_from_slice(&other.zs_coord0);
                self.proof_mean_byte.extend_from_slice(&other.proof_mean_byte);
            }
        }

        let (sim_cam_pk, sim_cam_sk) = mldsa::keypair_from_seed(&[0xC1u8; mldsa::SEED_BYTES]);
        let workers = default_threads().clamp(1, SAMPLES);
        let collect = |side_tag: u8, f: &[[u8; D]], u_base: &[Rq], t_v: &[Vec<Rq>]| -> DistStats {
            let hdr_end = exp_sz.header_bytes;
            let folds_end = hdr_end + exp_sz.folds_bytes;
            let chunk = SAMPLES.div_ceil(workers);
            let prof_ref = &prof;
            let desc_ref = &desc;
            let pk_ref = &sim_cam_pk;
            let sk_ref = &sim_cam_sk;
            let partials: Vec<DistStats> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for w in 0..workers {
                    let lo = w * chunk;
                    if lo >= SAMPLES {
                        break;
                    }
                    let hi = (lo + chunk).min(SAMPLES);
                    handles.push(scope.spawn(move || {
                        let mut st = DistStats::new();
                        for trial in lo..hi {
                            let mut seed = [0u8; zk::SECRET_SEED_BYTES];
                            seed[0] = side_tag;
                            seed[1..9].copy_from_slice(&(trial as u64).to_le_bytes());
                            let mut rng = Shake256Rng::from_seed(b"sim-test-trial", &seed);
                            let mut cam_seed = [0u8; zk::SECRET_SEED_BYTES];
                            rng.fill_bytes(&mut cam_seed);
                            let r_cam = zk::sample_cam_blinding(&cam_seed, blind_cols);
                            let blind = commit_i16_256_par(&seed_b_blind, kappa2, &r_cam, 1);
                            let u_v: Vec<Rq> =
                                u_base.iter().zip(&blind).map(|(x, b)| x.add(b)).collect();
                            let cam_msg =
                                CameraSignedMsg::from_edit_profile(prof_ref, desc_ref, u_v.clone());
                            let cam_sig = cam_msg.sign_deterministic(sk_ref);

                            let mut uv_bytes = Vec::with_capacity(kappa2 * D * 8);
                            codec::pack_rq_slice(&u_v, &mut uv_bytes);
                            for &b in &uv_bytes {
                                st.hist_uv[b as usize] += 1;
                            }

                            let (w_pub, proof, _) = prove_edit_compressed_zk_with_rng_and_timings(
                                prof_ref,
                                f,
                                &u_v,
                                t_v,
                                &cam_seed,
                                pk_ref,
                                &cam_sig,
                                desc_ref,
                                &mut rng,
                                1,
                            )
                            .unwrap();
                            let bytes = proof.to_bytes(prof_ref);
                            assert_eq!(bytes.len(), exp_sz.total_bytes);
                            if trial < 4 || trial + 1 == SAMPLES {
                                assert!(verify_edit_relation_unauthenticated(
                                    prof_ref, &u_v, pk_ref, &cam_sig, desc_ref, &w_pub, &bytes
                                ));
                            }

                            for &b in &bytes[..hdr_end] {
                                st.hist_hdr[b as usize] += 1;
                            }
                            for &b in &bytes[hdr_end..folds_end] {
                                st.hist_folds[b as usize] += 1;
                            }
                            for &b in &bytes[folds_end..] {
                                st.hist_term[b as usize] += 1;
                            }

                            let zk_p = proof.zk.as_ref().unwrap();
                            st.uv_limb0.push(u_v[0].0[0].0 as f64);
                            st.ualg_limb0.push(zk_p.header.u_alg[0].0[0].0 as f64);
                            st.sc1_limb0.push(zk_p.header.sc1.mask_sum.to_base_coeffs()[0].0 as f64);
                            st.vw_limb0.push(zk_p.header.v_w[0].0[0].0 as f64);
                            st.pjl_coord0.push(zk_p.folds[0].p_jl[0] as f64);
                            st.zs_coord0.push(zk_p.terminal.z_s[0][0] as f64);
                            let mean = bytes.iter().map(|&b| b as u64).sum::<u64>() as f64
                                / (bytes.len() as f64);
                            st.proof_mean_byte.push(mean);
                        }
                        st
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut merged = DistStats::new();
            for p in &partials {
                merged.merge(p);
            }
            merged
        };

        let st_a = collect(0xA1, &f_a, &u_base_a, &t_a);
        let st_b = collect(0xB2, &f_b, &u_base_b, &t_b);

        // Two-sample KS threshold at alpha = 0.001 for N vs N samples: 1.95 * sqrt(2 / N).
        let ks_limit = 1.95 * (2.0 / SAMPLES as f64).sqrt();
        let ks_checks = [
            ("u_v[0]", ks_two_sample(&st_a.uv_limb0, &st_b.uv_limb0)),
            ("u_alg[0]", ks_two_sample(&st_a.ualg_limb0, &st_b.ualg_limb0)),
            ("sc1.mask_sum", ks_two_sample(&st_a.sc1_limb0, &st_b.sc1_limb0)),
            ("v_w[0]", ks_two_sample(&st_a.vw_limb0, &st_b.vw_limb0)),
            ("fold1.p_jl[0]", ks_two_sample(&st_a.pjl_coord0, &st_b.pjl_coord0)),
            ("term.z_s[0]", ks_two_sample(&st_a.zs_coord0, &st_b.zs_coord0)),
            ("proof_mean_byte", ks_two_sample(&st_a.proof_mean_byte, &st_b.proof_mean_byte)),
        ];
        // Two-sample chi-square threshold for 256 byte bins (df = 255) at alpha = 0.001 is ~330.5.
        let chi2_limit = 335.0f64;
        let chi2_checks = [
            ("u_v_bytes", chi2_two_sample(&st_a.hist_uv, &st_b.hist_uv)),
            ("header_bytes", chi2_two_sample(&st_a.hist_hdr, &st_b.hist_hdr)),
            ("folds_bytes", chi2_two_sample(&st_a.hist_folds, &st_b.hist_folds)),
            ("terminal_bytes", chi2_two_sample(&st_a.hist_term, &st_b.hist_term)),
        ];

        eprintln!("SIMULATOR_STYLE_ZK_CROP n={SAMPLES}x2 ks={ks_checks:?} chi2={chi2_checks:?}");
        for (name, val) in ks_checks {
            assert!(
                val < ks_limit,
                "KS statistic for {name} exceeded threshold: {val:.4} >= {ks_limit}"
            );
        }
        for (name, val) in chi2_checks {
            assert!(
                val < chi2_limit,
                "chi2 statistic for {name} exceeded threshold: {val:.2} >= {chi2_limit}"
            );
        }
    }

    #[test]
    fn zk_all_edits_small_e2e_completeness_tamper_and_out_of_range_rejection() {
        use crate::rangeproof::decompose_remainders_compact;
        use crate::zk::Shake256Rng;

        let pp_seed = [0x7Du8; 32];
        let small_ranks = [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)];

        let cases: Vec<(&str, EditDesc)> = vec![
            ("grayscale", EditDesc::Grayscale { w_in: 16, h_in: 12 }),
            ("boxblur", EditDesc::BoxBlur { w_in: 16, h_in: 12, channels: 3 }),
            (
                "resize",
                EditDesc::Resize { w_in: 16, h_in: 12, channels: 3, w_out: 8, h_out: 6 },
            ),
            ("downscale2x", EditDesc::Downscale2x { w_in: 16, h_in: 12, channels: 3 }),
            ("redact_black", EditDesc::redact_black(16, 12, 3, 4, 3, 8, 6)),
            ("redact_mid_grey", EditDesc::redact_mid_grey(16, 12, 3, 4, 3, 8, 6)),
            (
                "redact_color",
                EditDesc::Redact {
                    w_in: 16,
                    h_in: 12,
                    channels: 3,
                    x0: 4,
                    y0: 3,
                    rw: 8,
                    rh: 6,
                    color: 173,
                },
            ),
            (
                "crop_redact_black",
                EditDesc::crop_redact_black(16, 12, 3, 2, 2, 12, 8, 3, 2, 6, 4),
            ),
            (
                "crop_redact_mid_grey",
                EditDesc::crop_redact_mid_grey(16, 12, 3, 2, 2, 12, 8, 3, 2, 6, 4),
            ),
            (
                "crop_redact_color",
                EditDesc::CropRedact {
                    w_in: 16,
                    h_in: 12,
                    channels: 3,
                    crop_x0: 2,
                    crop_y0: 2,
                    cw: 12,
                    ch: 8,
                    box_x0: 3,
                    box_y0: 2,
                    rw: 6,
                    rh: 4,
                    color: 91,
                },
            ),
        ];

        let mut rng =
            Shake256Rng::from_seed(b"test-zk-all-edits-small", &[0x44u8; zk::SECRET_SEED_BYTES]);
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x7Du8; mldsa::SEED_BYTES]);

        for (idx, (label, desc)) in cases.iter().enumerate() {
            let prof = EditProfile::insecure_test_edit_zk_profile(
                desc,
                pp_seed,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                [7, 4, 3, 3, 3, 3],
                small_ranks,
                3,
                3,
            );
            assert!(prof.is_zk(), "{label}: must be ZK");
            assert!(prof.validate(desc), "{label}: profile must validate");

            let v = sample_image(desc.input_len().unwrap(), 0x57E1_7000 + idx as u64);
            let f = pack_image(&v, prof.params_v());
            let mut cam_blind_seed = [0xC0u8; zk::SECRET_SEED_BYTES];
            cam_blind_seed[0] = idx as u8;
            let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
                &prof.camera,
                &f,
                Some(&cam_blind_seed),
                2,
            );
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);

            let (w_pub, proof, timings) = prove_edit_compressed_zk_with_rng_and_timings(
                &prof,
                &f,
                &u_v,
                &t_v,
                &cam_blind_seed,
                &cam_pk,
                &cam_sig,
                desc,
                &mut rng,
                2,
            )
            .unwrap();
            assert!(proof.is_zk());
            assert_eq!(timings.zk_jl_tries.len(), 6);

            let bytes = proof.to_bytes(&prof);
            let exp_sz = prof.expected_proof_size(desc).expect("expected size");
            assert_eq!(bytes.len(), exp_sz.total_bytes, "{label}: total_bytes mismatch");
            assert_eq!(proof.size_breakdown(&prof), exp_sz, "{label}: breakdown mismatch");
            assert_eq!(exp_sz.y_v_bytes, 0);
            assert_eq!(exp_sz.y_rem_bytes, 0);
            if desc.divisor() > 1 {
                assert!(exp_sz.u_rem_bytes > 0);
                assert!(exp_sz.sc2_bytes > 0);
                assert!(exp_sz.nu_bits_bytes > 0);
                assert!(exp_sz.v_rem_bytes > 0);
            } else {
                assert_eq!(exp_sz.u_rem_bytes, 0);
                assert_eq!(exp_sz.sc2_bytes, 0);
                assert_eq!(exp_sz.nu_bits_bytes, 0);
                assert_eq!(exp_sz.v_rem_bytes, 0);
            }

            let decoded = CompressedEditProof::from_bytes(&bytes, &prof, desc)
                .expect("canonical ZK proof must decode");
            assert!(decoded == proof, "{label}: roundtrip mismatch");

            assert!(
                verify_edit_relation_unauthenticated(
                    &prof, &u_v, &cam_pk, &cam_sig, desc, &w_pub, &bytes
                ),
                "{label}: honest ZK proof must verify"
            );

            // Tamper checks on every wire component.
            let assert_bad = |field: &str, mutator: &dyn Fn(&mut ZkCompressedEditProof)| {
                let mut p = proof.clone();
                mutator(p.zk.as_mut().unwrap());
                let b = p.to_bytes(&prof);
                assert!(
                    !verify_edit_relation_unauthenticated(
                        &prof, &u_v, &cam_pk, &cam_sig, desc, &w_pub, &b
                    ),
                    "{label}/{field}: tampered ZK proof must be rejected"
                );
            };
            assert_bad("u_alg", &|z| z.header.u_alg[0].0[0] = z.header.u_alg[0].0[0].add(F::ONE));
            assert_bad("sc1.mask_sum", &|z| {
                z.header.sc1.mask_sum = z.header.sc1.mask_sum.add(Fq4::ONE)
            });
            assert_bad("sc1.round0", &|z| {
                z.header.sc1.round_polys[0][1] = z.header.sc1.round_polys[0][1].add(Fq4::ONE)
            });
            assert_bad("v_w", &|z| z.header.v_w[0].0[0] = z.header.v_w[0].0[0].add(F::ONE));
            assert_bad("fold1.u1", &|z| {
                z.folds[0].u1[0].0[0] = z.folds[0].u1[0].0[0].add(F::ONE)
            });
            assert_bad("term.z_s", &|z| z.terminal.z_s[0][0] ^= 1);

            if desc.divisor() > 1 {
                assert_bad("u_rem", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.u_rem[0].0[0] = r.u_rem[0].0[0].add(F::ONE);
                });
                assert_bad("sc2.s_rem_hat", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.sc2.s_rem_hat = r.sc2.s_rem_hat.add(Fq4::ONE);
                });
                assert_bad("sc2.mask_sum", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.sc2.mask_sum = r.sc2.mask_sum.add(Fq4::ONE);
                });
                assert_bad("sc2.round0", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.sc2.round_polys[0][2] = r.sc2.round_polys[0][2].add(Fq4::ONE);
                });
                assert_bad("nu_schnorr.c0", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.nu_schnorr.c0 = r.nu_schnorr.c0.add(Fq4::ONE);
                });
                assert_bad("nu_schnorr.c1", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.nu_schnorr.c1 = r.nu_schnorr.c1.add(Fq4::ONE);
                });
                assert_bad("nu_schnorr.z_nu", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.nu_schnorr.z_nu[0] = r.nu_schnorr.z_nu[0].add(Fq4::ONE);
                });
                assert_bad("v_rem", &|z| {
                    let r = z.header.rem.as_mut().unwrap();
                    r.v_rem[0].0[0] = r.v_rem[0].0[0].add(F::ONE);
                });

                // Out-of-range remainder forgery (Flavor 1: w_k - 1, rem_k + D preserving SC1).
                let (mut forged_w, rem_vals) = desc.apply(&v);
                let target_k = forged_w.iter().position(|&px| px >= 1).unwrap();
                forged_w[target_k] -= 1;
                let mut forged_planes = decompose_remainders_compact(&rem_vals, desc.divisor());
                forged_planes[0][target_k] += 2;
                for pl in forged_planes.iter_mut().skip(1) {
                    pl[target_k] += 1;
                }
                let forged_pf = prove_edit_compressed_zk_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_blind_seed,
                    &cam_pk,
                    &cam_sig,
                    desc,
                    &forged_w,
                    rem_vals.clone(),
                    Some(forged_planes),
                    &mut rng,
                    2,
                );
                let forged_bytes = forged_pf.to_bytes(&prof);
                assert!(
                    !verify_edit_relation_unauthenticated(
                        &prof, &u_v, &cam_pk, &cam_sig, desc, &forged_w, &forged_bytes
                    ),
                    "{label}: accepted SC1-preserving out-of-range remainder forgery (rem + D)"
                );

                // Out-of-range remainder forgery (Flavor 2: literal rem_k' = D via plane0 = 2, rest = 1).
                let mut forged_planes2 = decompose_remainders_compact(&rem_vals, desc.divisor());
                forged_planes2[0][target_k] = 2;
                for pl in forged_planes2.iter_mut().skip(1) {
                    pl[target_k] = 1;
                }
                let forged_pf2 = prove_edit_compressed_zk_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_blind_seed,
                    &cam_pk,
                    &cam_sig,
                    desc,
                    &forged_w,
                    rem_vals,
                    Some(forged_planes2),
                    &mut rng,
                    2,
                );
                let forged_bytes2 = forged_pf2.to_bytes(&prof);
                assert!(
                    !verify_edit_relation_unauthenticated(
                        &prof, &u_v, &cam_pk, &cam_sig, desc, &forged_w, &forged_bytes2
                    ),
                    "{label}: accepted out-of-range remainder forgery (rem = D)"
                );
            } else {
                // For Redact / CropRedact: tampering an outside pixel or box pixel must be rejected,
                // even when forging a fresh proof for the tampered w_pub.
                let mut bad_w = w_pub.clone();
                bad_w[0] ^= 1;
                assert!(
                    !verify_edit_relation_unauthenticated(
                        &prof, &u_v, &cam_pk, &cam_sig, desc, &bad_w, &bytes
                    ),
                    "{label}: accepted tampered w_pub"
                );
                let forged_pf = prove_edit_compressed_zk_from_witness_for_test(
                    &prof,
                    &f,
                    &u_v,
                    &t_v,
                    &cam_blind_seed,
                    &cam_pk,
                    &cam_sig,
                    desc,
                    &bad_w,
                    Vec::new(),
                    None,
                    &mut rng,
                    2,
                );
                let forged_bytes = forged_pf.to_bytes(&prof);
                assert!(
                    !verify_edit_relation_unauthenticated(
                        &prof, &u_v, &cam_pk, &cam_sig, desc, &bad_w, &forged_bytes
                    ),
                    "{label}: accepted freshly forged proof for tampered outside pixel"
                );
            }
        }
    }

    #[test]
    fn zk_grayscale_and_redact_hiding_indistinguishability() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        fn ks_two_sample(a: &[f64], b: &[f64]) -> f64 {
            assert_eq!(a.len(), b.len());
            let n = a.len() as f64;
            let mut sa = a.to_vec();
            let mut sb = b.to_vec();
            sa.sort_by(|x, y| x.total_cmp(y));
            sb.sort_by(|x, y| x.total_cmp(y));
            let (mut i, mut j) = (0usize, 0usize);
            let mut d_max = 0.0f64;
            while i < sa.len() && j < sb.len() {
                let x = sa[i].min(sb[j]);
                while i < sa.len() && sa[i] <= x {
                    i += 1;
                }
                while j < sb.len() && sb[j] <= x {
                    j += 1;
                }
                let diff = ((i as f64) - (j as f64)).abs() / n;
                if diff > d_max {
                    d_max = diff;
                }
            }
            d_max
        }

        fn chi2_two_sample(ha: &[u64], hb: &[u64]) -> f64 {
            assert_eq!(ha.len(), hb.len());
            let mut stat = 0.0f64;
            for (&a, &b) in ha.iter().zip(hb.iter()) {
                let sum = (a + b) as f64;
                if sum > 0.0 {
                    let diff = (a as f64) - (b as f64);
                    stat += (diff * diff) / sum;
                }
            }
            stat
        }

        // 1. Grayscale hiding test: RGB (0, 0, 0) (rem = 50) vs RGB (1, 0, 0) (rem = 80).
        //    Both map to the identical public output w = [0; 64] on a reduced 6-level ZK profile.
        let desc_gray = EditDesc::Grayscale { w_in: 8, h_in: 8 };
        let pp_seed = [0x91u8; 32];
        let prof_gray = EditProfile::insecure_test_edit_zk_profile(
            &desc_gray,
            pp_seed,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            [7, 4, 3, 3, 3, 3],
            [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)],
            3,
            3,
        );
        let exp_sz_g = prof_gray.expected_proof_size(&desc_gray).expect("gray size");

        let v_zero = vec![0u8; 8 * 8 * 3];
        let mut v_one = vec![0u8; 8 * 8 * 3];
        for px in 0..(8 * 8) {
            v_one[3 * px] = 1; // RGB (1, 0, 0) -> (30*1 + 50) / 100 = 0, rem = 80
        }
        let (w_zero, rem_zero) = desc_gray.apply(&v_zero);
        let (w_one, rem_one) = desc_gray.apply(&v_one);
        assert_eq!(w_zero, vec![0u8; 64]);
        assert_eq!(w_one, vec![0u8; 64]);
        assert!(rem_zero.iter().all(|&r| r == 50));
        assert!(rem_one.iter().all(|&r| r == 80));

        let f_zero = pack_image(&v_zero, prof_gray.params_v());
        let f_one = pack_image(&v_one, prof_gray.params_v());
        let (u_base_zero, t_zero) = greyhound::commit_with_threads(prof_gray.params_v(), &f_zero, 1);
        let (u_base_one, t_one) = greyhound::commit_with_threads(prof_gray.params_v(), &f_one, 1);
        assert!(u_base_zero != u_base_one);

        const SAMPLES: usize = if cfg!(feature = "slow-tests") { 200 } else { 64 };
        struct GrayDistStats {
            hist_uv: [u64; 256],
            hist_hdr: [u64; 256],
            hist_folds: [u64; 256],
            hist_term: [u64; 256],
            uv_limb0: Vec<f64>,
            urem_limb0: Vec<f64>,
            ualg_limb0: Vec<f64>,
            srem_hat_limb0: Vec<f64>,
            sc2_g2_limb0: Vec<f64>,
            nu_c0_limb0: Vec<f64>,
            nu_z0_limb0: Vec<f64>,
            sc1_g1_limb0: Vec<f64>,
            vw_limb0: Vec<f64>,
            vrem_limb0: Vec<f64>,
            pjl_coord0: Vec<f64>,
            zs_coord0: Vec<f64>,
            proof_mean_byte: Vec<f64>,
        }
        impl GrayDistStats {
            fn new() -> Self {
                Self {
                    hist_uv: [0u64; 256],
                    hist_hdr: [0u64; 256],
                    hist_folds: [0u64; 256],
                    hist_term: [0u64; 256],
                    uv_limb0: Vec::new(),
                    urem_limb0: Vec::new(),
                    ualg_limb0: Vec::new(),
                    srem_hat_limb0: Vec::new(),
                    sc2_g2_limb0: Vec::new(),
                    nu_c0_limb0: Vec::new(),
                    nu_z0_limb0: Vec::new(),
                    sc1_g1_limb0: Vec::new(),
                    vw_limb0: Vec::new(),
                    vrem_limb0: Vec::new(),
                    pjl_coord0: Vec::new(),
                    zs_coord0: Vec::new(),
                    proof_mean_byte: Vec::new(),
                }
            }
            fn merge(&mut self, other: &Self) {
                for i in 0..256 {
                    self.hist_uv[i] += other.hist_uv[i];
                    self.hist_hdr[i] += other.hist_hdr[i];
                    self.hist_folds[i] += other.hist_folds[i];
                    self.hist_term[i] += other.hist_term[i];
                }
                self.uv_limb0.extend_from_slice(&other.uv_limb0);
                self.urem_limb0.extend_from_slice(&other.urem_limb0);
                self.ualg_limb0.extend_from_slice(&other.ualg_limb0);
                self.srem_hat_limb0.extend_from_slice(&other.srem_hat_limb0);
                self.sc2_g2_limb0.extend_from_slice(&other.sc2_g2_limb0);
                self.nu_c0_limb0.extend_from_slice(&other.nu_c0_limb0);
                self.nu_z0_limb0.extend_from_slice(&other.nu_z0_limb0);
                self.sc1_g1_limb0.extend_from_slice(&other.sc1_g1_limb0);
                self.vw_limb0.extend_from_slice(&other.vw_limb0);
                self.vrem_limb0.extend_from_slice(&other.vrem_limb0);
                self.pjl_coord0.extend_from_slice(&other.pjl_coord0);
                self.zs_coord0.extend_from_slice(&other.zs_coord0);
                self.proof_mean_byte.extend_from_slice(&other.proof_mean_byte);
            }
        }

        let seed_b_blind = prof_gray.camera.seed_b_blind.unwrap();
        let blind_cols = prof_gray.camera.blind_cols();
        let kappa2 = prof_gray.params_v().kappa2;
        let workers = default_threads().clamp(1, SAMPLES);

        let (gray_cam_pk, gray_cam_sk) = mldsa::keypair_from_seed(&[0xC2u8; mldsa::SEED_BYTES]);
        let collect_gray =
            |side_tag: u8, f: &[[u8; D]], u_base: &[Rq], t_v: &[Vec<Rq>]| -> GrayDistStats {
                let hdr_end = exp_sz_g.header_bytes;
                let folds_end = hdr_end + exp_sz_g.folds_bytes;
                let chunk = SAMPLES.div_ceil(workers);
                let prof_ref = &prof_gray;
                let desc_ref = &desc_gray;
                let pk_ref = &gray_cam_pk;
                let sk_ref = &gray_cam_sk;
                let partials: Vec<GrayDistStats> = thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for w in 0..workers {
                        let lo = w * chunk;
                        if lo >= SAMPLES {
                            break;
                        }
                        let hi = (lo + chunk).min(SAMPLES);
                        handles.push(scope.spawn(move || {
                            let mut st = GrayDistStats::new();
                            for trial in lo..hi {
                                let mut seed = [0u8; zk::SECRET_SEED_BYTES];
                                seed[0] = side_tag;
                                seed[1..9].copy_from_slice(&(trial as u64).to_le_bytes());
                                let mut rng = Shake256Rng::from_seed(b"gray-hide-trial", &seed);
                                let mut cam_seed = [0u8; zk::SECRET_SEED_BYTES];
                                rng.fill_bytes(&mut cam_seed);
                                let r_cam = zk::sample_cam_blinding(&cam_seed, blind_cols);
                                let blind = commit_i16_256_par(&seed_b_blind, kappa2, &r_cam, 1);
                                let u_v: Vec<Rq> =
                                    u_base.iter().zip(&blind).map(|(x, b)| x.add(b)).collect();
                                let cam_msg = CameraSignedMsg::from_edit_profile(
                                    prof_ref,
                                    desc_ref,
                                    u_v.clone(),
                                );
                                let cam_sig = cam_msg.sign_deterministic(sk_ref);

                                let mut uv_bytes = Vec::with_capacity(kappa2 * D * 8);
                                codec::pack_rq_slice(&u_v, &mut uv_bytes);
                                for &b in &uv_bytes {
                                    st.hist_uv[b as usize] += 1;
                                }

                                let (w_pub, proof, _) =
                                    prove_edit_compressed_zk_with_rng_and_timings(
                                        prof_ref,
                                        f,
                                        &u_v,
                                        t_v,
                                        &cam_seed,
                                        pk_ref,
                                        &cam_sig,
                                        desc_ref,
                                        &mut rng,
                                        1,
                                    )
                                    .unwrap();
                                let bytes = proof.to_bytes(prof_ref);
                                assert_eq!(bytes.len(), exp_sz_g.total_bytes);
                                if trial < 3 || trial + 1 == SAMPLES {
                                    assert!(verify_edit_relation_unauthenticated(
                                        prof_ref, &u_v, pk_ref, &cam_sig, desc_ref, &w_pub, &bytes
                                    ));
                                }

                                for &b in &bytes[..hdr_end] {
                                    st.hist_hdr[b as usize] += 1;
                                }
                                for &b in &bytes[hdr_end..folds_end] {
                                    st.hist_folds[b as usize] += 1;
                                }
                                for &b in &bytes[folds_end..] {
                                    st.hist_term[b as usize] += 1;
                                }

                                let zk_p = proof.zk.as_ref().unwrap();
                                let rem_h = zk_p.header.rem.as_ref().unwrap();
                                st.uv_limb0.push(u_v[0].0[0].0 as f64);
                                st.urem_limb0.push(rem_h.u_rem[0].0[0].0 as f64);
                                st.ualg_limb0.push(zk_p.header.u_alg[0].0[0].0 as f64);
                                st.srem_hat_limb0
                                    .push(rem_h.sc2.s_rem_hat.to_base_coeffs()[0].0 as f64);
                                st.sc2_g2_limb0
                                    .push(rem_h.sc2.mask_sum.to_base_coeffs()[0].0 as f64);
                                st.nu_c0_limb0
                                    .push(rem_h.nu_schnorr.c0.to_base_coeffs()[0].0 as f64);
                                st.nu_z0_limb0
                                    .push(rem_h.nu_schnorr.z_nu[0].to_base_coeffs()[0].0 as f64);
                                st.sc1_g1_limb0
                                    .push(zk_p.header.sc1.mask_sum.to_base_coeffs()[0].0 as f64);
                                st.vw_limb0.push(zk_p.header.v_w[0].0[0].0 as f64);
                                st.vrem_limb0.push(rem_h.v_rem[0].0[0].0 as f64);
                                st.pjl_coord0.push(zk_p.folds[0].p_jl[0] as f64);
                                st.zs_coord0.push(zk_p.terminal.z_s[0][0] as f64);
                                let mean = bytes.iter().map(|&b| b as u64).sum::<u64>() as f64
                                    / (bytes.len() as f64);
                                st.proof_mean_byte.push(mean);
                            }
                            st
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut merged = GrayDistStats::new();
                for p in &partials {
                    merged.merge(p);
                }
                merged
            };

        let st_zero = collect_gray(0x11, &f_zero, &u_base_zero, &t_zero);
        let st_one = collect_gray(0x22, &f_one, &u_base_one, &t_one);

        // Two-sample KS threshold at alpha = 0.001 for N vs N samples: 1.95 * sqrt(2 / N).
        let ks_limit = 1.95 * (2.0 / SAMPLES as f64).sqrt();
        let ks_checks = [
            ("u_v[0]", ks_two_sample(&st_zero.uv_limb0, &st_one.uv_limb0)),
            ("u_rem[0]", ks_two_sample(&st_zero.urem_limb0, &st_one.urem_limb0)),
            ("u_alg[0]", ks_two_sample(&st_zero.ualg_limb0, &st_one.ualg_limb0)),
            ("sc2.s_rem_hat", ks_two_sample(&st_zero.srem_hat_limb0, &st_one.srem_hat_limb0)),
            ("sc2.mask_sum", ks_two_sample(&st_zero.sc2_g2_limb0, &st_one.sc2_g2_limb0)),
            ("nu_schnorr.c0", ks_two_sample(&st_zero.nu_c0_limb0, &st_one.nu_c0_limb0)),
            ("nu_schnorr.z_nu[0]", ks_two_sample(&st_zero.nu_z0_limb0, &st_one.nu_z0_limb0)),
            ("sc1.mask_sum", ks_two_sample(&st_zero.sc1_g1_limb0, &st_one.sc1_g1_limb0)),
            ("v_w[0]", ks_two_sample(&st_zero.vw_limb0, &st_one.vw_limb0)),
            ("v_rem[0]", ks_two_sample(&st_zero.vrem_limb0, &st_one.vrem_limb0)),
            ("fold1.p_jl[0]", ks_two_sample(&st_zero.pjl_coord0, &st_one.pjl_coord0)),
            ("term.z_s[0]", ks_two_sample(&st_zero.zs_coord0, &st_one.zs_coord0)),
            ("proof_mean_byte", ks_two_sample(&st_zero.proof_mean_byte, &st_one.proof_mean_byte)),
        ];
        // Two-sample chi-square threshold for 256 byte bins (df = 255) at alpha = 0.001 is ~330.5.
        let chi2_limit = 335.0f64;
        let chi2_checks = [
            ("u_v_bytes", chi2_two_sample(&st_zero.hist_uv, &st_one.hist_uv)),
            ("header_bytes", chi2_two_sample(&st_zero.hist_hdr, &st_one.hist_hdr)),
            ("folds_bytes", chi2_two_sample(&st_zero.hist_folds, &st_one.hist_folds)),
            ("terminal_bytes", chi2_two_sample(&st_zero.hist_term, &st_one.hist_term)),
        ];

        eprintln!(
            "ZK_GRAYSCALE_HIDING_000_VS_100 n={SAMPLES}x2 ks={ks_checks:?} chi2={chi2_checks:?}"
        );
        for (name, val) in ks_checks {
            assert!(
                val < ks_limit,
                "Grayscale hiding KS for {name} exceeded threshold: {val:.4} >= {ks_limit}"
            );
        }
        for (name, val) in chi2_checks {
            assert!(
                val < chi2_limit,
                "Grayscale hiding chi2 for {name} exceeded threshold: {val:.2} >= {chi2_limit}"
            );
        }

        // 2. Redact hiding check: solid 0x00 vs high-contrast 0xFF/0xAA inside the redacted box
        //    (same outside pixels -> identical public w_pub).
        let desc_red = EditDesc::Redact {
            w_in: 16,
            h_in: 12,
            channels: 3,
            x0: 4,
            y0: 3,
            rw: 8,
            rh: 6,
            color: 42,
        };
        let prof_red = EditProfile::insecure_test_edit_zk_profile(
            &desc_red,
            [0x92u8; 32],
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            [6, 4, 3, 3, 3, 3],
            [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)],
            3,
            3,
        );
        let n_v_r = desc_red.input_len().unwrap();
        let mut vr_a = sample_image(n_v_r, 0xBEEF_0001);
        let mut vr_b = vr_a.clone();
        for dy in 0..6 {
            for dx in 0..8 {
                let off = ((3 + dy) * 16 + (4 + dx)) * 3;
                vr_a[off..off + 3].fill(0x00);
                vr_b[off..off + 3].copy_from_slice(&[0xFF, 0x00, 0xAA]);
            }
        }
        assert_eq!(desc_red.apply(&vr_a).0, desc_red.apply(&vr_b).0);
        let fr_a = pack_image(&vr_a, prof_red.params_v());
        let fr_b = pack_image(&vr_b, prof_red.params_v());
        let (ur_base_a, tr_a) = greyhound::commit_with_threads(prof_red.params_v(), &fr_a, 1);
        let (ur_base_b, tr_b) = greyhound::commit_with_threads(prof_red.params_v(), &fr_b, 1);
        assert!(ur_base_a != ur_base_b);
        let seed_b_r = prof_red.camera.seed_b_blind.unwrap();
        let bcols_r = prof_red.camera.blind_cols();
        let k2_r = prof_red.params_v().kappa2;
        const RED_N: usize = 100;
        let red_workers = default_threads().clamp(1, RED_N);
        let (red_cam_pk, red_cam_sk) = mldsa::keypair_from_seed(&[0xC3u8; mldsa::SEED_BYTES]);
        let run_red = |tag: u8, f: &[[u8; D]], u_base: &[Rq], t_v: &[Vec<Rq>]| -> ([u64; 256], Vec<f64>) {
            let chunk = RED_N.div_ceil(red_workers);
            let prof_ref = &prof_red;
            let desc_ref = &desc_red;
            let pk_ref = &red_cam_pk;
            let sk_ref = &red_cam_sk;
            let partials: Vec<([u64; 256], Vec<f64>)> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(red_workers);
                for w in 0..red_workers {
                    let lo = w * chunk;
                    if lo >= RED_N {
                        break;
                    }
                    let hi = (lo + chunk).min(RED_N);
                    handles.push(scope.spawn(move || {
                        let mut hist = [0u64; 256];
                        let mut mean_bytes = Vec::with_capacity(hi - lo);
                        for trial in lo..hi {
                            let mut seed = [0u8; zk::SECRET_SEED_BYTES];
                            seed[0] = tag;
                            seed[1..9].copy_from_slice(&(trial as u64).to_le_bytes());
                            let mut rng = Shake256Rng::from_seed(b"red-hide", &seed);
                            let mut cam_seed = [0u8; zk::SECRET_SEED_BYTES];
                            rng.fill_bytes(&mut cam_seed);
                            let r_cam = zk::sample_cam_blinding(&cam_seed, bcols_r);
                            let blind = commit_i16_256_par(&seed_b_r, k2_r, &r_cam, 1);
                            let u_v: Vec<Rq> =
                                u_base.iter().zip(&blind).map(|(x, b)| x.add(b)).collect();
                            let cam_msg =
                                CameraSignedMsg::from_edit_profile(prof_ref, desc_ref, u_v.clone());
                            let cam_sig = cam_msg.sign_deterministic(sk_ref);
                            let (w_pub, proof, _) = prove_edit_compressed_zk_with_rng_and_timings(
                                prof_ref,
                                f,
                                &u_v,
                                t_v,
                                &cam_seed,
                                pk_ref,
                                &cam_sig,
                                desc_ref,
                                &mut rng,
                                1,
                            )
                            .unwrap();
                            let bytes = proof.to_bytes(prof_ref);
                            if trial < 3 {
                                assert!(verify_edit_relation_unauthenticated(
                                    prof_ref, &u_v, pk_ref, &cam_sig, desc_ref, &w_pub, &bytes
                                ));
                            }
                            for &b in &bytes {
                                hist[b as usize] += 1;
                            }
                            mean_bytes.push(
                                bytes.iter().map(|&b| b as u64).sum::<u64>() as f64
                                    / (bytes.len() as f64),
                            );
                        }
                        (hist, mean_bytes)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut hist = [0u64; 256];
            let mut mean_bytes = Vec::with_capacity(RED_N);
            for (h, m) in partials {
                for i in 0..256 {
                    hist[i] += h[i];
                }
                mean_bytes.extend_from_slice(&m);
            }
            (hist, mean_bytes)
        };
        let (hr_a, mr_a) = run_red(0x31, &fr_a, &ur_base_a, &tr_a);
        let (hr_b, mr_b) = run_red(0x42, &fr_b, &ur_base_b, &tr_b);
        let ks_red = ks_two_sample(&mr_a, &mr_b);
        let chi2_red = chi2_two_sample(&hr_a, &hr_b);
        eprintln!("ZK_REDACT_HIDING n={RED_N}x2 ks_mean={ks_red:.4} chi2_bytes={chi2_red:.2}");
        // N = 100 vs 100 alpha=0.001 KS threshold: 1.95 * sqrt(2/100) = 0.276.
        assert!(ks_red < 0.276, "Redact hiding KS too large: {ks_red:.4}");
        assert!(chi2_red < 335.0, "Redact hiding chi2 too large: {chi2_red:.2}");
    }

    /// Shared authenticated 3 MP ZK E2E completeness + VerifierKey + tamper + cross-mode runner.
    fn run_3mp_zk_authenticated_e2e_check(
        label: &str,
        zk_id: ProfileId,
        nonzk_id: ProfileId,
        desc: &EditDesc,
        seed_byte: u8,
    ) {
        use crate::zk::Shake256Rng;

        let threads = default_threads();
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[seed_byte; mldsa::SEED_BYTES]);
        let (other_pk, _) = mldsa::keypair_from_seed(&[seed_byte.wrapping_add(1); mldsa::SEED_BYTES]);

        let prof_zk = registered_edit_profile(zk_id).expect("ZK profile must be registered");
        let prof_nonzk = registered_edit_profile(nonzk_id).expect("non-ZK profile must be registered");
        assert!(prof_zk.validate_registered(desc), "{label}: ZK profile must admit desc");
        assert!(prof_nonzk.validate_registered(desc), "{label}: non-ZK profile must admit desc");

        let v = sample_image(desc.input_len().unwrap(), 0x3A00_7000 + seed_byte as u64);
        let f = pack_image(&v, prof_zk.params_v());
        let cam_blind_seed = [seed_byte.wrapping_add(0x50); zk::SECRET_SEED_BYTES];

        let (u_v_zk, t_v_zk) = commit_camera_for_profile_with_seed_and_threads(
            &prof_zk.camera,
            &f,
            Some(&cam_blind_seed),
            threads,
        );
        let cam_msg_zk = CameraSignedMsg::from_edit_profile(&prof_zk, desc, u_v_zk.clone());
        let cam_sig_zk = cam_msg_zk.sign_deterministic(&cam_sk);
        assert_eq!(cam_msg_zk.commitment_bytes(), 2_560);

        let mut rng = Shake256Rng::from_seed(b"test-3mp-zk-e2e", &[seed_byte; zk::SECRET_SEED_BYTES]);
        let (w_pub, proof_zk, pt) = prove_edit_compressed_zk_with_rng_and_timings(
            &prof_zk,
            &f,
            &u_v_zk,
            &t_v_zk,
            &cam_blind_seed,
            &cam_pk,
            &cam_sig_zk,
            desc,
            &mut rng,
            threads,
        )
        .unwrap();
        let bytes_zk = proof_zk.to_bytes(&prof_zk);
        let exp_sz = prof_zk.expected_proof_size(desc).expect("expected size");
        assert_eq!(bytes_zk.len(), exp_sz.total_bytes, "{label}: wire length mismatch");
        assert_eq!(proof_zk.size_breakdown(&prof_zk), exp_sz, "{label}: breakdown mismatch");

        let (ok_cold, vt_cold) = verify_edit_compressed_with_timings(
            &prof_zk,
            &cam_msg_zk,
            &cam_pk,
            &cam_sig_zk,
            desc,
            &w_pub,
            &bytes_zk,
            threads,
        );
        assert!(ok_cold, "{label}: 3 MP authenticated ZK cold verification failed");

        let vk_zk = VerifierKey::new_with_threads(&prof_zk, threads);
        assert!(vk_zk.is_registered());
        assert!(vk_zk.size_bytes() <= DEFAULT_VERIFIER_KEY_BUDGET_BYTES);
        let (ok_vk, vt_vk) = verify_edit_compressed_with_key_timings(
            &vk_zk,
            &cam_msg_zk,
            &cam_pk,
            &cam_sig_zk,
            desc,
            &w_pub,
            &bytes_zk,
            threads,
        );
        assert!(ok_vk, "{label}: 3 MP authenticated ZK VerifierKey verification failed");

        eprintln!(
            "3MP_ZK_{label} threads={threads} bytes={} prove_s={:.3} verify_cold_s={:.3} verify_vk_s={:.3} jl_tries={:?} term_jl={} rej1={:?}",
            bytes_zk.len(),
            pt.total_s - pt.apply_s,
            vt_cold.total_s,
            vt_vk.total_s,
            pt.zk_jl_tries,
            pt.zk_terminal_jl_tries,
            pt.zk_terminal_rej1_tries,
        );

        // Tamper checks on header, remainder fields (when D > 1), fold, terminal, w_pub, sig, PK, truncation.
        let assert_mutated_rejects =
            |field: &str, mutator: &dyn Fn(&mut ZkCompressedEditProof)| {
                let mut mutated = proof_zk.clone();
                mutator(mutated.zk.as_mut().unwrap());
                let bad_bytes = mutated.to_bytes(&prof_zk);
                assert!(
                    !verify_edit_compressed_with_key_timings(
                        &vk_zk,
                        &cam_msg_zk,
                        &cam_pk,
                        &cam_sig_zk,
                        desc,
                        &w_pub,
                        &bad_bytes,
                        threads,
                    )
                    .0,
                    "{label}/{field}: VerifierKey accepted tampered 3 MP ZK proof"
                );
            };
        assert_mutated_rejects("u_alg", &|z| {
            z.header.u_alg[0].0[0] = z.header.u_alg[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("sc1.mask_sum", &|z| {
            z.header.sc1.mask_sum = z.header.sc1.mask_sum.add(Fq4::ONE)
        });
        assert_mutated_rejects("v_w", &|z| {
            z.header.v_w[0].0[0] = z.header.v_w[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("fold1.u1", &|z| {
            z.folds[0].u1[0].0[0] = z.folds[0].u1[0].0[0].add(F::ONE)
        });
        assert_mutated_rejects("term.z_s", &|z| z.terminal.z_s[0][0] ^= 1);
        if desc.divisor() > 1 {
            assert_mutated_rejects("u_rem", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.u_rem[0].0[0] = r.u_rem[0].0[0].add(F::ONE);
            });
            assert_mutated_rejects("sc2.s_rem_hat", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.sc2.s_rem_hat = r.sc2.s_rem_hat.add(Fq4::ONE);
            });
            assert_mutated_rejects("nu_schnorr.c0", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.nu_schnorr.c0 = r.nu_schnorr.c0.add(Fq4::ONE);
            });
            assert_mutated_rejects("nu_schnorr.z_nu", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.nu_schnorr.z_nu[0] = r.nu_schnorr.z_nu[0].add(Fq4::ONE);
            });
            assert_mutated_rejects("v_rem", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.v_rem[0].0[0] = r.v_rem[0].0[0].add(F::ONE);
            });
        }

        // Camera sig, wrong PK, tampered w_pub, truncated bytes, and cross-mode replay rejected.
        let mut bad_sig = cam_sig_zk.clone();
        bad_sig.0[0] ^= 1;
        assert!(!verify_edit_compressed_with_key(&vk_zk, &cam_msg_zk, &cam_pk, &bad_sig, desc, &w_pub, &bytes_zk));
        assert!(!verify_edit_compressed_with_key(&vk_zk, &cam_msg_zk, &other_pk, &cam_sig_zk, desc, &w_pub, &bytes_zk));
        let mut w_bad = w_pub.clone();
        w_bad[0] ^= 1;
        assert!(!verify_edit_compressed_with_key(&vk_zk, &cam_msg_zk, &cam_pk, &cam_sig_zk, desc, &w_bad, &bytes_zk));
        assert!(!verify_edit_compressed_with_key(&vk_zk, &cam_msg_zk, &cam_pk, &cam_sig_zk, desc, &w_pub, &bytes_zk[..bytes_zk.len() - 1]));
        assert!(!verify_edit_compressed(&prof_nonzk, &cam_msg_zk, &cam_pk, &cam_sig_zk, desc, &w_pub, &bytes_zk));
    }

    #[test]
    fn zk_redact_and_crop_redact_3mp_authenticated_e2e_completeness_and_tamper() {
        let desc_redact = EditDesc::Redact {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            x0: 512,
            y0: 384,
            rw: 1024,
            rh: 768,
            color: 77,
        };
        run_3mp_zk_authenticated_e2e_check(
            "REDACT",
            ProfileId::HonestCameraRedact3MpZk,
            ProfileId::HonestCameraRedact3Mp,
            &desc_redact,
            0x41,
        );

        let desc_cr = EditDesc::CropRedact {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            crop_x0: 512,
            crop_y0: 384,
            cw: 1024,
            ch: 768,
            box_x0: 256,
            box_y0: 192,
            rw: 512,
            rh: 384,
            color: 123,
        };
        run_3mp_zk_authenticated_e2e_check(
            "CROP_REDACT",
            ProfileId::HonestCameraCropRedact3MpZk,
            ProfileId::HonestCameraCropRedact3Mp,
            &desc_cr,
            0x43,
        );
    }

    #[test]
    fn zk_grayscale_3mp_authenticated_e2e_completeness_and_tamper() {
        let desc = EditDesc::Grayscale { w_in: 2048, h_in: 1536 };
        run_3mp_zk_authenticated_e2e_check(
            "GRAYSCALE",
            ProfileId::HonestCameraGrayscale3MpZk,
            ProfileId::HonestCameraGrayscale3Mp,
            &desc,
            0x45,
        );
    }

    #[test]
    fn zk_boxblur_3mp_authenticated_e2e_completeness_and_tamper() {
        let desc = EditDesc::BoxBlur { w_in: 2048, h_in: 1536, channels: 3 };
        run_3mp_zk_authenticated_e2e_check(
            "BOXBLUR",
            ProfileId::HonestCameraBoxBlur3MpZk,
            ProfileId::HonestCameraBoxBlur3Mp,
            &desc,
            0x47,
        );
    }

    #[test]
    fn zk_resize_3mp_authenticated_e2e_completeness_and_tamper() {
        let desc = EditDesc::Resize {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            w_out: 1024,
            h_out: 768,
        };
        run_3mp_zk_authenticated_e2e_check(
            "RESIZE",
            ProfileId::HonestCameraResize3MpZk,
            ProfileId::HonestCameraResize3Mp,
            &desc,
            0x49,
        );
    }

    #[test]
    fn zk_downscale2x_3mp_authenticated_e2e_completeness_and_tamper() {
        let desc = EditDesc::Downscale2x { w_in: 2048, h_in: 1536, channels: 3 };
        run_3mp_zk_authenticated_e2e_check(
            "DOWNSCALE2X",
            ProfileId::HonestCameraDownscale2x3MpZk,
            ProfileId::HonestCameraDownscale2x3Mp,
            &desc,
            0x4B,
        );
    }

    /// Shared randomized differential verifier harness checking keyed (`64 MB`, `16 MB`, `0 B`) vs
    /// unkeyed equivalence across randomized valid proofs and every tamper class on a 3 MP ZK edit.
    fn run_zk_verifier_key_differential_3mp(
        label: &str,
        zk_id: ProfileId,
        nonzk_id: ProfileId,
        other_30mp_id: ProfileId,
        descs: &[EditDesc],
        seed_tag: u8,
    ) {
        use crate::zk::Shake256Rng;

        let threads = default_threads();
        let prof = registered_edit_profile(zk_id).expect("ZK profile must be registered");
        let prof_nonzk =
            registered_edit_profile(nonzk_id).expect("non-ZK profile must be registered");
        let prof_30mp =
            registered_edit_profile(other_30mp_id).expect("30 MP ZK profile must be registered");

        // Build VerifierKeys at 64 MB (default), 16 MB (partial), and 0 B (bias + key-only).
        let vk64_t0 = Instant::now();
        let vk64 = VerifierKey::with_budget_bytes(&prof, DEFAULT_VERIFIER_KEY_BUDGET_BYTES, threads);
        let vk64_build_s = vk64_t0.elapsed().as_secs_f64();
        let vk16 = VerifierKey::with_budget_bytes(&prof, 16_000_000, threads);
        let vk0 = VerifierKey::with_budget_bytes(&prof, 0, threads);

        assert!(vk64.is_registered() && vk16.is_registered() && vk0.is_registered());
        assert!(
            vk64.size_bytes() <= DEFAULT_VERIFIER_KEY_BUDGET_BYTES,
            "{label}: 64 MB vk exceeded budget ({} B)",
            vk64.size_bytes()
        );
        assert!(
            vk16.size_bytes() <= 16_000_000,
            "{label}: 16 MB vk exceeded budget ({} B)",
            vk16.size_bytes()
        );
        assert_eq!(vk0.cached_matrix_entries(), 0);
        assert_eq!(vk0.cached_matrix_bytes(), 0);
        assert!(vk0.size_bytes() < 64_000, "{label}: 0 B vk unexpectedly large ({})", vk0.size_bytes());
        assert!(
            vk16.cached_matrix_entries() > 0
                && vk16.cached_matrix_entries() < vk64.cached_matrix_entries()
                && vk64.cached_matrix_entries() <= vk64.total_matrix_entries(),
            "{label}: expected strict monotonicity 0 < vk16 ({}) < vk64 ({}) <= total ({})",
            vk16.cached_matrix_entries(),
            vk64.cached_matrix_entries(),
            vk64.total_matrix_entries()
        );
        // Terminal [A_term | E_term], [D_term | E_D,term] (4 row-major matrices) fit in both 64 MB and 16 MB.
        assert_eq!(vk64.matrix_cache.row_major_256.len(), 4);
        assert_eq!(vk16.matrix_cache.row_major_256.len(), 4);
        assert!(vk64
            .matrix_cache
            .row_major_256
            .iter()
            .all(|m| m.cached_cols == m.total_cols));
        assert!(vk64.matrix_cache.col_major_256.len() > vk16.matrix_cache.col_major_256.len());
        // Deepest-first order check: Fold 6's B_6 must be the first column-major 256-bit matrix
        // and fully cached at both 64 MB and 16 MB.
        let fold6_seed_b = prof.schedule.levels.last().unwrap().zk_config.as_ref().unwrap().seed_b_256;
        assert_eq!(vk64.matrix_cache.col_major_256[0].seed, fold6_seed_b);
        assert_eq!(
            vk64.matrix_cache.col_major_256[0].cached_cols,
            vk64.matrix_cache.col_major_256[0].total_cols
        );
        assert_eq!(vk16.matrix_cache.col_major_256[0].seed, fold6_seed_b);
        assert_eq!(
            vk16.matrix_cache.col_major_256[0].cached_cols,
            vk16.matrix_cache.col_major_256[0].total_cols
        );

        let vks: [(&str, &VerifierKey); 3] = [("64MB", &vk64), ("16MB", &vk16), ("0B", &vk0)];

        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[seed_tag; mldsa::SEED_BYTES]);
        let (other_pk, _) =
            mldsa::keypair_from_seed(&[seed_tag.wrapping_add(17); mldsa::SEED_BYTES]);

        let mut st = 0xD1FF_2026_0000_0000u64 ^ ((seed_tag as u64) << 16);
        let mut next_u64 = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st ^ (st >> 32)
        };

        // 1. Randomized valid proof trials: keyed (64 MB / 16 MB / 0 B) == unkeyed == true.
        let mut last_bundle = None;
        for (trial, desc) in descs.iter().enumerate() {
            assert!(prof.validate_registered(desc));
            let v = sample_image(desc.input_len().unwrap(), next_u64());
            let f = pack_image(&v, prof.params_v());
            let mut cam_blind_seed = [0u8; zk::SECRET_SEED_BYTES];
            for chunk in cam_blind_seed.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&next_u64().to_le_bytes());
            }
            let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
                &prof.camera,
                &f,
                Some(&cam_blind_seed),
                threads,
            );
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);

            let mut rng_seed = [0u8; zk::SECRET_SEED_BYTES];
            for chunk in rng_seed.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&next_u64().to_le_bytes());
            }
            let mut rng = Shake256Rng::from_seed(b"zk-vk-diff-prove", &rng_seed);
            let (w_pub, proof, _) = prove_edit_compressed_zk_with_rng_and_timings(
                &prof,
                &f,
                &u_v,
                &t_v,
                &cam_blind_seed,
                &cam_pk,
                &cam_sig,
                desc,
                &mut rng,
                threads,
            )
            .unwrap();
            let bytes = proof.to_bytes(&prof);

            let (ok_u_1t, vt_u_1t) = verify_edit_compressed_with_timings(
                &prof, &cam_msg, &cam_pk, &cam_sig, desc, &w_pub, &bytes, 1,
            );
            assert!(ok_u_1t, "{label}/trial{trial}: unkeyed 1T verifier rejected valid proof");
            assert!(
                verify_edit_compressed_with_timings(
                    &prof, &cam_msg, &cam_pk, &cam_sig, desc, &w_pub, &bytes, threads,
                )
                .0,
                "{label}/trial{trial}: unkeyed {threads}T verifier rejected valid proof"
            );

            for (b_label, vk) in vks {
                let (ok_k_1t, vt_k_1t) = verify_edit_compressed_with_key_timings(
                    vk, &cam_msg, &cam_pk, &cam_sig, desc, &w_pub, &bytes, 1,
                );
                assert_eq!(
                    ok_k_1t, ok_u_1t,
                    "{label}/trial{trial}/{b_label}: keyed 1T diverged from unkeyed on valid proof"
                );
                if trial == 0 {
                    let f1_u = vt_u_1t.folds_s.first().copied().unwrap_or(0.0);
                    let f26_u: f64 = vt_u_1t.folds_s.iter().skip(1).sum();
                    let f1_k = vt_k_1t.folds_s.first().copied().unwrap_or(0.0);
                    let f26_k: f64 = vt_k_1t.folds_s.iter().skip(1).sum();
                    let f1_agg_u = vt_u_1t.fold_steps.first().map_or(0.0, |s| s.agg_s);
                    let f1_agg_k = vt_k_1t.fold_steps.first().map_or(0.0, |s| s.agg_s);
                    let f26_agg_u: f64 = vt_u_1t.fold_steps.iter().skip(1).map(|s| s.agg_s).sum();
                    let f26_agg_k: f64 = vt_k_1t.fold_steps.iter().skip(1).map(|s| s.agg_s).sum();
                    let f1_lifts_u = vt_u_1t.fold_steps.first().map_or(0.0, |s| s.jl_lifts_s);
                    let f26_lifts_u: f64 =
                        vt_u_1t.fold_steps.iter().skip(1).map(|s| s.jl_lifts_s).sum();
                    eprintln!(
                        "ZK_VK_DIFF_{label}_{b_label} vk_build={vk64_build_s:.4}s vk_bytes={} cached={:.1}/{:.1}MB \
                         unkeyed_1t={:.4}s (root={:.4}s f1={f1_u:.4}s[lifts={f1_lifts_u:.4} agg={f1_agg_u:.4}] \
                         f2..6={f26_u:.4}s[lifts={f26_lifts_u:.4} agg={f26_agg_u:.4}] term={:.4}s) -> \
                         keyed_1t={:.4}s (root={:.6}s f1={f1_k:.4}s[agg={f1_agg_k:.4}] \
                         f2..6={f26_k:.4}s[agg={f26_agg_k:.4}] term={:.4}s) speedup={:.2}x agg_speedup={:.2}x",
                        vk.size_bytes(),
                        vk.cached_matrix_bytes() as f64 / 1e6,
                        vk.total_matrix_bytes() as f64 / 1e6,
                        vt_u_1t.total_s,
                        vt_u_1t.root_compile_s,
                        vt_u_1t.terminal_s,
                        vt_k_1t.total_s,
                        vt_k_1t.root_compile_s,
                        vt_k_1t.terminal_s,
                        vt_u_1t.total_s / vt_k_1t.total_s.max(1e-9),
                        (f1_agg_u + f26_agg_u) / (f1_agg_k + f26_agg_k).max(1e-9),
                    );
                }
            }
            assert!(
                verify_edit_compressed_with_key_timings(
                    &vk64, &cam_msg, &cam_pk, &cam_sig, desc, &w_pub, &bytes, threads,
                )
                .0
            );
            last_bundle = Some((*desc, cam_msg, cam_sig, w_pub, proof, bytes));
        }

        let (desc, cam_msg, cam_sig, w_pub, proof, bytes) = last_bundle.unwrap();

        // Differential assertion helper: unkeyed and all 3 VK budgets must agree (and reject).
        let check_diff_reject = |case_name: &str,
                                 msg: &CameraSignedMsg,
                                 pk: &mldsa::PublicKey,
                                 sig: &mldsa::Signature,
                                 d: &EditDesc,
                                 w: &[u8],
                                 b: &[u8]| {
            let ok_u = verify_edit_compressed_with_timings(&prof, msg, pk, sig, d, w, b, threads).0;
            assert!(!ok_u, "{label}/{case_name}: unkeyed verifier accepted tampered input");
            for (b_label, vk) in vks {
                let ok_k =
                    verify_edit_compressed_with_key_timings(vk, msg, pk, sig, d, w, b, threads).0;
                assert_eq!(
                    ok_k, ok_u,
                    "{label}/{case_name}/{b_label}: keyed ({ok_k}) != unkeyed ({ok_u})"
                );
            }
        };

        // 2. Camera auth & CameraSignedMsg tampers.
        check_diff_reject("wrong_cam_pk", &cam_msg, &other_pk, &cam_sig, &desc, &w_pub, &bytes);
        let mut bad_sig = cam_sig.clone();
        let sig_pos = (next_u64() as usize) % bad_sig.0.len();
        bad_sig.0[sig_pos] ^= 1;
        check_diff_reject("bad_cam_sig", &cam_msg, &cam_pk, &bad_sig, &desc, &w_pub, &bytes);

        let bad_msgs: [(&str, fn(&mut CameraSignedMsg)); 10] = [
            ("camera_profile_id", |m| m.camera_profile_id = CameraProfileId::HonestCamera30MpZk),
            ("camera_digest", |m| m.camera_digest[0] ^= 1),
            ("width", |m| m.width += 1),
            ("height", |m| m.height += 1),
            ("channels", |m| m.channels = 1),
            ("m_v", |m| m.m_v *= 2),
            ("r_v", |m| m.r_v += 1),
            ("u_v_val", |m| m.u_v[0].0[0] = m.u_v[0].0[0].add(F::ONE)),
            ("u_v_len", |m| {
                m.u_v.pop();
            }),
            ("u_v_non_canon", |m| m.u_v[0].0[0] = F(P)),
        ];
        for (tag, mutate) in bad_msgs {
            let mut m = cam_msg.clone();
            mutate(&mut m);
            let sig_m = if m.try_to_bytes().is_some() {
                m.sign_deterministic(&cam_sk)
            } else {
                cam_sig.clone()
            };
            check_diff_reject(
                &format!("cam_msg.{tag}"),
                &m,
                &cam_pk,
                &sig_m,
                &desc,
                &w_pub,
                &bytes,
            );
        }

        // 3. Public output, descriptor, and wire framing tampers.
        let mut bad_w = w_pub.clone();
        let w_pos = (next_u64() as usize) % bad_w.len();
        bad_w[w_pos] ^= 1;
        check_diff_reject("w_pub_flip", &cam_msg, &cam_pk, &cam_sig, &desc, &bad_w, &bytes);

        let bad_desc = match desc {
            EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch } => EditDesc::Crop {
                w_in,
                h_in,
                channels,
                x0: if x0 > 0 { x0 - 1 } else { x0 + 1 },
                y0,
                cw,
                ch,
            },
            EditDesc::Grayscale { w_in, h_in } => {
                EditDesc::Grayscale { w_in: w_in - 1, h_in }
            }
            other => other,
        };
        check_diff_reject("bad_desc", &cam_msg, &cam_pk, &cam_sig, &bad_desc, &w_pub, &bytes);

        check_diff_reject(
            "truncated",
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &bytes[..bytes.len() - 1],
        );
        let mut trailing = bytes.clone();
        trailing.push(0u8);
        check_diff_reject("trailing_byte", &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &trailing);
        for k in 0..3 {
            let pos = (next_u64() as usize) % bytes.len();
            let mut flipped = bytes.clone();
            flipped[pos] ^= 1u8 << ((next_u64() as usize) % 8);
            check_diff_reject(
                &format!("raw_flip_{k}"),
                &cam_msg,
                &cam_pk,
                &cam_sig,
                &desc,
                &w_pub,
                &flipped,
            );
        }

        // 4. Structured ZK proof tampers across header, folds 1..6, and every Level-7 terminal field.
        let check_mutated = |field: &str, mutator: &dyn Fn(&mut ZkCompressedEditProof)| {
            let mut mutated = proof.clone();
            mutator(mutated.zk.as_mut().unwrap());
            let bad_bytes = mutated.to_bytes(&prof);
            check_diff_reject(field, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bad_bytes);
        };

        let delta_f = F::from_u64((next_u64() % (P - 1)) + 1);
        let delta_fq4 = Fq4::from_base(delta_f);
        let sc1_r = (next_u64() as usize) % proof.zk.as_ref().unwrap().header.sc1.round_polys.len();

        check_mutated("hdr.u_alg", &|z| {
            z.header.u_alg[0].0[0] = z.header.u_alg[0].0[0].add(delta_f)
        });
        check_mutated("hdr.sc1.mask_sum", &|z| {
            z.header.sc1.mask_sum = z.header.sc1.mask_sum.add(delta_fq4)
        });
        check_mutated("hdr.sc1.round_poly", &|z| {
            z.header.sc1.round_polys[sc1_r][1] = z.header.sc1.round_polys[sc1_r][1].add(delta_fq4)
        });
        check_mutated("hdr.v_w", &|z| z.header.v_w[0].0[0] = z.header.v_w[0].0[0].add(delta_f));

        if desc.divisor() > 1 {
            let sc2_r = (next_u64() as usize)
                % proof.zk.as_ref().unwrap().header.rem.as_ref().unwrap().sc2.round_polys.len();
            check_mutated("hdr.u_rem", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.u_rem[0].0[0] = r.u_rem[0].0[0].add(delta_f);
            });
            check_mutated("hdr.sc2.s_rem_hat", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.sc2.s_rem_hat = r.sc2.s_rem_hat.add(delta_fq4);
            });
            check_mutated("hdr.sc2.mask_sum", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.sc2.mask_sum = r.sc2.mask_sum.add(delta_fq4);
            });
            check_mutated("hdr.sc2.round_poly", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.sc2.round_polys[sc2_r][2] = r.sc2.round_polys[sc2_r][2].add(delta_fq4);
            });
            check_mutated("hdr.nu_schnorr.c0", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.nu_schnorr.c0 = r.nu_schnorr.c0.add(delta_fq4);
            });
            check_mutated("hdr.nu_schnorr.c1", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.nu_schnorr.c1 = r.nu_schnorr.c1.add(delta_fq4);
            });
            check_mutated("hdr.nu_schnorr.z_nu", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.nu_schnorr.z_nu[0] = r.nu_schnorr.z_nu[0].add(delta_fq4);
            });
            check_mutated("hdr.v_rem", &|z| {
                let r = z.header.rem.as_mut().unwrap();
                r.v_rem[0].0[0] = r.v_rem[0].0[0].add(delta_f);
            });
        }

        // Fold tampers: Level 1 (merged u_1), Level 6 (unsplit i32 handoff), plus a random
        // mid level in 2..=5.
        assert!(proof.zk.as_ref().unwrap().folds[0].u_jl.is_none());
        let mid_idx = 1 + ((next_u64() as usize) % 4);
        check_mutated(&format!("fold{}.u1", mid_idx + 1), &|z| {
            z.folds[mid_idx].u1[0].0[0] = z.folds[mid_idx].u1[0].0[0].add(delta_f)
        });
        check_mutated(&format!("fold{}.u2", mid_idx + 1), &|z| {
            z.folds[mid_idx].u2[0].0[0] = z.folds[mid_idx].u2[0].0[0].add(delta_f)
        });
        for idx in [0usize, 5usize] {
            check_mutated(&format!("fold{}.u1", idx + 1), &|z| {
                z.folds[idx].u1[0].0[0] = z.folds[idx].u1[0].0[0].add(delta_f)
            });
            check_mutated(&format!("fold{}.p_jl", idx + 1), &|z| z.folds[idx].p_jl[0] ^= 1);
            check_mutated(&format!("fold{}.sign_schnorr", idx + 1), &|z| {
                { let sg = z.folds[idx].sign_schnorr.as_mut().unwrap(); sg.c0 = sg.c0.add(delta_fq4) }
            });
            check_mutated(&format!("fold{}.norm_proof", idx + 1), &|z| {
                z.folds[idx].norm_proof.schnorr.z =
                    z.folds[idx].norm_proof.schnorr.z.add(delta_fq4)
            });
            check_mutated(&format!("fold{}.b_lifts", idx + 1), &|z| {
                z.folds[idx].b_lifts[0].0[3] = z.folds[idx].b_lifts[0].0[3].add(delta_f)
            });
            check_mutated(&format!("fold{}.u2", idx + 1), &|z| {
                z.folds[idx].u2[0].0[0] = z.folds[idx].u2[0].0[0].add(delta_f)
            });
        }

        // Terminal Level 7 tampers (all 14 wire fields).
        check_mutated("term.t_term", &|z| {
            z.terminal.t_term[0][0].0[0] = z.terminal.t_term[0][0].0[0].add(delta_f)
        });
        check_mutated("term.p_jl", &|z| z.terminal.p_jl[0] ^= 1);
        check_mutated("term.sign_schnorr", &|z| {
            z.terminal.sign_schnorr.z = z.terminal.sign_schnorr.z.add(delta_fq4)
        });
        check_mutated("term.norm_proof", &|z| {
            z.terminal.norm_proof.sumcheck.mask_sum =
                z.terminal.norm_proof.sumcheck.mask_sum.add(delta_fq4)
        });
        check_mutated("term.b_lifts", &|z| {
            z.terminal.b_lifts[1].0[2] = z.terminal.b_lifts[1].0[2].add(delta_f)
        });
        check_mutated("term.u_mu", &|z| {
            z.terminal.u_mu[0].0[0] = z.terminal.u_mu[0].0[0].add(delta_f)
        });
        check_mutated("term.h_wire", &|z| {
            z.terminal.h_wire[0].0[0] = z.terminal.h_wire[0].0[0].add(delta_f)
        });
        check_mutated("term.g1_tilde", &|z| {
            z.terminal.g1_tilde[0].0[0] = z.terminal.g1_tilde[0].0[0].add(delta_f)
        });
        check_mutated("term.c", &|z| {
            z.terminal.c[0].0[0] = if z.terminal.c[0].0[0] == 0 { 1 } else { 0 };
        });
        check_mutated("term.z_s", &|z| z.terminal.z_s[0][0] ^= 1);
        check_mutated("term.z_rt", &|z| z.terminal.z_rt[0][0] ^= 1);
        check_mutated("term.d_term", &|z| {
            z.terminal.d_term.0[0] = if z.terminal.d_term.0[0] == 0 { 1 } else { 0 };
        });
        check_mutated("term.z_mu", &|z| z.terminal.z_mu[0][0] ^= 1);
        check_mutated("term.z_rmu", &|z| z.terminal.z_rmu[0][0] ^= 1);

        // 5. Cross-mode, cross-profile, and tampered-profile VerifierKey rejections.
        let vk_nonzk = VerifierKey::with_budget_bytes(&prof_nonzk, 0, threads);
        assert!(!verify_edit_compressed_with_key(
            &vk_nonzk, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
        ));
        let vk_30mp = VerifierKey::with_budget_bytes(&prof_30mp, 0, threads);
        assert!(!verify_edit_compressed_with_key(
            &vk_30mp, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes
        ));
        let mut tampered_prof = prof.clone();
        tampered_prof.edit_digest[0] ^= 1;
        let tampered_vk = VerifierKey::with_budget_bytes(&tampered_prof, 16_000_000, threads);
        assert!(!tampered_vk.is_registered());
        assert!(!verify_edit_compressed_with_key(
            &tampered_vk,
            &cam_msg,
            &cam_pk,
            &cam_sig,
            &desc,
            &w_pub,
            &bytes
        ));
    }

    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow; run with --features slow-tests")]
    fn zk_verifier_key_differential_crop_3mp() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        let descs = [
            EditDesc::Crop {
                w_in: 2048,
                h_in: 1536,
                channels: 3,
                x0: 512,
                y0: 384,
                cw: 1024,
                ch: 768,
            },
            EditDesc::Crop {
                w_in: 2048,
                h_in: 1536,
                channels: 3,
                x0: 137,
                y0: 211,
                cw: 777,
                ch: 555,
            },
        ];
        run_zk_verifier_key_differential_3mp(
            "CROP",
            ProfileId::HonestCameraCrop3MpZk,
            ProfileId::HonestCameraCrop3Mp,
            ProfileId::HonestCameraCrop30MpZk,
            &descs,
            0x71,
        );
    }

    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow; run with --features slow-tests")]
    fn zk_verifier_key_differential_grayscale_3mp() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        let descs = [
            EditDesc::Grayscale { w_in: 2048, h_in: 1536 },
            EditDesc::Grayscale { w_in: 1024, h_in: 768 },
        ];
        run_zk_verifier_key_differential_3mp(
            "GRAYSCALE",
            ProfileId::HonestCameraGrayscale3MpZk,
            ProfileId::HonestCameraGrayscale3Mp,
            ProfileId::HonestCameraGrayscale30MpZk,
            &descs,
            0x73,
        );
    }

    #[test]
    fn zk_multi_edit_shared_uv_3mp_and_cross_edit_replay_rejection() {
        use crate::zk::Shake256Rng;

        let threads = default_threads();
        let cam3_zk = CameraProfile::hc_cam_3mp_zk();
        assert!(cam3_zk.validate_registered());

        let (w_in, h_in, ch) = (2048usize, 1536usize, 3usize);
        let v = sample_image(w_in * h_in * ch, 0x5A1E_D000_3344);
        let f = pack_image(&v, &cam3_zk.params);
        let cam_blind_seed = [0x9Du8; zk::SECRET_SEED_BYTES];

        // One signed ZK camera capture shared across all three edits.
        let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
            &cam3_zk,
            &f,
            Some(&cam_blind_seed),
            threads,
        );
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0xB5u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_camera_profile(&cam3_zk, w_in, h_in, ch, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);
        assert_eq!(cam_msg.commitment_bytes(), 2_560);

        let specs: [(&str, ProfileId, EditDesc, u8); 3] = [
            (
                "crop_zk",
                ProfileId::HonestCameraCrop3MpZk,
                EditDesc::Crop { w_in, h_in, channels: ch, x0: 400, y0: 300, cw: 1024, ch: 768 },
                0xA1,
            ),
            (
                "grayscale_zk",
                ProfileId::HonestCameraGrayscale3MpZk,
                EditDesc::Grayscale { w_in, h_in },
                0xA2,
            ),
            (
                "redact_zk",
                ProfileId::HonestCameraRedact3MpZk,
                EditDesc::Redact {
                    w_in,
                    h_in,
                    channels: ch,
                    x0: 512,
                    y0: 384,
                    rw: 1024,
                    rh: 768,
                    color: 42,
                },
                0xA3,
            ),
        ];

        struct EditBundle {
            label: &'static str,
            prof: EditProfile,
            vk: VerifierKey,
            desc: EditDesc,
            w_pub: Vec<u8>,
            bytes: Vec<u8>,
        }

        let mut bundles = Vec::with_capacity(specs.len());
        for (label, pid, desc, seed_b) in specs {
            let prof = registered_edit_profile(pid).expect("ZK edit profile must be registered");
            assert!(
                prof.is_compatible_with_camera(&cam3_zk),
                "{label} must share hc_cam_3mp_zk"
            );
            assert!(prof.validate_registered(&desc));

            let mut rng = Shake256Rng::from_seed(
                b"zk-multi-edit-shared-uv",
                &[seed_b; zk::SECRET_SEED_BYTES],
            );
            let (w_pub, proof, _) = prove_edit_compressed_zk_with_rng_and_timings(
                &prof,
                &f,
                &u_v,
                &t_v,
                &cam_blind_seed,
                &cam_pk,
                &cam_sig,
                &desc,
                &mut rng,
                threads,
            )
            .unwrap();
            let bytes = proof.to_bytes(&prof);
            let vk = VerifierKey::new_with_threads(&prof, threads);
            assert!(vk.is_registered());
            assert!(vk.size_bytes() <= DEFAULT_VERIFIER_KEY_BUDGET_BYTES);

            // Both unkeyed and keyed verifiers accept against the single shared CameraSignedMsg.
            assert!(
                verify_edit_compressed_with_timings(
                    &prof, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, threads,
                )
                .0,
                "{label}: unkeyed verifier failed on shared u_v"
            );
            assert!(
                verify_edit_compressed_with_key_timings(
                    &vk, &cam_msg, &cam_pk, &cam_sig, &desc, &w_pub, &bytes, threads,
                )
                .0,
                "{label}: keyed verifier failed on shared u_v"
            );
            bundles.push(EditBundle { label, prof, vk, desc, w_pub, bytes });
        }

        // Crop and redact share identical wire size (291,944 B) yet cannot replay across each other.
        assert_eq!(bundles[0].bytes.len(), bundles[2].bytes.len());

        // Cross-edit replay rejection across all 6 ordered pairs (i != j), both unkeyed and keyed.
        for i in 0..bundles.len() {
            for j in 0..bundles.len() {
                if i == j {
                    continue;
                }
                let src = &bundles[i];
                let dst = &bundles[j];

                // (a) Proof bytes from edit `i` replayed under edit `j`'s profile/desc/output.
                assert!(
                    !verify_edit_compressed_with_timings(
                        &dst.prof,
                        &cam_msg,
                        &cam_pk,
                        &cam_sig,
                        &dst.desc,
                        &dst.w_pub,
                        &src.bytes,
                        threads,
                    )
                    .0,
                    "unkeyed accepted cross-edit replay {} -> {} (proof swap)",
                    src.label,
                    dst.label
                );
                assert!(
                    !verify_edit_compressed_with_key_timings(
                        &dst.vk,
                        &cam_msg,
                        &cam_pk,
                        &cam_sig,
                        &dst.desc,
                        &dst.w_pub,
                        &src.bytes,
                        threads,
                    )
                    .0,
                    "keyed accepted cross-edit replay {} -> {} (proof swap)",
                    src.label,
                    dst.label
                );

                // (b) Entire `(desc, w_pub, bytes)` from edit `i` submitted to edit `j`'s profile/VK.
                assert!(
                    !verify_edit_compressed_with_timings(
                        &dst.prof,
                        &cam_msg,
                        &cam_pk,
                        &cam_sig,
                        &src.desc,
                        &src.w_pub,
                        &src.bytes,
                        threads,
                    )
                    .0,
                    "unkeyed accepted cross-profile replay {} under {}",
                    src.label,
                    dst.label
                );
                assert!(
                    !verify_edit_compressed_with_key_timings(
                        &dst.vk,
                        &cam_msg,
                        &cam_pk,
                        &cam_sig,
                        &src.desc,
                        &src.w_pub,
                        &src.bytes,
                        threads,
                    )
                    .0,
                    "keyed accepted cross-profile replay {} under {}",
                    src.label,
                    dst.label
                );
            }
        }
    }

    #[test]
    fn prove_edit_compressed_completeness_error_returns_err_without_panic() {
        use crate::zk::Shake256Rng;

        let desc = EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 4, y0: 4, cw: 16, ch: 12 };
        let v = sample_image(desc.input_len().unwrap(), 0xEE04_2026);
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x4Du8; mldsa::SEED_BYTES]);

        // 1. Non-ZK terminal norm cap violation returns Err(ProveError::TerminalCompleteness).
        {
            let mut prof =
                EditProfile::insecure_test_edit_profile(&desc, [0x4Eu8; 32], 4, 5, 5, 4, 2);
            prof.schedule.terminal.beta_term_2 = 1;
            prof.edit_digest = EditProfile::compute_digest(
                prof.id,
                prof.edit_kind,
                prof.camera.id,
                &prof.camera.camera_digest,
                &prof.edit_seed,
                prof.params_rem.as_ref(),
                prof.r_plane,
                prof.l_planes,
                &prof.root_cfg,
                &prof.schedule,
            );
            assert!(prof.validate(&desc));
            let f = pack_image(&v, prof.params_v());
            let (u_v, t_v) = greyhound::commit(prof.params_v(), &f);
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);
            let res = prove_edit_compressed(&prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc);
            assert_eq!(res.err(), Some(ProveError::TerminalCompleteness));
        }

        // 2. Non-ZK fold JL bound violation returns Err(ProveError::FoldCompleteness { level: 1 }).
        {
            let mut prof =
                EditProfile::insecure_test_edit_profile(&desc, [0x4Fu8; 32], 4, 5, 5, 4, 2);
            prof.root_cfg.beta_0 = 1;
            prof.edit_digest = EditProfile::compute_digest(
                prof.id,
                prof.edit_kind,
                prof.camera.id,
                &prof.camera.camera_digest,
                &prof.edit_seed,
                prof.params_rem.as_ref(),
                prof.r_plane,
                prof.l_planes,
                &prof.root_cfg,
                &prof.schedule,
            );
            assert!(prof.validate(&desc));
            let f = pack_image(&v, prof.params_v());
            let (u_v, t_v) = greyhound::commit(prof.params_v(), &f);
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);
            let res = prove_edit_compressed(&prof, &f, &u_v, &t_v, &cam_pk, &cam_sig, &desc);
            assert_eq!(res.err(), Some(ProveError::FoldCompleteness { level: 1 }));
        }

        // 3. ZK root norm-slack violation returns Err(ProveError::RootCompleteness).
        {
            let mut prof = EditProfile::insecure_test_crop_zk_profile(
                &desc,
                [0x50u8; 32],
                2,
                2,
                2,
                2,
                [6, 4, 3, 3, 3, 3],
                [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)],
                3,
                3,
            );
            prof.root_cfg.beta_0 = 1;
            prof.edit_digest = EditProfile::compute_digest(
                prof.id,
                prof.edit_kind,
                prof.camera.id,
                &prof.camera.camera_digest,
                &prof.edit_seed,
                prof.params_rem.as_ref(),
                prof.r_plane,
                prof.l_planes,
                &prof.root_cfg,
                &prof.schedule,
            );
            assert!(prof.validate(&desc));
            let f = pack_image(&v, prof.params_v());
            let cam_blind_seed = [0x61u8; zk::SECRET_SEED_BYTES];
            let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
                &prof.camera,
                &f,
                Some(&cam_blind_seed),
                1,
            );
            let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc, u_v.clone());
            let cam_sig = cam_msg.sign_deterministic(&cam_sk);
            let mut rng = Shake256Rng::from_seed(b"test-zk-err", &[0x62u8; zk::SECRET_SEED_BYTES]);
            let res = prove_edit_compressed_zk_with_rng_and_timings(
                &prof,
                &f,
                &u_v,
                &t_v,
                &cam_blind_seed,
                &cam_pk,
                &cam_sig,
                &desc,
                &mut rng,
                1,
            );
            assert_eq!(res.err(), Some(ProveError::RootCompleteness));
        }
    }

    #[test]
    fn zk_hedged_prover_rng_prevents_mask_reuse_across_statements_and_preserves_determinism() {
        use crate::zk::Shake256Rng;

        let desc1 = EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 2, y0: 2, cw: 16, ch: 12 };
        let desc2 = EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 6, y0: 4, cw: 16, ch: 12 };
        let prof = EditProfile::insecure_test_crop_zk_profile(
            &desc1,
            [0x5Au8; 32],
            2,
            2,
            2,
            2,
            [6, 4, 3, 3, 3, 3],
            [(3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2), (3, 2, 2)],
            3,
            3,
        );
        let v = sample_image(desc1.input_len().unwrap(), 0x8ED6_2026);
        let f = pack_image(&v, prof.params_v());
        let cam_blind_seed = [0x71u8; zk::SECRET_SEED_BYTES];
        let (u_v, t_v) = commit_camera_for_profile_with_seed_and_threads(
            &prof.camera,
            &f,
            Some(&cam_blind_seed),
            1,
        );
        let (cam_pk, cam_sk) = mldsa::keypair_from_seed(&[0x72u8; mldsa::SEED_BYTES]);
        let cam_msg = CameraSignedMsg::from_edit_profile(&prof, &desc1, u_v.clone());
        let cam_sig = cam_msg.sign_deterministic(&cam_sk);

        let fixed_seed = [0x88u8; zk::SECRET_SEED_BYTES];
        let mut rng_a = Shake256Rng::from_seed(b"hedged-reuse-test", &fixed_seed);
        let mut rng_a_repeat = rng_a.clone();
        let mut rng_b = rng_a.clone();

        let (w1, pf1, _) = prove_edit_compressed_zk_with_rng_and_timings(
            &prof,
            &f,
            &u_v,
            &t_v,
            &cam_blind_seed,
            &cam_pk,
            &cam_sig,
            &desc1,
            &mut rng_a,
            1,
        )
        .unwrap();
        let (w1_rep, pf1_rep, _) = prove_edit_compressed_zk_with_rng_and_timings(
            &prof,
            &f,
            &u_v,
            &t_v,
            &cam_blind_seed,
            &cam_pk,
            &cam_sig,
            &desc1,
            &mut rng_a_repeat,
            2,
        )
        .unwrap();
        assert_eq!(w1, w1_rep);
        assert_eq!(pf1.to_bytes(&prof), pf1_rep.to_bytes(&prof));

        let (w2, pf2, _) = prove_edit_compressed_zk_with_rng_and_timings(
            &prof,
            &f,
            &u_v,
            &t_v,
            &cam_blind_seed,
            &cam_pk,
            &cam_sig,
            &desc2,
            &mut rng_b,
            1,
        )
        .unwrap();
        let bytes1 = pf1.to_bytes(&prof);
        let bytes2 = pf2.to_bytes(&prof);
        assert!(verify_edit_relation_unauthenticated(
            &prof, &u_v, &cam_pk, &cam_sig, &desc1, &w1, &bytes1
        ));
        assert!(verify_edit_relation_unauthenticated(
            &prof, &u_v, &cam_pk, &cam_sig, &desc2, &w2, &bytes2
        ));
        let z1 = pf1.zk.as_ref().unwrap();
        let z2 = pf2.zk.as_ref().unwrap();
        assert!(
            z1.header.u_alg != z2.header.u_alg,
            "identical caller seed reused across distinct statements must not repeat u_alg"
        );
        assert_ne!(
            z1.header.sc1.mask_sum, z2.header.sc1.mask_sum,
            "identical caller seed reused across distinct statements must not repeat SC1 mask"
        );
    }
}
