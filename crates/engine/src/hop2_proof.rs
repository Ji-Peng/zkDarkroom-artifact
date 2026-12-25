//! Single-hop compressed proofs for Hop 2 coefficient-domain selection edits ([`crate::hop2`])
//! between an input 11-plane commitment `u_{h-1}` and a hidden output 11-plane commitment `u_h`,
//! in both non-zero-knowledge and zero-knowledge modes.
//!
//! For `D_div = 1` selection edits (MCU-aligned crop, MCU-aligned redaction to all-zero blocks,
//! and block/MCU pixelation zeroing AC while preserving DC), all 11 bit-planes obey the same
//! selection matrix `T_sel` plus a plane-10 offset on zeroed positions. Batching the 11 planes
//! with a verifier challenge `eta_plane in F_{q^4}` reduces the statement to:
//! - one single-plane degree-2 `SC1` sum-check on `u_{h-1}` over `ell_in` rounds, and
//! - one compact-plane Stage-1 opening on each of `u_{h-1}` (at `(sigma_in, eta_plane)`) and
//!   `u_h` (at `(rho_w, eta_plane)`).
//!
//! In zero-knowledge mode, `u_alg` commits to `[sc1_mask, norm0_mask, delta_out]` prior to
//! squeezing `(rho_w, eta_plane)`, the prover publishes the one-time-padded claim
//! `S_out_hat = S_out + delta_out`, and the root relation `R_0^ZK` discharges both the `SC1`
//! final claim and the hidden output opening via 8 base-field `ct_rows` before running the
//! engine's standard 6-level ZK folding schedule and amortized terminal.

use crate::bridge::Rq4;
use crate::challenge::{Challenge, CHALLENGE_OP_NORM_MAX};
use crate::compress::{
    absorb_rq_slice_labeled, b_256_rq, build_g_rq4, build_root_witness_crop, center_u8_digits,
    combine_outer_w_evals, commit_i16_256_ntt_par, commit_w_hat_par, decompose_w_evals_balanced,
    mul_by_center_ones, prg_row_sums_par, split_z_vec, squeeze_stage1_challenges_labeled,
    ProveError, BYTE_DIGITS, BYTE_LOG_BASE, DEFAULT_KAPPA_ALG, DEFAULT_KAPPA_DW, ROOT_BLIND_BITS,
};
use crate::decomp;
use crate::e2e;
use crate::fext::Fq4;
use crate::rel::PrgMatrixCache;
use crate::vtime;
use crate::field::{F, P};
use crate::fold::{
    try_prove_folds_derived_with_detailed_timings, try_prove_folds_zk_derived_with_merge,
    try_prove_terminal_derived_with_threads, verify_folds_derived_with_detailed_timings_and_cache,
    verify_folds_zk_derived_with_merge, verify_terminal_derived_with_threads_and_cache,
    FoldProveError, LevelProof, PreAbsorbedRelation, Schedule, TerminalProof, ZkIncomingNormSpec,
    ZkLevelProof, ZkNormMaskOpening, ZkProverMerge, ZkTerminalProof, ZkVerifierMerge,
    MAX_LEVEL_RANK, MAX_WITNESS_LEN,
};
use crate::greyhound;
use crate::hop2::{
    Hop2Desc, Hop2Error, Hop2SelOp, HopCommitProfile, HopCommitment, HOP_COEFF_PLANES,
    HOP_Z_SPLIT_BASE,
};
use crate::profile::MsisInstance;
use crate::profile_builder::msis_instance_passes;
use crate::rangeproof::compact_planes_bout_fq4;
use crate::rel::{
    derive_matrix_seed_256_ntt, derive_matrix_seed_ntt, fq4_limb_weights,
    gadget_weighted_packed_fq4_term, i64_to_f, is_canonical_rq, neg_rq, pack_fq4_scalars,
    packed_fq4_rings, CtRow, LinearRelation, LinearRow, MatrixDomain, PackedFq4GadgetSpec, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    prove_sc1_fq4_tables_ext, sample_fq4_from_rng, verify_masked_sc1_ext, verify_sumcheck_ext,
    MaskedSc1Proof4, NormSegment, NormSegments, SumcheckProof4, Transcript, UniSumMask4,
};
use crate::xof::Shake256;
use crate::zk::{self, Shake256Rng, ZkRng};
use crate::clock::Instant;
use zkd_jpeg_core::Coeffs;

const HOP2_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop2-sel-v1";
const HOP2_ZK_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop2-sel-zk-v1";
const HOP2_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-hop2-sel-hedged-rng-v1";
const HOP2_PROFILE_SEED_DOMAIN: &[u8] = b"zkdrk-hop2-sel-profile-seed-v1";
const HOP2_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop2-sel-profile-digest-v1";
const MAX_TUNED_RANK: usize = 64;
const BYTES_PER_RQ: usize = D * 8;
const BYTES_PER_FQ4: usize = 32;

#[inline]
pub(crate) fn ceil_isqrt_pub(n: u128) -> u128 {
    ceil_isqrt(n)
}

#[inline]
fn ceil_isqrt(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as u128;
    if x == 0 {
        x = 1;
    }
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            break;
        }
        x = nx;
    }
    while x * x < n {
        x += 1;
    }
    while x > 0 && (x - 1) * (x - 1) >= n {
        x -= 1;
    }
    x
}

#[inline]
pub(crate) fn exact_norm_num_vars_pub(num_rings: usize) -> usize {
    exact_norm_num_vars(num_rings)
}

#[inline]
fn exact_norm_num_vars(num_rings: usize) -> usize {
    num_rings
        .checked_mul(D)
        .expect("witness length overflow")
        .max(1)
        .next_power_of_two()
        .trailing_zeros() as usize
}

/// Root configuration for a Hop 2 selection relation opening `u_{h-1}` and `u_h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop2RootConfig {
    pub kappa_din: usize,
    pub kappa_dout: usize,
    pub kappa_alg: usize,
    pub split_base_in: i64,
    pub split_base_out: i64,
    pub beta_0: u64,
    /// Level-0 segment bounds (zero-knowledge mode; zero otherwise), see [`hop2_norm_segments`].
    pub seg_beta: [u64; HOP2_SEGMENTS],
    pub ell_in: usize,
    pub ell_out: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
    pub seed_din: u64,
    pub seed_dout: u64,
    pub seed_din_256: [u8; 32],
    pub seed_din_blind_256: [u8; 32],
    pub seed_dout_256: [u8; 32],
    pub seed_dout_blind_256: [u8; 32],
    pub seed_dalg_256: [u8; 32],
    pub seed_dalg_blind_256: [u8; 32],
}

/// Deterministic ring-element offsets inside the Hop 2 root witness `Y_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop2RootLayout {
    pub in_t_off: usize,
    pub in_t_len: usize,
    pub in_w_off: usize,
    pub in_w_len: usize,
    pub in_z0_off: usize,
    pub in_z1_off: usize,
    pub m_in: usize,
    pub r_in_off: usize,
    pub m_in_blind: usize,
    pub r_vin_off: usize,
    pub m_vin_blind: usize,

    pub out_t_off: usize,
    pub out_t_len: usize,
    pub out_w_off: usize,
    pub out_w_len: usize,
    pub out_z0_off: usize,
    pub out_z1_off: usize,
    pub m_out: usize,
    pub r_out_off: usize,
    pub m_out_blind: usize,
    pub r_vout_off: usize,
    pub m_vout_blind: usize,

    pub m_alg_off: usize,
    pub sc1_mask_scalars: usize,
    pub norm0_mask_scalars: usize,
    pub delta_out_idx: usize,
    pub k_alg: usize,
    pub m_alg_rings: usize,
    pub m_alg_hat_len: usize,
    pub r_alg_off: usize,
    pub m_alg_blind: usize,
    pub x_slack_off: usize,

    pub num_vars: usize,
    pub ell_in: usize,
    pub ell_out: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
}

impl Hop2RootLayout {
    /// Compute the deterministic root witness layout for `(in_commit, out_commit)` and root ranks.
    pub fn compute(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        kappa_din: usize,
        kappa_dout: usize,
        kappa_alg: usize,
    ) -> Option<Self> {
        if in_commit.zk != out_commit.zk {
            return None;
        }
        let zk = in_commit.zk;
        let pi = &in_commit.params;
        let po = &out_commit.params;
        if !pi.m.is_power_of_two()
            || !po.m.is_power_of_two()
            || pi.r == 0
            || po.r == 0
            || pi.kappa == 0
            || pi.kappa > MAX_LEVEL_RANK
            || pi.kappa2 == 0
            || pi.kappa2 > MAX_LEVEL_RANK
            || po.kappa == 0
            || po.kappa > MAX_LEVEL_RANK
            || po.kappa2 == 0
            || po.kappa2 > MAX_LEVEL_RANK
            || kappa_din == 0
            || kappa_din > MAX_LEVEL_RANK
            || kappa_dout == 0
            || kappa_dout > MAX_LEVEL_RANK
            || (zk && (kappa_alg == 0 || kappa_alg > MAX_LEVEL_RANK))
        {
            return None;
        }

        let ell_in = in_commit.ell_plane();
        let ell_out = out_commit.ell_plane();
        let in_t_len = BYTE_DIGITS.checked_mul(pi.kappa)?.checked_mul(pi.r)?;
        let in_w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(pi.r)?;
        let m_in = pi.m;
        let m_in_blind = if zk { zk::cam_blind_cols(pi.kappa2) } else { 0 };
        let m_vin_blind = if zk { zk::crt_blind_cols(kappa_din, ROOT_BLIND_BITS) } else { 0 };

        let out_t_len = BYTE_DIGITS.checked_mul(po.kappa)?.checked_mul(po.r)?;
        let out_w_len = 4usize.checked_mul(BYTE_DIGITS)?.checked_mul(po.r)?;
        let m_out = po.m;
        let m_out_blind = if zk { zk::cam_blind_cols(po.kappa2) } else { 0 };
        let m_vout_blind = if zk { zk::crt_blind_cols(kappa_dout, ROOT_BLIND_BITS) } else { 0 };

        let in_t_off = 0usize;
        let in_w_off = in_t_off.checked_add(in_t_len)?;
        let in_z0_off = in_w_off.checked_add(in_w_len)?;
        let in_z1_off = in_z0_off.checked_add(m_in)?;
        let r_in_off = in_z1_off.checked_add(m_in)?;
        let r_vin_off = r_in_off.checked_add(m_in_blind)?;
        let out_t_off = r_vin_off.checked_add(m_vin_blind)?;

        let out_w_off = out_t_off.checked_add(out_t_len)?;
        let out_z0_off = out_w_off.checked_add(out_w_len)?;
        let out_z1_off = out_z0_off.checked_add(m_out)?;
        let r_out_off = out_z1_off.checked_add(m_out)?;
        let r_vout_off = r_out_off.checked_add(m_out_blind)?;
        let after_out_off = r_vout_off.checked_add(m_vout_blind)?;

        if !zk {
            if after_out_off > MAX_WITNESS_LEN {
                return None;
            }
            return Some(Self {
                in_t_off,
                in_t_len,
                in_w_off,
                in_w_len,
                in_z0_off,
                in_z1_off,
                m_in,
                r_in_off,
                m_in_blind: 0,
                r_vin_off,
                m_vin_blind: 0,
                out_t_off,
                out_t_len,
                out_w_off,
                out_w_len,
                out_z0_off,
                out_z1_off,
                m_out,
                r_out_off,
                m_out_blind: 0,
                r_vout_off,
                m_vout_blind: 0,
                m_alg_off: after_out_off,
                sc1_mask_scalars: 0,
                norm0_mask_scalars: 0,
                delta_out_idx: 0,
                k_alg: 0,
                m_alg_rings: 0,
                m_alg_hat_len: 0,
                r_alg_off: after_out_off,
                m_alg_blind: 0,
                x_slack_off: after_out_off,
                num_vars: after_out_off,
                ell_in,
                ell_out,
                ell_norm_0: 0,
                zk: false,
            });
        }

        let sc1_mask_scalars = 1usize.checked_add(2usize.checked_mul(ell_in)?)?;
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, ROOT_BLIND_BITS);
        let base_n0 = after_out_off.checked_add(m_alg_blind)?.checked_add(HOP2_SEGMENTS)?;

        let mut ell = exact_norm_num_vars(base_n0);
        let (ell_norm_0, norm0_mask_scalars, k_alg, m_alg_rings, m_alg_hat_len, num_vars) = loop {
            if ell >= usize::BITS as usize {
                return None;
            }
            let norm0_scalars = 4usize.checked_add(3usize.checked_mul(ell)?)?;
            let k_alg = sc1_mask_scalars.checked_add(norm0_scalars)?.checked_add(1)?;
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
        };

        let m_alg_off = after_out_off;
        let r_alg_off = m_alg_off.checked_add(m_alg_hat_len)?;
        let x_slack_off = r_alg_off.checked_add(m_alg_blind)?;
        debug_assert_eq!(x_slack_off + HOP2_SEGMENTS, num_vars);

        Some(Self {
            in_t_off,
            in_t_len,
            in_w_off,
            in_w_len,
            in_z0_off,
            in_z1_off,
            m_in,
            r_in_off,
            m_in_blind,
            r_vin_off,
            m_vin_blind,
            out_t_off,
            out_t_len,
            out_w_off,
            out_w_len,
            out_z0_off,
            out_z1_off,
            m_out,
            r_out_off,
            m_out_blind,
            r_vout_off,
            m_vout_blind,
            m_alg_off,
            sc1_mask_scalars,
            norm0_mask_scalars,
            delta_out_idx: sc1_mask_scalars + norm0_mask_scalars,
            k_alg,
            m_alg_rings,
            m_alg_hat_len,
            r_alg_off,
            m_alg_blind,
            x_slack_off,
            num_vars,
            ell_in,
            ell_out,
            ell_norm_0,
            zk: true,
        })
    }

    /// Level-0 norm segments of a zero-knowledge root witness under `seg_beta`.
    pub fn norm_segments(&self, seg_beta: &[u64; HOP2_SEGMENTS]) -> NormSegments {
        hop2_norm_segments(self.out_z0_off, self.out_z1_off, self.r_out_off, self.x_slack_off, seg_beta)
    }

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

pub(crate) fn hop_block_norm_sq_pub(
    params: &greyhound::Params,
    split_base: i64,
    m_hop_blind: usize,
    m_v_blind: usize,
    per_coeff_sq: u128,
) -> u128 {
    hop_block_norm_sq(params, split_base, m_hop_blind, m_v_blind, per_coeff_sq)
}

/// Squared norm bound of one centered base-256 coefficient (seven balanced digits and the top
/// digit) of a root decomposition.
pub(crate) fn root_per_coeff_sq() -> u128 {
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs
}

/// Deterministic zero-abort squared norm bounds of the four contiguous parts of an opening block
/// `[t | w_hat | z_0 | z_1 | r_B | r_D]` of a binary 11-plane hop commitment:
/// `[(t, w_hat), z_0, z_1, (r_B, r_D)]`. Their sum bounds the whole block.
pub(crate) fn hop_block_parts_sq(
    params: &greyhound::Params,
    split_base: i64,
    m_hop_blind: usize,
    m_v_blind: usize,
    per_coeff_sq: u128,
) -> [u128; 4] {
    let t_len = (BYTE_DIGITS * params.kappa * params.r) as u128;
    let t_sq = t_len * (D as u128) * 128 * 128;
    let w_sq = (4 * params.r as u128) * (D as u128) * per_coeff_sq;
    let (z0_sq, z1_sq) = hop_z_parts_sq(params, split_base);
    let half_v = 1u128 << (ROOT_BLIND_BITS - 1);
    let r_hop_sq = (m_hop_blind as u128) * (D as u128) * 4;
    let r_v_sq = (m_v_blind as u128) * (D as u128) * half_v * half_v;
    [t_sq + w_sq, z0_sq, z1_sq, r_hop_sq + r_v_sq]
}

/// Worst-case squared norms `(z_0, z_1)` of the split Stage-1 response `z = z_0 + b z_1` of a
/// binary commitment: `||z|| <= Gamma r sqrt(64 m)` (each of the `r` challenges has operator norm
/// at most `Gamma` and each chunk is a 0/1 vector), `z_0` balanced in `[-b/2, b/2)`, and
/// `||z_1|| <= (||z|| + ||z_0||) / b`.
pub(crate) fn hop_z_parts_sq(params: &greyhound::Params, split_base: i64) -> (u128, u128) {
    let op = CHALLENGE_OP_NORM_MAX as u128;
    let r = params.r as u128;
    let m = params.m as u128;
    let z_unsplit_sq = (op * r) * (op * r) * (m * (D as u128));
    let beta_z_wc = ceil_isqrt(z_unsplit_sq);
    let (lo, hi) = decomp::split_z_low_range(split_base);
    let z0_abs = lo.unsigned_abs().max(hi.unsigned_abs()) as u128;
    let z0_sq = m * (D as u128) * z0_abs * z0_abs;
    let z1_norm = (beta_z_wc + ceil_isqrt(z0_sq)).div_ceil(split_base as u128);
    (z0_sq, z1_norm * z1_norm)
}

/// Two-sided `l2` radius of the inner matrix `A` of a commitment whose Stage-1 response halves
/// lie in Level-0 norm segments of bounds `beta_z0` and `beta_z1`. Two weak openings `(n_1, c_1)`
/// and `(n_2, c_2)` of one inner commitment (from two extraction branches with independent
/// challenge differences) give `A (c_2 n_1 - c_1 n_2) = 0`, where each `n_i` is a difference of two
/// responses (`||n_i|| <= 2 (beta_z0 + b beta_z1)`) and each `c_i` a difference of two challenges
/// (operator norm at most `2 Gamma`): the kernel vector has norm at most
/// `8 Gamma (beta_z0 + b beta_z1)`.
pub fn hop_inner_two_sided_radius(beta_z0: u64, beta_z1: u64, split_base: i64) -> f64 {
    let op = CHALLENGE_OP_NORM_MAX as f64;
    (8.0 * op * (beta_z0 as f64 + (split_base as f64) * (beta_z1 as f64))).ceil()
}

/// Deterministic zero-abort Euclidean norm bound `beta_0` for a binary 11-plane hop block.
fn hop_block_norm_sq(
    params: &greyhound::Params,
    split_base: i64,
    m_hop_blind: usize,
    m_v_blind: usize,
    per_coeff_sq: u128,
) -> u128 {
    hop_block_parts_sq(params, split_base, m_hop_blind, m_v_blind, per_coeff_sq).iter().sum()
}

/// Number of Level-0 norm segments of a zero-knowledge Hop 2 root witness.
pub const HOP2_SEGMENTS: usize = 4;

/// Level-0 norm segments of a zero-knowledge Hop 2 root witness whose output block starts its
/// response halves at `out_z0_off` / `out_z1_off` and its blinding at `r_out_off`, with
/// `HOP2_SEGMENTS` slack rings from `x_slack_off` on: everything before `z_0` of the output
/// opening (the input opening, `t` and `w_hat` of the output), `z_0`, `z_1`, and everything after
/// (output blinding, masks and any further block). The response halves get their own bounds so
/// that the two-sided binding radius of the output commitment's inner matrix depends on them
/// alone ([`hop_inner_two_sided_radius`]).
pub(crate) fn hop2_norm_segments(
    out_z0_off: usize,
    out_z1_off: usize,
    r_out_off: usize,
    x_slack_off: usize,
    seg_beta: &[u64; HOP2_SEGMENTS],
) -> NormSegments {
    let seg = |body_off: usize, end: usize, j: usize| NormSegment {
        body_off,
        body_len: end - body_off,
        slack_idx: x_slack_off + j,
        beta: seg_beta[j],
    };
    NormSegments {
        num_ring_elems: x_slack_off + HOP2_SEGMENTS,
        segs: vec![
            seg(0, out_z0_off, 0),
            seg(out_z0_off, out_z1_off, 1),
            seg(out_z1_off, r_out_off, 2),
            seg(r_out_off, x_slack_off, 3),
        ],
    }
}

/// Segment bounds from the squared bounds of the parts: `head` before the output response,
/// the two response halves, and `tail` after them. Returns `(beta_0, seg_beta)` with `beta_0`
/// the batched bound of the whole witness.
pub(crate) fn hop2_seg_bounds(head_sq: u128, z0_sq: u128, z1_sq: u128, tail_sq: u128) -> (u64, [u64; HOP2_SEGMENTS]) {
    let seg_beta = [head_sq, z0_sq, z1_sq, tail_sq].map(|v| ceil_isqrt(v) as u64);
    let tot: u128 = seg_beta.iter().map(|&b| (b as u128) * (b as u128)).sum();
    (ceil_isqrt(tot) as u64, seg_beta)
}

/// Level-0 bound `beta_0` of a Hop 2 root witness and, in zero-knowledge mode, its segment
/// bounds (see [`hop2_norm_segments`]; zero in non-zero-knowledge mode).
fn hop2_root_beta0(
    in_commit: &HopCommitProfile,
    out_commit: &HopCommitProfile,
    layout: &Hop2RootLayout,
    split_base_in: i64,
    split_base_out: i64,
) -> (u64, [u64; HOP2_SEGMENTS]) {
    let per_coeff_sq = root_per_coeff_sq();
    let in_sq = hop_block_norm_sq(
        &in_commit.params,
        split_base_in,
        layout.m_in_blind,
        layout.m_vin_blind,
        per_coeff_sq,
    );
    let out = hop_block_parts_sq(
        &out_commit.params,
        split_base_out,
        layout.m_out_blind,
        layout.m_vout_blind,
        per_coeff_sq,
    );
    if !layout.zk {
        let total_sq = in_sq + out.iter().sum::<u128>();
        return (ceil_isqrt(total_sq) as u64, [0; HOP2_SEGMENTS]);
    }
    let m_alg_sq = (layout.m_alg_rings as u128) * (D as u128) * per_coeff_sq;
    let half_alg = 1u128 << (ROOT_BLIND_BITS - 1);
    let r_alg_sq = (layout.m_alg_blind as u128) * (D as u128) * half_alg * half_alg;
    hop2_seg_bounds(in_sq + out[0], out[1], out[2], out[3] + m_alg_sq + r_alg_sq)
}

/// Profile for a standalone Hop 2 selection relation between `in_commit` (`u_{h-1}`) and
/// `out_commit` (`u_h`), tuned against the Module-SIS Core-SVP gate (`beta_SVP >= 500`).
#[derive(Clone, Debug)]
pub struct Hop2Profile {
    pub name: String,
    pub in_commit: HopCommitProfile,
    pub out_commit: HopCommitProfile,
    pub edit_seed: [u8; 32],
    pub digest: [u8; 32],
    pub root_cfg: Hop2RootConfig,
    pub layout: Hop2RootLayout,
    pub schedule: Schedule,
}

#[derive(Clone)]
enum Hop2SchedDesign {
    NonZk {
        levels: Vec<(usize, usize, usize, usize, i64)>,
        r_term: usize,
        kappa_term: usize,
    },
    Zk {
        r_sched: [usize; 6],
        ranks: [(usize, usize, usize); 6],
        kappa_term: usize,
        kappa_mu: usize,
    },
}

impl Hop2Profile {
    /// Derive and Module-SIS-gate a Hop 2 profile for `(in_commit, out_commit)`.
    pub fn derive(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
    ) -> Result<Self, Hop2Error> {
        if in_commit.zk != out_commit.zk {
            return Err(Hop2Error::Geometry("input and output commitments must share zk mode"));
        }
        let zk = in_commit.zk;
        let mut sx = Shake256::new();
        sx.absorb(HOP2_PROFILE_SEED_DOMAIN);
        sx.absorb(&in_commit.digest);
        sx.absorb(&out_commit.digest);
        sx.absorb(&[zk as u8]);
        let mut edit_seed = [0u8; 32];
        sx.squeeze(&mut edit_seed);

        let mut kappa_din = DEFAULT_KAPPA_DW;
        let mut kappa_dout = DEFAULT_KAPPA_DW;
        let mut kappa_alg = DEFAULT_KAPPA_ALG;

        let init_layout =
            Hop2RootLayout::compute(in_commit, out_commit, kappa_din, kappa_dout, kappa_alg)
                .ok_or_else(|| Hop2Error::Profile("root layout undefined".into()))?;
        let r1 = ((init_layout.num_vars as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let mut sched_design = if zk {
            Hop2SchedDesign::Zk {
                r_sched: [r1, 13, 8, 6, 5, 4],
                ranks: [(18, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)],
                kappa_term: 26,
                kappa_mu: 17,
            }
        } else {
            let arities = [r1, 11, 7, 5, 3];
            let levels = arities
                .iter()
                .map(|&r| (r, 17, 5, 5, if r >= 7 { 2048 } else { 1024 }))
                .collect();
            Hop2SchedDesign::NonZk { levels, r_term: 5, kappa_term: 12 }
        };

        for _round in 0..2 {
            // 1. Coordinate descent on fold arities.
            let (cfg, lay) = Self::build_root_cfg(
                in_commit,
                out_commit,
                &edit_seed,
                kappa_din,
                kappa_dout,
                kappa_alg,
            )
            .ok_or_else(|| Hop2Error::Profile("root layout undefined".into()))?;
            Self::optimise_arities(&mut sched_design, &edit_seed, &lay, cfg.beta_0)?;

            // 2. Raise any failing root/fold/terminal rank until the MSIS gate passes.
            let mut passed = false;
            for _ in 0..(4 * MAX_TUNED_RANK) {
                let prof = Self::assemble(
                    in_commit,
                    out_commit,
                    edit_seed,
                    kappa_din,
                    kappa_dout,
                    kappa_alg,
                    &sched_design,
                )?;
                let fails: Vec<MsisInstance> =
                    prof.msis_instances().into_iter().filter(|i| !msis_instance_passes(i)).collect();
                if fails.is_empty() {
                    passed = true;
                    break;
                }
                let mut seen = std::collections::HashSet::new();
                for inst in fails {
                    if inst.width <= inst.rank {
                        return Err(Hop2Error::Profile(format!(
                            "{}: width {} <= rank {}",
                            inst.name, inst.width, inst.rank
                        )));
                    }
                    let name = inst.name.as_str();
                    if name.starts_with("in_") || name.starts_with("out_") {
                        return Err(Hop2Error::Profile(format!(
                            "hop commitment matrix {} fails MSIS gate (rank={}, radius={:.0})",
                            inst.name, inst.rank, inst.l2_radius
                        )));
                    }
                    let key =
                        name.split('|').next().unwrap_or(name).trim_end_matches("jl").to_string();
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let bumped = if key == "ed_Din" {
                        bump_rank(&mut kappa_din)
                    } else if key == "ed_Dout" {
                        bump_rank(&mut kappa_dout)
                    } else if key == "ed_Dalg" {
                        bump_rank(&mut kappa_alg)
                    } else if let Some(rest) = key.strip_prefix("fold") {
                        let (lvl_s, which) = rest.split_once('_').unwrap_or(("", ""));
                        let l: usize = lvl_s
                            .parse()
                            .map_err(|_| Hop2Error::Profile(format!("unknown matrix {key}")))?;
                        match &mut sched_design {
                            Hop2SchedDesign::NonZk { levels, .. } if l >= 1 && l <= levels.len() => {
                                let lv = &mut levels[l - 1];
                                match which {
                                    "A" => bump_rank(&mut lv.1),
                                    "B" => bump_rank(&mut lv.2),
                                    "D" => bump_rank(&mut lv.3),
                                    _ => false,
                                }
                            }
                            Hop2SchedDesign::Zk { ranks, .. } if (1..=6).contains(&l) => {
                                let rk = &mut ranks[l - 1];
                                match which {
                                    "A" => bump_rank(&mut rk.0),
                                    "B" => bump_rank(&mut rk.1),
                                    "D" => bump_rank(&mut rk.2),
                                    _ => false,
                                }
                            }
                            _ => false,
                        }
                    } else if key.starts_with("term_A") {
                        match &mut sched_design {
                            Hop2SchedDesign::NonZk { kappa_term, .. }
                            | Hop2SchedDesign::Zk { kappa_term, .. } => bump_rank(kappa_term),
                        }
                    } else if key.starts_with("term_D") {
                        match &mut sched_design {
                            Hop2SchedDesign::Zk { kappa_mu, .. } => bump_rank(kappa_mu),
                            Hop2SchedDesign::NonZk { .. } => false,
                        }
                    } else {
                        false
                    };
                    if !bumped {
                        return Err(Hop2Error::Profile(format!("{key}: rank cap reached")));
                    }
                }
            }
            if !passed {
                return Err(Hop2Error::Profile("rank search did not converge".into()));
            }
        }

        Self::assemble(
            in_commit,
            out_commit,
            edit_seed,
            kappa_din,
            kappa_dout,
            kappa_alg,
            &sched_design,
        )
    }

    fn build_root_cfg(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        edit_seed: &[u8; 32],
        kappa_din: usize,
        kappa_dout: usize,
        kappa_alg: usize,
    ) -> Option<(Hop2RootConfig, Hop2RootLayout)> {
        let layout =
            Hop2RootLayout::compute(in_commit, out_commit, kappa_din, kappa_dout, kappa_alg)?;
        let (beta_0, seg_beta) = hop2_root_beta0(
            in_commit,
            out_commit,
            &layout,
            HOP_Z_SPLIT_BASE,
            HOP_Z_SPLIT_BASE,
        );
        let cfg = Hop2RootConfig {
            kappa_din,
            kappa_dout,
            kappa_alg: if layout.zk { kappa_alg } else { 0 },
            split_base_in: HOP_Z_SPLIT_BASE,
            split_base_out: HOP_Z_SPLIT_BASE,
            beta_0,
            seg_beta,
            ell_in: layout.ell_in,
            ell_out: layout.ell_out,
            ell_norm_0: layout.ell_norm_0,
            zk: layout.zk,
            seed_din: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_Din"),
            seed_dout: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_Dout"),
            seed_din_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_Din"),
            seed_din_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_Din_blind"),
            seed_dout_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_Dout"),
            seed_dout_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_Dout_blind"),
            seed_dalg_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_Dalg"),
            seed_dalg_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_Dalg_blind"),
        };
        Some((cfg, layout))
    }

    fn build_schedule(
        design: &Hop2SchedDesign,
        edit_seed: &[u8; 32],
        n_0: usize,
        beta_0: u64,
    ) -> Option<Schedule> {
        match design {
            Hop2SchedDesign::NonZk { levels, r_term, kappa_term } => {
                Schedule::try_nonzk_from_design(edit_seed, n_0, beta_0, levels, *r_term, *kappa_term)
            }
            Hop2SchedDesign::Zk { r_sched, ranks, kappa_term, kappa_mu } => Schedule::try_zk_6level(
                n_0,
                beta_0,
                edit_seed,
                *r_sched,
                *ranks,
                *kappa_term,
                *kappa_mu,
            ),
        }
    }

    fn optimise_arities(
        design: &mut Hop2SchedDesign,
        edit_seed: &[u8; 32],
        layout: &Hop2RootLayout,
        beta_0: u64,
    ) -> Result<(), Hop2Error> {
        let zk = layout.zk;
        let mut ar: Vec<usize> = match design {
            Hop2SchedDesign::NonZk { levels, .. } => levels.iter().map(|l| l.0).collect(),
            Hop2SchedDesign::Zk { r_sched, .. } => r_sched.to_vec(),
        };
        let template = match Self::build_schedule(design, edit_seed, layout.num_vars, beta_0) {
            Some(t) => t,
            None => {
                let mut found = None;
                for r in 2..=64usize {
                    let mut cand = ar.clone();
                    cand[0] = r;
                    let trial = with_arities(design, &cand);
                    if let Some(t) =
                        Self::build_schedule(&trial, edit_seed, layout.num_vars, beta_0)
                    {
                        found = Some((cand, t));
                        break;
                    }
                }
                let (cand, t) = found
                    .ok_or_else(|| Hop2Error::Profile("no valid fold schedule for any arity".into()))?;
                ar = cand;
                *design = with_arities(design, &ar);
                t
            }
        };

        let eval = |a: &[usize]| -> Option<usize> {
            let shapes: Vec<(usize, Option<i64>)> = a
                .iter()
                .map(|&r| (r, (!zk).then_some(if r >= 7 { 2048 } else { 1024 })))
                .collect();
            let s = template.with_level_shapes(&shapes, layout.num_vars, beta_0)?;
            if zk {
                s.checked_zk_expected_stage2_bytes(layout.num_vars, beta_0, layout.ell_norm_0)
            } else {
                s.checked_expected_stage2_bytes(layout.num_vars, beta_0)
            }
        };

        let mut best = match eval(&ar) {
            Some(b) => b,
            None if crate::fold::jl_tower_enabled() => usize::MAX,
            None => return Err(Hop2Error::Profile("initial schedule stage-2 size invalid".into())),
        };
        for _sweep in 0..4 {
            let mut changed = false;
            for l in 0..ar.len() {
                for r in 2..=64usize {
                    if r == ar[l] {
                        continue;
                    }
                    let mut cand = ar.clone();
                    cand[l] = r;
                    if let Some(bytes) = eval(&cand) {
                        if bytes < best {
                            best = bytes;
                            ar = cand;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if best == usize::MAX {
            return Err(Hop2Error::Profile("no fold schedule within the no-wrap range".into()));
        }
        *design = with_arities(design, &ar);
        Ok(())
    }

    fn assemble(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        edit_seed: [u8; 32],
        kappa_din: usize,
        kappa_dout: usize,
        kappa_alg: usize,
        sched_design: &Hop2SchedDesign,
    ) -> Result<Self, Hop2Error> {
        let (root_cfg, layout) = Self::build_root_cfg(
            in_commit,
            out_commit,
            &edit_seed,
            kappa_din,
            kappa_dout,
            kappa_alg,
        )
        .ok_or_else(|| Hop2Error::Profile("root layout undefined".into()))?;
        let schedule = Self::build_schedule(sched_design, &edit_seed, layout.num_vars, root_cfg.beta_0)
            .ok_or_else(|| Hop2Error::Profile("schedule assembly failed".into()))?;

        let mut dx = Shake256::new();
        dx.absorb(HOP2_PROFILE_DIGEST_DOMAIN);
        dx.absorb(&in_commit.digest);
        dx.absorb(&out_commit.digest);
        dx.absorb(&edit_seed);
        for v in [
            root_cfg.kappa_din,
            root_cfg.kappa_dout,
            root_cfg.kappa_alg,
            root_cfg.split_base_in as usize,
            root_cfg.split_base_out as usize,
            root_cfg.ell_in,
            root_cfg.ell_out,
            root_cfg.ell_norm_0,
            layout.num_vars,
        ] {
            dx.absorb(&(v as u64).to_le_bytes());
        }
        dx.absorb(&root_cfg.beta_0.to_le_bytes());
        if root_cfg.zk {
            for b in root_cfg.seg_beta {
                dx.absorb(&b.to_le_bytes());
            }
        }
        dx.absorb(&[root_cfg.zk as u8]);
        let mut digest = [0u8; 32];
        dx.squeeze(&mut digest);

        let name = format!(
            "hop2_sel_{}x{}_to_{}x{}{}",
            in_commit.width,
            in_commit.height,
            out_commit.width,
            out_commit.height,
            if root_cfg.zk { "_zk" } else { "" }
        );
        Ok(Self {
            name,
            in_commit: in_commit.clone(),
            out_commit: out_commit.clone(),
            edit_seed,
            digest,
            root_cfg,
            layout,
            schedule,
        })
    }

    #[inline]
    pub fn is_zk(&self) -> bool {
        self.root_cfg.zk
    }

    #[inline]
    pub fn beta_0(&self) -> u64 {
        self.root_cfg.beta_0
    }

    /// Compile and validate `desc` against this profile's input/output commitment profiles.
    pub fn operator(&self, desc: &Hop2Desc) -> Result<Hop2SelOp, Hop2Error> {
        Hop2SelOp::new(desc, &self.in_commit, &self.out_commit)
    }

    /// Collect every Module-SIS commitment instance across `u_{h-1}`, `u_h`, Stage-1, folds, and
    /// terminal. Zero-knowledge mode: the input `u_{h-1}` is compared with the exact output of the
    /// previous hop (one-sided inner `A`); the output `u_h` has no exact opening inside this hop
    /// (two-sided inner `A` on the response segments); every outer matrix is two-sided. The
    /// non-zero-knowledge mode (not part of the chain) keeps one-sided inner radii.
    pub fn msis_instances(&self) -> Vec<MsisInstance> {
        let op = CHALLENGE_OP_NORM_MAX as f64;
        let pi = &self.in_commit.params;
        let po = &self.out_commit.params;
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        let mut out = Vec::new();

        if self.is_zk() {
            let w_0 = cfg.beta_0 as f64;
            let root_outer_rad = (2.0 * w_0).ceil();

            let z_in_ext = (1.0 + (cfg.split_base_in as f64).powi(2)).sqrt() * w_0;
            let in_a_rad = (2.0 * z_in_ext + 2.0 * op * ((D * pi.m) as f64).sqrt()).ceil();
            out.push(MsisInstance {
                name: "in_A".into(),
                rank: pi.kappa,
                width: pi.m,
                l2_radius: in_a_rad,
            });
            out.push(MsisInstance {
                name: "in_B|in_B_blind".into(),
                rank: pi.kappa2,
                width: lay.in_t_len + lay.m_in_blind,
                l2_radius: root_outer_rad,
            });

            // Output `u_h`: no exact opening exists inside this hop, so its inner matrix needs the
            // two-sided radius on the response segments.
            out.push(MsisInstance {
                name: "out_A".into(),
                rank: po.kappa,
                width: po.m,
                l2_radius: hop_inner_two_sided_radius(cfg.seg_beta[1], cfg.seg_beta[2], cfg.split_base_out),
            });
            out.push(MsisInstance {
                name: "out_B|out_B_blind".into(),
                rank: po.kappa2,
                width: lay.out_t_len + lay.m_out_blind,
                l2_radius: root_outer_rad,
            });

            out.push(MsisInstance {
                name: "ed_Din|Din_blind".into(),
                rank: cfg.kappa_din,
                width: lay.in_w_len + lay.m_vin_blind,
                l2_radius: root_outer_rad,
            });
            out.push(MsisInstance {
                name: "ed_Dout|Dout_blind".into(),
                rank: cfg.kappa_dout,
                width: lay.out_w_len + lay.m_vout_blind,
                l2_radius: root_outer_rad,
            });
            out.push(MsisInstance {
                name: "ed_Dalg|Dalg_blind".into(),
                rank: cfg.kappa_alg,
                width: lay.m_alg_hat_len + lay.m_alg_blind,
                l2_radius: root_outer_rad,
            });

            let mut n_cur = lay.num_vars;
            let mut beta_cur = cfg.beta_0;
            for (idx, lvl) in self.schedule.levels.iter().enumerate() {
                let l = idx + 1;
                let lcfg = lvl.zk_config.as_ref().expect("ZK fold level config");
                let fl = lvl.zk_layout(n_cur).expect("ZK fold layout");
                let w_prev = beta_cur as f64;
                let b_out = lvl.beta_out as f64;
                let z_ext = match lvl.split_base {
                    Some(bz) => (1.0 + (bz as f64).powi(2)).sqrt() * b_out,
                    None => b_out,
                };
                let a_rad = (8.0 * op * z_ext).max(2.0 * z_ext + 4.0 * op * w_prev).ceil();
                let outer_rad = (2.0 * b_out).ceil();
                out.push(MsisInstance {
                    name: format!("fold{l}_A"),
                    rank: lvl.kappa_a,
                    width: fl.m,
                    l2_radius: a_rad,
                });
                out.push(MsisInstance {
                    name: format!("fold{l}_B|B_blind"),
                    rank: lvl.kappa_b,
                    width: fl.u1_msg_len + fl.r_b_len,
                    l2_radius: outer_rad,
                });
                if lcfg.separate_u_jl {
                    out.push(MsisInstance {
                        name: format!("fold{l}_Bjl|Bjl_blind"),
                        rank: lvl.jl_commit_msis(n_cur).map_or(lvl.kappa_b, |(r, _)| r),
                        width: fl.ujl_msg_len + fl.r_jl_len,
                        l2_radius: lvl.jl_commit_msis(n_cur).map_or(outer_rad, |(_, rad)| rad.ceil()),
                    });
                }
                out.push(MsisInstance {
                    name: format!("fold{l}_D|D_blind"),
                    rank: lvl.kappa_d,
                    width: fl.h_hat_len + fl.r_d_len,
                    l2_radius: outer_rad,
                });
                n_cur = fl.num_vars;
                beta_cur = lvl.beta_out;
            }

            let zt = self.schedule.zk_terminal.as_ref().expect("ZK terminal params");
            let term_lay = zt.checked_layout(n_cur).expect("ZK terminal layout");
            let bounds = zt.checked_bounds(n_cur, beta_cur).expect("ZK terminal bounds");
            let a_term_rad = (8.0 * op * (bounds.b_z_s as f64).hypot(bounds.b_z_rt as f64)).ceil();
            let d_term_rad =
                (8.0 * op * (bounds.b_z_mu as f64).hypot(bounds.b_z_rmu as f64)).ceil();
            out.push(MsisInstance {
                name: "term_A|E".into(),
                rank: zt.kappa_term,
                width: term_lay.m_term + term_lay.m_bt,
                l2_radius: a_term_rad,
            });
            out.push(MsisInstance {
                name: "term_D|ED".into(),
                rank: zt.kappa_mu,
                width: term_lay.mu_hat_len + term_lay.m_bmu,
                l2_radius: d_term_rad,
            });
        } else {
            let s_jl = (128.0f64 / 27.37f64).sqrt();
            let w_0 = s_jl * (cfg.beta_0 as f64);
            let root_outer_rad = (2.0 * w_0).ceil();

            let z_in_ext = (1.0 + (cfg.split_base_in as f64).powi(2)).sqrt() * w_0;
            let in_a_rad = (2.0 * z_in_ext + 2.0 * op * ((D * pi.m) as f64).sqrt()).ceil();
            out.push(MsisInstance {
                name: "in_A".into(),
                rank: pi.kappa,
                width: pi.m,
                l2_radius: in_a_rad,
            });
            out.push(MsisInstance {
                name: "in_B".into(),
                rank: pi.kappa2,
                width: lay.in_t_len,
                l2_radius: root_outer_rad,
            });

            let z_out_ext = (1.0 + (cfg.split_base_out as f64).powi(2)).sqrt() * w_0;
            let out_a_rad = (2.0 * z_out_ext + 2.0 * op * ((D * po.m) as f64).sqrt()).ceil();
            out.push(MsisInstance {
                name: "out_A".into(),
                rank: po.kappa,
                width: po.m,
                l2_radius: out_a_rad,
            });
            out.push(MsisInstance {
                name: "out_B".into(),
                rank: po.kappa2,
                width: lay.out_t_len,
                l2_radius: root_outer_rad,
            });

            out.push(MsisInstance {
                name: "ed_Din".into(),
                rank: cfg.kappa_din,
                width: lay.in_w_len,
                l2_radius: root_outer_rad,
            });
            out.push(MsisInstance {
                name: "ed_Dout".into(),
                rank: cfg.kappa_dout,
                width: lay.out_w_len,
                l2_radius: root_outer_rad,
            });

            let mut n_cur = lay.num_vars;
            let mut beta_cur = cfg.beta_0;
            for (idx, lvl) in self.schedule.levels.iter().enumerate() {
                let l = idx + 1;
                let m = lvl.chunk_width(n_cur);
                let w_prev = s_jl * (beta_cur as f64);
                let w_l = s_jl * (lvl.beta_out as f64);
                let z_ext = match lvl.split_base {
                    Some(bz) => (1.0 + (bz as f64).powi(2)).sqrt() * w_l,
                    None => w_l,
                };
                let a_rad = (8.0 * op * z_ext).max(2.0 * z_ext + 4.0 * op * w_prev).ceil();
                let outer_rad = (2.0 * w_l).ceil();
                let u1_len = lvl.digits * lvl.kappa_a * lvl.r + lvl.digits * 3;
                let h_len = lvl.digits * lvl.h_count();
                out.push(MsisInstance {
                    name: format!("fold{l}_A"),
                    rank: lvl.kappa_a,
                    width: m,
                    l2_radius: a_rad,
                });
                out.push(MsisInstance {
                    name: format!("fold{l}_B"),
                    rank: lvl.kappa_b,
                    width: u1_len,
                    l2_radius: outer_rad,
                });
                out.push(MsisInstance {
                    name: format!("fold{l}_D"),
                    rank: lvl.kappa_d,
                    width: h_len,
                    l2_radius: outer_rad,
                });
                n_cur = lvl.next_witness_len(n_cur);
                beta_cur = lvl.beta_out;
            }

            let term = &self.schedule.terminal;
            let m_term = term.chunk_width(n_cur);
            let a_term_rad = (8.0 * op * (term.beta_term_2 as f64)).ceil();
            out.push(MsisInstance {
                name: "term_A".into(),
                rank: term.kappa_term,
                width: m_term,
                l2_radius: a_term_rad,
            });
        }
        out
    }

    /// Expected serialized proof size breakdown in bytes.
    pub fn expected_proof_size(&self) -> Option<Hop2ProofSize> {
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        if self.is_zk() {
            let u_alg_bytes = cfg.kappa_alg * BYTES_PER_RQ;
            let s_out_bytes = BYTES_PER_FQ4;
            let sc1_bytes = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_in_bytes = cfg.kappa_din * BYTES_PER_RQ;
            let v_out_bytes = cfg.kappa_dout * BYTES_PER_RQ;
            let header_bytes = u_alg_bytes + s_out_bytes + sc1_bytes + v_in_bytes + v_out_bytes;
            let stage2_bytes = self.schedule.checked_zk_expected_stage2_bytes(
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
            )?;
            Some(Hop2ProofSize {
                header_bytes,
                stage2_bytes,
                total_bytes: header_bytes + stage2_bytes,
            })
        } else {
            let s_out_bytes = BYTES_PER_FQ4;
            let sc1_bytes = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_in_bytes = cfg.kappa_din * BYTES_PER_RQ;
            let y_in_bytes = 4 * BYTES_PER_RQ;
            let v_out_bytes = cfg.kappa_dout * BYTES_PER_RQ;
            let y_out_bytes = 4 * BYTES_PER_RQ;
            let header_bytes =
                s_out_bytes + sc1_bytes + v_in_bytes + y_in_bytes + v_out_bytes + y_out_bytes;
            let stage2_bytes =
                self.schedule.checked_expected_stage2_bytes(lay.num_vars, cfg.beta_0)?;
            Some(Hop2ProofSize {
                header_bytes,
                stage2_bytes,
                total_bytes: header_bytes + stage2_bytes,
            })
        }
    }
}

pub(crate) fn bump_rank_pub(v: &mut usize) -> bool {
    bump_rank(v)
}

fn bump_rank(v: &mut usize) -> bool {
    if *v >= MAX_TUNED_RANK.min(MAX_LEVEL_RANK) {
        return false;
    }
    *v += 1;
    true
}

fn with_arities(design: &Hop2SchedDesign, ar: &[usize]) -> Hop2SchedDesign {
    match design {
        Hop2SchedDesign::NonZk { levels, r_term, kappa_term } => Hop2SchedDesign::NonZk {
            levels: levels
                .iter()
                .zip(ar)
                .map(|(&(_, ka, kb, kd, _), &r)| (r, ka, kb, kd, if r >= 7 { 2048 } else { 1024 }))
                .collect(),
            r_term: *r_term,
            kappa_term: *kappa_term,
        },
        Hop2SchedDesign::Zk { ranks, kappa_term, kappa_mu, .. } => {
            let mut r_sched = [0usize; 6];
            r_sched.copy_from_slice(ar);
            Hop2SchedDesign::Zk {
                r_sched,
                ranks: *ranks,
                kappa_term: *kappa_term,
                kappa_mu: *kappa_mu,
            }
        }
    }
}

/// Serialized size breakdown of a standalone Hop 2 selection proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop2ProofSize {
    pub header_bytes: usize,
    pub stage2_bytes: usize,
    pub total_bytes: usize,
}

/// Non-zero-knowledge standalone Hop 2 selection proof.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop2PlainProof {
    pub s_out: Fq4,
    pub sc1: SumcheckProof4,
    pub v_in: Vec<Rq>,
    pub y_in: Rq4,
    pub v_out: Vec<Rq>,
    pub y_out: Rq4,
    pub folds: Vec<LevelProof>,
    pub terminal: TerminalProof,
}

/// Zero-knowledge standalone Hop 2 selection proof.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop2ZkProof {
    pub u_alg: Vec<Rq>,
    pub s_out_hat: Fq4,
    pub sc1: MaskedSc1Proof4,
    pub v_in: Vec<Rq>,
    pub v_out: Vec<Rq>,
    pub folds: Vec<ZkLevelProof>,
    pub terminal: ZkTerminalProof,
}

/// Standalone Hop 2 selection proof (either non-ZK or ZK).
#[derive(Clone, PartialEq, Eq)]
pub enum Hop2Proof {
    Plain(Box<Hop2PlainProof>),
    Zk(Box<Hop2ZkProof>),
}

/// Prover phase timings in seconds.
#[derive(Clone, Debug, Default)]
pub struct Hop2ProveTimings {
    pub out_commit_s: f64,
    pub sc1_s: f64,
    pub stage1_s: f64,
    pub root_s: f64,
    pub folds_s: f64,
    pub terminal_s: f64,
    pub total_s: f64,
}

/// Verifier phase timings in seconds.
#[derive(Clone, Debug, Default)]
pub struct Hop2VerifyTimings {
    pub sc1_s: f64,
    pub eval_q_s: f64,
    pub root_s: f64,
    pub folds_s: f64,
    pub total_s: f64,
}

fn init_transcript(
    profile: &Hop2Profile,
    binding: &[u8; 64],
    op: &Hop2SelOp,
    u_in: &[Rq],
    u_out: &[Rq],
) -> Transcript {
    let mut tr = Transcript::new(if profile.is_zk() {
        HOP2_ZK_TRANSCRIPT_DOMAIN
    } else {
        HOP2_TRANSCRIPT_DOMAIN
    });
    tr.absorb_bytes(b"hop2_binding", binding);
    tr.absorb_bytes(b"hop2_profile_digest", &profile.digest);
    tr.absorb_u64(b"hop2_edit_mode", u64::from(op.edit_mode_tag));
    tr.absorb_u64(b"hop2_has_rem", 0);
    tr.absorb_u64(b"hop2_has_11bit_range", 0);
    tr.absorb_u64(b"hop2_is_zk", u64::from(profile.is_zk()));
    op.absorb(&mut tr);
    tr.absorb_u64(b"ell_in", profile.root_cfg.ell_in as u64);
    tr.absorb_u64(b"ell_out", profile.root_cfg.ell_out as u64);
    absorb_rq_slice_labeled(&mut tr, b"hop2-u-in", u_in);
    absorb_rq_slice_labeled(&mut tr, b"hop2-u-out", u_out);
    tr
}

/// Compute `eta_plane^10` in `F_{q^4}` (the plane-10 offset weight for zero coefficients).
#[inline]
fn eta_pow_10(eta: Fq4) -> Fq4 {
    let e2 = eta.square();
    let e4 = e2.square();
    let e8 = e4.square();
    e8.mul(e2)
}

fn open_hop_w_evals(
    commit_profile: &HopCommitProfile,
    point: &[Fq4],
    eta_plane: Fq4,
    col_masks: &[u64],
    threads: usize,
) -> [Vec<Rq>; 4] {
    let p = &commit_profile.params;
    if e2e::bridge_direct_enabled() {
        e2e::compute_four_chunk_inner_products_col_masks_direct_par(point, col_masks, p.m, p.r, threads)
    } else {
        let (_, bins) = crate::rangeproof::build_compact_planes_eval_vectors_fq4_par(
            point,
            eta_plane,
            p.m,
            commit_profile.r_plane,
            HOP_COEFF_PLANES,
            threads,
        );
        e2e::compute_four_chunk_inner_products_col_masks_par(col_masks, p.m, p.r, &bins, threads)
    }
}

/// Push the common full-ring Stage-1 rows of one binary multi-plane hop commitment block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_hop_block_rows_pub(
    rows: &mut Vec<LinearRow>,
    params: &greyhound::Params,
    r_plane: usize,
    l_planes: usize,
    t_off: usize,
    t_len: usize,
    w_off: usize,
    w_len: usize,
    z0_off: usize,
    z1_off: usize,
    r_hop_off: usize,
    m_hop_blind: usize,
    r_v_off: usize,
    m_v_blind: usize,
    kappa_d: usize,
    split_base: i64,
    seed_b_blind: Option<[u8; 32]>,
    seed_d: u64,
    seed_d_256: [u8; 32],
    seed_d_blind_256: [u8; 32],
    u: &[Rq],
    v: &[Rq],
    y_plain: Option<&Rq4>,
    point: &[Fq4],
    eta_plane: Fq4,
    c: &[Challenge],
    zk: bool,
    threads: usize,
) {
    push_hop_block_rows_planes(
        rows,
        params,
        r_plane,
        l_planes,
        t_off,
        t_len,
        w_off,
        w_len,
        z0_off,
        z1_off,
        r_hop_off,
        m_hop_blind,
        r_v_off,
        m_v_blind,
        kappa_d,
        split_base,
        seed_b_blind,
        seed_d,
        seed_d_256,
        seed_d_blind_256,
        u,
        v,
        y_plain,
        point,
        eta_plane,
        c,
        zk,
        threads,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_hop_block_rows(
    rows: &mut Vec<LinearRow>,
    params: &greyhound::Params,
    r_plane: usize,
    t_off: usize,
    t_len: usize,
    w_off: usize,
    w_len: usize,
    z0_off: usize,
    z1_off: usize,
    r_hop_off: usize,
    m_hop_blind: usize,
    r_v_off: usize,
    m_v_blind: usize,
    kappa_d: usize,
    split_base: i64,
    seed_b_blind: Option<[u8; 32]>,
    seed_d: u64,
    seed_d_256: [u8; 32],
    seed_d_blind_256: [u8; 32],
    u: &[Rq],
    v: &[Rq],
    y_plain: Option<&Rq4>,
    point: &[Fq4],
    eta_plane: Fq4,
    c: &[Challenge],
    zk: bool,
    threads: usize,
) {
    push_hop_block_rows_planes(
        rows,
        params,
        r_plane,
        HOP_COEFF_PLANES,
        t_off,
        t_len,
        w_off,
        w_len,
        z0_off,
        z1_off,
        r_hop_off,
        m_hop_blind,
        r_v_off,
        m_v_blind,
        kappa_d,
        split_base,
        seed_b_blind,
        seed_d,
        seed_d_256,
        seed_d_blind_256,
        u,
        v,
        y_plain,
        point,
        eta_plane,
        c,
        zk,
        threads,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_hop_block_rows_planes(
    rows: &mut Vec<LinearRow>,
    params: &greyhound::Params,
    r_plane: usize,
    l_planes: usize,
    t_off: usize,
    t_len: usize,
    w_off: usize,
    w_len: usize,
    z0_off: usize,
    z1_off: usize,
    r_hop_off: usize,
    m_hop_blind: usize,
    r_v_off: usize,
    m_v_blind: usize,
    kappa_d: usize,
    split_base: i64,
    seed_b_blind: Option<[u8; 32]>,
    seed_d: u64,
    seed_d_256: [u8; 32],
    seed_d_blind_256: [u8; 32],
    u: &[Rq],
    v: &[Rq],
    y_plain: Option<&Rq4>,
    point: &[Fq4],
    eta_plane: Fq4,
    c: &[Challenge],
    zk: bool,
    threads: usize,
) {
    let kappa = params.kappa;
    let kappa2 = params.kappa2;
    let m = params.m;
    let r = params.r;
    let ell_m = m.trailing_zeros() as usize;
    let bz_f = i64_to_f(split_base);
    let b256 = b_256_rq();

    let c_rq: Vec<Rq> = c.iter().map(Challenge::to_rq).collect();
    let mut sum_c = Rq::zero();
    for ci in &c_rq {
        sum_c = sum_c.add(ci);
    }

    // 1. Outer commitment row (kappa2 rows): B * t_c [+ B_blind * r_hop] == u - 128 * B * J.
    let sums_b = prg_row_sums_par(params.seed_b, MatrixDomain::Ntt, kappa2, t_len, threads);
    for a in 0..kappa2 {
        let bias_b = mul_by_center_ones(&sums_b[a]);
        let rhs = u[a].sub(&bias_b);
        let mut terms = vec![RowTerm::PrgMatrixRow {
            seed: params.seed_b,
            domain: MatrixDomain::Ntt,
            row_idx: a,
            offset: t_off,
            len: t_len,
            scale: F::ONE,
        }];
        if zk {
            terms.push(RowTerm::PrgMatrixRow256 {
                seed: seed_b_blind.expect("ZK hop commitment must define seed_b_blind"),
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: r_hop_off,
                len: m_hop_blind,
                scale: F::ONE,
            });
        }
        rows.push(LinearRow::new(terms, rhs));
    }

    // 2. Partial-evaluation commitment row (kappa_d rows): D * w_hat [+ D_blind * r_v] == v.
    for a in 0..kappa_d {
        let terms = if zk {
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: seed_d_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: w_off,
                    len: w_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: seed_d_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: r_v_off,
                    len: m_v_blind,
                    scale: F::ONE,
                },
            ]
        } else {
            vec![RowTerm::PrgMatrixRow {
                seed: seed_d,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: w_off,
                len: w_len,
                scale: F::ONE,
            }]
        };
        rows.push(LinearRow::new(terms, v[a]));
    }

    // 3. Inner commitment fold row (kappa rows, literal {0, 1} bits -> zero input centering):
    //    A * (z0 + b_z * z1) - sum_i c[i] * G(t_c[i, a]) == (sum_i c[i]) * b_256.
    let rhs_a = sum_c.mul(&b256);
    for a in 0..kappa {
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| (t_off + (i * kappa + a) * BYTE_DIGITS, neg_rq(&c_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRowSplit {
                    seed: params.seed_a,
                    domain: MatrixDomain::Ntt,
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
            rhs_a,
        ));
    }

    // 4. Inner evaluation fold row (4 rows, literal {0, 1} bits -> zero RHS bias):
    //    <z0 + b_z * z1, bin[s]> - sum_i c[i] * G(w_hat[s, i]) == 0.
    let g = build_g_rq4(&point[..6]);
    let point_in = point[6..6 + ell_m].to_vec();
    for s in 0..4 {
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| (w_off + (s * r + i) * BYTE_DIGITS, neg_rq(&c_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::TensorEvalFq4Split {
                    g,
                    rho_in: point_in.clone(),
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
            Rq::zero(),
        ));
    }

    // 5. Non-ZK outer combination (4 rows): sum_c (bout[c] * G(w_hat[0..4, c]))_s == y.c[s].
    if let Some(y) = y_plain {
        let bout = compact_planes_bout_fq4(point, eta_plane, m, r_plane, l_planes);
        for s in 0..4 {
            let mut entries = Vec::with_capacity(4 * r);
            for c_idx in 0..r {
                let lw = fq4_limb_weights(bout[c_idx], s as u8);
                for a in 0..4 {
                    if lw[a] != F::ZERO {
                        entries.push((w_off + (a * r + c_idx) * BYTE_DIGITS, lw[a]));
                    }
                }
            }
            rows.push(LinearRow::new(
                vec![RowTerm::GadgetScalarWeighted {
                    log_base: BYTE_LOG_BASE,
                    digits: BYTE_DIGITS,
                    entries,
                }],
                y.c[s],
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_hop2_root_plain(
    profile: &Hop2Profile,
    u_in: &[Rq],
    v_in: &[Rq],
    y_in: &Rq4,
    sigma_in: &[Fq4],
    c_in: &[Challenge],
    u_out: &[Rq],
    v_out: &[Rq],
    y_out: &Rq4,
    rho_w: &[Fq4],
    c_out: &[Challenge],
    eta_plane: Fq4,
    threads: usize,
) -> LinearRelation {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let row_cap =
        (pi.kappa2 + cfg.kappa_din + pi.kappa + 8) + (po.kappa2 + cfg.kappa_dout + po.kappa + 8);
    let mut rows = Vec::with_capacity(row_cap);

    push_hop_block_rows(
        &mut rows,
        pi,
        profile.in_commit.r_plane,
        lay.in_t_off,
        lay.in_t_len,
        lay.in_w_off,
        lay.in_w_len,
        lay.in_z0_off,
        lay.in_z1_off,
        lay.r_in_off,
        0,
        lay.r_vin_off,
        0,
        cfg.kappa_din,
        cfg.split_base_in,
        None,
        cfg.seed_din,
        cfg.seed_din_256,
        cfg.seed_din_blind_256,
        u_in,
        v_in,
        Some(y_in),
        sigma_in,
        eta_plane,
        c_in,
        false,
        threads,
    );
    push_hop_block_rows(
        &mut rows,
        po,
        profile.out_commit.r_plane,
        lay.out_t_off,
        lay.out_t_len,
        lay.out_w_off,
        lay.out_w_len,
        lay.out_z0_off,
        lay.out_z1_off,
        lay.r_out_off,
        0,
        lay.r_vout_off,
        0,
        cfg.kappa_dout,
        cfg.split_base_out,
        None,
        cfg.seed_dout,
        cfg.seed_dout_256,
        cfg.seed_dout_blind_256,
        u_out,
        v_out,
        Some(y_out),
        rho_w,
        eta_plane,
        c_out,
        false,
        threads,
    );

    LinearRelation {
        num_vars: lay.num_vars,
        beta_l2: cfg.beta_0,
        rows,
        ct_rows: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_hop2_root_zk(
    profile: &Hop2Profile,
    u_in: &[Rq],
    v_in: &[Rq],
    sigma_in: &[Fq4],
    q_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_in: &[Challenge],
    u_out: &[Rq],
    v_out: &[Rq],
    rho_w: &[Fq4],
    s_out_hat: Fq4,
    c_out: &[Challenge],
    eta_plane: Fq4,
    u_alg: &[Rq],
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let row_cap = (pi.kappa2 + cfg.kappa_din + pi.kappa + 4)
        + (po.kappa2 + cfg.kappa_dout + po.kappa + 4)
        + cfg.kappa_alg;
    let mut rows = Vec::with_capacity(row_cap);

    push_hop_block_rows(
        &mut rows,
        pi,
        profile.in_commit.r_plane,
        lay.in_t_off,
        lay.in_t_len,
        lay.in_w_off,
        lay.in_w_len,
        lay.in_z0_off,
        lay.in_z1_off,
        lay.r_in_off,
        lay.m_in_blind,
        lay.r_vin_off,
        lay.m_vin_blind,
        cfg.kappa_din,
        cfg.split_base_in,
        profile.in_commit.seed_b_blind,
        cfg.seed_din,
        cfg.seed_din_256,
        cfg.seed_din_blind_256,
        u_in,
        v_in,
        None,
        sigma_in,
        eta_plane,
        c_in,
        true,
        threads,
    );
    push_hop_block_rows(
        &mut rows,
        po,
        profile.out_commit.r_plane,
        lay.out_t_off,
        lay.out_t_len,
        lay.out_w_off,
        lay.out_w_len,
        lay.out_z0_off,
        lay.out_z1_off,
        lay.r_out_off,
        lay.m_out_blind,
        lay.r_vout_off,
        lay.m_vout_blind,
        cfg.kappa_dout,
        cfg.split_base_out,
        profile.out_commit.seed_b_blind,
        cfg.seed_dout,
        cfg.seed_dout_256,
        cfg.seed_dout_blind_256,
        u_out,
        v_out,
        None,
        rho_w,
        eta_plane,
        c_out,
        true,
        threads,
    );

    // Algebraic mask commitment rows (kappa_alg rows): D_alg * m_alg_hat + D_{alg,blind} * r_alg == u_alg.
    for a in 0..cfg.kappa_alg {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_dalg_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: lay.m_alg_off,
                    len: lay.m_alg_hat_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_dalg_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: lay.r_alg_off,
                    len: lay.m_alg_blind,
                    scale: F::ONE,
                },
            ],
            u_alg[a],
        ));
    }

    // Constant-term rows (8 base-field rows = 2 F_{q^4} equations):
    //   0..4: q_val * ct(y_in(w_hat_in)) + 2^{-ell_in} * delta_out + rho_sc1 * g_sc1(sigma_in) == e_final1
    //   4..8: ct(y_out(w_hat_out)) + delta_out == s_out_hat
    let full_alg_spec = lay.full_alg_spec();
    let sc1_weights = UniSumMask4::eval_weights(sigma_in);
    let two_inv = F(P.div_ceil(2));
    let mut sc1_alg_terms: Vec<(usize, Fq4)> = sc1_weights
        .iter()
        .enumerate()
        .map(|(idx, &w)| (idx, rho_sc1.mul(w)))
        .collect();
    sc1_alg_terms.push((lay.delta_out_idx, Fq4::from_base(two_inv.pow(lay.ell_in as u64))));

    let bout_in = compact_planes_bout_fq4(
        sigma_in,
        eta_plane,
        pi.m,
        profile.in_commit.r_plane,
        HOP_COEFF_PLANES,
    );
    let bout_out = compact_planes_bout_fq4(
        rho_w,
        eta_plane,
        po.m,
        profile.out_commit.r_plane,
        HOP_COEFF_PLANES,
    );
    let e_final1_limbs = e_final1.to_base_coeffs();
    let s_out_limbs = s_out_hat.to_base_coeffs();

    let mut ct_rows = Vec::with_capacity(8);
    for s in 0..4 {
        let mut yin_entries = Vec::with_capacity(4 * pi.r);
        for c_idx in 0..pi.r {
            let lam = q_val.mul(bout_in[c_idx]);
            let lw = fq4_limb_weights(lam, s as u8);
            for a in 0..4 {
                if lw[a] != F::ZERO {
                    yin_entries.push((lay.in_w_off + (a * pi.r + c_idx) * BYTE_DIGITS, lw[a]));
                }
            }
        }
        let yin_term = RowTerm::GadgetScalarWeighted {
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            entries: yin_entries,
        };
        let mask_term = gadget_weighted_packed_fq4_term(&full_alg_spec, &sc1_alg_terms, s as u8);
        ct_rows.push(CtRow::new(vec![yin_term, mask_term], e_final1_limbs[s]));
    }

    let out_alg_terms = [(lay.delta_out_idx, Fq4::ONE)];
    for s in 0..4 {
        let mut yout_entries = Vec::with_capacity(4 * po.r);
        for c_idx in 0..po.r {
            let lw = fq4_limb_weights(bout_out[c_idx], s as u8);
            for a in 0..4 {
                if lw[a] != F::ZERO {
                    yout_entries.push((lay.out_w_off + (a * po.r + c_idx) * BYTE_DIGITS, lw[a]));
                }
            }
        }
        let yout_term = RowTerm::GadgetScalarWeighted {
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            entries: yout_entries,
        };
        let pad_term = gadget_weighted_packed_fq4_term(&full_alg_spec, &out_alg_terms, s as u8);
        ct_rows.push(CtRow::new(vec![yout_term, pad_term], s_out_limbs[s]));
    }

    let rel0 = LinearRelation {
        num_vars: lay.num_vars,
        beta_l2: cfg.beta_0,
        rows,
        ct_rows,
    };
    (rel0, lay.incoming_norm0_spec())
}

/// Apply `desc` to `in_coeffs`, commit to the resulting `out_coeffs` under `profile.out_commit`,
/// and prove the standalone Hop 2 selection relation between `u_{h-1}` and `u_h`.
#[allow(clippy::too_many_arguments)]
pub fn prove_hop2<R: ZkRng>(
    profile: &Hop2Profile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop2Desc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    out_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<(Coeffs, HopCommitment, Hop2Proof, Hop2ProveTimings), ProveError> {
    let total_t0 = Instant::now();
    let threads = threads.max(1);
    let sp = vtime::span("edit");
    let out_coeffs = desc.apply(in_coeffs).map_err(|_| ProveError::InvalidInput("edit failed"))?;
    sp.stop();
    let t_oc = Instant::now();
    let sp = vtime::span("out_commit");
    let out_commit = profile
        .out_commit
        .commit(&out_coeffs, out_blind_seed, threads)
        .map_err(|_| ProveError::InvalidInput("output commitment failed"))?;
    sp.stop();
    let out_commit_s = t_oc.elapsed().as_secs_f64();

    let (proof, mut tm) = prove_hop2_with_output(
        profile,
        binding,
        in_commit,
        in_coeffs,
        &out_commit,
        &out_coeffs,
        desc,
        in_blind_seed,
        out_blind_seed,
        rng,
        threads,
    )?;
    tm.out_commit_s = out_commit_s;
    tm.total_s = total_t0.elapsed().as_secs_f64();
    Ok((out_coeffs, out_commit, proof, tm))
}

/// Prove the standalone Hop 2 selection relation for an explicit `(out_commit, out_coeffs)` pair.
///
/// Exposed inside the crate so negative tests can commit to tampered output coefficients and
/// confirm that the verifier rejects the resulting proof.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_hop2_with_output<R: ZkRng>(
    profile: &Hop2Profile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    out_commit: &HopCommitment,
    out_coeffs: &Coeffs,
    desc: &Hop2Desc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    out_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<(Hop2Proof, Hop2ProveTimings), ProveError> {
    let total_t0 = Instant::now();
    let threads = threads.max(1);
    let mut tm = Hop2ProveTimings::default();
    let op = profile
        .operator(desc)
        .map_err(|_| ProveError::InvalidInput("descriptor does not match profile"))?;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    if in_commit.u.len() != pi.kappa2
        || out_commit.u.len() != po.kappa2
        || profile.is_zk() != in_blind_seed.is_some()
        || profile.is_zk() != out_blind_seed.is_some()
    {
        return Err(ProveError::InvalidInput("commitment or blinding seed mismatch"));
    }

    let mut tr = init_transcript(profile, binding, &op, &in_commit.u, &out_commit.u);
    let proof = if let (Some(in_seed), Some(out_seed)) = (in_blind_seed, out_blind_seed) {
        prove_zk(
            profile,
            &op,
            &mut tr,
            in_commit,
            in_coeffs,
            out_commit,
            out_coeffs,
            in_seed,
            out_seed,
            rng,
            threads,
            &mut tm,
        )?
    } else {
        prove_plain(
            profile,
            &op,
            &mut tr,
            in_commit,
            in_coeffs,
            out_commit,
            out_coeffs,
            threads,
            &mut tm,
        )?
    };
    tm.total_s = total_t0.elapsed().as_secs_f64();
    Ok((proof, tm))
}

#[allow(clippy::too_many_arguments)]
fn prove_plain(
    profile: &Hop2Profile,
    op: &Hop2SelOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    out_commit: &HopCommitment,
    out_coeffs: &Coeffs,
    threads: usize,
    tm: &mut Hop2ProveTimings,
) -> Result<Hop2Proof, ProveError> {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;

    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");
    let s_out = op
        .eval_folded_output_par(out_coeffs, &rho_w, eta_plane, threads)
        .map_err(|_| ProveError::InvalidInput("invalid output coefficients"))?;
    tr.absorb_ext(s_out);

    let t0 = Instant::now();
    let q = op.build_q_table(&rho_w, cfg.ell_in);
    let b_fold = op
        .build_folded_input(in_coeffs, eta_plane, cfg.ell_in)
        .map_err(|_| ProveError::InvalidInput("invalid input coefficients"))?;
    let (sc1, sigma_in, _, _) = prove_sc1_fq4_tables_ext(q, b_fold, tr, threads);
    tm.sc1_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let bout_in = compact_planes_bout_fq4(
        &sigma_in,
        eta_plane,
        pi.m,
        profile.in_commit.r_plane,
        HOP_COEFF_PLANES,
    );
    let w_evals_in =
        open_hop_w_evals(&profile.in_commit, &sigma_in, eta_plane, &in_commit.col_masks, threads);
    let y_in = combine_outer_w_evals(&bout_in, &w_evals_in);
    let w_hat_in = decompose_w_evals_balanced(&w_evals_in).ok_or(ProveError::RootCompleteness)?;
    let v_in = commit_w_hat_par(cfg.seed_din, cfg.kappa_din, &w_hat_in, threads);

    let bout_out = compact_planes_bout_fq4(
        &rho_w,
        eta_plane,
        po.m,
        profile.out_commit.r_plane,
        HOP_COEFF_PLANES,
    );
    let w_evals_out =
        open_hop_w_evals(&profile.out_commit, &rho_w, eta_plane, &out_commit.col_masks, threads);
    let y_out = combine_outer_w_evals(&bout_out, &w_evals_out);
    let w_hat_out = decompose_w_evals_balanced(&w_evals_out).ok_or(ProveError::RootCompleteness)?;
    let v_out = commit_w_hat_par(cfg.seed_dout, cfg.kappa_dout, &w_hat_out, threads);

    absorb_rq_slice_labeled(tr, b"hop2-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop2-y-in", &y_in.c);
    absorb_rq_slice_labeled(tr, b"hop2-v-out", &v_out);
    absorb_rq_slice_labeled(tr, b"hop2-y-out", &y_out.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_c_out", po.r);
    let z_in = greyhound::fold_bits_col_masks_par(
        &in_commit.col_masks,
        pi.m,
        pi.r,
        &c_in,
        false,
        false,
        threads,
    );
    let z_out = greyhound::fold_bits_col_masks_par(
        &out_commit.col_masks,
        po.m,
        po.r,
        &c_out,
        false,
        false,
        threads,
    );
    tm.stage1_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let in_part = build_root_witness_crop(&in_commit.t, &w_evals_in, &z_in, cfg.split_base_in)
        .ok_or(ProveError::RootCompleteness)?;
    let out_part = build_root_witness_crop(&out_commit.t, &w_evals_out, &z_out, cfg.split_base_out)
        .ok_or(ProveError::RootCompleteness)?;
    let mut y0 = Vec::with_capacity(profile.layout.num_vars);
    y0.extend_from_slice(&in_part.y0);
    y0.extend_from_slice(&out_part.y0);
    if y0.len() != profile.layout.num_vars {
        return Err(ProveError::InvalidInput("root witness layout mismatch"));
    }

    let rel0 = compile_hop2_root_plain(
        profile,
        &in_commit.u,
        &v_in,
        &y_in,
        &sigma_in,
        &c_in,
        &out_commit.u,
        &v_out,
        &y_out,
        &rho_w,
        &c_out,
        eta_plane,
        threads,
    );
    tm.root_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let (folds, final_rel, final_y, _, term_token) = try_prove_folds_derived_with_detailed_timings(
        &profile.schedule,
        &rel0,
        y0,
        tr,
        PreAbsorbedRelation::new(stmt_digest, 1),
        threads,
    )
    .map_err(|level| ProveError::FoldCompleteness { level })?;
    tm.folds_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let terminal = try_prove_terminal_derived_with_threads(
        &final_rel,
        &final_y,
        &profile.schedule.terminal,
        tr,
        term_token,
        threads,
    )
    .ok_or(ProveError::TerminalCompleteness)?;
    tm.terminal_s = t0.elapsed().as_secs_f64();

    Ok(Hop2Proof::Plain(Box::new(Hop2PlainProof {
        s_out,
        sc1,
        v_in,
        y_in,
        v_out,
        y_out,
        folds,
        terminal,
    })))
}

#[allow(clippy::too_many_arguments)]
fn prove_zk<R: ZkRng>(
    profile: &Hop2Profile,
    op: &Hop2SelOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    out_commit: &HopCommitment,
    out_coeffs: &Coeffs,
    in_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    out_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
    tm: &mut Hop2ProveTimings,
) -> Result<Hop2Proof, ProveError> {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;

    // Hedge prover randomness with the public statement fixed so far.
    let mut stmt0 = [0u8; 64];
    tr.clone_xof().squeeze(&mut stmt0);
    let mut raw = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw);
    let mut hx = Shake256::new();
    hx.absorb(HOP2_HEDGED_RNG_DOMAIN);
    hx.absorb(&raw);
    hx.absorb(&stmt0);
    let mut hedged = [0u8; zk::SECRET_SEED_BYTES];
    hx.squeeze(&mut hedged);
    zk::zeroize_bytes(&mut raw);
    let mut hrng = Shake256Rng::from_seed(HOP2_HEDGED_RNG_DOMAIN, &hedged);
    zk::zeroize_bytes(&mut hedged);
    let rng = &mut hrng;

    let sp = vtime::span("blind_alg");
    let mut r_in = zk::sample_cam_blinding(in_blind_seed, lay.m_in_blind);
    let mut r_out = zk::sample_cam_blinding(out_blind_seed, lay.m_out_blind);

    // Pre-challenge algebraic masks committed in u_alg: [sc1_mask, norm0_mask, delta_out].
    let sc1_mask = UniSumMask4::sample_uniform(rng, lay.ell_in);
    let norm_opening0 = ZkNormMaskOpening::sample_uniform(rng, lay.ell_norm_0);
    let delta_out = sample_fq4_from_rng(rng);
    let mut alg = Vec::with_capacity(lay.m_alg_rings * (D / 4));
    alg.extend_from_slice(&sc1_mask.to_scalars());
    alg.extend_from_slice(&norm_opening0.to_scalars());
    debug_assert_eq!(alg.len(), lay.delta_out_idx);
    alg.push(delta_out);
    debug_assert_eq!(alg.len(), lay.k_alg);
    while alg.len() < lay.m_alg_rings * (D / 4) {
        alg.push(sample_fq4_from_rng(rng));
    }
    let alg_rings = pack_fq4_scalars(&alg);
    let mut m_alg_hat = Vec::with_capacity(lay.m_alg_hat_len);
    for e in &alg_rings {
        m_alg_hat.extend_from_slice(&decomp::dig_balanced(e, BYTE_LOG_BASE, BYTE_DIGITS));
    }
    let mut r_alg = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_alg_blind);
    let mut u_alg = commit_i16_256_ntt_par(&cfg.seed_dalg_256, cfg.kappa_alg, &m_alg_hat, threads);
    let u_alg_blind = commit_i16_256_ntt_par(&cfg.seed_dalg_blind_256, cfg.kappa_alg, &r_alg, threads);
    for (dst, b) in u_alg.iter_mut().zip(u_alg_blind.iter()) {
        *dst = dst.add(b);
    }

    sp.stop();
    absorb_rq_slice_labeled(tr, b"hop2-u-alg", &u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");
    let sp = vtime::span("eval_output");
    let s_out = op
        .eval_folded_output_par(out_coeffs, &rho_w, eta_plane, threads)
        .map_err(|_| ProveError::InvalidInput("invalid output coefficients"))?;
    sp.stop();
    let s_out_hat = s_out.add(delta_out);
    tr.absorb_ext(s_out_hat);

    let t0 = Instant::now();
    let sc1_out = {
        let _sp = vtime::span("sc1");
        let mut src = crate::hop2::SelSc1::new(op, in_coeffs, &rho_w, eta_plane, cfg.ell_in, threads)
            .map_err(|_| ProveError::InvalidInput("invalid input coefficients"))?;
        crate::sumcheck_ext::prove_masked_sc1_source(cfg.ell_in, &mut src, &sc1_mask, delta_out, tr)
    };
    tm.sc1_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("open_in");
    let w_evals_in = open_hop_w_evals(
        &profile.in_commit,
        &sc1_out.sigma,
        eta_plane,
        &in_commit.col_masks,
        threads,
    );
    let w_hat_in = decompose_w_evals_balanced(&w_evals_in).ok_or(ProveError::RootCompleteness)?;
    let mut r_vin = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vin_blind);
    let mut v_in = commit_i16_256_ntt_par(&cfg.seed_din_256, cfg.kappa_din, &w_hat_in, threads);
    let v_in_blind = commit_i16_256_ntt_par(&cfg.seed_din_blind_256, cfg.kappa_din, &r_vin, threads);
    for (dst, b) in v_in.iter_mut().zip(v_in_blind.iter()) {
        *dst = dst.add(b);
    }
    sp.stop();

    let sp = vtime::span("open_out");
    let w_evals_out =
        open_hop_w_evals(&profile.out_commit, &rho_w, eta_plane, &out_commit.col_masks, threads);
    let w_hat_out = decompose_w_evals_balanced(&w_evals_out).ok_or(ProveError::RootCompleteness)?;
    let mut r_vout = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vout_blind);
    let mut v_out = commit_i16_256_ntt_par(&cfg.seed_dout_256, cfg.kappa_dout, &w_hat_out, threads);
    let v_out_blind = commit_i16_256_ntt_par(&cfg.seed_dout_blind_256, cfg.kappa_dout, &r_vout, threads);
    for (dst, b) in v_out.iter_mut().zip(v_out_blind.iter()) {
        *dst = dst.add(b);
    }
    sp.stop();

    absorb_rq_slice_labeled(tr, b"hop2-zk-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop2-zk-v-out", &v_out);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_c_out", po.r);
    let sp = vtime::span("z_fold");
    let z_in = greyhound::fold_bits_col_masks_par(
        &in_commit.col_masks,
        pi.m,
        pi.r,
        &c_in,
        false,
        true,
        threads,
    );
    let z_out = greyhound::fold_bits_col_masks_par(
        &out_commit.col_masks,
        po.m,
        po.r,
        &c_out,
        false,
        true,
        threads,
    );
    sp.stop();
    tm.stage1_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("root_witness");
    let t_in_c = center_u8_digits(&in_commit.t).ok_or(ProveError::RootCompleteness)?;
    let (z_in0, z_in1) = split_z_vec(&z_in, cfg.split_base_in).ok_or(ProveError::RootCompleteness)?;
    let t_out_c = center_u8_digits(&out_commit.t).ok_or(ProveError::RootCompleteness)?;
    let (z_out0, z_out1) =
        split_z_vec(&z_out, cfg.split_base_out).ok_or(ProveError::RootCompleteness)?;

    let mut y0 = Vec::with_capacity(lay.num_vars);
    y0.extend_from_slice(&t_in_c);
    y0.extend_from_slice(&w_hat_in);
    y0.extend_from_slice(&z_in0);
    y0.extend_from_slice(&z_in1);
    y0.extend_from_slice(&r_in);
    y0.extend_from_slice(&r_vin);
    y0.extend_from_slice(&t_out_c);
    y0.extend_from_slice(&w_hat_out);
    y0.extend_from_slice(&z_out0);
    y0.extend_from_slice(&z_out1);
    y0.extend_from_slice(&r_out);
    y0.extend_from_slice(&r_vout);
    y0.extend_from_slice(&m_alg_hat);
    y0.extend_from_slice(&r_alg);
    zk::zeroize_i16_polys(&mut r_in);
    zk::zeroize_i16_polys(&mut r_vin);
    zk::zeroize_i16_polys(&mut r_out);
    zk::zeroize_i16_polys(&mut r_vout);
    zk::zeroize_i16_polys(&mut r_alg);
    if y0.len() != lay.x_slack_off {
        return Err(ProveError::InvalidInput("ZK root witness layout mismatch"));
    }
    let segs = lay.norm_segments(&cfg.seg_beta);
    y0.resize(lay.num_vars, [0i16; D]);
    segs.fill_slacks_i16(&mut y0).ok_or(ProveError::RootCompleteness)?;
    sp.stop();

    let sp = vtime::span("root_rel");
    let (rel0, norm0) = compile_hop2_root_zk(
        profile,
        &in_commit.u,
        &v_in,
        &sc1_out.sigma,
        sc1_out.q_t_eval,
        sc1_out.rho,
        sc1_out.e_final,
        &c_in,
        &out_commit.u,
        &v_out,
        &rho_w,
        s_out_hat,
        &c_out,
        eta_plane,
        &u_alg,
        threads,
    );
    sp.stop();
    tm.root_s = t0.elapsed().as_secs_f64();

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    // Level 0 proves the segment bounds instead of one bound.
    let apply = |r: &LinearRelation, y: &[[i16; D]], _: &mut Transcript| Some((r.clone(), y.to_vec(), segs.clone()));
    let merge = ZkProverMerge { after_level: 0, apply: &apply };
    let mut stage2 = try_prove_folds_zk_derived_with_merge(
        &profile.schedule,
        &rel0,
        y0,
        &norm0,
        norm_opening0,
        tr,
        rng,
        PreAbsorbedRelation::new(stmt_digest, 1),
        threads,
        &merge,
    )
    .map_err(|e| match e {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    stage2.final_y.zeroize();
    tm.folds_s = stage2.per_level_s.iter().sum();
    tm.terminal_s = stage2.terminal_s;

    Ok(Hop2Proof::Zk(Box::new(Hop2ZkProof {
        u_alg,
        s_out_hat,
        sc1: sc1_out.proof,
        v_in,
        v_out,
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    })))
}

/// Verify a standalone Hop 2 selection proof between `u_in` (`u_{h-1}`) and `u_out` (`u_h`).
pub fn verify_hop2(
    profile: &Hop2Profile,
    binding: &[u8; 64],
    u_in: &[Rq],
    u_out: &[Rq],
    desc: &Hop2Desc,
    proof: &Hop2Proof,
    threads: usize,
) -> (bool, Hop2VerifyTimings) {
    verify_hop2_with_cache(profile, binding, u_in, u_out, desc, proof, threads, None)
}

/// [`verify_hop2`] reading public matrices from `cache` where present.
pub fn verify_hop2_with_cache(
    profile: &Hop2Profile,
    binding: &[u8; 64],
    u_in: &[Rq],
    u_out: &[Rq],
    desc: &Hop2Desc,
    proof: &Hop2Proof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> (bool, Hop2VerifyTimings) {
    let total_t0 = Instant::now();
    let threads = threads.max(1);
    let mut tm = Hop2VerifyTimings::default();
    let sp = vtime::span("op");
    let Ok(op) = profile.operator(desc) else {
        return (false, tm);
    };
    sp.stop();
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    if u_in.len() != pi.kappa2
        || u_out.len() != po.kappa2
        || !u_in.iter().chain(u_out).all(is_canonical_rq)
    {
        return (false, tm);
    }

    let mut tr = init_transcript(profile, binding, &op, u_in, u_out);
    let ok = match (profile.is_zk(), proof) {
        (false, Hop2Proof::Plain(p)) => {
            verify_plain(profile, &op, &mut tr, u_in, u_out, p, threads, &mut tm)
        }
        (true, Hop2Proof::Zk(p)) => {
            verify_zk(profile, &op, &mut tr, u_in, u_out, p, threads, cache, &mut tm)
        }
        _ => false,
    };
    tm.total_s = total_t0.elapsed().as_secs_f64();
    (ok, tm)
}

#[allow(clippy::too_many_arguments)]
fn verify_plain(
    profile: &Hop2Profile,
    op: &Hop2SelOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    u_out: &[Rq],
    proof: &Hop2PlainProof,
    threads: usize,
    tm: &mut Hop2VerifyTimings,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    if proof.folds.len() != profile.schedule.levels.len()
        || !proof.s_out.is_canonical()
        || proof.v_in.len() != cfg.kappa_din
        || proof.v_out.len() != cfg.kappa_dout
        || !proof.v_in.iter().chain(&proof.v_out).all(is_canonical_rq)
        || !proof.y_in.is_canonical()
        || !proof.y_out.is_canonical()
    {
        return false;
    }

    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");
    tr.absorb_ext(proof.s_out);

    let t0 = Instant::now();
    let Some((e_final1, sigma_in)) = verify_sumcheck_ext(&proof.sc1, cfg.ell_in, tr) else {
        return false;
    };
    tm.sc1_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let (q_val, z_zero) = op.eval_q_and_zero(&rho_w, &sigma_in);
    tm.eval_q_s = t0.elapsed().as_secs_f64();

    let required = proof.s_out.sub(eta_pow_10(eta_plane).mul(z_zero));
    if proof.sc1.claim != required
        || proof.y_out.ct() != proof.s_out
        || q_val.mul(proof.y_in.ct()) != e_final1
    {
        return false;
    }

    let t0 = Instant::now();
    absorb_rq_slice_labeled(tr, b"hop2-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop2-y-in", &proof.y_in.c);
    absorb_rq_slice_labeled(tr, b"hop2-v-out", &proof.v_out);
    absorb_rq_slice_labeled(tr, b"hop2-y-out", &proof.y_out.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_c_out", po.r);

    let rel0 = compile_hop2_root_plain(
        profile,
        u_in,
        &proof.v_in,
        &proof.y_in,
        &sigma_in,
        &c_in,
        u_out,
        &proof.v_out,
        &proof.y_out,
        &rho_w,
        &c_out,
        eta_plane,
        threads,
    );
    tm.root_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let Some((final_rel, _, term_token)) = verify_folds_derived_with_detailed_timings_and_cache(
        &profile.schedule,
        &rel0,
        &proof.folds,
        tr,
        PreAbsorbedRelation::new(stmt_digest, 1),
        None,
        threads,
    ) else {
        return false;
    };
    let ok = verify_terminal_derived_with_threads_and_cache(
        &final_rel,
        &profile.schedule.terminal,
        &proof.terminal,
        tr,
        term_token,
        None,
        threads,
    );
    tm.folds_s = t0.elapsed().as_secs_f64();
    ok
}

#[allow(clippy::too_many_arguments)]
fn verify_zk(
    profile: &Hop2Profile,
    op: &Hop2SelOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    u_out: &[Rq],
    proof: &Hop2ZkProof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
    tm: &mut Hop2VerifyTimings,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    if proof.folds.len() != profile.schedule.levels.len()
        || !proof.s_out_hat.is_canonical()
        || proof.u_alg.len() != cfg.kappa_alg
        || proof.v_in.len() != cfg.kappa_din
        || proof.v_out.len() != cfg.kappa_dout
        || !proof.u_alg.iter().chain(&proof.v_in).chain(&proof.v_out).all(is_canonical_rq)
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop2-u-alg", &proof.u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");
    tr.absorb_ext(proof.s_out_hat);

    let t0 = Instant::now();
    let sp = vtime::span("eval_zero");
    let z_zero = op.eval_zero(&rho_w);
    sp.stop();
    let required = proof.s_out_hat.sub(eta_pow_10(eta_plane).mul(z_zero));
    let Some(sc1_claim) = verify_masked_sc1_ext(&proof.sc1, cfg.ell_in, required, tr) else {
        return false;
    };
    tm.sc1_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("eval_q");
    let (q_val, _) = op.eval_q_and_zero(&rho_w, &sc1_claim.sigma);
    sp.stop();
    tm.eval_q_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("root");
    absorb_rq_slice_labeled(tr, b"hop2-zk-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop2-zk-v-out", &proof.v_out);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_c_out", po.r);

    let (rel0, norm0) = compile_hop2_root_zk(
        profile,
        u_in,
        &proof.v_in,
        &sc1_claim.sigma,
        q_val,
        sc1_claim.rho,
        sc1_claim.e_final,
        &c_in,
        u_out,
        &proof.v_out,
        &rho_w,
        proof.s_out_hat,
        &c_out,
        eta_plane,
        &proof.u_alg,
        threads,
    );
    sp.stop();
    tm.root_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let segs = profile.layout.norm_segments(&cfg.seg_beta);
    let apply = |r: &LinearRelation, _: &mut Transcript| Some((r.clone(), segs.clone()));
    let merge = ZkVerifierMerge { after_level: 0, apply: &apply };
    let ok = verify_folds_zk_derived_with_merge(
        &profile.schedule,
        &rel0,
        &norm0,
        &proof.folds,
        &proof.terminal,
        tr,
        PreAbsorbedRelation::new(stmt_digest, 1),
        cache,
        threads,
        &merge,
    )
    .is_some();
    tm.folds_s = t0.elapsed().as_secs_f64();
    ok
}

#[cfg(test)]
#[path = "hop2_tests.rs"]
mod tests;
