//! Single non-terminal linear-only recursive folding step over `R_q = Z_q[X]/(X^64 + 1)`.
//!
//! Reduces an incoming linear-and-norm relation `R_in` on `N_in` signed `i16` ring elements
//! (`||y||_2 <= beta_in`, `K_in` ring rows, optional constant-term rows) to a smaller outgoing
//! linear-and-norm relation `R_out` on `N_out = z_parts * m + digits * kappa_a * r + digits * r*(r+1)/2`
//! ring elements (`m = ceil(N_in / r)`, `z_parts in {1, 2}`):
//!
//! 1. Zero-pad `y` to `r * m` ring elements and partition into `r` chunks `s_0, ..., s_{r-1} in R_q^m`.
//! 2. Compute inner commitments `t_i = A * s_i in R_q^{kappa_a}`, balanced-decompose into `t_hat`
//!    (`digits` digits in base `2^{digit_log_base}`), outer-commit `u1 = B * t_hat in R_q^{kappa_b}`,
//!    and absorb `u1` into the transcript.
//! 3. Squeeze two independent 32-byte JL seeds, search `u8` nonces `nonces = [n0, n1]` until both
//!    projections `p_jl[0], p_jl[1]` satisfy `||p||_2^2 <= 128 * beta_in^2`, and absorb
//!    `(nonces, p_jl)`.
//! 4. Squeeze three independent sets of base-field lift weights `omegas[0..3][0..2]` (plus
//!    weights for any incoming constant-term rows), stream the three conjugated lift vectors
//!    `lifts_phi[0..3]`, form `b_lifts[k] = <lifts_phi[k], y> in R_q`, verify each constant term,
//!    and absorb all three full polynomials `b_lifts[0..3]`.
//! 5. Squeeze full-ring aggregation challenges `alpha[0..K_in + 3]` and combine all incoming
//!    ring rows and the three lifts into one aggregated vector `phi` (zero on `[N_in, r*m)`)
//!    with target `b_agg`.
//! 6. Compute symmetric cross-terms `h_{ii} = <phi_i, s_i>` and
//!    `h_{ij} = <phi_i, s_j> + <phi_j, s_i>` (`0 <= i < j < r`), balanced-decompose into `h_hat`,
//!    outer-commit `u2 = D * h_hat in R_q^{kappa_d}`, and absorb `u2`.
//! 7. Draw `r` folding challenges `c_0, ..., c_{r-1}`, fold `z = sum_i c_i * s_i` over `Z`,
//!    optionally split `z = z0 + split_base * z1`, and output `(proof, R_out, y_next)` where
//!    `R_out` is derived solely from public inputs and `proof`.

use crate::challenge::{CHALLENGE_L1_MAX, CHALLENGE_OP_NORM_MAX};
use crate::codec;
use crate::decomp::{self, INTERNAL_DIGITS, INTERNAL_LOG_BASE};
use crate::fext::Fq4;
use crate::field::{F, P};
use crate::greyhound::Challenge;
use crate::jl::{self, BimodalJlParams, JL_LIFTS, JL_MAPS, JL_ROWS, JL_ZK_RINGS, JL_ZK_ROWS};
use crate::mac16::{forward_i16_slice_par, forward_rq_slice_par, RqNtt, RqNttAcc};
use crate::prg::Aes128Key;
use crate::rel::{
    self, ceil_isqrt, derive_matrix_seed_256_ntt, derive_matrix_seed_ntt, i64_to_f,
    is_canonical_rq, neg_rq, packed_fq4_rings, pair_index, rq_one, CtRow, LinearRelation,
    LinearRow, MatrixDomain, PackedFq4GadgetSpec, PrgMatrixCache, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    self, CubicUniSumMask4, ExactNormSumcheckProof, ExactNormVerifierClaim, ExactNormZkFinalClaim,
    ExactNormZkProof, NormSegments, QuadSchnorrLinearClaim4, QuadSchnorrMask4, QuadSchnorrProof4,
    Transcript,
};
use crate::xof::Shake256;
use crate::zk::{self, ZkRng};
use core::fmt;
use std::thread;
use crate::clock::Instant;

/// Operations required of a folding challenge element in `Z[X]/(X^64 + 1)`.
pub trait FoldChallenge: Copy {
    /// Embed the challenge into `R_q`.
    fn to_rq(&self) -> Rq;
    /// Negacyclic multiply-accumulate `acc += self * x` in `R_q`.
    fn mac_rq_into(&self, x: &Rq, acc: &mut [F; D]);
    /// Negacyclic multiply-accumulate `acc += self * s` over signed integers in `Z[X]/(X^64 + 1)`.
    fn mac_signed_i16_into(&self, s: &[i16; D], acc: &mut [i64; D]);
    /// Canonical byte serialization fed back into the Fiat--Shamir transcript after sampling.
    fn to_transcript_bytes(&self) -> [u8; D];
    /// Raw signed `{-2, -1, 0, 1, 2}` coefficients when this challenge belongs to the standard
    /// small-coefficient family, enabling SIMD integer folding.
    #[inline]
    fn as_small_coeffs(&self) -> Option<&[i8; D]> {
        None
    }
}

impl FoldChallenge for Challenge {
    #[inline]
    fn to_rq(&self) -> Rq {
        Challenge::to_rq(self)
    }

    #[inline]
    fn mac_rq_into(&self, x: &Rq, acc: &mut [F; D]) {
        Challenge::mac_rq_into(self, x, acc);
    }

    #[inline]
    fn mac_signed_i16_into(&self, s: &[i16; D], acc: &mut [i64; D]) {
        Challenge::mac_signed_i16_into(self, s, acc);
    }

    #[inline]
    fn to_transcript_bytes(&self) -> [u8; D] {
        let mut out = [0u8; D];
        for k in 0..D {
            out[k] = self.0[k] as u8;
        }
        out
    }

    #[inline]
    fn as_small_coeffs(&self) -> Option<&[i8; D]> {
        Some(&self.0)
    }
}

thread_local! {
    static SHARED_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Prover and verifier implementation switch (default on, outputs identical either way):
/// aggregate the rank-one rows of a shared-matrix root level through weighted row sums of the
/// shared matrices (on) or entry by entry with the materialised challenges (off).
pub fn set_shared_rows(on: bool) {
    SHARED_ROWS.with(|f| f.set(on));
}

fn shared_rows_enabled() -> bool {
    SHARED_ROWS.with(|f| f.get())
}

thread_local! {
    static VERIFIER_NTT_AGG: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Verifier implementation switch (default on, outputs identical either way): keep the
/// aggregated row of a block-reused level in evaluation form and fold it there (on), or
/// transform every column back and fold in coefficient form (off).
pub fn set_verifier_ntt_agg(on: bool) {
    VERIFIER_NTT_AGG.with(|f| f.set(on));
}

fn verifier_ntt_agg_enabled() -> bool {
    VERIFIER_NTT_AGG.with(|f| f.get())
}

/// Work on the root level (block-reused Level 0) of the next fold verifier on this thread.
enum Level0Job {
    /// Fold root columns `[part N / parts, (part + 1) N / parts)` into a partial `phi_c`, keep it
    /// and stop.
    Window { part: usize, parts: usize, out: Option<Vec<Rq>> },
    /// Use this `phi_c` (the sum of all window parts) instead of aggregating.
    Inject(Vec<Rq>),
}

thread_local! {
    static LEVEL0_JOB: std::cell::RefCell<Option<Level0Job>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` with the root level of the next fold verifier on this thread computing only window
/// `part` of `parts` of its folded aggregate `phi_c` (`phi_c = sum_i c_i phi_i`, the sum over all
/// parts); returns that partial `phi_c` (the verification itself stops there).
pub fn level0_window<T>(part: usize, parts: usize, f: impl FnOnce() -> T) -> Option<Vec<Rq>> {
    if parts == 0 || part >= parts {
        return None;
    }
    LEVEL0_JOB.with(|j| *j.borrow_mut() = Some(Level0Job::Window { part, parts, out: None }));
    let _ = f();
    match LEVEL0_JOB.with(|j| j.borrow_mut().take()) {
        Some(Level0Job::Window { out, .. }) => out,
        _ => None,
    }
}

/// Run `f` with the root level of the next fold verifier on this thread taking `phi_c` (the sum
/// of all [`level0_window`] parts) instead of aggregating; same decision as without it.
pub fn with_level0_phi_c<T>(phi_c: Vec<Rq>, f: impl FnOnce() -> T) -> T {
    LEVEL0_JOB.with(|j| *j.borrow_mut() = Some(Level0Job::Inject(phi_c)));
    let out = f();
    LEVEL0_JOB.with(|j| j.borrow_mut().take());
    out
}

/// Default challenge sampler backed by `challenge::Challenge::sample_lane_from_xof`.
pub fn default_challenge_sampler(tr: &mut Transcript) -> Challenge {
    tr.absorb_bytes(b"fold-challenge", b"draw");
    let mut xof = tr.clone_xof();
    let c = Challenge::sample_lane_from_xof(&mut xof);
    tr.absorb_raw(&c.to_transcript_bytes());
    c
}

thread_local! {
    static RING_JL_FIRST_FOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static JL_TOWER: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Profile switch (default on): ZK levels built on this thread afterwards use the block-reused
/// committed projection on their first two folds (`level <= 2`); off selects the public masked
/// projection on every fold.
/// Prover and verifier must derive their profiles under the same setting; the level header
/// binds it into the transcript.
pub fn set_jl_tower(on: bool) {
    JL_TOWER.with(|f| f.set(on));
}

#[cfg(test)]
thread_local! {
    /// Test hook: `(block, force_ct)` adds 1 to the first projection coordinate of `block`
    /// before it is committed; with `force_ct` the prover also sets every lift's constant term
    /// to the value the verifier expects.
    static TOWER_TAMPER: std::cell::Cell<Option<(usize, bool)>> = const { std::cell::Cell::new(None) };
}

/// Profile switches of this thread as one byte (block-reused projection, ring JL, shared
/// matrices), for caches of derived profiles.
pub fn projection_mode() -> u8 {
    u8::from(jl_tower_enabled())
        | (u8::from(RING_JL_FIRST_FOLD.with(|f| f.get())) << 1)
        | (u8::from(crate::rel::shared_matrices_enabled()) << 2)
}

/// Current setting of [`set_jl_tower`] on this thread.
pub fn jl_tower_enabled() -> bool {
    JL_TOWER.with(|f| f.get())
}

/// Profile switch: ZK levels built on this thread afterwards use the ring-negacyclic JL
/// projection on their first fold (`level == 1`). Prover and verifier must derive their profiles
/// under the same setting; the level header binds it into the transcript.
pub fn set_ring_jl_first_fold(on: bool) {
    RING_JL_FIRST_FOLD.with(|f| f.set(on));
}

impl ZkLevelConfig {
    /// Bimodal JL parameters for incoming norm `beta` (ring threshold when `jl_ring`).
    pub fn jl_params(&self, beta: u64) -> Option<BimodalJlParams> {
        let factor = if self.jl_ring { jl::JL_RING_B_PI_SQ_FACTOR } else { jl::JL_B_PI_SQ_FACTOR };
        BimodalJlParams::try_new_with_factor(beta, self.jl_gamma_num, self.jl_gamma_den, factor)
    }
}

/// Zero-knowledge configuration attached to a [`LevelParams`] when `zk == true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkLevelConfig {
    /// 1-based folding level index (`1..=6` for non-terminal HVZK folds).
    pub level: u8,
    /// Vandermonde-CRT blinding radix `ell_b` for `D_{ell_b} = [-2^(ell_b-1), 2^(ell_b-1) - 1]^64`.
    /// Must satisfy `2 <= ell_b <= 16` for `i16` witness levels (`output_i32 == false`) and
    /// `2 <= ell_b <= 30` for unsplit `i32` output (`output_i32 == true`).
    pub blind_bits: u32,
    /// When `true`, commits `(y_jl_hat || b_hat || sign_mask_hat)` in a separate blinded
    /// commitment `u_JL` of rank `kappa_b`. When `false` (default on levels 1..6), merges them
    /// into `u_1` (precomputing the fixed prefix of `u_1` outside the `Rej_0` retry loop).
    pub separate_u_jl: bool,
    /// When `true` (levels 1..5), commits next-level `SC_norm` + `Y`-Schnorr masks inside `u_1`.
    /// When `false` (level 6 or standalone terminal-less fold), omits `m_norm_hat` from `u_1`.
    pub has_next_norm_mask: bool,
    /// Optional explicit hypercube dimension `ell_norm` for the next level's `SC_norm`
    /// (`None` selects the minimal fixed point covering the outgoing witness).
    pub next_norm_num_vars: Option<usize>,
    /// When `true` (level 6), requires `split_base == None` and emits the outgoing witness
    /// unsplit as `Vec<[i32; D]>`.
    pub output_i32: bool,
    /// Numerator of bimodal `Rej_0` JL parameter `gamma_JL = jl_gamma_num / jl_gamma_den`.
    pub jl_gamma_num: u64,
    /// Denominator of bimodal `Rej_0` JL parameter `gamma_JL = jl_gamma_num / jl_gamma_den`.
    pub jl_gamma_den: u64,
    /// Maximum local `Rej_0` attempts before returning `None`.
    pub jl_max_tries: usize,
    /// Ring-negacyclic JL projection (16 ternary polynomials per witness ring) in place of the
    /// two dense 256-row maps; only on the first fold, behind [`set_ring_jl_first_fold`].
    pub jl_ring: bool,
    /// Block-reused committed projection (digit planes of `(I (x) J) Y` committed in `u_JL`,
    /// certified by the next level's segmented norm) in place of the public masked projection;
    /// first two folds, behind [`set_jl_tower`]. Implies `separate_u_jl`.
    pub jl_tower: bool,
    /// Rank-one aggregation challenges ([`crate::shared_agg`]) on the root level when the
    /// root objects read shared public matrices; behind [`crate::rel::set_shared_matrices`].
    pub shared_agg: bool,
    /// 256-bit SHAKE256 PRG seed for inner commitment matrix `A`.
    pub seed_a_256: [u8; 32],
    /// 256-bit SHAKE256 PRG seed for outer commitment matrix `B`.
    pub seed_b_256: [u8; 32],
    /// 256-bit SHAKE256 PRG seed for `u_1` blinding matrix `B_blind`.
    pub seed_b_blind_256: [u8; 32],
    /// 256-bit SHAKE256 PRG seed for separate JL commitment matrix `B_JL` (`Some` iff `separate_u_jl`).
    pub seed_b_jl_256: Option<[u8; 32]>,
    /// 256-bit SHAKE256 PRG seed for separate JL blinding matrix `B_{JL,blind}` (`Some` iff `separate_u_jl`).
    pub seed_b_jl_blind_256: Option<[u8; 32]>,
    /// 256-bit SHAKE256 PRG seed for outer cross-term matrix `D`.
    pub seed_d_256: [u8; 32],
    /// 256-bit SHAKE256 PRG seed for `u_2` blinding matrix `D_blind`.
    pub seed_d_blind_256: [u8; 32],
}

/// Deterministic witness block offsets for one HVZK folding level's outgoing witness `Y_l`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkFoldLayout {
    pub m: usize,
    pub z_parts: usize,
    pub z0_off: usize,
    pub z1_off: Option<usize>,
    pub u1_msg_off: usize,
    pub u1_msg_len: usize,
    pub t_off: usize,
    pub t_hat_len: usize,
    pub g_lift_off: usize,
    pub g_lift_hat_len: usize,
    pub m_norm_off: Option<usize>,
    pub m_norm_rings: usize,
    pub m_norm_hat_len: usize,
    pub next_norm_num_vars: Option<usize>,
    pub ujl_msg_off: Option<usize>,
    pub ujl_msg_len: usize,
    pub y_jl_off: usize,
    pub y_jl_hat_len: usize,
    pub b_hat_off: usize,
    pub b_hat_len: usize,
    pub sign_mask_off: usize,
    pub sign_mask_hat_len: usize,
    pub h_off: usize,
    pub h_hat_len: usize,
    pub r_b_off: usize,
    pub r_b_len: usize,
    pub r_jl_off: Option<usize>,
    pub r_jl_len: usize,
    pub r_d_off: usize,
    pub r_d_len: usize,
    pub x_slack_off: usize,
    pub num_vars: usize,
    /// Committed projection planes of a block-reused projection level (`Some` iff `jl_tower`).
    pub tower: Option<ZkTowerLayout>,
}

/// Public norm caps of the outgoing witness of a block-reused projection level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkTowerCaps {
    pub beta_rest: u64,
    pub beta_top: u64,
    pub beta_ml: u64,
}

/// Placement of the committed projection `p_hat = (p_top, p_mid, p_lo)` (one ring vector of
/// `plane_rings = 8 n_b` per digit plane) and of the two extra slack rings of its norm segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkTowerLayout {
    pub n_blocks: usize,
    pub plane_rings: usize,
    pub top_off: usize,
    pub mid_off: usize,
    pub lo_off: usize,
    pub slack_top: usize,
    pub slack_ml: usize,
}

impl ZkFoldLayout {
    /// Norm segments of the outgoing witness of a block-reused projection level: the body
    /// `[0, top_off)` under `beta_rest`, the top digit plane under `beta_top` and the middle and
    /// low planes under `beta_ml`, each with its own slack ring.
    pub fn tower_segments(&self, caps: &ZkTowerCaps) -> Option<NormSegments> {
        let tw = self.tower?;
        let seg = |body_off: usize, body_len: usize, slack_idx: usize, beta: u64| sumcheck_ext::NormSegment {
            body_off,
            body_len,
            slack_idx,
            beta,
        };
        Some(NormSegments {
            num_ring_elems: self.num_vars,
            segs: vec![
                seg(0, tw.top_off, self.x_slack_off, caps.beta_rest),
                seg(tw.top_off, tw.plane_rings, tw.slack_top, caps.beta_top),
                seg(tw.mid_off, self.x_slack_off - tw.mid_off, tw.slack_ml, caps.beta_ml),
            ],
        })
    }

    /// Length of the fixed prefix of `u_1`'s message (`t_hat || g_lift_hat || [m_norm_hat]`) that
    /// does not change across local `Rej_0` retries.
    #[inline]
    pub const fn u1_fixed_len(&self) -> usize {
        self.t_hat_len + self.g_lift_hat_len + self.m_norm_hat_len
    }

    /// Packed `F_{q^4}` gadget spec addressing the 3 sign-Schnorr mask scalars
    /// `[delta_b, mu_{b,0}, mu_{b,1}]` inside `Y_l`.
    #[inline]
    pub fn sign_mask_spec(&self, params: &LevelParams) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.sign_mask_off,
            log_base: params.digit_log_base,
            digits: params.digits,
            scalar_base: 0,
            num_scalars: 3,
        }
    }

    /// Public descriptor locating the next level's `SC_norm` + `Y`-Schnorr masks inside `Y_l`
    /// (`Some` iff `has_next_norm_mask == true`).
    #[inline]
    pub fn next_norm_spec(&self, params: &LevelParams) -> Option<ZkIncomingNormSpec> {
        let m_norm_off = self.m_norm_off?;
        let norm_num_vars = self.next_norm_num_vars?;
        Some(ZkIncomingNormSpec {
            norm_num_vars,
            mask_spec: PackedFq4GadgetSpec {
                offset: m_norm_off,
                log_base: params.digit_log_base,
                digits: params.digits,
                scalar_base: 0,
                num_scalars: 4 + 3 * norm_num_vars,
            },
        })
    }
}

/// Public descriptor locating the incoming witness's committed `SC_norm` and `Y`-Schnorr mask
/// scalars inside `Y_{l-1}` (known identically to both prover and verifier).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkIncomingNormSpec {
    /// Hypercube dimension `ell_norm` for `SC_norm` over `Y_{l-1}` (`64 * N_{l-1} <= 2^ell_norm`).
    pub norm_num_vars: usize,
    /// Witness gadget layout for the `4 + 3 * norm_num_vars` packed `F_{q^4}` scalars
    /// `[g_norm.to_scalars() || delta_Y, mu_{Y,0}, mu_{Y,1}]`.
    pub mask_spec: PackedFq4GadgetSpec,
}

impl ZkIncomingNormSpec {
    /// Validate that `norm_num_vars` covers `num_ring_elems` and `mask_spec` lies within bounds.
    pub fn is_valid_for(&self, num_ring_elems: usize) -> bool {
        if num_ring_elems == 0
            || self.norm_num_vars < 6
            || self.norm_num_vars >= usize::BITS as usize
        {
            return false;
        }
        let Some(entries) = num_ring_elems.checked_mul(D) else {
            return false;
        };
        if entries > (1usize << self.norm_num_vars) {
            return false;
        }
        let Some(expected_scalars) = self
            .norm_num_vars
            .checked_mul(3)
            .and_then(|v| v.checked_add(4))
        else {
            return false;
        };
        self.mask_spec.num_scalars == expected_scalars && self.mask_spec.in_bounds(num_ring_elems)
    }
}

/// Prover-side secret masks committed inside `Y_{l-1}` for running `SC_norm` and `Y`-Schnorr.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkNormMaskOpening {
    pub cubic_mask: CubicUniSumMask4,
    pub y_schnorr_mask: QuadSchnorrMask4,
}

impl ZkNormMaskOpening {
    /// Sample a fresh uniform norm-mask opening for `norm_num_vars` hypercube variables.
    pub fn sample_uniform(rng: &mut impl ZkRng, norm_num_vars: usize) -> Self {
        Self {
            cubic_mask: CubicUniSumMask4::sample_uniform(rng, norm_num_vars),
            y_schnorr_mask: QuadSchnorrMask4::sample_uniform(rng),
        }
    }

    /// Flatten into the `4 + 3 * norm_num_vars` packed `F_{q^4}` scalars
    /// `[cubic_mask.to_scalars() || y_schnorr_mask.to_scalars()]`.
    pub fn to_scalars(&self) -> Vec<Fq4> {
        let mut out = self.cubic_mask.to_scalars();
        out.extend_from_slice(&self.y_schnorr_mask.to_scalars());
        out
    }
}

/// Typed outgoing witness of an HVZK folding level: signed `i16` ring elements for levels 1..5
/// (`Y_1..Y_5`) and unsplit signed `i32` ring elements for level 6 (`Y_6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZkFoldWitness {
    I16(Vec<[i16; D]>),
    I32(Vec<[i32; D]>),
}

impl ZkFoldWitness {
    /// Number of ring elements in this witness.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ZkFoldWitness::I16(v) => v.len(),
            ZkFoldWitness::I32(v) => v.len(),
        }
    }

    /// Overwrite all witness coefficients in place with zeros using volatile stores.
    pub fn zeroize(&mut self) {
        match self {
            ZkFoldWitness::I16(v) => zk::zeroize_i16_polys(v),
            ZkFoldWitness::I32(v) => zk::zeroize_i32_polys(v),
        }
    }

    /// Returns `true` iff this witness contains zero ring elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow as `&[[i16; D]]` if `I16`.
    #[inline]
    pub fn as_i16(&self) -> Option<&[[i16; D]]> {
        match self {
            ZkFoldWitness::I16(v) => Some(v),
            ZkFoldWitness::I32(_) => None,
        }
    }

    /// Borrow as `&[[i32; D]]` if `I32`.
    #[inline]
    pub fn as_i32(&self) -> Option<&[[i32; D]]> {
        match self {
            ZkFoldWitness::I16(_) => None,
            ZkFoldWitness::I32(v) => Some(v),
        }
    }

    /// Unwrap into `Vec<[i32; D]>` if `I32`.
    #[inline]
    pub fn into_i32(self) -> Option<Vec<[i32; D]>> {
        match self {
            ZkFoldWitness::I16(_) => None,
            ZkFoldWitness::I32(v) => Some(v),
        }
    }

    /// Exact squared Euclidean norm `||Y||_2^2`.
    pub fn l2_sq(&self) -> u128 {
        match self {
            ZkFoldWitness::I16(v) => jl::witness_l2_sq(v),
            ZkFoldWitness::I32(v) => jl::witness_l2_sq_i32(v),
        }
    }

    /// Check that this witness satisfies both the norm bound and all linear/ct rows of `rel`.
    pub fn check_relation(&self, rel: &LinearRelation) -> bool {
        match self {
            ZkFoldWitness::I16(v) => rel.check_witness(v),
            ZkFoldWitness::I32(v) => rel.check_witness_i32(v),
        }
    }
}

/// Terminal execution mode for the final level of a folding schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalMode {
    /// Non-ZK simultaneous cross-term terminal.
    Simultaneous,
    /// Zero-knowledge amortized `r_term = 3` LaBRADOR-Schnorr terminal.
    ZkAmortized,
}

/// Parameters governing one non-terminal folding level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelParams {
    /// Number of witness chunks `r >= 1`.
    pub r: usize,
    /// Rank of the inner commitment matrix `A` (`t_i = A * s_i in R_q^{kappa_a}`).
    pub kappa_a: usize,
    /// Rank of the outer commitment matrix `B` (`u1 = B * t_hat in R_q^{kappa_b}`).
    pub kappa_b: usize,
    /// Rank of the outer commitment matrix `D` (`u2 = D * h_hat in R_q^{kappa_d}`).
    pub kappa_d: usize,
    /// AES-128-CTR PRG seed for `A` (non-ZK path).
    pub seed_a: u64,
    /// AES-128-CTR PRG seed for `B` (non-ZK path).
    pub seed_b: u64,
    /// AES-128-CTR PRG seed for `D` (non-ZK path).
    pub seed_d: u64,
    /// Balanced digit decomposition log-base for `t` and `h` (default `11`, base `2048`).
    pub digit_log_base: u32,
    /// Balanced digit count for `t` and `h` (default `6`).
    pub digits: usize,
    /// Optional base `b_z` for splitting `z = z0 + b_z * z1` into two `i16` parts.
    /// `None` keeps `z` unsplit (`i16` in non-ZK, or `i32` when `zk_config.output_i32 == true`).
    pub split_base: Option<i64>,
    /// Target outgoing Euclidean norm bound `beta_out` for the reduced relation.
    pub beta_out: u64,
    /// When `true`, gates this level into the zero-knowledge HVZK fold path.
    pub zk: bool,
    /// Zero-knowledge level parameters (must be `Some` iff `zk == true`).
    pub zk_config: Option<ZkLevelConfig>,
}

/// Maximum number of non-terminal folding levels permitted before decoding.
pub const MAX_FOLD_LEVELS: usize = 16;
/// Maximum witness chunk count `r` permitted at any level before decoding.
pub const MAX_LEVEL_CHUNKS: usize = 4_096;
/// Maximum commitment matrix rank `kappa_*` permitted at any level before decoding.
pub const MAX_LEVEL_RANK: usize = 256;
/// Maximum witness length `N` (in ring elements) permitted in checked schedule sizing.
pub const MAX_WITNESS_LEN: usize = 1 << 24;
/// Maximum serialized proof byte length permitted before decoder allocation (16 MiB).
pub const MAX_PROOF_BYTES: usize = 16 * 1024 * 1024;

impl LevelParams {
    /// Convenience constructor using the default internal base-2048, 6-digit decomposition.
    #[allow(clippy::too_many_arguments)]
    pub fn with_internal_digits(
        r: usize,
        kappa_a: usize,
        kappa_b: usize,
        kappa_d: usize,
        seed_a: u64,
        seed_b: u64,
        seed_d: u64,
        split_base: Option<i64>,
        beta_out: u64,
    ) -> Self {
        Self {
            r,
            kappa_a,
            kappa_b,
            kappa_d,
            seed_a,
            seed_b,
            seed_d,
            digit_log_base: INTERNAL_LOG_BASE,
            digits: INTERNAL_DIGITS,
            split_base,
            beta_out,
            zk: false,
            zk_config: None,
        }
    }

    /// Construct a zero-knowledge non-terminal folding level deriving all 256-bit PRG matrix seeds
    /// deterministically from `(pp_seed, level)`.
    #[allow(clippy::too_many_arguments)]
    pub fn zk_level(
        pp_seed: &[u8; 32],
        level: u8,
        r: usize,
        kappa_a: usize,
        kappa_b: usize,
        kappa_d: usize,
        digit_log_base: u32,
        digits: usize,
        split_base: Option<i64>,
        blind_bits: u32,
        separate_u_jl: bool,
        has_next_norm_mask: bool,
        output_i32: bool,
        beta_out: u64,
    ) -> Self {
        let (jl_gamma_num, jl_gamma_den) = if level == 1 {
            jl::JL_GAMMA_LEVEL1
        } else {
            jl::JL_GAMMA_LEVEL2_TO_7
        };
        let jl_tower = level <= 2 && !output_i32 && has_next_norm_mask && jl_tower_enabled();
        let separate_u_jl = separate_u_jl || jl_tower;
        let seed_b_jl_256 =
            separate_u_jl.then(|| derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_B_jl"));
        let seed_b_jl_blind_256 =
            separate_u_jl.then(|| derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_B_jl_blind"));
        Self {
            r,
            kappa_a,
            kappa_b,
            kappa_d,
            seed_a: 0,
            seed_b: 0,
            seed_d: 0,
            digit_log_base,
            digits,
            split_base,
            beta_out,
            zk: true,
            zk_config: Some(ZkLevelConfig {
                level,
                blind_bits,
                separate_u_jl,
                has_next_norm_mask,
                next_norm_num_vars: None,
                output_i32,
                jl_gamma_num,
                jl_gamma_den,
                jl_max_tries: jl::JL_REJ0_MAX_TRIES,
                jl_ring: level == 1 && !jl_tower && RING_JL_FIRST_FOLD.with(|f| f.get()),
                jl_tower,
                shared_agg: level == 1 && crate::rel::shared_matrices_enabled(),
                seed_a_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_A"),
                seed_b_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_B"),
                seed_b_blind_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_B_blind"),
                seed_b_jl_256,
                seed_b_jl_blind_256,
                seed_d_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_D"),
                seed_d_blind_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_fold_D_blind"),
            }),
        }
    }

    /// Compute the deterministic outgoing witness layout [`ZkFoldLayout`] for a ZK level given
    /// incoming witness length `n_in` ring elements. Returns `None` if `!self.zk`, parameters are
    /// invalid, or any size overflows.
    pub fn zk_layout(&self, n_in: usize) -> Option<ZkFoldLayout> {
        if !self.zk {
            return None;
        }
        let cfg = self.zk_config.as_ref()?;
        if !self.is_valid_structural_only() {
            return None;
        }
        if cfg.output_i32 {
            if self.split_base.is_some() || !(2..=30).contains(&cfg.blind_bits) {
                return None;
            }
        } else if !(2..=16).contains(&cfg.blind_bits) {
            return None;
        }
        let m = self.checked_chunk_width(n_in)?;
        let z_parts = self.z_parts();
        let z0_off = 0usize;
        let z1_off = if z_parts == 2 { Some(m) } else { None };
        let z_total = z_parts.checked_mul(m)?;

        let t_hat_len = self.checked_t_hat_len()?;
        let g_lift_hat_len = JL_LIFTS.checked_mul(self.digits)?;
        let tower_blocks = if cfg.jl_tower {
            let nb = jl::tower_blocks(n_in);
            if nb > jl::JL_TOWER_MAX_BLOCKS || cfg.output_i32 || !cfg.separate_u_jl {
                return None;
            }
            nb
        } else {
            0
        };
        let tower_plane_rings = jl::tower_plane_rings(tower_blocks);
        let (y_jl_hat_len, b_hat_len, sign_mask_hat_len) = if cfg.jl_tower {
            (0, 0, 0)
        } else {
            (JL_ZK_RINGS.checked_mul(self.digits)?, self.digits, self.digits)
        };
        // Committed projection planes plus their two slack rings (block-reused levels).
        let tower_len = tower_plane_rings.checked_mul(jl::JL_TOWER_DIGITS)?;
        let tower_extra = if cfg.jl_tower { tower_len.checked_add(2)? } else { 0 };
        let jl_msg_len = y_jl_hat_len
            .checked_add(b_hat_len)?
            .checked_add(sign_mask_hat_len)?;
        let h_hat_len = self.checked_h_hat_len()?;

        let r_b_len = zk::crt_blind_cols(self.kappa_b, cfg.blind_bits);
        let r_jl_len = if cfg.separate_u_jl {
            zk::crt_blind_cols(self.jl_commit_rank(), cfg.blind_bits)
        } else {
            0
        };
        let r_d_len = zk::crt_blind_cols(self.kappa_d, cfg.blind_bits);

        // Witness length excluding `m_norm_hat`, including trailing `x_slack` (1 ring element).
        let base_num_vars = z_total
            .checked_add(t_hat_len)?
            .checked_add(g_lift_hat_len)?
            .checked_add(jl_msg_len)?
            .checked_add(h_hat_len)?
            .checked_add(r_b_len)?
            .checked_add(r_jl_len)?
            .checked_add(r_d_len)?
            .checked_add(tower_extra)?
            .checked_add(1)?;

        let (next_norm_num_vars, m_norm_rings, m_norm_hat_len, num_vars) =
            if cfg.has_next_norm_mask {
                if let Some(ell) = cfg.next_norm_num_vars {
                    if !(6..usize::BITS as usize).contains(&ell) {
                        return None;
                    }
                    let scalars = ell.checked_mul(3)?.checked_add(4)?;
                    let rings = packed_fq4_rings(scalars);
                    let hat_len = rings.checked_mul(self.digits)?;
                    let n_tot = base_num_vars.checked_add(hat_len)?;
                    if n_tot.checked_mul(D)? > (1usize << ell) {
                        return None;
                    }
                    (Some(ell), rings, hat_len, n_tot)
                } else {
                    // Unique minimal fixed point ell >= 6 with 64 * (base + m_norm_hat(ell)) <= 2^ell.
                    let mut ell = sumcheck_ext::exact_norm_num_vars(base_num_vars);
                    loop {
                        if ell >= usize::BITS as usize {
                            return None;
                        }
                        let scalars = ell.checked_mul(3)?.checked_add(4)?;
                        let rings = packed_fq4_rings(scalars);
                        let hat_len = rings.checked_mul(self.digits)?;
                        let n_tot = base_num_vars.checked_add(hat_len)?;
                        if n_tot.checked_mul(D)? <= (1usize << ell) {
                            break (Some(ell), rings, hat_len, n_tot);
                        }
                        ell += 1;
                    }
                }
            } else {
                if cfg.next_norm_num_vars.is_some() {
                    return None;
                }
                (None, 0, 0, base_num_vars)
            };

        let u1_msg_off = z_total;
        let t_off = u1_msg_off;
        let g_lift_off = t_off.checked_add(t_hat_len)?;
        let m_norm_off = if cfg.has_next_norm_mask {
            Some(g_lift_off.checked_add(g_lift_hat_len)?)
        } else {
            None
        };
        let u1_fixed_end = g_lift_off
            .checked_add(g_lift_hat_len)?
            .checked_add(m_norm_hat_len)?;

        let y_jl_off = u1_fixed_end;
        let b_hat_off = y_jl_off.checked_add(y_jl_hat_len)?;
        let sign_mask_off = b_hat_off.checked_add(b_hat_len)?;
        let after_jl = sign_mask_off.checked_add(sign_mask_hat_len)?;

        let (u1_msg_len, ujl_msg_off, ujl_msg_len) = if cfg.jl_tower {
            // Placeholder offset; the projection planes follow the blinding vectors below.
            (u1_fixed_end - u1_msg_off, Some(0), tower_len)
        } else if cfg.separate_u_jl {
            (u1_fixed_end - u1_msg_off, Some(y_jl_off), jl_msg_len)
        } else {
            (after_jl - u1_msg_off, None, 0)
        };

        let h_off = after_jl;
        let r_b_off = h_off.checked_add(h_hat_len)?;
        let (r_jl_off, r_d_off) = if cfg.jl_tower {
            // `r_JL` follows the projection planes (placed below).
            (Some(0), r_b_off.checked_add(r_b_len)?)
        } else if cfg.separate_u_jl {
            let rj = r_b_off.checked_add(r_b_len)?;
            (Some(rj), rj.checked_add(r_jl_len)?)
        } else {
            (None, r_b_off.checked_add(r_b_len)?)
        };
        let after_blind = r_d_off.checked_add(r_d_len)?;
        let (x_slack_off, tower, ujl_msg_off, r_jl_off) = if cfg.jl_tower {
            let top_off = after_blind;
            let mid_off = top_off + tower_plane_rings;
            let lo_off = mid_off + tower_plane_rings;
            let r_jl_at = lo_off + tower_plane_rings;
            let x_slack_off = r_jl_at + r_jl_len;
            let tw = ZkTowerLayout {
                n_blocks: tower_blocks,
                plane_rings: tower_plane_rings,
                top_off,
                mid_off,
                lo_off,
                slack_top: x_slack_off + 1,
                slack_ml: x_slack_off + 2,
            };
            debug_assert_eq!(x_slack_off + 3, num_vars);
            (x_slack_off, Some(tw), Some(top_off), Some(r_jl_at))
        } else {
            debug_assert_eq!(after_blind + 1, num_vars);
            (after_blind, None, ujl_msg_off, r_jl_off)
        };

        Some(ZkFoldLayout {
            m,
            z_parts,
            z0_off,
            z1_off,
            u1_msg_off,
            u1_msg_len,
            t_off,
            t_hat_len,
            g_lift_off,
            g_lift_hat_len,
            m_norm_off,
            m_norm_rings,
            m_norm_hat_len,
            next_norm_num_vars,
            ujl_msg_off,
            ujl_msg_len,
            y_jl_off,
            y_jl_hat_len,
            b_hat_off,
            b_hat_len,
            sign_mask_off,
            sign_mask_hat_len,
            h_off,
            h_hat_len,
            r_b_off,
            r_b_len,
            r_jl_off,
            r_jl_len,
            r_d_off,
            r_d_len,
            x_slack_off,
            num_vars,
            tower,
        })
    }

    /// Exact outgoing full-ring row count for a ZK level (`kappa_b [+ kappa_b] + kappa_d + kappa_a + 2`).
    #[inline]
    pub fn zk_next_row_count(&self) -> usize {
        let cfg = self
            .zk_config
            .as_ref()
            .expect("zk_next_row_count requires zk_config");
        let jl_rows = if cfg.separate_u_jl { self.jl_commit_rank() } else { 0 };
        self.kappa_b + jl_rows + self.kappa_d + self.kappa_a + 2
    }

    /// Rank of the projection commitment `u_JL`: `kappa_b`, or on a block-reused level the
    /// smaller [`TOWER_JL_RANK`] (its opening is short: the digit planes and the blinding vector
    /// only; [`Self::jl_commit_msis`] gives the instance the profile gate checks).
    pub fn jl_commit_rank(&self) -> usize {
        match self.zk_config.as_ref() {
            Some(c) if c.jl_tower => TOWER_JL_RANK.min(self.kappa_b),
            _ => self.kappa_b,
        }
    }

    /// Module-SIS `(rank, l2 radius)` of `[B_JL | B_JL,blind]` on a block-reused level: twice the
    /// largest opening norm `sqrt(beta_top^2 + beta_ml^2)` over incoming norms up to the folded
    /// no-wrap limit (`None` on other levels, whose `u_JL` shares `B`'s radius).
    pub fn jl_commit_msis(&self, n_in: usize) -> Option<(usize, f64)> {
        let cfg = self.zk_config.as_ref()?;
        if !cfg.jl_tower {
            return None;
        }
        let lay = self.zk_layout(n_in)?;
        let (top, _) = jl::tower_caps(crate::star_tail::JL_NOWRAP_MAX_BETA, lay.tower?.n_blocks)?;
        let ml = self.tower_ml_cap(&lay)?;
        Some((self.jl_commit_rank(), 2.0 * (top as f64).hypot(ml as f64)))
    }

    /// Cap of the low/middle segment: both digit planes and the `u_JL` blinding vector.
    fn tower_ml_cap(&self, lay: &ZkFoldLayout) -> Option<u64> {
        let cfg = self.zk_config.as_ref()?;
        let (_, ml) = jl::tower_caps(1, lay.tower?.n_blocks)?;
        let half_b = 1u128 << (cfg.blind_bits - 1);
        let blind_sq = (lay.r_jl_len as u128) * (D as u128) * half_b * half_b;
        u64::try_from(ceil_isqrt((ml as u128).pow(2) + blind_sq)).ok()
    }

    /// Norm caps of the outgoing witness of a block-reused projection level (`None` unless
    /// `jl_tower`): the body without the projection planes, and the two digit-plane caps.
    pub fn tower_caps(&self, n_in: usize, beta_in: u64, challenge_op_norm: u64) -> Option<ZkTowerCaps> {
        let cfg = self.zk_config.as_ref()?;
        if !cfg.jl_tower {
            return None;
        }
        let (beta_top, _) = jl::tower_caps(beta_in, jl::tower_blocks(n_in))?;
        let beta_ml = self.tower_ml_cap(&self.zk_layout(n_in)?)?;
        let rest_sq = self.zk_body_norm_sq(n_in, beta_in, challenge_op_norm)?;
        Some(ZkTowerCaps { beta_rest: u64::try_from(ceil_isqrt(rest_sq)).ok()?, beta_top, beta_ml })
    }

    /// Squared worst-case norm of the outgoing witness body (everything except the committed
    /// projection planes and the slack rings).
    fn zk_body_norm_sq(&self, n_in: usize, beta_in: u64, challenge_op_norm: u64) -> Option<u128> {
        let cfg = self.zk_config.as_ref()?;
        let layout = self.zk_layout(n_in)?;
        let half = 1u128 << (self.digit_log_base - 1);
        let (top_min, top_max) = decomp::top_digit_range(self.digit_log_base, self.digits);
        let top_abs = (top_min.unsigned_abs().max(top_max.unsigned_abs())) as u128;
        let per_coeff_sq = ((self.digits - 1) as u128) * half * half + top_abs * top_abs;

        // Full 64-coeff decomposed ring elements: t_hat, g_lift_hat, m_norm_hat, y_jl_hat, h_hat.
        // sign_mask packs 3 Fq4 scalars = 12 nonzero coefficients; b_hat encodes +-1 (l2^2 = 1).
        // A block-reused level has no masked projection, sign or sign mask.
        let (jl_rings, jl_extra) = if cfg.jl_tower { (0, 0) } else { (JL_ZK_RINGS, 12) };
        let full_decomp_rings = self.kappa_a * self.r
            + JL_LIFTS
            + layout.m_norm_rings
            + jl_rings
            + self.h_count();
        let decomp_sq = ((full_decomp_rings * D + jl_extra) as u128) * per_coeff_sq
            + if cfg.jl_tower { 0 } else { 1 };

        // A block-reused level keeps `r_JL` in the low/middle segment.
        let jl_blind = if cfg.jl_tower { 0 } else { layout.r_jl_len };
        let blind_rings = layout.r_b_len + jl_blind + layout.r_d_len;
        let half_b = 1u128 << (cfg.blind_bits - 1);
        let blind_sq = (blind_rings as u128) * (D as u128) * half_b * half_b;

        let op_sq = (challenge_op_norm as u128) * (challenge_op_norm as u128);
        let z_sq_unsplit = op_sq * (self.r as u128) * (beta_in as u128) * (beta_in as u128);
        let z_sq = match self.split_base {
            Some(base) => {
                let (lo, hi) = decomp::split_z_low_range(base);
                let z0_abs = (lo.unsigned_abs().max(hi.unsigned_abs())) as u128;
                let z0_sq = (layout.m as u128) * (D as u128) * z0_abs * z0_abs;
                let z1_norm =
                    (ceil_isqrt(z_sq_unsplit) + ceil_isqrt(z0_sq)).div_ceil(base as u128);
                z0_sq + z1_norm * z1_norm
            }
            None => z_sq_unsplit,
        };
        Some(decomp_sq + blind_sq + z_sq)
    }

    /// Deterministic integer-exact worst-case outgoing Euclidean norm bound `beta_out` for an HVZK
    /// folding level (covering `z`, all balanced-decomposed blocks, Vandermonde-CRT blinding
    /// vectors, and `x_slack` without floating-point rounding).
    pub fn deterministic_beta_out_zk(
        &self,
        n_in: usize,
        beta_in: u64,
        challenge_op_norm: u64,
    ) -> u64 {
        let body_sq = self
            .zk_body_norm_sq(n_in, beta_in, challenge_op_norm)
            .expect("invalid ZK level parameters for deterministic_beta_out_zk");
        match self.tower_caps(n_in, beta_in, challenge_op_norm) {
            Some(c) => {
                let (b, t, m) = (c.beta_rest as u128, c.beta_top as u128, c.beta_ml as u128);
                ceil_isqrt(b * b + t * t + m * m) as u64
            }
            None => ceil_isqrt(body_sq) as u64,
        }
    }

    fn is_valid_structural_only(&self) -> bool {
        if self.r == 0
            || self.r > MAX_LEVEL_CHUNKS
            || self.kappa_a == 0
            || self.kappa_a > MAX_LEVEL_RANK
            || self.kappa_b == 0
            || self.kappa_b > MAX_LEVEL_RANK
            || self.kappa_d == 0
            || self.kappa_d > MAX_LEVEL_RANK
        {
            return false;
        }
        if decomp::try_top_digit_range(self.digit_log_base, self.digits).is_none() {
            return false;
        }
        if let Some(base) = self.split_base {
            if !(2..=65536).contains(&base) {
                return false;
            }
        }
        self.checked_h_count().is_some()
            && self.checked_t_hat_len().is_some()
            && self.checked_h_hat_len().is_some()
    }

    /// Checked chunk width `m = ceil(n_in / r)` in ring elements.
    #[inline]
    pub fn checked_chunk_width(&self, n_in: usize) -> Option<usize> {
        if self.r == 0 {
            return None;
        }
        n_in.checked_add(self.r - 1)?.checked_div(self.r)
    }

    /// Chunk width `m = ceil(n_in / r)` in ring elements.
    #[inline]
    pub fn chunk_width(&self, n_in: usize) -> usize {
        self.checked_chunk_width(n_in).expect("invalid r or n_in overflow in chunk_width")
    }

    /// Checked number of symmetric cross-term polynomials `h_{ij}` (`0 <= i <= j < r`).
    #[inline]
    pub fn checked_h_count(&self) -> Option<usize> {
        let r1 = self.r.checked_add(1)?;
        Some(self.r.checked_mul(r1)? / 2)
    }

    /// Number of symmetric cross-term polynomials `h_{ij}` (`0 <= i <= j < r`).
    #[inline]
    pub fn h_count(&self) -> usize {
        self.checked_h_count().expect("h_count overflow")
    }

    /// Checked number of ring elements in `t_hat`.
    #[inline]
    pub fn checked_t_hat_len(&self) -> Option<usize> {
        self.digits.checked_mul(self.kappa_a)?.checked_mul(self.r)
    }

    /// Number of ring elements in `t_hat`.
    #[inline]
    pub fn t_hat_len(&self) -> usize {
        self.checked_t_hat_len().expect("t_hat_len overflow")
    }

    /// Checked number of ring elements in `h_hat`.
    #[inline]
    pub fn checked_h_hat_len(&self) -> Option<usize> {
        self.digits.checked_mul(self.checked_h_count()?)
    }

    /// Number of ring elements in `h_hat`.
    #[inline]
    pub fn h_hat_len(&self) -> usize {
        self.checked_h_hat_len().expect("h_hat_len overflow")
    }

    /// Number of `i16` response parts (`2` when `split_base` is `Some`, `1` when `None`).
    #[inline]
    pub fn z_parts(&self) -> usize {
        if self.split_base.is_some() { 2 } else { 1 }
    }

    /// Checked outgoing witness length:
    /// - Non-ZK (`!self.zk`): `z_parts * m + digits * kappa_a * r + digits * r*(r+1)/2`.
    /// - ZK (`self.zk`): full `ZkFoldLayout::num_vars` (including lift/JL/norm/sign/blinding/slack blocks).
    #[inline]
    pub fn checked_next_witness_len(&self, n_in: usize) -> Option<usize> {
        if self.zk {
            return self.zk_layout(n_in).map(|l| l.num_vars);
        }
        let z_len = self.z_parts().checked_mul(self.checked_chunk_width(n_in)?)?;
        let t_len = self.checked_t_hat_len()?;
        let h_len = self.checked_h_hat_len()?;
        z_len.checked_add(t_len)?.checked_add(h_len)
    }

    /// Exact outgoing witness length `N_out = z_parts * m + digits * kappa_a * r + digits * r*(r+1)/2`.
    #[inline]
    pub fn next_witness_len(&self, n_in: usize) -> usize {
        self.checked_next_witness_len(n_in).expect("next_witness_len overflow")
    }

    /// Exact outgoing full-ring row count `kappa_b + kappa_d + kappa_a + 2`.
    #[inline]
    pub fn next_row_count(&self) -> usize {
        self.kappa_b + self.kappa_d + self.kappa_a + 2
    }

    /// Checked serialized byte length of a `LevelProof` for incoming norm bound `beta_in`.
    pub fn checked_expected_proof_bytes(&self, beta_in: u64) -> Option<usize> {
        checked_level_proof_serialized_bytes(self.kappa_b, self.kappa_d, beta_in)
    }

    /// Exact serialized byte length of a `LevelProof` for incoming norm bound `beta_in`:
    /// `2` (nonces) + `512 * kappa_b` (`u1`) + `64 * B_bits` (both bit-packed 256-entry JL vectors)
    /// + `3 * 512` (`b_lifts[0..3]`) + `512 * kappa_d` (`u2`).
    pub fn expected_proof_bytes(&self, beta_in: u64) -> usize {
        self.checked_expected_proof_bytes(beta_in)
            .expect("level proof serialized byte length overflow")
    }

    /// Deterministic worst-case outgoing Euclidean norm bound `beta_out` satisfied by every
    /// honest witness with `||y||_2 <= beta_in` and every challenge with canonical-embedding
    /// operator norm `<= challenge_op_norm`.
    pub fn deterministic_beta_out(
        &self,
        n_in: usize,
        beta_in: u64,
        challenge_op_norm: u64,
    ) -> u64 {
        let m = self.chunk_width(n_in);
        let half = 1u128 << (self.digit_log_base - 1);
        let (top_min, top_max) = decomp::top_digit_range(self.digit_log_base, self.digits);
        let top_abs = (top_min.unsigned_abs().max(top_max.unsigned_abs())) as u128;
        let per_coeff_sq = ((self.digits - 1) as u128) * half * half + top_abs * top_abs;

        let t_hat_sq = (self.kappa_a as u128) * (self.r as u128) * (D as u128) * per_coeff_sq;
        let h_hat_sq = (self.h_count() as u128) * (D as u128) * per_coeff_sq;

        // ||z||_2 <= Gamma * sqrt(r) * beta_in
        let z_norm_f = (challenge_op_norm as f64) * (self.r as f64).sqrt() * (beta_in as f64);
        let z_sq = match self.split_base {
            Some(base) => {
                let (lo, hi) = decomp::split_z_low_range(base);
                let z0_abs = (lo.unsigned_abs().max(hi.unsigned_abs())) as u128;
                let z0_sq = (m as u128) * (D as u128) * z0_abs * z0_abs;
                let z0_norm_f = (z0_sq as f64).sqrt();
                let z1_norm_f = (z_norm_f + z0_norm_f) / (base as f64);
                let z1_sq = (z1_norm_f * z1_norm_f).ceil() as u128;
                z0_sq + z1_sq
            }
            None => (z_norm_f * z_norm_f).ceil() as u128,
        };

        ceil_isqrt(t_hat_sq + h_hat_sq + z_sq) as u64
    }

    /// Structural validity check rejecting vacuous parameters (zero ranks/chunks/bounds,
    /// insufficient digits for `i16` top-digit representation, invalid ZK blinding radix, or
    /// overflowing size arithmetic).
    pub fn is_valid(&self) -> bool {
        if !self.is_valid_structural_only() || self.beta_out == 0 {
            return false;
        }
        if !self.zk {
            if self.zk_config.is_some() || jl::checked_jl_coord_cap(self.beta_out).is_none() {
                return false;
            }
            return true;
        }
        let Some(cfg) = self.zk_config.as_ref() else {
            return false;
        };
        if cfg.level == 0 || (cfg.level as usize) > MAX_FOLD_LEVELS {
            return false;
        }
        if cfg.output_i32 {
            if self.split_base.is_some() || !(2..=30).contains(&cfg.blind_bits) {
                return false;
            }
        } else if !(2..=16).contains(&cfg.blind_bits) {
            return false;
        }
        if cfg.separate_u_jl != cfg.seed_b_jl_256.is_some()
            || cfg.separate_u_jl != cfg.seed_b_jl_blind_256.is_some()
        {
            return false;
        }
        if !cfg.has_next_norm_mask && cfg.next_norm_num_vars.is_some() {
            return false;
        }
        if let Some(ell) = cfg.next_norm_num_vars {
            if !(6..usize::BITS as usize).contains(&ell) {
                return false;
            }
        }
        if self.beta_out > sumcheck_ext::MAX_EXACT_NORM_BETA {
            return false;
        }
        if cfg.jl_max_tries == 0
            || cfg.jl_params(self.beta_out).is_none()
        {
            return false;
        }
        true
    }
}

/// Canonical fixed-width bit size `1 + ceil(log2(max_abs + 1))` for symmetric signed integers
/// in `[-max_abs, +max_abs]`, delegating directly to `codec::signed_bit_width`.
#[inline]
pub fn signed_bit_width(max_abs: u64) -> usize {
    codec::signed_bit_width(max_abs)
}

/// Checked serialized byte count for a non-terminal level proof with outer ranks
/// `(kappa_b, kappa_d)` and incoming norm bound `beta_in`.
pub fn checked_level_proof_serialized_bytes(
    kappa_b: usize,
    kappa_d: usize,
    beta_in: u64,
) -> Option<usize> {
    let m_jl = jl::checked_jl_coord_cap(beta_in)?;
    let p_bytes_per_map = codec::signed_packed_bytes(JL_ROWS, m_jl)?;
    let u1_bytes = kappa_b.checked_mul(D * 8)?;
    let jl_bytes = JL_MAPS.checked_mul(p_bytes_per_map)?;
    let lift_bytes = JL_LIFTS.checked_mul(D * 8)?;
    let u2_bytes = kappa_d.checked_mul(D * 8)?;
    JL_MAPS
        .checked_add(u1_bytes)?
        .checked_add(jl_bytes)?
        .checked_add(lift_bytes)?
        .checked_add(u2_bytes)
}

/// Exact serialized byte count for a non-terminal level proof with outer ranks `(kappa_b, kappa_d)`
/// and incoming norm bound `beta_in`.
pub fn level_proof_serialized_bytes(kappa_b: usize, kappa_d: usize, beta_in: u64) -> usize {
    checked_level_proof_serialized_bytes(kappa_b, kappa_d, beta_in)
        .expect("level proof serialized byte count overflow")
}

/// Proof message emitted by one non-terminal folding level.
#[derive(Clone, PartialEq, Eq)]
pub struct LevelProof {
    pub nonces: [u8; JL_MAPS],
    pub u1: Vec<Rq>,
    pub p_jl: [[i64; JL_ROWS]; JL_MAPS],
    pub b_lifts: [Rq; JL_LIFTS],
    pub u2: Vec<Rq>,
}

impl fmt::Debug for LevelProof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LevelProof")
            .field("nonces", &self.nonces)
            .field("u1_len", &self.u1.len())
            .field("p_jl_l2_sq", &[jl::l2_sq(&self.p_jl[0]), jl::l2_sq(&self.p_jl[1])])
            .field("u2_len", &self.u2.len())
            .finish()
    }
}

impl LevelProof {
    /// Exact serialized byte size of this level proof under fixed-width canonical bit-packing
    /// for incoming norm bound `beta_in`.
    pub fn serialized_bytes(&self, beta_in: u64) -> usize {
        level_proof_serialized_bytes(self.u1.len(), self.u2.len(), beta_in)
    }
}

/// Wire proof emitted by one zero-knowledge non-terminal folding level (`l = 1..6`).
#[derive(Clone, PartialEq, Eq)]
pub struct ZkLevelProof {
    /// Blinded outer commitment `u_1 in R_q^{kappa_b}`.
    pub u1: Vec<Rq>,
    /// Optional separate blinded JL commitment `u_JL in R_q^{kappa_b}` (`Some` iff `separate_u_jl`).
    pub u_jl: Option<Vec<Rq>>,
    /// Accepted 512-entry bimodal `Rej_0` masked JL projection `p_JL = b * (y' + Pi * Y)`
    /// (empty on a block-reused projection level, whose projection is committed in `u_JL`).
    pub p_jl: Vec<i64>,
    /// 3-scalar Schnorr proof `(C_{b,0}, C_{b,1}, z_b)` for `ct(G(b_hat))^2 == 1 (mod q)`
    /// (`None` on a block-reused projection level).
    pub sign_schnorr: Option<QuadSchnorrProof4>,
    /// Exact-norm cubic sum-check `SC_norm` + 3-scalar `Y`-Schnorr proof for `||Y_{l-1}||_2 <= beta_{l-1}`.
    pub norm_proof: ExactNormZkProof,
    /// Three masked constant-term lift polynomials `b_tilde[0..3] in R_q^3`.
    pub b_lifts: [Rq; JL_LIFTS],
    /// Blinded outer cross-term commitment `u_2 in R_q^{kappa_d}`.
    pub u2: Vec<Rq>,
}

impl fmt::Debug for ZkLevelProof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZkLevelProof")
            .field("u1_len", &self.u1.len())
            .field("u_jl_len", &self.u_jl.as_ref().map(Vec::len))
            .field("p_jl_l2_sq", &jl::l2_sq(&self.p_jl))
            .field("norm_rounds", &self.norm_proof.sumcheck.round_polys.len())
            .field("u2_len", &self.u2.len())
            .finish()
    }
}

impl ZkLevelProof {
    /// Checked serialized byte size of a `ZkLevelProof` for `(params, beta_in, norm_num_vars)`.
    pub fn checked_expected_bytes(
        params: &LevelParams,
        beta_in: u64,
        norm_num_vars: usize,
    ) -> Option<usize> {
        let cfg = params.zk_config.as_ref()?;
        let jl_params = cfg.jl_params(beta_in)?;
        let u1_bytes = params.kappa_b.checked_mul(D * 8)?;
        let ujl_bytes = if cfg.separate_u_jl { params.jl_commit_rank().checked_mul(D * 8)? } else { 0 };
        let (p_jl_bytes, sign_schnorr_bytes) = if cfg.jl_tower {
            (0, 0)
        } else {
            (codec::signed_packed_bytes(JL_ZK_ROWS, jl_params.b_p_inf)?, 3 * 32)
        };
        let norm_bytes = 32usize
            .checked_add(norm_num_vars.checked_mul(3 * 32)?)?
            .checked_add(3 * 32)?;
        let lift_bytes = JL_LIFTS.checked_mul(D * 8)?;
        let u2_bytes = params.kappa_d.checked_mul(D * 8)?;
        u1_bytes
            .checked_add(ujl_bytes)?
            .checked_add(p_jl_bytes)?
            .checked_add(sign_schnorr_bytes)?
            .checked_add(norm_bytes)?
            .checked_add(lift_bytes)?
            .checked_add(u2_bytes)
    }

    /// Exact canonical serialized byte length of this proof for `jl_params`.
    pub fn serialized_bytes(&self, jl_params: &BimodalJlParams) -> usize {
        let u1_b = self.u1.len() * D * 8;
        let ujl_b = self.u_jl.as_ref().map_or(0, |v| v.len() * D * 8);
        let p_jl_b = if self.p_jl.is_empty() {
            0
        } else {
            codec::signed_packed_bytes(JL_ZK_ROWS, jl_params.b_p_inf)
                .expect("p_jl packed byte length overflow")
        };
        let sign_b = if self.sign_schnorr.is_some() { 3 * 32 } else { 0 };
        let norm_b = 32 + self.norm_proof.sumcheck.round_polys.len() * 3 * 32 + 3 * 32;
        let lifts_b = JL_LIFTS * D * 8;
        let u2_b = self.u2.len() * D * 8;
        u1_b + ujl_b + p_jl_b + sign_b + norm_b + lifts_b + u2_b
    }

    /// Canonically encode this proof into bytes using `codec` bit-packing for `p_jl`.
    pub fn to_bytes(&self, jl_params: &BimodalJlParams) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_bytes(jl_params));
        codec::pack_rq_slice(&self.u1, &mut out);
        if let Some(u_jl) = &self.u_jl {
            codec::pack_rq_slice(u_jl, &mut out);
        }
        if !self.p_jl.is_empty() {
            codec::pack_signed(&self.p_jl, jl_params.b_p_inf, &mut out);
        }
        if let Some(sg) = &self.sign_schnorr {
            codec::pack_fq4(sg.c0, &mut out);
            codec::pack_fq4(sg.c1, &mut out);
            codec::pack_fq4(sg.z, &mut out);
        }
        codec::pack_fq4(self.norm_proof.sumcheck.mask_sum, &mut out);
        for poly in &self.norm_proof.sumcheck.round_polys {
            for &v in poly {
                codec::pack_fq4(v, &mut out);
            }
        }
        codec::pack_fq4(self.norm_proof.schnorr.c0, &mut out);
        codec::pack_fq4(self.norm_proof.schnorr.c1, &mut out);
        codec::pack_fq4(self.norm_proof.schnorr.z, &mut out);
        codec::pack_rq_slice(&self.b_lifts, &mut out);
        codec::pack_rq_slice(&self.u2, &mut out);
        debug_assert_eq!(out.len(), self.serialized_bytes(jl_params));
        out
    }

    /// Decode a canonical byte slice into a `ZkLevelProof`, enforcing strict canonicality and EOF.
    pub fn from_bytes(
        bytes: &[u8],
        params: &LevelParams,
        beta_in: u64,
        norm_num_vars: usize,
    ) -> Option<Self> {
        let expected = Self::checked_expected_bytes(params, beta_in, norm_num_vars)?;
        if bytes.len() != expected {
            return None;
        }
        let cfg = params.zk_config.as_ref()?;
        let jl_params = cfg.jl_params(beta_in)?;
        let mut dec = codec::Decoder::new(bytes);
        let u1 = dec.read_rq_slice(params.kappa_b)?;
        let u_jl = if cfg.separate_u_jl {
            Some(dec.read_rq_slice(params.jl_commit_rank())?)
        } else {
            None
        };
        let (p_jl, sign_schnorr) = if cfg.jl_tower {
            (Vec::new(), None)
        } else {
            let p_vec = dec.read_signed(JL_ZK_ROWS, jl_params.b_p_inf)?;
            let sign_schnorr = QuadSchnorrProof4 {
                c0: dec.read_fq4()?,
                c1: dec.read_fq4()?,
                z: dec.read_fq4()?,
            };
            (p_vec, Some(sign_schnorr))
        };
        let mask_sum = dec.read_fq4()?;
        let mut round_polys = Vec::with_capacity(norm_num_vars);
        for _ in 0..norm_num_vars {
            round_polys.push([
                dec.read_fq4()?,
                dec.read_fq4()?,
                dec.read_fq4()?,
            ]);
        }
        let norm_schnorr = QuadSchnorrProof4 {
            c0: dec.read_fq4()?,
            c1: dec.read_fq4()?,
            z: dec.read_fq4()?,
        };
        let lifts_vec = dec.read_rq_slice(JL_LIFTS)?;
        let b_lifts: [Rq; JL_LIFTS] = lifts_vec.try_into().ok()?;
        let u2 = dec.read_rq_slice(params.kappa_d)?;
        if !dec.finish() {
            return None;
        }
        Some(Self {
            u1,
            u_jl,
            p_jl,
            sign_schnorr,
            norm_proof: ExactNormZkProof {
                sumcheck: ExactNormSumcheckProof { mask_sum, round_polys },
                schnorr: norm_schnorr,
            },
            b_lifts,
            u2,
        })
    }
}

/// Complete output of one zero-knowledge non-terminal fold prover step.
#[derive(Clone)]
pub struct ZkFoldProverOutput {
    pub proof: ZkLevelProof,
    pub next_rel: LinearRelation,
    pub next_y: ZkFoldWitness,
    pub next_norm_spec: Option<ZkIncomingNormSpec>,
    pub next_norm_opening: Option<ZkNormMaskOpening>,
    /// Norm segments the next level must prove (block-reused projection levels).
    pub next_segments: Option<NormSegments>,
    pub jl_tries: usize,
    pub timings: ZkFoldProveStepTimings,
}

/// Complete output of one zero-knowledge non-terminal fold verifier step.
#[derive(Clone)]
pub struct ZkFoldVerifierOutput {
    pub next_rel: LinearRelation,
    pub next_norm_spec: Option<ZkIncomingNormSpec>,
    /// Norm segments the next level must prove (block-reused projection levels).
    pub next_segments: Option<NormSegments>,
}

/// Sealed witness asserting that the incoming `LinearRelation` at `level_idx` is a deterministic
/// public function of `statement_digest` (which was already absorbed into the transcript prior to
/// this level) and all prior causal protocol messages already absorbed into the transcript.
///
/// The constructor is crate-private (`pub(crate)`), so standalone callers of `prove_fold`,
/// `verify_fold`, `prove_terminal`, and `verify_terminal` cannot bypass full canonical hashing
/// of the incoming `LinearRelation`. Within a deterministic derived pipeline (such as compressed
/// crop), every root row is determined by the already-absorbed authenticated statement and header
/// commitments, and every level `l + 1` relation is determined exclusively by level `l`'s relation,
/// bound schedule parameters, absorbed proof messages, and transcript challenges; deriving the
/// level binding digest from `(statement_digest, level_idx)` therefore fixes the complete relation
/// in `O(1)` time without re-hashing `O(N_l)` row buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreAbsorbedRelation {
    statement_digest: [u8; 32],
    level_idx: u64,
}

impl PreAbsorbedRelation {
    /// Construct a pre-absorbed relation token for level `level_idx` from a statement digest
    /// already absorbed into the transcript.
    pub(crate) fn new(statement_digest: [u8; 32], level_idx: u64) -> Self {
        Self { statement_digest, level_idx }
    }

    /// Advance the token to the next deterministic derived level (`level_idx + 1`).
    pub(crate) fn next_level(self) -> Self {
        Self {
            statement_digest: self.statement_digest,
            level_idx: self.level_idx.checked_add(1).expect("level_idx overflow"),
        }
    }

    /// Derive the `O(1)` level-specific relation binding digest from `(statement_digest, level_idx)`.
    pub(crate) fn derived_digest(&self) -> [u8; 32] {
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-derived-rel-v2");
        xof.absorb(&self.statement_digest);
        xof.absorb(&self.level_idx.to_le_bytes());
        let mut out = [0u8; 32];
        xof.squeeze(&mut out);
        out
    }
}

/// How the incoming `LinearRelation` is cryptographically bound into a fold or terminal header.
#[derive(Clone, Copy)]
enum RelationBinding {
    /// Standalone API: hashes the entire incoming `LinearRelation` (all structured terms,
    /// coefficients, and right-hand sides) together with `level_idx`.
    FullRelation { level_idx: u64 },
    /// Crate-internal derived pipeline: absorbs `level_idx` and the `O(1)` derived digest from
    /// an already-absorbed statement.
    PreAbsorbed(PreAbsorbedRelation),
}

impl RelationBinding {
    fn level_idx(self) -> u64 {
        match self {
            RelationBinding::FullRelation { level_idx } => level_idx,
            RelationBinding::PreAbsorbed(tok) => tok.level_idx,
        }
    }

    fn mode_tag(self) -> u64 {
        match self {
            RelationBinding::FullRelation { .. } => 0,
            RelationBinding::PreAbsorbed(_) => 1,
        }
    }

    fn digest(self, rel: &LinearRelation) -> [u8; 32] {
        match self {
            RelationBinding::FullRelation { .. } => rel.canonical_digest(),
            RelationBinding::PreAbsorbed(tok) => tok.derived_digest(),
        }
    }
}

/// Absorb explicit level index, incoming relation binding digest, dimensions, and public level
/// parameters into the transcript before any level challenge is squeezed.
fn absorb_level_header(
    tr: &mut Transcript,
    rel: &LinearRelation,
    params: &LevelParams,
    binding: RelationBinding,
) {
    let rel_digest = binding.digest(rel);
    tr.absorb_bytes(b"fold-level-domain", b"zkdrk-linear-fold-v3");
    tr.absorb_u64(b"level_idx", binding.level_idx());
    tr.absorb_u64(b"rel_bind_mode", binding.mode_tag());
    tr.absorb_bytes(b"rel_digest", &rel_digest);
    tr.absorb_u64(b"num_vars", rel.num_vars as u64);
    tr.absorb_u64(b"beta_in", rel.beta_l2);
    tr.absorb_u64(b"num_rows", rel.rows.len() as u64);
    tr.absorb_u64(b"num_ct_rows", rel.ct_rows.len() as u64);
    tr.absorb_u64(b"r", params.r as u64);
    tr.absorb_u64(b"kappa_a", params.kappa_a as u64);
    tr.absorb_u64(b"kappa_b", params.kappa_b as u64);
    tr.absorb_u64(b"kappa_d", params.kappa_d as u64);
    tr.absorb_u64(b"seed_a", params.seed_a);
    tr.absorb_u64(b"seed_b", params.seed_b);
    tr.absorb_u64(b"seed_d", params.seed_d);
    tr.absorb_u64(b"digit_log_base", params.digit_log_base as u64);
    tr.absorb_u64(b"digits", params.digits as u64);
    tr.absorb_u64(b"has_split", if params.split_base.is_some() { 1 } else { 0 });
    tr.absorb_u64(b"split_base", params.split_base.unwrap_or(0) as u64);
    tr.absorb_u64(b"beta_out", params.beta_out);
}

fn absorb_rq_slice(tr: &mut Transcript, label: &[u8], elts: &[Rq]) {
    let mut buf = Vec::with_capacity(elts.len() * D * 8);
    for r in elts {
        for c in &r.0 {
            buf.extend_from_slice(&c.0.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}

fn absorb_jl_pair(tr: &mut Transcript, nonces: [u8; JL_MAPS], p_jl: &[[i64; JL_ROWS]; JL_MAPS]) {
    tr.absorb_bytes(b"jl-nonces", &nonces);
    let mut buf = Vec::with_capacity(JL_MAPS * JL_ROWS * 8);
    for p in p_jl {
        for &v in p {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    tr.absorb_bytes(b"jl-proj", &buf);
}

fn squeeze_seed32(tr: &mut Transcript, label: &[u8]) -> [u8; 32] {
    tr.absorb_bytes(b"squeeze-seed32", label);
    let mut xof = tr.clone_xof();
    let mut seed = [0u8; 32];
    xof.squeeze(&mut seed);
    tr.absorb_raw(&seed);
    seed
}

fn squeeze_f_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<F> {
    tr.absorb_bytes(b"squeeze-f-vec", label);
    tr.absorb_u64(b"len", len as u64);
    let mut xof = tr.clone_xof();
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let f = F::sample_uniform(&mut xof);
        tr.absorb_raw(&f.0.to_le_bytes());
        out.push(f);
    }
    out
}

fn squeeze_omegas(tr: &mut Transcript) -> [[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS] {
    let flat = squeeze_f_vec(tr, b"jl-lift-omegas", JL_LIFTS * JL_MAPS * JL_ROWS);
    let mut out = [[[F::ZERO; JL_ROWS]; JL_MAPS]; JL_LIFTS];
    let mut idx = 0;
    for k in 0..JL_LIFTS {
        for iota in 0..JL_MAPS {
            for j in 0..JL_ROWS {
                out[k][iota][j] = flat[idx];
                idx += 1;
            }
        }
    }
    out
}

fn squeeze_ct_weights(tr: &mut Transcript, num_ct_rows: usize) -> [Vec<F>; JL_LIFTS] {
    if num_ct_rows == 0 {
        return [Vec::new(), Vec::new(), Vec::new()];
    }
    let flat = squeeze_f_vec(tr, b"ct-lift-weights", JL_LIFTS * num_ct_rows);
    let mut chunks = flat.chunks_exact(num_ct_rows);
    let w0 = chunks.next().unwrap().to_vec();
    let w1 = chunks.next().unwrap().to_vec();
    let w2 = chunks.next().unwrap().to_vec();
    [w0, w1, w2]
}

/// Aggregation challenges of a zero-knowledge fold level (`rel.rows.len()` row challenges, then
/// the three lift challenges): rank-one challenges ([`crate::shared_agg`]) when `cfg.shared_agg`,
/// independent uniform ones otherwise.
fn squeeze_zk_fold_alpha(
    tr: &mut Transcript,
    rel: &LinearRelation,
    cfg: &ZkLevelConfig,
) -> Option<(Vec<Rq>, Option<crate::shared_agg::RankOneFactors>)> {
    if !cfg.shared_agg {
        return Some((squeeze_rq_vec(tr, b"zk-fold-alpha", rel.rows.len() + JL_LIFTS), None));
    }
    let plan = crate::shared_agg::RankOnePlan::for_relation(rel);
    if plan.repeated > 0 {
        return None;
    }
    let beta = squeeze_rq_vec(tr, b"zk-fold-alpha-row", plan.n_classes);
    let gamma = squeeze_rq_vec(tr, b"zk-fold-alpha-obj", plan.n_groups());
    let indep = squeeze_rq_vec(tr, b"zk-fold-alpha", plan.n_indep + JL_LIFTS);
    let alpha = plan.materialize(&gamma, &beta, &indep);
    Some((alpha, Some(crate::shared_agg::RankOneFactors { plan, gamma, beta })))
}

fn squeeze_rq_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Rq> {
    tr.absorb_bytes(b"squeeze-rq-vec", label);
    tr.absorb_u64(b"len", len as u64);
    let mut xof = tr.clone_xof();
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut coeffs = [F::ZERO; D];
        for c in &mut coeffs {
            let f = F::sample_uniform(&mut xof);
            tr.absorb_raw(&f.0.to_le_bytes());
            *c = f;
        }
        out.push(Rq(coeffs));
    }
    out
}

/// Matrix-vector product `M * v` where `M` (`rows x v.len()`) is expanded via AES-128-CTR from `seed`.
///
/// For multi-row non-trivial widths (`rows >= 2 && v.len() >= 128`), transforms `v` once into
/// `RqNtt` and distributes `(row, col_tile)` work items across all `threads` so small outer
/// commitment ranks (`kappa_b, kappa_d in {5, 6}`) saturate wide multi-core CPUs. For smaller
/// instances, delegates directly to `Mac16Acc`.
/// Parallel matrix-vector product `M * v` for a 64-bit NTT-domain AES-128-CTR PRG matrix and
/// signed `i16` vector `v`.
fn prg_matvec_i16_par(seed: u64, rows: usize, v: &[[i16; D]], threads: usize) -> Vec<Rq> {
    if rows == 0 {
        return Vec::new();
    }
    if v.is_empty() {
        return vec![Rq::zero(); rows];
    }
    let key = Aes128Key::from_seed_ntt(seed);
    let workers = threads.max(1);
    let v_ntt = forward_i16_slice_par(v, workers);
    if workers <= 1 || v.len() < 128 || rows < 2 {
        let mut out = Vec::with_capacity(rows);
        for row_idx in 0..rows {
            let mut acc = RqNttAcc::new();
            for (col, vn) in v_ntt.iter().enumerate() {
                acc.mac(&key.expand_rq_ntt(row_idx, col), vn);
            }
            out.push(acc.finish_rq());
        }
        return out;
    }

    let col_tiles = workers.div_ceil(rows).min(v.len());
    let total_tasks = rows * col_tiles;
    let tile_len = v.len().div_ceil(col_tiles);
    let key_ref = &key;
    let v_ntt_ref = &v_ntt;
    let partials: Vec<RqNtt> = crate::pool::par_map(workers, total_tasks, |task| {
        let row_idx = task / col_tiles;
        let t = task % col_tiles;
        let lo = t * tile_len;
        let hi = (lo + tile_len).min(v_ntt_ref.len());
        let mut acc = RqNttAcc::new();
        for col in lo..hi {
            acc.mac(&key_ref.expand_rq_ntt(row_idx, col), &v_ntt_ref[col]);
        }
        acc.finish_ntt()
    });

    let mut out = Vec::with_capacity(rows);
    for row_idx in 0..rows {
        let mut sum = [F::ZERO; D];
        for t in 0..col_tiles {
            let p = &partials[row_idx * col_tiles + t];
            for k in 0..D {
                sum[k] = sum[k].add(p.0[k]);
            }
        }
        out.push(RqNtt(sum).inverse());
    }
    out
}

/// Expand a `rows x cols` NTT-domain PRG matrix once in parallel (`rows * cols * 512` B).
fn expand_prg_matrix_ntt_par(seed: u64, rows: usize, cols: usize, threads: usize) -> Vec<RqNtt> {
    let total = rows * cols;
    if total == 0 {
        return Vec::new();
    }
    let key = Aes128Key::from_seed_ntt(seed);
    let mut mat = vec![RqNtt::zero(); total];
    let workers = threads.max(1).min(total);
    if workers <= 1 || total < 128 {
        for a in 0..rows {
            for col in 0..cols {
                mat[a * cols + col] = key.expand_rq_ntt(a, col);
            }
        }
        return mat;
    }
    let chunk = crate::pool::split_len(total, workers);
    let key_ref = &key;
    crate::pool::par_chunks_mut(workers, &mut mat, chunk, |idx, dst| {
        let lo = idx * chunk;
        for (off, slot) in dst.iter_mut().enumerate() {
            let flat = lo + off;
            let a = flat / cols;
            let col = flat % cols;
            *slot = key_ref.expand_rq_ntt(a, col);
        }
    });
    mat
}

/// Balanced digit decomposition of every inner commitment `t[i * kappa_a + a]`.
fn t_hat_digits_par(t: &[Rq], log_base: u32, digits: usize, threads: usize) -> Vec<[i16; D]> {
    let mut t_hat = vec![[0i16; D]; t.len() * digits];
    let per = crate::pool::split_len(t.len().max(1), threads.max(1));
    crate::pool::par_chunks_mut(threads.max(1), &mut t_hat, per * digits, |w, dst| {
        for (off, d) in dst.chunks_exact_mut(digits).enumerate() {
            d.copy_from_slice(&decomp::dig_balanced(&t[w * per + off], log_base, digits));
        }
    });
    t_hat
}

/// Small-coefficient witness `y` (`r` chunks of width `m`) in CRT tile form for the products
/// of full-size matrix rows with the witness, or `None` when the kernels are off for this
/// target or `y` is too large for them (callers then use the NTT-domain products).
fn small_witness_tiles(
    y: &[[i16; D]],
    r: usize,
    m: usize,
    threads: usize,
) -> Option<crate::mac16::crt2::SmallWitnessTiles<'_>> {
    if !crate::mac16::crt2::small_witness_kernels_enabled() {
        return None;
    }
    crate::mac16::crt2::SmallWitnessTiles::build_par(y, r, m, threads)
}

/// Column tile width `B_c` for L3-tiled `compute_inner_commit_t_hat[_256]_par` and
/// `compute_cross_terms_from_ntt_par`.
const FOLD_COL_TILE_WIDTH: usize = 256;

/// Column-tiled inner commitment `t_hat` for any 64-bit or 256-bit seeded `Aes128Key`.
/// Expands `A[:, col_lo..col_hi]` into a reusable `kappa_a * tile_cols` L3-resident buffer per
/// tile and accumulates all `r * kappa_a` tasks before running `dig_balanced` once per task.
fn compute_inner_commit_t_hat_tiled_par(
    key: &Aes128Key,
    params: &LevelParams,
    y_ntt: &[RqNtt],
    m: usize,
    tile_cols: usize,
    threads: usize,
) -> Vec<[i16; D]> {
    let r = params.r;
    let kappa_a = params.kappa_a;
    let digits = params.digits;
    let log_base = params.digit_log_base;
    let total_tasks = r * kappa_a;
    let y_len = y_ntt.len();
    let workers = threads.max(1).min(total_tasks);
    let tasks_per = crate::pool::split_len(total_tasks, workers);

    let mut a_tile = vec![RqNtt::zero(); kappa_a * tile_cols];
    let mut accs = vec![RqNttAcc::new(); total_tasks];

    let mut col_lo = 0usize;
    while col_lo < m {
        let col_hi = (col_lo + tile_cols).min(m);
        let len = col_hi - col_lo;
        let tile_total = kappa_a * len;
        let a_slice = &mut a_tile[..tile_total];

        let exp_workers = threads.max(1).min(tile_total);
        if exp_workers <= 1 || tile_total < 128 {
            for a in 0..kappa_a {
                let row_dst = &mut a_slice[a * len..(a + 1) * len];
                for (off, slot) in row_dst.iter_mut().enumerate() {
                    *slot = key.expand_rq_ntt(a, col_lo + off);
                }
            }
        } else {
            let exp_chunk = crate::pool::split_len(tile_total, exp_workers);
            crate::pool::par_chunks_mut(exp_workers, a_slice, exp_chunk, |idx, dst| {
                let lo = idx * exp_chunk;
                let mut a = lo / len;
                let mut off = lo % len;
                for slot in dst.iter_mut() {
                    *slot = key.expand_rq_ntt(a, col_lo + off);
                    off += 1;
                    if off == len {
                        off = 0;
                        a += 1;
                    }
                }
            });
        }

        let a_ref: &[RqNtt] = &a_tile[..tile_total];
        if workers <= 1 || y_len < 128 {
            for (task_idx, acc) in accs.iter_mut().enumerate() {
                let i = task_idx / kappa_a;
                let a = task_idx % kappa_a;
                let lo = i * m;
                let hi = (lo + m).min(y_len);
                let chunk_len = hi.saturating_sub(lo);
                let c_hi = col_hi.min(chunk_len);
                if col_lo < c_hi {
                    let tlen = c_hi - col_lo;
                    acc.mac_slice(&a_ref[a * len..a * len + tlen], &y_ntt[lo + col_lo..lo + c_hi]);
                }
            }
        } else {
            crate::pool::par_chunks_mut(workers, &mut accs, tasks_per, |w, acc_slice| {
                let task_lo = w * tasks_per;
                for (off, acc) in acc_slice.iter_mut().enumerate() {
                    let task_idx = task_lo + off;
                    let i = task_idx / kappa_a;
                    let a = task_idx % kappa_a;
                    let lo = i * m;
                    let hi = (lo + m).min(y_len);
                    let chunk_len = hi.saturating_sub(lo);
                    let c_hi = col_hi.min(chunk_len);
                    if col_lo < c_hi {
                        let tlen = c_hi - col_lo;
                        acc.mac_slice(
                            &a_ref[a * len..a * len + tlen],
                            &y_ntt[lo + col_lo..lo + c_hi],
                        );
                    }
                }
            });
        }

        col_lo = col_hi;
    }

    let mut t_hat = vec![[0i16; D]; params.t_hat_len()];
    let accs_ref = &accs;
    if workers <= 1 || total_tasks < 16 {
        for (task_idx, acc) in accs_ref.iter().enumerate() {
            let d = decomp::dig_balanced(&acc.finish_rq(), log_base, digits);
            t_hat[task_idx * digits..(task_idx + 1) * digits].copy_from_slice(&d);
        }
    } else {
        crate::pool::par_chunks_mut(workers, &mut t_hat, tasks_per * digits, |w, dst_slice| {
            let task_lo = w * tasks_per;
            let count = dst_slice.len() / digits;
            for off in 0..count {
                let d = decomp::dig_balanced(&accs_ref[task_lo + off].finish_rq(), log_base, digits);
                dst_slice[off * digits..(off + 1) * digits].copy_from_slice(&d);
            }
        });
    }
    t_hat
}

/// Compute `t_hat` for all `r` chunks in parallel, caching `A` in NTT domain once across all `r`
/// chunks (`kappa_a * m * 512` B, `14.37 MiB` at 30 MP Level 1) and dropping it immediately.
fn compute_inner_commit_t_hat_par(
    params: &LevelParams,
    y_ntt: &[RqNtt],
    y_small: Option<&crate::mac16::crt2::SmallWitnessTiles<'_>>,
    m: usize,
    threads: usize,
) -> Vec<[i16; D]> {
    let r = params.r;
    let kappa_a = params.kappa_a;
    let digits = params.digits;
    let log_base = params.digit_log_base;
    let total_tasks = r * kappa_a;
    if total_tasks == 0 {
        return Vec::new();
    }
    if let Some(ys) = y_small {
        let key = Aes128Key::from_seed_ntt(params.seed_a);
        let t = crate::mac16::crt2::rows_times_small_witness_par(
            kappa_a,
            ys,
            |a, col| key.expand_rq_ntt(a, col).inverse(),
            threads,
        );
        return t_hat_digits_par(&t, log_base, digits, threads);
    }
    if m > FOLD_COL_TILE_WIDTH && r >= 2 {
        let key = Aes128Key::from_seed_ntt(params.seed_a);
        return compute_inner_commit_t_hat_tiled_par(&key, params, y_ntt, m, FOLD_COL_TILE_WIDTH, threads);
    }
    let a_ntt = expand_prg_matrix_ntt_par(params.seed_a, kappa_a, m, threads);
    let mut t_hat = vec![[0i16; D]; params.t_hat_len()];
    let workers = threads.max(1).min(total_tasks);
    let y_len = y_ntt.len();

    let eval_task = |task_idx: usize, dst: &mut [[i16; D]]| {
        let i = task_idx / kappa_a;
        let a = task_idx % kappa_a;
        let lo = i * m;
        let hi = (lo + m).min(y_len);
        let len = hi.saturating_sub(lo);
        let a_row = &a_ntt[a * m..a * m + len];
        let mut acc = RqNttAcc::new();
        acc.mac_slice(a_row, &y_ntt[lo..lo + len]);
        let d = decomp::dig_balanced(&acc.finish_rq(), log_base, digits);
        dst.copy_from_slice(&d);
    };

    if workers <= 1 || y_len < 128 {
        for task_idx in 0..total_tasks {
            eval_task(task_idx, &mut t_hat[task_idx * digits..(task_idx + 1) * digits]);
        }
        return t_hat;
    }

    let tasks_per = crate::pool::split_len(total_tasks, workers);
    let a_ntt_ref = &a_ntt;
    crate::pool::par_chunks_mut(workers, &mut t_hat, tasks_per * digits, |w, dst_slice| {
        let task_lo = w * tasks_per;
        let count = dst_slice.len() / digits;
        for off in 0..count {
            let task_idx = task_lo + off;
            let i = task_idx / kappa_a;
            let a = task_idx % kappa_a;
            let lo = i * m;
            let hi = (lo + m).min(y_len);
            let len = hi.saturating_sub(lo);
            let a_row = &a_ntt_ref[a * m..a * m + len];
            let mut acc = RqNttAcc::new();
            acc.mac_slice(a_row, &y_ntt[lo..lo + len]);
            let d = decomp::dig_balanced(&acc.finish_rq(), log_base, digits);
            dst_slice[off * digits..(off + 1) * digits].copy_from_slice(&d);
        }
    });
    t_hat
}

/// Compute all three lift inner products `b_lifts[k] = <lifts_phi[k], y>` in one parallel pass
/// reusing precomputed `y_ntt`.
fn compute_three_b_lifts_par(
    lifts_phi: &[Vec<Rq>; JL_LIFTS],
    y_ntt: &[RqNtt],
    threads: usize,
) -> [Rq; JL_LIFTS] {
    let n = y_ntt.len();
    if n == 0 {
        return [Rq::zero(); JL_LIFTS];
    }
    let workers = threads.max(1).min(n);
    if workers <= 1 || n < 128 {
        let mut accs = [RqNttAcc::new(), RqNttAcc::new(), RqNttAcc::new()];
        for col in 0..n {
            let yn = &y_ntt[col];
            accs[0].mac(&RqNtt::forward(&lifts_phi[0][col]), yn);
            accs[1].mac(&RqNtt::forward(&lifts_phi[1][col]), yn);
            accs[2].mac(&RqNtt::forward(&lifts_phi[2][col]), yn);
        }
        return [accs[0].finish_rq(), accs[1].finish_rq(), accs[2].finish_rq()];
    }

    let partials: Vec<[RqNtt; JL_LIFTS]> = crate::pool::par_map_range(workers, n, |lo, hi| {
        let y_sl = &y_ntt[lo..hi];
        let l0 = &lifts_phi[0][lo..hi];
        let l1 = &lifts_phi[1][lo..hi];
        let l2 = &lifts_phi[2][lo..hi];
        let mut a0 = RqNttAcc::new();
        let mut a1 = RqNttAcc::new();
        let mut a2 = RqNttAcc::new();
        for off in 0..y_sl.len() {
            let yn = &y_sl[off];
            a0.mac(&RqNtt::forward(&l0[off]), yn);
            a1.mac(&RqNtt::forward(&l1[off]), yn);
            a2.mac(&RqNtt::forward(&l2[off]), yn);
        }
        [a0.finish_ntt(), a1.finish_ntt(), a2.finish_ntt()]
    });

    let mut sums = [[F::ZERO; D]; JL_LIFTS];
    for p in &partials {
        for k in 0..JL_LIFTS {
            for c in 0..D {
                sums[k][c] = sums[k][c].add(p[k].0[c]);
            }
        }
    }
    [
        RqNtt(sums[0]).inverse(),
        RqNtt(sums[1]).inverse(),
        RqNtt(sums[2]).inverse(),
    ]
}

/// Forward-NTT the non-padding entries `0..y_len` of `phi_chunks` in parallel.
fn forward_phi_chunks_par(phi_chunks: &[Vec<Rq>], y_len: usize, m: usize, threads: usize) -> Vec<RqNtt> {
    let mut flat = Vec::with_capacity(y_len);
    for (i, ch) in phi_chunks.iter().enumerate() {
        let lo = i * m;
        if lo >= y_len {
            break;
        }
        let hi = (lo + m).min(y_len);
        flat.extend_from_slice(&ch[..(hi - lo)]);
    }
    forward_rq_slice_par(&flat, threads)
}

/// Column-tiled cross-terms `h_{ij}` (`0 <= i <= j < r`) from flat NTT slices `phi_ntt` and
/// `y_ntt`, processing `tile_cols` columns across all pairs per pass so the active slice fits L3.
fn compute_cross_terms_from_ntt_tiled_par(
    phi_ntt: &[RqNtt],
    y_ntt: &[RqNtt],
    y_len: usize,
    r: usize,
    m: usize,
    tile_cols: usize,
    threads: usize,
) -> Vec<Rq> {
    let h_count = r * (r + 1) / 2;
    let mut pairs = Vec::with_capacity(h_count);
    for i in 0..r {
        for j in i..r {
            pairs.push((i, j));
        }
    }
    let workers = threads.max(1).min(h_count.max(1));
    let chunk = crate::pool::split_len(h_count, workers);
    let pairs_ref = &pairs;
    let mut accs = vec![RqNttAcc::new(); h_count];

    let mut col_lo = 0usize;
    while col_lo < m {
        let col_hi = (col_lo + tile_cols).min(m);
        if workers <= 1 || m < 32 {
            for (idx, acc) in accs.iter_mut().enumerate() {
                let (i, j) = pairs_ref[idx];
                let lo_j = j * m;
                if lo_j >= y_len {
                    continue;
                }
                let common = (y_len - lo_j).min(m);
                let c_hi = col_hi.min(common);
                if col_lo < c_hi {
                    let lo_i = i * m;
                    if i == j {
                        acc.mac_slice(
                            &phi_ntt[lo_i + col_lo..lo_i + c_hi],
                            &y_ntt[lo_i + col_lo..lo_i + c_hi],
                        );
                    } else {
                        acc.mac_slice(
                            &phi_ntt[lo_i + col_lo..lo_i + c_hi],
                            &y_ntt[lo_j + col_lo..lo_j + c_hi],
                        );
                        acc.mac_slice(
                            &phi_ntt[lo_j + col_lo..lo_j + c_hi],
                            &y_ntt[lo_i + col_lo..lo_i + c_hi],
                        );
                    }
                }
            }
        } else {
            crate::pool::par_chunks_mut(workers, &mut accs, chunk, |w, acc_slice| {
                let lo_pair = w * chunk;
                for (off, acc) in acc_slice.iter_mut().enumerate() {
                    let (i, j) = pairs_ref[lo_pair + off];
                    let lo_j = j * m;
                    if lo_j >= y_len {
                        continue;
                    }
                    let common = (y_len - lo_j).min(m);
                    let c_hi = col_hi.min(common);
                    if col_lo < c_hi {
                        let lo_i = i * m;
                        if i == j {
                            acc.mac_slice(
                                &phi_ntt[lo_i + col_lo..lo_i + c_hi],
                                &y_ntt[lo_i + col_lo..lo_i + c_hi],
                            );
                        } else {
                            acc.mac_slice(
                                &phi_ntt[lo_i + col_lo..lo_i + c_hi],
                                &y_ntt[lo_j + col_lo..lo_j + c_hi],
                            );
                            acc.mac_slice(
                                &phi_ntt[lo_j + col_lo..lo_j + c_hi],
                                &y_ntt[lo_i + col_lo..lo_i + c_hi],
                            );
                        }
                    }
                }
            });
        }
        col_lo = col_hi;
    }

    let mut out = vec![Rq::zero(); h_count];
    let accs_ref = &accs;
    if workers <= 1 || h_count < 16 {
        for (slot, acc) in out.iter_mut().zip(accs_ref.iter()) {
            *slot = acc.finish_rq();
        }
    } else {
        crate::pool::par_chunks_mut(workers, &mut out, chunk, |w, dst_slice| {
            let lo_pair = w * chunk;
            for (off, slot) in dst_slice.iter_mut().enumerate() {
                *slot = accs_ref[lo_pair + off].finish_rq();
            }
        });
    }
    out
}

/// Aggregated row representation consumed by `build_next_relation[_zk]_with_threads`.
enum PhiInput<'a> {
    Chunks(&'a [Vec<Rq>]),
    Flat(&'a [Rq]),
    Ntt(&'a [RqNtt]),
    /// `phi_c` itself (folded elsewhere).
    Folded(&'a [Rq]),
}

/// Fold `phi_c[col] = sum_{i=0}^{r-1} c_i * phi_i[col]` directly from flat NTT-domain `phi_ntt`
/// using batched `RqNttAcc::mac_slice`, executing only `m` inverse NTTs instead of `r * m`
/// scalar ring MACs.
fn fold_phi_c_from_ntt_par(
    phi_ntt: &[RqNtt],
    c_ntt: &[RqNtt],
    r: usize,
    m: usize,
    threads: usize,
) -> Vec<Rq> {
    let mut phi_c = vec![Rq::zero(); m];
    if m == 0 || phi_ntt.is_empty() || r == 0 {
        return phi_c;
    }
    let legacy = crate::rel::use_legacy_l0_flow();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let c_prepped: Option<Vec<crate::rel::l0_kernels::neon_u22::PreppedNttU22>> = if !legacy
        && crate::rel::l0_kernels::a64_l0_use_prepped_u22()
    {
        Some(
            c_ntt
                .iter()
                .take(r)
                .map(crate::rel::l0_kernels::neon_u22::PreppedNttU22::from_ntt)
                .collect(),
        )
    } else {
        None
    };
    let y_len = phi_ntt.len();
    let eval_slice = |col_lo: usize, dst_slice: &mut [Rq]| {
        if !legacy {
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if let Some(ref c_prep) = c_prepped {
                let mut triples: Vec<(
                    &RqNtt,
                    &crate::rel::l0_kernels::neon_u22::PreppedNttU22,
                    &RqNtt,
                )> = Vec::with_capacity(r);
                for (off, dst) in dst_slice.iter_mut().enumerate() {
                    let col = col_lo + off;
                    triples.clear();
                    for (i, c_val) in c_ntt.iter().enumerate().take(r) {
                        let idx = i * m + col;
                        if idx >= y_len {
                            break;
                        }
                        triples.push((c_val, &c_prep[i], &phi_ntt[idx]));
                    }
                    if !triples.is_empty() {
                        *dst = crate::rel::l0_kernels::mac_hybrid_refs_rq(&triples);
                    }
                }
                return;
            }
            let mut pairs: Vec<(&RqNtt, &RqNtt)> = Vec::with_capacity(r);
            for (off, dst) in dst_slice.iter_mut().enumerate() {
                let col = col_lo + off;
                pairs.clear();
                for (i, c_val) in c_ntt.iter().enumerate().take(r) {
                    let idx = i * m + col;
                    if idx >= y_len {
                        break;
                    }
                    pairs.push((c_val, &phi_ntt[idx]));
                }
                if !pairs.is_empty() {
                    *dst = crate::rel::l0_kernels::mac_pairs_rq(&pairs);
                }
            }
            return;
        }
        let mut phi_col: Vec<RqNtt> = Vec::with_capacity(r);
        for (off, dst) in dst_slice.iter_mut().enumerate() {
            let col = col_lo + off;
            phi_col.clear();
            for i in 0..r {
                let idx = i * m + col;
                if idx >= y_len {
                    break;
                }
                phi_col.push(phi_ntt[idx]);
            }
            if !phi_col.is_empty() {
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&c_ntt[..phi_col.len()], &phi_col);
                *dst = acc.finish_rq();
            }
        }
    };
    let workers = threads.max(1).min(m);
    if workers <= 1 || m < 128 {
        eval_slice(0, &mut phi_c);
    } else {
        let chunk = crate::pool::split_len(m, workers);
        crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
            eval_slice(idx * chunk, dst_slice);
        });
    }
    phi_c
}

/// Compute symmetric cross-terms `h_{ij}` (`0 <= i <= j < r`) directly from flat NTT slices
/// `phi_ntt` and `y_ntt`, using L3 column tiling when enabled.
fn compute_cross_terms_from_ntt_par(
    phi_ntt: &[RqNtt],
    y_ntt: &[RqNtt],
    y_len: usize,
    r: usize,
    m: usize,
    threads: usize,
) -> Vec<Rq> {
    debug_assert_eq!(phi_ntt.len(), y_len);
    debug_assert_eq!(y_ntt.len(), y_len);
    if m > FOLD_COL_TILE_WIDTH && r >= 4 {
        return compute_cross_terms_from_ntt_tiled_par(phi_ntt, y_ntt, y_len, r, m, FOLD_COL_TILE_WIDTH, threads);
    }
    let h_count = r * (r + 1) / 2;
    let mut pairs = Vec::with_capacity(h_count);
    for i in 0..r {
        for j in i..r {
            pairs.push((i, j));
        }
    }

    let eval_pair = |i: usize, j: usize| -> Rq {
        let lo_j = j * m;
        if lo_j >= y_len {
            return Rq::zero();
        }
        let lo_i = i * m;
        let common = (y_len - lo_j).min(m);
        let mut acc = RqNttAcc::new();
        if i == j {
            acc.mac_slice(&phi_ntt[lo_i..lo_i + common], &y_ntt[lo_i..lo_i + common]);
        } else {
            acc.mac_slice(&phi_ntt[lo_i..lo_i + common], &y_ntt[lo_j..lo_j + common]);
            acc.mac_slice(&phi_ntt[lo_j..lo_j + common], &y_ntt[lo_i..lo_i + common]);
        }
        acc.finish_rq()
    };

    let workers = threads.max(1).min(h_count.max(1));
    if workers <= 1 || m < 32 {
        return pairs.iter().map(|&(i, j)| eval_pair(i, j)).collect();
    }

    let mut out = vec![Rq::zero(); h_count];
    let chunk = crate::pool::split_len(h_count, workers);
    let pairs_ref = &pairs;
    let eval_ref = &eval_pair;
    crate::pool::par_chunks_mut(workers, &mut out, chunk, |idx, dst_slice| {
        let lo = idx * chunk;
        for (off, slot) in dst_slice.iter_mut().enumerate() {
            let (i, j) = pairs_ref[lo + off];
            *slot = eval_ref(i, j);
        }
    });
    out
}

/// Compute symmetric cross-terms `h_{ij}` (`0 <= i <= j < r`) in row-major upper-triangular order
/// via one-shot `RqNtt` transforms of `phi_chunks` and precomputed `y_ntt`, parallelized over pairs.
fn compute_cross_terms_ntt_par(
    phi_chunks: &[Vec<Rq>],
    y_ntt: &[RqNtt],
    y_small: Option<&crate::mac16::crt2::SmallWitnessTiles<'_>>,
    y_len: usize,
    r: usize,
    m: usize,
    threads: usize,
) -> Vec<Rq> {
    debug_assert!(y_small.is_some() || y_ntt.len() == y_len);
    if let Some(ys) = y_small {
        // g[j * r + i] = <phi_i, y_j> over the columns of chunk j; phi_i counts as zero beyond
        // the length of chunk i, so both products of a pair run over the shorter chunk.
        let chunk_len = |i: usize| y_len.saturating_sub(i * m).min(m);
        let g = crate::mac16::crt2::rows_times_small_witness_par(
            r,
            ys,
            |i, col| if col < chunk_len(i) { phi_chunks[i][col] } else { Rq::zero() },
            threads,
        );
        let mut out = Vec::with_capacity(r * (r + 1) / 2);
        for i in 0..r {
            for j in i..r {
                out.push(if j * m >= y_len {
                    Rq::zero()
                } else if i == j {
                    g[i * r + i]
                } else {
                    g[j * r + i].add(&g[i * r + j])
                });
            }
        }
        return out;
    }
    let phi_ntt = forward_phi_chunks_par(phi_chunks, y_len, m, threads);
    compute_cross_terms_from_ntt_par(&phi_ntt, y_ntt, y_len, r, m, threads)
}

/// Flat-`phi` variant of [`compute_cross_terms_ntt_par`] consuming `phi_flat: &[Rq]` of length
/// `y_len` directly without allocating or copying `r` chunks of width `m`.
fn compute_cross_terms_flat_par(
    phi_flat: &[Rq],
    y_ntt: &[RqNtt],
    y_small: Option<&crate::mac16::crt2::SmallWitnessTiles<'_>>,
    y_len: usize,
    r: usize,
    m: usize,
    threads: usize,
) -> Vec<Rq> {
    debug_assert_eq!(phi_flat.len(), y_len);
    debug_assert!(y_small.is_some() || y_ntt.len() == y_len);
    if let Some(ys) = y_small {
        let g = crate::mac16::crt2::rows_times_small_witness_par(
            r,
            ys,
            |i, col| {
                let idx = i * m + col;
                if idx < y_len {
                    phi_flat[idx]
                } else {
                    Rq::zero()
                }
            },
            threads,
        );
        let mut out = Vec::with_capacity(r * (r + 1) / 2);
        for i in 0..r {
            for j in i..r {
                out.push(if j * m >= y_len {
                    Rq::zero()
                } else if i == j {
                    g[i * r + i]
                } else {
                    g[j * r + i].add(&g[i * r + j])
                });
            }
        }
        return out;
    }
    let phi_ntt = crate::mac16::forward_rq_slice_par(phi_flat, threads);
    compute_cross_terms_from_ntt_par(&phi_ntt, y_ntt, y_len, r, m, threads)
}

/// Maximum chunk count `r` for exact `i32` accumulation in [`fold_z_par`]: every challenge has
/// coefficients in `{-2, ..., 2}` (`||c||_1 <= 128`) and every witness entry satisfies
/// `|y| <= 32_768`, so one chunk adds at most `128 * 32_768 = 4_194_304` and `r <= 511` stays
/// strictly within `[-i32::MAX, i32::MAX]`.
#[cfg(target_arch = "x86_64")]
const FOLD_Z_I32_MAX_CHUNKS: usize = (i32::MAX as usize) / (128 * 32_768);

/// Batch size for expanding `[-s, s]` into L1D (`8 * 512 B = 4 KiB`) before unaligned negacyclic
/// window loads in [`fold_z_par`], avoiding store-to-load forwarding stalls.
#[cfg(target_arch = "x86_64")]
const FOLD_Z_I16_X86_BATCH: usize = 8;

/// Public challenge `c in {-2, -1, 0, 1, 2}^64` partitioned by non-zero coefficient value for
/// addition/subtraction-only SIMD negacyclic folding.
#[cfg(target_arch = "x86_64")]
struct IndexedFoldChallenge {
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
impl IndexedFoldChallenge {
    fn from_coeffs(coeffs: &[i8; D]) -> Option<Self> {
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
        for (a, &ca) in coeffs.iter().enumerate() {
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

/// AVX-512F `i32` batch kernel for [`fold_z_par`]: expands `s_batch` (`[i16; 64]`) into signed
/// `[-s, s]` in `fext_buf` (`[i32; 128]`), then accumulates `acc[b] += ic * s_batch[b]` using 4
/// ZMMs (`64 x i32`) per polynomial.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn fold_batch_i16_avx512f(
    ic: &IndexedFoldChallenge,
    s_batch: &[[i16; D]],
    acc_batch: &mut [[i32; D]],
    fext_buf: &mut [[i32; 2 * D]],
) {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm512_add_epi32, _mm512_cvtepi16_epi32, _mm512_loadu_si512,
        _mm512_setzero_si512, _mm512_slli_epi32, _mm512_storeu_si512, _mm512_sub_epi32,
    };
    let n = s_batch.len();
    debug_assert_eq!(acc_batch.len(), n);
    debug_assert_eq!(fext_buf.len(), n);

    let zero = _mm512_setzero_si512();
    for (s, fext) in s_batch.iter().zip(fext_buf.iter_mut()) {
        let sp = s.as_ptr();
        let dp = fext.as_mut_ptr();
        for g in 0..4 {
            let v = _mm512_cvtepi16_epi32(_mm256_loadu_si256(sp.add(16 * g) as *const _));
            _mm512_storeu_si512(dp.add(D + 16 * g) as *mut _, v);
            _mm512_storeu_si512(dp.add(16 * g) as *mut _, _mm512_sub_epi32(zero, v));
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
            p1_0 = _mm512_add_epi32(p1_0, _mm512_loadu_si512(p as *const _));
            p1_1 = _mm512_add_epi32(p1_1, _mm512_loadu_si512(p.add(16) as *const _));
            p1_2 = _mm512_add_epi32(p1_2, _mm512_loadu_si512(p.add(32) as *const _));
            p1_3 = _mm512_add_epi32(p1_3, _mm512_loadu_si512(p.add(48) as *const _));
        }
        for &a in neg1 {
            let p = base_ptr.add(D - a as usize);
            p1_0 = _mm512_sub_epi32(p1_0, _mm512_loadu_si512(p as *const _));
            p1_1 = _mm512_sub_epi32(p1_1, _mm512_loadu_si512(p.add(16) as *const _));
            p1_2 = _mm512_sub_epi32(p1_2, _mm512_loadu_si512(p.add(32) as *const _));
            p1_3 = _mm512_sub_epi32(p1_3, _mm512_loadu_si512(p.add(48) as *const _));
        }

        let mut p2_0 = zero;
        let mut p2_1 = zero;
        let mut p2_2 = zero;
        let mut p2_3 = zero;
        for &a in pos2 {
            let p = base_ptr.add(D - a as usize);
            p2_0 = _mm512_add_epi32(p2_0, _mm512_loadu_si512(p as *const _));
            p2_1 = _mm512_add_epi32(p2_1, _mm512_loadu_si512(p.add(16) as *const _));
            p2_2 = _mm512_add_epi32(p2_2, _mm512_loadu_si512(p.add(32) as *const _));
            p2_3 = _mm512_add_epi32(p2_3, _mm512_loadu_si512(p.add(48) as *const _));
        }
        for &a in neg2 {
            let p = base_ptr.add(D - a as usize);
            p2_0 = _mm512_sub_epi32(p2_0, _mm512_loadu_si512(p as *const _));
            p2_1 = _mm512_sub_epi32(p2_1, _mm512_loadu_si512(p.add(16) as *const _));
            p2_2 = _mm512_sub_epi32(p2_2, _mm512_loadu_si512(p.add(32) as *const _));
            p2_3 = _mm512_sub_epi32(p2_3, _mm512_loadu_si512(p.add(48) as *const _));
        }

        let d0 = _mm512_add_epi32(p1_0, _mm512_slli_epi32::<1>(p2_0));
        let d1 = _mm512_add_epi32(p1_1, _mm512_slli_epi32::<1>(p2_1));
        let d2 = _mm512_add_epi32(p1_2, _mm512_slli_epi32::<1>(p2_2));
        let d3 = _mm512_add_epi32(p1_3, _mm512_slli_epi32::<1>(p2_3));

        let ap = acc.as_mut_ptr();
        _mm512_storeu_si512(
            ap as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap as *const _), d0),
        );
        _mm512_storeu_si512(
            ap.add(16) as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap.add(16) as *const _), d1),
        );
        _mm512_storeu_si512(
            ap.add(32) as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap.add(32) as *const _), d2),
        );
        _mm512_storeu_si512(
            ap.add(48) as *mut _,
            _mm512_add_epi32(_mm512_loadu_si512(ap.add(48) as *const _), d3),
        );
    }
}

/// AVX2 `i32` batch kernel for [`fold_z_par`]: same `[-s, s]` negacyclic window formulation in
/// two 32-coefficient half-passes (4 + 4 YMMs live per half, zero register spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_batch_i16_avx2(
    ic: &IndexedFoldChallenge,
    s_batch: &[[i16; D]],
    acc_batch: &mut [[i32; D]],
    fext_buf: &mut [[i32; 2 * D]],
) {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_cvtepi16_epi32, _mm256_loadu_si256, _mm256_setzero_si256,
        _mm256_slli_epi32, _mm256_storeu_si256, _mm256_sub_epi32, _mm_loadu_si128,
    };
    let n = s_batch.len();
    debug_assert_eq!(acc_batch.len(), n);
    debug_assert_eq!(fext_buf.len(), n);

    let zero = _mm256_setzero_si256();
    for (s, fext) in s_batch.iter().zip(fext_buf.iter_mut()) {
        let sp = s.as_ptr();
        let dp = fext.as_mut_ptr();
        for g in 0..8 {
            let v = _mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(8 * g) as *const _));
            _mm256_storeu_si256(dp.add(D + 8 * g) as *mut _, v);
            _mm256_storeu_si256(dp.add(8 * g) as *mut _, _mm256_sub_epi32(zero, v));
        }
    }

    let pos1 = &ic.pos1[..ic.n_pos1];
    let neg1 = &ic.neg1[..ic.n_neg1];
    let pos2 = &ic.pos2[..ic.n_pos2];
    let neg2 = &ic.neg2[..ic.n_neg2];

    for (fext, acc) in fext_buf.iter().zip(acc_batch.iter_mut()) {
        let base_ptr = fext.as_ptr();
        let ap = acc.as_mut_ptr();
        for half in 0..2 {
            let h_off = half * 32;
            let mut p1_0 = zero;
            let mut p1_1 = zero;
            let mut p1_2 = zero;
            let mut p1_3 = zero;
            for &a in pos1 {
                let p = base_ptr.add(D - a as usize + h_off);
                p1_0 = _mm256_add_epi32(p1_0, _mm256_loadu_si256(p as *const _));
                p1_1 = _mm256_add_epi32(p1_1, _mm256_loadu_si256(p.add(8) as *const _));
                p1_2 = _mm256_add_epi32(p1_2, _mm256_loadu_si256(p.add(16) as *const _));
                p1_3 = _mm256_add_epi32(p1_3, _mm256_loadu_si256(p.add(24) as *const _));
            }
            for &a in neg1 {
                let p = base_ptr.add(D - a as usize + h_off);
                p1_0 = _mm256_sub_epi32(p1_0, _mm256_loadu_si256(p as *const _));
                p1_1 = _mm256_sub_epi32(p1_1, _mm256_loadu_si256(p.add(8) as *const _));
                p1_2 = _mm256_sub_epi32(p1_2, _mm256_loadu_si256(p.add(16) as *const _));
                p1_3 = _mm256_sub_epi32(p1_3, _mm256_loadu_si256(p.add(24) as *const _));
            }

            let mut p2_0 = zero;
            let mut p2_1 = zero;
            let mut p2_2 = zero;
            let mut p2_3 = zero;
            for &a in pos2 {
                let p = base_ptr.add(D - a as usize + h_off);
                p2_0 = _mm256_add_epi32(p2_0, _mm256_loadu_si256(p as *const _));
                p2_1 = _mm256_add_epi32(p2_1, _mm256_loadu_si256(p.add(8) as *const _));
                p2_2 = _mm256_add_epi32(p2_2, _mm256_loadu_si256(p.add(16) as *const _));
                p2_3 = _mm256_add_epi32(p2_3, _mm256_loadu_si256(p.add(24) as *const _));
            }
            for &a in neg2 {
                let p = base_ptr.add(D - a as usize + h_off);
                p2_0 = _mm256_sub_epi32(p2_0, _mm256_loadu_si256(p as *const _));
                p2_1 = _mm256_sub_epi32(p2_1, _mm256_loadu_si256(p.add(8) as *const _));
                p2_2 = _mm256_sub_epi32(p2_2, _mm256_loadu_si256(p.add(16) as *const _));
                p2_3 = _mm256_sub_epi32(p2_3, _mm256_loadu_si256(p.add(24) as *const _));
            }

            let d0 = _mm256_add_epi32(p1_0, _mm256_slli_epi32::<1>(p2_0));
            let d1 = _mm256_add_epi32(p1_1, _mm256_slli_epi32::<1>(p2_1));
            let d2 = _mm256_add_epi32(p1_2, _mm256_slli_epi32::<1>(p2_2));
            let d3 = _mm256_add_epi32(p1_3, _mm256_slli_epi32::<1>(p2_3));

            let dst = ap.add(h_off);
            _mm256_storeu_si256(
                dst as *mut _,
                _mm256_add_epi32(_mm256_loadu_si256(dst as *const _), d0),
            );
            _mm256_storeu_si256(
                dst.add(8) as *mut _,
                _mm256_add_epi32(_mm256_loadu_si256(dst.add(8) as *const _), d1),
            );
            _mm256_storeu_si256(
                dst.add(16) as *mut _,
                _mm256_add_epi32(_mm256_loadu_si256(dst.add(16) as *const _), d2),
            );
            _mm256_storeu_si256(
                dst.add(24) as *mut _,
                _mm256_add_epi32(_mm256_loadu_si256(dst.add(24) as *const _), d3),
            );
        }
    }
}

/// Parallel response folding `z[col] = sum_{i=0}^{r-1} challenges[i] * y[i*m + col]` over `Z`.
fn fold_z_par<C: FoldChallenge + Sync>(
    y: &[[i16; D]],
    challenges: &[C],
    r: usize,
    m: usize,
    threads: usize,
) -> Vec<[i64; D]> {
    let mut z = vec![[0i64; D]; m];
    if m == 0 || y.is_empty() {
        return z;
    }
    #[cfg(target_arch = "x86_64")]
    let workers = threads.max(1).min(m);

    #[cfg(target_arch = "x86_64")]
    if r <= FOLD_Z_I32_MAX_CHUNKS {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let use_avx512f = crate::simd::avx512_allowed();
        #[cfg(any(
            feature = "no-avx512",
            all(target_feature = "avx2", not(target_feature = "avx512f"))
        ))]
        let use_avx512f = false;
        let use_avx2 = crate::simd::avx2_allowed();
        if use_avx512f || use_avx2 {
            if let Some(indexed) = challenges
                .iter()
                .take(r)
                .map(|c| c.as_small_coeffs().and_then(IndexedFoldChallenge::from_coeffs))
                .collect::<Option<Vec<_>>>()
            {
                // Keep per-slice `acc32` (<= 32 KiB) and `fext_buf` (4 KiB) in L1/L2 cache.
                let chunk_m = crate::pool::split_len(m, workers).clamp(1, 128);
                let indexed_ref = &indexed;
                let run_slice = |col_lo: usize, z_slice: &mut [[i64; D]]| {
                    let len = z_slice.len();
                    let col_hi = col_lo + len;
                    let mut acc32 = vec![[0i32; D]; len];
                    let mut fext_buf = [[0i32; 2 * D]; FOLD_Z_I16_X86_BATCH];
                    for (i, ic) in indexed_ref.iter().enumerate() {
                        let chunk_base = i * m;
                        let src_lo = chunk_base + col_lo;
                        if src_lo >= y.len() {
                            break;
                        }
                        let src_hi = (chunk_base + col_hi).min(y.len());
                        let active = src_hi - src_lo;
                        let y_slice = &y[src_lo..src_hi];
                        let mut b0 = 0usize;
                        while b0 < active {
                            let blen = (active - b0).min(FOLD_Z_I16_X86_BATCH);
                            #[cfg(all(
                                not(feature = "no-avx512"),
                                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                            ))]
                            if use_avx512f {
                                // SAFETY: `avx512_allowed()` verified AVX-512F and tier policy.
                                unsafe {
                                    fold_batch_i16_avx512f(
                                        ic,
                                        &y_slice[b0..b0 + blen],
                                        &mut acc32[b0..b0 + blen],
                                        &mut fext_buf[..blen],
                                    );
                                }
                                b0 += blen;
                                continue;
                            }
                            // SAFETY: `use_avx2` verified AVX2 support.
                            unsafe {
                                fold_batch_i16_avx2(
                                    ic,
                                    &y_slice[b0..b0 + blen],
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
                };
                if workers <= 1 || m < 128 {
                    for (idx, z_slice) in z.chunks_mut(chunk_m).enumerate() {
                        run_slice(idx * chunk_m, z_slice);
                    }
                } else {
                    crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
                        run_slice(idx * chunk_m, z_slice);
                    });
                }
                return z;
            }
        }
    }

    fold_z_par_scalar(y, challenges, r, m, threads, &mut z);
    z
}

fn fold_z_par_scalar<C: FoldChallenge + Sync>(
    y: &[[i16; D]],
    challenges: &[C],
    r: usize,
    m: usize,
    threads: usize,
    z: &mut [[i64; D]],
) {
    let workers = threads.max(1).min(m);
    if workers <= 1 || m < 128 {
        for i in 0..r {
            let lo = i * m;
            let hi = (lo + m).min(y.len());
            if lo < hi {
                let c = challenges[i];
                for (col, s) in y[lo..hi].iter().enumerate() {
                    c.mac_signed_i16_into(s, &mut z[col]);
                }
            }
        }
        return;
    }

    let chunk = crate::pool::split_len(m, workers);
    crate::pool::par_chunks_mut(workers, z, chunk, |idx, z_slice| {
        let col_lo = idx * chunk;
        let col_hi = col_lo + z_slice.len();
        for i in 0..r {
            let chunk_base = i * m;
            let src_lo = chunk_base + col_lo;
            if src_lo >= y.len() {
                break;
            }
            let src_hi = (chunk_base + col_hi).min(y.len());
            let c = challenges[i];
            for (dst, s) in z_slice.iter_mut().zip(y[src_lo..src_hi].iter()) {
                c.mac_signed_i16_into(s, dst);
            }
        }
    });
}

fn default_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Build the target relation `R_out` from public inputs, proof commitments, aggregated row
/// `(phi_chunks, b_agg)`, and folding challenges `c`. Called identically by prover and verifier.
#[allow(clippy::too_many_arguments)]
fn build_next_relation_with_threads<C: FoldChallenge + Sync>(
    params: &LevelParams,
    m: usize,
    u1: &[Rq],
    u2: &[Rq],
    phi: PhiInput<'_>,
    b_agg: &Rq,
    challenges: &[C],
    threads: usize,
) -> LinearRelation {
    let r = params.r;
    let digits = params.digits;
    let log_base = params.digit_log_base;
    let z_parts = params.z_parts();
    let t_hat_len = params.t_hat_len();
    let h_hat_len = params.h_hat_len();

    let z0_off = 0usize;
    let z1_off = m;
    let t_off = z_parts * m;
    let h_off = t_off + t_hat_len;
    let num_vars = h_off + h_hat_len;

    let c_rq: Vec<Rq> = challenges.iter().map(FoldChallenge::to_rq).collect();
    let mut rows = Vec::with_capacity(params.next_row_count());

    // 1. B * t_hat == u1 (kappa_b rows)
    for a in 0..params.kappa_b {
        rows.push(LinearRow::new(
            vec![RowTerm::PrgMatrixRow {
                seed: params.seed_b,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: t_off,
                len: t_hat_len,
                scale: F::ONE,
            }],
            u1[a],
        ));
    }

    // 2. D * h_hat == u2 (kappa_d rows)
    for a in 0..params.kappa_d {
        rows.push(LinearRow::new(
            vec![RowTerm::PrgMatrixRow {
                seed: params.seed_d,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: h_off,
                len: h_hat_len,
                scale: F::ONE,
            }],
            u2[a],
        ));
    }

    // 3. A * (z0 [+ b_z * z1]) - sum_i c_i * G(t_hat_i) == 0 (kappa_a rows)
    for a in 0..params.kappa_a {
        let mut terms = Vec::with_capacity(2);
        if let Some(bz) = params.split_base {
            terms.push(RowTerm::PrgMatrixRowSplit {
                seed: params.seed_a,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset0: z0_off,
                offset1: z1_off,
                len: m,
                scale1: i64_to_f(bz),
            });
        } else {
            terms.push(RowTerm::PrgMatrixRow {
                seed: params.seed_a,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: z0_off,
                len: m,
                scale: F::ONE,
            });
        }
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| {
                let off = t_off + (i * params.kappa_a + a) * digits;
                (off, neg_rq(&c_rq[i]))
            })
            .collect();
        terms.push(RowTerm::GadgetWeighted { log_base, digits, entries });
        rows.push(LinearRow::new(terms, Rq::zero()));
    }

    // 4. sum_i G(h_hat_{ii}) == b_agg (1 row)
    let one = rq_one();
    let diag_entries: Vec<(usize, Rq)> = (0..r)
        .map(|i| (h_off + pair_index(r, i, i) * digits, one))
        .collect();
    rows.push(LinearRow::new(
        vec![RowTerm::GadgetWeighted { log_base, digits, entries: diag_entries }],
        *b_agg,
    ));

    // 5. sum_i c_i <phi_i, z0 [+ b_z * z1]>
    //    - sum_i c_i^2 G(h_hat_{ii}) - sum_{i<j} c_i c_j G(h_hat_{ij}) == 0 (1 row)
    let c_ntt: Vec<RqNtt> = c_rq.iter().map(RqNtt::forward).collect();
    let phi_c = fold_phi_c_from_input(phi, challenges, &c_ntt, r, m, threads);

    let mut cross_entries = Vec::with_capacity(params.h_count());
    for i in 0..r {
        let c_sq_neg = neg_rq(&c_ntt[i].mul(&c_ntt[i]).inverse());
        cross_entries.push((h_off + pair_index(r, i, i) * digits, c_sq_neg));
        for j in (i + 1)..r {
            let c_ij_neg = neg_rq(&c_ntt[i].mul(&c_ntt[j]).inverse());
            cross_entries.push((h_off + pair_index(r, i, j) * digits, c_ij_neg));
        }
    }

    let mut row5_terms = Vec::with_capacity(2);
    if let Some(bz) = params.split_base {
        row5_terms.push(RowTerm::DenseScaledSplit {
            offset0: z0_off,
            offset1: z1_off,
            scale1: i64_to_f(bz),
            coeffs: phi_c,
        });
    } else {
        row5_terms.push(RowTerm::DenseScaled {
            offset: z0_off,
            scale: F::ONE,
            coeffs: phi_c,
        });
    }
    row5_terms.push(RowTerm::GadgetWeighted {
        log_base,
        digits,
        entries: cross_entries,
    });
    rows.push(LinearRow::new(row5_terms, Rq::zero()));

    LinearRelation {
        num_vars,
        beta_l2: params.beta_out,
        rows,
        ct_rows: Vec::new(),
    }
}

/// Per-step prover timing breakdown for one non-terminal fold level (in seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct FoldProveStepTimings {
    pub t_hat_s: f64,
    pub u1_s: f64,
    pub jl_proj_s: f64,
    pub jl_lifts_s: f64,
    pub b_lifts_s: f64,
    pub agg_s: f64,
    pub h_cross_s: f64,
    pub u2_s: f64,
    pub z_fold_s: f64,
    pub next_rel_s: f64,
    pub total_s: f64,
}

/// Per-step verifier timing breakdown for one non-terminal fold level (in seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct FoldVerifyStepTimings {
    pub jl_check_s: f64,
    pub jl_lifts_s: f64,
    pub jl_lifts_map_s: f64,
    pub jl_lifts_ct_s: f64,
    pub agg_s: f64,
    pub next_rel_s: f64,
    pub total_s: f64,
}

/// Detailed per-phase prover timing breakdown for one HVZK fold level (`l = 1..=6`, in seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct ZkFoldProveStepTimings {
    pub header_s: f64,
    pub t_hat_s: f64,
    pub masks_u1_s: f64,
    pub blind_sample_s: f64,
    pub jl_gauss_s: f64,
    pub jl_commit_s: f64,
    pub jl_proj_s: f64,
    pub jl_total_s: f64,
    pub sign_schnorr_s: f64,
    pub sc_norm_s: f64,
    pub lifts_prep_s: f64,
    pub lifts_alloc_s: f64,
    pub jl_lifts_map_s: f64,
    pub jl_lifts_ct_s: f64,
    pub y_ntt_drop_s: f64,
    pub b_lifts_s: f64,
    pub agg_s: f64,
    pub h_cross_s: f64,
    pub u2_s: f64,
    pub z_fold_s: f64,
    pub next_rel_s: f64,
    pub total_s: f64,
}

/// Detailed per-phase prover timing breakdown for the amortized ZK terminal (Level 7, in seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct ZkTerminalProveTimings {
    pub prep_expand_s: f64,
    pub t_fixed_s: f64,
    pub blind_sample_s: f64,
    pub jl_gauss_s: f64,
    pub jl_commit_s: f64,
    pub jl_proj_s: f64,
    pub jl_total_s: f64,
    pub sign_schnorr_s: f64,
    pub sc_norm_s: f64,
    pub jl_lifts_map_s: f64,
    pub jl_lifts_ct_s: f64,
    pub b_lifts_s: f64,
    pub agg_s: f64,
    pub h_mu_s: f64,
    pub rej1_s1_wall_s: f64,
    /// Time from the start of step 1 to the first try (sampler construction).
    pub rej1_s1_setup_s: f64,
    /// Wall time of the step-1 try loop.
    pub rej1_s1_loop_s: f64,
    pub rej1_s1_gauss_s: f64,
    pub rej1_s1_ntt_matvec_s: f64,
    pub rej1_s1_shift_rej_s: f64,
    pub rej1_s2_wall_s: f64,
    pub rej1_s2_gauss_s: f64,
    pub rej1_s2_ntt_matvec_s: f64,
    pub rej1_s2_shift_rej_s: f64,
    pub total_s: f64,
}

/// Detailed per-phase verifier timing breakdown for the amortized ZK terminal (Level 7, in seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct ZkTerminalVerifyTimings {
    pub checks_s: f64,
    pub sc_norm_s: f64,
    pub jl_lifts_map_s: f64,
    pub jl_lifts_ct_s: f64,
    pub agg_s: f64,
    pub matvec_t_s: f64,
    pub matvec_mu_s: f64,
    pub total_s: f64,
}

/// Fallible non-terminal fold prover parameterized by an arbitrary challenge sampler and thread count,
/// optionally populating per-step wall-clock timings.
#[allow(clippy::too_many_arguments)]
fn try_prove_fold_inner<C, S>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
    binding: RelationBinding,
    step_timings: Option<&mut FoldProveStepTimings>,
) -> Option<(LevelProof, LinearRelation, Vec<[i16; D]>)>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    assert!(!params.zk, "non-ZK prove_fold requires params.zk == false");
    assert!(params.is_valid(), "invalid LevelParams");
    assert_eq!(y.len(), rel.num_vars, "witness length must match rel.num_vars");

    let total_t0 = Instant::now();
    let threads = threads.max(1);
    let r = params.r;
    let m = params.chunk_width(rel.num_vars);
    absorb_level_header(tr, rel, params, binding);

    // 1. Transform witness y once into NTT domain (reused by t_hat, b_lifts, h_cross)
    //    and compute inner commitments t_i = A * s_i with cached A_ntt (dropped immediately).
    let t0 = Instant::now();
    let mut y_ntt = forward_i16_slice_par(y, threads);
    let y_small = small_witness_tiles(y, r, m, threads);
    let t_hat = compute_inner_commit_t_hat_par(params, &y_ntt, y_small.as_ref(), m, threads);
    let t_hat_s = t0.elapsed().as_secs_f64();

    // 2. Outer commitment u1 = B * t_hat and absorb u1.
    let t0 = Instant::now();
    let u1 = prg_matvec_i16_par(params.seed_b, params.kappa_b, &t_hat, threads);
    absorb_rq_slice(tr, b"fold-u1", &u1);
    let u1_s = t0.elapsed().as_secs_f64();

    // 3. Two independent JL projections with u8 nonce retry; absorb (nonces, p_jl).
    let t0 = Instant::now();
    let jl_seeds = [
        squeeze_seed32(tr, b"jl-seed-0"),
        squeeze_seed32(tr, b"jl-seed-1"),
    ];
    let (nonces, p_jl) = jl::project_two_maps_with_retry_threads(&jl_seeds, y, rel.beta_l2, threads)?;
    absorb_jl_pair(tr, nonces, &p_jl);
    let jl_proj_s = t0.elapsed().as_secs_f64();

    // 4. Three constant-term lifts over both JL maps (and any incoming ct_rows).
    let t0 = Instant::now();
    let omegas = squeeze_omegas(tr);
    let ct_weights = squeeze_ct_weights(tr, rel.ct_rows.len());
    let mut lifts_phi = jl::aggregate_two_maps_three_lifts_with_threads(
        &jl_seeds,
        nonces,
        &omegas,
        rel.num_vars,
        threads,
    );
    for k in 0..JL_LIFTS {
        for (ct_row, &w) in rel.ct_rows.iter().zip(ct_weights[k].iter()) {
            ct_row.accumulate_scalar_into(w, &mut lifts_phi[k]);
        }
    }
    let jl_lifts_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let b_lifts = compute_three_b_lifts_par(&lifts_phi, &y_ntt, threads);
    absorb_rq_slice(tr, b"fold-b-lifts", &b_lifts);
    let b_lifts_s = t0.elapsed().as_secs_f64();
    // The cross terms read the witness from the CRT tiles when those exist.
    if y_small.is_some() {
        y_ntt = Vec::new();
    }

    // 5. Full-ring aggregation of all incoming ring rows + the three lifts.
    let t0 = Instant::now();
    let alpha = squeeze_rq_vec(tr, b"fold-alpha", rel.rows.len() + JL_LIFTS);
    let use_phi_ntt = y_small.is_none();
    let (phi_chunks, phi_ntt_opt, b_agg) = if use_phi_ntt {
        let (pn, b) = rel.aggregate_with_lifts_to_ntt_with_threads(&lifts_phi, &b_lifts, &alpha, threads);
        (Vec::new(), Some(pn), b)
    } else {
        let (pc, b) =
            rel.aggregate_with_lifts_with_threads(&lifts_phi, &b_lifts, &alpha, r, m, threads);
        (pc, None, b)
    };
    drop(lifts_phi);
    let agg_s = t0.elapsed().as_secs_f64();

    // 6. Symmetric linear cross-terms h_{ij} (0 <= i <= j < r), decomposition h_hat, u2 = D * h_hat.
    let t0 = Instant::now();
    let h_polys = if let Some(ref phi_ntt) = phi_ntt_opt {
        compute_cross_terms_from_ntt_par(phi_ntt, &y_ntt, y.len(), r, m, threads)
    } else {
        compute_cross_terms_ntt_par(&phi_chunks, &y_ntt, y_small.as_ref(), y.len(), r, m, threads)
    };
    drop(y_small);
    drop(y_ntt);
    let mut h_hat = Vec::with_capacity(params.h_hat_len());
    for h_ij in &h_polys {
        let digits = decomp::dig_balanced(h_ij, params.digit_log_base, params.digits);
        h_hat.extend_from_slice(&digits);
    }
    let h_cross_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let u2 = prg_matvec_i16_par(params.seed_d, params.kappa_d, &h_hat, threads);
    absorb_rq_slice(tr, b"fold-u2", &u2);
    let u2_s = t0.elapsed().as_secs_f64();

    // 7. Draw folding challenges c_0..c_{r-1} and fold z = sum_i c_i * s_i over Z.
    let t0 = Instant::now();
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }
    let z = fold_z_par(y, &challenges, r, m, threads);

    // 8. Assemble outgoing witness y_next = (z_parts, t_hat, h_hat).
    let mut y_next = Vec::with_capacity(params.next_witness_len(rel.num_vars));
    match params.split_base {
        Some(base) => {
            let mut z0_vec = Vec::with_capacity(m);
            let mut z1_vec = Vec::with_capacity(m);
            for poly in &z {
                let (z0, z1) = decomp::try_split_z(poly, base)?;
                z0_vec.push(z0);
                z1_vec.push(z1);
            }
            y_next.extend_from_slice(&z0_vec);
            y_next.extend_from_slice(&z1_vec);
        }
        None => {
            for poly in &z {
                let mut narrow = [0i16; D];
                for k in 0..D {
                    narrow[k] = i16::try_from(poly[k]).ok()?;
                }
                y_next.push(narrow);
            }
        }
    }
    y_next.extend_from_slice(&t_hat);
    y_next.extend_from_slice(&h_hat);
    let z_fold_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let phi_in = match phi_ntt_opt.as_deref() {
        Some(pn) => PhiInput::Ntt(pn),
        None => PhiInput::Chunks(&phi_chunks),
    };
    let next_rel = build_next_relation_with_threads(
        params,
        m,
        &u1,
        &u2,
        phi_in,
        &b_agg,
        &challenges,
        threads,
    );
    let next_rel_s = t0.elapsed().as_secs_f64();

    if let Some(st) = step_timings {
        *st = FoldProveStepTimings {
            t_hat_s,
            u1_s,
            jl_proj_s,
            jl_lifts_s,
            b_lifts_s,
            agg_s,
            h_cross_s,
            u2_s,
            z_fold_s,
            next_rel_s,
            total_s: total_t0.elapsed().as_secs_f64(),
        };
    }

    let proof = LevelProof { nonces, u1, p_jl, b_lifts, u2 };
    Some((proof, next_rel, y_next))
}

/// Fallible non-terminal fold prover parameterized by an arbitrary challenge sampler and thread count.
///
/// Parallelizes inner commitments `t_i = A * s_i`, outer commitments `u1`/`u2`, JL projections
/// and lifts, row aggregation, and cross-terms `h_{ij}` while remaining bit-identical across
/// thread counts `>= 1`.
pub fn try_prove_fold_with_sampler_threads<C, S>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
    sampler: S,
    threads: usize,
) -> Option<(LevelProof, LinearRelation, Vec<[i16; D]>)>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    try_prove_fold_inner(
        rel,
        y,
        params,
        tr,
        sampler,
        threads,
        RelationBinding::FullRelation { level_idx: 0 },
        None,
    )
}

/// Fallible non-terminal fold prover parameterized by an arbitrary challenge sampler.
pub fn try_prove_fold_with_sampler<C, S>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
    sampler: S,
) -> Option<(LevelProof, LinearRelation, Vec<[i16; D]>)>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    try_prove_fold_with_sampler_threads(rel, y, params, tr, sampler, default_threads())
}

/// Non-terminal fold prover parameterized by an arbitrary challenge sampler.
///
/// Panics if `try_prove_fold_with_sampler` aborts (JL nonce exhaustion or response overflow).
pub fn prove_fold_with_sampler<C, S>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
    sampler: S,
) -> (LevelProof, LinearRelation, Vec<[i16; D]>)
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    try_prove_fold_with_sampler(rel, y, params, tr, sampler)
        .expect("prove_fold aborted: JL projection retry or response split failed")
}

/// Fallible non-terminal fold prover using `default_challenge_sampler`.
pub fn try_prove_fold(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
) -> Option<(LevelProof, LinearRelation, Vec<[i16; D]>)> {
    try_prove_fold_with_sampler(rel, y, params, tr, default_challenge_sampler)
}

/// Non-terminal fold prover using `default_challenge_sampler` with explicit thread count.
pub fn prove_fold_with_threads(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
    threads: usize,
) -> (LevelProof, LinearRelation, Vec<[i16; D]>) {
    try_prove_fold_with_sampler_threads(rel, y, params, tr, default_challenge_sampler, threads)
        .expect("prove_fold aborted: JL projection retry or response split failed")
}

/// Non-terminal fold prover using `default_challenge_sampler`.
pub fn prove_fold(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    tr: &mut Transcript,
) -> (LevelProof, LinearRelation, Vec<[i16; D]>) {
    prove_fold_with_sampler(rel, y, params, tr, default_challenge_sampler)
}

#[allow(clippy::too_many_arguments)]
fn verify_fold_inner<C, S>(
    rel: &LinearRelation,
    params: &LevelParams,
    proof: &LevelProof,
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
    binding: RelationBinding,
    cache: Option<&PrgMatrixCache>,
    step_timings: Option<&mut FoldVerifyStepTimings>,
) -> Option<LinearRelation>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    let total_t0 = Instant::now();
    if params.zk || !params.is_valid() {
        return None;
    }
    if proof.u1.len() != params.kappa_b || proof.u2.len() != params.kappa_d {
        return None;
    }
    if !proof.u1.iter().all(is_canonical_rq)
        || !proof.u2.iter().all(is_canonical_rq)
        || !proof.b_lifts.iter().all(is_canonical_rq)
    {
        return None;
    }

    let threads = threads.max(1);
    let r = params.r;
    let m = params.checked_chunk_width(rel.num_vars)?;
    absorb_level_header(tr, rel, params, binding);

    // 1. Absorb u1 and squeeze the two JL seeds.
    let t0 = Instant::now();
    absorb_rq_slice(tr, b"fold-u1", &proof.u1);
    let jl_seeds = [
        squeeze_seed32(tr, b"jl-seed-0"),
        squeeze_seed32(tr, b"jl-seed-1"),
    ];

    // 2. Verify both JL squared-norm bounds and absorb (nonces, p_jl).
    if !jl::check_projection_norm(&proof.p_jl[0], rel.beta_l2)
        || !jl::check_projection_norm(&proof.p_jl[1], rel.beta_l2)
    {
        return None;
    }
    absorb_jl_pair(tr, proof.nonces, &proof.p_jl);

    // 3. Verify all three constant-term lifts before absorbing the full polynomials b_lifts[0..3].
    let omegas = squeeze_omegas(tr);
    let ct_weights = squeeze_ct_weights(tr, rel.ct_rows.len());
    for k in 0..JL_LIFTS {
        let mut expected_ct = jl::lift_expected_ct(&omegas[k], &proof.p_jl);
        for (ct_row, &w) in rel.ct_rows.iter().zip(ct_weights[k].iter()) {
            expected_ct = expected_ct.add(w.mul(ct_row.rhs));
        }
        if proof.b_lifts[k].0[0] != expected_ct {
            return None;
        }
    }
    absorb_rq_slice(tr, b"fold-b-lifts", &proof.b_lifts);
    let jl_check_s = t0.elapsed().as_secs_f64();

    // 4. Fuse JL lift expansion + ct_rows + alpha aggregation without materializing lifts_phi.
    let alpha = squeeze_rq_vec(tr, b"fold-alpha", rel.rows.len() + JL_LIFTS);
    let ct_w_slices: [&[F]; JL_LIFTS] = [
        ct_weights[0].as_slice(),
        ct_weights[1].as_slice(),
        ct_weights[2].as_slice(),
    ];
    let mut fused_t = rel::FusedVerifyAggTimings::default();
    let (phi_chunks, b_agg) = rel.aggregate_with_fused_jl_and_ct_rows_with_cache(
        &jl_seeds,
        proof.nonces,
        &omegas,
        &rel.ct_rows,
        &ct_w_slices,
        &proof.b_lifts,
        &alpha,
        r,
        m,
        cache,
        threads,
        if step_timings.is_some() { Some(&mut fused_t) } else { None },
    );
    let jl_lifts_map_s = fused_t.jl_lifts_map_s;
    let jl_lifts_ct_s = fused_t.jl_lifts_ct_s;
    let jl_lifts_s = jl_lifts_map_s + jl_lifts_ct_s;
    let agg_s = fused_t.agg_s;

    // 5. Absorb u2 and draw folding challenges c_0..c_{r-1}.
    let t0 = Instant::now();
    absorb_rq_slice(tr, b"fold-u2", &proof.u2);
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }

    let next_rel = build_next_relation_with_threads(
        params,
        m,
        &proof.u1,
        &proof.u2,
        PhiInput::Chunks(&phi_chunks),
        &b_agg,
        &challenges,
        threads,
    );
    let next_rel_s = t0.elapsed().as_secs_f64();

    if let Some(st) = step_timings {
        *st = FoldVerifyStepTimings {
            jl_check_s,
            jl_lifts_s,
            jl_lifts_map_s,
            jl_lifts_ct_s,
            agg_s,
            next_rel_s,
            total_s: total_t0.elapsed().as_secs_f64(),
        };
    }

    Some(next_rel)
}

/// Non-terminal fold verifier parameterized by an arbitrary challenge sampler and thread count.
///
/// Derives the outgoing `LinearRelation` exclusively from `(rel, params, proof, tr)`.
/// Returns `None` if any structural, canonicality, JL norm, or lift constant-term check fails.
pub fn verify_fold_with_sampler_threads<C, S>(
    rel: &LinearRelation,
    params: &LevelParams,
    proof: &LevelProof,
    tr: &mut Transcript,
    sampler: S,
    threads: usize,
) -> Option<LinearRelation>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    verify_fold_inner(
        rel,
        params,
        proof,
        tr,
        sampler,
        threads,
        RelationBinding::FullRelation { level_idx: 0 },
        None,
        None,
    )
}

/// Non-terminal fold verifier parameterized by an arbitrary challenge sampler.
pub fn verify_fold_with_sampler<C, S>(
    rel: &LinearRelation,
    params: &LevelParams,
    proof: &LevelProof,
    tr: &mut Transcript,
    sampler: S,
) -> Option<LinearRelation>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    verify_fold_with_sampler_threads(rel, params, proof, tr, sampler, default_threads())
}

/// Non-terminal fold verifier using `default_challenge_sampler` with explicit thread count.
pub fn verify_fold_with_threads(
    rel: &LinearRelation,
    params: &LevelParams,
    proof: &LevelProof,
    tr: &mut Transcript,
    threads: usize,
) -> Option<LinearRelation> {
    verify_fold_with_sampler_threads(rel, params, proof, tr, default_challenge_sampler, threads)
}

/// Non-terminal fold verifier using `default_challenge_sampler`.
pub fn verify_fold(
    rel: &LinearRelation,
    params: &LevelParams,
    proof: &LevelProof,
    tr: &mut Transcript,
) -> Option<LinearRelation> {
    verify_fold_with_sampler(rel, params, proof, tr, default_challenge_sampler)
}

// ============================================================================
// Zero-knowledge HVZK folding (levels 1..6)
// ============================================================================

/// Rejection-sample a uniform canonical element of `F_q` from `rng`.
#[inline]
fn sample_f_from_rng(rng: &mut impl ZkRng) -> F {
    loop {
        let w = rng.next_u64();
        if w < P {
            return F(w);
        }
    }
}

/// Sample a uniform ring element in `{g in R_q : ct(g) == 0}` for constant-term lift padding.
fn sample_zero_ct_rq(rng: &mut impl ZkRng) -> Rq {
    let mut coeffs = [F::ZERO; D];
    for c in coeffs.iter_mut().skip(1) {
        *c = sample_f_from_rng(rng);
    }
    Rq(coeffs)
}

/// Reconstruct the verifier-side [`QuadSchnorrLinearClaim4`] directly from a prover-generated
/// `(proof, chi)` and public quadratic equation coefficients `(a, b, e_final)`.
fn quad_schnorr_claim_from_proof(
    proof: &QuadSchnorrProof4,
    a: Fq4,
    b: Fq4,
    e_final: Fq4,
    chi: Fq4,
) -> QuadSchnorrLinearClaim4 {
    let chi_sq = chi.square();
    let quad_rhs = a
        .mul(proof.z.square())
        .add(chi.mul(b).mul(proof.z))
        .sub(proof.c0)
        .sub(chi.mul(proof.c1))
        .sub(chi_sq.mul(e_final));
    QuadSchnorrLinearClaim4 {
        chi,
        chi_sq,
        quad_rhs,
        bind_rhs: proof.z,
    }
}

/// Expand and forward-NTT the column slice `col_start .. col_start + cols` of a 256-bit seeded
/// `rows x ...` PRG matrix in parallel (stored row-major: `mat[row * cols + off]`).
fn expand_prg_matrix_256_ntt_par(
    seed: &[u8; 32],
    rows: usize,
    col_start: usize,
    cols: usize,
    threads: usize,
) -> Vec<RqNtt> {
    let total = rows * cols;
    if total == 0 {
        return Vec::new();
    }
    let key = Aes128Key::from_seed_256_ntt(seed);
    let mut mat = vec![RqNtt::zero(); total];
    let workers = threads.max(1).min(total);
    if workers <= 1 || total < 128 {
        for a in 0..rows {
            for off in 0..cols {
                mat[a * cols + off] = key.expand_rq_ntt(a, col_start + off);
            }
        }
        return mat;
    }
    let chunk = crate::pool::split_len(total, workers);
    let key_ref = &key;
    crate::pool::par_chunks_mut(workers, &mut mat, chunk, |idx, dst| {
        let lo = idx * chunk;
        for (k, slot) in dst.iter_mut().enumerate() {
            let flat = lo + k;
            let a = flat / cols;
            let off = flat % cols;
            *slot = key_ref.expand_rq_ntt(a, col_start + off);
        }
    });
    mat
}

/// Matrix-vector product `M[:, col_start .. col_start + v.len()] * v` for a 256-bit seeded
/// NTT-domain AES-128-CTR PRG matrix and signed `i16` vector `v`.
fn prg_matvec_256_i16_par(
    seed: &[u8; 32],
    rows: usize,
    v: &[[i16; D]],
    col_start: usize,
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
    if workers <= 1 || v.len() < 128 || rows < 2 {
        let mut out = Vec::with_capacity(rows);
        for row_idx in 0..rows {
            let mut acc = RqNttAcc::new();
            for (off, vn) in v_ntt.iter().enumerate() {
                acc.mac(&key.expand_rq_ntt(row_idx, col_start + off), vn);
            }
            out.push(acc.finish_rq());
        }
        return out;
    }

    let col_tiles = workers.div_ceil(rows).min(v.len());
    let total_tasks = rows * col_tiles;
    let tile_len = v.len().div_ceil(col_tiles);
    let key_ref = &key;
    let v_ntt_ref = &v_ntt;
    let partials: Vec<RqNtt> = crate::pool::par_map(workers, total_tasks, |task| {
        let row_idx = task / col_tiles;
        let t = task % col_tiles;
        let lo = t * tile_len;
        let hi = (lo + tile_len).min(v_ntt_ref.len());
        let mut acc = RqNttAcc::new();
        for off in lo..hi {
            acc.mac(&key_ref.expand_rq_ntt(row_idx, col_start + off), &v_ntt_ref[off]);
        }
        acc.finish_ntt()
    });

    let mut out = Vec::with_capacity(rows);
    for row_idx in 0..rows {
        let mut sum = [F::ZERO; D];
        for t in 0..col_tiles {
            let p = &partials[row_idx * col_tiles + t];
            for k in 0..D {
                sum[k] = sum[k].add(p.0[k]);
            }
        }
        out.push(RqNtt(sum).inverse());
    }
    out
}

/// Compute `t_hat` for all `r` chunks using the 256-bit seeded inner commitment matrix `A`.
fn compute_inner_commit_t_hat_256_par(
    params: &LevelParams,
    seed_a: &[u8; 32],
    y_ntt: &[RqNtt],
    y_small: Option<&crate::mac16::crt2::SmallWitnessTiles<'_>>,
    m: usize,
    threads: usize,
) -> Vec<[i16; D]> {
    let r = params.r;
    let kappa_a = params.kappa_a;
    let digits = params.digits;
    let log_base = params.digit_log_base;
    let total_tasks = r * kappa_a;
    if total_tasks == 0 {
        return Vec::new();
    }
    if let Some(ys) = y_small {
        let key = Aes128Key::from_seed_256_ntt(seed_a);
        let t = crate::mac16::crt2::rows_times_small_witness_par(
            kappa_a,
            ys,
            |a, col| key.expand_rq_ntt(a, col).inverse(),
            threads,
        );
        return t_hat_digits_par(&t, log_base, digits, threads);
    }
    if m > FOLD_COL_TILE_WIDTH && r >= 2 {
        let key = Aes128Key::from_seed_256_ntt(seed_a);
        return compute_inner_commit_t_hat_tiled_par(&key, params, y_ntt, m, FOLD_COL_TILE_WIDTH, threads);
    }
    let a_ntt = expand_prg_matrix_256_ntt_par(seed_a, kappa_a, 0, m, threads);
    let mut t_hat = vec![[0i16; D]; params.t_hat_len()];
    let workers = threads.max(1).min(total_tasks);
    let y_len = y_ntt.len();

    let eval_task = |task_idx: usize, dst: &mut [[i16; D]]| {
        let i = task_idx / kappa_a;
        let a = task_idx % kappa_a;
        let lo = i * m;
        let hi = (lo + m).min(y_len);
        let len = hi.saturating_sub(lo);
        let a_row = &a_ntt[a * m..a * m + len];
        let mut acc = RqNttAcc::new();
        acc.mac_slice(a_row, &y_ntt[lo..lo + len]);
        let d = decomp::dig_balanced(&acc.finish_rq(), log_base, digits);
        dst.copy_from_slice(&d);
    };

    if workers <= 1 || y_len < 128 {
        for task_idx in 0..total_tasks {
            eval_task(task_idx, &mut t_hat[task_idx * digits..(task_idx + 1) * digits]);
        }
        return t_hat;
    }

    let tasks_per = crate::pool::split_len(total_tasks, workers);
    let a_ntt_ref = &a_ntt;
    crate::pool::par_chunks_mut(workers, &mut t_hat, tasks_per * digits, |w, dst_slice| {
        let task_lo = w * tasks_per;
        let count = dst_slice.len() / digits;
        for off in 0..count {
            let task_idx = task_lo + off;
            let i = task_idx / kappa_a;
            let a = task_idx % kappa_a;
            let lo = i * m;
            let hi = (lo + m).min(y_len);
            let len = hi.saturating_sub(lo);
            let a_row = &a_ntt_ref[a * m..a * m + len];
            let mut acc = RqNttAcc::new();
            acc.mac_slice(a_row, &y_ntt[lo..lo + len]);
            let d = decomp::dig_balanced(&acc.finish_rq(), log_base, digits);
            dst_slice[off * digits..(off + 1) * digits].copy_from_slice(&d);
        }
    });
    t_hat
}

/// Absorb the complete public ZK fold level header into the Fiat--Shamir transcript before any
/// commitments or challenges at this level.
fn absorb_zk_level_header(
    tr: &mut Transcript,
    rel: &LinearRelation,
    params: &LevelParams,
    cfg: &ZkLevelConfig,
    incoming_norm: &ZkIncomingNormSpec,
    binding: RelationBinding,
) {
    let rel_digest = binding.digest(rel);
    tr.absorb_bytes(b"fold-level-domain", b"zkdrk-zk-fold-v1");
    tr.absorb_u64(b"level_idx", binding.level_idx());
    tr.absorb_u64(b"zk_level", cfg.level as u64);
    tr.absorb_u64(b"rel_bind_mode", binding.mode_tag());
    tr.absorb_bytes(b"rel_digest", &rel_digest);
    tr.absorb_u64(b"num_vars", rel.num_vars as u64);
    tr.absorb_u64(b"beta_in", rel.beta_l2);
    tr.absorb_u64(b"num_rows", rel.rows.len() as u64);
    tr.absorb_u64(b"num_ct_rows", rel.ct_rows.len() as u64);
    tr.absorb_u64(b"in_norm_num_vars", incoming_norm.norm_num_vars as u64);
    tr.absorb_u64(b"in_mask_offset", incoming_norm.mask_spec.offset as u64);
    tr.absorb_u64(b"in_mask_log_base", incoming_norm.mask_spec.log_base as u64);
    tr.absorb_u64(b"in_mask_digits", incoming_norm.mask_spec.digits as u64);
    tr.absorb_u64(b"in_mask_scalar_base", incoming_norm.mask_spec.scalar_base as u64);
    tr.absorb_u64(b"in_mask_num_scalars", incoming_norm.mask_spec.num_scalars as u64);
    tr.absorb_u64(b"r", params.r as u64);
    tr.absorb_u64(b"kappa_a", params.kappa_a as u64);
    tr.absorb_u64(b"kappa_b", params.kappa_b as u64);
    tr.absorb_u64(b"kappa_d", params.kappa_d as u64);
    tr.absorb_u64(b"digit_log_base", params.digit_log_base as u64);
    tr.absorb_u64(b"digits", params.digits as u64);
    tr.absorb_u64(b"has_split", if params.split_base.is_some() { 1 } else { 0 });
    tr.absorb_u64(b"split_base", params.split_base.unwrap_or(0) as u64);
    tr.absorb_u64(b"beta_out", params.beta_out);
    tr.absorb_u64(b"blind_bits", cfg.blind_bits as u64);
    tr.absorb_u64(b"separate_u_jl", cfg.separate_u_jl as u64);
    tr.absorb_u64(b"has_next_norm_mask", cfg.has_next_norm_mask as u64);
    tr.absorb_u64(b"has_explicit_next_ell", cfg.next_norm_num_vars.is_some() as u64);
    tr.absorb_u64(b"explicit_next_ell", cfg.next_norm_num_vars.unwrap_or(0) as u64);
    tr.absorb_u64(b"output_i32", cfg.output_i32 as u64);
    tr.absorb_u64(b"jl_gamma_num", cfg.jl_gamma_num);
    tr.absorb_u64(b"jl_gamma_den", cfg.jl_gamma_den);
    tr.absorb_u64(b"jl_max_tries", cfg.jl_max_tries as u64);
    tr.absorb_bytes(b"seed_a_256", &cfg.seed_a_256);
    tr.absorb_bytes(b"seed_b_256", &cfg.seed_b_256);
    tr.absorb_bytes(b"seed_b_blind_256", &cfg.seed_b_blind_256);
    if let (Some(sbj), Some(sbjb)) = (&cfg.seed_b_jl_256, &cfg.seed_b_jl_blind_256) {
        tr.absorb_bytes(b"seed_b_jl_256", sbj);
        tr.absorb_bytes(b"seed_b_jl_blind_256", sbjb);
    }
    tr.absorb_bytes(b"seed_d_256", &cfg.seed_d_256);
    tr.absorb_bytes(b"seed_d_blind_256", &cfg.seed_d_blind_256);
}

/// For each challenge `c_i` with coefficients in `{-2, ..., 2}`, the start offsets of the
/// 64-coefficient windows of `[P - x, x, P - x]` whose sum is `c_i * x` (a coefficient `+-1` at
/// position `a` selects the window starting at `D - a` or `2 D - a`, a coefficient `+-2` selects
/// it twice). `None` when AVX2 is disabled or a challenge has no small-coefficient form.
#[cfg(target_arch = "x86_64")]
fn phi_c_windows_avx2<C: FoldChallenge>(challenges: &[C]) -> Option<Vec<Vec<u16>>> {
    if !crate::simd::avx2_allowed() {
        return None;
    }
    let mut out = Vec::with_capacity(challenges.len());
    for c in challenges {
        let coeffs = c.as_small_coeffs()?;
        let mut w = Vec::with_capacity(2 * D);
        for (a, &ca) in coeffs.iter().enumerate() {
            let start = match ca {
                0 => continue,
                1 | 2 => D - a,
                -1 | -2 => 2 * D - a,
                _ => return None,
            } as u16;
            w.push(start);
            if ca.unsigned_abs() == 2 {
                w.push(start);
            }
        }
        out.push(w);
    }
    Some(out)
}

/// `dst[j] = sum_i c_i * phi_i[col_lo + j]` in `R_q`, with `c_i` given by its windows from
/// [`phi_c_windows_avx2`]. Per column, the low and high 32-bit halves of all selected window
/// words of all chunks are summed in 64-bit lanes (at most `2 D` windows per chunk, so each half
/// sum stays below `2^32 * 128 * r`), and each output coefficient is reduced once: the result is
/// the exact field sum, identical to accumulating `c_i * phi_i` one chunk at a time.
///
/// # Safety
/// AVX2 must be available; every `phi_chunks[i]` must have at least `col_lo + dst.len()` entries.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_phi_c_chunks_avx2(
    phi_chunks: &[Vec<Rq>],
    wins: &[Vec<u16>],
    col_lo: usize,
    dst: &mut [Rq],
) {
    use core::arch::x86_64::*;
    let r = wins.len();
    assert!(r <= 1 << 20, "chunk count bound for the 64-bit half sums");
    let vp = _mm256_set1_epi64x(P as i64);
    let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
    // `[P - x, x, P - x]` per chunk (`3 D` words; window starts lie in `1..=2 D`).
    let mut bufs = vec![[0u64; 3 * D]; r];
    for (j, out) in dst.iter_mut().enumerate() {
        let col = col_lo + j;
        for (i, buf) in bufs.iter_mut().enumerate() {
            let x = &phi_chunks[i][col].0;
            let xp = x.as_ptr() as *const __m256i;
            let bp = buf.as_mut_ptr() as *mut __m256i;
            for g in 0..D / 4 {
                let v = _mm256_loadu_si256(xp.add(g));
                // `x` is canonical, so `P - x` is in `[1, P]`; `P` stands for zero.
                let nv = _mm256_sub_epi64(vp, v);
                _mm256_storeu_si256(bp.add(g), nv);
                _mm256_storeu_si256(bp.add(D / 4 + g), v);
                _mm256_storeu_si256(bp.add(D / 2 + g), nv);
            }
        }
        let mut sums_lo = [0u64; D];
        let mut sums_hi = [0u64; D];
        // Four passes of 16 coefficients keep the 8 accumulators in registers.
        for pass in 0..4 {
            let off = pass * 16;
            let mut l = [_mm256_setzero_si256(); 4];
            let mut h = [_mm256_setzero_si256(); 4];
            for (buf, w) in bufs.iter().zip(wins.iter()) {
                let base = buf.as_ptr().add(off);
                for &st in w {
                    let p = base.add(st as usize) as *const __m256i;
                    for q in 0..4 {
                        let v = _mm256_loadu_si256(p.add(q));
                        l[q] = _mm256_add_epi64(l[q], _mm256_and_si256(v, low32));
                        h[q] = _mm256_add_epi64(h[q], _mm256_srli_epi64::<32>(v));
                    }
                }
            }
            for q in 0..4 {
                _mm256_storeu_si256(sums_lo.as_mut_ptr().add(off + 4 * q) as *mut __m256i, l[q]);
                _mm256_storeu_si256(sums_hi.as_mut_ptr().add(off + 4 * q) as *mut __m256i, h[q]);
            }
        }
        for k in 0..D {
            let v = (sums_lo[k] as u128) + ((sums_hi[k] as u128) << 32);
            out.0[k] = F(crate::field::reduce128_pub(v));
        }
    }
}

/// Flat-`phi` AVX2 negacyclic fold computing `dst[j] = sum_{i=0}^{r-1} c_i * phi_flat[i*m + col]`
/// with a single L1D-resident `3*D`-word (`1.5 KiB`) stack buffer per chunk (zero heap alloc).
///
/// # Safety
/// AVX2 must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_phi_c_flat_avx2(
    phi_flat: &[Rq],
    wins: &[Vec<u16>],
    m: usize,
    col_lo: usize,
    dst: &mut [Rq],
) {
    use core::arch::x86_64::*;
    let r = wins.len();
    assert!(r <= 1 << 20, "chunk count bound for the 64-bit half sums");
    let vp = _mm256_set1_epi64x(P as i64);
    let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
    let phi_len = phi_flat.len();
    let mut buf = [0u64; 3 * D];
    for (j, out) in dst.iter_mut().enumerate() {
        let col = col_lo + j;
        let mut sums_lo = [0u64; D];
        let mut sums_hi = [0u64; D];
        for (i, w) in wins.iter().enumerate() {
            let idx = i * m + col;
            if idx >= phi_len || w.is_empty() {
                continue;
            }
            let x = &phi_flat[idx].0;
            let xp = x.as_ptr() as *const __m256i;
            let bp = buf.as_mut_ptr() as *mut __m256i;
            for g in 0..D / 4 {
                let v = _mm256_loadu_si256(xp.add(g));
                let nv = _mm256_sub_epi64(vp, v);
                _mm256_storeu_si256(bp.add(g), nv);
                _mm256_storeu_si256(bp.add(D / 4 + g), v);
                _mm256_storeu_si256(bp.add(D / 2 + g), nv);
            }
            for pass in 0..4 {
                let off = pass * 16;
                let lo_p = sums_lo.as_mut_ptr().add(off) as *mut __m256i;
                let hi_p = sums_hi.as_mut_ptr().add(off) as *mut __m256i;
                let mut l = [
                    _mm256_loadu_si256(lo_p),
                    _mm256_loadu_si256(lo_p.add(1)),
                    _mm256_loadu_si256(lo_p.add(2)),
                    _mm256_loadu_si256(lo_p.add(3)),
                ];
                let mut h = [
                    _mm256_loadu_si256(hi_p),
                    _mm256_loadu_si256(hi_p.add(1)),
                    _mm256_loadu_si256(hi_p.add(2)),
                    _mm256_loadu_si256(hi_p.add(3)),
                ];
                let base = buf.as_ptr().add(off);
                for &st in w {
                    let p = base.add(st as usize) as *const __m256i;
                    for q in 0..4 {
                        let v = _mm256_loadu_si256(p.add(q));
                        l[q] = _mm256_add_epi64(l[q], _mm256_and_si256(v, low32));
                        h[q] = _mm256_add_epi64(h[q], _mm256_srli_epi64::<32>(v));
                    }
                }
                for q in 0..4 {
                    _mm256_storeu_si256(lo_p.add(q), l[q]);
                    _mm256_storeu_si256(hi_p.add(q), h[q]);
                }
            }
        }
        for k in 0..D {
            let v = (sums_lo[k] as u128) + ((sums_hi[k] as u128) << 32);
            out.0[k] = F(crate::field::reduce128_pub(v));
        }
    }
}

/// AArch64 window starts of the small-coefficient challenges (as [`phi_c_windows_avx2`]),
/// padded to an even count per challenge with the all-zero window at offset `3 D`. `None` when a
/// challenge has no small-coefficient form.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn phi_c_windows_neon<C: FoldChallenge>(challenges: &[C]) -> Option<Vec<Vec<u16>>> {
    let mut out = Vec::with_capacity(challenges.len());
    for c in challenges {
        let coeffs = c.as_small_coeffs()?;
        let mut w = Vec::with_capacity(2 * D + 1);
        for (a, &ca) in coeffs.iter().enumerate() {
            let start = match ca {
                0 => continue,
                1 | 2 => D - a,
                -1 | -2 => 2 * D - a,
                _ => return None,
            } as u16;
            w.push(start);
            if ca.unsigned_abs() == 2 {
                w.push(start);
            }
        }
        if w.len() % 2 == 1 {
            w.push((3 * D) as u16);
        }
        out.push(w);
    }
    Some(out)
}

/// Add the low and high 32-bit halves of the window words of `[P - x, x, P - x, 0]` selected
/// by `w` (an even count, from [`phi_c_windows_neon`]) into the 64-bit lane sums, without
/// reduction. One call adds less than `2^39` to each lane sum.
///
/// # Safety
/// NEON must be available (baseline on little-endian AArch64); every start in `w` is at most
/// `3 D`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
unsafe fn phi_c_window_sums_neon(x: &Rq, w: &[u16], sums_lo: &mut [u64; D], sums_hi: &mut [u64; D]) {
    use core::arch::aarch64::*;
    if w.is_empty() {
        return;
    }
    let mut lo = [0u32; 4 * D];
    let mut hi = [0u32; 4 * D];
    for b in 0..D {
        let v = x.0[b].0;
        // `x` is canonical, so `P - v` is in `[1, P]`; `P` stands for zero.
        let nv = P - v;
        lo[b] = nv as u32;
        hi[b] = (nv >> 32) as u32;
        lo[D + b] = v as u32;
        hi[D + b] = (v >> 32) as u32;
        lo[2 * D + b] = nv as u32;
        hi[2 * D + b] = (nv >> 32) as u32;
    }
    let z = vdupq_n_u64(0);
    for t in 0..D / 4 {
        let base_lo = lo.as_ptr().add(4 * t);
        let base_hi = hi.as_ptr().add(4 * t);
        let sl = sums_lo.as_mut_ptr().add(4 * t);
        let sh = sums_hi.as_mut_ptr().add(4 * t);
        let (mut l0, mut l1, mut h0, mut h1) = (vld1q_u64(sl), vld1q_u64(sl.add(2)), vld1q_u64(sh), vld1q_u64(sh.add(2)));
        // Two windows per step on separate accumulators keep the add chains short.
        let (mut m0, mut m1, mut g0, mut g1) = (z, z, z, z);
        for pair in w.as_chunks::<2>().0 {
            let (s0, s1) = (pair[0] as usize, pair[1] as usize);
            let vl = vld1q_u32(base_lo.add(s0));
            let vh = vld1q_u32(base_hi.add(s0));
            let wl = vld1q_u32(base_lo.add(s1));
            let wh = vld1q_u32(base_hi.add(s1));
            l0 = vaddw_u32(l0, vget_low_u32(vl));
            l1 = vaddw_high_u32(l1, vl);
            h0 = vaddw_u32(h0, vget_low_u32(vh));
            h1 = vaddw_high_u32(h1, vh);
            m0 = vaddw_u32(m0, vget_low_u32(wl));
            m1 = vaddw_high_u32(m1, wl);
            g0 = vaddw_u32(g0, vget_low_u32(wh));
            g1 = vaddw_high_u32(g1, wh);
        }
        vst1q_u64(sl, vaddq_u64(l0, m0));
        vst1q_u64(sl.add(2), vaddq_u64(l1, m1));
        vst1q_u64(sh, vaddq_u64(h0, g0));
        vst1q_u64(sh.add(2), vaddq_u64(h1, g1));
    }
}

/// Reduce the lane sums of [`phi_c_window_sums_neon`] into canonical coefficients.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
fn phi_c_reduce_sums(sums_lo: &[u64; D], sums_hi: &[u64; D], out: &mut Rq) {
    for k in 0..D {
        let v = (sums_lo[k] as u128) + ((sums_hi[k] as u128) << 32);
        out.0[k] = F(crate::field::reduce128_pub(v));
    }
}

/// `dst[j] = sum_i c_i * phi_i[col_lo + j]` in `R_q` with `c_i` given by its windows from
/// [`phi_c_windows_neon`]: the split halves of all chunks are summed in 64-bit lanes (each
/// chunk adds less than `2^39`) and each output coefficient is reduced once, which gives the
/// exact field sum, identical to accumulating `c_i * phi_i` one chunk at a time.
///
/// # Safety
/// NEON must be available (baseline on little-endian AArch64); every `phi_chunks[i]` must have
/// at least `col_lo + dst.len()` entries.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn fold_phi_c_chunks_neon(phi_chunks: &[Vec<Rq>], wins: &[Vec<u16>], col_lo: usize, dst: &mut [Rq]) {
    assert!(wins.len() <= 1 << 20, "chunk count bound for the 64-bit half sums");
    for (j, out) in dst.iter_mut().enumerate() {
        let col = col_lo + j;
        let mut sums_lo = [0u64; D];
        let mut sums_hi = [0u64; D];
        for (chunk, w) in phi_chunks.iter().zip(wins) {
            phi_c_window_sums_neon(&chunk[col], w, &mut sums_lo, &mut sums_hi);
        }
        phi_c_reduce_sums(&sums_lo, &sums_hi, out);
    }
}

/// Flat-`phi` form of [`fold_phi_c_chunks_neon`]: `dst[j] = sum_i c_i * phi_flat[i * m + col]`
/// over the indices inside `phi_flat`.
///
/// # Safety
/// NEON must be available (baseline on little-endian AArch64).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn fold_phi_c_flat_neon(phi_flat: &[Rq], wins: &[Vec<u16>], m: usize, col_lo: usize, dst: &mut [Rq]) {
    assert!(wins.len() <= 1 << 20, "chunk count bound for the 64-bit half sums");
    for (j, out) in dst.iter_mut().enumerate() {
        let col = col_lo + j;
        let mut sums_lo = [0u64; D];
        let mut sums_hi = [0u64; D];
        for (i, w) in wins.iter().enumerate() {
            if let Some(x) = phi_flat.get(i * m + col) {
                phi_c_window_sums_neon(x, w, &mut sums_lo, &mut sums_hi);
            }
        }
        phi_c_reduce_sums(&sums_lo, &sums_hi, out);
    }
}

/// Fold `phi_c[col] = sum_{i=0}^{r-1} c_i * phi_i[col]` from any [`PhiInput`] representation.
fn fold_phi_c_from_input<C: FoldChallenge + Sync>(
    phi: PhiInput<'_>,
    challenges: &[C],
    c_ntt_opt: &[RqNtt],
    r: usize,
    m: usize,
    threads: usize,
) -> Vec<Rq> {
    match phi {
        PhiInput::Folded(phi_c) => phi_c.to_vec(),
        PhiInput::Ntt(phi_ntt) => fold_phi_c_from_ntt_par(phi_ntt, c_ntt_opt, r, m, threads),
        PhiInput::Chunks(phi_chunks) => {
            let mut phi_c = vec![Rq::zero(); m];
            let workers = threads.max(1).min(m.max(1));
            #[cfg(target_arch = "x86_64")]
            let done = if let Some(wins) = phi_c_windows_avx2(challenges) {
                let chunk = crate::pool::split_len(m, workers);
                crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
                    // SAFETY: `phi_c_windows_avx2` returns `Some` only when AVX2 is allowed.
                    unsafe { fold_phi_c_chunks_avx2(phi_chunks, &wins, idx * chunk, dst_slice) };
                });
                true
            } else {
                false
            };
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            let done = if let Some(wins) = phi_c_windows_neon(challenges) {
                let chunk = crate::pool::split_len(m, workers);
                crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
                    // SAFETY: NEON is baseline on little-endian AArch64; every chunk has `m` columns.
                    unsafe { fold_phi_c_chunks_neon(&phi_chunks[..r], &wins[..r], idx * chunk, dst_slice) };
                });
                true
            } else {
                false
            };
            #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
            let done = false;
            if done {
            } else if workers <= 1 || m < 128 {
                for i in 0..r {
                    let c = challenges[i];
                    let src = &phi_chunks[i];
                    for col in 0..m {
                        c.mac_rq_into(&src[col], &mut phi_c[col].0);
                    }
                }
            } else {
                let chunk = crate::pool::split_len(m, workers);
                crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
                    let col_lo = idx * chunk;
                    let col_hi = col_lo + dst_slice.len();
                    for i in 0..r {
                        let c = challenges[i];
                        let src = &phi_chunks[i][col_lo..col_hi];
                        for (dst, s) in dst_slice.iter_mut().zip(src.iter()) {
                            c.mac_rq_into(s, &mut dst.0);
                        }
                    }
                });
            }
            phi_c
        }
        PhiInput::Flat(phi_flat) => {
            let mut phi_c = vec![Rq::zero(); m];
            let workers = threads.max(1).min(m.max(1));
            #[cfg(target_arch = "x86_64")]
            let done = if let Some(wins) = phi_c_windows_avx2(challenges) {
                let chunk = crate::pool::split_len(m, workers);
                crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
                    // SAFETY: `phi_c_windows_avx2` returns `Some` only when AVX2 is allowed.
                    unsafe { fold_phi_c_flat_avx2(phi_flat, &wins, m, idx * chunk, dst_slice) };
                });
                true
            } else {
                false
            };
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            let done = if let Some(wins) = phi_c_windows_neon(challenges) {
                let chunk = crate::pool::split_len(m, workers);
                crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
                    // SAFETY: NEON is baseline on little-endian AArch64.
                    unsafe { fold_phi_c_flat_neon(phi_flat, &wins[..r], m, idx * chunk, dst_slice) };
                });
                true
            } else {
                false
            };
            #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
            let done = false;
            if done {
            } else if workers <= 1 || m < 128 {
                for i in 0..r {
                    let c = challenges[i];
                    let lo = i * m;
                    if lo >= phi_flat.len() {
                        break;
                    }
                    let hi = (lo + m).min(phi_flat.len());
                    for (col, s) in phi_flat[lo..hi].iter().enumerate() {
                        c.mac_rq_into(s, &mut phi_c[col].0);
                    }
                }
            } else {
                let chunk = crate::pool::split_len(m, workers);
                crate::pool::par_chunks_mut(workers, &mut phi_c, chunk, |idx, dst_slice| {
                    let col_lo = idx * chunk;
                    for i in 0..r {
                        let c = challenges[i];
                        let base = i * m + col_lo;
                        if base >= phi_flat.len() {
                            break;
                        }
                        let avail = (phi_flat.len() - base).min(dst_slice.len());
                        for (dst, s) in dst_slice[..avail].iter_mut().zip(&phi_flat[base..base + avail]) {
                            c.mac_rq_into(s, &mut dst.0);
                        }
                    }
                });
            }
            phi_c
        }
    }
}

/// Build the outgoing zero-knowledge [`LinearRelation`] for one HVZK fold level identically on
/// prover and verifier.
#[allow(clippy::too_many_arguments)]
fn build_next_relation_zk_with_threads<C: FoldChallenge + Sync>(
    params: &LevelParams,
    cfg: &ZkLevelConfig,
    layout: &ZkFoldLayout,
    u1: &[Rq],
    u_jl: Option<&[Rq]>,
    u2: &[Rq],
    phi: PhiInput<'_>,
    b_agg: &Rq,
    lift_alphas: &[Rq; JL_LIFTS],
    row4a_jl: Row4aJl<'_>,
    challenges: &[C],
    next_ct_rows: Vec<CtRow>,
    threads: usize,
) -> LinearRelation {
    let r = params.r;
    let m = layout.m;
    let digits = params.digits;
    let log_base = params.digit_log_base;

    let c_rq: Vec<Rq> = challenges.iter().map(FoldChallenge::to_rq).collect();
    let mut rows = Vec::with_capacity(params.zk_next_row_count());

    // 1. Blinded u_1 opening: B * u1_msg + B_blind * r_b == u_1 (kappa_b rows).
    for a in 0..params.kappa_b {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_b_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.u1_msg_off,
                    len: layout.u1_msg_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_b_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.r_b_off,
                    len: layout.r_b_len,
                    scale: F::ONE,
                },
            ],
            u1[a],
        ));
    }

    // 1b. Separate blinded u_JL opening when enabled (level 1, kappa_b rows).
    if let Some(u_jl_slice) = u_jl {
        let seed_b_jl = cfg.seed_b_jl_256.expect("separate_u_jl requires seed_b_jl_256");
        let seed_b_jl_blind = cfg
            .seed_b_jl_blind_256
            .expect("separate_u_jl requires seed_b_jl_blind_256");
        let ujl_off = layout.ujl_msg_off.expect("separate_u_jl requires ujl_msg_off");
        let r_jl_off = layout.r_jl_off.expect("separate_u_jl requires r_jl_off");
        for a in 0..params.jl_commit_rank() {
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRow256 {
                        seed: seed_b_jl,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset: ujl_off,
                        len: layout.ujl_msg_len,
                        scale: F::ONE,
                    },
                    RowTerm::PrgMatrixRow256 {
                        seed: seed_b_jl_blind,
                        domain: MatrixDomain::Ntt,
                        row_idx: a,
                        offset: r_jl_off,
                        len: layout.r_jl_len,
                        scale: F::ONE,
                    },
                ],
                u_jl_slice[a],
            ));
        }
    }

    // 2. Blinded u_2 opening: D * h_hat + D_blind * r_d == u_2 (kappa_d rows).
    for a in 0..params.kappa_d {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_d_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.h_off,
                    len: layout.h_hat_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_d_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: layout.r_d_off,
                    len: layout.r_d_len,
                    scale: F::ONE,
                },
            ],
            u2[a],
        ));
    }

    // 3. Inner commitment fold: A * z - sum_{i=0}^{r-1} c_i * G(t_hat_i) == 0 (kappa_a rows).
    for a in 0..params.kappa_a {
        let mut terms = Vec::with_capacity(2);
        if let Some(bz) = params.split_base {
            terms.push(RowTerm::PrgMatrixRowSplit256 {
                seed: cfg.seed_a_256,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset0: layout.z0_off,
                offset1: layout.z1_off.expect("split_base requires z1_off"),
                len: m,
                scale1: i64_to_f(bz),
            });
        } else {
            terms.push(RowTerm::PrgMatrixRow256 {
                seed: cfg.seed_a_256,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: layout.z0_off,
                len: m,
                scale: F::ONE,
            });
        }
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| {
                let off = layout.t_off + (i * params.kappa_a + a) * digits;
                (off, neg_rq(&c_rq[i]))
            })
            .collect();
        terms.push(RowTerm::GadgetWeighted { log_base, digits, entries });
        rows.push(LinearRow::new(terms, Rq::zero()));
    }

    // 4a. Diagonal + masked lift + lift-sign sum check (1 row).
    match row4a_jl {
        Row4aJl::Masked { lift_omegas_rq, lift_sign_scalars } => rows.push(rel::build_zk_fold_row4a(
            r,
            log_base,
            digits,
            layout.h_off,
            layout.y_jl_off,
            layout.g_lift_off,
            layout.b_hat_off,
            lift_alphas,
            lift_omegas_rq,
            lift_sign_scalars,
            *b_agg,
        )),
        Row4aJl::Tower { omega_rings, gammas } => {
            let tw = layout.tower.expect("block-reused level requires a tower layout");
            rows.push(rel::build_zk_fold_row4a_tower(
                r,
                log_base,
                digits,
                layout.h_off,
                layout.g_lift_off,
                (tw.top_off, tw.mid_off, tw.lo_off),
                lift_alphas,
                omega_rings,
                gammas,
                *b_agg,
            ));
        }
    }

    // 4b. Folded quadratic cross-term check across chunks i in [0, r) (1 row).
    let c_ntt_opt: Vec<RqNtt> = if matches!(phi, PhiInput::Ntt(_)) {
        c_rq.iter().map(RqNtt::forward).collect()
    } else {
        Vec::new()
    };
    let phi_c = fold_phi_c_from_input(phi, challenges, &c_ntt_opt, r, m, threads);
    let split_z1 = params
        .split_base
        .map(|bz| (layout.z1_off.expect("split_base requires z1_off"), bz));
    rows.push(rel::build_zk_fold_row4b(
        r,
        log_base,
        digits,
        layout.z0_off,
        split_z1,
        layout.h_off,
        phi_c,
        &c_rq,
    ));

    LinearRelation {
        num_vars: layout.num_vars,
        beta_l2: params.beta_out,
        rows,
        ct_rows: next_ct_rows,
    }
}

/// Projection terms of Row 4a: the public masked projection (mask lift weights and lift-sign
/// scalars) or the committed block-reused projection (row weights and block weights).
#[derive(Clone, Copy)]
enum Row4aJl<'a> {
    Masked {
        lift_omegas_rq: &'a [[Rq; JL_ZK_RINGS]; JL_LIFTS],
        lift_sign_scalars: &'a [F; JL_LIFTS],
    },
    Tower {
        omega_rings: &'a [[Rq; JL_ZK_RINGS]; JL_LIFTS],
        gammas: &'a [Vec<F>; JL_LIFTS],
    },
}

/// Rank of `u_JL` on a block-reused level (gate: `LevelParams::jl_commit_msis`).
pub const TOWER_JL_RANK: usize = 4;

/// Transcript label of the block weights of a block-reused projection level.
const TOWER_GAMMA_LABEL: &[u8] = b"zk-jl-tower-gamma";

/// Squeeze the independent block weights `gamma[k][b]` of the three lifts.
fn squeeze_tower_gammas(tr: &mut Transcript, n_blocks: usize) -> [Vec<F>; JL_LIFTS] {
    let flat = squeeze_f_vec(tr, TOWER_GAMMA_LABEL, JL_LIFTS * n_blocks);
    std::array::from_fn(|k| flat[k * n_blocks..(k + 1) * n_blocks].to_vec())
}

/// Ring polynomial `sum_b gamma[b] P_b` of the committed projection rows packed per block into
/// `JL_ZK_RINGS` integer ring elements (`P_{b,u}` coefficient `c` = `p_b[64 u + c]`).
fn tower_weighted_projection(gamma: &[F], p: &[[i64; JL_ZK_ROWS]]) -> [Rq; JL_ZK_RINGS] {
    std::array::from_fn(|u| {
        let mut coeffs = [F::ZERO; D];
        for (b, pb) in p.iter().enumerate() {
            for c in 0..D {
                coeffs[c] = coeffs[c].add(gamma[b].mul(i64_to_f(pb[u * D + c])));
            }
        }
        Rq(coeffs)
    })
}

/// Core fallible HVZK fold prover for one non-terminal level (`i16` incoming witness `Y_{l-1}`).
///
/// Causal sequence:
/// 1. Compute `t_hat`, sample zero-ct lift masks `g_lift`, and (when `has_next_norm_mask`)
///    sample and pack next-level `SC_norm` + `Y`-Schnorr masks `m_norm`.
/// 2. Run bimodal `Rej_0` JL before `SC_norm`, retrying fresh `(y', b, sign_mask, blinding)` inside
///    the same retried commitment as `b_hat` (`u_JL` when `separate_u_jl`, `u_1` otherwise).
/// 3. Run 3-scalar sign Schnorr (`b^2 == 1`), producing 8 base-field `ct_rows` for `next_rel`.
/// 4. Run exact-norm cubic `SC_norm` + 3-scalar `Y`-Schnorr over `Y_{l-1}`, producing 8 base-field
///    `ct_rows` appended to `rel.ct_rows` before lifting.
/// 5. Form masked lifts `b_tilde[0..3]`, aggregate into `(phi_chunks, b_agg)`, commit blinded
///    cross-terms `u_2`, fold `z`, append LNP22 binary slack `x_slack`, and build `next_rel`.
#[allow(clippy::too_many_arguments)]
fn try_prove_fold_zk_inner<C, S, R>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    norm_opening: &ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    mut sampler: S,
    threads: usize,
    binding: RelationBinding,
    segments: Option<&NormSegments>,
) -> Option<ZkFoldProverOutput>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    assert!(params.zk, "prove_fold_zk requires params.zk == true");
    assert!(params.is_valid(), "invalid ZK LevelParams");
    assert_eq!(y.len(), rel.num_vars, "witness length must match rel.num_vars");
    assert!(
        incoming_norm.is_valid_for(rel.num_vars),
        "invalid ZkIncomingNormSpec for rel.num_vars"
    );
    assert_eq!(
        norm_opening.cubic_mask.num_vars(),
        incoming_norm.norm_num_vars,
        "norm_opening cubic_mask dimension mismatch"
    );

    let cfg = params.zk_config.as_ref()?;
    let layout = params.zk_layout(rel.num_vars)?;
    let jl_params = cfg.jl_params(rel.beta_l2)?
        .with_max_tries(cfg.jl_max_tries);

    let total_t0 = Instant::now();
    let mut blind_sample_s = 0.0f64;

    let threads = threads.max(1);
    let r = params.r;
    let m = layout.m;
    let digits = params.digits;
    let log_base = params.digit_log_base;

    let t_header = Instant::now();
    absorb_zk_level_header(tr, rel, params, cfg, incoming_norm, binding);
    if cfg.jl_ring {
        if rel.beta_l2 > jl::JL_RING_MAX_BETA {
            return None;
        }
        tr.absorb_bytes(b"zk-jl-ring", &[1]);
    }
    if cfg.jl_tower {
        tr.absorb_bytes(b"zk-jl-tower", &[1]);
        tr.absorb_u64(b"kappa_jl", params.jl_commit_rank() as u64);
    }
    if cfg.shared_agg {
        tr.absorb_bytes(b"zk-shared-agg", &[1]);
    }
    let header_s = t_header.elapsed().as_secs_f64();

    // 1. Compute t_hat, sample g_lift and optional next-level norm masks. The evaluation form of
    //    `y` is built only for the consumers without the CRT tiles (see `ensure_y_ntt`).
    let t0 = Instant::now();
    let y_small = small_witness_tiles(y, r, m, threads);
    let mut y_ntt = if y_small.is_some() { Vec::new() } else { forward_i16_slice_par(y, threads) };
    let ensure_y_ntt = |v: &mut Vec<RqNtt>| {
        if v.len() != y.len() {
            *v = forward_i16_slice_par(y, threads);
        }
    };
    let t_hat =
        compute_inner_commit_t_hat_256_par(params, &cfg.seed_a_256, &y_ntt, y_small.as_ref(), m, threads);
    let t_hat_s = t0.elapsed().as_secs_f64();

    let t_u1 = Instant::now();
    let g_lift: [Rq; JL_LIFTS] = std::array::from_fn(|_| sample_zero_ct_rq(rng));
    let mut g_lift_hat = Vec::with_capacity(layout.g_lift_hat_len);
    for g in &g_lift {
        g_lift_hat.extend_from_slice(&decomp::dig_balanced(g, log_base, digits));
    }

    let (next_norm_opening, m_norm_hat) = if let Some(next_ell) = layout.next_norm_num_vars {
        let opening = ZkNormMaskOpening::sample_uniform(rng, next_ell);
        let packed = rel::pack_fq4_scalars(&opening.to_scalars());
        debug_assert_eq!(packed.len(), layout.m_norm_rings);
        let mut hat = Vec::with_capacity(layout.m_norm_hat_len);
        for ring in &packed {
            hat.extend_from_slice(&decomp::dig_balanced(ring, log_base, digits));
        }
        (Some(opening), hat)
    } else {
        (None, Vec::new())
    };

    let mut u1_fixed_msg = Vec::with_capacity(layout.u1_fixed_len());
    u1_fixed_msg.extend_from_slice(&t_hat);
    u1_fixed_msg.extend_from_slice(&g_lift_hat);
    u1_fixed_msg.extend_from_slice(&m_norm_hat);
    let u1_fixed = prg_matvec_256_i16_par(&cfg.seed_b_256, params.kappa_b, &u1_fixed_msg, 0, threads);

    // 2. Outer u_1 (+ separate u_JL at level 1) and bimodal Rej_0 JL BEFORE SC_norm.
    struct JlTrialData {
        commit_vec: Vec<Rq>,
        y_hat: Vec<[i16; D]>,
        b_hat: Vec<[i16; D]>,
        sign_mask: QuadSchnorrMask4,
        sign_mask_hat: Vec<[i16; D]>,
        r_blind_i16: Vec<[i16; D]>,
        r_blind_i32: Vec<[i32; D]>,
    }

    let jl_msg_cols = (JL_ZK_RINGS + 2) * digits; // y_hat (8*d) + b_hat (d) + sign_mask_hat (d)
    let masks_u1_s: f64;
    // Block-reused level: (seeds, block projections, committed digit planes, caps, time).
    #[allow(clippy::type_complexity)]
    let mut tower_out: Option<([[u8; 32]; JL_MAPS], Vec<[i64; JL_ZK_ROWS]>, Vec<[i16; D]>, ZkTowerCaps, f64)> =
        None;
    let (u1, u_jl, r_b_i16, r_b_i32, r_jl_i16, jl_out) = if cfg.jl_tower {
        let tw = layout.tower?;
        let tb = Instant::now();
        let r_b = zk::sample_crt_blinding_i16(rng, cfg.blind_bits, layout.r_b_len);
        blind_sample_s += tb.elapsed().as_secs_f64();
        let u1_blind = prg_matvec_256_i16_par(&cfg.seed_b_blind_256, params.kappa_b, &r_b, 0, threads);
        let u1: Vec<Rq> = u1_fixed.iter().zip(u1_blind.iter()).map(|(a, b)| a.add(b)).collect();
        absorb_rq_slice(tr, b"zk-fold-u1", &u1);
        masks_u1_s = t_u1.elapsed().as_secs_f64();

        // The map is fixed only after `u_1` binds `Y`; its image is committed, not published.
        let t_proj = Instant::now();
        let seeds = jl::squeeze_bimodal_jl_seeds(tr);
        #[allow(unused_mut)]
        let mut p = jl::tower_project_i16(&seeds, y, threads);
        #[cfg(test)]
        if let Some((blk, _)) = TOWER_TAMPER.with(|t| t.get()) {
            if let Some(pb) = p.get_mut(blk) {
                pb[0] += 1;
            }
        }
        let (top, mid, lo) = jl::tower_digit_planes(&p)?;
        let caps = params.tower_caps(rel.num_vars, rel.beta_l2, CHALLENGE_OP_NORM_MAX)?;
        let top_sq = jl::witness_l2_sq(&top);
        let ml_sq = jl::witness_l2_sq(&mid) + jl::witness_l2_sq(&lo);
        if top_sq > (caps.beta_top as u128).pow(2) || ml_sq > (caps.beta_ml as u128).pow(2) {
            // Probability at most 2^-142 for an honest witness of norm <= beta_in.
            return None;
        }
        debug_assert_eq!(top.len(), tw.plane_rings);
        let mut planes = Vec::with_capacity(jl::JL_TOWER_DIGITS * tw.plane_rings);
        planes.extend_from_slice(&top);
        planes.extend_from_slice(&mid);
        planes.extend_from_slice(&lo);
        let tb = Instant::now();
        let r_jl = zk::sample_crt_blinding_i16(rng, cfg.blind_bits, layout.r_jl_len);
        blind_sample_s += tb.elapsed().as_secs_f64();
        let seed_b_jl = cfg.seed_b_jl_256?;
        let seed_b_jl_blind = cfg.seed_b_jl_blind_256?;
        let c_msg = prg_matvec_256_i16_par(&seed_b_jl, params.jl_commit_rank(), &planes, 0, threads);
        let c_bl = prg_matvec_256_i16_par(&seed_b_jl_blind, params.jl_commit_rank(), &r_jl, 0, threads);
        let u_jl: Vec<Rq> = c_msg.iter().zip(c_bl.iter()).map(|(a, b)| a.add(b)).collect();
        jl::absorb_bimodal_jl_commitment(tr, &u_jl);
        tower_out = Some((seeds, p, planes, caps, t_proj.elapsed().as_secs_f64()));
        (u1, Some(u_jl), r_b, Vec::new(), r_jl, None)
    } else if cfg.separate_u_jl {
        assert!(!cfg.output_i32, "separate_u_jl is only supported on i16 levels");
        let tb = Instant::now();
        let r_b = zk::sample_crt_blinding_i16(rng, cfg.blind_bits, layout.r_b_len);
        blind_sample_s += tb.elapsed().as_secs_f64();
        let u1_blind = prg_matvec_256_i16_par(&cfg.seed_b_blind_256, params.kappa_b, &r_b, 0, threads);
        let u1: Vec<Rq> = u1_fixed
            .iter()
            .zip(u1_blind.iter())
            .map(|(a, b)| a.add(b))
            .collect();
        absorb_rq_slice(tr, b"zk-fold-u1", &u1);

        let seed_b_jl = cfg.seed_b_jl_256?;
        let seed_b_jl_blind = cfg.seed_b_jl_blind_256?;
        let b_jl_ntt =
            expand_prg_matrix_256_ntt_par(&seed_b_jl, params.kappa_b, 0, jl_msg_cols, threads);
        let b_jl_blind_ntt = expand_prg_matrix_256_ntt_par(
            &seed_b_jl_blind,
            params.kappa_b,
            0,
            layout.r_jl_len,
            threads,
        );
        masks_u1_s = t_u1.elapsed().as_secs_f64();

        let jl_out = jl::prove_bimodal_jl_512_i16_map(
            y,
            cfg.jl_ring,
            &jl_params,
            tr,
            rng,
            threads,
            |y_mask, sign, trial_tr, trial_rng| {
                let (y_hat, b_hat) = jl::decompose_jl_mask_and_sign(y_mask, sign, log_base, digits);
                let sign_mask = QuadSchnorrMask4::sample_uniform(trial_rng);
                let sign_mask_rq = rel::pack_fq4_scalars(&sign_mask.to_scalars());
                let sign_mask_hat = decomp::dig_balanced(&sign_mask_rq[0], log_base, digits);
                let tb = Instant::now();
                let r_jl = zk::sample_crt_blinding_i16(trial_rng, cfg.blind_bits, layout.r_jl_len);
                blind_sample_s += tb.elapsed().as_secs_f64();

                let mut msg_ntt = Vec::with_capacity(jl_msg_cols);
                for p in &y_hat {
                    msg_ntt.push(RqNtt::forward_i16(p));
                }
                for p in &b_hat {
                    msg_ntt.push(RqNtt::forward_i16(p));
                }
                for p in &sign_mask_hat {
                    msg_ntt.push(RqNtt::forward_i16(p));
                }
                let blind_ntt: Vec<RqNtt> = r_jl.iter().map(RqNtt::forward_i16).collect();

                let mut u_jl_try = Vec::with_capacity(params.kappa_b);
                for row in 0..params.kappa_b {
                    let mut acc = RqNttAcc::new();
                    let row_msg = &b_jl_ntt[row * jl_msg_cols..(row + 1) * jl_msg_cols];
                    for (a, x) in row_msg.iter().zip(msg_ntt.iter()) {
                        acc.mac(a, x);
                    }
                    let row_bl = &b_jl_blind_ntt[row * layout.r_jl_len..(row + 1) * layout.r_jl_len];
                    for (a, x) in row_bl.iter().zip(blind_ntt.iter()) {
                        acc.mac(a, x);
                    }
                    u_jl_try.push(acc.finish_rq());
                }
                jl::absorb_bimodal_jl_commitment(trial_tr, &u_jl_try);
                JlTrialData {
                    commit_vec: u_jl_try,
                    y_hat,
                    b_hat,
                    sign_mask,
                    sign_mask_hat,
                    r_blind_i16: r_jl,
                    r_blind_i32: Vec::new(),
                }
            },
        )?;
        let u_jl = jl_out.commit.commit_vec.clone();
        let r_jl = jl_out.commit.r_blind_i16.clone();
        (u1, Some(u_jl), r_b, Vec::new(), r_jl, Some(jl_out))
    } else {
        let fixed_len = layout.u1_fixed_len();
        let b_tail_ntt = expand_prg_matrix_256_ntt_par(
            &cfg.seed_b_256,
            params.kappa_b,
            fixed_len,
            jl_msg_cols,
            threads,
        );
        let b_blind_ntt = expand_prg_matrix_256_ntt_par(
            &cfg.seed_b_blind_256,
            params.kappa_b,
            0,
            layout.r_b_len,
            threads,
        );
        let output_i32 = cfg.output_i32;
        masks_u1_s = t_u1.elapsed().as_secs_f64();

        let jl_out = jl::prove_bimodal_jl_512_i16_map(
            y,
            cfg.jl_ring,
            &jl_params,
            tr,
            rng,
            threads,
            |y_mask, sign, trial_tr, trial_rng| {
                let (y_hat, b_hat) = jl::decompose_jl_mask_and_sign(y_mask, sign, log_base, digits);
                let sign_mask = QuadSchnorrMask4::sample_uniform(trial_rng);
                let sign_mask_rq = rel::pack_fq4_scalars(&sign_mask.to_scalars());
                let sign_mask_hat = decomp::dig_balanced(&sign_mask_rq[0], log_base, digits);

                let mut msg_ntt = Vec::with_capacity(jl_msg_cols);
                for p in &y_hat {
                    msg_ntt.push(RqNtt::forward_i16(p));
                }
                for p in &b_hat {
                    msg_ntt.push(RqNtt::forward_i16(p));
                }
                for p in &sign_mask_hat {
                    msg_ntt.push(RqNtt::forward_i16(p));
                }

                let (r_blind_i16, r_blind_i32, blind_ntt) = if output_i32 {
                    let tb = Instant::now();
                    let rb = zk::sample_crt_blinding_i32(trial_rng, cfg.blind_bits, layout.r_b_len);
                    blind_sample_s += tb.elapsed().as_secs_f64();
                    let ntt: Vec<RqNtt> = rb
                        .iter()
                        .map(|p| RqNtt::forward(&rel::i32_poly_to_rq(p)))
                        .collect();
                    (Vec::new(), rb, ntt)
                } else {
                    let tb = Instant::now();
                    let rb = zk::sample_crt_blinding_i16(trial_rng, cfg.blind_bits, layout.r_b_len);
                    blind_sample_s += tb.elapsed().as_secs_f64();
                    let ntt: Vec<RqNtt> = rb.iter().map(RqNtt::forward_i16).collect();
                    (rb, Vec::new(), ntt)
                };

                let mut u1_try = Vec::with_capacity(params.kappa_b);
                for row in 0..params.kappa_b {
                    let mut acc = RqNttAcc::new();
                    let row_msg = &b_tail_ntt[row * jl_msg_cols..(row + 1) * jl_msg_cols];
                    for (a, x) in row_msg.iter().zip(msg_ntt.iter()) {
                        acc.mac(a, x);
                    }
                    let row_bl = &b_blind_ntt[row * layout.r_b_len..(row + 1) * layout.r_b_len];
                    for (a, x) in row_bl.iter().zip(blind_ntt.iter()) {
                        acc.mac(a, x);
                    }
                    u1_try.push(u1_fixed[row].add(&acc.finish_rq()));
                }
                absorb_rq_slice(trial_tr, b"zk-fold-u1", &u1_try);
                JlTrialData {
                    commit_vec: u1_try,
                    y_hat,
                    b_hat,
                    sign_mask,
                    sign_mask_hat,
                    r_blind_i16,
                    r_blind_i32,
                }
            },
        )?;
        let u1 = jl_out.commit.commit_vec.clone();
        let rb16 = jl_out.commit.r_blind_i16.clone();
        let rb32 = jl_out.commit.r_blind_i32.clone();
        (u1, None, rb16, rb32, Vec::new(), Some(jl_out))
    };

    // 3. Sign Schnorr b^2 == 1 (mod q), producing 8 base-field ct_rows for next_rel.
    let t0 = Instant::now();
    let (sign_schnorr, next_ct_rows) = match &jl_out {
        Some(jo) => {
            let (sign_schnorr, chi_b) =
                sumcheck_ext::prove_sign_schnorr(jo.sign, &jo.commit.sign_mask, tr);
            let sign_claim =
                quad_schnorr_claim_from_proof(&sign_schnorr, Fq4::ONE, Fq4::ZERO, Fq4::ONE, chi_b);
            let rows = rel::sign_schnorr_ct_rows(
                layout.b_hat_off,
                &layout.sign_mask_spec(params),
                log_base,
                digits,
                &sign_claim,
            );
            (Some(sign_schnorr), rows.to_vec())
        }
        None => (None, Vec::new()),
    };
    let sign_schnorr_s = t0.elapsed().as_secs_f64();

    // 4. Exact-norm cubic SC_norm + 3-scalar Y-Schnorr over Y_{l-1} (strictly after Rej_0).
    let t0 = Instant::now();
    let (norm_proof, norm_final, chi_y) = match segments {
        None => sumcheck_ext::prove_exact_norm_zk_i16_with_threads(
            y,
            incoming_norm.norm_num_vars,
            rel.beta_l2,
            &norm_opening.cubic_mask,
            &norm_opening.y_schnorr_mask,
            tr,
            threads,
        ),
        Some(sg) => sumcheck_ext::prove_segmented_norm_zk_i16(
            y,
            sg,
            incoming_norm.norm_num_vars,
            &norm_opening.cubic_mask,
            &norm_opening.y_schnorr_mask,
            tr,
            threads,
        ),
    };
    // The constant-term rows below use only `(sigma, rho, Schnorr)`; the individual selectors
    // are informational and left at zero for the segmented check.
    let (i_sq, w_pow, i_bool) = match segments {
        None => sumcheck_ext::eval_norm_selectors_fq4(
            rel.num_vars,
            incoming_norm.norm_num_vars,
            &norm_final.sigma,
        ),
        Some(_) => (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO),
    };
    let norm_claim = ExactNormZkFinalClaim {
        sumcheck: ExactNormVerifierClaim {
            gamma: norm_final.gamma,
            rho: norm_final.rho,
            sigma: norm_final.sigma,
            e_final: norm_final.e_final,
            i_sq,
            w_pow,
            i_bool,
            a_coeff: norm_final.a_coeff,
            b_coeff: norm_final.b_coeff,
        },
        schnorr: quad_schnorr_claim_from_proof(
            &norm_proof.schnorr,
            norm_final.a_coeff,
            norm_final.b_coeff,
            norm_final.e_final,
            chi_y,
        ),
    };
    let norm_ct_rows =
        rel::exact_norm_schnorr_ct_rows(rel.num_vars, &incoming_norm.mask_spec, &norm_claim);

    let mut all_ct_rows = Vec::with_capacity(rel.ct_rows.len() + norm_ct_rows.len());
    all_ct_rows.extend_from_slice(&rel.ct_rows);
    all_ct_rows.extend_from_slice(&norm_ct_rows);
    let sc_norm_s = t0.elapsed().as_secs_f64();

    // 5. Three masked constant-term lifts combining JL maps and all ct_rows (fused with forward NTT
    //    and b_in inner products so agg reuses lifts_ntt directly with zero redundant forward NTTs).
    let t_lifts_pre = Instant::now();
    let omegas = squeeze_omegas(tr);
    let gammas = layout.tower.map(|tw| squeeze_tower_gammas(tr, tw.n_blocks));
    let ct_weights = squeeze_ct_weights(tr, all_ct_rows.len());
    let ct_w_slices: [&[F]; JL_LIFTS] = [
        ct_weights[0].as_slice(),
        ct_weights[1].as_slice(),
        ct_weights[2].as_slice(),
    ];
    let lifts_squeeze_s = t_lifts_pre.elapsed().as_secs_f64();
    // Block-reused projection: the lifts are only streamed for their inner products with `y`;
    // the aggregation regenerates them from the block map's NTT tables (same values).
    let mut lazy_tables = None;
    let (lifts_ntt, b_in_lifts, mut lift_t) = if let (Some(tw), Some(g)) = (&tower_out, &gammas) {
        let t_bl = Instant::now();
        let block_lifts = jl::tower_block_lifts(&tw.0, &omegas, y.len(), threads);
        let bl_s = t_bl.elapsed().as_secs_f64();
        let lazy = rel::ct_rows_support_ntt(&all_ct_rows);
        // Lifts regenerated by the aggregation: only their inner products with `y` are needed,
        // and those collapse over the blocks before any transform.
        let collapsed = if lazy {
            rel::tower_lifts_inner_from_coeffs(&block_lifts, g, &all_ct_rows, &ct_w_slices, y, threads)
                .map(|(b_in, t)| ([Vec::new(), Vec::new(), Vec::new()], b_in, t))
        } else {
            None
        };
        let mut out = match collapsed {
            Some(out) => out,
            None => {
                ensure_y_ntt(&mut y_ntt);
                rel::tower_lifts_ntt_and_inner_fused(
                    &block_lifts,
                    g,
                    &all_ct_rows,
                    &ct_w_slices,
                    &y_ntt,
                    threads,
                    !lazy,
                )
            }
        };
        if lazy {
            lazy_tables = Some(rel::TowerLiftTables::from_block_lifts(&block_lifts, g.clone(), threads));
        }
        out.2.jl_lifts_map_s += bl_s;
        out
    } else if cfg.jl_ring {
        ensure_y_ntt(&mut y_ntt);
        rel::ring_lifts_ntt_and_inner(&jl_out.as_ref()?.jl_seeds, &omegas, &all_ct_rows, &ct_w_slices, &y_ntt, threads)
    } else {
        ensure_y_ntt(&mut y_ntt);
        rel::build_three_lifts_ntt_and_inner_with_threads(
            &jl_out.as_ref()?.jl_seeds,
            [jl::JL_ZK_NONCE; JL_MAPS],
            &omegas,
            &all_ct_rows,
            &ct_w_slices,
            &y_ntt,
            threads,
        )
    };
    // The cross terms read the witness from the CRT tiles when those exist.
    let t_y_drop = Instant::now();
    if y_small.is_some() {
        y_ntt = Vec::new();
    }
    let y_ntt_drop_s = t_y_drop.elapsed().as_secs_f64();
    let lifts_prep_s = lifts_squeeze_s + lift_t.lifts_prep_s;
    let lifts_alloc_s = lift_t.lifts_alloc_s;
    let jl_lifts_map_s = lift_t.jl_lifts_map_s;
    let jl_lifts_ct_s = lift_t.jl_lifts_ct_s;

    let t0 = Instant::now();
    let mut lift_omegas_rq = [[Rq::zero(); JL_ZK_RINGS]; JL_LIFTS];
    let mut lift_sign_scalars = [F::ZERO; JL_LIFTS];
    let mut b_lifts = [Rq::zero(); JL_LIFTS];
    if let (Some(tw), Some(g)) = (&tower_out, &gammas) {
        // b_tilde_k = <lift_k, Y> + g_lift_k - sum_b gamma_{k,b} <Omega_k, P_b>.
        for k in 0..JL_LIFTS {
            lift_omegas_rq[k] = jl::jl_mask_lift_weights(&omegas[k]);
            let q_k = tower_weighted_projection(&g[k], &tw.1);
            let mut acc = RqNttAcc::new();
            for u in 0..JL_ZK_RINGS {
                acc.mac(&RqNtt::forward(&lift_omegas_rq[k][u]), &RqNtt::forward(&q_k[u]));
            }
            b_lifts[k] = b_in_lifts[k].add(&g_lift[k]).sub(&acc.finish_rq());
            #[cfg(test)]
            if let Some((_, true)) = TOWER_TAMPER.with(|t| t.get()) {
                let mut want = F::ZERO;
                for (ct_row, &w) in all_ct_rows.iter().zip(ct_weights[k].iter()) {
                    want = want.add(w.mul(ct_row.rhs));
                }
                b_lifts[k].0[0] = want;
            }
        }
    }
    let jl_out = match jl_out {
        Some(jo) => jo,
        None => {
            absorb_rq_slice(tr, b"zk-fold-b-lifts", &b_lifts);
            lift_t.b_in_s += t0.elapsed().as_secs_f64();
            return finish_tower_fold(
                TowerFoldState {
                    rel,
                    y,
                    params,
                    cfg,
                    layout: &layout,
                    tr,
                    rng,
                    sampler: &mut sampler,
                    threads,
                    y_ntt,
                    y_small,
                    lifts_ntt,
                    lazy_lifts: lazy_tables.map(|t| (t, all_ct_rows, ct_weights)),
                    b_lifts,
                    lift_omegas_rq,
                    gammas: gammas?,
                    tower: tower_out?,
                    u1,
                    u_jl,
                    r_b_i16,
                    r_jl_i16,
                    t_hat,
                    g_lift_hat,
                    m_norm_hat,
                    next_ct_rows,
                    next_norm_opening,
                    norm_proof,
                    timings: ZkFoldProveStepTimings {
                        header_s,
                        t_hat_s,
                        masks_u1_s,
                        sign_schnorr_s,
                        sc_norm_s,
                        lifts_prep_s: lifts_squeeze_s + lift_t.lifts_prep_s,
                        lifts_alloc_s: lift_t.lifts_alloc_s,
                        jl_lifts_map_s: lift_t.jl_lifts_map_s,
                        jl_lifts_ct_s: lift_t.jl_lifts_ct_s,
                        b_lifts_s: lift_t.b_in_s,
                        ..Default::default()
                    },
                    blind_sample_s,
                    total_t0,
                },
            );
        }
    };
    let p_jl_maps = jl_out.p_jl_as_maps();
    let y_mask_rings_i64 = jl_out.y_mask_as_rings();
    let y_mask_rq: [Rq; JL_ZK_RINGS] = std::array::from_fn(|u| {
        let mut coeffs = [F::ZERO; D];
        for c in 0..D {
            coeffs[c] = i64_to_f(y_mask_rings_i64[u][c]);
        }
        Rq(coeffs)
    });
    let y_mask_ntt: [RqNtt; JL_ZK_RINGS] = std::array::from_fn(|u| RqNtt::forward(&y_mask_rq[u]));
    let sign_f = i64_to_f(jl_out.sign as i64);

    for k in 0..JL_LIFTS {
        lift_omegas_rq[k] = jl::jl_mask_lift_weights(&omegas[k]);
        lift_sign_scalars[k] = jl::lift_expected_ct(&omegas[k], &p_jl_maps);

        let mut mask_inner = RqNttAcc::new();
        for u in 0..JL_ZK_RINGS {
            mask_inner.mac(&RqNtt::forward(&lift_omegas_rq[k][u]), &y_mask_ntt[u]);
        }
        let mut b_k = b_in_lifts[k]
            .add(&mask_inner.finish_rq())
            .add(&g_lift[k]);
        b_k.0[0] = b_k.0[0].sub(lift_sign_scalars[k].mul(sign_f));
        b_lifts[k] = b_k;
    }
    absorb_rq_slice(tr, b"zk-fold-b-lifts", &b_lifts);
    let b_lifts_s = lift_t.b_in_s + t0.elapsed().as_secs_f64();

    // 6. Full-ring aggregation + symmetric cross-terms h_hat + blinded u_2.
    let t0 = Instant::now();
    let (alpha, _) = squeeze_zk_fold_alpha(tr, rel, cfg)?;
    let use_phi_ntt = y_small.is_none();
    let (phi_flat_opt, phi_ntt_opt, b_agg) = if use_phi_ntt {
        let (pn, b) = rel.aggregate_with_lifts_ntt_to_ntt_with_threads(
            &lifts_ntt,
            &b_lifts,
            &alpha,
            threads,
        );
        (None, Some(pn), b)
    } else {
        let (pf, b) = rel.aggregate_with_lifts_ntt_flat_with_threads(
            &lifts_ntt,
            &b_lifts,
            &alpha,
            threads,
        );
        (Some(pf), None, b)
    };
    drop(lifts_ntt);
    let agg_s = t0.elapsed().as_secs_f64();
    let lift_alphas: [Rq; JL_LIFTS] = [
        alpha[rel.rows.len()],
        alpha[rel.rows.len() + 1],
        alpha[rel.rows.len() + 2],
    ];

    let t0 = Instant::now();
    let h_polys = if let Some(ref phi_ntt) = phi_ntt_opt {
        compute_cross_terms_from_ntt_par(phi_ntt, &y_ntt, y.len(), r, m, threads)
    } else {
        compute_cross_terms_flat_par(phi_flat_opt.as_ref().unwrap(), &y_ntt, y_small.as_ref(), y.len(), r, m, threads)
    };
    drop(y_small);
    drop(y_ntt);
    let mut h_hat = Vec::with_capacity(layout.h_hat_len);
    for h_ij in &h_polys {
        h_hat.extend_from_slice(&decomp::dig_balanced(h_ij, log_base, digits));
    }
    let h_cross_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let u2_msg = prg_matvec_256_i16_par(&cfg.seed_d_256, params.kappa_d, &h_hat, 0, threads);
    let (r_d_i16, r_d_i32, u2_blind) = if cfg.output_i32 {
        let tb = Instant::now();
        let rd = zk::sample_crt_blinding_i32(rng, cfg.blind_bits, layout.r_d_len);
        blind_sample_s += tb.elapsed().as_secs_f64();
        let bl = prg_matvec_256_i32_par(&cfg.seed_d_blind_256, params.kappa_d, &rd, 0, threads);
        (Vec::new(), rd, bl)
    } else {
        let tb = Instant::now();
        let rd = zk::sample_crt_blinding_i16(rng, cfg.blind_bits, layout.r_d_len);
        blind_sample_s += tb.elapsed().as_secs_f64();
        let bl = prg_matvec_256_i16_par(&cfg.seed_d_blind_256, params.kappa_d, &rd, 0, threads);
        (rd, Vec::new(), bl)
    };
    let u2: Vec<Rq> = u2_msg
        .iter()
        .zip(u2_blind.iter())
        .map(|(a, b)| a.add(b))
        .collect();
    absorb_rq_slice(tr, b"zk-fold-u2", &u2);
    let u2_s = t0.elapsed().as_secs_f64();

    // 7. Draw folding challenges c_0..c_{r-1} and fold z = sum_i c_i * s_i over Z.
    let t0 = Instant::now();
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }
    let z = fold_z_par(y, &challenges, r, m, threads);

    // 8. Assemble outgoing witness (I16 for Y_1..Y_5, unsplit I32 for Y_6) with trailing x_slack.
    let next_y = if cfg.output_i32 {
        let mut y_body = Vec::with_capacity(layout.num_vars);
        for poly in &z {
            let mut wide = [0i32; D];
            for k in 0..D {
                wide[k] = i32::try_from(poly[k]).ok()?;
            }
            y_body.push(wide);
        }
        for p in &t_hat {
            y_body.push(p.map(|v| v as i32));
        }
        for p in &g_lift_hat {
            y_body.push(p.map(|v| v as i32));
        }
        for p in &m_norm_hat {
            y_body.push(p.map(|v| v as i32));
        }
        for p in &jl_out.commit.y_hat {
            y_body.push(p.map(|v| v as i32));
        }
        for p in &jl_out.commit.b_hat {
            y_body.push(p.map(|v| v as i32));
        }
        for p in &jl_out.commit.sign_mask_hat {
            y_body.push(p.map(|v| v as i32));
        }
        for p in &h_hat {
            y_body.push(p.map(|v| v as i32));
        }
        y_body.extend_from_slice(&r_b_i32);
        y_body.extend_from_slice(&r_d_i32);
        debug_assert_eq!(y_body.len(), layout.x_slack_off);
        let x_slack = sumcheck_ext::build_norm_slack_ring_i32(&y_body, params.beta_out)?;
        y_body.push(x_slack);
        debug_assert_eq!(y_body.len(), layout.num_vars);
        ZkFoldWitness::I32(y_body)
    } else {
        let mut y_body = Vec::with_capacity(layout.num_vars);
        match params.split_base {
            Some(base) => {
                let mut z0_vec = Vec::with_capacity(m);
                let mut z1_vec = Vec::with_capacity(m);
                for poly in &z {
                    let (z0, z1) = decomp::try_split_z(poly, base)?;
                    z0_vec.push(z0);
                    z1_vec.push(z1);
                }
                y_body.extend_from_slice(&z0_vec);
                y_body.extend_from_slice(&z1_vec);
            }
            None => {
                for poly in &z {
                    let mut narrow = [0i16; D];
                    for k in 0..D {
                        narrow[k] = i16::try_from(poly[k]).ok()?;
                    }
                    y_body.push(narrow);
                }
            }
        }
        y_body.extend_from_slice(&t_hat);
        y_body.extend_from_slice(&g_lift_hat);
        y_body.extend_from_slice(&m_norm_hat);
        y_body.extend_from_slice(&jl_out.commit.y_hat);
        y_body.extend_from_slice(&jl_out.commit.b_hat);
        y_body.extend_from_slice(&jl_out.commit.sign_mask_hat);
        y_body.extend_from_slice(&h_hat);
        y_body.extend_from_slice(&r_b_i16);
        y_body.extend_from_slice(&r_jl_i16);
        y_body.extend_from_slice(&r_d_i16);
        debug_assert_eq!(y_body.len(), layout.x_slack_off);
        let x_slack = sumcheck_ext::build_norm_slack_ring_i16(&y_body, params.beta_out)?;
        y_body.push(x_slack);
        debug_assert_eq!(y_body.len(), layout.num_vars);
        ZkFoldWitness::I16(y_body)
    };
    let z_fold_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let phi_in = if let Some(pn) = phi_ntt_opt.as_deref() {
        PhiInput::Ntt(pn)
    } else {
        PhiInput::Flat(phi_flat_opt.as_deref().unwrap())
    };
    let next_rel = build_next_relation_zk_with_threads(
        params,
        cfg,
        &layout,
        &u1,
        u_jl.as_deref(),
        &u2,
        phi_in,
        &b_agg,
        &lift_alphas,
        Row4aJl::Masked { lift_omegas_rq: &lift_omegas_rq, lift_sign_scalars: &lift_sign_scalars },
        &challenges,
        next_ct_rows,
        threads,
    );
    let next_rel_s = t0.elapsed().as_secs_f64();

    let proof = ZkLevelProof {
        u1,
        u_jl,
        p_jl: jl_out.p_jl.to_vec(),
        sign_schnorr,
        norm_proof,
        b_lifts,
        u2,
    };
    let mut timings_out = ZkFoldProveStepTimings {
        header_s,
        t_hat_s,
        masks_u1_s,
        blind_sample_s,
        jl_gauss_s: jl_out.timings.gauss_s,
        jl_commit_s: jl_out.timings.commit_s,
        jl_proj_s: jl_out.timings.proj_s,
        jl_total_s: jl_out.timings.total_s,
        sign_schnorr_s,
        sc_norm_s,
        lifts_prep_s,
        lifts_alloc_s,
        jl_lifts_map_s,
        jl_lifts_ct_s,
        y_ntt_drop_s,
        b_lifts_s,
        agg_s,
        h_cross_s,
        u2_s,
        z_fold_s,
        next_rel_s,
        total_s: total_t0.elapsed().as_secs_f64(),
    };
    crate::vtime::add("p_fold_lifts", jl_lifts_map_s + jl_lifts_ct_s + b_lifts_s);
    crate::vtime::add("p_fold_agg", agg_s);
    crate::vtime::add("p_fold_cross", h_cross_s);
    let timings = core::mem::take(&mut timings_out);
    Some(ZkFoldProverOutput {
        proof,
        next_rel,
        next_y,
        next_norm_spec: layout.next_norm_spec(params),
        next_norm_opening,
        next_segments: None,
        jl_tries: jl_out.tries,
        timings,
    })
}

/// Prover state handed from the shared first half of a ZK fold to the second half of a
/// block-reused projection level.
struct TowerFoldState<'a, 'b, R, S> {
    rel: &'a LinearRelation,
    y: &'a [[i16; D]],
    params: &'a LevelParams,
    cfg: &'a ZkLevelConfig,
    layout: &'a ZkFoldLayout,
    tr: &'b mut Transcript,
    rng: &'b mut R,
    sampler: &'b mut S,
    threads: usize,
    y_ntt: Vec<RqNtt>,
    y_small: Option<crate::mac16::crt2::SmallWitnessTiles<'a>>,
    lifts_ntt: [Vec<RqNtt>; JL_LIFTS],
    /// Instead of `lifts_ntt`: the block map's NTT tables, the constant-term rows and their
    /// lift weights, from which the aggregation regenerates the lifts.
    lazy_lifts: Option<(rel::TowerLiftTables, Vec<CtRow>, [Vec<F>; JL_LIFTS])>,
    b_lifts: [Rq; JL_LIFTS],
    lift_omegas_rq: [[Rq; JL_ZK_RINGS]; JL_LIFTS],
    gammas: [Vec<F>; JL_LIFTS],
    #[allow(clippy::type_complexity)]
    tower: ([[u8; 32]; JL_MAPS], Vec<[i64; JL_ZK_ROWS]>, Vec<[i16; D]>, ZkTowerCaps, f64),
    u1: Vec<Rq>,
    u_jl: Option<Vec<Rq>>,
    r_b_i16: Vec<[i16; D]>,
    r_jl_i16: Vec<[i16; D]>,
    t_hat: Vec<[i16; D]>,
    g_lift_hat: Vec<[i16; D]>,
    m_norm_hat: Vec<[i16; D]>,
    next_ct_rows: Vec<CtRow>,
    next_norm_opening: Option<ZkNormMaskOpening>,
    norm_proof: ExactNormZkProof,
    timings: ZkFoldProveStepTimings,
    blind_sample_s: f64,
    total_t0: Instant,
}

/// Second half of a block-reused projection level: aggregation, cross terms, `u_2`, folding,
/// and the outgoing witness `(body, p_top, p_mid, p_lo, three slack rings)`.
fn finish_tower_fold<C, S, R>(st: TowerFoldState<'_, '_, R, S>) -> Option<ZkFoldProverOutput>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    let TowerFoldState {
        rel,
        y,
        params,
        cfg,
        layout,
        tr,
        rng,
        sampler,
        threads,
        mut y_ntt,
        y_small,
        lifts_ntt,
        lazy_lifts,
        b_lifts,
        lift_omegas_rq,
        gammas,
        tower,
        u1,
        u_jl,
        r_b_i16,
        r_jl_i16,
        t_hat,
        g_lift_hat,
        m_norm_hat,
        next_ct_rows,
        next_norm_opening,
        norm_proof,
        mut timings,
        mut blind_sample_s,
        total_t0,
    } = st;
    let (_, _, planes, caps, proj_s) = tower;
    let tw = layout.tower?;
    let r = params.r;
    let m = layout.m;
    let digits = params.digits;
    let log_base = params.digit_log_base;

    let t_y_drop = Instant::now();
    if y_small.is_some() {
        y_ntt = Vec::new();
    }
    timings.y_ntt_drop_s = t_y_drop.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let (alpha, rank_one) = squeeze_zk_fold_alpha(tr, rel, cfg)?;
    let use_phi_ntt = y_small.is_none();
    let (phi_flat_opt, phi_ntt_opt, b_agg) = if let Some((tb, ct_rows, ctw)) = &lazy_lifts {
        let ctw: [&[F]; JL_LIFTS] = [&ctw[0], &ctw[1], &ctw[2]];
        // Rank-one rows: the same weighted row sums of the shared matrices as the verifier, so
        // each shared matrix entry is expanded once per row index instead of once per object.
        let shared = rank_one
            .as_ref()
            .filter(|_| shared_rows_enabled())
            .map(|f| crate::shared_agg::SharedRowSums::build(rel, f, None, None, threads));
        let extra = shared.as_ref().map(|s| s.extra_terms()).unwrap_or_default();
        let agg_rel = shared.as_ref().map_or(rel, |s| &s.residual);
        if use_phi_ntt {
            let (pn, b) = agg_rel
                .aggregate_with_tower_lifts_and_ct_rows_to_ntt(tb, ct_rows, &ctw, &b_lifts, &alpha, &extra, None, threads);
            (None, Some(pn), b)
        } else {
            let (pf, b) =
                agg_rel.aggregate_with_tower_lifts_flat_with_threads(tb, ct_rows, &ctw, &b_lifts, &alpha, &extra, threads);
            (Some(pf), None, b)
        }
    } else if use_phi_ntt {
        let (pn, b) = rel.aggregate_with_lifts_ntt_to_ntt_with_threads(&lifts_ntt, &b_lifts, &alpha, threads);
        (None, Some(pn), b)
    } else {
        let (pf, b) = rel.aggregate_with_lifts_ntt_flat_with_threads(&lifts_ntt, &b_lifts, &alpha, threads);
        (Some(pf), None, b)
    };
    drop(lifts_ntt);
    drop(lazy_lifts);
    timings.agg_s = t0.elapsed().as_secs_f64();
    crate::vtime::add(
        "p_l0_lifts",
        timings.jl_lifts_map_s + timings.jl_lifts_ct_s + timings.b_lifts_s,
    );
    crate::vtime::add("p_l0_agg", timings.agg_s);
    let lift_alphas: [Rq; JL_LIFTS] =
        [alpha[rel.rows.len()], alpha[rel.rows.len() + 1], alpha[rel.rows.len() + 2]];

    let t0 = Instant::now();
    let h_polys = if let Some(ref phi_ntt) = phi_ntt_opt {
        compute_cross_terms_from_ntt_par(phi_ntt, &y_ntt, y.len(), r, m, threads)
    } else {
        compute_cross_terms_flat_par(phi_flat_opt.as_ref().unwrap(), &y_ntt, y_small.as_ref(), y.len(), r, m, threads)
    };
    drop(y_small);
    drop(y_ntt);
    let mut h_hat = Vec::with_capacity(layout.h_hat_len);
    for h_ij in &h_polys {
        h_hat.extend_from_slice(&decomp::dig_balanced(h_ij, log_base, digits));
    }
    timings.h_cross_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let u2_msg = prg_matvec_256_i16_par(&cfg.seed_d_256, params.kappa_d, &h_hat, 0, threads);
    let tb = Instant::now();
    let r_d = zk::sample_crt_blinding_i16(rng, cfg.blind_bits, layout.r_d_len);
    blind_sample_s += tb.elapsed().as_secs_f64();
    let u2_blind = prg_matvec_256_i16_par(&cfg.seed_d_blind_256, params.kappa_d, &r_d, 0, threads);
    let u2: Vec<Rq> = u2_msg.iter().zip(u2_blind.iter()).map(|(a, b)| a.add(b)).collect();
    absorb_rq_slice(tr, b"zk-fold-u2", &u2);
    timings.u2_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }
    let z = fold_z_par(y, &challenges, r, m, threads);
    let mut y_body = Vec::with_capacity(layout.num_vars);
    match params.split_base {
        Some(base) => {
            let mut z1_vec = Vec::with_capacity(m);
            for poly in &z {
                let (z0, z1) = decomp::try_split_z(poly, base)?;
                y_body.push(z0);
                z1_vec.push(z1);
            }
            y_body.extend_from_slice(&z1_vec);
        }
        None => {
            for poly in &z {
                let mut narrow = [0i16; D];
                for k in 0..D {
                    narrow[k] = i16::try_from(poly[k]).ok()?;
                }
                y_body.push(narrow);
            }
        }
    }
    y_body.extend_from_slice(&t_hat);
    y_body.extend_from_slice(&g_lift_hat);
    y_body.extend_from_slice(&m_norm_hat);
    y_body.extend_from_slice(&h_hat);
    y_body.extend_from_slice(&r_b_i16);
    y_body.extend_from_slice(&r_d);
    debug_assert_eq!(y_body.len(), tw.top_off);
    let rest_sq = jl::witness_l2_sq(&y_body);
    let top_sq = jl::witness_l2_sq(&planes[..tw.plane_rings]);
    let ml_sq = jl::witness_l2_sq(&planes[tw.plane_rings..]) + jl::witness_l2_sq(&r_jl_i16);
    y_body.extend_from_slice(&planes);
    y_body.extend_from_slice(&r_jl_i16);
    debug_assert_eq!(y_body.len(), layout.x_slack_off);
    y_body.push(sumcheck_ext::build_norm_slack_from_l2_sq(rest_sq, caps.beta_rest)?);
    y_body.push(sumcheck_ext::build_norm_slack_from_l2_sq(top_sq, caps.beta_top)?);
    y_body.push(sumcheck_ext::build_norm_slack_from_l2_sq(ml_sq, caps.beta_ml)?);
    debug_assert_eq!(y_body.len(), layout.num_vars);
    timings.z_fold_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let phi_in = if let Some(pn) = phi_ntt_opt.as_deref() {
        PhiInput::Ntt(pn)
    } else {
        PhiInput::Flat(phi_flat_opt.as_deref().unwrap())
    };
    let next_rel = build_next_relation_zk_with_threads(
        params,
        cfg,
        layout,
        &u1,
        u_jl.as_deref(),
        &u2,
        phi_in,
        &b_agg,
        &lift_alphas,
        Row4aJl::Tower { omega_rings: &lift_omegas_rq, gammas: &gammas },
        &challenges,
        next_ct_rows,
        threads,
    );
    timings.next_rel_s = t0.elapsed().as_secs_f64();
    timings.blind_sample_s = blind_sample_s;
    timings.jl_proj_s = proj_s;
    timings.jl_total_s = proj_s;
    timings.total_s = total_t0.elapsed().as_secs_f64();

    Some(ZkFoldProverOutput {
        proof: ZkLevelProof {
            u1,
            u_jl,
            p_jl: Vec::new(),
            sign_schnorr: None,
            norm_proof,
            b_lifts,
            u2,
        },
        next_rel,
        next_y: ZkFoldWitness::I16(y_body),
        next_norm_spec: layout.next_norm_spec(params),
        next_norm_opening,
        next_segments: Some(layout.tower_segments(&caps)?),
        jl_tries: 1,
        timings,
    })
}

/// Matrix-vector product `M[:, col_start .. col_start + v.len()] * v` for a 256-bit seeded
/// AES-128-CTR PRG matrix and signed `i32` vector `v`.
fn prg_matvec_256_i32_par(
    seed: &[u8; 32],
    rows: usize,
    v: &[[i32; D]],
    col_start: usize,
    threads: usize,
) -> Vec<Rq> {
    if rows == 0 {
        return Vec::new();
    }
    if v.is_empty() {
        return vec![Rq::zero(); rows];
    }
    let key = Aes128Key::from_seed_256_ntt(seed);
    let v_ntt: Vec<RqNtt> = v
        .iter()
        .map(|p| RqNtt::forward(&rel::i32_poly_to_rq(p)))
        .collect();
    let workers = threads.max(1).min(rows);
    if workers <= 1 || v.len() < 64 {
        let mut out = Vec::with_capacity(rows);
        for row_idx in 0..rows {
            let mut acc = RqNttAcc::new();
            for (off, vn) in v_ntt.iter().enumerate() {
                acc.mac(&key.expand_rq_ntt(row_idx, col_start + off), vn);
            }
            out.push(acc.finish_rq());
        }
        return out;
    }

    let key_ref = &key;
    let v_ntt_ref = &v_ntt;
    let mut out = vec![Rq::zero(); rows];
    let chunk = crate::pool::split_len(rows, workers);
    crate::pool::par_chunks_mut(workers, &mut out, chunk, |idx, dst| {
        let row_lo = idx * chunk;
        for (off_r, slot) in dst.iter_mut().enumerate() {
            let row_idx = row_lo + off_r;
            let mut acc = RqNttAcc::new();
            for (off, vn) in v_ntt_ref.iter().enumerate() {
                acc.mac(&key_ref.expand_rq_ntt(row_idx, col_start + off), vn);
            }
            *slot = acc.finish_rq();
        }
    });
    out
}

/// Window `[c0, c1)` of the root aggregation of a block-reused level folded with the level's
/// challenges: `sum_{col in [c0, c1)} c_{col div m} phi[col]` at position `col mod m`. Absorbs
/// `u_2` and draws the challenges on `tr` as the verifier would.
#[allow(clippy::too_many_arguments)]
fn level0_window_phi_c<C, S>(
    rel: &LinearRelation,
    proof: &ZkLevelProof,
    jl_seeds: &[[u8; 32]; JL_MAPS],
    omegas: &[[[F; jl::JL_ROWS]; JL_MAPS]; JL_LIFTS],
    gammas: &[Vec<F>; JL_LIFTS],
    rank_one: Option<&crate::shared_agg::RankOneFactors>,
    ct_rows: &[CtRow],
    ct_w_slices: &[&[F]; JL_LIFTS],
    alpha: &[Rq],
    (c0, c1): (usize, usize),
    r: usize,
    m: usize,
    tr: &mut Transcript,
    sampler: &mut S,
    threads: usize,
) -> Option<Vec<Rq>>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    if !rel::ct_rows_support_ntt(ct_rows) || m == 0 {
        return None;
    }
    let tables = rel::TowerLiftTables::new(jl_seeds, omegas, gammas.clone(), rel.num_vars, threads);
    let shared = rank_one.map(|f| crate::shared_agg::SharedRowSums::build(rel, f, Some((c0, c1)), None, threads));
    let extra = shared.as_ref().map(|s| s.extra_terms()).unwrap_or_default();
    let agg_rel = shared.as_ref().map_or(rel, |s| &s.residual);
    if rel::use_folded_phi_c_agg() {
        absorb_rq_slice(tr, b"zk-fold-u2", &proof.u2);
        let c_ntt: Vec<RqNtt> =
            (0..r).map(|_| rel::l0_kernels::rq_forward(&sampler(tr).to_rq())).collect();
        let (phi_c, _) = agg_rel.aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c(
            &tables,
            ct_rows,
            ct_w_slices,
            &proof.b_lifts,
            alpha,
            &extra,
            &c_ntt,
            r,
            m,
            Some((c0, c1)),
            threads,
        );
        return Some(phi_c);
    }
    let (pn, _) = agg_rel.aggregate_with_tower_lifts_and_ct_rows_to_ntt(
        &tables, ct_rows, ct_w_slices, &proof.b_lifts, alpha, &extra, Some((c0, c1)), threads,
    );
    absorb_rq_slice(tr, b"zk-fold-u2", &proof.u2);
    let c_ntt: Vec<RqNtt> = (0..r).map(|_| RqNtt::forward(&sampler(tr).to_rq())).collect();
    let mut acc = vec![RqNtt::zero(); m];
    let mut touched = vec![false; m];
    for (k, v) in pn.iter().enumerate() {
        let col = c0 + k;
        let (i, j) = (col / m, col % m);
        rel::add_rq_ntt(&mut acc[j], &c_ntt[i].mul(v));
        touched[j] = true;
    }
    Some(acc.iter().zip(&touched).map(|(a, &t)| if t { a.inverse() } else { Rq::zero() }).collect())
}

/// Core HVZK fold verifier for one non-terminal level (`l = 1..6`).
#[allow(clippy::too_many_arguments)]
fn verify_fold_zk_inner<C, S>(
    rel: &LinearRelation,
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    proof: &ZkLevelProof,
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
    binding: RelationBinding,
    cache: Option<&PrgMatrixCache>,
    step_timings: Option<&mut FoldVerifyStepTimings>,
    segments: Option<&NormSegments>,
) -> Option<ZkFoldVerifierOutput>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    let total_t0 = Instant::now();
    if !params.zk || !params.is_valid() {
        return None;
    }
    if !incoming_norm.is_valid_for(rel.num_vars) {
        return None;
    }
    let cfg = params.zk_config.as_ref()?;
    let layout = params.zk_layout(rel.num_vars)?;
    let jl_params = cfg.jl_params(rel.beta_l2)?
        .with_max_tries(cfg.jl_max_tries);

    // Structural & canonicality checks before touching the transcript.
    if proof.u1.len() != params.kappa_b || proof.u2.len() != params.kappa_d {
        return None;
    }
    match (&proof.u_jl, cfg.separate_u_jl) {
        (Some(u_jl), true) => {
            if u_jl.len() != params.jl_commit_rank() || !u_jl.iter().all(is_canonical_rq) {
                return None;
            }
        }
        (None, false) => {}
        _ => return None,
    }
    if !proof.u1.iter().all(is_canonical_rq)
        || !proof.u2.iter().all(is_canonical_rq)
        || !proof.b_lifts.iter().all(is_canonical_rq)
        || !proof.sign_schnorr.is_none_or(|sg| sg.is_canonical())
        || !proof.norm_proof.schnorr.is_canonical()
    {
        return None;
    }

    let threads = threads.max(1);
    let r = params.r;
    let m = layout.m;
    let digits = params.digits;
    let log_base = params.digit_log_base;

    absorb_zk_level_header(tr, rel, params, cfg, incoming_norm, binding);
    if cfg.jl_ring {
        if rel.beta_l2 > jl::JL_RING_MAX_BETA {
            return None;
        }
        tr.absorb_bytes(b"zk-jl-ring", &[1]);
    }
    // A block-reused level carries no public projection and no sign proof; a masked level
    // carries both.
    if cfg.jl_tower != (proof.p_jl.is_empty() && proof.sign_schnorr.is_none())
        || (!cfg.jl_tower && (proof.p_jl.len() != JL_ZK_ROWS || proof.sign_schnorr.is_none()))
    {
        return None;
    }
    if cfg.jl_tower {
        tr.absorb_bytes(b"zk-jl-tower", &[1]);
        tr.absorb_u64(b"kappa_jl", params.jl_commit_rank() as u64);
    }
    if cfg.shared_agg {
        tr.absorb_bytes(b"zk-shared-agg", &[1]);
    }

    // 1. Absorb u_1 (and u_JL at level 1) and verify bimodal Rej_0 JL norm caps & seeds.
    let t0 = Instant::now();
    absorb_rq_slice(tr, b"zk-fold-u1", &proof.u1);
    let (jl_seeds, next_ct_rows) = if cfg.jl_tower {
        // Seeds after `u_1`, then the commitment to the projection's digit planes.
        let seeds = jl::squeeze_bimodal_jl_seeds(tr);
        jl::absorb_bimodal_jl_commitment(tr, proof.u_jl.as_ref()?);
        (seeds, Vec::new())
    } else {
        if let Some(u_jl) = &proof.u_jl {
            jl::absorb_bimodal_jl_commitment(tr, u_jl);
        }
        let p_jl: &[i64; JL_ZK_ROWS] = proof.p_jl.as_slice().try_into().ok()?;
        let jl_seeds = jl::verify_bimodal_jl_512(tr, p_jl, &jl_params)?;

        // 2. Verify 3-scalar sign Schnorr b^2 == 1 -> 8 ct_rows for next_rel.
        let sign_claim = sumcheck_ext::verify_sign_schnorr(proof.sign_schnorr.as_ref()?, tr)?;
        let rows = rel::sign_schnorr_ct_rows(
            layout.b_hat_off,
            &layout.sign_mask_spec(params),
            log_base,
            digits,
            &sign_claim,
        );
        (jl_seeds, rows.to_vec())
    };

    // 3. Verify exact-norm cubic SC_norm + 3-scalar Y-Schnorr -> 8 ct_rows for rel.
    let norm_claim = match segments {
        None => sumcheck_ext::verify_exact_norm_zk(
            &proof.norm_proof,
            rel.num_vars,
            incoming_norm.norm_num_vars,
            rel.beta_l2,
            tr,
        )?,
        Some(sg) => {
            if sg.num_ring_elems != rel.num_vars || sg.beta_total() > rel.beta_l2 {
                return None;
            }
            sumcheck_ext::verify_segmented_norm_zk(
                &proof.norm_proof,
                sg,
                incoming_norm.norm_num_vars,
                tr,
            )?
        }
    };
    let norm_ct_rows =
        rel::exact_norm_schnorr_ct_rows(rel.num_vars, &incoming_norm.mask_spec, &norm_claim);

    let mut all_ct_rows = Vec::with_capacity(rel.ct_rows.len() + norm_ct_rows.len());
    all_ct_rows.extend_from_slice(&rel.ct_rows);
    all_ct_rows.extend_from_slice(&norm_ct_rows);

    // 4. Verify public constant terms of masked lifts b_tilde[0..3] before absorbing.
    let omegas = squeeze_omegas(tr);
    let gammas = layout.tower.map(|tw| squeeze_tower_gammas(tr, tw.n_blocks));
    let ct_weights = squeeze_ct_weights(tr, all_ct_rows.len());
    for k in 0..JL_LIFTS {
        let mut expected_ct = F::ZERO;
        for (ct_row, &w) in all_ct_rows.iter().zip(ct_weights[k].iter()) {
            expected_ct = expected_ct.add(w.mul(ct_row.rhs));
        }
        if proof.b_lifts[k].0[0] != expected_ct {
            return None;
        }
    }
    absorb_rq_slice(tr, b"zk-fold-b-lifts", &proof.b_lifts);
    let jl_check_s = t0.elapsed().as_secs_f64();

    // 5. Fuse JL lift expansion + collapsed MleEvalFq4 ct_rows + alpha aggregation directly into phi.
    let (alpha, rank_one) = squeeze_zk_fold_alpha(tr, rel, cfg)?;
    let ct_w_slices: [&[F]; JL_LIFTS] = [
        ct_weights[0].as_slice(),
        ct_weights[1].as_slice(),
        ct_weights[2].as_slice(),
    ];
    let mut fused_t = rel::FusedVerifyAggTimings::default();
    let mut phi_ntt_opt: Option<Vec<RqNtt>> = None;
    let mut phi_c_given: Option<Vec<Rq>> = None;
    let job = if gammas.is_some() && cfg.level == 1 { LEVEL0_JOB.with(|j| j.borrow_mut().take()) } else { None };
    match job {
        Some(Level0Job::Window { part, parts, .. }) => {
            let (c0, c1) = (part * rel.num_vars / parts, (part + 1) * rel.num_vars / parts);
            let partial = level0_window_phi_c(
                rel, proof, &jl_seeds, &omegas, gammas.as_ref()?, rank_one.as_ref(), &all_ct_rows, &ct_w_slices,
                &alpha, (c0, c1), r, m, tr, &mut sampler, threads,
            );
            LEVEL0_JOB.with(|j| *j.borrow_mut() = Some(Level0Job::Window { part, parts, out: partial }));
            return None;
        }
        Some(Level0Job::Inject(phi_c)) => {
            if phi_c.len() != m {
                return None;
            }
            phi_c_given = Some(phi_c);
        }
        None => {}
    }
    let t_c0 = Instant::now();
    absorb_rq_slice(tr, b"zk-fold-u2", &proof.u2);
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }
    let c_draw_s = t_c0.elapsed().as_secs_f64();

    let (phi_chunks, b_agg) = if phi_c_given.is_some() {
        (Vec::new(), rel.aggregate_rhs(&proof.b_lifts, &alpha))
    } else if let Some(g) = &gammas {
        let t_map = Instant::now();
        let tables = rel::TowerLiftTables::new(&jl_seeds, &omegas, g.clone(), rel.num_vars, threads);
        let map_s = t_map.elapsed().as_secs_f64();
        crate::vtime::add("tower_map", map_s);
        // Rank-one rows: weighted row sums of the shared matrices, scaled per object.
        let t_shared = Instant::now();
        let shared = rank_one
            .as_ref()
            .filter(|_| shared_rows_enabled())
            .map(|f| crate::shared_agg::SharedRowSums::build(rel, f, None, cache, threads));
        let extra = shared.as_ref().map(|s| s.extra_terms()).unwrap_or_default();
        let shared_s = t_shared.elapsed().as_secs_f64();
        if let Some(s) = &shared {
            crate::vtime::add("shared_entries", s.entries as f64);
            crate::vtime::add("shared_resid_entries", s.residual.prg_entry_count().0 as f64);
            crate::vtime::add("shared_rows", shared_s);
        }
        let agg_rel = shared.as_ref().map_or(rel, |s| &s.residual);
        let out = if verifier_ntt_agg_enabled() && cache.is_none() && rel::ct_rows_support_ntt(&all_ct_rows) {
            let t_agg = Instant::now();
            if rel::use_folded_phi_c_agg() {
                let c_ntt: Vec<RqNtt> = challenges
                    .iter()
                    .map(|c| rel::l0_kernels::rq_forward(&c.to_rq()))
                    .collect();
                let (pc, b) = agg_rel.aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c(
                    &tables,
                    &all_ct_rows,
                    &ct_w_slices,
                    &proof.b_lifts,
                    &alpha,
                    &extra,
                    &c_ntt,
                    r,
                    m,
                    None,
                    threads,
                );
                fused_t.agg_s = t_agg.elapsed().as_secs_f64();
                phi_c_given = Some(pc);
                (Vec::new(), b)
            } else {
                let (pn, b) = agg_rel.aggregate_with_tower_lifts_and_ct_rows_to_ntt(
                    &tables,
                    &all_ct_rows,
                    &ct_w_slices,
                    &proof.b_lifts,
                    &alpha,
                    &extra,
                    None,
                    threads,
                );
                fused_t.agg_s = t_agg.elapsed().as_secs_f64();
                phi_ntt_opt = Some(pn);
                (Vec::new(), b)
            }
        } else {
            agg_rel.aggregate_with_tower_lifts_and_ct_rows_with_cache(
                &tables,
                &all_ct_rows,
                &ct_w_slices,
                &proof.b_lifts,
                &alpha,
                r,
                m,
                &extra,
                cache,
                threads,
                if step_timings.is_some() { Some(&mut fused_t) } else { None },
            )
        };
        fused_t.jl_lifts_map_s += map_s;
        fused_t.agg_s += shared_s;
        out
    } else if cfg.jl_ring {
        let t_map = Instant::now();
        let mut lifts = jl::ring_three_lifts_with_threads(&jl_seeds, &omegas, rel.num_vars, threads);
        fused_t.jl_lifts_map_s = t_map.elapsed().as_secs_f64();
        let t_ct = Instant::now();
        rel::accumulate_ct_rows_into_lifts_with_threads(&all_ct_rows, &ct_w_slices, &mut lifts, threads);
        fused_t.jl_lifts_ct_s = t_ct.elapsed().as_secs_f64();
        let t_agg = Instant::now();
        let out = rel.aggregate_with_lifts_with_cache(&lifts, &proof.b_lifts, &alpha, r, m, cache, threads);
        fused_t.agg_s = t_agg.elapsed().as_secs_f64();
        out
    } else if verifier_ntt_agg_enabled()
        && cache.is_none()
        && rel::ct_rows_support_ntt(&all_ct_rows)
        && rel::use_folded_phi_c_agg()
    {
        let t_agg = Instant::now();
        let c_ntt: Vec<RqNtt> = challenges
            .iter()
            .map(|c| rel::l0_kernels::rq_forward(&c.to_rq()))
            .collect();
        let (pc, b) = rel.aggregate_with_fused_jl_and_ct_rows_to_folded_phi_c(
            &jl_seeds,
            [jl::JL_ZK_NONCE; JL_MAPS],
            &omegas,
            &all_ct_rows,
            &ct_w_slices,
            &proof.b_lifts,
            &alpha,
            &c_ntt,
            r,
            m,
            threads,
        );
        fused_t.agg_s = t_agg.elapsed().as_secs_f64();
        phi_c_given = Some(pc);
        (Vec::new(), b)
    } else {
        rel.aggregate_with_fused_jl_and_ct_rows_with_cache(
            &jl_seeds,
            [jl::JL_ZK_NONCE; JL_MAPS],
            &omegas,
            &all_ct_rows,
            &ct_w_slices,
            &proof.b_lifts,
            &alpha,
            r,
            m,
            cache,
            threads,
            if step_timings.is_some() { Some(&mut fused_t) } else { None },
        )
    };
    let jl_lifts_map_s = fused_t.jl_lifts_map_s;
    let jl_lifts_ct_s = fused_t.jl_lifts_ct_s;
    let jl_lifts_s = jl_lifts_map_s + jl_lifts_ct_s;
    let agg_s = fused_t.agg_s;
    let lift_alphas: [Rq; JL_LIFTS] = [
        alpha[rel.rows.len()],
        alpha[rel.rows.len() + 1],
        alpha[rel.rows.len() + 2],
    ];

    // 6. Build next-level relation (u_2 and folding challenges were absorbed/drawn above).
    let t0 = Instant::now();

    let lift_omegas_rq: [[Rq; JL_ZK_RINGS]; JL_LIFTS] =
        std::array::from_fn(|k| jl::jl_mask_lift_weights(&omegas[k]));
    let lift_sign_scalars: [F; JL_LIFTS] = if gammas.is_some() {
        [F::ZERO; JL_LIFTS]
    } else {
        let mut p_jl_maps = [[0i64; JL_ROWS]; JL_MAPS];
        p_jl_maps[0].copy_from_slice(&proof.p_jl[..JL_ROWS]);
        p_jl_maps[1].copy_from_slice(&proof.p_jl[JL_ROWS..]);
        std::array::from_fn(|k| jl::lift_expected_ct(&omegas[k], &p_jl_maps))
    };
    let row4a_jl = match &gammas {
        Some(g) => Row4aJl::Tower { omega_rings: &lift_omegas_rq, gammas: g },
        None => Row4aJl::Masked { lift_omegas_rq: &lift_omegas_rq, lift_sign_scalars: &lift_sign_scalars },
    };

    let next_rel = build_next_relation_zk_with_threads(
        params,
        cfg,
        &layout,
        &proof.u1,
        proof.u_jl.as_deref(),
        &proof.u2,
        match (&phi_c_given, &phi_ntt_opt) {
            (Some(pc), _) => PhiInput::Folded(pc),
            (None, Some(pn)) => PhiInput::Ntt(pn),
            (None, None) => PhiInput::Chunks(&phi_chunks),
        },
        &b_agg,
        &lift_alphas,
        row4a_jl,
        &challenges,
        next_ct_rows,
        threads,
    );
    let next_rel_s = t0.elapsed().as_secs_f64() + c_draw_s;

    if let Some(st) = step_timings {
        *st = FoldVerifyStepTimings {
            jl_check_s,
            jl_lifts_s,
            jl_lifts_map_s,
            jl_lifts_ct_s,
            agg_s,
            next_rel_s,
            total_s: total_t0.elapsed().as_secs_f64(),
        };
    }

    let next_segments = match layout.tower {
        Some(_) => Some(layout.tower_segments(&params.tower_caps(rel.num_vars, rel.beta_l2, CHALLENGE_OP_NORM_MAX)?)?),
        None => None,
    };
    Some(ZkFoldVerifierOutput {
        next_rel,
        next_norm_spec: layout.next_norm_spec(params),
        next_segments,
    })
}

/// Fallible HVZK fold prover parameterized by an arbitrary challenge sampler, RNG, and thread count.
#[allow(clippy::too_many_arguments)]
pub fn try_prove_fold_zk_with_sampler_threads<C, S, R>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    norm_opening: &ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    sampler: S,
    threads: usize,
) -> Option<ZkFoldProverOutput>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    let level_idx = params.zk_config.as_ref().map_or(0, |c| c.level as u64);
    try_prove_fold_zk_inner(
        rel,
        y,
        params,
        incoming_norm,
        norm_opening,
        tr,
        rng,
        sampler,
        threads,
        RelationBinding::FullRelation { level_idx },
        None,
    )
}

/// HVZK fold prover using `default_challenge_sampler` and explicit thread count.
pub fn prove_fold_zk_with_threads<R: ZkRng>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    norm_opening: &ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
) -> ZkFoldProverOutput {
    try_prove_fold_zk_with_sampler_threads(
        rel,
        y,
        params,
        incoming_norm,
        norm_opening,
        tr,
        rng,
        default_challenge_sampler,
        threads,
    )
    .expect("prove_fold_zk aborted: bimodal Rej_0 retry, split, or slack failed")
}

/// HVZK fold prover using `default_challenge_sampler` and default thread count.
pub fn prove_fold_zk<R: ZkRng>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    norm_opening: &ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
) -> ZkFoldProverOutput {
    prove_fold_zk_with_threads(
        rel,
        y,
        params,
        incoming_norm,
        norm_opening,
        tr,
        rng,
        default_threads(),
    )
}

/// HVZK fold verifier parameterized by an arbitrary challenge sampler and thread count.
#[allow(clippy::too_many_arguments)]
pub fn verify_fold_zk_with_sampler_threads<C, S>(
    rel: &LinearRelation,
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    proof: &ZkLevelProof,
    tr: &mut Transcript,
    sampler: S,
    threads: usize,
) -> Option<ZkFoldVerifierOutput>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    let level_idx = params.zk_config.as_ref().map_or(0, |c| c.level as u64);
    verify_fold_zk_inner(
        rel,
        params,
        incoming_norm,
        proof,
        tr,
        sampler,
        threads,
        RelationBinding::FullRelation { level_idx },
        None,
        None,
        None,
    )
}

/// HVZK fold verifier using `default_challenge_sampler` and explicit thread count.
pub fn verify_fold_zk_with_threads(
    rel: &LinearRelation,
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    proof: &ZkLevelProof,
    tr: &mut Transcript,
    threads: usize,
) -> Option<ZkFoldVerifierOutput> {
    verify_fold_zk_with_sampler_threads(
        rel,
        params,
        incoming_norm,
        proof,
        tr,
        default_challenge_sampler,
        threads,
    )
}

/// HVZK fold verifier using `default_challenge_sampler` and default thread count.
pub fn verify_fold_zk(
    rel: &LinearRelation,
    params: &LevelParams,
    incoming_norm: &ZkIncomingNormSpec,
    proof: &ZkLevelProof,
    tr: &mut Transcript,
) -> Option<ZkFoldVerifierOutput> {
    verify_fold_zk_with_threads(rel, params, incoming_norm, proof, tr, default_threads())
}

/// Parameters governing the terminal level of the recursion (simultaneous cross-terms).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerminalParams {
    /// Number of terminal witness chunks `r_term` (default `5`).
    pub r_term: usize,
    /// Inner commitment matrix `A_term` rank `kappa_term` (default `12`).
    pub kappa_term: usize,
    /// AES-128-CTR PRG seed for `A_term`.
    pub seed_a: u64,
    /// Euclidean norm cap `||z_term||_2 <= beta_term_2`.
    pub beta_term_2: u64,
    /// Infinity norm cap `||z_term||_inf <= beta_term_inf`.
    pub beta_term_inf: u64,
}

impl TerminalParams {
    /// Checked chunk width `m_term = ceil(n_in / r_term)` in ring elements.
    #[inline]
    pub fn checked_chunk_width(&self, n_in: usize) -> Option<usize> {
        if self.r_term == 0 {
            return None;
        }
        n_in.checked_add(self.r_term - 1)?.checked_div(self.r_term)
    }

    /// Chunk width `m_term = ceil(n_in / r_term)` in ring elements.
    #[inline]
    pub fn chunk_width(&self, n_in: usize) -> usize {
        self.checked_chunk_width(n_in)
            .expect("invalid r_term or n_in overflow in terminal chunk_width")
    }

    /// Checked number of simultaneous symmetric cross-term polynomials sent at the terminal level
    /// (`r_term * (r_term + 1) / 2`).
    #[inline]
    pub fn checked_h_count(&self) -> Option<usize> {
        if self.r_term == 0 {
            return None;
        }
        let r1 = self.r_term.checked_add(1)?;
        Some(self.r_term.checked_mul(r1)? / 2)
    }

    /// Number of simultaneous symmetric cross-term polynomials sent at the terminal level
    /// (`r_term * (r_term + 1) / 2`).
    #[inline]
    pub fn h_count(&self) -> usize {
        self.checked_h_count().expect("terminal h_count overflow")
    }

    /// Deterministic worst-case `(beta_term_2, beta_term_inf)` for an incoming witness with
    /// `||y||_2 <= beta_in` and coefficient magnitude `<= max_in_coeff_abs` under the certified
    /// challenge family (`||c||_op < 27`, `||c||_1 <= 96`).
    pub fn deterministic_bounds(
        r_term: usize,
        beta_in: u64,
        max_in_coeff_abs: u64,
    ) -> (u64, u64) {
        let beta_2 = ((CHALLENGE_OP_NORM_MAX as f64) * (r_term as f64).sqrt() * (beta_in as f64))
            .ceil() as u64;
        let beta_inf = (r_term as u64)
            .saturating_mul(CHALLENGE_L1_MAX as u64)
            .saturating_mul(max_in_coeff_abs);
        (beta_2, beta_inf)
    }

    /// Frozen terminal parameters for the 30 MP honest-camera crop profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_902_034, beta_term_inf = 491_520`).
    pub fn hc_crop_30mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_902_034,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 3 MP honest-camera crop profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_846_732, beta_term_inf = 491_520`).
    pub fn hc_crop_3mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_846_732,
            beta_term_inf: 491_520,
        }
    }

    /// Frozen terminal parameters for the 30 MP honest-camera grayscale profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 10_043_611, beta_term_inf = 491_520`).
    pub fn hc_grayscale_30mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 10_043_611,
            beta_term_inf: 491_520,
        }
    }

    /// Frozen terminal parameters for the 30 MP honest-camera 3x3 RGB box-blur profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 10_080_197, beta_term_inf = 491_520`).
    pub fn hc_boxblur_30mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 10_080_197,
            beta_term_inf: 491_520,
        }
    }

    /// Frozen terminal parameters for the 30 MP -> 1080p honest-camera bilinear resize profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 10_016_080, beta_term_inf = 491_520`).
    pub fn hc_resize_1080p_30mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 10_016_080,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 3 MP honest-camera grayscale profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_926_848, beta_term_inf = 491_520`).
    pub fn hc_grayscale_3mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_926_848,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 3 MP honest-camera 3x3 RGB box-blur profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_926_848, beta_term_inf = 491_520`).
    pub fn hc_boxblur_3mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_926_848,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 3 MP -> 1024x768 honest-camera bilinear resize profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_939_164, beta_term_inf = 491_520`).
    pub fn hc_resize_3mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_939_164,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 12 MP honest-camera crop profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_846_128, beta_term_inf = 491_520`).
    pub fn hc_crop_12mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_846_128,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 12 MP honest-camera grayscale profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_957_699, beta_term_inf = 491_520`).
    pub fn hc_grayscale_12mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_957_699,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 12 MP honest-camera 3x3 RGB box-blur profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 10_000_745, beta_term_inf = 491_520`).
    pub fn hc_boxblur_12mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 10_000_745,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 12 MP -> 1080p honest-camera bilinear resize profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_997_666, beta_term_inf = 491_520`).
    pub fn hc_resize_1080p_12mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_997_666,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 30 MP honest-camera 2x2 downscale profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_945_382, beta_term_inf = 491_520`).
    pub fn hc_downscale2x_30mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_945_382,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 12 MP honest-camera 2x2 downscale profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_889_657, beta_term_inf = 491_520`).
    pub fn hc_downscale2x_12mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_889_657,
            beta_term_inf: 491_520,
        }
    }

    /// Certified terminal parameters for the 3 MP honest-camera 2x2 downscale profile
    /// (`r_term = 5, kappa_term = 12, beta_term_2 = 9_839_909, beta_term_inf = 491_520`).
    pub fn hc_downscale2x_3mp(pp_seed: &[u8; 32]) -> Self {
        Self {
            r_term: 5,
            kappa_term: 12,
            seed_a: derive_matrix_seed_ntt(pp_seed, 6, b"term_A"),
            beta_term_2: 9_839_909,
            beta_term_inf: 491_520,
        }
    }

    /// Checked serialized byte size of a `TerminalProof` for incoming `(n_in, beta_in)`.
    pub fn checked_expected_proof_bytes(&self, n_in: usize, beta_in: u64) -> Option<usize> {
        let m_term = self.checked_chunk_width(n_in)?;
        let m_jl = jl::checked_jl_coord_cap(beta_in)?;
        let p_bytes_per_map = codec::signed_packed_bytes(JL_ROWS, m_jl)?;
        let z_coeffs = m_term.checked_mul(D)?;
        let z_bytes = codec::signed_packed_bytes(z_coeffs, self.beta_term_inf)?;
        let t_bytes = self
            .r_term
            .checked_mul(self.kappa_term)?
            .checked_mul(D * 8)?;
        let jl_bytes = JL_MAPS.checked_mul(p_bytes_per_map)?;
        let lift_bytes = JL_LIFTS.checked_mul(D * 8)?;
        let h_bytes = self.checked_h_count()?.checked_mul(D * 8)?;
        JL_MAPS
            .checked_add(t_bytes)?
            .checked_add(jl_bytes)?
            .checked_add(lift_bytes)?
            .checked_add(h_bytes)?
            .checked_add(z_bytes)
    }

    /// Exact serialized byte size of a `TerminalProof` for incoming `(n_in, beta_in)`.
    pub fn expected_proof_bytes(&self, n_in: usize, beta_in: u64) -> usize {
        self.checked_expected_proof_bytes(n_in, beta_in)
            .expect("terminal proof serialized byte length overflow")
    }

    /// Structural validity check rejecting vacuous terminal parameters (zero ranks/chunks/bounds).
    pub fn is_valid(&self) -> bool {
        self.r_term >= 1
            && self.r_term <= MAX_LEVEL_CHUNKS
            && self.kappa_term >= 1
            && self.kappa_term <= MAX_LEVEL_RANK
            && self.beta_term_2 >= 1
            && self.beta_term_inf >= 1
            && self.beta_term_inf <= i64::MAX as u64
            && self.checked_h_count().is_some()
    }
}

/// Proof message emitted by the terminal level (sent in the clear without digit decomposition).
#[derive(Clone, PartialEq, Eq)]
pub struct TerminalProof {
    pub nonces: [u8; JL_MAPS],
    pub t_term: Vec<Vec<Rq>>,
    pub p_jl: [[i64; JL_ROWS]; JL_MAPS],
    pub b_lifts: [Rq; JL_LIFTS],
    pub h_polys: Vec<Rq>,
    pub z_term: Vec<[i64; D]>,
}

impl fmt::Debug for TerminalProof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TerminalProof")
            .field("nonces", &self.nonces)
            .field("r_term", &self.t_term.len())
            .field("h_count", &self.h_polys.len())
            .field("m_term", &self.z_term.len())
            .finish()
    }
}

impl TerminalProof {
    /// Exact serialized byte size of this terminal proof for `(params, beta_in)`.
    pub fn serialized_bytes(&self, params: &TerminalParams, beta_in: u64) -> usize {
        let m_jl = jl::jl_coord_cap(beta_in);
        let p_bytes_per_map = codec::signed_packed_bytes(JL_ROWS, m_jl)
            .expect("JL packed byte length overflow");
        let z_bytes = codec::signed_packed_bytes(self.z_term.len() * D, params.beta_term_inf)
            .expect("z_term packed byte length overflow");
        let t_elts: usize = self.t_term.iter().map(Vec::len).sum();
        JL_MAPS
            + t_elts * D * 8
            + JL_MAPS * p_bytes_per_map
            + JL_LIFTS * D * 8
            + self.h_polys.len() * D * 8
            + z_bytes
    }
}

fn absorb_terminal_header(
    tr: &mut Transcript,
    rel: &LinearRelation,
    params: &TerminalParams,
    binding: RelationBinding,
) {
    let rel_digest = binding.digest(rel);
    tr.absorb_bytes(b"term-level-domain", b"zkdrk-linear-term-v3");
    tr.absorb_u64(b"level_idx", binding.level_idx());
    tr.absorb_u64(b"rel_bind_mode", binding.mode_tag());
    tr.absorb_bytes(b"rel_digest", &rel_digest);
    tr.absorb_u64(b"num_vars", rel.num_vars as u64);
    tr.absorb_u64(b"beta_in", rel.beta_l2);
    tr.absorb_u64(b"num_rows", rel.rows.len() as u64);
    tr.absorb_u64(b"num_ct_rows", rel.ct_rows.len() as u64);
    tr.absorb_u64(b"r_term", params.r_term as u64);
    tr.absorb_u64(b"kappa_term", params.kappa_term as u64);
    tr.absorb_u64(b"seed_a", params.seed_a);
    tr.absorb_u64(b"beta_term_2", params.beta_term_2);
    tr.absorb_u64(b"beta_term_inf", params.beta_term_inf);
}

fn absorb_t_term(tr: &mut Transcript, t_term: &[Vec<Rq>]) {
    let total: usize = t_term.iter().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total);
    for ti in t_term {
        flat.extend_from_slice(ti);
    }
    absorb_rq_slice(tr, b"term-t", &flat);
}

fn check_terminal_z_norms(z_term: &[[i64; D]], beta_2: u64, beta_inf: u64) -> bool {
    let max_sq = (beta_2 as u128)
        .checked_mul(beta_2 as u128)
        .expect("beta_term_2^2 overflowed u128");
    let mut l2_sq = 0u128;
    for poly in z_term {
        for &coeff in poly {
            let a = coeff.unsigned_abs();
            if a > beta_inf {
                return false;
            }
            let sq = (a as u128) * (a as u128);
            match l2_sq.checked_add(sq) {
                Some(next) if next <= max_sq => l2_sq = next,
                _ => return false,
            }
        }
    }
    true
}

fn try_prove_terminal_inner<C, S>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &TerminalParams,
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
    binding: RelationBinding,
) -> Option<TerminalProof>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    assert!(params.is_valid(), "invalid TerminalParams");
    assert_eq!(y.len(), rel.num_vars, "witness length must match rel.num_vars");

    let threads = threads.max(1);
    let r = params.r_term;
    let m = params.chunk_width(rel.num_vars);
    absorb_terminal_header(tr, rel, params, binding);

    // 1. Inner commitments t_term[i] = A_term * s_i in the clear using cached A_term_ntt + y_ntt.
    let mut y_ntt = forward_i16_slice_par(y, threads);
    let y_small = small_witness_tiles(y, r, m, threads);
    let kappa_term = params.kappa_term;
    let a_ntt = if y_small.is_some() {
        Vec::new()
    } else {
        expand_prg_matrix_ntt_par(params.seed_a, kappa_term, m, threads)
    };
    let total_t = r * kappa_term;
    let mut t_flat = vec![Rq::zero(); total_t];
    let workers_t = threads.min(total_t.max(1));
    if let Some(ys) = y_small.as_ref() {
        let key = Aes128Key::from_seed_ntt(params.seed_a);
        t_flat = crate::mac16::crt2::rows_times_small_witness_par(
            kappa_term,
            ys,
            |a, col| key.expand_rq_ntt(a, col).inverse(),
            threads,
        );
    } else if workers_t <= 1 || y.len() < 128 {
        for task in 0..total_t {
            let i = task / kappa_term;
            let a = task % kappa_term;
            let lo = i * m;
            let hi = (lo + m).min(rel.num_vars);
            let len = hi.saturating_sub(lo);
            let mut acc = RqNttAcc::new();
            acc.mac_slice(&a_ntt[a * m..a * m + len], &y_ntt[lo..lo + len]);
            t_flat[task] = acc.finish_rq();
        }
    } else {
        let chunk = total_t.div_ceil(workers_t);
        let a_ntt_ref = &a_ntt;
        let y_ntt_ref = &y_ntt;
        let y_len = rel.num_vars;
        crate::pool::par_chunks_mut(workers_t, &mut t_flat, chunk, |idx, dst| {
            let lo_task = idx * chunk;
            for (off, slot) in dst.iter_mut().enumerate() {
                let task = lo_task + off;
                let i = task / kappa_term;
                let a = task % kappa_term;
                let lo = i * m;
                let hi = (lo + m).min(y_len);
                let len = hi.saturating_sub(lo);
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&a_ntt_ref[a * m..a * m + len], &y_ntt_ref[lo..lo + len]);
                *slot = acc.finish_rq();
            }
        });
    }
    drop(a_ntt);
    let mut t_term = Vec::with_capacity(r);
    for i in 0..r {
        t_term.push(t_flat[i * kappa_term..(i + 1) * kappa_term].to_vec());
    }
    absorb_t_term(tr, &t_term);

    // 2. Two-map JL projection with u8 nonce retry + three constant-term lifts + alpha aggregation.
    let jl_seeds = [
        squeeze_seed32(tr, b"jl-seed-0"),
        squeeze_seed32(tr, b"jl-seed-1"),
    ];
    let (nonces, p_jl) = jl::project_two_maps_with_retry_threads(&jl_seeds, y, rel.beta_l2, threads)?;
    absorb_jl_pair(tr, nonces, &p_jl);

    let omegas = squeeze_omegas(tr);
    let ct_weights = squeeze_ct_weights(tr, rel.ct_rows.len());
    let mut lifts_phi = jl::aggregate_two_maps_three_lifts_with_threads(
        &jl_seeds,
        nonces,
        &omegas,
        rel.num_vars,
        threads,
    );
    for k in 0..JL_LIFTS {
        for (ct_row, &w) in rel.ct_rows.iter().zip(ct_weights[k].iter()) {
            ct_row.accumulate_scalar_into(w, &mut lifts_phi[k]);
        }
    }
    let b_lifts = compute_three_b_lifts_par(&lifts_phi, &y_ntt, threads);
    absorb_rq_slice(tr, b"fold-b-lifts", &b_lifts);
    // The cross terms read the witness from the CRT tiles when those exist.
    if y_small.is_some() {
        y_ntt = Vec::new();
    }

    let alpha = squeeze_rq_vec(tr, b"fold-alpha", rel.rows.len() + JL_LIFTS);
    let (phi_chunks, _b_agg) =
        rel.aggregate_with_lifts_with_threads(&lifts_phi, &b_lifts, &alpha, r, m, threads);
    drop(lifts_phi);

    // 3. Simultaneous cross-terms and challenges.
    let h_polys = compute_cross_terms_ntt_par(&phi_chunks, &y_ntt, y_small.as_ref(), y.len(), r, m, threads);
    drop(y_small);
    absorb_rq_slice(tr, b"term-h-sim", &h_polys);
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }
    drop(y_ntt);

    // 4. Fold final response z_term = sum_i c_i * s_i over signed integers and check norm caps.
    let z_term = fold_z_par(y, &challenges, r, m, threads);
    if !check_terminal_z_norms(&z_term, params.beta_term_2, params.beta_term_inf) {
        return None;
    }

    Some(TerminalProof {
        nonces,
        t_term,
        p_jl,
        b_lifts,
        h_polys,
        z_term,
    })
}

/// Fallible terminal-level prover parameterized by an arbitrary challenge sampler and thread count.
pub fn try_prove_terminal_with_sampler_threads<C, S>(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &TerminalParams,
    tr: &mut Transcript,
    sampler: S,
    threads: usize,
) -> Option<TerminalProof>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    try_prove_terminal_inner(
        rel,
        y,
        params,
        tr,
        sampler,
        threads,
        RelationBinding::FullRelation { level_idx: 0 },
    )
}

/// Crate-internal fallible terminal prover for a relation deterministically derived from an
/// already-absorbed statement digest (avoids `O(N)` relation re-hashing).
pub(crate) fn try_prove_terminal_derived_with_threads(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &TerminalParams,
    tr: &mut Transcript,
    token: PreAbsorbedRelation,
    threads: usize,
) -> Option<TerminalProof> {
    try_prove_terminal_inner(
        rel,
        y,
        params,
        tr,
        default_challenge_sampler,
        threads,
        RelationBinding::PreAbsorbed(token),
    )
}

/// Terminal-level prover using `default_challenge_sampler` and explicit thread count.
pub fn prove_terminal_with_threads(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &TerminalParams,
    tr: &mut Transcript,
    threads: usize,
) -> TerminalProof {
    try_prove_terminal_with_sampler_threads(rel, y, params, tr, default_challenge_sampler, threads)
        .expect("prove_terminal aborted: JL retry or terminal norm cap failed")
}

/// Terminal-level prover using `default_challenge_sampler` and default thread count.
pub fn prove_terminal(
    rel: &LinearRelation,
    y: &[[i16; D]],
    params: &TerminalParams,
    tr: &mut Transcript,
) -> TerminalProof {
    prove_terminal_with_threads(rel, y, params, tr, default_threads())
}

#[allow(clippy::too_many_arguments)]
fn verify_terminal_inner<C, S>(
    rel: &LinearRelation,
    params: &TerminalParams,
    proof: &TerminalProof,
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
    binding: RelationBinding,
    cache: Option<&PrgMatrixCache>,
) -> bool
where
    C: FoldChallenge,
    S: FnMut(&mut Transcript) -> C,
{
    if !params.is_valid() {
        return false;
    }
    let r = params.r_term;
    let Some(m) = params.checked_chunk_width(rel.num_vars) else {
        return false;
    };
    let Some(h_expected) = params.checked_h_count() else {
        return false;
    };
    if proof.t_term.len() != r
        || proof.t_term.iter().any(|ti| ti.len() != params.kappa_term)
        || proof.h_polys.len() != h_expected
        || proof.z_term.len() != m
    {
        return false;
    }
    if !proof.t_term.iter().all(|ti| ti.iter().all(is_canonical_rq))
        || !proof.b_lifts.iter().all(is_canonical_rq)
        || !proof.h_polys.iter().all(is_canonical_rq)
    {
        return false;
    }

    let threads = threads.max(1);
    absorb_terminal_header(tr, rel, params, binding);

    // 1. Absorb t_term and squeeze JL seeds.
    absorb_t_term(tr, &proof.t_term);
    let jl_seeds = [
        squeeze_seed32(tr, b"jl-seed-0"),
        squeeze_seed32(tr, b"jl-seed-1"),
    ];

    // 2. Verify both JL projections and absorb (nonces, p_jl).
    if !jl::check_projection_norm(&proof.p_jl[0], rel.beta_l2)
        || !jl::check_projection_norm(&proof.p_jl[1], rel.beta_l2)
    {
        return false;
    }
    absorb_jl_pair(tr, proof.nonces, &proof.p_jl);

    // 3. Verify all three constant-term lifts and absorb b_lifts[0..3].
    let omegas = squeeze_omegas(tr);
    let ct_weights = squeeze_ct_weights(tr, rel.ct_rows.len());
    for k in 0..JL_LIFTS {
        let mut expected_ct = jl::lift_expected_ct(&omegas[k], &proof.p_jl);
        for (ct_row, &w) in rel.ct_rows.iter().zip(ct_weights[k].iter()) {
            expected_ct = expected_ct.add(w.mul(ct_row.rhs));
        }
        if proof.b_lifts[k].0[0] != expected_ct {
            return false;
        }
    }
    absorb_rq_slice(tr, b"fold-b-lifts", &proof.b_lifts);

    // 4. Reconstruct lifts and aggregate all rows into (phi_chunks, b_agg).
    let mut lifts_phi = jl::aggregate_two_maps_three_lifts_with_threads(
        &jl_seeds,
        proof.nonces,
        &omegas,
        rel.num_vars,
        threads,
    );
    for k in 0..JL_LIFTS {
        for (ct_row, &w) in rel.ct_rows.iter().zip(ct_weights[k].iter()) {
            ct_row.accumulate_scalar_into(w, &mut lifts_phi[k]);
        }
    }
    let alpha = squeeze_rq_vec(tr, b"fold-alpha", rel.rows.len() + JL_LIFTS);
    let (phi_chunks, b_agg) = rel.aggregate_with_lifts_with_cache(
        &lifts_phi,
        &proof.b_lifts,
        &alpha,
        r,
        m,
        cache,
        threads,
    );
    drop(lifts_phi);

    // 5. Absorb simultaneous cross-terms and derive challenges.
    absorb_rq_slice(tr, b"term-h-sim", &proof.h_polys);
    let mut challenges = Vec::with_capacity(r);
    for _ in 0..r {
        challenges.push(sampler(tr));
    }

    // Check 1: ||z_term||_2 <= beta_term_2 and ||z_term||_inf <= beta_term_inf.
    if !check_terminal_z_norms(&proof.z_term, params.beta_term_2, params.beta_term_inf) {
        return false;
    }

    // Transform z_term once into NTT domain for both Check 2 and Check 4.
    let z_ntt: Vec<RqNtt> = proof.z_term.iter().map(RqNtt::forward_i64).collect();

    // Check 2: A_term * z_term == sum_i c_i * t_term[i] (mod q), parallelized over kappa_term.
    let cached_term_a = cache.and_then(|c| c.get_term_a(params.seed_a, MatrixDomain::Ntt));
    let key_a = cache
        .and_then(|c| c.get_key(params.seed_a, MatrixDomain::Ntt))
        .unwrap_or_else(|| Aes128Key::from_seed_ntt(params.seed_a));
    let kappa_term = params.kappa_term;
    let eval_term_row = |a: usize| -> Rq {
        let mut acc = RqNttAcc::new();
        if let Some(mat) = cached_term_a.filter(|mat| a < mat.rows) {
            let cached_m = m.min(mat.cached_cols);
            let row_slice = mat.row_slice(a);
            for col in 0..cached_m {
                acc.mac(&row_slice[col], &z_ntt[col]);
            }
            for col in cached_m..m {
                acc.mac(&key_a.expand_rq_ntt(a, col), &z_ntt[col]);
            }
        } else {
            for (col, zn) in z_ntt.iter().enumerate() {
                acc.mac(&key_a.expand_rq_ntt(a, col), zn);
            }
        }
        acc.finish_rq()
    };
    let lhs2: Vec<Rq> = if threads <= 1 || kappa_term <= 1 || m < 32 {
        (0..kappa_term).map(eval_term_row).collect()
    } else {
        let eval_ref = &eval_term_row;
        let workers = threads.min(kappa_term);
        let chunk = crate::pool::split_len(kappa_term, workers);
        let mut out = vec![Rq::zero(); kappa_term];
        crate::pool::par_chunks_mut(workers, &mut out, chunk, |idx, dst| {
            let a_lo = idx * chunk;
            for (off, slot) in dst.iter_mut().enumerate() {
                *slot = eval_ref(a_lo + off);
            }
        });
        out
    };
    for a in 0..kappa_term {
        let mut rhs = [F::ZERO; D];
        for i in 0..r {
            challenges[i].mac_rq_into(&proof.t_term[i][a], &mut rhs);
        }
        if lhs2[a].0 != rhs {
            return false;
        }
    }

    // Check 3: diagonal h sum == b_agg (mod q).
    let mut diag_sum = Rq::zero();
    for i in 0..r {
        diag_sum = diag_sum.add(&proof.h_polys[pair_index(r, i, i)]);
    }
    if diag_sum != b_agg {
        return false;
    }

    // Check 4: sum_i c_i * <phi_i, z_term> == cross-term polynomial in c (mod q), parallelized over i.
    let inners4: Vec<Rq> = if threads <= 1 || r <= 1 || m < 32 {
        (0..r)
            .map(|i| {
                let mut acc = RqNttAcc::new();
                for (phi_col, zn) in phi_chunks[i].iter().zip(z_ntt.iter()) {
                    acc.mac(&RqNtt::forward(phi_col), zn);
                }
                acc.finish_rq()
            })
            .collect()
    } else {
        let z_ntt_ref = &z_ntt;
        let phi_ref = &phi_chunks;
        crate::pool::par_map(threads.min(r), r, |i| {
            let mut acc = RqNttAcc::new();
            for (phi_col, zn) in phi_ref[i].iter().zip(z_ntt_ref.iter()) {
                acc.mac(&RqNtt::forward(phi_col), zn);
            }
            acc.finish_rq()
        })
    };
    let mut lhs4 = [F::ZERO; D];
    for i in 0..r {
        challenges[i].mac_rq_into(&inners4[i], &mut lhs4);
    }

    let c_rq: Vec<Rq> = challenges.iter().map(FoldChallenge::to_rq).collect();
    let mut rhs4 = Rq::zero();
    for i in 0..r {
        let c_sq = c_rq[i].mul(&c_rq[i]);
        rhs4 = rhs4.add(&c_sq.mul(&proof.h_polys[pair_index(r, i, i)]));
        for j in (i + 1)..r {
            let c_ij = c_rq[i].mul(&c_rq[j]);
            rhs4 = rhs4.add(&c_ij.mul(&proof.h_polys[pair_index(r, i, j)]));
        }
    }
    lhs4 == rhs4.0
}

/// Terminal-level verifier parameterized by an arbitrary challenge sampler and thread count.
pub fn verify_terminal_with_sampler_threads<C, S>(
    rel: &LinearRelation,
    params: &TerminalParams,
    proof: &TerminalProof,
    tr: &mut Transcript,
    sampler: S,
    threads: usize,
) -> bool
where
    C: FoldChallenge,
    S: FnMut(&mut Transcript) -> C,
{
    verify_terminal_inner(
        rel,
        params,
        proof,
        tr,
        sampler,
        threads,
        RelationBinding::FullRelation { level_idx: 0 },
        None,
    )
}

/// Crate-internal terminal verifier for a relation deterministically derived from an already-absorbed
/// statement digest, optionally reusing precomputed NTT matrices from `cache`.
pub(crate) fn verify_terminal_derived_with_threads_and_cache(
    rel: &LinearRelation,
    params: &TerminalParams,
    proof: &TerminalProof,
    tr: &mut Transcript,
    token: PreAbsorbedRelation,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> bool {
    verify_terminal_inner(
        rel,
        params,
        proof,
        tr,
        default_challenge_sampler,
        threads,
        RelationBinding::PreAbsorbed(token),
        cache,
    )
}

/// Terminal-level verifier using `default_challenge_sampler` and explicit thread count.
pub fn verify_terminal_with_threads(
    rel: &LinearRelation,
    params: &TerminalParams,
    proof: &TerminalProof,
    tr: &mut Transcript,
    threads: usize,
) -> bool {
    verify_terminal_with_sampler_threads(rel, params, proof, tr, default_challenge_sampler, threads)
}

/// Terminal-level verifier using `default_challenge_sampler` and default thread count.
pub fn verify_terminal(
    rel: &LinearRelation,
    params: &TerminalParams,
    proof: &TerminalProof,
    tr: &mut Transcript,
) -> bool {
    verify_terminal_with_threads(rel, params, proof, tr, default_threads())
}

/// Fixed chunk count `r_term = 3` for the amortized LaBRADOR-Schnorr ZK terminal (Level 7).
pub const ZK_TERM_CHUNKS: usize = 3;
/// Number of uniform ring masks `(mu_00, mu_11, mu_01, mu_02, mu_12, nu_0, nu_1, nu_2)` committed in `u_mu`.
pub const ZK_TERM_MU_RINGS: usize = 8;
/// Number of masked cross-term polynomials sent on the wire (`h_22 = b_agg - h_00 - h_11` reconstructed).
pub const ZK_TERM_H_WIRE: usize = 5;
/// Default unimodal `Rej_1` tail parameter `alpha = 14` (`e^{-alpha^2/2} = e^{-98} < 2^{-141.38}`).
pub const ZK_TERM_REJ1_ALPHA: u64 = 14;
/// Default unimodal `Rej_1` slack parameter `gamma_term = 3.5 = 7 / 2` (`gamma_eff = 7 / sqrt(2)`).
pub const ZK_TERM_REJ1_GAMMA: (u64, u64) = (7, 2);
/// Default local `Rej_1` retry cap `T_{max,2} = 6,000` (exhaustion `< 2^{-153.56}`).
pub const ZK_TERM_REJ1_MAX_TRIES: usize = 6_000;

/// Parameters for the amortized zero-knowledge terminal level (`r_term = 3`, Level 7).
///
/// Consumed by the terminal prover/verifier on the unsplit `Vec<[i32; D]>` witness `Y_6` and
/// outgoing `LinearRelation` produced by Level 6 of [`prove_folds_zk`] / [`verify_folds_zk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkTerminalParams {
    /// Number of terminal chunks (`3` in the amortized LaBRADOR-Schnorr terminal).
    pub r_term: usize,
    /// Rank of `[A_term | E_term]`.
    pub kappa_term: usize,
    /// Rank of the cross-term mask commitment `[D_term | E_{D,term}]`.
    pub kappa_mu: usize,
    /// Balanced digit decomposition `(log_base, digits)` for terminal auxiliary witness blocks
    /// (`y_jl_hat, b_hat, sign_mask_hat, g_lift_hat, m_norm_hat`).
    pub aux_digit_log_base: u32,
    pub aux_digits: usize,
    /// Balanced digit decomposition `(log_base, digits)` for cross-term masks `(mu, nu)`.
    pub mu_digit_log_base: u32,
    pub mu_digits: usize,
    /// Vandermonde-CRT blinding radix `ell_bt` for chunk commitments `t_i^{term}`.
    pub blind_bits_t: u32,
    /// Vandermonde-CRT blinding radix `ell_{b,mu}` for cross-term mask commitment `u_mu`.
    pub blind_bits_mu: u32,
    /// Bimodal `Rej_0` JL rational parameter (`gamma_JL = jl_gamma_num / jl_gamma_den`) and retry cap.
    pub jl_gamma_num: u64,
    pub jl_gamma_den: u64,
    pub jl_max_tries: usize,
    /// Joint 2-vector `Rej_1` tail parameter `alpha` (default `14`) and rational slack
    /// `gamma_term = rej1_gamma_num / rej1_gamma_den` (default `7 / 2 = 3.5`).
    pub rej1_alpha: u64,
    pub rej1_gamma_num: u64,
    pub rej1_gamma_den: u64,
    /// Joint 2-vector `Rej_1` local retry cap (default `6,000`).
    pub rej1_max_tries: usize,
    /// 256-bit SHAKE256 PRG seeds for `A_term`, `E_term`, `D_term`, and `E_{D,term}`.
    pub seed_a_term_256: [u8; 32],
    pub seed_e_term_256: [u8; 32],
    pub seed_d_term_256: [u8; 32],
    pub seed_e_d_term_256: [u8; 32],
    /// Multi-hop terminal context. `None` keeps the single-proof transcript (no mode tag);
    /// `Some` absorbs the mode tag, hop index and hop count before any terminal challenge and
    /// selects the public or folded-header transcript.
    pub ctx: Option<ZkTerminalContext>,
}

/// Transcript mode of an amortized ZK terminal inside a multi-hop chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZkTerminalMode {
    /// The masked responses are public; the verifier reconstructs the first messages from them
    /// and `(z_s, z_rt)` are absorbed between the challenges `c` and `d_term`.
    PublicTerminal,
    /// The first messages `(w_t, w_mu, v_mu)` are explicit header fields, the masked responses
    /// stay private (hand-off), and `(z_s, z_rt)` are never absorbed.
    FoldedHeader,
}

impl ZkTerminalMode {
    /// Transcript tag of the mode (`0` public, `1` folded header).
    #[inline]
    pub const fn tag(self) -> u64 {
        match self {
            ZkTerminalMode::PublicTerminal => 0,
            ZkTerminalMode::FoldedHeader => 1,
        }
    }
}

/// Position and transcript mode of a terminal inside a chain of `total_hops` hops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkTerminalContext {
    pub mode: ZkTerminalMode,
    /// 1-based hop index.
    pub hop_index: u32,
    pub total_hops: u32,
}

impl ZkTerminalContext {
    /// Folded-header context of hop `hop_index` in a chain of `total_hops` hops.
    pub const fn folded(hop_index: u32, total_hops: u32) -> Self {
        Self { mode: ZkTerminalMode::FoldedHeader, hop_index, total_hops }
    }

    /// Public-terminal context of hop `hop_index` in a chain of `total_hops` hops.
    pub const fn public(hop_index: u32, total_hops: u32) -> Self {
        Self { mode: ZkTerminalMode::PublicTerminal, hop_index, total_hops }
    }
}

/// Explicit first messages of a folded-header terminal: `w_t in R_q^{kappa_term}`,
/// `w_mu in R_q^{kappa_mu}` and `v_mu in R_q`.
#[derive(Clone, PartialEq, Eq)]
pub struct ZkFoldedFirstMessages {
    pub w_t: Vec<Rq>,
    pub w_mu: Vec<Rq>,
    pub v_mu: Rq,
}

/// Private masked terminal responses `(z_s, z_rt, z_mu, z_rmu)` of a folded-header terminal,
/// carried in the hand-off to later hops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkMaskedTerminalWitness {
    pub z_s: Vec<[i64; D]>,
    pub z_rt: Vec<[i64; D]>,
    pub z_mu: Vec<[i64; D]>,
    pub z_rmu: Vec<[i64; D]>,
}

/// Public statement of one folded-header terminal recovered by replaying its transcript: the
/// public right-hand sides and challenges of its 44 ring rows
///
/// - rows `0..kappa_term`: `A_term z_s + E_term z_rt = w_t + sum_i c_i t_i`;
/// - rows `kappa_term..kappa_term + kappa_mu`: `D_term z_mu + E_{D,term} z_rmu = w_mu + d u_mu`;
/// - last row: `<psi_mu(c), z_mu> + d sum_i c_i <phi_i, z_s> = v_mu + d (sum_i c_i g1_i + sum_{i<=j} c_i c_j h_ij)`,
///
/// and the norm caps of the four responses.
#[derive(Clone, PartialEq, Eq)]
pub struct ZkFoldedTerminalStatement {
    pub params: ZkTerminalParams,
    /// Incoming norm bound of the terminal level.
    pub beta_in: u64,
    pub layout: ZkTerminalLayout,
    pub bounds: ZkTerminalBounds,
    pub t_term: [Vec<Rq>; ZK_TERM_CHUNKS],
    pub u_mu: Vec<Rq>,
    pub h_all: [Rq; 6],
    pub g1_tilde: [Rq; ZK_TERM_CHUNKS],
    pub first: ZkFoldedFirstMessages,
    pub c: [Challenge; ZK_TERM_CHUNKS],
    pub d_term: Challenge,
    /// Aggregated terminal rows `phi_i in R_q^{m_term}` of the three chunks.
    pub phi: [Vec<Rq>; ZK_TERM_CHUNKS],
}

impl ZkFoldedTerminalStatement {
    /// Number of ring rows of the folded-terminal relation (`kappa_term + kappa_mu + 1`).
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.params.kappa_term + self.params.kappa_mu + 1
    }

    /// Right-hand side `w_t + sum_i c_i t_i` of the `kappa_term` chunk rows.
    pub fn rhs_t(&self) -> Vec<Rq> {
        (0..self.params.kappa_term)
            .map(|a| {
                let mut acc = [F::ZERO; D];
                for i in 0..ZK_TERM_CHUNKS {
                    self.c[i].mac_rq_into(&self.t_term[i][a], &mut acc);
                }
                self.first.w_t[a].add(&Rq(acc))
            })
            .collect()
    }

    /// Right-hand side `w_mu + d u_mu` of the `kappa_mu` mask rows.
    pub fn rhs_mu(&self) -> Vec<Rq> {
        (0..self.params.kappa_mu)
            .map(|a| {
                let mut acc = [F::ZERO; D];
                self.d_term.mac_rq_into(&self.u_mu[a], &mut acc);
                self.first.w_mu[a].add(&Rq(acc))
            })
            .collect()
    }

    /// Right-hand side `v_mu + d (sum_i c_i g1_i + sum_{i<=j} c_i c_j h_ij)` of the cross-term row.
    pub fn rhs_v(&self) -> Rq {
        let zero_phi: [Vec<RqNtt>; ZK_TERM_CHUNKS] = std::array::from_fn(|_| Vec::new());
        let u_pub = compute_zk_term_u_rhs(&self.c, &zero_phi, &[], &self.h_all, &self.g1_tilde);
        let mut du = [F::ZERO; D];
        self.d_term.mac_rq_into(&u_pub, &mut du);
        self.first.v_mu.add(&Rq(du))
    }

    /// Dense row `d * sum_i c_i phi_i in R_q^{m_term}` acting on `z_s` in the cross-term row.
    pub fn cross_row_z_s(&self) -> Vec<Rq> {
        let m = self.layout.m_term;
        let mut out = vec![Rq::zero(); m];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut acc = [F::ZERO; D];
            for i in 0..ZK_TERM_CHUNKS {
                self.c[i].mac_rq_into(&self.phi[i][k], &mut acc);
            }
            let mut dacc = [F::ZERO; D];
            self.d_term.mac_rq_into(&Rq(acc), &mut dacc);
            *slot = Rq(dacc);
        }
        out
    }

    /// Dense row `psi_mu(c) in R_q^{mu_hat_len}` acting on `z_mu` in the cross-term row.
    pub fn cross_row_z_mu(&self) -> Vec<Rq> {
        build_zk_term_psi_mu(&self.c, self.params.mu_digit_log_base, self.params.mu_digits)
    }

    /// Check the four norm caps and all ring rows on explicit masked responses (the native
    /// hand-off check of a later hop).
    pub fn check_witness(&self, w: &ZkMaskedTerminalWitness, threads: usize) -> bool {
        let threads = threads.max(1);
        let b = &self.bounds;
        if w.z_s.len() != self.layout.m_term
            || w.z_rt.len() != self.layout.m_bt
            || w.z_mu.len() != self.layout.mu_hat_len
            || w.z_rmu.len() != self.layout.m_bmu
            || !check_terminal_z_norms(&w.z_s, b.b_z_s, b.b_inf_s)
            || !check_terminal_z_norms(&w.z_rt, b.b_z_rt, b.b_inf_rt)
            || !check_terminal_z_norms(&w.z_mu, b.b_z_mu, b.b_inf_mu)
            || !check_terminal_z_norms(&w.z_rmu, b.b_z_rmu, b.b_inf_rmu)
        {
            return false;
        }
        let (w_t, w_mu, v_mu) = reconstruct_zk_term_first_messages(
            &self.params,
            &self.t_term,
            &self.u_mu,
            &self.h_all,
            &self.g1_tilde,
            &self.c,
            &self.d_term,
            &self.phi,
            w,
            None,
            threads,
        );
        w_t == self.first.w_t && w_mu == self.first.w_mu && v_mu == self.first.v_mu
    }
}

thread_local! {
    static FOLDED_STATEMENT_SINK: std::cell::RefCell<Option<Vec<ZkFoldedTerminalStatement>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` and collect, in order, the statement of every folded-header terminal that the
/// verifier accepted on this thread while `f` ran.
pub fn capture_folded_terminal_statements<T>(
    f: impl FnOnce() -> T,
) -> (T, Vec<ZkFoldedTerminalStatement>) {
    let prev = FOLDED_STATEMENT_SINK.with(|s| s.borrow_mut().replace(Vec::new()));
    let out = f();
    let got = FOLDED_STATEMENT_SINK.with(|s| {
        let mut slot = s.borrow_mut();
        let got = slot.take().unwrap_or_default();
        *slot = prev;
        got
    });
    (out, got)
}

fn emit_folded_terminal_statement(st: ZkFoldedTerminalStatement) {
    FOLDED_STATEMENT_SINK.with(|s| {
        if let Some(v) = s.borrow_mut().as_mut() {
            v.push(st);
        }
    });
}

/// Reconstruct `(w_t, w_mu, v_mu)` from explicit masked responses and the public terminal data.
#[allow(clippy::too_many_arguments)]
fn reconstruct_zk_term_first_messages(
    params: &ZkTerminalParams,
    t_term: &[Vec<Rq>; ZK_TERM_CHUNKS],
    u_mu: &[Rq],
    h_all: &[Rq; 6],
    g1_tilde: &[Rq; ZK_TERM_CHUNKS],
    c: &[Challenge; ZK_TERM_CHUNKS],
    d_term: &Challenge,
    phi: &[Vec<Rq>; ZK_TERM_CHUNKS],
    w: &ZkMaskedTerminalWitness,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> (Vec<Rq>, Vec<Rq>, Rq) {
    let z_s_ntt = forward_i64_slice_par(&w.z_s, threads);
    let z_rt_ntt = forward_i64_slice_par(&w.z_rt, threads);
    let lhs_t = prg_matvec2_256_ntt_par(
        &params.seed_a_term_256,
        &z_s_ntt,
        &params.seed_e_term_256,
        &z_rt_ntt,
        params.kappa_term,
        cache,
        threads,
    );
    let mut w_t = Vec::with_capacity(params.kappa_term);
    for a in 0..params.kappa_term {
        let mut ct = [F::ZERO; D];
        for i in 0..ZK_TERM_CHUNKS {
            c[i].mac_rq_into(&t_term[i][a], &mut ct);
        }
        w_t.push(lhs_t[a].sub(&Rq(ct)));
    }
    let phi_ntt: [Vec<RqNtt>; ZK_TERM_CHUNKS] =
        std::array::from_fn(|i| forward_rq_slice_par(&phi[i], threads));
    let u_rhs = compute_zk_term_u_rhs(c, &phi_ntt, &z_s_ntt, h_all, g1_tilde);
    let psi_mu = build_zk_term_psi_mu(c, params.mu_digit_log_base, params.mu_digits);
    let psi_mu_ntt: Vec<RqNtt> = psi_mu.iter().map(RqNtt::forward).collect();
    let z_mu_ntt = forward_i64_slice_par(&w.z_mu, threads);
    let z_rmu_ntt = forward_i64_slice_par(&w.z_rmu, threads);
    let lhs_mu = prg_matvec2_256_ntt_par(
        &params.seed_d_term_256,
        &z_mu_ntt,
        &params.seed_e_d_term_256,
        &z_rmu_ntt,
        params.kappa_mu,
        cache,
        threads,
    );
    let mut w_mu = Vec::with_capacity(params.kappa_mu);
    for a in 0..params.kappa_mu {
        let mut du = [F::ZERO; D];
        d_term.mac_rq_into(&u_mu[a], &mut du);
        w_mu.push(lhs_mu[a].sub(&Rq(du)));
    }
    let psi_z_mu = inner_ntt(&psi_mu_ntt, &z_mu_ntt);
    let mut du_rhs = [F::ZERO; D];
    d_term.mac_rq_into(&u_rhs, &mut du_rhs);
    (w_t, w_mu, psi_z_mu.sub(&Rq(du_rhs)))
}

/// Deterministic witness and blinding block layout for the amortized `r_term = 3` ZK terminal.
///
/// The augmented witness `Y_tilde` (`r_term * m_term` ring elements, zero-padded beyond `n_tilde`)
/// places the retried bimodal-JL auxiliary block `(y_jl_hat || b_hat || sign_mask_hat)` at
/// `[0 .. jl_aux_len)` strictly inside chunk `s_0` (`jl_aux_len <= m_term`), followed by
/// `(g_lift_hat || m_norm_hat || Y_6)`. Local `Rej_0` retries therefore recompute only `t_0^{term}`
/// while keeping `t_1^{term}` and `t_2^{term}` fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkTerminalLayout {
    pub n_in: usize,
    pub ell_norm_6: usize,
    pub y_jl_off: usize,
    pub y_jl_hat_len: usize,
    pub b_hat_off: usize,
    pub b_hat_len: usize,
    pub sign_mask_off: usize,
    pub sign_mask_hat_len: usize,
    pub jl_aux_len: usize,
    pub g_lift_off: usize,
    pub g_lift_hat_len: usize,
    pub m_norm_off: usize,
    pub m_norm_rings: usize,
    pub m_norm_hat_len: usize,
    pub aux_len: usize,
    pub y6_off: usize,
    pub n_tilde: usize,
    pub m_term: usize,
    pub m_bt: usize,
    pub mu_hat_len: usize,
    pub m_bmu: usize,
}

impl ZkTerminalLayout {
    /// Packed `F_{q^4}` gadget spec addressing the 3 Level-7 sign-Schnorr mask scalars
    /// `[delta_{b,7}, mu_{b,0}^{(7)}, mu_{b,1}^{(7)}]` within the auxiliary block `0..aux_len`.
    #[inline]
    pub fn sign_mask_spec(&self, params: &ZkTerminalParams) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.sign_mask_off,
            log_base: params.aux_digit_log_base,
            digits: params.aux_digits,
            scalar_base: 0,
            num_scalars: 3,
        }
    }

    /// Packed `F_{q^4}` gadget spec addressing the `4 + 3 * ell_norm_6` scalars of `SC_norm^(6)`
    /// and `Y_6`-Schnorr inside the temporary `[Y_6 (0..n_in) || aux (n_in..n_in+aux_len)]` space.
    #[inline]
    pub fn temp_norm_mask_spec(&self, params: &ZkTerminalParams) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.n_in + self.m_norm_off,
            log_base: params.aux_digit_log_base,
            digits: params.aux_digits,
            scalar_base: 0,
            num_scalars: 4 + 3 * self.ell_norm_6,
        }
    }
}

/// Exact integer-derived Gaussian widths, Banaszczyk `l2` caps, `15.00 * sigma` `linf` caps,
/// and joint 2-vector `Rej_1` repetition bound for the amortized ZK terminal (Level 7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkTerminalBounds {
    /// Deterministic worst-case Euclidean norm bound `beta_{6,tot}` on augmented witness `Y_tilde`.
    pub beta_6_tot: u64,
    /// Deterministic worst-case Euclidean norm bound `beta_mu` on decomposed cross-term masks `mu_hat`.
    pub beta_mu: u64,
    /// Step 7b-1 discrete Gaussian width `sigma_s = ceil(gamma_eff * 27 * sqrt(3) * beta_{6,tot})`.
    pub sigma_s: u64,
    /// Step 7b-1 discrete Gaussian width `sigma_{r,t} = ceil(gamma_eff * 81 * 2^{ell_bt - 1} * sqrt(64 * m_bt))`.
    pub sigma_rt: u64,
    /// Step 7b-2 discrete Gaussian width `sigma_mu = ceil(gamma_eff * 27 * beta_mu)`.
    pub sigma_mu: u64,
    /// Step 7b-2 discrete Gaussian width `sigma_{r,mu} = ceil(gamma_eff * 27 * 2^{ell_{b,mu} - 1} * sqrt(64 * m_{b,mu}))`.
    pub sigma_rmu: u64,
    /// Verified Banaszczyk `l2` cap `B_{z,s} = floor(1.080 * sqrt(64 * m_term) * sigma_s)`.
    pub b_z_s: u64,
    /// Infinity cap `B_{inf,s} = 15 * sigma_s`.
    pub b_inf_s: u64,
    /// Verified Banaszczyk `l2` cap `B_{z,rt} = floor(1.125 * sqrt(64 * m_bt) * sigma_{r,t})`.
    pub b_z_rt: u64,
    /// Infinity cap `B_{inf,rt} = 15 * sigma_{r,t}`.
    pub b_inf_rt: u64,
    /// Verified Banaszczyk `l2` cap `B_{z,mu} = floor(1.163 * sqrt(64 * 8 * mu_digits) * sigma_mu)`.
    pub b_z_mu: u64,
    /// Infinity cap `B_{inf,mu} = 15 * sigma_mu`.
    pub b_inf_mu: u64,
    /// Verified Banaszczyk `l2` cap `B_{z,rmu} = floor(1.112 * sqrt(64 * m_{b,mu}) * sigma_{r,mu})`.
    pub b_z_rmu: u64,
    /// Infinity cap `B_{inf,rmu} = 15 * sigma_{r,mu}`.
    pub b_inf_rmu: u64,
    /// Exact fixed-point joint 2-vector `Rej_1` repetition bound `M = exp(alpha / gamma + 1 / (2 * gamma^2))`.
    pub rej_bound: zk::RejBound,
}

/// Exact integer `ceil(sqrt(2 * (gamma_n / gamma_d)^2 * v_sq))` in `[1, 2^62]`.
fn checked_rej1_sigma_from_v_sq(v_sq: u128, gamma_num: u64, gamma_den: u64) -> Option<u64> {
    if v_sq == 0 || gamma_num == 0 || gamma_den == 0 {
        return None;
    }
    let gn_sq_2 = 2u128
        .checked_mul(gamma_num as u128)?
        .checked_mul(gamma_num as u128)?;
    let gd_sq = (gamma_den as u128).checked_mul(gamma_den as u128)?;
    let sigma_sq_ceil = gn_sq_2.checked_mul(v_sq)?.div_ceil(gd_sq);
    let sigma = ceil_isqrt(sigma_sq_ceil);
    if sigma == 0 || sigma > (1u128 << 62) {
        return None;
    }
    Some(sigma as u64)
}

/// Exact integer `floor((t_num / t_den) * sqrt(dim) * sigma)` via `isqrt(floor((t_num^2 * dim * sigma^2) / t_den^2))`.
fn checked_floor_banaszczyk_cap(t_num: u128, t_den: u128, dim: usize, sigma: u64) -> Option<u64> {
    let s = sigma as u128;
    let num = (t_num * t_num)
        .checked_mul(dim as u128)?
        .checked_mul(s)?
        .checked_mul(s)?;
    let den = t_den.checked_mul(t_den)?;
    let cap = (num / den).isqrt();
    u64::try_from(cap).ok()
}

impl ZkTerminalParams {
    /// Construct standard `r_term = 3` ZK terminal parameters deriving all four 256-bit PRG matrix
    /// seeds deterministically from `(pp_seed, level)`.
    pub fn default_r3(
        pp_seed: &[u8; 32],
        level: u8,
        kappa_term: usize,
        kappa_mu: usize,
    ) -> Self {
        Self {
            r_term: ZK_TERM_CHUNKS,
            kappa_term,
            kappa_mu,
            aux_digit_log_base: 13,
            aux_digits: 5,
            mu_digit_log_base: 8,
            mu_digits: 8,
            blind_bits_t: 17,
            blind_bits_mu: 9,
            jl_gamma_num: jl::JL_GAMMA_LEVEL2_TO_7.0,
            jl_gamma_den: jl::JL_GAMMA_LEVEL2_TO_7.1,
            jl_max_tries: jl::JL_REJ0_MAX_TRIES,
            rej1_alpha: ZK_TERM_REJ1_ALPHA,
            rej1_gamma_num: ZK_TERM_REJ1_GAMMA.0,
            rej1_gamma_den: ZK_TERM_REJ1_GAMMA.1,
            rej1_max_tries: ZK_TERM_REJ1_MAX_TRIES,
            seed_a_term_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_term_A"),
            seed_e_term_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_term_E"),
            seed_d_term_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_term_D"),
            seed_e_d_term_256: derive_matrix_seed_256_ntt(pp_seed, level, b"zk_term_ED"),
            ctx: None,
        }
    }

    /// Structural validity check for the amortized `r_term = 3` ZK terminal parameters.
    pub fn is_valid(&self) -> bool {
        self.r_term == ZK_TERM_CHUNKS
            && self.kappa_term >= 1
            && self.kappa_term <= MAX_LEVEL_RANK
            && self.kappa_mu >= 1
            && self.kappa_mu <= MAX_LEVEL_RANK
            && decomp::try_top_digit_range(self.aux_digit_log_base, self.aux_digits).is_some()
            && decomp::try_top_digit_range(self.mu_digit_log_base, self.mu_digits).is_some()
            && (2..=30).contains(&self.blind_bits_t)
            && (2..=16).contains(&self.blind_bits_mu)
            && self.jl_gamma_num > 0
            && self.jl_gamma_den > 0
            && self.jl_max_tries >= 1
            && self.rej1_alpha >= 1
            && self.rej1_alpha <= 1024
            && self.rej1_gamma_num > 0
            && self.rej1_gamma_num <= (1u64 << 30)
            && self.rej1_gamma_den > 0
            && self.rej1_gamma_den <= (1u64 << 30)
            && self.rej1_max_tries >= 1
            && self.ctx.is_none_or(|c| {
                c.hop_index >= 1 && c.hop_index <= c.total_hops && c.total_hops <= 16
            })
    }

    /// Compute the deterministic Level-7 witness and blinding layout [`ZkTerminalLayout`] for
    /// incoming witness length `n_in` (`N_6`).
    pub fn checked_layout(&self, n_in: usize) -> Option<ZkTerminalLayout> {
        if !self.is_valid() || n_in == 0 || n_in > MAX_WITNESS_LEN {
            return None;
        }
        let entries = n_in.checked_mul(D)?;
        let ell_norm_6 = entries.checked_next_power_of_two()?.trailing_zeros() as usize;
        if !(6..usize::BITS as usize).contains(&ell_norm_6) {
            return None;
        }
        let norm_scalars = ell_norm_6.checked_mul(3)?.checked_add(4)?;
        let m_norm_rings = packed_fq4_rings(norm_scalars);

        let y_jl_off = 0usize;
        let y_jl_hat_len = JL_ZK_RINGS.checked_mul(self.aux_digits)?;
        let b_hat_off = y_jl_off.checked_add(y_jl_hat_len)?;
        let b_hat_len = self.aux_digits;
        let sign_mask_off = b_hat_off.checked_add(b_hat_len)?;
        let sign_mask_hat_len = self.aux_digits;
        let jl_aux_len = sign_mask_off.checked_add(sign_mask_hat_len)?;

        let g_lift_off = jl_aux_len;
        let g_lift_hat_len = JL_LIFTS.checked_mul(self.aux_digits)?;
        let m_norm_off = g_lift_off.checked_add(g_lift_hat_len)?;
        let m_norm_hat_len = m_norm_rings.checked_mul(self.aux_digits)?;
        let aux_len = m_norm_off.checked_add(m_norm_hat_len)?;

        let y6_off = aux_len;
        let n_tilde = aux_len.checked_add(n_in)?;
        let m_term = n_tilde.div_ceil(self.r_term).max(jl_aux_len);
        let m_bt = zk::crt_blind_cols(self.kappa_term, self.blind_bits_t);
        let mu_hat_len = ZK_TERM_MU_RINGS.checked_mul(self.mu_digits)?;
        let m_bmu = zk::crt_blind_cols(self.kappa_mu, self.blind_bits_mu);

        Some(ZkTerminalLayout {
            n_in,
            ell_norm_6,
            y_jl_off,
            y_jl_hat_len,
            b_hat_off,
            b_hat_len,
            sign_mask_off,
            sign_mask_hat_len,
            jl_aux_len,
            g_lift_off,
            g_lift_hat_len,
            m_norm_off,
            m_norm_rings,
            m_norm_hat_len,
            aux_len,
            y6_off,
            n_tilde,
            m_term,
            m_bt,
            mu_hat_len,
            m_bmu,
        })
    }

    /// Compute exact integer-derived Gaussian widths and Banaszczyk caps [`ZkTerminalBounds`]
    /// for incoming `(n_in, beta_in)`.
    pub fn checked_bounds(&self, n_in: usize, beta_in: u64) -> Option<ZkTerminalBounds> {
        if beta_in == 0 || beta_in > sumcheck_ext::MAX_EXACT_NORM_BETA {
            return None;
        }
        let layout = self.checked_layout(n_in)?;

        // Worst-case Euclidean norm bound beta_{6,tot} on augmented witness Y_tilde.
        let half_aux = 1u128 << (self.aux_digit_log_base - 1);
        let (top_min_a, top_max_a) =
            decomp::try_top_digit_range(self.aux_digit_log_base, self.aux_digits)?;
        let top_abs_a = top_min_a.unsigned_abs().max(top_max_a.unsigned_abs()) as u128;
        let per_coeff_sq_aux = ((self.aux_digits - 1) as u128)
            .checked_mul(half_aux * half_aux)?
            .checked_add(top_abs_a * top_abs_a)?;
        let full_aux_rings = JL_ZK_RINGS
            .checked_add(JL_LIFTS)?
            .checked_add(layout.m_norm_rings)?;
        let aux_coeffs = full_aux_rings.checked_mul(D)?.checked_add(12)?;
        let aux_sq = (aux_coeffs as u128)
            .checked_mul(per_coeff_sq_aux)?
            .checked_add(1)?;
        let beta_6_tot_sq = (beta_in as u128)
            .checked_mul(beta_in as u128)?
            .checked_add(aux_sq)?;
        let beta_6_tot = u64::try_from(ceil_isqrt(beta_6_tot_sq)).ok()?;

        // Worst-case Euclidean norm bound beta_mu on balanced-decomposed (mu, nu).
        let half_mu = 1u128 << (self.mu_digit_log_base - 1);
        let (top_min_m, top_max_m) =
            decomp::try_top_digit_range(self.mu_digit_log_base, self.mu_digits)?;
        let top_abs_m = top_min_m.unsigned_abs().max(top_max_m.unsigned_abs()) as u128;
        let per_coeff_sq_mu = ((self.mu_digits - 1) as u128)
            .checked_mul(half_mu * half_mu)?
            .checked_add(top_abs_m * top_abs_m)?;
        let beta_mu_sq = (ZK_TERM_MU_RINGS as u128)
            .checked_mul(D as u128)?
            .checked_mul(per_coeff_sq_mu)?;
        let beta_mu = u64::try_from(ceil_isqrt(beta_mu_sq)).ok()?;

        // Gaussian widths ensuring ||v_1||^2 / sigma_1^2 + ||v_2||^2 / sigma_2^2 <= 1 / gamma_term^2.
        let op = CHALLENGE_OP_NORM_MAX as u128;
        let op_sq = op * op;
        let r_op = (ZK_TERM_CHUNKS as u128) * op;

        let v_s_sq = op_sq
            .checked_mul(ZK_TERM_CHUNKS as u128)?
            .checked_mul(beta_6_tot as u128)?
            .checked_mul(beta_6_tot as u128)?;
        let sigma_s =
            checked_rej1_sigma_from_v_sq(v_s_sq, self.rej1_gamma_num, self.rej1_gamma_den)?;

        let half_bt = 1u128 << (self.blind_bits_t - 1);
        let v_rt_sq = (r_op * r_op)
            .checked_mul(half_bt)?
            .checked_mul(half_bt)?
            .checked_mul((layout.m_bt as u128).checked_mul(D as u128)?)?;
        let sigma_rt =
            checked_rej1_sigma_from_v_sq(v_rt_sq, self.rej1_gamma_num, self.rej1_gamma_den)?;

        let v_mu_sq = op_sq
            .checked_mul(beta_mu as u128)?
            .checked_mul(beta_mu as u128)?;
        let sigma_mu =
            checked_rej1_sigma_from_v_sq(v_mu_sq, self.rej1_gamma_num, self.rej1_gamma_den)?;

        let half_bmu = 1u128 << (self.blind_bits_mu - 1);
        let v_rmu_sq = op_sq
            .checked_mul(half_bmu)?
            .checked_mul(half_bmu)?
            .checked_mul((layout.m_bmu as u128).checked_mul(D as u128)?)?;
        let sigma_rmu =
            checked_rej1_sigma_from_v_sq(v_rmu_sq, self.rej1_gamma_num, self.rej1_gamma_den)?;

        // Verified Banaszczyk l2 caps (1.080, 1.125, 1.163, 1.112) and 15.00 * sigma linf caps.
        let dim_s = layout.m_term.checked_mul(D)?;
        let dim_rt = layout.m_bt.checked_mul(D)?;
        let dim_mu = layout.mu_hat_len.checked_mul(D)?;
        let dim_rmu = layout.m_bmu.checked_mul(D)?;

        let b_z_s = checked_floor_banaszczyk_cap(27, 25, dim_s, sigma_s)?;
        let b_z_rt = checked_floor_banaszczyk_cap(9, 8, dim_rt, sigma_rt)?;
        let b_z_mu = checked_floor_banaszczyk_cap(1163, 1000, dim_mu, sigma_mu)?;
        let b_z_rmu = checked_floor_banaszczyk_cap(139, 125, dim_rmu, sigma_rmu)?;

        let max_linf = ((P - 1) / 2).min(i64::MAX as u64);
        let b_inf_s = 15u64.checked_mul(sigma_s).filter(|&v| v <= max_linf)?;
        let b_inf_rt = 15u64.checked_mul(sigma_rt).filter(|&v| v <= max_linf)?;
        let b_inf_mu = 15u64.checked_mul(sigma_mu).filter(|&v| v <= max_linf)?;
        let b_inf_rmu = 15u64.checked_mul(sigma_rmu).filter(|&v| v <= max_linf)?;

        let rej_bound = zk::RejBound::for_rej1_alpha_gamma(
            self.rej1_alpha,
            self.rej1_gamma_num,
            self.rej1_gamma_den,
        );

        Some(ZkTerminalBounds {
            beta_6_tot,
            beta_mu,
            sigma_s,
            sigma_rt,
            sigma_mu,
            sigma_rmu,
            b_z_s,
            b_inf_s,
            b_z_rt,
            b_inf_rt,
            b_z_mu,
            b_inf_mu,
            b_z_rmu,
            b_inf_rmu,
            rej_bound,
        })
    }

    /// Checked canonical serialized byte length of a [`ZkTerminalProof`] (including `SC_norm^(6)`
    /// + `Y_6`-Schnorr) for incoming `(n_in, beta_in)`.
    pub fn checked_expected_proof_bytes(&self, n_in: usize, beta_in: u64) -> Option<usize> {
        let layout = self.checked_layout(n_in)?;
        let bounds = self.checked_bounds(n_in, beta_in)?;
        let jl_params = BimodalJlParams::try_new(beta_in, self.jl_gamma_num, self.jl_gamma_den)?;

        let t_bytes = ZK_TERM_CHUNKS
            .checked_mul(self.kappa_term)?
            .checked_mul(D * 8)?;
        let p_jl_bytes = codec::signed_packed_bytes(JL_ZK_ROWS, jl_params.b_p_inf)?;
        let sign_schnorr_bytes = 3 * 32;
        let norm_bytes = 32usize
            .checked_add(layout.ell_norm_6.checked_mul(3 * 32)?)?
            .checked_add(3 * 32)?;
        let lift_bytes = JL_LIFTS.checked_mul(D * 8)?;
        let u_mu_bytes = self.kappa_mu.checked_mul(D * 8)?;
        let h_wire_bytes = ZK_TERM_H_WIRE.checked_mul(D * 8)?;
        let g1_bytes = ZK_TERM_CHUNKS.checked_mul(D * 8)?;
        let c_bytes = ZK_TERM_CHUNKS.checked_mul(D)?;
        let z_s_bytes = codec::signed_packed_bytes(layout.m_term.checked_mul(D)?, bounds.b_inf_s)?;
        let z_rt_bytes = codec::signed_packed_bytes(layout.m_bt.checked_mul(D)?, bounds.b_inf_rt)?;
        let d_bytes = D;
        let z_mu_bytes =
            codec::signed_packed_bytes(layout.mu_hat_len.checked_mul(D)?, bounds.b_inf_mu)?;
        let z_rmu_bytes =
            codec::signed_packed_bytes(layout.m_bmu.checked_mul(D)?, bounds.b_inf_rmu)?;

        t_bytes
            .checked_add(p_jl_bytes)?
            .checked_add(sign_schnorr_bytes)?
            .checked_add(norm_bytes)?
            .checked_add(lift_bytes)?
            .checked_add(u_mu_bytes)?
            .checked_add(h_wire_bytes)?
            .checked_add(g1_bytes)?
            .checked_add(c_bytes)?
            .checked_add(z_s_bytes)?
            .checked_add(z_rt_bytes)?
            .checked_add(d_bytes)?
            .checked_add(z_mu_bytes)?
            .checked_add(z_rmu_bytes)
    }
}

/// Wire proof emitted by the amortized zero-knowledge terminal level (`r_term = 3`, Level 7).
///
/// Transmits wire challenges `(c, d_term)` (`192 + 64 = 256 B` canonical) and `h_wire in R_q^5`
/// while omitting `(w_t, w_mu, v_mu, h_22)` for algebraic reconstruction by the verifier.
#[derive(Clone, PartialEq, Eq)]
pub struct ZkTerminalProof {
    /// Three blinded chunk commitments `t_0^{term}, t_1^{term}, t_2^{term} in R_q^{kappa_term}`.
    pub t_term: [Vec<Rq>; ZK_TERM_CHUNKS],
    /// Accepted 512-entry bimodal `Rej_0` masked JL projection `p_JL^{(7)}`.
    pub p_jl: [i64; JL_ZK_ROWS],
    /// 3-scalar sign Schnorr proof `(C_{b,0}^{(7)}, C_{b,1}^{(7)}, z_b^{(7)})` for `b_7^2 == 1`.
    pub sign_schnorr: QuadSchnorrProof4,
    /// Exact-norm cubic sum-check `SC_norm^{(6)}` + 3-scalar `Y_6`-Schnorr proof.
    pub norm_proof: ExactNormZkProof,
    /// Three masked constant-term lift polynomials `b_tilde^{(7,0..2)} in R_q^3`.
    pub b_lifts: [Rq; JL_LIFTS],
    /// Blinded cross-term mask commitment `u_mu in R_q^{kappa_mu}`.
    pub u_mu: Vec<Rq>,
    /// Five masked cross-terms `[h_00, h_11, h_01, h_02, h_12] in R_q^5` (`h_22` reconstructed).
    pub h_wire: [Rq; ZK_TERM_H_WIRE],
    /// Three masked linear-mask terms `g_{1,0..2} in R_q^3`.
    pub g1_tilde: [Rq; ZK_TERM_CHUNKS],
    /// Step 7b-1 wire challenge triple `c = [c_0, c_1, c_2] in C_acc^3` (`192 B` canonical).
    pub c: [Challenge; ZK_TERM_CHUNKS],
    /// Step 7b-1 chunk response `z_s in Z^{64 * m_term}`.
    pub z_s: Vec<[i64; D]>,
    /// Step 7b-1 blinding response `z_{r,t} in Z^{64 * m_bt}`.
    pub z_rt: Vec<[i64; D]>,
    /// Step 7b-2 wire challenge `d^{term} in C_acc` (`64 B` canonical).
    pub d_term: Challenge,
    /// Step 7b-2 mask response `z_mu in Z^{64 * 8 * mu_digits}`.
    pub z_mu: Vec<[i64; D]>,
    /// Step 7b-2 mask-blinding response `z_{r,mu} in Z^{64 * m_bmu}`.
    pub z_rmu: Vec<[i64; D]>,
    /// Explicit first messages, present iff the proof was produced in
    /// [`ZkTerminalMode::FoldedHeader`] mode.
    pub folded: Option<ZkFoldedFirstMessages>,
}

impl fmt::Debug for ZkTerminalProof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZkTerminalProof")
            .field("kappa_term", &self.t_term[0].len())
            .field("p_jl_l2_sq", &jl::l2_sq(&self.p_jl))
            .field("norm_rounds", &self.norm_proof.sumcheck.round_polys.len())
            .field("kappa_mu", &self.u_mu.len())
            .field("m_term", &self.z_s.len())
            .field("m_bt", &self.z_rt.len())
            .field("mu_hat_len", &self.z_mu.len())
            .field("m_bmu", &self.z_rmu.len())
            .finish()
    }
}

fn pack_signed_ring_vec(polys: &[[i64; D]], max_abs: u64, out: &mut Vec<u8>) {
    let mut flat = Vec::with_capacity(polys.len() * D);
    for p in polys {
        flat.extend_from_slice(p);
    }
    codec::pack_signed(&flat, max_abs, out);
}

fn read_signed_ring_vec(
    dec: &mut codec::Decoder<'_>,
    rings: usize,
    max_abs: u64,
) -> Option<Vec<[i64; D]>> {
    let count = rings.checked_mul(D)?;
    let flat = dec.read_signed(count, max_abs)?;
    let mut out = Vec::with_capacity(rings);
    for chunk in flat.as_chunks::<D>().0 {
        out.push(*chunk);
    }
    Some(out)
}

fn decode_certified_challenge(dec: &mut codec::Decoder<'_>) -> Option<Challenge> {
    let raw = dec.read_u8_slice(D)?;
    let mut coeffs = [0i8; D];
    for k in 0..D {
        coeffs[k] = raw[k] as i8;
    }
    let ch = Challenge(coeffs);
    if !ch.is_valid_certified() {
        return None;
    }
    Some(ch)
}

impl ZkTerminalProof {
    /// Exact canonical serialized byte length of this proof for `(jl_params, bounds)`.
    pub fn serialized_bytes(&self, jl_params: &BimodalJlParams, bounds: &ZkTerminalBounds) -> usize {
        let t_b: usize = self.t_term.iter().map(|v| v.len() * D * 8).sum();
        let p_jl_b = codec::signed_packed_bytes(JL_ZK_ROWS, jl_params.b_p_inf)
            .expect("p_jl packed byte length overflow");
        let sign_b = 3 * 32;
        let norm_b = 32 + self.norm_proof.sumcheck.round_polys.len() * 3 * 32 + 3 * 32;
        let lift_b = JL_LIFTS * D * 8;
        let u_mu_b = self.u_mu.len() * D * 8;
        let h_wire_b = ZK_TERM_H_WIRE * D * 8;
        let g1_b = ZK_TERM_CHUNKS * D * 8;
        let c_b = ZK_TERM_CHUNKS * D;
        let z_s_b = codec::signed_packed_bytes(self.z_s.len() * D, bounds.b_inf_s)
            .expect("z_s packed byte length overflow");
        let z_rt_b = codec::signed_packed_bytes(self.z_rt.len() * D, bounds.b_inf_rt)
            .expect("z_rt packed byte length overflow");
        let d_b = D;
        let z_mu_b = codec::signed_packed_bytes(self.z_mu.len() * D, bounds.b_inf_mu)
            .expect("z_mu packed byte length overflow");
        let z_rmu_b = codec::signed_packed_bytes(self.z_rmu.len() * D, bounds.b_inf_rmu)
            .expect("z_rmu packed byte length overflow");
        t_b + p_jl_b
            + sign_b
            + norm_b
            + lift_b
            + u_mu_b
            + h_wire_b
            + g1_b
            + c_b
            + z_s_b
            + z_rt_b
            + d_b
            + z_mu_b
            + z_rmu_b
    }

    /// Canonically encode this terminal proof into bytes using `codec` fixed-width packing.
    pub fn to_bytes(&self, jl_params: &BimodalJlParams, bounds: &ZkTerminalBounds) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_bytes(jl_params, bounds));
        for ti in &self.t_term {
            codec::pack_rq_slice(ti, &mut out);
        }
        codec::pack_signed(&self.p_jl, jl_params.b_p_inf, &mut out);
        codec::pack_fq4(self.sign_schnorr.c0, &mut out);
        codec::pack_fq4(self.sign_schnorr.c1, &mut out);
        codec::pack_fq4(self.sign_schnorr.z, &mut out);
        codec::pack_fq4(self.norm_proof.sumcheck.mask_sum, &mut out);
        for poly in &self.norm_proof.sumcheck.round_polys {
            for &v in poly {
                codec::pack_fq4(v, &mut out);
            }
        }
        codec::pack_fq4(self.norm_proof.schnorr.c0, &mut out);
        codec::pack_fq4(self.norm_proof.schnorr.c1, &mut out);
        codec::pack_fq4(self.norm_proof.schnorr.z, &mut out);
        codec::pack_rq_slice(&self.b_lifts, &mut out);
        codec::pack_rq_slice(&self.u_mu, &mut out);
        codec::pack_rq_slice(&self.h_wire, &mut out);
        codec::pack_rq_slice(&self.g1_tilde, &mut out);
        for ci in &self.c {
            assert!(ci.is_valid_certified(), "non-certified challenge c in ZkTerminalProof");
            out.extend_from_slice(&ci.to_transcript_bytes());
        }
        pack_signed_ring_vec(&self.z_s, bounds.b_inf_s, &mut out);
        pack_signed_ring_vec(&self.z_rt, bounds.b_inf_rt, &mut out);
        assert!(
            self.d_term.is_valid_certified(),
            "non-certified challenge d_term in ZkTerminalProof"
        );
        out.extend_from_slice(&self.d_term.to_transcript_bytes());
        pack_signed_ring_vec(&self.z_mu, bounds.b_inf_mu, &mut out);
        pack_signed_ring_vec(&self.z_rmu, bounds.b_inf_rmu, &mut out);
        debug_assert_eq!(out.len(), self.serialized_bytes(jl_params, bounds));
        out
    }

    /// Decode a canonical byte slice into a [`ZkTerminalProof`], enforcing exact length,
    /// canonical field limbs, certified challenges, signed-cap ranges, zero unused padding bits,
    /// and exact EOF.
    pub fn from_bytes(
        bytes: &[u8],
        params: &ZkTerminalParams,
        n_in: usize,
        beta_in: u64,
    ) -> Option<Self> {
        let expected = params.checked_expected_proof_bytes(n_in, beta_in)?;
        if bytes.len() != expected || expected > MAX_PROOF_BYTES {
            return None;
        }
        let layout = params.checked_layout(n_in)?;
        let bounds = params.checked_bounds(n_in, beta_in)?;
        let jl_params = BimodalJlParams::try_new(beta_in, params.jl_gamma_num, params.jl_gamma_den)?;

        let mut dec = codec::Decoder::new(bytes);
        let t0 = dec.read_rq_slice(params.kappa_term)?;
        let t1 = dec.read_rq_slice(params.kappa_term)?;
        let t2 = dec.read_rq_slice(params.kappa_term)?;
        let p_vec = dec.read_signed(JL_ZK_ROWS, jl_params.b_p_inf)?;
        let p_jl: [i64; JL_ZK_ROWS] = p_vec.try_into().ok()?;
        let sign_schnorr = QuadSchnorrProof4 {
            c0: dec.read_fq4()?,
            c1: dec.read_fq4()?,
            z: dec.read_fq4()?,
        };
        let mask_sum = dec.read_fq4()?;
        let mut round_polys = Vec::with_capacity(layout.ell_norm_6);
        for _ in 0..layout.ell_norm_6 {
            round_polys.push([
                dec.read_fq4()?,
                dec.read_fq4()?,
                dec.read_fq4()?,
            ]);
        }
        let norm_schnorr = QuadSchnorrProof4 {
            c0: dec.read_fq4()?,
            c1: dec.read_fq4()?,
            z: dec.read_fq4()?,
        };
        let lifts_vec = dec.read_rq_slice(JL_LIFTS)?;
        let b_lifts: [Rq; JL_LIFTS] = lifts_vec.try_into().ok()?;
        let u_mu = dec.read_rq_slice(params.kappa_mu)?;
        let h_vec = dec.read_rq_slice(ZK_TERM_H_WIRE)?;
        let h_wire: [Rq; ZK_TERM_H_WIRE] = h_vec.try_into().ok()?;
        let g1_vec = dec.read_rq_slice(ZK_TERM_CHUNKS)?;
        let g1_tilde: [Rq; ZK_TERM_CHUNKS] = g1_vec.try_into().ok()?;
        let c = [
            decode_certified_challenge(&mut dec)?,
            decode_certified_challenge(&mut dec)?,
            decode_certified_challenge(&mut dec)?,
        ];
        let z_s = read_signed_ring_vec(&mut dec, layout.m_term, bounds.b_inf_s)?;
        let z_rt = read_signed_ring_vec(&mut dec, layout.m_bt, bounds.b_inf_rt)?;
        let d_term = decode_certified_challenge(&mut dec)?;
        let z_mu = read_signed_ring_vec(&mut dec, layout.mu_hat_len, bounds.b_inf_mu)?;
        let z_rmu = read_signed_ring_vec(&mut dec, layout.m_bmu, bounds.b_inf_rmu)?;
        if !dec.finish() {
            return None;
        }
        Some(Self {
            t_term: [t0, t1, t2],
            p_jl,
            sign_schnorr,
            norm_proof: ExactNormZkProof {
                sumcheck: ExactNormSumcheckProof { mask_sum, round_polys },
                schnorr: norm_schnorr,
            },
            b_lifts,
            u_mu,
            h_wire,
            g1_tilde,
            c,
            z_s,
            z_rt,
            d_term,
            z_mu,
            z_rmu,
            folded: None,
        })
    }
}

impl ZkTerminalProof {
    /// Split a folded-header proof into its public header (responses removed) and the private
    /// masked witness. Returns `None` unless the proof carries explicit first messages.
    pub fn split_folded(mut self) -> Option<(ZkTerminalProof, ZkMaskedTerminalWitness)> {
        self.folded.as_ref()?;
        let w = ZkMaskedTerminalWitness {
            z_s: std::mem::take(&mut self.z_s),
            z_rt: std::mem::take(&mut self.z_rt),
            z_mu: std::mem::take(&mut self.z_mu),
            z_rmu: std::mem::take(&mut self.z_rmu),
        };
        Some((self, w))
    }

    /// Re-attach a masked witness to a public folded header (for native verification).
    pub fn join_folded(header: &ZkTerminalProof, w: &ZkMaskedTerminalWitness) -> ZkTerminalProof {
        let mut p = header.clone();
        p.z_s = w.z_s.clone();
        p.z_rt = w.z_rt.clone();
        p.z_mu = w.z_mu.clone();
        p.z_rmu = w.z_rmu.clone();
        p
    }

    /// Canonical encoding of a folded header: the phase-a fields, `u_mu`, `h_wire`, `g1_tilde`,
    /// and the explicit first messages `(w_t, w_mu, v_mu)`; no challenges and no responses.
    /// Returns `None` if the proof carries no explicit first messages.
    pub fn folded_header_to_bytes(&self, jl_params: &BimodalJlParams) -> Option<Vec<u8>> {
        let f = self.folded.as_ref()?;
        let mut out = Vec::new();
        for ti in &self.t_term {
            codec::pack_rq_slice(ti, &mut out);
        }
        codec::pack_signed(&self.p_jl, jl_params.b_p_inf, &mut out);
        codec::pack_fq4(self.sign_schnorr.c0, &mut out);
        codec::pack_fq4(self.sign_schnorr.c1, &mut out);
        codec::pack_fq4(self.sign_schnorr.z, &mut out);
        codec::pack_fq4(self.norm_proof.sumcheck.mask_sum, &mut out);
        for poly in &self.norm_proof.sumcheck.round_polys {
            for &v in poly {
                codec::pack_fq4(v, &mut out);
            }
        }
        codec::pack_fq4(self.norm_proof.schnorr.c0, &mut out);
        codec::pack_fq4(self.norm_proof.schnorr.c1, &mut out);
        codec::pack_fq4(self.norm_proof.schnorr.z, &mut out);
        codec::pack_rq_slice(&self.b_lifts, &mut out);
        codec::pack_rq_slice(&self.u_mu, &mut out);
        codec::pack_rq_slice(&self.h_wire, &mut out);
        codec::pack_rq_slice(&self.g1_tilde, &mut out);
        codec::pack_rq_slice(&f.w_t, &mut out);
        codec::pack_rq_slice(&f.w_mu, &mut out);
        codec::pack_rq_slice(std::slice::from_ref(&f.v_mu), &mut out);
        Some(out)
    }
}

impl ZkMaskedTerminalWitness {
    /// Canonical packed encoding of the four masked responses under the caps of `bounds`.
    pub fn to_bytes(&self, bounds: &ZkTerminalBounds) -> Vec<u8> {
        let mut out = Vec::new();
        pack_signed_ring_vec(&self.z_s, bounds.b_inf_s, &mut out);
        pack_signed_ring_vec(&self.z_rt, bounds.b_inf_rt, &mut out);
        pack_signed_ring_vec(&self.z_mu, bounds.b_inf_mu, &mut out);
        pack_signed_ring_vec(&self.z_rmu, bounds.b_inf_rmu, &mut out);
        out
    }
}

/// Complete prover output of the amortized zero-knowledge terminal level (Level 7).
#[derive(Clone)]
pub struct ZkTerminalProverOutput {
    pub proof: ZkTerminalProof,
    /// Number of local bimodal `Rej_0` JL attempts executed (`1..=params.jl_max_tries`).
    pub jl_tries: usize,
    /// Number of local joint 2-vector `Rej_1` attempts executed in Step 7b-1.
    pub rej1_step1_tries: usize,
    /// Number of local joint 2-vector `Rej_1` attempts executed in Step 7b-2.
    pub rej1_step2_tries: usize,
    /// Detailed per-phase prover timings for Level 7.
    pub timings: ZkTerminalProveTimings,
}

/// Sample a uniform canonical ring element from `rng`.
fn sample_rq_from_rng(rng: &mut impl ZkRng) -> Rq {
    let mut coeffs = [F::ZERO; D];
    for c in &mut coeffs {
        *c = sample_f_from_rng(rng);
    }
    Rq(coeffs)
}

/// Negacyclic integer multiply-accumulate `acc += c * f` for a certified challenge `c` and `i32`
/// polynomial `f` (overflow-free in `i64`: `||c||_1 <= 96`, `|f| <= 2^31`).
#[inline]
fn mac_challenge_i32_into(c: &Challenge, f: &[i32; D], acc: &mut [i64; D]) {
    for a in 0..D {
        let ca = c.0[a] as i64;
        if ca == 0 {
            continue;
        }
        let split = D - a;
        for b in 0..split {
            acc[a + b] += ca * (f[b] as i64);
        }
        for b in split..D {
            acc[b - split] -= ca * (f[b] as i64);
        }
    }
}

/// Forward-NTT a slice of `[i32; D]` polynomials in parallel.
fn forward_i32_slice_par(v: &[[i32; D]], threads: usize) -> Vec<RqNtt> {
    if v.is_empty() {
        return Vec::new();
    }
    let workers = threads.max(1).min(v.len());
    if workers <= 1 || v.len() < 128 {
        return v
            .iter()
            .map(|p| rel::l0_kernels::rq_forward(&rel::i32_poly_to_rq(p)))
            .collect();
    }
    let mut out = vec![RqNtt::zero(); v.len()];
    let chunk = crate::pool::split_len(v.len(), workers);
    crate::pool::par_chunks_mut(workers, &mut out, chunk, |idx, dst| {
        let lo = idx * chunk;
        let len = dst.len();
        for (d, s) in dst.iter_mut().zip(v[lo..lo + len].iter()) {
            *d = rel::l0_kernels::rq_forward(&rel::i32_poly_to_rq(s));
        }
    });
    out
}

/// Forward-NTT a slice of `[i64; D]` polynomials in parallel.
fn forward_i64_slice_par(v: &[[i64; D]], threads: usize) -> Vec<RqNtt> {
    if v.is_empty() {
        return Vec::new();
    }
    let fwd_i64 = |p: &[i64; D]| -> RqNtt {
        let mut rq = [F::ZERO; D];
        for (dst, &v) in rq.iter_mut().zip(p.iter()) {
            *dst = rel::i64_to_f(v);
        }
        rel::l0_kernels::rq_forward(&Rq(rq))
    };
    let workers = threads.max(1).min(v.len());
    if workers <= 1 || v.len() < 128 {
        return v.iter().map(fwd_i64).collect();
    }
    let mut out = vec![RqNtt::zero(); v.len()];
    let chunk = crate::pool::split_len(v.len(), workers);
    crate::pool::par_chunks_mut(workers, &mut out, chunk, |idx, dst| {
        let lo = idx * chunk;
        let len = dst.len();
        for (d, s) in dst.iter_mut().zip(v[lo..lo + len].iter()) {
            *d = fwd_i64(s);
        }
    });
    out
}

/// Compute `A * x + E * r` in `R_q^rows` from pre-transformed row-major NTT matrices.
fn matvec2_ntt(
    a_ntt: &[RqNtt],
    cols_a: usize,
    e_ntt: &[RqNtt],
    cols_e: usize,
    rows: usize,
    x_ntt: &[RqNtt],
    r_ntt: &[RqNtt],
) -> Vec<Rq> {
    debug_assert_eq!(x_ntt.len(), cols_a);
    debug_assert_eq!(r_ntt.len(), cols_e);
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let a_row = &a_ntt[row * cols_a..(row + 1) * cols_a];
        let e_row = &e_ntt[row * cols_e..(row + 1) * cols_e];
        let mut sum = rel::l0_kernels::mac_slices_ntt(a_row, x_ntt);
        if !e_row.is_empty() {
            let er = rel::l0_kernels::mac_slices_ntt(e_row, r_ntt);
            rel::add_rq_ntt(&mut sum, &er);
        }
        out.push(rel::l0_kernels::rq_inverse(&sum));
    }
    out
}

/// Compute inner product `<a_ntt, b_ntt>` in `R_q`.
#[inline]
fn inner_ntt(a_ntt: &[RqNtt], b_ntt: &[RqNtt]) -> Rq {
    debug_assert_eq!(a_ntt.len(), b_ntt.len());
    rel::l0_kernels::rq_inverse(&rel::l0_kernels::mac_slices_ntt(a_ntt, b_ntt))
}

/// Streaming (or cached row-major NTT) 256-bit PRG two-matrix-vector product `A * x + E * r` in
/// `R_q^rows`, parallelized across rows for verifier reconstruction of `w_t` and `w_mu`.
#[allow(clippy::too_many_arguments)]
fn prg_matvec2_256_ntt_par(
    seed_a: &[u8; 32],
    x_ntt: &[RqNtt],
    seed_e: &[u8; 32],
    r_ntt: &[RqNtt],
    rows: usize,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> Vec<Rq> {
    if rows == 0 {
        return Vec::new();
    }
    let cached_a = cache.and_then(|c| c.get_row_major_256(seed_a, MatrixDomain::Ntt));
    let cached_e = cache.and_then(|c| c.get_row_major_256(seed_e, MatrixDomain::Ntt));
    let key_a = cache
        .and_then(|c| c.get_key_256(seed_a, MatrixDomain::Ntt))
        .unwrap_or_else(|| Aes128Key::from_seed_256_ntt(seed_a));
    let key_e = cache
        .and_then(|c| c.get_key_256(seed_e, MatrixDomain::Ntt))
        .unwrap_or_else(|| Aes128Key::from_seed_256_ntt(seed_e));
    #[cfg(target_arch = "x86_64")]
    let prep_avx2 = if rel::l0_kernels::avx2_l0_opt_enabled() {
        use rel::l0_kernels::x86_avx2::PreppedNttAvx2;
        let xp: Vec<PreppedNttAvx2> = x_ntt.iter().map(PreppedNttAvx2::from_ntt).collect();
        let rp: Vec<PreppedNttAvx2> = r_ntt.iter().map(PreppedNttAvx2::from_ntt).collect();
        Some((xp, rp))
    } else {
        None
    };
    let eval_row = |row: usize| -> Rq {
        #[cfg(target_arch = "x86_64")]
        if let Some((ref xp, ref rp)) = prep_avx2 {
            let mut refs: Vec<(&rel::l0_kernels::x86_avx2::PreppedNttAvx2, &RqNtt)> =
                Vec::with_capacity(x_ntt.len() + r_ntt.len());
            let mut owned: Vec<(&rel::l0_kernels::x86_avx2::PreppedNttAvx2, RqNtt)> =
                Vec::with_capacity(x_ntt.len() + r_ntt.len());
            if let Some(mat) = cached_a.filter(|m| row < m.rows) {
                let cached_cols = x_ntt.len().min(mat.cached_cols);
                let row_slice = mat.row_slice(row);
                for col in 0..cached_cols {
                    refs.push((&xp[col], &row_slice[col]));
                }
                for (col, xpc) in xp.iter().enumerate().skip(cached_cols) {
                    owned.push((xpc, key_a.expand_rq_ntt(row, col)));
                }
            } else {
                for (col, xpc) in xp.iter().enumerate() {
                    owned.push((xpc, key_a.expand_rq_ntt(row, col)));
                }
            }
            if let Some(mat) = cached_e.filter(|m| row < m.rows) {
                let cached_cols = r_ntt.len().min(mat.cached_cols);
                let row_slice = mat.row_slice(row);
                for col in 0..cached_cols {
                    refs.push((&rp[col], &row_slice[col]));
                }
                for (col, rpc) in rp.iter().enumerate().skip(cached_cols) {
                    owned.push((rpc, key_e.expand_rq_ntt(row, col)));
                }
            } else {
                for (col, rpc) in rp.iter().enumerate() {
                    owned.push((rpc, key_e.expand_rq_ntt(row, col)));
                }
            }
            // SAFETY: `prep_avx2` verified AVX2 support.
            let ntt_val = unsafe {
                rel::l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(&refs, &owned)
            };
            return rel::l0_kernels::rq_inverse(&ntt_val);
        }
        let mut refs: Vec<(&RqNtt, &RqNtt)> = Vec::with_capacity(x_ntt.len() + r_ntt.len());
        let mut owned: Vec<(&RqNtt, RqNtt)> = Vec::with_capacity(x_ntt.len() + r_ntt.len());
        if let Some(mat) = cached_a.filter(|m| row < m.rows) {
            let cached_cols = x_ntt.len().min(mat.cached_cols);
            let row_slice = mat.row_slice(row);
            for col in 0..cached_cols {
                refs.push((&x_ntt[col], &row_slice[col]));
            }
            for (col, xn) in x_ntt.iter().enumerate().skip(cached_cols) {
                owned.push((xn, key_a.expand_rq_ntt(row, col)));
            }
        } else {
            for (col, xn) in x_ntt.iter().enumerate() {
                owned.push((xn, key_a.expand_rq_ntt(row, col)));
            }
        }
        if let Some(mat) = cached_e.filter(|m| row < m.rows) {
            let cached_cols = r_ntt.len().min(mat.cached_cols);
            let row_slice = mat.row_slice(row);
            for col in 0..cached_cols {
                refs.push((&r_ntt[col], &row_slice[col]));
            }
            for (col, rn) in r_ntt.iter().enumerate().skip(cached_cols) {
                owned.push((rn, key_e.expand_rq_ntt(row, col)));
            }
        } else {
            for (col, rn) in r_ntt.iter().enumerate() {
                owned.push((rn, key_e.expand_rq_ntt(row, col)));
            }
        }
        rel::l0_kernels::mac_refs_and_owned_rq(&refs, &owned)
    };
    let workers = threads.max(1).min(rows);
    if workers <= 1 || rows <= 1 {
        return (0..rows).map(eval_row).collect();
    }
    let mut out = vec![Rq::zero(); rows];
    let chunk = crate::pool::split_len(rows, workers);
    let eval_ref = &eval_row;
    crate::pool::par_chunks_mut(workers, &mut out, chunk, |idx, dst| {
        let row_lo = idx * chunk;
        for (off, slot) in dst.iter_mut().enumerate() {
            *slot = eval_ref(row_lo + off);
        }
    });
    out
}

/// Absorb the complete public Level-7 ZK terminal header into the Fiat--Shamir transcript.
fn absorb_zk_terminal_header(
    tr: &mut Transcript,
    rel: &LinearRelation,
    params: &ZkTerminalParams,
    layout: &ZkTerminalLayout,
    binding: RelationBinding,
) {
    let rel_digest = binding.digest(rel);
    tr.absorb_bytes(b"term-level-domain", b"zkdrk-zk-term-v1");
    tr.absorb_u64(b"level_idx", binding.level_idx());
    tr.absorb_u64(b"rel_bind_mode", binding.mode_tag());
    tr.absorb_bytes(b"rel_digest", &rel_digest);
    tr.absorb_u64(b"num_vars", rel.num_vars as u64);
    tr.absorb_u64(b"beta_in", rel.beta_l2);
    tr.absorb_u64(b"num_rows", rel.rows.len() as u64);
    tr.absorb_u64(b"num_ct_rows", rel.ct_rows.len() as u64);
    tr.absorb_u64(b"ell_norm_6", layout.ell_norm_6 as u64);
    tr.absorb_u64(b"r_term", params.r_term as u64);
    tr.absorb_u64(b"kappa_term", params.kappa_term as u64);
    tr.absorb_u64(b"kappa_mu", params.kappa_mu as u64);
    tr.absorb_u64(b"aux_digit_log_base", params.aux_digit_log_base as u64);
    tr.absorb_u64(b"aux_digits", params.aux_digits as u64);
    tr.absorb_u64(b"mu_digit_log_base", params.mu_digit_log_base as u64);
    tr.absorb_u64(b"mu_digits", params.mu_digits as u64);
    tr.absorb_u64(b"blind_bits_t", params.blind_bits_t as u64);
    tr.absorb_u64(b"blind_bits_mu", params.blind_bits_mu as u64);
    tr.absorb_u64(b"jl_gamma_num", params.jl_gamma_num);
    tr.absorb_u64(b"jl_gamma_den", params.jl_gamma_den);
    tr.absorb_u64(b"jl_max_tries", params.jl_max_tries as u64);
    tr.absorb_u64(b"rej1_alpha", params.rej1_alpha);
    tr.absorb_u64(b"rej1_gamma_num", params.rej1_gamma_num);
    tr.absorb_u64(b"rej1_gamma_den", params.rej1_gamma_den);
    tr.absorb_u64(b"rej1_max_tries", params.rej1_max_tries as u64);
    tr.absorb_bytes(b"seed_a_term_256", &params.seed_a_term_256);
    tr.absorb_bytes(b"seed_e_term_256", &params.seed_e_term_256);
    tr.absorb_bytes(b"seed_d_term_256", &params.seed_d_term_256);
    tr.absorb_bytes(b"seed_e_d_term_256", &params.seed_e_d_term_256);
}

/// Absorb the multi-hop terminal context (mode tag, hop index, hop count) when present.
fn absorb_zk_terminal_ctx(tr: &mut Transcript, params: &ZkTerminalParams) {
    if let Some(ctx) = params.ctx {
        tr.absorb_bytes(b"zk-term-mode", b"zkdrk-zk-term-mode-v1");
        tr.absorb_u64(b"terminal_mode_tag", ctx.mode.tag());
        tr.absorb_u64(b"hop_index", ctx.hop_index as u64);
        tr.absorb_u64(b"total_hops", ctx.total_hops as u64);
    }
}

fn absorb_zk_t_term_slices(tr: &mut Transcript, t0: &[Rq], t1: &[Rq], t2: &[Rq]) {
    let mut flat = Vec::with_capacity(t0.len() + t1.len() + t2.len());
    flat.extend_from_slice(t0);
    flat.extend_from_slice(t1);
    flat.extend_from_slice(t2);
    absorb_rq_slice(tr, b"zk-term-t", &flat);
}

fn absorb_i64_poly_slice(tr: &mut Transcript, label: &[u8], polys: &[[i64; D]]) {
    let mut buf = Vec::with_capacity(polys.len() * D * 8);
    for poly in polys {
        for &c in poly {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}

/// Squeeze the Step 7b-1 wire challenge triple `c = [c_0, c_1, c_2] in C_acc^3` from a single
/// `SHAKE256` XOF stream (1 programmed ROM point `q_{7b,1}^*`), then advance `tr` past `c`.
fn squeeze_zk_term_c(tr: &mut Transcript) -> [Challenge; ZK_TERM_CHUNKS] {
    tr.absorb_bytes(b"zk-term-c", b"draw");
    let mut xof = tr.clone_xof();
    let c: [Challenge; ZK_TERM_CHUNKS] =
        std::array::from_fn(|_| Challenge::sample_lane_from_xof(&mut xof));
    for ci in &c {
        tr.absorb_raw(&ci.to_transcript_bytes());
    }
    c
}

/// Squeeze the Step 7b-2 wire challenge `d^{term} in C_acc` from a single `SHAKE256` XOF stream
/// (2nd programmed ROM point `q_{7b,2}^*`), then advance `tr` past `d^{term}`.
fn squeeze_zk_term_d(tr: &mut Transcript) -> Challenge {
    tr.absorb_bytes(b"zk-term-d", b"draw");
    let mut xof = tr.clone_xof();
    let d = Challenge::sample_lane_from_xof(&mut xof);
    tr.absorb_raw(&d.to_transcript_bytes());
    d
}

/// Build the 3 Level-7 constant-term lift vectors split into `(lifts_y6, lifts_aux)` identically
/// on prover and verifier, lifting the 512 JL equations together with all `rel.ct_rows`,
/// `b_7`-Schnorr `ct_rows`, `SC_norm^(6)` + `Y_6`-Schnorr `ct_rows`, and `g_lift^{(7,0..2)}`.
#[allow(clippy::too_many_arguments)]
fn build_zk_terminal_lifts(
    rel: &LinearRelation,
    params: &ZkTerminalParams,
    layout: &ZkTerminalLayout,
    jl_seeds: &[[u8; 32]; JL_MAPS],
    p_jl: &[i64; JL_ZK_ROWS],
    b7_ct_rows: &[CtRow; 8],
    y6_norm_ct_rows: &[CtRow; 8],
    omegas: &[[[F; JL_ROWS]; JL_MAPS]; JL_LIFTS],
    ct_weights: &[Vec<F>; JL_LIFTS],
    threads: usize,
) -> ([Vec<Rq>; JL_LIFTS], [Vec<Rq>; JL_LIFTS], f64, f64) {
    let n_in = rel.num_vars;
    let aux_len = layout.aux_len;
    let rel_ct_len = rel.ct_rows.len();

    let t_map = Instant::now();
    let mut lifts_y6 = jl::aggregate_two_maps_three_lifts_with_threads(
        jl_seeds,
        [jl::JL_ZK_NONCE; JL_MAPS],
        omegas,
        n_in,
        threads,
    );
    let jl_map_s = t_map.elapsed().as_secs_f64();
    let t_ct = Instant::now();
    let mut lifts_aux: [Vec<Rq>; JL_LIFTS] = std::array::from_fn(|_| vec![Rq::zero(); aux_len]);

    let mut p_jl_maps = [[0i64; JL_ROWS]; JL_MAPS];
    p_jl_maps[0].copy_from_slice(&p_jl[..JL_ROWS]);
    p_jl_maps[1].copy_from_slice(&p_jl[JL_ROWS..]);

    let base_f = F::from_u64(1u64 << params.aux_digit_log_base);
    let mut pow_f = Vec::with_capacity(params.aux_digits);
    let mut cur = F::ONE;
    for _ in 0..params.aux_digits {
        pow_f.push(cur);
        cur = cur.mul(base_f);
    }

    // 1. Incoming rel.ct_rows (Level-6 b_6-Schnorr, operating on Y_6).
    let rel_w: [&[F]; JL_LIFTS] = [
        &ct_weights[0][..rel_ct_len],
        &ct_weights[1][..rel_ct_len],
        &ct_weights[2][..rel_ct_len],
    ];
    rel::accumulate_ct_rows_into_lifts_with_threads(&rel.ct_rows, &rel_w, &mut lifts_y6, threads);

    // 2. Level-7 b_7-Schnorr ct_rows (operating on b_hat and sign_mask_hat inside aux).
    let b7_w: [&[F]; JL_LIFTS] = [
        &ct_weights[0][rel_ct_len..rel_ct_len + 8],
        &ct_weights[1][rel_ct_len..rel_ct_len + 8],
        &ct_weights[2][rel_ct_len..rel_ct_len + 8],
    ];
    rel::accumulate_ct_rows_into_lifts_with_threads(b7_ct_rows, &b7_w, &mut lifts_aux, threads);

    // 3. Level-7 SC_norm^(6) + Y_6-Schnorr ct_rows (MLE on Y_6, gadget on m_norm_hat inside aux).
    let y6_norm_w: [&[F]; JL_LIFTS] = [
        &ct_weights[0][rel_ct_len + 8..rel_ct_len + 16],
        &ct_weights[1][rel_ct_len + 8..rel_ct_len + 16],
        &ct_weights[2][rel_ct_len + 8..rel_ct_len + 16],
    ];
    rel::accumulate_ct_rows_split_into_lifts_with_threads(
        y6_norm_ct_rows,
        &y6_norm_w,
        &mut lifts_y6,
        &mut lifts_aux,
        n_in,
        threads,
    );

    for k in 0..JL_LIFTS {
        // 4. JL mask lift term <Omega_k, G(y_jl_hat)>.
        let omega_rq = jl::jl_mask_lift_weights(&omegas[k]);
        for u in 0..JL_ZK_RINGS {
            for d in 0..params.aux_digits {
                let idx = layout.y_jl_off + u * params.aux_digits + d;
                lifts_aux[k][idx] = lifts_aux[k][idx].add(&rel::scale_rq(&omega_rq[u], pow_f[d]));
            }
        }

        // 5. JL sign term -<omega_k, p_JL^{(7)}> * G(b_hat).
        let sign_scalar_neg = jl::lift_expected_ct(&omegas[k], &p_jl_maps).neg();
        for d in 0..params.aux_digits {
            let idx = layout.b_hat_off + d;
            lifts_aux[k][idx].0[0] = lifts_aux[k][idx].0[0].add(sign_scalar_neg.mul(pow_f[d]));
        }

        // 6. Lift mask term +G(g_lift_hat^{(7,k)}).
        for d in 0..params.aux_digits {
            let idx = layout.g_lift_off + k * params.aux_digits + d;
            lifts_aux[k][idx].0[0] = lifts_aux[k][idx].0[0].add(pow_f[d]);
        }
    }

    (lifts_y6, lifts_aux, jl_map_s, t_ct.elapsed().as_secs_f64())
}

/// Aggregate all incoming `rel.rows` and the 3 Level-7 lifts into 3 chunks `phi_chunks[0..3]` of
/// width `m_term` over `Y_tilde = [aux || Y_6 || pad]` and target `b_agg_term`.
#[allow(clippy::too_many_arguments)]
fn aggregate_zk_terminal_phi(
    rel: &LinearRelation,
    layout: &ZkTerminalLayout,
    lifts_y6: &[Vec<Rq>; JL_LIFTS],
    lifts_aux: &[Vec<Rq>; JL_LIFTS],
    b_lifts: &[Rq; JL_LIFTS],
    alpha: &[Rq],
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> ([Vec<Rq>; ZK_TERM_CHUNKS], Rq) {
    let (phi_y6_vec, b_agg_term) =
        rel.aggregate_with_lifts_with_cache(lifts_y6, b_lifts, alpha, 1, rel.num_vars, cache, threads);
    let phi_y6 = &phi_y6_vec[0];

    let lift_alphas_ntt: [RqNtt; JL_LIFTS] =
        std::array::from_fn(|k| RqNtt::forward(&alpha[rel.rows.len() + k]));
    let mut phi_aux = vec![Rq::zero(); layout.aux_len];
    for col in 0..layout.aux_len {
        let mut acc = RqNttAcc::new();
        for k in 0..JL_LIFTS {
            acc.mac(&lift_alphas_ntt[k], &RqNtt::forward(&lifts_aux[k][col]));
        }
        phi_aux[col] = acc.finish_rq();
    }

    let m = layout.m_term;
    let mut phi_chunks: [Vec<Rq>; ZK_TERM_CHUNKS] = std::array::from_fn(|_| vec![Rq::zero(); m]);
    for (idx, val) in phi_aux.into_iter().enumerate() {
        phi_chunks[idx / m][idx % m] = val;
    }
    for (off, &val) in phi_y6.iter().enumerate() {
        let idx = layout.y6_off + off;
        phi_chunks[idx / m][idx % m] = val;
    }
    (phi_chunks, b_agg_term)
}

/// Build the public Step 7b-2 linear vector `psi_mu(c) in R_q^{8 * mu_digits}` satisfying
/// `<psi_mu(c), mu_hat> == (c_0^2 - c_2^2) mu_00 + (c_1^2 - c_2^2) mu_11 + sum_{i<j} c_i c_j mu_{ij} + sum_i c_i nu_i`.
fn build_zk_term_psi_mu(
    c: &[Challenge; ZK_TERM_CHUNKS],
    mu_log_base: u32,
    mu_digits: usize,
) -> Vec<Rq> {
    let c_rq: [Rq; ZK_TERM_CHUNKS] = std::array::from_fn(|i| c[i].to_rq());
    let c_ntt: [RqNtt; ZK_TERM_CHUNKS] = std::array::from_fn(|i| RqNtt::forward(&c_rq[i]));
    let c0_sq = c_ntt[0].mul(&c_ntt[0]).inverse();
    let c1_sq = c_ntt[1].mul(&c_ntt[1]).inverse();
    let c2_sq = c_ntt[2].mul(&c_ntt[2]).inverse();
    let weights: [Rq; ZK_TERM_MU_RINGS] = [
        c0_sq.sub(&c2_sq),
        c1_sq.sub(&c2_sq),
        c_ntt[0].mul(&c_ntt[1]).inverse(),
        c_ntt[0].mul(&c_ntt[2]).inverse(),
        c_ntt[1].mul(&c_ntt[2]).inverse(),
        c_rq[0],
        c_rq[1],
        c_rq[2],
    ];
    let base_f = F::from_u64(1u64 << mu_log_base);
    let mut pows = Vec::with_capacity(mu_digits);
    let mut cur = F::ONE;
    for _ in 0..mu_digits {
        pows.push(cur);
        cur = cur.mul(base_f);
    }
    let mut psi = Vec::with_capacity(ZK_TERM_MU_RINGS * mu_digits);
    for w in &weights {
        for &p in &pows {
            psi.push(rel::scale_rq(w, p));
        }
    }
    psi
}

/// Compute the public Step 7b-2 mask-linearization target
/// `u_rhs(c) = sum_i c_i g1_tilde[i] + sum_{0<=i<=j<=2} c_i c_j h_tilde_{ij} - sum_i c_i <phi_i, z_s>`,
/// which equals `<psi_mu(c), mu_hat>` identically on an honest transcript.
fn compute_zk_term_u_rhs(
    c: &[Challenge; ZK_TERM_CHUNKS],
    phi_ntt: &[Vec<RqNtt>; ZK_TERM_CHUNKS],
    z_s_ntt: &[RqNtt],
    h_all: &[Rq; 6],
    g1_tilde: &[Rq; ZK_TERM_CHUNKS],
) -> Rq {
    let c_rq: [Rq; ZK_TERM_CHUNKS] = std::array::from_fn(|i| c[i].to_rq());
    let c_ntt: [RqNtt; ZK_TERM_CHUNKS] = std::array::from_fn(|i| RqNtt::forward(&c_rq[i]));

    let mut phi_z_sum = [F::ZERO; D];
    for i in 0..ZK_TERM_CHUNKS {
        let inner = inner_ntt(&phi_ntt[i], z_s_ntt);
        c[i].mac_rq_into(&inner, &mut phi_z_sum);
    }

    let mut g1_sum = [F::ZERO; D];
    for i in 0..ZK_TERM_CHUNKS {
        c[i].mac_rq_into(&g1_tilde[i], &mut g1_sum);
    }

    let mut h_acc = RqNttAcc::new();
    h_acc.mac(&c_ntt[0].mul(&c_ntt[0]), &RqNtt::forward(&h_all[0]));
    h_acc.mac(&c_ntt[1].mul(&c_ntt[1]), &RqNtt::forward(&h_all[1]));
    h_acc.mac(&c_ntt[2].mul(&c_ntt[2]), &RqNtt::forward(&h_all[2]));
    h_acc.mac(&c_ntt[0].mul(&c_ntt[1]), &RqNtt::forward(&h_all[3]));
    h_acc.mac(&c_ntt[0].mul(&c_ntt[2]), &RqNtt::forward(&h_all[4]));
    h_acc.mac(&c_ntt[1].mul(&c_ntt[2]), &RqNtt::forward(&h_all[5]));
    let h_sum = h_acc.finish_rq();

    Rq(g1_sum).add(&h_sum).sub(&Rq(phi_z_sum))
}

/// Compute `(<z, v>, ||v||_2^2, caps_ok)` for a candidate `Rej_1` vector `z = y + v` against
/// `(b_z, b_inf)` without secret-dependent early exits.
fn eval_rej1_vec_stats(z: &[[i64; D]], v: &[[i64; D]], b_z: u64, b_inf: u64) -> (i128, u128, bool) {
    debug_assert_eq!(z.len(), v.len());
    let b_z_sq = (b_z as u128) * (b_z as u128);
    let b_inf_128 = b_inf as u128;
    let mut inner_zv = 0i128;
    let mut norm_v_sq = 0u128;
    let mut norm_z_sq = 0u128;
    let mut caps_ok = true;
    for (zp, vp) in z.iter().zip(v.iter()) {
        for k in 0..D {
            let zk = zp[k] as i128;
            let vk = vp[k] as i128;
            inner_zv = inner_zv.saturating_add(zk.saturating_mul(vk));
            let av = vk.unsigned_abs();
            norm_v_sq = norm_v_sq.saturating_add(av.saturating_mul(av));
            let az = zk.unsigned_abs();
            caps_ok &= az <= b_inf_128;
            match norm_z_sq.checked_add(az.saturating_mul(az)) {
                Some(next) => {
                    norm_z_sq = next;
                    caps_ok &= next <= b_z_sq;
                }
                None => {
                    norm_z_sq = u128::MAX;
                    caps_ok = false;
                }
            }
        }
    }
    (inner_zv, norm_v_sq, caps_ok)
}

/// Run an i.i.d. rejection-sampling trial function up to `max_tries` times, parallelizing across
/// `threads` workers in deterministic waves while preserving the exact sequential geometric
/// stopping distribution (`first accepted index in each wave`) and exact thread-count invariance.
///
/// Draws a single 64-byte (512-bit) seed from `rng` and derives each attempt's independent
/// `Shake256Rng` stream from `(domain, loop_seed, attempt_idx)`, so both the accepted result and
/// the parent `rng` position are identical for every `threads >= 1`.
fn run_rej1_loop<T, R, F>(
    max_tries: usize,
    threads: usize,
    domain: &[u8],
    rng: &mut R,
    trial_fn: F,
) -> Option<(T, usize)>
where
    T: Send,
    R: ZkRng,
    F: Fn(&mut zk::Shake256Rng) -> Option<T> + Sync,
{
    struct LoopSeedGuard([u8; zk::SECRET_SEED_BYTES]);
    impl Drop for LoopSeedGuard {
        fn drop(&mut self) {
            zk::zeroize_bytes(&mut self.0);
        }
    }

    let mut loop_seed = LoopSeedGuard([0u8; zk::SECRET_SEED_BYTES]);
    rng.fill_bytes(&mut loop_seed.0);
    let make_attempt_rng = |attempt_idx: usize| -> zk::Shake256Rng {
        zk::Shake256Rng::from_seed_with_counter(domain, &loop_seed.0, attempt_idx as u64)
    };

    let workers = threads.max(1);
    if workers <= 1 {
        for attempt in 0..max_tries {
            let mut local_rng = make_attempt_rng(attempt);
            if let Some(res) = trial_fn(&mut local_rng) {
                return Some((res, attempt + 1));
            }
        }
        return None;
    }

    let mut completed = 0usize;
    let trial_ref = &trial_fn;
    let make_ref = &make_attempt_rng;
    while completed < max_tries {
        let batch = workers.min(max_tries - completed);
        let base = completed;
        let results: Vec<Option<T>> = crate::pool::par_map(workers, batch, |k| {
            let mut local_rng = make_ref(base + k);
            trial_ref(&mut local_rng)
        });
        for (k, item) in results.into_iter().enumerate() {
            if let Some(res) = item {
                return Some((res, completed + k + 1));
            }
        }
        completed += batch;
    }
    None
}

/// Core fallible prover for the amortized `r_term = 3` LaBRADOR-Schnorr ZK terminal (Level 7).
#[allow(clippy::too_many_arguments)]
fn try_prove_terminal_zk_inner<R: ZkRng>(
    rel: &LinearRelation,
    y6: &[[i32; D]],
    params: &ZkTerminalParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
    binding: RelationBinding,
) -> Option<ZkTerminalProverOutput> {
    assert!(params.is_valid(), "invalid ZkTerminalParams");
    assert_eq!(y6.len(), rel.num_vars, "y6 length must match rel.num_vars");

    let total_t0 = Instant::now();
    let mut blind_sample_s = 0.0f64;

    let layout = params.checked_layout(rel.num_vars)?;
    let bounds = params.checked_bounds(rel.num_vars, rel.beta_l2)?;
    let jl_params = BimodalJlParams::try_new(rel.beta_l2, params.jl_gamma_num, params.jl_gamma_den)?
        .with_max_tries(params.jl_max_tries);

    let threads = threads.max(1);
    let m = layout.m_term;
    let m_bt = layout.m_bt;
    let aux_log_base = params.aux_digit_log_base;
    let aux_digits = params.aux_digits;

    absorb_zk_terminal_header(tr, rel, params, &layout, binding);
    absorb_zk_terminal_ctx(tr, params);

    // Phase 7a-1: Sample fixed auxiliary masks (g_lift, m_norm_6), commit fixed chunks t_1, t_2,
    // and precompute the fixed suffix of chunk s_0 outside [0..jl_aux_len).
    let t_prep = Instant::now();
    let y6_ntt = forward_i32_slice_par(y6, threads);

    let g_lift: [Rq; JL_LIFTS] = std::array::from_fn(|_| sample_zero_ct_rq(rng));
    let mut g_lift_hat = Vec::with_capacity(layout.g_lift_hat_len);
    for g in &g_lift {
        g_lift_hat.extend_from_slice(&decomp::dig_balanced(g, aux_log_base, aux_digits));
    }

    let norm_opening_6 = ZkNormMaskOpening::sample_uniform(rng, layout.ell_norm_6);
    let m_norm_packed = rel::pack_fq4_scalars(&norm_opening_6.to_scalars());
    debug_assert_eq!(m_norm_packed.len(), layout.m_norm_rings);
    let mut m_norm_hat = Vec::with_capacity(layout.m_norm_hat_len);
    for ring in &m_norm_packed {
        m_norm_hat.extend_from_slice(&decomp::dig_balanced(ring, aux_log_base, aux_digits));
    }

    let mut s_chunks: [Vec<[i32; D]>; ZK_TERM_CHUNKS] =
        std::array::from_fn(|_| vec![[0i32; D]; m]);
    let mut s_ntt: [Vec<RqNtt>; ZK_TERM_CHUNKS] =
        std::array::from_fn(|_| vec![RqNtt::zero(); m]);

    for (off, p) in g_lift_hat.iter().enumerate() {
        let idx = layout.g_lift_off + off;
        s_chunks[idx / m][idx % m] = p.map(|v| v as i32);
        s_ntt[idx / m][idx % m] = RqNtt::forward_i16(p);
    }
    for (off, p) in m_norm_hat.iter().enumerate() {
        let idx = layout.m_norm_off + off;
        s_chunks[idx / m][idx % m] = p.map(|v| v as i32);
        s_ntt[idx / m][idx % m] = RqNtt::forward_i16(p);
    }
    for (off, (&p, &pn)) in y6.iter().zip(y6_ntt.iter()).enumerate() {
        let idx = layout.y6_off + off;
        s_chunks[idx / m][idx % m] = p;
        s_ntt[idx / m][idx % m] = pn;
    }

    // Expand [A_term | E_term] once in NTT domain (reused for t_{0..2}, Rej_0 retries, and Step 7b-1).
    let a_term_ntt =
        expand_prg_matrix_256_ntt_par(&params.seed_a_term_256, params.kappa_term, 0, m, threads);
    let e_term_ntt =
        expand_prg_matrix_256_ntt_par(&params.seed_e_term_256, params.kappa_term, 0, m_bt, threads);
    let prep_expand_s = t_prep.elapsed().as_secs_f64();

    let t_tf = Instant::now();
    let tb = Instant::now();
    let r_t1 = zk::sample_crt_blinding_i32(rng, params.blind_bits_t, m_bt);
    let r_t2 = zk::sample_crt_blinding_i32(rng, params.blind_bits_t, m_bt);
    blind_sample_s += tb.elapsed().as_secs_f64();
    let r_t1_ntt = forward_i32_slice_par(&r_t1, threads);
    let r_t2_ntt = forward_i32_slice_par(&r_t2, threads);

    let (t1, t2, t0_fixed) = if threads <= 1 || params.kappa_term == 0 {
        let t1 = matvec2_ntt(
            &a_term_ntt,
            m,
            &e_term_ntt,
            m_bt,
            params.kappa_term,
            &s_ntt[1],
            &r_t1_ntt,
        );
        let t2 = matvec2_ntt(
            &a_term_ntt,
            m,
            &e_term_ntt,
            m_bt,
            params.kappa_term,
            &s_ntt[2],
            &r_t2_ntt,
        );
        let mut t0_fixed = Vec::with_capacity(params.kappa_term);
        for row in 0..params.kappa_term {
            let mut acc = RqNttAcc::new();
            let a_row = &a_term_ntt[row * m..(row + 1) * m];
            for col in layout.jl_aux_len..m {
                acc.mac(&a_row[col], &s_ntt[0][col]);
            }
            t0_fixed.push(acc.finish_rq());
        }
        (t1, t2, t0_fixed)
    } else {
        let kappa = params.kappa_term;
        let total = 3 * kappa;
        let mut flat = vec![Rq::zero(); total];
        let workers = threads.min(total);
        let chunk = crate::pool::split_len(total, workers);
        let a_ref = &a_term_ntt;
        let e_ref = &e_term_ntt;
        let s0_ref = &s_ntt[0];
        let s1_ref = &s_ntt[1];
        let s2_ref = &s_ntt[2];
        let rt1_ref = &r_t1_ntt;
        let rt2_ref = &r_t2_ntt;
        let jl_aux_len = layout.jl_aux_len;
        crate::pool::par_chunks_mut(workers, &mut flat, chunk, |w, dst| {
            let lo = w * chunk;
            for (off, slot) in dst.iter_mut().enumerate() {
                let task = lo + off;
                let kind = task / kappa;
                let row = task % kappa;
                let a_row = &a_ref[row * m..(row + 1) * m];
                let mut acc = RqNttAcc::new();
                match kind {
                    0 => {
                        for (a, x) in a_row.iter().zip(s1_ref.iter()) {
                            acc.mac(a, x);
                        }
                        let e_row = &e_ref[row * m_bt..(row + 1) * m_bt];
                        for (e, r) in e_row.iter().zip(rt1_ref.iter()) {
                            acc.mac(e, r);
                        }
                    }
                    1 => {
                        for (a, x) in a_row.iter().zip(s2_ref.iter()) {
                            acc.mac(a, x);
                        }
                        let e_row = &e_ref[row * m_bt..(row + 1) * m_bt];
                        for (e, r) in e_row.iter().zip(rt2_ref.iter()) {
                            acc.mac(e, r);
                        }
                    }
                    _ => {
                        for col in jl_aux_len..m {
                            acc.mac(&a_row[col], &s0_ref[col]);
                        }
                    }
                }
                *slot = acc.finish_rq();
            }
        });
        let t1 = flat[0..kappa].to_vec();
        let t2 = flat[kappa..2 * kappa].to_vec();
        let t0_fixed = flat[2 * kappa..3 * kappa].to_vec();
        (t1, t2, t0_fixed)
    };
    let t_fixed_s = t_tf.elapsed().as_secs_f64();

    // Phase 7a-2: Bimodal Rej_0 JL BEFORE SC_norm^(6), retrying only t_0^{term}.
    struct TermJlTrial {
        t0: Vec<Rq>,
        y_hat: Vec<[i16; D]>,
        b_hat: Vec<[i16; D]>,
        sign_mask: QuadSchnorrMask4,
        sign_mask_hat: Vec<[i16; D]>,
        r_t0: Vec<[i32; D]>,
    }

    let jl_out = jl::prove_bimodal_jl_512_i32_with_threads(
        y6,
        &jl_params,
        tr,
        rng,
        threads,
        |y_mask, sign, trial_tr, trial_rng| {
            let (y_hat, b_hat) =
                jl::decompose_jl_mask_and_sign(y_mask, sign, aux_log_base, aux_digits);
            let sign_mask = QuadSchnorrMask4::sample_uniform(trial_rng);
            let sign_mask_rq = rel::pack_fq4_scalars(&sign_mask.to_scalars());
            let sign_mask_hat = decomp::dig_balanced(&sign_mask_rq[0], aux_log_base, aux_digits);
            let tb = Instant::now();
            let r_t0 = zk::sample_crt_blinding_i32(trial_rng, params.blind_bits_t, m_bt);
            blind_sample_s += tb.elapsed().as_secs_f64();

            let mut jl_ntt = Vec::with_capacity(layout.jl_aux_len);
            for p in &y_hat {
                jl_ntt.push(RqNtt::forward_i16(p));
            }
            for p in &b_hat {
                jl_ntt.push(RqNtt::forward_i16(p));
            }
            for p in &sign_mask_hat {
                jl_ntt.push(RqNtt::forward_i16(p));
            }
            let r_t0_ntt: Vec<RqNtt> = r_t0
                .iter()
                .map(|p| RqNtt::forward(&rel::i32_poly_to_rq(p)))
                .collect();

            let mut t0_try = Vec::with_capacity(params.kappa_term);
            for row in 0..params.kappa_term {
                let mut acc = RqNttAcc::new();
                let a_head = &a_term_ntt[row * m..row * m + layout.jl_aux_len];
                for (a, x) in a_head.iter().zip(jl_ntt.iter()) {
                    acc.mac(a, x);
                }
                let e_row = &e_term_ntt[row * m_bt..(row + 1) * m_bt];
                for (e, r) in e_row.iter().zip(r_t0_ntt.iter()) {
                    acc.mac(e, r);
                }
                t0_try.push(t0_fixed[row].add(&acc.finish_rq()));
            }
            absorb_zk_t_term_slices(trial_tr, &t0_try, &t1, &t2);
            TermJlTrial {
                t0: t0_try,
                y_hat,
                b_hat,
                sign_mask,
                sign_mask_hat,
                r_t0,
            }
        },
    )?;

    // Place accepted (y_jl_hat || b_hat || sign_mask_hat) into s_0[0..jl_aux_len].
    let mut aux_ntt = Vec::with_capacity(layout.aux_len);
    for (off, p) in jl_out.commit.y_hat.iter().enumerate() {
        let idx = layout.y_jl_off + off;
        let pn = RqNtt::forward_i16(p);
        s_chunks[0][idx] = p.map(|v| v as i32);
        s_ntt[0][idx] = pn;
        aux_ntt.push(pn);
    }
    for (off, p) in jl_out.commit.b_hat.iter().enumerate() {
        let idx = layout.b_hat_off + off;
        let pn = RqNtt::forward_i16(p);
        s_chunks[0][idx] = p.map(|v| v as i32);
        s_ntt[0][idx] = pn;
        aux_ntt.push(pn);
    }
    for (off, p) in jl_out.commit.sign_mask_hat.iter().enumerate() {
        let idx = layout.sign_mask_off + off;
        let pn = RqNtt::forward_i16(p);
        s_chunks[0][idx] = p.map(|v| v as i32);
        s_ntt[0][idx] = pn;
        aux_ntt.push(pn);
    }
    for p in &g_lift_hat {
        aux_ntt.push(RqNtt::forward_i16(p));
    }
    for p in &m_norm_hat {
        aux_ntt.push(RqNtt::forward_i16(p));
    }
    debug_assert_eq!(aux_ntt.len(), layout.aux_len);

    let t_term = [jl_out.commit.t0, t1, t2];
    let r_t = [jl_out.commit.r_t0, r_t1, r_t2];

    // Phase 7a-3: Sign Schnorr_b^(7) (8 ct_rows) and SC_norm^(6) + Y_6-Schnorr (8 ct_rows).
    let t0 = Instant::now();
    let (sign_schnorr, chi_b) =
        sumcheck_ext::prove_sign_schnorr(jl_out.sign, &jl_out.commit.sign_mask, tr);
    let sign_claim =
        quad_schnorr_claim_from_proof(&sign_schnorr, Fq4::ONE, Fq4::ZERO, Fq4::ONE, chi_b);
    let b7_ct_rows = rel::sign_schnorr_ct_rows(
        layout.b_hat_off,
        &layout.sign_mask_spec(params),
        aux_log_base,
        aux_digits,
        &sign_claim,
    );
    let sign_schnorr_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let (norm_proof, norm_final, chi_y) = sumcheck_ext::prove_exact_norm_zk_i32_with_threads(
        y6,
        layout.ell_norm_6,
        rel.beta_l2,
        &norm_opening_6.cubic_mask,
        &norm_opening_6.y_schnorr_mask,
        tr,
        threads,
    );
    let (i_sq, w_pow, i_bool) =
        sumcheck_ext::eval_norm_selectors_fq4(rel.num_vars, layout.ell_norm_6, &norm_final.sigma);
    let norm_claim = ExactNormZkFinalClaim {
        sumcheck: ExactNormVerifierClaim {
            gamma: norm_final.gamma,
            rho: norm_final.rho,
            sigma: norm_final.sigma,
            e_final: norm_final.e_final,
            i_sq,
            w_pow,
            i_bool,
            a_coeff: norm_final.a_coeff,
            b_coeff: norm_final.b_coeff,
        },
        schnorr: quad_schnorr_claim_from_proof(
            &norm_proof.schnorr,
            norm_final.a_coeff,
            norm_final.b_coeff,
            norm_final.e_final,
            chi_y,
        ),
    };
    let y6_norm_ct_rows = rel::exact_norm_schnorr_ct_rows(
        rel.num_vars,
        &layout.temp_norm_mask_spec(params),
        &norm_claim,
    );
    let sc_norm_s = t0.elapsed().as_secs_f64();

    // Phase 7a-4: Three masked constant-term lifts + alpha aggregation into (phi_chunks, b_agg_term).
    let m_ct = rel.ct_rows.len() + 16;
    let omegas = squeeze_omegas(tr);
    let ct_weights = squeeze_ct_weights(tr, m_ct);
    let (lifts_y6, lifts_aux, jl_lifts_map_s, jl_lifts_ct_s) = build_zk_terminal_lifts(
        rel,
        params,
        &layout,
        &jl_out.jl_seeds,
        &jl_out.p_jl,
        &b7_ct_rows,
        &y6_norm_ct_rows,
        &omegas,
        &ct_weights,
        threads,
    );

    let t0 = Instant::now();
    let b_y6 = compute_three_b_lifts_par(&lifts_y6, &y6_ntt, threads);
    let b_aux = compute_three_b_lifts_par(&lifts_aux, &aux_ntt, threads);
    let b_lifts: [Rq; JL_LIFTS] = std::array::from_fn(|k| b_y6[k].add(&b_aux[k]));
    absorb_rq_slice(tr, b"zk-term-b-lifts", &b_lifts);
    let b_lifts_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let alpha = squeeze_rq_vec(tr, b"zk-term-alpha", rel.rows.len() + JL_LIFTS);
    let (phi_chunks, b_agg_term) = aggregate_zk_terminal_phi(
        rel,
        &layout,
        &lifts_y6,
        &lifts_aux,
        &b_lifts,
        &alpha,
        None,
        threads,
    );
    drop(lifts_y6);
    drop(lifts_aux);
    let agg_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let phi_ntt: [Vec<RqNtt>; ZK_TERM_CHUNKS] =
        std::array::from_fn(|i| forward_rq_slice_par(&phi_chunks[i], threads));

    // Phase 7a-5: Symmetric cross-terms h_{ij}, cross-term masks (mu, nu) with mu_22 = -mu_00 - mu_11,
    // and blinded commitment u_mu = D_term * mu_hat + E_{D,term} * r_mu.
    let (h_00, h_11, h_01, h_02, h_12) = if threads <= 1 {
        let h_00 = inner_ntt(&phi_ntt[0], &s_ntt[0]);
        let h_11 = inner_ntt(&phi_ntt[1], &s_ntt[1]);
        let h_01 = inner_ntt(&phi_ntt[0], &s_ntt[1]).add(&inner_ntt(&phi_ntt[1], &s_ntt[0]));
        let h_02 = inner_ntt(&phi_ntt[0], &s_ntt[2]).add(&inner_ntt(&phi_ntt[2], &s_ntt[0]));
        let h_12 = inner_ntt(&phi_ntt[1], &s_ntt[2]).add(&inner_ntt(&phi_ntt[2], &s_ntt[1]));
        (h_00, h_11, h_01, h_02, h_12)
    } else {
        let pairs = [(0usize, 0usize), (1, 1), (0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
        let phi_ref = &phi_ntt;
        let s_ref = &s_ntt;
        let prods: Vec<Rq> = crate::pool::par_map(threads.min(pairs.len()), pairs.len(), |idx| {
            let (pi, si) = pairs[idx];
            inner_ntt(&phi_ref[pi], &s_ref[si])
        });
        (
            prods[0],
            prods[1],
            prods[2].add(&prods[3]),
            prods[4].add(&prods[5]),
            prods[6].add(&prods[7]),
        )
    };

    let mu_rings: [Rq; ZK_TERM_MU_RINGS] = std::array::from_fn(|_| sample_rq_from_rng(rng));
    let mut mu_hat = Vec::with_capacity(layout.mu_hat_len);
    for r_elt in &mu_rings {
        mu_hat.extend_from_slice(&decomp::dig_balanced(
            r_elt,
            params.mu_digit_log_base,
            params.mu_digits,
        ));
    }
    let tb = Instant::now();
    let r_mu = zk::sample_crt_blinding_i16(rng, params.blind_bits_mu, layout.m_bmu);
    blind_sample_s += tb.elapsed().as_secs_f64();
    let mu_hat_ntt = forward_i16_slice_par(&mu_hat, threads);
    let r_mu_ntt = forward_i16_slice_par(&r_mu, threads);

    let d_term_ntt = expand_prg_matrix_256_ntt_par(
        &params.seed_d_term_256,
        params.kappa_mu,
        0,
        layout.mu_hat_len,
        threads,
    );
    let e_d_term_ntt = expand_prg_matrix_256_ntt_par(
        &params.seed_e_d_term_256,
        params.kappa_mu,
        0,
        layout.m_bmu,
        threads,
    );
    let u_mu = if threads <= 1 || params.kappa_mu <= 1 {
        matvec2_ntt(
            &d_term_ntt,
            layout.mu_hat_len,
            &e_d_term_ntt,
            layout.m_bmu,
            params.kappa_mu,
            &mu_hat_ntt,
            &r_mu_ntt,
        )
    } else {
        let mut out = vec![Rq::zero(); params.kappa_mu];
        let workers = threads.min(params.kappa_mu);
        let chunk = crate::pool::split_len(params.kappa_mu, workers);
        let d_ref = &d_term_ntt;
        let ed_ref = &e_d_term_ntt;
        let mh_ref = &mu_hat_ntt;
        let rm_ref = &r_mu_ntt;
        let mu_len = layout.mu_hat_len;
        let m_bmu = layout.m_bmu;
        crate::pool::par_chunks_mut(workers, &mut out, chunk, |w, dst| {
            let row_lo = w * chunk;
            for (off, slot) in dst.iter_mut().enumerate() {
                let row = row_lo + off;
                let mut acc = RqNttAcc::new();
                for (a, x) in d_ref[row * mu_len..(row + 1) * mu_len].iter().zip(mh_ref.iter()) {
                    acc.mac(a, x);
                }
                for (e, r) in ed_ref[row * m_bmu..(row + 1) * m_bmu].iter().zip(rm_ref.iter()) {
                    acc.mac(e, r);
                }
                *slot = acc.finish_rq();
            }
        });
        out
    };

    let h_wire: [Rq; ZK_TERM_H_WIRE] = [
        h_00.add(&mu_rings[0]),
        h_11.add(&mu_rings[1]),
        h_01.add(&mu_rings[2]),
        h_02.add(&mu_rings[3]),
        h_12.add(&mu_rings[4]),
    ];
    let h_22 = b_agg_term.sub(&h_wire[0]).sub(&h_wire[1]);
    let h_all: [Rq; 6] = [h_wire[0], h_wire[1], h_22, h_wire[2], h_wire[3], h_wire[4]];
    let nu: [Rq; ZK_TERM_CHUNKS] = [mu_rings[5], mu_rings[6], mu_rings[7]];
    let h_mu_s = t0.elapsed().as_secs_f64();

    // Phase 7b-1: First joint 2-vector Rej_1 loop for chunk response (z_s, z_{r,t}).
    let t_s1 = Instant::now();
    let gauss_s = zk::DiscreteGaussian::new_centered(bounds.sigma_s);
    let gauss_rt = zk::DiscreteGaussian::new_centered(bounds.sigma_rt);
    let base_tr_1 = tr.clone();

    struct Step1Accepted {
        tr_after: Transcript,
        w_t: Vec<Rq>,
        c: [Challenge; ZK_TERM_CHUNKS],
        g1_tilde: [Rq; ZK_TERM_CHUNKS],
        z_s: Vec<[i64; D]>,
        z_rt: Vec<[i64; D]>,
    }

    let s1_gauss_ns = std::sync::atomic::AtomicU64::new(0);
    let s1_ntt_ns = std::sync::atomic::AtomicU64::new(0);
    let s1_shift_ns = std::sync::atomic::AtomicU64::new(0);

    let rej1_s1_setup_s = t_s1.elapsed().as_secs_f64();
    let t_s1_loop = Instant::now();
    let (step1, rej1_step1_tries) = run_rej1_loop(
        params.rej1_max_tries,
        threads,
        b"zkdrk-zk-term-7b1",
        rng,
        |local_rng| {
            let tg = Instant::now();
            let mut y_s = vec![[0i64; D]; m];
            for poly in &mut y_s {
                gauss_s.sample_into(local_rng, poly);
            }
            let mut y_rt = vec![[0i64; D]; m_bt];
            for poly in &mut y_rt {
                gauss_rt.sample_into(local_rng, poly);
            }
            s1_gauss_ns.fetch_add(tg.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

            let tn = Instant::now();
            let y_s_ntt: Vec<RqNtt> = y_s.iter().map(RqNtt::forward_i64).collect();
            let y_rt_ntt: Vec<RqNtt> = y_rt.iter().map(RqNtt::forward_i64).collect();
            let w_t = matvec2_ntt(
                &a_term_ntt,
                m,
                &e_term_ntt,
                m_bt,
                params.kappa_term,
                &y_s_ntt,
                &y_rt_ntt,
            );
            let g1_tilde: [Rq; ZK_TERM_CHUNKS] =
                std::array::from_fn(|i| inner_ntt(&phi_ntt[i], &y_s_ntt).add(&nu[i]));
            s1_ntt_ns.fetch_add(tn.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

            let ts = Instant::now();
            let mut trial_tr = base_tr_1.clone();
            absorb_rq_slice(&mut trial_tr, b"zk-term-wt", &w_t);
            absorb_rq_slice(&mut trial_tr, b"zk-term-u-mu", &u_mu);
            absorb_rq_slice(&mut trial_tr, b"zk-term-h", &h_all);
            absorb_rq_slice(&mut trial_tr, b"zk-term-g1", &g1_tilde);
            let c = squeeze_zk_term_c(&mut trial_tr);

            let mut v_s = vec![[0i64; D]; m];
            for i in 0..ZK_TERM_CHUNKS {
                for (dst, src) in v_s.iter_mut().zip(s_chunks[i].iter()) {
                    mac_challenge_i32_into(&c[i], src, dst);
                }
            }
            let mut v_rt = vec![[0i64; D]; m_bt];
            for i in 0..ZK_TERM_CHUNKS {
                for (dst, src) in v_rt.iter_mut().zip(r_t[i].iter()) {
                    mac_challenge_i32_into(&c[i], src, dst);
                }
            }

            let mut z_s = y_s;
            for (zp, vp) in z_s.iter_mut().zip(v_s.iter()) {
                for k in 0..D {
                    zp[k] = zp[k].wrapping_add(vp[k]);
                }
            }
            let mut z_rt = y_rt;
            for (zp, vp) in z_rt.iter_mut().zip(v_rt.iter()) {
                for k in 0..D {
                    zp[k] = zp[k].wrapping_add(vp[k]);
                }
            }

            let (inner_s, norm_vs_sq, caps_s) =
                eval_rej1_vec_stats(&z_s, &v_s, bounds.b_z_s, bounds.b_inf_s);
            let (inner_rt, norm_vrt_sq, caps_rt) =
                eval_rej1_vec_stats(&z_rt, &v_rt, bounds.b_z_rt, bounds.b_inf_rt);
            let rej_ok = zk::rej1_accept_joint2(
                local_rng,
                inner_s,
                norm_vs_sq,
                bounds.sigma_s,
                inner_rt,
                norm_vrt_sq,
                bounds.sigma_rt,
                bounds.rej_bound,
            );
            s1_shift_ns.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if caps_s & caps_rt & rej_ok {
                Some(Step1Accepted {
                    tr_after: trial_tr,
                    w_t,
                    c,
                    g1_tilde,
                    z_s,
                    z_rt,
                })
            } else {
                None
            }
        },
    )?;
    let rej1_s1_wall_s = t_s1.elapsed().as_secs_f64();
    let rej1_s1_loop_s = t_s1_loop.elapsed().as_secs_f64();
    let w_div = (threads as f64) * 1e9;
    let rej1_s1_gauss_s = (s1_gauss_ns.load(std::sync::atomic::Ordering::Relaxed) as f64) / w_div;
    let rej1_s1_ntt_matvec_s = (s1_ntt_ns.load(std::sync::atomic::Ordering::Relaxed) as f64) / w_div;
    let rej1_s1_shift_rej_s = (s1_shift_ns.load(std::sync::atomic::Ordering::Relaxed) as f64) / w_div;

    *tr = step1.tr_after;
    let c = step1.c;
    let g1_tilde = step1.g1_tilde;
    let z_s = step1.z_s;
    let z_rt = step1.z_rt;
    let folded_mode = params.ctx.is_some_and(|c| c.mode == ZkTerminalMode::FoldedHeader);
    if !folded_mode {
        absorb_i64_poly_slice(tr, b"zk-term-z-s", &z_s);
        absorb_i64_poly_slice(tr, b"zk-term-z-rt", &z_rt);
    }

    // Phase 7b-2: Second joint 2-vector Rej_1 loop for mask response (z_mu, z_{r,mu}).
    let t_s2 = Instant::now();
    let psi_mu = build_zk_term_psi_mu(&c, params.mu_digit_log_base, params.mu_digits);
    let psi_mu_ntt: Vec<RqNtt> = psi_mu.iter().map(RqNtt::forward).collect();

    let gauss_mu = zk::DiscreteGaussian::new_centered(bounds.sigma_mu);
    let gauss_rmu = zk::DiscreteGaussian::new_centered(bounds.sigma_rmu);
    let base_tr_2 = tr.clone();

    struct Step2Accepted {
        tr_after: Transcript,
        w_mu: Vec<Rq>,
        v_mu: Rq,
        d_term: Challenge,
        z_mu: Vec<[i64; D]>,
        z_rmu: Vec<[i64; D]>,
    }

    let s2_gauss_ns = std::sync::atomic::AtomicU64::new(0);
    let s2_ntt_ns = std::sync::atomic::AtomicU64::new(0);
    let s2_shift_ns = std::sync::atomic::AtomicU64::new(0);

    let (step2, rej1_step2_tries) = run_rej1_loop(
        params.rej1_max_tries,
        threads,
        b"zkdrk-zk-term-7b2",
        rng,
        |local_rng| {
            let tg = Instant::now();
            let mut y_mu = vec![[0i64; D]; layout.mu_hat_len];
            for poly in &mut y_mu {
                gauss_mu.sample_into(local_rng, poly);
            }
            let mut y_rmu = vec![[0i64; D]; layout.m_bmu];
            for poly in &mut y_rmu {
                gauss_rmu.sample_into(local_rng, poly);
            }
            s2_gauss_ns.fetch_add(tg.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

            let tn = Instant::now();
            let y_mu_ntt: Vec<RqNtt> = y_mu.iter().map(RqNtt::forward_i64).collect();
            let y_rmu_ntt: Vec<RqNtt> = y_rmu.iter().map(RqNtt::forward_i64).collect();
            let w_mu = matvec2_ntt(
                &d_term_ntt,
                layout.mu_hat_len,
                &e_d_term_ntt,
                layout.m_bmu,
                params.kappa_mu,
                &y_mu_ntt,
                &y_rmu_ntt,
            );
            let v_mu = inner_ntt(&psi_mu_ntt, &y_mu_ntt);
            s2_ntt_ns.fetch_add(tn.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

            let ts = Instant::now();
            let mut trial_tr = base_tr_2.clone();
            absorb_rq_slice(&mut trial_tr, b"zk-term-w-mu", &w_mu);
            absorb_rq_slice(&mut trial_tr, b"zk-term-v-mu", &[v_mu]);
            let d_term = squeeze_zk_term_d(&mut trial_tr);

            let mut v_shift_mu = vec![[0i64; D]; layout.mu_hat_len];
            for (dst, src) in v_shift_mu.iter_mut().zip(mu_hat.iter()) {
                d_term.mac_signed_i16_into(src, dst);
            }
            let mut v_shift_rmu = vec![[0i64; D]; layout.m_bmu];
            for (dst, src) in v_shift_rmu.iter_mut().zip(r_mu.iter()) {
                d_term.mac_signed_i16_into(src, dst);
            }

            let mut z_mu = y_mu;
            for (zp, vp) in z_mu.iter_mut().zip(v_shift_mu.iter()) {
                for k in 0..D {
                    zp[k] = zp[k].wrapping_add(vp[k]);
                }
            }
            let mut z_rmu = y_rmu;
            for (zp, vp) in z_rmu.iter_mut().zip(v_shift_rmu.iter()) {
                for k in 0..D {
                    zp[k] = zp[k].wrapping_add(vp[k]);
                }
            }

            let (inner_mu, norm_vmu_sq, caps_mu) =
                eval_rej1_vec_stats(&z_mu, &v_shift_mu, bounds.b_z_mu, bounds.b_inf_mu);
            let (inner_rmu, norm_vrmu_sq, caps_rmu) =
                eval_rej1_vec_stats(&z_rmu, &v_shift_rmu, bounds.b_z_rmu, bounds.b_inf_rmu);
            let rej_ok = zk::rej1_accept_joint2(
                local_rng,
                inner_mu,
                norm_vmu_sq,
                bounds.sigma_mu,
                inner_rmu,
                norm_vrmu_sq,
                bounds.sigma_rmu,
                bounds.rej_bound,
            );
            s2_shift_ns.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if caps_mu & caps_rmu & rej_ok {
                Some(Step2Accepted {
                    tr_after: trial_tr,
                    w_mu,
                    v_mu,
                    d_term,
                    z_mu,
                    z_rmu,
                })
            } else {
                None
            }
        },
    )?;
    let rej1_s2_wall_s = t_s2.elapsed().as_secs_f64();
    let rej1_s2_gauss_s = (s2_gauss_ns.load(std::sync::atomic::Ordering::Relaxed) as f64) / w_div;
    let rej1_s2_ntt_matvec_s = (s2_ntt_ns.load(std::sync::atomic::Ordering::Relaxed) as f64) / w_div;
    let rej1_s2_shift_rej_s = (s2_shift_ns.load(std::sync::atomic::Ordering::Relaxed) as f64) / w_div;

    *tr = step2.tr_after;

    let timings = ZkTerminalProveTimings {
        prep_expand_s,
        t_fixed_s,
        blind_sample_s,
        jl_gauss_s: jl_out.timings.gauss_s,
        jl_commit_s: jl_out.timings.commit_s,
        jl_proj_s: jl_out.timings.proj_s,
        jl_total_s: jl_out.timings.total_s,
        sign_schnorr_s,
        sc_norm_s,
        jl_lifts_map_s,
        jl_lifts_ct_s,
        b_lifts_s,
        agg_s,
        h_mu_s,
        rej1_s1_wall_s,
        rej1_s1_setup_s,
        rej1_s1_loop_s,
        rej1_s1_gauss_s,
        rej1_s1_ntt_matvec_s,
        rej1_s1_shift_rej_s,
        rej1_s2_wall_s,
        rej1_s2_gauss_s,
        rej1_s2_ntt_matvec_s,
        rej1_s2_shift_rej_s,
        total_s: total_t0.elapsed().as_secs_f64(),
    };

    Some(ZkTerminalProverOutput {
        proof: ZkTerminalProof {
            t_term,
            p_jl: jl_out.p_jl,
            sign_schnorr,
            norm_proof,
            b_lifts,
            u_mu,
            h_wire,
            g1_tilde,
            c,
            z_s,
            z_rt,
            d_term: step2.d_term,
            z_mu: step2.z_mu,
            z_rmu: step2.z_rmu,
            folded: folded_mode.then_some(ZkFoldedFirstMessages {
                w_t: step1.w_t,
                w_mu: step2.w_mu,
                v_mu: step2.v_mu,
            }),
        },
        jl_tries: jl_out.tries,
        rej1_step1_tries,
        rej1_step2_tries,
        timings,
    })
}

/// Core verifier for the amortized `r_term = 3` LaBRADOR-Schnorr ZK terminal (Level 7).
///
/// Validates structure, canonicality, certified challenges, all four Banaszczyk `l2`/`linf` caps,
/// bimodal `Rej_0` JL caps, `Schnorr_b^(7)`, `SC_norm^(6)` + `Y_6`-Schnorr, lift constant terms,
/// and algebraic reconstructions `(h_22, w_t, w_mu, v_mu)` against wire challenges `(c, d_term)`.
#[allow(clippy::too_many_arguments)]
fn verify_terminal_zk_inner(
    rel: &LinearRelation,
    params: &ZkTerminalParams,
    proof: &ZkTerminalProof,
    tr: &mut Transcript,
    threads: usize,
    binding: RelationBinding,
    cache: Option<&PrgMatrixCache>,
    out_timings: Option<&mut ZkTerminalVerifyTimings>,
) -> bool {
    let total_t0 = Instant::now();
    if !params.is_valid() {
        return false;
    }
    let Some(layout) = params.checked_layout(rel.num_vars) else {
        return false;
    };
    let Some(bounds) = params.checked_bounds(rel.num_vars, rel.beta_l2) else {
        return false;
    };
    let Some(jl_params) =
        BimodalJlParams::try_new(rel.beta_l2, params.jl_gamma_num, params.jl_gamma_den)
    else {
        return false;
    };

    // 1. Structural, canonicality, certified-challenge, and Banaszczyk l2/linf norm cap checks.
    // A folded-header proof carries explicit first messages and either no responses (public
    // header) or all four responses (hand-off holder); its challenges are re-derived.
    let t_chk = Instant::now();
    let folded_mode = params.ctx.is_some_and(|c| c.mode == ZkTerminalMode::FoldedHeader);
    let has_z = !(proof.z_s.is_empty()
        && proof.z_rt.is_empty()
        && proof.z_mu.is_empty()
        && proof.z_rmu.is_empty());
    match (&proof.folded, folded_mode) {
        (Some(f), true) => {
            if f.w_t.len() != params.kappa_term
                || f.w_mu.len() != params.kappa_mu
                || !f.w_t.iter().all(is_canonical_rq)
                || !f.w_mu.iter().all(is_canonical_rq)
                || !is_canonical_rq(&f.v_mu)
            {
                return false;
            }
        }
        (None, false) => {
            if !has_z {
                return false;
            }
        }
        _ => return false,
    }
    if proof.t_term.iter().any(|ti| ti.len() != params.kappa_term)
        || proof.u_mu.len() != params.kappa_mu
        || proof.norm_proof.sumcheck.round_polys.len() != layout.ell_norm_6
    {
        return false;
    }
    if has_z
        && (proof.z_s.len() != layout.m_term
            || proof.z_rt.len() != layout.m_bt
            || proof.z_mu.len() != layout.mu_hat_len
            || proof.z_rmu.len() != layout.m_bmu)
    {
        return false;
    }
    if !proof.t_term.iter().all(|ti| ti.iter().all(is_canonical_rq))
        || !proof.b_lifts.iter().all(is_canonical_rq)
        || !proof.u_mu.iter().all(is_canonical_rq)
        || !proof.h_wire.iter().all(is_canonical_rq)
        || !proof.g1_tilde.iter().all(is_canonical_rq)
        || !proof.sign_schnorr.is_canonical()
        || !proof.norm_proof.schnorr.is_canonical()
    {
        return false;
    }
    if !folded_mode
        && (!proof.c.iter().all(Challenge::is_valid_certified) || !proof.d_term.is_valid_certified())
    {
        return false;
    }
    if has_z
        && (!check_terminal_z_norms(&proof.z_s, bounds.b_z_s, bounds.b_inf_s)
            || !check_terminal_z_norms(&proof.z_rt, bounds.b_z_rt, bounds.b_inf_rt)
            || !check_terminal_z_norms(&proof.z_mu, bounds.b_z_mu, bounds.b_inf_mu)
            || !check_terminal_z_norms(&proof.z_rmu, bounds.b_z_rmu, bounds.b_inf_rmu))
    {
        return false;
    }

    let threads = threads.max(1);

    // 2. Phase 7a transcript replay: header, t_{0..2}, Rej_0 JL caps, Schnorr_b^(7), SC_norm^(6).
    absorb_zk_terminal_header(tr, rel, params, &layout, binding);
    absorb_zk_terminal_ctx(tr, params);
    absorb_zk_t_term_slices(tr, &proof.t_term[0], &proof.t_term[1], &proof.t_term[2]);

    let Some(jl_seeds) = jl::verify_bimodal_jl_512(tr, &proof.p_jl, &jl_params) else {
        return false;
    };
    let Some(sign_claim) = sumcheck_ext::verify_sign_schnorr(&proof.sign_schnorr, tr) else {
        return false;
    };
    let b7_ct_rows = rel::sign_schnorr_ct_rows(
        layout.b_hat_off,
        &layout.sign_mask_spec(params),
        params.aux_digit_log_base,
        params.aux_digits,
        &sign_claim,
    );
    let checks_s = t_chk.elapsed().as_secs_f64();

    let t_sc = Instant::now();
    let Some(norm_claim) = sumcheck_ext::verify_exact_norm_zk(
        &proof.norm_proof,
        rel.num_vars,
        layout.ell_norm_6,
        rel.beta_l2,
        tr,
    ) else {
        return false;
    };
    let y6_norm_ct_rows = rel::exact_norm_schnorr_ct_rows(
        rel.num_vars,
        &layout.temp_norm_mask_spec(params),
        &norm_claim,
    );
    let sc_norm_s = t_sc.elapsed().as_secs_f64();

    // 3. Verify lift constant terms before absorbing b_lifts, then aggregate via alpha.
    let m_ct = rel.ct_rows.len() + 16;
    let omegas = squeeze_omegas(tr);
    let ct_weights = squeeze_ct_weights(tr, m_ct);
    let rel_ct_len = rel.ct_rows.len();
    for k in 0..JL_LIFTS {
        let mut expected_ct = F::ZERO;
        for (ct_row, &w) in rel.ct_rows.iter().zip(ct_weights[k][..rel_ct_len].iter()) {
            expected_ct = expected_ct.add(w.mul(ct_row.rhs));
        }
        for (ct_row, &w) in b7_ct_rows
            .iter()
            .zip(ct_weights[k][rel_ct_len..rel_ct_len + 8].iter())
        {
            expected_ct = expected_ct.add(w.mul(ct_row.rhs));
        }
        for (ct_row, &w) in y6_norm_ct_rows
            .iter()
            .zip(ct_weights[k][rel_ct_len + 8..rel_ct_len + 16].iter())
        {
            expected_ct = expected_ct.add(w.mul(ct_row.rhs));
        }
        if proof.b_lifts[k].0[0] != expected_ct {
            return false;
        }
    }
    absorb_rq_slice(tr, b"zk-term-b-lifts", &proof.b_lifts);

    let (lifts_y6, lifts_aux, jl_lifts_map_s, jl_lifts_ct_s) = build_zk_terminal_lifts(
        rel,
        params,
        &layout,
        &jl_seeds,
        &proof.p_jl,
        &b7_ct_rows,
        &y6_norm_ct_rows,
        &omegas,
        &ct_weights,
        threads,
    );
    let t_agg = Instant::now();
    let alpha = squeeze_rq_vec(tr, b"zk-term-alpha", rel.rows.len() + JL_LIFTS);
    let (phi_chunks, b_agg_term) = aggregate_zk_terminal_phi(
        rel,
        &layout,
        &lifts_y6,
        &lifts_aux,
        &proof.b_lifts,
        &alpha,
        cache,
        threads,
    );
    drop(lifts_y6);
    drop(lifts_aux);
    let agg_s = t_agg.elapsed().as_secs_f64();

    // 4. Phase 7b-1: Reconstruct h_22 and w_t, absorb (w_t, u_mu, h_all, g1_tilde), check c.
    let t_mt = Instant::now();
    let h_22 = b_agg_term.sub(&proof.h_wire[0]).sub(&proof.h_wire[1]);
    let h_all: [Rq; 6] = [
        proof.h_wire[0],
        proof.h_wire[1],
        h_22,
        proof.h_wire[2],
        proof.h_wire[3],
        proof.h_wire[4],
    ];

    if let (true, Some(f)) = (folded_mode, proof.folded.as_ref()) {
        // Folded header: explicit w_t before c, explicit (w_mu, v_mu) after c and before d_term,
        // no (z_s, z_rt) absorption, nothing after d_term.
        absorb_rq_slice(tr, b"zk-term-wt", &f.w_t);
        absorb_rq_slice(tr, b"zk-term-u-mu", &proof.u_mu);
        absorb_rq_slice(tr, b"zk-term-h", &h_all);
        absorb_rq_slice(tr, b"zk-term-g1", &proof.g1_tilde);
        let c = squeeze_zk_term_c(tr);
        absorb_rq_slice(tr, b"zk-term-w-mu", &f.w_mu);
        absorb_rq_slice(tr, b"zk-term-v-mu", &[f.v_mu]);
        let d_term = squeeze_zk_term_d(tr);
        let st = ZkFoldedTerminalStatement {
            params: params.clone(),
            beta_in: rel.beta_l2,
            layout,
            bounds,
            t_term: proof.t_term.clone(),
            u_mu: proof.u_mu.clone(),
            h_all,
            g1_tilde: proof.g1_tilde,
            first: f.clone(),
            c,
            d_term,
            phi: phi_chunks,
        };
        if has_z {
            let w = ZkMaskedTerminalWitness {
                z_s: proof.z_s.clone(),
                z_rt: proof.z_rt.clone(),
                z_mu: proof.z_mu.clone(),
                z_rmu: proof.z_rmu.clone(),
            };
            if !st.check_witness(&w, threads) {
                return false;
            }
        }
        if let Some(t) = out_timings {
            *t = ZkTerminalVerifyTimings {
                checks_s,
                sc_norm_s,
                jl_lifts_map_s,
                jl_lifts_ct_s,
                agg_s,
                matvec_t_s: 0.0,
                matvec_mu_s: 0.0,
                total_s: total_t0.elapsed().as_secs_f64(),
            };
        }
        emit_folded_terminal_statement(st);
        return true;
    }

    let z_s_ntt = forward_i64_slice_par(&proof.z_s, threads);
    let z_rt_ntt = forward_i64_slice_par(&proof.z_rt, threads);
    let lhs_t = prg_matvec2_256_ntt_par(
        &params.seed_a_term_256,
        &z_s_ntt,
        &params.seed_e_term_256,
        &z_rt_ntt,
        params.kappa_term,
        cache,
        threads,
    );
    let mut w_t = Vec::with_capacity(params.kappa_term);
    for a in 0..params.kappa_term {
        let mut ct = [F::ZERO; D];
        for i in 0..ZK_TERM_CHUNKS {
            proof.c[i].mac_rq_into(&proof.t_term[i][a], &mut ct);
        }
        w_t.push(lhs_t[a].sub(&Rq(ct)));
    }

    absorb_rq_slice(tr, b"zk-term-wt", &w_t);
    absorb_rq_slice(tr, b"zk-term-u-mu", &proof.u_mu);
    absorb_rq_slice(tr, b"zk-term-h", &h_all);
    absorb_rq_slice(tr, b"zk-term-g1", &proof.g1_tilde);
    let c_expected = squeeze_zk_term_c(tr);
    let matvec_t_s = t_mt.elapsed().as_secs_f64();
    if c_expected != proof.c {
        return false;
    }

    // 5. Phase 7b-2: Absorb (z_s, z_rt), compute u_rhs(c), reconstruct (w_mu, v_mu), absorb them, check d_term.
    let t_mmu = Instant::now();
    absorb_i64_poly_slice(tr, b"zk-term-z-s", &proof.z_s);
    absorb_i64_poly_slice(tr, b"zk-term-z-rt", &proof.z_rt);
    let phi_ntt: [Vec<RqNtt>; ZK_TERM_CHUNKS] =
        std::array::from_fn(|i| forward_rq_slice_par(&phi_chunks[i], threads));
    let u_rhs = compute_zk_term_u_rhs(&proof.c, &phi_ntt, &z_s_ntt, &h_all, &proof.g1_tilde);

    let psi_mu = build_zk_term_psi_mu(&proof.c, params.mu_digit_log_base, params.mu_digits);
    let psi_mu_ntt: Vec<RqNtt> = psi_mu.iter().map(RqNtt::forward).collect();

    let z_mu_ntt = forward_i64_slice_par(&proof.z_mu, threads);
    let z_rmu_ntt = forward_i64_slice_par(&proof.z_rmu, threads);
    let lhs_mu = prg_matvec2_256_ntt_par(
        &params.seed_d_term_256,
        &z_mu_ntt,
        &params.seed_e_d_term_256,
        &z_rmu_ntt,
        params.kappa_mu,
        cache,
        threads,
    );
    let mut w_mu = Vec::with_capacity(params.kappa_mu);
    for a in 0..params.kappa_mu {
        let mut du = [F::ZERO; D];
        proof.d_term.mac_rq_into(&proof.u_mu[a], &mut du);
        w_mu.push(lhs_mu[a].sub(&Rq(du)));
    }
    let psi_z_mu = inner_ntt(&psi_mu_ntt, &z_mu_ntt);
    let mut du_rhs = [F::ZERO; D];
    proof.d_term.mac_rq_into(&u_rhs, &mut du_rhs);
    let v_mu = psi_z_mu.sub(&Rq(du_rhs));

    absorb_rq_slice(tr, b"zk-term-w-mu", &w_mu);
    absorb_rq_slice(tr, b"zk-term-v-mu", &[v_mu]);
    let d_expected = squeeze_zk_term_d(tr);
    let matvec_mu_s = t_mmu.elapsed().as_secs_f64();
    if let Some(t) = out_timings {
        *t = ZkTerminalVerifyTimings {
            checks_s,
            sc_norm_s,
            jl_lifts_map_s,
            jl_lifts_ct_s,
            agg_s,
            matvec_t_s,
            matvec_mu_s,
            total_s: total_t0.elapsed().as_secs_f64(),
        };
    }
    d_expected == proof.d_term
}

/// Fallible amortized ZK terminal prover (`r_term = 3`, Level 7) with explicit thread count.
pub fn try_prove_terminal_zk_with_threads<R: ZkRng>(
    rel: &LinearRelation,
    y6: &[[i32; D]],
    params: &ZkTerminalParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
) -> Option<ZkTerminalProverOutput> {
    try_prove_terminal_zk_inner(
        rel,
        y6,
        params,
        tr,
        rng,
        threads,
        RelationBinding::FullRelation { level_idx: 7 },
    )
}

/// Amortized ZK terminal prover (`r_term = 3`, Level 7) with explicit thread count.
pub fn prove_terminal_zk_with_threads<R: ZkRng>(
    rel: &LinearRelation,
    y6: &[[i32; D]],
    params: &ZkTerminalParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
) -> ZkTerminalProverOutput {
    try_prove_terminal_zk_with_threads(rel, y6, params, tr, rng, threads)
        .expect("prove_terminal_zk aborted: Rej_0 JL or Rej_1 retry exhausted")
}

/// Amortized ZK terminal prover (`r_term = 3`, Level 7) with default thread count.
pub fn prove_terminal_zk<R: ZkRng>(
    rel: &LinearRelation,
    y6: &[[i32; D]],
    params: &ZkTerminalParams,
    tr: &mut Transcript,
    rng: &mut R,
) -> ZkTerminalProverOutput {
    prove_terminal_zk_with_threads(rel, y6, params, tr, rng, default_threads())
}

/// Amortized ZK terminal prover consuming a [`ZkTerminalHandoff`] from Level 6.
pub fn prove_terminal_zk_from_handoff_with_threads<R: ZkRng>(
    handoff: &ZkTerminalHandoff,
    params: &ZkTerminalParams,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
) -> ZkTerminalProverOutput {
    let binding = match handoff.token {
        Some(tok) => RelationBinding::PreAbsorbed(tok),
        None => RelationBinding::FullRelation { level_idx: 7 },
    };
    try_prove_terminal_zk_inner(&handoff.rel, &handoff.y6, params, tr, rng, threads, binding)
        .expect("prove_terminal_zk_from_handoff aborted: Rej_0 JL or Rej_1 retry exhausted")
}

/// Amortized ZK terminal verifier (`r_term = 3`, Level 7) with explicit thread count and optional
/// precomputed [`PrgMatrixCache`].
pub fn verify_terminal_zk_with_threads_and_cache(
    rel: &LinearRelation,
    params: &ZkTerminalParams,
    proof: &ZkTerminalProof,
    tr: &mut Transcript,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> bool {
    verify_terminal_zk_inner(
        rel,
        params,
        proof,
        tr,
        threads,
        RelationBinding::FullRelation { level_idx: 7 },
        cache,
        None,
    )
}

/// Amortized ZK terminal verifier (`r_term = 3`, Level 7) with explicit thread count.
pub fn verify_terminal_zk_with_threads(
    rel: &LinearRelation,
    params: &ZkTerminalParams,
    proof: &ZkTerminalProof,
    tr: &mut Transcript,
    threads: usize,
) -> bool {
    verify_terminal_zk_with_threads_and_cache(rel, params, proof, tr, None, threads)
}

/// Amortized ZK terminal verifier consuming a [`ZkTerminalVerifierHandoff`] from Level 6.
pub fn verify_terminal_zk_from_handoff_with_threads_and_cache(
    handoff: &ZkTerminalVerifierHandoff,
    params: &ZkTerminalParams,
    proof: &ZkTerminalProof,
    tr: &mut Transcript,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> bool {
    let binding = match handoff.token {
        Some(tok) => RelationBinding::PreAbsorbed(tok),
        None => RelationBinding::FullRelation { level_idx: 7 },
    };
    verify_terminal_zk_inner(&handoff.rel, params, proof, tr, threads, binding, cache, None)
}

/// Prover-side handoff from the final HVZK fold level (Level 6) into the amortized ZK terminal
/// (Level 7).
///
/// Carries the outgoing `LinearRelation` (including the 8 Level-6 sign-Schnorr `ct_rows`), the
/// unsplit `Vec<[i32; D]>` witness `Y_6` (with trailing binary slack `x_slack`), and the optional
/// `PreAbsorbedRelation` token advanced to the terminal level.
#[derive(Clone)]
pub struct ZkTerminalHandoff {
    pub rel: LinearRelation,
    pub y6: Vec<[i32; D]>,
    pub token: Option<PreAbsorbedRelation>,
}

/// Verifier-side handoff from the final HVZK fold level (Level 6) into the amortized ZK terminal
/// (Level 7).
#[derive(Clone)]
pub struct ZkTerminalVerifierHandoff {
    pub rel: LinearRelation,
    pub token: Option<PreAbsorbedRelation>,
}

/// Output of a chained HVZK fold + amortized terminal run (`prove_folds_zk*`).
#[derive(Clone)]
pub struct ZkFoldsProverOutput {
    pub proofs: Vec<ZkLevelProof>,
    /// Amortized Level-7 ZK terminal proof (`TerminalMode::ZkAmortized`).
    pub terminal_proof: ZkTerminalProof,
    /// Level-6 outgoing `LinearRelation` (`R_6^ZK`) handed into the Level-7 terminal.
    pub final_rel: LinearRelation,
    /// Level-6 outgoing unsplit `i32` witness (`Y_6`) handed into the Level-7 terminal.
    pub final_y: ZkFoldWitness,
    pub final_norm_spec: Option<ZkIncomingNormSpec>,
    pub final_norm_opening: Option<ZkNormMaskOpening>,
    pub jl_tries: Vec<usize>,
    pub terminal_jl_tries: usize,
    pub terminal_rej1_tries: (usize, usize),
    pub per_level_s: Vec<f64>,
    pub fold_steps: Vec<ZkFoldProveStepTimings>,
    pub terminal_s: f64,
    pub terminal_timings: ZkTerminalProveTimings,
    pub next_token: Option<PreAbsorbedRelation>,
}

impl ZkFoldsProverOutput {
    /// Convert the Level-6 unsplit `I32` output into a [`ZkTerminalHandoff`] for the Level-7
    /// amortized ZK terminal. Returns `None` if `final_y` is not `ZkFoldWitness::I32`.
    pub fn into_terminal_handoff(self) -> Option<ZkTerminalHandoff> {
        let y6 = self.final_y.into_i32()?;
        Some(ZkTerminalHandoff {
            rel: self.final_rel,
            y6,
            token: self.next_token,
        })
    }
}

/// Output of a chained HVZK fold + amortized terminal verification (`verify_folds_zk*`).
#[derive(Clone)]
pub struct ZkFoldsVerifierOutput {
    pub final_rel: LinearRelation,
    pub final_norm_spec: Option<ZkIncomingNormSpec>,
    pub per_level_s: Vec<f64>,
    pub fold_steps: Vec<FoldVerifyStepTimings>,
    pub terminal_s: f64,
    pub terminal_timings: ZkTerminalVerifyTimings,
    pub next_token: Option<PreAbsorbedRelation>,
}

impl ZkFoldsVerifierOutput {
    /// Convert into a [`ZkTerminalVerifierHandoff`] for the Level-7 amortized ZK terminal.
    pub fn into_terminal_handoff(self) -> ZkTerminalVerifierHandoff {
        ZkTerminalVerifierHandoff {
            rel: self.final_rel,
            token: self.next_token,
        }
    }
}

/// Complete recursion schedule: ordered non-terminal folding levels plus terminal parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// When `true`, gates the schedule into the zero-knowledge folding pipeline.
    pub zk: bool,
    pub levels: Vec<LevelParams>,
    pub terminal: TerminalParams,
    /// Terminal protocol mode (`Simultaneous` for non-ZK, `ZkAmortized` for ZK).
    pub terminal_mode: TerminalMode,
    /// Amortized ZK terminal parameters (`Some` iff `terminal_mode == TerminalMode::ZkAmortized`).
    pub zk_terminal: Option<ZkTerminalParams>,
}

impl Schedule {
    /// Frozen 5-fold + simultaneous terminal schedule for the 30 MP honest-camera crop profile.
    pub fn hc_crop_30mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 26, 20, 6, 6, 2048, 629_218),
            (2, 11, 19, 6, 6, 2048, 379_632),
            (3, 7, 18, 5, 5, 1024, 246_087),
            (4, 5, 17, 5, 5, 1024, 200_775),
            (5, 3, 17, 5, 5, 1024, 164_012),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_crop_30mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 3 MP honest-camera crop profile
    /// (`m = 1024, r = 144, N_0 = 20,480, beta_0 = 200,149`).
    pub fn hc_crop_3mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 18, 19, 6, 6, 2048, 500_784),
            (2, 10, 19, 6, 6, 2048, 345_899),
            (3, 6, 18, 5, 5, 1024, 226_810),
            (4, 4, 17, 5, 5, 1024, 182_911),
            (5, 3, 17, 5, 5, 1024, 163_096),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_crop_3mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Frozen 5-fold + simultaneous terminal schedule for the 30 MP honest-camera grayscale profile
    /// (`N_0 = 102,024, beta_0 = 439,785`).
    pub fn hc_grayscale_30mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 34, 20, 6, 6, 2048, 797_320),
            (2, 14, 19, 6, 6, 2048, 439_430),
            (3, 8, 19, 6, 6, 2048, 315_025),
            (4, 5, 17, 5, 5, 1024, 204_010),
            (5, 3, 17, 5, 5, 1024, 166_357),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_grayscale_30mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Frozen 5-fold + simultaneous terminal schedule for the 30 MP honest-camera 3x3 RGB box-blur
    /// profile (`N_0 = 130,080, beta_0 = 436,401`).
    pub fn hc_boxblur_30mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 38, 20, 6, 6, 2048, 860_816),
            (2, 15, 19, 6, 6, 2048, 458_772),
            (3, 8, 19, 6, 6, 2048, 319_820),
            (4, 5, 17, 5, 5, 1024, 204_775),
            (5, 3, 17, 5, 5, 1024, 166_963),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_boxblur_30mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Frozen 5-fold + simultaneous terminal schedule for the 30 MP -> 1080p honest-camera bilinear
    /// resize profile (`N_0 = 90,320, beta_0 = 425,148`).
    pub fn hc_resize_1080p_30mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 32, 20, 6, 6, 2048, 766_344),
            (2, 13, 19, 6, 6, 2048, 426_066),
            (3, 7, 19, 6, 6, 2048, 305_024),
            (4, 5, 17, 5, 5, 1024, 203_381),
            (5, 3, 17, 5, 5, 1024, 165_901),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_resize_1080p_30mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 3 MP honest-camera grayscale
    /// profile (`N_0 = 50,112, beta_0 = 259,037`).
    pub fn hc_grayscale_3mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 27, 20, 6, 6, 2048, 660_875),
            (2, 12, 19, 6, 6, 2048, 395_582),
            (3, 7, 18, 6, 6, 2048, 291_306),
            (4, 5, 17, 5, 5, 1024, 201_528),
            (5, 3, 17, 5, 5, 1024, 164_423),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_grayscale_3mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 3 MP honest-camera 3x3 RGB
    /// box-blur profile (`N_0 = 50,560, beta_0 = 252,008`).
    pub fn hc_boxblur_3mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 27, 20, 6, 6, 2048, 661_725),
            (2, 12, 19, 6, 6, 2048, 395_839),
            (3, 7, 18, 6, 6, 2048, 291_422),
            (4, 5, 17, 5, 5, 1024, 201_529),
            (5, 3, 17, 5, 5, 1024, 164_423),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_boxblur_3mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 3 MP -> 1024x768 honest-camera
    /// bilinear resize profile (`N_0 = 56,032, beta_0 = 263,233`).
    pub fn hc_resize_3mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 28, 20, 6, 6, 2048, 680_356),
            (2, 12, 19, 6, 6, 2048, 399_701),
            (3, 7, 18, 6, 6, 2048, 292_921),
            (4, 5, 17, 5, 5, 1024, 201_786),
            (5, 3, 17, 5, 5, 1024, 164_627),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_resize_3mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 12 MP honest-camera crop profile
    /// (`m = 4096, r = 138, N_0 = 25,856, beta_0 = 317,758`).
    pub fn hc_crop_12mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 22, 19, 6, 6, 2048, 554_325),
            (2, 10, 19, 6, 6, 2048, 355_796),
            (3, 6, 18, 5, 5, 1024, 228_128),
            (4, 5, 17, 5, 5, 1024, 199_569),
            (5, 3, 17, 5, 5, 1024, 163_086),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_crop_12mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 12 MP honest-camera grayscale
    /// profile (`N_0 = 66,712, beta_0 = 357,307`).
    pub fn hc_grayscale_12mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 29, 20, 6, 6, 2048, 707_040),
            (2, 12, 19, 6, 6, 2048, 405_962),
            (3, 7, 18, 6, 6, 2048, 295_328),
            (4, 5, 17, 5, 5, 1024, 202_130),
            (5, 3, 17, 5, 5, 1024, 164_934),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_grayscale_12mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 12 MP honest-camera 3x3 RGB
    /// box-blur profile (`N_0 = 79,904, beta_0 = 353,910`).
    pub fn hc_boxblur_12mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 31, 20, 6, 6, 2048, 743_533),
            (2, 13, 19, 6, 6, 2048, 421_062),
            (3, 7, 19, 6, 6, 2048, 303_140),
            (4, 5, 17, 5, 5, 1024, 203_082),
            (5, 3, 17, 5, 5, 1024, 165_647),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_boxblur_12mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 12 MP -> 1080p honest-camera
    /// bilinear resize profile (`N_0 = 77,776, beta_0 = 350,642`).
    pub fn hc_resize_1080p_12mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 30, 20, 6, 6, 2048, 732_453),
            (2, 13, 19, 6, 6, 2048, 419_341),
            (3, 7, 19, 6, 6, 2048, 302_472),
            (4, 5, 17, 5, 5, 1024, 202_996),
            (5, 3, 17, 5, 5, 1024, 165_596),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_resize_1080p_12mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 30 MP honest-camera 2x2 downscale
    /// profile (`N_0 = 67,856, beta_0 = 416,321`).
    pub fn hc_downscale2x_30mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 23, 20, 6, 6, 2048, 669_919),
            (2, 11, 19, 6, 6, 2048, 396_537),
            (3, 7, 18, 6, 6, 2048, 293_831),
            (4, 5, 17, 5, 5, 1024, 201_915),
            (5, 3, 17, 5, 5, 1024, 164_730),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_downscale2x_30mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 12 MP honest-camera 2x2 downscale
    /// profile (`N_0 = 44,688, beta_0 = 335,452`).
    pub fn hc_downscale2x_12mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 19, 19, 6, 6, 2048, 587_721),
            (2, 10, 19, 6, 6, 2048, 370_940),
            (3, 6, 18, 6, 6, 2048, 279_878),
            (4, 5, 17, 5, 5, 1024, 200_720),
            (5, 3, 17, 5, 5, 1024, 163_807),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_downscale2x_12mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Certified 5-fold + simultaneous terminal schedule for the 3 MP honest-camera 2x2 downscale
    /// profile (`N_0 = 30,048, beta_0 = 214,392`).
    pub fn hc_downscale2x_3mp(pp_seed: &[u8; 32]) -> Self {
        let specs: &[(u8, usize, usize, usize, usize, i64, u64)] = &[
            (1, 17, 19, 6, 6, 2048, 529_627),
            (2, 9, 19, 6, 6, 2048, 348_628),
            (3, 6, 18, 6, 6, 2048, 272_682),
            (4, 5, 17, 5, 5, 1024, 199_680),
            (5, 3, 17, 5, 5, 1024, 162_983),
        ];
        let levels = specs
            .iter()
            .map(|&(lvl, r, ka, kb, kd, bz, beta_out)| {
                LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                    derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                    Some(bz),
                    beta_out,
                )
            })
            .collect();
        let terminal = TerminalParams::hc_downscale2x_3mp(pp_seed);
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Non-production test helper deriving a shrinking schedule with explicit per-level ranks
    /// `(kappa_a, kappa_b, kappa_d)` and terminal ranks `(r_term, kappa_term)`.
    pub fn insecure_test_schedule_with_ranks(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        level_ranks: &[(usize, usize, usize)],
        r_term: usize,
        kappa_term: usize,
    ) -> Self {
        Self::derive_shrinking(n_0, beta_0, pp_seed, level_ranks, r_term, kappa_term)
    }

    /// Non-production test helper deriving a small-rank shrinking schedule (`kappa_a = 4`,
    /// `kappa_b = kappa_d = 3`, `kappa_term = 4`, `r_term = 5`, simultaneous terminal).
    ///
    /// Does NOT target 128-bit lattice security; use only in unit tests.
    pub fn insecure_test_schedule(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        max_levels: usize,
    ) -> Self {
        let ranks: Vec<(usize, usize, usize)> = vec![(4, 3, 3); max_levels];
        Self::derive_shrinking(n_0, beta_0, pp_seed, &ranks, 5, 4)
    }

    /// Greedily pick at each level the chunk count `r in 2..=64` minimizing outgoing witness length
    /// `2 * ceil(n_cur / r) + 6 * kappa_a * r + 3 * r * (r + 1)`, stopping once folding no longer
    /// strictly reduces the witness length, and construct matching terminal parameters.
    fn derive_shrinking(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        level_ranks: &[(usize, usize, usize)],
        r_term: usize,
        kappa_term: usize,
    ) -> Self {
        let mut levels = Vec::with_capacity(level_ranks.len());
        let mut n_cur = n_0;
        let mut beta_cur = beta_0;

        for (idx, &(ka, kb, kd)) in level_ranks.iter().enumerate() {
            let mut best_r = 0usize;
            let mut best_n = n_cur;
            for r in 2..=64usize {
                let m = n_cur.div_ceil(r);
                let n_next = 2 * m
                    + INTERNAL_DIGITS * ka * r
                    + INTERNAL_DIGITS * r * (r + 1) / 2;
                if n_next < best_n {
                    best_n = n_next;
                    best_r = r;
                }
            }
            if best_r == 0 {
                break;
            }
            let lvl = (idx + 1) as u8;
            let split_base = if best_r >= 7 { 2048 } else { 1024 };
            let mut params = LevelParams::with_internal_digits(
                best_r,
                ka,
                kb,
                kd,
                derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                Some(split_base),
                0,
            );
            params.beta_out =
                params.deterministic_beta_out(n_cur, beta_cur, CHALLENGE_OP_NORM_MAX);
            beta_cur = params.beta_out;
            n_cur = best_n;
            levels.push(params);
        }

        let term_level_u8 = (levels.len() + 1) as u8;
        let max_coeff_abs = 1024u64;
        let (beta_term_2, beta_term_inf) =
            TerminalParams::deterministic_bounds(r_term, beta_cur, max_coeff_abs);
        let terminal = TerminalParams {
            r_term,
            kappa_term,
            seed_a: derive_matrix_seed_ntt(pp_seed, term_level_u8, b"term_A"),
            beta_term_2,
            beta_term_inf,
        };
        Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        }
    }

    /// Checked outgoing witness length after executing all non-terminal levels starting from `n_0`,
    /// rejecting overflows and lengths exceeding `MAX_WITNESS_LEN`.
    pub fn checked_final_witness_len(&self, n_0: usize) -> Option<usize> {
        if self.levels.len() > MAX_FOLD_LEVELS || n_0 > MAX_WITNESS_LEN {
            return None;
        }
        let mut n = n_0;
        for lvl in &self.levels {
            n = lvl.checked_next_witness_len(n)?;
            if n > MAX_WITNESS_LEN {
                return None;
            }
        }
        Some(n)
    }

    /// Outgoing witness length after executing all non-terminal levels starting from `n_0`.
    pub fn final_witness_len(&self, n_0: usize) -> usize {
        self.checked_final_witness_len(n_0)
            .expect("final_witness_len overflow or exceeded cap")
    }

    /// Outgoing norm bound `beta` after executing all non-terminal levels starting from `beta_0`.
    pub fn final_beta(&self, beta_0: u64) -> u64 {
        self.levels.last().map_or(beta_0, |l| l.beta_out)
    }

    /// Checked total serialized byte size across all non-terminal fold proofs starting from `beta_0`.
    pub fn checked_expected_folds_bytes(&self, beta_0: u64) -> Option<usize> {
        if self.levels.len() > MAX_FOLD_LEVELS {
            return None;
        }
        let mut beta_cur = beta_0;
        let mut total = 0usize;
        for lvl in &self.levels {
            total = total.checked_add(lvl.checked_expected_proof_bytes(beta_cur)?)?;
            if total > MAX_PROOF_BYTES {
                return None;
            }
            beta_cur = lvl.beta_out;
        }
        Some(total)
    }

    /// Total serialized byte size across all non-terminal fold proofs starting from `beta_0`.
    pub fn expected_folds_bytes(&self, beta_0: u64) -> usize {
        self.checked_expected_folds_bytes(beta_0)
            .expect("expected_folds_bytes overflow")
    }

    /// Checked serialized byte size of the terminal proof starting from `(n_0, beta_0)`.
    pub fn checked_expected_terminal_bytes(&self, n_0: usize, beta_0: u64) -> Option<usize> {
        let n_fin = self.checked_final_witness_len(n_0)?;
        let bytes = self.terminal.checked_expected_proof_bytes(n_fin, self.final_beta(beta_0))?;
        if bytes > MAX_PROOF_BYTES {
            return None;
        }
        Some(bytes)
    }

    /// Expected serialized byte size of the terminal proof starting from `(n_0, beta_0)`.
    pub fn expected_terminal_bytes(&self, n_0: usize, beta_0: u64) -> usize {
        self.checked_expected_terminal_bytes(n_0, beta_0)
            .expect("expected_terminal_bytes overflow")
    }

    /// Checked total Stage-2 serialized byte size (all non-terminal folds + terminal).
    pub fn checked_expected_stage2_bytes(&self, n_0: usize, beta_0: u64) -> Option<usize> {
        let f = self.checked_expected_folds_bytes(beta_0)?;
        let t = self.checked_expected_terminal_bytes(n_0, beta_0)?;
        let total = f.checked_add(t)?;
        if total > MAX_PROOF_BYTES {
            return None;
        }
        Some(total)
    }

    /// Expected total Stage-2 serialized byte size (all non-terminal folds + terminal).
    pub fn expected_stage2_bytes(&self, n_0: usize, beta_0: u64) -> usize {
        self.checked_expected_stage2_bytes(n_0, beta_0)
            .expect("expected_stage2_bytes overflow")
    }

    /// With block-reused levels the arities shift; the Level-6 terminal must stay inside the JL
    /// no-wrap range it meets when another hop folds it (`true` for schedules without such
    /// levels). `(n_last, beta_last)` is the last fold's output.
    pub fn tower_terminal_nowrap_ok(&self, n_last: usize, beta_last: u64) -> bool {
        if !self.levels.iter().any(|l| l.zk_config.as_ref().is_some_and(|c| c.jl_tower)) {
            return true;
        }
        self.zk_terminal
            .as_ref()
            .and_then(|t| t.checked_bounds(n_last, beta_last))
            .is_some_and(|b| b.beta_6_tot <= crate::star_tail::JL_NOWRAP_MAX_BETA)
    }

    /// Validate that this schedule is a structurally sound zero-knowledge fold schedule:
    /// - `zk == true` and `terminal_mode == TerminalMode::ZkAmortized` with valid `zk_terminal`,
    /// - `1..=MAX_FOLD_LEVELS` valid ZK levels with contiguous 1-based `level` indices,
    /// - Every intermediate level (`idx + 1 < levels.len()`, i.e., `Y_1..Y_5`) emits `i16`
    ///   (`!output_i32`), enforces `2 <= blind_bits <= 16`, and commits next-level norm masks
    ///   (`has_next_norm_mask == true`),
    /// - The final fold level may emit unsplit `Vec<[i32; D]>` (`output_i32 == true`,
    ///   `split_base.is_none()`, `has_next_norm_mask == false`) for handoff to Level 7.
    pub fn is_valid_zk(&self) -> bool {
        if !self.zk
            || self.terminal_mode != TerminalMode::ZkAmortized
            || self.levels.is_empty()
            || self.levels.len() > MAX_FOLD_LEVELS
        {
            return false;
        }
        let Some(zk_term) = self.zk_terminal.as_ref() else {
            return false;
        };
        if !zk_term.is_valid() {
            return false;
        }
        for (idx, lvl) in self.levels.iter().enumerate() {
            if !lvl.zk || !lvl.is_valid() {
                return false;
            }
            let Some(cfg) = lvl.zk_config.as_ref() else {
                return false;
            };
            if cfg.level as usize != idx + 1 {
                return false;
            }
            let is_last = idx + 1 == self.levels.len();
            if is_last && cfg.jl_tower {
                return false;
            }
            if !is_last {
                // Intermediate levels feed into the next fold's i16 witness: must stay i16,
                // enforce ell_b <= 16, and commit the next level's SC_norm masks.
                if cfg.output_i32 || !(2..=16).contains(&cfg.blind_bits) || !cfg.has_next_norm_mask {
                    return false;
                }
            } else if cfg.has_next_norm_mask {
                // The final fold feeds into Level 7, which embeds m_norm_6 inside Y_tilde itself.
                return false;
            }
        }
        true
    }

    /// Checked total serialized byte size across all ZK non-terminal fold proofs starting from
    /// `(n_0, beta_0, ell_norm_0)`.
    pub fn checked_zk_expected_folds_bytes(
        &self,
        n_0: usize,
        beta_0: u64,
        ell_norm_0: usize,
    ) -> Option<usize> {
        if !self.is_valid_zk() || n_0 > MAX_WITNESS_LEN {
            return None;
        }
        let mut n_cur = n_0;
        let mut beta_cur = beta_0;
        let mut ell_cur = ell_norm_0;
        let mut total = 0usize;
        for (idx, lvl) in self.levels.iter().enumerate() {
            let bytes = ZkLevelProof::checked_expected_bytes(lvl, beta_cur, ell_cur)?;
            total = total.checked_add(bytes)?;
            if total > MAX_PROOF_BYTES {
                return None;
            }
            let layout = lvl.zk_layout(n_cur)?;
            n_cur = layout.num_vars;
            if n_cur > MAX_WITNESS_LEN {
                return None;
            }
            beta_cur = lvl.beta_out;
            if idx + 1 < self.levels.len() {
                ell_cur = layout.next_norm_num_vars?;
            }
        }
        Some(total)
    }

    /// Checked serialized byte size of the Level-7 [`ZkTerminalProof`] starting from `(n_0, beta_0)`.
    pub fn checked_zk_expected_terminal_bytes(&self, n_0: usize, beta_0: u64) -> Option<usize> {
        if !self.is_valid_zk() {
            return None;
        }
        let zk_term = self.zk_terminal.as_ref()?;
        let n_fin = self.checked_final_witness_len(n_0)?;
        let bytes = zk_term.checked_expected_proof_bytes(n_fin, self.final_beta(beta_0))?;
        if bytes > MAX_PROOF_BYTES {
            return None;
        }
        Some(bytes)
    }

    /// Checked total Stage-2 ZK serialized byte size (all HVZK fold proofs + Level-7 ZK terminal).
    pub fn checked_zk_expected_stage2_bytes(
        &self,
        n_0: usize,
        beta_0: u64,
        ell_norm_0: usize,
    ) -> Option<usize> {
        let f = self.checked_zk_expected_folds_bytes(n_0, beta_0, ell_norm_0)?;
        let t = self.checked_zk_expected_terminal_bytes(n_0, beta_0)?;
        let total = f.checked_add(t)?;
        if total > MAX_PROOF_BYTES {
            return None;
        }
        Some(total)
    }

    fn zk_6level_with_ranks(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        r_sched: [usize; 6],
        level_ranks: [(usize, usize, usize); 6],
    ) -> Self {
        Self::try_zk_6level(n_0, beta_0, pp_seed, r_sched, level_ranks, 26, 17)
            .expect("ZK schedule level invalid")
    }

    /// Build the 6-fold HVZK + amortized `r_term = 3` ZK terminal schedule from its design choices
    /// (per-level arities `r_sched`, per-level ranks `(kappa_a, kappa_b, kappa_d)`, and terminal
    /// ranks `(kappa_term, kappa_mu)`), deriving every norm bound deterministically from
    /// `(n_0, beta_0)`. Returns `None` if any level is structurally invalid.
    pub fn try_zk_6level(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        r_sched: [usize; 6],
        level_ranks: [(usize, usize, usize); 6],
        kappa_term: usize,
        kappa_mu: usize,
    ) -> Option<Self> {
        // Per-level (digit_log_base, digits, split_base, blind_bits, separate_u_jl, has_next_norm_mask, output_i32).
        let specs: [(u32, usize, Option<i64>, u32, bool, bool, bool); 6] = [
            (11, 6, Some(2048), 10, false, true, false),
            (11, 6, Some(2048), 10, false, true, false),
            (11, 6, Some(1024), 9, false, true, false),
            (11, 6, Some(512), 8, false, true, false),
            (9, 8, Some(256), 7, false, true, false),
            (13, 5, None, 13, false, false, true),
        ];
        let mut levels = Vec::with_capacity(6);
        let mut n_cur = n_0;
        let mut beta_cur = beta_0;
        for idx in 0..6 {
            let (ka, kb, kd) = level_ranks[idx];
            if r_sched[idx] == 0 || ka == 0 || kb == 0 || kd == 0 {
                return None;
            }
            let (log_base, digits, split_base, blind_bits, sep_jl, has_next, out_i32) = specs[idx];
            let mut lvl = LevelParams::zk_level(
                pp_seed,
                (idx + 1) as u8,
                r_sched[idx],
                ka,
                kb,
                kd,
                log_base,
                digits,
                split_base,
                blind_bits,
                sep_jl,
                has_next,
                out_i32,
                1,
            );
            let next_n = lvl.zk_layout(n_cur)?.num_vars;
            lvl.beta_out = lvl.deterministic_beta_out_zk(n_cur, beta_cur, CHALLENGE_OP_NORM_MAX);
            if !lvl.is_valid() {
                return None;
            }
            n_cur = next_n;
            beta_cur = lvl.beta_out;
            levels.push(lvl);
        }
        let dummy_nonzk_term = TerminalParams {
            r_term: ZK_TERM_CHUNKS,
            kappa_term: 26,
            seed_a: 0,
            beta_term_2: 1,
            beta_term_inf: 1,
        };
        let mut zt = ZkTerminalParams::default_r3(pp_seed, 7, kappa_term, kappa_mu);
        zt.blind_bits_mu = 10;
        let sched = Self {
            zk: true,
            levels,
            terminal: dummy_nonzk_term,
            terminal_mode: TerminalMode::ZkAmortized,
            zk_terminal: Some(zt),
        };
        (sched.tower_terminal_nowrap_ok(n_cur, beta_cur) && sched.is_valid_zk()).then_some(sched)
    }

    /// Copy of this schedule with new per-level arities (and, for non-ZK levels, `z` split bases),
    /// every norm bound recomputed deterministically from `(n_0, beta_0)` exactly as in
    /// [`Self::try_zk_6level`] and [`Self::try_nonzk_from_design`]. Matrix seeds depend only on
    /// the level index, so the result equals building the schedule from scratch with the new
    /// arities; this avoids re-deriving every seed when searching over arities. Returns `None` if
    /// any level becomes structurally invalid.
    pub fn with_level_shapes(
        &self,
        shapes: &[(usize, Option<i64>)],
        n_0: usize,
        beta_0: u64,
    ) -> Option<Self> {
        if shapes.len() != self.levels.len() {
            return None;
        }
        let mut out = self.clone();
        let mut n_cur = n_0;
        let mut beta_cur = beta_0;
        for (lvl, &(r, split)) in out.levels.iter_mut().zip(shapes) {
            if r == 0 {
                return None;
            }
            lvl.r = r;
            if self.zk {
                let next_n = lvl.zk_layout(n_cur)?.num_vars;
                lvl.beta_out =
                    lvl.deterministic_beta_out_zk(n_cur, beta_cur, CHALLENGE_OP_NORM_MAX);
                if !lvl.is_valid() {
                    return None;
                }
                n_cur = next_n;
            } else {
                if split.is_some() {
                    lvl.split_base = split;
                }
                lvl.beta_out = lvl.deterministic_beta_out(n_cur, beta_cur, CHALLENGE_OP_NORM_MAX);
                if !lvl.is_valid() {
                    return None;
                }
                n_cur = lvl.checked_next_witness_len(n_cur)?;
            }
            beta_cur = lvl.beta_out;
        }
        if self.zk {
            // With block-reused levels the arities shift; keep the terminal inside the JL
            // no-wrap range it must meet when another hop folds it.
            if !out.tower_terminal_nowrap_ok(n_cur, beta_cur) {
                return None;
            }
            return out.is_valid_zk().then_some(out);
        }
        let (b2, binf) = TerminalParams::deterministic_bounds(out.terminal.r_term, beta_cur, 1024);
        out.terminal.beta_term_2 = b2;
        out.terminal.beta_term_inf = binf;
        out.terminal.is_valid().then_some(out)
    }

    /// Build a non-ZK fold schedule plus simultaneous terminal from its design choices: per-level
    /// `(r, kappa_a, kappa_b, kappa_d, split_base)` and terminal `(r_term, kappa_term)`. Every
    /// outgoing norm bound is the deterministic worst case `deterministic_beta_out` from
    /// `(n_0, beta_0)`, and the terminal bounds are `TerminalParams::deterministic_bounds` with
    /// incoming coefficient magnitude `1024`; matrix seeds come from `(pp_seed, level)` exactly as
    /// in the registered schedules. Returns `None` if any level is structurally invalid.
    pub fn try_nonzk_from_design(
        pp_seed: &[u8; 32],
        n_0: usize,
        beta_0: u64,
        level_design: &[(usize, usize, usize, usize, i64)],
        r_term: usize,
        kappa_term: usize,
    ) -> Option<Self> {
        if level_design.is_empty() || level_design.len() > MAX_FOLD_LEVELS || r_term == 0 {
            return None;
        }
        let mut levels = Vec::with_capacity(level_design.len());
        let mut n_cur = n_0;
        let mut beta_cur = beta_0;
        for (idx, &(r, ka, kb, kd, bz)) in level_design.iter().enumerate() {
            if r == 0 || ka == 0 || kb == 0 || kd == 0 {
                return None;
            }
            let lvl = (idx + 1) as u8;
            let mut params = LevelParams::with_internal_digits(
                r,
                ka,
                kb,
                kd,
                derive_matrix_seed_ntt(pp_seed, lvl, b"fold_A"),
                derive_matrix_seed_ntt(pp_seed, lvl, b"fold_B"),
                derive_matrix_seed_ntt(pp_seed, lvl, b"fold_D"),
                Some(bz),
                1,
            );
            params.beta_out = params.deterministic_beta_out(n_cur, beta_cur, CHALLENGE_OP_NORM_MAX);
            if !params.is_valid() {
                return None;
            }
            n_cur = params.checked_next_witness_len(n_cur)?;
            beta_cur = params.beta_out;
            levels.push(params);
        }
        let term_level = (levels.len() + 1) as u8;
        let (beta_term_2, beta_term_inf) =
            TerminalParams::deterministic_bounds(r_term, beta_cur, 1024);
        let terminal = TerminalParams {
            r_term,
            kappa_term,
            seed_a: derive_matrix_seed_ntt(pp_seed, term_level, b"term_A"),
            beta_term_2,
            beta_term_inf,
        };
        if !terminal.is_valid() {
            return None;
        }
        Some(Self {
            zk: false,
            levels,
            terminal,
            terminal_mode: TerminalMode::Simultaneous,
            zk_terminal: None,
        })
    }

    /// Deterministic 6-fold HVZK + amortized `r_term = 3` ZK terminal schedule for honest-camera
    /// ZK `D = 1` profiles (`Crop`, `Redact`, `CropRedact`), using verified `beta_SVP >= 500`
    /// (`>= 132.5`-bit quantum Core-SVP) ranks `[(18,6,6), (18,5,5), (16,5,5), (15,5,5), (13,4,4), (11,7,7)]`
    /// and terminal `(26, 17)`.
    pub fn zk_crop_6level(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        r_sched: [usize; 6],
    ) -> Self {
        Self::zk_6level_with_ranks(
            n_0,
            beta_0,
            pp_seed,
            r_sched,
            [(18, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)],
        )
    }

    /// Deterministic 6-fold HVZK + amortized `r_term = 3` ZK terminal schedule for honest-camera
    /// ZK remainder edits (`Grayscale`, `BoxBlur`, `Resize`, `Downscale2x`), using verified
    /// `beta_SVP >= 500` (`>= 132.5`-bit quantum Core-SVP) ranks
    /// `[(19,6,6), (18,5,5), (16,5,5), (15,5,5), (13,4,4), (11,7,7)]` and terminal `(26, 17)`.
    pub fn zk_noncrop_6level(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        r_sched: [usize; 6],
    ) -> Self {
        Self::zk_6level_with_ranks(
            n_0,
            beta_0,
            pp_seed,
            r_sched,
            [(19, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)],
        )
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for the 30 MP honest-camera
    /// ZK crop / redact / crop-redact profiles (`r_sched = [26, 13, 8, 6, 5, 4]`, `286,568 B`).
    pub fn hc_crop_30mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_crop_6level(n_0, beta_0, pp_seed, [26, 13, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for the 12 MP honest-camera
    /// ZK crop / redact / crop-redact profiles (`r_sched = [22, 11, 7, 6, 5, 4]`, `286,064 B`).
    pub fn hc_crop_12mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_crop_6level(n_0, beta_0, pp_seed, [22, 11, 7, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for the 3 MP honest-camera
    /// ZK crop / redact / crop-redact profiles (`r_sched = [19, 10, 7, 6, 5, 4]`, `285,592 B`).
    pub fn hc_crop_3mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_crop_6level(n_0, beta_0, pp_seed, [19, 10, 7, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 30 MP honest-camera
    /// ZK grayscale (`r_sched = [34, 15, 9, 6, 5, 4]`, `296,752 B`).
    pub fn hc_grayscale_30mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [34, 15, 9, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 30 MP honest-camera
    /// ZK 3x3 RGB box-blur (`r_sched = [38, 16, 9, 6, 5, 4]`, `297,128 B`).
    pub fn hc_boxblur_30mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [38, 16, 9, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 30 MP -> 1080p honest-camera
    /// ZK bilinear resize (`r_sched = [32, 14, 9, 6, 5, 4]`, `297,008 B`).
    pub fn hc_resize_1080p_30mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [32, 14, 9, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 12 MP honest-camera
    /// ZK grayscale (`r_sched = [29, 13, 8, 6, 5, 4]`, `296,152 B`).
    pub fn hc_grayscale_12mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [29, 13, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 12 MP honest-camera
    /// ZK 3x3 RGB box-blur (`r_sched = [31, 14, 8, 6, 5, 4]`, `296,248 B`).
    pub fn hc_boxblur_12mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [31, 14, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 12 MP -> 1080p honest-camera
    /// ZK bilinear resize (`r_sched = [30, 14, 8, 6, 5, 4]`, `296,504 B`).
    pub fn hc_resize_1080p_12mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [30, 14, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 3 MP honest-camera
    /// ZK grayscale (`r_sched = [26, 13, 8, 6, 5, 4]`, `295,456 B`).
    pub fn hc_grayscale_3mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [26, 13, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 3 MP honest-camera
    /// ZK 3x3 RGB box-blur (`r_sched = [26, 13, 8, 6, 5, 4]`, `295,552 B`).
    pub fn hc_boxblur_3mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [26, 13, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 3 MP -> 1024x768 honest-camera
    /// ZK bilinear resize (`r_sched = [27, 13, 8, 6, 5, 4]`, `295,872 B`).
    pub fn hc_resize_3mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [27, 13, 8, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 30 MP honest-camera
    /// ZK 2x2 downscale (`r_sched = [23, 11, 7, 6, 5, 4]`, `295,424 B`).
    pub fn hc_downscale2x_30mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [23, 11, 7, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 12 MP honest-camera
    /// ZK 2x2 downscale (`r_sched = [20, 10, 7, 6, 5, 4]`, `294,568 B`).
    pub fn hc_downscale2x_12mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [20, 10, 7, 6, 5, 4])
    }

    /// Registered 6-fold + amortized `r_term = 3` ZK terminal schedule for 3 MP honest-camera
    /// ZK 2x2 downscale (`r_sched = [17, 9, 6, 5, 5, 4]`, `293,808 B`).
    pub fn hc_downscale2x_3mp_zk(pp_seed: &[u8; 32], n_0: usize, beta_0: u64) -> Self {
        Self::zk_noncrop_6level(n_0, beta_0, pp_seed, [17, 9, 6, 5, 5, 4])
    }

    /// Non-production test helper building a 6-level HVZK fold schedule (`Y_0..Y_5` in `i16` with
    /// `ell_b in [7, 10] <= 16`, Levels 1..6 merged `u_1`, Level 5 `9b/8d`, Level 6 `13b/5d`
    /// unsplit `Vec<[i32; D]>` `Y_6`, plus `r_term = 3` `ZkTerminalParams`).
    ///
    /// Does NOT target 128-bit lattice security; use only in unit tests.
    pub fn insecure_zk_6level_test_schedule(
        n_0: usize,
        beta_0: u64,
        pp_seed: &[u8; 32],
        r_sched: [usize; 6],
        level_ranks: [(usize, usize, usize); 6],
        kappa_term: usize,
        kappa_mu: usize,
    ) -> Self {
        // Per-level (digit_log_base, digits, split_base, blind_bits, separate_u_jl, has_next_norm_mask, output_i32).
        let specs: [(u32, usize, Option<i64>, u32, bool, bool, bool); 6] = [
            (11, 6, Some(2048), 10, false, true, false),
            (11, 6, Some(2048), 10, false, true, false),
            (11, 6, Some(1024), 9, false, true, false),
            (11, 6, Some(512), 8, false, true, false),
            (9, 8, Some(256), 7, false, true, false),
            (13, 5, None, 13, false, false, true),
        ];
        let mut levels = Vec::with_capacity(6);
        let mut n_cur = n_0;
        let mut beta_cur = beta_0;
        for idx in 0..6 {
            let (ka, kb, kd) = level_ranks[idx];
            let (log_base, digits, split_base, blind_bits, sep_jl, has_next, out_i32) = specs[idx];
            let mut lvl = LevelParams::zk_level(
                pp_seed,
                (idx + 1) as u8,
                r_sched[idx],
                ka,
                kb,
                kd,
                log_base,
                digits,
                split_base,
                blind_bits,
                sep_jl,
                has_next,
                out_i32,
                1,
            );
            lvl.beta_out = lvl.deterministic_beta_out_zk(n_cur, beta_cur, CHALLENGE_OP_NORM_MAX);
            assert!(lvl.is_valid(), "derived ZK test level {} invalid", idx + 1);
            n_cur = lvl.zk_layout(n_cur).expect("zk_layout").num_vars;
            beta_cur = lvl.beta_out;
            levels.push(lvl);
        }
        let dummy_nonzk_term = TerminalParams {
            r_term: 3,
            kappa_term,
            seed_a: 0,
            beta_term_2: 1,
            beta_term_inf: 1,
        };
        Self {
            zk: true,
            levels,
            terminal: dummy_nonzk_term,
            terminal_mode: TerminalMode::ZkAmortized,
            zk_terminal: Some(ZkTerminalParams::default_r3(
                pp_seed, 7, kappa_term, kappa_mu,
            )),
        }
    }
}

/// Completeness or rejection-sampling failure during chained recursive folds or terminal opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldProveError {
    /// Non-terminal fold level `level` (`1`-indexed) failed JL projection retry, response split,
    /// or outgoing norm-slack construction.
    FoldLevel { level: usize },
    /// Terminal opening failed JL projection retry, `Rej_1` retry, or norm caps.
    Terminal,
}

impl std::fmt::Display for FoldProveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FoldLevel { level } => {
                write!(f, "fold prover completeness or rejection check failed at level {level}")
            }
            Self::Terminal => {
                write!(f, "terminal prover completeness or rejection check failed")
            }
        }
    }
}

impl std::error::Error for FoldProveError {}

/// Crate-internal fallible chained fold prover using the type-enforced `PreAbsorbedRelation`
/// contract, returning `Err(level)` (`1`-indexed) if any level fails JL projection or response split.
pub(crate) fn try_prove_folds_derived_with_detailed_timings(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    tr: &mut Transcript,
    mut token: PreAbsorbedRelation,
    threads: usize,
) -> Result<
    (
        Vec<LevelProof>,
        LinearRelation,
        Vec<[i16; D]>,
        Vec<FoldProveStepTimings>,
        PreAbsorbedRelation,
    ),
    usize,
> {
    assert!(!schedule.zk, "non-ZK prove_folds_derived requires schedule.zk == false");
    let mut proofs = Vec::with_capacity(schedule.levels.len());
    let mut step_timings = Vec::with_capacity(schedule.levels.len());
    let mut cur_rel = rel0.clone();
    let mut cur_y = y0;

    for (idx, lvl) in schedule.levels.iter().enumerate() {
        let mut st = FoldProveStepTimings::default();
        let (proof, next_rel, next_y) = try_prove_fold_inner(
            &cur_rel,
            &cur_y,
            lvl,
            tr,
            default_challenge_sampler,
            threads,
            RelationBinding::PreAbsorbed(token),
            Some(&mut st),
        )
        .ok_or(idx + 1)?;
        step_timings.push(st);
        proofs.push(proof);
        cur_rel = next_rel;
        cur_y = next_y;
        token = token.next_level();
    }
    Ok((proofs, cur_rel, cur_y, step_timings, token))
}

/// Fallible chained non-terminal fold prover returning `Ok((proofs, final_rel, final_y, per_level_seconds))`
/// or `Err(FoldProveError::FoldLevel { level })` on completeness-tail failure.
pub fn try_prove_folds_with_sampler_threads<C, S>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
) -> Result<(Vec<LevelProof>, LinearRelation, Vec<[i16; D]>, Vec<f64>), FoldProveError>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    assert!(!schedule.zk, "non-ZK prove_folds requires schedule.zk == false");
    let mut proofs = Vec::with_capacity(schedule.levels.len());
    let mut timings = Vec::with_capacity(schedule.levels.len());
    let mut cur_rel = rel0.clone();
    let mut cur_y = y0;

    for (idx, lvl) in schedule.levels.iter().enumerate() {
        let t0 = Instant::now();
        let (proof, next_rel, next_y) = try_prove_fold_inner(
            &cur_rel,
            &cur_y,
            lvl,
            tr,
            &mut sampler,
            threads,
            RelationBinding::FullRelation { level_idx: (idx + 1) as u64 },
            None,
        )
        .ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
        timings.push(t0.elapsed().as_secs_f64());
        proofs.push(proof);
        cur_rel = next_rel;
        cur_y = next_y;
    }
    Ok((proofs, cur_rel, cur_y, timings))
}

/// Fallible chained non-terminal fold prover using `default_challenge_sampler` and explicit threads.
pub fn try_prove_folds_with_threads(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    tr: &mut Transcript,
    threads: usize,
) -> Result<(Vec<LevelProof>, LinearRelation, Vec<[i16; D]>, Vec<f64>), FoldProveError> {
    try_prove_folds_with_sampler_threads(
        schedule,
        rel0,
        y0,
        tr,
        default_challenge_sampler,
        threads,
    )
}

/// Chained non-terminal fold prover returning `(proofs, final_rel, final_y, per_level_seconds)`.
pub fn prove_folds_with_sampler_threads<C, S>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    tr: &mut Transcript,
    sampler: S,
    threads: usize,
) -> (Vec<LevelProof>, LinearRelation, Vec<[i16; D]>, Vec<f64>)
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    try_prove_folds_with_sampler_threads(schedule, rel0, y0, tr, sampler, threads)
        .unwrap_or_else(|e| panic!("prove_folds aborted: {e}"))
}

/// Chained non-terminal fold prover using `default_challenge_sampler` and explicit thread count.
pub fn prove_folds_with_threads(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    tr: &mut Transcript,
    threads: usize,
) -> (Vec<LevelProof>, LinearRelation, Vec<[i16; D]>, Vec<f64>) {
    prove_folds_with_sampler_threads(schedule, rel0, y0, tr, default_challenge_sampler, threads)
}

/// Chained non-terminal fold prover using `default_challenge_sampler` and default thread count.
pub fn prove_folds(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    tr: &mut Transcript,
) -> (Vec<LevelProof>, LinearRelation, Vec<[i16; D]>) {
    let (proofs, rel, y, _) =
        prove_folds_with_threads(schedule, rel0, y0, tr, default_threads());
    (proofs, rel, y)
}

/// Crate-internal chained fold verifier using the type-enforced `PreAbsorbedRelation` contract
/// and optional precomputed `PrgMatrixCache`.
pub(crate) fn verify_folds_derived_with_detailed_timings_and_cache(
    schedule: &Schedule,
    rel0: &LinearRelation,
    proofs: &[LevelProof],
    tr: &mut Transcript,
    mut token: PreAbsorbedRelation,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> Option<(LinearRelation, Vec<FoldVerifyStepTimings>, PreAbsorbedRelation)> {
    if schedule.zk || proofs.len() != schedule.levels.len() {
        return None;
    }
    let mut cur_rel = rel0.clone();
    let mut step_timings = Vec::with_capacity(schedule.levels.len());
    for (lvl, proof) in schedule.levels.iter().zip(proofs.iter()) {
        let mut st = FoldVerifyStepTimings::default();
        cur_rel = verify_fold_inner(
            &cur_rel,
            lvl,
            proof,
            tr,
            default_challenge_sampler,
            threads,
            RelationBinding::PreAbsorbed(token),
            cache,
            Some(&mut st),
        )?;
        step_timings.push(st);
        token = token.next_level();
    }
    Some((cur_rel, step_timings, token))
}

/// Chained non-terminal fold verifier replaying all levels and returning
/// `Some((final_rel, per_level_seconds))` or `None` if any level fails verification.
pub fn verify_folds_with_sampler_threads<C, S>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    proofs: &[LevelProof],
    tr: &mut Transcript,
    mut sampler: S,
    threads: usize,
) -> Option<(LinearRelation, Vec<f64>)>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    if schedule.zk || proofs.len() != schedule.levels.len() {
        return None;
    }
    let mut cur_rel = rel0.clone();
    let mut timings = Vec::with_capacity(schedule.levels.len());
    for (idx, (lvl, proof)) in schedule.levels.iter().zip(proofs.iter()).enumerate() {
        let t0 = Instant::now();
        cur_rel = verify_fold_inner(
            &cur_rel,
            lvl,
            proof,
            tr,
            &mut sampler,
            threads,
            RelationBinding::FullRelation { level_idx: (idx + 1) as u64 },
            None,
            None,
        )?;
        timings.push(t0.elapsed().as_secs_f64());
    }
    Some((cur_rel, timings))
}

/// Chained non-terminal fold verifier using `default_challenge_sampler` and explicit thread count.
pub fn verify_folds_with_threads(
    schedule: &Schedule,
    rel0: &LinearRelation,
    proofs: &[LevelProof],
    tr: &mut Transcript,
    threads: usize,
) -> Option<(LinearRelation, Vec<f64>)> {
    verify_folds_with_sampler_threads(schedule, rel0, proofs, tr, default_challenge_sampler, threads)
}

/// Chained non-terminal fold verifier using `default_challenge_sampler` and default thread count.
pub fn verify_folds(
    schedule: &Schedule,
    rel0: &LinearRelation,
    proofs: &[LevelProof],
    tr: &mut Transcript,
) -> Option<LinearRelation> {
    verify_folds_with_threads(schedule, rel0, proofs, tr, default_threads()).map(|(rel, _)| rel)
}

/// Core fallible chained HVZK fold + amortized terminal prover executing all non-terminal levels
/// (`1..=levels.len()`) followed by Level 7 under `TerminalMode::ZkAmortized`.
#[allow(clippy::too_many_arguments)]
/// Prover-side witness merge applied before fold level `after_level + 1`: given the outgoing
/// relation and `i16` witness of level `after_level`, returns the extended relation, the
/// extended witness and the norm segments that the next level proves instead of a single bound.
pub struct ZkProverMerge<'a> {
    pub after_level: usize,
    #[allow(clippy::type_complexity)]
    pub apply: &'a dyn Fn(
        &LinearRelation,
        &[[i16; D]],
        &mut Transcript,
    ) -> Option<(LinearRelation, Vec<[i16; D]>, NormSegments)>,
}

/// Verifier-side counterpart of [`ZkProverMerge`].
pub struct ZkVerifierMerge<'a> {
    pub after_level: usize,
    #[allow(clippy::type_complexity)]
    pub apply: &'a dyn Fn(&LinearRelation, &mut Transcript) -> Option<(LinearRelation, NormSegments)>,
}

/// Add the step times of ZK fold level `idx` to the thread's phase timers (no-op when disabled).
fn vtime_fold_prove_steps(idx: usize, t: &ZkFoldProveStepTimings) {
    if !crate::vtime::enabled() {
        return;
    }
    let rows = [
        ("total", t.total_s),
        ("t_hat", t.t_hat_s),
        ("masks_u1", t.masks_u1_s),
        ("blind", t.blind_sample_s),
        ("jl", t.jl_total_s),
        ("sc_norm", t.sc_norm_s),
        ("lifts", t.lifts_prep_s + t.lifts_alloc_s + t.jl_lifts_map_s + t.jl_lifts_ct_s + t.b_lifts_s),
        ("agg", t.agg_s),
        ("h_cross", t.h_cross_s),
        ("u2", t.u2_s),
        ("z_fold", t.z_fold_s),
        ("next_rel", t.next_rel_s),
    ];
    for (k, v) in rows {
        crate::vtime::add(&format!("l{idx}_{k}"), v);
    }
}

/// Add the step times of a ZK terminal to the thread's phase timers (no-op when disabled).
fn vtime_terminal_prove_steps(t: &ZkTerminalProveTimings, total_s: f64) {
    if !crate::vtime::enabled() {
        return;
    }
    let rows = [
        ("total", total_s),
        ("prep", t.prep_expand_s + t.t_fixed_s),
        ("jl", t.jl_total_s),
        ("sc_norm", t.sc_norm_s),
        ("lifts", t.jl_lifts_map_s + t.jl_lifts_ct_s + t.b_lifts_s),
        ("agg", t.agg_s + t.h_mu_s),
        ("rej1_s1", t.rej1_s1_wall_s),
        ("rej1_s2", t.rej1_s2_wall_s),
    ];
    for (k, v) in rows {
        crate::vtime::add(&format!("term_{k}"), v);
    }
}

#[allow(clippy::too_many_arguments)]
fn try_prove_folds_zk_driver<C, S, R>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    mut sampler: S,
    mut token: Option<PreAbsorbedRelation>,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<ZkFoldsProverOutput, FoldProveError>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    assert!(schedule.is_valid_zk(), "invalid ZK Schedule for prove_folds_zk");
    let n_levels = schedule.levels.len();
    let mut proofs = Vec::with_capacity(n_levels);
    let mut jl_tries = Vec::with_capacity(n_levels);
    let mut per_level_s = Vec::with_capacity(n_levels);
    let mut fold_steps = Vec::with_capacity(n_levels);

    let mut cur_rel = rel0.clone();
    let mut cur_y = ZkFoldWitness::I16(y0);
    let mut cur_norm_spec = Some(*incoming_norm0);
    let mut cur_norm_opening = Some(norm_opening0);
    let mut pending_segments: Option<NormSegments> = None;

    for (idx, lvl) in schedule.levels.iter().enumerate() {
        let t0 = Instant::now();
        let mut segments = pending_segments.take();
        if let Some(mg) = merge.filter(|m| m.after_level == idx) {
            if segments.is_some() {
                return Err(FoldProveError::FoldLevel { level: idx + 1 });
            }
            let sp = crate::vtime::span("merge");
            let y_prev = cur_y
                .as_i16()
                .ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
            let (r2, y2, sg) = (mg.apply)(&cur_rel, y_prev, tr)
                .ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
            cur_rel = r2;
            cur_y.zeroize();
            cur_y = ZkFoldWitness::I16(y2);
            segments = Some(sg);
            sp.stop();
        }
        let y_i16 = cur_y
            .as_i16()
            .ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
        let norm_spec = cur_norm_spec.ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
        let norm_opening = cur_norm_opening
            .take()
            .ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
        let binding = match token {
            Some(tok) => RelationBinding::PreAbsorbed(tok),
            None => RelationBinding::FullRelation { level_idx: (idx + 1) as u64 },
        };
        let out = try_prove_fold_zk_inner(
            &cur_rel,
            y_i16,
            lvl,
            &norm_spec,
            &norm_opening,
            tr,
            rng,
            &mut sampler,
            threads,
            binding,
            segments.as_ref(),
        )
        .ok_or(FoldProveError::FoldLevel { level: idx + 1 })?;
        per_level_s.push(t0.elapsed().as_secs_f64());
        vtime_fold_prove_steps(idx, &out.timings);
        fold_steps.push(out.timings);
        proofs.push(out.proof);
        jl_tries.push(out.jl_tries);
        cur_rel = out.next_rel;
        cur_y.zeroize();
        cur_y = out.next_y;
        cur_norm_spec = out.next_norm_spec;
        cur_norm_opening = out.next_norm_opening;
        pending_segments = out.next_segments;
        if let Some(tok) = token {
            token = Some(tok.next_level());
        }
    }

    let (terminal_proof, terminal_jl_tries, terminal_rej1_tries, terminal_s, terminal_timings) =
        match schedule.terminal_mode {
            TerminalMode::ZkAmortized => {
                let zk_term = schedule
                    .zk_terminal
                    .as_ref()
                    .ok_or(FoldProveError::Terminal)?;
                let term_binding = match token {
                    Some(tok) => RelationBinding::PreAbsorbed(tok),
                    None => RelationBinding::FullRelation { level_idx: (n_levels + 1) as u64 },
                };
                let t0 = Instant::now();
                let term_out = match &cur_y {
                    ZkFoldWitness::I32(y6) => try_prove_terminal_zk_inner(
                        &cur_rel,
                        y6,
                        zk_term,
                        tr,
                        rng,
                        threads,
                        term_binding,
                    ),
                    ZkFoldWitness::I16(y_narrow) => {
                        let y_wide: Vec<[i32; D]> =
                            y_narrow.iter().map(|p| p.map(|v| v as i32)).collect();
                        try_prove_terminal_zk_inner(
                            &cur_rel,
                            &y_wide,
                            zk_term,
                            tr,
                            rng,
                            threads,
                            term_binding,
                        )
                    }
                }
                .ok_or(FoldProveError::Terminal)?;
                vtime_terminal_prove_steps(&term_out.timings, t0.elapsed().as_secs_f64());
                (
                    term_out.proof,
                    term_out.jl_tries,
                    (term_out.rej1_step1_tries, term_out.rej1_step2_tries),
                    t0.elapsed().as_secs_f64(),
                    term_out.timings,
                )
            }
            TerminalMode::Simultaneous => return Err(FoldProveError::Terminal),
        };

    Ok(ZkFoldsProverOutput {
        proofs,
        terminal_proof,
        final_rel: cur_rel,
        final_y: cur_y,
        final_norm_spec: cur_norm_spec,
        final_norm_opening: cur_norm_opening,
        jl_tries,
        terminal_jl_tries,
        terminal_rej1_tries,
        per_level_s,
        fold_steps,
        terminal_s,
        terminal_timings,
        next_token: token,
    })
}

#[allow(clippy::too_many_arguments)]
fn prove_folds_zk_driver<C, S, R>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    sampler: S,
    token: Option<PreAbsorbedRelation>,
    threads: usize,
) -> ZkFoldsProverOutput
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    try_prove_folds_zk_driver(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        sampler,
        token,
        threads,
        None,
    )
    .unwrap_or_else(|e| panic!("prove_folds_zk aborted: {e}"))
}

/// State of the fold verifier between levels: the relation entering level `idx`, its norm
/// specification and segments, the per-level times so far and the transcript.
#[derive(Clone)]
pub struct FoldVerifierState {
    idx: usize,
    cur_rel: LinearRelation,
    cur_norm_spec: Option<ZkIncomingNormSpec>,
    per_level_s: Vec<f64>,
    fold_steps: Vec<FoldVerifyStepTimings>,
    pending_segments: Option<NormSegments>,
    token: Option<PreAbsorbedRelation>,
    tr: Transcript,
}

/// Root relation shape seen by a probing fold verifier (see [`probe_fold_verifier`]).
#[derive(Clone)]
pub struct FoldProbe {
    pub num_vars: usize,
    pub beta_l2: u64,
    pub schedule: Schedule,
}

enum DriverHook {
    /// Record the root relation shape and the schedule at entry, then stop.
    Probe(Option<Box<FoldProbe>>),
    /// Stop before the merge level and keep the state (see [`suspend_fold_verifier`]).
    SuspendAtMerge(Option<Box<FoldVerifierState>>),
}

thread_local! {
    static DRIVER_HOOK: std::cell::RefCell<Option<DriverHook>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` with the next fold verifier on this thread stopping at entry; returns the root
/// relation's shape and the schedule it would have run (the verification itself fails).
pub fn probe_fold_verifier<T>(f: impl FnOnce() -> T) -> Option<Box<FoldProbe>> {
    DRIVER_HOOK.with(|h| *h.borrow_mut() = Some(DriverHook::Probe(None)));
    let _ = f();
    match DRIVER_HOOK.with(|h| h.borrow_mut().take()) {
        Some(DriverHook::Probe(p)) => p,
        _ => None,
    }
}

/// Run `f` with the next fold verifier on this thread that carries a merge hook stopping right
/// before the merge; returns the state it reached (the verification itself fails), to be
/// continued by [`resume_fold_verifier`]. `None` if no verifier reached its merge level (for
/// example because an earlier check rejected).
pub fn suspend_fold_verifier<T>(f: impl FnOnce() -> T) -> Option<Box<FoldVerifierState>> {
    DRIVER_HOOK.with(|h| *h.borrow_mut() = Some(DriverHook::SuspendAtMerge(None)));
    let _ = f();
    match DRIVER_HOOK.with(|h| h.borrow_mut().take()) {
        Some(DriverHook::SuspendAtMerge(st)) => st,
        _ => None,
    }
}

/// Continue a suspended fold verifier (default challenge sampler) with its merge hook: the
/// remaining levels and the terminal, exactly as the uninterrupted verifier would run them.
pub(crate) fn resume_fold_verifier(
    state: FoldVerifierState,
    schedule: &Schedule,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
    merge: &ZkVerifierMerge<'_>,
) -> Option<ZkFoldsVerifierOutput> {
    if !schedule.is_valid_zk() || proofs.len() != schedule.levels.len() || state.idx != merge.after_level {
        return None;
    }
    verify_folds_zk_continue(schedule, state, proofs, terminal_proof, default_challenge_sampler, cache, threads, Some(merge), false)
        .map(|(out, _)| out)
}

/// Core chained HVZK fold + amortized terminal verifier replaying all non-terminal levels
/// (`1..=levels.len()`) and verifying the Level-7 proof under `TerminalMode::ZkAmortized`.
#[allow(clippy::too_many_arguments)]
fn verify_folds_zk_driver<C, S>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    incoming_norm0: &ZkIncomingNormSpec,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    tr: &mut Transcript,
    sampler: S,
    token: Option<PreAbsorbedRelation>,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
) -> Option<ZkFoldsVerifierOutput>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    if !schedule.is_valid_zk() || proofs.len() != schedule.levels.len() {
        return None;
    }
    let probed = DRIVER_HOOK.with(|h| match h.borrow_mut().as_mut() {
        Some(DriverHook::Probe(slot)) if slot.is_none() => {
            *slot = Some(Box::new(FoldProbe { num_vars: rel0.num_vars, beta_l2: rel0.beta_l2, schedule: schedule.clone() }));
            true
        }
        _ => false,
    });
    if probed {
        return None;
    }
    let n_levels = schedule.levels.len();
    let state = FoldVerifierState {
        idx: 0,
        cur_rel: rel0.clone(),
        cur_norm_spec: Some(*incoming_norm0),
        per_level_s: Vec::with_capacity(n_levels),
        fold_steps: Vec::with_capacity(n_levels),
        pending_segments: None,
        token,
        tr: tr.clone(),
    };
    let out = verify_folds_zk_continue(schedule, state, proofs, terminal_proof, sampler, cache, threads, merge, true)?;
    *tr = out.1;
    Some(out.0)
}

/// Fold levels `state.idx..` and the terminal of [`verify_folds_zk_driver`]; returns the output
/// and the final transcript. With `may_suspend` an armed [`suspend_fold_verifier`] stops it
/// before the merge level.
#[allow(clippy::too_many_arguments)]
fn verify_folds_zk_continue<C, S>(
    schedule: &Schedule,
    state: FoldVerifierState,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    mut sampler: S,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
    may_suspend: bool,
) -> Option<(ZkFoldsVerifierOutput, Transcript)>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
{
    let n_levels = schedule.levels.len();
    let FoldVerifierState {
        idx: start,
        mut cur_rel,
        mut cur_norm_spec,
        mut per_level_s,
        mut fold_steps,
        mut pending_segments,
        mut token,
        mut tr,
    } = state;
    let tr = &mut tr;
    for (idx, (lvl, proof)) in schedule.levels.iter().zip(proofs.iter()).enumerate().skip(start) {
        let mut segments = pending_segments.take();
        if let Some(mg) = merge.filter(|m| m.after_level == idx) {
            if segments.is_some() {
                return None;
            }
            if may_suspend {
                let suspended = DRIVER_HOOK.with(|h| match h.borrow_mut().as_mut() {
                    Some(DriverHook::SuspendAtMerge(slot)) if slot.is_none() => {
                        *slot = Some(Box::new(FoldVerifierState {
                            idx,
                            cur_rel: cur_rel.clone(),
                            cur_norm_spec,
                            per_level_s: per_level_s.clone(),
                            fold_steps: fold_steps.clone(),
                            pending_segments: None,
                            token,
                            tr: tr.clone(),
                        }));
                        true
                    }
                    _ => false,
                });
                if suspended {
                    return None;
                }
            }
            let sp = crate::vtime::span("merge");
            let (r2, sg) = (mg.apply)(&cur_rel, tr)?;
            sp.stop();
            cur_rel = r2;
            segments = Some(sg);
        }
        let norm_spec = cur_norm_spec?;
        crate::rel::record_matrix_specs(&cur_rel);
        if idx < 2 && crate::vtime::enabled() {
            // Counters (not seconds): public matrix entries and witness length of Levels 0-1.
            let (entries, n) = cur_rel.prg_entry_count();
            crate::vtime::add(if idx == 0 { "l0_count_prg" } else { "l1_count_prg" }, entries as f64);
            crate::vtime::add(if idx == 0 { "l0_count_n" } else { "l1_count_n" }, n as f64);
        }
        const LEVEL_LABELS: [&str; 10] = ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9"];
        let sp = crate::vtime::span(LEVEL_LABELS.get(idx).copied().unwrap_or("l10plus"));
        let binding = match token {
            Some(tok) => RelationBinding::PreAbsorbed(tok),
            None => RelationBinding::FullRelation { level_idx: (idx + 1) as u64 },
        };
        let mut st = FoldVerifyStepTimings::default();
        let out = verify_fold_zk_inner(
            &cur_rel,
            lvl,
            &norm_spec,
            proof,
            tr,
            &mut sampler,
            threads,
            binding,
            cache,
            Some(&mut st),
            segments.as_ref(),
        )?;
        sp.stop();
        if idx == 0 && crate::vtime::enabled() {
            crate::vtime::add("l0_jl_check", st.jl_check_s);
            crate::vtime::add("l0_jl_lifts", st.jl_lifts_s);
            crate::vtime::add("l0_agg", st.agg_s);
            crate::vtime::add("l0_next_rel", st.next_rel_s);
        }
        per_level_s.push(st.total_s);
        fold_steps.push(st);
        cur_rel = out.next_rel;
        cur_norm_spec = out.next_norm_spec;
        pending_segments = out.next_segments;
        if let Some(tok) = token {
            token = Some(tok.next_level());
        }
    }
    if pending_segments.is_some() {
        return None;
    }

    let (terminal_s, terminal_timings) = match schedule.terminal_mode {
        TerminalMode::ZkAmortized => {
            let zk_term = schedule.zk_terminal.as_ref()?;
            let term_binding = match token {
                Some(tok) => RelationBinding::PreAbsorbed(tok),
                None => RelationBinding::FullRelation { level_idx: (n_levels + 1) as u64 },
            };
            let t0 = Instant::now();
            let _sp = crate::vtime::span("terminal");
            let mut term_timings = ZkTerminalVerifyTimings::default();
            if !verify_terminal_zk_inner(
                &cur_rel,
                zk_term,
                terminal_proof,
                tr,
                threads,
                term_binding,
                cache,
                Some(&mut term_timings),
            ) {
                return None;
            }
            (t0.elapsed().as_secs_f64(), term_timings)
        }
        TerminalMode::Simultaneous => return None,
    };

    let out = ZkFoldsVerifierOutput {
        final_rel: cur_rel,
        final_norm_spec: cur_norm_spec,
        per_level_s,
        fold_steps,
        terminal_s,
        terminal_timings,
        next_token: token,
    };
    Some((out, tr.clone()))
}

/// Chained HVZK 7-level prover (levels 1..=6 + amortized Level-7 terminal) parameterized by an
/// arbitrary fold-level challenge sampler, RNG, and thread count.
#[allow(clippy::too_many_arguments)]
pub fn prove_folds_zk_with_sampler_threads<C, S, R>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    sampler: S,
    threads: usize,
) -> ZkFoldsProverOutput
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    prove_folds_zk_driver(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        sampler,
        None,
        threads,
    )
}

/// Chained HVZK 7-level prover using `default_challenge_sampler` and explicit thread count.
pub fn prove_folds_zk_with_threads<R: ZkRng>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
) -> ZkFoldsProverOutput {
    prove_folds_zk_with_sampler_threads(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        default_challenge_sampler,
        threads,
    )
}

/// Chained HVZK 7-level prover using `default_challenge_sampler` and default thread count.
pub fn prove_folds_zk<R: ZkRng>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
) -> ZkFoldsProverOutput {
    prove_folds_zk_with_threads(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        default_threads(),
    )
}

/// Fallible chained HVZK 7-level prover parameterized by an arbitrary fold-level challenge
/// sampler, RNG, and thread count.
#[allow(clippy::too_many_arguments)]
pub fn try_prove_folds_zk_with_sampler_threads<C, S, R>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    sampler: S,
    threads: usize,
) -> Result<ZkFoldsProverOutput, FoldProveError>
where
    C: FoldChallenge + Sync,
    S: FnMut(&mut Transcript) -> C,
    R: ZkRng,
{
    try_prove_folds_zk_driver(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        sampler,
        None,
        threads,
        None,
    )
}

/// Fallible chained HVZK 7-level prover using `default_challenge_sampler` and explicit threads.
pub fn try_prove_folds_zk_with_threads<R: ZkRng>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    threads: usize,
) -> Result<ZkFoldsProverOutput, FoldProveError> {
    try_prove_folds_zk_with_sampler_threads(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        default_challenge_sampler,
        threads,
    )
}

/// Crate-internal fallible chained HVZK 7-level prover using the `PreAbsorbedRelation` contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_prove_folds_zk_derived_with_threads<R: ZkRng>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    token: PreAbsorbedRelation,
    threads: usize,
) -> Result<ZkFoldsProverOutput, FoldProveError> {
    try_prove_folds_zk_driver(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        default_challenge_sampler,
        Some(token),
        threads,
        None,
    )
}

/// Derived ZK fold chain with a witness merge before one fold level (multi-hop tail merge).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_prove_folds_zk_derived_with_merge<R: ZkRng>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    token: PreAbsorbedRelation,
    threads: usize,
    merge: &ZkProverMerge<'_>,
) -> Result<ZkFoldsProverOutput, FoldProveError> {
    try_prove_folds_zk_driver(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        default_challenge_sampler,
        Some(token),
        threads,
        Some(merge),
    )
}

/// Verifier counterpart of [`try_prove_folds_zk_derived_with_merge`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_folds_zk_derived_with_merge(
    schedule: &Schedule,
    rel0: &LinearRelation,
    incoming_norm0: &ZkIncomingNormSpec,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    tr: &mut Transcript,
    token: PreAbsorbedRelation,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
    merge: &ZkVerifierMerge<'_>,
) -> Option<ZkFoldsVerifierOutput> {
    verify_folds_zk_driver(
        schedule,
        rel0,
        incoming_norm0,
        proofs,
        terminal_proof,
        tr,
        default_challenge_sampler,
        Some(token),
        cache,
        threads,
        Some(merge),
    )
}

/// Crate-internal chained HVZK 7-level prover using the `PreAbsorbedRelation` contract (for derived
/// compressed pipelines executing levels 1..=6 + amortized Level-7 terminal).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_folds_zk_derived_with_threads<R: ZkRng>(
    schedule: &Schedule,
    rel0: &LinearRelation,
    y0: Vec<[i16; D]>,
    incoming_norm0: &ZkIncomingNormSpec,
    norm_opening0: ZkNormMaskOpening,
    tr: &mut Transcript,
    rng: &mut R,
    token: PreAbsorbedRelation,
    threads: usize,
) -> ZkFoldsProverOutput {
    try_prove_folds_zk_derived_with_threads(
        schedule,
        rel0,
        y0,
        incoming_norm0,
        norm_opening0,
        tr,
        rng,
        token,
        threads,
    )
    .unwrap_or_else(|e| panic!("prove_folds_zk_derived aborted: {e}"))
}

/// Chained HVZK 7-level verifier using `default_challenge_sampler`, explicit thread count, and
/// optional precomputed [`PrgMatrixCache`].
#[allow(clippy::too_many_arguments)]
pub fn verify_folds_zk_with_threads_and_cache(
    schedule: &Schedule,
    rel0: &LinearRelation,
    incoming_norm0: &ZkIncomingNormSpec,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    tr: &mut Transcript,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> Option<ZkFoldsVerifierOutput> {
    verify_folds_zk_driver(
        schedule,
        rel0,
        incoming_norm0,
        proofs,
        terminal_proof,
        tr,
        default_challenge_sampler,
        None,
        cache,
        threads,
        None,
    )
}

/// Chained HVZK 7-level verifier using `default_challenge_sampler` and explicit thread count.
#[allow(clippy::too_many_arguments)]
pub fn verify_folds_zk_with_threads(
    schedule: &Schedule,
    rel0: &LinearRelation,
    incoming_norm0: &ZkIncomingNormSpec,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    tr: &mut Transcript,
    threads: usize,
) -> Option<ZkFoldsVerifierOutput> {
    verify_folds_zk_with_threads_and_cache(
        schedule,
        rel0,
        incoming_norm0,
        proofs,
        terminal_proof,
        tr,
        None,
        threads,
    )
}

/// Chained HVZK 7-level verifier using `default_challenge_sampler` and default thread count.
pub fn verify_folds_zk(
    schedule: &Schedule,
    rel0: &LinearRelation,
    incoming_norm0: &ZkIncomingNormSpec,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    tr: &mut Transcript,
) -> Option<ZkFoldsVerifierOutput> {
    verify_folds_zk_with_threads(
        schedule,
        rel0,
        incoming_norm0,
        proofs,
        terminal_proof,
        tr,
        default_threads(),
    )
}

/// Crate-internal chained HVZK 7-level verifier using the `PreAbsorbedRelation` contract and
/// optional matrix cache (for derived compressed pipelines verifying levels 1..=6 + Level 7).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_folds_zk_derived_with_threads_and_cache(
    schedule: &Schedule,
    rel0: &LinearRelation,
    incoming_norm0: &ZkIncomingNormSpec,
    proofs: &[ZkLevelProof],
    terminal_proof: &ZkTerminalProof,
    tr: &mut Transcript,
    token: PreAbsorbedRelation,
    cache: Option<&PrgMatrixCache>,
    threads: usize,
) -> Option<ZkFoldsVerifierOutput> {
    verify_folds_zk_driver(
        schedule,
        rel0,
        incoming_norm0,
        proofs,
        terminal_proof,
        tr,
        default_challenge_sampler,
        Some(token),
        cache,
        threads,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The NEON `phi_c` folding (chunked and flat) equals the per-chunk scalar challenge
    /// products for random, extreme (`0`, `1`, `P - 1`), all-`+-2` and all-zero challenges,
    /// across chunk counts, offsets and a flat input that ends inside the last chunk.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn fold_phi_c_neon_matches_scalar() {
        let mut st = 0xC0FF_EE00_8765_4321u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for &(r, m) in &[(1usize, 3usize), (5, 17), (31, 40), (40, 9), (4, 130)] {
            let chal: Vec<Challenge> = (0..r)
                .map(|i| {
                    Challenge(std::array::from_fn(|k| match i % 4 {
                        0 => ((next() % 5) as i8) - 2,
                        1 => if k % 2 == 0 { 2 } else { -2 },
                        2 => 0,
                        _ => [0i8, 1, -1, 2, -2, 0, 0][(k + i) % 7],
                    }))
                })
                .collect();
            let phi: Vec<Vec<Rq>> = (0..r)
                .map(|i| {
                    (0..m)
                        .map(|c| {
                            Rq(std::array::from_fn(|k| match (i + c + k) % 5 {
                                0 => F(0),
                                1 => F(P - 1),
                                2 => F(1),
                                _ => F::from_u64(next()),
                            }))
                        })
                        .collect()
                })
                .collect();
            let wins = phi_c_windows_neon(&chal).expect("small challenges");
            assert!(wins.iter().all(|w| w.len() % 2 == 0));
            for col_lo in [0usize, m / 2] {
                let mut want = vec![Rq::zero(); m - col_lo];
                for (i, c) in chal.iter().enumerate() {
                    for (j, dst) in want.iter_mut().enumerate() {
                        c.mac_rq_into_scalar(&phi[i][col_lo + j], &mut dst.0);
                    }
                }
                let mut got = vec![Rq::zero(); m - col_lo];
                // SAFETY: NEON is baseline on little-endian AArch64; every chunk has `m` columns.
                unsafe { fold_phi_c_chunks_neon(&phi, &wins, col_lo, &mut got) };
                assert!(got == want, "chunks r={r} m={m} col_lo={col_lo}");

                // Flat input truncated inside the last chunk.
                let flat: Vec<Rq> = phi.concat();
                let len = flat.len() - m / 3;
                let mut want_f = vec![Rq::zero(); m - col_lo];
                for (i, c) in chal.iter().enumerate() {
                    for (j, dst) in want_f.iter_mut().enumerate() {
                        if let Some(x) = flat[..len].get(i * m + col_lo + j) {
                            c.mac_rq_into_scalar(x, &mut dst.0);
                        }
                    }
                }
                let mut got_f = vec![Rq::zero(); m - col_lo];
                // SAFETY: NEON is baseline on little-endian AArch64.
                unsafe { fold_phi_c_flat_neon(&flat[..len], &wins, m, col_lo, &mut got_f) };
                assert!(got_f == want_f, "flat r={r} m={m} col_lo={col_lo}");
            }
        }
    }

    /// The AVX2 `phi_c` folding equals the per-chunk scalar challenge products for random,
    /// extreme (`0`, `1`, `P - 1`) and all-`+-2` challenges, across chunk counts and offsets.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fold_phi_c_chunks_avx2_matches_scalar() {
        if !crate::simd::avx2_allowed() {
            return;
        }
        let mut st = 0xC0FF_EE00_1234_5678u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for &(r, m) in &[(1usize, 3usize), (5, 17), (31, 40), (40, 9)] {
            let chal: Vec<Challenge> = (0..r)
                .map(|i| {
                    Challenge(std::array::from_fn(|k| match i % 3 {
                        0 => ((next() % 5) as i8) - 2,
                        1 => if k % 2 == 0 { 2 } else { -2 },
                        _ => [0i8, 1, -1, 2, -2, 0, 0][(k + i) % 7],
                    }))
                })
                .collect();
            let phi: Vec<Vec<Rq>> = (0..r)
                .map(|i| {
                    (0..m)
                        .map(|c| {
                            Rq(std::array::from_fn(|k| match (i + c + k) % 5 {
                                0 => F(0),
                                1 => F(P - 1),
                                2 => F(1),
                                _ => F::from_u64(next()),
                            }))
                        })
                        .collect()
                })
                .collect();
            let wins = phi_c_windows_avx2(&chal).expect("small challenges");
            for col_lo in [0usize, m / 2] {
                let mut want = vec![Rq::zero(); m - col_lo];
                for (i, c) in chal.iter().enumerate() {
                    for (j, dst) in want.iter_mut().enumerate() {
                        c.mac_rq_into_scalar(&phi[i][col_lo + j], &mut dst.0);
                    }
                }
                let mut got = vec![Rq::zero(); m - col_lo];
                // SAFETY: AVX2 checked above; every chunk has `m` columns.
                unsafe { fold_phi_c_chunks_avx2(&phi, &wins, col_lo, &mut got) };
                assert!(got == want, "r={r} m={m} col_lo={col_lo}");
            }
        }
    }
    use crate::field::P;
    use crate::greyhound::CHALLENGE_OP_NORM_MAX;

    fn test_level_params(
        r: usize,
        kappa_a: usize,
        kappa_b: usize,
        kappa_d: usize,
        seed_base: u64,
        split_base: Option<i64>,
        n_in: usize,
        beta_in: u64,
    ) -> LevelParams {
        let mut p = LevelParams::with_internal_digits(
            r,
            kappa_a,
            kappa_b,
            kappa_d,
            seed_base,
            seed_base + 1,
            seed_base + 2,
            split_base,
            0,
        );
        p.beta_out = p.deterministic_beta_out(n_in, beta_in, CHALLENGE_OP_NORM_MAX);
        p
    }

    #[test]
    fn honest_fold_prover_verifier_agree_and_witness_checks() {
        // 1. Dense relation with both ring rows and constant-term rows, non-multiple N, split z.
        let (rel, y) = LinearRelation::random_satisfiable(29, 4, 3, 256, 0x1001);
        assert!(rel.check_witness(&y));
        let params = test_level_params(4, 3, 2, 2, 0xA000, Some(1024), rel.num_vars, rel.beta_l2);

        let mut tr_p = Transcript::new(b"test-honest-fold");
        let (proof, next_rel_p, y_next) = prove_fold(&rel, &y, &params, &mut tr_p);
        assert_eq!(y_next.len(), params.next_witness_len(rel.num_vars));
        assert_eq!(next_rel_p.num_vars, y_next.len());
        assert_eq!(next_rel_p.rows.len(), params.next_row_count());
        assert!(next_rel_p.ct_rows.is_empty());
        assert!(next_rel_p.check_witness(&y_next));

        let mut tr_v = Transcript::new(b"test-honest-fold");
        let next_rel_v = verify_fold(&rel, &params, &proof, &mut tr_v)
            .expect("honest fold must verify");
        assert!(next_rel_p == next_rel_v, "prover and verifier derived different next relations");
        assert_eq!(proof.serialized_bytes(rel.beta_l2), params.expected_proof_bytes(rel.beta_l2));

        // 2. Optional unsplit response (split_base = None) with small witness fitting i16.
        let (rel_u, y_u) = LinearRelation::random_satisfiable(17, 3, 0, 16, 0x2002);
        let params_u = test_level_params(3, 2, 2, 2, 0xB000, None, rel_u.num_vars, rel_u.beta_l2);
        let mut tr_pu = Transcript::new(b"test-unsplit");
        let (proof_u, next_pu, y_next_u) = prove_fold(&rel_u, &y_u, &params_u, &mut tr_pu);
        assert_eq!(y_next_u.len(), params_u.next_witness_len(rel_u.num_vars));
        assert!(next_pu.check_witness(&y_next_u));
        let mut tr_vu = Transcript::new(b"test-unsplit");
        let next_vu = verify_fold(&rel_u, &params_u, &proof_u, &mut tr_vu)
            .expect("unsplit honest fold must verify");
        assert!(next_pu == next_vu);

        // 3. Custom pluggable challenge sampler closure (ternary challenges in {-1, 0, 1}).
        let custom_sampler = |tr: &mut Transcript| -> Challenge {
            tr.absorb_bytes(b"custom-ternary", b"draw");
            let mut xof = tr.clone_xof();
            let mut raw = [0u8; D];
            xof.squeeze(&mut raw);
            let mut coeffs = [0i8; D];
            for k in 0..D {
                coeffs[k] = match raw[k] & 3 {
                    1 => 1,
                    3 => -1,
                    _ => 0,
                };
            }
            let c = Challenge(coeffs);
            tr.absorb_raw(&c.to_transcript_bytes());
            c
        };
        let mut tr_pc = Transcript::new(b"test-custom-sampler");
        let (proof_c, next_pc, y_next_c) =
            prove_fold_with_sampler(&rel, &y, &params, &mut tr_pc, custom_sampler);
        assert!(next_pc.check_witness(&y_next_c));
        let mut tr_vc = Transcript::new(b"test-custom-sampler");
        let next_vc = verify_fold_with_sampler(&rel, &params, &proof_c, &mut tr_vc, custom_sampler)
            .expect("custom-sampler honest fold must verify");
        assert!(next_pc == next_vc);
    }

    #[test]
    fn three_fold_cascade_on_4000_vars_matches_formula() {
        let n0 = 4_000usize;
        let (rel0, y0) =
            LinearRelation::random_satisfiable_structured(n0, 6, 2, 0, 128, 0x4000_BEEF);
        assert!(rel0.check_witness(&y0));

        // 3-fold cascade schedule with base-2048 6-digit decomposition and split responses:
        // Level 1: N0=4000, r=12 -> m=334, N1 = 2*334 + 6*4*12 + 3*12*13 = 1424
        // Level 2: N1=1424, r=6  -> m=238, N2 = 2*238 + 6*4*6  + 3*6*7   = 746
        // Level 3: N2=746,  r=4  -> m=187, N3 = 2*187 + 6*4*4  + 3*4*5   = 530
        let schedule = [
            (12usize, 4usize, 2usize, 2usize, 2048i64, 1_424usize),
            (6usize, 4usize, 2usize, 2usize, 2048i64, 746usize),
            (4usize, 4usize, 2usize, 2usize, 1024i64, 530usize),
        ];

        let mut tr_p = Transcript::new(b"test-cascade-4000");
        let mut tr_v = Transcript::new(b"test-cascade-4000");
        let mut cur_rel_p = rel0.clone();
        let mut cur_rel_v = rel0;
        let mut cur_y = y0;

        for (lvl, &(r, ka, kb, kd, bz, expected_n)) in schedule.iter().enumerate() {
            let params = test_level_params(
                r,
                ka,
                kb,
                kd,
                0xC000 + (lvl as u64) * 16,
                Some(bz),
                cur_rel_p.num_vars,
                cur_rel_p.beta_l2,
            );
            assert_eq!(params.next_witness_len(cur_rel_p.num_vars), expected_n);

            let (proof, next_rel_p, next_y) = prove_fold(&cur_rel_p, &cur_y, &params, &mut tr_p);
            assert_eq!(next_y.len(), expected_n, "level {} length mismatch", lvl + 1);
            assert_eq!(next_rel_p.num_vars, expected_n);
            assert_eq!(next_rel_p.rows.len(), kb + kd + ka + 2);
            assert!(
                next_rel_p.check_witness(&next_y),
                "level {} witness failed check_witness",
                lvl + 1
            );

            let next_rel_v = verify_fold(&cur_rel_v, &params, &proof, &mut tr_v)
                .expect("cascade level must verify");
            assert!(
                next_rel_p == next_rel_v,
                "prover/verifier relation mismatch at level {}",
                lvl + 1
            );

            cur_rel_p = next_rel_p;
            cur_rel_v = next_rel_v;
            cur_y = next_y;
        }
        assert_eq!(cur_y.len(), 530);
    }

    #[test]
    fn soundness_smoke_violated_row_and_oversized_norm() {
        // 20 trials per check with `slow-tests`, 5 by default.
        let trials: u64 = if cfg!(feature = "slow-tests") { 20 } else { 5 };
        // Exact modular JL slack factor sqrt(128 / 27.37) = 2.16255711...
        let jl_slack = (128.0f64 / 27.37f64).sqrt();

        // A. Violating a single ring row (with norm still <= beta_l2) across random trials.
        for trial in 0..trials {
            let (mut rel, y) =
                LinearRelation::random_satisfiable(24, 4, 2, 128, 0x5000 + trial);
            assert!(rel.check_witness(&y));
            // Perturb one ring-row RHS so `y` satisfies the norm bound and all other rows,
            // but violates row `(trial % 4)`.
            let row_idx = (trial as usize) % rel.rows.len();
            rel.rows[row_idx].rhs.0[0] = rel.rows[row_idx].rhs.0[0].add(F::ONE);
            assert!(!rel.check_witness(&y));

            let params =
                test_level_params(3, 2, 2, 2, 0xD000 + trial * 8, Some(512), rel.num_vars, rel.beta_l2);
            let mut tr_p = Transcript::new(b"soundness-row");
            let mut tr_v = Transcript::new(b"soundness-row");
            if let Some((proof, next_rel, y_next)) = try_prove_fold(&rel, &y, &params, &mut tr_p) {
                if let Some(v_rel) = verify_fold(&rel, &params, &proof, &mut tr_v) {
                    assert!(next_rel == v_rel);
                    assert!(
                        !next_rel.check_witness(&y_next),
                        "trial {trial}: violated ring row unexpectedly produced valid next witness"
                    );
                }
            }
        }

        // B. Violating a constant-term row across random trials.
        for trial in 0..trials {
            let (mut rel, y) =
                LinearRelation::random_satisfiable(24, 3, 2, 128, 0x6000 + trial);
            let ct_idx = (trial as usize) % rel.ct_rows.len();
            rel.ct_rows[ct_idx].rhs = rel.ct_rows[ct_idx].rhs.add(F::ONE);
            assert!(!rel.check_witness(&y));

            let params =
                test_level_params(3, 2, 2, 2, 0xE000 + trial * 8, Some(512), rel.num_vars, rel.beta_l2);
            let mut tr_p = Transcript::new(b"soundness-ct-row");
            let mut tr_v = Transcript::new(b"soundness-ct-row");
            if let Some((proof, next_rel, y_next)) = try_prove_fold(&rel, &y, &params, &mut tr_p) {
                let verified = verify_fold(&rel, &params, &proof, &mut tr_v);
                assert!(
                    verified.is_none() || !next_rel.check_witness(&y_next),
                    "trial {trial}: violated ct row unexpectedly passed verification and next_rel"
                );
            }
        }

        // C. Witness exceeding beta_l2 by the JL slack factor across random trials.
        for trial in 0..trials {
            let (mut rel, y) =
                LinearRelation::random_satisfiable(24, 3, 0, 256, 0x7000 + trial);
            let true_norm = (jl::witness_l2_sq(&y) as f64).sqrt();
            // Choose beta_l2 strictly below ||y||_2 / jl_slack so ||y||_2 > jl_slack * beta_l2.
            rel.beta_l2 = (true_norm / (jl_slack * 1.02)).floor() as u64;
            assert!(true_norm > jl_slack * (rel.beta_l2 as f64));
            assert!(rel.check_linear_only(&y));
            assert!(!rel.check_witness(&y));

            let params =
                test_level_params(3, 2, 2, 2, 0xF000 + trial * 8, Some(1024), rel.num_vars, rel.beta_l2);
            let mut tr_p = Transcript::new(b"soundness-norm");
            let mut tr_v = Transcript::new(b"soundness-norm");
            if let Some((proof, next_rel, y_next)) = try_prove_fold(&rel, &y, &params, &mut tr_p) {
                let verified = verify_fold(&rel, &params, &proof, &mut tr_v);
                assert!(
                    verified.is_none() || !next_rel.check_witness(&y_next),
                    "trial {trial}: oversized witness unexpectedly survived JL + fold"
                );
            }
        }
    }

    #[test]
    fn tampering_every_proof_field_fails_verify_or_next_witness() {
        let (rel, y) = LinearRelation::random_satisfiable(25, 4, 2, 128, 0x9999);
        let params = test_level_params(4, 3, 2, 2, 0x8000, Some(512), rel.num_vars, rel.beta_l2);
        let mut tr_p = Transcript::new(b"tamper-domain");
        let (proof, next_rel, y_next) = prove_fold(&rel, &y, &params, &mut tr_p);
        assert!(next_rel.check_witness(&y_next));

        let check_tampered = |bad_proof: &LevelProof, must_reject_verify: bool, label: &str| {
            let mut tr_v = Transcript::new(b"tamper-domain");
            match verify_fold(&rel, &params, bad_proof, &mut tr_v) {
                None => {}
                Some(bad_next) => {
                    assert!(
                        !must_reject_verify,
                        "{label}: verify_fold should have returned None"
                    );
                    assert!(
                        !bad_next.check_witness(&y_next),
                        "{label}: tampered proof yielded a next relation satisfied by honest y_next"
                    );
                }
            }
        };

        // 1. Nonces (both maps)
        for iota in 0..JL_MAPS {
            let mut p = proof.clone();
            p.nonces[iota] = p.nonces[iota].wrapping_add(1);
            check_tampered(&p, false, "tampered nonce");
        }

        // 2. u1: value tamper, length tamper, non-canonical coefficient
        {
            let mut p = proof.clone();
            p.u1[0].0[0] = p.u1[0].0[0].add(F::ONE);
            check_tampered(&p, false, "tampered u1 value");
        }
        {
            let mut p = proof.clone();
            p.u1.pop();
            check_tampered(&p, true, "short u1");
        }
        {
            let mut p = proof.clone();
            p.u1[0].0[3] = F(P);
            check_tampered(&p, true, "non-canonical u1");
        }

        // 3. p_jl: coordinate tamper and extreme overflow attempt on both maps
        for iota in 0..JL_MAPS {
            let mut p = proof.clone();
            p.p_jl[iota][0] += 1;
            check_tampered(&p, true, "tampered p_jl coord");

            let mut p_big = proof.clone();
            p_big.p_jl[iota][5] = i64::MAX;
            check_tampered(&p_big, true, "overflow p_jl coord");
        }

        // 4. b_lifts: constant term tamper (must reject), non-constant coeff tamper, non-canonical
        for k in 0..JL_LIFTS {
            let mut p_ct = proof.clone();
            p_ct.b_lifts[k].0[0] = p_ct.b_lifts[k].0[0].add(F::ONE);
            check_tampered(&p_ct, true, "tampered b_lifts constant term");

            let mut p_hi = proof.clone();
            p_hi.b_lifts[k].0[7] = p_hi.b_lifts[k].0[7].add(F::ONE);
            check_tampered(&p_hi, false, "tampered b_lifts non-constant coeff");

            let mut p_nc = proof.clone();
            p_nc.b_lifts[k].0[9] = F(P);
            check_tampered(&p_nc, true, "non-canonical b_lifts");
        }

        // 5. u2: value tamper, length tamper, non-canonical coefficient
        {
            let mut p = proof.clone();
            p.u2[0].0[0] = p.u2[0].0[0].add(F::ONE);
            check_tampered(&p, false, "tampered u2 value");
        }
        {
            let mut p = proof.clone();
            p.u2.pop();
            check_tampered(&p, true, "short u2");
        }
        {
            let mut p = proof.clone();
            p.u2[0].0[11] = F(P);
            check_tampered(&p, true, "non-canonical u2");
        }
    }

    #[test]
    fn frozen_level_proof_byte_accounting_and_cascade() {
        // Each tuple: (name, n0, beta0, [(r, kappa_a, kappa_b, kappa_d, split_base, expected_n_out, expected_beta_out, expected_bytes); 5], expected_5fold_total)
        type LevelSpec = (usize, usize, usize, usize, i64, usize, u64, usize);
        let profiles: &[(&str, usize, u64, [LevelSpec; 5], usize)] = &[
            (
                "HC_CROP",
                38_400,
                439_766,
                [
                    (26, 19, 6, 6, 2048, 8_024, 622_160, 9_218),
                    (11, 18, 6, 6, 2048, 3_044, 373_399, 9_218),
                    (7, 18, 5, 5, 2048, 1_794, 285_804, 8_194),
                    (5, 17, 5, 5, 1024, 1_318, 200_708, 8_130),
                    (3, 16, 5, 5, 1024, 1_204, 160_666, 8_130),
                ],
                42_890,
            ),
            (
                "AC_CROP",
                46_656,
                449_501,
                [
                    (28, 19, 6, 6, 2048, 8_962, 656_917, 9_218),
                    (12, 18, 6, 6, 2048, 3_258, 388_485, 9_218),
                    (7, 18, 5, 5, 2048, 1_856, 289_446, 8_194),
                    (5, 17, 5, 5, 1024, 1_344, 201_269, 8_130),
                    (3, 16, 5, 5, 1024, 1_220, 161_085, 8_130),
                ],
                42_890,
            ),
            (
                "HC_GRAYSCALE",
                102_024,
                477_528,
                [
                    (34, 19, 6, 6, 2048, 13_448, 790_173, 9_218),
                    (14, 19, 6, 6, 2048, 4_148, 438_251, 9_282),
                    (8, 18, 6, 6, 2048, 2_118, 310_246, 9_218),
                    (5, 17, 5, 5, 1024, 1_448, 203_532, 8_130),
                    (3, 16, 5, 5, 1024, 1_290, 162_903, 8_130),
                ],
                43_978,
            ),
            (
                "AC_GRAYSCALE",
                110_280,
                486_508,
                [
                    (36, 19, 6, 6, 2048, 14_228, 815_946, 9_218),
                    (14, 19, 6, 6, 2048, 4_260, 442_632, 9_282),
                    (8, 18, 6, 6, 2048, 2_146, 311_766, 9_218),
                    (5, 17, 5, 5, 1024, 1_460, 203_787, 8_130),
                    (3, 16, 5, 5, 1024, 1_298, 163_110, 8_130),
                ],
                43_978,
            ),
            (
                "HC_BOXBLUR_RGB",
                130_080,
                474_413,
                [
                    (38, 20, 6, 6, 2048, 15_854, 860_949, 9_218),
                    (15, 19, 6, 6, 2048, 4_544, 458_773, 9_282),
                    (8, 18, 6, 6, 2048, 2_216, 315_542, 9_218),
                    (5, 17, 5, 5, 1024, 1_488, 204_383, 8_130),
                    (3, 16, 5, 5, 1024, 1_316, 163_574, 8_130),
                ],
                43_978,
            ),
            (
                "HC_RESIZE_1080P",
                90_320,
                464_084,
                [
                    (32, 19, 6, 6, 2048, 12_462, 759_345, 9_218),
                    (13, 19, 6, 6, 2048, 3_946, 424_854, 9_282),
                    (7, 18, 6, 6, 2048, 2_052, 300_652, 9_218),
                    (5, 17, 5, 5, 1024, 1_422, 202_945, 8_130),
                    (3, 16, 5, 5, 1024, 1_272, 162_438, 8_130),
                ],
                43_978,
            ),
            (
                "HC_CROP_12MP",
                25_856,
                317_758,
                [
                    (22, 19, 6, 6, 2048, 6_378, 554_325, 9_154),
                    (10, 18, 6, 6, 2048, 2_686, 350_989, 9_218),
                    (6, 18, 5, 5, 2048, 1_670, 272_069, 8_130),
                    (5, 17, 5, 5, 1024, 1_268, 199_593, 8_130),
                    (3, 16, 5, 5, 1024, 1_170, 159_773, 8_130),
                ],
                42_762,
            ),
            (
                "HC_GRAYSCALE_12MP",
                66_712,
                357_307,
                [
                    (29, 19, 6, 6, 2048, 10_518, 700_038, 9_154),
                    (12, 19, 6, 6, 2048, 3_590, 404_777, 9_218),
                    (7, 18, 6, 6, 2048, 1_950, 294_871, 9_218),
                    (5, 17, 5, 5, 1024, 1_380, 202_045, 8_130),
                    (3, 16, 5, 5, 1024, 1_244, 161_711, 8_130),
                ],
                43_850,
            ),
            (
                "HC_BOXBLUR_12MP",
                79_904,
                353_910,
                [
                    (31, 19, 6, 6, 2048, 11_666, 736_416, 9_154),
                    (13, 19, 6, 6, 2048, 3_824, 419_916, 9_218),
                    (7, 18, 6, 6, 2048, 2_018, 298_740, 9_218),
                    (5, 17, 5, 5, 1024, 1_408, 202_645, 8_130),
                    (3, 16, 5, 5, 1024, 1_264, 162_230, 8_130),
                ],
                43_850,
            ),
            (
                "HC_RESIZE_1080P_12MP",
                77_776,
                350_642,
                [
                    (30, 19, 6, 6, 2048, 11_396, 725_462, 9_154),
                    (13, 19, 6, 6, 2048, 3_782, 418_191, 9_218),
                    (7, 18, 6, 6, 2048, 2_006, 298_063, 9_218),
                    (5, 17, 5, 5, 1024, 1_404, 202_559, 8_130),
                    (3, 16, 5, 5, 1024, 1_260, 162_126, 8_130),
                ],
                43_850,
            ),
        ];

        for &(name, n0, beta0, levels, expected_total) in profiles {
            let mut n_cur = n0;
            let mut beta_cur = beta0;
            let mut total_bytes = 0usize;

            for (idx, &(r, ka, kb, kd, bz, exp_n, exp_beta, exp_bytes)) in levels.iter().enumerate()
            {
                let p = LevelParams::with_internal_digits(
                    r,
                    ka,
                    kb,
                    kd,
                    1,
                    2,
                    3,
                    Some(bz),
                    exp_beta,
                );
                assert_eq!(
                    p.next_witness_len(n_cur),
                    exp_n,
                    "{name} fold {}: witness length mismatch",
                    idx + 1
                );
                assert_eq!(
                    p.deterministic_beta_out(n_cur, beta_cur, 27),
                    exp_beta,
                    "{name} fold {}: deterministic_beta_out mismatch",
                    idx + 1
                );
                let got_bytes = p.expected_proof_bytes(beta_cur);
                assert_eq!(
                    got_bytes,
                    exp_bytes,
                    "{name} fold {}: byte count mismatch",
                    idx + 1
                );
                // Also verify our LevelProof::serialized_bytes agrees with LevelParams.
                let dummy = LevelProof {
                    nonces: [0, 0],
                    u1: vec![Rq::zero(); kb],
                    p_jl: [[0i64; JL_ROWS]; JL_MAPS],
                    b_lifts: [Rq::zero(); JL_LIFTS],
                    u2: vec![Rq::zero(); kd],
                };
                assert_eq!(dummy.serialized_bytes(beta_cur), exp_bytes);

                total_bytes += got_bytes;
                n_cur = exp_n;
                beta_cur = exp_beta;
            }
            assert_eq!(total_bytes, expected_total, "{name}: 5-fold total byte mismatch");
        }
    }

    #[test]
    fn multithreaded_fold_and_chained_schedule_driver() {
        // 1. Frozen HC_CROP 30 MP Schedule matches exact cascade lengths, beta_out, and 42,890 B.
        let pp_seed = [0x17u8; 32];
        let sched_30mp = Schedule::hc_crop_30mp(&pp_seed);
        assert_eq!(sched_30mp.levels.len(), 5);
        assert_eq!(sched_30mp.final_witness_len(38_400), 1_230);
        assert_eq!(sched_30mp.final_beta(439_766), 164_012);
        assert_eq!(sched_30mp.expected_folds_bytes(439_766), 42_890);

        // 1b. Certified 12 MP / Downscale2x schedules match exact cascade lengths, beta_out, folds, and terminal bounds.
        let cases_12mp: [(&str, Schedule, usize, u64, usize, u64, usize, usize); 7] = [
            ("hc_crop_12mp", Schedule::hc_crop_12mp(&pp_seed), 25_856, 317_758, 1_194, 163_086, 42_762, 79_586),
            ("hc_grayscale_12mp", Schedule::hc_grayscale_12mp(&pp_seed), 66_712, 357_307, 1_266, 164_934, 43_850, 81_986),
            ("hc_boxblur_12mp", Schedule::hc_boxblur_12mp(&pp_seed), 79_904, 353_910, 1_294, 165_647, 43_914, 82_786),
            ("hc_resize_1080p_12mp", Schedule::hc_resize_1080p_12mp(&pp_seed), 77_776, 350_642, 1_292, 165_596, 43_850, 82_786),
            ("hc_downscale2x_30mp", Schedule::hc_downscale2x_30mp(&pp_seed), 67_856, 416_321, 1_258, 164_730, 43_914, 81_666),
            ("hc_downscale2x_12mp", Schedule::hc_downscale2x_12mp(&pp_seed), 44_688, 335_452, 1_222, 163_807, 43_850, 80_546),
            ("hc_downscale2x_3mp", Schedule::hc_downscale2x_3mp(&pp_seed), 30_048, 214_392, 1_190, 162_983, 43_786, 79_426),
        ];
        for (label, sched, n0, b0, exp_n5, exp_b5, exp_folds, exp_term) in cases_12mp {
            assert_eq!(sched.levels.len(), 5, "{label}");
            assert_eq!(sched.final_witness_len(n0), exp_n5, "{label}");
            assert_eq!(sched.final_beta(b0), exp_b5, "{label}");
            assert_eq!(sched.expected_folds_bytes(b0), exp_folds, "{label}");
            assert_eq!(sched.expected_terminal_bytes(n0, b0), exp_term, "{label}");
            assert_eq!(sched.expected_stage2_bytes(n0, b0), exp_folds + exp_term, "{label}");
            let (exp_bt2, exp_btinf) =
                TerminalParams::deterministic_bounds(sched.terminal.r_term, exp_b5, 1024);
            assert_eq!(sched.terminal.beta_term_2, exp_bt2, "{label}");
            assert_eq!(sched.terminal.beta_term_inf, exp_btinf, "{label}");
        }

        // 2. Bit-identical multithreaded fold across thread counts 1, 2, 4.
        let (rel_mt, y_mt) =
            LinearRelation::random_satisfiable_structured(320, 4, 2, 0, 128, 0x3333_7777);
        let p_mt = test_level_params(5, 4, 3, 3, 0x7700, Some(2048), rel_mt.num_vars, rel_mt.beta_l2);
        let mut tr1 = Transcript::new(b"mt-fold-test");
        let (proof1, next1, y_next1) = prove_fold_with_threads(&rel_mt, &y_mt, &p_mt, &mut tr1, 1);
        for th in [2usize, 4] {
            let mut tr_t = Transcript::new(b"mt-fold-test");
            let (proof_t, next_t, y_next_t) =
                prove_fold_with_threads(&rel_mt, &y_mt, &p_mt, &mut tr_t, th);
            assert!(proof_t == proof1, "proof mismatch at threads={th}");
            assert!(next_t == next1, "next_rel mismatch at threads={th}");
            assert_eq!(y_next_t, y_next1, "y_next mismatch at threads={th}");

            let mut tr_v = Transcript::new(b"mt-fold-test");
            let v_rel = verify_fold_with_threads(&rel_mt, &p_mt, &proof1, &mut tr_v, th)
                .expect("multithreaded verify_fold must pass");
            assert!(v_rel == next1);
        }

        // 3. Chained recursion driver on a scaled-down small schedule (N_0 = 2,000).
        let (rel0, y0) =
            LinearRelation::random_satisfiable_structured(2_000, 4, 2, 0, 128, 0x8888_9999);
        assert!(rel0.check_witness(&y0));
        let sched = Schedule::insecure_test_schedule(rel0.num_vars, rel0.beta_l2, &pp_seed, 3);
        assert!(!sched.levels.is_empty());
        assert!(sched.final_witness_len(rel0.num_vars) < rel0.num_vars);

        let mut tr_p = Transcript::new(b"chained-folds-driver");
        let (proofs, final_rel_p, final_y) = prove_folds(&sched, &rel0, y0, &mut tr_p);
        assert_eq!(proofs.len(), sched.levels.len());
        assert_eq!(final_y.len(), sched.final_witness_len(rel0.num_vars));
        assert!(final_rel_p.check_witness(&final_y));

        let mut tr_v = Transcript::new(b"chained-folds-driver");
        let final_rel_v = verify_folds(&sched, &rel0, &proofs, &mut tr_v)
            .expect("chained verify_folds must succeed");
        assert!(final_rel_p == final_rel_v);
        assert!(final_rel_v.check_witness(&final_y));
    }

    #[test]
    fn terminal_simultaneous_complete_and_tamper_rejected() {
        let pp_seed = [0x99u8; 32];

        // 1. Frozen 30 MP honest-camera crop simultaneous terminal size:
        //    79,906 B (Stage-2 total 122,796 B; + 7,744 B header = 130,540 B).
        let sched_sim = Schedule::hc_crop_30mp(&pp_seed);
        assert_eq!(sched_sim.expected_terminal_bytes(38_400, 439_766), 80_706);
        assert_eq!(sched_sim.expected_stage2_bytes(38_400, 439_766), 123_596);

        // 2. Completeness and per-field tamper rejection on a real chained fold + terminal.
        let (rel0, y0) =
            LinearRelation::random_satisfiable_structured(300, 4, 2, 0, 256, 0xABCD_1234);
        assert!(rel0.check_witness(&y0));

        let sched = Schedule::insecure_test_schedule(rel0.num_vars, rel0.beta_l2, &pp_seed, 2);
        let mut tr_p = Transcript::new(b"term-test");
        let (fold_proofs, final_rel_p, final_y) =
            prove_folds(&sched, &rel0, y0.clone(), &mut tr_p);
        let term_proof = prove_terminal(&final_rel_p, &final_y, &sched.terminal, &mut tr_p);

        assert_eq!(
            term_proof.serialized_bytes(&sched.terminal, final_rel_p.beta_l2),
            sched.terminal.expected_proof_bytes(final_rel_p.num_vars, final_rel_p.beta_l2)
        );
        assert_eq!(term_proof.h_polys.len(), 15);

        // Honest verification succeeds.
        let mut tr_v = Transcript::new(b"term-test");
        let final_rel_v = verify_folds(&sched, &rel0, &fold_proofs, &mut tr_v)
            .expect("folds must verify");
        assert!(final_rel_p == final_rel_v);
        let tr_term_base = tr_v.clone();
        assert!(verify_terminal(&final_rel_v, &sched.terminal, &term_proof, &mut tr_v));

        let check_reject = |bad: &TerminalProof, label: &str| {
            let mut tr_bad = tr_term_base.clone();
            assert!(
                !verify_terminal(&final_rel_v, &sched.terminal, bad, &mut tr_bad),
                "{label}: verify_terminal must reject"
            );
        };

        // Tamper t_term (value, length, non-canonical)
        {
            let mut b = term_proof.clone();
            b.t_term[2][1].0[5] = b.t_term[2][1].0[5].add(F::ONE);
            check_reject(&b, "t_term value");
        }
        {
            let mut b = term_proof.clone();
            b.t_term.pop();
            check_reject(&b, "t_term short");
        }
        {
            let mut b = term_proof.clone();
            b.t_term[0][0].0[0] = F(P);
            check_reject(&b, "t_term non-canonical");
        }
        // Tamper nonces and p_jl
        {
            let mut b = term_proof.clone();
            b.nonces[0] = b.nonces[0].wrapping_add(1);
            check_reject(&b, "nonce 0");
        }
        {
            let mut b = term_proof.clone();
            b.p_jl[1][3] += 1;
            check_reject(&b, "p_jl[1][3]");
        }
        // Tamper b_lifts (ct and non-ct)
        {
            let mut b = term_proof.clone();
            b.b_lifts[1].0[0] = b.b_lifts[1].0[0].add(F::ONE);
            check_reject(&b, "b_lifts ct");
        }
        {
            let mut b = term_proof.clone();
            b.b_lifts[2].0[9] = b.b_lifts[2].0[9].add(F::ONE);
            check_reject(&b, "b_lifts non-ct");
        }
        // Tamper h_polys (diagonal, off-diagonal, length, non-canonical)
        {
            let mut b = term_proof.clone();
            b.h_polys[0].0[0] = b.h_polys[0].0[0].add(F::ONE);
            check_reject(&b, "h_polys[0]");
        }
        {
            let mut b = term_proof.clone();
            let idx = b.h_polys.len() - 1;
            b.h_polys[idx].0[3] = b.h_polys[idx].0[3].add(F::ONE);
            check_reject(&b, "h_polys last");
        }
        {
            let mut b = term_proof.clone();
            b.h_polys.pop();
            check_reject(&b, "h_polys short");
        }
        // Tamper z_term (single coeff, infinity overflow, wrong length)
        {
            let mut b = term_proof.clone();
            b.z_term[0][7] += 1;
            check_reject(&b, "z_term linear");
        }
        {
            let mut b = term_proof.clone();
            b.z_term[0][0] = (sched.terminal.beta_term_inf as i64) + 1;
            check_reject(&b, "z_term inf norm");
        }
        {
            let mut b = term_proof.clone();
            b.z_term.pop();
            check_reject(&b, "z_term short");
        }
    }

    #[test]
    fn rejects_adaptive_two_zero_row_rhs_forgery_and_row_term_mutations() {
        // 1. Construct a satisfiable incoming relation with two zero linear forms and RHS (0, 0).
        let n = 16usize;
        let zero_y = vec![[0i16; D]; n];
        let zero_row = || LinearRow::dense(vec![Rq::zero(); n], Rq::zero());
        let rel_zero = LinearRelation {
            num_vars: n,
            beta_l2: 128,
            rows: vec![zero_row(), zero_row()],
            ct_rows: Vec::new(),
        };
        assert!(rel_zero.check_witness(&zero_y));

        // 1a. Non-terminal fold + terminal chain attack: prove on (0, 0), extract (alpha0, alpha1)
        //     from the exact transcript, then present the SAME proof for impossible RHS (alpha1, -alpha0).
        let params = test_level_params(2, 4, 3, 3, 0xC200, Some(1024), n, rel_zero.beta_l2);
        let term_after_fold = TerminalParams {
            r_term: 2,
            kappa_term: 4,
            seed_a: 0xC201,
            beta_term_2: 100_000,
            beta_term_inf: 10_000,
        };
        let mut tr_p = Transcript::new(b"adaptive-zero-row-fold");
        let (proof, next_rel_p, y_next) = prove_fold(&rel_zero, &zero_y, &params, &mut tr_p);
        assert!(next_rel_p.check_witness(&y_next));
        let term_after_proof =
            prove_terminal(&next_rel_p, &y_next, &term_after_fold, &mut tr_p);

        // Sanity: honest verification succeeds on rel_zero.
        let mut tr_ok = Transcript::new(b"adaptive-zero-row-fold");
        let next_rel_ok = verify_fold(&rel_zero, &params, &proof, &mut tr_ok)
            .expect("honest verify_fold must succeed");
        assert!(next_rel_ok == next_rel_p);
        assert!(verify_terminal(&next_rel_ok, &term_after_fold, &term_after_proof, &mut tr_ok));

        // Replay the transcript up to alpha to extract (alpha0, alpha1).
        let mut tr_rep = Transcript::new(b"adaptive-zero-row-fold");
        absorb_level_header(
            &mut tr_rep,
            &rel_zero,
            &params,
            RelationBinding::FullRelation { level_idx: 0 },
        );
        absorb_rq_slice(&mut tr_rep, b"fold-u1", &proof.u1);
        let _ = squeeze_seed32(&mut tr_rep, b"jl-seed-0");
        let _ = squeeze_seed32(&mut tr_rep, b"jl-seed-1");
        absorb_jl_pair(&mut tr_rep, proof.nonces, &proof.p_jl);
        let _ = squeeze_omegas(&mut tr_rep);
        let _ = squeeze_ct_weights(&mut tr_rep, 0);
        absorb_rq_slice(&mut tr_rep, b"fold-b-lifts", &proof.b_lifts);
        let alpha = squeeze_rq_vec(&mut tr_rep, b"fold-alpha", 2 + JL_LIFTS);
        assert!(alpha[0] != Rq::zero() || alpha[1] != Rq::zero());

        let mut rel_forged = rel_zero.clone();
        rel_forged.rows[0].rhs = alpha[1];
        rel_forged.rows[1].rhs = neg_rq(&alpha[0]);
        assert!(!rel_forged.check_witness(&zero_y));
        assert_ne!(rel_forged.canonical_digest(), rel_zero.canonical_digest());

        let mut tr_forged = Transcript::new(b"adaptive-zero-row-fold");
        if let Some(next_rel_forged) = verify_fold(&rel_forged, &params, &proof, &mut tr_forged) {
            // Because rel_forged.canonical_digest() differs, alpha' != alpha, so b_agg' != 0,
            // next_rel_forged != next_rel_p, y_next fails next_rel_forged, and terminal rejects.
            assert!(next_rel_forged != next_rel_p);
            assert!(
                !next_rel_forged.check_witness(&y_next),
                "forged RHS must not yield a next relation satisfied by the zero-relation witness"
            );
            assert!(
                !verify_terminal(&next_rel_forged, &term_after_fold, &term_after_proof, &mut tr_forged),
                "end-to-end fold+terminal must reject the adaptive (alpha1, -alpha0) RHS forgery"
            );
        }

        // 1b. Terminal level attack.
        {
            let term_params = TerminalParams {
                r_term: 2,
                kappa_term: 4,
                seed_a: 0xC299,
                beta_term_2: 10_000,
                beta_term_inf: 1_000,
            };
            let mut tr_tp = Transcript::new(b"adaptive-zero-row-term");
            let term_proof = prove_terminal(&rel_zero, &zero_y, &term_params, &mut tr_tp);

            let mut tr_tok = Transcript::new(b"adaptive-zero-row-term");
            assert!(verify_terminal(&rel_zero, &term_params, &term_proof, &mut tr_tok));

            let mut tr_trep = Transcript::new(b"adaptive-zero-row-term");
            absorb_terminal_header(
                &mut tr_trep,
                &rel_zero,
                &term_params,
                RelationBinding::FullRelation { level_idx: 0 },
            );
            absorb_t_term(&mut tr_trep, &term_proof.t_term);
            let _ = squeeze_seed32(&mut tr_trep, b"jl-seed-0");
            let _ = squeeze_seed32(&mut tr_trep, b"jl-seed-1");
            absorb_jl_pair(&mut tr_trep, term_proof.nonces, &term_proof.p_jl);
            let _ = squeeze_omegas(&mut tr_trep);
            let _ = squeeze_ct_weights(&mut tr_trep, 0);
            absorb_rq_slice(&mut tr_trep, b"fold-b-lifts", &term_proof.b_lifts);
            let alpha_t = squeeze_rq_vec(&mut tr_trep, b"fold-alpha", 2 + JL_LIFTS);
            assert!(alpha_t[0] != Rq::zero() || alpha_t[1] != Rq::zero());

            let mut rel_t_forged = rel_zero.clone();
            rel_t_forged.rows[0].rhs = alpha_t[1];
            rel_t_forged.rows[1].rhs = neg_rq(&alpha_t[0]);
            let mut tr_tforged = Transcript::new(b"adaptive-zero-row-term");
            assert!(
                !verify_terminal(&rel_t_forged, &term_params, &term_proof, &mut tr_tforged),
                "verify_terminal must reject the adaptive (alpha1, -alpha0) RHS forgery"
            );
        }

        // 2. Structured row parameter / ct_row mutations change the canonical relation digest
        //    and cause standalone verify_fold to reject a proof for the unmutated relation.
        let (rel_s, y_s) =
            LinearRelation::random_satisfiable_structured(32, 2, 2, 1, 64, 0xC255_1234);
        let p_s = test_level_params(4, 3, 2, 2, 0xC266, Some(1024), rel_s.num_vars, rel_s.beta_l2);
        let mut tr_sp = Transcript::new(b"mutated-rel-fold");
        let (proof_s, _, _) = prove_fold(&rel_s, &y_s, &p_s, &mut tr_sp);

        // Mutate PRG matrix seed.
        {
            let mut bad = rel_s.clone();
            if let RowTerm::PrgMatrixRow { seed, .. } = &mut bad.rows[0].terms[0] {
                *seed ^= 1;
            }
            assert_ne!(bad.canonical_digest(), rel_s.canonical_digest());
            let mut tr_v = Transcript::new(b"mutated-rel-fold");
            assert!(verify_fold(&bad, &p_s, &proof_s, &mut tr_v).is_none());
        }
        // Mutate dense coefficient.
        {
            let mut bad = rel_s.clone();
            if let RowTerm::DenseScaled { coeffs, .. } = &mut bad.rows[2].terms[0] {
                coeffs[0].0[0] = coeffs[0].0[0].add(F::ONE);
            }
            assert_ne!(bad.canonical_digest(), rel_s.canonical_digest());
            let mut tr_v = Transcript::new(b"mutated-rel-fold");
            assert!(verify_fold(&bad, &p_s, &proof_s, &mut tr_v).is_none());
        }
        // Mutate ct_row RHS.
        {
            let mut bad = rel_s.clone();
            bad.ct_rows[0].rhs = bad.ct_rows[0].rhs.add(F::ONE);
            assert_ne!(bad.canonical_digest(), rel_s.canonical_digest());
            let mut tr_v = Transcript::new(b"mutated-rel-fold");
            assert!(verify_fold(&bad, &p_s, &proof_s, &mut tr_v).is_none());
        }
    }

    #[test]
    fn rejects_vacuous_rank_zero_forgery_and_invalid_params() {
        // Construct an unsatisfiable incoming relation `<0, y> == 1` (`b_agg != 0`).
        let n = 16usize;
        let rel_unsat = LinearRelation {
            num_vars: n,
            beta_l2: 128,
            rows: vec![LinearRow::dense(vec![Rq::zero(); n], rq_one())],
            ct_rows: Vec::new(),
        };
        assert!(!rel_unsat.check_witness(&vec![[0i16; D]; n]));

        // Rank-zero forgery: r=2, kappa_a=kappa_b=kappa_d=0, 6-digit internal decomp, ample beta_out,
        // empty u1/u2, zero projections/lifts. Must be rejected immediately by verify_fold.
        let forged_lvl = LevelParams::with_internal_digits(2, 0, 0, 0, 1, 2, 3, Some(2048), 622_160);
        assert!(!forged_lvl.is_valid());
        let forged_proof = LevelProof {
            nonces: [0, 0],
            u1: Vec::new(),
            p_jl: [[0i64; JL_ROWS]; JL_MAPS],
            b_lifts: [Rq::zero(); JL_LIFTS],
            u2: Vec::new(),
        };
        let mut tr = Transcript::new(b"rank-zero-forgery");
        assert!(verify_fold(&rel_unsat, &forged_lvl, &forged_proof, &mut tr).is_none());

        // Each individual vacuous field must also fail is_valid and verify_fold.
        let base_lvl = LevelParams::with_internal_digits(2, 4, 3, 3, 1, 2, 3, Some(2048), 622_160);
        assert!(base_lvl.is_valid());
        for bad in [
            LevelParams { kappa_a: 0, ..base_lvl.clone() },
            LevelParams { kappa_b: 0, ..base_lvl.clone() },
            LevelParams { kappa_d: 0, ..base_lvl.clone() },
            LevelParams { r: 0, ..base_lvl.clone() },
            LevelParams { beta_out: 0, ..base_lvl.clone() },
            LevelParams { digits: 2, digit_log_base: 8, ..base_lvl.clone() },
            LevelParams { split_base: Some(1), ..base_lvl.clone() },
        ] {
            assert!(!bad.is_valid());
            let mut tr_b = Transcript::new(b"vacuous-lvl");
            assert!(verify_fold(&rel_unsat, &bad, &forged_proof, &mut tr_b).is_none());
        }

        // Terminal rank-zero and vacuous-bound rejection.
        let base_term = TerminalParams {
            r_term: 2,
            kappa_term: 4,
            seed_a: 9,
            beta_term_2: 10_000,
            beta_term_inf: 1_000,
        };
        assert!(base_term.is_valid());
        let forged_term_proof = TerminalProof {
            nonces: [0, 0],
            t_term: vec![Vec::new(); 2],
            p_jl: [[0i64; JL_ROWS]; JL_MAPS],
            b_lifts: [Rq::zero(); JL_LIFTS],
            h_polys: vec![Rq::zero(); 3],
            z_term: vec![[0i64; D]; n / 2],
        };
        for bad_t in [
            TerminalParams { kappa_term: 0, ..base_term.clone() },
            TerminalParams { r_term: 0, ..base_term.clone() },
            TerminalParams { beta_term_2: 0, ..base_term.clone() },
            TerminalParams { beta_term_inf: 0, ..base_term.clone() },
            TerminalParams { beta_term_inf: u64::MAX, ..base_term.clone() },
        ] {
            assert!(!bad_t.is_valid());
            let mut tr_t = Transcript::new(b"vacuous-term");
            assert!(!verify_terminal(&rel_unsat, &bad_t, &forged_term_proof, &mut tr_t));
        }

        // Verify certified hc_crop_3mp schedule cascade lengths and deterministic bounds.
        let pp_seed = [0x22u8; 32];
        let sched_3mp = Schedule::hc_crop_3mp(&pp_seed);
        assert_eq!(sched_3mp.levels.len(), 5);
        assert!(sched_3mp.levels.iter().all(|l| l.is_valid()));
        assert!(sched_3mp.terminal.is_valid());
        assert_eq!(sched_3mp.final_witness_len(20_480), 1_196);
        assert_eq!(sched_3mp.final_beta(200_149), 163_096);
        let mut n_cur = 20_480usize;
        let mut beta_cur = 200_149u64;
        for lvl in &sched_3mp.levels {
            assert_eq!(lvl.deterministic_beta_out(n_cur, beta_cur, 27), lvl.beta_out);
            n_cur = lvl.next_witness_len(n_cur);
            beta_cur = lvl.beta_out;
        }
        assert_eq!(
            TerminalParams::deterministic_bounds(5, beta_cur, 1024),
            (sched_3mp.terminal.beta_term_2, sched_3mp.terminal.beta_term_inf)
        );
    }

    /// Helper building a toy ZK incoming relation `(rel0, y0, norm_spec, norm_opening)` with
    /// packed `SC_norm` + `Y`-Schnorr masks and trailing binary slack `x_slack`.
    fn make_toy_zk_relation(
        body_rings: usize,
        num_prg_rows: usize,
        num_dense_rows: usize,
        num_ct_rows: usize,
        coeff_bound: i16,
        seed: u64,
        rng: &mut crate::zk::Shake256Rng,
    ) -> (LinearRelation, Vec<[i16; D]>, ZkIncomingNormSpec, ZkNormMaskOpening) {
        use crate::ring::splitmix64;

        let log_base = INTERNAL_LOG_BASE;
        let digits = INTERNAL_DIGITS;
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let span = 2 * (coeff_bound as u64) + 1;

        // Find minimal hypercube dimension ell_norm covering body_rings + m_norm_hat + x_slack.
        let mut ell_norm = sumcheck_ext::exact_norm_num_vars(body_rings + 1);
        let (mask_rings, n_total) = loop {
            let rings = packed_fq4_rings(4 + 3 * ell_norm);
            let n_tot = body_rings + rings * digits + 1;
            if n_tot * D <= (1usize << ell_norm) {
                break (rings, n_tot);
            }
            ell_norm += 1;
        };

        let norm_opening = ZkNormMaskOpening::sample_uniform(rng, ell_norm);
        let packed_norm = rel::pack_fq4_scalars(&norm_opening.to_scalars());
        assert_eq!(packed_norm.len(), mask_rings);

        let mut y_body: Vec<[i16; D]> = (0..body_rings)
            .map(|_| {
                let mut p = [0i16; D];
                for c in &mut p {
                    *c = ((splitmix64(&mut st) % span) as i64 - (coeff_bound as i64)) as i16;
                }
                p
            })
            .collect();
        let norm_off = y_body.len();
        for ring in &packed_norm {
            y_body.extend_from_slice(&decomp::dig_balanced(ring, log_base, digits));
        }

        let beta_0 = ceil_isqrt(jl::witness_l2_sq(&y_body)) as u64 + 64;
        let y0 = sumcheck_ext::append_norm_slack_i16(&y_body, beta_0)
            .expect("toy witness norm slack must fit in 56 bits");
        assert_eq!(y0.len(), n_total);

        let mut rows = Vec::with_capacity(num_prg_rows + num_dense_rows);
        if num_prg_rows > 0 {
            let prg_seed = derive_matrix_seed_256_ntt(&[seed as u8; 32], 0, b"toy_zk_row");
            for row_idx in 0..num_prg_rows {
                let term = RowTerm::PrgMatrixRow256 {
                    seed: prg_seed,
                    domain: MatrixDomain::Ntt,
                    row_idx,
                    offset: 0,
                    len: n_total,
                    scale: F::ONE,
                };
                let mut rhs = [F::ZERO; D];
                term.eval_into(&y0, &mut rhs);
                rows.push(LinearRow::new(vec![term], Rq(rhs)));
            }
        }
        let rand_rq = |s: &mut u64| -> Rq {
            let mut coeffs = [F::ZERO; D];
            for c in &mut coeffs {
                *c = F::from_u64(splitmix64(s));
            }
            Rq(coeffs)
        };
        for _ in 0..num_dense_rows {
            let coeffs: Vec<Rq> = (0..n_total).map(|_| rand_rq(&mut st)).collect();
            let rhs = rel::inner_product_rq_i16(&coeffs, &y0);
            rows.push(LinearRow::dense(coeffs, rhs));
        }
        let mut ct_rows = Vec::with_capacity(num_ct_rows);
        for _ in 0..num_ct_rows {
            let coeffs: Vec<Rq> = (0..n_total).map(|_| rand_rq(&mut st)).collect();
            let rhs = rel::inner_product_rq_i16(&coeffs, &y0).0[0];
            ct_rows.push(CtRow::dense(coeffs, rhs));
        }

        let rel0 = LinearRelation {
            num_vars: n_total,
            beta_l2: beta_0,
            rows,
            ct_rows,
        };
        assert!(rel0.check_witness(&y0));
        let norm_spec = ZkIncomingNormSpec {
            norm_num_vars: ell_norm,
            mask_spec: PackedFq4GadgetSpec {
                offset: norm_off,
                log_base,
                digits,
                scalar_base: 0,
                num_scalars: 4 + 3 * ell_norm,
            },
        };
        assert!(norm_spec.is_valid_for(rel0.num_vars));
        (rel0, y0, norm_spec, norm_opening)
    }

    #[test]
    fn zk_one_level_fold_completeness_both_separate_and_merged_jl() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        let pp_seed = [0x42u8; 32];
        let mut rng = Shake256Rng::from_seed(b"zk-1level-test", &zk::test_seed(&pp_seed));

        for (level, separate_u_jl, has_next_mask) in [
            (1u8, true, true),
            (2u8, false, true),
            (2u8, false, false),
        ] {
            let (rel0, y0, norm_spec0, norm_open0) =
                make_toy_zk_relation(24, 2, 2, 3, 64, 0xA100 + level as u64, &mut rng);

            let mut params = LevelParams::zk_level(
                &pp_seed,
                level,
                3,
                2,
                2,
                2,
                INTERNAL_LOG_BASE,
                INTERNAL_DIGITS,
                Some(1024),
                10,
                separate_u_jl,
                has_next_mask,
                false,
                1,
            );
            params.beta_out =
                params.deterministic_beta_out_zk(rel0.num_vars, rel0.beta_l2, CHALLENGE_OP_NORM_MAX);
            assert!(params.is_valid());

            let mut tr_p = Transcript::new(b"test-zk-1level");
            let out_p = prove_fold_zk_with_threads(
                &rel0,
                &y0,
                &params,
                &norm_spec0,
                &norm_open0,
                &mut tr_p,
                &mut rng,
                2,
            );
            assert_eq!(out_p.proof.u_jl.is_some(), separate_u_jl);
            assert_eq!(out_p.next_rel.rows.len(), params.zk_next_row_count());
            assert_eq!(out_p.next_rel.ct_rows.len(), 8);
            assert!(out_p.next_y.as_i16().is_some());
            assert!(
                out_p.next_y.check_relation(&out_p.next_rel),
                "level={level} sep={separate_u_jl}: outgoing ZK witness must satisfy outgoing relation"
            );

            // Canonical byte codec round-trip.
            let cfg = params.zk_config.as_ref().unwrap();
            let jl_params =
                cfg.jl_params(rel0.beta_l2).unwrap();
            let encoded = out_p.proof.to_bytes(&jl_params);
            assert_eq!(
                Some(encoded.len()),
                ZkLevelProof::checked_expected_bytes(
                    &params,
                    rel0.beta_l2,
                    norm_spec0.norm_num_vars,
                )
            );
            let decoded = ZkLevelProof::from_bytes(
                &encoded,
                &params,
                rel0.beta_l2,
                norm_spec0.norm_num_vars,
            )
            .expect("canonical ZkLevelProof must decode");
            assert!(decoded == out_p.proof);

            // Verifier must accept and derive the identical outgoing relation and norm spec.
            let mut tr_v = Transcript::new(b"test-zk-1level");
            let out_v = verify_fold_zk_with_threads(
                &rel0,
                &params,
                &norm_spec0,
                &decoded,
                &mut tr_v,
                2,
            )
            .expect("honest 1-level ZK fold must verify");
            assert!(out_v.next_rel == out_p.next_rel);
            assert_eq!(out_v.next_norm_spec, out_p.next_norm_spec);
            assert!(out_p.next_y.check_relation(&out_v.next_rel));
        }
    }

    #[test]
    fn zk_fold1_switches_produce_byte_identical_proof_and_transcript() {
        use crate::zk::Shake256Rng;

        let pp_seed = [0x99u8; 32];
        let mut setup_rng = Shake256Rng::from_seed(b"zk-f1-sw-setup", &zk::test_seed(&pp_seed));
        // Choose `n = 193` not divisible by `r = 5` (`m = 39`, `r * m = 195`) so flat-phi tail
        // padding (`idx >= y_len`) is exercised in both `h_cross` and `next_rel`.
        let (rel0, y0, norm_spec0, norm_open0) =
            make_toy_zk_relation(193, 2, 2, 3, 64, 0xB201, &mut setup_rng);

        let mut params = LevelParams::zk_level(
            &pp_seed,
            1,
            5,
            2,
            2,
            2,
            INTERNAL_LOG_BASE,
            INTERNAL_DIGITS,
            Some(1024),
            10,
            false,
            true,
            false,
            1,
        );
        params.beta_out =
            params.deterministic_beta_out_zk(rel0.num_vars, rel0.beta_l2, CHALLENGE_OP_NORM_MAX);
        assert!(params.is_valid());
        let cfg = params.zk_config.as_ref().unwrap();
        let jl_params = cfg.jl_params(rel0.beta_l2).unwrap();

        let run_one = |threads: usize| {
            let mut tr = Transcript::new(b"zk-fold1-switch-ab");
            let mut rng = Shake256Rng::from_seed(b"zk-f1-sw-prove", &zk::test_seed(&pp_seed));
            let out = try_prove_fold_zk_inner(
                &rel0,
                &y0,
                &params,
                &norm_spec0,
                &norm_open0,
                &mut tr,
                &mut rng,
                default_challenge_sampler,
                threads,
                RelationBinding::FullRelation { level_idx: 1 },
                None,
            )
            .expect("honest ZK fold-1 must succeed");
            let bytes = out.proof.to_bytes(&jl_params);
            let digest = tr.challenge_fq4(b"post-fold1");
            (bytes, digest, out)
        };

        let (ref_bytes, ref_digest, ref_out) = run_one(1);
        let mut tr_v = Transcript::new(b"zk-fold1-switch-ab");
        let out_v = verify_fold_zk_with_threads(
            &rel0,
            &params,
            &norm_spec0,
            &ref_out.proof,
            &mut tr_v,
            2,
        )
        .expect("honest ZK fold-1 must verify");
        assert!(out_v.next_rel == ref_out.next_rel);
        assert!(ref_out.next_y.check_relation(&out_v.next_rel));

        let (got_bytes, got_digest, got_out) = run_one(4);
        assert_eq!(got_bytes, ref_bytes, "proof bytes mismatch th=4");
        assert_eq!(got_digest, ref_digest, "transcript digest mismatch th=4");
        assert!(got_out.next_rel == ref_out.next_rel, "next_rel mismatch th=4");
        assert_eq!(got_out.next_norm_spec, ref_out.next_norm_spec);
        assert_eq!(got_out.next_y.as_i16(), ref_out.next_y.as_i16());
    }

    #[test]
    fn zk_six_level_fold_chain_completeness_and_i32_y6_handoff() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        let pp_seed = [0x66u8; 32];
        let mut rng = Shake256Rng::from_seed(b"zk-6level-chain", &zk::test_seed(&pp_seed));

        // 1. Complete 6-level HVZK fold chain (levels 1..6) matching the 6-fold design parameters:
        //    levels 1..6 merged u_1, level 5 9b/8d, level 6 13b/5d unsplit i32.
        let (rel0, y0, norm_spec0, norm_open0) =
            make_toy_zk_relation(48, 2, 2, 2, 64, 0x6001, &mut rng);
        let sched = Schedule::insecure_zk_6level_test_schedule(
            rel0.num_vars,
            rel0.beta_l2,
            &pp_seed,
            [3, 2, 2, 2, 2, 2],
            [(2, 2, 2); 6],
            4,
            4,
        );
        assert!(sched.is_valid_zk());
        assert_eq!(sched.levels.len(), 6);
        assert_eq!(sched.terminal_mode, TerminalMode::ZkAmortized);
        assert!(sched.zk_terminal.is_some());
        for i in 0..5 {
            let cfg = sched.levels[i].zk_config.as_ref().unwrap();
            assert!(!cfg.output_i32);
            assert!(cfg.blind_bits <= 16);
        }
        assert!(sched.levels[5].zk_config.as_ref().unwrap().output_i32);
        assert!(sched.levels[5].split_base.is_none());

        let mut tr_p = Transcript::new(b"test-zk-6level-chain");
        let out_p = prove_folds_zk_with_threads(
            &sched,
            &rel0,
            y0.clone(),
            &norm_spec0,
            norm_open0.clone(),
            &mut tr_p,
            &mut rng,
            4,
        );
        assert_eq!(out_p.proofs.len(), 6);
        for l in 0..6 {
            assert!(out_p.proofs[l].u_jl.is_none(), "level {} must merge JL into u_1", l + 1);
        }
        assert!(out_p.final_y.as_i32().is_some(), "level 6 must emit unsplit Vec<[i32; 64]>");
        assert!(out_p.final_norm_spec.is_none());
        assert!(out_p.final_norm_opening.is_none());
        assert_eq!(out_p.final_rel.ct_rows.len(), 8);
        assert_eq!(
            Some(out_p.final_y.len()),
            sched.checked_final_witness_len(rel0.num_vars)
        );

        // Verify canonical byte encoding across all 6 levels + Level 7 terminal matches byte accounting.
        let mut total_bytes = 0usize;
        let mut n_cur = rel0.num_vars;
        let mut beta_cur = rel0.beta_l2;
        let mut ell_cur = norm_spec0.norm_num_vars;
        let mut roundtripped_proofs = Vec::with_capacity(6);
        for (idx, (lvl, pf)) in sched.levels.iter().zip(out_p.proofs.iter()).enumerate() {
            let cfg = lvl.zk_config.as_ref().unwrap();
            let jl_p = cfg.jl_params(beta_cur).unwrap();
            let bytes = pf.to_bytes(&jl_p);
            total_bytes += bytes.len();
            let dec = ZkLevelProof::from_bytes(&bytes, lvl, beta_cur, ell_cur)
                .expect("every level proof must round-trip canonically");
            assert!(dec == *pf);
            roundtripped_proofs.push(dec);
            let lay = lvl.zk_layout(n_cur).unwrap();
            n_cur = lay.num_vars;
            beta_cur = lvl.beta_out;
            if idx + 1 < 6 {
                ell_cur = lay.next_norm_num_vars.unwrap();
            }
        }
        assert_eq!(
            Some(total_bytes),
            sched.checked_zk_expected_folds_bytes(
                rel0.num_vars,
                rel0.beta_l2,
                norm_spec0.norm_num_vars,
            )
        );
        let zk_term = sched.zk_terminal.as_ref().unwrap();
        let term_jl = BimodalJlParams::new(beta_cur, zk_term.jl_gamma_num, zk_term.jl_gamma_den);
        let term_bounds = zk_term.checked_bounds(n_cur, beta_cur).unwrap();
        let term_bytes = out_p.terminal_proof.to_bytes(&term_jl, &term_bounds);
        assert_eq!(
            Some(term_bytes.len()),
            sched.checked_zk_expected_terminal_bytes(rel0.num_vars, rel0.beta_l2)
        );
        assert_eq!(
            Some(total_bytes + term_bytes.len()),
            sched.checked_zk_expected_stage2_bytes(
                rel0.num_vars,
                rel0.beta_l2,
                norm_spec0.norm_num_vars,
            )
        );
        let decoded_term = ZkTerminalProof::from_bytes(&term_bytes, zk_term, n_cur, beta_cur)
            .expect("canonical ZkTerminalProof must decode");
        assert!(decoded_term == out_p.terminal_proof);

        let mut tr_v = Transcript::new(b"test-zk-6level-chain");
        let out_v = verify_folds_zk_with_threads(
            &sched,
            &rel0,
            &norm_spec0,
            &roundtripped_proofs,
            &decoded_term,
            &mut tr_v,
            4,
        )
        .expect("honest 7-level ZK fold + terminal chain must verify");
        let handoff_p = out_p
            .into_terminal_handoff()
            .expect("level 6 must produce ZkTerminalHandoff");
        let handoff_v = out_v.into_terminal_handoff();
        assert!(handoff_p.rel == handoff_v.rel);
        assert!(
            handoff_v.rel.check_witness_i32(&handoff_p.y6),
            "unsplit i32 Y_6 must satisfy verifier-derived R_6 (including 8 sign-Schnorr ct_rows)"
        );

        // 2. Derived PreAbsorbedRelation mode advances token cleanly to level 7 and verifies end to end.
        let stmt_digest = [0x5Au8; 32];
        let tok0 = PreAbsorbedRelation::new(stmt_digest, 1);
        let mut tr_dp = Transcript::new(b"test-zk-6level-derived");
        let dout_p = prove_folds_zk_derived_with_threads(
            &sched,
            &rel0,
            y0,
            &norm_spec0,
            norm_open0,
            &mut tr_dp,
            &mut rng,
            tok0,
            4,
        );
        let mut tr_dv = Transcript::new(b"test-zk-6level-derived");
        let dout_v = verify_folds_zk_derived_with_threads_and_cache(
            &sched,
            &rel0,
            &norm_spec0,
            &dout_p.proofs,
            &dout_p.terminal_proof,
            &mut tr_dv,
            tok0,
            None,
            4,
        )
        .expect("derived 7-level ZK fold + terminal chain must verify");
        let dh_p = dout_p.into_terminal_handoff().unwrap();
        let dh_v = dout_v.into_terminal_handoff();
        assert_eq!(dh_p.token, Some(PreAbsorbedRelation::new(stmt_digest, 7)));
        assert_eq!(dh_v.token, Some(PreAbsorbedRelation::new(stmt_digest, 7)));
        assert!(dh_p.rel == dh_v.rel);
        assert!(dh_v.rel.check_witness_i32(&dh_p.y6));

        // 3. Explicit Level-6 unsplit i32 witness genuinely exceeding i16::MAX.
        let (rel5, y5, norm_spec5, norm_open5) =
            make_toy_zk_relation(32, 2, 1, 8, 4_000, 0x6006, &mut rng);
        let mut lvl6 = LevelParams::zk_level(
            &pp_seed,
            6,
            4,
            2,
            2,
            2,
            13,
            5,
            None,
            13,
            false,
            false,
            true,
            1,
        );
        lvl6.beta_out =
            lvl6.deterministic_beta_out_zk(rel5.num_vars, rel5.beta_l2, CHALLENGE_OP_NORM_MAX);
        assert!(lvl6.is_valid());
        let mut tr6_p = Transcript::new(b"test-zk-lvl6-i32-range");
        let out6_p = prove_fold_zk_with_threads(
            &rel5,
            &y5,
            &lvl6,
            &norm_spec5,
            &norm_open5,
            &mut tr6_p,
            &mut rng,
            2,
        );
        let y6 = out6_p.next_y.as_i32().expect("level 6 must emit I32 witness");
        let max_abs_y6 = y6
            .iter()
            .flat_map(|p| p.iter())
            .map(|&v| v.unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_abs_y6 > i16::MAX as u32,
            "expected unsplit Y_6 max |coeff| ({max_abs_y6}) to exceed i16::MAX ({})",
            i16::MAX
        );
        assert!(out6_p.next_rel.check_witness_i32(y6));
        let mut tr6_v = Transcript::new(b"test-zk-lvl6-i32-range");
        let out6_v = verify_fold_zk_with_threads(
            &rel5,
            &lvl6,
            &norm_spec5,
            &out6_p.proof,
            &mut tr6_v,
            2,
        )
        .expect("level 6 unsplit i32 fold must verify");
        assert!(out6_v.next_rel == out6_p.next_rel);
        assert!(out6_v.next_rel.check_witness_i32(y6));
    }

    #[test]
    fn zk_six_level_fold_chain_jl_tower() {
        use crate::zk::Shake256Rng;

        let pp_seed = [0x67u8; 32];
        let mut rng = Shake256Rng::from_seed(b"zk-6level-tower", &zk::test_seed(&pp_seed));
        // Three projection blocks at Level 0 (the last one partial), one at Level 1.
        let (rel0, y0, norm_spec0, norm_open0) =
            make_toy_zk_relation(4500, 2, 2, 2, 64, 0x6101, &mut rng);
        let build = |tower: bool| {
            set_jl_tower(tower);
            let s = Schedule::insecure_zk_6level_test_schedule(
                rel0.num_vars,
                rel0.beta_l2,
                &pp_seed,
                [3, 2, 2, 2, 2, 2],
                [(2, 2, 2); 6],
                4,
                4,
            );
            set_jl_tower(false);
            s
        };
        let sched = build(true);
        let dense = build(false);
        assert!(sched.is_valid_zk());
        for (i, lvl) in sched.levels.iter().enumerate() {
            let cfg = lvl.zk_config.as_ref().unwrap();
            assert_eq!(cfg.jl_tower, i < 2, "level {}", i + 1);
            assert_eq!(cfg.separate_u_jl, i < 2);
        }
        let lay0 = sched.levels[0].zk_layout(rel0.num_vars).unwrap();
        assert_eq!(lay0.tower.unwrap().n_blocks, 3);

        let prove = |sched: &Schedule, rng: &mut Shake256Rng, tamper: Option<(usize, bool)>| {
            TOWER_TAMPER.with(|t| t.set(tamper));
            let mut tr = Transcript::new(b"test-zk-6level-tower");
            let out = try_prove_folds_zk_with_threads(
                sched,
                &rel0,
                y0.clone(),
                &norm_spec0,
                norm_open0.clone(),
                &mut tr,
                rng,
                4,
            );
            TOWER_TAMPER.with(|t| t.set(None));
            out
        };
        let verify = |sched: &Schedule, proofs: &[ZkLevelProof], term: &ZkTerminalProof| {
            let mut tr = Transcript::new(b"test-zk-6level-tower");
            verify_folds_zk_with_threads(sched, &rel0, &norm_spec0, proofs, term, &mut tr, 4).is_some()
        };

        let out_p = prove(&sched, &mut rng, None).expect("honest tower chain");
        for l in 0..2 {
            assert!(out_p.proofs[l].p_jl.is_empty() && out_p.proofs[l].sign_schnorr.is_none());
            assert!(out_p.proofs[l].u_jl.is_some());
        }
        assert_eq!(out_p.proofs[2].p_jl.len(), JL_ZK_ROWS);

        // Canonical codec and byte accounting across all levels.
        let mut total_bytes = 0usize;
        let mut n_cur = rel0.num_vars;
        let mut beta_cur = rel0.beta_l2;
        let mut ell_cur = norm_spec0.norm_num_vars;
        let mut decoded = Vec::new();
        for (idx, (lvl, pf)) in sched.levels.iter().zip(out_p.proofs.iter()).enumerate() {
            let jl_p = lvl.zk_config.as_ref().unwrap().jl_params(beta_cur).unwrap();
            let bytes = pf.to_bytes(&jl_p);
            total_bytes += bytes.len();
            let dec = ZkLevelProof::from_bytes(&bytes, lvl, beta_cur, ell_cur).expect("round trip");
            assert!(dec == *pf);
            decoded.push(dec);
            let lay = lvl.zk_layout(n_cur).unwrap();
            n_cur = lay.num_vars;
            beta_cur = lvl.beta_out;
            if idx + 1 < 6 {
                ell_cur = lay.next_norm_num_vars.unwrap();
            }
        }
        assert_eq!(
            Some(total_bytes),
            sched.checked_zk_expected_folds_bytes(rel0.num_vars, rel0.beta_l2, norm_spec0.norm_num_vars)
        );
        assert!(verify(&sched, &decoded, &out_p.terminal_proof), "honest tower chain must verify");
        assert!(!verify(&dense, &decoded, &out_p.terminal_proof), "dense profile must reject");

        // Tampered messages.
        for l in 0..2 {
            let mut bad = out_p.proofs.clone();
            bad[l].u_jl.as_mut().unwrap()[0].0[3] = bad[l].u_jl.as_ref().unwrap()[0].0[3].add(F::ONE);
            assert!(!verify(&sched, &bad, &out_p.terminal_proof), "tampered u_JL at level {}", l + 1);
            let mut bad = out_p.proofs.clone();
            bad[l].b_lifts[1].0[5] = bad[l].b_lifts[1].0[5].add(F::ONE);
            assert!(!verify(&sched, &bad, &out_p.terminal_proof), "tampered lift at level {}", l + 1);
            let mut bad = out_p.proofs.clone();
            bad[l].p_jl = out_p.proofs[2].p_jl.clone();
            bad[l].sign_schnorr = out_p.proofs[2].sign_schnorr;
            assert!(!verify(&sched, &bad, &out_p.terminal_proof), "masked fields at level {}", l + 1);
        }

        // A tampered projection block: rejected at the constant-term check, and when the prover
        // forces the constant terms, by the folded relation.
        for blk in [0usize, 2] {
            for force_ct in [false, true] {
                let mut rng_t = Shake256Rng::from_seed(b"zk-6level-tower-tamper", &zk::test_seed(&pp_seed));
                if let Ok(bad) = prove(&sched, &mut rng_t, Some((blk, force_ct))) {
                    assert!(
                        !verify(&sched, &bad.proofs, &bad.terminal_proof),
                        "tampered block {blk} (force_ct {force_ct}) must be rejected"
                    );
                }
            }
        }
    }

    #[test]
    fn zk_enforces_blind_bits_le_16_on_i16_levels_and_unsplit_y6() {
        let pp_seed = [0x77u8; 32];

        // 1. i16 levels (Y_0..Y_5, output_i32 == false) accept blind_bits in 2..=16 and reject 17, 1, 31.
        for &ok_bits in &[2u32, 7, 10, 16] {
            let lvl = LevelParams::zk_level(
                &pp_seed, 2, 2, 2, 2, 2, 11, 6, Some(1024), ok_bits, false, true, false, 100_000,
            );
            assert!(lvl.is_valid(), "i16 level should accept blind_bits={ok_bits}");
            assert!(lvl.zk_layout(64).is_some());
        }
        for &bad_bits in &[0u32, 1, 17, 18, 30, 31] {
            let lvl = LevelParams::zk_level(
                &pp_seed, 2, 2, 2, 2, 2, 11, 6, Some(1024), bad_bits, false, true, false, 100_000,
            );
            assert!(!lvl.is_valid(), "i16 level must reject blind_bits={bad_bits}");
            assert!(lvl.zk_layout(64).is_none());
        }

        // 2. Level 6 (output_i32 == true) must be unsplit (split_base == None) and allows 2..=30.
        let lvl6_split = LevelParams::zk_level(
            &pp_seed, 6, 2, 2, 2, 2, 13, 5, Some(256), 13, false, false, true, 100_000,
        );
        assert!(!lvl6_split.is_valid(), "output_i32 level must reject split_base = Some(...)");
        assert!(lvl6_split.zk_layout(64).is_none());

        let lvl6_b17 = LevelParams::zk_level(
            &pp_seed, 6, 2, 2, 2, 2, 13, 5, None, 17, false, false, true, 100_000,
        );
        assert!(lvl6_b17.is_valid(), "output_i32 level may use blind_bits=17");
        let lvl6_b31 = LevelParams::zk_level(
            &pp_seed, 6, 2, 2, 2, 2, 13, 5, None, 31, false, false, true, 100_000,
        );
        assert!(!lvl6_b31.is_valid(), "output_i32 level must reject blind_bits=31");

        // 3. Schedule::is_valid_zk rejects blind_bits > 16 or output_i32 on intermediate levels.
        let mut sched = Schedule::insecure_zk_6level_test_schedule(
            128,
            50_000,
            &pp_seed,
            [3, 2, 2, 2, 2, 2],
            [(2, 2, 2); 6],
            4,
            4,
        );
        assert!(sched.is_valid_zk());
        for lvl_idx in 0..5 {
            let mut bad = sched.clone();
            bad.levels[lvl_idx].zk_config.as_mut().unwrap().blind_bits = 17;
            assert!(!bad.is_valid_zk(), "schedule must reject blind_bits=17 at level {}", lvl_idx + 1);
        }
        sched.levels[3].zk_config.as_mut().unwrap().output_i32 = true;
        sched.levels[3].split_base = None;
        assert!(!sched.is_valid_zk(), "schedule must reject output_i32 on intermediate level 4");

        // 4. zk: bool gating prevents cross-invocation of non-ZK verify_fold and ZK verify_fold_zk.
        let (rel_dummy, _) = LinearRelation::random_satisfiable(16, 1, 0, 16, 0x1111);
        let zk_lvl = LevelParams::zk_level(
            &pp_seed, 1, 2, 2, 2, 2, 11, 6, Some(1024), 10, true, true, false, 100_000,
        );
        let nonzk_pf = LevelProof {
            nonces: [0, 0],
            u1: vec![Rq::zero(); 2],
            p_jl: [[0i64; JL_ROWS]; JL_MAPS],
            b_lifts: [Rq::zero(); JL_LIFTS],
            u2: vec![Rq::zero(); 2],
        };
        let mut tr = Transcript::new(b"cross-gate");
        assert!(verify_fold(&rel_dummy, &zk_lvl, &nonzk_pf, &mut tr).is_none());
    }

    #[test]
    fn zk_fold_tamper_rejection_witness_pjl_scnorm_schnorr() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::zk::Shake256Rng;

        let pp_seed = [0x88u8; 32];
        let mut rng = Shake256Rng::from_seed(b"zk-tamper-test", &zk::test_seed(&pp_seed));

        for (level, separate_u_jl) in [(1u8, true), (2u8, false)] {
            let (rel0, y0, norm_spec0, norm_open0) =
                make_toy_zk_relation(24, 2, 2, 2, 64, 0xB100 + level as u64, &mut rng);
            let mut params = LevelParams::zk_level(
                &pp_seed,
                level,
                3,
                2,
                2,
                2,
                INTERNAL_LOG_BASE,
                INTERNAL_DIGITS,
                Some(1024),
                10,
                separate_u_jl,
                true,
                false,
                1,
            );
            params.beta_out =
                params.deterministic_beta_out_zk(rel0.num_vars, rel0.beta_l2, CHALLENGE_OP_NORM_MAX);

            let mut tr_p = Transcript::new(b"zk-tamper-domain");
            let out_p = prove_fold_zk_with_threads(
                &rel0,
                &y0,
                &params,
                &norm_spec0,
                &norm_open0,
                &mut tr_p,
                &mut rng,
                2,
            );
            let proof = &out_p.proof;

            let check_reject = |bad_proof: &ZkLevelProof, must_be_none: bool, label: &str| {
                let mut tr_v = Transcript::new(b"zk-tamper-domain");
                match verify_fold_zk_with_threads(&rel0, &params, &norm_spec0, bad_proof, &mut tr_v, 2) {
                    None => {}
                    Some(v_out) => {
                        assert!(!must_be_none, "lvl={level} {label}: verify_fold_zk must return None");
                        assert!(
                            !out_p.next_y.check_relation(&v_out.next_rel),
                            "lvl={level} {label}: tampered proof satisfied honest next witness"
                        );
                    }
                }
            };

            // A. p_JL tamper (single coordinate perturbation on both halves + out-of-cap overflow).
            {
                let mut p = proof.clone();
                p.p_jl[0] = p.p_jl[0].wrapping_add(1);
                check_reject(&p, true, "p_jl[0] +1");
            }
            {
                let mut p = proof.clone();
                p.p_jl[JL_ZK_ROWS - 1] = p.p_jl[JL_ZK_ROWS - 1].wrapping_sub(1);
                check_reject(&p, true, "p_jl[511] -1");
            }
            {
                let mut p = proof.clone();
                p.p_jl[17] = i64::MAX;
                check_reject(&p, true, "p_jl overflow cap");
            }

            // B. SC_norm transcript tamper (mask_sum, round 0 evals, final round eval).
            {
                let mut p = proof.clone();
                p.norm_proof.sumcheck.mask_sum = p.norm_proof.sumcheck.mask_sum.add(Fq4::ONE);
                check_reject(&p, true, "SC_norm mask_sum");
            }
            for slot in 0..3 {
                let mut p = proof.clone();
                p.norm_proof.sumcheck.round_polys[0][slot] =
                    p.norm_proof.sumcheck.round_polys[0][slot].add(Fq4::ONE);
                check_reject(&p, true, &format!("SC_norm round0[{slot}]"));
            }
            {
                let mut p = proof.clone();
                let last = p.norm_proof.sumcheck.round_polys.len() - 1;
                p.norm_proof.sumcheck.round_polys[last][2] =
                    p.norm_proof.sumcheck.round_polys[last][2].add(Fq4::U);
                check_reject(&p, true, "SC_norm last round");
            }

            // C. Schnorr response & commitment tamper (both sign_schnorr and norm Y-schnorr).
            {
                let mut p = proof.clone();
                { let sg = p.sign_schnorr.as_mut().unwrap(); sg.z = sg.z.add(Fq4::ONE); }
                check_reject(&p, true, "sign_schnorr.z");
            }
            {
                let mut p = proof.clone();
                { let sg = p.sign_schnorr.as_mut().unwrap(); sg.c0 = sg.c0.add(Fq4::V); }
                check_reject(&p, true, "sign_schnorr.c0");
            }
            {
                let mut p = proof.clone();
                { let sg = p.sign_schnorr.as_mut().unwrap(); sg.c1 = sg.c1.add(Fq4::UV); }
                check_reject(&p, true, "sign_schnorr.c1");
            }
            {
                let mut p = proof.clone();
                p.norm_proof.schnorr.z = p.norm_proof.schnorr.z.add(Fq4::ONE);
                check_reject(&p, true, "norm_proof.schnorr.z");
            }
            {
                let mut p = proof.clone();
                p.norm_proof.schnorr.c0 = p.norm_proof.schnorr.c0.add(Fq4::U);
                check_reject(&p, true, "norm_proof.schnorr.c0");
            }
            {
                let mut p = proof.clone();
                p.norm_proof.schnorr.c1 = p.norm_proof.schnorr.c1.add(Fq4::V);
                check_reject(&p, true, "norm_proof.schnorr.c1");
            }

            // D. Outer commitments & b_lifts tamper (including non-canonical limb F(P)).
            {
                let mut p = proof.clone();
                p.u1[0].0[0] = p.u1[0].0[0].add(F::ONE);
                check_reject(&p, true, "u1 value");
            }
            if separate_u_jl {
                let mut p = proof.clone();
                p.u_jl.as_mut().unwrap()[0].0[5] = p.u_jl.as_ref().unwrap()[0].0[5].add(F::ONE);
                check_reject(&p, true, "u_jl value");
            }
            {
                let mut p = proof.clone();
                p.b_lifts[1].0[0] = p.b_lifts[1].0[0].add(F::ONE);
                check_reject(&p, true, "b_lifts ct");
            }
            {
                let mut p = proof.clone();
                p.b_lifts[2].0[9] = p.b_lifts[2].0[9].add(F::ONE);
                check_reject(&p, false, "b_lifts non-ct");
            }
            {
                let mut p = proof.clone();
                p.u2[0].0[3] = p.u2[0].0[3].add(F::ONE);
                check_reject(&p, false, "u2 value");
            }
            {
                let mut p = proof.clone();
                p.u2[0].0[11] = F(P);
                check_reject(&p, true, "u2 non-canonical");
            }

            // E. Witness tamper:
            //    (1) Mutating a witness coefficient breaks linear rows + SC_norm, so either
            //        verify_fold_zk returns None or the folded next witness fails next_rel.
            {
                let mut y_bad = y0.clone();
                y_bad[0][0] = y_bad[0][0].wrapping_add(1);
                assert!(!rel0.check_witness(&y_bad));
                let mut tr_bp = Transcript::new(b"zk-tamper-witness");
                if let Some(bad_out) = try_prove_fold_zk_with_sampler_threads(
                    &rel0,
                    &y_bad,
                    &params,
                    &norm_spec0,
                    &norm_open0,
                    &mut tr_bp,
                    &mut rng,
                    default_challenge_sampler,
                    2,
                ) {
                    let mut tr_bv = Transcript::new(b"zk-tamper-witness");
                    let verified = verify_fold_zk_with_threads(
                        &rel0,
                        &params,
                        &norm_spec0,
                        &bad_out.proof,
                        &mut tr_bv,
                        2,
                    );
                    assert!(
                        verified.is_none(),
                        "lvl={level}: witness mutation must fail SC_norm / lift ct check"
                    );
                }
            }
            //    (2) Perturbing a ring-row RHS (so SC_norm still passes on honest y0, but linear
            //        row fails): verifier may derive next_rel, which y_next MUST fail!
            {
                let mut rel_bad_row = rel0.clone();
                rel_bad_row.rows[0].rhs.0[0] = rel_bad_row.rows[0].rhs.0[0].add(F::ONE);
                assert!(!rel_bad_row.check_witness(&y0));
                let mut tr_bp = Transcript::new(b"zk-tamper-row-rhs");
                if let Some(bad_out) = try_prove_fold_zk_with_sampler_threads(
                    &rel_bad_row,
                    &y0,
                    &params,
                    &norm_spec0,
                    &norm_open0,
                    &mut tr_bp,
                    &mut rng,
                    default_challenge_sampler,
                    2,
                ) {
                    let mut tr_bv = Transcript::new(b"zk-tamper-row-rhs");
                    if let Some(v_out) = verify_fold_zk_with_threads(
                        &rel_bad_row,
                        &params,
                        &norm_spec0,
                        &bad_out.proof,
                        &mut tr_bv,
                        2,
                    ) {
                        assert!(
                            !bad_out.next_y.check_relation(&v_out.next_rel),
                            "lvl={level}: violated ring row must fail outgoing relation check"
                        );
                    }
                }
            }
            //    (3) Tightening beta_l2 below ||y0||_2: SC_norm round-0 sum invariant rejects.
            {
                let mut rel_tight = rel0.clone();
                rel_tight.beta_l2 -= 1;
                let mut tr_bp = Transcript::new(b"zk-tamper-beta");
                if let Some(bad_out) = try_prove_fold_zk_with_sampler_threads(
                    &rel_tight,
                    &y0,
                    &params,
                    &norm_spec0,
                    &norm_open0,
                    &mut tr_bp,
                    &mut rng,
                    default_challenge_sampler,
                    2,
                ) {
                    let mut tr_bv = Transcript::new(b"zk-tamper-beta");
                    assert!(
                        verify_fold_zk_with_threads(
                            &rel_tight,
                            &params,
                            &norm_spec0,
                            &bad_out.proof,
                            &mut tr_bv,
                            2,
                        )
                        .is_none(),
                        "lvl={level}: witness exceeding beta_l2 must fail SC_norm verification"
                    );
                }
            }
        }
    }

    #[test]
    fn zk_level2_transcript_ks_chi2_witness_invariance() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::ring::splitmix64;
        use crate::zk::Shake256Rng;

        /// Two-sample Kolmogorov--Smirnov statistic `D = sup_x |F_a(x) - F_b(x)|`.
        fn ks_two_sample(a: &[f64], b: &[f64]) -> f64 {
            let mut sa = a.to_vec();
            let mut sb = b.to_vec();
            sa.sort_by(|x, y| x.total_cmp(y));
            sb.sort_by(|x, y| x.total_cmp(y));
            let na = sa.len() as f64;
            let nb = sb.len() as f64;
            let (mut i, mut j) = (0usize, 0usize);
            let mut max_d = 0.0f64;
            while i < sa.len() && j < sb.len() {
                let x = if sa[i] <= sb[j] { sa[i] } else { sb[j] };
                while i < sa.len() && sa[i] <= x {
                    i += 1;
                }
                while j < sb.len() && sb[j] <= x {
                    j += 1;
                }
                let diff = ((i as f64) / na - (j as f64) / nb).abs();
                if diff > max_d {
                    max_d = diff;
                }
            }
            max_d
        }

        /// Two-sample Pearson chi-square homogeneity statistic over pre-binned counts.
        fn chi2_two_sample(ca: &[usize], cb: &[usize]) -> (f64, usize) {
            let na: f64 = ca.iter().sum::<usize>() as f64;
            let nb: f64 = cb.iter().sum::<usize>() as f64;
            let n_tot = na + nb;
            let mut stat = 0.0f64;
            let mut active = 0usize;
            for (&a, &b) in ca.iter().zip(cb.iter()) {
                let col = (a + b) as f64;
                if col == 0.0 {
                    continue;
                }
                active += 1;
                let ea = col * na / n_tot;
                let eb = col * nb / n_tot;
                stat += (a as f64 - ea).powi(2) / ea + (b as f64 - eb).powi(2) / eb;
            }
            (stat, active.saturating_sub(1))
        }

        /// Wilson--Hilferty upper-tail chi-square critical value at alpha = 0.001 (z = 3.09023).
        fn chi2_crit_001(df: usize) -> f64 {
            if df <= 1 {
                return 10.828;
            }
            let k = df as f64;
            let z = 3.09023;
            let t = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
            k * t * t * t
        }

        // Construct two sharply different witness bodies of EXACT EQUAL Euclidean norm satisfying
        // identical symmetric public rows:
        //   body_a: sparse spikes (+-1024 in coeff 0 of each pair of rings, 0 elsewhere)
        //   body_b: dense flat (+-128 across all 64 coeffs of each pair of rings)
        // Both have ||body||_2^2 = 16 * 1024^2 = 16 * 64 * 128^2 = 16_777_216 (||body||_2 = 4096).
        let body_rings = 16usize;
        let mut body_a = vec![[0i16; D]; body_rings];
        let mut body_b = vec![[0i16; D]; body_rings];
        for pair in 0..(body_rings / 2) {
            body_a[2 * pair][0] = 1024;
            body_a[2 * pair + 1][0] = -1024;
            body_b[2 * pair] = [128i16; D];
            body_b[2 * pair + 1] = [-128i16; D];
        }
        assert_ne!(body_a, body_b);
        assert_eq!(jl::witness_l2_sq(&body_a), jl::witness_l2_sq(&body_b));
        assert_eq!(jl::witness_l2_sq(&body_a), 16_777_216);

        let log_base = INTERNAL_LOG_BASE;
        let digits = INTERNAL_DIGITS;
        let mut ell_norm = sumcheck_ext::exact_norm_num_vars(body_rings + 1);
        let (mask_rings, n_in) = loop {
            let rings = packed_fq4_rings(4 + 3 * ell_norm);
            let n_tot = body_rings + rings * digits + 1;
            if n_tot * D <= (1usize << ell_norm) {
                break (rings, n_tot);
            }
            ell_norm += 1;
        };
        let norm_off = body_rings;
        let norm_spec = ZkIncomingNormSpec {
            norm_num_vars: ell_norm,
            mask_spec: PackedFq4GadgetSpec {
                offset: norm_off,
                log_base,
                digits,
                scalar_base: 0,
                num_scalars: 4 + 3 * ell_norm,
            },
        };

        // Shared symmetric relation rows (satisfied identically by both body_a and body_b with rhs = 0).
        let mut st = 0x2026_1122_CAFE_F00Du64;
        let mut sym_row = vec![Rq::zero(); n_in];
        for pair in 0..(body_rings / 2) {
            let mut c = [F::ZERO; D];
            for coeff in &mut c {
                *coeff = F::from_u64(splitmix64(&mut st));
            }
            sym_row[2 * pair] = Rq(c);
            sym_row[2 * pair + 1] = Rq(c);
        }
        let mut sym_ct = vec![Rq::zero(); n_in];
        for pair in 0..(body_rings / 2) {
            let mut c = [F::ZERO; D];
            for coeff in &mut c {
                *coeff = F::from_u64(splitmix64(&mut st));
            }
            sym_ct[2 * pair] = Rq(c);
            sym_ct[2 * pair + 1] = Rq(c);
        }

        // Fixed worst-case incoming beta_in covering body (l2=4096) + arbitrary balanced m_norm_hat.
        let half_d = 1u128 << (log_base - 1);
        let (top_min, top_max) = decomp::top_digit_range(log_base, digits);
        let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
        let per_coeff_sq = ((digits - 1) as u128) * half_d * half_d + top_abs * top_abs;
        let beta_in = ceil_isqrt(16_777_216 + (mask_rings * D) as u128 * per_coeff_sq) as u64 + 64;

        let rel_shared = LinearRelation {
            num_vars: n_in,
            beta_l2: beta_in,
            rows: vec![LinearRow::dense(sym_row, Rq::zero())],
            ct_rows: vec![CtRow::dense(sym_ct, F::ZERO)],
        };

        // Level-2 ZK fold parameters (merged u_1^(2), gamma = 5/4, ell_b = 10 <= 16).
        let pp_seed = [0x22u8; 32];
        let mut params = LevelParams::zk_level(
            &pp_seed,
            2,
            2,
            2,
            2,
            2,
            INTERNAL_LOG_BASE,
            INTERNAL_DIGITS,
            Some(2048),
            10,
            false,
            true,
            false,
            1,
        );
        params.beta_out =
            params.deterministic_beta_out_zk(rel_shared.num_vars, rel_shared.beta_l2, CHALLENGE_OP_NORM_MAX);
        assert!(params.is_valid());

        const TRIALS: usize = 250;
        let p_f64 = P as f64;
        let mut rng_a = Shake256Rng::from_seed(b"zk-invar-a", &zk::test_seed(&pp_seed));
        let mut rng_b = Shake256Rng::from_seed(b"zk-invar-b", &zk::test_seed(&pp_seed));

        #[derive(Default)]
        struct Samples {
            u1_c0: Vec<f64>,
            p_jl_0: Vec<f64>,
            p_jl_norm: Vec<f64>,
            tries_bins: [usize; 4],
            sign_z: Vec<f64>,
            sc_mask_sum: Vec<f64>,
            sc_r0: Vec<f64>,
            norm_z: Vec<f64>,
            b_lift_c1: Vec<f64>,
            u2_c0: Vec<f64>,
        }

        let collect = |body: &[[i16; D]], rng: &mut Shake256Rng| -> Samples {
            let mut out = Samples::default();
            for t in 0..TRIALS {
                let opening = ZkNormMaskOpening::sample_uniform(rng, ell_norm);
                let packed = rel::pack_fq4_scalars(&opening.to_scalars());
                let mut y_body = body.to_vec();
                for ring in &packed {
                    y_body.extend_from_slice(&decomp::dig_balanced(ring, log_base, digits));
                }
                let y = sumcheck_ext::append_norm_slack_i16(&y_body, beta_in).unwrap();
                if t == 0 {
                    assert!(rel_shared.check_witness(&y));
                }

                let mut tr = Transcript::new(b"zk-lvl2-invariance");
                let res = prove_fold_zk_with_threads(
                    &rel_shared,
                    &y,
                    &params,
                    &norm_spec,
                    &opening,
                    &mut tr,
                    rng,
                    1,
                );
                if t == 0 {
                    let mut tr_v = Transcript::new(b"zk-lvl2-invariance");
                    let v_out = verify_fold_zk_with_threads(
                        &rel_shared,
                        &params,
                        &norm_spec,
                        &res.proof,
                        &mut tr_v,
                        1,
                    )
                    .expect("invariance sample must verify");
                    assert!(res.next_y.check_relation(&v_out.next_rel));
                }

                out.u1_c0.push(res.proof.u1[0].0[0].0 as f64 / p_f64);
                out.p_jl_0.push(res.proof.p_jl[0] as f64);
                out.p_jl_norm.push((jl::l2_sq(&res.proof.p_jl) as f64).sqrt());
                out.tries_bins[(res.jl_tries - 1).min(3)] += 1;
                out.sign_z
                    .push(res.proof.sign_schnorr.unwrap().z.to_base_coeffs()[0].0 as f64 / p_f64);
                out.sc_mask_sum
                    .push(res.proof.norm_proof.sumcheck.mask_sum.to_base_coeffs()[0].0 as f64 / p_f64);
                out.sc_r0
                    .push(res.proof.norm_proof.sumcheck.round_polys[0][0].to_base_coeffs()[0].0 as f64 / p_f64);
                out.norm_z
                    .push(res.proof.norm_proof.schnorr.z.to_base_coeffs()[0].0 as f64 / p_f64);
                out.b_lift_c1.push(res.proof.b_lifts[0].0[1].0 as f64 / p_f64);
                out.u2_c0.push(res.proof.u2[0].0[0].0 as f64 / p_f64);
            }
            out
        };

        let sa = collect(&body_a, &mut rng_a);
        let sb = collect(&body_b, &mut rng_b);

        // KS critical value at alpha = 0.001 for two equal samples of size N: c = 1.94947 * sqrt(2/N).
        let ks_crit = 1.94947 * (2.0 / (TRIALS as f64)).sqrt();
        let channels: &[(&str, &[f64], &[f64], bool)] = &[
            ("u1[0][0]", &sa.u1_c0, &sb.u1_c0, true),
            ("p_jl[0]", &sa.p_jl_0, &sb.p_jl_0, false),
            ("||p_jl||_2", &sa.p_jl_norm, &sb.p_jl_norm, false),
            ("sign_schnorr.z", &sa.sign_z, &sb.sign_z, true),
            ("SC_norm.mask_sum", &sa.sc_mask_sum, &sb.sc_mask_sum, true),
            ("SC_norm.round0[0]", &sa.sc_r0, &sb.sc_r0, true),
            ("norm_schnorr.z", &sa.norm_z, &sb.norm_z, true),
            ("b_lifts[0][1]", &sa.b_lift_c1, &sb.b_lift_c1, true),
            ("u2[0][0]", &sa.u2_c0, &sb.u2_c0, true),
        ];
        for &(name, va, vb, is_unit_uniform) in channels {
            let d = ks_two_sample(va, vb);
            assert!(
                d <= ks_crit,
                "KS witness invariance failed on {name}: D={d:.4} > crit={ks_crit:.4}"
            );
            // 8-bin Pearson chi-square homogeneity test (uniform bins on [0,1), or pooled quantile bins).
            let mut ca = [0usize; 8];
            let mut cb = [0usize; 8];
            if is_unit_uniform {
                for &x in va {
                    ca[((x * 8.0) as usize).min(7)] += 1;
                }
                for &x in vb {
                    cb[((x * 8.0) as usize).min(7)] += 1;
                }
            } else {
                let mut pooled = va.to_vec();
                pooled.extend_from_slice(vb);
                pooled.sort_by(|x, y| x.total_cmp(y));
                let edges: [f64; 7] = std::array::from_fn(|i| pooled[(i + 1) * pooled.len() / 8]);
                let bin_of = |x: f64| -> usize {
                    edges.iter().position(|&e| x < e).unwrap_or(7)
                };
                for &x in va {
                    ca[bin_of(x)] += 1;
                }
                for &x in vb {
                    cb[bin_of(x)] += 1;
                }
            }
            let (chi2, df) = chi2_two_sample(&ca, &cb);
            let crit = chi2_crit_001(df);
            assert!(
                chi2 <= crit,
                "chi-square witness invariance failed on {name}: stat={chi2:.3} (df={df}) > crit={crit:.3}"
            );
        }

        // Retry-count chi-square homogeneity check across the two witnesses.
        let (tries_chi2, tries_df) = chi2_two_sample(&sa.tries_bins, &sb.tries_bins);
        let tries_crit = chi2_crit_001(tries_df);
        assert!(
            tries_chi2 <= tries_crit,
            "Rej_0 tries chi-square failed: stat={tries_chi2:.3} (df={tries_df}) > crit={tries_crit:.3}"
        );
    }

    #[test]
    fn non_zk_fold_golden_digests_unchanged() {
        // Deterministic non-ZK fold proof and outgoing relation digest must remain bit-identical
        // to the pre-ZK implementation (schedule.zk == false, params.zk == false).
        let (rel, y) = LinearRelation::random_satisfiable_structured(32, 3, 2, 2, 128, 0xFACE_0001);
        let params = test_level_params(4, 3, 2, 2, 0xA100, Some(1024), rel.num_vars, rel.beta_l2);
        assert!(!params.zk);
        assert!(params.zk_config.is_none());

        let mut tr_p = Transcript::new(b"nonzk-fold-golden-v1");
        let (proof, next_rel_p, y_next) = prove_fold_with_threads(&rel, &y, &params, &mut tr_p, 1);
        let mut tr_v = Transcript::new(b"nonzk-fold-golden-v1");
        let next_rel_v = verify_fold_with_threads(&rel, &params, &proof, &mut tr_v, 1)
            .expect("non-ZK fold must verify");
        assert!(next_rel_p == next_rel_v);
        assert!(next_rel_p.check_witness(&y_next));

        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-nonzk-fold-golden-v1");
        xof.absorb(&rel.canonical_digest());
        xof.absorb(&proof.nonces);
        for r in &proof.u1 {
            for c in &r.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
        for map in &proof.p_jl {
            for &v in map {
                xof.absorb(&v.to_le_bytes());
            }
        }
        for r in &proof.b_lifts {
            for c in &r.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
        for r in &proof.u2 {
            for c in &r.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
        xof.absorb(&next_rel_p.canonical_digest());
        for poly in &y_next {
            for &c in poly {
                xof.absorb(&c.to_le_bytes());
            }
        }
        let mut digest = [0u8; 32];
        xof.squeeze(&mut digest);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();

        // Also assert non-ZK production schedules keep zk == false and simultaneous terminal mode.
        let pp_seed = [0x17u8; 32];
        for sched in [
            Schedule::hc_crop_30mp(&pp_seed),
            Schedule::hc_crop_12mp(&pp_seed),
            Schedule::hc_crop_3mp(&pp_seed),
        ] {
            assert!(!sched.zk);
            assert_eq!(sched.terminal_mode, TerminalMode::Simultaneous);
            assert!(sched.zk_terminal.is_none());
            assert!(sched.levels.iter().all(|l| !l.zk && l.zk_config.is_none()));
        }

        assert_eq!(
            hex,
            "d58b50c8ea94dfd1c0aacc743b9d8dbd7602ead74fce44dbf72c4daa6533981a",
            "non-ZK fold golden digest changed: got {hex}"
        );
    }

    #[test]
    fn col_tiled_t_hat_and_h_cross_match_untiled_exact() {
        let mut st = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };

        // Test full, partial last chunk, and trailing empty chunk cases.
        for &(r, m, y_len, kappa_a) in &[
            (6usize, 300usize, 1800usize, 5usize),
            (6, 300, 1623, 5),
            (6, 300, 1300, 4),
            (5, 137, 650, 3),
        ] {
            let y: Vec<[i16; D]> = (0..y_len)
                .map(|_| std::array::from_fn(|_| ((next_u64() % 1025) as i64 - 512) as i16))
                .collect();
            let y_ntt = forward_i16_slice_par(&y, 4);
            let phi_chunks: Vec<Vec<Rq>> = (0..r)
                .map(|i| {
                    let lo = i * m;
                    let active = y_len.saturating_sub(lo).min(m);
                    (0..m)
                        .map(|col| {
                            if col < active {
                                Rq(std::array::from_fn(|_| F::from_u64(next_u64())))
                            } else {
                                Rq::zero()
                            }
                        })
                        .collect()
                })
                .collect();
            let phi_ntt = forward_phi_chunks_par(&phi_chunks, y_len, m, 4);

            // Reference untiled h_cross.
            let mut h_ref = Vec::with_capacity(r * (r + 1) / 2);
            for i in 0..r {
                for j in i..r {
                    let lo_j = j * m;
                    if lo_j >= y_len {
                        h_ref.push(Rq::zero());
                        continue;
                    }
                    let lo_i = i * m;
                    let common = (y_len - lo_j).min(m);
                    let mut acc = RqNttAcc::new();
                    if i == j {
                        acc.mac_slice(&phi_ntt[lo_i..lo_i + common], &y_ntt[lo_i..lo_i + common]);
                    } else {
                        acc.mac_slice(&phi_ntt[lo_i..lo_i + common], &y_ntt[lo_j..lo_j + common]);
                        acc.mac_slice(&phi_ntt[lo_j..lo_j + common], &y_ntt[lo_i..lo_i + common]);
                    }
                    h_ref.push(acc.finish_rq());
                }
            }

            // Reference untiled t_hat (both 64-bit and 256-bit keys).
            let params = test_level_params(r, kappa_a, 2, 2, 0xCAFE_1234, None, y_len, 1_000_000);
            let key64 = Aes128Key::from_seed_ntt(params.seed_a);
            let seed256 = [0x42u8; 32];
            let key256 = Aes128Key::from_seed_256_ntt(&seed256);

            let ref_t_hat = |key: &Aes128Key| -> Vec<[i16; D]> {
                let mut out = Vec::with_capacity(params.t_hat_len());
                for i in 0..r {
                    let lo = i * m;
                    let hi = (lo + m).min(y_len);
                    let len = hi.saturating_sub(lo);
                    for a in 0..kappa_a {
                        let mut acc = RqNttAcc::new();
                        for col in 0..len {
                            let a_ntt = key.expand_rq_ntt(a, col);
                            acc.mac(&a_ntt, &y_ntt[lo + col]);
                        }
                        out.extend_from_slice(&decomp::dig_balanced(
                            &acc.finish_rq(),
                            params.digit_log_base,
                            params.digits,
                        ));
                    }
                }
                out
            };
            let t64_ref = ref_t_hat(&key64);
            let t256_ref = ref_t_hat(&key256);

            for &tile in &[17usize, 64, 128, 256] {
                for &th in &[1usize, 4, 16] {
                    let h_got =
                        compute_cross_terms_from_ntt_tiled_par(&phi_ntt, &y_ntt, y_len, r, m, tile, th);
                    assert!(h_got == h_ref, "h_cross mismatch r={r} m={m} y_len={y_len} tile={tile} th={th}");

                    let t64_got =
                        compute_inner_commit_t_hat_tiled_par(&key64, &params, &y_ntt, m, tile, th);
                    assert_eq!(t64_got, t64_ref, "t_hat64 mismatch r={r} m={m} y_len={y_len} tile={tile} th={th}");

                    let t256_got =
                        compute_inner_commit_t_hat_tiled_par(&key256, &params, &y_ntt, m, tile, th);
                    assert_eq!(t256_got, t256_ref, "t_hat256 mismatch r={r} m={m} y_len={y_len} tile={tile} th={th}");
                }
            }
        }
    }

    #[test]
    fn fold_z_i16_simd_matches_scalar_exact() {
        let mut st = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let mut tr = Transcript::new(b"fold-z-simd-test");

        for &(r, m, y_len) in &[
            (1usize, 17usize, 17usize),
            (7, 130, 880),
            (38, 300, 11_111),
            (16, 257, 3_500),
        ] {
            let challenges: Vec<Challenge> =
                (0..r).map(|_| default_challenge_sampler(&mut tr)).collect();
            let mut y: Vec<[i16; D]> = (0..y_len)
                .map(|_| std::array::from_fn(|_| (next_u64() & 0xFFFF) as i16))
                .collect();
            // Inject extreme i16::MIN and i16::MAX entries to verify overflow-free negation.
            if !y.is_empty() {
                y[0] = [i16::MIN; D];
                let last = y.len() - 1;
                y[last] = [i16::MAX; D];
            }

            let mut z_ref = vec![[0i64; D]; m];
            fold_z_par_scalar(&y, &challenges, r, m, 1, &mut z_ref);

            for &th in &[1usize, 4, 16] {
                let z_got = fold_z_par(&y, &challenges, r, m, th);
                assert_eq!(z_got, z_ref, "AVX-512/default mismatch r={r} m={m} y_len={y_len} th={th}");

                // Exercise the AVX2 / non-AVX512 dispatch path on the same inputs.
                let z_no512 = crate::simd::with_no_avx512_env(Some("1"), || {
                    fold_z_par(&y, &challenges, r, m, th)
                });
                assert_eq!(z_no512, z_ref, "no-avx512 mismatch r={r} m={m} y_len={y_len} th={th}");
            }
        }
    }

    /// Build a satisfiable toy `i32` relation `(rel6, y6)` with `n_body` body rings plus 1 trailing
    /// binary slack ring (`n_in = n_body + 1`), `num_rows` dense ring rows, and `num_ct_rows`
    /// constant-term rows, where coefficients can exceed `i16::MAX`.
    fn make_toy_zk_terminal_relation(
        n_body: usize,
        num_rows: usize,
        num_ct_rows: usize,
        max_abs: i32,
        seed: u64,
    ) -> (LinearRelation, Vec<[i32; D]>) {
        use crate::ring::splitmix64;

        let mut st = seed;
        let span = (max_abs as i64) * 2 + 1;
        let mut body = Vec::with_capacity(n_body);
        for _ in 0..n_body {
            let mut poly = [0i32; D];
            for c in &mut poly {
                let r = (splitmix64(&mut st) % (span as u64)) as i64 - (max_abs as i64);
                *c = r as i32;
            }
            body.push(poly);
        }
        // Guarantee at least one entry exceeds i16::MAX when max_abs > i16::MAX.
        if max_abs > i16::MAX as i32 && !body.is_empty() {
            body[0][0] = max_abs;
        }
        let body_sq = jl::witness_l2_sq_i32(&body);
        let beta_6 = (ceil_isqrt(body_sq) as u64) + 17;
        let x_slack = sumcheck_ext::build_norm_slack_ring_i32(&body, beta_6)
            .expect("toy i32 slack must fit in 56 bits");
        let mut y6 = body;
        y6.push(x_slack);
        let n_in = y6.len();

        let y6_ntt: Vec<RqNtt> = y6
            .iter()
            .map(|p| RqNtt::forward(&rel::i32_poly_to_rq(p)))
            .collect();

        let mut rows = Vec::with_capacity(num_rows);
        for _ in 0..num_rows {
            let mut coeffs = Vec::with_capacity(n_in);
            let mut acc = RqNttAcc::new();
            for yn in &y6_ntt {
                let mut c = [F::ZERO; D];
                for coeff in &mut c {
                    *coeff = F::from_u64(splitmix64(&mut st));
                }
                let rq = Rq(c);
                acc.mac(&RqNtt::forward(&rq), yn);
                coeffs.push(rq);
            }
            rows.push(LinearRow::dense(coeffs, acc.finish_rq()));
        }

        let mut ct_rows = Vec::with_capacity(num_ct_rows);
        for _ in 0..num_ct_rows {
            let mut coeffs = Vec::with_capacity(n_in);
            let mut acc = RqNttAcc::new();
            for yn in &y6_ntt {
                let mut c = [F::ZERO; D];
                for coeff in &mut c {
                    *coeff = F::from_u64(splitmix64(&mut st));
                }
                let rq = Rq(c);
                acc.mac(&RqNtt::forward(&rq), yn);
                coeffs.push(rq);
            }
            let rhs = acc.finish_rq().0[0];
            ct_rows.push(CtRow::dense(coeffs, rhs));
        }

        let rel = LinearRelation {
            num_vars: n_in,
            beta_l2: beta_6,
            rows,
            ct_rows,
        };
        assert!(rel.check_witness_i32(&y6));
        (rel, y6)
    }

    #[test]
    fn zk_terminal_codec_handoff_and_production_budget_checks() {
        use crate::zk::Shake256Rng;

        let pp_seed = [0xA7u8; 32];

        // 1. Production 30 MP / 12 MP parameter bounds and byte-exact terminal sizing checks.
        let prod = ZkTerminalParams::default_r3(&pp_seed, 7, 26, 16);
        assert!(prod.is_valid());

        // 30 MP Crop: N_6 = 814 -> N_tilde = 899 -> m_term = 300, ell_norm_6 = 16.
        let lay_30_crop = prod.checked_layout(814).unwrap();
        assert_eq!(lay_30_crop.ell_norm_6, 16);
        assert_eq!(lay_30_crop.aux_len, 85);
        assert_eq!(lay_30_crop.m_term, 300);
        assert_eq!(lay_30_crop.m_bt, 108);
        assert_eq!(lay_30_crop.mu_hat_len, 64);
        assert_eq!(lay_30_crop.m_bmu, 132);

        let b_30_crop = prod.checked_bounds(814, 4_630_000).unwrap();
        assert_eq!(b_30_crop.beta_mu, 8_192);
        assert_eq!(b_30_crop.sigma_rt, 2_184_488_972);
        assert_eq!(b_30_crop.sigma_mu, 1_094_805);
        assert_eq!(b_30_crop.sigma_rmu, 3_144_588);
        let d_term_msis_rad = ceil_isqrt(
            (b_30_crop.b_z_mu as u128).pow(2) + (b_30_crop.b_z_rmu as u128).pow(2),
        ) * (8 * CHALLENGE_OP_NORM_MAX as u128);
        // Exact MSIS radius 8 * 27 * sqrt(B_{z,mu}^2 + B_{z,rmu}^2) <= 71,619,746,891.
        assert!(
            (71_600_000_000u128..=71_619_746_891u128).contains(&d_term_msis_rad),
            "unexpected [D_term | E_D,term] MSIS radius: {d_term_msis_rad}"
        );

        // Wire bytes excluding SC_norm^(6) + Y_6-Schnorr (32 + 16 * 96 + 96 = 1664 B) match exact
        // byte-packed terminal sizes: 212,296 B (m_term=299), 212,576 B (300), 213,696 B (304).
        let sc_norm_6_bytes = 32 + 16 * 3 * 32 + 3 * 32;
        assert_eq!(
            prod.checked_expected_proof_bytes(811, 4_630_000).unwrap() - sc_norm_6_bytes,
            212_296
        );
        assert_eq!(
            prod.checked_expected_proof_bytes(814, 4_630_000).unwrap() - sc_norm_6_bytes,
            212_576
        );
        assert_eq!(
            prod.checked_expected_proof_bytes(825, 4_630_000).unwrap() - sc_norm_6_bytes,
            213_696
        );

        // 2. Standalone handoff prove/verify (both direct and derived PreAbsorbedRelation) +
        //    canonical codec rejection checks at reduced M for speed.
        let mut rng = Shake256Rng::from_seed(b"zk-term-codec-test", &zk::test_seed(&pp_seed));
        let (rel6, y6) = make_toy_zk_terminal_relation(20, 3, 8, 50_000, 0x7001);
        let mut params = ZkTerminalParams::default_r3(&pp_seed, 7, 3, 3);
        params.rej1_alpha = 5;

        let tok7 = PreAbsorbedRelation::new([0xC3u8; 32], 7);
        let handoff_p = ZkTerminalHandoff {
            rel: rel6.clone(),
            y6: y6.clone(),
            token: Some(tok7),
        };
        let handoff_v = ZkTerminalVerifierHandoff {
            rel: rel6.clone(),
            token: Some(tok7),
        };

        let mut tr_p = Transcript::new(b"zk-term-handoff");
        let out_p = prove_terminal_zk_from_handoff_with_threads(&handoff_p, &params, &mut tr_p, &mut rng, 4);
        let jl_params = BimodalJlParams::new(rel6.beta_l2, params.jl_gamma_num, params.jl_gamma_den);
        let bounds = params.checked_bounds(rel6.num_vars, rel6.beta_l2).unwrap();
        let bytes = out_p.proof.to_bytes(&jl_params, &bounds);
        assert_eq!(
            Some(bytes.len()),
            params.checked_expected_proof_bytes(rel6.num_vars, rel6.beta_l2)
        );
        let dec = ZkTerminalProof::from_bytes(&bytes, &params, rel6.num_vars, rel6.beta_l2)
            .expect("canonical ZkTerminalProof must decode");
        assert!(dec == out_p.proof);

        let mut tr_v = Transcript::new(b"zk-term-handoff");
        assert!(verify_terminal_zk_from_handoff_with_threads_and_cache(
            &handoff_v, &params, &dec, &mut tr_v, None, 4
        ));

        // Canonical codec negative tests: truncation, trailing byte, non-canonical F(P),
        // uncertified challenge byte in c and d_term.
        assert!(ZkTerminalProof::from_bytes(&bytes[..bytes.len() - 1], &params, rel6.num_vars, rel6.beta_l2).is_none());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(ZkTerminalProof::from_bytes(&trailing, &params, rel6.num_vars, rel6.beta_l2).is_none());

        // Corrupt first limb of t_term[0][0] to P (non-canonical).
        let mut bad_limb = bytes.clone();
        bad_limb[0..8].copy_from_slice(&P.to_le_bytes());
        assert!(ZkTerminalProof::from_bytes(&bad_limb, &params, rel6.num_vars, rel6.beta_l2).is_none());

        // Locate c[0] byte offset and inject out-of-alphabet coefficient 3.
        let layout = params.checked_layout(rel6.num_vars).unwrap();
        let c_off = 3 * params.kappa_term * D * 8
            + codec::signed_packed_bytes(JL_ZK_ROWS, jl_params.b_p_inf).unwrap()
            + 3 * 32
            + (32 + layout.ell_norm_6 * 3 * 32 + 3 * 32)
            + JL_LIFTS * D * 8
            + params.kappa_mu * D * 8
            + ZK_TERM_H_WIRE * D * 8
            + ZK_TERM_CHUNKS * D * 8;
        let mut bad_c = bytes.clone();
        bad_c[c_off] = 3u8;
        assert!(ZkTerminalProof::from_bytes(&bad_c, &params, rel6.num_vars, rel6.beta_l2).is_none());

        // Locate d_term byte offset and inject out-of-alphabet coefficient -3 (0xfd).
        let d_off = c_off
            + ZK_TERM_CHUNKS * D
            + codec::signed_packed_bytes(layout.m_term * D, bounds.b_inf_s).unwrap()
            + codec::signed_packed_bytes(layout.m_bt * D, bounds.b_inf_rt).unwrap();
        let mut bad_d = bytes.clone();
        bad_d[d_off] = (-3i8) as u8;
        assert!(ZkTerminalProof::from_bytes(&bad_d, &params, rel6.num_vars, rel6.beta_l2).is_none());

        // Schedule with TerminalMode::Simultaneous must be rejected by is_valid_zk and verify_folds_zk.
        let mut bad_sched = Schedule::insecure_zk_6level_test_schedule(
            128, 50_000, &pp_seed, [3, 2, 2, 2, 2, 2], [(2, 2, 2); 6], 3, 3,
        );
        bad_sched.terminal_mode = TerminalMode::Simultaneous;
        assert!(!bad_sched.is_valid_zk());
    }

    #[test]
    fn zk_terminal_tamper_rejection() {
        use crate::zk::Shake256Rng;

        let pp_seed = [0x99u8; 32];
        let mut rng = Shake256Rng::from_seed(b"zk-term-tamper", &zk::test_seed(&pp_seed));

        // Full production Rej_1 parameters (alpha = 14, gamma = 3.5, M = 56.87) with toy ranks.
        let (rel6, y6) = make_toy_zk_terminal_relation(20, 3, 8, 45_000, 0x9001);
        let params = ZkTerminalParams::default_r3(&pp_seed, 7, 3, 3);
        let bounds = params.checked_bounds(rel6.num_vars, rel6.beta_l2).unwrap();

        let mut tr_p = Transcript::new(b"zk-term-tamper-dom");
        let out_p = prove_terminal_zk_with_threads(&rel6, &y6, &params, &mut tr_p, &mut rng, 4);
        let proof = &out_p.proof;

        // Honest proof must verify.
        let mut tr_ok = Transcript::new(b"zk-term-tamper-dom");
        assert!(verify_terminal_zk_with_threads(&rel6, &params, proof, &mut tr_ok, 4));

        let assert_reject = |bad: &ZkTerminalProof, label: &str| {
            let mut tr_v = Transcript::new(b"zk-term-tamper-dom");
            assert!(
                !verify_terminal_zk_with_threads(&rel6, &params, bad, &mut tr_v, 2),
                "terminal tamper '{label}' must be rejected"
            );
        };

        // 1. t_term[0..3] mutations + non-canonical limb + wrong length.
        for i in 0..ZK_TERM_CHUNKS {
            let mut p = proof.clone();
            p.t_term[i][0].0[i] = p.t_term[i][0].0[i].add(F::ONE);
            assert_reject(&p, &format!("t_term[{i}] value"));
        }
        {
            let mut p = proof.clone();
            p.t_term[1][0].0[3] = F(P);
            assert_reject(&p, "t_term non-canonical");
        }
        {
            let mut p = proof.clone();
            p.t_term[2].pop();
            assert_reject(&p, "t_term wrong len");
        }

        // 2. p_jl mutations + cap overflow.
        {
            let mut p = proof.clone();
            p.p_jl[0] = p.p_jl[0].wrapping_add(1);
            assert_reject(&p, "p_jl[0] +1");
        }
        {
            let mut p = proof.clone();
            p.p_jl[JL_ZK_ROWS - 1] = i64::MAX;
            assert_reject(&p, "p_jl overflow");
        }

        // 3. sign_schnorr (c0, c1, z).
        {
            let mut p = proof.clone();
            p.sign_schnorr.c0 = p.sign_schnorr.c0.add(Fq4::ONE);
            assert_reject(&p, "sign_schnorr.c0");
        }
        {
            let mut p = proof.clone();
            p.sign_schnorr.c1 = p.sign_schnorr.c1.add(Fq4::U);
            assert_reject(&p, "sign_schnorr.c1");
        }
        {
            let mut p = proof.clone();
            p.sign_schnorr.z = p.sign_schnorr.z.add(Fq4::V);
            assert_reject(&p, "sign_schnorr.z");
        }

        // 4. norm_proof (mask_sum, round polys, schnorr).
        {
            let mut p = proof.clone();
            p.norm_proof.sumcheck.mask_sum = p.norm_proof.sumcheck.mask_sum.add(Fq4::ONE);
            assert_reject(&p, "norm_proof.mask_sum");
        }
        {
            let mut p = proof.clone();
            p.norm_proof.sumcheck.round_polys[0][2] =
                p.norm_proof.sumcheck.round_polys[0][2].add(Fq4::ONE);
            assert_reject(&p, "norm_proof.round0[2]");
        }
        {
            let mut p = proof.clone();
            p.norm_proof.schnorr.z = p.norm_proof.schnorr.z.add(Fq4::ONE);
            assert_reject(&p, "norm_proof.schnorr.z");
        }

        // 5. b_lifts (constant term and non-constant term).
        for k in 0..JL_LIFTS {
            let mut p = proof.clone();
            p.b_lifts[k].0[0] = p.b_lifts[k].0[0].add(F::ONE);
            assert_reject(&p, &format!("b_lifts[{k}] ct"));

            let mut p2 = proof.clone();
            p2.b_lifts[k].0[7] = p2.b_lifts[k].0[7].add(F::ONE);
            assert_reject(&p2, &format!("b_lifts[{k}] non-ct"));
        }

        // 6. u_mu (value, non-canonical, wrong length).
        {
            let mut p = proof.clone();
            p.u_mu[0].0[0] = p.u_mu[0].0[0].add(F::ONE);
            assert_reject(&p, "u_mu value");
        }
        {
            let mut p = proof.clone();
            p.u_mu[0].0[1] = F(P);
            assert_reject(&p, "u_mu non-canonical");
        }
        {
            let mut p = proof.clone();
            p.u_mu.pop();
            assert_reject(&p, "u_mu wrong len");
        }

        // 7. h_wire[0..5] (covers both diagonal h_00/h_11/reconstructed h_22 and off-diagonals).
        for idx in 0..ZK_TERM_H_WIRE {
            let mut p = proof.clone();
            p.h_wire[idx].0[idx] = p.h_wire[idx].0[idx].add(F::ONE);
            assert_reject(&p, &format!("h_wire[{idx}]"));
        }

        // 8. g1_tilde[0..3].
        for i in 0..ZK_TERM_CHUNKS {
            let mut p = proof.clone();
            p.g1_tilde[i].0[i + 1] = p.g1_tilde[i].0[i + 1].add(F::ONE);
            assert_reject(&p, &format!("g1_tilde[{i}]"));
        }

        // 9. Wire challenges c[0..3] and d_term (valid-but-wrong certified challenge + uncertified).
        let mut alt_c = [0i8; D];
        alt_c[0] = 1;
        let alt_certified = Challenge(alt_c);
        assert!(alt_certified.is_valid_certified());
        let mut bad_alpha = [0i8; D];
        bad_alpha[0] = 3;
        let uncertified = Challenge(bad_alpha);
        assert!(!uncertified.is_valid_certified());

        for i in 0..ZK_TERM_CHUNKS {
            let mut p = proof.clone();
            p.c[i] = if p.c[i] == alt_certified {
                Challenge([0i8; D])
            } else {
                alt_certified
            };
            assert_reject(&p, &format!("c[{i}] wrong certified"));

            let mut p2 = proof.clone();
            p2.c[i] = uncertified;
            assert_reject(&p2, &format!("c[{i}] uncertified"));
        }
        {
            let mut p = proof.clone();
            p.d_term = if p.d_term == alt_certified {
                Challenge([0i8; D])
            } else {
                alt_certified
            };
            assert_reject(&p, "d_term wrong certified");
        }
        {
            let mut p = proof.clone();
            p.d_term = uncertified;
            assert_reject(&p, "d_term uncertified");
        }

        // 10. z_s, z_rt, z_mu, z_rmu: +1 tamper, pure l2 cap exceeded (while linf <= b_inf),
        //     and pure linf cap exceeded (while l2 <= b_z).
        let make_l2_overflow_within_linf = |len: usize, b_z: u64, b_inf: u64| -> Vec<[i64; D]> {
            // Fill every entry with v such that sqrt(len*64) * v > b_z while v <= b_inf.
            let dim = (len * D) as u128;
            let b_z_sq = (b_z as u128) * (b_z as u128);
            let v = ceil_isqrt((b_z_sq + 1).div_ceil(dim)) as i64;
            assert!(
                (v as u64) <= b_inf,
                "expected l2 overflow value {v} to fit within b_inf {b_inf}"
            );
            vec![[v; D]; len]
        };
        let make_linf_overflow_within_l2 = |len: usize, b_z: u64, b_inf: u64| -> Vec<[i64; D]> {
            let v = (b_inf + 1) as i64;
            assert!(
                (v as u64) <= b_z,
                "expected single-coord linf overflow {v} to fit within b_z {b_z}"
            );
            let mut out = vec![[0i64; D]; len];
            out[0][0] = v;
            out
        };

        // z_s
        {
            let mut p = proof.clone();
            p.z_s[0][0] = p.z_s[0][0].wrapping_add(1);
            assert_reject(&p, "z_s[0][0] +1");
        }
        {
            let mut p = proof.clone();
            p.z_s = make_l2_overflow_within_linf(p.z_s.len(), bounds.b_z_s, bounds.b_inf_s);
            assert_reject(&p, "z_s l2 cap exceeded");
        }
        {
            let mut p = proof.clone();
            p.z_s = make_linf_overflow_within_l2(p.z_s.len(), bounds.b_z_s, bounds.b_inf_s);
            assert_reject(&p, "z_s linf cap exceeded");
        }

        // z_rt
        {
            let mut p = proof.clone();
            p.z_rt[0][0] = p.z_rt[0][0].wrapping_add(1);
            assert_reject(&p, "z_rt[0][0] +1");
        }
        {
            let mut p = proof.clone();
            p.z_rt = make_l2_overflow_within_linf(p.z_rt.len(), bounds.b_z_rt, bounds.b_inf_rt);
            assert_reject(&p, "z_rt l2 cap exceeded");
        }
        {
            let mut p = proof.clone();
            p.z_rt = make_linf_overflow_within_l2(p.z_rt.len(), bounds.b_z_rt, bounds.b_inf_rt);
            assert_reject(&p, "z_rt linf cap exceeded");
        }

        // z_mu
        {
            let mut p = proof.clone();
            p.z_mu[0][0] = p.z_mu[0][0].wrapping_add(1);
            assert_reject(&p, "z_mu[0][0] +1");
        }
        {
            let mut p = proof.clone();
            p.z_mu = make_l2_overflow_within_linf(p.z_mu.len(), bounds.b_z_mu, bounds.b_inf_mu);
            assert_reject(&p, "z_mu l2 cap exceeded");
        }
        {
            let mut p = proof.clone();
            p.z_mu = make_linf_overflow_within_l2(p.z_mu.len(), bounds.b_z_mu, bounds.b_inf_mu);
            assert_reject(&p, "z_mu linf cap exceeded");
        }

        // z_rmu
        {
            let mut p = proof.clone();
            p.z_rmu[0][0] = p.z_rmu[0][0].wrapping_add(1);
            assert_reject(&p, "z_rmu[0][0] +1");
        }
        {
            let mut p = proof.clone();
            p.z_rmu = make_l2_overflow_within_linf(p.z_rmu.len(), bounds.b_z_rmu, bounds.b_inf_rmu);
            assert_reject(&p, "z_rmu l2 cap exceeded");
        }
        {
            let mut p = proof.clone();
            p.z_rmu = make_linf_overflow_within_l2(p.z_rmu.len(), bounds.b_z_rmu, bounds.b_inf_rmu);
            assert_reject(&p, "z_rmu linf cap exceeded");
        }

        // 11. Malicious prover with invalid witness, corrupted row RHS, corrupted ct_row RHS,
        //     or violated beta_6 must fail verification (run at reduced alpha=5 for speed).
        let mut fast_params = params.clone();
        fast_params.rej1_alpha = 5;

        // 11a. Mutated y6 breaks linear rows + SC_norm.
        {
            let mut y_bad = y6.clone();
            y_bad[0][0] += 1;
            let mut tr_bp = Transcript::new(b"zk-term-bad-y6");
            if let Some(bad_out) =
                try_prove_terminal_zk_with_threads(&rel6, &y_bad, &fast_params, &mut tr_bp, &mut rng, 4)
            {
                let mut tr_bv = Transcript::new(b"zk-term-bad-y6");
                assert!(!verify_terminal_zk_with_threads(
                    &rel6, &fast_params, &bad_out.proof, &mut tr_bv, 2
                ));
            }
        }
        // 11b. Mutated ring-row RHS (SC_norm passes on y6, but h_22 / u_rhs fails).
        {
            let mut rel_bad = rel6.clone();
            rel_bad.rows[0].rhs.0[0] = rel_bad.rows[0].rhs.0[0].add(F::ONE);
            let mut tr_bp = Transcript::new(b"zk-term-bad-row-rhs");
            if let Some(bad_out) =
                try_prove_terminal_zk_with_threads(&rel_bad, &y6, &fast_params, &mut tr_bp, &mut rng, 4)
            {
                let mut tr_bv = Transcript::new(b"zk-term-bad-row-rhs");
                assert!(!verify_terminal_zk_with_threads(
                    &rel_bad, &fast_params, &bad_out.proof, &mut tr_bv, 2
                ));
            }
        }
        // 11c. Mutated ct_row RHS (b_lifts constant term check fails).
        {
            let mut rel_bad = rel6.clone();
            rel_bad.ct_rows[0].rhs = rel_bad.ct_rows[0].rhs.add(F::ONE);
            let mut tr_bp = Transcript::new(b"zk-term-bad-ct-rhs");
            if let Some(bad_out) =
                try_prove_terminal_zk_with_threads(&rel_bad, &y6, &fast_params, &mut tr_bp, &mut rng, 4)
            {
                let mut tr_bv = Transcript::new(b"zk-term-bad-ct-rhs");
                assert!(!verify_terminal_zk_with_threads(
                    &rel_bad, &fast_params, &bad_out.proof, &mut tr_bv, 2
                ));
            }
        }
        // 11d. Tightened beta_6 (witness exceeds norm bound).
        {
            let mut rel_tight = rel6.clone();
            rel_tight.beta_l2 -= 1;
            let mut tr_bp = Transcript::new(b"zk-term-bad-beta");
            if let Some(bad_out) =
                try_prove_terminal_zk_with_threads(&rel_tight, &y6, &fast_params, &mut tr_bp, &mut rng, 4)
            {
                let mut tr_bv = Transcript::new(b"zk-term-bad-beta");
                assert!(!verify_terminal_zk_with_threads(
                    &rel_tight, &fast_params, &bad_out.proof, &mut tr_bv, 2
                ));
            }
        }
    }

    #[test]
    fn zk_terminal_rej1_empirical_acceptance_rate() {
        use crate::zk::Shake256Rng;

        let pp_seed = [0x35u8; 32];
        let mut rng = Shake256Rng::from_seed(b"zk-term-rej1-rate", &zk::test_seed(&pp_seed));
        let (rel6, y6) = make_toy_zk_terminal_relation(16, 2, 8, 40_000, 0x3501);

        // Test two reduced-M points at exact gamma_term = 3.5 = 7/2:
        //   alpha = 3 => ln(M) = 44/49, M = 2.454607..., p_acc ~= 1/M = 0.4074
        //   alpha = 4 => ln(M) = 58/49, M = 3.266380..., p_acc ~= 1/M = 0.3061
        let workers = default_threads().clamp(1, 8);
        for &(alpha, runs) in &[(3u64, 240usize), (4u64, 240usize)] {
            let mut params = ZkTerminalParams::default_r3(&pp_seed, 7, 2, 2);
            params.rej1_alpha = alpha;
            let gamma = (params.rej1_gamma_num as f64) / (params.rej1_gamma_den as f64);
            let m_theory = ((alpha as f64) / gamma + 1.0 / (2.0 * gamma * gamma)).exp();
            let p_theory = 1.0 / m_theory;

            let mut seeds = vec![[0u8; zk::SECRET_SEED_BYTES]; runs];
            for s in &mut seeds {
                rng.fill_bytes(s);
            }
            let chunk = runs.div_ceil(workers);
            let rel_ref = &rel6;
            let y6_ref = &y6;
            let params_ref = &params;
            let partials: Vec<(usize, usize)> = thread::scope(|scope| {
                let mut handles = Vec::new();
                for (w_idx, seed_chunk) in seeds.chunks(chunk).enumerate() {
                    handles.push(scope.spawn(move || {
                        let mut s1 = 0usize;
                        let mut s2 = 0usize;
                        for (off, seed) in seed_chunk.iter().enumerate() {
                            let mut local_rng = Shake256Rng::from_seed(b"zk-term-rate-run", seed);
                            let mut tr_p = Transcript::new(b"zk-term-rej1-rate");
                            let out = prove_terminal_zk_with_threads(
                                rel_ref,
                                y6_ref,
                                params_ref,
                                &mut tr_p,
                                &mut local_rng,
                                1,
                            );
                            s1 += out.rej1_step1_tries;
                            s2 += out.rej1_step2_tries;
                            if w_idx == 0 && off < 3 {
                                let mut tr_v = Transcript::new(b"zk-term-rej1-rate");
                                assert!(verify_terminal_zk_with_threads(
                                    rel_ref, params_ref, &out.proof, &mut tr_v, 1
                                ));
                            }
                        }
                        (s1, s2)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let sum_step1: usize = partials.iter().map(|p| p.0).sum();
            let sum_step2: usize = partials.iter().map(|p| p.1).sum();

            // For N i.i.d. Geom(p) stopping times, E[T_bar] = M and SD[T_bar] = sqrt(M*(M-1)/N).
            let se_mean = (m_theory * (m_theory - 1.0) / (runs as f64)).sqrt();
            for (step_name, sum_tries) in [("Step 7b-1", sum_step1), ("Step 7b-2", sum_step2)] {
                let mean_tries = (sum_tries as f64) / (runs as f64);
                let p_emp = (runs as f64) / (sum_tries as f64);
                assert!(
                    (mean_tries - m_theory).abs() <= 4.0 * se_mean,
                    "alpha={alpha} {step_name}: mean_tries={mean_tries:.3} vs M={m_theory:.3} \
                     (4*SE={:.3}, p_emp={p_emp:.4} vs 1/M={p_theory:.4})",
                    4.0 * se_mean
                );
                assert!(
                    (p_emp - p_theory).abs() <= 0.06,
                    "alpha={alpha} {step_name}: p_emp={p_emp:.4} vs 1/M={p_theory:.4}"
                );
            }
        }
    }

    #[test]
    fn zk_terminal_ks_chi2_witness_invariance() {
        use crate::ring::splitmix64;
        use crate::zk::Shake256Rng;

        fn ks_two_sample(a: &[f64], b: &[f64]) -> f64 {
            let mut sa = a.to_vec();
            let mut sb = b.to_vec();
            sa.sort_by(|x, y| x.total_cmp(y));
            sb.sort_by(|x, y| x.total_cmp(y));
            let na = sa.len() as f64;
            let nb = sb.len() as f64;
            let (mut i, mut j) = (0usize, 0usize);
            let mut max_d = 0.0f64;
            while i < sa.len() && j < sb.len() {
                let x = if sa[i] <= sb[j] { sa[i] } else { sb[j] };
                while i < sa.len() && sa[i] <= x {
                    i += 1;
                }
                while j < sb.len() && sb[j] <= x {
                    j += 1;
                }
                let diff = ((i as f64) / na - (j as f64) / nb).abs();
                if diff > max_d {
                    max_d = diff;
                }
            }
            max_d
        }

        fn chi2_two_sample(ca: &[usize], cb: &[usize]) -> (f64, usize) {
            let na: f64 = ca.iter().sum::<usize>() as f64;
            let nb: f64 = cb.iter().sum::<usize>() as f64;
            let n_tot = na + nb;
            let mut stat = 0.0f64;
            let mut active = 0usize;
            for (&a, &b) in ca.iter().zip(cb.iter()) {
                let col = (a + b) as f64;
                if col == 0.0 {
                    continue;
                }
                active += 1;
                let ea = col * na / n_tot;
                let eb = col * nb / n_tot;
                stat += (a as f64 - ea).powi(2) / ea + (b as f64 - eb).powi(2) / eb;
            }
            (stat, active.saturating_sub(1))
        }

        fn chi2_crit_001(df: usize) -> f64 {
            if df <= 1 {
                return 10.828;
            }
            let k = df as f64;
            let z = 3.09023;
            let t = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
            k * t * t * t
        }

        fn vec_l2_f64(v: &[[i64; D]]) -> f64 {
            let mut sq = 0.0f64;
            for poly in v {
                for &c in poly {
                    let x = c as f64;
                    sq += x * x;
                }
            }
            sq.sqrt()
        }

        // Construct two sharply different i32 witnesses of EXACT EQUAL Euclidean norm satisfying
        // identical symmetric public rows and constant-term rows:
        //   y_a: sparse spikes (+-40,960 > i16::MAX in coeff 0 of each pair, 0 elsewhere)
        //   y_b: dense flat (+-5,120 across all 64 coeffs of each pair)
        // Both have ||body||_2^2 = 16 * 40,960^2 = 16 * 64 * 5,120^2 = 26,843,545,600 (||y||_2 = 163,840).
        let body_rings = 16usize;
        let mut body_a = vec![[0i32; D]; body_rings];
        let mut body_b = vec![[0i32; D]; body_rings];
        for pair in 0..(body_rings / 2) {
            body_a[2 * pair][0] = 40_960;
            body_a[2 * pair + 1][0] = -40_960;
            body_b[2 * pair] = [5_120i32; D];
            body_b[2 * pair + 1] = [-5_120i32; D];
        }
        assert_ne!(body_a, body_b);
        assert_eq!(jl::witness_l2_sq_i32(&body_a), jl::witness_l2_sq_i32(&body_b));
        let beta_6 = 163_840u64;
        assert_eq!(jl::witness_l2_sq_i32(&body_a), (beta_6 as u128) * (beta_6 as u128));

        let slack_a = sumcheck_ext::build_norm_slack_ring_i32(&body_a, beta_6).unwrap();
        let slack_b = sumcheck_ext::build_norm_slack_ring_i32(&body_b, beta_6).unwrap();
        assert_eq!(slack_a, [0i32; D]);
        assert_eq!(slack_b, [0i32; D]);
        let mut y_a = body_a;
        y_a.push(slack_a);
        let mut y_b = body_b;
        y_b.push(slack_b);
        let n_in = y_a.len();

        let mut st = 0x2026_7777_BEEF_CAFEu64;
        let mut sym_row = vec![Rq::zero(); n_in];
        let mut sym_ct = vec![Rq::zero(); n_in];
        for pair in 0..(body_rings / 2) {
            let mut cr = [F::ZERO; D];
            let mut cc = [F::ZERO; D];
            for k in 0..D {
                cr[k] = F::from_u64(splitmix64(&mut st));
                cc[k] = F::from_u64(splitmix64(&mut st));
            }
            sym_row[2 * pair] = Rq(cr);
            sym_row[2 * pair + 1] = Rq(cr);
            sym_ct[2 * pair] = Rq(cc);
            sym_ct[2 * pair + 1] = Rq(cc);
        }
        let rel_shared = LinearRelation {
            num_vars: n_in,
            beta_l2: beta_6,
            rows: vec![LinearRow::dense(sym_row, Rq::zero())],
            ct_rows: vec![CtRow::dense(sym_ct, F::ZERO)],
        };
        assert!(rel_shared.check_witness_i32(&y_a));
        assert!(rel_shared.check_witness_i32(&y_b));

        // Toy ranks with exact gamma_term = 3.5 and alpha = 5 (e^{-alpha^2/2} < 4e-6, M ~= 4.35).
        let pp_seed = [0x57u8; 32];
        let mut params = ZkTerminalParams::default_r3(&pp_seed, 7, 2, 2);
        params.rej1_alpha = 5;

        const TRIALS: usize = 160;
        let p_f64 = P as f64;
        let mut rng_a = Shake256Rng::from_seed(b"zk-term-invar-a", &zk::test_seed(&pp_seed));
        let mut rng_b = Shake256Rng::from_seed(b"zk-term-invar-b", &zk::test_seed(&pp_seed));

        #[derive(Default)]
        struct TermSamples {
            z_s_0: Vec<f64>,
            z_s_l2: Vec<f64>,
            z_rt_0: Vec<f64>,
            z_rt_l2: Vec<f64>,
            z_mu_0: Vec<f64>,
            z_mu_l2: Vec<f64>,
            z_rmu_0: Vec<f64>,
            z_rmu_l2: Vec<f64>,
            h_wire_00: Vec<f64>,
            h_wire_01: Vec<f64>,
            g1_0: Vec<f64>,
            t0_c0: Vec<f64>,
            u_mu_c0: Vec<f64>,
            b_lift_c1: Vec<f64>,
            p_jl_0: Vec<f64>,
            c_bins: [usize; 5],
            d_bins: [usize; 5],
            step1_bins: [usize; 4],
            step2_bins: [usize; 4],
        }

        let workers = default_threads().clamp(1, 8);
        let rel_ref = &rel_shared;
        let params_ref = &params;

        let collect = |y: &[[i32; D]], rng: &mut Shake256Rng| -> TermSamples {
            let mut seeds = vec![[0u8; zk::SECRET_SEED_BYTES]; TRIALS];
            for s in &mut seeds {
                rng.fill_bytes(s);
            }
            let chunk = TRIALS.div_ceil(workers);
            let parts: Vec<TermSamples> = thread::scope(|scope| {
                let mut handles = Vec::new();
                for (w_idx, seed_chunk) in seeds.chunks(chunk).enumerate() {
                    handles.push(scope.spawn(move || {
                        let mut out = TermSamples::default();
                        for (off, seed) in seed_chunk.iter().enumerate() {
                            let mut local_rng = Shake256Rng::from_seed(b"zk-term-invar-run", seed);
                            let mut tr_p = Transcript::new(b"zk-term-invariance");
                            let res = prove_terminal_zk_with_threads(
                                rel_ref,
                                y,
                                params_ref,
                                &mut tr_p,
                                &mut local_rng,
                                1,
                            );
                            if w_idx == 0 && off == 0 {
                                let mut tr_v = Transcript::new(b"zk-term-invariance");
                                assert!(verify_terminal_zk_with_threads(
                                    rel_ref, params_ref, &res.proof, &mut tr_v, 1
                                ));
                            }
                            let pf = &res.proof;
                            out.z_s_0.push(pf.z_s[0][0] as f64);
                            out.z_s_l2.push(vec_l2_f64(&pf.z_s));
                            out.z_rt_0.push(pf.z_rt[0][0] as f64);
                            out.z_rt_l2.push(vec_l2_f64(&pf.z_rt));
                            out.z_mu_0.push(pf.z_mu[0][0] as f64);
                            out.z_mu_l2.push(vec_l2_f64(&pf.z_mu));
                            out.z_rmu_0.push(pf.z_rmu[0][0] as f64);
                            out.z_rmu_l2.push(vec_l2_f64(&pf.z_rmu));
                            out.h_wire_00.push(pf.h_wire[0].0[0].0 as f64 / p_f64);
                            out.h_wire_01.push(pf.h_wire[2].0[0].0 as f64 / p_f64);
                            out.g1_0.push(pf.g1_tilde[0].0[0].0 as f64 / p_f64);
                            out.t0_c0.push(pf.t_term[0][0].0[0].0 as f64 / p_f64);
                            out.u_mu_c0.push(pf.u_mu[0].0[0].0 as f64 / p_f64);
                            out.b_lift_c1.push(pf.b_lifts[0].0[1].0 as f64 / p_f64);
                            out.p_jl_0.push(pf.p_jl[0] as f64);
                            out.c_bins[(pf.c[0].0[0] + 2) as usize] += 1;
                            out.d_bins[(pf.d_term.0[0] + 2) as usize] += 1;
                            out.step1_bins[((res.rej1_step1_tries - 1) / 3).min(3)] += 1;
                            out.step2_bins[((res.rej1_step2_tries - 1) / 3).min(3)] += 1;
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut merged = TermSamples::default();
            for p in parts {
                merged.z_s_0.extend_from_slice(&p.z_s_0);
                merged.z_s_l2.extend_from_slice(&p.z_s_l2);
                merged.z_rt_0.extend_from_slice(&p.z_rt_0);
                merged.z_rt_l2.extend_from_slice(&p.z_rt_l2);
                merged.z_mu_0.extend_from_slice(&p.z_mu_0);
                merged.z_mu_l2.extend_from_slice(&p.z_mu_l2);
                merged.z_rmu_0.extend_from_slice(&p.z_rmu_0);
                merged.z_rmu_l2.extend_from_slice(&p.z_rmu_l2);
                merged.h_wire_00.extend_from_slice(&p.h_wire_00);
                merged.h_wire_01.extend_from_slice(&p.h_wire_01);
                merged.g1_0.extend_from_slice(&p.g1_0);
                merged.t0_c0.extend_from_slice(&p.t0_c0);
                merged.u_mu_c0.extend_from_slice(&p.u_mu_c0);
                merged.b_lift_c1.extend_from_slice(&p.b_lift_c1);
                merged.p_jl_0.extend_from_slice(&p.p_jl_0);
                for i in 0..5 {
                    merged.c_bins[i] += p.c_bins[i];
                    merged.d_bins[i] += p.d_bins[i];
                }
                for i in 0..4 {
                    merged.step1_bins[i] += p.step1_bins[i];
                    merged.step2_bins[i] += p.step2_bins[i];
                }
            }
            merged
        };

        let sa = collect(&y_a, &mut rng_a);
        let sb = collect(&y_b, &mut rng_b);

        // Two-sample KS at alpha = 0.001: c = 1.94947 * sqrt(2 / N).
        let ks_crit = 1.94947 * (2.0 / (TRIALS as f64)).sqrt();
        let channels: &[(&str, &[f64], &[f64], bool)] = &[
            ("z_s[0][0]", &sa.z_s_0, &sb.z_s_0, false),
            ("||z_s||_2", &sa.z_s_l2, &sb.z_s_l2, false),
            ("z_rt[0][0]", &sa.z_rt_0, &sb.z_rt_0, false),
            ("||z_rt||_2", &sa.z_rt_l2, &sb.z_rt_l2, false),
            ("z_mu[0][0]", &sa.z_mu_0, &sb.z_mu_0, false),
            ("||z_mu||_2", &sa.z_mu_l2, &sb.z_mu_l2, false),
            ("z_rmu[0][0]", &sa.z_rmu_0, &sb.z_rmu_0, false),
            ("||z_rmu||_2", &sa.z_rmu_l2, &sb.z_rmu_l2, false),
            ("h_wire[0][0]", &sa.h_wire_00, &sb.h_wire_00, true),
            ("h_wire[2][0]", &sa.h_wire_01, &sb.h_wire_01, true),
            ("g1_tilde[0][0]", &sa.g1_0, &sb.g1_0, true),
            ("t_term[0][0][0]", &sa.t0_c0, &sb.t0_c0, true),
            ("u_mu[0][0]", &sa.u_mu_c0, &sb.u_mu_c0, true),
            ("b_lifts[0][1]", &sa.b_lift_c1, &sb.b_lift_c1, true),
            ("p_jl[0]", &sa.p_jl_0, &sb.p_jl_0, false),
        ];

        for &(name, va, vb, is_unit_uniform) in channels {
            let d = ks_two_sample(va, vb);
            assert!(
                d <= ks_crit,
                "terminal KS witness invariance failed on {name}: D={d:.4} > crit={ks_crit:.4}"
            );

            let mut ca = [0usize; 8];
            let mut cb = [0usize; 8];
            if is_unit_uniform {
                for &x in va {
                    ca[((x * 8.0) as usize).min(7)] += 1;
                }
                for &x in vb {
                    cb[((x * 8.0) as usize).min(7)] += 1;
                }
            } else {
                let mut pooled = va.to_vec();
                pooled.extend_from_slice(vb);
                pooled.sort_by(|x, y| x.total_cmp(y));
                let edges: [f64; 7] = std::array::from_fn(|i| pooled[(i + 1) * pooled.len() / 8]);
                let bin_of = |x: f64| -> usize {
                    edges.iter().position(|&e| x < e).unwrap_or(7)
                };
                for &x in va {
                    ca[bin_of(x)] += 1;
                }
                for &x in vb {
                    cb[bin_of(x)] += 1;
                }
            }
            let (chi2, df) = chi2_two_sample(&ca, &cb);
            let crit = chi2_crit_001(df);
            assert!(
                chi2 <= crit,
                "terminal chi-square invariance failed on {name}: stat={chi2:.3} (df={df}) > crit={crit:.3}"
            );
        }

        // Discrete chi-square homogeneity on wire challenges (c, d_term) and Rej_1 retry counts.
        for (name, ba, bb) in [
            ("c[0][0]", sa.c_bins.as_slice(), sb.c_bins.as_slice()),
            ("d_term[0]", sa.d_bins.as_slice(), sb.d_bins.as_slice()),
            ("Rej_1 step1 tries", sa.step1_bins.as_slice(), sb.step1_bins.as_slice()),
            ("Rej_1 step2 tries", sa.step2_bins.as_slice(), sb.step2_bins.as_slice()),
        ] {
            let (chi2, df) = chi2_two_sample(ba, bb);
            let crit = chi2_crit_001(df);
            assert!(
                chi2 <= crit,
                "terminal discrete chi-square failed on {name}: stat={chi2:.3} (df={df}) > crit={crit:.3}"
            );
        }
    }

    /// Folded-header terminal: the header alone replays the transcript and yields the statement
    /// of its ring rows; the private witness satisfies it; tampering, swapping, a wrong hop
    /// position or a mode switch is caught.
    #[test]
    fn zk_terminal_folded_header_mode() {
        use crate::zk::Shake256Rng;

        let pp_seed = [0xA7u8; 32];
        let (rel6, y6) = make_toy_zk_terminal_relation(20, 3, 8, 50_000, 0x7001);
        let mut public = ZkTerminalParams::default_r3(&pp_seed, 7, 3, 3);
        public.rej1_alpha = 5;
        let mut folded = public.clone();
        folded.ctx = Some(ZkTerminalContext::folded(1, 3));
        let mut rng = Shake256Rng::from_seed(b"zk-term-folded-test", &zk::test_seed(&pp_seed));

        let prove = |params: &ZkTerminalParams, rng: &mut Shake256Rng| {
            let mut tr = Transcript::new(b"folded-header-test");
            try_prove_terminal_zk_with_threads(&rel6, &y6, params, &mut tr, rng, 2)
                .expect("terminal prover aborted")
                .proof
        };
        let verify = |params: &ZkTerminalParams, proof: &ZkTerminalProof| {
            capture_folded_terminal_statements(|| {
                let mut tr = Transcript::new(b"folded-header-test");
                verify_terminal_zk_with_threads(&rel6, params, proof, &mut tr, 2)
            })
        };

        let proof = prove(&folded, &mut rng);
        assert!(proof.folded.is_some());
        let (ok, sts) = verify(&folded, &proof);
        assert!(ok && sts.len() == 1, "full folded proof must verify natively");
        assert!(sts[0].c == proof.c && sts[0].d_term == proof.d_term);
        assert_eq!(sts[0].num_rows(), 3 + 3 + 1);

        let (hdr, w) = proof.clone().split_folded().unwrap();
        let (ok, sts_h) = verify(&folded, &hdr);
        assert!(ok && sts_h.len() == 1, "folded header must verify without responses");
        assert!(sts_h[0] == sts[0]);
        assert!(sts_h[0].check_witness(&w, 2));
        assert!(ZkTerminalProof::join_folded(&hdr, &w) == proof);

        // Mode confusion in both directions.
        assert!(!verify(&public, &hdr).0);
        assert!(!verify(&public, &proof).0);
        let pub_proof = prove(&public, &mut rng);
        assert!(verify(&public, &pub_proof).0);
        assert!(!verify(&folded, &pub_proof).0);

        // A tampered first message changes the challenges: the header still replays, but the
        // honest responses no longer satisfy the rows, and the joined proof is rejected.
        let mut bad = hdr.clone();
        let f = bad.folded.as_mut().unwrap();
        f.w_t[0].0[0] = f.w_t[0].0[0].add(F::ONE);
        let (ok, sts_b) = verify(&folded, &bad);
        assert!(ok && !sts_b[0].check_witness(&w, 2));
        assert!(!verify(&folded, &ZkTerminalProof::join_folded(&bad, &w)).0);
        let mut bad = hdr.clone();
        let f = bad.folded.as_mut().unwrap();
        f.v_mu.0[3] = f.v_mu.0[3].add(F::ONE);
        assert!(!verify(&folded, &ZkTerminalProof::join_folded(&bad, &w)).0);

        // A witness of another folded proof of the same relation does not satisfy this header.
        let (_, w2) = prove(&folded, &mut rng).split_folded().unwrap();
        assert!(!sts_h[0].check_witness(&w2, 2));
        assert!(!verify(&folded, &ZkTerminalProof::join_folded(&hdr, &w2)).0);

        // Another hop position changes the transcript from the terminal header on.
        let mut other = folded.clone();
        other.ctx = Some(ZkTerminalContext::folded(2, 3));
        let (ok, sts_o) = verify(&other, &hdr);
        assert!(!ok || !sts_o[0].check_witness(&w, 2));
    }
}
