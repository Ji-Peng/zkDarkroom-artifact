//! Hop 2 divisor-bearing coefficient-domain edits (`D_div > 1`): requantization (`Q -> Q'`) and
//! `2x` DCT-domain downscale (`DownscaleOperator`), with per-frequency weighted remainder planes
//! `u_rem` and the mandatory 11-plane Booleanity range check on hidden output commitment `u_h`.
//!
//! Whenever an intermediate hop evaluates a relation with divisor `D_div > 1` into a hidden
//! output commitment `u_h`, `SC2_out` enforces Booleanity `b_{out, l}(b_{out, l} - 1) = 0` on
//! all 11 planes of `u_h` alongside its per-frequency weighted evaluation `D_f * (c'_f + 1024)`,
//! while `SC2_rem` enforces Booleanity and exact `[0, D_f - 1]` weighted recomposition on the
//! `L_rem` remainder planes of `u_rem`. `SC1` then proves the linear identity over `u_{h-1}`
//! opened at `eta_in = 2` (reconstructing `c + 1024`).

use crate::bridge::Rq4;
use crate::challenge::{lane_honest_bounds, Challenge, CHALLENGE_OP_NORM_MAX};
use crate::compress::{
    absorb_rq_slice_labeled, build_root_witness_crop, center_u8_digits, combine_outer_w_evals,
    commit_i16_256_ntt_par, commit_w_hat_par, decompose_w_evals_balanced, split_z_vec,
    squeeze_stage1_challenges_labeled, ProveError, BYTE_DIGITS, BYTE_LOG_BASE, DEFAULT_KAPPA_ALG,
    DEFAULT_KAPPA_BREM, DEFAULT_KAPPA_DREM, DEFAULT_KAPPA_DW, DEFAULT_KAPPA_REM,
    REM_Z_SPLIT_BASE, ROOT_BLIND_BITS,
};
use crate::decomp;
use crate::e2e;
use crate::fext::Fq4;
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
    Hop2Error, HopCommitProfile, HopCommitment, COEFF_MAX, COEFF_MIN, COEFF_OFFSET,
    HOP_COEFF_PLANES, HOP_Z_SPLIT_BASE,
};
use crate::hop2_proof::{
    bump_rank_pub, ceil_isqrt_pub, exact_norm_num_vars_pub, hop2_norm_segments, hop2_seg_bounds,
    hop_block_norm_sq_pub, hop_block_parts_sq, hop_inner_two_sided_radius, push_hop_block_rows_pub,
    root_per_coeff_sq, Hop2ProofSize, HOP2_SEGMENTS,
};
use crate::profile::MsisInstance;
use crate::profile_builder::{msis_instance_passes, rem_layout_for_output};
use crate::rangeproof::{
    build_col_masks_from_packed_planes, combine_folded_nu_evals, compact_planes_bout_fq4,
    nu_bits_schnorr_ct_rows, prove_nu_bits_schnorr, verify_nu_bits_schnorr,
    NuBitsSchnorrLinearClaim4, NuBitsSchnorrMask4, NuBitsSchnorrProof4,
};
use crate::rel::{
    derive_matrix_seed_256_ntt, derive_matrix_seed_ntt, fq4_limb_weights,
    gadget_weighted_packed_fq4_term, i64_to_f, is_canonical_rq, pack_fq4_scalars, packed_fq4_rings,
    CtRow, LinearRelation, LinearRow, MatrixDomain, PackedFq4GadgetSpec, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    eq_eval_ext, eq_table_ext, eval_freq_weights_at,
    prove_block_weighted_sc2_ext, prove_masked_block_weighted_sc2_ext,
    prove_masked_sc1_source, prove_sc1_fq4_tables_ext,
    sample_fq4_from_rng, verify_freq_weighted_sc2_ext, verify_masked_fused_range_cubic_ext,
    verify_masked_sc1_ext, verify_sumcheck_ext, CubicSumcheckProof4, CubicUniSumMask4,
    MaskedSc1Proof4, MaskedSc2Proof4, NormSegments, Sc1Source, SumcheckProof4, Transcript,
    UniSumMask4,
};
use crate::xof::Shake256;
use crate::zk::{self, Shake256Rng, ZkRng};
use crate::clock::Instant;
use zkd_jpeg_core::{
    plane_count, weighted_planes_padded, Coeffs,
    DownscaleOperator, LinearTone, Orientation, QuantTables, MCU_BLOCKS,
};

const HOP2_DIV_DESC_DOMAIN: &[u8] = b"zkdrk-hop2-div-desc-v1";
const HOP2_DIV_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop2-div-v1";
const HOP2_DIV_ZK_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop2-div-zk-v1";
const HOP2_DIV_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-hop2-div-hedged-rng-v1";
const HOP2_DIV_PROFILE_SEED_DOMAIN: &[u8] = b"zkdrk-hop2-div-profile-seed-v1";
const HOP2_DIV_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop2-div-profile-digest-v1";
const MAX_TUNED_RANK: usize = 64;
const BYTES_PER_RQ: usize = D * 8;
const BYTES_PER_FQ4: usize = 32;

/// Public descriptor for a `D_div > 1` Hop 2 edit (requantization, `2x` DCT-domain downscale, or
/// lossless orientation with a linear tone map followed by requantization).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hop2DivDesc {
    /// Coefficient-domain requantization `Q_in -> Q_out` (`zkd_jpeg_core::requantize`).
    Requantize {
        width: usize,
        height: usize,
        q_in: QuantTables,
        q_out: QuantTables,
    },
    /// `2x` DCT-domain box-filter downscale (`zkd_jpeg_core::DownscaleOperator::downscale_2x`).
    Downscale2x {
        in_width: usize,
        in_height: usize,
        scale_shift: u32,
        q_in: QuantTables,
        q_out: QuantTables,
    },
    /// MCU-aligned lossless orientation, linear tone map, and requantization
    /// (`zkd_jpeg_core::orient_tone_requantize`): with `K = tone.gain_den`, every output
    /// coefficient satisfies `K Q'_f c'_f + rem_f - floor(K Q'_f / 2) =
    /// g sigma_f Q_in[tau f] c[pi j][tau f] + O_f` with `0 <= rem_f < K Q'_f`.
    OrientTone {
        in_width: usize,
        in_height: usize,
        orient: Orientation,
        tone: LinearTone,
        q_in: QuantTables,
        q_out: QuantTables,
    },
}

impl Hop2DivDesc {
    /// Explicit transcript mode tag (`5` = Requantize, `6` = Downscale2x, `7` = OrientTone).
    #[inline]
    pub const fn edit_mode_tag(&self) -> u8 {
        match self {
            Self::Requantize { .. } => 5,
            Self::Downscale2x { .. } => 6,
            Self::OrientTone { .. } => 7,
        }
    }

    #[inline]
    pub const fn in_dims(&self) -> (usize, usize) {
        match self {
            Self::Requantize { width, height, .. } => (*width, *height),
            Self::Downscale2x { in_width, in_height, .. }
            | Self::OrientTone { in_width, in_height, .. } => (*in_width, *in_height),
        }
    }

    #[inline]
    pub const fn out_dims(&self) -> (usize, usize) {
        match self {
            Self::Requantize { width, height, .. } => (*width, *height),
            Self::Downscale2x { in_width, in_height, .. } => (*in_width / 2, *in_height / 2),
            Self::OrientTone { in_width, in_height, orient, .. } => orient.out_dims(*in_width, *in_height),
        }
    }

    /// Common divisor scale `K` in `D_f = K * Q'_f`.
    #[inline]
    pub const fn scale(&self) -> u64 {
        match self {
            Self::Requantize { .. } => 1,
            Self::Downscale2x { scale_shift, .. } => 1u64 << *scale_shift,
            Self::OrientTone { tone, .. } => tone.gain_den as u64,
        }
    }

    #[inline]
    pub fn q_in(&self) -> &QuantTables {
        match self {
            Self::Requantize { q_in, .. } | Self::Downscale2x { q_in, .. } | Self::OrientTone { q_in, .. } => q_in,
        }
    }

    #[inline]
    pub fn q_out(&self) -> &QuantTables {
        match self {
            Self::Requantize { q_out, .. } | Self::Downscale2x { q_out, .. } | Self::OrientTone { q_out, .. } => q_out,
        }
    }

    /// Required number of weighted remainder bit-planes `L_rem = ceil(log2(K * max Q'_f))`.
    pub fn rem_planes(&self) -> Result<usize, Hop2Error> {
        let q_out = self.q_out();
        q_out.validate()?;
        let scale = match self {
            Self::Requantize { .. } => 1,
            Self::Downscale2x { scale_shift, .. } => {
                if !(zkd_jpeg_core::MIN_SCALE_SHIFT..=zkd_jpeg_core::MAX_SCALE_SHIFT).contains(scale_shift) {
                    return Err(Hop2Error::Descriptor("invalid downscale scale shift"));
                }
                1u64 << scale_shift
            }
            Self::OrientTone { tone, .. } => {
                tone.validate()?;
                u64::from(tone.gain_den)
            }
        };
        let max_mod = scale
            .checked_mul(u64::from(q_out.max_entry()))
            .ok_or(Hop2Error::Descriptor("modulus overflow"))?;
        let l_rem = plane_count(max_mod)?;
        if l_rem == 0 {
            return Err(Hop2Error::Descriptor("divisor-bearing edit requires max(K * Q'_f) >= 2"));
        }
        Ok(l_rem)
    }

    /// Canonical little-endian wire encoding of every descriptor field.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(300);
        out.extend_from_slice(HOP2_DIV_DESC_DOMAIN);
        out.push(self.edit_mode_tag());
        let (in_w, in_h) = self.in_dims();
        out.extend_from_slice(&(in_w as u64).to_le_bytes());
        out.extend_from_slice(&(in_h as u64).to_le_bytes());
        if let Self::Downscale2x { scale_shift, .. } = self {
            out.extend_from_slice(&scale_shift.to_le_bytes());
        }
        if let Self::OrientTone { orient, tone, .. } = self {
            out.push(orient.tag());
            out.extend_from_slice(&tone.gain_num_luma.to_le_bytes());
            out.extend_from_slice(&tone.gain_num_chroma.to_le_bytes());
            out.extend_from_slice(&tone.gain_den.to_le_bytes());
            out.extend_from_slice(&tone.dc_offset_luma.to_le_bytes());
        }
        for qt in [self.q_in(), self.q_out()] {
            for &v in &qt.luma {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &qt.chroma {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }
}

/// Compiled public map of an [`Hop2DivDesc::OrientTone`] edit, shared by the Hop 2 and Hop 3
/// operators.
///
/// Output coefficient `(j, f)` reads exactly one input coefficient `(pi(j), tau(f))` with the
/// signed row weight `w[ch][f] = g_ch * sigma_f * Q_in[ch][tau f]`. The frequency map `tau` is
/// the identity or the transpose of the `8 x 8` frequency grid, so it is an involution, and the
/// sign `sigma_f` depends only on `f`. The block map `pi` permutes the MCU grid (rotation or
/// mirror) and the four luma blocks inside an MCU; it never mixes luma and chroma.
#[derive(Clone, Debug)]
pub struct OrientToneMap {
    pub orient: Orientation,
    pub in_mcu_cols: usize,
    pub in_mcu_rows: usize,
    pub out_mcu_cols: usize,
    pub out_mcu_rows: usize,
    /// Source frequency `tau(f)` of output frequency `f`.
    pub src_freq: [usize; 64],
    /// Signed row weight `w[ch][f] = g_ch * sigma_f * Q_in[ch][tau f]`.
    pub weight: [[i64; 64]; 2],
    /// Additive constant `O[ch][f] = 8 * K * dc_offset_luma` on the luma DC term, zero elsewhere.
    pub offset: [[i64; 64]; 2],
}

/// `eq(point, i)` from two half-length tables, `eq_hi[i >> mid] * eq_lo[i & (2^mid - 1)]`.
struct SplitEq {
    lo: Vec<Fq4>,
    hi: Vec<Fq4>,
    mid: usize,
}

impl SplitEq {
    fn new(point: &[Fq4]) -> Self {
        let mid = point.len() / 2;
        Self { lo: eq_table_ext(&point[..mid]), hi: eq_table_ext(&point[mid..]), mid }
    }

    #[inline(always)]
    fn at(&self, i: usize) -> Fq4 {
        self.hi[i >> self.mid].mul(self.lo[i & ((1usize << self.mid) - 1)])
    }
}

impl OrientToneMap {
    /// Compile the map for an `in_width x in_height` input with tables `q_in`.
    pub fn new(
        orient: Orientation,
        tone: &LinearTone,
        q_in: &QuantTables,
        in_width: usize,
        in_height: usize,
    ) -> Result<Self, Hop2Error> {
        tone.validate()?;
        q_in.validate()?;
        let (in_mcu_cols, in_mcu_rows) = Coeffs::validate_dimensions(in_width, in_height)?;
        let (out_mcu_cols, out_mcu_rows) = orient.out_dims(in_mcu_cols, in_mcu_rows);
        let mut src_freq = [0usize; 64];
        let mut weight = [[0i64; 64]; 2];
        let mut offset = [[0i64; 64]; 2];
        for f in 0..64 {
            let (sf, sign) = orient.source_freq(f);
            src_freq[f] = sf;
            for ch in 0..2 {
                let (gain, qt) = if ch == 0 {
                    (tone.gain_num_luma, &q_in.luma)
                } else {
                    (tone.gain_num_chroma, &q_in.chroma)
                };
                weight[ch][f] = i64::from(gain) * i64::from(sign) * i64::from(qt[sf]);
            }
        }
        offset[0][0] = 8 * i64::from(tone.gain_den) * i64::from(tone.dc_offset_luma);
        Ok(Self { orient, in_mcu_cols, in_mcu_rows, out_mcu_cols, out_mcu_rows, src_freq, weight, offset })
    }

    /// Compile the map of an `OrientTone` descriptor; `None` for every other edit.
    pub fn from_desc(desc: &Hop2DivDesc) -> Option<Result<Self, Hop2Error>> {
        match desc {
            Hop2DivDesc::OrientTone { in_width, in_height, orient, tone, q_in, .. } => {
                Some(Self::new(*orient, tone, q_in, *in_width, *in_height))
            }
            _ => None,
        }
    }

    /// Input block `pi(out_blk)` read by output block `out_blk`.
    #[inline(always)]
    pub fn src_block(&self, out_blk: usize) -> usize {
        self.orient.source_block(self.in_mcu_cols, self.in_mcu_rows, out_blk)
    }

    /// Output block `pi^{-1}(in_blk)` that reads input block `in_blk`.
    #[inline(always)]
    pub fn out_block(&self, in_blk: usize) -> usize {
        self.orient.inverse().source_block(self.out_mcu_cols, self.out_mcu_rows, in_blk)
    }

    /// Largest absolute row weight `max |w[ch][f]|`.
    pub fn max_abs_weight(&self) -> i64 {
        self.weight.iter().flat_map(|r| r.iter()).map(|w| w.abs()).max().unwrap_or(0)
    }

    /// Transposed frequency vectors indexed by input frequency `p`:
    /// `V[ch][p] = eq_lo[tau(p)] * w[ch][tau(p)]` (`tau` is an involution).
    pub(crate) fn col_vectors(&self, eq_lo: &[Fq4]) -> [[Fq4; 64]; 2] {
        let mut v = [[Fq4::ZERO; 64]; 2];
        for ch in 0..2 {
            for p in 0..64 {
                let f = self.src_freq[p];
                v[ch][p] = eq_lo[f].mul_f(i64_to_f(self.weight[ch][f]));
            }
        }
        v
    }

    /// `SC1` weight table `q[64 * pi(j) + tau(f)] = eq(rho_w, 64 j + f) * w[ch(j)][f]`.
    pub(crate) fn build_q_table(&self, rho_w: &[Fq4], ell_in: usize, out_blocks: usize) -> Vec<Fq4> {
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = eq_table_ext(&rho_w[6..]);
        let v = self.col_vectors(&eq_lo);
        let mut q = vec![Fq4::ZERO; 1usize << ell_in];
        for (blk, &eh) in eq_hi.iter().enumerate().take(out_blocks) {
            let ch = usize::from((blk % MCU_BLOCKS) >= 4);
            let src = self.src_block(blk);
            let dst = &mut q[src * D..(src + 1) * D];
            for p in 0..D {
                dst[p] = eh.mul(v[ch][p]);
            }
        }
        q
    }

    /// Verifier evaluation of the operator MLE `M~(rho_w, sigma_in)`.
    ///
    /// The frequency part is one 64-term sum per class,
    /// `G[ch] = sum_f eq(rho_lo, f) eq(sigma_lo, tau f) w[ch][f]`; the block part
    /// `sum_j eq(rho_hi, j) eq(sigma_hi, pi j)` runs once over the output blocks with split
    /// `eq` tables of about `2 sqrt(blocks)` entries each (three extension multiplications per
    /// block, no `O(blocks)` allocation).
    pub(crate) fn eval_q(&self, rho_w: &[Fq4], sigma_in: &[Fq4], out_blocks: usize) -> Fq4 {
        let eq_r_lo = eq_table_ext(&rho_w[..6]);
        let eq_s_lo = eq_table_ext(&sigma_in[..6]);
        let mut g = [Fq4::ZERO; 2];
        for ch in 0..2 {
            for f in 0..64 {
                let prod = eq_r_lo[f].mul(eq_s_lo[self.src_freq[f]]);
                g[ch] = g[ch].add(prod.mul_f(i64_to_f(self.weight[ch][f])));
            }
        }
        let eq_r = SplitEq::new(&rho_w[6..]);
        let eq_s = SplitEq::new(&sigma_in[6..]);
        let mut acc = [Fq4::ZERO; 2];
        for blk in 0..out_blocks {
            let ch = usize::from((blk % MCU_BLOCKS) >= 4);
            acc[ch] = acc[ch].add(eq_r.at(blk).mul(eq_s.at(self.src_block(blk))));
        }
        acc[0].mul(g[0]).add(acc[1].mul(g[1]))
    }

    /// Reference evaluation of [`Self::eval_q`] over full `eq` tables (tests only).
    #[cfg(test)]
    pub(crate) fn eval_q_linear(&self, rho_w: &[Fq4], sigma_in: &[Fq4], out_blocks: usize) -> Fq4 {
        let eq_r = eq_table_ext(rho_w);
        let eq_s = eq_table_ext(sigma_in);
        let mut acc = Fq4::ZERO;
        for blk in 0..out_blocks {
            let ch = usize::from((blk % MCU_BLOCKS) >= 4);
            let src = self.src_block(blk);
            for f in 0..64 {
                let w = i64_to_f(self.weight[ch][f]);
                acc = acc.add(eq_r[blk * D + f].mul(eq_s[src * D + self.src_freq[f]]).mul_f(w));
            }
        }
        acc
    }
}

/// Compiled public operator for a `D_div > 1` Hop 2 edit (`Requantize`, `Downscale2x` or `OrientTone`).
#[derive(Clone, Debug)]
pub struct Hop2DivOp {
    pub desc: Hop2DivDesc,
    pub in_width: usize,
    pub in_height: usize,
    pub out_width: usize,
    pub out_height: usize,
    pub in_mcu_cols: usize,
    pub in_mcu_rows: usize,
    pub out_mcu_cols: usize,
    pub out_mcu_rows: usize,
    pub in_blocks: usize,
    pub out_blocks: usize,
    pub l_rem: usize,
    /// 11 planes of output divisor weights: `out_freq_weights[l][ch][f] = K * Q'_{ch,f} * 2^l`.
    pub out_freq_weights: Vec<[[u64; 64]; 2]>,
    /// `l_rem` planes of weighted remainder bit-plane weights: `rem_freq_weights[j][ch][f]`.
    pub rem_freq_weights: Vec<[[u64; 64]; 2]>,
    /// Shifted public constant offset `S_tilde[ch][f]` in `D_f * s' + rem - S_tilde = (M s)`.
    pub s_tilde: [[i64; 64]; 2],
    pub downscale: Option<DownscaleOperator>,
    pub orient: Option<OrientToneMap>,
    pub encoding: Vec<u8>,
}

impl Hop2DivOp {
    /// Compile and validate `desc` against `(in_commit, out_commit)` including completeness and
    /// exact lifting guards.
    pub fn new(
        desc: &Hop2DivDesc,
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
    ) -> Result<Self, Hop2Error> {
        let (in_width, in_height) = desc.in_dims();
        let (in_mcu_cols, in_mcu_rows) = Coeffs::validate_dimensions(in_width, in_height)?;
        let (out_width, out_height) = desc.out_dims();
        let (out_mcu_cols, out_mcu_rows) = Coeffs::validate_dimensions(out_width, out_height)?;
        if in_commit.width != in_width || in_commit.height != in_height {
            return Err(Hop2Error::Geometry("descriptor input dims do not match input commitment"));
        }
        if out_commit.width != out_width || out_commit.height != out_height {
            return Err(Hop2Error::Geometry("descriptor output dims do not match output commitment"));
        }
        desc.q_in().validate()?;
        desc.q_out().validate()?;

        let (downscale, k_scale) = match desc {
            Hop2DivDesc::Requantize { q_in, q_out, .. } => {
                // Completeness guard: worst-case requantized value from [-1024, 1023] stays in [-1024, 1023].
                for (t_in, t_out) in [(&q_in.luma, &q_out.luma), (&q_in.chroma, &q_out.chroma)] {
                    for f in 0..64 {
                        let qf = i64::from(t_in[f]);
                        let qpf = i64::from(t_out[f]);
                        let sp = qpf / 2;
                        let hi = (i64::from(COEFF_MAX) * qf + sp).div_euclid(qpf);
                        let lo = (i64::from(COEFF_MIN) * qf + sp).div_euclid(qpf);
                        if hi > i64::from(COEFF_MAX) || lo < i64::from(COEFF_MIN) {
                            return Err(Hop2Error::Descriptor(
                                "requantization Q_out finer than Q_in may exceed [-1024, 1023]",
                            ));
                        }
                    }
                }
                (None, 1u64)
            }
            Hop2DivDesc::Downscale2x { scale_shift, .. } => {
                if !in_mcu_cols.is_multiple_of(2) || !in_mcu_rows.is_multiple_of(2) {
                    return Err(Hop2Error::Geometry(
                        "2x downscale requires width and height to be multiples of 32",
                    ));
                }
                let op = DownscaleOperator::new(*scale_shift)?;
                let scale = op.scale();
                (Some(op), scale)
            }
            Hop2DivDesc::OrientTone { tone, .. } => (None, u64::from(tone.gain_den)),
        };
        let orient = OrientToneMap::from_desc(desc).transpose()?;

        let l_rem = desc.rem_planes()?;
        let q_in = desc.q_in();
        let q_out = desc.q_out();

        // Build per-frequency output weights (11 planes) and remainder weights (l_rem planes).
        let mut out_freq_weights = vec![[[0u64; 64]; 2]; HOP_COEFF_PLANES];
        let mut rem_freq_weights = vec![[[0u64; 64]; 2]; l_rem];
        let mut s_tilde = [[0i64; 64]; 2];

        for ch in 0..2 {
            let qi_tab = if ch == 0 { &q_in.luma } else { &q_in.chroma };
            let qo_tab = if ch == 0 { &q_out.luma } else { &q_out.chroma };
            for f in 0..64 {
                let d_f = k_scale * u64::from(qo_tab[f]);
                for (l, plane_w) in out_freq_weights.iter_mut().enumerate() {
                    plane_w[ch][f] = d_f << l;
                }
                let wp = weighted_planes_padded(k_scale, u64::from(qo_tab[f]), l_rem)?;
                for (j, &w) in wp.iter().enumerate() {
                    rem_freq_weights[j][ch][f] = w;
                }

                // Shifted offset S_tilde[ch][f] in D_f * s' + rem - S_tilde = (M * s).
                let s_prime = (d_f / 2) as i64;
                if let Some(om) = &orient {
                    s_tilde[ch][f] = s_prime
                        + i64::from(COEFF_OFFSET) * (d_f as i64 - om.weight[ch][f])
                        + om.offset[ch][f];
                    continue;
                }
                let row_input_sum: i64 = match &downscale {
                    None => i64::from(qi_tab[f]),
                    Some(ds) => {
                        let mut sum = 0i64;
                        for sub in 0..4 {
                            for p in 0..64 {
                                sum += i64::from(ds.entry(f, sub, p)) * i64::from(qi_tab[p]);
                            }
                        }
                        sum
                    }
                };
                s_tilde[ch][f] = s_prime + i64::from(COEFF_OFFSET) * (d_f as i64 - row_input_sum);
            }
        }

        // Exact lifting guard: ensure |D_f * s' + rem - S_tilde| + |M s| < q / 2.
        let max_d = i128::from(k_scale) * i128::from(q_out.max_entry());
        let max_s_tilde = s_tilde
            .iter()
            .flat_map(|r| r.iter())
            .map(|&v| i128::from(v).abs())
            .max()
            .unwrap_or(0);
        let max_ms = match (&downscale, &orient) {
            (_, Some(om)) => i128::from(om.max_abs_weight()) * 2047,
            (None, None) => i128::from(q_in.max_entry()) * 2047,
            (Some(ds), None) => i128::from(ds.max_row_l1()) * i128::from(q_in.max_entry()) * 2047,
        };
        if max_d * 2048 + max_s_tilde + max_ms >= (P as i128) / 2 {
            return Err(Hop2Error::Descriptor("exact Euclidean lifting bound exceeded"));
        }

        Ok(Self {
            desc: desc.clone(),
            in_width,
            in_height,
            out_width,
            out_height,
            in_mcu_cols,
            in_mcu_rows,
            out_mcu_cols,
            out_mcu_rows,
            in_blocks: in_mcu_cols * in_mcu_rows * MCU_BLOCKS,
            out_blocks: out_mcu_cols * out_mcu_rows * MCU_BLOCKS,
            l_rem,
            out_freq_weights,
            rem_freq_weights,
            s_tilde,
            downscale,
            orient,
            encoding: desc.encode(),
        })
    }

    /// Execute the reference `zkd-jpeg-core` edit and return `(out_coeffs, remainders)`.
    pub fn apply_with_remainders(
        &self,
        src: &Coeffs,
    ) -> Result<(Coeffs, Vec<[u64; 64]>), Hop2Error> {
        self.apply_with_remainders_par(src, 1)
    }

    /// Parallel counterpart of [`Self::apply_with_remainders`] across `threads` workers.
    pub fn apply_with_remainders_par(
        &self,
        src: &Coeffs,
        threads: usize,
    ) -> Result<(Coeffs, Vec<[u64; 64]>), Hop2Error> {
        apply_div_edit_par(&self.desc, self.downscale.as_ref(), src, threads)
    }

    /// Decompose per-coefficient Euclidean remainders into `l_rem` bit-packed `u64` planes and
    /// column-major `col_masks` for `u_rem`.
    pub fn pack_remainders(
        &self,
        remainders: &[[u64; 64]],
        m_rem: usize,
        r_plane_rem: usize,
        threads: usize,
    ) -> Result<(Vec<Vec<u64>>, Vec<u64>), Hop2Error> {
        pack_div_remainders_par(
            &self.desc,
            self.out_blocks,
            self.l_rem,
            remainders,
            m_rem,
            r_plane_rem,
            threads,
        )
    }

    /// Build shifted input table `s_in[x] = c_in[x] + 1024 in [0, 2047]` over `{0, 1}^{ell_in}`.
    pub fn build_shifted_input(
        &self,
        in_coeffs: &Coeffs,
        ell_in: usize,
    ) -> Result<Vec<Fq4>, Hop2Error> {
        if in_coeffs.blocks.len() != self.in_blocks {
            return Err(Hop2Error::Geometry("input block count mismatch"));
        }
        let mut out = vec![Fq4::ZERO; 1usize << ell_in];
        for (blk_idx, blk) in in_coeffs.blocks.iter().enumerate() {
            let base = blk_idx * D;
            for (f, &c) in blk.iter().enumerate() {
                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                    return Err(Hop2Error::CoeffOutOfRange { index: base + f, value: c });
                }
                out[base + f] = Fq4::from_base(F::from_u64((i32::from(c) + COEFF_OFFSET) as u64));
            }
        }
        Ok(out)
    }

    /// Map an output block `(omr, omc, b)` in `Downscale2x` to its four input block indices.
    #[inline]
    fn downscale_src_blocks(&self, omr: usize, omc: usize, b: usize) -> [usize; 4] {
        let m00 = ((2 * omr) * self.in_mcu_cols + (2 * omc)) * MCU_BLOCKS;
        let m01 = ((2 * omr) * self.in_mcu_cols + (2 * omc + 1)) * MCU_BLOCKS;
        let m10 = ((2 * omr + 1) * self.in_mcu_cols + (2 * omc)) * MCU_BLOCKS;
        let m11 = ((2 * omr + 1) * self.in_mcu_cols + (2 * omc + 1)) * MCU_BLOCKS;
        match b {
            0 => [m00, m00 + 1, m00 + 2, m00 + 3],
            1 => [m01, m01 + 1, m01 + 2, m01 + 3],
            2 => [m10, m10 + 1, m10 + 2, m10 + 3],
            3 => [m11, m11 + 1, m11 + 2, m11 + 3],
            4 => [m00 + 4, m01 + 4, m10 + 4, m11 + 4],
            5 => [m00 + 5, m01 + 5, m10 + 5, m11 + 5],
            _ => unreachable!(),
        }
    }

    /// Build the `SC1` weight table `q_in[x] = (M^T eq(rho_w))[x]` of length `2^ell_in`.
    pub fn build_q_table(&self, rho_w: &[Fq4], ell_in: usize) -> Vec<Fq4> {
        if let Some(om) = &self.orient {
            return om.build_q_table(rho_w, ell_in, self.out_blocks);
        }
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = eq_table_ext(&rho_w[6..]);
        let q_in = self.desc.q_in();
        let mut q = vec![Fq4::ZERO; 1usize << ell_in];

        match &self.downscale {
            None => {
                // Requantize: diagonal `q[64 * blk + f] = eq(rho_w, 64 * blk + f) * Q_in[ch, f]`.
                let mut v_ch = [[Fq4::ZERO; 64]; 2];
                for f in 0..64 {
                    v_ch[0][f] = eq_lo[f].mul_f(F::from_u64(u64::from(q_in.luma[f])));
                    v_ch[1][f] = eq_lo[f].mul_f(F::from_u64(u64::from(q_in.chroma[f])));
                }
                for blk in 0..self.out_blocks {
                    let ch = usize::from((blk % MCU_BLOCKS) >= 4);
                    let eh = eq_hi[blk];
                    let dst = &mut q[blk * D..(blk + 1) * D];
                    for f in 0..D {
                        dst[f] = eh.mul(v_ch[ch][f]);
                    }
                }
            }
            Some(ds) => {
                // Downscale2x: precompute `v_sub[ch][sub][p] = Q_in[ch, p] * sum_f eq_lo[f] * R_int[f, sub, p]`.
                let mut v_sub = [[[Fq4::ZERO; 64]; 4]; 2];
                for sub in 0..4 {
                    for p in 0..64 {
                        let mut acc = Fq4::ZERO;
                        for f in 0..64 {
                            let r = ds.entry(f, sub, p);
                            if r != 0 {
                                acc = acc.add(eq_lo[f].mul_f(i64_to_f(i64::from(r))));
                            }
                        }
                        v_sub[0][sub][p] = acc.mul_f(F::from_u64(u64::from(q_in.luma[p])));
                        v_sub[1][sub][p] = acc.mul_f(F::from_u64(u64::from(q_in.chroma[p])));
                    }
                }
                for omr in 0..self.out_mcu_rows {
                    for omc in 0..self.out_mcu_cols {
                        let out_mcu_base = (omr * self.out_mcu_cols + omc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            let out_blk = out_mcu_base + b;
                            let ch = usize::from(b >= 4);
                            let eh = eq_hi[out_blk];
                            let srcs = self.downscale_src_blocks(omr, omc, b);
                            for (sub, &src_blk) in srcs.iter().enumerate() {
                                let dst = &mut q[src_blk * D..(src_blk + 1) * D];
                                for p in 0..D {
                                    dst[p] = dst[p].add(eh.mul(v_sub[ch][sub][p]));
                                }
                            }
                        }
                    }
                }
            }
        }
        q
    }

    /// Block-factored verifier evaluation of `S_tilde~(rho_w)`.
    pub fn eval_offset(&self, rho_w: &[Fq4]) -> Fq4 {
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let mut s_blk = [Fq4::ZERO; 2];
        for ch in 0..2 {
            for f in 0..64 {
                s_blk[ch] = s_blk[ch].add(eq_lo[f].mul_f(i64_to_f(self.s_tilde[ch][f])));
            }
        }
        let bits: Vec<[Fq4; 2]> = rho_w[6..].iter().map(|&r| crate::mle_fst::eq_bit(r)).collect();
        let (sum_luma, sum_chroma) = crate::mle_fst::luma_chroma_sums(&bits, self.out_blocks);
        sum_luma.mul(s_blk[0]).add(sum_chroma.mul(s_blk[1]))
    }

    /// Block-factored verifier evaluation of `(q_in~(sigma_in), S_tilde~(rho_w))`.
    pub fn eval_q_and_offset(&self, rho_w: &[Fq4], sigma_in: &[Fq4]) -> (Fq4, Fq4) {
        let eq_r_lo = eq_table_ext(&rho_w[..6]);
        let eq_s_lo = eq_table_ext(&sigma_in[..6]);
        let q_in = self.desc.q_in();

        let s_off = self.eval_offset(rho_w);
        if let Some(om) = &self.orient {
            return (om.eval_q(rho_w, sigma_in, self.out_blocks), s_off);
        }
        let q_val = match &self.downscale {
            None => {
                let mut g_q = [Fq4::ZERO; 2];
                for f in 0..64 {
                    let prod = eq_r_lo[f].mul(eq_s_lo[f]);
                    g_q[0] = g_q[0].add(prod.mul_f(F::from_u64(u64::from(q_in.luma[f]))));
                    g_q[1] = g_q[1].add(prod.mul_f(F::from_u64(u64::from(q_in.chroma[f]))));
                }
                let bits = crate::mle_fst::eq_pair_bits(&rho_w[6..], &sigma_in[6..]);
                let (sum_l, sum_c) = crate::mle_fst::luma_chroma_sums(&bits, self.out_blocks);
                sum_l.mul(g_q[0]).add(sum_c.mul(g_q[1]))
            }
            Some(ds) => {
                let eq_r_hi = eq_table_ext(&rho_w[6..]);
                let eq_s_hi = eq_table_ext(&sigma_in[6..]);
                let mut g_sub = [[Fq4::ZERO; 4]; 2];
                for sub in 0..4 {
                    for p in 0..64 {
                        let mut acc = Fq4::ZERO;
                        for f in 0..64 {
                            let r = ds.entry(f, sub, p);
                            if r != 0 {
                                acc = acc.add(eq_r_lo[f].mul_f(i64_to_f(i64::from(r))));
                            }
                        }
                        let ep = acc.mul(eq_s_lo[p]);
                        g_sub[0][sub] =
                            g_sub[0][sub].add(ep.mul_f(F::from_u64(u64::from(q_in.luma[p]))));
                        g_sub[1][sub] =
                            g_sub[1][sub].add(ep.mul_f(F::from_u64(u64::from(q_in.chroma[p]))));
                    }
                }
                let mut acc = Fq4::ZERO;
                for omr in 0..self.out_mcu_rows {
                    for omc in 0..self.out_mcu_cols {
                        let out_mcu_base = (omr * self.out_mcu_cols + omc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            let out_blk = out_mcu_base + b;
                            let ch = usize::from(b >= 4);
                            let er = eq_r_hi[out_blk];
                            let srcs = self.downscale_src_blocks(omr, omc, b);
                            let mut blk_sum = Fq4::ZERO;
                            for (sub, &src_blk) in srcs.iter().enumerate() {
                                blk_sum = blk_sum.add(g_sub[ch][sub].mul(eq_s_hi[src_blk]));
                            }
                            acc = acc.add(er.mul(blk_sum));
                        }
                    }
                }
                acc
            }
        };
        (q_val, s_off)
    }

    #[cfg(test)]
    pub(crate) fn eval_offset_linear(&self, rho_w: &[Fq4]) -> Fq4 {
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = eq_table_ext(&rho_w[6..]);
        let mut s_blk = [Fq4::ZERO; 2];
        for ch in 0..2 {
            for f in 0..64 {
                s_blk[ch] = s_blk[ch].add(eq_lo[f].mul_f(i64_to_f(self.s_tilde[ch][f])));
            }
        }
        let mut sum_luma = Fq4::ZERO;
        let mut sum_chroma = Fq4::ZERO;
        for blk in 0..self.out_blocks {
            if (blk % MCU_BLOCKS) < 4 {
                sum_luma = sum_luma.add(eq_hi[blk]);
            } else {
                sum_chroma = sum_chroma.add(eq_hi[blk]);
            }
        }
        sum_luma.mul(s_blk[0]).add(sum_chroma.mul(s_blk[1]))
    }

    /// Linear-time form of `eval_q_and_offset` (reference for tests).
    #[cfg(test)]
    pub(crate) fn eval_q_and_offset_linear(&self, rho_w: &[Fq4], sigma_in: &[Fq4]) -> (Fq4, Fq4) {
        let eq_r_lo = eq_table_ext(&rho_w[..6]);
        let eq_r_hi = eq_table_ext(&rho_w[6..]);
        let eq_s_lo = eq_table_ext(&sigma_in[..6]);
        let eq_s_hi = eq_table_ext(&sigma_in[6..]);
        let q_in = self.desc.q_in();

        let s_off = self.eval_offset_linear(rho_w);
        if let Some(om) = &self.orient {
            return (om.eval_q_linear(rho_w, sigma_in, self.out_blocks), s_off);
        }
        let q_val = match &self.downscale {
            None => {
                let mut g_q = [Fq4::ZERO; 2];
                for f in 0..64 {
                    let prod = eq_r_lo[f].mul(eq_s_lo[f]);
                    g_q[0] = g_q[0].add(prod.mul_f(F::from_u64(u64::from(q_in.luma[f]))));
                    g_q[1] = g_q[1].add(prod.mul_f(F::from_u64(u64::from(q_in.chroma[f]))));
                }
                let mut sum_l = Fq4::ZERO;
                let mut sum_c = Fq4::ZERO;
                for blk in 0..self.out_blocks {
                    let p = eq_r_hi[blk].mul(eq_s_hi[blk]);
                    if (blk % MCU_BLOCKS) < 4 {
                        sum_l = sum_l.add(p);
                    } else {
                        sum_c = sum_c.add(p);
                    }
                }
                sum_l.mul(g_q[0]).add(sum_c.mul(g_q[1]))
            }
            Some(ds) => {
                let mut g_sub = [[Fq4::ZERO; 4]; 2];
                for sub in 0..4 {
                    for p in 0..64 {
                        let mut acc = Fq4::ZERO;
                        for f in 0..64 {
                            let r = ds.entry(f, sub, p);
                            if r != 0 {
                                acc = acc.add(eq_r_lo[f].mul_f(i64_to_f(i64::from(r))));
                            }
                        }
                        let ep = acc.mul(eq_s_lo[p]);
                        g_sub[0][sub] =
                            g_sub[0][sub].add(ep.mul_f(F::from_u64(u64::from(q_in.luma[p]))));
                        g_sub[1][sub] =
                            g_sub[1][sub].add(ep.mul_f(F::from_u64(u64::from(q_in.chroma[p]))));
                    }
                }
                let mut acc = Fq4::ZERO;
                for omr in 0..self.out_mcu_rows {
                    for omc in 0..self.out_mcu_cols {
                        let out_mcu_base = (omr * self.out_mcu_cols + omc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            let out_blk = out_mcu_base + b;
                            let ch = usize::from(b >= 4);
                            let er = eq_r_hi[out_blk];
                            let srcs = self.downscale_src_blocks(omr, omc, b);
                            let mut blk_sum = Fq4::ZERO;
                            for (sub, &src_blk) in srcs.iter().enumerate() {
                                blk_sum = blk_sum.add(g_sub[ch][sub].mul(eq_s_hi[src_blk]));
                            }
                            acc = acc.add(er.mul(blk_sum));
                        }
                    }
                }
                acc
            }
        };
        (q_val, s_off)
    }

    /// Compute the quadratic and linear Schnorr coefficients `(A_l, B_l)` for a per-frequency
    /// weighted `SC2` (`A_l = gamma * eq(tau, sigma) * beta^l`, `B_l = v_evals[l] - A_l`).
    pub fn weighted_nu_quad_coeffs(
        num_blocks: usize,
        freq_weights: &[[[u64; 64]; 2]],
        rho_w: &[Fq4],
        tau_w: &[Fq4],
        sigma: &[Fq4],
        gamma: Fq4,
        beta_bit: Fq4,
    ) -> (Vec<Fq4>, Vec<Fq4>) {
        let v_evals = eval_freq_weights_at(num_blocks, freq_weights, rho_w, sigma);
        let gamma_eq_tau = gamma.mul(eq_eval_ext(tau_w, sigma));
        let l_planes = freq_weights.len();
        let mut a_c = Vec::with_capacity(l_planes);
        let mut b_c = Vec::with_capacity(l_planes);
        let mut bp = Fq4::ONE;
        for &v_l in &v_evals {
            let a_l = gamma_eq_tau.mul(bp);
            a_c.push(a_l);
            b_c.push(v_l.sub(a_l));
            bp = bp.mul(beta_bit);
        }
        (a_c, b_c)
    }

    pub fn absorb(&self, tr: &mut Transcript) {
        tr.absorb_bytes(b"hop2_div_desc", &self.encoding);
        tr.absorb_u64(b"hop2_div_in_w", self.in_width as u64);
        tr.absorb_u64(b"hop2_div_in_h", self.in_height as u64);
        tr.absorb_u64(b"hop2_div_out_w", self.out_width as u64);
        tr.absorb_u64(b"hop2_div_out_h", self.out_height as u64);
        tr.absorb_u64(b"hop2_div_l_rem", self.l_rem as u64);
    }
}

const DIV_FREQ_VARS: usize = 6;

#[derive(Clone, Copy)]
struct SyncU64MutPtr(*mut u64);
// SAFETY: workers write strictly disjoint block indices within pre-allocated plane buffers.
unsafe impl Send for SyncU64MutPtr {}
unsafe impl Sync for SyncU64MutPtr {}

/// Transpose a `64 x 64` bit matrix in place (LSB-first: bit `j` of `a[f]` moves to bit `f` of
/// `a[j]`). Used to pack 64 per-frequency remainder bit words into `l_rem` `u64` plane words in
/// six branchless butterfly stages without heap allocation.
#[inline]
fn transpose_bits_64x64(a: &mut [u64; 64]) {
    const MASKS: [(usize, u64); 6] = [
        (1, 0x5555_5555_5555_5555),
        (2, 0x3333_3333_3333_3333),
        (4, 0x0F0F_0F0F_0F0F_0F0F),
        (8, 0x00FF_00FF_00FF_00FF),
        (16, 0x0000_FFFF_0000_FFFF),
        (32, 0x0000_0000_FFFF_FFFF),
    ];
    for &(s, m) in &MASKS {
        let mut r0 = 0usize;
        while r0 < 64 {
            for i in 0..s {
                let u = r0 + i;
                let v = u + s;
                let t = ((a[u] >> s) ^ a[v]) & m;
                a[v] ^= t;
                a[u] ^= t << s;
            }
            r0 += 2 * s;
        }
    }
}

/// Parallel `apply_with_remainders` shared by Hop 2 and Hop 3 division operators.
pub(crate) fn apply_div_edit_par(
    desc: &Hop2DivDesc,
    downscale: Option<&DownscaleOperator>,
    src: &Coeffs,
    threads: usize,
) -> Result<(Coeffs, Vec<[u64; 64]>), Hop2Error> {
    src.validate()?;
    desc.q_in().validate()?;
    desc.q_out().validate()?;
    let threads = threads.max(1);

    match desc {
        Hop2DivDesc::Requantize { q_in, q_out, .. } => {
            let n = src.blocks.len();
            let mut q_old_i64 = [[0i64; D]; 2];
            let mut q_new_i64 = [[0i64; D]; 2];
            let mut s_prime_i64 = [[0i64; D]; 2];
            for ch in 0..2 {
                let qo = if ch == 0 { &q_in.luma } else { &q_in.chroma };
                let qn = if ch == 0 { &q_out.luma } else { &q_out.chroma };
                for f in 0..D {
                    q_old_i64[ch][f] = i64::from(qo[f]);
                    q_new_i64[ch][f] = i64::from(qn[f]);
                    s_prime_i64[ch][f] = i64::from(qn[f]) / 2;
                }
            }
            // SAFETY: the all-zero bit pattern is valid for `[i16; 64]` and `[u64; 64]`.
            let mut out_blocks: Vec<[i16; D]> = unsafe { crate::pool::zeroed_vec(n) };
            // SAFETY: the all-zero bit pattern is valid for `[u64; 64]`.
            let mut remainders: Vec<[u64; D]> = unsafe { crate::pool::zeroed_vec(n) };
            if n > 0 {
                let chunk_len = crate::pool::split_len(n, threads).max(1);
                let items: Vec<(&mut [[i16; D]], &mut [[u64; D]])> = out_blocks
                    .chunks_mut(chunk_len)
                    .zip(remainders.chunks_mut(chunk_len))
                    .collect();
                let in_blks = &src.blocks[..];
                let res = crate::pool::par_map_items(threads, items, |ci, (ob, rb)| {
                    let start = ci * chunk_len;
                    for i in 0..ob.len() {
                        let idx = start + i;
                        let ch = usize::from((idx % MCU_BLOCKS) >= 4);
                        let qo = &q_old_i64[ch];
                        let qn = &q_new_i64[ch];
                        let sp = &s_prime_i64[ch];
                        let src_blk = &in_blks[idx];
                        let dst_c = &mut ob[i];
                        let dst_r = &mut rb[i];
                        for f in 0..D {
                            let num = qo[f] * i64::from(src_blk[f]) + sp[f];
                            let c_prime = num.div_euclid(qn[f]);
                            let rem = num.rem_euclid(qn[f]);
                            let c = i16::try_from(c_prime).map_err(|_| {
                                Hop2Error::Jpeg(zkd_jpeg_core::JpegCoreError::CoeffOutOfRange {
                                    value: c_prime,
                                    detail: "requantized coefficient exceeds i16",
                                })
                            })?;
                            if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                                return Err(Hop2Error::CoeffOutOfRange {
                                    index: idx * D + f,
                                    value: c,
                                });
                            }
                            dst_c[f] = c;
                            dst_r[f] = rem as u64;
                        }
                    }
                    Ok(())
                });
                for r in res {
                    r?;
                }
            }
            Ok((
                Coeffs {
                    width: src.width,
                    height: src.height,
                    mcu_cols: src.mcu_cols,
                    mcu_rows: src.mcu_rows,
                    blocks: out_blocks,
                },
                remainders,
            ))
        }
        Hop2DivDesc::Downscale2x { q_in, q_out, .. } => {
            if !src.mcu_cols.is_multiple_of(2) || !src.mcu_rows.is_multiple_of(2) {
                return Err(Hop2Error::Jpeg(zkd_jpeg_core::JpegCoreError::InvalidDimensions {
                    width: src.width,
                    height: src.height,
                    detail: "2x downscale requires width and height to be multiples of 32",
                }));
            }
            let ds = downscale.expect("downscale operator");
            let out_mcu_cols = src.mcu_cols / 2;
            let out_mcu_rows = src.mcu_rows / 2;
            let num_out_mcus = out_mcu_cols * out_mcu_rows;
            let total_blocks = num_out_mcus * MCU_BLOCKS;
            // SAFETY: the all-zero bit pattern is valid for `[i16; 64]` and `[u64; 64]`.
            let mut out_blocks: Vec<[i16; D]> = unsafe { crate::pool::zeroed_vec(total_blocks) };
            // SAFETY: the all-zero bit pattern is valid for `[u64; 64]`.
            let mut remainders: Vec<[u64; D]> = unsafe { crate::pool::zeroed_vec(total_blocks) };
            if num_out_mcus > 0 {
                let mcu_chunk = crate::pool::split_len(num_out_mcus, threads).max(1);
                let blk_chunk = mcu_chunk * MCU_BLOCKS;
                let items: Vec<(&mut [[i16; D]], &mut [[u64; D]])> = out_blocks
                    .chunks_mut(blk_chunk)
                    .zip(remainders.chunks_mut(blk_chunk))
                    .collect();
                let scale = ds.scale();
                let res = crate::pool::par_map_items(threads, items, |ci, (ob, rb)| {
                    let mcu_start = ci * mcu_chunk;
                    let mcu_cnt = ob.len() / MCU_BLOCKS;
                    for mi in 0..mcu_cnt {
                        let out_mcu = mcu_start + mi;
                        let omr = out_mcu / out_mcu_cols;
                        let omc = out_mcu % out_mcu_cols;
                        let m00 = src.mcu(2 * omr, 2 * omc);
                        let m01 = src.mcu(2 * omr, 2 * omc + 1);
                        let m10 = src.mcu(2 * omr + 1, 2 * omc);
                        let m11 = src.mcu(2 * omr + 1, 2 * omc + 1);
                        let group_inputs: [[&[i16; D]; 4]; MCU_BLOCKS] = [
                            [&m00[0], &m00[1], &m00[2], &m00[3]],
                            [&m01[0], &m01[1], &m01[2], &m01[3]],
                            [&m10[0], &m10[1], &m10[2], &m10[3]],
                            [&m11[0], &m11[1], &m11[2], &m11[3]],
                            [&m00[4], &m01[4], &m10[4], &m11[4]],
                            [&m00[5], &m01[5], &m10[5], &m11[5]],
                        ];
                        for (blk_in_mcu, inputs) in group_inputs.iter().enumerate() {
                            let q_in_tab = q_in.for_block(blk_in_mcu);
                            let q_out_tab = q_out.for_block(blk_in_mcu);
                            let mut deq = [[0i64; D]; 4];
                            for sub in 0..4 {
                                for f in 0..D {
                                    deq[sub][f] =
                                        i64::from(inputs[sub][f]) * i64::from(q_in_tab[f]);
                                }
                            }
                            let raw = ds.apply_4blocks(&deq);
                            let blk_idx = out_mcu * MCU_BLOCKS + blk_in_mcu;
                            let dst_c = &mut ob[mi * MCU_BLOCKS + blk_in_mcu];
                            let dst_r = &mut rb[mi * MCU_BLOCKS + blk_in_mcu];
                            for f in 0..D {
                                let q_out_f = q_out_tab[f];
                                let step = (scale * u64::from(q_out_f)) as i64;
                                let s_prime = ds.offset(q_out_f);
                                let num = raw[f] + s_prime;
                                let c_prime = num.div_euclid(step);
                                let rem = num.rem_euclid(step);
                                let c = i16::try_from(c_prime).map_err(|_| {
                                    Hop2Error::Jpeg(
                                        zkd_jpeg_core::JpegCoreError::CoeffOutOfRange {
                                            value: c_prime,
                                            detail: "downscaled coefficient exceeds i16",
                                        },
                                    )
                                })?;
                                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                                    return Err(Hop2Error::CoeffOutOfRange {
                                        index: blk_idx * D + f,
                                        value: c,
                                    });
                                }
                                dst_c[f] = c;
                                dst_r[f] = rem as u64;
                            }
                        }
                    }
                    Ok(())
                });
                for r in res {
                    r?;
                }
            }
            Ok((
                Coeffs {
                    width: out_mcu_cols * 16,
                    height: out_mcu_rows * 16,
                    mcu_cols: out_mcu_cols,
                    mcu_rows: out_mcu_rows,
                    blocks: out_blocks,
                },
                remainders,
            ))
        }
        Hop2DivDesc::OrientTone { in_width, in_height, orient, tone, q_out, .. } => {
            let om = OrientToneMap::from_desc(desc).expect("orient-tone descriptor")?;
            if src.width != *in_width || src.height != *in_height {
                return Err(Hop2Error::Geometry("input dimensions do not match descriptor"));
            }
            let (out_w, out_h) = orient.out_dims(*in_width, *in_height);
            let n = src.blocks.len();
            let k = i64::from(tone.gain_den);
            // Per-class steps `K Q'_f` and additive terms `O_f + floor(K Q'_f / 2)`.
            let mut step = [[0i64; D]; 2];
            let mut add = [[0i64; D]; 2];
            for ch in 0..2 {
                let qn = if ch == 0 { &q_out.luma } else { &q_out.chroma };
                for f in 0..D {
                    step[ch][f] = k * i64::from(qn[f]);
                    add[ch][f] = om.offset[ch][f] + step[ch][f] / 2;
                }
            }
            // SAFETY: the all-zero bit pattern is valid for `[i16; 64]`.
            let mut out_blocks: Vec<[i16; D]> = unsafe { crate::pool::zeroed_vec(n) };
            // SAFETY: the all-zero bit pattern is valid for `[u64; 64]`.
            let mut remainders: Vec<[u64; D]> = unsafe { crate::pool::zeroed_vec(n) };
            if n > 0 {
                let chunk_len = crate::pool::split_len(n, threads).max(1);
                let items: Vec<(&mut [[i16; D]], &mut [[u64; D]])> = out_blocks
                    .chunks_mut(chunk_len)
                    .zip(remainders.chunks_mut(chunk_len))
                    .collect();
                // Baseline JPEG range: DC in [-1024, 1023], AC in [-1023, 1023].
                let mut lo = [-i64::from(COEFF_MAX); D];
                lo[0] = i64::from(COEFF_MIN);
                let (in_blks, om, step, add, lo) = (&src.blocks[..], &om, &step, &add, &lo);
                let res = crate::pool::par_map_items(threads, items, |ci, (ob, rb)| {
                    let start = ci * chunk_len;
                    for i in 0..ob.len() {
                        let idx = start + i;
                        let ch = usize::from((idx % MCU_BLOCKS) >= 4);
                        let src_blk = &in_blks[om.src_block(idx)];
                        let (w, st, ad) = (&om.weight[ch], &step[ch], &add[ch]);
                        for f in 0..D {
                            let num = w[f] * i64::from(src_blk[om.src_freq[f]]) + ad[f];
                            let c_prime = num.div_euclid(st[f]);
                            if !(lo[f]..=i64::from(COEFF_MAX)).contains(&c_prime) {
                                return Err(Hop2Error::Jpeg(
                                    zkd_jpeg_core::JpegCoreError::CoeffOutOfRange {
                                        value: c_prime,
                                        detail: "oriented tone coefficient exceeds baseline range",
                                    },
                                ));
                            }
                            ob[i][f] = c_prime as i16;
                            rb[i][f] = num.rem_euclid(st[f]) as u64;
                        }
                    }
                    Ok(())
                });
                for r in res {
                    r?;
                }
            }
            Ok((
                Coeffs {
                    width: out_w,
                    height: out_h,
                    mcu_cols: om.out_mcu_cols,
                    mcu_rows: om.out_mcu_rows,
                    blocks: out_blocks,
                },
                remainders,
            ))
        }
    }
}

#[derive(Clone, Copy)]
struct RemDecompSpec {
    modulus: u64,
    low_cap: u64,
    bias: u64,
}

/// Parallel zero-allocation `pack_remainders` shared by Hop 2 and Hop 3 division operators.
pub(crate) fn pack_div_remainders_par(
    desc: &Hop2DivDesc,
    out_blocks: usize,
    l_rem: usize,
    remainders: &[[u64; 64]],
    m_rem: usize,
    r_plane_rem: usize,
    threads: usize,
) -> Result<(Vec<Vec<u64>>, Vec<u64>), Hop2Error> {
    if remainders.len() != out_blocks {
        return Err(Hop2Error::Geometry("remainder block count mismatch"));
    }
    let k_scale = desc.scale();
    let q_out = desc.q_out();

    assert!(l_rem <= 64, "remainder plane count exceeds u64 width");
    let mut specs = [[RemDecompSpec { modulus: 1, low_cap: 1, bias: 0 }; D]; 2];
    for ch in 0..2 {
        let qt = if ch == 0 { &q_out.luma } else { &q_out.chroma };
        for f in 0..D {
            let q_f = u64::from(qt[f]);
            let m = k_scale.checked_mul(q_f).ok_or(zkd_jpeg_core::JpegCoreError::InvalidModulus {
                k_scale,
                q_val: q_f,
            })?;
            if m == 0 {
                return Err(zkd_jpeg_core::JpegCoreError::InvalidModulus { k_scale, q_val: q_f }
                    .into());
            }
            let l_f = plane_count(m)?;
            if l_rem < l_f {
                return Err(zkd_jpeg_core::JpegCoreError::InsufficientPlanes {
                    required: l_f,
                    provided: l_rem,
                }
                .into());
            }
            if l_f > 0 {
                let low_cap = 1u64 << (l_f - 1);
                let top_weight = m - low_cap;
                specs[ch][f] = RemDecompSpec { modulus: m, low_cap, bias: low_cap - top_weight };
            }
        }
    }

    let mut packed: Vec<Vec<u64>> = (0..l_rem)
        .map(|_| {
            // SAFETY: `0u64` is a valid bit pattern.
            unsafe { crate::pool::zeroed_vec(out_blocks) }
        })
        .collect();
    let ptrs: Vec<SyncU64MutPtr> = packed.iter_mut().map(|v| SyncU64MutPtr(v.as_mut_ptr())).collect();
    let line_groups = out_blocks.div_ceil(8);
    if line_groups > 0 {
        let res = crate::pool::par_map_range(threads.max(1), line_groups, |g_lo, g_hi| {
            let lo = g_lo * 8;
            let hi = (g_hi * 8).min(out_blocks);
            for blk_idx in lo..hi {
                let ch = usize::from((blk_idx % MCU_BLOCKS) >= 4);
                let sp = &specs[ch];
                let r_blk = &remainders[blk_idx];
                let mut mat = [0u64; D];
                for f in 0..D {
                    let rem = r_blk[f];
                    let s = sp[f];
                    if rem >= s.modulus {
                        return Err(Hop2Error::Jpeg(
                            zkd_jpeg_core::JpegCoreError::RemainderOutOfRange {
                                rem,
                                bound: s.modulus,
                            },
                        ));
                    }
                    mat[f] = if rem < s.low_cap { rem } else { rem + s.bias };
                }
                transpose_bits_64x64(&mut mat);
                for (j, p) in ptrs.iter().enumerate() {
                    // SAFETY: `blk_idx` belongs to `[lo, hi)`, which is disjoint across workers
                    // and aligned to 8-u64 (64-byte) boundaries except at `out_blocks`.
                    unsafe {
                        *p.0.add(blk_idx) = mat[j];
                    }
                }
            }
            Ok(())
        });
        for r in res {
            r?;
        }
    }

    let col_masks = build_col_masks_from_packed_planes(&packed, m_rem, r_plane_rem, threads);
    Ok((packed, col_masks))
}

#[inline]
fn div_line3(a0: Fq4, a1: Fq4) -> [Fq4; 3] {
    let d = a1.sub(a0);
    [a0, a1, a1.add(d)]
}

/// Map an input block `blk` to `(class_idx, out_blk)`:
/// - `Requantize`: `class_idx in 0..2` (`0` = luma, `1` = chroma), `out_blk = blk`.
/// - `Downscale2x`: `class_idx = 4 * ch + sub in 0..8` and `out_blk` is the unique output block
///   whose `2x2` spatial group reads `blk` at sub-block slot `sub` (`downscale_src_blocks`).
#[inline(always)]
fn div_block_class_and_out(
    is_downscale: bool,
    in_mcu_cols: usize,
    out_mcu_cols: usize,
    blk: usize,
) -> (usize, usize) {
    if !is_downscale {
        (usize::from((blk % MCU_BLOCKS) >= 4), blk)
    } else {
        let in_mcu = blk / MCU_BLOCKS;
        let ib = blk % MCU_BLOCKS;
        let imr = in_mcu / in_mcu_cols;
        let imc = in_mcu % in_mcu_cols;
        let out_mcu_base = ((imr >> 1) * out_mcu_cols + (imc >> 1)) * MCU_BLOCKS;
        let quad = ((imr & 1) << 1) | (imc & 1);
        if ib < 4 {
            (ib, out_mcu_base + quad)
        } else {
            (4 + quad, out_mcu_base + ib)
        }
    }
}

/// Streaming `SC1` source for divisor-bearing coefficient edits (`Requantize` and `Downscale2x`).
///
/// For every input block `blk < in_blocks`, the transposed operator weight `q[64 * blk + f]`
/// factors as `eq_hi[out_blk(blk)] * V_{k(blk)}[f]` (`K = 2` classes for `Requantize`, `K = 8`
/// classes for `Downscale2x`). Rounds `0..6` contract the `K` 64-entry frequency vectors `V_k`
/// against the pre-summed shifted input aggregates
/// `A_k[f] = sum_{blk : k(blk) = k} eq_hi[out_blk(blk)] * (c[blk][f] + 1024)` accumulated in
/// 128-bit integers over nonzero coefficients. Once all six frequency bits are bound, compact
/// per-block tables of length `2^(ell_in - 6)` are filled in parallel and folded in ping-pong
/// buffers without allocating `2^ell_in` tables.
pub(crate) struct DivSc1Source<'a> {
    blocks: &'a [[i16; D]],
    eq_hi: &'a [Fq4],
    orient: Option<OrientToneMap>,
    is_downscale: bool,
    in_mcu_cols: usize,
    out_mcu_cols: usize,
    ell_in: usize,
    qv: Vec<[Fq4; D]>,
    agg: Vec<[Fq4; D]>,
    rs: Vec<Fq4>,
    tables: Option<(Vec<Fq4>, Vec<Fq4>, Vec<Fq4>, Vec<Fq4>)>,
    threads: usize,
    peak: usize,
}

impl<'a> DivSc1Source<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        desc: &Hop2DivDesc,
        downscale: Option<&DownscaleOperator>,
        in_mcu_cols: usize,
        out_mcu_cols: usize,
        in_blocks: usize,
        out_blocks: usize,
        in_coeffs: &'a Coeffs,
        rho_lo: &[Fq4],
        eq_hi: &'a [Fq4],
        ell_in: usize,
        threads: usize,
    ) -> Result<Self, Hop2Error> {
        assert_eq!(rho_lo.len(), DIV_FREQ_VARS);
        assert!(eq_hi.len() >= out_blocks);
        assert!(ell_in >= DIV_FREQ_VARS && in_blocks * D <= (1usize << ell_in));
        if in_coeffs.blocks.len() != in_blocks {
            return Err(Hop2Error::Geometry("input block count mismatch"));
        }
        let threads = threads.max(1);
        let eq_lo = eq_table_ext(rho_lo);
        let q_in = desc.q_in();
        let orient = OrientToneMap::from_desc(desc).transpose()?;
        let is_downscale = downscale.is_some();
        let k_cnt = if is_downscale { 8 } else { 2 };
        let mut qv = vec![[Fq4::ZERO; D]; k_cnt];
        match downscale {
            None if orient.is_some() => {
                let v = orient.as_ref().expect("orient map").col_vectors(&eq_lo);
                qv[0] = v[0];
                qv[1] = v[1];
            }
            None => {
                for f in 0..D {
                    qv[0][f] = eq_lo[f].mul_f(F::from_u64(u64::from(q_in.luma[f])));
                    qv[1][f] = eq_lo[f].mul_f(F::from_u64(u64::from(q_in.chroma[f])));
                }
            }
            Some(ds) => {
                for sub in 0..4 {
                    for p in 0..D {
                        let mut acc = Fq4::ZERO;
                        for f in 0..D {
                            let r = ds.entry(f, sub, p);
                            if r != 0 {
                                acc = acc.add(eq_lo[f].mul_f(i64_to_f(i64::from(r))));
                            }
                        }
                        qv[sub][p] = acc.mul_f(F::from_u64(u64::from(q_in.luma[p])));
                        qv[4 + sub][p] = acc.mul_f(F::from_u64(u64::from(q_in.chroma[p])));
                    }
                }
            }
        }

        let blocks = &in_coeffs.blocks[..];
        let om = orient.as_ref();
        let parts = crate::pool::par_map_range(threads, in_blocks, |lo, hi| {
            let mut pos = vec![[[0u128; 4]; D]; k_cnt];
            let mut neg = vec![[[0u128; 4]; D]; k_cnt];
            let mut w_sum = vec![[0u128; 4]; k_cnt];
            for (blk, b) in blocks.iter().enumerate().take(hi).skip(lo) {
                for (f, &c) in b.iter().enumerate() {
                    if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                        return Err(Hop2Error::CoeffOutOfRange { index: blk * D + f, value: c });
                    }
                }
                let (k, out_blk) = match om {
                    Some(m) => (usize::from((blk % MCU_BLOCKS) >= 4), m.out_block(blk)),
                    None => div_block_class_and_out(is_downscale, in_mcu_cols, out_mcu_cols, blk),
                };
                let wc = eq_hi[out_blk].to_base_coeffs().map(|x| u128::from(x.0));
                if (wc[0] | wc[1] | wc[2] | wc[3]) == 0 {
                    continue;
                }
                for j in 0..4 {
                    w_sum[k][j] += wc[j];
                }
                let pk = &mut pos[k];
                let nk = &mut neg[k];
                for (f, &c) in b.iter().enumerate() {
                    if c > 0 {
                        let cu = c as u16 as u128;
                        for j in 0..4 {
                            pk[f][j] += wc[j] * cu;
                        }
                    } else if c < 0 {
                        let cu = u128::from(c.unsigned_abs());
                        for j in 0..4 {
                            nk[f][j] += wc[j] * cu;
                        }
                    }
                }
            }
            Ok((pos, neg, w_sum))
        });

        let mut tot_pos = vec![[[0u128; 4]; D]; k_cnt];
        let mut tot_neg = vec![[[0u128; 4]; D]; k_cnt];
        let mut tot_w = vec![[0u128; 4]; k_cnt];
        for p in parts {
            let (pp, pn, pw) = p?;
            for k in 0..k_cnt {
                for j in 0..4 {
                    tot_w[k][j] += pw[k][j];
                }
                for f in 0..D {
                    for j in 0..4 {
                        tot_pos[k][f][j] += pp[k][f][j];
                        tot_neg[k][f][j] += pn[k][f][j];
                    }
                }
            }
        }
        let off = COEFF_OFFSET as u128;
        let mut agg = vec![[Fq4::ZERO; D]; k_cnt];
        for k in 0..k_cnt {
            for f in 0..D {
                let coords: [F; 4] = std::array::from_fn(|j| {
                    let p = F(crate::field::reduce128_pub(tot_w[k][j] * off + tot_pos[k][f][j]));
                    let n = F(crate::field::reduce128_pub(tot_neg[k][f][j]));
                    p.sub(n)
                });
                agg[k][f] = Fq4::from_base_coeffs(coords[0], coords[1], coords[2], coords[3]);
            }
        }

        let n_blk = 1usize << (ell_in - DIV_FREQ_VARS);
        let peak = (2 * n_blk + 2 * (n_blk / 2)) * BYTES_PER_FQ4;
        Ok(Self {
            blocks,
            eq_hi,
            orient,
            is_downscale,
            in_mcu_cols,
            out_mcu_cols,
            ell_in,
            qv,
            agg,
            rs: Vec::with_capacity(ell_in),
            tables: None,
            threads,
            peak,
        })
    }

    fn materialize(&mut self) {
        let n = 1usize << (self.ell_in - DIV_FREQ_VARS);
        let eqr_f = eq_table_ext(&self.rs[..DIV_FREQ_VARS]);
        let mut eqr = [[0u128; 4]; D];
        for (dst, e) in eqr.iter_mut().zip(&eqr_f) {
            *dst = e.to_base_coeffs().map(|x| u128::from(x.0));
        }
        let v0: Vec<Fq4> = self.qv.iter().map(|v| v[0]).collect();
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut q: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(n) };
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut b: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(n) };
        let in_blocks = self.blocks.len();
        if in_blocks > 0 {
            let chunk_len = crate::pool::split_len(in_blocks, self.threads).max(1);
            let items: Vec<(&mut [Fq4], &mut [Fq4])> = q[..in_blocks]
                .chunks_mut(chunk_len)
                .zip(b[..in_blocks].chunks_mut(chunk_len))
                .collect();
            let (blocks, eq_hi, v0, eqr) = (self.blocks, self.eq_hi, &v0, &eqr);
            let (is_ds, in_mc, out_mc) = (self.is_downscale, self.in_mcu_cols, self.out_mcu_cols);
            let om = self.orient.as_ref();
            let base_off = F::from_u64(COEFF_OFFSET as u64);
            crate::pool::par_for_each(self.threads, items, |ci, (qs, bs)| {
                let start = ci * chunk_len;
                for i in 0..qs.len() {
                    let blk = start + i;
                    let (k, out_blk) = match om {
                        Some(m) => (usize::from((blk % MCU_BLOCKS) >= 4), m.out_block(blk)),
                        None => div_block_class_and_out(is_ds, in_mc, out_mc, blk),
                    };
                    qs[i] = eq_hi[out_blk].mul(v0[k]);
                    let mut pos = [0u128; 4];
                    let mut neg = [0u128; 4];
                    for (f, &c) in blocks[blk].iter().enumerate() {
                        if c > 0 {
                            let cu = c as u16 as u128;
                            let e = &eqr[f];
                            for j in 0..4 {
                                pos[j] += e[j] * cu;
                            }
                        } else if c < 0 {
                            let cu = u128::from(c.unsigned_abs());
                            let e = &eqr[f];
                            for j in 0..4 {
                                neg[j] += e[j] * cu;
                            }
                        }
                    }
                    let mut coords: [F; 4] = std::array::from_fn(|j| {
                        F(crate::field::reduce128_pub(pos[j]))
                            .sub(F(crate::field::reduce128_pub(neg[j])))
                    });
                    coords[0] = coords[0].add(base_off);
                    bs[i] = Fq4::from_base_coeffs(coords[0], coords[1], coords[2], coords[3]);
                }
            });
        }
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let q_nxt: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(n / 2) };
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let b_nxt: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(n / 2) };
        self.tables = Some((q, b, q_nxt, b_nxt));
    }
}

impl Sc1Source for DivSc1Source<'_> {
    fn round_poly(&mut self) -> [Fq4; 3] {
        if self.rs.len() < DIV_FREQ_VARS {
            let per = D >> self.rs.len();
            let mut acc = [Fq4::ZERO; 3];
            for (qv, agg) in self.qv.iter().zip(&self.agg) {
                for u in 0..per / 2 {
                    let lv = div_line3(qv[2 * u], qv[2 * u + 1]);
                    let la = div_line3(agg[2 * u], agg[2 * u + 1]);
                    for t in 0..3 {
                        acc[t] = acc[t].add(lv[t].mul(la[t]));
                    }
                }
            }
            return acc;
        }
        let (q, b, _, _) = self.tables.as_ref().expect("block tables materialized");
        let half = q.len() / 2;
        let parts = crate::pool::par_map_range(self.threads, half, |lo, hi| {
            let mut acc = [Fq4::ZERO; 3];
            for k in lo..hi {
                let (q0, q1) = (q[2 * k], q[2 * k + 1]);
                if q0.is_zero() && q1.is_zero() {
                    continue;
                }
                let lq = div_line3(q0, q1);
                let lb = div_line3(b[2 * k], b[2 * k + 1]);
                for t in 0..3 {
                    acc[t] = acc[t].add(lq[t].mul(lb[t]));
                }
            }
            acc
        });
        parts
            .into_iter()
            .fold([Fq4::ZERO; 3], |a, p| [a[0].add(p[0]), a[1].add(p[1]), a[2].add(p[2])])
    }

    fn bind(&mut self, r: Fq4) {
        if self.rs.len() < DIV_FREQ_VARS {
            let per = D >> self.rs.len();
            self.rs.push(r);
            for qv in &mut self.qv {
                for u in 0..per / 2 {
                    let (a, b) = (qv[2 * u], qv[2 * u + 1]);
                    qv[u] = a.add(r.mul(b.sub(a)));
                }
            }
            for agg in &mut self.agg {
                for u in 0..per / 2 {
                    let (a, b) = (agg[2 * u], agg[2 * u + 1]);
                    agg[u] = a.add(r.mul(b.sub(a)));
                }
            }
            if self.rs.len() == DIV_FREQ_VARS {
                self.materialize();
            }
            return;
        }
        self.rs.push(r);
        let threads = self.threads;
        let (q, b, q_nxt, b_nxt) = self.tables.as_mut().expect("block tables materialized");
        let half = q.len() / 2;
        q_nxt.truncate(half);
        b_nxt.truncate(half);
        if half > 0 {
            let chunk_len = crate::pool::split_len(half, threads).max(1);
            let items: Vec<(&mut [Fq4], &mut [Fq4])> =
                q_nxt.chunks_mut(chunk_len).zip(b_nxt.chunks_mut(chunk_len)).collect();
            let (qs, bs) = (&q[..], &b[..]);
            crate::pool::par_for_each(threads, items, |ci, (qo, bo)| {
                let base = ci * chunk_len;
                for i in 0..qo.len() {
                    let k = base + i;
                    let (qa, qb) = (qs[2 * k], qs[2 * k + 1]);
                    qo[i] = qa.add(r.mul(qb.sub(qa)));
                    let (ba, bb) = (bs[2 * k], bs[2 * k + 1]);
                    bo[i] = ba.add(r.mul(bb.sub(ba)));
                }
            });
        }
        std::mem::swap(q, q_nxt);
        std::mem::swap(b, b_nxt);
    }

    fn finals(&self) -> (Fq4, Fq4) {
        let (q, b, _, _) = self.tables.as_ref().expect("all rounds bound");
        (q[0], b[0])
    }

    fn peak_bytes(&self) -> usize {
        self.peak
    }
}

/// Root configuration for a `D_div > 1` Hop 2 relation (`u_{h-1}`, `u_h`, and `u_rem`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop2DivRootConfig {
    pub kappa_din: usize,
    pub kappa_dout: usize,
    pub kappa_drem: usize,
    pub kappa_alg: usize,
    pub split_base_in: i64,
    pub split_base_out: i64,
    pub split_base_rem: i64,
    pub beta_0: u64,
    /// Level-0 segment bounds (zero-knowledge mode; zero otherwise), see
    /// [`crate::hop2_proof::hop2_norm_segments`].
    pub seg_beta: [u64; HOP2_SEGMENTS],
    pub ell_in: usize,
    pub ell_w: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
    pub seed_din: u64,
    pub seed_dout: u64,
    pub seed_drem: u64,
    pub seed_din_256: [u8; 32],
    pub seed_din_blind_256: [u8; 32],
    pub seed_dout_256: [u8; 32],
    pub seed_dout_blind_256: [u8; 32],
    pub seed_brem_blind_256: [u8; 32],
    pub seed_drem_256: [u8; 32],
    pub seed_drem_blind_256: [u8; 32],
    pub seed_dalg_256: [u8; 32],
    pub seed_dalg_blind_256: [u8; 32],
}

/// Deterministic ring-element offsets inside the `D_div > 1` Hop 2 root witness `Y_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop2DivRootLayout {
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

    pub rem_t_off: usize,
    pub rem_t_len: usize,
    pub rem_w_off: usize,
    pub rem_w_len: usize,
    pub rem_z0_off: usize,
    pub rem_z1_off: usize,
    pub m_rem: usize,
    pub r_brem_off: usize,
    pub m_brem_blind: usize,
    pub r_vrem_off: usize,
    pub m_vrem_blind: usize,

    pub m_alg_off: usize,
    pub sc1_mask_scalars: usize,
    pub norm0_mask_scalars: usize,
    pub sc2_out_base: usize,
    pub sc2_out_scalars: usize,
    pub sc2_rem_base: usize,
    pub sc2_rem_scalars: usize,
    pub k_alg: usize,
    pub m_alg_rings: usize,
    pub m_alg_hat_len: usize,
    pub r_alg_off: usize,
    pub m_alg_blind: usize,
    pub x_slack_off: usize,

    pub num_vars: usize,
    pub ell_in: usize,
    pub ell_w: usize,
    pub ell_norm_0: usize,
    pub l_rem: usize,
    pub zk: bool,
}

impl Hop2DivRootLayout {
    /// Level-0 norm segments of a zero-knowledge root witness under `seg_beta`.
    pub fn norm_segments(&self, seg_beta: &[u64; HOP2_SEGMENTS]) -> NormSegments {
        hop2_norm_segments(self.out_z0_off, self.out_z1_off, self.r_out_off, self.x_slack_off, seg_beta)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        rem_params: &greyhound::Params,
        r_plane_rem: usize,
        l_rem: usize,
        kappa_din: usize,
        kappa_dout: usize,
        kappa_drem: usize,
        kappa_alg: usize,
    ) -> Option<Self> {
        if in_commit.zk != out_commit.zk || l_rem == 0 || r_plane_rem == 0 {
            return None;
        }
        let zk = in_commit.zk;
        let pi = &in_commit.params;
        let po = &out_commit.params;
        let pr = rem_params;
        if pr.r != l_rem.checked_mul(r_plane_rem)?
            || !pr.m.is_power_of_two()
            || pr.kappa == 0
            || pr.kappa > MAX_LEVEL_RANK
            || pr.kappa2 == 0
            || pr.kappa2 > MAX_LEVEL_RANK
            || kappa_din == 0
            || kappa_din > MAX_LEVEL_RANK
            || kappa_dout == 0
            || kappa_dout > MAX_LEVEL_RANK
            || kappa_drem == 0
            || kappa_drem > MAX_LEVEL_RANK
            || (zk && (kappa_alg == 0 || kappa_alg > MAX_LEVEL_RANK))
        {
            return None;
        }

        let ell_in = in_commit.ell_plane();
        let ell_rem = 6
            + pr.m.trailing_zeros() as usize
            + r_plane_rem.next_power_of_two().trailing_zeros() as usize;
        let ell_w = out_commit.ell_plane().max(ell_rem);

        let in_t_len = BYTE_DIGITS * pi.kappa * pi.r;
        let in_w_len = 4 * BYTE_DIGITS * pi.r;
        let m_in_blind = if zk { zk::cam_blind_cols(pi.kappa2) } else { 0 };
        let m_vin_blind = if zk { zk::crt_blind_cols(kappa_din, ROOT_BLIND_BITS) } else { 0 };

        let out_t_len = BYTE_DIGITS * po.kappa * po.r;
        let out_w_len = 4 * BYTE_DIGITS * po.r;
        let m_out_blind = if zk { zk::cam_blind_cols(po.kappa2) } else { 0 };
        let m_vout_blind = if zk { zk::crt_blind_cols(kappa_dout, ROOT_BLIND_BITS) } else { 0 };

        let rem_t_len = BYTE_DIGITS * pr.kappa * pr.r;
        let rem_w_len = 4 * BYTE_DIGITS * pr.r;
        let m_brem_blind = if zk { zk::crt_blind_cols(pr.kappa2, ROOT_BLIND_BITS) } else { 0 };
        let m_vrem_blind = if zk { zk::crt_blind_cols(kappa_drem, ROOT_BLIND_BITS) } else { 0 };

        let in_t_off = 0usize;
        let in_w_off = in_t_off + in_t_len;
        let in_z0_off = in_w_off + in_w_len;
        let in_z1_off = in_z0_off + pi.m;
        let r_in_off = in_z1_off + pi.m;
        let r_vin_off = r_in_off + m_in_blind;
        let out_t_off = r_vin_off + m_vin_blind;

        let out_w_off = out_t_off + out_t_len;
        let out_z0_off = out_w_off + out_w_len;
        let out_z1_off = out_z0_off + po.m;
        let r_out_off = out_z1_off + po.m;
        let r_vout_off = r_out_off + m_out_blind;
        let rem_t_off = r_vout_off + m_vout_blind;

        let rem_w_off = rem_t_off + rem_t_len;
        let rem_z0_off = rem_w_off + rem_w_len;
        let rem_z1_off = rem_z0_off + pr.m;
        let r_brem_off = rem_z1_off + pr.m;
        let r_vrem_off = r_brem_off + m_brem_blind;
        let after_rem_off = r_vrem_off + m_vrem_blind;

        if !zk {
            if after_rem_off > MAX_WITNESS_LEN {
                return None;
            }
            return Some(Self {
                in_t_off,
                in_t_len,
                in_w_off,
                in_w_len,
                in_z0_off,
                in_z1_off,
                m_in: pi.m,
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
                m_out: po.m,
                r_out_off,
                m_out_blind: 0,
                r_vout_off,
                m_vout_blind: 0,
                rem_t_off,
                rem_t_len,
                rem_w_off,
                rem_w_len,
                rem_z0_off,
                rem_z1_off,
                m_rem: pr.m,
                r_brem_off,
                m_brem_blind: 0,
                r_vrem_off,
                m_vrem_blind: 0,
                m_alg_off: after_rem_off,
                sc1_mask_scalars: 0,
                norm0_mask_scalars: 0,
                sc2_out_base: 0,
                sc2_out_scalars: 0,
                sc2_rem_base: 0,
                sc2_rem_scalars: 0,
                k_alg: 0,
                m_alg_rings: 0,
                m_alg_hat_len: 0,
                r_alg_off: after_rem_off,
                m_alg_blind: 0,
                x_slack_off: after_rem_off,
                num_vars: after_rem_off,
                ell_in,
                ell_w,
                ell_norm_0: 0,
                l_rem,
                zk: false,
            });
        }

        let sc1_mask_scalars = 1 + 2 * ell_in;
        let sc2_out_scalars = 4 + 3 * ell_w + HOP_COEFF_PLANES;
        let sc2_rem_scalars = 4 + 3 * ell_w + l_rem;
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, ROOT_BLIND_BITS);
        let base_n0 = after_rem_off + m_alg_blind + HOP2_SEGMENTS;

        let mut ell = exact_norm_num_vars_pub(base_n0);
        let (ell_norm_0, norm0_mask_scalars, k_alg, m_alg_rings, m_alg_hat_len, num_vars) = loop {
            if ell >= usize::BITS as usize {
                return None;
            }
            let norm0_scalars = 4 + 3 * ell;
            let k_alg = sc1_mask_scalars + norm0_scalars + sc2_out_scalars + sc2_rem_scalars;
            let m_alg_rings = packed_fq4_rings(k_alg);
            let m_alg_hat_len = BYTE_DIGITS * m_alg_rings;
            let n_tot = base_n0 + m_alg_hat_len;
            if n_tot > MAX_WITNESS_LEN {
                return None;
            }
            if n_tot * D <= (1usize << ell) {
                break (ell, norm0_scalars, k_alg, m_alg_rings, m_alg_hat_len, n_tot);
            }
            ell += 1;
        };

        let sc2_out_base = sc1_mask_scalars + norm0_mask_scalars;
        let sc2_rem_base = sc2_out_base + sc2_out_scalars;
        let m_alg_off = after_rem_off;
        let r_alg_off = m_alg_off + m_alg_hat_len;
        let x_slack_off = r_alg_off + m_alg_blind;

        Some(Self {
            in_t_off,
            in_t_len,
            in_w_off,
            in_w_len,
            in_z0_off,
            in_z1_off,
            m_in: pi.m,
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
            m_out: po.m,
            r_out_off,
            m_out_blind,
            r_vout_off,
            m_vout_blind,
            rem_t_off,
            rem_t_len,
            rem_w_off,
            rem_w_len,
            rem_z0_off,
            rem_z1_off,
            m_rem: pr.m,
            r_brem_off,
            m_brem_blind,
            r_vrem_off,
            m_vrem_blind,
            m_alg_off,
            sc1_mask_scalars,
            norm0_mask_scalars,
            sc2_out_base,
            sc2_out_scalars,
            sc2_rem_base,
            sc2_rem_scalars,
            k_alg,
            m_alg_rings,
            m_alg_hat_len,
            r_alg_off,
            m_alg_blind,
            x_slack_off,
            num_vars,
            ell_in,
            ell_w,
            ell_norm_0,
            l_rem,
            zk: true,
        })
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

    #[inline]
    pub fn sc2_out_spec(&self) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: self.sc2_out_base,
            num_scalars: self.sc2_out_scalars,
        }
    }

    #[inline]
    pub fn sc2_rem_spec(&self) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: self.sc2_rem_base,
            num_scalars: self.sc2_rem_scalars,
        }
    }
}

/// Level-0 bound `beta_0` of a Hop 2 division root witness and, in zero-knowledge mode, its
/// segment bounds (input opening and `(t, w_hat)` of the output; the two output response
/// halves; everything after them, including the remainder block and the masks).
fn hop2_div_root_beta0(
    in_commit: &HopCommitProfile,
    out_commit: &HopCommitProfile,
    rem_params: &greyhound::Params,
    lay: &Hop2DivRootLayout,
) -> (u64, [u64; HOP2_SEGMENTS]) {
    let per_coeff_sq = root_per_coeff_sq();
    let in_sq = hop_block_norm_sq_pub(&in_commit.params, HOP_Z_SPLIT_BASE, lay.m_in_blind, lay.m_vin_blind, per_coeff_sq);
    let out = hop_block_parts_sq(&out_commit.params, HOP_Z_SPLIT_BASE, lay.m_out_blind, lay.m_vout_blind, per_coeff_sq);

    // Remainder block: CRT blinding (ell_b = 8) on both `u_rem` and `v_rem`.
    let rem_base = hop_block_norm_sq_pub(rem_params, REM_Z_SPLIT_BASE, 0, lay.m_vrem_blind, per_coeff_sq);
    let half_brem = 1u128 << (ROOT_BLIND_BITS - 1);
    let r_brem_sq = (lay.m_brem_blind as u128) * (D as u128) * half_brem * half_brem;
    let mut tail_sq = out[3] + rem_base + r_brem_sq;

    if !lay.zk {
        return (ceil_isqrt_pub(in_sq + out[0] + out[1] + out[2] + tail_sq) as u64, [0; HOP2_SEGMENTS]);
    }
    let m_alg_sq = (lay.m_alg_rings as u128) * (D as u128) * per_coeff_sq;
    let half_alg = 1u128 << (ROOT_BLIND_BITS - 1);
    let r_alg_sq = (lay.m_alg_blind as u128) * (D as u128) * half_alg * half_alg;
    tail_sq += m_alg_sq + r_alg_sq;
    hop2_seg_bounds(in_sq + out[0], out[1], out[2], tail_sq)
}

/// Profile for a `D_div > 1` Hop 2 relation (`Requantize` or `Downscale2x`), MSIS-gated at
/// `beta_SVP >= 500`.
#[derive(Clone, Debug)]
pub struct Hop2DivProfile {
    pub name: String,
    pub in_commit: HopCommitProfile,
    pub out_commit: HopCommitProfile,
    pub rem_params: greyhound::Params,
    pub r_plane_rem: usize,
    pub l_rem: usize,
    pub edit_seed: [u8; 32],
    pub digest: [u8; 32],
    pub root_cfg: Hop2DivRootConfig,
    pub layout: Hop2DivRootLayout,
    pub schedule: Schedule,
}

#[derive(Clone)]
enum DivSchedDesign {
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

impl Hop2DivProfile {
    /// Derive and MSIS-gate a `D_div > 1` Hop 2 profile for `(in_commit, out_commit, l_rem)`.
    pub fn derive(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        l_rem: usize,
    ) -> Result<Self, Hop2Error> {
        if in_commit.zk != out_commit.zk || l_rem == 0 || l_rem > 32 {
            return Err(Hop2Error::Geometry("invalid zk mode or remainder plane count"));
        }
        let zk = in_commit.zk;
        let rl = rem_layout_for_output(out_commit.num_coeffs(), 1u64 << l_rem)
            .ok_or(Hop2Error::Geometry("no remainder layout"))?;

        let mut sx = Shake256::new();
        sx.absorb(HOP2_DIV_PROFILE_SEED_DOMAIN);
        sx.absorb(&in_commit.digest);
        sx.absorb(&out_commit.digest);
        for v in [rl.m_rem, rl.r_plane, l_rem] {
            sx.absorb(&(v as u64).to_le_bytes());
        }
        sx.absorb(&[zk as u8]);
        let mut edit_seed = [0u8; 32];
        sx.squeeze(&mut edit_seed);

        let mut kappa_din = DEFAULT_KAPPA_DW;
        let mut kappa_dout = DEFAULT_KAPPA_DW;
        let mut kappa_rem = DEFAULT_KAPPA_REM;
        let mut kappa_brem = DEFAULT_KAPPA_BREM;
        let mut kappa_drem = DEFAULT_KAPPA_DREM;
        let mut kappa_alg = DEFAULT_KAPPA_ALG;

        let init_rem = Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, rl.m_rem, rl.r_plane * l_rem);
        let init_lay = Hop2DivRootLayout::compute(
            in_commit, out_commit, &init_rem, rl.r_plane, l_rem, kappa_din, kappa_dout, kappa_drem, kappa_alg,
        )
        .ok_or_else(|| Hop2Error::Profile("div root layout undefined".into()))?;

        let r1 = ((init_lay.num_vars as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let mut sched_design = if zk {
            DivSchedDesign::Zk {
                r_sched: [r1, 13, 8, 6, 5, 4],
                ranks: [(19, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)],
                kappa_term: 26,
                kappa_mu: 17,
            }
        } else {
            let levels = [r1, 11, 7, 5, 3]
                .iter()
                .map(|&r| (r, 17, 5, 5, if r >= 7 { 2048 } else { 1024 }))
                .collect();
            DivSchedDesign::NonZk { levels, r_term: 5, kappa_term: 12 }
        };

        for _round in 0..2 {
            let rem_p = Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, rl.m_rem, rl.r_plane * l_rem);
            let (cfg, lay) = Self::build_root_cfg(
                in_commit, out_commit, &rem_p, rl.r_plane, l_rem, &edit_seed, kappa_din, kappa_dout, kappa_drem, kappa_alg,
            )
            .ok_or_else(|| Hop2Error::Profile("div root layout undefined".into()))?;
            Self::optimise_arities(&mut sched_design, &edit_seed, &lay, cfg.beta_0)?;

            let mut passed = false;
            for _ in 0..(4 * MAX_TUNED_RANK) {
                let prof = Self::assemble(
                    in_commit,
                    out_commit,
                    rl.m_rem,
                    rl.r_plane,
                    l_rem,
                    edit_seed,
                    kappa_din,
                    kappa_dout,
                    kappa_rem,
                    kappa_brem,
                    kappa_drem,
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
                    let key = name.split('|').next().unwrap_or(name).trim_end_matches("jl").to_string();
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let bumped = if key == "ed_Din" {
                        bump_rank_pub(&mut kappa_din)
                    } else if key == "ed_Dout" {
                        bump_rank_pub(&mut kappa_dout)
                    } else if key == "ed_Arem" {
                        bump_rank_pub(&mut kappa_rem)
                    } else if key == "ed_Brem" {
                        bump_rank_pub(&mut kappa_brem)
                    } else if key == "ed_Drem" {
                        bump_rank_pub(&mut kappa_drem)
                    } else if key == "ed_Dalg" {
                        bump_rank_pub(&mut kappa_alg)
                    } else if let Some(rest) = key.strip_prefix("fold") {
                        let (lvl_s, which) = rest.split_once('_').unwrap_or(("", ""));
                        let l: usize = lvl_s.parse().map_err(|_| Hop2Error::Profile(format!("unknown {key}")))?;
                        match &mut sched_design {
                            DivSchedDesign::NonZk { levels, .. } if l >= 1 && l <= levels.len() => {
                                let lv = &mut levels[l - 1];
                                match which {
                                    "A" => bump_rank_pub(&mut lv.1),
                                    "B" => bump_rank_pub(&mut lv.2),
                                    "D" => bump_rank_pub(&mut lv.3),
                                    _ => false,
                                }
                            }
                            DivSchedDesign::Zk { ranks, .. } if (1..=6).contains(&l) => {
                                let rk = &mut ranks[l - 1];
                                match which {
                                    "A" => bump_rank_pub(&mut rk.0),
                                    "B" => bump_rank_pub(&mut rk.1),
                                    "D" => bump_rank_pub(&mut rk.2),
                                    _ => false,
                                }
                            }
                            _ => false,
                        }
                    } else if key.starts_with("term_A") {
                        match &mut sched_design {
                            DivSchedDesign::NonZk { kappa_term, .. }
                            | DivSchedDesign::Zk { kappa_term, .. } => bump_rank_pub(kappa_term),
                        }
                    } else if key.starts_with("term_D") {
                        match &mut sched_design {
                            DivSchedDesign::Zk { kappa_mu, .. } => bump_rank_pub(kappa_mu),
                            DivSchedDesign::NonZk { .. } => false,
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
                return Err(Hop2Error::Profile("div rank search did not converge".into()));
            }
        }

        Self::assemble(
            in_commit,
            out_commit,
            rl.m_rem,
            rl.r_plane,
            l_rem,
            edit_seed,
            kappa_din,
            kappa_dout,
            kappa_rem,
            kappa_brem,
            kappa_drem,
            kappa_alg,
            &sched_design,
        )
    }

    fn make_rem_params(
        edit_seed: &[u8; 32],
        kappa: usize,
        kappa2: usize,
        m: usize,
        r: usize,
    ) -> greyhound::Params {
        let (beta_sq, linf_cap) = lane_honest_bounds(m, r, 1);
        greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_Arem"),
            seed_b: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_Brem"),
            beta_sq,
            linf_cap,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_root_cfg(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        rem_params: &greyhound::Params,
        r_plane_rem: usize,
        l_rem: usize,
        edit_seed: &[u8; 32],
        kappa_din: usize,
        kappa_dout: usize,
        kappa_drem: usize,
        kappa_alg: usize,
    ) -> Option<(Hop2DivRootConfig, Hop2DivRootLayout)> {
        let lay = Hop2DivRootLayout::compute(
            in_commit, out_commit, rem_params, r_plane_rem, l_rem, kappa_din, kappa_dout, kappa_drem, kappa_alg,
        )?;
        let (beta_0, seg_beta) = hop2_div_root_beta0(in_commit, out_commit, rem_params, &lay);
        let cfg = Hop2DivRootConfig {
            kappa_din,
            kappa_dout,
            kappa_drem,
            kappa_alg: if lay.zk { kappa_alg } else { 0 },
            split_base_in: HOP_Z_SPLIT_BASE,
            split_base_out: HOP_Z_SPLIT_BASE,
            split_base_rem: REM_Z_SPLIT_BASE,
            beta_0,
            seg_beta,
            ell_in: lay.ell_in,
            ell_w: lay.ell_w,
            ell_norm_0: lay.ell_norm_0,
            zk: lay.zk,
            seed_din: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_div_Din"),
            seed_dout: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_div_Dout"),
            seed_drem: derive_matrix_seed_ntt(edit_seed, 0, b"hop2_div_Drem"),
            seed_din_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Din"),
            seed_din_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Din_blind"),
            seed_dout_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Dout"),
            seed_dout_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Dout_blind"),
            seed_brem_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Brem_blind"),
            seed_drem_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Drem"),
            seed_drem_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Drem_blind"),
            seed_dalg_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Dalg"),
            seed_dalg_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop2_div_Dalg_blind"),
        };
        Some((cfg, lay))
    }

    fn build_schedule(
        design: &DivSchedDesign,
        edit_seed: &[u8; 32],
        n_0: usize,
        beta_0: u64,
    ) -> Option<Schedule> {
        match design {
            DivSchedDesign::NonZk { levels, r_term, kappa_term } => {
                Schedule::try_nonzk_from_design(edit_seed, n_0, beta_0, levels, *r_term, *kappa_term)
            }
            DivSchedDesign::Zk { r_sched, ranks, kappa_term, kappa_mu } => {
                Schedule::try_zk_6level(n_0, beta_0, edit_seed, *r_sched, *ranks, *kappa_term, *kappa_mu)
            }
        }
    }

    fn optimise_arities(
        design: &mut DivSchedDesign,
        edit_seed: &[u8; 32],
        lay: &Hop2DivRootLayout,
        beta_0: u64,
    ) -> Result<(), Hop2Error> {
        let zk = lay.zk;
        let mut ar: Vec<usize> = match design {
            DivSchedDesign::NonZk { levels, .. } => levels.iter().map(|l| l.0).collect(),
            DivSchedDesign::Zk { r_sched, .. } => r_sched.to_vec(),
        };
        let set_ar = |d: &DivSchedDesign, a: &[usize]| -> DivSchedDesign {
            match d {
                DivSchedDesign::NonZk { levels, r_term, kappa_term } => DivSchedDesign::NonZk {
                    levels: levels
                        .iter()
                        .zip(a)
                        .map(|(&(_, ka, kb, kd, _), &r)| (r, ka, kb, kd, if r >= 7 { 2048 } else { 1024 }))
                        .collect(),
                    r_term: *r_term,
                    kappa_term: *kappa_term,
                },
                DivSchedDesign::Zk { ranks, kappa_term, kappa_mu, .. } => {
                    let mut rs = [0usize; 6];
                    rs.copy_from_slice(a);
                    DivSchedDesign::Zk {
                        r_sched: rs,
                        ranks: *ranks,
                        kappa_term: *kappa_term,
                        kappa_mu: *kappa_mu,
                    }
                }
            }
        };
        let template = match Self::build_schedule(design, edit_seed, lay.num_vars, beta_0) {
            Some(t) => t,
            None => {
                let mut found = None;
                for r in 2..=64usize {
                    let mut cand = ar.clone();
                    cand[0] = r;
                    let trial = set_ar(design, &cand);
                    if let Some(t) = Self::build_schedule(&trial, edit_seed, lay.num_vars, beta_0) {
                        found = Some((cand, t));
                        break;
                    }
                }
                let (cand, t) = found
                    .ok_or_else(|| Hop2Error::Profile("no valid div fold schedule".into()))?;
                ar = cand;
                *design = set_ar(design, &ar);
                t
            }
        };
        let eval = |a: &[usize]| -> Option<usize> {
            let shapes: Vec<(usize, Option<i64>)> =
                a.iter().map(|&r| (r, (!zk).then_some(if r >= 7 { 2048 } else { 1024 }))).collect();
            let s = template.with_level_shapes(&shapes, lay.num_vars, beta_0)?;
            if zk {
                s.checked_zk_expected_stage2_bytes(lay.num_vars, beta_0, lay.ell_norm_0)
            } else {
                s.checked_expected_stage2_bytes(lay.num_vars, beta_0)
            }
        };
        let mut best = match eval(&ar) {
            Some(b) => b,
            None if crate::fold::jl_tower_enabled() => usize::MAX,
            None => return Err(Hop2Error::Profile("invalid stage2 bytes".into())),
        };
        for _ in 0..4 {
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
        *design = set_ar(design, &ar);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
        m_rem: usize,
        r_plane_rem: usize,
        l_rem: usize,
        edit_seed: [u8; 32],
        kappa_din: usize,
        kappa_dout: usize,
        kappa_rem: usize,
        kappa_brem: usize,
        kappa_drem: usize,
        kappa_alg: usize,
        sched_design: &DivSchedDesign,
    ) -> Result<Self, Hop2Error> {
        let rem_params =
            Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, m_rem, r_plane_rem * l_rem);
        let (root_cfg, layout) = Self::build_root_cfg(
            in_commit,
            out_commit,
            &rem_params,
            r_plane_rem,
            l_rem,
            &edit_seed,
            kappa_din,
            kappa_dout,
            kappa_drem,
            kappa_alg,
        )
        .ok_or_else(|| Hop2Error::Profile("div root layout undefined".into()))?;
        let schedule = Self::build_schedule(sched_design, &edit_seed, layout.num_vars, root_cfg.beta_0)
            .ok_or_else(|| Hop2Error::Profile("div schedule assembly failed".into()))?;

        let mut dx = Shake256::new();
        dx.absorb(HOP2_DIV_PROFILE_DIGEST_DOMAIN);
        dx.absorb(&in_commit.digest);
        dx.absorb(&out_commit.digest);
        dx.absorb(&edit_seed);
        for v in [
            m_rem,
            r_plane_rem,
            l_rem,
            kappa_din,
            kappa_dout,
            kappa_rem,
            kappa_brem,
            kappa_drem,
            root_cfg.kappa_alg,
            root_cfg.ell_in,
            root_cfg.ell_w,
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
            "hop2_div_{}x{}_to_{}x{}_l{}{}",
            in_commit.width,
            in_commit.height,
            out_commit.width,
            out_commit.height,
            l_rem,
            if root_cfg.zk { "_zk" } else { "" }
        );
        Ok(Self {
            name,
            in_commit: in_commit.clone(),
            out_commit: out_commit.clone(),
            rem_params,
            r_plane_rem,
            l_rem,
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

    pub fn operator(&self, desc: &Hop2DivDesc) -> Result<Hop2DivOp, Hop2Error> {
        let op = Hop2DivOp::new(desc, &self.in_commit, &self.out_commit)?;
        if op.l_rem != self.l_rem {
            return Err(Hop2Error::Geometry("descriptor remainder planes do not match profile"));
        }
        Ok(op)
    }

    pub fn msis_instances(&self) -> Vec<MsisInstance> {
        let op = CHALLENGE_OP_NORM_MAX as f64;
        let pi = &self.in_commit.params;
        let po = &self.out_commit.params;
        let pr = &self.rem_params;
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        let mut out = Vec::new();

        let s_jl = if self.is_zk() { 1.0 } else { (128.0f64 / 27.37f64).sqrt() };
        let w_0 = s_jl * (cfg.beta_0 as f64);
        let root_outer_rad = (2.0 * w_0).ceil();

        let z_in_ext = (1.0 + (cfg.split_base_in as f64).powi(2)).sqrt() * w_0;
        out.push(MsisInstance {
            name: "in_A".into(),
            rank: pi.kappa,
            width: pi.m,
            l2_radius: (2.0 * z_in_ext + 2.0 * op * ((D * pi.m) as f64).sqrt()).ceil(),
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "in_B|in_B_blind".into() } else { "in_B".into() },
            rank: pi.kappa2,
            width: lay.in_t_len + lay.m_in_blind,
            l2_radius: root_outer_rad,
        });

        // Output `u_h`: in zero-knowledge mode (the chain) no exact opening exists inside this hop,
        // so its inner matrix gets the two-sided radius on the response segments; the
        // non-zero-knowledge mode keeps the one-sided radius.
        let z_out_ext = (1.0 + (cfg.split_base_out as f64).powi(2)).sqrt() * w_0;
        out.push(MsisInstance {
            name: "out_A".into(),
            rank: po.kappa,
            width: po.m,
            l2_radius: if self.is_zk() {
                hop_inner_two_sided_radius(cfg.seg_beta[1], cfg.seg_beta[2], cfg.split_base_out)
            } else {
                (2.0 * z_out_ext + 2.0 * op * ((D * po.m) as f64).sqrt()).ceil()
            },
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "out_B|out_B_blind".into() } else { "out_B".into() },
            rank: po.kappa2,
            width: lay.out_t_len + lay.m_out_blind,
            l2_radius: root_outer_rad,
        });

        out.push(MsisInstance {
            name: if self.is_zk() { "ed_Din|Din_blind".into() } else { "ed_Din".into() },
            rank: cfg.kappa_din,
            width: lay.in_w_len + lay.m_vin_blind,
            l2_radius: root_outer_rad,
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "ed_Dout|Dout_blind".into() } else { "ed_Dout".into() },
            rank: cfg.kappa_dout,
            width: lay.out_w_len + lay.m_vout_blind,
            l2_radius: root_outer_rad,
        });

        let z_rem_ext = (1.0 + (cfg.split_base_rem as f64).powi(2)).sqrt() * w_0;
        out.push(MsisInstance {
            name: "ed_Arem".into(),
            rank: pr.kappa,
            width: pr.m,
            l2_radius: (8.0 * op * z_rem_ext).ceil(),
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "ed_Brem|Brem_blind".into() } else { "ed_Brem".into() },
            rank: pr.kappa2,
            width: lay.rem_t_len + lay.m_brem_blind,
            l2_radius: root_outer_rad,
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "ed_Drem|Drem_blind".into() } else { "ed_Drem".into() },
            rank: cfg.kappa_drem,
            width: lay.rem_w_len + lay.m_vrem_blind,
            l2_radius: root_outer_rad,
        });

        if self.is_zk() {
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
                let lcfg = lvl.zk_config.as_ref().unwrap();
                let fl = lvl.zk_layout(n_cur).unwrap();
                let w_prev = beta_cur as f64;
                let b_out = lvl.beta_out as f64;
                let z_ext = match lvl.split_base {
                    Some(bz) => (1.0 + (bz as f64).powi(2)).sqrt() * b_out,
                    None => b_out,
                };
                out.push(MsisInstance {
                    name: format!("fold{l}_A"),
                    rank: lvl.kappa_a,
                    width: fl.m,
                    l2_radius: (8.0 * op * z_ext).max(2.0 * z_ext + 4.0 * op * w_prev).ceil(),
                });
                let outer_rad = (2.0 * b_out).ceil();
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
            let zt = self.schedule.zk_terminal.as_ref().unwrap();
            let tlay = zt.checked_layout(n_cur).unwrap();
            let tb = zt.checked_bounds(n_cur, beta_cur).unwrap();
            out.push(MsisInstance {
                name: "term_A|E".into(),
                rank: zt.kappa_term,
                width: tlay.m_term + tlay.m_bt,
                l2_radius: (8.0 * op * (tb.b_z_s as f64).hypot(tb.b_z_rt as f64)).ceil(),
            });
            out.push(MsisInstance {
                name: "term_D|ED".into(),
                rank: zt.kappa_mu,
                width: tlay.mu_hat_len + tlay.m_bmu,
                l2_radius: (8.0 * op * (tb.b_z_mu as f64).hypot(tb.b_z_rmu as f64)).ceil(),
            });
        } else {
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
                let outer_rad = (2.0 * w_l).ceil();
                out.push(MsisInstance {
                    name: format!("fold{l}_A"),
                    rank: lvl.kappa_a,
                    width: m,
                    l2_radius: (8.0 * op * z_ext).max(2.0 * z_ext + 4.0 * op * w_prev).ceil(),
                });
                out.push(MsisInstance {
                    name: format!("fold{l}_B"),
                    rank: lvl.kappa_b,
                    width: lvl.digits * lvl.kappa_a * lvl.r + lvl.digits * 3,
                    l2_radius: outer_rad,
                });
                out.push(MsisInstance {
                    name: format!("fold{l}_D"),
                    rank: lvl.kappa_d,
                    width: lvl.digits * lvl.h_count(),
                    l2_radius: outer_rad,
                });
                n_cur = lvl.next_witness_len(n_cur);
                beta_cur = lvl.beta_out;
            }
            let term = &self.schedule.terminal;
            out.push(MsisInstance {
                name: "term_A".into(),
                rank: term.kappa_term,
                width: term.chunk_width(n_cur),
                l2_radius: (8.0 * op * (term.beta_term_2 as f64)).ceil(),
            });
        }
        out
    }

    pub fn expected_proof_size(&self) -> Option<Hop2ProofSize> {
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        if self.is_zk() {
            let u_rem_b = self.rem_params.kappa2 * BYTES_PER_RQ;
            let u_alg_b = cfg.kappa_alg * BYTES_PER_RQ;
            let sc2_out_b = 64 + cfg.ell_w * 3 * BYTES_PER_FQ4 + (2 + HOP_COEFF_PLANES) * BYTES_PER_FQ4;
            let sc2_rem_b = 64 + cfg.ell_w * 3 * BYTES_PER_FQ4 + (2 + self.l_rem) * BYTES_PER_FQ4;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_b = (cfg.kappa_din + cfg.kappa_dout + cfg.kappa_drem) * BYTES_PER_RQ;
            let header_bytes = u_rem_b + u_alg_b + sc2_out_b + sc2_rem_b + sc1_b + v_b;
            let stage2_bytes = self.schedule.checked_zk_expected_stage2_bytes(
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
            )?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        } else {
            let u_rem_b = self.rem_params.kappa2 * BYTES_PER_RQ;
            let sc2_out_b = BYTES_PER_FQ4 + cfg.ell_w * 3 * BYTES_PER_FQ4 + HOP_COEFF_PLANES * BYTES_PER_FQ4;
            let sc2_rem_b = BYTES_PER_FQ4 + cfg.ell_w * 3 * BYTES_PER_FQ4 + self.l_rem * BYTES_PER_FQ4;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_y_b = (cfg.kappa_din + cfg.kappa_dout + cfg.kappa_drem + 12) * BYTES_PER_RQ;
            let header_bytes = u_rem_b + sc2_out_b + sc2_rem_b + sc1_b + v_y_b;
            let stage2_bytes = self.schedule.checked_expected_stage2_bytes(lay.num_vars, cfg.beta_0)?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        }
    }
}

/// Non-ZK proof for a `D_div > 1` Hop 2 edit.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop2DivPlainProof {
    pub u_rem: Vec<Rq>,
    pub sc2_out: CubicSumcheckProof4,
    pub nu_out: Vec<Fq4>,
    pub sc2_rem: CubicSumcheckProof4,
    pub nu_rem: Vec<Fq4>,
    pub sc1: SumcheckProof4,
    pub v_in: Vec<Rq>,
    pub y_in: Rq4,
    pub v_out: Vec<Rq>,
    pub y_out: Rq4,
    pub v_rem: Vec<Rq>,
    pub y_rem: Rq4,
    pub folds: Vec<LevelProof>,
    pub terminal: TerminalProof,
}

/// ZK proof for a `D_div > 1` Hop 2 edit (with mandatory 11-plane Booleanity `SC2_out` on `u_h`).
#[derive(Clone, PartialEq, Eq)]
pub struct Hop2DivZkProof {
    pub u_rem: Vec<Rq>,
    pub u_alg: Vec<Rq>,
    pub sc2_out: MaskedSc2Proof4,
    pub nu_out_schnorr: NuBitsSchnorrProof4,
    pub sc2_rem: MaskedSc2Proof4,
    pub nu_rem_schnorr: NuBitsSchnorrProof4,
    pub sc1: MaskedSc1Proof4,
    pub v_in: Vec<Rq>,
    pub v_out: Vec<Rq>,
    pub v_rem: Vec<Rq>,
    pub folds: Vec<ZkLevelProof>,
    pub terminal: ZkTerminalProof,
}

#[derive(Clone, PartialEq, Eq)]
pub enum Hop2DivProof {
    Plain(Box<Hop2DivPlainProof>),
    Zk(Box<Hop2DivZkProof>),
}

fn init_div_transcript(
    profile: &Hop2DivProfile,
    binding: &[u8; 64],
    op: &Hop2DivOp,
    u_in: &[Rq],
    u_out: &[Rq],
) -> Transcript {
    let mut tr = Transcript::new(if profile.is_zk() {
        HOP2_DIV_ZK_TRANSCRIPT_DOMAIN
    } else {
        HOP2_DIV_TRANSCRIPT_DOMAIN
    });
    tr.absorb_bytes(b"hop2_div_binding", binding);
    tr.absorb_bytes(b"hop2_div_profile_digest", &profile.digest);
    tr.absorb_u64(b"hop2_edit_mode", u64::from(op.desc.edit_mode_tag()));
    tr.absorb_u64(b"hop2_has_rem", 1);
    tr.absorb_u64(b"hop2_has_11bit_range", 1);
    tr.absorb_u64(b"hop2_is_zk", u64::from(profile.is_zk()));
    op.absorb(&mut tr);
    tr.absorb_u64(b"ell_in", profile.root_cfg.ell_in as u64);
    tr.absorb_u64(b"ell_w", profile.root_cfg.ell_w as u64);
    absorb_rq_slice_labeled(&mut tr, b"hop2-div-u-in", u_in);
    absorb_rq_slice_labeled(&mut tr, b"hop2-div-u-out", u_out);
    tr
}

fn open_col_masks_w_evals(
    params: &greyhound::Params,
    r_plane: usize,
    l_planes: usize,
    point: &[Fq4],
    eta: Fq4,
    col_masks: &[u64],
    threads: usize,
) -> [Vec<Rq>; 4] {
    if e2e::bridge_direct_enabled() {
        e2e::compute_four_chunk_inner_products_col_masks_direct_par(point, col_masks, params.m, params.r, threads)
    } else {
        let (_, bins) = crate::rangeproof::build_compact_planes_eval_vectors_fq4_par(
            point, eta, params.m, r_plane, l_planes, threads,
        );
        e2e::compute_four_chunk_inner_products_col_masks_par(col_masks, params.m, params.r, &bins, threads)
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_hop2_div_root_plain(
    profile: &Hop2DivProfile,
    u_in: &[Rq],
    v_in: &[Rq],
    y_in: &Rq4,
    sigma_in: &[Fq4],
    c_in: &[Challenge],
    u_out: &[Rq],
    v_out: &[Rq],
    y_out: &Rq4,
    sigma_out: &[Fq4],
    eta_out: Fq4,
    c_out: &[Challenge],
    u_rem: &[Rq],
    v_rem: &[Rq],
    y_rem: &Rq4,
    sigma_rem: &[Fq4],
    eta_rem: Fq4,
    c_rem: &[Challenge],
    threads: usize,
) -> LinearRelation {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    let mut rows = Vec::new();
    let eta_in = Fq4::from_base(F::from_u64(2));

    push_hop_block_rows_pub(
        &mut rows, pi, profile.in_commit.r_plane, HOP_COEFF_PLANES,
        lay.in_t_off, lay.in_t_len, lay.in_w_off, lay.in_w_len, lay.in_z0_off, lay.in_z1_off,
        lay.r_in_off, 0, lay.r_vin_off, 0, cfg.kappa_din, cfg.split_base_in,
        None, cfg.seed_din, cfg.seed_din_256, cfg.seed_din_blind_256,
        u_in, v_in, Some(y_in), sigma_in, eta_in, c_in, false, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, po, profile.out_commit.r_plane, HOP_COEFF_PLANES,
        lay.out_t_off, lay.out_t_len, lay.out_w_off, lay.out_w_len, lay.out_z0_off, lay.out_z1_off,
        lay.r_out_off, 0, lay.r_vout_off, 0, cfg.kappa_dout, cfg.split_base_out,
        None, cfg.seed_dout, cfg.seed_dout_256, cfg.seed_dout_blind_256,
        u_out, v_out, Some(y_out), sigma_out, eta_out, c_out, false, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, pr, profile.r_plane_rem, profile.l_rem,
        lay.rem_t_off, lay.rem_t_len, lay.rem_w_off, lay.rem_w_len, lay.rem_z0_off, lay.rem_z1_off,
        lay.r_brem_off, 0, lay.r_vrem_off, 0, cfg.kappa_drem, cfg.split_base_rem,
        None, cfg.seed_drem, cfg.seed_drem_256, cfg.seed_drem_blind_256,
        u_rem, v_rem, Some(y_rem), sigma_rem, eta_rem, c_rem, false, threads,
    );

    LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows: Vec::new() }
}

#[allow(clippy::too_many_arguments)]
fn compile_hop2_div_root_zk(
    profile: &Hop2DivProfile,
    u_in: &[Rq],
    v_in: &[Rq],
    sigma_in: &[Fq4],
    q_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_in: &[Challenge],
    u_out: &[Rq],
    v_out: &[Rq],
    sigma_out: &[Fq4],
    rho_sc2_out: Fq4,
    nu_out_claim: &NuBitsSchnorrLinearClaim4,
    c_out: &[Challenge],
    u_rem: &[Rq],
    v_rem: &[Rq],
    sigma_rem: &[Fq4],
    rho_sc2_rem: Fq4,
    nu_rem_claim: &NuBitsSchnorrLinearClaim4,
    c_rem: &[Challenge],
    u_alg: &[Rq],
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    let mut rows = Vec::new();
    let eta_in = Fq4::from_base(F::from_u64(2));

    push_hop_block_rows_pub(
        &mut rows, pi, profile.in_commit.r_plane, HOP_COEFF_PLANES,
        lay.in_t_off, lay.in_t_len, lay.in_w_off, lay.in_w_len, lay.in_z0_off, lay.in_z1_off,
        lay.r_in_off, lay.m_in_blind, lay.r_vin_off, lay.m_vin_blind, cfg.kappa_din, cfg.split_base_in,
        profile.in_commit.seed_b_blind, cfg.seed_din, cfg.seed_din_256, cfg.seed_din_blind_256,
        u_in, v_in, None, sigma_in, eta_in, c_in, true, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, po, profile.out_commit.r_plane, HOP_COEFF_PLANES,
        lay.out_t_off, lay.out_t_len, lay.out_w_off, lay.out_w_len, lay.out_z0_off, lay.out_z1_off,
        lay.r_out_off, lay.m_out_blind, lay.r_vout_off, lay.m_vout_blind, cfg.kappa_dout, cfg.split_base_out,
        profile.out_commit.seed_b_blind, cfg.seed_dout, cfg.seed_dout_256, cfg.seed_dout_blind_256,
        u_out, v_out, None, sigma_out, nu_out_claim.eta_fold, c_out, true, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, pr, profile.r_plane_rem, profile.l_rem,
        lay.rem_t_off, lay.rem_t_len, lay.rem_w_off, lay.rem_w_len, lay.rem_z0_off, lay.rem_z1_off,
        lay.r_brem_off, lay.m_brem_blind, lay.r_vrem_off, lay.m_vrem_blind, cfg.kappa_drem, cfg.split_base_rem,
        Some(cfg.seed_brem_blind_256), cfg.seed_drem, cfg.seed_drem_256, cfg.seed_drem_blind_256,
        u_rem, v_rem, None, sigma_rem, nu_rem_claim.eta_fold, c_rem, true, threads,
    );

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

    // 20 constant-term rows:
    //   0..4  : SC1 final claim (with delta_link = delta_out + delta_rem)
    //   4..12 : SC2_out + 11-plane Booleanity nu_out Schnorr
    //  12..20 : SC2_rem + L_rem weighted remainder nu_rem Schnorr
    let full_alg_spec = lay.full_alg_spec();
    let sc1_weights = UniSumMask4::eval_weights(sigma_in);
    let two_inv = F(P.div_ceil(2));
    let link_scale = Fq4::from_base(two_inv.pow(lay.ell_in as u64));
    let mut sc1_alg_terms: Vec<(usize, Fq4)> =
        sc1_weights.iter().enumerate().map(|(idx, &w)| (idx, rho_sc1.mul(w))).collect();
    sc1_alg_terms.push((lay.sc2_out_base, link_scale));
    sc1_alg_terms.push((lay.sc2_rem_base, link_scale));

    let bout_in = compact_planes_bout_fq4(
        sigma_in, eta_in, pi.m, profile.in_commit.r_plane, HOP_COEFF_PLANES,
    );
    let e_final1_limbs = e_final1.to_base_coeffs();
    let mut ct_rows = Vec::with_capacity(20);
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

    let sc2_out_ct = nu_bits_schnorr_ct_rows(
        lay.out_w_off,
        po.m,
        profile.out_commit.r_plane,
        HOP_COEFF_PLANES,
        BYTE_LOG_BASE,
        BYTE_DIGITS,
        sigma_out,
        rho_sc2_out,
        &lay.sc2_out_spec(),
        nu_out_claim,
    );
    ct_rows.extend_from_slice(&sc2_out_ct);

    let sc2_rem_ct = nu_bits_schnorr_ct_rows(
        lay.rem_w_off,
        pr.m,
        profile.r_plane_rem,
        profile.l_rem,
        BYTE_LOG_BASE,
        BYTE_DIGITS,
        sigma_rem,
        rho_sc2_rem,
        &lay.sc2_rem_spec(),
        nu_rem_claim,
    );
    ct_rows.extend_from_slice(&sc2_rem_ct);

    let rel0 = LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows };
    (rel0, lay.incoming_norm0_spec())
}

/// Apply `desc` (`Requantize` or `Downscale2x`), commit `u_h`, and prove the Hop 2 relation
/// including the mandatory 11-plane Booleanity range check on hidden `u_h` and weighted remainder
/// range check on `u_rem`.
#[allow(clippy::too_many_arguments)]
pub fn prove_hop2_div<R: ZkRng>(
    profile: &Hop2DivProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop2DivDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    out_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<(Coeffs, HopCommitment, Hop2DivProof), ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid div descriptor"))?;
    let (out_coeffs, remainders) = op
        .apply_with_remainders_par(in_coeffs, threads)
        .map_err(|_| ProveError::InvalidInput("div edit failed"))?;
    let out_commit = profile
        .out_commit
        .commit(&out_coeffs, out_blind_seed, threads)
        .map_err(|_| ProveError::InvalidInput("output commit failed"))?;
    let proof = prove_hop2_div_with_witness(
        profile,
        binding,
        in_commit,
        in_coeffs,
        &out_commit,
        &remainders,
        desc,
        in_blind_seed,
        out_blind_seed,
        rng,
        threads,
    )?;
    Ok((out_coeffs, out_commit, proof))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_hop2_div_with_witness<R: ZkRng>(
    profile: &Hop2DivProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    out_commit: &HopCommitment,
    remainders: &[[u64; 64]],
    desc: &Hop2DivDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    out_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<Hop2DivProof, ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid div descriptor"))?;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    if in_commit.u.len() != pi.kappa2
        || out_commit.u.len() != po.kappa2
        || profile.is_zk() != in_blind_seed.is_some()
        || profile.is_zk() != out_blind_seed.is_some()
    {
        return Err(ProveError::InvalidInput("commitment or blinding seed mismatch"));
    }

    let (rem_packed, rem_col_masks) = op
        .pack_remainders(remainders, pr.m, profile.r_plane_rem, threads)
        .map_err(|_| ProveError::InvalidInput("invalid remainders"))?;
    let (mut u_rem, t_rem, _, _) =
        greyhound::commit_bits_col_masks_ntt_with_timings(pr, &rem_col_masks, threads);

    let mut tr = init_div_transcript(profile, binding, &op, &in_commit.u, &out_commit.u);
    let _t0 = Instant::now();
    if let (Some(in_seed), Some(out_seed)) = (in_blind_seed, out_blind_seed) {
        prove_div_zk(
            profile,
            &op,
            &mut tr,
            in_commit,
            in_coeffs,
            out_commit,
            &rem_packed,
            &rem_col_masks,
            &mut u_rem,
            t_rem,
            in_seed,
            out_seed,
            rng,
            threads,
        )
    } else {
        prove_div_plain(
            profile,
            &op,
            &mut tr,
            in_commit,
            in_coeffs,
            out_commit,
            &rem_packed,
            &rem_col_masks,
            u_rem,
            t_rem,
            threads,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_div_plain(
    profile: &Hop2DivProfile,
    op: &Hop2DivOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    out_commit: &HopCommitment,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    u_rem: Vec<Rq>,
    t_rem: Vec<Vec<Rq>>,
    threads: usize,
) -> Result<Hop2DivProof, ProveError> {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;

    absorb_rq_slice_labeled(tr, b"hop2-div-u-rem", &u_rem);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);
    let eq_r_hi = eq_table_ext(&rho_w[6..]);

    // 1. Mandatory 11-plane Booleanity + weighted output SC2_out on u_out.
    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let (sc2_out, sigma_out, nu_out) = prove_block_weighted_sc2_ext(
        &out_commit.packed_planes,
        op.out_blocks,
        cfg.ell_w,
        &op.out_freq_weights,
        &rho_w[..6],
        &eq_r_hi[..op.out_blocks],
        &tau_out,
        gamma_out,
        beta_out,
        tr,
        threads,
    );
    for &nu in &nu_out {
        tr.absorb_ext(nu);
    }
    let eta_out = tr.challenge_fq4(b"eta_out");

    // 2. Weighted remainder SC2_rem on u_rem.
    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let (sc2_rem, sigma_rem, nu_rem) = prove_block_weighted_sc2_ext(
        rem_packed,
        op.out_blocks,
        cfg.ell_w,
        &op.rem_freq_weights,
        &rho_w[..6],
        &eq_r_hi[..op.out_blocks],
        &tau_rem,
        gamma_rem,
        beta_rem,
        tr,
        threads,
    );
    for &nu in &nu_rem {
        tr.absorb_ext(nu);
    }
    let eta_rem = tr.challenge_fq4(b"eta_rem");

    // 3. SC1 on shifted input s_in = c_in + 1024 (eta_in = 2).
    let q = op.build_q_table(&rho_w, cfg.ell_in);
    let s_in = op
        .build_shifted_input(in_coeffs, cfg.ell_in)
        .map_err(|_| ProveError::InvalidInput("invalid input coeffs"))?;
    let (sc1, sigma_in, _, _) = prove_sc1_fq4_tables_ext(q, s_in, tr, threads);

    // 4. Stage-1 openings of u_in, u_out, u_rem.
    let eta_in = Fq4::from_base(F::from_u64(2));
    let bout_in = compact_planes_bout_fq4(&sigma_in, eta_in, pi.m, profile.in_commit.r_plane, HOP_COEFF_PLANES);
    let w_evals_in = open_col_masks_w_evals(pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, &sigma_in, eta_in, &in_commit.col_masks, threads);
    let y_in = combine_outer_w_evals(&bout_in, &w_evals_in);
    let w_hat_in = decompose_w_evals_balanced(&w_evals_in).ok_or(ProveError::RootCompleteness)?;
    let v_in = commit_w_hat_par(cfg.seed_din, cfg.kappa_din, &w_hat_in, threads);

    let bout_out = compact_planes_bout_fq4(&sigma_out, eta_out, po.m, profile.out_commit.r_plane, HOP_COEFF_PLANES);
    let w_evals_out = open_col_masks_w_evals(po, profile.out_commit.r_plane, HOP_COEFF_PLANES, &sigma_out, eta_out, &out_commit.col_masks, threads);
    let y_out = combine_outer_w_evals(&bout_out, &w_evals_out);
    let w_hat_out = decompose_w_evals_balanced(&w_evals_out).ok_or(ProveError::RootCompleteness)?;
    let v_out = commit_w_hat_par(cfg.seed_dout, cfg.kappa_dout, &w_hat_out, threads);

    let bout_rem = compact_planes_bout_fq4(&sigma_rem, eta_rem, pr.m, profile.r_plane_rem, profile.l_rem);
    let w_evals_rem = open_col_masks_w_evals(pr, profile.r_plane_rem, profile.l_rem, &sigma_rem, eta_rem, rem_col_masks, threads);
    let y_rem = combine_outer_w_evals(&bout_rem, &w_evals_rem);
    let w_hat_rem = decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
    let v_rem = commit_w_hat_par(cfg.seed_drem, cfg.kappa_drem, &w_hat_rem, threads);

    absorb_rq_slice_labeled(tr, b"hop2-div-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop2-div-y-in", &y_in.c);
    absorb_rq_slice_labeled(tr, b"hop2-div-v-out", &v_out);
    absorb_rq_slice_labeled(tr, b"hop2-div-y-out", &y_out.c);
    absorb_rq_slice_labeled(tr, b"hop2-div-v-rem", &v_rem);
    absorb_rq_slice_labeled(tr, b"hop2-div-y-rem", &y_rem.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_rem", pr.r);

    let z_in = greyhound::fold_bits_col_masks_par(&in_commit.col_masks, pi.m, pi.r, &c_in, false, false, threads);
    let z_out = greyhound::fold_bits_col_masks_par(&out_commit.col_masks, po.m, po.r, &c_out, false, false, threads);
    let z_rem = greyhound::fold_bits_col_masks_par(rem_col_masks, pr.m, pr.r, &c_rem, false, false, threads);

    let p_in = build_root_witness_crop(&in_commit.t, &w_evals_in, &z_in, cfg.split_base_in).ok_or(ProveError::RootCompleteness)?;
    let p_out = build_root_witness_crop(&out_commit.t, &w_evals_out, &z_out, cfg.split_base_out).ok_or(ProveError::RootCompleteness)?;
    let p_rem = build_root_witness_crop(&t_rem, &w_evals_rem, &z_rem, cfg.split_base_rem).ok_or(ProveError::RootCompleteness)?;
    let mut y0 = Vec::with_capacity(profile.layout.num_vars);
    y0.extend_from_slice(&p_in.y0);
    y0.extend_from_slice(&p_out.y0);
    y0.extend_from_slice(&p_rem.y0);

    let rel0 = compile_hop2_div_root_plain(
        profile, &in_commit.u, &v_in, &y_in, &sigma_in, &c_in, &out_commit.u, &v_out, &y_out,
        &sigma_out, eta_out, &c_out, &u_rem, &v_rem, &y_rem, &sigma_rem, eta_rem, &c_rem, threads,
    );

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let (folds, final_rel, final_y, _, term_token) = try_prove_folds_derived_with_detailed_timings(
        &profile.schedule, &rel0, y0, tr, PreAbsorbedRelation::new(stmt_digest, 1), threads,
    )
    .map_err(|level| ProveError::FoldCompleteness { level })?;
    let terminal = try_prove_terminal_derived_with_threads(
        &final_rel, &final_y, &profile.schedule.terminal, tr, term_token, threads,
    )
    .ok_or(ProveError::TerminalCompleteness)?;

    Ok(Hop2DivProof::Plain(Box::new(Hop2DivPlainProof {
        u_rem,
        sc2_out,
        nu_out,
        sc2_rem,
        nu_rem,
        sc1,
        v_in,
        y_in,
        v_out,
        y_out,
        v_rem,
        y_rem,
        folds,
        terminal,
    })))
}

#[allow(clippy::too_many_arguments)]
fn prove_div_zk<R: ZkRng>(
    profile: &Hop2DivProfile,
    op: &Hop2DivOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    out_commit: &HopCommitment,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    u_rem: &mut [Rq],
    t_rem: Vec<Vec<Rq>>,
    in_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    out_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
) -> Result<Hop2DivProof, ProveError> {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;

    let mut stmt0 = [0u8; 64];
    tr.clone_xof().squeeze(&mut stmt0);
    let mut raw = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw);
    let mut hx = Shake256::new();
    hx.absorb(HOP2_DIV_HEDGED_RNG_DOMAIN);
    hx.absorb(&raw);
    hx.absorb(&stmt0);
    let mut hedged = [0u8; zk::SECRET_SEED_BYTES];
    hx.squeeze(&mut hedged);
    zk::zeroize_bytes(&mut raw);
    let mut hrng = Shake256Rng::from_seed(HOP2_DIV_HEDGED_RNG_DOMAIN, &hedged);
    zk::zeroize_bytes(&mut hedged);
    let rng = &mut hrng;

    let mut r_in = zk::sample_cam_blinding(in_blind_seed, lay.m_in_blind);
    let mut r_out = zk::sample_cam_blinding(out_blind_seed, lay.m_out_blind);
    let mut r_brem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_brem_blind);
    let u_rem_blind = commit_i16_256_ntt_par(&cfg.seed_brem_blind_256, pr.kappa2, &r_brem, threads);
    for (dst, b) in u_rem.iter_mut().zip(u_rem_blind.iter()) {
        *dst = dst.add(b);
    }

    // Pre-challenge masks committed in u_alg: [sc1_mask, norm0_mask, sc2_out_alg, sc2_rem_alg].
    let sc1_mask = UniSumMask4::sample_uniform(rng, lay.ell_in);
    let norm_opening0 = ZkNormMaskOpening::sample_uniform(rng, lay.ell_norm_0);
    let delta_out = sample_fq4_from_rng(rng);
    let sc2_out_mask = CubicUniSumMask4::sample_uniform(rng, lay.ell_w);
    let nu_out_mask = NuBitsSchnorrMask4::sample_uniform(rng, HOP_COEFF_PLANES);
    let delta_rem = sample_fq4_from_rng(rng);
    let sc2_rem_mask = CubicUniSumMask4::sample_uniform(rng, lay.ell_w);
    let nu_rem_mask = NuBitsSchnorrMask4::sample_uniform(rng, profile.l_rem);

    let mut alg = Vec::with_capacity(lay.m_alg_rings * (D / 4));
    alg.extend_from_slice(&sc1_mask.to_scalars());
    alg.extend_from_slice(&norm_opening0.to_scalars());
    debug_assert_eq!(alg.len(), lay.sc2_out_base);
    alg.push(delta_out);
    alg.extend_from_slice(&sc2_out_mask.to_scalars());
    alg.extend_from_slice(&nu_out_mask.to_scalars());
    debug_assert_eq!(alg.len(), lay.sc2_rem_base);
    alg.push(delta_rem);
    alg.extend_from_slice(&sc2_rem_mask.to_scalars());
    alg.extend_from_slice(&nu_rem_mask.to_scalars());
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

    absorb_rq_slice_labeled(tr, b"hop2-div-zk-u-rem", u_rem);
    absorb_rq_slice_labeled(tr, b"hop2-div-zk-u-alg", &u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);
    let eq_r_hi = eq_table_ext(&rho_w[6..]);

    // 1. Masked SC2_out (mandatory 11-plane Booleanity + weighted output) + nu_out Schnorr.
    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let sc2_out = prove_masked_block_weighted_sc2_ext(
        &out_commit.packed_planes,
        op.out_blocks,
        cfg.ell_w,
        &op.out_freq_weights,
        &rho_w[..6],
        &eq_r_hi[..op.out_blocks],
        &tau_out,
        gamma_out,
        beta_out,
        &sc2_out_mask,
        delta_out,
        tr,
        threads,
    );
    let (a_out, b_out) = Hop2DivOp::weighted_nu_quad_coeffs(
        op.out_blocks, &op.out_freq_weights, &rho_w, &tau_out, &sc2_out.sigma, gamma_out, beta_out,
    );
    let (nu_out_schnorr, chi_out, eta_out) =
        prove_nu_bits_schnorr(&a_out, &b_out, &sc2_out.nu_bits, &nu_out_mask, tr);
    let nu_out_claim = build_nu_claim(&nu_out_schnorr, &a_out, &b_out, sc2_out.e_final, chi_out, eta_out);

    // 2. Masked SC2_rem (weighted remainder planes) + nu_rem Schnorr.
    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let sc2_rem = prove_masked_block_weighted_sc2_ext(
        rem_packed,
        op.out_blocks,
        cfg.ell_w,
        &op.rem_freq_weights,
        &rho_w[..6],
        &eq_r_hi[..op.out_blocks],
        &tau_rem,
        gamma_rem,
        beta_rem,
        &sc2_rem_mask,
        delta_rem,
        tr,
        threads,
    );
    let (a_rem, b_rem) = Hop2DivOp::weighted_nu_quad_coeffs(
        op.out_blocks, &op.rem_freq_weights, &rho_w, &tau_rem, &sc2_rem.sigma, gamma_rem, beta_rem,
    );
    let (nu_rem_schnorr, chi_rem, eta_rem) =
        prove_nu_bits_schnorr(&a_rem, &b_rem, &sc2_rem.nu_bits, &nu_rem_mask, tr);
    let nu_rem_claim = build_nu_claim(&nu_rem_schnorr, &a_rem, &b_rem, sc2_rem.e_final, chi_rem, eta_rem);

    // 3. Masked SC1 on shifted input s_in with link = delta_out + delta_rem.
    let sc1_link = delta_out.add(delta_rem);
    let mut src = DivSc1Source::new(
        &op.desc,
        op.downscale.as_ref(),
        op.in_mcu_cols,
        op.out_mcu_cols,
        op.in_blocks,
        op.out_blocks,
        in_coeffs,
        &rho_w[..6],
        &eq_r_hi[..op.out_blocks],
        cfg.ell_in,
        threads,
    )
    .map_err(|_| ProveError::InvalidInput("invalid input coeffs"))?;
    let sc1_out = prove_masked_sc1_source(cfg.ell_in, &mut src, &sc1_mask, sc1_link, tr);

    // 4. Stage-1 openings of u_in, u_out, u_rem.
    let eta_in = Fq4::from_base(F::from_u64(2));
    let w_evals_in = open_col_masks_w_evals(pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, &sc1_out.sigma, eta_in, &in_commit.col_masks, threads);
    let w_hat_in = decompose_w_evals_balanced(&w_evals_in).ok_or(ProveError::RootCompleteness)?;
    let mut r_vin = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vin_blind);
    let mut v_in = commit_i16_256_ntt_par(&cfg.seed_din_256, cfg.kappa_din, &w_hat_in, threads);
    for (dst, b) in v_in.iter_mut().zip(commit_i16_256_ntt_par(&cfg.seed_din_blind_256, cfg.kappa_din, &r_vin, threads)) {
        *dst = dst.add(&b);
    }

    let w_evals_out = open_col_masks_w_evals(po, profile.out_commit.r_plane, HOP_COEFF_PLANES, &sc2_out.sigma, eta_out, &out_commit.col_masks, threads);
    let w_hat_out = decompose_w_evals_balanced(&w_evals_out).ok_or(ProveError::RootCompleteness)?;
    let mut r_vout = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vout_blind);
    let mut v_out = commit_i16_256_ntt_par(&cfg.seed_dout_256, cfg.kappa_dout, &w_hat_out, threads);
    for (dst, b) in v_out.iter_mut().zip(commit_i16_256_ntt_par(&cfg.seed_dout_blind_256, cfg.kappa_dout, &r_vout, threads)) {
        *dst = dst.add(&b);
    }

    let w_evals_rem = open_col_masks_w_evals(pr, profile.r_plane_rem, profile.l_rem, &sc2_rem.sigma, eta_rem, rem_col_masks, threads);
    let w_hat_rem = decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
    let mut r_vrem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vrem_blind);
    let mut v_rem = commit_i16_256_ntt_par(&cfg.seed_drem_256, cfg.kappa_drem, &w_hat_rem, threads);
    for (dst, b) in v_rem.iter_mut().zip(commit_i16_256_ntt_par(&cfg.seed_drem_blind_256, cfg.kappa_drem, &r_vrem, threads)) {
        *dst = dst.add(&b);
    }

    absorb_rq_slice_labeled(tr, b"hop2-div-zk-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop2-div-zk-v-out", &v_out);
    absorb_rq_slice_labeled(tr, b"hop2-div-zk-v-rem", &v_rem);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_rem", pr.r);

    let z_in = greyhound::fold_bits_col_masks_par(&in_commit.col_masks, pi.m, pi.r, &c_in, false, true, threads);
    let z_out = greyhound::fold_bits_col_masks_par(&out_commit.col_masks, po.m, po.r, &c_out, false, true, threads);
    let z_rem = greyhound::fold_bits_col_masks_par(rem_col_masks, pr.m, pr.r, &c_rem, false, true, threads);

    let t_in_c = center_u8_digits(&in_commit.t).ok_or(ProveError::RootCompleteness)?;
    let (z_in0, z_in1) = split_z_vec(&z_in, cfg.split_base_in).ok_or(ProveError::RootCompleteness)?;
    let t_out_c = center_u8_digits(&out_commit.t).ok_or(ProveError::RootCompleteness)?;
    let (z_out0, z_out1) = split_z_vec(&z_out, cfg.split_base_out).ok_or(ProveError::RootCompleteness)?;
    let t_rem_c = center_u8_digits(&t_rem).ok_or(ProveError::RootCompleteness)?;
    let (z_rem0, z_rem1) = split_z_vec(&z_rem, cfg.split_base_rem).ok_or(ProveError::RootCompleteness)?;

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
    y0.extend_from_slice(&t_rem_c);
    y0.extend_from_slice(&w_hat_rem);
    y0.extend_from_slice(&z_rem0);
    y0.extend_from_slice(&z_rem1);
    y0.extend_from_slice(&r_brem);
    y0.extend_from_slice(&r_vrem);
    y0.extend_from_slice(&m_alg_hat);
    y0.extend_from_slice(&r_alg);
    zk::zeroize_i16_polys(&mut r_in);
    zk::zeroize_i16_polys(&mut r_vin);
    zk::zeroize_i16_polys(&mut r_out);
    zk::zeroize_i16_polys(&mut r_vout);
    zk::zeroize_i16_polys(&mut r_brem);
    zk::zeroize_i16_polys(&mut r_vrem);
    zk::zeroize_i16_polys(&mut r_alg);
    if y0.len() != lay.x_slack_off {
        return Err(ProveError::InvalidInput("ZK div root witness mismatch"));
    }
    let segs = lay.norm_segments(&cfg.seg_beta);
    y0.resize(lay.num_vars, [0i16; D]);
    segs.fill_slacks_i16(&mut y0).ok_or(ProveError::RootCompleteness)?;

    let (rel0, norm0) = compile_hop2_div_root_zk(
        profile, &in_commit.u, &v_in, &sc1_out.sigma, sc1_out.q_t_eval, sc1_out.rho, sc1_out.e_final, &c_in,
        &out_commit.u, &v_out, &sc2_out.sigma, sc2_out.rho, &nu_out_claim, &c_out,
        u_rem, &v_rem, &sc2_rem.sigma, sc2_rem.rho, &nu_rem_claim, &c_rem, &u_alg, threads,
    );

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    // Level 0 proves the segment bounds instead of one bound.
    let apply = |r: &LinearRelation, y: &[[i16; D]], _: &mut Transcript| Some((r.clone(), y.to_vec(), segs.clone()));
    let merge = ZkProverMerge { after_level: 0, apply: &apply };
    let mut stage2 = try_prove_folds_zk_derived_with_merge(
        &profile.schedule, &rel0, y0, &norm0, norm_opening0, tr, rng, PreAbsorbedRelation::new(stmt_digest, 1), threads, &merge,
    )
    .map_err(|e| match e {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    stage2.final_y.zeroize();

    Ok(Hop2DivProof::Zk(Box::new(Hop2DivZkProof {
        u_rem: u_rem.to_vec(),
        u_alg,
        sc2_out: sc2_out.proof,
        nu_out_schnorr,
        sc2_rem: sc2_rem.proof,
        nu_rem_schnorr,
        sc1: sc1_out.proof,
        v_in,
        v_out,
        v_rem,
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    })))
}

fn build_nu_claim(
    schnorr: &NuBitsSchnorrProof4,
    a_c: &[Fq4],
    b_c: &[Fq4],
    e_final: Fq4,
    chi: Fq4,
    eta_fold: Fq4,
) -> NuBitsSchnorrLinearClaim4 {
    let chi_sq = chi.square();
    let mut quad_sum = Fq4::ZERO;
    for l in 0..a_c.len() {
        let z = schnorr.z_nu[l];
        quad_sum = quad_sum.add(a_c[l].mul(z.square())).add(chi.mul(b_c[l]).mul(z));
    }
    let quad_rhs = quad_sum
        .sub(schnorr.c0)
        .sub(chi.mul(schnorr.c1))
        .sub(chi_sq.mul(e_final));
    let bind_rhs = combine_folded_nu_evals(&schnorr.z_nu, eta_fold);
    NuBitsSchnorrLinearClaim4 { chi, chi_sq, quad_rhs, eta_fold, bind_rhs }
}

/// Verify a `D_div > 1` Hop 2 proof (`Requantize` or `Downscale2x`).
pub fn verify_hop2_div(
    profile: &Hop2DivProfile,
    binding: &[u8; 64],
    u_in: &[Rq],
    u_out: &[Rq],
    desc: &Hop2DivDesc,
    proof: &Hop2DivProof,
    threads: usize,
) -> bool {
    let threads = threads.max(1);
    let Ok(op) = profile.operator(desc) else {
        return false;
    };
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    if u_in.len() != pi.kappa2
        || u_out.len() != po.kappa2
        || !u_in.iter().chain(u_out).all(is_canonical_rq)
    {
        return false;
    }
    let mut tr = init_div_transcript(profile, binding, &op, u_in, u_out);
    match (profile.is_zk(), proof) {
        (false, Hop2DivProof::Plain(p)) => verify_div_plain(profile, &op, &mut tr, u_in, u_out, p, threads),
        (true, Hop2DivProof::Zk(p)) => verify_div_zk(profile, &op, &mut tr, u_in, u_out, p, threads),
        _ => false,
    }
}

fn verify_div_plain(
    profile: &Hop2DivProfile,
    op: &Hop2DivOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    u_out: &[Rq],
    proof: &Hop2DivPlainProof,
    threads: usize,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_rem.len() != pr.kappa2
        || proof.v_in.len() != cfg.kappa_din
        || proof.v_out.len() != cfg.kappa_dout
        || proof.v_rem.len() != cfg.kappa_drem
        || proof.nu_out.len() != HOP_COEFF_PLANES
        || proof.nu_rem.len() != profile.l_rem
        || !proof.u_rem.iter().chain(&proof.v_in).chain(&proof.v_out).chain(&proof.v_rem).all(is_canonical_rq)
        || !proof.y_in.is_canonical()
        || !proof.y_out.is_canonical()
        || !proof.y_rem.is_canonical()
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop2-div-u-rem", &proof.u_rem);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);

    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let Some((s_out, sigma_out)) = verify_freq_weighted_sc2_ext(
        &proof.sc2_out, &proof.nu_out, op.out_blocks, cfg.ell_w, &op.out_freq_weights, &rho_w, &tau_out, gamma_out, beta_out, tr,
    ) else {
        return false;
    };
    for &nu in &proof.nu_out {
        tr.absorb_ext(nu);
    }
    let eta_out = tr.challenge_fq4(b"eta_out");
    if proof.y_out.ct() != combine_folded_nu_evals(&proof.nu_out, eta_out) {
        return false;
    }

    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let Some((s_rem, sigma_rem)) = verify_freq_weighted_sc2_ext(
        &proof.sc2_rem, &proof.nu_rem, op.out_blocks, cfg.ell_w, &op.rem_freq_weights, &rho_w, &tau_rem, gamma_rem, beta_rem, tr,
    ) else {
        return false;
    };
    for &nu in &proof.nu_rem {
        tr.absorb_ext(nu);
    }
    let eta_rem = tr.challenge_fq4(b"eta_rem");
    if proof.y_rem.ct() != combine_folded_nu_evals(&proof.nu_rem, eta_rem) {
        return false;
    }

    let Some((e_final1, sigma_in)) = verify_sumcheck_ext(&proof.sc1, cfg.ell_in, tr) else {
        return false;
    };
    let (q_val, s_off) = op.eval_q_and_offset(&rho_w, &sigma_in);
    let required = s_out.add(s_rem).sub(s_off);
    if proof.sc1.claim != required || q_val.mul(proof.y_in.ct()) != e_final1 {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop2-div-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop2-div-y-in", &proof.y_in.c);
    absorb_rq_slice_labeled(tr, b"hop2-div-v-out", &proof.v_out);
    absorb_rq_slice_labeled(tr, b"hop2-div-y-out", &proof.y_out.c);
    absorb_rq_slice_labeled(tr, b"hop2-div-v-rem", &proof.v_rem);
    absorb_rq_slice_labeled(tr, b"hop2-div-y-rem", &proof.y_rem.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_rem", pr.r);

    let rel0 = compile_hop2_div_root_plain(
        profile, u_in, &proof.v_in, &proof.y_in, &sigma_in, &c_in, u_out, &proof.v_out, &proof.y_out,
        &sigma_out, eta_out, &c_out, &proof.u_rem, &proof.v_rem, &proof.y_rem, &sigma_rem, eta_rem, &c_rem, threads,
    );
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let Some((final_rel, _, term_token)) = verify_folds_derived_with_detailed_timings_and_cache(
        &profile.schedule, &rel0, &proof.folds, tr, PreAbsorbedRelation::new(stmt_digest, 1), None, threads,
    ) else {
        return false;
    };
    verify_terminal_derived_with_threads_and_cache(
        &final_rel, &profile.schedule.terminal, &proof.terminal, tr, term_token, None, threads,
    )
}

fn verify_div_zk(
    profile: &Hop2DivProfile,
    op: &Hop2DivOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    u_out: &[Rq],
    proof: &Hop2DivZkProof,
    threads: usize,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_rem.len() != pr.kappa2
        || proof.u_alg.len() != cfg.kappa_alg
        || proof.v_in.len() != cfg.kappa_din
        || proof.v_out.len() != cfg.kappa_dout
        || proof.v_rem.len() != cfg.kappa_drem
        || proof.nu_out_schnorr.z_nu.len() != HOP_COEFF_PLANES
        || proof.nu_rem_schnorr.z_nu.len() != profile.l_rem
        || !proof
            .u_rem
            .iter()
            .chain(&proof.u_alg)
            .chain(&proof.v_in)
            .chain(&proof.v_out)
            .chain(&proof.v_rem)
            .all(is_canonical_rq)
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop2-div-zk-u-rem", &proof.u_rem);
    absorb_rq_slice_labeled(tr, b"hop2-div-zk-u-alg", &proof.u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);

    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let Some(sc2_out_claim) =
        verify_masked_fused_range_cubic_ext(&proof.sc2_out, cfg.ell_w, HOP_COEFF_PLANES, tr)
    else {
        return false;
    };
    let (a_out, b_out) = Hop2DivOp::weighted_nu_quad_coeffs(
        op.out_blocks, &op.out_freq_weights, &rho_w, &tau_out, &sc2_out_claim.sigma, gamma_out, beta_out,
    );
    let Some(nu_out_claim) =
        verify_nu_bits_schnorr(&proof.nu_out_schnorr, &a_out, &b_out, sc2_out_claim.e_final, tr)
    else {
        return false;
    };

    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let Some(sc2_rem_claim) =
        verify_masked_fused_range_cubic_ext(&proof.sc2_rem, cfg.ell_w, profile.l_rem, tr)
    else {
        return false;
    };
    let (a_rem, b_rem) = Hop2DivOp::weighted_nu_quad_coeffs(
        op.out_blocks, &op.rem_freq_weights, &rho_w, &tau_rem, &sc2_rem_claim.sigma, gamma_rem, beta_rem,
    );
    let Some(nu_rem_claim) =
        verify_nu_bits_schnorr(&proof.nu_rem_schnorr, &a_rem, &b_rem, sc2_rem_claim.e_final, tr)
    else {
        return false;
    };

    let s_off = op.eval_offset(&rho_w);
    let required = sc2_out_claim.s_rem_hat.add(sc2_rem_claim.s_rem_hat).sub(s_off);
    let Some(sc1_claim) = verify_masked_sc1_ext(&proof.sc1, cfg.ell_in, required, tr) else {
        return false;
    };
    let (q_val, _) = op.eval_q_and_offset(&rho_w, &sc1_claim.sigma);

    absorb_rq_slice_labeled(tr, b"hop2-div-zk-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop2-div-zk-v-out", &proof.v_out);
    absorb_rq_slice_labeled(tr, b"hop2-div-zk-v-rem", &proof.v_rem);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_in", pi.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop2_div_c_rem", pr.r);

    let (rel0, norm0) = compile_hop2_div_root_zk(
        profile, u_in, &proof.v_in, &sc1_claim.sigma, q_val, sc1_claim.rho, sc1_claim.e_final, &c_in,
        u_out, &proof.v_out, &sc2_out_claim.sigma, sc2_out_claim.rho, &nu_out_claim, &c_out,
        &proof.u_rem, &proof.v_rem, &sc2_rem_claim.sigma, sc2_rem_claim.rho, &nu_rem_claim, &c_rem,
        &proof.u_alg, threads,
    );

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let segs = profile.layout.norm_segments(&profile.root_cfg.seg_beta);
    let apply = |r: &LinearRelation, _: &mut Transcript| Some((r.clone(), segs.clone()));
    let merge = ZkVerifierMerge { after_level: 0, apply: &apply };
    verify_folds_zk_derived_with_merge(
        &profile.schedule, &rel0, &norm0, &proof.folds, &proof.terminal, tr, PreAbsorbedRelation::new(stmt_digest, 1), None, threads, &merge,
    )
    .is_some()
}

#[cfg(test)]
#[path = "hop2_div_tests.rs"]
mod tests;
