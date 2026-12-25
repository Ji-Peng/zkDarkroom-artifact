//! Uplink DCT relation (Hop 1 pixel-to-coefficient transform): proves that an 8-bit RGB image
//! `w in [0, 255]^{3 * W * H}` committed in `u_w` transforms under the exact integer MCU operator
//! `M_mcu = round(K * M_R) in Z^{384 x 768}` (`K = 2^k`, default `k = 16`) and quantization tables
//! `Q = (Q_luma, Q_chroma)` into quantized DCT coefficients `c in [-1024, 1023]^{1.5 * W * H}`
//! committed in the canonical 11-plane `6-Bin` commitment `u_out`:
//!
//! ```text
//! K * Q_f * c_{m,f} + rem_{m,f} - S_f = (M_mcu * w_m)_f,   rem_{m,f} in [0, K * Q_f),
//! ```
//!
//! with `c_{m,f} = sum_{l=0}^{10} 2^l b_{c,l,m,f} - 1024` self-ranged via 11-plane Booleanity
//! (`SC2_out`) and `rem_{m,f} = sum_{j=0}^{L-1} w_{f,j} b_{rem,j,m,f}` ranged to `[0, K * Q_f)`
//! via per-frequency weighted remainder planes (`SC2_rem`).
//!
//! At Kronecker challenge `rho_dct = (rho_mcu, rho_blk)` (`rho_blk = (rho_freq[0..6], rho_b[6..9])`),
//! the `SC1` weight vector factors as `eq(rho_mcu, m) * v_mcu[p]` where
//! `v_mcu = M_mcu^T * eq(rho_blk) in F_{q^4}^{768}` (`24 KiB`) is computed once for all MCUs.

use crate::bridge::Rq4;
use crate::challenge::{lane_honest_bounds, Challenge, CHALLENGE_OP_NORM_MAX};
use crate::compress::{
    absorb_rq_slice_labeled, b_256_rq, build_g_rq4, build_root_witness_crop, center_u8_digits,
    combine_outer_w_evals, commit_i16_256_ntt_par, commit_w_hat_par, decompose_w_evals_balanced,
    fold_stage1_z_par, mul_by_center_ones, packed_as_flat_bytes, prg_row_sums_par, split_z_vec,
    squeeze_stage1_challenges_labeled, ProveError, BYTE_DIGITS, BYTE_LOG_BASE, CROP_Z_SPLIT_BASE,
    DEFAULT_KAPPA_ALG, DEFAULT_KAPPA_BREM, DEFAULT_KAPPA_DREM, DEFAULT_KAPPA_DW,
    DEFAULT_KAPPA_REM, PIXEL_CENTER, REM_Z_SPLIT_BASE, ROOT_BLIND_BITS,
};
use crate::decomp;
use crate::e2e;
use crate::fext::{ExtField, Fq4};
use crate::rel::PrgMatrixCache;
use crate::vtime;
use crate::field::{F, P};
use crate::fold::{
    try_prove_folds_derived_with_detailed_timings, try_prove_folds_zk_derived_with_threads,
    try_prove_terminal_derived_with_threads, verify_folds_derived_with_detailed_timings_and_cache,
    verify_folds_zk_derived_with_threads_and_cache, verify_terminal_derived_with_threads_and_cache,
    FoldProveError, LevelProof, PreAbsorbedRelation, Schedule, TerminalProof, ZkIncomingNormSpec,
    ZkLevelProof, ZkNormMaskOpening, ZkTerminalProof, MAX_LEVEL_RANK, MAX_WITNESS_LEN,
};
use crate::greyhound;
use crate::hop2::{
    Hop2Error, HopCommitProfile, HopCommitment, COEFF_MAX, COEFF_MIN, COEFF_OFFSET,
    HOP_COEFF_PLANES, HOP_Z_SPLIT_BASE,
};
use crate::hop2_proof::{
    bump_rank_pub, ceil_isqrt_pub, exact_norm_num_vars_pub, hop_block_norm_sq_pub,
    push_hop_block_rows_pub, Hop2ProofSize,
};
use crate::profile::{absorb_params_digest, MsisInstance, CAM_BV_BLIND_ROLE};
use crate::profile_builder::{camera_layout_for_input, msis_instance_passes, rem_layout_for_output};
use crate::rangeproof::{
    build_col_masks_from_packed_planes, combine_folded_nu_evals, compact_planes_bout_fq4,
    nu_bits_schnorr_ct_rows, prove_nu_bits_schnorr, verify_nu_bits_schnorr,
    NuBitsSchnorrLinearClaim4, NuBitsSchnorrMask4, NuBitsSchnorrProof4,
};
use crate::rel::{
    derive_matrix_seed_256_ntt, derive_matrix_seed_ntt, fq4_limb_weights,
    gadget_weighted_packed_fq4_term, i64_to_f, is_canonical_rq, neg_rq, pack_fq4_scalars,
    packed_fq4_rings, CtRow, LinearRelation, LinearRow, MatrixDomain, PackedFq4GadgetSpec, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    build_norm_slack_ring_i16, eq_eval_ext, eq_table_ext, eval_block_freq_weights_at,
    eval_class_freq_weights_at,
    prove_block_weighted_sc2_ext, prove_masked_block_weighted_sc2_ext, prove_masked_sc1_table_ext,
    prove_sc1_table_ext, sample_fq4_from_rng, verify_block_weighted_sc2_ext,
    verify_masked_fused_range_cubic_ext, verify_masked_sc1_ext, verify_sumcheck_ext,
    CubicSumcheckProof4, CubicUniSumMask4, MaskedSc1Proof4, MaskedSc2Proof4, SumcheckProof4,
    Transcript, UniSumMask4,
};
use crate::xof::Shake256;
use crate::zk::{self, Shake256Rng, ZkRng};
use zkd_jpeg_core::{
    decompose_remainder, plane_count, weighted_planes_padded, Coeffs, JpegCoreError, McuOperator,
    QuantTables, DEFAULT_SCALE_SHIFT, MCU_BLOCKS, MCU_COEFFS, MCU_INPUT_LEN,
};

/// Default inner commitment rank `kappa_A` for the internal 8-bit RGB commitment `u_w`
/// (sized for two-sided Module-SIS binding across resolutions up to 30 MP).
pub const RGB_DEFAULT_KAPPA: usize = 18;
/// Default outer commitment rank `kappa_B` for `u_w` (`3,072 B`, `m_cb = 197` in ZK).
pub const RGB_DEFAULT_KAPPA2: usize = 6;
/// Number of hypercube variables indexing one MCU's 384 coefficients (`6 * 64 <= 2^9`).
pub const MCU_BLK_VARS: usize = 9;
/// Ring words of one MCU of interleaved RGB bytes (`768 = 12 * 64`).
pub const MCU_WORDS: usize = MCU_INPUT_LEN / D;

const RGB_COMMIT_SEED_DOMAIN: &[u8] = b"zkdrk-rgb-commit-profile-seed-v1";
const RGB_COMMIT_DIGEST_DOMAIN: &[u8] = b"zkdrk-rgb-commit-profile-digest-v1";
const DCT_DESC_DOMAIN: &[u8] = b"zkdrk-hop1-dct-desc-v1";
const DCT_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop1-dct-v1";
const DCT_ZK_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop1-dct-zk-v1";
const DCT_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-hop1-dct-hedged-rng-v1";
const DCT_PROFILE_SEED_DOMAIN: &[u8] = b"zkdrk-hop1-dct-profile-seed-v1";
const DCT_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop1-dct-profile-digest-v1";
const RGB_SPLIT_BASE_CANDIDATES: [i64; 5] = [CROP_Z_SPLIT_BASE, 768, 512, 384, 256];
const MAX_TUNED_RANK: usize = 64;
const BYTES_PER_RQ: usize = D * 8;
const BYTES_PER_FQ4: usize = 32;

/// Errors returned while constructing or validating a DCT commitment, descriptor, or profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DctError {
    /// Underlying `zkd-jpeg-core` validation or transform error.
    Jpeg(JpegCoreError),
    /// Output 11-plane commitment error.
    Hop2(Hop2Error),
    /// Dimension, alignment, or commitment-capacity mismatch.
    Geometry(&'static str),
    /// Malformed or inadmissible DCT descriptor.
    Descriptor(&'static str),
    /// Profile derivation or Module-SIS gate failure.
    Profile(String),
}

impl From<JpegCoreError> for DctError {
    fn from(e: JpegCoreError) -> Self {
        Self::Jpeg(e)
    }
}

impl From<Hop2Error> for DctError {
    fn from(e: Hop2Error) -> Self {
        Self::Hop2(e)
    }
}

impl std::fmt::Display for DctError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DctError {}

/// Commitment profile for an 8-bit interleaved RGB image `w in [0, 255]^{3 * W * H}` (centered
/// at `o = 128` in the root relation, `A_4` outer blinding in ZK mode).
#[derive(Clone, Debug)]
pub struct RgbCommitProfile {
    pub width: usize,
    pub height: usize,
    pub params: greyhound::Params,
    pub seed_b_blind: Option<[u8; 32]>,
    pub zk: bool,
    pub commit_seed: [u8; 32],
    pub digest: [u8; 32],
}

impl RgbCommitProfile {
    /// Derive the canonical 8-bit RGB commitment profile (`kappa = 18, kappa2 = 6`) for
    /// `width x height` (both multiples of 16).
    pub fn derive(width: usize, height: usize, zk: bool) -> Result<Self, DctError> {
        Self::derive_with_ranks(width, height, RGB_DEFAULT_KAPPA, RGB_DEFAULT_KAPPA2, zk)
    }

    /// Derive an 8-bit RGB commitment profile with explicit ranks `(kappa, kappa2)`.
    pub fn derive_with_ranks(
        width: usize,
        height: usize,
        kappa: usize,
        kappa2: usize,
        zk: bool,
    ) -> Result<Self, DctError> {
        Coeffs::validate_dimensions(width, height)?;
        let input_bytes = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or(DctError::Geometry("RGB byte length overflow"))?;
        let (m, r) = camera_layout_for_input(input_bytes)
            .ok_or(DctError::Geometry("no RGB commitment layout"))?;
        if kappa == 0 || kappa2 == 0 || kappa >= m {
            return Err(DctError::Geometry("invalid RGB commitment ranks"));
        }

        let mut xof = Shake256::new();
        xof.absorb(RGB_COMMIT_SEED_DOMAIN);
        for v in [width, height, m, r, kappa, kappa2] {
            xof.absorb(&(v as u64).to_le_bytes());
        }
        xof.absorb(&[zk as u8]);
        let mut commit_seed = [0u8; 32];
        xof.squeeze(&mut commit_seed);

        let (beta_sq, linf_cap) = lane_honest_bounds(m, r, PIXEL_CENTER);
        let params = greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: derive_matrix_seed_ntt(&commit_seed, 0, b"rgb_A"),
            seed_b: derive_matrix_seed_ntt(&commit_seed, 0, b"rgb_B"),
            beta_sq,
            linf_cap,
        };
        let seed_b_blind = zk.then(|| derive_matrix_seed_256_ntt(&commit_seed, 0, CAM_BV_BLIND_ROLE));

        let mut dx = Shake256::new();
        dx.absorb(RGB_COMMIT_DIGEST_DOMAIN);
        for v in [width, height, m, r] {
            dx.absorb(&(v as u64).to_le_bytes());
        }
        dx.absorb(&[zk as u8]);
        dx.absorb(&commit_seed);
        absorb_params_digest(&mut dx, &params);
        if let Some(sb) = &seed_b_blind {
            dx.absorb(sb);
        }
        let mut digest = [0u8; 32];
        dx.squeeze(&mut digest);

        Ok(Self { width, height, params, seed_b_blind, zk, commit_seed, digest })
    }

    #[inline]
    pub fn input_bytes(&self) -> usize {
        self.width * self.height * 3
    }

    /// Multilinear hypercube dimension `ell_v = 6 + log2(m) + ceil(log2(r))`.
    #[inline]
    pub fn ell_v(&self) -> usize {
        6 + self.params.m.trailing_zeros() as usize
            + self.params.r.next_power_of_two().trailing_zeros() as usize
    }

    /// Number of `A_4` outer blinding ring columns (`32 * kappa2 + 5` in ZK, `0` in non-ZK).
    #[inline]
    pub fn blind_cols(&self) -> usize {
        if self.zk {
            zk::cam_blind_cols(self.params.kappa2)
        } else {
            0
        }
    }

    /// Pack row-major interleaved RGB bytes into `m * r` degree-64 polynomials (zero-padded).
    pub fn pack_rgb(&self, rgb: &[u8]) -> Result<Vec<[u8; D]>, DctError> {
        let expected = self.input_bytes();
        if rgb.len() != expected {
            return Err(DctError::Geometry("RGB buffer length mismatch"));
        }
        let total_polys = self.params.m * self.params.r;
        if expected > total_polys * D {
            return Err(DctError::Geometry("RGB image exceeds commitment capacity"));
        }
        let mut f = vec![[0u8; D]; total_polys];
        let full = expected / D;
        for i in 0..full {
            f[i].copy_from_slice(&rgb[i * D..(i + 1) * D]);
        }
        let rem = expected % D;
        if rem > 0 {
            f[full][..rem].copy_from_slice(&rgb[full * D..]);
        }
        Ok(f)
    }

    /// Commit to `rgb`, adding deterministic `A_4` outer blinding from `blind_seed` iff `self.zk`.
    pub fn commit(
        &self,
        rgb: &[u8],
        blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
        threads: usize,
    ) -> Result<RgbCommitment, DctError> {
        if self.zk != blind_seed.is_some() {
            return Err(DctError::Geometry("blinding seed presence must match profile zk mode"));
        }
        let f = self.pack_rgb(rgb)?;
        let (mut u, t) = greyhound::commit_ntt_with_threads(&self.params, &f, threads);
        if let (true, Some(seed), Some(sb)) = (self.zk, blind_seed, self.seed_b_blind) {
            let mut r_w = zk::sample_cam_blinding(seed, self.blind_cols());
            let ub = commit_i16_256_ntt_par(&sb, self.params.kappa2, &r_w, threads);
            zk::zeroize_i16_polys(&mut r_w);
            for (dst, b) in u.iter_mut().zip(ub.iter()) {
                *dst = dst.add(b);
            }
        }
        Ok(RgbCommitment { u, t, f })
    }
}

/// Opening material and public digest `u` for a committed 8-bit RGB image `w`.
#[derive(Clone)]
pub struct RgbCommitment {
    pub u: Vec<Rq>,
    pub t: Vec<Vec<Rq>>,
    pub f: Vec<[u8; D]>,
}

/// Public descriptor for the uplink DCT quantization relation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DctDesc {
    pub width: usize,
    pub height: usize,
    pub scale_shift: u32,
    pub qtables: QuantTables,
}

impl DctDesc {
    /// Construct a descriptor with explicit scale shift `k` (`K = 2^k`) and quantization tables.
    pub fn new(
        width: usize,
        height: usize,
        scale_shift: u32,
        qtables: QuantTables,
    ) -> Result<Self, DctError> {
        Coeffs::validate_dimensions(width, height)?;
        let _ = McuOperator::new(scale_shift)?;
        qtables.validate()?;
        Ok(Self { width, height, scale_shift, qtables })
    }

    /// Construct a descriptor using the default scale `K = 2^16` and standard IJG quality tables.
    pub fn from_quality(width: usize, height: usize, quality: u8) -> Result<Self, DctError> {
        Self::from_quality_with_shift(width, height, DEFAULT_SCALE_SHIFT, quality)
    }

    /// Construct a descriptor with explicit scale shift `k` and standard IJG quality tables.
    pub fn from_quality_with_shift(
        width: usize,
        height: usize,
        scale_shift: u32,
        quality: u8,
    ) -> Result<Self, DctError> {
        let qtables = QuantTables::from_quality(quality)?;
        Self::new(width, height, scale_shift, qtables)
    }

    #[inline]
    pub const fn scale(&self) -> u64 {
        1u64 << self.scale_shift
    }

    /// Shared padded weighted remainder plane count `L = ceil(log2(K * max_f Q_f))`.
    pub fn rem_planes(&self) -> Result<usize, DctError> {
        self.qtables.validate()?;
        let max_mod = self
            .scale()
            .checked_mul(u64::from(self.qtables.max_entry()))
            .ok_or(DctError::Descriptor("modulus overflow"))?;
        let l = plane_count(max_mod)?;
        if l == 0 {
            return Err(DctError::Descriptor("DCT relation requires K * max(Q_f) >= 2"));
        }
        Ok(l)
    }

    /// Canonical little-endian wire encoding of every descriptor field.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(DCT_DESC_DOMAIN);
        out.extend_from_slice(&(self.width as u64).to_le_bytes());
        out.extend_from_slice(&(self.height as u64).to_le_bytes());
        out.extend_from_slice(&self.scale_shift.to_le_bytes());
        for &v in &self.qtables.luma {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.qtables.chroma {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Compiled public operator for the Kronecker-structured uplink DCT relation.
#[derive(Clone, Debug)]
pub struct DctOp {
    pub desc: DctDesc,
    pub mcu_op: McuOperator,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    pub num_mcus: usize,
    pub num_blocks: usize,
    pub ell_mcu: usize,
    pub l_rem: usize,
    /// 11 planes of output divisor weights: `out_freq_weights[l][ch][f] = K * Q_{ch,f} * 2^l`.
    pub out_freq_weights: Vec<[[u64; 64]; 2]>,
    /// `l_rem` planes of weighted remainder bit-plane weights: `rem_freq_weights[j][ch][f]`.
    pub rem_freq_weights: Vec<[[u64; 64]; 2]>,
    /// Shifted public constant offset `S_tilde[ch][f] = S_{ch,f} + 1024 * K * Q_{ch,f}`
    /// in `K * Q_f * (c + 1024) + rem - S_tilde = (M_mcu * w)_f`.
    pub s_tilde: [[i64; 64]; 2],
    pub encoding: Vec<u8>,
}

/// In-place `32 x 32` bit-matrix transpose on `u32` words: after the call, bit `f` of `a[j]`
/// equals bit `j` of the input `a[f]` for all `f, j in 0..32`.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn transpose_bit_matrix_32x32(a: &mut [u32; 32]) {
    const MASKS: [u32; 5] = [
        0x5555_5555,
        0x3333_3333,
        0x0F0F_0F0F,
        0x00FF_00FF,
        0x0000_FFFF,
    ];
    for (s, &mask) in MASKS.iter().enumerate() {
        let d = 1usize << s;
        let mut base = 0usize;
        while base < 32 {
            for i in 0..d {
                let r0 = a[base + i];
                let r1 = a[base + d + i];
                let t = ((r0 >> d) ^ r1) & mask;
                a[base + i] = r0 ^ (t << d);
                a[base + d + i] = r1 ^ t;
            }
            base += 2 * d;
        }
    }
}

/// Pack `words.len()` (`<= 32`) bit-planes of 64 `u32` values into `u64` words (scalar SWAR).
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
pub(crate) fn pack_u32_planes_64_scalar(vals: &[u32; 64], words: &mut [u64]) {
    let mut lo = [0u32; 32];
    let mut hi = [0u32; 32];
    lo.copy_from_slice(&vals[..32]);
    hi.copy_from_slice(&vals[32..]);
    transpose_bit_matrix_32x32(&mut lo);
    transpose_bit_matrix_32x32(&mut hi);
    for (j, w) in words.iter_mut().enumerate() {
        *w = u64::from(lo[j]) | (u64::from(hi[j]) << 32);
    }
}

/// Pack `words.len()` (`<= 32`) bit-planes of 64 `u32` values using AVX-512F `vptestmd`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn pack_u32_planes_64_avx512(vals: &[u32; 64], words: &mut [u64]) {
    use core::arch::x86_64::*;
    let p = vals.as_ptr() as *const __m512i;
    let v0 = _mm512_loadu_si512(p);
    let v1 = _mm512_loadu_si512(p.add(1));
    let v2 = _mm512_loadu_si512(p.add(2));
    let v3 = _mm512_loadu_si512(p.add(3));
    for (b, w) in words.iter_mut().enumerate() {
        let m = _mm512_set1_epi32(1i32 << b);
        let k0 = u64::from(_mm512_test_epi32_mask(v0, m));
        let k1 = u64::from(_mm512_test_epi32_mask(v1, m));
        let k2 = u64::from(_mm512_test_epi32_mask(v2, m));
        let k3 = u64::from(_mm512_test_epi32_mask(v3, m));
        *w = k0 | (k1 << 16) | (k2 << 32) | (k3 << 48);
    }
}

/// Pack `words.len()` (`<= 32`) bit-planes of 64 `u32` values using AVX2 sign-bit `vmovmskps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_u32_planes_64_avx2(vals: &[u32; 64], words: &mut [u64]) {
    use core::arch::x86_64::*;
    let p = vals.as_ptr() as *const __m256i;
    let v: [__m256i; 8] = core::array::from_fn(|i| _mm256_loadu_si256(p.add(i)));
    for (b, w) in words.iter_mut().enumerate() {
        let sh = _mm_cvtsi32_si128(31 - b as i32);
        let mut acc = 0u64;
        for (i, &x) in v.iter().enumerate() {
            let bits = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_sll_epi32(x, sh)));
            acc |= u64::from(bits as u8) << (8 * i);
        }
        *w = acc;
    }
}

/// Pack `words.len()` (`<= 32`) bit-planes of 64 `u32` values using AArch64 NEON `vtstq_u32`.
#[cfg(target_arch = "aarch64")]
unsafe fn pack_u32_planes_64_neon(vals: &[u32; 64], words: &mut [u64]) {
    use core::arch::aarch64::*;
    const W: [[u32; 4]; 8] = [
        [1 << 0, 1 << 1, 1 << 2, 1 << 3],
        [1 << 4, 1 << 5, 1 << 6, 1 << 7],
        [1 << 8, 1 << 9, 1 << 10, 1 << 11],
        [1 << 12, 1 << 13, 1 << 14, 1 << 15],
        [1 << 16, 1 << 17, 1 << 18, 1 << 19],
        [1 << 20, 1 << 21, 1 << 22, 1 << 23],
        [1 << 24, 1 << 25, 1 << 26, 1 << 27],
        [1 << 28, 1 << 29, 1 << 30, 1 << 31],
    ];
    let vp = vals.as_ptr();
    let v: [uint32x4_t; 16] = core::array::from_fn(|i| vld1q_u32(vp.add(4 * i)));
    let wv: [uint32x4_t; 8] = core::array::from_fn(|i| vld1q_u32(W[i].as_ptr()));
    for (b, dst) in words.iter_mut().enumerate() {
        let mb = vdupq_n_u32(1u32 << b);
        let mut lo = vandq_u32(vtstq_u32(v[0], mb), wv[0]);
        let mut hi = vandq_u32(vtstq_u32(v[8], mb), wv[0]);
        for i in 1..8 {
            lo = vorrq_u32(lo, vandq_u32(vtstq_u32(v[i], mb), wv[i]));
            hi = vorrq_u32(hi, vandq_u32(vtstq_u32(v[8 + i], mb), wv[i]));
        }
        *dst = u64::from(vaddvq_u32(lo)) | (u64::from(vaddvq_u32(hi)) << 32);
    }
}

/// Pack `words.len()` (`<= 32`) bit-planes of 64 `u32` values into `u64` words using the fastest
/// enabled SIMD path.
#[inline]
pub(crate) fn pack_u32_planes_64(vals: &[u32; 64], words: &mut [u64]) {
    debug_assert!(words.len() <= 32);
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512_allowed() {
        // SAFETY: `avx512_allowed()` verified AVX-512F.
        unsafe { pack_u32_planes_64_avx512(vals, words) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        unsafe { pack_u32_planes_64_avx2(vals, words) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { pack_u32_planes_64_neon(vals, words) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    pack_u32_planes_64_scalar(vals, words);
}

/// In-place `64 x 64` bit-matrix transpose: after the call, bit `f` of `a[j]` equals bit `j` of
/// the input `a[f]` for all `f, j in 0..64`.
#[inline]
fn transpose_bit_matrix_64x64(a: &mut [u64; D]) {
    const MASKS: [u64; 6] = [
        0x5555_5555_5555_5555,
        0x3333_3333_3333_3333,
        0x0F0F_0F0F_0F0F_0F0F,
        0x00FF_00FF_00FF_00FF,
        0x0000_FFFF_0000_FFFF,
        0x0000_0000_FFFF_FFFF,
    ];
    for (s, &mask) in MASKS.iter().enumerate() {
        let d = 1usize << s;
        let mut base = 0usize;
        while base < D {
            for i in 0..d {
                let r0 = a[base + i];
                let r1 = a[base + d + i];
                let t = ((r0 >> d) ^ r1) & mask;
                a[base + i] = r0 ^ (t << d);
                a[base + d + i] = r1 ^ t;
            }
            base += 2 * d;
        }
    }
}

impl DctOp {
    /// Compile and validate `desc` against `(in_commit, out_commit)` including the exact
    /// Euclidean lifting guard.
    pub fn new(
        desc: &DctDesc,
        in_commit: &RgbCommitProfile,
        out_commit: &HopCommitProfile,
    ) -> Result<Self, DctError> {
        if in_commit.width != desc.width || in_commit.height != desc.height {
            return Err(DctError::Geometry("descriptor dims do not match RGB commitment"));
        }
        Self::with_output(desc, out_commit)
    }

    /// Compile and validate `desc` against its coefficient commitment profile only (the input
    /// bytes live in another commitment, in MCU-major order).
    pub fn with_output(desc: &DctDesc, out_commit: &HopCommitProfile) -> Result<Self, DctError> {
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(desc.width, desc.height)?;
        if out_commit.width != desc.width || out_commit.height != desc.height {
            return Err(DctError::Geometry("descriptor dims do not match coefficient commitment"));
        }
        desc.qtables.validate()?;
        let mcu_op = McuOperator::new(desc.scale_shift)?;
        let k_scale = mcu_op.scale();
        let l_rem = desc.rem_planes()?;

        let mut out_freq_weights = vec![[[0u64; 64]; 2]; HOP_COEFF_PLANES];
        let mut rem_freq_weights = vec![[[0u64; 64]; 2]; l_rem];
        let mut s_tilde = [[0i64; 64]; 2];

        for ch in 0..2 {
            let blk_rep = if ch == 0 { 0usize } else { 4usize };
            let qtab = if ch == 0 { &desc.qtables.luma } else { &desc.qtables.chroma };
            for f in 0..64 {
                let d_f = k_scale * u64::from(qtab[f]);
                for (l, plane_w) in out_freq_weights.iter_mut().enumerate() {
                    plane_w[ch][f] = d_f << l;
                }
                let wp = weighted_planes_padded(k_scale, u64::from(qtab[f]), l_rem)?;
                for (j, &w) in wp.iter().enumerate() {
                    rem_freq_weights[j][ch][f] = w;
                }
                let s_f = mcu_op.offset(blk_rep, f, qtab[f]);
                s_tilde[ch][f] = s_f + i64::from(COEFF_OFFSET) * (d_f as i64);
            }
        }

        // Exact lifting guard: ensure |K Q_f s + rem - S_tilde| + |M_mcu w| < q / 2.
        let max_d = i128::from(k_scale) * i128::from(desc.qtables.max_entry());
        let max_s_tilde = s_tilde
            .iter()
            .flat_map(|r| r.iter())
            .map(|&v| i128::from(v).abs())
            .max()
            .unwrap_or(0);
        let max_mw = i128::from(mcu_op.max_row_l1()) * 255;
        if max_d * 2048 + max_s_tilde + max_mw >= (P as i128) / 2 {
            return Err(DctError::Descriptor("exact Euclidean lifting bound exceeded"));
        }

        let num_mcus = mcu_cols * mcu_rows;
        let num_blocks = num_mcus * MCU_BLOCKS;
        let ell_mcu = num_mcus.next_power_of_two().trailing_zeros() as usize;

        Ok(Self {
            desc: desc.clone(),
            mcu_op,
            mcu_cols,
            mcu_rows,
            num_mcus,
            num_blocks,
            ell_mcu,
            l_rem,
            out_freq_weights,
            rem_freq_weights,
            s_tilde,
            encoding: desc.encode(),
        })
    }

    /// Exact worst-case quantized coefficient magnitude over all `w in [0, 255]^{768}` for the
    /// configured quantization tables.
    pub fn max_abs_coeff_worst_case(&self) -> i64 {
        let mut best = 0i64;
        let k_scale = self.mcu_op.scale();
        for row in 0..MCU_COEFFS {
            let (lo, hi) = self.mcu_op.row_bounds(row);
            let q_val = self.desc.qtables.for_mcu_coeff(row);
            let s = self.mcu_op.offset(row / 64, row % 64, q_val);
            let step = (k_scale * u64::from(q_val)) as i64;
            let q_lo = (lo + s).div_euclid(step);
            let q_hi = (hi + s).div_euclid(step);
            best = best.max(q_lo.abs()).max(q_hi.abs());
        }
        best
    }

    /// Run `zkd-jpeg-core` `McuOperator::encode_coeffs_with_remainders` and check 11-bit range.
    pub fn encode_with_remainders(
        &self,
        rgb: &[u8],
    ) -> Result<(Coeffs, Vec<[u64; 64]>), DctError> {
        let enc = self.mcu_op.encode_coeffs_with_remainders(
            rgb,
            self.desc.width,
            self.desc.height,
            &self.desc.qtables,
        )?;
        for (blk_idx, blk) in enc.coeffs.blocks.iter().enumerate() {
            for (f, &c) in blk.iter().enumerate() {
                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                    return Err(DctError::Hop2(Hop2Error::CoeffOutOfRange {
                        index: blk_idx * D + f,
                        value: c,
                    }));
                }
            }
        }
        Ok((enc.coeffs, enc.remainders))
    }

    /// The coefficients of an MCU-major input (`768` bytes per MCU, MCUs in raster order) and
    /// the `l_rem` bit-packed weighted remainder planes, in parallel over MCUs; the per-coefficient
    /// remainders are decomposed as they are produced (no remainder table).
    pub fn encode_mcu_major_packed_par(
        &self,
        w: &[u8],
        threads: usize,
    ) -> Result<(Coeffs, Vec<Vec<u64>>), DctError> {
        if w.len() < self.num_mcus * MCU_INPUT_LEN {
            return Err(DctError::Geometry("input shorter than the MCUs"));
        }
        const PER: usize = 256;
        let (l_rem, k_scale) = (self.l_rem, self.mcu_op.scale());
        let run = PER * MCU_BLOCKS;
        if l_rem > 64 {
            return Err(DctError::Descriptor("remainder plane count exceeds u64 width"));
        }
        #[derive(Clone, Copy)]
        struct FreqRemSpec {
            bound: u64,
            low_cap: u64,
            top_weight: u64,
        }
        let mut rem_spec = [[FreqRemSpec { bound: 0, low_cap: 0, top_weight: 0 }; D]; 2];
        for (ch, qt) in [&self.desc.qtables.luma, &self.desc.qtables.chroma].into_iter().enumerate() {
            for f in 0..D {
                let q_f = u64::from(qt[f]);
                let bound = k_scale
                    .checked_mul(q_f)
                    .filter(|&m| m > 0)
                    .ok_or(JpegCoreError::InvalidModulus { k_scale, q_val: q_f })?;
                let l_f = plane_count(bound)?;
                if l_rem < l_f {
                    return Err(JpegCoreError::InsufficientPlanes {
                        required: l_f,
                        provided: l_rem,
                    }
                    .into());
                }
                let low_cap = if l_f == 0 { 0 } else { 1u64 << (l_f - 1) };
                rem_spec[ch][f] = FreqRemSpec {
                    bound,
                    low_cap,
                    top_weight: bound - low_cap,
                };
            }
        }

        // SAFETY: `[i16; D]` and `u64` are valid at the all-zero bit pattern; OS zero pages are
        // faulted in concurrently by the workers writing disjoint MCU runs.
        let mut blocks: Vec<[i16; D]> = unsafe { crate::pool::zeroed_vec(self.num_blocks) };
        let mut planes: Vec<Vec<u64>> =
            (0..l_rem).map(|_| unsafe { crate::pool::zeroed_vec(self.num_blocks) }).collect();
        let mut items: Vec<(usize, &mut [[i16; D]], Vec<&mut [u64]>)> =
            blocks.chunks_mut(run).enumerate().map(|(i, b)| (i, b, Vec::with_capacity(l_rem))).collect();
        for pl in &mut planes {
            for (item, sl) in items.iter_mut().zip(pl.chunks_mut(run)) {
                item.2.push(sl);
            }
        }
        let rem_spec_ref = &rem_spec;
        let results = crate::pool::par_map_items(threads, items, |_, (i, blk_out, mut pl_out)| {
            for (k, m) in (i * PER..(i * PER + PER).min(self.num_mcus)).enumerate() {
                let mcu: &[u8; MCU_INPUT_LEN] =
                    w[MCU_INPUT_LEN * m..MCU_INPUT_LEN * (m + 1)].try_into().expect("MCU slice");
                let (q, r) = self.mcu_op.encode_mcu(mcu, &self.desc.qtables)?;
                for (b, q_blk) in q.iter().enumerate() {
                    for (f, &c) in q_blk.iter().enumerate() {
                        if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                            return Err(DctError::Hop2(Hop2Error::CoeffOutOfRange {
                                index: (m * MCU_BLOCKS + b) * D + f,
                                value: c,
                            }));
                        }
                    }
                }
                blk_out[k * MCU_BLOCKS..(k + 1) * MCU_BLOCKS].copy_from_slice(&q);
                if l_rem <= 32 {
                    let mut vals = [0u32; D];
                    let mut words = [0u64; 32];
                    for (b, r_blk) in r.iter().enumerate() {
                        let specs = &rem_spec_ref[usize::from(b >= 4)];
                        for f in 0..D {
                            let rem = r_blk[f];
                            let sp = specs[f];
                            if rem >= sp.bound {
                                return Err(JpegCoreError::RemainderOutOfRange {
                                    rem,
                                    bound: sp.bound,
                                }
                                .into());
                            }
                            vals[f] = if sp.low_cap == 0 {
                                0
                            } else if rem < sp.low_cap {
                                rem as u32
                            } else {
                                ((rem - sp.top_weight) | sp.low_cap) as u32
                            };
                        }
                        pack_u32_planes_64(&vals, &mut words[..l_rem]);
                        let slot = k * MCU_BLOCKS + b;
                        for (j, pl) in pl_out.iter_mut().enumerate() {
                            pl[slot] = words[j];
                        }
                    }
                } else {
                    for (b, r_blk) in r.iter().enumerate() {
                        let specs = &rem_spec_ref[usize::from(b >= 4)];
                        let mut mat = [0u64; D];
                        for f in 0..D {
                            let rem = r_blk[f];
                            let sp = specs[f];
                            if rem >= sp.bound {
                                return Err(JpegCoreError::RemainderOutOfRange {
                                    rem,
                                    bound: sp.bound,
                                }
                                .into());
                            }
                            mat[f] = if sp.low_cap == 0 {
                                0
                            } else if rem < sp.low_cap {
                                rem
                            } else {
                                (rem - sp.top_weight) | sp.low_cap
                            };
                        }
                        transpose_bit_matrix_64x64(&mut mat);
                        let slot = k * MCU_BLOCKS + b;
                        for (j, pl) in pl_out.iter_mut().enumerate() {
                            pl[slot] = mat[j];
                        }
                    }
                }
            }
            Ok::<_, DctError>(())
        });
        for r in results {
            r?;
        }
        let coeffs = Coeffs {
            width: self.desc.width,
            height: self.desc.height,
            mcu_cols: self.mcu_cols,
            mcu_rows: self.mcu_rows,
            blocks,
        };
        Ok((coeffs, planes))
    }

    /// Decompose per-coefficient Euclidean remainders into `l_rem` bit-packed `u64` planes and
    /// column-major `col_masks` for `u_rem`.
    pub fn pack_remainders(
        &self,
        remainders: &[[u64; 64]],
        m_rem: usize,
        r_plane_rem: usize,
        threads: usize,
    ) -> Result<(Vec<Vec<u64>>, Vec<u64>), DctError> {
        if remainders.len() != self.num_blocks {
            return Err(DctError::Geometry("remainder block count mismatch"));
        }
        let k_scale = self.mcu_op.scale();
        let l_rem = self.l_rem;
        // Block-major words in parallel, then one plane per task.
        // SAFETY: `u64` is valid at the all-zero bit pattern.
        let mut words: Vec<u64> = unsafe { crate::pool::zeroed_vec(self.num_blocks * l_rem) };
        const PER: usize = 1 << 10;
        let errs = std::sync::atomic::AtomicBool::new(false);
        crate::pool::par_chunks_mut(threads, &mut words, PER * l_rem, |ci, out| {
            for (k, wb) in out.chunks_mut(l_rem).enumerate() {
                let blk_idx = ci * PER + k;
                let qt = self.desc.qtables.for_block(blk_idx % MCU_BLOCKS);
                for f in 0..64 {
                    match decompose_remainder(remainders[blk_idx][f], k_scale, u64::from(qt[f]), l_rem) {
                        Ok(bits) => {
                            for (j, &b) in bits.iter().enumerate() {
                                wb[j] |= u64::from(b) << f;
                            }
                        }
                        Err(_) => errs.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                }
            }
        });
        if errs.into_inner() {
            return Err(DctError::Descriptor("remainder outside its interval"));
        }
        let packed: Vec<Vec<u64>> = crate::pool::par_map(threads, l_rem, |j| {
            words.iter().skip(j).step_by(l_rem).copied().collect()
        });
        let col_masks = build_col_masks_from_packed_planes(&packed, m_rem, r_plane_rem, threads);
        Ok((packed, col_masks))
    }

    /// Compute the per-MCU transposed operator vector `v_mcu = M_mcu^T * eq(rho_blk) in F_{q^4}^{768}`
    /// once per proof/verification.
    ///
    /// Exploits Y quadrant sharing and 2x2 Cb/Cr cell equality (`3 * 64 * 192` base-field
    /// multiplications, bit-identical to the dense `384 x 768` transpose).
    pub fn compute_v_mcu(&self, rho_blk: &[Fq4]) -> [Fq4; MCU_INPUT_LEN] {
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        let eq_freq = eq_table_ext(&rho_blk[..6]);
        let eq_b = eq_table_ext(&rho_blk[6..MCU_BLK_VARS]);

        let mut v_y = [Fq4::ZERO; 192];
        let mut v_cb = [Fq4::ZERO; 192];
        let mut v_cr = [Fq4::ZERO; 192];

        for freq in 0..64 {
            let ef = eq_freq[freq];
            for r in 0..8 {
                for c in 0..8 {
                    let local = (r * 8 + c) * 3;
                    let col_y = (r * 16 + c) * 3;
                    let col_c = ((2 * r) * 16 + (2 * c)) * 3;
                    for ch in 0..3 {
                        let ey = self.mcu_op.entry(freq, col_y + ch);
                        if ey != 0 {
                            v_y[local + ch] = v_y[local + ch].add(ef.mul_f(i64_to_f(i64::from(ey))));
                        }
                        let ecb = self.mcu_op.entry(256 + freq, col_c + ch);
                        if ecb != 0 {
                            v_cb[local + ch] =
                                v_cb[local + ch].add(ef.mul_f(i64_to_f(i64::from(ecb))));
                        }
                        let ecr = self.mcu_op.entry(320 + freq, col_c + ch);
                        if ecr != 0 {
                            v_cr[local + ch] =
                                v_cr[local + ch].add(ef.mul_f(i64_to_f(i64::from(ecr))));
                        }
                    }
                }
            }
        }

        let eb4 = eq_b[4];
        let eb5 = eq_b[5];
        let mut v_mcu = [Fq4::ZERO; MCU_INPUT_LEN];
        for py in 0..16 {
            let by = py / 8;
            let ry = py % 8;
            let rc = py / 2;
            for px in 0..16 {
                let bx = px / 8;
                let b_y = by * 2 + bx;
                let cy = px % 8;
                let cc = px / 2;
                let eb_y = eq_b[b_y];
                let y_loc = (ry * 8 + cy) * 3;
                let c_loc = (rc * 8 + cc) * 3;
                let dst = (py * 16 + px) * 3;
                for ch in 0..3 {
                    v_mcu[dst + ch] = eb_y
                        .mul(v_y[y_loc + ch])
                        .add(eb4.mul(v_cb[c_loc + ch]))
                        .add(eb5.mul(v_cr[c_loc + ch]));
                }
            }
        }
        v_mcu
    }

    /// Build the per-block Kronecker weights `block_weights[6 * m + b] = eq(rho_mcu, m) * eq(rho_b, b)`
    /// for native `6-Bin` `SC2_out` and `SC2_rem`.
    pub fn build_block_weights(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4]) -> Vec<Fq4> {
        self.build_block_weights_par(rho_mcu, rho_blk, 1)
    }

    /// Parallel form of [`Self::build_block_weights`].
    pub fn build_block_weights_par(
        &self,
        rho_mcu: &[Fq4],
        rho_blk: &[Fq4],
        threads: usize,
    ) -> Vec<Fq4> {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        let threads = threads.max(1);
        let eq_mcu = eq_table_prefix_par(rho_mcu, self.num_mcus, threads);
        let eq_b = eq_table_ext(&rho_blk[6..MCU_BLK_VARS]);
        let mut out = crate::pool::alloc_uninit_vec::<Fq4>(self.num_blocks);
        if self.num_mcus > 0 {
            let mcu_chunk = crate::pool::split_len(self.num_mcus, threads).max(64);
            crate::pool::par_chunks_mut(threads, &mut out, mcu_chunk * MCU_BLOCKS, |ci, dst| {
                const TILE: usize = 64;
                let m_base = ci * mcu_chunk;
                let n_m = dst.len() / MCU_BLOCKS;
                let mut tmp = [[Fq4::ZERO; TILE]; MCU_BLOCKS];
                let mut off = 0usize;
                while off < n_m {
                    let cnt = (n_m - off).min(TILE);
                    let em = &eq_mcu[m_base + off..m_base + off + cnt];
                    for b in 0..MCU_BLOCKS {
                        crate::develop::develop_sc1::sc1_scale_slice(
                            em,
                            &mut tmp[b][..cnt],
                            eq_b[b],
                        );
                    }
                    for k in 0..cnt {
                        let base = (off + k) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            dst[base + b].write(tmp[b][k]);
                        }
                    }
                    off += cnt;
                }
            });
        }
        // SAFETY: `par_chunks_mut` wrote every element of `0..self.num_blocks`.
        unsafe { crate::pool::assume_init_vec(out) }
    }

    /// Build the Kronecker-factored `SC1` weight table `q[rgb_idx(m, p)] = eq(rho_mcu, m) * v_mcu[p]`
    /// of length `2^ell_v` over the committed RGB byte vector.
    pub fn build_q_table(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4], ell_v: usize) -> Vec<Fq4> {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        let n = 1usize << ell_v;
        assert!(self.desc.width * self.desc.height * 3 <= n);
        let v_mcu = self.compute_v_mcu(rho_blk);
        let eq_mcu = eq_table_ext(rho_mcu);
        let width = self.desc.width;
        let mut q = vec![Fq4::ZERO; n];
        for mr in 0..self.mcu_rows {
            let y0 = mr * 16;
            for mc in 0..self.mcu_cols {
                let em = eq_mcu[mr * self.mcu_cols + mc];
                let x0 = mc * 16;
                for py in 0..16 {
                    let row_base = ((y0 + py) * width + x0) * 3;
                    let v_row = &v_mcu[py * 48..(py + 1) * 48];
                    let dst = &mut q[row_base..row_base + 48];
                    for k in 0..48 {
                        dst[k] = em.mul(v_row[k]);
                    }
                }
            }
        }
        q
    }

    /// Verifier evaluation of `q_dct~(sigma_w)` using the once-computed `v_mcu` vector and
    /// three-table factored `eq(sigma_w)`.
    ///
    /// Every MCU pixel row is 48 consecutive committed bytes starting at a multiple of 16, so it
    /// meets at most two 64-byte ring words and its inner products with `eq(sigma_w[..6], .)`
    /// depend only on the row `py` and the start phase (4 values): they are tabulated once
    /// (`4 x 768` products), leaving about three products per MCU row.
    pub fn eval_q_at(
        &self,
        rho_mcu: &[Fq4],
        rho_blk: &[Fq4],
        sigma_w: &[Fq4],
        m_w: usize,
    ) -> Fq4 {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        let ell_m = m_w.trailing_zeros() as usize;
        assert!(sigma_w.len() >= 6 + ell_m);
        let width = self.desc.width;
        assert!(width.is_multiple_of(16));

        let v_mcu = self.compute_v_mcu(rho_blk);
        let eq_mcu = eq_table_ext(rho_mcu);
        let eq_s0 = eq_table_ext(&sigma_w[..6]);
        let eq_s1 = eq_table_ext(&sigma_w[6..6 + ell_m]);
        let eq_s2 = eq_table_ext(&sigma_w[6 + ell_m..]);
        let col_mask = m_w - 1;
        // seg[py][phase] = (part in the first word, part in the next word) for a row of 48 bytes
        // starting at byte offset `16 * phase` of a word.
        let mut seg = [[(Fq4::ZERO, Fq4::ZERO); 4]; 16];
        for (py, row) in seg.iter_mut().enumerate() {
            let v_row = &v_mcu[py * 48..(py + 1) * 48];
            for (ph, cell) in row.iter_mut().enumerate() {
                for (k, &v) in v_row.iter().enumerate() {
                    let pos = 16 * ph + k;
                    let t = v.mul(eq_s0[pos & 63]);
                    if pos < 64 {
                        cell.0 = cell.0.add(t);
                    } else {
                        cell.1 = cell.1.add(t);
                    }
                }
            }
        }
        let g = |word: usize| eq_s2[word >> ell_m].mul(eq_s1[word & col_mask]);
        let mut total = Fq4::ZERO;
        for mr in 0..self.mcu_rows {
            let y0 = mr * 16;
            for mc in 0..self.mcu_cols {
                let x0 = mc * 16;
                let mut mcu_dot = Fq4::ZERO;
                for (py, row) in seg.iter().enumerate() {
                    let base = ((y0 + py) * width + x0) * 3;
                    let word = base >> 6;
                    let ph = (base & 63) >> 4;
                    let (s0, s1) = row[ph];
                    mcu_dot = mcu_dot.add(g(word).mul(s0));
                    if ph >= 2 {
                        mcu_dot = mcu_dot.add(g(word + 1).mul(s1));
                    }
                }
                total = total.add(eq_mcu[mr * self.mcu_cols + mc].mul(mcu_dot));
            }
        }
        total
    }

    /// Linear-time form of [`Self::eval_q_at`] (reference for tests).
    #[cfg(test)]
    pub(crate) fn eval_q_at_linear(
        &self,
        rho_mcu: &[Fq4],
        rho_blk: &[Fq4],
        sigma_w: &[Fq4],
        m_w: usize,
    ) -> Fq4 {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        let ell_m = m_w.trailing_zeros() as usize;
        assert!(sigma_w.len() >= 6 + ell_m);

        let v_mcu = self.compute_v_mcu(rho_blk);
        let eq_mcu = eq_table_ext(rho_mcu);
        let eq_s0 = eq_table_ext(&sigma_w[..6]);
        let eq_s1 = eq_table_ext(&sigma_w[6..6 + ell_m]);
        let eq_s2 = eq_table_ext(&sigma_w[6 + ell_m..]);
        let col_mask = m_w - 1;
        let width = self.desc.width;

        let mut total = Fq4::ZERO;
        for mr in 0..self.mcu_rows {
            let y0 = mr * 16;
            for mc in 0..self.mcu_cols {
                let x0 = mc * 16;
                let mut mcu_dot = Fq4::ZERO;
                for py in 0..16 {
                    let row_base = ((y0 + py) * width + x0) * 3;
                    let v_row = &v_mcu[py * 48..(py + 1) * 48];
                    let mut cur_word = usize::MAX;
                    let mut hi_eq = Fq4::ZERO;
                    let mut seg_acc = Fq4::ZERO;
                    for k in 0..48 {
                        let idx = row_base + k;
                        let word = idx >> 6;
                        if word != cur_word {
                            if cur_word != usize::MAX {
                                mcu_dot = mcu_dot.add(hi_eq.mul(seg_acc));
                            }
                            cur_word = word;
                            hi_eq = eq_s2[word >> ell_m].mul(eq_s1[word & col_mask]);
                            seg_acc = Fq4::ZERO;
                        }
                        seg_acc = seg_acc.add(v_row[k].mul(eq_s0[idx & 63]));
                    }
                    if cur_word != usize::MAX {
                        mcu_dot = mcu_dot.add(hi_eq.mul(seg_acc));
                    }
                }
                total = total.add(eq_mcu[mr * self.mcu_cols + mc].mul(mcu_dot));
            }
        }
        total
    }

    /// `beta_r = sum_k v_mcu[64 r + k] eq(sigma[..6], k)` for the 12 ring words of one MCU.
    fn mcu_word_weights(&self, rho_blk: &[Fq4], sigma: &[Fq4]) -> [Fq4; MCU_WORDS] {
        let v_mcu = self.compute_v_mcu(rho_blk);
        let eq_s0 = eq_table_ext(&sigma[..6]);
        let mut beta = [Fq4::ZERO; MCU_WORDS];
        for (r, b) in beta.iter_mut().enumerate() {
            for k in 0..D {
                *b = b.add(v_mcu[D * r + k].mul(eq_s0[k]));
            }
        }
        beta
    }

    /// `q~(sigma)` for the MCU-major input layout: byte `768 m + p` of the input is pixel byte
    /// `p` of MCU `m` (pixel rows of 16 pixels, channels interleaved), so the weight vector is
    /// `q[768 m + p] = eq(rho_mcu, m) v_mcu[p]`.
    ///
    /// An MCU is `12` ring words, so with `beta_r` the contraction of word `r` of `v_mcu` with
    /// `eq(sigma[..6], .)`, `q~(sigma) = sum_{m < N_mcu} sum_r eq(rho_mcu, m) beta_r
    /// eq(sigma[6..], 12 m + r)`: one pass of the division-by-12 transducer over the word bits
    /// (`O(log N)` products, no table).
    pub fn eval_q_at_mcu_major(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4], sigma: &[Fq4]) -> Fq4 {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        assert!(sigma.len() >= 6 && self.num_mcus * MCU_INPUT_LEN <= (1usize << sigma.len()));
        let beta = self.mcu_word_weights(rho_blk, sigma);
        let qw = crate::mle_fst::eq_quotient_weights(rho_mcu);
        let v = crate::mle_fst::div_rem_weights(&sigma[6..], MCU_WORDS, &qw, self.num_mcus);
        beta.iter().zip(&v).fold(Fq4::ZERO, |acc, (&b, &w)| acc.add(b.mul(w)))
    }

    /// The MCU-major weight table `q[768 m + p] = eq(rho_mcu, m) v_mcu[p]` of length `2^ell`
    /// (reference for tests).
    #[cfg(test)]
    pub(crate) fn build_q_table_mcu_major(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4], ell: usize) -> Vec<Fq4> {
        let v_mcu = self.compute_v_mcu(rho_blk);
        let eq_mcu = eq_table_ext(rho_mcu);
        let mut q = vec![Fq4::ZERO; 1usize << ell];
        for m in 0..self.num_mcus {
            for p in 0..MCU_INPUT_LEN {
                q[MCU_INPUT_LEN * m + p] = eq_mcu[m].mul(v_mcu[p]);
            }
        }
        q
    }

    /// Factored verifier evaluation of the shifted public offset `S_tilde` at `(rho_mcu, rho_blk)`.
    pub fn eval_offset(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4]) -> Fq4 {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        let sum_mcu = crate::mle_fst::prefix_sum(rho_mcu, self.num_mcus);
        self.eval_offset_with(sum_mcu, rho_blk)
    }

    /// Linear-time form of [`Self::eval_offset`] (reference for tests).
    #[cfg(test)]
    pub(crate) fn eval_offset_linear(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4]) -> Fq4 {
        let eq_mcu = eq_table_ext(rho_mcu);
        let mut sum_mcu = Fq4::ZERO;
        for m in 0..self.num_mcus {
            sum_mcu = sum_mcu.add(eq_mcu[m]);
        }
        self.eval_offset_with(sum_mcu, rho_blk)
    }

    fn eval_offset_with(&self, sum_mcu: Fq4, rho_blk: &[Fq4]) -> Fq4 {
        let eq_freq = eq_table_ext(&rho_blk[..6]);
        let eq_b = eq_table_ext(&rho_blk[6..MCU_BLK_VARS]);
        let sum_luma_b = eq_b[0].add(eq_b[1]).add(eq_b[2]).add(eq_b[3]);
        let sum_chroma_b = eq_b[4].add(eq_b[5]);
        let mut s_luma = Fq4::ZERO;
        let mut s_chroma = Fq4::ZERO;
        for f in 0..64 {
            s_luma = s_luma.add(eq_freq[f].mul_f(i64_to_f(self.s_tilde[0][f])));
            s_chroma = s_chroma.add(eq_freq[f].mul_f(i64_to_f(self.s_tilde[1][f])));
        }
        sum_mcu.mul(sum_luma_b.mul(s_luma).add(sum_chroma_b.mul(s_chroma)))
    }

    /// Block class sums `(S_luma, S_chroma)` of the Kronecker block weights
    /// `eq(rho_mcu, m) eq(rho_blk[6..], b)` of blocks `6 m + b` against `eq(sigma[6..], .)`.
    ///
    /// The division-by-6 transducer of [`crate::mle_fst::div_rem_weights`] maps every block
    /// index of `sigma[6..]` to `(m, b)` and multiplies `eq(rho_mcu, m)` bit by bit, so no
    /// per-block table is built.
    pub fn block_class_sums(&self, rho_mcu: &[Fq4], rho_blk: &[Fq4], sigma: &[Fq4]) -> (Fq4, Fq4) {
        assert_eq!(rho_mcu.len(), self.ell_mcu);
        assert_eq!(rho_blk.len(), MCU_BLK_VARS);
        assert!(sigma.len() >= 6 && self.num_blocks * 64 <= (1usize << sigma.len()));
        let qw = crate::mle_fst::eq_quotient_weights(rho_mcu);
        let v = crate::mle_fst::div_rem_weights(&sigma[6..], MCU_BLOCKS, &qw, self.num_mcus);
        let eq_b = eq_table_ext(&rho_blk[6..MCU_BLK_VARS]);
        let luma = (0..4).fold(Fq4::ZERO, |a, b| a.add(eq_b[b].mul(v[b])));
        let chroma = eq_b[4].mul(v[4]).add(eq_b[5].mul(v[5]));
        (luma, chroma)
    }

    /// [`Self::weighted_nu_quad_coeffs`] for the Kronecker block weights, from
    /// [`Self::block_class_sums`] in place of a per-block weight table.
    pub fn kron_nu_quad_coeffs(
        &self,
        freq_weights: &[[[u64; 64]; 2]],
        rho_mcu: &[Fq4],
        rho_blk: &[Fq4],
        tau_w: &[Fq4],
        sigma: &[Fq4],
        gamma: Fq4,
        beta_bit: Fq4,
    ) -> (Vec<Fq4>, Vec<Fq4>) {
        let (luma, chroma) = self.block_class_sums(rho_mcu, rho_blk, sigma);
        let v_evals = eval_class_freq_weights_at(freq_weights, &rho_blk[..6], sigma, luma, chroma);
        nu_quad_from_evals(&v_evals, tau_w, sigma, gamma, beta_bit)
    }

    /// Quadratic and linear Schnorr coefficients `(A_l, B_l)` for block-weighted `SC2`.
    pub fn weighted_nu_quad_coeffs(
        num_blocks: usize,
        freq_weights: &[[[u64; 64]; 2]],
        rho_lo: &[Fq4],
        block_weights: &[Fq4],
        tau_w: &[Fq4],
        sigma: &[Fq4],
        gamma: Fq4,
        beta_bit: Fq4,
    ) -> (Vec<Fq4>, Vec<Fq4>) {
        let v_evals =
            eval_block_freq_weights_at(num_blocks, freq_weights, rho_lo, block_weights, sigma);
        nu_quad_from_evals(&v_evals, tau_w, sigma, gamma, beta_bit)
    }

    pub fn absorb(&self, tr: &mut Transcript) {
        tr.absorb_bytes(b"dct_desc", &self.encoding);
        tr.absorb_u64(b"dct_w", self.desc.width as u64);
        tr.absorb_u64(b"dct_h", self.desc.height as u64);
        tr.absorb_u64(b"dct_k", u64::from(self.desc.scale_shift));
        tr.absorb_u64(b"dct_l_rem", self.l_rem as u64);
    }
}

/// First `len` entries of `eq_table_ext(rho)`, computed in parallel via a mid-bit split.
fn eq_table_prefix_par(rho: &[Fq4], len: usize, threads: usize) -> Vec<Fq4> {
    assert!(len <= (1usize << rho.len()), "prefix exceeds hypercube size");
    if len == 0 {
        return Vec::new();
    }
    let threads = threads.max(1);
    if rho.len() <= 10 || threads <= 1 {
        let mut t = eq_table_ext(rho);
        t.truncate(len);
        return t;
    }
    let lo_bits = rho.len() / 2;
    let lo_len = 1usize << lo_bits;
    let eq_lo = eq_table_ext(&rho[..lo_bits]);
    let eq_hi = eq_table_ext(&rho[lo_bits..]);
    // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
    let mut out: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(len) };
    crate::pool::par_chunks_mut(threads, &mut out, lo_len, |hi, dst| {
        crate::develop::develop_sc1::sc1_scale_slice(&eq_lo[..dst.len()], dst, eq_hi[hi]);
    });
    out
}

/// Scalar delayed-reduction `H[p] = sum_m eq_mcu[m] * bytes[768 * m + p]` (`p in 0..768`).
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
fn accum_mcu_bytes_scalar(eq_mcu: &[Fq4], bytes: &[u8]) -> Vec<Fq4> {
    use crate::fext::Fq4Acc;
    assert!(bytes.len() >= eq_mcu.len() * MCU_INPUT_LEN);
    let mut acc = vec![Fq4Acc::ZERO; MCU_INPUT_LEN];
    for (m, &e) in eq_mcu.iter().enumerate() {
        let blk = &bytes[MCU_INPUT_LEN * m..MCU_INPUT_LEN * (m + 1)];
        for (a, &b) in acc.iter_mut().zip(blk) {
            if b != 0 {
                a.mac_u8(e, b);
            }
        }
    }
    acc.into_iter().map(Fq4Acc::reduce).collect()
}

/// AVX-512IFMA `H[p] = sum_m eq_mcu[m] * bytes[768 * m + p]`, processing 24 byte positions per
/// outer tile across blocks of 256 MCUs (`256 * 255 * 2^32 < 2^48 < 2^52`, zero 52-bit overflow).
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn accum_mcu_bytes_ifma(eq_mcu: &[Fq4], bytes: &[u8]) -> Vec<Fq4> {
    use core::arch::x86_64::*;
    const { assert!(MCU_INPUT_LEN.is_multiple_of(24)) };
    const M_BLK: usize = 256;
    assert!(bytes.len() >= eq_mcu.len() * MCU_INPUT_LEN);
    let mut out = vec![Fq4::ZERO; MCU_INPUT_LEN];
    let z = _mm512_setzero_si512();
    let mut m0 = 0usize;
    while m0 < eq_mcu.len() {
        let m1 = (m0 + M_BLK).min(eq_mcu.len());
        let mut p = 0usize;
        while p < MCU_INPUT_LEN {
            let mut a0 = [z; 8];
            let mut a1 = [z; 8];
            let mut a2 = [z; 8];
            for m in m0..m1 {
                let bp = bytes.as_ptr().add(MCU_INPUT_LEN * m + p);
                let vb0 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(bp as *const __m128i));
                let vb1 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(bp.add(8) as *const __m128i));
                let vb2 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(bp.add(16) as *const __m128i));
                let ep = eq_mcu.as_ptr().add(m) as *const u32;
                for k in 0..8 {
                    let ek = _mm512_set1_epi64(u64::from(*ep.add(k)) as i64);
                    a0[k] = _mm512_madd52lo_epu64(a0[k], vb0, ek);
                    a1[k] = _mm512_madd52lo_epu64(a1[k], vb1, ek);
                    a2[k] = _mm512_madd52lo_epu64(a2[k], vb2, ek);
                }
            }
            for (grp, acc) in [a0, a1, a2].iter().enumerate() {
                let mut store = [[0u64; 8]; 8];
                for k in 0..8 {
                    _mm512_storeu_si512(store[k].as_mut_ptr() as *mut __m512i, acc[k]);
                }
                let base = p + grp * 8;
                for lane in 0..8 {
                    let c: [F; 4] = core::array::from_fn(|j| {
                        let lo = store[2 * j][lane] as u128;
                        let hi = store[2 * j + 1][lane] as u128;
                        F(crate::field::reduce128_pub(lo + (hi << 32)))
                    });
                    out[base + lane] =
                        out[base + lane].add(Fq4::from_base_coeffs(c[0], c[1], c[2], c[3]));
                }
            }
            p += 24;
        }
        m0 = m1;
    }
    out
}

/// AVX2 `H[p] = sum_m eq_mcu[m] * bytes[768 * m + p]`, processing 4 byte positions per outer tile
/// across blocks of 256 MCUs in 64-bit unsigned lanes (`vpmuludq` + `vpaddq`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_mcu_bytes_avx2(eq_mcu: &[Fq4], bytes: &[u8]) -> Vec<Fq4> {
    use core::arch::x86_64::*;
    const { assert!(MCU_INPUT_LEN.is_multiple_of(4)) };
    const M_BLK: usize = 256;
    assert!(bytes.len() >= eq_mcu.len() * MCU_INPUT_LEN);
    let mut out = vec![Fq4::ZERO; MCU_INPUT_LEN];
    let z = _mm256_setzero_si256();
    let mut m0 = 0usize;
    while m0 < eq_mcu.len() {
        let m1 = (m0 + M_BLK).min(eq_mcu.len());
        let mut p = 0usize;
        while p < MCU_INPUT_LEN {
            let mut a = [z; 8];
            for m in m0..m1 {
                let bp = bytes.as_ptr().add(MCU_INPUT_LEN * m + p);
                let raw = core::ptr::read_unaligned(bp as *const i32);
                let vb = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(raw));
                let ep = eq_mcu.as_ptr().add(m) as *const u32;
                for k in 0..8 {
                    let ek = _mm256_set1_epi32(*ep.add(k) as i32);
                    a[k] = _mm256_add_epi64(a[k], _mm256_mul_epu32(vb, ek));
                }
            }
            let mut store = [[0u64; 4]; 8];
            for k in 0..8 {
                _mm256_storeu_si256(store[k].as_mut_ptr() as *mut __m256i, a[k]);
            }
            for lane in 0..4 {
                let c: [F; 4] = core::array::from_fn(|j| {
                    let lo = store[2 * j][lane] as u128;
                    let hi = store[2 * j + 1][lane] as u128;
                    F(crate::field::reduce128_pub(lo + (hi << 32)))
                });
                out[p + lane] = out[p + lane].add(Fq4::from_base_coeffs(c[0], c[1], c[2], c[3]));
            }
            p += 4;
        }
        m0 = m1;
    }
    out
}

/// AArch64 NEON `H[p] = sum_m eq_mcu[m] * bytes[768 * m + p]`, processing 4 byte positions per
/// outer tile across blocks of 256 MCUs using indexed `umlal.2d` (`19` live Q-registers).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
unsafe fn accum_mcu_bytes_neon(eq_mcu: &[Fq4], bytes: &[u8]) -> Vec<Fq4> {
    use core::arch::aarch64::*;
    const { assert!(MCU_INPUT_LEN.is_multiple_of(4)) };
    const M_BLK: usize = 256;
    assert!(bytes.len() >= eq_mcu.len() * MCU_INPUT_LEN);
    let mut out = vec![Fq4::ZERO; MCU_INPUT_LEN];
    let z = vdupq_n_u64(0);
    let mut m0 = 0usize;
    while m0 < eq_mcu.len() {
        let m1 = (m0 + M_BLK).min(eq_mcu.len());
        let mut p = 0usize;
        while p < MCU_INPUT_LEN {
            let mut a0 = [z; 8];
            let mut a1 = [z; 8];
            for m in m0..m1 {
                let bp = bytes.as_ptr().add(MCU_INPUT_LEN * m + p);
                let raw = core::ptr::read_unaligned(bp as *const u32);
                let b8 = vreinterpret_u8_u32(vdup_n_u32(raw));
                let b16 = vget_low_u16(vmovl_u8(b8));
                let b32 = vmovl_u16(b16);
                let b_lo = vget_low_u32(b32);
                let ep = eq_mcu.as_ptr().add(m) as *const u32;
                let e0 = vld1q_u32(ep);
                let e1 = vld1q_u32(ep.add(4));
                a0[0] = vmlal_laneq_u32::<0>(a0[0], b_lo, e0);
                a1[0] = vmlal_high_laneq_u32::<0>(a1[0], b32, e0);
                a0[1] = vmlal_laneq_u32::<1>(a0[1], b_lo, e0);
                a1[1] = vmlal_high_laneq_u32::<1>(a1[1], b32, e0);
                a0[2] = vmlal_laneq_u32::<2>(a0[2], b_lo, e0);
                a1[2] = vmlal_high_laneq_u32::<2>(a1[2], b32, e0);
                a0[3] = vmlal_laneq_u32::<3>(a0[3], b_lo, e0);
                a1[3] = vmlal_high_laneq_u32::<3>(a1[3], b32, e0);
                a0[4] = vmlal_laneq_u32::<0>(a0[4], b_lo, e1);
                a1[4] = vmlal_high_laneq_u32::<0>(a1[4], b32, e1);
                a0[5] = vmlal_laneq_u32::<1>(a0[5], b_lo, e1);
                a1[5] = vmlal_high_laneq_u32::<1>(a1[5], b32, e1);
                a0[6] = vmlal_laneq_u32::<2>(a0[6], b_lo, e1);
                a1[6] = vmlal_high_laneq_u32::<2>(a1[6], b32, e1);
                a0[7] = vmlal_laneq_u32::<3>(a0[7], b_lo, e1);
                a1[7] = vmlal_high_laneq_u32::<3>(a1[7], b32, e1);
            }
            for (grp, acc) in [a0, a1].iter().enumerate() {
                let c0: [F; 4] = core::array::from_fn(|j| {
                    let lo = vgetq_lane_u64::<0>(acc[2 * j]) as u128;
                    let hi = vgetq_lane_u64::<0>(acc[2 * j + 1]) as u128;
                    F(crate::field::reduce128_pub(lo + (hi << 32)))
                });
                let c1: [F; 4] = core::array::from_fn(|j| {
                    let lo = vgetq_lane_u64::<1>(acc[2 * j]) as u128;
                    let hi = vgetq_lane_u64::<1>(acc[2 * j + 1]) as u128;
                    F(crate::field::reduce128_pub(lo + (hi << 32)))
                });
                let base = p + grp * 2;
                out[base] = out[base].add(Fq4::from_base_coeffs(c0[0], c0[1], c0[2], c0[3]));
                out[base + 1] =
                    out[base + 1].add(Fq4::from_base_coeffs(c1[0], c1[1], c1[2], c1[3]));
            }
            p += 4;
        }
        m0 = m1;
    }
    out
}

#[inline]
fn accum_mcu_bytes(eq_mcu: &[Fq4], bytes: &[u8]) -> Vec<Fq4> {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        return unsafe { accum_mcu_bytes_ifma(eq_mcu, bytes) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        return unsafe { accum_mcu_bytes_avx2(eq_mcu, bytes) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { accum_mcu_bytes_neon(eq_mcu, bytes) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    accum_mcu_bytes_scalar(eq_mcu, bytes)
}

/// Streaming `SC1` source for `sum_y q[y] w[y]` over MCU-major input bytes `w` with the
/// Kronecker weights `q[768 m + p] = eq(rho_mcu, m) v_mcu[p]`.
///
/// The first 8 rounds bind the bits of `y mod 256`. Every MCU is three 256-byte chunks, so on
/// these bits `q` restricted to chunk `3 m + j` is `eq(rho_mcu, m)` times part `j` of `v_mcu`,
/// and the rounds equal those of `sum_{j, b} v_mcu[256 j + b] H[256 j + b]` with the
/// MCU-aggregated bytes `H[p] = sum_m eq(rho_mcu, m) w[768 m + p]` (768 entries). After them,
/// the chunk tables `Q[c] = eq(rho_mcu, c / 3) V_{c mod 3}` and `W[c] = sum_b eq(r, b) w[256 c +
/// b]` have `2^(ell - 8)` entries (tracking only the active prefix up to `max(3 N_mcu, ceil(|w|/256))`).
/// Two passes over the bytes, no table of the input size, and the same rounds and finals as the
/// dense table prover.
pub struct DctSc1Source<'a> {
    bytes: &'a [u8],
    num_vars: usize,
    num_mcus: usize,
    eq_mcu: Vec<Fq4>,
    /// Phase-1 tables, three parts of 256 entries folded in place.
    qv: Vec<Fq4>,
    h: Vec<Fq4>,
    rs: Vec<Fq4>,
    tables: Option<(Vec<Fq4>, Vec<Fq4>)>,
    active: usize,
    cached_poly: Option<[Fq4; 3]>,
    threads: usize,
    peak: usize,
}

const DCT_SC1_CHUNK: usize = 256;
const DCT_SC1_CHUNK_VARS: usize = 8;
const DCT_SC1_PARTS: usize = MCU_INPUT_LEN / DCT_SC1_CHUNK;
const DCT_SC1_DENSE_TILE_J: usize = 256;

fn line3(a0: Fq4, a1: Fq4) -> [Fq4; 3] {
    let d = a1.sub(a0);
    [a0, a1, a1.add(d)]
}

fn sum3(parts: Vec<[Fq4; 3]>) -> [Fq4; 3] {
    parts.into_iter().fold([Fq4::ZERO; 3], |a, p| [a[0].add(p[0]), a[1].add(p[1]), a[2].add(p[2])])
}

impl<'a> DctSc1Source<'a> {
    /// Source over `bytes` (at least `768 N_mcu` bytes, at most `2^num_vars`; bytes beyond the
    /// MCUs carry weight zero) at the Kronecker challenge `(rho_mcu, rho_blk)`.
    pub fn new(
        op: &DctOp,
        bytes: &'a [u8],
        rho_mcu: &[Fq4],
        rho_blk: &[Fq4],
        num_vars: usize,
        threads: usize,
    ) -> Self {
        let threads = threads.max(1);
        let n = op.num_mcus * MCU_INPUT_LEN;
        assert!(num_vars >= DCT_SC1_CHUNK_VARS && bytes.len() >= n && bytes.len() <= (1usize << num_vars));
        let v_mcu = op.compute_v_mcu(rho_blk);
        let eq_mcu = eq_table_prefix_par(rho_mcu, op.num_mcus, threads);
        let parts = crate::pool::par_map_range(threads, op.num_mcus, |lo, hi| {
            accum_mcu_bytes(
                &eq_mcu[lo..hi],
                &bytes[MCU_INPUT_LEN * lo..MCU_INPUT_LEN * hi],
            )
        });
        let mut h = vec![Fq4::ZERO; MCU_INPUT_LEN];
        for p in &parts {
            for (a, &b) in h.iter_mut().zip(p) {
                *a = a.add(b);
            }
        }
        Self {
            bytes,
            num_vars,
            num_mcus: op.num_mcus,
            eq_mcu,
            qv: v_mcu.to_vec(),
            h,
            rs: Vec::with_capacity(num_vars),
            tables: None,
            active: 0,
            cached_poly: None,
            threads,
            peak: 2 * MCU_INPUT_LEN * 32,
        }
    }

    /// Build active chunk tables `(Q, W)` and evaluate round `DCT_SC1_CHUNK_VARS` in one pass.
    fn materialize(&mut self) {
        let len = 1usize << (self.num_vars - DCT_SC1_CHUNK_VARS);
        let n_chunks = self.num_mcus * DCT_SC1_PARTS;
        let bytes = self.bytes;
        let have = bytes.len().div_ceil(DCT_SC1_CHUNK).min(len);
        let active = have.max(n_chunks).min(len);
        let npairs = active.div_ceil(2);
        let active_even = (2 * npairs).max(2);

        if active == 0 {
            self.eq_mcu = Vec::new();
            self.active = 0;
            self.tables = Some((vec![Fq4::ZERO; 2], vec![Fq4::ZERO; 2]));
            self.cached_poly = Some([Fq4::ZERO; 3]);
            return;
        }

        let vj: [Fq4; DCT_SC1_PARTS] =
            core::array::from_fn(|j| self.qv[j * DCT_SC1_CHUNK]);
        let eq8 = eq_table_ext(&self.rs[..DCT_SC1_CHUNK_VARS]);
        #[cfg(target_arch = "x86_64")]
        let eq8_exp: Vec<[u64; 8]> = eq8
            .iter()
            .map(|e| {
                const M: u64 = 0xffff_ffff;
                let c = [e.c0.c0.0, e.c0.c1.0, e.c1.c0.0, e.c1.c1.0];
                [
                    c[0] & M,
                    c[0] >> 32,
                    c[1] & M,
                    c[1] >> 32,
                    c[2] & M,
                    c[2] >> 32,
                    c[3] & M,
                    c[3] >> 32,
                ]
            })
            .collect();

        // Keep up to 4 trailing zero slots so the first dense bind avoids reallocation.
        let alloc_len = (active_even + 4).min(len.max(active_even));
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut q: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(alloc_len) };
        let mut w: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(alloc_len) };
        let chunk_p = crate::pool::split_len(npairs, self.threads).max(256);
        let items: Vec<(&mut [Fq4], &mut [Fq4])> = q[..active_even]
            .chunks_mut(2 * chunk_p)
            .zip(w[..active_even].chunks_mut(2 * chunk_p))
            .collect();
        let eq_mcu = &self.eq_mcu;
        let parts = crate::pool::par_map_items(self.threads, items, |ci, (q_ch, w_ch)| {
            let c_lo = ci * (2 * chunk_p);
            let q_fill = n_chunks.saturating_sub(c_lo).min(q_ch.len());
            if q_fill > 0 {
                let mut pos = 0usize;
                // Leading partial MCU before the first `c % 3 == 0`.
                while pos < q_fill && !(c_lo + pos).is_multiple_of(DCT_SC1_PARTS) {
                    let c = c_lo + pos;
                    q_ch[pos] = eq_mcu[c / DCT_SC1_PARTS].mul(vj[c % DCT_SC1_PARTS]);
                    pos += 1;
                }
                // Full MCUs in L1-resident tiles using SIMD slice scaling.
                const TILE_M: usize = 64;
                let mut tmp = [[Fq4::ZERO; TILE_M]; DCT_SC1_PARTS];
                while pos + DCT_SC1_PARTS <= q_fill {
                    let rem_m = (q_fill - pos) / DCT_SC1_PARTS;
                    let cnt = rem_m.min(TILE_M);
                    let m0 = (c_lo + pos) / DCT_SC1_PARTS;
                    let em = &eq_mcu[m0..m0 + cnt];
                    for j in 0..DCT_SC1_PARTS {
                        crate::develop::develop_sc1::sc1_scale_slice(em, &mut tmp[j][..cnt], vj[j]);
                    }
                    for k in 0..cnt {
                        let base = pos + k * DCT_SC1_PARTS;
                        for j in 0..DCT_SC1_PARTS {
                            q_ch[base + j] = tmp[j][k];
                        }
                    }
                    pos += cnt * DCT_SC1_PARTS;
                }
                // Trailing partial MCU.
                while pos < q_fill {
                    let c = c_lo + pos;
                    q_ch[pos] = eq_mcu[c / DCT_SC1_PARTS].mul(vj[c % DCT_SC1_PARTS]);
                    pos += 1;
                }
            }

            let w_fill = have.saturating_sub(c_lo).min(w_ch.len());
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            let use_ifma = crate::simd::ifma_allowed();
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = crate::simd::avx2_allowed();

            for (local, slot) in w_ch[..w_fill].iter_mut().enumerate() {
                let lo = (c_lo + local) * DCT_SC1_CHUNK;
                let hi = (lo + DCT_SC1_CHUNK).min(bytes.len());
                let slice = &bytes[lo..hi];
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if use_ifma {
                    // SAFETY: `ifma_allowed()` checked above and `slice.len() <= 256`.
                    *slot = unsafe { crate::sc2_avx512::fq4_dot_u8_preexp_ifma(&eq8_exp, slice) };
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: `avx2_allowed()` checked above and `slice.len() <= 256`.
                    *slot = unsafe { crate::sc2_avx2::fq4_dot_u8_preexp_avx2(&eq8_exp, slice) };
                    continue;
                }
                *slot = Fq4::dot_u8(&eq8, slice);
            }

            crate::develop::develop_sc1::sc1_eval_pairs(q_ch, w_ch)
        });

        self.eq_mcu = Vec::new();
        self.active = active;
        self.peak = self.peak.max(2 * alloc_len * 32);
        self.tables = Some((q, w));
        self.cached_poly = Some(sum3(parts));
    }

    /// Parallel fused bind + next-round evaluation over active chunk tables `(Q, W)`.
    fn bind_dense_fused(&mut self, i: usize, r: Fq4) {
        let threads = self.threads;
        let active = self.active;
        let pairs = active.div_ceil(2);
        let (q, w) = self.tables.as_mut().expect("chunk tables after the in-chunk rounds");

        if i + 1 >= self.num_vars {
            if active == 0 {
                q[0] = Fq4::ZERO;
                w[0] = Fq4::ZERO;
            } else {
                let qa = q[0];
                let qb = if active > 1 { q[1] } else { Fq4::ZERO };
                q[0] = qa.add(r.mul(qb.sub(qa)));
                let wa = w[0];
                let wb = if active > 1 { w[1] } else { Fq4::ZERO };
                w[0] = wa.add(r.mul(wb.sub(wa)));
            }
            self.active = pairs;
            self.cached_poly = None;
            return;
        }

        let next_pairs = pairs.div_ceil(2);
        let needed_src = (4 * next_pairs).max(4);
        if q.len() < needed_src {
            q.resize(needed_src, Fq4::ZERO);
        }
        if w.len() < needed_src {
            w.resize(needed_src, Fq4::ZERO);
        }

        let fold_chunk_in_place =
            |q_ch: &mut [Fq4], w_ch: &mut [Fq4], ch_active: usize, n_j: usize| -> [Fq4; 3] {
                let mut q_tile = [Fq4::ZERO; 2 * DCT_SC1_DENSE_TILE_J];
                let mut w_tile = [Fq4::ZERO; 2 * DCT_SC1_DENSE_TILE_J];
                let mut acc = [Fq4::ZERO; 3];
                let mut j0 = 0usize;
                while j0 < n_j {
                    let j1 = (j0 + DCT_SC1_DENSE_TILE_J).min(n_j);
                    let slots = 2 * (j1 - j0);
                    let p = crate::develop::develop_sc1::sc1_fold_eval_dense(
                        q_ch,
                        w_ch,
                        ch_active,
                        r,
                        &mut q_tile[..slots],
                        &mut w_tile[..slots],
                        j0,
                        j1,
                    );
                    q_ch[2 * j0..2 * j1].copy_from_slice(&q_tile[..slots]);
                    w_ch[2 * j0..2 * j1].copy_from_slice(&w_tile[..slots]);
                    for t in 0..3 {
                        acc[t] = acc[t].add(p[t]);
                    }
                    j0 = j1;
                }
                acc
            };

        let poly = if next_pairs == 0 {
            [Fq4::ZERO; 3]
        } else if threads <= 1 || next_pairs < 512 {
            fold_chunk_in_place(
                &mut q[..4 * next_pairs],
                &mut w[..4 * next_pairs],
                active,
                next_pairs,
            )
        } else {
            let chunk_j = crate::pool::split_len(next_pairs, threads).max(64).next_multiple_of(8);
            let n_chunks = next_pairs.div_ceil(chunk_j);
            let items: Vec<(&mut [Fq4], &mut [Fq4])> = q[..4 * next_pairs]
                .chunks_mut(4 * chunk_j)
                .zip(w[..4 * next_pairs].chunks_mut(4 * chunk_j))
                .collect();
            let parts = crate::pool::par_map_items(threads, items, |ci, (q_ch, w_ch)| {
                let j_lo = ci * chunk_j;
                let j_hi = (j_lo + chunk_j).min(next_pairs);
                let ch_active = active.saturating_sub(4 * j_lo).min(4 * (j_hi - j_lo));
                fold_chunk_in_place(q_ch, w_ch, ch_active, j_hi - j_lo)
            });
            for ci in 1..n_chunks {
                let j_lo = ci * chunk_j;
                let j_hi = (j_lo + chunk_j).min(next_pairs);
                let src_off = 4 * j_lo;
                let dst_off = 2 * j_lo;
                let slots = 2 * (j_hi - j_lo);
                q.copy_within(src_off..src_off + slots, dst_off);
                w.copy_within(src_off..src_off + slots, dst_off);
            }
            sum3(parts)
        };

        let keep_q = (2 * next_pairs + 4).min(q.len());
        q[2 * next_pairs..keep_q].fill(Fq4::ZERO);
        q.truncate(keep_q);
        let keep_w = (2 * next_pairs + 4).min(w.len());
        w[2 * next_pairs..keep_w].fill(Fq4::ZERO);
        w.truncate(keep_w);
        self.active = pairs;
        self.cached_poly = Some(poly);
    }
}

impl crate::sumcheck_ext::Sc1Source for DctSc1Source<'_> {
    fn round_poly(&mut self) -> [Fq4; 3] {
        if let Some(poly) = self.cached_poly.take() {
            return poly;
        }
        let i = self.rs.len();
        if i < DCT_SC1_CHUNK_VARS {
            let per = DCT_SC1_CHUNK >> i;
            let mut acc = [Fq4::ZERO; 3];
            for j in 0..DCT_SC1_PARTS {
                let (q, h) = (&self.qv[j * DCT_SC1_CHUNK..], &self.h[j * DCT_SC1_CHUNK..]);
                for u in 0..per / 2 {
                    let lq = line3(q[2 * u], q[2 * u + 1]);
                    let lh = line3(h[2 * u], h[2 * u + 1]);
                    for t in 0..3 {
                        acc[t] = acc[t].add(lq[t].mul(lh[t]));
                    }
                }
            }
            return acc;
        }
        if self.tables.is_none() {
            self.materialize();
        }
        self.cached_poly.take().expect("materialize precomputes the first dense round")
    }

    fn bind(&mut self, r: Fq4) {
        let i = self.rs.len();
        self.rs.push(r);
        if i < DCT_SC1_CHUNK_VARS {
            let per = DCT_SC1_CHUNK >> i;
            for j in 0..DCT_SC1_PARTS {
                for t in [&mut self.qv, &mut self.h] {
                    let part = &mut t[j * DCT_SC1_CHUNK..];
                    for u in 0..per / 2 {
                        let (a, b) = (part[2 * u], part[2 * u + 1]);
                        part[u] = a.add(r.mul(b.sub(a)));
                    }
                }
            }
            return;
        }
        if self.tables.is_none() {
            self.materialize();
        }
        self.bind_dense_fused(i, r);
    }

    fn finals(&self) -> (Fq4, Fq4) {
        match &self.tables {
            Some((q, w)) => (q[0], w[0]),
            None => (self.qv[0], self.h[0]),
        }
    }

    fn peak_bytes(&self) -> usize {
        self.peak
    }
}

/// `(A_l, B_l) = (gamma eq(tau, sigma) beta^l, v_l - A_l)` for the per-plane weights `v_evals`.
fn nu_quad_from_evals(
    v_evals: &[Fq4],
    tau_w: &[Fq4],
    sigma: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
) -> (Vec<Fq4>, Vec<Fq4>) {
    let gamma_eq_tau = gamma.mul(eq_eval_ext(tau_w, sigma));
    let mut a_c = Vec::with_capacity(v_evals.len());
    let mut b_c = Vec::with_capacity(v_evals.len());
    let mut bp = Fq4::ONE;
    for &v_l in v_evals {
        let a_l = gamma_eq_tau.mul(bp);
        a_c.push(a_l);
        b_c.push(v_l.sub(a_l));
        bp = bp.mul(beta_bit);
    }
    (a_c, b_c)
}

/// Root configuration for the uplink DCT relation (`u_w`, `u_out`, and `u_rem`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DctRootConfig {
    pub kappa_dw: usize,
    pub kappa_dout: usize,
    pub kappa_drem: usize,
    pub kappa_alg: usize,
    pub split_base_w: i64,
    pub split_base_out: i64,
    pub split_base_rem: i64,
    pub beta_0: u64,
    pub ell_v: usize,
    pub ell_w: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
    pub seed_dw: u64,
    pub seed_dout: u64,
    pub seed_drem: u64,
    pub seed_dw_256: [u8; 32],
    pub seed_dw_blind_256: [u8; 32],
    pub seed_dout_256: [u8; 32],
    pub seed_dout_blind_256: [u8; 32],
    pub seed_brem_blind_256: [u8; 32],
    pub seed_drem_256: [u8; 32],
    pub seed_drem_blind_256: [u8; 32],
    pub seed_dalg_256: [u8; 32],
    pub seed_dalg_blind_256: [u8; 32],
}

/// Deterministic ring-element offsets inside the DCT root witness `Y_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DctRootLayout {
    pub w_t_off: usize,
    pub w_t_len: usize,
    pub w_w_off: usize,
    pub w_w_len: usize,
    pub w_z0_off: usize,
    pub w_z1_off: usize,
    pub m_w: usize,
    pub r_w_off: usize,
    pub m_w_blind: usize,
    pub r_vw_off: usize,
    pub m_vw_blind: usize,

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
    pub ell_v: usize,
    pub ell_w: usize,
    pub ell_norm_0: usize,
    pub l_rem: usize,
    pub zk: bool,
}

impl DctRootLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        in_commit: &RgbCommitProfile,
        out_commit: &HopCommitProfile,
        rem_params: &greyhound::Params,
        r_plane_rem: usize,
        l_rem: usize,
        kappa_dw: usize,
        kappa_dout: usize,
        kappa_drem: usize,
        kappa_alg: usize,
    ) -> Option<Self> {
        if in_commit.zk != out_commit.zk || l_rem == 0 || r_plane_rem == 0 {
            return None;
        }
        let zk = in_commit.zk;
        let pw = &in_commit.params;
        let po = &out_commit.params;
        let pr = rem_params;
        if pr.r != l_rem.checked_mul(r_plane_rem)?
            || !pw.m.is_power_of_two()
            || !po.m.is_power_of_two()
            || !pr.m.is_power_of_two()
            || pw.kappa == 0
            || pw.kappa > MAX_LEVEL_RANK
            || pw.kappa2 == 0
            || pw.kappa2 > MAX_LEVEL_RANK
            || pr.kappa == 0
            || pr.kappa > MAX_LEVEL_RANK
            || pr.kappa2 == 0
            || pr.kappa2 > MAX_LEVEL_RANK
            || kappa_dw == 0
            || kappa_dw > MAX_LEVEL_RANK
            || kappa_dout == 0
            || kappa_dout > MAX_LEVEL_RANK
            || kappa_drem == 0
            || kappa_drem > MAX_LEVEL_RANK
            || (zk && (kappa_alg == 0 || kappa_alg > MAX_LEVEL_RANK))
        {
            return None;
        }

        let ell_v = in_commit.ell_v();
        let ell_rem = 6
            + pr.m.trailing_zeros() as usize
            + r_plane_rem.next_power_of_two().trailing_zeros() as usize;
        let ell_w = out_commit.ell_plane().max(ell_rem);

        let w_t_len = BYTE_DIGITS * pw.kappa * pw.r;
        let w_w_len = 4 * BYTE_DIGITS * pw.r;
        let m_w_blind = if zk { zk::cam_blind_cols(pw.kappa2) } else { 0 };
        let m_vw_blind = if zk { zk::crt_blind_cols(kappa_dw, ROOT_BLIND_BITS) } else { 0 };

        let out_t_len = BYTE_DIGITS * po.kappa * po.r;
        let out_w_len = 4 * BYTE_DIGITS * po.r;
        let m_out_blind = if zk { zk::cam_blind_cols(po.kappa2) } else { 0 };
        let m_vout_blind = if zk { zk::crt_blind_cols(kappa_dout, ROOT_BLIND_BITS) } else { 0 };

        let rem_t_len = BYTE_DIGITS * pr.kappa * pr.r;
        let rem_w_len = 4 * BYTE_DIGITS * pr.r;
        let m_brem_blind = if zk { zk::crt_blind_cols(pr.kappa2, ROOT_BLIND_BITS) } else { 0 };
        let m_vrem_blind = if zk { zk::crt_blind_cols(kappa_drem, ROOT_BLIND_BITS) } else { 0 };

        let w_t_off = 0usize;
        let w_w_off = w_t_off + w_t_len;
        let w_z0_off = w_w_off + w_w_len;
        let w_z1_off = w_z0_off + pw.m;
        let r_w_off = w_z1_off + pw.m;
        let r_vw_off = r_w_off + m_w_blind;
        let out_t_off = r_vw_off + m_vw_blind;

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
                w_t_off,
                w_t_len,
                w_w_off,
                w_w_len,
                w_z0_off,
                w_z1_off,
                m_w: pw.m,
                r_w_off,
                m_w_blind: 0,
                r_vw_off,
                m_vw_blind: 0,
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
                ell_v,
                ell_w,
                ell_norm_0: 0,
                l_rem,
                zk: false,
            });
        }

        let sc1_mask_scalars = 1 + 2 * ell_v;
        let sc2_out_scalars = 4 + 3 * ell_w + HOP_COEFF_PLANES;
        let sc2_rem_scalars = 4 + 3 * ell_w + l_rem;
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, ROOT_BLIND_BITS);
        let base_n0 = after_rem_off + m_alg_blind + 1;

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
            w_t_off,
            w_t_len,
            w_w_off,
            w_w_len,
            w_z0_off,
            w_z1_off,
            m_w: pw.m,
            r_w_off,
            m_w_blind,
            r_vw_off,
            m_vw_blind,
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
            ell_v,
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

fn rgb_block_norm_sq(
    params: &greyhound::Params,
    split_base: i64,
    m_w_blind: usize,
    m_vw_blind: usize,
    per_coeff_sq: u128,
) -> u128 {
    let t_len = (BYTE_DIGITS * params.kappa * params.r) as u128;
    let t_sq = t_len * (D as u128) * 128 * 128;
    let w_sq = (4 * params.r as u128) * (D as u128) * per_coeff_sq;

    let beta_2 = ceil_isqrt_pub(params.beta_sq);
    let (lo, hi) = decomp::split_z_low_range(split_base);
    let z0_abs = lo.unsigned_abs().max(hi.unsigned_abs()) as u128;
    let z0_sq = (params.m as u128) * (D as u128) * z0_abs * z0_abs;
    let z1_norm = (beta_2 + ceil_isqrt_pub(z0_sq)).div_ceil(split_base as u128);
    let z1_sq = z1_norm * z1_norm;

    let half_v = 1u128 << (ROOT_BLIND_BITS - 1);
    let r_w_sq = (m_w_blind as u128) * (D as u128) * 4;
    let r_vw_sq = (m_vw_blind as u128) * (D as u128) * half_v * half_v;

    t_sq + w_sq + z0_sq + z1_sq + r_w_sq + r_vw_sq
}

fn dct_root_beta0(
    in_commit: &RgbCommitProfile,
    out_commit: &HopCommitProfile,
    rem_params: &greyhound::Params,
    split_base_w: i64,
    lay: &DctRootLayout,
) -> u64 {
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    let per_coeff_sq = ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs;

    let mut total_sq = rgb_block_norm_sq(
        &in_commit.params,
        split_base_w,
        lay.m_w_blind,
        lay.m_vw_blind,
        per_coeff_sq,
    ) + hop_block_norm_sq_pub(
        &out_commit.params,
        HOP_Z_SPLIT_BASE,
        lay.m_out_blind,
        lay.m_vout_blind,
        per_coeff_sq,
    );

    let rem_base =
        hop_block_norm_sq_pub(rem_params, REM_Z_SPLIT_BASE, 0, lay.m_vrem_blind, per_coeff_sq);
    let half_brem = 1u128 << (ROOT_BLIND_BITS - 1);
    let r_brem_sq = (lay.m_brem_blind as u128) * (D as u128) * half_brem * half_brem;
    total_sq += rem_base + r_brem_sq;

    if lay.zk {
        let m_alg_sq = (lay.m_alg_rings as u128) * (D as u128) * per_coeff_sq;
        let half_alg = 1u128 << (ROOT_BLIND_BITS - 1);
        let r_alg_sq = (lay.m_alg_blind as u128) * (D as u128) * half_alg * half_alg;
        total_sq += m_alg_sq + r_alg_sq;
    }

    ceil_isqrt_pub(total_sq) as u64
}

/// Profile for the uplink DCT relation (`u_w -> u_out`), MSIS-gated at `beta_SVP >= 500`.
#[derive(Clone, Debug)]
pub struct DctProfile {
    pub name: String,
    pub in_commit: RgbCommitProfile,
    pub out_commit: HopCommitProfile,
    pub rem_params: greyhound::Params,
    pub r_plane_rem: usize,
    pub l_rem: usize,
    pub edit_seed: [u8; 32],
    pub digest: [u8; 32],
    pub root_cfg: DctRootConfig,
    pub layout: DctRootLayout,
    pub schedule: Schedule,
}

#[derive(Clone)]
enum DctSchedDesign {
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

impl DctProfile {
    /// Derive and MSIS-gate a DCT profile for `(in_commit, out_commit, l_rem)`.
    pub fn derive(
        in_commit: &RgbCommitProfile,
        out_commit: &HopCommitProfile,
        l_rem: usize,
    ) -> Result<Self, DctError> {
        if in_commit.zk != out_commit.zk
            || in_commit.width != out_commit.width
            || in_commit.height != out_commit.height
            || l_rem == 0
            || l_rem > 32
        {
            return Err(DctError::Geometry(
                "invalid zk mode, dimension mismatch, or remainder plane count",
            ));
        }
        let mut last_err = None;
        for &sb_w in &RGB_SPLIT_BASE_CANDIDATES {
            match Self::derive_with_split_base(in_commit, out_commit, l_rem, sb_w) {
                Ok(prof) => return Ok(prof),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| DctError::Profile("no valid DCT split base".into())))
    }

    fn derive_with_split_base(
        in_commit: &RgbCommitProfile,
        out_commit: &HopCommitProfile,
        l_rem: usize,
        split_base_w: i64,
    ) -> Result<Self, DctError> {
        let zk = in_commit.zk;
        let rl = rem_layout_for_output(out_commit.num_coeffs(), 1u64 << l_rem)
            .ok_or(DctError::Geometry("no remainder layout"))?;

        let mut sx = Shake256::new();
        sx.absorb(DCT_PROFILE_SEED_DOMAIN);
        sx.absorb(&in_commit.digest);
        sx.absorb(&out_commit.digest);
        for v in [rl.m_rem, rl.r_plane, l_rem, split_base_w as usize] {
            sx.absorb(&(v as u64).to_le_bytes());
        }
        sx.absorb(&[zk as u8]);
        let mut edit_seed = [0u8; 32];
        sx.squeeze(&mut edit_seed);

        let mut kappa_dw = DEFAULT_KAPPA_DW;
        let mut kappa_dout = DEFAULT_KAPPA_DW;
        let mut kappa_rem = DEFAULT_KAPPA_REM;
        let mut kappa_brem = DEFAULT_KAPPA_BREM;
        let mut kappa_drem = DEFAULT_KAPPA_DREM;
        let mut kappa_alg = DEFAULT_KAPPA_ALG;

        let init_rem =
            Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, rl.m_rem, rl.r_plane * l_rem);
        let init_lay = DctRootLayout::compute(
            in_commit, out_commit, &init_rem, rl.r_plane, l_rem, kappa_dw, kappa_dout, kappa_drem,
            kappa_alg,
        )
        .ok_or_else(|| DctError::Profile("DCT root layout undefined".into()))?;

        let r1 = ((init_lay.num_vars as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let mut sched_design = if zk {
            DctSchedDesign::Zk {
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
            DctSchedDesign::NonZk { levels, r_term: 5, kappa_term: 12 }
        };

        for _round in 0..2 {
            let rem_p = Self::make_rem_params(
                &edit_seed,
                kappa_rem,
                kappa_brem,
                rl.m_rem,
                rl.r_plane * l_rem,
            );
            let (cfg, lay) = Self::build_root_cfg(
                in_commit,
                out_commit,
                &rem_p,
                rl.r_plane,
                l_rem,
                split_base_w,
                &edit_seed,
                kappa_dw,
                kappa_dout,
                kappa_drem,
                kappa_alg,
            )
            .ok_or_else(|| DctError::Profile("DCT root layout undefined".into()))?;
            Self::optimise_arities(&mut sched_design, &edit_seed, &lay, cfg.beta_0)?;

            let mut passed = false;
            for _ in 0..(4 * MAX_TUNED_RANK) {
                let prof = Self::assemble(
                    in_commit,
                    out_commit,
                    rl.m_rem,
                    rl.r_plane,
                    l_rem,
                    split_base_w,
                    edit_seed,
                    kappa_dw,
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
                        return Err(DctError::Profile(format!(
                            "{}: width {} <= rank {}",
                            inst.name, inst.width, inst.rank
                        )));
                    }
                    let name = inst.name.as_str();
                    if name.starts_with("w_") || name.starts_with("out_") {
                        return Err(DctError::Profile(format!(
                            "commitment matrix {} fails MSIS gate (rank={}, radius={:.0})",
                            inst.name, inst.rank, inst.l2_radius
                        )));
                    }
                    let key =
                        name.split('|').next().unwrap_or(name).trim_end_matches("jl").to_string();
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let bumped = if key == "ed_Dw" {
                        bump_rank_pub(&mut kappa_dw)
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
                        let l: usize = lvl_s
                            .parse()
                            .map_err(|_| DctError::Profile(format!("unknown {key}")))?;
                        match &mut sched_design {
                            DctSchedDesign::NonZk { levels, .. } if l >= 1 && l <= levels.len() => {
                                let lv = &mut levels[l - 1];
                                match which {
                                    "A" => bump_rank_pub(&mut lv.1),
                                    "B" => bump_rank_pub(&mut lv.2),
                                    "D" => bump_rank_pub(&mut lv.3),
                                    _ => false,
                                }
                            }
                            DctSchedDesign::Zk { ranks, .. } if (1..=6).contains(&l) => {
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
                            DctSchedDesign::NonZk { kappa_term, .. }
                            | DctSchedDesign::Zk { kappa_term, .. } => bump_rank_pub(kappa_term),
                        }
                    } else if key.starts_with("term_D") {
                        match &mut sched_design {
                            DctSchedDesign::Zk { kappa_mu, .. } => bump_rank_pub(kappa_mu),
                            DctSchedDesign::NonZk { .. } => false,
                        }
                    } else {
                        false
                    };
                    if !bumped {
                        return Err(DctError::Profile(format!("{key}: rank cap reached")));
                    }
                }
            }
            if !passed {
                return Err(DctError::Profile("DCT rank search did not converge".into()));
            }
        }

        Self::assemble(
            in_commit,
            out_commit,
            rl.m_rem,
            rl.r_plane,
            l_rem,
            split_base_w,
            edit_seed,
            kappa_dw,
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
            seed_a: derive_matrix_seed_ntt(edit_seed, 0, b"dct_Arem"),
            seed_b: derive_matrix_seed_ntt(edit_seed, 0, b"dct_Brem"),
            beta_sq,
            linf_cap,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_root_cfg(
        in_commit: &RgbCommitProfile,
        out_commit: &HopCommitProfile,
        rem_params: &greyhound::Params,
        r_plane_rem: usize,
        l_rem: usize,
        split_base_w: i64,
        edit_seed: &[u8; 32],
        kappa_dw: usize,
        kappa_dout: usize,
        kappa_drem: usize,
        kappa_alg: usize,
    ) -> Option<(DctRootConfig, DctRootLayout)> {
        let lay = DctRootLayout::compute(
            in_commit, out_commit, rem_params, r_plane_rem, l_rem, kappa_dw, kappa_dout, kappa_drem,
            kappa_alg,
        )?;
        let beta_0 = dct_root_beta0(in_commit, out_commit, rem_params, split_base_w, &lay);
        let cfg = DctRootConfig {
            kappa_dw,
            kappa_dout,
            kappa_drem,
            kappa_alg: if lay.zk { kappa_alg } else { 0 },
            split_base_w,
            split_base_out: HOP_Z_SPLIT_BASE,
            split_base_rem: REM_Z_SPLIT_BASE,
            beta_0,
            ell_v: lay.ell_v,
            ell_w: lay.ell_w,
            ell_norm_0: lay.ell_norm_0,
            zk: lay.zk,
            seed_dw: derive_matrix_seed_ntt(edit_seed, 0, b"dct_Dw"),
            seed_dout: derive_matrix_seed_ntt(edit_seed, 0, b"dct_Dout"),
            seed_drem: derive_matrix_seed_ntt(edit_seed, 0, b"dct_Drem"),
            seed_dw_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Dw"),
            seed_dw_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Dw_blind"),
            seed_dout_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Dout"),
            seed_dout_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Dout_blind"),
            seed_brem_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Brem_blind"),
            seed_drem_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Drem"),
            seed_drem_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Drem_blind"),
            seed_dalg_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Dalg"),
            seed_dalg_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_dct_Dalg_blind"),
        };
        Some((cfg, lay))
    }

    fn build_schedule(
        design: &DctSchedDesign,
        edit_seed: &[u8; 32],
        n_0: usize,
        beta_0: u64,
    ) -> Option<Schedule> {
        match design {
            DctSchedDesign::NonZk { levels, r_term, kappa_term } => {
                Schedule::try_nonzk_from_design(edit_seed, n_0, beta_0, levels, *r_term, *kappa_term)
            }
            DctSchedDesign::Zk { r_sched, ranks, kappa_term, kappa_mu } => {
                Schedule::try_zk_6level(n_0, beta_0, edit_seed, *r_sched, *ranks, *kappa_term, *kappa_mu)
            }
        }
    }

    fn optimise_arities(
        design: &mut DctSchedDesign,
        edit_seed: &[u8; 32],
        lay: &DctRootLayout,
        beta_0: u64,
    ) -> Result<(), DctError> {
        let zk = lay.zk;
        let mut ar: Vec<usize> = match design {
            DctSchedDesign::NonZk { levels, .. } => levels.iter().map(|l| l.0).collect(),
            DctSchedDesign::Zk { r_sched, .. } => r_sched.to_vec(),
        };
        let set_ar = |d: &DctSchedDesign, a: &[usize]| -> DctSchedDesign {
            match d {
                DctSchedDesign::NonZk { levels, r_term, kappa_term } => DctSchedDesign::NonZk {
                    levels: levels
                        .iter()
                        .zip(a)
                        .map(|(&(_, ka, kb, kd, _), &r)| (r, ka, kb, kd, if r >= 7 { 2048 } else { 1024 }))
                        .collect(),
                    r_term: *r_term,
                    kappa_term: *kappa_term,
                },
                DctSchedDesign::Zk { ranks, kappa_term, kappa_mu, .. } => {
                    let mut rs = [0usize; 6];
                    rs.copy_from_slice(a);
                    DctSchedDesign::Zk {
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
                let (cand, t) =
                    found.ok_or_else(|| DctError::Profile("no valid DCT fold schedule".into()))?;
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
        let mut best =
            eval(&ar).ok_or_else(|| DctError::Profile("invalid DCT stage2 bytes".into()))?;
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
        *design = set_ar(design, &ar);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        in_commit: &RgbCommitProfile,
        out_commit: &HopCommitProfile,
        m_rem: usize,
        r_plane_rem: usize,
        l_rem: usize,
        split_base_w: i64,
        edit_seed: [u8; 32],
        kappa_dw: usize,
        kappa_dout: usize,
        kappa_rem: usize,
        kappa_brem: usize,
        kappa_drem: usize,
        kappa_alg: usize,
        sched_design: &DctSchedDesign,
    ) -> Result<Self, DctError> {
        let rem_params =
            Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, m_rem, r_plane_rem * l_rem);
        let (root_cfg, layout) = Self::build_root_cfg(
            in_commit,
            out_commit,
            &rem_params,
            r_plane_rem,
            l_rem,
            split_base_w,
            &edit_seed,
            kappa_dw,
            kappa_dout,
            kappa_drem,
            kappa_alg,
        )
        .ok_or_else(|| DctError::Profile("DCT root layout undefined".into()))?;
        let schedule = Self::build_schedule(sched_design, &edit_seed, layout.num_vars, root_cfg.beta_0)
            .ok_or_else(|| DctError::Profile("DCT schedule assembly failed".into()))?;

        let mut dx = Shake256::new();
        dx.absorb(DCT_PROFILE_DIGEST_DOMAIN);
        dx.absorb(&in_commit.digest);
        dx.absorb(&out_commit.digest);
        dx.absorb(&edit_seed);
        for v in [
            m_rem,
            r_plane_rem,
            l_rem,
            split_base_w as usize,
            kappa_dw,
            kappa_dout,
            kappa_rem,
            kappa_brem,
            kappa_drem,
            root_cfg.kappa_alg,
            root_cfg.ell_v,
            root_cfg.ell_w,
            root_cfg.ell_norm_0,
            layout.num_vars,
        ] {
            dx.absorb(&(v as u64).to_le_bytes());
        }
        dx.absorb(&root_cfg.beta_0.to_le_bytes());
        dx.absorb(&[root_cfg.zk as u8]);
        let mut digest = [0u8; 32];
        dx.squeeze(&mut digest);

        let name = format!(
            "hop1_dct_{}x{}_l{}{}",
            in_commit.width,
            in_commit.height,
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

    pub fn operator(&self, desc: &DctDesc) -> Result<DctOp, DctError> {
        let op = DctOp::new(desc, &self.in_commit, &self.out_commit)?;
        if op.l_rem != self.l_rem {
            return Err(DctError::Geometry("descriptor remainder planes do not match profile"));
        }
        Ok(op)
    }

    pub fn msis_instances(&self) -> Vec<MsisInstance> {
        let op = CHALLENGE_OP_NORM_MAX as f64;
        let pw = &self.in_commit.params;
        let po = &self.out_commit.params;
        let pr = &self.rem_params;
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        let mut out = Vec::new();

        let s_jl = if self.is_zk() { 1.0 } else { (128.0f64 / 27.37f64).sqrt() };
        let w_0 = s_jl * (cfg.beta_0 as f64);
        let root_outer_rad = (2.0 * w_0).ceil();

        // Internal RGB commitment `u_w`: two-sided MSIS binding on both `A_w` and `[B_w | B_{w,blind}]`.
        let z_w_ext = (1.0 + (cfg.split_base_w as f64).powi(2)).sqrt() * w_0;
        out.push(MsisInstance {
            name: "w_A".into(),
            rank: pw.kappa,
            width: pw.m,
            l2_radius: (8.0 * op * z_w_ext).ceil(),
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "w_B|w_B_blind".into() } else { "w_B".into() },
            rank: pw.kappa2,
            width: lay.w_t_len + lay.m_w_blind,
            l2_radius: root_outer_rad,
        });

        // Output 11-plane commitment `u_1`: one-sided inner binding on `A_1`, two-sided on
        // `[B_1 | B_1,blind]`. This standalone proof is not a hop of the chain: a hop that outputs
        // a hidden commitment needs the two-sided inner instance on separate response segments
        // (`HopCommitProfile::output_binding_instance`), as in the Hop 1 and Hop 2 profiles.
        let z_out_ext = (1.0 + (cfg.split_base_out as f64).powi(2)).sqrt() * w_0;
        out.push(MsisInstance {
            name: "out_A".into(),
            rank: po.kappa,
            width: po.m,
            l2_radius: (2.0 * z_out_ext + 2.0 * op * ((D * po.m) as f64).sqrt()).ceil(),
        });
        out.push(MsisInstance {
            name: if self.is_zk() { "out_B|out_B_blind".into() } else { "out_B".into() },
            rank: po.kappa2,
            width: lay.out_t_len + lay.m_out_blind,
            l2_radius: root_outer_rad,
        });

        out.push(MsisInstance {
            name: if self.is_zk() { "ed_Dw|Dw_blind".into() } else { "ed_Dw".into() },
            rank: cfg.kappa_dw,
            width: lay.w_w_len + lay.m_vw_blind,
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
            let sc2_out_b =
                64 + cfg.ell_w * 3 * BYTES_PER_FQ4 + (2 + HOP_COEFF_PLANES) * BYTES_PER_FQ4;
            let sc2_rem_b = 64 + cfg.ell_w * 3 * BYTES_PER_FQ4 + (2 + self.l_rem) * BYTES_PER_FQ4;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_v * 2 * BYTES_PER_FQ4;
            let v_b = (cfg.kappa_dw + cfg.kappa_dout + cfg.kappa_drem) * BYTES_PER_RQ;
            let header_bytes = u_rem_b + u_alg_b + sc2_out_b + sc2_rem_b + sc1_b + v_b;
            let stage2_bytes = self.schedule.checked_zk_expected_stage2_bytes(
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
            )?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        } else {
            let u_rem_b = self.rem_params.kappa2 * BYTES_PER_RQ;
            let sc2_out_b =
                BYTES_PER_FQ4 + cfg.ell_w * 3 * BYTES_PER_FQ4 + HOP_COEFF_PLANES * BYTES_PER_FQ4;
            let sc2_rem_b =
                BYTES_PER_FQ4 + cfg.ell_w * 3 * BYTES_PER_FQ4 + self.l_rem * BYTES_PER_FQ4;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_v * 2 * BYTES_PER_FQ4;
            let v_y_b = (cfg.kappa_dw + cfg.kappa_dout + cfg.kappa_drem + 12) * BYTES_PER_RQ;
            let header_bytes = u_rem_b + sc2_out_b + sc2_rem_b + sc1_b + v_y_b;
            let stage2_bytes =
                self.schedule.checked_expected_stage2_bytes(lay.num_vars, cfg.beta_0)?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        }
    }
}

/// Non-ZK proof of the uplink DCT relation.
#[derive(Clone, PartialEq, Eq)]
pub struct DctPlainProof {
    pub u_rem: Vec<Rq>,
    pub sc2_out: CubicSumcheckProof4,
    pub nu_out: Vec<Fq4>,
    pub sc2_rem: CubicSumcheckProof4,
    pub nu_rem: Vec<Fq4>,
    pub sc1: SumcheckProof4,
    pub v_w: Vec<Rq>,
    pub y_w: Rq4,
    pub v_out: Vec<Rq>,
    pub y_out: Rq4,
    pub v_rem: Vec<Rq>,
    pub y_rem: Rq4,
    pub folds: Vec<LevelProof>,
    pub terminal: TerminalProof,
}

/// Zero-knowledge proof of the uplink DCT relation.
#[derive(Clone, PartialEq, Eq)]
pub struct DctZkProof {
    pub u_rem: Vec<Rq>,
    pub u_alg: Vec<Rq>,
    pub sc2_out: MaskedSc2Proof4,
    pub nu_out_schnorr: NuBitsSchnorrProof4,
    pub sc2_rem: MaskedSc2Proof4,
    pub nu_rem_schnorr: NuBitsSchnorrProof4,
    pub sc1: MaskedSc1Proof4,
    pub v_w: Vec<Rq>,
    pub v_out: Vec<Rq>,
    pub v_rem: Vec<Rq>,
    pub folds: Vec<ZkLevelProof>,
    pub terminal: ZkTerminalProof,
}

#[derive(Clone, PartialEq, Eq)]
pub enum DctProof {
    Plain(Box<DctPlainProof>),
    Zk(Box<DctZkProof>),
}

fn init_dct_transcript(
    profile: &DctProfile,
    binding: &[u8; 64],
    op: &DctOp,
    u_w: &[Rq],
    u_out: &[Rq],
) -> Transcript {
    let mut tr = Transcript::new(if profile.is_zk() {
        DCT_ZK_TRANSCRIPT_DOMAIN
    } else {
        DCT_TRANSCRIPT_DOMAIN
    });
    tr.absorb_bytes(b"dct_binding", binding);
    tr.absorb_bytes(b"dct_profile_digest", &profile.digest);
    tr.absorb_u64(b"dct_is_zk", u64::from(profile.is_zk()));
    op.absorb(&mut tr);
    tr.absorb_u64(b"ell_v", profile.root_cfg.ell_v as u64);
    tr.absorb_u64(b"ell_w", profile.root_cfg.ell_w as u64);
    tr.absorb_u64(b"ell_mcu", op.ell_mcu as u64);
    absorb_rq_slice_labeled(&mut tr, b"dct-u-w", u_w);
    absorb_rq_slice_labeled(&mut tr, b"dct-u-out", u_out);
    tr
}

pub(crate) fn open_col_masks_w_evals(
    params: &greyhound::Params,
    r_plane: usize,
    l_planes: usize,
    point: &[Fq4],
    eta: Fq4,
    col_masks: &[u64],
    threads: usize,
) -> [Vec<Rq>; 4] {
    if e2e::bridge_direct_enabled() {
        e2e::compute_four_chunk_inner_products_col_masks_direct_par(
            point, col_masks, params.m, params.r, threads,
        )
    } else {
        let (_, bins) = crate::rangeproof::build_compact_planes_eval_vectors_fq4_par(
            point, eta, params.m, r_plane, l_planes, threads,
        );
        e2e::compute_four_chunk_inner_products_col_masks_par(
            col_masks, params.m, params.r, &bins, threads,
        )
    }
}

/// Push the full-ring Stage-1 rows for an 8-bit RGB commitment block centered at `128`.
#[allow(clippy::too_many_arguments)]
fn push_rgb_block_rows(
    rows: &mut Vec<LinearRow>,
    params: &greyhound::Params,
    t_off: usize,
    t_len: usize,
    w_off: usize,
    w_len: usize,
    z0_off: usize,
    z1_off: usize,
    r_w_off: usize,
    m_w_blind: usize,
    r_vw_off: usize,
    m_vw_blind: usize,
    kappa_dw: usize,
    split_base: i64,
    seed_b_blind: Option<[u8; 32]>,
    seed_dw: u64,
    seed_dw_256: [u8; 32],
    seed_dw_blind_256: [u8; 32],
    u_w: &[Rq],
    v_w: &[Rq],
    y_plain: Option<&Rq4>,
    sigma_w: &[Fq4],
    c_w: &[Challenge],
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

    let c_rq: Vec<Rq> = c_w.iter().map(Challenge::to_rq).collect();
    let mut sum_c = Rq::zero();
    for ci in &c_rq {
        sum_c = sum_c.add(ci);
    }
    let neg_sum_c = neg_rq(&sum_c);

    // 1. Outer commitment (`kappa2` rows): B_w * t_w_c [+ B_{w,blind} * r_w] == u_w - 128 * B_w * J.
    let sums_b = prg_row_sums_par(params.seed_b, MatrixDomain::Ntt, kappa2, t_len, threads);
    for a in 0..kappa2 {
        let rhs = u_w[a].sub(&mul_by_center_ones(&sums_b[a]));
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
                seed: seed_b_blind.expect("ZK RGB commitment must define seed_b_blind"),
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: r_w_off,
                len: m_w_blind,
                scale: F::ONE,
            });
        }
        rows.push(LinearRow::new(terms, rhs));
    }

    // 2. Partial evaluation commitment (`kappa_dw` rows): D_w * w_hat_w [+ D_{w,blind} * r_vw] == v_w.
    for a in 0..kappa_dw {
        let terms = if zk {
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: seed_dw_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: w_off,
                    len: w_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: seed_dw_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: r_vw_off,
                    len: m_vw_blind,
                    scale: F::ONE,
                },
            ]
        } else {
            vec![RowTerm::PrgMatrixRow {
                seed: seed_dw,
                domain: MatrixDomain::Ntt,
                row_idx: a,
                offset: w_off,
                len: w_len,
                scale: F::ONE,
            }]
        };
        rows.push(LinearRow::new(terms, v_w[a]));
    }

    // 3. Inner fold (`kappa` rows, centered at 128):
    //    A_w * (z0 + b_z * z1) - sum_i c[i] * G(t_c[i, a]) == (sum_i c[i]) * (b_256 - 128 * A_w * J).
    let sums_a = prg_row_sums_par(params.seed_a, MatrixDomain::Ntt, kappa, m, threads);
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
            rhs,
        ));
    }

    // 4. Inner evaluation fold (4 rows, centered at 128):
    //    <z0 + b_z * z1, bin[s]> - sum_i c[i] * G(w_hat[s, i]) == -(sum_i c[i]) * (128 * 1_Rq * g.c[s]).
    let g = build_g_rq4(&sigma_w[..6]);
    let sigma_in = sigma_w[6..6 + ell_m].to_vec();
    for s in 0..4 {
        let w_bias = mul_by_center_ones(&g.c[s]);
        let rhs = neg_sum_c.mul(&w_bias);
        let entries: Vec<(usize, Rq)> = (0..r)
            .map(|i| (w_off + (s * r + i) * BYTE_DIGITS, neg_rq(&c_rq[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::TensorEvalFq4Split {
                    g,
                    rho_in: sigma_in.clone(),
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

    // 5. Non-ZK outer combination (4 rows): sum_i (bout[i] * G(w_hat[0..4, i]))_s == y_w.c[s].
    if let Some(y) = y_plain {
        let bout = &eq_table_ext(&sigma_w[6 + ell_m..])[..r];
        for s in 0..4 {
            let mut entries = Vec::with_capacity(4 * r);
            for i in 0..r {
                let lw = fq4_limb_weights(bout[i], s as u8);
                for a in 0..4 {
                    if lw[a] != F::ZERO {
                        entries.push((w_off + (a * r + i) * BYTE_DIGITS, lw[a]));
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
fn compile_dct_root_plain(
    profile: &DctProfile,
    u_w: &[Rq],
    v_w: &[Rq],
    y_w: &Rq4,
    sigma_w: &[Fq4],
    c_w: &[Challenge],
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
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    let mut rows = Vec::new();

    push_rgb_block_rows(
        &mut rows, pw, lay.w_t_off, lay.w_t_len, lay.w_w_off, lay.w_w_len, lay.w_z0_off,
        lay.w_z1_off, lay.r_w_off, 0, lay.r_vw_off, 0, cfg.kappa_dw, cfg.split_base_w, None,
        cfg.seed_dw, cfg.seed_dw_256, cfg.seed_dw_blind_256, u_w, v_w, Some(y_w), sigma_w, c_w,
        false, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, po, profile.out_commit.r_plane, HOP_COEFF_PLANES, lay.out_t_off, lay.out_t_len,
        lay.out_w_off, lay.out_w_len, lay.out_z0_off, lay.out_z1_off, lay.r_out_off, 0,
        lay.r_vout_off, 0, cfg.kappa_dout, cfg.split_base_out, None, cfg.seed_dout,
        cfg.seed_dout_256, cfg.seed_dout_blind_256, u_out, v_out, Some(y_out), sigma_out, eta_out,
        c_out, false, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, pr, profile.r_plane_rem, profile.l_rem, lay.rem_t_off, lay.rem_t_len,
        lay.rem_w_off, lay.rem_w_len, lay.rem_z0_off, lay.rem_z1_off, lay.r_brem_off, 0,
        lay.r_vrem_off, 0, cfg.kappa_drem, cfg.split_base_rem, None, cfg.seed_drem,
        cfg.seed_drem_256, cfg.seed_drem_blind_256, u_rem, v_rem, Some(y_rem), sigma_rem, eta_rem,
        c_rem, false, threads,
    );

    LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows: Vec::new() }
}

#[allow(clippy::too_many_arguments)]
fn compile_dct_root_zk(
    profile: &DctProfile,
    u_w: &[Rq],
    v_w: &[Rq],
    sigma_w: &[Fq4],
    q_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_w: &[Challenge],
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
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    let mut rows = Vec::new();

    push_rgb_block_rows(
        &mut rows, pw, lay.w_t_off, lay.w_t_len, lay.w_w_off, lay.w_w_len, lay.w_z0_off,
        lay.w_z1_off, lay.r_w_off, lay.m_w_blind, lay.r_vw_off, lay.m_vw_blind, cfg.kappa_dw,
        cfg.split_base_w, profile.in_commit.seed_b_blind, cfg.seed_dw, cfg.seed_dw_256,
        cfg.seed_dw_blind_256, u_w, v_w, None, sigma_w, c_w, true, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, po, profile.out_commit.r_plane, HOP_COEFF_PLANES, lay.out_t_off, lay.out_t_len,
        lay.out_w_off, lay.out_w_len, lay.out_z0_off, lay.out_z1_off, lay.r_out_off,
        lay.m_out_blind, lay.r_vout_off, lay.m_vout_blind, cfg.kappa_dout, cfg.split_base_out,
        profile.out_commit.seed_b_blind, cfg.seed_dout, cfg.seed_dout_256, cfg.seed_dout_blind_256,
        u_out, v_out, None, sigma_out, nu_out_claim.eta_fold, c_out, true, threads,
    );
    push_hop_block_rows_pub(
        &mut rows, pr, profile.r_plane_rem, profile.l_rem, lay.rem_t_off, lay.rem_t_len,
        lay.rem_w_off, lay.rem_w_len, lay.rem_z0_off, lay.rem_z1_off, lay.r_brem_off,
        lay.m_brem_blind, lay.r_vrem_off, lay.m_vrem_blind, cfg.kappa_drem, cfg.split_base_rem,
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
    //   0..4  : SC1 final claim on RGB input w (with delta_link = delta_out + delta_rem)
    //   4..12 : SC2_out + 11-plane Booleanity nu_out Schnorr
    //  12..20 : SC2_rem + L_rem weighted remainder nu_rem Schnorr
    let full_alg_spec = lay.full_alg_spec();
    let sc1_weights = UniSumMask4::eval_weights(sigma_w);
    let two_inv = F(P.div_ceil(2));
    let link_scale = Fq4::from_base(two_inv.pow(lay.ell_v as u64));
    let mut sc1_alg_terms: Vec<(usize, Fq4)> =
        sc1_weights.iter().enumerate().map(|(idx, &w)| (idx, rho_sc1.mul(w))).collect();
    sc1_alg_terms.push((lay.sc2_out_base, link_scale));
    sc1_alg_terms.push((lay.sc2_rem_base, link_scale));

    let ell_m_w = pw.m.trailing_zeros() as usize;
    let bout_w = &eq_table_ext(&sigma_w[6 + ell_m_w..])[..pw.r];
    let e_final1_limbs = e_final1.to_base_coeffs();
    let mut ct_rows = Vec::with_capacity(20);
    for s in 0..4 {
        let mut yw_entries = Vec::with_capacity(4 * pw.r);
        for i in 0..pw.r {
            let lam = q_val.mul(bout_w[i]);
            let lw = fq4_limb_weights(lam, s as u8);
            for a in 0..4 {
                if lw[a] != F::ZERO {
                    yw_entries.push((lay.w_w_off + (a * pw.r + i) * BYTE_DIGITS, lw[a]));
                }
            }
        }
        let yw_term = RowTerm::GadgetScalarWeighted {
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            entries: yw_entries,
        };
        let mask_term = gadget_weighted_packed_fq4_term(&full_alg_spec, &sc1_alg_terms, s as u8);
        ct_rows.push(CtRow::new(vec![yw_term, mask_term], e_final1_limbs[s]));
    }

    let sc2_out_ct = nu_bits_schnorr_ct_rows(
        lay.out_w_off, po.m, profile.out_commit.r_plane, HOP_COEFF_PLANES, BYTE_LOG_BASE,
        BYTE_DIGITS, sigma_out, rho_sc2_out, &lay.sc2_out_spec(), nu_out_claim,
    );
    ct_rows.extend_from_slice(&sc2_out_ct);

    let sc2_rem_ct = nu_bits_schnorr_ct_rows(
        lay.rem_w_off, pr.m, profile.r_plane_rem, profile.l_rem, BYTE_LOG_BASE, BYTE_DIGITS,
        sigma_rem, rho_sc2_rem, &lay.sc2_rem_spec(), nu_rem_claim,
    );
    ct_rows.extend_from_slice(&sc2_rem_ct);

    let rel0 = LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows };
    (rel0, lay.incoming_norm0_spec())
}

/// Encode `rgb` under `desc`, commit to the 11-plane DCT coefficients `u_out`, and prove the
/// uplink DCT relation from `in_commit` (`u_w`) to `u_out`.
#[allow(clippy::too_many_arguments)]
pub fn prove_dct<R: ZkRng>(
    profile: &DctProfile,
    binding: &[u8; 64],
    in_commit: &RgbCommitment,
    rgb: &[u8],
    desc: &DctDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    out_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<(Coeffs, HopCommitment, DctProof), ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid DCT descriptor"))?;
    let (out_coeffs, remainders) =
        op.encode_with_remainders(rgb).map_err(|_| ProveError::InvalidInput("DCT encode failed"))?;
    let out_commit = profile
        .out_commit
        .commit(&out_coeffs, out_blind_seed, threads)
        .map_err(|_| ProveError::InvalidInput("output commit failed"))?;
    let pr = &profile.rem_params;
    let (rem_packed, rem_col_masks) = op
        .pack_remainders(&remainders, pr.m, profile.r_plane_rem, threads)
        .map_err(|_| ProveError::InvalidInput("invalid remainders"))?;
    let proof = prove_dct_with_packed_witness(
        profile,
        binding,
        in_commit,
        &out_commit,
        &rem_packed,
        &rem_col_masks,
        desc,
        in_blind_seed,
        out_blind_seed,
        rng,
        threads,
    )?;
    Ok((out_coeffs, out_commit, proof))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_dct_with_packed_witness<R: ZkRng>(
    profile: &DctProfile,
    binding: &[u8; 64],
    in_commit: &RgbCommitment,
    out_commit: &HopCommitment,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    desc: &DctDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    out_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<DctProof, ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid DCT descriptor"))?;
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    if in_commit.u.len() != pw.kappa2
        || in_commit.f.len() != pw.m * pw.r
        || out_commit.u.len() != po.kappa2
        || rem_packed.len() != profile.l_rem
        || profile.is_zk() != in_blind_seed.is_some()
        || profile.is_zk() != out_blind_seed.is_some()
    {
        return Err(ProveError::InvalidInput("commitment or blinding seed mismatch"));
    }

    let (mut u_rem, t_rem, _, _) =
        greyhound::commit_bits_col_masks_ntt_with_timings(pr, rem_col_masks, threads);
    let mut tr = init_dct_transcript(profile, binding, &op, &in_commit.u, &out_commit.u);

    if let (Some(in_seed), Some(out_seed)) = (in_blind_seed, out_blind_seed) {
        prove_dct_zk(
            profile, &op, &mut tr, in_commit, out_commit, rem_packed, rem_col_masks, &mut u_rem,
            t_rem, in_seed, out_seed, rng, threads,
        )
    } else {
        prove_dct_plain(
            profile, &op, &mut tr, in_commit, out_commit, rem_packed, rem_col_masks, u_rem, t_rem,
            threads,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_dct_plain(
    profile: &DctProfile,
    op: &DctOp,
    tr: &mut Transcript,
    in_commit: &RgbCommitment,
    out_commit: &HopCommitment,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    u_rem: Vec<Rq>,
    t_rem: Vec<Vec<Rq>>,
    threads: usize,
) -> Result<DctProof, ProveError> {
    let cfg = &profile.root_cfg;
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;

    absorb_rq_slice_labeled(tr, b"dct-u-rem", &u_rem);
    let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
    let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
    let block_weights = op.build_block_weights_par(&rho_mcu, &rho_blk, threads);

    // 1. Mandatory 11-plane Booleanity + weighted output SC2_out on u_out.
    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let (sc2_out, sigma_out, nu_out) = prove_block_weighted_sc2_ext(
        &out_commit.packed_planes, op.num_blocks, cfg.ell_w, &op.out_freq_weights, &rho_blk[..6],
        &block_weights, &tau_out, gamma_out, beta_out, tr, threads,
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
        rem_packed, op.num_blocks, cfg.ell_w, &op.rem_freq_weights, &rho_blk[..6], &block_weights,
        &tau_rem, gamma_rem, beta_rem, tr, threads,
    );
    for &nu in &nu_rem {
        tr.absorb_ext(nu);
    }
    let eta_rem = tr.challenge_fq4(b"eta_rem");

    // 3. Kronecker SC1 on RGB input w.
    let q = op.build_q_table(&rho_mcu, &rho_blk, cfg.ell_v);
    let (sc1, sigma_w, _, _) =
        prove_sc1_table_ext(q, packed_as_flat_bytes(&in_commit.f), tr, threads);

    // 4. Stage-1 openings of u_w, u_out, u_rem.
    let (bout_w, w_evals_w) =
        e2e::stage1_bridge_w_evals_par(&sigma_w, &in_commit.f, pw.m, pw.r, threads);
    let y_w = combine_outer_w_evals(&bout_w, &w_evals_w);
    let w_hat_w = decompose_w_evals_balanced(&w_evals_w).ok_or(ProveError::RootCompleteness)?;
    let v_w = commit_w_hat_par(cfg.seed_dw, cfg.kappa_dw, &w_hat_w, threads);

    let bout_out = compact_planes_bout_fq4(
        &sigma_out, eta_out, po.m, profile.out_commit.r_plane, HOP_COEFF_PLANES,
    );
    let w_evals_out = open_col_masks_w_evals(
        po, profile.out_commit.r_plane, HOP_COEFF_PLANES, &sigma_out, eta_out,
        &out_commit.col_masks, threads,
    );
    let y_out = combine_outer_w_evals(&bout_out, &w_evals_out);
    let w_hat_out = decompose_w_evals_balanced(&w_evals_out).ok_or(ProveError::RootCompleteness)?;
    let v_out = commit_w_hat_par(cfg.seed_dout, cfg.kappa_dout, &w_hat_out, threads);

    let bout_rem =
        compact_planes_bout_fq4(&sigma_rem, eta_rem, pr.m, profile.r_plane_rem, profile.l_rem);
    let w_evals_rem = open_col_masks_w_evals(
        pr, profile.r_plane_rem, profile.l_rem, &sigma_rem, eta_rem, rem_col_masks, threads,
    );
    let y_rem = combine_outer_w_evals(&bout_rem, &w_evals_rem);
    let w_hat_rem = decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
    let v_rem = commit_w_hat_par(cfg.seed_drem, cfg.kappa_drem, &w_hat_rem, threads);

    absorb_rq_slice_labeled(tr, b"dct-v-w", &v_w);
    absorb_rq_slice_labeled(tr, b"dct-y-w", &y_w.c);
    absorb_rq_slice_labeled(tr, b"dct-v-out", &v_out);
    absorb_rq_slice_labeled(tr, b"dct-y-out", &y_out.c);
    absorb_rq_slice_labeled(tr, b"dct-v-rem", &v_rem);
    absorb_rq_slice_labeled(tr, b"dct-y-rem", &y_rem.c);
    let c_w = squeeze_stage1_challenges_labeled(tr, b"dct_c_w", pw.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"dct_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"dct_c_rem", pr.r);

    let z_w = fold_stage1_z_par(&in_commit.f, pw.m, pw.r, &c_w, threads);
    let z_out =
        greyhound::fold_bits_col_masks_par(&out_commit.col_masks, po.m, po.r, &c_out, false, false, threads);
    let z_rem =
        greyhound::fold_bits_col_masks_par(rem_col_masks, pr.m, pr.r, &c_rem, false, false, threads);

    let p_w = build_root_witness_crop(&in_commit.t, &w_evals_w, &z_w, cfg.split_base_w)
        .ok_or(ProveError::RootCompleteness)?;
    let p_out = build_root_witness_crop(&out_commit.t, &w_evals_out, &z_out, cfg.split_base_out)
        .ok_or(ProveError::RootCompleteness)?;
    let p_rem = build_root_witness_crop(&t_rem, &w_evals_rem, &z_rem, cfg.split_base_rem)
        .ok_or(ProveError::RootCompleteness)?;
    let mut y0 = Vec::with_capacity(profile.layout.num_vars);
    y0.extend_from_slice(&p_w.y0);
    y0.extend_from_slice(&p_out.y0);
    y0.extend_from_slice(&p_rem.y0);

    let rel0 = compile_dct_root_plain(
        profile, &in_commit.u, &v_w, &y_w, &sigma_w, &c_w, &out_commit.u, &v_out, &y_out,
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

    Ok(DctProof::Plain(Box::new(DctPlainProof {
        u_rem,
        sc2_out,
        nu_out,
        sc2_rem,
        nu_rem,
        sc1,
        v_w,
        y_w,
        v_out,
        y_out,
        v_rem,
        y_rem,
        folds,
        terminal,
    })))
}

#[allow(clippy::too_many_arguments)]
fn prove_dct_zk<R: ZkRng>(
    profile: &DctProfile,
    op: &DctOp,
    tr: &mut Transcript,
    in_commit: &RgbCommitment,
    out_commit: &HopCommitment,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    u_rem: &mut [Rq],
    t_rem: Vec<Vec<Rq>>,
    in_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    out_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
) -> Result<DctProof, ProveError> {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;

    let mut stmt0 = [0u8; 64];
    tr.clone_xof().squeeze(&mut stmt0);
    let mut raw = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw);
    let mut hx = Shake256::new();
    hx.absorb(DCT_HEDGED_RNG_DOMAIN);
    hx.absorb(&raw);
    hx.absorb(&stmt0);
    let mut hedged = [0u8; zk::SECRET_SEED_BYTES];
    hx.squeeze(&mut hedged);
    zk::zeroize_bytes(&mut raw);
    let mut hrng = Shake256Rng::from_seed(DCT_HEDGED_RNG_DOMAIN, &hedged);
    zk::zeroize_bytes(&mut hedged);
    let rng = &mut hrng;

    let mut r_w = zk::sample_cam_blinding(in_blind_seed, lay.m_w_blind);
    let mut r_out = zk::sample_cam_blinding(out_blind_seed, lay.m_out_blind);
    let mut r_brem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_brem_blind);
    let u_rem_blind = commit_i16_256_ntt_par(&cfg.seed_brem_blind_256, pr.kappa2, &r_brem, threads);
    for (dst, b) in u_rem.iter_mut().zip(u_rem_blind.iter()) {
        *dst = dst.add(b);
    }

    // Pre-challenge masks committed in u_alg: [sc1_mask, norm0_mask, sc2_out_alg, sc2_rem_alg].
    let sc1_mask = UniSumMask4::sample_uniform(rng, lay.ell_v);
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

    absorb_rq_slice_labeled(tr, b"dct-zk-u-rem", u_rem);
    absorb_rq_slice_labeled(tr, b"dct-zk-u-alg", &u_alg);
    let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
    let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
    let block_weights = op.build_block_weights_par(&rho_mcu, &rho_blk, threads);

    // 1. Masked SC2_out (11-plane Booleanity + weighted output) + nu_out Schnorr.
    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let sc2_out = prove_masked_block_weighted_sc2_ext(
        &out_commit.packed_planes, op.num_blocks, cfg.ell_w, &op.out_freq_weights, &rho_blk[..6],
        &block_weights, &tau_out, gamma_out, beta_out, &sc2_out_mask, delta_out, tr, threads,
    );
    let (a_out, b_out) = DctOp::weighted_nu_quad_coeffs(
        op.num_blocks, &op.out_freq_weights, &rho_blk[..6], &block_weights, &tau_out,
        &sc2_out.sigma, gamma_out, beta_out,
    );
    let (nu_out_schnorr, chi_out, eta_out) =
        prove_nu_bits_schnorr(&a_out, &b_out, &sc2_out.nu_bits, &nu_out_mask, tr);
    let nu_out_claim = build_nu_claim(&nu_out_schnorr, &a_out, &b_out, sc2_out.e_final, chi_out, eta_out);

    // 2. Masked SC2_rem (weighted remainder planes) + nu_rem Schnorr.
    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let sc2_rem = prove_masked_block_weighted_sc2_ext(
        rem_packed, op.num_blocks, cfg.ell_w, &op.rem_freq_weights, &rho_blk[..6], &block_weights,
        &tau_rem, gamma_rem, beta_rem, &sc2_rem_mask, delta_rem, tr, threads,
    );
    let (a_rem, b_rem) = DctOp::weighted_nu_quad_coeffs(
        op.num_blocks, &op.rem_freq_weights, &rho_blk[..6], &block_weights, &tau_rem,
        &sc2_rem.sigma, gamma_rem, beta_rem,
    );
    let (nu_rem_schnorr, chi_rem, eta_rem) =
        prove_nu_bits_schnorr(&a_rem, &b_rem, &sc2_rem.nu_bits, &nu_rem_mask, tr);
    let nu_rem_claim = build_nu_claim(&nu_rem_schnorr, &a_rem, &b_rem, sc2_rem.e_final, chi_rem, eta_rem);

    // 3. Masked Kronecker SC1 on RGB input w with delta_link = delta_out + delta_rem.
    let q = op.build_q_table(&rho_mcu, &rho_blk, cfg.ell_v);
    let sc1_out = prove_masked_sc1_table_ext(
        q, packed_as_flat_bytes(&in_commit.f), &sc1_mask, delta_out.add(delta_rem), tr, threads,
    );

    // 4. Blinded Stage-1 openings of u_w, u_out, u_rem.
    let (_, w_evals_w) =
        e2e::stage1_bridge_w_evals_par(&sc1_out.sigma, &in_commit.f, pw.m, pw.r, threads);
    let w_hat_w = decompose_w_evals_balanced(&w_evals_w).ok_or(ProveError::RootCompleteness)?;
    let mut r_vw = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vw_blind);
    let mut v_w = commit_i16_256_ntt_par(&cfg.seed_dw_256, cfg.kappa_dw, &w_hat_w, threads);
    for (dst, b) in v_w
        .iter_mut()
        .zip(commit_i16_256_ntt_par(&cfg.seed_dw_blind_256, cfg.kappa_dw, &r_vw, threads))
    {
        *dst = dst.add(&b);
    }

    let w_evals_out = open_col_masks_w_evals(
        po, profile.out_commit.r_plane, HOP_COEFF_PLANES, &sc2_out.sigma, eta_out,
        &out_commit.col_masks, threads,
    );
    let w_hat_out = decompose_w_evals_balanced(&w_evals_out).ok_or(ProveError::RootCompleteness)?;
    let mut r_vout = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vout_blind);
    let mut v_out = commit_i16_256_ntt_par(&cfg.seed_dout_256, cfg.kappa_dout, &w_hat_out, threads);
    for (dst, b) in v_out
        .iter_mut()
        .zip(commit_i16_256_ntt_par(&cfg.seed_dout_blind_256, cfg.kappa_dout, &r_vout, threads))
    {
        *dst = dst.add(&b);
    }

    let w_evals_rem = open_col_masks_w_evals(
        pr, profile.r_plane_rem, profile.l_rem, &sc2_rem.sigma, eta_rem, rem_col_masks, threads,
    );
    let w_hat_rem = decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
    let mut r_vrem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vrem_blind);
    let mut v_rem = commit_i16_256_ntt_par(&cfg.seed_drem_256, cfg.kappa_drem, &w_hat_rem, threads);
    for (dst, b) in v_rem
        .iter_mut()
        .zip(commit_i16_256_ntt_par(&cfg.seed_drem_blind_256, cfg.kappa_drem, &r_vrem, threads))
    {
        *dst = dst.add(&b);
    }

    absorb_rq_slice_labeled(tr, b"dct-zk-v-w", &v_w);
    absorb_rq_slice_labeled(tr, b"dct-zk-v-out", &v_out);
    absorb_rq_slice_labeled(tr, b"dct-zk-v-rem", &v_rem);
    let c_w = squeeze_stage1_challenges_labeled(tr, b"dct_c_w", pw.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"dct_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"dct_c_rem", pr.r);

    let z_w = fold_stage1_z_par(&in_commit.f, pw.m, pw.r, &c_w, threads);
    let z_out =
        greyhound::fold_bits_col_masks_par(&out_commit.col_masks, po.m, po.r, &c_out, false, true, threads);
    let z_rem =
        greyhound::fold_bits_col_masks_par(rem_col_masks, pr.m, pr.r, &c_rem, false, true, threads);

    let t_w_c = center_u8_digits(&in_commit.t).ok_or(ProveError::RootCompleteness)?;
    let (z_w0, z_w1) = split_z_vec(&z_w, cfg.split_base_w).ok_or(ProveError::RootCompleteness)?;
    let t_out_c = center_u8_digits(&out_commit.t).ok_or(ProveError::RootCompleteness)?;
    let (z_out0, z_out1) =
        split_z_vec(&z_out, cfg.split_base_out).ok_or(ProveError::RootCompleteness)?;
    let t_rem_c = center_u8_digits(&t_rem).ok_or(ProveError::RootCompleteness)?;
    let (z_rem0, z_rem1) =
        split_z_vec(&z_rem, cfg.split_base_rem).ok_or(ProveError::RootCompleteness)?;

    let mut y0 = Vec::with_capacity(lay.num_vars);
    y0.extend_from_slice(&t_w_c);
    y0.extend_from_slice(&w_hat_w);
    y0.extend_from_slice(&z_w0);
    y0.extend_from_slice(&z_w1);
    y0.extend_from_slice(&r_w);
    y0.extend_from_slice(&r_vw);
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
    zk::zeroize_i16_polys(&mut r_w);
    zk::zeroize_i16_polys(&mut r_vw);
    zk::zeroize_i16_polys(&mut r_out);
    zk::zeroize_i16_polys(&mut r_vout);
    zk::zeroize_i16_polys(&mut r_brem);
    zk::zeroize_i16_polys(&mut r_vrem);
    zk::zeroize_i16_polys(&mut r_alg);
    if y0.len() != lay.x_slack_off {
        return Err(ProveError::InvalidInput("ZK DCT root witness mismatch"));
    }
    let x_slack = build_norm_slack_ring_i16(&y0, cfg.beta_0).ok_or(ProveError::RootCompleteness)?;
    y0.push(x_slack);

    let (rel0, norm0) = compile_dct_root_zk(
        profile, &in_commit.u, &v_w, &sc1_out.sigma, sc1_out.q_t_eval, sc1_out.rho,
        sc1_out.e_final, &c_w, &out_commit.u, &v_out, &sc2_out.sigma, sc2_out.rho, &nu_out_claim,
        &c_out, u_rem, &v_rem, &sc2_rem.sigma, sc2_rem.rho, &nu_rem_claim, &c_rem, &u_alg, threads,
    );

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let mut stage2 = try_prove_folds_zk_derived_with_threads(
        &profile.schedule, &rel0, y0, &norm0, norm_opening0, tr, rng,
        PreAbsorbedRelation::new(stmt_digest, 1), threads,
    )
    .map_err(|e| match e {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    stage2.final_y.zeroize();

    Ok(DctProof::Zk(Box::new(DctZkProof {
        u_rem: u_rem.to_vec(),
        u_alg,
        sc2_out: sc2_out.proof,
        nu_out_schnorr,
        sc2_rem: sc2_rem.proof,
        nu_rem_schnorr,
        sc1: sc1_out.proof,
        v_w,
        v_out,
        v_rem,
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    })))
}

pub(crate) fn build_nu_claim(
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

/// Verify an uplink DCT proof between committed RGB image `u_w` and 11-plane coefficient
/// commitment `u_out`.
pub fn verify_dct(
    profile: &DctProfile,
    binding: &[u8; 64],
    u_w: &[Rq],
    u_out: &[Rq],
    desc: &DctDesc,
    proof: &DctProof,
    threads: usize,
) -> bool {
    verify_dct_with_cache(profile, binding, u_w, u_out, desc, proof, threads, None)
}

/// [`verify_dct`] reading public matrices from `cache` where present.
pub fn verify_dct_with_cache(
    profile: &DctProfile,
    binding: &[u8; 64],
    u_w: &[Rq],
    u_out: &[Rq],
    desc: &DctDesc,
    proof: &DctProof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    let threads = threads.max(1);
    let sp = vtime::span("op");
    let Ok(op) = profile.operator(desc) else {
        return false;
    };
    sp.stop();
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    if u_w.len() != pw.kappa2
        || u_out.len() != po.kappa2
        || !u_w.iter().chain(u_out).all(is_canonical_rq)
    {
        return false;
    }
    let mut tr = init_dct_transcript(profile, binding, &op, u_w, u_out);
    match (profile.is_zk(), proof) {
        (false, DctProof::Plain(p)) => verify_dct_plain(profile, &op, &mut tr, u_w, u_out, p, threads),
        (true, DctProof::Zk(p)) => verify_dct_zk(profile, &op, &mut tr, u_w, u_out, p, threads, cache),
        _ => false,
    }
}

fn verify_dct_plain(
    profile: &DctProfile,
    op: &DctOp,
    tr: &mut Transcript,
    u_w: &[Rq],
    u_out: &[Rq],
    proof: &DctPlainProof,
    threads: usize,
) -> bool {
    let cfg = &profile.root_cfg;
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_rem.len() != pr.kappa2
        || proof.v_w.len() != cfg.kappa_dw
        || proof.v_out.len() != cfg.kappa_dout
        || proof.v_rem.len() != cfg.kappa_drem
        || proof.nu_out.len() != HOP_COEFF_PLANES
        || proof.nu_rem.len() != profile.l_rem
        || !proof
            .u_rem
            .iter()
            .chain(&proof.v_w)
            .chain(&proof.v_out)
            .chain(&proof.v_rem)
            .all(is_canonical_rq)
        || !proof.y_w.is_canonical()
        || !proof.y_out.is_canonical()
        || !proof.y_rem.is_canonical()
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"dct-u-rem", &proof.u_rem);
    let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
    let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
    let block_weights = op.build_block_weights_par(&rho_mcu, &rho_blk, threads);

    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let Some((s_out, sigma_out)) = verify_block_weighted_sc2_ext(
        &proof.sc2_out, &proof.nu_out, op.num_blocks, cfg.ell_w, &op.out_freq_weights,
        &rho_blk[..6], &block_weights, &tau_out, gamma_out, beta_out, tr,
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
    let Some((s_rem, sigma_rem)) = verify_block_weighted_sc2_ext(
        &proof.sc2_rem, &proof.nu_rem, op.num_blocks, cfg.ell_w, &op.rem_freq_weights,
        &rho_blk[..6], &block_weights, &tau_rem, gamma_rem, beta_rem, tr,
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

    let Some((e_final1, sigma_w)) = verify_sumcheck_ext(&proof.sc1, cfg.ell_v, tr) else {
        return false;
    };
    let s_off = op.eval_offset(&rho_mcu, &rho_blk);
    let q_val = op.eval_q_at(&rho_mcu, &rho_blk, &sigma_w, pw.m);
    let required = s_out.add(s_rem).sub(s_off);
    if proof.sc1.claim != required || q_val.mul(proof.y_w.ct()) != e_final1 {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"dct-v-w", &proof.v_w);
    absorb_rq_slice_labeled(tr, b"dct-y-w", &proof.y_w.c);
    absorb_rq_slice_labeled(tr, b"dct-v-out", &proof.v_out);
    absorb_rq_slice_labeled(tr, b"dct-y-out", &proof.y_out.c);
    absorb_rq_slice_labeled(tr, b"dct-v-rem", &proof.v_rem);
    absorb_rq_slice_labeled(tr, b"dct-y-rem", &proof.y_rem.c);
    let c_w = squeeze_stage1_challenges_labeled(tr, b"dct_c_w", pw.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"dct_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"dct_c_rem", pr.r);

    let rel0 = compile_dct_root_plain(
        profile, u_w, &proof.v_w, &proof.y_w, &sigma_w, &c_w, u_out, &proof.v_out, &proof.y_out,
        &sigma_out, eta_out, &c_out, &proof.u_rem, &proof.v_rem, &proof.y_rem, &sigma_rem,
        eta_rem, &c_rem, threads,
    );
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let Some((final_rel, _, term_token)) = verify_folds_derived_with_detailed_timings_and_cache(
        &profile.schedule, &rel0, &proof.folds, tr, PreAbsorbedRelation::new(stmt_digest, 1),
        None, threads,
    ) else {
        return false;
    };
    verify_terminal_derived_with_threads_and_cache(
        &final_rel, &profile.schedule.terminal, &proof.terminal, tr, term_token, None, threads,
    )
}

fn verify_dct_zk(
    profile: &DctProfile,
    op: &DctOp,
    tr: &mut Transcript,
    u_w: &[Rq],
    u_out: &[Rq],
    proof: &DctZkProof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    let cfg = &profile.root_cfg;
    let pw = &profile.in_commit.params;
    let po = &profile.out_commit.params;
    let pr = &profile.rem_params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_rem.len() != pr.kappa2
        || proof.u_alg.len() != cfg.kappa_alg
        || proof.v_w.len() != cfg.kappa_dw
        || proof.v_out.len() != cfg.kappa_dout
        || proof.v_rem.len() != cfg.kappa_drem
        || proof.nu_out_schnorr.z_nu.len() != HOP_COEFF_PLANES
        || proof.nu_rem_schnorr.z_nu.len() != profile.l_rem
        || !proof
            .u_rem
            .iter()
            .chain(&proof.u_alg)
            .chain(&proof.v_w)
            .chain(&proof.v_out)
            .chain(&proof.v_rem)
            .all(is_canonical_rq)
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"dct-zk-u-rem", &proof.u_rem);
    absorb_rq_slice_labeled(tr, b"dct-zk-u-alg", &proof.u_alg);
    let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
    let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);

    let tau_out = tr.challenge_vec_fq4(b"tau_out", cfg.ell_w);
    let gamma_out = tr.challenge_fq4(b"gamma_out");
    let beta_out = tr.challenge_fq4(b"beta_out");
    let Some(sc2_out_claim) =
        verify_masked_fused_range_cubic_ext(&proof.sc2_out, cfg.ell_w, HOP_COEFF_PLANES, tr)
    else {
        return false;
    };
    let sp = vtime::span("sc2_weights");
    let (a_out, b_out) = op.kron_nu_quad_coeffs(
        &op.out_freq_weights, &rho_mcu, &rho_blk, &tau_out, &sc2_out_claim.sigma, gamma_out,
        beta_out,
    );
    sp.stop();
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
    let sp = vtime::span("sc2_weights");
    let (a_rem, b_rem) = op.kron_nu_quad_coeffs(
        &op.rem_freq_weights, &rho_mcu, &rho_blk, &tau_rem, &sc2_rem_claim.sigma, gamma_rem,
        beta_rem,
    );
    sp.stop();
    let Some(nu_rem_claim) =
        verify_nu_bits_schnorr(&proof.nu_rem_schnorr, &a_rem, &b_rem, sc2_rem_claim.e_final, tr)
    else {
        return false;
    };

    let sp = vtime::span("eval_offset");
    let s_off = op.eval_offset(&rho_mcu, &rho_blk);
    sp.stop();
    let required = sc2_out_claim.s_rem_hat.add(sc2_rem_claim.s_rem_hat).sub(s_off);
    let Some(sc1_claim) = verify_masked_sc1_ext(&proof.sc1, cfg.ell_v, required, tr) else {
        return false;
    };
    let sp = vtime::span("eval_q");
    let q_val = op.eval_q_at(&rho_mcu, &rho_blk, &sc1_claim.sigma, pw.m);
    sp.stop();
    let sp = vtime::span("root");

    absorb_rq_slice_labeled(tr, b"dct-zk-v-w", &proof.v_w);
    absorb_rq_slice_labeled(tr, b"dct-zk-v-out", &proof.v_out);
    absorb_rq_slice_labeled(tr, b"dct-zk-v-rem", &proof.v_rem);
    let c_w = squeeze_stage1_challenges_labeled(tr, b"dct_c_w", pw.r);
    let c_out = squeeze_stage1_challenges_labeled(tr, b"dct_c_out", po.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"dct_c_rem", pr.r);

    let (rel0, norm0) = compile_dct_root_zk(
        profile, u_w, &proof.v_w, &sc1_claim.sigma, q_val, sc1_claim.rho, sc1_claim.e_final, &c_w,
        u_out, &proof.v_out, &sc2_out_claim.sigma, sc2_out_claim.rho, &nu_out_claim, &c_out,
        &proof.u_rem, &proof.v_rem, &sc2_rem_claim.sigma, sc2_rem_claim.rho, &nu_rem_claim, &c_rem,
        &proof.u_alg, threads,
    );
    sp.stop();

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    verify_folds_zk_derived_with_threads_and_cache(
        &profile.schedule, &rel0, &norm0, &proof.folds, &proof.terminal, tr,
        PreAbsorbedRelation::new(stmt_digest, 1), cache, threads,
    )
    .is_some()
}

#[cfg(test)]
#[path = "dct_tests.rs"]
mod tests;

#[cfg(test)]
mod transpose_tests {
    use super::*;

    #[test]
    fn transpose_32x32_pair_matches_64x64() {
        let mut cases = Vec::new();
        cases.push([0u64; D]);
        cases.push([u64::from(u32::MAX); D]);
        let mut diag = [0u64; D];
        for i in 0..D {
            diag[i] = 1u64 << (i % 32);
        }
        cases.push(diag);
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..32 {
            let mut m = [0u64; D];
            for v in &mut m {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *v = state & u64::from(u32::MAX);
            }
            cases.push(m);
        }
        for mat in cases {
            let mut ref_mat = mat;
            transpose_bit_matrix_64x64(&mut ref_mat);
            let mut lo = [0u32; 32];
            let mut hi = [0u32; 32];
            for f in 0..32 {
                lo[f] = mat[f] as u32;
                hi[f] = mat[32 + f] as u32;
            }
            transpose_bit_matrix_32x32(&mut lo);
            transpose_bit_matrix_32x32(&mut hi);
            for j in 0..32 {
                let got = u64::from(lo[j]) | (u64::from(hi[j]) << 32);
                assert_eq!(got, ref_mat[j], "bit plane {j} mismatch");
            }
            for j in 32..D {
                assert_eq!(ref_mat[j], 0, "upper bit plane {j} must be zero");
            }
        }
    }

    #[test]
    fn dct_sc1_accum_mcu_bytes_kernels_match_reference() {
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let naive = |eq_mcu: &[Fq4], bytes: &[u8]| -> Vec<Fq4> {
            let mut acc = vec![Fq4::ZERO; MCU_INPUT_LEN];
            for (m, &e) in eq_mcu.iter().enumerate() {
                let blk = &bytes[MCU_INPUT_LEN * m..MCU_INPUT_LEN * (m + 1)];
                for (a, &b) in acc.iter_mut().zip(blk) {
                    if b != 0 {
                        *a = a.add(e.mul_f(F::from_u64(u64::from(b))));
                    }
                }
            }
            acc
        };

        let mut xof = Shake256::new();
        xof.absorb(b"dct-sc1-accum-diff");

        // Cover odd counts, exact M_BLK=256 boundary, and > 2*M_BLK, plus all-max/zero/sparse.
        for &(n_mcus, mode) in &[
            (1usize, 0u8),
            (3, 1),
            (255, 2),
            (256, 3), // worst-case all-max (P - 1) * 255 * 256
            (257, 4), // sparse across block boundary
            (513, 3), // all-max across > 2 * M_BLK
            (300, 0), // random across M_BLK
        ] {
            let eq_mcu: Vec<Fq4> = match mode {
                1 => vec![Fq4::ZERO; n_mcus],
                3 => vec![top; n_mcus],
                _ => (0..n_mcus)
                    .map(|m| if m % 17 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                    .collect(),
            };
            let mut bytes = vec![0u8; n_mcus * MCU_INPUT_LEN];
            match mode {
                1 => {} // all zeros
                3 => bytes.fill(255),
                4 => {
                    for m in 0..n_mcus {
                        bytes[m * MCU_INPUT_LEN + ((m * 37) % MCU_INPUT_LEN)] = 255;
                        bytes[m * MCU_INPUT_LEN + ((m * 13 + 7) % MCU_INPUT_LEN)] = 1;
                    }
                }
                _ => {
                    xof.squeeze(&mut bytes);
                }
            }

            let expected = naive(&eq_mcu, &bytes);
            assert_eq!(
                accum_mcu_bytes_scalar(&eq_mcu, &bytes),
                expected,
                "scalar n={n_mcus} mode={mode}"
            );
            assert_eq!(
                accum_mcu_bytes(&eq_mcu, &bytes),
                expected,
                "dispatched n={n_mcus} mode={mode}"
            );

            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                // SAFETY: `ifma_allowed()` checked above.
                let got = unsafe { accum_mcu_bytes_ifma(&eq_mcu, &bytes) };
                assert_eq!(got, expected, "ifma n={n_mcus} mode={mode}");
            }

            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_allowed() {
                // SAFETY: `avx2_allowed()` checked above.
                let got = unsafe { accum_mcu_bytes_avx2(&eq_mcu, &bytes) };
                assert_eq!(got, expected, "avx2 n={n_mcus} mode={mode}");
            }

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                // SAFETY: NEON is mandatory on AArch64.
                let got = unsafe { accum_mcu_bytes_neon(&eq_mcu, &bytes) };
                assert_eq!(got, expected, "neon n={n_mcus} mode={mode}");
            }
        }
    }

    #[test]
    fn dct_build_block_weights_and_sc1_parallel_match_single_thread() {
        use crate::sumcheck_ext::prove_masked_sc1_source;

        let mut rng = Shake256Rng::from_seed(b"dct-sc1-par-diff", &[0x5Au8; 64]);

        // Exercise `eq_table_prefix_par` across mid-bit split with odd prefix length.
        let rho12: Vec<Fq4> = (0..12).map(|_| sample_fq4_from_rng(&mut rng)).collect();
        let full = eq_table_ext(&rho12);
        for &len in &[0usize, 1, 17, 255, 256, 257, 3001] {
            for &th in &[1usize, 3, 8] {
                assert_eq!(eq_table_prefix_par(&rho12, len, th), full[..len], "len={len} th={th}");
            }
        }

        // 512x384 => 768 MCUs => 2304 chunks => `next_pairs = 576 >= 512`, exercising parallel
        // `build_block_weights_par`, `materialize`, and `bind_dense_fused`.
        let (w, h) = (512usize, 384usize);
        let dct = DctDesc::from_quality(w, h, 75).unwrap();
        let out = HopCommitProfile::derive(w, h, true).unwrap();
        let op = DctOp::with_output(&dct, &out).unwrap();
        let rho_mcu: Vec<Fq4> = (0..op.ell_mcu).map(|_| sample_fq4_from_rng(&mut rng)).collect();
        let rho_blk: Vec<Fq4> = (0..MCU_BLK_VARS).map(|_| sample_fq4_from_rng(&mut rng)).collect();

        let bw_ref = op.build_block_weights(&rho_mcu, &rho_blk);
        for &th in &[1usize, 3, 8] {
            assert_eq!(op.build_block_weights_par(&rho_mcu, &rho_blk, th), bw_ref, "bw th={th}");
        }

        let n = op.num_mcus * MCU_INPUT_LEN;
        let bytes: Vec<u8> = (0..n + 137).map(|i| ((i * 53 + 11) & 0xff) as u8).collect();
        let ell = bytes.len().next_power_of_two().trailing_zeros() as usize;
        let mask = UniSumMask4::sample_uniform(&mut rng, ell);
        let delta = sample_fq4_from_rng(&mut rng);

        let mut tr1 = Transcript::new(b"dct-sc1-par-tr");
        let mut src1 = DctSc1Source::new(&op, &bytes, &rho_mcu, &rho_blk, ell, 1);
        let p1 = prove_masked_sc1_source(ell, &mut src1, &mask, delta, &mut tr1);
        assert_eq!(p1.q_t_eval, op.eval_q_at_mcu_major(&rho_mcu, &rho_blk, &p1.sigma));

        for &th in &[3usize, 8] {
            let mut tr = Transcript::new(b"dct-sc1-par-tr");
            let mut src = DctSc1Source::new(&op, &bytes, &rho_mcu, &rho_blk, ell, th);
            let p = prove_masked_sc1_source(ell, &mut src, &mask, delta, &mut tr);
            assert!(p.proof == p1.proof, "th={th} proof mismatch");
            assert_eq!(p.sigma, p1.sigma, "th={th} sigma mismatch");
            assert_eq!(
                (p.q_t_eval, p.v_eval, p.e_final),
                (p1.q_t_eval, p1.v_eval, p1.e_final),
                "th={th} finals mismatch"
            );
        }
    }

    #[test]
    fn pack_u32_planes_64_kernels_match_reference() {
        let mut xof = Shake256::new();
        xof.absorb(b"pack-u32-planes-64-diff");
        let naive = |vals: &[u32; 64], l: usize| -> Vec<u64> {
            let mut out = vec![0u64; l];
            for (off, &v) in vals.iter().enumerate() {
                for (b, w) in out.iter_mut().enumerate() {
                    *w |= u64::from((v >> b) & 1) << off;
                }
            }
            out
        };

        let mut cases = Vec::new();
        cases.push([0u32; 64]);
        cases.push([u32::MAX; 64]);
        let mut sparse = [0u32; 64];
        for i in 0..32 {
            sparse[i] = 1u32 << i;
            sparse[63 - i] |= 1u32 << (31 - i);
        }
        cases.push(sparse);
        for _ in 0..16 {
            let mut v = [0u32; 64];
            for x in &mut v {
                let mut raw = [0u8; 4];
                xof.squeeze(&mut raw);
                *x = u32::from_le_bytes(raw);
            }
            cases.push(v);
        }

        for vals in &cases {
            for &l in &[1usize, 7, 10, 11, 22, 31, 32] {
                let expected = naive(vals, l);
                let mut got = vec![0u64; l];
                pack_u32_planes_64_scalar(vals, &mut got);
                assert_eq!(got, expected, "scalar l={l}");

                got.fill(0);
                pack_u32_planes_64(vals, &mut got);
                assert_eq!(got, expected, "dispatched l={l}");

                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::avx512_allowed() {
                    got.fill(0);
                    // SAFETY: `avx512_allowed()` checked above.
                    unsafe { pack_u32_planes_64_avx512(vals, &mut got) };
                    assert_eq!(got, expected, "avx512 l={l}");
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_allowed() {
                    got.fill(0);
                    // SAFETY: `avx2_allowed()` checked above.
                    unsafe { pack_u32_planes_64_avx2(vals, &mut got) };
                    assert_eq!(got, expected, "avx2 l={l}");
                }

                #[cfg(target_arch = "aarch64")]
                {
                    got.fill(0);
                    // SAFETY: NEON is mandatory on AArch64.
                    unsafe { pack_u32_planes_64_neon(vals, &mut got) };
                    assert_eq!(got, expected, "neon l={l}");
                }
            }
        }
    }
}
