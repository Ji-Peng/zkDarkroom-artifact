//! Hop 3 publishing relations between a hidden 11-plane input coefficient commitment `u_{H-1}`
//! (`HopCommitProfile`) and a public canonical baseline 4:2:0 JPEG file `F_out`.
//!
//! Outside the proof, the verifier strictly parses and entropy-decodes `F_out` with `jpeg-ref`
//! ([`decode_canonical_baseline_jpeg`]), recovering public natural-order quantized coefficients
//! `c_out` and quantization tables `Q_out`. Because `c_out` is public, Hop 3 commits no output
//! `u_out`, emits no padded output claim, and requires no 11-plane Booleanity check on `c_out`.
//!
//! Supported publishing relations (non-ZK and ZK):
//! 1. **`D_div = 1` ([`Hop3SelDesc`], [`Hop3SelProfile`])**: exact equality (`Identity`),
//!    MCU-aligned crop (`Crop`), MCU-aligned solid-128 redaction (`Redact`), and block/MCU
//!    pixelation (`PixelateMcu`, `PixelateBlocks`). Single commitment `u_{H-1}` in the root
//!    relation, no remainder commitment, no `SC2`, and 4 ZK `ct_rows`.
//! 2. **`D_div > 1` ([`Hop3DivDesc`], [`Hop3DivProfile`])**: requantization (`Requantize`) and
//!    `2x` DCT-domain downscale (`Downscale2x`). Two commitments (`u_{H-1}` and weighted
//!    remainder `u_rem`), `SC2_rem` on `u_rem` only, and 12 ZK `ct_rows`.

use crate::bridge::Rq4;
use crate::challenge::{lane_honest_bounds, Challenge, CHALLENGE_OP_NORM_MAX};
use crate::compress::{
    absorb_rq_slice_labeled, build_root_witness_crop, combine_outer_w_evals,
    commit_i16_256_ntt_par, commit_w_hat_par, decompose_w_evals_balanced,
    squeeze_stage1_challenges_labeled, ProveError, BYTE_DIGITS, BYTE_LOG_BASE, DEFAULT_KAPPA_ALG,
    DEFAULT_KAPPA_BREM, DEFAULT_KAPPA_DREM, DEFAULT_KAPPA_DW, DEFAULT_KAPPA_REM, REM_Z_SPLIT_BASE,
    ROOT_BLIND_BITS,
};
use crate::decomp;
use crate::e2e;
use crate::fext::{Fq4, Fq4Acc};
use crate::vtime;
use crate::field::{F, P};
use crate::fold::{
    try_prove_folds_derived_with_detailed_timings, try_prove_folds_zk_derived_with_merge,
    try_prove_folds_zk_derived_with_threads, try_prove_terminal_derived_with_threads,
    verify_folds_zk_derived_with_merge, ZkProverMerge, ZkVerifierMerge, verify_folds_derived_with_detailed_timings_and_cache,
    verify_folds_zk_derived_with_threads_and_cache, verify_terminal_derived_with_threads_and_cache,
    FoldProveError, LevelProof, PreAbsorbedRelation, Schedule, TerminalProof, ZkIncomingNormSpec,
    ZkLevelProof, ZkNormMaskOpening, ZkTerminalProof, MAX_LEVEL_RANK, MAX_WITNESS_LEN,
};
use crate::greyhound;
use crate::hop2::{
    BlockAction, Hop2Error, Hop2SelOp, HopCommitProfile, SelShape, HopCommitment, COEFF_MAX, COEFF_MIN,
    COEFF_OFFSET, HOP_COEFF_PLANES, HOP_Z_SPLIT_BASE,
};
use crate::hop2_div::{DivSc1Source, Hop2DivDesc, OrientToneMap};
use crate::hop2_proof::{
    bump_rank_pub, ceil_isqrt_pub, exact_norm_num_vars_pub, hop_block_norm_sq_pub,
    push_hop_block_rows_pub, Hop2ProofSize,
};
use crate::profile::MsisInstance;
use crate::profile_builder::{msis_instance_passes, rem_layout_for_output};
use crate::rangeproof::{
    combine_folded_nu_evals, compact_planes_bout_fq4, nu_bits_schnorr_ct_rows,
    prove_nu_bits_schnorr, verify_nu_bits_schnorr, NuBitsSchnorrLinearClaim4, NuBitsSchnorrMask4,
    NuBitsSchnorrProof4,
};
use crate::rel::{
    derive_matrix_seed_256_ntt, derive_matrix_seed_ntt, fq4_limb_weights,
    gadget_weighted_packed_fq4_term, i64_to_f, is_canonical_rq, pack_fq4_scalars, packed_fq4_rings,
    CtRow, LinearRelation, LinearRow, MatrixDomain, PackedFq4GadgetSpec, PrgMatrixCache, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    eq_eval_ext, eq_table_ext, eval_freq_weights_at,
    prove_block_weighted_sc2_ext, prove_masked_block_weighted_sc2_ext,
    prove_masked_sc1_source, prove_sc1_fq4_tables_ext,
    sample_fq4_from_rng, verify_freq_weighted_sc2_ext, verify_masked_fused_range_cubic_ext,
    verify_masked_sc1_ext, verify_sumcheck_ext, CubicSumcheckProof4, CubicUniSumMask4,
    MaskedSc1Proof4, MaskedSc2Proof4, SumcheckProof4, Transcript, UniSumMask4,
};
#[cfg(test)]
use crate::sumcheck_ext::prove_masked_sc1_fq4_tables_ext;
use crate::xof::Shake256;
use crate::zk::{self, Shake256Rng, ZkRng};
#[cfg(test)]
use jpeg_ref::parse::Sampling;
#[cfg(test)]
use zkd_jpeg_core::write_baseline_jpeg_zigzag_with_metadata;
use zkd_jpeg_core::{
    crop_mcu, pixelate_blocks, pixelate_mcu, redact_mcu, weighted_planes_padded,
    write_baseline_jpeg_with_metadata, Coeffs, DownscaleOperator, JpegCoreError, McuRect,
    MetadataSegment, QuantTables, MCU_BLOCKS,
};

/// Re-export of the divisor-bearing descriptor (`Requantize`, `Downscale2x`) for Hop 3.
pub type Hop3DivDesc = Hop2DivDesc;

const PUB_JPEG_STMT_DOMAIN: &[u8] = b"zkdrk-pub-jpeg-stmt-v1";
const HOP3_SEL_DESC_DOMAIN: &[u8] = b"zkdrk-hop3-sel-desc-v1";
const HOP3_SEL_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop3-sel-v1";
const HOP3_SEL_ZK_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop3-sel-zk-v1";
const HOP3_SEL_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-hop3-sel-hedged-rng-v1";
const HOP3_SEL_PROFILE_SEED_DOMAIN: &[u8] = b"zkdrk-hop3-sel-profile-seed-v1";
const HOP3_SEL_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop3-sel-profile-digest-v1";

const HOP3_DIV_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop3-div-v1";
const HOP3_DIV_ZK_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop3-div-zk-v1";
const HOP3_DIV_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-hop3-div-hedged-rng-v1";
const HOP3_DIV_PROFILE_SEED_DOMAIN: &[u8] = b"zkdrk-hop3-div-profile-seed-v1";
const HOP3_DIV_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop3-div-profile-digest-v1";

const MAX_TUNED_RANK: usize = 64;
const BYTES_PER_RQ: usize = D * 8;
const BYTES_PER_FQ4: usize = 32;

/// Errors returned during Hop 3 JPEG decoding, descriptor validation, or profile derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hop3Error {
    /// Underlying `zkd-jpeg-core` error.
    JpegCore(JpegCoreError),
    /// Underlying `jpeg-ref` parser or entropy decoder error.
    JpegRef(String),
    /// Public JPEG violated the strict canonical baseline 4:2:0 JFIF profile.
    NonCanonicalJpeg(&'static str),
    /// Hop 2 commitment or descriptor error.
    Hop2(Hop2Error),
    /// Geometry or capacity mismatch.
    Geometry(&'static str),
    /// Profile derivation or MSIS gate failure.
    Profile(String),
}

impl From<JpegCoreError> for Hop3Error {
    fn from(e: JpegCoreError) -> Self {
        Self::JpegCore(e)
    }
}

impl From<Hop2Error> for Hop3Error {
    fn from(e: Hop2Error) -> Self {
        Self::Hop2(e)
    }
}

impl std::fmt::Display for Hop3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Hop3Error {}

/// Decoded and strictly validated public baseline JPEG payload extracted outside the proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPublicJpeg {
    pub coeffs: Coeffs,
    pub qtables: QuantTables,
    pub restart_interval: u16,
    pub metadata: Vec<MetadataSegment>,
    /// `H_FS("zkdrk-pub-jpeg-stmt-v1" || W || H || Q_out || c_out)` (`64 B`).
    pub statement_digest: [u8; 64],
}

/// Exact canonical SOI + JFIF 1.01 APP0 prefix (`20` bytes).
const CANONICAL_SOI_APP0: [u8; 20] = [
    0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00,
];

/// Exact canonical Annex K DHT segments (DC0, DC1, AC0, AC1) followed by the 4:2:0 SOS segment
/// (`33 + 33 + 183 + 183 + 14 = 446` bytes).
const CANONICAL_DHT_SOS: [u8; 446] = {
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
    };
    const fn copy_slice<const N: usize>(dst: &mut [u8; N], mut off: usize, src: &[u8]) -> usize {
        let mut i = 0;
        while i < src.len() {
            dst[off] = src[i];
            off += 1;
            i += 1;
        }
        off
    }
    const fn push_dht<const N: usize>(
        dst: &mut [u8; N],
        mut off: usize,
        tc_th: u8,
        bits: &[u8; 16],
        vals: &[u8],
    ) -> usize {
        let seg_len = (2 + 1 + 16 + vals.len()) as u16;
        let len_be = seg_len.to_be_bytes();
        off = copy_slice(dst, off, &[0xFF, 0xC4, len_be[0], len_be[1], tc_th]);
        off = copy_slice(dst, off, bits);
        copy_slice(dst, off, vals)
    }
    let mut out = [0u8; 446];
    let mut off = 0;
    off = push_dht(&mut out, off, 0x00, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS);
    off = push_dht(&mut out, off, 0x01, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS);
    off = push_dht(&mut out, off, 0x10, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
    off = push_dht(&mut out, off, 0x11, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS);
    off = copy_slice(
        &mut out,
        off,
        &[0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00],
    );
    assert!(off == 446);
    out
};

/// Length of the fixed canonical header suffix between metadata segments and ECS:
/// `DQT0 (69) + DQT1 (69) + SOF0 (19) + DHTx4 + SOS (446) = 603` bytes.
const CANONICAL_HEADER_SUFFIX_LEN: usize = 69 + 69 + 19 + 446;

/// Strictly parse and entropy-decode a public canonical baseline 4:2:0 JFIF JPEG using `jpeg-ref`.
///
/// Enforces in a single streaming pass (equivalent to checking exact equality with the canonical
/// baseline writer):
/// - exact `SOI || APP0 (JFIF 1.01)` prefix, optional ordered `APP1/APP2/APP13` metadata segments
///   (bound to the statement; an Exif or XMP orientation other than 1 is rejected, and ICC
///   profiles are bound but not interpreted),
///   `DQT 0` and `DQT 1` (`1..=255`), `SOF0` (8-bit, 4:2:0, IDs `(1,2,3)`, dimensions positive
///   multiples of 16), exact Annex K `DHT` segments, `SOS`, and trailing `EOI` with zero extra bytes;
/// - canonical single-pass entropy decode (only `0xFF 0x00` escapes, no restart markers, minimal
///   Annex K codes, no non-canonical trailing `ZRL`, exact `1`-bit padding to the final byte);
/// - all decoded quantized coefficients within `[-1024, 1023]` and AC within `[-1023, 1023]`.
pub fn decode_canonical_baseline_jpeg(jpeg_bytes: &[u8]) -> Result<DecodedPublicJpeg, Hop3Error> {
    decode_canonical_baseline_jpeg_par(jpeg_bytes, 1)
}

/// Like [`decode_canonical_baseline_jpeg`], using up to `threads` workers for the coefficient
/// tree hash. Output is strictly independent of `threads`.
pub fn decode_canonical_baseline_jpeg_par(
    jpeg_bytes: &[u8],
    threads: usize,
) -> Result<DecodedPublicJpeg, Hop3Error> {
    if jpeg_bytes.len() < CANONICAL_SOI_APP0.len() + CANONICAL_HEADER_SUFFIX_LEN + 2 {
        return Err(Hop3Error::NonCanonicalJpeg("JPEG truncated before canonical header"));
    }
    if jpeg_bytes[..CANONICAL_SOI_APP0.len()] != CANONICAL_SOI_APP0 {
        return Err(Hop3Error::NonCanonicalJpeg("non-canonical SOI or JFIF APP0 header"));
    }
    let (metadata, hdr_start) = extract_metadata_with_end(jpeg_bytes)?;
    let ecs_start = hdr_start
        .checked_add(CANONICAL_HEADER_SUFFIX_LEN)
        .ok_or(Hop3Error::NonCanonicalJpeg("header length overflow"))?;
    if ecs_start + 2 > jpeg_bytes.len() {
        return Err(Hop3Error::NonCanonicalJpeg("JPEG truncated in canonical header"));
    }
    let hdr = &jpeg_bytes[hdr_start..ecs_start];

    // DQT 0 (bytes 0..69) and DQT 1 (bytes 69..138).
    if hdr[0..5] != [0xFF, 0xDB, 0x00, 0x43, 0x00]
        || hdr[69..74] != [0xFF, 0xDB, 0x00, 0x43, 0x01]
    {
        return Err(Hop3Error::NonCanonicalJpeg("non-canonical DQT segments"));
    }
    let mut dqt0_zz = [0u16; 64];
    let mut dqt1_zz = [0u16; 64];
    for i in 0..64 {
        dqt0_zz[i] = u16::from(hdr[5 + i]);
        dqt1_zz[i] = u16::from(hdr[74 + i]);
    }
    let qtables = QuantTables::from_zigzag(dqt0_zz, dqt1_zz)?;

    // SOF0 (bytes 138..157).
    if hdr[138..143] != [0xFF, 0xC0, 0x00, 0x11, 0x08]
        || hdr[147..157] != [0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]
    {
        return Err(Hop3Error::NonCanonicalJpeg("SOF0 is not canonical 8-bit 4:2:0 YCbCr"));
    }
    let height = usize::from(u16::from_be_bytes([hdr[143], hdr[144]]));
    let width = usize::from(u16::from_be_bytes([hdr[145], hdr[146]]));
    let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;

    // Exact Annex K DHT segments (DC0, DC1, AC0, AC1) and SOS (bytes 157..603).
    if hdr[157..CANONICAL_HEADER_SUFFIX_LEN] != CANONICAL_DHT_SOS {
        return Err(Hop3Error::NonCanonicalJpeg("non-canonical DHT or SOS header"));
    }

    // Exact EOI trailer with zero trailing bytes.
    let ecs_end = jpeg_bytes.len() - 2;
    if jpeg_bytes[ecs_end..] != [0xFF, 0xD9] {
        return Err(Hop3Error::NonCanonicalJpeg("missing or non-canonical EOI trailer"));
    }

    let sp = vtime::span("jpeg_entropy");
    let blocks = jpeg_ref::entropy::decode_canonical_annex_k_ecs_natural(
        &jpeg_bytes[ecs_start..ecs_end],
        mcu_cols * mcu_rows,
        COEFF_MIN,
        COEFF_MAX,
    )
    .map_err(|e| match e {
        jpeg_ref::entropy::CanonicalNaturalError::Jpeg(je) => Hop3Error::JpegRef(je.to_string()),
        jpeg_ref::entropy::CanonicalNaturalError::DcOutOfRange { block_index, value } => {
            Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                index: block_index * D,
                value,
            })
        }
    })?;
    sp.stop();

    let coeffs = Coeffs::new(width, height, blocks)?;

    let sp = vtime::span("jpeg_digest");
    let statement_digest = compute_pub_jpeg_statement_digest_par(&coeffs, &qtables, &metadata, threads);
    sp.stop();
    Ok(DecodedPublicJpeg {
        coeffs,
        qtables,
        restart_interval: 0,
        metadata,
        statement_digest,
    })
}

/// Reference implementation of [`decode_canonical_baseline_jpeg`] using full re-encode comparison.
#[cfg(test)]
fn decode_canonical_baseline_jpeg_ref(jpeg_bytes: &[u8]) -> Result<DecodedPublicJpeg, Hop3Error> {
    let parsed = jpeg_ref::parse::parse_jpeg(jpeg_bytes)
        .map_err(|e| Hop3Error::JpegRef(e.to_string()))?;

    if parsed.restart_interval != 0 {
        return Err(Hop3Error::NonCanonicalJpeg("restart interval must be zero"));
    }
    if !parsed.saw_jfif {
        return Err(Hop3Error::NonCanonicalJpeg("missing JFIF APP0 header"));
    }
    if parsed.trailing_bytes != 0 {
        return Err(Hop3Error::NonCanonicalJpeg("non-zero trailing bytes after EOI"));
    }
    if !parsed.is_pure_annex_k() {
        return Err(Hop3Error::NonCanonicalJpeg("Huffman tables are not pure Annex K"));
    }
    let sof = &parsed.sof;
    if sof.precision != 8
        || sof.sampling != Sampling::Yuv420
        || sof.components.len() != 3
        || (sof.components[0].id, sof.components[0].h_sampling, sof.components[0].v_sampling, sof.components[0].quant_table_id)
            != (1, 2, 2, 0)
        || (sof.components[1].id, sof.components[1].h_sampling, sof.components[1].v_sampling, sof.components[1].quant_table_id)
            != (2, 1, 1, 1)
        || (sof.components[2].id, sof.components[2].h_sampling, sof.components[2].v_sampling, sof.components[2].quant_table_id)
            != (3, 1, 1, 1)
    {
        return Err(Hop3Error::NonCanonicalJpeg("SOF0 is not canonical 8-bit 4:2:0 YCbCr"));
    }
    let (Some(dqt0), Some(dqt1)) = (&parsed.dqt[0], &parsed.dqt[1]) else {
        return Err(Hop3Error::NonCanonicalJpeg("missing DQT 0 or DQT 1"));
    };
    if parsed.dqt[2].is_some() || parsed.dqt[3].is_some() {
        return Err(Hop3Error::NonCanonicalJpeg("unexpected extra DQT tables"));
    }
    let qtables = QuantTables::from_zigzag(dqt0.values_zigzag, dqt1.values_zigzag)?;

    let width = usize::from(sof.width);
    let height = usize::from(sof.height);
    Coeffs::validate_dimensions(width, height)?;

    let decoded = jpeg_ref::entropy::decode_ecs_blocks(jpeg_bytes, &parsed)
        .map_err(|e| Hop3Error::JpegRef(e.to_string()))?;
    let coeffs = Coeffs::from_zigzag_blocks(width, height, &decoded.blocks)?;
    for (blk_idx, blk) in coeffs.blocks.iter().enumerate() {
        if !(COEFF_MIN..=COEFF_MAX).contains(&blk[0]) {
            return Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                index: blk_idx * D,
                value: blk[0],
            }));
        }
        for (f, &ac) in blk.iter().enumerate().skip(1) {
            if ac.unsigned_abs() > 1023 {
                return Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                    index: blk_idx * D + f,
                    value: ac,
                }));
            }
        }
    }

    let (metadata, _) = extract_metadata_with_end(jpeg_bytes)?;
    let canonical = write_baseline_jpeg_zigzag_with_metadata(
        width,
        height,
        &decoded.blocks,
        &qtables,
        &metadata,
    )?;
    if canonical != jpeg_bytes {
        return Err(Hop3Error::NonCanonicalJpeg("JPEG bytes differ from canonical encoding"));
    }
    let statement_digest = compute_pub_jpeg_statement_digest(&coeffs, &qtables, &metadata);
    Ok(DecodedPublicJpeg {
        coeffs,
        qtables,
        restart_interval: parsed.restart_interval,
        metadata,
        statement_digest,
    })
}

fn extract_metadata_with_end(bytes: &[u8]) -> Result<(Vec<MetadataSegment>, usize), Hop3Error> {
    let mut metadata = Vec::new();
    // Canonical APP0 occupies the first 20 bytes, including SOI.
    let mut pos = CANONICAL_SOI_APP0.len();
    while bytes.get(pos) == Some(&0xff) {
        let Some(&marker) = bytes.get(pos + 1) else { break };
        if !matches!(marker, 0xe1 | 0xe2 | 0xed) { break; }
        let len_bytes = bytes.get(pos + 2..pos + 4).ok_or(Hop3Error::NonCanonicalJpeg("truncated metadata"))?;
        let len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
        if len < 2 { return Err(Hop3Error::NonCanonicalJpeg("invalid metadata length")); }
        let end = pos.checked_add(2 + len).ok_or(Hop3Error::NonCanonicalJpeg("invalid metadata length"))?;
        let payload = bytes.get(pos + 4..end).ok_or(Hop3Error::NonCanonicalJpeg("truncated metadata"))?;
        // A viewer would apply an Exif or XMP orientation that no public descriptor states.
        if !zkd_jpeg_core::metadata_orientation_is_identity(marker - 0xe0, payload) {
            return Err(Hop3Error::NonCanonicalJpeg("metadata sets a non-identity display orientation"));
        }
        metadata.push(MetadataSegment { marker: marker - 0xe0, payload: payload.to_vec() });
        pos = end;
    }
    Ok((metadata, pos))
}

const PUB_JPEG_COEFF_TREE_DOMAIN: &[u8] = b"zkdrk-pub-jpeg-coeffs-v1";

#[cfg(test)]
fn compute_pub_jpeg_statement_digest_ref(
    coeffs: &Coeffs,
    qtables: &QuantTables,
    metadata: &[MetadataSegment],
) -> [u8; 64] {
    let mut xof = Shake256::new();
    xof.absorb(PUB_JPEG_STMT_DOMAIN);
    xof.absorb(&(coeffs.width as u64).to_le_bytes());
    xof.absorb(&(coeffs.height as u64).to_le_bytes());
    for &v in &qtables.luma {
        xof.absorb(&v.to_le_bytes());
    }
    for &v in &qtables.chroma {
        xof.absorb(&v.to_le_bytes());
    }
    let mut coeff_bytes = Vec::with_capacity(coeffs.blocks.len() * 128);
    for blk in &coeffs.blocks {
        for &c in blk {
            coeff_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let coeff_digest = crate::xof::shake256_tree_hash::<64>(PUB_JPEG_COEFF_TREE_DOMAIN, &coeff_bytes, 1);
    xof.absorb(&coeff_digest);
    if !metadata.is_empty() {
        xof.absorb(b"zkdrk-jpeg-metadata-v1");
        xof.absorb(&(metadata.len() as u64).to_le_bytes());
        for segment in metadata {
            xof.absorb(&[segment.marker]);
            xof.absorb(&(segment.payload.len() as u64).to_le_bytes());
            xof.absorb(&segment.payload);
        }
    }
    let mut out = [0u8; 64];
    xof.squeeze(&mut out);
    out
}

#[cfg(test)]
fn compute_pub_jpeg_statement_digest(
    coeffs: &Coeffs,
    qtables: &QuantTables,
    metadata: &[MetadataSegment],
) -> [u8; 64] {
    compute_pub_jpeg_statement_digest_par(coeffs, qtables, metadata, 1)
}

fn compute_pub_jpeg_statement_digest_par(
    coeffs: &Coeffs,
    qtables: &QuantTables,
    metadata: &[MetadataSegment],
    threads: usize,
) -> [u8; 64] {
    let mut xof = Shake256::new();
    const HDR_LEN: usize = PUB_JPEG_STMT_DOMAIN.len() + 8 + 8 + 64 * 2 + 64 * 2;
    let mut hdr = [0u8; HDR_LEN];
    let dom_end = PUB_JPEG_STMT_DOMAIN.len();
    hdr[..dom_end].copy_from_slice(PUB_JPEG_STMT_DOMAIN);
    hdr[dom_end..dom_end + 8].copy_from_slice(&(coeffs.width as u64).to_le_bytes());
    hdr[dom_end + 8..dom_end + 16].copy_from_slice(&(coeffs.height as u64).to_le_bytes());
    let mut off = dom_end + 16;
    for &v in &qtables.luma {
        hdr[off..off + 2].copy_from_slice(&v.to_le_bytes());
        off += 2;
    }
    for &v in &qtables.chroma {
        hdr[off..off + 2].copy_from_slice(&v.to_le_bytes());
        off += 2;
    }
    debug_assert_eq!(off, HDR_LEN);
    xof.absorb(&hdr);

    #[cfg(target_endian = "little")]
    let coeff_digest = {
        const _: () = {
            assert!(core::mem::size_of::<[i16; 64]>() == 128);
            assert!(core::mem::align_of::<[i16; 64]>() == 2);
        };
        // SAFETY: `[i16; 64]` has size 128, alignment 2, and zero padding bytes; on little-endian
        // targets its contiguous memory layout matches concatenating `c.to_le_bytes()` across
        // blocks and natural-order frequencies.
        let coeff_bytes = unsafe {
            core::slice::from_raw_parts(
                coeffs.blocks.as_ptr().cast::<u8>(),
                coeffs.blocks.len() * core::mem::size_of::<[i16; 64]>(),
            )
        };
        crate::xof::shake256_tree_hash::<64>(PUB_JPEG_COEFF_TREE_DOMAIN, coeff_bytes, threads)
    };
    #[cfg(not(target_endian = "little"))]
    let coeff_digest = {
        let mut coeff_bytes = Vec::with_capacity(coeffs.blocks.len() * 128);
        for blk in &coeffs.blocks {
            for &c in blk {
                coeff_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        crate::xof::shake256_tree_hash::<64>(PUB_JPEG_COEFF_TREE_DOMAIN, &coeff_bytes, threads)
    };
    xof.absorb(&coeff_digest);

    if !metadata.is_empty() {
        xof.absorb(b"zkdrk-jpeg-metadata-v1");
        xof.absorb(&(metadata.len() as u64).to_le_bytes());
        for segment in metadata {
            let mut seg_hdr = [0u8; 9];
            seg_hdr[0] = segment.marker;
            seg_hdr[1..9].copy_from_slice(&(segment.payload.len() as u64).to_le_bytes());
            xof.absorb(&seg_hdr);
            xof.absorb(&segment.payload);
        }
    }
    let mut out = [0u8; 64];
    xof.squeeze(&mut out);
    out
}

#[inline]
fn eta_pow_10(eta: Fq4) -> Fq4 {
    let e2 = eta.square();
    let e4 = e2.square();
    let e8 = e4.square();
    e8.mul(e2)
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

// ================================================================================================
// Part 1: D_div = 1 Publishing Relation (Identity, Crop, Redact, Pixelate -> Public JPEG)
// ================================================================================================

/// Public descriptor for a `D_div = 1` Hop 3 publishing relation (no remainder planes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hop3SelDesc {
    /// Exact equality `c_out == c_in`.
    Identity { width: usize, height: usize, qtables: QuantTables },
    /// MCU-aligned crop (`zkd_jpeg_core::crop_mcu`).
    Crop { in_width: usize, in_height: usize, rect: McuRect, qtables: QuantTables },
    /// MCU-aligned solid-128 redaction (`zkd_jpeg_core::redact_mcu`).
    Redact { width: usize, height: usize, boxes: Vec<McuRect>, qtables: QuantTables },
    /// MCU-box pixelation (`zkd_jpeg_core::pixelate_mcu`).
    PixelateMcu { width: usize, height: usize, boxes: Vec<McuRect>, qtables: QuantTables },
    /// Arbitrary `8x8` block-mask pixelation (`zkd_jpeg_core::pixelate_blocks`).
    PixelateBlocks { width: usize, height: usize, block_mask: Vec<bool>, qtables: QuantTables },
}

impl Hop3SelDesc {
    #[inline]
    pub const fn edit_mode_tag(&self) -> u8 {
        match self {
            Self::Identity { .. } => 0,
            Self::Crop { .. } => 1,
            Self::Redact { .. } => 2,
            Self::PixelateMcu { .. } => 3,
            Self::PixelateBlocks { .. } => 4,
        }
    }

    #[inline]
    pub const fn in_dims(&self) -> (usize, usize) {
        match self {
            Self::Crop { in_width, in_height, .. } => (*in_width, *in_height),
            Self::Identity { width, height, .. }
            | Self::Redact { width, height, .. }
            | Self::PixelateMcu { width, height, .. }
            | Self::PixelateBlocks { width, height, .. } => (*width, *height),
        }
    }

    #[inline]
    pub const fn out_dims(&self) -> (usize, usize) {
        match self {
            Self::Crop { rect, .. } => (rect.mcu_w * 16, rect.mcu_h * 16),
            Self::Identity { width, height, .. }
            | Self::Redact { width, height, .. }
            | Self::PixelateMcu { width, height, .. }
            | Self::PixelateBlocks { width, height, .. } => (*width, *height),
        }
    }

    #[inline]
    pub fn qtables(&self) -> &QuantTables {
        match self {
            Self::Identity { qtables, .. }
            | Self::Crop { qtables, .. }
            | Self::Redact { qtables, .. }
            | Self::PixelateMcu { qtables, .. }
            | Self::PixelateBlocks { qtables, .. } => qtables,
        }
    }

    pub fn validate(&self) -> Result<(), Hop3Error> {
        let (in_w, in_h) = self.in_dims();
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(in_w, in_h)?;
        self.qtables().validate()?;
        match self {
            Self::Identity { .. } => {}
            Self::Crop { rect, .. } => {
                rect.validate(mcu_cols, mcu_rows)?;
                let (ow, oh) = self.out_dims();
                Coeffs::validate_dimensions(ow, oh)?;
            }
            Self::Redact { boxes, .. } | Self::PixelateMcu { boxes, .. } => {
                for b in boxes {
                    b.validate(mcu_cols, mcu_rows)?;
                }
            }
            Self::PixelateBlocks { block_mask, .. } => {
                if block_mask.len() != mcu_cols * mcu_rows * MCU_BLOCKS {
                    return Err(Hop3Error::Hop2(Hop2Error::Descriptor(
                        "block_mask length does not match block count",
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(200);
        out.extend_from_slice(HOP3_SEL_DESC_DOMAIN);
        out.push(self.edit_mode_tag());
        let (in_w, in_h) = self.in_dims();
        out.extend_from_slice(&(in_w as u64).to_le_bytes());
        out.extend_from_slice(&(in_h as u64).to_le_bytes());
        for &v in &self.qtables().luma {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.qtables().chroma {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let enc_rect = |buf: &mut Vec<u8>, r: McuRect| {
            for v in [r.mcu_x, r.mcu_y, r.mcu_w, r.mcu_h] {
                buf.extend_from_slice(&(v as u64).to_le_bytes());
            }
        };
        match self {
            Self::Identity { .. } => {}
            Self::Crop { rect, .. } => enc_rect(&mut out, *rect),
            Self::Redact { boxes, .. } | Self::PixelateMcu { boxes, .. } => {
                out.extend_from_slice(&(boxes.len() as u64).to_le_bytes());
                for &r in boxes {
                    enc_rect(&mut out, r);
                }
            }
            Self::PixelateBlocks { block_mask, .. } => {
                out.extend_from_slice(&(block_mask.len() as u64).to_le_bytes());
                let n_bytes = block_mask.len().div_ceil(8);
                let start = out.len();
                out.resize(start + n_bytes, 0);
                for (i, &bit) in block_mask.iter().enumerate() {
                    if bit {
                        out[start + i / 8] |= 1u8 << (i % 8);
                    }
                }
            }
        }
        out
    }

    pub fn apply(&self, src: &Coeffs) -> Result<Coeffs, Hop3Error> {
        self.validate()?;
        let (in_w, in_h) = self.in_dims();
        if src.width != in_w || src.height != in_h {
            return Err(Hop3Error::Geometry("input Coeffs dimensions do not match descriptor"));
        }
        let out = match self {
            Self::Identity { .. } => src.clone(),
            Self::Crop { rect, .. } => crop_mcu(src, *rect)?,
            Self::Redact { boxes, .. } => redact_mcu(src, boxes)?,
            Self::PixelateMcu { boxes, .. } => pixelate_mcu(src, boxes)?,
            Self::PixelateBlocks { block_mask, .. } => pixelate_blocks(src, block_mask)?,
        };
        Ok(out)
    }
}

/// Compiled `D_div = 1` Hop 3 operator (reusing [`Hop2SelOp`]'s block-factored algebra).
#[derive(Clone, Debug)]
pub struct Hop3SelOp {
    pub sel: Hop2SelOp,
    pub ell_out: usize,
    pub qtables: QuantTables,
}

impl Hop3SelOp {
    pub fn new(desc: &Hop3SelDesc, in_commit: &HopCommitProfile) -> Result<Self, Hop3Error> {
        desc.validate()?;
        let (in_width, in_height) = desc.in_dims();
        let (out_width, out_height) = desc.out_dims();
        if in_commit.width != in_width || in_commit.height != in_height {
            return Err(Hop3Error::Geometry("descriptor input dims do not match input commitment"));
        }
        let in_mcu_cols = in_width / 16;
        let in_mcu_rows = in_height / 16;
        let out_mcu_cols = out_width / 16;
        let out_mcu_rows = out_height / 16;
        let in_blocks = in_mcu_cols * in_mcu_rows * MCU_BLOCKS;
        let out_blocks = out_mcu_cols * out_mcu_rows * MCU_BLOCKS;

        let actions = match desc {
            Hop3SelDesc::Identity { .. } => (0..out_blocks).map(BlockAction::Copy).collect(),
            Hop3SelDesc::Crop { rect, .. } => {
                let mut acts = Vec::with_capacity(out_blocks);
                for omr in 0..rect.mcu_h {
                    let smr = rect.mcu_y + omr;
                    for omc in 0..rect.mcu_w {
                        let smc = rect.mcu_x + omc;
                        let src_base = (smr * in_mcu_cols + smc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            acts.push(BlockAction::Copy(src_base + b));
                        }
                    }
                }
                acts
            }
            Hop3SelDesc::Redact { boxes, .. } => {
                let mut acts = Vec::with_capacity(out_blocks);
                for mr in 0..in_mcu_rows {
                    for mc in 0..in_mcu_cols {
                        let covered = boxes.iter().any(|r| r.contains(mr, mc));
                        let base = (mr * in_mcu_cols + mc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            acts.push(if covered {
                                BlockAction::ZeroAll
                            } else {
                                BlockAction::Copy(base + b)
                            });
                        }
                    }
                }
                acts
            }
            Hop3SelDesc::PixelateMcu { boxes, .. } => {
                let mut acts = Vec::with_capacity(out_blocks);
                for mr in 0..in_mcu_rows {
                    for mc in 0..in_mcu_cols {
                        let covered = boxes.iter().any(|r| r.contains(mr, mc));
                        let base = (mr * in_mcu_cols + mc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            acts.push(if covered {
                                BlockAction::KeepDcZeroAc(base + b)
                            } else {
                                BlockAction::Copy(base + b)
                            });
                        }
                    }
                }
                acts
            }
            Hop3SelDesc::PixelateBlocks { block_mask, .. } => block_mask
                .iter()
                .enumerate()
                .map(|(blk, &sel)| {
                    if sel {
                        BlockAction::KeepDcZeroAc(blk)
                    } else {
                        BlockAction::Copy(blk)
                    }
                })
                .collect(),
        };

        let shape = match desc {
            Hop3SelDesc::Identity { .. } => SelShape::Identity,
            Hop3SelDesc::Crop { rect, .. } => SelShape::Crop { rect: *rect, in_mcu_cols },
            Hop3SelDesc::Redact { boxes, .. } => {
                SelShape::Boxes { boxes: boxes.clone(), mcu_cols: in_mcu_cols, mcu_rows: in_mcu_rows, keep_dc: false }
            }
            Hop3SelDesc::PixelateMcu { boxes, .. } => {
                SelShape::Boxes { boxes: boxes.clone(), mcu_cols: in_mcu_cols, mcu_rows: in_mcu_rows, keep_dc: true }
            }
            Hop3SelDesc::PixelateBlocks { .. } => SelShape::Blocks,
        };
        let ell_out = (out_blocks * D).next_power_of_two().trailing_zeros() as usize;
        let sel = Hop2SelOp {
            in_width,
            in_height,
            out_width,
            out_height,
            in_blocks,
            out_blocks,
            edit_mode_tag: desc.edit_mode_tag(),
            actions,
            shape,
            encoding: desc.encode(),
        };
        Ok(Self { sel, ell_out, qtables: desc.qtables().clone() })
    }
}

/// Root configuration for a `D_div = 1` Hop 3 publishing relation (single commitment `u_{H-1}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop3SelRootConfig {
    pub kappa_din: usize,
    pub kappa_alg: usize,
    pub split_base_in: i64,
    pub beta_0: u64,
    pub ell_in: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
    pub seed_din: u64,
    pub seed_din_256: [u8; 32],
    pub seed_din_blind_256: [u8; 32],
    pub seed_dalg_256: [u8; 32],
    pub seed_dalg_blind_256: [u8; 32],
}

/// Deterministic ring-element offsets inside the `D_div = 1` Hop 3 root witness `Y_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop3SelRootLayout {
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
    pub ell_in: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
}

impl Hop3SelRootLayout {
    pub fn compute(
        in_commit: &HopCommitProfile,
        kappa_din: usize,
        kappa_alg: usize,
    ) -> Option<Self> {
        let zk = in_commit.zk;
        let pi = &in_commit.params;
        if !pi.m.is_power_of_two()
            || pi.r == 0
            || pi.kappa == 0
            || pi.kappa > MAX_LEVEL_RANK
            || pi.kappa2 == 0
            || pi.kappa2 > MAX_LEVEL_RANK
            || kappa_din == 0
            || kappa_din > MAX_LEVEL_RANK
            || (zk && (kappa_alg == 0 || kappa_alg > MAX_LEVEL_RANK))
        {
            return None;
        }
        let ell_in = in_commit.ell_plane();
        let in_t_len = BYTE_DIGITS * pi.kappa * pi.r;
        let in_w_len = 4 * BYTE_DIGITS * pi.r;
        let m_in_blind = if zk { zk::cam_blind_cols(pi.kappa2) } else { 0 };
        let m_vin_blind = if zk { zk::crt_blind_cols(kappa_din, ROOT_BLIND_BITS) } else { 0 };

        let in_t_off = 0usize;
        let in_w_off = in_t_off + in_t_len;
        let in_z0_off = in_w_off + in_w_len;
        let in_z1_off = in_z0_off + pi.m;
        let r_in_off = in_z1_off + pi.m;
        let r_vin_off = r_in_off + m_in_blind;
        let after_in = r_vin_off + m_vin_blind;

        if !zk {
            if after_in > MAX_WITNESS_LEN {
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
                m_alg_off: after_in,
                sc1_mask_scalars: 0,
                norm0_mask_scalars: 0,
                k_alg: 0,
                m_alg_rings: 0,
                m_alg_hat_len: 0,
                r_alg_off: after_in,
                m_alg_blind: 0,
                x_slack_off: after_in,
                num_vars: after_in,
                ell_in,
                ell_norm_0: 0,
                zk: false,
            });
        }

        let sc1_mask_scalars = 1 + 2 * ell_in;
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, ROOT_BLIND_BITS);
        let base_n0 = after_in + m_alg_blind + 1;

        let mut ell = exact_norm_num_vars_pub(base_n0);
        let (ell_norm_0, norm0_mask_scalars, k_alg, m_alg_rings, m_alg_hat_len, num_vars) = loop {
            if ell >= usize::BITS as usize {
                return None;
            }
            let norm0_scalars = 4 + 3 * ell;
            let k_alg = sc1_mask_scalars + norm0_scalars;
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

        let m_alg_off = after_in;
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
            ell_in,
            ell_norm_0,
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
}

fn hop3_sel_root_beta0(in_commit: &HopCommitProfile, lay: &Hop3SelRootLayout) -> u64 {
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    let per_coeff_sq = ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs;

    let mut total_sq = hop_block_norm_sq_pub(
        &in_commit.params,
        HOP_Z_SPLIT_BASE,
        lay.m_in_blind,
        lay.m_vin_blind,
        per_coeff_sq,
    );
    if lay.zk {
        let m_alg_sq = (lay.m_alg_rings as u128) * (D as u128) * per_coeff_sq;
        let half_alg = 1u128 << (ROOT_BLIND_BITS - 1);
        let r_alg_sq = (lay.m_alg_blind as u128) * (D as u128) * half_alg * half_alg;
        total_sq += m_alg_sq + r_alg_sq;
    }
    ceil_isqrt_pub(total_sq) as u64
}

#[derive(Clone)]
enum Hop3SchedDesign {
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

fn build_hop3_schedule(
    design: &Hop3SchedDesign,
    edit_seed: &[u8; 32],
    n_0: usize,
    beta_0: u64,
) -> Option<Schedule> {
    match design {
        Hop3SchedDesign::NonZk { levels, r_term, kappa_term } => {
            Schedule::try_nonzk_from_design(edit_seed, n_0, beta_0, levels, *r_term, *kappa_term)
        }
        Hop3SchedDesign::Zk { r_sched, ranks, kappa_term, kappa_mu } => {
            Schedule::try_zk_6level(n_0, beta_0, edit_seed, *r_sched, *ranks, *kappa_term, *kappa_mu)
        }
    }
}

fn optimise_hop3_arities(
    design: &mut Hop3SchedDesign,
    edit_seed: &[u8; 32],
    num_vars: usize,
    beta_0: u64,
    ell_norm_0: usize,
    zk: bool,
) -> Result<(), Hop3Error> {
    let mut ar: Vec<usize> = match design {
        Hop3SchedDesign::NonZk { levels, .. } => levels.iter().map(|l| l.0).collect(),
        Hop3SchedDesign::Zk { r_sched, .. } => r_sched.to_vec(),
    };
    let set_ar = |d: &Hop3SchedDesign, a: &[usize]| -> Hop3SchedDesign {
        match d {
            Hop3SchedDesign::NonZk { levels, r_term, kappa_term } => Hop3SchedDesign::NonZk {
                levels: levels
                    .iter()
                    .zip(a)
                    .map(|(&(_, ka, kb, kd, _), &r)| (r, ka, kb, kd, if r >= 7 { 2048 } else { 1024 }))
                    .collect(),
                r_term: *r_term,
                kappa_term: *kappa_term,
            },
            Hop3SchedDesign::Zk { ranks, kappa_term, kappa_mu, .. } => {
                let mut rs = [0usize; 6];
                rs.copy_from_slice(a);
                Hop3SchedDesign::Zk {
                    r_sched: rs,
                    ranks: *ranks,
                    kappa_term: *kappa_term,
                    kappa_mu: *kappa_mu,
                }
            }
        }
    };
    let template = match build_hop3_schedule(design, edit_seed, num_vars, beta_0) {
        Some(t) => t,
        None => {
            let mut found = None;
            for r in 2..=64usize {
                let mut cand = ar.clone();
                cand[0] = r;
                let trial = set_ar(design, &cand);
                if let Some(t) = build_hop3_schedule(&trial, edit_seed, num_vars, beta_0) {
                    found = Some((cand, t));
                    break;
                }
            }
            let (cand, t) =
                found.ok_or_else(|| Hop3Error::Profile("no valid Hop 3 fold schedule".into()))?;
            ar = cand;
            *design = set_ar(design, &ar);
            t
        }
    };
    let eval = |a: &[usize]| -> Option<usize> {
        let shapes: Vec<(usize, Option<i64>)> =
            a.iter().map(|&r| (r, (!zk).then_some(if r >= 7 { 2048 } else { 1024 }))).collect();
        let s = template.with_level_shapes(&shapes, num_vars, beta_0)?;
        if zk {
            s.checked_zk_expected_stage2_bytes(num_vars, beta_0, ell_norm_0)
        } else {
            s.checked_expected_stage2_bytes(num_vars, beta_0)
        }
    };
    let mut best =
        eval(&ar).ok_or_else(|| Hop3Error::Profile("invalid Hop 3 stage2 bytes".into()))?;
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

fn push_schedule_msis_instances(
    out: &mut Vec<MsisInstance>,
    schedule: &Schedule,
    num_vars: usize,
    beta_0: u64,
    zk: bool,
) {
    let op = CHALLENGE_OP_NORM_MAX as f64;
    let s_jl = if zk { 1.0 } else { (128.0f64 / 27.37f64).sqrt() };
    if zk {
        let mut n_cur = num_vars;
        let mut beta_cur = beta_0;
        for (idx, lvl) in schedule.levels.iter().enumerate() {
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
        let zt = schedule.zk_terminal.as_ref().unwrap();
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
        let mut n_cur = num_vars;
        let mut beta_cur = beta_0;
        for (idx, lvl) in schedule.levels.iter().enumerate() {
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
        let term = &schedule.terminal;
        out.push(MsisInstance {
            name: "term_A".into(),
            rank: term.kappa_term,
            width: term.chunk_width(n_cur),
            l2_radius: (8.0 * op * (term.beta_term_2 as f64)).ceil(),
        });
    }
}

fn bump_sched_key(sched_design: &mut Hop3SchedDesign, key: &str) -> Result<bool, Hop3Error> {
    if let Some(rest) = key.strip_prefix("fold") {
        let (lvl_s, which) = rest.split_once('_').unwrap_or(("", ""));
        let l: usize = lvl_s.parse().map_err(|_| Hop3Error::Profile(format!("unknown {key}")))?;
        Ok(match sched_design {
            Hop3SchedDesign::NonZk { levels, .. } if l >= 1 && l <= levels.len() => {
                let lv = &mut levels[l - 1];
                match which {
                    "A" => bump_rank_pub(&mut lv.1),
                    "B" => bump_rank_pub(&mut lv.2),
                    "D" => bump_rank_pub(&mut lv.3),
                    _ => false,
                }
            }
            Hop3SchedDesign::Zk { ranks, .. } if (1..=6).contains(&l) => {
                let rk = &mut ranks[l - 1];
                match which {
                    "A" => bump_rank_pub(&mut rk.0),
                    "B" => bump_rank_pub(&mut rk.1),
                    "D" => bump_rank_pub(&mut rk.2),
                    _ => false,
                }
            }
            _ => false,
        })
    } else if key.starts_with("term_A") {
        Ok(match sched_design {
            Hop3SchedDesign::NonZk { kappa_term, .. } | Hop3SchedDesign::Zk { kappa_term, .. } => {
                bump_rank_pub(kappa_term)
            }
        })
    } else if key.starts_with("term_D") {
        Ok(match sched_design {
            Hop3SchedDesign::Zk { kappa_mu, .. } => bump_rank_pub(kappa_mu),
            Hop3SchedDesign::NonZk { .. } => false,
        })
    } else {
        Ok(false)
    }
}

/// MSIS-gated profile for a `D_div = 1` Hop 3 publishing relation (`Identity`, `Crop`, `Redact`,
/// `Pixelate`) from hidden `u_{H-1}` to a public baseline JPEG.
#[derive(Clone, Debug)]
pub struct Hop3SelProfile {
    pub name: String,
    pub in_commit: HopCommitProfile,
    pub edit_seed: [u8; 32],
    pub digest: [u8; 32],
    pub root_cfg: Hop3SelRootConfig,
    pub layout: Hop3SelRootLayout,
    pub schedule: Schedule,
}

impl Hop3SelProfile {
    pub fn derive(in_commit: &HopCommitProfile) -> Result<Self, Hop3Error> {
        let zk = in_commit.zk;
        let mut sx = Shake256::new();
        sx.absorb(HOP3_SEL_PROFILE_SEED_DOMAIN);
        sx.absorb(&in_commit.digest);
        sx.absorb(&[zk as u8]);
        let mut edit_seed = [0u8; 32];
        sx.squeeze(&mut edit_seed);

        let mut kappa_din = DEFAULT_KAPPA_DW;
        let mut kappa_alg = DEFAULT_KAPPA_ALG;

        let init_lay = Hop3SelRootLayout::compute(in_commit, kappa_din, kappa_alg)
            .ok_or_else(|| Hop3Error::Profile("Hop 3 sel root layout undefined".into()))?;
        let r1 = ((init_lay.num_vars as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let mut sched_design = if zk {
            Hop3SchedDesign::Zk {
                r_sched: [r1, 13, 8, 6, 5, 4],
                ranks: [(18, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)],
                kappa_term: 26,
                kappa_mu: 17,
            }
        } else {
            let levels = [r1, 11, 7, 5, 3]
                .iter()
                .map(|&r| (r, 17, 5, 5, if r >= 7 { 2048 } else { 1024 }))
                .collect();
            Hop3SchedDesign::NonZk { levels, r_term: 5, kappa_term: 12 }
        };

        for _round in 0..2 {
            let (cfg, lay) = Self::build_root_cfg(in_commit, &edit_seed, kappa_din, kappa_alg)
                .ok_or_else(|| Hop3Error::Profile("Hop 3 sel root layout undefined".into()))?;
            optimise_hop3_arities(
                &mut sched_design,
                &edit_seed,
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
                lay.zk,
            )?;

            let mut passed = false;
            for _ in 0..(4 * MAX_TUNED_RANK) {
                let prof =
                    Self::assemble(in_commit, edit_seed, kappa_din, kappa_alg, &sched_design)?;
                let fails: Vec<MsisInstance> =
                    prof.msis_instances().into_iter().filter(|i| !msis_instance_passes(i)).collect();
                if fails.is_empty() {
                    passed = true;
                    break;
                }
                let mut seen = std::collections::HashSet::new();
                for inst in fails {
                    if inst.width <= inst.rank {
                        return Err(Hop3Error::Profile(format!(
                            "{}: width {} <= rank {}",
                            inst.name, inst.width, inst.rank
                        )));
                    }
                    let name = inst.name.as_str();
                    if name.starts_with("in_") {
                        return Err(Hop3Error::Profile(format!(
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
                        bump_rank_pub(&mut kappa_din)
                    } else if key == "ed_Dalg" {
                        bump_rank_pub(&mut kappa_alg)
                    } else {
                        bump_sched_key(&mut sched_design, &key)?
                    };
                    if !bumped {
                        return Err(Hop3Error::Profile(format!("{key}: rank cap reached")));
                    }
                }
            }
            if !passed {
                return Err(Hop3Error::Profile("Hop 3 sel rank search did not converge".into()));
            }
        }

        Self::assemble(in_commit, edit_seed, kappa_din, kappa_alg, &sched_design)
    }

    fn build_root_cfg(
        in_commit: &HopCommitProfile,
        edit_seed: &[u8; 32],
        kappa_din: usize,
        kappa_alg: usize,
    ) -> Option<(Hop3SelRootConfig, Hop3SelRootLayout)> {
        let lay = Hop3SelRootLayout::compute(in_commit, kappa_din, kappa_alg)?;
        let beta_0 = hop3_sel_root_beta0(in_commit, &lay);
        let cfg = Hop3SelRootConfig {
            kappa_din,
            kappa_alg: if lay.zk { kappa_alg } else { 0 },
            split_base_in: HOP_Z_SPLIT_BASE,
            beta_0,
            ell_in: lay.ell_in,
            ell_norm_0: lay.ell_norm_0,
            zk: lay.zk,
            seed_din: derive_matrix_seed_ntt(edit_seed, 0, b"hop3_sel_Din"),
            seed_din_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_sel_Din"),
            seed_din_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_sel_Din_blind"),
            seed_dalg_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_sel_Dalg"),
            seed_dalg_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_sel_Dalg_blind"),
        };
        Some((cfg, lay))
    }

    fn assemble(
        in_commit: &HopCommitProfile,
        edit_seed: [u8; 32],
        kappa_din: usize,
        kappa_alg: usize,
        sched_design: &Hop3SchedDesign,
    ) -> Result<Self, Hop3Error> {
        let (root_cfg, layout) = Self::build_root_cfg(in_commit, &edit_seed, kappa_din, kappa_alg)
            .ok_or_else(|| Hop3Error::Profile("Hop 3 sel root layout undefined".into()))?;
        let schedule = build_hop3_schedule(sched_design, &edit_seed, layout.num_vars, root_cfg.beta_0)
            .ok_or_else(|| Hop3Error::Profile("Hop 3 sel schedule failed".into()))?;

        let mut dx = Shake256::new();
        dx.absorb(HOP3_SEL_PROFILE_DIGEST_DOMAIN);
        dx.absorb(&in_commit.digest);
        dx.absorb(&edit_seed);
        for v in [kappa_din, root_cfg.kappa_alg, root_cfg.ell_in, root_cfg.ell_norm_0, layout.num_vars]
        {
            dx.absorb(&(v as u64).to_le_bytes());
        }
        dx.absorb(&root_cfg.beta_0.to_le_bytes());
        dx.absorb(&[root_cfg.zk as u8]);
        let mut digest = [0u8; 32];
        dx.squeeze(&mut digest);

        let name = format!(
            "hop3_sel_{}x{}{}",
            in_commit.width,
            in_commit.height,
            if root_cfg.zk { "_zk" } else { "" }
        );
        Ok(Self {
            name,
            in_commit: in_commit.clone(),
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

    pub fn operator(&self, desc: &Hop3SelDesc) -> Result<Hop3SelOp, Hop3Error> {
        Hop3SelOp::new(desc, &self.in_commit)
    }

    pub fn msis_instances(&self) -> Vec<MsisInstance> {
        let op = CHALLENGE_OP_NORM_MAX as f64;
        let pi = &self.in_commit.params;
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        let s_jl = if self.is_zk() { 1.0 } else { (128.0f64 / 27.37f64).sqrt() };
        let w_0 = s_jl * (cfg.beta_0 as f64);
        let root_outer_rad = (2.0 * w_0).ceil();

        let z_in_ext = (1.0 + (cfg.split_base_in as f64).powi(2)).sqrt() * w_0;
        let mut out = vec![
            MsisInstance {
                name: "in_A".into(),
                rank: pi.kappa,
                width: pi.m,
                l2_radius: (2.0 * z_in_ext + 2.0 * op * ((D * pi.m) as f64).sqrt()).ceil(),
            },
            MsisInstance {
                name: if self.is_zk() { "in_B|in_B_blind".into() } else { "in_B".into() },
                rank: pi.kappa2,
                width: lay.in_t_len + lay.m_in_blind,
                l2_radius: root_outer_rad,
            },
            MsisInstance {
                name: if self.is_zk() { "ed_Din|Din_blind".into() } else { "ed_Din".into() },
                rank: cfg.kappa_din,
                width: lay.in_w_len + lay.m_vin_blind,
                l2_radius: root_outer_rad,
            },
        ];
        if self.is_zk() {
            out.push(MsisInstance {
                name: "ed_Dalg|Dalg_blind".into(),
                rank: cfg.kappa_alg,
                width: lay.m_alg_hat_len + lay.m_alg_blind,
                l2_radius: root_outer_rad,
            });
        }
        push_schedule_msis_instances(&mut out, &self.schedule, lay.num_vars, cfg.beta_0, self.is_zk());
        out
    }

    pub fn expected_proof_size(&self) -> Option<Hop2ProofSize> {
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        if self.is_zk() {
            let u_alg_b = cfg.kappa_alg * BYTES_PER_RQ;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_in_b = cfg.kappa_din * BYTES_PER_RQ;
            let header_bytes = u_alg_b + sc1_b + v_in_b;
            let stage2_bytes = self.schedule.checked_zk_expected_stage2_bytes(
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
            )?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        } else {
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_y_b = (cfg.kappa_din + 4) * BYTES_PER_RQ;
            let header_bytes = sc1_b + v_y_b;
            let stage2_bytes =
                self.schedule.checked_expected_stage2_bytes(lay.num_vars, cfg.beta_0)?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        }
    }
}

/// Non-ZK Hop 3 `D_div = 1` publishing proof.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop3SelPlainProof {
    pub sc1: SumcheckProof4,
    pub v_in: Vec<Rq>,
    pub y_in: Rq4,
    pub folds: Vec<LevelProof>,
    pub terminal: TerminalProof,
}

/// Zero-knowledge Hop 3 `D_div = 1` publishing proof.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop3SelZkProof {
    pub u_alg: Vec<Rq>,
    pub sc1: MaskedSc1Proof4,
    pub v_in: Vec<Rq>,
    pub folds: Vec<ZkLevelProof>,
    pub terminal: ZkTerminalProof,
}

#[derive(Clone, PartialEq, Eq)]
pub enum Hop3SelProof {
    Plain(Box<Hop3SelPlainProof>),
    Zk(Box<Hop3SelZkProof>),
}

fn init_hop3_sel_transcript(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    op: &Hop3SelOp,
    u_in: &[Rq],
    pub_jpeg_digest: &[u8; 64],
) -> Transcript {
    let mut tr = Transcript::new(if profile.is_zk() {
        HOP3_SEL_ZK_TRANSCRIPT_DOMAIN
    } else {
        HOP3_SEL_TRANSCRIPT_DOMAIN
    });
    tr.absorb_bytes(b"hop3_sel_binding", binding);
    tr.absorb_bytes(b"hop3_sel_profile_digest", &profile.digest);
    tr.absorb_u64(b"hop3_edit_mode", u64::from(op.sel.edit_mode_tag));
    tr.absorb_u64(b"hop3_has_rem", 0);
    tr.absorb_u64(b"hop3_has_11bit_range", 0);
    tr.absorb_u64(b"hop3_is_zk", u64::from(profile.is_zk()));
    op.sel.absorb(&mut tr);
    tr.absorb_u64(b"ell_in", profile.root_cfg.ell_in as u64);
    tr.absorb_u64(b"ell_out", op.ell_out as u64);
    absorb_rq_slice_labeled(&mut tr, b"hop3-sel-u-in", u_in);
    tr.absorb_bytes(b"hop3_pub_jpeg_stmt", pub_jpeg_digest);
    tr
}

#[allow(clippy::too_many_arguments)]
fn compile_hop3_sel_root_plain(
    profile: &Hop3SelProfile,
    u_in: &[Rq],
    v_in: &[Rq],
    y_in: &Rq4,
    sigma_in: &[Fq4],
    eta_plane: Fq4,
    c_in: &[Challenge],
    threads: usize,
) -> LinearRelation {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let mut rows = Vec::new();
    push_hop_block_rows_pub(
        &mut rows, pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, lay.in_t_off, lay.in_t_len,
        lay.in_w_off, lay.in_w_len, lay.in_z0_off, lay.in_z1_off, lay.r_in_off, 0, lay.r_vin_off,
        0, cfg.kappa_din, cfg.split_base_in, None, cfg.seed_din, cfg.seed_din_256,
        cfg.seed_din_blind_256, u_in, v_in, Some(y_in), sigma_in, eta_plane, c_in, false, threads,
    );
    LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows: Vec::new() }
}

#[allow(clippy::too_many_arguments)]
fn compile_hop3_sel_root_zk(
    profile: &Hop3SelProfile,
    u_in: &[Rq],
    v_in: &[Rq],
    sigma_in: &[Fq4],
    eta_plane: Fq4,
    q_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_in: &[Challenge],
    u_alg: &[Rq],
    threads: usize,
) -> (LinearRelation, ZkIncomingNormSpec) {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let mut rows = Vec::new();

    push_hop_block_rows_pub(
        &mut rows, pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, lay.in_t_off, lay.in_t_len,
        lay.in_w_off, lay.in_w_len, lay.in_z0_off, lay.in_z1_off, lay.r_in_off, lay.m_in_blind,
        lay.r_vin_off, lay.m_vin_blind, cfg.kappa_din, cfg.split_base_in,
        profile.in_commit.seed_b_blind, cfg.seed_din, cfg.seed_din_256, cfg.seed_din_blind_256,
        u_in, v_in, None, sigma_in, eta_plane, c_in, true, threads,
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

    // 4 constant-term rows (SC1 final claim only; output is public so no delta_out).
    let full_alg_spec = lay.full_alg_spec();
    let sc1_weights = UniSumMask4::eval_weights(sigma_in);
    let sc1_alg_terms: Vec<(usize, Fq4)> =
        sc1_weights.iter().enumerate().map(|(idx, &w)| (idx, rho_sc1.mul(w))).collect();
    let bout_in = compact_planes_bout_fq4(
        sigma_in, eta_plane, pi.m, profile.in_commit.r_plane, HOP_COEFF_PLANES,
    );
    let e_final1_limbs = e_final1.to_base_coeffs();
    let mut ct_rows = Vec::with_capacity(4);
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

    let rel0 = LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows };
    (rel0, lay.incoming_norm0_spec())
}

/// Apply `desc`, emit canonical baseline JPEG `F_out`, and prove Hop 3 (`D_div = 1`) from `u_{H-1}`
/// to `F_out`.
#[allow(clippy::too_many_arguments)]
pub fn prove_hop3_sel<R: ZkRng>(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop3SelDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<(Vec<u8>, Coeffs, Hop3SelProof), ProveError> {
    prove_hop3_sel_with_merge(
        profile, binding, in_commit, in_coeffs, desc, in_blind_seed, rng, threads, None,
    )
}

/// [`prove_hop3_sel`] with an optional witness merge before one fold level of the ZK schedule
/// (the tail merge of upstream folded terminals at the final hop).
#[allow(clippy::too_many_arguments)]
pub fn prove_hop3_sel_with_merge<R: ZkRng>(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop3SelDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<(Vec<u8>, Coeffs, Hop3SelProof), ProveError> {
    prove_hop3_sel_with_metadata(profile, binding, in_commit, in_coeffs, desc, in_blind_seed, rng, threads, merge, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn prove_hop3_sel_with_metadata<R: ZkRng>(
    profile: &Hop3SelProfile, binding: &[u8; 64], in_commit: &HopCommitment, in_coeffs: &Coeffs,
    desc: &Hop3SelDesc, in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>, rng: &mut R,
    threads: usize, merge: Option<&ZkProverMerge<'_>>, metadata: &[MetadataSegment],
) -> Result<(Vec<u8>, Coeffs, Hop3SelProof), ProveError> {
    let threads = threads.max(1);
    let _op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid Hop 3 sel desc"))?;
    zkd_jpeg_core::validate_metadata_segments(metadata)
        .map_err(|_| ProveError::InvalidInput("invalid or orientation-changing JPEG metadata"))?;
    let sp = vtime::span("edit");
    let out_coeffs =
        desc.apply(in_coeffs).map_err(|_| ProveError::InvalidInput("Hop 3 sel edit failed"))?;
    sp.stop();
    // The prover writes the JPEG from `out_coeffs`, so its statement digest follows from them
    // without decoding the file again (the coefficients carry the decoder's range checks).
    if out_coeffs
        .blocks
        .iter()
        .any(|blk| !(COEFF_MIN..=COEFF_MAX).contains(&blk[0]) || blk[1..].iter().any(|ac| ac.unsigned_abs() > 1023))
    {
        return Err(ProveError::InvalidInput("output coefficient out of the baseline range"));
    }
    let write = || {
        let t = crate::clock::Instant::now();
        let bytes = write_baseline_jpeg_with_metadata(&out_coeffs, desc.qtables(), metadata)
            .map_err(|_| ProveError::InvalidInput("canonical baseline JPEG write failed"));
        (bytes, t.elapsed().as_secs_f64())
    };
    let prove = |rng: &mut R| {
        let sp = vtime::span("jpeg_digest");
        let digest = compute_pub_jpeg_statement_digest_par(&out_coeffs, desc.qtables(), metadata, threads);
        sp.stop();
        prove_hop3_sel_against_statement(
            profile, binding, in_commit, in_coeffs, desc, desc.qtables(), desc.out_dims(), &digest, in_blind_seed, rng,
            threads, merge,
        )
    };
    let ((jpeg_bytes, write_s), proof) = if threads < 2 {
        let w = write();
        (w, prove(rng))
    } else {
        // The entropy coder is serial and the proof does not read the file: write it on its own
        // thread while the proof runs.
        std::thread::scope(|sc| {
            let h = sc.spawn(write);
            let proof = prove(rng);
            (h.join().expect("JPEG writer panicked"), proof)
        })
    };
    vtime::add("jpeg_write", write_s);
    let jpeg_bytes = jpeg_bytes?;
    let proof = proof?;
    Ok((jpeg_bytes, out_coeffs, proof))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_hop3_sel_against_jpeg<R: ZkRng>(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop3SelDesc,
    jpeg_bytes: &[u8],
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<Hop3SelProof, ProveError> {
    profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid Hop 3 sel desc"))?;
    let sp = vtime::span("jpeg_decode");
    let pub_jpeg = decode_canonical_baseline_jpeg(jpeg_bytes)
        .map_err(|_| ProveError::InvalidInput("invalid canonical baseline JPEG"))?;
    sp.stop();
    prove_hop3_sel_against_statement(
        profile,
        binding,
        in_commit,
        in_coeffs,
        desc,
        &pub_jpeg.qtables,
        (pub_jpeg.coeffs.width, pub_jpeg.coeffs.height),
        &pub_jpeg.statement_digest,
        in_blind_seed,
        rng,
        threads,
        merge,
    )
}

/// Prove Hop 3 selection against a public JPEG given by its quantization tables, dimensions
/// and statement digest.
#[allow(clippy::too_many_arguments)]
fn prove_hop3_sel_against_statement<R: ZkRng>(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop3SelDesc,
    qtables: &QuantTables,
    dims: (usize, usize),
    statement_digest: &[u8; 64],
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<Hop3SelProof, ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid Hop 3 sel desc"))?;
    if *qtables != op.qtables || dims != desc.out_dims() {
        return Err(ProveError::InvalidInput("JPEG header does not match descriptor"));
    }
    let pi = &profile.in_commit.params;
    if in_commit.u.len() != pi.kappa2 || profile.is_zk() != in_blind_seed.is_some() {
        return Err(ProveError::InvalidInput("commitment or blinding seed mismatch"));
    }

    let mut tr = init_hop3_sel_transcript(profile, binding, &op, &in_commit.u, statement_digest);
    if let Some(in_seed) = in_blind_seed {
        prove_hop3_sel_zk(profile, &op, &mut tr, in_commit, in_coeffs, in_seed, rng, threads, merge)
    } else {
        prove_hop3_sel_plain(profile, &op, &mut tr, in_commit, in_coeffs, threads)
    }
}

fn prove_hop3_sel_plain(
    profile: &Hop3SelProfile,
    op: &Hop3SelOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    threads: usize,
) -> Result<Hop3SelProof, ProveError> {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;

    let rho_w = tr.challenge_vec_fq4(b"rho_w", op.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");

    let q = op.sel.build_q_table(&rho_w, cfg.ell_in);
    let b_fold = op
        .sel
        .build_folded_input(in_coeffs, eta_plane, cfg.ell_in)
        .map_err(|_| ProveError::InvalidInput("invalid input coeffs"))?;
    let (sc1, sigma_in, _, _) = prove_sc1_fq4_tables_ext(q, b_fold, tr, threads);

    let bout_in = compact_planes_bout_fq4(
        &sigma_in, eta_plane, pi.m, profile.in_commit.r_plane, HOP_COEFF_PLANES,
    );
    let w_evals_in = open_col_masks_w_evals(
        pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, &sigma_in, eta_plane,
        &in_commit.col_masks, threads,
    );
    let y_in = combine_outer_w_evals(&bout_in, &w_evals_in);
    let w_hat_in = decompose_w_evals_balanced(&w_evals_in).ok_or(ProveError::RootCompleteness)?;
    let v_in = commit_w_hat_par(cfg.seed_din, cfg.kappa_din, &w_hat_in, threads);

    absorb_rq_slice_labeled(tr, b"hop3-sel-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop3-sel-y-in", &y_in.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_sel_c_in", pi.r);
    let z_in =
        greyhound::fold_bits_col_masks_par(&in_commit.col_masks, pi.m, pi.r, &c_in, false, false, threads);
    let p_in = build_root_witness_crop(&in_commit.t, &w_evals_in, &z_in, cfg.split_base_in)
        .ok_or(ProveError::RootCompleteness)?;
    let rel0 =
        compile_hop3_sel_root_plain(profile, &in_commit.u, &v_in, &y_in, &sigma_in, eta_plane, &c_in, threads);

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let (folds, final_rel, final_y, _, term_token) = try_prove_folds_derived_with_detailed_timings(
        &profile.schedule, &rel0, p_in.y0, tr, PreAbsorbedRelation::new(stmt_digest, 1), threads,
    )
    .map_err(|level| ProveError::FoldCompleteness { level })?;
    let terminal = try_prove_terminal_derived_with_threads(
        &final_rel, &final_y, &profile.schedule.terminal, tr, term_token, threads,
    )
    .ok_or(ProveError::TerminalCompleteness)?;

    Ok(Hop3SelProof::Plain(Box::new(Hop3SelPlainProof { sc1, v_in, y_in, folds, terminal })))
}

#[allow(clippy::too_many_arguments)]
fn prove_hop3_sel_zk<R: ZkRng>(
    profile: &Hop3SelProfile,
    op: &Hop3SelOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    in_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<Hop3SelProof, ProveError> {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;

    let mut stmt0 = [0u8; 64];
    tr.clone_xof().squeeze(&mut stmt0);
    let mut raw = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw);
    let mut hx = Shake256::new();
    hx.absorb(HOP3_SEL_HEDGED_RNG_DOMAIN);
    hx.absorb(&raw);
    hx.absorb(&stmt0);
    let mut hedged = [0u8; zk::SECRET_SEED_BYTES];
    hx.squeeze(&mut hedged);
    zk::zeroize_bytes(&mut raw);
    let mut hrng = Shake256Rng::from_seed(HOP3_SEL_HEDGED_RNG_DOMAIN, &hedged);
    zk::zeroize_bytes(&mut hedged);
    let rng = &mut hrng;

    let sp = vtime::span("blind_alg");
    let mut r_in = zk::sample_cam_blinding(in_blind_seed, lay.m_in_blind);
    let sc1_mask = UniSumMask4::sample_uniform(rng, lay.ell_in);
    let norm_opening0 = ZkNormMaskOpening::sample_uniform(rng, lay.ell_norm_0);

    let mut alg = Vec::with_capacity(lay.m_alg_rings * (D / 4));
    alg.extend_from_slice(&sc1_mask.to_scalars());
    alg.extend_from_slice(&norm_opening0.to_scalars());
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
    for (dst, b) in
        u_alg.iter_mut().zip(commit_i16_256_ntt_par(&cfg.seed_dalg_blind_256, cfg.kappa_alg, &r_alg, threads))
    {
        *dst = dst.add(&b);
    }

    sp.stop();
    absorb_rq_slice_labeled(tr, b"hop3-sel-zk-u-alg", &u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", op.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");

    let sc1_out = {
        let _sp = vtime::span("sc1");
        let mut src = crate::hop2::SelSc1::new(&op.sel, in_coeffs, &rho_w, eta_plane, cfg.ell_in, threads)
            .map_err(|_| ProveError::InvalidInput("invalid input coeffs"))?;
        crate::sumcheck_ext::prove_masked_sc1_source(cfg.ell_in, &mut src, &sc1_mask, Fq4::ZERO, tr)
    };

    let sp = vtime::span("open_in");
    let w_evals_in = open_col_masks_w_evals(
        pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, &sc1_out.sigma, eta_plane,
        &in_commit.col_masks, threads,
    );
    let w_hat_in = e2e::decompose_w_evals_balanced_par(&w_evals_in, threads)
        .ok_or(ProveError::RootCompleteness)?;
    let mut r_vin = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vin_blind);
    let v_in = e2e::commit_blinded_ntt_256_batch_par(
        &[e2e::BlindedNttCommitJob {
            seed: &cfg.seed_din_256,
            seed_blind: &cfg.seed_din_blind_256,
            rows: cfg.kappa_din,
            w_hat: &w_hat_in,
            r_blind: &r_vin,
        }],
        threads,
    )
    .pop()
    .unwrap();

    sp.stop();
    absorb_rq_slice_labeled(tr, b"hop3-sel-zk-v-in", &v_in);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_sel_c_in", pi.r);
    let sp = vtime::span("z_fold");
    let z_in = e2e::fold_stage1_bits_col_masks_par(
        &in_commit.col_masks, pi.m, pi.r, &c_in, false, true, threads,
    );
    sp.stop();
    let sp = vtime::span("root_witness");
    let mut y0_buf = e2e::ParWitnessBuf::with_len(lay.num_vars);
    y0_buf
        .write_centered_u8_digits(&in_commit.t, threads)
        .ok_or(ProveError::RootCompleteness)?;
    y0_buf.write_slice(&w_hat_in, threads);
    y0_buf
        .write_split_z(&z_in, cfg.split_base_in, threads)
        .ok_or(ProveError::RootCompleteness)?;
    drop(z_in);
    y0_buf.write_slice(&r_in, threads);
    y0_buf.write_slice(&r_vin, threads);
    y0_buf.write_slice(&m_alg_hat, threads);
    y0_buf.write_slice(&r_alg, threads);
    zk::zeroize_i16_polys(&mut r_in);
    zk::zeroize_i16_polys(&mut r_vin);
    zk::zeroize_i16_polys(&mut r_alg);
    if y0_buf.len() != lay.x_slack_off {
        return Err(ProveError::InvalidInput("ZK Hop 3 sel root witness mismatch"));
    }
    let slack_idx = y0_buf.reserve_zero_slots(1);
    let mut y0 = y0_buf.finish();
    y0[slack_idx] =
        e2e::build_norm_slack_ring_i16_par(&y0[..slack_idx], cfg.beta_0, threads)
            .ok_or(ProveError::RootCompleteness)?;
    sp.stop();

    let sp = vtime::span("root_rel");
    let (rel0, norm0) = compile_hop3_sel_root_zk(
        profile, &in_commit.u, &v_in, &sc1_out.sigma, eta_plane, sc1_out.q_t_eval, sc1_out.rho,
        sc1_out.e_final, &c_in, &u_alg, threads,
    );
    sp.stop();

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let token = PreAbsorbedRelation::new(stmt_digest, 1);
    let mut stage2 = match merge {
        None => try_prove_folds_zk_derived_with_threads(
            &profile.schedule, &rel0, y0, &norm0, norm_opening0, tr, rng, token, threads,
        ),
        Some(mg) => try_prove_folds_zk_derived_with_merge(
            &profile.schedule, &rel0, y0, &norm0, norm_opening0, tr, rng, token, threads, mg,
        ),
    }
    .map_err(|e| match e {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    stage2.final_y.zeroize();

    Ok(Hop3SelProof::Zk(Box::new(Hop3SelZkProof {
        u_alg,
        sc1: sc1_out.proof,
        v_in,
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    })))
}

/// Verify a `D_div = 1` Hop 3 publishing proof against a public baseline JPEG `jpeg_bytes`.
pub fn verify_hop3_sel(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    u_in: &[Rq],
    desc: &Hop3SelDesc,
    jpeg_bytes: &[u8],
    proof: &Hop3SelProof,
    threads: usize,
) -> bool {
    verify_hop3_sel_with_merge(profile, binding, u_in, desc, jpeg_bytes, proof, threads, None)
}

/// [`verify_hop3_sel`] with an optional witness merge before one fold level of the ZK schedule
/// (the tail merge of upstream folded terminals at the final hop).
#[allow(clippy::too_many_arguments)]
pub fn verify_hop3_sel_with_merge(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    u_in: &[Rq],
    desc: &Hop3SelDesc,
    jpeg_bytes: &[u8],
    proof: &Hop3SelProof,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
) -> bool {
    verify_hop3_sel_with_merge_and_cache(profile, binding, u_in, desc, jpeg_bytes, proof, threads, merge, None)
}

/// [`verify_hop3_sel_with_merge`] reading public matrices from `cache` where present.
#[allow(clippy::too_many_arguments)]
pub fn verify_hop3_sel_with_merge_and_cache(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    u_in: &[Rq],
    desc: &Hop3SelDesc,
    jpeg_bytes: &[u8],
    proof: &Hop3SelProof,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    verify_hop3_sel_with_decoded_and_cache(
        profile, binding, u_in, desc, jpeg_bytes, proof, threads, merge, cache, None,
    )
}

/// [`verify_hop3_sel_with_merge_and_cache`] accepting an optional pre-decoded canonical JPEG so
/// multi-threaded chain verification can overlap JPEG decoding with upstream hops.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_hop3_sel_with_decoded_and_cache(
    profile: &Hop3SelProfile,
    binding: &[u8; 64],
    u_in: &[Rq],
    desc: &Hop3SelDesc,
    jpeg_bytes: &[u8],
    proof: &Hop3SelProof,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
    cache: Option<&PrgMatrixCache>,
    predecoded: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
) -> bool {
    let threads = threads.max(1);
    let sp = vtime::span("op");
    let Ok(op) = profile.operator(desc) else {
        return false;
    };
    sp.stop();
    let owned_jpeg;
    let pub_jpeg = match predecoded {
        Some(Ok(d)) => d,
        Some(Err(_)) => return false,
        None => {
            let sp = vtime::span("jpeg_decode");
            let Ok(d) = decode_canonical_baseline_jpeg_par(jpeg_bytes, threads) else {
                return false;
            };
            sp.stop();
            owned_jpeg = d;
            &owned_jpeg
        }
    };
    if pub_jpeg.qtables != op.qtables
        || (pub_jpeg.coeffs.width, pub_jpeg.coeffs.height) != desc.out_dims()
    {
        return false;
    }
    let pi = &profile.in_commit.params;
    if u_in.len() != pi.kappa2 || !u_in.iter().all(is_canonical_rq) {
        return false;
    }
    let mut tr =
        init_hop3_sel_transcript(profile, binding, &op, u_in, &pub_jpeg.statement_digest);
    match (profile.is_zk(), proof) {
        (false, Hop3SelProof::Plain(p)) => {
            verify_hop3_sel_plain(profile, &op, &mut tr, u_in, &pub_jpeg.coeffs, p, threads)
        }
        (true, Hop3SelProof::Zk(p)) => {
            verify_hop3_sel_zk(profile, &op, &mut tr, u_in, &pub_jpeg.coeffs, p, threads, merge, cache)
        }
        _ => false,
    }
}

fn verify_hop3_sel_plain(
    profile: &Hop3SelProfile,
    op: &Hop3SelOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    out_coeffs: &Coeffs,
    proof: &Hop3SelPlainProof,
    threads: usize,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.v_in.len() != cfg.kappa_din
        || !proof.v_in.iter().all(is_canonical_rq)
        || !proof.y_in.is_canonical()
    {
        return false;
    }

    let rho_w = tr.challenge_vec_fq4(b"rho_w", op.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");
    let Ok(s_out) = op.sel.eval_folded_output_par(out_coeffs, &rho_w, eta_plane, threads) else {
        return false;
    };

    let Some((e_final1, sigma_in)) = verify_sumcheck_ext(&proof.sc1, cfg.ell_in, tr) else {
        return false;
    };
    let (q_val, z_val) = op.sel.eval_q_and_zero(&rho_w, &sigma_in);
    let required = s_out.sub(eta_pow_10(eta_plane).mul(z_val));
    if proof.sc1.claim != required || q_val.mul(proof.y_in.ct()) != e_final1 {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop3-sel-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop3-sel-y-in", &proof.y_in.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_sel_c_in", pi.r);

    let rel0 = compile_hop3_sel_root_plain(
        profile, u_in, &proof.v_in, &proof.y_in, &sigma_in, eta_plane, &c_in, threads,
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

fn verify_hop3_sel_zk(
    profile: &Hop3SelProfile,
    op: &Hop3SelOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    out_coeffs: &Coeffs,
    proof: &Hop3SelZkProof,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_alg.len() != cfg.kappa_alg
        || proof.v_in.len() != cfg.kappa_din
        || !proof.u_alg.iter().chain(&proof.v_in).all(is_canonical_rq)
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop3-sel-zk-u-alg", &proof.u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", op.ell_out);
    let eta_plane = tr.challenge_fq4(b"eta_plane");
    let sp = vtime::span("eval_output");
    let Ok(s_out) = op.sel.eval_folded_output_par(out_coeffs, &rho_w, eta_plane, threads) else {
        return false;
    };
    sp.stop();
    let sp = vtime::span("eval_zero");
    let z_val = op.sel.eval_zero(&rho_w);
    sp.stop();
    let required = s_out.sub(eta_pow_10(eta_plane).mul(z_val));
    let Some(sc1_claim) = verify_masked_sc1_ext(&proof.sc1, cfg.ell_in, required, tr) else {
        return false;
    };
    let sp = vtime::span("eval_q");
    let (q_val, _) = op.sel.eval_q_and_zero(&rho_w, &sc1_claim.sigma);
    sp.stop();
    let sp = vtime::span("root");

    absorb_rq_slice_labeled(tr, b"hop3-sel-zk-v-in", &proof.v_in);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_sel_c_in", pi.r);

    let (rel0, norm0) = compile_hop3_sel_root_zk(
        profile, u_in, &proof.v_in, &sc1_claim.sigma, eta_plane, q_val, sc1_claim.rho,
        sc1_claim.e_final, &c_in, &proof.u_alg, threads,
    );
    sp.stop();
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let token = PreAbsorbedRelation::new(stmt_digest, 1);
    match merge {
        None => verify_folds_zk_derived_with_threads_and_cache(
            &profile.schedule, &rel0, &norm0, &proof.folds, &proof.terminal, tr, token, cache,
            threads,
        ),
        Some(mg) => verify_folds_zk_derived_with_merge(
            &profile.schedule, &rel0, &norm0, &proof.folds, &proof.terminal, tr, token, cache,
            threads, mg,
        ),
    }
    .is_some()
}

// ================================================================================================
// Part 2: D_div > 1 Publishing Relation (Requantize, Downscale2x -> Public JPEG)
// ================================================================================================

/// Compiled `D_div > 1` Hop 3 operator (`Requantize` or `Downscale2x`, public JPEG output).
#[derive(Clone, Debug)]
pub struct Hop3DivOp {
    pub desc: Hop3DivDesc,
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
    /// Per-frequency divisor `D[ch][f] = K * Q'_{ch,f}`.
    pub div_table: [[u64; 64]; 2],
    /// `l_rem` weighted remainder planes `rem_freq_weights[j][ch][f]`.
    pub rem_freq_weights: Vec<[[u64; 64]; 2]>,
    /// Shifted public offset `S_tilde[ch][f]` in `D_f * s' + rem - S_tilde = (M * s)`.
    pub s_tilde: [[i64; 64]; 2],
    pub downscale: Option<DownscaleOperator>,
    pub orient: Option<OrientToneMap>,
    pub encoding: Vec<u8>,
}

impl Hop3DivOp {
    pub fn new(desc: &Hop3DivDesc, in_commit: &HopCommitProfile) -> Result<Self, Hop3Error> {
        let (in_width, in_height) = desc.in_dims();
        let (in_mcu_cols, in_mcu_rows) = Coeffs::validate_dimensions(in_width, in_height)?;
        let (out_width, out_height) = desc.out_dims();
        let (out_mcu_cols, out_mcu_rows) = Coeffs::validate_dimensions(out_width, out_height)?;
        if in_commit.width != in_width || in_commit.height != in_height {
            return Err(Hop3Error::Geometry("descriptor input dims do not match input commitment"));
        }
        desc.q_in().validate()?;
        desc.q_out().validate()?;

        let (downscale, k_scale) = match desc {
            Hop2DivDesc::Requantize { q_in, q_out, .. } => {
                for (t_in, t_out) in [(&q_in.luma, &q_out.luma), (&q_in.chroma, &q_out.chroma)] {
                    for f in 0..64 {
                        let qf = i64::from(t_in[f]);
                        let qpf = i64::from(t_out[f]);
                        let sp = qpf / 2;
                        let hi = (i64::from(COEFF_MAX) * qf + sp).div_euclid(qpf);
                        let lo = (i64::from(COEFF_MIN) * qf + sp).div_euclid(qpf);
                        if hi > i64::from(COEFF_MAX) || lo < i64::from(COEFF_MIN) {
                            return Err(Hop3Error::Hop2(Hop2Error::Descriptor(
                                "requantization Q_out finer than Q_in may exceed [-1024, 1023]",
                            )));
                        }
                    }
                }
                (None, 1u64)
            }
            Hop2DivDesc::Downscale2x { scale_shift, .. } => {
                if !in_mcu_cols.is_multiple_of(2) || !in_mcu_rows.is_multiple_of(2) {
                    return Err(Hop3Error::Geometry(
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

        let mut div_table = [[0u64; 64]; 2];
        let mut rem_freq_weights = vec![[[0u64; 64]; 2]; l_rem];
        let mut s_tilde = [[0i64; 64]; 2];

        for ch in 0..2 {
            let qi_tab = if ch == 0 { &q_in.luma } else { &q_in.chroma };
            let qo_tab = if ch == 0 { &q_out.luma } else { &q_out.chroma };
            for f in 0..64 {
                let d_f = k_scale * u64::from(qo_tab[f]);
                div_table[ch][f] = d_f;
                let wp = weighted_planes_padded(k_scale, u64::from(qo_tab[f]), l_rem)?;
                for (j, &w) in wp.iter().enumerate() {
                    rem_freq_weights[j][ch][f] = w;
                }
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
            return Err(Hop3Error::Hop2(Hop2Error::Descriptor(
                "exact Euclidean lifting bound exceeded",
            )));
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
            div_table,
            rem_freq_weights,
            s_tilde,
            downscale,
            orient,
            encoding: desc.encode(),
        })
    }

    pub fn apply_with_remainders(
        &self,
        src: &Coeffs,
    ) -> Result<(Coeffs, Vec<[u64; 64]>), Hop3Error> {
        self.apply_with_remainders_par(src, 1)
    }

    pub fn apply_with_remainders_par(
        &self,
        src: &Coeffs,
        threads: usize,
    ) -> Result<(Coeffs, Vec<[u64; 64]>), Hop3Error> {
        crate::hop2_div::apply_div_edit_par(&self.desc, self.downscale.as_ref(), src, threads)
            .map_err(Hop3Error::from)
    }

    pub fn pack_remainders(
        &self,
        remainders: &[[u64; 64]],
        m_rem: usize,
        r_plane_rem: usize,
        threads: usize,
    ) -> Result<(Vec<Vec<u64>>, Vec<u64>), Hop3Error> {
        crate::hop2_div::pack_div_remainders_par(
            &self.desc,
            self.out_blocks,
            self.l_rem,
            remainders,
            m_rem,
            r_plane_rem,
            threads,
        )
        .map_err(Hop3Error::from)
    }

    /// Evaluate the public weighted output MLE `sum_y eq(rho_w, y) * D_{ch,f} * (c_out[y] + 1024)`.
    ///
    /// Splits `c_out[y] + 1024` into the constant offset term (computed in `O(log N)` using the
    /// luma/chroma block-index sum helper) plus a sparse sum over non-zero quantized coefficients.
    pub fn eval_weighted_output(&self, out_coeffs: &Coeffs, rho_w: &[Fq4]) -> Result<Fq4, Hop3Error> {
        self.eval_weighted_output_par(out_coeffs, rho_w, 1)
    }

    /// Parallel variant of [`Self::eval_weighted_output`] using lazy-reduction block accumulators
    /// and a factored two-level `eq` table over block indices.
    pub fn eval_weighted_output_par(
        &self,
        out_coeffs: &Coeffs,
        rho_w: &[Fq4],
        threads: usize,
    ) -> Result<Fq4, Hop3Error> {
        if out_coeffs.blocks.len() != self.out_blocks {
            return Err(Hop3Error::Geometry("output block count mismatch"));
        }
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let mut w_pos = [[Fq4::ZERO; 64]; 2];
        let mut w_neg = [[Fq4::ZERO; 64]; 2];
        let mut w_sum = [Fq4::ZERO; 2];
        for ch in 0..2 {
            for f in 0..64 {
                let w = eq_lo[f].mul_f(F::from_u64(self.div_table[ch][f]));
                w_pos[ch][f] = w;
                w_neg[ch][f] = w.neg();
                w_sum[ch] = w_sum[ch].add(w);
            }
        }
        let rho_hi = &rho_w[6..];
        let bits: Vec<[Fq4; 2]> = rho_hi.iter().map(|&r| crate::mle_fst::eq_bit(r)).collect();
        let (sum_luma, sum_chroma) = crate::mle_fst::luma_chroma_sums(&bits, self.out_blocks);
        let offset_term = sum_luma
            .mul(w_sum[0])
            .add(sum_chroma.mul(w_sum[1]))
            .mul_f(F::from_u64(COEFF_OFFSET as u64));

        // Factor `eq(rho_hi, (hi << mid) | lo) = eq_hi_hi[hi] * eq_hi_lo[lo]` into two small
        // L1-resident tables, eliminating the `O(out_blocks)` table allocation and hoisting
        // `eq_hi_hi[hi]` out of each `2^mid`-block group.
        let mid = rho_hi.len() / 2;
        let lo_len = 1usize << mid;
        let eq_hi_lo = eq_table_ext(&rho_hi[..mid]);
        let eq_hi_hi = eq_table_ext(&rho_hi[mid..]);
        let num_groups = self.out_blocks.div_ceil(lo_len);
        let blocks = &out_coeffs.blocks[..];
        let workers = if threads > 1 && self.out_blocks >= 256 { threads } else { 1 };

        let parts = crate::pool::par_map_range(workers, num_groups, |g_lo, g_hi| {
            let mut total = Fq4::ZERO;
            for hi in g_lo..g_hi {
                let blk_start = hi * lo_len;
                let blk_end = (blk_start + lo_len).min(blocks.len());
                let mut group_acc = Fq4::ZERO;
                let mut group_nz = false;
                let mut mcu_slot = blk_start % MCU_BLOCKS;
                for (lo, blk) in blocks[blk_start..blk_end].iter().enumerate() {
                    let ch = usize::from(mcu_slot >= 4);
                    mcu_slot += 1;
                    if mcu_slot == MCU_BLOCKS {
                        mcu_slot = 0;
                    }
                    let wp = &w_pos[ch];
                    let wn = &w_neg[ch];
                    let mut blk_acc = Fq4Acc::ZERO;
                    let mut any_nz = false;
                    for q in 0..16 {
                        let base = q * 4;
                        if (blk[base] | blk[base + 1] | blk[base + 2] | blk[base + 3]) == 0 {
                            continue;
                        }
                        for off in 0..4 {
                            let f = base + off;
                            let c = blk[f];
                            if c == 0 {
                                continue;
                            }
                            if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                                return Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                                    index: (blk_start + lo) * D + f,
                                    value: c,
                                }));
                            }
                            any_nz = true;
                            let w = if c > 0 { &wp[f] } else { &wn[f] };
                            blk_acc.mac_small(*w, u64::from(c.unsigned_abs()));
                        }
                    }
                    if any_nz {
                        group_nz = true;
                        group_acc = group_acc.add(eq_hi_lo[lo].mul(blk_acc.reduce()));
                    }
                }
                if group_nz {
                    total = total.add(eq_hi_hi[hi].mul(group_acc));
                }
            }
            Ok(total)
        });

        let mut acc = offset_term;
        for part in parts {
            acc = acc.add(part?);
        }
        Ok(acc)
    }

    #[cfg(test)]
    pub(crate) fn eval_weighted_output_linear(
        &self,
        out_coeffs: &Coeffs,
        rho_w: &[Fq4],
    ) -> Result<Fq4, Hop3Error> {
        if out_coeffs.blocks.len() != self.out_blocks {
            return Err(Hop3Error::Geometry("output block count mismatch"));
        }
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = eq_table_ext(&rho_w[6..]);
        let mut w_lo = [[Fq4::ZERO; 64]; 2];
        for ch in 0..2 {
            for f in 0..64 {
                w_lo[ch][f] = eq_lo[f].mul_f(F::from_u64(self.div_table[ch][f]));
            }
        }
        let mut acc = Fq4::ZERO;
        for (blk_idx, blk) in out_coeffs.blocks.iter().enumerate() {
            let ch = usize::from((blk_idx % MCU_BLOCKS) >= 4);
            let mut blk_sum = Fq4::ZERO;
            for (f, &c) in blk.iter().enumerate() {
                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                    return Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                        index: blk_idx * D + f,
                        value: c,
                    }));
                }
                let s = (i32::from(c) + COEFF_OFFSET) as u64;
                if s != 0 {
                    blk_sum = blk_sum.add(w_lo[ch][f].mul_f(F::from_u64(s)));
                }
            }
            acc = acc.add(eq_hi[blk_idx].mul(blk_sum));
        }
        Ok(acc)
    }

    pub fn build_shifted_input(
        &self,
        in_coeffs: &Coeffs,
        ell_in: usize,
    ) -> Result<Vec<Fq4>, Hop3Error> {
        if in_coeffs.blocks.len() != self.in_blocks {
            return Err(Hop3Error::Geometry("input block count mismatch"));
        }
        let mut out = vec![Fq4::ZERO; 1usize << ell_in];
        for (blk_idx, blk) in in_coeffs.blocks.iter().enumerate() {
            let base = blk_idx * D;
            for (f, &c) in blk.iter().enumerate() {
                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                    return Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                        index: base + f,
                        value: c,
                    }));
                }
                out[base + f] = Fq4::from_base(F::from_u64((i32::from(c) + COEFF_OFFSET) as u64));
            }
        }
        Ok(out)
    }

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
        tr.absorb_bytes(b"hop3_div_desc", &self.encoding);
        tr.absorb_u64(b"hop3_div_in_w", self.in_width as u64);
        tr.absorb_u64(b"hop3_div_in_h", self.in_height as u64);
        tr.absorb_u64(b"hop3_div_out_w", self.out_width as u64);
        tr.absorb_u64(b"hop3_div_out_h", self.out_height as u64);
        tr.absorb_u64(b"hop3_div_l_rem", self.l_rem as u64);
    }
}

/// Root configuration for a `D_div > 1` Hop 3 publishing relation (`u_{H-1}` and `u_rem`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop3DivRootConfig {
    pub kappa_din: usize,
    pub kappa_drem: usize,
    pub kappa_alg: usize,
    pub split_base_in: i64,
    pub split_base_rem: i64,
    pub beta_0: u64,
    pub ell_in: usize,
    pub ell_w: usize,
    pub ell_norm_0: usize,
    pub zk: bool,
    pub seed_din: u64,
    pub seed_drem: u64,
    pub seed_din_256: [u8; 32],
    pub seed_din_blind_256: [u8; 32],
    pub seed_brem_blind_256: [u8; 32],
    pub seed_drem_256: [u8; 32],
    pub seed_drem_blind_256: [u8; 32],
    pub seed_dalg_256: [u8; 32],
    pub seed_dalg_blind_256: [u8; 32],
}

/// Deterministic ring-element offsets inside the `D_div > 1` Hop 3 root witness `Y_0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop3DivRootLayout {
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

impl Hop3DivRootLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        in_commit: &HopCommitProfile,
        out_coeffs_len: usize,
        rem_params: &greyhound::Params,
        r_plane_rem: usize,
        l_rem: usize,
        kappa_din: usize,
        kappa_drem: usize,
        kappa_alg: usize,
    ) -> Option<Self> {
        let zk = in_commit.zk;
        let pi = &in_commit.params;
        let pr = rem_params;
        if l_rem == 0
            || r_plane_rem == 0
            || pr.r != l_rem.checked_mul(r_plane_rem)?
            || !pr.m.is_power_of_two()
            || pr.kappa == 0
            || pr.kappa > MAX_LEVEL_RANK
            || pr.kappa2 == 0
            || pr.kappa2 > MAX_LEVEL_RANK
            || kappa_din == 0
            || kappa_din > MAX_LEVEL_RANK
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
        let ell_out = out_coeffs_len.next_power_of_two().trailing_zeros() as usize;
        let ell_w = ell_out.max(ell_rem);

        let in_t_len = BYTE_DIGITS * pi.kappa * pi.r;
        let in_w_len = 4 * BYTE_DIGITS * pi.r;
        let m_in_blind = if zk { zk::cam_blind_cols(pi.kappa2) } else { 0 };
        let m_vin_blind = if zk { zk::crt_blind_cols(kappa_din, ROOT_BLIND_BITS) } else { 0 };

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
        let rem_t_off = r_vin_off + m_vin_blind;

        let rem_w_off = rem_t_off + rem_t_len;
        let rem_z0_off = rem_w_off + rem_w_len;
        let rem_z1_off = rem_z0_off + pr.m;
        let r_brem_off = rem_z1_off + pr.m;
        let r_vrem_off = r_brem_off + m_brem_blind;
        let after_rem = r_vrem_off + m_vrem_blind;

        if !zk {
            if after_rem > MAX_WITNESS_LEN {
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
                m_alg_off: after_rem,
                sc1_mask_scalars: 0,
                norm0_mask_scalars: 0,
                sc2_rem_base: 0,
                sc2_rem_scalars: 0,
                k_alg: 0,
                m_alg_rings: 0,
                m_alg_hat_len: 0,
                r_alg_off: after_rem,
                m_alg_blind: 0,
                x_slack_off: after_rem,
                num_vars: after_rem,
                ell_in,
                ell_w,
                ell_norm_0: 0,
                l_rem,
                zk: false,
            });
        }

        let sc1_mask_scalars = 1 + 2 * ell_in;
        let sc2_rem_scalars = 4 + 3 * ell_w + l_rem;
        let m_alg_blind = zk::crt_blind_cols(kappa_alg, ROOT_BLIND_BITS);
        let base_n0 = after_rem + m_alg_blind + 1;

        let mut ell = exact_norm_num_vars_pub(base_n0);
        let (ell_norm_0, norm0_mask_scalars, k_alg, m_alg_rings, m_alg_hat_len, num_vars) = loop {
            if ell >= usize::BITS as usize {
                return None;
            }
            let norm0_scalars = 4 + 3 * ell;
            let k_alg = sc1_mask_scalars + norm0_scalars + sc2_rem_scalars;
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

        let sc2_rem_base = sc1_mask_scalars + norm0_mask_scalars;
        let m_alg_off = after_rem;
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

fn hop3_div_root_beta0(
    in_commit: &HopCommitProfile,
    rem_params: &greyhound::Params,
    lay: &Hop3DivRootLayout,
) -> u64 {
    let (top_min, top_max) = decomp::top_digit_range(BYTE_LOG_BASE, BYTE_DIGITS);
    let top_abs = top_min.unsigned_abs().max(top_max.unsigned_abs()) as u128;
    let half8 = 1u128 << (BYTE_LOG_BASE - 1);
    let per_coeff_sq = ((BYTE_DIGITS - 1) as u128) * half8 * half8 + top_abs * top_abs;

    let mut total_sq = hop_block_norm_sq_pub(
        &in_commit.params,
        HOP_Z_SPLIT_BASE,
        lay.m_in_blind,
        lay.m_vin_blind,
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

/// MSIS-gated profile for a `D_div > 1` Hop 3 publishing relation (`Requantize`, `Downscale2x`).
#[derive(Clone, Debug)]
pub struct Hop3DivProfile {
    pub name: String,
    pub in_commit: HopCommitProfile,
    pub out_width: usize,
    pub out_height: usize,
    pub rem_params: greyhound::Params,
    pub r_plane_rem: usize,
    pub l_rem: usize,
    pub edit_seed: [u8; 32],
    pub digest: [u8; 32],
    pub root_cfg: Hop3DivRootConfig,
    pub layout: Hop3DivRootLayout,
    pub schedule: Schedule,
}

impl Hop3DivProfile {
    pub fn derive(
        in_commit: &HopCommitProfile,
        out_width: usize,
        out_height: usize,
        l_rem: usize,
    ) -> Result<Self, Hop3Error> {
        let (omc, omr) = Coeffs::validate_dimensions(out_width, out_height)?;
        if l_rem == 0 || l_rem > 32 {
            return Err(Hop3Error::Geometry("invalid remainder plane count"));
        }
        let out_coeffs_len = omc * omr * MCU_BLOCKS * D;
        let zk = in_commit.zk;
        let rl = rem_layout_for_output(out_coeffs_len, 1u64 << l_rem)
            .ok_or(Hop3Error::Geometry("no remainder layout"))?;

        let mut sx = Shake256::new();
        sx.absorb(HOP3_DIV_PROFILE_SEED_DOMAIN);
        sx.absorb(&in_commit.digest);
        for v in [out_width, out_height, rl.m_rem, rl.r_plane, l_rem] {
            sx.absorb(&(v as u64).to_le_bytes());
        }
        sx.absorb(&[zk as u8]);
        let mut edit_seed = [0u8; 32];
        sx.squeeze(&mut edit_seed);

        let mut kappa_din = DEFAULT_KAPPA_DW;
        let mut kappa_rem = DEFAULT_KAPPA_REM;
        let mut kappa_brem = DEFAULT_KAPPA_BREM;
        let mut kappa_drem = DEFAULT_KAPPA_DREM;
        let mut kappa_alg = DEFAULT_KAPPA_ALG;

        let init_rem =
            Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, rl.m_rem, rl.r_plane * l_rem);
        let init_lay = Hop3DivRootLayout::compute(
            in_commit, out_coeffs_len, &init_rem, rl.r_plane, l_rem, kappa_din, kappa_drem,
            kappa_alg,
        )
        .ok_or_else(|| Hop3Error::Profile("Hop 3 div root layout undefined".into()))?;
        let r1 = ((init_lay.num_vars as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let mut sched_design = if zk {
            Hop3SchedDesign::Zk {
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
            Hop3SchedDesign::NonZk { levels, r_term: 5, kappa_term: 12 }
        };

        for _round in 0..2 {
            let rem_p = Self::make_rem_params(
                &edit_seed, kappa_rem, kappa_brem, rl.m_rem, rl.r_plane * l_rem,
            );
            let (cfg, lay) = Self::build_root_cfg(
                in_commit, out_coeffs_len, &rem_p, rl.r_plane, l_rem, &edit_seed, kappa_din,
                kappa_drem, kappa_alg,
            )
            .ok_or_else(|| Hop3Error::Profile("Hop 3 div root layout undefined".into()))?;
            optimise_hop3_arities(
                &mut sched_design, &edit_seed, lay.num_vars, cfg.beta_0, lay.ell_norm_0, lay.zk,
            )?;

            let mut passed = false;
            for _ in 0..(4 * MAX_TUNED_RANK) {
                let prof = Self::assemble(
                    in_commit, out_width, out_height, rl.m_rem, rl.r_plane, l_rem, edit_seed,
                    kappa_din, kappa_rem, kappa_brem, kappa_drem, kappa_alg, &sched_design,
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
                        return Err(Hop3Error::Profile(format!(
                            "{}: width {} <= rank {}",
                            inst.name, inst.width, inst.rank
                        )));
                    }
                    let name = inst.name.as_str();
                    if name.starts_with("in_") {
                        return Err(Hop3Error::Profile(format!(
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
                        bump_rank_pub(&mut kappa_din)
                    } else if key == "ed_Arem" {
                        bump_rank_pub(&mut kappa_rem)
                    } else if key == "ed_Brem" {
                        bump_rank_pub(&mut kappa_brem)
                    } else if key == "ed_Drem" {
                        bump_rank_pub(&mut kappa_drem)
                    } else if key == "ed_Dalg" {
                        bump_rank_pub(&mut kappa_alg)
                    } else {
                        bump_sched_key(&mut sched_design, &key)?
                    };
                    if !bumped {
                        return Err(Hop3Error::Profile(format!("{key}: rank cap reached")));
                    }
                }
            }
            if !passed {
                return Err(Hop3Error::Profile("Hop 3 div rank search did not converge".into()));
            }
        }

        Self::assemble(
            in_commit, out_width, out_height, rl.m_rem, rl.r_plane, l_rem, edit_seed, kappa_din,
            kappa_rem, kappa_brem, kappa_drem, kappa_alg, &sched_design,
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
            seed_a: derive_matrix_seed_ntt(edit_seed, 0, b"hop3_Arem"),
            seed_b: derive_matrix_seed_ntt(edit_seed, 0, b"hop3_Brem"),
            beta_sq,
            linf_cap,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_root_cfg(
        in_commit: &HopCommitProfile,
        out_coeffs_len: usize,
        rem_params: &greyhound::Params,
        r_plane_rem: usize,
        l_rem: usize,
        edit_seed: &[u8; 32],
        kappa_din: usize,
        kappa_drem: usize,
        kappa_alg: usize,
    ) -> Option<(Hop3DivRootConfig, Hop3DivRootLayout)> {
        let lay = Hop3DivRootLayout::compute(
            in_commit, out_coeffs_len, rem_params, r_plane_rem, l_rem, kappa_din, kappa_drem,
            kappa_alg,
        )?;
        let beta_0 = hop3_div_root_beta0(in_commit, rem_params, &lay);
        let cfg = Hop3DivRootConfig {
            kappa_din,
            kappa_drem,
            kappa_alg: if lay.zk { kappa_alg } else { 0 },
            split_base_in: HOP_Z_SPLIT_BASE,
            split_base_rem: REM_Z_SPLIT_BASE,
            beta_0,
            ell_in: lay.ell_in,
            ell_w: lay.ell_w,
            ell_norm_0: lay.ell_norm_0,
            zk: lay.zk,
            seed_din: derive_matrix_seed_ntt(edit_seed, 0, b"hop3_div_Din"),
            seed_drem: derive_matrix_seed_ntt(edit_seed, 0, b"hop3_div_Drem"),
            seed_din_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Din"),
            seed_din_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Din_blind"),
            seed_brem_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Brem_blind"),
            seed_drem_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Drem"),
            seed_drem_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Drem_blind"),
            seed_dalg_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Dalg"),
            seed_dalg_blind_256: derive_matrix_seed_256_ntt(edit_seed, 0, b"zk_hop3_div_Dalg_blind"),
        };
        Some((cfg, lay))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        in_commit: &HopCommitProfile,
        out_width: usize,
        out_height: usize,
        m_rem: usize,
        r_plane_rem: usize,
        l_rem: usize,
        edit_seed: [u8; 32],
        kappa_din: usize,
        kappa_rem: usize,
        kappa_brem: usize,
        kappa_drem: usize,
        kappa_alg: usize,
        sched_design: &Hop3SchedDesign,
    ) -> Result<Self, Hop3Error> {
        let out_coeffs_len = (out_width / 16) * (out_height / 16) * MCU_BLOCKS * D;
        let rem_params =
            Self::make_rem_params(&edit_seed, kappa_rem, kappa_brem, m_rem, r_plane_rem * l_rem);
        let (root_cfg, layout) = Self::build_root_cfg(
            in_commit, out_coeffs_len, &rem_params, r_plane_rem, l_rem, &edit_seed, kappa_din,
            kappa_drem, kappa_alg,
        )
        .ok_or_else(|| Hop3Error::Profile("Hop 3 div root layout undefined".into()))?;
        let schedule = build_hop3_schedule(sched_design, &edit_seed, layout.num_vars, root_cfg.beta_0)
            .ok_or_else(|| Hop3Error::Profile("Hop 3 div schedule failed".into()))?;

        let mut dx = Shake256::new();
        dx.absorb(HOP3_DIV_PROFILE_DIGEST_DOMAIN);
        dx.absorb(&in_commit.digest);
        dx.absorb(&edit_seed);
        for v in [
            out_width,
            out_height,
            m_rem,
            r_plane_rem,
            l_rem,
            kappa_din,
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
        dx.absorb(&[root_cfg.zk as u8]);
        let mut digest = [0u8; 32];
        dx.squeeze(&mut digest);

        let name = format!(
            "hop3_div_{}x{}_to_{}x{}_l{}{}",
            in_commit.width,
            in_commit.height,
            out_width,
            out_height,
            l_rem,
            if root_cfg.zk { "_zk" } else { "" }
        );
        Ok(Self {
            name,
            in_commit: in_commit.clone(),
            out_width,
            out_height,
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

    pub fn operator(&self, desc: &Hop3DivDesc) -> Result<Hop3DivOp, Hop3Error> {
        let op = Hop3DivOp::new(desc, &self.in_commit)?;
        if op.out_width != self.out_width
            || op.out_height != self.out_height
            || op.l_rem != self.l_rem
        {
            return Err(Hop3Error::Geometry("descriptor does not match Hop 3 div profile"));
        }
        Ok(op)
    }

    pub fn msis_instances(&self) -> Vec<MsisInstance> {
        let op = CHALLENGE_OP_NORM_MAX as f64;
        let pi = &self.in_commit.params;
        let pr = &self.rem_params;
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        let s_jl = if self.is_zk() { 1.0 } else { (128.0f64 / 27.37f64).sqrt() };
        let w_0 = s_jl * (cfg.beta_0 as f64);
        let root_outer_rad = (2.0 * w_0).ceil();

        let z_in_ext = (1.0 + (cfg.split_base_in as f64).powi(2)).sqrt() * w_0;
        let z_rem_ext = (1.0 + (cfg.split_base_rem as f64).powi(2)).sqrt() * w_0;
        let mut out = vec![
            MsisInstance {
                name: "in_A".into(),
                rank: pi.kappa,
                width: pi.m,
                l2_radius: (2.0 * z_in_ext + 2.0 * op * ((D * pi.m) as f64).sqrt()).ceil(),
            },
            MsisInstance {
                name: if self.is_zk() { "in_B|in_B_blind".into() } else { "in_B".into() },
                rank: pi.kappa2,
                width: lay.in_t_len + lay.m_in_blind,
                l2_radius: root_outer_rad,
            },
            MsisInstance {
                name: if self.is_zk() { "ed_Din|Din_blind".into() } else { "ed_Din".into() },
                rank: cfg.kappa_din,
                width: lay.in_w_len + lay.m_vin_blind,
                l2_radius: root_outer_rad,
            },
            MsisInstance {
                name: "ed_Arem".into(),
                rank: pr.kappa,
                width: pr.m,
                l2_radius: (8.0 * op * z_rem_ext).ceil(),
            },
            MsisInstance {
                name: if self.is_zk() { "ed_Brem|Brem_blind".into() } else { "ed_Brem".into() },
                rank: pr.kappa2,
                width: lay.rem_t_len + lay.m_brem_blind,
                l2_radius: root_outer_rad,
            },
            MsisInstance {
                name: if self.is_zk() { "ed_Drem|Drem_blind".into() } else { "ed_Drem".into() },
                rank: cfg.kappa_drem,
                width: lay.rem_w_len + lay.m_vrem_blind,
                l2_radius: root_outer_rad,
            },
        ];
        if self.is_zk() {
            out.push(MsisInstance {
                name: "ed_Dalg|Dalg_blind".into(),
                rank: cfg.kappa_alg,
                width: lay.m_alg_hat_len + lay.m_alg_blind,
                l2_radius: root_outer_rad,
            });
        }
        push_schedule_msis_instances(&mut out, &self.schedule, lay.num_vars, cfg.beta_0, self.is_zk());
        out
    }

    pub fn expected_proof_size(&self) -> Option<Hop2ProofSize> {
        let cfg = &self.root_cfg;
        let lay = &self.layout;
        if self.is_zk() {
            let u_rem_b = self.rem_params.kappa2 * BYTES_PER_RQ;
            let u_alg_b = cfg.kappa_alg * BYTES_PER_RQ;
            let sc2_rem_b = 64 + cfg.ell_w * 3 * BYTES_PER_FQ4 + (2 + self.l_rem) * BYTES_PER_FQ4;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_b = (cfg.kappa_din + cfg.kappa_drem) * BYTES_PER_RQ;
            let header_bytes = u_rem_b + u_alg_b + sc2_rem_b + sc1_b + v_b;
            let stage2_bytes = self.schedule.checked_zk_expected_stage2_bytes(
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
            )?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        } else {
            let u_rem_b = self.rem_params.kappa2 * BYTES_PER_RQ;
            let sc2_rem_b =
                BYTES_PER_FQ4 + cfg.ell_w * 3 * BYTES_PER_FQ4 + self.l_rem * BYTES_PER_FQ4;
            let sc1_b = BYTES_PER_FQ4 + cfg.ell_in * 2 * BYTES_PER_FQ4;
            let v_y_b = (cfg.kappa_din + cfg.kappa_drem + 8) * BYTES_PER_RQ;
            let header_bytes = u_rem_b + sc2_rem_b + sc1_b + v_y_b;
            let stage2_bytes =
                self.schedule.checked_expected_stage2_bytes(lay.num_vars, cfg.beta_0)?;
            Some(Hop2ProofSize { header_bytes, stage2_bytes, total_bytes: header_bytes + stage2_bytes })
        }
    }
}

/// Non-ZK Hop 3 `D_div > 1` publishing proof.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop3DivPlainProof {
    pub u_rem: Vec<Rq>,
    pub sc2_rem: CubicSumcheckProof4,
    pub nu_rem: Vec<Fq4>,
    pub sc1: SumcheckProof4,
    pub v_in: Vec<Rq>,
    pub y_in: Rq4,
    pub v_rem: Vec<Rq>,
    pub y_rem: Rq4,
    pub folds: Vec<LevelProof>,
    pub terminal: TerminalProof,
}

/// Zero-knowledge Hop 3 `D_div > 1` publishing proof.
#[derive(Clone, PartialEq, Eq)]
pub struct Hop3DivZkProof {
    pub u_rem: Vec<Rq>,
    pub u_alg: Vec<Rq>,
    pub sc2_rem: MaskedSc2Proof4,
    pub nu_rem_schnorr: NuBitsSchnorrProof4,
    pub sc1: MaskedSc1Proof4,
    pub v_in: Vec<Rq>,
    pub v_rem: Vec<Rq>,
    pub folds: Vec<ZkLevelProof>,
    pub terminal: ZkTerminalProof,
}

#[derive(Clone, PartialEq, Eq)]
pub enum Hop3DivProof {
    Plain(Box<Hop3DivPlainProof>),
    Zk(Box<Hop3DivZkProof>),
}

fn init_hop3_div_transcript(
    profile: &Hop3DivProfile,
    binding: &[u8; 64],
    op: &Hop3DivOp,
    u_in: &[Rq],
    pub_jpeg_digest: &[u8; 64],
) -> Transcript {
    let mut tr = Transcript::new(if profile.is_zk() {
        HOP3_DIV_ZK_TRANSCRIPT_DOMAIN
    } else {
        HOP3_DIV_TRANSCRIPT_DOMAIN
    });
    tr.absorb_bytes(b"hop3_div_binding", binding);
    tr.absorb_bytes(b"hop3_div_profile_digest", &profile.digest);
    tr.absorb_u64(b"hop3_edit_mode", u64::from(op.desc.edit_mode_tag()));
    tr.absorb_u64(b"hop3_has_rem", 1);
    tr.absorb_u64(b"hop3_has_11bit_range", 0);
    tr.absorb_u64(b"hop3_is_zk", u64::from(profile.is_zk()));
    op.absorb(&mut tr);
    tr.absorb_u64(b"ell_in", profile.root_cfg.ell_in as u64);
    tr.absorb_u64(b"ell_w", profile.root_cfg.ell_w as u64);
    absorb_rq_slice_labeled(&mut tr, b"hop3-div-u-in", u_in);
    tr.absorb_bytes(b"hop3_pub_jpeg_stmt", pub_jpeg_digest);
    tr
}

#[allow(clippy::too_many_arguments)]
fn compile_hop3_div_root_plain(
    profile: &Hop3DivProfile,
    u_in: &[Rq],
    v_in: &[Rq],
    y_in: &Rq4,
    sigma_in: &[Fq4],
    c_in: &[Challenge],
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
    let pr = &profile.rem_params;
    let mut rows = Vec::new();
    let eta_in = Fq4::from_base(F::from_u64(2));

    push_hop_block_rows_pub(
        &mut rows, pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, lay.in_t_off, lay.in_t_len,
        lay.in_w_off, lay.in_w_len, lay.in_z0_off, lay.in_z1_off, lay.r_in_off, 0, lay.r_vin_off,
        0, cfg.kappa_din, cfg.split_base_in, None, cfg.seed_din, cfg.seed_din_256,
        cfg.seed_din_blind_256, u_in, v_in, Some(y_in), sigma_in, eta_in, c_in, false, threads,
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
fn compile_hop3_div_root_zk(
    profile: &Hop3DivProfile,
    u_in: &[Rq],
    v_in: &[Rq],
    sigma_in: &[Fq4],
    q_val: Fq4,
    rho_sc1: Fq4,
    e_final1: Fq4,
    c_in: &[Challenge],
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
    let pr = &profile.rem_params;
    let mut rows = Vec::new();
    let eta_in = Fq4::from_base(F::from_u64(2));

    push_hop_block_rows_pub(
        &mut rows, pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, lay.in_t_off, lay.in_t_len,
        lay.in_w_off, lay.in_w_len, lay.in_z0_off, lay.in_z1_off, lay.r_in_off, lay.m_in_blind,
        lay.r_vin_off, lay.m_vin_blind, cfg.kappa_din, cfg.split_base_in,
        profile.in_commit.seed_b_blind, cfg.seed_din, cfg.seed_din_256, cfg.seed_din_blind_256,
        u_in, v_in, None, sigma_in, eta_in, c_in, true, threads,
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

    // 12 constant-term rows:
    //   0..4  : SC1 final claim (with delta_link = delta_rem)
    //   4..12 : SC2_rem + L_rem weighted remainder nu_rem Schnorr
    let full_alg_spec = lay.full_alg_spec();
    let sc1_weights = UniSumMask4::eval_weights(sigma_in);
    let two_inv = F(P.div_ceil(2));
    let link_scale = Fq4::from_base(two_inv.pow(lay.ell_in as u64));
    let mut sc1_alg_terms: Vec<(usize, Fq4)> =
        sc1_weights.iter().enumerate().map(|(idx, &w)| (idx, rho_sc1.mul(w))).collect();
    sc1_alg_terms.push((lay.sc2_rem_base, link_scale));

    let bout_in = compact_planes_bout_fq4(
        sigma_in, eta_in, pi.m, profile.in_commit.r_plane, HOP_COEFF_PLANES,
    );
    let e_final1_limbs = e_final1.to_base_coeffs();
    let mut ct_rows = Vec::with_capacity(12);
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

    let sc2_rem_ct = nu_bits_schnorr_ct_rows(
        lay.rem_w_off, pr.m, profile.r_plane_rem, profile.l_rem, BYTE_LOG_BASE, BYTE_DIGITS,
        sigma_rem, rho_sc2_rem, &lay.sc2_rem_spec(), nu_rem_claim,
    );
    ct_rows.extend_from_slice(&sc2_rem_ct);

    let rel0 = LinearRelation { num_vars: lay.num_vars, beta_l2: cfg.beta_0, rows, ct_rows };
    (rel0, lay.incoming_norm0_spec())
}

/// Apply `desc` (`Requantize` or `Downscale2x`), write canonical baseline JPEG `F_out`, and prove
/// Hop 3 (`D_div > 1`) from `u_{H-1}` to `F_out`.
#[allow(clippy::too_many_arguments)]
pub fn prove_hop3_div<R: ZkRng>(
    profile: &Hop3DivProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    desc: &Hop3DivDesc,
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<(Vec<u8>, Coeffs, Hop3DivProof), ProveError> {
    prove_hop3_div_with_merge(profile, binding, in_commit, in_coeffs, desc, in_blind_seed, rng, threads, None)
}

#[allow(clippy::too_many_arguments)]
pub fn prove_hop3_div_with_merge<R: ZkRng>(
    profile: &Hop3DivProfile, binding: &[u8; 64], in_commit: &HopCommitment, in_coeffs: &Coeffs,
    desc: &Hop3DivDesc, in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>, rng: &mut R,
    threads: usize, merge: Option<&ZkProverMerge<'_>>,
) -> Result<(Vec<u8>, Coeffs, Hop3DivProof), ProveError> {
    prove_hop3_div_with_metadata(profile, binding, in_commit, in_coeffs, desc, in_blind_seed, rng, threads, merge, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn prove_hop3_div_with_metadata<R: ZkRng>(
    profile: &Hop3DivProfile, binding: &[u8; 64], in_commit: &HopCommitment, in_coeffs: &Coeffs,
    desc: &Hop3DivDesc, in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>, rng: &mut R,
    threads: usize, merge: Option<&ZkProverMerge<'_>>, metadata: &[MetadataSegment],
) -> Result<(Vec<u8>, Coeffs, Hop3DivProof), ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid Hop 3 div desc"))?;
    let sp = vtime::span("h3_apply");
    let (out_coeffs, remainders) = op
        .apply_with_remainders_par(in_coeffs, threads)
        .map_err(|_| ProveError::InvalidInput("Hop 3 div edit failed"))?;
    sp.stop();

    // The prover writes the canonical JPEG directly from `out_coeffs`, so the statement digest
    // follows from `out_coeffs`, `q_out`, and `metadata` without re-decoding the serialized file
    // once the decoder's coefficient and metadata range invariants are checked.
    for blk in &out_coeffs.blocks {
        let mut ac_or = 0u16;
        for &ac in &blk[1..] {
            ac_or |= ac.unsigned_abs();
        }
        if !(COEFF_MIN..=COEFF_MAX).contains(&blk[0]) || ac_or > 1023 {
            return Err(ProveError::InvalidInput("output coefficient out of the baseline range"));
        }
    }
    zkd_jpeg_core::validate_metadata_segments(metadata)
        .map_err(|_| ProveError::InvalidInput("invalid or orientation-changing JPEG metadata"))?;

    let pr = &profile.rem_params;
    let sp = vtime::span("h3_pack_rem");
    let (rem_packed, rem_col_masks) = op
        .pack_remainders(&remainders, pr.m, profile.r_plane_rem, threads)
        .map_err(|_| ProveError::InvalidInput("invalid remainders"))?;
    sp.stop();
    drop(remainders);

    let write = || {
        let t = crate::clock::Instant::now();
        let bytes = write_baseline_jpeg_with_metadata(&out_coeffs, desc.q_out(), metadata)
            .map_err(|_| ProveError::InvalidInput("canonical baseline JPEG write failed"));
        (bytes, t.elapsed().as_secs_f64())
    };
    let prove = |rng: &mut R| {
        let sp = vtime::span("h3_jpeg_digest");
        let digest = compute_pub_jpeg_statement_digest_par(&out_coeffs, desc.q_out(), metadata, threads);
        sp.stop();
        prove_hop3_div_against_statement(
            profile,
            binding,
            in_commit,
            in_coeffs,
            &rem_packed,
            &rem_col_masks,
            desc,
            desc.q_out(),
            desc.out_dims(),
            &digest,
            in_blind_seed,
            rng,
            threads,
            merge,
        )
    };
    let ((jpeg_bytes, write_s), proof) =
        if threads < 2 {
            let w = write();
            (w, prove(rng))
        } else {
            // The entropy coder is serial and the proof does not read the encoded file: write it
            // on its own thread while the proof runs.
            std::thread::scope(|sc| {
                let h = sc.spawn(write);
                let proof = prove(rng);
                (h.join().expect("JPEG writer panicked"), proof)
            })
        };
    vtime::add("h3_jpeg_write", write_s);
    let jpeg_bytes = jpeg_bytes?;
    let proof = proof?;
    Ok((jpeg_bytes, out_coeffs, proof))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_hop3_div_with_packed_witness<R: ZkRng>(
    profile: &Hop3DivProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    desc: &Hop3DivDesc,
    jpeg_bytes: &[u8],
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
) -> Result<Hop3DivProof, ProveError> {
    prove_hop3_div_with_packed_witness_and_merge(
        profile, binding, in_commit, in_coeffs, rem_packed, rem_col_masks, desc, jpeg_bytes,
        in_blind_seed, rng, threads, None,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn prove_hop3_div_with_packed_witness_and_merge<R: ZkRng>(
    profile: &Hop3DivProfile, binding: &[u8; 64], in_commit: &HopCommitment, in_coeffs: &Coeffs,
    rem_packed: &[Vec<u64>], rem_col_masks: &[u64], desc: &Hop3DivDesc, jpeg_bytes: &[u8],
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>, rng: &mut R, threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<Hop3DivProof, ProveError> {
    profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid Hop 3 div desc"))?;
    let sp = vtime::span("h3_jpeg_decode");
    let pub_jpeg = decode_canonical_baseline_jpeg(jpeg_bytes)
        .map_err(|_| ProveError::InvalidInput("invalid canonical baseline JPEG"))?;
    sp.stop();
    prove_hop3_div_against_statement(
        profile,
        binding,
        in_commit,
        in_coeffs,
        rem_packed,
        rem_col_masks,
        desc,
        &pub_jpeg.qtables,
        (pub_jpeg.coeffs.width, pub_jpeg.coeffs.height),
        &pub_jpeg.statement_digest,
        in_blind_seed,
        rng,
        threads,
        merge,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_hop3_div_against_statement<R: ZkRng>(
    profile: &Hop3DivProfile,
    binding: &[u8; 64],
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    desc: &Hop3DivDesc,
    qtables: &QuantTables,
    dims: (usize, usize),
    statement_digest: &[u8; 64],
    in_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    rng: &mut R,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<Hop3DivProof, ProveError> {
    let threads = threads.max(1);
    let op = profile.operator(desc).map_err(|_| ProveError::InvalidInput("invalid Hop 3 div desc"))?;
    if *qtables != *desc.q_out() || dims != desc.out_dims() {
        return Err(ProveError::InvalidInput("JPEG header does not match descriptor"));
    }
    let pi = &profile.in_commit.params;
    let pr = &profile.rem_params;
    if in_commit.u.len() != pi.kappa2
        || rem_packed.len() != profile.l_rem
        || profile.is_zk() != in_blind_seed.is_some()
    {
        return Err(ProveError::InvalidInput("commitment or blinding seed mismatch"));
    }

    let sp = vtime::span("h3_rem_commit");
    let (mut u_rem, t_rem, _, _) =
        greyhound::commit_bits_col_masks_ntt_with_timings(pr, rem_col_masks, threads);
    sp.stop();
    let mut tr =
        init_hop3_div_transcript(profile, binding, &op, &in_commit.u, statement_digest);

    if let Some(in_seed) = in_blind_seed {
        prove_hop3_div_zk(
            profile, &op, &mut tr, in_commit, in_coeffs, rem_packed, rem_col_masks, &mut u_rem,
            t_rem, in_seed, rng, threads, merge,
        )
    } else {
        prove_hop3_div_plain(
            profile, &op, &mut tr, in_commit, in_coeffs, rem_packed, rem_col_masks, u_rem, t_rem,
            threads,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_hop3_div_plain(
    profile: &Hop3DivProfile,
    op: &Hop3DivOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    u_rem: Vec<Rq>,
    t_rem: Vec<Vec<Rq>>,
    threads: usize,
) -> Result<Hop3DivProof, ProveError> {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let pr = &profile.rem_params;

    absorb_rq_slice_labeled(tr, b"hop3-div-u-rem", &u_rem);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);

    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let eq_r_hi = eq_table_ext(&rho_w[6..]);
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

    let q = op.build_q_table(&rho_w, cfg.ell_in);
    let s_in = op
        .build_shifted_input(in_coeffs, cfg.ell_in)
        .map_err(|_| ProveError::InvalidInput("invalid input coeffs"))?;
    let (sc1, sigma_in, _, _) = prove_sc1_fq4_tables_ext(q, s_in, tr, threads);

    let eta_in = Fq4::from_base(F::from_u64(2));
    let bout_in = compact_planes_bout_fq4(
        &sigma_in, eta_in, pi.m, profile.in_commit.r_plane, HOP_COEFF_PLANES,
    );
    let w_evals_in = open_col_masks_w_evals(
        pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, &sigma_in, eta_in, &in_commit.col_masks,
        threads,
    );
    let y_in = combine_outer_w_evals(&bout_in, &w_evals_in);
    let w_hat_in = decompose_w_evals_balanced(&w_evals_in).ok_or(ProveError::RootCompleteness)?;
    let v_in = commit_w_hat_par(cfg.seed_din, cfg.kappa_din, &w_hat_in, threads);

    let bout_rem =
        compact_planes_bout_fq4(&sigma_rem, eta_rem, pr.m, profile.r_plane_rem, profile.l_rem);
    let w_evals_rem = open_col_masks_w_evals(
        pr, profile.r_plane_rem, profile.l_rem, &sigma_rem, eta_rem, rem_col_masks, threads,
    );
    let y_rem = combine_outer_w_evals(&bout_rem, &w_evals_rem);
    let w_hat_rem = decompose_w_evals_balanced(&w_evals_rem).ok_or(ProveError::RootCompleteness)?;
    let v_rem = commit_w_hat_par(cfg.seed_drem, cfg.kappa_drem, &w_hat_rem, threads);

    absorb_rq_slice_labeled(tr, b"hop3-div-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop3-div-y-in", &y_in.c);
    absorb_rq_slice_labeled(tr, b"hop3-div-v-rem", &v_rem);
    absorb_rq_slice_labeled(tr, b"hop3-div-y-rem", &y_rem.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_in", pi.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_rem", pr.r);

    let z_in =
        greyhound::fold_bits_col_masks_par(&in_commit.col_masks, pi.m, pi.r, &c_in, false, false, threads);
    let z_rem =
        greyhound::fold_bits_col_masks_par(rem_col_masks, pr.m, pr.r, &c_rem, false, false, threads);

    let p_in = build_root_witness_crop(&in_commit.t, &w_evals_in, &z_in, cfg.split_base_in)
        .ok_or(ProveError::RootCompleteness)?;
    let p_rem = build_root_witness_crop(&t_rem, &w_evals_rem, &z_rem, cfg.split_base_rem)
        .ok_or(ProveError::RootCompleteness)?;
    let mut y0 = Vec::with_capacity(profile.layout.num_vars);
    y0.extend_from_slice(&p_in.y0);
    y0.extend_from_slice(&p_rem.y0);

    let rel0 = compile_hop3_div_root_plain(
        profile, &in_commit.u, &v_in, &y_in, &sigma_in, &c_in, &u_rem, &v_rem, &y_rem, &sigma_rem,
        eta_rem, &c_rem, threads,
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

    Ok(Hop3DivProof::Plain(Box::new(Hop3DivPlainProof {
        u_rem,
        sc2_rem,
        nu_rem,
        sc1,
        v_in,
        y_in,
        v_rem,
        y_rem,
        folds,
        terminal,
    })))
}

#[allow(clippy::too_many_arguments)]
fn prove_hop3_div_zk<R: ZkRng>(
    profile: &Hop3DivProfile,
    op: &Hop3DivOp,
    tr: &mut Transcript,
    in_commit: &HopCommitment,
    in_coeffs: &Coeffs,
    rem_packed: &[Vec<u64>],
    rem_col_masks: &[u64],
    u_rem: &mut [Rq],
    t_rem: Vec<Vec<Rq>>,
    in_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
    merge: Option<&ZkProverMerge<'_>>,
) -> Result<Hop3DivProof, ProveError> {
    let cfg = &profile.root_cfg;
    let lay = &profile.layout;
    let pi = &profile.in_commit.params;
    let pr = &profile.rem_params;

    let mut stmt0 = [0u8; 64];
    tr.clone_xof().squeeze(&mut stmt0);
    let mut raw = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw);
    let mut hx = Shake256::new();
    hx.absorb(HOP3_DIV_HEDGED_RNG_DOMAIN);
    hx.absorb(&raw);
    hx.absorb(&stmt0);
    let mut hedged = [0u8; zk::SECRET_SEED_BYTES];
    hx.squeeze(&mut hedged);
    zk::zeroize_bytes(&mut raw);
    let mut hrng = Shake256Rng::from_seed(HOP3_DIV_HEDGED_RNG_DOMAIN, &hedged);
    zk::zeroize_bytes(&mut hedged);
    let rng = &mut hrng;

    let sp = vtime::span("h3_blind_alg");
    let mut r_in = zk::sample_cam_blinding(in_blind_seed, lay.m_in_blind);
    let mut r_brem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_brem_blind);
    for (dst, b) in
        u_rem.iter_mut().zip(commit_i16_256_ntt_par(&cfg.seed_brem_blind_256, pr.kappa2, &r_brem, threads))
    {
        *dst = dst.add(&b);
    }

    let sc1_mask = UniSumMask4::sample_uniform(rng, lay.ell_in);
    let norm_opening0 = ZkNormMaskOpening::sample_uniform(rng, lay.ell_norm_0);
    let delta_rem = sample_fq4_from_rng(rng);
    let sc2_rem_mask = CubicUniSumMask4::sample_uniform(rng, lay.ell_w);
    let nu_rem_mask = NuBitsSchnorrMask4::sample_uniform(rng, profile.l_rem);

    let mut alg = Vec::with_capacity(lay.m_alg_rings * (D / 4));
    alg.extend_from_slice(&sc1_mask.to_scalars());
    alg.extend_from_slice(&norm_opening0.to_scalars());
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
    for (dst, b) in
        u_alg.iter_mut().zip(commit_i16_256_ntt_par(&cfg.seed_dalg_blind_256, cfg.kappa_alg, &r_alg, threads))
    {
        *dst = dst.add(&b);
    }

    absorb_rq_slice_labeled(tr, b"hop3-div-zk-u-rem", u_rem);
    absorb_rq_slice_labeled(tr, b"hop3-div-zk-u-alg", &u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);
    sp.stop();
    let sp = vtime::span("h3_sc2_rem");

    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let eq_r_hi = eq_table_ext(&rho_w[6..]);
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
    let (a_rem, b_rem) = Hop3DivOp::weighted_nu_quad_coeffs(
        op.out_blocks, &op.rem_freq_weights, &rho_w, &tau_rem, &sc2_rem.sigma, gamma_rem, beta_rem,
    );
    let (nu_rem_schnorr, chi_rem, eta_rem) =
        prove_nu_bits_schnorr(&a_rem, &b_rem, &sc2_rem.nu_bits, &nu_rem_mask, tr);
    let nu_rem_claim =
        build_nu_claim(&nu_rem_schnorr, &a_rem, &b_rem, sc2_rem.e_final, chi_rem, eta_rem);
    sp.stop();

    let sp = vtime::span("h3_sc1");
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
    let sc1_out = prove_masked_sc1_source(cfg.ell_in, &mut src, &sc1_mask, delta_rem, tr);
    sp.stop();
    let sp = vtime::span("h3_stage1");

    let eta_in = Fq4::from_base(F::from_u64(2));
    let w_evals_in = open_col_masks_w_evals(
        pi, profile.in_commit.r_plane, HOP_COEFF_PLANES, &sc1_out.sigma, eta_in,
        &in_commit.col_masks, threads,
    );
    let w_hat_in = e2e::decompose_w_evals_balanced_par(&w_evals_in, threads)
        .ok_or(ProveError::RootCompleteness)?;
    let mut r_vin = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vin_blind);

    let w_evals_rem = open_col_masks_w_evals(
        pr, profile.r_plane_rem, profile.l_rem, &sc2_rem.sigma, eta_rem, rem_col_masks, threads,
    );
    let w_hat_rem = e2e::decompose_w_evals_balanced_par(&w_evals_rem, threads)
        .ok_or(ProveError::RootCompleteness)?;
    let mut r_vrem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vrem_blind);

    let mut vs = e2e::commit_blinded_ntt_256_batch_par(
        &[
            e2e::BlindedNttCommitJob {
                seed: &cfg.seed_din_256,
                seed_blind: &cfg.seed_din_blind_256,
                rows: cfg.kappa_din,
                w_hat: &w_hat_in,
                r_blind: &r_vin,
            },
            e2e::BlindedNttCommitJob {
                seed: &cfg.seed_drem_256,
                seed_blind: &cfg.seed_drem_blind_256,
                rows: cfg.kappa_drem,
                w_hat: &w_hat_rem,
                r_blind: &r_vrem,
            },
        ],
        threads,
    )
    .into_iter();
    let (v_in, v_rem) = (vs.next().unwrap(), vs.next().unwrap());

    absorb_rq_slice_labeled(tr, b"hop3-div-zk-v-in", &v_in);
    absorb_rq_slice_labeled(tr, b"hop3-div-zk-v-rem", &v_rem);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_in", pi.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_rem", pr.r);
    sp.stop();
    let sp = vtime::span("h3_root");

    let z_in = e2e::fold_stage1_bits_col_masks_par(
        &in_commit.col_masks, pi.m, pi.r, &c_in, false, true, threads,
    );
    let z_rem =
        e2e::fold_stage1_bits_col_masks_par(rem_col_masks, pr.m, pr.r, &c_rem, false, true, threads);

    let mut y0_buf = e2e::ParWitnessBuf::with_len(lay.num_vars);
    y0_buf
        .write_centered_u8_digits(&in_commit.t, threads)
        .ok_or(ProveError::RootCompleteness)?;
    y0_buf.write_slice(&w_hat_in, threads);
    y0_buf
        .write_split_z(&z_in, cfg.split_base_in, threads)
        .ok_or(ProveError::RootCompleteness)?;
    drop(z_in);
    y0_buf.write_slice(&r_in, threads);
    y0_buf.write_slice(&r_vin, threads);
    y0_buf
        .write_centered_u8_digits(&t_rem, threads)
        .ok_or(ProveError::RootCompleteness)?;
    y0_buf.write_slice(&w_hat_rem, threads);
    y0_buf
        .write_split_z(&z_rem, cfg.split_base_rem, threads)
        .ok_or(ProveError::RootCompleteness)?;
    drop(z_rem);
    y0_buf.write_slice(&r_brem, threads);
    y0_buf.write_slice(&r_vrem, threads);
    y0_buf.write_slice(&m_alg_hat, threads);
    y0_buf.write_slice(&r_alg, threads);
    zk::zeroize_i16_polys(&mut r_in);
    zk::zeroize_i16_polys(&mut r_vin);
    zk::zeroize_i16_polys(&mut r_brem);
    zk::zeroize_i16_polys(&mut r_vrem);
    zk::zeroize_i16_polys(&mut r_alg);
    if y0_buf.len() != lay.x_slack_off {
        return Err(ProveError::InvalidInput("ZK Hop 3 div root witness mismatch"));
    }
    let slack_idx = y0_buf.reserve_zero_slots(1);
    let mut y0 = y0_buf.finish();
    y0[slack_idx] =
        e2e::build_norm_slack_ring_i16_par(&y0[..slack_idx], cfg.beta_0, threads)
            .ok_or(ProveError::RootCompleteness)?;

    let (rel0, norm0) = compile_hop3_div_root_zk(
        profile, &in_commit.u, &v_in, &sc1_out.sigma, sc1_out.q_t_eval, sc1_out.rho,
        sc1_out.e_final, &c_in, u_rem, &v_rem, &sc2_rem.sigma, sc2_rem.rho, &nu_rem_claim, &c_rem,
        &u_alg, threads,
    );
    sp.stop();

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let token = PreAbsorbedRelation::new(stmt_digest, 1);
    let mut stage2 = match merge {
        None => try_prove_folds_zk_derived_with_threads(
            &profile.schedule, &rel0, y0, &norm0, norm_opening0, tr, rng, token, threads,
        ),
        Some(mg) => try_prove_folds_zk_derived_with_merge(
            &profile.schedule, &rel0, y0, &norm0, norm_opening0, tr, rng, token, threads, mg,
        ),
    }
    .map_err(|e| match e {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    stage2.final_y.zeroize();

    Ok(Hop3DivProof::Zk(Box::new(Hop3DivZkProof {
        u_rem: u_rem.to_vec(),
        u_alg,
        sc2_rem: sc2_rem.proof,
        nu_rem_schnorr,
        sc1: sc1_out.proof,
        v_in,
        v_rem,
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    })))
}

/// Verify a `D_div > 1` Hop 3 publishing proof against a public baseline JPEG `jpeg_bytes`.
pub fn verify_hop3_div(
    profile: &Hop3DivProfile,
    binding: &[u8; 64],
    u_in: &[Rq],
    desc: &Hop3DivDesc,
    jpeg_bytes: &[u8],
    proof: &Hop3DivProof,
    threads: usize,
) -> bool {
    verify_hop3_div_with_merge_and_cache(profile, binding, u_in, desc, jpeg_bytes, proof, threads, None, None)
}

#[allow(clippy::too_many_arguments)]
pub fn verify_hop3_div_with_merge_and_cache(
    profile: &Hop3DivProfile, binding: &[u8; 64], u_in: &[Rq], desc: &Hop3DivDesc,
    jpeg_bytes: &[u8], proof: &Hop3DivProof, threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>, cache: Option<&PrgMatrixCache>,
) -> bool {
    verify_hop3_div_with_decoded_and_cache(
        profile, binding, u_in, desc, jpeg_bytes, proof, threads, merge, cache, None,
    )
}

/// [`verify_hop3_div_with_merge_and_cache`] accepting an optional pre-decoded canonical JPEG so
/// multi-threaded chain verification can overlap JPEG decoding with upstream hops.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_hop3_div_with_decoded_and_cache(
    profile: &Hop3DivProfile, binding: &[u8; 64], u_in: &[Rq], desc: &Hop3DivDesc,
    jpeg_bytes: &[u8], proof: &Hop3DivProof, threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>, cache: Option<&PrgMatrixCache>,
    predecoded: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
) -> bool {
    let threads = threads.max(1);
    let Ok(op) = profile.operator(desc) else {
        return false;
    };
    let owned_jpeg;
    let pub_jpeg = match predecoded {
        Some(Ok(d)) => d,
        Some(Err(_)) => return false,
        None => {
            let sp = vtime::span("jpeg_decode");
            let Ok(d) = decode_canonical_baseline_jpeg_par(jpeg_bytes, threads) else {
                return false;
            };
            sp.stop();
            owned_jpeg = d;
            &owned_jpeg
        }
    };
    if pub_jpeg.qtables != *desc.q_out()
        || (pub_jpeg.coeffs.width, pub_jpeg.coeffs.height) != desc.out_dims()
    {
        return false;
    }
    let pi = &profile.in_commit.params;
    if u_in.len() != pi.kappa2 || !u_in.iter().all(is_canonical_rq) {
        return false;
    }
    let mut tr =
        init_hop3_div_transcript(profile, binding, &op, u_in, &pub_jpeg.statement_digest);
    match (profile.is_zk(), proof) {
        (false, Hop3DivProof::Plain(p)) => {
            verify_hop3_div_plain(profile, &op, &mut tr, u_in, &pub_jpeg.coeffs, p, threads)
        }
        (true, Hop3DivProof::Zk(p)) => {
            verify_hop3_div_zk(profile, &op, &mut tr, u_in, &pub_jpeg.coeffs, p, threads, merge, cache)
        }
        _ => false,
    }
}

fn verify_hop3_div_plain(
    profile: &Hop3DivProfile,
    op: &Hop3DivOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    out_coeffs: &Coeffs,
    proof: &Hop3DivPlainProof,
    threads: usize,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let pr = &profile.rem_params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_rem.len() != pr.kappa2
        || proof.v_in.len() != cfg.kappa_din
        || proof.v_rem.len() != cfg.kappa_drem
        || proof.nu_rem.len() != profile.l_rem
        || !proof.u_rem.iter().chain(&proof.v_in).chain(&proof.v_rem).all(is_canonical_rq)
        || !proof.y_in.is_canonical()
        || !proof.y_rem.is_canonical()
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop3-div-u-rem", &proof.u_rem);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);

    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let Some((s_rem, sigma_rem)) = verify_freq_weighted_sc2_ext(
        &proof.sc2_rem, &proof.nu_rem, op.out_blocks, cfg.ell_w, &op.rem_freq_weights, &rho_w,
        &tau_rem, gamma_rem, beta_rem, tr,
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

    let Ok(s_out) = op.eval_weighted_output_par(out_coeffs, &rho_w, threads) else {
        return false;
    };
    let Some((e_final1, sigma_in)) = verify_sumcheck_ext(&proof.sc1, cfg.ell_in, tr) else {
        return false;
    };
    let (q_val, s_off) = op.eval_q_and_offset(&rho_w, &sigma_in);
    let required = s_out.add(s_rem).sub(s_off);
    if proof.sc1.claim != required || q_val.mul(proof.y_in.ct()) != e_final1 {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop3-div-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop3-div-y-in", &proof.y_in.c);
    absorb_rq_slice_labeled(tr, b"hop3-div-v-rem", &proof.v_rem);
    absorb_rq_slice_labeled(tr, b"hop3-div-y-rem", &proof.y_rem.c);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_in", pi.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_rem", pr.r);

    let rel0 = compile_hop3_div_root_plain(
        profile, u_in, &proof.v_in, &proof.y_in, &sigma_in, &c_in, &proof.u_rem, &proof.v_rem,
        &proof.y_rem, &sigma_rem, eta_rem, &c_rem, threads,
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

fn verify_hop3_div_zk(
    profile: &Hop3DivProfile,
    op: &Hop3DivOp,
    tr: &mut Transcript,
    u_in: &[Rq],
    out_coeffs: &Coeffs,
    proof: &Hop3DivZkProof,
    threads: usize,
    merge: Option<&ZkVerifierMerge<'_>>,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    let cfg = &profile.root_cfg;
    let pi = &profile.in_commit.params;
    let pr = &profile.rem_params;
    if proof.folds.len() != profile.schedule.levels.len()
        || proof.u_rem.len() != pr.kappa2
        || proof.u_alg.len() != cfg.kappa_alg
        || proof.v_in.len() != cfg.kappa_din
        || proof.v_rem.len() != cfg.kappa_drem
        || proof.nu_rem_schnorr.z_nu.len() != profile.l_rem
        || !proof
            .u_rem
            .iter()
            .chain(&proof.u_alg)
            .chain(&proof.v_in)
            .chain(&proof.v_rem)
            .all(is_canonical_rq)
    {
        return false;
    }

    absorb_rq_slice_labeled(tr, b"hop3-div-zk-u-rem", &proof.u_rem);
    absorb_rq_slice_labeled(tr, b"hop3-div-zk-u-alg", &proof.u_alg);
    let rho_w = tr.challenge_vec_fq4(b"rho_w", cfg.ell_w);

    let tau_rem = tr.challenge_vec_fq4(b"tau_rem", cfg.ell_w);
    let gamma_rem = tr.challenge_fq4(b"gamma_rem");
    let beta_rem = tr.challenge_fq4(b"beta_rem");
    let Some(sc2_rem_claim) =
        verify_masked_fused_range_cubic_ext(&proof.sc2_rem, cfg.ell_w, profile.l_rem, tr)
    else {
        return false;
    };
    let (a_rem, b_rem) = Hop3DivOp::weighted_nu_quad_coeffs(
        op.out_blocks, &op.rem_freq_weights, &rho_w, &tau_rem, &sc2_rem_claim.sigma, gamma_rem,
        beta_rem,
    );
    let Some(nu_rem_claim) =
        verify_nu_bits_schnorr(&proof.nu_rem_schnorr, &a_rem, &b_rem, sc2_rem_claim.e_final, tr)
    else {
        return false;
    };

    let Ok(s_out) = op.eval_weighted_output_par(out_coeffs, &rho_w, threads) else {
        return false;
    };
    let s_off = op.eval_offset(&rho_w);
    let required = s_out.add(sc2_rem_claim.s_rem_hat).sub(s_off);
    let Some(sc1_claim) = verify_masked_sc1_ext(&proof.sc1, cfg.ell_in, required, tr) else {
        return false;
    };
    let (q_val, _) = op.eval_q_and_offset(&rho_w, &sc1_claim.sigma);

    absorb_rq_slice_labeled(tr, b"hop3-div-zk-v-in", &proof.v_in);
    absorb_rq_slice_labeled(tr, b"hop3-div-zk-v-rem", &proof.v_rem);
    let c_in = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_in", pi.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop3_div_c_rem", pr.r);

    let (rel0, norm0) = compile_hop3_div_root_zk(
        profile, u_in, &proof.v_in, &sc1_claim.sigma, q_val, sc1_claim.rho, sc1_claim.e_final,
        &c_in, &proof.u_rem, &proof.v_rem, &sc2_rem_claim.sigma, sc2_rem_claim.rho, &nu_rem_claim,
        &c_rem, &proof.u_alg, threads,
    );

    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let token = PreAbsorbedRelation::new(stmt_digest, 1);
    match merge {
        None => verify_folds_zk_derived_with_threads_and_cache(
            &profile.schedule, &rel0, &norm0, &proof.folds, &proof.terminal, tr, token, cache, threads,
        ),
        Some(mg) => verify_folds_zk_derived_with_merge(
            &profile.schedule, &rel0, &norm0, &proof.folds, &proof.terminal, tr, token, cache, threads, mg,
        ),
    }
    .is_some()
}

#[cfg(test)]
#[path = "hop3_tests.rs"]
mod tests;

#[cfg(test)]
mod div_golden_tests {
    use super::*;
    use crate::bayer_signer::BayerCaptureMeta;
    use crate::dct_proof::DctDesc;
    use crate::hop2::Hop2Desc;
    use crate::multihop::{
        prove_chain, verify_chain, ChainBundle, ChainDescs, ChainHop2Desc, ChainHop3Desc,
        ChainProfiles, ChainSecrets, Handoff, ProveTweaks,
    };
    use zkd_dng_core::{
        CfaPhase, DevDescriptor, SiteKind, ToneParams, TonePoint, DEFAULT_KERNEL_SHIFT,
        TONE_POINT_MAX,
    };

    fn dev_desc() -> DevDescriptor {
        let cfa = CfaPhase::Rggb;
        let mut wb_gains = [256u32; 4];
        for (pos, g) in wb_gains.iter_mut().enumerate() {
            *g = match cfa.site_at_pos(pos) {
                SiteKind::R => 525,
                SiteKind::Gr | SiteKind::Gb => 256,
                SiteKind::B => 397,
            };
        }
        DevDescriptor {
            cfa,
            bits: 14,
            black: [512, 513, 512, 511],
            white: 16_383,
            wb_gains,
            wb_shift: 8,
            color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
            matrix_shift: 10,
            kernel_shift: DEFAULT_KERNEL_SHIFT,
            crop: None,
            redactions: Vec::new(),
            tone: ToneParams {
                exposure_ev_hundredths: 35,
                curve: vec![
                    TonePoint { x: 0, y: 0 },
                    TonePoint { x: 1_500, y: 1_250 },
                    TonePoint { x: 5_000, y: 5_000 },
                    TonePoint { x: 8_500, y: 8_850 },
                    TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
                ],
            },
            output_bits: 8,
        }
    }

    fn hex_shake(domain: &[u8], data: &[u8]) -> String {
        let mut x = Shake256::new();
        x.absorb(domain);
        x.absorb(data);
        let mut out = [0u8; 32];
        x.squeeze(&mut out);
        out.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn chain_digest(bundle_bytes: &[u8], h: &Handoff) -> String {
        let mut x = Shake256::new();
        x.absorb(b"zkdrk-chain-golden-v1");
        x.absorb(bundle_bytes);
        for w in &h.witnesses {
            for v in [&w.z_s, &w.z_rt, &w.z_mu, &w.z_rmu] {
                for p in v.iter() {
                    for c in p.iter() {
                        x.absorb(&c.to_le_bytes());
                    }
                }
            }
        }
        let mut d = [0u8; 32];
        x.squeeze(&mut d);
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn division_chain_hop3_golden_digest() {
        const GOLDEN_HOP3: [&str; 2] = [
            "63f88818391cfcf41ba434d99c3e5483227a1172293a3fff75d3c183ce51b401",
            "579e2dfdfc7fb975a56bbeb82584ebbc7b5a529eefc6788d6b6053ce25388851",
        ];
        const GOLDEN_CHAIN: [&str; 2] = [
            "96f86f4a9655d08cd13c16953694d2bfad9e1f857193b1bb2e31b4e5a09a8148",
            "974a84b392ba6d19cb22eb51f90bc35d21ba3152e5147988c2ebcac96b9a7fb2",
        ];
        let q75 = QuantTables::from_quality(75).unwrap();
        let q50 = QuantTables::from_quality(50).unwrap();
        let cases = [
            (
                48usize,
                ChainHop2Desc::Selection(Hop2Desc::Crop {
                    in_width: 64,
                    in_height: 48,
                    rect: McuRect::new(0, 0, 3, 2),
                }),
                ChainHop3Desc::Division(Hop2DivDesc::Requantize {
                    width: 48,
                    height: 32,
                    q_in: q75.clone(),
                    q_out: q50,
                }),
            ),
            (
                64,
                ChainHop2Desc::Selection(Hop2Desc::Redact {
                    width: 64,
                    height: 64,
                    boxes: vec![McuRect::new(0, 0, 1, 1)],
                }),
                ChainHop3Desc::Division(Hop2DivDesc::Downscale2x {
                    in_width: 64,
                    in_height: 64,
                    scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT,
                    q_in: q75.clone(),
                    q_out: q75,
                }),
            ),
        ];
        let mut mismatches = 0usize;
        for (i, (h, hop2, hop3)) in cases.iter().enumerate() {
            let d = ChainDescs {
                develop: dev_desc(),
                dct: DctDesc::from_quality(64, *h, 75).unwrap(),
                hop2: hop2.clone(),
                hop3: hop3.clone(),
            };
            let prof = ChainProfiles::derive(64, *h, &d).expect("division chain profiles");
            let mut x = 0x9E37_79B9u64;
            let samples: Vec<u16> = (0..64 * h)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 16_384) as u16
                })
                .collect();
            let sec = ChainSecrets {
                samples: &samples,
                camera_meta: BayerCaptureMeta {
                    cfa: crate::bayer_signer::CfaPhase::Rggb,
                    bits: 14,
                    black: [512, 513, 512, 511],
                    white: 16_383,
                    as_shot_neutral: [1.0; 3],
                    color_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                },
                camera_key_seed: [0x5C; 32],
                seeds: [[0x11; 64], [0x33; 64], [0x44; 64]],
            };
            // The 16-thread repetition of the digest check runs with `slow-tests`.
            let thread_counts: &[usize] = if cfg!(feature = "slow-tests") { &[1, 4, 16] } else { &[1, 4] };
            for &th in thread_counts {
                let (b, hand) =
                    prove_chain(&prof, &d, &sec, &[7u8; 64], th, ProveTweaks::default())
                        .expect("division chain proof");
                if th == 4 {
                    assert!(verify_chain(&prof, &b, 4), "division chain {i} verifies");
                }
                let full_bytes = b.to_bytes().expect("bundle bytes");
                if th == 1 {
                    assert!(ChainBundle::from_bytes(&full_bytes).is_some());
                }
                let hop3_bytes = crate::multihop::encode_chain_hop3(&b.hop3).expect("hop3 bytes");
                let h3_hex = hex_shake(b"zkdrk-hop3-div-golden-v1", &hop3_bytes);
                let ch_hex = chain_digest(&full_bytes, &hand);
                if h3_hex != GOLDEN_HOP3[i] || ch_hex != GOLDEN_CHAIN[i] {
                    eprintln!(
                        "GOLDEN-MISMATCH division_chain_hop3_golden_digest case={i} threads={th} expected_hop3={} actual_hop3={h3_hex} expected_chain={} actual_chain={ch_hex}",
                        GOLDEN_HOP3[i], GOLDEN_CHAIN[i]
                    );
                    mismatches += 1;
                }
            }
        }
        assert_eq!(mismatches, 0, "division chain Hop 3 proof digests changed");
    }

    #[test]
    fn div_sc1_source_matches_explicit_tables() {
        let q90 = QuantTables::from_quality(90).unwrap();
        let q75 = QuantTables::from_quality(75).unwrap();
        let descs = [
            Hop2DivDesc::Requantize { width: 48, height: 32, q_in: q90.clone(), q_out: q75.clone() },
            Hop2DivDesc::Downscale2x {
                in_width: 96,
                in_height: 64,
                scale_shift: 12,
                q_in: q90.clone(),
                q_out: q75.clone(),
            },
            Hop2DivDesc::OrientTone {
                in_width: 48,
                in_height: 32,
                orient: zkd_jpeg_core::Orientation::Rot270,
                tone: zkd_jpeg_core::LinearTone { gain_num_luma: 5, gain_num_chroma: 3, gain_den: 4, dc_offset_luma: -9 },
                q_in: q90.clone(),
                q_out: q75.clone(),
            },
            Hop2DivDesc::OrientTone {
                in_width: 80,
                in_height: 48,
                orient: zkd_jpeg_core::Orientation::FlipH,
                tone: zkd_jpeg_core::LinearTone::identity(),
                q_in: q90,
                q_out: q75,
            },
        ];
        for (idx, desc) in descs.iter().enumerate() {
            let (iw, ih) = desc.in_dims();
            let in_cp = HopCommitProfile::derive(iw, ih, true).unwrap();
            let op = Hop3DivOp::new(desc, &in_cp).unwrap();
            let ell_in = in_cp.ell_plane();
            let ell_w = (op.out_blocks * D).next_power_of_two().trailing_zeros() as usize;
            let mut x = 0x1234_5678_9ABCu64 ^ (idx as u64);
            let blocks: Vec<[i16; D]> = (0..op.in_blocks)
                .map(|_| {
                    std::array::from_fn(|f| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        if f > 8 && (x & 3) != 0 {
                            0
                        } else {
                            ((x % 2048) as i32 - 1024) as i16
                        }
                    })
                })
                .collect();
            let in_coeffs = Coeffs {
                width: iw,
                height: ih,
                mcu_cols: iw / 16,
                mcu_rows: ih / 16,
                blocks,
            };
            let mut tr_chal = Transcript::new(b"div-sc1-chal");
            tr_chal.absorb_u64(b"case", idx as u64);
            let rho_w = tr_chal.challenge_vec_fq4(b"rho_w", ell_w);
            let eq_r_hi = eq_table_ext(&rho_w[6..]);
            let mut rng = Shake256Rng::from_seed(b"div-sc1-mask", &[idx as u8 + 1; 64]);
            let mask = UniSumMask4::sample_uniform(&mut rng, ell_in);
            let delta = sample_fq4_from_rng(&mut rng);

            let q = op.build_q_table(&rho_w, ell_in);
            let s_in = op.build_shifted_input(&in_coeffs, ell_in).unwrap();
            let mut tr_ref = Transcript::new(b"div-sc1-run");
            let expected =
                prove_masked_sc1_fq4_tables_ext(q, s_in, &mask, delta, &mut tr_ref, 1);
            let end_ref = tr_ref.challenge_fq4(b"end");

            for th in [1usize, 3, 16] {
                let mut tr_got = Transcript::new(b"div-sc1-run");
                let mut src = DivSc1Source::new(
                    &op.desc,
                    op.downscale.as_ref(),
                    op.in_mcu_cols,
                    op.out_mcu_cols,
                    op.in_blocks,
                    op.out_blocks,
                    &in_coeffs,
                    &rho_w[..6],
                    &eq_r_hi[..op.out_blocks],
                    ell_in,
                    th,
                )
                .unwrap();
                let got = prove_masked_sc1_source(ell_in, &mut src, &mask, delta, &mut tr_got);
                assert_eq!(got.proof, expected.proof, "case={idx} th={th} proof");
                assert_eq!(got.sigma, expected.sigma, "case={idx} th={th} sigma");
                assert_eq!(got.rho, expected.rho, "case={idx} th={th} rho");
                assert_eq!(got.e_final, expected.e_final, "case={idx} th={th} e_final");
                assert_eq!(got.q_t_eval, expected.q_t_eval, "case={idx} th={th} q_t_eval");
                assert_eq!(got.v_eval, expected.v_eval, "case={idx} th={th} v_eval");
                assert_eq!(got.mask_eval, expected.mask_eval, "case={idx} th={th} mask_eval");
                assert_eq!(tr_got.challenge_fq4(b"end"), end_ref, "case={idx} th={th} tr");
            }
        }
    }

    #[test]
    fn div_edit_and_pack_par_matches_reference() {
        let q90 = QuantTables::from_quality(90).unwrap();
        let q75 = QuantTables::from_quality(75).unwrap();
        let tone = zkd_jpeg_core::LinearTone { gain_num_luma: 3, gain_num_chroma: 2, gain_den: 4, dc_offset_luma: 5 };
        let descs = [
            Hop2DivDesc::Requantize { width: 80, height: 48, q_in: q90.clone(), q_out: q75.clone() },
            Hop2DivDesc::Downscale2x {
                in_width: 96,
                in_height: 64,
                scale_shift: 12,
                q_in: q90.clone(),
                q_out: q75.clone(),
            },
            Hop2DivDesc::OrientTone {
                in_width: 80,
                in_height: 48,
                orient: zkd_jpeg_core::Orientation::Rot90,
                tone,
                q_in: q90.clone(),
                q_out: q75.clone(),
            },
            Hop2DivDesc::OrientTone {
                in_width: 80,
                in_height: 48,
                orient: zkd_jpeg_core::Orientation::Transverse,
                tone: zkd_jpeg_core::LinearTone::identity(),
                q_in: q90.clone(),
                q_out: q90.oriented(zkd_jpeg_core::Orientation::Transverse),
            },
        ];
        for (idx, desc) in descs.iter().enumerate() {
            let (iw, ih) = desc.in_dims();
            let (ow, oh) = desc.out_dims();
            let in_cp = HopCommitProfile::derive(iw, ih, true).unwrap();
            let prof = Hop3DivProfile::derive(&in_cp, ow, oh, desc.rem_planes().unwrap()).unwrap();
            let op = prof.operator(desc).unwrap();
            let mut x = 0xCAFE_BABE_1234u64 ^ (idx as u64);
            let blocks: Vec<[i16; D]> = (0..op.in_blocks)
                .map(|_| {
                    std::array::from_fn(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        ((x % 1800) as i32 - 900) as i16
                    })
                })
                .collect();
            let src = Coeffs { width: iw, height: ih, mcu_cols: iw / 16, mcu_rows: ih / 16, blocks };
            let enc = match desc {
                Hop2DivDesc::Requantize { q_in, q_out, .. } => {
                    zkd_jpeg_core::requantize(&src, q_in, q_out).unwrap()
                }
                Hop2DivDesc::Downscale2x { q_in, q_out, .. } => {
                    op.downscale.as_ref().unwrap().downscale_2x(&src, q_in, q_out).unwrap()
                }
                Hop2DivDesc::OrientTone { orient, tone, q_in, q_out, .. } => {
                    zkd_jpeg_core::orient_tone_requantize(&src, *orient, tone, q_in, q_out).unwrap()
                }
            };
            let (ref_c, ref_r) = (enc.coeffs, enc.remainders);
            let k_scale = desc.scale();
            let q_out = desc.q_out();
            let mut ref_p = vec![vec![0u64; op.out_blocks]; prof.l_rem];
            for (blk_idx, r_blk) in ref_r.iter().enumerate() {
                let qt = q_out.for_block(blk_idx % MCU_BLOCKS);
                for f in 0..D {
                    let bits = zkd_jpeg_core::decompose_remainder(
                        r_blk[f],
                        k_scale,
                        u64::from(qt[f]),
                        prof.l_rem,
                    )
                    .unwrap();
                    for (j, &b) in bits.iter().enumerate() {
                        ref_p[j][blk_idx] |= u64::from(b) << f;
                    }
                }
            }
            let ref_m = crate::rangeproof::build_col_masks_from_packed_planes(
                &ref_p,
                prof.rem_params.m,
                prof.r_plane_rem,
                1,
            );

            for th in [1usize, 3, 16] {
                let (got_c, got_r) = op.apply_with_remainders_par(&src, th).unwrap();
                assert_eq!(got_c, ref_c, "case={idx} th={th} coeffs");
                assert_eq!(got_r, ref_r, "case={idx} th={th} remainders");
                let (got_p, got_m) =
                    op.pack_remainders(&got_r, prof.rem_params.m, prof.r_plane_rem, th).unwrap();
                assert_eq!(got_p, ref_p, "case={idx} th={th} packed");
                assert_eq!(got_m, ref_m, "case={idx} th={th} col_masks");
            }
        }
    }

    #[test]
    fn pub_jpeg_digest_and_canonical_decode_match_reference() {
        let q85 = QuantTables::from_quality(85).unwrap();
        let q72 = QuantTables::from_quality(72).unwrap();
        let meta = [
            MetadataSegment { marker: 1, payload: b"Exif\0\0hdr".to_vec() },
            MetadataSegment { marker: 2, payload: vec![0xAB; 19] },
            MetadataSegment { marker: 13, payload: b"iptc-tag".to_vec() },
        ];

        // 1. Differential test on `compute_pub_jpeg_statement_digest` across sizes (including >256
        // blocks and odd tails), extreme i16 values, and empty/non-empty metadata.
        for &(w, h) in &[(16usize, 16usize), (96, 80), (160, 160)] {
            let n_blocks = (w / 16) * (h / 16) * MCU_BLOCKS;
            let mut s = 0xD1B5_4A32_D192_ED03u64 ^ ((w * 31 + h) as u64);
            let mut blocks = Vec::with_capacity(n_blocks);
            for bi in 0..n_blocks {
                blocks.push(std::array::from_fn(|fi| match (bi * 64 + fi) % 13 {
                    0 => i16::MIN,
                    1 => COEFF_MIN,
                    2 => -1,
                    3 => 0,
                    4 => 1,
                    5 => COEFF_MAX,
                    6 => i16::MAX,
                    _ => {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        s as i16
                    }
                }));
            }
            let coeffs = Coeffs::new(w, h, blocks).unwrap();
            for m_slice in [&[][..], &meta[..]] {
                let got = compute_pub_jpeg_statement_digest(&coeffs, &q85, m_slice);
                let exp = compute_pub_jpeg_statement_digest_ref(&coeffs, &q85, m_slice);
                assert_eq!(got, exp, "digest mismatch for {w}x{h} meta={}", m_slice.len());
            }
        }

        // 2. Canonical JPEG decode + zig-zag re-encode check, exact out-of-range error reporting,
        // and non-canonical byte rejection.
        let mut s = 0x517C_C1B7_2722_0A95u64;
        let blocks: Vec<[i16; D]> = (0..6 * MCU_BLOCKS)
            .map(|_| {
                std::array::from_fn(|fi| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    if fi == 0 {
                        ((s % 1600) as i32 - 800) as i16
                    } else {
                        ((s % 401) as i32 - 200) as i16
                    }
                })
            })
            .collect();
        let coeffs = Coeffs::new(48, 32, blocks).unwrap();
        let canonical_jpeg = write_baseline_jpeg_with_metadata(&coeffs, &q85, &meta).unwrap();
        let decoded = decode_canonical_baseline_jpeg(&canonical_jpeg).unwrap();
        assert_eq!(decoded.coeffs, coeffs);
        assert_eq!(decoded.qtables, q85);
        assert_eq!(decoded.metadata, meta);
        assert_eq!(
            decoded.statement_digest,
            compute_pub_jpeg_statement_digest_ref(&coeffs, &q85, &meta),
        );

        let mut trailing = canonical_jpeg.clone();
        trailing.push(0x00);
        assert!(matches!(
            decode_canonical_baseline_jpeg(&trailing),
            Err(Hop3Error::NonCanonicalJpeg(_)) | Err(Hop3Error::JpegRef(_)),
        ));

        // Craft a baseline-Huffman-valid JPEG whose second luma DC coefficient is 1025 (> COEFF_MAX
        // = 1023) while keeping its DC differential `1025 - 500 == 525 <= 2047`.
        let mut oor_zz = vec![[0i16; 64]; MCU_BLOCKS];
        oor_zz[0][0] = 500;
        oor_zz[1][0] = 1025;
        let oor_jpeg = write_baseline_jpeg_zigzag_with_metadata(16, 16, &oor_zz, &q85, &[]).unwrap();
        assert_eq!(
            decode_canonical_baseline_jpeg(&oor_jpeg),
            Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange { index: D, value: 1025 })),
        );

        // 3. Direct division prover (`prove_hop3_div_with_metadata`) matches the decode-based path
        // across thread counts (`1, 4, 16`) with public metadata and verifies.
        let desc = Hop2DivDesc::Requantize { width: 48, height: 32, q_in: q85.clone(), q_out: q72 };
        for zk_mode in [false, true] {
            let in_cp = HopCommitProfile::derive(48, 32, zk_mode).unwrap();
            let prof = Hop3DivProfile::derive(&in_cp, 48, 32, desc.rem_planes().unwrap()).unwrap();
            let op = prof.operator(&desc).unwrap();
            let blind_seed = [0x6Au8; zk::SECRET_SEED_BYTES];
            let opt_seed = zk_mode.then_some(&blind_seed);
            let in_commit = in_cp.commit(&coeffs, opt_seed, 2).unwrap();
            let binding = [0x3Cu8; 64];

            let (ref_out, ref_rem) = op.apply_with_remainders_par(&coeffs, 1).unwrap();
            let ref_jpeg = write_baseline_jpeg_with_metadata(&ref_out, desc.q_out(), &meta).unwrap();
            let (rem_p, rem_m) =
                op.pack_remainders(&ref_rem, prof.rem_params.m, prof.r_plane_rem, 1).unwrap();
            let mut rng_ref = Shake256Rng::from_seed(
                b"test-hop3-div-meta",
                &[0x91; zk::SECRET_SEED_BYTES],
            );
            let ref_proof = prove_hop3_div_with_packed_witness(
                &prof, &binding, &in_commit, &coeffs, &rem_p, &rem_m, &desc, &ref_jpeg, opt_seed,
                &mut rng_ref, 1,
            )
            .unwrap();
            assert!(verify_hop3_div(&prof, &binding, &in_commit.u, &desc, &ref_jpeg, &ref_proof, 1));

            for th in [1usize, 4, 16] {
                let mut rng = Shake256Rng::from_seed(
                    b"test-hop3-div-meta",
                    &[0x91; zk::SECRET_SEED_BYTES],
                );
                let (got_jpeg, got_out, got_proof) = prove_hop3_div_with_metadata(
                    &prof, &binding, &in_commit, &coeffs, &desc, opt_seed, &mut rng, th, None, &meta,
                )
                .unwrap();
                assert_eq!(got_out, ref_out, "zk={zk_mode} th={th} out_coeffs");
                assert_eq!(got_jpeg, ref_jpeg, "zk={zk_mode} th={th} jpeg_bytes");
                assert!(
                    verify_hop3_div(&prof, &binding, &in_commit.u, &desc, &got_jpeg, &got_proof, 2),
                    "zk={zk_mode} th={th} verify",
                );
                let stripped = write_baseline_jpeg_with_metadata(&got_out, desc.q_out(), &[]).unwrap();
                assert!(
                    !verify_hop3_div(&prof, &binding, &in_commit.u, &desc, &stripped, &got_proof, 1),
                    "zk={zk_mode} th={th} stripped metadata must reject",
                );
            }
        }
    }

    #[test]
    fn eval_weighted_output_matches_linear_reference() {
        let q85 = QuantTables::from_quality(85).unwrap();
        let q72 = QuantTables::from_quality(72).unwrap();
        let descs = [
            Hop2DivDesc::Requantize { width: 16, height: 16, q_in: q85.clone(), q_out: q72.clone() },
            Hop2DivDesc::Requantize { width: 48, height: 32, q_in: q85.clone(), q_out: q72.clone() },
            Hop2DivDesc::Requantize { width: 128, height: 112, q_in: q85.clone(), q_out: q72.clone() },
            Hop2DivDesc::Downscale2x {
                in_width: 64,
                in_height: 64,
                q_in: q85.clone(),
                q_out: q72.clone(),
                scale_shift: 16,
            },
        ];

        let mut rng = Shake256Rng::from_seed(b"test-eval-weighted-out", &[0x5Au8; zk::SECRET_SEED_BYTES]);
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };

        for desc in &descs {
            let (in_w, in_h) = desc.in_dims();
            let (out_w, out_h) = desc.out_dims();
            let in_cp = HopCommitProfile::derive(in_w, in_h, true).unwrap();
            let prof = Hop3DivProfile::derive(&in_cp, out_w, out_h, desc.rem_planes().unwrap()).unwrap();
            let op = prof.operator(desc).unwrap();
            let n_blocks = op.out_blocks;
            let ell_out = (n_blocks * D).next_power_of_two().trailing_zeros() as usize;
            let rho_w: Vec<Fq4> = (0..ell_out).map(|_| sample_fq4_from_rng(&mut rng)).collect();

            // 1. All-zero blocks.
            let zeros = Coeffs::new(out_w, out_h, vec![[0i16; D]; n_blocks]).unwrap();
            assert_eq!(
                op.eval_weighted_output(&zeros, &rho_w),
                op.eval_weighted_output_linear(&zeros, &rho_w),
            );

            // 2. Sparse realistic blocks (mostly zero, some all-zero blocks, boundary values).
            let mut sparse_blocks = vec![[0i16; D]; n_blocks];
            for (bi, blk) in sparse_blocks.iter_mut().enumerate() {
                if bi % 3 == 0 {
                    continue;
                }
                blk[0] = match bi % 5 {
                    0 => COEFF_MIN,
                    1 => COEFF_MAX,
                    2 => -1,
                    3 => 1,
                    _ => ((next() % 2048) as i32 - 1024) as i16,
                };
                for f in [1usize, 3, 7, 15, 63] {
                    if (next() & 1) == 0 {
                        blk[f] = ((next() % 2047) as i32 - 1023) as i16;
                    }
                }
            }
            let sparse = Coeffs::new(out_w, out_h, sparse_blocks).unwrap();
            assert_eq!(
                op.eval_weighted_output(&sparse, &rho_w),
                op.eval_weighted_output_linear(&sparse, &rho_w),
            );

            // 3. Dense random + worst-case extremes (`COEFF_MIN`, `COEFF_MAX`).
            let dense_blocks: Vec<[i16; D]> = (0..n_blocks)
                .map(|bi| {
                    std::array::from_fn(|fi| match (bi * D + fi) % 9 {
                        0 => COEFF_MIN,
                        1 => COEFF_MAX,
                        2 => -1,
                        3 => 0,
                        4 => 1,
                        _ => ((next() % 2048) as i32 - 1024) as i16,
                    })
                })
                .collect();
            let dense = Coeffs::new(out_w, out_h, dense_blocks).unwrap();
            let lin_dense = op.eval_weighted_output_linear(&dense, &rho_w);
            assert_eq!(op.eval_weighted_output(&dense, &rho_w), lin_dense);
            for th in [1usize, 2, 4] {
                assert_eq!(op.eval_weighted_output_par(&zeros, &rho_w, th), op.eval_weighted_output_linear(&zeros, &rho_w));
                assert_eq!(op.eval_weighted_output_par(&sparse, &rho_w, th), op.eval_weighted_output_linear(&sparse, &rho_w));
                assert_eq!(op.eval_weighted_output_par(&dense, &rho_w, th), lin_dense);
            }

            // 4. Out-of-range error reporting must match exactly across thread counts (including
            //    earliest-index determinism when multiple blocks are out of range).
            for &bad_val in &[COEFF_MIN - 1, COEFF_MAX + 1, i16::MIN, i16::MAX] {
                let mut bad = zeros.clone();
                bad.blocks[n_blocks - 1][17] = bad_val;
                if n_blocks > 4 {
                    bad.blocks[2][9] = bad_val;
                }
                let expected_err = op.eval_weighted_output_linear(&bad, &rho_w);
                assert_eq!(op.eval_weighted_output(&bad, &rho_w), expected_err);
                for th in [1usize, 2, 4] {
                    assert_eq!(op.eval_weighted_output_par(&bad, &rho_w, th), expected_err);
                }
                assert!(matches!(
                    expected_err,
                    Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange { value, .. })) if value == bad_val
                ));
            }
        }
    }

    #[test]
    fn canonical_jpeg_streaming_matches_reencode_fuzz() {
        use jpeg_ref::entropy::HuffmanEncoder;
        use jpeg_ref::parse::{
            DhtTable, TableClass, ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS,
            ANNEX_K_AC_LUMINANCE_BITS, ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS,
            ANNEX_K_DC_CHROMINANCE_VALS, ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
        };

        let check_equiv = |bytes: &[u8], label: &str| {
            let got = decode_canonical_baseline_jpeg(bytes);
            let exp = decode_canonical_baseline_jpeg_ref(bytes);
            assert_eq!(
                got.is_ok(),
                exp.is_ok(),
                "accept-set mismatch on {label}: got={got:?}, exp={exp:?}"
            );
            if let (Ok(g), Ok(e)) = (got, exp) {
                assert_eq!(g, e, "decoded payload mismatch on {label}");
            }
        };

        let q85 = QuantTables::from_quality(85).unwrap();
        let q50 = QuantTables::from_quality(50).unwrap();
        let mut st = 0xA076_1D64_78BD_642Fu64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };

        // Helper to assemble a raw JPEG with a custom destuffed ECS bitstream.
        let build_with_raw_ecs = |base_jpeg: &[u8], raw_ecs: &[u8]| -> Vec<u8> {
            let hdr_len = CANONICAL_SOI_APP0.len() + CANONICAL_HEADER_SUFFIX_LEN;
            let mut out = Vec::with_capacity(hdr_len + raw_ecs.len() + 2);
            out.extend_from_slice(&base_jpeg[..hdr_len]);
            out.extend_from_slice(raw_ecs);
            out.extend_from_slice(&[0xFF, 0xD9]);
            out
        };

        // 1. Valid canonical JPEGs across geometries, sparsity regimes, extreme values, and metadata.
        let mut corpus: Vec<Vec<u8>> = Vec::new();
        for &(w, h) in &[(16usize, 16usize), (32, 16), (48, 32), (64, 48)] {
            let n_blocks = (w / 16) * (h / 16) * MCU_BLOCKS;
            for mode in 0..5usize {
                let mut blocks = vec![[0i16; D]; n_blocks];
                for (bi, blk) in blocks.iter_mut().enumerate() {
                    match mode {
                        // All zero.
                        0 => {}
                        // Sparse realistic blocks with occasional high-frequency nonzeros.
                        1 => {
                            blk[0] = ((next() % 512) as i32 - 256) as i16;
                            for f in 1..64 {
                                if (next() & 7) == 0 {
                                    blk[f] = ((next() % 65) as i32 - 32) as i16;
                                }
                            }
                        }
                        // Long zero runs exercising ZRL (0xF0) + final index 63 nonzero.
                        2 => {
                            blk[0] = ((next() % 2048) as i32 - 1024) as i16;
                            blk[63] = if (bi & 1) == 0 { 1 } else { -1 };
                            if bi % 3 == 0 {
                                blk[35] = 42;
                            }
                        }
                        // Extreme DC swings (+/-1024 <-> +1023) and max AC (+/-1023), forcing 0xFF bytes.
                        3 => {
                            blk[0] = if (bi & 1) == 0 { COEFF_MAX } else { COEFF_MIN };
                            for f in 1..64 {
                                if (next() & 3) == 0 {
                                    blk[f] = if (next() & 1) == 0 { 1023 } else { -1023 };
                                }
                            }
                        }
                        // Dense random across all categories.
                        _ => {
                            blk[0] = ((next() % 2048) as i32 - 1024) as i16;
                            for f in 1..64 {
                                blk[f] = ((next() % 2047) as i32 - 1023) as i16;
                            }
                        }
                    }
                }
                let coeffs = Coeffs::new(w, h, blocks).unwrap();
                let qt = if (mode & 1) == 0 { &q85 } else { &q50 };
                let meta: Vec<MetadataSegment> = if mode == 1 {
                    vec![
                        MetadataSegment { marker: 1, payload: b"Exif\0\0fuzz".to_vec() },
                        MetadataSegment { marker: 2, payload: vec![0xFF, 0xD9, 0xFF, 0xDB, 0x00] },
                        MetadataSegment { marker: 13, payload: Vec::new() },
                    ]
                } else {
                    Vec::new()
                };
                let jpeg = write_baseline_jpeg_with_metadata(&coeffs, qt, &meta).unwrap();
                check_equiv(&jpeg, &format!("valid {w}x{h} mode={mode}"));
                corpus.push(jpeg);
            }
        }

        // 2. Targeted non-canonical ECS encodings (ZRL+EOB, trailing ZRL at k=64, 0-bit padding,
        // extra ECS bytes, embedded RST0, double 0xFF fill, fill before EOI).
        let base_16 = &corpus[0]; // 16x16 all-zero, no metadata.
        let make_enc = |class, id, bits, vals: &[u8]| {
            HuffmanEncoder::from_dht(&DhtTable {
                class,
                id,
                bits,
                huffval: vals.to_vec(),
                is_annex_k_default: true,
            })
            .unwrap()
        };
        let dc0 = make_enc(TableClass::Dc, 0, ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS);
        let dc1 = make_enc(TableClass::Dc, 1, ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS);
        let ac0 = make_enc(TableClass::Ac, 0, ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS);
        let ac1 = make_enc(TableClass::Ac, 1, ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS);

        let pack_bits = |bits: &[(u16, u8)], pad_bit: u8| -> Vec<u8> {
            let mut destuffed = Vec::new();
            let mut cur = 0u8;
            let mut n = 0u8;
            for &(v, len) in bits {
                for i in (0..len).rev() {
                    cur = (cur << 1) | (((v >> i) & 1) as u8);
                    n += 1;
                    if n == 8 {
                        destuffed.push(cur);
                        cur = 0;
                        n = 0;
                    }
                }
            }
            if n > 0 {
                for _ in n..8 {
                    cur = (cur << 1) | (pad_bit & 1);
                }
                destuffed.push(cur);
            }
            jpeg_ref::entropy::restuff_ecs(&destuffed, &[])
        };

        // 2a. Non-canonical ZRL (0xF0) followed immediately by EOB (0x00) in block 0.
        {
            let mut toks = vec![
                dc0.encode(0).unwrap(),
                ac0.encode(0xF0).unwrap(),
                ac0.encode(0x00).unwrap(),
            ];
            for b in 1..6 {
                let (dc, ac) = if b < 4 { (&dc0, &ac0) } else { (&dc1, &ac1) };
                toks.push(dc.encode(0).unwrap());
                toks.push(ac.encode(0x00).unwrap());
            }
            let bad = build_with_raw_ecs(base_16, &pack_bits(&toks, 1));
            assert!(decode_canonical_baseline_jpeg(&bad).is_err());
            check_equiv(&bad, "non-canonical ZRL before EOB");
        }

        // 2b. Non-canonical trailing ZRL ending at k == 64 (nonzero AC at k=47, then ZRL).
        {
            let mut toks = vec![
                dc0.encode(0).unwrap(),
                ac0.encode(0xF0).unwrap(), // k: 1 -> 17
                ac0.encode(0xF0).unwrap(), // k: 17 -> 33
                ac0.encode(0xE1).unwrap(), // run=14 -> k=47, size=1
                (1, 1),                    // amplitude=+1 -> k=48
                ac0.encode(0xF0).unwrap(), // trailing ZRL: k=48 -> 64 (non-canonical!)
            ];
            for b in 1..6 {
                let (dc, ac) = if b < 4 { (&dc0, &ac0) } else { (&dc1, &ac1) };
                toks.push(dc.encode(0).unwrap());
                toks.push(ac.encode(0x00).unwrap());
            }
            let bad = build_with_raw_ecs(base_16, &pack_bits(&toks, 1));
            assert!(decode_canonical_baseline_jpeg(&bad).is_err());
            check_equiv(&bad, "non-canonical trailing ZRL at k=64");
        }

        // 2c. Zero-bit padding on the final partial byte (DC=+1 in block 0 makes total bits 34,
        // leaving 6 padding bits in the final byte).
        {
            let mut toks = vec![
                dc0.encode(1).unwrap(),
                (1, 1),
                ac0.encode(0x00).unwrap(),
            ];
            for b in 1..6 {
                let (dc, ac) = if b < 4 { (&dc0, &ac0) } else { (&dc1, &ac1) };
                toks.push(dc.encode(0).unwrap());
                toks.push(ac.encode(0x00).unwrap());
            }
            let good_pad = build_with_raw_ecs(base_16, &pack_bits(&toks, 1));
            let zero_pad = build_with_raw_ecs(base_16, &pack_bits(&toks, 0));
            assert!(decode_canonical_baseline_jpeg(&good_pad).is_ok());
            assert!(decode_canonical_baseline_jpeg(&zero_pad).is_err());
            check_equiv(&good_pad, "canonical 1-bit padding");
            check_equiv(&zero_pad, "non-canonical 0-bit padding");
        }

        // 2d. Extra trailing byte inside ECS, embedded RST0, double 0xFF, fill before EOI, DRI 0.
        let hdr_len = CANONICAL_SOI_APP0.len() + CANONICAL_HEADER_SUFFIX_LEN;
        let orig_ecs = &base_16[hdr_len..base_16.len() - 2];
        {
            let mut extra_zero = orig_ecs.to_vec();
            extra_zero.push(0x00);
            check_equiv(&build_with_raw_ecs(base_16, &extra_zero), "extra 0x00 in ECS");

            let mut extra_ff = orig_ecs.to_vec();
            extra_ff.extend_from_slice(&[0xFF, 0x00]);
            check_equiv(&build_with_raw_ecs(base_16, &extra_ff), "extra 0xFF 0x00 in ECS");

            let mut with_rst0 = orig_ecs.to_vec();
            with_rst0.extend_from_slice(&[0xFF, 0xD0]);
            check_equiv(&build_with_raw_ecs(base_16, &with_rst0), "embedded RST0 in ECS");

            let mut fill_eoi = base_16.clone();
            let pos = fill_eoi.len() - 2;
            fill_eoi.insert(pos, 0xFF);
            check_equiv(&fill_eoi, "0xFF fill before EOI");

            let mut with_dri0 = base_16.clone();
            with_dri0.splice(hdr_len - 14..hdr_len - 14, [0xFF, 0xDD, 0x00, 0x04, 0x00, 0x00]);
            check_equiv(&with_dri0, "inserted DRI 0");

            let mut with_com = base_16.clone();
            with_com.splice(20..20, [0xFF, 0xFE, 0x00, 0x04, b'h', b'i']);
            check_equiv(&with_com, "inserted COM segment");

            let mut late_app1 = base_16.clone();
            late_app1.splice(20 + 69..20 + 69, [0xFF, 0xE1, 0x00, 0x04, b'a', b'b']);
            check_equiv(&late_app1, "inserted APP1 after DQT0");
        }

        // 2e. Boundary out-of-range DC values across luma and chroma blocks (`-1025`, `1024`,
        //     multi-block differential drift) and per-frequency AC natural-order sweep.
        for &(blk_idx, prev_dc, bad_dc) in &[
            (0usize, 0i16, 1024i16),
            (0, 0, -1025),
            (1, 500, 1024),
            (2, -600, -1025),
            (4, 0, 1024),
            (5, 0, -1025),
        ] {
            let mut oor_zz = vec![[0i16; 64]; MCU_BLOCKS];
            if blk_idx > 0 && blk_idx < 4 {
                oor_zz[blk_idx - 1][0] = prev_dc;
            }
            oor_zz[blk_idx][0] = bad_dc;
            let oor_jpeg =
                write_baseline_jpeg_zigzag_with_metadata(16, 16, &oor_zz, &q85, &[]).unwrap();
            let got = decode_canonical_baseline_jpeg(&oor_jpeg);
            let exp = decode_canonical_baseline_jpeg_ref(&oor_jpeg);
            assert_eq!(got, exp, "DC OOR exact error mismatch blk={blk_idx} val={bad_dc}");
            assert_eq!(
                got,
                Err(Hop3Error::Hop2(Hop2Error::CoeffOutOfRange {
                    index: blk_idx * D,
                    value: bad_dc,
                }))
            );
        }
        for f in 1..64usize {
            let mut zz = vec![[0i16; 64]; MCU_BLOCKS];
            zz[f % MCU_BLOCKS][0] = if (f & 1) == 0 { COEFF_MIN } else { COEFF_MAX };
            zz[f % MCU_BLOCKS][f] = if (f & 2) == 0 { 1023 } else { -1023 };
            let jpeg = write_baseline_jpeg_zigzag_with_metadata(16, 16, &zz, &q85, &[]).unwrap();
            check_equiv(&jpeg, &format!("single-ac-freq-{f}"));
        }

        // 3. Random fuzz mutations across the corpus: bit flips, truncations, insertions, deletions.
        for (ci, base) in corpus.iter().enumerate() {
            // Bit flips at random positions (covering header, metadata, ECS, padding, EOI).
            for trial in 0..40usize {
                let mut m = base.clone();
                let pos = (next() as usize) % m.len();
                let bit = 1u8 << ((next() as u8) & 7);
                m[pos] ^= bit;
                check_equiv(&m, &format!("corpus[{ci}] flip#{trial}@{pos}"));
            }
            // Systematic bit flips in the last 3 bytes (ECS padding + EOI).
            for back in 1..=3usize.min(base.len()) {
                for bit in 0..8u8 {
                    let mut m = base.clone();
                    let pos = m.len() - back;
                    m[pos] ^= 1u8 << bit;
                    check_equiv(&m, &format!("corpus[{ci}] tail-{back} bit{bit}"));
                }
            }
            // Random truncations and insertions.
            for trial in 0..15usize {
                let cut = (next() as usize) % base.len();
                check_equiv(&base[..cut], &format!("corpus[{ci}] trunc#{trial}@{cut}"));

                let mut ins = base.clone();
                let pos = (next() as usize) % (ins.len() + 1);
                ins.insert(pos, (next() & 0xFF) as u8);
                check_equiv(&ins, &format!("corpus[{ci}] ins#{trial}@{pos}"));
            }
        }
    }
}
