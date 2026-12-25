//! Exact integer baseline 4:2:0 JPEG encoder and coefficient-domain image edits.
//!
//! This crate defines deterministic integer semantics for:
//! 1. **Forward MCU transform ([`McuOperator`], [`encode_coeffs`])**: maps each `16x16` RGB MCU
//!    (`768` bytes) through BT.601 full-range RGB -> 4:2:0 YCbCr and six `8x8` orthonormal forward
//!    DCTs via one integer matrix `M_mcu = round(K * M_R) in Z^{384 x 768}` (`K = 2^k`, default
//!    `k = 16`), followed by exact Euclidean quantization
//!    `K * Q_f * q_f + rem_f - S_f = (M_mcu * w)_f`, `rem_f in [0, K * Q_f)`.
//! 2. **Weighted remainder bit-planes ([`weighted_planes`], [`decompose_remainder`])**: exact
//!    non-slack bit weights representing `[0, K * Q_f - 1]` with `L_f = ceil(log2(K * Q_f))`
//!    planes, padded with zero weights to a common plane count.
//! 3. **Coefficient-domain edits ([`edits`])**: MCU-aligned crop, MCU-aligned redaction
//!    (fill `128` = all-zero MCU), pixelation (zero AC), exact requantization `Q -> Q'`, and
//!    `2x` downscale on `2x2` MCU groups via `R_int = round(K * R)`.
//! 4. **Canonical baseline JPEG serialization ([`write_baseline_jpeg`])**: `SOF0`, 4:2:0, JFIF
//!    `APP0`, `DQT`, Annex K `DHT`, optional `DRI`, `SOS`, restuffed `ECS`, and `EOI`.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod edits;
pub mod metadata;
pub mod operator;
pub mod orient;
pub mod planes;
pub mod types;
#[cfg(feature = "std")]
pub mod writer;

#[cfg(feature = "std")]
pub use edits::{DownscaleOperator, downscale_2x};
pub use edits::{crop_mcu, pixelate_blocks, pixelate_mcu, redact_mcu, requantize};
pub use metadata::metadata_orientation_is_identity;
pub use orient::{LinearTone, Orientation, orient_tone_requantize, orient_tone_source_map};
pub use operator::{McuOperator, encode_coeffs, encode_coeffs_with_remainders};
pub use planes::{
    decompose_remainder, mcu_plane_weights, plane_count, recompose_remainder, weighted_planes,
    weighted_planes_padded,
};
pub use types::{
    ANNEX_K_CHROMA_BASE, ANNEX_K_LUMA_BASE, Coeffs, DEFAULT_SCALE_SHIFT, EncodedCoeffs,
    JpegCoreError, MAX_QUANT_VAL, MAX_SCALE_SHIFT, MCU_BLOCKS, MCU_COEFFS, MCU_INPUT_LEN,
    MCU_PIXELS, MIN_SCALE_SHIFT, McuBlocks, McuRect, McuRemainders, NATURAL_TO_ZIGZAG, QuantTables,
    ZIGZAG_TO_NATURAL,
};
#[cfg(feature = "std")]
pub use writer::{
    MetadataSegment, validate_metadata_segments, write_baseline_jpeg,
    write_baseline_jpeg_with_metadata, write_baseline_jpeg_with_restart,
    write_baseline_jpeg_zigzag_with_metadata,
};

#[cfg(feature = "std")]
use operator::{BT601_CB, BT601_CR, BT601_Y, dct_1d_basis};

/// Floating-point reference 4:2:0 DCT encoder (BT.601 full-range RGB -> YCbCr, 2x2 chroma box
/// averaging, orthonormal 2D DCT, floor-half quantization `floor(D / Q + 0.5)`).
///
/// Intended as a fidelity baseline for comparing [`McuOperator`] across scale factors `K = 2^k`.
#[cfg(feature = "std")]
pub fn encode_coeffs_f64(
    rgb: &[u8],
    width: usize,
    height: usize,
    qtables: &QuantTables,
) -> Result<Coeffs, JpegCoreError> {
    let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;
    qtables.validate()?;
    let expected = width * height * 3;
    if rgb.len() != expected {
        return Err(JpegCoreError::BufferLengthMismatch {
            expected,
            actual: rgb.len(),
        });
    }

    let c = dct_1d_basis();
    let mut blocks = Vec::with_capacity(mcu_cols * mcu_rows * MCU_BLOCKS);

    for mr in 0..mcu_rows {
        let y0 = mr * 16;
        for mc in 0..mcu_cols {
            let x0 = mc * 16;

            // Convert the 16x16 RGB MCU to level-shifted Y, Cb, Cr in f64.
            let mut y_tile = [0.0_f64; 256];
            let mut cb_tile = [0.0_f64; 256];
            let mut cr_tile = [0.0_f64; 256];
            for r in 0..16 {
                for col in 0..16 {
                    let p = ((y0 + r) * width + (x0 + col)) * 3;
                    let rv = f64::from(rgb[p]);
                    let gv = f64::from(rgb[p + 1]);
                    let bv = f64::from(rgb[p + 2]);
                    let idx = r * 16 + col;
                    y_tile[idx] = BT601_Y[0] * rv + BT601_Y[1] * gv + BT601_Y[2] * bv - 128.0;
                    cb_tile[idx] = BT601_CB[0] * rv + BT601_CB[1] * gv + BT601_CB[2] * bv;
                    cr_tile[idx] = BT601_CR[0] * rv + BT601_CR[1] * gv + BT601_CR[2] * bv;
                }
            }

            // Four 8x8 Y blocks.
            for blk in 0..4usize {
                let by = (blk / 2) * 8;
                let bx = (blk % 2) * 8;
                let mut spatial = [0.0_f64; 64];
                for r in 0..8 {
                    for col in 0..8 {
                        spatial[r * 8 + col] = y_tile[(by + r) * 16 + (bx + col)];
                    }
                }
                let dct = fdct_2d_f64(&c, &spatial);
                blocks.push(quantize_block_floor_half(&dct, &qtables.luma));
            }

            // 2x2 averaged Cb and Cr 8x8 blocks.
            let mut cb_ds = [0.0_f64; 64];
            let mut cr_ds = [0.0_f64; 64];
            for r in 0..8 {
                for col in 0..8 {
                    let i00 = (2 * r) * 16 + (2 * col);
                    let i01 = i00 + 1;
                    let i10 = i00 + 16;
                    let i11 = i10 + 1;
                    cb_ds[r * 8 + col] =
                        0.25 * (cb_tile[i00] + cb_tile[i01] + cb_tile[i10] + cb_tile[i11]);
                    cr_ds[r * 8 + col] =
                        0.25 * (cr_tile[i00] + cr_tile[i01] + cr_tile[i10] + cr_tile[i11]);
                }
            }
            let cb_dct = fdct_2d_f64(&c, &cb_ds);
            let cr_dct = fdct_2d_f64(&c, &cr_ds);
            blocks.push(quantize_block_floor_half(&cb_dct, &qtables.chroma));
            blocks.push(quantize_block_floor_half(&cr_dct, &qtables.chroma));
        }
    }

    Ok(Coeffs {
        width,
        height,
        mcu_cols,
        mcu_rows,
        blocks,
    })
}

#[cfg(feature = "std")]
fn fdct_2d_f64(c: &[[f64; 8]; 8], spatial: &[f64; 64]) -> [f64; 64] {
    let mut tmp = [0.0_f64; 64];
    for r in 0..8 {
        for v in 0..8 {
            let mut sum = 0.0_f64;
            for col in 0..8 {
                sum += spatial[r * 8 + col] * c[v][col];
            }
            tmp[r * 8 + v] = sum;
        }
    }
    let mut out = [0.0_f64; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut sum = 0.0_f64;
            for r in 0..8 {
                sum += c[u][r] * tmp[r * 8 + v];
            }
            out[u * 8 + v] = sum;
        }
    }
    out
}

#[cfg(feature = "std")]
fn quantize_block_floor_half(dct: &[f64; 64], qtab: &[u16; 64]) -> [i16; 64] {
    let mut out = [0i16; 64];
    for f in 0..64 {
        let q = (dct[f] / f64::from(qtab[f]) + 0.5_f64).floor() as i64;
        out[f] = q as i16;
    }
    out
}

/// Compute Peak Signal-to-Noise Ratio (dB) between two equal-length 8-bit RGB buffers.
/// Returns `f64::INFINITY` when the buffers are identical.
#[cfg(feature = "std")]
pub fn psnr_rgb(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return f64::INFINITY;
    }
    let mut mse_sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = f64::from(x) - f64::from(y);
        mse_sum += diff * diff;
    }
    if mse_sum == 0.0 {
        return f64::INFINITY;
    }
    let mse = mse_sum / (a.len() as f64);
    10.0_f64 * (255.0_f64 * 255.0_f64 / mse).log10()
}
