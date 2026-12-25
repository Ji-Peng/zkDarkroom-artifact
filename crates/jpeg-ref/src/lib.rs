//! Bit-exact reference model of a baseline sequential JPEG decoder (SOF0, 8-bit, Huffman).
//!
//! Pipeline stages are exposed as separate modules with explicit integer semantics:
//! 1. [`parse`]: marker walk, SOF/DQT/DHT/DRI/SOS headers, ECS range, EOI and trailing bytes.
//! 2. [`entropy`]: ECS destuffing, Huffman decoding with full token trace, and inverse encoding.
//! 3. [`idct`]: dequantization and libjpeg `islow` accurate integer 8x8 inverse DCT.
//! 4. [`upsample`]: libjpeg-turbo fancy (triangle) chroma upsampling and nearest-neighbor replication.
//! 5. [`colour`]: libjpeg fixed-point YCbCr -> RGB conversion (`SCALEBITS = 16`).

pub mod colour;
pub mod downsample;
pub mod encode;
pub mod encode_colour;
pub mod entropy;
pub mod error;
pub mod fdct;
pub mod idct;
pub mod parse;
pub mod resize;
pub mod upsample;

pub use error::JpegError;
pub use upsample::UpsampleMode;

/// Decoded 8-bit RGB image in row-major interleaved byte order (`R, G, B, R, G, B, ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Decode a baseline sequential JPEG byte buffer to an interleaved RGB image using
/// libjpeg-turbo's default fancy chroma upsampling.
pub fn decode(bytes: &[u8]) -> Result<RgbImage, JpegError> {
    decode_with_options(bytes, UpsampleMode::Fancy)
}

/// Decode a baseline sequential JPEG byte buffer to an interleaved RGB image with an explicit
/// chroma upsampling mode (`Fancy` or `Replicate`).
pub fn decode_with_options(bytes: &[u8], upsample_mode: UpsampleMode) -> Result<RgbImage, JpegError> {
    let parsed = parse::parse_jpeg(bytes)?;
    let decoded = entropy::decode_ecs(bytes, &parsed)?;
    reconstruct_rgb(&parsed, &decoded.blocks, upsample_mode)
}

/// Reconstruct an RGB image from already-parsed headers and decoded quantized zig-zag blocks.
pub fn reconstruct_rgb(
    parsed: &parse::ParsedJpeg,
    blocks: &[[i16; 64]],
    upsample_mode: UpsampleMode,
) -> Result<RgbImage, JpegError> {
    let sof = &parsed.sof;
    let width = sof.width as usize;
    let height = sof.height as usize;
    let num_comps = sof.components.len();

    // Allocate padded component planes sized to whole MCU blocks.
    let mut plane_strides = Vec::with_capacity(num_comps);
    let mut planes = Vec::with_capacity(num_comps);
    for comp in &sof.components {
        let pw = sof.mcu_cols * (comp.h_sampling as usize) * 8;
        let ph = sof.mcu_rows * (comp.v_sampling as usize) * 8;
        plane_strides.push(pw);
        planes.push(vec![0u8; pw * ph]);
    }

    // Resolve each component's quantization table in SOF component order.
    let mut qtables = Vec::with_capacity(num_comps);
    for comp in &sof.components {
        let qt = parsed.dqt[comp.quant_table_id as usize]
            .as_ref()
            .ok_or(JpegError::MissingTable {
                kind: "DQT",
                id: comp.quant_table_id,
            })?;
        qtables.push(&qt.values_zigzag);
    }

    // Dequantize + IDCT every block in scan order and write into its component plane.
    let mut block_cursor = 0usize;
    for mcu_row in 0..sof.mcu_rows {
        for mcu_col in 0..sof.mcu_cols {
            for sc in &parsed.sos.components {
                let comp_idx = sc.sof_index;
                let comp = &sof.components[comp_idx];
                let h_samp = comp.h_sampling as usize;
                let v_samp = comp.v_sampling as usize;
                let stride = plane_strides[comp_idx];
                let plane = &mut planes[comp_idx];
                let qtab = qtables[comp_idx];

                for bv in 0..v_samp {
                    for bh in 0..h_samp {
                        let spatial = idct::dequantize_and_idct(&blocks[block_cursor], qtab);
                        block_cursor += 1;

                        let dst_x0 = (mcu_col * h_samp + bh) * 8;
                        let dst_y0 = (mcu_row * v_samp + bv) * 8;
                        for r in 0..8 {
                            let dst = (dst_y0 + r) * stride + dst_x0;
                            plane[dst..dst + 8].copy_from_slice(&spatial[r * 8..r * 8 + 8]);
                        }
                    }
                }
            }
        }
    }

    let data = match sof.sampling {
        parse::Sampling::Grayscale => {
            let y_plane = upsample::crop_plane(&planes[0], plane_strides[0], width, height);
            colour::grayscale_plane_to_rgb(&y_plane)
        }
        parse::Sampling::Yuv444 | parse::Sampling::Yuv422 | parse::Sampling::Yuv420 => {
            let y_plane = upsample::crop_plane(&planes[0], plane_strides[0], width, height);
            let h_scale = sof.max_h_sampling / sof.components[1].h_sampling;
            let v_scale = sof.max_v_sampling / sof.components[1].v_sampling;
            let cb_plane = upsample::upsample_chroma(
                &planes[1],
                plane_strides[1],
                width,
                height,
                h_scale,
                v_scale,
                upsample_mode,
            );
            let cr_plane = upsample::upsample_chroma(
                &planes[2],
                plane_strides[2],
                width,
                height,
                h_scale,
                v_scale,
                upsample_mode,
            );
            colour::ycc_planes_to_rgb(&y_plane, &cb_plane, &cr_plane)
        }
    };

    Ok(RgbImage {
        width: sof.width as u32,
        height: sof.height as u32,
        data,
    })
}
