//! Full baseline JPEG pixel-encoding pipeline matching libjpeg / libjpeg-turbo:
//! RGB -> YCbCr (`encode_colour`), edge expansion and chroma downsampling (`downsample`),
//! level shift + `islow` forward DCT + quantization (`fdct`).

use crate::RgbImage;
use crate::downsample::{
    downsample_h2v1, downsample_h2v1_mcu, downsample_h2v2, downsample_h2v2_mcu, expand_edges,
};
use crate::encode_colour::{RgbYccTables, rgb_to_ycc_planes};
use crate::fdct::fdct_and_quantize;
use crate::parse::Sampling;

/// Encode an interleaved RGB image into quantized zig-zag DCT blocks in baseline MCU scan order.
///
/// Supports `Sampling::Yuv420`, `Sampling::Yuv422`, and `Sampling::Yuv444`.
/// `y_dqt_zigzag` and `c_dqt_zigzag` are 8-bit quantization tables in zig-zag order.
pub fn encode_rgb_blocks(
    img: &RgbImage,
    sampling: Sampling,
    y_dqt_zigzag: &[u16; 64],
    c_dqt_zigzag: &[u16; 64],
) -> Vec<[i16; 64]> {
    encode_rgb_blocks_tables(img, sampling, y_dqt_zigzag, c_dqt_zigzag, c_dqt_zigzag)
}

/// [`encode_rgb_blocks`] with a separate quantization table per component (`Y`, `Cb`, `Cr`).
pub fn encode_rgb_blocks_tables(
    img: &RgbImage,
    sampling: Sampling,
    y_dqt_zigzag: &[u16; 64],
    cb_dqt_zigzag: &[u16; 64],
    cr_dqt_zigzag: &[u16; 64],
) -> Vec<[i16; 64]> {
    let width = img.width as usize;
    let height = img.height as usize;
    assert_eq!(img.data.len(), width * height * 3);

    let (y_raw, cb_raw, cr_raw) = rgb_to_ycc_planes(&img.data);

    let (h_samp, v_samp) = match sampling {
        Sampling::Yuv420 => (2usize, 2usize),
        Sampling::Yuv422 => (2usize, 1usize),
        Sampling::Yuv444 => (1usize, 1usize),
        Sampling::Grayscale => panic!("use encode_grayscale_blocks for Grayscale"),
    };

    let mcu_w = h_samp * 8;
    let mcu_h = v_samp * 8;
    let mcu_cols = width.div_ceil(mcu_w);
    let mcu_rows = height.div_ceil(mcu_h);
    let pw = mcu_cols * mcu_w;
    let ph = mcu_rows * mcu_h;

    let y_w_blocks = width.div_ceil(8);
    let y_h_blocks = height.div_ceil(8);

    // Match jcprepct.c + jcsample.c exact edge expansion order:
    // - Luma is expanded horizontally to y_w_blocks*8 (within pw) and vertically to y_h_blocks*8.
    // - Chroma is expanded horizontally to pw (= mcu_cols * h_samp * 8) and vertically to
    //   a multiple of v_samp BEFORE downsampling (one strip of max_v_samp_factor rows at a time),
    //   then the downsampled chroma plane is expanded vertically from ceil(height / v_samp)
    //   to mcu_rows * 8 by replicating the last downsampled row!
    let y_pad = expand_edges(&y_raw, width, height, pw, ph);

    let full_ch_h = height.div_ceil(v_samp) * v_samp;
    let cb_pre = expand_edges(&cb_raw, width, height, pw, full_ch_h);
    let cr_pre = expand_edges(&cr_raw, width, height, pw, full_ch_h);

    let (cb_ds, cr_ds, cw) = match sampling {
        Sampling::Yuv420 => {
            let cw = mcu_cols * 8;
            let ch_valid = full_ch_h / 2;
            let cb_raw_ds = downsample_h2v2(&cb_pre, pw, full_ch_h);
            let cr_raw_ds = downsample_h2v2(&cr_pre, pw, full_ch_h);
            (
                expand_edges(&cb_raw_ds, cw, ch_valid, cw, mcu_rows * 8),
                expand_edges(&cr_raw_ds, cw, ch_valid, cw, mcu_rows * 8),
                cw,
            )
        }
        Sampling::Yuv422 => {
            let cw = mcu_cols * 8;
            let cb_raw_ds = downsample_h2v1(&cb_pre, pw, full_ch_h);
            let cr_raw_ds = downsample_h2v1(&cr_pre, pw, full_ch_h);
            (
                expand_edges(&cb_raw_ds, cw, height, cw, mcu_rows * 8),
                expand_edges(&cr_raw_ds, cw, height, cw, mcu_rows * 8),
                cw,
            )
        }
        Sampling::Yuv444 => (
            expand_edges(&cb_pre, pw, height, pw, ph),
            expand_edges(&cr_pre, pw, height, pw, ph),
            pw,
        ),
        Sampling::Grayscale => unreachable!(),
    };

    let blocks_per_mcu = h_samp * v_samp + 2;
    let mut blocks = Vec::with_capacity(mcu_rows * mcu_cols * blocks_per_mcu);

    for mr in 0..mcu_rows {
        for mc in 0..mcu_cols {
            // Luma blocks in row-major MCU order, matching jccoefct.c dummy-block filling:
            // blocks beyond `y_w_blocks` or `y_h_blocks` are dummy blocks whose AC coefficients
            // are zero and whose DC coefficient copies the preceding block in the MCU.
            let mut prev_y_dc: i16 = 0;
            for bv in 0..v_samp {
                let by = mr * v_samp + bv;
                for bh in 0..h_samp {
                    let bx = mc * h_samp + bh;
                    let blk = if bx < y_w_blocks && by < y_h_blocks {
                        let mut tile = [0u8; 64];
                        let y0 = by * 8;
                        let x0 = bx * 8;
                        for r in 0..8 {
                            let src = (y0 + r) * pw + x0;
                            tile[r * 8..r * 8 + 8].copy_from_slice(&y_pad[src..src + 8]);
                        }
                        fdct_and_quantize(&tile, y_dqt_zigzag)
                    } else {
                        let mut dummy = [0i16; 64];
                        dummy[0] = prev_y_dc;
                        dummy
                    };
                    prev_y_dc = blk[0];
                    blocks.push(blk);
                }
            }
            // Cb and Cr blocks (always 1x1 per MCU in 4:2:0 / 4:2:2 / 4:4:4; never dummy).
            let cy0 = mr * 8;
            let cx0 = mc * 8;
            let mut cb_tile = [0u8; 64];
            let mut cr_tile = [0u8; 64];
            for r in 0..8 {
                let src = (cy0 + r) * cw + cx0;
                cb_tile[r * 8..r * 8 + 8].copy_from_slice(&cb_ds[src..src + 8]);
                cr_tile[r * 8..r * 8 + 8].copy_from_slice(&cr_ds[src..src + 8]);
            }
            blocks.push(fdct_and_quantize(&cb_tile, cb_dqt_zigzag));
            blocks.push(fdct_and_quantize(&cr_tile, cr_dqt_zigzag));
        }
    }

    blocks
}

/// Encode a single `16x16` RGB MCU (`256` pixels, row-major `[R, G, B]`) into six quantized
/// zig-zag blocks `[Y00, Y01, Y10, Y11, Cb, Cr]` (4:2:0).
pub fn encode_mcu_420(
    rgb: &[[u8; 3]; 256],
    y_dqt_zigzag: &[u16; 64],
    c_dqt_zigzag: &[u16; 64],
) -> [[i16; 64]; 6] {
    let tables = RgbYccTables::new();
    let mut y_tile = [0u8; 256];
    let mut cb_tile = [0u8; 256];
    let mut cr_tile = [0u8; 256];
    for i in 0..256 {
        let [y, cb, cr] = tables.rgb_to_ycc(rgb[i][0], rgb[i][1], rgb[i][2]);
        y_tile[i] = y;
        cb_tile[i] = cb;
        cr_tile[i] = cr;
    }

    let mut out = [[0i16; 64]; 6];
    for bv in 0..2 {
        for bh in 0..2 {
            let mut blk = [0u8; 64];
            for r in 0..8 {
                let src = (bv * 8 + r) * 16 + bh * 8;
                blk[r * 8..r * 8 + 8].copy_from_slice(&y_tile[src..src + 8]);
            }
            out[bv * 2 + bh] = fdct_and_quantize(&blk, y_dqt_zigzag);
        }
    }

    let cb_ds = downsample_h2v2_mcu(&cb_tile);
    let cr_ds = downsample_h2v2_mcu(&cr_tile);
    out[4] = fdct_and_quantize(&cb_ds, c_dqt_zigzag);
    out[5] = fdct_and_quantize(&cr_ds, c_dqt_zigzag);
    out
}

/// Encode a single `16x8` RGB MCU (`128` pixels, row-major `[R, G, B]`) into four quantized
/// zig-zag blocks `[Y0, Y1, Cb, Cr]` (4:2:2).
pub fn encode_mcu_422(
    rgb: &[[u8; 3]; 128],
    y_dqt_zigzag: &[u16; 64],
    c_dqt_zigzag: &[u16; 64],
) -> [[i16; 64]; 4] {
    let tables = RgbYccTables::new();
    let mut y_tile = [0u8; 128];
    let mut cb_tile = [0u8; 128];
    let mut cr_tile = [0u8; 128];
    for i in 0..128 {
        let [y, cb, cr] = tables.rgb_to_ycc(rgb[i][0], rgb[i][1], rgb[i][2]);
        y_tile[i] = y;
        cb_tile[i] = cb;
        cr_tile[i] = cr;
    }

    let mut out = [[0i16; 64]; 4];
    for bh in 0..2 {
        let mut blk = [0u8; 64];
        for r in 0..8 {
            let src = r * 16 + bh * 8;
            blk[r * 8..r * 8 + 8].copy_from_slice(&y_tile[src..src + 8]);
        }
        out[bh] = fdct_and_quantize(&blk, y_dqt_zigzag);
    }

    let cb_ds = downsample_h2v1_mcu(&cb_tile);
    let cr_ds = downsample_h2v1_mcu(&cr_tile);
    out[2] = fdct_and_quantize(&cb_ds, c_dqt_zigzag);
    out[3] = fdct_and_quantize(&cr_ds, c_dqt_zigzag);
    out
}
