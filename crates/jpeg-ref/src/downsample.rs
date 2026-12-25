//! Chroma downsampling and edge expansion matching libjpeg / libjpeg-turbo
//! `jcsample.c` (`h2v1_downsample`, `h2v2_downsample`, `expand_right_edge`) and
//! `jcprepct.c` (bottom-edge row replication).

/// Expand a `width x height` plane to `padded_width x padded_height` by replicating the
/// rightmost column into `width..padded_width` and the bottommost row into `height..padded_height`,
/// matching libjpeg's `expand_right_edge` and `expand_bottom_edge`.
pub fn expand_edges(
    plane: &[u8],
    width: usize,
    height: usize,
    padded_width: usize,
    padded_height: usize,
) -> Vec<u8> {
    assert!(width >= 1 && height >= 1);
    assert!(padded_width >= width && padded_height >= height);
    assert_eq!(plane.len(), width * height);

    let mut out = vec![0u8; padded_width * padded_height];
    for r in 0..padded_height {
        let src_r = if r < height { r } else { height - 1 };
        let src_row = &plane[src_r * width..(src_r + 1) * width];
        let dst_row = &mut out[r * padded_width..(r + 1) * padded_width];
        dst_row[..width].copy_from_slice(src_row);
        let edge = src_row[width - 1];
        dst_row[width..].fill(edge);
    }
    out
}

/// Downsample a `width x height` plane horizontally by 2x (`h2v1`, 4:2:2) to
/// `(width / 2) x height`, matching `jcsample.c::h2v1_downsample`.
///
/// Exact integer semantics per row:
/// - `bias` starts at `0` on column `0` and alternates `bias ^= 1` across columns (`0, 1, 0, 1, ...`).
/// - `out[r * cw + c] = (in[r * width + 2*c] + in[r * width + 2*c + 1] + (c & 1)) >> 1`.
pub fn downsample_h2v1(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(width % 2, 0);
    assert_eq!(plane.len(), width * height);
    let cw = width / 2;
    let mut out = vec![0u8; cw * height];

    for r in 0..height {
        let in_row = &plane[r * width..(r + 1) * width];
        let out_row = &mut out[r * cw..(r + 1) * cw];
        let mut bias = 0u32;
        for c in 0..cw {
            let sum = (in_row[2 * c] as u32) + (in_row[2 * c + 1] as u32) + bias;
            out_row[c] = (sum >> 1) as u8;
            bias ^= 1;
        }
    }
    out
}

/// Downsample a `width x height` plane by 2x horizontally and 2x vertically (`h2v2`, 4:2:0)
/// to `(width / 2) x (height / 2)`, matching `jcsample.c::h2v2_downsample`.
///
/// Exact integer semantics per pair of input rows `(2*r, 2*r + 1)`:
/// - `bias` starts at `1` on column `0` and alternates `bias ^= 3` across columns (`1, 2, 1, 2, ...`).
/// - `out[r * cw + c] = (in0[2*c] + in0[2*c+1] + in1[2*c] + in1[2*c+1] + bias) >> 2`.
pub fn downsample_h2v2(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(width % 2, 0);
    assert_eq!(height % 2, 0);
    assert_eq!(plane.len(), width * height);
    let cw = width / 2;
    let ch = height / 2;
    let mut out = vec![0u8; cw * ch];

    for r in 0..ch {
        let in0 = &plane[(2 * r) * width..(2 * r + 1) * width];
        let in1 = &plane[(2 * r + 1) * width..(2 * r + 2) * width];
        let out_row = &mut out[r * cw..(r + 1) * cw];
        let mut bias = 1u32;
        for c in 0..cw {
            let sum = (in0[2 * c] as u32)
                + (in0[2 * c + 1] as u32)
                + (in1[2 * c] as u32)
                + (in1[2 * c + 1] as u32)
                + bias;
            out_row[c] = (sum >> 2) as u8;
            bias ^= 3;
        }
    }
    out
}

/// Downsample one `16x8` MCU chroma tile (`h2v1`, 4:2:2) to an `8x8` block.
///
/// Because every MCU begins at an even output chroma column (`8 * mcu_col`), the alternating
/// `0, 1` rounding bias aligns identically inside every MCU.
pub fn downsample_h2v1_mcu(tile: &[u8; 128]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for r in 0..8 {
        let mut bias = 0u32;
        for c in 0..8 {
            let sum = (tile[r * 16 + 2 * c] as u32) + (tile[r * 16 + 2 * c + 1] as u32) + bias;
            out[r * 8 + c] = (sum >> 1) as u8;
            bias ^= 1;
        }
    }
    out
}

/// Downsample one `16x16` MCU chroma tile (`h2v2`, 4:2:0) to an `8x8` block.
///
/// Because every MCU begins at an even output chroma column (`8 * mcu_col`), the alternating
/// `1, 2` rounding bias aligns identically inside every MCU.
pub fn downsample_h2v2_mcu(tile: &[u8; 256]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for r in 0..8 {
        let r0 = (2 * r) * 16;
        let r1 = (2 * r + 1) * 16;
        let mut bias = 1u32;
        for c in 0..8 {
            let sum = (tile[r0 + 2 * c] as u32)
                + (tile[r0 + 2 * c + 1] as u32)
                + (tile[r1 + 2 * c] as u32)
                + (tile[r1 + 2 * c + 1] as u32)
                + bias;
            out[r * 8 + c] = (sum >> 2) as u8;
            bias ^= 3;
        }
    }
    out
}
