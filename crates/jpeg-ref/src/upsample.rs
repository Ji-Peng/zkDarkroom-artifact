//! Chroma upsampling matching libjpeg-turbo `jdsample.c` (`h2v1_fancy_upsample` and
//! `h2v2_fancy_upsample`), plus plain nearest-neighbor replication.

/// Chroma upsampling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsampleMode {
    /// Triangle filter matching libjpeg-turbo `jdsample.c` (`do_fancy_upsampling = TRUE`, default).
    Fancy,
    /// Plain nearest-neighbor sample replication (`do_fancy_upsampling = FALSE`).
    Replicate,
}

/// Upsample a `cw x height` chroma plane horizontally by 2x to `width x height` (4:2:2 `h2v1`),
/// using libjpeg-turbo `h2v1_fancy_upsample` from `jdsample.c`.
///
/// `cw` must equal `width.div_ceil(2)` (libjpeg's `compptr->downsampled_width`), and `chroma`
/// has stride `chroma_stride >= cw` with at least `height` rows.
///
/// Exact integer semantics per row:
/// - Left edge (`col == 0`):
///   - `out[0] = in[0]`
///   - `out[1] = (3 * in[0] + in[1] + 2) >> 2` (or `in[0]` when `cw == 1`)
/// - Interior (`0 < col < cw - 1`):
///   - `out[2*col]     = (3 * in[col] + in[col - 1] + 1) >> 2`
///   - `out[2*col + 1] = (3 * in[col] + in[col + 1] + 2) >> 2`
/// - Right edge (`col == cw - 1`, `cw >= 2`):
///   - `out[2*col]     = (3 * in[col] + in[col - 1] + 1) >> 2`
///   - `out[2*col + 1] = in[col]`
///
/// Note that at the left/right edges, clamping the neighbor index to `[0, cw - 1]` produces
/// `(4 * v + 1) >> 2 == v` and `(4 * v + 2) >> 2 == v`, matching `jdsample.c` identically.
/// Following libjpeg-turbo `jinit_upsampler` (`jdsample.c`), when `downsampled_width <= 2`
/// (`width <= 4`), fancy upsampling falls back to plain replication (`h2v1_upsample`).
pub fn upsample_h2v1_fancy(
    chroma: &[u8],
    chroma_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let cw = width.div_ceil(2);
    if cw <= 2 {
        return upsample_h2v1_replicate(chroma, chroma_stride, width, height);
    }
    let mut out = vec![0u8; width * height];

    for y in 0..height {
        let in_row = &chroma[y * chroma_stride..y * chroma_stride + cw];
        let out_row = &mut out[y * width..(y + 1) * width];

        for col in 0..cw {
            let center = in_row[col] as u32;
            let left = in_row[col.saturating_sub(1)] as u32;
            let right = in_row[(col + 1).min(cw - 1)] as u32;

            let even_x = 2 * col;
            out_row[even_x] = ((center * 3 + left + 1) >> 2) as u8;

            let odd_x = even_x + 1;
            if odd_x < width {
                out_row[odd_x] = ((center * 3 + right + 2) >> 2) as u8;
            }
        }
    }

    out
}

/// Upsample a `cw x ch` chroma plane by 2x horizontally and 2x vertically to `width x height`
/// (4:2:0 `h2v2`), using libjpeg-turbo `h2v2_fancy_upsample` from `jdsample.c`.
///
/// `cw = width.div_ceil(2)` (`downsampled_width`), `ch = height.div_ceil(2)` (`downsampled_height`),
/// and `chroma` has stride `chroma_stride >= cw` with at least `ch` rows.
///
/// Exact integer semantics:
/// For each chroma row `r in 0..ch`, two output rows are generated:
/// - Upper row `y = 2*r`: `near = row[r]`, `far = row[r.saturating_sub(1)]` (top edge replicated).
/// - Lower row `y = 2*r + 1` (if `< height`): `near = row[r]`, `far = row[(r + 1).min(ch - 1)]`
///   (bottom edge replicated at `downsampled_height - 1`, matching `jdmainct.c` `set_bottom_pointers`).
///
/// Within each output row, define `colsum[c] = 3 * near[c] + far[c]` (range `0..=1020`, 10-bit):
/// - Even output column `2*c`: `(3 * colsum[c] + colsum[c.saturating_sub(1)] + 8) >> 4`
/// - Odd output column `2*c + 1`: `(3 * colsum[c] + colsum[(c + 1).min(cw - 1)] + 7) >> 4`
///
/// The horizontal rounding bias alternates `+8` (even) / `+7` (odd) on every row, and edge
/// columns use `4 * colsum[edge] + {8, 7} >> 4`, matching `jdsample.c` bit-for-bit.
/// Following libjpeg-turbo `jinit_upsampler` (`jdsample.c`), when `downsampled_width <= 2`
/// (`width <= 4`), fancy upsampling falls back to plain replication (`h2v2_upsample`).
pub fn upsample_h2v2_fancy(
    chroma: &[u8],
    chroma_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let cw = width.div_ceil(2);
    if cw <= 2 {
        return upsample_h2v2_replicate(chroma, chroma_stride, width, height);
    }
    let ch = height.div_ceil(2);
    let mut out = vec![0u8; width * height];

    for r in 0..ch {
        let near = &chroma[r * chroma_stride..r * chroma_stride + cw];
        let far_up = &chroma[r.saturating_sub(1) * chroma_stride..r.saturating_sub(1) * chroma_stride + cw];
        let far_down_idx = (r + 1).min(ch - 1);
        let far_down = &chroma[far_down_idx * chroma_stride..far_down_idx * chroma_stride + cw];

        // Upper output row (y = 2*r)
        let y_up = 2 * r;
        upsample_h2v2_row(near, far_up, cw, &mut out[y_up * width..(y_up + 1) * width]);

        // Lower output row (y = 2*r + 1)
        let y_down = y_up + 1;
        if y_down < height {
            upsample_h2v2_row(
                near,
                far_down,
                cw,
                &mut out[y_down * width..(y_down + 1) * width],
            );
        }
    }

    out
}

#[inline]
fn upsample_h2v2_row(near: &[u8], far: &[u8], cw: usize, out_row: &mut [u8]) {
    let width = out_row.len();
    for col in 0..cw {
        let this_sum = (near[col] as u32) * 3 + (far[col] as u32);
        let left_idx = col.saturating_sub(1);
        let left_sum = (near[left_idx] as u32) * 3 + (far[left_idx] as u32);
        let right_idx = (col + 1).min(cw - 1);
        let right_sum = (near[right_idx] as u32) * 3 + (far[right_idx] as u32);

        let even_x = 2 * col;
        out_row[even_x] = ((this_sum * 3 + left_sum + 8) >> 4) as u8;

        let odd_x = even_x + 1;
        if odd_x < width {
            out_row[odd_x] = ((this_sum * 3 + right_sum + 7) >> 4) as u8;
        }
    }
}

/// Plain nearest-neighbor replication for 4:2:2 (`h2v1`).
pub fn upsample_h2v1_replicate(
    chroma: &[u8],
    chroma_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        let in_row = &chroma[y * chroma_stride..];
        let out_row = &mut out[y * width..(y + 1) * width];
        for (x, dst) in out_row.iter_mut().enumerate() {
            *dst = in_row[x >> 1];
        }
    }
    out
}

/// Plain nearest-neighbor replication for 4:2:0 (`h2v2`).
pub fn upsample_h2v2_replicate(
    chroma: &[u8],
    chroma_stride: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        let in_row = &chroma[(y >> 1) * chroma_stride..];
        let out_row = &mut out[y * width..(y + 1) * width];
        for (x, dst) in out_row.iter_mut().enumerate() {
            *dst = in_row[x >> 1];
        }
    }
    out
}

/// Crop a padded `stride x ...` plane (e.g., luma or 4:4:4 chroma) to exact `width x height`.
pub fn crop_plane(plane: &[u8], stride: usize, width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        out[y * width..(y + 1) * width]
            .copy_from_slice(&plane[y * stride..y * stride + width]);
    }
    out
}

/// Upsample a single chroma plane according to horizontal/vertical scale factors and mode.
pub fn upsample_chroma(
    chroma: &[u8],
    chroma_stride: usize,
    width: usize,
    height: usize,
    h_scale: u8,
    v_scale: u8,
    mode: UpsampleMode,
) -> Vec<u8> {
    match (h_scale, v_scale, mode) {
        (1, 1, _) => crop_plane(chroma, chroma_stride, width, height),
        (2, 1, UpsampleMode::Fancy) => upsample_h2v1_fancy(chroma, chroma_stride, width, height),
        (2, 1, UpsampleMode::Replicate) => {
            upsample_h2v1_replicate(chroma, chroma_stride, width, height)
        }
        (2, 2, UpsampleMode::Fancy) => upsample_h2v2_fancy(chroma, chroma_stride, width, height),
        (2, 2, UpsampleMode::Replicate) => {
            upsample_h2v2_replicate(chroma, chroma_stride, width, height)
        }
        _ => unreachable!("unsupported upsampling scale ({h_scale}, {v_scale})"),
    }
}
