//! Reference model of a pixel-domain edit: integer downscaling by box averaging, composed as
//! decode -> box filter -> encode with the source file's quantization tables.
//!
//! - **Decode** is [`crate::reconstruct_rgb`] with fancy chroma upsampling (libjpeg-turbo's
//!   default decompressor: `jpeg_idct_islow`, `h2v2_fancy_upsample`, `ycc_rgb_convert`), after
//!   the range check [`check_dequant_range`]: every dequantized coefficient must lie in the
//!   inverse DCT's input range `[IDCT_IN_MIN, IDCT_IN_MAX] = [-2047, 2047]` (within signed
//!   12 bits; the range is symmetric so that the check is one magnitude bound per entry).
//!   A file encoded from 8-bit samples by an `islow`-style encoder lies well inside it: the
//!   unscaled DCT of 8-bit samples is in `[-1024, 1020]` and rounding to a multiple of `Q`
//!   moves it by at most `Q / 2 <= 128`. On that range libjpeg-turbo's C and SIMD inverse
//!   DCTs agree with this model; a file outside it is rejected, not decoded.
//! - **Box filter** ([`downscale_box`]): output pixel `(x, y)` of channel `c` is
//!   `(sum of the f x f source pixels + f*f/2) / (f*f)` with integer division, for factor `f`
//!   (for `f = 2`: `(a + b + c + d + 2) >> 2`, round half up).
//! - **Encode** is [`crate::encode::encode_rgb_blocks_tables`] (libjpeg-turbo's compressor:
//!   `rgb_ycc_convert`, horizontal edge replication, `h2v2_downsample`, vertical chroma edge
//!   replication, `jpeg_fdct_islow`, dummy luma blocks past the 8-pixel grid, quantization
//!   rounding to nearest with ties away from zero) with the quantization table of each source
//!   component.
//!
//! Rule for 4:2:2 sources with `f = 2`: width and height (of the image or of the window) are
//! multiples of 16, so no MCU is partial; decoding fancy-upsamples chroma horizontally
//! (`h2v1`) and the output is encoded at 4:2:0 like any other.
//!
//! Rule for 4:2:0 sources with `f = 2`: width and height must be positive even integers, so the
//! `(width / 2) x (height / 2)` output has integer dimensions. Decoding crops luma to the true
//! `(width, height)` image and fancy-upsamples chroma over the true `(width / 2) x (height / 2)`
//! chroma plane (clamping border neighbours to the true right/bottom chroma edge rather than the
//! padded source MCU grid, with libjpeg-turbo's plain-replication fallback when `width <= 4`);
//! the 2x2 box filter averages true source pixels; and encoding pads partial output MCUs by edge
//! replication and dummy luma blocks while `SOF0` carries `(width / 2, height / 2)`.

use crate::encode::encode_rgb_blocks_tables;
use crate::entropy::{EncodeTables, decode_ecs, encode_tokens, restuff_ecs};
use crate::error::JpegError;
use crate::idct::ZIGZAG_TO_NATURAL;
use crate::parse::{
    ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
    ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
    ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, ParsedJpeg, Sampling, parse_jpeg,
};
use crate::{reconstruct_rgb, RgbImage, UpsampleMode};

/// Signed bit width of the inverse DCT's input (a dequantized coefficient).
pub const IDCT_IN_BITS: u32 = 12;
/// Smallest dequantized coefficient the inverse DCT accepts (the range is symmetric).
pub const IDCT_IN_MIN: i32 = -IDCT_IN_MAX;
/// Largest dequantized coefficient the inverse DCT accepts.
pub const IDCT_IN_MAX: i32 = (1 << (IDCT_IN_BITS - 1)) - 1;

/// The output of the reference resize.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resized {
    /// The decoded source image.
    pub source_rgb: RgbImage,
    /// The box-filtered image (`width / f` by `height / f`).
    pub rgb: RgbImage,
    /// Quantized zig-zag blocks of the output in baseline MCU scan order (absolute DC values).
    pub blocks: Vec<[i16; 64]>,
}

/// The preconditions of a downscale by `factor` (see the module documentation).
pub fn check_resize_rules(parsed: &ParsedJpeg, factor: usize) -> Result<(), JpegError> {
    let sof = &parsed.sof;
    if factor != 2 {
        return Err(JpegError::EditRule(format!("resize factor {factor} (only 2 is implemented)")));
    }
    if !matches!(sof.sampling, Sampling::Yuv420 | Sampling::Yuv422) || sof.components.len() != 3 {
        return Err(JpegError::EditRule("the resize needs a three-component 4:2:0 or 4:2:2 source".into()));
    }
    if parsed.sos.components.len() != 3
        || parsed.sos.components.iter().enumerate().any(|(i, c)| c.sof_index != i)
    {
        return Err(JpegError::EditRule(
            "the resize needs the three scan components in frame order".into(),
        ));
    }
    if sof.width == 0 || sof.height == 0 || !(sof.width as usize).is_multiple_of(2) || !(sof.height as usize).is_multiple_of(2) {
        return Err(JpegError::EditRule(format!(
            "image {}x{} does not have positive even width and height",
            sof.width, sof.height
        )));
    }
    Ok(())
}

/// The window rule of a downscale: a 4:2:2 window (or whole image) must have width and height
/// multiples of 16 (whole 16x8 MCUs, an even number of MCU rows), so every output 8x8 tile is
/// the box-filtered pixels of two complete source MCUs; 4:2:0 windows need even dimensions.
pub fn check_window_rules(parsed: &ParsedJpeg, w: usize, h: usize) -> Result<(), JpegError> {
    let ok = match parsed.sof.sampling {
        Sampling::Yuv422 => w.is_multiple_of(16) && h.is_multiple_of(16),
        _ => w.is_multiple_of(2) && h.is_multiple_of(2),
    };
    if !ok {
        return Err(JpegError::EditRule(format!(
            "the {w}x{h} downscale window needs {} width and height",
            if parsed.sof.sampling == Sampling::Yuv422 { "4:2:2: multiple-of-16" } else { "even" }
        )));
    }
    Ok(())
}
/// The quantization table (zig-zag order) of every SOF component.
pub fn component_tables(parsed: &ParsedJpeg) -> Result<Vec<[u16; 64]>, JpegError> {
    parsed
        .sof
        .components
        .iter()
        .map(|c| {
            let t = parsed
                .dqt
                .get(c.quant_table_id as usize)
                .and_then(Option::as_ref)
                .ok_or(JpegError::MissingTable { kind: "DQT", id: c.quant_table_id })?;
            if t.values_zigzag.iter().any(|&v| v == 0 || v > 255) {
                return Err(JpegError::InvalidDqt(format!(
                    "quantization table {} has an entry outside 1..=255",
                    c.quant_table_id
                )));
            }
            Ok(t.values_zigzag)
        })
        .collect()
}

/// Every dequantized coefficient of `blocks` (scan order, absolute DC) must lie in
/// `[IDCT_IN_MIN, IDCT_IN_MAX]`.
pub fn check_dequant_range(parsed: &ParsedJpeg, blocks: &[[i16; 64]]) -> Result<(), JpegError> {
    let tables = component_tables(parsed)?;
    let mut comp_of_block = Vec::new();
    for sc in &parsed.sos.components {
        let c = &parsed.sof.components[sc.sof_index];
        for _ in 0..(c.h_sampling as usize * c.v_sampling as usize) {
            comp_of_block.push(sc.sof_index);
        }
    }
    let per_mcu = comp_of_block.len();
    for (i, blk) in blocks.iter().enumerate() {
        let q = &tables[comp_of_block[i % per_mcu]];
        for z in 0..64 {
            let v = blk[z] as i32 * q[z] as i32;
            if !(IDCT_IN_MIN..=IDCT_IN_MAX).contains(&v) {
                return Err(JpegError::DequantRange { block: i, zigzag: z, value: v });
            }
        }
    }
    Ok(())
}

/// Box average by an integer `factor` in both dimensions (dimensions must be multiples of it):
/// `(sum + factor^2 / 2) / factor^2` per channel.
pub fn downscale_box(img: &RgbImage, factor: usize) -> RgbImage {
    let (w, h) = (img.width as usize, img.height as usize);
    assert!(factor >= 1 && w % factor == 0 && h % factor == 0, "dimensions are multiples of the factor");
    let (ow, oh) = (w / factor, h / factor);
    let n = (factor * factor) as u32;
    let mut data = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..3 {
                let mut sum = 0u32;
                for dy in 0..factor {
                    for dx in 0..factor {
                        sum += img.data[((factor * y + dy) * w + factor * x + dx) * 3 + c] as u32;
                    }
                }
                data[(y * ow + x) * 3 + c] = ((sum + n / 2) / n) as u8;
            }
        }
    }
    RgbImage { width: ow as u32, height: oh as u32, data }
}

/// Fancy `h2v2` upsampling of one 8x8 chroma block given its 10x10 neighbourhood
/// (`tile[1..9][1..9]` is the block; row/column 0 and 9 are the neighbouring samples, the
/// replicated edge at an image border): the 16x16 output, row-major. Bit-exact to the interior
/// of [`crate::upsample::upsample_h2v2_fancy`].
pub fn upsample_h2v2_tile(tile: &[[u8; 10]; 10]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for r in 0..8 {
        for (sub, far) in [(0usize, r), (1usize, r + 2)] {
            let colsum: [u32; 10] = std::array::from_fn(|c| 3 * tile[r + 1][c] as u32 + tile[far][c] as u32);
            let y = 2 * r + sub;
            for k in 0..8 {
                let c = k + 1;
                out[y * 16 + 2 * k] = ((3 * colsum[c] + colsum[c - 1] + 8) >> 4) as u8;
                out[y * 16 + 2 * k + 1] = ((3 * colsum[c] + colsum[c + 1] + 7) >> 4) as u8;
            }
        }
    }
    out
}

/// Upsample one (possibly partial) 8x8 chroma block with `cw_mcu` valid columns (`1..=8`) and
/// `ch_mcu` valid rows (`1..=8`), clamping out-of-bounds entries of `tile` to the true right /
/// bottom edge (`cw_mcu` / `ch_mcu`) before fancy upsampling (or plain nearest-neighbour
/// replication when `replicate` is set, i.e., `downsampled_width <= 2`). On the valid
/// `(2 * cw_mcu) x (2 * ch_mcu)` sub-tile, bit-exact to [`crate::upsample::upsample_h2v2_fancy`].
pub fn upsample_h2v2_tile_clamped(
    tile: &[[u8; 10]; 10],
    cw_mcu: usize,
    ch_mcu: usize,
    replicate: bool,
) -> [u8; 256] {
    assert!((1..=8).contains(&cw_mcu) && (1..=8).contains(&ch_mcu));
    let mut t = *tile;
    for row in &mut t {
        for tx in 2..=9 {
            if cw_mcu < tx.min(8) {
                row[tx] = row[tx - 1];
            }
        }
    }
    for ty in 2..=9 {
        if ch_mcu < ty.min(8) {
            t[ty] = t[ty - 1];
        }
    }
    if replicate {
        std::array::from_fn(|i| {
            let (yy, xx) = (i / 16, i % 16);
            t[(yy / 2) + 1][(xx / 2) + 1]
        })
    } else {
        upsample_h2v2_tile(&t)
    }
}

/// Dequantize a zig-zag block into natural order (no range check).
pub fn dequantize_natural(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    for z in 0..64 {
        out[ZIGZAG_TO_NATURAL[z]] = coeffs_zigzag[z] as i32 * dqt_zigzag[z] as i32;
    }
    out
}

/// The reference resize of a baseline JPEG file: decode (with the range check), box filter
/// by `factor`, encode with the source's per-component quantization tables.
pub fn resize_box(bytes: &[u8], factor: usize) -> Result<Resized, JpegError> {
    let parsed = parse_jpeg(bytes)?;
    let decoded = decode_ecs(bytes, &parsed)?;
    resize_blocks(&parsed, &decoded.blocks, factor)
}

/// [`resize_box`] from parsed headers and decoded quantized blocks (scan order, absolute DC).
pub fn resize_blocks(parsed: &ParsedJpeg, blocks: &[[i16; 64]], factor: usize) -> Result<Resized, JpegError> {
    check_resize_rules(parsed, factor)?;
    check_window_rules(parsed, parsed.sof.width as usize, parsed.sof.height as usize)?;
    check_dequant_range(parsed, blocks)?;
    let source_rgb = reconstruct_rgb(parsed, blocks, UpsampleMode::Fancy)?;
    let rgb = downscale_box(&source_rgb, factor);
    let t = component_tables(parsed)?;
    let blocks = encode_rgb_blocks_tables(&rgb, Sampling::Yuv420, &t[0], &t[1], &t[2]);
    Ok(Resized { source_rgb, rgb, blocks })
}

/// Write a baseline sequential JPEG file for [`Resized`] reusing the source file's `DQT` segments
/// and `SOF0` (with `resized.rgb`'s true dimensions), omitting any source `DRI` segment, and
/// Assemble a minimal baseline JPEG from `src_bytes`'s `DQT`/`SOF0` segments and `resized`,
/// rewriting 3-component IDs to canonical `[1, 2, 3]` (so `libjpeg` unconditionally selects
/// `YCbCr`) and keeping the source `DHT` and `SOS` table assignments only when the source is pure
/// Annex K ([`ParsedJpeg::is_pure_annex_k`]), otherwise emitting canonical Annex K `DHT` and `SOS`.
pub fn write_resized_jpeg(src_bytes: &[u8], parsed: &ParsedJpeg, resized: &Resized) -> Result<Vec<u8>, JpegError> {
    if parsed.sos.components.len() != 3
        || parsed.sos.components.iter().enumerate().any(|(i, c)| c.sof_index != i)
    {
        return Err(JpegError::EditRule(
            "the resize needs the three scan components in frame order".into(),
        ));
    }
    let source_is_annex_k = parsed.is_pure_annex_k();
    let mut header = vec![0xFF, 0xD8];
    let mut pos = 2usize;
    for s in &parsed.segments[1..] {
        if s.offset < pos || s.marker == 0xD9 {
            continue;
        }
        let end = s.offset + 2 + s.length;
        if !source_is_annex_k && s.marker == 0xC4 {
            pos = end;
            continue;
        }
        if !source_is_annex_k && s.marker == 0xDA {
            for (tc_th, bits, vals) in [
                (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
                (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
                (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
                (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
            ] {
                let dht_len = (2 + 1 + 16 + vals.len()) as u16;
                header.extend([0xFF, 0xC4]);
                header.extend(dht_len.to_be_bytes());
                header.push(tc_th);
                header.extend_from_slice(bits);
                header.extend_from_slice(vals);
            }
            header.extend([
                0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
            ]);
            break;
        }
        if matches!(s.marker, 0xC0 | 0xC4 | 0xDB | 0xDA) {
            let mut seg = src_bytes[s.offset..end].to_vec();
            if s.marker == 0xC0 {
                let h = u16::try_from(resized.rgb.height)
                    .map_err(|_| JpegError::EncodeError("output height exceeds u16".into()))?;
                let w = u16::try_from(resized.rgb.width)
                    .map_err(|_| JpegError::EncodeError("output width exceeds u16".into()))?;
                seg[5..7].copy_from_slice(&h.to_be_bytes());
                seg[7..9].copy_from_slice(&w.to_be_bytes());
                seg[10] = 1;
                seg[13] = 2;
                seg[16] = 3;
                // The output is 4:2:0 whatever the source's sampling.
                seg[11] = 0x22;
                seg[14] = 0x11;
                seg[17] = 0x11;
            } else if s.marker == 0xDA {
                seg[5] = 1;
                seg[7] = 2;
                seg[9] = 3;
            }
            header.extend_from_slice(&seg);
        }
        pos = end;
        if s.marker == 0xDA {
            break;
        }
    }
    let mut skeleton = header.clone();
    skeleton.extend([0xFF, 0xD9]);
    let out_parsed = parse_jpeg(&skeleton)?;
    let enc = encode_tokens(&resized.blocks, &EncodeTables::from_parsed(&out_parsed))?;
    let mut file = header;
    file.extend(restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
    file.extend([0xFF, 0xD9]);
    Ok(file)
}

/// Resize a baseline JPEG file by `factor` and return the complete encoded baseline JPEG bytes.
pub fn resize_jpeg(bytes: &[u8], factor: usize) -> Result<Vec<u8>, JpegError> {
    let parsed = parse_jpeg(bytes)?;
    let decoded = decode_ecs(bytes, &parsed)?;
    let resized = resize_blocks(&parsed, &decoded.blocks, factor)?;
    write_resized_jpeg(bytes, &parsed, &resized)
}

/// The example quantization tables of ITU-T T.81 Annex K (K.1 luminance, K.2 chrominance), in
/// natural (row-major) order, as libjpeg's `jcparam.c` stores them.
const ANNEX_K_LUMA_NATURAL: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const ANNEX_K_CHROMA_NATURAL: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// The quantization tables `[luma, chroma]` (zig-zag order) of IJG quality `q` (`1..=100`):
/// the Annex K example tables scaled exactly as libjpeg's `jpeg_set_quality(cinfo, q, TRUE)`
/// (`jpeg_quality_scaling`, then `(base * scale + 50) / 100` clamped to `1..=255`).
pub fn ijg_quality_tables(q: u8) -> Result<[[u16; 64]; 2], JpegError> {
    if !(1..=100).contains(&q) {
        return Err(JpegError::EditRule(format!("quality {q} outside 1..=100")));
    }
    let scale: u32 = if q < 50 { 5000 / q as u32 } else { 200 - 2 * q as u32 };
    let scaled = |base: &[u16; 64]| -> [u16; 64] {
        std::array::from_fn(|z| ((base[ZIGZAG_TO_NATURAL[z]] as u32 * scale + 50) / 100).clamp(1, 255) as u16)
    };
    Ok([scaled(&ANNEX_K_LUMA_NATURAL), scaled(&ANNEX_K_CHROMA_NATURAL)])
}

/// An MCU-aligned window of a source image, in source MCUs: columns `x0..x0 + w`, rows
/// `y0..y0 + h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McuWindow {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl McuWindow {
    /// The window of an MCU-aligned pixel rectangle `(x, y, w, h)` of `parsed` (origin on the
    /// MCU grid; size a multiple of the MCU size or reaching the right / bottom image edge).
    pub fn of_rect(parsed: &ParsedJpeg, x: usize, y: usize, w: usize, h: usize) -> Result<Self, JpegError> {
        let sof = &parsed.sof;
        let (iw, ih) = (sof.width as usize, sof.height as usize);
        let (mw, mh) = (8 * sof.max_h_sampling as usize, 8 * sof.max_v_sampling as usize);
        let aligned = |o: usize, l: usize, unit: usize, full: usize| o.is_multiple_of(unit) && (l.is_multiple_of(unit) || o + l == full);
        if w == 0 || h == 0 || x + w > iw || y + h > ih || !aligned(x, w, mw, iw) || !aligned(y, h, mh, ih) {
            return Err(JpegError::EditRule(format!("window ({x},{y},{w},{h}) is not an MCU-aligned rectangle of the {iw}x{ih} image")));
        }
        Ok(Self { x0: x / mw, y0: y / mh, w: w.div_ceil(mw), h: h.div_ceil(mh) })
    }

    pub fn contains(&self, mx: usize, my: usize) -> bool {
        (self.x0..self.x0 + self.w).contains(&mx) && (self.y0..self.y0 + self.h).contains(&my)
    }

    /// Whether MCU `(mx, my)` lies outside the window but next to it: in its 8-neighbourhood
    /// ring when chroma is subsampled vertically (`v2`, 4:2:0), else (4:2:2) directly left or
    /// right of a window row. These are the MCUs whose chroma samples the window's fancy
    /// upsampling reads.
    pub fn in_ring(&self, mx: usize, my: usize, v2: bool) -> bool {
        let rows = if v2 { (my + 1 >= self.y0) && my <= self.y0 + self.h } else { (self.y0..self.y0 + self.h).contains(&my) };
        !self.contains(mx, my) && mx + 1 >= self.x0 && mx <= self.x0 + self.w && rows
    }
}

/// The blocks (scan order, absolute DC) the decode of a window reads: every block of a window
/// MCU and the two chroma blocks of an MCU next to the window ([`McuWindow::in_ring`]); every
/// other block is replaced by zeros, which leaves the window's decoded pixels unchanged (the
/// IDCT is per block, and the fancy upsampling of a window MCU reads chroma samples of those
/// neighbours only).
fn window_blocks(parsed: &ParsedJpeg, blocks: &[[i16; 64]], win: &McuWindow) -> Vec<[i16; 64]> {
    let cols = parsed.sof.mcu_cols;
    let v2 = parsed.sof.sampling == Sampling::Yuv420;
    let nb = if v2 { 6 } else { 4 };
    blocks
        .chunks(nb)
        .enumerate()
        .flat_map(|(m, mcu)| {
            let (mx, my) = (m % cols, m / cols);
            let keep_all = win.contains(mx, my);
            let keep_chroma = keep_all || win.in_ring(mx, my, v2);
            (0..nb).map(move |b| if keep_all || (keep_chroma && b >= nb - 2) { mcu[b] } else { [0; 64] })
        })
        .collect()
}

/// [`resize_blocks`] of an MCU-aligned window, re-encoded with explicit output tables:
/// decode the whole 4:2:0 or 4:2:2 source (fancy upsampling over the true image), crop the window
/// `(x, y, w, h)` (pixels; even width and height), box-filter it by `factor`, and encode with
/// `out_tables` (`[Y, Cb, Cr]`, zig-zag; `None` keeps the source's). The range check covers the
/// blocks the window's decode reads: every block of a window MCU and the chroma blocks of the
/// MCUs adjacent to the window.
pub fn resize_window_blocks(
    parsed: &ParsedJpeg,
    blocks: &[[i16; 64]],
    factor: usize,
    rect: (usize, usize, usize, usize),
    out_tables: Option<&[[u16; 64]; 3]>,
) -> Result<Resized, JpegError> {
    check_resize_rules(parsed, factor)?;
    let (x, y, w, h) = rect;
    let win = McuWindow::of_rect(parsed, x, y, w, h)?;
    check_window_rules(parsed, w, h)?;
    let used = window_blocks(parsed, blocks, &win);
    check_dequant_range(parsed, &used)?;
    let full = reconstruct_rgb(parsed, &used, UpsampleMode::Fancy)?;
    let iw = full.width as usize;
    let mut data = Vec::with_capacity(w * h * 3);
    for yy in y..y + h {
        data.extend_from_slice(&full.data[3 * (yy * iw + x)..3 * (yy * iw + x + w)]);
    }
    let source_rgb = RgbImage { width: w as u32, height: h as u32, data };
    let rgb = downscale_box(&source_rgb, factor);
    let t = component_tables(parsed)?;
    let t = out_tables.copied().unwrap_or([t[0], t[1], t[2]]);
    let blocks = encode_rgb_blocks_tables(&rgb, Sampling::Yuv420, &t[0], &t[1], &t[2]);
    Ok(Resized { source_rgb, rgb, blocks })
}

/// The reference requantization of the MCUs of `win` (any sampling): per block, dequantize with
/// the source table (with the range check), `islow` IDCT with level shift and clamping (the
/// decoder's component samples), `islow` FDCT and quantization with `out_tables[component]`.
/// This is libjpeg-turbo's raw-data path (decompress to the component planes, compress the
/// planes with new tables), block for block. Returns the output blocks in window scan order
/// (window MCUs in raster order, blocks in MCU order; absolute DC).
pub fn requantize_window_blocks(
    parsed: &ParsedJpeg,
    blocks: &[[i16; 64]],
    win: &McuWindow,
    out_tables: &[[u16; 64]; 3],
) -> Result<Vec<[i16; 64]>, JpegError> {
    let tables = component_tables(parsed)?;
    let mut comp_of_block = Vec::new();
    for sc in &parsed.sos.components {
        let c = &parsed.sof.components[sc.sof_index];
        for _ in 0..(c.h_sampling as usize * c.v_sampling as usize) {
            comp_of_block.push(sc.sof_index);
        }
    }
    let nb = comp_of_block.len();
    let sof = &parsed.sof;
    let cols = sof.mcu_cols;
    let mut out = Vec::with_capacity(win.w * win.h * nb);
    for my in win.y0..win.y0 + win.h {
        for mx in win.x0..win.x0 + win.w {
            let m = my * cols + mx;
            for (b, &comp) in comp_of_block.iter().enumerate() {
                let blk = &blocks[m * nb + b];
                for z in 0..64 {
                    let v = blk[z] as i32 * tables[comp][z] as i32;
                    if !(IDCT_IN_MIN..=IDCT_IN_MAX).contains(&v) {
                        return Err(JpegError::DequantRange { block: m * nb + b, zigzag: z, value: v });
                    }
                }
                let px = crate::idct::idct_islow(&dequantize_natural(blk, &tables[comp]));
                out.push(crate::fdct::fdct_and_quantize(&px, &out_tables[comp]));
            }
        }
    }
    Ok(out)
}
