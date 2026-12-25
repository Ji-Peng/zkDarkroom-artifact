//! Exact orientation, linear tone, and requantization of 4:2:0 DCT coefficients.
//!
//! For output frequency `f`, let `tau(f)` be its source frequency and `sigma` its
//! orientation sign. With `K = gain_den`, component gain numerator `g`, and luma
//! DC offset `O = 8 * K * dc_offset_luma` (zero for all other coefficients),
//! `K * Q'_f * c'_f + rem_f - S'_f = g * sigma * Q_tau * c_tau + O`,
//! where `S'_f = floor(K * Q'_f / 2)` and `0 <= rem_f < K * Q'_f`.

use crate::{Coeffs, EncodedCoeffs, JpegCoreError, MCU_BLOCKS, QuantTables};
use alloc::vec::Vec;

/// Pixel orientation, with clockwise rotations and horizontal/vertical mirrors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Orientation {
    /// No change.
    Identity = 0,
    /// Mirror left to right.
    FlipH = 1,
    /// Mirror top to bottom.
    FlipV = 2,
    /// Rotate 180 degrees.
    Rot180 = 3,
    /// Reflect across the main diagonal.
    Transpose = 4,
    /// Rotate 90 degrees clockwise.
    Rot90 = 5,
    /// Rotate 270 degrees clockwise.
    Rot270 = 6,
    /// Reflect across the anti-diagonal.
    Transverse = 7,
}

impl Orientation {
    /// Stable tag in the range 0 through 7.
    pub const fn tag(self) -> u8 {
        self as u8
    }
    /// Decode a stable tag.
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Identity),
            1 => Some(Self::FlipH),
            2 => Some(Self::FlipV),
            3 => Some(Self::Rot180),
            4 => Some(Self::Transpose),
            5 => Some(Self::Rot90),
            6 => Some(Self::Rot270),
            7 => Some(Self::Transverse),
            _ => None,
        }
    }
    /// Whether the output width and height are exchanged.
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rot90 | Self::Rot270 | Self::Transverse
        )
    }
    /// Output dimensions for input dimensions `(w, h)`.
    pub const fn out_dims(self, w: usize, h: usize) -> (usize, usize) {
        if self.swaps_axes() { (h, w) } else { (w, h) }
    }
    const fn flips(self) -> (bool, bool) {
        match self {
            Self::Identity | Self::Transpose => (false, false),
            Self::FlipH | Self::Rot90 => (true, false),
            Self::FlipV | Self::Rot270 => (false, true),
            Self::Rot180 | Self::Transverse => (true, true),
        }
    }
    /// The orientation that undoes this one.
    pub const fn inverse(self) -> Self {
        match self {
            Self::Rot90 => Self::Rot270,
            Self::Rot270 => Self::Rot90,
            o => o,
        }
    }
    /// Source block of output block `block` for a source grid of `src_mcu_cols x src_mcu_rows`
    /// 4:2:0 MCUs (six blocks per MCU in the order Y0, Y1, Y2, Y3, Cb, Cr).
    ///
    /// The same map with [`Self::inverse`] on the output grid returns the output block that reads
    /// a given source block.
    pub fn source_block(self, src_mcu_cols: usize, src_mcu_rows: usize, block: usize) -> usize {
        let (out_cols, _) = self.out_dims(src_mcu_cols, src_mcu_rows);
        let mcu = block / MCU_BLOCKS;
        let b = block % MCU_BLOCKS;
        let (sx, sy) = self.source_xy(mcu % out_cols, mcu / out_cols, src_mcu_cols, src_mcu_rows);
        let sb = if b < 4 {
            let (x, y) = self.source_xy(b % 2, b / 2, 2, 2);
            y * 2 + x
        } else {
            b
        };
        (sy * src_mcu_cols + sx) * MCU_BLOCKS + sb
    }
    /// Source frequency and sign of output natural frequency `f < 64`.
    pub const fn source_freq(self, f: usize) -> (usize, i8) {
        let (u, v) = (f / 8, f % 8);
        let sf = if self.swaps_axes() { v * 8 + u } else { f };
        let (fh, fv) = self.flips();
        let negative = (fh && v % 2 == 1) != (fv && u % 2 == 1);
        (sf, if negative { -1 } else { 1 })
    }
    // Map an output coordinate back to a source coordinate on a rectangular grid.
    fn source_xy(self, x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
        let (ow, oh) = self.out_dims(w, h);
        let (fh, fv) = self.flips();
        let x = if fh { ow - 1 - x } else { x };
        let y = if fv { oh - 1 - y } else { y };
        if self.swaps_axes() { (y, x) } else { (x, y) }
    }
}

impl QuantTables {
    /// Transpose both tables for an axis-swapping orientation; otherwise copy them.
    /// A pure orientation preserves dequantized coefficients exactly when these are the output tables.
    pub fn oriented(&self, o: Orientation) -> Self {
        if !o.swaps_axes() {
            return self.clone();
        }
        Self {
            luma: core::array::from_fn(|f| self.luma[(f % 8) * 8 + f / 8]),
            chroma: core::array::from_fn(|f| self.chroma[(f % 8) * 8 + f / 8]),
        }
    }
}

/// Linear contrast, saturation, and luma brightness in level-shifted pixel space.
///
/// Luma is `g_y * (p - 128) + 128 + dc_offset_luma`; chroma is
/// `g_c * (p - 128) + 128`. Coefficient-domain values are not clamped; a
/// decoder clamps at display. Requantization can introduce rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearTone {
    /// Luma gain numerator.
    pub gain_num_luma: u32,
    /// Chroma gain numerator.
    pub gain_num_chroma: u32,
    /// Shared positive denominator.
    pub gain_den: u32,
    /// Luma pixel offset.
    pub dc_offset_luma: i32,
}
impl LinearTone {
    /// Unit gain and zero offset.
    pub const fn identity() -> Self {
        Self {
            gain_num_luma: 1,
            gain_num_chroma: 1,
            gain_den: 1,
            dc_offset_luma: 0,
        }
    }
    /// Validate the denominator, gain numerators, and offset.
    ///
    /// The luma gain must be positive: a zero luma gain maps every input to the
    /// same image, so the edit would say nothing about its source. A zero chroma
    /// gain (full desaturation) is allowed.
    pub fn validate(&self) -> Result<(), JpegCoreError> {
        if !(1..=64).contains(&self.gain_den)
            || self.gain_num_luma == 0
            || self.gain_num_luma > 4 * self.gain_den
            || self.gain_num_chroma > 4 * self.gain_den
            || !(-255..=255).contains(&self.dc_offset_luma)
        {
            return Err(JpegCoreError::InvalidLinearTone {
                detail: "denominator, gain, or offset outside allowed range",
            });
        }
        Ok(())
    }
}

/// Map an output block and natural frequency to `(source block, source frequency, sign)`.
///
/// The source dimensions and layout must be valid. Invalid output indices return an error.
pub fn orient_tone_source_map(
    src: &Coeffs,
    o: Orientation,
    block: usize,
    f: usize,
) -> Result<(usize, usize, i8), JpegCoreError> {
    src.validate()?;
    if block >= src.blocks.len() || f >= 64 {
        return Err(JpegCoreError::InvalidRect {
            detail: "output block or frequency outside image",
        });
    }
    Ok(source_map(src, o, block, f))
}

fn source_map(src: &Coeffs, o: Orientation, block: usize, f: usize) -> (usize, usize, i8) {
    let (sf, sign) = o.source_freq(f);
    (o.source_block(src.mcu_cols, src.mcu_rows, block), sf, sign)
}

/// Apply orientation and linear tone, then quantize with exact Euclidean remainders.
///
/// Output coefficients must lie in the baseline JPEG range: DC in `[-1024, 1023]`
/// and AC in `[-1023, 1023]` (a baseline AC magnitude category holds at most 10
/// bits). See the module documentation for the integer relation. No pixel-domain clamping is performed.
pub fn orient_tone_requantize(
    src: &Coeffs,
    o: Orientation,
    tone: &LinearTone,
    q_in: &QuantTables,
    q_out: &QuantTables,
) -> Result<EncodedCoeffs, JpegCoreError> {
    src.validate()?;
    tone.validate()?;
    q_in.validate()?;
    q_out.validate()?;
    let (width, height) = o.out_dims(src.width, src.height);
    let mut blocks = Vec::with_capacity(src.blocks.len());
    let mut remainders = Vec::with_capacity(src.blocks.len());
    let k = i64::from(tone.gain_den);
    for b in 0..src.blocks.len() {
        let component = b % MCU_BLOCKS;
        let gain = i64::from(if component < 4 {
            tone.gain_num_luma
        } else {
            tone.gain_num_chroma
        });
        let mut out = [0i16; 64];
        let mut rem = [0u64; 64];
        for f in 0..64 {
            let (sb, sf, sign) = source_map(src, o, b, f);
            let step = k * i64::from(q_out.for_block(component)[f]);
            let offset = if component < 4 && f == 0 {
                8 * k * i64::from(tone.dc_offset_luma)
            } else {
                0
            };
            let num = gain
                * i64::from(sign)
                * i64::from(q_in.for_block(component)[sf])
                * i64::from(src.blocks[sb][sf])
                + offset
                + step / 2;
            let value = num.div_euclid(step);
            let min = if f == 0 { -1024 } else { -1023 };
            if !(min..=1023).contains(&value) {
                return Err(JpegCoreError::CoeffOutOfRange {
                    value,
                    detail: "oriented tone coefficient exceeds baseline range",
                });
            }
            out[f] = value as i16;
            rem[f] = num.rem_euclid(step) as u64;
        }
        blocks.push(out);
        remainders.push(rem);
    }
    Ok(EncodedCoeffs {
        coeffs: Coeffs::new(width, height, blocks)?,
        remainders,
    })
}
