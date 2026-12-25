//! Core types, constants, and validation helpers for exact integer JPEG encoding
//! and coefficient-domain edits.

use alloc::{string::String, vec, vec::Vec};
use core::fmt;

#[cfg(feature = "std")]
use jpeg_ref::JpegError;
#[cfg(feature = "std")]
pub use jpeg_ref::idct::ZIGZAG_TO_NATURAL;

/// Maps zig-zag index `z` (`0..64`) to natural row-major 8x8 index `row * 8 + col`.
#[cfg(not(feature = "std"))]
pub const ZIGZAG_TO_NATURAL: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Default binary scale shift `k` (`K = 2^12 = 4096`).
pub const DEFAULT_SCALE_SHIFT: u32 = 12;

/// Minimum allowed binary scale shift `k` (`K = 2^1 = 2`, ensuring `K * Q / 2` is exact).
pub const MIN_SCALE_SHIFT: u32 = 1;

/// Maximum allowed binary scale shift `k` (`K = 2^24`, keeping matrix entries in `i32`
/// and `K * Q` products well within `u64` / `i64`).
pub const MAX_SCALE_SHIFT: u32 = 24;

/// Number of pixels in one `16x16` 4:2:0 MCU.
pub const MCU_PIXELS: usize = 256;

/// Number of interleaved RGB byte inputs in one `16x16` MCU (`16 * 16 * 3`).
pub const MCU_INPUT_LEN: usize = 768;

/// Number of `8x8` blocks in one 4:2:0 MCU (`[Y00, Y01, Y10, Y11, Cb, Cr]`).
pub const MCU_BLOCKS: usize = 6;

/// Number of DCT coefficients in one 4:2:0 MCU (`6 * 64`).
pub const MCU_COEFFS: usize = 384;

/// Six quantized `8x8` blocks (`[Y00, Y01, Y10, Y11, Cb, Cr]`) for one 4:2:0 MCU.
pub type McuBlocks = [[i16; 64]; MCU_BLOCKS];

/// Six `8x8` Euclidean remainder blocks corresponding to one 4:2:0 MCU.
pub type McuRemainders = [[u64; 64]; MCU_BLOCKS];

/// Maximum valid 8-bit baseline JPEG quantization table entry.
pub const MAX_QUANT_VAL: u16 = 255;

/// Inverse of [`ZIGZAG_TO_NATURAL`]: maps natural row-major `8x8` index `u * 8 + v`
/// to its zig-zag scan position `0..64`.
pub const NATURAL_TO_ZIGZAG: [usize; 64] = {
    let mut table = [0usize; 64];
    let mut z = 0usize;
    while z < 64 {
        table[ZIGZAG_TO_NATURAL[z]] = z;
        z += 1;
    }
    table
};

/// ITU-T T.81 Table K.1 base luminance quantization table in natural row-major order.
pub const ANNEX_K_LUMA_BASE: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
];

/// ITU-T T.81 Table K.2 base chrominance quantization table in natural row-major order.
pub const ANNEX_K_CHROMA_BASE: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

/// Errors returned by `zkd-jpeg-core` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JpegCoreError {
    /// Unsupported metadata marker or payload exceeding the JPEG segment limit.
    InvalidMetadata,
    /// Scale shift `k` is outside `[MIN_SCALE_SHIFT, MAX_SCALE_SHIFT]`.
    InvalidScaleShift { shift: u32 },
    /// Invalid linear tone parameters.
    InvalidLinearTone { detail: &'static str },
    /// Image dimensions are zero, exceed JPEG 16-bit limits, or violate MCU alignment.
    InvalidDimensions {
        width: usize,
        height: usize,
        detail: &'static str,
    },
    /// Input byte slice length does not match `width * height * 3`.
    BufferLengthMismatch { expected: usize, actual: usize },
    /// Quantization table entry is outside `1..=255`.
    InvalidQuantTable {
        component: &'static str,
        index: usize,
        value: u16,
    },
    /// JPEG quality parameter is outside `1..=100`.
    InvalidQuality(u8),
    /// Crop, redaction, or pixelation rectangle is empty or out of bounds.
    InvalidRect { detail: &'static str },
    /// Weighted-plane modulus `K * Q_f` is zero or overflows `u64`.
    InvalidModulus { k_scale: u64, q_val: u64 },
    /// Remainder value lies outside `[0, bound)`.
    RemainderOutOfRange { rem: u64, bound: u64 },
    /// Requested padded plane count is smaller than the minimum required `L_f`.
    InsufficientPlanes { required: usize, provided: usize },
    /// Bit slice for recomposition has wrong length or non-boolean entry.
    InvalidBitPlanes { detail: &'static str },
    /// Quantized coefficient exceeds `i16` or baseline JPEG category limits.
    CoeffOutOfRange { value: i64, detail: &'static str },
    /// Underlying error from `jpeg-ref` entropy encoding or parsing.
    JpegRef(String),
}

impl fmt::Display for JpegCoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMetadata => write!(f, "invalid JPEG metadata segment"),
            Self::InvalidScaleShift { shift } => write!(
                f,
                "invalid scale shift {shift}: must be in {MIN_SCALE_SHIFT}..={MAX_SCALE_SHIFT}"
            ),
            Self::InvalidLinearTone { detail } => write!(f, "invalid linear tone: {detail}"),
            Self::InvalidDimensions {
                width,
                height,
                detail,
            } => write!(f, "invalid dimensions {width}x{height}: {detail}"),
            Self::BufferLengthMismatch { expected, actual } => {
                write!(f, "buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidQuantTable {
                component,
                index,
                value,
            } => write!(
                f,
                "invalid {component} quantization entry at index {index}: {value} (must be 1..=255)"
            ),
            Self::InvalidQuality(q) => write!(f, "invalid quality {q}: must be in 1..=100"),
            Self::InvalidRect { detail } => write!(f, "invalid rectangle: {detail}"),
            Self::InvalidModulus { k_scale, q_val } => {
                write!(f, "invalid modulus K={k_scale}, Q={q_val}: product must be >= 1 without overflow")
            }
            Self::RemainderOutOfRange { rem, bound } => {
                write!(f, "remainder {rem} is out of range [0, {bound})")
            }
            Self::InsufficientPlanes { required, provided } => {
                write!(f, "insufficient planes: need at least {required}, got {provided}")
            }
            Self::InvalidBitPlanes { detail } => write!(f, "invalid bit planes: {detail}"),
            Self::CoeffOutOfRange { value, detail } => {
                write!(f, "coefficient {value} out of range: {detail}")
            }
            Self::JpegRef(msg) => write!(f, "jpeg-ref error: {msg}"),
        }
    }
}

impl core::error::Error for JpegCoreError {}

#[cfg(feature = "std")]
impl From<JpegError> for JpegCoreError {
    fn from(err: JpegError) -> Self {
        Self::JpegRef(err.to_string())
    }
}

/// 8-bit baseline JPEG quantization tables for luminance (`Y`) and chrominance (`Cb`, `Cr`),
/// stored in **natural** row-major `8x8` frequency order (`u * 8 + v`).
///
/// Every entry is guaranteed to lie in `1..=255`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantTables {
    /// Luminance (`Y`) quantization table in natural `(u, v)` order.
    pub luma: [u16; 64],
    /// Chrominance (`Cb`, `Cr`) quantization table in natural `(u, v)` order.
    pub chroma: [u16; 64],
}

impl QuantTables {
    /// Construct and validate quantization tables given in natural row-major `(u, v)` order.
    pub fn new(luma: [u16; 64], chroma: [u16; 64]) -> Result<Self, JpegCoreError> {
        let qt = Self { luma, chroma };
        qt.validate()?;
        Ok(qt)
    }

    /// Construct and validate quantization tables given in JPEG zig-zag order.
    pub fn from_zigzag(luma_zz: [u16; 64], chroma_zz: [u16; 64]) -> Result<Self, JpegCoreError> {
        let mut luma = [0u16; 64];
        let mut chroma = [0u16; 64];
        for z in 0..64 {
            let nat = ZIGZAG_TO_NATURAL[z];
            luma[nat] = luma_zz[z];
            chroma[nat] = chroma_zz[z];
        }
        Self::new(luma, chroma)
    }

    /// Build standard IJG-scaled ITU-T T.81 Annex K quantization tables for `quality in 1..=100`.
    ///
    /// Uses the canonical scaling rule:
    /// - `scale = 5000 / quality` for `quality < 50`,
    /// - `scale = 200 - 2 * quality` for `quality >= 50`,
    /// - `Q[i] = clamp((base[i] * scale + 50) / 100, 1, 255)`.
    pub fn from_quality(quality: u8) -> Result<Self, JpegCoreError> {
        if !(1..=100).contains(&quality) {
            return Err(JpegCoreError::InvalidQuality(quality));
        }
        let q = u32::from(quality);
        let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
        let mut luma = [0u16; 64];
        let mut chroma = [0u16; 64];
        for i in 0..64 {
            let lv = (u32::from(ANNEX_K_LUMA_BASE[i]) * scale + 50) / 100;
            let cv = (u32::from(ANNEX_K_CHROMA_BASE[i]) * scale + 50) / 100;
            luma[i] = lv.clamp(1, 255) as u16;
            chroma[i] = cv.clamp(1, 255) as u16;
        }
        Ok(Self { luma, chroma })
    }

    /// Validate that every luma and chroma entry lies in `1..=255`.
    pub fn validate(&self) -> Result<(), JpegCoreError> {
        for (index, &value) in self.luma.iter().enumerate() {
            if !(1..=MAX_QUANT_VAL).contains(&value) {
                return Err(JpegCoreError::InvalidQuantTable {
                    component: "luma",
                    index,
                    value,
                });
            }
        }
        for (index, &value) in self.chroma.iter().enumerate() {
            if !(1..=MAX_QUANT_VAL).contains(&value) {
                return Err(JpegCoreError::InvalidQuantTable {
                    component: "chroma",
                    index,
                    value,
                });
            }
        }
        Ok(())
    }

    /// Return the luminance quantization table in zig-zag order.
    pub fn luma_zigzag(&self) -> [u16; 64] {
        let mut out = [0u16; 64];
        for z in 0..64 {
            out[z] = self.luma[ZIGZAG_TO_NATURAL[z]];
        }
        out
    }

    /// Return the chrominance quantization table in zig-zag order.
    pub fn chroma_zigzag(&self) -> [u16; 64] {
        let mut out = [0u16; 64];
        for z in 0..64 {
            out[z] = self.chroma[ZIGZAG_TO_NATURAL[z]];
        }
        out
    }

    /// Return the quantization table for MCU block index `b in 0..6`
    /// (`0..4` = luma, `4..6` = chroma).
    #[inline]
    pub fn for_block(&self, block_idx: usize) -> &[u16; 64] {
        debug_assert!(block_idx < MCU_BLOCKS);
        if block_idx < 4 {
            &self.luma
        } else {
            &self.chroma
        }
    }

    /// Return the quantization entry for MCU coefficient index `f in 0..384`.
    #[inline]
    pub fn for_mcu_coeff(&self, coeff_idx: usize) -> u16 {
        debug_assert!(coeff_idx < MCU_COEFFS);
        self.for_block(coeff_idx / 64)[coeff_idx % 64]
    }

    /// Maximum entry across both luma and chroma tables.
    pub fn max_entry(&self) -> u16 {
        self.luma
            .iter()
            .chain(self.chroma.iter())
            .copied()
            .max()
            .unwrap_or(0)
    }

    /// Minimum entry across both luma and chroma tables.
    pub fn min_entry(&self) -> u16 {
        self.luma
            .iter()
            .chain(self.chroma.iter())
            .copied()
            .min()
            .unwrap_or(0)
    }
}

/// Rectangle aligned to the `16x16` 4:2:0 MCU grid (coordinates in MCU units).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McuRect {
    /// Left MCU column index (`0..mcu_cols`).
    pub mcu_x: usize,
    /// Top MCU row index (`0..mcu_rows`).
    pub mcu_y: usize,
    /// Width in MCUs (`>= 1`).
    pub mcu_w: usize,
    /// Height in MCUs (`>= 1`).
    pub mcu_h: usize,
}

impl McuRect {
    /// Create a rectangle in MCU coordinates.
    pub const fn new(mcu_x: usize, mcu_y: usize, mcu_w: usize, mcu_h: usize) -> Self {
        Self {
            mcu_x,
            mcu_y,
            mcu_w,
            mcu_h,
        }
    }

    /// Check that this rectangle is non-empty and fits within `mcu_cols x mcu_rows`.
    pub fn validate(&self, mcu_cols: usize, mcu_rows: usize) -> Result<(), JpegCoreError> {
        if self.mcu_w == 0 || self.mcu_h == 0 {
            return Err(JpegCoreError::InvalidRect {
                detail: "MCU rectangle width and height must be non-zero",
            });
        }
        let x_end = self.mcu_x.checked_add(self.mcu_w).ok_or(JpegCoreError::InvalidRect {
            detail: "MCU rectangle x + width overflows",
        })?;
        let y_end = self.mcu_y.checked_add(self.mcu_h).ok_or(JpegCoreError::InvalidRect {
            detail: "MCU rectangle y + height overflows",
        })?;
        if x_end > mcu_cols || y_end > mcu_rows {
            return Err(JpegCoreError::InvalidRect {
                detail: "MCU rectangle extends past image bounds",
            });
        }
        Ok(())
    }

    /// Return true iff MCU `(mr, mc)` lies inside this rectangle.
    #[inline]
    pub const fn contains(&self, mr: usize, mc: usize) -> bool {
        mc >= self.mcu_x
            && mc < self.mcu_x + self.mcu_w
            && mr >= self.mcu_y
            && mr < self.mcu_y + self.mcu_h
    }
}

/// Quantized 4:2:0 DCT coefficients for an image whose dimensions are multiples of 16.
///
/// Layout:
/// - `blocks` has length `mcu_rows * mcu_cols * 6`, stored in raster MCU order
///   `(mcu_row * mcu_cols + mcu_col) * 6 + block_idx`.
/// - Within each MCU, `block_idx` follows baseline 4:2:0 scan order:
///   `0 = Y00` (top-left), `1 = Y01` (top-right), `2 = Y10` (bottom-left),
///   `3 = Y11` (bottom-right), `4 = Cb`, `5 = Cr`.
/// - Within each `8x8` block, coefficients are stored in **natural** row-major
///   frequency order `u * 8 + v` (`0` is DC, `1..64` are AC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coeffs {
    /// Image width in pixels (positive multiple of 16).
    pub width: usize,
    /// Image height in pixels (positive multiple of 16).
    pub height: usize,
    /// Number of MCU columns (`width / 16`).
    pub mcu_cols: usize,
    /// Number of MCU rows (`height / 16`).
    pub mcu_rows: usize,
    /// Quantized `8x8` blocks in MCU scan order and natural frequency order.
    pub blocks: Vec<[i16; 64]>,
}

impl Coeffs {
    /// Validate image dimensions as positive multiples of 16 fitting in 16-bit JPEG headers.
    pub fn validate_dimensions(width: usize, height: usize) -> Result<(usize, usize), JpegCoreError> {
        if width == 0 || height == 0 {
            return Err(JpegCoreError::InvalidDimensions {
                width,
                height,
                detail: "width and height must be non-zero",
            });
        }
        if !width.is_multiple_of(16) || !height.is_multiple_of(16) {
            return Err(JpegCoreError::InvalidDimensions {
                width,
                height,
                detail: "width and height must be multiples of 16",
            });
        }
        if width > usize::from(u16::MAX) || height > usize::from(u16::MAX) {
            return Err(JpegCoreError::InvalidDimensions {
                width,
                height,
                detail: "width and height must fit in u16 for JPEG SOF0",
            });
        }
        Ok((width / 16, height / 16))
    }

    /// Construct a `Coeffs` container after checking dimensions and block count.
    pub fn new(width: usize, height: usize, blocks: Vec<[i16; 64]>) -> Result<Self, JpegCoreError> {
        let (mcu_cols, mcu_rows) = Self::validate_dimensions(width, height)?;
        let expected = mcu_cols * mcu_rows * MCU_BLOCKS;
        if blocks.len() != expected {
            return Err(JpegCoreError::BufferLengthMismatch {
                expected,
                actual: blocks.len(),
            });
        }
        Ok(Self {
            width,
            height,
            mcu_cols,
            mcu_rows,
            blocks,
        })
    }

    /// Create an all-zero coefficient array (corresponds to solid neutral gray `(128, 128, 128)`).
    pub fn zeroed(width: usize, height: usize) -> Result<Self, JpegCoreError> {
        let (mcu_cols, mcu_rows) = Self::validate_dimensions(width, height)?;
        let blocks = vec![[0i16; 64]; mcu_cols * mcu_rows * MCU_BLOCKS];
        Ok(Self {
            width,
            height,
            mcu_cols,
            mcu_rows,
            blocks,
        })
    }

    /// Verify internal structural consistency of `self`.
    pub fn validate(&self) -> Result<(), JpegCoreError> {
        let (mcu_cols, mcu_rows) = Self::validate_dimensions(self.width, self.height)?;
        if self.mcu_cols != mcu_cols || self.mcu_rows != mcu_rows {
            return Err(JpegCoreError::InvalidDimensions {
                width: self.width,
                height: self.height,
                detail: "mcu_cols/mcu_rows do not match width/height",
            });
        }
        let expected = mcu_cols * mcu_rows * MCU_BLOCKS;
        if self.blocks.len() != expected {
            return Err(JpegCoreError::BufferLengthMismatch {
                expected,
                actual: self.blocks.len(),
            });
        }
        Ok(())
    }

    /// Total number of `16x16` MCUs (`mcu_cols * mcu_rows`).
    #[inline]
    pub fn mcu_count(&self) -> usize {
        self.mcu_cols * self.mcu_rows
    }

    /// Raster MCU index `mr * mcu_cols + mc`.
    #[inline]
    pub fn mcu_index(&self, mr: usize, mc: usize) -> usize {
        debug_assert!(mr < self.mcu_rows && mc < self.mcu_cols);
        mr * self.mcu_cols + mc
    }

    /// Slice of the 6 blocks `[Y00, Y01, Y10, Y11, Cb, Cr]` for MCU `(mr, mc)`.
    #[inline]
    pub fn mcu(&self, mr: usize, mc: usize) -> &[[i16; 64]] {
        let base = self.mcu_index(mr, mc) * MCU_BLOCKS;
        &self.blocks[base..base + MCU_BLOCKS]
    }

    /// Mutable slice of the 6 blocks for MCU `(mr, mc)`.
    #[inline]
    pub fn mcu_mut(&mut self, mr: usize, mc: usize) -> &mut [[i16; 64]] {
        let base = self.mcu_index(mr, mc) * MCU_BLOCKS;
        &mut self.blocks[base..base + MCU_BLOCKS]
    }

    /// Borrow block `b in 0..6` of MCU `(mr, mc)`.
    #[inline]
    pub fn block(&self, mr: usize, mc: usize, b: usize) -> &[i16; 64] {
        debug_assert!(b < MCU_BLOCKS);
        &self.blocks[self.mcu_index(mr, mc) * MCU_BLOCKS + b]
    }

    /// Mutably borrow block `b in 0..6` of MCU `(mr, mc)`.
    #[inline]
    pub fn block_mut(&mut self, mr: usize, mc: usize, b: usize) -> &mut [i16; 64] {
        debug_assert!(b < MCU_BLOCKS);
        let idx = self.mcu_index(mr, mc) * MCU_BLOCKS + b;
        &mut self.blocks[idx]
    }

    /// Convert all blocks from natural row-major `(u, v)` order into zig-zag scan order
    /// (as expected by `jpeg-ref`).
    pub fn to_zigzag_blocks(&self) -> Vec<[i16; 64]> {
        self.blocks
            .iter()
            .map(|blk| core::array::from_fn(|z| blk[ZIGZAG_TO_NATURAL[z]]))
            .collect()
    }

    /// Build `Coeffs` from zig-zag blocks (e.g., decoded by `jpeg_ref::entropy::decode_ecs`).
    pub fn from_zigzag_blocks(
        width: usize,
        height: usize,
        zz_blocks: &[[i16; 64]],
    ) -> Result<Self, JpegCoreError> {
        let (mcu_cols, mcu_rows) = Self::validate_dimensions(width, height)?;
        let expected = mcu_cols * mcu_rows * MCU_BLOCKS;
        if zz_blocks.len() != expected {
            return Err(JpegCoreError::BufferLengthMismatch {
                expected,
                actual: zz_blocks.len(),
            });
        }
        let blocks = zz_blocks
            .iter()
            .map(|zz| core::array::from_fn(|n| zz[NATURAL_TO_ZIGZAG[n]]))
            .collect();
        Ok(Self {
            width,
            height,
            mcu_cols,
            mcu_rows,
            blocks,
        })
    }
}

/// Output of an exact quantized integer transform: quantized coefficients paired with
/// per-coefficient Euclidean remainders in `[0, divisor)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedCoeffs {
    /// Quantized DCT coefficients.
    pub coeffs: Coeffs,
    /// Remainders in the same MCU/block/natural-frequency layout as `coeffs.blocks`.
    pub remainders: Vec<[u64; 64]>,
}
