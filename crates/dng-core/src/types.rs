use alloc::vec::Vec;
use core::fmt;

/// Fixed output bit depth of the RAW developer (8-bit sRGB).
pub const OUTPUT_BITS: u8 = 8;

/// Maximum supported power-of-two lookup table size (`2^20 = 1,048,576`).
pub const MAX_TABLE_SIZE: usize = 1 << 20;

/// Normalization denominator for tone-curve control points (`0..=10_000` maps to `[0.0, 1.0]`).
pub const TONE_POINT_MAX: u16 = 10_000;

/// Maximum absolute exposure adjustment in hundredths of an EV (`+/- 10.00 EV`).
pub const MAX_EXPOSURE_EV_HUNDREDTHS: i32 = 1_000;

/// Maximum supported shift for white-balance, color-matrix, and fused kernel denominators.
pub const MAX_SHIFT: u8 = 24;

/// Default fused kernel denominator exponent `d` (`D = 2^d`).
///
/// Chosen as the smallest power-of-two denominator exponent that clears the
/// 50 dB PSNR target against the unrounded floating-point reference pipeline on
/// 14-bit Bayer inputs.
pub const DEFAULT_KERNEL_SHIFT: u8 = 10;

/// Color Filter Array (CFA) 2x2 repeating pattern at the top-left corner of a Bayer frame.
///
/// Positions are ordered row-major within each 2x2 cell:
/// `pos = ((row & 1) << 1) | (col & 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CfaPhase {
    /// Row 0: R, G; Row 1: G, B.
    Rggb = 0,
    /// Row 0: G, R; Row 1: B, G.
    Grbg = 1,
    /// Row 0: G, B; Row 1: R, G.
    Gbrg = 2,
    /// Row 0: B, G; Row 1: G, R.
    Bggr = 3,
}

/// Color site kind within a 2x2 Bayer cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SiteKind {
    /// Red photosite.
    R,
    /// Green photosite on a red row (horizontally adjacent to R, vertically to B).
    Gr,
    /// Green photosite on a blue row (vertically adjacent to R, horizontally to B).
    Gb,
    /// Blue photosite.
    B,
}

impl CfaPhase {
    /// Converts a canonical numeric identifier (`0..=3`) into a `CfaPhase`.
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Rggb),
            1 => Some(Self::Grbg),
            2 => Some(Self::Gbrg),
            3 => Some(Self::Bggr),
            _ => None,
        }
    }

    /// Returns the 2x2 cell index `0..4` (row-major) for pixel `(row, col)`.
    #[inline]
    pub const fn pos(row: usize, col: usize) -> usize {
        ((row & 1) << 1) | (col & 1)
    }

    /// Returns the site kind at 2x2 cell index `pos` (`0..4`).
    #[inline]
    pub const fn site_at_pos(self, pos: usize) -> SiteKind {
        const TABLE: [[SiteKind; 4]; 4] = [
            [SiteKind::R, SiteKind::Gr, SiteKind::Gb, SiteKind::B],
            [SiteKind::Gr, SiteKind::R, SiteKind::B, SiteKind::Gb],
            [SiteKind::Gb, SiteKind::B, SiteKind::R, SiteKind::Gr],
            [SiteKind::B, SiteKind::Gb, SiteKind::Gr, SiteKind::R],
        ];
        TABLE[self as usize][pos & 3]
    }

    /// Returns the site kind at image coordinate `(row, col)`.
    #[inline]
    pub const fn site_at(self, row: usize, col: usize) -> SiteKind {
        self.site_at_pos(Self::pos(row, col))
    }
}

/// Borrowed raw Bayer sensor frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BayerFrame<'a> {
    /// Raster-order raw sensor samples, each in `[0, 2^bits)`.
    pub samples: &'a [u16],
    /// Frame width in pixels (must be even and `>= 2`).
    pub width: usize,
    /// Frame height in pixels (must be even and `>= 2`).
    pub height: usize,
    /// CFA pattern of the top-left 2x2 cell.
    pub cfa: CfaPhase,
    /// Sensor bit depth (e.g., 12 or 14; valid range `1..=16`).
    pub bits: u8,
}

impl<'a> BayerFrame<'a> {
    /// Validates dimensions, buffer length, bit depth, and sample bounds.
    pub fn validate(&self) -> Result<(), DngError> {
        if self.width < 2 || self.height < 2 || (self.width & 1) != 0 || (self.height & 1) != 0 {
            return Err(DngError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        if self.bits == 0 || self.bits > 16 {
            return Err(DngError::InvalidBitDepth(self.bits));
        }
        let expected = self
            .width
            .checked_mul(self.height)
            .ok_or(DngError::InvalidDimensions {
                width: self.width,
                height: self.height,
            })?;
        if self.samples.len() != expected {
            return Err(DngError::SampleCountMismatch {
                expected,
                actual: self.samples.len(),
            });
        }
        let limit = 1u32 << self.bits;
        for (index, &sample) in self.samples.iter().enumerate() {
            if u32::from(sample) >= limit {
                return Err(DngError::SampleOutOfRange {
                    index,
                    value: sample,
                    bits: self.bits,
                });
            }
        }
        Ok(())
    }
}

/// Output crop rectangle in input-frame coordinates.
///
/// Both `x` and `y` must be even so the 2x2 CFA phase alignment is preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// Solid-fill redaction rectangle in output-cropped coordinates.
///
/// Pixels inside a redaction box have all linear taps set to zero, read no
/// sensor samples, and emit `fill` directly in the developed RGB image.
/// When multiple boxes overlap, the last box in the descriptor takes precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RedactionBox {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub fill: [u8; 3],
}

impl RedactionBox {
    /// Returns `true` if output coordinate `(ox, oy)` lies inside this box.
    #[inline]
    pub const fn contains(&self, ox: usize, oy: usize) -> bool {
        ox >= self.x
            && oy >= self.y
            && ox < self.x.saturating_add(self.width)
            && oy < self.y.saturating_add(self.height)
    }
}

/// Control point `(x, y)` on a normalized shadow/highlight tone curve.
///
/// Coordinates are integer fractions of [`TONE_POINT_MAX`] (`10_000`),
/// representing `x / 10_000` and `y / 10_000` in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TonePoint {
    pub x: u16,
    pub y: u16,
}

/// Nonlinear tone-mapping parameters applied before the sRGB OETF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToneParams {
    /// Exposure compensation in hundredths of an EV (e.g., `+50` is `+0.50 EV`).
    pub exposure_ev_hundredths: i32,
    /// Control points for a monotone cubic Hermite shadow/highlight curve.
    ///
    /// An empty list represents the identity curve `y = x`. Otherwise, points
    /// must start at `x = 0`, end at `x = TONE_POINT_MAX`, have strictly
    /// increasing `x`, and non-decreasing `y` in `0..=TONE_POINT_MAX`.
    pub curve: Vec<TonePoint>,
}

impl ToneParams {
    /// Returns an identity tone configuration (0 EV, identity curve).
    pub fn identity() -> Self {
        Self {
            exposure_ev_hundredths: 0,
            curve: Vec::new(),
        }
    }
}

/// Public RAW development descriptor defining the entire deterministic pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevDescriptor {
    /// Expected input CFA pattern.
    pub cfa: CfaPhase,
    /// Expected sensor bit depth (`1..=16`, typically 12 or 14).
    pub bits: u8,
    /// Per-CFA-position black level in 2x2 row-major order.
    pub black: [u16; 4],
    /// Sensor white (saturation) level; must exceed `max(black)` and be `< 2^bits`.
    pub white: u16,
    /// Per-CFA-position white-balance gain numerators (denominator `2^wb_shift`),
    /// in 2x2 row-major order.
    pub wb_gains: [u32; 4],
    /// Denominator exponent `g` for white-balance gains (`2^g`).
    pub wb_shift: u8,
    /// 3x3 fixed-point camera-RGB to linear-sRGB matrix (row-major, denominator `2^matrix_shift`).
    pub color_matrix: [[i32; 3]; 3],
    /// Denominator exponent `m` for `color_matrix` (`2^m`).
    pub matrix_shift: u8,
    /// Common denominator exponent `d` (`D = 2^d`) for the 12 fused 5x5 kernels.
    pub kernel_shift: u8,
    /// Optional output crop rectangle (even offsets). `None` keeps the full frame.
    pub crop: Option<CropRect>,
    /// Optional solid redaction boxes in output-cropped coordinates.
    pub redactions: Vec<RedactionBox>,
    /// Exposure and shadow/highlight curve parameters (followed by sRGB OETF).
    pub tone: ToneParams,
    /// Output bit depth (must be `8`).
    pub output_bits: u8,
}

impl DevDescriptor {
    /// Returns the effective sensor linear white range `white - max(black)`.
    pub fn white_range(&self) -> Result<i64, DngError> {
        let max_black = *self.black.iter().max().unwrap_or(&0);
        if self.white <= max_black {
            return Err(DngError::InvalidBlackWhite {
                max_black,
                white: self.white,
                bits: self.bits,
            });
        }
        Ok(i64::from(self.white) - i64::from(max_black))
    }

    /// Validates all descriptor fields and invariants.
    pub fn validate(&self) -> Result<(), DngError> {
        if self.bits == 0 || self.bits > 16 {
            return Err(DngError::InvalidBitDepth(self.bits));
        }
        if self.output_bits != OUTPUT_BITS {
            return Err(DngError::UnsupportedOutputBits(self.output_bits));
        }
        let max_black = *self.black.iter().max().unwrap_or(&0);
        let limit = 1u32 << self.bits;
        if self.white <= max_black || u32::from(self.white) >= limit {
            return Err(DngError::InvalidBlackWhite {
                max_black,
                white: self.white,
                bits: self.bits,
            });
        }
        if self.wb_shift > MAX_SHIFT {
            return Err(DngError::ShiftTooLarge {
                field: "wb_shift",
                shift: self.wb_shift,
                max: MAX_SHIFT,
            });
        }
        if self.matrix_shift > MAX_SHIFT {
            return Err(DngError::ShiftTooLarge {
                field: "matrix_shift",
                shift: self.matrix_shift,
                max: MAX_SHIFT,
            });
        }
        if self.kernel_shift > MAX_SHIFT {
            return Err(DngError::ShiftTooLarge {
                field: "kernel_shift",
                shift: self.kernel_shift,
                max: MAX_SHIFT,
            });
        }
        if let Some(crop) = self.crop {
            if (crop.x & 1) != 0 || (crop.y & 1) != 0 || crop.width == 0 || crop.height == 0 {
                return Err(DngError::InvalidCrop(crop));
            }
        }
        if self.tone.exposure_ev_hundredths.abs() > MAX_EXPOSURE_EV_HUNDREDTHS {
            return Err(DngError::ExposureOutOfRange(
                self.tone.exposure_ev_hundredths,
            ));
        }
        if !self.tone.curve.is_empty() {
            let pts = &self.tone.curve;
            if pts.len() < 2
                || pts[0].x != 0
                || pts[pts.len() - 1].x != TONE_POINT_MAX
                || pts[0].y > TONE_POINT_MAX
            {
                return Err(DngError::InvalidToneCurve);
            }
            for w in pts.windows(2) {
                if w[1].x <= w[0].x
                    || w[1].x > TONE_POINT_MAX
                    || w[1].y < w[0].y
                    || w[1].y > TONE_POINT_MAX
                {
                    return Err(DngError::InvalidToneCurve);
                }
            }
        }
        Ok(())
    }

    /// Resolves and validates the output crop rectangle against `frame`.
    #[cfg(feature = "std")]
    pub(crate) fn resolve_crop(&self, width: usize, height: usize) -> Result<CropRect, DngError> {
        resolve_crop_for(self.crop, width, height)
    }
}

pub(crate) fn resolve_crop_for(
    crop: Option<CropRect>,
    width: usize,
    height: usize,
) -> Result<CropRect, DngError> {
    match crop {
        None => Ok(CropRect {
            x: 0,
            y: 0,
            width,
            height,
        }),
        Some(c) => {
            if (c.x & 1) != 0 || (c.y & 1) != 0 || c.width == 0 || c.height == 0 {
                return Err(DngError::InvalidCrop(c));
            }
            let x_end = c.x.checked_add(c.width).ok_or(DngError::CropOutOfBounds {
                crop: c,
                frame_width: width,
                frame_height: height,
            })?;
            let y_end = c.y.checked_add(c.height).ok_or(DngError::CropOutOfBounds {
                crop: c,
                frame_width: width,
                frame_height: height,
            })?;
            if x_end > width || y_end > height {
                return Err(DngError::CropOutOfBounds {
                    crop: c,
                    frame_width: width,
                    frame_height: height,
                });
            }
            Ok(c)
        }
    }
}

/// Errors returned by descriptor validation, kernel compilation, or development.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DngError {
    InvalidDimensions {
        width: usize,
        height: usize,
    },
    InvalidBitDepth(u8),
    SampleCountMismatch {
        expected: usize,
        actual: usize,
    },
    SampleOutOfRange {
        index: usize,
        value: u16,
        bits: u8,
    },
    UnsupportedOutputBits(u8),
    InvalidBlackWhite {
        max_black: u16,
        white: u16,
        bits: u8,
    },
    ShiftTooLarge {
        field: &'static str,
        shift: u8,
        max: u8,
    },
    InvalidCrop(CropRect),
    CropOutOfBounds {
        crop: CropRect,
        frame_width: usize,
        frame_height: usize,
    },
    ExposureOutOfRange(i32),
    InvalidToneCurve,
    FrameDescriptorMismatch {
        field: &'static str,
    },
    ArithmeticOverflow,
    TableTooLarge {
        span_len: u64,
        max: usize,
    },
    LinearValueOutOfRange {
        value: i64,
        lo: i64,
        hi: i64,
    },
}

impl fmt::Display for DngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid Bayer dimensions {width}x{height} (must be even and >= 2)")
            }
            Self::InvalidBitDepth(bits) => {
                write!(f, "invalid sensor bit depth {bits} (expected 1..=16)")
            }
            Self::SampleCountMismatch { expected, actual } => {
                write!(f, "sample count mismatch: expected {expected}, got {actual}")
            }
            Self::SampleOutOfRange { index, value, bits } => {
                write!(f, "sample {value} at index {index} exceeds {bits}-bit range")
            }
            Self::UnsupportedOutputBits(bits) => {
                write!(f, "unsupported output bit depth {bits} (only 8 is supported)")
            }
            Self::InvalidBlackWhite {
                max_black,
                white,
                bits,
            } => write!(
                f,
                "invalid black/white levels: max(black)={max_black}, white={white}, bits={bits}"
            ),
            Self::ShiftTooLarge { field, shift, max } => {
                write!(f, "{field}={shift} exceeds maximum {max}")
            }
            Self::InvalidCrop(crop) => {
                write!(
                    f,
                    "invalid crop rectangle ({}, {}, {}x{}): offsets must be even and size > 0",
                    crop.x, crop.y, crop.width, crop.height
                )
            }
            Self::CropOutOfBounds {
                crop,
                frame_width,
                frame_height,
            } => write!(
                f,
                "crop ({}, {}, {}x{}) exceeds frame {}x{}",
                crop.x, crop.y, crop.width, crop.height, frame_width, frame_height
            ),
            Self::ExposureOutOfRange(ev) => {
                write!(
                    f,
                    "exposure {ev}/100 EV exceeds supported range +/-{MAX_EXPOSURE_EV_HUNDREDTHS}/100 EV"
                )
            }
            Self::InvalidToneCurve => write!(
                f,
                "invalid tone curve (must start at x=0, end at x={TONE_POINT_MAX}, strictly increasing x, non-decreasing y)"
            ),
            Self::FrameDescriptorMismatch { field } => {
                write!(f, "frame and descriptor/kernels disagree on {field}")
            }
            Self::ArithmeticOverflow => write!(f, "integer overflow while compiling fused kernels"),
            Self::TableTooLarge { span_len, max } => {
                write!(
                    f,
                    "guaranteed linear span length {span_len} exceeds table size cap {max}"
                )
            }
            Self::LinearValueOutOfRange { value, lo, hi } => {
                write!(f, "linear value {value} outside table span [{lo}, {hi}]")
            }
        }
    }
}

impl core::error::Error for DngError {}
