//! Hop 1 RAW development statement builders matching `zkd-dng-core` and the Jolt baseline.

use p3_baby_bear::default_babybear_poseidon2_16;
use p3_field::{PrimeCharacteristicRing, PrimeField32};
use p3_symmetric::Permutation;
use zkd_bayer::Cfa;
use zkd_dng_core::{
    CfaPhase, CropRect, DEFAULT_KERNEL_SHIFT, DevDescriptor, DngError, FusedKernels, OUTPUT_BITS,
    RedactionBox, SiteKind, TONE_POINT_MAX, Table, ToneParams, TonePoint, compile,
};
use zkd_jpeg_core::{
    Coeffs, DEFAULT_SCALE_SHIFT, JpegCoreError, MCU_COEFFS, McuOperator, QuantTables,
};

use crate::config::{FIELD_MODULUS, MIN_TRACE_HEIGHT, Val};

/// Convert `zkd_bayer::Cfa` into `zkd_dng_core::CfaPhase`.
pub const fn cfa_to_phase(cfa: Cfa) -> CfaPhase {
    match cfa {
        Cfa::Rggb => CfaPhase::Rggb,
        Cfa::Grbg => CfaPhase::Grbg,
        Cfa::Gbrg => CfaPhase::Gbrg,
        Cfa::Bggr => CfaPhase::Bggr,
    }
}

/// Canonical daylight DNG descriptor matching `zkd-dng-core` defaults and the Jolt baseline
/// (`kernel_shift = 10`, daylight WB, D65 color matrix, +0.35 EV, 5-point monotone S-curve).
pub fn default_daylight_descriptor(
    cfa: CfaPhase,
    bits: u8,
    black: [u16; 4],
    white: u16,
    crop: Option<CropRect>,
    redactions: Vec<RedactionBox>,
) -> DevDescriptor {
    let mut wb_gains = [256u32; 4];
    for (pos, slot) in wb_gains.iter_mut().enumerate() {
        *slot = match cfa.site_at_pos(pos) {
            SiteKind::R => 525,
            SiteKind::Gr | SiteKind::Gb => 256,
            SiteKind::B => 397,
        };
    }
    let color_matrix = [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]];
    DevDescriptor {
        cfa,
        bits,
        black,
        white,
        wb_gains,
        wb_shift: 8,
        color_matrix,
        matrix_shift: 10,
        kernel_shift: DEFAULT_KERNEL_SHIFT,
        crop,
        redactions,
        tone: ToneParams {
            exposure_ev_hundredths: 35,
            curve: vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 1_500, y: 1_250 },
                TonePoint { x: 5_000, y: 5_000 },
                TonePoint { x: 8_500, y: 8_850 },
                TonePoint {
                    x: TONE_POINT_MAX,
                    y: TONE_POINT_MAX,
                },
            ],
        },
        output_bits: OUTPUT_BITS,
    }
}

/// Resolve an optional crop rectangle against an input Bayer frame of size `(width, height)`.
pub fn resolve_crop(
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

/// Trim a full-frame Bayer sensor size `(width, height)` to the largest MCU-aligned
/// `(16x16)` crop anchored at `(0, 0)` when either dimension is not a multiple of 16.
///
/// Matches the Hop 1 full-frame convention (`4000x3000 -> 4000x2992`, `6000x5000 -> 6000x4992`).
pub const fn mcu_aligned_full_crop(width: usize, height: usize) -> Option<CropRect> {
    let w16 = (width / 16) * 16;
    let h16 = (height / 16) * 16;
    if w16 != width || h16 != height {
        Some(CropRect {
            x: 0,
            y: 0,
            width: w16,
            height: h16,
        })
    } else {
        None
    }
}

/// Default headline Hop 1 redaction boxes for full-frame `12 MP` (`4000x3000`) and
/// `30 MP` (`6000x5000`) sensors (neutral-gray `[128, 128, 128]` fill).
pub fn headline_hop1_redactions(frame_width: usize, frame_height: usize) -> Vec<RedactionBox> {
    match (frame_width, frame_height) {
        (4000, 3000) => vec![RedactionBox {
            x: 1360,
            y: 1024,
            width: 1264,
            height: 944,
            fill: [128; 3],
        }],
        (6000, 5000) => vec![RedactionBox {
            x: 2048,
            y: 1712,
            width: 1904,
            height: 1584,
            fill: [128; 3],
        }],
        _ => Vec::new(),
    }
}

/// Return the fill value of the last matching redaction box covering `(ox, oy)`, if any.
#[inline]
pub fn redaction_fill_at(boxes: &[RedactionBox], ox: usize, oy: usize) -> Option<[u8; 3]> {
    let mut fill = None;
    for r in boxes {
        if r.contains(ox, oy) {
            fill = Some(r.fill);
        }
    }
    fill
}

/// Pack one RGB pixel `(r, g, b)` into a single 24-bit integer `r + 256*g + 65536*b`.
#[inline]
pub const fn pack_rgb_pixel(r: u8, g: u8, b: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
}

/// Trace height for `OutputHashAir` given `num_pixels = out_w * out_h`.
pub fn output_hash_height(num_pixels: usize) -> usize {
    num_pixels
        .div_ceil(8)
        .max(MIN_TRACE_HEIGHT)
        .next_power_of_two()
}

/// Compute the canonical width-16 BabyBear Poseidon2 overwrite-sponge digest of a sequence of
/// field elements, zero-padded to `8 * output_hash_height(elems.len())` lanes.
pub fn hash_field_elements(elems: &[Val]) -> [Val; 8] {
    let num_blocks = output_hash_height(elems.len());
    let perm = default_babybear_poseidon2_16();
    let mut state = [Val::ZERO; 16];

    for block in 0..num_blocks {
        for (lane, slot) in state.iter_mut().enumerate().take(8) {
            let idx = block * 8 + lane;
            *slot = if idx < elems.len() {
                elems[idx]
            } else {
                Val::ZERO
            };
        }
        perm.permute_mut(&mut state);
    }

    let mut digest = [Val::ZERO; 8];
    digest.copy_from_slice(&state[..8]);
    digest
}

/// Compute the canonical width-16 BabyBear Poseidon2 overwrite-sponge digest of interleaved RGB
/// bytes (`3 * num_pixels` bytes), zero-padded to `8 * output_hash_height(num_pixels)` lanes.
pub fn hash_rgb_output(rgb: &[u8]) -> [Val; 8] {
    assert_eq!(rgb.len() % 3, 0, "RGB buffer length must be a multiple of 3");
    let num_pixels = rgb.len() / 3;
    let elems: Vec<Val> = (0..num_pixels)
        .map(|pix| {
            let base = pix * 3;
            Val::from_u32(pack_rgb_pixel(rgb[base], rgb[base + 1], rgb[base + 2]))
        })
        .collect();
    hash_field_elements(&elems)
}

/// Default uplink JPEG quality matching the Hop 1 uplink DCT specification (`Q75`).
pub const DEFAULT_UPLINK_QUALITY: u8 = 75;

/// Per-frequency public quantization bounds and constants for one block kind (`Y`, `Cb`, or `Cr`).
#[derive(Debug, Clone)]
pub struct BlockQuantParams {
    /// Symmetry-reduced `64 x 16 x 3` integer operator entries from `McuOperator`.
    pub sym: [[[i32; 3]; 16]; 64],
    /// Quantization step `Q_f in 1..=255`.
    pub q_vals: [u16; 64],
    /// Scaled divisor `D_f = 2^scale_shift * Q_f`.
    pub denoms: [i64; 64],
    /// Minimum possible quantized coefficient `min_q_f` over all valid RGB inputs.
    pub min_q: [i64; 64],
    /// Tight inclusive span `span_q_f = max_q_f - min_q_f` (`0 <= q_shifted <= span_q_f`).
    pub span_q: [u32; 64],
    /// Shifted rounding + level-shift offset `S'_f = S_f - D_f * min_q_f`.
    pub s_shifted: [i128; 64],
}

impl BlockQuantParams {
    /// Build exact quantization parameters for representative MCU block `blk_rep` (`0` = Y, `4` = Cb, `5` = Cr).
    pub fn from_operator(op: &McuOperator, qtables: &QuantTables, blk_rep: usize) -> Self {
        let mut sym = [[[0i32; 3]; 16]; 64];
        let mut q_vals = [0u16; 64];
        let mut denoms = [0i64; 64];
        let mut min_q = [0i64; 64];
        let mut span_q = [0u32; 64];
        let mut s_shifted = [0i128; 64];

        let qtab = qtables.for_block(blk_rep);
        let scale = op.scale() as i64;

        for f in 0..64 {
            let row = blk_rep * 64 + f;
            for rr in 0..4 {
                for cc in 0..4 {
                    let slot = rr * 4 + cc;
                    let (py, px) = if blk_rep < 4 {
                        (rr, cc)
                    } else {
                        (2 * rr, 2 * cc)
                    };
                    for (ch, slot) in sym[f][slot].iter_mut().enumerate() {
                        *slot = op.entry(row, (py * 16 + px) * 3 + ch);
                    }
                }
            }

            let qv = qtab[f];
            let denom = scale * i64::from(qv);
            let s_f = op.offset(blk_rep, f, qv);
            let (lo_f, hi_f) = op.row_bounds(row);
            let q_lo = (lo_f + s_f).div_euclid(denom);
            let q_hi = (hi_f + s_f).div_euclid(denom);
            let span = u32::try_from(q_hi - q_lo).expect("non-negative q span");
            assert!(
                span < (1 << 14),
                "q span {span} at block {blk_rep} freq {f} exceeds 14-bit range table"
            );
            // Guarantee zero wrap-around in BabyBear (p = 2,013,265,921).
            let modulus = i128::from(FIELD_MODULUS);
            let max_rhs = i128::from(denom) * i128::from(span) + i128::from(denom - 1);
            let max_lhs = i128::from(hi_f) + i128::from(s_f) - i128::from(denom) * i128::from(q_lo);
            assert!(
                max_rhs < modulus && (0..modulus).contains(&max_lhs),
                "DCT shifted quantization arithmetic must fit strictly below field modulus"
            );

            q_vals[f] = qv;
            denoms[f] = denom;
            min_q[f] = q_lo;
            span_q[f] = span;
            s_shifted[f] = i128::from(s_f) - i128::from(denom) * i128::from(q_lo);
        }

        Self {
            sym,
            q_vals,
            denoms,
            min_q,
            span_q,
            s_shifted,
        }
    }
}

/// Compiled public specification for the uplink DCT stage of Hop 1.
#[derive(Debug, Clone)]
pub struct DctPublicSpec {
    pub width: usize,
    pub height: usize,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    pub scale_shift: u32,
    pub quality: u8,
    pub qtables: QuantTables,
    pub operator: McuOperator,
    pub luma: BlockQuantParams,
    pub cb: BlockQuantParams,
    pub cr: BlockQuantParams,
}

impl DctPublicSpec {
    /// Compile and validate the uplink DCT specification for an MCU-aligned image `(width, height)`.
    pub fn compile(
        width: usize,
        height: usize,
        quality: u8,
        scale_shift: u32,
    ) -> Result<Self, JpegCoreError> {
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;
        assert_eq!(
            scale_shift, DEFAULT_SCALE_SHIFT,
            "DctLumaAir / DctChromaAir expect scale_shift = {DEFAULT_SCALE_SHIFT} (K = 2^16)"
        );
        let qtables = QuantTables::from_quality(quality)?;
        let operator = McuOperator::new(scale_shift)?;
        let luma = BlockQuantParams::from_operator(&operator, &qtables, 0);
        let cb = BlockQuantParams::from_operator(&operator, &qtables, 4);
        let cr = BlockQuantParams::from_operator(&operator, &qtables, 5);
        Ok(Self {
            width,
            height,
            mcu_cols,
            mcu_rows,
            scale_shift,
            quality,
            qtables,
            operator,
            luma,
            cb,
            cr,
        })
    }

    /// Total number of `16x16` MCUs.
    pub const fn num_mcu(&self) -> usize {
        self.mcu_cols * self.mcu_rows
    }

    /// Total number of quantized DCT coefficients (`384 * num_mcu`).
    pub const fn num_coeffs(&self) -> usize {
        self.num_mcu() * MCU_COEFFS
    }

    /// Convert quantized `i16` coefficient blocks into shifted non-negative BabyBear elements
    /// matching `DctLumaAir` / `DctChromaAir`'s `q_shifted` emission order (`mcu * 384 + blk * 64 + f`).
    pub fn coeffs_to_shifted_vals(&self, blocks: &[[i16; 64]]) -> Vec<Val> {
        let num_mcu = self.num_mcu();
        assert_eq!(blocks.len(), num_mcu * 6);
        let mut out = Vec::with_capacity(self.num_coeffs());
        for mcu in 0..num_mcu {
            for blk in 0..6 {
                let min_q = match blk {
                    0..=3 => &self.luma.min_q,
                    4 => &self.cb.min_q,
                    5 => &self.cr.min_q,
                    _ => unreachable!(),
                };
                let b = &blocks[mcu * 6 + blk];
                for f in 0..64 {
                    let shifted = i64::from(b[f]) - min_q[f];
                    out.push(Val::from_u64(u64::try_from(shifted).expect("shifted >= 0")));
                }
            }
        }
        out
    }

    /// Hash quantized `i16` coefficient blocks using the same Poseidon2-16 sponge as `OutputHashAir`.
    pub fn hash_dct_output(&self, blocks: &[[i16; 64]]) -> [Val; 8] {
        let vals = self.coeffs_to_shifted_vals(blocks);
        hash_field_elements(&vals)
    }
}

/// Format an 8-element BabyBear digest as a lowercase hex string (little-endian `u32` words).
pub fn digest_to_hex(digest: &[Val; 8]) -> String {
    let mut out = String::with_capacity(64);
    for v in digest {
        for byte in v.as_canonical_u32().to_le_bytes() {
            out.push_str(&format!("{byte:02x}"));
        }
    }
    out
}

/// Compiled public statement for Hop 1 RAW development.
#[derive(Debug, Clone)]
pub struct DngPublicSpec {
    pub frame_width: usize,
    pub frame_height: usize,
    pub crop: CropRect,
    pub desc: DevDescriptor,
    pub kernels: FusedKernels,
    pub table: Table,
}

impl DngPublicSpec {
    /// Compile and validate a public RAW development specification for a frame of `(w, h)`.
    pub fn compile(
        frame_width: usize,
        frame_height: usize,
        desc: DevDescriptor,
    ) -> Result<Self, DngError> {
        if frame_width < 2
            || frame_height < 2
            || (frame_width & 1) != 0
            || (frame_height & 1) != 0
        {
            return Err(DngError::InvalidDimensions {
                width: frame_width,
                height: frame_height,
            });
        }
        let kernels = compile(&desc)?;
        let table = Table::build(&desc, &kernels)?;
        let crop = resolve_crop(desc.crop, frame_width, frame_height)?;

        // Arithmetic soundness checks in BabyBear (p = 2^31 - 2^27 + 1 = 2,013,265,921).
        assert!(
            desc.bits <= 14,
            "RangeTableAir supports up to 14-bit Bayer samples (got {})",
            desc.bits
        );
        assert!(
            kernels.shift <= 14,
            "RangeTableAir supports kernel_shift <= 14 (got {})",
            kernels.shift
        );
        let modulus = u128::from(FIELD_MODULUS);
        let max_rhs = (kernels.denom as u128) * (table.size() as u128);
        assert!(
            max_rhs < modulus,
            "D * table_size = {max_rhs} must fit strictly below field modulus {modulus}"
        );
        let num_samples = (frame_width as u128) * (frame_height as u128);
        assert!(
            num_samples < modulus,
            "frame sample count {num_samples} must fit strictly below field modulus {modulus}"
        );

        Ok(Self {
            frame_width,
            frame_height,
            crop,
            desc,
            kernels,
            table,
        })
    }

    /// Output pixel count after cropping.
    pub const fn out_pixels(&self) -> usize {
        self.crop.width * self.crop.height
    }
}
