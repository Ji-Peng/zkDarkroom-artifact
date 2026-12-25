//! Exact integer MCU operator `M_mcu in Z^{384 x 768}` and quantization-interval encoder.
//!
//! # Mathematical Specification
//!
//! One `16x16` RGB MCU is indexed as a vector `w in [0, 255]^{768}` in row-major interleaved order:
//! `w[(y * 16 + x) * 3 + ch]` for `y in 0..16`, `x in 0..16`, `ch in {0: R, 1: G, 2: B}`.
//!
//! The real operator `M_R in R^{384 x 768}` composes:
//! 1. **BT.601 full-range RGB -> YCbCr** (JFIF / ITU-T T.871):
//!    - `Y        =  0.299 * R + 0.587 * G + 0.114 * B`
//!    - `Cb - 128 = -(0.299 / 1.772) * R - (0.587 / 1.772) * G + 0.5 * B`
//!    - `Cr - 128 =  0.5 * R - (0.587 / 1.402) * G - (0.114 / 1.402) * B`
//! 2. **4:2:0 chroma box averaging**: each `8x8` chroma sample `(r, c)` is the arithmetic mean of
//!    the `2x2` pixel quad `(2r + dr, 2c + dc)` for `dr, dc in {0, 1}`.
//! 3. **Orthonormal 2D Type-II DCT** `D = C X C^T` on the six `8x8` blocks
//!    `[Y00, Y01, Y10, Y11, Cb, Cr]`, each in natural row-major frequency order `u * 8 + v`.
//!
//! For binary scale `K = 2^k` (`k in 1..=24`, default `k = 16`):
//! - `M_mcu = round(K * M_R) in Z^{384 x 768}` (round-half-away-from-zero, preserving exact
//!   even/odd cosine symmetry).
//! - Offset `S_f` combines the `-128` DCT level shift (which cancels identically in `Cb`/`Cr` and
//!   vanishes for all AC frequencies, leaving `-1024 * K` on the four Y DC rows only) and the
//!   floor-half rounding offset `K * Q_f / 2`:
//!   - Y DC (`block in 0..4, freq == 0`): `S_f = -1024 * K + (K * Q_f) / 2`
//!   - All other rows: `S_f = (K * Q_f) / 2`
//! - Quantization-interval identity (exact over `Z` in `i64`):
//!   `K * Q_f * q_f + rem_f - S_f = (M_mcu * w)_f`, with `rem_f in [0, K * Q_f)`.

use alloc::{vec, vec::Vec};
#[cfg(feature = "std")]
use core::f64::consts::PI;

use crate::types::{
    Coeffs, DEFAULT_SCALE_SHIFT, EncodedCoeffs, JpegCoreError, MAX_QUANT_VAL, MAX_SCALE_SHIFT,
    MCU_BLOCKS, MCU_COEFFS, MCU_INPUT_LEN, MIN_SCALE_SHIFT, McuBlocks, McuRemainders, QuantTables,
};

/// BT.601 full-range RGB -> Y weights.
pub(crate) const BT601_Y: [f64; 3] = [0.299, 0.587, 0.114];
/// BT.601 full-range RGB -> (Cb - 128) weights (`-Kr/1.772, -Kg/1.772, 0.5`).
pub(crate) const BT601_CB: [f64; 3] = [-0.299 / 1.772, -0.587 / 1.772, 0.5];
/// BT.601 full-range RGB -> (Cr - 128) weights (`0.5, -Kg/1.402, -Kb/1.402`).
pub(crate) const BT601_CR: [f64; 3] = [0.5, -0.587 / 1.402, -0.114 / 1.402];

/// Construct the orthonormal 8-point Type-II DCT basis matrix `C[u][r]` with exact
/// bit-for-bit symmetry `C[u][7 - r] == (-1)^u * C[u][r]`.
pub(crate) fn dct_1d_basis() -> [[f64; 8]; 8] {
    let mut c = [[0.0_f64; 8]; 8];
    #[cfg(feature = "std")]
    let inv_sqrt8 = 1.0_f64 / 8.0_f64.sqrt();
    #[cfg(not(feature = "std"))]
    let inv_sqrt8 = f64::from_bits(0x3fd6_a09e_667f_3bcc);
    for r in 0..8 {
        c[0][r] = inv_sqrt8;
    }
    // Precompute the 7 distinct positive cosines `0.5 * cos(m * pi / 16)` for `m in 1..=7`.
    #[cfg(feature = "std")]
    let cos_tab = {
        let mut t = [0.0_f64; 8];
        for m in 1..8 {
            t[m] = 0.5_f64 * ((m as f64) * PI / 16.0_f64).cos();
        }
        t
    };
    #[cfg(not(feature = "std"))]
    let cos_tab: [f64; 8] = [
        0.0_f64,
        f64::from_bits(0x3fdf_6297_cff7_5cb0),
        f64::from_bits(0x3fdd_906b_cf32_8d46),
        f64::from_bits(0x3fda_9b66_290e_a1a3),
        f64::from_bits(0x3fd6_a09e_667f_3bcd),
        f64::from_bits(0x3fd1_c73b_39ae_68c9),
        f64::from_bits(0x3fc8_7de2_a6ae_a964),
        f64::from_bits(0x3fb8_f8b8_3c69_a60d),
    ];
    for u in 1..8 {
        for r in 0..8 {
            let m = ((2 * r + 1) * u) % 32;
            c[u][r] = if m < 8 {
                cos_tab[m]
            } else if m == 8 {
                0.0_f64
            } else if m < 16 {
                -cos_tab[16 - m]
            } else if m < 24 {
                -cos_tab[m - 16]
            } else if m == 24 {
                0.0_f64
            } else {
                cos_tab[32 - m]
            };
        }
    }
    c
}

/// Bit-exact IEEE-754 round-half-away-from-zero for finite `|x| < 2^30` (matches `f64::round`).
#[inline]
fn round_f64_to_i32(x: f64) -> i32 {
    #[cfg(feature = "std")]
    {
        x.round() as i32
    }
    #[cfg(not(feature = "std"))]
    {
        let bits = x.to_bits();
        let sign = bits >> 63;
        let abs_bits = bits & 0x7fff_ffff_ffff_ffff;
        let exp = ((abs_bits >> 52) as i32) - 1023;
        if exp < -1 {
            return 0;
        }
        let mant = (1u64 << 52) | (abs_bits & 0x000f_ffff_ffff_ffff);
        let shift = (52 - exp) as u32;
        let mag = ((mant + (1u64 << (shift - 1))) >> shift) as i32;
        if sign != 0 { -mag } else { mag }
    }
}

/// Build one `64 x 192` integer block operator and its symmetry-reduced `64 x 48` table.
fn build_block_operator(
    scale_f64: f64,
    dct: &[[f64; 8]; 8],
    channel_weights: [f64; 3],
) -> (Vec<[i32; 192]>, Vec<[i32; 48]>) {
    let mut full = vec![[0i32; 192]; 64];
    let mut sym = vec![[0i32; 48]; 64];

    for u in 0..8 {
        for v in 0..8 {
            let f = u * 8 + v;
            for r in 0..8 {
                let cu = dct[u][r];
                for c in 0..8 {
                    let basis = cu * dct[v][c];
                    let base = (r * 8 + c) * 3;
                    for ch in 0..3 {
                        let val = round_f64_to_i32(scale_f64 * channel_weights[ch] * basis);
                        full[f][base + ch] = val;
                    }
                }
            }
            for r in 0..4 {
                for c in 0..4 {
                    let src = (r * 8 + c) * 3;
                    let dst = (r * 4 + c) * 3;
                    sym[f][dst] = full[f][src];
                    sym[f][dst + 1] = full[f][src + 1];
                    sym[f][dst + 2] = full[f][src + 2];
                }
            }
        }
    }

    (full, sym)
}

/// Parity-grouped `64 x 48` symmetry-reduced block table in `i16` for exact `i16 x i16 -> i32`
/// dot products.
///
/// Parity class `pc = ((u & 1) << 1) | (v & 1)` stores its 16 frequencies in natural order
/// `k = (u / 2) * 4 + (v / 2)`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(align(64))]
struct SymTableI16 {
    rows: [[[i16; 48]; 16]; 4],
}

/// Build a parity-grouped `i16` symmetry table when every entry fits in `i16` and every row's
/// worst-case 48-term dot product with inputs bounded by `max_parity_abs` fits in `i32`.
fn build_sym_table_i16(sym: &[[i32; 48]], max_parity_abs: i64) -> Option<SymTableI16> {
    let mut rows = [[[0i16; 48]; 16]; 4];
    for u in 0..8 {
        for v in 0..8 {
            let freq = u * 8 + v;
            let pc = ((u & 1) << 1) | (v & 1);
            let k = (u >> 1) * 4 + (v >> 1);
            let mut l1 = 0i64;
            for i in 0..48 {
                let val = sym[freq][i];
                let narrowed = i16::try_from(val).ok()?;
                l1 = l1.checked_add(i64::from(val).abs())?;
                rows[pc][k][i] = narrowed;
            }
            if l1.checked_mul(max_parity_abs)? > i64::from(i32::MAX) {
                return None;
            }
        }
    }
    Some(SymTableI16 { rows })
}

/// Precomputed `ceil(2^31 / q)` multipliers for exact unsigned division by `q in 1..=255`.
///
/// For `q_u = floor(u / q) <= 33_154`, `((u as u64 * RECIP_31[q] as u64) >> 31) as u32` equals
/// `u / q` identically for every `q in 1..=255`.
const RECIP_31: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut q = 1u32;
    while q <= 255 {
        table[q as usize] = (1u32 << 31).div_ceil(q);
        q += 1;
    }
    table
};

/// Quotient bias (`2^14`) added to shifted signed dividends so `u = a + Q_BIAS * q` is strictly
/// non-negative while keeping `floor(u / q)` well below the `RECIP_31` exactness bound (`33_154`).
const Q_BIAS: i32 = 1 << 14;
const Q_BIAS_SHIFT: u32 = 14;

/// Exact integer MCU forward transform operator `M_mcu = round(K * M_R) in Z^{384 x 768}`.
///
/// Internally stores the three non-redundant `64 x 192` channel submatrices (`Y`, `Cb`, `Cr`)
/// plus their exact symmetry-reduced `64 x 48` tables for fast bit-identical evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McuOperator {
    shift: u32,
    scale: u64,
    /// Shared `64 x 192` submatrix for each of the four `8x8` luma blocks (`Y00..Y11`).
    y_sub: Vec<[i32; 192]>,
    /// `64 x 192` submatrix for `Cb` (each entry applies to all 4 pixels in its `2x2` cell).
    cb_sub: Vec<[i32; 192]>,
    /// `64 x 192` submatrix for `Cr` (each entry applies to all 4 pixels in its `2x2` cell).
    cr_sub: Vec<[i32; 192]>,
    /// Top-left `4x4` symmetry-reduced tables (`64 x 48`) for bit-identical fast evaluation.
    y_sym: Vec<[i32; 48]>,
    cb_sym: Vec<[i32; 48]>,
    cr_sym: Vec<[i32; 48]>,
    /// Parity-grouped `i16` tables when exact `i16 x i16 -> i32` evaluation is provably overflow-free.
    y_sym_i16: Option<SymTableI16>,
    cb_sym_i16: Option<SymTableI16>,
    cr_sym_i16: Option<SymTableI16>,
}

impl McuOperator {
    /// Construct `McuOperator` with scale `K = 2^shift` (`shift in 1..=24`).
    pub fn new(shift: u32) -> Result<Self, JpegCoreError> {
        if !(MIN_SCALE_SHIFT..=MAX_SCALE_SHIFT).contains(&shift) {
            return Err(JpegCoreError::InvalidScaleShift { shift });
        }
        let scale = 1u64 << shift;
        let scale_f64 = scale as f64;
        let dct = dct_1d_basis();

        let (y_sub, y_sym) = build_block_operator(scale_f64, &dct, BT601_Y);
        let cb_w = [BT601_CB[0] * 0.25, BT601_CB[1] * 0.25, BT601_CB[2] * 0.25];
        let cr_w = [BT601_CR[0] * 0.25, BT601_CR[1] * 0.25, BT601_CR[2] * 0.25];
        let (cb_sub, cb_sym) = build_block_operator(scale_f64, &dct, cb_w);
        let (cr_sub, cr_sym) = build_block_operator(scale_f64, &dct, cr_w);

        // Max parity entry magnitudes: 4 * 255 = 1020 for Y, 4 * 4 * 255 = 4080 for Cb/Cr.
        let y_sym_i16 = build_sym_table_i16(&y_sym, 4 * 255);
        let cb_sym_i16 = build_sym_table_i16(&cb_sym, 16 * 255);
        let cr_sym_i16 = build_sym_table_i16(&cr_sym, 16 * 255);

        Ok(Self {
            shift,
            scale,
            y_sub,
            cb_sub,
            cr_sub,
            y_sym,
            cb_sym,
            cr_sym,
            y_sym_i16,
            cb_sym_i16,
            cr_sym_i16,
        })
    }

    /// Construct `McuOperator` with the default scale `K = 2^16`.
    pub fn default_scale() -> Self {
        Self::new(DEFAULT_SCALE_SHIFT).expect("DEFAULT_SCALE_SHIFT is valid")
    }

    /// Binary shift exponent `k`.
    #[inline]
    pub const fn scale_shift(&self) -> u32 {
        self.shift
    }

    /// Integer scale `K = 2^k`.
    #[inline]
    pub const fn scale(&self) -> u64 {
        self.scale
    }

    /// Return entry `M_mcu[row, col]` for `row in 0..384`, `col in 0..768`.
    #[inline]
    pub fn entry(&self, row: usize, col: usize) -> i32 {
        assert!(row < MCU_COEFFS && col < MCU_INPUT_LEN);
        let blk = row / 64;
        let freq = row % 64;
        let pixel = col / 3;
        let ch = col % 3;
        let py = pixel / 16;
        let px = pixel % 16;

        if blk < 4 {
            let by = blk / 2;
            let bx = blk % 2;
            if py / 8 == by && px / 8 == bx {
                let r = py % 8;
                let c = px % 8;
                self.y_sub[freq][(r * 8 + c) * 3 + ch]
            } else {
                0
            }
        } else {
            let r = py / 2;
            let c = px / 2;
            if blk == 4 {
                self.cb_sub[freq][(r * 8 + c) * 3 + ch]
            } else {
                self.cr_sub[freq][(r * 8 + c) * 3 + ch]
            }
        }
    }

    /// Materialize the full row-major `384 x 768` integer matrix `M_mcu`.
    pub fn to_dense_matrix(&self) -> Vec<i32> {
        let mut mat = vec![0i32; MCU_COEFFS * MCU_INPUT_LEN];
        for row in 0..MCU_COEFFS {
            let base = row * MCU_INPUT_LEN;
            for col in 0..MCU_INPUT_LEN {
                mat[base + col] = self.entry(row, col);
            }
        }
        mat
    }

    /// Level shift contribution for MCU block `block_idx in 0..6`, frequency `freq_idx in 0..64`:
    /// `-1024 * K` for Y DC (`block_idx < 4 && freq_idx == 0`), and `0` everywhere else.
    #[inline]
    pub const fn level_shift(&self, block_idx: usize, freq_idx: usize) -> i64 {
        if block_idx < 4 && freq_idx == 0 {
            -1024i64 * (self.scale as i64)
        } else {
            0
        }
    }

    /// Total offset `S_f = level_shift + (K * Q_f) / 2` for `(block_idx, freq_idx)` and `q_val`.
    #[inline]
    pub const fn offset(&self, block_idx: usize, freq_idx: usize, q_val: u16) -> i64 {
        let half_step = ((self.scale * (q_val as u64)) / 2) as i64;
        self.level_shift(block_idx, freq_idx) + half_step
    }

    /// Maximum absolute entry `max_{row, col} |M_mcu[row, col]|`.
    pub fn max_abs_entry(&self) -> i32 {
        self.y_sub
            .iter()
            .chain(self.cb_sub.iter())
            .chain(self.cr_sub.iter())
            .flat_map(|row| row.iter())
            .map(|&v| v.abs())
            .max()
            .unwrap_or(0)
    }

    /// Exact minimum and maximum of `(M_mcu * w)[row]` over all `w in [0, 255]^{768}`.
    pub fn row_bounds(&self, row: usize) -> (i64, i64) {
        assert!(row < MCU_COEFFS);
        let blk = row / 64;
        let freq = row % 64;
        let (sub_row, mult): (&[i32; 192], i64) = match blk {
            0..=3 => (&self.y_sub[freq], 1),
            4 => (&self.cb_sub[freq], 4),
            5 => (&self.cr_sub[freq], 4),
            _ => unreachable!(),
        };
        let mut neg_sum = 0i64;
        let mut pos_sum = 0i64;
        for &e in sub_row {
            let v = i64::from(e) * mult;
            if v < 0 {
                neg_sum += v;
            } else {
                pos_sum += v;
            }
        }
        (neg_sum * 255, pos_sum * 255)
    }

    /// Maximum `l1` norm `max_row sum_col |M_mcu[row, col]|` across all 384 rows.
    pub fn max_row_l1(&self) -> u64 {
        let mut best = 0u64;
        for row in 0..MCU_COEFFS {
            let (lo, hi) = self.row_bounds(row);
            // Since `lo = 255 * sum_{<0}` and `hi = 255 * sum_{>0}`, `l1 = (hi - lo) / 255`.
            let l1 = ((hi - lo) / 255) as u64;
            if l1 > best {
                best = l1;
            }
        }
        best
    }

    /// Exact worst-case `max_{row, w in [0, 255]^{768}} |(M_mcu * w)_row + S_row|` for `qtables`.
    pub fn max_abs_output_with_qtables(&self, qtables: &QuantTables) -> i64 {
        let mut best = 0i64;
        for row in 0..MCU_COEFFS {
            let (lo, hi) = self.row_bounds(row);
            let s = self.offset(row / 64, row % 64, qtables.for_mcu_coeff(row));
            best = best.max((lo + s).abs()).max((hi + s).abs());
        }
        best
    }

    /// Exact worst-case `max_{row, w in [0, 255]^{768}, Q in [1, 255]} |(M_mcu * w)_row + S_row|`.
    pub fn max_abs_output_worst_case(&self) -> i64 {
        let mut best = 0i64;
        for row in 0..MCU_COEFFS {
            let (lo, hi) = self.row_bounds(row);
            let s_min = self.offset(row / 64, row % 64, 1);
            let s_max = self.offset(row / 64, row % 64, MAX_QUANT_VAL);
            best = best
                .max((lo + s_min).abs())
                .max((lo + s_max).abs())
                .max((hi + s_min).abs())
                .max((hi + s_max).abs());
        }
        best
    }

    /// Reference dense matrix-vector product `M_mcu * w` in exact `i64` arithmetic.
    pub fn apply_mcu_dense(&self, w: &[u8; MCU_INPUT_LEN]) -> [i64; MCU_COEFFS] {
        let mut out = [0i64; MCU_COEFFS];
        for row in 0..MCU_COEFFS {
            let mut acc = 0i64;
            for col in 0..MCU_INPUT_LEN {
                acc += i64::from(self.entry(row, col)) * i64::from(w[col]);
            }
            out[row] = acc;
        }
        out
    }

    /// Fast symmetry-factored matrix-vector product `M_mcu * w` in exact `i64` arithmetic.
    ///
    /// Exploits block sparsity (Y quadrants), exact 2x2 chroma weight equality, and exact
    /// even/odd 2D DCT symmetry (`16x` fewer multiplications than the dense product).
    /// Bit-identical to [`Self::apply_mcu_dense`] for every input `w`.
    pub fn apply_mcu(&self, w: &[u8; MCU_INPUT_LEN]) -> [i64; MCU_COEFFS] {
        let mut out = [0i64; MCU_COEFFS];

        // Four 8x8 Y quadrants folded directly from RGB bytes into `i16` parity buffers.
        for blk in 0..4usize {
            let parity = fold_y_quadrant_parity_i16(w, blk);
            let out_base = blk * 64;
            if let Some(sym_i16) = &self.y_sym_i16 {
                apply_sym_table_i16(sym_i16, &parity, &mut out[out_base..out_base + 64]);
            } else {
                apply_sym_table_i64(&self.y_sym, &parity, &mut out[out_base..out_base + 64]);
            }
        }

        // Pre-sum 2x2 pixel quads for Cb and Cr in `i16` (max 4 * 255 = 1020) and fold parity
        // (max 4 * 1020 = 4080).
        let c_parity = fold_chroma_parity_i16(w);
        if let Some(sym_i16) = &self.cb_sym_i16 {
            apply_sym_table_i16(sym_i16, &c_parity, &mut out[256..320]);
        } else {
            apply_sym_table_i64(&self.cb_sym, &c_parity, &mut out[256..320]);
        }
        if let Some(sym_i16) = &self.cr_sym_i16 {
            apply_sym_table_i16(sym_i16, &c_parity, &mut out[320..384]);
        } else {
            apply_sym_table_i64(&self.cr_sym, &c_parity, &mut out[320..384]);
        }

        out
    }

    /// Encode a single `16x16` RGB MCU into quantized coefficients and exact remainders.
    ///
    /// For every row `f in 0..384` (block `b = f / 64`, frequency `idx = f % 64`):
    /// - `val = (M_mcu * w)_f + S_f`
    /// - `step = K * Q_f`
    /// - `q_f = floor(val / step)`
    /// - `rem_f = val - step * q_f in [0, step)`
    pub fn encode_mcu(
        &self,
        w: &[u8; MCU_INPUT_LEN],
        qtables: &QuantTables,
    ) -> Result<(McuBlocks, McuRemainders), JpegCoreError> {
        let raw = self.apply_mcu(w);

        let mut q_bad = false;
        for &q in &qtables.luma {
            q_bad |= q.wrapping_sub(1) >= MAX_QUANT_VAL;
        }
        for &q in &qtables.chroma {
            q_bad |= q.wrapping_sub(1) >= MAX_QUANT_VAL;
        }
        if q_bad {
            return self.encode_mcu_fallback(&raw, qtables);
        }

        let shift = self.shift;
        let half_shift = shift - 1;
        let lo_mask = self.scale - 1;
        let dc_shift = -1024i64 << shift;

        let mut q_blocks = [[0i16; 64]; MCU_BLOCKS];
        let mut r_blocks = [[0u64; 64]; MCU_BLOCKS];

        for blk in 0..MCU_BLOCKS {
            let qtab = qtables.for_block(blk);
            let base = blk * 64;
            let blk_dc_shift = if blk < 4 { dc_shift } else { 0 };
            for freq in 0..64 {
                let q_val = u32::from(qtab[freq]);
                let half_step = i64::from(q_val) << half_shift;
                let mut num = raw[base + freq] + half_step;
                if freq == 0 {
                    num += blk_dc_shift;
                }
                // Euclidean division by `Q * 2^shift`: split `num = (a << shift) | lo` with
                // `a = floor(num / 2^shift)` and `0 <= lo < 2^shift`, then divide `a` by `Q`.
                let a = num >> shift;
                let lo = (num as u64) & lo_mask;
                let biased = a + (i64::from(q_val) << Q_BIAS_SHIFT);
                // Fast exact reciprocal path whenever `biased` is non-negative and `q_u` lies
                // within the `RECIP_31` exactness bound (holds unconditionally for all valid MCUs).
                let (q, r_hi) = if (0..=(33_154i64 * i64::from(q_val))).contains(&biased) {
                    let u = biased as u32;
                    let q_u = ((u64::from(u) * u64::from(RECIP_31[q_val as usize])) >> 31) as u32;
                    ((q_u as i32) - Q_BIAS, u - q_u * q_val)
                } else {
                    let q64 = a.div_euclid(i64::from(q_val));
                    let r64 = a.rem_euclid(i64::from(q_val));
                    let q_i16 = i16::try_from(q64).map_err(|_| JpegCoreError::CoeffOutOfRange {
                        value: q64,
                        detail: "quantized MCU coefficient exceeds i16",
                    })?;
                    q_blocks[blk][freq] = q_i16;
                    r_blocks[blk][freq] = ((r64 as u64) << shift) | lo;
                    continue;
                };
                let q_i16 = i16::try_from(q).map_err(|_| JpegCoreError::CoeffOutOfRange {
                    value: i64::from(q),
                    detail: "quantized MCU coefficient exceeds i16",
                })?;
                q_blocks[blk][freq] = q_i16;
                r_blocks[blk][freq] = (u64::from(r_hi) << shift) | lo;
            }
        }

        Ok((q_blocks, r_blocks))
    }

    /// Reference `div_euclid`/`rem_euclid` quantization path used when `qtables` contains entries
    /// outside `1..=255`.
    fn encode_mcu_fallback(
        &self,
        raw: &[i64; MCU_COEFFS],
        qtables: &QuantTables,
    ) -> Result<(McuBlocks, McuRemainders), JpegCoreError> {
        let mut q_blocks = [[0i16; 64]; MCU_BLOCKS];
        let mut r_blocks = [[0u64; 64]; MCU_BLOCKS];

        for blk in 0..MCU_BLOCKS {
            let qtab = qtables.for_block(blk);
            let base = blk * 64;
            for freq in 0..64 {
                let q_val = qtab[freq];
                let step = (self.scale * u64::from(q_val)) as i64;
                let s = self.offset(blk, freq, q_val);
                let num = raw[base + freq] + s;
                let q = num.div_euclid(step);
                let rem = num.rem_euclid(step);
                let q_i16 = i16::try_from(q).map_err(|_| JpegCoreError::CoeffOutOfRange {
                    value: q,
                    detail: "quantized MCU coefficient exceeds i16",
                })?;
                q_blocks[blk][freq] = q_i16;
                r_blocks[blk][freq] = rem as u64;
            }
        }

        Ok((q_blocks, r_blocks))
    }

    /// Encode an interleaved RGB image (`width` and `height` multiples of 16) into quantized
    /// DCT coefficients and exact quantization-interval remainders.
    pub fn encode_coeffs_with_remainders(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        qtables: &QuantTables,
    ) -> Result<EncodedCoeffs, JpegCoreError> {
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;
        qtables.validate()?;
        let expected_bytes = width * height * 3;
        if rgb.len() != expected_bytes {
            return Err(JpegCoreError::BufferLengthMismatch {
                expected: expected_bytes,
                actual: rgb.len(),
            });
        }

        let total_blocks = mcu_cols * mcu_rows * MCU_BLOCKS;
        let mut blocks = Vec::with_capacity(total_blocks);
        let mut remainders = Vec::with_capacity(total_blocks);
        let mut mcu_buf = [0u8; MCU_INPUT_LEN];

        for mr in 0..mcu_rows {
            let y0 = mr * 16;
            for mc in 0..mcu_cols {
                let x0 = mc * 16;
                for r in 0..16 {
                    let src_start = ((y0 + r) * width + x0) * 3;
                    let dst_start = r * 16 * 3;
                    mcu_buf[dst_start..dst_start + 48]
                        .copy_from_slice(&rgb[src_start..src_start + 48]);
                }
                let (q_blks, r_blks) = self.encode_mcu(&mcu_buf, qtables)?;
                blocks.extend_from_slice(&q_blks);
                remainders.extend_from_slice(&r_blks);
            }
        }

        Ok(EncodedCoeffs {
            coeffs: Coeffs {
                width,
                height,
                mcu_cols,
                mcu_rows,
                blocks,
            },
            remainders,
        })
    }

    /// Encode an interleaved RGB image into quantized DCT coefficients only.
    pub fn encode_coeffs(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        qtables: &QuantTables,
    ) -> Result<Coeffs, JpegCoreError> {
        Ok(self
            .encode_coeffs_with_remainders(rgb, width, height, qtables)?
            .coeffs)
    }
}

/// Fold one `8x8` luma quadrant directly from `w` into four `4x4x3` even/odd `i16` symmetry
/// buffers indexed by `((u & 1) << 1) | (v & 1)`: `[ee, eo, oe, oo]`.
#[inline]
fn fold_y_quadrant_parity_i16(w: &[u8; MCU_INPUT_LEN], blk: usize) -> [[i16; 48]; 4] {
    let y0 = (blk / 2) * 8;
    let x0 = (blk % 2) * 8;
    let mut parity = [[0i16; 48]; 4];
    for r in 0..4 {
        let row_top = (y0 + r) * 16 + x0;
        let row_bot = (y0 + (7 - r)) * 16 + x0;
        for c in 0..4 {
            let c_mir = 7 - c;
            let i00 = (row_top + c) * 3;
            let i01 = (row_top + c_mir) * 3;
            let i10 = (row_bot + c) * 3;
            let i11 = (row_bot + c_mir) * 3;
            let d = (r * 4 + c) * 3;
            for ch in 0..3 {
                let a = i16::from(w[i00 + ch]);
                let b = i16::from(w[i01 + ch]);
                let e = i16::from(w[i10 + ch]);
                let f = i16::from(w[i11 + ch]);
                let top_sum = a + b;
                let top_diff = a - b;
                let bot_sum = e + f;
                let bot_diff = e - f;
                parity[0][d + ch] = top_sum + bot_sum;
                parity[1][d + ch] = top_diff + bot_diff;
                parity[2][d + ch] = top_sum - bot_sum;
                parity[3][d + ch] = top_diff - bot_diff;
            }
        }
    }
    parity
}

/// Pre-sum `2x2` pixel quads of `w` into an `8x8x3` `i16` tile and fold into four `4x4x3`
/// even/odd `i16` symmetry buffers for `Cb`/`Cr`.
#[inline]
fn fold_chroma_parity_i16(w: &[u8; MCU_INPUT_LEN]) -> [[i16; 48]; 4] {
    let mut c_tile = [0i16; 192];
    for r in 0..8 {
        let py0 = r * 2;
        let py1 = py0 + 1;
        for c in 0..8 {
            let px0 = c * 2;
            let px1 = px0 + 1;
            let p00 = (py0 * 16 + px0) * 3;
            let p01 = (py0 * 16 + px1) * 3;
            let p10 = (py1 * 16 + px0) * 3;
            let p11 = (py1 * 16 + px1) * 3;
            let d = (r * 8 + c) * 3;
            for ch in 0..3 {
                c_tile[d + ch] = i16::from(w[p00 + ch])
                    + i16::from(w[p01 + ch])
                    + i16::from(w[p10 + ch])
                    + i16::from(w[p11 + ch]);
            }
        }
    }
    let mut parity = [[0i16; 48]; 4];
    for r in 0..4 {
        let r_mir = 7 - r;
        for c in 0..4 {
            let c_mir = 7 - c;
            let i00 = (r * 8 + c) * 3;
            let i01 = (r * 8 + c_mir) * 3;
            let i10 = (r_mir * 8 + c) * 3;
            let i11 = (r_mir * 8 + c_mir) * 3;
            let d = (r * 4 + c) * 3;
            for ch in 0..3 {
                let a = c_tile[i00 + ch];
                let b = c_tile[i01 + ch];
                let e = c_tile[i10 + ch];
                let f = c_tile[i11 + ch];
                let top_sum = a + b;
                let top_diff = a - b;
                let bot_sum = e + f;
                let bot_diff = e - f;
                parity[0][d + ch] = top_sum + bot_sum;
                parity[1][d + ch] = top_diff + bot_diff;
                parity[2][d + ch] = top_sum - bot_sum;
                parity[3][d + ch] = top_diff - bot_diff;
            }
        }
    }
    parity
}

/// Apply a `64 x 48` `i32` symmetry-reduced block table to `i16` parity buffers in exact `i64`.
#[inline]
fn apply_sym_table_i64(sym: &[[i32; 48]], parity: &[[i16; 48]; 4], out: &mut [i64]) {
    for u in 0..8 {
        let u_bit = (u & 1) << 1;
        for v in 0..8 {
            let freq = u * 8 + v;
            let p = &parity[u_bit | (v & 1)];
            let row = &sym[freq];
            let mut acc = 0i64;
            for i in 0..48 {
                acc += i64::from(row[i]) * i64::from(p[i]);
            }
            out[freq] = acc;
        }
    }
}

/// Scalar `i16 x i16 -> i32` parity-grouped symmetry table evaluation.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn apply_sym_table_i16_scalar(sym: &SymTableI16, parity: &[[i16; 48]; 4], out: &mut [i64]) {
    for pc in 0..4 {
        let p = &parity[pc];
        let u_odd = pc >> 1;
        let v_odd = pc & 1;
        let class_rows = &sym.rows[pc];
        for g in 0..4 {
            let row_base = (2 * g + u_odd) * 8 + v_odd;
            for j in 0..4 {
                let row = &class_rows[g * 4 + j];
                let mut acc = 0i32;
                for i in 0..48 {
                    acc += i32::from(row[i]) * i32::from(p[i]);
                }
                out[row_base + 2 * j] = i64::from(acc);
            }
        }
    }
}

/// AVX2 `i16 x i16 -> i32` parity-grouped symmetry table evaluation (`3 vpmaddwd` per frequency,
/// 4 frequencies reduced together into one `xmm`).
#[cfg(all(target_arch = "x86_64", any(feature = "std", target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn apply_sym_table_i16_avx2(sym: &SymTableI16, parity: &[[i16; 48]; 4], out: &mut [i64]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(out.len(), 64);
    for pc in 0..4 {
        let p = parity[pc].as_ptr();
        let p0 = _mm256_loadu_si256(p as *const __m256i);
        let p1 = _mm256_loadu_si256(p.add(16) as *const __m256i);
        let p2 = _mm256_loadu_si256(p.add(32) as *const __m256i);
        let u_odd = pc >> 1;
        let v_odd = pc & 1;
        let class_rows = &sym.rows[pc];
        for g in 0..4 {
            let mut s = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                let r = class_rows[g * 4 + j].as_ptr();
                let m0 = _mm256_madd_epi16(p0, _mm256_loadu_si256(r as *const __m256i));
                let m1 = _mm256_madd_epi16(p1, _mm256_loadu_si256(r.add(16) as *const __m256i));
                let m2 = _mm256_madd_epi16(p2, _mm256_loadu_si256(r.add(32) as *const __m256i));
                s[j] = _mm256_add_epi32(_mm256_add_epi32(m0, m1), m2);
            }
            let h01 = _mm256_hadd_epi32(s[0], s[1]);
            let h23 = _mm256_hadd_epi32(s[2], s[3]);
            let h = _mm256_hadd_epi32(h01, h23);
            let res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
            let mut vals = [0i32; 4];
            _mm_storeu_si128(vals.as_mut_ptr() as *mut __m128i, res);
            let row_base = (2 * g + u_odd) * 8 + v_odd;
            out[row_base] = i64::from(vals[0]);
            out[row_base + 2] = i64::from(vals[1]);
            out[row_base + 4] = i64::from(vals[2]);
            out[row_base + 6] = i64::from(vals[3]);
        }
    }
}

/// AVX-512BW/VL `i16 x i16 -> i32` parity-grouped symmetry table evaluation (`1 zmm + 1 ymm`
/// `vpmaddwd` per frequency, 4 frequencies reduced together into one `xmm`).
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", not(target_feature = "avx512f"))),
    any(
        feature = "std",
        all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl"
        )
    )
))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn apply_sym_table_i16_avx512(sym: &SymTableI16, parity: &[[i16; 48]; 4], out: &mut [i64]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(out.len(), 64);
    for pc in 0..4 {
        let p = parity[pc].as_ptr();
        let p0 = _mm512_loadu_si512(p as *const __m512i);
        let p1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
        let u_odd = pc >> 1;
        let v_odd = pc & 1;
        let class_rows = &sym.rows[pc];
        for g in 0..4 {
            let mut s = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                let r = class_rows[g * 4 + j].as_ptr();
                let a = _mm512_madd_epi16(p0, _mm512_loadu_si512(r as *const __m512i));
                let b = _mm256_madd_epi16(p1, _mm256_loadu_si256(r.add(32) as *const __m256i));
                let folded =
                    _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64::<1>(a));
                s[j] = _mm256_add_epi32(folded, b);
            }
            let h01 = _mm256_hadd_epi32(s[0], s[1]);
            let h23 = _mm256_hadd_epi32(s[2], s[3]);
            let h = _mm256_hadd_epi32(h01, h23);
            let res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
            let mut vals = [0i32; 4];
            _mm_storeu_si128(vals.as_mut_ptr() as *mut __m128i, res);
            let row_base = (2 * g + u_odd) * 8 + v_odd;
            out[row_base] = i64::from(vals[0]);
            out[row_base + 2] = i64::from(vals[1]);
            out[row_base + 4] = i64::from(vals[2]);
            out[row_base + 6] = i64::from(vals[3]);
        }
    }
}

/// AArch64 NEON `i16 x i16 -> i32` parity-grouped symmetry table evaluation (`12 smlal/smlal2`
/// per frequency, 4 frequencies reduced together via pairwise `vpaddq_s32`).
#[cfg(target_arch = "aarch64")]
unsafe fn apply_sym_table_i16_neon(sym: &SymTableI16, parity: &[[i16; 48]; 4], out: &mut [i64]) {
    use core::arch::aarch64::*;
    debug_assert_eq!(out.len(), 64);
    for pc in 0..4 {
        let p = parity[pc].as_ptr();
        let p0 = vld1q_s16(p);
        let p1 = vld1q_s16(p.add(8));
        let p2 = vld1q_s16(p.add(16));
        let p3 = vld1q_s16(p.add(24));
        let p4 = vld1q_s16(p.add(32));
        let p5 = vld1q_s16(p.add(40));
        let u_odd = pc >> 1;
        let v_odd = pc & 1;
        let class_rows = &sym.rows[pc];
        for g in 0..4 {
            let mut s = [vdupq_n_s32(0); 4];
            for j in 0..4 {
                let r = class_rows[g * 4 + j].as_ptr();
                let w0 = vld1q_s16(r);
                let mut lo = vmull_s16(vget_low_s16(p0), vget_low_s16(w0));
                let mut hi = vmull_high_s16(p0, w0);
                let w1 = vld1q_s16(r.add(8));
                lo = vmlal_s16(lo, vget_low_s16(p1), vget_low_s16(w1));
                hi = vmlal_high_s16(hi, p1, w1);
                let w2 = vld1q_s16(r.add(16));
                lo = vmlal_s16(lo, vget_low_s16(p2), vget_low_s16(w2));
                hi = vmlal_high_s16(hi, p2, w2);
                let w3 = vld1q_s16(r.add(24));
                lo = vmlal_s16(lo, vget_low_s16(p3), vget_low_s16(w3));
                hi = vmlal_high_s16(hi, p3, w3);
                let w4 = vld1q_s16(r.add(32));
                lo = vmlal_s16(lo, vget_low_s16(p4), vget_low_s16(w4));
                hi = vmlal_high_s16(hi, p4, w4);
                let w5 = vld1q_s16(r.add(40));
                lo = vmlal_s16(lo, vget_low_s16(p5), vget_low_s16(w5));
                hi = vmlal_high_s16(hi, p5, w5);
                s[j] = vaddq_s32(lo, hi);
            }
            let t01 = vpaddq_s32(s[0], s[1]);
            let t23 = vpaddq_s32(s[2], s[3]);
            let res = vpaddq_s32(t01, t23);
            let mut vals = [0i32; 4];
            vst1q_s32(vals.as_mut_ptr(), res);
            let row_base = (2 * g + u_odd) * 8 + v_odd;
            out[row_base] = i64::from(vals[0]);
            out[row_base + 2] = i64::from(vals[1]);
            out[row_base + 4] = i64::from(vals[2]);
            out[row_base + 6] = i64::from(vals[3]);
        }
    }
}

/// Dispatch parity-grouped `i16 x i16 -> i32` evaluation to the best available ISA kernel.
#[inline]
fn apply_sym_table_i16(sym: &SymTableI16, parity: &[[i16; 48]; 4], out: &mut [i64]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all AArch64 targets.
        unsafe { apply_sym_table_i16_neon(sym, parity, out) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(all(
                feature = "std",
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
            {
                // SAFETY: AVX-512F/BW/VL verified by runtime CPU feature detection.
                unsafe { apply_sym_table_i16_avx512(sym, parity, out) };
                return;
            }
            #[cfg(all(
                not(feature = "std"),
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ))]
            {
                // SAFETY: AVX-512F/BW/VL enabled at compile time.
                unsafe { apply_sym_table_i16_avx512(sym, parity, out) };
                return;
            }
            #[cfg(feature = "std")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified by runtime CPU feature detection.
                unsafe { apply_sym_table_i16_avx2(sym, parity, out) };
                return;
            }
            #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
            {
                // SAFETY: AVX2 enabled at compile time.
                unsafe { apply_sym_table_i16_avx2(sym, parity, out) };
                return;
            }
        }
        apply_sym_table_i16_scalar(sym, parity, out);
    }
}

/// Encode an interleaved RGB image (`width` and `height` multiples of 16) using the default
/// scale `K = 2^16`.
pub fn encode_coeffs(
    rgb: &[u8],
    width: usize,
    height: usize,
    qtables: &QuantTables,
) -> Result<Coeffs, JpegCoreError> {
    McuOperator::default_scale().encode_coeffs(rgb, width, height, qtables)
}

/// Encode an interleaved RGB image using the default scale `K = 2^16`, returning both quantized
/// coefficients and exact remainders in `[0, K * Q_f)`.
pub fn encode_coeffs_with_remainders(
    rgb: &[u8],
    width: usize,
    height: usize,
    qtables: &QuantTables,
) -> Result<EncodedCoeffs, JpegCoreError> {
    McuOperator::default_scale().encode_coeffs_with_remainders(rgb, width, height, qtables)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_mcus() -> Vec<[u8; MCU_INPUT_LEN]> {
        let mut cases = Vec::new();
        // Zero and maximum-magnitude inputs.
        cases.push([0u8; MCU_INPUT_LEN]);
        cases.push([255u8; MCU_INPUT_LEN]);
        // Alternating pixel checkerboard (worst-case odd parity magnitudes).
        let mut checker = [0u8; MCU_INPUT_LEN];
        for y in 0..16 {
            for x in 0..16 {
                let v = if (x ^ y) & 1 == 0 { 255u8 } else { 0u8 };
                let p = (y * 16 + x) * 3;
                checker[p] = v;
                checker[p + 1] = 255 - v;
                checker[p + 2] = v;
            }
        }
        cases.push(checker);
        // Quadrant-mirrored extremes (max odd/odd and even/odd differences).
        let mut quad = [0u8; MCU_INPUT_LEN];
        for y in 0..16 {
            for x in 0..16 {
                let v = if (y % 8 < 4) ^ (x % 8 < 4) { 255u8 } else { 0u8 };
                let p = (y * 16 + x) * 3;
                quad[p] = v;
                quad[p + 1] = v;
                quad[p + 2] = 255 - v;
            }
        }
        cases.push(quad);
        // Deterministic pseudo-random MCUs.
        let mut state = 0x517c_c1b7_2722_0a95u64;
        for _ in 0..32 {
            let mut mcu = [0u8; MCU_INPUT_LEN];
            for b in &mut mcu {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *b = (state >> 24) as u8;
            }
            cases.push(mcu);
        }
        cases
    }

    #[test]
    fn simd_apply_sym_table_matches_scalar_and_dense() {
        let mcus = test_mcus();
        for shift in [1u32, 2, 8, 16, 17, 18, 24] {
            let op = McuOperator::new(shift).unwrap();
            if shift <= 17 {
                assert!(op.y_sym_i16.is_some());
                assert!(op.cb_sym_i16.is_some());
                assert!(op.cr_sym_i16.is_some());
            }
            for mcu in &mcus {
                let dense = op.apply_mcu_dense(mcu);
                let fast = op.apply_mcu(mcu);
                assert_eq!(fast, dense, "apply_mcu mismatch at shift={shift}");

                if let Some(y_i16) = &op.y_sym_i16 {
                    let parity = fold_y_quadrant_parity_i16(mcu, 0);
                    let mut scalar_out = [0i64; 64];
                    apply_sym_table_i16_scalar(y_i16, &parity, &mut scalar_out);
                    assert_eq!(&scalar_out[..], &dense[..64], "scalar i16 Y mismatch at shift={shift}");

                    #[cfg(all(target_arch = "x86_64", feature = "std"))]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut avx2_out = [0i64; 64];
                        // SAFETY: AVX2 checked above.
                        unsafe { apply_sym_table_i16_avx2(y_i16, &parity, &mut avx2_out) };
                        assert_eq!(avx2_out, scalar_out, "AVX2 Y mismatch at shift={shift}");
                    }
                    #[cfg(all(
                        target_arch = "x86_64",
                        feature = "std",
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512vl")
                    {
                        let mut avx512_out = [0i64; 64];
                        // SAFETY: AVX-512F/BW/VL checked above.
                        unsafe { apply_sym_table_i16_avx512(y_i16, &parity, &mut avx512_out) };
                        assert_eq!(avx512_out, scalar_out, "AVX-512 Y mismatch at shift={shift}");
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        let mut neon_out = [0i64; 64];
                        // SAFETY: NEON is baseline on AArch64.
                        unsafe { apply_sym_table_i16_neon(y_i16, &parity, &mut neon_out) };
                        assert_eq!(neon_out, scalar_out, "NEON Y mismatch at shift={shift}");
                    }
                }
                if let Some(cb_i16) = &op.cb_sym_i16 {
                    let c_parity = fold_chroma_parity_i16(mcu);
                    let mut scalar_out = [0i64; 64];
                    apply_sym_table_i16_scalar(cb_i16, &c_parity, &mut scalar_out);
                    assert_eq!(&scalar_out[..], &dense[256..320], "scalar i16 Cb mismatch at shift={shift}");

                    #[cfg(all(target_arch = "x86_64", feature = "std"))]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut avx2_out = [0i64; 64];
                        // SAFETY: AVX2 checked above.
                        unsafe { apply_sym_table_i16_avx2(cb_i16, &c_parity, &mut avx2_out) };
                        assert_eq!(avx2_out, scalar_out, "AVX2 Cb mismatch at shift={shift}");
                    }
                    #[cfg(all(
                        target_arch = "x86_64",
                        feature = "std",
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512vl")
                    {
                        let mut avx512_out = [0i64; 64];
                        // SAFETY: AVX-512F/BW/VL checked above.
                        unsafe { apply_sym_table_i16_avx512(cb_i16, &c_parity, &mut avx512_out) };
                        assert_eq!(avx512_out, scalar_out, "AVX-512 Cb mismatch at shift={shift}");
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        let mut neon_out = [0i64; 64];
                        // SAFETY: NEON is baseline on AArch64.
                        unsafe { apply_sym_table_i16_neon(cb_i16, &c_parity, &mut neon_out) };
                        assert_eq!(neon_out, scalar_out, "NEON Cb mismatch at shift={shift}");
                    }
                }
            }
        }
    }

    #[test]
    fn recip_encode_mcu_matches_euclidean_reference_all_q_and_shifts() {
        // Verify RECIP_31 exactness at boundary dividends for every q in 1..=255.
        for q in 1u32..=255 {
            let m = RECIP_31[q as usize];
            for q_u in [0u32, 1, 2, 16_383, 16_384, 16_385, 33_153, 33_154] {
                for r in [0u32, 1.min(q - 1), q / 2, q - 1] {
                    let u = q_u * q + r;
                    let got_q = ((u64::from(u) * u64::from(m)) >> 31) as u32;
                    assert_eq!(got_q, q_u, "RECIP_31 mismatch for q={q} q_u={q_u} r={r}");
                }
            }
        }

        // Pack all 255 valid quantization values into four QuantTables.
        let mut qtable_sets = Vec::new();
        for base in [1u16, 65, 129, 193] {
            let mut tab = [1u16; 64];
            for i in 0..64 {
                tab[i] = (base + i as u16).min(MAX_QUANT_VAL);
            }
            qtable_sets.push(QuantTables::new(tab, tab).unwrap());
        }
        qtable_sets.push(QuantTables::from_quality(75).unwrap());
        qtable_sets.push(QuantTables::from_quality(100).unwrap());
        qtable_sets.push(QuantTables::from_quality(1).unwrap());

        let mcus = test_mcus();
        for shift in MIN_SCALE_SHIFT..=MAX_SCALE_SHIFT {
            let op = McuOperator::new(shift).unwrap();
            // Verify every row's exact worst-case bounds fall inside the reciprocal fast path.
            for row in 0..MCU_COEFFS {
                let (lo, hi) = op.row_bounds(row);
                for q_val in [1u16, 2, 127, 254, 255] {
                    let s = op.offset(row / 64, row % 64, q_val);
                    for num in [lo + s, hi + s] {
                        let a = num >> shift;
                        let biased = a + (i64::from(q_val) << Q_BIAS_SHIFT);
                        assert!(
                            (0..=(33_154i64 * i64::from(q_val))).contains(&biased),
                            "shift={shift} row={row} q={q_val} biased={biased} outside fast path"
                        );
                    }
                }
            }
            if matches!(shift, 1 | 2 | 4 | 8 | 16 | 17 | 18 | 24) {
                for qt in &qtable_sets {
                    for mcu in &mcus[..8] {
                        let raw = op.apply_mcu_dense(mcu);
                        let expected = op.encode_mcu_fallback(&raw, qt).unwrap();
                        let got = op.encode_mcu(mcu, qt).unwrap();
                        assert_eq!(got, expected, "encode_mcu mismatch at shift={shift}");
                    }
                }
            }
        }
    }
}
