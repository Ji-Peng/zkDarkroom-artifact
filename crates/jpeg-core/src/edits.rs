//! Exact integer coefficient-domain edits on 4:2:0 quantized DCT [`Coeffs`].
//!
//! Every edit is defined directly on quantized DCT coefficients so that an arithmetic
//! proof system can certify the edit without inverse DCT, chroma upsampling, color
//! conversion, or pixel clamping:
//!
//! 1. **MCU-aligned crop** ([`crop_mcu`]): selects a sub-rectangle of `16x16` MCUs.
//!    Pure coordinate selection; no remainder.
//! 2. **MCU-aligned redaction** ([`redact_mcu`]): replaces all 6 blocks (`384` coefficients)
//!    of every covered MCU with zero. Because baseline JPEG applies a `+128` level shift
//!    after IDCT and YCbCr `(128, 128, 128)` maps to RGB `(128, 128, 128)`, an all-zero MCU
//!    represents solid neutral-gray fill `128`. No remainder.
//! 3. **Pixelation** ([`pixelate_mcu`], [`pixelate_blocks`]): zeroes AC coefficients `1..64`
//!    of selected blocks while keeping DC (`0`) unchanged. No remainder.
//! 4. **Requantization `Q -> Q'`** ([`requantize`]):
//!    `Q'_f * c'_f + rem_f - S'_f = Q_f * c_f`, with `S'_f = floor(Q'_f / 2)` and
//!    `rem_f in [0, Q'_f)`.
//! 5. **`2x` downscale on `2x2` MCU groups** ([`DownscaleOperator`], [`downscale_2x`]):
//!    each output `8x8` block combines four dequantized input `8x8` blocks through the
//!    integer DCT-domain box filter `R_int = round(K * R) in Z^{64 x 256}`:
//!    `K * Q'_f * c'_f + rem_f - S'_f = (R_int * (Q * c))_f`, with `S'_f = (K * Q'_f) / 2`
//!    and `rem_f in [0, K * Q'_f)`.

#[cfg(feature = "std")]
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "std")]
use crate::operator::dct_1d_basis;
#[cfg(feature = "std")]
use crate::types::{DEFAULT_SCALE_SHIFT, MAX_SCALE_SHIFT, MIN_SCALE_SHIFT};
use crate::types::{Coeffs, EncodedCoeffs, JpegCoreError, MCU_BLOCKS, McuRect, QuantTables};

/// Crop `src` to an MCU-aligned sub-rectangle `rect`.
///
/// Exact integer map: for every output MCU `(mr, mc)` in `[0, rect.mcu_h) x [0, rect.mcu_w)`,
/// block `b in 0..6`, frequency `f in 0..64`:
/// `out[mr, mc, b, f] = src[rect.mcu_y + mr, rect.mcu_x + mc, b, f]`.
pub fn crop_mcu(src: &Coeffs, rect: McuRect) -> Result<Coeffs, JpegCoreError> {
    src.validate()?;
    rect.validate(src.mcu_cols, src.mcu_rows)?;

    let out_w = rect.mcu_w * 16;
    let out_h = rect.mcu_h * 16;
    let mut blocks = Vec::with_capacity(rect.mcu_w * rect.mcu_h * MCU_BLOCKS);
    for mr in 0..rect.mcu_h {
        let src_mr = rect.mcu_y + mr;
        for mc in 0..rect.mcu_w {
            let src_mc = rect.mcu_x + mc;
            blocks.extend_from_slice(src.mcu(src_mr, src_mc));
        }
    }

    Ok(Coeffs {
        width: out_w,
        height: out_h,
        mcu_cols: rect.mcu_w,
        mcu_rows: rect.mcu_h,
        blocks,
    })
}

/// Redact all MCUs covered by any rectangle in `boxes` by setting all 6 blocks (`384`
/// coefficients) of each covered MCU to `0` (neutral-gray fill `128`).
pub fn redact_mcu(src: &Coeffs, boxes: &[McuRect]) -> Result<Coeffs, JpegCoreError> {
    src.validate()?;
    for rect in boxes {
        rect.validate(src.mcu_cols, src.mcu_rows)?;
    }

    let mut out = src.clone();
    for rect in boxes {
        for mr in rect.mcu_y..(rect.mcu_y + rect.mcu_h) {
            for mc in rect.mcu_x..(rect.mcu_x + rect.mcu_w) {
                for blk in out.mcu_mut(mr, mc) {
                    blk.fill(0);
                }
            }
        }
    }
    Ok(out)
}

/// Pixelate all MCUs covered by any rectangle in `boxes` by zeroing AC coefficients
/// (`1..64`) of all 6 blocks while retaining each block's DC coefficient (`0`).
pub fn pixelate_mcu(src: &Coeffs, boxes: &[McuRect]) -> Result<Coeffs, JpegCoreError> {
    src.validate()?;
    for rect in boxes {
        rect.validate(src.mcu_cols, src.mcu_rows)?;
    }

    let mut out = src.clone();
    for rect in boxes {
        for mr in rect.mcu_y..(rect.mcu_y + rect.mcu_h) {
            for mc in rect.mcu_x..(rect.mcu_x + rect.mcu_w) {
                for blk in out.mcu_mut(mr, mc) {
                    blk[1..].fill(0);
                }
            }
        }
    }
    Ok(out)
}

/// Pixelate an arbitrary subset of `8x8` blocks selected by `block_mask` (same indexing as
/// `src.blocks`): for every `i` with `block_mask[i] == true`, zero AC coefficients `1..64`
/// and keep DC (`0`).
pub fn pixelate_blocks(src: &Coeffs, block_mask: &[bool]) -> Result<Coeffs, JpegCoreError> {
    src.validate()?;
    if block_mask.len() != src.blocks.len() {
        return Err(JpegCoreError::BufferLengthMismatch {
            expected: src.blocks.len(),
            actual: block_mask.len(),
        });
    }

    let mut out = src.clone();
    for (blk, &selected) in out.blocks.iter_mut().zip(block_mask.iter()) {
        if selected {
            blk[1..].fill(0);
        }
    }
    Ok(out)
}

/// Exact integer requantization from quantization tables `q_in` to `q_out`.
///
/// For every block `b` and natural frequency `f in 0..64`:
/// - `S'_f = floor(Q'_f / 2)`
/// - `c'_f = floor((Q_f * c_f + S'_f) / Q'_f)`
/// - `rem_f = (Q_f * c_f + S'_f) - Q'_f * c'_f in [0, Q'_f)`
///
/// Satisfies `Q'_f * c'_f + rem_f - S'_f = Q_f * c_f` identically over `Z`.
pub fn requantize(
    src: &Coeffs,
    q_in: &QuantTables,
    q_out: &QuantTables,
) -> Result<EncodedCoeffs, JpegCoreError> {
    src.validate()?;
    q_in.validate()?;
    q_out.validate()?;

    let mut out_blocks = Vec::with_capacity(src.blocks.len());
    let mut remainders = Vec::with_capacity(src.blocks.len());

    for (idx, blk) in src.blocks.iter().enumerate() {
        let comp_blk = idx % MCU_BLOCKS;
        let q_old = q_in.for_block(comp_blk);
        let q_new = q_out.for_block(comp_blk);
        let mut new_blk = [0i16; 64];
        let mut rem_blk = [0u64; 64];

        for f in 0..64 {
            let qf = i64::from(q_old[f]);
            let qpf = i64::from(q_new[f]);
            let s_prime = qpf / 2;
            let num = qf * i64::from(blk[f]) + s_prime;
            let c_prime = num.div_euclid(qpf);
            let rem = num.rem_euclid(qpf);
            new_blk[f] = i16::try_from(c_prime).map_err(|_| JpegCoreError::CoeffOutOfRange {
                value: c_prime,
                detail: "requantized coefficient exceeds i16",
            })?;
            rem_blk[f] = rem as u64;
        }

        out_blocks.push(new_blk);
        remainders.push(rem_blk);
    }

    Ok(EncodedCoeffs {
        coeffs: Coeffs {
            width: src.width,
            height: src.height,
            mcu_cols: src.mcu_cols,
            mcu_rows: src.mcu_rows,
            blocks: out_blocks,
        },
        remainders,
    })
}

/// Construct the 1D `8x8` DCT-domain half-box filter `H_0 = C * B_0 * C^T`, where
/// `B_0[i, 2i] = B_0[i, 2i+1] = 0.5` for `i in 0..4` and `0` elsewhere.
///
/// The second half-box filter `H_1 = C * B_1 * C^T` satisfies `H_1[u, p] = (-1)^(u + p) * H_0[u, p]`
/// identically because `B_1 = J_8 * B_0 * J_8` and `C * J_8 = diag((-1)^u) * C`.
#[cfg(feature = "std")]
pub(crate) fn half_box_1d_dct() -> [[f64; 8]; 8] {
    let c = dct_1d_basis();
    let mut h0 = [[0.0_f64; 8]; 8];
    for u in 0..8 {
        for p in 0..8 {
            let mut sum = 0.0_f64;
            for i in 0..4 {
                sum += c[u][i] * 0.5_f64 * (c[p][2 * i] + c[p][2 * i + 1]);
            }
            h0[u][p] = sum;
        }
    }
    h0
}

/// Integer DCT-domain `2x` box-filter downscale operator `R_int = round(K * R) in Z^{64 x 256}`.
///
/// Maps four dequantized `8x8` input blocks `[D00, D01, D10, D11]` (arranged as a `2x2` spatial
/// grid) to one scaled `8x8` output DCT block:
/// `R[(u, v), (a, b, p, q)] = (-1)^(a*(u+p) + b*(v+q)) * H_0[u, p] * H_0[v, q]`,
/// where `(a, b) in {0, 1}^2` indexes the four input sub-blocks (`sub_idx = 2*a + b`).
///
/// Because box-averaging preserves constants (`B * 1 = 1`), the `-128` level shift commutes
/// with `R` and introduces no level-shift offset.
#[cfg(feature = "std")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownscaleOperator {
    shift: u32,
    scale: u64,
    /// `64 x 64` integer entries for sub-block `(0, 0)`:
    /// `r00[u*8 + v][p*8 + q] = round(K * H_0[u, p] * H_0[v, q])`.
    /// Entries for sub-blocks `(a, b)` are exact signed copies `(-1)^(a*(u+p) + b*(v+q)) * r00`.
    r00: Vec<[i32; 64]>,
}

#[cfg(feature = "std")]
impl DownscaleOperator {
    /// Construct `DownscaleOperator` with binary scale `K = 2^shift` (`shift in 1..=24`).
    pub fn new(shift: u32) -> Result<Self, JpegCoreError> {
        if !(MIN_SCALE_SHIFT..=MAX_SCALE_SHIFT).contains(&shift) {
            return Err(JpegCoreError::InvalidScaleShift { shift });
        }
        let scale = 1u64 << shift;
        let scale_f64 = scale as f64;
        let h0 = half_box_1d_dct();
        let mut r00 = vec![[0i32; 64]; 64];

        for u in 0..8 {
            for v in 0..8 {
                let out_f = u * 8 + v;
                for p in 0..8 {
                    let hu = h0[u][p];
                    for q in 0..8 {
                        let in_f = p * 8 + q;
                        r00[out_f][in_f] = (scale_f64 * hu * h0[v][q]).round() as i32;
                    }
                }
            }
        }

        Ok(Self { shift, scale, r00 })
    }

    /// Construct `DownscaleOperator` with the default scale `K = 2^16`.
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

    /// Rounding offset `S'_f = (K * Q'_f) / 2` for output quantization entry `q_out_val`.
    #[inline]
    pub const fn offset(&self, q_out_val: u16) -> i64 {
        ((self.scale * (q_out_val as u64)) / 2) as i64
    }

    /// Entry `R_int[out_freq, sub_idx * 64 + in_freq]` for `out_freq in 0..64`,
    /// `sub_idx in 0..4` (`0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)`), `in_freq in 0..64`.
    #[inline]
    pub fn entry(&self, out_freq: usize, sub_idx: usize, in_freq: usize) -> i32 {
        assert!(out_freq < 64 && sub_idx < 4 && in_freq < 64);
        let a = sub_idx >> 1;
        let b = sub_idx & 1;
        let u = out_freq >> 3;
        let v = out_freq & 7;
        let p = in_freq >> 3;
        let q = in_freq & 7;
        let neg = ((a * (u + p) + b * (v + q)) & 1) != 0;
        let val = self.r00[out_freq][in_freq];
        if neg { -val } else { val }
    }

    /// Materialize the full row-major `64 x 256` integer matrix `R_int`.
    pub fn to_dense_matrix(&self) -> Vec<i32> {
        let mut mat = vec![0i32; 64 * 256];
        for out_f in 0..64 {
            let row_base = out_f * 256;
            for sub in 0..4 {
                for in_f in 0..64 {
                    mat[row_base + sub * 64 + in_f] = self.entry(out_f, sub, in_f);
                }
            }
        }
        mat
    }

    /// Maximum absolute entry `max |R_int|`.
    pub fn max_abs_entry(&self) -> i32 {
        self.r00
            .iter()
            .flat_map(|row| row.iter())
            .map(|&v| v.abs())
            .max()
            .unwrap_or(0)
    }

    /// Maximum row `l1` norm `max_{out_f} sum_{sub, in_f} |R_int[out_f, sub, in_f]|`.
    pub fn max_row_l1(&self) -> u64 {
        self.r00
            .iter()
            .map(|row| 4u64 * row.iter().map(|&v| v.unsigned_abs() as u64).sum::<u64>())
            .max()
            .unwrap_or(0)
    }

    /// Reference dense matrix-vector product `R_int * [D00, D01, D10, D11]` in exact `i64`.
    pub fn apply_4blocks_dense(&self, dequant: &[[i64; 64]; 4]) -> [i64; 64] {
        let mut out = [0i64; 64];
        for out_f in 0..64 {
            let mut acc = 0i64;
            for sub in 0..4 {
                for in_f in 0..64 {
                    acc += i64::from(self.entry(out_f, sub, in_f)) * dequant[sub][in_f];
                }
            }
            out[out_f] = acc;
        }
        out
    }

    /// Fast parity-factored `R_int * [D00, D01, D10, D11]` in exact `i64`.
    ///
    /// Uses the exact sign symmetry `R_int[(u,v), (a,b,p,q)] = (-1)^(a*(u+p) + b*(v+q)) * r00`
    /// (`4x` fewer multiplications than the dense product; bit-identical to
    /// [`Self::apply_4blocks_dense`] for every input).
    pub fn apply_4blocks(&self, dequant: &[[i64; 64]; 4]) -> [i64; 64] {
        // Precompute the 4 parity sums indexed by `(s1 << 1) | s2` where
        // `s1 = (u + p) & 1`, `s2 = (v + q) & 1`.
        let mut comb = [[0i64; 64]; 4];
        for f in 0..64 {
            let d00 = dequant[0][f];
            let d01 = dequant[1][f];
            let d10 = dequant[2][f];
            let d11 = dequant[3][f];
            let top_sum = d00 + d01;
            let top_diff = d00 - d01;
            let bot_sum = d10 + d11;
            let bot_diff = d10 - d11;
            comb[0][f] = top_sum + bot_sum; // s1=0, s2=0
            comb[1][f] = top_diff + bot_diff; // s1=0, s2=1
            comb[2][f] = top_sum - bot_sum; // s1=1, s2=0
            comb[3][f] = top_diff - bot_diff; // s1=1, s2=1
        }

        let mut out = [0i64; 64];
        for u in 0..8 {
            let u_par = u & 1;
            for v in 0..8 {
                let v_par = v & 1;
                let out_f = u * 8 + v;
                let row = &self.r00[out_f];
                let mut acc = 0i64;
                for p in 0..8 {
                    let s1 = (u_par ^ (p & 1)) << 1;
                    let base = p * 8;
                    for q in 0..8 {
                        let in_f = base + q;
                        let par_idx = s1 | (v_par ^ (q & 1));
                        acc += i64::from(row[in_f]) * comb[par_idx][in_f];
                    }
                }
                out[out_f] = acc;
            }
        }
        out
    }

    /// Downscale a 4:2:0 `Coeffs` image by `2x` on `2x2` MCU groups.
    ///
    /// Requires `src.mcu_cols` and `src.mcu_rows` to be even (equivalently `width` and `height`
    /// are multiples of 32). For each `2x2` group of input MCUs `(m00, m01, m10, m11)`:
    /// - Output `Y00` downscales `[m00.Y00, m00.Y01, m00.Y10, m00.Y11]` (luma)
    /// - Output `Y01` downscales `[m01.Y00, m01.Y01, m01.Y10, m01.Y11]` (luma)
    /// - Output `Y10` downscales `[m10.Y00, m10.Y01, m10.Y10, m10.Y11]` (luma)
    /// - Output `Y11` downscales `[m11.Y00, m11.Y01, m11.Y10, m11.Y11]` (luma)
    /// - Output `Cb`  downscales `[m00.Cb,  m01.Cb,  m10.Cb,  m11.Cb]`  (chroma)
    /// - Output `Cr`  downscales `[m00.Cr,  m01.Cr,  m10.Cr,  m11.Cr]`  (chroma)
    ///
    /// Each output coefficient satisfies the exact integer identity:
    /// `K * Q'_f * c'_f + rem_f - S'_f = (R_int * (Q * c))_f` with `rem_f in [0, K * Q'_f)`.
    pub fn downscale_2x(
        &self,
        src: &Coeffs,
        q_in: &QuantTables,
        q_out: &QuantTables,
    ) -> Result<EncodedCoeffs, JpegCoreError> {
        src.validate()?;
        q_in.validate()?;
        q_out.validate()?;

        if !src.mcu_cols.is_multiple_of(2) || !src.mcu_rows.is_multiple_of(2) {
            return Err(JpegCoreError::InvalidDimensions {
                width: src.width,
                height: src.height,
                detail: "2x downscale requires width and height to be multiples of 32",
            });
        }

        let out_mcu_cols = src.mcu_cols / 2;
        let out_mcu_rows = src.mcu_rows / 2;
        let total_blocks = out_mcu_cols * out_mcu_rows * MCU_BLOCKS;
        let mut out_blocks = Vec::with_capacity(total_blocks);
        let mut remainders = Vec::with_capacity(total_blocks);

        for omr in 0..out_mcu_rows {
            for omc in 0..out_mcu_cols {
                let m00 = src.mcu(2 * omr, 2 * omc);
                let m01 = src.mcu(2 * omr, 2 * omc + 1);
                let m10 = src.mcu(2 * omr + 1, 2 * omc);
                let m11 = src.mcu(2 * omr + 1, 2 * omc + 1);

                let group_inputs: [[&[i16; 64]; 4]; MCU_BLOCKS] = [
                    [&m00[0], &m00[1], &m00[2], &m00[3]], // Y00
                    [&m01[0], &m01[1], &m01[2], &m01[3]], // Y01
                    [&m10[0], &m10[1], &m10[2], &m10[3]], // Y10
                    [&m11[0], &m11[1], &m11[2], &m11[3]], // Y11
                    [&m00[4], &m01[4], &m10[4], &m11[4]], // Cb
                    [&m00[5], &m01[5], &m10[5], &m11[5]], // Cr
                ];

                for (blk_idx, inputs) in group_inputs.iter().enumerate() {
                    let q_in_tab = q_in.for_block(blk_idx);
                    let q_out_tab = q_out.for_block(blk_idx);
                    let mut deq = [[0i64; 64]; 4];
                    for sub in 0..4 {
                        for f in 0..64 {
                            deq[sub][f] = i64::from(inputs[sub][f]) * i64::from(q_in_tab[f]);
                        }
                    }

                    let raw = self.apply_4blocks(&deq);
                    let mut q_blk = [0i16; 64];
                    let mut r_blk = [0u64; 64];
                    for f in 0..64 {
                        let q_out_f = q_out_tab[f];
                        let step = (self.scale * u64::from(q_out_f)) as i64;
                        let s_prime = self.offset(q_out_f);
                        let num = raw[f] + s_prime;
                        let c_prime = num.div_euclid(step);
                        let rem = num.rem_euclid(step);
                        q_blk[f] =
                            i16::try_from(c_prime).map_err(|_| JpegCoreError::CoeffOutOfRange {
                                value: c_prime,
                                detail: "downscaled coefficient exceeds i16",
                            })?;
                        r_blk[f] = rem as u64;
                    }
                    out_blocks.push(q_blk);
                    remainders.push(r_blk);
                }
            }
        }

        Ok(EncodedCoeffs {
            coeffs: Coeffs {
                width: out_mcu_cols * 16,
                height: out_mcu_rows * 16,
                mcu_cols: out_mcu_cols,
                mcu_rows: out_mcu_rows,
                blocks: out_blocks,
            },
            remainders,
        })
    }
}

/// Downscale `src` by `2x` on `2x2` MCU groups using the default scale `K = 2^16`.
#[cfg(feature = "std")]
pub fn downscale_2x(
    src: &Coeffs,
    q_in: &QuantTables,
    q_out: &QuantTables,
) -> Result<EncodedCoeffs, JpegCoreError> {
    DownscaleOperator::default_scale().downscale_2x(src, q_in, q_out)
}
