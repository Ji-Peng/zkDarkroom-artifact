//! `DctLumaAir`: exact integer fused BT.601 RGB-to-Y + orthonormal 8x8 DCT + Euclidean
//! quantization for the four luma blocks (`Y00, Y01, Y10, Y11`) of every `16x16` MCU.
//!
//! Uses `zkd_jpeg_core::McuOperator`'s exact 4-way even/odd 2D DCT symmetry over 16 rows per
//! `8x8` block (`64` rows per MCU) with period-16 periodic columns (uncommitted), a 1-block
//! pipeline draining 4 quantized frequencies per row, and maximum constraint degree `2`.

use std::borrow::Cow;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::airs::{BUS_OUT_HASH, BUS_RANGE_BAYER, BUS_RANGE_REM, BUS_RGB};
use crate::config::{MIN_TRACE_HEIGHT, Val, i64_to_val, i128_to_val};
use crate::statement::{BlockQuantParams, DctPublicSpec};

/// Period of the per-block schedule (16 spatial symmetry slots `(rr, cc)` in `0..4 x 0..4`).
pub const DCT_BLOCK_STEPS: usize = 16;

/// Number of quantized frequencies drained per row (`64 / 16 = 4`).
pub const FREQS_PER_ROW: usize = 4;

/// Columns per quantized frequency: `[q_shifted, r_lo14, b0, b1, r_q]`.
pub const QUANT_STRIDE: usize = 5;

const COL_PX_START: usize = 0; // 4 pixels x 3 channels = 12 cols
const COL_ACC_START: usize = 12; // 64 running frequency sums
const COL_PIPE_START: usize = 76; // 64 drained sums shifting left by 4 per row
/// Start column of the 4 quantized frequency tuples (`[q_shifted, r_lo14, b0, b1, r_q] * 4`).
pub const LUMA_COL_QUANT_START: usize = 140;

/// Main trace width (`12 + 64 + 64 + 20 = 160`).
pub const LUMA_MAIN_WIDTH: usize = LUMA_COL_QUANT_START + FREQS_PER_ROW * QUANT_STRIDE;

/// Preprocessed trace width: `[pix_idx[4], is_fetch, is_drain, out_base_idx]`.
pub const LUMA_PREP_WIDTH: usize = 7;

const PREP_PIX_IDX_START: usize = 0;
const PREP_IS_FETCH: usize = 4;
const PREP_IS_DRAIN: usize = 5;
const PREP_OUT_BASE_IDX: usize = 6;

// Periodic columns (period 16):
//   0:       is_blk_end (1 at step 15, else 0)
//   1..193:  c_next[f][ch] = sym[f][(step + 1) % 16][ch] (64 * 3 = 192 cols)
//   193..197: s_shifted[0..4] for freq step*4 + j
//   197..201: denom[0..4]
//   201..205: span_q[0..4]
//   205..209: q_minus_1[0..4]
const PER_IS_BLK_END: usize = 0;
const PER_C_NEXT_START: usize = 1;
const PER_S_SHIFTED_START: usize = PER_C_NEXT_START + 64 * 3;
const PER_DENOM_START: usize = PER_S_SHIFTED_START + FREQS_PER_ROW;
const PER_SPAN_Q_START: usize = PER_DENOM_START + FREQS_PER_ROW;
const PER_Q_MINUS_1_START: usize = PER_SPAN_Q_START + FREQS_PER_ROW;
const LUMA_NUM_PERIODIC: usize = PER_Q_MINUS_1_START + FREQS_PER_ROW;

/// Parity class `pc = ((u & 1) << 1) | (v & 1)` of natural frequency `f = u * 8 + v`.
#[inline]
pub(crate) const fn freq_parity(f: usize) -> usize {
    let u = f / 8;
    let v = f % 8;
    ((u & 1) << 1) | (v & 1)
}

/// Build the 4 parity folds `[P_ee, P_eo, P_oe, P_oo]` for 3 channels from 4 symmetric RGB triples.
#[inline]
fn fold_4_expr<E: PrimeCharacteristicRing + Clone>(
    p: &[[E; 3]; 4],
) -> [[E; 3]; 4] {
    core::array::from_fn(|pc| {
        core::array::from_fn(|ch| {
            let a = p[0][ch].clone();
            let b = p[1][ch].clone();
            let c = p[2][ch].clone();
            let d = p[3][ch].clone();
            match pc {
                0 => (a + b) + (c + d),
                1 => (a - b) + (c - d),
                2 => (a + b) - (c + d),
                3 => (a - b) - (c - d),
                _ => unreachable!(),
            }
        })
    })
}

/// Build the 209 period-16 periodic columns for a single block kind (`Y`).
pub(crate) fn build_single_block_periodic(params: &BlockQuantParams) -> Vec<Vec<Val>> {
    let mut cols = vec![vec![Val::ZERO; DCT_BLOCK_STEPS]; LUMA_NUM_PERIODIC];
    cols[PER_IS_BLK_END][DCT_BLOCK_STEPS - 1] = Val::ONE;

    #[allow(clippy::needless_range_loop)]
    for step in 0..DCT_BLOCK_STEPS {
        let next_step = (step + 1) % DCT_BLOCK_STEPS;
        for f in 0..64 {
            for ch in 0..3 {
                cols[PER_C_NEXT_START + f * 3 + ch][step] =
                    i64_to_val(i64::from(params.sym[f][next_step][ch]));
            }
        }
        for j in 0..FREQS_PER_ROW {
            let f = step * FREQS_PER_ROW + j;
            cols[PER_S_SHIFTED_START + j][step] = i128_to_val(params.s_shifted[f]);
            cols[PER_DENOM_START + j][step] = i64_to_val(params.denoms[f]);
            cols[PER_SPAN_Q_START + j][step] = Val::from_u32(params.span_q[f]);
            cols[PER_Q_MINUS_1_START + j][step] = Val::from_u16(params.q_vals[f] - 1);
        }
    }
    cols
}

/// Output of [`DctLumaAir::generate_witness`].
pub struct DctLumaWitness {
    pub trace: RowMajorMatrix<Val>,
    /// Quantized `i16` blocks for all 4 luma blocks of every MCU (`num_mcu * 4` blocks).
    pub luma_blocks: Vec<[i16; 64]>,
    /// Exact Euclidean remainders (`num_mcu * 4` blocks).
    pub luma_remainders: Vec<[u64; 64]>,
}

/// AIR proving exact fused luma (`Y00, Y01, Y10, Y11`) 8x8 DCT and Euclidean quantization.
#[derive(Debug, Clone)]
pub struct DctLumaAir {
    pub width: usize,
    pub height: usize,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    /// Constants `y_sym[f][0][ch]` used on `when_first_row()`.
    pub sym_step0: [[Val; 3]; 64],
    /// Precomputed period-16 periodic columns (`LUMA_NUM_PERIODIC` columns).
    pub periodic: Vec<Vec<Val>>,
    /// Emit `(coeff_idx, q_shifted)` on `BUS_OUT_HASH` when `--output-hash` is enabled.
    pub emit_output_hash: bool,
}

impl DctLumaAir {
    pub fn from_spec(spec: &DctPublicSpec, emit_output_hash: bool) -> Self {
        let mut sym_step0 = [[Val::ZERO; 3]; 64];
        for (f, dst) in sym_step0.iter_mut().enumerate() {
            for (ch, slot) in dst.iter_mut().enumerate() {
                *slot = i64_to_val(i64::from(spec.luma.sym[f][0][ch]));
            }
        }
        let periodic = build_single_block_periodic(&spec.luma);
        Self {
            width: spec.width,
            height: spec.height,
            mcu_cols: spec.mcu_cols,
            mcu_rows: spec.mcu_rows,
            sym_step0,
            periodic,
            emit_output_hash,
        }
    }

    #[inline]
    pub const fn num_y_blocks(&self) -> usize {
        self.mcu_cols * self.mcu_rows * 4
    }

    pub fn trace_height(&self) -> usize {
        ((self.num_y_blocks() + 1) * DCT_BLOCK_STEPS)
            .max(MIN_TRACE_HEIGHT)
            .next_power_of_two()
    }

    /// Generate the `DctLumaAir` main trace, quantized luma blocks, and accumulate range-table
    /// multiplicities into `range14_mults` and `range10_mults`.
    pub fn generate_witness(
        &self,
        rgb: &[u8],
        spec: &DctPublicSpec,
        range14_mults: &mut [u32],
        range10_mults: &mut [u32],
    ) -> DctLumaWitness {
        assert_eq!(rgb.len(), self.width * self.height * 3);
        let num_y = self.num_y_blocks();
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * LUMA_MAIN_WIDTH);
        let mut luma_blocks = vec![[0i16; 64]; num_y];
        let mut luma_remainders = vec![[0u64; 64]; num_y];

        let mut prev_raw = [0i64; 64];

        // Iterate over `num_y` active fetch blocks plus 1 trailing drain-only block.
        for blk_seq in 0..=num_y {
            let is_fetch = blk_seq < num_y;
            let is_drain = blk_seq > 0;
            let mut acc = [0i64; 64];
            let mut pipe = if is_drain { prev_raw } else { [0i64; 64] };

            let (y0, x0) = if is_fetch {
                let mcu = blk_seq / 4;
                let sub = blk_seq % 4;
                let mr = mcu / self.mcu_cols;
                let mc = mcu % self.mcu_cols;
                (mr * 16 + (sub / 2) * 8, mc * 16 + (sub % 2) * 8)
            } else {
                (0, 0)
            };

            let drain_blk = blk_seq.saturating_sub(1);

            #[allow(clippy::needless_range_loop)]
    for step in 0..DCT_BLOCK_STEPS {
                let row = blk_seq * DCT_BLOCK_STEPS + step;
                let base = row * LUMA_MAIN_WIDTH;

                // 1. Fetch 4 symmetric RGB pixels and update the 64 running sums.
                if is_fetch {
                    let rr = step / 4;
                    let cc = step % 4;
                    let coords = [
                        (y0 + rr, x0 + cc),
                        (y0 + rr, x0 + 7 - cc),
                        (y0 + 7 - rr, x0 + cc),
                        (y0 + 7 - rr, x0 + 7 - cc),
                    ];
                    let mut p = [[0i64; 3]; 4];
                    for (k, &(py, px)) in coords.iter().enumerate() {
                        let off = (py * self.width + px) * 3;
                        for ch in 0..3 {
                            let byte = rgb[off + ch];
                            p[k][ch] = i64::from(byte);
                            values[base + COL_PX_START + k * 3 + ch] = Val::from_u8(byte);
                        }
                    }

                    let mut folds = [[0i64; 3]; 4];
                    for ch in 0..3 {
                        let (a, b, c, d) = (p[0][ch], p[1][ch], p[2][ch], p[3][ch]);
                        folds[0][ch] = (a + b) + (c + d);
                        folds[1][ch] = (a - b) + (c - d);
                        folds[2][ch] = (a + b) - (c + d);
                        folds[3][ch] = (a - b) - (c - d);
                    }

                    for f in 0..64 {
                        let pc = freq_parity(f);
                        let mut delta = 0i64;
                        for (ch, &fold_v) in folds[pc].iter().enumerate() {
                            delta += i64::from(spec.luma.sym[f][step][ch]) * fold_v;
                        }
                        acc[f] += delta;
                        values[base + COL_ACC_START + f] = i64_to_val(acc[f]);
                    }
                }

                // 2. Write pipe columns and quantize pipe[0..4] on active drain rows.
                for (j, &pv) in pipe.iter().enumerate() {
                    values[base + COL_PIPE_START + j] = i64_to_val(pv);
                }

                if is_drain {
                    for (j, &raw_val) in pipe.iter().enumerate().take(FREQS_PER_ROW) {
                        let f = step * FREQS_PER_ROW + j;
                        let denom = spec.luma.denoms[f];
                        let q_val = spec.luma.q_vals[f];
                        let s_shifted = spec.luma.s_shifted[f];
                        let num = i128::from(raw_val) + s_shifted;
                        let q_shifted = num.div_euclid(i128::from(denom)) as u32;
                        let rem = num.rem_euclid(i128::from(denom)) as u64;

                        let r_lo14 = (rem & ((1 << 14) - 1)) as usize;
                        let b0 = ((rem >> 14) & 1) as u32;
                        let b1 = ((rem >> 15) & 1) as u32;
                        let r_q = (rem >> 16) as usize;
                        let q_rem_slack = usize::from(q_val - 1) - r_q;
                        let q_slack = (spec.luma.span_q[f] - q_shifted) as usize;

                        let q_signed = (i64::from(q_shifted) + spec.luma.min_q[f]) as i16;
                        luma_blocks[drain_blk][f] = q_signed;
                        luma_remainders[drain_blk][f] = rem;

                        let qbase = base + LUMA_COL_QUANT_START + j * QUANT_STRIDE;
                        values[qbase] = Val::from_u32(q_shifted);
                        values[qbase + 1] = Val::from_usize(r_lo14);
                        values[qbase + 2] = Val::from_u32(b0);
                        values[qbase + 3] = Val::from_u32(b1);
                        values[qbase + 4] = Val::from_usize(r_q);

                        range14_mults[r_lo14] += 1;
                        range14_mults[q_shifted as usize] += 1;
                        range14_mults[q_slack] += 1;
                        range10_mults[r_q] += 1;
                        range10_mults[q_rem_slack] += 1;
                    }
                }

                // Shift pipe left by 4 for the next row within the block.
                if step + 1 < DCT_BLOCK_STEPS {
                    for j in 0..60 {
                        pipe[j] = pipe[j + 4];
                    }
                    for slot in &mut pipe[60..64] {
                        *slot = 0;
                    }
                }
            }

            prev_raw = acc;
        }

        DctLumaWitness {
            trace: RowMajorMatrix::new(values, LUMA_MAIN_WIDTH),
            luma_blocks,
            luma_remainders,
        }
    }
}

impl BaseAir<Val> for DctLumaAir {
    fn width(&self) -> usize {
        LUMA_MAIN_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        let num_y = self.num_y_blocks();
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * LUMA_PREP_WIDTH);

        for blk_seq in 0..=num_y {
            let is_fetch = blk_seq < num_y;
            let is_drain = blk_seq > 0;

            let (y0, x0) = if is_fetch {
                let mcu = blk_seq / 4;
                let sub = blk_seq % 4;
                let mr = mcu / self.mcu_cols;
                let mc = mcu % self.mcu_cols;
                (mr * 16 + (sub / 2) * 8, mc * 16 + (sub % 2) * 8)
            } else {
                (0, 0)
            };

            let (drain_mcu, drain_sub) = if is_drain {
                let d = blk_seq - 1;
                (d / 4, d % 4)
            } else {
                (0, 0)
            };

            #[allow(clippy::needless_range_loop)]
    for step in 0..DCT_BLOCK_STEPS {
                let row = blk_seq * DCT_BLOCK_STEPS + step;
                let base = row * LUMA_PREP_WIDTH;

                if is_fetch {
                    let rr = step / 4;
                    let cc = step % 4;
                    let coords = [
                        (y0 + rr, x0 + cc),
                        (y0 + rr, x0 + 7 - cc),
                        (y0 + 7 - rr, x0 + cc),
                        (y0 + 7 - rr, x0 + 7 - cc),
                    ];
                    for (k, &(py, px)) in coords.iter().enumerate() {
                        values[base + PREP_PIX_IDX_START + k] = Val::from_usize(py * self.width + px);
                    }
                    values[base + PREP_IS_FETCH] = Val::ONE;
                }

                if is_drain {
                    values[base + PREP_IS_DRAIN] = Val::ONE;
                    let out_base = drain_mcu * 384 + drain_sub * 64 + step * FREQS_PER_ROW;
                    values[base + PREP_OUT_BASE_IDX] = Val::from_usize(out_base);
                }
            }
        }

        Some(RowMajorMatrix::new(values, LUMA_PREP_WIDTH))
    }

    fn preprocessed_width(&self) -> usize {
        LUMA_PREP_WIDTH
    }

    fn num_periodic_columns(&self) -> usize {
        LUMA_NUM_PERIODIC
    }

    fn periodic_columns(&self) -> Cow<'_, [Vec<Val>]> {
        Cow::Borrowed(&self.periodic)
    }

    fn periodic_periods(&self) -> Vec<usize> {
        vec![DCT_BLOCK_STEPS; LUMA_NUM_PERIODIC]
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        // Transitions read next.px[0..12], next.acc[0..64], and next.pipe[0..64].
        (0..LUMA_COL_QUANT_START).collect()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB> Air<AB> for DctLumaAir
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let (local, next) = {
            let main = builder.main();
            let cur = main.current_slice();
            let nxt = main.next_slice();
            let mut l = [cur[0]; LUMA_MAIN_WIDTH];
            l.copy_from_slice(cur);
            let mut n = [nxt[0]; LUMA_COL_QUANT_START];
            n.copy_from_slice(&nxt[..LUMA_COL_QUANT_START]);
            (l, n)
        };
        let (pix_idx, is_fetch, is_drain, out_base_idx) = {
            let prep = builder.preprocessed();
            let cur = prep.current_slice();
            let mut pi = [cur[0]; 4];
            pi.copy_from_slice(&cur[PREP_PIX_IDX_START..PREP_PIX_IDX_START + 4]);
            (
                pi,
                cur[PREP_IS_FETCH],
                cur[PREP_IS_DRAIN],
                cur[PREP_OUT_BASE_IDX],
            )
        };
        let per: [AB::PeriodicVar; LUMA_NUM_PERIODIC] = {
            let pv = builder.periodic_values();
            let mut arr = [pv[0]; LUMA_NUM_PERIODIC];
            arr.copy_from_slice(&pv[..LUMA_NUM_PERIODIC]);
            arr
        };

        // 1. Inactive fetch rows zero pixel inputs (degree 2).
        let not_fetch = AB::Expr::ONE - is_fetch.into();
        for k in 0..12 {
            builder.assert_zero(not_fetch.clone() * local[COL_PX_START + k].into());
        }

        // 2. First row initializes acc[0..64] from step 0 and zeros pipe[0..64] (degree 1).
        let local_px: [[AB::Expr; 3]; 4] = core::array::from_fn(|k| {
            core::array::from_fn(|ch| local[COL_PX_START + k * 3 + ch].into())
        });
        let local_folds = fold_4_expr(&local_px);
        for f in 0..64 {
            let pc = freq_parity(f);
            let mut init_term = AB::Expr::ZERO;
            for (ch, fold_expr) in local_folds[pc].iter().enumerate() {
                let c = self.sym_step0[f][ch];
                if c != Val::ZERO {
                    init_term += fold_expr.clone() * c;
                }
            }
            builder
                .when_first_row()
                .assert_eq(local[COL_ACC_START + f], init_term);
            builder.when_first_row().assert_zero(local[COL_PIPE_START + f]);
        }

        // 3. Accumulator transition across rows (degree 2):
        //    next.acc[f] == (1 - is_blk_end) * local.acc[f] + sum_ch c_next[f][ch] * next_folds[pc][ch]
        let is_blk_end: AB::Expr = per[PER_IS_BLK_END].into();
        let keep_acc = AB::Expr::ONE - is_blk_end.clone();
        let next_px: [[AB::Expr; 3]; 4] = core::array::from_fn(|k| {
            core::array::from_fn(|ch| next[COL_PX_START + k * 3 + ch].into())
        });
        let next_folds = fold_4_expr(&next_px);
        for f in 0..64 {
            let pc = freq_parity(f);
            let mut rhs = keep_acc.clone() * local[COL_ACC_START + f].into();
            for ch in 0..3 {
                let c_next: AB::Expr = per[PER_C_NEXT_START + f * 3 + ch].into();
                rhs += c_next * next_folds[pc][ch].clone();
            }
            builder
                .when_transition()
                .assert_zero(AB::Expr::from(next[COL_ACC_START + f]) - rhs);
        }

        // 4. Pipe shift & reload transition (degree 2):
        for j in 0..60 {
            let expected = is_blk_end.clone() * local[COL_ACC_START + j].into()
                + keep_acc.clone() * local[COL_PIPE_START + j + 4].into();
            builder
                .when_transition()
                .assert_zero(AB::Expr::from(next[COL_PIPE_START + j]) - expected);
        }
        for j in 60..64 {
            let diff =
                AB::Expr::from(next[COL_PIPE_START + j]) - local[COL_ACC_START + j].into();
            builder
                .when_transition()
                .assert_zero(is_blk_end.clone() * diff);
        }

        // 5. Quantization & remainder checks on pipe[0..4] (all degree <= 2).
        let is_drain_expr: AB::Expr = is_drain.into();
        let not_drain = AB::Expr::ONE - is_drain_expr.clone();
        let c14 = Val::from_u32(1 << 14);
        let c15 = Val::from_u32(1 << 15);
        let c16 = Val::from_u32(1 << 16);

        for j in 0..FREQS_PER_ROW {
            let qbase = LUMA_COL_QUANT_START + j * QUANT_STRIDE;
            let q_shifted = local[qbase];
            let r_lo14 = local[qbase + 1];
            let b0 = local[qbase + 2];
            let b1 = local[qbase + 3];
            let r_q = local[qbase + 4];
            let pipe_j = local[COL_PIPE_START + j];

            // Zero inactive drain rows.
            builder.assert_zero(not_drain.clone() * pipe_j.into());
            builder.assert_zero(not_drain.clone() * q_shifted.into());
            builder.assert_zero(not_drain.clone() * r_lo14.into());
            builder.assert_zero(not_drain.clone() * b0.into());
            builder.assert_zero(not_drain.clone() * b1.into());
            builder.assert_zero(not_drain.clone() * r_q.into());

            // Mid-bits b0, b1 are boolean.
            builder.assert_bool(b0);
            builder.assert_bool(b1);

            // Exact Euclidean division identity (degree 2):
            //   pipe_j + is_drain * s_shifted == denom * q_shifted + r_lo14 + 2^14*b0 + 2^15*b1 + 2^16*r_q
            let s_shifted: AB::Expr = per[PER_S_SHIFTED_START + j].into();
            let denom: AB::Expr = per[PER_DENOM_START + j].into();
            let rem = AB::Expr::from(r_lo14)
                + AB::Expr::from(b0) * c14
                + AB::Expr::from(b1) * c15
                + AB::Expr::from(r_q) * c16;
            builder.assert_zero(
                AB::Expr::from(pipe_j) + is_drain_expr.clone() * s_shifted
                    - denom * q_shifted.into()
                    - rem,
            );

            // Range lookups enforcing 0 <= r_lo14 < 2^14, 0 <= q_shifted <= span_q, 0 <= r_q < Q_f.
            let span_q: AB::Expr = per[PER_SPAN_Q_START + j].into();
            let q_minus_1: AB::Expr = per[PER_Q_MINUS_1_START + j].into();
            let drain_count = Count::bounded(is_drain_expr.clone(), 1);
            builder.push_interaction(BUS_RANGE_BAYER, [AB::Expr::from(r_lo14)], drain_count.clone());
            builder.push_interaction(BUS_RANGE_BAYER, [AB::Expr::from(q_shifted)], drain_count.clone());
            builder.push_interaction(
                BUS_RANGE_BAYER,
                [span_q - q_shifted.into()],
                drain_count.clone(),
            );
            builder.push_interaction(BUS_RANGE_REM, [AB::Expr::from(r_q)], drain_count.clone());
            builder.push_interaction(BUS_RANGE_REM, [q_minus_1 - r_q.into()], drain_count);
        }

        // 6. Pull 4 RGB pixels from DevelopAir on BUS_RGB.
        let neg_fetch: AB::Expr = -AB::Expr::from(is_fetch);
        for k in 0..4 {
            builder.push_interaction(
                BUS_RGB,
                [
                    pix_idx[k].into(),
                    local[COL_PX_START + k * 3].into(),
                    local[COL_PX_START + k * 3 + 1].into(),
                    local[COL_PX_START + k * 3 + 2].into(),
                ],
                Count::bounded(neg_fetch.clone(), 1),
            );
        }

        // 7. Optionally emit 4 shifted quantized coefficients on BUS_OUT_HASH.
        if self.emit_output_hash {
            let base_out: AB::Expr = out_base_idx.into();
            for j in 0..FREQS_PER_ROW {
                let q_shifted = local[LUMA_COL_QUANT_START + j * QUANT_STRIDE];
                builder.push_interaction(
                    BUS_OUT_HASH,
                    [base_out.clone() + AB::Expr::from_usize(j), q_shifted.into()],
                    Count::bounded(is_drain_expr.clone(), 1),
                );
            }
        }
    }
}
