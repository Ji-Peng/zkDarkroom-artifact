//! `DctChromaAir`: exact integer fused 4:2:0 chroma box-sum + BT.601 RGB-to-Cb/Cr +
//! orthonormal 8x8 DCT + Euclidean quantization for blocks `Cb` (block 4) and `Cr` (block 5)
//! of every `16x16` MCU.
//!
//! Processes both `Cb` and `Cr` in parallel over `16` rows per MCU (sharing the exact 2x2 pixel
//! quad sums and 4-way 2D DCT parity folds), using period-16 periodic columns and keeping maximum
//! constraint degree equal to `2`.

use std::borrow::Cow;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::airs::dct_luma::{DCT_BLOCK_STEPS, FREQS_PER_ROW, QUANT_STRIDE, freq_parity};
use crate::airs::{BUS_OUT_HASH, BUS_RANGE_BAYER, BUS_RANGE_REM, BUS_RGB};
use crate::config::{MIN_TRACE_HEIGHT, Val, i64_to_val, i128_to_val};
use crate::statement::DctPublicSpec;

const COL_PX_START: usize = 0; // 16 pixels x 3 channels = 48 cols (4 quads x 4 pixels x 3 ch)
const COL_ACC_CB_START: usize = 48; // 64 running Cb sums
const COL_ACC_CR_START: usize = 112; // 64 running Cr sums
const COL_PIPE_CB_START: usize = 176; // 64 drained Cb sums
const COL_PIPE_CR_START: usize = 240; // 64 drained Cr sums
/// Start column of the 4 quantized `Cb` tuples (`[q_shifted, r_lo14, b0, b1, r_q] * 4`).
pub const CHROMA_COL_QUANT_CB_START: usize = 304;
/// Start column of the 4 quantized `Cr` tuples (`[q_shifted, r_lo14, b0, b1, r_q] * 4`).
pub const CHROMA_COL_QUANT_CR_START: usize = 324;

/// Main trace width (`48 + 128 + 128 + 40 = 344`).
pub const CHROMA_MAIN_WIDTH: usize = CHROMA_COL_QUANT_CR_START + FREQS_PER_ROW * QUANT_STRIDE;

/// Preprocessed trace width: `[pix_idx[16], is_fetch, is_drain, out_base_cb, out_base_cr]`.
pub const CHROMA_PREP_WIDTH: usize = 20;

const PREP_PIX_IDX_START: usize = 0;
const PREP_IS_FETCH: usize = 16;
const PREP_IS_DRAIN: usize = 17;
const PREP_OUT_BASE_CB: usize = 18;
const PREP_OUT_BASE_CR: usize = 19;

// Periodic columns (period 16):
//   0:        is_blk_end (1 at step 15, else 0)
//   1..193:   cb_next[64][3]
//   193..385: cr_next[64][3]
//   385..389: s_shifted_cb[0..4]
//   389..393: s_shifted_cr[0..4]
//   393..397: denom_c[0..4]
//   397..401: span_q_cb[0..4]
//   401..405: span_q_cr[0..4]
//   405..409: q_minus_1_c[0..4]
const PER_IS_BLK_END: usize = 0;
const PER_CB_NEXT_START: usize = 1;
const PER_CR_NEXT_START: usize = PER_CB_NEXT_START + 64 * 3;
const PER_S_CB_START: usize = PER_CR_NEXT_START + 64 * 3;
const PER_S_CR_START: usize = PER_S_CB_START + FREQS_PER_ROW;
const PER_DENOM_START: usize = PER_S_CR_START + FREQS_PER_ROW;
const PER_SPAN_CB_START: usize = PER_DENOM_START + FREQS_PER_ROW;
const PER_SPAN_CR_START: usize = PER_SPAN_CB_START + FREQS_PER_ROW;
const PER_Q_MINUS_1_START: usize = PER_SPAN_CR_START + FREQS_PER_ROW;
const CHROMA_NUM_PERIODIC: usize = PER_Q_MINUS_1_START + FREQS_PER_ROW;

/// Sum 4 consecutive `2x2` pixel quads into 4 symmetric quad-sums and build the 4 parity folds.
#[inline]
fn fold_16_pixels_expr<E: PrimeCharacteristicRing + Clone>(
    px: &[[E; 3]; 16],
) -> [[E; 3]; 4] {
    let quad: [[E; 3]; 4] = core::array::from_fn(|q| {
        core::array::from_fn(|ch| {
            px[q * 4][ch].clone()
                + px[q * 4 + 1][ch].clone()
                + px[q * 4 + 2][ch].clone()
                + px[q * 4 + 3][ch].clone()
        })
    });
    core::array::from_fn(|pc| {
        core::array::from_fn(|ch| {
            let a = quad[0][ch].clone();
            let b = quad[1][ch].clone();
            let c = quad[2][ch].clone();
            let d = quad[3][ch].clone();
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

/// Output of [`DctChromaAir::generate_witness`].
pub struct DctChromaWitness {
    pub trace: RowMajorMatrix<Val>,
    pub cb_blocks: Vec<[i16; 64]>,
    pub cr_blocks: Vec<[i16; 64]>,
    pub cb_remainders: Vec<[u64; 64]>,
    pub cr_remainders: Vec<[u64; 64]>,
}

/// AIR proving exact fused `Cb` and `Cr` 4:2:0 8x8 DCT and Euclidean quantization.
#[derive(Debug, Clone)]
pub struct DctChromaAir {
    pub width: usize,
    pub height: usize,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    pub cb_sym_step0: [[Val; 3]; 64],
    pub cr_sym_step0: [[Val; 3]; 64],
    pub periodic: Vec<Vec<Val>>,
    pub emit_output_hash: bool,
}

impl DctChromaAir {
    pub fn from_spec(spec: &DctPublicSpec, emit_output_hash: bool) -> Self {
        let mut cb_sym_step0 = [[Val::ZERO; 3]; 64];
        let mut cr_sym_step0 = [[Val::ZERO; 3]; 64];
        for f in 0..64 {
            for ch in 0..3 {
                cb_sym_step0[f][ch] = i64_to_val(i64::from(spec.cb.sym[f][0][ch]));
                cr_sym_step0[f][ch] = i64_to_val(i64::from(spec.cr.sym[f][0][ch]));
            }
        }

        let mut periodic = vec![vec![Val::ZERO; DCT_BLOCK_STEPS]; CHROMA_NUM_PERIODIC];
        periodic[PER_IS_BLK_END][DCT_BLOCK_STEPS - 1] = Val::ONE;
        #[allow(clippy::needless_range_loop)]
        for step in 0..DCT_BLOCK_STEPS {
            let next_step = (step + 1) % DCT_BLOCK_STEPS;
            for f in 0..64 {
                for ch in 0..3 {
                    periodic[PER_CB_NEXT_START + f * 3 + ch][step] =
                        i64_to_val(i64::from(spec.cb.sym[f][next_step][ch]));
                    periodic[PER_CR_NEXT_START + f * 3 + ch][step] =
                        i64_to_val(i64::from(spec.cr.sym[f][next_step][ch]));
                }
            }
            for j in 0..FREQS_PER_ROW {
                let f = step * FREQS_PER_ROW + j;
                periodic[PER_S_CB_START + j][step] = i128_to_val(spec.cb.s_shifted[f]);
                periodic[PER_S_CR_START + j][step] = i128_to_val(spec.cr.s_shifted[f]);
                periodic[PER_DENOM_START + j][step] = i64_to_val(spec.cb.denoms[f]);
                periodic[PER_SPAN_CB_START + j][step] = Val::from_u32(spec.cb.span_q[f]);
                periodic[PER_SPAN_CR_START + j][step] = Val::from_u32(spec.cr.span_q[f]);
                periodic[PER_Q_MINUS_1_START + j][step] = Val::from_u16(spec.cb.q_vals[f] - 1);
            }
        }

        Self {
            width: spec.width,
            height: spec.height,
            mcu_cols: spec.mcu_cols,
            mcu_rows: spec.mcu_rows,
            cb_sym_step0,
            cr_sym_step0,
            periodic,
            emit_output_hash,
        }
    }

    #[inline]
    pub const fn num_mcu(&self) -> usize {
        self.mcu_cols * self.mcu_rows
    }

    pub fn trace_height(&self) -> usize {
        ((self.num_mcu() + 1) * DCT_BLOCK_STEPS)
            .max(MIN_TRACE_HEIGHT)
            .next_power_of_two()
    }

    /// Generate the `DctChromaAir` main trace, quantized `Cb`/`Cr` blocks, and accumulate
    /// range-table multiplicities into `range14_mults` and `range10_mults`.
    pub fn generate_witness(
        &self,
        rgb: &[u8],
        spec: &DctPublicSpec,
        range14_mults: &mut [u32],
        range10_mults: &mut [u32],
    ) -> DctChromaWitness {
        assert_eq!(rgb.len(), self.width * self.height * 3);
        let num_mcu = self.num_mcu();
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * CHROMA_MAIN_WIDTH);
        let mut cb_blocks = vec![[0i16; 64]; num_mcu];
        let mut cr_blocks = vec![[0i16; 64]; num_mcu];
        let mut cb_remainders = vec![[0u64; 64]; num_mcu];
        let mut cr_remainders = vec![[0u64; 64]; num_mcu];

        let mut prev_cb = [0i64; 64];
        let mut prev_cr = [0i64; 64];

        for mcu_seq in 0..=num_mcu {
            let is_fetch = mcu_seq < num_mcu;
            let is_drain = mcu_seq > 0;
            let mut acc_cb = [0i64; 64];
            let mut acc_cr = [0i64; 64];
            let mut pipe_cb = if is_drain { prev_cb } else { [0i64; 64] };
            let mut pipe_cr = if is_drain { prev_cr } else { [0i64; 64] };

            let (y0, x0) = if is_fetch {
                let mr = mcu_seq / self.mcu_cols;
                let mc = mcu_seq % self.mcu_cols;
                (mr * 16, mc * 16)
            } else {
                (0, 0)
            };
            let drain_mcu = mcu_seq.saturating_sub(1);

            #[allow(clippy::needless_range_loop)]
        for step in 0..DCT_BLOCK_STEPS {
                let row = mcu_seq * DCT_BLOCK_STEPS + step;
                let base = row * CHROMA_MAIN_WIDTH;

                if is_fetch {
                    let rr = step / 4;
                    let cc = step % 4;
                    let quad_origins = [
                        (2 * rr, 2 * cc),
                        (2 * rr, 2 * (7 - cc)),
                        (2 * (7 - rr), 2 * cc),
                        (2 * (7 - rr), 2 * (7 - cc)),
                    ];
                    let mut qsum = [[0i64; 3]; 4];
                    for (q, &(qy, qx)) in quad_origins.iter().enumerate() {
                        for dr in 0..2 {
                            for dc in 0..2 {
                                let k = q * 4 + dr * 2 + dc;
                                let off = ((y0 + qy + dr) * self.width + (x0 + qx + dc)) * 3;
                                for ch in 0..3 {
                                    let byte = rgb[off + ch];
                                    qsum[q][ch] += i64::from(byte);
                                    values[base + COL_PX_START + k * 3 + ch] = Val::from_u8(byte);
                                }
                            }
                        }
                    }

                    let mut folds = [[0i64; 3]; 4];
                    for ch in 0..3 {
                        let (a, b, c, d) = (qsum[0][ch], qsum[1][ch], qsum[2][ch], qsum[3][ch]);
                        folds[0][ch] = (a + b) + (c + d);
                        folds[1][ch] = (a - b) + (c - d);
                        folds[2][ch] = (a + b) - (c + d);
                        folds[3][ch] = (a - b) - (c - d);
                    }

                    for f in 0..64 {
                        let pc = freq_parity(f);
                        let mut d_cb = 0i64;
                        let mut d_cr = 0i64;
                        for (ch, &fold_v) in folds[pc].iter().enumerate() {
                            d_cb += i64::from(spec.cb.sym[f][step][ch]) * fold_v;
                            d_cr += i64::from(spec.cr.sym[f][step][ch]) * fold_v;
                        }
                        acc_cb[f] += d_cb;
                        acc_cr[f] += d_cr;
                        values[base + COL_ACC_CB_START + f] = i64_to_val(acc_cb[f]);
                        values[base + COL_ACC_CR_START + f] = i64_to_val(acc_cr[f]);
                    }
                }

                for j in 0..64 {
                    values[base + COL_PIPE_CB_START + j] = i64_to_val(pipe_cb[j]);
                    values[base + COL_PIPE_CR_START + j] = i64_to_val(pipe_cr[j]);
                }

                if is_drain {
                    for j in 0..FREQS_PER_ROW {
                        let f = step * FREQS_PER_ROW + j;
                        let denom = spec.cb.denoms[f];
                        let q_val = spec.cb.q_vals[f];

                        // Cb quantization
                        {
                            let num = i128::from(pipe_cb[j]) + spec.cb.s_shifted[f];
                            let q_shifted = num.div_euclid(i128::from(denom)) as u32;
                            let rem = num.rem_euclid(i128::from(denom)) as u64;
                            let r_lo14 = (rem & ((1 << 14) - 1)) as usize;
                            let b0 = ((rem >> 14) & 1) as u32;
                            let b1 = ((rem >> 15) & 1) as u32;
                            let r_q = (rem >> 16) as usize;
                            let q_rem_slack = usize::from(q_val - 1) - r_q;
                            let q_slack = (spec.cb.span_q[f] - q_shifted) as usize;

                            cb_blocks[drain_mcu][f] =
                                (i64::from(q_shifted) + spec.cb.min_q[f]) as i16;
                            cb_remainders[drain_mcu][f] = rem;

                            let qbase = base + CHROMA_COL_QUANT_CB_START + j * QUANT_STRIDE;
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

                        // Cr quantization
                        {
                            let num = i128::from(pipe_cr[j]) + spec.cr.s_shifted[f];
                            let q_shifted = num.div_euclid(i128::from(denom)) as u32;
                            let rem = num.rem_euclid(i128::from(denom)) as u64;
                            let r_lo14 = (rem & ((1 << 14) - 1)) as usize;
                            let b0 = ((rem >> 14) & 1) as u32;
                            let b1 = ((rem >> 15) & 1) as u32;
                            let r_q = (rem >> 16) as usize;
                            let q_rem_slack = usize::from(q_val - 1) - r_q;
                            let q_slack = (spec.cr.span_q[f] - q_shifted) as usize;

                            cr_blocks[drain_mcu][f] =
                                (i64::from(q_shifted) + spec.cr.min_q[f]) as i16;
                            cr_remainders[drain_mcu][f] = rem;

                            let qbase = base + CHROMA_COL_QUANT_CR_START + j * QUANT_STRIDE;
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
                }

                if step + 1 < DCT_BLOCK_STEPS {
                    for j in 0..60 {
                        pipe_cb[j] = pipe_cb[j + 4];
                        pipe_cr[j] = pipe_cr[j + 4];
                    }
                    for j in 60..64 {
                        pipe_cb[j] = 0;
                        pipe_cr[j] = 0;
                    }
                }
            }

            prev_cb = acc_cb;
            prev_cr = acc_cr;
        }

        DctChromaWitness {
            trace: RowMajorMatrix::new(values, CHROMA_MAIN_WIDTH),
            cb_blocks,
            cr_blocks,
            cb_remainders,
            cr_remainders,
        }
    }
}

impl BaseAir<Val> for DctChromaAir {
    fn width(&self) -> usize {
        CHROMA_MAIN_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        let num_mcu = self.num_mcu();
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * CHROMA_PREP_WIDTH);

        for mcu_seq in 0..=num_mcu {
            let is_fetch = mcu_seq < num_mcu;
            let is_drain = mcu_seq > 0;
            let (y0, x0) = if is_fetch {
                let mr = mcu_seq / self.mcu_cols;
                let mc = mcu_seq % self.mcu_cols;
                (mr * 16, mc * 16)
            } else {
                (0, 0)
            };
            let drain_mcu = mcu_seq.saturating_sub(1);

            #[allow(clippy::needless_range_loop)]
        for step in 0..DCT_BLOCK_STEPS {
                let row = mcu_seq * DCT_BLOCK_STEPS + step;
                let base = row * CHROMA_PREP_WIDTH;

                if is_fetch {
                    let rr = step / 4;
                    let cc = step % 4;
                    let quad_origins = [
                        (2 * rr, 2 * cc),
                        (2 * rr, 2 * (7 - cc)),
                        (2 * (7 - rr), 2 * cc),
                        (2 * (7 - rr), 2 * (7 - cc)),
                    ];
                    for (q, &(qy, qx)) in quad_origins.iter().enumerate() {
                        for dr in 0..2 {
                            for dc in 0..2 {
                                let k = q * 4 + dr * 2 + dc;
                                let py = y0 + qy + dr;
                                let px = x0 + qx + dc;
                                values[base + PREP_PIX_IDX_START + k] =
                                    Val::from_usize(py * self.width + px);
                            }
                        }
                    }
                    values[base + PREP_IS_FETCH] = Val::ONE;
                }

                if is_drain {
                    values[base + PREP_IS_DRAIN] = Val::ONE;
                    let cb_out = drain_mcu * 384 + 4 * 64 + step * FREQS_PER_ROW;
                    let cr_out = drain_mcu * 384 + 5 * 64 + step * FREQS_PER_ROW;
                    values[base + PREP_OUT_BASE_CB] = Val::from_usize(cb_out);
                    values[base + PREP_OUT_BASE_CR] = Val::from_usize(cr_out);
                }
            }
        }

        Some(RowMajorMatrix::new(values, CHROMA_PREP_WIDTH))
    }

    fn preprocessed_width(&self) -> usize {
        CHROMA_PREP_WIDTH
    }

    fn num_periodic_columns(&self) -> usize {
        CHROMA_NUM_PERIODIC
    }

    fn periodic_columns(&self) -> Cow<'_, [Vec<Val>]> {
        Cow::Borrowed(&self.periodic)
    }

    fn periodic_periods(&self) -> Vec<usize> {
        vec![DCT_BLOCK_STEPS; CHROMA_NUM_PERIODIC]
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        // Transitions read next.px[0..48], next.acc_cb/cr[48..176], next.pipe_cb/cr[176..304].
        (0..CHROMA_COL_QUANT_CB_START).collect()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB> Air<AB> for DctChromaAir
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let (local, next) = {
            let main = builder.main();
            let cur = main.current_slice();
            let nxt = main.next_slice();
            let mut l = [cur[0]; CHROMA_MAIN_WIDTH];
            l.copy_from_slice(cur);
            let mut n = [nxt[0]; CHROMA_COL_QUANT_CB_START];
            n.copy_from_slice(&nxt[..CHROMA_COL_QUANT_CB_START]);
            (l, n)
        };
        let (pix_idx, is_fetch, is_drain, out_base_cb, out_base_cr) = {
            let prep = builder.preprocessed();
            let cur = prep.current_slice();
            let mut pi = [cur[0]; 16];
            pi.copy_from_slice(&cur[PREP_PIX_IDX_START..PREP_PIX_IDX_START + 16]);
            (
                pi,
                cur[PREP_IS_FETCH],
                cur[PREP_IS_DRAIN],
                cur[PREP_OUT_BASE_CB],
                cur[PREP_OUT_BASE_CR],
            )
        };
        let per: [AB::PeriodicVar; CHROMA_NUM_PERIODIC] = {
            let pv = builder.periodic_values();
            let mut arr = [pv[0]; CHROMA_NUM_PERIODIC];
            arr.copy_from_slice(&pv[..CHROMA_NUM_PERIODIC]);
            arr
        };

        // 1. Inactive fetch rows zero pixel inputs (degree 2).
        let not_fetch = AB::Expr::ONE - is_fetch.into();
        for k in 0..48 {
            builder.assert_zero(not_fetch.clone() * local[COL_PX_START + k].into());
        }

        // 2. First row initializes acc_cb/acc_cr from step 0 and zeros pipe_cb/pipe_cr (degree 1).
        let local_px: [[AB::Expr; 3]; 16] = core::array::from_fn(|k| {
            core::array::from_fn(|ch| local[COL_PX_START + k * 3 + ch].into())
        });
        let local_folds = fold_16_pixels_expr(&local_px);
        for f in 0..64 {
            let pc = freq_parity(f);
            let mut init_cb = AB::Expr::ZERO;
            let mut init_cr = AB::Expr::ZERO;
            for (ch, fold_expr) in local_folds[pc].iter().enumerate() {
                let c_cb = self.cb_sym_step0[f][ch];
                if c_cb != Val::ZERO {
                    init_cb += fold_expr.clone() * c_cb;
                }
                let c_cr = self.cr_sym_step0[f][ch];
                if c_cr != Val::ZERO {
                    init_cr += fold_expr.clone() * c_cr;
                }
            }
            builder
                .when_first_row()
                .assert_eq(local[COL_ACC_CB_START + f], init_cb);
            builder
                .when_first_row()
                .assert_eq(local[COL_ACC_CR_START + f], init_cr);
            builder
                .when_first_row()
                .assert_zero(local[COL_PIPE_CB_START + f]);
            builder
                .when_first_row()
                .assert_zero(local[COL_PIPE_CR_START + f]);
        }

        // 3. Accumulator transitions for Cb and Cr (degree 2).
        let is_blk_end: AB::Expr = per[PER_IS_BLK_END].into();
        let keep_acc = AB::Expr::ONE - is_blk_end.clone();
        let next_px: [[AB::Expr; 3]; 16] = core::array::from_fn(|k| {
            core::array::from_fn(|ch| next[COL_PX_START + k * 3 + ch].into())
        });
        let next_folds = fold_16_pixels_expr(&next_px);
        for f in 0..64 {
            let pc = freq_parity(f);
            let mut rhs_cb = keep_acc.clone() * local[COL_ACC_CB_START + f].into();
            let mut rhs_cr = keep_acc.clone() * local[COL_ACC_CR_START + f].into();
            for ch in 0..3 {
                let c_cb: AB::Expr = per[PER_CB_NEXT_START + f * 3 + ch].into();
                let c_cr: AB::Expr = per[PER_CR_NEXT_START + f * 3 + ch].into();
                rhs_cb += c_cb * next_folds[pc][ch].clone();
                rhs_cr += c_cr * next_folds[pc][ch].clone();
            }
            builder
                .when_transition()
                .assert_zero(AB::Expr::from(next[COL_ACC_CB_START + f]) - rhs_cb);
            builder
                .when_transition()
                .assert_zero(AB::Expr::from(next[COL_ACC_CR_START + f]) - rhs_cr);
        }

        // 4. Pipe shift & reload transitions for Cb and Cr (degree 2).
        for j in 0..60 {
            let exp_cb = is_blk_end.clone() * local[COL_ACC_CB_START + j].into()
                + keep_acc.clone() * local[COL_PIPE_CB_START + j + 4].into();
            let exp_cr = is_blk_end.clone() * local[COL_ACC_CR_START + j].into()
                + keep_acc.clone() * local[COL_PIPE_CR_START + j + 4].into();
            builder
                .when_transition()
                .assert_zero(AB::Expr::from(next[COL_PIPE_CB_START + j]) - exp_cb);
            builder
                .when_transition()
                .assert_zero(AB::Expr::from(next[COL_PIPE_CR_START + j]) - exp_cr);
        }
        for j in 60..64 {
            let diff_cb =
                AB::Expr::from(next[COL_PIPE_CB_START + j]) - local[COL_ACC_CB_START + j].into();
            let diff_cr =
                AB::Expr::from(next[COL_PIPE_CR_START + j]) - local[COL_ACC_CR_START + j].into();
            builder
                .when_transition()
                .assert_zero(is_blk_end.clone() * diff_cb);
            builder
                .when_transition()
                .assert_zero(is_blk_end.clone() * diff_cr);
        }

        // 5. Quantization & remainder checks for Cb and Cr (all degree <= 2).
        let is_drain_expr: AB::Expr = is_drain.into();
        let not_drain = AB::Expr::ONE - is_drain_expr.clone();
        let c14 = Val::from_u32(1 << 14);
        let c15 = Val::from_u32(1 << 15);
        let c16 = Val::from_u32(1 << 16);

        for j in 0..FREQS_PER_ROW {
            let denom: AB::Expr = per[PER_DENOM_START + j].into();
            let q_minus_1: AB::Expr = per[PER_Q_MINUS_1_START + j].into();
            let drain_count = Count::bounded(is_drain_expr.clone(), 1);

            for (pipe_col, qbase, s_per, span_per) in [
                (
                    COL_PIPE_CB_START + j,
                    CHROMA_COL_QUANT_CB_START + j * QUANT_STRIDE,
                    PER_S_CB_START + j,
                    PER_SPAN_CB_START + j,
                ),
                (
                    COL_PIPE_CR_START + j,
                    CHROMA_COL_QUANT_CR_START + j * QUANT_STRIDE,
                    PER_S_CR_START + j,
                    PER_SPAN_CR_START + j,
                ),
            ] {
                let pipe_j = local[pipe_col];
                let q_shifted = local[qbase];
                let r_lo14 = local[qbase + 1];
                let b0 = local[qbase + 2];
                let b1 = local[qbase + 3];
                let r_q = local[qbase + 4];

                builder.assert_zero(not_drain.clone() * pipe_j.into());
                builder.assert_zero(not_drain.clone() * q_shifted.into());
                builder.assert_zero(not_drain.clone() * r_lo14.into());
                builder.assert_zero(not_drain.clone() * b0.into());
                builder.assert_zero(not_drain.clone() * b1.into());
                builder.assert_zero(not_drain.clone() * r_q.into());

                builder.assert_bool(b0);
                builder.assert_bool(b1);

                let s_shifted: AB::Expr = per[s_per].into();
                let rem = AB::Expr::from(r_lo14)
                    + AB::Expr::from(b0) * c14
                    + AB::Expr::from(b1) * c15
                    + AB::Expr::from(r_q) * c16;
                builder.assert_zero(
                    AB::Expr::from(pipe_j) + is_drain_expr.clone() * s_shifted
                        - denom.clone() * q_shifted.into()
                        - rem,
                );

                let span_q: AB::Expr = per[span_per].into();
                builder.push_interaction(
                    BUS_RANGE_BAYER,
                    [AB::Expr::from(r_lo14)],
                    drain_count.clone(),
                );
                builder.push_interaction(
                    BUS_RANGE_BAYER,
                    [AB::Expr::from(q_shifted)],
                    drain_count.clone(),
                );
                builder.push_interaction(
                    BUS_RANGE_BAYER,
                    [span_q - q_shifted.into()],
                    drain_count.clone(),
                );
                builder.push_interaction(BUS_RANGE_REM, [AB::Expr::from(r_q)], drain_count.clone());
                builder.push_interaction(
                    BUS_RANGE_REM,
                    [q_minus_1.clone() - r_q.into()],
                    drain_count.clone(),
                );
            }
        }

        // 6. Pull 16 RGB pixels from DevelopAir on BUS_RGB.
        let neg_fetch: AB::Expr = -AB::Expr::from(is_fetch);
        for k in 0..16 {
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

        // 7. Optionally emit 4 Cb + 4 Cr shifted quantized coefficients on BUS_OUT_HASH.
        if self.emit_output_hash {
            let base_cb: AB::Expr = out_base_cb.into();
            let base_cr: AB::Expr = out_base_cr.into();
            for j in 0..FREQS_PER_ROW {
                let q_cb = local[CHROMA_COL_QUANT_CB_START + j * QUANT_STRIDE];
                let q_cr = local[CHROMA_COL_QUANT_CR_START + j * QUANT_STRIDE];
                builder.push_interaction(
                    BUS_OUT_HASH,
                    [base_cb.clone() + AB::Expr::from_usize(j), q_cb.into()],
                    Count::bounded(is_drain_expr.clone(), 1),
                );
                builder.push_interaction(
                    BUS_OUT_HASH,
                    [base_cr.clone() + AB::Expr::from_usize(j), q_cr.into()],
                    Count::bounded(is_drain_expr.clone(), 1),
                );
            }
        }
    }
}
