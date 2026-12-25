//! `BayerInputAir`: committed 14-bit Bayer sensor frame with range check and read multiplicities.
//!
//! Packs [`BAYER_LANES`] (`4`) consecutive Bayer samples per row so `12 MP` (`4000x3000`) occupies
//! `2^22` rows and `30 MP` (`6000x5000`) occupies `2^23` rows, staying well inside BabyBear's
//! `2^24` hiding-FRI trace-height cap while keeping maximum constraint degree equal to `2`.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::airs::{BUS_BAYER, BUS_RANGE_BAYER};
use crate::config::{MIN_TRACE_HEIGHT, Val};

/// Number of consecutive Bayer sensor samples packed per trace row.
pub const BAYER_LANES: usize = 4;

/// Main trace width: `[b_val[0..4], read_mult[0..4]]`.
pub const BAYER_MAIN_WIDTH: usize = 2 * BAYER_LANES;

/// Preprocessed trace width: `[base_idx, is_active[0..4]]`.
pub const BAYER_PREP_WIDTH: usize = 1 + BAYER_LANES;

const PREP_BASE_IDX: usize = 0;
const PREP_ACTIVE_START: usize = 1;

/// AIR committing to the private Bayer sensor samples `(sample_idx, b_val)` where
/// `sample_idx = y * width + x`.
///
/// - Supplies `(base_idx + lane, b_val[lane])` on `BUS_BAYER` with witness multiplicity `-read_mult[lane]`.
/// - Queries `b_val[lane]` on `BUS_RANGE_BAYER` on every active lane to enforce `b_val < 2^bits`.
/// - Inactive lanes (`is_active == 0`) are constrained to `b_val == 0` and `read_mult == 0`.
#[derive(Debug, Clone)]
pub struct BayerInputAir {
    pub width: usize,
    pub height: usize,
}

impl BayerInputAir {
    pub const fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }

    /// Power-of-two trace height (`>= MIN_TRACE_HEIGHT`).
    pub fn trace_height(&self) -> usize {
        (self.width * self.height)
            .div_ceil(BAYER_LANES)
            .max(MIN_TRACE_HEIGHT)
            .next_power_of_two()
    }

    /// Build the main trace matrix from raw Bayer samples and per-sample read counts.
    pub fn generate_trace(&self, samples: &[u16], read_counts: &[u32]) -> RowMajorMatrix<Val> {
        let num_samples = self.width * self.height;
        assert_eq!(samples.len(), num_samples);
        assert_eq!(read_counts.len(), num_samples);

        let h = self.trace_height();
        let mut values = Val::zero_vec(h * BAYER_MAIN_WIDTH);
        for row in 0..h {
            let base = row * BAYER_MAIN_WIDTH;
            let src = row * BAYER_LANES;
            for lane in 0..BAYER_LANES {
                let idx = src + lane;
                if idx < num_samples {
                    values[base + lane] = Val::from_u16(samples[idx]);
                    values[base + BAYER_LANES + lane] = Val::from_u32(read_counts[idx]);
                }
            }
        }
        RowMajorMatrix::new(values, BAYER_MAIN_WIDTH)
    }
}

impl BaseAir<Val> for BayerInputAir {
    fn width(&self) -> usize {
        BAYER_MAIN_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        let num_samples = self.width * self.height;
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * BAYER_PREP_WIDTH);
        for row in 0..h {
            let base = row * BAYER_PREP_WIDTH;
            let src = row * BAYER_LANES;
            values[base + PREP_BASE_IDX] = Val::from_usize(src);
            for lane in 0..BAYER_LANES {
                if src + lane < num_samples {
                    values[base + PREP_ACTIVE_START + lane] = Val::ONE;
                }
            }
        }
        Some(RowMajorMatrix::new(values, BAYER_PREP_WIDTH))
    }

    fn preprocessed_width(&self) -> usize {
        BAYER_PREP_WIDTH
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB> Air<AB> for BayerInputAir
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let (b_vals, read_mults) = {
            let main = builder.main();
            let local = main.current_slice();
            let b: [AB::Var; BAYER_LANES] = core::array::from_fn(|l| local[l]);
            let m: [AB::Var; BAYER_LANES] = core::array::from_fn(|l| local[BAYER_LANES + l]);
            (b, m)
        };
        let (base_idx, is_active) = {
            let prep = builder.preprocessed();
            let local = prep.current_slice();
            let act: [AB::Var; BAYER_LANES] =
                core::array::from_fn(|l| local[PREP_ACTIVE_START + l]);
            (local[PREP_BASE_IDX], act)
        };

        let base_expr: AB::Expr = base_idx.into();
        for lane in 0..BAYER_LANES {
            let b_val: AB::Expr = b_vals[lane].into();
            let mult: AB::Expr = read_mults[lane].into();
            let active: AB::Expr = is_active[lane].into();
            let inactive = AB::Expr::ONE - active.clone();

            // Inactive padding lanes must stay zeroed so they cannot serve bus lookups.
            builder.assert_zero(inactive.clone() * b_val.clone());
            builder.assert_zero(inactive * mult.clone());

            // Provide sensor samples to DevelopAir using linear index `y * width + x`.
            let sample_idx = base_expr.clone() + AB::Expr::from_usize(lane);
            builder.push_interaction(BUS_BAYER, [sample_idx, b_val.clone()], Count::provided(-mult));

            // Enforce 0 <= b_val < 2^bits on every active sample.
            builder.push_interaction(BUS_RANGE_BAYER, [b_val], Count::bounded(active, 1));
        }
    }
}
