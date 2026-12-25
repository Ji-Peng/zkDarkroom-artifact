//! `ToneTableAir`: preprocessed public tone/clamp lookup table from `zkd-dng-core::Table`.
//!
//! Packs [`TONE_LANES`] (`16`) consecutive table entries per row so a `2^18`-entry daylight table
//! occupies only `2^14` (`16,384`) trace rows, cutting fixed LDE and Merkle overhead by `16x`
//! while keeping maximum constraint degree equal to `2`.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::airs::BUS_TONE;
use crate::config::{MIN_TRACE_HEIGHT, Val};

/// Number of tone table entries packed per trace row.
pub const TONE_LANES: usize = 16;

/// Main trace width: `mult[0..TONE_LANES]`.
pub const TONE_MAIN_WIDTH: usize = TONE_LANES;

/// Preprocessed trace width: `[base_t, is_valid, val[0..TONE_LANES]]`.
pub const TONE_PREP_WIDTH: usize = 2 + TONE_LANES;

const PREP_BASE_T: usize = 0;
const PREP_IS_VALID: usize = 1;
const PREP_VAL_START: usize = 2;

/// AIR serving the public nonlinear tone/sRGB table `T[0..N]` on `BUS_TONE`.
#[derive(Debug, Clone)]
pub struct ToneTableAir {
    /// Public table entries `T[t] in 0..=255` (`entries.len()` is a power of two).
    pub entries: Vec<u8>,
}

impl ToneTableAir {
    pub fn new(entries: Vec<u8>) -> Self {
        assert!(
            entries.len().is_power_of_two(),
            "tone table length must be a power of two"
        );
        assert!(
            entries.len() >= TONE_LANES,
            "tone table length ({}) must be >= {TONE_LANES}",
            entries.len()
        );
        Self { entries }
    }

    /// Power-of-two trace height (`>= MIN_TRACE_HEIGHT`).
    pub fn trace_height(&self) -> usize {
        (self.entries.len() / TONE_LANES).max(MIN_TRACE_HEIGHT)
    }

    /// Build the main trace matrix from per-entry lookup multiplicities.
    pub fn generate_trace(&self, mults: &[u32]) -> RowMajorMatrix<Val> {
        assert_eq!(mults.len(), self.entries.len());
        let h = self.trace_height();
        let active_rows = self.entries.len() / TONE_LANES;
        let mut values = Val::zero_vec(h * TONE_MAIN_WIDTH);
        for row in 0..active_rows {
            let base = row * TONE_MAIN_WIDTH;
            let src = row * TONE_LANES;
            for lane in 0..TONE_LANES {
                values[base + lane] = Val::from_u32(mults[src + lane]);
            }
        }
        RowMajorMatrix::new(values, TONE_MAIN_WIDTH)
    }
}

impl BaseAir<Val> for ToneTableAir {
    fn width(&self) -> usize {
        TONE_MAIN_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        let h = self.trace_height();
        let active_rows = self.entries.len() / TONE_LANES;
        let mut values = Val::zero_vec(h * TONE_PREP_WIDTH);
        for row in 0..active_rows {
            let base = row * TONE_PREP_WIDTH;
            let base_t = row * TONE_LANES;
            values[base + PREP_BASE_T] = Val::from_usize(base_t);
            values[base + PREP_IS_VALID] = Val::ONE;
            for lane in 0..TONE_LANES {
                values[base + PREP_VAL_START + lane] = Val::from_u8(self.entries[base_t + lane]);
            }
        }
        Some(RowMajorMatrix::new(values, TONE_PREP_WIDTH))
    }

    fn preprocessed_width(&self) -> usize {
        TONE_PREP_WIDTH
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB> Air<AB> for ToneTableAir
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let mults = {
            let main = builder.main();
            let local = main.current_slice();
            let mut m = [local[0]; TONE_LANES];
            m.copy_from_slice(&local[..TONE_LANES]);
            m
        };
        let (base_t, is_valid, vals) = {
            let prep = builder.preprocessed();
            let local = prep.current_slice();
            let mut v = [local[0]; TONE_LANES];
            v.copy_from_slice(&local[PREP_VAL_START..PREP_VAL_START + TONE_LANES]);
            (local[PREP_BASE_T], local[PREP_IS_VALID], v)
        };

        let invalid = AB::Expr::ONE - is_valid.into();
        let base_t_expr: AB::Expr = base_t.into();

        for lane in 0..TONE_LANES {
            // Inactive padding rows (if table.len() / TONE_LANES < MIN_TRACE_HEIGHT) cannot serve lookups.
            builder.assert_zero(invalid.clone() * mults[lane].into());

            let t_expr = base_t_expr.clone() + AB::Expr::from_usize(lane);
            let neg_mult: AB::Expr = -AB::Expr::from(mults[lane]);
            builder.push_interaction(
                BUS_TONE,
                [t_expr, vals[lane].into()],
                Count::provided(neg_mult),
            );
        }
    }
}
