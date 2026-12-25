//! `RangeTableAir`: shared power-of-two range check table for 14-bit Bayer/DCT values and
//! 10-bit remainder/quantizer values.
//!
//! Packs [`RANGE_LANES`] (`4`) consecutive values per row so `[0, 2^14)` occupies only `4,096`
//! rows (`2^12`) while keeping maximum constraint degree equal to `2`.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::airs::{BUS_RANGE_BAYER, BUS_RANGE_REM};
use crate::config::Val;

/// Total number of integer values covered (`[0, 16384)`).
pub const RANGE_TABLE_SIZE: usize = 1 << 14;

/// Number of consecutive values packed per trace row.
pub const RANGE_LANES: usize = 4;

/// Trace height (`16,384 / 4 = 4,096` rows).
pub const RANGE_TABLE_HEIGHT: usize = RANGE_TABLE_SIZE / RANGE_LANES;

/// Main trace width: `mult_bayer[0..4]` + `mult_rem[0..4]`.
pub const RANGE_MAIN_WIDTH: usize = 2 * RANGE_LANES;

/// Preprocessed trace width: `[base_val, in_bayer[0..4], in_rem[0..4]]`.
pub const RANGE_PREP_WIDTH: usize = 1 + 2 * RANGE_LANES;

const PREP_BASE_VAL: usize = 0;
const PREP_IN_BAYER_START: usize = 1;
const PREP_IN_REM_START: usize = 1 + RANGE_LANES;

/// Shared range-check table AIR enforcing:
/// - `BUS_RANGE_BAYER`: `v in [0, 2^bayer_bits)` (14-bit Bayer samples and DCT 14-bit limbs)
/// - `BUS_RANGE_REM`: `v in [0, 2^rem_shift)` (10-bit ISP remainders and DCT quotient remainders)
#[derive(Debug, Clone, Copy)]
pub struct RangeTableAir {
    pub bayer_bits: u8,
    pub rem_shift: u8,
}

impl RangeTableAir {
    pub fn new(bayer_bits: u8, rem_shift: u8) -> Self {
        assert!((1..=14).contains(&bayer_bits));
        assert!(rem_shift <= 14);
        Self {
            bayer_bits,
            rem_shift,
        }
    }

    pub const fn trace_height(&self) -> usize {
        RANGE_TABLE_HEIGHT
    }

    /// Build the main trace matrix from the 14-bit and remainder-range histograms.
    pub fn generate_trace(&self, mult_bayer: &[u32], mult_rem: &[u32]) -> RowMajorMatrix<Val> {
        assert_eq!(mult_bayer.len(), RANGE_TABLE_SIZE);
        assert_eq!(mult_rem.len(), RANGE_TABLE_SIZE);
        let mut values = Val::zero_vec(RANGE_TABLE_HEIGHT * RANGE_MAIN_WIDTH);
        for row in 0..RANGE_TABLE_HEIGHT {
            let base = row * RANGE_MAIN_WIDTH;
            let src = row * RANGE_LANES;
            for lane in 0..RANGE_LANES {
                values[base + lane] = Val::from_u32(mult_bayer[src + lane]);
                values[base + RANGE_LANES + lane] = Val::from_u32(mult_rem[src + lane]);
            }
        }
        RowMajorMatrix::new(values, RANGE_MAIN_WIDTH)
    }
}

impl BaseAir<Val> for RangeTableAir {
    fn width(&self) -> usize {
        RANGE_MAIN_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        let bayer_limit = 1usize << self.bayer_bits;
        let rem_limit = 1usize << self.rem_shift;
        let mut values = Val::zero_vec(RANGE_TABLE_HEIGHT * RANGE_PREP_WIDTH);
        for row in 0..RANGE_TABLE_HEIGHT {
            let base = row * RANGE_PREP_WIDTH;
            let base_v = row * RANGE_LANES;
            values[base + PREP_BASE_VAL] = Val::from_usize(base_v);
            for lane in 0..RANGE_LANES {
                let v = base_v + lane;
                values[base + PREP_IN_BAYER_START + lane] =
                    if v < bayer_limit { Val::ONE } else { Val::ZERO };
                values[base + PREP_IN_REM_START + lane] =
                    if v < rem_limit { Val::ONE } else { Val::ZERO };
            }
        }
        Some(RowMajorMatrix::new(values, RANGE_PREP_WIDTH))
    }

    fn preprocessed_width(&self) -> usize {
        RANGE_PREP_WIDTH
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB> Air<AB> for RangeTableAir
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let (mult_bayer, mult_rem) = {
            let main = builder.main();
            let local = main.current_slice();
            let mut mb = [local[0]; RANGE_LANES];
            let mut mr = [local[0]; RANGE_LANES];
            mb.copy_from_slice(&local[..RANGE_LANES]);
            mr.copy_from_slice(&local[RANGE_LANES..2 * RANGE_LANES]);
            (mb, mr)
        };
        let (base_val, in_bayer, in_rem) = {
            let prep = builder.preprocessed();
            let local = prep.current_slice();
            let mut ib = [local[0]; RANGE_LANES];
            let mut ir = [local[0]; RANGE_LANES];
            ib.copy_from_slice(&local[PREP_IN_BAYER_START..PREP_IN_BAYER_START + RANGE_LANES]);
            ir.copy_from_slice(&local[PREP_IN_REM_START..PREP_IN_REM_START + RANGE_LANES]);
            (local[PREP_BASE_VAL], ib, ir)
        };

        let base_expr: AB::Expr = base_val.into();

        for lane in 0..RANGE_LANES {
            builder.assert_zero((AB::Expr::ONE - in_bayer[lane].into()) * mult_bayer[lane].into());
            builder.assert_zero((AB::Expr::ONE - in_rem[lane].into()) * mult_rem[lane].into());

            let val_expr = base_expr.clone() + AB::Expr::from_usize(lane);
            let neg_bayer: AB::Expr = -AB::Expr::from(mult_bayer[lane]);
            let neg_rem: AB::Expr = -AB::Expr::from(mult_rem[lane]);

            builder.push_interaction(
                BUS_RANGE_BAYER,
                [val_expr.clone()],
                Count::provided(neg_bayer),
            );
            builder.push_interaction(BUS_RANGE_REM, [val_expr], Count::provided(neg_rem));
        }
    }
}
