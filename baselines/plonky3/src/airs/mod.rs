//! Multi-AIR circuit definitions for Hop 1 (RAW development + optional uplink DCT and output hash).

pub mod bayer;
pub mod dct_chroma;
pub mod dct_luma;
pub mod develop;
pub mod output_hash;
pub mod range;
pub mod tone;

use std::borrow::Cow;

use p3_air::{Air, AirBuilder, BaseAir};
use p3_lookup::InteractionBuilder;
use p3_matrix::dense::RowMajorMatrix;

use crate::config::Val;

pub use bayer::{BAYER_LANES, BAYER_MAIN_WIDTH, BayerInputAir};
pub use dct_chroma::{
    CHROMA_COL_QUANT_CB_START, CHROMA_COL_QUANT_CR_START, CHROMA_MAIN_WIDTH, DctChromaAir,
    DctChromaWitness,
};
pub use dct_luma::{DctLumaAir, DctLumaWitness, LUMA_COL_QUANT_START, LUMA_MAIN_WIDTH};
pub use develop::{DevelopAir, DevelopWitness};
pub use output_hash::OutputHashAir;
pub use range::RangeTableAir;
pub use tone::ToneTableAir;

/// Cross-AIR LogUp bus connecting `BayerInputAir` (provider) and `DevelopAir` (reader).
pub const BUS_BAYER: &str = "bayer";
/// Cross-AIR LogUp bus connecting `RangeTableAir` (provider) to 14-bit range queries.
pub const BUS_RANGE_BAYER: &str = "range_bayer";
/// Cross-AIR LogUp bus connecting `RangeTableAir` (provider) to 10-bit remainder/quantizer queries.
pub const BUS_RANGE_REM: &str = "range_rem";
/// Cross-AIR LogUp bus connecting `ToneTableAir` (provider) and `DevelopAir` (tone lookup).
pub const BUS_TONE: &str = "tone";
/// Cross-AIR LogUp bus connecting `DevelopAir` (sender) to `DctLumaAir` and `DctChromaAir` (`[idx, r, g, b]`).
pub const BUS_RGB: &str = "rgb";
/// Cross-AIR LogUp bus connecting the terminal producer to optional `OutputHashAir` (`[idx, elem]`).
pub const BUS_OUT_HASH: &str = "out_hash";

/// Heterogeneous AIR enum batched in a single `p3-batch-stark` proof.
#[derive(Debug, Clone)]
pub enum Hop1Air {
    Bayer(BayerInputAir),
    Develop(Box<DevelopAir>),
    Tone(ToneTableAir),
    Range(RangeTableAir),
    DctLuma(Box<DctLumaAir>),
    DctChroma(Box<DctChromaAir>),
    OutputHash(OutputHashAir),
}

impl Hop1Air {
    /// Power-of-two base trace height (before ZK doubling).
    pub fn trace_height(&self) -> usize {
        match self {
            Self::Bayer(a) => a.trace_height(),
            Self::Develop(a) => a.trace_height(),
            Self::Tone(a) => a.trace_height(),
            Self::Range(a) => a.trace_height(),
            Self::DctLuma(a) => a.trace_height(),
            Self::DctChroma(a) => a.trace_height(),
            Self::OutputHash(a) => a.trace_height(),
        }
    }
}

impl BaseAir<Val> for Hop1Air {
    fn width(&self) -> usize {
        match self {
            Self::Bayer(a) => a.width(),
            Self::Develop(a) => a.width(),
            Self::Tone(a) => a.width(),
            Self::Range(a) => a.width(),
            Self::DctLuma(a) => a.width(),
            Self::DctChroma(a) => a.width(),
            Self::OutputHash(a) => a.width(),
        }
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        match self {
            Self::Bayer(a) => a.preprocessed_trace(),
            Self::Develop(a) => a.preprocessed_trace(),
            Self::Tone(a) => a.preprocessed_trace(),
            Self::Range(a) => a.preprocessed_trace(),
            Self::DctLuma(a) => a.preprocessed_trace(),
            Self::DctChroma(a) => a.preprocessed_trace(),
            Self::OutputHash(a) => a.preprocessed_trace(),
        }
    }

    fn preprocessed_width(&self) -> usize {
        match self {
            Self::Bayer(a) => a.preprocessed_width(),
            Self::Develop(a) => a.preprocessed_width(),
            Self::Tone(a) => a.preprocessed_width(),
            Self::Range(a) => a.preprocessed_width(),
            Self::DctLuma(a) => a.preprocessed_width(),
            Self::DctChroma(a) => a.preprocessed_width(),
            Self::OutputHash(a) => a.preprocessed_width(),
        }
    }

    fn num_periodic_columns(&self) -> usize {
        match self {
            Self::Bayer(a) => a.num_periodic_columns(),
            Self::Develop(a) => a.num_periodic_columns(),
            Self::Tone(a) => a.num_periodic_columns(),
            Self::Range(a) => a.num_periodic_columns(),
            Self::DctLuma(a) => a.num_periodic_columns(),
            Self::DctChroma(a) => a.num_periodic_columns(),
            Self::OutputHash(a) => a.num_periodic_columns(),
        }
    }

    fn periodic_columns(&self) -> Cow<'_, [Vec<Val>]> {
        match self {
            Self::Bayer(a) => a.periodic_columns(),
            Self::Develop(a) => a.periodic_columns(),
            Self::Tone(a) => a.periodic_columns(),
            Self::Range(a) => a.periodic_columns(),
            Self::DctLuma(a) => a.periodic_columns(),
            Self::DctChroma(a) => a.periodic_columns(),
            Self::OutputHash(a) => a.periodic_columns(),
        }
    }

    fn periodic_periods(&self) -> Vec<usize> {
        match self {
            Self::Bayer(a) => a.periodic_periods(),
            Self::Develop(a) => a.periodic_periods(),
            Self::Tone(a) => a.periodic_periods(),
            Self::Range(a) => a.periodic_periods(),
            Self::DctLuma(a) => a.periodic_periods(),
            Self::DctChroma(a) => a.periodic_periods(),
            Self::OutputHash(a) => a.periodic_periods(),
        }
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        match self {
            Self::Bayer(a) => a.main_next_row_columns(),
            Self::Develop(a) => a.main_next_row_columns(),
            Self::Tone(a) => a.main_next_row_columns(),
            Self::Range(a) => a.main_next_row_columns(),
            Self::DctLuma(a) => a.main_next_row_columns(),
            Self::DctChroma(a) => a.main_next_row_columns(),
            Self::OutputHash(a) => a.main_next_row_columns(),
        }
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        match self {
            Self::Bayer(a) => a.preprocessed_next_row_columns(),
            Self::Develop(a) => a.preprocessed_next_row_columns(),
            Self::Tone(a) => a.preprocessed_next_row_columns(),
            Self::Range(a) => a.preprocessed_next_row_columns(),
            Self::DctLuma(a) => a.preprocessed_next_row_columns(),
            Self::DctChroma(a) => a.preprocessed_next_row_columns(),
            Self::OutputHash(a) => a.preprocessed_next_row_columns(),
        }
    }

    fn num_public_values(&self) -> usize {
        match self {
            Self::Bayer(a) => a.num_public_values(),
            Self::Develop(a) => a.num_public_values(),
            Self::Tone(a) => a.num_public_values(),
            Self::Range(a) => a.num_public_values(),
            Self::DctLuma(a) => a.num_public_values(),
            Self::DctChroma(a) => a.num_public_values(),
            Self::OutputHash(a) => a.num_public_values(),
        }
    }
}

impl<AB> Air<AB> for Hop1Air
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        match self {
            Self::Bayer(a) => a.eval(builder),
            Self::Develop(a) => a.eval(builder),
            Self::Tone(a) => a.eval(builder),
            Self::Range(a) => a.eval(builder),
            Self::DctLuma(a) => a.eval(builder),
            Self::DctChroma(a) => a.eval(builder),
            Self::OutputHash(a) => a.eval(builder),
        }
    }
}
