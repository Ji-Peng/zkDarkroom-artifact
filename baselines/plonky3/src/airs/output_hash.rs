//! `OutputHashAir`: degree-2 width-16 BabyBear Poseidon2 overwrite sponge hashing the
//! developed output elements into 8 public field elements.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_baby_bear::{
    BABYBEAR_POSEIDON2_HALF_FULL_ROUNDS, BABYBEAR_POSEIDON2_PARTIAL_ROUNDS_16,
    BABYBEAR_POSEIDON2_RC_16_EXTERNAL_FINAL, BABYBEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL,
    BABYBEAR_POSEIDON2_RC_16_INTERNAL, GenericPoseidon2LinearLayersBabyBear,
};
use p3_field::PrimeCharacteristicRing;
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use p3_poseidon2::GenericPoseidon2LinearLayers;

use crate::airs::BUS_OUT_HASH;
use crate::config::Val;
use crate::statement::{output_hash_height, pack_rgb_pixel};

const WIDTH: usize = 16;
const RATE: usize = 8;
const HALF_FULL: usize = BABYBEAR_POSEIDON2_HALF_FULL_ROUNDS;
const PARTIAL: usize = BABYBEAR_POSEIDON2_PARTIAL_ROUNDS_16;

// Degree-2 decomposition of BabyBear's x^7 S-box:
//   x2 = x * x,  x3 = x2 * x,  x4 = x2 * x2,  x7 = x3 * x4.
// Each full round stores `[x2[16], x3[16], x4[16], post[16]]` (64 cols).
// Each partial round stores `[x2, x3, x4, post_sbox]` (4 cols).
const FULL_ROUND_STRIDE: usize = 4 * WIDTH;
const PARTIAL_ROUND_STRIDE: usize = 4;

const OFF_INPUTS: usize = 0;
const OFF_BEG_FULL: usize = OFF_INPUTS + WIDTH; // 16
const OFF_PARTIAL: usize = OFF_BEG_FULL + HALF_FULL * FULL_ROUND_STRIDE; // 272
const OFF_END_FULL: usize = OFF_PARTIAL + PARTIAL * PARTIAL_ROUND_STRIDE; // 324

/// Main trace width: `16 + 4*64 + 13*4 + 4*64 = 580` columns, max constraint degree `2`.
pub const HASH_MAIN_WIDTH: usize = OFF_END_FULL + HALF_FULL * FULL_ROUND_STRIDE;

/// Preprocessed trace width: `[base_idx, is_active_0..is_active_7]`.
pub const HASH_PREP_WIDTH: usize = 1 + RATE;

/// Number of public values exposed by `OutputHashAir` (8-element Poseidon2-16 digest ~ 247 bits).
pub const HASH_NUM_PUBLIC_VALUES: usize = RATE;

#[inline]
const fn col_beg_x2(round: usize, i: usize) -> usize {
    OFF_BEG_FULL + round * FULL_ROUND_STRIDE + i
}

#[inline]
const fn col_beg_x3(round: usize, i: usize) -> usize {
    OFF_BEG_FULL + round * FULL_ROUND_STRIDE + WIDTH + i
}

#[inline]
const fn col_beg_x4(round: usize, i: usize) -> usize {
    OFF_BEG_FULL + round * FULL_ROUND_STRIDE + 2 * WIDTH + i
}

#[inline]
const fn col_beg_post(round: usize, i: usize) -> usize {
    OFF_BEG_FULL + round * FULL_ROUND_STRIDE + 3 * WIDTH + i
}

#[inline]
const fn col_part_x2(round: usize) -> usize {
    OFF_PARTIAL + round * PARTIAL_ROUND_STRIDE
}

#[inline]
const fn col_part_x3(round: usize) -> usize {
    OFF_PARTIAL + round * PARTIAL_ROUND_STRIDE + 1
}

#[inline]
const fn col_part_x4(round: usize) -> usize {
    OFF_PARTIAL + round * PARTIAL_ROUND_STRIDE + 2
}

#[inline]
const fn col_part_post(round: usize) -> usize {
    OFF_PARTIAL + round * PARTIAL_ROUND_STRIDE + 3
}

#[inline]
const fn col_end_x2(round: usize, i: usize) -> usize {
    OFF_END_FULL + round * FULL_ROUND_STRIDE + i
}

#[inline]
const fn col_end_x3(round: usize, i: usize) -> usize {
    OFF_END_FULL + round * FULL_ROUND_STRIDE + WIDTH + i
}

#[inline]
const fn col_end_x4(round: usize, i: usize) -> usize {
    OFF_END_FULL + round * FULL_ROUND_STRIDE + 2 * WIDTH + i
}

#[inline]
const fn col_end_post(round: usize, i: usize) -> usize {
    OFF_END_FULL + round * FULL_ROUND_STRIDE + 3 * WIDTH + i
}

/// Degree-2 BabyBear Poseidon2-16 overwrite sponge AIR receiving 8 elements per row on
/// `BUS_OUT_HASH` and exposing the 8-element sponge digest as public values.
#[derive(Debug, Clone, Copy)]
pub struct OutputHashAir {
    pub num_pixels: usize,
}

impl OutputHashAir {
    pub const fn new(num_pixels: usize) -> Self {
        Self { num_pixels }
    }

    pub fn trace_height(&self) -> usize {
        output_hash_height(self.num_pixels)
    }

    /// Generate the Poseidon2-16 sponge trace for an arbitrary sequence of `num_elems` field elements.
    pub fn generate_trace_elems(&self, elems: &[Val]) -> (RowMajorMatrix<Val>, [Val; RATE]) {
        assert_eq!(elems.len(), self.num_pixels);
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * HASH_MAIN_WIDTH);
        let mut capacity = [Val::ZERO; RATE];

        for row in 0..h {
            let base = row * HASH_MAIN_WIDTH;
            let mut state = [Val::ZERO; WIDTH];

            for lane in 0..RATE {
                let idx = row * RATE + lane;
                let v = if idx < self.num_pixels {
                    elems[idx]
                } else {
                    Val::ZERO
                };
                state[lane] = v;
                values[base + OFF_INPUTS + lane] = v;
            }
            for lane in 0..RATE {
                state[RATE + lane] = capacity[lane];
                values[base + OFF_INPUTS + RATE + lane] = capacity[lane];
            }

            GenericPoseidon2LinearLayersBabyBear::external_linear_layer(&mut state);

            for (r, rc) in BABYBEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL
                .iter()
                .enumerate()
            {
                for i in 0..WIDTH {
                    let x = state[i] + rc[i];
                    let x2 = x * x;
                    let x3 = x2 * x;
                    let x4 = x2 * x2;
                    values[base + col_beg_x2(r, i)] = x2;
                    values[base + col_beg_x3(r, i)] = x3;
                    values[base + col_beg_x4(r, i)] = x4;
                    state[i] = x3 * x4;
                }
                GenericPoseidon2LinearLayersBabyBear::external_linear_layer(&mut state);
                for (i, &s) in state.iter().enumerate() {
                    values[base + col_beg_post(r, i)] = s;
                }
            }

            for (r, &rc) in BABYBEAR_POSEIDON2_RC_16_INTERNAL.iter().enumerate() {
                let x = state[0] + rc;
                let x2 = x * x;
                let x3 = x2 * x;
                let x4 = x2 * x2;
                let x7 = x3 * x4;
                values[base + col_part_x2(r)] = x2;
                values[base + col_part_x3(r)] = x3;
                values[base + col_part_x4(r)] = x4;
                values[base + col_part_post(r)] = x7;
                state[0] = x7;
                GenericPoseidon2LinearLayersBabyBear::internal_linear_layer(&mut state);
            }

            for (r, rc) in BABYBEAR_POSEIDON2_RC_16_EXTERNAL_FINAL.iter().enumerate() {
                for i in 0..WIDTH {
                    let x = state[i] + rc[i];
                    let x2 = x * x;
                    let x3 = x2 * x;
                    let x4 = x2 * x2;
                    values[base + col_end_x2(r, i)] = x2;
                    values[base + col_end_x3(r, i)] = x3;
                    values[base + col_end_x4(r, i)] = x4;
                    state[i] = x3 * x4;
                }
                GenericPoseidon2LinearLayersBabyBear::external_linear_layer(&mut state);
                for (i, &s) in state.iter().enumerate() {
                    values[base + col_end_post(r, i)] = s;
                }
            }

            capacity.copy_from_slice(&state[RATE..WIDTH]);
        }

        let last_base = (h - 1) * HASH_MAIN_WIDTH;
        let mut digest = [Val::ZERO; RATE];
        for (i, slot) in digest.iter_mut().enumerate() {
            *slot = values[last_base + col_end_post(HALF_FULL - 1, i)];
        }
        (RowMajorMatrix::new(values, HASH_MAIN_WIDTH), digest)
    }

    /// Generate the Poseidon2-16 sponge trace for packed interleaved RGB bytes.
    pub fn generate_trace(&self, rgb: &[u8]) -> (RowMajorMatrix<Val>, [Val; RATE]) {
        assert_eq!(rgb.len(), self.num_pixels * 3);
        let elems: Vec<Val> = (0..self.num_pixels)
            .map(|p| {
                let b = p * 3;
                Val::from_u32(pack_rgb_pixel(rgb[b], rgb[b + 1], rgb[b + 2]))
            })
            .collect();
        self.generate_trace_elems(&elems)
    }
}

impl BaseAir<Val> for OutputHashAir {
    fn width(&self) -> usize {
        HASH_MAIN_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<Val>> {
        let h = self.trace_height();
        let mut values = Val::zero_vec(h * HASH_PREP_WIDTH);
        for row in 0..h {
            let base = row * HASH_PREP_WIDTH;
            let row_pix = row * RATE;
            values[base] = Val::from_usize(row_pix);
            for lane in 0..RATE {
                values[base + 1 + lane] = if row_pix + lane < self.num_pixels {
                    Val::ONE
                } else {
                    Val::ZERO
                };
            }
        }
        Some(RowMajorMatrix::new(values, HASH_PREP_WIDTH))
    }

    fn preprocessed_width(&self) -> usize {
        HASH_PREP_WIDTH
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        // Transition checks next.inputs[8..16] == local.end_post[3][8..16].
        (RATE..WIDTH).collect()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn num_public_values(&self) -> usize {
        HASH_NUM_PUBLIC_VALUES
    }
}

impl<AB> Air<AB> for OutputHashAir
where
    AB: AirBuilder<F = Val> + InteractionBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let (local, next_cap) = {
            let main = builder.main();
            let cur = main.current_slice();
            let nxt = main.next_slice();
            let mut l = [cur[0]; HASH_MAIN_WIDTH];
            l.copy_from_slice(cur);
            let mut nc = [nxt[0]; RATE];
            nc.copy_from_slice(&nxt[RATE..WIDTH]);
            (l, nc)
        };
        let (base_idx, is_active) = {
            let prep = builder.preprocessed();
            let cur = prep.current_slice();
            let mut act = [cur[0]; RATE];
            act.copy_from_slice(&cur[1..1 + RATE]);
            (cur[0], act)
        };
        let pub_digest = {
            let pv = builder.public_values();
            let mut d = [pv[0]; RATE];
            d.copy_from_slice(&pv[..RATE]);
            d
        };

        // 1. First row initializes capacity lanes to zero (degree 1).
        for lane in 0..RATE {
            builder
                .when_first_row()
                .assert_zero(local[OFF_INPUTS + RATE + lane]);
        }

        // 2. Inactive rate lanes are zeroed (degree 2).
        for lane in 0..RATE {
            let inactive = AB::Expr::ONE - is_active[lane].into();
            builder.assert_zero(inactive * local[OFF_INPUTS + lane].into());
        }

        // 3. Poseidon2-16 permutation constraints (all degree <= 2).
        let mut state: [AB::Expr; WIDTH] = core::array::from_fn(|i| local[OFF_INPUTS + i].into());
        GenericPoseidon2LinearLayersBabyBear::external_linear_layer(&mut state);

        for (r, rc) in BABYBEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL
            .iter()
            .enumerate()
        {
            for i in 0..WIDTH {
                let x = state[i].clone() + AB::Expr::from(rc[i]);
                let x2 = local[col_beg_x2(r, i)];
                let x3 = local[col_beg_x3(r, i)];
                let x4 = local[col_beg_x4(r, i)];
                builder.assert_eq(x2, x.clone() * x.clone());
                builder.assert_eq(x3, AB::Expr::from(x2) * x);
                builder.assert_eq(x4, AB::Expr::from(x2) * AB::Expr::from(x2));
                state[i] = AB::Expr::from(x3) * AB::Expr::from(x4);
            }
            GenericPoseidon2LinearLayersBabyBear::external_linear_layer(&mut state);
            for (i, st) in state.iter_mut().enumerate() {
                let post = local[col_beg_post(r, i)];
                builder.assert_eq(st.clone(), post);
                *st = post.into();
            }
        }

        for (r, &rc) in BABYBEAR_POSEIDON2_RC_16_INTERNAL.iter().enumerate() {
            let x = state[0].clone() + AB::Expr::from(rc);
            let x2 = local[col_part_x2(r)];
            let x3 = local[col_part_x3(r)];
            let x4 = local[col_part_x4(r)];
            let post_sbox = local[col_part_post(r)];
            builder.assert_eq(x2, x.clone() * x.clone());
            builder.assert_eq(x3, AB::Expr::from(x2) * x);
            builder.assert_eq(x4, AB::Expr::from(x2) * AB::Expr::from(x2));
            builder.assert_eq(post_sbox, AB::Expr::from(x3) * AB::Expr::from(x4));
            state[0] = post_sbox.into();
            GenericPoseidon2LinearLayersBabyBear::internal_linear_layer(&mut state);
        }

        for (r, rc) in BABYBEAR_POSEIDON2_RC_16_EXTERNAL_FINAL.iter().enumerate() {
            for i in 0..WIDTH {
                let x = state[i].clone() + AB::Expr::from(rc[i]);
                let x2 = local[col_end_x2(r, i)];
                let x3 = local[col_end_x3(r, i)];
                let x4 = local[col_end_x4(r, i)];
                builder.assert_eq(x2, x.clone() * x.clone());
                builder.assert_eq(x3, AB::Expr::from(x2) * x);
                builder.assert_eq(x4, AB::Expr::from(x2) * AB::Expr::from(x2));
                state[i] = AB::Expr::from(x3) * AB::Expr::from(x4);
            }
            GenericPoseidon2LinearLayersBabyBear::external_linear_layer(&mut state);
            for (i, st) in state.iter_mut().enumerate() {
                let post = local[col_end_post(r, i)];
                builder.assert_eq(st.clone(), post);
                *st = post.into();
            }
        }

        // 4. Chain capacity across rows (degree 1).
        for lane in 0..RATE {
            let out_cap = local[col_end_post(HALF_FULL - 1, RATE + lane)];
            builder.when_transition().assert_eq(next_cap[lane], out_cap);
        }

        // 5. Bind final row output rate lanes to the 8 public digest values (degree 1).
        for lane in 0..RATE {
            let out_rate = local[col_end_post(HALF_FULL - 1, lane)];
            builder
                .when_last_row()
                .assert_eq(out_rate, pub_digest[lane]);
        }

        // 6. Receive 8 output elements from the producing AIR(s) on BUS_OUT_HASH.
        let base_expr: AB::Expr = base_idx.into();
        for lane in 0..RATE {
            let pix_idx = base_expr.clone() + AB::Expr::from_usize(lane);
            let neg_active: AB::Expr = -AB::Expr::from(is_active[lane]);
            builder.push_interaction(
                BUS_OUT_HASH,
                [pix_idx, local[OFF_INPUTS + lane].into()],
                Count::bounded(neg_active, 1),
            );
        }
    }
}
