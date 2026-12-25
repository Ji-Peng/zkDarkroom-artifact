//! Libjpeg "islow" accurate integer 8x8 forward DCT (`jfdctint.c`) and quantization
//! (`jcdctmgr.c::forward_DCT`).
//!
//! Every fixed-point constant (`CONST_BITS = 13`, `PASS1_BITS = 2`), pass order (rows then
//! columns), rounding shift `DESCALE(x, n) = (x + (1 << (n - 1))) >> n`, and quantization
//! rounding rule matches IJG libjpeg / libjpeg-turbo.
//!
//! # Quantization Rounding Rule
//!
//! For DCT output `d` (scaled by 8 relative to the orthonormal DCT) and 8-bit quantization
//! factor `Q in [1, 255]`, let `divisor = 8 * Q` (always an even positive integer).
//! Quantization rounds `d / divisor` to nearest integer with **ties away from zero**:
//!
//! - If `d >= 0`: `q = (d + 4 * Q) / (8 * Q)` (integer floor division).
//! - If `d < 0`:  `q = -((-d + 4 * Q) / (8 * Q))`.
//!
//! Equivalently, `q` is the unique integer satisfying:
//! - When `q > 0`:  `8*Q*q - 4*Q <= d <= 8*Q*q + 4*Q - 1`
//! - When `q == 0`: `-4*Q + 1    <= d <= 4*Q - 1`
//! - When `q < 0`:  `8*Q*q - 4*Q + 1 <= d <= 8*Q*q + 4*Q`

use crate::idct::{
    CONST_BITS, FIX_0_298631336, FIX_0_390180644, FIX_0_541196100, FIX_0_765366865,
    FIX_0_899976223, FIX_1_175875602, FIX_1_501321110, FIX_1_847759065, FIX_1_961570560,
    FIX_2_053119869, FIX_2_562915447, FIX_3_072711026, PASS1_BITS, ZIGZAG_TO_NATURAL, descale,
};

/// One-dimensional 8-point `islow` forward DCT Pass 1 (rows), matching `jfdctint.c`.
///
/// Inputs are level-shifted samples `x[i] in [-128, 127]`.
/// Outputs `out[0]` and `out[4]` are left-shifted by `PASS1_BITS = 2` (exact multiples of 4),
/// and the remaining six outputs are descaled by `CONST_BITS - PASS1_BITS = 11`.
/// Every output lies in `[-4096, 4064]` (fits in signed 13-bit `[-4096, 4095]`).
#[inline]
pub fn fdct_1d_pass1(x: [i64; 8]) -> [i64; 8] {
    const SHIFT: u32 = CONST_BITS - PASS1_BITS; // 11

    let tmp0 = x[0] + x[7];
    let tmp7 = x[0] - x[7];
    let tmp1 = x[1] + x[6];
    let tmp6 = x[1] - x[6];
    let tmp2 = x[2] + x[5];
    let tmp5 = x[2] - x[5];
    let tmp3 = x[3] + x[4];
    let tmp4 = x[3] - x[4];

    // Even part.
    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let out0 = (tmp10 + tmp11) << PASS1_BITS;
    let out4 = (tmp10 - tmp11) << PASS1_BITS;

    let z1 = (tmp12 + tmp13) * FIX_0_541196100;
    let out2 = descale(z1 + tmp13 * FIX_0_765366865, SHIFT);
    let out6 = descale(z1 + tmp12 * (-FIX_1_847759065), SHIFT);

    // Odd part.
    let z1 = tmp4 + tmp7;
    let z2 = tmp5 + tmp6;
    let z3 = tmp4 + tmp6;
    let z4 = tmp5 + tmp7;
    let z5 = (z3 + z4) * FIX_1_175875602;

    let t4 = tmp4 * FIX_0_298631336;
    let t5 = tmp5 * FIX_2_053119869;
    let t6 = tmp6 * FIX_3_072711026;
    let t7 = tmp7 * FIX_1_501321110;

    let z1 = z1 * (-FIX_0_899976223);
    let z2 = z2 * (-FIX_2_562915447);
    let z3 = z3 * (-FIX_1_961570560) + z5;
    let z4 = z4 * (-FIX_0_390180644) + z5;

    let out7 = descale(t4 + z1 + z3, SHIFT);
    let out5 = descale(t5 + z2 + z4, SHIFT);
    let out3 = descale(t6 + z2 + z3, SHIFT);
    let out1 = descale(t7 + z1 + z4, SHIFT);

    [out0, out1, out2, out3, out4, out5, out6, out7]
}

/// One-dimensional 8-point `islow` forward DCT Pass 2 (columns), matching `jfdctint.c`.
///
/// Outputs `out[0]` and `out[4]` are descaled by `PASS1_BITS = 2`; the remaining six outputs
/// are descaled by `CONST_BITS + PASS1_BITS = 15`. The resulting 2-D DCT coefficients are
/// scaled by 8 relative to the orthonormal DCT (lying in `[-8192, 8160]` for all 8-bit inputs,
/// fitting in signed 14-bit `[-8192, 8191]`).
#[inline]
pub fn fdct_1d_pass2(x: [i64; 8]) -> [i64; 8] {
    const SHIFT: u32 = CONST_BITS + PASS1_BITS; // 15

    let tmp0 = x[0] + x[7];
    let tmp7 = x[0] - x[7];
    let tmp1 = x[1] + x[6];
    let tmp6 = x[1] - x[6];
    let tmp2 = x[2] + x[5];
    let tmp5 = x[2] - x[5];
    let tmp3 = x[3] + x[4];
    let tmp4 = x[3] - x[4];

    // Even part.
    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let out0 = descale(tmp10 + tmp11, PASS1_BITS);
    let out4 = descale(tmp10 - tmp11, PASS1_BITS);

    let z1 = (tmp12 + tmp13) * FIX_0_541196100;
    let out2 = descale(z1 + tmp13 * FIX_0_765366865, SHIFT);
    let out6 = descale(z1 + tmp12 * (-FIX_1_847759065), SHIFT);

    // Odd part.
    let z1 = tmp4 + tmp7;
    let z2 = tmp5 + tmp6;
    let z3 = tmp4 + tmp6;
    let z4 = tmp5 + tmp7;
    let z5 = (z3 + z4) * FIX_1_175875602;

    let t4 = tmp4 * FIX_0_298631336;
    let t5 = tmp5 * FIX_2_053119869;
    let t6 = tmp6 * FIX_3_072711026;
    let t7 = tmp7 * FIX_1_501321110;

    let z1 = z1 * (-FIX_0_899976223);
    let z2 = z2 * (-FIX_2_562915447);
    let z3 = z3 * (-FIX_1_961570560) + z5;
    let z4 = z4 * (-FIX_0_390180644) + z5;

    let out7 = descale(t4 + z1 + z3, SHIFT);
    let out5 = descale(t5 + z2 + z4, SHIFT);
    let out3 = descale(t6 + z2 + z3, SHIFT);
    let out1 = descale(t7 + z1 + z4, SHIFT);

    [out0, out1, out2, out3, out4, out5, out6, out7]
}

/// Level-shift an `8x8` block of `u8` samples by `-128` and run the 2-D libjpeg `islow`
/// forward DCT (Pass 1 on rows, Pass 2 on columns), returning coefficients in natural
/// row-major order scaled by 8.
pub fn fdct_islow(spatial: &[u8; 64]) -> [i32; 64] {
    let mut ws = [0i64; 64];

    // Pass 1: rows.
    for row in 0..8 {
        let base = row * 8;
        let row_in = [
            (spatial[base] as i64) - 128,
            (spatial[base + 1] as i64) - 128,
            (spatial[base + 2] as i64) - 128,
            (spatial[base + 3] as i64) - 128,
            (spatial[base + 4] as i64) - 128,
            (spatial[base + 5] as i64) - 128,
            (spatial[base + 6] as i64) - 128,
            (spatial[base + 7] as i64) - 128,
        ];
        let row_out = fdct_1d_pass1(row_in);
        ws[base..base + 8].copy_from_slice(&row_out);
    }

    // Pass 2: columns.
    let mut out = [0i32; 64];
    for col in 0..8 {
        let col_in = [
            ws[col],
            ws[8 + col],
            ws[16 + col],
            ws[24 + col],
            ws[32 + col],
            ws[40 + col],
            ws[48 + col],
            ws[56 + col],
        ];
        let col_out = fdct_1d_pass2(col_in);
        for row in 0..8 {
            out[row * 8 + col] = col_out[row] as i32;
        }
    }

    out
}

/// Quantize one forward-DCT output `dct_val` (scaled by 8) by quantization entry `q in 1..=255`,
/// dividing by `divisor = 8 * q` with round-to-nearest, ties away from zero (`jcdctmgr.c`).
#[inline]
pub fn quantize_coeff(dct_val: i32, q: u16) -> i16 {
    assert!(q >= 1, "quantization value must be non-zero");
    let qval = (q as i32) << 3; // 8 * q
    let half = qval >> 1; // 4 * q
    if dct_val < 0 {
        let temp = -dct_val + half;
        if temp >= qval {
            -(temp / qval) as i16
        } else {
            0
        }
    } else {
        let temp = dct_val + half;
        if temp >= qval {
            (temp / qval) as i16
        } else {
            0
        }
    }
}

/// Quantize a natural-order `8x8` FDCT block using a zig-zag quantization table `dqt_zigzag`,
/// returning the 64 quantized coefficients in zig-zag order.
pub fn quantize_block_zigzag(dct_natural: &[i32; 64], dqt_zigzag: &[u16; 64]) -> [i16; 64] {
    let mut out = [0i16; 64];
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        out[z] = quantize_coeff(dct_natural[nat], dqt_zigzag[z]);
    }
    out
}

/// Combined level-shift + `islow` FDCT + quantization into zig-zag order.
pub fn fdct_and_quantize(spatial: &[u8; 64], dqt_zigzag: &[u16; 64]) -> [i16; 64] {
    let dct = fdct_islow(spatial);
    quantize_block_zigzag(&dct, dqt_zigzag)
}
