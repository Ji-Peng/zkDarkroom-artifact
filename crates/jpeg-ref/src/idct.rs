//! Dequantization and the libjpeg "islow" accurate integer 8x8 inverse DCT (`jidctint.c`).
//!
//! Every fixed-point constant, intermediate bit width, rounding offset, and arithmetic right shift
//! matches IJG libjpeg / libjpeg-turbo `jpeg_idct_islow` (`CONST_BITS = 13`, `PASS1_BITS = 2`).
//!
//! # Bit-width analysis (for 8-bit baseline JPEG)
//!
//! - Input quantized coefficient `q[z]`: signed 12-bit (`[-2047, 2047]`, nominal `[-1024, 1023]`).
//! - Quantization factor `Q[z]`: unsigned 8-bit (`[1, 255]`).
//! - Dequantized coefficient `d[i] = q[z] * Q[z]`:
//!   - Nominal valid image range: `[-8192, 8184]` (signed 14-bit).
//!   - Worst-case adversarial range: `[-521_985, 521_985]` (signed 20-bit).
//! - Fixed-point multipliers (`CONST_BITS = 13`): up to `FIX_3_072711026 = 25172` (unsigned 15-bit,
//!   signed 16-bit when negated).
//! - Pass 1 (columns) pre-descale intermediates:
//!   - Sum of up to 4 inputs `<= 4 * |d|`, multiplied by constants up to `25172`:
//!   - Nominal: bounded within ~signed 29-bit (fits comfortably in `i32`).
//!   - Worst-case: bounded within ~signed 37-bit (held in `i64` here so overflow is impossible).
//! - Pass 1 output `ws[i] = descale(x, 11)`:
//!   - Nominal: bounded within `[-16384, 16383]` (signed 15-bit; fits in `i16` as in SIMD).
//!   - Worst-case: signed 26-bit (`i32` / `i64`).
//! - Pass 2 (rows) pre-descale intermediates:
//!   - Multiplied by constants up to `25172` (15-bit) -> nominal ~signed 31-bit (fits in `i32`).
//!   - Worst-case: ~signed 43-bit (held in `i64`).
//! - Pass 2 output: `descale(x, 18) + 128`, clamped to `[0, 255]` (`u8`).

/// Maps zig-zag index `z` (`0..64`) to natural row-major 8x8 index `row * 8 + col`.
pub const ZIGZAG_TO_NATURAL: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Fixed-point fractional bits for Loeffler-Ligtenberg-Moschytz IDCT constants.
pub const CONST_BITS: u32 = 13;
/// Extra fractional precision bits retained between column pass and row pass.
pub const PASS1_BITS: u32 = 2;

/// Fixed-point constants `round(c * 2^13)` identical to libjpeg `jidctint.c`.
pub const FIX_0_298631336: i64 = 2446;
pub const FIX_0_390180644: i64 = 3196;
pub const FIX_0_541196100: i64 = 4433;
pub const FIX_0_765366865: i64 = 6270;
pub const FIX_0_899976223: i64 = 7373;
pub const FIX_1_175875602: i64 = 9633;
pub const FIX_1_501321110: i64 = 12299;
pub const FIX_1_847759065: i64 = 15137;
pub const FIX_1_961570560: i64 = 16069;
pub const FIX_2_053119869: i64 = 16819;
pub const FIX_2_562915447: i64 = 20995;
pub const FIX_3_072711026: i64 = 25172;

/// Rounding arithmetic right shift matching libjpeg's `DESCALE(x, n)`:
/// `(x + (1 << (n - 1))) >> n`.
#[inline]
pub fn descale(x: i64, n: u32) -> i64 {
    (x + (1i64 << (n - 1))) >> n
}

/// Level-shift by `+128` (`CENTERJSAMPLE`) and clamp to `[0, 255]`.
#[inline]
pub fn level_shift_and_clamp(x: i64) -> u8 {
    (x + 128).clamp(0, 255) as u8
}

/// Dequantize a zig-zag quantized block into natural 8x8 row-major order.
///
/// Output bit width: signed 20-bit worst-case (`|coeffs| <= 2047`, `dqt <= 255`),
/// signed 14-bit for valid 8-bit JPEG images.
pub fn dequantize_block(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    for z in 0..64 {
        let nat = ZIGZAG_TO_NATURAL[z];
        out[nat] = (coeffs_zigzag[z] as i32) * (dqt_zigzag[z] as i32);
    }
    out
}

/// One-dimensional 8-point Loeffler-Ligtenberg-Moschytz IDCT butterfly matching `jidctint.c`.
///
/// Returns `[y0, y1, y2, y3, y4, y5, y6, y7]` scaled by `2^CONST_BITS` (before `DESCALE`).
///
/// Intermediate bit widths (relative to input magnitude `M`):
/// - `z1`, `tmp2`, `tmp3`: up to `3.696 * M * 2^13` (~`M * 30274`, +15 bits over `M`).
/// - `tmp0`, `tmp1`: up to `2 * M * 2^13` (+14 bits over `M`).
/// - `tmp10..tmp13`: up to `5.696 * M * 2^13` (+16 bits over `M`).
/// - `z5`: up to `4 * M * 9633` (~`M * 38532`, +16 bits over `M`).
/// - `t0..t3`: up to `~5.8 * M * 2^13` (+16 bits over `M`).
/// - Outputs `y0..y7`: up to `~11.5 * M * 2^13` (+17 bits over `M`).
#[inline]
fn idct_1d_islow(x: [i64; 8]) -> [i64; 8] {
    // --- Even part ---
    // Input indices 0, 2, 4, 6.
    let z2 = x[2];
    let z3 = x[6];
    let z1 = (z2 + z3) * FIX_0_541196100;
    let tmp2 = z1 + z3 * (-FIX_1_847759065);
    let tmp3 = z1 + z2 * FIX_0_765366865;

    let tmp0 = (x[0] + x[4]) << CONST_BITS;
    let tmp1 = (x[0] - x[4]) << CONST_BITS;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    // --- Odd part ---
    // Input indices 7, 5, 3, 1.
    let o0 = x[7];
    let o1 = x[5];
    let o2 = x[3];
    let o3 = x[1];

    let z1 = o0 + o3;
    let z2 = o1 + o2;
    let z3 = o0 + o2;
    let z4 = o1 + o3;
    let z5 = (z3 + z4) * FIX_1_175875602;

    let mut t0 = o0 * FIX_0_298631336;
    let mut t1 = o1 * FIX_2_053119869;
    let mut t2 = o2 * FIX_3_072711026;
    let mut t3 = o3 * FIX_1_501321110;

    let z1 = z1 * (-FIX_0_899976223);
    let z2 = z2 * (-FIX_2_562915447);
    let z3 = z3 * (-FIX_1_961570560) + z5;
    let z4 = z4 * (-FIX_0_390180644) + z5;

    t0 += z1 + z3;
    t1 += z2 + z4;
    t2 += z2 + z3;
    t3 += z1 + z4;

    // --- Final butterfly ---
    [
        tmp10 + t3, // y0
        tmp11 + t2, // y1
        tmp12 + t1, // y2
        tmp13 + t0, // y3
        tmp13 - t0, // y4
        tmp12 - t1, // y5
        tmp11 - t2, // y6
        tmp10 - t3, // y7
    ]
}

/// Run the 2D libjpeg `islow` integer inverse DCT on a dequantized 8x8 block (row-major),
/// producing 8x8 clamped `u8` spatial samples (row-major, with `+128` level shift applied).
pub fn idct_islow(dequant: &[i32; 64]) -> [u8; 64] {
    // Workspace after Pass 1 (columns). Scale factor relative to final pixels is 2^(PASS1_BITS + 3) = 32.
    // Nominal range: signed 15-bit ([-16384, 16383]).
    let mut workspace = [0i64; 64];

    // Pass 1: process columns (descale by CONST_BITS - PASS1_BITS = 11).
    const PASS1_SHIFT: u32 = CONST_BITS - PASS1_BITS; // 11
    for col in 0..8 {
        let col_in = [
            dequant[col] as i64,
            dequant[8 + col] as i64,
            dequant[16 + col] as i64,
            dequant[24 + col] as i64,
            dequant[32 + col] as i64,
            dequant[40 + col] as i64,
            dequant[48 + col] as i64,
            dequant[56 + col] as i64,
        ];
        let col_out = idct_1d_islow(col_in);
        for row in 0..8 {
            workspace[row * 8 + col] = descale(col_out[row], PASS1_SHIFT);
        }
    }

    // Pass 2: process rows (descale by CONST_BITS + PASS1_BITS + 3 = 18),
    // then add +128 level shift and range-limit to [0, 255].
    const PASS2_SHIFT: u32 = CONST_BITS + PASS1_BITS + 3; // 18
    let mut out = [0u8; 64];
    for row in 0..8 {
        let base = row * 8;
        let row_in = [
            workspace[base],
            workspace[base + 1],
            workspace[base + 2],
            workspace[base + 3],
            workspace[base + 4],
            workspace[base + 5],
            workspace[base + 6],
            workspace[base + 7],
        ];
        let row_out = idct_1d_islow(row_in);
        for col in 0..8 {
            let val = descale(row_out[col], PASS2_SHIFT);
            out[base + col] = level_shift_and_clamp(val);
        }
    }

    out
}

/// Combined dequantize + `islow` IDCT on a zig-zag quantized block.
pub fn dequantize_and_idct(coeffs_zigzag: &[i16; 64], dqt_zigzag: &[u16; 64]) -> [u8; 64] {
    let dequant = dequantize_block(coeffs_zigzag, dqt_zigzag);
    idct_islow(&dequant)
}
