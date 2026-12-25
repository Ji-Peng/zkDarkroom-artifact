//! Balanced digit decompositions and exact recomposition over `R_q = Z_q[X]/(X^64 + 1)`.
//!
//! Each canonical coefficient `c in [0, q)` (with odd prime `q = 2^64 - 2^32 - 31`) is first
//! lifted to its unique centered representative `v in (-q/2, q/2] = [-(q-1)/2, +(q-1)/2]`, then
//! expanded in base `b = 2^log_base` so that `v = sum_{i=0}^{digits-1} d_i * b^i` over `Z` with
//! lower digits `d_0, ..., d_{digits-2} in [-b/2, b/2 - 1]` and `d_{digits-1}` equal to the exact
//! remaining quotient.
//!
//! Because each step `v -> floor((v + b/2) / b)` is monotonically non-decreasing, the exact top
//! digit range over all canonical inputs is attained at `-(q-1)/2` and `+(q-1)/2`:
//! - Base `2^8 = 256` (`log_base = 8, digits = 8`): lower digits `d_0..=d_6 in [-128, 127]`,
//!   top digit `d_7 in [-128, 128]` (centered values in `[0x7F7F_7F7F_7F7F_7F80, (q-1)/2]`
//!   exceed `127 * (256^8 - 1) / 255 = 0x7F7F_7F7F_7F7F_7F7F` and carry into `d_7 = +128`).
//! - Base `2^11 = 2048` (`log_base = 11, digits = 6`): lower digits `d_0..=d_4 in [-1024, 1023]`,
//!   top digit `d_5 in [-256, 256]` (since `b^5 = 2^55` and `(q-1)/2 = 256 * 2^55 - 2^31 - 16`).
//! - Base `2^13 = 8192` (`log_base = 13, digits = 5`): lower digits `d_0..=d_3 in [-4096, 4095]`,
//!   top digit `d_4 in [-2048, 2048]` (since `b^4 = 2^52` and `(q-1)/2 = 2048 * 2^52 - 2^31 - 16`).
//!
//! The module also provides `split_z` / `recompose_z` for two-part integer splitting `z = z0 + base * z1`
//! with `z0` in the unique balanced residue range `[-(base / 2), (base - 1) / 2]` for both even and
//! odd bases `base >= 2`.

use crate::field::{F, P};
use crate::ring::{Rq, D};

/// Half of `P - 1`, i.e., the largest positive centered representative `(q - 1) / 2`.
const HALF_P: u64 = (P - 1) / 2;

/// Default log-base (`2^11 = 2048`) for internal recursive digit decompositions.
pub const INTERNAL_LOG_BASE: u32 = 11;

/// Default digit count (`6`) for internal recursive base-2048 decompositions.
pub const INTERNAL_DIGITS: usize = 6;

/// Lift a canonical field element `c in [0, P)` to its unique centered representative
/// in `(-P/2, P/2] = [-(P-1)/2, +(P-1)/2]`.
///
/// Panics if `c.0 >= P`.
#[inline]
pub fn center_lift(c: F) -> i64 {
    assert!(c.0 < P, "coefficient {} is not canonical (< P)", c.0);
    if c.0 <= HALF_P {
        c.0 as i64
    } else {
        -((P - c.0) as i64)
    }
}

/// Convert a signed `i16` into its canonical representative in `F_P`.
#[inline]
pub fn i16_to_f(v: i16) -> F {
    if v >= 0 {
        F(v as u64)
    } else {
        F(P - (v.unsigned_abs() as u64))
    }
}

/// Lift a signed `i16` polynomial to `R_q`.
#[inline]
pub fn i16_poly_to_rq(poly: &[i16; D]) -> Rq {
    let mut coeffs = [F::ZERO; D];
    for k in 0..D {
        coeffs[k] = i16_to_f(poly[k]);
    }
    Rq(coeffs)
}

/// Try to extract balanced base-`2^log_base` digits of a centered scalar without panicking.
#[inline]
fn try_decompose_centered_scalar(
    mut val: i64,
    log_base: u32,
    digits: usize,
    out: &mut [i16],
) -> Option<()> {
    if !(1..=16).contains(&log_base) || digits == 0 || out.len() < digits {
        return None;
    }
    let base = 1i64 << log_base;
    let half = 1i64 << (log_base - 1);
    let mask = base - 1;

    for slot in out.iter_mut().take(digits - 1) {
        let rem = val & mask;
        let digit = if rem >= half { rem - base } else { rem };
        *slot = digit as i16;
        val = (val - digit) >> log_base;
    }
    out[digits - 1] = i16::try_from(val).ok()?;
    Some(())
}

/// Non-panicking computation of the exact inclusive top-digit range `(min_top, max_top)` for
/// `(log_base, digits)`. Returns `None` if `log_base` is outside `1..=16`, `digits == 0`,
/// or the top digit over canonical inputs `[0, P)` does not fit in `i16`.
pub fn try_top_digit_range(log_base: u32, digits: usize) -> Option<(i16, i16)> {
    if !(1..=16).contains(&log_base) || digits == 0 || digits > 64 {
        return None;
    }
    let mut min_buf = [0i16; 64];
    let mut max_buf = [0i16; 64];
    try_decompose_centered_scalar(-(HALF_P as i64), log_base, digits, &mut min_buf)?;
    try_decompose_centered_scalar(HALF_P as i64, log_base, digits, &mut max_buf)?;
    Some((min_buf[digits - 1], max_buf[digits - 1]))
}

/// Compute the exact inclusive range `(min_top, max_top)` of the top digit produced by
/// `dig_balanced(_, log_base, digits)` over all canonical inputs in `[0, P)`.
pub fn top_digit_range(log_base: u32, digits: usize) -> (i16, i16) {
    assert!(
        (1..=16).contains(&log_base),
        "log_base must be in 1..=16, got {log_base}"
    );
    assert!(digits >= 1, "digits must be at least 1");

    try_top_digit_range(log_base, digits).unwrap_or_else(|| {
        panic!("top balanced digit does not fit in i16 for log_base={log_base}, digits={digits}")
    })
}

/// Decompose a canonical ring element `x` into `digits` balanced base-`2^log_base` digit
/// polynomials `[d_0, d_1, ..., d_{digits-1}]` (least-significant digit first).
///
/// Each coefficient is first lifted to `(-P/2, P/2]`. Lower digits `0..digits-1` lie in
/// `[-b/2, b/2 - 1]` where `b = 2^log_base`; the top digit holds the exact remaining quotient
/// (whose range over canonical inputs is given by `top_digit_range(log_base, digits)`).
///
/// Panics if `log_base` is not in `1..=16`, `digits == 0`, any coefficient of `x` is non-canonical,
/// or the top digit does not fit in `i16`.
pub fn dig_balanced(x: &Rq, log_base: u32, digits: usize) -> Vec<[i16; D]> {
    assert!(
        (1..=16).contains(&log_base),
        "log_base must be in 1..=16 so balanced digits fit in i16, got {log_base}"
    );
    assert!(digits >= 1, "digits must be at least 1");

    let base = 1i64 << log_base;
    let half = 1i64 << (log_base - 1);
    let mask = base - 1;
    let mut out = vec![[0i16; D]; digits];

    for k in 0..D {
        let mut val = center_lift(x.0[k]);
        for d in 0..(digits - 1) {
            let rem = val & mask;
            let digit = if rem >= half { rem - base } else { rem };
            out[d][k] = digit as i16;
            val = (val - digit) >> log_base;
        }
        out[digits - 1][k] = i16::try_from(val).unwrap_or_else(|_| {
            panic!(
                "top balanced digit {val} at coeff {k} does not fit in i16 \
                 (log_base={log_base}, digits={digits})"
            )
        });
    }
    out
}

/// Recompose a slice of signed digit polynomials `[d_0, d_1, ...]` in base `b = 2^log_base`
/// into `sum_i d_i * b^i` in `R_q`.
///
/// This gadget inner product is strictly `F_q`-linear on arbitrary `i16` digit slices: whenever
/// coefficient-wise sums `a[i][k] + b[i][k]` do not overflow `i16`,
/// `recompose(a, log_base).add(&recompose(b, log_base)) == recompose(a + b, log_base)`.
pub fn recompose(digits: &[[i16; D]], log_base: u32) -> Rq {
    assert!(
        (1..64).contains(&log_base),
        "log_base must be in 1..64, got {log_base}"
    );
    let base_f = F::from_u64(1u64 << log_base);
    let mut out = [F::ZERO; D];
    for digit_poly in digits.iter().rev() {
        for k in 0..D {
            out[k] = out[k].mul(base_f).add(i16_to_f(digit_poly[k]));
        }
    }
    Rq(out)
}

/// Exact balanced low-digit range `[lo, hi]` used by `split_z` for a given `base >= 2`.
///
/// - For even `base`: `[-base/2, base/2 - 1]`.
/// - For odd `base`: `[-(base - 1)/2, (base - 1)/2]`.
///
/// In both cases the interval has exact cardinality `base`, so every integer `z` has a unique
/// representation `z = z0 + base * z1` with `z0 in [lo, hi]`.
#[inline]
pub fn split_z_low_range(base: i64) -> (i16, i16) {
    assert!(
        (2..=65536).contains(&base),
        "split_z base must be in 2..=65536 so low digits fit in i16, got {base}"
    );
    let lo = -(base / 2);
    let hi = (base - 1) / 2;
    (lo as i16, hi as i16)
}

/// Fallibly split a signed integer polynomial `z` into `(z0, z1)` such that
/// `z = z0 + base * z1` coefficient-wise, with `z0[k]` in the balanced range
/// `[-(base / 2), (base - 1) / 2]` and both `z0[k]` and `z1[k]` checked to fit in `i16`.
///
/// Returns `None` if `base` is outside `2..=65536` or any quotient `z1[k]` overflows `i16`.
pub fn try_split_z(z: &[i64; D], base: i64) -> Option<([i16; D], [i16; D])> {
    if !(2..=65536).contains(&base) {
        return None;
    }
    let hi = (base - 1) / 2;
    let mut z0 = [0i16; D];
    let mut z1 = [0i16; D];
    for k in 0..D {
        let zk = z[k];
        let rem = zk.rem_euclid(base);
        let quot = zk.div_euclid(base);
        let (low, high) = if rem > hi {
            (rem - base, quot.checked_add(1)?)
        } else {
            (rem, quot)
        };
        z0[k] = i16::try_from(low).ok()?;
        z1[k] = i16::try_from(high).ok()?;
    }
    Some((z0, z1))
}

/// Split a signed integer polynomial `z` into `(z0, z1)` such that `z = z0 + base * z1`
/// coefficient-wise, with `z0[k]` in the balanced range `[-(base / 2), (base - 1) / 2]`.
///
/// Works for both even and odd `base in 2..=65536`. Checked in both debug and release builds:
/// panics if `base` is out of range or any `z1[k]` does not fit in `i16`.
pub fn split_z(z: &[i64; D], base: i64) -> ([i16; D], [i16; D]) {
    assert!(
        (2..=65536).contains(&base),
        "split_z base must be in 2..=65536 so low digits fit in i16, got {base}"
    );
    try_split_z(z, base).unwrap_or_else(|| {
        panic!("split_z: high part does not fit in i16 for base={base}")
    })
}

/// Inverse of `split_z`: recompose `(z0, z1)` into `z[k] = z0[k] + base * z1[k]` over `i64`.
pub fn recompose_z(z0: &[i16; D], z1: &[i16; D], base: i64) -> [i64; D] {
    assert!(base >= 2, "recompose_z base must be >= 2, got {base}");
    let mut out = [0i64; D];
    for k in 0..D {
        out[k] = (z0[k] as i64) + base * (z1[k] as i64);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::splitmix64;

    /// Exact recomposition over `i128` for verifying integer-level agreement with `center_lift`.
    fn recompose_exact_i128(digits: &[[i16; D]], log_base: u32) -> [i128; D] {
        let base = 1i128 << log_base;
        let mut out = [0i128; D];
        for digit_poly in digits.iter().rev() {
            for k in 0..D {
                out[k] = out[k] * base + (digit_poly[k] as i128);
            }
        }
        out
    }

    fn random_rq(state: &mut u64) -> Rq {
        let mut coeffs = [F::ZERO; D];
        for c in &mut coeffs {
            *c = F::from_u64(splitmix64(state));
        }
        Rq(coeffs)
    }

    #[test]
    fn balanced_decomp_boundaries_roundtrip_and_linearity() {
        // Exact top-digit transition boundaries for base 2^8 (8 digits) and 2^13 (5 digits).
        assert_eq!(top_digit_range(8, 8), (-128, 128));
        assert_eq!(top_digit_range(13, 5), (-2048, 2048));

        let t_pos_256: u64 = 0x7F7F_7F7F_7F7F_7F7F;
        let t_neg_256: u64 = 0x7F80_8080_8080_8080;
        let mut x256 = [F::ZERO; D];
        x256[0] = F(t_pos_256);
        x256[1] = F(t_pos_256 + 1);
        x256[2] = F(HALF_P);
        x256[3] = F(P - t_neg_256);
        x256[4] = F(P - (t_neg_256 + 1));
        x256[5] = F(HALF_P + 1);
        let rq256 = Rq(x256);
        let d256 = dig_balanced(&rq256, 8, 8);
        assert_eq!(recompose(&d256, 8).0, rq256.0);
        for d in 0..8 {
            assert_eq!(d256[d][0], 127);
        }
        for d in 0..7 {
            assert_eq!(d256[d][1], -128);
            assert_eq!(d256[d][3], -128);
            assert_eq!(d256[d][4], 127);
        }
        assert_eq!((d256[7][1], d256[7][2], d256[7][3], d256[7][4], d256[7][5]), (128, 128, -127, -128, -128));

        let geom4: u64 = ((1u64 << 52) - 1) / 8191;
        let t_pos_8192: u64 = 2047u64 * (1u64 << 52) + 4095 * geom4;
        let t_neg_8192: u64 = 2047u64 * (1u64 << 52) + 4096 * geom4;
        let mut x8192 = [F::ZERO; D];
        x8192[0] = F(t_pos_8192);
        x8192[1] = F(t_pos_8192 + 1);
        x8192[2] = F(HALF_P);
        x8192[3] = F(P - t_neg_8192);
        x8192[4] = F(P - (t_neg_8192 + 1));
        x8192[5] = F(HALF_P + 1);
        let rq8192 = Rq(x8192);
        let d8192 = dig_balanced(&rq8192, 13, 5);
        assert_eq!(recompose(&d8192, 13).0, rq8192.0);
        for d in 0..4 {
            assert_eq!(d8192[d][0], 4095);
            assert_eq!(d8192[d][1], -4096);
            assert_eq!(d8192[d][3], -4096);
            assert_eq!(d8192[d][4], 4095);
        }
        assert_eq!((d8192[4][0], d8192[4][1], d8192[4][2], d8192[4][3], d8192[4][4], d8192[4][5]), (2047, 2048, 2048, -2047, -2048, -2048));

        let extremes = [
            0u64, 1, 2, 127, 128, 255, 256, 4095, 4096, 8191, 8192,
            P - 1, P - 2, P - 127, P - 128, P - 129, P - 4095, P - 4096, P - 4097,
            HALF_P - 1, HALF_P, HALF_P + 1, HALF_P + 2,
            0x7F7F_7F7F_7F7F_7F7F, 0x7F7F_7F7F_7F7F_7F80,
            P - 0x7F80_8080_8080_8080, P - 0x7F80_8080_8080_8081,
        ];
        let mut state = 0x243F_6A88_85A3_08D3u64;
        for &(log_base, digits) in &[(8u32, 8usize), (13u32, 5usize)] {
            let half = 1i16 << (log_base - 1);
            let (top_min, top_max) = top_digit_range(log_base, digits);

            for &v in &extremes {
                let x = Rq([F(v); D]);
                let d = dig_balanced(&x, log_base, digits);
                assert_eq!(d.len(), digits);
                assert_eq!(recompose(&d, log_base).0, x.0, "roundtrip failed for v={v}");
                let exact = recompose_exact_i128(&d, log_base);
                let expected_lift = center_lift(F(v)) as i128;
                for k in 0..D {
                    assert_eq!(exact[k], expected_lift);
                    for i in 0..(digits - 1) {
                        assert!(d[i][k] >= -half && d[i][k] < half);
                    }
                    assert!(d[digits - 1][k] >= top_min && d[digits - 1][k] <= top_max);
                }
            }
            let mut mixed = [F::ZERO; D];
            for k in 0..D {
                mixed[k] = F(extremes[k % extremes.len()]);
            }
            assert_eq!(recompose(&dig_balanced(&Rq(mixed), log_base, digits), log_base).0, mixed);

            // Random roundtrip, top-digit coverage, and linearity.
            let (mut seen_min_top, mut seen_max_top) = (i16::MAX, i16::MIN);
            for _ in 0..256 {
                let x = random_rq(&mut state);
                let y = random_rq(&mut state);
                let dx = dig_balanced(&x, log_base, digits);
                let dy = dig_balanced(&y, log_base, digits);
                assert_eq!(recompose(&dx, log_base).0, x.0);
                let exact = recompose_exact_i128(&dx, log_base);
                let mut sum = vec![[0i16; D]; digits];
                for k in 0..D {
                    assert_eq!(exact[k], center_lift(x.0[k]) as i128);
                    for i in 0..(digits - 1) {
                        assert!(dx[i][k] >= -half && dx[i][k] < half);
                        sum[i][k] = dx[i][k].checked_add(dy[i][k]).unwrap();
                    }
                    let top = dx[digits - 1][k];
                    assert!(top >= top_min && top <= top_max);
                    seen_min_top = seen_min_top.min(top);
                    seen_max_top = seen_max_top.max(top);
                    sum[digits - 1][k] = top.checked_add(dy[digits - 1][k]).unwrap();
                }
                assert_eq!(recompose(&sum, log_base).0, x.add(&y).0);
            }
            assert!(seen_min_top <= top_min + 1);
            assert!(seen_max_top >= top_max - 1);

            // Arbitrary non-overflowing i16 digit vectors linearity.
            for _ in 0..64 {
                let mut a = vec![[0i16; D]; digits];
                let mut b = vec![[0i16; D]; digits];
                let mut sum = vec![[0i16; D]; digits];
                let mut diff = vec![[0i16; D]; digits];
                for i in 0..digits {
                    for k in 0..D {
                        let ai = ((splitmix64(&mut state) % 32767) as i16) - 16383;
                        let bi = ((splitmix64(&mut state) % 32767) as i16) - 16383;
                        a[i][k] = ai;
                        b[i][k] = bi;
                        sum[i][k] = ai.checked_add(bi).unwrap();
                        diff[i][k] = ai.checked_sub(bi).unwrap();
                    }
                }
                assert_eq!(recompose(&a, log_base).add(&recompose(&b, log_base)).0, recompose(&sum, log_base).0);
                assert_eq!(recompose(&a, log_base).sub(&recompose(&b, log_base)).0, recompose(&diff, log_base).0);
            }
        }
    }

    #[test]
    fn decomposition_is_canonical_and_unique() {
        let mut state = 0xA409_3822_299F_31D0u64;

        for &(log_base, digits) in &[(8u32, 8usize), (13u32, 5usize)] {
            let half = 1i16 << (log_base - 1);

            // Determinism and injectivity across distinct canonical inputs (including close neighbors).
            let probe_vals = [
                0u64,
                1,
                2,
                P - 2,
                P - 1,
                HALF_P - 1,
                HALF_P,
                HALF_P + 1,
                HALF_P + 2,
                0x7F7F_7F7F_7F7F_7F7F,
                0x7F7F_7F7F_7F7F_7F80,
            ];
            for i in 0..probe_vals.len() {
                let xi = Rq([F(probe_vals[i]); D]);
                let di = dig_balanced(&xi, log_base, digits);
                assert_eq!(di, dig_balanced(&xi, log_base, digits));
                for j in (i + 1)..probe_vals.len() {
                    let xj = Rq([F(probe_vals[j]); D]);
                    let dj = dig_balanced(&xj, log_base, digits);
                    assert_ne!(
                        di, dj,
                        "distinct canonical values {} and {} produced identical digits",
                        probe_vals[i], probe_vals[j]
                    );
                }
            }

            // Uniqueness over Z: for any canonical x, perturbing any single digit while staying
            // within the lower-digit interval [-b/2, b/2 - 1] strictly changes the integer sum.
            for _ in 0..32 {
                let x = random_rq(&mut state);
                let d = dig_balanced(&x, log_base, digits);
                let target = center_lift(x.0[0]) as i128;

                for pos in 0..digits {
                    let cur = d[pos][0];
                    let candidates: [i16; 2] = if pos + 1 < digits {
                        let up = if cur < half - 1 { cur + 1 } else { cur - 1 };
                        let flip = if cur >= 0 { -half } else { half - 1 };
                        [up, flip]
                    } else {
                        [cur + 1, cur - 1]
                    };
                    for alt in candidates {
                        if alt == cur {
                            continue;
                        }
                        let mut perturbed = d.clone();
                        perturbed[pos][0] = alt;
                        let val = recompose_exact_i128(&perturbed, log_base)[0];
                        assert_ne!(val, target, "non-unique balanced representation detected");
                    }
                }
            }

            // Exhaustive uniqueness check over a small balanced base (b = 4, 3 digits -> 64 values).
            let mut seen = std::collections::BTreeMap::<i64, [i16; 3]>::new();
            for d0 in -2i16..=1 {
                for d1 in -2i16..=1 {
                    for d2 in -2i16..=2 {
                        let v = (d0 as i64) + 4 * (d1 as i64) + 16 * (d2 as i64);
                        assert!(
                            seen.insert(v, [d0, d1, d2]).is_none(),
                            "collision at {v}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "not canonical")]
    fn dig_balanced_rejects_non_canonical_input() {
        let mut coeffs = [F::ZERO; D];
        coeffs[7] = F(P);
        let _ = dig_balanced(&Rq(coeffs), 8, 8);
    }

    #[test]
    fn split_z_roundtrip_and_ranges_even_and_odd_bases() {
        let bases = [2i64, 3, 4, 5, 255, 256, 549, 550, 551, 8191, 8192, 65535, 65536];
        let mut state = 0x082E_FA98_EC4E_6C89u64;

        for &base in &bases {
            let (lo, hi) = split_z_low_range(base);
            assert_eq!((hi as i64) - (lo as i64) + 1, base);
            if base % 2 == 0 {
                assert_eq!(lo as i64, -(base / 2));
                assert_eq!(hi as i64, base / 2 - 1);
            } else {
                assert_eq!(lo as i64, -(base - 1) / 2);
                assert_eq!(hi as i64, (base - 1) / 2);
            }

            // Boundary values including min/max z whose quotient fits in i16.
            let min_z = (i16::MIN as i64) * base + (lo as i64);
            let max_z = (i16::MAX as i64) * base + (hi as i64);
            let special = [
                0i64,
                1,
                -1,
                lo as i64,
                hi as i64,
                (lo as i64) - 1,
                (hi as i64) + 1,
                base,
                -base,
                base - 1,
                -base + 1,
                min_z,
                max_z,
                min_z + 1,
                max_z - 1,
            ];

            let mut z_edge = [0i64; D];
            for k in 0..D {
                z_edge[k] = special[k % special.len()];
            }
            let (z0, z1) = split_z(&z_edge, base);
            assert_eq!(recompose_z(&z0, &z1, base), z_edge, "edge roundtrip failed for base={base}");
            for k in 0..D {
                assert!(
                    z0[k] >= lo && z0[k] <= hi,
                    "z0[{}]={:?} outside [{lo}, {hi}] for base={base}",
                    k,
                    z0[k]
                );
            }

            // Random inputs spanning the full representable interval [min_z, max_z].
            let span = (max_z as i128 - min_z as i128 + 1) as u128;
            for _ in 0..32 {
                let mut z = [0i64; D];
                for zk in &mut z {
                    let r = ((splitmix64(&mut state) as u128) << 64) | (splitmix64(&mut state) as u128);
                    *zk = (min_z as i128 + (r % span) as i128) as i64;
                }
                let (z0, z1) = split_z(&z, base);
                assert_eq!(recompose_z(&z0, &z1, base), z);
                for k in 0..D {
                    assert!(z0[k] >= lo && z0[k] <= hi);
                }
            }
        }

        // Verify the expected quotient range for base 550 at |z| <= 292_848.
        let mut z_bound = [0i64; D];
        z_bound[0] = 292_848;
        z_bound[1] = -292_848;
        let (z0, z1) = split_z(&z_bound, 550);
        assert_eq!(recompose_z(&z0, &z1, 550), z_bound);
        assert!(z0[0] >= -275 && z0[0] <= 274);
        assert!(z1[0].abs() <= 533 && z1[1].abs() <= 533);
    }

    #[test]
    fn internal_base_2048_six_digits_ranges_and_roundtrip() {
        assert_eq!(top_digit_range(INTERNAL_LOG_BASE, INTERNAL_DIGITS), (-256, 256));

        // Exact top-digit transition boundaries for base 2^11 = 2048, 6 digits.
        let geom5: u64 = ((1u64 << 55) - 1) / 2047;
        let t_pos: u64 = 255u64 * (1u64 << 55) + 1023 * geom5;
        let t_neg: u64 = 255u64 * (1u64 << 55) + 1024 * geom5;
        let mut x_arr = [F::ZERO; D];
        x_arr[0] = F(t_pos);
        x_arr[1] = F(t_pos + 1);
        x_arr[2] = F(HALF_P);
        x_arr[3] = F(P - t_neg);
        x_arr[4] = F(P - (t_neg + 1));
        x_arr[5] = F(HALF_P + 1);
        let x = Rq(x_arr);
        let d = dig_balanced(&x, INTERNAL_LOG_BASE, INTERNAL_DIGITS);
        assert_eq!(recompose(&d, INTERNAL_LOG_BASE).0, x.0);

        for i in 0..5 {
            assert_eq!(d[i][0], 1023);
            assert_eq!(d[i][1], -1024);
            assert_eq!(d[i][3], -1024);
            assert_eq!(d[i][4], 1023);
        }
        assert_eq!(d[5][0], 255);
        assert_eq!(d[5][1], 256);
        assert_eq!(d[5][2], 256);
        assert_eq!(d[5][3], -255);
        assert_eq!(d[5][4], -256);
        assert_eq!(d[5][5], -256);

        // Random roundtrip, range checks, and linearity.
        let mut state = 0x517C_C1B7_2722_0A95u64;
        for _ in 0..128 {
            let a = random_rq(&mut state);
            let b = random_rq(&mut state);
            let da = dig_balanced(&a, INTERNAL_LOG_BASE, INTERNAL_DIGITS);
            let db = dig_balanced(&b, INTERNAL_LOG_BASE, INTERNAL_DIGITS);
            assert_eq!(recompose(&da, INTERNAL_LOG_BASE).0, a.0);
            assert_eq!(recompose(&db, INTERNAL_LOG_BASE).0, b.0);
            let mut sum = vec![[0i16; D]; INTERNAL_DIGITS];
            for i in 0..INTERNAL_DIGITS {
                for k in 0..D {
                    if i + 1 < INTERNAL_DIGITS {
                        assert!(da[i][k] >= -1024 && da[i][k] <= 1023);
                    } else {
                        assert!(da[i][k] >= -256 && da[i][k] <= 256);
                    }
                    sum[i][k] = da[i][k].checked_add(db[i][k]).unwrap();
                }
            }
            assert_eq!(recompose(&sum, INTERNAL_LOG_BASE).0, a.add(&b).0);
        }
    }

    #[test]
    #[should_panic(expected = "does not fit in i16")]
    fn split_z_panics_on_positive_overflow_even_in_release() {
        let base = 550i64;
        let (_, hi) = split_z_low_range(base);
        let mut z = [0i64; D];
        z[0] = (i16::MAX as i64) * base + (hi as i64) + 1; // forces z1 = 32768
        let _ = split_z(&z, base);
    }

    #[test]
    #[should_panic(expected = "does not fit in i16")]
    fn split_z_panics_on_negative_overflow_even_in_release() {
        let base = 550i64;
        let (lo, _) = split_z_low_range(base);
        let mut z = [0i64; D];
        z[0] = (i16::MIN as i64) * base + (lo as i64) - 1; // forces z1 = -32769
        let _ = split_z(&z, base);
    }

    #[test]
    fn try_split_z_returns_none_on_overflow_and_invalid_base() {
        let base = 1024i64;
        let (lo, hi) = split_z_low_range(base);
        let mut z_pos = [0i64; D];
        z_pos[3] = (i16::MAX as i64) * base + (hi as i64) + 1;
        assert!(try_split_z(&z_pos, base).is_none());

        let mut z_neg = [0i64; D];
        z_neg[5] = (i16::MIN as i64) * base + (lo as i64) - 1;
        assert!(try_split_z(&z_neg, base).is_none());

        let z_ok = [0i64; D];
        assert!(try_split_z(&z_ok, 1).is_none());
        assert!(try_split_z(&z_ok, 0).is_none());
        assert!(try_split_z(&z_ok, -4).is_none());
        assert!(try_split_z(&z_ok, 65537).is_none());

        // Exact boundary values succeed.
        let mut z_edge = [0i64; D];
        z_edge[0] = (i16::MAX as i64) * base + (hi as i64);
        z_edge[1] = (i16::MIN as i64) * base + (lo as i64);
        let (z0, z1) = try_split_z(&z_edge, base).expect("exact i16 boundary must succeed");
        assert_eq!(recompose_z(&z0, &z1, base), z_edge);

        // Checked top_digit_range rejects invalid/insufficient parameters without panicking.
        assert!(try_top_digit_range(0, 8).is_none());
        assert!(try_top_digit_range(17, 8).is_none());
        assert!(try_top_digit_range(8, 0).is_none());
        assert!(try_top_digit_range(8, 2).is_none());
        assert_eq!(try_top_digit_range(11, 6), Some((-256, 256)));
    }
}
