use alloc::{vec, vec::Vec};

use crate::kernel::{compile, FusedKernels};
use crate::types::{DevDescriptor, DngError, TonePoint, TONE_POINT_MAX};

/// Fractional precision for internal pure-integer table evaluation (`Q30`).
const Q30_SHIFT: u32 = 30;
const Q30_ONE: u64 = 1u64 << Q30_SHIFT;
const Q30_ONE_U128: u128 = 1u128 << Q30_SHIFT;
const Q30_ONE_I128: i128 = 1i128 << Q30_SHIFT;

/// Fractional precision for integer sRGB root extraction (`Q32`).
const Q32_SHIFT: u32 = 32;
const Q32_ONE: u128 = 1u128 << Q32_SHIFT;

/// Precomputed 8-bit nonlinear development lookup table `T[0..N]`.
///
/// Indexed by `t = (x_lin - lo) as usize` for every `x_lin in [lo, hi]`.
/// Table length `N` is a power of two (`<= 2^20`) covering `[lo, hi]`.
/// Every entry is computed with pure integer arithmetic (zero floating-point
/// instructions or platform `libm` calls), making `T` bit-for-bit identical
/// across all architectures and toolchains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    /// Minimum linear input value (maps to index `0`).
    pub lo: i64,
    /// Guaranteed maximum linear input value (`hi - lo < entries.len()`).
    pub hi: i64,
    /// Power-of-two table entries in `[0, 255]`.
    pub entries: Vec<u8>,
}

impl Table {
    /// Returns the power-of-two table size `N`.
    #[inline]
    pub fn size(&self) -> usize {
        self.entries.len()
    }

    /// Looks up `x_lin`, returning `T[(x_lin - lo) as usize]` or an error if out of bounds.
    #[inline]
    pub fn lookup(&self, x_lin: i64) -> Result<u8, DngError> {
        if x_lin < self.lo || x_lin > self.hi {
            return Err(DngError::LinearValueOutOfRange {
                value: x_lin,
                lo: self.lo,
                hi: self.hi,
            });
        }
        Ok(self.entries[(x_lin - self.lo) as usize])
    }

    /// Finds an `x_lin in [lo, hi]` with `T[x_lin - lo] == target`, if one exists.
    ///
    /// Useful for representing an arbitrary solid redaction fill value as a
    /// zero-tap linear offset `S_red = D * x_lin` followed by the same lookup.
    pub fn find_preimage(&self, target: u8) -> Option<i64> {
        let span_len = (self.hi - self.lo + 1) as usize;
        for t in 0..span_len {
            if self.entries[t] == target {
                return Some(self.lo + t as i64);
            }
        }
        None
    }

    /// Compiles `desc` and builds the matching power-of-two lookup table.
    pub fn from_descriptor(desc: &DevDescriptor) -> Result<Self, DngError> {
        let kernels = compile(desc)?;
        Self::build(desc, &kernels)
    }

    /// Builds the power-of-two lookup table from a validated descriptor and its
    /// compiled kernels.
    ///
    /// ### Pure-Integer Evaluation Semantics (per entry `x_lin = lo + t`)
    ///
    /// 1. **Black clamp**: If `x_lin <= 0`, `u_exp = 0`.
    /// 2. **Normalization and exposure**: `u_exp = (x_lin / white_range) * 2^(ev / 100)`,
    ///    where `white_range = white - max(black)` and `2^(rem_ev / 100)` is
    ///    evaluated in Q60 via the integer Taylor series of `exp(x)` using
    ///    integer-computed `ln(2)` (`2 * sum 1 / ((2j+1) * 3^(2j+1))`), rounded
    ///    to Q30 and scaled by `2^int_ev`. Values `>= 1.0` are clamped to `1.0`.
    /// 3. **Shadow/highlight tone curve**: Evaluated in Q30 via a monotone
    ///    Fritsch-Butland cubic Hermite spline (pure rational + polynomial
    ///    arithmetic) over `desc.tone.curve`, clamped to `[0, 1]`.
    /// 4. **sRGB OETF (IEC 61966-2-1)**:
    ///    - If `v <= 0.0031308` (`v * 10_000_000 <= 31_308`), `y = (323 / 25) * v`.
    ///    - Else `v^(5/12) = (cbrt(sqrt(sqrt(v))))^5` computed in Q32 using
    ///      exact integer square root and cube root (`u128`), followed by
    ///      `y = (211 * v^(5/12) - 11) / 200`.
    /// 5. **Quantization**: `T[t] = round(255 * y)` clamped to `[0, 255]`.
    pub fn build(desc: &DevDescriptor, kernels: &FusedKernels) -> Result<Self, DngError> {
        desc.validate()?;
        let n = kernels.table_size()?;
        let white_range = desc.white_range()? as u128;

        let ev = desc.tone.exposure_ev_hundredths;
        let int_ev = ev.div_euclid(100);
        let rem_ev = ev.rem_euclid(100) as u32;
        let frac_gain_q30 = pow2_frac_q30(rem_ev);

        let spline = HermiteSplineQ30::new(&desc.tone.curve);
        let zero_out = quantize_srgb_q30(spline.eval_q30(0));
        let one_out = quantize_srgb_q30(spline.eval_q30(Q30_ONE));

        let mut entries = Vec::with_capacity(n);
        for t in 0..n {
            let x_lin = kernels.lo + t as i64;
            if x_lin <= 0 {
                entries.push(zero_out);
                continue;
            }
            let u_q30 = apply_exposure_and_clamp_q30(
                x_lin as u128,
                white_range,
                int_ev,
                frac_gain_q30,
            );
            if u_q30 >= Q30_ONE {
                entries.push(one_out);
                continue;
            }
            let toned_q30 = spline.eval_q30(u_q30);
            entries.push(quantize_srgb_q30(toned_q30));
        }

        Ok(Self {
            lo: kernels.lo,
            hi: kernels.hi,
            entries,
        })
    }
}

/// Computes `round(ln(2) * 2^60)` in pure integer arithmetic via
/// `ln(2) = 2 * sum_{j >= 0} 1 / ((2j + 1) * 3^(2j + 1))` at Q80 precision.
pub(crate) fn ln2_q60() -> u128 {
    let mut term_pow = (1u128 << 80) / 3;
    let mut sum: u128 = 0;
    let mut j: u128 = 0;
    while term_pow > 0 {
        sum += term_pow / (2 * j + 1);
        term_pow /= 9;
        j += 1;
    }
    ((2 * sum) + (1u128 << 19)) >> 20
}

/// Computes `round(2^(k / 100) * 2^30)` for `k in 0..100` in pure integer arithmetic.
pub(crate) fn pow2_frac_q30(k: u32) -> u128 {
    debug_assert!(k < 100);
    if k == 0 {
        return Q30_ONE_U128;
    }
    let ln2 = ln2_q60();
    let x_q60 = (u128::from(k) * ln2 + 50) / 100;
    let mut sum = 1u128 << 60;
    let mut term = 1u128 << 60;
    for n in 1u128..=28 {
        term = ((term * x_q60) + (1u128 << 59)) >> 60;
        term /= n;
        if term == 0 {
            break;
        }
        sum += term;
    }
    (sum + (1u128 << 29)) >> 30
}

/// Computes `clamp(round((x_lin / white_range) * 2^int_ev * (frac_gain_q30 / 2^30) * 2^30), 0, 2^30)`.
#[inline]
fn apply_exposure_and_clamp_q30(
    x_lin: u128,
    white_range: u128,
    int_ev: i32,
    frac_gain_q30: u128,
) -> u64 {
    let (num, den) = if int_ev >= 0 {
        let shift = int_ev as u32;
        // Early saturation check before shifting left.
        let threshold = (white_range << 30).div_ceil(frac_gain_q30);
        if (x_lin << shift) >= threshold {
            return Q30_ONE;
        }
        ((x_lin << shift) * frac_gain_q30, white_range)
    } else {
        let shift = (-int_ev) as u32;
        (x_lin * frac_gain_q30, white_range << shift)
    };

    let val = (num + (den >> 1)) / den;
    if val >= Q30_ONE_U128 {
        Q30_ONE
    } else {
        val as u64
    }
}

/// Exact integer `round(sqrt(n))` for `n <= 2^126`.
#[inline]
pub(crate) fn isqrt_round_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let mut x = 1u128 << bits.div_ceil(2);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            break;
        }
        x = next;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    while x * x > n {
        x -= 1;
    }
    // sqrt(n) >= x + 0.5 iff n >= x^2 + x + 1, i.e., n - x^2 > x.
    if n - x * x > x {
        x + 1
    } else {
        x
    }
}

/// Exact integer `round(cbrt(n))` for `n <= 2^96` (so `(2*x + 1)^3 < 2^100 < u128::MAX`).
#[inline]
pub(crate) fn icbrt_round_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let mut x = 1u128 << bits.div_ceil(3);
    loop {
        let next = (2 * x + n / (x * x)) / 3;
        if next >= x {
            break;
        }
        x = next;
    }
    while (x + 1) * (x + 1) * (x + 1) <= n {
        x += 1;
    }
    while x * x * x > n {
        x -= 1;
    }
    let mid_num = 2 * x + 1;
    if 8 * n >= mid_num * mid_num * mid_num {
        x + 1
    } else {
        x
    }
}

/// Evaluates the IEC 61966-2-1 sRGB OETF in pure integer arithmetic and
/// quantizes to `u8` in `[0, 255]` (`round(255 * srgb(v))`).
#[inline]
pub(crate) fn quantize_srgb_q30(v_q30: u64) -> u8 {
    if v_q30 == 0 {
        return 0;
    }
    if v_q30 >= Q30_ONE {
        return 255;
    }

    let v = u128::from(v_q30);
    // Linear segment: v <= 0.0031308 = 31_308 / 10_000_000.
    let srgb_q32 = if v * 10_000_000 <= 31_308 * Q30_ONE_U128 {
        // 12.92 * v = (323 / 25) * v, shifted from Q30 to Q32.
        let v_q32 = v << 2;
        (323 * v_q32 + 12) / 25
    } else {
        // Power segment: 1.055 * v^(5/12) - 0.055, using v^(5/12) = cbrt(sqrt(sqrt(v)))^5.
        let v_q32 = v << 2;
        let s1 = isqrt_round_u128(v_q32 << Q32_SHIFT);
        let s2 = isqrt_round_u128(s1 << Q32_SHIFT);
        let w = icbrt_round_u128(s2 << (2 * Q32_SHIFT));
        let w2 = (w * w + (1u128 << (Q32_SHIFT - 1))) >> Q32_SHIFT;
        let w4 = (w2 * w2 + (1u128 << (Q32_SHIFT - 1))) >> Q32_SHIFT;
        let w5 = (w4 * w + (1u128 << (Q32_SHIFT - 1))) >> Q32_SHIFT;
        let num = (211 * w5).saturating_sub(11 * Q32_ONE);
        (num + 100) / 200
    };

    let q = (255 * srgb_q32 + (1u128 << (Q32_SHIFT - 1))) >> Q32_SHIFT;
    q.min(255) as u8
}

/// Precomputed monotone Fritsch-Butland cubic Hermite spline in Q30 integer arithmetic.
struct HermiteSplineQ30 {
    pts: Vec<TonePoint>,
    tangents_q30: Vec<u128>,
}

impl HermiteSplineQ30 {
    fn new(curve: &[TonePoint]) -> Self {
        if curve.is_empty() {
            return Self {
                pts: Vec::new(),
                tangents_q30: Vec::new(),
            };
        }
        let n = curve.len();
        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let dx = u128::from(curve[k + 1].x - curve[k].x);
            let dy = u128::from(curve[k + 1].y - curve[k].y);
            h.push(dx);
            delta.push(((dy << Q30_SHIFT) + (dx >> 1)) / dx);
        }

        let mut m = vec![0u128; n];
        m[0] = delta[0];
        m[n - 1] = delta[n - 2];
        for k in 1..(n - 1) {
            let d0 = delta[k - 1];
            let d1 = delta[k];
            if d0 == 0 || d1 == 0 {
                m[k] = 0;
            } else {
                let w1 = 2 * h[k] + h[k - 1];
                let w2 = h[k] + 2 * h[k - 1];
                let num = (w1 + w2) * d0 * d1;
                let den = w1 * d1 + w2 * d0;
                let hm = (num + (den >> 1)) / den;
                let cap = 3 * d0.min(d1);
                m[k] = hm.min(cap);
            }
        }

        Self {
            pts: curve.to_vec(),
            tangents_q30: m,
        }
    }

    #[inline]
    fn eval_q30(&self, u_q30: u64) -> u64 {
        if self.pts.is_empty() {
            return u_q30;
        }
        let scale = u128::from(TONE_POINT_MAX);
        let u_scaled = u128::from(u_q30) * scale;

        // Binary search for segment k with pts[k].x <= u <= pts[k+1].x.
        let mut lo = 0usize;
        let mut hi = self.pts.len() - 2;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if (u128::from(self.pts[mid].x) << Q30_SHIFT) <= u_scaled {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let k = lo;

        let x0 = u128::from(self.pts[k].x);
        let x1 = u128::from(self.pts[k + 1].x);
        let dx = x1 - x0;
        let offset = u_scaled.saturating_sub(x0 << Q30_SHIFT);
        let t_u128 = ((offset + (dx >> 1)) / dx).min(Q30_ONE_U128);

        let t = t_u128 as i128;
        let half = Q30_ONE_I128 >> 1;
        let t2 = (t * t + half) >> Q30_SHIFT;
        let t3 = (t2 * t + half) >> Q30_SHIFT;

        let h00 = 2 * t3 - 3 * t2 + Q30_ONE_I128;
        let h10 = t3 - 2 * t2 + t;
        let h01 = -2 * t3 + 3 * t2;
        let h11 = t3 - t2;

        let scale_i = i128::from(TONE_POINT_MAX);
        let half_s = scale_i >> 1;
        let y0 = ((i128::from(self.pts[k].y) << Q30_SHIFT) + half_s) / scale_i;
        let y1 = ((i128::from(self.pts[k + 1].y) << Q30_SHIFT) + half_s) / scale_i;
        let dx_i = dx as i128;
        let hm0 = (dx_i * (self.tangents_q30[k] as i128) + half_s) / scale_i;
        let hm1 = (dx_i * (self.tangents_q30[k + 1] as i128) + half_s) / scale_i;

        let val = (h00 * y0 + h10 * hm0 + h01 * y1 + h11 * hm1 + half) >> Q30_SHIFT;
        val.clamp(0, Q30_ONE_I128) as u64
    }
}

/// Floating-point monotone Fritsch-Butland cubic Hermite spline (for `develop_f64`).
#[cfg(feature = "std")]
pub(crate) struct HermiteSplineF64 {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ms: Vec<f64>,
}

#[cfg(feature = "std")]
impl HermiteSplineF64 {
    pub(crate) fn new(curve: &[TonePoint]) -> Self {
        if curve.is_empty() {
            return Self {
                xs: Vec::new(),
                ys: Vec::new(),
                ms: Vec::new(),
            };
        }
        let scale = f64::from(TONE_POINT_MAX);
        let xs: Vec<f64> = curve.iter().map(|p| f64::from(p.x) / scale).collect();
        let ys: Vec<f64> = curve.iter().map(|p| f64::from(p.y) / scale).collect();
        let n = curve.len();
        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let dx = xs[k + 1] - xs[k];
            h.push(dx);
            delta.push((ys[k + 1] - ys[k]) / dx);
        }
        let mut ms = vec![0.0; n];
        ms[0] = delta[0];
        ms[n - 1] = delta[n - 2];
        for k in 1..(n - 1) {
            let d0 = delta[k - 1];
            let d1 = delta[k];
            if d0 == 0.0 || d1 == 0.0 {
                ms[k] = 0.0;
            } else {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                let hm = (w1 + w2) / (w1 / d0 + w2 / d1);
                ms[k] = hm.min(3.0 * d0.min(d1));
            }
        }
        Self { xs, ys, ms }
    }

    #[inline]
    pub(crate) fn eval(&self, u: f64) -> f64 {
        if self.xs.is_empty() {
            return u;
        }
        let mut lo = 0usize;
        let mut hi = self.xs.len() - 2;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.xs[mid] <= u {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let k = lo;
        let dx = self.xs[k + 1] - self.xs[k];
        let t = ((u - self.xs[k]) / dx).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        (h00 * self.ys[k] + h10 * dx * self.ms[k] + h01 * self.ys[k + 1] + h11 * dx * self.ms[k + 1])
            .clamp(0.0, 1.0)
    }
}

/// Floating-point IEC 61966-2-1 sRGB OETF mapping `[0, 1] -> [0, 1]`.
#[cfg(feature = "std")]
#[inline]
pub(crate) fn srgb_oetf_f64(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        (1.055 * v.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}
