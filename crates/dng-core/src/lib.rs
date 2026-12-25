//! Deterministic integer RAW developer structured as a fused linear map plus
//! one lookup table.
//!
//! # Algebraic Pipeline Structure
//!
//! RAW development from an `N`-bit Bayer sensor frame `b in [0, 2^bits)^(H x W)`
//! to a cropped, optionally redacted 8-bit sRGB image `w in [0, 255]^(H' x W' x 3)`
//! decomposes into exactly two stages:
//!
//! 1. **Fused linear map ([`compile`], [`linear`])**: Black-level subtraction,
//!    per-CFA-position white balance (`wb / 2^g`), Malvar-He-Cutler 5x5
//!    gradient-corrected demosaicing (exact integer taps with denominator 16),
//!    and the 3x3 camera-to-linear-sRGB color matrix (`M / 2^m`) are folded into
//!    12 public 5x5 integer kernels (`4 CFA phases x 3 channels`) sharing one
//!    power-of-two denominator `D = 2^d` and per-phase-channel integer offsets `S`.
//!    Borders use reflect-101 padding, which is a fixed parity-preserving linear
//!    index map. Output cropping selects an even-offset sub-rectangle, and solid
//!    redaction boxes zero all taps so redacted output pixels read no sensor
//!    samples. Every non-redacted output coordinate computes
//!    `x_lin[y, c] = floor((sum_taps k * b + S) / D)`, guaranteed to lie in the
//!    descriptor's worst-case span `[lo, hi]` over all `b in [0, 2^bits)`.
//! 2. **Single nonlinear table lookup ([`Table`])**: One power-of-two table `T`
//!    of size `N <= 2^20` covering `[lo, hi]` maps `t = x_lin - lo` to
//!    `T[t] in [0, 255]`. The table encodes black/white clamping, exposure
//!    compensation, a monotone cubic Hermite shadow/highlight curve, and the
//!    sRGB OETF using pure integer arithmetic, guaranteeing bit-for-bit
//!    reproducibility across all platforms.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

use alloc::{vec, vec::Vec};

pub mod kernel;
pub mod table;
pub mod types;

pub use kernel::{compile, linear, mhc_kernel, reflect_101, FusedKernels, LinearImage, MHC_DENOM_SHIFT};
pub use table::Table;
pub use types::{
    BayerFrame, CfaPhase, CropRect, DevDescriptor, DngError, RedactionBox, SiteKind, ToneParams,
    TonePoint, DEFAULT_KERNEL_SHIFT, MAX_EXPOSURE_EV_HUNDREDTHS, MAX_SHIFT, MAX_TABLE_SIZE,
    OUTPUT_BITS, TONE_POINT_MAX,
};

use kernel::redaction_fill_at;
#[cfg(feature = "std")]
use table::{srgb_oetf_f64, HermiteSplineF64};

/// Develops a Bayer frame using precompiled fused kernels and lookup table.
///
/// Output is interleaved 8-bit RGB (`width * height * 3` bytes) after cropping
/// and redaction: every non-redacted channel equals `table.entries[(x_lin - lo) as usize]`,
/// and every redacted pixel takes its box's public `fill` without reading sensor samples.
pub fn develop_with_compiled(
    frame: &BayerFrame<'_>,
    kernels: &FusedKernels,
    table: &Table,
) -> Result<Vec<u8>, DngError> {
    if table.lo != kernels.lo || table.hi != kernels.hi {
        return Err(DngError::FrameDescriptorMismatch {
            field: "table span",
        });
    }
    let lin = linear(frame, kernels)?;
    let out_w = lin.width;
    let out_h = lin.height;
    let mut out = vec![0u8; out_w * out_h * 3];
    let has_redactions = !kernels.redactions.is_empty();

    for oy in 0..out_h {
        for ox in 0..out_w {
            let base = (oy * out_w + ox) * 3;
            if has_redactions {
                if let Some(fill) = redaction_fill_at(&kernels.redactions, ox, oy) {
                    out[base] = fill[0];
                    out[base + 1] = fill[1];
                    out[base + 2] = fill[2];
                    continue;
                }
            }
            for c in 0..3usize {
                out[base + c] = table.lookup(lin.data[base + c])?;
            }
        }
    }
    Ok(out)
}

/// Develops a Bayer frame into interleaved 8-bit RGB according to `desc`.
///
/// Equivalent to compiling `desc`, building `Table`, running `linear`, and
/// indexing `T[x_lin - lo]` (with redaction fills applied without reading samples).
pub fn develop(frame: &BayerFrame<'_>, desc: &DevDescriptor) -> Result<Vec<u8>, DngError> {
    let kernels = compile(desc)?;
    let table = Table::build(desc, &kernels)?;
    develop_with_compiled(frame, &kernels, &table)
}

/// Floating-point reference developer for fidelity measurement (no kernel fusing,
/// no intermediate rounding until the caller rounds the returned `[0.0, 255.0]` values).
#[cfg(feature = "std")]
pub fn develop_f64(frame: &BayerFrame<'_>, desc: &DevDescriptor) -> Result<Vec<f64>, DngError> {
    frame.validate()?;
    desc.validate()?;
    if frame.cfa != desc.cfa {
        return Err(DngError::FrameDescriptorMismatch { field: "cfa" });
    }
    if frame.bits != desc.bits {
        return Err(DngError::FrameDescriptorMismatch { field: "bits" });
    }
    let crop = desc.resolve_crop(frame.width, frame.height)?;

    let fw = frame.width;
    let fh = frame.height;
    let wb_denom = 2.0_f64.powi(i32::from(desc.wb_shift));
    let mat_denom = 2.0_f64.powi(i32::from(desc.matrix_shift));
    let white_range = desc.white_range()? as f64;
    let exp_gain = 2.0_f64.powf(f64::from(desc.tone.exposure_ev_hundredths) / 100.0);
    let spline = HermiteSplineF64::new(&desc.tone.curve);

    let mut wb_gains_f = [0.0_f64; 4];
    for i in 0..4 {
        wb_gains_f[i] = f64::from(desc.wb_gains[i]) / wb_denom;
    }
    let mut mat_f = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            mat_f[r][c] = f64::from(desc.color_matrix[r][c]) / mat_denom;
        }
    }

    let out_w = crop.width;
    let out_h = crop.height;
    let mut out = vec![0.0_f64; out_w * out_h * 3];
    let has_redactions = !desc.redactions.is_empty();

    for oy in 0..out_h {
        let fy = crop.y + oy;
        let fy_i = fy as isize;
        let rows = [
            reflect_101(fy_i - 2, fh),
            reflect_101(fy_i - 1, fh),
            fy,
            reflect_101(fy_i + 1, fh),
            reflect_101(fy_i + 2, fh),
        ];

        for ox in 0..out_w {
            let base = (oy * out_w + ox) * 3;
            if has_redactions {
                if let Some(fill) = redaction_fill_at(&desc.redactions, ox, oy) {
                    out[base] = f64::from(fill[0]);
                    out[base + 1] = f64::from(fill[1]);
                    out[base + 2] = f64::from(fill[2]);
                    continue;
                }
            }

            let fx = crop.x + ox;
            let fx_i = fx as isize;
            let cols = [
                reflect_101(fx_i - 2, fw),
                reflect_101(fx_i - 1, fw),
                fx,
                reflect_101(fx_i + 1, fw),
                reflect_101(fx_i + 2, fw),
            ];

            // Steps 1 & 2: black subtraction and white balance on the 5x5 neighborhood.
            let mut s1 = [0.0_f64; 25];
            for tr in 0..5usize {
                let r = rows[tr];
                let row_off = r * fw;
                for tc in 0..5usize {
                    let col = cols[tc];
                    let pos = CfaPhase::pos(r, col);
                    let s0 = f64::from(frame.samples[row_off + col]) - f64::from(desc.black[pos]);
                    s1[tr * 5 + tc] = s0 * wb_gains_f[pos];
                }
            }

            // Step 3: Malvar-He-Cutler 5x5 demosaicing (denominator 16).
            let site = desc.cfa.site_at(fy, fx);
            let mut cam = [0.0_f64; 3];
            for u in 0..3usize {
                let h = mhc_kernel(site, u);
                let mut acc = 0.0_f64;
                for i in 0..25usize {
                    acc += (h[i] as f64) * s1[i];
                }
                cam[u] = acc / 16.0;
            }

            // Step 4: 3x3 color matrix.
            for c in 0..3usize {
                let lin = mat_f[c][0] * cam[0] + mat_f[c][1] * cam[1] + mat_f[c][2] * cam[2];
                // Step 5-8: normalize, exposure, clamp to [0, 1], tone curve, sRGB OETF.
                let u_exp = (lin / white_range) * exp_gain;
                let u_clamped = u_exp.clamp(0.0, 1.0);
                let u_toned = spline.eval(u_clamped);
                let srgb = srgb_oetf_f64(u_toned);
                out[base + c] = srgb * 255.0;
            }
        }
    }

    Ok(out)
}

/// 64-bit FNV-1a non-cryptographic digest for pinning golden test outputs.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

#[cfg(all(test, feature = "std"))]
mod unit_tests {
    use super::kernel::reflect_101;
    use super::table::{
        icbrt_round_u128, isqrt_round_u128, ln2_q60, pow2_frac_q30, quantize_srgb_q30,
        srgb_oetf_f64,
    };

    #[test]
    fn reflect_101_preserves_parity_and_matches_known_values() {
        for len in [2usize, 4, 6, 8, 512] {
            for idx in -10isize..(len as isize + 10) {
                let r = reflect_101(idx, len);
                assert!(r < len);
                assert_eq!(
                    r & 1,
                    idx.rem_euclid(2) as usize,
                    "parity mismatch for len={len}, idx={idx} -> {r}"
                );
            }
        }
        assert_eq!(reflect_101(-2, 8), 2);
        assert_eq!(reflect_101(-1, 8), 1);
        assert_eq!(reflect_101(0, 8), 0);
        assert_eq!(reflect_101(7, 8), 7);
        assert_eq!(reflect_101(8, 8), 6);
        assert_eq!(reflect_101(9, 8), 5);
    }

    #[test]
    fn pure_integer_math_matches_f64_reference() {
        // True round(ln(2) * 2^60) = 0x0b17_217f_7d1c_f79b = 799_144_290_325_165_979.
        assert_eq!(ln2_q60(), 0x0b17_217f_7d1c_f79bu128);

        for k in 0u32..100 {
            let got = pow2_frac_q30(k);
            let want = (2.0_f64.powf(f64::from(k) / 100.0) * ((1u64 << 30) as f64)).round() as u128;
            assert!(
                got.abs_diff(want) <= 1,
                "pow2_frac_q30({k}): got={got}, want={want}"
            );
        }

        for n in [0u128, 1, 2, 3, 6, 7, 15, 16, 1000, 1u128 << 64, (1u128 << 64) - 1] {
            let r = isqrt_round_u128(n);
            let f = (n as f64).sqrt().round() as u128;
            assert!(r.abs_diff(f) <= 1, "isqrt_round({n}): got={r}, want={f}");
        }

        for n in [0u128, 1, 2, 3, 4, 7, 8, 9, 26, 27, 28, 1000, 1u128 << 96] {
            let r = icbrt_round_u128(n);
            let f = (n as f64).cbrt().round() as u128;
            assert!(r.abs_diff(f) <= 1, "icbrt_round({n}): got={r}, want={f}");
        }

        // Dense check of integer sRGB OETF vs f64 sRGB OETF.
        let steps = 16_384u64;
        let mut max_diff = 0u8;
        let mut diffs = 0usize;
        for i in 0..=steps {
            let v_q30 = (i << 30) / steps;
            let got = quantize_srgb_q30(v_q30);
            let v_f64 = (v_q30 as f64) / ((1u64 << 30) as f64);
            let exact_f64 = srgb_oetf_f64(v_f64) * 255.0;
            let want = exact_f64.round() as u8;
            let d = got.abs_diff(want);
            if d > 0 {
                diffs += 1;
                // Any 1-LSB difference must be right next to a .5 tie.
                let frac = (exact_f64 - exact_f64.floor() - 0.5).abs();
                assert!(
                    frac < 1e-5,
                    "sRGB mismatch away from half-tie at i={i}: got={got}, want={want}, exact={exact_f64}"
                );
            }
            max_diff = max_diff.max(d);
        }
        assert!(max_diff <= 1);
        assert!(diffs <= 2, "unexpected number of sRGB tie diffs: {diffs}");
    }
}
