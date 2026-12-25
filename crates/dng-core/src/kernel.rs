use alloc::{vec, vec::Vec};

use crate::types::{
    resolve_crop_for, BayerFrame, CfaPhase, CropRect, DevDescriptor, DngError, RedactionBox,
    SiteKind, MAX_TABLE_SIZE,
};

/// Exact denominator shift of the Malvar-He-Cutler 5x5 kernels.
///
/// The published 2004 Malvar-He-Cutler kernels are written with factor `1/8`
/// and half-integer entries (`+1/2`, `-3/2`). Scaling by 2 yields exact
/// integer taps with denominator `16 = 2^4`.
pub const MHC_DENOM_SHIFT: u8 = 4;

const MHC_IDENTITY: [i64; 25] = [
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 16, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
];

/// Green at R or B site (published taps over 8, scaled by 2 to denominator 16).
const MHC_G_AT_RB: [i64; 25] = [
     0,  0, -2,  0,  0,
     0,  0,  4,  0,  0,
    -2,  4,  8,  4, -2,
     0,  0,  4,  0,  0,
     0,  0, -2,  0,  0,
];

/// R at Gr site (or B at Gb site): target color is horizontally adjacent.
const MHC_RB_AT_G_HORIZ: [i64; 25] = [
     0,  0,  1,  0,  0,
     0, -2,  0, -2,  0,
    -2,  8, 10,  8, -2,
     0, -2,  0, -2,  0,
     0,  0,  1,  0,  0,
];

/// R at Gb site (or B at Gr site): target color is vertically adjacent.
const MHC_RB_AT_G_VERT: [i64; 25] = [
     0,  0, -2,  0,  0,
     0, -2,  8, -2,  0,
     1,  0, 10,  0,  1,
     0, -2,  8, -2,  0,
     0,  0, -2,  0,  0,
];

/// R at B site (or B at R site): target color is diagonally adjacent.
const MHC_RB_AT_BR: [i64; 25] = [
     0,  0, -3,  0,  0,
     0,  4,  0,  4,  0,
    -3,  0, 12,  0, -3,
     0,  4,  0,  4,  0,
     0,  0, -3,  0,  0,
];

/// Returns the exact Malvar-He-Cutler 5x5 integer kernel (denominator 16)
/// reconstructing camera channel `cam_ch` (`0=R, 1=G, 2=B`) at `site`.
#[inline]
pub const fn mhc_kernel(site: SiteKind, cam_ch: usize) -> &'static [i64; 25] {
    match (site, cam_ch) {
        (SiteKind::R, 0) | (SiteKind::Gr, 1) | (SiteKind::Gb, 1) | (SiteKind::B, 2) => {
            &MHC_IDENTITY
        }
        (SiteKind::R, 1) | (SiteKind::B, 1) => &MHC_G_AT_RB,
        (SiteKind::Gr, 0) | (SiteKind::Gb, 2) => &MHC_RB_AT_G_HORIZ,
        (SiteKind::Gb, 0) | (SiteKind::Gr, 2) => &MHC_RB_AT_G_VERT,
        (SiteKind::R, 2) | (SiteKind::B, 0) => &MHC_RB_AT_BR,
        _ => &MHC_IDENTITY,
    }
}

/// Reflect-101 border index map (`gfedcb|abcdefgh|gfedcba`).
///
/// For any `len >= 2`, this is a fixed linear index map of period `2 * (len - 1)`:
/// - `idx = -1 -> 1`, `idx = -2 -> 2` (for `len >= 3`; `0` for `len == 2`),
/// - `idx = len -> len - 2`, `idx = len + 1 -> len - 3` (for `len >= 3`; `1` for `len == 2`).
///
/// Because `2 * (len - 1)` is always even, `reflect_101(idx, len) & 1 == idx & 1`
/// for every integer `idx`. Reflected taps therefore always preserve the Bayer
/// CFA phase parity, so the same 12 kernels apply uniformly at borders.
#[inline]
pub fn reflect_101(idx: isize, len: usize) -> usize {
    debug_assert!(len >= 2);
    if idx >= 0 && (idx as usize) < len {
        return idx as usize;
    }
    let period = (2 * (len - 1)) as isize;
    let m = idx.rem_euclid(period) as usize;
    if m < len {
        m
    } else {
        (period as usize) - m
    }
}

/// Rounds `n / 2^shift` to the nearest integer with ties rounded to even.
#[inline]
pub(crate) fn round_div_pow2_even(n: i128, shift: u32) -> i128 {
    if shift == 0 {
        return n;
    }
    let neg = n < 0;
    let mag = n.unsigned_abs();
    let q = mag >> shift;
    let half = 1u128 << (shift - 1);
    let rem = mag & ((1u128 << shift) - 1);
    let rounded = if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    if neg {
        -(rounded as i128)
    } else {
        rounded as i128
    }
}

/// Compiled linear front end: 12 fused 5x5 integer kernels (`4 phases x 3 channels`)
/// with one common power-of-two denominator `D = 2^d` and per-phase-channel offsets `S`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedKernels {
    /// Fused 5x5 tap weights `taps[phase][channel][tr * 5 + tc]`, denominator `D = 2^shift`.
    pub taps: [[[i64; 25]; 3]; 4],
    /// Per-(phase, channel) integer offsets `S[phase][channel]`, folding black-level
    /// subtraction and `+D/2` round-half-up bias.
    pub offsets: [[i64; 3]; 4],
    /// Common denominator exponent `d` (`D = 1 << d`).
    pub shift: u8,
    /// Common power-of-two denominator `D = 1 << shift`.
    pub denom: i64,
    /// Maximum L1 norm over all 12 kernels: `max_{p, c} sum_i |k[p][c][i]|`.
    pub lambda_isp: u64,
    /// Guaranteed minimum `x_lin` over all valid `b in [0, 2^bits)`.
    pub lo: i64,
    /// Guaranteed maximum `x_lin` over all valid `b in [0, 2^bits)`.
    pub hi: i64,
    /// Expected input CFA phase.
    pub cfa: CfaPhase,
    /// Expected input sensor bit depth.
    pub bits: u8,
    /// Output crop rectangle (even offsets).
    pub crop: Option<CropRect>,
    /// Solid redaction boxes in output-cropped coordinates.
    pub redactions: Vec<RedactionBox>,
}

impl FusedKernels {
    /// Returns the guaranteed inclusive linear span `[lo, hi]`.
    #[inline]
    pub const fn span(&self) -> (i64, i64) {
        (self.lo, self.hi)
    }

    /// Computes the power-of-two table size `N` covering `[lo, hi]`, capped at [`MAX_TABLE_SIZE`].
    pub fn table_size(&self) -> Result<usize, DngError> {
        let span_len_i128 = i128::from(self.hi) - i128::from(self.lo) + 1;
        if span_len_i128 <= 0 || span_len_i128 > MAX_TABLE_SIZE as i128 {
            return Err(DngError::TableTooLarge {
                span_len: span_len_i128.max(0) as u64,
                max: MAX_TABLE_SIZE,
            });
        }
        let n = (span_len_i128 as usize).next_power_of_two();
        if n > MAX_TABLE_SIZE {
            return Err(DngError::TableTooLarge {
                span_len: span_len_i128 as u64,
                max: MAX_TABLE_SIZE,
            });
        }
        Ok(n)
    }
}

/// Folds black-level subtraction, 4-phase white balance, Malvar-He-Cutler 5x5
/// demosaicing, and the 3x3 color matrix into 12 integer 5x5 kernels with one
/// common denominator `D = 2^desc.kernel_shift`.
///
/// ### Exact Folding and Rounding Semantics
///
/// At pixel CFA phase `p in 0..4` and tap `(tr, tc) in 0..5 x 0..5` (offset
/// `dr = tr - 2, dc = tc - 2`), the neighbor CFA position is
/// `q = (((p >> 1) ^ (tr & 1)) << 1) | ((p & 1) ^ (tc & 1))` (preserved even
/// across reflect-101 borders). The exact rational numerator at denominator
/// `2^(g + m + 4)` is
///
/// `N_raw[p][c][tr, tc] = wb_gains[q] * sum_{u=0..3} color_matrix[c][u] * mhc[site(p)][u][tr, tc]`.
///
/// Letting `P = g + m + 4` and `d = desc.kernel_shift`:
/// - If `d >= P`, each tap is scaled exactly by `N_raw << (d - P)` (zero rounding).
/// - If `d < P`, each tap is rounded independently by integer round-half-to-even:
///   `k = round_half_even(N_raw / 2^(P - d))`.
///
/// Each per-(phase, channel) offset is then computed from the rounded taps as
/// `S[p][c] = half - sum_{i=0..25} k[p][c][i] * black[q(p, i)]`, where
/// `half = 2^(d - 1)` for `d >= 1` and `0` for `d == 0`. Thus:
/// - A constant black frame (`b = black[pos]`) maps to `x_lin = 0` identically.
/// - `floor((sum k * b + S) / D)` implements exact round-half-up (ties toward `+inf`).
pub fn compile(desc: &DevDescriptor) -> Result<FusedKernels, DngError> {
    desc.validate()?;

    let d = desc.kernel_shift;
    let denom_i128: i128 = 1i128 << d;
    let denom = i64::try_from(denom_i128).map_err(|_| DngError::ArithmeticOverflow)?;
    let half_bias: i128 = if d == 0 { 0 } else { 1i128 << (d - 1) };

    let raw_shift = u32::from(desc.wb_shift)
        + u32::from(desc.matrix_shift)
        + u32::from(MHC_DENOM_SHIFT);
    let target_shift = u32::from(d);

    let mut taps = [[[0i64; 25]; 3]; 4];
    let mut offsets = [[0i64; 3]; 4];
    let mut lambda_isp: u64 = 0;

    let b_max: i128 = (1i128 << desc.bits) - 1;
    let mut lo_global = i128::MAX;
    let mut hi_global = i128::MIN;

    for p in 0..4usize {
        let site = desc.cfa.site_at_pos(p);
        let p_row = (p >> 1) & 1;
        let p_col = p & 1;

        for c in 0..3usize {
            let mut black_dot: i128 = 0;
            let mut l1: u128 = 0;
            let mut pos_sum: i128 = 0;
            let mut neg_sum: i128 = 0;

            for tr in 0..5usize {
                for tc in 0..5usize {
                    let idx = tr * 5 + tc;
                    let q = ((p_row ^ (tr & 1)) << 1) | (p_col ^ (tc & 1));

                    let mut mhc_mix: i128 = 0;
                    for u in 0..3usize {
                        let m_cu = i128::from(desc.color_matrix[c][u]);
                        let h = i128::from(mhc_kernel(site, u)[idx]);
                        mhc_mix += m_cu * h;
                    }
                    let n_raw = i128::from(desc.wb_gains[q]) * mhc_mix;

                    let k_i128 = if target_shift >= raw_shift {
                        let up = target_shift - raw_shift;
                        n_raw
                            .checked_shl(up)
                            .ok_or(DngError::ArithmeticOverflow)?
                    } else {
                        round_div_pow2_even(n_raw, raw_shift - target_shift)
                    };

                    let k = i64::try_from(k_i128).map_err(|_| DngError::ArithmeticOverflow)?;
                    taps[p][c][idx] = k;

                    black_dot = black_dot
                        .checked_add(k_i128 * i128::from(desc.black[q]))
                        .ok_or(DngError::ArithmeticOverflow)?;
                    l1 += k_i128.unsigned_abs();
                    if k_i128 > 0 {
                        pos_sum += k_i128;
                    } else {
                        neg_sum += k_i128;
                    }
                }
            }

            let s_i128 = half_bias
                .checked_sub(black_dot)
                .ok_or(DngError::ArithmeticOverflow)?;
            offsets[p][c] = i64::try_from(s_i128).map_err(|_| DngError::ArithmeticOverflow)?;

            let l1_u64 = u64::try_from(l1).map_err(|_| DngError::ArithmeticOverflow)?;
            if l1_u64 > lambda_isp {
                lambda_isp = l1_u64;
            }

            let min_num = s_i128
                .checked_add(b_max * neg_sum)
                .ok_or(DngError::ArithmeticOverflow)?;
            let max_num = s_i128
                .checked_add(b_max * pos_sum)
                .ok_or(DngError::ArithmeticOverflow)?;

            let lo_pc = min_num.div_euclid(denom_i128);
            let hi_pc = max_num.div_euclid(denom_i128);
            if lo_pc < lo_global {
                lo_global = lo_pc;
            }
            if hi_pc > hi_global {
                hi_global = hi_pc;
            }
        }
    }

    let lo = i64::try_from(lo_global).map_err(|_| DngError::ArithmeticOverflow)?;
    let hi = i64::try_from(hi_global).map_err(|_| DngError::ArithmeticOverflow)?;

    Ok(FusedKernels {
        taps,
        offsets,
        shift: d,
        denom,
        lambda_isp,
        lo,
        hi,
        cfa: desc.cfa,
        bits: desc.bits,
        crop: desc.crop,
        redactions: desc.redactions.clone(),
    })
}

/// Output of the fused linear stage before table lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearImage {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB `x_lin` values, length `width * height * 3`.
    pub data: Vec<i64>,
}

/// Returns the fill value of the last matching redaction box covering `(ox, oy)`, if any.
#[inline]
pub(crate) fn redaction_fill_at(boxes: &[RedactionBox], ox: usize, oy: usize) -> Option<[u8; 3]> {
    let mut fill = None;
    for r in boxes {
        if r.contains(ox, oy) {
            fill = Some(r.fill);
        }
    }
    fill
}

/// Evaluates the fused linear map `x_lin[y, c] = floor((sum_taps k * b + S) / D)`.
///
/// - Applies reflect-101 border padding on `frame`.
/// - Crops to `kernels.crop` (even offsets), or the full frame if `None`.
/// - Pixels inside any redaction box read no sensor samples and receive `kernels.lo`.
/// - Every returned value is guaranteed to lie in `[kernels.lo, kernels.hi]`.
pub fn linear(frame: &BayerFrame<'_>, kernels: &FusedKernels) -> Result<LinearImage, DngError> {
    frame.validate()?;
    if frame.cfa != kernels.cfa {
        return Err(DngError::FrameDescriptorMismatch { field: "cfa" });
    }
    if frame.bits != kernels.bits {
        return Err(DngError::FrameDescriptorMismatch { field: "bits" });
    }
    let crop = resolve_crop_for(kernels.crop, frame.width, frame.height)?;

    let out_w = crop.width;
    let out_h = crop.height;
    let mut data = vec![0i64; out_w * out_h * 3];
    let denom = i128::from(kernels.denom);
    let fw = frame.width;
    let fh = frame.height;
    let has_redactions = !kernels.redactions.is_empty();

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
            let out_base = (oy * out_w + ox) * 3;
            if has_redactions && redaction_fill_at(&kernels.redactions, ox, oy).is_some() {
                // Redacted pixel: all taps are zero; read no sensor samples.
                data[out_base] = kernels.lo;
                data[out_base + 1] = kernels.lo;
                data[out_base + 2] = kernels.lo;
                continue;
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

            let mut patch = [0i128; 25];
            for tr in 0..5usize {
                let row_off = rows[tr] * fw;
                for tc in 0..5usize {
                    patch[tr * 5 + tc] = i128::from(frame.samples[row_off + cols[tc]]);
                }
            }

            let phase = CfaPhase::pos(fy, fx);
            for c in 0..3usize {
                let k = &kernels.taps[phase][c];
                let mut acc = i128::from(kernels.offsets[phase][c]);
                for i in 0..25usize {
                    acc += i128::from(k[i]) * patch[i];
                }
                data[out_base + c] = acc.div_euclid(denom) as i64;
            }
        }
    }

    Ok(LinearImage {
        width: out_w,
        height: out_h,
        data,
    })
}
