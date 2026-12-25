//! RAW development relation over committed Bayer limbs.
//!
//! A development descriptor compiles (in `zkd-dng-core`) into 12 public `5 x 5` integer kernels
//! `k[p][c]` (CFA phase `p`, output channel `c`), per-(phase, channel) offsets `S[p][c]` and a
//! common denominator `D = 2^d`. For every output channel value `y` of the (cropped) developed
//! image (MCU-major order, [`DevelopOp::out_index`]) the developer computes
//!
//! ```text
//! x_lin[y] = floor(((T b)_y + S[p(y)][c]) / D),     t_y = x_lin[y] - lo in [0, N_T),
//! ```
//!
//! where `T` is the sparse fused operator (25 taps per output value, reflect-101 borders, crop
//! offset, redacted pixels read no samples) and `b` is the raw sensor frame. The relation proved
//! over the committed limb vector `b = b_lo + 128 b_hi` is
//!
//! ```text
//! (T b)_y = D * t_y + rem_y - S'_y,     rem_y in [0, D),
//! ```
//!
//! with the shifted public offset `S'_y = S[p][c] - D * lo` outside redaction boxes. Inside a
//! box all taps are zero and `S'_y = D * t_fill[c]`, where `t_fill[c]` is a table index whose
//! entry is the box fill (`rem_y = 0`); the lookup then yields the fill without a separate
//! selector. A descriptor whose fill has no table preimage is rejected.
//!
//! The table index vector `t` is never committed: its multilinear extension is the implicit
//! quotient `t~(rho) = D^{-1} ((T b)~(rho) + S'~(rho) - rem~(rho))`, and the table lookup consumes
//! that evaluation. [`DevelopOp`] provides the prover's witness `(t, rem)`, the sum-check weight
//! table `q = T'^T eq(rho, .)` over the committed limb positions, and the verifier's evaluation
//! of `q~(sigma)` and `S'~(rho)`.

use crate::fext::Fq4;
use crate::field::{F, P};
use crate::greyhound;
use crate::rel::i64_to_f;
use crate::ring::D as RING_D;
use crate::sumcheck_ext::{eq_table_ext, Transcript};
use std::sync::atomic::Ordering;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use zkd_dng_core::{
    compile, reflect_101, CfaPhase, DevDescriptor, DngError, FusedKernels, Table, MAX_TABLE_SIZE,
};

/// Bits per Bayer limb.
const LIMB_BITS: u32 = 7;
/// Limb radix `128`.
const LIMB_RADIX: u64 = 1 << LIMB_BITS;
/// Largest sample the limb split represents (`2^14 - 1`).
const SAMPLE_MASK: u16 = (1 << (2 * LIMB_BITS)) - 1;
/// Samples per committed ring element (two limbs per sample).
const SAMPLES_PER_RING: usize = RING_D / 2;

/// Domain tag of the canonical descriptor encoding.
const DESC_ENCODING_DOMAIN: &[u8] = b"zkdrk-dev-desc-v1";

/// Reasons a development statement is rejected before proving or verifying.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DevelopError {
    /// The descriptor does not compile or its table does not build.
    Descriptor(DngError),
    /// The frame geometry is odd, too small or exceeds the commitment capacity.
    Geometry(&'static str),
    /// The exact Euclidean lifting bound `B_max Lambda + max|S'| + (D - 1) + D (N - 1) < q` fails.
    LiftingBound,
    /// A redaction fill value has no preimage in the tone table.
    UnrepresentableFill { box_index: usize, channel: usize, value: u8 },
    /// The supplied frame has the wrong length or a sample above the sensor range.
    Frame(&'static str),
}

impl std::fmt::Display for DevelopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DevelopError {}

/// Canonical little-endian encoding of a development descriptor (every field, fixed order).
pub fn encode_descriptor(desc: &DevDescriptor) -> Vec<u8> {
    let mut out = Vec::with_capacity(160 + 16 * desc.redactions.len() + 4 * desc.tone.curve.len());
    out.extend_from_slice(DESC_ENCODING_DOMAIN);
    out.push(desc.cfa as u8);
    out.push(desc.bits);
    for b in desc.black {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.extend_from_slice(&desc.white.to_le_bytes());
    for g in desc.wb_gains {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out.push(desc.wb_shift);
    for row in desc.color_matrix {
        for v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out.push(desc.matrix_shift);
    out.push(desc.kernel_shift);
    match desc.crop {
        None => out.push(0),
        Some(c) => {
            out.push(1);
            for v in [c.x, c.y, c.width, c.height] {
                out.extend_from_slice(&(v as u64).to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(desc.redactions.len() as u64).to_le_bytes());
    for r in &desc.redactions {
        for v in [r.x, r.y, r.width, r.height] {
            out.extend_from_slice(&(v as u64).to_le_bytes());
        }
        out.extend_from_slice(&r.fill);
    }
    out.extend_from_slice(&desc.tone.exposure_ev_hundredths.to_le_bytes());
    out.extend_from_slice(&(desc.tone.curve.len() as u64).to_le_bytes());
    for p in &desc.tone.curve {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
    out.push(desc.output_bits);
    out
}

/// Compiled public operator of one development statement on a `frame_w x frame_h` Bayer frame
/// committed in a `(m_v, r_v)` limb layout.
#[derive(Clone, Debug)]
pub struct DevelopOp {
    pub frame_w: usize,
    pub frame_h: usize,
    pub crop_x: usize,
    pub crop_y: usize,
    pub out_w: usize,
    pub out_h: usize,
    pub kernels: FusedKernels,
    pub table: Table,
    /// Table index of each box's fill, per channel.
    pub box_t: Vec<[u32; 3]>,
    pub m_v: usize,
    pub r_v: usize,
    /// Canonical descriptor encoding (absorbed into the transcript).
    pub encoding: Vec<u8>,
    #[cfg(test)]
    taps_f: [[[F; 25]; 3]; 4],
    /// Reciprocal of `r_v` for exact division of 32-bit numerators.
    r_div: Div32,
}

/// Exact division of `n < 2^32` by a fixed `d` with one 64 x 64 -> 128 multiply-high
/// (`floor(n / d) = (c n) >> 64` with `c = floor((2^64 - 1) / d) + 1`).
#[derive(Clone, Copy, Debug)]
struct Div32 {
    c: u64,
    d: u32,
}

impl Div32 {
    fn new(d: usize) -> Self {
        let d = u32::try_from(d).expect("divisor fits in 32 bits");
        assert!(d > 0);
        Self {
            c: if d == 1 { 0 } else { u64::MAX / u64::from(d) + 1 },
            d,
        }
    }

    /// `(n / d, n % d)` for `n < 2^32`.
    #[inline(always)]
    fn div_rem(self, n: usize) -> (usize, usize) {
        debug_assert!(n <= u32::MAX as usize);
        if self.d == 1 {
            return (n, 0);
        }
        let q = ((u128::from(self.c) * n as u128) >> 64) as usize;
        (q, n - q * self.d as usize)
    }
}

/// Nonzero taps of one CFA phase: offsets `(tr, tc)` in the `5 x 5` window and the three channel
/// weights.
#[derive(Clone, Debug, Default)]
struct PhaseTaps {
    pos: Vec<(usize, usize)>,
    k: Vec<[i64; 3]>,
}

/// Nonzero `i32` taps of one CFA phase grouped by filter row `tr in 0..5` (`(tc, [k_r, k_g, k_b])`).
#[derive(Clone, Debug, Default)]
struct RowTapsI32 {
    by_row: [Vec<(usize, [i32; 3])>; 5],
}

/// Scalar `i32` reference for one interior 16-pixel MCU row (8 even + 8 odd CFA pixels).
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
#[allow(clippy::too_many_arguments)]
fn conv_interior_row_16_scalar(
    samples: &[u16],
    frame_w: usize,
    fy: usize,
    fx0: usize,
    taps_ev: &RowTapsI32,
    taps_od: &RowTapsI32,
    off_ev: [i32; 3],
    off_od: [i32; 3],
    shift: u32,
    lo: i32,
    rem_mask: i32,
    n_t: i32,
    t_ev: &mut [[u32; 8]; 3],
    t_od: &mut [[u32; 8]; 3],
    r_ev: &mut [[u32; 8]; 3],
    r_od: &mut [[u32; 8]; 3],
) -> bool {
    let mut ok = true;
    for k in 0..8 {
        let mut a_ev = off_ev;
        let mut a_od = off_od;
        for tr in 0..5 {
            let row = (fy + tr - 2) * frame_w + fx0 - 2 + 2 * k;
            for &(tc, kv) in &taps_ev.by_row[tr] {
                let s = i32::from(samples[row + tc]);
                a_ev[0] += kv[0] * s;
                a_ev[1] += kv[1] * s;
                a_ev[2] += kv[2] * s;
            }
            for &(tc, kv) in &taps_od.by_row[tr] {
                let s = i32::from(samples[row + 1 + tc]);
                a_od[0] += kv[0] * s;
                a_od[1] += kv[1] * s;
                a_od[2] += kv[2] * s;
            }
        }
        for c in 0..3 {
            let te = (a_ev[c] >> shift) - lo;
            if !(0..n_t).contains(&te) {
                ok = false;
            }
            t_ev[c][k] = te.clamp(0, n_t - 1) as u32;
            r_ev[c][k] = (a_ev[c] & rem_mask) as u32;

            let to = (a_od[c] >> shift) - lo;
            if !(0..n_t).contains(&to) {
                ok = false;
            }
            t_od[c][k] = to.clamp(0, n_t - 1) as u32;
            r_od[c][k] = (a_od[c] & rem_mask) as u32;
        }
    }
    ok
}

/// AVX2 8-wide interior 5x5 Bayer convolution for one 16-pixel MCU row (8 even + 8 odd pixels).
/// Reads `20` consecutive `u16` samples per filter row (`s[0..20]`) via three unaligned loads and
/// splits even/odd phases by masking/shifting 32-bit lanes with zero cross-lane shuffles.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_interior_row_16_avx2(
    samples: &[u16],
    frame_w: usize,
    fy: usize,
    fx0: usize,
    taps_ev: &RowTapsI32,
    taps_od: &RowTapsI32,
    off_ev: [i32; 3],
    off_od: [i32; 3],
    shift: u32,
    lo: i32,
    rem_mask: i32,
    n_t: i32,
    t_ev: &mut [[u32; 8]; 3],
    t_od: &mut [[u32; 8]; 3],
    r_ev: &mut [[u32; 8]; 3],
    r_od: &mut [[u32; 8]; 3],
) -> bool {
    use core::arch::x86_64::*;
    debug_assert!(fy >= 2 && (fy + 2) * frame_w + fx0 + 18 <= samples.len());
    let mut acc_ev = [
        _mm256_set1_epi32(off_ev[0]),
        _mm256_set1_epi32(off_ev[1]),
        _mm256_set1_epi32(off_ev[2]),
    ];
    let mut acc_od = [
        _mm256_set1_epi32(off_od[0]),
        _mm256_set1_epi32(off_od[1]),
        _mm256_set1_epi32(off_od[2]),
    ];
    let mask16 = _mm256_set1_epi32(0xFFFF);
    let sp = samples.as_ptr();
    for tr in 0..5 {
        let rp = sp.add((fy + tr - 2) * frame_w + fx0 - 2);
        let w0 = _mm256_loadu_si256(rp as *const __m256i);
        let w2 = _mm256_loadu_si256(rp.add(2) as *const __m256i);
        let w4 = _mm256_loadu_si256(rp.add(4) as *const __m256i);
        let ev0 = _mm256_and_si256(w0, mask16);
        let od0 = _mm256_srli_epi32::<16>(w0);
        let ev1 = _mm256_and_si256(w2, mask16);
        let od1 = _mm256_srli_epi32::<16>(w2);
        let ev2 = _mm256_and_si256(w4, mask16);
        let od2 = _mm256_srli_epi32::<16>(w4);
        let ev = [ev0, od0, ev1, od1, ev2];
        let od = [od0, ev1, od1, ev2, od2];
        for &(tc, kv) in &taps_ev.by_row[tr] {
            let s = ev[tc];
            for c in 0..3 {
                if kv[c] != 0 {
                    acc_ev[c] = _mm256_add_epi32(acc_ev[c], _mm256_mullo_epi32(s, _mm256_set1_epi32(kv[c])));
                }
            }
        }
        for &(tc, kv) in &taps_od.by_row[tr] {
            let s = od[tc];
            for c in 0..3 {
                if kv[c] != 0 {
                    acc_od[c] = _mm256_add_epi32(acc_od[c], _mm256_mullo_epi32(s, _mm256_set1_epi32(kv[c])));
                }
            }
        }
    }
    let sh = _mm_cvtsi32_si128(shift as i32);
    let v_lo = _mm256_set1_epi32(lo);
    let v_mask = _mm256_set1_epi32(rem_mask);
    let v_zero = _mm256_setzero_si256();
    let v_max = _mm256_set1_epi32(n_t - 1);
    let mut bad = v_zero;
    for c in 0..3 {
        let te = _mm256_sub_epi32(_mm256_sra_epi32(acc_ev[c], sh), v_lo);
        bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi32(v_zero, te), _mm256_cmpgt_epi32(te, v_max)));
        let te_c = _mm256_min_epi32(_mm256_max_epi32(te, v_zero), v_max);
        let re = _mm256_and_si256(acc_ev[c], v_mask);
        _mm256_storeu_si256(t_ev[c].as_mut_ptr() as *mut __m256i, te_c);
        _mm256_storeu_si256(r_ev[c].as_mut_ptr() as *mut __m256i, re);

        let to = _mm256_sub_epi32(_mm256_sra_epi32(acc_od[c], sh), v_lo);
        bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi32(v_zero, to), _mm256_cmpgt_epi32(to, v_max)));
        let to_c = _mm256_min_epi32(_mm256_max_epi32(to, v_zero), v_max);
        let ro = _mm256_and_si256(acc_od[c], v_mask);
        _mm256_storeu_si256(t_od[c].as_mut_ptr() as *mut __m256i, to_c);
        _mm256_storeu_si256(r_od[c].as_mut_ptr() as *mut __m256i, ro);
    }
    _mm256_testz_si256(bad, bad) != 0
}

/// AArch64 NEON 4-wide interior 5x5 Bayer convolution for one 16-pixel MCU row (two 8-pixel halves).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_interior_row_16_neon(
    samples: &[u16],
    frame_w: usize,
    fy: usize,
    fx0: usize,
    taps_ev: &RowTapsI32,
    taps_od: &RowTapsI32,
    off_ev: [i32; 3],
    off_od: [i32; 3],
    shift: u32,
    lo: i32,
    rem_mask: i32,
    n_t: i32,
    t_ev: &mut [[u32; 8]; 3],
    t_od: &mut [[u32; 8]; 3],
    r_ev: &mut [[u32; 8]; 3],
    r_od: &mut [[u32; 8]; 3],
) -> bool {
    use core::arch::aarch64::*;
    debug_assert!(fy >= 2 && (fy + 2) * frame_w + fx0 + 18 <= samples.len());
    let mask16 = vdupq_n_u32(0xFFFF);
    let v_neg_sh = vdupq_n_s32(-(shift as i32));
    let v_lo = vdupq_n_s32(lo);
    let v_mask = vdupq_n_s32(rem_mask);
    let v_zero = vdupq_n_s32(0);
    let v_max = vdupq_n_s32(n_t - 1);
    let mut bad = vdupq_n_u32(0);
    let sp = samples.as_ptr();
    for half in 0..2 {
        let fx_h = fx0 + 8 * half;
        let mut acc_ev = [vdupq_n_s32(off_ev[0]), vdupq_n_s32(off_ev[1]), vdupq_n_s32(off_ev[2])];
        let mut acc_od = [vdupq_n_s32(off_od[0]), vdupq_n_s32(off_od[1]), vdupq_n_s32(off_od[2])];
        for tr in 0..5 {
            let rp = sp.add((fy + tr - 2) * frame_w + fx_h - 2);
            let w0 = vld1q_u32(rp as *const u32);
            let w2 = vld1q_u32(rp.add(2) as *const u32);
            let w4 = vld1q_u32(rp.add(4) as *const u32);
            let ev0 = vreinterpretq_s32_u32(vandq_u32(w0, mask16));
            let od0 = vreinterpretq_s32_u32(vshrq_n_u32::<16>(w0));
            let ev1 = vreinterpretq_s32_u32(vandq_u32(w2, mask16));
            let od1 = vreinterpretq_s32_u32(vshrq_n_u32::<16>(w2));
            let ev2 = vreinterpretq_s32_u32(vandq_u32(w4, mask16));
            let od2 = vreinterpretq_s32_u32(vshrq_n_u32::<16>(w4));
            let ev = [ev0, od0, ev1, od1, ev2];
            let od = [od0, ev1, od1, ev2, od2];
            for &(tc, kv) in &taps_ev.by_row[tr] {
                let s = ev[tc];
                for c in 0..3 {
                    if kv[c] != 0 {
                        acc_ev[c] = vmlaq_n_s32(acc_ev[c], s, kv[c]);
                    }
                }
            }
            for &(tc, kv) in &taps_od.by_row[tr] {
                let s = od[tc];
                for c in 0..3 {
                    if kv[c] != 0 {
                        acc_od[c] = vmlaq_n_s32(acc_od[c], s, kv[c]);
                    }
                }
            }
        }
        for c in 0..3 {
            let te = vsubq_s32(vshlq_s32(acc_ev[c], v_neg_sh), v_lo);
            bad = vorrq_u32(bad, vorrq_u32(vcltq_s32(te, v_zero), vcgtq_s32(te, v_max)));
            let te_c = vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(te, v_zero), v_max));
            let re = vreinterpretq_u32_s32(vandq_s32(acc_ev[c], v_mask));
            vst1q_u32(t_ev[c].as_mut_ptr().add(4 * half), te_c);
            vst1q_u32(r_ev[c].as_mut_ptr().add(4 * half), re);

            let to = vsubq_s32(vshlq_s32(acc_od[c], v_neg_sh), v_lo);
            bad = vorrq_u32(bad, vorrq_u32(vcltq_s32(to, v_zero), vcgtq_s32(to, v_max)));
            let to_c = vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(to, v_zero), v_max));
            let ro = vreinterpretq_u32_s32(vandq_s32(acc_od[c], v_mask));
            vst1q_u32(t_od[c].as_mut_ptr().add(4 * half), to_c);
            vst1q_u32(r_od[c].as_mut_ptr().add(4 * half), ro);
        }
    }
    vmaxvq_u32(bad) == 0
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn conv_interior_row_16(
    samples: &[u16],
    frame_w: usize,
    fy: usize,
    fx0: usize,
    taps_ev: &RowTapsI32,
    taps_od: &RowTapsI32,
    off_ev: [i32; 3],
    off_od: [i32; 3],
    shift: u32,
    lo: i32,
    rem_mask: i32,
    n_t: i32,
    t_ev: &mut [[u32; 8]; 3],
    t_od: &mut [[u32; 8]; 3],
    r_ev: &mut [[u32; 8]; 3],
    r_od: &mut [[u32; 8]; 3],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2 and caller checked interior bounds.
        return unsafe {
            conv_interior_row_16_avx2(
                samples, frame_w, fy, fx0, taps_ev, taps_od, off_ev, off_od, shift, lo, rem_mask,
                n_t, t_ev, t_od, r_ev, r_od,
            )
        };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on AArch64 and caller checked interior bounds.
        unsafe {
            conv_interior_row_16_neon(
                samples, frame_w, fy, fx0, taps_ev, taps_od, off_ev, off_od, shift, lo, rem_mask,
                n_t, t_ev, t_od, r_ev, r_od,
            )
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    conv_interior_row_16_scalar(
        samples, frame_w, fy, fx0, taps_ev, taps_od, off_ev, off_od, shift, lo, rem_mask, n_t,
        t_ev, t_od, r_ev, r_od,
    )
}

impl DevelopOp {
    /// Compile `desc` for a `frame_w x frame_h` frame committed under `params` and run every
    /// admissibility check (crop inside the frame, limb capacity, table size, exact lifting bound,
    /// representable redaction fills).
    pub fn new(
        desc: &DevDescriptor,
        frame_w: usize,
        frame_h: usize,
        params: &greyhound::Params,
    ) -> Result<Self, DevelopError> {
        if frame_w < 4 || frame_h < 4 || !frame_w.is_multiple_of(2) || !frame_h.is_multiple_of(2) {
            return Err(DevelopError::Geometry("frame dimensions must be even and >= 4"));
        }
        if !params.m.is_power_of_two() || params.r == 0 {
            return Err(DevelopError::Geometry("invalid commitment layout"));
        }
        let limbs = 2usize
            .checked_mul(frame_w)
            .and_then(|v| v.checked_mul(frame_h))
            .ok_or(DevelopError::Geometry("frame too large"))?;
        if limbs > RING_D * params.m * params.r {
            return Err(DevelopError::Geometry("frame exceeds the commitment capacity"));
        }
        let kernels = compile(desc).map_err(DevelopError::Descriptor)?;
        let table = Table::build(desc, &kernels).map_err(DevelopError::Descriptor)?;
        if table.size() > MAX_TABLE_SIZE || table.lo != kernels.lo || table.hi != kernels.hi {
            return Err(DevelopError::Geometry("table span mismatch"));
        }
        let (crop_x, crop_y, out_w, out_h) = match desc.crop {
            None => (0, 0, frame_w, frame_h),
            Some(c) => {
                if !c.x.is_multiple_of(2)
                    || !c.y.is_multiple_of(2)
                    || c.width == 0
                    || c.height == 0
                    || c.x + c.width > frame_w
                    || c.y + c.height > frame_h
                {
                    return Err(DevelopError::Geometry("crop outside the frame or odd offset"));
                }
                (c.x, c.y, c.width, c.height)
            }
        };

        // Exact lifting bound: every term is computed in i128 against q.
        let d = i128::from(kernels.denom);
        let n_t = table.size() as i128;
        let b_max = (1i128 << desc.bits) - 1;
        let mut max_s = 0i128;
        for p in 0..4 {
            for c in 0..3 {
                let s = i128::from(kernels.offsets[p][c]) - d * i128::from(kernels.lo);
                max_s = max_s.max(s.abs());
            }
        }
        max_s = max_s.max(d * (n_t - 1));
        let lift = b_max * i128::from(kernels.lambda_isp) + max_s + (d - 1) + d * (n_t - 1);
        if lift >= P as i128 {
            return Err(DevelopError::LiftingBound);
        }

        let mut box_t = Vec::with_capacity(desc.redactions.len());
        for (bi, r) in desc.redactions.iter().enumerate() {
            let mut t = [0u32; 3];
            for c in 0..3 {
                let x = table.find_preimage(r.fill[c]).ok_or(DevelopError::UnrepresentableFill {
                    box_index: bi,
                    channel: c,
                    value: r.fill[c],
                })?;
                t[c] = (x - table.lo) as u32;
            }
            box_t.push(t);
        }

        #[cfg(test)]
        let taps_f = {
            let mut taps_f = [[[F::ZERO; 25]; 3]; 4];
            for p in 0..4 {
                for c in 0..3 {
                    for i in 0..25 {
                        taps_f[p][c][i] = i64_to_f(kernels.taps[p][c][i]);
                    }
                }
            }
            taps_f
        };
        Ok(Self {
            frame_w,
            frame_h,
            crop_x,
            crop_y,
            out_w,
            out_h,
            kernels,
            table,
            box_t,
            m_v: params.m,
            r_v: params.r,
            encoding: encode_descriptor(desc),
            #[cfg(test)]
            taps_f,
            r_div: Div32::new(params.r),
        })
    }

    /// Number of output channel values `M = 3 W_1 H_1`.
    #[inline]
    pub fn output_len(&self) -> usize {
        3 * self.out_w * self.out_h
    }

    /// Output index of channel `c` of pixel `(ox, oy)`: `16 x 16` MCUs in raster order, the
    /// pixels of an MCU in raster order, channels interleaved. Rows of MCUs are contiguous (band
    /// `mr` starts at `48 W_1 mr`); an MCU of a band of height `h_b` starts at `48 h_b mc`, and
    /// the right and bottom MCUs keep only their in-frame pixels. A full MCU covers `768 = 12 x 64`
    /// consecutive values, so with `W_1` a multiple of 16 the ring word `j` of an image
    /// commitment holds part `j mod 12` of MCU `j / 12` of its band.
    #[inline]
    pub fn out_index(&self, ox: usize, oy: usize, c: usize) -> usize {
        let (mr, py) = (oy >> 4, oy & 15);
        let (mc, px) = (ox >> 4, ox & 15);
        let hb = (self.out_h - 16 * mr).min(16);
        let wm = (self.out_w - 16 * mc).min(16);
        48 * self.out_w * mr + 48 * hb * mc + 3 * (py * wm + px) + c
    }

    /// Kernel denominator `D = 2^d`.
    #[inline]
    pub fn divisor(&self) -> u64 {
        self.kernels.denom as u64
    }

    /// Kernel shift `d` (number of remainder bit-planes).
    #[inline]
    pub fn shift(&self) -> u32 {
        u32::from(self.kernels.shift)
    }

    /// Tone table size `N_T`.
    #[inline]
    pub fn table_size(&self) -> usize {
        self.table.size()
    }

    /// Index of the last redaction box covering output pixel `(ox, oy)`, if any.
    #[inline]
    pub fn box_at(&self, ox: usize, oy: usize) -> Option<usize> {
        let mut hit = None;
        for (i, r) in self.kernels.redactions.iter().enumerate() {
            if r.contains(ox, oy) {
                hit = Some(i);
            }
        }
        hit
    }

    /// Shifted public offset `S'_y` of channel `c` at output pixel `(ox, oy)`.
    #[inline]
    pub fn offset_at(&self, ox: usize, oy: usize, c: usize) -> i64 {
        match self.box_at(ox, oy) {
            Some(b) => self.kernels.denom * i64::from(self.box_t[b][c]),
            None => {
                let p = CfaPhase::pos(self.crop_y + oy, self.crop_x + ox);
                self.kernels.offsets[p][c] - self.kernels.denom * self.kernels.lo
            }
        }
    }

    /// Reflected frame rows read by output row `oy`.
    #[inline]
    fn src_rows(&self, oy: usize) -> [usize; 5] {
        let fy = (self.crop_y + oy) as isize;
        [
            reflect_101(fy - 2, self.frame_h),
            reflect_101(fy - 1, self.frame_h),
            fy as usize,
            reflect_101(fy + 1, self.frame_h),
            reflect_101(fy + 2, self.frame_h),
        ]
    }

    /// Reflected frame columns read by output column `ox`.
    #[inline]
    fn src_cols(&self, ox: usize) -> [usize; 5] {
        let fx = (self.crop_x + ox) as isize;
        [
            reflect_101(fx - 2, self.frame_w),
            reflect_101(fx - 1, self.frame_w),
            fx as usize,
            reflect_101(fx + 1, self.frame_w),
            reflect_101(fx + 2, self.frame_w),
        ]
    }

    /// Committed ring element index (`chunk * m_v + column`) holding the limbs of sample `s`
    /// under the column-major limb layout, and the coefficient of its low limb.
    #[inline]
    pub fn sample_ring_pos(&self, s: usize) -> (usize, usize) {
        let e = s / SAMPLES_PER_RING;
        let (col, chunk) = self.r_div.div_rem(e);
        (chunk * self.m_v + col, 2 * (s % SAMPLES_PER_RING))
    }

    /// Pack a raw frame into the committed limb witness (`m_v * r_v` ring elements).
    pub fn pack_limbs(&self, samples: &[u16]) -> Result<Vec<[u8; RING_D]>, DevelopError> {
        self.check_frame(samples)?;
        let mut f = vec![[0u8; RING_D]; self.m_v * self.r_v];
        for (s, &b) in samples.iter().enumerate() {
            let (ring, k) = self.sample_ring_pos(s);
            let b = b & SAMPLE_MASK;
            f[ring][k] = (b as u64 % LIMB_RADIX) as u8;
            f[ring][k + 1] = (b as u64 / LIMB_RADIX) as u8;
        }
        Ok(f)
    }

    /// [`Self::pack_limbs`] with `threads` workers, each filling whole chunks of `m_v` rings
    /// (ring `chunk * m_v + col` holds samples `32 e .. 32 e + 32` of `e = col * r_v + chunk`).
    pub fn pack_limbs_par(
        &self,
        samples: &[u16],
        threads: usize,
    ) -> Result<Vec<[u8; RING_D]>, DevelopError> {
        self.check_frame(samples)?;
        let (m, r) = (self.m_v, self.r_v);
        let mut f = vec![[0u8; RING_D]; m * r];
        crate::pool::par_chunks_mut(threads, &mut f, m, |chunk, rings| {
            for (col, ring) in rings.iter_mut().enumerate() {
                let s0 = (col * r + chunk) * SAMPLES_PER_RING;
                if s0 >= samples.len() {
                    break;
                }
                let src = &samples[s0..(s0 + SAMPLES_PER_RING).min(samples.len())];
                for (k, &b) in src.iter().enumerate() {
                    let b = b & SAMPLE_MASK;
                    ring[2 * k] = (b as u64 % LIMB_RADIX) as u8;
                    ring[2 * k + 1] = (b as u64 / LIMB_RADIX) as u8;
                }
            }
        });
        Ok(f)
    }

    fn check_frame(&self, samples: &[u16]) -> Result<(), DevelopError> {
        if samples.len() != self.frame_w * self.frame_h {
            return Err(DevelopError::Frame("sample count does not match the frame geometry"));
        }
        let max = (1u32 << self.kernels.bits) - 1;
        if samples.iter().any(|&s| u32::from(s) > max) {
            return Err(DevelopError::Frame("sample above the sensor range"));
        }
        Ok(())
    }

    /// Nonzero taps of every CFA phase (union over the three channels).
    fn nonzero_taps(&self) -> [PhaseTaps; 4] {
        let mut out: [PhaseTaps; 4] = Default::default();
        for (p, pt) in out.iter_mut().enumerate() {
            let k = &self.kernels.taps[p];
            for i in 0..25 {
                if k[0][i] != 0 || k[1][i] != 0 || k[2][i] != 0 {
                    pt.pos.push((i / 5, i % 5));
                    pt.k.push([k[0][i], k[1][i], k[2][i]]);
                }
            }
        }
        out
    }

    /// Prover witness: table indices `t_y in [0, N_T)` and remainders `rem_y in [0, D)` for every
    /// output channel value, in output order.
    pub fn witness(&self, samples: &[u16], threads: usize) -> Result<(Vec<u32>, Vec<u32>), DevelopError> {
        self.check_frame(samples)?;
        let m = self.output_len();
        let mut t = vec![0u32; m];
        let mut rem = vec![0u32; m];
        // Workers own whole bands of 16 output rows: rows `[16 a, 16 b)` are the contiguous
        // output range `[3 W_1 16 a, 3 W_1 16 b)`.
        let n_bands = self.out_h.div_ceil(16);
        let threads = threads.clamp(1, n_bands.max(1));
        let rows_per = 16 * n_bands.div_ceil(threads);
        let span = rows_per * 3 * self.out_w;
        let n_t = self.table_size() as i64;
        let shift = u32::from(self.kernels.shift);
        assert_eq!(self.kernels.denom, 1i64 << shift, "denominator must be 2^shift");
        let rem_mask = self.kernels.denom - 1;
        let lo = self.kernels.lo;
        let taps = &self.nonzero_taps();
        let failed = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
            for (ti, (t_band, r_band)) in t.chunks_mut(span).zip(rem.chunks_mut(span)).enumerate() {
                let failed = &failed;
                sc.spawn(move || {
                    let oy0 = ti * rows_per;
                    let base = oy0 * 3 * self.out_w;
                    for oy in oy0..(oy0 + rows_per).min(self.out_h) {
                        let rows = self.src_rows(oy).map(|r| r * self.frame_w);
                        for ox in 0..self.out_w {
                            let y0 = self.out_index(ox, oy, 0) - base;
                            if let Some(b) = self.box_at(ox, oy) {
                                for c in 0..3 {
                                    t_band[y0 + c] = self.box_t[b][c];
                                    r_band[y0 + c] = 0;
                                }
                                continue;
                            }
                            let fx = self.crop_x + ox;
                            let cols = if fx >= 2 && fx + 2 < self.frame_w {
                                [fx - 2, fx - 1, fx, fx + 1, fx + 2]
                            } else {
                                self.src_cols(ox)
                            };
                            let p = CfaPhase::pos(self.crop_y + oy, fx);
                            let mut acc = self.kernels.offsets[p];
                            let pt = &taps[p];
                            for (&(tr, tc), k) in pt.pos.iter().zip(&pt.k) {
                                let b = i64::from(samples[rows[tr] + cols[tc]]);
                                acc[0] += k[0] * b;
                                acc[1] += k[1] * b;
                                acc[2] += k[2] * b;
                            }
                            for c in 0..3 {
                                // Euclidean division by D = 2^d: arithmetic shift and mask.
                                let ti = (acc[c] >> shift) - lo;
                                if !(0..n_t).contains(&ti) {
                                    failed.store(true, Ordering::Relaxed);
                                }
                                t_band[y0 + c] = ti.clamp(0, n_t - 1) as u32;
                                r_band[y0 + c] = (acc[c] & rem_mask) as u32;
                            }
                        }
                    }
                });
            }
        });
        if failed.load(Ordering::Relaxed) {
            return Err(DevelopError::Frame("linear value outside the guaranteed span"));
        }
        Ok((t, rem))
    }

    /// Fused SIMD development witness: computes MCU-major table indices `t_idx`, bit-packed
    /// remainder planes `rem_packed[0..d][0..ceil(M/64)]`, developed image bytes `w_1`, and
    /// table multiplicities `mult` in a single parallel pass over `crate::pool` without ever
    /// materializing an unpacked `Vec<u32>` remainder buffer.
    pub fn witness_fused_packed(
        &self,
        samples: &[u16],
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<u64>>, Vec<u8>, Vec<u64>), DevelopError> {
        self.check_frame(samples)?;
        let m = self.output_len();
        let n_t = self.table_size();
        let n_t_i64 = n_t as i64;
        let shift = u32::from(self.kernels.shift);
        let d_planes = shift as usize;
        assert!(
            (1..=32).contains(&d_planes) && self.kernels.denom == 1i64 << shift,
            "denominator must be 2^shift with 1 <= shift <= 32"
        );
        let rem_mask = self.kernels.denom - 1;
        let lo = self.kernels.lo;
        let n_words = m.div_ceil(64);
        let table = &self.table.entries;

        if m == 0 {
            return Ok((Vec::new(), vec![Vec::new(); d_planes], Vec::new(), vec![0u64; n_t]));
        }

        // Verify whether every 5x5 convolution partial sum fits strictly within signed `i32`.
        let max_sample = (1i128 << self.kernels.bits) - 1;
        let fits_i32 = lo >= i64::from(i32::MIN)
            && lo <= i64::from(i32::MAX)
            && n_t_i64 <= i64::from(i32::MAX)
            && (0..4).all(|p| {
                (0..3).all(|c| {
                    let mut pos = self.kernels.offsets[p][c].max(0) as i128;
                    let mut neg = (-self.kernels.offsets[p][c]).max(0) as i128;
                    for &k in &self.kernels.taps[p][c] {
                        if k > 0 {
                            pos += i128::from(k) * max_sample;
                        } else {
                            neg += i128::from(-k) * max_sample;
                        }
                    }
                    pos <= i128::from(i32::MAX) && neg <= i128::from(i32::MAX)
                })
            });

        let taps_i64 = self.nonzero_taps();
        let taps_i32: [RowTapsI32; 4] = core::array::from_fn(|p| {
            let mut by_row: [Vec<(usize, [i32; 3])>; 5] = Default::default();
            if fits_i32 {
                for (&(tr, tc), k) in taps_i64[p].pos.iter().zip(&taps_i64[p].k) {
                    by_row[tr].push((tc, [k[0] as i32, k[1] as i32, k[2] as i32]));
                }
            }
            RowTapsI32 { by_row }
        });
        let offsets_i32: [[i32; 3]; 4] = core::array::from_fn(|p| {
            if fits_i32 {
                [
                    self.kernels.offsets[p][0] as i32,
                    self.kernels.offsets[p][1] as i32,
                    self.kernels.offsets[p][2] as i32,
                ]
            } else {
                [0; 3]
            }
        });

        let mut t_uninit = crate::pool::alloc_uninit_vec::<u32>(m);
        let mut w1_uninit = crate::pool::alloc_uninit_vec::<u8>(m);
        // SAFETY: all-zero `u64` words are valid and faulted concurrently per worker band.
        let mut rem_packed: Vec<Vec<u64>> =
            (0..d_planes).map(|_| unsafe { crate::pool::zeroed_vec(n_words) }).collect();

        // Partition MCU rows into bands whose starting value index `48 * out_w * mr0` is an exact
        // multiple of 64 (1 MCU row when `out_w % 4 == 0`, 4 MCU rows otherwise since `4 * 48 = 192 = 3 * 64`).
        let n_mcu_rows = self.out_h.div_ceil(16);
        let n_mcu_cols = self.out_w.div_ceil(16);
        let mcu_row_step = if self.out_w.is_multiple_of(4) { 1usize } else { 4usize };
        let n_units = n_mcu_rows.div_ceil(mcu_row_step);
        let workers = threads.max(1).min(n_units.max(1));
        let units_per = crate::pool::split_len(n_units, workers);
        let mcu_rows_per = units_per * mcu_row_step;
        let task_vals = 48 * self.out_w * mcu_rows_per;
        debug_assert!(task_vals.is_multiple_of(64));
        let task_words = task_vals / 64;

        let mut items: Vec<(
            usize,
            &mut [core::mem::MaybeUninit<u32>],
            &mut [core::mem::MaybeUninit<u8>],
            Vec<&mut [u64]>,
        )> = t_uninit
            .chunks_mut(task_vals)
            .zip(w1_uninit.chunks_mut(task_vals))
            .enumerate()
            .map(|(ti, (t_sl, w_sl))| (ti, t_sl, w_sl, Vec::with_capacity(d_planes)))
            .collect();
        for pl in &mut rem_packed {
            for (item, sl) in items.iter_mut().zip(pl.chunks_mut(task_words)) {
                item.3.push(sl);
            }
        }

        let failed = std::sync::atomic::AtomicBool::new(false);
        let taps_i64_ref = &taps_i64;
        let taps_i32_ref = &taps_i32;
        let offsets_i32_ref = &offsets_i32;
        let failed_ref = &failed;

        let hists = crate::pool::par_map_items(
            workers,
            items,
            |_, (ti, t_band, w1_band, mut rem_dsts)| {
                let mr0 = ti * mcu_rows_per;
                let mr1 = (mr0 + mcu_rows_per).min(n_mcu_rows);
                let mut hist = vec![0u32; n_t];
                let mut rem_buf = [0u32; 64];
                let mut rem_pos = 0usize;
                let mut word_cur = 0usize;
                let mut val_cur = 0usize;
                let mut words_tmp = [0u64; 32];
                let mut rem_mcu = [0u32; 768];
                let mut t_ev = [[0u32; 8]; 3];
                let mut t_od = [[0u32; 8]; 3];
                let mut r_ev = [[0u32; 8]; 3];
                let mut r_od = [[0u32; 8]; 3];
                let mut local_failed = false;

                for mr in mr0..mr1 {
                    let oy0 = 16 * mr;
                    let hb = (self.out_h - oy0).min(16);
                    let row_has_box = self.kernels.redactions.iter().any(|r| {
                        oy0 + hb > r.y && oy0 < r.y.saturating_add(r.height)
                    });
                    for mc in 0..n_mcu_cols {
                        let ox0 = 16 * mc;
                        let wm = (self.out_w - ox0).min(16);
                        let mcu_boxed = row_has_box
                            && self.kernels.redactions.iter().any(|r| {
                                oy0 + hb > r.y
                                    && oy0 < r.y.saturating_add(r.height)
                                    && ox0 + wm > r.x
                                    && ox0 < r.x.saturating_add(r.width)
                            });
                        let fx0 = self.crop_x + ox0;
                        let fy0 = self.crop_y + oy0;
                        let can_simd = fits_i32
                            && hb == 16
                            && wm == 16
                            && !mcu_boxed
                            && rem_pos == 0
                            && fx0 >= 2
                            && fx0 + 17 < self.frame_w
                            && fy0 >= 2
                            && fy0 + 17 < self.frame_h;

                        if can_simd {
                            for py in 0..16 {
                                let fy = fy0 + py;
                                let p_ev = CfaPhase::pos(fy, fx0);
                                let p_od = p_ev ^ 1;
                                let ok = conv_interior_row_16(
                                    samples,
                                    self.frame_w,
                                    fy,
                                    fx0,
                                    &taps_i32_ref[p_ev],
                                    &taps_i32_ref[p_od],
                                    offsets_i32_ref[p_ev],
                                    offsets_i32_ref[p_od],
                                    shift,
                                    lo as i32,
                                    rem_mask as i32,
                                    n_t as i32,
                                    &mut t_ev,
                                    &mut t_od,
                                    &mut r_ev,
                                    &mut r_od,
                                );
                                if !ok {
                                    local_failed = true;
                                }
                                let rem_row = &mut rem_mcu[48 * py..48 * (py + 1)];
                                for k in 0..8 {
                                    let be = 6 * k;
                                    let bo = 6 * k + 3;
                                    for c in 0..3 {
                                        let te = t_ev[c][k];
                                        let idx_e = te as usize;
                                        t_band[val_cur + be + c].write(te);
                                        w1_band[val_cur + be + c].write(table[idx_e]);
                                        hist[idx_e] += 1;
                                        rem_row[be + c] = r_ev[c][k];

                                        let to = t_od[c][k];
                                        let idx_o = to as usize;
                                        t_band[val_cur + bo + c].write(to);
                                        w1_band[val_cur + bo + c].write(table[idx_o]);
                                        hist[idx_o] += 1;
                                        rem_row[bo + c] = r_od[c][k];
                                    }
                                }
                                val_cur += 48;
                            }
                            for w in 0..12 {
                                let blk: &[u32; 64] =
                                    rem_mcu[64 * w..64 * (w + 1)].try_into().unwrap();
                                crate::dct_proof::pack_u32_planes_64(
                                    blk,
                                    &mut words_tmp[..d_planes],
                                );
                                for (dst, &word) in
                                    rem_dsts.iter_mut().zip(&words_tmp[..d_planes])
                                {
                                    dst[word_cur + w] = word;
                                }
                            }
                            word_cur += 12;
                        } else {
                            for py in 0..hb {
                                let oy = oy0 + py;
                                let s_rows = self.src_rows(oy).map(|r| r * self.frame_w);
                                for px in 0..wm {
                                    let ox = ox0 + px;
                                    let (t3, r3) = if let Some(b) = self.box_at(ox, oy) {
                                        (self.box_t[b], [0u32; 3])
                                    } else {
                                        let fx = self.crop_x + ox;
                                        let cols = if fx >= 2 && fx + 2 < self.frame_w {
                                            [fx - 2, fx - 1, fx, fx + 1, fx + 2]
                                        } else {
                                            self.src_cols(ox)
                                        };
                                        let p = CfaPhase::pos(self.crop_y + oy, fx);
                                        let mut acc = self.kernels.offsets[p];
                                        let pt = &taps_i64_ref[p];
                                        for (&(tr, tc), k) in pt.pos.iter().zip(&pt.k) {
                                            let b = i64::from(samples[s_rows[tr] + cols[tc]]);
                                            acc[0] += k[0] * b;
                                            acc[1] += k[1] * b;
                                            acc[2] += k[2] * b;
                                        }
                                        let mut tv = [0u32; 3];
                                        let mut rv = [0u32; 3];
                                        for c in 0..3 {
                                            let ti_val = (acc[c] >> shift) - lo;
                                            if !(0..n_t_i64).contains(&ti_val) {
                                                local_failed = true;
                                            }
                                            tv[c] = ti_val.clamp(0, n_t_i64 - 1) as u32;
                                            rv[c] = (acc[c] & rem_mask) as u32;
                                        }
                                        (tv, rv)
                                    };
                                    for c in 0..3 {
                                        let idx = t3[c] as usize;
                                        t_band[val_cur].write(t3[c]);
                                        w1_band[val_cur].write(table[idx]);
                                        hist[idx] += 1;
                                        val_cur += 1;
                                        rem_buf[rem_pos] = r3[c];
                                        rem_pos += 1;
                                        if rem_pos == 64 {
                                            crate::dct_proof::pack_u32_planes_64(
                                                &rem_buf,
                                                &mut words_tmp[..d_planes],
                                            );
                                            for (dst, &word) in
                                                rem_dsts.iter_mut().zip(&words_tmp[..d_planes])
                                            {
                                                dst[word_cur] = word;
                                            }
                                            word_cur += 1;
                                            rem_pos = 0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if rem_pos > 0 {
                    rem_buf[rem_pos..].fill(0);
                    crate::dct_proof::pack_u32_planes_64(&rem_buf, &mut words_tmp[..d_planes]);
                    for (dst, &word) in rem_dsts.iter_mut().zip(&words_tmp[..d_planes]) {
                        dst[word_cur] = word;
                    }
                    word_cur += 1;
                }
                debug_assert_eq!(val_cur, t_band.len());
                debug_assert_eq!(word_cur, rem_dsts[0].len());
                if local_failed {
                    failed_ref.store(true, Ordering::Relaxed);
                }
                hist
            },
        );

        if failed.load(Ordering::Relaxed) {
            return Err(DevelopError::Frame("linear value outside the guaranteed span"));
        }
        // SAFETY: every slot of `t_uninit` and `w1_uninit` was initialized across disjoint tasks.
        let t_idx = unsafe { crate::pool::assume_init_vec(t_uninit) };
        let w1 = unsafe { crate::pool::assume_init_vec(w1_uninit) };
        let mut mult = vec![0u64; n_t];
        for h in &hists {
            for (dst, &c) in mult.iter_mut().zip(h) {
                *dst += u64::from(c);
            }
        }
        Ok((t_idx, rem_packed, w1, mult))
    }

    /// Split little-endian equality tables of `rho` over output indices `y < 2^rho.len()`.
    fn split_eq(rho: &[Fq4]) -> (Vec<Fq4>, Vec<Fq4>, usize) {
        let lo_bits = rho.len() / 2;
        (eq_table_ext(&rho[..lo_bits]), eq_table_ext(&rho[lo_bits..]), lo_bits)
    }

    /// Sum-check weight table `q[j] = sum_y eq(rho, y) T'[y, j]` over the `2^ell_v` committed limb
    /// positions `j` (zero on padding and on limbs read by no output).
    pub fn build_q_table(&self, rho: &[Fq4], ell_v: usize, threads: usize) -> Vec<Fq4> {
        assert!(RING_D * self.m_v * self.r_v <= 1usize << ell_v, "ell_v too small for the layout");
        let qs = self.build_q_samples(rho, threads);
        let radix = F::from_u64(LIMB_RADIX);
        if threads <= 1 {
            let mut q = vec![Fq4::ZERO; 1usize << ell_v];
            for (k, &v) in qs.iter().enumerate() {
                q[2 * k] = v;
                q[2 * k + 1] = v.mul_f(radix);
            }
            return q;
        }
        // SAFETY: the all-zero bit pattern is `Fq4::ZERO`.
        let mut q: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(1usize << ell_v) };
        let active = 2 * qs.len();
        if active > 0 {
            let chunk_pairs = crate::pool::split_len(qs.len(), threads).max(256);
            crate::pool::par_chunks_mut(threads, &mut q[..active], 2 * chunk_pairs, |ci, dst| {
                let k0 = ci * chunk_pairs;
                for i in 0..dst.len() / 2 {
                    let v = qs[k0 + i];
                    dst[2 * i] = v;
                    dst[2 * i + 1] = v.mul_f(radix);
                }
            });
        }
        q
    }

    /// Per-sample weights `qs[ring * 32 + i] = sum_y eq(rho, y) T[y, s]` of the sample `s` whose
    /// low limb sits at coefficient `2 i` of committed ring `ring` (the high limb's weight is
    /// `128 qs`), for the `m_v * r_v` committed rings.
    pub fn build_q_samples(&self, rho: &[Fq4], threads: usize) -> Vec<Fq4> {
        self.build_q_samples_gather(rho, threads)
    }

    /// [`Self::build_q_samples`] by gathering: every frame sample sums the nonzero taps of the
    /// output values that read it, `q_s = sum eq(rho, y) k_y(s)`, with the integer taps applied
    /// to the base coordinates of `eq(rho, y)` in 128-bit accumulators (positive and negative
    /// taps apart) and one reduction per coordinate and sample. Tasks own disjoint tiles of
    /// `64 x 512` samples, stage each gathered row in L1D before flushing 32-sample ring slices,
    /// and keep the needed rows of `eq(rho, .)` (zero inside redaction boxes) in a small cache.
    pub(crate) fn build_q_samples_gather(&self, rho: &[Fq4], threads: usize) -> Vec<Fq4> {
        let band = if self.frame_h < 256 { 16 } else { 64 };
        self.build_q_samples_gather_tiled(rho, threads, band, 512)
    }

    /// Build per-sample weights `qs` and, in the same L1D `row_out` flush pass, accumulate the six
    /// `r_0`-independent Round-0 / Round-1 pair sums
    /// `(A_0l, A_1l, C_l, A_0h, A_1h, C_h)` against the packed Bayer limbs `f`.
    pub(crate) fn build_q_samples_with_r01(
        &self,
        rho: &[Fq4],
        f: &[[u8; RING_D]],
        threads: usize,
    ) -> (Vec<Fq4>, [Fq4; 6]) {
        let band = if self.frame_h < 256 { 16 } else { 64 };
        self.build_q_samples_gather_core(rho, Some(f), threads, band, 512)
    }

    pub(crate) fn build_q_samples_gather_tiled(
        &self,
        rho: &[Fq4],
        threads: usize,
        band: usize,
        tile: usize,
    ) -> Vec<Fq4> {
        self.build_q_samples_gather_core(rho, None, threads, band, tile).0
    }

    fn build_q_samples_gather_core(
        &self,
        rho: &[Fq4],
        f: Option<&[[u8; RING_D]]>,
        threads: usize,
        band: usize,
        tile: usize,
    ) -> (Vec<Fq4>, [Fq4; 6]) {
        assert!(self.output_len() <= 1usize << rho.len(), "rho too short for the output");
        if let Some(f) = f {
            assert_eq!(f.len(), self.m_v * self.r_v, "limb witness length");
            assert!(
                tile.is_multiple_of(2) && self.frame_w.is_multiple_of(2),
                "fused R0/R1 pair accumulation requires even tile and frame width"
            );
        }
        const {
            assert!(
                core::mem::size_of::<Fq4>() == core::mem::size_of::<[u64; 4]>()
                    && core::mem::align_of::<Fq4>() == core::mem::align_of::<[u64; 4]>()
            );
        };
        const SLOTS: usize = 8;
        // SAFETY: the all-zero bit pattern is `Fq4::ZERO`; pages are touched by the workers.
        let mut q: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(SAMPLES_PER_RING * self.m_v * self.r_v) };
        let (eq_lo, eq_hi, lo_bits) = Self::split_eq(rho);
        let lo_mask = (1usize << lo_bits) - 1;
        let rows = TapInverse::new(self.frame_h, self.out_h, |oy| self.src_rows(oy));
        let cols = TapInverse::new(self.frame_w, self.out_w, |ox| self.src_cols(ox));
        // Nonzero taps per (phase, tr * 5 + tc): (channel, |k|), split by sign.
        let mut tap_pos: Vec<Vec<(usize, u64)>> = vec![Vec::new(); 100];
        let mut tap_neg: Vec<Vec<(usize, u64)>> = vec![Vec::new(); 100];
        let mut max_k = 0u64;
        for p in 0..4 {
            for i in 0..25 {
                for c in 0..3 {
                    let k = self.kernels.taps[p][c][i];
                    let ka = k.unsigned_abs();
                    max_k = max_k.max(ka);
                    match k.signum() {
                        1 => tap_pos[25 * p + i].push((c, k as u64)),
                        -1 => tap_neg[25 * p + i].push((c, ka)),
                        _ => {}
                    }
                }
            }
        }
        // Interior samples read by the standard window only (no reflection, all five outputs
        // per axis present): flat per-parity lists `(tr, 3 (4 - tc) + c, |k|)`, where the
        // output read through `(tr, tc)` sits two rows/columns before the sample plus `4 - t`.
        let std_rows: Vec<bool> = (0..self.frame_h)
            .map(|iy| Self::standard_window(rows.of(iy), iy, self.crop_y, self.out_h))
            .collect();
        let std_cols: Vec<bool> = (0..self.frame_w)
            .map(|ix| Self::standard_window(cols.of(ix), ix, self.crop_x, self.out_w))
            .collect();
        let mut flat_pos: [Vec<(usize, usize, u64)>; 4] = Default::default();
        let mut flat_neg: [Vec<(usize, usize, u64)>; 4] = Default::default();
        for par in 0..4 {
            let (sy, sx) = (par >> 1, par & 1);
            for tr in 0..5 {
                for tc in 0..5 {
                    let p = (((sy + tr) & 1) << 1) | ((sx + tc) & 1);
                    let t = 25 * p + 5 * tr + tc;
                    for &(c, k) in &tap_pos[t] {
                        flat_pos[par].push((tr, 3 * (4 - tc) + c, k));
                    }
                    for &(c, k) in &tap_neg[t] {
                        flat_neg[par].push((tr, 3 * (4 - tc) + c, k));
                    }
                }
            }
        }
        let n_tiles = self.frame_w.div_ceil(tile);
        let n_tasks = self.frame_h.div_ceil(band) * n_tiles;
        let ptr = SyncPtr(q.as_mut_ptr());
        let (rows, cols, tap_pos, tap_neg) = (&rows, &cols, &tap_pos, &tap_neg);
        let (std_rows, std_cols, flat_pos, flat_neg) = (&std_rows, &std_cols, &flat_pos, &flat_neg);
        let (eq_lo, eq_hi, ptr) = (&eq_lo, &eq_hi, &ptr);
        let parts = crate::pool::par_map(threads.max(1), n_tasks, |task| {
            let (iy0, ix0) = ((task / n_tiles) * band, (task % n_tiles) * tile);
            let (iy1, ix1) = ((iy0 + band).min(self.frame_h), (ix0 + tile).min(self.frame_w));
            let Some((ox_lo, ox_hi)) = cols.range(ix0, ix1) else {
                return [Fq4::ZERO; 6];
            };
            let width = 3 * (ox_hi - ox_lo);
            let tile_w = ix1 - ix0;
            // Cached rows of `eq(rho, y)` as `Fq4` (identical layout to `[u64; 4]`):
            // `(output row, last use, values)`.
            let mut cache: Vec<(usize, usize, Vec<Fq4>)> = Vec::with_capacity(SLOTS);
            let mut row_list: Vec<(usize, usize, usize)> = Vec::with_capacity(16);
            let mut row_out_stk = [Fq4::ZERO; 512];
            let mut row_out_heap: Vec<Fq4> =
                if tile_w <= 512 { Vec::new() } else { vec![Fq4::ZERO; tile_w] };
            let row_out: &mut [Fq4] = if tile_w <= 512 {
                &mut row_out_stk[..tile_w]
            } else {
                &mut row_out_heap[..tile_w]
            };
            let mut r01 = develop_sc1::R01PairAcc::new();
            let lo_len = 1usize << lo_bits;
            for iy in iy0..iy1 {
                row_list.clear();
                for &(oy, tr) in rows.of(iy) {
                    let (oy, tr) = (oy as usize, tr as usize);
                    let slot = match cache.iter().position(|c| c.0 == oy) {
                        Some(i) => i,
                        None => {
                            let i = if cache.len() < SLOTS {
                                cache.push((usize::MAX, 0, vec![Fq4::ZERO; width]));
                                cache.len() - 1
                            } else {
                                (0..SLOTS).min_by_key(|&i| cache[i].1).unwrap()
                            };
                            cache[i].0 = oy;
                            let vals = &mut cache[i].2;
                            let row_boxed = self.kernels.redactions.iter().any(|r| {
                                oy >= r.y && oy < r.y.saturating_add(r.height)
                            });
                            if ox_lo < ox_hi {
                                for mc in (ox_lo >> 4)..=((ox_hi - 1) >> 4) {
                                    let m_ox0 = (16 * mc).max(ox_lo);
                                    let m_ox1 = (16 * (mc + 1)).min(ox_hi);
                                    let mcu_boxed = row_boxed
                                        && self.kernels.redactions.iter().any(|r| {
                                            oy >= r.y
                                                && oy < r.y.saturating_add(r.height)
                                                && m_ox0 < r.x.saturating_add(r.width)
                                                && r.x < m_ox1
                                        });
                                    if mcu_boxed {
                                        for ox in m_ox0..m_ox1 {
                                            let dst =
                                                &mut vals[3 * (ox - ox_lo)..3 * (ox - ox_lo) + 3];
                                            if self.box_at(ox, oy).is_some() {
                                                dst.fill(Fq4::ZERO);
                                                continue;
                                            }
                                            let y0 = self.out_index(ox, oy, 0);
                                            for c in 0..3 {
                                                let y = y0 + c;
                                                dst[c] =
                                                    eq_hi[y >> lo_bits].mul(eq_lo[y & lo_mask]);
                                            }
                                        }
                                    } else {
                                        let y_base = self.out_index(m_ox0, oy, 0);
                                        let dst_base = 3 * (m_ox0 - ox_lo);
                                        let n_vals = 3 * (m_ox1 - m_ox0);
                                        let mut done = 0usize;
                                        while done < n_vals {
                                            let y = y_base + done;
                                            let lo = y & lo_mask;
                                            let hi = y >> lo_bits;
                                            let run = (n_vals - done).min(lo_len - lo);
                                            qeq_scale_run(
                                                &eq_lo[lo..lo + run],
                                                &mut vals[dst_base + done..dst_base + done + run],
                                                eq_hi[hi],
                                            );
                                            done += run;
                                        }
                                    }
                                }
                            }
                            i
                        }
                    };
                    cache[slot].1 = iy;
                    row_list.push((slot, oy, tr));
                }
                if row_list.is_empty() {
                    continue;
                }
                // Stage row `iy`'s samples in L1D (`row_out`), combining both column parities
                // before flushing contiguous ring-element slices into `q`.
                if std_rows[iy] {
                    let mut by_tr = [0usize; 5];
                    for &(slot, _, tr) in &row_list {
                        by_tr[tr] = slot;
                    }
                    let row_ptrs: [*const [u64; 4]; 5] =
                        by_tr.map(|s| cache[s].2.as_ptr() as *const [u64; 4]);
                    for col_par in 0..2 {
                        let mut ix = ix0 + col_par;
                        let par = ((iy & 1) << 1) | ((ix0 + col_par) & 1);
                        let fp = &flat_pos[par];
                        let fn_ = &flat_neg[par];
                        while ix < ix1 {
                            if ix + 6 < ix1
                                && std_cols[ix]
                                && std_cols[ix + 2]
                                && std_cols[ix + 4]
                                && std_cols[ix + 6]
                            {
                                let b0 = 3 * (ix - self.crop_x - 2 - ox_lo);
                                debug_assert!(b0 + 18 + 15 <= width);
                                let out4 =
                                    gather_std_taps_x4(&row_ptrs, width, b0, fp, fn_, max_k);
                                let rel = ix - ix0;
                                row_out[rel] = out4[0];
                                row_out[rel + 2] = out4[1];
                                row_out[rel + 4] = out4[2];
                                row_out[rel + 6] = out4[3];
                                ix += 8;
                                continue;
                            }
                            if std_cols[ix] {
                                let b0 = 3 * (ix - self.crop_x - 2 - ox_lo);
                                debug_assert!(b0 + 15 <= width);
                                row_out[ix - ix0] =
                                    gather_std_taps_x1(&row_ptrs, width, b0, fp, fn_, max_k);
                                ix += 2;
                                continue;
                            }
                            let col_list = cols.of(ix);
                            row_out[ix - ix0] = if col_list.is_empty() {
                                Fq4::ZERO
                            } else {
                                self.gather_border_sample(
                                    &cache, &row_list, col_list, ox_lo, tap_pos, tap_neg,
                                )
                            };
                            ix += 2;
                        }
                    }
                } else {
                    for ix in ix0..ix1 {
                        let col_list = cols.of(ix);
                        if col_list.is_empty() {
                            row_out[ix - ix0] = Fq4::ZERO;
                            continue;
                        }
                        let mut pos = [0u128; 4];
                        let mut neg = [0u128; 4];
                        for &(slot, oy, tr) in &row_list {
                            let er = &cache[slot].2;
                            let py = (self.crop_y + oy) & 1;
                            for &(ox, tc) in col_list {
                                let ox = ox as usize;
                                let p = (py << 1) | ((self.crop_x + ox) & 1);
                                let t = 25 * p + 5 * tr + tc as usize;
                                let base = 3 * (ox - ox_lo);
                                for &(c, k) in &tap_pos[t] {
                                    let e = er[base + c].to_base_coeffs();
                                    for j in 0..4 {
                                        pos[j] += u128::from(e[j].0) * u128::from(k);
                                    }
                                }
                                for &(c, k) in &tap_neg[t] {
                                    let e = er[base + c].to_base_coeffs();
                                    for j in 0..4 {
                                        neg[j] += u128::from(e[j].0) * u128::from(k);
                                    }
                                }
                            }
                        }
                        let v: [F; 4] = std::array::from_fn(|j| {
                            F(crate::field::reduce128_pub(pos[j]))
                                .sub(F(crate::field::reduce128_pub(neg[j])))
                        });
                        row_out[ix - ix0] = Fq4::from_base_coeffs(v[0], v[1], v[2], v[3]);
                    }
                }

                // Flush `row_out[..tile_w]` into `q` in contiguous runs sharing `e = s / 32`,
                // accumulating Round-0 / Round-1 limb pair sums while `row_out` is hot in L1D.
                let s_base = iy * self.frame_w;
                let mut ix = ix0;
                while ix < ix1 {
                    let s = s_base + ix;
                    let e = s / SAMPLES_PER_RING;
                    let rem = s % SAMPLES_PER_RING;
                    let take = (SAMPLES_PER_RING - rem).min(ix1 - ix);
                    let (col, chunk) = self.r_div.div_rem(e);
                    let ring = chunk * self.m_v + col;
                    let rel = ix - ix0;
                    if let Some(f) = f {
                        r01.add_slice(&row_out[rel..rel + take], &f[ring][2 * rem..2 * (rem + take)]);
                    }
                    // SAFETY: `[iy0..iy1) x [ix0..ix1)` is strictly disjoint across tasks, and
                    // `(e, rem)` maps injectively into `[ring * SAMPLES_PER_RING + rem .. + take)`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            row_out.as_ptr().add(rel),
                            ptr.0.add(ring * SAMPLES_PER_RING + rem),
                            take,
                        );
                    }
                    ix += take;
                }
            }
            if f.is_some() {
                r01.finish()
            } else {
                [Fq4::ZERO; 6]
            }
        });
        let r01_tot = parts.into_iter().fold([Fq4::ZERO; 6], |a, p| {
            core::array::from_fn(|k| a[k].add(p[k]))
        });
        (q, r01_tot)
    }

    #[inline]
    fn gather_border_sample(
        &self,
        cache: &[(usize, usize, Vec<Fq4>)],
        row_list: &[(usize, usize, usize)],
        col_list: &[(u32, u8)],
        ox_lo: usize,
        tap_pos: &[Vec<(usize, u64)>],
        tap_neg: &[Vec<(usize, u64)>],
    ) -> Fq4 {
        let mut pos = [0u128; 4];
        let mut neg = [0u128; 4];
        for &(slot, oy, tr) in row_list {
            let er = &cache[slot].2;
            let py = (self.crop_y + oy) & 1;
            for &(ox, tc) in col_list {
                let ox = ox as usize;
                let p = (py << 1) | ((self.crop_x + ox) & 1);
                let t = 25 * p + 5 * tr + tc as usize;
                let base = 3 * (ox - ox_lo);
                for &(c, k) in &tap_pos[t] {
                    let e = er[base + c].to_base_coeffs();
                    for j in 0..4 {
                        pos[j] += u128::from(e[j].0) * u128::from(k);
                    }
                }
                for &(c, k) in &tap_neg[t] {
                    let e = er[base + c].to_base_coeffs();
                    for j in 0..4 {
                        neg[j] += u128::from(e[j].0) * u128::from(k);
                    }
                }
            }
        }
        let v: [F; 4] = std::array::from_fn(|j| {
            F(crate::field::reduce128_pub(pos[j])).sub(F(crate::field::reduce128_pub(neg[j])))
        });
        Fq4::from_base_coeffs(v[0], v[1], v[2], v[3])
    }

    /// Whether source index `i` is read by exactly the five outputs `i - off + 2 - t` through tap
    /// `t` (inside `0..n_out`), with no reflected reads.
    fn standard_window(list: &[(u32, u8)], i: usize, off: usize, n_out: usize) -> bool {
        i >= off + 2
            && i + 2 < off + n_out
            && list.len() == 5
            && list.iter().all(|&(o, t)| o as usize + t as usize == i - off + 2)
    }

    /// Scatter form of [`Self::build_q_samples`]: every output value adds its weighted taps.
    #[cfg(test)]
    pub(crate) fn build_q_samples_scatter(&self, rho: &[Fq4], threads: usize) -> Vec<Fq4> {
        assert!(self.output_len() <= 1usize << rho.len(), "rho too short for the output");
        let mut q = vec![Fq4::ZERO; SAMPLES_PER_RING * self.m_v * self.r_v];
        let (eq_lo, eq_hi, lo_bits) = Self::split_eq(rho);
        let lo_mask = (1usize << lo_bits) - 1;

        // Each band of output rows scatters into frame rows within two rows of its own; bands of
        // at least four rows processed in two parity phases therefore never write the same entry.
        let threads = threads.max(1);
        let band = self.out_h.div_ceil(2 * threads).max(4);
        let n_bands = self.out_h.div_ceil(band);
        let ptr = SyncPtr(q.as_mut_ptr());
        for parity in 0..2 {
            let next = AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..threads.min(n_bands.div_ceil(2)).max(1) {
                    let (next, eq_lo, eq_hi, ptr) = (&next, &eq_lo, &eq_hi, &ptr);
                    sc.spawn(move || loop {
                        let k = 2 * next.fetch_add(1, Ordering::Relaxed) + parity;
                        if k >= n_bands {
                            break;
                        }
                        for oy in k * band..((k + 1) * band).min(self.out_h) {
                            let rows = self.src_rows(oy);
                            for ox in 0..self.out_w {
                                if self.box_at(ox, oy).is_some() {
                                    continue;
                                }
                                let y0 = self.out_index(ox, oy, 0);
                                let mut e = [Fq4::ZERO; 3];
                                for c in 0..3 {
                                    let y = y0 + c;
                                    e[c] = eq_hi[y >> lo_bits].mul(eq_lo[y & lo_mask]);
                                }
                                let cols = self.src_cols(ox);
                                let kp = &self.taps_f[CfaPhase::pos(self.crop_y + oy, self.crop_x + ox)];
                                for tr in 0..5 {
                                    let base = rows[tr] * self.frame_w;
                                    for tc in 0..5 {
                                        let i = 5 * tr + tc;
                                        let v = e[0]
                                            .mul_f(kp[0][i])
                                            .add(e[1].mul_f(kp[1][i]))
                                            .add(e[2].mul_f(kp[2][i]));
                                        let (ring, coeff) = self.sample_ring_pos(base + cols[tc]);
                                        // SAFETY: bands of the same parity write disjoint frame
                                        // rows, hence disjoint samples.
                                        unsafe {
                                            let slot = ptr.0.add(ring * SAMPLES_PER_RING + coeff / 2);
                                            *slot = (*slot).add(v);
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
        q
    }

    /// Verifier evaluation `(q~(sigma), S'~(rho))` of the weight table at the sum-check point
    /// `sigma` over committed limb positions and of the shifted offsets at `rho`.
    pub fn eval_q_and_offset(&self, rho: &[Fq4], sigma: &[Fq4], threads: usize) -> (Fq4, Fq4) {
        self.eval_q_and_offset_tiled(rho, sigma, threads, 32, 512)
    }

    /// [`Self::eval_q_and_offset`] over tasks of `band x tile` output pixels. Each task keeps
    /// the needed frame rows of `g(s) = eq(sigma, pos(s))` (one `F_{q^4}` product per sample, the
    /// column-chunk factor shared by the 32 samples of a ring) in a small cache; `(T g)_y`
    /// applies the nonzero integer taps to the base coordinates of `g` with one reduction per
    /// value; `eq(rho, y) (T g)_y` is accumulated lazily as `eq_lo * (T g)` per segment of
    /// constant `eq_hi`; and `S'~(rho)` sums `eq_lo` per offset class before one product per
    /// class and segment.
    pub(crate) fn eval_q_and_offset_tiled(
        &self,
        rho: &[Fq4],
        sigma: &[Fq4],
        threads: usize,
        band: usize,
        tile: usize,
    ) -> (Fq4, Fq4) {
        use crate::fext::{ExtProdAcc, Fq4KaraProdAcc};
        const SLOTS: usize = 8;
        let ell_m = self.m_v.trailing_zeros() as usize;
        assert!(sigma.len() >= 6 + ell_m, "sigma too short");
        let (eq_lo, eq_hi, lo_bits) = Self::split_eq(rho);
        let lo_mask = (1usize << lo_bits) - 1;
        let e_coeff = eq_table_ext(&sigma[..6]);
        let e_col = eq_table_ext(&sigma[6..6 + ell_m]);
        let e_chunk = eq_table_ext(&sigma[6 + ell_m..]);
        let radix = F::from_u64(LIMB_RADIX);
        let e_pair: Vec<Fq4> = (0..SAMPLES_PER_RING)
            .map(|j| e_coeff[2 * j].add(e_coeff[2 * j + 1].mul_f(radix)))
            .collect();
        // Nonzero taps per (phase, channel): (tr, tc, |k|), split by sign.
        let mut taps: Vec<(Vec<(usize, usize, u64)>, Vec<(usize, usize, u64)>)> = Vec::new();
        for p in 0..4 {
            for c in 0..3 {
                let (mut pos, mut neg) = (Vec::new(), Vec::new());
                for i in 0..25 {
                    let k = self.kernels.taps[p][c][i];
                    if k > 0 {
                        pos.push((i / 5, i % 5, k as u64));
                    } else if k < 0 {
                        neg.push((i / 5, i % 5, k.unsigned_abs()));
                    }
                }
                taps.push((pos, neg));
            }
        }
        // Offset classes: 3 p + c outside boxes, 12 + 3 b + c inside box b.
        let n_cls = 12 + 3 * self.box_t.len();
        let mut cls_val = vec![F::ZERO; n_cls];
        for p in 0..4 {
            for c in 0..3 {
                cls_val[3 * p + c] =
                    i64_to_f(self.kernels.offsets[p][c] - self.kernels.denom * self.kernels.lo);
            }
        }
        for (b, t) in self.box_t.iter().enumerate() {
            for c in 0..3 {
                cls_val[12 + 3 * b + c] = i64_to_f(self.kernels.denom * i64::from(t[c]));
            }
        }
        let n_tiles = self.out_w.div_ceil(tile);
        let n_tasks = self.out_h.div_ceil(band) * n_tiles;
        let (taps, cls_val, e_pair, e_col, e_chunk) = (&taps, &cls_val, &e_pair, &e_col, &e_chunk);
        let (eq_lo, eq_hi) = (&eq_lo, &eq_hi);
        let parts = crate::pool::par_map_range(threads.max(1), n_tasks, |t_lo, t_hi| {
            let mut q_acc = Fq4::ZERO;
            let mut s_acc = Fq4::ZERO;
            let mut cache: Vec<(usize, usize, Vec<[u64; 4]>)> = Vec::with_capacity(SLOTS);
            let mut cls = vec![Fq4::ZERO; n_cls];
            for task in t_lo..t_hi {
                let (oy0, ox0) = ((task / n_tiles) * band, (task % n_tiles) * tile);
                let (oy1, ox1) = ((oy0 + band).min(self.out_h), (ox0 + tile).min(self.out_w));
                // Frame columns read by this tile.
                let mut fx_lo = usize::MAX;
                let mut fx_hi = 0;
                for ox in ox0..ox1 {
                    for c in self.src_cols(ox) {
                        fx_lo = fx_lo.min(c);
                        fx_hi = fx_hi.max(c + 1);
                    }
                }
                cache.clear();
                let mut seg_hi = usize::MAX;
                let mut kara = Fq4KaraProdAcc::default();
                let mut flush = |seg_hi: usize, kara: &mut Fq4KaraProdAcc, cls: &mut [Fq4]| {
                    if seg_hi == usize::MAX {
                        return;
                    }
                    let mut s = Fq4::ZERO;
                    for (a, v) in cls.iter_mut().zip(cls_val) {
                        s = s.add(a.mul_f(*v));
                        *a = Fq4::ZERO;
                    }
                    q_acc = q_acc.add(eq_hi[seg_hi].mul(std::mem::take(kara).reduce()));
                    s_acc = s_acc.add(eq_hi[seg_hi].mul(s));
                };
                for oy in oy0..oy1 {
                    let mut rows = [0usize; 5];
                    for (tr, fr) in self.src_rows(oy).into_iter().enumerate() {
                        rows[tr] = match cache.iter().position(|c| c.0 == fr) {
                            Some(i) => i,
                            None => {
                                let i = if cache.len() < SLOTS {
                                    cache.push((usize::MAX, 0, vec![[0u64; 4]; fx_hi - fx_lo]));
                                    cache.len() - 1
                                } else {
                                    (0..SLOTS).min_by_key(|&i| cache[i].1).unwrap()
                                };
                                cache[i].0 = fr;
                                let vals = &mut cache[i].2;
                                let base = fr * self.frame_w;
                                let mut h_ring = usize::MAX;
                                let mut h = Fq4::ZERO;
                                for fx in fx_lo..fx_hi {
                                    let s = base + fx;
                                    let e = s / SAMPLES_PER_RING;
                                    if e != h_ring {
                                        let (col, chunk) = self.r_div.div_rem(e);
                                        h = e_col[col].mul(e_chunk[chunk]);
                                        h_ring = e;
                                    }
                                    vals[fx - fx_lo] = h
                                        .mul(e_pair[s % SAMPLES_PER_RING])
                                        .to_base_coeffs()
                                        .map(|x| x.0);
                                }
                                i
                            }
                        };
                        cache[rows[tr]].1 = oy + 1;
                    }
                    let g_rows: [&[[u64; 4]]; 5] = std::array::from_fn(|tr| &cache[rows[tr]].2[..]);
                    for ox in ox0..ox1 {
                        let y0 = self.out_index(ox, oy, 0);
                        let boxed = self.box_at(ox, oy);
                        let fx = self.crop_x + ox;
                        let p = CfaPhase::pos(self.crop_y + oy, fx);
                        // Columns relative to `fx_lo`.
                        let cols = if boxed.is_some() {
                            [0; 5]
                        } else if fx >= 2 && fx + 2 < self.frame_w {
                            let b = fx - 2 - fx_lo;
                            [b, b + 1, b + 2, b + 3, b + 4]
                        } else {
                            self.src_cols(ox).map(|c| c - fx_lo)
                        };
                        for c in 0..3 {
                            let y = y0 + c;
                            if y >> lo_bits != seg_hi {
                                flush(seg_hi, &mut kara, &mut cls);
                                seg_hi = y >> lo_bits;
                            }
                            let el = eq_lo[y & lo_mask];
                            match boxed {
                                Some(b) => cls[12 + 3 * b + c] = cls[12 + 3 * b + c].add(el),
                                None => {
                                    cls[3 * p + c] = cls[3 * p + c].add(el);
                                    let (tp, tn) = &taps[3 * p + c];
                                    let mut pos = [0u128; 4];
                                    let mut neg = [0u128; 4];
                                    for &(tr, tc, k) in tp {
                                        let g = &g_rows[tr][cols[tc]];
                                        for j in 0..4 {
                                            pos[j] += u128::from(g[j]) * u128::from(k);
                                        }
                                    }
                                    for &(tr, tc, k) in tn {
                                        let g = &g_rows[tr][cols[tc]];
                                        for j in 0..4 {
                                            neg[j] += u128::from(g[j]) * u128::from(k);
                                        }
                                    }
                                    let v: [F; 4] = std::array::from_fn(|j| {
                                        F(crate::field::reduce128_pub(pos[j]))
                                            .sub(F(crate::field::reduce128_pub(neg[j])))
                                    });
                                    kara.mac(el, Fq4::from_base_coeffs(v[0], v[1], v[2], v[3]));
                                }
                            }
                        }
                    }
                }
                flush(seg_hi, &mut kara, &mut cls);
            }
            (q_acc, s_acc)
        });
        parts.into_iter().fold((Fq4::ZERO, Fq4::ZERO), |(a, b), (x, y)| (a.add(x), b.add(y)))
    }

    /// Row-cached form of [`Self::eval_q_and_offset`] (one reduction per tap).
    #[cfg(test)]
    pub(crate) fn eval_q_and_offset_rowcache(
        &self,
        rho: &[Fq4],
        sigma: &[Fq4],
        threads: usize,
    ) -> (Fq4, Fq4) {
        let ell_m = self.m_v.trailing_zeros() as usize;
        assert!(sigma.len() >= 6 + ell_m, "sigma too short");
        let (eq_lo, eq_hi, lo_bits) = Self::split_eq(rho);
        let lo_mask = (1usize << lo_bits) - 1;
        let e_coeff = eq_table_ext(&sigma[..6]);
        let e_col = eq_table_ext(&sigma[6..6 + ell_m]);
        let e_chunk = eq_table_ext(&sigma[6 + ell_m..]);
        let radix = F::from_u64(LIMB_RADIX);
        // Weight of sample position `s % 32` inside its ring element: low + 128 * high limb.
        let e_pair: Vec<Fq4> =
            (0..SAMPLES_PER_RING).map(|j| e_coeff[2 * j].add(e_coeff[2 * j + 1].mul_f(radix))).collect();
        let g_at = |s: usize| -> Fq4 {
            let e = s / SAMPLES_PER_RING;
            e_col[e / self.r_v].mul(e_chunk[e % self.r_v]).mul(e_pair[s % SAMPLES_PER_RING])
        };

        let threads = threads.max(1);
        let band = 16usize;
        let n_bands = self.out_h.div_ceil(band);
        let next = AtomicUsize::new(0);
        let mut totals = Vec::new();
        std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for _ in 0..threads.min(n_bands).max(1) {
                let (next, eq_lo, eq_hi, g_at) = (&next, &eq_lo, &eq_hi, &g_at);
                handles.push(sc.spawn(move || {
                    let mut q_acc = Fq4::ZERO;
                    let mut s_acc = Fq4::ZERO;
                    let mut cache: Vec<(usize, Vec<Fq4>)> = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n_bands {
                            break;
                        }
                        cache.clear();
                        for oy in k * band..((k + 1) * band).min(self.out_h) {
                            let rows = self.src_rows(oy);
                            let mut row_idx = [0usize; 5];
                            for (tr, &fr) in rows.iter().enumerate() {
                                row_idx[tr] = match cache.iter().position(|(r, _)| *r == fr) {
                                    Some(i) => i,
                                    None => {
                                        let base = fr * self.frame_w;
                                        cache.push((fr, (0..self.frame_w).map(|x| g_at(base + x)).collect()));
                                        cache.len() - 1
                                    }
                                };
                            }
                            for ox in 0..self.out_w {
                                let y0 = self.out_index(ox, oy, 0);
                                let boxed = self.box_at(ox, oy);
                                let p = CfaPhase::pos(self.crop_y + oy, self.crop_x + ox);
                                let mut gsum = [Fq4::ZERO; 3];
                                if boxed.is_none() {
                                    let cols = self.src_cols(ox);
                                    let kp = &self.taps_f[p];
                                    for tr in 0..5 {
                                        let g_row = &cache[row_idx[tr]].1;
                                        for tc in 0..5 {
                                            let i = 5 * tr + tc;
                                            let g = g_row[cols[tc]];
                                            for c in 0..3 {
                                                gsum[c] = gsum[c].add(g.mul_f(kp[c][i]));
                                            }
                                        }
                                    }
                                }
                                for c in 0..3 {
                                    let y = y0 + c;
                                    let e = eq_hi[y >> lo_bits].mul(eq_lo[y & lo_mask]);
                                    let s_off = match boxed {
                                        Some(b) => self.kernels.denom * i64::from(self.box_t[b][c]),
                                        None => self.kernels.offsets[p][c] - self.kernels.denom * self.kernels.lo,
                                    };
                                    q_acc = q_acc.add(e.mul(gsum[c]));
                                    s_acc = s_acc.add(e.mul_f(i64_to_f(s_off)));
                                }
                            }
                        }
                    }
                    (q_acc, s_acc)
                }));
            }
            for h in handles {
                totals.push(h.join().expect("evaluation worker panicked"));
            }
        });
        totals.into_iter().fold((Fq4::ZERO, Fq4::ZERO), |(a, b), (x, y)| (a.add(x), b.add(y)))
    }

    /// Verifier evaluation of the shifted offsets `S'~(rho)` alone.
    ///
    /// Outside redaction boxes, `S'_y = S[p(y)][c] - D * lo` depends only on `(oy mod 2, ox mod 2, c)`
    /// (`12` field constants, since `crop_x` and `crop_y` are even). On full 16-row MCU bands
    /// (`mr < H_1 / 16`), when `W_1` is a multiple of 16, the unredacted sequence over
    /// `[0, 48 W_1 (H_1 / 16))` is strictly periodic with period `96` (`2` rows of `16` pixels
    /// across `3` channels, `96 = 32 * 3`), so a single `m = 96` (`3`-state odd part) call to
    /// [`crate::mle_fst::div_rem_weights`] yields all `96` residue sums, folded into `12` buckets
    /// before `12` scalar multiplications (falling back to one `48 W_1` transducer call when
    /// `W_1` has a partial right MCU). Redaction boxes contribute `(D * t_fill[b][c] - S'_base)`
    /// only on covered MCUs and pixels; a partial bottom band (`H_1 mod 16 != 0`) is summed
    /// directly via split equality tables.
    pub fn eval_offset(&self, rho: &[Fq4], _threads: usize) -> Fq4 {
        assert!(self.output_len() <= 1usize << rho.len(), "rho too short for the output");
        let base_f: [[[F; 3]; 2]; 2] = core::array::from_fn(|py_par| {
            core::array::from_fn(|px_par| {
                let p = CfaPhase::pos(self.crop_y + py_par, self.crop_x + px_par);
                core::array::from_fn(|c| {
                    i64_to_f(self.kernels.offsets[p][c] - self.kernels.denom * self.kernels.lo)
                })
            })
        });
        let fold_w96 = |w96: &[Fq4]| -> [[[Fq4; 3]; 2]; 2] {
            let mut b12 = [[[Fq4::ZERO; 3]; 2]; 2];
            for py_par in 0..2 {
                let row = &w96[48 * py_par..48 * (py_par + 1)];
                for h in 0..8 {
                    let s = 6 * h;
                    for px_par in 0..2 {
                        for c in 0..3 {
                            b12[py_par][px_par][c] =
                                b12[py_par][px_par][c].add(row[s + 3 * px_par + c]);
                        }
                    }
                }
            }
            b12
        };
        let dot12 = |b12: &[[[Fq4; 3]; 2]; 2], c12: &[[[F; 3]; 2]; 2]| -> Fq4 {
            let mut s = Fq4::ZERO;
            for py_par in 0..2 {
                for px_par in 0..2 {
                    for c in 0..3 {
                        let k = c12[py_par][px_par][c];
                        if k != F::ZERO {
                            s = s.add(b12[py_par][px_par][c].mul_f(k));
                        }
                    }
                }
            }
            s
        };

        let full = self.out_h / 16;
        let full_mc = self.out_w / 16;
        let aligned_w = self.out_w.is_multiple_of(16);
        let band_len = 48 * self.out_w;
        let ones = vec![[Fq4::ONE, Fq4::ONE]; rho.len()];

        let mut acc = Fq4::ZERO;
        if full > 0 {
            if aligned_w {
                let w96 = crate::mle_fst::div_rem_weights(rho, 96, &ones, full * (self.out_w / 2));
                acc = acc.add(dot12(&fold_w96(&w96), &base_f));
            } else {
                let wb = crate::mle_fst::div_rem_weights(rho, band_len, &ones, full);
                let mut b12 = [[[Fq4::ZERO; 3]; 2]; 2];
                for mc in 0..full_mc {
                    for g in 0..8 {
                        let sub = fold_w96(&wb[768 * mc + 96 * g..768 * mc + 96 * (g + 1)]);
                        for py_par in 0..2 {
                            for px_par in 0..2 {
                                for c in 0..3 {
                                    b12[py_par][px_par][c] =
                                        b12[py_par][px_par][c].add(sub[py_par][px_par][c]);
                                }
                            }
                        }
                    }
                }
                let wm = self.out_w - 16 * full_mc;
                let base_r = 768 * full_mc;
                for py in 0..16 {
                    for px in 0..wm {
                        let r0 = base_r + 3 * (py * wm + px);
                        for c in 0..3 {
                            b12[py & 1][px & 1][c] = b12[py & 1][px & 1][c].add(wb[r0 + c]);
                        }
                    }
                }
                acc = acc.add(dot12(&b12, &base_f));
            }
        }

        let clipped_boxes: Vec<(usize, usize, usize, usize, usize)> = self
            .kernels
            .redactions
            .iter()
            .enumerate()
            .filter_map(|(bi, r)| {
                let x0 = r.x.min(self.out_w);
                let x1 = r.x.saturating_add(r.width).min(self.out_w);
                let y0 = r.y.min(self.out_h);
                let y1 = r.y.saturating_add(r.height).min(self.out_h);
                (x0 < x1 && y0 < y1).then_some((bi, x0, x1, y0, y1))
            })
            .collect();

        let has_full_redactions = clipped_boxes.iter().any(|&(_, _, _, y0, _)| y0 < 16 * full);
        if !has_full_redactions && 16 * full == self.out_h {
            return acc;
        }

        let box_delta: Vec<[[[F; 3]; 2]; 2]> = (0..self.box_t.len())
            .map(|bi| {
                let bf: [F; 3] = core::array::from_fn(|c| {
                    i64_to_f(self.kernels.denom * i64::from(self.box_t[bi][c]))
                });
                core::array::from_fn(|py_par| {
                    core::array::from_fn(|px_par| {
                        core::array::from_fn(|c| bf[c].sub(base_f[py_par][px_par][c]))
                    })
                })
            })
            .collect();

        let lazy_eq: std::cell::OnceCell<(Vec<Fq4>, Vec<Fq4>, usize)> = std::cell::OnceCell::new();
        let get_eq = || lazy_eq.get_or_init(|| Self::split_eq(rho));

        if has_full_redactions && full > 0 {
            let full_y = 16 * full;
            let mut band_edges: Vec<usize> = Vec::with_capacity(4 * clipped_boxes.len() + 2);
            for &(_, _, _, y0, y1) in &clipped_boxes {
                if y0 >= full_y {
                    continue;
                }
                let by1 = y1.min(full_y);
                for y in [y0, by1] {
                    band_edges.push(y / 16);
                    if !y.is_multiple_of(16) {
                        band_edges.push((y / 16 + 1).min(full));
                    }
                }
            }
            band_edges.sort_unstable();
            band_edges.dedup();

            let n_mc = self.out_w.div_ceil(16);
            for win in band_edges.windows(2) {
                let (ma, mb) = (win[0], win[1]);
                if ma >= mb {
                    continue;
                }
                let (ya, yb) = (16 * ma, 16 * mb);
                let touching: Vec<(usize, usize, usize, usize, usize)> = clipped_boxes
                    .iter()
                    .copied()
                    .filter(|&(_, _, _, y0, y1)| y0 < yb && y1 > ya)
                    .collect();
                if touching.is_empty() {
                    continue;
                }

                if touching.iter().any(|&(_, _, _, y0, y1)| y0 > ya || y1 < yb) {
                    debug_assert_eq!(mb, ma + 1);
                    let (eq_lo, eq_hi, lo_bits) = get_eq();
                    let lo_mask = (1usize << *lo_bits) - 1;
                    for oy in ya..yb {
                        let mut x_min = self.out_w;
                        let mut x_max = 0usize;
                        for &(_, x0, x1, y0, y1) in &touching {
                            if oy >= y0 && oy < y1 {
                                x_min = x_min.min(x0);
                                x_max = x_max.max(x1);
                            }
                        }
                        if x_min >= x_max {
                            continue;
                        }
                        for ox in x_min..x_max {
                            let winner = touching
                                .iter()
                                .rev()
                                .find(|&&(_, x0, x1, y0, y1)| {
                                    oy >= y0 && oy < y1 && ox >= x0 && ox < x1
                                })
                                .map(|&(bi, ..)| bi);
                            if let Some(bi) = winner {
                                let y0 = self.out_index(ox, oy, 0);
                                let d3 = &box_delta[bi][oy & 1][ox & 1];
                                for (c, &dk) in d3.iter().enumerate() {
                                    if dk != F::ZERO {
                                        let y = y0 + c;
                                        let e = eq_hi[y >> *lo_bits].mul(eq_lo[y & lo_mask]);
                                        acc = acc.add(e.mul_f(dk));
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }

                // Every box in `touching` covers all `16 * (mb - ma)` rows of `ma..mb`.
                let mut runs: Vec<(usize, usize, usize)> = Vec::new();
                let mut partial_mcs: Vec<usize> = Vec::new();
                for mc in 0..n_mc {
                    let x_lo = 16 * mc;
                    let x_hi = (x_lo + 16).min(self.out_w);
                    let first_hit = touching
                        .iter()
                        .rev()
                        .find(|&&(_, x0, x1, ..)| x0 < x_hi && x1 > x_lo);
                    if let Some(&(bi, x0, x1, ..)) = first_hit {
                        if x_hi - x_lo == 16 && x0 <= x_lo && x1 >= x_hi {
                            match runs.last_mut() {
                                Some(last) if last.1 == mc && last.2 == bi => last.1 = mc + 1,
                                _ => runs.push((mc, mc + 1, bi)),
                            }
                        } else {
                            partial_mcs.push(mc);
                        }
                    }
                }

                if aligned_w && partial_mcs.is_empty() && runs.len() == 1 && runs[0].0 == 0 && runs[0].1 == full_mc {
                    let bi = runs[0].2;
                    let q_lo = ma * (self.out_w / 2);
                    let q_hi = mb * (self.out_w / 2);
                    let w_hi = crate::mle_fst::div_rem_weights(rho, 96, &ones, q_hi);
                    let w_lo = crate::mle_fst::div_rem_weights(rho, 96, &ones, q_lo);
                    let w96: [Fq4; 96] = core::array::from_fn(|i| w_hi[i].sub(w_lo[i]));
                    acc = acc.add(dot12(&fold_w96(&w96), &box_delta[bi]));
                    continue;
                }

                for mr in ma..mb {
                    for &(mc0, mc1, bi) in &runs {
                        let y_start = band_len * mr + 768 * mc0;
                        let y_end = band_len * mr + 768 * mc1;
                        if aligned_w && y_end - y_start >= 3072 {
                            let w_hi = crate::mle_fst::div_rem_weights(rho, 96, &ones, y_end / 96);
                            let w_lo =
                                crate::mle_fst::div_rem_weights(rho, 96, &ones, y_start / 96);
                            let w96: [Fq4; 96] = core::array::from_fn(|i| w_hi[i].sub(w_lo[i]));
                            acc = acc.add(dot12(&fold_w96(&w96), &box_delta[bi]));
                        } else {
                            let (eq_lo, eq_hi, lo_bits) = get_eq();
                            let lo_len = 1usize << *lo_bits;
                            let lo_mask = lo_len - 1;
                            let mut cur = y_start;
                            let mut rem96 = 0usize;
                            while cur < y_end {
                                let hi = cur >> *lo_bits;
                                let seg_end = ((hi + 1) << *lo_bits).min(y_end);
                                let mut w96 = [Fq4::ZERO; 96];
                                for y in cur..seg_end {
                                    w96[rem96] = w96[rem96].add(eq_lo[y & lo_mask]);
                                    rem96 += 1;
                                    if rem96 == 96 {
                                        rem96 = 0;
                                    }
                                }
                                acc = acc
                                    .add(eq_hi[hi].mul(dot12(&fold_w96(&w96), &box_delta[bi])));
                                cur = seg_end;
                            }
                        }
                    }
                    if !partial_mcs.is_empty() {
                        let (eq_lo, eq_hi, lo_bits) = get_eq();
                        let lo_mask = (1usize << *lo_bits) - 1;
                        for &mc in &partial_mcs {
                            let x_lo = 16 * mc;
                            let x_hi = (x_lo + 16).min(self.out_w);
                            for ox in x_lo..x_hi {
                                let winner = touching
                                    .iter()
                                    .rev()
                                    .find(|&&(_, x0, x1, ..)| ox >= x0 && ox < x1)
                                    .map(|&(bi, ..)| bi);
                                if let Some(bi) = winner {
                                    for py in 0..16 {
                                        let oy = 16 * mr + py;
                                        let y0 = self.out_index(ox, oy, 0);
                                        let d3 = &box_delta[bi][py & 1][ox & 1];
                                        for (c, &dk) in d3.iter().enumerate() {
                                            if dk != F::ZERO {
                                                let y = y0 + c;
                                                let e =
                                                    eq_hi[y >> *lo_bits].mul(eq_lo[y & lo_mask]);
                                                acc = acc.add(e.mul_f(dk));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if full * 16 < self.out_h {
            let (eq_lo, eq_hi, lo_bits) = get_eq();
            let lo_mask = (1usize << *lo_bits) - 1;
            for oy in 16 * full..self.out_h {
                for ox in 0..self.out_w {
                    for c in 0..3 {
                        let v = self.offset_at(ox, oy, c);
                        if v != 0 {
                            let y = self.out_index(ox, oy, c);
                            acc = acc
                                .add(eq_hi[y >> *lo_bits].mul(eq_lo[y & lo_mask]).mul_f(i64_to_f(v)));
                        }
                    }
                }
            }
        }
        acc
    }

    /// Linear-time form of [`Self::eval_offset`] (reference for tests).
    #[cfg(test)]
    pub(crate) fn eval_offset_linear(&self, rho: &[Fq4], threads: usize) -> Fq4 {
        let (eq_lo, eq_hi, lo_bits) = Self::split_eq(rho);
        let lo_mask = (1usize << lo_bits) - 1;
        let threads = threads.clamp(1, self.out_h.max(1));
        let per = self.out_h.div_ceil(threads);
        let mut parts = Vec::new();
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let (eq_lo, eq_hi) = (&eq_lo, &eq_hi);
                    sc.spawn(move || {
                        let mut acc = Fq4::ZERO;
                        for oy in t * per..((t + 1) * per).min(self.out_h) {
                            for ox in 0..self.out_w {
                                for c in 0..3 {
                                    let y = self.out_index(ox, oy, c);
                                    let e = eq_hi[y >> lo_bits].mul(eq_lo[y & lo_mask]);
                                    acc = acc.add(e.mul_f(i64_to_f(self.offset_at(ox, oy, c))));
                                }
                            }
                        }
                        acc
                    })
                })
                .collect();
            for h in hs {
                parts.push(h.join().expect("offset worker panicked"));
            }
        });
        parts.into_iter().fold(Fq4::ZERO, |a, b| a.add(b))
    }

    /// Absorb the compiled statement (descriptor encoding, frame and layout geometry, derived
    /// table span) into `tr`.
    pub fn absorb(&self, tr: &mut Transcript) {
        tr.absorb_bytes(b"dev_desc", &self.encoding);
        tr.absorb_u64(b"dev_frame_w", self.frame_w as u64);
        tr.absorb_u64(b"dev_frame_h", self.frame_h as u64);
        tr.absorb_u64(b"dev_m_v", self.m_v as u64);
        tr.absorb_u64(b"dev_r_v", self.r_v as u64);
        tr.absorb_u64(b"dev_lo", self.kernels.lo as u64);
        tr.absorb_u64(b"dev_table_size", self.table_size() as u64);
    }
}

/// Inverse of the reflected 5-tap window along one axis: for every source index `i`, the pairs
/// `(o, t)` of an output index `o` whose tap `t` reads `i` (CSR layout).
struct TapInverse {
    start: Vec<usize>,
    entries: Vec<(u32, u8)>,
}

impl TapInverse {
    fn new(n_src: usize, n_out: usize, src: impl Fn(usize) -> [usize; 5]) -> Self {
        let mut count = vec![0usize; n_src + 1];
        for o in 0..n_out {
            for i in src(o) {
                count[i + 1] += 1;
            }
        }
        for i in 0..n_src {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut entries = vec![(0u32, 0u8); count[n_src]];
        for o in 0..n_out {
            for (t, i) in src(o).into_iter().enumerate() {
                entries[fill[i]] = (o as u32, t as u8);
                fill[i] += 1;
            }
        }
        Self { start: count, entries }
    }

    #[inline]
    fn of(&self, i: usize) -> &[(u32, u8)] {
        &self.entries[self.start[i]..self.start[i + 1]]
    }

    /// Smallest and one past the largest output index reading a source in `lo..hi`.
    fn range(&self, lo: usize, hi: usize) -> Option<(usize, usize)> {
        let e = &self.entries[self.start[lo]..self.start[hi]];
        let min = e.iter().map(|x| x.0).min()?;
        let max = e.iter().map(|x| x.0).max()?;
        Some((min as usize, max as usize + 1))
    }
}

struct SyncPtr(*mut Fq4);
// SAFETY: the raw pointer is only dereferenced at indices the caller proves disjoint per thread.
unsafe impl Sync for SyncPtr {}
unsafe impl Send for SyncPtr {}

/// Scalar fallback for one interior sample's positive/negative tap sum.
#[inline]
fn gather_std_taps_scalar_x1(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> Fq4 {
    let mut pos = [0u128; 4];
    let mut neg = [0u128; 4];
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + off < width);
        // SAFETY: `b0 + off < width` is verified by `standard_window` against `cols.range`.
        let e = unsafe { &*row_ptrs[tr].add(b0 + off) };
        let ku = u128::from(k);
        for j in 0..4 {
            pos[j] += u128::from(e[j]) * ku;
        }
    }
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + off < width);
        // SAFETY: `b0 + off < width` is verified by `standard_window` against `cols.range`.
        let e = unsafe { &*row_ptrs[tr].add(b0 + off) };
        let ku = u128::from(k);
        for j in 0..4 {
            neg[j] += u128::from(e[j]) * ku;
        }
    }
    let v: [F; 4] = std::array::from_fn(|j| {
        F(crate::field::reduce128_pub(pos[j])).sub(F(crate::field::reduce128_pub(neg[j])))
    });
    Fq4::from_base_coeffs(v[0], v[1], v[2], v[3])
}

/// AArch64 tap-gather kernel selector.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum A64QGatherMode {
    Neon2,
    #[cfg(test)]
    Neon4,
    #[cfg(test)]
    Ilp2,
    #[cfg(test)]
    Scalar,
}

#[cfg(all(target_arch = "aarch64", test))]
thread_local! {
    static TEST_A64_QGATHER_MODE: std::cell::Cell<Option<A64QGatherMode>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(target_arch = "aarch64", test))]
pub(crate) fn with_a64_qgather_mode<R>(mode: A64QGatherMode, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<A64QGatherMode>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_A64_QGATHER_MODE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_A64_QGATHER_MODE.with(|c| c.replace(Some(mode)));
    let _g = Guard(prev);
    f()
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn a64_qgather_mode() -> A64QGatherMode {
    #[cfg(test)]
    if let Some(m) = TEST_A64_QGATHER_MODE.with(|c| c.get()) {
        return m;
    }
    A64QGatherMode::Neon2
}

/// AArch64 row-cache `eq_hi * eq_lo` selector.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum A64QEqMode {
    #[cfg(test)]
    Old,
    Ilp4,
    Neon,
}

#[cfg(all(target_arch = "aarch64", test))]
thread_local! {
    static TEST_A64_QEQ_MODE: std::cell::Cell<Option<A64QEqMode>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(target_arch = "aarch64", test))]
pub(crate) fn with_a64_qeq_mode<R>(mode: A64QEqMode, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<A64QEqMode>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_A64_QEQ_MODE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_A64_QEQ_MODE.with(|c| c.replace(Some(mode)));
    let _g = Guard(prev);
    f()
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn a64_qeq_mode() -> A64QEqMode {
    #[cfg(test)]
    if let Some(m) = TEST_A64_QEQ_MODE.with(|c| c.get()) {
        return m;
    }
    if cfg!(zkd_slow_mul64) {
        A64QEqMode::Neon
    } else {
        A64QEqMode::Ilp4
    }
}

#[inline]
pub(crate) fn qeq_scale_run_ilp4(src: &[Fq4], dst: &mut [Fq4], c: Fq4) {
    let n = dst.len().min(src.len());
    let mut k = 0usize;
    while k + 4 <= n {
        let (x0, x1, x2, x3) = (src[k], src[k + 1], src[k + 2], src[k + 3]);
        dst[k] = c.mul(x0);
        dst[k + 1] = c.mul(x1);
        dst[k + 2] = c.mul(x2);
        dst[k + 3] = c.mul(x3);
        k += 4;
    }
    while k < n {
        dst[k] = c.mul(src[k]);
        k += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn qeq_scale_run_neon(src: &[Fq4], dst: &mut [Fq4], c: Fq4) {
    use crate::fext::neon::*;
    use core::arch::aarch64::vdupq_n_u64;
    let n = dst.len().min(src.len());
    let mask32 = vdupq_n_u64(MASK32);
    let v_eps = vdupq_n_u64(EPSILON);
    let cc = Fq4ConstNeon::new(c);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= n {
        let v0 = load_fq4x2_ptr(sp.add(k));
        let v1 = load_fq4x2_ptr(sp.add(k + 2));
        store_fq4x2_ptr(dp.add(k), fq4x2_mul_const_raw(v0, &cc, mask32, v_eps));
        store_fq4x2_ptr(dp.add(k + 2), fq4x2_mul_const_raw(v1, &cc, mask32, v_eps));
        k += 4;
    }
    if k + 2 <= n {
        let v0 = load_fq4x2_ptr(sp.add(k));
        store_fq4x2_ptr(dp.add(k), fq4x2_mul_const_raw(v0, &cc, mask32, v_eps));
        k += 2;
    }
    if k < n {
        *dp.add(k) = c.mul(*sp.add(k));
    }
}

/// Scale a contiguous slice `src` of `eq_lo` entries by a constant `eq_hi` entry into `dst`.
#[inline]
pub(crate) fn qeq_scale_run(src: &[Fq4], dst: &mut [Fq4], c: Fq4) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
        unsafe { crate::sc2_avx512::sc1_scale_slice_ifma(src, dst, c) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2.
        unsafe { crate::sc2_avx2::sc1_scale_slice_avx2(src, dst, c) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    match a64_qeq_mode() {
        #[cfg(test)]
        A64QEqMode::Old => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = c.mul(s);
            }
        }
        A64QEqMode::Ilp4 => qeq_scale_run_ilp4(src, dst, c),
        A64QEqMode::Neon => unsafe { qeq_scale_run_neon(src, dst, c) },
    }
    #[cfg(not(target_arch = "aarch64"))]
    qeq_scale_run_ilp4(src, dst, c);
}

/// Register-resident 2-sample `u128` tap gather (`b0` and `b0 + 6`).
///
/// Positive and negative tap lists run in separate passes so at most eight `u128` accumulators
/// (`16` general-purpose 64-bit registers) are live simultaneously, avoiding stack spills while
/// exposing eight independent `64 x 64 -> 128` multiply-accumulate chains per tap.
#[inline]
pub(crate) fn gather_std_taps_ilp_x2(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> [Fq4; 2] {
    let mut a0 = [0u128; 4];
    let mut a1 = [0u128; 4];
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + 6 + off < width);
        // SAFETY: `b0 + 6 + off < width` is verified by `standard_window` against `cols.range`.
        let (e0, e1) = unsafe { (&*row_ptrs[tr].add(b0 + off), &*row_ptrs[tr].add(b0 + 6 + off)) };
        let ku = u128::from(k);
        a0[0] += u128::from(e0[0]) * ku;
        a0[1] += u128::from(e0[1]) * ku;
        a0[2] += u128::from(e0[2]) * ku;
        a0[3] += u128::from(e0[3]) * ku;
        a1[0] += u128::from(e1[0]) * ku;
        a1[1] += u128::from(e1[1]) * ku;
        a1[2] += u128::from(e1[2]) * ku;
        a1[3] += u128::from(e1[3]) * ku;
    }
    let pos0: [F; 4] = core::array::from_fn(|j| F(crate::field::reduce128_pub(a0[j])));
    let pos1: [F; 4] = core::array::from_fn(|j| F(crate::field::reduce128_pub(a1[j])));

    a0 = [0u128; 4];
    a1 = [0u128; 4];
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + 6 + off < width);
        // SAFETY: `b0 + 6 + off < width` is verified by `standard_window` against `cols.range`.
        let (e0, e1) = unsafe { (&*row_ptrs[tr].add(b0 + off), &*row_ptrs[tr].add(b0 + 6 + off)) };
        let ku = u128::from(k);
        a0[0] += u128::from(e0[0]) * ku;
        a0[1] += u128::from(e0[1]) * ku;
        a0[2] += u128::from(e0[2]) * ku;
        a0[3] += u128::from(e0[3]) * ku;
        a1[0] += u128::from(e1[0]) * ku;
        a1[1] += u128::from(e1[1]) * ku;
        a1[2] += u128::from(e1[2]) * ku;
        a1[3] += u128::from(e1[3]) * ku;
    }
    let neg0: [F; 4] = core::array::from_fn(|j| F(crate::field::reduce128_pub(a0[j])));
    let neg1: [F; 4] = core::array::from_fn(|j| F(crate::field::reduce128_pub(a1[j])));

    [
        Fq4::from_base_coeffs(
            pos0[0].sub(neg0[0]),
            pos0[1].sub(neg0[1]),
            pos0[2].sub(neg0[2]),
            pos0[3].sub(neg0[3]),
        ),
        Fq4::from_base_coeffs(
            pos1[0].sub(neg1[0]),
            pos1[1].sub(neg1[1]),
            pos1[2].sub(neg1[2]),
            pos1[3].sub(neg1[3]),
        ),
    ]
}

/// Dispatch one interior sample (`b0`) to IFMA, AVX2, NEON, or scalar accumulation.
#[inline]
fn gather_std_taps_x1(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
    max_k: u64,
) -> Fq4 {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if max_k < (1 << 20) && crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and `b0 + off < width`.
        return unsafe { gather_std_taps_ifma_x1(row_ptrs, width, b0, flat_pos, flat_neg) };
    }
    #[cfg(target_arch = "x86_64")]
    if max_k < (1 << 23) && crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2 and `b0 + off < width`.
        return unsafe { gather_std_taps_avx2_x1(row_ptrs, width, b0, flat_pos, flat_neg) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        let use_neon = match a64_qgather_mode() {
            A64QGatherMode::Neon2 => true,
            #[cfg(test)]
            A64QGatherMode::Neon4 => true,
            #[cfg(test)]
            A64QGatherMode::Ilp2 | A64QGatherMode::Scalar => false,
        };
        if use_neon && max_k < (1 << 23) {
            // SAFETY: NEON is mandatory on AArch64 and `b0 + off < width`.
            return unsafe { gather_std_taps_neon_x1(row_ptrs, width, b0, flat_pos, flat_neg) };
        }
    }
    let _ = max_k;
    gather_std_taps_scalar_x1(row_ptrs, width, b0, flat_pos, flat_neg)
}

/// Dispatch four same-parity interior samples (`b0, b0 + 6, b0 + 12, b0 + 18`) sharing the same
/// tap lists `flat_pos` and `flat_neg`.
#[inline]
pub(crate) fn gather_std_taps_x4(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
    max_k: u64,
) -> [Fq4; 4] {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if max_k < (1 << 20) && crate::simd::ifma_allowed() {
        // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and `b0 + 18 + off < width`.
        return unsafe { gather_std_taps_ifma_x4(row_ptrs, width, b0, flat_pos, flat_neg) };
    }
    #[cfg(target_arch = "x86_64")]
    if max_k < (1 << 23) && crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2 and `b0 + 18 + off < width`.
        return unsafe {
            let lo = gather_std_taps_avx2_x2(row_ptrs, width, b0, flat_pos, flat_neg);
            let hi = gather_std_taps_avx2_x2(row_ptrs, width, b0 + 12, flat_pos, flat_neg);
            [lo[0], lo[1], hi[0], hi[1]]
        };
    }
    #[cfg(target_arch = "aarch64")]
    {
        match a64_qgather_mode() {
            #[cfg(test)]
            A64QGatherMode::Neon4 if max_k < (1 << 23) => {
                // SAFETY: NEON is mandatory on AArch64 and `b0 + 18 + off < width`.
                return unsafe {
                    gather_std_taps_neon_x4(row_ptrs, width, b0, flat_pos, flat_neg)
                };
            }
            A64QGatherMode::Neon2 if max_k < (1 << 23) => {
                // SAFETY: NEON is mandatory on AArch64 and `b0 + 18 + off < width`.
                return unsafe {
                    let lo = gather_std_taps_neon_x2(row_ptrs, width, b0, flat_pos, flat_neg);
                    let hi = gather_std_taps_neon_x2(row_ptrs, width, b0 + 12, flat_pos, flat_neg);
                    [lo[0], lo[1], hi[0], hi[1]]
                };
            }
            A64QGatherMode::Neon2 if max_k < (1u64 << 56) => {
                let lo = gather_std_taps_ilp_x2(row_ptrs, width, b0, flat_pos, flat_neg);
                let hi = gather_std_taps_ilp_x2(row_ptrs, width, b0 + 12, flat_pos, flat_neg);
                return [lo[0], lo[1], hi[0], hi[1]];
            }
            #[cfg(test)]
            A64QGatherMode::Ilp2 | A64QGatherMode::Neon4 if max_k < (1u64 << 56) => {
                let lo = gather_std_taps_ilp_x2(row_ptrs, width, b0, flat_pos, flat_neg);
                let hi = gather_std_taps_ilp_x2(row_ptrs, width, b0 + 12, flat_pos, flat_neg);
                return [lo[0], lo[1], hi[0], hi[1]];
            }
            _ => {}
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    if max_k < (1u64 << 56) {
        let lo = gather_std_taps_ilp_x2(row_ptrs, width, b0, flat_pos, flat_neg);
        let hi = gather_std_taps_ilp_x2(row_ptrs, width, b0 + 12, flat_pos, flat_neg);
        return [lo[0], lo[1], hi[0], hi[1]];
    }
    let _ = max_k;
    [
        gather_std_taps_scalar_x1(row_ptrs, width, b0, flat_pos, flat_neg),
        gather_std_taps_scalar_x1(row_ptrs, width, b0 + 6, flat_pos, flat_neg),
        gather_std_taps_scalar_x1(row_ptrs, width, b0 + 12, flat_pos, flat_neg),
        gather_std_taps_scalar_x1(row_ptrs, width, b0 + 18, flat_pos, flat_neg),
    ]
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn reduce_pos_neg_zmm(
    pos: core::arch::x86_64::__m512i,
    neg: core::arch::x86_64::__m512i,
) -> Fq4 {
    let mut p = [0u64; 8];
    let mut n = [0u64; 8];
    core::arch::x86_64::_mm512_storeu_si512(p.as_mut_ptr() as *mut _, pos);
    core::arch::x86_64::_mm512_storeu_si512(n.as_mut_ptr() as *mut _, neg);
    let c: [F; 4] = std::array::from_fn(|j| {
        let pv = u128::from(p[2 * j]) + (u128::from(p[2 * j + 1]) << 32);
        let nv = u128::from(n[2 * j]) + (u128::from(n[2 * j + 1]) << 32);
        F(crate::field::reduce128_pub(pv)).sub(F(crate::field::reduce128_pub(nv)))
    });
    Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
}

/// AVX-512 IFMA gather for 4 same-parity interior samples (`max_k < 2^20`, so every `u32 * k`
/// product is `< 2^52` and exact in `_mm512_madd52lo_epu64`; <= 75 taps sum below `2^59`).
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn gather_std_taps_ifma_x4(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> [Fq4; 4] {
    use core::arch::x86_64::*;
    let z = _mm512_setzero_si512();
    let (mut p0, mut p1, mut p2, mut p3) = (z, z, z, z);
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + 18 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let vk = _mm512_set1_epi64(k as i64);
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base.add(6)));
        let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base.add(12)));
        let v3 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base.add(18)));
        p0 = _mm512_madd52lo_epu64(p0, v0, vk);
        p1 = _mm512_madd52lo_epu64(p1, v1, vk);
        p2 = _mm512_madd52lo_epu64(p2, v2, vk);
        p3 = _mm512_madd52lo_epu64(p3, v3, vk);
    }
    let (mut n0, mut n1, mut n2, mut n3) = (z, z, z, z);
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + 18 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let vk = _mm512_set1_epi64(k as i64);
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base.add(6)));
        let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base.add(12)));
        let v3 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base.add(18)));
        n0 = _mm512_madd52lo_epu64(n0, v0, vk);
        n1 = _mm512_madd52lo_epu64(n1, v1, vk);
        n2 = _mm512_madd52lo_epu64(n2, v2, vk);
        n3 = _mm512_madd52lo_epu64(n3, v3, vk);
    }
    [
        reduce_pos_neg_zmm(p0, n0),
        reduce_pos_neg_zmm(p1, n1),
        reduce_pos_neg_zmm(p2, n2),
        reduce_pos_neg_zmm(p3, n3),
    ]
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn gather_std_taps_ifma_x1(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> Fq4 {
    use core::arch::x86_64::*;
    let z = _mm512_setzero_si512();
    let mut p0 = z;
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base));
        p0 = _mm512_madd52lo_epu64(p0, v0, _mm512_set1_epi64(k as i64));
    }
    let mut n0 = z;
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(base));
        n0 = _mm512_madd52lo_epu64(n0, v0, _mm512_set1_epi64(k as i64));
    }
    reduce_pos_neg_zmm(p0, n0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_pos_neg_ymm(
    plo: core::arch::x86_64::__m256i,
    phi: core::arch::x86_64::__m256i,
    nlo: core::arch::x86_64::__m256i,
    nhi: core::arch::x86_64::__m256i,
) -> Fq4 {
    let (mut pl, mut ph, mut nl, mut nh) = ([0u64; 4], [0u64; 4], [0u64; 4], [0u64; 4]);
    core::arch::x86_64::_mm256_storeu_si256(pl.as_mut_ptr() as *mut _, plo);
    core::arch::x86_64::_mm256_storeu_si256(ph.as_mut_ptr() as *mut _, phi);
    core::arch::x86_64::_mm256_storeu_si256(nl.as_mut_ptr() as *mut _, nlo);
    core::arch::x86_64::_mm256_storeu_si256(nh.as_mut_ptr() as *mut _, nhi);
    let c: [F; 4] = std::array::from_fn(|j| {
        let pv = u128::from(pl[j]) + (u128::from(ph[j]) << 32);
        let nv = u128::from(nl[j]) + (u128::from(nh[j]) << 32);
        F(crate::field::reduce128_pub(pv)).sub(F(crate::field::reduce128_pub(nv)))
    });
    Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_std_taps_avx2_x2(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> [Fq4; 2] {
    use core::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let (mut p0l, mut p0h, mut p1l, mut p1h) = (z, z, z, z);
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + 6 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let vk = _mm256_set1_epi64x(k as i64);
        let v0 = _mm256_loadu_si256(base);
        let v1 = _mm256_loadu_si256(base.add(6));
        p0l = _mm256_add_epi64(p0l, _mm256_mul_epu32(v0, vk));
        p0h = _mm256_add_epi64(p0h, _mm256_mul_epu32(_mm256_srli_epi64::<32>(v0), vk));
        p1l = _mm256_add_epi64(p1l, _mm256_mul_epu32(v1, vk));
        p1h = _mm256_add_epi64(p1h, _mm256_mul_epu32(_mm256_srli_epi64::<32>(v1), vk));
    }
    let (mut n0l, mut n0h, mut n1l, mut n1h) = (z, z, z, z);
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + 6 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let vk = _mm256_set1_epi64x(k as i64);
        let v0 = _mm256_loadu_si256(base);
        let v1 = _mm256_loadu_si256(base.add(6));
        n0l = _mm256_add_epi64(n0l, _mm256_mul_epu32(v0, vk));
        n0h = _mm256_add_epi64(n0h, _mm256_mul_epu32(_mm256_srli_epi64::<32>(v0), vk));
        n1l = _mm256_add_epi64(n1l, _mm256_mul_epu32(v1, vk));
        n1h = _mm256_add_epi64(n1h, _mm256_mul_epu32(_mm256_srli_epi64::<32>(v1), vk));
    }
    [reduce_pos_neg_ymm(p0l, p0h, n0l, n0h), reduce_pos_neg_ymm(p1l, p1h, n1l, n1h)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_std_taps_avx2_x1(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> Fq4 {
    use core::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let (mut p0l, mut p0h) = (z, z);
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let vk = _mm256_set1_epi64x(k as i64);
        let v0 = _mm256_loadu_si256(base);
        p0l = _mm256_add_epi64(p0l, _mm256_mul_epu32(v0, vk));
        p0h = _mm256_add_epi64(p0h, _mm256_mul_epu32(_mm256_srli_epi64::<32>(v0), vk));
    }
    let (mut n0l, mut n0h) = (z, z);
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const __m256i;
        let vk = _mm256_set1_epi64x(k as i64);
        let v0 = _mm256_loadu_si256(base);
        n0l = _mm256_add_epi64(n0l, _mm256_mul_epu32(v0, vk));
        n0h = _mm256_add_epi64(n0h, _mm256_mul_epu32(_mm256_srli_epi64::<32>(v0), vk));
    }
    reduce_pos_neg_ymm(p0l, p0h, n0l, n0h)
}

/// Single-pass AArch64 NEON gather for 4 same-parity interior samples (`b0, b0 + 6, b0 + 12, b0 + 18`),
/// keeping 16 vector accumulators (`a0..a3`) live per sign pass so each tap entry in `flat_pos`
/// and `flat_neg` is decoded once across all four samples without spilling `v0..v31`.
#[cfg(target_arch = "aarch64")]
unsafe fn gather_std_taps_neon_x4(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> [Fq4; 4] {
    use core::arch::aarch64::*;
    let reduce_pair = |a: [uint64x2_t; 4]| -> [F; 4] {
        core::array::from_fn(|j| {
            let lo = u128::from(vgetq_lane_u64::<0>(a[j]));
            let hi = u128::from(vgetq_lane_u64::<1>(a[j]));
            F(crate::field::reduce128_pub(lo + (hi << 32)))
        })
    };
    let z = vdupq_n_u64(0);
    let (mut a0, mut a1, mut a2, mut a3) = ([z; 4], [z; 4], [z; 4], [z; 4]);
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + 18 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const u32;
        let ku = k as u32;
        let (x0, x1) = (vld1q_u32(base), vld1q_u32(base.add(4)));
        a0[0] = vmlal_n_u32(a0[0], vget_low_u32(x0), ku);
        a0[1] = vmlal_high_n_u32(a0[1], x0, ku);
        a0[2] = vmlal_n_u32(a0[2], vget_low_u32(x1), ku);
        a0[3] = vmlal_high_n_u32(a0[3], x1, ku);

        let (y0, y1) = (vld1q_u32(base.add(48)), vld1q_u32(base.add(52)));
        a1[0] = vmlal_n_u32(a1[0], vget_low_u32(y0), ku);
        a1[1] = vmlal_high_n_u32(a1[1], y0, ku);
        a1[2] = vmlal_n_u32(a1[2], vget_low_u32(y1), ku);
        a1[3] = vmlal_high_n_u32(a1[3], y1, ku);

        let (w0, w1) = (vld1q_u32(base.add(96)), vld1q_u32(base.add(100)));
        a2[0] = vmlal_n_u32(a2[0], vget_low_u32(w0), ku);
        a2[1] = vmlal_high_n_u32(a2[1], w0, ku);
        a2[2] = vmlal_n_u32(a2[2], vget_low_u32(w1), ku);
        a2[3] = vmlal_high_n_u32(a2[3], w1, ku);

        let (u0, u1) = (vld1q_u32(base.add(144)), vld1q_u32(base.add(148)));
        a3[0] = vmlal_n_u32(a3[0], vget_low_u32(u0), ku);
        a3[1] = vmlal_high_n_u32(a3[1], u0, ku);
        a3[2] = vmlal_n_u32(a3[2], vget_low_u32(u1), ku);
        a3[3] = vmlal_high_n_u32(a3[3], u1, ku);
    }
    let (pos0, pos1, pos2, pos3) =
        (reduce_pair(a0), reduce_pair(a1), reduce_pair(a2), reduce_pair(a3));

    a0 = [z; 4];
    a1 = [z; 4];
    a2 = [z; 4];
    a3 = [z; 4];
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + 18 + off < width);
        let base = row_ptrs[tr].add(b0 + off) as *const u32;
        let ku = k as u32;
        let (x0, x1) = (vld1q_u32(base), vld1q_u32(base.add(4)));
        a0[0] = vmlal_n_u32(a0[0], vget_low_u32(x0), ku);
        a0[1] = vmlal_high_n_u32(a0[1], x0, ku);
        a0[2] = vmlal_n_u32(a0[2], vget_low_u32(x1), ku);
        a0[3] = vmlal_high_n_u32(a0[3], x1, ku);

        let (y0, y1) = (vld1q_u32(base.add(48)), vld1q_u32(base.add(52)));
        a1[0] = vmlal_n_u32(a1[0], vget_low_u32(y0), ku);
        a1[1] = vmlal_high_n_u32(a1[1], y0, ku);
        a1[2] = vmlal_n_u32(a1[2], vget_low_u32(y1), ku);
        a1[3] = vmlal_high_n_u32(a1[3], y1, ku);

        let (w0, w1) = (vld1q_u32(base.add(96)), vld1q_u32(base.add(100)));
        a2[0] = vmlal_n_u32(a2[0], vget_low_u32(w0), ku);
        a2[1] = vmlal_high_n_u32(a2[1], w0, ku);
        a2[2] = vmlal_n_u32(a2[2], vget_low_u32(w1), ku);
        a2[3] = vmlal_high_n_u32(a2[3], w1, ku);

        let (u0, u1) = (vld1q_u32(base.add(144)), vld1q_u32(base.add(148)));
        a3[0] = vmlal_n_u32(a3[0], vget_low_u32(u0), ku);
        a3[1] = vmlal_high_n_u32(a3[1], u0, ku);
        a3[2] = vmlal_n_u32(a3[2], vget_low_u32(u1), ku);
        a3[3] = vmlal_high_n_u32(a3[3], u1, ku);
    }
    let (neg0, neg1, neg2, neg3) =
        (reduce_pair(a0), reduce_pair(a1), reduce_pair(a2), reduce_pair(a3));

    let finish = |p: [F; 4], n: [F; 4]| {
        Fq4::from_base_coeffs(p[0].sub(n[0]), p[1].sub(n[1]), p[2].sub(n[2]), p[3].sub(n[3]))
    };
    [finish(pos0, neg0), finish(pos1, neg1), finish(pos2, neg2), finish(pos3, neg3)]
}

/// AArch64 NEON gather for 2 same-parity interior samples using `vmlal_n_u32` / `vmlal_high_n_u32`
/// (`umlal .2d`) on the eight 32-bit halves of `[u64; 4]`. Positive and negative tap lists are
/// reduced separately so at most eight accumulator registers are live at a time.
#[cfg(target_arch = "aarch64")]
unsafe fn gather_std_taps_neon_x2(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> [Fq4; 2] {
    use core::arch::aarch64::*;
    let reduce_pair = |a: [uint64x2_t; 4]| -> [F; 4] {
        std::array::from_fn(|j| {
            let lo = u128::from(vgetq_lane_u64::<0>(a[j]));
            let hi = u128::from(vgetq_lane_u64::<1>(a[j]));
            F(crate::field::reduce128_pub(lo + (hi << 32)))
        })
    };
    let z = vdupq_n_u64(0);
    let mut a0 = [z; 4];
    let mut a1 = [z; 4];
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + 6 + off < width);
        let ep0 = row_ptrs[tr].add(b0 + off) as *const u32;
        let ep1 = row_ptrs[tr].add(b0 + 6 + off) as *const u32;
        let ku = k as u32;
        let (x0, x1) = (vld1q_u32(ep0), vld1q_u32(ep0.add(4)));
        let (y0, y1) = (vld1q_u32(ep1), vld1q_u32(ep1.add(4)));
        a0[0] = vmlal_n_u32(a0[0], vget_low_u32(x0), ku);
        a0[1] = vmlal_high_n_u32(a0[1], x0, ku);
        a0[2] = vmlal_n_u32(a0[2], vget_low_u32(x1), ku);
        a0[3] = vmlal_high_n_u32(a0[3], x1, ku);
        a1[0] = vmlal_n_u32(a1[0], vget_low_u32(y0), ku);
        a1[1] = vmlal_high_n_u32(a1[1], y0, ku);
        a1[2] = vmlal_n_u32(a1[2], vget_low_u32(y1), ku);
        a1[3] = vmlal_high_n_u32(a1[3], y1, ku);
    }
    let pos0 = reduce_pair(a0);
    let pos1 = reduce_pair(a1);

    a0 = [z; 4];
    a1 = [z; 4];
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + 6 + off < width);
        let ep0 = row_ptrs[tr].add(b0 + off) as *const u32;
        let ep1 = row_ptrs[tr].add(b0 + 6 + off) as *const u32;
        let ku = k as u32;
        let (x0, x1) = (vld1q_u32(ep0), vld1q_u32(ep0.add(4)));
        let (y0, y1) = (vld1q_u32(ep1), vld1q_u32(ep1.add(4)));
        a0[0] = vmlal_n_u32(a0[0], vget_low_u32(x0), ku);
        a0[1] = vmlal_high_n_u32(a0[1], x0, ku);
        a0[2] = vmlal_n_u32(a0[2], vget_low_u32(x1), ku);
        a0[3] = vmlal_high_n_u32(a0[3], x1, ku);
        a1[0] = vmlal_n_u32(a1[0], vget_low_u32(y0), ku);
        a1[1] = vmlal_high_n_u32(a1[1], y0, ku);
        a1[2] = vmlal_n_u32(a1[2], vget_low_u32(y1), ku);
        a1[3] = vmlal_high_n_u32(a1[3], y1, ku);
    }
    let neg0 = reduce_pair(a0);
    let neg1 = reduce_pair(a1);

    [
        Fq4::from_base_coeffs(
            pos0[0].sub(neg0[0]),
            pos0[1].sub(neg0[1]),
            pos0[2].sub(neg0[2]),
            pos0[3].sub(neg0[3]),
        ),
        Fq4::from_base_coeffs(
            pos1[0].sub(neg1[0]),
            pos1[1].sub(neg1[1]),
            pos1[2].sub(neg1[2]),
            pos1[3].sub(neg1[3]),
        ),
    ]
}

#[cfg(target_arch = "aarch64")]
unsafe fn gather_std_taps_neon_x1(
    row_ptrs: &[*const [u64; 4]; 5],
    width: usize,
    b0: usize,
    flat_pos: &[(usize, usize, u64)],
    flat_neg: &[(usize, usize, u64)],
) -> Fq4 {
    use core::arch::aarch64::*;
    let z = vdupq_n_u64(0);
    let mut p = [z; 4];
    for &(tr, off, k) in flat_pos {
        debug_assert!(b0 + off < width);
        let ep = row_ptrs[tr].add(b0 + off) as *const u32;
        let ku = k as u32;
        let (x0, x1) = (vld1q_u32(ep), vld1q_u32(ep.add(4)));
        p[0] = vmlal_n_u32(p[0], vget_low_u32(x0), ku);
        p[1] = vmlal_high_n_u32(p[1], x0, ku);
        p[2] = vmlal_n_u32(p[2], vget_low_u32(x1), ku);
        p[3] = vmlal_high_n_u32(p[3], x1, ku);
    }
    let mut n = [z; 4];
    for &(tr, off, k) in flat_neg {
        debug_assert!(b0 + off < width);
        let ep = row_ptrs[tr].add(b0 + off) as *const u32;
        let ku = k as u32;
        let (x0, x1) = (vld1q_u32(ep), vld1q_u32(ep.add(4)));
        n[0] = vmlal_n_u32(n[0], vget_low_u32(x0), ku);
        n[1] = vmlal_high_n_u32(n[1], x0, ku);
        n[2] = vmlal_n_u32(n[2], vget_low_u32(x1), ku);
        n[3] = vmlal_high_n_u32(n[3], x1, ku);
    }
    let c: [F; 4] = std::array::from_fn(|j| {
        let pv = u128::from(vgetq_lane_u64::<0>(p[j]))
            + (u128::from(vgetq_lane_u64::<1>(p[j])) << 32);
        let nv = u128::from(vgetq_lane_u64::<0>(n[j]))
            + (u128::from(vgetq_lane_u64::<1>(n[j])) << 32);
        F(crate::field::reduce128_pub(pv)).sub(F(crate::field::reduce128_pub(nv)))
    });
    Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
}

/// Multilinear extension at `rho` of a `u32` vector (little-endian variables), used to evaluate
/// the implicit quotient from the prover's table indices.
pub fn eval_mle_u32(v: &[u32], rho: &[Fq4]) -> Fq4 {
    assert!(v.len() <= 1usize << rho.len());
    let (eq_lo, eq_hi, lo_bits) = DevelopOp::split_eq(rho);
    let lo_mask = (1usize << lo_bits) - 1;
    let mut acc = Fq4::ZERO;
    for (y, &x) in v.iter().enumerate() {
        if x != 0 {
            acc = acc.add(eq_hi[y >> lo_bits].mul(eq_lo[y & lo_mask]).mul_f(F::from_u64(u64::from(x))));
        }
    }
    acc
}

/// Parallel [`eval_mle_u32`].
pub fn eval_mle_u32_par(v: &[u32], rho: &[Fq4], threads: usize) -> Fq4 {
    assert!(v.len() <= 1usize << rho.len());
    let (eq_lo, eq_hi, lo_bits) = DevelopOp::split_eq(rho);
    let lo_mask = (1usize << lo_bits) - 1;
    let threads = threads.max(1);
    let per = v.len().div_ceil(threads).max(1);
    let mut parts = Vec::new();
    std::thread::scope(|sc| {
        let hs: Vec<_> = v
            .chunks(per)
            .enumerate()
            .map(|(t, chunk)| {
                let (eq_lo, eq_hi) = (&eq_lo, &eq_hi);
                sc.spawn(move || {
                    let mut acc = Fq4::ZERO;
                    for (i, &x) in chunk.iter().enumerate() {
                        if x != 0 {
                            let y = t * per + i;
                            acc = acc.add(eq_hi[y >> lo_bits].mul(eq_lo[y & lo_mask]).mul_f(F::from_u64(u64::from(x))));
                        }
                    }
                    acc
                })
            })
            .collect();
        for h in hs {
            parts.push(h.join().expect("mle worker panicked"));
        }
    });
    parts.into_iter().fold(Fq4::ZERO, |a, b| a.add(b))
}

#[path = "develop_sc1.rs"]
pub(crate) mod develop_sc1;
pub use develop_sc1::DevelopSc1;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn bench_q_kernels(reps: usize) {
    use std::hint::black_box;
    fn run_best(reps: usize, mut f: impl FnMut()) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = crate::clock::Instant::now();
            f();
            best = best.min(t0.elapsed().as_secs_f64() * 1e9);
        }
        best
    }

    #[cfg(target_arch = "aarch64")]
    println!(
        "KB q_default_modes qgather={:?} qeq={:?}",
        a64_qgather_mode(),
        a64_qeq_mode()
    );

    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    fn lcg_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        F::from_u64(*s ^ (*s >> 31)).0
    }
    fn lcg_fq4(s: &mut u64) -> Fq4 {
        Fq4::from_base_coeffs(
            F(lcg_u64(s)),
            F(lcg_u64(s)),
            F(lcg_u64(s)),
            F(lcg_u64(s)),
        )
    }

    // 1. MCU row-cache `eq_hi * eq_lo` runs (`64` runs of `48` Fq4s = `3072` products).
    let n_runs = 64usize;
    let run_len = 48usize;
    let eq_lo: Vec<Fq4> = (0..run_len).map(|_| lcg_fq4(&mut s)).collect();
    let eq_hi: Vec<Fq4> = (0..n_runs).map(|_| lcg_fq4(&mut s)).collect();
    let mut eq_out = [Fq4::ZERO; 48];
    let total_muls = (n_runs * run_len) as f64;

    let ns = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for &c in &eq_hi {
            for (d, &x) in eq_out.iter_mut().zip(&eq_lo) {
                *d = black_box(c).mul(x);
            }
            acc = acc.add(eq_out[0]);
        }
        black_box(acc);
    });
    println!("KB q_eq_scale_mcu48 variant=old_scalar ns_per_mul={:.2}", ns / total_muls);

    let ns = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for &c in &eq_hi {
            qeq_scale_run_ilp4(black_box(&eq_lo), &mut eq_out, black_box(c));
            acc = acc.add(eq_out[0]);
        }
        black_box(acc);
    });
    println!("KB q_eq_scale_mcu48 variant=ilp4 ns_per_mul={:.2}", ns / total_muls);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for &c in &eq_hi {
                crate::sc2_avx512::sc1_scale_slice_ifma(black_box(&eq_lo), &mut eq_out, black_box(c));
                acc = acc.add(eq_out[0]);
            }
            black_box(acc);
        });
        println!("KB q_eq_scale_mcu48 variant=ifma ns_per_mul={:.2}", ns / total_muls);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for &c in &eq_hi {
                crate::sc2_avx2::sc1_scale_slice_avx2(black_box(&eq_lo), &mut eq_out, black_box(c));
                acc = acc.add(eq_out[0]);
            }
            black_box(acc);
        });
        println!("KB q_eq_scale_mcu48 variant=avx2 ns_per_mul={:.2}", ns / total_muls);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for &c in &eq_hi {
                qeq_scale_run_neon(black_box(&eq_lo), &mut eq_out, black_box(c));
                acc = acc.add(eq_out[0]);
            }
            black_box(acc);
        });
        println!("KB q_eq_scale_mcu48 variant=neon ns_per_mul={:.2}", ns / total_muls);
    }

    // 2. Interior 512-sample tile-row tap gather (`256` same-parity samples, ~45 pos + ~20 neg taps).
    let width = 816usize;
    let rows_buf: [Vec<[u64; 4]>; 5] = core::array::from_fn(|_| {
        (0..width).map(|_| [lcg_u64(&mut s), lcg_u64(&mut s), lcg_u64(&mut s), lcg_u64(&mut s)]).collect()
    });
    let row_ptrs: [*const [u64; 4]; 5] = core::array::from_fn(|r| rows_buf[r].as_ptr());
    let mut fp = Vec::new();
    let mut fn_ = Vec::new();
    for tr in 0..5 {
        for off in 0..15 {
            let idx = 15 * tr + off;
            if idx % 11 == 0 {
                continue;
            }
            let k = ((idx as u64 * 1731 + 97) & 0x3fff) + 1;
            if idx % 3 == 0 {
                fn_.push((tr, off, k));
            } else {
                fp.push((tr, off, k));
            }
        }
    }
    let n_samp = 256usize;

    let ns = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for i in 0..n_samp {
            acc = acc.add(gather_std_taps_scalar_x1(
                black_box(&row_ptrs),
                width,
                3 * i,
                black_box(&fp),
                black_box(&fn_),
            ));
        }
        black_box(acc);
    });
    println!("KB q_gather_taps variant=scalar ns_per_sample={:.2}", ns / n_samp as f64);

    let ns = run_best(reps, || {
        let mut acc = Fq4::ZERO;
        for i in (0..n_samp).step_by(2) {
            let v = gather_std_taps_ilp_x2(
                black_box(&row_ptrs),
                width,
                3 * i,
                black_box(&fp),
                black_box(&fn_),
            );
            acc = acc.add(v[0]).add(v[1]);
        }
        black_box(acc);
    });
    println!("KB q_gather_taps variant=ilp2 ns_per_sample={:.2}", ns / n_samp as f64);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::ifma_allowed() {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for i in (0..n_samp).step_by(4) {
                let v = gather_std_taps_ifma_x4(
                    black_box(&row_ptrs),
                    width,
                    3 * i,
                    black_box(&fp),
                    black_box(&fn_),
                );
                acc = acc.add(v[0]).add(v[3]);
            }
            black_box(acc);
        });
        println!("KB q_gather_taps variant=ifma4 ns_per_sample={:.2}", ns / n_samp as f64);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for i in (0..n_samp).step_by(2) {
                let v = gather_std_taps_avx2_x2(
                    black_box(&row_ptrs),
                    width,
                    3 * i,
                    black_box(&fp),
                    black_box(&fn_),
                );
                acc = acc.add(v[0]).add(v[1]);
            }
            black_box(acc);
        });
        println!("KB q_gather_taps variant=avx2_2 ns_per_sample={:.2}", ns / n_samp as f64);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for i in (0..n_samp).step_by(2) {
                let v = gather_std_taps_neon_x2(
                    black_box(&row_ptrs),
                    width,
                    3 * i,
                    black_box(&fp),
                    black_box(&fn_),
                );
                acc = acc.add(v[0]).add(v[1]);
            }
            black_box(acc);
        });
        println!("KB q_gather_taps variant=neon2 ns_per_sample={:.2}", ns / n_samp as f64);

        let ns = run_best(reps, || unsafe {
            let mut acc = Fq4::ZERO;
            for i in (0..n_samp).step_by(4) {
                let v = gather_std_taps_neon_x4(
                    black_box(&row_ptrs),
                    width,
                    3 * i,
                    black_box(&fp),
                    black_box(&fn_),
                );
                acc = acc.add(v[0]).add(v[3]);
            }
            black_box(acc);
        });
        println!("KB q_gather_taps variant=neon4 ns_per_sample={:.2}", ns / n_samp as f64);
    }
}

#[cfg(test)]
mod simd_diff_tests {
    use super::*;
    use crate::xof::Shake256;
    use zkd_dng_core::{
        CropRect, RedactionBox, SiteKind, ToneParams, TonePoint, DEFAULT_KERNEL_SHIFT,
        TONE_POINT_MAX,
    };

    fn sample_u64_below_p(xof: &mut Shake256) -> u64 {
        F::sample_uniform(xof).0
    }

    fn test_descriptor(cfa: CfaPhase, w: usize, h: usize, edited: bool) -> DevDescriptor {
        let mut wb_gains = [256u32; 4];
        for (pos, g) in wb_gains.iter_mut().enumerate() {
            *g = match cfa.site_at_pos(pos) {
                SiteKind::R => 525,
                SiteKind::Gr | SiteKind::Gb => 256,
                SiteKind::B => 397,
            };
        }
        let mut d = DevDescriptor {
            cfa,
            bits: 14,
            black: [512, 513, 512, 511],
            white: 16_383,
            wb_gains,
            wb_shift: 8,
            color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
            matrix_shift: 10,
            kernel_shift: DEFAULT_KERNEL_SHIFT,
            crop: None,
            redactions: Vec::new(),
            tone: ToneParams {
                exposure_ev_hundredths: 35,
                curve: vec![
                    TonePoint { x: 0, y: 0 },
                    TonePoint { x: 5_000, y: 5_000 },
                    TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
                ],
            },
            output_bits: 8,
        };
        if edited {
            let (cw, ch) = (w - 10, h - 8);
            d.crop = Some(CropRect { x: 4, y: 2, width: cw, height: ch });
            d.redactions = vec![
                RedactionBox { x: 3, y: 5, width: cw / 3, height: ch / 3, fill: [0, 0, 0] },
                RedactionBox { x: cw / 4, y: ch / 4, width: cw / 3, height: ch / 4, fill: [0, 0, 0] },
            ];
        }
        d
    }

    #[test]
    fn q_gather_differential_random_and_worst_case() {
        // 1. Direct kernel differential check on worst-case (`P - 1`, maximal tap magnitudes, 75
        //    taps, unaligned `b0`) and random rows.
        let width = 60usize;
        let max_rows: Vec<Vec<[u64; 4]>> = (0..5)
            .map(|tr| {
                (0..width)
                    .map(|i| {
                        if (tr + i) % 13 == 0 {
                            [0; 4]
                        } else {
                            [P - 1, P - 1 - (i as u64 % 7), P - 1 - (tr as u64), P - 1]
                        }
                    })
                    .collect()
            })
            .collect();
        let max_ptrs: [*const [u64; 4]; 5] = std::array::from_fn(|tr| max_rows[tr].as_ptr());

        for &max_k in &[(1u64 << 20) - 1, (1u64 << 23) - 1, 1u64 << 23] {
            let full_taps: Vec<(usize, usize, u64)> = (0..5)
                .flat_map(|tr| (0..15).map(move |off| (tr, off, max_k - ((tr + off) as u64 % 5))))
                .collect();
            let empty_taps: Vec<(usize, usize, u64)> = Vec::new();
            for (fp, fn_) in [
                (&full_taps[..], &empty_taps[..]),
                (&empty_taps[..], &full_taps[..]),
                (&full_taps[..38], &full_taps[38..]),
            ] {
                for b0 in [0usize, 1, 3, 7, 24] {
                    let want1 = gather_std_taps_scalar_x1(&max_ptrs, width, b0, fp, fn_);
                    let got1 = gather_std_taps_x1(&max_ptrs, width, b0, fp, fn_, max_k);
                    assert_eq!(got1, want1, "x1 worst-case mismatch max_k={max_k} b0={b0}");

                    let want4 = [
                        gather_std_taps_scalar_x1(&max_ptrs, width, b0, fp, fn_),
                        gather_std_taps_scalar_x1(&max_ptrs, width, b0 + 6, fp, fn_),
                        gather_std_taps_scalar_x1(&max_ptrs, width, b0 + 12, fp, fn_),
                        gather_std_taps_scalar_x1(&max_ptrs, width, b0 + 18, fp, fn_),
                    ];
                    let got4 = gather_std_taps_x4(&max_ptrs, width, b0, fp, fn_, max_k);
                    assert_eq!(got4, want4, "x4 worst-case mismatch max_k={max_k} b0={b0}");
                    let ilp_lo = gather_std_taps_ilp_x2(&max_ptrs, width, b0, fp, fn_);
                    let ilp_hi = gather_std_taps_ilp_x2(&max_ptrs, width, b0 + 12, fp, fn_);
                    assert_eq!(
                        [ilp_lo[0], ilp_lo[1], ilp_hi[0], ilp_hi[1]],
                        want4,
                        "ilp_x2 worst-case max_k={max_k} b0={b0}"
                    );
                    #[cfg(target_arch = "x86_64")]
                    crate::simd::with_no_avx512_env(Some("1"), || {
                        let avx2_1 = gather_std_taps_x1(&max_ptrs, width, b0, fp, fn_, max_k);
                        let avx2_4 = gather_std_taps_x4(&max_ptrs, width, b0, fp, fn_, max_k);
                        assert_eq!(avx2_1, want1, "avx2 x1 worst-case max_k={max_k} b0={b0}");
                        assert_eq!(avx2_4, want4, "avx2 x4 worst-case max_k={max_k} b0={b0}");
                    });
                    #[cfg(target_arch = "aarch64")]
                    for gm in [
                        A64QGatherMode::Neon2,
                        A64QGatherMode::Neon4,
                        A64QGatherMode::Ilp2,
                        A64QGatherMode::Scalar,
                    ] {
                        with_a64_qgather_mode(gm, || {
                            let m1 = gather_std_taps_x1(&max_ptrs, width, b0, fp, fn_, max_k);
                            let m4 = gather_std_taps_x4(&max_ptrs, width, b0, fp, fn_, max_k);
                            assert_eq!(m1, want1, "a64 {gm:?} x1 worst max_k={max_k} b0={b0}");
                            assert_eq!(m4, want4, "a64 {gm:?} x4 worst max_k={max_k} b0={b0}");
                        });
                    }
                }
            }
        }

        let mut xof = Shake256::new();
        xof.absorb(b"q-gather-diff-random");
        for trial in 0..16usize {
            let w = 45 + trial;
            let rows: Vec<Vec<[u64; 4]>> = (0..5)
                .map(|_| {
                    (0..w)
                        .map(|_| std::array::from_fn(|_| sample_u64_below_p(&mut xof)))
                        .collect()
                })
                .collect();
            let ptrs: [*const [u64; 4]; 5] = std::array::from_fn(|tr| rows[tr].as_ptr());
            let mut buf = [0u8; 8];
            xof.squeeze(&mut buf);
            let max_k = if trial % 2 == 0 { (1u64 << 20) - 1 } else { (1u64 << 23) - 1 };
            let n_pos = (buf[0] as usize) % 76;
            let n_neg = (buf[1] as usize) % (76 - n_pos);
            let mut sample_taps = |n: usize| -> Vec<(usize, usize, u64)> {
                (0..n)
                    .map(|_| {
                        let mut b = [0u8; 8];
                        xof.squeeze(&mut b);
                        let raw = u64::from_le_bytes(b);
                        let tr = (raw as usize) % 5;
                        let off = ((raw >> 8) as usize) % 15;
                        let k = ((raw >> 16) % max_k).max(1);
                        (tr, off, k)
                    })
                    .collect()
            };
            let fp = sample_taps(n_pos);
            let fn_ = sample_taps(n_neg);
            for b0 in [0usize, 2, 5, w - 33] {
                let want4 = [
                    gather_std_taps_scalar_x1(&ptrs, w, b0, &fp, &fn_),
                    gather_std_taps_scalar_x1(&ptrs, w, b0 + 6, &fp, &fn_),
                    gather_std_taps_scalar_x1(&ptrs, w, b0 + 12, &fp, &fn_),
                    gather_std_taps_scalar_x1(&ptrs, w, b0 + 18, &fp, &fn_),
                ];
                let got4 = gather_std_taps_x4(&ptrs, w, b0, &fp, &fn_, max_k);
                assert_eq!(got4, want4, "random x4 mismatch trial={trial} b0={b0}");
                let got1 = gather_std_taps_x1(&ptrs, w, b0 + 3, &fp, &fn_, max_k);
                let want1 = gather_std_taps_scalar_x1(&ptrs, w, b0 + 3, &fp, &fn_);
                assert_eq!(got1, want1, "random x1 mismatch trial={trial} b0={b0}");
            }
        }

        // 2. Full tiled `build_q_samples` / `build_q_table` differential check across odd tails,
        //    multiple 64-column tiles, all CFA phases, crops, redactions, and thread counts.
        let phases = [CfaPhase::Rggb, CfaPhase::Grbg, CfaPhase::Gbrg, CfaPhase::Bggr];
        for (idx, &(w, h, m, r, edited)) in [
            (138usize, 50usize, 32usize, 8usize, false),
            (142, 54, 32, 8, true),
            (70, 38, 16, 8, false),
            (74, 42, 16, 8, true),
        ]
        .iter()
        .enumerate()
        {
            let desc = test_descriptor(phases[idx], w, h, edited);
            let params = greyhound::Params {
                kappa: 1,
                kappa2: 1,
                m,
                r,
                seed_a: 0,
                seed_b: 0,
                beta_sq: 0,
                linf_cap: 0,
            };
            let op = DevelopOp::new(&desc, w, h, &params).unwrap();
            let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
            let ell_v = (RING_D * m * r).next_power_of_two().trailing_zeros() as usize;
            let rho: Vec<Fq4> = (0..ell_w)
                .map(|j| {
                    if j % 5 == 0 {
                        Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1))
                    } else {
                        Fq4::sample_uniform(&mut xof)
                    }
                })
                .collect();
            let want_qs = op.build_q_samples_scatter(&rho, 2);
            let radix = F::from_u64(LIMB_RADIX);
            let mut want_qt = vec![Fq4::ZERO; 1usize << ell_v];
            for (k, &v) in want_qs.iter().enumerate() {
                want_qt[2 * k] = v;
                want_qt[2 * k + 1] = v.mul_f(radix);
            }
            assert_eq!(want_qs, op.build_q_samples_gather_tiled(&rho, 3, 7, 30));
            for th in [1usize, 3, 16] {
                assert_eq!(op.build_q_samples(&rho, th), want_qs, "qs {w}x{h} th={th}");
                assert_eq!(op.build_q_table(&rho, ell_v, th), want_qt, "qt {w}x{h} th={th}");
            }
            #[cfg(target_arch = "x86_64")]
            crate::simd::with_no_avx512_env(Some("1"), || {
                assert_eq!(op.build_q_samples(&rho, 1), want_qs, "avx2 qs {w}x{h}");
            });
            #[cfg(target_arch = "aarch64")]
            if idx >= 2 {
                for gm in [
                    A64QGatherMode::Neon2,
                    A64QGatherMode::Neon4,
                    A64QGatherMode::Ilp2,
                    A64QGatherMode::Scalar,
                ] {
                    with_a64_qgather_mode(gm, || {
                        assert_eq!(
                            op.build_q_samples_gather_tiled(&rho, 3, 7, 30),
                            want_qs,
                            "a64 {gm:?} unaligned tile {w}x{h}"
                        );
                    });
                }
                for em in [A64QEqMode::Old, A64QEqMode::Ilp4, A64QEqMode::Neon] {
                    with_a64_qeq_mode(em, || {
                        assert_eq!(op.build_q_samples(&rho, 3), want_qs, "a64 {em:?} qs {w}x{h}");
                    });
                }
            }
        }
    }

    #[test]
    fn eval_offset_closed_form_matches_linear_reference() {
        let mut xof = Shake256::new();
        xof.absorb(b"eval-offset-closed-form-diff");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let phases = [CfaPhase::Rggb, CfaPhase::Grbg, CfaPhase::Gbrg, CfaPhase::Bggr];

        // Cover MCU-aligned and unaligned widths/heights, heights < 16, zero boxes, single
        // MCU-aligned and unaligned boxes, full-width boxes, wide >= 4-MCU interior runs, and
        // overlapping boxes with distinct fills (testing last-box-wins precedence).
        for (case_idx, (w, h, crop, boxes)) in [
            // 1. Aligned width & height, no redactions.
            (160usize, 64usize, None, vec![]),
            // 2. Cropped to MCU-aligned width & height, wide >= 4-MCU box + overlapping box.
            (
                176,
                96,
                Some(CropRect { x: 4, y: 2, width: 160, height: 80 }),
                vec![
                    RedactionBox { x: 16, y: 16, width: 96, height: 48, fill: [0, 0, 0] },
                    RedactionBox { x: 32, y: 20, width: 64, height: 28, fill: [255, 0, 255] },
                ],
            ),
            // 3. Full-width MCU-aligned redaction across multiple bands.
            (
                128,
                80,
                None,
                vec![RedactionBox { x: 0, y: 16, width: 128, height: 32, fill: [255, 255, 255] }],
            ),
            // 4. Unaligned width and height, unaligned overlapping boxes + out-of-bounds/zero box.
            (
                142,
                54,
                Some(CropRect { x: 2, y: 4, width: 131, height: 45 }),
                vec![
                    RedactionBox { x: 0, y: 0, width: 0, height: 10, fill: [0, 0, 0] },
                    RedactionBox { x: 5, y: 7, width: 90, height: 31, fill: [0, 255, 0] },
                    RedactionBox { x: 20, y: 12, width: 85, height: 22, fill: [255, 255, 0] },
                    RedactionBox { x: 110, y: 30, width: 50, height: 40, fill: [0, 0, 255] },
                ],
            ),
            // 5. Small height < 16 (`full == 0`) with partial band only.
            (
                48,
                14,
                Some(CropRect { x: 2, y: 2, width: 37, height: 11 }),
                vec![RedactionBox { x: 3, y: 2, width: 20, height: 6, fill: [0, 0, 0] }],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let mut desc = test_descriptor(phases[case_idx % 4], w, h, false);
            desc.crop = crop;
            desc.redactions = boxes;
            let params = greyhound::Params {
                kappa: 1,
                kappa2: 1,
                m: 64,
                r: 16,
                seed_a: 0,
                seed_b: 0,
                beta_sq: 0,
                linf_cap: 0,
            };
            let op = DevelopOp::new(&desc, w, h, &params).unwrap();
            let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
            for extra_vars in [0usize, 2] {
                let rho_rand: Vec<Fq4> =
                    (0..ell_w + extra_vars).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let rho_worst: Vec<Fq4> = (0..ell_w + extra_vars)
                    .map(|j| match j % 4 {
                        0 => top,
                        1 => Fq4::ZERO,
                        2 => Fq4::ONE,
                        _ => Fq4::sample_uniform(&mut xof),
                    })
                    .collect();
                for rho in [&rho_rand, &rho_worst] {
                    let want = op.eval_offset_linear(rho, 2);
                    let got = op.eval_offset(rho, 1);
                    assert_eq!(got, want, "eval_offset mismatch case={case_idx} extra={extra_vars}");
                }
            }
        }
    }

    #[test]
    fn witness_fused_packed_matches_reference() {
        let mut xof = Shake256::new();
        xof.absorb(b"witness-fused-packed-diff");
        let phases = [CfaPhase::Rggb, CfaPhase::Grbg, CfaPhase::Gbrg, CfaPhase::Bggr];
        let cases: [(usize, usize, Option<CropRect>, Vec<RedactionBox>, u8); 5] = [
            // Full MCU-aligned interior SIMD path (random).
            (80, 64, None, Vec::new(), 0),
            // Non-16-aligned width (`out_w % 4 != 0` => `mcu_row_step = 4`).
            (66, 50, None, Vec::new(), 0),
            // Cropped + redactions crossing MCU edges.
            (
                96,
                64,
                Some(CropRect { x: 4, y: 2, width: 78, height: 54 }),
                vec![
                    RedactionBox { x: 10, y: 8, width: 22, height: 18, fill: [0, 0, 0] },
                    RedactionBox { x: 48, y: 32, width: 16, height: 16, fill: [0, 0, 0] },
                ],
                0,
            ),
            // All-zero sensor samples.
            (64, 48, None, Vec::new(), 1),
            // All-max 14-bit sensor samples (`16383`).
            (64, 48, None, Vec::new(), 2),
        ];

        for (case_idx, (w, h, crop, boxes, mode)) in cases.into_iter().enumerate() {
            let mut desc = test_descriptor(phases[case_idx % 4], w, h, false);
            desc.crop = crop;
            desc.redactions = boxes;
            let params = greyhound::Params {
                kappa: 1,
                kappa2: 1,
                m: 64,
                r: 64,
                seed_a: 0,
                seed_b: 0,
                beta_sq: 0,
                linf_cap: 0,
            };
            let op = DevelopOp::new(&desc, w, h, &params).unwrap();
            let mut samples = vec![0u16; w * h];
            match mode {
                1 => {}
                2 => samples.fill((1u16 << 14) - 1),
                _ => {
                    for s in &mut samples {
                        let mut b = [0u8; 2];
                        xof.squeeze(&mut b);
                        *s = u16::from_le_bytes(b) & ((1 << 14) - 1);
                    }
                }
            }

            let (want_t, want_rem) = op.witness(&samples, 2).unwrap();
            let want_w1: Vec<u8> =
                want_t.iter().map(|&ti| op.table.entries[ti as usize]).collect();
            let mut want_mult = vec![0u64; op.table_size()];
            for &ti in &want_t {
                want_mult[ti as usize] += 1;
            }
            let (want_packed, _) = crate::rangeproof::pack_value_bit_planes_par(
                want_rem.len(),
                op.shift() as usize,
                |i| want_rem[i],
                64,
                2,
            );

            for th in [1usize, 3, 7] {
                let (got_t, got_packed, got_w1, got_mult) =
                    op.witness_fused_packed(&samples, th).unwrap();
                assert_eq!(got_t, want_t, "t_idx case={case_idx} th={th}");
                assert_eq!(got_packed, want_packed, "rem_packed case={case_idx} th={th}");
                assert_eq!(got_w1, want_w1, "w1 case={case_idx} th={th}");
                assert_eq!(got_mult, want_mult, "mult case={case_idx} th={th}");
            }

            // Direct differential check of SIMD `conv_interior_row_16` vs scalar reference.
            if w >= 20 && h >= 20 {
                let taps_i64 = op.nonzero_taps();
                let taps_i32: [RowTapsI32; 4] = core::array::from_fn(|p| {
                    let mut by_row: [Vec<(usize, [i32; 3])>; 5] = Default::default();
                    for (&(tr, tc), k) in taps_i64[p].pos.iter().zip(&taps_i64[p].k) {
                        by_row[tr].push((tc, [k[0] as i32, k[1] as i32, k[2] as i32]));
                    }
                    RowTapsI32 { by_row }
                });
                let off_i32: [[i32; 3]; 4] = core::array::from_fn(|p| {
                    [
                        op.kernels.offsets[p][0] as i32,
                        op.kernels.offsets[p][1] as i32,
                        op.kernels.offsets[p][2] as i32,
                    ]
                });
                let (fy, fx0) = (4usize, 2usize);
                let p_ev = CfaPhase::pos(fy, fx0);
                let p_od = p_ev ^ 1;
                let (mut wt_ev, mut wt_od, mut wr_ev, mut wr_od) =
                    ([[0u32; 8]; 3], [[0u32; 8]; 3], [[0u32; 8]; 3], [[0u32; 8]; 3]);
                let w_ok = conv_interior_row_16_scalar(
                    &samples,
                    w,
                    fy,
                    fx0,
                    &taps_i32[p_ev],
                    &taps_i32[p_od],
                    off_i32[p_ev],
                    off_i32[p_od],
                    op.shift(),
                    op.kernels.lo as i32,
                    (op.kernels.denom - 1) as i32,
                    op.table_size() as i32,
                    &mut wt_ev,
                    &mut wt_od,
                    &mut wr_ev,
                    &mut wr_od,
                );
                let (mut gt_ev, mut gt_od, mut gr_ev, mut gr_od) =
                    ([[0u32; 8]; 3], [[0u32; 8]; 3], [[0u32; 8]; 3], [[0u32; 8]; 3]);
                let g_ok = conv_interior_row_16(
                    &samples,
                    w,
                    fy,
                    fx0,
                    &taps_i32[p_ev],
                    &taps_i32[p_od],
                    off_i32[p_ev],
                    off_i32[p_od],
                    op.shift(),
                    op.kernels.lo as i32,
                    (op.kernels.denom - 1) as i32,
                    op.table_size() as i32,
                    &mut gt_ev,
                    &mut gt_od,
                    &mut gr_ev,
                    &mut gr_od,
                );
                assert_eq!(
                    (g_ok, gt_ev, gt_od, gr_ev, gr_od),
                    (w_ok, wt_ev, wt_od, wr_ev, wr_od),
                    "conv_interior_row_16 case={case_idx}"
                );
            }
        }
    }
}
