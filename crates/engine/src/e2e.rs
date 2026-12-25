//! End-to-end non-interactive proof of image cropping over committed 8-bit images using a
//! single-pass degree-2 sum-check over the quartic extension field `F_{q^4}`.
//!
//! # Statement
//! Public inputs: two-level Ajtai commitment parameters (`greyhound::Params`), outer commitment
//! `u` to a hidden 8-bit image `v` packed 64 bytes per ring element (`greyhound::commit`), a
//! crop rectangle `rect` (`img_w x img_h x channels`, sub-rectangle `(x0, y0, crop_w, crop_h)`),
//! and the public cropped image `w` of length `m_w = crop_w * crop_h * channels`.
//! Claim: `w` equals the exact crop `T * v` of the committed image `v` (divisor `D_div = 1`,
//! no remainder witness).
//!
//! # Padding to the Power-of-Two / `m * r` Bridge Layout
//! Input images have arbitrary dimensions `W x H x C` (`N_v = W * H * C` bytes in row-major
//! channel-interleaved order `idx = ((y * W) + x) * C + c`). To satisfy the tensor-separability
//! invariant of `bridge::build_ring_eval_vectors_fq4`:
//! - Ring degree is `D = 64 = 2^6`; chunk width `m = params.m` must be a power of two
//!   (`ell_m = log2(m)`); chunk count `r = params.r >= 1` is arbitrary with `N_v <= D * m * r`.
//! - The packed witness `f: [[u8; D]; m * r]` places raw bytes `v[0..N_v]` in slots `0..N_v`
//!   and zero-pads trailing slots `[N_v, D * m * r)` inside the final chunk(s).
//! - The input sum-check hypercube has dimension `ell_v = 6 + ell_m + ceil(log2(r))`; chunks
//!   `i in [r, 2^{ceil(log2(r))})` (indices `[D * m * r, 2^{ell_v})`) are implicitly zero and
//!   never stored or committed.
//! - The output hypercube has dimension `ell_w = ceil(log2(m_w))`, with indices `[m_w, 2^{ell_w})`
//!   implicitly zero.
//!
//! # Linear-in-Output-Size Verifier Evaluation of `w~(tau)` and `T~(tau, rho)`
//! For a crop selection map `k |-> pi(k) = (((y0 + y') * W) + (x0 + x')) * C + c`, each output
//! row `k in [0, m_w)` has exactly one nonzero entry `T_{k, pi(k)} = 1`. Thus:
//! - `w~(tau) = sum_{k=0}^{m_w - 1} w[k] * eq(tau, k)` over `F_{q^4}`. Splitting
//!   `tau = (tau_lo, tau_hi)` at `ell_w / 2` builds two `eq` tables of total size `O(sqrt(m_w))`
//!   and evaluates `w~(tau)` in one multithreaded pass with delayed `u128` reduction (`Fq4Acc`),
//!   taking `O(m_w)` time and `O(sqrt(m_w))` memory.
//! - `T~(tau, rho) = sum_{k=0}^{m_w - 1} eq(tau, k) * eq(rho, pi(k))` over `F_{q^4}`. Splitting
//!   `tau` at `ell_w / 2` and `rho` at `ell_v / 2` factors both `eq_tau_hi` and `eq_rho_hi` out
//!   of every contiguous segment (1 `Fq4` multiplication per output byte) across threads, with
//!   automatic direct `O(m_w * ell_v)` fallback when `m_w * ell_v < 2^{ell_v/2} + 2^{ceil(ell_v/2)}`.
//!
//! # Peak Memory Derivation
//! Let `N_v = W * H * C` (input bytes), `m_w = crop_w * crop_h * C` (output bytes),
//! `ell_v = 6 + log2(m) + ceil(log2(r))`, and `ell_w = ceil(log2(m_w))`. No dense `2^{ell_v}`
//! extension-field table is ever allocated:
//! - Prover sum-check working tables (`peak_table_bytes`, tracked exactly per run):
//!   - Split `eq(tau)` tables: `(2^{floor(ell_w/2)} + 2^{ceil(ell_w/2)}) * 32` B (`O(sqrt(m_w))`;
//!     `384 KiB` at 30 MP centre-half crop).
//!   - Early streaming rounds `0..5`: adds `<= (2^{floor(ell_w/2)} + 32) * 32` B (`~130 KiB`).
//!   - Switchover round 5 (`L = 2^{ell_v - 6}`): `2 * L * 32` B + split tables (`~128.5 MiB` at
//!     30 MP `ell_v = 27`), after which switchover scratch and split tables are dropped.
//!   - Dense ping-pong rounds `6..ell_v - 1`: `fa_cur (L)`, `ga_cur (L)`, `fa_nxt (L/2)`,
//!     `ga_nxt (L/2)`, reused with zero per-round allocations:
//!     `3 * L * 32 = 96 * 2^{ell_v - 6} = (3/2) * 2^{ell_v}` bytes (`192 MiB` exact at 30 MP
//!     `ell_v = 27`, independent of `m_w`).
//! - Prover non-sum-check resident buffers: packed input `f` (`64 * m * r` B, ~91 MB at 30 MP),
//!   inner commitments `t` (`512 * kappa * r` B), bridge `bin` vectors (`4 * 512 * m` B, ~33 MB
//!   at `m = 16384`), and folded `z` (`512 * m` B, ~8 MB).
//! - Verifier working memory: `O(sqrt(m_w) + sqrt(2^{ell_v}) + m)` (~45 MiB at 30 MP).
//!
//! # Soundness Argument (Single Pass over `F_{q^4}` + Single Batched Opening)
//! 1. **Fiat--Shamir round-by-round soundness of the quartic sum-check**:
//!    `F_{q^4} = F_{q^2}[v] / (v^2 - u)` is a field of size `q^4 ≈ 2^256`. A single zero-check
//!    challenge `tau <- F_{q^4}^{ell_w}` has Schwartz--Zippel error `<= ell_w / q^4 <= 2^-251`,
//!    and each round of the degree-2 sum-check over `F_{q^4}` has round-by-round soundness error
//!    `<= 2 / q^4 ≈ 2^-255` (total interactive error `<= (ell_w + 2 * ell_v) / q^4 <= 2^-249`).
//!    Because every individual round has `~255`-bit soundness, a `Q`-query ROM adversary cannot
//!    grind individual Fiat--Shamir rounds (forging probability `<= Q * max(ell_w, 2) / q^4`,
//!    giving full `>= 128`-bit post-Fiat--Shamir soundness in a single pass with no repetition).
//! 2. **Single-opening batching of the four base-ring claims**:
//!    The quartic bridge decomposes the evaluation point `rho in F_{q^4}^{ell_v}` into `bout`
//!    (`Vec<Fq4>`) and four base-ring inner-product vectors `bins = [bin_0, bin_1, bin_2, bin_3]`
//!    in `R_q^m`, corresponding to the four `F_q` coordinates `(1, u, v, u*v)` of `F_{q^4}`.
//!    Rather than running four separate `greyhound` openings, we batch all four claims into one
//!    unmodified `greyhound` opening:
//!    - The prover sends `t` and all four canonical vectors `w_evals[c] in R_q^r` (`c in 0..4`)
//!      and absorbs them into the SHAKE256 transcript *before* drawing batching challenges.
//!    - The verifier deterministically checks
//!      `ct(sum_i bout[i] * (w_0[i] + u*w_1[i] + v*w_2[i] + uv*w_3[i])) == y_v_req` in `F_{q^4}`.
//!    - The transcript squeezes three i.i.d. uniform ring challenges `gamma_1, gamma_2, gamma_3`
//!      in `R_q` (plus one transcript-binding ring element `bout_scalar in R_q`), forming
//!      `bin_comb = bin_0 + sum_{c=1}^3 gamma_c * bin_c` and
//!      `w_comb[i] = w_0[i] + sum_{c=1}^3 gamma_c * w_c[i]`.
//!    - One unmodified `greyhound::verify` certifies `B * Dig(t) == u`, norm bounds on `z`,
//!      `A0 * z == sum_i c_i * (t_i - 128 A0 J)`, and
//!      `<z, bin_comb> == sum_i c_i * (w_comb[i] - 128 <J, bin_comb>)`.
//!    - Under Module-SIS binding of `(A0, B)` and coordinate-wise special soundness of
//!      `greyhound`, the committed outer value `u` uniquely fixes the extracted short witness
//!      `f_bar = (f_bar_0, ..., f_bar_{r-1})` independently of `(gamma_1, gamma_2, gamma_3)`,
//!      and Check 5 enforces `<f_bar_i, bin_comb> == w_comb[i]` for every chunk `i in 0..r`.
//!    - Let `Delta_i^{(c)} = w_c[i] - <f_bar_i, bin_c> in R_q`, fixed before `gamma_1..gamma_3`
//!      are sampled. Because `q = 2^64 - 2^32 - 31` has `ord_128(q) = 4`, `X^64 + 1` splits into
//!      16 irreducible degree-4 factors over `F_q`, so `R_q ~= (F_{q^4})^{16}`. Any nonzero
//!      `Delta_{i^*}^{(c^*)} in R_q` is nonzero in at least one CRT slot `s^*`, where
//!      `(gamma_{1,s^*}, gamma_{2,s^*}, gamma_{3,s^*})` are i.i.d. uniform over the field
//!      `F_{q^4}` of size `q^4 ≈ 2^256`. Hence
//!      `Pr[Delta_{i^*}^{(0)} + sum_{c=1}^3 gamma_c * Delta_{i^*}^{(c)} == 0 in R_q] <= 1 / q^4 ≈ 2^-256`
//!      (zero if all `c >= 1` terms vanish in slot `s^*`), certifying all four base-ring claims
//!      simultaneously without loss of soundness.

use crate::bridge::{check_constant_term_fq4, conjugate_fq4, pack_pixels, Rq4};
use crate::edit::{eval_mle_ones_ext, EditDesc};
use crate::fext::{ExtField, Fq4, Fq4Acc};
use crate::field::F;
use crate::greyhound;
use crate::rangeproof::{
    build_col_masks_from_packed_planes, build_compact_planes_eval_vectors_fq4_par,
    combine_folded_nu_evals, default_rem_params, overlap_weights, pack_compact_bit_planes_u64_par,
    pack_compact_planes_from_bits,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    eq_table_ext, prove_edit_sc1_single_ext, prove_fused_range_cubic_ext,
    prove_fused_range_cubic_packed_ext, prove_selection_u8_single_ext,
    verify_fused_range_cubic_ext, verify_sumcheck_ext, CubicSumcheckProof4, StridedSelection,
    SumcheckProof4, Transcript,
};
use crate::xof::{shake256_tree_hash, Shake256};
use std::thread;
use crate::clock::Instant;

/// Extension degree over `F_q` used by the end-to-end crop sum-check (`F_{q^4}`).
pub const E2E_EXT_DEGREE: usize = Fq4::DEGREE;

const TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-e2e-crop-fq4-v3";
const W_HASH_DOMAIN: &[u8] = b"zkdrk-e2e-crop-w-v2";
const EDIT_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-e2e-edit-fq4-v2";
const EDIT_W_HASH_DOMAIN: &[u8] = b"zkdrk-w-pixels-v3";

/// Public crop rectangle inside an interleaved `img_w x img_h x channels` image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropRect {
    pub img_w: usize,
    pub img_h: usize,
    pub channels: usize,
    pub x0: usize,
    pub y0: usize,
    pub crop_w: usize,
    pub crop_h: usize,
}

impl CropRect {
    pub const fn new(
        img_w: usize,
        img_h: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        crop_w: usize,
        crop_h: usize,
    ) -> Self {
        Self { img_w, img_h, channels, x0, y0, crop_w, crop_h }
    }

    /// Total number of bytes in the original image (`img_w * img_h * channels`).
    pub fn input_len(&self) -> Option<usize> {
        self.img_w.checked_mul(self.img_h)?.checked_mul(self.channels)
    }

    /// Total number of bytes in the cropped image (`crop_w * crop_h * channels`).
    pub fn output_len(&self) -> Option<usize> {
        self.crop_w.checked_mul(self.crop_h)?.checked_mul(self.channels)
    }

    /// Returns `true` iff all dimensions are positive, non-overflowing, and the crop lies within
    /// the original image bounds.
    pub fn is_valid(&self) -> bool {
        if self.img_w == 0
            || self.img_h == 0
            || self.channels == 0
            || self.crop_w == 0
            || self.crop_h == 0
        {
            return false;
        }
        let x_ok = self.x0.checked_add(self.crop_w).is_some_and(|end| end <= self.img_w);
        let y_ok = self.y0.checked_add(self.crop_h).is_some_and(|end| end <= self.img_h);
        x_ok && y_ok && self.input_len().is_some() && self.output_len().is_some()
    }

    /// Extract the cropped image bytes from a flat row-major interleaved byte slice `v`.
    pub fn apply(&self, v: &[u8]) -> Vec<u8> {
        apply_crop(v, self)
    }
}

/// Extract the cropped image bytes `w` from flat row-major interleaved pixels `v`.
pub fn apply_crop(v: &[u8], rect: &CropRect) -> Vec<u8> {
    assert!(rect.is_valid(), "invalid crop rectangle");
    let n_v = rect.input_len().unwrap();
    let m_w = rect.output_len().unwrap();
    assert_eq!(v.len(), n_v, "input image byte length must equal img_w * img_h * channels");
    let mut w = Vec::with_capacity(m_w);
    let row_bytes = rect.crop_w * rect.channels;
    for dy in 0..rect.crop_h {
        let src_start = ((rect.y0 + dy) * rect.img_w + rect.x0) * rect.channels;
        w.extend_from_slice(&v[src_start..src_start + row_bytes]);
    }
    w
}

/// Extract the cropped image bytes directly from packed 64-byte ring polynomials `f`.
pub fn extract_crop_from_packed(f: &[[u8; D]], rect: &CropRect) -> Vec<u8> {
    assert!(rect.is_valid(), "invalid crop rectangle");
    let n_v = rect.input_len().unwrap();
    let m_w = rect.output_len().unwrap();
    assert!(f.len() * D >= n_v, "packed witness capacity is smaller than input image");
    let mut w = Vec::with_capacity(m_w);
    let row_bytes = rect.crop_w * rect.channels;
    for dy in 0..rect.crop_h {
        let src_start = ((rect.y0 + dy) * rect.img_w + rect.x0) * rect.channels;
        for off in 0..row_bytes {
            let idx = src_start + off;
            w.push(f[idx / D][idx % D]);
        }
    }
    w
}

/// Choose valid bridge-compatible `greyhound::Params` for an image matching `rect`:
/// power-of-two `m` balanced near `sqrt(ceil(N_v / 64))` and sized so `r <= 172` at large scale,
/// paired with `greyhound::Params::honest_bounds(m, r)`.
pub fn default_params_for_image(
    rect: &CropRect,
    kappa: usize,
    kappa2: usize,
    seed_a: u64,
    seed_b: u64,
) -> greyhound::Params {
    assert!(rect.is_valid(), "invalid crop rectangle");
    let n_v = rect.input_len().unwrap();
    let n_ring = n_v.div_ceil(D);
    let m_sqrt = ((n_ring as f64).sqrt().ceil() as usize).max(1).next_power_of_two();
    let m_cap_r = n_ring.div_ceil(172).max(1).next_power_of_two();
    let m = m_sqrt.max(m_cap_r);
    let r = n_ring.div_ceil(m);
    let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(m, r);
    greyhound::Params { kappa, kappa2, m, r, seed_a, seed_b, beta_sq, linf_cap }
}

/// Pack raw image bytes `v` into `params.m * params.r` ring polynomials, zero-padding any
/// trailing slots beyond `v.len()`.
pub fn pack_image(v: &[u8], params: &greyhound::Params) -> Vec<[u8; D]> {
    pack_pixels(v, params.m, params.r)
}

/// Validated hypercube dimensions `(ell_v, ell_w)` derived from `params` and `rect`.
fn validate_geometry(params: &greyhound::Params, rect: &CropRect) -> Option<(usize, usize)> {
    if !rect.is_valid()
        || !params.m.is_power_of_two()
        || params.r == 0
        || params.kappa == 0
        || params.kappa2 == 0
        || params.linf_cap < 0
    {
        return None;
    }
    let n_v = rect.input_len()?;
    let m_w = rect.output_len()?;
    let n_cap = D.checked_mul(params.m)?.checked_mul(params.r)?;
    if n_v > n_cap {
        return None;
    }
    let ell_m = params.m.trailing_zeros() as usize;
    let ell_r = params.r.next_power_of_two().trailing_zeros() as usize;
    let ell_v = 6 + ell_m + ell_r;
    let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
    if ell_v >= usize::BITS as usize || ell_w >= usize::BITS as usize {
        return None;
    }
    Some((ell_v, ell_w))
}

/// Non-interactive proof that public cropped image `w` is the exact crop `rect` of the hidden
/// 8-bit image committed under `u`, using a single pass over `F_{q^4}`.
#[derive(Clone)]
pub struct CropProof {
    /// Single-pass degree-2 sum-check proof over `F_{q^4}` (no trusted final witness evaluations).
    pub sumcheck: SumcheckProof4,
    /// Inner Ajtai commitments `t_0, ..., t_{r-1} in R_q^kappa`.
    pub t: Vec<Vec<Rq>>,
    /// Four base-ring chunk inner-product vectors `w_evals[c][i] = <f_i, bin_c> in R_q`
    /// (`c in 0..4` for coordinates `1, u, v, u*v` of `F_{q^4}`, `i in 0..r`).
    pub w_evals: [Vec<Rq>; 4],
    /// Single shared folded integer witness `z = sum_i c_i * (f_i - 128*J)` for the batched
    /// `greyhound` opening.
    pub z: Vec<[i64; D]>,
}

/// Component-wise serialized proof size breakdown for `CropProof`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropProofSize {
    pub sumcheck_bytes: usize,
    pub t_bytes: usize,
    pub w_bytes: usize,
    pub z_bytes: usize,
    pub z_bits_per_coeff: usize,
    pub total_bytes: usize,
}

/// Detailed wall-clock prover timing split (in seconds) and peak sum-check table allocation.
#[derive(Clone, Copy, Debug)]
pub struct ProveTimings {
    pub sumcheck_s: f64,
    pub bridge_s: f64,
    pub opening_s: f64,
    pub total_s: f64,
    /// Peak sum-check working-table heap allocation in bytes across all rounds.
    pub peak_table_bytes: usize,
}

/// Detailed wall-clock verifier timing split (in seconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct VerifyTimings {
    pub hash_w_s: f64,
    pub eval_w_s: f64,
    pub selection_s: f64,
    pub opening_verify_s: f64,
    pub total_s: f64,
}

/// Compute the serialized byte-size breakdown of a `CropProof`.
///
/// - Sum-check: 32 bytes for `claim: Fq4` + 64 bytes per round polynomial (`[Fq4; 2]`).
/// - `t` and `w_evals`: 8 bytes per coefficient (`D * 8 = 512` bytes per ring element).
/// - `z`: bit-packed at `ceil(log2(2 * max|z| + 1))` bits per signed coefficient.
pub fn proof_size_breakdown(proof: &CropProof) -> CropProofSize {
    let sumcheck_bytes = Fq4::BYTE_LEN + proof.sumcheck.round_polys.len() * (2 * Fq4::BYTE_LEN);
    let t_elts: usize = proof.t.iter().map(Vec::len).sum();
    let t_bytes = t_elts * D * 8;
    let w_elts: usize = proof.w_evals.iter().map(Vec::len).sum();
    let w_bytes = w_elts * D * 8;

    let (max_abs, _) = greyhound::z_norms(&proof.z);
    let alphabet = 2u128 * (max_abs as u128) + 1;
    let z_bits_per_coeff = (128 - (alphabet - 1).leading_zeros()) as usize;
    let z_bits = proof.z.len() * D * z_bits_per_coeff;
    let z_bytes = z_bits.div_ceil(8);

    CropProofSize {
        sumcheck_bytes,
        t_bytes,
        w_bytes,
        z_bytes,
        z_bits_per_coeff,
        total_bytes: sumcheck_bytes + t_bytes + w_bytes + z_bytes,
    }
}

/// Total serialized proof size in bytes.
pub fn proof_bytes(proof: &CropProof) -> usize {
    proof_size_breakdown(proof).total_bytes
}

/// Deterministic SHAKE256 32-byte digest of every serialized field of a `CropProof`.
pub fn proof_digest(proof: &CropProof) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-crop-proof-digest-fq4-v3");
    xof.absorb(&proof.sumcheck.claim.to_bytes());
    xof.absorb(&(proof.sumcheck.round_polys.len() as u64).to_le_bytes());
    for poly in &proof.sumcheck.round_polys {
        xof.absorb(&poly[0].to_bytes());
        xof.absorb(&poly[1].to_bytes());
    }
    xof.absorb(&(proof.t.len() as u64).to_le_bytes());
    for ti in &proof.t {
        xof.absorb(&(ti.len() as u64).to_le_bytes());
        for elem in ti {
            for c in &elem.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
    }
    for comp in &proof.w_evals {
        xof.absorb(&(comp.len() as u64).to_le_bytes());
        for elem in comp {
            for c in &elem.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
    }
    xof.absorb(&(proof.z.len() as u64).to_le_bytes());
    for poly in &proof.z {
        for &coeff in poly {
            xof.absorb(&coeff.to_le_bytes());
        }
    }
    let mut out = [0u8; 32];
    xof.squeeze(&mut out);
    out
}

fn default_threads() -> usize {
    std::env::var("E2E_THREADS")
        .or_else(|_| std::env::var("GH_THREADS"))
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

#[inline]
fn is_canonical_rq(r: &Rq) -> bool {
    r.0.iter().all(|c| c.is_canonical())
}

pub(crate) fn absorb_rq(tr: &mut Transcript, r: &Rq) {
    let mut buf = [0u8; D * 8];
    for k in 0..D {
        buf[k * 8..(k + 1) * 8].copy_from_slice(&r.0[k].0.to_le_bytes());
    }
    tr.absorb_raw(&buf);
}

/// Squeeze a uniform ring element in `R_q` from `tr` while keeping `tr` in absorbing mode.
pub(crate) fn challenge_rq(tr: &mut Transcript, label: &[u8]) -> Rq {
    tr.absorb_bytes(b"rq-chal", label);
    let mut xof = tr.clone_xof();
    let mut coeffs = [F::ZERO; D];
    for c in &mut coeffs {
        *c = F::sample_uniform(&mut xof);
    }
    let r = Rq(coeffs);
    absorb_rq(tr, &r);
    r
}

/// Hash the public cropped image `w` into a 32-byte domain-separated SHAKE256 tree digest.
fn hash_w_pub(w: &[u8], threads: usize) -> [u8; 32] {
    shake256_tree_hash(W_HASH_DOMAIN, w, threads)
}

/// Initialize the single SHAKE256 transcript by absorbing every public input: parameters, seeds,
/// norm bounds, image and hypercube dimensions, extension degree, crop rectangle, precomputed
/// SHAKE256 digest of `w`, and `u`.
fn init_transcript_with_digest(
    params: &greyhound::Params,
    u: &[Rq],
    rect: &CropRect,
    w_digest: &[u8; 32],
    ell_v: usize,
    ell_w: usize,
) -> Transcript {
    let mut tr = Transcript::new(TRANSCRIPT_DOMAIN);
    tr.absorb_u64(b"kappa", params.kappa as u64);
    tr.absorb_u64(b"kappa2", params.kappa2 as u64);
    tr.absorb_u64(b"m", params.m as u64);
    tr.absorb_u64(b"r", params.r as u64);
    tr.absorb_u64(b"seed_a", params.seed_a);
    tr.absorb_u64(b"seed_b", params.seed_b);
    tr.absorb_bytes(b"beta_sq", &params.beta_sq.to_le_bytes());
    tr.absorb_bytes(b"linf_cap", &params.linf_cap.to_le_bytes());

    tr.absorb_u64(b"img_w", rect.img_w as u64);
    tr.absorb_u64(b"img_h", rect.img_h as u64);
    tr.absorb_u64(b"channels", rect.channels as u64);
    tr.absorb_u64(b"x0", rect.x0 as u64);
    tr.absorb_u64(b"y0", rect.y0 as u64);
    tr.absorb_u64(b"crop_w", rect.crop_w as u64);
    tr.absorb_u64(b"crop_h", rect.crop_h as u64);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    tr.absorb_u64(b"ext_degree", E2E_EXT_DEGREE as u64);

    tr.absorb_bytes(b"w_hash", w_digest);

    tr.absorb_u64(b"u_len", u.len() as u64);
    for elem in u {
        absorb_rq(&mut tr, elem);
    }
    tr
}

/// Evaluate `w~(tau) = sum_{k=0}^{w.len()-1} w[k] * eq(tau, k)` over `F_{q^4}` in a single
/// multithreaded streaming pass over `w`, using delayed `u128` reduction (`Fq4Acc`) over 8-bit
/// pixel inputs and `O(sqrt(w.len()))` working memory.
pub fn eval_mle_u8_par(w: &[u8], tau: &[Fq4], threads: usize) -> Fq4 {
    let ell = tau.len();
    assert!(w.len() <= (1usize << ell), "w length exceeds 2^tau.len()");
    if w.is_empty() {
        return Fq4::ZERO;
    }
    if ell == 0 {
        return Fq4::from_base(F(w[0] as u64));
    }

    let lo_bits = ell / 2;
    let block_len = 1usize << lo_bits;
    let eq_lo = eq_table_ext(&tau[..lo_bits]);
    let eq_hi = eq_table_ext(&tau[lo_bits..]);
    let num_blocks = w.len().div_ceil(block_len);

    let eval_range = |hi_lo: usize, hi_hi: usize| -> Fq4 {
        let mut total = Fq4::ZERO;
        for hi in hi_lo..hi_hi {
            let start = hi * block_len;
            let end = (start + block_len).min(w.len());
            let chunk = &w[start..end];
            // The vector dot product returns the same canonical block sum.
            #[cfg(target_arch = "aarch64")]
            let block = <Fq4 as crate::fext::ExtField>::dot_u8(&eq_lo[..chunk.len()], chunk);
            #[cfg(not(target_arch = "aarch64"))]
            let block = {
                let mut acc = Fq4Acc::ZERO;
                for (&val, &w_lo) in chunk.iter().zip(eq_lo.iter()) {
                    acc.mac_u8(w_lo, val);
                }
                acc.reduce()
            };
            total = total.add(eq_hi[hi].mul(block));
        }
        total
    };

    let workers = threads.max(1).min(num_blocks);
    if workers <= 1 || w.len() < 16_384 {
        return eval_range(0, num_blocks);
    }

    let partials = crate::pool::par_map_range(workers, num_blocks, eval_range);

    let mut total = Fq4::ZERO;
    for part in partials {
        total = total.add(part);
    }
    total
}

/// Evaluate `w~(tau)` over `F_{q^4}` on a single thread using delayed `u128` reduction.
pub fn eval_mle_u8_fast(w: &[u8], tau: &[Fq4]) -> Fq4 {
    eval_mle_u8_par(w, tau, 1)
}

/// Evaluate `eq(pt, idx)` directly over `F_{q^4}` in `O(pt.len())` multiplications for one index.
#[inline]
fn eq_point_single_fq4(pt: &[Fq4], idx: usize) -> Fq4 {
    let mut acc = Fq4::ONE;
    for (b, &rb) in pt.iter().enumerate() {
        let factor = if ((idx >> b) & 1) == 1 { rb } else { Fq4::ONE.sub(rb) };
        acc = acc.mul(factor);
    }
    acc
}

/// Evaluate the crop selection bilinear form
/// `T~(tau, rho) = sum_{k=0}^{m_w - 1} eq(tau, k) * eq(rho, pi(k))` over `F_{q^4}`
/// in a multithreaded pass over crop rows.
///
/// Exploits the 1-entry-per-row crop structure and factors both `eq_tau_hi[hi_k]` and
/// `eq_rho_hi[hi_j]` out of every contiguous segment where both high indices stay constant,
/// reducing per-pixel work from 3 `Fq4` multiplications to 1 `Fq4` multiplication. Automatically
/// falls back to direct `O(m_w * ell_v)` evaluation when `m_w << sqrt(2^{ell_v})`.
pub fn eval_crop_transpose_bilinear_par(
    rect: &CropRect,
    tau: &[Fq4],
    rho: &[Fq4],
    threads: usize,
) -> Fq4 {
    assert!(rect.is_valid(), "invalid crop rectangle");
    let m_w = rect.output_len().unwrap();
    let ell_w = tau.len();
    let ell_v = rho.len();
    assert!(m_w <= (1usize << ell_w));
    assert!(rect.input_len().unwrap() <= (1usize << ell_v));

    let lo_w = ell_w / 2;
    let block_w = 1usize << lo_w;
    let mask_w = block_w - 1;
    let eq_tau_lo = eq_table_ext(&tau[..lo_w]);
    let eq_tau_hi = eq_table_ext(&tau[lo_w..]);

    let lo_v = ell_v / 2;
    let hi_v = ell_v - lo_v;
    let block_v = 1usize << lo_v;
    let mask_v = block_v - 1;
    let split_table_cost = block_v + (1usize << hi_v);
    let direct_cost = m_w.saturating_mul(ell_v.max(1));
    let row_bytes = rect.crop_w * rect.channels;

    if direct_cost < split_table_cost {
        let mut total = Fq4::ZERO;
        let mut k = 0usize;
        for dy in 0..rect.crop_h {
            let j_base = ((rect.y0 + dy) * rect.img_w + rect.x0) * rect.channels;
            for off in 0..row_bytes {
                let eq_t = eq_tau_hi[k >> lo_w].mul(eq_tau_lo[k & mask_w]);
                let eq_r = eq_point_single_fq4(rho, j_base + off);
                total = total.add(eq_t.mul(eq_r));
                k += 1;
            }
        }
        return total;
    }

    let eq_rho_lo = eq_table_ext(&rho[..lo_v]);
    let eq_rho_hi = eq_table_ext(&rho[lo_v..]);

    let eval_rows = |dy_lo: usize, dy_hi: usize| -> Fq4 {
        let mut total = Fq4::ZERO;
        for dy in dy_lo..dy_hi {
            let k_row = dy * row_bytes;
            let j_row = ((rect.y0 + dy) * rect.img_w + rect.x0) * rect.channels;
            let mut off = 0usize;
            while off < row_bytes {
                let k = k_row + off;
                let j = j_row + off;
                let hi_k = k >> lo_w;
                let lo_k = k & mask_w;
                let hi_j = j >> lo_v;
                let lo_j = j & mask_v;
                let seg = (row_bytes - off).min(block_w - lo_k).min(block_v - lo_j);
                let t_slice = &eq_tau_lo[lo_k..lo_k + seg];
                let r_slice = &eq_rho_lo[lo_j..lo_j + seg];
                let mut seg_sum = Fq4::ZERO;
                for (&et, &er) in t_slice.iter().zip(r_slice.iter()) {
                    seg_sum = seg_sum.add(et.mul(er));
                }
                let h = eq_tau_hi[hi_k].mul(eq_rho_hi[hi_j]);
                total = total.add(h.mul(seg_sum));
                off += seg;
            }
        }
        total
    };

    let workers = threads.max(1).min(rect.crop_h);
    if workers <= 1 || m_w < 8_192 {
        return eval_rows(0, rect.crop_h);
    }

    let partials = crate::pool::par_map_range(workers, rect.crop_h, eval_rows);

    let mut total = Fq4::ZERO;
    for part in partials {
        total = total.add(part);
    }
    total
}

/// Evaluate the crop selection bilinear form `T~(tau, rho)` over `F_{q^4}` on one thread.
pub fn eval_crop_transpose_bilinear(rect: &CropRect, tau: &[Fq4], rho: &[Fq4]) -> Fq4 {
    eval_crop_transpose_bilinear_par(rect, tau, rho, 1)
}

/// Multithreaded equivalent of `bridge::build_ring_eval_vectors_fq4`, parallelized across `m`.
pub(crate) fn build_ring_eval_vectors_fq4_par(
    rho: &[Fq4],
    m: usize,
    r: usize,
    threads: usize,
) -> (Vec<Fq4>, [Vec<Rq>; 4]) {
    assert!(m.is_power_of_two());
    let ell_m = m.trailing_zeros() as usize;
    let coeff_in = 6 + ell_m;
    assert!(rho.len() >= coeff_in);
    let e_coeff_vec = eq_table_ext(&rho[0..6]);
    let mut e_coeff = [Fq4::ZERO; D];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g = conjugate_fq4(&e_coeff);

    let e_in = eq_table_ext(&rho[6..coeff_in]);
    let bout = eq_table_ext(&rho[coeff_in..])[0..r].to_vec();

    let mut bins = [
        vec![Rq::zero(); m],
        vec![Rq::zero(); m],
        vec![Rq::zero(); m],
        vec![Rq::zero(); m],
    ];
    let workers = threads.max(1).min((m / 64).max(1));
    if workers <= 1 {
        for (j, &ej) in e_in.iter().enumerate() {
            let mut p = [[F::ZERO; D]; 4];
            for k in 0..D {
                let coeffs = ej.mul(g[k]).to_base_coeffs();
                p[0][k] = coeffs[0];
                p[1][k] = coeffs[1];
                p[2][k] = coeffs[2];
                p[3][k] = coeffs[3];
            }
            for c in 0..4 {
                bins[c][j] = Rq(p[c]);
            }
        }
    } else {
        let chunk = m.div_ceil(workers);
        let mut worker_dsts: Vec<Vec<&mut [Rq]>> =
            (0..workers).map(|_| Vec::with_capacity(4)).collect();
        let mut active_w = 0usize;
        for b_vec in &mut bins {
            for (tid, sl) in b_vec.chunks_mut(chunk).enumerate() {
                worker_dsts[tid].push(sl);
                active_w = active_w.max(tid + 1);
            }
        }
        worker_dsts.truncate(active_w);
        let e_in_ref = &e_in;
        let g_ref = &g;
        crate::pool::par_for_each(workers, worker_dsts, |tid, mut dsts| {
            let lo = tid * chunk;
            let len = dsts[0].len();
            for off in 0..len {
                let ej = e_in_ref[lo + off];
                let mut p = [[F::ZERO; D]; 4];
                for k in 0..D {
                    let coeffs = ej.mul(g_ref[k]).to_base_coeffs();
                    p[0][k] = coeffs[0];
                    p[1][k] = coeffs[1];
                    p[2][k] = coeffs[2];
                    p[3][k] = coeffs[3];
                }
                for c in 0..4 {
                    dsts[c][off] = Rq(p[c]);
                }
            }
        });
    }
    (bout, bins)
}

/// Build the prover's sparse transpose table `q_T` of length `2^{ell_v}` for crop `rect` and
/// output point `tau`: `q_T[pi(k)] = eq(tau, k)` for `k in 0..m_w`, and `0` elsewhere.
#[cfg(test)]
fn build_crop_transpose_table_fq4(rect: &CropRect, tau: &[Fq4], ell_v: usize) -> Vec<Fq4> {
    let lo_w = tau.len() / 2;
    let eq_tau_lo = eq_table_ext(&tau[..lo_w]);
    let eq_tau_hi = eq_table_ext(&tau[lo_w..]);
    let mask_w = (1usize << lo_w) - 1;

    let mut q_t = vec![Fq4::ZERO; 1usize << ell_v];
    let row_bytes = rect.crop_w * rect.channels;
    let mut k = 0usize;
    for dy in 0..rect.crop_h {
        let j_base = ((rect.y0 + dy) * rect.img_w + rect.x0) * rect.channels;
        for off in 0..row_bytes {
            q_t[j_base + off] = eq_tau_hi[k >> lo_w].mul(eq_tau_lo[k & mask_w]);
            k += 1;
        }
    }
    q_t
}

/// Compute chunk inner products `w[c][i] = <f_i, bins[c]>` for all four base-ring components
/// `c in 0..4` and all chunks `i in 0..r` in a single parallel pass over `f`.
pub(crate) fn compute_four_chunk_inner_products_par(
    f: &[[u8; D]],
    m: usize,
    r: usize,
    bins: &[Vec<Rq>; 4],
    threads: usize,
) -> [Vec<Rq>; 4] {
    let mut ws = [
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
    ];
    if r == 0 {
        return ws;
    }
    let workers = threads.max(1).min(r);
    let chunk_r = r.div_ceil(workers);
    let mut worker_dsts: Vec<Vec<&mut [Rq]>> =
        (0..workers).map(|_| Vec::with_capacity(4)).collect();
    let mut active_w = 0usize;
    for w_vec in &mut ws {
        for (tid, sl) in w_vec.chunks_mut(chunk_r).enumerate() {
            worker_dsts[tid].push(sl);
            active_w = active_w.max(tid + 1);
        }
    }
    worker_dsts.truncate(active_w);

    crate::pool::par_for_each(workers, worker_dsts, |tid, mut dsts| {
        let lo = tid * chunk_r;
        let len = dsts[0].len();
        let mut block = [0u64; D];
        for off in 0..len {
            let i = lo + off;
            let f_i = &f[i * m..(i + 1) * m];
            let mut accs = [[F::ZERO; D]; 4];
            for (j, elem) in f_i.iter().enumerate() {
                for k in 0..D {
                    block[k] = elem[k] as u64;
                }
                for c in 0..4 {
                    bins[c][j].mac_small(&block, &mut accs[c]);
                }
            }
            for c in 0..4 {
                dsts[c][off] = Rq(accs[c]);
            }
        }
    });
    ws
}

/// Whether [`stage1_bridge_w_evals_par`] uses the direct `F_{q^4}` evaluation
/// ([`compute_four_chunk_inner_products_direct_par`]) instead of materializing the bridge vectors
/// and running schoolbook ring products. Enabled on AArch64 and x86-64.
pub(crate) fn bridge_direct_enabled() -> bool {
    cfg!(any(target_arch = "aarch64", target_arch = "x86_64"))
}

/// Stage-1 bridge for a packed `u8` witness: returns `(bout, w)` with `bout` the outer `eq`
/// table of length `r` and `w[c][i] = <f_i, bins[c]>` exactly as
/// `compute_four_chunk_inner_products_par(f, m, r, &build_ring_eval_vectors_fq4_par(rho, ..).1, ..)`.
pub(crate) fn stage1_bridge_w_evals_par(
    rho: &[Fq4],
    f: &[[u8; D]],
    m: usize,
    r: usize,
    threads: usize,
) -> (Vec<Fq4>, [Vec<Rq>; 4]) {
    if bridge_direct_enabled() {
        let ell_m = m.trailing_zeros() as usize;
        let bout = eq_table_ext(&rho[6 + ell_m..])[0..r].to_vec();
        (bout, compute_four_chunk_inner_products_direct_par(rho, f, m, r, threads))
    } else {
        let (bout, bins) = build_ring_eval_vectors_fq4_par(rho, m, r, threads);
        let w = compute_four_chunk_inner_products_par(f, m, r, &bins, threads);
        (bout, w)
    }
}

/// Direct evaluation of the four-component chunk inner products of
/// [`compute_four_chunk_inner_products_par`] without materializing the bridge vectors.
///
/// The bridge vectors factor as `bins[c][j] = comp_c(e_in[j] * g(X))` with `e_in` the inner
/// `eq` table and `g = sigma_{-1}(e_coeff)` (see [`build_ring_eval_vectors_fq4_par`]). Since
/// `comp_c` is `F_q`-linear and `F_{q^4}` is commutative,
/// `<f_i, bins[c]> = comp_c(g(X) * h_i(X))` in `F_{q^4}[X] / (X^64 + 1)` with
/// `h_i(X) = sum_j e_in[j] * f_{i,j}(X)`. Computing `h_i` costs `64 * m` byte-by-`F_{q^4}`
/// products per chunk (instead of `4 * m` full negacyclic products), followed by one negacyclic
/// `F_{q^4}` product per chunk. All arithmetic is exact modulo `q`, so the result is identical.
pub(crate) fn compute_four_chunk_inner_products_direct_par(
    rho: &[Fq4],
    f: &[[u8; D]],
    m: usize,
    r: usize,
    threads: usize,
) -> [Vec<Rq>; 4] {
    assert!(f.len() >= m * r, "packed witness shorter than m * r");
    direct_bridge_core(rho, m, r, threads, |i, e_in, e32| {
        bridge_chunk_h(&f[i * m..(i + 1) * m], e_in, e32)
    })
}

/// Whether [`compute_four_chunk_inner_products_col_masks_direct_par`] accumulates directly from
/// packed `u64` column masks via constant-time masked additions instead of unpacking to `[u8; D]`.
/// Enabled on AArch64 and x86-64.
fn bridge_col_masks_direct_enabled() -> bool {
    cfg!(any(target_arch = "aarch64", target_arch = "x86_64"))
}

/// Direct evaluation of [`compute_four_chunk_inner_products_col_masks_par`] (binary chunks given
/// as column-major masks `col_masks[j * r + i]`), with the same factorization as
/// [`compute_four_chunk_inner_products_direct_par`].
///
/// On AArch64 and x86-64, reads `col_masks` directly in contiguous cache-line tiles and
/// accumulates `h_i` via constant-time masked additions (`_mm512_mask_add_epi64` on AVX-512F,
/// masked `vpaddq` on AVX2, NEON masked additions on AArch64, branchless scalar fallback) with
/// zero branches or memory-address dependencies on the secret witness bits.
pub(crate) fn compute_four_chunk_inner_products_col_masks_direct_par(
    rho: &[Fq4],
    col_masks: &[u64],
    m: usize,
    r: usize,
    threads: usize,
) -> [Vec<Rq>; 4] {
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    if bridge_col_masks_direct_enabled() && m <= BRIDGE_COL_MASKS_U64_MAX_COLS {
        return compute_four_chunk_inner_products_col_masks_native_par(
            rho, col_masks, m, r, threads,
        );
    }
    thread_local! {
        static BYTES: std::cell::RefCell<Vec<[u8; D]>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    direct_bridge_core(rho, m, r, threads, |i, e_in, e_halves| {
        BYTES.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.resize(m, [0u8; D]);
            for (j, dst) in buf.iter_mut().enumerate() {
                let mask = col_masks[j * r + i];
                for (t, byte) in dst.iter_mut().enumerate() {
                    *byte = ((mask >> t) & 1) as u8;
                }
            }
            bridge_chunk_h(&buf, e_in, e_halves)
        })
    })
}

/// Column bound for direct binary column-mask accumulation in `u64`: each term is a 32-bit limb
/// multiplied by a bit in `{0, 1}` (`< 2^32`), so up to `2^31` columns cannot overflow `u64`.
const BRIDGE_COL_MASKS_U64_MAX_COLS: usize = 1 << 31;

/// Pre-split 32-bit halves `[c0 lo, c0 hi, c1 lo, c1 hi, c2 lo, c2 hi, c3 lo, c3 hi]` of an
/// `F_{q^4}` element. Stored as `u32` on AArch64 (for `vld1q_u32` + `vmlal_laneq_u32`) and as
/// zero-extended `u64` on other targets (for direct 64-bit broadcasts in AVX-512 IFMA, AVX-512F,
/// and AVX2 kernels).
#[cfg(target_arch = "aarch64")]
type BridgeHalves = [u32; 8];
#[cfg(not(target_arch = "aarch64"))]
type BridgeHalves = [u64; 8];

/// Compute `(g, e_in, e_halves)` for the rank-1 direct bridge factorization.
fn prepare_direct_bridge_tables(rho: &[Fq4], m: usize) -> ([Fq4; D], Vec<Fq4>, Vec<BridgeHalves>) {
    assert!(m.is_power_of_two());
    let ell_m = m.trailing_zeros() as usize;
    assert!(rho.len() >= 6 + ell_m);
    let e_coeff_vec = eq_table_ext(&rho[0..6]);
    let mut e_coeff = [Fq4::ZERO; D];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g = conjugate_fq4(&e_coeff);
    let e_in = eq_table_ext(&rho[6..6 + ell_m]);
    let e_halves: Vec<BridgeHalves> = e_in
        .iter()
        .map(|e| {
            let c = e.to_base_coeffs();
            #[cfg(target_arch = "aarch64")]
            {
                let mut out = [0u32; 8];
                for k in 0..4 {
                    out[2 * k] = c[k].0 as u32;
                    out[2 * k + 1] = (c[k].0 >> 32) as u32;
                }
                out
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut out = [0u64; 8];
                for k in 0..4 {
                    out[2 * k] = (c[k].0 as u32) as u64;
                    out[2 * k + 1] = c[k].0 >> 32;
                }
                out
            }
        })
        .collect();
    (g, e_in, e_halves)
}

/// Compute `comp_c(g * h)` in `F_{q^4}[X] / (X^64 + 1)`.
#[cfg(test)]
#[inline]
fn convolve_bridge_g_h(g: &[Fq4; D], h: &[Fq4; D]) -> [[F; D]; 4] {
    let mut out = [[F::ZERO; D]; 4];
    for k in 0..D {
        let mut acc = Fq4::ZERO;
        for a in 0..=k {
            acc = acc.add(g[a].mul(h[k - a]));
        }
        for a in k + 1..D {
            acc = acc.sub(g[a].mul(h[k + D - a]));
        }
        let c = acc.to_base_coeffs();
        for comp in 0..4 {
            out[comp][k] = c[comp];
        }
    }
    out
}

/// Transform `[Fq4; D]` into its four base-ring components in 4-layer incomplete NTT form.
#[inline]
fn fq4_poly_to_ntt(p: &[Fq4; D]) -> [crate::mac16::RqNtt; 4] {
    let mut comps = [[F::ZERO; D]; 4];
    for (k, v) in p.iter().enumerate() {
        let c = v.to_base_coeffs();
        comps[0][k] = c[0];
        comps[1][k] = c[1];
        comps[2][k] = c[2];
        comps[3][k] = c[3];
    }
    [
        crate::mac16::RqNtt::forward(&Rq(comps[0])),
        crate::mac16::RqNtt::forward(&Rq(comps[1])),
        crate::mac16::RqNtt::forward(&Rq(comps[2])),
        crate::mac16::RqNtt::forward(&Rq(comps[3])),
    ]
}

#[inline]
fn ntt_add(a: &crate::mac16::RqNtt, b: &crate::mac16::RqNtt) -> crate::mac16::RqNtt {
    let mut out = [F::ZERO; D];
    for k in 0..D {
        out[k] = a.0[k].add(b.0[k]);
    }
    crate::mac16::RqNtt(out)
}

#[inline]
fn ntt_sub(a: &crate::mac16::RqNtt, b: &crate::mac16::RqNtt) -> crate::mac16::RqNtt {
    let mut out = [F::ZERO; D];
    for k in 0..D {
        out[k] = a.0[k].sub(b.0[k]);
    }
    crate::mac16::RqNtt(out)
}

#[inline]
fn ntt_mul_eta(a: &crate::mac16::RqNtt) -> crate::mac16::RqNtt {
    let mut out = [F::ZERO; D];
    for k in 0..D {
        let two = a.0[k].add(a.0[k]);
        out[k] = two.add(a.0[k]);
    }
    crate::mac16::RqNtt(out)
}

#[inline]
fn fq2_ntt_mul(
    a: (&crate::mac16::RqNtt, &crate::mac16::RqNtt),
    b: (&crate::mac16::RqNtt, &crate::mac16::RqNtt),
) -> (crate::mac16::RqNtt, crate::mac16::RqNtt) {
    let m0 = a.0.mul(b.0);
    let m1 = a.1.mul(b.1);
    let m2 = ntt_add(a.0, a.1).mul(&ntt_add(b.0, b.1));
    let c0 = ntt_add(&m0, &ntt_mul_eta(&m1));
    let c1 = ntt_sub(&ntt_sub(&m2, &m0), &m1);
    (c0, c1)
}

/// Exact `comp_c(g * h)` in `F_{q^4}[X] / (X^64 + 1)` via 4-layer incomplete negacyclic NTT
/// (`g_ntt` pre-transformed once per bridge call, Karatsuba over `R_q[u, v] / (u^2 - 3, v^2 - u)`).
#[inline]
fn convolve_bridge_g_h_ntt(g_ntt: &[crate::mac16::RqNtt; 4], h: &[Fq4; D]) -> [[F; D]; 4] {
    let h_ntt = fq4_poly_to_ntt(h);
    let n0 = fq2_ntt_mul((&g_ntt[0], &g_ntt[1]), (&h_ntt[0], &h_ntt[1]));
    let n1 = fq2_ntt_mul((&g_ntt[2], &g_ntt[3]), (&h_ntt[2], &h_ntt[3]));
    let p01 = (ntt_add(&g_ntt[0], &g_ntt[2]), ntt_add(&g_ntt[1], &g_ntt[3]));
    let q01 = (ntt_add(&h_ntt[0], &h_ntt[2]), ntt_add(&h_ntt[1], &h_ntt[3]));
    let n2 = fq2_ntt_mul((&p01.0, &p01.1), (&q01.0, &q01.1));
    // u * (n1.0 + n1.1 * u) = 3 * n1.1 + n1.0 * u.
    let c0 = ntt_add(&n0.0, &ntt_mul_eta(&n1.1));
    let c1 = ntt_add(&n0.1, &n1.0);
    let c2 = ntt_sub(&ntt_sub(&n2.0, &n0.0), &n1.0);
    let c3 = ntt_sub(&ntt_sub(&n2.1, &n0.1), &n1.1);
    [c0.inverse().0, c1.inverse().0, c2.inverse().0, c3.inverse().0]
}

/// Six 6-bit limb subset-sum lookup tables (`8` halves x `6` limbs x `16` subset sums) for a
/// 4-column group of `e_halves` (`4 * 63 = 252 <= 255`).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
type ColMasksGroupLut = [[[u8; 16]; 6]; 8];

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn build_col_masks_tile_lut(
    e_halves: &[BridgeHalves],
    lut: &mut [ColMasksGroupLut],
) -> usize {
    let jlen = e_halves.len();
    let n_groups = jlen.div_ceil(4);
    assert!(lut.len() >= n_groups);
    for (g, slot) in lut.iter_mut().enumerate().take(n_groups) {
        let base = 4 * g;
        let ea = if base < jlen { e_halves[base] } else { [0; 8] };
        let eb = if base + 1 < jlen { e_halves[base + 1] } else { [0; 8] };
        let ec = if base + 2 < jlen { e_halves[base + 2] } else { [0; 8] };
        let ed = if base + 3 < jlen { e_halves[base + 3] } else { [0; 8] };
        for h in 0..8 {
            for l in 0..6 {
                let sh = 6 * l;
                let a = ((ea[h] >> sh) & 0x3F) as u8;
                let b = ((eb[h] >> sh) & 0x3F) as u8;
                let c = ((ec[h] >> sh) & 0x3F) as u8;
                let d = ((ed[h] >> sh) & 0x3F) as u8;
                let ab = a + b;
                let cd = c + d;
                slot[h][l] = [
                    0,
                    a,
                    b,
                    ab,
                    c,
                    c + a,
                    c + b,
                    c + ab,
                    d,
                    d + a,
                    d + b,
                    d + ab,
                    cd,
                    cd + a,
                    cd + b,
                    cd + ab,
                ];
            }
        }
    }
    n_groups
}

/// Constant-time NEON kernel for direct binary column-mask accumulation:
/// evaluates 4 columns at a time across all 64 bit positions via in-register `vqtbl1q_u8` over
/// 6-bit limb tables (`<= 32` groups per tile, `32 * 252 = 8_064 <= u16::MAX`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn bridge_col_masks_tile_neon(
    masks: &[u64],
    lut: &[ColMasksGroupLut],
    acc: &mut [[u64; D]; 8],
) {
    use core::arch::aarch64::*;

    const REP0: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const REP1: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    const REP2: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
    const REP3: [u8; 16] = [6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7];
    const BMASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    let jlen = masks.len();
    let n_groups = lut.len();
    assert_eq!(n_groups, jlen.div_ceil(4));
    assert!(n_groups <= 32);
    if n_groups == 0 {
        return;
    }

    let rep0 = vld1q_u8(REP0.as_ptr());
    let rep1 = vld1q_u8(REP1.as_ptr());
    let rep2 = vld1q_u8(REP2.as_ptr());
    let rep3 = vld1q_u8(REP3.as_ptr());
    let bmask = vld1q_u8(BMASK.as_ptr());
    let bit0 = vdupq_n_u8(1);
    let bit1 = vdupq_n_u8(2);
    let bit2 = vdupq_n_u8(4);
    let bit3 = vdupq_n_u8(8);

    let mut idxs = [[0u8; D]; 32];
    for g in 0..n_groups {
        let base = 4 * g;
        let m0 = masks[base];
        let m1 = if base + 1 < jlen { masks[base + 1] } else { 0 };
        let m2 = if base + 2 < jlen { masks[base + 2] } else { 0 };
        let m3 = if base + 3 < jlen { masks[base + 3] } else { 0 };
        let v0 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(m0), vcreate_u64(0)));
        let v1 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(m1), vcreate_u64(0)));
        let v2 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(m2), vcreate_u64(0)));
        let v3 = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(m3), vcreate_u64(0)));

        macro_rules! build_q {
            ($rep:expr, $off:expr) => {{
                let x0 = vandq_u8(vtstq_u8(vqtbl1q_u8(v0, $rep), bmask), bit0);
                let x1 = vandq_u8(vtstq_u8(vqtbl1q_u8(v1, $rep), bmask), bit1);
                let x2 = vandq_u8(vtstq_u8(vqtbl1q_u8(v2, $rep), bmask), bit2);
                let x3 = vandq_u8(vtstq_u8(vqtbl1q_u8(v3, $rep), bmask), bit3);
                let q = vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3));
                vst1q_u8(idxs[g].as_mut_ptr().add($off), q);
            }};
        }
        build_q!(rep0, 0);
        build_q!(rep1, 16);
        build_q!(rep2, 32);
        build_q!(rep3, 48);
    }

    let z16 = vdupq_n_u16(0);
    let mut tmp16 = [0u16; D];
    for h in 0..8 {
        for l in 0..6 {
            let mut s0 = z16;
            let mut s1 = z16;
            let mut s2 = z16;
            let mut s3 = z16;
            let mut s4 = z16;
            let mut s5 = z16;
            let mut s6 = z16;
            let mut s7 = z16;
            for g in 0..n_groups {
                let tab = vld1q_u8(lut[g][h][l].as_ptr());
                let ip = idxs[g].as_ptr();
                let u0 = vqtbl1q_u8(tab, vld1q_u8(ip));
                let u1 = vqtbl1q_u8(tab, vld1q_u8(ip.add(16)));
                let u2 = vqtbl1q_u8(tab, vld1q_u8(ip.add(32)));
                let u3 = vqtbl1q_u8(tab, vld1q_u8(ip.add(48)));
                s0 = vaddw_u8(s0, vget_low_u8(u0));
                s1 = vaddw_high_u8(s1, u0);
                s2 = vaddw_u8(s2, vget_low_u8(u1));
                s3 = vaddw_high_u8(s3, u1);
                s4 = vaddw_u8(s4, vget_low_u8(u2));
                s5 = vaddw_high_u8(s5, u2);
                s6 = vaddw_u8(s6, vget_low_u8(u3));
                s7 = vaddw_high_u8(s7, u3);
            }
            let tp = tmp16.as_mut_ptr();
            vst1q_u16(tp, s0);
            vst1q_u16(tp.add(8), s1);
            vst1q_u16(tp.add(16), s2);
            vst1q_u16(tp.add(24), s3);
            vst1q_u16(tp.add(32), s4);
            vst1q_u16(tp.add(40), s5);
            vst1q_u16(tp.add(48), s6);
            vst1q_u16(tp.add(56), s7);
            let sh = 6 * l;
            for t in 0..D {
                acc[h][t] += (tmp16[t] as u64) << sh;
            }
        }
    }
}

/// Native direct rank-1 bridge over column-major `u64` masks (`col_masks[j * r + i]`).
///
/// Workers own contiguous chunk ranges `i_lo..i_hi` processed in sub-blocks of `IB = 8` chunks
/// (64 contiguous bytes = 1 cache line per column `j`) and column tiles of `JB = 128`, keeping
/// both `tile_masks` and the pre-split `e` tables L1D-resident. All inner accumulation is
/// constant-time.
fn compute_four_chunk_inner_products_col_masks_native_par(
    rho: &[Fq4],
    col_masks: &[u64],
    m: usize,
    r: usize,
    threads: usize,
) -> [Vec<Rq>; 4] {
    let (g, _e_in, e_halves) = prepare_direct_bridge_tables(rho, m);
    let g_ntt = fq4_poly_to_ntt(&g);
    let mut ws = [
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
    ];
    if r == 0 {
        return ws;
    }

    const IB: usize = 8;
    const JB: usize = 128;

    let workers = threads.max(1).min(r);
    let chunk_r = r.div_ceil(workers);
    let mut worker_dsts: Vec<Vec<&mut [Rq]>> =
        (0..workers).map(|_| Vec::with_capacity(4)).collect();
    let mut active_w = 0usize;
    for w_vec in &mut ws {
        for (tid, sl) in w_vec.chunks_mut(chunk_r).enumerate() {
            worker_dsts[tid].push(sl);
            active_w = active_w.max(tid + 1);
        }
    }
    worker_dsts.truncate(active_w);

    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_avx512bw = crate::simd::avx512bw_allowed();
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_avx512 = !use_avx512bw && crate::simd::avx512_allowed();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::avx2_allowed();

    // Precompute the 6-bit limb Four-Russians LUTs once for all chunks when `m` is moderate
    // (<= 4096 columns -> <= 768 KiB shared read-only across workers).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let prebuilt_luts: Option<Vec<ColMasksGroupLut>> = {
        #[cfg(target_arch = "aarch64")]
        let want_lut = true;
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let want_lut = use_avx512bw || (!use_avx512 && use_avx2);
        #[cfg(all(
            target_arch = "x86_64",
            any(
                feature = "no-avx512",
                all(target_feature = "avx2", not(target_feature = "avx512f"))
            )
        ))]
        let want_lut = use_avx2;
        if want_lut && m <= 4096 {
            let mut luts = vec![[[[0u8; 16]; 6]; 8]; m.div_ceil(4)];
            let mut j0 = 0usize;
            while j0 < m {
                let jlen = (m - j0).min(JB);
                let g0 = j0 / 4;
                let ng = jlen.div_ceil(4);
                build_col_masks_tile_lut(&e_halves[j0..j0 + jlen], &mut luts[g0..g0 + ng]);
                j0 += jlen;
            }
            Some(luts)
        } else {
            None
        }
    };

    crate::pool::par_for_each(workers, worker_dsts, |tid, mut dsts| {
        let i_base = tid * chunk_r;
        let total_len = dsts[0].len();
        let mut tile_masks = [[0u64; JB]; IB];
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let mut tile_lut: [ColMasksGroupLut; JB / 4] = [[[[0u8; 16]; 6]; 8]; JB / 4];
        let mut sub_off = 0usize;
        while sub_off < total_len {
            let sub_len = (total_len - sub_off).min(IB);
            let sub_lo = i_base + sub_off;
            let sub_hi = sub_lo + sub_len;
            let mut accs = [[[0u64; D]; 8]; IB];

            let mut j0 = 0usize;
            while j0 < m {
                let jlen = (m - j0).min(JB);
                for jj in 0..jlen {
                    let row = &col_masks[(j0 + jj) * r + sub_lo..(j0 + jj) * r + sub_hi];
                    for off in 0..sub_len {
                        tile_masks[off][jj] = row[off];
                    }
                }
                let e_tile = &e_halves[j0..j0 + jlen];
                #[cfg(target_arch = "aarch64")]
                {
                    let g0 = j0 / 4;
                    let ng = jlen.div_ceil(4);
                    let lut_slice: &[ColMasksGroupLut] = match prebuilt_luts.as_deref() {
                        Some(all) => &all[g0..g0 + ng],
                        None => {
                            build_col_masks_tile_lut(e_tile, &mut tile_lut[..ng]);
                            &tile_lut[..ng]
                        }
                    };
                    for off in 0..sub_len {
                        let m_tile = &tile_masks[off][..jlen];
                        // SAFETY: NEON is mandatory on AArch64 and slice bounds are checked inside.
                        unsafe {
                            bridge_col_masks_tile_neon(m_tile, lut_slice, &mut accs[off]);
                        }
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    #[cfg(target_arch = "x86_64")]
                    let lut_slice_opt: Option<&[ColMasksGroupLut]> = {
                        #[cfg(all(
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        let need_lut = use_avx512bw || (!use_avx512 && use_avx2);
                        #[cfg(any(
                            feature = "no-avx512",
                            all(target_feature = "avx2", not(target_feature = "avx512f"))
                        ))]
                        let need_lut = use_avx2;
                        if need_lut {
                            let g0 = j0 / 4;
                            let ng = jlen.div_ceil(4);
                            Some(match prebuilt_luts.as_deref() {
                                Some(all) => &all[g0..g0 + ng],
                                None => {
                                    build_col_masks_tile_lut(e_tile, &mut tile_lut[..ng]);
                                    &tile_lut[..ng]
                                }
                            })
                        } else {
                            None
                        }
                    };
                    for off in 0..sub_len {
                        let m_tile = &tile_masks[off][..jlen];
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_avx512bw {
                            // SAFETY: `avx512bw_allowed()` verified AVX-512F + AVX-512BW.
                            unsafe {
                                bridge_col_masks_tile_avx512bw(
                                    m_tile,
                                    lut_slice_opt.unwrap(),
                                    &mut accs[off],
                                );
                            }
                            continue;
                        }
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_avx512 {
                            // SAFETY: `avx512_allowed()` verified AVX-512F and tier policy.
                            unsafe { bridge_col_masks_tile_avx512(m_tile, e_tile, &mut accs[off]) };
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            // SAFETY: `avx2_allowed()` verified AVX2 support.
                            unsafe {
                                bridge_col_masks_tile_avx2(
                                    m_tile,
                                    lut_slice_opt.unwrap(),
                                    &mut accs[off],
                                );
                            }
                            continue;
                        }
                        bridge_col_masks_tile_scalar(m_tile, e_tile, &mut accs[off]);
                    }
                }
                j0 += jlen;
            }

            for off in 0..sub_len {
                let h = reduce_bridge_acc(&accs[off]);
                let out = convolve_bridge_g_h_ntt(&g_ntt, &h);
                for c in 0..4 {
                    dsts[c][sub_off + off] = Rq(out[c]);
                }
            }
            sub_off += sub_len;
        }
    });
    ws
}

/// Constant-time AVX-512F kernel for direct binary column-mask accumulation:
/// `acc[h][t] += sum_j e64[j][h] * ((masks[j] >> t) & 1)` using native `__mmask8` opmasks in
/// `_mm512_mask_add_epi64`. Processes the 64 bit positions as `24 + 24 + 16` lanes (24 ZMM
/// accumulators live in the first two tiles, 16 in the third) to amortize `vpbroadcastq` 3:1
/// without register spills.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn bridge_col_masks_tile_avx512(
    masks: &[u64],
    e64: &[[u64; 8]],
    acc: &mut [[u64; D]; 8],
) {
    use core::arch::x86_64::{
        __mmask8, _mm512_loadu_si512, _mm512_mask_add_epi64, _mm512_set1_epi64,
        _mm512_storeu_si512,
    };
    let n = masks.len();
    assert!(e64.len() >= n);
    let mp = masks.as_ptr();
    let ep = e64.as_ptr() as *const u64;
    let ap = acc.as_mut_ptr() as *mut u64;

    macro_rules! tile24 {
        ($t0:expr) => {{
            macro_rules! ld3 {
                ($h:expr) => {
                    (
                        _mm512_loadu_si512(ap.add($h * D + $t0) as *const _),
                        _mm512_loadu_si512(ap.add($h * D + $t0 + 8) as *const _),
                        _mm512_loadu_si512(ap.add($h * D + $t0 + 16) as *const _),
                    )
                };
            }
            let (mut a0_0, mut a0_1, mut a0_2) = ld3!(0);
            let (mut a1_0, mut a1_1, mut a1_2) = ld3!(1);
            let (mut a2_0, mut a2_1, mut a2_2) = ld3!(2);
            let (mut a3_0, mut a3_1, mut a3_2) = ld3!(3);
            let (mut a4_0, mut a4_1, mut a4_2) = ld3!(4);
            let (mut a5_0, mut a5_1, mut a5_2) = ld3!(5);
            let (mut a6_0, mut a6_1, mut a6_2) = ld3!(6);
            let (mut a7_0, mut a7_1, mut a7_2) = ld3!(7);
            for j in 0..n {
                let mask = *mp.add(j);
                let k0 = (mask >> $t0) as __mmask8;
                let k1 = (mask >> ($t0 + 8)) as __mmask8;
                let k2 = (mask >> ($t0 + 16)) as __mmask8;
                let ej = ep.add(8 * j);
                macro_rules! step3 {
                    ($h:expr, $x0:expr, $x1:expr, $x2:expr) => {
                        let eh = _mm512_set1_epi64(*ej.add($h) as i64);
                        $x0 = _mm512_mask_add_epi64($x0, k0, $x0, eh);
                        $x1 = _mm512_mask_add_epi64($x1, k1, $x1, eh);
                        $x2 = _mm512_mask_add_epi64($x2, k2, $x2, eh);
                    };
                }
                step3!(0, a0_0, a0_1, a0_2);
                step3!(1, a1_0, a1_1, a1_2);
                step3!(2, a2_0, a2_1, a2_2);
                step3!(3, a3_0, a3_1, a3_2);
                step3!(4, a4_0, a4_1, a4_2);
                step3!(5, a5_0, a5_1, a5_2);
                step3!(6, a6_0, a6_1, a6_2);
                step3!(7, a7_0, a7_1, a7_2);
            }
            macro_rules! st3 {
                ($h:expr, $x0:expr, $x1:expr, $x2:expr) => {
                    _mm512_storeu_si512(ap.add($h * D + $t0) as *mut _, $x0);
                    _mm512_storeu_si512(ap.add($h * D + $t0 + 8) as *mut _, $x1);
                    _mm512_storeu_si512(ap.add($h * D + $t0 + 16) as *mut _, $x2);
                };
            }
            st3!(0, a0_0, a0_1, a0_2);
            st3!(1, a1_0, a1_1, a1_2);
            st3!(2, a2_0, a2_1, a2_2);
            st3!(3, a3_0, a3_1, a3_2);
            st3!(4, a4_0, a4_1, a4_2);
            st3!(5, a5_0, a5_1, a5_2);
            st3!(6, a6_0, a6_1, a6_2);
            st3!(7, a7_0, a7_1, a7_2);
        }};
    }

    tile24!(0);
    tile24!(24);

    // Final 16 bit positions (48..64).
    {
        const T0: usize = 48;
        macro_rules! ld2 {
            ($h:expr) => {
                (
                    _mm512_loadu_si512(ap.add($h * D + T0) as *const _),
                    _mm512_loadu_si512(ap.add($h * D + T0 + 8) as *const _),
                )
            };
        }
        let (mut a0_0, mut a0_1) = ld2!(0);
        let (mut a1_0, mut a1_1) = ld2!(1);
        let (mut a2_0, mut a2_1) = ld2!(2);
        let (mut a3_0, mut a3_1) = ld2!(3);
        let (mut a4_0, mut a4_1) = ld2!(4);
        let (mut a5_0, mut a5_1) = ld2!(5);
        let (mut a6_0, mut a6_1) = ld2!(6);
        let (mut a7_0, mut a7_1) = ld2!(7);
        for j in 0..n {
            let mask = *mp.add(j);
            let k0 = (mask >> T0) as __mmask8;
            let k1 = (mask >> (T0 + 8)) as __mmask8;
            let ej = ep.add(8 * j);
            macro_rules! step2 {
                ($h:expr, $x0:expr, $x1:expr) => {
                    let eh = _mm512_set1_epi64(*ej.add($h) as i64);
                    $x0 = _mm512_mask_add_epi64($x0, k0, $x0, eh);
                    $x1 = _mm512_mask_add_epi64($x1, k1, $x1, eh);
                };
            }
            step2!(0, a0_0, a0_1);
            step2!(1, a1_0, a1_1);
            step2!(2, a2_0, a2_1);
            step2!(3, a3_0, a3_1);
            step2!(4, a4_0, a4_1);
            step2!(5, a5_0, a5_1);
            step2!(6, a6_0, a6_1);
            step2!(7, a7_0, a7_1);
        }
        macro_rules! st2 {
            ($h:expr, $x0:expr, $x1:expr) => {
                _mm512_storeu_si512(ap.add($h * D + T0) as *mut _, $x0);
                _mm512_storeu_si512(ap.add($h * D + T0 + 8) as *mut _, $x1);
            };
        }
        st2!(0, a0_0, a0_1);
        st2!(1, a1_0, a1_1);
        st2!(2, a2_0, a2_1);
        st2!(3, a3_0, a3_1);
        st2!(4, a4_0, a4_1);
        st2!(5, a5_0, a5_1);
        st2!(6, a6_0, a6_1);
        st2!(7, a7_0, a7_1);
    }
}

/// Constant-time AVX-512BW kernel for direct binary column-mask accumulation:
/// evaluates 4 columns at a time across all 64 bit positions via in-register `vpshufb` over
/// 6-bit limb tables (`<= 32` groups per tile, `32 * 252 = 8_064 <= u16::MAX`), holding all
/// 6 limbs (12 ZMM accumulators) in registers per half `h`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn bridge_col_masks_tile_avx512bw(
    masks: &[u64],
    lut: &[ColMasksGroupLut],
    acc: &mut [[u64; D]; 8],
) {
    use core::arch::x86_64::{
        __m128i, __m512i, _mm512_add_epi16, _mm512_add_epi64, _mm512_and_si512,
        _mm512_broadcast_i32x4, _mm512_cvtepu16_epi64, _mm512_extracti32x4_epi32,
        _mm512_loadu_si512, _mm512_movm_epi8, _mm512_or_si512, _mm512_set1_epi16,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_slli_epi64,
        _mm512_srli_epi16, _mm512_storeu_si512, _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
        _mm_loadu_si128,
    };

    let jlen = masks.len();
    let n_groups = lut.len();
    assert_eq!(n_groups, jlen.div_ceil(4));
    assert!(n_groups <= 32);
    if n_groups == 0 {
        return;
    }

    let z = _mm512_setzero_si512();
    let bit0 = _mm512_set1_epi8(1);
    let bit1 = _mm512_set1_epi8(2);
    let bit2 = _mm512_set1_epi8(4);
    let bit3 = _mm512_set1_epi8(8);
    let mask_ff = _mm512_set1_epi16(0x00FF);

    let mut idxs = [z; 32];
    for (g, idx_slot) in idxs.iter_mut().enumerate().take(n_groups) {
        let base = 4 * g;
        let m0 = masks[base];
        let m1 = if base + 1 < jlen { masks[base + 1] } else { 0 };
        let m2 = if base + 2 < jlen { masks[base + 2] } else { 0 };
        let m3 = if base + 3 < jlen { masks[base + 3] } else { 0 };
        let q0 = _mm512_and_si512(_mm512_movm_epi8(m0), bit0);
        let q1 = _mm512_and_si512(_mm512_movm_epi8(m1), bit1);
        let q2 = _mm512_and_si512(_mm512_movm_epi8(m2), bit2);
        let q3 = _mm512_and_si512(_mm512_movm_epi8(m3), bit3);
        *idx_slot = _mm512_or_si512(_mm512_or_si512(q0, q1), _mm512_or_si512(q2, q3));
    }

    let ap = acc.as_mut_ptr() as *mut u64;
    for h in 0..8 {
        let mut se = [z; 6];
        let mut so = [z; 6];
        for g in 0..n_groups {
            let idx = idxs[g];
            for l in 0..6 {
                let tab = _mm512_broadcast_i32x4(_mm_loadu_si128(
                    lut[g][h][l].as_ptr() as *const __m128i
                ));
                let u = _mm512_shuffle_epi8(tab, idx);
                se[l] = _mm512_add_epi16(se[l], _mm512_and_si512(u, mask_ff));
                so[l] = _mm512_add_epi16(so[l], _mm512_srli_epi16::<8>(u));
            }
        }
        // Interleave even/odd u16 lanes back into sequential bit positions inside each 128-bit
        // lane: `lo[k]` has bits `16*k..16*k+8`, `hi[k]` has bits `16*k+8..16*k+16`.
        let lo: [__m512i; 6] = core::array::from_fn(|l| _mm512_unpacklo_epi16(se[l], so[l]));
        let hi: [__m512i; 6] = core::array::from_fn(|l| _mm512_unpackhi_epi16(se[l], so[l]));
        let row = ap.add(h * D);
        macro_rules! flush_lane {
            ($lane:literal, $t0:expr) => {{
                let mut sum_lo = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<$lane>(lo[0]));
                let mut sum_hi = _mm512_cvtepu16_epi64(_mm512_extracti32x4_epi32::<$lane>(hi[0]));
                sum_lo = _mm512_add_epi64(
                    sum_lo,
                    _mm512_slli_epi64::<6>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(lo[1]),
                    )),
                );
                sum_hi = _mm512_add_epi64(
                    sum_hi,
                    _mm512_slli_epi64::<6>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(hi[1]),
                    )),
                );
                sum_lo = _mm512_add_epi64(
                    sum_lo,
                    _mm512_slli_epi64::<12>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(lo[2]),
                    )),
                );
                sum_hi = _mm512_add_epi64(
                    sum_hi,
                    _mm512_slli_epi64::<12>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(hi[2]),
                    )),
                );
                sum_lo = _mm512_add_epi64(
                    sum_lo,
                    _mm512_slli_epi64::<18>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(lo[3]),
                    )),
                );
                sum_hi = _mm512_add_epi64(
                    sum_hi,
                    _mm512_slli_epi64::<18>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(hi[3]),
                    )),
                );
                sum_lo = _mm512_add_epi64(
                    sum_lo,
                    _mm512_slli_epi64::<24>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(lo[4]),
                    )),
                );
                sum_hi = _mm512_add_epi64(
                    sum_hi,
                    _mm512_slli_epi64::<24>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(hi[4]),
                    )),
                );
                sum_lo = _mm512_add_epi64(
                    sum_lo,
                    _mm512_slli_epi64::<30>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(lo[5]),
                    )),
                );
                sum_hi = _mm512_add_epi64(
                    sum_hi,
                    _mm512_slli_epi64::<30>(_mm512_cvtepu16_epi64(
                        _mm512_extracti32x4_epi32::<$lane>(hi[5]),
                    )),
                );
                let p0 = row.add($t0);
                let p1 = row.add($t0 + 8);
                _mm512_storeu_si512(
                    p0 as *mut _,
                    _mm512_add_epi64(_mm512_loadu_si512(p0 as *const _), sum_lo),
                );
                _mm512_storeu_si512(
                    p1 as *mut _,
                    _mm512_add_epi64(_mm512_loadu_si512(p1 as *const _), sum_hi),
                );
            }};
        }
        flush_lane!(0, 0);
        flush_lane!(1, 16);
        flush_lane!(2, 32);
        flush_lane!(3, 48);
    }
}

/// Constant-time AVX2 kernel for direct binary column-mask accumulation:
/// evaluates 4 columns at a time across all 64 bit positions via in-register `vpshufb` over
/// 6-bit limb tables (`<= 32` groups per tile, `32 * 252 = 8_064 <= u16::MAX`), processing 2
/// limbs at a time (8 YMM `u16` accumulators) to reuse index loads with zero register spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bridge_col_masks_tile_avx2(
    masks: &[u64],
    lut: &[ColMasksGroupLut],
    acc: &mut [[u64; D]; 8],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi16, _mm256_add_epi64, _mm256_and_si256,
        _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi8,
        _mm256_cvtepu16_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_or_si256,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_epi8, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sll_epi64, _mm256_slli_epi64,
        _mm256_srli_epi16, _mm256_storeu_si256, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
        _mm_cvtsi64_si128, _mm_loadu_si128, _mm_srli_si128,
    };

    let jlen = masks.len();
    let n_groups = lut.len();
    assert_eq!(n_groups, jlen.div_ceil(4));
    assert!(n_groups <= 32);
    if n_groups == 0 {
        return;
    }

    let z = _mm256_setzero_si256();
    let rep32 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, //
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bmask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, //
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let bit0 = _mm256_set1_epi8(1);
    let bit1 = _mm256_set1_epi8(2);
    let bit2 = _mm256_set1_epi8(4);
    let bit3 = _mm256_set1_epi8(8);
    let mask_ff = _mm256_set1_epi16(0x00FF);

    let mut idxs = [(z, z); 32];
    for (g, idx_slot) in idxs.iter_mut().enumerate().take(n_groups) {
        let base = 4 * g;
        let m0 = masks[base];
        let m1 = if base + 1 < jlen { masks[base + 1] } else { 0 };
        let m2 = if base + 2 < jlen { masks[base + 2] } else { 0 };
        let m3 = if base + 3 < jlen { masks[base + 3] } else { 0 };
        macro_rules! pack32 {
            ($w0:expr, $w1:expr, $w2:expr, $w3:expr) => {{
                let t0 = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32($w0 as i32), rep32), bmask),
                    bmask,
                );
                let t1 = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32($w1 as i32), rep32), bmask),
                    bmask,
                );
                let t2 = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32($w2 as i32), rep32), bmask),
                    bmask,
                );
                let t3 = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32($w3 as i32), rep32), bmask),
                    bmask,
                );
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(t0, bit0), _mm256_and_si256(t1, bit1)),
                    _mm256_or_si256(_mm256_and_si256(t2, bit2), _mm256_and_si256(t3, bit3)),
                )
            }};
        }
        *idx_slot = (
            pack32!(m0 as u32, m1 as u32, m2 as u32, m3 as u32),
            pack32!((m0 >> 32) as u32, (m1 >> 32) as u32, (m2 >> 32) as u32, (m3 >> 32) as u32),
        );
    }

    let ap = acc.as_mut_ptr() as *mut u64;
    for h in 0..8 {
        let row = ap.add(h * D);
        for lp in [0usize, 2usize, 4usize] {
            let (l0, l1) = (lp, lp + 1);
            let (mut a0e, mut a0o, mut a1e, mut a1o) = (z, z, z, z);
            let (mut b0e, mut b0o, mut b1e, mut b1o) = (z, z, z, z);
            for g in 0..n_groups {
                let (idx_lo, idx_hi) = idxs[g];
                let tab_a = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    lut[g][h][l0].as_ptr() as *const __m128i
                ));
                let ua0 = _mm256_shuffle_epi8(tab_a, idx_lo);
                let ua1 = _mm256_shuffle_epi8(tab_a, idx_hi);
                a0e = _mm256_add_epi16(a0e, _mm256_and_si256(ua0, mask_ff));
                a0o = _mm256_add_epi16(a0o, _mm256_srli_epi16::<8>(ua0));
                a1e = _mm256_add_epi16(a1e, _mm256_and_si256(ua1, mask_ff));
                a1o = _mm256_add_epi16(a1o, _mm256_srli_epi16::<8>(ua1));

                let tab_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    lut[g][h][l1].as_ptr() as *const __m128i
                ));
                let ub0 = _mm256_shuffle_epi8(tab_b, idx_lo);
                let ub1 = _mm256_shuffle_epi8(tab_b, idx_hi);
                b0e = _mm256_add_epi16(b0e, _mm256_and_si256(ub0, mask_ff));
                b0o = _mm256_add_epi16(b0o, _mm256_srli_epi16::<8>(ub0));
                b1e = _mm256_add_epi16(b1e, _mm256_and_si256(ub1, mask_ff));
                b1o = _mm256_add_epi16(b1o, _mm256_srli_epi16::<8>(ub1));
            }
            let v_sh = _mm_cvtsi64_si128((6 * lp) as i64);
            macro_rules! flush_pair8 {
                ($xa:expr, $xb:expr, $t0:expr) => {{
                    let a_lo = _mm256_cvtepu16_epi64($xa);
                    let b_lo = _mm256_cvtepu16_epi64($xb);
                    let s_lo = _mm256_sll_epi64(_mm256_add_epi64(a_lo, _mm256_slli_epi64::<6>(b_lo)), v_sh);
                    let p0 = row.add($t0);
                    _mm256_storeu_si256(
                        p0 as *mut _,
                        _mm256_add_epi64(_mm256_loadu_si256(p0 as *const _), s_lo),
                    );
                    let a_hi = _mm256_cvtepu16_epi64(_mm_srli_si128::<8>($xa));
                    let b_hi = _mm256_cvtepu16_epi64(_mm_srli_si128::<8>($xb));
                    let s_hi = _mm256_sll_epi64(_mm256_add_epi64(a_hi, _mm256_slli_epi64::<6>(b_hi)), v_sh);
                    let p1 = row.add($t0 + 4);
                    _mm256_storeu_si256(
                        p1 as *mut _,
                        _mm256_add_epi64(_mm256_loadu_si256(p1 as *const _), s_hi),
                    );
                }};
            }
            macro_rules! flush_half32 {
                ($ae:expr, $ao:expr, $be:expr, $bo:expr, $base:expr) => {{
                    let a_lo: __m256i = _mm256_unpacklo_epi16($ae, $ao);
                    let a_hi: __m256i = _mm256_unpackhi_epi16($ae, $ao);
                    let b_lo: __m256i = _mm256_unpacklo_epi16($be, $bo);
                    let b_hi: __m256i = _mm256_unpackhi_epi16($be, $bo);
                    flush_pair8!(_mm256_castsi256_si128(a_lo), _mm256_castsi256_si128(b_lo), $base);
                    flush_pair8!(_mm256_castsi256_si128(a_hi), _mm256_castsi256_si128(b_hi), $base + 8);
                    flush_pair8!(
                        _mm256_extracti128_si256::<1>(a_lo),
                        _mm256_extracti128_si256::<1>(b_lo),
                        $base + 16
                    );
                    flush_pair8!(
                        _mm256_extracti128_si256::<1>(a_hi),
                        _mm256_extracti128_si256::<1>(b_hi),
                        $base + 24
                    );
                }};
            }
            flush_half32!(a0e, a0o, b0e, b0o, 0);
            flush_half32!(a1e, a1o, b1e, b1o, 32);
        }
    }
}

/// Branchless constant-time portable fallback for direct binary column-mask accumulation.
#[cfg(not(target_arch = "aarch64"))]
fn bridge_col_masks_tile_scalar(masks: &[u64], e64: &[[u64; 8]], acc: &mut [[u64; D]; 8]) {
    assert!(e64.len() >= masks.len());
    for (&mask, ej) in masks.iter().zip(e64.iter()) {
        for t in 0..D {
            let m = 0u64.wrapping_sub((mask >> t) & 1);
            for h in 0..8 {
                acc[h][t] += ej[h] & m;
            }
        }
    }
}

/// Shared driver: `w[c][i] = comp_c(g(X) * h_i(X))` with `h_i` supplied per chunk by `chunk_h`.
fn direct_bridge_core<H>(rho: &[Fq4], m: usize, r: usize, threads: usize, chunk_h: H) -> [Vec<Rq>; 4]
where
    H: Fn(usize, &[Fq4], &[BridgeHalves]) -> [Fq4; D] + Sync,
{
    let (g, e_in, e_halves) = prepare_direct_bridge_tables(rho, m);
    let g_ntt = fq4_poly_to_ntt(&g);
    let per_chunk: Vec<[[F; D]; 4]> = crate::pool::par_map(threads.max(1), r, |i| {
        let h = chunk_h(i, &e_in, &e_halves);
        convolve_bridge_g_h_ntt(&g_ntt, &h)
    });
    let mut ws = [
        Vec::with_capacity(r),
        Vec::with_capacity(r),
        Vec::with_capacity(r),
        Vec::with_capacity(r),
    ];
    for chunk in per_chunk {
        for c in 0..4 {
            ws[c].push(Rq(chunk[c]));
        }
    }
    ws
}

/// Parallel balanced base-256 digit decomposition of `w_evals[0..4]` into `32 * r` `i16` rings
/// without per-element heap allocations.
pub(crate) fn decompose_w_evals_balanced_par(
    w_evals: &[Vec<Rq>; 4],
    threads: usize,
) -> Option<Vec<[i16; D]>> {
    const DIGITS: usize = crate::compress::BYTE_DIGITS;
    const LOG_BASE: u32 = crate::compress::BYTE_LOG_BASE;
    let r = w_evals[0].len();
    if w_evals.iter().any(|comp| comp.len() != r) {
        return None;
    }
    if r == 0 {
        return Some(Vec::new());
    }
    let total = 4 * r;
    // SAFETY: `[i16; D]` is valid at the all-zero bit pattern; workers initialize disjoint slices.
    let mut out: Vec<[i16; D]> = unsafe { crate::pool::zeroed_vec(total * DIGITS) };
    let bad = std::sync::atomic::AtomicBool::new(false);
    let elems_per = crate::pool::split_len(total, threads.max(1)).max(1);
    crate::pool::par_chunks_mut(threads.max(1), &mut out, elems_per * DIGITS, |ci, dst_chunk| {
        let base_idx = ci * elems_per;
        let base = 1i64 << LOG_BASE;
        let half = 1i64 << (LOG_BASE - 1);
        let mask = base - 1;
        for (e_off, dst_digits) in dst_chunk.as_chunks_mut::<DIGITS>().0.iter_mut().enumerate() {
            let flat = base_idx + e_off;
            let elem = &w_evals[flat / r][flat % r];
            if !crate::rel::is_canonical_rq(elem) {
                bad.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            for k in 0..D {
                let mut val = crate::decomp::center_lift(elem.0[k]);
                for slot in dst_digits.iter_mut().take(DIGITS - 1) {
                    let rem = val & mask;
                    let digit = if rem >= half { rem - base } else { rem };
                    slot[k] = digit as i16;
                    val = (val - digit) >> LOG_BASE;
                }
                match i16::try_from(val) {
                    Ok(top) => dst_digits[DIGITS - 1][k] = top,
                    Err(_) => {
                        bad.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                }
            }
        }
    });
    (!bad.into_inner()).then_some(out)
}

/// One blinded evaluation-domain commitment `D * w_hat + D_blind * r_blind` in `R_q^{rows}`
/// under 256-bit SHAKE256-seeded PRG matrices.
pub(crate) struct BlindedNttCommitJob<'a> {
    pub seed: &'a [u8; 32],
    pub seed_blind: &'a [u8; 32],
    pub rows: usize,
    pub w_hat: &'a [[i16; D]],
    pub r_blind: &'a [[i16; D]],
}

/// Evaluate a batch of blinded evaluation-domain commitments in one parallel dispatch.
///
/// Splits both `w_hat` and `r_blind` of every job into L2-sized column tiles (`256` columns) across
/// all rows of all jobs so narrow rank-6 Stage-1 matrices and short blinding vectors saturate all
/// worker threads without per-matrix barrier stalls or serial small-vector fallbacks. Each row's
/// tile partial sums are accumulated in canonical `F_q` order and inverted separately for `w_hat`
/// and `r_blind`, matching `commit_i16_256_ntt_par(seed, ..) + commit_i16_256_ntt_par(seed_blind, ..)`
/// bit for bit at every thread count.
pub(crate) fn commit_blinded_ntt_256_batch_par(
    jobs: &[BlindedNttCommitJob<'_>],
    threads: usize,
) -> Vec<Vec<Rq>> {
    use crate::mac16::{forward_i16_slice_par, RqNtt, RqNttAcc};
    use crate::prg::Aes128Key;

    const TILE_COLS: usize = 256;

    if jobs.is_empty() {
        return Vec::new();
    }
    let workers = threads.max(1);

    struct PreparedJob {
        rows: usize,
        key_w: Aes128Key,
        key_r: Aes128Key,
        w_ntt: Vec<RqNtt>,
        r_ntt: Vec<RqNtt>,
        w_tiles: usize,
        r_tiles: usize,
    }

    #[derive(Clone, Copy)]
    struct TileTask {
        job_idx: usize,
        row: usize,
        is_blind: bool,
        lo: usize,
        hi: usize,
    }

    let mut prepared = Vec::with_capacity(jobs.len());
    let mut tasks = Vec::new();
    for (job_idx, job) in jobs.iter().enumerate() {
        if job.rows == 0 {
            prepared.push(PreparedJob {
                rows: 0,
                key_w: Aes128Key::from_seed_256_ntt(job.seed),
                key_r: Aes128Key::from_seed_256_ntt(job.seed_blind),
                w_ntt: Vec::new(),
                r_ntt: Vec::new(),
                w_tiles: 0,
                r_tiles: 0,
            });
            continue;
        }
        let w_workers = if job.w_hat.len() >= TILE_COLS { workers } else { 1 };
        let r_workers = if job.r_blind.len() >= TILE_COLS { workers } else { 1 };
        let w_ntt = forward_i16_slice_par(job.w_hat, w_workers);
        let r_ntt = forward_i16_slice_par(job.r_blind, r_workers);
        let w_tiles = w_ntt.len().div_ceil(TILE_COLS);
        let r_tiles = r_ntt.len().div_ceil(TILE_COLS);
        for row in 0..job.rows {
            for t in 0..w_tiles {
                let lo = t * TILE_COLS;
                let hi = (lo + TILE_COLS).min(w_ntt.len());
                tasks.push(TileTask { job_idx, row, is_blind: false, lo, hi });
            }
            for t in 0..r_tiles {
                let lo = t * TILE_COLS;
                let hi = (lo + TILE_COLS).min(r_ntt.len());
                tasks.push(TileTask { job_idx, row, is_blind: true, lo, hi });
            }
        }
        prepared.push(PreparedJob {
            rows: job.rows,
            key_w: Aes128Key::from_seed_256_ntt(job.seed),
            key_r: Aes128Key::from_seed_256_ntt(job.seed_blind),
            w_ntt,
            r_ntt,
            w_tiles,
            r_tiles,
        });
    }

    let prep_ref = &prepared;
    let tasks_ref = &tasks;
    let partials: Vec<RqNtt> = crate::pool::par_map(workers, tasks.len(), |ti| {
        let tk = tasks_ref[ti];
        let pj = &prep_ref[tk.job_idx];
        let (key, vec_ntt) = if tk.is_blind {
            (&pj.key_r, &pj.r_ntt)
        } else {
            (&pj.key_w, &pj.w_ntt)
        };
        let mut acc = RqNttAcc::new();
        for (off, vn) in vec_ntt[tk.lo..tk.hi].iter().enumerate() {
            acc.mac(&key.expand_rq_ntt(tk.row, tk.lo + off), vn);
        }
        acc.finish_ntt()
    });

    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(jobs.len());
    for pj in &prepared {
        let mut v = Vec::with_capacity(pj.rows);
        for _row in 0..pj.rows {
            let u_w = if pj.w_tiles == 0 {
                Rq::zero()
            } else {
                let mut sum = [F::ZERO; D];
                for part in &partials[cursor..cursor + pj.w_tiles] {
                    for (s, &p) in sum.iter_mut().zip(part.0.iter()) {
                        *s = s.add(p);
                    }
                }
                cursor += pj.w_tiles;
                RqNtt(sum).inverse()
            };
            let u_r = if pj.r_tiles == 0 {
                Rq::zero()
            } else {
                let mut sum = [F::ZERO; D];
                for part in &partials[cursor..cursor + pj.r_tiles] {
                    for (s, &p) in sum.iter_mut().zip(part.0.iter()) {
                        *s = s.add(p);
                    }
                }
                cursor += pj.r_tiles;
                RqNtt(sum).inverse()
            };
            v.push(u_w.add(&u_r));
        }
        out.push(v);
    }
    debug_assert_eq!(cursor, partials.len());
    out
}

/// Preallocated root-witness buffer initialized in place across worker threads.
///
/// Invariant: every element in `0..self.pos` has been initialized before `self.pos` advances.
pub(crate) struct ParWitnessBuf {
    buf: Vec<core::mem::MaybeUninit<[i16; D]>>,
    pos: usize,
}

impl ParWitnessBuf {
    /// Allocate an uninitialized root-witness buffer of exact capacity `total_len` rings.
    pub(crate) fn with_len(total_len: usize) -> Self {
        Self {
            buf: crate::pool::alloc_uninit_vec(total_len),
            pos: 0,
        }
    }

    /// Number of initialized ring slots written so far.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.pos
    }

    /// Copy `src` into the next `src.len()` slots, faulting backing pages in parallel on large
    /// slices.
    pub(crate) fn write_slice(&mut self, src: &[[i16; D]], threads: usize) {
        const COPY_CHUNK: usize = 1024;
        let n = src.len();
        assert!(self.pos + n <= self.buf.len(), "ParWitnessBuf overflow in write_slice");
        if n == 0 {
            return;
        }
        let dst = &mut self.buf[self.pos..self.pos + n];
        if threads > 1 && n >= COPY_CHUNK {
            crate::pool::par_chunks_mut(threads, dst, COPY_CHUNK, |ci, sub_dst| {
                let base = ci * COPY_CHUNK;
                let len = sub_dst.len();
                for (d, s) in sub_dst.iter_mut().zip(&src[base..base + len]) {
                    d.write(*s);
                }
            });
        } else {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                d.write(*s);
            }
        }
        self.pos += n;
    }

    /// Recenter unsigned base-256 digits of `t` (`r x kappa`) into `[-128, 127]` directly into the
    /// next `8 * kappa * r` slots in parallel. Returns `None` if `t` is ragged or non-canonical.
    pub(crate) fn write_centered_u8_digits(
        &mut self,
        t: &[Vec<Rq>],
        threads: usize,
    ) -> Option<()> {
        const DIGITS: usize = crate::compress::BYTE_DIGITS;
        const CENTER: i16 = 1i16 << (crate::compress::BYTE_LOG_BASE - 1);

        if t.is_empty() {
            return Some(());
        }
        let kappa = t[0].len();
        if t.iter().any(|ti| ti.len() != kappa) {
            return None;
        }
        let total_elems = kappa * t.len();
        let out_rings = DIGITS * total_elems;
        assert!(
            self.pos + out_rings <= self.buf.len(),
            "ParWitnessBuf overflow in write_centered_u8_digits"
        );
        if out_rings == 0 {
            return Some(());
        }
        let dst = &mut self.buf[self.pos..self.pos + out_rings];
        let elems_per = crate::pool::split_len(total_elems, threads.max(1)).clamp(1, 256);
        let bad = std::sync::atomic::AtomicBool::new(false);
        crate::pool::par_chunks_mut(threads.max(1), dst, elems_per * DIGITS, |ci, sub_dst| {
            let base_elem = ci * elems_per;
            for (e_off, slot_digits) in sub_dst.as_chunks_mut::<DIGITS>().0.iter_mut().enumerate() {
                let flat = base_elem + e_off;
                let elem = &t[flat / kappa][flat % kappa];
                if !crate::rel::is_canonical_rq(elem) {
                    bad.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                let mut blocks = [[0i16; D]; DIGITS];
                for (k, coeff) in elem.0.iter().enumerate() {
                    let bytes = coeff.0.to_le_bytes();
                    for (d, blk) in blocks.iter_mut().enumerate() {
                        blk[k] = i16::from(bytes[d]) - CENTER;
                    }
                }
                for (slot, blk) in slot_digits.iter_mut().zip(blocks.iter()) {
                    slot.write(*blk);
                }
            }
        });
        if bad.into_inner() {
            return None;
        }
        self.pos += out_rings;
        Some(())
    }

    /// Split `z` under `split_base` directly into the next `2 * z.len()` slots `(z0, z1)` in
    /// parallel. Returns `None` if any coefficient overflows `i16` quotient bounds or `split_base`
    /// is invalid.
    pub(crate) fn write_split_z(
        &mut self,
        z: &[[i64; D]],
        split_base: i64,
        threads: usize,
    ) -> Option<()> {
        let m = z.len();
        assert!(self.pos + 2 * m <= self.buf.len(), "ParWitnessBuf overflow in write_split_z");
        if m == 0 {
            return Some(());
        }
        let dst = &mut self.buf[self.pos..self.pos + 2 * m];
        let (dst_z0, dst_z1) = dst.split_at_mut(m);
        let workers = threads.max(1).min(m);
        let chunk = crate::pool::split_len(m, workers).clamp(1, 512);
        let bad = std::sync::atomic::AtomicBool::new(false);
        let items: Vec<_> = dst_z0.chunks_mut(chunk).zip(dst_z1.chunks_mut(chunk)).collect();
        crate::pool::par_for_each(workers, items, |ci, (s0, s1)| {
            let base = ci * chunk;
            for (off, (d0, d1)) in s0.iter_mut().zip(s1.iter_mut()).enumerate() {
                match crate::decomp::try_split_z(&z[base + off], split_base) {
                    Some((lo, hi)) => {
                        d0.write(lo);
                        d1.write(hi);
                    }
                    None => {
                        bad.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                }
            }
        });
        if bad.into_inner() {
            return None;
        }
        self.pos += 2 * m;
        Some(())
    }

    /// Initialize `count` zeroed slack slots and return the starting index.
    pub(crate) fn reserve_zero_slots(&mut self, count: usize) -> usize {
        let idx = self.pos;
        assert!(idx + count <= self.buf.len(), "ParWitnessBuf overflow in reserve_zero_slots");
        for s in &mut self.buf[idx..idx + count] {
            s.write([0i16; D]);
        }
        self.pos += count;
        idx
    }

    /// Finalize the buffer once all `total_len` slots have been initialized.
    pub(crate) fn finish(self) -> Vec<[i16; D]> {
        assert_eq!(self.pos, self.buf.len(), "ParWitnessBuf incomplete at finish");
        // SAFETY: `self.pos == self.buf.len()` and `self.pos` only advances after every slot in
        // the range has been written via `MaybeUninit::write`.
        unsafe { crate::pool::assume_init_vec(self.buf) }
    }
}

/// Squared L2 norm of an `i16` ring slice accumulated in `u64` chunks across worker threads.
pub(crate) fn l2_sq_i16_par(body: &[[i16; D]], threads: usize) -> Option<u128> {
    // 4096 rings * 64 coeffs * (2^15)^2 = 2^48 << u64::MAX, so per-chunk u64 sums never overflow.
    const CHUNK_RINGS: usize = 4096;
    if body.is_empty() {
        return Some(0);
    }
    let chunk_sq = |slice: &[[i16; D]]| -> u64 {
        let mut sum = 0u64;
        for poly in slice {
            let mut ring_sq = 0u64;
            for &v in poly {
                let x = i32::from(v);
                ring_sq += (x * x) as u64;
            }
            sum += ring_sq;
        }
        sum
    };
    if threads <= 1 || body.len() < CHUNK_RINGS {
        let mut total = 0u128;
        for ch in body.chunks(CHUNK_RINGS) {
            total = total.checked_add(u128::from(chunk_sq(ch)))?;
        }
        return Some(total);
    }
    let n_chunks = body.len().div_ceil(CHUNK_RINGS);
    let partials = crate::pool::par_map(threads.min(n_chunks), n_chunks, |ci| {
        let lo = ci * CHUNK_RINGS;
        let hi = (lo + CHUNK_RINGS).min(body.len());
        chunk_sq(&body[lo..hi])
    });
    let mut total = 0u128;
    for s in partials {
        total = total.checked_add(u128::from(s))?;
    }
    Some(total)
}

/// Parallel equivalent of [`crate::sumcheck_ext::build_norm_slack_ring_i16`], returning the exact
/// binary slack ring element for `body` under `beta`.
pub(crate) fn build_norm_slack_ring_i16_par(
    body: &[[i16; D]],
    beta: u64,
    threads: usize,
) -> Option<[i16; D]> {
    let sq = l2_sq_i16_par(body, threads)?;
    crate::sumcheck_ext::build_norm_slack_from_l2_sq(sq, beta)
}

#[cfg(target_arch = "aarch64")]
const NEON_FOLD_BITS_I16_MAX_BLOCK: usize = (i16::MAX as usize) / (2 * D);

#[cfg(target_arch = "aarch64")]
type NeonFoldBitsNibbleLut = [[[i8; 16]; D]; 16];

#[cfg(target_arch = "aarch64")]
fn build_neon_fold_bits_nibble_lut(c: &crate::challenge::Challenge) -> (NeonFoldBitsNibbleLut, bool) {
    let mut c_dbl = [0i8; 2 * D];
    let mut l1 = 0usize;
    for k in 0..D {
        let v = c.0[k];
        l1 += (v as i32).unsigned_abs() as usize;
        c_dbl[k] = -v;
        c_dbl[D + k] = v;
    }
    let mut lut = [[[0i8; 16]; D]; 16];
    for (g, lut_g) in lut.iter_mut().enumerate() {
        let b0 = 4 * g;
        let p0 = D - b0;
        let p1 = D - (b0 + 1);
        let p2 = D - (b0 + 2);
        let p3 = D - (b0 + 3);
        for (k, t) in lut_g.iter_mut().enumerate() {
            let v0 = c_dbl[p0 + k];
            let v1 = c_dbl[p1 + k];
            let v2 = c_dbl[p2 + k];
            let v3 = c_dbl[p3 + k];
            t[0] = 0;
            t[1] = v0;
            t[2] = v1;
            t[3] = v1 + v0;
            t[4] = v2;
            t[5] = v2 + v0;
            t[6] = v2 + v1;
            t[7] = v2 + v1 + v0;
            t[8] = v3;
            t[9] = v3 + v0;
            t[10] = v3 + v1;
            t[11] = v3 + v1 + v0;
            t[12] = v3 + v2;
            t[13] = v3 + v2 + v0;
            t[14] = v3 + v2 + v1;
            t[15] = v3 + v2 + v1 + v0;
        }
    }
    (lut, l1 <= i8::MAX as usize)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn transpose_8x8_u8_neon(w: *const u64) -> [core::arch::aarch64::uint8x8_t; 8] {
    use core::arch::aarch64::*;
    let bp = w as *const u8;
    let d0 = vld1_u8(bp);
    let d1 = vld1_u8(bp.add(8));
    let d2 = vld1_u8(bp.add(16));
    let d3 = vld1_u8(bp.add(24));
    let d4 = vld1_u8(bp.add(32));
    let d5 = vld1_u8(bp.add(40));
    let d6 = vld1_u8(bp.add(48));
    let d7 = vld1_u8(bp.add(56));

    let t0 = vreinterpret_u16_u8(vtrn1_u8(d0, d1));
    let t1 = vreinterpret_u16_u8(vtrn2_u8(d0, d1));
    let t2 = vreinterpret_u16_u8(vtrn1_u8(d2, d3));
    let t3 = vreinterpret_u16_u8(vtrn2_u8(d2, d3));
    let t4 = vreinterpret_u16_u8(vtrn1_u8(d4, d5));
    let t5 = vreinterpret_u16_u8(vtrn2_u8(d4, d5));
    let t6 = vreinterpret_u16_u8(vtrn1_u8(d6, d7));
    let t7 = vreinterpret_u16_u8(vtrn2_u8(d6, d7));

    let u0 = vreinterpret_u32_u16(vtrn1_u16(t0, t2));
    let u1 = vreinterpret_u32_u16(vtrn1_u16(t1, t3));
    let u2 = vreinterpret_u32_u16(vtrn2_u16(t0, t2));
    let u3 = vreinterpret_u32_u16(vtrn2_u16(t1, t3));
    let u4 = vreinterpret_u32_u16(vtrn1_u16(t4, t6));
    let u5 = vreinterpret_u32_u16(vtrn1_u16(t5, t7));
    let u6 = vreinterpret_u32_u16(vtrn2_u16(t4, t6));
    let u7 = vreinterpret_u32_u16(vtrn2_u16(t5, t7));

    [
        vreinterpret_u8_u32(vtrn1_u32(u0, u4)),
        vreinterpret_u8_u32(vtrn1_u32(u1, u5)),
        vreinterpret_u8_u32(vtrn1_u32(u2, u6)),
        vreinterpret_u8_u32(vtrn1_u32(u3, u7)),
        vreinterpret_u8_u32(vtrn2_u32(u0, u4)),
        vreinterpret_u8_u32(vtrn2_u32(u1, u5)),
        vreinterpret_u8_u32(vtrn2_u32(u2, u6)),
        vreinterpret_u8_u32(vtrn2_u32(u3, u7)),
    ]
}

/// Constant-time NEON kernel folding 16 binary columns for one chunk `i` via 4-bit register
/// table lookups (`vqtbl1q_s8`), widening into `acc16: [[i16; 16]; D]`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fold_batch16_bits_neon(
    words: &[u64; 16],
    lut: &NeonFoldBitsNibbleLut,
    l1_fits_i8: bool,
    acc16: &mut [[i16; 16]; D],
) {
    use core::arch::aarch64::*;
    let lo_bytes = transpose_8x8_u8_neon(words.as_ptr());
    let hi_bytes = transpose_8x8_u8_neon(words.as_ptr().add(8));
    let mask0f = vdupq_n_u8(0x0F);
    let z8 = vdupq_n_s8(0);
    let mut idxs = [vdupq_n_u8(0); 16];
    for b in 0..8 {
        let bv = vcombine_u8(lo_bytes[b], hi_bytes[b]);
        idxs[2 * b] = vandq_u8(bv, mask0f);
        idxs[2 * b + 1] = vshrq_n_u8::<4>(bv);
    }

    let lut_base = lut.as_ptr() as *const i8;
    let ap = acc16.as_mut_ptr() as *mut i16;

    macro_rules! run_pass_range {
        ($pass:expr, $g_lo:expr, $g_hi:expr) => {{
            let k_base = ($pass as usize) * 8;
            let mut a0 = z8;
            let mut a1 = z8;
            let mut a2 = z8;
            let mut a3 = z8;
            let mut a4 = z8;
            let mut a5 = z8;
            let mut a6 = z8;
            let mut a7 = z8;
            for g in $g_lo..$g_hi {
                let idx_g = idxs[g];
                let lg = lut_base.add(g * D * 16 + k_base * 16);
                a0 = vaddq_s8(a0, vqtbl1q_s8(vld1q_s8(lg), idx_g));
                a1 = vaddq_s8(a1, vqtbl1q_s8(vld1q_s8(lg.add(16)), idx_g));
                a2 = vaddq_s8(a2, vqtbl1q_s8(vld1q_s8(lg.add(32)), idx_g));
                a3 = vaddq_s8(a3, vqtbl1q_s8(vld1q_s8(lg.add(48)), idx_g));
                a4 = vaddq_s8(a4, vqtbl1q_s8(vld1q_s8(lg.add(64)), idx_g));
                a5 = vaddq_s8(a5, vqtbl1q_s8(vld1q_s8(lg.add(80)), idx_g));
                a6 = vaddq_s8(a6, vqtbl1q_s8(vld1q_s8(lg.add(96)), idx_g));
                a7 = vaddq_s8(a7, vqtbl1q_s8(vld1q_s8(lg.add(112)), idx_g));
            }
            macro_rules! widen1 {
                ($u:expr, $acc:expr) => {{
                    let dst = ap.add((k_base + $u) * 16);
                    vst1q_s16(dst, vaddw_s8(vld1q_s16(dst), vget_low_s8($acc)));
                    vst1q_s16(dst.add(8), vaddw_high_s8(vld1q_s16(dst.add(8)), $acc));
                }};
            }
            widen1!(0, a0);
            widen1!(1, a1);
            widen1!(2, a2);
            widen1!(3, a3);
            widen1!(4, a4);
            widen1!(5, a5);
            widen1!(6, a6);
            widen1!(7, a7);
        }};
    }

    for pass in 0..8 {
        if l1_fits_i8 {
            run_pass_range!(pass, 0, 16);
        } else {
            run_pass_range!(pass, 0, 8);
            run_pass_range!(pass, 8, 16);
        }
    }
}

/// Parallel constant-time Stage-1 response folding over column-major `u64` masks: uses the
/// 16-column `vqtbl1q_s8` NEON kernel on AArch64 and delegates to `greyhound::fold_bits_col_masks_par`
/// elsewhere (which dispatches AVX-512BW / AVX2 on x86-64).
pub(crate) fn fold_stage1_bits_col_masks_par(
    col_masks: &[u64],
    m: usize,
    r: usize,
    challenges: &[crate::challenge::Challenge],
    centered: bool,
    constant_time: bool,
    threads: usize,
) -> Vec<[i64; D]> {
    #[cfg(target_arch = "aarch64")]
    if m > 0
        && r > 0
        && challenges.iter().all(|c| c.0.iter().all(|&v| (-2..=2).contains(&v)))
    {
        assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
        assert_eq!(challenges.len(), r, "challenges length must equal r");
        let mut bias = [0i64; D];
        if centered {
            let zeros = [0u8; D];
            for c in challenges {
                c.mac_signed_centered_u8_into(&zeros, &mut bias);
            }
        }
        // SAFETY: `[i64; D]` is valid at the all-zero bit pattern; workers write disjoint slices.
        let mut z: Vec<[i64; D]> = unsafe { crate::pool::zeroed_vec(m) };
        let workers = threads.max(1).min(m);
        let chunk_m = crate::pool::split_len(m, workers).min(128);
        let mut i_lo = 0usize;
        while i_lo < r {
            let i_hi = (i_lo + NEON_FOLD_BITS_I16_MAX_BLOCK).min(r);
            let blk_r = i_hi - i_lo;
            let first_block = i_lo == 0;
            let luts: Vec<(NeonFoldBitsNibbleLut, bool)> = crate::pool::par_map(
                threads.max(1).min(blk_r),
                blk_r,
                |off| build_neon_fold_bits_nibble_lut(&challenges[i_lo + off]),
            );
            let luts_ref = &luts;
            crate::pool::par_chunks_mut(workers, &mut z, chunk_m, |idx, z_slice| {
                let j_lo = idx * chunk_m;
                let len = z_slice.len();
                let n_batches = len.div_ceil(16);
                let mut chunk_masks = vec![[0u64; 16]; blk_r * n_batches];
                for b in 0..n_batches {
                    let b_len = (len - b * 16).min(16);
                    for u in 0..b_len {
                        let row = &col_masks
                            [(j_lo + b * 16 + u) * r + i_lo..(j_lo + b * 16 + u) * r + i_hi];
                        for i_off in 0..blk_r {
                            chunk_masks[i_off * n_batches + b][u] = row[i_off];
                        }
                    }
                }
                let mut acc16 = vec![[[0i16; 16]; D]; n_batches];
                for i_off in 0..blk_r {
                    let (ref lut_i, l1_fits_i8) = luts_ref[i_off];
                    for b in 0..n_batches {
                        let words = &chunk_masks[i_off * n_batches + b];
                        // SAFETY: NEON is mandatory on AArch64.
                        unsafe {
                            fold_batch16_bits_neon(words, lut_i, l1_fits_i8, &mut acc16[b]);
                        }
                    }
                }
                for b in 0..n_batches {
                    let b_len = (len - b * 16).min(16);
                    for u in 0..b_len {
                        let dst = &mut z_slice[b * 16 + u];
                        if first_block {
                            for k in 0..D {
                                dst[k] = bias[k] + (acc16[b][k][u] as i64);
                            }
                        } else {
                            for k in 0..D {
                                dst[k] += acc16[b][k][u] as i64;
                            }
                        }
                    }
                }
            });
            i_lo = i_hi;
        }
        return z;
    }
    greyhound::fold_bits_col_masks_par(col_masks, m, r, challenges, centered, constant_time, threads)
}

#[inline]
fn reduce_bridge_acc(acc: &[[u64; D]; 8]) -> [Fq4; D] {
    let mut h = [Fq4::ZERO; D];
    for t in 0..D {
        let mut c = [F::ZERO; 4];
        for k in 0..4 {
            let v = (acc[2 * k][t] as u128) + ((acc[2 * k + 1][t] as u128) << 32);
            c[k] = crate::ring::reduce_u128(v);
        }
        h[t] = Fq4::from_base_coeffs(c[0], c[1], c[2], c[3]);
    }
    h
}

/// `h[t] = sum_j e_in[j] * f_i[j][t]` over `F_{q^4}` for one chunk.
fn bridge_chunk_h(f_i: &[[u8; D]], e_in: &[Fq4], e_halves: &[BridgeHalves]) -> [Fq4; D] {
    #[cfg(target_arch = "aarch64")]
    if f_i.len() <= BRIDGE_U64_MAX_COLS {
        let mut acc = [[0u64; D]; 8];
        // SAFETY: NEON is mandatory on AArch64; slice lengths are checked inside.
        unsafe { bridge_chunk_h_neon(f_i, e_halves, &mut acc) };
        return reduce_bridge_acc(&acc);
    }
    #[cfg(target_arch = "x86_64")]
    if f_i.len() <= BRIDGE_U64_MAX_COLS {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        {
            if crate::simd::ifma_allowed() {
                let mut acc = [[0u64; D]; 8];
                // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and tier policy.
                unsafe { bridge_chunk_h_ifma(f_i, e_halves, &mut acc) };
                return reduce_bridge_acc(&acc);
            }
            if crate::simd::avx512_allowed() {
                let mut acc = [[0u64; D]; 8];
                // SAFETY: `avx512_allowed()` verified AVX-512F and tier policy.
                unsafe { bridge_chunk_h_avx512f(f_i, e_halves, &mut acc) };
                return reduce_bridge_acc(&acc);
            }
        }
        if crate::simd::avx2_allowed() {
            let mut acc = [[0u64; D]; 8];
            // SAFETY: `avx2_allowed()` verified AVX2 support.
            unsafe { bridge_chunk_h_avx2(f_i, e_halves, &mut acc) };
            return reduce_bridge_acc(&acc);
        }
    }
    let _ = e_halves;
    let mut acc = [Fq4Acc::ZERO; D];
    for (fj, &ej) in f_i.iter().zip(e_in.iter()) {
        for t in 0..D {
            acc[t].mac_u8(ej, fj[t]);
        }
    }
    let mut h = [Fq4::ZERO; D];
    for t in 0..D {
        h[t] = acc[t].reduce();
    }
    h
}

/// Column bound for 64-bit limb-accumulating bridge kernels: each `u64` lane sums at most `cols`
/// products below `255 * 2^32 < 2^40`, so up to `2^23` columns cannot overflow.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const BRIDGE_U64_MAX_COLS: usize = 1 << 23;

/// AVX-512 IFMA kernel for [`bridge_chunk_h`]: `acc[h][t] += sum_j e64[j][h] * f_i[j][t]` using
/// `vpmadd52luq`. Each product is below `255 * 2^32 < 2^40 < 2^52`, so the low 52-bit product is
/// exact and accumulates into full 64-bit lanes without intermediate flushes up to `2^23` columns.
/// Columns are blocked to stay in L1D; each 16-coefficient tile keeps 16 ZMM accumulators live.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn bridge_chunk_h_ifma(f_i: &[[u8; D]], e64: &[[u64; 8]], acc: &mut [[u64; D]; 8]) {
    use core::arch::x86_64::{
        __m128i, _mm512_cvtepu8_epi64, _mm512_loadu_si512, _mm512_madd52lo_epu64,
        _mm512_set1_epi64, _mm512_storeu_si512, _mm_loadl_epi64,
    };
    const JB: usize = 128;
    let n = f_i.len();
    assert!(e64.len() >= n);
    let fp = f_i.as_ptr() as *const u8;
    let ep = e64.as_ptr() as *const u64;
    let ap = acc.as_mut_ptr() as *mut u64;
    let mut j0 = 0usize;
    while j0 < n {
        let j1 = (j0 + JB).min(n);
        for t0 in (0..D).step_by(16) {
            macro_rules! ld {
                ($h:expr) => {
                    (
                        _mm512_loadu_si512(ap.add($h * D + t0) as *const _),
                        _mm512_loadu_si512(ap.add($h * D + t0 + 8) as *const _),
                    )
                };
            }
            let (mut a0l, mut a0h) = ld!(0);
            let (mut a1l, mut a1h) = ld!(1);
            let (mut a2l, mut a2h) = ld!(2);
            let (mut a3l, mut a3h) = ld!(3);
            let (mut a4l, mut a4h) = ld!(4);
            let (mut a5l, mut a5h) = ld!(5);
            let (mut a6l, mut a6h) = ld!(6);
            let (mut a7l, mut a7h) = ld!(7);
            for j in j0..j1 {
                let fptr = fp.add(j * D + t0);
                let fv_lo = _mm512_cvtepu8_epi64(_mm_loadl_epi64(fptr as *const __m128i));
                let fv_hi = _mm512_cvtepu8_epi64(_mm_loadl_epi64(fptr.add(8) as *const __m128i));
                let ej = ep.add(8 * j);
                macro_rules! mac {
                    ($h:expr, $al:expr, $ah:expr) => {
                        let eh = _mm512_set1_epi64(*ej.add($h) as i64);
                        $al = _mm512_madd52lo_epu64($al, fv_lo, eh);
                        $ah = _mm512_madd52lo_epu64($ah, fv_hi, eh);
                    };
                }
                mac!(0, a0l, a0h);
                mac!(1, a1l, a1h);
                mac!(2, a2l, a2h);
                mac!(3, a3l, a3h);
                mac!(4, a4l, a4h);
                mac!(5, a5l, a5h);
                mac!(6, a6l, a6h);
                mac!(7, a7l, a7h);
            }
            macro_rules! st {
                ($h:expr, $al:expr, $ah:expr) => {
                    _mm512_storeu_si512(ap.add($h * D + t0) as *mut _, $al);
                    _mm512_storeu_si512(ap.add($h * D + t0 + 8) as *mut _, $ah);
                };
            }
            st!(0, a0l, a0h);
            st!(1, a1l, a1h);
            st!(2, a2l, a2h);
            st!(3, a3l, a3h);
            st!(4, a4l, a4h);
            st!(5, a5l, a5h);
            st!(6, a6l, a6h);
            st!(7, a7l, a7h);
        }
        j0 = j1;
    }
}

/// AVX-512F fallback kernel for [`bridge_chunk_h`] on AVX-512 CPUs without IFMA: uses
/// `vpmuludq` + `vpaddq` with the same 16-coefficient register tiling.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
unsafe fn bridge_chunk_h_avx512f(f_i: &[[u8; D]], e64: &[[u64; 8]], acc: &mut [[u64; D]; 8]) {
    use core::arch::x86_64::{
        __m128i, _mm512_add_epi64, _mm512_cvtepu8_epi64, _mm512_loadu_si512, _mm512_mul_epu32,
        _mm512_set1_epi64, _mm512_storeu_si512, _mm_loadl_epi64,
    };
    const JB: usize = 128;
    let n = f_i.len();
    assert!(e64.len() >= n);
    let fp = f_i.as_ptr() as *const u8;
    let ep = e64.as_ptr() as *const u64;
    let ap = acc.as_mut_ptr() as *mut u64;
    let mut j0 = 0usize;
    while j0 < n {
        let j1 = (j0 + JB).min(n);
        for t0 in (0..D).step_by(16) {
            macro_rules! ld {
                ($h:expr) => {
                    (
                        _mm512_loadu_si512(ap.add($h * D + t0) as *const _),
                        _mm512_loadu_si512(ap.add($h * D + t0 + 8) as *const _),
                    )
                };
            }
            let (mut a0l, mut a0h) = ld!(0);
            let (mut a1l, mut a1h) = ld!(1);
            let (mut a2l, mut a2h) = ld!(2);
            let (mut a3l, mut a3h) = ld!(3);
            let (mut a4l, mut a4h) = ld!(4);
            let (mut a5l, mut a5h) = ld!(5);
            let (mut a6l, mut a6h) = ld!(6);
            let (mut a7l, mut a7h) = ld!(7);
            for j in j0..j1 {
                let fptr = fp.add(j * D + t0);
                let fv_lo = _mm512_cvtepu8_epi64(_mm_loadl_epi64(fptr as *const __m128i));
                let fv_hi = _mm512_cvtepu8_epi64(_mm_loadl_epi64(fptr.add(8) as *const __m128i));
                let ej = ep.add(8 * j);
                macro_rules! mac {
                    ($h:expr, $al:expr, $ah:expr) => {
                        let eh = _mm512_set1_epi64(*ej.add($h) as i64);
                        $al = _mm512_add_epi64($al, _mm512_mul_epu32(fv_lo, eh));
                        $ah = _mm512_add_epi64($ah, _mm512_mul_epu32(fv_hi, eh));
                    };
                }
                mac!(0, a0l, a0h);
                mac!(1, a1l, a1h);
                mac!(2, a2l, a2h);
                mac!(3, a3l, a3h);
                mac!(4, a4l, a4h);
                mac!(5, a5l, a5h);
                mac!(6, a6l, a6h);
                mac!(7, a7l, a7h);
            }
            macro_rules! st {
                ($h:expr, $al:expr, $ah:expr) => {
                    _mm512_storeu_si512(ap.add($h * D + t0) as *mut _, $al);
                    _mm512_storeu_si512(ap.add($h * D + t0 + 8) as *mut _, $ah);
                };
            }
            st!(0, a0l, a0h);
            st!(1, a1l, a1h);
            st!(2, a2l, a2h);
            st!(3, a3l, a3h);
            st!(4, a4l, a4h);
            st!(5, a5l, a5h);
            st!(6, a6l, a6h);
            st!(7, a7l, a7h);
        }
        j0 = j1;
    }
}

/// AVX2 kernel for [`bridge_chunk_h`]: 4-lane `u64` accumulation via `vpmuludq` + `vpaddq` tiled
/// as 16 coefficients (4 YMMs) x 3+3+2 halves (12 YMM accumulators peak), cutting `e64` broadcasts
/// 4x (32 vs 128 per column) with zero spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bridge_chunk_h_avx2(f_i: &[[u8; D]], e64: &[[u64; 8]], acc: &mut [[u64; D]; 8]) {
    use core::arch::x86_64::{
        __m128i, _mm256_add_epi64, _mm256_cvtepu8_epi64, _mm256_loadu_si256, _mm256_mul_epu32,
        _mm256_set1_epi64x, _mm256_storeu_si256, _mm_loadu_si128, _mm_srli_si128,
    };
    const JB: usize = 128;
    let n = f_i.len();
    assert!(e64.len() >= n);
    let fp = f_i.as_ptr() as *const u8;
    let ep = e64.as_ptr() as *const u64;
    let ap = acc.as_mut_ptr() as *mut u64;
    let mut j0 = 0usize;
    while j0 < n {
        let j1 = (j0 + JB).min(n);
        for t0 in (0..D).step_by(16) {
            macro_rules! ld4 {
                ($h:expr) => {
                    (
                        _mm256_loadu_si256(ap.add($h * D + t0) as *const _),
                        _mm256_loadu_si256(ap.add($h * D + t0 + 4) as *const _),
                        _mm256_loadu_si256(ap.add($h * D + t0 + 8) as *const _),
                        _mm256_loadu_si256(ap.add($h * D + t0 + 12) as *const _),
                    )
                };
            }
            macro_rules! st4 {
                ($h:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr) => {
                    _mm256_storeu_si256(ap.add($h * D + t0) as *mut _, $x0);
                    _mm256_storeu_si256(ap.add($h * D + t0 + 4) as *mut _, $x1);
                    _mm256_storeu_si256(ap.add($h * D + t0 + 8) as *mut _, $x2);
                    _mm256_storeu_si256(ap.add($h * D + t0 + 12) as *mut _, $x3);
                };
            }
            macro_rules! run_h3 {
                ($h0:expr, $h1:expr, $h2:expr) => {{
                    let (mut a0, mut a1, mut a2, mut a3) = ld4!($h0);
                    let (mut b0, mut b1, mut b2, mut b3) = ld4!($h1);
                    let (mut c0, mut c1, mut c2, mut c3) = ld4!($h2);
                    for j in j0..j1 {
                        let fb = _mm_loadu_si128(fp.add(j * D + t0) as *const __m128i);
                        let ej = ep.add(8 * j);
                        let eh0 = _mm256_set1_epi64x(*ej.add($h0) as i64);
                        let eh1 = _mm256_set1_epi64x(*ej.add($h1) as i64);
                        let eh2 = _mm256_set1_epi64x(*ej.add($h2) as i64);
                        let f0 = _mm256_cvtepu8_epi64(fb);
                        a0 = _mm256_add_epi64(a0, _mm256_mul_epu32(f0, eh0));
                        b0 = _mm256_add_epi64(b0, _mm256_mul_epu32(f0, eh1));
                        c0 = _mm256_add_epi64(c0, _mm256_mul_epu32(f0, eh2));
                        let f1 = _mm256_cvtepu8_epi64(_mm_srli_si128::<4>(fb));
                        a1 = _mm256_add_epi64(a1, _mm256_mul_epu32(f1, eh0));
                        b1 = _mm256_add_epi64(b1, _mm256_mul_epu32(f1, eh1));
                        c1 = _mm256_add_epi64(c1, _mm256_mul_epu32(f1, eh2));
                        let f2 = _mm256_cvtepu8_epi64(_mm_srli_si128::<8>(fb));
                        a2 = _mm256_add_epi64(a2, _mm256_mul_epu32(f2, eh0));
                        b2 = _mm256_add_epi64(b2, _mm256_mul_epu32(f2, eh1));
                        c2 = _mm256_add_epi64(c2, _mm256_mul_epu32(f2, eh2));
                        let f3 = _mm256_cvtepu8_epi64(_mm_srli_si128::<12>(fb));
                        a3 = _mm256_add_epi64(a3, _mm256_mul_epu32(f3, eh0));
                        b3 = _mm256_add_epi64(b3, _mm256_mul_epu32(f3, eh1));
                        c3 = _mm256_add_epi64(c3, _mm256_mul_epu32(f3, eh2));
                    }
                    st4!($h0, a0, a1, a2, a3);
                    st4!($h1, b0, b1, b2, b3);
                    st4!($h2, c0, c1, c2, c3);
                }};
            }
            run_h3!(0, 1, 2);
            run_h3!(3, 4, 5);
            {
                let (mut a0, mut a1, mut a2, mut a3) = ld4!(6);
                let (mut b0, mut b1, mut b2, mut b3) = ld4!(7);
                for j in j0..j1 {
                    let fb = _mm_loadu_si128(fp.add(j * D + t0) as *const __m128i);
                    let ej = ep.add(8 * j);
                    let eh0 = _mm256_set1_epi64x(*ej.add(6) as i64);
                    let eh1 = _mm256_set1_epi64x(*ej.add(7) as i64);
                    let f0 = _mm256_cvtepu8_epi64(fb);
                    a0 = _mm256_add_epi64(a0, _mm256_mul_epu32(f0, eh0));
                    b0 = _mm256_add_epi64(b0, _mm256_mul_epu32(f0, eh1));
                    let f1 = _mm256_cvtepu8_epi64(_mm_srli_si128::<4>(fb));
                    a1 = _mm256_add_epi64(a1, _mm256_mul_epu32(f1, eh0));
                    b1 = _mm256_add_epi64(b1, _mm256_mul_epu32(f1, eh1));
                    let f2 = _mm256_cvtepu8_epi64(_mm_srli_si128::<8>(fb));
                    a2 = _mm256_add_epi64(a2, _mm256_mul_epu32(f2, eh0));
                    b2 = _mm256_add_epi64(b2, _mm256_mul_epu32(f2, eh1));
                    let f3 = _mm256_cvtepu8_epi64(_mm_srli_si128::<12>(fb));
                    a3 = _mm256_add_epi64(a3, _mm256_mul_epu32(f3, eh0));
                    b3 = _mm256_add_epi64(b3, _mm256_mul_epu32(f3, eh1));
                }
                st4!(6, a0, a1, a2, a3);
                st4!(7, b0, b1, b2, b3);
            }
        }
        j0 = j1;
    }
}

/// NEON kernel for [`bridge_chunk_h`]: `acc[h][t] += sum_j e32[j][h] * f_i[j][t]` with
/// `umlal` (32 x 32 -> 64-bit). Columns are processed in blocks that stay in L1; within a block,
/// a tile of four coefficients `t` keeps all 16 accumulator registers (8 halves x 4 lanes) live.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn bridge_chunk_h_neon(f_i: &[[u8; D]], e32: &[[u32; 8]], acc: &mut [[u64; D]; 8]) {
    use core::arch::aarch64::*;
    const JB: usize = 128;
    let n = f_i.len();
    assert!(e32.len() >= n);
    let fp = f_i.as_ptr() as *const u8;
    let ep = e32.as_ptr() as *const u32;
    let ap = acc.as_mut_ptr() as *mut u64;
    let mut j0 = 0usize;
    while j0 < n {
        let j1 = (j0 + JB).min(n);
        for t0 in (0..D).step_by(4) {
            macro_rules! ld {
                ($h:expr) => {
                    (vld1q_u64(ap.add($h * D + t0)), vld1q_u64(ap.add($h * D + t0 + 2)))
                };
            }
            let (mut a0l, mut a0h) = ld!(0);
            let (mut a1l, mut a1h) = ld!(1);
            let (mut a2l, mut a2h) = ld!(2);
            let (mut a3l, mut a3h) = ld!(3);
            let (mut a4l, mut a4h) = ld!(4);
            let (mut a5l, mut a5h) = ld!(5);
            let (mut a6l, mut a6h) = ld!(6);
            let (mut a7l, mut a7h) = ld!(7);
            for j in j0..j1 {
                let fw = core::ptr::read_unaligned(fp.add(j * D + t0) as *const u32);
                let f16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(fw)));
                let fv = vmovl_u16(vget_low_u16(f16));
                let flo = vget_low_u32(fv);
                let e0 = vld1q_u32(ep.add(8 * j));
                let e1 = vld1q_u32(ep.add(8 * j + 4));
                a0l = vmlal_laneq_u32::<0>(a0l, flo, e0);
                a0h = vmlal_high_laneq_u32::<0>(a0h, fv, e0);
                a1l = vmlal_laneq_u32::<1>(a1l, flo, e0);
                a1h = vmlal_high_laneq_u32::<1>(a1h, fv, e0);
                a2l = vmlal_laneq_u32::<2>(a2l, flo, e0);
                a2h = vmlal_high_laneq_u32::<2>(a2h, fv, e0);
                a3l = vmlal_laneq_u32::<3>(a3l, flo, e0);
                a3h = vmlal_high_laneq_u32::<3>(a3h, fv, e0);
                a4l = vmlal_laneq_u32::<0>(a4l, flo, e1);
                a4h = vmlal_high_laneq_u32::<0>(a4h, fv, e1);
                a5l = vmlal_laneq_u32::<1>(a5l, flo, e1);
                a5h = vmlal_high_laneq_u32::<1>(a5h, fv, e1);
                a6l = vmlal_laneq_u32::<2>(a6l, flo, e1);
                a6h = vmlal_high_laneq_u32::<2>(a6h, fv, e1);
                a7l = vmlal_laneq_u32::<3>(a7l, flo, e1);
                a7h = vmlal_high_laneq_u32::<3>(a7h, fv, e1);
            }
            macro_rules! st {
                ($h:expr, $l:expr, $hh:expr) => {
                    vst1q_u64(ap.add($h * D + t0), $l);
                    vst1q_u64(ap.add($h * D + t0 + 2), $hh);
                };
            }
            st!(0, a0l, a0h);
            st!(1, a1l, a1h);
            st!(2, a2l, a2h);
            st!(3, a3l, a3h);
            st!(4, a4l, a4h);
            st!(5, a5l, a5h);
            st!(6, a6l, a6h);
            st!(7, a7l, a7h);
        }
        j0 = j1;
    }
}

/// Bit-oriented four-component chunk inner products `w[c][i] = <b_i, bins[c]>` directly from
/// column-major `u64` masks `col_masks[j * r + i]` using 16 KiB 4-bit Four Russians tables and
/// SIMD lane accumulation.
pub(crate) fn compute_four_chunk_inner_products_col_masks_par(
    col_masks: &[u64],
    m: usize,
    r: usize,
    bins: &[Vec<Rq>; 4],
    threads: usize,
) -> [Vec<Rq>; 4] {
    use crate::ring::reduce_u128;

    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let mut ws = [
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
        vec![Rq::zero(); r],
    ];
    if r == 0 || m == 0 {
        return ws;
    }

    let workers = threads.max(1).min(m);
    let run_range = |j_lo: usize, j_hi: usize| -> [Vec<[F; D]>; 4] {
        let mut out = [
            vec![[F::ZERO; D]; r],
            vec![[F::ZERO; D]; r],
            vec![[F::ZERO; D]; r],
            vec![[F::ZERO; D]; r],
        ];
        let mut t_lo = vec![[0u32; 2 * D]; 16];
        let mut t_hi = vec![[0u32; 2 * D]; 16];
        let t_lo_arr: &mut [[u32; 2 * D]; 16] = t_lo.as_mut_slice().try_into().unwrap();
        let t_hi_arr: &mut [[u32; 2 * D]; 16] = t_hi.as_mut_slice().try_into().unwrap();
        let mut row_lo = vec![[0u64; D]; r];
        let mut row_hi = vec![[0u64; D]; r];

        for c in 0..4 {
            for i in 0..r {
                row_lo[i] = [0u64; D];
                row_hi[i] = [0u64; D];
            }
            let bin_c = &bins[c];
            for j in j_lo..j_hi {
                let col_slice = &col_masks[j * r..(j + 1) * r];
                if col_slice.iter().all(|&w| w == 0) {
                    continue;
                }
                greyhound::build_nibble_tables(&bin_c[j], t_lo_arr, t_hi_arr);
                greyhound::acc_col_bit_masks(col_slice, t_lo_arr, t_hi_arr, &mut row_lo, &mut row_hi);
            }
            for i in 0..r {
                for k in 0..D {
                    let combined = (row_lo[i][k] as u128) + ((row_hi[i][k] as u128) << 32);
                    out[c][i][k] = reduce_u128(combined);
                }
            }
        }
        out
    };

    if workers <= 1 {
        let part = run_range(0, m);
        for c in 0..4 {
            for i in 0..r {
                ws[c][i] = Rq(part[c][i]);
            }
        }
    } else {
        let mut acc = [
            vec![[F::ZERO; D]; r],
            vec![[F::ZERO; D]; r],
            vec![[F::ZERO; D]; r],
            vec![[F::ZERO; D]; r],
        ];
        let partials = crate::pool::par_map_range(workers, m, run_range);
        for part in partials {
            for c in 0..4 {
                for i in 0..r {
                    for k in 0..D {
                        acc[c][i][k] = acc[c][i][k].add(part[c][i][k]);
                    }
                }
            }
        }
        for c in 0..4 {
            for i in 0..r {
                ws[c][i] = Rq(acc[c][i]);
            }
        }
    }
    ws
}

/// Bit-oriented four-component chunk inner products `w[c][i] = <b_i, bins[c]>` for binary
/// witnesses (`b_i in {0, 1}^{m * D}`). Uses column-major `u64` masks and 16 KiB 4-bit Four
/// Russians negacyclic tables built once per `(c, j)` and shared across all `r` chunks.
pub(crate) fn compute_four_chunk_inner_products_bits_par(
    f_bits: &[[u8; D]],
    m: usize,
    r: usize,
    bins: &[Vec<Rq>; 4],
    threads: usize,
) -> [Vec<Rq>; 4] {
    if r == 0 || m == 0 {
        return [
            vec![Rq::zero(); r],
            vec![Rq::zero(); r],
            vec![Rq::zero(); r],
            vec![Rq::zero(); r],
        ];
    }

    let workers = threads.max(1).min(m);
    let mut col_masks = vec![0u64; m * r];
    if workers <= 1 || m * r < 4096 {
        for j_base in (0..m).step_by(16) {
            let j_end = (j_base + 16).min(m);
            for i in 0..r {
                let f_base = i * m;
                for j in j_base..j_end {
                    let poly = &f_bits[f_base + j];
                    let mut mask = 0u64;
                    for k in 0..D {
                        mask |= ((poly[k] & 1) as u64) << k;
                    }
                    col_masks[j * r + i] = mask;
                }
            }
        }
    } else {
        let cols_per = m.div_ceil(workers);
        crate::pool::par_chunks_mut(workers, &mut col_masks, cols_per * r, |tid, dst_chunk| {
            let j_lo = tid * cols_per;
            let cols = dst_chunk.len() / r;
            for off_base in (0..cols).step_by(16) {
                let off_end = (off_base + 16).min(cols);
                for i in 0..r {
                    let f_base = i * m + j_lo;
                    for off in off_base..off_end {
                        let poly = &f_bits[f_base + off];
                        let mut mask = 0u64;
                        for k in 0..D {
                            mask |= ((poly[k] & 1) as u64) << k;
                        }
                        dst_chunk[off * r + i] = mask;
                    }
                }
            }
        });
    }

    compute_four_chunk_inner_products_col_masks_par(&col_masks, m, r, bins, threads)
}

/// Combine `bins[0..4]` into `bin_comb = bins[0] + sum_{c=1}^3 gammas[c-1] * bins[c]`
/// in parallel across `j in 0..m`.
pub(crate) fn combine_four_bins_par(bins: &[Vec<Rq>; 4], gammas: &[Rq; 3], threads: usize) -> Vec<Rq> {
    let m = bins[0].len();
    let mut out = vec![Rq::zero(); m];
    if m == 0 {
        return out;
    }
    let workers = threads.max(1).min(m);
    let chunk_m = m.div_ceil(workers);
    crate::pool::par_chunks_mut(workers, &mut out, chunk_m, |idx, out_slice| {
        let lo = idx * chunk_m;
        for (off, slot) in out_slice.iter_mut().enumerate() {
            let j = lo + off;
            let mut acc = bins[0][j].0;
            gammas[0].mac_into(&bins[1][j], &mut acc);
            gammas[1].mac_into(&bins[2][j], &mut acc);
            gammas[2].mac_into(&bins[3][j], &mut acc);
            *slot = Rq(acc);
        }
    });
    out
}

/// Combine `ws[0..4]` into `w_comb[i] = ws[0][i] + sum_{c=1}^3 gammas[c-1] * ws[c][i]`.
pub(crate) fn combine_four_ws(ws: &[Vec<Rq>; 4], gammas: &[Rq; 3]) -> Vec<Rq> {
    let r = ws[0].len();
    let mut out = Vec::with_capacity(r);
    for i in 0..r {
        let mut acc = ws[0][i].0;
        gammas[0].mac_into(&ws[1][i], &mut acc);
        gammas[1].mac_into(&ws[2][i], &mut acc);
        gammas[2].mac_into(&ws[3][i], &mut acc);
        out.push(Rq(acc));
    }
    out
}

/// Flatten `&[[u8; D]]` into a contiguous byte slice without copying.
#[inline]
fn packed_as_flat_bytes(f: &[[u8; D]]) -> &[u8] {
    // SAFETY: `[u8; D]` has alignment 1 and size `D` with no padding, so a slice of `f.len()`
    // elements is layout-identical to a byte slice of length `f.len() * D`.
    unsafe { core::slice::from_raw_parts(f.as_ptr() as *const u8, f.len() * D) }
}

/// Prove that the crop `rect` of committed image `f` (with commitment `(u, t)`) equals `w`,
/// using a single pass over `F_{q^4}` and the default thread count.
pub fn prove_crop(
    params: &greyhound::Params,
    f: &[[u8; D]],
    u: &[Rq],
    t: &[Vec<Rq>],
    rect: &CropRect,
) -> CropProof {
    let (proof, _) = prove_crop_with_timings(params, f, u, t, rect, default_threads());
    proof
}

/// Prove the crop relation over `F_{q^4}` with explicit thread count, returning
/// `(CropProof, ProveTimings)` split across sum-check, field-to-ring bridge + batching, and the
/// single Greyhound opening.
pub fn prove_crop_with_timings(
    params: &greyhound::Params,
    f: &[[u8; D]],
    u: &[Rq],
    t: &[Vec<Rq>],
    rect: &CropRect,
    threads: usize,
) -> (CropProof, ProveTimings) {
    let total_t0 = Instant::now();
    let (ell_v, ell_w) =
        validate_geometry(params, rect).expect("invalid params or crop geometry");
    assert_eq!(f.len(), params.m * params.r, "packed witness length must equal m * r");
    assert_eq!(u.len(), params.kappa2, "u length must equal kappa2");
    assert_eq!(t.len(), params.r, "t length must equal r");
    assert!(t.iter().all(|ti| ti.len() == params.kappa), "each t_i length must equal kappa");

    let threads = threads.max(1);
    let w_pub = extract_crop_from_packed(f, rect);
    let w_digest = hash_w_pub(&w_pub, threads);
    let mut tr = init_transcript_with_digest(params, u, rect, &w_digest, ell_v, ell_w);

    // Phase 1: Single output zero-check challenge `tau in F_{q^4}^{ell_w}` and single-pass
    // sparse/lazy degree-2 sum-check over `F_{q^4}`.
    let sc_t0 = Instant::now();
    let tau = tr.challenge_vec_fq4(b"tau_w", ell_w);
    let sel = StridedSelection {
        in_start: (rect.y0 * rect.img_w + rect.x0) * rect.channels,
        in_stride: rect.img_w * rect.channels,
        row_len: rect.crop_w * rect.channels,
        num_rows: rect.crop_h,
    };
    let f_bytes = packed_as_flat_bytes(f);

    let (sc_proof, rho, _final_evals, peak_table_bytes) =
        prove_selection_u8_single_ext(sel, &tau, f_bytes, ell_v, &mut tr, threads);
    let sumcheck_s = sc_t0.elapsed().as_secs_f64();

    // Phase 2: Parallel `F_{q^4}` field-to-ring bridge, single-pass chunk inner products for all
    // four base-ring components, and ring batching into one Greyhound opening.
    let br_t0 = Instant::now();
    let (_bout, bins) = build_ring_eval_vectors_fq4_par(&rho, params.m, params.r, threads);
    let w_evals =
        compute_four_chunk_inner_products_par(f, params.m, params.r, &bins, threads);

    // Bind `t` and all four `w_evals` vectors into the transcript before drawing batching challenges.
    for t_i in t {
        for elem in t_i {
            absorb_rq(&mut tr, elem);
        }
    }
    for comp in &w_evals {
        for elem in comp {
            absorb_rq(&mut tr, elem);
        }
    }

    let gammas = [
        challenge_rq(&mut tr, b"batch-gamma-1"),
        challenge_rq(&mut tr, b"batch-gamma-2"),
        challenge_rq(&mut tr, b"batch-gamma-3"),
    ];
    let bout_scalar = challenge_rq(&mut tr, b"batch-bout-bind");

    let bin_comb = combine_four_bins_par(&bins, &gammas, threads);
    let w_comb = combine_four_ws(&w_evals, &gammas);
    let mut w_sum = Rq::zero();
    for wi in &w_comb {
        w_sum = w_sum.add(wi);
    }
    let bout_comb = vec![bout_scalar; params.r];
    let y_comb = bout_scalar.mul(&w_sum);
    let bridge_s = br_t0.elapsed().as_secs_f64();

    // Phase 3: Single unmodified Greyhound opening over the batched base-ring claim.
    let op_t0 = Instant::now();
    let opening = greyhound::prove_with_threads(
        params,
        u,
        f,
        t,
        &bout_comb,
        &bin_comb,
        &y_comb,
        threads,
    );
    debug_assert!(opening.w == w_comb, "batched w_comb must equal <f_i, bin_comb>");
    let opening_s = op_t0.elapsed().as_secs_f64();
    let total_s = total_t0.elapsed().as_secs_f64();

    (
        CropProof { sumcheck: sc_proof, t: opening.t, w_evals, z: opening.z },
        ProveTimings { sumcheck_s, bridge_s, opening_s, total_s, peak_table_bytes },
    )
}

/// Verify an end-to-end crop proof using the default thread count.
pub fn verify_crop(
    params: &greyhound::Params,
    u: &[Rq],
    rect: &CropRect,
    w: &[u8],
    proof: &CropProof,
) -> bool {
    verify_crop_with_threads(params, u, rect, w, proof, default_threads())
}

/// Verify an end-to-end crop proof using at most `threads` worker threads, re-deriving every
/// challenge, evaluation target, and ring vector strictly from public inputs and the proof.
pub fn verify_crop_with_threads(
    params: &greyhound::Params,
    u: &[Rq],
    rect: &CropRect,
    w: &[u8],
    proof: &CropProof,
    threads: usize,
) -> bool {
    verify_crop_with_timings(params, u, rect, w, proof, threads).0
}

/// Verify an end-to-end crop proof over `F_{q^4}` and return `(ok, VerifyTimings)` split across
/// `hash_w_s`, `eval_w_s`, `selection_s`, and `opening_verify_s`.
pub fn verify_crop_with_timings(
    params: &greyhound::Params,
    u: &[Rq],
    rect: &CropRect,
    w: &[u8],
    proof: &CropProof,
    threads: usize,
) -> (bool, VerifyTimings) {
    let total_t0 = Instant::now();
    let mut timings = VerifyTimings::default();

    let Some((ell_v, ell_w)) = validate_geometry(params, rect) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let Some(m_w) = rect.output_len() else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };

    // 1. Structural and canonicality checks on all received inputs and proof arrays.
    if w.len() != m_w
        || u.len() != params.kappa2
        || proof.t.len() != params.r
        || proof.t.iter().any(|ti| ti.len() != params.kappa)
        || proof.w_evals.iter().any(|comp| comp.len() != params.r)
        || proof.z.len() != params.m
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    if !u.iter().all(is_canonical_rq)
        || !proof.t.iter().all(|ti| ti.iter().all(is_canonical_rq))
        || !proof.w_evals.iter().all(|comp| comp.iter().all(is_canonical_rq))
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    // 2. Hash `w` and initialize the transcript with every public input.
    let threads = threads.max(1);
    let hash_t0 = Instant::now();
    let w_digest = hash_w_pub(w, threads);
    timings.hash_w_s = hash_t0.elapsed().as_secs_f64();
    let mut tr = init_transcript_with_digest(params, u, rect, &w_digest, ell_v, ell_w);

    // 3. Zero-check seed `tau in F_{q^4}^{ell_w}` and single-pass multithreaded MLE `w~(tau)`.
    let tau = tr.challenge_vec_fq4(b"tau_w", ell_w);
    let eval_w_t0 = Instant::now();
    let w_eval_claim = eval_mle_u8_par(w, &tau, threads);
    timings.eval_w_s = eval_w_t0.elapsed().as_secs_f64();
    if proof.sumcheck.claim != w_eval_claim {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    // 4. Verify single-pass sum-check over `F_{q^4}`.
    let Some((expected_final, rho)) = verify_sumcheck_ext(&proof.sumcheck, ell_v, &mut tr) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };

    // 5. Evaluate `T~(tau, rho)` over `F_{q^4}` in `O(m_w)` multithreaded work.
    let sel_t0 = Instant::now();
    let q_t_eval = eval_crop_transpose_bilinear_par(rect, &tau, &rho, threads);
    timings.selection_s = sel_t0.elapsed().as_secs_f64();

    // 6. Bridge vectors, constant-term check, ring batching, and single Greyhound opening verify.
    let open_t0 = Instant::now();
    if q_t_eval.is_zero() {
        timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    let y_v_req = expected_final.mul(q_t_eval.inv());

    let (bout, bins) = build_ring_eval_vectors_fq4_par(&rho, params.m, params.r, threads);
    let mut y_ring = Rq4::zero();
    for i in 0..params.r {
        let w_i = Rq4 {
            c: [
                proof.w_evals[0][i],
                proof.w_evals[1][i],
                proof.w_evals[2][i],
                proof.w_evals[3][i],
            ],
        };
        y_ring = y_ring.add(&w_i.scale_fq4(bout[i]));
    }
    if !check_constant_term_fq4(&y_ring, y_v_req) {
        timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    for t_i in &proof.t {
        for elem in t_i {
            absorb_rq(&mut tr, elem);
        }
    }
    for comp in &proof.w_evals {
        for elem in comp {
            absorb_rq(&mut tr, elem);
        }
    }

    let gammas = [
        challenge_rq(&mut tr, b"batch-gamma-1"),
        challenge_rq(&mut tr, b"batch-gamma-2"),
        challenge_rq(&mut tr, b"batch-gamma-3"),
    ];
    let bout_scalar = challenge_rq(&mut tr, b"batch-bout-bind");

    let bin_comb = combine_four_bins_par(&bins, &gammas, threads);
    let w_comb = combine_four_ws(&proof.w_evals, &gammas);
    let mut w_sum = Rq::zero();
    for wi in &w_comb {
        w_sum = w_sum.add(wi);
    }
    let bout_comb = vec![bout_scalar; params.r];
    let y_comb = bout_scalar.mul(&w_sum);

    let opening = greyhound::Proof { t: proof.t.clone(), w: w_comb, z: proof.z.clone() };
    let ok =
        greyhound::verify_with_threads(params, u, &bout_comb, &bin_comb, &y_comb, &opening, threads);
    timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
    timings.total_s = total_t0.elapsed().as_secs_f64();
    (ok, timings)
}

/// Remainder commitment, cubic range sum-check (`SC2`), and opening payload for non-crop edits
/// (`divisor > 1`).
#[derive(Clone)]
pub struct RemainderProofPart {
    /// Editor's outer commitment `u_rem` to compact remainder bit-planes (bound into the
    /// transcript before any sum-check seed is drawn).
    pub u_rem: Vec<Rq>,
    /// Degree-3 fused range-and-Booleanity sum-check proof over `F_{q^4}`; `sc2.claim` is aliased
    /// directly as `rem_eval` inside `SC1`.
    pub sc2: CubicSumcheckProof4,
    /// Prover-supplied bit-plane evaluations `nu_bits[l] = b_l~(sigma_rem)` in `F_{q^4}`
    /// (absorbed into the transcript before squeezing `eta_fold`).
    pub nu_bits: Vec<Fq4>,
    /// Inner commitments `t_rem` (`r_rem` chunks of `kappa_rem` ring elements).
    pub t_rem: Vec<Vec<Rq>>,
    /// Four base-ring chunk inner-product vectors `w_evals_rem[c][i] = <b_rem_i, bin_rem_c>`.
    pub w_evals_rem: [Vec<Rq>; 4],
    /// Folded signed-integer response `z_rem` for the single batched `greyhound` opening on `u_rem`.
    pub z_rem: Vec<[i64; D]>,
}

/// Uncompressed non-interactive proof over `F_{q^4}` for any of the four canonical edits
/// (`Crop`, `Grayscale`, `BoxBlur`, `Resize`).
#[derive(Clone)]
pub struct EditProof {
    /// Degree-2 edit-projection sum-check proof (`SC1`) over `F_{q^4}`.
    pub sc1: SumcheckProof4,
    /// Camera inner commitments `t_v` (`r_v` chunks of `kappa_v` ring elements).
    pub t_v: Vec<Vec<Rq>>,
    /// Four base-ring chunk inner-product vectors `w_evals_v[c][i] = <f_i, bin_v_c>`.
    pub w_evals_v: [Vec<Rq>; 4],
    /// Folded signed-integer response `z_v` for the single batched `greyhound` opening on `u_v`.
    pub z_v: Vec<[i64; D]>,
    /// Remainder commitment, cubic range sum-check, and opening (`None` when `divisor == 1`).
    pub rem: Option<RemainderProofPart>,
}

/// Serialized byte-size breakdown of an `EditProof`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditProofSize {
    pub sc1_bytes: usize,
    pub v_t_bytes: usize,
    pub v_w_bytes: usize,
    pub v_z_bytes: usize,
    pub v_z_bits_per_coeff: usize,
    pub rem_u_bytes: usize,
    pub rem_sc2_bytes: usize,
    pub rem_t_bytes: usize,
    pub rem_w_bytes: usize,
    pub rem_z_bytes: usize,
    pub rem_z_bits_per_coeff: usize,
    pub rem_total_bytes: usize,
    pub total_bytes: usize,
}

/// Detailed wall-clock prover timing split (in seconds) for `prove_edit_with_timings`.
#[derive(Clone, Copy, Debug)]
pub struct EditProveTimings {
    pub rem_commit_s: f64,
    pub rem_pack_s: f64,
    pub rem_inner_s: f64,
    pub rem_outer_s: f64,
    pub sc2_s: f64,
    pub sc1_s: f64,
    pub bridge_s: f64,
    pub opening_s: f64,
    pub total_s: f64,
    pub peak_table_bytes: usize,
    pub sc1_peak_bytes: usize,
    pub sc2_peak_bytes: usize,
}

/// Detailed wall-clock verifier timing split (in seconds) for `verify_edit_with_timings`.
#[derive(Clone, Copy, Debug, Default)]
pub struct EditVerifyTimings {
    pub hash_w_s: f64,
    pub eval_w_s: f64,
    pub sc2_verify_s: f64,
    pub selection_s: f64,
    pub opening_verify_s: f64,
    pub total_s: f64,
}

fn bit_packed_z_bytes(z: &[[i64; D]]) -> (usize, usize) {
    let (max_abs, _) = greyhound::z_norms(z);
    let alphabet = 2u128 * (max_abs as u128) + 1;
    let bits_per_coeff = (128 - (alphabet - 1).leading_zeros()) as usize;
    let total_bits = z.len() * D * bits_per_coeff;
    (total_bits.div_ceil(8), bits_per_coeff)
}

/// Compute the serialized byte-size breakdown of an `EditProof`.
pub fn edit_proof_size_breakdown(proof: &EditProof) -> EditProofSize {
    let sc1_bytes = Fq4::BYTE_LEN + proof.sc1.round_polys.len() * (2 * Fq4::BYTE_LEN);
    let v_t_elts: usize = proof.t_v.iter().map(Vec::len).sum();
    let v_t_bytes = v_t_elts * D * 8;
    let v_w_elts: usize = proof.w_evals_v.iter().map(Vec::len).sum();
    let v_w_bytes = v_w_elts * D * 8;
    let (v_z_bytes, v_z_bits_per_coeff) = bit_packed_z_bytes(&proof.z_v);

    let (rem_u_bytes, rem_sc2_bytes, rem_t_bytes, rem_w_bytes, rem_z_bytes, rem_z_bits_per_coeff) =
        if let Some(rem) = &proof.rem {
            let u_b = rem.u_rem.len() * D * 8;
            let sc2_b = Fq4::BYTE_LEN
                + rem.sc2.round_polys.len() * (3 * Fq4::BYTE_LEN)
                + rem.nu_bits.len() * Fq4::BYTE_LEN;
            let t_b: usize = rem.t_rem.iter().map(Vec::len).sum::<usize>() * D * 8;
            let w_b: usize = rem.w_evals_rem.iter().map(Vec::len).sum::<usize>() * D * 8;
            let (z_b, z_bits) = bit_packed_z_bytes(&rem.z_rem);
            (u_b, sc2_b, t_b, w_b, z_b, z_bits)
        } else {
            (0, 0, 0, 0, 0, 0)
        };
    let rem_total_bytes = rem_u_bytes + rem_sc2_bytes + rem_t_bytes + rem_w_bytes + rem_z_bytes;
    let total_bytes = sc1_bytes + v_t_bytes + v_w_bytes + v_z_bytes + rem_total_bytes;

    EditProofSize {
        sc1_bytes,
        v_t_bytes,
        v_w_bytes,
        v_z_bytes,
        v_z_bits_per_coeff,
        rem_u_bytes,
        rem_sc2_bytes,
        rem_t_bytes,
        rem_w_bytes,
        rem_z_bytes,
        rem_z_bits_per_coeff,
        rem_total_bytes,
        total_bytes,
    }
}

/// Total serialized proof size in bytes for an `EditProof`.
pub fn edit_proof_bytes(proof: &EditProof) -> usize {
    edit_proof_size_breakdown(proof).total_bytes
}

/// Deterministic SHAKE256 32-byte digest of every serialized field of an `EditProof`.
pub fn edit_proof_digest(proof: &EditProof) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-edit-proof-digest-fq4-v2");
    xof.absorb(&proof.sc1.claim.to_bytes());
    xof.absorb(&(proof.sc1.round_polys.len() as u64).to_le_bytes());
    for poly in &proof.sc1.round_polys {
        xof.absorb(&poly[0].to_bytes());
        xof.absorb(&poly[1].to_bytes());
    }
    xof.absorb(&(proof.t_v.len() as u64).to_le_bytes());
    for ti in &proof.t_v {
        xof.absorb(&(ti.len() as u64).to_le_bytes());
        for elem in ti {
            for c in &elem.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
    }
    for comp in &proof.w_evals_v {
        xof.absorb(&(comp.len() as u64).to_le_bytes());
        for elem in comp {
            for c in &elem.0 {
                xof.absorb(&c.0.to_le_bytes());
            }
        }
    }
    xof.absorb(&(proof.z_v.len() as u64).to_le_bytes());
    for poly in &proof.z_v {
        for &coeff in poly {
            xof.absorb(&coeff.to_le_bytes());
        }
    }
    match &proof.rem {
        None => xof.absorb(&[0u8]),
        Some(rem) => {
            xof.absorb(&[1u8]);
            xof.absorb(&(rem.u_rem.len() as u64).to_le_bytes());
            for elem in &rem.u_rem {
                for c in &elem.0 {
                    xof.absorb(&c.0.to_le_bytes());
                }
            }
            xof.absorb(&rem.sc2.claim.to_bytes());
            xof.absorb(&(rem.sc2.round_polys.len() as u64).to_le_bytes());
            for poly in &rem.sc2.round_polys {
                for eval in poly {
                    xof.absorb(&eval.to_bytes());
                }
            }
            xof.absorb(&(rem.nu_bits.len() as u64).to_le_bytes());
            for nu in &rem.nu_bits {
                xof.absorb(&nu.to_bytes());
            }
            xof.absorb(&(rem.t_rem.len() as u64).to_le_bytes());
            for ti in &rem.t_rem {
                xof.absorb(&(ti.len() as u64).to_le_bytes());
                for elem in ti {
                    for c in &elem.0 {
                        xof.absorb(&c.0.to_le_bytes());
                    }
                }
            }
            for comp in &rem.w_evals_rem {
                xof.absorb(&(comp.len() as u64).to_le_bytes());
                for elem in comp {
                    for c in &elem.0 {
                        xof.absorb(&c.0.to_le_bytes());
                    }
                }
            }
            xof.absorb(&(rem.z_rem.len() as u64).to_le_bytes());
            for poly in &rem.z_rem {
                for &coeff in poly {
                    xof.absorb(&coeff.to_le_bytes());
                }
            }
        }
    }
    let mut out = [0u8; 32];
    xof.squeeze(&mut out);
    out
}

/// Choose bridge-compatible camera `greyhound::Params` for an `EditDesc`'s input image.
pub fn default_params_for_edit(
    desc: &EditDesc,
    kappa: usize,
    kappa2: usize,
    seed_a: u64,
    seed_b: u64,
) -> greyhound::Params {
    assert!(desc.is_valid(), "invalid edit descriptor");
    let n_v = desc.input_len().unwrap();
    let n_ring = n_v.div_ceil(D);
    let m_sqrt = ((n_ring as f64).sqrt().ceil() as usize).max(1).next_power_of_two();
    let m_cap_r = n_ring.div_ceil(172).max(1).next_power_of_two();
    let m = m_sqrt.max(m_cap_r);
    let r = n_ring.div_ceil(m);
    let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(m, r);
    greyhound::Params { kappa, kappa2, m, r, seed_a, seed_b, beta_sq, linf_cap }
}

/// Choose compact per-plane remainder `greyhound::Params` for a non-crop `EditDesc` (or `None`
/// for `divisor == 1`), under the given arbitrary-commitment rank profile `(kappa, kappa2)`.
pub fn default_rem_params_for_edit(
    desc: &EditDesc,
    kappa: usize,
    kappa2: usize,
    seed_a: u64,
    seed_b: u64,
) -> Option<greyhound::Params> {
    assert!(desc.is_valid(), "invalid edit descriptor");
    if desc.divisor() <= 1 {
        return None;
    }
    let m_w = desc.output_len().unwrap();
    let (pr, _r_plane) = default_rem_params(m_w, desc.divisor(), kappa, kappa2, seed_a, seed_b);
    Some(pr)
}

/// Validated `(ell_v, ell_w, r_plane)` for an edit descriptor and its commitment parameters.
pub(crate) fn validate_edit_geometry(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    desc: &EditDesc,
) -> Option<(usize, usize, usize)> {
    if !desc.is_valid()
        || !params_v.m.is_power_of_two()
        || params_v.r == 0
        || params_v.kappa == 0
        || params_v.kappa2 == 0
        || params_v.linf_cap < 0
    {
        return None;
    }
    let n_v = desc.input_len()?;
    let m_w = desc.output_len()?;
    let n_cap = D.checked_mul(params_v.m)?.checked_mul(params_v.r)?;
    if n_v > n_cap {
        return None;
    }
    let ell_m_v = params_v.m.trailing_zeros() as usize;
    let ell_r_v = params_v.r.next_power_of_two().trailing_zeros() as usize;
    let ell_v = 6 + ell_m_v + ell_r_v;
    let base_ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

    if desc.divisor() == 1 {
        if params_rem.is_some() {
            return None;
        }
        if ell_v >= usize::BITS as usize || base_ell_w >= usize::BITS as usize {
            return None;
        }
        return Some((ell_v, base_ell_w, 0));
    }

    let pr = params_rem?;
    if !pr.m.is_power_of_two()
        || pr.r == 0
        || pr.kappa == 0
        || pr.kappa2 == 0
        || pr.linf_cap < 0
    {
        return None;
    }
    let l_planes = overlap_weights(desc.divisor()).len();
    let slots_per_chunk = D.checked_mul(pr.m)?;
    let r_plane = m_w.div_ceil(slots_per_chunk).max(1);
    if pr.r != l_planes.checked_mul(r_plane)? {
        return None;
    }
    let min_ell_rem =
        6 + (pr.m.trailing_zeros() as usize) + (r_plane.next_power_of_two().trailing_zeros() as usize);
    let ell_w = base_ell_w.max(min_ell_rem);
    if ell_v >= usize::BITS as usize || ell_w >= usize::BITS as usize {
        return None;
    }
    Some((ell_v, ell_w, r_plane))
}

fn absorb_params(tr: &mut Transcript, tag: &[u8], p: &greyhound::Params) {
    tr.absorb_bytes(b"params_tag", tag);
    tr.absorb_u64(b"kappa", p.kappa as u64);
    tr.absorb_u64(b"kappa2", p.kappa2 as u64);
    tr.absorb_u64(b"m", p.m as u64);
    tr.absorb_u64(b"r", p.r as u64);
    tr.absorb_u64(b"seed_a", p.seed_a);
    tr.absorb_u64(b"seed_b", p.seed_b);
    tr.absorb_bytes(b"beta_sq", &p.beta_sq.to_le_bytes());
    tr.absorb_bytes(b"linf_cap", &p.linf_cap.to_le_bytes());
}

pub(crate) fn absorb_edit_desc(tr: &mut Transcript, desc: &EditDesc) {
    match *desc {
        EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch } => {
            tr.absorb_u64(b"edit_kind", 0);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
            tr.absorb_u64(b"channels", channels as u64);
            tr.absorb_u64(b"x0", x0 as u64);
            tr.absorb_u64(b"y0", y0 as u64);
            tr.absorb_u64(b"cw", cw as u64);
            tr.absorb_u64(b"ch", ch as u64);
        }
        EditDesc::Grayscale { w_in, h_in } => {
            tr.absorb_u64(b"edit_kind", 1);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
        }
        EditDesc::BoxBlur { w_in, h_in, channels } => {
            tr.absorb_u64(b"edit_kind", 2);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
            tr.absorb_u64(b"channels", channels as u64);
        }
        EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
            tr.absorb_u64(b"edit_kind", 3);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
            tr.absorb_u64(b"channels", channels as u64);
            tr.absorb_u64(b"w_out", w_out as u64);
            tr.absorb_u64(b"h_out", h_out as u64);
        }
        EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, color } => {
            tr.absorb_u64(b"edit_kind", 4);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
            tr.absorb_u64(b"channels", channels as u64);
            tr.absorb_u64(b"x0", x0 as u64);
            tr.absorb_u64(b"y0", y0 as u64);
            tr.absorb_u64(b"rw", rw as u64);
            tr.absorb_u64(b"rh", rh as u64);
            tr.absorb_u64(b"color", color as u64);
        }
        EditDesc::CropRedact {
            w_in,
            h_in,
            channels,
            crop_x0,
            crop_y0,
            cw,
            ch,
            box_x0,
            box_y0,
            rw,
            rh,
            color,
        } => {
            tr.absorb_u64(b"edit_kind", 5);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
            tr.absorb_u64(b"channels", channels as u64);
            tr.absorb_u64(b"crop_x0", crop_x0 as u64);
            tr.absorb_u64(b"crop_y0", crop_y0 as u64);
            tr.absorb_u64(b"cw", cw as u64);
            tr.absorb_u64(b"ch", ch as u64);
            tr.absorb_u64(b"box_x0", box_x0 as u64);
            tr.absorb_u64(b"box_y0", box_y0 as u64);
            tr.absorb_u64(b"rw", rw as u64);
            tr.absorb_u64(b"rh", rh as u64);
            tr.absorb_u64(b"color", color as u64);
        }
        EditDesc::Downscale2x { w_in, h_in, channels } => {
            tr.absorb_u64(b"edit_kind", 6);
            tr.absorb_u64(b"w_in", w_in as u64);
            tr.absorb_u64(b"h_in", h_in as u64);
            tr.absorb_u64(b"channels", channels as u64);
        }
    }
    tr.absorb_u64(b"divisor", desc.divisor());
    tr.absorb_u64(b"shift", desc.shift());
}

pub(crate) fn hash_edit_w_pub(w: &[u8], threads: usize) -> [u8; 32] {
    shake256_tree_hash(EDIT_W_HASH_DOMAIN, w, threads)
}

pub(crate) fn init_edit_transcript(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    u_v: &[Rq],
    desc: &EditDesc,
    w_digest: &[u8; 32],
    ell_v: usize,
    ell_w: usize,
) -> Transcript {
    let mut tr = Transcript::new(EDIT_TRANSCRIPT_DOMAIN);
    absorb_params(&mut tr, b"v", params_v);
    if let Some(pr) = params_rem {
        tr.absorb_u64(b"has_rem", 1);
        absorb_params(&mut tr, b"rem", pr);
    } else {
        tr.absorb_u64(b"has_rem", 0);
    }
    absorb_edit_desc(&mut tr, desc);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    tr.absorb_u64(b"ext_degree", E2E_EXT_DEGREE as u64);
    tr.absorb_bytes(b"w_hash", w_digest);
    tr.absorb_u64(b"u_v_len", u_v.len() as u64);
    for elem in u_v {
        absorb_rq(&mut tr, elem);
    }
    tr
}

/// Prove any canonical edit (`Crop`, `Grayscale`, `BoxBlur`, `Resize`) over `F_{q^4}` using
/// uncompressed Greyhound openings and the ordered transcript schedule, returning
/// `(w_pub, EditProof)`.
pub fn prove_edit(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    desc: &EditDesc,
) -> (Vec<u8>, EditProof) {
    let (w_pub, proof, _) =
        prove_edit_with_timings(params_v, params_rem, f, u_v, t_v, desc, default_threads());
    (w_pub, proof)
}

/// Prove any canonical edit over `F_{q^4}` with explicit thread count, returning
/// `(w_pub, EditProof, EditProveTimings)`.
pub fn prove_edit_with_timings(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    desc: &EditDesc,
    threads: usize,
) -> (Vec<u8>, EditProof, EditProveTimings) {
    let total_t0 = Instant::now();
    let (ell_v, ell_w, r_plane) =
        validate_edit_geometry(params_v, params_rem, desc).expect("invalid edit geometry");
    assert_eq!(f.len(), params_v.m * params_v.r, "packed witness length must equal m * r");
    assert_eq!(u_v.len(), params_v.kappa2, "u_v length must equal kappa2");
    assert_eq!(t_v.len(), params_v.r, "t_v length must equal r");
    assert!(t_v.iter().all(|ti| ti.len() == params_v.kappa), "each t_v_i length must equal kappa");

    let threads = threads.max(1);
    let n_v = desc.input_len().unwrap();
    assert!(f.len() * D >= n_v, "packed witness capacity smaller than input image");
    let v_slice = &packed_as_flat_bytes(f)[..n_v];
    let (w_pub, rem_vals) = desc.apply_with_threads(v_slice, threads);

    let (proof, timings) = prove_edit_from_witness(
        params_v,
        params_rem,
        f,
        u_v,
        t_v,
        desc,
        &w_pub,
        rem_vals,
        None,
        ell_v,
        ell_w,
        r_plane,
        threads,
        total_t0,
    );
    (w_pub, proof, timings)
}

/// Internal prover entry point supporting explicit `custom_planes` override for negative
/// out-of-range forgery tests without duplicating protocol logic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_edit_from_witness(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    f: &[[u8; D]],
    u_v: &[Rq],
    t_v: &[Vec<Rq>],
    desc: &EditDesc,
    w_pub: &[u8],
    rem_vals: Vec<u64>,
    custom_planes: Option<Vec<Vec<u8>>>,
    ell_v: usize,
    ell_w: usize,
    r_plane: usize,
    threads: usize,
    total_t0: Instant,
) -> (EditProof, EditProveTimings) {
    let m_w = desc.output_len().unwrap();
    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    enum Sc2Planes {
        Packed(Vec<Vec<u64>>),
        Custom(Vec<Vec<u8>>),
    }

    enum RemWitness {
        PackedColMasks(Vec<u64>),
        ExplicitBytes(Vec<[u8; D]>, bool),
    }

    // Commit compact remainder bit-planes (when divisor > 1) BEFORE initializing sum-check seeds.
    let mut rem_commit_s = 0.0f64;
    let mut rem_pack_s = 0.0f64;
    let mut rem_inner_s = 0.0f64;
    let mut rem_outer_s = 0.0f64;
    let mut rem_commit_state = if divisor > 1 {
        let pr = params_rem.unwrap();
        let rc_t0 = Instant::now();
        let (rem_wit, sc2_planes) = if let Some(planes) = custom_planes {
            let all_bin = planes.iter().all(|pl| pl.iter().all(|&b| b <= 1));
            let b_rem = pack_compact_planes_from_bits(&planes, pr.m, r_plane);
            drop(rem_vals);
            (RemWitness::ExplicitBytes(b_rem, all_bin), Sc2Planes::Custom(planes))
        } else {
            let (packed_u64, rp) =
                pack_compact_bit_planes_u64_par(&rem_vals, divisor, pr.m, threads);
            assert_eq!(rp, r_plane);
            drop(rem_vals);
            let col_masks = build_col_masks_from_packed_planes(&packed_u64, pr.m, r_plane, threads);
            (RemWitness::PackedColMasks(col_masks), Sc2Planes::Packed(packed_u64))
        };
        rem_pack_s = rc_t0.elapsed().as_secs_f64();
        let (u_rem, t_rem) = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) => {
                let (u, t, in_s, out_s) =
                    greyhound::commit_bits_col_masks_ntt_with_timings(pr, col_masks, threads);
                rem_inner_s = in_s;
                rem_outer_s = out_s;
                (u, t)
            }
            RemWitness::ExplicitBytes(b_rem, true) => {
                let (u, t, in_s, out_s) =
                    greyhound::commit_bits_ntt_with_timings(pr, b_rem, threads);
                rem_inner_s = in_s;
                rem_outer_s = out_s;
                (u, t)
            }
            RemWitness::ExplicitBytes(b_rem, false) => {
                let comm_t0 = Instant::now();
                let (u, t) = greyhound::commit_ntt_with_threads(pr, b_rem, threads);
                rem_inner_s = comm_t0.elapsed().as_secs_f64();
                rem_outer_s = 0.0;
                (u, t)
            }
        };
        rem_commit_s = rc_t0.elapsed().as_secs_f64();
        Some((pr, rem_wit, Some(sc2_planes), u_rem, t_rem))
    } else {
        drop(rem_vals);
        None
    };

    // Transcript init + absorb u_rem BEFORE any sum-check challenge.
    let w_digest = hash_edit_w_pub(w_pub, threads);
    let mut tr = init_edit_transcript(params_v, params_rem, u_v, desc, &w_digest, ell_v, ell_w);
    if let Some((_, _, _, ref u_rem, _)) = rem_commit_state {
        tr.absorb_u64(b"u_rem_len", u_rem.len() as u64);
        for elem in u_rem {
            absorb_rq(&mut tr, elem);
        }
    }

    // Step 4a: Output zero-check point `rho_w in F_{q^4}^{ell_w}`.
    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);

    // Step 4c: Cubic fused range-and-Booleanity sum-check (`SC2`) when `divisor > 1`.
    let mut sc2_s = 0.0f64;
    let mut sc2_peak_bytes = 0usize;
    let mut peak_table_bytes = 0usize;
    let sc2_state = if let Some((pr, _, ref mut sc2_planes_opt, _, _)) = rem_commit_state {
        let sc2_t0 = Instant::now();
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let sc2_planes = sc2_planes_opt.take().unwrap();
        let (sc2_proof, sigma_rem, nu_bits, sc2_peak) = match &sc2_planes {
            Sc2Planes::Packed(packed) => prove_fused_range_cubic_packed_ext(
                packed,
                m_w,
                ell_w,
                &weights,
                &rho_w,
                &tau_w,
                gamma,
                beta_bit,
                &mut tr,
                threads,
            ),
            Sc2Planes::Custom(compact) => prove_fused_range_cubic_ext(
                compact,
                m_w,
                ell_w,
                &weights,
                &rho_w,
                &tau_w,
                gamma,
                beta_bit,
                &mut tr,
                threads,
            ),
        };
        drop(sc2_planes);
        sc2_peak_bytes = sc2_peak;
        peak_table_bytes = peak_table_bytes.max(sc2_peak);

        // Absorb `nu_bits` before squeezing `eta_fold`.
        for &nu in &nu_bits {
            tr.absorb_ext(nu);
        }
        let eta_fold = tr.challenge_fq4(b"eta_fold");
        sc2_s = sc2_t0.elapsed().as_secs_f64();
        Some((pr, sc2_proof, sigma_rem, nu_bits, eta_fold))
    } else {
        None
    };

    // Step 4d: Degree-2 edit-projection sum-check (`SC1`) over `F_{q^4}` (streaming structured
    // rounds `0..6` + dense ping-pong switchover at `dense_len = 2^{ell_v - 6}`).
    let sc1_t0 = Instant::now();
    let f_bytes = packed_as_flat_bytes(f);
    let (sc1_proof, sigma_v, _sc1_evals, sc1_peak) =
        prove_edit_sc1_single_ext(desc, &rho_w, f_bytes, ell_v, &mut tr, threads);
    let sc1_peak_bytes = sc1_peak;
    peak_table_bytes = peak_table_bytes.max(sc1_peak);
    let sc1_s = sc1_t0.elapsed().as_secs_f64();

    // Step 5–6: Bridge vectors, chunk inner products, transcript binding, and batched openings.
    let br_t0 = Instant::now();
    let (_bout_v, bins_v) =
        build_ring_eval_vectors_fq4_par(&sigma_v, params_v.m, params_v.r, threads);
    let w_evals_v =
        compute_four_chunk_inner_products_par(f, params_v.m, params_v.r, &bins_v, threads);

    for ti in t_v {
        for elem in ti {
            absorb_rq(&mut tr, elem);
        }
    }
    for comp in &w_evals_v {
        for elem in comp {
            absorb_rq(&mut tr, elem);
        }
    }
    let gammas_v = [
        challenge_rq(&mut tr, b"batch-v-gamma-1"),
        challenge_rq(&mut tr, b"batch-v-gamma-2"),
        challenge_rq(&mut tr, b"batch-v-gamma-3"),
    ];
    let bout_scalar_v = challenge_rq(&mut tr, b"batch-v-bout-bind");
    let bin_comb_v = combine_four_bins_par(&bins_v, &gammas_v, threads);
    let w_comb_v = combine_four_ws(&w_evals_v, &gammas_v);
    let mut w_sum_v = Rq::zero();
    for wi in &w_comb_v {
        w_sum_v = w_sum_v.add(wi);
    }
    let bout_comb_v = vec![bout_scalar_v; params_v.r];
    let y_comb_v = bout_scalar_v.mul(&w_sum_v);

    // Remainder bridge + batching when `divisor > 1`.
    let rem_bridge = if let (
        Some((pr, rem_wit, _compact_planes, u_rem, t_rem)),
        Some((_, sc2_proof, sigma_rem, nu_bits, eta_fold)),
    ) = (rem_commit_state, sc2_state)
    {
        let (_bout_rem, bins_rem) = build_compact_planes_eval_vectors_fq4_par(
            &sigma_rem, eta_fold, pr.m, r_plane, l_planes, threads,
        );
        let w_evals_rem = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) => {
                compute_four_chunk_inner_products_col_masks_par(
                    col_masks, pr.m, pr.r, &bins_rem, threads,
                )
            }
            RemWitness::ExplicitBytes(b_rem, true) => {
                compute_four_chunk_inner_products_bits_par(b_rem, pr.m, pr.r, &bins_rem, threads)
            }
            RemWitness::ExplicitBytes(b_rem, false) => {
                compute_four_chunk_inner_products_par(b_rem, pr.m, pr.r, &bins_rem, threads)
            }
        };

        for ti in &t_rem {
            for elem in ti {
                absorb_rq(&mut tr, elem);
            }
        }
        for comp in &w_evals_rem {
            for elem in comp {
                absorb_rq(&mut tr, elem);
            }
        }
        let gammas_rem = [
            challenge_rq(&mut tr, b"batch-rem-gamma-1"),
            challenge_rq(&mut tr, b"batch-rem-gamma-2"),
            challenge_rq(&mut tr, b"batch-rem-gamma-3"),
        ];
        let bout_scalar_rem = challenge_rq(&mut tr, b"batch-rem-bout-bind");
        let bin_comb_rem = combine_four_bins_par(&bins_rem, &gammas_rem, threads);
        let w_comb_rem = combine_four_ws(&w_evals_rem, &gammas_rem);
        let mut w_sum_rem = Rq::zero();
        for wi in &w_comb_rem {
            w_sum_rem = w_sum_rem.add(wi);
        }
        let bout_comb_rem = vec![bout_scalar_rem; pr.r];
        let y_comb_rem = bout_scalar_rem.mul(&w_sum_rem);
        Some((
            pr,
            rem_wit,
            u_rem,
            t_rem,
            sc2_proof,
            nu_bits,
            w_evals_rem,
            bout_comb_rem,
            bin_comb_rem,
            y_comb_rem,
            w_comb_rem,
        ))
    } else {
        None
    };
    let bridge_s = br_t0.elapsed().as_secs_f64();

    // Uncompressed Greyhound openings for `u_v` and (if non-crop) `u_rem`.
    let op_t0 = Instant::now();
    let opening_v = greyhound::prove_with_threads(
        params_v,
        u_v,
        f,
        t_v,
        &bout_comb_v,
        &bin_comb_v,
        &y_comb_v,
        threads,
    );
    debug_assert!(opening_v.w == w_comb_v);

    let rem_part = if let Some((
        pr,
        rem_wit,
        u_rem,
        t_rem,
        sc2,
        nu_bits,
        w_evals_rem,
        bout_comb_rem,
        bin_comb_rem,
        y_comb_rem,
        w_comb_rem,
    )) = rem_bridge
    {
        let opening_rem = match &rem_wit {
            RemWitness::PackedColMasks(col_masks) => greyhound::prove_bits_col_masks_with_threads(
                pr,
                &u_rem,
                col_masks,
                &t_rem,
                &bout_comb_rem,
                &bin_comb_rem,
                &y_comb_rem,
                threads,
            ),
            RemWitness::ExplicitBytes(b_rem, _) => greyhound::prove_with_threads(
                pr,
                &u_rem,
                b_rem,
                &t_rem,
                &bout_comb_rem,
                &bin_comb_rem,
                &y_comb_rem,
                threads,
            ),
        };
        debug_assert!(opening_rem.w == w_comb_rem);
        Some(RemainderProofPart {
            u_rem,
            sc2,
            nu_bits,
            t_rem: opening_rem.t,
            w_evals_rem,
            z_rem: opening_rem.z,
        })
    } else {
        None
    };
    let opening_s = op_t0.elapsed().as_secs_f64();
    let total_s = total_t0.elapsed().as_secs_f64();

    (
        EditProof {
            sc1: sc1_proof,
            t_v: opening_v.t,
            w_evals_v,
            z_v: opening_v.z,
            rem: rem_part,
        },
        EditProveTimings {
            rem_commit_s,
            rem_pack_s,
            rem_inner_s,
            rem_outer_s,
            sc2_s,
            sc1_s,
            bridge_s,
            opening_s,
            total_s,
            peak_table_bytes,
            sc1_peak_bytes,
            sc2_peak_bytes,
        },
    )
}

/// Verify an uncompressed `EditProof` over `F_{q^4}` using the default thread count.
pub fn verify_edit(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    u_v: &[Rq],
    desc: &EditDesc,
    w: &[u8],
    proof: &EditProof,
) -> bool {
    verify_edit_with_threads(params_v, params_rem, u_v, desc, w, proof, default_threads())
}

/// Verify an uncompressed `EditProof` over `F_{q^4}` using up to `threads` worker threads.
pub fn verify_edit_with_threads(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    u_v: &[Rq],
    desc: &EditDesc,
    w: &[u8],
    proof: &EditProof,
    threads: usize,
) -> bool {
    verify_edit_with_timings(params_v, params_rem, u_v, desc, w, proof, threads).0
}

/// Verify an uncompressed `EditProof` over `F_{q^4}`, returning `(ok, EditVerifyTimings)`.
pub fn verify_edit_with_timings(
    params_v: &greyhound::Params,
    params_rem: Option<&greyhound::Params>,
    u_v: &[Rq],
    desc: &EditDesc,
    w: &[u8],
    proof: &EditProof,
    threads: usize,
) -> (bool, EditVerifyTimings) {
    let total_t0 = Instant::now();
    let mut timings = EditVerifyTimings::default();

    // 1. Validate edit descriptor, no-wrap bound, commitment geometry, lengths, and canonicality.
    if !desc.validate_no_wrap(w) {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    let Some((ell_v, ell_w, r_plane)) = validate_edit_geometry(params_v, params_rem, desc) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };
    let m_w = desc.output_len().unwrap();
    let divisor = desc.divisor();
    let weights = overlap_weights(divisor);
    let l_planes = weights.len();

    if u_v.len() != params_v.kappa2
        || proof.t_v.len() != params_v.r
        || proof.t_v.iter().any(|ti| ti.len() != params_v.kappa)
        || proof.w_evals_v.iter().any(|comp| comp.len() != params_v.r)
        || proof.z_v.len() != params_v.m
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    if !u_v.iter().all(is_canonical_rq)
        || !proof.t_v.iter().all(|ti| ti.iter().all(is_canonical_rq))
        || !proof.w_evals_v.iter().all(|comp| comp.iter().all(is_canonical_rq))
    {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    if divisor == 1 {
        if proof.rem.is_some() {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    } else {
        let (Some(pr), Some(rem)) = (params_rem, &proof.rem) else {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };
        if rem.u_rem.len() != pr.kappa2
            || rem.nu_bits.len() != l_planes
            || rem.t_rem.len() != pr.r
            || rem.t_rem.iter().any(|ti| ti.len() != pr.kappa)
            || rem.w_evals_rem.iter().any(|comp| comp.len() != pr.r)
            || rem.z_rem.len() != pr.m
        {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
        if !rem.u_rem.iter().all(is_canonical_rq)
            || !rem.t_rem.iter().all(|ti| ti.iter().all(is_canonical_rq))
            || !rem.w_evals_rem.iter().all(|comp| comp.iter().all(is_canonical_rq))
        {
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }
    }

    // 2. Hash `w`, init transcript, and bind `u_rem` BEFORE any sum-check seed.
    let threads = threads.max(1);
    let hash_t0 = Instant::now();
    let w_digest = hash_edit_w_pub(w, threads);
    timings.hash_w_s = hash_t0.elapsed().as_secs_f64();
    let mut tr = init_edit_transcript(params_v, params_rem, u_v, desc, &w_digest, ell_v, ell_w);
    if let Some(rem) = &proof.rem {
        tr.absorb_u64(b"u_rem_len", rem.u_rem.len() as u64);
        for elem in &rem.u_rem {
            absorb_rq(&mut tr, elem);
        }
    }

    // 3. Zero-check seed `rho_w` and public output evaluations `w~(rho_w)`, `ones~(rho_w)`.
    let rho_w = tr.challenge_vec_fq4(b"rho_w", ell_w);
    let eval_w_t0 = Instant::now();
    let w_eval = eval_mle_u8_par(w, &rho_w, threads);
    let ones_eval = eval_mle_ones_ext(m_w, &rho_w);
    timings.eval_w_s = eval_w_t0.elapsed().as_secs_f64();

    // 4. Cubic range sum-check `SC2` (when `divisor > 1`) -> alias `rem_eval := sc2.claim`.
    let sc2_t0 = Instant::now();
    let (rem_eval, rem_claim_ctx) = if let (Some(pr), Some(rem)) = (params_rem, &proof.rem) {
        let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = tr.challenge_fq4(b"beta_bit");

        let Some((sc2_claim, sigma_rem)) = verify_fused_range_cubic_ext(
            &rem.sc2,
            &rem.nu_bits,
            ell_w,
            &weights,
            &rho_w,
            &tau_w,
            gamma,
            beta_bit,
            &mut tr,
        ) else {
            timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        };

        // Absorb `nu_bits` before squeezing `eta_fold`.
        for &nu in &rem.nu_bits {
            tr.absorb_ext(nu);
        }
        let eta_fold = tr.challenge_fq4(b"eta_fold");
        let expected_rem_ct = combine_folded_nu_evals(&rem.nu_bits, eta_fold);
        (sc2_claim, Some((pr, rem, sigma_rem, eta_fold, expected_rem_ct)))
    } else {
        (Fq4::ZERO, None)
    };
    timings.sc2_verify_s = sc2_t0.elapsed().as_secs_f64();

    // 5. Lock `SC1.claim == D * w~(rho_w) + rem_eval - shift * ones~(rho_w) - redact_offset~(rho_w)` and verify `SC1`.
    let required_sc1_claim = w_eval
        .mul_f(F::from_u64(divisor))
        .add(rem_eval)
        .sub(ones_eval.mul_f(F::from_u64(desc.shift())))
        .sub(desc.eval_redact_offset_ext(&rho_w));
    if proof.sc1.claim != required_sc1_claim {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }
    let Some((e_final1, sigma_v)) = verify_sumcheck_ext(&proof.sc1, ell_v, &mut tr) else {
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    };

    // 6. Linear-time `T~(rho_w, sigma_v)` evaluation.
    let sel_t0 = Instant::now();
    let q_t_val = desc.eval_q_t_fq4(&rho_w, &sigma_v, threads);
    timings.selection_s = sel_t0.elapsed().as_secs_f64();

    // 7. Bridge constant-term checks (zero-safe multiplicative `SC1` check + `SC2` compact-plane
    //    linear functional check) and batched uncompressed Greyhound opening verification.
    let open_t0 = Instant::now();
    let (bout_v, bins_v) =
        build_ring_eval_vectors_fq4_par(&sigma_v, params_v.m, params_v.r, threads);
    let mut y_v = Rq4::zero();
    for i in 0..params_v.r {
        let w_i = Rq4 {
            c: [
                proof.w_evals_v[0][i],
                proof.w_evals_v[1][i],
                proof.w_evals_v[2][i],
                proof.w_evals_v[3][i],
            ],
        };
        y_v = y_v.add(&w_i.scale_fq4(bout_v[i]));
    }
    if q_t_val.mul(y_v.ct()) != e_final1 {
        timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    for ti in &proof.t_v {
        for elem in ti {
            absorb_rq(&mut tr, elem);
        }
    }
    for comp in &proof.w_evals_v {
        for elem in comp {
            absorb_rq(&mut tr, elem);
        }
    }
    let gammas_v = [
        challenge_rq(&mut tr, b"batch-v-gamma-1"),
        challenge_rq(&mut tr, b"batch-v-gamma-2"),
        challenge_rq(&mut tr, b"batch-v-gamma-3"),
    ];
    let bout_scalar_v = challenge_rq(&mut tr, b"batch-v-bout-bind");
    let bin_comb_v = combine_four_bins_par(&bins_v, &gammas_v, threads);
    let w_comb_v = combine_four_ws(&proof.w_evals_v, &gammas_v);
    let mut w_sum_v = Rq::zero();
    for wi in &w_comb_v {
        w_sum_v = w_sum_v.add(wi);
    }
    let bout_comb_v = vec![bout_scalar_v; params_v.r];
    let y_comb_v = bout_scalar_v.mul(&w_sum_v);

    let opening_v = greyhound::Proof { t: proof.t_v.clone(), w: w_comb_v, z: proof.z_v.clone() };
    let ok_v = greyhound::verify_with_threads(
        params_v,
        u_v,
        &bout_comb_v,
        &bin_comb_v,
        &y_comb_v,
        &opening_v,
        threads,
    );
    if !ok_v {
        timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (false, timings);
    }

    if let Some((pr, rem, sigma_rem, eta_fold, expected_rem_ct)) = rem_claim_ctx {
        let (bout_rem, bins_rem) = build_compact_planes_eval_vectors_fq4_par(
            &sigma_rem, eta_fold, pr.m, r_plane, l_planes, threads,
        );
        let mut y_rem = Rq4::zero();
        for i in 0..pr.r {
            let w_i = Rq4 {
                c: [
                    rem.w_evals_rem[0][i],
                    rem.w_evals_rem[1][i],
                    rem.w_evals_rem[2][i],
                    rem.w_evals_rem[3][i],
                ],
            };
            y_rem = y_rem.add(&w_i.scale_fq4(bout_rem[i]));
        }
        if !check_constant_term_fq4(&y_rem, expected_rem_ct) {
            timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
            timings.total_s = total_t0.elapsed().as_secs_f64();
            return (false, timings);
        }

        for ti in &rem.t_rem {
            for elem in ti {
                absorb_rq(&mut tr, elem);
            }
        }
        for comp in &rem.w_evals_rem {
            for elem in comp {
                absorb_rq(&mut tr, elem);
            }
        }
        let gammas_rem = [
            challenge_rq(&mut tr, b"batch-rem-gamma-1"),
            challenge_rq(&mut tr, b"batch-rem-gamma-2"),
            challenge_rq(&mut tr, b"batch-rem-gamma-3"),
        ];
        let bout_scalar_rem = challenge_rq(&mut tr, b"batch-rem-bout-bind");
        let bin_comb_rem = combine_four_bins_par(&bins_rem, &gammas_rem, threads);
        let w_comb_rem = combine_four_ws(&rem.w_evals_rem, &gammas_rem);
        let mut w_sum_rem = Rq::zero();
        for wi in &w_comb_rem {
            w_sum_rem = w_sum_rem.add(wi);
        }
        let bout_comb_rem = vec![bout_scalar_rem; pr.r];
        let y_comb_rem = bout_scalar_rem.mul(&w_sum_rem);

        let opening_rem =
            greyhound::Proof { t: rem.t_rem.clone(), w: w_comb_rem, z: rem.z_rem.clone() };
        let ok_rem = greyhound::verify_ntt_with_threads(
            pr,
            &rem.u_rem,
            &bout_comb_rem,
            &bin_comb_rem,
            &y_comb_rem,
            &opening_rem,
            threads,
        );
        timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
        timings.total_s = total_t0.elapsed().as_secs_f64();
        return (ok_rem, timings);
    }

    timings.opening_verify_s = open_t0.elapsed().as_secs_f64();
    timings.total_s = total_t0.elapsed().as_secs_f64();
    (true, timings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::P;
    use crate::ring::splitmix64;
    use crate::sumcheck_ext::{mle_eval_field, mle_eval_u8_ext};

    fn sample_image(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len).map(|_| (splitmix64(&mut seed) >> 56) as u8).collect()
    }

    struct CropFixture {
        params: greyhound::Params,
        rect: CropRect,
        v: Vec<u8>,
        w: Vec<u8>,
        f: Vec<[u8; D]>,
        u: Vec<Rq>,
        t: Vec<Vec<Rq>>,
        proof: CropProof,
    }

    fn build_fixture(rect: CropRect, seed: u64) -> CropFixture {
        let params = default_params_for_image(&rect, 4, 5, 0xA0_1111, 0xB0_2222);
        let v = sample_image(rect.input_len().unwrap(), seed);
        let w = apply_crop(&v, &rect);
        let f = pack_image(&v, &params);
        let (u, t) = greyhound::commit(&params, &f);
        let proof = prove_crop(&params, &f, &u, &t, &rect);
        CropFixture { params, rect, v, w, f, u, t, proof }
    }

    #[test]
    fn crop_completeness_rgb_and_irregular_padding() {
        // 64x48 RGB with centre-ish crop.
        let rect_rgb = CropRect::new(64, 48, 3, 12, 9, 32, 24);
        let fx = build_fixture(rect_rgb, 0x1234_5678);
        assert!(verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &fx.proof));
        let sz = proof_size_breakdown(&fx.proof);
        assert_eq!(proof_bytes(&fx.proof), sz.total_bytes);
        assert!(sz.total_bytes > 0);
        assert_eq!(sz.sumcheck_bytes, 32 + 14 * 64);

        // Arbitrary irregular dimensions (17x13 RGB -> 663 bytes, non-power-of-two r, partial
        // last polynomial, non-power-of-two crop 7x5 -> 105 bytes).
        let rect_irreg = CropRect::new(17, 13, 3, 5, 4, 7, 5);
        let fx_irreg = build_fixture(rect_irreg, 0x9999_AAAA);
        assert!(verify_crop(
            &fx_irreg.params,
            &fx_irreg.u,
            &fx_irreg.rect,
            &fx_irreg.w,
            &fx_irreg.proof,
        ));

        // 1x1 single-channel crop (tests direct-evaluation fallback where m_w << sqrt(2^ell_v)).
        let rect_tiny = CropRect::new(64, 48, 1, 31, 23, 1, 1);
        let fx_tiny = build_fixture(rect_tiny, 0xDEAD_BEEF);
        assert!(verify_crop(
            &fx_tiny.params,
            &fx_tiny.u,
            &fx_tiny.rect,
            &fx_tiny.w,
            &fx_tiny.proof,
        ));

        // Full-image identity crop.
        let rect_full = CropRect::new(21, 19, 3, 0, 0, 21, 19);
        let fx_full = build_fixture(rect_full, 0xCAFE_0001);
        assert!(verify_crop(
            &fx_full.params,
            &fx_full.u,
            &fx_full.rect,
            &fx_full.w,
            &fx_full.proof,
        ));
    }

    /// The direct `F_{q^4}` bridge must equal the materialized bridge vectors followed by
    /// schoolbook chunk inner products, including all-255 pixels and several geometries.
    #[test]
    fn direct_bridge_matches_schoolbook_inner_products() {
        let mut xof = Shake256::new();
        xof.absorb(b"e2e-direct-bridge-test");
        for &(m, r, seed, all_max) in &[
            (1usize, 1usize, 1u64, false),
            (4, 3, 2, false),
            (64, 5, 3, false),
            (64, 19, 6, false),
            (256, 7, 4, true),
            (512, 2, 5, false),
            (32, 260, 7, false),
        ] {
            let ell_m = m.trailing_zeros() as usize;
            let ell_r = (r.next_power_of_two()).trailing_zeros() as usize;
            let rho: Vec<Fq4> =
                (0..6 + ell_m + ell_r).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let bytes = if all_max { vec![255u8; m * r * D] } else { sample_image(m * r * D, seed) };
            let f: Vec<[u8; D]> =
                bytes.chunks(D).map(|c| <[u8; D]>::try_from(c).unwrap()).collect();
            let (bout_ref, bins) = build_ring_eval_vectors_fq4_par(&rho, m, r, 1);
            let w_ref = compute_four_chunk_inner_products_par(&f, m, r, &bins, 2);
            for th in [1usize, 3, 8] {
                let w = compute_four_chunk_inner_products_direct_par(&rho, &f, m, r, th);
                assert!(w == w_ref, "m={m} r={r} threads={th}");
            }
            crate::simd::with_no_avx512_env(Some("1"), || {
                let w_no512 = compute_four_chunk_inner_products_direct_par(&rho, &f, m, r, 2);
                assert!(w_no512 == w_ref, "m={m} r={r} ZKD_NO_AVX512=1");
            });
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::avx512_allowed() {
                let e_in = eq_table_ext(&rho[6..6 + ell_m]);
                let e64: Vec<[u64; 8]> = e_in
                    .iter()
                    .map(|e| {
                        let c = e.to_base_coeffs();
                        let mut out = [0u64; 8];
                        for k in 0..4 {
                            out[2 * k] = (c[k].0 as u32) as u64;
                            out[2 * k + 1] = c[k].0 >> 32;
                        }
                        out
                    })
                    .collect();
                let mut acc_512f = [[0u64; D]; 8];
                // SAFETY: `avx512_allowed()` checked AVX-512F support.
                unsafe { bridge_chunk_h_avx512f(&f[..m], &e64, &mut acc_512f) };
                let h_512f = reduce_bridge_acc(&acc_512f);
                let h_disp = bridge_chunk_h(&f[..m], &e_in, &e64);
                assert_eq!(h_512f, h_disp, "m={m} r={r} avx512f kernel mismatch");
            }
            let (bout, w) = stage1_bridge_w_evals_par(&rho, &f, m, r, 2);
            assert_eq!(bout, bout_ref);
            assert!(w == w_ref, "m={m} r={r} stage1_bridge_w_evals_par");

            // Binary chunks as column-major masks.
            let col_masks: Vec<u64> = (0..m * r)
                .map(|idx| {
                    let (j, i) = (idx / r, idx % r);
                    let mut s = seed ^ ((idx as u64) << 8);
                    if all_max { u64::MAX } else { splitmix64(&mut s) ^ (i as u64) ^ ((j as u64) << 7) }
                })
                .collect();
            let w_bits_ref = compute_four_chunk_inner_products_col_masks_par(&col_masks, m, r, &bins, 3);
            for th in [1usize, 4] {
                let w = compute_four_chunk_inner_products_col_masks_direct_par(&rho, &col_masks, m, r, th);
                assert!(w == w_bits_ref, "col masks m={m} r={r} threads={th}");
            }
            crate::simd::with_no_avx512_env(Some("1"), || {
                let w_no512 =
                    compute_four_chunk_inner_products_col_masks_direct_par(&rho, &col_masks, m, r, 2);
                assert!(w_no512 == w_bits_ref, "col masks m={m} r={r} ZKD_NO_AVX512=1");
            });
            let (g_poly, e_in_vec, e_halves) = prepare_direct_bridge_tables(&rho, m);
            let g_ntt = fq4_poly_to_ntt(&g_poly);
            let h_chunk0 = bridge_chunk_h(&f[..m], &e_in_vec, &e_halves);
            assert_eq!(
                convolve_bridge_g_h_ntt(&g_ntt, &h_chunk0),
                convolve_bridge_g_h(&g_poly, &h_chunk0),
                "NTT bridge convolution mismatch m={m} r={r}"
            );
            assert_eq!(
                decompose_w_evals_balanced_par(&w_bits_ref, 3),
                crate::compress::decompose_w_evals_balanced(&w_bits_ref),
                "parallel w_evals decomposition mismatch m={m} r={r}"
            );
            let chals: Vec<crate::challenge::Challenge> = (0..r)
                .map(|ci| {
                    let mut c = [0i8; D];
                    for (k, slot) in c.iter_mut().enumerate() {
                        let mut s = seed ^ ((ci * D + k) as u64);
                        *slot = ((splitmix64(&mut s) % 5) as i8) - 2;
                    }
                    if ci == 0 {
                        c = [2i8; D];
                    }
                    crate::challenge::Challenge(c)
                })
                .collect();
            for centered in [false, true] {
                let z_ref =
                    greyhound::fold_bits_col_masks_par(&col_masks, m, r, &chals, centered, true, 1);
                for th in [1usize, 4] {
                    let z_got = fold_stage1_bits_col_masks_par(
                        &col_masks, m, r, &chals, centered, true, th,
                    );
                    assert_eq!(z_got, z_ref, "fold_stage1_bits m={m} r={r} centered={centered} th={th}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                let chunk0_masks: Vec<u64> = (0..m).map(|j| col_masks[j * r]).collect();
                let mut bits_buf = vec![[0u8; D]; m];
                for (j, dst) in bits_buf.iter_mut().enumerate() {
                    let mask = chunk0_masks[j];
                    for (t, b) in dst.iter_mut().enumerate() {
                        *b = ((mask >> t) & 1) as u8;
                    }
                }
                let h_ref = bridge_chunk_h(&bits_buf, &e_in_vec, &e_halves);
                let mut acc_neon = [[0u64; D]; 8];
                let mut lut = [[[[0u8; 16]; 6]; 8]; 32];
                let mut j0 = 0usize;
                while j0 < m {
                    let jlen = (m - j0).min(128);
                    let ng = build_col_masks_tile_lut(&e_halves[j0..j0 + jlen], &mut lut);
                    // SAFETY: NEON is mandatory on AArch64.
                    unsafe {
                        bridge_col_masks_tile_neon(&chunk0_masks[j0..j0 + jlen], &lut[..ng], &mut acc_neon);
                    }
                    j0 += jlen;
                }
                assert_eq!(reduce_bridge_acc(&acc_neon), h_ref, "col masks neon m={m} r={r}");
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let (_, _, e64) = prepare_direct_bridge_tables(&rho, m);
                let chunk0_masks: Vec<u64> = (0..m).map(|j| col_masks[j * r]).collect();
                let mut acc_scalar = [[0u64; D]; 8];
                bridge_col_masks_tile_scalar(&chunk0_masks, &e64, &mut acc_scalar);
                let h_scalar = reduce_bridge_acc(&acc_scalar);
                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_allowed() {
                    let mut acc_avx2 = [[0u64; D]; 8];
                    let mut lut = [[[[0u8; 16]; 6]; 8]; 32];
                    let mut j0 = 0usize;
                    while j0 < m {
                        let jlen = (m - j0).min(128);
                        let ng = build_col_masks_tile_lut(&e64[j0..j0 + jlen], &mut lut);
                        // SAFETY: `avx2_allowed()` verified AVX2 support.
                        unsafe {
                            bridge_col_masks_tile_avx2(
                                &chunk0_masks[j0..j0 + jlen],
                                &lut[..ng],
                                &mut acc_avx2,
                            );
                        }
                        j0 += jlen;
                    }
                    assert_eq!(reduce_bridge_acc(&acc_avx2), h_scalar, "col masks avx2 m={m} r={r}");
                }
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::avx512_allowed() {
                    let mut acc_512 = [[0u64; D]; 8];
                    // SAFETY: `avx512_allowed()` verified AVX-512F support.
                    unsafe { bridge_col_masks_tile_avx512(&chunk0_masks, &e64, &mut acc_512) };
                    assert_eq!(reduce_bridge_acc(&acc_512), h_scalar, "col masks avx512 m={m} r={r}");
                }
                #[cfg(all(
                    target_arch = "x86_64",
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::avx512bw_allowed() {
                    let mut acc_512bw = [[0u64; D]; 8];
                    let mut lut = [[[[0u8; 16]; 6]; 8]; 32];
                    let mut j0 = 0usize;
                    while j0 < m {
                        let jlen = (m - j0).min(128);
                        let ng = build_col_masks_tile_lut(&e64[j0..j0 + jlen], &mut lut);
                        // SAFETY: `avx512bw_allowed()` verified AVX-512F + AVX-512BW.
                        unsafe {
                            bridge_col_masks_tile_avx512bw(
                                &chunk0_masks[j0..j0 + jlen],
                                &lut[..ng],
                                &mut acc_512bw,
                            );
                        }
                        j0 += jlen;
                    }
                    assert_eq!(
                        reduce_bridge_acc(&acc_512bw),
                        h_scalar,
                        "col masks avx512bw m={m} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_eval_matches_direct_reference() {
        let mut xof = Shake256::new();
        xof.absorb(b"e2e-fast-eval-fq4-ref");

        for &(rect, seed) in &[
            (CropRect::new(64, 48, 3, 10, 7, 25, 19), 1u64),
            (CropRect::new(64, 48, 1, 5, 3, 2, 2), 2u64),
            (CropRect::new(19, 11, 3, 0, 0, 1, 1), 3u64),
        ] {
            let params = default_params_for_image(&rect, 4, 5, 1, 2);
            let (ell_v, ell_w) = validate_geometry(&params, &rect).unwrap();
            let v = sample_image(rect.input_len().unwrap(), seed);
            let w = apply_crop(&v, &rect);

            let tau: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let rho: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();

            // Compare `eval_mle_u8_fast` and multithreaded `eval_mle_u8_par` against `mle_eval_u8_ext`.
            let ref_w = mle_eval_u8_ext(&w, &tau);
            assert_eq!(eval_mle_u8_fast(&w, &tau), ref_w);
            assert_eq!(eval_mle_u8_par(&w, &tau, 4), ref_w);

            // Compare `eval_crop_transpose_bilinear` and multithreaded version against dense `q_T`.
            let q_t = build_crop_transpose_table_fq4(&rect, &tau, ell_v);
            let ref_t = mle_eval_field(&q_t, &rho);
            assert_eq!(eval_crop_transpose_bilinear(&rect, &tau, &rho), ref_t);
            assert_eq!(eval_crop_transpose_bilinear_par(&rect, &tau, &rho, 4), ref_t);

            // Compare parallel `build_ring_eval_vectors_fq4_par` against `bridge::build_ring_eval_vectors_fq4`.
            let ref_bridge = crate::bridge::build_ring_eval_vectors_fq4(&rho, params.m, params.r);
            let par_bridge = build_ring_eval_vectors_fq4_par(&rho, params.m, params.r, 4);
            assert_eq!(par_bridge.0, ref_bridge.0);
            for c in 0..4 {
                assert!(par_bridge.1[c] == ref_bridge.1[c]);
            }
        }
    }

    #[test]
    fn rejects_single_changed_output_pixel() {
        let rect = CropRect::new(64, 48, 3, 16, 12, 32, 24);
        let fx = build_fixture(rect, 0x2026_0001);
        assert!(verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &fx.proof));

        for &pos in &[0usize, fx.w.len() / 2, fx.w.len() - 1] {
            let mut bad_w = fx.w.clone();
            bad_w[pos] = bad_w[pos].wrapping_add(1);
            assert!(
                !verify_crop(&fx.params, &fx.u, &fx.rect, &bad_w, &fx.proof),
                "tampered output byte at pos={pos} must be rejected"
            );
        }

        let mut short_w = fx.w.clone();
        short_w.pop();
        assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &short_w, &fx.proof));
    }

    #[test]
    fn rejects_shifted_rectangle_and_wrong_commitment() {
        let rect = CropRect::new(64, 48, 3, 16, 12, 32, 24);
        let fx = build_fixture(rect, 0x2026_0002);
        assert!(verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &fx.proof));

        let shifted_rects = [
            CropRect::new(64, 48, 3, 17, 12, 32, 24),
            CropRect::new(64, 48, 3, 15, 12, 32, 24),
            CropRect::new(64, 48, 3, 16, 13, 32, 24),
            CropRect::new(64, 48, 3, 16, 11, 32, 24),
            CropRect::new(64, 48, 3, 16, 12, 31, 24),
            CropRect::new(64, 48, 3, 16, 12, 32, 23),
            CropRect::new(64, 48, 3, 40, 12, 32, 24),
        ];
        for bad_rect in shifted_rects {
            assert!(
                !verify_crop(&fx.params, &fx.u, &bad_rect, &fx.w, &fx.proof),
                "shifted rect {bad_rect:?} must be rejected"
            );
        }

        let v_other = sample_image(rect.input_len().unwrap(), 0xFFFF_9999);
        let f_other = pack_image(&v_other, &fx.params);
        let (u_other, _) = greyhound::commit(&fx.params, &f_other);
        assert!(!verify_crop(&fx.params, &u_other, &fx.rect, &fx.w, &fx.proof));

        let mut v_in = fx.v.clone();
        let in_idx = (12 * 64 + 16) * 3;
        v_in[in_idx] = v_in[in_idx].wrapping_add(1);
        let (u_in, t_in) = greyhound::commit(&fx.params, &pack_image(&v_in, &fx.params));
        assert!(!verify_crop(&fx.params, &u_in, &fx.rect, &fx.w, &fx.proof));
        let pf_in = prove_crop(&fx.params, &pack_image(&v_in, &fx.params), &u_in, &t_in, &fx.rect);
        assert!(!verify_crop(&fx.params, &u_in, &fx.rect, &fx.w, &pf_in));

        let mut v_out = fx.v.clone();
        v_out[0] = v_out[0].wrapping_add(1);
        let (u_out, _) = greyhound::commit(&fx.params, &pack_image(&v_out, &fx.params));
        assert!(!verify_crop(&fx.params, &u_out, &fx.rect, &fx.w, &fx.proof));
    }

    #[test]
    fn rejects_tampered_sumcheck_opening_and_claimed_values() {
        let rect = CropRect::new(64, 48, 3, 8, 6, 24, 18);
        let fx = build_fixture(rect, 0x2026_0003);
        assert!(verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &fx.proof));

        // 1. Tamper sum-check claimed value in every one of the 4 F_q components.
        for delta in [Fq4::ONE, Fq4::U, Fq4::V, Fq4::UV] {
            let mut bad = fx.proof.clone();
            bad.sumcheck.claim = bad.sumcheck.claim.add(delta);
            assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &bad));
        }

        // 2. Tamper sum-check round polynomials at stored slots t in {0, 1}.
        let rounds = fx.proof.sumcheck.round_polys.len();
        for &round in &[0usize, rounds / 2, rounds - 1] {
            for t in 0..2 {
                for delta in [Fq4::ONE, Fq4::UV] {
                    let mut bad = fx.proof.clone();
                    bad.sumcheck.round_polys[round][t] =
                        bad.sumcheck.round_polys[round][t].add(delta);
                    assert!(
                        !verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &bad),
                        "tampered sumcheck round={round} t={t} delta={delta:?} must fail"
                    );
                }
            }
        }

        // 3. Tamper inner commitment `t`.
        let mut bad_t = fx.proof.clone();
        bad_t.t[0][0].0[0] = bad_t.t[0][0].0[0].add(F::ONE);
        assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &bad_t));

        // 4. Tamper `w_evals` in all 4 base-ring component slots (both constant and non-constant coeff).
        for comp in 0..4 {
            let mut bad_w = fx.proof.clone();
            bad_w.w_evals[comp][0].0[0] = bad_w.w_evals[comp][0].0[0].add(F::ONE);
            assert!(
                !verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &bad_w),
                "tampered w_evals comp={comp} must fail"
            );
            let mut bad_w_nc = fx.proof.clone();
            bad_w_nc.w_evals[comp][0].0[7] = bad_w_nc.w_evals[comp][0].0[7].add(F::ONE);
            assert!(
                !verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &bad_w_nc),
                "tampered non-constant w_evals comp={comp} must fail"
            );
        }

        // 5. Tamper folded opening response `z`.
        let mut bad_z = fx.proof.clone();
        bad_z.z[0][3] += 1;
        assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &bad_z));

        // 6. Reject non-canonical limbs (>= P) in u, t, w_evals, and sumcheck.
        let mut bad_u = fx.u.clone();
        bad_u[0].0[0] = F(P);
        assert!(!verify_crop(&fx.params, &bad_u, &fx.rect, &fx.w, &fx.proof));

        let mut nc_t = fx.proof.clone();
        nc_t.t[0][0].0[0] = F(P);
        assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &nc_t));

        let mut nc_w = fx.proof.clone();
        nc_w.w_evals[3][0].0[5] = F(P + 1);
        assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &nc_w));

        let mut nc_sc = fx.proof.clone();
        nc_sc.sumcheck.round_polys[0][0].c1.c1 = F(P);
        assert!(!verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &nc_sc));
    }

    #[test]
    fn multithreaded_prove_and_verify_match_serial() {
        let rect = CropRect::new(64, 48, 3, 16, 12, 32, 24);
        let fx = build_fixture(rect, 0x2026_0005);
        let (pf1, _) = prove_crop_with_timings(&fx.params, &fx.f, &fx.u, &fx.t, &fx.rect, 1);
        let (pf4, _) = prove_crop_with_timings(&fx.params, &fx.f, &fx.u, &fx.t, &fx.rect, 4);

        assert_eq!(pf1.sumcheck, pf4.sumcheck);
        assert!(pf1.t == pf4.t);
        assert!(pf1.w_evals == pf4.w_evals);
        assert_eq!(pf1.z, pf4.z);
        assert!(verify_crop_with_threads(&fx.params, &fx.u, &fx.rect, &fx.w, &pf1, 1));
        assert!(verify_crop_with_threads(&fx.params, &fx.u, &fx.rect, &fx.w, &pf4, 4));
    }

    #[test]
    fn proof_bytes_identical_to_baseline() {
        let cases: &[(&str, CropRect, u64, &str)] = &[
            (
                "rgb_64x48",
                CropRect::new(64, 48, 3, 16, 12, 32, 24),
                0xBADC_0FFE_0001,
                "7b9a1e7a389b95867d27629832f42583285f99e32ebb2612008552d5f9d88c1f",
            ),
            (
                "irreg_37x29",
                CropRect::new(37, 29, 3, 5, 4, 19, 13),
                0xBADC_0FFE_0002,
                "b8f8630e4c0a3dd1bf957a69561d942883634282ed8aa99ba2aff9b82f204153",
            ),
            (
                "narrow_11x9",
                CropRect::new(11, 9, 3, 2, 1, 7, 6),
                0xBADC_0FFE_0003,
                "192bfd8901bab401b952a44c8e46b49d250409ae26709ee04d1c0a35fbf86128",
            ),
            (
                "tiny_5x4",
                CropRect::new(5, 4, 1, 1, 1, 2, 2),
                0xBADC_0FFE_0004,
                "7fd1ad835be3ac3392cb4ff26b65ced35331747b1562368e3f44c44da2a7b7a7",
            ),
        ];
        let mut mismatches = 0usize;
        for &(name, rect, seed, expected_hex) in cases {
            let fx = build_fixture(rect, seed);
            assert!(verify_crop(&fx.params, &fx.u, &fx.rect, &fx.w, &fx.proof));
            let d = proof_digest(&fx.proof);
            let mut hex = String::with_capacity(64);
            for b in d {
                use std::fmt::Write;
                let _ = write!(&mut hex, "{b:02x}");
            }
            if hex != expected_hex {
                eprintln!("GOLDEN-MISMATCH {name} expected={expected_hex} actual={hex}");
                mismatches += 1;
            }
        }
        assert_eq!(mismatches, 0, "proof digest changed");
    }

    struct EditFixture {
        desc: EditDesc,
        params_v: greyhound::Params,
        params_rem: Option<greyhound::Params>,
        v: Vec<u8>,
        w: Vec<u8>,
        rem: Vec<u64>,
        f: Vec<[u8; D]>,
        u_v: Vec<Rq>,
        t_v: Vec<Vec<Rq>>,
        proof: EditProof,
    }

    fn build_edit_fixture(desc: EditDesc, seed: u64) -> EditFixture {
        let params_v = default_params_for_edit(&desc, 4, 5, 0xA0_5555, 0xB0_6666);
        let params_rem = default_rem_params_for_edit(&desc, 5, 6, 0xC0_7777, 0xD0_8888);
        let v = sample_image(desc.input_len().unwrap(), seed);
        let (w_exp, rem) = desc.apply(&v);
        let f = pack_image(&v, &params_v);
        let (u_v, t_v) = greyhound::commit(&params_v, &f);
        let (w, proof) = prove_edit(&params_v, params_rem.as_ref(), &f, &u_v, &t_v, &desc);
        assert_eq!(w, w_exp);
        EditFixture { desc, params_v, params_rem, v, w, rem, f, u_v, t_v, proof }
    }

    #[test]
    fn remainder_edits_completeness_and_serial_parallel_identity() {
        let cases = [
            EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 6, y0: 4, cw: 18, ch: 14 },
            EditDesc::Grayscale { w_in: 48, h_in: 36 },
            EditDesc::BoxBlur { w_in: 34, h_in: 26, channels: 3 },
            EditDesc::Resize { w_in: 40, h_in: 30, channels: 3, w_out: 21, h_out: 17 },
            EditDesc::Downscale2x { w_in: 40, h_in: 30, channels: 3 },
            // Irregular small dimensions exercising virtual-zero padding.
            EditDesc::Grayscale { w_in: 17, h_in: 13 },
            EditDesc::BoxBlur { w_in: 11, h_in: 9, channels: 1 },
            EditDesc::Resize { w_in: 13, h_in: 11, channels: 3, w_out: 5, h_out: 4 },
            EditDesc::Downscale2x { w_in: 14, h_in: 10, channels: 1 },
        ];

        for (idx, desc) in cases.into_iter().enumerate() {
            let fx = build_edit_fixture(desc, 0xE2E0_0001 + idx as u64);
            let pr = fx.params_rem.as_ref();
            assert!(
                verify_edit(&fx.params_v, pr, &fx.u_v, &fx.desc, &fx.w, &fx.proof),
                "completeness failed for {desc:?}"
            );
            let sz = edit_proof_size_breakdown(&fx.proof);
            assert_eq!(edit_proof_bytes(&fx.proof), sz.total_bytes);
            if desc.divisor() > 1 {
                assert!(sz.rem_total_bytes > 0);
            } else {
                assert_eq!(sz.rem_total_bytes, 0);
            }

            // Serial vs 4-thread bit-identity on first four cases.
            if idx < 4 {
                let (w1, pf1, _) = prove_edit_with_timings(
                    &fx.params_v, pr, &fx.f, &fx.u_v, &fx.t_v, &fx.desc, 1,
                );
                let (w4, pf4, _) = prove_edit_with_timings(
                    &fx.params_v, pr, &fx.f, &fx.u_v, &fx.t_v, &fx.desc, 4,
                );
                assert_eq!(w1, w4);
                assert_eq!(pf1.sc1, pf4.sc1);
                assert_eq!(pf1.z_v, pf4.z_v);
                assert!(verify_edit_with_threads(&fx.params_v, pr, &fx.u_v, &fx.desc, &w1, &pf1, 1));
                assert!(verify_edit_with_threads(&fx.params_v, pr, &fx.u_v, &fx.desc, &w4, &pf4, 4));
            }
        }
    }

    #[test]
    fn remainder_edits_reject_changed_pixel_out_of_range_forgery_and_tampers() {
        let cases = [
            EditDesc::Grayscale { w_in: 32, h_in: 24 },
            EditDesc::BoxBlur { w_in: 22, h_in: 18, channels: 3 },
            EditDesc::Resize { w_in: 24, h_in: 18, channels: 3, w_out: 13, h_out: 10 },
            EditDesc::Downscale2x { w_in: 24, h_in: 18, channels: 3 },
        ];

        for (idx, desc) in cases.into_iter().enumerate() {
            let fx = build_edit_fixture(desc, 0xF026_0001 + idx as u64);
            let pr = fx.params_rem.as_ref().unwrap();
            assert!(verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &fx.proof));

            // 1. Reject changed output pixel.
            let mut bad_w = fx.w.clone();
            let mid = bad_w.len() / 2;
            bad_w[mid] = bad_w[mid].wrapping_add(1);
            assert!(
                !verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &bad_w, &fx.proof),
                "changed pixel accepted for {desc:?}"
            );

            // 2. Classic out-of-range remainder forgery: find a pixel k with w[k] >= 1, set
            //    w_forged[k] = w[k] - 1 and rem_forged[k] = rem[k] + D >= D (so the linear
            //    relation D * w_forged + rem_forged - shift == T * v STILL holds identically!),
            //    encode rem_forged[k] into the bit-planes using a non-binary entry (>= 2), and
            //    run the full prover. The cubic Booleanity check MUST reject it!
            let forge_k = fx.w.iter().position(|&b| b >= 1).expect("need w[k] >= 1");
            let mut w_forged = fx.w.clone();
            w_forged[forge_k] -= 1;
            let mut rem_forged = fx.rem.clone();
            rem_forged[forge_k] += desc.divisor();
            // Verify the forged (w_forged, rem_forged) satisfies the linear equation modulo P.
            assert_eq!(
                (desc.divisor() as i128) * (w_forged[forge_k] as i128) + (rem_forged[forge_k] as i128),
                (desc.divisor() as i128) * (fx.w[forge_k] as i128) + (fx.rem[forge_k] as i128),
            );
            // Encode `rem_forged[forge_k] = rem[forge_k] + D`:
            // Since D = 2^(L-1) + w_{L-1}, adding 2 to plane L-1 (or 1 to plane L-1 + 1 to
            // lower planes summing to 2^(L-1) = 1 + sum_{0..L-2} 2^l) adds exact value D using
            // small non-binary byte values in [0, 3]!
            let weights = overlap_weights(desc.divisor());
            let l_planes = weights.len();
            let mut forged_planes =
                crate::rangeproof::decompose_remainders_compact(&fx.rem, desc.divisor());
            // D = w_{L-1} + 1 + sum_{b=0}^{L-2} 2^b = w_{L-1} + w_0 + sum_{b=0}^{L-2} w_b.
            forged_planes[l_planes - 1][forge_k] += 1;
            forged_planes[0][forge_k] += 1;
            for b in 0..(l_planes - 1) {
                forged_planes[b][forge_k] += 1;
            }
            let recomposed_forged: u64 = (0..l_planes)
                .map(|l| (forged_planes[l][forge_k] as u64) * weights[l])
                .sum();
            assert_eq!(recomposed_forged, rem_forged[forge_k]);

            let (ell_v, ell_w, r_plane) =
                validate_edit_geometry(&fx.params_v, Some(pr), &fx.desc).unwrap();
            let (forged_proof, _) = prove_edit_from_witness(
                &fx.params_v,
                Some(pr),
                &fx.f,
                &fx.u_v,
                &fx.t_v,
                &fx.desc,
                &w_forged,
                rem_forged,
                Some(forged_planes),
                ell_v,
                ell_w,
                r_plane,
                1,
                Instant::now(),
            );
            assert!(
                !verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &w_forged, &forged_proof),
                "out-of-range rem forgery (rem_k = rem + D) was NOT rejected for {desc:?}"
            );

            // Also test forging `rem_k = D` specifically on a zero-remainder pixel (or constructed image).
            let v_zero = vec![0u8; desc.input_len().unwrap()];
            let (w_z, rem_z) = desc.apply(&v_zero);
            assert_eq!(w_z[0], 0);
            assert_eq!(rem_z[0], desc.shift());

            // 3. Reject tampered `u_rem` (plane commitment).
            let mut bad_urem = fx.proof.clone();
            bad_urem.rem.as_mut().unwrap().u_rem[0].0[0] =
                bad_urem.rem.as_mut().unwrap().u_rem[0].0[0].add(F::ONE);
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_urem));

            // 4. Reject tampered `sc2` round polynomial and `nu_bits`.
            let mut bad_sc2 = fx.proof.clone();
            bad_sc2.rem.as_mut().unwrap().sc2.round_polys[0][2] =
                bad_sc2.rem.as_mut().unwrap().sc2.round_polys[0][2].add(Fq4::U);
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_sc2));

            let mut bad_nu = fx.proof.clone();
            bad_nu.rem.as_mut().unwrap().nu_bits[0] =
                bad_nu.rem.as_mut().unwrap().nu_bits[0].add(Fq4::V);
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_nu));

            // 5. Reject tampered `sc1` round polynomial.
            let mut bad_sc1 = fx.proof.clone();
            bad_sc1.sc1.round_polys[0][1] = bad_sc1.sc1.round_polys[0][1].add(Fq4::ONE);
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_sc1));

            // 6. Reject tampered remainder opening (`t_rem`, `w_evals_rem`, `z_rem`) and image opening (`t_v`, `w_evals_v`, `z_v`).
            let mut bad_trem = fx.proof.clone();
            bad_trem.rem.as_mut().unwrap().t_rem[0][0].0[0] =
                bad_trem.rem.as_mut().unwrap().t_rem[0][0].0[0].add(F::ONE);
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_trem));

            let mut bad_wrem = fx.proof.clone();
            bad_wrem.rem.as_mut().unwrap().w_evals_rem[2][0].0[3] =
                bad_wrem.rem.as_mut().unwrap().w_evals_rem[2][0].0[3].add(F::ONE);
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_wrem));

            let mut bad_zrem = fx.proof.clone();
            bad_zrem.rem.as_mut().unwrap().z_rem[0][0] += 1;
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_zrem));

            let mut bad_zv = fx.proof.clone();
            bad_zv.z_v[0][0] += 1;
            assert!(!verify_edit(&fx.params_v, Some(pr), &fx.u_v, &fx.desc, &fx.w, &bad_zv));

            // 7. Reject commitment to a different image.
            let mut v_alt = fx.v.clone();
            v_alt[0] = v_alt[0].wrapping_add(1);
            let (u_alt, _) = greyhound::commit(&fx.params_v, &pack_image(&v_alt, &fx.params_v));
            assert!(!verify_edit(&fx.params_v, Some(pr), &u_alt, &fx.desc, &fx.w, &fx.proof));
        }
    }

    fn assert_edit_proof_identical(a: &EditProof, b: &EditProof, label: &str) {
        assert_eq!(a.sc1, b.sc1, "sc1 mismatch ({label})");
        assert!(a.t_v == b.t_v, "t_v mismatch ({label})");
        for c in 0..4 {
            assert!(a.w_evals_v[c] == b.w_evals_v[c], "w_evals_v[{c}] mismatch ({label})");
        }
        assert_eq!(a.z_v, b.z_v, "z_v mismatch ({label})");
        match (&a.rem, &b.rem) {
            (None, None) => {}
            (Some(ra), Some(rb)) => {
                assert!(ra.u_rem == rb.u_rem, "u_rem mismatch ({label})");
                assert_eq!(ra.sc2, rb.sc2, "sc2 mismatch ({label})");
                assert_eq!(ra.nu_bits, rb.nu_bits, "nu_bits mismatch ({label})");
                assert!(ra.t_rem == rb.t_rem, "t_rem mismatch ({label})");
                for c in 0..4 {
                    assert!(
                        ra.w_evals_rem[c] == rb.w_evals_rem[c],
                        "w_evals_rem[{c}] mismatch ({label})"
                    );
                }
                assert_eq!(ra.z_rem, rb.z_rem, "z_rem mismatch ({label})");
            }
            _ => panic!("rem presence mismatch ({label})"),
        }
    }

    #[test]
    fn remainder_edits_thread_count_invariance() {
        let thread_counts = [1usize, 2, 3, 7, 16];
        // Irregular dimensions large enough to exercise parallel SC1/SC2/bridge/opening paths
        // across prime, non-dividing, and oversubscribed worker counts.
        let cases = [
            EditDesc::Grayscale { w_in: 97, h_in: 71 },
            EditDesc::BoxBlur { w_in: 41, h_in: 31, channels: 3 },
            EditDesc::Resize { w_in: 45, h_in: 33, channels: 3, w_out: 29, h_out: 23 },
        ];

        for (idx, desc) in cases.into_iter().enumerate() {
            let params_v = default_params_for_edit(&desc, 4, 5, 0xA1_1111, 0xB1_2222);
            let params_rem = default_rem_params_for_edit(&desc, 5, 6, 0xC1_3333, 0xD1_4444);
            let pr = params_rem.as_ref();
            let v = sample_image(desc.input_len().unwrap(), 0x74EE_D001 + idx as u64);
            let f = pack_image(&v, &params_v);
            let (u_v, t_v) = greyhound::commit_with_threads(&params_v, &f, 1);

            let (w_ref, pf_ref, _) =
                prove_edit_with_timings(&params_v, pr, &f, &u_v, &t_v, &desc, 1);
            assert!(
                verify_edit_with_threads(&params_v, pr, &u_v, &desc, &w_ref, &pf_ref, 1),
                "serial verify failed for {desc:?}"
            );

            for &th in &thread_counts {
                let (w_cur, pf_cur, _) =
                    prove_edit_with_timings(&params_v, pr, &f, &u_v, &t_v, &desc, th);
                let label = format!("{desc:?} threads={th}");
                assert_eq!(w_cur, w_ref, "w mismatch ({label})");
                assert_edit_proof_identical(&pf_cur, &pf_ref, &label);
                assert!(
                    verify_edit_with_threads(&params_v, pr, &u_v, &desc, &w_cur, &pf_cur, th),
                    "verify failed ({label})"
                );
            }
        }
    }

    #[test]
    fn edit_proof_bytes_identical_to_baseline() {
        let cases: &[(&str, EditDesc, u64, &str)] = &[
            (
                "crop_32x24",
                EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 6, y0: 4, cw: 18, ch: 14 },
                0xED17_0001,
                "0cf47448162ff63e210c32236af1fa650376440a626e04e6634c8dd776a1f5c0",
            ),
            (
                "gray_48x36",
                EditDesc::Grayscale { w_in: 48, h_in: 36 },
                0xED17_0002,
                "83199e142e9117473954dd71d22124b56b402c15e482e70d7d31c4dcbefcffa1",
            ),
            (
                "gray_irreg_17x13",
                EditDesc::Grayscale { w_in: 17, h_in: 13 },
                0xED17_0003,
                "1e20ba4d94e050619801e4194c6343a4e2a4bd8852e97e9239574b409eaadcfe",
            ),
            (
                "blur_34x26_rgb",
                EditDesc::BoxBlur { w_in: 34, h_in: 26, channels: 3 },
                0xED17_0004,
                "3b29699917cbf7995589c31d88fd82ad12b0c23d7351d1fba2fa69f5cec47599",
            ),
            (
                "blur_irreg_11x9_1ch",
                EditDesc::BoxBlur { w_in: 11, h_in: 9, channels: 1 },
                0xED17_0005,
                "e88903dc0452fc6c05bc710d64af9b5da0d522b62d7174bab076218d5445c82b",
            ),
            (
                "resize_40x30_to_21x17",
                EditDesc::Resize { w_in: 40, h_in: 30, channels: 3, w_out: 21, h_out: 17 },
                0xED17_0006,
                "47588767329705c508a8cd3d9b2aeb224465805828219fc38451ee2a3fd5a298",
            ),
            (
                "resize_irreg_13x11_to_5x4",
                EditDesc::Resize { w_in: 13, h_in: 11, channels: 3, w_out: 5, h_out: 4 },
                0xED17_0007,
                "8defa31d415a6c10b4f67ab42353a648b91bb20b522219a2426a9f5e24507254",
            ),
        ];
        let mut mismatches = 0usize;
        for &(name, desc, seed, expected_hex) in cases {
            let fx = build_edit_fixture(desc, seed);
            let pr = fx.params_rem.as_ref();
            assert!(verify_edit(&fx.params_v, pr, &fx.u_v, &fx.desc, &fx.w, &fx.proof));
            let d = edit_proof_digest(&fx.proof);
            let mut hex = String::with_capacity(64);
            for b in d {
                use std::fmt::Write;
                let _ = write!(&mut hex, "{b:02x}");
            }
            if hex != expected_hex {
                eprintln!("GOLDEN-MISMATCH {name} expected={expected_hex} actual={hex}");
                mismatches += 1;
            }
        }
        assert_eq!(mismatches, 0, "edit proof digest changed");
    }

    #[test]
    fn hash_w_pub_thread_count_invariance() {
        let len = 3 * crate::xof::TREE_LEAF_BYTES + 12_345;
        let w: Vec<u8> = (0..len).map(|i| ((i * 29 + 11) & 0xff) as u8).collect();
        let ref_crop = hash_w_pub(&w, 1);
        let ref_edit = hash_edit_w_pub(&w, 1);
        assert_ne!(ref_crop, ref_edit);
        for &th in &[2usize, 4, 8] {
            assert_eq!(hash_w_pub(&w, th), ref_crop);
            assert_eq!(hash_edit_w_pub(&w, th), ref_edit);
        }
    }
}
