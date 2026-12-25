//! Coefficient-domain Hop 2 commitments and edit operators over 11 binary bit-planes.
//!
//! Intermediate hop commitments encode quantized 4:2:0 DCT coefficients `c in [-1024, 1023]^N`
//! (`N = 384 * mcu_cols * mcu_rows = 1.5 * W * H`, natural `(u, v)` order inside each `8x8`
//! block) as 11 unsigned binary bit-planes of `s = c + 1024 in [0, 2047]`:
//!
//! ```text
//! b_l[k] = ((c[k] + 1024) >> l) & 1 in {0, 1},   l in 0..11,
//! c[k]   = sum_{l=0}^{10} 2^l * b_l[k] - 1024.
//! ```
//!
//! Every `8x8` block holds `64 = D` coefficients, aligning each block with one ring element
//! (`u64` word) per plane in the compact per-plane Greyhound layout: plane `l` occupies chunks
//! `[l * r_plane .. (l + 1) * r_plane]` of width `m` (`r = 11 * r_plane` total chunks).
//!
//! For `D_div = 1` coefficient-domain selection edits (MCU-aligned crop, MCU-aligned redaction
//! to all-zero blocks, and block/MCU pixelation zeroing AC while retaining DC), every plane
//! obeys the same 0/1 selection matrix `T_sel` plus a zero-coefficient offset on plane 10
//! (since `0 + 1024 = 2^{10}`):
//!
//! ```text
//! b_{out, l} = T_sel * b_{in, l} + 1_{[l = 10]} * z_zero,   l in 0..11.
//! ```
//!
//! Batching all 11 planes with a verifier challenge `eta_plane in F_{q^4}` yields one
//! single-plane `SC1` sum-check on the input and one compact-plane Stage-1 opening on each of
//! `u_{h-1}` and `u_h`, inheriting exact binary values plane-by-plane with no `SC2` range check.

use crate::challenge::lane_honest_bounds;
use crate::compress::commit_i16_256_ntt_par;
use crate::fext::Fq4;
use crate::greyhound;
use crate::profile::{absorb_params_digest, MsisInstance, CAM_BV_BLIND_ROLE};
use crate::profile_builder::msis_instance_passes;
use crate::profile_builder::rem_layout_for_output;
use crate::rangeproof::build_col_masks_from_packed_planes;
use crate::rel::{derive_matrix_seed_256_ntt, derive_matrix_seed_ntt};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{eq_table_ext, Transcript};
use crate::xof::Shake256;
use crate::zk;
use zkd_jpeg_core::{
    crop_mcu, pixelate_blocks, pixelate_mcu, redact_mcu, Coeffs, JpegCoreError, McuRect,
    MCU_BLOCKS, MCU_COEFFS,
};

/// Number of unsigned binary bit-planes in a hop coefficient commitment (`c + 1024 in [0, 2047]`).
pub const HOP_COEFF_PLANES: usize = 11;
/// Additive shift mapping `c in [-1024, 1023]` to unsigned `[0, 2047]`.
pub const COEFF_OFFSET: i32 = 1024;
/// Minimum representable quantized DCT coefficient (`-1024`).
pub const COEFF_MIN: i16 = -1024;
/// Maximum representable quantized DCT coefficient (`1023`).
pub const COEFF_MAX: i16 = 1023;
/// Canonical inner commitment rank `kappa_A` for hop commitments (`6-Bin`).
pub const HOP_DEFAULT_KAPPA: usize = 12;
/// Canonical outer commitment rank `kappa_B` for hop commitments (`6-Bin`, `3,072 B`).
pub const HOP_DEFAULT_KAPPA2: usize = 6;
/// Canonical Stage-1 split base `b_z` for binary hop commitments.
pub const HOP_Z_SPLIT_BASE: i64 = 64;
/// Largest inner rank tried by [`HopCommitProfile::derive`].
pub const HOP_MAX_KAPPA: usize = 24;

const HOP_COMMIT_SEED_DOMAIN: &[u8] = b"zkdrk-hop-commit-profile-seed-6bin-v1";
const HOP_COMMIT_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop-commit-profile-digest-6bin-v1";
const HOP2_DESC_ENCODING_DOMAIN: &[u8] = b"zkdrk-hop2-desc-v1";

/// Reasons a Hop 2 commitment or edit statement is rejected before proving or verifying.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hop2Error {
    /// Underlying `zkd-jpeg-core` validation or edit error.
    Jpeg(JpegCoreError),
    /// A DCT coefficient lies outside the 11-bit signed range `[-1024, 1023]`.
    CoeffOutOfRange { index: usize, value: i16 },
    /// Dimension, alignment, or commitment-capacity mismatch.
    Geometry(&'static str),
    /// Malformed or unsupported Hop 2 descriptor.
    Descriptor(&'static str),
    /// Profile derivation or MSIS gate failure.
    Profile(String),
}

impl From<JpegCoreError> for Hop2Error {
    fn from(e: JpegCoreError) -> Self {
        Self::Jpeg(e)
    }
}

impl std::fmt::Display for Hop2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Hop2Error {}

/// Profile of one 11-plane binary hop commitment (`u_h`) for a `width x height` 4:2:0 DCT image.
#[derive(Clone, Debug)]
pub struct HopCommitProfile {
    pub width: usize,
    pub height: usize,
    pub m: usize,
    pub r_plane: usize,
    pub params: greyhound::Params,
    pub seed_b_blind: Option<[u8; 32]>,
    pub zk: bool,
    pub commit_seed: [u8; 32],
    pub digest: [u8; 32],
}

impl HopCommitProfile {
    /// Canonical compact per-plane layout `(m, r_plane)` for a `width x height` 4:2:0 image.
    pub fn canonical_layout(width: usize, height: usize) -> Result<(usize, usize), Hop2Error> {
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;
        let num_coeffs = mcu_cols
            .checked_mul(mcu_rows)
            .and_then(|n| n.checked_mul(MCU_COEFFS))
            .ok_or(Hop2Error::Geometry("coefficient count overflow"))?;
        let rl = rem_layout_for_output(num_coeffs, 1u64 << HOP_COEFF_PLANES)
            .ok_or(Hop2Error::Geometry("no canonical 11-plane layout"))?;
        Ok((rl.m_rem, rl.r_plane))
    }

    /// Derive the canonical `6-Bin` hop commitment profile for `width x height`: outer rank
    /// `kappa2 = 6` and, in zero-knowledge mode, the smallest inner rank `kappa >= 12` at which
    /// the two-sided binding instance of the hop that outputs the commitment
    /// ([`Self::output_binding_instance`]) passes the Module-SIS gate (`kappa = 12` up to and
    /// including 30 MP).
    pub fn derive(width: usize, height: usize, zk: bool) -> Result<Self, Hop2Error> {
        if !zk {
            return Self::derive_with_ranks(width, height, HOP_DEFAULT_KAPPA, HOP_DEFAULT_KAPPA2, zk);
        }
        for kappa in HOP_DEFAULT_KAPPA..=HOP_MAX_KAPPA {
            let p = Self::derive_with_ranks(width, height, kappa, HOP_DEFAULT_KAPPA2, zk)?;
            if msis_instance_passes(&p.output_binding_instance()) {
                return Ok(p);
            }
        }
        Err(Hop2Error::Profile(format!(
            "no inner rank up to {HOP_MAX_KAPPA} binds a {width}x{height} hop commitment"
        )))
    }

    /// Level-0 segment bounds `(beta_z0, beta_z1)` of the two halves of the split Stage-1 response
    /// `z = z_0 + b z_1` (`b = HOP_Z_SPLIT_BASE`) of an opening of this commitment.
    pub fn z_segment_bounds(&self) -> (u64, u64) {
        let (z0_sq, z1_sq) = crate::hop2_proof::hop_z_parts_sq(&self.params, HOP_Z_SPLIT_BASE);
        (crate::rel::ceil_isqrt(z0_sq) as u64, crate::rel::ceil_isqrt(z1_sq) as u64)
    }

    /// Two-sided Module-SIS instance of the inner matrix `A` for the hop that outputs this
    /// commitment, whose Level-0 norm check bounds the response halves by
    /// [`Self::z_segment_bounds`].
    pub fn output_binding_instance(&self) -> MsisInstance {
        let (b0, b1) = self.z_segment_bounds();
        MsisInstance {
            name: "out_A".into(),
            rank: self.params.kappa,
            width: self.params.m,
            l2_radius: crate::hop2_proof::hop_inner_two_sided_radius(b0, b1, HOP_Z_SPLIT_BASE),
        }
    }

    /// Derive a hop commitment profile for `width x height` with explicit ranks `(kappa, kappa2)`.
    pub fn derive_with_ranks(
        width: usize,
        height: usize,
        kappa: usize,
        kappa2: usize,
        zk: bool,
    ) -> Result<Self, Hop2Error> {
        let (m, r_plane) = Self::canonical_layout(width, height)?;
        if kappa == 0 || kappa2 == 0 || kappa >= m {
            return Err(Hop2Error::Geometry("invalid commitment ranks"));
        }
        let r = HOP_COEFF_PLANES
            .checked_mul(r_plane)
            .ok_or(Hop2Error::Geometry("chunk count overflow"))?;

        let mut xof = Shake256::new();
        xof.absorb(HOP_COMMIT_SEED_DOMAIN);
        for v in [width, height, m, r_plane, kappa, kappa2] {
            xof.absorb(&(v as u64).to_le_bytes());
        }
        xof.absorb(&[zk as u8]);
        let mut commit_seed = [0u8; 32];
        xof.squeeze(&mut commit_seed);

        let (beta_sq, linf_cap) = lane_honest_bounds(m, r, 1);
        let params = greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: derive_matrix_seed_ntt(&commit_seed, 0, b"hop_A"),
            seed_b: derive_matrix_seed_ntt(&commit_seed, 0, b"hop_B"),
            beta_sq,
            linf_cap,
        };
        let seed_b_blind = zk.then(|| derive_matrix_seed_256_ntt(&commit_seed, 0, CAM_BV_BLIND_ROLE));

        let mut dx = Shake256::new();
        dx.absorb(HOP_COMMIT_DIGEST_DOMAIN);
        for v in [width, height, m, r_plane, HOP_COEFF_PLANES] {
            dx.absorb(&(v as u64).to_le_bytes());
        }
        dx.absorb(&[zk as u8]);
        dx.absorb(&commit_seed);
        absorb_params_digest(&mut dx, &params);
        if let Some(sb) = &seed_b_blind {
            dx.absorb(sb);
        }
        let mut digest = [0u8; 32];
        dx.squeeze(&mut digest);

        Ok(Self {
            width,
            height,
            m,
            r_plane,
            params,
            seed_b_blind,
            zk,
            commit_seed,
            digest,
        })
    }

    /// Number of quantized DCT coefficients (`1.5 * width * height`).
    #[inline]
    pub fn num_coeffs(&self) -> usize {
        (self.width / 16) * (self.height / 16) * MCU_COEFFS
    }

    /// Number of `8x8` blocks (`num_coeffs / 64`).
    #[inline]
    pub fn num_blocks(&self) -> usize {
        (self.width / 16) * (self.height / 16) * MCU_BLOCKS
    }

    /// Single-plane multilinear hypercube dimension `ell_plane = 6 + log2(m) + ceil(log2(r_plane))`.
    #[inline]
    pub fn ell_plane(&self) -> usize {
        6 + self.m.trailing_zeros() as usize
            + self.r_plane.next_power_of_two().trailing_zeros() as usize
    }

    /// Number of `A_4` outer blinding ring columns (`32 * kappa2 + 5` in ZK, `0` in non-ZK).
    #[inline]
    pub fn blind_cols(&self) -> usize {
        if self.zk {
            zk::cam_blind_cols(self.params.kappa2)
        } else {
            0
        }
    }

    /// Validate `coeffs` and pack its shifted values `c + 1024 in [0, 2047]` into 11 bit-packed
    /// `u64` planes (`packed_planes[plane][block]`) and column-major `col_masks[col * r + chunk]`.
    pub fn pack_coeffs(
        &self,
        coeffs: &Coeffs,
        threads: usize,
    ) -> Result<(Vec<Vec<u64>>, Vec<u64>), Hop2Error> {
        coeffs.validate()?;
        if coeffs.width != self.width || coeffs.height != self.height {
            return Err(Hop2Error::Geometry("coefficient dimensions do not match profile"));
        }
        let n_blocks = coeffs.blocks.len();
        debug_assert_eq!(n_blocks, self.num_blocks());
        if n_blocks > self.m * self.r_plane {
            return Err(Hop2Error::Geometry("coefficients exceed commitment capacity"));
        }

        let pack_block_scalar =
            |blk_idx: usize, blk: &[i16; D]| -> Result<[u64; HOP_COEFF_PLANES], Hop2Error> {
                let mut words = [0u64; HOP_COEFF_PLANES];
                for (f, &c) in blk.iter().enumerate() {
                    if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                        return Err(Hop2Error::CoeffOutOfRange { index: blk_idx * D + f, value: c });
                    }
                    let shifted = (i32::from(c) + COEFF_OFFSET) as u64;
                    for (plane, word) in words.iter_mut().enumerate() {
                        *word |= ((shifted >> plane) & 1) << f;
                    }
                }
                Ok(words)
            };

        let use_simd = if cfg!(target_arch = "aarch64") {
            greyhound::a64_commit_kernel_on(greyhound::A64_K_TRANSPOSE)
                && !crate::mac16::crt2::in_order_arm_core()
        } else {
            true
        };
        let pack_block =
            |blk_idx: usize, blk: &[i16; D]| -> Result<[u64; HOP_COEFF_PLANES], Hop2Error> {
                if use_simd {
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if crate::mac16::crt2::avx512::enabled() {
                        // SAFETY: AVX-512BW is checked by `avx512::enabled()`.
                        if let Some(words) = unsafe { pack_hop_block_avx512(blk) } {
                            return Ok(words);
                        }
                        return pack_block_scalar(blk_idx, blk);
                    }
                    #[cfg(target_arch = "x86_64")]
                    if crate::simd::avx2_allowed() {
                        // SAFETY: AVX2 is checked above.
                        if let Some(words) = unsafe { pack_hop_block_avx2(blk) } {
                            return Ok(words);
                        }
                        return pack_block_scalar(blk_idx, blk);
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: NEON is baseline on AArch64.
                        if let Some(words) = unsafe { pack_hop_block_neon(blk) } {
                            return Ok(words);
                        }
                        return pack_block_scalar(blk_idx, blk);
                    }
                }
                pack_block_scalar(blk_idx, blk)
            };

        let mut packed_planes: Vec<Vec<u64>> =
            (0..HOP_COEFF_PLANES).map(|_| vec![0u64; n_blocks]).collect();
        if use_simd && n_blocks > 0 {
            let workers = threads.max(1).min(n_blocks.div_ceil(256).max(1));
            let blocks_per = crate::pool::split_len(n_blocks, workers);
            let mut worker_dsts: Vec<Vec<&mut [u64]>> = (0..n_blocks.div_ceil(blocks_per))
                .map(|_| Vec::with_capacity(HOP_COEFF_PLANES))
                .collect();
            for pl in &mut packed_planes {
                for (tid, sl) in pl.chunks_mut(blocks_per).enumerate() {
                    worker_dsts[tid].push(sl);
                }
            }
            let blocks = &coeffs.blocks[..];
            let pack_ref = &pack_block;
            let errs = crate::pool::par_map_items(workers, worker_dsts, |tid, mut dsts| {
                let lo = tid * blocks_per;
                let count = dsts[0].len();
                for local in 0..count {
                    let words = pack_ref(lo + local, &blocks[lo + local])?;
                    for (plane, dst_pl) in dsts.iter_mut().enumerate() {
                        dst_pl[local] = words[plane];
                    }
                }
                Ok::<(), Hop2Error>(())
            });
            for res in errs {
                res?;
            }
        } else {
            // Block ranges in parallel; each range writes its own slice of every plane.
            let blocks = &coeffs.blocks[..];
            let parts = crate::pool::par_map_range(threads.max(1), n_blocks, |lo, hi| {
                (lo..hi).map(|i| pack_block(i, &blocks[i])).collect::<Result<Vec<_>, _>>().map(|w| (lo, w))
            });
            let parts = parts.into_iter().collect::<Result<Vec<_>, _>>()?;
            crate::pool::par_chunks_mut(threads.max(1), &mut packed_planes, 1, |plane, dst| {
                for (lo, words) in &parts {
                    for (k, w) in words.iter().enumerate() {
                        dst[0][lo + k] = w[plane];
                    }
                }
            });
        }

        let col_masks =
            build_col_masks_from_packed_planes(&packed_planes, self.m, self.r_plane, threads);
        Ok((packed_planes, col_masks))
    }

    /// Whether `planes` are the bit planes [`Self::pack_coeffs`] builds from `coeffs`, checked
    /// block by block without building them; errors as [`Self::pack_coeffs`] on invalid
    /// coefficients.
    pub fn planes_encode(&self, coeffs: &Coeffs, planes: &[Vec<u64>], threads: usize) -> Result<bool, Hop2Error> {
        coeffs.validate()?;
        if coeffs.width != self.width || coeffs.height != self.height {
            return Err(Hop2Error::Geometry("coefficient dimensions do not match profile"));
        }
        let n_blocks = coeffs.blocks.len();
        if n_blocks > self.m * self.r_plane {
            return Err(Hop2Error::Geometry("coefficients exceed commitment capacity"));
        }
        if planes.len() != HOP_COEFF_PLANES || planes.iter().any(|p| p.len() != n_blocks) {
            return Ok(false);
        }
        let blocks = &coeffs.blocks[..];
        let parts = crate::pool::par_map_range(threads.max(1), n_blocks, |lo, hi| {
            let mut equal = true;
            for (i, blk) in blocks.iter().enumerate().take(hi).skip(lo) {
                let mut words = [0u64; HOP_COEFF_PLANES];
                for (f, &c) in blk.iter().enumerate() {
                    if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                        return Err(Hop2Error::CoeffOutOfRange { index: i * D + f, value: c });
                    }
                    let shifted = (i32::from(c) + COEFF_OFFSET) as u64;
                    for (plane, word) in words.iter_mut().enumerate() {
                        *word |= ((shifted >> plane) & 1) << f;
                    }
                }
                equal &= words.iter().zip(planes).all(|(w, p)| *w == p[i]);
            }
            Ok(equal)
        });
        let mut equal = true;
        for p in parts {
            equal &= p?;
        }
        Ok(equal)
    }

    /// Commit to `coeffs` in the 11-plane binary encoding, adding deterministic `A_4` outer
    /// blinding from `blind_seed` iff `self.zk` is true.
    pub fn commit(
        &self,
        coeffs: &Coeffs,
        blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
        threads: usize,
    ) -> Result<HopCommitment, Hop2Error> {
        if self.zk != blind_seed.is_some() {
            return Err(Hop2Error::Geometry("blinding seed presence must match profile zk mode"));
        }
        let sp = crate::vtime::span("pack");
        let (packed_planes, col_masks) = self.pack_coeffs(coeffs, threads)?;
        sp.stop();
        let sp = crate::vtime::span("bits");
        let (mut u, t, _, _) =
            greyhound::commit_bits_col_masks_ntt_with_timings(&self.params, &col_masks, threads);
        sp.stop();
        let _sp = crate::vtime::span("blind");
        if let (true, Some(seed), Some(sb)) = (self.zk, blind_seed, self.seed_b_blind) {
            let mut r_hop = zk::sample_cam_blinding(seed, self.blind_cols());
            let ub = commit_i16_256_ntt_par(&sb, self.params.kappa2, &r_hop, threads);
            zk::zeroize_i16_polys(&mut r_hop);
            for (dst, b) in u.iter_mut().zip(ub.iter()) {
                *dst = dst.add(b);
            }
        }
        Ok(HopCommitment { u, t, packed_planes, col_masks })
    }
}

/// Pack 64 signed 11-bit DCT coefficients `blk[0..64]` (`[-1024, 1023]`) into 11 `u64` bit-planes
/// using AVX-512BW 16-bit mask tests; returns `None` if any lane lies outside `[COEFF_MIN, COEFF_MAX]`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_hop_block_avx512(blk: &[i16; D]) -> Option<[u64; HOP_COEFF_PLANES]> {
    use core::arch::x86_64::*;
    let p = blk.as_ptr() as *const __m512i;
    let c0 = _mm512_loadu_si512(p);
    let c1 = _mm512_loadu_si512(p.add(1));
    let vmin = _mm512_set1_epi16(COEFF_MIN);
    let vmax = _mm512_set1_epi16(COEFF_MAX);
    let bad0 = _mm512_cmplt_epi16_mask(c0, vmin) | _mm512_cmpgt_epi16_mask(c0, vmax);
    let bad1 = _mm512_cmplt_epi16_mask(c1, vmin) | _mm512_cmpgt_epi16_mask(c1, vmax);
    if (bad0 | bad1) != 0 {
        return None;
    }
    let off = _mm512_set1_epi16(COEFF_OFFSET as i16);
    let s0 = _mm512_add_epi16(c0, off);
    let s1 = _mm512_add_epi16(c1, off);
    let mut words = [0u64; HOP_COEFF_PLANES];
    for (plane, dst) in words.iter_mut().enumerate() {
        let m = _mm512_set1_epi16(1i16 << plane);
        let lo = _mm512_test_epi16_mask(s0, m) as u64;
        let hi = _mm512_test_epi16_mask(s1, m) as u64;
        *dst = lo | (hi << 32);
    }
    Some(words)
}

/// Pack 64 signed 11-bit DCT coefficients `blk[0..64]` (`[-1024, 1023]`) into 11 `u64` bit-planes
/// using AVX2/SSE2 signed saturation + byte movemask; returns `None` if any lane is out of range.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_hop_block_avx2(blk: &[i16; D]) -> Option<[u64; HOP_COEFF_PLANES]> {
    use core::arch::x86_64::*;
    let p = blk.as_ptr() as *const __m256i;
    let c0 = _mm256_loadu_si256(p);
    let c1 = _mm256_loadu_si256(p.add(1));
    let vmin = _mm256_set1_epi16(COEFF_MIN);
    let vmax = _mm256_set1_epi16(COEFF_MAX);
    let bad0 = _mm256_or_si256(_mm256_cmpgt_epi16(vmin, c0), _mm256_cmpgt_epi16(c0, vmax));
    let bad1 = _mm256_or_si256(_mm256_cmpgt_epi16(vmin, c1), _mm256_cmpgt_epi16(c1, vmax));
    if _mm256_testz_si256(_mm256_or_si256(bad0, bad1), _mm256_or_si256(bad0, bad1)) == 0 {
        return None;
    }
    let off = _mm256_set1_epi16(COEFF_OFFSET as i16);
    let y0 = _mm256_add_epi16(c0, off);
    let y1 = _mm256_add_epi16(c1, off);
    let q0 = _mm256_castsi256_si128(y0);
    let q1 = _mm256_extracti128_si256::<1>(y0);
    let q2 = _mm256_castsi256_si128(y1);
    let q3 = _mm256_extracti128_si256::<1>(y1);
    let zero = _mm_setzero_si128();
    let mut words = [0u64; HOP_COEFF_PLANES];
    for (plane, dst) in words.iter_mut().enumerate() {
        let m = _mm_set1_epi16(1i16 << plane);
        let n0 = _mm_sub_epi16(zero, _mm_and_si128(q0, m));
        let n1 = _mm_sub_epi16(zero, _mm_and_si128(q1, m));
        let n2 = _mm_sub_epi16(zero, _mm_and_si128(q2, m));
        let n3 = _mm_sub_epi16(zero, _mm_and_si128(q3, m));
        let b01 = (_mm_movemask_epi8(_mm_packs_epi16(n0, n1)) as u16) as u64;
        let b23 = (_mm_movemask_epi8(_mm_packs_epi16(n2, n3)) as u16) as u64;
        let p4 = blk.as_ptr().add(32) as *const __m256i;
        let c2 = _mm256_loadu_si256(p4);
        let c3 = _mm256_loadu_si256(p4.add(1));
        if plane == 0 {
            let bad2 = _mm256_or_si256(_mm256_cmpgt_epi16(vmin, c2), _mm256_cmpgt_epi16(c2, vmax));
            let bad3 = _mm256_or_si256(_mm256_cmpgt_epi16(vmin, c3), _mm256_cmpgt_epi16(c3, vmax));
            let bad23 = _mm256_or_si256(bad2, bad3);
            if _mm256_testz_si256(bad23, bad23) == 0 {
                return None;
            }
        }
        let y2 = _mm256_add_epi16(c2, off);
        let y3 = _mm256_add_epi16(c3, off);
        let n4 = _mm_sub_epi16(zero, _mm_and_si128(_mm256_castsi256_si128(y2), m));
        let n5 = _mm_sub_epi16(zero, _mm_and_si128(_mm256_extracti128_si256::<1>(y2), m));
        let n6 = _mm_sub_epi16(zero, _mm_and_si128(_mm256_castsi256_si128(y3), m));
        let n7 = _mm_sub_epi16(zero, _mm_and_si128(_mm256_extracti128_si256::<1>(y3), m));
        let b45 = (_mm_movemask_epi8(_mm_packs_epi16(n4, n5)) as u16) as u64;
        let b67 = (_mm_movemask_epi8(_mm_packs_epi16(n6, n7)) as u16) as u64;
        *dst = b01 | (b23 << 16) | (b45 << 32) | (b67 << 48);
    }
    Some(words)
}

/// Pack 64 signed 11-bit DCT coefficients `blk[0..64]` (`[-1024, 1023]`) into 11 `u64` bit-planes
/// on AArch64 NEON using `vtstq_u16` + disjoint power-of-two lane weights; returns `None` if any
/// coefficient lies outside `[COEFF_MIN, COEFF_MAX]`.
#[cfg(target_arch = "aarch64")]
unsafe fn pack_hop_block_neon(blk: &[i16; D]) -> Option<[u64; HOP_COEFF_PLANES]> {
    use core::arch::aarch64::*;
    const W0: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    const W1: [u16; 8] = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

    let vmin = vdupq_n_s16(COEFF_MIN);
    let vmax = vdupq_n_s16(COEFF_MAX);
    let off = vdupq_n_s16(COEFF_OFFSET as i16);
    let p = blk.as_ptr();
    let mut s = [vdupq_n_u16(0); 8];
    let mut bad = vdupq_n_u16(0);
    for (i, slot) in s.iter_mut().enumerate() {
        let c = vld1q_s16(p.add(i * 8));
        bad = vorrq_u16(bad, vorrq_u16(vcltq_s16(c, vmin), vcgtq_s16(c, vmax)));
        *slot = vreinterpretq_u16_s16(vaddq_s16(c, off));
    }
    if vmaxvq_u16(bad) != 0 {
        return None;
    }
    let w0 = vld1q_u16(W0.as_ptr());
    let w1 = vld1q_u16(W1.as_ptr());
    let mut words = [0u64; HOP_COEFF_PLANES];
    for (plane, dst) in words.iter_mut().enumerate() {
        let mb = vdupq_n_u16(1u16 << plane);
        let q0 = vaddvq_u16(vorrq_u16(vandq_u16(vtstq_u16(s[0], mb), w0), vandq_u16(vtstq_u16(s[1], mb), w1))) as u64;
        let q1 = vaddvq_u16(vorrq_u16(vandq_u16(vtstq_u16(s[2], mb), w0), vandq_u16(vtstq_u16(s[3], mb), w1))) as u64;
        let q2 = vaddvq_u16(vorrq_u16(vandq_u16(vtstq_u16(s[4], mb), w0), vandq_u16(vtstq_u16(s[5], mb), w1))) as u64;
        let q3 = vaddvq_u16(vorrq_u16(vandq_u16(vtstq_u16(s[6], mb), w0), vandq_u16(vtstq_u16(s[7], mb), w1))) as u64;
        *dst = q0 | (q1 << 16) | (q2 << 32) | (q3 << 48);
    }
    Some(words)
}

/// Opening material and public digest `u` for one 11-plane hop coefficient commitment.
#[derive(Clone)]
pub struct HopCommitment {
    /// Public outer commitment `u in R_q^{kappa2}` (`3,072 B` at `kappa2 = 6`).
    pub u: Vec<Rq>,
    /// Inner chunk commitments `t[chunk][row] in R_q^{kappa}` (`r = 11 * r_plane` chunks).
    pub t: Vec<Vec<Rq>>,
    /// Compact bit-packed planes `packed_planes[0..11][0..num_blocks]`.
    pub packed_planes: Vec<Vec<u64>>,
    /// Column-major bitmasks `col_masks[col * r + chunk]` for zero-copy Stage-1 folding/opening.
    pub col_masks: Vec<u64>,
}

/// Unpack a contiguous range of blocks from the 11 bit-planes into `out` (scalar reference).
#[cfg(any(not(target_arch = "aarch64"), test))]
fn unpack_range_scalar(
    planes: &[&[u64]; HOP_COEFF_PLANES],
    lo: usize,
    out: &mut [core::mem::MaybeUninit<[i16; D]>],
) {
    for (local, dst) in out.iter_mut().enumerate() {
        let b = lo + local;
        let mut blk = [-COEFF_OFFSET as i16; D];
        for (plane, &p) in planes.iter().enumerate() {
            let mut bits = p[b];
            let bit_val = 1i16 << plane;
            while bits != 0 {
                let f = bits.trailing_zeros() as usize;
                blk[f] += bit_val;
                bits &= bits - 1;
            }
        }
        dst.write(blk);
    }
}

/// Unpack a contiguous range of blocks from the 11 bit-planes into `out` using AVX-512BW masked adds.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn unpack_range_avx512(
    planes: &[&[u64]; HOP_COEFF_PLANES],
    lo: usize,
    out: &mut [core::mem::MaybeUninit<[i16; D]>],
) {
    use core::arch::x86_64::*;
    assert!(planes.iter().all(|p| lo.saturating_add(out.len()) <= p.len()));
    let base = _mm512_set1_epi16(-COEFF_OFFSET as i16);
    let one = _mm512_set1_epi16(1);
    for (local, dst) in out.iter_mut().enumerate() {
        let b = lo + local;
        let mut s0 = base;
        let mut s1 = base;
        let mut bit = one;
        for p in planes {
            let w = *p.get_unchecked(b);
            s0 = _mm512_mask_add_epi16(s0, w as u32, s0, bit);
            s1 = _mm512_mask_add_epi16(s1, (w >> 32) as u32, s1, bit);
            bit = _mm512_add_epi16(bit, bit);
        }
        let ptr = dst.as_mut_ptr() as *mut __m512i;
        _mm512_storeu_si512(ptr, s0);
        _mm512_storeu_si512(ptr.add(1), s1);
    }
}

/// Unpack a contiguous range of blocks from the 11 bit-planes into `out` using AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_range_avx2(
    planes: &[&[u64]; HOP_COEFF_PLANES],
    lo: usize,
    out: &mut [core::mem::MaybeUninit<[i16; D]>],
) {
    use core::arch::x86_64::*;
    assert!(planes.iter().all(|p| lo.saturating_add(out.len()) <= p.len()));
    const BIT_POS: [i16; 16] = [
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, i16::MIN,
    ];
    let bpos = _mm256_loadu_si256(BIT_POS.as_ptr() as *const __m256i);
    let base = _mm256_set1_epi16(-COEFF_OFFSET as i16);
    let one = _mm256_set1_epi16(1);
    for (local, dst) in out.iter_mut().enumerate() {
        let b = lo + local;
        let mut s0 = base;
        let mut s1 = base;
        let mut s2 = base;
        let mut s3 = base;
        let mut bit = one;
        for p in planes {
            let w = *p.get_unchecked(b);
            let m0 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(w as i16), bpos), bpos);
            let m1 = _mm256_cmpeq_epi16(
                _mm256_and_si256(_mm256_set1_epi16((w >> 16) as i16), bpos),
                bpos,
            );
            let m2 = _mm256_cmpeq_epi16(
                _mm256_and_si256(_mm256_set1_epi16((w >> 32) as i16), bpos),
                bpos,
            );
            let m3 = _mm256_cmpeq_epi16(
                _mm256_and_si256(_mm256_set1_epi16((w >> 48) as i16), bpos),
                bpos,
            );
            s0 = _mm256_add_epi16(s0, _mm256_and_si256(m0, bit));
            s1 = _mm256_add_epi16(s1, _mm256_and_si256(m1, bit));
            s2 = _mm256_add_epi16(s2, _mm256_and_si256(m2, bit));
            s3 = _mm256_add_epi16(s3, _mm256_and_si256(m3, bit));
            bit = _mm256_add_epi16(bit, bit);
        }
        let ptr = dst.as_mut_ptr() as *mut __m256i;
        _mm256_storeu_si256(ptr, s0);
        _mm256_storeu_si256(ptr.add(1), s1);
        _mm256_storeu_si256(ptr.add(2), s2);
        _mm256_storeu_si256(ptr.add(3), s3);
    }
}

/// Unpack a contiguous range of blocks from the 11 bit-planes into `out` using AArch64 NEON.
#[cfg(target_arch = "aarch64")]
unsafe fn unpack_range_neon(
    planes: &[&[u64]; HOP_COEFF_PLANES],
    lo: usize,
    out: &mut [core::mem::MaybeUninit<[i16; D]>],
) {
    use core::arch::aarch64::*;
    assert!(planes.iter().all(|p| lo.saturating_add(out.len()) <= p.len()));
    const W0: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    const W1: [u16; 8] = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
    let w0 = vld1q_u16(W0.as_ptr());
    let w1 = vld1q_u16(W1.as_ptr());
    let off = vdupq_n_s16(COEFF_OFFSET as i16);
    let zero = vdupq_n_u16(0);
    let one = vdupq_n_u16(1);
    for (local, dst) in out.iter_mut().enumerate() {
        let b = lo + local;
        let mut s = [zero; 8];
        let mut bit = one;
        for p in planes {
            let w = *p.get_unchecked(b);
            let q0 = vdupq_n_u16(w as u16);
            let q1 = vdupq_n_u16((w >> 16) as u16);
            let q2 = vdupq_n_u16((w >> 32) as u16);
            let q3 = vdupq_n_u16((w >> 48) as u16);
            s[0] = vorrq_u16(s[0], vandq_u16(vtstq_u16(q0, w0), bit));
            s[1] = vorrq_u16(s[1], vandq_u16(vtstq_u16(q0, w1), bit));
            s[2] = vorrq_u16(s[2], vandq_u16(vtstq_u16(q1, w0), bit));
            s[3] = vorrq_u16(s[3], vandq_u16(vtstq_u16(q1, w1), bit));
            s[4] = vorrq_u16(s[4], vandq_u16(vtstq_u16(q2, w0), bit));
            s[5] = vorrq_u16(s[5], vandq_u16(vtstq_u16(q2, w1), bit));
            s[6] = vorrq_u16(s[6], vandq_u16(vtstq_u16(q3, w0), bit));
            s[7] = vorrq_u16(s[7], vandq_u16(vtstq_u16(q3, w1), bit));
            bit = vaddq_u16(bit, bit);
        }
        let ptr = dst.as_mut_ptr() as *mut i16;
        for (i, &v) in s.iter().enumerate() {
            vst1q_s16(ptr.add(i * 8), vsubq_s16(vreinterpretq_s16_u16(v), off));
        }
    }
}

#[inline]
fn unpack_range(
    planes: &[&[u64]; HOP_COEFF_PLANES],
    lo: usize,
    out: &mut [core::mem::MaybeUninit<[i16; D]>],
) {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512bw_allowed() {
        // SAFETY: `avx512bw_allowed()` verified AVX-512F + AVX-512BW; `lo + out.len() <= p.len()`.
        unsafe { unpack_range_avx512(planes, lo, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: `avx2_allowed()` verified AVX2; `lo + out.len() <= p.len()`.
        unsafe { unpack_range_avx2(planes, lo, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64; `lo + out.len() <= p.len()`.
        unsafe { unpack_range_neon(planes, lo, out) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    unpack_range_scalar(planes, lo, out);
}

impl HopCommitment {
    /// The committed coefficients of a `width x height` image, read back from the bit planes
    /// (the inverse of [`HopCommitProfile::pack_coeffs`]).
    pub fn unpack_coeffs(&self, width: usize, height: usize, threads: usize) -> Result<Coeffs, Hop2Error> {
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(width, height)?;
        let n_blocks = mcu_cols * mcu_rows * 6;
        if self.packed_planes.len() != HOP_COEFF_PLANES || self.packed_planes.iter().any(|p| p.len() != n_blocks) {
            return Err(Hop2Error::Geometry("bit planes do not match the image"));
        }
        let planes: [&[u64]; HOP_COEFF_PLANES] =
            core::array::from_fn(|p| self.packed_planes[p].as_slice());
        let mut blocks = crate::pool::alloc_uninit_vec::<[i16; D]>(n_blocks);
        if n_blocks > 0 {
            let th = threads.max(1);
            let chunk = crate::pool::split_len(n_blocks, th).max(256);
            crate::pool::par_chunks_mut(th, &mut blocks, chunk, |ci, out| {
                unpack_range(&planes, ci * chunk, out);
            });
        }
        // SAFETY: `par_chunks_mut` initialized every element in `0..n_blocks` via `unpack_range`.
        let blocks = unsafe { crate::pool::assume_init_vec(blocks) };
        Ok(Coeffs { width, height, mcu_cols, mcu_rows, blocks })
    }
}

/// Public edit descriptor for a Hop 2 coefficient-domain selection edit (`D_div = 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hop2Desc {
    /// MCU-aligned crop (`zkd_jpeg_core::crop_mcu`).
    Crop {
        in_width: usize,
        in_height: usize,
        rect: McuRect,
    },
    /// MCU-aligned solid-128 redaction (`zkd_jpeg_core::redact_mcu`).
    Redact {
        width: usize,
        height: usize,
        boxes: Vec<McuRect>,
    },
    /// MCU-box pixelation (`zkd_jpeg_core::pixelate_mcu`): preserve DC, zero AC.
    PixelateMcu {
        width: usize,
        height: usize,
        boxes: Vec<McuRect>,
    },
    /// Arbitrary `8x8` block-mask pixelation (`zkd_jpeg_core::pixelate_blocks`): preserve DC, zero AC.
    PixelateBlocks {
        width: usize,
        height: usize,
        block_mask: Vec<bool>,
    },
}

impl Hop2Desc {
    /// Explicit transcript mode tag preventing cross-mode replay.
    #[inline]
    pub const fn edit_mode_tag(&self) -> u8 {
        match self {
            Self::Crop { .. } => 1,
            Self::Redact { .. } => 2,
            Self::PixelateMcu { .. } => 3,
            Self::PixelateBlocks { .. } => 4,
        }
    }

    /// Input image dimensions `(width, height)` in pixels.
    #[inline]
    pub const fn in_dims(&self) -> (usize, usize) {
        match self {
            Self::Crop { in_width, in_height, .. } => (*in_width, *in_height),
            Self::Redact { width, height, .. }
            | Self::PixelateMcu { width, height, .. }
            | Self::PixelateBlocks { width, height, .. } => (*width, *height),
        }
    }

    /// Output image dimensions `(width, height)` in pixels.
    #[inline]
    pub const fn out_dims(&self) -> (usize, usize) {
        match self {
            Self::Crop { rect, .. } => (rect.mcu_w * 16, rect.mcu_h * 16),
            Self::Redact { width, height, .. }
            | Self::PixelateMcu { width, height, .. }
            | Self::PixelateBlocks { width, height, .. } => (*width, *height),
        }
    }

    /// Validate dimensions, alignment, rectangles, and mask lengths against `zkd-jpeg-core` rules.
    pub fn validate(&self) -> Result<(), Hop2Error> {
        let (in_w, in_h) = self.in_dims();
        let (mcu_cols, mcu_rows) = Coeffs::validate_dimensions(in_w, in_h)?;
        match self {
            Self::Crop { rect, .. } => {
                rect.validate(mcu_cols, mcu_rows)?;
                let (out_w, out_h) = self.out_dims();
                Coeffs::validate_dimensions(out_w, out_h)?;
            }
            Self::Redact { boxes, .. } | Self::PixelateMcu { boxes, .. } => {
                for b in boxes {
                    b.validate(mcu_cols, mcu_rows)?;
                }
            }
            Self::PixelateBlocks { block_mask, .. } => {
                let expected = mcu_cols * mcu_rows * MCU_BLOCKS;
                if block_mask.len() != expected {
                    return Err(Hop2Error::Descriptor("block_mask length does not match block count"));
                }
            }
        }
        Ok(())
    }

    /// Canonical little-endian wire encoding of every field of this descriptor.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(HOP2_DESC_ENCODING_DOMAIN);
        out.push(self.edit_mode_tag());
        let (in_w, in_h) = self.in_dims();
        out.extend_from_slice(&(in_w as u64).to_le_bytes());
        out.extend_from_slice(&(in_h as u64).to_le_bytes());
        let encode_rect = |buf: &mut Vec<u8>, r: McuRect| {
            for v in [r.mcu_x, r.mcu_y, r.mcu_w, r.mcu_h] {
                buf.extend_from_slice(&(v as u64).to_le_bytes());
            }
        };
        match self {
            Self::Crop { rect, .. } => encode_rect(&mut out, *rect),
            Self::Redact { boxes, .. } | Self::PixelateMcu { boxes, .. } => {
                out.extend_from_slice(&(boxes.len() as u64).to_le_bytes());
                for &r in boxes {
                    encode_rect(&mut out, r);
                }
            }
            Self::PixelateBlocks { block_mask, .. } => {
                out.extend_from_slice(&(block_mask.len() as u64).to_le_bytes());
                let n_bytes = block_mask.len().div_ceil(8);
                let start = out.len();
                out.resize(start + n_bytes, 0);
                for (i, &bit) in block_mask.iter().enumerate() {
                    if bit {
                        out[start + i / 8] |= 1u8 << (i % 8);
                    }
                }
            }
        }
        out
    }

    /// Execute the reference `zkd-jpeg-core` coefficient-domain edit on `src`.
    pub fn apply(&self, src: &Coeffs) -> Result<Coeffs, Hop2Error> {
        self.validate()?;
        let (in_w, in_h) = self.in_dims();
        if src.width != in_w || src.height != in_h {
            return Err(Hop2Error::Geometry("input Coeffs dimensions do not match descriptor"));
        }
        let out = match self {
            Self::Crop { rect, .. } => crop_mcu(src, *rect)?,
            Self::Redact { boxes, .. } => redact_mcu(src, boxes)?,
            Self::PixelateMcu { boxes, .. } => pixelate_mcu(src, boxes)?,
            Self::PixelateBlocks { block_mask, .. } => pixelate_blocks(src, block_mask)?,
        };
        Ok(out)
    }
}

/// Per-block action of a `D_div = 1` coefficient-domain selection edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockAction {
    /// Copy all 64 coefficients from input block `src_block`.
    Copy(usize),
    /// Set all 64 coefficients to `0` (`c' + 1024 = 1024`: plane 10 = 1, planes 0..9 = 0).
    ZeroAll,
    /// Copy DC (`f = 0`) from input block `src_block` and set AC (`f in 1..64`) to `0`.
    KeepDcZeroAc(usize),
}

/// Block structure of a selection edit, used by the verifier evaluators to sum over blocks
/// without enumerating them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelShape {
    /// Every output block copies the input block of the same index.
    Identity,
    /// Output MCU `(omr, omc)` copies input MCU `(rect.mcu_y + omr, rect.mcu_x + omc)` of an input
    /// `in_mcu_cols` MCUs wide.
    Crop { rect: McuRect, in_mcu_cols: usize },
    /// Same geometry; the MCUs covered by any box are pixelated (`keep_dc`) or set to zero, all
    /// others copied.
    Boxes { boxes: Vec<McuRect>, mcu_cols: usize, mcu_rows: usize, keep_dc: bool },
    /// Arbitrary per-block actions (evaluated from the action list).
    Blocks,
}

/// Compiled public operator for a `D_div = 1` Hop 2 selection edit (`Crop`, `Redact`, `Pixelate`).
#[derive(Clone, Debug)]
pub struct Hop2SelOp {
    pub in_width: usize,
    pub in_height: usize,
    pub out_width: usize,
    pub out_height: usize,
    pub in_blocks: usize,
    pub out_blocks: usize,
    pub edit_mode_tag: u8,
    pub actions: Vec<BlockAction>,
    pub shape: SelShape,
    pub encoding: Vec<u8>,
}

impl Hop2SelOp {
    /// Compile and validate `desc` against input and output hop commitment profiles.
    pub fn new(
        desc: &Hop2Desc,
        in_commit: &HopCommitProfile,
        out_commit: &HopCommitProfile,
    ) -> Result<Self, Hop2Error> {
        desc.validate()?;
        let (in_width, in_height) = desc.in_dims();
        let (out_width, out_height) = desc.out_dims();
        if in_commit.width != in_width || in_commit.height != in_height {
            return Err(Hop2Error::Geometry("descriptor input dims do not match input commitment"));
        }
        if out_commit.width != out_width || out_commit.height != out_height {
            return Err(Hop2Error::Geometry("descriptor output dims do not match output commitment"));
        }
        let in_mcu_cols = in_width / 16;
        let in_mcu_rows = in_height / 16;
        let out_mcu_cols = out_width / 16;
        let out_mcu_rows = out_height / 16;
        let in_blocks = in_mcu_cols * in_mcu_rows * MCU_BLOCKS;
        let out_blocks = out_mcu_cols * out_mcu_rows * MCU_BLOCKS;

        let actions = match desc {
            Hop2Desc::Crop { rect, .. } => {
                let mut acts = Vec::with_capacity(out_blocks);
                for omr in 0..rect.mcu_h {
                    let smr = rect.mcu_y + omr;
                    for omc in 0..rect.mcu_w {
                        let smc = rect.mcu_x + omc;
                        let src_base = (smr * in_mcu_cols + smc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            acts.push(BlockAction::Copy(src_base + b));
                        }
                    }
                }
                acts
            }
            Hop2Desc::Redact { boxes, .. } => {
                let mut acts = Vec::with_capacity(out_blocks);
                for mr in 0..in_mcu_rows {
                    for mc in 0..in_mcu_cols {
                        let covered = boxes.iter().any(|r| r.contains(mr, mc));
                        let base = (mr * in_mcu_cols + mc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            acts.push(if covered {
                                BlockAction::ZeroAll
                            } else {
                                BlockAction::Copy(base + b)
                            });
                        }
                    }
                }
                acts
            }
            Hop2Desc::PixelateMcu { boxes, .. } => {
                let mut acts = Vec::with_capacity(out_blocks);
                for mr in 0..in_mcu_rows {
                    for mc in 0..in_mcu_cols {
                        let covered = boxes.iter().any(|r| r.contains(mr, mc));
                        let base = (mr * in_mcu_cols + mc) * MCU_BLOCKS;
                        for b in 0..MCU_BLOCKS {
                            acts.push(if covered {
                                BlockAction::KeepDcZeroAc(base + b)
                            } else {
                                BlockAction::Copy(base + b)
                            });
                        }
                    }
                }
                acts
            }
            Hop2Desc::PixelateBlocks { block_mask, .. } => block_mask
                .iter()
                .enumerate()
                .map(|(blk, &sel)| {
                    if sel {
                        BlockAction::KeepDcZeroAc(blk)
                    } else {
                        BlockAction::Copy(blk)
                    }
                })
                .collect(),
        };

        let shape = match desc {
            Hop2Desc::Crop { rect, .. } => SelShape::Crop { rect: *rect, in_mcu_cols },
            Hop2Desc::Redact { boxes, .. } => {
                SelShape::Boxes { boxes: boxes.clone(), mcu_cols: in_mcu_cols, mcu_rows: in_mcu_rows, keep_dc: false }
            }
            Hop2Desc::PixelateMcu { boxes, .. } => {
                SelShape::Boxes { boxes: boxes.clone(), mcu_cols: in_mcu_cols, mcu_rows: in_mcu_rows, keep_dc: true }
            }
            Hop2Desc::PixelateBlocks { .. } => SelShape::Blocks,
        };

        Ok(Self {
            in_width,
            in_height,
            out_width,
            out_height,
            in_blocks,
            out_blocks,
            edit_mode_tag: desc.edit_mode_tag(),
            actions,
            shape,
            encoding: desc.encode(),
        })
    }

    /// Build the 2048-entry lookup table `lut[s] = sum_{l=0}^{10} ((s >> l) & 1) * eta_plane^l`.
    pub fn build_eta_lut(eta_plane: Fq4) -> Vec<Fq4> {
        let mut lut = vec![Fq4::ZERO; 1usize << HOP_COEFF_PLANES];
        let mut eta_pow = Fq4::ONE;
        for bit in 0..HOP_COEFF_PLANES {
            let stride = 1usize << bit;
            for i in 0..stride {
                lut[stride + i] = lut[i].add(eta_pow);
            }
            eta_pow = eta_pow.mul(eta_plane);
        }
        lut
    }

    /// Fold all 11 input bit-planes with `eta_plane`: `b_fold[x] = sum_{l=0}^{10} eta_plane^l * b_{in, l}[x]`,
    /// padded with zeros to `2^ell_in`.
    pub fn build_folded_input(
        &self,
        in_coeffs: &Coeffs,
        eta_plane: Fq4,
        ell_in: usize,
    ) -> Result<Vec<Fq4>, Hop2Error> {
        if in_coeffs.blocks.len() != self.in_blocks {
            return Err(Hop2Error::Geometry("input block count mismatch"));
        }
        let n = 1usize << ell_in;
        assert!(self.in_blocks * D <= n, "ell_in too small for input coefficients");
        let lut = Self::build_eta_lut(eta_plane);
        let mut out = vec![Fq4::ZERO; n];
        for (blk_idx, blk) in in_coeffs.blocks.iter().enumerate() {
            let base = blk_idx * D;
            for (f, &c) in blk.iter().enumerate() {
                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                    return Err(Hop2Error::CoeffOutOfRange {
                        index: base + f,
                        value: c,
                    });
                }
                out[base + f] = lut[(i32::from(c) + COEFF_OFFSET) as usize];
            }
        }
        Ok(out)
    }

    /// Evaluate the folded output multilinear polynomial
    /// `S_out = sum_{l=0}^{10} eta_plane^l * b_{out, l}~(rho_w)`.
    ///
    /// A zero coefficient folds to `lut[1024]` and `sum_f eq(rho_w[..6], f) = 1`, so
    /// `S_out = lut[1024] sum_{blk} eq(rho_w[6..], blk) + sum_{c != 0} eq(rho_w, y) (lut[c + 1024] - lut[1024])`:
    /// one prefix sum and one product per nonzero coefficient.
    pub fn eval_folded_output(
        &self,
        out_coeffs: &Coeffs,
        rho_w: &[Fq4],
        eta_plane: Fq4,
    ) -> Result<Fq4, Hop2Error> {
        self.eval_folded_output_par(out_coeffs, rho_w, eta_plane, 1)
    }

    /// [`Self::eval_folded_output`] over `threads` workers (block ranges summed in order).
    ///
    /// Uses SIMD nonzero bitmasks and L1/L2 `[u128; 4]` bucketing by `(f, c)` for DC and small AC
    /// coefficients (`|c| <= 4`), replacing ~95% of `Fq4` products with unreduced additions.
    pub fn eval_folded_output_par(
        &self,
        out_coeffs: &Coeffs,
        rho_w: &[Fq4],
        eta_plane: Fq4,
        threads: usize,
    ) -> Result<Fq4, Hop2Error> {
        if out_coeffs.blocks.len() != self.out_blocks {
            return Err(Hop2Error::Geometry("output block count mismatch"));
        }
        assert!(rho_w.len() >= 6 && self.out_blocks * D <= (1usize << rho_w.len()));
        let lut = Self::build_eta_lut(eta_plane);
        let zero = lut[COEFF_OFFSET as usize];
        let dlut: Vec<Fq4> = lut.iter().map(|v| v.sub(zero)).collect();
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = crate::scq::eq_table_prefix_par(&rho_w[6..], self.out_blocks, threads.max(1));
        let blocks = &out_coeffs.blocks[..];
        let (eq_lo_r, eq_hi_r, dlut_r) = (&eq_lo, &eq_hi, &dlut);
        let parts = crate::pool::par_map_range(threads.max(1), blocks.len(), |lo, hi| {
            let mut acc = Fq4::ZERO;
            if hi - lo < 256 {
                for (blk_idx, blk) in blocks.iter().enumerate().take(hi).skip(lo) {
                    let mut blk_sum = Fq4::ZERO;
                    let mut any = false;
                    for (f, &c) in blk.iter().enumerate() {
                        if c == 0 {
                            continue;
                        }
                        if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                            return Err(Hop2Error::CoeffOutOfRange {
                                index: blk_idx * D + f,
                                value: c,
                            });
                        }
                        blk_sum = blk_sum
                            .add(eq_lo_r[f].mul(dlut_r[(i32::from(c) + COEFF_OFFSET) as usize]));
                        any = true;
                    }
                    if any {
                        acc = acc.add(eq_hi_r[blk_idx].mul(blk_sum));
                    }
                }
                return Ok(acc);
            }

            let mut dc_buckets = vec![Fq4Sum128::ZERO; COEFF_LUT_LEN];
            let mut ac_small = vec![Fq4Sum128::ZERO; D * SMALL_AC_SLOTS];
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = crate::simd::avx2_allowed();

            for (blk_idx, blk) in blocks.iter().enumerate().take(hi).skip(lo) {
                let mut nz = block_nonzero_mask(
                    blk,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2,
                );
                if nz == 0 {
                    continue;
                }
                let e_blk = eq_hi_r[blk_idx];
                if nz & 1 != 0 {
                    let c0 = blk[0];
                    if !(COEFF_MIN..=COEFF_MAX).contains(&c0) {
                        return Err(Hop2Error::CoeffOutOfRange { index: blk_idx * D, value: c0 });
                    }
                    dc_buckets[(i32::from(c0) + COEFF_OFFSET) as usize].add_fq4(e_blk);
                    nz &= !1u64;
                }
                let mut blk_large = Fq4::ZERO;
                let mut any_large = false;
                while nz != 0 {
                    let f = nz.trailing_zeros() as usize;
                    nz &= nz - 1;
                    let c = blk[f];
                    if (-SMALL_AC_MAX..=SMALL_AC_MAX).contains(&c) {
                        ac_small[f * SMALL_AC_SLOTS + small_ac_slot(c)].add_fq4(e_blk);
                    } else {
                        if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                            return Err(Hop2Error::CoeffOutOfRange {
                                index: blk_idx * D + f,
                                value: c,
                            });
                        }
                        blk_large = blk_large
                            .add(eq_lo_r[f].mul(dlut_r[(i32::from(c) + COEFF_OFFSET) as usize]));
                        any_large = true;
                    }
                }
                if any_large {
                    acc = acc.add(e_blk.mul(blk_large));
                }
            }

            let mut dc_sum = Fq4::ZERO;
            for (idx, b) in dc_buckets.iter().enumerate() {
                if !b.is_zero() {
                    dc_sum = dc_sum.add(b.reduce().mul(dlut_r[idx]));
                }
            }
            acc = acc.add(eq_lo_r[0].mul(dc_sum));

            let dlut_small: [Fq4; SMALL_AC_SLOTS] =
                SMALL_AC_VALS.map(|c| dlut_r[(i32::from(c) + COEFF_OFFSET) as usize]);
            for f in 1..D {
                let row = &ac_small[f * SMALL_AC_SLOTS..(f + 1) * SMALL_AC_SLOTS];
                let mut f_sum = Fq4::ZERO;
                let mut any = false;
                for s in 0..SMALL_AC_SLOTS {
                    if !row[s].is_zero() {
                        f_sum = f_sum.add(row[s].reduce().mul(dlut_small[s]));
                        any = true;
                    }
                }
                if any {
                    acc = acc.add(eq_lo_r[f].mul(f_sum));
                }
            }
            Ok(acc)
        });
        let mut acc = Fq4::ZERO;
        for p in parts {
            acc = acc.add(p?);
        }
        Ok(acc.add(zero.mul(crate::mle_fst::prefix_sum(&rho_w[6..], self.out_blocks))))
    }

    /// Coefficient-by-coefficient form of [`Self::eval_folded_output`] (reference for tests).
    #[cfg(test)]
    pub(crate) fn eval_folded_output_linear(
        &self,
        out_coeffs: &Coeffs,
        rho_w: &[Fq4],
        eta_plane: Fq4,
    ) -> Result<Fq4, Hop2Error> {
        if out_coeffs.blocks.len() != self.out_blocks {
            return Err(Hop2Error::Geometry("output block count mismatch"));
        }
        let lut = Self::build_eta_lut(eta_plane);
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = eq_table_ext(&rho_w[6..]);
        let mut acc = Fq4::ZERO;
        for (blk_idx, blk) in out_coeffs.blocks.iter().enumerate() {
            let mut blk_sum = Fq4::ZERO;
            for (f, &c) in blk.iter().enumerate() {
                if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                    return Err(Hop2Error::CoeffOutOfRange {
                        index: blk_idx * D + f,
                        value: c,
                    });
                }
                let v = lut[(i32::from(c) + COEFF_OFFSET) as usize];
                if !v.is_zero() {
                    blk_sum = blk_sum.add(eq_lo[f].mul(v));
                }
            }
            acc = acc.add(eq_hi[blk_idx].mul(blk_sum));
        }
        Ok(acc)
    }

    /// Build the `SC1` selection weight table `q_sel[x] = sum_{y : pi(y) = x} eq(rho_w, y)` of
    /// length `2^ell_in` over the single-plane input hypercube.
    pub fn build_q_table(&self, rho_w: &[Fq4], ell_in: usize) -> Vec<Fq4> {
        assert!(rho_w.len() >= 6 && self.out_blocks * D <= (1usize << rho_w.len()));
        assert!(self.in_blocks * D <= (1usize << ell_in));
        let eq_lo = eq_table_ext(&rho_w[..6]);
        let eq_hi = eq_table_ext(&rho_w[6..]);
        let mut q = vec![Fq4::ZERO; 1usize << ell_in];
        for (out_blk, &act) in self.actions.iter().enumerate() {
            let eh = eq_hi[out_blk];
            match act {
                BlockAction::Copy(src_blk) => {
                    let dst = &mut q[src_blk * D..(src_blk + 1) * D];
                    for f in 0..D {
                        dst[f] = dst[f].add(eh.mul(eq_lo[f]));
                    }
                }
                BlockAction::KeepDcZeroAc(src_blk) => {
                    let idx = src_blk * D;
                    q[idx] = q[idx].add(eh.mul(eq_lo[0]));
                }
                BlockAction::ZeroAll => {}
            }
        }
        q
    }

    /// Verifier evaluation of `z_zero~(rho_w)` alone (the indicator MLE of output positions
    /// forced to `c' = 0`, which carry a `+eta_plane^{10}` offset on plane 10).
    pub fn eval_zero(&self, rho_w: &[Fq4]) -> Fq4 {
        assert!(rho_w.len() >= 6 && self.out_blocks * D <= (1usize << rho_w.len()));
        let rho_hi = &rho_w[6..];
        match &self.shape {
            SelShape::Identity | SelShape::Crop { .. } => Fq4::ZERO,
            SelShape::Boxes { boxes, mcu_cols, mcu_rows, keep_dc } => {
                let (_, covered) = covered_block_sums(rho_hi, None, boxes, *mcu_cols, *mcu_rows);
                if *keep_dc {
                    Fq4::ONE.sub(eq_zero_lo(&rho_w[..6])).mul(covered)
                } else {
                    covered
                }
            }
            SelShape::Blocks => self.eval_zero_linear(rho_w),
        }
    }

    /// Block-enumerating form of [`Self::eval_zero`] (arbitrary block masks, and the reference
    /// for tests).
    pub(crate) fn eval_zero_linear(&self, rho_w: &[Fq4]) -> Fq4 {
        assert!(rho_w.len() >= 6 && self.out_blocks * D <= (1usize << rho_w.len()));
        let mut eq_r0 = Fq4::ONE;
        for &r in &rho_w[..6] {
            eq_r0 = eq_r0.mul(Fq4::ONE.sub(r));
        }
        let f_ac_zero = Fq4::ONE.sub(eq_r0);
        let eq_r_hi = eq_table_ext(&rho_w[6..]);
        let mut sum_all = Fq4::ZERO;
        let mut sum_ac = Fq4::ZERO;
        for (out_blk, &act) in self.actions.iter().enumerate() {
            match act {
                BlockAction::Copy(_) => {}
                BlockAction::ZeroAll => sum_all = sum_all.add(eq_r_hi[out_blk]),
                BlockAction::KeepDcZeroAc(_) => sum_ac = sum_ac.add(eq_r_hi[out_blk]),
            }
        }
        sum_all.add(f_ac_zero.mul(sum_ac))
    }

    /// Verifier evaluation of `(q_sel~(sigma_in), z_zero~(rho_w))`.
    ///
    /// The 64 frequency bits factor into three scalars; the block sums
    /// `sum eq(rho_hi, out_blk) eq(sigma_hi, src_blk)` follow the edit's structure: one shifted
    /// interval per output MCU row for a crop (`src_blk = out_blk + delta(row)`), the full range
    /// minus the covered intervals of every box row for redaction and pixelation, all by the
    /// carry transducer of [`crate::mle_fst::shifted_interval_sum`].
    pub fn eval_q_and_zero(&self, rho_w: &[Fq4], sigma_in: &[Fq4]) -> (Fq4, Fq4) {
        assert!(rho_w.len() >= 6 && self.out_blocks * D <= (1usize << rho_w.len()));
        assert!(sigma_in.len() >= 6 && self.in_blocks * D <= (1usize << sigma_in.len()));
        use crate::mle_fst::shifted_interval_sum;
        let (rho_hi, sigma_hi) = (&rho_w[6..], &sigma_in[6..]);
        let (f_blk, f_dc, f_ac_zero) = freq_factors(&rho_w[..6], &sigma_in[..6]);
        match &self.shape {
            SelShape::Identity => {
                (f_blk.mul(shifted_interval_sum(rho_hi, sigma_hi, 0, self.out_blocks, 0)), Fq4::ZERO)
            }
            SelShape::Crop { rect, in_mcu_cols } => {
                let row = MCU_BLOCKS * rect.mcu_w;
                let mut sum_copy = Fq4::ZERO;
                for omr in 0..rect.mcu_h {
                    let a = omr * row;
                    let src = MCU_BLOCKS * ((rect.mcu_y + omr) * in_mcu_cols + rect.mcu_x);
                    let delta = src as i64 - a as i64;
                    sum_copy = sum_copy.add(shifted_interval_sum(rho_hi, sigma_hi, a, a + row, delta));
                }
                (f_blk.mul(sum_copy), Fq4::ZERO)
            }
            SelShape::Boxes { boxes, mcu_cols, mcu_rows, keep_dc } => {
                let total = shifted_interval_sum(rho_hi, sigma_hi, 0, self.out_blocks, 0);
                let (pair, covered) = covered_block_sums(rho_hi, Some(sigma_hi), boxes, *mcu_cols, *mcu_rows);
                let sum_copy = total.sub(pair);
                if *keep_dc {
                    (f_blk.mul(sum_copy).add(f_dc.mul(pair)), f_ac_zero.mul(covered))
                } else {
                    (f_blk.mul(sum_copy), covered)
                }
            }
            SelShape::Blocks => self.eval_q_and_zero_linear(rho_w, sigma_in),
        }
    }

    /// Block-enumerating form of [`Self::eval_q_and_zero`] (arbitrary block masks, and the
    /// reference for tests).
    pub(crate) fn eval_q_and_zero_linear(&self, rho_w: &[Fq4], sigma_in: &[Fq4]) -> (Fq4, Fq4) {
        assert!(rho_w.len() >= 6 && self.out_blocks * D <= (1usize << rho_w.len()));
        assert!(sigma_in.len() >= 6 && self.in_blocks * D <= (1usize << sigma_in.len()));

        // Factor the 64-element frequency hypercube bits `0..6` in O(6) multiplications:
        //   f_blk = sum_{f=0}^{63} eq(rho[0..6], f) * eq(sigma[0..6], f)
        //   f_dc  = eq(rho[0..6], 0) * eq(sigma[0..6], 0)
        //   sum_{f=0}^{63} eq(rho[0..6], f) = 1
        //   sum_{f=1}^{63} eq(rho[0..6], f) = 1 - eq(rho[0..6], 0)
        let mut f_blk = Fq4::ONE;
        let mut eq_r0 = Fq4::ONE;
        let mut eq_s0 = Fq4::ONE;
        for j in 0..6 {
            let r = rho_w[j];
            let s = sigma_in[j];
            let one_m_r = Fq4::ONE.sub(r);
            let one_m_s = Fq4::ONE.sub(s);
            f_blk = f_blk.mul(one_m_r.mul(one_m_s).add(r.mul(s)));
            eq_r0 = eq_r0.mul(one_m_r);
            eq_s0 = eq_s0.mul(one_m_s);
        }
        let f_dc = eq_r0.mul(eq_s0);
        let f_ac_zero = Fq4::ONE.sub(eq_r0);

        let eq_r_hi = eq_table_ext(&rho_w[6..]);
        let eq_s_hi = eq_table_ext(&sigma_in[6..]);
        let mut sum_copy = Fq4::ZERO;
        let mut sum_dc = Fq4::ZERO;
        let mut sum_all_zero = Fq4::ZERO;
        let mut sum_ac_zero = Fq4::ZERO;
        for (out_blk, &act) in self.actions.iter().enumerate() {
            let er = eq_r_hi[out_blk];
            match act {
                BlockAction::Copy(src_blk) => {
                    sum_copy = sum_copy.add(er.mul(eq_s_hi[src_blk]));
                }
                BlockAction::KeepDcZeroAc(src_blk) => {
                    sum_dc = sum_dc.add(er.mul(eq_s_hi[src_blk]));
                    sum_ac_zero = sum_ac_zero.add(er);
                }
                BlockAction::ZeroAll => {
                    sum_all_zero = sum_all_zero.add(er);
                }
            }
        }
        let q_val = f_blk.mul(sum_copy).add(f_dc.mul(sum_dc));
        let z_val = sum_all_zero.add(f_ac_zero.mul(sum_ac_zero));
        (q_val, z_val)
    }

    /// Absorb the canonical descriptor encoding and geometry into `tr`.
    pub fn absorb(&self, tr: &mut Transcript) {
        tr.absorb_bytes(b"hop2_desc", &self.encoding);
        tr.absorb_u64(b"hop2_in_w", self.in_width as u64);
        tr.absorb_u64(b"hop2_in_h", self.in_height as u64);
        tr.absorb_u64(b"hop2_out_w", self.out_width as u64);
        tr.absorb_u64(b"hop2_out_h", self.out_height as u64);
    }
}

/// `eq(rho_lo, 0)` over the 64 frequency positions of a block.
fn eq_zero_lo(rho_lo: &[Fq4]) -> Fq4 {
    rho_lo.iter().fold(Fq4::ONE, |a, &r| a.mul(Fq4::ONE.sub(r)))
}

/// Frequency factors of a block pair: `f_blk = sum_f eq(rho_lo, f) eq(sigma_lo, f)`,
/// `f_dc = eq(rho_lo, 0) eq(sigma_lo, 0)` and `f_ac = sum_{f >= 1} eq(rho_lo, f) = 1 - eq(rho_lo, 0)`.
fn freq_factors(rho_lo: &[Fq4], sigma_lo: &[Fq4]) -> (Fq4, Fq4, Fq4) {
    let mut f_blk = Fq4::ONE;
    for (&r, &s) in rho_lo.iter().zip(sigma_lo) {
        f_blk = f_blk.mul(Fq4::ONE.sub(r).mul(Fq4::ONE.sub(s)).add(r.mul(s)));
    }
    let (er0, es0) = (eq_zero_lo(rho_lo), eq_zero_lo(sigma_lo));
    (f_blk, er0.mul(es0), Fq4::ONE.sub(er0))
}

/// Sums over the blocks of the MCUs covered by any of `boxes` on a `mcu_cols x mcu_rows` grid:
/// `(sum eq(rho_hi, blk) eq(sigma_hi, blk), sum eq(rho_hi, blk))` (the first is zero without
/// `sigma_hi`). Rows between consecutive box edges share one set of covered column intervals,
/// and each interval of each row is one transducer evaluation.
fn covered_block_sums(
    rho_hi: &[Fq4],
    sigma_hi: Option<&[Fq4]>,
    boxes: &[McuRect],
    mcu_cols: usize,
    mcu_rows: usize,
) -> (Fq4, Fq4) {
    use crate::mle_fst::{interval_sum, shifted_interval_sum};
    let mut edges: Vec<usize> = boxes
        .iter()
        .flat_map(|b| [b.mcu_y.min(mcu_rows), (b.mcu_y + b.mcu_h).min(mcu_rows)])
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let (mut pair, mut single) = (Fq4::ZERO, Fq4::ZERO);
    let mut add = |a: usize, b: usize| {
        single = single.add(interval_sum(rho_hi, a, b));
        if let Some(sig) = sigma_hi {
            pair = pair.add(shifted_interval_sum(rho_hi, sig, a, b, 0));
        }
    };
    for win in edges.windows(2) {
        let (r0, r1) = (win[0], win[1]);
        let mut cols: Vec<(usize, usize)> = boxes
            .iter()
            .filter(|b| b.mcu_y <= r0 && r0 < b.mcu_y + b.mcu_h)
            .map(|b| (b.mcu_x.min(mcu_cols), (b.mcu_x + b.mcu_w).min(mcu_cols)))
            .filter(|(a, b)| a < b)
            .collect();
        cols.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in cols {
            match merged.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        if merged == [(0, mcu_cols)] {
            // Full-width rows form one contiguous block range.
            add(MCU_BLOCKS * r0 * mcu_cols, MCU_BLOCKS * r1 * mcu_cols);
            continue;
        }
        for mr in r0..r1 {
            for &(a, b) in &merged {
                add(MCU_BLOCKS * (mr * mcu_cols + a), MCU_BLOCKS * (mr * mcu_cols + b));
            }
        }
    }
    (pair, single)
}

/// Frequency bits of a block index (the low variables of the single-plane hypercube).
const FREQ_VARS: usize = 6;
/// Pairs processed per L1-resident tile during `SelSc1` materialization and dense rounds.
const SEL_TILE_PAIRS: usize = 256;

/// Streaming `SC1` source of a selection edit: `sum_x q_sel[x] b_fold[x]` with
/// `q_sel[64 blk + f] = w[blk] eq(rho_lo, f) + w_dc[blk] eq(rho_lo, 0) [f = 0]`, where `w[blk]`
/// (`w_dc[blk]`) sums `eq(rho_hi, out)` over the output blocks that copy input block `blk`
/// (copy its DC coefficient only), and `b_fold[64 blk + f] = lut[c + 1024]`.
///
/// The weights factor over the block index, so the six rounds that bind the frequency bits run
/// on two 64-entry aggregates `sum_blk w[blk] b_fold[64 blk + .]` and
/// `sum_blk w_dc[blk] b_fold[64 blk + .]` against `eq(rho_lo, .)`. Binding the sixth variable
/// materializes `(q, b)` over the `in_blocks` active blocks while evaluating Round 6 in the same
/// L1-tiled pass; subsequent block rounds fold `(q, b)` in place over the active prefix and fuse
/// next-round evaluation. The round polynomials equal those of the explicit product sum-check over
const COEFF_LUT_LEN: usize = 1usize << HOP_COEFF_PLANES;
const SMALL_AC_MAX: i16 = 4;
const SMALL_AC_SLOTS: usize = 8;
const SMALL_AC_VALS: [i16; SMALL_AC_SLOTS] = [-4, -3, -2, -1, 1, 2, 3, 4];

#[inline(always)]
fn small_ac_slot(c: i16) -> usize {
    if c < 0 {
        (c + SMALL_AC_MAX) as usize
    } else {
        (c + SMALL_AC_MAX - 1) as usize
    }
}

/// Unreduced `[u128; 4]` accumulator for summing `Fq4` elements across up to `2^64` blocks.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Fq4Sum128([u128; 4]);

impl Fq4Sum128 {
    const ZERO: Self = Self([0; 4]);

    #[inline(always)]
    fn add_fq4(&mut self, v: Fq4) {
        let [a, b, c, d] = v.to_base_coeffs();
        self.0[0] += u128::from(a.0);
        self.0[1] += u128::from(b.0);
        self.0[2] += u128::from(c.0);
        self.0[3] += u128::from(d.0);
    }

    #[inline(always)]
    fn is_zero(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    fn reduce(self) -> Fq4 {
        use crate::field::F;
        Fq4::from_base_coeffs(
            F(crate::field::reduce128_pub(self.0[0])),
            F(crate::field::reduce128_pub(self.0[1])),
            F(crate::field::reduce128_pub(self.0[2])),
            F(crate::field::reduce128_pub(self.0[3])),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn block_nonzero_mask_avx2(blk: &[i16; D]) -> u64 {
    use core::arch::x86_64::*;
    let p = blk.as_ptr();
    let z = _mm256_setzero_si256();
    let eq0 = _mm256_cmpeq_epi16(_mm256_loadu_si256(p as *const __m256i), z);
    let eq1 = _mm256_cmpeq_epi16(_mm256_loadu_si256(p.add(16) as *const __m256i), z);
    let eq2 = _mm256_cmpeq_epi16(_mm256_loadu_si256(p.add(32) as *const __m256i), z);
    let eq3 = _mm256_cmpeq_epi16(_mm256_loadu_si256(p.add(48) as *const __m256i), z);
    let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq0, eq1));
    let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq2, eq3));
    let lo = !(_mm256_movemask_epi8(p01) as u32);
    let hi = !(_mm256_movemask_epi8(p23) as u32);
    u64::from(lo) | (u64::from(hi) << 32)
}

#[inline(always)]
fn block_nonzero_mask(
    blk: &[i16; D],
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: AVX2 availability was checked by the caller.
        return unsafe { block_nonzero_mask_avx2(blk) };
    }
    let mut mask = 0u64;
    for (f, &c) in blk.iter().enumerate() {
        if c != 0 {
            mask |= 1u64 << f;
        }
    }
    mask
}

/// [`Hop2SelOp::build_q_table`] and [`Hop2SelOp::build_folded_input`].
pub struct SelSc1<'a> {
    blocks: &'a [[i16; D]],
    w_all: Vec<Fq4>,
    w_dc: Vec<Fq4>,
    lut: Vec<Fq4>,
    ell_in: usize,
    /// Frequency-phase tables: weights and aggregates of the copied blocks, then of the
    /// DC-only blocks.
    fq: Vec<Fq4>,
    fb: Vec<Fq4>,
    dq: Vec<Fq4>,
    db: Vec<Fq4>,
    rs: Vec<Fq4>,
    q_buf: Vec<Fq4>,
    b_buf: Vec<Fq4>,
    dense_active: usize,
    cached_poly: Option<[Fq4; 3]>,
    last_poly: Option<[Fq4; 3]>,
    threads: usize,
    peak: usize,
}

#[inline]
fn sel_line3(a0: Fq4, a1: Fq4) -> [Fq4; 3] {
    [a0, a1, a1.add(a1).sub(a0)]
}

fn sel_sum3(parts: Vec<[Fq4; 3]>) -> [Fq4; 3] {
    parts.into_iter().fold([Fq4::ZERO; 3], |a, p| std::array::from_fn(|t| a[t].add(p[t])))
}

fn sel_sum2(parts: Vec<[Fq4; 2]>) -> [Fq4; 2] {
    parts.into_iter().fold([Fq4::ZERO; 2], |a, p| [a[0].add(p[0]), a[1].add(p[1])])
}

fn sel_fold(src: &[Fq4], r: Fq4) -> Vec<Fq4> {
    (0..src.len() / 2).map(|k| src[2 * k].add(r.mul(src[2 * k + 1].sub(src[2 * k])))).collect()
}

impl<'a> SelSc1<'a> {
    /// Source for `op` over `in_coeffs` at the output point `rho_w` and plane challenge `eta`.
    pub fn new(
        op: &Hop2SelOp,
        in_coeffs: &'a Coeffs,
        rho_w: &[Fq4],
        eta: Fq4,
        ell_in: usize,
        threads: usize,
    ) -> Result<Self, Hop2Error> {
        use crate::fext::{ExtField, ExtProdAcc};
        type Pa = <Fq4 as ExtField>::ProdAcc;

        assert!(rho_w.len() >= FREQ_VARS && op.out_blocks * D <= (1usize << rho_w.len()));
        assert!(ell_in >= FREQ_VARS && op.in_blocks * D <= (1usize << ell_in));
        if in_coeffs.blocks.len() != op.in_blocks {
            return Err(Hop2Error::Geometry("input block count mismatch"));
        }
        let threads = threads.max(1);
        let eq_lo = eq_table_ext(&rho_w[..FREQ_VARS]);
        let eq_hi = crate::scq::eq_table_prefix_par(&rho_w[FREQ_VARS..], op.out_blocks, threads);
        let mut w_all = vec![Fq4::ZERO; op.in_blocks];
        let mut w_dc = vec![Fq4::ZERO; op.in_blocks];
        for (out_blk, &act) in op.actions.iter().enumerate() {
            match act {
                BlockAction::Copy(src) => w_all[src] = w_all[src].add(eq_hi[out_blk]),
                BlockAction::KeepDcZeroAc(src) => w_dc[src] = w_dc[src].add(eq_hi[out_blk]),
                BlockAction::ZeroAll => {}
            }
        }
        drop(eq_hi);
        let lut = Hop2SelOp::build_eta_lut(eta);
        // A zero coefficient folds to `lut[1024]`, so every aggregate is `lut[1024]` times the
        // weight sum plus one product per nonzero coefficient with `dlut = lut - lut[1024]`.
        let zero = lut[COEFF_OFFSET as usize];
        let dlut: Vec<Fq4> = lut.iter().map(|v| v.sub(zero)).collect();
        let blocks = &in_coeffs.blocks[..];
        let (wa, wd, dl) = (&w_all, &w_dc, &dlut);
        let parts = crate::pool::par_map_range(threads, blocks.len(), |lo, hi| {
            let mut fb = [Pa::default(); D];
            let mut db = [Pa::default(); D];
            let (mut sw, mut sd) = (Fq4::ZERO, Fq4::ZERO);
            let use_buckets = hi - lo >= 256;
            let mut dc_all =
                if use_buckets { vec![Fq4Sum128::ZERO; COEFF_LUT_LEN] } else { Vec::new() };
            let mut ac_all =
                if use_buckets { vec![Fq4Sum128::ZERO; D * SMALL_AC_SLOTS] } else { Vec::new() };
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = crate::simd::avx2_allowed();

            for (blk, b) in blocks.iter().enumerate().take(hi).skip(lo) {
                let nz_all = block_nonzero_mask(
                    b,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2,
                );
                let mut nz_chk = nz_all;
                while nz_chk != 0 {
                    let f = nz_chk.trailing_zeros() as usize;
                    nz_chk &= nz_chk - 1;
                    let c = b[f];
                    if !(COEFF_MIN..=COEFF_MAX).contains(&c) {
                        return Err(Hop2Error::CoeffOutOfRange { index: blk * D + f, value: c });
                    }
                }
                let w = wa[blk];
                if !w.is_zero() {
                    sw = sw.add(w);
                    let mut nz = nz_all;
                    if use_buckets {
                        if nz & 1 != 0 {
                            dc_all[(i32::from(b[0]) + COEFF_OFFSET) as usize].add_fq4(w);
                            nz &= !1u64;
                        }
                        while nz != 0 {
                            let f = nz.trailing_zeros() as usize;
                            nz &= nz - 1;
                            let c = b[f];
                            if (-SMALL_AC_MAX..=SMALL_AC_MAX).contains(&c) {
                                ac_all[f * SMALL_AC_SLOTS + small_ac_slot(c)].add_fq4(w);
                            } else {
                                fb[f].mac(w, dl[(i32::from(c) + COEFF_OFFSET) as usize]);
                            }
                        }
                    } else {
                        while nz != 0 {
                            let f = nz.trailing_zeros() as usize;
                            nz &= nz - 1;
                            fb[f].mac(w, dl[(i32::from(b[f]) + COEFF_OFFSET) as usize]);
                        }
                    }
                }
                let w = wd[blk];
                if !w.is_zero() {
                    sd = sd.add(w);
                    let mut nz = nz_all;
                    while nz != 0 {
                        let f = nz.trailing_zeros() as usize;
                        nz &= nz - 1;
                        db[f].mac(w, dl[(i32::from(b[f]) + COEFF_OFFSET) as usize]);
                    }
                }
            }
            let mut fb_out: [Fq4; D] = fb.map(|a| a.reduce());
            if use_buckets {
                let mut dc_acc = Fq4::ZERO;
                for (idx, b) in dc_all.iter().enumerate() {
                    if !b.is_zero() {
                        dc_acc = dc_acc.add(b.reduce().mul(dl[idx]));
                    }
                }
                fb_out[0] = fb_out[0].add(dc_acc);
                let dl_small: [Fq4; SMALL_AC_SLOTS] =
                    SMALL_AC_VALS.map(|c| dl[(i32::from(c) + COEFF_OFFSET) as usize]);
                for f in 1..D {
                    let row = &ac_all[f * SMALL_AC_SLOTS..(f + 1) * SMALL_AC_SLOTS];
                    let mut f_acc = Fq4::ZERO;
                    for s in 0..SMALL_AC_SLOTS {
                        if !row[s].is_zero() {
                            f_acc = f_acc.add(row[s].reduce().mul(dl_small[s]));
                        }
                    }
                    fb_out[f] = fb_out[f].add(f_acc);
                }
            }
            let db_out: [Fq4; D] = db.map(|a| a.reduce());
            Ok((fb_out, db_out, sw, sd))
        });
        let mut fb = vec![Fq4::ZERO; D];
        let mut db = vec![Fq4::ZERO; D];
        let (mut sw, mut sd) = (Fq4::ZERO, Fq4::ZERO);
        for p in parts {
            let (pf, pd, pw, pdw) = p?;
            for f in 0..D {
                fb[f] = fb[f].add(pf[f]);
                db[f] = db[f].add(pd[f]);
            }
            sw = sw.add(pw);
            sd = sd.add(pdw);
        }
        let (zw, zd) = (zero.mul(sw), zero.mul(sd));
        for f in 0..D {
            fb[f] = fb[f].add(zw);
            db[f] = db[f].add(zd);
        }
        let mut dq = vec![Fq4::ZERO; D];
        dq[0] = eq_lo[0];
        let active_even = op.in_blocks.next_multiple_of(2);
        let peak = 2 * op.in_blocks * 32 + 2 * active_even * 32;
        Ok(Self {
            blocks,
            w_all,
            w_dc,
            lut,
            ell_in,
            fq: eq_lo,
            fb,
            dq,
            db,
            rs: Vec::new(),
            q_buf: Vec::new(),
            b_buf: Vec::new(),
            dense_active: 0,
            cached_poly: None,
            last_poly: None,
            threads,
            peak,
        })
    }

    /// Materialize per-block `(q, b)` over `0..in_blocks` after the six frequency rounds and
    /// fuse Round-6 polynomial evaluation in the same L1-tiled pass.
    fn materialize_and_eval_round6(&mut self, claim: Option<Fq4>) {
        use crate::fext::{ExtField, ExtProdAcc};
        type Pa = <Fq4 as ExtField>::ProdAcc;

        let eqr = eq_table_ext(&self.rs);
        let (e_all, e_dc) = (self.fq[0], self.dq[0]);
        let zero = self.lut[COEFF_OFFSET as usize];
        let dlut: Vec<Fq4> = self.lut.iter().map(|v| v.sub(zero)).collect();
        let n_blocks = self.blocks.len();

        let eqr0_dl: Vec<Fq4> = dlut.iter().map(|d| eqr[0].mul(*d)).collect();
        let eqr_small: [[Fq4; SMALL_AC_SLOTS]; D] = std::array::from_fn(|f| {
            SMALL_AC_VALS.map(|c| eqr[f].mul(dlut[(i32::from(c) + COEFF_OFFSET) as usize]))
        });
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = crate::simd::avx2_allowed();

        let eval_block = |blk: usize, wa: &[Fq4], wd: &[Fq4], blocks: &[[i16; D]], dl: &[Fq4]| -> (Fq4, Fq4) {
            let w0 = wa[blk];
            let w1 = wd[blk];
            let qv = match (w0.is_zero(), w1.is_zero() || e_dc.is_zero()) {
                (true, true) => Fq4::ZERO,
                (false, true) => w0.mul(e_all),
                (true, false) => w1.mul(e_dc),
                (false, false) => w0.mul(e_all).add(w1.mul(e_dc)),
            };
            let b = &blocks[blk];
            let mut nz = block_nonzero_mask(
                b,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            if nz == 0 {
                return (qv, zero);
            }
            let mut small_sum = Fq4Sum128::ZERO;
            let mut any_small = false;
            if nz & 1 != 0 {
                small_sum.add_fq4(eqr0_dl[(i32::from(b[0]) + COEFF_OFFSET) as usize]);
                any_small = true;
                nz &= !1u64;
            }
            let mut large_acc = Pa::default();
            let mut any_large = false;
            while nz != 0 {
                let f = nz.trailing_zeros() as usize;
                nz &= nz - 1;
                let c = b[f];
                if (-SMALL_AC_MAX..=SMALL_AC_MAX).contains(&c) {
                    small_sum.add_fq4(eqr_small[f][small_ac_slot(c)]);
                    any_small = true;
                } else {
                    large_acc.mac(eqr[f], dl[(i32::from(c) + COEFF_OFFSET) as usize]);
                    any_large = true;
                }
            }
            let mut bv = zero;
            if any_small {
                bv = bv.add(small_sum.reduce());
            }
            if any_large {
                bv = bv.add(large_acc.reduce());
            }
            (qv, bv)
        };

        if self.ell_in == FREQ_VARS {
            let (q0, b0) = if n_blocks > 0 {
                eval_block(0, &self.w_all, &self.w_dc, self.blocks, &dlut)
            } else {
                (Fq4::ZERO, Fq4::ZERO)
            };
            self.w_all = Vec::new();
            self.w_dc = Vec::new();
            self.q_buf = vec![q0];
            self.b_buf = vec![b0];
            self.dense_active = n_blocks;
            self.cached_poly = None;
            return;
        }

        let npairs = n_blocks.div_ceil(2);
        let alloc_len = (2 * npairs + 4).max(4);
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut q_cur: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(alloc_len) };
        // SAFETY: the all-zero bit pattern represents `Fq4::ZERO`.
        let mut b_cur: Vec<Fq4> = unsafe { crate::pool::zeroed_vec(alloc_len) };

        if n_blocks == 0 {
            self.w_all = Vec::new();
            self.w_dc = Vec::new();
            self.q_buf = q_cur;
            self.b_buf = b_cur;
            self.dense_active = 0;
            self.cached_poly = Some([Fq4::ZERO; 3]);
            return;
        }

        let chunk_p = crate::pool::split_len(npairs, self.threads).max(64);
        let (blocks, wa, wd, dl) = (self.blocks, &self.w_all, &self.w_dc, &dlut);
        let items: Vec<(&mut [Fq4], &mut [Fq4])> = q_cur[..2 * npairs]
            .chunks_mut(2 * chunk_p)
            .zip(b_cur[..2 * npairs].chunks_mut(2 * chunk_p))
            .collect();

        let poly = if let Some(cl) = claim {
            let parts = crate::pool::par_map_items(self.threads, items, |ci, (q_ch, b_ch)| {
                let p_lo = ci * chunk_p;
                let p_hi = (p_lo + chunk_p).min(npairs);
                let ch_pairs = p_hi - p_lo;
                let mut acc = [Fq4::ZERO; 2];
                let mut off_p = 0usize;
                while off_p < ch_pairs {
                    let end_p = (off_p + SEL_TILE_PAIRS).min(ch_pairs);
                    let blk_lo = 2 * (p_lo + off_p);
                    let blk_hi = (2 * (p_lo + end_p)).min(n_blocks);
                    let cnt = blk_hi - blk_lo;
                    let slots = 2 * (end_p - off_p);
                    let q_sl = &mut q_ch[2 * off_p..2 * end_p];
                    let b_sl = &mut b_ch[2 * off_p..2 * end_p];
                    for t in 0..cnt {
                        let (qv, bv) = eval_block(blk_lo + t, wa, wd, blocks, dl);
                        q_sl[t] = qv;
                        b_sl[t] = bv;
                    }
                    if cnt < slots {
                        q_sl[cnt] = Fq4::ZERO;
                        b_sl[cnt] = Fq4::ZERO;
                    }
                    let p = crate::develop::develop_sc1::sc1_eval_pairs_02(q_sl, b_sl);
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    off_p = end_p;
                }
                acc
            });
            let g02 = sel_sum2(parts);
            [g02[0], cl.sub(g02[0]), g02[1]]
        } else {
            let parts = crate::pool::par_map_items(self.threads, items, |ci, (q_ch, b_ch)| {
                let p_lo = ci * chunk_p;
                let p_hi = (p_lo + chunk_p).min(npairs);
                let ch_pairs = p_hi - p_lo;
                let mut acc = [Fq4::ZERO; 3];
                let mut off_p = 0usize;
                while off_p < ch_pairs {
                    let end_p = (off_p + SEL_TILE_PAIRS).min(ch_pairs);
                    let blk_lo = 2 * (p_lo + off_p);
                    let blk_hi = (2 * (p_lo + end_p)).min(n_blocks);
                    let cnt = blk_hi - blk_lo;
                    let slots = 2 * (end_p - off_p);
                    let q_sl = &mut q_ch[2 * off_p..2 * end_p];
                    let b_sl = &mut b_ch[2 * off_p..2 * end_p];
                    for t in 0..cnt {
                        let (qv, bv) = eval_block(blk_lo + t, wa, wd, blocks, dl);
                        q_sl[t] = qv;
                        b_sl[t] = bv;
                    }
                    if cnt < slots {
                        q_sl[cnt] = Fq4::ZERO;
                        b_sl[cnt] = Fq4::ZERO;
                    }
                    let p = crate::develop::develop_sc1::sc1_eval_pairs(q_sl, b_sl);
                    for t in 0..3 {
                        acc[t] = acc[t].add(p[t]);
                    }
                    off_p = end_p;
                }
                acc
            });
            sel_sum3(parts)
        };

        self.w_all = Vec::new();
        self.w_dc = Vec::new();
        self.q_buf = q_cur;
        self.b_buf = b_cur;
        self.dense_active = n_blocks;
        self.cached_poly = Some(poly);
    }

    /// Fused in-place `bind(r)` + next-round evaluation over `[0..self.dense_active)`.
    fn bind_dense_fused(&mut self, round_idx: usize, r: Fq4, claim: Option<Fq4>) {
        let threads = self.threads;
        let active = self.dense_active;
        let pairs = active.div_ceil(2);
        if round_idx + 1 >= self.ell_in {
            if active == 0 {
                self.q_buf[0] = Fq4::ZERO;
                self.b_buf[0] = Fq4::ZERO;
            } else {
                let qa = self.q_buf[0];
                let qb = if active > 1 { self.q_buf[1] } else { Fq4::ZERO };
                self.q_buf[0] = qa.add(r.mul(qb.sub(qa)));
                let ba = self.b_buf[0];
                let bb = if active > 1 { self.b_buf[1] } else { Fq4::ZERO };
                self.b_buf[0] = ba.add(r.mul(bb.sub(ba)));
            }
            self.dense_active = pairs;
            self.cached_poly = None;
            return;
        }

        let next_pairs = pairs.div_ceil(2);
        let needed_src = (4 * next_pairs).max(4);
        if self.q_buf.len() < needed_src {
            self.q_buf.resize(needed_src, Fq4::ZERO);
        }
        if self.b_buf.len() < needed_src {
            self.b_buf.resize(needed_src, Fq4::ZERO);
        }

        let fold_chunk_in_place_02 =
            |q_ch: &mut [Fq4], b_ch: &mut [Fq4], ch_active: usize, n_j: usize| -> [Fq4; 2] {
                let mut q_tile = [Fq4::ZERO; 2 * SEL_TILE_PAIRS];
                let mut b_tile = [Fq4::ZERO; 2 * SEL_TILE_PAIRS];
                let mut acc = [Fq4::ZERO; 2];
                let mut j0 = 0usize;
                while j0 < n_j {
                    let j1 = (j0 + SEL_TILE_PAIRS).min(n_j);
                    let slots = 2 * (j1 - j0);
                    let p = crate::develop::develop_sc1::sc1_fold_eval_dense_02(
                        q_ch,
                        b_ch,
                        ch_active,
                        r,
                        &mut q_tile[..slots],
                        &mut b_tile[..slots],
                        j0,
                        j1,
                    );
                    q_ch[2 * j0..2 * j1].copy_from_slice(&q_tile[..slots]);
                    b_ch[2 * j0..2 * j1].copy_from_slice(&b_tile[..slots]);
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    j0 = j1;
                }
                acc
            };

        let fold_chunk_in_place_3 =
            |q_ch: &mut [Fq4], b_ch: &mut [Fq4], ch_active: usize, n_j: usize| -> [Fq4; 3] {
                let mut q_tile = [Fq4::ZERO; 2 * SEL_TILE_PAIRS];
                let mut b_tile = [Fq4::ZERO; 2 * SEL_TILE_PAIRS];
                let mut acc = [Fq4::ZERO; 3];
                let mut j0 = 0usize;
                while j0 < n_j {
                    let j1 = (j0 + SEL_TILE_PAIRS).min(n_j);
                    let slots = 2 * (j1 - j0);
                    let p = crate::develop::develop_sc1::sc1_fold_eval_dense(
                        q_ch,
                        b_ch,
                        ch_active,
                        r,
                        &mut q_tile[..slots],
                        &mut b_tile[..slots],
                        j0,
                        j1,
                    );
                    q_ch[2 * j0..2 * j1].copy_from_slice(&q_tile[..slots]);
                    b_ch[2 * j0..2 * j1].copy_from_slice(&b_tile[..slots]);
                    for t in 0..3 {
                        acc[t] = acc[t].add(p[t]);
                    }
                    j0 = j1;
                }
                acc
            };

        let poly = if next_pairs == 0 {
            [Fq4::ZERO; 3]
        } else if let Some(cl) = claim {
            let g02 = if threads <= 1 || next_pairs < 512 {
                fold_chunk_in_place_02(
                    &mut self.q_buf[..4 * next_pairs],
                    &mut self.b_buf[..4 * next_pairs],
                    active,
                    next_pairs,
                )
            } else {
                let chunk_j = crate::pool::split_len(next_pairs, threads).max(64).next_multiple_of(8);
                let n_chunks = next_pairs.div_ceil(chunk_j);
                let items: Vec<(&mut [Fq4], &mut [Fq4])> = self.q_buf[..4 * next_pairs]
                    .chunks_mut(4 * chunk_j)
                    .zip(self.b_buf[..4 * next_pairs].chunks_mut(4 * chunk_j))
                    .collect();
                let parts = crate::pool::par_map_items(threads, items, |ci, (q_ch, b_ch)| {
                    let j_lo = ci * chunk_j;
                    let j_hi = (j_lo + chunk_j).min(next_pairs);
                    let ch_active = active.saturating_sub(4 * j_lo).min(4 * (j_hi - j_lo));
                    fold_chunk_in_place_02(q_ch, b_ch, ch_active, j_hi - j_lo)
                });
                for ci in 1..n_chunks {
                    let j_lo = ci * chunk_j;
                    let j_hi = (j_lo + chunk_j).min(next_pairs);
                    let src_off = 4 * j_lo;
                    let dst_off = 2 * j_lo;
                    let slots = 2 * (j_hi - j_lo);
                    self.q_buf.copy_within(src_off..src_off + slots, dst_off);
                    self.b_buf.copy_within(src_off..src_off + slots, dst_off);
                }
                sel_sum2(parts)
            };
            [g02[0], cl.sub(g02[0]), g02[1]]
        } else if threads <= 1 || next_pairs < 512 {
            fold_chunk_in_place_3(
                &mut self.q_buf[..4 * next_pairs],
                &mut self.b_buf[..4 * next_pairs],
                active,
                next_pairs,
            )
        } else {
            let chunk_j = crate::pool::split_len(next_pairs, threads).max(64).next_multiple_of(8);
            let n_chunks = next_pairs.div_ceil(chunk_j);
            let items: Vec<(&mut [Fq4], &mut [Fq4])> = self.q_buf[..4 * next_pairs]
                .chunks_mut(4 * chunk_j)
                .zip(self.b_buf[..4 * next_pairs].chunks_mut(4 * chunk_j))
                .collect();
            let parts = crate::pool::par_map_items(threads, items, |ci, (q_ch, b_ch)| {
                let j_lo = ci * chunk_j;
                let j_hi = (j_lo + chunk_j).min(next_pairs);
                let ch_active = active.saturating_sub(4 * j_lo).min(4 * (j_hi - j_lo));
                fold_chunk_in_place_3(q_ch, b_ch, ch_active, j_hi - j_lo)
            });
            for ci in 1..n_chunks {
                let j_lo = ci * chunk_j;
                let j_hi = (j_lo + chunk_j).min(next_pairs);
                let src_off = 4 * j_lo;
                let dst_off = 2 * j_lo;
                let slots = 2 * (j_hi - j_lo);
                self.q_buf.copy_within(src_off..src_off + slots, dst_off);
                self.b_buf.copy_within(src_off..src_off + slots, dst_off);
            }
            sel_sum3(parts)
        };

        let keep_q = (2 * next_pairs + 4).min(self.q_buf.len());
        self.q_buf[2 * next_pairs..keep_q].fill(Fq4::ZERO);
        self.q_buf.truncate(keep_q);
        let keep_b = (2 * next_pairs + 4).min(self.b_buf.len());
        self.b_buf[2 * next_pairs..keep_b].fill(Fq4::ZERO);
        self.b_buf.truncate(keep_b);
        self.dense_active = pairs;
        self.cached_poly = Some(poly);
    }
}

impl crate::sumcheck_ext::Sc1Source for SelSc1<'_> {
    fn round_poly(&mut self) -> [Fq4; 3] {
        let poly = if let Some(poly) = self.cached_poly.take() {
            poly
        } else {
            assert!(self.rs.len() < FREQ_VARS, "block rounds are pre-evaluated during bind");
            use crate::fext::{ExtField, ExtProdAcc};
            type Pa = <Fq4 as ExtField>::ProdAcc;
            let mut acc = [Pa::default(); 3];
            for u in 0..self.fq.len() / 2 {
                let (q, b) = (
                    sel_line3(self.fq[2 * u], self.fq[2 * u + 1]),
                    sel_line3(self.fb[2 * u], self.fb[2 * u + 1]),
                );
                let (qd, bd) = (
                    sel_line3(self.dq[2 * u], self.dq[2 * u + 1]),
                    sel_line3(self.db[2 * u], self.db[2 * u + 1]),
                );
                for t in 0..3 {
                    acc[t].mac(q[t], b[t]);
                    acc[t].mac(qd[t], bd[t]);
                }
            }
            acc.map(|a| a.reduce())
        };
        self.last_poly = Some(poly);
        poly
    }

    fn bind(&mut self, r: Fq4) {
        let claim = self.last_poly.take().map(|p| crate::sumcheck_ext::eval_deg2_ext(&p, r));
        let round_idx = self.rs.len();
        self.rs.push(r);
        if round_idx < FREQ_VARS {
            for t in [&mut self.fq, &mut self.fb, &mut self.dq, &mut self.db] {
                *t = sel_fold(t, r);
            }
            if self.rs.len() == FREQ_VARS {
                self.materialize_and_eval_round6(claim);
            }
            return;
        }
        self.bind_dense_fused(round_idx, r, claim);
    }

    fn finals(&self) -> (Fq4, Fq4) {
        assert!(!self.q_buf.is_empty(), "all rounds bound");
        (self.q_buf[0], self.b_buf[0])
    }

    fn peak_bytes(&self) -> usize {
        self.peak
    }
}

#[cfg(test)]
mod sel_sc1_diff_tests {
    use super::*;
    use crate::field::{F, P};
    use crate::sumcheck_ext::{
        prove_masked_sc1_fq4_tables_ext, prove_masked_sc1_source, Transcript, UniSumMask4,
    };
    use crate::zk::Shake256Rng;

    #[test]
    fn sel_sc1_fused_matches_explicit_tables_random_and_worst_case() {
        let mut xof = Shake256::new();
        xof.absorb(b"sel-sc1-fused-diff-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));

        // Cover odd and multi-chunk `in_blocks` (`5 * 3 * 6 = 90` -> odd pairs at R7;
        // `32 * 18 * 6 = 3456` -> `next_pairs = 864 >= 512` exercising multi-threaded chunking +
        // compaction), all four `Hop2Desc` modes, extreme coefficients (`-1024, 0, 1023`), and `P-1`.
        for (case_idx, (in_w, in_h, desc)) in [
            (
                80usize,
                48usize,
                Hop2Desc::Crop {
                    in_width: 80,
                    in_height: 48,
                    rect: McuRect { mcu_x: 1, mcu_y: 0, mcu_w: 3, mcu_h: 2 },
                },
            ),
            (
                80,
                48,
                Hop2Desc::Redact {
                    width: 80,
                    height: 48,
                    boxes: vec![McuRect { mcu_x: 1, mcu_y: 1, mcu_w: 2, mcu_h: 2 }],
                },
            ),
            (
                96,
                64,
                Hop2Desc::PixelateMcu {
                    width: 96,
                    height: 64,
                    boxes: vec![McuRect { mcu_x: 0, mcu_y: 1, mcu_w: 4, mcu_h: 2 }],
                },
            ),
            (
                512,
                288,
                Hop2Desc::PixelateBlocks {
                    width: 512,
                    height: 288,
                    block_mask: (0..(32 * 18 * MCU_BLOCKS)).map(|b| b % 5 == 0).collect(),
                },
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let (out_w, out_h) = desc.out_dims();
            let in_prof = HopCommitProfile::derive_with_ranks(in_w, in_h, 4, 2, false).unwrap();
            let out_prof = HopCommitProfile::derive_with_ranks(out_w, out_h, 4, 2, false).unwrap();
            let op = Hop2SelOp::new(&desc, &in_prof, &out_prof).unwrap();

            let mcu_cols = in_w / 16;
            let mcu_rows = in_h / 16;
            let n_blocks = mcu_cols * mcu_rows * MCU_BLOCKS;
            let blocks: Vec<[i16; D]> = (0..n_blocks)
                .map(|b| {
                    core::array::from_fn(|f| match (b + f) % 11 {
                        0 => 0,
                        1 => COEFF_MIN,
                        2 => COEFF_MAX,
                        _ => {
                            let mut raw = [0u8; 2];
                            xof.squeeze(&mut raw);
                            ((i16::from_le_bytes(raw) as i32).rem_euclid(2048) - COEFF_OFFSET) as i16
                        }
                    })
                })
                .collect();
            let in_coeffs = Coeffs { width: in_w, height: in_h, mcu_cols, mcu_rows, blocks };

            let ell_out = out_prof.ell_plane();
            let ell_in = in_prof.ell_plane() + (case_idx % 2);
            let rho_w: Vec<Fq4> = (0..ell_out)
                .map(|j| if j % 4 == 0 { top } else { Fq4::sample_uniform(&mut xof) })
                .collect();
            let eta = if case_idx == 0 { top } else { Fq4::sample_uniform(&mut xof) };
            let mask = UniSumMask4::sample_uniform(
                &mut Shake256Rng::from_seed(b"sel-sc1-mask", &[case_idx as u8; 64]),
                ell_in,
            );
            let link = Fq4::sample_uniform(&mut xof);

            let q_ref = op.build_q_table(&rho_w, ell_in);
            let b_ref = op.build_folded_input(&in_coeffs, eta, ell_in).unwrap();
            let mut tr_ref = Transcript::new(b"sel-sc1-diff");
            let want =
                prove_masked_sc1_fq4_tables_ext(q_ref, b_ref, &mask, link, &mut tr_ref, 1);
            let want_end = tr_ref.challenge_fq4(b"end");

            for th in [1usize, 3, 16] {
                let mut tr_got = Transcript::new(b"sel-sc1-diff");
                let mut src = SelSc1::new(&op, &in_coeffs, &rho_w, eta, ell_in, th).unwrap();
                let got = prove_masked_sc1_source(ell_in, &mut src, &mask, link, &mut tr_got);
                assert_eq!(got.proof, want.proof, "case={case_idx} th={th} proof");
                assert_eq!(got.sigma, want.sigma, "case={case_idx} th={th} sigma");
                assert_eq!(got.e_final, want.e_final, "case={case_idx} th={th} e_final");
                assert_eq!(
                    (got.q_t_eval, got.v_eval, got.mask_eval),
                    (want.q_t_eval, want.v_eval, want.mask_eval),
                    "case={case_idx} th={th} finals"
                );
                assert_eq!(tr_got.challenge_fq4(b"end"), want_end, "case={case_idx} th={th} tr");
            }
        }
    }

    #[test]
    fn unpack_coeffs_kernels_match_reference() {
        use crate::xof::Shake256;

        let naive = |planes: &[Vec<u64>], n_blocks: usize| -> Vec<[i16; D]> {
            (0..n_blocks)
                .map(|b| {
                    let mut blk = [0i16; D];
                    for (f, c) in blk.iter_mut().enumerate() {
                        let mut v = 0i32;
                        for (plane, p) in planes.iter().enumerate() {
                            v |= (((p[b] >> f) & 1) as i32) << plane;
                        }
                        *c = (v - COEFF_OFFSET) as i16;
                    }
                    blk
                })
                .collect()
        };

        let mut xof = Shake256::new();
        xof.absorb(b"unpack-coeffs-diff");
        // Odd and chunk-straddling lengths covering all-zero, all-min, all-max, sparse, and random.
        for &n_blocks in &[1usize, 3, 7, 17, 257, 300] {
            let mut planes = vec![vec![0u64; n_blocks]; HOP_COEFF_PLANES];
            for b in 0..n_blocks {
                match b {
                    0 => {
                        // All zero coefficients => shifted = COEFF_OFFSET = 1 << 10.
                        planes[10][b] = u64::MAX;
                    }
                    1 => {
                        // All COEFF_MIN (-1024) => all planes 0.
                    }
                    2 => {
                        // All COEFF_MAX (1023) => all planes u64::MAX.
                        for p in &mut planes {
                            p[b] = u64::MAX;
                        }
                    }
                    3 => {
                        // Sparse single bits across lanes and planes.
                        for (pl, p) in planes.iter_mut().enumerate() {
                            p[b] = (1u64 << pl) | (1u64 << (63 - pl)) | (1u64 << (15 + pl));
                        }
                    }
                    _ => {
                        for p in &mut planes {
                            let mut raw = [0u8; 8];
                            xof.squeeze(&mut raw);
                            p[b] = u64::from_le_bytes(raw);
                        }
                    }
                }
            }
            let expected = naive(&planes, n_blocks);
            let refs: [&[u64]; HOP_COEFF_PLANES] = core::array::from_fn(|p| planes[p].as_slice());

            let run_kernel = |f: fn(&[&[u64]; HOP_COEFF_PLANES], usize, &mut [core::mem::MaybeUninit<[i16; D]>])| {
                let mut buf = crate::pool::alloc_uninit_vec::<[i16; D]>(n_blocks);
                f(&refs, 0, &mut buf);
                // SAFETY: `f` initializes every slot in `0..n_blocks`.
                unsafe { crate::pool::assume_init_vec(buf) }
            };
            assert_eq!(run_kernel(unpack_range_scalar), expected, "scalar n={n_blocks}");

            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::avx512bw_allowed() {
                let mut buf = crate::pool::alloc_uninit_vec::<[i16; D]>(n_blocks);
                // SAFETY: `avx512bw_allowed()` checked above.
                unsafe { unpack_range_avx512(&refs, 0, &mut buf) };
                let got = unsafe { crate::pool::assume_init_vec(buf) };
                assert_eq!(got, expected, "avx512 n={n_blocks}");
            }

            #[cfg(target_arch = "x86_64")]
            if crate::simd::avx2_allowed() {
                let mut buf = crate::pool::alloc_uninit_vec::<[i16; D]>(n_blocks);
                // SAFETY: `avx2_allowed()` checked above.
                unsafe { unpack_range_avx2(&refs, 0, &mut buf) };
                let got = unsafe { crate::pool::assume_init_vec(buf) };
                assert_eq!(got, expected, "avx2 n={n_blocks}");
            }

            #[cfg(target_arch = "aarch64")]
            {
                let mut buf = crate::pool::alloc_uninit_vec::<[i16; D]>(n_blocks);
                // SAFETY: NEON is mandatory on AArch64.
                unsafe { unpack_range_neon(&refs, 0, &mut buf) };
                let got = unsafe { crate::pool::assume_init_vec(buf) };
                assert_eq!(got, expected, "neon n={n_blocks}");
            }

            // Also test non-zero `lo` offset slicing.
            if n_blocks >= 5 {
                let lo = 2;
                let mut buf = crate::pool::alloc_uninit_vec::<[i16; D]>(n_blocks - lo);
                unpack_range(&refs, lo, &mut buf);
                let got = unsafe { crate::pool::assume_init_vec(buf) };
                assert_eq!(got, expected[lo..], "dispatched offset n={n_blocks}");
            }
        }

        // End-to-end `HopCommitment::unpack_coeffs` across thread counts (including > 256 blocks).
        let (w, h) = (128usize, 96usize); // 8*6*6 = 288 blocks
        let n_blocks = (w / 16) * (h / 16) * MCU_BLOCKS;
        let mut planes = vec![vec![0u64; n_blocks]; HOP_COEFF_PLANES];
        for (b_idx, p0) in planes[0].iter_mut().enumerate() {
            let mut raw = [0u8; 8];
            xof.squeeze(&mut raw);
            *p0 = u64::from_le_bytes(raw) ^ (b_idx as u64);
        }
        for pl in 1..HOP_COEFF_PLANES {
            for b in 0..n_blocks {
                let mut raw = [0u8; 8];
                xof.squeeze(&mut raw);
                planes[pl][b] = u64::from_le_bytes(raw);
            }
        }
        let expected = naive(&planes, n_blocks);
        let comm = HopCommitment {
            u: Vec::new(),
            t: Vec::new(),
            packed_planes: planes,
            col_masks: Vec::new(),
        };
        for &th in &[1usize, 2, 3, 7] {
            let got = comm.unpack_coeffs(w, h, th).unwrap();
            assert_eq!(got.blocks, expected, "unpack_coeffs th={th}");
        }
    }
}
