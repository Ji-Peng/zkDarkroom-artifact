//! Zero-knowledge proofs of the RAW development relation ([`crate::develop`]) over a
//! camera-committed Bayer limb vector, including the tone-table lookup.
//!
//! Witnesses: the committed limbs `b = b_lo + 128 b_hi` (opened against the camera commitment
//! `u_0`); the developed image `w_1` as bytes in its own commitment `u_{w_1}`; the `d` bit-planes
//! of the remainders `rem_y` (commitment `u_rem`, booleanity and a weighted value by the fused
//! range sum-check `SC2`); the lookup multiplicities `m` and all masks (commitment `u_alg`). The
//! table index vector `t` is implicit: `D t_y = (T b)_y + S'_y - rem_y`.
//!
//! The lookup proves `t_y + u w_1[y] in {i + u T[i]}` with the zero-knowledge GKR-LogUp argument
//! ([`crate::gkr_logup`]). The combiner `u` generates `F_{q^2}`, so `x + u w` determines the pair
//! `(x, w)` for all `x, w in F_q`: a lookup hit forces `t_y in [0, N_T)` and `w_1[y] = T[t_y]` in
//! `[0, 255]` without a range proof on `w_1`. The lookup reduces to linear claims on the masks, on
//! the image keys and values at the image point `z`, and on `m~` at the table point. The image
//! claim becomes the claimed sum of `SC1`,
//!
//! ```text
//! sum_j q[j] b_j = a r_Q + (rem~(z) + delta) - S'~(z) - (delta + a M_Q(s) + D u w_1~(z)),
//! ```
//!
//! with `q = T'^T eq(z, .)`, where the first bracket is `SC2`'s masked value and the second is a
//! hidden term carried by the `SC1` link: its `w_1` part is the evaluation of `u_{w_1}` at `z`
//! and enters the root relation linearly. All other claims are batched into one constant-term row
//! of the root relation over `u_alg`. Stage 1 opens `b~(sigma_v)` against `u_0`, the plane
//! evaluations against `u_rem` and `w_1~(z)` against `u_{w_1}`; the root relation is folded by the
//! engine's folding schedule.

use crate::bayer::BayerCameraProfile;
use crate::bayer_signer::BayerSignedMsg;
use crate::compress::{
    absorb_rq_slice_labeled, combine_outer_w_evals, commit_i16_256_ntt_par,
    commit_i16_256_par,
    compile_root_relation_lookup_zk_with_threads, fold_stage1_z_par,
    hash_camera_pk, hash_camera_sig, squeeze_stage1_challenges_labeled,
    CompressedEditProof, ProveError, ZkByteRelationInputs, ZkCompressedEditProof,
    ZkEditRootHeader, ZkEditRootLayout, ZkLookupRelationInputs, ZkLookupRootSpec,
    ZkRemRelationInputs, ZkRemRootHeader, MULT_DIGITS, MULT_MAX,
};
use crate::dct_proof::{DctDesc, DctOp};
use crate::develop::{DevelopError, DevelopOp, DevelopSc1};
use crate::hop1_dct::{DctBlockProof, DctBlockProver, ZkDctRootConfig};
use crate::hop2::{HopCommitProfile, HopCommitment};
use crate::e2e;
use crate::rel::PrgMatrixCache;
use crate::vtime;
use crate::fext::Fq4;
use crate::field::F;
use crate::fold::{
    try_prove_folds_zk_derived_with_threads, verify_folds_zk_derived_with_threads_and_cache,
    FoldProveError, PreAbsorbedRelation, ZkNormMaskOpening,
};
use crate::gkr_logup::{self, ClaimKind, Oracle, ZkLookupClaims, ZkLookupMasks, ZkLookupProof};
use crate::greyhound;
use crate::mldsa;
use crate::profile::{CameraProfile, CameraProfileId, EditKind, EditProfile, PixelFormat};
use crate::profile_builder::{
    build_edit_profile, byte_layout_for, derive_design_hop1, rem_layout_for_output,
    rem_layout_for_planes, DctBlockDesign,
};
use crate::rangeproof::{
    build_col_masks_from_packed_planes, combine_folded_nu_evals, nu_bits_quadratic_coeffs,
    prove_nu_bits_schnorr, verify_nu_bits_schnorr, NuBitsSchnorrLinearClaim4,
    NuBitsSchnorrMask4,
};
use crate::rel::{is_canonical_rq, pack_fq4_scalars, MatrixDomain};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    eq_table_ext, prove_masked_fused_range_cubic_packed_ext,
    prove_masked_sc1_source, sample_fq4_from_rng, verify_masked_fused_range_cubic_ext,
    verify_masked_sc1_ext, CubicUniSumMask4, Transcript, UniSumMask4,
};
use crate::xof::Shake256;
use crate::zk::{self, Shake256Rng, ZkRng};
use crate::{compress, decomp};
use crate::clock::Instant;
use zkd_dng_core::DevDescriptor;

const DEVELOP_ZK_TRANSCRIPT_DOMAIN: &[u8] = b"zkdrk-hop1-develop-zk-v2";
const DEVELOP_HEDGED_RNG_DOMAIN: &[u8] = b"zkdrk-hop1-develop-hedged-rng-v1";
const DERIVED_BAYER_SEED_DOMAIN: &[u8] = b"zkdrk-camera-profile-seed-bayer14-limb7-derived-v1";
const CAPTURE_BINDING_DOMAIN: &[u8] = b"zkdrk-hop1-capture-binding-v1";

/// Camera side of a development statement: sensor geometry and the limb commitment profile.
#[derive(Clone, Debug, PartialEq)]
pub struct DevelopCamera {
    pub width: usize,
    pub height: usize,
    pub profile: CameraProfile,
}

impl DevelopCamera {
    /// Camera of a registered Bayer limb profile (zero-knowledge commitments).
    pub fn from_bayer(p: &BayerCameraProfile) -> Self {
        let profile = CameraProfile::from_parts_with_zk(
            CameraProfileId::DerivedCameraZk,
            p.cam_seed,
            p.params.clone(),
            PixelFormat::RowMajorInterleavedU8Rgb,
            true,
        );
        debug_assert_eq!(profile.seed_b_blind, Some(p.seed_b_blind));
        Self {
            width: p.width,
            height: p.height,
            profile,
        }
    }

    /// Limb camera for an arbitrary even geometry with ranks `(kappa, kappa2)` (column-major limb
    /// layout of the registered profiles, seeds derived from the geometry).
    pub fn derived(width: usize, height: usize, kappa: usize, kappa2: usize, zk: bool) -> Self {
        let (m, r) = crate::bayer::layout_for_entries(2 * width * height);
        let mut xof = Shake256::new();
        xof.absorb(DERIVED_BAYER_SEED_DOMAIN);
        for v in [width, height, kappa, kappa2] {
            xof.absorb(&(v as u64).to_le_bytes());
        }
        xof.absorb(&[zk as u8]);
        let mut cam_seed = [0u8; 32];
        xof.squeeze(&mut cam_seed);
        let (beta_sq, linf_cap) =
            crate::challenge::lane_honest_bounds(m, r, crate::bayer::LIMB_CENTER);
        let params = greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: crate::rel::derive_matrix_seed(&cam_seed, 0, b"cam_A0"),
            seed_b: crate::rel::derive_matrix_seed(&cam_seed, 0, b"cam_Bv"),
            beta_sq,
            linf_cap,
        };
        let id = if zk {
            CameraProfileId::DerivedCameraZk
        } else {
            CameraProfileId::DerivedCamera
        };
        let profile = CameraProfile::from_parts_with_zk(
            id,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
            zk,
        );
        Self {
            width,
            height,
            profile,
        }
    }

    /// Camera commitment to a raw frame: `(u_0, t)` with `u_0` blinded by the seed when the
    /// profile is zero-knowledge.
    pub fn commit(
        &self,
        op: &DevelopOp,
        samples: &[u16],
        cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
        threads: usize,
    ) -> Result<(Vec<Rq>, Vec<Vec<Rq>>), DevelopError> {
        let threads = threads.max(1);
        let pv = &self.profile.params;
        let sp = vtime::span("cam_pack");
        let f = op.pack_limbs_par(samples, threads)?;
        sp.stop();
        let sp = vtime::span("cam_inner");
        let t = greyhound::inner_commits_crt2(pv, &f, threads);
        sp.stop();
        let sp = vtime::span("cam_outer");
        let mut u = greyhound::outer_commit_par(pv, &t, threads);
        sp.stop();
        if let (true, Some(seed), Some(sb)) =
            (self.profile.zk, cam_blind_seed, self.profile.seed_b_blind)
        {
            let _sp = vtime::span("cam_blind");
            let mut r_cam = zk::sample_cam_blinding(seed, self.profile.blind_cols());
            let ub = commit_i16_256_par(&sb, pv.kappa2, &r_cam, threads);
            zk::zeroize_i16_polys(&mut r_cam);
            for (dst, b) in u.iter_mut().zip(ub.iter()) {
                *dst = dst.add(b);
            }
        }
        Ok((u, t))
    }
}

/// A `hop1_develop_*` profile: the zero-knowledge development profile on one camera for one
/// output size, kernel shift `d` and tone-table size `N_T`; with `dct`, the Hop 1 profile that
/// proves the uplink DCT of the developed image in the same relation.
#[derive(Clone, Debug)]
pub struct DevelopProfile {
    pub name: String,
    pub camera: DevelopCamera,
    pub edit: EditProfile,
    pub kernel_shift: u32,
    pub out_len: usize,
    pub table_len: usize,
    pub dct: Option<Hop1DctShape>,
}

/// Shape of the uplink DCT of a Hop 1 profile: the developed image size (multiples of 16), the
/// remainder plane count and the output coefficient commitment.
#[derive(Clone, Debug)]
pub struct Hop1DctShape {
    pub width: usize,
    pub height: usize,
    pub l_rem: usize,
    pub out_commit: HopCommitProfile,
}

impl DevelopProfile {
    /// Derive the profile for `out_len` output values, `d = kernel_shift` remainder planes and a
    /// tone table of `table_len` entries. Fails (with the tuner's reason) if no design passes the
    /// Module-SIS gate, in particular if the root norm `W_0` exceeds what the camera tolerates.
    pub fn derive(
        camera: &DevelopCamera,
        out_len: usize,
        kernel_shift: u32,
        table_len: usize,
    ) -> Result<Self, String> {
        Self::derive_with(camera, out_len, kernel_shift, table_len, None)
    }

    /// The Hop 1 profile: [`Self::derive`] with the uplink DCT of the developed `width x height`
    /// image (multiples of 16, `3 width height = out_len`) under `l_rem` weighted remainder
    /// planes, in one relation and one folded proof.
    pub fn derive_hop1(
        camera: &DevelopCamera,
        out_len: usize,
        kernel_shift: u32,
        table_len: usize,
        dct: (usize, usize, usize),
    ) -> Result<Self, String> {
        Self::derive_with(camera, out_len, kernel_shift, table_len, Some(dct))
    }

    fn derive_with(
        camera: &DevelopCamera,
        out_len: usize,
        kernel_shift: u32,
        table_len: usize,
        dct: Option<(usize, usize, usize)>,
    ) -> Result<Self, String> {
        if !camera.profile.zk {
            return Err("development proofs require a zero-knowledge camera profile".into());
        }
        if !(1..=24).contains(&kernel_shift) {
            return Err("kernel shift out of range".into());
        }
        if !table_len.is_power_of_two() || !(2..=(1 << gkr_logup::MAX_TABLE_VARS)).contains(&table_len) {
            return Err("table size must be a power of two within the lookup bound".into());
        }
        if out_len == 0 || out_len > (1 << gkr_logup::MAX_IMAGE_VARS) || out_len as u64 > MULT_MAX {
            return Err("output size outside the lookup bound".into());
        }
        let rl = rem_layout_for_planes(out_len, kernel_shift as usize)
            .ok_or("no remainder layout")?;
        let lookup = ZkLookupRootSpec {
            mask_scalars: gkr_logup::lookup_scalars(
                image_vars(out_len),
                table_len.trailing_zeros() as usize,
            ),
            mult_len: table_len,
        };
        let rem_vars = 6
            + rl.m_rem.trailing_zeros() as usize
            + rl.r_plane.next_power_of_two().trailing_zeros() as usize;
        let w1 = byte_layout_for(out_len, image_vars(out_len).max(rem_vars))
            .ok_or("no layout for the developed-image commitment")?;
        let shape = match dct {
            None => None,
            Some((width, height, l_rem)) => {
                if !width.is_multiple_of(16) || !height.is_multiple_of(16) || 3 * width * height != out_len || !(1..=32).contains(&l_rem) {
                    return Err("DCT geometry does not match the developed image".into());
                }
                let out_commit = HopCommitProfile::derive(width, height, true).map_err(|e| format!("{e:?}"))?;
                Some(Hop1DctShape { width, height, l_rem, out_commit })
            }
        };
        let dct_design = match &shape {
            None => None,
            Some(sh) => Some(DctBlockDesign {
                out: crate::compress::ZkByteParams::from_params(&sh.out_commit.params),
                out_r_plane: sh.out_commit.r_plane,
                out_seed_b_blind: sh.out_commit.seed_b_blind.ok_or("output commitment is not blinded")?,
                out_ell_plane: sh.out_commit.ell_plane(),
                rem: rem_layout_for_output(sh.out_commit.num_coeffs(), 1u64 << sh.l_rem)
                    .filter(|r| r.l_planes == sh.l_rem)
                    .ok_or("no DCT remainder layout")?,
            }),
        };
        let design = derive_design_hop1(
            &camera.profile,
            EditKind::Develop,
            Some(rl),
            Some(lookup),
            Some(w1),
            dct_design,
        )?;
        let edit = build_edit_profile(&design).ok_or("design does not assemble")?;
        let name = match &shape {
            None => format!(
                "hop1_develop_{}x{}_m{}_d{}_t{}_zk",
                camera.width, camera.height, out_len, kernel_shift, table_len
            ),
            Some(sh) => format!(
                "hop1_{}x{}_m{}_d{}_t{}_dct{}x{}_l{}_zk",
                camera.width, camera.height, out_len, kernel_shift, table_len, sh.width, sh.height, sh.l_rem
            ),
        };
        Ok(Self {
            name,
            camera: camera.clone(),
            edit,
            kernel_shift,
            out_len,
            table_len,
            dct: shape,
        })
    }

    /// Profile matching `desc` on `camera` (output size, kernel shift and table size from the
    /// compiled descriptor).
    pub fn for_descriptor(camera: &DevelopCamera, desc: &DevDescriptor) -> Result<Self, String> {
        let op = DevelopOp::new(desc, camera.width, camera.height, &camera.profile.params)
            .map_err(|e| e.to_string())?;
        Self::derive(camera, op.output_len(), op.shift(), op.table_size())
    }

    /// The Hop 1 profile for development descriptor `desc` and uplink DCT descriptor `dct`.
    pub fn for_descriptors(camera: &DevelopCamera, desc: &DevDescriptor, dct: &DctDesc) -> Result<Self, String> {
        let op = DevelopOp::new(desc, camera.width, camera.height, &camera.profile.params)
            .map_err(|e| e.to_string())?;
        if (op.out_w, op.out_h) != (dct.width, dct.height) {
            return Err("DCT descriptor does not match the developed image".into());
        }
        let l_rem = dct.rem_planes().map_err(|e| format!("{e:?}"))?;
        Self::derive_hop1(camera, op.output_len(), op.shift(), op.table_size(), (dct.width, dct.height, l_rem))
    }

    /// Root witness norm bound `W_0`.
    #[inline]
    pub fn beta_0(&self) -> u64 {
        self.edit.root_cfg.beta_0
    }

    /// Uplink DCT block configuration (Hop 1 profiles).
    pub fn dct_config(&self) -> Option<&ZkDctRootConfig> {
        self.edit.root_cfg.zk_cfg.as_ref()?.dct.as_ref()
    }

    /// Compile and check the uplink DCT descriptor against this Hop 1 profile.
    pub fn dct_operator(&self, dct: &DctDesc) -> Option<DctOp> {
        let sh = self.dct.as_ref()?;
        let op = DctOp::with_output(dct, &sh.out_commit).ok()?;
        (op.l_rem == sh.l_rem).then_some(op)
    }

    /// Compile and check `desc` against this profile.
    pub fn operator(&self, desc: &DevDescriptor) -> Result<DevelopOp, DevelopError> {
        let op = DevelopOp::new(
            desc,
            self.camera.width,
            self.camera.height,
            &self.camera.profile.params,
        )?;
        if op.output_len() != self.out_len
            || op.shift() != self.kernel_shift
            || op.table_size() != self.table_len
        {
            return Err(DevelopError::Geometry(
                "descriptor does not match the profile",
            ));
        }
        Ok(op)
    }

    /// `(ell_v, ell_w)`: sum-check dimensions over limb positions and output indices.
    fn geometry(&self) -> Option<(usize, usize)> {
        let pv = &self.camera.profile.params;
        let pr = self.edit.params_rem.as_ref()?;
        let bc = self.w1_config()?;
        if self.edit.edit_kind != EditKind::Develop
            || !self.edit.is_zk()
            || self.edit.l_planes != self.kernel_shift as usize
            || self.edit.r_plane == 0
            || pr.r != self.edit.l_planes * self.edit.r_plane
            || self.out_len > D * pr.m * self.edit.r_plane
            || self.out_len > D * bc.params.m * bc.params.r
        {
            return None;
        }
        let ell_v =
            6 + pv.m.trailing_zeros() as usize + pv.r.next_power_of_two().trailing_zeros() as usize;
        let min_rem = 6
            + pr.m.trailing_zeros() as usize
            + self.edit.r_plane.next_power_of_two().trailing_zeros() as usize;
        let min_w1 = 6
            + bc.params.m.trailing_zeros() as usize
            + bc.params.r.next_power_of_two().trailing_zeros() as usize;
        let ell_w = image_vars(self.out_len).max(min_rem);
        (min_w1 <= ell_w).then_some((ell_v, ell_w))
    }

    /// Configuration of the commitment `u_{w_1}` to the developed image.
    fn w1_config(&self) -> Option<&crate::compress::ZkByteRootConfig> {
        self.edit.root_cfg.zk_cfg.as_ref()?.w1.as_ref()
    }
}

/// Variables of the lookup's image tree for `len` outputs.
fn image_vars(len: usize) -> usize {
    len.next_power_of_two().trailing_zeros() as usize
}

/// 64-byte binding of an authenticated capture record (signed message, camera key, signature).
pub fn capture_binding(
    msg: &BayerSignedMsg,
    pk: &mldsa::PublicKey,
    sig: &mldsa::Signature,
) -> [u8; 64] {
    let mut xof = Shake256::new();
    xof.absorb(CAPTURE_BINDING_DOMAIN);
    xof.absorb(&msg.to_bytes());
    xof.absorb(&hash_camera_pk(pk));
    xof.absorb(&hash_camera_sig(sig));
    let mut out = [0u8; 64];
    xof.squeeze(&mut out);
    out
}

/// Check a capture record against a development descriptor (signature, geometry, CFA, bit depth,
/// black and white levels) and return its binding and `u_0`.
pub fn authenticate_capture(
    msg: &BayerSignedMsg,
    pk: &mldsa::PublicKey,
    sig: &mldsa::Signature,
    desc: &DevDescriptor,
    camera: &DevelopCamera,
) -> Option<([u8; 64], Vec<Rq>)> {
    let profile_matches = if msg.profile_id == crate::bayer::BayerCameraProfileId::DerivedZk {
        msg.matches_derived_camera(camera)
    } else {
        *camera == DevelopCamera::from_bayer(&BayerCameraProfile::registered(msg.profile_id))
    };
    if !profile_matches || !msg.verify(pk, sig)
        || msg.width as usize != camera.width
        || msg.height as usize != camera.height
        || msg.meta.cfa as u8 != desc.cfa as u8
        || msg.meta.bits != desc.bits
        || msg.meta.black != desc.black
        || msg.meta.white != desc.white
    {
        return None;
    }
    Some((capture_binding(msg, pk, sig), msg.u0.clone()))
}

/// Commitments of the developed image `w_1`: the blinded byte commitment `u_{w_1}` (absorbed
/// before the lookup challenges) and the blinded Stage-1 partial-evaluation commitment
/// `v_{w_1}`.
#[derive(Clone, PartialEq, Eq)]
pub struct DevelopImageCommitments {
    pub u_w1: Vec<Rq>,
    pub v_w1: Vec<Rq>,
}

impl DevelopImageCommitments {
    /// Serialized size in bytes.
    pub fn serialized_bytes(&self) -> usize {
        (self.u_w1.len() + self.v_w1.len()) * D * 8
    }
}

/// Development proof: the lookup argument, the commitments of the developed image and the
/// compressed root proof; a Hop 1 proof also carries the uplink DCT block.
#[derive(Clone, PartialEq, Eq)]
pub struct DevelopProof {
    pub lookup: ZkLookupProof,
    pub w1: DevelopImageCommitments,
    pub body: CompressedEditProof,
    pub dct: Option<DctBlockProof>,
    /// Delegated evaluation of the development weight (whole-MCU images).
    pub scq: Option<crate::scq::ScqProof>,
}

impl DevelopProof {
    /// Serialized size in bytes, the share of the lookup, the image commitments and the DCT
    /// block, and the breakdown of the compressed body.
    pub fn size(
        &self,
        profile: &DevelopProfile,
    ) -> (usize, usize, compress::CompressedEditProofSize) {
        let b = self.body.size_breakdown(&profile.edit);
        let l = self.lookup.serialized_bytes()
            + self.w1.serialized_bytes()
            + self.dct.as_ref().map_or(0, DctBlockProof::serialized_bytes)
            + self.scq.as_ref().map_or(0, crate::scq::ScqProof::serialized_bytes);
        (l + b.total_bytes, l, b)
    }
}

/// Sub-phase timer printed to stderr as `hop1_prof <label>=<s>` when `ZKD_HOP1_PROFILE=1`;
/// restarts `t` either way.
fn prof(label: &str, t: &mut Instant) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("ZKD_HOP1_PROFILE").is_some_and(|v| v == "1")) {
        let hwm = crate::multihop::procmem::hwm_kib() as u64;
        #[cfg(feature = "mem-trace")]
        {
            let (cur, ipeak) = crate::memtrace::interval();
            eprintln!(
                "hop1_prof {label}={:.4} hwm_mib={} heap_mib={} heap_peak_mib={}",
                t.elapsed().as_secs_f64(),
                hwm / 1024,
                cur >> 20,
                ipeak >> 20
            );
            let [rss, arena, free, mmapped] = crate::memtrace::allocator_view();
            eprintln!("hop1_alloc {label} rss_mib={rss} arena_mib={arena} arena_free_mib={free} mmap_mib={mmapped}");
            if std::env::var_os("ZKD_MEMTRACE_STEPS").is_some() {
                crate::memtrace::report(label);
                crate::memtrace::reset();
            }
        }
        #[cfg(not(feature = "mem-trace"))]
        eprintln!("hop1_prof {label}={:.4} hwm_mib={}", t.elapsed().as_secs_f64(), hwm / 1024);
    }
    *t = Instant::now();
}

/// Elements per parallel task of the element-wise witness loops.
const PAR_GRAIN: usize = 1 << 16;

/// Table outputs `w_1[y] = T[t_y]` and the multiplicities `m_t = #{y : t_y = t}` in a single
/// parallel pass over `t_idx` (per-worker 32-bit histograms summed at the end).
fn table_outputs_and_counts(t_idx: &[u32], table: &[u8], threads: usize) -> (Vec<u8>, Vec<u64>) {
    let n_t = table.len();
    let len = t_idx.len();
    let mut w1_uninit = crate::pool::alloc_uninit_vec::<u8>(len);
    let workers = threads.max(1).min(len.max(1));
    let chunk = crate::pool::split_len(len, workers);
    let parts = if len == 0 {
        Vec::new()
    } else {
        let items: Vec<(usize, &mut [core::mem::MaybeUninit<u8>])> =
            w1_uninit.chunks_mut(chunk).enumerate().collect();
        crate::pool::par_map_items(workers, items, |_, (ci, out)| {
            let lo = ci * chunk;
            let hi = lo + out.len();
            let mut h = vec![0u32; n_t];
            for (dst, &t) in out.iter_mut().zip(&t_idx[lo..hi]) {
                let idx = t as usize;
                dst.write(table[idx]);
                h[idx] += 1;
            }
            h
        })
    };
    // SAFETY: disjoint chunks covered `0..len` and every slot was initialized above.
    let w1 = unsafe { crate::pool::assume_init_vec(w1_uninit) };
    let mut mult = vec![0u64; n_t];
    for h in &parts {
        for (m, &c) in mult.iter_mut().zip(h) {
            *m += u64::from(c);
        }
    }
    (w1, mult)
}

/// Precomputed development and uplink DCT witnesses built during the Hop 1 output phase and
/// moved into the Hop 1 prover so neither witness is computed twice.
pub(crate) struct Hop1Precomputed {
    pub t_idx: Vec<u32>,
    pub rem_packed: Vec<Vec<u64>>,
    pub w1: Vec<u8>,
    pub mult: Vec<u64>,
    pub dct: Option<(zkd_jpeg_core::Coeffs, Vec<Vec<u64>>)>,
}

/// Compute `(t_idx, rem_packed, w_1, mult)` in MCU-major output order from `samples` in a single
/// fused parallel pass without materializing an unpacked `Vec<u32>` remainder buffer.
pub(crate) fn compute_develop_witness(
    op: &DevelopOp,
    samples: &[u16],
    threads: usize,
) -> Result<(Vec<u32>, Vec<Vec<u64>>, Vec<u8>, Vec<u64>), DevelopError> {
    op.witness_fused_packed(samples, threads.max(1))
}

/// Prover phase timings in seconds.
#[derive(Clone, Debug, Default)]
pub struct DevelopProveTimings {
    pub witness_s: f64,
    pub rem_commit_s: f64,
    pub alg_commit_s: f64,
    pub gkr_s: f64,
    pub sc2_s: f64,
    pub q_table_s: f64,
    pub sc1_s: f64,
    pub stage1_s: f64,
    pub root_s: f64,
    pub folds_s: f64,
    pub terminal_s: f64,
    pub total_s: f64,
    pub peak_table_bytes: usize,
    /// Uplink DCT block (Hop 1): remainder planes and masks, and the three sum-checks.
    pub dct_commit_s: f64,
    pub dct_sumcheck_s: f64,
    /// Delegated evaluation of `q~(sigma)` after `SC1`.
    pub scq_s: f64,
}

/// Verifier phase timings in seconds.
#[derive(Clone, Debug, Default)]
pub struct DevelopVerifyTimings {
    /// Uplink DCT block sum-checks and operator evaluations (Hop 1).
    pub dct_s: f64,
    pub compile_s: f64,
    pub gkr_s: f64,
    pub sc2_s: f64,
    pub sc1_s: f64,
    pub eval_q_s: f64,
    pub root_s: f64,
    pub folds_s: f64,
    pub total_s: f64,
}

fn init_transcript(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    op: &DevelopOp,
    ell_v: usize,
    ell_w: usize,
    dct: Option<(&ZkDctRootConfig, &DctOp, &[Rq])>,
) -> Transcript {
    let mut tr = Transcript::new(DEVELOP_ZK_TRANSCRIPT_DOMAIN);
    tr.absorb_bytes(b"capture_binding", binding);
    tr.absorb_bytes(b"edit_profile_digest", &profile.edit.edit_digest);
    op.absorb(&mut tr);
    tr.absorb_u64(b"ell_v", ell_v as u64);
    tr.absorb_u64(b"ell_w", ell_w as u64);
    absorb_rq_slice_labeled(&mut tr, b"u_0", u_0);
    if let Some((cfg, dop, u_1)) = dct {
        crate::hop1_dct::absorb_statement(&mut tr, cfg, dop, u_1);
    }
    tr
}

/// Public tone table as lookup values.
fn table_fq4(op: &DevelopOp) -> Vec<Fq4> {
    op.table
        .entries
        .iter()
        .map(|&v| Fq4::from_u64(u64::from(v)))
        .collect()
}

/// Weights `2^l` of the remainder planes in the value claim of `SC2`.
fn plane_weights(d: u32) -> Vec<u64> {
    (0..d).map(|l| 1u64 << l).collect()
}

// The lookup combiner lies in `F_{q^2}` and outside `F_q`: `{1, eta}` is an `F_q`-basis of
// `F_{q^2}`, so `x + eta w` (with `x, w in F_q`) determines `(x, w)`. Every key that enters the
// image side is such a pair of base-field values (the implicit quotient of the committed limbs and
// remainder bits, and an entry of `u_{w_1}`), and so is every table key `t + eta T[t]`.
const _: () = assert!(
    gkr_logup::PACKED_ETA.c0.c0.0 == 0
        && gkr_logup::PACKED_ETA.c0.c1.0 != 0
        && gkr_logup::PACKED_ETA.c1.c0.0 == 0
        && gkr_logup::PACKED_ETA.c1.c1.0 == 0
);

/// Coefficient `D u` of `w_1~(z)` in the hidden `SC1` link.
fn w1_link_coeff(divisor: u64) -> Fq4 {
    Fq4::from_u64(divisor).mul(gkr_logup::PACKED_ETA)
}

/// The developed image as the byte witness of `u_{w_1}`: ring `j` holds `w_1[64 j .. 64 j + 64]`,
/// zero-padded to `m r` rings.
fn pack_image_bytes(w1: &[u8], rings: usize, threads: usize) -> Vec<[u8; D]> {
    // SAFETY: `[u8; D]` is valid at the all-zero bit pattern.
    let mut f: Vec<[u8; D]> = unsafe { crate::pool::zeroed_vec(rings) };
    let per = (PAR_GRAIN / D).max(1);
    crate::pool::par_chunks_mut(threads, &mut f, per, |ci, out| {
        for (j, ring) in out.iter_mut().enumerate() {
            let lo = (ci * per + j) * D;
            if lo < w1.len() {
                let hi = (lo + D).min(w1.len());
                ring[..hi - lo].copy_from_slice(&w1[lo..hi]);
            }
        }
    });
    f
}

/// Convert `w1` bytes into `rings` degree-64 polynomials (zero-padded), reusing `w1`'s backing
/// allocation in place when its capacity is a multiple of `D`.
fn pack_image_bytes_in_place(mut w1: Vec<u8>, rings: usize, threads: usize) -> Vec<[u8; D]> {
    let total_bytes = rings * D;
    if w1.len() <= total_bytes {
        if w1.capacity() < total_bytes {
            w1.reserve_exact(total_bytes - w1.len());
        }
        if w1.capacity().is_multiple_of(D) {
            w1.resize(total_bytes, 0);
            let mut md = core::mem::ManuallyDrop::new(w1);
            let ptr = md.as_mut_ptr() as *mut [u8; D];
            let len = md.len() / D;
            let cap = md.capacity() / D;
            // SAFETY: `[u8; D]` has alignment 1 (identical to `u8`), `len * D == md.len()`, and
            // `cap * D == md.capacity()`, so the allocation layout matches identically.
            return unsafe { Vec::from_raw_parts(ptr, len, cap) };
        }
    }
    pack_image_bytes(&w1, rings, threads)
}

/// Rebuild the byte witness of `u_{w_1}` from packed lookup keys (`k >> PACKED_VALUE_SHIFT`).
fn pack_image_bytes_from_keys(keys: &[u32], rings: usize, threads: usize) -> Vec<[u8; D]> {
    // SAFETY: `[u8; D]` is valid at the all-zero bit pattern.
    let mut f: Vec<[u8; D]> = unsafe { crate::pool::zeroed_vec(rings) };
    let per = (PAR_GRAIN / D).max(1);
    crate::pool::par_chunks_mut(threads, &mut f, per, |ci, out| {
        for (j, ring) in out.iter_mut().enumerate() {
            let lo = (ci * per + j) * D;
            if lo >= keys.len() {
                break;
            }
            let hi = (lo + D).min(keys.len());
            for (dst, &k) in ring[..hi - lo].iter_mut().zip(&keys[lo..hi]) {
                *dst = (k >> gkr_logup::PACKED_VALUE_SHIFT) as u8;
            }
        }
    });
    f
}

/// Squeezed after the lookup: combiner of the claims discharged in one batched root row.
const LOOKUP_BATCH_LABEL: &[u8] = b"zkdrk-hop1-lookup-batch";

/// Split the lookup claims into the `SC1` link (from the image-denominator claim) and one batched
/// claim over masks and multiplicities. Returns `None` on an unexpected claim shape.
///
/// The image-denominator claim reads `M_Q(s) + c_x x~(z) + c_w w~(z) = r_Q` with `c_w = u c_x`.
/// With `D x = T b + S' - rem` it becomes
/// `(T b)~(z) = a r_Q - a M_Q(s) + rem~(z) - D u w~(z) - S'~(z)` for `a = D / c_x`, i.e. `SC1`
/// claims `a r_Q + s_rem_hat - S'~(z)` and its hidden link is
/// `delta_link + a M_Q(s) + D u w~(z)`.
fn split_lookup_claims(
    claims: &ZkLookupClaims,
    divisor: u64,
    table_len: usize,
    lambda: Fq4,
) -> Option<(Fq4, ZkLookupRelationInputs)> {
    let eta = gkr_logup::PACKED_ETA;
    let mut out = ZkLookupRelationInputs {
        mult_weights: vec![Fq4::ZERO; table_len],
        ..Default::default()
    };
    let mut sc1 = None;
    let mut pow = Fq4::ONE;
    let mut eq_tab: Option<Vec<Fq4>> = None;
    for c in &claims.claims {
        if c.kind == ClaimKind::ImageDenominator {
            let [kx, kw] = c.evaluations.as_slice() else {
                return None;
            };
            if kx.oracle != Oracle::ImageKeys
                || kw.oracle != Oracle::ImageValues
                || kx.point != claims.image_point
                || kw.point != claims.image_point
                || kx.coeff == Fq4::ZERO
                || kw.coeff != kx.coeff.mul(eta)
                || sc1.is_some()
            {
                return None;
            }
            let a = Fq4::from_u64(divisor).mul(kx.coeff.inv());
            out.sc1_link = c.masks.iter().map(|&(i, k)| (i, a.mul(k))).collect();
            sc1 = Some(a.mul(c.rhs));
            continue;
        }
        for e in &c.evaluations {
            if e.oracle != Oracle::Multiplicities || e.point != claims.table_point {
                return None;
            }
            let eq = eq_tab.get_or_insert_with(|| eq_table_ext(&claims.table_point));
            let w = pow.mul(e.coeff);
            for (dst, &q) in out.mult_weights.iter_mut().zip(eq.iter()) {
                *dst = dst.add(w.mul(q));
            }
        }
        out.masks
            .extend(c.masks.iter().map(|&(i, k)| (i, pow.mul(k))));
        out.rhs = out.rhs.add(pow.mul(c.rhs));
        pow = pow.mul(lambda);
    }
    Some((sc1?, out))
}

/// Hidden development witness (exposed for negative tests).
#[derive(Clone, Debug)]
pub(crate) struct DevelopWitness {
    /// Table indices `t_y`.
    pub t: Vec<u32>,
    /// Remainders `rem_y in [0, D)`.
    pub rem: Vec<u32>,
    /// Developed values `w_1[y] = T[t_y]`.
    pub w1: Vec<u8>,
    /// Multiplicities `m_t`.
    pub mult: Vec<u64>,
    /// Lookup keys replacing `t_y + u w_1[y]` at single positions.
    pub key_overrides: Vec<(usize, Fq4)>,
    /// Committed image entries shifted off their byte value: entry `y` of `u_{w_1}` becomes
    /// `w_1[y] + s` in `F_q`.
    pub w1_shift: Vec<(usize, i64)>,
    /// Input of the uplink DCT in place of `w_1` (MCU-major bytes): the DCT block, its `SC1` and
    /// the partial evaluations at the DCT point read these bytes instead of the committed image.
    pub dct_input: Option<Vec<u8>>,
}

/// Witness modification applied between witness generation and commitment (tests only).
pub(crate) type WitnessTamper<'a> = &'a dyn Fn(&mut DevelopWitness);

/// Prove the development statement: the hidden developed image `w_1` is the tone-mapped
/// development of the frame committed in `u_0` under `desc`.
///
/// `cam_blind_seed` is the camera's 64-byte blinding seed; `rng` supplies the zero-knowledge
/// masks (hedged with the statement).
#[allow(clippy::too_many_arguments)]
pub fn prove_develop<R: ZkRng>(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    samples: &[u16],
    desc: &DevDescriptor,
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
) -> Result<(DevelopProof, DevelopProveTimings), ProveError> {
    prove_develop_inner(
        profile,
        binding,
        u_0,
        samples,
        desc,
        cam_blind_seed,
        rng,
        threads,
        None,
        None,
    )
}

/// Uplink DCT inputs of a Hop 1 proof: the DCT descriptor, the output commitment `u_1` with its
/// opening (the coefficients of the developed image) and the output's 64-byte blinding seed.
#[derive(Clone, Copy)]
pub struct Hop1DctInputs<'a> {
    pub desc: &'a DctDesc,
    pub out: &'a HopCommitment,
    pub out_blind_seed: &'a [u8; zk::SECRET_SEED_BYTES],
}

/// Prove the Hop 1 statement: the hidden developed image `w_1` is the tone-mapped development
/// of the frame committed in `u_0` under `desc`, and `u_1` commits the quantized DCT
/// coefficients of that same `w_1` under `dct.desc`. One relation, one folded proof.
#[allow(clippy::too_many_arguments)]
pub fn prove_hop1<R: ZkRng>(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    samples: &[u16],
    desc: &DevDescriptor,
    dct: Hop1DctInputs<'_>,
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
) -> Result<(DevelopProof, DevelopProveTimings), ProveError> {
    prove_develop_inner(profile, binding, u_0, samples, desc, cam_blind_seed, rng, threads, Some(dct), None)
}

/// Optional sequential wall-clock breakdown of a Hop 1 proof.
#[derive(Default)]
pub(crate) struct Hop1Clock {
    last: Option<Instant>,
    pub rows: Vec<(&'static str, f64)>,
}

impl Hop1Clock {
    pub fn start(&mut self) { self.last = Some(Instant::now()); }
    pub fn lap(&mut self, name: &'static str) {
        let now = Instant::now();
        if let Some(last) = self.last.replace(now) {
            self.rows.push((name, now.duration_since(last).as_secs_f64()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_develop_inner<R: ZkRng>(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    samples: &[u16],
    desc: &DevDescriptor,
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    rng: &mut R,
    threads: usize,
    dct: Option<Hop1DctInputs<'_>>,
    tamper: Option<WitnessTamper<'_>>,
) -> Result<(DevelopProof, DevelopProveTimings), ProveError> {
    prove_develop_timed_inner(
        profile,
        binding,
        u_0,
        samples,
        desc,
        cam_blind_seed,
        rng,
        threads,
        dct,
        tamper,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_develop_timed_inner<R: ZkRng>(
    profile: &DevelopProfile, binding: &[u8; 64], u_0: &[Rq], samples: &[u16],
    desc: &DevDescriptor, cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES], rng: &mut R,
    threads: usize, dct: Option<Hop1DctInputs<'_>>, tamper: Option<WitnessTamper<'_>>,
    mut clock: Option<&mut Hop1Clock>, pre: Option<Hop1Precomputed>,
) -> Result<(DevelopProof, DevelopProveTimings), ProveError> {
    let total_t0 = Instant::now();
    #[cfg(test)]
    let honest = tamper.is_none();
    let threads = threads.max(1);
    let mut tm = DevelopProveTimings::default();
    let op = profile
        .operator(desc)
        .map_err(|_| ProveError::InvalidInput("invalid descriptor"))?;
    let (ell_v, ell_w) = profile
        .geometry()
        .ok_or(ProveError::InvalidInput("invalid develop profile"))?;
    let pv = &profile.camera.profile.params;
    let cfg = &profile.edit.root_cfg;
    let pr = profile
        .edit
        .params_rem
        .as_ref()
        .ok_or(ProveError::InvalidInput("missing params_rem"))?;
    let rc = cfg
        .rem
        .ok_or(ProveError::InvalidInput("missing rem root config"))?;
    let zc = cfg
        .zk_cfg
        .as_ref()
        .ok_or(ProveError::InvalidInput("missing zk config"))?;
    let zrc = zc
        .rem
        .ok_or(ProveError::InvalidInput("missing zk rem config"))?;
    let layout = ZkEditRootLayout::from_config(
        pv,
        Some(pr),
        profile.edit.r_plane,
        profile.edit.l_planes,
        cfg,
    )
    .ok_or(ProveError::InvalidInput("invalid ZK root layout"))?;
    let rl = layout
        .rem
        .ok_or(ProveError::InvalidInput("missing rem layout"))?;
    let lookup_base = layout
        .lookup_scalar_base()
        .ok_or(ProveError::InvalidInput("missing lookup block"))?;
    if u_0.len() != pv.kappa2 || layout.ell_v != ell_v || rl.ell_w != ell_w {
        return Err(ProveError::InvalidInput(
            "camera commitment or profile layout mismatch",
        ));
    }
    let bc = *profile
        .w1_config()
        .ok_or(ProveError::InvalidInput("missing image commitment config"))?;
    let bl = layout
        .w1
        .ok_or(ProveError::InvalidInput("missing image commitment layout"))?;
    let pw1 = bc.params.to_params();
    let m_w = op.output_len();
    let n_t = op.table_size();
    let divisor = op.divisor();
    // Uplink DCT block of a Hop 1 proof: configuration, layout, operator, segments.
    let dct_ctx = match dct {
        None => None,
        Some(inp) => {
            let dc = zc.dct.as_ref().ok_or(ProveError::InvalidInput("profile has no DCT block"))?;
            let dl = layout.dct.as_ref().ok_or(ProveError::InvalidInput("profile has no DCT block"))?;
            let dop = profile
                .dct_operator(inp.desc)
                .ok_or(ProveError::InvalidInput("invalid DCT descriptor"))?;
            if (op.out_w, op.out_h) != (dop.desc.width, dop.desc.height) {
                return Err(ProveError::InvalidInput("DCT descriptor does not match the developed image"));
            }
            let segs = layout
                .norm_segments(zc)
                .ok_or(ProveError::InvalidInput("invalid Hop 1 norm segments"))?;
            Some((inp, dc, dl, dop, segs))
        }
    };
    if dct_ctx.is_none() && zc.dct.is_some() {
        return Err(ProveError::InvalidInput("Hop 1 profile needs the DCT inputs"));
    }

    // Witness: limbs, table indices, remainders, developed values, multiplicities.
    let t0 = Instant::now();
    let mut tp = t0;
    let f = op
        .pack_limbs_par(samples, threads)
        .map_err(|_| ProveError::InvalidInput("invalid frame"))?;
    prof("w_pack_limbs", &mut tp);
    let d_shift = op.shift();
    debug_assert_eq!(divisor, 1u64 << d_shift);
    let expected_words = m_w.div_ceil(64);
    let (t_idx, rem_unpacked, mut pre_rem_packed, w1, mult, pre_dct) = match (pre, tamper.is_some()) {
        (Some(Hop1Precomputed { t_idx, rem_packed, w1, mult, dct: pre_dct }), false) => {
            if t_idx.len() != m_w
                || w1.len() != m_w
                || mult.len() != n_t
                || rem_packed.len() != d_shift as usize
                || rem_packed.iter().any(|p| p.len() != expected_words)
            {
                return Err(ProveError::InvalidInput("precomputed witness shape mismatch"));
            }
            prof("w_op_witness", &mut tp);
            prof("w_w1_mult", &mut tp);
            (t_idx, Vec::new(), Some(rem_packed), w1, mult, pre_dct)
        }
        (None, false) => {
            let (t_idx, rem_packed, w1, mult) = op
                .witness_fused_packed(samples, threads)
                .map_err(|_| ProveError::InvalidInput("invalid frame"))?;
            prof("w_op_witness", &mut tp);
            prof("w_w1_mult", &mut tp);
            (t_idx, Vec::new(), Some(rem_packed), w1, mult, None)
        }
        (_, true) => {
            // Tamper tests may mutate `wit.rem` directly, so materialize unpacked remainders.
            let (t_idx, rem) = op
                .witness(samples, threads)
                .map_err(|_| ProveError::InvalidInput("invalid frame"))?;
            prof("w_op_witness", &mut tp);
            let (w1, mult) = table_outputs_and_counts(&t_idx, &op.table.entries, threads);
            prof("w_w1_mult", &mut tp);
            (t_idx, rem, None, w1, mult, None)
        }
    };
    let mut wit = DevelopWitness {
        t: t_idx,
        rem: rem_unpacked,
        w1,
        mult,
        key_overrides: Vec::new(),
        w1_shift: Vec::new(),
        dct_input: None,
    };
    if let Some(tamper) = tamper {
        tamper(&mut wit);
    }
    if wit.mult.iter().any(|&m| m > MULT_MAX) {
        return Err(ProveError::InvalidInput("multiplicity out of range"));
    }
    let t_v = greyhound::inner_commits_crt2(pv, &f, threads);
    prof("w_t_v", &mut tp);
    tm.witness_s = t0.elapsed().as_secs_f64();

    if let Some(c) = clock.as_deref_mut() { c.lap("witness"); }
    // u_rem: the d remainder planes; u_{w_1}: the developed image as bytes.
    let t0 = Instant::now();
    // Packed lookup keys, built in the buffer of the table indices (their last use).
    let keys: Vec<u32> = {
        let mut keys = std::mem::take(&mut wit.t);
        let w1 = &wit.w1;
        crate::pool::par_chunks_mut(threads, &mut keys, PAR_GRAIN, |ci, out| {
            let lo = ci * PAR_GRAIN;
            for (k, &w) in out.iter_mut().zip(&w1[lo..]) {
                debug_assert_eq!(*k >> gkr_logup::PACKED_VALUE_SHIFT, 0);
                *k |= u32::from(w) << gkr_logup::PACKED_VALUE_SHIFT;
            }
        });
        keys
    };
    prof("r_keys", &mut tp);
    let (packed, actual_r_plane) = match pre_rem_packed.take() {
        Some(packed) => {
            let actual_r_plane = m_w.div_ceil(D * pr.m).max(1);
            (packed, actual_r_plane)
        }
        None => {
            let rem = &wit.rem;
            crate::rangeproof::pack_value_bit_planes_par(
                rem.len(),
                d_shift as usize,
                |i| rem[i],
                pr.m,
                threads,
            )
        }
    };
    wit.rem = Vec::new();
    prof("r_pack_planes", &mut tp);
    if actual_r_plane > profile.edit.r_plane {
        return Err(ProveError::InvalidInput(
            "plane chunks exceed profile r_plane",
        ));
    }
    let col_masks =
        build_col_masks_from_packed_planes(&packed, pr.m, profile.edit.r_plane, threads);
    // The planes are rebuilt from the column masks for SC2 (not held through the lookup).
    let (plane_words, n_planes) = (packed.first().map_or(0, Vec::len), packed.len());
    drop(packed);
    prof("r_col_masks", &mut tp);
    let (mut u_rem, t_rem, inner_s, outer_s) =
        greyhound::commit_bits_col_masks_ntt_with_timings(pr, &col_masks, threads);
    prof("r_commit", &mut tp);
    if std::env::var_os("ZKD_HOP1_PROFILE").is_some_and(|v| v == "1") {
        eprintln!("hop1_prof r_commit_inner={inner_s:.4} r_commit_outer={outer_s:.4}");
    }
    let f_w1 = pack_image_bytes_in_place(std::mem::take(&mut wit.w1), pw1.m * pw1.r, threads);
    let (mut u_w1, t_w1) = if wit.w1_shift.is_empty() {
        greyhound::commit_u8_crt2_ntt(&pw1, &f_w1, threads)
    } else {
        let mut t = greyhound::inner_commits_crt2_with_domain(&pw1, MatrixDomain::Ntt, &f_w1, threads);
        shift_inner_commitments(&pw1, &wit.w1_shift, &mut t);
        (greyhound::outer_commit_ntt_threads(&pw1, &t, threads), t)
    };
    prof("r_commit_w1", &mut tp);
    tm.rem_commit_s = t0.elapsed().as_secs_f64();

    let mut tr = init_transcript(
        profile,
        binding,
        u_0,
        &op,
        ell_v,
        ell_w,
        dct_ctx.as_ref().map(|(inp, dc, _, dop, _)| (*dc, dop, inp.out.u.as_slice())),
    );
    let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, layout.m_cam_blind);

    // Hedge the mask randomness with the statement fixed so far.
    let mut stmt0 = [0u8; 64];
    tr.clone_xof().squeeze(&mut stmt0);
    let mut raw = [0u8; zk::SECRET_SEED_BYTES];
    rng.fill_bytes(&mut raw);
    let mut hx = Shake256::new();
    hx.absorb(DEVELOP_HEDGED_RNG_DOMAIN);
    hx.absorb(&raw);
    hx.absorb(&stmt0);
    let mut hedged = [0u8; zk::SECRET_SEED_BYTES];
    hx.squeeze(&mut hedged);
    zk::zeroize_bytes(&mut raw);
    let mut hrng = Shake256Rng::from_seed(DEVELOP_HEDGED_RNG_DOMAIN, &hedged);
    zk::zeroize_bytes(&mut hedged);
    let rng = &mut hrng;

    let t0 = Instant::now();
    let r_brem = zk::sample_crt_blinding_i16(rng, zrc.blind_bits_brem, rl.m_brem_blind);
    let u_rem_blind = commit_i16_256_ntt_par(&zrc.seed_brem_blind_256, pr.kappa2, &r_brem, threads);
    for (dst, b) in u_rem.iter_mut().zip(u_rem_blind.iter()) {
        *dst = dst.add(b);
    }
    let mut r_bw1 = zk::sample_crt_blinding_i16(rng, bc.blind_bits_b, bl.m_b_blind);
    let u_w1_blind = commit_i16_256_ntt_par(&bc.seed_b_blind_256, pw1.kappa2, &r_bw1, threads);
    for (dst, b) in u_w1.iter_mut().zip(u_w1_blind.iter()) {
        *dst = dst.add(b);
    }

    // u_alg: SC1 mask, Level-0 norm masks, the remainder block (delta_link, SC2 mask, nu-bit
    // masks), the lookup masks, then the multiplicity digits.
    let weights = plane_weights(op.shift());
    let l_planes = weights.len();
    let sc1_mask = UniSumMask4::sample_uniform(rng, ell_v);
    let norm_opening0 = ZkNormMaskOpening::sample_uniform(rng, layout.ell_norm_0);
    let delta_link = sample_fq4_from_rng(rng);
    let sc2_mask = CubicUniSumMask4::sample_uniform(rng, ell_w);
    let nu_mask = NuBitsSchnorrMask4::sample_uniform(rng, l_planes);
    let gkr_masks =
        ZkLookupMasks::sample(rng, m_w, n_t).ok_or(ProveError::InvalidInput("lookup size"))?;
    let mut alg = Vec::with_capacity(layout.m_alg_rings * (D / 4));
    alg.extend_from_slice(&sc1_mask.to_scalars());
    alg.extend_from_slice(&norm_opening0.to_scalars());
    alg.push(delta_link);
    alg.extend_from_slice(&sc2_mask.to_scalars());
    alg.extend_from_slice(&nu_mask.to_scalars());
    if alg.len() != lookup_base || gkr_masks.scalars().len() != layout.lookup_scalars {
        return Err(ProveError::InvalidInput("algebraic mask layout mismatch"));
    }
    alg.extend_from_slice(gkr_masks.scalars());
    debug_assert_eq!(alg.len(), layout.k_alg);
    while alg.len() < layout.m_alg_rings * (D / 4) {
        alg.push(sample_fq4_from_rng(rng));
    }
    let alg_rings = pack_fq4_scalars(&alg);
    let mut m_alg_hat = Vec::with_capacity(layout.m_alg_hat_len);
    for e in &alg_rings {
        m_alg_hat.extend_from_slice(&decomp::dig_balanced(
            e,
            compress::BYTE_LOG_BASE,
            compress::BYTE_DIGITS,
        ));
    }
    for chunk in wit.mult.chunks(D) {
        let mut e = Rq::zero();
        for (k, &m) in chunk.iter().enumerate() {
            e.0[k] = F::from_u64(m);
        }
        m_alg_hat.extend_from_slice(&decomp::dig_balanced(
            &e,
            compress::BYTE_LOG_BASE,
            MULT_DIGITS,
        ));
    }
    if m_alg_hat.len() != layout.m_alg_hat_len {
        return Err(ProveError::InvalidInput(
            "algebraic commitment length mismatch",
        ));
    }
    let mut r_alg = zk::sample_crt_blinding_i16(rng, zc.blind_bits_alg, layout.m_alg_blind);
    let mut u_alg = commit_i16_256_ntt_par(&zc.seed_dalg_256, zc.kappa_alg, &m_alg_hat, threads);
    let u_alg_blind = commit_i16_256_ntt_par(&zc.seed_dalg_blind_256, zc.kappa_alg, &r_alg, threads);
    for (dst, b) in u_alg.iter_mut().zip(u_alg_blind.iter()) {
        *dst = dst.add(b);
    }
    tm.alg_commit_s = t0.elapsed().as_secs_f64();
    prof("alg_commit", &mut tp);

    // DCT block: the input bytes (the committed image, or a test override), the remainder
    // planes and the DCT masks.
    let mut dct_prover = match (&dct_ctx, pre_dct) {
        (Some((inp, dc, dl, dop, _)), pre_dct) => {
            let bytes: &[u8] = match &wit.dct_input {
                Some(v) => v.as_slice(),
                None => &compress::packed_as_flat_bytes(&f_w1)[..m_w],
            };
            let t0 = Instant::now();
            let p = match (pre_dct, wit.dct_input.is_none()) {
                (Some((coeffs, rem_packed)), true) => DctBlockProver::commit_encoded(
                    dc,
                    dl,
                    dop,
                    inp.out,
                    inp.out_blind_seed,
                    coeffs,
                    rem_packed,
                    rng,
                    threads,
                )?,
                _ => DctBlockProver::commit(
                    dc,
                    dl,
                    dop,
                    inp.out,
                    inp.out_blind_seed,
                    bytes,
                    rng,
                    threads,
                )?,
            };
            tm.dct_commit_s = t0.elapsed().as_secs_f64();
            prof("dct_commit", &mut tp);
            Some(p)
        }
        _ => None,
    };
    // Drop `f_w1` across the lookup peak; every byte is preserved in the upper 8 bits of `keys`
    // and unpacked back into `f_w1` right after GKR frees its layer buffers.
    drop(f_w1);

    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-rem", &u_rem);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-w1", &u_w1);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-alg", &u_alg);
    if let Some(p) = &dct_prover {
        p.absorb_commitments(&mut tr);
    }

    if let Some(c) = clock.as_deref_mut() { c.lap("commit"); }
    // Lookup: (t_y + u w_1[y]) in {t + u T[t]}.
    let t0 = Instant::now();
    crate::pool::release_free_heap();
    prof("pre_gkr", &mut tp);
    let table = table_fq4(&op);
    let (lookup, claims) = gkr_logup::prove_zk_lookup_packed(
        &table,
        &gkr_logup::PackedLookupWitness {
            keys: &keys,
            key_overrides: &wit.key_overrides,
            multiplicities: &wit.mult,
        },
        &gkr_masks,
        &mut tr,
        threads,
    )
    .ok_or(ProveError::InvalidInput("lookup witness shape"))?;
    let f_w1 = pack_image_bytes_from_keys(&keys, pw1.m * pw1.r, threads);
    drop(keys);
    let lambda = tr.challenge_fq4(LOOKUP_BATCH_LABEL);
    let (sc1_offset, lookup_inputs) = split_lookup_claims(&claims, divisor, n_t, lambda)
        .ok_or(ProveError::InvalidInput("lookup claim shape"))?;
    let gkr_s = gkr_masks.scalars();
    let link_pad = lookup_inputs
        .sc1_link
        .iter()
        .fold(Fq4::ZERO, |acc, &(i, c)| acc.add(c.mul(gkr_s[i])));
    let mut rho_w = claims.image_point.clone();
    rho_w.resize(ell_w, Fq4::ZERO);
    tm.gkr_s = t0.elapsed().as_secs_f64();
    prof("end_gkr", &mut tp);
    let _ = sc1_offset;

    if let Some(c) = clock.as_deref_mut() { c.lap("gkr"); }
    // Partial evaluations of u_{w_1} at the image point, and w_1~(z).
    let (bout_w1, mut w_evals_w1) =
        e2e::stage1_bridge_w_evals_par(&rho_w, &f_w1, pw1.m, pw1.r, threads);
    if !wit.w1_shift.is_empty() {
        shift_partial_evaluations(&rho_w, &pw1, &wit.w1_shift, &mut w_evals_w1, threads);
    }
    let w1_eval = combine_outer_w_evals(&bout_w1, &w_evals_w1).ct();
    prof("w1_eval", &mut tp);

    let t0 = Instant::now();
    let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
    let gamma = tr.challenge_fq4(b"gamma_sc2");
    let beta_bit = tr.challenge_fq4(b"beta_bit");
    let packed = crate::rangeproof::planes_from_col_masks(
        &col_masks,
        pr.m,
        profile.edit.r_plane,
        n_planes,
        plane_words,
        threads,
    );
    let sc2_out = prove_masked_fused_range_cubic_packed_ext(
        &packed, m_w, ell_w, &weights, &rho_w, &tau_w, gamma, beta_bit, &sc2_mask, delta_link,
        &mut tr, threads,
    );
    drop(packed);
    let (a_c, b_c) =
        nu_bits_quadratic_coeffs(&weights, &rho_w, &tau_w, &sc2_out.sigma, gamma, beta_bit);
    let (nu_schnorr, chi, eta_fold) =
        prove_nu_bits_schnorr(&a_c, &b_c, &sc2_out.nu_bits, &nu_mask, &mut tr);
    let chi_sq = chi.square();
    let mut quad_sum = Fq4::ZERO;
    for l in 0..l_planes {
        let z = nu_schnorr.z_nu[l];
        quad_sum = quad_sum
            .add(a_c[l].mul(z.square()))
            .add(chi.mul(b_c[l]).mul(z));
    }
    let quad_rhs = quad_sum
        .sub(nu_schnorr.c0)
        .sub(chi.mul(nu_schnorr.c1))
        .sub(chi_sq.mul(sc2_out.e_final));
    let bind_rhs = combine_folded_nu_evals(&nu_schnorr.z_nu, eta_fold);
    let nu_claim = NuBitsSchnorrLinearClaim4 {
        chi,
        chi_sq,
        quad_rhs,
        eta_fold,
        bind_rhs,
    };
    tm.sc2_s = t0.elapsed().as_secs_f64();
    prof("end_sc2", &mut tp);

    let t0 = Instant::now();
    crate::pool::release_free_heap();
    prof("pre_q", &mut tp);
    let scq_geom = crate::scq::ScqGeom::new(&op, ell_v, ell_w);
    let mut sc1_src = DevelopSc1::new(&op, &f, &rho_w, ell_v, threads);
    if let Some(g) = &scq_geom {
        sc1_src = sc1_src.with_snapshot(g.a);
    }
    tm.q_table_s = t0.elapsed().as_secs_f64();
    prof("end_q_table", &mut tp);
    let t0 = Instant::now();
    let w1_coeff = w1_link_coeff(divisor);
    let sc1_link = delta_link.add(link_pad).add(w1_coeff.mul(w1_eval));
    let sc1_out = prove_masked_sc1_source(ell_v, &mut sc1_src, &sc1_mask, sc1_link, &mut tr);
    let snap = sc1_src.take_snapshot();
    drop(sc1_src);
    tm.sc1_s = t0.elapsed().as_secs_f64();
    prof("end_sc1", &mut tp);

    // Delegated evaluation of q~(sigma) (public sum-checks; see `scq`).
    let t0 = Instant::now();
    let scq = scq_geom.map(|g| crate::scq::prove(&op, &g, &rho_w, &sc1_out.sigma, &snap, &mut tr, threads));
    drop(snap);
    debug_assert!(scq.as_ref().is_none_or(|p| p.q_val == sc1_out.q_t_eval));
    tm.scq_s = t0.elapsed().as_secs_f64();
    prof("end_scq", &mut tp);
    tm.peak_table_bytes = sc2_out.peak_table_bytes.max(sc1_out.peak_table_bytes);

    // DCT sum-checks: SC2_out, SC2_rem, and SC1 over the input bytes of the DCT.
    let dct_bytes: Option<&[u8]> = dct_ctx.as_ref().map(|_| match &wit.dct_input {
        Some(v) => v.as_slice(),
        None => &compress::packed_as_flat_bytes(&f_w1)[..m_w],
    });
    let t0 = Instant::now();
    let dct_sc = match (&mut dct_prover, dct_bytes) {
        (Some(p), Some(bytes)) => Some(p.prove_sumchecks(&mut tr, bytes, threads)),
        _ => None,
    };
    tm.dct_sumcheck_s = t0.elapsed().as_secs_f64();
    prof("end_dct_sumchecks", &mut tp);

    if let Some(c) = clock.as_deref_mut() { c.lap("sumcheck"); }
    let t0 = Instant::now();
    let (_, w_evals_v) = e2e::stage1_bridge_w_evals_par(&sc1_out.sigma, &f, pv.m, pv.r, threads);
    let w_hat_v =
        e2e::decompose_w_evals_balanced_par(&w_evals_v, threads).ok_or(ProveError::RootCompleteness)?;
    let mut r_vw = zk::sample_crt_blinding_i16(rng, zc.blind_bits_vw, layout.m_vw_blind);
    let w_evals_rem = rem_w_evals(profile, &sc2_out.sigma, eta_fold, &col_masks, threads);
    let w_hat_rem = e2e::decompose_w_evals_balanced_par(&w_evals_rem, threads)
        .ok_or(ProveError::RootCompleteness)?;
    let mut r_vrem = zk::sample_crt_blinding_i16(rng, zrc.blind_bits_vrem, rl.m_vrem_blind);
    let w_hat_w1 =
        e2e::decompose_w_evals_balanced_par(&w_evals_w1, threads).ok_or(ProveError::RootCompleteness)?;
    let mut r_vw1 = zk::sample_crt_blinding_i16(rng, bc.blind_bits_v, bl.m_v_blind);
    // Prepare optional DCT Stage-1 openings first so all 3 (or 6) partial-evaluation
    // commitments run in one balanced parallel NTT MAC pass while keeping RNG draws identical.
    let dct_prep = match (&dct_prover, &dct_sc, dct_bytes) {
        (Some(p), Some(sc), Some(bytes)) => {
            let w_evals = if wit.dct_input.is_some() {
                let f = pack_image_bytes(bytes, pw1.m * pw1.r, threads);
                e2e::stage1_bridge_w_evals_par(&sc.sc1.sigma, &f, pw1.m, pw1.r, threads).1
            } else {
                e2e::stage1_bridge_w_evals_par(&sc.sc1.sigma, &f_w1, pw1.m, pw1.r, threads).1
            };
            Some(p.stage1_prepare(sc, &bc, &w_evals, rng, threads)?)
        }
        _ => None,
    };
    let mut jobs = Vec::with_capacity(6);
    jobs.push(e2e::BlindedNttCommitJob {
        seed: &zc.seed_dw_256,
        seed_blind: &zc.seed_dw_blind_256,
        rows: cfg.kappa_dw,
        w_hat: &w_hat_v,
        r_blind: &r_vw,
    });
    jobs.push(e2e::BlindedNttCommitJob {
        seed: &zrc.seed_drem_256,
        seed_blind: &zrc.seed_drem_blind_256,
        rows: rc.kappa_drem,
        w_hat: &w_hat_rem,
        r_blind: &r_vrem,
    });
    jobs.push(e2e::BlindedNttCommitJob {
        seed: &bc.seed_d_256,
        seed_blind: &bc.seed_d_blind_256,
        rows: bc.kappa_d,
        w_hat: &w_hat_w1,
        r_blind: &r_vw1,
    });
    if let (Some(prep), Some((_, dc, ..))) = (&dct_prep, &dct_ctx) {
        jobs.push(e2e::BlindedNttCommitJob {
            seed: &bc.seed_d_256,
            seed_blind: &bc.seed_d_blind_256,
            rows: bc.kappa_d,
            w_hat: &prep.w_hat_w1,
            r_blind: &prep.r_vw1,
        });
        jobs.push(e2e::BlindedNttCommitJob {
            seed: &dc.seed_dout_256,
            seed_blind: &dc.seed_dout_blind_256,
            rows: dc.kappa_dout,
            w_hat: &prep.w_hat_out,
            r_blind: &prep.r_vout,
        });
        jobs.push(e2e::BlindedNttCommitJob {
            seed: &dc.seed_drem_256,
            seed_blind: &dc.seed_drem_blind_256,
            rows: dc.kappa_drem,
            w_hat: &prep.w_hat_rem,
            r_blind: &prep.r_vrem,
        });
    }
    let mut vs = e2e::commit_blinded_ntt_256_batch_par(&jobs, threads).into_iter();
    let v_w = vs.next().unwrap();
    let v_rem = vs.next().unwrap();
    let v_w1 = vs.next().unwrap();
    let mut dct_st = dct_prep.map(|prep| {
        let dv_w1 = vs.next().unwrap();
        let dv_out = vs.next().unwrap();
        let dv_rem = vs.next().unwrap();
        DctBlockProver::stage1_finish(prep, dv_w1, dv_out, dv_rem)
    });

    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w", &v_w);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-rem", &v_rem);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w1", &v_w1);
    if let Some(st) = &dct_st {
        crate::hop1_dct::absorb_stage1(&mut tr, &st.v_w1, &st.v_out, &st.v_rem);
    }
    let c_v = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_v", pv.r);
    let c_rem = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_rem", pr.r);
    let c_w1 = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_w1", pw1.r);
    if let (Some(st), Some((_, dc, ..))) = (dct_st.as_mut(), &dct_ctx) {
        let (c_out, c_remd) = crate::hop1_dct::squeeze_stage1(&mut tr, dc);
        st.c_out = c_out;
        st.c_rem = c_remd;
    }
    let z_v = fold_stage1_z_par(&f, pv.m, pv.r, &c_v, threads);
    drop(f);
    let z_rem =
        e2e::fold_stage1_bits_col_masks_par(&col_masks, pr.m, pr.r, &c_rem, false, true, threads);
    drop(col_masks);
    let mut z_w1 = fold_stage1_z_par(&f_w1, pw1.m, pw1.r, &c_w1, threads);
    if !wit.w1_shift.is_empty() {
        shift_response(&pw1, &wit.w1_shift, &c_w1, &mut z_w1);
    }
    drop(f_w1);
    if let (Some(p), Some(st)) = (&dct_prover, dct_st.as_mut()) {
        p.fold_stage1_responses(st, threads);
    }
    tm.stage1_s = t0.elapsed().as_secs_f64();
    prof("stage1", &mut tp);

    let t0 = Instant::now();
    let total_vars = match &dct_ctx {
        Some((_, _, dl, ..)) => dl.end,
        None => layout.num_vars,
    };
    let mut y0_buf = e2e::ParWitnessBuf::with_len(total_vars);
    y0_buf
        .write_centered_u8_digits(&t_v, threads)
        .ok_or(ProveError::RootCompleteness)?;
    y0_buf.write_slice(&w_hat_v, threads);
    y0_buf
        .write_split_z(&z_v, cfg.split_base_v, threads)
        .ok_or(ProveError::RootCompleteness)?;
    drop(z_v);
    y0_buf.write_slice(&r_cam, threads);
    y0_buf.write_slice(&r_vw, threads);
    y0_buf
        .write_centered_u8_digits(&t_rem, threads)
        .ok_or(ProveError::RootCompleteness)?;
    y0_buf.write_slice(&w_hat_rem, threads);
    y0_buf
        .write_split_z(&z_rem, rc.split_base, threads)
        .ok_or(ProveError::RootCompleteness)?;
    drop(z_rem);
    y0_buf.write_slice(&r_brem, threads);
    y0_buf.write_slice(&r_vrem, threads);
    if y0_buf.len() != bl.t_off {
        return Err(ProveError::InvalidInput("root witness layout mismatch"));
    }
    y0_buf
        .write_centered_u8_digits(&t_w1, threads)
        .ok_or(ProveError::RootCompleteness)?;
    y0_buf.write_slice(&w_hat_w1, threads);
    y0_buf
        .write_split_z(&z_w1, bc.split_base, threads)
        .ok_or(ProveError::RootCompleteness)?;
    drop(z_w1);
    y0_buf.write_slice(&r_bw1, threads);
    y0_buf.write_slice(&r_vw1, threads);
    y0_buf.write_slice(&m_alg_hat, threads);
    y0_buf.write_slice(&r_alg, threads);
    zk::zeroize_i16_polys(&mut r_cam);
    zk::zeroize_i16_polys(&mut r_vw);
    zk::zeroize_i16_polys(&mut r_vrem);
    zk::zeroize_i16_polys(&mut r_bw1);
    zk::zeroize_i16_polys(&mut r_vw1);
    zk::zeroize_i16_polys(&mut r_alg);
    if y0_buf.len() != layout.x_slack_off {
        return Err(ProveError::InvalidInput("root witness layout mismatch"));
    }
    let dev_slack_idx = y0_buf.reserve_zero_slots(1);
    let dct_slack_idx = match (&dct_prover, dct_st.as_mut()) {
        (Some(p), Some(st)) => Some(p.write_witness_body(st, &mut y0_buf, threads)?),
        _ => None,
    };
    let mut y0 = y0_buf.finish();
    match (&dct_prover, dct_slack_idx) {
        (Some(p), Some(dsi)) => {
            p.fill_segment_slacks(&mut y0, layout.camera_end(), dev_slack_idx, dsi, threads)?;
        }
        _ => {
            y0[dev_slack_idx] =
                e2e::build_norm_slack_ring_i16_par(&y0[..dev_slack_idx], cfg.beta_0, threads)
                    .ok_or(ProveError::RootCompleteness)?;
        }
    }
    prof("y0_built", &mut tp);

    let rem_inputs = ZkRemRelationInputs {
        params_rem: pr,
        r_plane: profile.edit.r_plane,
        l_planes,
        u_rem: &u_rem,
        v_rem: &v_rem,
        sigma_rem: &sc2_out.sigma,
        rho_sc2: sc2_out.rho,
        nu_claim: &nu_claim,
        c_rem: &c_rem,
    };
    let w1_inputs = ZkByteRelationInputs {
        u: &u_w1,
        v: &v_w1,
        point: &rho_w,
        c: &c_w1,
        sc1_coeff: sc1_w1_coeff(w1_coeff, ell_v),
    };
    let dct_proof = match (&dct_prover, &dct_sc, &dct_st) {
        (Some(p), Some(sc), Some(st)) => Some(p.proof(sc, st)),
        _ => None,
    };
    // The opening material is in the root witness now.
    drop(dct_prover);
    drop((t_v, t_rem, t_w1));
    let (rel0, norm0) = match (&dct_ctx, &dct_sc, &dct_st, &dct_proof) {
        (Some((inp, ..)), Some(sc), Some(st), Some(block)) => {
            let claims = sc.claims();
            let dct_inputs = claims.inputs(&inp.out.u, block, &st.c_out, &st.c_rem);
            crate::compress::compile_root_relation_hop1_zk_with_threads(
                &profile.camera.profile,
                cfg,
                u_0,
                &u_alg,
                &v_w,
                &sc1_out.sigma,
                sc1_out.q_t_eval,
                sc1_out.rho,
                sc1_out.e_final,
                &c_v,
                &rem_inputs,
                &lookup_inputs,
                &w1_inputs,
                &dct_inputs,
                threads,
            )
        }
        _ => compile_root_relation_lookup_zk_with_threads(
            &profile.camera.profile,
            cfg,
            u_0,
            &u_alg,
            &v_w,
            &sc1_out.sigma,
            sc1_out.q_t_eval,
            sc1_out.rho,
            sc1_out.e_final,
            &c_v,
            &rem_inputs,
            &lookup_inputs,
            Some(&w1_inputs),
            threads,
        ),
    };
    tm.root_s = t0.elapsed().as_secs_f64();
    prof("end_root", &mut tp);
    #[cfg(test)]
    if honest && rel0.num_vars <= 1 << 16 {
        assert!(rel0.check_witness(&y0), "honest root witness must satisfy the root relation");
    }

    if let Some(c) = clock.as_deref_mut() { c.lap("root"); }
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let stage2 = match &dct_ctx {
        None => try_prove_folds_zk_derived_with_threads(
            &profile.edit.schedule,
            &rel0,
            y0,
            &norm0,
            norm_opening0,
            &mut tr,
            rng,
            PreAbsorbedRelation::new(stmt_digest, 1),
            threads,
        ),
        Some((.., segs)) => {
            // Level 0 checks the segment bounds instead of one bound.
            let apply = |r: &crate::rel::LinearRelation, y: &[[i16; D]], _: &mut Transcript| {
                Some((r.clone(), y.to_vec(), segs.clone()))
            };
            let merge = crate::fold::ZkProverMerge { after_level: 0, apply: &apply };
            crate::fold::try_prove_folds_zk_derived_with_merge(
                &profile.edit.schedule,
                &rel0,
                y0,
                &norm0,
                norm_opening0,
                &mut tr,
                rng,
                PreAbsorbedRelation::new(stmt_digest, 1),
                threads,
                &merge,
            )
        }
    };
    let mut stage2 = stage2.map_err(|e| match e {
        FoldProveError::FoldLevel { level } => ProveError::FoldCompleteness { level },
        FoldProveError::Terminal => ProveError::TerminalCompleteness,
    })?;
    if let Some(c) = clock.as_deref_mut() { c.lap("fold"); }
    if let Some(c) = clock {
        if let Some((_, secs)) = c.rows.last_mut() {
            let terminal = stage2.terminal_s.min(*secs);
            *secs -= terminal;
            c.rows.push(("terminal", terminal));
        }
    }
    stage2.final_y.zeroize();
    tm.folds_s = stage2.per_level_s.iter().sum();
    tm.terminal_s = stage2.terminal_s;
    prof("end_folds", &mut tp);
    if std::env::var_os("ZKD_HOP1_PROFILE").is_some_and(|v| v == "1") {
        let lv: Vec<String> = stage2.per_level_s.iter().map(|t| format!("{t:.4}")).collect();
        eprintln!("hop1_prof fold_levels={}", lv.join(","));
        if let Some(t0) = stage2.fold_steps.first() {
            eprintln!("hop1_prof fold0_breakdown {t0:?}");
        }
        eprintln!(
            "hop1_prof jl_tries={:?} terminal_rej1_tries={:?} terminal_breakdown {:?}",
            stage2.jl_tries, stage2.terminal_rej1_tries, stage2.terminal_timings
        );
    }

    let header = ZkEditRootHeader {
        u_alg,
        sc1: sc1_out.proof,
        v_w,
        rem: Some(ZkRemRootHeader {
            u_rem,
            sc2: sc2_out.proof,
            nu_schnorr,
            v_rem,
        }),
    };
    let body = CompressedEditProof::from_zk(ZkCompressedEditProof {
        header,
        folds: stage2.proofs,
        terminal: stage2.terminal_proof,
    });
    tm.total_s = total_t0.elapsed().as_secs_f64();
    Ok((
        DevelopProof {
            lookup,
            w1: DevelopImageCommitments { u_w1, v_w1 },
            body,
            dct: dct_proof,
            scq,
        },
        tm,
    ))
}

/// Coefficient of `w_1~(z)` in the `SC1` constant-term rows: the hidden link is spread evenly
/// over the `2^ell_v` summands, so its share at the final point is `2^{-ell_v}` of it.
fn sc1_w1_coeff(w1_coeff: Fq4, ell_v: usize) -> Fq4 {
    w1_coeff.mul_f(F(crate::field::P.div_ceil(2)).pow(ell_v as u64))
}

/// Monomial `s X^k` of a shifted image entry `y = 64 j + k`.
fn shift_monomial(y: usize, s: i64) -> (usize, Rq) {
    let mut e = Rq::zero();
    e.0[y % D] = crate::rel::i64_to_f(s);
    (y / D, e)
}

/// Add `A_{w_1} (s X^k)` (evaluation-domain sampled `A_{w_1}`) to the inner commitment of the chunk holding every shifted entry.
fn shift_inner_commitments(p: &greyhound::Params, shift: &[(usize, i64)], t: &mut [Vec<Rq>]) {
    let key = MatrixDomain::Ntt.key_from_seed(p.seed_a);
    for &(y, s) in shift {
        let (ring, e) = shift_monomial(y, s);
        let (chunk, col) = (ring / p.m, ring % p.m);
        for (a, ta) in t[chunk].iter_mut().enumerate() {
            *ta = ta.add(&MatrixDomain::Ntt.expand_rq(&key, a, col).mul(&e));
        }
    }
}

/// Add the shifted entries' share to the Stage-1 partial evaluations at `point`.
fn shift_partial_evaluations(
    point: &[Fq4],
    p: &greyhound::Params,
    shift: &[(usize, i64)],
    w: &mut [Vec<Rq>; 4],
    threads: usize,
) {
    let (_, bins) = e2e::build_ring_eval_vectors_fq4_par(point, p.m, p.r, threads);
    for &(y, s) in shift {
        let (ring, e) = shift_monomial(y, s);
        let (chunk, col) = (ring / p.m, ring % p.m);
        for c in 0..4 {
            w[c][chunk] = w[c][chunk].add(&bins[c][col].mul(&e));
        }
    }
}

/// Add `c_i (s X^k)` to the Stage-1 response for every shifted entry.
fn shift_response(p: &greyhound::Params, shift: &[(usize, i64)], c: &[crate::challenge::Challenge], z: &mut [[i64; D]]) {
    for &(y, s) in shift {
        let ring = y / D;
        let (chunk, col) = (ring / p.m, ring % p.m);
        let mut e = [0i16; D];
        e[y % D] = i16::try_from(s).expect("shift fits in i16");
        c[chunk].mac_signed_i16_into(&e, &mut z[col]);
    }
}

fn rem_w_evals(
    profile: &DevelopProfile,
    sigma_rem: &[Fq4],
    eta_fold: Fq4,
    col_masks: &[u64],
    threads: usize,
) -> [Vec<Rq>; 4] {
    let pr = profile.edit.params_rem.as_ref().unwrap();
    if e2e::bridge_direct_enabled() {
        e2e::compute_four_chunk_inner_products_col_masks_direct_par(
            sigma_rem, col_masks, pr.m, pr.r, threads,
        )
    } else {
        let (_, bins) = crate::rangeproof::build_compact_planes_eval_vectors_fq4_par(
            sigma_rem,
            eta_fold,
            pr.m,
            profile.edit.r_plane,
            profile.edit.l_planes,
            threads,
        );
        e2e::compute_four_chunk_inner_products_col_masks_par(col_masks, pr.m, pr.r, &bins, threads)
    }
}

/// Verify a development proof.
pub fn verify_develop(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    desc: &DevDescriptor,
    proof: &DevelopProof,
    threads: usize,
) -> (bool, DevelopVerifyTimings) {
    verify_develop_with_cache(profile, binding, u_0, desc, proof, threads, None)
}

/// [`verify_develop`] reading public matrices from `cache` where present (the same entries as
/// streamed expansion).
pub fn verify_develop_with_cache(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    desc: &DevDescriptor,
    proof: &DevelopProof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> (bool, DevelopVerifyTimings) {
    let total_t0 = Instant::now();
    let mut tm = DevelopVerifyTimings::default();
    let ok = verify_inner(profile, binding, u_0, desc, None, proof, threads.max(1), cache, &mut tm).is_some();
    tm.total_s = total_t0.elapsed().as_secs_f64();
    (ok, tm)
}

/// Verify a Hop 1 proof: development of the frame committed in `u_0` under `desc` and the
/// uplink DCT under `dct` into the coefficient commitment `u_1`.
#[allow(clippy::too_many_arguments)]
pub fn verify_hop1(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    desc: &DevDescriptor,
    dct: &DctDesc,
    u_1: &[Rq],
    proof: &DevelopProof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> (bool, DevelopVerifyTimings) {
    let total_t0 = Instant::now();
    let mut tm = DevelopVerifyTimings::default();
    let ok = verify_inner(profile, binding, u_0, desc, Some((dct, u_1)), proof, threads.max(1), cache, &mut tm)
        .is_some();
    tm.total_s = total_t0.elapsed().as_secs_f64();
    (ok, tm)
}

#[allow(clippy::too_many_arguments)]
fn verify_inner(
    profile: &DevelopProfile,
    binding: &[u8; 64],
    u_0: &[Rq],
    desc: &DevDescriptor,
    dct: Option<(&DctDesc, &[Rq])>,
    proof: &DevelopProof,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
    tm: &mut DevelopVerifyTimings,
) -> Option<()> {
    let t0 = Instant::now();
    let sp = vtime::span("op");
    let op = profile.operator(desc).ok()?;
    sp.stop();
    tm.compile_s = t0.elapsed().as_secs_f64();
    let (ell_v, ell_w) = profile.geometry()?;
    let pv = &profile.camera.profile.params;
    if u_0.len() != pv.kappa2 || !u_0.iter().all(is_canonical_rq) {
        return None;
    }
    let cfg = &profile.edit.root_cfg;
    let pr = profile.edit.params_rem.as_ref()?;
    let rc = cfg.rem?;
    let zc = cfg.zk_cfg.as_ref()?;
    let layout = ZkEditRootLayout::from_config(
        pv,
        Some(pr),
        profile.edit.r_plane,
        profile.edit.l_planes,
        cfg,
    )?;
    let rl = layout.rem?;
    layout.lookup_scalar_base()?;
    let bc = profile.w1_config()?;
    layout.w1?;
    let zkp = proof.body.zk.as_ref()?;
    let hdr = &zkp.header;
    let rem_hdr = hdr.rem.as_ref()?;
    let w1_hdr = &proof.w1;
    let n_t = op.table_size();
    // Padded image leaves (`y >= M`): the lookup verifier fixes their numerator to 0 and reads
    // their denominator as `1 - x_y - u w_y` from the committed vectors (`gkr_logup` leaf
    // claims). `SC2` proves Booleanity of the remainder planes on the whole hypercube, so a padded
    // slot has `rem_y in [0, D)`, no linear part and no offset, hence `x_y = -rem_y / D` and the
    // base-field coordinate `1 + rem_y / D` of the denominator is nonzero (`q > 2 D`), whatever
    // the byte `w_y` is. A padded leaf therefore contributes `0 / g` with `g != 0` and cannot
    // zero the image root.
    if n_t < 2 {
        return None;
    }
    let weights = plane_weights(op.shift());
    let l_planes = weights.len();
    if layout.ell_v != ell_v
        || rl.ell_w != ell_w
        || zkp.folds.len() != profile.edit.schedule.levels.len()
        || hdr.u_alg.len() != zc.kappa_alg
        || hdr.v_w.len() != cfg.kappa_dw
        || rem_hdr.u_rem.len() != pr.kappa2
        || rem_hdr.v_rem.len() != rc.kappa_drem
        || rem_hdr.nu_schnorr.z_nu.len() != l_planes
        || w1_hdr.u_w1.len() != bc.params.kappa2
        || w1_hdr.v_w1.len() != bc.kappa_d
        || !hdr
            .u_alg
            .iter()
            .chain(&hdr.v_w)
            .chain(&rem_hdr.u_rem)
            .chain(&rem_hdr.v_rem)
            .chain(&w1_hdr.u_w1)
            .chain(&w1_hdr.v_w1)
            .all(is_canonical_rq)
    {
        return None;
    }
    // Uplink DCT block (Hop 1 proofs): present exactly when the profile has it.
    let dct_ctx = match (dct, zc.dct.as_ref(), layout.dct.as_ref(), proof.dct.as_ref()) {
        (None, None, None, None) => None,
        (Some((dd, u_1)), Some(dc), Some(_), Some(dp)) => {
            let dop = profile.dct_operator(dd)?;
            if (op.out_w, op.out_h) != (dop.desc.width, dop.desc.height)
                || u_1.len() != dc.out.kappa2
                || !u_1.iter().all(is_canonical_rq)
                || !crate::hop1_dct::check_shape(dc, bc, dp)
            {
                return None;
            }
            Some((dc, dop, u_1, dp, layout.norm_segments(zc)?))
        }
        _ => return None,
    };
    let mut tr = init_transcript(
        profile,
        binding,
        u_0,
        &op,
        ell_v,
        ell_w,
        dct_ctx.as_ref().map(|(dc, dop, u_1, ..)| (*dc, dop, *u_1)),
    );
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-rem", &rem_hdr.u_rem);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-w1", &w1_hdr.u_w1);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-u-alg", &hdr.u_alg);
    if let Some((.., dp, _)) = &dct_ctx {
        absorb_rq_slice_labeled(&mut tr, b"zk-hop1-dct-u-rem", &dp.u_rem);
        absorb_rq_slice_labeled(&mut tr, b"zk-hop1-dct-u-alg", &dp.u_alg);
    }

    let t0 = Instant::now();
    let sp = vtime::span("table");
    let table = table_fq4(&op);
    sp.stop();
    let sp = vtime::span("gkr");
    let claims = gkr_logup::verify_zk_lookup_with_eta(
        &table,
        op.output_len(),
        &proof.lookup,
        &mut tr,
        Some(gkr_logup::PACKED_ETA),
    )?;
    let lambda = tr.challenge_fq4(LOOKUP_BATCH_LABEL);
    let (sc1_offset, lookup_inputs) = split_lookup_claims(&claims, op.divisor(), n_t, lambda)?;
    let mut rho_w = claims.image_point.clone();
    rho_w.resize(ell_w, Fq4::ZERO);
    sp.stop();
    tm.gkr_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("sc2");
    let tau_w = tr.challenge_vec_fq4(b"tau_w", ell_w);
    let gamma = tr.challenge_fq4(b"gamma_sc2");
    let beta_bit = tr.challenge_fq4(b"beta_bit");
    let sc2_claim = verify_masked_fused_range_cubic_ext(&rem_hdr.sc2, ell_w, l_planes, &mut tr)?;
    let (a_c, b_c) =
        nu_bits_quadratic_coeffs(&weights, &rho_w, &tau_w, &sc2_claim.sigma, gamma, beta_bit);
    let nu_claim =
        verify_nu_bits_schnorr(&rem_hdr.nu_schnorr, &a_c, &b_c, sc2_claim.e_final, &mut tr)?;
    sp.stop();
    tm.sc2_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("eval_offset");
    let s_eval = op.eval_offset(&rho_w, threads);
    sp.stop();
    let required = sc1_offset.add(sc2_claim.s_rem_hat).sub(s_eval);
    let sp = vtime::span("sc1");
    let sc1_claim = verify_masked_sc1_ext(&hdr.sc1, ell_v, required, &mut tr)?;
    sp.stop();
    tm.sc1_s = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let sp = vtime::span("eval_q");
    let q_val = match (crate::scq::ScqGeom::new(&op, ell_v, ell_w), &proof.scq) {
        (Some(g), Some(p)) => crate::scq::verify(&op, &g, &rho_w, &sc1_claim.sigma, p, &mut tr)?,
        (None, None) => op.eval_q_and_offset(&rho_w, &sc1_claim.sigma, threads).0,
        _ => return None,
    };
    sp.stop();
    tm.eval_q_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("dct");
    let dct_claims = match &dct_ctx {
        Some((dc, dop, _, dp, _)) => Some(crate::hop1_dct::verify_sumchecks(&mut tr, dc, dop, dp)?),
        None => None,
    };
    sp.stop();
    tm.dct_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let sp = vtime::span("root");
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w", &hdr.v_w);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-rem", &rem_hdr.v_rem);
    absorb_rq_slice_labeled(&mut tr, b"zk-stage1-v-w1", &w1_hdr.v_w1);
    if let Some((.., dp, _)) = &dct_ctx {
        crate::hop1_dct::absorb_stage1(&mut tr, &dp.v_w1, &dp.v_out, &dp.v_rem);
    }
    let c_v = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_v", pv.r);
    let c_rem = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_rem", pr.r);
    let c_w1 = squeeze_stage1_challenges_labeled(&mut tr, b"stage1_c_w1", bc.params.r);
    let dct_c = dct_ctx.as_ref().map(|(dc, ..)| crate::hop1_dct::squeeze_stage1(&mut tr, dc));
    let rem_inputs = ZkRemRelationInputs {
        params_rem: pr,
        r_plane: profile.edit.r_plane,
        l_planes,
        u_rem: &rem_hdr.u_rem,
        v_rem: &rem_hdr.v_rem,
        sigma_rem: &sc2_claim.sigma,
        rho_sc2: sc2_claim.rho,
        nu_claim: &nu_claim,
        c_rem: &c_rem,
    };
    let w1_inputs = ZkByteRelationInputs {
        u: &w1_hdr.u_w1,
        v: &w1_hdr.v_w1,
        point: &rho_w,
        c: &c_w1,
        sc1_coeff: sc1_w1_coeff(w1_link_coeff(op.divisor()), ell_v),
    };
    let (rel0, norm0) = match (&dct_ctx, &dct_claims, &dct_c) {
        (Some((_, _, u_1, dp, _)), Some(cl), Some((c_out, c_remd))) => {
            let dct_inputs = cl.inputs(u_1, dp, c_out, c_remd);
            crate::compress::compile_root_relation_hop1_zk_with_threads(
                &profile.camera.profile,
                cfg,
                u_0,
                &hdr.u_alg,
                &hdr.v_w,
                &sc1_claim.sigma,
                q_val,
                sc1_claim.rho,
                sc1_claim.e_final,
                &c_v,
                &rem_inputs,
                &lookup_inputs,
                &w1_inputs,
                &dct_inputs,
                threads,
            )
        }
        _ => compile_root_relation_lookup_zk_with_threads(
            &profile.camera.profile,
            cfg,
            u_0,
            &hdr.u_alg,
            &hdr.v_w,
            &sc1_claim.sigma,
            q_val,
            sc1_claim.rho,
            sc1_claim.e_final,
            &c_v,
            &rem_inputs,
            &lookup_inputs,
            Some(&w1_inputs),
            threads,
        ),
    };
    sp.stop();
    tm.root_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut stmt_digest = [0u8; 32];
    tr.clone_xof().squeeze(&mut stmt_digest);
    let ok = match &dct_ctx {
        None => verify_folds_zk_derived_with_threads_and_cache(
            &profile.edit.schedule,
            &rel0,
            &norm0,
            &zkp.folds,
            &zkp.terminal,
            &mut tr,
            PreAbsorbedRelation::new(stmt_digest, 1),
            cache,
            threads,
        ),
        Some((.., segs)) => {
            let apply = |r: &crate::rel::LinearRelation, _: &mut Transcript| Some((r.clone(), segs.clone()));
            let merge = crate::fold::ZkVerifierMerge { after_level: 0, apply: &apply };
            crate::fold::verify_folds_zk_derived_with_merge(
                &profile.edit.schedule,
                &rel0,
                &norm0,
                &zkp.folds,
                &zkp.terminal,
                &mut tr,
                PreAbsorbedRelation::new(stmt_digest, 1),
                cache,
                threads,
                &merge,
            )
        }
    }
    .is_some();
    tm.folds_s = t0.elapsed().as_secs_f64();
    ok.then_some(())
}

#[cfg(test)]
#[path = "develop_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hop1_tests.rs"]
mod hop1_tests;

#[cfg(test)]
mod helper_tests {
    use super::*;

    #[test]
    fn table_outputs_and_image_packing_match_reference() {
        let table: Vec<u8> = (0..256u32).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        for &len in &[0usize, 1, 63, 64, 65, 1024, 2000] {
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (len as u64);
            let t_idx: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state % table.len() as u64) as u32
                })
                .collect();
            let exp_w1: Vec<u8> = t_idx.iter().map(|&t| table[t as usize]).collect();
            let mut exp_mult = vec![0u64; table.len()];
            for &t in &t_idx {
                exp_mult[t as usize] += 1;
            }
            let rings = len.div_ceil(D) + 2;
            let exp_packed = pack_image_bytes(&exp_w1, rings, 1);

            for th in [1usize, 4] {
                let (w1, mult) = table_outputs_and_counts(&t_idx, &table, th);
                assert_eq!(w1, exp_w1, "w1 mismatch len={len} th={th}");
                assert_eq!(mult, exp_mult, "mult mismatch len={len} th={th}");

                let keys: Vec<u32> = t_idx
                    .iter()
                    .zip(&w1)
                    .map(|(&t, &w)| t | (u32::from(w) << gkr_logup::PACKED_VALUE_SHIFT))
                    .collect();
                let from_keys = pack_image_bytes_from_keys(&keys, rings, th);
                assert_eq!(from_keys, exp_packed, "from_keys mismatch len={len} th={th}");

                let in_place = pack_image_bytes_in_place(w1, rings, th);
                assert_eq!(in_place, exp_packed, "in_place mismatch len={len} th={th}");
            }
        }
    }
}
