//! Split trusted production registry for camera profiles and edit profiles, plus the
//! authenticated capture-time camera message format.
//!
//! Capture-time signing and edit-time proving are decoupled so a single camera commitment and
//! signature supports every compatible edit family (`Crop`, `Grayscale`, `BoxBlur`, `Resize`,
//! `Redact`, `CropRedact`, `Downscale2x`):
//! 1. **Camera profile** ([`CameraProfile`]): locks the camera commitment matrices (`A_0, B_v`
//!    derived from `cam_seed`), ranks `(kappa, kappa2)`, layout capacity `(m, r)`, maximum input
//!    byte count `64 * m * r`, pixel layout ([`PixelFormat`]), and canonical 32-byte
//!    `camera_digest`. At capture time the camera commits once under `CameraProfile` and signs
//!    [`CameraSignedMsg`] containing `(camera_profile_id, camera_digest, pixel_format, width,
//!    height, channels, m_v, r_v, u_v)`.
//! 2. **Edit profile** ([`EditProfile`]): locks the edit kind, compatible `CameraProfile`
//!    (`camera.id` and `camera.camera_digest`), edit-side master seed `edit_seed` (fixing `D_w`,
//!    remainder matrices `A_rem, B_rem, D_rem`, folding matrices `A_1..A_L, B_1..B_L, D_1..D_L`,
//!    and terminal matrix `A_term`), remainder layout `(m_rem, r_plane, l_planes)`, root config,
//!    full ordered schedule (simultaneous terminal), and canonical 32-byte `edit_digest`.
//!
//! Registered camera profiles (non-ZK):
//! - [`CameraProfileId::HonestCamera30Mp`]: `kappa = 12, kappa2 = 5, m = 8192, r = 172`
//!   (up to `90,177,536` bytes, covering `6000 x 5000 x 3` RGB) — serves all 30 MP non-ZK edit
//!   profiles.
//! - [`CameraProfileId::HonestCamera12Mp`]: `kappa = 12, kappa2 = 5, m = 4096, r = 138`
//!   (up to `36,175,872` bytes, covering `4000 x 3000 x 3` RGB) — serves all 12 MP non-ZK edit
//!   profiles.
//! - [`CameraProfileId::HonestCamera3Mp`]: `kappa = 12, kappa2 = 5, m = 1024, r = 144`
//!   (up to `9,437,184` bytes, covering `2048 x 1536 x 3` RGB) — serves all 3 MP non-ZK edit
//!   profiles.
//!
//! Registered zero-knowledge camera profiles (`zk = true`, statistically hiding outer commitment
//! `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam (mod q)` at the same `(12, 5)` ranks and
//! unchanged `2,560 B` wire `u_v`, with `r_cam in A_4^{64 * 165}` expanded from a fresh 64-byte
//! OS-random seed `cam_blind_seed`):
//! - [`CameraProfileId::HonestCamera30MpZk`] (`hc_cam_30mp_zk`): `kappa = 12, kappa2 = 5, m = 8192, r = 172`.
//! - [`CameraProfileId::HonestCamera12MpZk`] (`hc_cam_12mp_zk`): `kappa = 12, kappa2 = 5, m = 4096, r = 138`.
//! - [`CameraProfileId::HonestCamera3MpZk`] (`hc_cam_3mp_zk`): `kappa = 12, kappa2 = 5, m = 1024, r = 144`.
//!
//! Profiles are not tied to one image size or edit rectangle: an edit profile fixes only the
//! capture layout `(m, r)`, the edit family, and (for remainder edits) the remainder layout, while
//! the geometry `(W, H, C)` and the edit parameters (crop or redaction rectangle, resize target)
//! are part of the public statement. Every registered profile admits any statement that fits its
//! capacity. Geometries outside the registered tiers get a *derived* camera and edit profile
//! ([`CameraProfileId::DerivedCamera`], [`ProfileId::DerivedEdit`] and their ZK variants),
//! computed deterministically from the public statement by [`crate::profile_builder`]; a derived
//! profile is trusted iff it equals that canonical derivation, so no registry entry is needed.
//!
//! In zero-knowledge mode, the camera keeps `r_cam` (and its 64-byte `cam_blind_seed`) secret from
//! verifiers and passes it privately to the editor together with the raw captured frame `v`. In
//! this provenance model, the editor is the camera owner who holds `(v, r_cam)` to generate edit
//! proofs while verifiers observe only `(CameraSignedMsg, Signature, desc, w, proof)`.

use crate::challenge::lane_honest_bounds;
use crate::codec;
use crate::compress::{
    checked_edit_root_witness_len, checked_expected_compressed_edit_size,
    validate_compressed_edit_geometry, CompressedEditProofSize, EditRootConfig, ZkCropRootLayout,
    ZkEditRootLayout, CROP_Z_SPLIT_BASE, DEFAULT_KAPPA_DREM, DEFAULT_KAPPA_DW, REM_Z_SPLIT_BASE,
};
use crate::edit::EditDesc;
use crate::fold::{Schedule, TerminalMode, MAX_FOLD_LEVELS, MAX_LEVEL_RANK};
use crate::greyhound;
use crate::mldsa;
use crate::prg::Aes128Key;
use crate::rangeproof::{default_rem_params, overlap_weights};
use crate::rel::{derive_matrix_seed, derive_matrix_seed_256, derive_matrix_seed_ntt};
use crate::ring::{Rq, D};
use crate::xof::Shake256;
use crate::zk::cam_blind_cols;

const CAMERA_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-camera-profile-digest-v2";
const EDIT_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-edit-profile-digest-v3";
const CAMERA_MSG_DOMAIN: &[u8] = b"zkdrk-cam-msg-v3";
const CAMERA_MSG_DIGEST_DOMAIN: &[u8] = b"zkdrk-cam-msg-digest-v3";

/// Domain-separation role tag used with [`crate::rel::derive_matrix_seed_256`] to derive the
/// 256-bit PRG matrix seed for the camera outer blinding matrix `B_{v,blind}` in ZK mode.
pub const CAM_BV_BLIND_ROLE: &[u8] = b"cam_Bv_blind";

/// Maximum input byte capacity for the registered 30 MP honest-camera profile
/// (`64 * 8192 * 172 = 90,177,536` bytes, covering `6000 x 5000 x 3 = 90,000,000` bytes).
pub const HC_CROP_30MP_MAX_INPUT_BYTES: usize = D * 8_192 * 172;

/// Maximum input byte capacity for the registered 12 MP honest-camera profile
/// (`64 * 4096 * 138 = 36,175,872` bytes, covering `4000 x 3000 x 3 = 36,000,000` bytes).
pub const HC_CROP_12MP_MAX_INPUT_BYTES: usize = D * 4_096 * 138;

/// Maximum input byte capacity for the registered 3 MP honest-camera profile
/// (`64 * 1024 * 144 = 9,437,184` bytes, covering `2048 x 1536 x 3 = 9,437,184` bytes).
pub const HC_CROP_3MP_MAX_INPUT_BYTES: usize = D * 1_024 * 144;

/// Canonical pixel-layout convention committed in `CameraProfile` and signed in `CameraSignedMsg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PixelFormat {
    /// Unsigned 8-bit bytes stored in row-major, channel-interleaved order (RGB for 3-channel).
    RowMajorInterleavedU8Rgb = 1,
}

impl PixelFormat {
    /// Stable human-readable label for provenance logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            PixelFormat::RowMajorInterleavedU8Rgb => "u8_row_major_interleaved_rgb",
        }
    }
}

/// Identifier for a locked capture-time camera commitment profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CameraProfileId {
    /// Registered 30 MP honest-camera commitment profile (`kappa = 12, kappa2 = 5, m = 8192, r = 172`).
    HonestCamera30Mp = 1,
    /// Registered 3 MP honest-camera commitment profile (`kappa = 12, kappa2 = 5, m = 1024, r = 144`).
    HonestCamera3Mp = 2,
    /// Registered 12 MP honest-camera commitment profile (`kappa = 12, kappa2 = 5, m = 4096, r = 138`).
    HonestCamera12Mp = 3,
    /// Registered 30 MP zero-knowledge honest-camera commitment profile (`kappa = 12, kappa2 = 5,
    /// m = 8192, r = 172`, `m_cam_blind = 165`, `zk = true`).
    HonestCamera30MpZk = 4,
    /// Registered 3 MP zero-knowledge honest-camera commitment profile (`kappa = 12, kappa2 = 5,
    /// m = 1024, r = 144`, `m_cam_blind = 165`, `zk = true`).
    HonestCamera3MpZk = 5,
    /// Registered 12 MP zero-knowledge honest-camera commitment profile (`kappa = 12, kappa2 = 5,
    /// m = 4096, r = 138`, `m_cam_blind = 165`, `zk = true`).
    HonestCamera12MpZk = 6,
    /// Camera profile derived from the capture geometry by the deterministic builder rules of
    /// [`crate::profile_builder`] (non-ZK); trusted iff it equals the canonical derivation.
    DerivedCamera = 7,
    /// Zero-knowledge camera profile derived from the capture geometry (see [`Self::DerivedCamera`]).
    DerivedCameraZk = 8,
    /// Non-production test-only camera profile identifier; never registered and unconditionally
    /// rejected by authenticated verifiers.
    InsecureTestOnly = 255,
}

/// Every registered production camera profile identifier.
pub const REGISTERED_CAMERA_PROFILE_IDS: &[CameraProfileId] = &[
    CameraProfileId::HonestCamera30Mp,
    CameraProfileId::HonestCamera12Mp,
    CameraProfileId::HonestCamera3Mp,
    CameraProfileId::HonestCamera30MpZk,
    CameraProfileId::HonestCamera12MpZk,
    CameraProfileId::HonestCamera3MpZk,
];

/// Identifier for a locked edit proof profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ProfileId {
    /// Registered 30 MP honest-camera crop edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraCrop30Mp = 1,
    /// Registered 3 MP honest-camera crop edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraCrop3Mp = 2,
    /// Registered 30 MP honest-camera grayscale edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraGrayscale30Mp = 3,
    /// Registered 30 MP honest-camera 3x3 RGB box-blur edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraBoxBlur30Mp = 4,
    /// Registered 30 MP -> 1080p honest-camera bilinear resize edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraResize1080p30Mp = 5,
    /// Registered 3 MP honest-camera grayscale edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraGrayscale3Mp = 6,
    /// Registered 3 MP honest-camera 3x3 RGB box-blur edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraBoxBlur3Mp = 7,
    /// Registered 3 MP -> 1024x768 honest-camera bilinear resize edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraResize3Mp = 8,
    /// Registered 12 MP honest-camera crop edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraCrop12Mp = 9,
    /// Registered 12 MP honest-camera grayscale edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraGrayscale12Mp = 10,
    /// Registered 12 MP honest-camera 3x3 RGB box-blur edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraBoxBlur12Mp = 11,
    /// Registered 12 MP -> 1080p honest-camera bilinear resize edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraResize1080p12Mp = 12,
    /// Registered 30 MP honest-camera redaction edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraRedact30Mp = 13,
    /// Registered 12 MP honest-camera redaction edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraRedact12Mp = 14,
    /// Registered 3 MP honest-camera redaction edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraRedact3Mp = 15,
    /// Registered 30 MP honest-camera crop-then-redact edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraCropRedact30Mp = 16,
    /// Registered 12 MP honest-camera crop-then-redact edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraCropRedact12Mp = 17,
    /// Registered 3 MP honest-camera crop-then-redact edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraCropRedact3Mp = 18,
    /// Registered 30 MP zero-knowledge honest-camera crop edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraCrop30MpZk = 19,
    /// Registered 12 MP zero-knowledge honest-camera crop edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraCrop12MpZk = 20,
    /// Registered 3 MP zero-knowledge honest-camera crop edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraCrop3MpZk = 21,
    /// Registered 30 MP zero-knowledge honest-camera grayscale edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraGrayscale30MpZk = 22,
    /// Registered 30 MP zero-knowledge honest-camera 3x3 RGB box-blur edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraBoxBlur30MpZk = 23,
    /// Registered 30 MP -> 1080p zero-knowledge honest-camera bilinear resize edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraResize1080p30MpZk = 24,
    /// Registered 12 MP zero-knowledge honest-camera grayscale edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraGrayscale12MpZk = 25,
    /// Registered 12 MP zero-knowledge honest-camera 3x3 RGB box-blur edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraBoxBlur12MpZk = 26,
    /// Registered 12 MP -> 1080p zero-knowledge honest-camera bilinear resize edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraResize1080p12MpZk = 27,
    /// Registered 3 MP zero-knowledge honest-camera grayscale edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraGrayscale3MpZk = 28,
    /// Registered 3 MP zero-knowledge honest-camera 3x3 RGB box-blur edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraBoxBlur3MpZk = 29,
    /// Registered 3 MP -> 1024x768 zero-knowledge honest-camera bilinear resize edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraResize3MpZk = 30,
    /// Registered 30 MP zero-knowledge honest-camera redaction edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraRedact30MpZk = 31,
    /// Registered 12 MP zero-knowledge honest-camera redaction edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraRedact12MpZk = 32,
    /// Registered 3 MP zero-knowledge honest-camera redaction edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraRedact3MpZk = 33,
    /// Registered 30 MP zero-knowledge honest-camera crop-then-redact edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraCropRedact30MpZk = 34,
    /// Registered 12 MP zero-knowledge honest-camera crop-then-redact edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraCropRedact12MpZk = 35,
    /// Registered 3 MP zero-knowledge honest-camera crop-then-redact edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraCropRedact3MpZk = 36,
    /// Registered 30 MP honest-camera 2x2 downscale edit profile (compatible with `HonestCamera30Mp`).
    HonestCameraDownscale2x30Mp = 37,
    /// Registered 12 MP honest-camera 2x2 downscale edit profile (compatible with `HonestCamera12Mp`).
    HonestCameraDownscale2x12Mp = 38,
    /// Registered 3 MP honest-camera 2x2 downscale edit profile (compatible with `HonestCamera3Mp`).
    HonestCameraDownscale2x3Mp = 39,
    /// Registered 30 MP zero-knowledge honest-camera 2x2 downscale edit profile (compatible with `HonestCamera30MpZk`).
    HonestCameraDownscale2x30MpZk = 40,
    /// Registered 12 MP zero-knowledge honest-camera 2x2 downscale edit profile (compatible with `HonestCamera12MpZk`).
    HonestCameraDownscale2x12MpZk = 41,
    /// Registered 3 MP zero-knowledge honest-camera 2x2 downscale edit profile (compatible with `HonestCamera3MpZk`).
    HonestCameraDownscale2x3MpZk = 42,
    /// Edit profile derived from the public statement by the deterministic builder rules of
    /// [`crate::profile_builder`] (non-ZK); trusted iff it equals the canonical derivation.
    DerivedEdit = 43,
    /// Zero-knowledge edit profile derived from the public statement (see [`Self::DerivedEdit`]).
    DerivedEditZk = 44,
    /// Non-production test-only profile identifier; never registered and unconditionally rejected
    /// by the authenticated application verifier.
    InsecureTestOnly = 255,
}

impl ProfileId {
    /// Stable lower-case profile name (the name of its constructor, e.g. `hc_crop_30mp_zk`).
    pub const fn name(self) -> &'static str {
        match self {
            ProfileId::HonestCameraCrop30Mp => "hc_crop_30mp",
            ProfileId::HonestCameraCrop3Mp => "hc_crop_3mp",
            ProfileId::HonestCameraGrayscale30Mp => "hc_grayscale_30mp",
            ProfileId::HonestCameraBoxBlur30Mp => "hc_boxblur_30mp",
            ProfileId::HonestCameraResize1080p30Mp => "hc_resize_1080p_30mp",
            ProfileId::HonestCameraGrayscale3Mp => "hc_grayscale_3mp",
            ProfileId::HonestCameraBoxBlur3Mp => "hc_boxblur_3mp",
            ProfileId::HonestCameraResize3Mp => "hc_resize_3mp",
            ProfileId::HonestCameraCrop12Mp => "hc_crop_12mp",
            ProfileId::HonestCameraGrayscale12Mp => "hc_grayscale_12mp",
            ProfileId::HonestCameraBoxBlur12Mp => "hc_boxblur_12mp",
            ProfileId::HonestCameraResize1080p12Mp => "hc_resize_1080p_12mp",
            ProfileId::HonestCameraRedact30Mp => "hc_redact_30mp",
            ProfileId::HonestCameraRedact12Mp => "hc_redact_12mp",
            ProfileId::HonestCameraRedact3Mp => "hc_redact_3mp",
            ProfileId::HonestCameraCropRedact30Mp => "hc_crop_redact_30mp",
            ProfileId::HonestCameraCropRedact12Mp => "hc_crop_redact_12mp",
            ProfileId::HonestCameraCropRedact3Mp => "hc_crop_redact_3mp",
            ProfileId::HonestCameraCrop30MpZk => "hc_crop_30mp_zk",
            ProfileId::HonestCameraCrop12MpZk => "hc_crop_12mp_zk",
            ProfileId::HonestCameraCrop3MpZk => "hc_crop_3mp_zk",
            ProfileId::HonestCameraRedact30MpZk => "hc_redact_30mp_zk",
            ProfileId::HonestCameraRedact12MpZk => "hc_redact_12mp_zk",
            ProfileId::HonestCameraRedact3MpZk => "hc_redact_3mp_zk",
            ProfileId::HonestCameraCropRedact30MpZk => "hc_crop_redact_30mp_zk",
            ProfileId::HonestCameraCropRedact12MpZk => "hc_crop_redact_12mp_zk",
            ProfileId::HonestCameraCropRedact3MpZk => "hc_crop_redact_3mp_zk",
            ProfileId::HonestCameraGrayscale30MpZk => "hc_grayscale_30mp_zk",
            ProfileId::HonestCameraBoxBlur30MpZk => "hc_boxblur_30mp_zk",
            ProfileId::HonestCameraResize1080p30MpZk => "hc_resize_1080p_30mp_zk",
            ProfileId::HonestCameraGrayscale12MpZk => "hc_grayscale_12mp_zk",
            ProfileId::HonestCameraBoxBlur12MpZk => "hc_boxblur_12mp_zk",
            ProfileId::HonestCameraResize1080p12MpZk => "hc_resize_1080p_12mp_zk",
            ProfileId::HonestCameraGrayscale3MpZk => "hc_grayscale_3mp_zk",
            ProfileId::HonestCameraBoxBlur3MpZk => "hc_boxblur_3mp_zk",
            ProfileId::HonestCameraResize3MpZk => "hc_resize_3mp_zk",
            ProfileId::HonestCameraDownscale2x30Mp => "hc_downscale2x_30mp",
            ProfileId::HonestCameraDownscale2x12Mp => "hc_downscale2x_12mp",
            ProfileId::HonestCameraDownscale2x3Mp => "hc_downscale2x_3mp",
            ProfileId::HonestCameraDownscale2x30MpZk => "hc_downscale2x_30mp_zk",
            ProfileId::HonestCameraDownscale2x12MpZk => "hc_downscale2x_12mp_zk",
            ProfileId::HonestCameraDownscale2x3MpZk => "hc_downscale2x_3mp_zk",
            ProfileId::DerivedEdit => "derived",
            ProfileId::DerivedEditZk => "derived_zk",
            ProfileId::InsecureTestOnly => "insecure_test_only",
        }
    }
}

/// Canonical edit family locked by an [`EditProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EditKind {
    Crop = 0,
    Grayscale = 1,
    BoxBlur = 2,
    Resize = 3,
    Redact = 4,
    CropRedact = 5,
    Downscale2x = 6,
    /// RAW development of committed Bayer limbs by a fused sparse linear operator with an
    /// implicit quotient and `d` remainder bit-planes (no canonical `EditDesc`).
    Develop = 7,
}

impl EditKind {
    /// Extract the canonical edit family tag from an `EditDesc`.
    pub fn from_desc(desc: &EditDesc) -> Self {
        match desc {
            EditDesc::Crop { .. } => EditKind::Crop,
            EditDesc::Grayscale { .. } => EditKind::Grayscale,
            EditDesc::BoxBlur { .. } => EditKind::BoxBlur,
            EditDesc::Resize { .. } => EditKind::Resize,
            EditDesc::Redact { .. } => EditKind::Redact,
            EditDesc::CropRedact { .. } => EditKind::CropRedact,
            EditDesc::Downscale2x { .. } => EditKind::Downscale2x,
        }
    }
}

/// Every registered production edit profile identifier accepted by `verify_edit_compressed`.
pub const REGISTERED_EDIT_PROFILE_IDS: &[ProfileId] = &[
    ProfileId::HonestCameraCrop30Mp,
    ProfileId::HonestCameraCrop12Mp,
    ProfileId::HonestCameraCrop3Mp,
    ProfileId::HonestCameraGrayscale30Mp,
    ProfileId::HonestCameraBoxBlur30Mp,
    ProfileId::HonestCameraResize1080p30Mp,
    ProfileId::HonestCameraGrayscale12Mp,
    ProfileId::HonestCameraBoxBlur12Mp,
    ProfileId::HonestCameraResize1080p12Mp,
    ProfileId::HonestCameraGrayscale3Mp,
    ProfileId::HonestCameraBoxBlur3Mp,
    ProfileId::HonestCameraResize3Mp,
    ProfileId::HonestCameraRedact30Mp,
    ProfileId::HonestCameraRedact12Mp,
    ProfileId::HonestCameraRedact3Mp,
    ProfileId::HonestCameraCropRedact30Mp,
    ProfileId::HonestCameraCropRedact12Mp,
    ProfileId::HonestCameraCropRedact3Mp,
    ProfileId::HonestCameraDownscale2x30Mp,
    ProfileId::HonestCameraDownscale2x12Mp,
    ProfileId::HonestCameraDownscale2x3Mp,
    ProfileId::HonestCameraCrop30MpZk,
    ProfileId::HonestCameraCrop12MpZk,
    ProfileId::HonestCameraCrop3MpZk,
    ProfileId::HonestCameraGrayscale30MpZk,
    ProfileId::HonestCameraBoxBlur30MpZk,
    ProfileId::HonestCameraResize1080p30MpZk,
    ProfileId::HonestCameraGrayscale12MpZk,
    ProfileId::HonestCameraBoxBlur12MpZk,
    ProfileId::HonestCameraResize1080p12MpZk,
    ProfileId::HonestCameraGrayscale3MpZk,
    ProfileId::HonestCameraBoxBlur3MpZk,
    ProfileId::HonestCameraResize3MpZk,
    ProfileId::HonestCameraRedact30MpZk,
    ProfileId::HonestCameraRedact12MpZk,
    ProfileId::HonestCameraRedact3MpZk,
    ProfileId::HonestCameraCropRedact30MpZk,
    ProfileId::HonestCameraCropRedact12MpZk,
    ProfileId::HonestCameraCropRedact3MpZk,
    ProfileId::HonestCameraDownscale2x30MpZk,
    ProfileId::HonestCameraDownscale2x12MpZk,
    ProfileId::HonestCameraDownscale2x3MpZk,
];

pub(crate) fn derive_registered_seed(domain: &[u8]) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(domain);
    let mut out = [0u8; 32];
    xof.squeeze(&mut out);
    out
}

/// Compare two `greyhound::Params` structs field-by-field.
#[inline]
pub(crate) fn params_eq(a: &greyhound::Params, b: &greyhound::Params) -> bool {
    a.kappa == b.kappa
        && a.kappa2 == b.kappa2
        && a.m == b.m
        && a.r == b.r
        && a.seed_a == b.seed_a
        && a.seed_b == b.seed_b
        && a.beta_sq == b.beta_sq
        && a.linf_cap == b.linf_cap
}

pub(crate) fn absorb_params_digest(xof: &mut Shake256, p: &greyhound::Params) {
    xof.absorb(&(p.kappa as u64).to_le_bytes());
    xof.absorb(&(p.kappa2 as u64).to_le_bytes());
    xof.absorb(&(p.m as u64).to_le_bytes());
    xof.absorb(&(p.r as u64).to_le_bytes());
    xof.absorb(&p.seed_a.to_le_bytes());
    xof.absorb(&p.seed_b.to_le_bytes());
    xof.absorb(&p.beta_sq.to_le_bytes());
    xof.absorb(&p.linf_cap.to_le_bytes());
}

/// Capture-time camera commitment profile locking the shared camera matrices `(A_0, B_v)` (plus
/// the outer blinding matrix `B_{v,blind}` when `zk == true`), commitment ranks `(kappa, kappa2)`,
/// layout capacity `(m, r)`, pixel format, zero-knowledge switch `zk`, and canonical 32-byte
/// `camera_digest`.
///
/// One camera profile serves every compatible edit profile so an image committed and signed once
/// at capture time can subsequently be proven under crop, redact, grayscale, blur, or resize.
///
/// When `zk == true`, the camera computes the statistically hiding outer commitment
/// `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam (mod q)` with
/// `r_cam in A_4^{64 * m_cam_blind}` (`m_cam_blind = 32 * kappa2 + 5`, i.e., `165` at `kappa2 = 5`)
/// expanded via [`crate::zk::sample_cam_blinding`] from a fresh 64-byte OS-random seed
/// `cam_blind_seed`, and `B_{v,blind}` expanded from `seed_b_blind` (a 256-bit SHAKE256 seed
/// derived from `cam_seed` under [`CAM_BV_BLIND_ROLE`]). The camera keeps `r_cam` (and
/// `cam_blind_seed`) secret from verifiers and passes it privately to the editor together with the
/// raw frame `v` (the editor is the camera owner). The signed [`CameraSignedMsg`] wire format and
/// `u_v` byte length (`2,560 B` for `(12, 5)` ranks) are unchanged; `camera_profile_id` and
/// `camera_digest` domain-separate ZK and non-ZK captures so they cannot be confused.
#[derive(Clone, Debug)]
pub struct CameraProfile {
    pub id: CameraProfileId,
    pub cam_seed: [u8; 32],
    pub params: greyhound::Params,
    pub max_input_bytes: usize,
    pub pixel_format: PixelFormat,
    /// When `true`, enables statistically hiding outer blinding `B_{v,blind} * r_cam (mod q)`.
    pub zk: bool,
    /// Domain-separated 256-bit PRG matrix seed for `B_{v,blind}` when `zk == true` (`None` when
    /// `zk == false`).
    pub seed_b_blind: Option<[u8; 32]>,
    pub camera_digest: [u8; 32],
}

impl PartialEq for CameraProfile {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.cam_seed == other.cam_seed
            && params_eq(&self.params, &other.params)
            && self.max_input_bytes == other.max_input_bytes
            && self.pixel_format == other.pixel_format
            && self.zk == other.zk
            && self.seed_b_blind == other.seed_b_blind
            && self.camera_digest == other.camera_digest
    }
}

impl Eq for CameraProfile {}

impl CameraProfile {
    /// Compute the deterministic 32-byte SHAKE256 digest binding every camera commitment parameter.
    ///
    /// When `zk == false`, absorbs only the non-ZK fields so existing non-ZK profile digests remain
    /// bit-identical. When `zk == true`, additionally absorbs the ZK flag (`1u8`) and the 256-bit
    /// blinding matrix seed `derive_matrix_seed_256(cam_seed, 0, CAM_BV_BLIND_ROLE)`, ensuring ZK
    /// and non-ZK captures can never collide even for identical `cam_seed` and `params`.
    pub fn compute_digest(
        id: CameraProfileId,
        cam_seed: &[u8; 32],
        params: &greyhound::Params,
        max_input_bytes: usize,
        pixel_format: PixelFormat,
        zk: bool,
    ) -> [u8; 32] {
        let mut xof = Shake256::new();
        xof.absorb(CAMERA_PROFILE_DIGEST_DOMAIN);
        xof.absorb(&[id as u8, pixel_format as u8]);
        xof.absorb(cam_seed);
        absorb_params_digest(&mut xof, params);
        xof.absorb(&(max_input_bytes as u64).to_le_bytes());
        if zk {
            let seed_b_blind = derive_matrix_seed_256(cam_seed, 0, CAM_BV_BLIND_ROLE);
            xof.absorb(&[1u8]);
            xof.absorb(&seed_b_blind);
        }
        let mut digest = [0u8; 32];
        xof.squeeze(&mut digest);
        digest
    }

    /// Construct a non-ZK `CameraProfile` from explicit components and compute its canonical digest.
    pub fn from_parts(
        id: CameraProfileId,
        cam_seed: [u8; 32],
        params: greyhound::Params,
        pixel_format: PixelFormat,
    ) -> Self {
        Self::from_parts_with_zk(id, cam_seed, params, pixel_format, false)
    }

    /// Construct a `CameraProfile` with explicit `zk` mode and compute its canonical digest.
    pub fn from_parts_with_zk(
        id: CameraProfileId,
        cam_seed: [u8; 32],
        params: greyhound::Params,
        pixel_format: PixelFormat,
        zk: bool,
    ) -> Self {
        let max_input_bytes = D
            .checked_mul(params.m)
            .and_then(|v| v.checked_mul(params.r))
            .expect("camera capacity overflow");
        let seed_b_blind = zk.then(|| derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE));
        let camera_digest =
            Self::compute_digest(id, &cam_seed, &params, max_input_bytes, pixel_format, zk);
        Self {
            id,
            cam_seed,
            params,
            max_input_bytes,
            pixel_format,
            zk,
            seed_b_blind,
            camera_digest,
        }
    }

    /// Registered 30 MP honest-camera profile (`kappa = 12, kappa2 = 5, m = 8192, r = 172`,
    /// capacity `90,177,536` bytes, shared by all 30 MP non-ZK edit profiles).
    pub fn hc_30mp() -> Self {
        let cam_seed = derive_registered_seed(b"zkdrk-camera-profile-seed-hc-30mp-v2");
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(8_192, 172);
        let params = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 8_192,
            r: 172,
            seed_a,
            seed_b,
            beta_sq,
            linf_cap,
        };
        Self::from_parts(
            CameraProfileId::HonestCamera30Mp,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
        )
    }

    /// Registered 3 MP honest-camera profile (`kappa = 12, kappa2 = 5, m = 1024, r = 144`,
    /// capacity `9,437,184` bytes, shared by all 3 MP non-ZK edit profiles).
    pub fn hc_3mp() -> Self {
        let cam_seed = derive_registered_seed(b"zkdrk-camera-profile-seed-hc-3mp-v2");
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(1_024, 144);
        let params = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 1_024,
            r: 144,
            seed_a,
            seed_b,
            beta_sq,
            linf_cap,
        };
        Self::from_parts(
            CameraProfileId::HonestCamera3Mp,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
        )
    }

    /// Registered 12 MP honest-camera profile (`kappa = 12, kappa2 = 5, m = 4096, r = 138`,
    /// capacity `36,175,872` bytes, shared by all 12 MP non-ZK edit profiles).
    pub fn hc_12mp() -> Self {
        let cam_seed = derive_registered_seed(b"zkdrk-camera-profile-seed-hc-12mp-v2");
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(4_096, 138);
        let params = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 4_096,
            r: 138,
            seed_a,
            seed_b,
            beta_sq,
            linf_cap,
        };
        Self::from_parts(
            CameraProfileId::HonestCamera12Mp,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
        )
    }

    /// Registered 30 MP zero-knowledge honest-camera profile (`kappa = 12, kappa2 = 5, m = 8192,
    /// r = 172`, capacity `90,177,536` bytes, `m_cam_blind = 165`, wire `u_v = 2,560 B`).
    ///
    /// At capture time the camera draws a secret 64-byte `cam_blind_seed` from OS randomness,
    /// expands `r_cam in A_4^{64 * 165}`, commits `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam`,
    /// and passes `r_cam` / `cam_blind_seed` privately to the editor alongside the frame (the
    /// editor is the camera owner).
    pub fn hc_cam_30mp_zk() -> Self {
        let cam_seed = derive_registered_seed(b"zkdrk-camera-profile-seed-hc-30mp-zk-v1");
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(8_192, 172);
        let params = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 8_192,
            r: 172,
            seed_a,
            seed_b,
            beta_sq,
            linf_cap,
        };
        Self::from_parts_with_zk(
            CameraProfileId::HonestCamera30MpZk,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
            true,
        )
    }

    /// Registered 12 MP zero-knowledge honest-camera profile (`kappa = 12, kappa2 = 5, m = 4096,
    /// r = 138`, capacity `36,175,872` bytes, `m_cam_blind = 165`, wire `u_v = 2,560 B`).
    ///
    /// Keeps `r_cam` / `cam_blind_seed` secret from verifiers and passes it privately to the
    /// editor alongside the frame (the editor is the camera owner).
    pub fn hc_cam_12mp_zk() -> Self {
        let cam_seed = derive_registered_seed(b"zkdrk-camera-profile-seed-hc-12mp-zk-v1");
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(4_096, 138);
        let params = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 4_096,
            r: 138,
            seed_a,
            seed_b,
            beta_sq,
            linf_cap,
        };
        Self::from_parts_with_zk(
            CameraProfileId::HonestCamera12MpZk,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
            true,
        )
    }

    /// Registered 3 MP zero-knowledge honest-camera profile (`kappa = 12, kappa2 = 5, m = 1024,
    /// r = 144`, capacity `9,437,184` bytes, `m_cam_blind = 165`, wire `u_v = 2,560 B`).
    ///
    /// Keeps `r_cam` / `cam_blind_seed` secret from verifiers and passes it privately to the
    /// editor alongside the frame (the editor is the camera owner).
    pub fn hc_cam_3mp_zk() -> Self {
        let cam_seed = derive_registered_seed(b"zkdrk-camera-profile-seed-hc-3mp-zk-v1");
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(1_024, 144);
        let params = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 1_024,
            r: 144,
            seed_a,
            seed_b,
            beta_sq,
            linf_cap,
        };
        Self::from_parts_with_zk(
            CameraProfileId::HonestCamera3MpZk,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
            true,
        )
    }

    /// Alias for [`Self::hc_cam_30mp_zk`].
    #[inline]
    pub fn hc_30mp_zk() -> Self {
        Self::hc_cam_30mp_zk()
    }

    /// Alias for [`Self::hc_cam_12mp_zk`].
    #[inline]
    pub fn hc_12mp_zk() -> Self {
        Self::hc_cam_12mp_zk()
    }

    /// Alias for [`Self::hc_cam_3mp_zk`].
    #[inline]
    pub fn hc_3mp_zk() -> Self {
        Self::hc_cam_3mp_zk()
    }

    /// Non-production test-only non-ZK camera profile builder (`CameraProfileId::InsecureTestOnly`).
    pub fn insecure_test(cam_seed: [u8; 32], params: greyhound::Params) -> Self {
        Self::from_parts(
            CameraProfileId::InsecureTestOnly,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
        )
    }

    /// Non-production test-only ZK camera profile builder (`CameraProfileId::InsecureTestOnly`,
    /// `zk = true`).
    pub fn insecure_test_zk(cam_seed: [u8; 32], params: greyhound::Params) -> Self {
        Self::from_parts_with_zk(
            CameraProfileId::InsecureTestOnly,
            cam_seed,
            params,
            PixelFormat::RowMajorInterleavedU8Rgb,
            true,
        )
    }

    /// Non-production test-only camera profile sized for `desc` with caller-supplied `(kappa, kappa2)`.
    pub fn insecure_test_for_edit(
        desc: &EditDesc,
        cam_seed: [u8; 32],
        kappa: usize,
        kappa2: usize,
    ) -> Self {
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let params = crate::e2e::default_params_for_edit(desc, kappa, kappa2, seed_a, seed_b);
        Self::insecure_test(cam_seed, params)
    }

    /// Non-production test-only ZK camera profile sized for `desc` with caller-supplied
    /// `(kappa, kappa2)` (`zk = true`).
    pub fn insecure_test_for_edit_zk(
        desc: &EditDesc,
        cam_seed: [u8; 32],
        kappa: usize,
        kappa2: usize,
    ) -> Self {
        let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
        let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
        let params = crate::e2e::default_params_for_edit(desc, kappa, kappa2, seed_a, seed_b);
        Self::insecure_test_zk(cam_seed, params)
    }

    /// Number of outer `A_4` blinding ring columns `m_cam_blind = 32 * kappa2 + 5` when `zk == true`
    /// (`0` when `zk == false`).
    #[inline]
    pub const fn blind_cols(&self) -> usize {
        if self.zk {
            cam_blind_cols(self.params.kappa2)
        } else {
            0
        }
    }

    /// Expanded AES-128-CTR PRG key for `B_{v,blind}` when `zk == true` (`None` when `zk == false`).
    #[inline]
    pub fn key_b_blind(&self) -> Option<Aes128Key> {
        self.seed_b_blind.as_ref().map(Aes128Key::from_seed_256)
    }

    /// Serialized byte length of the outer camera commitment `u_v` (`kappa2 * 512` bytes).
    #[inline]
    pub fn commitment_bytes(&self) -> usize {
        self.params.kappa2 * D * 8
    }

    /// Returns `true` iff `self` is trusted: it exactly matches a camera profile in the registry,
    /// or it is the canonical derived camera profile for its own layout `(m, r)`.
    pub fn is_registered(&self) -> bool {
        match self.id {
            CameraProfileId::DerivedCamera | CameraProfileId::DerivedCameraZk => {
                crate::profile_builder::is_canonical_derived_camera(self)
            }
            _ => registered_camera_profile(self.id).as_ref() == Some(self),
        }
    }

    /// Validate structural consistency, capacity, blinding seed binding, canonical `camera_digest`,
    /// and registry membership for any non-test `CameraProfileId`.
    pub fn validate(&self) -> bool {
        if !self.params.m.is_power_of_two()
            || self.params.r == 0
            || self.params.kappa == 0
            || self.params.kappa > MAX_LEVEL_RANK
            || self.params.kappa2 == 0
            || self.params.kappa2 > MAX_LEVEL_RANK
            || self.params.linf_cap < 0
        {
            return false;
        }
        let Some(cap) = D.checked_mul(self.params.m).and_then(|v| v.checked_mul(self.params.r))
        else {
            return false;
        };
        if self.max_input_bytes != cap {
            return false;
        }
        let expected_blind_seed =
            self.zk.then(|| derive_matrix_seed_256(&self.cam_seed, 0, CAM_BV_BLIND_ROLE));
        if self.seed_b_blind != expected_blind_seed {
            return false;
        }
        let expected = Self::compute_digest(
            self.id,
            &self.cam_seed,
            &self.params,
            self.max_input_bytes,
            self.pixel_format,
            self.zk,
        );
        if self.camera_digest != expected {
            return false;
        }
        if self.id != CameraProfileId::InsecureTestOnly && !self.is_registered() {
            return false;
        }
        true
    }

    /// Validate that `self` is in the trusted production camera registry.
    pub fn validate_registered(&self) -> bool {
        self.is_registered() && self.validate()
    }
}

/// Look up a trusted production camera profile by [`CameraProfileId`].
pub fn registered_camera_profile(id: CameraProfileId) -> Option<CameraProfile> {
    match id {
        CameraProfileId::HonestCamera30Mp => Some(CameraProfile::hc_30mp()),
        CameraProfileId::HonestCamera12Mp => Some(CameraProfile::hc_12mp()),
        CameraProfileId::HonestCamera3Mp => Some(CameraProfile::hc_3mp()),
        CameraProfileId::HonestCamera30MpZk => Some(CameraProfile::hc_cam_30mp_zk()),
        CameraProfileId::HonestCamera12MpZk => Some(CameraProfile::hc_cam_12mp_zk()),
        CameraProfileId::HonestCamera3MpZk => Some(CameraProfile::hc_cam_3mp_zk()),
        CameraProfileId::DerivedCamera
        | CameraProfileId::DerivedCameraZk
        | CameraProfileId::InsecureTestOnly => None,
    }
}

/// Look up a trusted production camera profile by its canonical 32-byte `camera_digest`.
pub fn registered_camera_profile_by_digest(camera_digest: &[u8; 32]) -> Option<CameraProfile> {
    for &id in REGISTERED_CAMERA_PROFILE_IDS {
        if let Some(p) = registered_camera_profile(id) {
            if &p.camera_digest == camera_digest {
                return Some(p);
            }
        }
    }
    None
}

/// Select the smallest registered production non-ZK camera profile whose capacity admits
/// `input_bytes`.
pub fn select_registered_camera_profile(input_bytes: usize) -> Option<CameraProfile> {
    if input_bytes == 0 {
        return None;
    }
    if input_bytes <= HC_CROP_3MP_MAX_INPUT_BYTES {
        Some(CameraProfile::hc_3mp())
    } else if input_bytes <= HC_CROP_12MP_MAX_INPUT_BYTES {
        Some(CameraProfile::hc_12mp())
    } else if input_bytes <= HC_CROP_30MP_MAX_INPUT_BYTES {
        Some(CameraProfile::hc_30mp())
    } else {
        None
    }
}

/// Select the smallest registered production zero-knowledge camera profile whose capacity admits
/// `input_bytes`.
pub fn select_registered_camera_profile_zk(input_bytes: usize) -> Option<CameraProfile> {
    if input_bytes == 0 {
        return None;
    }
    if input_bytes <= HC_CROP_3MP_MAX_INPUT_BYTES {
        Some(CameraProfile::hc_cam_3mp_zk())
    } else if input_bytes <= HC_CROP_12MP_MAX_INPUT_BYTES {
        Some(CameraProfile::hc_cam_12mp_zk())
    } else if input_bytes <= HC_CROP_30MP_MAX_INPUT_BYTES {
        Some(CameraProfile::hc_cam_30mp_zk())
    } else {
        None
    }
}

/// Authenticated camera commitment message covered by the camera's hardware signature at capture
/// time (independent of any future edit).
#[derive(Clone, PartialEq, Eq)]
pub struct CameraSignedMsg {
    pub camera_profile_id: CameraProfileId,
    pub camera_digest: [u8; 32],
    pub pixel_format: PixelFormat,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub m_v: u32,
    pub r_v: u32,
    pub u_v: Vec<Rq>,
}

impl CameraSignedMsg {
    /// Construct a `CameraSignedMsg` from a capture-time `CameraProfile`, image geometry, and `u_v`.
    pub fn from_camera_profile(
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        u_v: Vec<Rq>,
    ) -> Self {
        Self {
            camera_profile_id: camera.id,
            camera_digest: camera.camera_digest,
            pixel_format: camera.pixel_format,
            width: u32::try_from(width).expect("width exceeds u32"),
            height: u32::try_from(height).expect("height exceeds u32"),
            channels: u8::try_from(channels).expect("channels exceeds u8"),
            m_v: u32::try_from(camera.params.m).expect("m_v exceeds u32"),
            r_v: u32::try_from(camera.params.r).expect("r_v exceeds u32"),
            u_v,
        }
    }

    /// Construct a `CameraSignedMsg` from `(camera, desc.input_dims(), u_v)`.
    pub fn from_camera_and_desc(camera: &CameraProfile, desc: &EditDesc, u_v: Vec<Rq>) -> Self {
        let (w_in, h_in, ch) = desc.input_dims();
        Self::from_camera_profile(camera, w_in, h_in, ch, u_v)
    }

    /// Construct a `CameraSignedMsg` matching `(edit_profile.camera, desc.input_dims(), u_v)`.
    pub fn from_edit_profile(profile: &EditProfile, desc: &EditDesc, u_v: Vec<Rq>) -> Self {
        Self::from_camera_and_desc(&profile.camera, desc, u_v)
    }

    /// Serialized byte length of the outer camera commitment `u_v` (`u_v.len() * 512` bytes).
    #[inline]
    pub fn commitment_bytes(&self) -> usize {
        self.u_v.len() * D * 8
    }

    /// Canonical byte serialization of the camera message for signing/verifying.
    ///
    /// Returns `None` if `u_v` contains any non-canonical field limb (`>= P`) or exceeds `u32::MAX`.
    pub fn try_to_bytes(&self) -> Option<Vec<u8>> {
        let u_len = u32::try_from(self.u_v.len()).ok()?;
        if !self
            .u_v
            .iter()
            .all(|elt| elt.0.iter().all(|c| c.0 < crate::field::P))
        {
            return None;
        }
        let mut out = Vec::with_capacity(CAMERA_MSG_DOMAIN.len() + 64 + self.u_v.len() * D * 8);
        out.extend_from_slice(CAMERA_MSG_DOMAIN);
        out.push(self.camera_profile_id as u8);
        out.extend_from_slice(&self.camera_digest);
        out.push(self.pixel_format as u8);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.push(self.channels);
        out.extend_from_slice(&self.m_v.to_le_bytes());
        out.extend_from_slice(&self.r_v.to_le_bytes());
        out.extend_from_slice(&u_len.to_le_bytes());
        codec::pack_rq_slice(&self.u_v, &mut out);
        Some(out)
    }

    /// Canonical byte serialization of the camera message for signing/verifying.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes()
            .expect("CameraSignedMsg contains non-canonical u_v or oversized length")
    }

    /// Sign this canonical camera commitment message with ML-DSA-65 under [`mldsa::CAMERA_SIG_CTX`].
    pub fn sign(&self, sk: &mldsa::SecretKey) -> mldsa::Signature {
        mldsa::sign(sk, &self.to_bytes(), mldsa::CAMERA_SIG_CTX)
    }

    /// Deterministically sign this canonical camera commitment message with ML-DSA-65 under
    /// [`mldsa::CAMERA_SIG_CTX`].
    pub fn sign_deterministic(&self, sk: &mldsa::SecretKey) -> mldsa::Signature {
        mldsa::sign_deterministic(sk, &self.to_bytes(), mldsa::CAMERA_SIG_CTX)
    }

    /// Verify an ML-DSA-65 camera signature over this message under [`mldsa::CAMERA_SIG_CTX`].
    ///
    /// Returns `false` if `u_v` is non-canonical or the ML-DSA-65 signature is invalid.
    pub fn verify(&self, pk: &mldsa::PublicKey, sig: &mldsa::Signature) -> bool {
        let Some(bytes) = self.try_to_bytes() else {
            return false;
        };
        mldsa::verify(pk, &bytes, mldsa::CAMERA_SIG_CTX, sig)
    }

    /// Canonical 32-byte SHAKE256 digest of the authenticated camera message.
    pub fn digest(&self) -> [u8; 32] {
        let mut xof = Shake256::new();
        xof.absorb(CAMERA_MSG_DIGEST_DOMAIN);
        xof.absorb(&self.to_bytes());
        let mut out = [0u8; 32];
        xof.squeeze(&mut out);
        out
    }

    /// Compute the exact same canonical 32-byte digest as [`Self::digest`] directly from
    /// `(camera, width, height, channels, u_v)` without cloning `u_v`.
    pub fn digest_from_camera_parts(
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        u_v: &[Rq],
    ) -> Option<[u8; 32]> {
        let width = u32::try_from(width).ok()?;
        let height = u32::try_from(height).ok()?;
        let channels = u8::try_from(channels).ok()?;
        let m_v = u32::try_from(camera.params.m).ok()?;
        let r_v = u32::try_from(camera.params.r).ok()?;
        let u_len = u32::try_from(u_v.len()).ok()?;
        let mut xof = Shake256::new();
        xof.absorb(CAMERA_MSG_DIGEST_DOMAIN);
        xof.absorb(CAMERA_MSG_DOMAIN);
        xof.absorb(&[camera.id as u8]);
        xof.absorb(&camera.camera_digest);
        xof.absorb(&[camera.pixel_format as u8]);
        xof.absorb(&width.to_le_bytes());
        xof.absorb(&height.to_le_bytes());
        xof.absorb(&[channels]);
        xof.absorb(&m_v.to_le_bytes());
        xof.absorb(&r_v.to_le_bytes());
        xof.absorb(&u_len.to_le_bytes());
        let mut u_buf = Vec::with_capacity(u_v.len() * D * 8);
        codec::pack_rq_slice(u_v, &mut u_buf);
        xof.absorb(&u_buf);
        let mut out = [0u8; 32];
        xof.squeeze(&mut out);
        Some(out)
    }

    /// Compute the canonical camera message digest from `(camera, desc.input_dims(), u_v)`.
    pub fn digest_from_edit_parts(
        camera: &CameraProfile,
        desc: &EditDesc,
        u_v: &[Rq],
    ) -> Option<[u8; 32]> {
        let (w_in, h_in, ch) = desc.input_dims();
        Self::digest_from_camera_parts(camera, w_in, h_in, ch, u_v)
    }
}

/// Complete locked edit proof profile compatible with a specific [`CameraProfile`].
///
/// The camera parameters (`A_0, B_v`, ranks, capacity, pixel format) are owned by `self.camera`
/// and shared identically across all edit profiles targeting the same camera profile. The
/// editor-side matrices (`D_w`, optional `A_rem, B_rem, D_rem`, folding levels, and terminal)
/// are derived exclusively from `self.edit_seed`.
#[derive(Clone, Debug)]
pub struct EditProfile {
    pub id: ProfileId,
    pub edit_kind: EditKind,
    /// Compatible capture-time camera profile (shared across all edit kinds for this capture tier).
    pub camera: CameraProfile,
    /// Editor-side master seed deriving `D_w`, optional remainder matrices, folds, and terminal.
    pub edit_seed: [u8; 32],
    pub params_rem: Option<greyhound::Params>,
    /// Locked per-plane remainder chunk count (`0` for crop, `params_rem.r / l_planes` otherwise).
    pub r_plane: usize,
    /// Locked remainder bit-plane count (`0` for crop, `ceil(log2(D))` otherwise).
    pub l_planes: usize,
    pub root_cfg: EditRootConfig,
    pub schedule: Schedule,
    /// Canonical 32-byte SHAKE256 digest of this edit profile (distinct from `camera.camera_digest`).
    pub edit_digest: [u8; 32],
}

impl PartialEq for EditProfile {
    fn eq(&self, other: &Self) -> bool {
        let rem_eq = match (&self.params_rem, &other.params_rem) {
            (Some(a), Some(b)) => params_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        self.id == other.id
            && self.edit_kind == other.edit_kind
            && self.camera == other.camera
            && self.edit_seed == other.edit_seed
            && rem_eq
            && self.r_plane == other.r_plane
            && self.l_planes == other.l_planes
            && self.root_cfg == other.root_cfg
            && self.schedule == other.schedule
            && self.edit_digest == other.edit_digest
    }
}

impl Eq for EditProfile {}

pub(crate) fn rem_bitplane_params(
    edit_seed: &[u8; 32],
    kappa: usize,
    kappa2: usize,
    m_rem: usize,
    r_rem: usize,
) -> greyhound::Params {
    let seed_a = derive_matrix_seed_ntt(edit_seed, 0, b"ed_Arem");
    let seed_b = derive_matrix_seed_ntt(edit_seed, 0, b"ed_Brem");
    let (beta_sq, linf_cap) = lane_honest_bounds(m_rem, r_rem, 1);
    greyhound::Params {
        kappa,
        kappa2,
        m: m_rem,
        r: r_rem,
        seed_a,
        seed_b,
        beta_sq,
        linf_cap,
    }
}

/// Balanced `z_v` split base `b_{z,v} = 768` for 30 MP non-ZK remainder edit profiles, balancing
/// `(z_{v,0}, z_{v,1})` (`||z_{v,1}||_inf <= 684 << i16::MAX`) so combined `beta_0 <= 439,785`
/// keeps honest-camera `cam_Bv` (`kappa2 = 5`) at `beta_SVP >= 500`.
pub const HC_30MP_REM_Z_SPLIT_BASE: i64 = 768;

impl EditProfile {
    /// Camera commitment parameters shared with the capture-time `CameraProfile`.
    #[inline]
    pub fn params_v(&self) -> &greyhound::Params {
        &self.camera.params
    }

    /// Compatible camera profile identifier.
    #[inline]
    pub fn camera_profile_id(&self) -> CameraProfileId {
        self.camera.id
    }

    /// Canonical 32-byte digest of the compatible camera profile.
    #[inline]
    pub fn camera_digest(&self) -> &[u8; 32] {
        &self.camera.camera_digest
    }

    /// Returns `true` iff this edit profile runs in zero-knowledge mode.
    #[inline]
    pub const fn is_zk(&self) -> bool {
        self.root_cfg.zk
    }

    /// Returns `true` iff `self` is compatible with `camera` (identical ID, digest, and parameters).
    #[inline]
    pub fn is_compatible_with_camera(&self, camera: &CameraProfile) -> bool {
        &self.camera == camera
    }

    /// Compute the deterministic 32-byte SHAKE256 digest binding this edit profile and its
    /// compatible camera profile digest.
    ///
    /// When `!root_cfg.zk && !schedule.zk`, absorbs only the non-ZK fields so existing non-ZK
    /// profile digests remain bit-identical. When ZK is enabled, additionally absorbs the ZK flag,
    /// `ZkEditRootConfig`, every level's `ZkLevelConfig`, `terminal_mode`, and `ZkTerminalParams`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_digest(
        id: ProfileId,
        edit_kind: EditKind,
        camera_profile_id: CameraProfileId,
        camera_digest: &[u8; 32],
        edit_seed: &[u8; 32],
        params_rem: Option<&greyhound::Params>,
        r_plane: usize,
        l_planes: usize,
        root_cfg: &EditRootConfig,
        schedule: &Schedule,
    ) -> [u8; 32] {
        let mut xof = Shake256::new();
        xof.absorb(EDIT_PROFILE_DIGEST_DOMAIN);
        xof.absorb(&[id as u8, edit_kind as u8, camera_profile_id as u8]);
        xof.absorb(camera_digest);
        xof.absorb(edit_seed);
        match params_rem {
            Some(pr) => {
                xof.absorb(&[1u8]);
                absorb_params_digest(&mut xof, pr);
            }
            None => xof.absorb(&[0u8]),
        }
        xof.absorb(&(r_plane as u64).to_le_bytes());
        xof.absorb(&(l_planes as u64).to_le_bytes());

        xof.absorb(&(root_cfg.kappa_dw as u64).to_le_bytes());
        xof.absorb(&root_cfg.seed_dw.to_le_bytes());
        xof.absorb(&root_cfg.split_base_v.to_le_bytes());
        match root_cfg.rem {
            Some(rc) => {
                xof.absorb(&[1u8]);
                xof.absorb(&(rc.kappa_drem as u64).to_le_bytes());
                xof.absorb(&rc.seed_drem.to_le_bytes());
                xof.absorb(&rc.split_base.to_le_bytes());
            }
            None => xof.absorb(&[0u8]),
        }
        xof.absorb(&root_cfg.beta_0.to_le_bytes());

        xof.absorb(&(schedule.levels.len() as u64).to_le_bytes());
        for lvl in &schedule.levels {
            xof.absorb(&(lvl.r as u64).to_le_bytes());
            xof.absorb(&(lvl.kappa_a as u64).to_le_bytes());
            xof.absorb(&(lvl.kappa_b as u64).to_le_bytes());
            xof.absorb(&(lvl.kappa_d as u64).to_le_bytes());
            xof.absorb(&lvl.seed_a.to_le_bytes());
            xof.absorb(&lvl.seed_b.to_le_bytes());
            xof.absorb(&lvl.seed_d.to_le_bytes());
            xof.absorb(&(lvl.digit_log_base as u64).to_le_bytes());
            xof.absorb(&(lvl.digits as u64).to_le_bytes());
            xof.absorb(&[if lvl.split_base.is_some() { 1 } else { 0 }]);
            xof.absorb(&lvl.split_base.unwrap_or(0).to_le_bytes());
            xof.absorb(&lvl.beta_out.to_le_bytes());
        }

        let term = &schedule.terminal;
        xof.absorb(&(term.r_term as u64).to_le_bytes());
        xof.absorb(&(term.kappa_term as u64).to_le_bytes());
        xof.absorb(&term.seed_a.to_le_bytes());
        xof.absorb(&term.beta_term_2.to_le_bytes());
        xof.absorb(&term.beta_term_inf.to_le_bytes());

        if root_cfg.zk || schedule.zk {
            xof.absorb(&[root_cfg.zk as u8, schedule.zk as u8, schedule.terminal_mode as u8]);
            if let Some(zc) = &root_cfg.zk_cfg {
                xof.absorb(&[1u8]);
                xof.absorb(&(zc.kappa_alg as u64).to_le_bytes());
                xof.absorb(&(zc.blind_bits_vw as u64).to_le_bytes());
                xof.absorb(&(zc.blind_bits_alg as u64).to_le_bytes());
                xof.absorb(&(zc.ell_v as u64).to_le_bytes());
                xof.absorb(&(zc.ell_norm_0 as u64).to_le_bytes());
                xof.absorb(&zc.seed_dw_256);
                xof.absorb(&zc.seed_dw_blind_256);
                xof.absorb(&zc.seed_dalg_256);
                xof.absorb(&zc.seed_dalg_blind_256);
                if let Some(zrc) = &zc.rem {
                    xof.absorb(&[1u8]);
                    xof.absorb(&(zrc.blind_bits_brem as u64).to_le_bytes());
                    xof.absorb(&(zrc.blind_bits_vrem as u64).to_le_bytes());
                    xof.absorb(&(zrc.ell_w as u64).to_le_bytes());
                    xof.absorb(&(zrc.l_planes as u64).to_le_bytes());
                    xof.absorb(&zrc.seed_brem_blind_256);
                    xof.absorb(&zrc.seed_drem_256);
                    xof.absorb(&zrc.seed_drem_blind_256);
                } else {
                    xof.absorb(&[0u8]);
                }
                if let Some(l) = &zc.lookup {
                    xof.absorb(b"lookup");
                    xof.absorb(&(l.mask_scalars as u64).to_le_bytes());
                    xof.absorb(&(l.mult_len as u64).to_le_bytes());
                }
                if let Some(b) = &zc.w1 {
                    xof.absorb(b"byte-commitment");
                    absorb_params_digest(&mut xof, &b.params.to_params());
                    xof.absorb(&(b.kappa_d as u64).to_le_bytes());
                    xof.absorb(&b.split_base.to_le_bytes());
                    xof.absorb(&(b.blind_bits_b as u64).to_le_bytes());
                    xof.absorb(&(b.blind_bits_v as u64).to_le_bytes());
                    xof.absorb(&b.seed_b_blind_256);
                    xof.absorb(&b.seed_d_256);
                    xof.absorb(&b.seed_d_blind_256);
                }
                if let Some(c) = &zc.dct {
                    xof.absorb(b"uplink-dct");
                    absorb_params_digest(&mut xof, &c.out.to_params());
                    absorb_params_digest(&mut xof, &c.rem.to_params());
                    for v in [
                        c.out_r_plane,
                        c.kappa_dout,
                        c.rem_r_plane,
                        c.l_rem,
                        c.kappa_drem,
                        c.kappa_alg,
                        c.ell_d,
                        c.ell_q,
                    ] {
                        xof.absorb(&(v as u64).to_le_bytes());
                    }
                    xof.absorb(&c.split_base_out.to_le_bytes());
                    xof.absorb(&c.split_base_rem.to_le_bytes());
                    for seed in [
                        &c.out_seed_b_blind,
                        &c.seed_dout_256,
                        &c.seed_dout_blind_256,
                        &c.seed_brem_blind_256,
                        &c.seed_drem_256,
                        &c.seed_drem_blind_256,
                        &c.seed_dalg_256,
                        &c.seed_dalg_blind_256,
                    ] {
                        xof.absorb(seed);
                    }
                    for b in c.seg_beta {
                        xof.absorb(&b.to_le_bytes());
                    }
                }
            } else {
                xof.absorb(&[0u8]);
            }
            for lvl in &schedule.levels {
                xof.absorb(&[lvl.zk as u8]);
                if let Some(lc) = &lvl.zk_config {
                    xof.absorb(&[
                        1u8,
                        lc.level,
                        lc.separate_u_jl as u8,
                        lc.has_next_norm_mask as u8,
                        lc.output_i32 as u8,
                    ]);
                    xof.absorb(&(lc.blind_bits as u64).to_le_bytes());
                    xof.absorb(&[lc.next_norm_num_vars.is_some() as u8]);
                    xof.absorb(&(lc.next_norm_num_vars.unwrap_or(0) as u64).to_le_bytes());
                    xof.absorb(&lc.jl_gamma_num.to_le_bytes());
                    xof.absorb(&lc.jl_gamma_den.to_le_bytes());
                    xof.absorb(&(lc.jl_max_tries as u64).to_le_bytes());
                    xof.absorb(&lc.seed_a_256);
                    xof.absorb(&lc.seed_b_256);
                    xof.absorb(&lc.seed_b_blind_256);
                    if let Some(s) = &lc.seed_b_jl_256 {
                        xof.absorb(&[1u8]);
                        xof.absorb(s);
                    } else {
                        xof.absorb(&[0u8]);
                    }
                    if let Some(s) = &lc.seed_b_jl_blind_256 {
                        xof.absorb(&[1u8]);
                        xof.absorb(s);
                    } else {
                        xof.absorb(&[0u8]);
                    }
                    xof.absorb(&lc.seed_d_256);
                    xof.absorb(&lc.seed_d_blind_256);
                } else {
                    xof.absorb(&[0u8]);
                }
            }
            if let Some(zt) = &schedule.zk_terminal {
                xof.absorb(&[1u8]);
                xof.absorb(&(zt.r_term as u64).to_le_bytes());
                xof.absorb(&(zt.kappa_term as u64).to_le_bytes());
                xof.absorb(&(zt.kappa_mu as u64).to_le_bytes());
                xof.absorb(&(zt.aux_digit_log_base as u64).to_le_bytes());
                xof.absorb(&(zt.aux_digits as u64).to_le_bytes());
                xof.absorb(&(zt.mu_digit_log_base as u64).to_le_bytes());
                xof.absorb(&(zt.mu_digits as u64).to_le_bytes());
                xof.absorb(&(zt.blind_bits_t as u64).to_le_bytes());
                xof.absorb(&(zt.blind_bits_mu as u64).to_le_bytes());
                xof.absorb(&zt.jl_gamma_num.to_le_bytes());
                xof.absorb(&zt.jl_gamma_den.to_le_bytes());
                xof.absorb(&(zt.jl_max_tries as u64).to_le_bytes());
                xof.absorb(&zt.rej1_alpha.to_le_bytes());
                xof.absorb(&zt.rej1_gamma_num.to_le_bytes());
                xof.absorb(&zt.rej1_gamma_den.to_le_bytes());
                xof.absorb(&(zt.rej1_max_tries as u64).to_le_bytes());
                xof.absorb(&zt.seed_a_term_256);
                xof.absorb(&zt.seed_e_term_256);
                xof.absorb(&zt.seed_d_term_256);
                xof.absorb(&zt.seed_e_d_term_256);
            } else {
                xof.absorb(&[0u8]);
            }
        }

        let mut digest = [0u8; 32];
        xof.squeeze(&mut digest);
        digest
    }

    /// Construct an `EditProfile` from explicit components and compute its canonical `edit_digest`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        id: ProfileId,
        edit_kind: EditKind,
        camera: CameraProfile,
        edit_seed: [u8; 32],
        params_rem: Option<greyhound::Params>,
        r_plane: usize,
        l_planes: usize,
        root_cfg: EditRootConfig,
        schedule: Schedule,
    ) -> Self {
        let edit_digest = Self::compute_digest(
            id,
            edit_kind,
            camera.id,
            &camera.camera_digest,
            &edit_seed,
            params_rem.as_ref(),
            r_plane,
            l_planes,
            &root_cfg,
            &schedule,
        );
        Self {
            id,
            edit_kind,
            camera,
            edit_seed,
            params_rem,
            r_plane,
            l_planes,
            root_cfg,
            schedule,
            edit_digest,
        }
    }

    /// Registered profile `id` assembled from its frozen design by the profile builder.
    fn registered_from_design(id: ProfileId) -> Self {
        crate::profile_builder::registered_edit_profile_from_design(id)
            .expect("registered edit profile design must assemble")
    }

    /// Registered 30 MP honest-camera crop profile (`N_0 = 38,400, beta_0 = 439,766`,
    /// `130,540 B` simultaneous; compatible with `CameraProfile::hc_30mp`).
    pub fn hc_crop_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCrop30Mp)
    }

    /// Registered 3 MP honest-camera crop profile (`N_0 = 20,480, beta_0 = 200,149`,
    /// `129,100 B` simultaneous; compatible with `CameraProfile::hc_3mp`).
    pub fn hc_crop_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCrop3Mp)
    }

    /// Registered 30 MP honest-camera grayscale profile (`D = 100, L = 7`, `m_rem = 16384,
    /// r_plane = 29, r_rem = 203`, `N_0 = 102,024, beta_0 = 477,528`, `145,996 B` simultaneous;
    /// compatible with `CameraProfile::hc_30mp`).
    pub fn hc_grayscale_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraGrayscale30Mp)
    }

    /// Registered 30 MP honest-camera 3x3 RGB box-blur profile (`D = 9, L = 4`, `m_rem = 32768,
    /// r_plane = 43, r_rem = 172`, `N_0 = 130,080, beta_0 = 474,413`, `147,116 B` simultaneous;
    /// compatible with `CameraProfile::hc_30mp`).
    pub fn hc_boxblur_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraBoxBlur30Mp)
    }

    /// Registered 30 MP -> 1080p honest-camera bilinear resize profile (`D = 2,070,601, L = 21`,
    /// `m_rem = 16384, r_plane = 6, r_rem = 126`, `N_0 = 90,320, beta_0 = 464,084`,
    /// `145,708 B` simultaneous; compatible with `CameraProfile::hc_30mp`).
    pub fn hc_resize_1080p_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraResize1080p30Mp)
    }

    /// Registered 3 MP honest-camera grayscale profile (`D = 100, L = 7`, `m_rem = 2048,
    /// r_plane = 24, r_rem = 168`, `N_0 = 50,112, beta_0 = 259,037`; compatible with
    /// `CameraProfile::hc_3mp`).
    pub fn hc_grayscale_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraGrayscale3Mp)
    }

    /// Registered 3 MP honest-camera 3x3 RGB box-blur profile (`D = 9, L = 4`, `m_rem = 4096,
    /// r_plane = 36, r_rem = 144`, `N_0 = 50,560, beta_0 = 252,008`; compatible with
    /// `CameraProfile::hc_3mp`).
    pub fn hc_boxblur_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraBoxBlur3Mp)
    }

    /// Registered 3 MP -> 1024x768 honest-camera bilinear resize profile (`D = 784,641, L = 20`,
    /// `m_rem = 4096, r_plane = 9, r_rem = 180`, `N_0 = 56,032, beta_0 = 263,233`; compatible
    /// with `CameraProfile::hc_3mp`).
    pub fn hc_resize_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraResize3Mp)
    }

    /// Registered 12 MP honest-camera crop profile (`N_0 = 25,856, beta_0 = 317,758`,
    /// `129,196 B` simultaneous; compatible with `CameraProfile::hc_12mp`).
    pub fn hc_crop_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCrop12Mp)
    }

    /// Registered 12 MP honest-camera grayscale profile (`D = 100, L = 7`, `m_rem = 8192,
    /// r_plane = 23, r_rem = 161`, `N_0 = 66,712, beta_0 = 357,307`, `144,204 B` simultaneous;
    /// compatible with `CameraProfile::hc_12mp`).
    pub fn hc_grayscale_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraGrayscale12Mp)
    }

    /// Registered 12 MP honest-camera 3x3 RGB box-blur profile (`D = 9, L = 4`, `m_rem = 16384,
    /// r_plane = 35, r_rem = 140`, `N_0 = 79,904, beta_0 = 353,910`, `145,004 B` simultaneous;
    /// compatible with `CameraProfile::hc_12mp`).
    pub fn hc_boxblur_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraBoxBlur12Mp)
    }

    /// Registered 12 MP -> 1080p honest-camera bilinear resize profile (`D = 2,070,601, L = 21`,
    /// `m_rem = 16384, r_plane = 6, r_rem = 126`, `N_0 = 77,776, beta_0 = 350,642`,
    /// `145,004 B` simultaneous; compatible with `CameraProfile::hc_12mp`).
    pub fn hc_resize_1080p_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraResize1080p12Mp)
    }

    /// Registered 30 MP honest-camera redaction profile (`N_0 = 38,400, beta_0 = 439,766`,
    /// `130,540 B` simultaneous; compatible with `CameraProfile::hc_30mp`).
    ///
    /// Shares the exact certified folding/terminal schedule geometry and MSIS bounds with
    /// `hc_crop_30mp` (both are `D = 1` remainder-free edits with identical `(N_0, beta_0)`),
    /// derived from an independent redaction `edit_seed`.
    pub fn hc_redact_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraRedact30Mp)
    }

    /// Registered 12 MP honest-camera redaction profile (`N_0 = 25,856, beta_0 = 317,758`,
    /// `129,196 B` simultaneous; compatible with `CameraProfile::hc_12mp`).
    ///
    /// Shares the exact certified folding/terminal schedule geometry and MSIS bounds with
    /// `hc_crop_12mp` (both are `D = 1` remainder-free edits with identical `(N_0, beta_0)`),
    /// derived from an independent redaction `edit_seed`.
    pub fn hc_redact_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraRedact12Mp)
    }

    /// Registered 3 MP honest-camera redaction profile (`N_0 = 20,480, beta_0 = 200,149`,
    /// `129,100 B` simultaneous; compatible with `CameraProfile::hc_3mp`).
    ///
    /// Shares the exact certified folding/terminal schedule geometry and MSIS bounds with
    /// `hc_crop_3mp` (both are `D = 1` remainder-free edits with identical `(N_0, beta_0)`),
    /// derived from an independent redaction `edit_seed`.
    pub fn hc_redact_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraRedact3Mp)
    }

    /// Registered 30 MP honest-camera crop-then-redact profile (`N_0 = 38,400, beta_0 = 439,766`,
    /// `130,540 B` simultaneous; compatible with `CameraProfile::hc_30mp`).
    ///
    /// Shares the exact certified folding/terminal schedule geometry and MSIS bounds with
    /// `hc_crop_30mp` (both are `D = 1` remainder-free edits with identical `(N_0, beta_0)`),
    /// derived from an independent crop-redact `edit_seed`.
    pub fn hc_crop_redact_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCropRedact30Mp)
    }

    /// Registered 12 MP honest-camera crop-then-redact profile (`N_0 = 25,856, beta_0 = 317,758`,
    /// `129,196 B` simultaneous; compatible with `CameraProfile::hc_12mp`).
    ///
    /// Shares the exact certified folding/terminal schedule geometry and MSIS bounds with
    /// `hc_crop_12mp` (both are `D = 1` remainder-free edits with identical `(N_0, beta_0)`),
    /// derived from an independent crop-redact `edit_seed`.
    pub fn hc_crop_redact_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCropRedact12Mp)
    }

    /// Registered 3 MP honest-camera crop-then-redact profile (`N_0 = 20,480, beta_0 = 200,149`,
    /// `129,100 B` simultaneous; compatible with `CameraProfile::hc_3mp`).
    ///
    /// Shares the exact certified folding/terminal schedule geometry and MSIS bounds with
    /// `hc_crop_3mp` (both are `D = 1` remainder-free edits with identical `(N_0, beta_0)`),
    /// derived from an independent crop-redact `edit_seed`.
    pub fn hc_crop_redact_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCropRedact3Mp)
    }

    /// Registered 30 MP zero-knowledge honest-camera crop profile (`N_0 = 38,760, beta_0 = 581,126`,
    /// 6-fold HVZK + amortized `r_term = 3` ZK terminal, `285,312 B` byte-exact; compatible with
    /// `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_crop_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCrop30MpZk)
    }

    /// Registered 12 MP zero-knowledge honest-camera crop profile (`N_0 = 26,216, beta_0 = 380,043`,
    /// 6-fold HVZK + amortized `r_term = 3` ZK terminal, `284,808 B` byte-exact; compatible with
    /// `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_crop_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCrop12MpZk)
    }

    /// Registered 3 MP zero-knowledge honest-camera crop profile (`N_0 = 20,840, beta_0 = 228,522`,
    /// 6-fold HVZK + amortized `r_term = 3` ZK terminal, `284,616 B` byte-exact; compatible with
    /// `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_crop_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCrop3MpZk)
    }

    /// Registered 30 MP zero-knowledge honest-camera redaction profile (`N_0 = 38,760, beta_0 = 581,126`,
    /// `285,312 B` byte-exact; compatible with `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_redact_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraRedact30MpZk)
    }

    /// Registered 12 MP zero-knowledge honest-camera redaction profile (`N_0 = 26,216, beta_0 = 380,043`,
    /// `284,808 B` byte-exact; compatible with `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_redact_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraRedact12MpZk)
    }

    /// Registered 3 MP zero-knowledge honest-camera redaction profile (`N_0 = 20,840, beta_0 = 228,522`,
    /// `284,616 B` byte-exact; compatible with `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_redact_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraRedact3MpZk)
    }

    /// Registered 30 MP zero-knowledge honest-camera crop-then-redact profile (`N_0 = 38,760,
    /// beta_0 = 581,126`, `285,312 B` byte-exact; compatible with `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_crop_redact_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCropRedact30MpZk)
    }

    /// Registered 12 MP zero-knowledge honest-camera crop-then-redact profile (`N_0 = 26,216,
    /// beta_0 = 380,043`, `284,808 B` byte-exact; compatible with `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_crop_redact_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCropRedact12MpZk)
    }

    /// Registered 3 MP zero-knowledge honest-camera crop-then-redact profile (`N_0 = 20,840,
    /// beta_0 = 228,522`, `284,616 B` byte-exact; compatible with `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_crop_redact_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraCropRedact3MpZk)
    }

    /// Registered 30 MP zero-knowledge honest-camera grayscale profile (`D = 100, L = 7`,
    /// `m_rem = 16384, r_plane = 29, r_rem = 203`, `N_0 = 102,570, beta_0 = 615,721`,
    /// `ell_norm_0 = 23`; compatible with `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_grayscale_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraGrayscale30MpZk)
    }

    /// Registered 30 MP zero-knowledge honest-camera 3x3 RGB box-blur profile (`D = 9, L = 4`,
    /// `m_rem = 32768, r_plane = 43, r_rem = 172`, `N_0 = 130,626, beta_0 = 615,353`,
    /// `ell_norm_0 = 23`; compatible with `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_boxblur_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraBoxBlur30MpZk)
    }

    /// Registered 30 MP -> 1080p zero-knowledge honest-camera bilinear resize profile
    /// (`D = 2,070,601, L = 21`, `m_rem = 16384, r_plane = 6, r_rem = 126`, `N_0 = 90,866`,
    /// `ell_norm_0 = 23`; compatible with `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_resize_1080p_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraResize1080p30MpZk)
    }

    /// Registered 12 MP zero-knowledge honest-camera grayscale profile (`D = 100, L = 7`,
    /// `m_rem = 8192, r_plane = 23, r_rem = 161`, `N_0 = 67,258, beta_0 = 416,269`,
    /// `295,640 B` byte-exact; compatible with `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_grayscale_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraGrayscale12MpZk)
    }

    /// Registered 12 MP zero-knowledge honest-camera 3x3 RGB box-blur profile (`D = 9, L = 4`,
    /// `m_rem = 16384, r_plane = 35, r_rem = 140`, `N_0 = 80,450, beta_0 = 414,409`,
    /// `296,016 B` byte-exact; compatible with `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_boxblur_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraBoxBlur12MpZk)
    }

    /// Registered 12 MP -> 1080p zero-knowledge honest-camera bilinear resize profile
    /// (`D = 2,070,601, L = 21`, `m_rem = 16384, r_plane = 6, r_rem = 126`, `N_0 = 78,322,
    /// beta_0 = 410,856`, `296,272 B` byte-exact; compatible with `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_resize_1080p_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraResize1080p12MpZk)
    }

    /// Registered 3 MP zero-knowledge honest-camera grayscale profile (`D = 100, L = 7`,
    /// `m_rem = 2048, r_plane = 24, r_rem = 168`, `N_0 = 50,650, beta_0 = 282,820`;
    /// compatible with `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_grayscale_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraGrayscale3MpZk)
    }

    /// Registered 3 MP zero-knowledge honest-camera 3x3 RGB box-blur profile (`D = 9, L = 4`,
    /// `m_rem = 4096, r_plane = 36, r_rem = 144`, `N_0 = 51,098, beta_0 = 276,789`;
    /// compatible with `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_boxblur_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraBoxBlur3MpZk)
    }

    /// Registered 3 MP -> 1024x768 zero-knowledge honest-camera bilinear resize profile
    /// (`D = 784,641, L = 20`, `m_rem = 4096, r_plane = 9, r_rem = 180`, `N_0 = 56,578,
    /// beta_0 = 287,935`; compatible with `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_resize_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraResize3MpZk)
    }

    /// Registered 30 MP honest-camera 2x2 downscale profile (`D = 4, L = 2`, `m_rem = 8192,
    /// r_plane = 43, r_rem = 86`, `N_0 = 67,856, beta_0 = 456,010`, `142,508 B` simultaneous;
    /// compatible with `CameraProfile::hc_30mp`).
    pub fn hc_downscale2x_30mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraDownscale2x30Mp)
    }

    /// Registered 12 MP honest-camera 2x2 downscale profile (`D = 4, L = 2`, `m_rem = 4096,
    /// r_plane = 35, r_rem = 70`, `N_0 = 44,688, beta_0 = 335,452`, `141,164 B` simultaneous;
    /// compatible with `CameraProfile::hc_12mp`).
    pub fn hc_downscale2x_12mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraDownscale2x12Mp)
    }

    /// Registered 3 MP honest-camera 2x2 downscale profile (`D = 4, L = 2`, `m_rem = 2048,
    /// r_plane = 18, r_rem = 36`, `N_0 = 30,048, beta_0 = 214,392`, `139,820 B` simultaneous;
    /// compatible with `CameraProfile::hc_3mp`).
    pub fn hc_downscale2x_3mp() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraDownscale2x3Mp)
    }

    /// Registered 30 MP zero-knowledge honest-camera 2x2 downscale profile (`D = 4, L = 2`,
    /// `m_rem = 8192, r_plane = 43, r_rem = 86`, `N_0 = 68,402, beta_0 = 594,017`,
    /// `ell_norm_0 = 23`, `295,424 B` byte-exact; compatible with `CameraProfile::hc_cam_30mp_zk`).
    pub fn hc_downscale2x_30mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraDownscale2x30MpZk)
    }

    /// Registered 12 MP zero-knowledge honest-camera 2x2 downscale profile (`D = 4, L = 2`,
    /// `m_rem = 4096, r_plane = 35, r_rem = 70`, `N_0 = 45,226, beta_0 = 395,324`,
    /// `ell_norm_0 = 22`, `294,568 B` byte-exact; compatible with `CameraProfile::hc_cam_12mp_zk`).
    pub fn hc_downscale2x_12mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraDownscale2x12MpZk)
    }

    /// Registered 3 MP zero-knowledge honest-camera 2x2 downscale profile (`D = 4, L = 2`,
    /// `m_rem = 2048, r_plane = 18, r_rem = 36`, `N_0 = 30,578, beta_0 = 241,464`,
    /// `ell_norm_0 = 21`, `293,808 B` byte-exact; compatible with `CameraProfile::hc_cam_3mp_zk`).
    pub fn hc_downscale2x_3mp_zk() -> Self {
        Self::registered_from_design(ProfileId::HonestCameraDownscale2x3MpZk)
    }

    /// Non-production test-only edit profile bound to a caller-supplied `CameraProfile`.
    /// Returns `ProfileId::InsecureTestOnly`, which is never registered and is unconditionally
    /// rejected by `verify_edit_compressed`.
    #[allow(clippy::too_many_arguments)]
    pub fn insecure_test_edit_profile_for_camera(
        camera: CameraProfile,
        desc: &EditDesc,
        edit_seed: [u8; 32],
        kappa_rem: usize,
        kappa_brem: usize,
        level_ranks: &[(usize, usize, usize)],
        r_term: usize,
        kappa_term: usize,
    ) -> Self {
        assert!(desc.is_valid(), "invalid EditDesc for test profile");
        let seed_dw = derive_matrix_seed_ntt(&edit_seed, 0, b"ed_Dw");

        let (params_rem, r_plane, l_planes, root_cfg) = if desc.divisor() > 1 {
            let m_w = desc.output_len().unwrap();
            let l_planes = overlap_weights(desc.divisor()).len();
            let seed_arem = derive_matrix_seed_ntt(&edit_seed, 0, b"ed_Arem");
            let seed_brem = derive_matrix_seed_ntt(&edit_seed, 0, b"ed_Brem");
            let seed_drem = derive_matrix_seed_ntt(&edit_seed, 0, b"ed_Drem");
            let (mut pr, r_plane) =
                default_rem_params(m_w, desc.divisor(), kappa_rem, kappa_brem, seed_arem, seed_brem);
            let (beta_sq, linf_cap) = lane_honest_bounds(pr.m, pr.r, 1);
            pr.beta_sq = beta_sq;
            pr.linf_cap = linf_cap;
            let cfg = EditRootConfig::for_params(
                &camera.params,
                DEFAULT_KAPPA_DW,
                seed_dw,
                CROP_Z_SPLIT_BASE,
                Some((&pr, DEFAULT_KAPPA_DREM, seed_drem, REM_Z_SPLIT_BASE)),
            );
            (Some(pr), r_plane, l_planes, cfg)
        } else {
            let cfg = EditRootConfig::for_params(
                &camera.params,
                DEFAULT_KAPPA_DW,
                seed_dw,
                CROP_Z_SPLIT_BASE,
                None,
            );
            (None, 0, 0, cfg)
        };

        let n_0 = checked_edit_root_witness_len(
            camera.params.kappa,
            camera.params.r,
            camera.params.m,
            params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
        )
        .expect("test edit witness length overflow");
        let schedule = Schedule::insecure_test_schedule_with_ranks(
            n_0,
            root_cfg.beta_0,
            &edit_seed,
            level_ranks,
            r_term,
            kappa_term,
        );
        Self::from_parts(
            ProfileId::InsecureTestOnly,
            EditKind::from_desc(desc),
            camera,
            edit_seed,
            params_rem,
            r_plane,
            l_planes,
            root_cfg,
            schedule,
        )
    }

    /// Non-production test-only edit profile builder with caller-supplied ranks and greedy
    /// shrinking schedule. Returns `ProfileId::InsecureTestOnly`.
    #[allow(clippy::too_many_arguments)]
    pub fn insecure_test_edit_profile(
        desc: &EditDesc,
        pp_seed: [u8; 32],
        kappa_v: usize,
        kappa_bv: usize,
        kappa_rem: usize,
        kappa_brem: usize,
        max_levels: usize,
    ) -> Self {
        let camera = CameraProfile::insecure_test_for_edit(desc, pp_seed, kappa_v, kappa_bv);
        let level_ranks = vec![(4usize, 3usize, 3usize); max_levels];
        Self::insecure_test_edit_profile_for_camera(
            camera,
            desc,
            pp_seed,
            kappa_rem,
            kappa_brem,
            &level_ranks,
            5,
            4,
        )
    }

    /// Non-production test-only zero-knowledge crop edit profile builder (`ProfileId::InsecureTestOnly`,
    /// `zk = true`) with small ranks for fast unit and statistical tests.
    ///
    /// Does NOT target 128-bit lattice security; unconditionally rejected by `verify_edit_compressed`.
    #[allow(clippy::too_many_arguments)]
    pub fn insecure_test_crop_zk_profile(
        desc: &EditDesc,
        pp_seed: [u8; 32],
        kappa_v: usize,
        kappa_bv: usize,
        kappa_dw: usize,
        kappa_alg: usize,
        r_sched: [usize; 6],
        level_ranks: [(usize, usize, usize); 6],
        kappa_term: usize,
        kappa_mu: usize,
    ) -> Self {
        assert!(
            matches!(desc, EditDesc::Crop { .. }) && desc.is_valid(),
            "insecure_test_crop_zk_profile requires a valid Crop EditDesc"
        );
        let camera = CameraProfile::insecure_test_for_edit_zk(desc, pp_seed, kappa_v, kappa_bv);
        let root_cfg = EditRootConfig::for_crop_zk(
            &camera.params,
            &pp_seed,
            kappa_dw,
            kappa_alg,
            CROP_Z_SPLIT_BASE,
        );
        let layout = ZkCropRootLayout::from_config(&camera.params, &root_cfg)
            .expect("invalid test ZK crop root layout");
        let schedule = Schedule::insecure_zk_6level_test_schedule(
            layout.num_vars,
            root_cfg.beta_0,
            &pp_seed,
            r_sched,
            level_ranks,
            kappa_term,
            kappa_mu,
        );
        Self::from_parts(
            ProfileId::InsecureTestOnly,
            EditKind::Crop,
            camera,
            pp_seed,
            None,
            0,
            0,
            root_cfg,
            schedule,
        )
    }

    /// Non-production test-only zero-knowledge edit profile builder (`ProfileId::InsecureTestOnly`,
    /// `zk = true`) supporting any canonical edit kind (`Crop`, `Redact`, `CropRedact`, `Grayscale`,
    /// `BoxBlur`, `Resize`) with small ranks for fast unit and statistical tests.
    ///
    /// Does NOT target 128-bit lattice security; unconditionally rejected by `verify_edit_compressed`.
    #[allow(clippy::too_many_arguments)]
    pub fn insecure_test_edit_zk_profile(
        desc: &EditDesc,
        pp_seed: [u8; 32],
        kappa_v: usize,
        kappa_bv: usize,
        kappa_dw: usize,
        kappa_alg: usize,
        kappa_rem: usize,
        kappa_brem: usize,
        kappa_drem: usize,
        r_sched: [usize; 6],
        level_ranks: [(usize, usize, usize); 6],
        kappa_term: usize,
        kappa_mu: usize,
    ) -> Self {
        assert!(desc.is_valid(), "insecure_test_edit_zk_profile requires a valid EditDesc");
        let camera = CameraProfile::insecure_test_for_edit_zk(desc, pp_seed, kappa_v, kappa_bv);
        let (params_rem, r_plane, l_planes, root_cfg) = if desc.divisor() > 1 {
            let m_w = desc.output_len().unwrap();
            let l_planes = overlap_weights(desc.divisor()).len();
            let seed_arem = derive_matrix_seed_ntt(&pp_seed, 0, b"ed_Arem");
            let seed_brem = derive_matrix_seed_ntt(&pp_seed, 0, b"ed_Brem");
            let (mut pr, r_plane) = default_rem_params(
                m_w,
                desc.divisor(),
                kappa_rem,
                kappa_brem,
                seed_arem,
                seed_brem,
            );
            let (beta_sq, linf_cap) = lane_honest_bounds(pr.m, pr.r, 1);
            pr.beta_sq = beta_sq;
            pr.linf_cap = linf_cap;
            let cfg = EditRootConfig::for_edit_zk(
                &camera.params,
                &pp_seed,
                kappa_dw,
                kappa_alg,
                CROP_Z_SPLIT_BASE,
                Some((&pr, r_plane, l_planes, kappa_drem, REM_Z_SPLIT_BASE)),
                None,
            );
            (Some(pr), r_plane, l_planes, cfg)
        } else {
            let cfg = EditRootConfig::for_edit_zk(
                &camera.params,
                &pp_seed,
                kappa_dw,
                kappa_alg,
                CROP_Z_SPLIT_BASE,
                None,
                None,
            );
            (None, 0, 0, cfg)
        };
        let layout = ZkEditRootLayout::from_config(
            &camera.params,
            params_rem.as_ref(),
            r_plane,
            l_planes,
            &root_cfg,
        )
        .expect("invalid test ZK edit root layout");
        let schedule = Schedule::insecure_zk_6level_test_schedule(
            layout.num_vars,
            root_cfg.beta_0,
            &pp_seed,
            r_sched,
            level_ranks,
            kappa_term,
            kappa_mu,
        );
        Self::from_parts(
            ProfileId::InsecureTestOnly,
            EditKind::from_desc(desc),
            camera,
            pp_seed,
            params_rem,
            r_plane,
            l_planes,
            root_cfg,
            schedule,
        )
    }

    /// Returns `true` iff `self` is trusted: it exactly matches a production edit profile in the
    /// registry, or it is the canonical derived profile for its own `(camera, edit family,
    /// remainder layout)` under a trusted camera profile.
    pub fn is_registered(&self) -> bool {
        match self.id {
            ProfileId::DerivedEdit | ProfileId::DerivedEditZk => {
                (self.id == ProfileId::DerivedEditZk) == self.camera.zk
                    && crate::profile_builder::derived_edit_profile(
                        &self.camera,
                        self.edit_kind,
                        self.rem_layout(),
                    )
                    .as_ref()
                        == Some(self)
            }
            _ => registered_edit_profile(self.id).as_ref() == Some(self),
        }
    }

    /// Remainder bit-plane layout `(m_rem, r_plane, l_planes)`, or `None` for divisor-1 edits.
    pub fn rem_layout(&self) -> Option<crate::profile_builder::RemLayout> {
        self.params_rem.as_ref().map(|pr| crate::profile_builder::RemLayout {
            m_rem: pr.m,
            r_plane: self.r_plane,
            l_planes: self.l_planes,
        })
    }

    /// Validate structural consistency of `self` and its compatible `camera` profile, canonical
    /// digests, edit-family match, checked size caps, and admissibility of `desc`.
    pub fn validate(&self, desc: &EditDesc) -> bool {
        if !self.camera.validate() {
            return false;
        }
        let is_zk = self.is_zk();
        if self.camera.zk != is_zk || self.schedule.zk != is_zk {
            return false;
        }
        let expected_digest = Self::compute_digest(
            self.id,
            self.edit_kind,
            self.camera.id,
            &self.camera.camera_digest,
            &self.edit_seed,
            self.params_rem.as_ref(),
            self.r_plane,
            self.l_planes,
            &self.root_cfg,
            &self.schedule,
        );
        if self.edit_digest != expected_digest || EditKind::from_desc(desc) != self.edit_kind {
            return false;
        }
        let pv = &self.camera.params;
        let Some((ell_v, ell_w)) = validate_compressed_edit_geometry(
            pv,
            self.params_rem.as_ref(),
            self.r_plane,
            self.l_planes,
            desc,
        ) else {
            return false;
        };
        if pv.kappa > MAX_LEVEL_RANK
            || pv.kappa2 > MAX_LEVEL_RANK
            || self.root_cfg.kappa_dw == 0
            || self.root_cfg.kappa_dw > MAX_LEVEL_RANK
            || !(2..=65536).contains(&self.root_cfg.split_base_v)
            || self.root_cfg.beta_0 == 0
        {
            return false;
        }
        match (&self.params_rem, self.root_cfg.rem) {
            (Some(pr), Some(rc)) => {
                if pr.kappa > MAX_LEVEL_RANK
                    || pr.kappa2 > MAX_LEVEL_RANK
                    || rc.kappa_drem == 0
                    || rc.kappa_drem > MAX_LEVEL_RANK
                    || !(2..=65536).contains(&rc.split_base)
                {
                    return false;
                }
            }
            (None, None) => {}
            _ => return false,
        }
        let n_0 = if is_zk {
            if self.camera.seed_b_blind.is_none() || !self.schedule.is_valid_zk() {
                return false;
            }
            let Some(layout) = ZkEditRootLayout::from_config(
                pv,
                self.params_rem.as_ref(),
                self.r_plane,
                self.l_planes,
                &self.root_cfg,
            ) else {
                return false;
            };
            if layout.ell_v != ell_v {
                return false;
            }
            if let Some(rl) = layout.rem {
                if rl.ell_w != ell_w {
                    return false;
                }
            }
            layout.num_vars
        } else {
            if self.root_cfg.zk_cfg.is_some()
                || self.schedule.terminal_mode != TerminalMode::Simultaneous
                || self.schedule.levels.len() > MAX_FOLD_LEVELS
                || !self.schedule.levels.iter().all(|l| !l.zk && l.is_valid())
                || !self.schedule.terminal.is_valid()
            {
                return false;
            }
            let Some(n0) = checked_edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                self.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            ) else {
                return false;
            };
            n0
        };
        let rem_dims = self.params_rem.as_ref().map(|pr| (pr.kappa2, self.l_planes));
        if checked_expected_compressed_edit_size(
            ell_v,
            ell_w,
            &self.root_cfg,
            rem_dims,
            n_0,
            &self.schedule,
        )
        .is_none()
        {
            return false;
        }
        if matches!(self.id, ProfileId::DerivedEdit | ProfileId::DerivedEditZk) {
            // A derived profile is a function of the public statement: its remainder layout (and,
            // for a derived camera, the camera layout) must be the rule's choice for `desc`.
            if crate::profile_builder::canonical_rem_layout(&self.camera, desc)
                != Some(self.rem_layout())
            {
                return false;
            }
        }
        if matches!(
            self.camera.id,
            CameraProfileId::DerivedCamera | CameraProfileId::DerivedCameraZk
        ) {
            let layout = desc.input_len().and_then(crate::profile_builder::camera_layout_for_input);
            if layout != Some((self.camera.params.m, self.camera.params.r)) {
                return false;
            }
        }
        self.id == ProfileId::InsecureTestOnly || (self.camera.is_registered() && self.is_registered())
    }

    /// Validate that both `self` and `self.camera` are in the trusted production registries AND
    /// admit `desc`.
    pub fn validate_registered(&self, desc: &EditDesc) -> bool {
        self.camera.is_registered() && self.is_registered() && self.validate(desc)
    }

    /// Expected serialized proof size breakdown for any edit admitted by this profile.
    pub fn expected_proof_size(&self, desc: &EditDesc) -> Option<CompressedEditProofSize> {
        let pv = &self.camera.params;
        let (ell_v, ell_w) = validate_compressed_edit_geometry(
            pv,
            self.params_rem.as_ref(),
            self.r_plane,
            self.l_planes,
            desc,
        )?;
        let n_0 = if self.is_zk() {
            ZkEditRootLayout::from_config(
                pv,
                self.params_rem.as_ref(),
                self.r_plane,
                self.l_planes,
                &self.root_cfg,
            )?
            .num_vars
        } else {
            checked_edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                self.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            )?
        };
        let rem_dims = self.params_rem.as_ref().map(|pr| (pr.kappa2, self.l_planes));
        checked_expected_compressed_edit_size(
            ell_v,
            ell_w,
            &self.root_cfg,
            rem_dims,
            n_0,
            &self.schedule,
        )
    }
}

/// Look up a trusted production edit profile by [`ProfileId`].
///
/// Returns `None` for any unregistered identifier (including [`ProfileId::InsecureTestOnly`]).
pub fn registered_edit_profile(id: ProfileId) -> Option<EditProfile> {
    match id {
        ProfileId::HonestCameraCrop30Mp => Some(EditProfile::hc_crop_30mp()),
        ProfileId::HonestCameraCrop12Mp => Some(EditProfile::hc_crop_12mp()),
        ProfileId::HonestCameraCrop3Mp => Some(EditProfile::hc_crop_3mp()),
        ProfileId::HonestCameraGrayscale30Mp => Some(EditProfile::hc_grayscale_30mp()),
        ProfileId::HonestCameraBoxBlur30Mp => Some(EditProfile::hc_boxblur_30mp()),
        ProfileId::HonestCameraResize1080p30Mp => Some(EditProfile::hc_resize_1080p_30mp()),
        ProfileId::HonestCameraGrayscale12Mp => Some(EditProfile::hc_grayscale_12mp()),
        ProfileId::HonestCameraBoxBlur12Mp => Some(EditProfile::hc_boxblur_12mp()),
        ProfileId::HonestCameraResize1080p12Mp => Some(EditProfile::hc_resize_1080p_12mp()),
        ProfileId::HonestCameraGrayscale3Mp => Some(EditProfile::hc_grayscale_3mp()),
        ProfileId::HonestCameraBoxBlur3Mp => Some(EditProfile::hc_boxblur_3mp()),
        ProfileId::HonestCameraResize3Mp => Some(EditProfile::hc_resize_3mp()),
        ProfileId::HonestCameraRedact30Mp => Some(EditProfile::hc_redact_30mp()),
        ProfileId::HonestCameraRedact12Mp => Some(EditProfile::hc_redact_12mp()),
        ProfileId::HonestCameraRedact3Mp => Some(EditProfile::hc_redact_3mp()),
        ProfileId::HonestCameraCropRedact30Mp => Some(EditProfile::hc_crop_redact_30mp()),
        ProfileId::HonestCameraCropRedact12Mp => Some(EditProfile::hc_crop_redact_12mp()),
        ProfileId::HonestCameraCropRedact3Mp => Some(EditProfile::hc_crop_redact_3mp()),
        ProfileId::HonestCameraCrop30MpZk => Some(EditProfile::hc_crop_30mp_zk()),
        ProfileId::HonestCameraCrop12MpZk => Some(EditProfile::hc_crop_12mp_zk()),
        ProfileId::HonestCameraCrop3MpZk => Some(EditProfile::hc_crop_3mp_zk()),
        ProfileId::HonestCameraGrayscale30MpZk => Some(EditProfile::hc_grayscale_30mp_zk()),
        ProfileId::HonestCameraBoxBlur30MpZk => Some(EditProfile::hc_boxblur_30mp_zk()),
        ProfileId::HonestCameraResize1080p30MpZk => Some(EditProfile::hc_resize_1080p_30mp_zk()),
        ProfileId::HonestCameraGrayscale12MpZk => Some(EditProfile::hc_grayscale_12mp_zk()),
        ProfileId::HonestCameraBoxBlur12MpZk => Some(EditProfile::hc_boxblur_12mp_zk()),
        ProfileId::HonestCameraResize1080p12MpZk => Some(EditProfile::hc_resize_1080p_12mp_zk()),
        ProfileId::HonestCameraGrayscale3MpZk => Some(EditProfile::hc_grayscale_3mp_zk()),
        ProfileId::HonestCameraBoxBlur3MpZk => Some(EditProfile::hc_boxblur_3mp_zk()),
        ProfileId::HonestCameraResize3MpZk => Some(EditProfile::hc_resize_3mp_zk()),
        ProfileId::HonestCameraRedact30MpZk => Some(EditProfile::hc_redact_30mp_zk()),
        ProfileId::HonestCameraRedact12MpZk => Some(EditProfile::hc_redact_12mp_zk()),
        ProfileId::HonestCameraRedact3MpZk => Some(EditProfile::hc_redact_3mp_zk()),
        ProfileId::HonestCameraCropRedact30MpZk => Some(EditProfile::hc_crop_redact_30mp_zk()),
        ProfileId::HonestCameraCropRedact12MpZk => Some(EditProfile::hc_crop_redact_12mp_zk()),
        ProfileId::HonestCameraCropRedact3MpZk => Some(EditProfile::hc_crop_redact_3mp_zk()),
        ProfileId::HonestCameraDownscale2x30Mp => Some(EditProfile::hc_downscale2x_30mp()),
        ProfileId::HonestCameraDownscale2x12Mp => Some(EditProfile::hc_downscale2x_12mp()),
        ProfileId::HonestCameraDownscale2x3Mp => Some(EditProfile::hc_downscale2x_3mp()),
        ProfileId::HonestCameraDownscale2x30MpZk => Some(EditProfile::hc_downscale2x_30mp_zk()),
        ProfileId::HonestCameraDownscale2x12MpZk => Some(EditProfile::hc_downscale2x_12mp_zk()),
        ProfileId::HonestCameraDownscale2x3MpZk => Some(EditProfile::hc_downscale2x_3mp_zk()),
        ProfileId::DerivedEdit | ProfileId::DerivedEditZk | ProfileId::InsecureTestOnly => None,
    }
}

/// Look up a trusted production edit profile by its canonical 32-byte `edit_digest`.
pub fn registered_edit_profile_by_digest(edit_digest: &[u8; 32]) -> Option<EditProfile> {
    for &id in REGISTERED_EDIT_PROFILE_IDS {
        if let Some(p) = registered_edit_profile(id) {
            if &p.edit_digest == edit_digest {
                return Some(p);
            }
        }
    }
    None
}

/// Select the registered production edit profile compatible with `camera_id` for `desc`.
pub fn select_registered_edit_profile_for_camera(
    camera_id: CameraProfileId,
    desc: &EditDesc,
) -> Option<EditProfile> {
    if !desc.is_valid() {
        return None;
    }
    let id = match (camera_id, desc) {
        (CameraProfileId::HonestCamera3Mp, EditDesc::Crop { .. }) => ProfileId::HonestCameraCrop3Mp,
        (CameraProfileId::HonestCamera3Mp, EditDesc::Grayscale { .. }) => {
            ProfileId::HonestCameraGrayscale3Mp
        }
        (CameraProfileId::HonestCamera3Mp, EditDesc::BoxBlur { .. }) => {
            ProfileId::HonestCameraBoxBlur3Mp
        }
        (CameraProfileId::HonestCamera3Mp, EditDesc::Resize { .. }) => {
            ProfileId::HonestCameraResize3Mp
        }
        (CameraProfileId::HonestCamera3Mp, EditDesc::Redact { .. }) => {
            ProfileId::HonestCameraRedact3Mp
        }
        (CameraProfileId::HonestCamera3Mp, EditDesc::CropRedact { .. }) => {
            ProfileId::HonestCameraCropRedact3Mp
        }
        (CameraProfileId::HonestCamera3Mp, EditDesc::Downscale2x { .. }) => {
            ProfileId::HonestCameraDownscale2x3Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::Crop { .. }) => {
            ProfileId::HonestCameraCrop12Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::Grayscale { .. }) => {
            ProfileId::HonestCameraGrayscale12Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::BoxBlur { .. }) => {
            ProfileId::HonestCameraBoxBlur12Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::Resize { .. }) => {
            ProfileId::HonestCameraResize1080p12Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::Redact { .. }) => {
            ProfileId::HonestCameraRedact12Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::CropRedact { .. }) => {
            ProfileId::HonestCameraCropRedact12Mp
        }
        (CameraProfileId::HonestCamera12Mp, EditDesc::Downscale2x { .. }) => {
            ProfileId::HonestCameraDownscale2x12Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::Crop { .. }) => {
            ProfileId::HonestCameraCrop30Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::Grayscale { .. }) => {
            ProfileId::HonestCameraGrayscale30Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::BoxBlur { .. }) => {
            ProfileId::HonestCameraBoxBlur30Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::Resize { .. }) => {
            ProfileId::HonestCameraResize1080p30Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::Redact { .. }) => {
            ProfileId::HonestCameraRedact30Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::CropRedact { .. }) => {
            ProfileId::HonestCameraCropRedact30Mp
        }
        (CameraProfileId::HonestCamera30Mp, EditDesc::Downscale2x { .. }) => {
            ProfileId::HonestCameraDownscale2x30Mp
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::Crop { .. }) => {
            ProfileId::HonestCameraCrop3MpZk
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::Grayscale { .. }) => {
            ProfileId::HonestCameraGrayscale3MpZk
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::BoxBlur { .. }) => {
            ProfileId::HonestCameraBoxBlur3MpZk
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::Resize { .. }) => {
            ProfileId::HonestCameraResize3MpZk
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::Redact { .. }) => {
            ProfileId::HonestCameraRedact3MpZk
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::CropRedact { .. }) => {
            ProfileId::HonestCameraCropRedact3MpZk
        }
        (CameraProfileId::HonestCamera3MpZk, EditDesc::Downscale2x { .. }) => {
            ProfileId::HonestCameraDownscale2x3MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::Crop { .. }) => {
            ProfileId::HonestCameraCrop12MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::Grayscale { .. }) => {
            ProfileId::HonestCameraGrayscale12MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::BoxBlur { .. }) => {
            ProfileId::HonestCameraBoxBlur12MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::Resize { .. }) => {
            ProfileId::HonestCameraResize1080p12MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::Redact { .. }) => {
            ProfileId::HonestCameraRedact12MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::CropRedact { .. }) => {
            ProfileId::HonestCameraCropRedact12MpZk
        }
        (CameraProfileId::HonestCamera12MpZk, EditDesc::Downscale2x { .. }) => {
            ProfileId::HonestCameraDownscale2x12MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::Crop { .. }) => {
            ProfileId::HonestCameraCrop30MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::Grayscale { .. }) => {
            ProfileId::HonestCameraGrayscale30MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::BoxBlur { .. }) => {
            ProfileId::HonestCameraBoxBlur30MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::Resize { .. }) => {
            ProfileId::HonestCameraResize1080p30MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::Redact { .. }) => {
            ProfileId::HonestCameraRedact30MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::CropRedact { .. }) => {
            ProfileId::HonestCameraCropRedact30MpZk
        }
        (CameraProfileId::HonestCamera30MpZk, EditDesc::Downscale2x { .. }) => {
            ProfileId::HonestCameraDownscale2x30MpZk
        }
        (CameraProfileId::DerivedCamera, _)
        | (CameraProfileId::DerivedCameraZk, _)
        | (CameraProfileId::InsecureTestOnly, _) => return None,
    };
    let p = registered_edit_profile(id)?;
    if p.validate_registered(desc) { Some(p) } else { None }
}

/// Select the smallest registered production non-ZK edit profile that admits `desc`.
pub fn select_registered_edit_profile(desc: &EditDesc) -> Option<EditProfile> {
    select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera3Mp, desc)
        .or_else(|| select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera12Mp, desc))
        .or_else(|| select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera30Mp, desc))
}

/// Select the smallest registered production zero-knowledge edit profile that admits `desc`.
pub fn select_registered_edit_profile_zk(desc: &EditDesc) -> Option<EditProfile> {
    select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera3MpZk, desc)
        .or_else(|| {
            select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera12MpZk, desc)
        })
        .or_else(|| {
            select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera30MpZk, desc)
        })
}

/// Concrete Module-SIS instance `(name, rank, width, l2_radius)` extracted by the soundness
/// reduction for one commitment matrix of an [`EditProfile`].
#[derive(Clone, Debug, PartialEq)]
pub struct MsisInstance {
    /// Canonical matrix identifier (e.g. `"cam_A0"`, `"cam_Bv"`, `"fold1_A"`, `"term_D|ED"`).
    pub name: String,
    /// Module row rank `kappa` over `R_q = Z_q[X]/(X^64 + 1)`.
    pub rank: usize,
    /// Total ring-column width `m` (including blinding columns on blinded commitments).
    pub width: usize,
    /// Conservative integer-ceiling Euclidean norm bound `R` on extracted nonzero kernel vectors.
    pub l2_radius: f64,
}

/// Core-SVP BKZ block-size and cost estimate matching `tools/msis_estimate.py` (CN11 + ADPS16).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsisCoreSvpEstimate {
    /// Minimal BKZ block size `b >= 51` reaching root-Hermite norm `<= l2_radius`.
    pub b: usize,
    /// Optimal scalar sublattice column count `w` in `[max(rank*d + 1, b), cols*d]`.
    pub w: usize,
    /// Classical Core-SVP exponent `0.292 * b`.
    pub classical_bits: f64,
    /// Quantum Core-SVP exponent `0.265 * b`.
    pub quantum_bits: f64,
}

/// High-precision `log2(P)` for the Zkd prime `P = 2^64 - 2^32 - 31`.
#[inline]
pub fn msis_modulus_log2() -> f64 {
    debug_assert_eq!(crate::field::P, 18_446_744_069_414_584_289u64);
    64.0 + (-(((1u64 << 32) + 31) as f64) / 2.0f64.powi(64)).ln_1p() / std::f64::consts::LN_2
}

/// Exact Rust port of `tools/msis_estimate.py`'s CN11 + ADPS16 Core-SVP heuristic.
///
/// Passing `cols = None` assumes unlimited ring columns (the strictly conservative lower bound on
/// `b`). Returns `None` if parameters are invalid, trivial (`log_beta >= logq`), `b <= 50`, or
/// unreachable up to `b = 100_000`.
pub fn estimate_msis_core_svp(
    rank: usize,
    d: usize,
    logq: f64,
    log_beta: f64,
    cols: Option<usize>,
) -> Option<MsisCoreSvpEstimate> {
    fn logdelta(b: usize) -> f64 {
        let bf = b as f64;
        let pi = std::f64::consts::PI;
        let e = std::f64::consts::E;
        ((pi * bf).ln() / bf + (bf / (2.0 * pi * e)).ln())
            / (2.0 * (bf - 1.0) * std::f64::consts::LN_2)
    }

    let rows = rank.checked_mul(d)?;
    if rank == 0 || d == 0 || !logq.is_finite() || logq <= 0.0 || !log_beta.is_finite() {
        return None;
    }
    if log_beta >= logq {
        return None;
    }
    let maxw = match cols {
        Some(c) => Some(c.checked_mul(d)?),
        None => None,
    };
    if maxw.is_some_and(|mw| mw < 50 || mw <= rows) {
        return None;
    }
    let limit = maxw.map_or(100_000, |mw| mw.min(100_000));
    for b in 50..=limit {
        let ld = logdelta(b);
        let ideal = ((rows as f64) * logq / ld).sqrt();
        let lower = (rows + 1).max(b);
        if maxw.is_some_and(|mw| lower > mw) {
            break;
        }
        let mut w0 = ideal.max(lower as f64);
        if let Some(mw) = maxw {
            w0 = w0.min(mw as f64);
        }
        let mut w_lo = (w0.floor() as usize).max(lower);
        let mut w_hi = (w0.ceil() as usize).max(lower);
        if let Some(mw) = maxw {
            w_lo = w_lo.min(mw);
            w_hi = w_hi.min(mw);
        }
        let norm_lo = ld * (w_lo as f64) + (rows as f64) * logq / (w_lo as f64);
        let norm_hi = ld * (w_hi as f64) + (rows as f64) * logq / (w_hi as f64);
        let (w, norm) = if norm_lo <= norm_hi {
            (w_lo, norm_lo)
        } else {
            (w_hi, norm_hi)
        };
        if norm <= log_beta {
            if b == 50 {
                return None;
            }
            return Some(MsisCoreSvpEstimate {
                b,
                w,
                classical_bits: 0.292 * (b as f64),
                quantum_bits: 0.265 * (b as f64),
            });
        }
        if (b as f64) * ld > log_beta {
            return None;
        }
    }
    None
}

impl EditProfile {
    /// Collect every Module-SIS commitment instance (`cam_*`, `ed_*`, `fold*`, `term_*`) and its
    /// proven extraction `l2` radius for this profile (supporting both ZK and non-ZK modes).
    pub fn msis_instances(&self) -> Vec<MsisInstance> {
        let op = crate::challenge::CHALLENGE_OP_NORM_MAX as f64;
        let pv = self.params_v();
        let cfg = &self.root_cfg;
        let mut matrices = Vec::new();

        if self.is_zk() {
            let zc = cfg.zk_cfg.as_ref().expect("ZK profile must define zk_cfg");
            let layout = ZkEditRootLayout::from_config(
                pv,
                self.params_rem.as_ref(),
                self.r_plane,
                self.l_planes,
                cfg,
            )
            .expect("valid ZK edit root layout");
            let w_0 = cfg.beta_0 as f64;
            // With an uplink DCT block the Level-0 norm is segmented and the camera opening
            // has its own bound.
            let w_cam = zc.dct.as_ref().map_or(w_0, |dc| dc.seg_beta[0] as f64);

            let z_v_ext = (1.0 + (cfg.split_base_v as f64).powi(2)).sqrt() * w_cam;
            let cam_a0_rad =
                (2.0 * z_v_ext + 2.0 * op * 128.0 * ((D * pv.m) as f64).sqrt()).ceil();
            let cam_bv_honest_sq = 64.0
                * (8.0 * (pv.kappa as f64) * (pv.r as f64) * 16_384.0
                    + 4.0 * (layout.m_cam_blind as f64));
            let cam_bv_rad = (w_cam + cam_bv_honest_sq.sqrt()).ceil();
            matrices.push(MsisInstance {
                name: "cam_A0".to_string(),
                rank: pv.kappa,
                width: pv.m,
                l2_radius: cam_a0_rad,
            });
            matrices.push(MsisInstance {
                name: "cam_Bv|Bv_blind".to_string(),
                rank: pv.kappa2,
                width: layout.v_t_len + layout.m_cam_blind,
                l2_radius: cam_bv_rad,
            });

            let root_outer_rad = (2.0 * w_0).ceil();
            matrices.push(MsisInstance {
                name: "ed_Dw|Dw_blind".to_string(),
                rank: cfg.kappa_dw,
                width: layout.v_w_len + layout.m_vw_blind,
                l2_radius: root_outer_rad,
            });
            matrices.push(MsisInstance {
                name: "ed_Dalg|Dalg_blind".to_string(),
                rank: zc.kappa_alg,
                width: layout.m_alg_hat_len + layout.m_alg_blind,
                l2_radius: root_outer_rad,
            });

            if let (Some(pr), Some(rc), Some(rl)) = (&self.params_rem, cfg.rem, layout.rem) {
                let a_rem_rad =
                    (8.0 * op * (1.0 + (rc.split_base as f64).powi(2)).sqrt() * w_0).ceil();
                matrices.push(MsisInstance {
                    name: "ed_Arem".to_string(),
                    rank: pr.kappa,
                    width: pr.m,
                    l2_radius: a_rem_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Brem|Brem_blind".to_string(),
                    rank: pr.kappa2,
                    width: rl.t_len + rl.m_brem_blind,
                    l2_radius: root_outer_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Drem|Drem_blind".to_string(),
                    rank: rc.kappa_drem,
                    width: rl.w_len + rl.m_vrem_blind,
                    l2_radius: root_outer_rad,
                });
            }

            // Internal byte commitment: prover-generated like `u_rem`, so its inner matrix gets
            // the two-sided relaxed radius of a split Stage-1 response.
            if let (Some(bc), Some(bl)) = (zc.w1.as_ref(), layout.w1.as_ref()) {
                let a_rad =
                    (8.0 * op * (1.0 + (bc.split_base as f64).powi(2)).sqrt() * w_0).ceil();
                matrices.push(MsisInstance {
                    name: "ed_Aw1".to_string(),
                    rank: bc.params.kappa,
                    width: bc.params.m,
                    l2_radius: a_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Bw1|Bw1_blind".to_string(),
                    rank: bc.params.kappa2,
                    width: bl.t_len + bl.m_b_blind,
                    l2_radius: root_outer_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Dw1|Dw1_blind".to_string(),
                    rank: bc.kappa_d,
                    width: bl.w_len + bl.m_v_blind,
                    l2_radius: root_outer_rad,
                });
            }

            // Uplink DCT block: the output commitment's ranks are fixed by its profile. No exact
            // opening of `u_1` exists inside Hop 1, so `A_1` is two-sided on the bounds of the
            // response segments, and `[B_1 | B_1,blind]` two-sided on those of `t` and its
            // blinding; the internal commitments use `W_0`.
            if let (Some(dc), Some(dl)) = (zc.dct.as_ref(), layout.dct.as_ref()) {
                use crate::hop1_dct::{SEG_OUT_R, SEG_OUT_TW, SEG_OUT_Z0, SEG_OUT_Z1};
                let (po, pr) = (dc.out, dc.rem);
                let sb = |j: usize| dc.seg_beta[j] as f64;
                let w_tr = sb(SEG_OUT_TW).hypot(sb(SEG_OUT_R));
                matrices.push(MsisInstance {
                    name: "out_A".to_string(),
                    rank: po.kappa,
                    width: po.m,
                    l2_radius: crate::hop2_proof::hop_inner_two_sided_radius(
                        dc.seg_beta[SEG_OUT_Z0],
                        dc.seg_beta[SEG_OUT_Z1],
                        dc.split_base_out,
                    ),
                });
                matrices.push(MsisInstance {
                    name: "out_B|out_B_blind".to_string(),
                    rank: po.kappa2,
                    width: dl.out_t_len + dl.m_out_blind,
                    l2_radius: (2.0 * w_tr).ceil(),
                });
                matrices.push(MsisInstance {
                    name: "ed_Dout|Dout_blind".to_string(),
                    rank: dc.kappa_dout,
                    width: dl.out_w_len + dl.m_vout_blind,
                    l2_radius: root_outer_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Aremd".to_string(),
                    rank: pr.kappa,
                    width: pr.m,
                    l2_radius: (8.0 * op * (1.0 + (dc.split_base_rem as f64).powi(2)).sqrt() * w_0)
                        .ceil(),
                });
                matrices.push(MsisInstance {
                    name: "ed_Bremd|Bremd_blind".to_string(),
                    rank: pr.kappa2,
                    width: dl.rem_t_len + dl.m_brem_blind,
                    l2_radius: root_outer_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Dremd|Dremd_blind".to_string(),
                    rank: dc.kappa_drem,
                    width: dl.rem_w_len + dl.m_vrem_blind,
                    l2_radius: root_outer_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Dalgd|Dalgd_blind".to_string(),
                    rank: dc.kappa_alg,
                    width: dl.m_alg_hat_len + dl.m_alg_blind,
                    l2_radius: root_outer_rad,
                });
            }

            let mut n_cur = layout.num_vars;
            let mut beta_cur = cfg.beta_0;
            for (idx, lvl) in self.schedule.levels.iter().enumerate() {
                let l = idx + 1;
                let lcfg = lvl.zk_config.as_ref().expect("ZK fold level config");
                let lay = lvl.zk_layout(n_cur).expect("ZK fold layout");
                let w_prev = beta_cur as f64;
                let b_out = lvl.beta_out as f64;
                let z_ext = match lvl.split_base {
                    Some(bz) => (1.0 + (bz as f64).powi(2)).sqrt() * b_out,
                    None => b_out,
                };
                let a_rad = (8.0 * op * z_ext)
                    .max(2.0 * z_ext + 4.0 * op * w_prev)
                    .ceil();
                let outer_rad = (2.0 * b_out).ceil();
                matrices.push(MsisInstance {
                    name: format!("fold{l}_A"),
                    rank: lvl.kappa_a,
                    width: lay.m,
                    l2_radius: a_rad,
                });
                matrices.push(MsisInstance {
                    name: format!("fold{l}_B|B_blind"),
                    rank: lvl.kappa_b,
                    width: lay.u1_msg_len + lay.r_b_len,
                    l2_radius: outer_rad,
                });
                if lcfg.separate_u_jl {
                    matrices.push(MsisInstance {
                        name: format!("fold{l}_Bjl|Bjl_blind"),
                        rank: lvl.jl_commit_msis(n_cur).map_or(lvl.kappa_b, |(r, _)| r),
                        width: lay.ujl_msg_len + lay.r_jl_len,
                        l2_radius: lvl.jl_commit_msis(n_cur).map_or(outer_rad, |(_, rad)| rad.ceil()),
                    });
                }
                matrices.push(MsisInstance {
                    name: format!("fold{l}_D|D_blind"),
                    rank: lvl.kappa_d,
                    width: lay.h_hat_len + lay.r_d_len,
                    l2_radius: outer_rad,
                });
                n_cur = lay.num_vars;
                beta_cur = lvl.beta_out;
            }

            let zt = self.schedule.zk_terminal.as_ref().expect("ZK terminal params");
            let term_lay = zt.checked_layout(n_cur).expect("ZK terminal layout");
            let bounds = zt.checked_bounds(n_cur, beta_cur).expect("ZK terminal bounds");
            let a_term_rad = (8.0 * op * (bounds.b_z_s as f64).hypot(bounds.b_z_rt as f64)).ceil();
            let d_term_rad =
                (8.0 * op * (bounds.b_z_mu as f64).hypot(bounds.b_z_rmu as f64)).ceil();
            matrices.push(MsisInstance {
                name: "term_A|E".to_string(),
                rank: zt.kappa_term,
                width: term_lay.m_term + term_lay.m_bt,
                l2_radius: a_term_rad,
            });
            matrices.push(MsisInstance {
                name: "term_D|ED".to_string(),
                rank: zt.kappa_mu,
                width: term_lay.mu_hat_len + term_lay.m_bmu,
                l2_radius: d_term_rad,
            });
        } else {
            let s_jl = (128.0f64 / 27.37f64).sqrt();
            let n_0 = checked_edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                self.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            )
            .expect("valid non-ZK edit root witness len");
            let w_0 = s_jl * (cfg.beta_0 as f64);

            let z_v_ext = (1.0 + (cfg.split_base_v as f64).powi(2)).sqrt() * w_0;
            let cam_a0_rad =
                (2.0 * z_v_ext + 2.0 * op * 128.0 * ((D * pv.m) as f64).sqrt()).ceil();
            let cam_bv_honest_sq = 64.0 * 8.0 * (pv.kappa as f64) * (pv.r as f64) * 16_384.0;
            let cam_bv_rad = (w_0 + cam_bv_honest_sq.sqrt()).ceil();
            matrices.push(MsisInstance {
                name: "cam_A0".to_string(),
                rank: pv.kappa,
                width: pv.m,
                l2_radius: cam_a0_rad,
            });
            matrices.push(MsisInstance {
                name: "cam_Bv".to_string(),
                rank: pv.kappa2,
                width: 8 * pv.kappa * pv.r,
                l2_radius: cam_bv_rad,
            });

            let root_outer_rad = (2.0 * w_0).ceil();
            matrices.push(MsisInstance {
                name: "ed_Dw".to_string(),
                rank: cfg.kappa_dw,
                width: 32 * pv.r,
                l2_radius: root_outer_rad,
            });

            if let (Some(pr), Some(rc)) = (&self.params_rem, cfg.rem) {
                let a_rem_rad =
                    (8.0 * op * (1.0 + (rc.split_base as f64).powi(2)).sqrt() * w_0).ceil();
                matrices.push(MsisInstance {
                    name: "ed_Arem".to_string(),
                    rank: pr.kappa,
                    width: pr.m,
                    l2_radius: a_rem_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Brem".to_string(),
                    rank: pr.kappa2,
                    width: 8 * pr.kappa * pr.r,
                    l2_radius: root_outer_rad,
                });
                matrices.push(MsisInstance {
                    name: "ed_Drem".to_string(),
                    rank: rc.kappa_drem,
                    width: 32 * pr.r,
                    l2_radius: root_outer_rad,
                });
            }

            let mut n_cur = n_0;
            let mut beta_cur = cfg.beta_0;
            for (idx, lvl) in self.schedule.levels.iter().enumerate() {
                let l = idx + 1;
                let m = lvl.chunk_width(n_cur);
                let w_prev = s_jl * (beta_cur as f64);
                let w_l = s_jl * (lvl.beta_out as f64);
                let z_ext = match lvl.split_base {
                    Some(bz) => (1.0 + (bz as f64).powi(2)).sqrt() * w_l,
                    None => w_l,
                };
                let a_rad = (8.0 * op * z_ext)
                    .max(2.0 * z_ext + 4.0 * op * w_prev)
                    .ceil();
                let outer_rad = (2.0 * w_l).ceil();
                matrices.push(MsisInstance {
                    name: format!("fold{l}_A"),
                    rank: lvl.kappa_a,
                    width: m,
                    l2_radius: a_rad,
                });
                matrices.push(MsisInstance {
                    name: format!("fold{l}_B"),
                    rank: lvl.kappa_b,
                    width: lvl.t_hat_len(),
                    l2_radius: outer_rad,
                });
                matrices.push(MsisInstance {
                    name: format!("fold{l}_D"),
                    rank: lvl.kappa_d,
                    width: lvl.h_hat_len(),
                    l2_radius: outer_rad,
                });
                n_cur = lvl.next_witness_len(n_cur);
                beta_cur = lvl.beta_out;
            }

            let term = &self.schedule.terminal;
            let m_term = term.chunk_width(n_cur);
            let w_last = s_jl * (beta_cur as f64);
            let bt2 = term.beta_term_2 as f64;
            let term_rad = (8.0 * op * bt2).max(2.0 * bt2 + 4.0 * op * w_last).ceil();
            matrices.push(MsisInstance {
                name: "term_A".to_string(),
                rank: term.kappa_term,
                width: m_term,
                l2_radius: term_rad,
            });
        }

        matrices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::edit_root_witness_len;

    fn hex32(d: &[u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Every registered edit profile keeps its canonical `edit_digest` (which absorbs the camera
    /// digest, every seed, rank, bound, and schedule constant), so refactoring how profiles are
    /// assembled can never silently change a registered profile.
    #[test]
    fn registered_profile_digests_golden() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        const GOLDEN: &[&str] = &[
            "HonestCameraCrop30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:cfcc344ca7532221b4f0a6285afacbc884f85bd6f769ee6784769f47baf4e15a",
            "HonestCameraCrop12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:0da694a8c10b43b1e877bac25046bd45b7772fe6585f6274820d4adc1a5b9ba0",
            "HonestCameraCrop3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:c72175d0c6361ab861fed434f79dbe7e59ca3f77f7d9f211fd27cd6567ac1d18",
            "HonestCameraGrayscale30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:df79c33cbb62837d78a08d0b911a8959f670fb51478024f79b442af7959ae119",
            "HonestCameraBoxBlur30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:336addd1c0637e6b94e74c35b7cbf56607cabc587ed8ba51946846c43725be16",
            "HonestCameraResize1080p30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:40030afa406616352c99a2ed1a3384bd8acb5e8c399e4cc63f1a2a35c36697da",
            "HonestCameraGrayscale12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:124275c6eb2f02cd8d81481363e2bf4d7389ae99f46f9234eefa12ca7c8a8bf6",
            "HonestCameraBoxBlur12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:f503a01a69c1942ad7de15af7de2eaded0261ea75ca03d4e6dd4ded3b2ac02dd",
            "HonestCameraResize1080p12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:4827c7985bf83cb11aa35f830caa09c44653c3aea9be449d31a3acbaa008733d",
            "HonestCameraGrayscale3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:41d4ff39855403470000edbeb4a924e1d7c87f91ba30b71425d850ee9bfc45bf",
            "HonestCameraBoxBlur3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:ed883afc6d10d2d00dba784184404b6e4ddfac1a674df52006f9608300404d8b",
            "HonestCameraResize3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:07bb7dd69376bd818e604d2bba4435b93cc51293dea4ae95cc2174155e2b0375",
            "HonestCameraRedact30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:7a0b05d4783b0a8e3cdad7d65032b30e488a12c8e6bd33b89f1b37be7a0e9ef8",
            "HonestCameraRedact12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:265f257c81cb8ae0964775d4905e776d98b5352c10f0deaf0e45dcfeec185a0a",
            "HonestCameraRedact3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:669353b93d461d8fdda326316089313cf4aff2ce62d38d6be17cd2fdf8d0a0c5",
            "HonestCameraCropRedact30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:c98ed6da3b3ec6cdb3511295e84c13c41ef1f002a7d164d3bbed8b27054e490a",
            "HonestCameraCropRedact12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:cc3d586669bc15c1c8492c506e476780ab2b0b3a1d1033202993e3f38ca0bd43",
            "HonestCameraCropRedact3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:6ca57120de0377083b26e8efbbf590e546636b402266707f778ec6bf9e9f7f9f",
            "HonestCameraDownscale2x30Mp:dacb2aab12967199e9da845ceb5824f21b463e58a8c35e1f4f66175206d9614a:8b2d77917641947f6e3c7aaca8e1d391596e4ac89f0a81a1db56793c8985bc29",
            "HonestCameraDownscale2x12Mp:d4a9fc8cdc13cbd131cd233eb458bf1f804e08886db237bcf9f356f42212e3ab:e41c1ab295e197d802d131017c2f9ccbd28036d816941805e6304ccb4f185f65",
            "HonestCameraDownscale2x3Mp:805f1f50b78dffe83a3c259aec4a9eb2d4e305da9114b1534ddecb8f11f012f6:a34d1a15384b97c9166513faf3ddc57292c53965203599b8292f7e34faf116ca",
            "HonestCameraCrop30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:0f6bf73dc6a526eaad6bcce26b7fba4e80db4826ecef06b9ba5e839518f2973a",
            "HonestCameraCrop12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:33277cda3938a2c94bd596b9b256bc853f086be73128794cf547a9ac2708d37a",
            "HonestCameraCrop3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:8dcba65a21d958c09e1945c1ea9545ade808d37a40ddf960491f48016c3a2bed",
            "HonestCameraGrayscale30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:5f6dfb1489edd9858f40059be744b052eb553b6cb94fd4d2a0b762b0ddcfa70b",
            "HonestCameraBoxBlur30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:df3edf9b12b61832b9d78b3ca04b7b29b853ccbba7e13b6d35c96a3e52882cec",
            "HonestCameraResize1080p30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:1a6873d7f24353a8302761e44f11109603a9f58a5a390a17018151719e3a6030",
            "HonestCameraGrayscale12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:003ecc70775c346e165d57fd1a4b60ffdc9527bb8a5476c3de3998324301e44f",
            "HonestCameraBoxBlur12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:42d29531c34ad1369b34dd24254d336e5723fd79fdb9d5fc5c3aeb039fafc304",
            "HonestCameraResize1080p12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:6509396ecbab7e636ed7700d5d76b0f52960053b71b939f91825781d25bdef26",
            "HonestCameraGrayscale3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:4261840de97c21373d39aeab9d9ce79f1f9fb238e01083e7810aebeca30c6787",
            "HonestCameraBoxBlur3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:5c590f4ea678de95325bf53623b0a4027bc1ab10bb8761f112a8c27e11363e17",
            "HonestCameraResize3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:1377472941b245b34a9cb62e775ea8971084d8dfef831639f8e78ca5dbb3eaac",
            "HonestCameraRedact30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:d25a10e2d67eb81402ba936dc14f1dfeeeb15ae475eb86b2dff3ab9df93a285f",
            "HonestCameraRedact12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:31c8292b75878af55dc4f1de6843cdc65dc5149f2966b137f2b7ca77911efbf6",
            "HonestCameraRedact3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:1e60d16c2446eaaa36d7531f4b6037dfbdcf10ec311e5afc607a2f6365025cdd",
            "HonestCameraCropRedact30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:d32c88a376be38f1c82bd9195ffcf15af804acfb2b6bf00641b2bd5a3a3f0a4a",
            "HonestCameraCropRedact12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:90dddae413cfe2e5385328107c53ed2c8941a92ab5d51e2a26f55ef3c4e9a9d8",
            "HonestCameraCropRedact3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:7d615c946f19414bc2cf6c2dfa008732429a3cf7dcd814dd56a4ecae3f49809f",
            "HonestCameraDownscale2x30MpZk:6d26b86fcfab34fddf213e7212f78eb9c226965fa613c962650021dd5a149dbd:d58b1e1e8d3a6e010dd0042f689654e1dfbc4efd577227fcef8a8bde6bff36f7",
            "HonestCameraDownscale2x12MpZk:e983f0a88844fb68132df55db11a9e4d9ab8284bed400e6d28e41a7297694bb4:ba496ee86c3e73b95fde8aad52fe617de7904167e674cd74f8d1f0c08abd0379",
            "HonestCameraDownscale2x3MpZk:c761dfe12e65ca7c2c26deb3ca299568177c58e12b4ac67df09b6056eee2bff4:9654166213fc13f7902f6c66f74095f972390ce61211613ece4162d52a0e81c3",
        ];
        let mut got = Vec::new();
        for &id in REGISTERED_EDIT_PROFILE_IDS {
            let p = registered_edit_profile(id).unwrap();
            let line = format!("{id:?}:{}:{}", hex32(&p.camera.camera_digest), hex32(&p.edit_digest));
            eprintln!("PROFILE_DIGEST {line}");
            got.push(line);
        }
        assert_eq!(got.len(), GOLDEN.len());
        for (g, e) in got.iter().zip(GOLDEN) {
            assert_eq!(g, e, "registered profile digest changed");
        }
    }

    #[test]
    fn trusted_camera_registry_invariants_and_rejections() {
        let cam30 = registered_camera_profile(CameraProfileId::HonestCamera30Mp).unwrap();
        let cam12 = registered_camera_profile(CameraProfileId::HonestCamera12Mp).unwrap();
        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp).unwrap();
        assert!(cam30.validate_registered());
        assert!(cam12.validate_registered());
        assert!(cam3.validate_registered());
        assert_ne!(cam30.camera_digest, cam3.camera_digest);
        assert_ne!(cam12.camera_digest, cam30.camera_digest);
        assert_ne!(cam12.camera_digest, cam3.camera_digest);
        assert_eq!(registered_camera_profile_by_digest(&cam30.camera_digest), Some(cam30.clone()));
        assert_eq!(registered_camera_profile_by_digest(&cam12.camera_digest), Some(cam12.clone()));
        assert_eq!(registered_camera_profile_by_digest(&cam3.camera_digest), Some(cam3.clone()));
        assert!(registered_camera_profile(CameraProfileId::InsecureTestOnly).is_none());
        assert_eq!(cam30.commitment_bytes(), 2_560);
        assert_eq!(cam12.commitment_bytes(), 2_560);
        assert_eq!(cam3.commitment_bytes(), 2_560);
        assert_eq!(select_registered_camera_profile(2048 * 1536 * 3), Some(cam3.clone()));
        assert_eq!(select_registered_camera_profile(4000 * 3000 * 3), Some(cam12.clone()));
        assert_eq!(select_registered_camera_profile(6000 * 5000 * 3), Some(cam30.clone()));
        assert!(select_registered_camera_profile(6720 * 4480 * 3).is_none());
        assert!(select_registered_camera_profile(0).is_none());

        // Mutated camera profile seed/digest must be rejected by registry.
        let mut alt_seed = cam30.cam_seed;
        alt_seed[0] ^= 1;
        let alt_cam = CameraProfile::from_parts(
            CameraProfileId::HonestCamera30Mp,
            alt_seed,
            cam30.params.clone(),
            cam30.pixel_format,
        );
        assert!(!alt_cam.is_registered());
        assert!(!alt_cam.validate());

        let mut alt_seed12 = cam12.cam_seed;
        alt_seed12[0] ^= 1;
        let alt_cam12 = CameraProfile::from_parts(
            CameraProfileId::HonestCamera12Mp,
            alt_seed12,
            cam12.params.clone(),
            cam12.pixel_format,
        );
        assert!(!alt_cam12.is_registered());
        assert!(!alt_cam12.validate());

        // Single canonical crop profile descriptor/digest: oversized 6720x4480x3 rejected.
        let p30 = registered_edit_profile(ProfileId::HonestCameraCrop30Mp).unwrap();
        assert_eq!(p30.camera, cam30);
        let too_big = EditDesc::Crop {
            w_in: 6720,
            h_in: 4480,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 3360,
            ch: 2240,
        };
        assert!(!p30.validate_registered(&too_big));
        assert!(select_registered_edit_profile(&too_big).is_none());

        // 12 MP profile must reject 30 MP geometry (> 36,175,872 bytes).
        let p12 = registered_edit_profile(ProfileId::HonestCameraCrop12Mp).unwrap();
        assert_eq!(p12.camera, cam12);
        let desc_30mp = EditDesc::Crop {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            x0: 1488,
            y0: 1248,
            cw: 3008,
            ch: 2512,
        };
        assert!(!p12.validate_registered(&desc_30mp));
    }

    #[test]
    fn trusted_edit_registry_profiles_share_camera_profiles_and_match_sizes() {
        let cam30 = registered_camera_profile(CameraProfileId::HonestCamera30Mp).unwrap();
        let cam12 = registered_camera_profile(CameraProfileId::HonestCamera12Mp).unwrap();
        let cam3 = registered_camera_profile(CameraProfileId::HonestCamera3Mp).unwrap();

        let desc_crop30 = EditDesc::Crop {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            x0: 1488,
            y0: 1248,
            cw: 3008,
            ch: 2512,
        };
        let desc_gray30 = EditDesc::Grayscale { w_in: 6000, h_in: 5000 };
        let desc_blur30 = EditDesc::BoxBlur { w_in: 6000, h_in: 5000, channels: 3 };
        let desc_resize30 = EditDesc::Resize {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            w_out: 1920,
            h_out: 1080,
        };
        let desc_redact30 = EditDesc::redact_mid_grey(6000, 5000, 3, 2048, 1712, 1904, 1584);
        let desc_crop_redact30 = EditDesc::crop_redact_mid_grey(
            6000, 5000, 3, 1488, 1248, 3008, 2512, 560, 464, 1904, 1584,
        );
        let desc_downscale30 = EditDesc::Downscale2x { w_in: 6000, h_in: 5000, channels: 3 };

        let cases_30mp: [(ProfileId, &EditDesc, usize, u64, usize); 7] = [
            (ProfileId::HonestCameraCrop30Mp, &desc_crop30, 38_400, 439_766, 130_476),
            (ProfileId::HonestCameraGrayscale30Mp, &desc_gray30, 102_024, 439_785, 145_452),
            (ProfileId::HonestCameraBoxBlur30Mp, &desc_blur30, 130_080, 436_401, 146_348),
            (ProfileId::HonestCameraResize1080p30Mp, &desc_resize30, 90_320, 425_148, 145_068),
            (ProfileId::HonestCameraRedact30Mp, &desc_redact30, 38_400, 439_766, 130_476),
            (ProfileId::HonestCameraCropRedact30Mp, &desc_crop_redact30, 38_400, 439_766, 130_476),
            (ProfileId::HonestCameraDownscale2x30Mp, &desc_downscale30, 67_856, 416_321, 143_148),
        ];

        for (id, desc, exp_n0, exp_beta0, exp_sim_bytes) in cases_30mp {
            let prof = registered_edit_profile(id).expect("30 MP edit profile must be registered");
            assert!(prof.is_registered());
            // All 30 MP edit profiles MUST share the exact same CameraProfile (A0, Bv, digest).
            assert!(prof.is_compatible_with_camera(&cam30));
            assert!(!prof.is_compatible_with_camera(&cam3));
            assert_eq!(prof.camera.params.seed_a, cam30.params.seed_a);
            assert_eq!(prof.camera.params.seed_b, cam30.params.seed_b);
            assert_eq!(registered_edit_profile_by_digest(&prof.edit_digest), Some(prof.clone()));
            assert_eq!(select_registered_edit_profile(desc), Some(prof.clone()));
            assert_eq!(
                select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera30Mp, desc),
                Some(prof.clone())
            );
            assert!(prof.validate_registered(desc));
            assert_eq!(prof.root_cfg.beta_0, exp_beta0);
            let n0 = edit_root_witness_len(
                prof.camera.params.kappa,
                prof.camera.params.r,
                prof.camera.params.m,
                prof.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            );
            assert_eq!(n0, exp_n0);
            let sz_sim = prof.expected_proof_size(desc).unwrap();
            assert_eq!(sz_sim.total_bytes, exp_sim_bytes);
        }

        // All 3 MP edit profiles MUST share CameraProfile::hc_3mp identically.
        let desc_crop3 = EditDesc::Crop {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            x0: 512,
            y0: 384,
            cw: 1024,
            ch: 768,
        };
        let desc_gray3 = EditDesc::Grayscale { w_in: 2048, h_in: 1536 };
        let desc_blur3 = EditDesc::BoxBlur { w_in: 2048, h_in: 1536, channels: 3 };
        let desc_resize3 = EditDesc::Resize {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            w_out: 1024,
            h_out: 768,
        };
        let desc_redact3 = EditDesc::redact_mid_grey(2048, 1536, 3, 704, 528, 640, 480);
        let desc_crop_redact3 = EditDesc::crop_redact_mid_grey(
            2048, 1536, 3, 512, 384, 1024, 768, 192, 144, 640, 480,
        );
        let desc_downscale3 = EditDesc::Downscale2x { w_in: 2048, h_in: 1536, channels: 3 };
        let cases_3mp: [(ProfileId, &EditDesc, usize, u64); 7] = [
            (ProfileId::HonestCameraCrop3Mp, &desc_crop3, 20_480, 200_149),
            (ProfileId::HonestCameraGrayscale3Mp, &desc_gray3, 50_112, 259_037),
            (ProfileId::HonestCameraBoxBlur3Mp, &desc_blur3, 50_560, 252_008),
            (ProfileId::HonestCameraResize3Mp, &desc_resize3, 56_032, 263_233),
            (ProfileId::HonestCameraRedact3Mp, &desc_redact3, 20_480, 200_149),
            (ProfileId::HonestCameraCropRedact3Mp, &desc_crop_redact3, 20_480, 200_149),
            (ProfileId::HonestCameraDownscale2x3Mp, &desc_downscale3, 30_048, 214_392),
        ];
        for (id, desc, exp_n0, exp_beta0) in cases_3mp {
            let prof = registered_edit_profile(id).expect("3 MP edit profile must be registered");
            assert!(prof.is_registered());
            assert!(prof.is_compatible_with_camera(&cam3));
            assert!(!prof.is_compatible_with_camera(&cam30));
            assert_eq!(prof.camera.params.seed_a, cam3.params.seed_a);
            assert_eq!(prof.camera.params.seed_b, cam3.params.seed_b);
            assert!(prof.validate_registered(desc));
            assert_eq!(prof.root_cfg.beta_0, exp_beta0);
            let n0 = edit_root_witness_len(
                prof.camera.params.kappa,
                prof.camera.params.r,
                prof.camera.params.m,
                prof.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            );
            assert_eq!(n0, exp_n0);
            assert_eq!(select_registered_edit_profile(desc), Some(prof));
        }

        // All 12 MP edit profiles MUST share CameraProfile::hc_12mp identically.
        let desc_crop12 = EditDesc::Crop {
            w_in: 4000,
            h_in: 3000,
            channels: 3,
            x0: 992,
            y0: 752,
            cw: 2000,
            ch: 1504,
        };
        let desc_gray12 = EditDesc::Grayscale { w_in: 4000, h_in: 3000 };
        let desc_blur12 = EditDesc::BoxBlur { w_in: 4000, h_in: 3000, channels: 3 };
        let desc_resize12 = EditDesc::Resize {
            w_in: 4000,
            h_in: 3000,
            channels: 3,
            w_out: 1920,
            h_out: 1080,
        };
        let desc_redact12 = EditDesc::redact_mid_grey(4000, 3000, 3, 1360, 1024, 1264, 944);
        let desc_crop_redact12 = EditDesc::crop_redact_mid_grey(
            4000, 3000, 3, 992, 752, 2000, 1504, 368, 272, 1264, 944,
        );
        let desc_downscale12 = EditDesc::Downscale2x { w_in: 4000, h_in: 3000, channels: 3 };
        let cases_12mp: [(ProfileId, &EditDesc, usize, u64, usize); 7] = [
            (ProfileId::HonestCameraCrop12Mp, &desc_crop12, 25_856, 317_758, 129_164),
            (ProfileId::HonestCameraGrayscale12Mp, &desc_gray12, 66_712, 357_307, 143_404),
            (ProfileId::HonestCameraBoxBlur12Mp, &desc_blur12, 79_904, 353_910, 144_364),
            (ProfileId::HonestCameraResize1080p12Mp, &desc_resize12, 77_776, 350_642, 144_556),
            (ProfileId::HonestCameraRedact12Mp, &desc_redact12, 25_856, 317_758, 129_164),
            (ProfileId::HonestCameraCropRedact12Mp, &desc_crop_redact12, 25_856, 317_758, 129_164),
            (ProfileId::HonestCameraDownscale2x12Mp, &desc_downscale12, 44_688, 335_452, 141_804),
        ];
        for (id, desc, exp_n0, exp_beta0, exp_sim_bytes) in cases_12mp {
            let prof = registered_edit_profile(id).expect("12 MP edit profile must be registered");
            assert!(prof.is_registered());
            assert!(prof.is_compatible_with_camera(&cam12));
            assert!(!prof.is_compatible_with_camera(&cam30));
            assert!(!prof.is_compatible_with_camera(&cam3));
            assert_eq!(prof.camera.params.seed_a, cam12.params.seed_a);
            assert_eq!(prof.camera.params.seed_b, cam12.params.seed_b);
            assert_eq!(registered_edit_profile_by_digest(&prof.edit_digest), Some(prof.clone()));
            assert_eq!(select_registered_edit_profile(desc), Some(prof.clone()));
            assert_eq!(
                select_registered_edit_profile_for_camera(CameraProfileId::HonestCamera12Mp, desc),
                Some(prof.clone())
            );
            assert!(prof.validate_registered(desc));
            assert_eq!(prof.root_cfg.beta_0, exp_beta0);
            let n0 = edit_root_witness_len(
                prof.camera.params.kappa,
                prof.camera.params.r,
                prof.camera.params.m,
                prof.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            );
            assert_eq!(n0, exp_n0);
            let sz_sim = prof.expected_proof_size(desc).unwrap();
            assert_eq!(sz_sim.total_bytes, exp_sim_bytes);
        }

        // Cross-edit and unregistered rejections.
        let p_gray = registered_edit_profile(ProfileId::HonestCameraGrayscale30Mp).unwrap();
        assert!(!p_gray.validate_registered(&desc_blur30));
        assert!(!p_gray.validate_registered(&desc_crop30));
        assert!(!p_gray.validate_registered(&desc_redact30));
        let p_redact30 = registered_edit_profile(ProfileId::HonestCameraRedact30Mp).unwrap();
        assert!(!p_redact30.validate_registered(&desc_crop30));
        let p_crop30 = registered_edit_profile(ProfileId::HonestCameraCrop30Mp).unwrap();
        assert!(!p_crop30.validate_registered(&desc_redact30));
        assert_ne!(p_redact30.edit_digest, p_crop30.edit_digest);
        let p_gray12 = registered_edit_profile(ProfileId::HonestCameraGrayscale12Mp).unwrap();
        assert!(!p_gray12.validate_registered(&desc_blur12));
        assert!(!p_gray12.validate_registered(&desc_crop12));
        assert!(!p_gray12.validate_registered(&desc_gray30));
        let p_redact12 = registered_edit_profile(ProfileId::HonestCameraRedact12Mp).unwrap();
        assert!(!p_redact12.validate_registered(&desc_redact30));
        assert!(!p_redact12.validate_registered(&desc_crop12));
        let p_redact3 = registered_edit_profile(ProfileId::HonestCameraRedact3Mp).unwrap();
        assert_eq!(p_redact3.expected_proof_size(&desc_redact3).unwrap().total_bytes, 129_132);
        assert!(!p_redact3.validate_registered(&desc_crop3));
        let p_cr30 = registered_edit_profile(ProfileId::HonestCameraCropRedact30Mp).unwrap();
        assert!(!p_cr30.validate_registered(&desc_crop30));
        assert!(!p_cr30.validate_registered(&desc_redact30));
        assert!(!p_crop30.validate_registered(&desc_crop_redact30));
        assert!(!p_redact30.validate_registered(&desc_crop_redact30));
        assert_ne!(p_cr30.edit_digest, p_crop30.edit_digest);
        assert_ne!(p_cr30.edit_digest, p_redact30.edit_digest);
        let p_cr12 = registered_edit_profile(ProfileId::HonestCameraCropRedact12Mp).unwrap();
        assert!(!p_cr12.validate_registered(&desc_crop_redact30));
        assert!(!p_cr12.validate_registered(&desc_crop12));
        assert!(!p_cr12.validate_registered(&desc_redact12));
        let p_cr3 = registered_edit_profile(ProfileId::HonestCameraCropRedact3Mp).unwrap();
        assert_eq!(p_cr3.expected_proof_size(&desc_crop_redact3).unwrap().total_bytes, 129_132);
        assert!(!p_cr3.validate_registered(&desc_crop3));
        assert!(!p_cr3.validate_registered(&desc_redact3));
        assert!(registered_edit_profile(ProfileId::InsecureTestOnly).is_none());
    }

    #[test]
    fn trusted_camera_registry_zk_profiles_and_domain_separation() {
        let cam30 = CameraProfile::hc_30mp();
        let cam12 = CameraProfile::hc_12mp();
        let cam3 = CameraProfile::hc_3mp();
        let cam30_zk = CameraProfile::hc_cam_30mp_zk();
        let cam12_zk = CameraProfile::hc_cam_12mp_zk();
        let cam3_zk = CameraProfile::hc_cam_3mp_zk();

        // Aliases match primary constructors identically.
        assert_eq!(cam30_zk, CameraProfile::hc_30mp_zk());
        assert_eq!(cam12_zk, CameraProfile::hc_12mp_zk());
        assert_eq!(cam3_zk, CameraProfile::hc_3mp_zk());

        // Non-ZK profiles remain zk = false with zero blinding columns and no blinding seed.
        for cam in [&cam30, &cam12, &cam3] {
            assert!(!cam.zk);
            assert!(cam.seed_b_blind.is_none());
            assert!(cam.key_b_blind().is_none());
            assert_eq!(cam.blind_cols(), 0);
            assert!(cam.validate_registered());
        }

        // ZK camera profiles keep the exact same (12, 5) ranks, geometries, and 2,560 B u_v,
        // while binding zk = true, m_cam_blind = 165, and a domain-separated 256-bit B_{v,blind} seed.
        let pairs = [
            (&cam30, &cam30_zk, CameraProfileId::HonestCamera30MpZk, 8_192usize, 172usize),
            (&cam12, &cam12_zk, CameraProfileId::HonestCamera12MpZk, 4_096, 138),
            (&cam3, &cam3_zk, CameraProfileId::HonestCamera3MpZk, 1_024, 144),
        ];
        for (plain, zk_cam, exp_id, exp_m, exp_r) in pairs {
            assert_eq!(zk_cam.id, exp_id);
            assert!(zk_cam.zk);
            assert_eq!(zk_cam.params.kappa, 12);
            assert_eq!(zk_cam.params.kappa2, 5);
            assert_eq!(zk_cam.params.m, exp_m);
            assert_eq!(zk_cam.params.r, exp_r);
            assert_eq!(zk_cam.max_input_bytes, plain.max_input_bytes);
            assert_eq!(zk_cam.commitment_bytes(), 2_560);
            assert_eq!(zk_cam.blind_cols(), 165);
            assert_eq!(
                zk_cam.seed_b_blind,
                Some(derive_matrix_seed_256(&zk_cam.cam_seed, 0, CAM_BV_BLIND_ROLE))
            );
            assert!(zk_cam.key_b_blind().is_some());
            assert!(zk_cam.validate_registered());
            assert_eq!(registered_camera_profile(exp_id).as_ref(), Some(zk_cam));
            assert_eq!(
                registered_camera_profile_by_digest(&zk_cam.camera_digest).as_ref(),
                Some(zk_cam)
            );
            // Distinct from the matching non-ZK profile.
            assert_ne!(zk_cam.camera_digest, plain.camera_digest);
            assert_ne!(zk_cam.cam_seed, plain.cam_seed);
        }

        // All six registered camera profile digests are pairwise distinct.
        let all_cams = [&cam30, &cam12, &cam3, &cam30_zk, &cam12_zk, &cam3_zk];
        for i in 0..all_cams.len() {
            for j in (i + 1)..all_cams.len() {
                assert_ne!(all_cams[i].id, all_cams[j].id);
                assert_ne!(all_cams[i].camera_digest, all_cams[j].camera_digest);
            }
        }

        // Capacity-based ZK selector mirrors non-ZK selector thresholds.
        assert_eq!(select_registered_camera_profile_zk(2048 * 1536 * 3), Some(cam3_zk.clone()));
        assert_eq!(select_registered_camera_profile_zk(4000 * 3000 * 3), Some(cam12_zk.clone()));
        assert_eq!(select_registered_camera_profile_zk(6000 * 5000 * 3), Some(cam30_zk.clone()));
        assert!(select_registered_camera_profile_zk(6720 * 4480 * 3).is_none());
        assert!(select_registered_camera_profile_zk(0).is_none());

        // Even for identical (id = InsecureTestOnly, cam_seed, params), zk = true vs zk = false
        // yields distinct camera_digest and CameraSignedMsg digests while preserving wire size.
        let shared_seed = [0x42u8; 32];
        let test_plain = CameraProfile::insecure_test(shared_seed, cam3.params.clone());
        let test_zk = CameraProfile::insecure_test_zk(shared_seed, cam3.params.clone());
        assert!(test_plain.validate());
        assert!(test_zk.validate());
        assert_ne!(test_plain.camera_digest, test_zk.camera_digest);

        let dummy_u = vec![Rq::zero(); 5];
        let msg_plain = CameraSignedMsg::from_camera_profile(&cam3, 2048, 1536, 3, dummy_u.clone());
        let msg_zk = CameraSignedMsg::from_camera_profile(&cam3_zk, 2048, 1536, 3, dummy_u);
        assert_eq!(msg_plain.commitment_bytes(), 2_560);
        assert_eq!(msg_zk.commitment_bytes(), 2_560);
        assert_eq!(msg_plain.to_bytes().len(), msg_zk.to_bytes().len());
        assert_ne!(msg_plain.to_bytes(), msg_zk.to_bytes());
        assert_ne!(msg_plain.digest(), msg_zk.digest());
        assert_eq!(
            CameraSignedMsg::digest_from_camera_parts(&cam3_zk, 2048, 1536, 3, &msg_zk.u_v),
            Some(msg_zk.digest())
        );

        // Mutating zk flag or seed_b_blind invalidates the profile.
        let mut tampered_flag = cam3_zk.clone();
        tampered_flag.zk = false;
        assert!(!tampered_flag.validate());
        let mut tampered_seed = cam3_zk.clone();
        tampered_seed.seed_b_blind.as_mut().unwrap()[0] ^= 1;
        assert!(!tampered_seed.validate());
        let mut nonzk_with_blind = test_plain.clone();
        nonzk_with_blind.seed_b_blind = Some([0x11u8; 32]);
        assert!(!nonzk_with_blind.validate());

        // Non-ZK edit profiles reject ZK camera profiles (no cross-mode confusion).
        let crop3 = registered_edit_profile(ProfileId::HonestCameraCrop3Mp).unwrap();
        assert!(!crop3.is_compatible_with_camera(&cam3_zk));
        let desc_crop3 = EditDesc::Crop {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 1024,
            ch: 768,
        };
        assert_eq!(
            select_registered_edit_profile_for_camera(
                CameraProfileId::HonestCamera3MpZk,
                &desc_crop3
            ),
            Some(EditProfile::hc_crop_3mp_zk())
        );
        // All seven canonical edits are registered for ZK cameras.
        let desc_gray3 = EditDesc::Grayscale { w_in: 2048, h_in: 1536 };
        assert_eq!(
            select_registered_edit_profile_for_camera(
                CameraProfileId::HonestCamera3MpZk,
                &desc_gray3
            ),
            Some(EditProfile::hc_grayscale_3mp_zk())
        );
    }

    #[test]
    fn trusted_zk_crop_edit_profiles_and_byte_exact_sizes() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        let desc_30 = EditDesc::Crop {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            x0: 1488,
            y0: 1248,
            cw: 3008,
            ch: 2512,
        };
        let desc_12 = EditDesc::Crop {
            w_in: 4000,
            h_in: 3000,
            channels: 3,
            x0: 992,
            y0: 752,
            cw: 2000,
            ch: 1504,
        };
        let desc_3 = EditDesc::Crop {
            w_in: 2048,
            h_in: 1536,
            channels: 3,
            x0: 512,
            y0: 384,
            cw: 1024,
            ch: 768,
        };

        // Exact byte breakdown verification for ZK crop profiles:
        // 30 MP Crop ZK: header=7,904, folds_no_norm=53,376, sc_norm(0..6)=12,992, term_no_norm=212,296 -> total=286,568 B
        // 12 MP Crop ZK: header=7,840, folds_no_norm=53,312, sc_norm(0..6)=12,896, term_no_norm=212,016 -> total=286,064 B
        //  3 MP Crop ZK: header=7,712, folds_no_norm=53,248, sc_norm(0..6)=12,896, term_no_norm=211,736 -> total=285,592 B
        let cases = [
            (
                ProfileId::HonestCameraCrop30MpZk,
                CameraProfileId::HonestCamera30MpZk,
                &desc_30,
                38_768usize,
                581_133u64,
                27usize,
                22usize,
                7_904usize,
                53_376usize,
                12_992usize,
                212_296usize,
                286_568usize,
            ),
            (
                ProfileId::HonestCameraCrop12MpZk,
                CameraProfileId::HonestCamera12MpZk,
                &desc_12,
                26_224usize,
                380_054u64,
                26usize,
                21usize,
                7_840usize,
                53_312usize,
                12_896usize,
                212_016usize,
                286_064usize,
            ),
            (
                ProfileId::HonestCameraCrop3MpZk,
                CameraProfileId::HonestCamera3MpZk,
                &desc_3,
                20_848usize,
                228_540u64,
                24usize,
                21usize,
                7_712usize,
                53_248usize,
                12_896usize,
                211_736usize,
                285_592usize,
            ),
        ];

        let mut digests = Vec::new();
        for &(
            pid,
            cam_id,
            desc,
            exp_n0,
            exp_beta0,
            exp_ell_v,
            exp_ell0,
            exp_hdr,
            exp_folds_no_norm,
            exp_sc_norm,
            exp_term_no_norm,
            exp_total,
        ) in &cases
        {
            let prof = registered_edit_profile(pid).expect("ZK crop profile must be registered");
            assert!(prof.is_zk());
            assert!(prof.camera.zk);
            assert_eq!(prof.camera.id, cam_id);
            assert!(prof.validate_registered(desc));
            assert_eq!(
                registered_edit_profile_by_digest(&prof.edit_digest).as_ref(),
                Some(&prof)
            );
            assert_eq!(
                select_registered_edit_profile_for_camera(cam_id, desc).as_ref(),
                Some(&prof)
            );
            assert_eq!(select_registered_edit_profile_zk(desc).as_ref(), Some(&prof));

            let layout = ZkCropRootLayout::from_config(prof.params_v(), &prof.root_cfg)
                .expect("ZK crop layout");
            assert_eq!(layout.num_vars, exp_n0);
            assert_eq!(layout.ell_v, exp_ell_v);
            assert_eq!(layout.ell_norm_0, exp_ell0);
            assert_eq!(prof.root_cfg.beta_0, exp_beta0);
            assert_eq!(prof.schedule.levels.len(), 6);
            assert_eq!(prof.schedule.terminal_mode, TerminalMode::ZkAmortized);
            assert!(prof.schedule.is_valid_zk());

            let sz = prof.expected_proof_size(desc).expect("expected ZK crop size");
            assert_eq!(sz.u_alg_bytes, 3_072);
            assert_eq!(sz.v_w_bytes, 3_072);
            assert_eq!(sz.y_v_bytes, 0);
            assert_eq!(sz.header_bytes, exp_hdr);
            assert_eq!(sz.sc_norm_bytes, exp_sc_norm);
            assert_eq!(sz.total_bytes, exp_total);
            assert_eq!(sz.header_bytes + sz.folds_bytes + sz.terminal_bytes, exp_total);

            // Split folds_bytes / terminal_bytes into non-SC_norm + SC_norm to check each component of the size budget.
            let n_fin = prof.schedule.final_witness_len(exp_n0);
            let term_layout = prof
                .schedule
                .zk_terminal
                .as_ref()
                .unwrap()
                .checked_layout(n_fin)
                .unwrap();
            let term_norm_b = 32 + term_layout.ell_norm_6 * 96 + 96;
            let folds_norm_b = exp_sc_norm - term_norm_b;
            assert_eq!(sz.folds_bytes - folds_norm_b, exp_folds_no_norm);
            assert_eq!(sz.terminal_bytes - term_norm_b, exp_term_no_norm);

            // Distinct from every non-ZK registered profile digest.
            for &other_id in REGISTERED_EDIT_PROFILE_IDS {
                if other_id != pid {
                    let other = registered_edit_profile(other_id).unwrap();
                    assert_ne!(prof.edit_digest, other.edit_digest);
                }
            }
            digests.push(prof.edit_digest);
        }

        // Cross-camera incompatibility checks.
        let p3_zk = EditProfile::hc_crop_3mp_zk();
        assert!(!p3_zk.is_compatible_with_camera(&CameraProfile::hc_3mp()));
        assert!(!p3_zk.validate_registered(&desc_12));
        assert!(!p3_zk.validate_registered(&EditDesc::Grayscale { w_in: 2048, h_in: 1536 }));
        let p12_zk = EditProfile::hc_crop_12mp_zk();
        assert!(!p12_zk.is_compatible_with_camera(&CameraProfile::hc_12mp()));
        assert!(!p12_zk.validate_registered(&desc_30));
        let p30_zk = EditProfile::hc_crop_30mp_zk();
        assert!(!p30_zk.is_compatible_with_camera(&CameraProfile::hc_30mp()));

        // Non-ZK crop exact sizes.
        assert_eq!(
            EditProfile::hc_crop_30mp().expected_proof_size(&desc_30).unwrap().total_bytes,
            130_476
        );
        assert_eq!(
            EditProfile::hc_crop_12mp().expected_proof_size(&desc_12).unwrap().total_bytes,
            129_164
        );
        assert_eq!(
            EditProfile::hc_crop_3mp().expected_proof_size(&desc_3).unwrap().total_bytes,
            129_132
        );
    }

    #[test]
    fn trusted_zk_all_edit_profiles_and_byte_exact_sizes() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        let desc_crop30 = EditDesc::Crop { w_in: 6000, h_in: 5000, channels: 3, x0: 1488, y0: 1248, cw: 3008, ch: 2512 };
        let desc_redact30 = EditDesc::redact_mid_grey(6000, 5000, 3, 2048, 1712, 1904, 1584);
        let desc_cr30 = EditDesc::crop_redact_mid_grey(6000, 5000, 3, 1488, 1248, 3008, 2512, 560, 464, 1904, 1584);
        let desc_gray30 = EditDesc::Grayscale { w_in: 6000, h_in: 5000 };
        let desc_blur30 = EditDesc::BoxBlur { w_in: 6000, h_in: 5000, channels: 3 };
        let desc_resize30 = EditDesc::Resize { w_in: 6000, h_in: 5000, channels: 3, w_out: 1920, h_out: 1080 };
        let desc_ds30 = EditDesc::Downscale2x { w_in: 6000, h_in: 5000, channels: 3 };

        let desc_crop12 = EditDesc::Crop { w_in: 4000, h_in: 3000, channels: 3, x0: 992, y0: 752, cw: 2000, ch: 1504 };
        let desc_redact12 = EditDesc::redact_mid_grey(4000, 3000, 3, 1360, 1024, 1264, 944);
        let desc_cr12 = EditDesc::crop_redact_mid_grey(4000, 3000, 3, 992, 752, 2000, 1504, 368, 272, 1264, 944);
        let desc_gray12 = EditDesc::Grayscale { w_in: 4000, h_in: 3000 };
        let desc_blur12 = EditDesc::BoxBlur { w_in: 4000, h_in: 3000, channels: 3 };
        let desc_resize12 = EditDesc::Resize { w_in: 4000, h_in: 3000, channels: 3, w_out: 1920, h_out: 1080 };
        let desc_ds12 = EditDesc::Downscale2x { w_in: 4000, h_in: 3000, channels: 3 };

        let desc_crop3 = EditDesc::Crop { w_in: 2048, h_in: 1536, channels: 3, x0: 512, y0: 384, cw: 1024, ch: 768 };
        let desc_redact3 = EditDesc::redact_mid_grey(2048, 1536, 3, 704, 528, 640, 480);
        let desc_cr3 = EditDesc::crop_redact_mid_grey(2048, 1536, 3, 512, 384, 1024, 768, 192, 144, 640, 480);
        let desc_gray3 = EditDesc::Grayscale { w_in: 2048, h_in: 1536 };
        let desc_blur3 = EditDesc::BoxBlur { w_in: 2048, h_in: 1536, channels: 3 };
        let desc_resize3 = EditDesc::Resize { w_in: 2048, h_in: 1536, channels: 3, w_out: 1024, h_out: 768 };
        let desc_ds3 = EditDesc::Downscale2x { w_in: 2048, h_in: 1536, channels: 3 };

        // Byte-exact size verification across all 12 MP & 30 MP ZK profiles.
        // Tuple: (label, ProfileId, CameraProfileId, desc, exp_n0, exp_hdr, exp_folds_no_norm, exp_sc_norm, exp_term_no_norm, exp_total)
        let design_cases: [(&str, ProfileId, CameraProfileId, &EditDesc, usize, usize, usize, usize, usize, usize); 14] = [
            // 30 MP
            ("30mp_crop_zk",        ProfileId::HonestCameraCrop30MpZk,        CameraProfileId::HonestCamera30MpZk, &desc_crop30,   38_768,  7_904, 53_376, 12_992, 212_296, 286_568),
            ("30mp_redact_zk",      ProfileId::HonestCameraRedact30MpZk,      CameraProfileId::HonestCamera30MpZk, &desc_redact30, 38_768,  7_904, 53_376, 12_992, 212_296, 286_568),
            ("30mp_crop_redact_zk", ProfileId::HonestCameraCropRedact30MpZk,  CameraProfileId::HonestCamera30MpZk, &desc_cr30,     38_768,  7_904, 53_376, 12_992, 212_296, 286_568),
            ("30mp_gray_zk",        ProfileId::HonestCameraGrayscale30MpZk,   CameraProfileId::HonestCamera30MpZk, &desc_gray30,  102_578, 16_800, 53_440, 13_376, 213_136, 296_752),
            ("30mp_blur_zk",        ProfileId::HonestCameraBoxBlur30MpZk,     CameraProfileId::HonestCamera30MpZk, &desc_blur30,  130_634, 16_896, 53_440, 13_376, 213_416, 297_128),
            ("30mp_resize_zk",      ProfileId::HonestCameraResize1080p30MpZk, CameraProfileId::HonestCamera30MpZk, &desc_resize30, 90_874, 17_056, 53_440, 13_376, 213_136, 297_008),
            ("30mp_downscale2x_zk", ProfileId::HonestCameraDownscale2x30MpZk, CameraProfileId::HonestCamera30MpZk, &desc_ds30,     68_410, 16_640, 53_440, 13_280, 212_576, 295_936),
            // 12 MP
            ("12mp_crop_zk",        ProfileId::HonestCameraCrop12MpZk,        CameraProfileId::HonestCamera12MpZk, &desc_crop12,   26_224,  7_840, 53_312, 12_896, 212_016, 286_064),
            ("12mp_redact_zk",      ProfileId::HonestCameraRedact12MpZk,      CameraProfileId::HonestCamera12MpZk, &desc_redact12, 26_224,  7_840, 53_312, 12_896, 212_016, 286_064),
            ("12mp_crop_redact_zk", ProfileId::HonestCameraCropRedact12MpZk,  CameraProfileId::HonestCamera12MpZk, &desc_cr12,     26_224,  7_840, 53_312, 12_896, 212_016, 286_064),
            ("12mp_gray_zk",        ProfileId::HonestCameraGrayscale12MpZk,   CameraProfileId::HonestCamera12MpZk, &desc_gray12,   67_266, 16_640, 53_376, 13_280, 212_856, 296_152),
            ("12mp_blur_zk",        ProfileId::HonestCameraBoxBlur12MpZk,     CameraProfileId::HonestCamera12MpZk, &desc_blur12,   80_458, 16_736, 53_376, 13_280, 212_856, 296_248),
            ("12mp_resize_zk",      ProfileId::HonestCameraResize1080p12MpZk, CameraProfileId::HonestCamera12MpZk, &desc_resize12, 78_330, 16_992, 53_376, 13_280, 212_856, 296_504),
            ("12mp_downscale2x_zk", ProfileId::HonestCameraDownscale2x12MpZk, CameraProfileId::HonestCamera12MpZk, &desc_ds12,     45_234, 16_480, 53_312, 13_088, 212_296, 295_176),
        ];

        for (label, pid, cam_id, desc, exp_n0, exp_hdr, exp_folds_nn, exp_norm, exp_term_nn, exp_total) in design_cases {
            let prof = registered_edit_profile(pid).expect("registered ZK profile");
            assert!(prof.is_zk() && prof.camera.zk);
            assert_eq!(prof.camera.id, cam_id);
            assert!(prof.validate_registered(desc), "{label}: validate_registered failed");
            assert_eq!(select_registered_edit_profile_for_camera(cam_id, desc), Some(prof.clone()));
            assert_eq!(registered_edit_profile_by_digest(&prof.edit_digest), Some(prof.clone()));

            let layout = ZkEditRootLayout::from_config(
                prof.params_v(),
                prof.params_rem.as_ref(),
                prof.r_plane,
                prof.l_planes,
                &prof.root_cfg,
            )
            .expect("ZK edit layout");
            assert_eq!(layout.num_vars, exp_n0, "{label}: N_0 mismatch");

            let sz = prof.expected_proof_size(desc).expect("expected size");
            let n_fin = prof.schedule.final_witness_len(exp_n0);
            let term_layout = prof.schedule.zk_terminal.as_ref().unwrap().checked_layout(n_fin).unwrap();
            let term_norm_b = 32 + term_layout.ell_norm_6 * 96 + 96;
            let folds_norm_b = sz.sc_norm_bytes - term_norm_b;
            let folds_no_norm = sz.folds_bytes - folds_norm_b;
            let term_no_norm = sz.terminal_bytes - term_norm_b;

            eprintln!(
                "ZK_SIZE {label}: N0={} beta0={} hdr={} (exp={}) folds={} (exp={}) sc_norm={} (exp={}) term={} (exp={}) total={} (exp={}, delta={})",
                layout.num_vars,
                prof.root_cfg.beta_0,
                sz.header_bytes,
                exp_hdr,
                folds_no_norm,
                exp_folds_nn,
                sz.sc_norm_bytes,
                exp_norm,
                term_no_norm,
                exp_term_nn,
                sz.total_bytes,
                exp_total,
                (sz.total_bytes as isize) - (exp_total as isize),
            );
            assert_eq!(sz.y_v_bytes, 0);
            assert_eq!(sz.y_rem_bytes, 0);
            assert_eq!(sz.header_bytes, exp_hdr, "{label}: header_bytes mismatch vs the size formula");
            assert_eq!(sz.sc_norm_bytes, exp_norm, "{label}: sc_norm_bytes mismatch vs the size formula");
            assert_eq!(folds_no_norm, exp_folds_nn, "{label}: folds_no_norm mismatch vs the size formula");
            assert_eq!(term_no_norm, exp_term_nn, "{label}: term_no_norm mismatch vs the size formula");
            assert_eq!(sz.total_bytes, exp_total, "{label}: total_bytes mismatch vs the size formula");
        }

        // Verify all seven 3 MP ZK profiles as well.
        let cases_3mp: [(&str, ProfileId, &EditDesc, usize); 7] = [
            ("3mp_crop_zk",        ProfileId::HonestCameraCrop3MpZk,       &desc_crop3,   20_848),
            ("3mp_redact_zk",      ProfileId::HonestCameraRedact3MpZk,     &desc_redact3, 20_848),
            ("3mp_crop_redact_zk", ProfileId::HonestCameraCropRedact3MpZk, &desc_cr3,     20_848),
            ("3mp_gray_zk",        ProfileId::HonestCameraGrayscale3MpZk,  &desc_gray3,   50_658),
            ("3mp_blur_zk",        ProfileId::HonestCameraBoxBlur3MpZk,    &desc_blur3,   51_106),
            ("3mp_resize_zk",      ProfileId::HonestCameraResize3MpZk,     &desc_resize3, 56_586),
            ("3mp_downscale2x_zk", ProfileId::HonestCameraDownscale2x3MpZk,&desc_ds3,     30_586),
        ];
        for (label, pid, desc, exp_n0) in cases_3mp {
            let prof = registered_edit_profile(pid).expect("3 MP ZK profile");
            assert!(prof.is_zk() && prof.camera.zk);
            assert!(prof.validate_registered(desc), "{label}: validate_registered failed");
            assert_eq!(select_registered_edit_profile_zk(desc), Some(prof.clone()));
            let layout = ZkEditRootLayout::from_config(
                prof.params_v(),
                prof.params_rem.as_ref(),
                prof.r_plane,
                prof.l_planes,
                &prof.root_cfg,
            )
            .unwrap();
            assert_eq!(layout.num_vars, exp_n0, "{label}: N_0 mismatch");
            let sz = prof.expected_proof_size(desc).unwrap();
            eprintln!(
                "ZK_SIZE {label}: N0={} beta0={} hdr={} folds={} sc_norm={} term={} total={}",
                layout.num_vars,
                prof.root_cfg.beta_0,
                sz.header_bytes,
                sz.folds_bytes,
                sz.sc_norm_bytes,
                sz.terminal_bytes,
                sz.total_bytes,
            );
            assert_eq!(sz.y_v_bytes, 0);
            assert_eq!(sz.y_rem_bytes, 0);
            assert_eq!(sz.header_bytes + sz.folds_bytes + sz.terminal_bytes, sz.total_bytes);
        }

        // All 42 registered edit profiles (21 non-ZK + 21 ZK) must have pairwise distinct digests.
        assert_eq!(REGISTERED_EDIT_PROFILE_IDS.len(), 42);
        let all_profs: Vec<EditProfile> = REGISTERED_EDIT_PROFILE_IDS
            .iter()
            .map(|&id| registered_edit_profile(id).unwrap())
            .collect();
        for i in 0..all_profs.len() {
            for j in (i + 1)..all_profs.len() {
                assert_ne!(all_profs[i].edit_digest, all_profs[j].edit_digest);
            }
        }

        // Cross-edit rejections across ZK profiles.
        assert!(!EditProfile::hc_redact_30mp_zk().validate_registered(&desc_crop30));
        assert!(!EditProfile::hc_crop_redact_30mp_zk().validate_registered(&desc_redact30));
        assert!(!EditProfile::hc_grayscale_30mp_zk().validate_registered(&desc_blur30));
        assert!(!EditProfile::hc_boxblur_30mp_zk().validate_registered(&desc_gray30));
        assert!(!EditProfile::hc_resize_1080p_30mp_zk().validate_registered(&desc_gray30));
        assert!(!EditProfile::hc_downscale2x_30mp_zk().validate_registered(&desc_resize30));
        assert!(!EditProfile::hc_resize_1080p_30mp_zk().validate_registered(&desc_ds30));

        // Non-ZK exact proof sizes.
        assert_eq!(EditProfile::hc_crop_30mp().expected_proof_size(&desc_crop30).unwrap().total_bytes, 130_476);
        assert_eq!(EditProfile::hc_grayscale_30mp().expected_proof_size(&desc_gray30).unwrap().total_bytes, 145_452);
        assert_eq!(EditProfile::hc_boxblur_30mp().expected_proof_size(&desc_blur30).unwrap().total_bytes, 146_348);
        assert_eq!(EditProfile::hc_resize_1080p_30mp().expected_proof_size(&desc_resize30).unwrap().total_bytes, 145_068);
        assert_eq!(EditProfile::hc_downscale2x_30mp().expected_proof_size(&desc_ds30).unwrap().total_bytes, 143_148);
        assert_eq!(EditProfile::hc_crop_12mp().expected_proof_size(&desc_crop12).unwrap().total_bytes, 129_164);
        assert_eq!(EditProfile::hc_grayscale_12mp().expected_proof_size(&desc_gray12).unwrap().total_bytes, 143_404);
        assert_eq!(EditProfile::hc_boxblur_12mp().expected_proof_size(&desc_blur12).unwrap().total_bytes, 144_364);
        assert_eq!(EditProfile::hc_resize_1080p_12mp().expected_proof_size(&desc_resize12).unwrap().total_bytes, 144_556);
        assert_eq!(EditProfile::hc_downscale2x_12mp().expected_proof_size(&desc_ds12).unwrap().total_bytes, 141_804);
        assert_eq!(EditProfile::hc_downscale2x_3mp().expected_proof_size(&desc_ds3).unwrap().total_bytes, 140_300);
        assert_eq!(EditProfile::hc_downscale2x_3mp_zk().expected_proof_size(&desc_ds3).unwrap().total_bytes, 294_320);
    }

    #[test]
    fn zk_all_registered_profiles_msis_128bit_quantum_gate() {
        // Masked-projection profiles (structure and pinned values of the dense path).
        crate::fold::set_jl_tower(false);
        crate::rel::set_shared_matrices(false);
        use crate::field::P;
        use std::path::Path;
        use std::process::Command;

        let logq = msis_modulus_log2();
        assert_eq!(P, 18_446_744_069_414_584_289u64);

        // 1. Cross-check Rust port against canonical reference points.
        let ref_cases = [
            (12usize, 33.0f64, 421usize),
            (15usize, 36.3f64, 441usize),
            (18usize, 40.0f64, 434usize),
        ];
        for (rank, log_beta, exp_b) in ref_cases {
            let est = estimate_msis_core_svp(rank, D, logq, log_beta, None)
                .expect("reference MSIS case must resolve");
            assert_eq!(est.b, exp_b, "Rust MSIS port mismatch on reference rank={rank} 2^{log_beta}");
        }

        // 2. Audit every matrix of all 42 registered edit profiles (21 non-ZK + 21 ZK, including
        //    all 6 Downscale2x profiles) with unlimited ring columns (strictly conservative lower
        //    bound on Core-SVP hardness).
        assert_eq!(
            REGISTERED_EDIT_PROFILE_IDS.len(),
            42,
            "expected all 42 registered edit profiles (21 non-ZK + 21 ZK)"
        );
        for ds_id in [
            ProfileId::HonestCameraDownscale2x30Mp,
            ProfileId::HonestCameraDownscale2x12Mp,
            ProfileId::HonestCameraDownscale2x3Mp,
            ProfileId::HonestCameraDownscale2x30MpZk,
            ProfileId::HonestCameraDownscale2x12MpZk,
            ProfileId::HonestCameraDownscale2x3MpZk,
        ] {
            assert!(
                REGISTERED_EDIT_PROFILE_IDS.contains(&ds_id),
                "Downscale2x profile {ds_id:?} must be registered and gated"
            );
        }

        let mut zk_count = 0usize;
        let mut nonzk_count = 0usize;
        let mut global_min_q = f64::INFINITY;
        let mut global_min_entry: Option<(ProfileId, String, usize, f64, usize, f64)> = None;
        let mut total_matrices = 0usize;

        for &id in REGISTERED_EDIT_PROFILE_IDS {
            let prof = registered_edit_profile(id).unwrap();
            if prof.is_zk() {
                zk_count += 1;
            } else {
                nonzk_count += 1;
            }
            assert_eq!(
                (prof.params_v().kappa, prof.params_v().kappa2),
                (12, 5),
                "{id:?}: camera ranks (12, 5) for A_0/B_v must remain unchanged"
            );
            let matrices = prof.msis_instances();
            assert!(!matrices.is_empty());

            let mut prof_min_q = f64::INFINITY;
            let mut prof_min_b = usize::MAX;
            let mut prof_min_name = String::new();
            for inst in matrices {
                total_matrices += 1;
                assert!(inst.width > inst.rank, "{id:?}/{}: width <= rank", inst.name);
                let log_rad = inst.l2_radius.log2();
                let est = estimate_msis_core_svp(inst.rank, D, logq, log_rad, None)
                    .unwrap_or_else(|| {
                        panic!(
                            "{id:?}/{}: MSIS estimate failed (rank={}, l2={:.3e}, 2^{log_rad:.3})",
                            inst.name, inst.rank, inst.l2_radius
                        )
                    });
                assert!(
                    est.b >= 500 && est.quantum_bits >= 132.5,
                    "{id:?}/{} failed beta_SVP >= 500 (132.5-bit quantum) MSIS gate: rank={} width={} l2={:.3e} (2^{log_rad:.3}) b={} classical={:.2} quantum={:.3}",
                    inst.name,
                    inst.rank,
                    inst.width,
                    inst.l2_radius,
                    est.b,
                    est.classical_bits,
                    est.quantum_bits
                );
                if est.b < prof_min_b || (est.b == prof_min_b && est.quantum_bits < prof_min_q) {
                    prof_min_b = est.b;
                    prof_min_q = est.quantum_bits;
                    prof_min_name = inst.name.clone();
                }
                if est.quantum_bits < global_min_q {
                    global_min_q = est.quantum_bits;
                    global_min_entry = Some((
                        id,
                        inst.name,
                        inst.rank,
                        inst.l2_radius,
                        est.b,
                        est.quantum_bits,
                    ));
                }
            }
            eprintln!(
                "MSIS_GATE {id:?}: min_b={prof_min_b} min_quantum={prof_min_q:.3} ({prof_min_name})"
            );
        }

        assert_eq!(zk_count, 21, "expected 21 ZK profiles in MSIS gate");
        assert_eq!(nonzk_count, 21, "expected 21 non-ZK profiles in MSIS gate");

        let (min_id, min_mat, min_rank, min_rad, min_b, min_q) = global_min_entry.unwrap();
        eprintln!(
            "MSIS_GATE_SUMMARY profiles=42 (zk={zk_count}, nonzk={nonzk_count}) matrices={total_matrices} global_min={min_q:.3} bits (b={min_b}, {min_id:?}/{min_mat}, rank={min_rank}, l2={min_rad:.3e})"
        );
        assert!(total_matrices >= 21 * 24 + 21 * 19);
        assert!(min_b >= 500 && min_q >= 132.5);

        // 3. Verify bidirectional row-by-row agreement with shipped tools/msis_table.txt across all
        //    42 registered profiles and every matrix instance.
        fn profile_table_name(id: ProfileId) -> &'static str {
            match id {
                ProfileId::HonestCameraCrop30Mp => "hc_crop_30mp",
                ProfileId::HonestCameraCrop12Mp => "hc_crop_12mp",
                ProfileId::HonestCameraCrop3Mp => "hc_crop_3mp",
                ProfileId::HonestCameraGrayscale30Mp => "hc_grayscale_30mp",
                ProfileId::HonestCameraBoxBlur30Mp => "hc_boxblur_30mp",
                ProfileId::HonestCameraResize1080p30Mp => "hc_resize_1080p_30mp",
                ProfileId::HonestCameraGrayscale12Mp => "hc_grayscale_12mp",
                ProfileId::HonestCameraBoxBlur12Mp => "hc_boxblur_12mp",
                ProfileId::HonestCameraResize1080p12Mp => "hc_resize_1080p_12mp",
                ProfileId::HonestCameraGrayscale3Mp => "hc_grayscale_3mp",
                ProfileId::HonestCameraBoxBlur3Mp => "hc_boxblur_3mp",
                ProfileId::HonestCameraResize3Mp => "hc_resize_3mp",
                ProfileId::HonestCameraRedact30Mp => "hc_redact_30mp",
                ProfileId::HonestCameraRedact12Mp => "hc_redact_12mp",
                ProfileId::HonestCameraRedact3Mp => "hc_redact_3mp",
                ProfileId::HonestCameraCropRedact30Mp => "hc_crop_redact_30mp",
                ProfileId::HonestCameraCropRedact12Mp => "hc_crop_redact_12mp",
                ProfileId::HonestCameraCropRedact3Mp => "hc_crop_redact_3mp",
                ProfileId::HonestCameraDownscale2x30Mp => "hc_downscale2x_30mp",
                ProfileId::HonestCameraDownscale2x12Mp => "hc_downscale2x_12mp",
                ProfileId::HonestCameraDownscale2x3Mp => "hc_downscale2x_3mp",
                ProfileId::HonestCameraCrop30MpZk => "hc_crop_30mp_zk",
                ProfileId::HonestCameraCrop12MpZk => "hc_crop_12mp_zk",
                ProfileId::HonestCameraCrop3MpZk => "hc_crop_3mp_zk",
                ProfileId::HonestCameraGrayscale30MpZk => "hc_grayscale_30mp_zk",
                ProfileId::HonestCameraBoxBlur30MpZk => "hc_boxblur_30mp_zk",
                ProfileId::HonestCameraResize1080p30MpZk => "hc_resize_1080p_30mp_zk",
                ProfileId::HonestCameraGrayscale12MpZk => "hc_grayscale_12mp_zk",
                ProfileId::HonestCameraBoxBlur12MpZk => "hc_boxblur_12mp_zk",
                ProfileId::HonestCameraResize1080p12MpZk => "hc_resize_1080p_12mp_zk",
                ProfileId::HonestCameraGrayscale3MpZk => "hc_grayscale_3mp_zk",
                ProfileId::HonestCameraBoxBlur3MpZk => "hc_boxblur_3mp_zk",
                ProfileId::HonestCameraResize3MpZk => "hc_resize_3mp_zk",
                ProfileId::HonestCameraRedact30MpZk => "hc_redact_30mp_zk",
                ProfileId::HonestCameraRedact12MpZk => "hc_redact_12mp_zk",
                ProfileId::HonestCameraRedact3MpZk => "hc_redact_3mp_zk",
                ProfileId::HonestCameraCropRedact30MpZk => "hc_crop_redact_30mp_zk",
                ProfileId::HonestCameraCropRedact12MpZk => "hc_crop_redact_12mp_zk",
                ProfileId::HonestCameraCropRedact3MpZk => "hc_crop_redact_3mp_zk",
                ProfileId::HonestCameraDownscale2x30MpZk => "hc_downscale2x_30mp_zk",
                ProfileId::HonestCameraDownscale2x12MpZk => "hc_downscale2x_12mp_zk",
                ProfileId::HonestCameraDownscale2x3MpZk => "hc_downscale2x_3mp_zk",
                ProfileId::DerivedEdit | ProfileId::DerivedEditZk | ProfileId::InsecureTestOnly => {
                    unreachable!()
                }
            }
        }

        let table_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/msis_table.txt");
        let table_txt =
            std::fs::read_to_string(&table_path).expect("tools/msis_table.txt must exist");
        let mut parsed_rows: std::collections::HashMap<(String, String), (usize, usize, u64, usize, usize)> =
            std::collections::HashMap::new();
        for line in table_txt.lines() {
            let cols: Vec<&str> = line.split('|').map(str::trim).collect();
            // Data rows: profile | matrix name (may itself contain '|') | rank | width |
            // radius "(2^x)" | b | w | classical bits | quantum bits.
            let r = cols.iter().position(|c| c.contains("(2^"));
            let tabled = cols[0].starts_with("hc_") || cols[0].starts_with("zd_");
            if let (true, Some(r)) = (tabled, r) {
                assert!(r >= 4 && cols.len() == r + 5, "malformed row in msis_table.txt: {line}");
                let name = cols[1..r - 2].join("|");
                let rank: usize = cols[r - 2].parse().expect("valid rank in msis_table.txt");
                let width: usize = cols[r - 1].parse().expect("valid width in msis_table.txt");
                let rad_str = cols[r].split_whitespace().next().expect("radius token");
                let rad: u64 = rad_str.parse().expect("valid integer radius in msis_table.txt");
                let b: usize = cols[r + 1].parse().expect("valid b in msis_table.txt");
                let w: usize = cols[r + 2].parse().expect("valid w in msis_table.txt");
                let prev = parsed_rows.insert((cols[0].to_string(), name.clone()), (rank, width, rad, b, w));
                assert!(prev.is_none(), "duplicate row {}/{name} in msis_table.txt", cols[0]);
            }
        }
        // Bayer limb camera rows (zkDarkroom): one-sided rows of registered profiles are gated;
        // two-sided rows and the unsplit 14-bit counterexample are tabled but not gated.
        let bayer_rows = crate::bayer::msis_table_rows();
        for (pname, c) in &bayer_rows {
            let est = estimate_msis_core_svp(c.inst.rank, D, logq, c.inst.l2_radius.log2(), None)
                .unwrap_or_else(|| panic!("{pname}/{}: MSIS estimate failed", c.inst.name));
            if pname.starts_with("zd_bayer_") && c.scope == crate::bayer::MsisScope::OneSided {
                assert!(
                    est.b >= 500 && est.quantum_bits >= 132.5,
                    "{pname}/{} failed beta_SVP >= 500: b={}",
                    c.inst.name,
                    est.b
                );
            }
            let got = parsed_rows
                .get(&(pname.clone(), c.inst.name.clone()))
                .unwrap_or_else(|| panic!("missing {pname}/{} in tools/msis_table.txt", c.inst.name));
            assert_eq!(
                *got,
                (c.inst.rank, c.inst.width, c.inst.l2_radius as u64, est.b, est.w),
                "tools/msis_table.txt mismatch on {pname}/{}",
                c.inst.name
            );
        }
        assert_eq!(
            parsed_rows.len(),
            total_matrices + bayer_rows.len(),
            "tools/msis_table.txt row count ({}) must equal total tabled matrices ({total_matrices} + {})",
            parsed_rows.len(),
            bayer_rows.len()
        );
        for &id in REGISTERED_EDIT_PROFILE_IDS {
            let pname = profile_table_name(id);
            let prof = registered_edit_profile(id).unwrap();
            for inst in prof.msis_instances() {
                let est = estimate_msis_core_svp(inst.rank, D, logq, inst.l2_radius.log2(), None)
                    .unwrap();
                let got = parsed_rows
                    .get(&(pname.to_string(), inst.name.clone()))
                    .unwrap_or_else(|| panic!("missing {pname}/{} in tools/msis_table.txt", inst.name));
                assert_eq!(
                    *got,
                    (inst.rank, inst.width, inst.l2_radius as u64, est.b, est.w),
                    "tools/msis_table.txt mismatch on {pname}/{}",
                    inst.name
                );
            }
        }

        // 4. Cross-check against tools/msis_estimate.py and tools/gen_msis_table.py via python3 when available.
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/msis_estimate.py");
        let gen_script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/gen_msis_table.py");
        if script.is_file() {
            match Command::new("python3")
                .args([
                    script.to_str().unwrap(),
                    "--file",
                    table_path.to_str().unwrap(),
                ])
                .output()
            {
                Ok(out) if out.status.success() => {
                    eprintln!(
                        "MSIS_GATE_PYTHON3_CROSSCHECK OK: tools/msis_estimate.py verified all {total_matrices} rows of tools/msis_table.txt"
                    );
                }
                Ok(out) => {
                    panic!(
                        "python3 tools/msis_estimate.py --file tools/msis_table.txt failed ({}):\n{}",
                        out.status,
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
                Err(err) => {
                    eprintln!("MSIS_GATE_PYTHON3_CROSSCHECK SKIPPED (python3 unavailable: {err})");
                }
            }
        }
        if gen_script.is_file() {
            if let Ok(out) = Command::new("python3")
                .args([
                    gen_script.to_str().unwrap(),
                    "--check",
                    table_path.to_str().unwrap(),
                ])
                .output()
            {
                assert!(
                    out.status.success(),
                    "python3 tools/gen_msis_table.py --check failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}
