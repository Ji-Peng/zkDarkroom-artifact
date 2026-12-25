//! Deterministic edit-profile builder.
//!
//! An edit profile is a pure function of public data. Every profile, registered or not, is
//! assembled by [`build_edit_profile`] from a [`ProfileDesign`]: the camera commitment profile,
//! the edit family, the remainder bit-plane layout, the root ranks and split base, and the fold
//! schedule design. All seeds, root bounds, fold norm bounds, and terminal bounds are then
//! computed deterministically, so the design is the complete list of free choices.
//!
//! Two kinds of design exist:
//! - **Registered designs** ([`registered_design`]): the 42 frozen profiles (3 capture tiers x 7
//!   edit families x {non-ZK, ZK}). Their arities and ranks were tuned once for proof size and
//!   are kept frozen so existing proofs stay byte-identical.
//! - **Derived designs** ([`derived_edit_profile`]): any camera layout and edit geometry. The
//!   free choices follow fixed rules (below), every rank is raised until each Module-SIS matrix
//!   of the profile reaches `beta_SVP >= 500` under the in-crate Core-SVP estimate
//!   ([`crate::profile::estimate_msis_core_svp`]), and the result is cached.
//!
//! Rules for derived designs:
//! 1. Camera layout: `n = ceil(W * H * C / 64)` ring elements, `m_v` the largest power of two
//!    `<= n / 128` (at least `64`), `r_v = ceil(n / m_v)` (so `128 <= r_v <= 256` unless
//!    `m_v = 64`). This rule reproduces the three registered capture tiers from their reference
//!    geometries (`6000x5000x3`, `4000x3000x3`, `2048x1536x3`). Camera ranks are the smallest
//!    `(kappa, kappa2) >= (12, 5)` for which the crop profile of that camera passes the gate.
//! 2. Remainder layout (edits with divisor `D > 1`): `l = ceil(log2 D)` bit planes,
//!    `n_w = ceil(|w| / 64)`, and `m_rem` the power of two minimising the root witness cost
//!    `(8 kappa_rem + 32) * l * ceil(n_w / m_rem) + 2 m_rem`; `r_plane = ceil(n_w / m_rem)`.
//!    If no design passes the gate with this layout (the remainder norm enters the camera
//!    radii), `m_rem` doubles until one does; the first such layout is canonical.
//! 3. Root split base `b_{z,v}`: the first of `1024, 768, 512, 384, 256` for which both camera
//!    matrices pass the gate (registered 30 MP remainder edits use `768` by the same criterion).
//! 4. Fold arities: 5 non-ZK levels (`r_term = 5`) or 6 ZK levels (`r_term = 3`), chosen by
//!    coordinate descent on the exact serialized fold-plus-terminal size, `r_l in 2..=64`;
//!    non-ZK levels split `z` with base `2048` when `r_l >= 7` and `1024` otherwise.
//! 5. Ranks: start from the registered rank floors and raise every rank whose matrix fails the
//!    gate; arities are re-optimised once with the final ranks and the gate is re-checked.
//!
//! A verifier therefore obtains the profile from the public statement alone
//! ([`edit_profile_for_statement`]): the signed camera message fixes the camera profile (a
//! registered tier by identifier, or a derived layout recomputed from `(W, H, C)`), and the edit
//! description fixes the edit family and remainder layout. No profile registry is consulted for
//! derived profiles, and derivation is cached per `(camera, family, remainder layout)`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::compress::{
    checked_edit_root_witness_len, EditRootConfig, ZkCropRootLayout, ZkEditRootLayout,
    CROP_Z_SPLIT_BASE, DEFAULT_KAPPA_ALG, DEFAULT_KAPPA_BREM, DEFAULT_KAPPA_DREM,
    DEFAULT_KAPPA_DW, DEFAULT_KAPPA_REM, REM_Z_SPLIT_BASE, ZkLookupRootSpec,
};
use crate::edit::EditDesc;
use crate::fold::{Schedule, MAX_LEVEL_RANK};
use crate::greyhound;
use crate::profile::{
    derive_registered_seed, estimate_msis_core_svp, msis_modulus_log2, registered_camera_profile,
    rem_bitplane_params, select_registered_edit_profile_for_camera, CameraProfile,
    CameraProfileId, CameraSignedMsg, EditKind, EditProfile, MsisInstance, PixelFormat, ProfileId,
    HC_30MP_REM_Z_SPLIT_BASE,
};
use crate::rangeproof::overlap_weights;
use crate::rel::{derive_matrix_seed, derive_matrix_seed_ntt};
use crate::ring::D;
use crate::xof::Shake256;

/// Minimum BKZ block size every Module-SIS matrix of a profile must reach.
pub const MSIS_GATE_BLOCK: usize = 500;
/// Minimum quantum Core-SVP bits (`0.265 * MSIS_GATE_BLOCK`).
pub const MSIS_GATE_QUANTUM_BITS: f64 = 132.5;

const DERIVED_CAMERA_SEED_DOMAIN: &[u8] = b"zkdrk-camera-profile-seed-derived-v1";
const DERIVED_EDIT_SEED_DOMAIN: &[u8] = b"zkdrk-edit-profile-seed-derived-v1";
const SPLIT_BASE_CANDIDATES: [i64; 5] = [CROP_Z_SPLIT_BASE, 768, 512, 384, 256];
const MIN_CAMERA_M: usize = 64;
const MAX_DESIGN_RANK: usize = 64;

/// Remainder bit-plane layout `(m_rem, r_plane, l_planes)` of an edit with divisor `D > 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RemLayout {
    pub m_rem: usize,
    pub r_plane: usize,
    pub l_planes: usize,
}

/// Root commitment ranks of an edit profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootRanks {
    pub kappa_dw: usize,
    pub kappa_alg: usize,
    pub kappa_rem: usize,
    pub kappa_brem: usize,
    pub kappa_drem: usize,
    /// Ranks `(A, B, D)` of the internal byte commitment (development profiles only).
    pub kappa_aw1: usize,
    pub kappa_bw1: usize,
    pub kappa_dw1: usize,
    /// Ranks of the uplink DCT block (Hop 1 profiles only): output partial evaluations, the
    /// remainder planes `(A, B, D)` and the DCT mask commitment.
    pub kappa_dout: usize,
    pub kappa_aremd: usize,
    pub kappa_bremd: usize,
    pub kappa_dremd: usize,
    pub kappa_algd: usize,
}

impl Default for RootRanks {
    fn default() -> Self {
        Self {
            kappa_dw: DEFAULT_KAPPA_DW,
            kappa_alg: DEFAULT_KAPPA_ALG,
            kappa_rem: DEFAULT_KAPPA_REM,
            kappa_brem: DEFAULT_KAPPA_BREM,
            kappa_drem: DEFAULT_KAPPA_DREM,
            kappa_aw1: DEFAULT_KAPPA_REM,
            kappa_bw1: DEFAULT_KAPPA_BREM,
            kappa_dw1: DEFAULT_KAPPA_DREM,
            kappa_dout: DEFAULT_KAPPA_DW,
            kappa_aremd: DEFAULT_KAPPA_REM,
            kappa_bremd: DEFAULT_KAPPA_BREM,
            kappa_dremd: DEFAULT_KAPPA_DREM,
            kappa_algd: DEFAULT_KAPPA_ALG,
        }
    }
}

/// Layout of an internal byte commitment to `len` bytes: `m` columns (a power of two), `r`
/// chunks with `64 m r >= len`, and the split base of its Stage-1 response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteLayout {
    pub m: usize,
    pub r: usize,
    pub split_base: i64,
}

/// Split bases tried for the Stage-1 response of a byte commitment.
const BYTE_SPLIT_BASES: [i64; 4] = [512, 768, 1024, 1536];

/// Byte-commitment layout for `len` bytes opened at a point of `vars` coordinates
/// (`6 + log2(m) + ceil(log2(r)) <= vars`). Each candidate `(m, split base)` is scored by the
/// worst-case squared norm the block adds to the root witness (`8 kappa r` centered digit
/// rings, the split response of `64 m` centered bytes under operator-norm-`27` challenges, and
/// `32 r` balanced partial-evaluation digit rings) and by the rings it adds (`(8 kappa + 32) r +
/// 2 m`); the smallest block within 10% of the least squared norm is taken.
pub fn byte_layout_for(len: usize, vars: usize) -> Option<ByteLayout> {
    let n = len.div_ceil(D).max(1);
    let kappa = DEFAULT_KAPPA_REM as f64;
    let mut cands: Vec<(f64, usize, ByteLayout)> = Vec::new();
    let mut m = 64usize;
    while m <= (1 << 20) {
        let r = n.div_ceil(m);
        let bits = 6 + m.trailing_zeros() as usize + r.next_power_of_two().trailing_zeros() as usize;
        if bits <= vars {
            for &b in &BYTE_SPLIT_BASES {
                let dm = (D * m) as f64;
                let z = 27.0 * (r as f64) * 128.0 * dm.sqrt();
                let z0 = dm.sqrt() * (b as f64) / 2.0;
                let z1 = (z + z0) / (b as f64);
                let t = 8.0 * kappa * (r as f64) * (D as f64) * 128.0 * 128.0;
                let w = 32.0 * (r as f64) * (D as f64) * 128.0 * 128.0;
                let sq = t + w + z0 * z0 + z1 * z1;
                let size = (8 * DEFAULT_KAPPA_REM + 32) * r + 2 * m;
                cands.push((sq, size, ByteLayout { m, r, split_base: b }));
            }
        }
        if r == 1 {
            break;
        }
        m *= 2;
    }
    let min_sq = cands.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    cands
        .into_iter()
        .filter(|c| c.0 <= 1.1 * min_sq)
        .min_by(|a, b| a.1.cmp(&b.1).then(a.0.total_cmp(&b.0)))
        .map(|c| c.2)
}

/// Commitment parameters of the internal byte commitment of a development profile.
pub(crate) fn byte_commit_params(
    edit_seed: &[u8; 32],
    kappa: usize,
    kappa2: usize,
    bl: ByteLayout,
) -> greyhound::Params {
    let (beta_sq, linf_cap) = crate::challenge::lane_honest_bounds(bl.m, bl.r, 128);
    greyhound::Params {
        kappa,
        kappa2,
        m: bl.m,
        r: bl.r,
        seed_a: derive_matrix_seed_ntt(edit_seed, 0, b"ed_Aw1"),
        seed_b: derive_matrix_seed_ntt(edit_seed, 0, b"ed_Bw1"),
        beta_sq,
        linf_cap,
    }
}

/// Fixed shape of the uplink DCT block of a Hop 1 profile: the output commitment (its ranks
/// and seeds belong to the next hop's input) and the remainder plane layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DctBlockDesign {
    pub out: crate::compress::ZkByteParams,
    pub out_r_plane: usize,
    pub out_seed_b_blind: [u8; 32],
    /// `SC2` variables over the output planes (`6 + log2 m + ceil(log2 r_plane)`).
    pub out_ell_plane: usize,
    pub rem: RemLayout,
}

impl DctBlockDesign {
    /// `SC2` variables of the block: the larger of the output and remainder plane domains.
    pub fn ell_q(&self) -> usize {
        let ell_rem = 6
            + self.rem.m_rem.trailing_zeros() as usize
            + self.rem.r_plane.next_power_of_two().trailing_zeros() as usize;
        self.out_ell_plane.max(ell_rem)
    }
}

/// Remainder plane parameters of the uplink DCT block.
pub(crate) fn dct_rem_params(edit_seed: &[u8; 32], kappa: usize, kappa2: usize, rl: RemLayout) -> greyhound::Params {
    let r = rl.r_plane * rl.l_planes;
    let (beta_sq, linf_cap) = crate::challenge::lane_honest_bounds(rl.m_rem, r, 1);
    greyhound::Params {
        kappa,
        kappa2,
        m: rl.m_rem,
        r,
        seed_a: derive_matrix_seed_ntt(edit_seed, 0, b"ed_Aremd"),
        seed_b: derive_matrix_seed_ntt(edit_seed, 0, b"ed_Bremd"),
        beta_sq,
        linf_cap,
    }
}

/// Uplink DCT block configuration of a design (segment bounds are filled in by the root
/// configuration).
fn dct_root_config(d: &ProfileDesign, bl: ByteLayout) -> Option<crate::hop1_dct::ZkDctRootConfig> {
    use crate::rel::derive_matrix_seed_256_ntt;
    let dd = d.dct?;
    let seed = &d.edit_seed;
    let rr = &d.ranks;
    let pr = dct_rem_params(seed, rr.kappa_aremd, rr.kappa_bremd, dd.rem);
    let ell_d = 6 + bl.m.trailing_zeros() as usize + bl.r.next_power_of_two().trailing_zeros() as usize;
    Some(crate::hop1_dct::ZkDctRootConfig {
        out: dd.out,
        out_r_plane: dd.out_r_plane,
        out_seed_b_blind: dd.out_seed_b_blind,
        kappa_dout: rr.kappa_dout,
        split_base_out: crate::hop2::HOP_Z_SPLIT_BASE,
        rem: crate::compress::ZkByteParams::from_params(&pr),
        rem_r_plane: dd.rem.r_plane,
        l_rem: dd.rem.l_planes,
        kappa_drem: rr.kappa_dremd,
        split_base_rem: REM_Z_SPLIT_BASE,
        kappa_alg: rr.kappa_algd,
        ell_d,
        ell_q: dd.ell_q(),
        seed_dout_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Dout"),
        seed_dout_blind_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Dout_blind"),
        seed_brem_blind_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Bremd_blind"),
        seed_drem_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Dremd"),
        seed_drem_blind_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Dremd_blind"),
        seed_dalg_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Dalgd"),
        seed_dalg_blind_256: derive_matrix_seed_256_ntt(seed, 0, b"zk_ed_Dalgd_blind"),
        seg_beta: [0; crate::hop1_dct::HOP1_SEGMENTS],
    })
}

/// Fold-schedule design: either a frozen registered schedule or explicit arities and ranks.
#[derive(Clone)]
pub enum ScheduleDesign {
    /// Frozen registered non-ZK schedule constructor (arities, ranks, and bounds fixed).
    FrozenNonZk(fn(&[u8; 32]) -> Schedule),
    /// Frozen registered ZK schedule constructor taking `(edit_seed, n_0, beta_0)`.
    FrozenZk(fn(&[u8; 32], usize, u64) -> Schedule),
    /// Non-ZK levels `(r, kappa_a, kappa_b, kappa_d, split_base)` and terminal `(r_term, kappa_term)`.
    NonZk { levels: Vec<(usize, usize, usize, usize, i64)>, r_term: usize, kappa_term: usize },
    /// ZK arities, per-level ranks `(kappa_a, kappa_b, kappa_d)`, and terminal ranks.
    Zk {
        r_sched: [usize; 6],
        ranks: [(usize, usize, usize); 6],
        kappa_term: usize,
        kappa_mu: usize,
    },
}

impl std::fmt::Debug for ScheduleDesign {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScheduleDesign::FrozenNonZk(_) => write!(f, "FrozenNonZk"),
            ScheduleDesign::FrozenZk(_) => write!(f, "FrozenZk"),
            ScheduleDesign::NonZk { levels, r_term, kappa_term } => {
                write!(f, "NonZk {{ levels: {levels:?}, r_term: {r_term}, kappa_term: {kappa_term} }}")
            }
            ScheduleDesign::Zk { r_sched, ranks, kappa_term, kappa_mu } => write!(
                f,
                "Zk {{ r_sched: {r_sched:?}, ranks: {ranks:?}, kappa_term: {kappa_term}, kappa_mu: {kappa_mu} }}"
            ),
        }
    }
}

/// Complete list of free choices of an edit profile.
#[derive(Clone, Debug)]
pub struct ProfileDesign {
    pub id: ProfileId,
    pub kind: EditKind,
    pub camera: CameraProfile,
    pub edit_seed: [u8; 32],
    pub rem: Option<RemLayout>,
    /// Table-lookup block of `u_alg` (zero-knowledge development profiles only).
    pub lookup: Option<ZkLookupRootSpec>,
    /// Internal byte commitment to the developed image (zero-knowledge development profiles
    /// with a lookup only).
    pub w1: Option<ByteLayout>,
    /// Uplink DCT block opening the byte commitment at a second point (Hop 1 profiles only).
    pub dct: Option<DctBlockDesign>,
    pub ranks: RootRanks,
    pub split_base_v: i64,
    pub schedule: ScheduleDesign,
}

/// Root configuration, remainder parameters, root witness length `N_0`, and (ZK) `ell_norm_0`.
struct Root {
    cfg: EditRootConfig,
    params_rem: Option<greyhound::Params>,
    n_0: usize,
    ell_norm_0: usize,
}

fn build_root(d: &ProfileDesign) -> Option<Root> {
    let pv = &d.camera.params;
    let seed = &d.edit_seed;
    let rr = &d.ranks;
    let params_rem = d.rem.map(|rl| {
        rem_bitplane_params(seed, rr.kappa_rem, rr.kappa_brem, rl.m_rem, rl.r_plane * rl.l_planes)
    });
    if d.lookup.is_some() && !(d.camera.zk && d.kind == EditKind::Develop && d.rem.is_some()) {
        return None;
    }
    if (d.w1.is_some() && d.lookup.is_none()) || (d.dct.is_some() && d.w1.is_none()) {
        return None;
    }
    if d.camera.zk {
        let rem_spec = match (&params_rem, d.rem) {
            (Some(pr), Some(rl)) => {
                Some((pr, rl.r_plane, rl.l_planes, rr.kappa_drem, REM_Z_SPLIT_BASE))
            }
            _ => None,
        };
        let w1_spec = d.w1.map(|bl| {
            (byte_commit_params(seed, rr.kappa_aw1, rr.kappa_bw1, bl), rr.kappa_dw1, bl.split_base)
        });
        let w1_layout_spec = w1_spec
            .as_ref()
            .map(|(pb, kd, _)| (crate::compress::ZkByteParams::from_params(pb), *kd));
        let dct_cfg = match (d.dct, d.w1) {
            (Some(_), Some(bl)) => Some(dct_root_config(d, bl)?),
            _ => None,
        };
        // Reject designs whose ZK layout is undefined before the asserting constructor runs.
        ZkEditRootLayout::compute_full_dct(
            pv,
            rr.kappa_dw,
            rr.kappa_alg,
            crate::compress::ROOT_BLIND_BITS,
            crate::compress::ROOT_BLIND_BITS,
            rem_spec.map(|(pr, rp, lp, kd, _)| {
                (pr, rp, lp, kd, crate::compress::ROOT_BLIND_BITS, crate::compress::ROOT_BLIND_BITS)
            }),
            None,
            d.lookup,
            w1_layout_spec.as_ref().map(|(pb, kd)| {
                (pb, *kd, crate::compress::ROOT_BLIND_BITS, crate::compress::ROOT_BLIND_BITS)
            }),
            dct_cfg.as_ref(),
        )?;
        let cfg = EditRootConfig::for_develop_zk(
            pv,
            seed,
            rr.kappa_dw,
            rr.kappa_alg,
            d.split_base_v,
            rem_spec,
            None,
            d.lookup,
            w1_spec,
            dct_cfg,
        );
        let n_0 = match d.rem {
            None => ZkCropRootLayout::from_config(pv, &cfg)?.num_vars,
            Some(rl) => {
                ZkEditRootLayout::from_config(pv, params_rem.as_ref(), rl.r_plane, rl.l_planes, &cfg)?
                    .num_vars
            }
        };
        let ell_norm_0 = cfg.zk_cfg.as_ref()?.ell_norm_0;
        Some(Root { cfg, params_rem, n_0, ell_norm_0 })
    } else {
        let seed_dw = derive_matrix_seed_ntt(seed, 0, b"ed_Dw");
        let seed_drem = derive_matrix_seed_ntt(seed, 0, b"ed_Drem");
        let cfg = EditRootConfig::for_params(
            pv,
            rr.kappa_dw,
            seed_dw,
            d.split_base_v,
            params_rem.as_ref().map(|pr| (pr, rr.kappa_drem, seed_drem, REM_Z_SPLIT_BASE)),
        );
        let n_0 = checked_edit_root_witness_len(
            pv.kappa,
            pv.r,
            pv.m,
            params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
        )?;
        Some(Root { cfg, params_rem, n_0, ell_norm_0: 0 })
    }
}

fn build_schedule(d: &ProfileDesign, n_0: usize, beta_0: u64) -> Option<Schedule> {
    match &d.schedule {
        ScheduleDesign::FrozenNonZk(f) => Some(f(&d.edit_seed)),
        ScheduleDesign::FrozenZk(f) => Some(f(&d.edit_seed, n_0, beta_0)),
        ScheduleDesign::NonZk { levels, r_term, kappa_term } => {
            Schedule::try_nonzk_from_design(&d.edit_seed, n_0, beta_0, levels, *r_term, *kappa_term)
        }
        ScheduleDesign::Zk { r_sched, ranks, kappa_term, kappa_mu } => Schedule::try_zk_6level(
            n_0,
            beta_0,
            &d.edit_seed,
            *r_sched,
            *ranks,
            *kappa_term,
            *kappa_mu,
        ),
    }
}

/// Assemble the edit profile fixed by `d`. Returns `None` if the design is structurally invalid.
pub fn build_edit_profile(d: &ProfileDesign) -> Option<EditProfile> {
    if d.camera.zk != matches!(d.schedule, ScheduleDesign::FrozenZk(_) | ScheduleDesign::Zk { .. })
    {
        return None;
    }
    let root = build_root(d)?;
    let schedule = build_schedule(d, root.n_0, root.cfg.beta_0)?;
    let (r_plane, l_planes) = d.rem.map_or((0, 0), |rl| (rl.r_plane, rl.l_planes));
    Some(EditProfile::from_parts(
        d.id,
        d.kind,
        d.camera.clone(),
        d.edit_seed,
        root.params_rem,
        r_plane,
        l_planes,
        root.cfg,
        schedule,
    ))
}

type RegisteredRow = (
    EditKind,
    fn() -> CameraProfile,
    &'static [u8],
    Option<(usize, usize, usize)>,
    i64,
    ScheduleDesign,
);

/// Design of a registered (frozen) edit profile, or `None` for unregistered identifiers.
pub fn registered_design(id: ProfileId) -> Option<ProfileDesign> {
    let row: RegisteredRow = match id {
        ProfileId::HonestCameraCrop30Mp => (
            EditKind::Crop,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-crop-30mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_30mp),
        ),
        ProfileId::HonestCameraCrop3Mp => (
            EditKind::Crop,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-crop-3mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_3mp),
        ),
        ProfileId::HonestCameraGrayscale30Mp => (
            EditKind::Grayscale,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-grayscale-30mp-v2",
            Some((16384, 29, 7)),
            HC_30MP_REM_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_grayscale_30mp),
        ),
        ProfileId::HonestCameraBoxBlur30Mp => (
            EditKind::BoxBlur,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-boxblur-30mp-v2",
            Some((32768, 43, 4)),
            HC_30MP_REM_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_boxblur_30mp),
        ),
        ProfileId::HonestCameraResize1080p30Mp => (
            EditKind::Resize,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-resize-1080p-30mp-v2",
            Some((16384, 6, 21)),
            HC_30MP_REM_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_resize_1080p_30mp),
        ),
        ProfileId::HonestCameraGrayscale3Mp => (
            EditKind::Grayscale,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-grayscale-3mp-v2",
            Some((2048, 24, 7)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_grayscale_3mp),
        ),
        ProfileId::HonestCameraBoxBlur3Mp => (
            EditKind::BoxBlur,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-boxblur-3mp-v2",
            Some((4096, 36, 4)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_boxblur_3mp),
        ),
        ProfileId::HonestCameraResize3Mp => (
            EditKind::Resize,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-resize-3mp-v2",
            Some((4096, 9, 20)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_resize_3mp),
        ),
        ProfileId::HonestCameraCrop12Mp => (
            EditKind::Crop,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-crop-12mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_12mp),
        ),
        ProfileId::HonestCameraGrayscale12Mp => (
            EditKind::Grayscale,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-grayscale-12mp-v2",
            Some((8192, 23, 7)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_grayscale_12mp),
        ),
        ProfileId::HonestCameraBoxBlur12Mp => (
            EditKind::BoxBlur,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-boxblur-12mp-v2",
            Some((16384, 35, 4)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_boxblur_12mp),
        ),
        ProfileId::HonestCameraResize1080p12Mp => (
            EditKind::Resize,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-resize-1080p-12mp-v2",
            Some((16384, 6, 21)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_resize_1080p_12mp),
        ),
        ProfileId::HonestCameraRedact30Mp => (
            EditKind::Redact,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-redact-30mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_30mp),
        ),
        ProfileId::HonestCameraRedact12Mp => (
            EditKind::Redact,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-redact-12mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_12mp),
        ),
        ProfileId::HonestCameraRedact3Mp => (
            EditKind::Redact,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-redact-3mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_3mp),
        ),
        ProfileId::HonestCameraCropRedact30Mp => (
            EditKind::CropRedact,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-crop-redact-30mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_30mp),
        ),
        ProfileId::HonestCameraCropRedact12Mp => (
            EditKind::CropRedact,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-crop-redact-12mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_12mp),
        ),
        ProfileId::HonestCameraCropRedact3Mp => (
            EditKind::CropRedact,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-crop-redact-3mp-v2",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_crop_3mp),
        ),
        ProfileId::HonestCameraCrop30MpZk => (
            EditKind::Crop,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-crop-30mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_30mp_zk),
        ),
        ProfileId::HonestCameraCrop12MpZk => (
            EditKind::Crop,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-crop-12mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_12mp_zk),
        ),
        ProfileId::HonestCameraCrop3MpZk => (
            EditKind::Crop,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-crop-3mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_3mp_zk),
        ),
        ProfileId::HonestCameraRedact30MpZk => (
            EditKind::Redact,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-redact-30mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_30mp_zk),
        ),
        ProfileId::HonestCameraRedact12MpZk => (
            EditKind::Redact,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-redact-12mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_12mp_zk),
        ),
        ProfileId::HonestCameraRedact3MpZk => (
            EditKind::Redact,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-redact-3mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_3mp_zk),
        ),
        ProfileId::HonestCameraCropRedact30MpZk => (
            EditKind::CropRedact,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-crop-redact-30mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_30mp_zk),
        ),
        ProfileId::HonestCameraCropRedact12MpZk => (
            EditKind::CropRedact,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-crop-redact-12mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_12mp_zk),
        ),
        ProfileId::HonestCameraCropRedact3MpZk => (
            EditKind::CropRedact,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-crop-redact-3mp-zk-v1",
            None,
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_crop_3mp_zk),
        ),
        ProfileId::HonestCameraGrayscale30MpZk => (
            EditKind::Grayscale,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-grayscale-30mp-zk-v1",
            Some((16384, 29, 7)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_grayscale_30mp_zk),
        ),
        ProfileId::HonestCameraBoxBlur30MpZk => (
            EditKind::BoxBlur,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-boxblur-30mp-zk-v1",
            Some((32768, 43, 4)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_boxblur_30mp_zk),
        ),
        ProfileId::HonestCameraResize1080p30MpZk => (
            EditKind::Resize,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-resize-1080p-30mp-zk-v1",
            Some((16384, 6, 21)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_resize_1080p_30mp_zk),
        ),
        ProfileId::HonestCameraGrayscale12MpZk => (
            EditKind::Grayscale,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-grayscale-12mp-zk-v1",
            Some((8192, 23, 7)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_grayscale_12mp_zk),
        ),
        ProfileId::HonestCameraBoxBlur12MpZk => (
            EditKind::BoxBlur,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-boxblur-12mp-zk-v1",
            Some((16384, 35, 4)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_boxblur_12mp_zk),
        ),
        ProfileId::HonestCameraResize1080p12MpZk => (
            EditKind::Resize,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-resize-1080p-12mp-zk-v1",
            Some((16384, 6, 21)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_resize_1080p_12mp_zk),
        ),
        ProfileId::HonestCameraGrayscale3MpZk => (
            EditKind::Grayscale,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-grayscale-3mp-zk-v1",
            Some((2048, 24, 7)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_grayscale_3mp_zk),
        ),
        ProfileId::HonestCameraBoxBlur3MpZk => (
            EditKind::BoxBlur,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-boxblur-3mp-zk-v1",
            Some((4096, 36, 4)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_boxblur_3mp_zk),
        ),
        ProfileId::HonestCameraResize3MpZk => (
            EditKind::Resize,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-resize-3mp-zk-v1",
            Some((4096, 9, 20)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_resize_3mp_zk),
        ),
        ProfileId::HonestCameraDownscale2x30Mp => (
            EditKind::Downscale2x,
            CameraProfile::hc_30mp,
            b"zkdrk-edit-profile-seed-hc-downscale2x-30mp-v1",
            Some((8192, 43, 2)),
            HC_30MP_REM_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_downscale2x_30mp),
        ),
        ProfileId::HonestCameraDownscale2x12Mp => (
            EditKind::Downscale2x,
            CameraProfile::hc_12mp,
            b"zkdrk-edit-profile-seed-hc-downscale2x-12mp-v1",
            Some((4096, 35, 2)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_downscale2x_12mp),
        ),
        ProfileId::HonestCameraDownscale2x3Mp => (
            EditKind::Downscale2x,
            CameraProfile::hc_3mp,
            b"zkdrk-edit-profile-seed-hc-downscale2x-3mp-v1",
            Some((2048, 18, 2)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenNonZk(Schedule::hc_downscale2x_3mp),
        ),
        ProfileId::HonestCameraDownscale2x30MpZk => (
            EditKind::Downscale2x,
            CameraProfile::hc_cam_30mp_zk,
            b"zkdrk-edit-profile-seed-hc-downscale2x-30mp-zk-v1",
            Some((8192, 43, 2)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_downscale2x_30mp_zk),
        ),
        ProfileId::HonestCameraDownscale2x12MpZk => (
            EditKind::Downscale2x,
            CameraProfile::hc_cam_12mp_zk,
            b"zkdrk-edit-profile-seed-hc-downscale2x-12mp-zk-v1",
            Some((4096, 35, 2)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_downscale2x_12mp_zk),
        ),
        ProfileId::HonestCameraDownscale2x3MpZk => (
            EditKind::Downscale2x,
            CameraProfile::hc_cam_3mp_zk,
            b"zkdrk-edit-profile-seed-hc-downscale2x-3mp-zk-v1",
            Some((2048, 18, 2)),
            CROP_Z_SPLIT_BASE,
            ScheduleDesign::FrozenZk(Schedule::hc_downscale2x_3mp_zk),
        ),
        ProfileId::DerivedEdit | ProfileId::DerivedEditZk | ProfileId::InsecureTestOnly => {
            return None
        }
    };
    let (kind, camera_fn, seed_label, rem, split_base_v, schedule) = row;
    Some(ProfileDesign {
        id,
        kind,
        camera: camera_fn(),
        edit_seed: derive_registered_seed(seed_label),
        rem: rem.map(|(m_rem, r_plane, l_planes)| RemLayout { m_rem, r_plane, l_planes }),
        lookup: None,
        w1: None,
        dct: None,
        ranks: RootRanks::default(),
        split_base_v,
        schedule,
    })
}

/// Registered edit profile assembled from its frozen design.
pub fn registered_edit_profile_from_design(id: ProfileId) -> Option<EditProfile> {
    build_edit_profile(&registered_design(id)?)
}

// ---------------------------------------------------------------------------------------------
// Rules for derived designs.
// ---------------------------------------------------------------------------------------------

/// Camera layout `(m_v, r_v)` for an input of `input_bytes` bytes (rule 1 of the module docs).
pub fn camera_layout_for_input(input_bytes: usize) -> Option<(usize, usize)> {
    if input_bytes == 0 {
        return None;
    }
    let n = input_bytes.div_ceil(D);
    let target = (n / 128).max(1);
    let m = (1usize << (usize::BITS - 1 - target.leading_zeros())).max(MIN_CAMERA_M);
    Some((m, n.div_ceil(m)))
}

/// Whether `(m, r)` is an output of [`camera_layout_for_input`] for some input size.
pub fn is_canonical_camera_layout(m: usize, r: usize) -> bool {
    m.is_power_of_two()
        && m >= MIN_CAMERA_M
        && (1..=256).contains(&r)
        && (m == MIN_CAMERA_M || r >= 128)
        && D.checked_mul(m).and_then(|v| v.checked_mul(r)).is_some()
}

/// Remainder layout for `desc` (rule 2): `Some(None)` for divisor-1 edits, `Some(Some(layout))`
/// for remainder edits, `None` for invalid descriptions.
pub fn rem_layout_for_desc(desc: &EditDesc) -> Option<Option<RemLayout>> {
    if !desc.is_valid() {
        return None;
    }
    let divisor = desc.divisor();
    if divisor <= 1 {
        return Some(None);
    }
    rem_layout_for_output(desc.output_len()?, divisor).map(Some)
}

/// Cost-minimising remainder layout (rule 2) for `m_w` output values with divisor `D > 1`.
pub fn rem_layout_for_output(m_w: usize, divisor: u64) -> Option<RemLayout> {
    if divisor <= 1 {
        return None;
    }
    rem_layout_for_planes(m_w, overlap_weights(divisor).len())
}

/// Cost-minimising remainder layout for `l_planes` bit-planes of `m_w` values.
pub fn rem_layout_for_planes(m_w: usize, l_planes: usize) -> Option<RemLayout> {
    if l_planes == 0 {
        return None;
    }
    let n_w = m_w.div_ceil(D).max(1);
    let per_chunk = (8 * DEFAULT_KAPPA_REM + 32) * l_planes;
    let mut best: Option<(usize, usize)> = None;
    let mut m = 64usize;
    while m <= (1 << 22) {
        let r_plane = n_w.div_ceil(m);
        let cost = per_chunk * r_plane + 2 * m;
        if best.is_none_or(|(_, c)| cost < c) {
            best = Some((m, cost));
        }
        if r_plane == 1 {
            break;
        }
        m *= 2;
    }
    let (m_rem, _) = best?;
    Some(RemLayout { m_rem, r_plane: n_w.div_ceil(m_rem), l_planes })
}

/// Remainder layouts tried in order for `desc`: the cost-minimising layout of rule 2, then
/// layouts with `m_rem` doubled until a single chunk per plane remains.
pub fn rem_layout_candidates(desc: &EditDesc) -> Option<Vec<RemLayout>> {
    let Some(first) = rem_layout_for_desc(desc)? else {
        return Some(Vec::new());
    };
    let n_w = desc.output_len()?.div_ceil(D).max(1);
    let mut out = vec![first];
    let mut m_rem = first.m_rem;
    while n_w.div_ceil(m_rem) > 1 && m_rem < (1 << 22) {
        m_rem *= 2;
        out.push(RemLayout { m_rem, r_plane: n_w.div_ceil(m_rem), l_planes: first.l_planes });
    }
    Some(out)
}

/// Canonical remainder layout of `desc` under a trusted `camera`: `Some(None)` for divisor-1
/// edits, otherwise the first candidate of [`rem_layout_candidates`] that admits a derived
/// design; `None` if no candidate does.
pub fn canonical_rem_layout(camera: &CameraProfile, desc: &EditDesc) -> Option<Option<RemLayout>> {
    let cands = rem_layout_candidates(desc)?;
    if cands.is_empty() {
        return Some(None);
    }
    let kind = EditKind::from_desc(desc);
    cands.into_iter().find(|&c| derived_edit_profile(camera, kind, Some(c)).is_some()).map(Some)
}

fn kind_needs_rem(kind: EditKind) -> bool {
    !matches!(kind, EditKind::Crop | EditKind::Redact | EditKind::CropRedact)
}

fn derived_camera_seed(m: usize, r: usize, kappa: usize, kappa2: usize, zk: bool) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(DERIVED_CAMERA_SEED_DOMAIN);
    for v in [m, r, kappa, kappa2] {
        xof.absorb(&(v as u64).to_le_bytes());
    }
    xof.absorb(&[zk as u8]);
    let mut out = [0u8; 32];
    xof.squeeze(&mut out);
    out
}

fn make_derived_camera(m: usize, r: usize, kappa: usize, kappa2: usize, zk: bool) -> CameraProfile {
    let cam_seed = derived_camera_seed(m, r, kappa, kappa2, zk);
    let seed_a = derive_matrix_seed(&cam_seed, 0, b"cam_A0");
    let seed_b = derive_matrix_seed(&cam_seed, 0, b"cam_Bv");
    let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(m, r);
    let params = greyhound::Params { kappa, kappa2, m, r, seed_a, seed_b, beta_sq, linf_cap };
    let id = if zk { CameraProfileId::DerivedCameraZk } else { CameraProfileId::DerivedCamera };
    CameraProfile::from_parts_with_zk(id, cam_seed, params, PixelFormat::RowMajorInterleavedU8Rgb, zk)
}

fn derived_edit_seed(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
    lookup: Option<ZkLookupRootSpec>,
) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(DERIVED_EDIT_SEED_DOMAIN);
    xof.absorb(&camera.camera_digest);
    xof.absorb(&[kind as u8, camera.zk as u8]);
    match rem {
        Some(rl) => {
            xof.absorb(&[1u8]);
            for v in [rl.m_rem, rl.r_plane, rl.l_planes] {
                xof.absorb(&(v as u64).to_le_bytes());
            }
        }
        None => xof.absorb(&[0u8]),
    }
    if let Some(l) = lookup {
        xof.absorb(b"lookup");
        xof.absorb(&(l.mask_scalars as u64).to_le_bytes());
        xof.absorb(&(l.mult_len as u64).to_le_bytes());
    }
    let mut out = [0u8; 32];
    xof.squeeze(&mut out);
    out
}

/// Whether `inst` reaches `beta_SVP >= 500` (and `>= 132.5` quantum bits) under the in-crate
/// Core-SVP estimate with unlimited ring columns.
pub fn msis_instance_passes(inst: &MsisInstance) -> bool {
    if inst.width <= inst.rank || inst.l2_radius.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
        return false;
    }
    match estimate_msis_core_svp(inst.rank, D, msis_modulus_log2(), inst.l2_radius.log2(), None) {
        Some(e) => e.b >= MSIS_GATE_BLOCK && e.quantum_bits >= MSIS_GATE_QUANTUM_BITS,
        None => false,
    }
}

/// Every Module-SIS instance of `p` that fails the gate.
pub fn msis_gate_failures(p: &EditProfile) -> Vec<MsisInstance> {
    p.msis_instances().into_iter().filter(|i| !msis_instance_passes(i)).collect()
}

fn schedule_arities(s: &ScheduleDesign) -> Vec<usize> {
    match s {
        ScheduleDesign::NonZk { levels, .. } => levels.iter().map(|l| l.0).collect(),
        ScheduleDesign::Zk { r_sched, .. } => r_sched.to_vec(),
        _ => Vec::new(),
    }
}

fn with_arities(s: &ScheduleDesign, ar: &[usize]) -> ScheduleDesign {
    match s {
        ScheduleDesign::NonZk { levels, r_term, kappa_term } => ScheduleDesign::NonZk {
            levels: levels
                .iter()
                .zip(ar)
                .map(|(&(_, ka, kb, kd, _), &r)| (r, ka, kb, kd, if r >= 7 { 2048 } else { 1024 }))
                .collect(),
            r_term: *r_term,
            kappa_term: *kappa_term,
        },
        ScheduleDesign::Zk { ranks, kappa_term, kappa_mu, .. } => {
            let mut r_sched = [0usize; 6];
            r_sched.copy_from_slice(ar);
            ScheduleDesign::Zk { r_sched, ranks: *ranks, kappa_term: *kappa_term, kappa_mu: *kappa_mu }
        }
        other => other.clone(),
    }
}

fn stage2_bytes(zk: bool, s: &Schedule, root: &Root) -> Option<usize> {
    if zk {
        s.checked_zk_expected_stage2_bytes(root.n_0, root.cfg.beta_0, root.ell_norm_0)
    } else {
        s.checked_expected_stage2_bytes(root.n_0, root.cfg.beta_0)
    }
}

/// Level shapes `(r, split base)` for arities `ar`: non-ZK levels split `z` with base `2048`
/// when `r >= 7` and `1024` otherwise; ZK levels keep their fixed split bases.
fn shapes(zk: bool, ar: &[usize]) -> Vec<(usize, Option<i64>)> {
    ar.iter().map(|&r| (r, (!zk).then_some(if r >= 7 { 2048 } else { 1024 }))).collect()
}

/// Coordinate descent on the serialized fold-plus-terminal size over `r_l in 2..=64` (rule 4).
/// Candidates are evaluated on a copy of one seeded schedule (seeds depend only on the level
/// index), which gives the same sizes as assembling every candidate from scratch.
fn optimise_arities(d: &mut ProfileDesign) -> Option<()> {
    let root = build_root(d)?;
    let zk = d.camera.zk;
    let mut ar = schedule_arities(&d.schedule);
    let template = match build_schedule(d, root.n_0, root.cfg.beta_0) {
        Some(t) => t,
        None => {
            // The starting arities are invalid; try varying one level at a time, then fall back
            // to the default arity guess for this `n_0` (keeping the current ranks).
            let mut found = None;
            'search: for l in 0..ar.len() {
                for r in 2..=64usize {
                    let mut cand = ar.clone();
                    cand[l] = r;
                    let trial =
                        ProfileDesign { schedule: with_arities(&d.schedule, &cand), ..d.clone() };
                    if let Some(t) = build_schedule(&trial, root.n_0, root.cfg.beta_0) {
                        found = Some((cand, t));
                        break 'search;
                    }
                }
            }
            if found.is_none() {
                let init_ar = schedule_arities(&initial_schedule(zk, d.kind, root.n_0));
                let trial =
                    ProfileDesign { schedule: with_arities(&d.schedule, &init_ar), ..d.clone() };
                if let Some(t) = build_schedule(&trial, root.n_0, root.cfg.beta_0) {
                    found = Some((init_ar, t));
                } else {
                    for r in 2..=64usize {
                        let mut cand = init_ar.clone();
                        cand[0] = r;
                        let trial = ProfileDesign {
                            schedule: with_arities(&d.schedule, &cand),
                            ..d.clone()
                        };
                        if let Some(t) = build_schedule(&trial, root.n_0, root.cfg.beta_0) {
                            found = Some((cand, t));
                            break;
                        }
                    }
                }
            }
            let (cand, t) = found?;
            ar = cand;
            d.schedule = with_arities(&d.schedule, &ar);
            t
        }
    };
    let eval = |a: &[usize]| -> Option<usize> {
        let s = template.with_level_shapes(&shapes(zk, a), root.n_0, root.cfg.beta_0)?;
        stage2_bytes(zk, &s, &root)
    };
    // A starting point outside the folded no-wrap range (block-reused levels) is replaced by
    // the first valid candidate of the descent.
    let mut best = match eval(&ar) {
        Some(b) => b,
        None if crate::fold::jl_tower_enabled() => usize::MAX,
        None => return None,
    };
    for _sweep in 0..4 {
        let mut changed = false;
        for l in 0..ar.len() {
            for r in 2..=64usize {
                if r == ar[l] {
                    continue;
                }
                let mut cand = ar.clone();
                cand[l] = r;
                if let Some(bytes) = eval(&cand) {
                    if bytes < best {
                        best = bytes;
                        ar = cand;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    if best == usize::MAX {
        return None;
    }
    d.schedule = with_arities(&d.schedule, &ar);
    Some(())
}

enum Tune {
    Ok,
    Raised,
    CameraFail,
    Fail(String),
}

fn bump(v: &mut usize) -> bool {
    if *v >= MAX_DESIGN_RANK.min(MAX_LEVEL_RANK) {
        return false;
    }
    *v += 1;
    true
}

/// Raise the rank behind every failing matrix (rule 5). Returns `Tune::Ok` when nothing fails.
fn bump_failing(d: &mut ProfileDesign) -> Tune {
    let Some(p) = build_edit_profile(d) else {
        return Tune::Fail("design does not assemble".into());
    };
    let fails = msis_gate_failures(&p);
    if fails.is_empty() {
        return Tune::Ok;
    }
    let mut seen = std::collections::HashSet::new();
    for inst in fails {
        if inst.width <= inst.rank {
            return Tune::Fail(format!("{}: width {} <= rank {}", inst.name, inst.width, inst.rank));
        }
        let name = inst.name.as_str();
        if name.starts_with("cam_") {
            return Tune::CameraFail;
        }
        let key = name.split('|').next().unwrap_or(name).trim_end_matches("jl").to_string();
        if !seen.insert(key.clone()) {
            continue;
        }
        let ok = if key == "ed_Dw" {
            bump(&mut d.ranks.kappa_dw)
        } else if key == "ed_Dalg" {
            bump(&mut d.ranks.kappa_alg)
        } else if key == "ed_Arem" {
            bump(&mut d.ranks.kappa_rem)
        } else if key == "ed_Brem" {
            bump(&mut d.ranks.kappa_brem)
        } else if key == "ed_Drem" {
            bump(&mut d.ranks.kappa_drem)
        } else if key == "ed_Aw1" {
            bump(&mut d.ranks.kappa_aw1)
        } else if key == "ed_Bw1" {
            bump(&mut d.ranks.kappa_bw1)
        } else if key == "ed_Dw1" {
            bump(&mut d.ranks.kappa_dw1)
        } else if key == "ed_Dout" {
            bump(&mut d.ranks.kappa_dout)
        } else if key == "ed_Aremd" {
            bump(&mut d.ranks.kappa_aremd)
        } else if key == "ed_Bremd" {
            bump(&mut d.ranks.kappa_bremd)
        } else if key == "ed_Dremd" {
            bump(&mut d.ranks.kappa_dremd)
        } else if key == "ed_Dalgd" {
            bump(&mut d.ranks.kappa_algd)
        } else if let Some(rest) = key.strip_prefix("fold") {
            let (lvl, which) = rest.split_once('_').unwrap_or(("", ""));
            let Ok(l) = lvl.parse::<usize>() else {
                return Tune::Fail(format!("unknown matrix {key}"));
            };
            match &mut d.schedule {
                ScheduleDesign::NonZk { levels, .. } if l >= 1 && l <= levels.len() => {
                    let lv = &mut levels[l - 1];
                    match which {
                        "A" => bump(&mut lv.1),
                        "B" => bump(&mut lv.2),
                        "D" => bump(&mut lv.3),
                        _ => false,
                    }
                }
                ScheduleDesign::Zk { ranks, .. } if (1..=6).contains(&l) => {
                    let rk = &mut ranks[l - 1];
                    match which {
                        "A" => bump(&mut rk.0),
                        "B" => bump(&mut rk.1),
                        "D" => bump(&mut rk.2),
                        _ => false,
                    }
                }
                _ => false,
            }
        } else if key.starts_with("term_A") {
            match &mut d.schedule {
                ScheduleDesign::NonZk { kappa_term, .. } | ScheduleDesign::Zk { kappa_term, .. } => {
                    bump(kappa_term)
                }
                _ => false,
            }
        } else if key.starts_with("term_D") {
            match &mut d.schedule {
                ScheduleDesign::Zk { kappa_mu, .. } => bump(kappa_mu),
                _ => false,
            }
        } else {
            false
        };
        if !ok {
            return Tune::Fail(format!("{key}: rank cap reached"));
        }
    }
    Tune::Raised
}

fn initial_schedule(zk: bool, kind: EditKind, n_0: usize) -> ScheduleDesign {
    if zk {
        let r1 = ((n_0 as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let ranks = if kind_needs_rem(kind) {
            [(19, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)]
        } else {
            [(18, 6, 6), (18, 5, 5), (16, 5, 5), (15, 5, 5), (13, 4, 4), (11, 7, 7)]
        };
        ScheduleDesign::Zk { r_sched: [r1, 13, 8, 6, 5, 4], ranks, kappa_term: 26, kappa_mu: 17 }
    } else {
        let r1 = ((n_0 as f64 / 57.0).sqrt().round() as usize).clamp(2, 64);
        let arities = [r1, 11, 7, 5, 3];
        let levels = arities
            .iter()
            .map(|&r| (r, 17, 5, 5, if r >= 7 { 2048 } else { 1024 }))
            .collect();
        ScheduleDesign::NonZk { levels, r_term: 5, kappa_term: 12 }
    }
}

/// Raise ranks until the gate holds; `Tune::Ok` on success.
fn gate_loop(d: &mut ProfileDesign) -> Tune {
    for _ in 0..(4 * MAX_DESIGN_RANK) {
        if build_edit_profile(d).is_none() && optimise_arities(d).is_none() {
            return Tune::Fail("design does not assemble".into());
        }
        match bump_failing(d) {
            Tune::Raised => {}
            other => return other,
        }
    }
    Tune::Fail("rank search did not converge".into())
}

fn tune(d: &mut ProfileDesign) -> Tune {
    for _round in 0..2 {
        if optimise_arities(d).is_none() {
            return Tune::Fail("no valid fold schedule for any arity".into());
        }
        match gate_loop(d) {
            Tune::Ok => {}
            other => return other,
        }
    }
    // The second round re-optimised arities with the final ranks and re-checked the gate.
    Tune::Ok
}

/// Derive the design of an edit profile for `(camera, kind, rem)` by the rules of the module
/// docs. Does not check that `camera` itself is trusted.
pub fn derive_design(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
) -> Option<ProfileDesign> {
    derive_design_explained(camera, kind, rem).ok()
}

/// [`derive_design`] with the reason when no design exists.
pub fn derive_design_explained(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
) -> Result<ProfileDesign, String> {
    derive_design_with_lookup(camera, kind, rem, None)
}

/// [`derive_design_explained`] with an optional table-lookup block in `u_alg`.
pub fn derive_design_with_lookup(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
    lookup: Option<ZkLookupRootSpec>,
) -> Result<ProfileDesign, String> {
    derive_design_develop(camera, kind, rem, lookup, None)
}

/// [`derive_design_with_lookup`] with an optional internal byte commitment.
pub fn derive_design_develop(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
    lookup: Option<ZkLookupRootSpec>,
    w1: Option<ByteLayout>,
) -> Result<ProfileDesign, String> {
    derive_design_hop1(camera, kind, rem, lookup, w1, None)
}

/// [`derive_design_develop`] with an optional uplink DCT block (one Hop 1 relation for the
/// development and the DCT of the developed image).
pub fn derive_design_hop1(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
    lookup: Option<ZkLookupRootSpec>,
    w1: Option<ByteLayout>,
    dct: Option<DctBlockDesign>,
) -> Result<ProfileDesign, String> {
    if kind_needs_rem(kind) != rem.is_some() {
        return Err("remainder layout does not match the edit family".into());
    }
    let id = if camera.zk { ProfileId::DerivedEditZk } else { ProfileId::DerivedEdit };
    let mut edit_seed = derived_edit_seed(camera, kind, rem, lookup);
    if let Some(dd) = dct {
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-hop1-uplink-dct-seed-v1");
        xof.absorb(&edit_seed);
        crate::profile::absorb_params_digest(&mut xof, &dd.out.to_params());
        for v in [dd.out_r_plane, dd.rem.m_rem, dd.rem.r_plane, dd.rem.l_planes] {
            xof.absorb(&(v as u64).to_le_bytes());
        }
        xof.squeeze(&mut edit_seed);
    }
    for &split_base_v in &SPLIT_BASE_CANDIDATES {
        let mut d = ProfileDesign {
            id,
            kind,
            camera: camera.clone(),
            edit_seed,
            rem,
            lookup,
            w1,
            dct,
            ranks: RootRanks::default(),
            split_base_v,
            schedule: ScheduleDesign::NonZk { levels: Vec::new(), r_term: 5, kappa_term: 12 },
        };
        let n_0 = build_root(&d).ok_or("root layout undefined")?.n_0;
        d.schedule = initial_schedule(camera.zk, kind, n_0);
        match tune(&mut d) {
            Tune::Ok => return Ok(d),
            Tune::CameraFail => continue,
            Tune::Raised => return Err("rank search did not converge".into()),
            Tune::Fail(why) => return Err(format!("split base {split_base_v}: {why}")),
        }
    }
    Err("camera matrices fail the gate at every split base".into())
}

fn camera_cache() -> &'static Mutex<HashMap<(usize, usize, bool), Option<CameraProfile>>> {
    static C: OnceLock<Mutex<HashMap<(usize, usize, bool), Option<CameraProfile>>>> =
        OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `(camera digest, edit kind, remainder layout, fold projection mode)`; the mode is the
/// thread's profile switches ([`crate::fold::projection_mode`]).
type EditKey = ([u8; 32], u8, Option<RemLayout>, u8);

fn edit_cache() -> &'static Mutex<HashMap<EditKey, Option<EditProfile>>> {
    static C: OnceLock<Mutex<HashMap<EditKey, Option<EditProfile>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Canonical derived camera profile for layout `(m, r)` (rule 1): ranks are the smallest
/// `(kappa, kappa2) >= (12, 5)` for which the derived crop profile passes the gate.
pub fn derived_camera_profile(m: usize, r: usize, zk: bool) -> Option<CameraProfile> {
    if !is_canonical_camera_layout(m, r) {
        return None;
    }
    if let Some(hit) = camera_cache().lock().ok()?.get(&(m, r, zk)) {
        return hit.clone();
    }
    let mut found = None;
    'outer: for kappa in 12..=16usize {
        for kappa2 in 5..=8usize {
            let cam = make_derived_camera(m, r, kappa, kappa2, zk);
            if derive_design(&cam, EditKind::Crop, None).is_some() {
                found = Some(cam);
                break 'outer;
            }
        }
    }
    camera_cache().lock().ok()?.insert((m, r, zk), found.clone());
    found
}

/// Whether `camera` is the canonical derived camera profile for its own layout.
pub fn is_canonical_derived_camera(camera: &CameraProfile) -> bool {
    let zk_id = match camera.id {
        CameraProfileId::DerivedCamera => false,
        CameraProfileId::DerivedCameraZk => true,
        _ => return false,
    };
    zk_id == camera.zk
        && derived_camera_profile(camera.params.m, camera.params.r, camera.zk).as_ref()
            == Some(camera)
}

/// Camera profile for a `w x h x c` capture: the registered tier whose layout equals the rule's
/// layout, otherwise the canonical derived camera profile.
pub fn camera_profile_for_geometry(w: usize, h: usize, c: usize, zk: bool) -> Option<CameraProfile> {
    let bytes = w.checked_mul(h)?.checked_mul(c)?;
    let (m, r) = camera_layout_for_input(bytes)?;
    let tiers = if zk {
        [CameraProfile::hc_cam_3mp_zk(), CameraProfile::hc_cam_12mp_zk(), CameraProfile::hc_cam_30mp_zk()]
    } else {
        [CameraProfile::hc_3mp(), CameraProfile::hc_12mp(), CameraProfile::hc_30mp()]
    };
    for t in tiers {
        if t.params.m == m && t.params.r == r {
            return Some(t);
        }
    }
    derived_camera_profile(m, r, zk)
}

/// Derived edit profile for `(camera, kind, rem)`, cached. Requires a trusted `camera`.
pub fn derived_edit_profile(
    camera: &CameraProfile,
    kind: EditKind,
    rem: Option<RemLayout>,
) -> Option<EditProfile> {
    let key: EditKey = (camera.camera_digest, kind as u8, rem, crate::fold::projection_mode());
    if let Some(hit) = edit_cache().lock().ok()?.get(&key) {
        return hit.clone().filter(|p| &p.camera == camera);
    }
    if !camera.is_registered() {
        return None;
    }
    let prof = derive_design(camera, kind, rem).and_then(|d| build_edit_profile(&d));
    edit_cache().lock().ok()?.insert(key, prof.clone());
    prof
}

/// Edit profile for `desc` under a trusted `camera`: the registered profile when one admits
/// `desc`, otherwise the derived profile.
pub fn edit_profile_for_camera(camera: &CameraProfile, desc: &EditDesc) -> Option<EditProfile> {
    if !camera.is_registered() {
        return None;
    }
    if let Some(p) = select_registered_edit_profile_for_camera(camera.id, desc) {
        if &p.camera == camera {
            return Some(p);
        }
    }
    let rem = canonical_rem_layout(camera, desc)?;
    let p = derived_edit_profile(camera, EditKind::from_desc(desc), rem)?;
    p.validate(desc).then_some(p)
}

/// Camera-side and editor entry point: the profile for `desc` on a capture of the input geometry.
pub fn edit_profile_for_geometry(desc: &EditDesc, zk: bool) -> Option<EditProfile> {
    let (w, h, c) = desc.input_dims();
    let camera = camera_profile_for_geometry(w, h, c, zk)?;
    edit_profile_for_camera(&camera, desc)
}

/// Verifier entry point: the profile is a function of the public statement only. The signed
/// camera message fixes the camera profile (registered tier by identifier, or the derived
/// layout recomputed from its geometry), and `desc` fixes the edit family and remainder layout.
pub fn edit_profile_for_statement(cam_msg: &CameraSignedMsg, desc: &EditDesc) -> Option<EditProfile> {
    let (w, h, c) = desc.input_dims();
    if (cam_msg.width as usize, cam_msg.height as usize, cam_msg.channels as usize) != (w, h, c) {
        return None;
    }
    let camera = match cam_msg.camera_profile_id {
        CameraProfileId::DerivedCamera | CameraProfileId::DerivedCameraZk => {
            let zk = cam_msg.camera_profile_id == CameraProfileId::DerivedCameraZk;
            let bytes = w.checked_mul(h)?.checked_mul(c)?;
            let (m, r) = camera_layout_for_input(bytes)?;
            if (m, r) != (cam_msg.m_v as usize, cam_msg.r_v as usize) {
                return None;
            }
            derived_camera_profile(m, r, zk)?
        }
        id => registered_camera_profile(id)?,
    };
    if camera.camera_digest != cam_msg.camera_digest {
        return None;
    }
    edit_profile_for_camera(&camera, desc)
}

/// Split base used by registered 30 MP remainder profiles (exported for documentation tools).
pub const REGISTERED_30MP_REM_SPLIT_BASE: i64 = HC_30MP_REM_Z_SPLIT_BASE;

#[cfg(test)]
#[path = "profile_builder_tests.rs"]
mod tests;
