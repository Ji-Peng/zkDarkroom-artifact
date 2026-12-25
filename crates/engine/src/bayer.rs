//! Camera commitment profiles for 14-bit Bayer samples split into two 7-bit limbs.
//!
//! The camera masks each ADC word to 14 bits and splits the sample losslessly as
//! `b = b_lo + 128 * b_hi` with `b_lo, b_hi in [0, 127]`. The limb stream lists the samples in
//! raster order, the low limb of each sample followed by its high limb, and is cut into 64-limb
//! ring elements that fill the witness matrix column by column
//! ([`BayerLimbLayout::ColumnMajorLoHi`]). Limbs enter the `mac16::crt2` kernel unchanged as
//! unsigned bytes. The commitment is the RGB camera's blinded
//! two-level commitment `u_0 = B_0 Dig(A_0 b) + B_{0,blind} r_cam` over the limb vector, with
//! centering offset [`LIMB_CENTER`] `= 64` so that centered limbs lie in `[-64, 63]`.
//!
//! The camera ranks `(kappa, kappa2)` are those of the registered designs below. Module-SIS
//! radii follow the extraction argument of the reused opening (square-root opening of `u_0` inside
//! the opener's root relation with norm bound `W_0`, split base `b_{z,v}`):
//!
//! - one-sided `A_0` (honest camera): `ceil(2 Z_{0,v} + 2 * 27 * 64 * sqrt(64 m_v))`,
//! - one-sided `[B_0 | B_{0,blind}]`: `ceil(W_0 + sqrt(64 (8 kappa r_v 128^2 + 4 m_cam_blind)))`,
//! - two-sided `A_0`: `ceil(8 * 27 * Z_{0,v})`, two-sided `[B_0 | B_{0,blind}]`: `ceil(2 W_0)`,
//!
//! where `Z_{0,v} = sqrt(1 + b_{z,v}^2) W_0`. Two-sided instances arise only for commitments
//! produced outside the trusted camera, which the provenance theorem excludes; the camera
//! profiles are chosen so that every one-sided instance reaches `beta_SVP >= 500`.
//!
//! `W_0` here is the norm bound of the camera opening's share of a zero-knowledge root witness
//! (the RGB crop root accounting: `t_v`, `w_v`, split `z_v`, `r_cam`, `r_vw`, algebraic masks and
//! their blinding). The opener's further root witness enlarges `W_0`; the one-sided instances stay
//! above the gate while `W_0 <= `[`BayerCameraProfile::root_beta0_budget`].
//!
//! The signed capture message must bind, besides `u_0`, every field the developing hop
//! interprets: the profile digest (which fixes the limb layout), `W`, `H`, the CFA phase, the black
//! and white levels, and the as-shot white balance whenever the development descriptor may refer to
//! it.

use crate::challenge::{lane_honest_bounds, CHALLENGE_OP_NORM_MAX};
use crate::compress::{
    zk_edit_root_beta0_centered, ZkEditRootLayout, CROP_Z_SPLIT_BASE, DEFAULT_KAPPA_ALG,
    DEFAULT_KAPPA_DW, ROOT_BLIND_BITS,
};
use crate::greyhound;
use crate::mac16::crt2::{CRT2_FLUSH_COLS, P1, P2};
use crate::profile::{
    absorb_params_digest, derive_registered_seed, estimate_msis_core_svp, msis_modulus_log2,
    MsisInstance, CAM_BV_BLIND_ROLE,
};
use crate::profile_builder::camera_layout_for_input;
use crate::rel::{derive_matrix_seed, derive_matrix_seed_256};
use crate::ring::D;
use crate::xof::Shake256;
use crate::zk::cam_blind_cols;

/// Bits per raw Bayer sample after the camera masks the ADC word.
pub const SAMPLE_BITS: u32 = 14;
/// Largest raw Bayer sample.
pub const SAMPLE_MAX: u16 = (1 << SAMPLE_BITS) - 1;
/// Bits per limb.
pub const LIMB_BITS: u32 = 7;
/// Limb radix `2^7`: `b = b_lo + LIMB_RADIX * b_hi`.
pub const LIMB_RADIX: u16 = 1 << LIMB_BITS;
/// Largest limb value.
pub const LIMB_MAX: u8 = (1 << LIMB_BITS) - 1;
/// Limbs per sample.
pub const LIMBS_PER_SAMPLE: usize = 2;
/// Centering offset of a limb (`b_lo - 64, b_hi - 64 in [-64, 63]`).
pub const LIMB_CENTER: i64 = 64;
/// Centering offset of an unsplit 14-bit sample (`b - 8192 in [-8192, 8191]`).
pub const SAMPLE_CENTER: i64 = 1 << (SAMPLE_BITS - 1);
/// Module-SIS gate: minimal BKZ block size for every instance the security argument needs.
pub const MSIS_GATE_BLOCK: usize = 500;

/// Split a raw ADC word into its two limbs after masking it to [`SAMPLE_BITS`] bits.
#[inline]
pub const fn split_sample(adc: u16) -> (u8, u8) {
    let b = adc & SAMPLE_MAX;
    ((b & (LIMB_RADIX - 1)) as u8, (b >> LIMB_BITS) as u8)
}

/// Garner half-modulus `P1 * P2 / 2` of the `crt2` kernel: the exact integer convolution must
/// stay strictly below it in absolute value.
pub const CRT2_HALF_MODULUS: u128 = (P1 as u128) * (P2 as u128) / 2;
/// Bound on the absolute value of one signed 32-bit matrix limb in the `crt2` kernel.
pub const CRT2_MATRIX_LIMB_ABS: u128 = 1 << 31;

/// Peak absolute value of the exact `crt2` convolution after `cols` columns with inputs of
/// absolute value at most `input_abs`: `cols * 64 * 2^31 * input_abs`.
pub const fn crt2_peak(cols: usize, input_abs: u64) -> u128 {
    (cols as u128) * (D as u128) * CRT2_MATRIX_LIMB_ABS * (input_abs as u128)
}

/// Largest number of columns the `crt2` kernel may accumulate before an inverse-NTT flush for
/// inputs of absolute value at most `input_abs`.
pub const fn crt2_max_flush_cols(input_abs: u64) -> usize {
    ((CRT2_HALF_MODULUS - 1) / crt2_peak(1, input_abs)) as usize
}

/// Bound `CRT2_FLUSH_COLS * ((P1 - 1) / 2)^2` on the `i64` NTT-domain accumulator.
pub const CRT2_ACC_BOUND: u128 =
    (CRT2_FLUSH_COLS as u128) * (((P1 as u128) - 1) / 2) * (((P1 as u128) - 1) / 2);

/// Order of the limb vector committed by the camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BayerLimbLayout {
    /// Limb stream in raster order over the sensor, each sample contributing `b_lo` then `b_hi`.
    /// Ring element `e` of the stream (limbs `64 e .. 64 e + 63`) is column `e / r_v` of chunk
    /// `e mod r_v`, so a raster-order stream needs each column of `A_0` exactly once, for `r_v`
    /// consecutive ring elements, and a streaming signer buffers only a few sensor rows.
    ColumnMajorLoHi = 2,
}

impl BayerLimbLayout {
    /// Layout with wire identifier `id`, if registered.
    pub const fn from_u8(id: u8) -> Option<Self> {
        match id {
            2 => Some(Self::ColumnMajorLoHi),
            _ => None,
        }
    }

    /// Witness position `(chunk, column)` of ring element `e` of the limb stream in a witness
    /// matrix with `r` chunks.
    #[inline]
    pub const fn witness_position(self, e: usize, r: usize) -> (usize, usize) {
        match self {
            Self::ColumnMajorLoHi => (e % r, e / r),
        }
    }
}

/// Identifier of a registered Bayer limb camera profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BayerCameraProfileId {
    /// 12 MP (`4000 x 3000`, `2.4e7` limbs), zero-knowledge.
    Bayer12MpZk = 1,
    /// 30 MP (`6000 x 5000`, `6e7` limbs), zero-knowledge.
    Bayer30MpZk = 2,
    /// Geometry-derived zero-knowledge camera profile.
    DerivedZk = 3,
}

impl BayerCameraProfileId {
    /// Profile identifier with wire value `id`, if registered.
    pub const fn from_u8(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::Bayer12MpZk),
            2 => Some(Self::Bayer30MpZk),
            3 => Some(Self::DerivedZk),
            _ => None,
        }
    }
}

/// Every registered Bayer limb camera profile identifier.
pub const REGISTERED_BAYER_CAMERA_PROFILE_IDS: &[BayerCameraProfileId] = &[
    BayerCameraProfileId::Bayer12MpZk,
    BayerCameraProfileId::Bayer30MpZk,
];

/// Free choices of a camera commitment design: sensor geometry and commitment ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BayerDesign {
    pub width: usize,
    pub height: usize,
    pub kappa: usize,
    pub kappa2: usize,
}

/// Registered 12 MP limb design.
pub const BAYER_12MP_ZK: BayerDesign = BayerDesign {
    width: 4000,
    height: 3000,
    kappa: 12,
    kappa2: 5,
};
/// Registered 30 MP limb design.
pub const BAYER_30MP_ZK: BayerDesign = BayerDesign {
    width: 6000,
    height: 5000,
    kappa: 12,
    kappa2: 5,
};

/// Unsplit 14-bit counterexample at the limb ranks (fails the gate at both resolutions).
pub const RAW14_12MP_AT_LIMB_RANKS: BayerDesign = BayerDesign {
    width: 4000,
    height: 3000,
    kappa: 12,
    kappa2: 5,
};
/// Unsplit 14-bit counterexample at the limb ranks (fails the gate at both resolutions).
pub const RAW14_30MP_AT_LIMB_RANKS: BayerDesign = BayerDesign {
    width: 6000,
    height: 5000,
    kappa: 12,
    kappa2: 5,
};
/// Smallest ranks for which the unsplit 14-bit 12 MP commitment passes the gate (split base 1024).
pub const RAW14_12MP_MIN_RANKS: BayerDesign = BayerDesign {
    width: 4000,
    height: 3000,
    kappa: 15,
    kappa2: 7,
};
/// Smallest ranks for which the unsplit 14-bit 30 MP commitment passes the gate (split base 1024).
pub const RAW14_30MP_MIN_RANKS: BayerDesign = BayerDesign {
    width: 6000,
    height: 5000,
    kappa: 16,
    kappa2: 8,
};

const BAYER_PROFILE_DIGEST_DOMAIN: &[u8] = b"zkdrk-bayer-camera-profile-digest-v1";

/// Which side(s) of a Module-SIS instance the security argument lets the adversary choose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsisScope {
    /// One side is the honest camera opening (provenance theorem); must pass the gate.
    OneSided,
    /// Both sides adversarial; arises only for commitments produced outside the trusted camera.
    TwoSided,
}

/// A Module-SIS instance of a camera commitment together with its scope.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraMsisInstance {
    pub inst: MsisInstance,
    pub scope: MsisScope,
}

/// Camera layout `(m_v, r_v)` for `entries` committed coefficients (the RGB profile builder's rule).
pub fn layout_for_entries(entries: usize) -> (usize, usize) {
    camera_layout_for_input(entries).expect("nonzero camera input")
}

/// Zero-knowledge root layout of the camera opening alone (no remainder witness).
pub fn camera_root_layout(params: &greyhound::Params) -> ZkEditRootLayout {
    ZkEditRootLayout::compute(
        params,
        DEFAULT_KAPPA_DW,
        DEFAULT_KAPPA_ALG,
        ROOT_BLIND_BITS,
        ROOT_BLIND_BITS,
        None,
        None,
    )
    .expect("valid camera root layout")
}

/// Norm bound `W_0` of the camera opening's share of a zero-knowledge root witness.
pub fn camera_root_beta0(params: &greyhound::Params, center: i64, split_base_v: i64) -> u64 {
    let layout = camera_root_layout(params);
    zk_edit_root_beta0_centered(
        params,
        None,
        &layout,
        split_base_v,
        ROOT_BLIND_BITS,
        ROOT_BLIND_BITS,
        center as u128,
    )
}

/// One-sided and two-sided camera instances for root norm bound `w_0`.
pub fn camera_msis_instances(
    params: &greyhound::Params,
    center: i64,
    split_base_v: i64,
    w_0: f64,
) -> Vec<CameraMsisInstance> {
    let op = CHALLENGE_OP_NORM_MAX as f64;
    let m_cam_blind = cam_blind_cols(params.kappa2);
    let v_t_len = 8 * params.kappa * params.r;
    let z_v_ext = (1.0 + (split_base_v as f64).powi(2)).sqrt() * w_0;
    let honest_a0 = 2.0 * op * (center as f64) * ((D * params.m) as f64).sqrt();
    let honest_bv_sq = 64.0
        * (8.0 * (params.kappa as f64) * (params.r as f64) * 16_384.0 + 4.0 * (m_cam_blind as f64));
    let a0 = |name: &str, l2_radius: f64, scope| CameraMsisInstance {
        inst: MsisInstance {
            name: name.to_string(),
            rank: params.kappa,
            width: params.m,
            l2_radius,
        },
        scope,
    };
    let bv = |name: &str, l2_radius: f64, scope| CameraMsisInstance {
        inst: MsisInstance {
            name: name.to_string(),
            rank: params.kappa2,
            width: v_t_len + m_cam_blind,
            l2_radius,
        },
        scope,
    };
    vec![
        a0(
            "cam_A0",
            (2.0 * z_v_ext + honest_a0).ceil(),
            MsisScope::OneSided,
        ),
        bv(
            "cam_Bv|Bv_blind",
            (w_0 + honest_bv_sq.sqrt()).ceil(),
            MsisScope::OneSided,
        ),
        a0(
            "cam_A0[2s]",
            (8.0 * op * z_v_ext).ceil(),
            MsisScope::TwoSided,
        ),
        bv(
            "cam_Bv|Bv_blind[2s]",
            (2.0 * w_0).ceil(),
            MsisScope::TwoSided,
        ),
    ]
}

/// Core-SVP block size of `inst` (unlimited ring columns), `None` if unresolved.
pub fn instance_block(inst: &MsisInstance) -> Option<usize> {
    estimate_msis_core_svp(
        inst.rank,
        D,
        msis_modulus_log2(),
        inst.l2_radius.log2(),
        None,
    )
    .map(|e| e.b)
}

/// Whether `inst` reaches `beta_SVP >= 500` (and therefore `>= 132.5` quantum bits).
pub fn instance_passes(inst: &MsisInstance) -> bool {
    inst.width > inst.rank && instance_block(inst).is_some_and(|b| b >= MSIS_GATE_BLOCK)
}

fn design_params(
    cam_seed: &[u8; 32],
    m: usize,
    r: usize,
    d: &BayerDesign,
    center: i64,
) -> greyhound::Params {
    let (beta_sq, linf_cap) = lane_honest_bounds(m, r, center);
    greyhound::Params {
        kappa: d.kappa,
        kappa2: d.kappa2,
        m,
        r,
        seed_a: derive_matrix_seed(cam_seed, 0, b"cam_A0"),
        seed_b: derive_matrix_seed(cam_seed, 0, b"cam_Bv"),
        beta_sq,
        linf_cap,
    }
}

/// Parameters of a hypothetical camera committing unsplit 14-bit samples (one coefficient per
/// sample, centering offset [`SAMPLE_CENTER`]); used only to quantify the counterexample.
pub fn raw14_params(d: &BayerDesign) -> greyhound::Params {
    let (m, r) = layout_for_entries(d.width * d.height);
    design_params(&[0u8; 32], m, r, d, SAMPLE_CENTER)
}

/// Camera instances of the unsplit 14-bit counterexample (split base `1024`).
pub fn raw14_msis_instances(d: &BayerDesign) -> Vec<CameraMsisInstance> {
    let p = raw14_params(d);
    let w_0 = camera_root_beta0(&p, SAMPLE_CENTER, CROP_Z_SPLIT_BASE);
    camera_msis_instances(&p, SAMPLE_CENTER, CROP_Z_SPLIT_BASE, w_0 as f64)
}

/// Locked capture-time camera profile over 7-bit Bayer limbs (zero-knowledge, blinded).
#[derive(Clone, Debug)]
pub struct BayerCameraProfile {
    pub id: BayerCameraProfileId,
    pub width: usize,
    pub height: usize,
    pub layout: BayerLimbLayout,
    pub cam_seed: [u8; 32],
    pub params: greyhound::Params,
    pub split_base_v: i64,
    pub seed_b_blind: [u8; 32],
    pub digest: [u8; 32],
}

impl BayerCameraProfile {
    fn build(id: BayerCameraProfileId, d: &BayerDesign, seed_label: &[u8]) -> Self {
        let cam_seed = derive_registered_seed(seed_label);
        let (m, r) = layout_for_entries(LIMBS_PER_SAMPLE * d.width * d.height);
        let params = design_params(&cam_seed, m, r, d, LIMB_CENTER);
        let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
        let layout = BayerLimbLayout::ColumnMajorLoHi;
        let split_base_v = CROP_Z_SPLIT_BASE;
        let mut xof = Shake256::new();
        xof.absorb(BAYER_PROFILE_DIGEST_DOMAIN);
        xof.absorb(&[
            id as u8,
            layout as u8,
            SAMPLE_BITS as u8,
            LIMB_BITS as u8,
            LIMB_CENTER as u8,
        ]);
        xof.absorb(&(d.width as u64).to_le_bytes());
        xof.absorb(&(d.height as u64).to_le_bytes());
        xof.absorb(&cam_seed);
        absorb_params_digest(&mut xof, &params);
        xof.absorb(&(split_base_v as u64).to_le_bytes());
        xof.absorb(&seed_b_blind);
        let mut digest = [0u8; 32];
        xof.squeeze(&mut digest);
        Self {
            id,
            width: d.width,
            height: d.height,
            layout,
            cam_seed,
            params,
            split_base_v,
            seed_b_blind,
            digest,
        }
    }

    /// Registered 12 MP limb profile.
    pub fn bayer_12mp_zk() -> Self {
        Self::build(
            BayerCameraProfileId::Bayer12MpZk,
            &BAYER_12MP_ZK,
            b"zkdrk-camera-profile-seed-bayer14-limb7-12mp-zk-v1",
        )
    }

    /// Registered 30 MP limb profile.
    pub fn bayer_30mp_zk() -> Self {
        Self::build(
            BayerCameraProfileId::Bayer30MpZk,
            &BAYER_30MP_ZK,
            b"zkdrk-camera-profile-seed-bayer14-limb7-30mp-zk-v1",
        )
    }

    /// Registered profile for `id`.
    pub fn registered(id: BayerCameraProfileId) -> Self {
        match id {
            BayerCameraProfileId::Bayer12MpZk => Self::bayer_12mp_zk(),
            BayerCameraProfileId::Bayer30MpZk => Self::bayer_30mp_zk(),
            BayerCameraProfileId::DerivedZk => panic!("derived profile requires geometry and ranks"),
        }
    }

    /// Number of Bayer samples `W * H`.
    pub fn n_samples(&self) -> usize {
        self.width * self.height
    }

    /// Number of committed limbs `2 * W * H`.
    pub fn n_limbs(&self) -> usize {
        LIMBS_PER_SAMPLE * self.n_samples()
    }

    /// Limb capacity `64 * m_v * r_v` of the layout.
    pub fn capacity_limbs(&self) -> usize {
        D * self.params.m * self.params.r
    }

    /// Outer blinding columns `m_cam_blind = 32 * kappa2 + 5`.
    pub fn m_cam_blind(&self) -> usize {
        cam_blind_cols(self.params.kappa2)
    }

    /// Serialized commitment `u_0` size in bytes (`kappa2` ring elements of 64 eight-byte
    /// coefficients).
    pub fn commitment_bytes(&self) -> usize {
        self.params.kappa2 * D * 8
    }

    /// `W_0` of the camera opening alone.
    pub fn camera_root_beta0(&self) -> u64 {
        camera_root_beta0(&self.params, LIMB_CENTER, self.split_base_v)
    }

    /// Camera instances at the camera-only root bound.
    pub fn msis_instances(&self) -> Vec<CameraMsisInstance> {
        self.msis_instances_at(self.camera_root_beta0() as f64)
    }

    /// Camera instances at an arbitrary root bound `w_0`.
    pub fn msis_instances_at(&self, w_0: f64) -> Vec<CameraMsisInstance> {
        camera_msis_instances(&self.params, LIMB_CENTER, self.split_base_v, w_0)
    }

    /// Largest root bound `W_0` at which both one-sided instances still pass the gate.
    pub fn root_beta0_budget(&self) -> u64 {
        let ok = |w: u64| {
            self.msis_instances_at(w as f64)
                .iter()
                .filter(|c| c.scope == MsisScope::OneSided)
                .all(|c| instance_passes(&c.inst))
        };
        let (mut lo, mut hi) = (0u64, 1u64 << 40);
        assert!(ok(lo) && !ok(hi));
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if ok(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Every row of the Bayer section of `tools/msis_table.txt`: `(table profile name, instance)`.
pub fn msis_table_rows() -> Vec<(String, CameraMsisInstance)> {
    let mut rows = Vec::new();
    for &id in REGISTERED_BAYER_CAMERA_PROFILE_IDS {
        let p = BayerCameraProfile::registered(id);
        let name = match id {
            BayerCameraProfileId::Bayer12MpZk => "zd_bayer_12mp_zk",
            BayerCameraProfileId::Bayer30MpZk => "zd_bayer_30mp_zk",
            BayerCameraProfileId::DerivedZk => unreachable!(),
        };
        rows.extend(
            p.msis_instances()
                .into_iter()
                .map(|c| (name.to_string(), c)),
        );
    }
    for (name, d) in [
        ("zd_raw14_12mp_k12_5", RAW14_12MP_AT_LIMB_RANKS),
        ("zd_raw14_30mp_k12_5", RAW14_30MP_AT_LIMB_RANKS),
        ("zd_raw14_12mp_k15_7", RAW14_12MP_MIN_RANKS),
        ("zd_raw14_30mp_k16_8", RAW14_30MP_MIN_RANKS),
    ] {
        rows.extend(
            raw14_msis_instances(&d)
                .into_iter()
                .map(|c| (name.to_string(), c)),
        );
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bayer_split_roundtrip_and_mask() {
        for b in [0u16, 1, 127, 128, 8191, 8192, SAMPLE_MAX] {
            let (lo, hi) = split_sample(b);
            assert!(lo <= LIMB_MAX && hi <= LIMB_MAX);
            assert_eq!(lo as u16 + LIMB_RADIX * hi as u16, b);
        }
        assert_eq!(split_sample(0xffff), (LIMB_MAX, LIMB_MAX));
        assert_eq!(split_sample(1 << SAMPLE_BITS), (0, 0));
        assert_eq!(LIMB_CENTER, 1 << (LIMB_BITS - 1));
    }

    #[test]
    fn bayer_crt2_kernel_bounds() {
        assert_eq!(CRT2_FLUSH_COLS, 512);
        assert_eq!(CRT2_HALF_MODULUS, 23_057_754_112_155_776);
        assert!(CRT2_ACC_BOUND < i64::MAX as u128);
        assert_eq!(CRT2_ACC_BOUND / 10u128.pow(15), 5_902);
        // 8-bit pixels: 1.79e16, a 1.28x margin.
        let px = crt2_peak(CRT2_FLUSH_COLS, 255);
        assert_eq!(px / 10u128.pow(13), 1_794);
        assert!(px < CRT2_HALF_MODULUS && 100 * CRT2_HALF_MODULUS / px == 128);
        // 7-bit limbs: 8.94e15, a 2.58x margin.
        let limb = crt2_peak(CRT2_FLUSH_COLS, LIMB_MAX as u64);
        assert_eq!(limb / 10u128.pow(12), 8_936);
        assert!(limb < CRT2_HALF_MODULUS && 100 * CRT2_HALF_MODULUS / limb == 258);
        // Raw 14-bit samples overflow 50x (25x centered); flush every 10 (20) columns.
        let raw = crt2_peak(CRT2_FLUSH_COLS, SAMPLE_MAX as u64);
        let centered = crt2_peak(CRT2_FLUSH_COLS, SAMPLE_CENTER as u64);
        assert_eq!(
            (
                100 * raw / CRT2_HALF_MODULUS,
                100 * centered / CRT2_HALF_MODULUS
            ),
            (4_999, 2_500)
        );
        assert_eq!(crt2_max_flush_cols(SAMPLE_MAX as u64), 10);
        assert_eq!(crt2_max_flush_cols(SAMPLE_CENTER as u64), 20);
        assert!(crt2_max_flush_cols(LIMB_MAX as u64) >= CRT2_FLUSH_COLS);
        assert!(crt2_max_flush_cols(255) >= CRT2_FLUSH_COLS);
    }

    #[test]
    fn bayer_profile_constants() {
        let p12 = BayerCameraProfile::bayer_12mp_zk();
        let p30 = BayerCameraProfile::bayer_30mp_zk();
        for (p, limbs, m, r) in [
            (&p12, 24_000_000, 2_048, 184),
            (&p30, 60_000_000, 4_096, 229),
        ] {
            assert_eq!(p.n_limbs(), limbs);
            assert_eq!((p.params.m, p.params.r), (m, r));
            assert!(p.capacity_limbs() >= p.n_limbs());
            assert!(p.capacity_limbs() - p.n_limbs() < D * p.params.m);
            assert_eq!((p.params.kappa, p.params.kappa2), (12, 5));
            assert_eq!(p.m_cam_blind(), 165);
            assert_eq!(p.commitment_bytes(), 2_560);
            assert_eq!(p.split_base_v, 1024);
        }
        assert_eq!(p12.camera_root_beta0(), 268_227);
        assert_eq!(p30.camera_root_beta0(), 372_714);
        // Root-norm budgets of the opener (limited by the one-sided outer instance).
        assert_eq!(p12.root_beta0_budget(), 953_087);
        assert_eq!(p30.root_beta0_budget(), 937_354);
        assert_ne!(p12.digest, p30.digest);
        assert_ne!(p12.cam_seed, p30.cam_seed);
        assert_ne!(p12.params.seed_a, p30.params.seed_a);
        assert_eq!(p12.digest, BayerCameraProfile::bayer_12mp_zk().digest);
    }

    #[test]
    fn bayer_one_sided_gate_and_rank_minimality() {
        for &id in REGISTERED_BAYER_CAMERA_PROFILE_IDS {
            let p = BayerCameraProfile::registered(id);
            let insts = p.msis_instances();
            assert_eq!(insts.len(), 4);
            for c in &insts {
                let b = instance_block(&c.inst).expect("resolved estimate");
                match c.scope {
                    MsisScope::OneSided => {
                        assert!(b >= MSIS_GATE_BLOCK, "{id:?}/{}: b={b}", c.inst.name)
                    }
                    // Two-sided A_0 is weak (the reason the camera must be trusted); the
                    // two-sided outer instance happens to pass.
                    MsisScope::TwoSided => assert_eq!(
                        b >= MSIS_GATE_BLOCK,
                        c.inst.rank == p.params.kappa2,
                        "{id:?}/{}: b={b}",
                        c.inst.name
                    ),
                }
            }
            // kappa2 = 4 fails the one-sided [B_0 | B_0,blind] instance.
            let mut q = p.params.clone();
            q.kappa2 = 4;
            let w = camera_root_beta0(&q, LIMB_CENTER, p.split_base_v) as f64;
            let bv = &camera_msis_instances(&q, LIMB_CENTER, p.split_base_v, w)[1];
            assert!(!instance_passes(&bv.inst));
            // The registered ranks leave at least 2.5x headroom on W_0 for the opener's root.
            let budget = p.root_beta0_budget();
            assert!(
                budget >= 5 * p.camera_root_beta0() / 2,
                "{id:?}: budget {budget}"
            );
        }
    }

    #[test]
    fn bayer_raw14_counterexample() {
        for d in [RAW14_12MP_AT_LIMB_RANKS, RAW14_30MP_AT_LIMB_RANKS] {
            assert!(raw14_msis_instances(&d)
                .iter()
                .filter(|c| c.scope == MsisScope::OneSided)
                .all(|c| !instance_passes(&c.inst)));
        }
        for d in [RAW14_12MP_MIN_RANKS, RAW14_30MP_MIN_RANKS] {
            let pass = |d: &BayerDesign| {
                raw14_msis_instances(d)
                    .iter()
                    .filter(|c| c.scope == MsisScope::OneSided)
                    .all(|c| instance_passes(&c.inst))
            };
            assert!(pass(&d));
            assert!(!pass(&BayerDesign {
                kappa: d.kappa - 1,
                ..d
            }));
            assert!(!pass(&BayerDesign {
                kappa2: d.kappa2 - 1,
                ..d
            }));
        }
    }
}
