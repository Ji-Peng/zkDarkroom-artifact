//! Three-hop provenance chain with one public masked terminal witness.
//!
//! - Camera: commits the Bayer frame (`u_0`) and signs the canonical Bayer capture message with ML-DSA-65.
//! - Hop 1: one relation for the development of the frame committed in `u_0` (tone-table lookup
//!   over the byte commitment `u_{w_1}` of the developed image) and the uplink DCT of that same
//!   committed image into the 11-plane coefficient commitment `u_1`; folded-header terminal.
//! - Hop 2: a coefficient-domain selection or division edit `u_1 -> u_2`, folded-header terminal.
//! - Hop 3: the publishing edit `u_2 -> F_out` (public baseline JPEG) with the Star-S2 tail,
//!   which merges the two upstream masked responses and ends in the only public terminal.
//!
//! Every proof is bound to its position by a 64-byte binding that absorbs the chain length,
//! the hop index, the terminal and merge mode tags, the camera record, every upstream
//! `(commitment, descriptor, header digest)` in chain order, and the hop's own descriptor and
//! output statement. Header digests are `SHAKE256` under their own label over the canonical
//! header encoding (folded terminals without challenges and responses).
//!
//! The masked responses of the upstream terminals travel in the private hand-off. Every hop
//! verifies the upstream headers together with the hand-off before proving; the final verifier
//! replays the upstream headers alone and checks the merged rows inside Hop 3's tail.

use crate::bayer::{BayerCameraProfile, BayerCameraProfileId};
use crate::bayer_signer::{BayerCaptureMeta, BayerSignedMsg};
use crate::bridge::Rq4;
use crate::vtime;
use crate::challenge::Challenge;
use crate::compress::ProveError;
use crate::dct_proof::DctDesc;
use zkd_dng_core::DevDescriptor;
use crate::develop_proof::{
    authenticate_capture, verify_hop1, DevelopCamera, DevelopProfile, DevelopProof, Hop1DctInputs,
};
use crate::fext::Fq4;
use crate::fold::{
    capture_folded_terminal_statements, FoldChallenge, ZkFoldedTerminalStatement, ZkLevelProof,
    ZkMaskedTerminalWitness, ZkTerminalContext, ZkTerminalProof,
};
use crate::hop2::{Hop2Desc, HopCommitProfile};
use crate::hop2_div::{Hop2DivDesc, Hop2DivProfile, Hop2DivProof, Hop2DivZkProof};
use crate::hop2_proof::{prove_hop2, verify_hop2_with_cache, Hop2Profile, Hop2Proof, Hop2ZkProof};
use crate::hop3_proof::{
    prove_hop3_sel_with_metadata, verify_hop3_sel_with_decoded_and_cache, DecodedPublicJpeg,
    Hop3Error, Hop3SelDesc, Hop3SelProfile,
    Hop3SelProof, Hop3SelZkProof, Hop3DivProfile, Hop3DivProof, Hop3DivZkProof,
};
use crate::mldsa;
use crate::rel::{PrgMatrixCache, PrgMatrixSpec};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use crate::rangeproof::NuBitsSchnorrProof4;
use crate::ring::{Rq, D};
use crate::star_tail::{
    fold_nowrap_checks, terminal_nowrap_check, LimbPlan, NoWrapCheck, StarTailProfile, TailMergeProver,
    TailMergeVerifier,
};
use crate::sumcheck_ext::{ExactNormZkProof, MaskedSc1Proof4, MaskedSc2Proof4, QuadSchnorrProof4};
use crate::xof::Shake256;
use crate::zk::{self, Shake256Rng, ZkRng};

/// Number of hops of the chain (`H`).
pub const CHAIN_HOPS: u32 = 3;
const HDR_DIGEST_DOMAIN: &[u8] = b"zkdrk-hop-hdr-dig64-v1";
const BINDING_DOMAIN: &[u8] = b"zkdrk-hop-init-v1";

// ------------------------------------------------------------------------------------------------
// Canonical byte writer
// ------------------------------------------------------------------------------------------------

/// Canonical length-prefixed byte encoding of proof components.
#[derive(Default)]
pub struct ByteWriter {
    pub out: Vec<u8>,
}

impl ByteWriter {
    pub fn u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    pub fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.out.extend_from_slice(b);
    }
    pub fn rq(&mut self, r: &Rq) {
        for c in &r.0 {
            self.out.extend_from_slice(&c.0.to_le_bytes());
        }
    }
    pub fn rqs(&mut self, v: &[Rq]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|r| self.rq(r));
    }
    pub fn rq4(&mut self, r: &Rq4) {
        r.c.iter().for_each(|x| self.rq(x));
    }
    pub fn fq4(&mut self, x: Fq4) {
        self.out.extend_from_slice(&x.to_bytes());
    }
    pub fn fq4s(&mut self, v: &[Fq4]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|&x| self.fq4(x));
    }
    pub fn i64s(&mut self, v: &[i64]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|x| self.out.extend_from_slice(&x.to_le_bytes()));
    }
    pub fn polys(&mut self, v: &[[i64; D]]) {
        self.u64(v.len() as u64);
        for p in v {
            p.iter().for_each(|x| self.out.extend_from_slice(&x.to_le_bytes()));
        }
    }
    pub fn challenge(&mut self, c: &Challenge) {
        self.out.extend_from_slice(&c.to_transcript_bytes());
    }
    fn schnorr(&mut self, s: &QuadSchnorrProof4) {
        self.fq4(s.c0);
        self.fq4(s.c1);
        self.fq4(s.z);
    }
    fn norm(&mut self, n: &ExactNormZkProof) {
        self.fq4(n.sumcheck.mask_sum);
        self.u64(n.sumcheck.round_polys.len() as u64);
        n.sumcheck.round_polys.iter().for_each(|p| p.iter().for_each(|&x| self.fq4(x)));
        self.schnorr(&n.schnorr);
    }
    fn sc1(&mut self, s: &MaskedSc1Proof4) {
        self.fq4(s.mask_sum);
        self.u64(s.round_polys.len() as u64);
        s.round_polys.iter().for_each(|p| p.iter().for_each(|&x| self.fq4(x)));
    }
    fn sc2(&mut self, s: &MaskedSc2Proof4) {
        self.fq4(s.s_rem_hat);
        self.fq4(s.mask_sum);
        self.u64(s.round_polys.len() as u64);
        s.round_polys.iter().for_each(|p| p.iter().for_each(|&x| self.fq4(x)));
    }
    fn nu(&mut self, s: &NuBitsSchnorrProof4) {
        self.fq4(s.c0);
        self.fq4(s.c1);
        self.fq4s(&s.z_nu);
    }
    fn levels(&mut self, v: &[ZkLevelProof]) {
        self.u64(v.len() as u64);
        for l in v {
            self.rqs(&l.u1);
            match &l.u_jl {
                Some(u) => {
                    self.u64(1);
                    self.rqs(u);
                }
                None => self.u64(0),
            }
            // A level without a public projection (block-reused) has no sign proof either.
            self.i64s(&l.p_jl);
            if let Some(sg) = &l.sign_schnorr {
                self.schnorr(sg);
            }
            self.norm(&l.norm_proof);
            self.rqs(&l.b_lifts);
            self.rqs(&l.u2);
        }
    }
    /// Terminal: phase-a fields, mask commitment and cross terms, then either the explicit first
    /// messages (folded header) or the challenges and responses (public terminal).
    pub fn terminal(&mut self, t: &ZkTerminalProof) {
        t.t_term.iter().for_each(|ti| self.rqs(ti));
        self.i64s(&t.p_jl);
        self.schnorr(&t.sign_schnorr);
        self.norm(&t.norm_proof);
        self.rqs(&t.b_lifts);
        self.rqs(&t.u_mu);
        self.rqs(&t.h_wire);
        self.rqs(&t.g1_tilde);
        match &t.folded {
            Some(f) => {
                self.u64(1);
                self.rqs(&f.w_t);
                self.rqs(&f.w_mu);
                self.rq(&f.v_mu);
            }
            None => {
                self.u64(0);
                t.c.iter().for_each(|c| self.challenge(c));
                self.polys(&t.z_s);
                self.polys(&t.z_rt);
                self.challenge(&t.d_term);
                self.polys(&t.z_mu);
                self.polys(&t.z_rmu);
            }
        }
    }
}

fn shake64(domain: &[u8], data: &[u8]) -> [u8; 64] {
    let mut x = Shake256::new();
    x.absorb(domain);
    x.absorb(&(data.len() as u64).to_le_bytes());
    x.absorb(data);
    let mut out = [0u8; 64];
    x.squeeze(&mut out);
    out
}

// ------------------------------------------------------------------------------------------------
// Bundle types
// ------------------------------------------------------------------------------------------------

/// Signed camera record.
#[derive(Clone)]
pub struct CameraRecord {
    pub message: BayerSignedMsg,
    pub vk: mldsa::PublicKey,
    pub sig: mldsa::Signature,
}

impl CameraRecord {
    pub fn verify(&self) -> bool {
        self.message.verify(&self.vk, &self.sig)
    }
    fn encode(&self, w: &mut ByteWriter) -> Option<()> {
        w.bytes(&self.message.try_to_bytes().ok()?);
        w.bytes(&self.vk.0);
        w.bytes(&self.sig.0);
        Some(())
    }
}

/// Hop 2 selection or division edit.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ChainHop2Desc { Selection(Hop2Desc), Division(Hop2DivDesc) }
impl From<Hop2Desc> for ChainHop2Desc { fn from(d: Hop2Desc) -> Self { Self::Selection(d) } }
impl From<Hop2DivDesc> for ChainHop2Desc { fn from(d: Hop2DivDesc) -> Self { Self::Division(d) } }
impl ChainHop2Desc {
    pub fn out_dims(&self) -> (usize, usize) { match self { Self::Selection(d) => d.out_dims(), Self::Division(d) => d.out_dims() } }
}
/// Hop 3 selection or division edit.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ChainHop3Desc { Selection(Hop3SelDesc), Division(Hop2DivDesc) }
impl From<Hop3SelDesc> for ChainHop3Desc { fn from(d: Hop3SelDesc) -> Self { Self::Selection(d) } }
impl From<Hop2DivDesc> for ChainHop3Desc { fn from(d: Hop2DivDesc) -> Self { Self::Division(d) } }
#[derive(Clone)]
pub enum ChainHop2Proof { Selection(Hop2Proof), Division(Hop2DivProof) }
#[derive(Clone)]
pub enum ChainHop3Proof { Selection(Hop3SelProof), Division(Hop3DivProof) }
impl ChainHop2Proof {
    fn terminal_mut(&mut self) -> Option<&mut ZkTerminalProof> { match self {
        Self::Selection(Hop2Proof::Zk(z)) => Some(&mut z.terminal),
        Self::Division(Hop2DivProof::Zk(z)) => Some(&mut z.terminal),
        _ => None,
    }}
}

/// Public descriptors of the chain.
#[derive(Clone, Debug)]
pub struct ChainDescs {
    pub develop: DevDescriptor,
    pub dct: DctDesc,
    pub hop2: ChainHop2Desc,
    pub hop3: ChainHop3Desc,
}

fn chain_tables_match(descs: &ChainDescs) -> bool {
    let q1 = &descs.dct.qtables;
    let q2 = match &descs.hop2 {
        ChainHop2Desc::Selection(_) => q1,
        ChainHop2Desc::Division(d) if d.q_in() == q1 => d.q_out(),
        ChainHop2Desc::Division(_) => return false,
    };
    match &descs.hop3 {
        ChainHop3Desc::Selection(d) => d.qtables() == q2,
        ChainHop3Desc::Division(d) => d.q_in() == q2,
    }
}

/// Public three-hop proof bundle (with the published JPEG).
#[derive(Clone)]
pub struct ChainBundle {
    pub camera: CameraRecord,
    pub descs: ChainDescs,
    /// Hop 1: development and uplink DCT proof (folded header) and coefficient commitment `u_1`.
    pub hop1: DevelopProof,
    pub u_1: Vec<Rq>,
    /// Hop 2: edit proof (folded header) and commitment `u_2`.
    pub hop2: ChainHop2Proof,
    pub u_2: Vec<Rq>,
    /// Hop 3: publishing proof with the Star-S2 tail and the only public terminal.
    pub hop3: ChainHop3Proof,
    pub jpeg: Vec<u8>,
}

/// Private hand-off: masked responses of the upstream folded terminals in chain order (Hop 1,
/// Hop 2).
#[derive(Clone)]
pub struct Handoff {
    pub witnesses: Vec<ZkMaskedTerminalWitness>,
}

/// Composition mode of a three-hop provenance chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ChainMode {
    /// Upstream hops end in folded-header terminals whose masked responses travel in the private
    /// hand-off and are merged by Hop 3's Star-S2 tail into one public terminal.
    #[default]
    Star,
    /// Every hop ends in its own public terminal with no tail merge and no private hand-off.
    CommitAndProve,
}

impl ChainMode {
    const fn wire_tag(self) -> u8 {
        match self {
            Self::Star => 0,
            Self::CommitAndProve => 1,
        }
    }

    const fn from_wire_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Star),
            1 => Some(Self::CommitAndProve),
            _ => None,
        }
    }
}

/// Profiles of the chain; in [`ChainMode::Star`] the upstream profiles run their terminals in
/// folded-header mode, while in [`ChainMode::CommitAndProve`] every hop ends in a public terminal.
#[derive(Clone)]
pub struct ChainProfiles {
    pub mode: ChainMode,
    pub camera: DevelopCamera,
    /// Hop 1 (development and uplink DCT in one relation).
    pub hop1: DevelopProfile,
    pub hop2: Hop2Profile,
    pub hop2_div: Option<Hop2DivProfile>,
    /// Hop 3 selection profile; in `Star` mode the tail replaces its schedule per chain.
    pub hop3: Hop3SelProfile,
    pub hop3_div: Option<Hop3DivProfile>,
    /// Tail derived for the last upstream terminal shape seen (the shape follows from the
    /// profiles, so repeated verifications derive it once).
    tail_memo: Arc<Mutex<Option<TailMemo>>>,
}

type TailMemo = (Vec<LimbPlan>, Vec<(usize, usize)>, StarTailProfile, Hop3SelProfile);

fn set_folded(s: &mut crate::fold::Schedule, hop: u32) -> Option<()> {
    s.zk_terminal.as_mut()?.ctx = Some(ZkTerminalContext::folded(hop, CHAIN_HOPS));
    Some(())
}

fn set_public(s: &mut crate::fold::Schedule, hop: u32) -> Option<()> {
    s.zk_terminal.as_mut()?.ctx = Some(ZkTerminalContext::public(hop, CHAIN_HOPS));
    Some(())
}

impl ChainProfiles {
    /// Derive all profiles for a `width x height` Bayer frame and the given descriptors in
    /// [`ChainMode::Star`].
    pub fn derive(width: usize, height: usize, descs: &ChainDescs) -> Result<Self, String> {
        Self::derive_with_mode(width, height, descs, ChainMode::Star)
    }

    /// Derive all profiles for a `width x height` Bayer frame and descriptors in `mode`.
    pub fn derive_with_mode(width: usize, height: usize, descs: &ChainDescs, mode: ChainMode) -> Result<Self, String> {
        let probe = DevelopCamera::derived(width, height, 12, 5, true);
        let op0 = crate::develop::DevelopOp::new(&descs.develop, width, height, &probe.profile.params)
            .map_err(|e| format!("development descriptor: {e:?}"))?;
        let (w1, h1) = (descs.dct.width, descs.dct.height);
        if (op0.out_w, op0.out_h) != (w1, h1) {
            return Err("the DCT descriptor must cover the developed image".into());
        }
        let l_rem = descs.dct.rem_planes().map_err(|e| format!("{e:?}"))?;
        let mut found = None;
        let mut why = String::new();
        'outer: for kappa in 12..=16 {
            for kappa2 in 5..=8 {
                let cam = match (width, height, kappa, kappa2) {
                    (4000, 3000, 12, 5) => DevelopCamera::from_bayer(&BayerCameraProfile::bayer_12mp_zk()),
                    (6000, 5000, 12, 5) => DevelopCamera::from_bayer(&BayerCameraProfile::bayer_30mp_zk()),
                    _ => DevelopCamera::derived(width, height, kappa, kappa2, true),
                };
                match DevelopProfile::derive_hop1(
                    &cam,
                    op0.output_len(),
                    u32::from(descs.develop.kernel_shift),
                    op0.table_size(),
                    (w1, h1, l_rem),
                ) {
                    Ok(p) => {
                        found = Some((cam, p));
                        break 'outer;
                    }
                    Err(e) => why = e,
                }
            }
        }
        let (camera, mut hop1) = found.ok_or_else(|| format!("no Hop 1 profile: {why}"))?;
        let set_upstream = match mode {
            ChainMode::Star => set_folded,
            ChainMode::CommitAndProve => set_public,
        };
        set_upstream(&mut hop1.edit.schedule, 1).ok_or("Hop 1 profile is not ZK")?;
        let u1_cp = hop1.dct.as_ref().ok_or("Hop 1 profile has no DCT block")?.out_commit.clone();
        let q1 = &descs.dct.qtables;
        let q2 = match &descs.hop2 {
            ChainHop2Desc::Selection(d) => { if d.in_dims() != (w1, h1) { return Err("Hop 2 input dimensions mismatch".into()); } q1 },
            ChainHop2Desc::Division(d) => { if d.q_in() != q1 { return Err("Hop 2 input tables mismatch".into()); } d.q_out() },
        };
        match &descs.hop3 {
            ChainHop3Desc::Selection(d) if d.qtables() != q2 => return Err("Hop 3 input tables mismatch".into()),
            ChainHop3Desc::Division(d) if d.q_in() != q2 => return Err("Hop 3 input tables mismatch".into()),
            _ => {},
        }
        let (w2, h2) = descs.hop2.out_dims();
        let u2_cp = HopCommitProfile::derive(w2, h2, true).map_err(|e| format!("{e:?}"))?;
        let mut hop2 = Hop2Profile::derive(&u1_cp, &u2_cp).map_err(|e| format!("{e:?}"))?;
        set_upstream(&mut hop2.schedule, 2).ok_or("Hop 2 profile is not ZK")?;
        let mut hop3 = Hop3SelProfile::derive(&u2_cp).map_err(|e| format!("{e:?}"))?;
        if mode == ChainMode::CommitAndProve {
            set_public(&mut hop3.schedule, CHAIN_HOPS).ok_or("Hop 3 profile is not ZK")?;
        }
        let hop2_div = match &descs.hop2 {
            ChainHop2Desc::Selection(_) => None,
            ChainHop2Desc::Division(d) => {
                let mut p = Hop2DivProfile::derive(&u1_cp, &u2_cp, d.rem_planes().map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
                p.operator(d).map_err(|e| format!("{e:?}"))?;
                set_upstream(&mut p.schedule, 2).ok_or("Hop 2 division profile is not ZK")?;
                Some(p)
            }
        };
        let hop3_div = match &descs.hop3 {
            ChainHop3Desc::Selection(d) => { if d.in_dims() != (w2, h2) { return Err("Hop 3 input dimensions mismatch".into()); } None },
            ChainHop3Desc::Division(d) => {
                let (ow, oh) = d.out_dims();
                let mut p = Hop3DivProfile::derive(&u2_cp, ow, oh, d.rem_planes().map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
                p.operator(d).map_err(|e| format!("{e:?}"))?;
                if mode == ChainMode::CommitAndProve {
                    set_public(&mut p.schedule, CHAIN_HOPS).ok_or("Hop 3 division profile is not ZK")?;
                }
                Some(p)
            }
        };
        let out = Self { mode, camera, hop1, hop2, hop2_div, hop3, hop3_div, tail_memo: Arc::default() };
        if let Some((hop, i)) = out.msis_instances().into_iter().find(|(_, i)| !crate::profile_builder::msis_instance_passes(i)) {
            return Err(format!("Module-SIS gate fails: {hop} {} (rank {}, radius {:.4e})", i.name, i.rank, i.l2_radius));
        }
        if let Some(c) = out.fold_nowrap_checks().into_iter().find(|(_, c)| !c.ok()) {
            return Err(format!("JL no-wrap rule fails: {} level {} beta_in {}", c.0, c.1.level, c.1.beta_in));
        }
        Ok(out)
    }

    /// Every Module-SIS instance of the hop profiles the chain runs, tagged with the hop (the
    /// Star-S2 tail depends on the upstream terminal statements; its instances come from
    /// [`StarTailProfile::msis_instances`]). The hidden outputs `u_1` (Hop 1) and `u_2` (Hop 2)
    /// appear as `out_A` at their two-sided radius, the inputs `u_1` (Hop 2) and `u_2` (Hop 3) as
    /// `in_A` at the one-sided radius against the exact upstream output.
    ///
    /// The outer instance `in_B|in_B_blind` of an input compares the hop's opening (norm at most
    /// its `W_0`) with the opening that the previous hop's extractor fixed, so its radius is
    /// `W_0 + beta_up`, where `beta_up` bounds `(t, r_B)` of that upstream opening: the norm of
    /// its `(t, w_hat)` and blinding segments at Hop 1, the batched bound of the segments holding
    /// them at Hop 2. The per-hop profiles register `2 W_0`; this list keeps the larger radius.
    pub fn msis_instances(&self) -> Vec<(&'static str, crate::profile::MsisInstance)> {
        use crate::hop1_dct::{SEG_OUT_R, SEG_OUT_TW};
        let mut out: Vec<(&'static str, crate::profile::MsisInstance)> = Vec::new();
        out.extend(self.hop1.edit.msis_instances().into_iter().map(|i| ("hop1", i)));
        let (hop2, w0_2, seg_2) = match &self.hop2_div {
            Some(p) => (p.msis_instances(), p.root_cfg.beta_0, p.root_cfg.seg_beta),
            None => (self.hop2.msis_instances(), self.hop2.root_cfg.beta_0, self.hop2.root_cfg.seg_beta),
        };
        let (hop3, w0_3) = match &self.hop3_div {
            Some(p) => (p.msis_instances(), p.root_cfg.beta_0),
            None => (self.hop3.msis_instances(), self.hop3.root_cfg.beta_0),
        };
        let up_1 = self.hop1.dct_config().map_or(0.0, |dc| (dc.seg_beta[SEG_OUT_TW] as f64).hypot(dc.seg_beta[SEG_OUT_R] as f64));
        let up_2 = (seg_2[0] as f64).hypot(seg_2[3] as f64);
        let link = |mut i: crate::profile::MsisInstance, w0: u64, up: f64| {
            if i.name.starts_with("in_B") {
                i.l2_radius = i.l2_radius.max((w0 as f64 + up).ceil());
            }
            i
        };
        out.extend(hop2.into_iter().map(|i| ("hop2", link(i, w0_2, up_1))));
        out.extend(hop3.into_iter().map(|i| ("hop3", link(i, w0_3, up_2))));
        out
    }

    /// The hidden output commitments: `u_1` (Hop 1) and `u_2` (Hop 2).
    pub fn output_commitments(&self) -> Option<[&HopCommitProfile; 2]> {
        let u2 = self.hop2_div.as_ref().map_or(&self.hop2.out_commit, |p| &p.out_commit);
        Some([&self.hop1.dct.as_ref()?.out_commit, u2])
    }

    /// JL no-wrap checks of the fold levels of the upstream proofs (and Hop 3 in
    /// [`ChainMode::CommitAndProve`]).
    pub fn fold_nowrap_checks(&self) -> Vec<(&'static str, NoWrapCheck)> {
        let mut out = Vec::new();
        let tag = |name: &'static str, v: Vec<NoWrapCheck>| v.into_iter().map(move |c| (name, c));
        out.extend(tag("hop1", fold_nowrap_checks(&self.hop1.edit.schedule, self.hop1.edit.root_cfg.beta_0)));
        let (schedule, beta) = self.hop2_div.as_ref().map_or((&self.hop2.schedule, self.hop2.root_cfg.beta_0), |p| (&p.schedule, p.root_cfg.beta_0));
        out.extend(tag("hop2", fold_nowrap_checks(schedule, beta)));
        if self.mode == ChainMode::CommitAndProve {
            let (s3, b3) = self.hop3_div.as_ref().map_or((&self.hop3.schedule, self.hop3.root_cfg.beta_0), |p| (&p.schedule, p.root_cfg.beta_0));
            out.extend(tag("hop3", fold_nowrap_checks(s3, b3)));
        }
        out
    }

    /// Limb plans and terminal ranks of the two upstream hops determined directly by the profiles
    /// (defined only in [`ChainMode::Star`]).
    pub fn upstream_terminal_shapes(&self) -> Option<(Vec<LimbPlan>, Vec<(usize, usize)>)> {
        if self.mode != ChainMode::Star {
            return None;
        }
        let lay1 = crate::compress::ZkEditRootLayout::from_config(
            self.hop1.edit.params_v(),
            self.hop1.edit.params_rem.as_ref(),
            self.hop1.edit.r_plane,
            self.hop1.edit.l_planes,
            &self.hop1.edit.root_cfg,
        )?;
        let (_, _, tl1, tb1) = crate::star_tail::terminal_shape(
            &self.hop1.edit.schedule,
            lay1.num_vars,
            self.hop1.edit.root_cfg.beta_0,
        )?;
        let plan1 = LimbPlan::from_terminal(&tl1, &tb1)?;
        let zt1 = self.hop1.edit.schedule.zk_terminal.as_ref()?;
        let (sched2, n2, beta2) = self.hop2_div.as_ref().map_or(
            (&self.hop2.schedule, self.hop2.layout.num_vars, self.hop2.root_cfg.beta_0),
            |p| (&p.schedule, p.layout.num_vars, p.root_cfg.beta_0),
        );
        let (_, _, tl2, tb2) = crate::star_tail::terminal_shape(sched2, n2, beta2)?;
        let plan2 = LimbPlan::from_terminal(&tl2, &tb2)?;
        let zt2 = sched2.zk_terminal.as_ref()?;
        Some((
            vec![plan1, plan2],
            vec![(zt1.kappa_term, zt1.kappa_mu), (zt2.kappa_term, zt2.kappa_mu)],
        ))
    }

    /// Derive the Star-S2 tail directly from the profiles (only defined in [`ChainMode::Star`]).
    pub fn star_tail(&self) -> Option<StarTailProfile> {
        let (plans, ranks) = self.upstream_terminal_shapes()?;
        self.tail_for_shapes(plans, ranks).ok().map(|(tail, _)| tail)
    }

    /// Star-S2 tail of Hop 3 for upstream statements `sts`, and the Hop 3 profile running it.
    pub fn tail_for(&self, sts: &[ZkFoldedTerminalStatement]) -> Result<(StarTailProfile, Hop3SelProfile), String> {
        let plans: Vec<LimbPlan> = sts
            .iter()
            .map(|s| LimbPlan::from_terminal(&s.layout, &s.bounds))
            .collect::<Option<_>>()
            .ok_or("upstream terminal has no limb plan")?;
        if let Some(st) = sts.iter().find(|st| !terminal_nowrap_check(st, 7).ok()) {
            return Err(format!("JL no-wrap rule fails at an upstream terminal: {}", st.bounds.beta_6_tot));
        }
        let ranks: Vec<(usize, usize)> = sts.iter().map(|s| (s.params.kappa_term, s.params.kappa_mu)).collect();
        self.tail_for_shapes(plans, ranks)
    }

    /// [`Self::tail_for`] from the limb plans and ranks of the upstream terminals.
    pub fn tail_for_shapes(
        &self,
        plans: Vec<LimbPlan>,
        ranks: Vec<(usize, usize)>,
    ) -> Result<(StarTailProfile, Hop3SelProfile), String> {
        if let Some((p, r, tail, star)) = self.tail_memo.lock().ok().as_deref().and_then(Option::as_ref) {
            if *p == plans && *r == ranks {
                return Ok((tail.clone(), star.clone()));
            }
        }
        let h3 = &self.hop3;
        let (schedule, num_vars, beta, ell, seed) = self.hop3_div.as_ref().map_or(
            (&h3.schedule, h3.layout.num_vars, h3.root_cfg.beta_0, h3.layout.ell_norm_0, &h3.edit_seed),
            |p| (&p.schedule, p.layout.num_vars, p.root_cfg.beta_0, p.layout.ell_norm_0, &p.edit_seed));
        let tail = StarTailProfile::derive(
            schedule,
            num_vars,
            beta,
            ell,
            &plans,
            &ranks,
            seed,
            CHAIN_HOPS,
        )?;
        let mut star = h3.clone();
        star.schedule = tail.schedule.clone();
        if let Ok(mut memo) = self.tail_memo.lock() {
            *memo = Some((plans, ranks, tail.clone(), star.clone()));
        }
        Ok((tail, star))
    }
}

// ------------------------------------------------------------------------------------------------
// Header encodings, digests and bindings
// ------------------------------------------------------------------------------------------------

/// Canonical encoding of a zero-knowledge development proof (published claim and body).
pub fn encode_develop(p: &DevelopProof) -> Option<Vec<u8>> {
    let z = p.body.zk.as_ref()?;
    let mut w = ByteWriter::default();
    for s in p.lookup.to_scalars() {
        w.fq4(s);
    }
    w.rqs(&p.w1.u_w1);
    w.rqs(&p.w1.v_w1);
    w.rqs(&z.header.u_alg);
    w.sc1(&z.header.sc1);
    w.rqs(&z.header.v_w);
    match &z.header.rem {
        Some(r) => {
            w.u64(1);
            w.rqs(&r.u_rem);
            w.sc2(&r.sc2);
            w.nu(&r.nu_schnorr);
            w.rqs(&r.v_rem);
        }
        None => w.u64(0),
    }
    match &p.dct {
        Some(d) => {
            w.u64(1);
            w.rqs(&d.u_rem);
            w.rqs(&d.u_alg);
            w.sc2(&d.sc2);
            w.nu(&d.nu);
            w.sc1(&d.sc1);
            w.rqs(&d.v_w1);
            w.rqs(&d.v_out);
            w.rqs(&d.v_rem);
        }
        None => w.u64(0),
    }
    match &p.scq {
        Some(q) => {
            w.u64(1);
            for v in [q.q_val, q.a_val, q.f_val] {
                w.fq4(v);
            }
            for rounds in [&q.rounds_s, &q.rounds_f, &q.rounds_m] {
                w.fq4s(&rounds.iter().flatten().copied().collect::<Vec<_>>());
            }
        }
        None => w.u64(0),
    }
    w.levels(&z.folds);
    w.terminal(&z.terminal);
    Some(w.out)
}

/// Canonical encoding of a zero-knowledge Hop 2 proof.
pub fn encode_hop2(p: &Hop2Proof) -> Option<Vec<u8>> {
    let Hop2Proof::Zk(z) = p else { return None };
    let z: &Hop2ZkProof = z;
    let mut w = ByteWriter::default();
    w.rqs(&z.u_alg);
    w.fq4(z.s_out_hat);
    w.sc1(&z.sc1);
    w.rqs(&z.v_in);
    w.rqs(&z.v_out);
    w.levels(&z.folds);
    w.terminal(&z.terminal);
    Some(w.out)
}

/// Canonical encoding of a zero-knowledge Hop 3 selection proof.
pub fn encode_hop3(p: &Hop3SelProof) -> Option<Vec<u8>> {
    let Hop3SelProof::Zk(z) = p else { return None };
    let z: &Hop3SelZkProof = z;
    let mut w = ByteWriter::default();
    w.rqs(&z.u_alg);
    w.sc1(&z.sc1);
    w.rqs(&z.v_in);
    w.levels(&z.folds);
    w.terminal(&z.terminal);
    Some(w.out)
}

fn encode_chain_hop2(p: &ChainHop2Proof) -> Option<Vec<u8>> {
    match p {
        ChainHop2Proof::Selection(p) => encode_hop2(p),
        ChainHop2Proof::Division(Hop2DivProof::Zk(z)) => {
            let mut w = ByteWriter::default();
            w.rqs(&z.u_rem); w.rqs(&z.u_alg); w.sc2(&z.sc2_out); w.nu(&z.nu_out_schnorr);
            w.sc2(&z.sc2_rem); w.nu(&z.nu_rem_schnorr); w.sc1(&z.sc1);
            w.rqs(&z.v_in); w.rqs(&z.v_out); w.rqs(&z.v_rem); w.levels(&z.folds); w.terminal(&z.terminal);
            Some(w.out)
        }
        _ => None,
    }
}
#[cfg(test)]
pub(crate) fn encode_chain_hop3(p: &ChainHop3Proof) -> Option<Vec<u8>> {
    match p {
        ChainHop3Proof::Selection(p) => encode_hop3(p),
        ChainHop3Proof::Division(Hop3DivProof::Zk(z)) => {
            let mut w = ByteWriter::default();
            w.rqs(&z.u_rem); w.rqs(&z.u_alg); w.sc2(&z.sc2_rem); w.nu(&z.nu_rem_schnorr);
            w.sc1(&z.sc1); w.rqs(&z.v_in); w.rqs(&z.v_rem); w.levels(&z.folds); w.terminal(&z.terminal);
            Some(w.out)
        }
        _ => None,
    }
}

// Reader for the length-prefixed proof format emitted by `ByteWriter`.
struct ByteReader<'a> {
    d: crate::codec::Decoder<'a>,
}
impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            d: crate::codec::Decoder::new(bytes),
        }
    }
    fn len(&mut self) -> Option<usize> {
        usize::try_from(u64::from_le_bytes(
            self.d.read_u8_slice(8)?.try_into().ok()?,
        ))
        .ok()
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.len()?;
        self.d.read_u8_slice(n)
    }
    fn rqs(&mut self) -> Option<Vec<Rq>> {
        let n = self.len()?;
        self.d.read_rq_slice(n)
    }
    fn rq(&mut self) -> Option<Rq> {
        self.d.read_rq_slice(1)?.pop()
    }
    fn fq4(&mut self) -> Option<Fq4> {
        self.d.read_fq4()
    }
    fn fq4s(&mut self) -> Option<Vec<Fq4>> {
        let n = self.len()?;
        if n > self.d.remaining() / 32 {
            return None;
        }
        (0..n).map(|_| self.fq4()).collect()
    }
    fn array_fq<const N: usize>(&mut self) -> Option<[Fq4; N]> {
        (0..N)
            .map(|_| self.fq4())
            .collect::<Option<Vec<_>>>()?
            .try_into()
            .ok()
    }
    fn i64s(&mut self) -> Option<Vec<i64>> {
        let n = self.len()?;
        if n > self.d.remaining() / 8 {
            return None;
        }
        (0..n)
            .map(|_| {
                Some(i64::from_le_bytes(
                    self.d.read_u8_slice(8)?.try_into().ok()?,
                ))
            })
            .collect()
    }
    fn polys(&mut self) -> Option<Vec<[i64; D]>> {
        let n = self.len()?;
        if n > self.d.remaining() / (D * 8) {
            return None;
        }
        (0..n)
            .map(|_| {
                let mut p = [0; D];
                for v in &mut p {
                    *v = i64::from_le_bytes(self.d.read_u8_slice(8)?.try_into().ok()?);
                }
                Some(p)
            })
            .collect()
    }
    fn challenge(&mut self) -> Option<Challenge> {
        let b = self.d.read_u8_slice(D)?;
        let mut c = [0i8; D];
        for (x, y) in c.iter_mut().zip(b) {
            *x = *y as i8;
        }
        let c = Challenge(c);
        c.is_valid_certified().then_some(c)
    }
    fn schnorr(&mut self) -> Option<QuadSchnorrProof4> {
        Some(QuadSchnorrProof4 {
            c0: self.fq4()?,
            c1: self.fq4()?,
            z: self.fq4()?,
        })
    }
    fn rounds<const N: usize>(&mut self) -> Option<Vec<[Fq4; N]>> {
        let n = self.len()?;
        if n > self.d.remaining() / (N * 32) {
            return None;
        }
        (0..n).map(|_| self.array_fq()).collect()
    }
    fn norm(&mut self) -> Option<ExactNormZkProof> {
        Some(ExactNormZkProof {
            sumcheck: crate::sumcheck_ext::ExactNormSumcheckProof {
                mask_sum: self.fq4()?,
                round_polys: self.rounds()?,
            },
            schnorr: self.schnorr()?,
        })
    }
    fn sc1(&mut self) -> Option<MaskedSc1Proof4> {
        Some(MaskedSc1Proof4 {
            mask_sum: self.fq4()?,
            round_polys: self.rounds()?,
        })
    }
    fn sc2(&mut self) -> Option<MaskedSc2Proof4> {
        Some(MaskedSc2Proof4 {
            s_rem_hat: self.fq4()?,
            mask_sum: self.fq4()?,
            round_polys: self.rounds()?,
        })
    }
    fn nu(&mut self) -> Option<NuBitsSchnorrProof4> {
        Some(NuBitsSchnorrProof4 {
            c0: self.fq4()?,
            c1: self.fq4()?,
            z_nu: self.fq4s()?,
        })
    }
    fn levels(&mut self) -> Option<Vec<ZkLevelProof>> {
        let n = self.len()?;
        if n > self.d.remaining() / 8 {
            return None;
        }
        (0..n)
            .map(|_| {
                let u1 = self.rqs()?;
                let u_jl = match self.len()? {
                    0 => None,
                    1 => Some(self.rqs()?),
                    _ => return None,
                };
                let p_jl = self.i64s()?;
                let sign_schnorr = if p_jl.is_empty() { None } else { Some(self.schnorr()?) };
                Some(ZkLevelProof {
                    u1,
                    u_jl,
                    p_jl,
                    sign_schnorr,
                    norm_proof: self.norm()?,
                    b_lifts: self.rqs()?.try_into().ok()?,
                    u2: self.rqs()?,
                })
            })
            .collect()
    }
    fn terminal(&mut self) -> Option<ZkTerminalProof> {
        let t_term = [self.rqs()?, self.rqs()?, self.rqs()?];
        let p_jl = self.i64s()?.try_into().ok()?;
        let sign_schnorr = self.schnorr()?;
        let norm_proof = self.norm()?;
        let b_lifts = self.rqs()?.try_into().ok()?;
        let u_mu = self.rqs()?;
        let h_wire = self.rqs()?.try_into().ok()?;
        let g1_tilde = self.rqs()?.try_into().ok()?;
        let tag = self.len()?;
        if tag > 1 {
            return None;
        }
        let (folded, c, z_s, z_rt, d_term, z_mu, z_rmu) = if tag == 1 {
            (
                Some(crate::fold::ZkFoldedFirstMessages {
                    w_t: self.rqs()?,
                    w_mu: self.rqs()?,
                    v_mu: self.rq()?,
                }),
                [Challenge([0; D]); 3],
                Vec::new(),
                Vec::new(),
                Challenge([0; D]),
                Vec::new(),
                Vec::new(),
            )
        } else {
            (
                None,
                [self.challenge()?, self.challenge()?, self.challenge()?],
                self.polys()?,
                self.polys()?,
                self.challenge()?,
                self.polys()?,
                self.polys()?,
            )
        };
        Some(ZkTerminalProof {
            t_term,
            p_jl,
            sign_schnorr,
            norm_proof,
            b_lifts,
            u_mu,
            h_wire,
            g1_tilde,
            c,
            z_s,
            z_rt,
            d_term,
            z_mu,
            z_rmu,
            folded,
        })
    }
    fn lookup(&mut self, prof: &DevelopProfile) -> Option<crate::gkr_logup::ZkLookupProof> {
        use crate::gkr_logup::{ZkGkrLayer, ZkLookupProof};
        let root_product = self.array_fq()?;
        let roots = self.array_fq()?;
        let mut tree = |n: usize| -> Option<Vec<ZkGkrLayer>> {
            (0..n)
                .map(|depth| {
                    let mask_sum = if depth > 0 { Some(self.fq4()?) } else { None };
                    let rounds = (0..depth).map(|_| self.array_fq()).collect::<Option<_>>()?;
                    let products = [self.array_fq()?, self.array_fq()?, self.array_fq()?];
                    let children = self.array_fq()?;
                    Some(ZkGkrLayer {
                        mask_sum,
                        rounds,
                        products,
                        children,
                    })
                })
                .collect()
        };
        let image = tree(prof.out_len.checked_next_power_of_two()?.trailing_zeros() as usize)?;
        let table = tree(prof.table_len.checked_next_power_of_two()?.trailing_zeros() as usize)?;
        Some(ZkLookupProof {
            root_product,
            roots,
            image,
            table,
        })
    }
    fn finish(self) -> bool {
        self.d.finish()
    }
}

/// Decode one development proof using its derived profile.
pub fn decode_develop(bytes: &[u8], prof: &DevelopProfile) -> Option<DevelopProof> {
    use crate::compress::{
        CompressedEditProof, ZkCompressedEditProof, ZkEditRootHeader, ZkRemRootHeader,
    };
    let mut r = ByteReader::new(bytes);
    let lookup = r.lookup(prof)?;
    let w1 = crate::develop_proof::DevelopImageCommitments { u_w1: r.rqs()?, v_w1: r.rqs()? };
    let u_alg = r.rqs()?;
    let sc1 = r.sc1()?;
    let v_w = r.rqs()?;
    let rem = match r.len()? {
        0 => None,
        1 => Some(ZkRemRootHeader {
            u_rem: r.rqs()?,
            sc2: r.sc2()?,
            nu_schnorr: r.nu()?,
            v_rem: r.rqs()?,
        }),
        _ => return None,
    };
    let dct = match r.len()? {
        0 => None,
        1 => Some(crate::hop1_dct::DctBlockProof {
            u_rem: r.rqs()?,
            u_alg: r.rqs()?,
            sc2: r.sc2()?,
            nu: r.nu()?,
            sc1: r.sc1()?,
            v_w1: r.rqs()?,
            v_out: r.rqs()?,
            v_rem: r.rqs()?,
        }),
        _ => return None,
    };
    let scq = match r.len()? {
        0 => None,
        1 => {
            let (q_val, a_val, f_val) = (r.fq4()?, r.fq4()?, r.fq4()?);
            let mut rounds = Vec::with_capacity(3);
            for _ in 0..3 {
                let v = r.fq4s()?;
                if v.len() % 2 != 0 {
                    return None;
                }
                rounds.push(v.chunks(2).map(|c| [c[0], c[1]]).collect::<Vec<_>>());
            }
            let rounds_m = rounds.pop()?;
            let rounds_f = rounds.pop()?;
            let rounds_s = rounds.pop()?;
            Some(crate::scq::ScqProof { q_val, a_val, f_val, rounds_s, rounds_f, rounds_m })
        }
        _ => return None,
    };
    let folds = r.levels()?;
    let terminal = r.terminal()?;
    if !r.finish() {
        return None;
    }
    Some(DevelopProof {
        lookup,
        w1,
        body: CompressedEditProof::from_zk(ZkCompressedEditProof {
            header: ZkEditRootHeader {
                u_alg,
                sc1,
                v_w,
                rem,
            },
            folds,
            terminal,
        }),
        dct,
        scq,
    })
}
/// Decode one Hop 2 proof.
pub fn decode_hop2(bytes: &[u8]) -> Option<Hop2Proof> {
    let mut r = ByteReader::new(bytes);
    let z = Hop2ZkProof {
        u_alg: r.rqs()?,
        s_out_hat: r.fq4()?,
        sc1: r.sc1()?,
        v_in: r.rqs()?,
        v_out: r.rqs()?,
        folds: r.levels()?,
        terminal: r.terminal()?,
    };
    r.finish().then_some(Hop2Proof::Zk(Box::new(z)))
}
/// Decode one Hop 3 proof.
pub fn decode_hop3(bytes: &[u8]) -> Option<Hop3SelProof> {
    let mut r = ByteReader::new(bytes);
    let z = Hop3SelZkProof {
        u_alg: r.rqs()?,
        sc1: r.sc1()?,
        v_in: r.rqs()?,
        folds: r.levels()?,
        terminal: r.terminal()?,
    };
    r.finish().then_some(Hop3SelProof::Zk(Box::new(z)))
}

/// `dig_64(hdr) = SHAKE256("zkdrk-hop-hdr-dig64-v1" || len || encode(hdr))`.
pub fn header_digest(encoded: &[u8]) -> [u8; 64] {
    shake64(HDR_DIGEST_DOMAIN, encoded)
}

/// One upstream entry `(commitment, descriptor, header digest)` of a binding.
pub struct Upstream<'a> {
    pub u: &'a [Rq],
    pub desc: Vec<u8>,
    pub digest: [u8; 64],
}

/// Statement binding of proof `sub` of hop `hop` in [`ChainMode::Star`]: chain length, hop index,
/// mode tags, camera record, upstream entries in chain order, own descriptor and output statement.
pub fn hop_binding(
    hop: u32,
    sub: u32,
    camera: &CameraRecord,
    upstream: &[Upstream<'_>],
    desc: &[u8],
    out_stmt: &[u8],
) -> [u8; 64] {
    hop_binding_with_mode(ChainMode::Star, hop, sub, camera, upstream, desc, out_stmt)
}

/// Statement binding of proof `sub` of hop `hop` in `mode`: chain length, hop index, domain-separated
/// terminal and tail-merge mode tags, camera record, upstream entries in chain order, own descriptor
/// and output statement.
pub fn hop_binding_with_mode(
    mode: ChainMode,
    hop: u32,
    sub: u32,
    camera: &CameraRecord,
    upstream: &[Upstream<'_>],
    desc: &[u8],
    out_stmt: &[u8],
) -> [u8; 64] {
    let mut w = ByteWriter::default();
    w.u64(CHAIN_HOPS as u64);
    w.u64(hop as u64);
    w.u64(sub as u64);
    let (term_tag, merge_tag) = match mode {
        ChainMode::Star => {
            let folded = hop < CHAIN_HOPS;
            (
                if folded { 1 } else { 0 },
                if folded { 0 } else { (CHAIN_HOPS - 1) as u64 },
            )
        }
        ChainMode::CommitAndProve => (0, 0),
    };
    w.u64(term_tag); // terminal mode tag: 1 = folded header, 0 = public terminal
    w.u64(merge_tag); // tail-merge tag: upstream hop count (2 in Star Hop 3, 0 otherwise)
    camera.encode(&mut w).expect("validated camera record");
    w.u64(upstream.len() as u64);
    for up in upstream {
        w.rqs(up.u);
        w.bytes(&up.desc);
        w.bytes(&up.digest);
    }
    w.bytes(desc);
    w.bytes(out_stmt);
    shake64(BINDING_DOMAIN, &w.out)
}

fn rq_bytes(u: &[Rq]) -> Vec<u8> {
    let mut w = ByteWriter::default();
    w.rqs(u);
    w.out
}

// ------------------------------------------------------------------------------------------------
// Compact schema-driven bundle wire codec (matches `chain_size` byte-for-byte on the proof part)
// ------------------------------------------------------------------------------------------------

fn is_canonical_rq(r: &Rq) -> bool {
    r.0.iter().all(|c| c.0 < crate::field::P)
}

fn pack_rqs_checked(v: &[Rq], expected: usize, out: &mut Vec<u8>) -> Option<()> {
    if v.len() != expected || !v.iter().all(is_canonical_rq) {
        return None;
    }
    crate::codec::pack_rq_slice(v, out);
    Some(())
}

fn pack_fq4_checked(x: Fq4, out: &mut Vec<u8>) -> Option<()> {
    if !x.is_canonical() {
        return None;
    }
    crate::codec::pack_fq4(x, out);
    Some(())
}

fn pack_schnorr_checked(s: &QuadSchnorrProof4, out: &mut Vec<u8>) -> Option<()> {
    pack_fq4_checked(s.c0, out)?;
    pack_fq4_checked(s.c1, out)?;
    pack_fq4_checked(s.z, out)
}

fn pack_sc1_checked(s: &MaskedSc1Proof4, expected_rounds: usize, out: &mut Vec<u8>) -> Option<()> {
    if s.round_polys.len() != expected_rounds {
        return None;
    }
    pack_fq4_checked(s.mask_sum, out)?;
    for poly in &s.round_polys {
        for &v in poly {
            pack_fq4_checked(v, out)?;
        }
    }
    Some(())
}

fn pack_sc2_checked(s: &MaskedSc2Proof4, expected_rounds: usize, out: &mut Vec<u8>) -> Option<()> {
    if s.round_polys.len() != expected_rounds {
        return None;
    }
    pack_fq4_checked(s.s_rem_hat, out)?;
    pack_fq4_checked(s.mask_sum, out)?;
    for poly in &s.round_polys {
        for &v in poly {
            pack_fq4_checked(v, out)?;
        }
    }
    Some(())
}

fn pack_nu_checked(s: &NuBitsSchnorrProof4, expected_planes: usize, out: &mut Vec<u8>) -> Option<()> {
    if s.z_nu.len() != expected_planes {
        return None;
    }
    pack_fq4_checked(s.c0, out)?;
    pack_fq4_checked(s.c1, out)?;
    for &v in &s.z_nu {
        pack_fq4_checked(v, out)?;
    }
    Some(())
}

fn pack_norm_checked(n: &ExactNormZkProof, expected_rounds: usize, out: &mut Vec<u8>) -> Option<()> {
    if n.sumcheck.round_polys.len() != expected_rounds {
        return None;
    }
    pack_fq4_checked(n.sumcheck.mask_sum, out)?;
    for poly in &n.sumcheck.round_polys {
        for &v in poly {
            pack_fq4_checked(v, out)?;
        }
    }
    pack_schnorr_checked(&n.schnorr, out)
}

fn pack_signed_checked(vals: &[i64], expected_len: usize, max_abs: u64, out: &mut Vec<u8>) -> Option<()> {
    if vals.len() != expected_len || max_abs > i64::MAX as u64 {
        return None;
    }
    if vals.iter().any(|&v| v.unsigned_abs() > max_abs) {
        return None;
    }
    crate::codec::pack_signed(vals, max_abs, out);
    Some(())
}

fn pack_signed_rings_checked(rings: &[[i64; D]], expected_rings: usize, max_abs: u64, out: &mut Vec<u8>) -> Option<()> {
    if rings.len() != expected_rings || max_abs > i64::MAX as u64 {
        return None;
    }
    let mut flat = Vec::with_capacity(rings.len().checked_mul(D)?);
    for r in rings {
        for &v in r {
            if v.unsigned_abs() > max_abs {
                return None;
            }
            flat.push(v);
        }
    }
    crate::codec::pack_signed(&flat, max_abs, out);
    Some(())
}

fn read_array_fq<const N: usize>(dec: &mut crate::codec::Decoder<'_>) -> Option<[Fq4; N]> {
    let mut arr = [Fq4::ZERO; N];
    for slot in &mut arr {
        *slot = dec.read_fq4()?;
    }
    Some(arr)
}

fn decode_schnorr_compact(dec: &mut crate::codec::Decoder<'_>) -> Option<QuadSchnorrProof4> {
    Some(QuadSchnorrProof4 {
        c0: dec.read_fq4()?,
        c1: dec.read_fq4()?,
        z: dec.read_fq4()?,
    })
}

fn decode_sc1_compact(dec: &mut crate::codec::Decoder<'_>, rounds: usize) -> Option<MaskedSc1Proof4> {
    let mask_sum = dec.read_fq4()?;
    let mut round_polys = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        round_polys.push(read_array_fq::<2>(dec)?);
    }
    Some(MaskedSc1Proof4 { mask_sum, round_polys })
}

fn decode_sc2_compact(dec: &mut crate::codec::Decoder<'_>, rounds: usize) -> Option<MaskedSc2Proof4> {
    let s_rem_hat = dec.read_fq4()?;
    let mask_sum = dec.read_fq4()?;
    let mut round_polys = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        round_polys.push(read_array_fq::<3>(dec)?);
    }
    Some(MaskedSc2Proof4 { s_rem_hat, mask_sum, round_polys })
}

fn decode_nu_compact(dec: &mut crate::codec::Decoder<'_>, planes: usize) -> Option<NuBitsSchnorrProof4> {
    let c0 = dec.read_fq4()?;
    let c1 = dec.read_fq4()?;
    let mut z_nu = Vec::with_capacity(planes);
    for _ in 0..planes {
        z_nu.push(dec.read_fq4()?);
    }
    Some(NuBitsSchnorrProof4 { c0, c1, z_nu })
}

fn decode_norm_compact(dec: &mut crate::codec::Decoder<'_>, rounds: usize) -> Option<ExactNormZkProof> {
    let mask_sum = dec.read_fq4()?;
    let mut round_polys = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        round_polys.push(read_array_fq::<3>(dec)?);
    }
    let schnorr = decode_schnorr_compact(dec)?;
    Some(ExactNormZkProof {
        sumcheck: crate::sumcheck_ext::ExactNormSumcheckProof { mask_sum, round_polys },
        schnorr,
    })
}

fn encode_level_compact(
    l: &ZkLevelProof,
    params: &crate::fold::LevelParams,
    beta_in: u64,
    ell: usize,
    out: &mut Vec<u8>,
) -> Option<()> {
    let cfg = params.zk_config.as_ref()?;
    let jl = cfg.jl_params(beta_in)?;
    pack_rqs_checked(&l.u1, params.kappa_b, out)?;
    match (cfg.separate_u_jl, &l.u_jl) {
        (true, Some(u)) => pack_rqs_checked(u, params.jl_commit_rank(), out)?,
        (false, None) => {}
        _ => return None,
    }
    if cfg.jl_tower {
        if !l.p_jl.is_empty() || l.sign_schnorr.is_some() {
            return None;
        }
    } else {
        pack_signed_checked(&l.p_jl, crate::jl::JL_ZK_ROWS, jl.b_p_inf, out)?;
        pack_schnorr_checked(l.sign_schnorr.as_ref()?, out)?;
    }
    pack_norm_checked(&l.norm_proof, ell, out)?;
    pack_rqs_checked(&l.b_lifts, crate::jl::JL_LIFTS, out)?;
    pack_rqs_checked(&l.u2, params.kappa_d, out)
}

fn decode_level_compact(
    dec: &mut crate::codec::Decoder<'_>,
    params: &crate::fold::LevelParams,
    beta_in: u64,
    ell: usize,
) -> Option<ZkLevelProof> {
    let n = ZkLevelProof::checked_expected_bytes(params, beta_in, ell)?;
    ZkLevelProof::from_bytes(dec.read_u8_slice(n)?, params, beta_in, ell)
}

fn encode_terminal_compact(
    t: &ZkTerminalProof,
    zt: &crate::fold::ZkTerminalParams,
    n_in: usize,
    beta_in: u64,
    folded: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    let lay = zt.checked_layout(n_in)?;
    let bounds = zt.checked_bounds(n_in, beta_in)?;
    let jl = crate::jl::BimodalJlParams::try_new(beta_in, zt.jl_gamma_num, zt.jl_gamma_den)?;
    for ti in &t.t_term {
        pack_rqs_checked(ti, zt.kappa_term, out)?;
    }
    pack_signed_checked(&t.p_jl, crate::jl::JL_ZK_ROWS, jl.b_p_inf, out)?;
    pack_schnorr_checked(&t.sign_schnorr, out)?;
    pack_norm_checked(&t.norm_proof, lay.ell_norm_6, out)?;
    pack_rqs_checked(&t.b_lifts, crate::jl::JL_LIFTS, out)?;
    pack_rqs_checked(&t.u_mu, zt.kappa_mu, out)?;
    pack_rqs_checked(&t.h_wire, crate::fold::ZK_TERM_H_WIRE, out)?;
    pack_rqs_checked(&t.g1_tilde, crate::fold::ZK_TERM_CHUNKS, out)?;
    if folded {
        let f = t.folded.as_ref()?;
        if !t.z_s.is_empty() || !t.z_rt.is_empty() || !t.z_mu.is_empty() || !t.z_rmu.is_empty() {
            return None;
        }
        pack_rqs_checked(&f.w_t, zt.kappa_term, out)?;
        pack_rqs_checked(&f.w_mu, zt.kappa_mu, out)?;
        pack_rqs_checked(std::slice::from_ref(&f.v_mu), 1, out)
    } else {
        if t.folded.is_some() {
            return None;
        }
        for ci in &t.c {
            if !ci.is_valid_certified() {
                return None;
            }
            out.extend_from_slice(&ci.to_transcript_bytes());
        }
        pack_signed_rings_checked(&t.z_s, lay.m_term, bounds.b_inf_s, out)?;
        pack_signed_rings_checked(&t.z_rt, lay.m_bt, bounds.b_inf_rt, out)?;
        if !t.d_term.is_valid_certified() {
            return None;
        }
        out.extend_from_slice(&t.d_term.to_transcript_bytes());
        pack_signed_rings_checked(&t.z_mu, lay.mu_hat_len, bounds.b_inf_mu, out)?;
        pack_signed_rings_checked(&t.z_rmu, lay.m_bmu, bounds.b_inf_rmu, out)
    }
}

fn decode_terminal_compact(
    dec: &mut crate::codec::Decoder<'_>,
    zt: &crate::fold::ZkTerminalParams,
    n_in: usize,
    beta_in: u64,
    folded: bool,
) -> Option<ZkTerminalProof> {
    if !folded {
        let n = zt.checked_expected_proof_bytes(n_in, beta_in)?;
        return ZkTerminalProof::from_bytes(dec.read_u8_slice(n)?, zt, n_in, beta_in);
    }
    let lay = zt.checked_layout(n_in)?;
    let jl = crate::jl::BimodalJlParams::try_new(beta_in, zt.jl_gamma_num, zt.jl_gamma_den)?;
    let t_term = [
        dec.read_rq_slice(zt.kappa_term)?,
        dec.read_rq_slice(zt.kappa_term)?,
        dec.read_rq_slice(zt.kappa_term)?,
    ];
    let p_jl: [i64; crate::jl::JL_ZK_ROWS] = dec.read_signed(crate::jl::JL_ZK_ROWS, jl.b_p_inf)?.try_into().ok()?;
    let sign_schnorr = decode_schnorr_compact(dec)?;
    let norm_proof = decode_norm_compact(dec, lay.ell_norm_6)?;
    let b_lifts: [Rq; crate::jl::JL_LIFTS] = dec.read_rq_slice(crate::jl::JL_LIFTS)?.try_into().ok()?;
    let u_mu = dec.read_rq_slice(zt.kappa_mu)?;
    let h_wire: [Rq; crate::fold::ZK_TERM_H_WIRE] = dec.read_rq_slice(crate::fold::ZK_TERM_H_WIRE)?.try_into().ok()?;
    let g1_tilde: [Rq; crate::fold::ZK_TERM_CHUNKS] = dec.read_rq_slice(crate::fold::ZK_TERM_CHUNKS)?.try_into().ok()?;
    let w_t = dec.read_rq_slice(zt.kappa_term)?;
    let w_mu = dec.read_rq_slice(zt.kappa_mu)?;
    let v_mu = dec.read_rq_slice(1)?.pop()?;
    Some(ZkTerminalProof {
        t_term,
        p_jl,
        sign_schnorr,
        norm_proof,
        b_lifts,
        u_mu,
        h_wire,
        g1_tilde,
        c: [Challenge([0; D]); 3],
        z_s: Vec::new(),
        z_rt: Vec::new(),
        d_term: Challenge([0; D]),
        z_mu: Vec::new(),
        z_rmu: Vec::new(),
        folded: Some(crate::fold::ZkFoldedFirstMessages { w_t, w_mu, v_mu }),
    })
}

fn encode_schedule_compact(
    folds: &[ZkLevelProof],
    terminal: &ZkTerminalProof,
    schedule: &crate::fold::Schedule,
    n_0: usize,
    beta_0: u64,
    ell_norm_0: usize,
    folded: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    if folds.len() != schedule.levels.len() {
        return None;
    }
    let mut n_cur = n_0;
    let mut beta_cur = beta_0;
    let mut ell_cur = ell_norm_0;
    for (idx, (lvl, fp)) in schedule.levels.iter().zip(folds.iter()).enumerate() {
        encode_level_compact(fp, lvl, beta_cur, ell_cur, out)?;
        let lay = lvl.zk_layout(n_cur)?;
        n_cur = lay.num_vars;
        beta_cur = lvl.beta_out;
        if idx + 1 < schedule.levels.len() {
            ell_cur = lay.next_norm_num_vars?;
        }
    }
    let zt = schedule.zk_terminal.as_ref()?;
    encode_terminal_compact(terminal, zt, n_cur, beta_cur, folded, out)
}

fn decode_schedule_compact(
    dec: &mut crate::codec::Decoder<'_>,
    schedule: &crate::fold::Schedule,
    n_0: usize,
    beta_0: u64,
    ell_norm_0: usize,
    folded: bool,
) -> Option<(Vec<ZkLevelProof>, ZkTerminalProof)> {
    let mut n_cur = n_0;
    let mut beta_cur = beta_0;
    let mut ell_cur = ell_norm_0;
    let mut folds = Vec::with_capacity(schedule.levels.len());
    for (idx, lvl) in schedule.levels.iter().enumerate() {
        folds.push(decode_level_compact(dec, lvl, beta_cur, ell_cur)?);
        let lay = lvl.zk_layout(n_cur)?;
        n_cur = lay.num_vars;
        beta_cur = lvl.beta_out;
        if idx + 1 < schedule.levels.len() {
            ell_cur = lay.next_norm_num_vars?;
        }
    }
    let zt = schedule.zk_terminal.as_ref()?;
    let terminal = decode_terminal_compact(dec, zt, n_cur, beta_cur, folded)?;
    Some((folds, terminal))
}

fn tail_walk(tail: &StarTailProfile) -> Option<Vec<(usize, u64)>> {
    let mut out = Vec::with_capacity(tail.schedule.levels.len() + 1);
    let (mut n, mut beta) = (tail.n_0, tail.beta_0);
    for (i, lvl) in tail.schedule.levels.iter().enumerate() {
        if i == crate::star_tail::STAR_MERGE_AFTER_LEVEL {
            n = tail.shape.n_merged;
            beta = tail.shape.beta_tot;
        }
        out.push((n, beta));
        n = lvl.zk_layout(n)?.num_vars;
        beta = lvl.beta_out;
    }
    out.push((n, beta));
    Some(out)
}

fn encode_tail_schedule_compact(
    folds: &[ZkLevelProof],
    terminal: &ZkTerminalProof,
    tail: &StarTailProfile,
    out: &mut Vec<u8>,
) -> Option<()> {
    let walk = tail_walk(tail)?;
    if folds.len() != tail.schedule.levels.len() || walk.len() != tail.schedule.levels.len() + 1 {
        return None;
    }
    let mut ell_cur = tail.ell_norm_0;
    for (i, (lvl, fp)) in tail.schedule.levels.iter().zip(folds.iter()).enumerate() {
        let (n_cur, beta_cur) = walk[i];
        encode_level_compact(fp, lvl, beta_cur, ell_cur, out)?;
        if let Some(next) = lvl.zk_layout(n_cur)?.next_norm_num_vars {
            ell_cur = next;
        }
    }
    let &(n_fin, beta_fin) = walk.last()?;
    let zt = tail.schedule.zk_terminal.as_ref()?;
    encode_terminal_compact(terminal, zt, n_fin, beta_fin, false, out)
}

fn decode_tail_schedule_compact(
    dec: &mut crate::codec::Decoder<'_>,
    tail: &StarTailProfile,
) -> Option<(Vec<ZkLevelProof>, ZkTerminalProof)> {
    let walk = tail_walk(tail)?;
    if walk.len() != tail.schedule.levels.len() + 1 {
        return None;
    }
    let mut ell_cur = tail.ell_norm_0;
    let mut folds = Vec::with_capacity(tail.schedule.levels.len());
    for (i, lvl) in tail.schedule.levels.iter().enumerate() {
        let (n_cur, beta_cur) = walk[i];
        folds.push(decode_level_compact(dec, lvl, beta_cur, ell_cur)?);
        if let Some(next) = lvl.zk_layout(n_cur)?.next_norm_num_vars {
            ell_cur = next;
        }
    }
    let &(n_fin, beta_fin) = walk.last()?;
    let zt = tail.schedule.zk_terminal.as_ref()?;
    let terminal = decode_terminal_compact(dec, zt, n_fin, beta_fin, false)?;
    Some((folds, terminal))
}

fn encode_hop1_compact(
    p: &DevelopProof,
    prof: &DevelopProfile,
    desc: &DevDescriptor,
    folded: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    let z = p.body.zk.as_ref()?;
    let zc = prof.edit.root_cfg.zk_cfg.as_ref()?;
    let bc = zc.w1.as_ref()?;
    let lay = crate::compress::ZkEditRootLayout::from_config(
        prof.edit.params_v(),
        prof.edit.params_rem.as_ref(),
        prof.edit.r_plane,
        prof.edit.l_planes,
        &prof.edit.root_cfg,
    )?;
    // Lookup scalars (exact tree depth checked against profile).
    let n_img = prof.out_len.checked_next_power_of_two()?.trailing_zeros() as usize;
    let n_tab = prof.table_len.checked_next_power_of_two()?.trailing_zeros() as usize;
    if p.lookup.image.len() != n_img || p.lookup.table.len() != n_tab {
        return None;
    }
    for (depth, layer) in p.lookup.image.iter().enumerate() {
        if layer.mask_sum.is_some() != (depth > 0) || layer.rounds.len() != depth {
            return None;
        }
    }
    for (depth, layer) in p.lookup.table.iter().enumerate() {
        if layer.mask_sum.is_some() != (depth > 0) || layer.rounds.len() != depth {
            return None;
        }
    }
    for s in p.lookup.to_scalars() {
        pack_fq4_checked(s, out)?;
    }
    pack_rqs_checked(&p.w1.u_w1, bc.params.kappa2, out)?;
    pack_rqs_checked(&p.w1.v_w1, bc.kappa_d, out)?;
    pack_rqs_checked(&z.header.u_alg, zc.kappa_alg, out)?;
    pack_sc1_checked(&z.header.sc1, lay.ell_v, out)?;
    pack_rqs_checked(&z.header.v_w, prof.edit.root_cfg.kappa_dw, out)?;
    match (prof.edit.params_rem.as_ref(), prof.edit.root_cfg.rem.as_ref(), lay.rem.as_ref(), &z.header.rem) {
        (Some(pr), Some(rc), Some(rl), Some(r)) => {
            pack_rqs_checked(&r.u_rem, pr.kappa2, out)?;
            pack_sc2_checked(&r.sc2, rl.ell_w, out)?;
            pack_nu_checked(&r.nu_schnorr, prof.edit.l_planes, out)?;
            pack_rqs_checked(&r.v_rem, rc.kappa_drem, out)?;
        }
        (None, None, None, None) => {}
        _ => return None,
    }
    match (prof.dct_config(), &p.dct) {
        (Some(dc), Some(d)) => {
            pack_rqs_checked(&d.u_rem, dc.rem.kappa2, out)?;
            pack_rqs_checked(&d.u_alg, dc.kappa_alg, out)?;
            pack_sc2_checked(&d.sc2, dc.ell_q, out)?;
            pack_nu_checked(&d.nu, crate::hop2::HOP_COEFF_PLANES + dc.l_rem, out)?;
            pack_sc1_checked(&d.sc1, dc.ell_d, out)?;
            pack_rqs_checked(&d.v_w1, bc.kappa_d, out)?;
            pack_rqs_checked(&d.v_out, dc.kappa_dout, out)?;
            pack_rqs_checked(&d.v_rem, dc.kappa_drem, out)?;
        }
        (None, None) => {}
        _ => return None,
    }
    if let Ok(op) = prof.operator(desc) {
        let scq_geom = lay.rem.as_ref().and_then(|rl| crate::scq::ScqGeom::new(&op, lay.ell_v, rl.ell_w));
        match (scq_geom, &p.scq) {
            (Some(g), Some(q)) => {
                let (s, f, m) = g.rounds();
                if q.rounds_s.len() != s || q.rounds_f.len() != f || q.rounds_m.len() != m {
                    return None;
                }
            }
            (None, None) => {}
            _ => return None,
        }
    }
    if let Some(q) = &p.scq {
        for v in [q.q_val, q.a_val, q.f_val] {
            pack_fq4_checked(v, out)?;
        }
        for rounds in [&q.rounds_s, &q.rounds_f, &q.rounds_m] {
            for pair in rounds {
                for &v in pair {
                    pack_fq4_checked(v, out)?;
                }
            }
        }
    }
    encode_schedule_compact(
        &z.folds,
        &z.terminal,
        &prof.edit.schedule,
        lay.num_vars,
        prof.edit.root_cfg.beta_0,
        lay.ell_norm_0,
        folded,
        out,
    )
}

fn decode_hop1_compact(
    dec: &mut crate::codec::Decoder<'_>,
    prof: &DevelopProfile,
    desc: &DevDescriptor,
    folded: bool,
) -> Option<DevelopProof> {
    use crate::compress::{CompressedEditProof, ZkCompressedEditProof, ZkEditRootHeader, ZkRemRootHeader};
    use crate::gkr_logup::{ZkGkrLayer, ZkLookupProof};
    let zc = prof.edit.root_cfg.zk_cfg.as_ref()?;
    let bc = zc.w1.as_ref()?;
    let lay = crate::compress::ZkEditRootLayout::from_config(
        prof.edit.params_v(),
        prof.edit.params_rem.as_ref(),
        prof.edit.r_plane,
        prof.edit.l_planes,
        &prof.edit.root_cfg,
    )?;
    let root_product = read_array_fq::<2>(dec)?;
    let roots = read_array_fq::<4>(dec)?;
    let decode_tree = |dec: &mut crate::codec::Decoder<'_>, n: usize| -> Option<Vec<ZkGkrLayer>> {
        (0..n)
            .map(|depth| {
                let mask_sum = if depth > 0 { Some(dec.read_fq4()?) } else { None };
                let mut rounds = Vec::with_capacity(depth);
                for _ in 0..depth {
                    rounds.push(read_array_fq::<3>(dec)?);
                }
                let products = [
                    read_array_fq::<2>(dec)?,
                    read_array_fq::<2>(dec)?,
                    read_array_fq::<2>(dec)?,
                ];
                let children = read_array_fq::<4>(dec)?;
                Some(ZkGkrLayer { mask_sum, rounds, products, children })
            })
            .collect()
    };
    let n_img = prof.out_len.checked_next_power_of_two()?.trailing_zeros() as usize;
    let n_tab = prof.table_len.checked_next_power_of_two()?.trailing_zeros() as usize;
    let image = decode_tree(dec, n_img)?;
    let table = decode_tree(dec, n_tab)?;
    let lookup = ZkLookupProof { root_product, roots, image, table };
    let w1 = crate::develop_proof::DevelopImageCommitments {
        u_w1: dec.read_rq_slice(bc.params.kappa2)?,
        v_w1: dec.read_rq_slice(bc.kappa_d)?,
    };
    let u_alg = dec.read_rq_slice(zc.kappa_alg)?;
    let sc1 = decode_sc1_compact(dec, lay.ell_v)?;
    let v_w = dec.read_rq_slice(prof.edit.root_cfg.kappa_dw)?;
    let rem = match (prof.edit.params_rem.as_ref(), prof.edit.root_cfg.rem.as_ref(), lay.rem.as_ref()) {
        (Some(pr), Some(rc), Some(rl)) => Some(ZkRemRootHeader {
            u_rem: dec.read_rq_slice(pr.kappa2)?,
            sc2: decode_sc2_compact(dec, rl.ell_w)?,
            nu_schnorr: decode_nu_compact(dec, prof.edit.l_planes)?,
            v_rem: dec.read_rq_slice(rc.kappa_drem)?,
        }),
        (None, None, None) => None,
        _ => return None,
    };
    let dct = match prof.dct_config() {
        Some(dc) => Some(crate::hop1_dct::DctBlockProof {
            u_rem: dec.read_rq_slice(dc.rem.kappa2)?,
            u_alg: dec.read_rq_slice(dc.kappa_alg)?,
            sc2: decode_sc2_compact(dec, dc.ell_q)?,
            nu: decode_nu_compact(dec, crate::hop2::HOP_COEFF_PLANES + dc.l_rem)?,
            sc1: decode_sc1_compact(dec, dc.ell_d)?,
            v_w1: dec.read_rq_slice(bc.kappa_d)?,
            v_out: dec.read_rq_slice(dc.kappa_dout)?,
            v_rem: dec.read_rq_slice(dc.kappa_drem)?,
        }),
        None => None,
    };
    let op = prof.operator(desc).ok()?;
    let scq_geom = lay.rem.as_ref().and_then(|rl| crate::scq::ScqGeom::new(&op, lay.ell_v, rl.ell_w));
    let scq = match scq_geom {
        Some(g) => {
            let (s, f, m) = g.rounds();
            let q_val = dec.read_fq4()?;
            let a_val = dec.read_fq4()?;
            let f_val = dec.read_fq4()?;
            let mut read_pairs = |n: usize| -> Option<Vec<[Fq4; 2]>> {
                (0..n).map(|_| read_array_fq::<2>(dec)).collect()
            };
            let rounds_s = read_pairs(s)?;
            let rounds_f = read_pairs(f)?;
            let rounds_m = read_pairs(m)?;
            Some(crate::scq::ScqProof { q_val, a_val, f_val, rounds_s, rounds_f, rounds_m })
        }
        None => None,
    };
    let (folds, terminal) = decode_schedule_compact(
        dec,
        &prof.edit.schedule,
        lay.num_vars,
        prof.edit.root_cfg.beta_0,
        lay.ell_norm_0,
        folded,
    )?;
    Some(DevelopProof {
        lookup,
        w1,
        body: CompressedEditProof::from_zk(ZkCompressedEditProof {
            header: ZkEditRootHeader { u_alg, sc1, v_w, rem },
            folds,
            terminal,
        }),
        dct,
        scq,
    })
}

fn encode_hop2_compact(
    p: &ChainHop2Proof,
    prof: &ChainProfiles,
    folded: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    match (p, prof.hop2_div.as_ref()) {
        (ChainHop2Proof::Selection(Hop2Proof::Zk(z)), None) => {
            let cfg = &prof.hop2.root_cfg;
            let lay = &prof.hop2.layout;
            pack_rqs_checked(&z.u_alg, cfg.kappa_alg, out)?;
            pack_fq4_checked(z.s_out_hat, out)?;
            pack_sc1_checked(&z.sc1, cfg.ell_in, out)?;
            pack_rqs_checked(&z.v_in, cfg.kappa_din, out)?;
            pack_rqs_checked(&z.v_out, cfg.kappa_dout, out)?;
            encode_schedule_compact(
                &z.folds,
                &z.terminal,
                &prof.hop2.schedule,
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
                folded,
                out,
            )
        }
        (ChainHop2Proof::Division(Hop2DivProof::Zk(z)), Some(hp)) => {
            let cfg = &hp.root_cfg;
            let lay = &hp.layout;
            pack_rqs_checked(&z.u_rem, hp.rem_params.kappa2, out)?;
            pack_rqs_checked(&z.u_alg, cfg.kappa_alg, out)?;
            pack_sc2_checked(&z.sc2_out, cfg.ell_w, out)?;
            pack_nu_checked(&z.nu_out_schnorr, crate::hop2::HOP_COEFF_PLANES, out)?;
            pack_sc2_checked(&z.sc2_rem, cfg.ell_w, out)?;
            pack_nu_checked(&z.nu_rem_schnorr, hp.l_rem, out)?;
            pack_sc1_checked(&z.sc1, cfg.ell_in, out)?;
            pack_rqs_checked(&z.v_in, cfg.kappa_din, out)?;
            pack_rqs_checked(&z.v_out, cfg.kappa_dout, out)?;
            pack_rqs_checked(&z.v_rem, cfg.kappa_drem, out)?;
            encode_schedule_compact(
                &z.folds,
                &z.terminal,
                &hp.schedule,
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
                folded,
                out,
            )
        }
        _ => None,
    }
}

fn decode_hop2_compact(
    dec: &mut crate::codec::Decoder<'_>,
    prof: &ChainProfiles,
    desc: &ChainHop2Desc,
    folded: bool,
) -> Option<ChainHop2Proof> {
    match (desc, prof.hop2_div.as_ref()) {
        (ChainHop2Desc::Selection(_), None) => {
            let cfg = &prof.hop2.root_cfg;
            let lay = &prof.hop2.layout;
            let u_alg = dec.read_rq_slice(cfg.kappa_alg)?;
            let s_out_hat = dec.read_fq4()?;
            let sc1 = decode_sc1_compact(dec, cfg.ell_in)?;
            let v_in = dec.read_rq_slice(cfg.kappa_din)?;
            let v_out = dec.read_rq_slice(cfg.kappa_dout)?;
            let (folds, terminal) = decode_schedule_compact(
                dec,
                &prof.hop2.schedule,
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
                folded,
            )?;
            Some(ChainHop2Proof::Selection(Hop2Proof::Zk(Box::new(Hop2ZkProof {
                u_alg,
                s_out_hat,
                sc1,
                v_in,
                v_out,
                folds,
                terminal,
            }))))
        }
        (ChainHop2Desc::Division(_), Some(hp)) => {
            let cfg = &hp.root_cfg;
            let lay = &hp.layout;
            let u_rem = dec.read_rq_slice(hp.rem_params.kappa2)?;
            let u_alg = dec.read_rq_slice(cfg.kappa_alg)?;
            let sc2_out = decode_sc2_compact(dec, cfg.ell_w)?;
            let nu_out_schnorr = decode_nu_compact(dec, crate::hop2::HOP_COEFF_PLANES)?;
            let sc2_rem = decode_sc2_compact(dec, cfg.ell_w)?;
            let nu_rem_schnorr = decode_nu_compact(dec, hp.l_rem)?;
            let sc1 = decode_sc1_compact(dec, cfg.ell_in)?;
            let v_in = dec.read_rq_slice(cfg.kappa_din)?;
            let v_out = dec.read_rq_slice(cfg.kappa_dout)?;
            let v_rem = dec.read_rq_slice(cfg.kappa_drem)?;
            let (folds, terminal) = decode_schedule_compact(
                dec,
                &hp.schedule,
                lay.num_vars,
                cfg.beta_0,
                lay.ell_norm_0,
                folded,
            )?;
            Some(ChainHop2Proof::Division(Hop2DivProof::Zk(Box::new(Hop2DivZkProof {
                u_rem,
                u_alg,
                sc2_out,
                nu_out_schnorr,
                sc2_rem,
                nu_rem_schnorr,
                sc1,
                v_in,
                v_out,
                v_rem,
                folds,
                terminal,
            }))))
        }
        _ => None,
    }
}

fn encode_hop3_compact(
    p: &ChainHop3Proof,
    prof: &ChainProfiles,
    tail: Option<&StarTailProfile>,
    out: &mut Vec<u8>,
) -> Option<()> {
    match (p, prof.hop3_div.as_ref()) {
        (ChainHop3Proof::Selection(Hop3SelProof::Zk(z)), None) => {
            let cfg = &prof.hop3.root_cfg;
            let lay = &prof.hop3.layout;
            pack_rqs_checked(&z.u_alg, cfg.kappa_alg, out)?;
            pack_sc1_checked(&z.sc1, cfg.ell_in, out)?;
            pack_rqs_checked(&z.v_in, cfg.kappa_din, out)?;
            match tail {
                Some(t) => encode_tail_schedule_compact(&z.folds, &z.terminal, t, out),
                None => encode_schedule_compact(
                    &z.folds,
                    &z.terminal,
                    &prof.hop3.schedule,
                    lay.num_vars,
                    cfg.beta_0,
                    lay.ell_norm_0,
                    false,
                    out,
                ),
            }
        }
        (ChainHop3Proof::Division(Hop3DivProof::Zk(z)), Some(hp)) => {
            let cfg = &hp.root_cfg;
            let lay = &hp.layout;
            pack_rqs_checked(&z.u_rem, hp.rem_params.kappa2, out)?;
            pack_rqs_checked(&z.u_alg, cfg.kappa_alg, out)?;
            pack_sc2_checked(&z.sc2_rem, cfg.ell_w, out)?;
            pack_nu_checked(&z.nu_rem_schnorr, hp.l_rem, out)?;
            pack_sc1_checked(&z.sc1, cfg.ell_in, out)?;
            pack_rqs_checked(&z.v_in, cfg.kappa_din, out)?;
            pack_rqs_checked(&z.v_rem, cfg.kappa_drem, out)?;
            match tail {
                Some(t) => encode_tail_schedule_compact(&z.folds, &z.terminal, t, out),
                None => encode_schedule_compact(
                    &z.folds,
                    &z.terminal,
                    &hp.schedule,
                    lay.num_vars,
                    cfg.beta_0,
                    lay.ell_norm_0,
                    false,
                    out,
                ),
            }
        }
        _ => None,
    }
}

fn decode_hop3_compact(
    dec: &mut crate::codec::Decoder<'_>,
    prof: &ChainProfiles,
    desc: &ChainHop3Desc,
    tail: Option<&StarTailProfile>,
) -> Option<ChainHop3Proof> {
    match (desc, prof.hop3_div.as_ref()) {
        (ChainHop3Desc::Selection(_), None) => {
            let cfg = &prof.hop3.root_cfg;
            let lay = &prof.hop3.layout;
            let u_alg = dec.read_rq_slice(cfg.kappa_alg)?;
            let sc1 = decode_sc1_compact(dec, cfg.ell_in)?;
            let v_in = dec.read_rq_slice(cfg.kappa_din)?;
            let (folds, terminal) = match tail {
                Some(t) => decode_tail_schedule_compact(dec, t)?,
                None => decode_schedule_compact(
                    dec,
                    &prof.hop3.schedule,
                    lay.num_vars,
                    cfg.beta_0,
                    lay.ell_norm_0,
                    false,
                )?,
            };
            Some(ChainHop3Proof::Selection(Hop3SelProof::Zk(Box::new(Hop3SelZkProof {
                u_alg,
                sc1,
                v_in,
                folds,
                terminal,
            }))))
        }
        (ChainHop3Desc::Division(_), Some(hp)) => {
            let cfg = &hp.root_cfg;
            let lay = &hp.layout;
            let u_rem = dec.read_rq_slice(hp.rem_params.kappa2)?;
            let u_alg = dec.read_rq_slice(cfg.kappa_alg)?;
            let sc2_rem = decode_sc2_compact(dec, cfg.ell_w)?;
            let nu_rem_schnorr = decode_nu_compact(dec, hp.l_rem)?;
            let sc1 = decode_sc1_compact(dec, cfg.ell_in)?;
            let v_in = dec.read_rq_slice(cfg.kappa_din)?;
            let v_rem = dec.read_rq_slice(cfg.kappa_drem)?;
            let (folds, terminal) = match tail {
                Some(t) => decode_tail_schedule_compact(dec, t)?,
                None => decode_schedule_compact(
                    dec,
                    &hp.schedule,
                    lay.num_vars,
                    cfg.beta_0,
                    lay.ell_norm_0,
                    false,
                )?,
            };
            Some(ChainHop3Proof::Division(Hop3DivProof::Zk(Box::new(Hop3DivZkProof {
                u_rem,
                u_alg,
                sc2_rem,
                nu_rem_schnorr,
                sc1,
                v_in,
                v_rem,
                folds,
                terminal,
            }))))
        }
        _ => None,
    }
}

impl ChainBundle {
    /// Mode implied by the terminal shapes of this bundle (`Star` when Hop 1 and Hop 2 carry
    /// folded headers and Hop 3 is public; `CommitAndProve` when all three carry public terminals).
    pub fn mode(&self) -> Option<ChainMode> {
        let h1_folded = self.hop1.body.zk.as_ref()?.terminal.folded.is_some();
        let h2_folded = match &self.hop2 {
            ChainHop2Proof::Selection(Hop2Proof::Zk(z)) => z.terminal.folded.is_some(),
            ChainHop2Proof::Division(Hop2DivProof::Zk(z)) => z.terminal.folded.is_some(),
            _ => return None,
        };
        let h3_folded = match &self.hop3 {
            ChainHop3Proof::Selection(Hop3SelProof::Zk(z)) => z.terminal.folded.is_some(),
            ChainHop3Proof::Division(Hop3DivProof::Zk(z)) => z.terminal.folded.is_some(),
            _ => return None,
        };
        if h3_folded {
            return None;
        }
        match (h1_folded, h2_folded) {
            (true, true) => Some(ChainMode::Star),
            (false, false) => Some(ChainMode::CommitAndProve),
            _ => None,
        }
    }

    /// Canonical descriptor payload written by [`Self::to_bytes`] (`desc_codec` for all four
    /// descriptors, without its 4-byte length prefix).
    pub fn encoded_descriptors(&self) -> Vec<u8> {
        let mut descriptors = Vec::new();
        crate::desc_codec::encode_dev_desc(&self.descs.develop, &mut descriptors);
        crate::desc_codec::encode_dct_desc(&self.descs.dct, &mut descriptors);
        crate::desc_codec::encode_chain_hop2_desc(&self.descs.hop2, &mut descriptors);
        crate::desc_codec::encode_chain_hop3_desc(&self.descs.hop3, &mut descriptors);
        descriptors
    }

    /// Byte count of the non-proof framing included in [`Self::to_bytes`] and excluded from
    /// [`chain_size`]: 1-byte [`ChainMode`] tag, 4-byte length prefix plus canonical descriptors,
    /// and 4-byte length prefix plus the published JPEG payload.
    ///
    /// For any valid bundle encoded under matching profiles,
    /// `bundle.to_bytes().len() - bundle.non_proof_framing_bytes() == chain_size(..).total`.
    pub fn non_proof_framing_bytes(&self) -> usize {
        1 + 4 + self.encoded_descriptors().len() + 4 + self.jpeg.len()
    }

    /// Canonical compact encoding of the whole public bundle using already-derived `prof`.
    ///
    /// Layout:
    /// 1. `camera` record (`ChainSize::camera` bytes: `u64`-length-prefixed message, `vk`, `sig`).
    /// 2. Non-proof framing header: 1-byte [`ChainMode`] tag (`0 = Star`, `1 = CommitAndProve`),
    ///    followed by `u32` little-endian length and canonical `desc_codec` bytes for `descs`.
    /// 3. Compact proof payload (`hop1 || u_1 || hop2 || u_2 || hop3`) with zero internal length
    ///    prefixes and bit-packed signed vectors (`codec::pack_signed` under the exact profile
    ///    caps). Its length plus `camera` equals [`ChainSize::total`] byte-for-byte.
    /// 4. Non-proof JPEG payload: `u32` little-endian length followed by `self.jpeg`.
    pub fn to_bytes_with_profile(&self, prof: &ChainProfiles) -> Option<Vec<u8>> {
        if self.mode()? != prof.mode {
            return None;
        }
        let folded_up = prof.mode == ChainMode::Star;
        let tail = if prof.mode == ChainMode::Star {
            Some(prof.star_tail()?)
        } else {
            None
        };
        let u1_len = prof.hop1.dct.as_ref()?.out_commit.params.kappa2;
        let u2_len = prof.hop2_div.as_ref().map_or(prof.hop2.out_commit.params.kappa2, |p| p.out_commit.params.kappa2);
        let descriptors = self.encoded_descriptors();
        let desc_len = u32::try_from(descriptors.len()).ok()?;
        let jpeg_len = u32::try_from(self.jpeg.len()).ok()?;

        let mut w = ByteWriter::default();
        self.camera.encode(&mut w)?;
        w.out.push(prof.mode.wire_tag());
        w.out.extend_from_slice(&desc_len.to_le_bytes());
        w.out.extend_from_slice(&descriptors);

        encode_hop1_compact(&self.hop1, &prof.hop1, &self.descs.develop, folded_up, &mut w.out)?;
        pack_rqs_checked(&self.u_1, u1_len, &mut w.out)?;
        encode_hop2_compact(&self.hop2, prof, folded_up, &mut w.out)?;
        pack_rqs_checked(&self.u_2, u2_len, &mut w.out)?;
        encode_hop3_compact(&self.hop3, prof, tail.as_ref(), &mut w.out)?;

        w.out.extend_from_slice(&jpeg_len.to_le_bytes());
        w.out.extend_from_slice(&self.jpeg);
        Some(w.out)
    }

    /// Canonical compact encoding of the whole public bundle (camera record, mode tag,
    /// descriptors, bit-packed proofs and commitments, and published JPEG).
    ///
    /// The serialized proof part excludes only [`Self::non_proof_framing_bytes`] (1-byte mode tag,
    /// 4-byte length + descriptors, and 4-byte length + JPEG payload) and has exact byte length
    /// equal to [`ChainSize::total`].
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mode = self.mode()?;
        let (width, height) = (self.camera.message.width as usize, self.camera.message.height as usize);
        let prof = ChainProfiles::derive_with_mode(width, height, &self.descs, mode).ok()?;
        self.to_bytes_with_profile(&prof)
    }

    /// Decode a canonical bundle and check it against profiles derived from its descriptors.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (bundle, prof) = Self::decode(bytes)?;
        verify_chain(&prof, &bundle, 1).then_some(bundle)
    }

    /// Decode a canonical compact bundle and derive its chain profiles without verifying it (a
    /// verifier runs [`verify_chain`] on the result; [`Self::from_bytes`] does both). Rejects
    /// non-canonical field limbs, out-of-range packed signed values, non-zero trailing bits,
    /// non-certified challenges, unknown mode tags, and truncated or extended buffers.
    pub fn decode(bytes: &[u8]) -> Option<(Self, ChainProfiles)> {
        Self::decode_core(bytes, true).map(|(b, p, _)| (b, p))
    }

    /// [`Self::decode`] also returning the exact byte offset where the trailing `[jpeg_len][jpeg]`
    /// payload begins (the proof-prefix length).
    pub fn decode_with_prefix_len(bytes: &[u8]) -> Option<(Self, ChainProfiles, usize)> {
        Self::decode_core(bytes, true)
    }

    /// Decode the proof prefix of a canonical bundle (`bytes[..proof_prefix_len]`, omitting the
    /// trailing `[jpeg_len][jpeg]` payload) for upstream workers that verify only Hops 1 and 2.
    /// Rejects unless the slice ends at the exact boundary right after `hop3`.
    pub fn decode_without_jpeg(bytes: &[u8]) -> Option<(Self, ChainProfiles)> {
        Self::decode_core(bytes, false).map(|(b, p, _)| (b, p))
    }

    fn decode_core(bytes: &[u8], with_jpeg: bool) -> Option<(Self, ChainProfiles, usize)> {
        let mut r = ByteReader::new(bytes);
        let camera_message = r.bytes()?;
        let vk = mldsa::PublicKey::try_from_slice(r.bytes()?)?;
        let sig = mldsa::Signature::try_from_slice(r.bytes()?)?;
        let message = BayerSignedMsg::from_bytes(camera_message).ok()?;
        let (width, height) = (message.width as usize, message.height as usize);
        let camera = CameraRecord { message, vk, sig };
        let mode = ChainMode::from_wire_tag(r.d.read_u8()?)?;
        let desc_len = r.d.read_u32()? as usize;
        let mut d = crate::codec::Decoder::new(r.d.read_u8_slice(desc_len)?);
        let descs = ChainDescs {
            develop: crate::desc_codec::decode_dev_desc(&mut d)?,
            dct: crate::desc_codec::decode_dct_desc(&mut d)?,
            hop2: crate::desc_codec::decode_chain_hop2_desc(&mut d)?,
            hop3: crate::desc_codec::decode_chain_hop3_desc(&mut d)?,
        };
        if !d.finish() || !camera.verify()
            || camera.message.meta.cfa as u8 != descs.develop.cfa as u8
            || camera.message.meta.bits != descs.develop.bits
            || camera.message.meta.black != descs.develop.black
            || camera.message.meta.white != descs.develop.white
        { return None; }
        // The camera layout and crop calculations use these values during profile derivation.
        if width < 4 || height < 4 || !width.is_multiple_of(2) || !height.is_multiple_of(2)
            || width.checked_mul(height).and_then(|n| n.checked_mul(2)).and_then(|n| n.checked_add(D - 1)).is_none()
        { return None; }
        let entries = width.checked_mul(height)?.checked_mul(2)?;
        let (m, rows) = crate::profile_builder::camera_layout_for_input(entries)?;
        D.checked_mul(m)?.checked_mul(rows)?;
        if let Some(crop) = descs.develop.crop {
            if crop.x.checked_add(crop.width).is_none_or(|end| end > width)
                || crop.y.checked_add(crop.height).is_none_or(|end| end > height)
            { return None; }
        }
        let prof = ChainProfiles::derive_with_mode(width, height, &descs, mode).ok()?;
        let folded_up = mode == ChainMode::Star;
        let tail = if mode == ChainMode::Star {
            Some(prof.star_tail()?)
        } else {
            None
        };
        let u1_len = prof.hop1.dct.as_ref()?.out_commit.params.kappa2;
        let u2_len = prof.hop2_div.as_ref().map_or(prof.hop2.out_commit.params.kappa2, |p| p.out_commit.params.kappa2);
        let hop1 = decode_hop1_compact(&mut r.d, &prof.hop1, &descs.develop, folded_up)?;
        let u_1 = r.d.read_rq_slice(u1_len)?;
        let hop2 = decode_hop2_compact(&mut r.d, &prof, &descs.hop2, folded_up)?;
        let u_2 = r.d.read_rq_slice(u2_len)?;
        let hop3 = decode_hop3_compact(&mut r.d, &prof, &descs.hop3, tail.as_ref())?;
        let proof_prefix_len = bytes.len() - r.d.remaining();
        let jpeg = if with_jpeg {
            let jpeg_len = r.d.read_u32()? as usize;
            r.d.read_u8_slice(jpeg_len)?.to_vec()
        } else {
            Vec::new()
        };
        if !r.finish() { return None; }
        let bundle = Self { camera, descs, hop1, u_1, hop2, u_2, hop3, jpeg };
        Some((bundle, prof, proof_prefix_len))
    }

    fn digests(&self) -> Option<[[u8; 64]; 2]> {
        Some([header_digest(&encode_develop(&self.hop1)?), header_digest(&encode_chain_hop2(&self.hop2)?)])
    }
}

/// Bindings of the three proofs (Hop 1, Hop 2, Hop 3) given the header digests.
fn chain_bindings(
    mode: ChainMode,
    camera: &CameraRecord,
    descs: &ChainDescs,
    u_1: &[Rq],
    u_2: &[Rq],
    dig: &[[u8; 64]],
) -> [[u8; 64]; 3] {
    let mut d_h1 = Vec::new();
    let mut d_h2 = Vec::new();
    let mut d_h3 = Vec::new();
    crate::desc_codec::encode_dev_desc(&descs.develop, &mut d_h1);
    crate::desc_codec::encode_dct_desc(&descs.dct, &mut d_h1);
    crate::desc_codec::encode_chain_hop2_desc(&descs.hop2, &mut d_h2);
    crate::desc_codec::encode_chain_hop3_desc(&descs.hop3, &mut d_h3);
    let b1 = hop_binding_with_mode(mode, 1, 0, camera, &[], &d_h1, &rq_bytes(u_1));
    let b2 = hop_binding_with_mode(mode, 2, 0, camera, &[up(&camera.message.u0, &d_h1, dig[0])], &d_h2, &rq_bytes(u_2));
    let ups3 = [up(&camera.message.u0, &d_h1, dig[0]), up(u_1, &d_h2, dig[1])];
    let b3 = hop_binding_with_mode(mode, 3, 0, camera, &ups3, &d_h3, &[]);
    [b1, b2, b3]
}

fn up<'a>(u: &'a [Rq], d: &[u8], g: [u8; 64]) -> Upstream<'a> {
    Upstream { u, desc: d.to_vec(), digest: g }
}

fn split_terminal(t: &mut ZkTerminalProof) -> Option<ZkMaskedTerminalWitness> {
    let (hdr, w) = t.clone().split_folded()?;
    *t = hdr;
    Some(w)
}

fn join(t: &ZkTerminalProof, w: &ZkMaskedTerminalWitness) -> ZkTerminalProof {
    ZkTerminalProof::join_folded(t, w)
}

/// Public upstream part of a bundle (headers and commitments), Hop 2 optional.
struct UpstreamView<'a> {
    camera: &'a CameraRecord,
    descs: &'a ChainDescs,
    hop1: &'a DevelopProof,
    u_1: &'a [Rq],
    hop2: Option<(&'a ChainHop2Proof, &'a [Rq])>,
}

/// Replay the upstream proofs (headers only, or with the hand-off witnesses joined in) and
/// return their folded-terminal statements in chain order.
fn upstream_statements(
    prof: &ChainProfiles,
    v: &UpstreamView<'_>,
    binds: &[[u8; 64]; 3],
    handoff: Option<&[ZkMaskedTerminalWitness]>,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> Option<Vec<ZkFoldedTerminalStatement>> {
    // Proofs are copied only to join the hand-off witnesses into their terminals.
    let mut h1 = Cow::Borrowed(v.hop1);
    let mut h2 = v.hop2.map(|(p, _)| Cow::Borrowed(p));
    let n_up = 1 + usize::from(h2.is_some());
    if let Some(ws) = handoff {
        if ws.len() != n_up {
            return None;
        }
        let z = h1.to_mut().body.zk.as_mut()?;
        z.terminal = join(&z.terminal, &ws[0]);
        if let Some(p) = h2.as_mut() {
            let terminal = p.to_mut().terminal_mut()?;
            *terminal = join(terminal, &ws[1]);
        }
    }
    let (ok, sts) = capture_folded_terminal_statements(|| {
        let timed = |name: &'static str, f: &dyn Fn() -> bool| {
            let _scope = vtime::scope(name);
            let _sp = vtime::span("total");
            f()
        };
        timed("hop1", &|| {
            verify_hop1(
                &prof.hop1, &binds[0], &v.camera.message.u0, &v.descs.develop, &v.descs.dct, v.u_1, &h1, threads, cache,
            )
            .0
        }) && match (&h2, v.hop2) {
                (Some(p), Some((_, u_2))) => timed("hop2", &|| {
                    match (&v.descs.hop2, p.as_ref(), prof.hop2_div.as_ref()) {
                        (ChainHop2Desc::Selection(d), ChainHop2Proof::Selection(p), None) => verify_hop2_with_cache(&prof.hop2, &binds[1], v.u_1, u_2, d, p, threads, cache).0,
                        (ChainHop2Desc::Division(d), ChainHop2Proof::Division(p), Some(profile)) => crate::hop2_div::verify_hop2_div(profile, &binds[1], v.u_1, u_2, d, p, threads),
                        _ => false,
                    }
                }),
                _ => true,
            }
    });
    (ok && sts.len() == n_up).then_some(sts)
}

/// Outcome of a detailed verification: upstream statements, the tail (in [`ChainMode::Star`]),
/// and phase times.
pub struct ChainVerifyReport {
    pub statements: Vec<ZkFoldedTerminalStatement>,
    pub tail: Option<StarTailProfile>,
    /// Camera signature, digests and replay of the upstream proofs.
    pub upstream_s: f64,
    /// Tail derivation (in `Star` mode) and Hop 3 verification.
    pub hop3_s: f64,
}

/// Final public verifier of a three-hop bundle.
pub fn verify_chain(prof: &ChainProfiles, b: &ChainBundle, threads: usize) -> bool {
    verify_chain_detailed(prof, b, threads).is_some()
}

/// Reusable verifier key of a chain: the public PRG matrices read by the fold verifiers of all
/// four proofs, expanded once into number-theoretic form up to a memory budget. A matrix read by
/// two hops (a hop commitment is the output of one proof and the input of the next) is stored
/// once. Verification with the key reads the same entries it would otherwise expand.
#[derive(Clone, Default)]
pub struct ChainVerifierKey {
    pub cache: PrgMatrixCache,
    /// Every public matrix the verifier reads (merged by seed).
    pub specs: Vec<PrgMatrixSpec>,
    /// Bytes of expanded entries held.
    pub bytes: usize,
}

impl ChainVerifierKey {
    /// Build the key for the profiles of `b` within `budget_bytes`, smallest matrices first (so
    /// a small budget covers the fold levels above the root). The matrices are fixed by the
    /// profiles; one verification of `b` enumerates them. Returns `None` if `b` does not verify.
    pub fn build(prof: &ChainProfiles, b: &ChainBundle, budget_bytes: usize, threads: usize) -> Option<Self> {
        crate::rel::start_recording_matrix_specs();
        let ok = verify_chain_detailed_with_key(prof, b, threads, None).is_some();
        let mut specs = crate::rel::take_recorded_matrix_specs();
        if !ok {
            return None;
        }
        specs.sort_by_key(|s| s.rows * s.cols);
        let mut cache = PrgMatrixCache::default();
        let mut bytes = 0;
        for s in &specs {
            bytes += cache.add_matrix(s, budget_bytes - bytes, threads);
        }
        Some(Self { cache, specs, bytes })
    }

    /// Bytes of all public matrices in number-theoretic form (the budget of a full key).
    pub fn full_bytes(&self) -> usize {
        self.specs.iter().map(|s| s.rows * s.cols * std::mem::size_of::<crate::mac16::RqNtt>()).sum()
    }
}

/// [`verify_chain`] returning the recovered statements, the tail and phase times on success.
pub fn verify_chain_detailed(prof: &ChainProfiles, b: &ChainBundle, threads: usize) -> Option<ChainVerifyReport> {
    verify_chain_detailed_with_key(prof, b, threads, None)
}

/// [`verify_chain_detailed`] reading public matrices from `key` where it holds them.
pub fn verify_chain_detailed_with_key(
    prof: &ChainProfiles,
    b: &ChainBundle,
    threads: usize,
    key: Option<&ChainVerifierKey>,
) -> Option<ChainVerifyReport> {
    #[cfg(target_arch = "wasm32")]
    let threads = { let _ = threads; 1 };
    let cache = key.map(|k| &k.cache);
    let t0 = crate::clock::Instant::now();
    let binds = chain_prelude(prof, b)?;
    if prof.mode == ChainMode::CommitAndProve && b.mode()? != ChainMode::CommitAndProve {
        return None;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 {
        return std::thread::scope(|sc| {
            // Overlap the serial Hop 3 JPEG entropy decode and statement digest on one background
            // thread while Hops 1-2 verify; single-thread verification keeps the sequential order.
            let jpeg_handle =
                sc.spawn(|| crate::hop3_proof::decode_canonical_baseline_jpeg(&b.jpeg));
            match prof.mode {
                ChainMode::Star => {
                    let mut statements = Vec::with_capacity(2);
                    for hop in 1..CHAIN_HOPS {
                        statements
                            .push(upstream_hop_statement(prof, b, &binds, hop, threads, cache)?);
                    }
                    let upstream_s = t0.elapsed().as_secs_f64();
                    let t1 = crate::clock::Instant::now();
                    let predecoded = {
                        let _scope = vtime::scope("hop3");
                        let _sp = vtime::span("jpeg_decode");
                        jpeg_handle.join().expect("JPEG decoder panicked")
                    };
                    let tail = final_hop_with_jpeg(
                        prof,
                        b,
                        &binds,
                        &statements,
                        threads,
                        cache,
                        Some(&predecoded),
                    )?;
                    let hop3_s = t1.elapsed().as_secs_f64();
                    Some(ChainVerifyReport { statements, tail: Some(tail), upstream_s, hop3_s })
                }
                ChainMode::CommitAndProve => {
                    for hop in 1..CHAIN_HOPS {
                        if !verify_upstream_hop_public(prof, b, &binds, hop, threads, cache) {
                            return None;
                        }
                    }
                    let upstream_s = t0.elapsed().as_secs_f64();
                    let t1 = crate::clock::Instant::now();
                    let predecoded = {
                        let _scope = vtime::scope("hop3");
                        let _sp = vtime::span("jpeg_decode");
                        jpeg_handle.join().expect("JPEG decoder panicked")
                    };
                    if !verify_hop3_public_with_jpeg(
                        prof,
                        b,
                        &binds,
                        threads,
                        cache,
                        Some(&predecoded),
                    ) {
                        return None;
                    }
                    let hop3_s = t1.elapsed().as_secs_f64();
                    Some(ChainVerifyReport {
                        statements: Vec::new(),
                        tail: None,
                        upstream_s,
                        hop3_s,
                    })
                }
            }
        });
    }
    match prof.mode {
        ChainMode::Star => {
            let mut statements = Vec::with_capacity(2);
            for hop in 1..CHAIN_HOPS {
                statements.push(upstream_hop_statement(prof, b, &binds, hop, threads, cache)?);
            }
            let upstream_s = t0.elapsed().as_secs_f64();
            let t1 = crate::clock::Instant::now();
            let tail = final_hop(prof, b, &binds, &statements, threads, cache)?;
            let hop3_s = t1.elapsed().as_secs_f64();
            Some(ChainVerifyReport { statements, tail: Some(tail), upstream_s, hop3_s })
        }
        ChainMode::CommitAndProve => {
            for hop in 1..CHAIN_HOPS {
                if !verify_upstream_hop_public(prof, b, &binds, hop, threads, cache) {
                    return None;
                }
            }
            let upstream_s = t0.elapsed().as_secs_f64();
            let t1 = crate::clock::Instant::now();
            if !verify_hop3_public(prof, b, &binds, threads, cache) {
                return None;
            }
            let hop3_s = t1.elapsed().as_secs_f64();
            Some(ChainVerifyReport { statements: Vec::new(), tail: None, upstream_s, hop3_s })
        }
    }
}

/// Authenticate capture metadata, verify quantization-table consistency, and derive the three
/// hop statement bindings once for reuse across parallel verification jobs.
pub fn chain_prelude_bindings(prof: &ChainProfiles, b: &ChainBundle) -> Option<[[u8; 64]; 3]> {
    chain_prelude(prof, b)
}

/// Checks every part of a chain verification starts with: the camera signature and capture
/// metadata, the quantization tables, and the three statement bindings.
fn chain_prelude(prof: &ChainProfiles, b: &ChainBundle) -> Option<[[u8; 64]; 3]> {
    let _scope = vtime::scope("chain");
    let sp = vtime::span("camera");
    authenticate_capture(&b.camera.message, &b.camera.vk, &b.camera.sig, &b.descs.develop, &prof.camera)?;
    if !chain_tables_match(&b.descs) {
        return None;
    }
    sp.stop();
    let _sp = vtime::span("digests");
    let dig = b.digests()?;
    Some(chain_bindings(prof.mode, &b.camera, &b.descs, &b.u_1, &b.u_2, &dig))
}

/// Verify upstream hop `hop` (1 or 2) in [`ChainMode::CommitAndProve`] directly with its public
/// terminal.
fn verify_upstream_hop_public(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    hop: u32,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    match hop {
        1 => {
            let _scope = vtime::scope("hop1");
            let _sp = vtime::span("total");
            verify_hop1(&prof.hop1, &binds[0], &b.camera.message.u0, &b.descs.develop, &b.descs.dct, &b.u_1, &b.hop1, threads, cache).0
        }
        2 => {
            let _scope = vtime::scope("hop2");
            let _sp = vtime::span("total");
            match (&b.descs.hop2, &b.hop2, prof.hop2_div.as_ref()) {
                (ChainHop2Desc::Selection(d), ChainHop2Proof::Selection(p), None) => {
                    verify_hop2_with_cache(&prof.hop2, &binds[1], &b.u_1, &b.u_2, d, p, threads, cache).0
                }
                (ChainHop2Desc::Division(d), ChainHop2Proof::Division(p), Some(profile)) => {
                    crate::hop2_div::verify_hop2_div(profile, &binds[1], &b.u_1, &b.u_2, d, p, threads)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Verify Hop 3 in [`ChainMode::CommitAndProve`] using its standalone schedule and no merge hook.
fn verify_hop3_public(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> bool {
    verify_hop3_public_with_jpeg(prof, b, binds, threads, cache, None)
}

fn verify_hop3_public_with_jpeg(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    threads: usize,
    cache: Option<&PrgMatrixCache>,
    predecoded: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
) -> bool {
    let _scope = vtime::scope("hop3");
    let _sp = vtime::span("total");
    match (&b.descs.hop3, &b.hop3, prof.hop3_div.as_ref()) {
        (ChainHop3Desc::Selection(d), ChainHop3Proof::Selection(p), None) => {
            verify_hop3_sel_with_decoded_and_cache(
                &prof.hop3, &binds[2], &b.u_2, d, &b.jpeg, p, threads, None, cache, predecoded,
            )
        }
        (ChainHop3Desc::Division(d), ChainHop3Proof::Division(p), Some(profile)) => {
            crate::hop3_proof::verify_hop3_div_with_decoded_and_cache(
                profile, &binds[2], &b.u_2, d, &b.jpeg, p, threads, None, cache, predecoded,
            )
        }
        _ => false,
    }
}

/// Verify upstream hop `hop` (1 or 2) of `b` and return its folded-terminal statement.
fn upstream_hop_statement(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    hop: u32,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> Option<ZkFoldedTerminalStatement> {
    let (ok, mut sts) = capture_folded_terminal_statements(|| match hop {
        1 => {
            let _scope = vtime::scope("hop1");
            let _sp = vtime::span("total");
            verify_hop1(&prof.hop1, &binds[0], &b.camera.message.u0, &b.descs.develop, &b.descs.dct, &b.u_1, &b.hop1, threads, cache).0
        }
        2 => {
            let _scope = vtime::scope("hop2");
            let _sp = vtime::span("total");
            match (&b.descs.hop2, &b.hop2, prof.hop2_div.as_ref()) {
                (ChainHop2Desc::Selection(d), ChainHop2Proof::Selection(p), None) => {
                    verify_hop2_with_cache(&prof.hop2, &binds[1], &b.u_1, &b.u_2, d, p, threads, cache).0
                }
                (ChainHop2Desc::Division(d), ChainHop2Proof::Division(p), Some(profile)) => {
                    crate::hop2_div::verify_hop2_div(profile, &binds[1], &b.u_1, &b.u_2, d, p, threads)
                }
                _ => false,
            }
        }
        _ => false,
    });
    (ok && sts.len() == 1).then(|| sts.pop()).flatten()
}

/// Derive the tail from the upstream statements (chain order) and verify Hop 3 with the merged
/// tail; returns the tail on acceptance.
fn final_hop(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    statements: &[ZkFoldedTerminalStatement],
    threads: usize,
    cache: Option<&PrgMatrixCache>,
) -> Option<StarTailProfile> {
    final_hop_with_jpeg(prof, b, binds, statements, threads, cache, None)
}

fn final_hop_with_jpeg(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    statements: &[ZkFoldedTerminalStatement],
    threads: usize,
    cache: Option<&PrgMatrixCache>,
    predecoded: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
) -> Option<StarTailProfile> {
    if statements.len() + 1 != CHAIN_HOPS as usize {
        return None;
    }
    let scope = vtime::scope("chain");
    let sp = vtime::span("tail_for");
    let (tail, star) = prof.tail_for(statements).ok()?;
    sp.stop();
    drop(scope);
    let mv = TailMergeVerifier { shape: &tail.shape, statements };
    let ok = mv.with_hook(|hook| {
        verify_hop3_part_with_jpeg(prof, b, binds, &tail, &star, hook, threads, cache, predecoded)
    });
    ok.then_some(tail)
}

/// Hop 3 with the tail `tail` (schedule of `star`), merge hook `hook`, and optional pre-decoded
/// canonical JPEG.
#[allow(clippy::too_many_arguments)]
fn verify_hop3_part_with_jpeg(
    prof: &ChainProfiles,
    b: &ChainBundle,
    binds: &[[u8; 64]; 3],
    tail: &StarTailProfile,
    star: &Hop3SelProfile,
    hook: &crate::fold::ZkVerifierMerge<'_>,
    threads: usize,
    cache: Option<&PrgMatrixCache>,
    predecoded: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
) -> bool {
    let _scope = vtime::scope("hop3");
    let _sp = vtime::span("total");
    match (&b.descs.hop3, &b.hop3, prof.hop3_div.as_ref()) {
        (ChainHop3Desc::Selection(d), ChainHop3Proof::Selection(p), None) => {
            verify_hop3_sel_with_decoded_and_cache(
                star, &binds[2], &b.u_2, d, &b.jpeg, p, threads, Some(hook), cache, predecoded,
            )
        }
        (ChainHop3Desc::Division(d), ChainHop3Proof::Division(p), Some(profile)) => {
            let mut star_div = profile.clone();
            star_div.schedule = tail.schedule.clone();
            crate::hop3_proof::verify_hop3_div_with_decoded_and_cache(
                &star_div, &binds[2], &b.u_2, d, &b.jpeg, p, threads, Some(hook), cache, predecoded,
            )
        }
        _ => false,
    }
}

/// Fold proofs and terminal of the Hop 3 proof of `b`.
fn hop3_folds(b: &ChainBundle) -> Option<(&[ZkLevelProof], &ZkTerminalProof)> {
    match &b.hop3 {
        ChainHop3Proof::Selection(Hop3SelProof::Zk(z)) => Some((&z.folds, &z.terminal)),
        ChainHop3Proof::Division(Hop3DivProof::Zk(z)) => Some((&z.folds, &z.terminal)),
        _ => None,
    }
}

/// Encode a ring vector (a partial or summed Level-0 `phi_c`).
pub fn encode_rqs(v: &[Rq]) -> Vec<u8> {
    let mut w = ByteWriter::default();
    w.rqs(v);
    w.out
}

/// Sum the length-prefixed ring vectors (all of one length) concatenated in `bytes`.
pub fn sum_encoded_rqs(bytes: &[u8]) -> Option<Vec<Rq>> {
    let mut r = ByteReader::new(bytes);
    let mut acc: Option<Vec<Rq>> = None;
    while r.d.remaining() > 0 {
        let v = r.rqs()?;
        match acc.as_mut() {
            None => acc = Some(v),
            Some(a) if a.len() == v.len() => a.iter_mut().zip(&v).for_each(|(x, y)| *x = x.add(y)),
            Some(_) => return None,
        }
    }
    acc
}

/// Hop 3 up to the tail merge, kept for [`ChainJobs::final_finish`].
pub struct FinalPending {
    plans: Vec<LimbPlan>,
    ranks: Vec<(usize, usize)>,
    state: Box<crate::fold::FoldVerifierState>,
}

impl FinalPending {
    /// Whether the encoded upstream statements have the terminal shapes this state assumed (so
    /// that [`ChainJobs::final_finish`] continues it instead of starting over).
    pub fn assumes(&self, statements: &[Vec<u8>]) -> bool {
        let Some(sts) = statements.iter().map(|s| decode_statement(s)).collect::<Option<Vec<_>>>() else { return false };
        let plans: Option<Vec<LimbPlan>> = sts.iter().map(|s| LimbPlan::from_terminal(&s.layout, &s.bounds)).collect();
        let ranks: Vec<(usize, usize)> = sts.iter().map(|s| (s.params.kappa_term, s.params.kappa_mu)).collect();
        plans.as_ref() == Some(&self.plans) && ranks == self.ranks
    }
}

/// Jobs of a parallel chain verification over one decoded bundle (see [`ChainPart`]): windows
/// of the Level-0 aggregation of each hop, the two upstream hops, and the final hop split at the
/// tail merge so that its first levels run before the upstream statements exist. A job that
/// returns `None` rejects (a window job only on malformed input). The chain is accepted exactly
/// when both upstream jobs and the final finish accept, which is the decision of
/// [`verify_chain`].
pub struct ChainJobs<'a> {
    pub prof: &'a ChainProfiles,
    pub bundle: &'a ChainBundle,
}

impl ChainJobs<'_> {
    /// Partial Level-0 `phi_c` of hop `hop` (1, 2 or 3): window `part` of `parts`.
    pub fn window(&self, hop: u32, part: usize, parts: usize, threads: usize) -> Option<Vec<Rq>> {
        let binds = chain_prelude(self.prof, self.bundle)?;
        self.window_with_binds(&binds, None, hop, part, parts, threads)
    }

    /// [`Self::window`] reusing precomputed [`chain_prelude_bindings`] and optional pre-decoded
    /// public JPEG (for Hop 3 windows).
    pub fn window_with_binds(
        &self,
        binds: &[[u8; 64]; 3],
        predecoded_jpeg: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
        hop: u32,
        part: usize,
        parts: usize,
        threads: usize,
    ) -> Option<Vec<Rq>> {
        let (prof, b) = (self.prof, self.bundle);
        if prof.mode != ChainMode::Star {
            return None;
        }
        match hop {
            1 | 2 => crate::fold::level0_window(part, parts, || {
                upstream_hop_statement(prof, b, binds, hop, threads, None)
            }),
            3 => {
                let (plans, ranks) = prof.upstream_terminal_shapes()?;
                let (tail, star) = prof.tail_for_shapes(plans, ranks).ok()?;
                let stop =
                    |_: &crate::rel::LinearRelation, _: &mut crate::sumcheck_ext::Transcript| None;
                let hook = crate::fold::ZkVerifierMerge {
                    after_level: crate::star_tail::STAR_MERGE_AFTER_LEVEL,
                    apply: &stop,
                };
                crate::fold::level0_window(part, parts, || {
                    verify_hop3_part_with_jpeg(
                        prof,
                        b,
                        binds,
                        &tail,
                        &star,
                        &hook,
                        threads,
                        None,
                        predecoded_jpeg,
                    )
                })
            }
            _ => None,
        }
    }

    /// Upstream hop `hop` (1 or 2), its Level-0 `phi_c` given by the summed windows when
    /// `phi_c` is `Some`; returns the encoded folded-terminal statement.
    pub fn upstream(&self, hop: u32, phi_c: Option<Vec<Rq>>, threads: usize) -> Option<Vec<u8>> {
        let binds = chain_prelude(self.prof, self.bundle)?;
        self.upstream_with_binds(&binds, hop, phi_c, threads)
    }

    /// [`Self::upstream`] reusing precomputed [`chain_prelude_bindings`].
    pub fn upstream_with_binds(
        &self,
        binds: &[[u8; 64]; 3],
        hop: u32,
        phi_c: Option<Vec<Rq>>,
        threads: usize,
    ) -> Option<Vec<u8>> {
        let (prof, b) = (self.prof, self.bundle);
        if prof.mode != ChainMode::Star {
            return None;
        }
        if !(1..CHAIN_HOPS).contains(&hop) {
            return None;
        }
        let run = || upstream_hop_statement(prof, b, binds, hop, threads, None);
        let st = match phi_c {
            Some(pc) => crate::fold::with_level0_phi_c(pc, run),
            None => run(),
        }?;
        Some(encode_statement(&st))
    }

    /// Hop 3 up to the tail merge with the tail the profiles determine (its Level-0 `phi_c`
    /// given when `Some`). `None` rejects.
    pub fn final_begin(&self, phi_c: Option<Vec<Rq>>, threads: usize) -> Option<FinalPending> {
        let binds = chain_prelude(self.prof, self.bundle)?;
        self.final_begin_with_binds(&binds, None, phi_c, threads)
    }

    /// [`Self::final_begin`] reusing precomputed [`chain_prelude_bindings`] and optional
    /// pre-decoded public JPEG.
    pub fn final_begin_with_binds(
        &self,
        binds: &[[u8; 64]; 3],
        predecoded_jpeg: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
        phi_c: Option<Vec<Rq>>,
        threads: usize,
    ) -> Option<FinalPending> {
        let (prof, b) = (self.prof, self.bundle);
        if prof.mode != ChainMode::Star {
            return None;
        }
        let (plans, ranks) = prof.upstream_terminal_shapes()?;
        let (tail, star) = prof.tail_for_shapes(plans.clone(), ranks.clone()).ok()?;
        let stop = |_: &crate::rel::LinearRelation, _: &mut crate::sumcheck_ext::Transcript| None;
        let hook = crate::fold::ZkVerifierMerge {
            after_level: crate::star_tail::STAR_MERGE_AFTER_LEVEL,
            apply: &stop,
        };
        let run = || {
            crate::fold::suspend_fold_verifier(|| {
                verify_hop3_part_with_jpeg(
                    prof,
                    b,
                    binds,
                    &tail,
                    &star,
                    &hook,
                    threads,
                    None,
                    predecoded_jpeg,
                )
            })
        };
        let state = match phi_c {
            Some(pc) => crate::fold::with_level0_phi_c(pc, run),
            None => run(),
        }?;
        Some(FinalPending { plans, ranks, state })
    }

    /// Finish Hop 3 from `pending` with the encoded upstream statements (chain order). If the
    /// statements' terminal shapes differ from the ones [`Self::final_begin`] assumed, the
    /// final hop is verified again from the start.
    pub fn final_finish(&self, pending: FinalPending, statements: &[Vec<u8>], threads: usize) -> bool {
        let Some(binds) = chain_prelude(self.prof, self.bundle) else { return false };
        self.final_finish_with_binds(&binds, None, pending, statements, threads)
    }

    /// [`Self::final_finish`] reusing precomputed [`chain_prelude_bindings`] and optional
    /// pre-decoded public JPEG.
    pub fn final_finish_with_binds(
        &self,
        binds: &[[u8; 64]; 3],
        predecoded_jpeg: Option<&Result<DecodedPublicJpeg, Hop3Error>>,
        pending: FinalPending,
        statements: &[Vec<u8>],
        threads: usize,
    ) -> bool {
        let (prof, b) = (self.prof, self.bundle);
        if prof.mode != ChainMode::Star {
            return false;
        }
        let Some(sts) = statements.iter().map(|s| decode_statement(s)).collect::<Option<Vec<_>>>() else { return false };
        if sts.len() + 1 != CHAIN_HOPS as usize {
            return false;
        }
        let shapes: Option<Vec<LimbPlan>> = sts.iter().map(|s| LimbPlan::from_terminal(&s.layout, &s.bounds)).collect();
        let ranks: Vec<(usize, usize)> = sts.iter().map(|s| (s.params.kappa_term, s.params.kappa_mu)).collect();
        if shapes.as_ref() != Some(&pending.plans) || ranks != pending.ranks {
            vtime::add("final_restart", 1.0);
            return final_hop_with_jpeg(prof, b, binds, &sts, threads, None, predecoded_jpeg).is_some();
        }
        let Ok((tail, _)) = prof.tail_for(&sts) else { return false };
        let Some((folds, terminal)) = hop3_folds(b) else { return false };
        let mv = TailMergeVerifier { shape: &tail.shape, statements: &sts };
        mv.with_hook(|hook| {
            let _scope = vtime::scope("hop3");
            let _sp = vtime::span("finish");
            crate::fold::resume_fold_verifier(*pending.state, &tail.schedule, folds, terminal, None, threads, hook).is_some()
        })
    }
}

/// Parts of a chain verification that run independently given the bundle: the two upstream
/// hops (each yields its folded-terminal statement) and the final hop (which needs both
/// statements). The chain is accepted exactly when all three parts accept, which is the
/// decision of [`verify_chain`]; [`ChainPart::run`] repeats the shared prelude (camera
/// signature, tables, bindings) in every part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainPart {
    /// Hop 1 (development and uplink DCT) or Hop 2.
    Upstream(u32),
    /// Tail and Hop 3, given the encoded upstream statements.
    Final,
}

impl ChainPart {
    /// Run this part; an upstream part returns its encoded statement, the final part an empty
    /// vector, a rejection `None`.
    pub fn run(self, prof: &ChainProfiles, b: &ChainBundle, statements: &[Vec<u8>], threads: usize) -> Option<Vec<u8>> {
        if prof.mode != ChainMode::Star {
            return None;
        }
        #[cfg(target_arch = "wasm32")]
        let threads = { let _ = threads; 1 };
        let binds = chain_prelude(prof, b)?;
        match self {
            ChainPart::Upstream(hop) if (1..CHAIN_HOPS).contains(&hop) => {
                upstream_hop_statement(prof, b, &binds, hop, threads, None).map(|st| encode_statement(&st))
            }
            ChainPart::Final => {
                let sts: Vec<ZkFoldedTerminalStatement> =
                    statements.iter().map(|s| decode_statement(s)).collect::<Option<_>>()?;
                final_hop(prof, b, &binds, &sts, threads, None).map(|_| Vec::new())
            }
            _ => None,
        }
    }
}

/// Canonical encoding of a folded-terminal statement (the hand-over between the part that
/// verified an upstream hop and the final part). The layout and the caps are recomputed from the
/// parameters on decoding.
pub fn encode_statement(st: &ZkFoldedTerminalStatement) -> Vec<u8> {
    let mut w = ByteWriter::default();
    let p = &st.params;
    for v in [
        p.r_term as u64, p.kappa_term as u64, p.kappa_mu as u64, p.aux_digit_log_base as u64, p.aux_digits as u64,
        p.mu_digit_log_base as u64, p.mu_digits as u64, p.blind_bits_t as u64, p.blind_bits_mu as u64,
        p.jl_gamma_num, p.jl_gamma_den, p.jl_max_tries as u64, p.rej1_alpha, p.rej1_gamma_num, p.rej1_gamma_den,
        p.rej1_max_tries as u64,
    ] {
        w.u64(v);
    }
    for seed in [&p.seed_a_term_256, &p.seed_e_term_256, &p.seed_d_term_256, &p.seed_e_d_term_256] {
        w.out.extend_from_slice(seed);
    }
    match p.ctx {
        None => w.u64(0),
        Some(c) => {
            w.u64(1 + c.mode.tag());
            w.u64(c.hop_index as u64);
            w.u64(c.total_hops as u64);
        }
    }
    w.u64(st.beta_in);
    w.u64(st.layout.n_in as u64);
    st.t_term.iter().for_each(|t| w.rqs(t));
    w.rqs(&st.u_mu);
    st.h_all.iter().for_each(|r| w.rq(r));
    st.g1_tilde.iter().for_each(|r| w.rq(r));
    w.rqs(&st.first.w_t);
    w.rqs(&st.first.w_mu);
    w.rq(&st.first.v_mu);
    st.c.iter().for_each(|c| w.challenge(c));
    w.challenge(&st.d_term);
    st.phi.iter().for_each(|v| w.rqs(v));
    w.out
}

/// Inverse of [`encode_statement`].
pub fn decode_statement(bytes: &[u8]) -> Option<ZkFoldedTerminalStatement> {
    use crate::fold::{ZkFoldedFirstMessages, ZkTerminalMode, ZkTerminalParams};
    let mut r = ByteReader::new(bytes);
    let mut u = || -> Option<u64> { Some(u64::from_le_bytes(r.d.read_u8_slice(8)?.try_into().ok()?)) };
    let n: Vec<u64> = (0..16).map(|_| u()).collect::<Option<_>>()?;
    let us = |v: u64| usize::try_from(v).ok();
    let u32_ = |v: u64| u32::try_from(v).ok();
    let mut seeds = [[0u8; 32]; 4];
    for sd in &mut seeds {
        sd.copy_from_slice(r.d.read_u8_slice(32)?);
    }
    let mut u = || -> Option<u64> { Some(u64::from_le_bytes(r.d.read_u8_slice(8)?.try_into().ok()?)) };
    let ctx = match u()? {
        0 => None,
        t @ (1 | 2) => {
            let mode = if t == 1 + ZkTerminalMode::PublicTerminal.tag() { ZkTerminalMode::PublicTerminal } else { ZkTerminalMode::FoldedHeader };
            Some(ZkTerminalContext { mode, hop_index: u32_(u()?)?, total_hops: u32_(u()?)? })
        }
        _ => return None,
    };
    let beta_in = u()?;
    let n_in = us(u()?)?;
    let params = ZkTerminalParams {
        r_term: us(n[0])?,
        kappa_term: us(n[1])?,
        kappa_mu: us(n[2])?,
        aux_digit_log_base: u32_(n[3])?,
        aux_digits: us(n[4])?,
        mu_digit_log_base: u32_(n[5])?,
        mu_digits: us(n[6])?,
        blind_bits_t: u32_(n[7])?,
        blind_bits_mu: u32_(n[8])?,
        jl_gamma_num: n[9],
        jl_gamma_den: n[10],
        jl_max_tries: us(n[11])?,
        rej1_alpha: n[12],
        rej1_gamma_num: n[13],
        rej1_gamma_den: n[14],
        rej1_max_tries: us(n[15])?,
        seed_a_term_256: seeds[0],
        seed_e_term_256: seeds[1],
        seed_d_term_256: seeds[2],
        seed_e_d_term_256: seeds[3],
        ctx,
    };
    if !params.is_valid() {
        return None;
    }
    let layout = params.checked_layout(n_in)?;
    let bounds = params.checked_bounds(n_in, beta_in)?;
    let t_term = [r.rqs()?, r.rqs()?, r.rqs()?];
    let u_mu = r.rqs()?;
    let h_all = [r.rq()?, r.rq()?, r.rq()?, r.rq()?, r.rq()?, r.rq()?];
    let g1_tilde = [r.rq()?, r.rq()?, r.rq()?];
    let first = ZkFoldedFirstMessages { w_t: r.rqs()?, w_mu: r.rqs()?, v_mu: r.rq()? };
    let c = [r.challenge()?, r.challenge()?, r.challenge()?];
    let d_term = r.challenge()?;
    let phi = [r.rqs()?, r.rqs()?, r.rqs()?];
    if !r.finish() {
        return None;
    }
    Some(ZkFoldedTerminalStatement { params, beta_in, layout, bounds, t_term, u_mu, h_all, g1_tilde, first, c, d_term, phi })
}

/// Secret inputs of the chain prover.
pub struct ChainSecrets<'a> {
    pub samples: &'a [u16],
    /// Metadata supplied by the camera for this capture.
    pub camera_meta: BayerCaptureMeta,
    pub camera_key_seed: [u8; 32],
    /// 64-byte blinding seeds of `u_0`, `u_1`, `u_2`.
    pub seeds: [[u8; zk::SECRET_SEED_BYTES]; 3],
}

/// Prover-side test switches for negative tests, and measurement options.
#[derive(Clone, Default)]
pub struct ProveTweaks {
    /// Ordered public JPEG application segments.
    pub metadata: Vec<zkd_jpeg_core::MetadataSegment>,
    /// Hand Hop 3 the Hop 1 and Hop 2 witnesses in swapped positions.
    pub swap_handoff: bool,
    /// Bind Hop 3 to the upstream digests in reversed order.
    pub reverse_digests: bool,
    /// Merge the masked responses of a second, independent Hop 2 proof (same shape) instead of
    /// those behind the published Hop 2 header.
    pub foreign_hop2_witness: bool,
    /// Reset the process's resident-set high-water mark at the start of every phase (Linux), so
    /// [`ChainProveReport`] holds per-phase peaks.
    pub reset_peak: bool,
    /// Also sample the resident set every this many milliseconds (0: off) and take each phase's
    /// peak as the larger of the sampled maximum and the kernel's high-water mark. The mark alone
    /// can miss a peak whose pages are released by `mremap` or `madvise` rather than `munmap`.
    pub rss_sample_ms: u64,
    /// Collect a sequential breakdown of Hop 1 proving.
    pub hop1_timings: bool,
}

/// Prover time and memory of one phase of the chain prover.
#[derive(Clone, Debug, Default)]
pub struct ChainPhase {
    /// `camera`, `hop1_output`, `hop1_prove`, `hop2_upstream`, `hop2_prove`, `hop3_upstream`,
    /// `hop3_prove`.
    pub name: &'static str,
    pub secs: f64,
    /// Resident set at the start of the phase (KiB, Linux; 0 elsewhere).
    pub rss_start_kib: usize,
    /// Resident-set high-water mark at the end of the phase (KiB, Linux; 0 elsewhere). With
    /// [`ProveTweaks::reset_peak`] the mark is reset at the start of every phase, so this is the
    /// peak of the phase itself.
    pub peak_kib: usize,
}

/// Phase report of [`prove_chain_report`].
#[derive(Clone, Debug, Default)]
pub struct ChainProveReport {
    pub phases: Vec<ChainPhase>,
    /// Hop 1 sub-phase times in seconds.
    pub hop1_subphases: Vec<(&'static str, f64)>,
}

impl ChainProveReport {
    /// Total seconds of the phases whose name starts with `prefix`.
    pub fn secs(&self, prefix: &str) -> f64 {
        self.phases.iter().filter(|p| p.name.starts_with(prefix)).map(|p| p.secs).sum()
    }

    /// Largest peak of the phases whose name starts with `prefix` (KiB).
    pub fn peak_kib(&self, prefix: &str) -> usize {
        self.phases.iter().filter(|p| p.name.starts_with(prefix)).map(|p| p.peak_kib).max().unwrap_or(0)
    }

    /// Resident set at the start of the first phase whose name starts with `prefix` (KiB).
    pub fn rss_start_kib(&self, prefix: &str) -> usize {
        self.phases.iter().find(|p| p.name.starts_with(prefix)).map_or(0, |p| p.rss_start_kib)
    }
}

/// Resident-set figures of this process.
///
/// On Linux this reads `/proc/self/status` (`VmRSS` and `VmHWM`) and resets per-phase peaks via
/// `/proc/self/clear_refs`. On macOS this queries Mach `task_info(TASK_VM_INFO)` (`phys_footprint`
/// and `ledger_phys_footprint_peak`); XNU does not expose a user-space peak reset, so peaks on
/// macOS are process-lifetime (`peak_mode() == "lifetime"`). Returns zeros elsewhere.
pub mod procmem {
    #[cfg(target_os = "linux")]
    fn status_kib(key: &str) -> usize {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with(key))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(0)
    }

    #[cfg(target_os = "macos")]
    mod macos {
        const KERN_SUCCESS: i32 = 0;
        const TASK_VM_INFO: u32 = 22;
        const TASK_VM_INFO_REV3_COUNT: u32 = 84;

        /// Prefix of XNU `struct task_vm_info` through rev3 (`TASK_VM_INFO_REV3_COUNT` = 84
        /// `natural_t` words = 336 bytes). Every field up through rev3 is naturally aligned on
        /// 64-bit targets, matching XNU's `#pragma pack(4)` layout byte for byte.
        #[repr(C)]
        pub(super) struct TaskVmInfo {
            pub(super) virtual_size: u64,
            pub(super) region_count: i32,
            pub(super) page_size: i32,
            pub(super) resident_size: u64,
            pub(super) resident_size_peak: u64,
            pub(super) device: u64,
            pub(super) device_peak: u64,
            pub(super) internal: u64,
            pub(super) internal_peak: u64,
            pub(super) external: u64,
            pub(super) external_peak: u64,
            pub(super) reusable: u64,
            pub(super) reusable_peak: u64,
            pub(super) purgeable_volatile_pmap: u64,
            pub(super) purgeable_volatile_resident: u64,
            pub(super) purgeable_volatile_virtual: u64,
            pub(super) compressed: u64,
            pub(super) compressed_peak: u64,
            pub(super) compressed_lifetime: u64,
            pub(super) phys_footprint: u64,
            pub(super) min_address: u64,
            pub(super) max_address: u64,
            pub(super) ledger_phys_footprint_peak: i64,
            pub(super) ledger_rest: [i64; 20],
        }

        const _: () = {
            assert!(core::mem::size_of::<TaskVmInfo>() == (TASK_VM_INFO_REV3_COUNT as usize) * 4);
            assert!(core::mem::offset_of!(TaskVmInfo, phys_footprint) == 144);
            assert!(core::mem::offset_of!(TaskVmInfo, ledger_phys_footprint_peak) == 168);
        };

        extern "C" {
            static mach_task_self_: u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut i32,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }

        pub(super) fn query() -> Option<(TaskVmInfo, u32)> {
            let mut info: TaskVmInfo = unsafe { core::mem::zeroed() };
            let mut count: u32 = TASK_VM_INFO_REV3_COUNT;
            // SAFETY: `mach_task_self_` is the process's Mach task port and `info` has size
            // `TASK_VM_INFO_REV3_COUNT` 32-bit words matching `TASK_VM_INFO`.
            let kr = unsafe {
                task_info(
                    mach_task_self_,
                    TASK_VM_INFO,
                    (&mut info as *mut TaskVmInfo).cast::<i32>(),
                    &mut count,
                )
            };
            (kr == KERN_SUCCESS).then_some((info, count))
        }
    }

    /// Whether [`reset_peak`] resets the kernel high-water mark per phase (`"phase"` on Linux),
    /// or peaks are process-lifetime (`"lifetime"` on macOS), or unavailable (`"none"`).
    pub fn peak_mode() -> &'static str {
        #[cfg(target_os = "linux")]
        {
            "phase"
        }
        #[cfg(target_os = "macos")]
        {
            "lifetime"
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            "none"
        }
    }

    /// Current resident set / physical memory footprint (KiB).
    pub fn rss_kib() -> usize {
        #[cfg(target_os = "linux")]
        {
            status_kib("VmRSS:")
        }
        #[cfg(target_os = "macos")]
        {
            macos::query().map_or(0, |(info, count)| {
                let bytes = if count >= 38 && info.phys_footprint > 0 {
                    info.phys_footprint
                } else {
                    info.resident_size
                };
                (bytes >> 10) as usize
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            0
        }
    }

    /// Resident-set / physical-footprint high-water mark (KiB).
    pub fn hwm_kib() -> usize {
        #[cfg(target_os = "linux")]
        {
            status_kib("VmHWM:")
        }
        #[cfg(target_os = "macos")]
        {
            macos::query().map_or(0, |(info, count)| {
                let bytes = if count >= 44 && info.ledger_phys_footprint_peak > 0 {
                    info.ledger_phys_footprint_peak as u64
                } else if info.resident_size_peak > 0 {
                    info.resident_size_peak
                } else {
                    info.phys_footprint.max(info.resident_size)
                };
                (bytes >> 10) as usize
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            0
        }
    }

    /// Background sampler of the resident set (maximum since the last [`RssSampler::reset`]).
    pub struct RssSampler {
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        max: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl RssSampler {
        /// Sample every `period_ms` milliseconds on a background thread.
        pub fn start(period_ms: u64) -> Self {
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let max = std::sync::Arc::new(AtomicUsize::new(rss_kib()));
            let (s, m) = (stop.clone(), max.clone());
            let handle = std::thread::spawn(move || {
                while !s.load(Ordering::Relaxed) {
                    m.fetch_max(rss_kib(), Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(period_ms.max(1)));
                }
            });
            Self { stop, max, handle: Some(handle) }
        }

        /// Restart the maximum at the current resident set.
        pub fn reset(&self) {
            self.max.store(rss_kib(), std::sync::atomic::Ordering::Relaxed);
        }

        /// Largest sampled resident set since the last reset, including now (KiB).
        pub fn max_kib(&self) -> usize {
            self.max.fetch_max(rss_kib(), std::sync::atomic::Ordering::Relaxed).max(rss_kib())
        }
    }

    impl Drop for RssSampler {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    /// Return freed heap memory to the system and reset the high-water mark to the current
    /// resident set when the OS supports it (Linux `/proc/self/clear_refs`).
    pub fn reset_peak() {
        crate::pool::release_free_heap();
        #[cfg(target_os = "linux")]
        {
            let _ = std::fs::write("/proc/self/clear_refs", b"5");
        }
    }
}

struct PhaseClock<'s> {
    report: ChainProveReport,
    reset: bool,
    sampler: Option<&'s procmem::RssSampler>,
}

impl PhaseClock<'_> {
    /// Run phase `name` under the thread's phase-timer prefix `name`.
    fn run<T>(&mut self, name: &'static str, f: impl FnOnce() -> T) -> T {
        if self.reset {
            procmem::reset_peak();
        }
        #[cfg(feature = "mem-trace")]
        crate::memtrace::reset();
        if let Some(s) = self.sampler {
            s.reset();
        }
        let rss_start_kib = procmem::rss_kib();
        let t = crate::clock::Instant::now();
        let out = {
            let _scope = vtime::scope(name);
            let _sp = vtime::span("total");
            f()
        };
        let secs = t.elapsed().as_secs_f64();
        #[cfg(feature = "mem-trace")]
        crate::memtrace::report(name);
        let peak_kib = procmem::hwm_kib().max(self.sampler.map_or(0, procmem::RssSampler::max_kib));
        self.report.phases.push(ChainPhase { name, secs, rss_start_kib, peak_kib });
        out
    }
}

/// Run the camera and the three hops; returns the public bundle and the last private hand-off.
pub fn prove_chain(
    prof: &ChainProfiles,
    descs: &ChainDescs,
    sec: &ChainSecrets<'_>,
    rng_seed: &[u8; 64],
    threads: usize,
    tweaks: ProveTweaks,
) -> Result<(ChainBundle, Handoff), ProveError> {
    prove_chain_report(prof, descs, sec, rng_seed, threads, tweaks).map(|(b, h, _)| (b, h))
}

/// [`prove_chain`] with time and memory per phase. Every hop starts from what a separate
/// process of that party would hold: the upstream public proofs and commitments, the hand-off,
/// and the opening of its input commitment; the previous hop's working state is dropped.
pub fn prove_chain_report(
    prof: &ChainProfiles,
    descs: &ChainDescs,
    sec: &ChainSecrets<'_>,
    rng_seed: &[u8; 64],
    threads: usize,
    tweaks: ProveTweaks,
) -> Result<(ChainBundle, Handoff, ChainProveReport), ProveError> {
    let err = |m: &'static str| ProveError::InvalidInput(m);
    if !chain_tables_match(descs) { return Err(err("chain quantization tables do not match")); }
    let sampler = (tweaks.rss_sample_ms > 0).then(|| procmem::RssSampler::start(tweaks.rss_sample_ms));
    let mut clock = PhaseClock { report: ChainProveReport::default(), reset: tweaks.reset_peak, sampler: sampler.as_ref() };
    let mut rng = Shake256Rng::from_seed(b"zkdrk-chain-prover", rng_seed);
    let (w, h) = (prof.camera.width, prof.camera.height);

    // Camera.
    let op = prof.hop1.operator(&descs.develop).map_err(|_| err("development descriptor"))?;
    let camera = clock.run("camera", || -> Result<CameraRecord, ProveError> {
        let (u_0, _) =
            prof.camera.commit(&op, sec.samples, Some(&sec.seeds[0]), threads).map_err(|_| err("camera commit"))?;
        let (vk, sk) = mldsa::keypair_from_seed(&sec.camera_key_seed);
        let registered = match (w, h) {
            (4000, 3000) => Some(BayerCameraProfileId::Bayer12MpZk),
            (6000, 5000) => Some(BayerCameraProfileId::Bayer30MpZk),
            _ => None,
        }.map(BayerCameraProfile::registered);
        let message = match registered {
            Some(p) if prof.camera == DevelopCamera::from_bayer(&p) => BayerSignedMsg::new(&p, sec.camera_meta.clone(), u_0),
            _ => BayerSignedMsg::new_derived(&prof.camera, sec.camera_meta.clone(), u_0),
        }.map_err(|_| err("camera message"))?;
        let sig = message.sign_deterministic(&sk);
        authenticate_capture(&message, &vk, &sig, &descs.develop, &prof.camera).ok_or(err("camera metadata does not match development descriptor"))?;
        Ok(CameraRecord { message, vk, sig })
    })?;

    // Hop 1: development and uplink DCT in one relation (folded header). The coefficients of
    // the developed image and their commitment `u_1` come first: the binding needs `u_1`.
    let mut dig = vec![[0u8; 64]; 2];
    let ((cw, ch), u1, pre_hop1) = clock.run("hop1_output", || -> Result<_, ProveError> {
        if descs.develop.bits != 14 {
            return Err(err("reference development"));
        }
        let sp = vtime::span("develop_ref");
        let (t_idx, dev_rem_packed, w1, mult) =
            crate::develop_proof::compute_develop_witness(&op, sec.samples, threads)
                .map_err(|_| err("reference development"))?;
        sp.stop();
        let dop = prof.hop1.dct_operator(&descs.dct).ok_or(err("DCT descriptor"))?;
        let sp = vtime::span("encode");
        let (c1, rem_packed) = dop
            .encode_mcu_major_packed_par(&w1, threads)
            .map_err(|_| err("DCT encode"))?;
        sp.stop();
        let sp = vtime::span("u1_commit");
        let out_cp = &prof
            .hop1
            .dct
            .as_ref()
            .ok_or(err("Hop 1 profile has no DCT block"))?
            .out_commit;
        let u1 = out_cp
            .commit(&c1, Some(&sec.seeds[1]), threads)
            .map_err(|_| err("u_1 commit"))?;
        sp.stop();
        let dims = (c1.width, c1.height);
        let pre = crate::develop_proof::Hop1Precomputed {
            t_idx,
            rem_packed: dev_rem_packed,
            w1,
            mult,
            dct: Some((c1, rem_packed)),
        };
        Ok((dims, u1, Some(pre)))
    })?;
    drop(op);
    // The coefficients are held in the bit planes of `u_1`'s opening while Hop 1 proves, and read
    // back from them for the hand-off to Hop 2.
    let mut hop1_clock = tweaks.hop1_timings.then(crate::develop_proof::Hop1Clock::default);
    let (hop1, w_h1, c1) = clock.run("hop1_prove", || -> Result<_, ProveError> {
        if let Some(c) = &mut hop1_clock { c.start(); }
        let b1 = chain_bindings(prof.mode, &camera, descs, &u1.u, &[], &dig)[0];
        let inputs = Hop1DctInputs { desc: &descs.dct, out: &u1, out_blind_seed: &sec.seeds[1] };
        let (mut hop1, _) = crate::develop_proof::prove_develop_timed_inner(
            &prof.hop1, &b1, &camera.message.u0, sec.samples, &descs.develop, &sec.seeds[0], &mut rng, threads, Some(inputs), None, hop1_clock.as_mut(), pre_hop1,
        )?;
        let w_h1 = match prof.mode {
            ChainMode::Star => Some(
                split_terminal(&mut hop1.body.zk.as_mut().ok_or(err("plain Hop 1"))?.terminal)
                    .ok_or(err("Hop 1 terminal is not folded"))?,
            ),
            ChainMode::CommitAndProve => None,
        };
        let c1 = u1.unpack_coeffs(cw, ch, threads).map_err(|_| err("u_1 opening"))?;
        if let Some(c) = &mut hop1_clock { c.lap("terminal"); }
        Ok((hop1, w_h1, c1))
    })?;
    if let Some(c) = hop1_clock {
        for (name, secs) in c.rows {
            if let Some(row) = clock.report.hop1_subphases.iter_mut().find(|row| row.0 == name) { row.1 += secs; }
            else { clock.report.hop1_subphases.push((name, secs)); }
        }
    }
    dig[0] = header_digest(&encode_develop(&hop1).ok_or(err("Hop 1 encoding"))?);
    let u_1 = u1.u.clone();

    let h1 = Hop1Out { camera, hop1, w_h1, u_1, dig };
    let h2 = prove_hop2_phases(prof, descs, sec, threads, &h1, &u1, &c1, &mut rng, &mut clock)?;
    // Hop 2's input opening is not needed by Hop 3 (kept only for the negative-test switch).
    let hop2_input = if tweaks.foreign_hop2_witness {
        Some((u1, c1))
    } else {
        drop((u1, c1));
        None
    };
    let (handoff, jpeg, hop3) =
        prove_hop3_phases(prof, descs, sec, rng_seed, threads, &tweaks, &h1, &h2, hop2_input.as_ref(), &mut rng, &mut clock)?;

    let Hop1Out { camera, hop1, u_1, .. } = h1;
    let bundle = ChainBundle {
        camera,
        descs: descs.clone(),
        hop1,
        u_1,
        hop2: h2.hop2,
        u_2: h2.u_2,
        hop3,
        jpeg,
    };
    Ok((bundle, handoff, clock.report))
}

/// Public Hop 1 output and (in `Star` mode) the hand-off into Hop 2.
struct Hop1Out {
    camera: CameraRecord,
    hop1: DevelopProof,
    w_h1: Option<ZkMaskedTerminalWitness>,
    u_1: Vec<Rq>,
    /// Header digests; the Hop 2 entry is filled by Hop 2.
    dig: Vec<[u8; 64]>,
}

/// Hop 2 output: public header/proof, commitment, its opening (Hop 3's input) and optional hand-off.
struct Hop2Out {
    hop2: ChainHop2Proof,
    w_h2: Option<ZkMaskedTerminalWitness>,
    c2: zkd_jpeg_core::Coeffs,
    u2: crate::hop2::HopCommitment,
    u_2: Vec<Rq>,
    b2: [u8; 64],
    dig: Vec<[u8; 64]>,
}

/// Hop 2: verify the Hop 1 proof (with hand-off in `Star` mode), then prove.
#[allow(clippy::too_many_arguments)]
fn prove_hop2_phases(
    prof: &ChainProfiles,
    descs: &ChainDescs,
    sec: &ChainSecrets<'_>,
    threads: usize,
    h1: &Hop1Out,
    u1: &crate::hop2::HopCommitment,
    c1: &zkd_jpeg_core::Coeffs,
    rng: &mut Shake256Rng,
    clock: &mut PhaseClock,
) -> Result<Hop2Out, ProveError> {
    let err = |m: &'static str| ProveError::InvalidInput(m);
    let (camera, u_1, dig) = (&h1.camera, &h1.u_1, &h1.dig);
    clock.run("hop2_upstream", || -> Result<(), ProveError> {
        let binds = chain_bindings(prof.mode, camera, descs, u_1, &[], dig);
        match prof.mode {
            ChainMode::Star => {
                let w_h1 = h1.w_h1.as_ref().ok_or(err("missing Hop 1 hand-off"))?;
                let view = UpstreamView { camera, descs, hop1: &h1.hop1, u_1, hop2: None };
                vtime::nested("hop2_upstream", || {
                    upstream_statements(prof, &view, &binds, Some(std::slice::from_ref(w_h1)), threads, None)
                })
                .ok_or(err("Hop 1 hand-off does not verify"))?;
                Ok(())
            }
            ChainMode::CommitAndProve => {
                let ok = vtime::nested("hop2_upstream", || {
                    let _scope = vtime::scope("hop1");
                    let _sp = vtime::span("total");
                    verify_hop1(&prof.hop1, &binds[0], &camera.message.u0, &descs.develop, &descs.dct, u_1, &h1.hop1, threads, None).0
                });
                ok.then_some(()).ok_or(err("Hop 1 proof does not verify"))
            }
        }
    })?;
    let (c2, u2, hop2, w_h2, b2) = clock.run("hop2_prove", || -> Result<_, ProveError> {
        let (c2, remainders) = match (&descs.hop2, prof.hop2_div.as_ref()) {
            (ChainHop2Desc::Selection(d), None) => (d.apply(c1).map_err(|_| err("Hop 2 edit"))?, None),
            (ChainHop2Desc::Division(d), Some(p)) => {
                let (c, rem) = p.operator(d).map_err(|_| err("Hop 2 descriptor"))?.apply_with_remainders(c1).map_err(|_| err("Hop 2 division edit"))?;
                (c, Some(rem))
            }
            _ => return Err(err("Hop 2 profile mismatch")),
        };
        let u2 = prof.hop2.out_commit.commit(&c2, Some(&sec.seeds[2]), threads).map_err(|_| err("u_2 commit"))?;
        let b2 = chain_bindings(prof.mode, camera, descs, u_1, &u2.u, dig)[1];
        let mut hop2 = match (&descs.hop2, prof.hop2_div.as_ref(), remainders.as_ref()) {
            (ChainHop2Desc::Selection(d), None, None) => {
                let (proof, _) = crate::hop2_proof::prove_hop2_with_output(
                    &prof.hop2,
                    &b2,
                    u1,
                    c1,
                    &u2,
                    &c2,
                    d,
                    Some(&sec.seeds[1]),
                    Some(&sec.seeds[2]),
                    rng,
                    threads,
                )?;
                ChainHop2Proof::Selection(proof)
            }
            (ChainHop2Desc::Division(d), Some(p), Some(rem)) => ChainHop2Proof::Division(
                crate::hop2_div::prove_hop2_div_with_witness(p, &b2, u1, c1, &u2, rem, d, Some(&sec.seeds[1]), Some(&sec.seeds[2]), rng, threads)?),
            _ => return Err(err("Hop 2 profile mismatch")),
        };
        let w_h2 = match prof.mode {
            ChainMode::Star => Some(
                split_terminal(hop2.terminal_mut().ok_or(err("plain Hop 2"))?)
                    .ok_or(err("Hop 2 terminal is not folded"))?,
            ),
            ChainMode::CommitAndProve => None,
        };
        Ok((c2, u2, hop2, w_h2, b2))
    })?;
    let mut dig = dig.clone();
    dig[1] = header_digest(&encode_chain_hop2(&hop2).ok_or(err("Hop 2 encoding"))?);
    let u_2 = u2.u.clone();
    Ok(Hop2Out { hop2, w_h2, c2, u2, u_2, b2, dig })
}

/// Hop 3: verify every upstream proof (with hand-off in `Star` mode), derive the tail in `Star`
/// mode, and prove. Returns the last hand-off (empty in `CommitAndProve`), the published JPEG and
/// the proof.
#[allow(clippy::too_many_arguments)]
fn prove_hop3_phases(
    prof: &ChainProfiles,
    descs: &ChainDescs,
    sec: &ChainSecrets<'_>,
    rng_seed: &[u8; 64],
    threads: usize,
    tweaks: &ProveTweaks,
    h1: &Hop1Out,
    h2: &Hop2Out,
    hop2_input: Option<&(crate::hop2::HopCommitment, zkd_jpeg_core::Coeffs)>,
    rng: &mut Shake256Rng,
    clock: &mut PhaseClock,
) -> Result<(Handoff, Vec<u8>, ChainHop3Proof), ProveError> {
    let err = |m: &'static str| ProveError::InvalidInput(m);
    let (camera, u_1, u_2, dig) = (&h1.camera, &h1.u_1, &h2.u_2, &h2.dig);
    let binds = chain_bindings(prof.mode, camera, descs, u_1, u_2, dig);
    if prof.mode == ChainMode::CommitAndProve {
        clock.run("hop3_upstream", || -> Result<(), ProveError> {
            let ok = vtime::nested("hop3_upstream", || {
                let ok1 = {
                    let _scope = vtime::scope("hop1");
                    let _sp = vtime::span("total");
                    verify_hop1(&prof.hop1, &binds[0], &camera.message.u0, &descs.develop, &descs.dct, u_1, &h1.hop1, threads, None).0
                };
                ok1 && {
                    let _scope = vtime::scope("hop2");
                    let _sp = vtime::span("total");
                    match (&descs.hop2, &h2.hop2, prof.hop2_div.as_ref()) {
                        (ChainHop2Desc::Selection(d), ChainHop2Proof::Selection(p), None) => {
                            verify_hop2_with_cache(&prof.hop2, &binds[1], u_1, u_2, d, p, threads, None).0
                        }
                        (ChainHop2Desc::Division(d), ChainHop2Proof::Division(p), Some(profile)) => {
                            crate::hop2_div::verify_hop2_div(profile, &binds[1], u_1, u_2, d, p, threads)
                        }
                        _ => false,
                    }
                }
            });
            ok.then_some(()).ok_or(err("upstream proof does not verify"))
        })?;
        let (jpeg, hop3) = clock.run("hop3_prove", || -> Result<_, ProveError> {
            let mut b3 = binds[2];
            if tweaks.reverse_digests {
                let mut rev = dig.clone();
                rev.reverse();
                b3 = chain_bindings(prof.mode, camera, descs, u_1, u_2, &rev)[2];
            }
            match (&descs.hop3, prof.hop3_div.as_ref()) {
                (ChainHop3Desc::Selection(d), None) => {
                    let (jpeg, _, proof) = prove_hop3_sel_with_metadata(&prof.hop3, &b3, &h2.u2, &h2.c2, d, Some(&sec.seeds[2]), rng, threads, None, &tweaks.metadata)?;
                    Ok((jpeg, ChainHop3Proof::Selection(proof)))
                }
                (ChainHop3Desc::Division(d), Some(p)) => {
                    let (jpeg, _, proof) = crate::hop3_proof::prove_hop3_div_with_metadata(p, &b3, &h2.u2, &h2.c2, d, Some(&sec.seeds[2]), rng, threads, None, &tweaks.metadata)?;
                    Ok((jpeg, ChainHop3Proof::Division(proof)))
                }
                _ => Err(err("Hop 3 profile mismatch")),
            }
        })?;
        return Ok((Handoff { witnesses: Vec::new() }, jpeg, hop3));
    }

    let handoff = Handoff {
        witnesses: vec![
            h1.w_h1.clone().ok_or(err("missing Hop 1 hand-off"))?,
            h2.w_h2.clone().ok_or(err("missing Hop 2 hand-off"))?,
        ],
    };
    let sts = clock.run("hop3_upstream", || {
        let view = UpstreamView {
            camera,
            descs,
            hop1: &h1.hop1,
            u_1,
            hop2: Some((&h2.hop2, u_2)),
        };
        vtime::nested("hop3_upstream", || upstream_statements(prof, &view, &binds, Some(&handoff.witnesses), threads, None))
            .ok_or(err("upstream hand-off does not verify"))
    })?;
    let (jpeg, hop3) = clock.run("hop3_prove", || -> Result<_, ProveError> {
        let sp = vtime::span("tail_for");
        let (tail, star) = prof.tail_for(&sts).map_err(|e| {
            eprintln!("star tail: {e}");
            err("no Star-S2 tail")
        })?;
        sp.stop();
        let mut wit = handoff.witnesses.clone();
        if tweaks.swap_handoff {
            wit.swap(0, 1);
        }
        if let (true, Some((u1, c1))) = (tweaks.foreign_hop2_witness, hop2_input) {
            let mut rng2 = Shake256Rng::from_seed(b"zkdrk-chain-foreign", rng_seed);
            let mut other = match (&descs.hop2, prof.hop2_div.as_ref()) {
                (ChainHop2Desc::Selection(d), None) => ChainHop2Proof::Selection(prove_hop2(
                    &prof.hop2, &h2.b2, u1, c1, d, Some(&sec.seeds[1]), Some(&sec.seeds[2]), &mut rng2, threads)?.2),
                (ChainHop2Desc::Division(d), Some(p)) => ChainHop2Proof::Division(crate::hop2_div::prove_hop2_div(
                    p, &h2.b2, u1, c1, d, Some(&sec.seeds[1]), Some(&sec.seeds[2]), &mut rng2, threads)?.2),
                _ => return Err(err("Hop 2 profile mismatch")),
            };
            wit[1] = split_terminal(other.terminal_mut().ok_or(err("plain Hop 2"))?).ok_or(err("Hop 2 terminal is not folded"))?;
        }
        let mut b3 = binds[2];
        if tweaks.reverse_digests {
            let mut rev = dig.clone();
            rev.reverse();
            b3 = chain_bindings(prof.mode, camera, descs, u_1, u_2, &rev)[2];
        }
        let mp = TailMergeProver { shape: &tail.shape, statements: &sts, witnesses: &wit };
        let (jpeg, hop3) = mp.with_hook(|hook| {
            match (&descs.hop3, prof.hop3_div.as_ref()) {
                (ChainHop3Desc::Selection(d), None) => {
                    let (jpeg, _, proof) = prove_hop3_sel_with_metadata(&star, &b3, &h2.u2, &h2.c2, d, Some(&sec.seeds[2]), rng, threads, Some(hook), &tweaks.metadata)?;
                    Ok((jpeg, ChainHop3Proof::Selection(proof)))
                }
                (ChainHop3Desc::Division(d), Some(p)) => {
                    let mut star_div = p.clone(); star_div.schedule = tail.schedule.clone();
                    let (jpeg, _, proof) = crate::hop3_proof::prove_hop3_div_with_metadata(&star_div, &b3, &h2.u2, &h2.c2, d, Some(&sec.seeds[2]), rng, threads, Some(hook), &tweaks.metadata)?;
                    Ok((jpeg, ChainHop3Proof::Division(proof)))
                }
                _ => Err(err("Hop 3 profile mismatch")),
            }
        })?;
        Ok((jpeg, hop3))
    })?;
    Ok((handoff, jpeg, hop3))
}

/// Compact wire sizes of one folded terminal: public-terminal bytes, folded-header bytes and
/// hand-off bytes (the four packed responses).
pub fn folded_terminal_sizes(stmt_params: &crate::fold::ZkTerminalParams, n_in: usize, beta_in: u64) -> Option<(usize, usize, usize)> {
    use crate::codec::signed_packed_bytes;
    let public = stmt_params.checked_expected_proof_bytes(n_in, beta_in)?;
    let lay = stmt_params.checked_layout(n_in)?;
    let b = stmt_params.checked_bounds(n_in, beta_in)?;
    let z = signed_packed_bytes(lay.m_term * D, b.b_inf_s)?
        + signed_packed_bytes(lay.m_bt * D, b.b_inf_rt)?
        + signed_packed_bytes(lay.mu_hat_len * D, b.b_inf_mu)?
        + signed_packed_bytes(lay.m_bmu * D, b.b_inf_rmu)?;
    let first = (stmt_params.kappa_term + stmt_params.kappa_mu + 1) * D * 8;
    let chal = ZK_TERM_CHAL_BYTES;
    Some((public, public - chal - z + first, z))
}

/// Wire bytes of the terminal challenges `(c, d_term)`, omitted from folded headers.
const ZK_TERM_CHAL_BYTES: usize = 4 * D;

/// Public proof size of a three-hop bundle by component (compact wire codec).
#[derive(Clone, Debug, Default)]
pub struct ChainSize {
    pub camera: usize,
    /// Hop 1 proof with its folded header (or full Hop 1 proof in `CommitAndProve` mode).
    pub hop1: usize,
    /// The coefficient commitment `u_1`.
    pub hop1_commitments: usize,
    pub hop2: usize,
    pub u_2: usize,
    pub hop3_root: usize,
    /// Hop 3 Folds 1..5 in `Star` mode, or all 6 standalone Hop 3 folds in `CommitAndProve` mode.
    pub hop3_folds_1_5: usize,
    /// Star-S2 tail Folds 6..7 in `Star` mode (`0` in `CommitAndProve` mode).
    pub tail_folds_6_7: usize,
    /// Level-8 public terminal in `Star` mode, or Hop 3's Level-7 public terminal in
    /// `CommitAndProve` mode.
    pub terminal: usize,
    pub total: usize,
    /// Private hand-off from Hop 1 to Hop 2 (packed masked responses of Hop 1's folded terminal;
    /// `0` in `CommitAndProve` mode).
    pub handoff_hop1: usize,
    /// Private hand-off from Hop 2 to Hop 3 (packed masked responses of Hop 2's folded terminal;
    /// `0` in `CommitAndProve` mode).
    pub handoff_hop2: usize,
    /// Total private hand-off into Hop 3 (`handoff_hop1 + handoff_hop2`).
    pub handoff: usize,
}

/// Sizes of a bundle in compact wire encoding: in [`ChainMode::Star`], upstream folded headers
/// plus Hop 3 with the Star-S2 tail (`tail = Some(..)`); in [`ChainMode::CommitAndProve`], all
/// three full public-terminal proofs (`tail = None`, `sts = &[]`).
pub fn chain_size(
    prof: &ChainProfiles,
    b: &ChainBundle,
    sts: &[ZkFoldedTerminalStatement],
    tail: Option<&StarTailProfile>,
) -> Option<ChainSize> {
    let rq = D * 8;
    let mut s = ChainSize {
        camera: 24 + b.camera.message.try_to_bytes().ok()?.len() + mldsa::PUBLIC_KEY_BYTES + mldsa::SIGNATURE_BYTES,
        ..Default::default()
    };
    s.hop1_commitments = b.u_1.len() * rq;
    s.u_2 = b.u_2.len() * rq;
    s.hop3_root = match &prof.hop3_div {
        Some(p) => p.expected_proof_size()?.header_bytes,
        None => prof.hop3.expected_proof_size()?.header_bytes,
    };
    match prof.mode {
        ChainMode::Star => {
            let tail = tail?;
            if sts.len() != 2 {
                return None;
            }
            let term = |st: &ZkFoldedTerminalStatement| folded_terminal_sizes(&st.params, st.layout.n_in, st.beta_in);
            // Hop 1 proof: measured with an empty-response terminal, then the folded header.
            let (h1_bytes, _, _) = b.hop1.size(&prof.hop1);
            let (pub0, fold0, z0) = term(&sts[0])?;
            s.hop1 = h1_bytes - (pub0 - z0) + fold0;
            let h2_full = match &prof.hop2_div {
                Some(p) => p.expected_proof_size()?.total_bytes,
                None => prof.hop2.expected_proof_size()?.total_bytes,
            };
            let (pub2, fold2, z2) = term(&sts[1])?;
            s.hop2 = h2_full - pub2 + fold2;
            let (folds, term_bytes) = tail.expected_bytes()?;
            let mut f15 = 0usize;
            let proof_folds = match &b.hop3 {
                ChainHop3Proof::Selection(Hop3SelProof::Zk(z)) => &z.folds,
                ChainHop3Proof::Division(Hop3DivProof::Zk(z)) => &z.folds,
                _ => return None,
            };
            for (i, l) in proof_folds.iter().enumerate().take(crate::star_tail::STAR_MERGE_AFTER_LEVEL) {
                let lvl = &tail.schedule.levels[i];
                let beta_in = if i == 0 { tail.beta_0 } else { tail.schedule.levels[i - 1].beta_out };
                let cfg = lvl.zk_config.as_ref()?;
                let jl = cfg.jl_params(beta_in)?;
                f15 += l.serialized_bytes(&jl);
            }
            s.hop3_folds_1_5 = f15;
            s.tail_folds_6_7 = folds - f15;
            s.terminal = term_bytes;
            s.handoff_hop1 = z0;
            s.handoff_hop2 = z2;
            s.handoff = z0 + z2;
            s.total = s.camera + s.hop1 + s.hop1_commitments + s.hop2 + s.u_2 + s.hop3_root + folds + term_bytes;
            Some(s)
        }
        ChainMode::CommitAndProve => {
            if tail.is_some() || !sts.is_empty() {
                return None;
            }
            let (h1_bytes, _, _) = b.hop1.size(&prof.hop1);
            s.hop1 = h1_bytes;
            s.hop2 = match &prof.hop2_div {
                Some(p) => p.expected_proof_size()?.total_bytes,
                None => prof.hop2.expected_proof_size()?.total_bytes,
            };
            let (h3_sched, h3_n0, h3_beta0, h3_ell0) = match &prof.hop3_div {
                Some(p) => (&p.schedule, p.layout.num_vars, p.root_cfg.beta_0, p.layout.ell_norm_0),
                None => (&prof.hop3.schedule, prof.hop3.layout.num_vars, prof.hop3.root_cfg.beta_0, prof.hop3.layout.ell_norm_0),
            };
            let folds = h3_sched.checked_zk_expected_folds_bytes(h3_n0, h3_beta0, h3_ell0)?;
            let term_bytes = h3_sched.checked_zk_expected_terminal_bytes(h3_n0, h3_beta0)?;
            s.hop3_folds_1_5 = folds;
            s.tail_folds_6_7 = 0;
            s.terminal = term_bytes;
            s.handoff_hop1 = 0;
            s.handoff_hop2 = 0;
            s.handoff = 0;
            s.total = s.camera + s.hop1 + s.hop1_commitments + s.hop2 + s.u_2 + s.hop3_root + folds + term_bytes;
            Some(s)
        }
    }
}

/// Random generator wrapper for callers that need a fresh 64-byte seed.
pub fn seed_from(rng: &mut impl ZkRng) -> [u8; 64] {
    let mut s = [0u8; 64];
    for c in s.chunks_mut(8) {
        c.copy_from_slice(&rng.next_u64().to_le_bytes());
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkd_dng_core::{CfaPhase, SiteKind, ToneParams, TonePoint, TONE_POINT_MAX};
    use zkd_jpeg_core::{McuRect, QuantTables};

    const W: usize = 64;
    const H: usize = 48;

    fn dev_desc() -> DevDescriptor {
        let cfa = CfaPhase::Rggb;
        let mut wb_gains = [256u32; 4];
        for (pos, g) in wb_gains.iter_mut().enumerate() {
            *g = match cfa.site_at_pos(pos) {
                SiteKind::R => 525,
                SiteKind::Gr | SiteKind::Gb => 256,
                SiteKind::B => 397,
            };
        }
        DevDescriptor {
            cfa,
            bits: 14,
            black: [512, 513, 512, 511],
            white: 16_383,
            wb_gains,
            wb_shift: 8,
            color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
            matrix_shift: 10,
            kernel_shift: zkd_dng_core::DEFAULT_KERNEL_SHIFT,
            crop: None,
            redactions: Vec::new(),
            tone: ToneParams {
                exposure_ev_hundredths: 35,
                curve: vec![
                    TonePoint { x: 0, y: 0 },
                    TonePoint { x: 1_500, y: 1_250 },
                    TonePoint { x: 5_000, y: 5_000 },
                    TonePoint { x: 8_500, y: 8_850 },
                    TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
                ],
            },
            output_bits: 8,
        }
    }

    fn descs() -> ChainDescs {
        let q75 = QuantTables::from_quality(75).unwrap();
        ChainDescs {
            develop: dev_desc(),
            dct: DctDesc::from_quality(W, H, 75).unwrap(),
            hop2: ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: W, in_height: H, rect: McuRect::new(0, 0, 3, 2) }),
            hop3: ChainHop3Desc::Selection(Hop3SelDesc::Crop { in_width: 48, in_height: 32, rect: McuRect::new(1, 0, 2, 2), qtables: q75 }),
        }
    }

    fn frame() -> Vec<u16> {
        let mut x = 0x9E37_79B9u64;
        (0..W * H)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 16_384) as u16
            })
            .collect()
    }

    fn secrets(samples: &[u16]) -> ChainSecrets<'_> {
        ChainSecrets {
            samples,
            camera_meta: BayerCaptureMeta {
                cfa: crate::bayer_signer::CfaPhase::Rggb,
                bits: 14, black: [512, 513, 512, 511], white: 16_383,
                as_shot_neutral: [1.0; 3],
                color_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            },
            camera_key_seed: [0x5C; 32],
            seeds: [[0x11; 64], [0x33; 64], [0x44; 64]],
        }
    }

    /// SHAKE256 of the raw length-prefixed proof values and private hand-off (independent of the
    /// compact bundle wire codec; pins proof transcript and witness invariance).
    fn proof_values_digest(b: &ChainBundle, h: &Handoff) -> String {
        let mut w = ByteWriter::default();
        b.camera.encode(&mut w).unwrap();
        w.bytes(&b.encoded_descriptors());
        w.bytes(&encode_develop(&b.hop1).unwrap());
        w.rqs(&b.u_1);
        w.bytes(&encode_chain_hop2(&b.hop2).unwrap());
        w.rqs(&b.u_2);
        w.bytes(&encode_chain_hop3(&b.hop3).unwrap());
        w.bytes(&b.jpeg);
        let mut x = Shake256::new();
        x.absorb(b"zkdrk-chain-golden-v1");
        x.absorb(&w.out);
        for w in &h.witnesses {
            for v in [&w.z_s, &w.z_rt, &w.z_mu, &w.z_rmu] {
                for p in v.iter() {
                    for c in p.iter() {
                        x.absorb(&c.to_le_bytes());
                    }
                }
            }
        }
        let mut d = [0u8; 32];
        x.squeeze(&mut d);
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// SHAKE256 of the compact serialized bundle bytes and the private hand-off of a chain proof.
    fn chain_digest(b: &ChainBundle, h: &Handoff) -> String {
        let mut x = Shake256::new();
        x.absorb(b"zkdrk-chain-golden-v1");
        x.absorb(&b.to_bytes().unwrap());
        for w in &h.witnesses {
            for v in [&w.z_s, &w.z_rt, &w.z_mu, &w.z_rmu] {
                for p in v.iter() {
                    for c in p.iter() {
                        x.absorb(&c.to_le_bytes());
                    }
                }
            }
        }
        let mut d = [0u8; 32];
        x.squeeze(&mut d);
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn hop1_subphase_coverage() {
        let d = descs();
        let prof = ChainProfiles::derive(64, 48, &d).unwrap();
        let samples = vec![512u16; 64 * 48];
        let (_, _, report) = prove_chain_report(&prof, &d, &secrets(&samples), &[9u8; 64], 1,
            ProveTweaks { hop1_timings: true, ..Default::default() }).unwrap();
        let total = report.phases.iter().find(|p| p.name == "hop1_prove").unwrap().secs;
        assert_eq!(report.hop1_subphases.len(), 7);
        let sum: f64 = report.hop1_subphases.iter().map(|r| r.1).sum();
        assert!((sum - total).abs() <= total * 0.02, "subphases {sum}, phase {total}");
    }

    /// Fixed-seed chain proofs (camera, Hop 1, Hop 2, Hop 3 with the tail, hand-off) are
    /// byte-identical to pinned digests at every thread count.
    #[test]
    fn chain_golden_digest() {
        const GOLDEN: [&str; 2] = [
            "a05d806e778c2a808afd10741de58dfa00da9ca6b9e40f066d67c573a9d5bd27",
            "c46abef2b1e59afd6ada82372ae3ce7447d902f10efcafc17c596af5638a8b81",
        ];
        const GOLDEN_WIRE: [&str; 2] = [
            "e73fd8f2378428b1f41f18e74bcb5d5ab6646c17b81a51cb8d586f6426076a86",
            "e0182c63cb20f3a8493a7c2185cf5d907ceead949d569c7aa3db1bebcab1a8a8",
        ];
        let q75 = QuantTables::from_quality(75).unwrap();
        let cases = [
            (64usize, 48usize, descs()),
            (
                256,
                192,
                ChainDescs {
                    develop: dev_desc(),
                    dct: DctDesc::from_quality(256, 192, 75).unwrap(),
                    hop2: ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: 256, in_height: 192, rect: McuRect::new(2, 1, 12, 9) }),
                    hop3: ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: 192, height: 144, qtables: q75 }),
                },
            ),
        ];
        let mut mismatches = 0usize;
        for (i, (w, h, d)) in cases.iter().enumerate() {
            let prof = ChainProfiles::derive(*w, *h, d).expect("chain profiles");
            let mut x = 0x2545_F491u64;
            let samples: Vec<u16> = (0..w * h)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 16_384) as u16
                })
                .collect();
            for th in [1usize, 16] {
                let (b, hand) =
                    prove_chain(&prof, d, &secrets(&samples), &[9u8; 64], th, ProveTweaks { hop1_timings: th == 16, ..Default::default() }).expect("chain proof");
                if th == 16 {
                    assert!(verify_chain(&prof, &b, 4), "golden chain {i} verifies");
                }
                let hex = proof_values_digest(&b, &hand);
                if hex != GOLDEN[i] {
                    eprintln!("GOLDEN-MISMATCH chain_golden_digest case={i} threads={th} expected={} actual={hex}", GOLDEN[i]);
                    mismatches += 1;
                }
                let wire_hex = chain_digest(&b, &hand);
                if wire_hex != GOLDEN_WIRE[i] {
                    eprintln!("GOLDEN-WIRE-MISMATCH chain_golden_digest case={i} threads={th} expected={} actual={wire_hex}", GOLDEN_WIRE[i]);
                    mismatches += 1;
                }
            }
        }
        assert_eq!(mismatches, 0, "chain proof digests changed");
    }

    /// Headline-size chain profiles (12 and 30 MP; Hop 2 crop, full-frame redaction or
    /// requantization; Hop 3 identity or requantization): every Module-SIS instance reaches block
    /// size 500, and the inner matrix of each hidden output commitment is registered at the
    /// two-sided radius on its response segments, which is at least `8 Gamma` times the
    /// worst-case response norm (a one-sided radius would be about `4 Gamma` times smaller).
    #[test]
    fn chain_profiles_pass_the_gate_with_two_sided_outputs() {
        use crate::challenge::CHALLENGE_OP_NORM_MAX;
        use crate::profile::{estimate_msis_core_svp, msis_modulus_log2};
        use crate::profile_builder::msis_instance_passes;
        let q75 = QuantTables::from_quality(75).unwrap();
        let q50 = QuantTables::from_quality(50).unwrap();
        for (w, h, rect) in [(4000usize, 3000usize, McuRect::new(62, 47, 125, 94)), (6000, 5000, McuRect::new(93, 78, 188, 157))] {
            let (w1, h1) = (w / 16 * 16, h / 16 * 16);
            let crop = ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: w1, in_height: h1, rect });
            let redact = ChainHop2Desc::Selection(Hop2Desc::Redact { width: w1, height: h1, boxes: vec![rect] });
            let requant = ChainHop2Desc::Division(Hop2DivDesc::Requantize { width: w1, height: h1, q_in: q75.clone(), q_out: q50.clone() });
            let hop3_requant = |(w2, h2): (usize, usize), q: &QuantTables| {
                ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: w2, height: h2, q_in: q.clone(), q_out: q75.clone() })
            };
            let hop3_sel = |(w2, h2): (usize, usize), q: &QuantTables| {
                ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: w2, height: h2, qtables: q.clone() })
            };
            let cases = [
                (crop.clone(), hop3_requant(crop.out_dims(), &q75)),
                (crop.clone(), hop3_sel(crop.out_dims(), &q75)),
                (redact.clone(), hop3_requant(redact.out_dims(), &q75)),
                (requant.clone(), hop3_sel(requant.out_dims(), &q50)),
            ];
            for (hop2, hop3) in cases {
                let mut develop = dev_desc();
                develop.crop = (h1 != h).then_some(zkd_dng_core::CropRect { x: 0, y: 0, width: w1, height: h1 });
                let d = ChainDescs { develop, dct: DctDesc::from_quality(w1, h1, 75).unwrap(), hop2, hop3 };
                let prof = ChainProfiles::derive(w, h, &d).expect("chain profiles");
                for (hop, inst) in prof.msis_instances() {
                    let b = estimate_msis_core_svp(inst.rank, D, msis_modulus_log2(), inst.l2_radius.log2(), None).map_or(0, |e| e.b);
                    assert!(msis_instance_passes(&inst) && b >= 500, "{w}x{h} {hop} {}: block {b}", inst.name);
                }
                for (hop, cp) in ["hop1", "hop2"].into_iter().zip(prof.output_commitments().unwrap()) {
                    let reg = prof.msis_instances().into_iter().find(|(h, i)| *h == hop && i.name == "out_A").expect("out_A").1;
                    let want = cp.output_binding_instance();
                    assert_eq!((reg.rank, reg.width, reg.l2_radius), (want.rank, want.width, want.l2_radius), "{w}x{h} {hop}");
                    let op = CHALLENGE_OP_NORM_MAX as f64;
                    let z_wc = op * (cp.params.r as f64) * ((D * cp.params.m) as f64).sqrt();
                    assert!(reg.l2_radius >= 8.0 * op * z_wc, "{w}x{h} {hop}: out_A radius is two-sided");
                    let zb = cp.z_segment_bounds();
                    let segs = match hop {
                        "hop1" => {
                            let sb = prof.hop1.dct_config().unwrap().seg_beta;
                            (sb[crate::hop1_dct::SEG_OUT_Z0], sb[crate::hop1_dct::SEG_OUT_Z1])
                        }
                        _ => {
                            let sb = prof.hop2_div.as_ref().map_or(prof.hop2.root_cfg.seg_beta, |p| p.root_cfg.seg_beta);
                            (sb[1], sb[2])
                        }
                    };
                    assert_eq!(segs, zb, "{w}x{h} {hop}: response segments carry the bounds of the binding instance");
                    let b = estimate_msis_core_svp(reg.rank, D, msis_modulus_log2(), reg.l2_radius.log2(), None).unwrap().b;
                    eprintln!("two_sided {w}x{h} {hop} u={}x{} rank={} width={} radius={:.4e} block={b}", cp.width, cp.height, reg.rank, reg.width, reg.l2_radius);
                }
            }
        }
    }

    /// `tools/msis_table_chain.txt` lists exactly the hop instances of the headline chain profiles
    /// at 12 and 30 MP (rank, width and block size exact, radius to the four printed digits), and
    /// every row of it, the Star-S2 tail included, reaches block size 500.
    #[test]
    fn chain_msis_table_matches_profiles() {
        use crate::profile::{estimate_msis_core_svp, msis_modulus_log2};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/msis_table_chain.txt");
        let text = std::fs::read_to_string(path).expect("tools/msis_table_chain.txt");
        let rows: Vec<Vec<&str>> = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| l.split_whitespace().collect()).collect();
        for r in &rows {
            assert_eq!(r.len(), 8, "malformed row {r:?}");
            assert!(r[6].parse::<usize>().unwrap() >= 500 && r[7] == "true", "row below the gate: {r:?}");
        }
        let q75 = QuantTables::from_quality(75).unwrap();
        for (size, w, h, rect, bx) in [
            ("12mp", 4000usize, 3000usize, McuRect::new(62, 47, 125, 94), (1360, 1024, 1264, 944)),
            ("30mp", 6000, 5000, McuRect::new(93, 78, 188, 157), (2048, 1712, 1904, 1584)),
        ] {
            let (w1, h1) = (w / 16 * 16, h / 16 * 16);
            let mut develop = dev_desc();
            develop.crop = (h1 != h).then_some(zkd_dng_core::CropRect { x: 0, y: 0, width: w1, height: h1 });
            develop.redactions = vec![zkd_dng_core::RedactionBox { x: bx.0, y: bx.1, width: bx.2, height: bx.3, fill: [128; 3] }];
            let hop2 = ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: w1, in_height: h1, rect });
            let (w2, h2) = hop2.out_dims();
            let hop3 = ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: w2, height: h2, q_in: q75.clone(), q_out: q75.clone() });
            let d = ChainDescs { develop, dct: DctDesc::from_quality(w1, h1, 75).unwrap(), hop2, hop3 };
            let prof = ChainProfiles::derive(w, h, &d).expect("chain profiles");
            let insts = prof.msis_instances();
            let table: Vec<&Vec<&str>> = rows.iter().filter(|r| r[0] == size && r[1] != "tail").collect();
            assert_eq!(table.len(), insts.len(), "{size}: row count");
            for (hop, i) in &insts {
                let r = table.iter().find(|r| r[1] == *hop && r[2] == i.name).unwrap_or_else(|| panic!("{size} {hop} {} missing", i.name));
                let b = estimate_msis_core_svp(i.rank, D, msis_modulus_log2(), i.l2_radius.log2(), None).map_or(0, |e| e.b);
                assert_eq!((r[3].parse::<usize>().unwrap(), r[4].parse::<usize>().unwrap(), r[6].parse::<usize>().unwrap()), (i.rank, i.width, b), "{size} {hop} {}", i.name);
                let rad: f64 = r[5].parse().unwrap();
                assert!((rad - i.l2_radius).abs() <= 1e-4 * i.l2_radius, "{size} {hop} {}: radius", i.name);
            }
        }
    }

    /// With one public matrix per object the chain is byte-identical to the protocol before
    /// shared matrices; such a bundle is rejected under shared-matrix profiles, and a shared
    /// bundle is accepted by every verifier implementation (weighted row sums or entry by entry,
    /// evaluation or coefficient form).
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow; run with --features slow-tests")]
    fn chain_shared_matrices_switch() {
        let d = descs();
        let mut x = 0x2545_F491u64;
        let samples: Vec<u16> = (0..W * H)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 16_384) as u16
            })
            .collect();
        crate::rel::set_shared_matrices(false);
        let per_object = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        let (b, hand) = prove_chain(&per_object, &d, &secrets(&samples), &[9u8; 64], 4, ProveTweaks::default()).expect("chain proof");
        assert_eq!(proof_values_digest(&b, &hand), "7cc22f37b16e4fb3b921bb4d4530974ab56952bf88f11bee548f01d6d84390da");
        assert!(verify_chain(&per_object, &b, 1));
        crate::rel::set_shared_matrices(true);
        let shared = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        assert!(!verify_chain(&shared, &b, 1), "per-object bundle under shared profiles");
        let (bs, _) = prove_chain(&shared, &d, &secrets(&samples), &[9u8; 64], 4, ProveTweaks::default()).expect("chain proof");
        for (rows, ntt) in [(true, true), (true, false), (false, true), (false, false)] {
            crate::fold::set_shared_rows(rows);
            crate::fold::set_verifier_ntt_agg(ntt);
            assert!(verify_chain(&shared, &bs, 1), "shared bundle, rows {rows} ntt {ntt}");
            assert!(!verify_chain(&per_object, &bs, 1), "shared bundle under per-object profiles");
        }
        crate::fold::set_shared_rows(true);
        crate::fold::set_verifier_ntt_agg(true);
    }

    /// Parallel jobs (Level-0 windows of every hop, upstream hops with the summed windows, the
    /// final hop split at the tail merge) reproduce the sequential statements and decision, and
    /// reject a changed window or statement.
    #[test]
    fn chain_parallel_jobs_match_sequential() {
        let d = descs();
        let prof = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        let samples = frame();
        let (b, _) = prove_chain(&prof, &d, &secrets(&samples), &[9u8; 64], 4, ProveTweaks::default()).expect("chain proof");
        let seq = verify_chain_detailed(&prof, &b, 1).expect("sequential verification");
        let jobs = ChainJobs { prof: &prof, bundle: &b };
        for parts in [1usize, 3] {
            let windows = |hop: u32| -> Vec<u8> {
                (0..parts).flat_map(|p| encode_rqs(&jobs.window(hop, p, parts, 1).expect("window"))).collect()
            };
            let (w1, w2, w3) = (windows(1), windows(2), windows(3));
            let s1 = jobs.upstream(1, sum_encoded_rqs(&w1), 1).expect("hop 1");
            let s2 = jobs.upstream(2, sum_encoded_rqs(&w2), 1).expect("hop 2");
            assert_eq!(s1, encode_statement(&seq.statements[0]));
            assert_eq!(s2, encode_statement(&seq.statements[1]));
            assert_eq!(jobs.upstream(1, None, 1).as_ref(), Some(&s1));
            let sts = vec![s1.clone(), s2.clone()];
            let pending = jobs.final_begin(sum_encoded_rqs(&w3), 1).expect("final begin");
            assert!(pending.assumes(&sts), "terminal shapes from the profiles");
            assert!(jobs.final_finish(pending, &sts, 1), "parts {parts}");
            assert!(ChainPart::Final.run(&prof, &b, &sts, 1).is_some());
            // A changed statement or window rejects.
            let mut bad = s2.clone();
            let last = bad.len() - 1;
            bad[last] ^= 1;
            let pending = jobs.final_begin(sum_encoded_rqs(&w3), 1).expect("final begin");
            assert!(!jobs.final_finish(pending, &[s1.clone(), bad], 1));
            let mut w1_bad = sum_encoded_rqs(&w1).unwrap();
            w1_bad[0] = w1_bad[0].add(&crate::rel::rq_one());
            assert!(jobs.upstream(1, Some(w1_bad), 1).is_none_or(|s| s != s1));
        }
    }

    #[test]
    fn mt_verify_overlap_matches_single_thread() {
        let d = descs();
        let samples = frame();
        for mode in [ChainMode::Star, ChainMode::CommitAndProve] {
            let prof = ChainProfiles::derive_with_mode(W, H, &d, mode).expect("chain profiles");
            let (b, _) = prove_chain(&prof, &d, &secrets(&samples), &[11u8; 64], 4, ProveTweaks::default())
                .expect("chain proof");
            let r1 = verify_chain_detailed(&prof, &b, 1).expect("1T verify");
            let r4 = verify_chain_detailed(&prof, &b, 4).expect("4T verify");
            assert_eq!(r1.statements.len(), r4.statements.len());
            for (s1, s4) in r1.statements.iter().zip(&r4.statements) {
                assert_eq!(encode_statement(s1), encode_statement(s4));
            }
            assert_eq!(r1.tail.is_some(), r4.tail.is_some());

            // Corrupted JPEG must reject identically at 1T and 4T.
            let mut bad_jpeg = b.clone();
            let last = bad_jpeg.jpeg.len() - 1;
            bad_jpeg.jpeg[last] ^= 0xFF;
            assert!(!verify_chain(&prof, &bad_jpeg, 1));
            assert!(!verify_chain(&prof, &bad_jpeg, 4));

            // Corrupted upstream Hop 1 commitment must reject identically at 1T and 4T without
            // leaving the background JPEG decoder thread detached.
            let mut bad_h1 = b.clone();
            bad_h1.u_1[0] = bad_h1.u_1[0].add(&crate::rel::rq_one());
            assert!(!verify_chain(&prof, &bad_h1, 1));
            assert!(!verify_chain(&prof, &bad_h1, 4));
        }
    }

    #[test]
    fn chain_prefix_decode_and_profile_shapes_match_full() {
        let d = descs();
        let prof = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        let samples = frame();
        let (b, _) = prove_chain(&prof, &d, &secrets(&samples), &[13u8; 64], 4, ProveTweaks::default())
            .expect("chain proof");
        let wire = b.to_bytes_with_profile(&prof).expect("encode bundle");
        let (full_b, full_p, prefix_len) = ChainBundle::decode_with_prefix_len(&wire).expect("full decode");
        assert_eq!(prefix_len + 4 + full_b.jpeg.len(), wire.len());
        let (pfx_b, pfx_p) = ChainBundle::decode_without_jpeg(&wire[..prefix_len]).expect("prefix decode");
        assert!(pfx_b.jpeg.is_empty());
        assert!(ChainBundle::decode_without_jpeg(&wire).is_none(), "trailing jpeg bytes must reject");
        assert!(ChainBundle::decode_without_jpeg(&wire[..prefix_len - 1]).is_none(), "truncated prefix must reject");

        // Profile-derived upstream terminal shapes must match probing the upstream fold verifiers.
        let binds = chain_prelude_bindings(&full_p, &full_b).expect("prelude binds");
        assert_eq!(binds, chain_prelude_bindings(&pfx_p, &pfx_b).expect("prefix binds"));
        let (plans, ranks) = full_p.upstream_terminal_shapes().expect("profile shapes");
        for (i, hop) in (1..CHAIN_HOPS).enumerate() {
            let probe = crate::fold::probe_fold_verifier(|| {
                upstream_hop_statement(&full_p, &full_b, &binds, hop, 1, None)
            })
            .expect("probe upstream");
            let (_, _, layout, bounds) =
                crate::star_tail::terminal_shape(&probe.schedule, probe.num_vars, probe.beta_l2)
                    .expect("terminal shape");
            assert_eq!(LimbPlan::from_terminal(&layout, &bounds).unwrap(), plans[i]);
            let zt = probe.schedule.zk_terminal.as_ref().unwrap();
            assert_eq!((zt.kappa_term, zt.kappa_mu), ranks[i]);
        }

        // Prefix-decoded bundle runs Hops 1-2 identically to full bundle and rejects Hop 3.
        let full_jobs = ChainJobs { prof: &full_p, bundle: &full_b };
        let pfx_jobs = ChainJobs { prof: &pfx_p, bundle: &pfx_b };
        let w1_a = pfx_jobs.window_with_binds(&binds, None, 1, 0, 2, 1).expect("h1 w0");
        let w1_b = pfx_jobs.window_with_binds(&binds, None, 1, 1, 2, 1).expect("h1 w1");
        let w1_sum: Vec<Rq> = w1_a.iter().zip(&w1_b).map(|(x, y)| x.add(y)).collect();
        let s1 = pfx_jobs.upstream_with_binds(&binds, 1, Some(w1_sum), 1).expect("h1 up");
        let s2 = pfx_jobs.upstream_with_binds(&binds, 2, None, 1).expect("h2 up");
        assert_eq!(s1, full_jobs.upstream(1, None, 1).expect("full h1"));
        assert_eq!(s2, full_jobs.upstream(2, None, 1).expect("full h2"));
        assert!(pfx_jobs.final_begin_with_binds(&binds, None, None, 1).is_none(), "Hop 3 without JPEG must reject");

        let pre_jpeg = crate::hop3_proof::decode_canonical_baseline_jpeg(&full_b.jpeg);
        let pending = full_jobs.final_begin_with_binds(&binds, Some(&pre_jpeg), None, 1).expect("h3 begin");
        assert!(full_jobs.final_finish_with_binds(&binds, Some(&pre_jpeg), pending, &[s1, s2], 1));
    }

    fn division_chain_case(case: usize) {
        let q75 = QuantTables::from_quality(75).unwrap();
        let q50 = QuantTables::from_quality(50).unwrap();
        let h = if case == 1 || case == 3 { 64 } else { 48 };
        let tone = zkd_jpeg_core::LinearTone { gain_num_luma: 9, gain_num_chroma: 11, gain_den: 8, dc_offset_luma: 12 };
        let (hop2, hop3) = match case {
            5 => (
                ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: 64, in_height: 48, rect: McuRect::new(0, 0, 3, 2) }),
                ChainHop3Desc::Division(Hop2DivDesc::OrientTone { in_width: 48, in_height: 32, orient: zkd_jpeg_core::Orientation::Rot90, tone, q_in: q75.clone(), q_out: q50.oriented(zkd_jpeg_core::Orientation::Rot90) }),
            ),
            6 => (
                ChainHop2Desc::Division(Hop2DivDesc::OrientTone { in_width: 64, in_height: 48, orient: zkd_jpeg_core::Orientation::Transpose, tone: zkd_jpeg_core::LinearTone::identity(), q_in: q75.clone(), q_out: q75.oriented(zkd_jpeg_core::Orientation::Transpose) }),
                ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: 48, height: 64, qtables: q75.oriented(zkd_jpeg_core::Orientation::Transpose) }),
            ),
            0 => (
                ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: 64, in_height: 48, rect: McuRect::new(0, 0, 3, 2) }),
                ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: 48, height: 32, q_in: q75.clone(), q_out: q50.clone() }),
            ),
            1 => (
                ChainHop2Desc::Selection(Hop2Desc::Redact { width: 64, height: 64, boxes: vec![McuRect::new(0, 0, 1, 1)] }),
                ChainHop3Desc::Division(Hop2DivDesc::Downscale2x { in_width: 64, in_height: 64, scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT, q_in: q75.clone(), q_out: q75.clone() }),
            ),
            4 => (
                ChainHop2Desc::Division(Hop2DivDesc::Requantize { width: 64, height: 48, q_in: q75.clone(), q_out: q50.clone() }),
                ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: 64, height: 48, q_in: q50.clone(), q_out: q50.clone() }),
            ),
            3 => (
                ChainHop2Desc::Division(Hop2DivDesc::Downscale2x { in_width: 64, in_height: 64, scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT, q_in: q75.clone(), q_out: q75.clone() }),
                ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: 32, height: 32, qtables: q75.clone() }),
            ),
            _ => (
                ChainHop2Desc::Division(Hop2DivDesc::Requantize { width: 64, height: 48, q_in: q75.clone(), q_out: q50.clone() }),
                ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: 64, height: 48, qtables: q50.clone() }),
            ),
        };
        let d = ChainDescs { develop: dev_desc(), dct: DctDesc::from_quality(64, h, 75).unwrap(), hop2, hop3 };
        let p = ChainProfiles::derive(64, h, &d).expect("profiles");
        let mut x = 0x9E37_79B9u64;
        let samples: Vec<u16> = (0..64*h).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % 16_384) as u16 }).collect();
        let (b, hand) = prove_chain(&p, &d, &secrets(&samples), &[7; 64], 4, ProveTweaks::default()).expect("division chain proof");
        assert!(verify_chain(&p, &b, 4));
        let bytes = b.to_bytes().unwrap();
        let decoded = ChainBundle::from_bytes(&bytes).expect("division chain decode and verify");
        assert_eq!(decoded.to_bytes().unwrap(), bytes);
        let report = verify_chain_detailed(&p, &decoded, 4).expect("division chain report");
        let sz = chain_size(&p, &decoded, &report.statements, report.tail.as_ref()).expect("division chain size");
        assert_eq!(bytes.len() - b.non_proof_framing_bytes(), sz.total, "division chain compact proof length");
        if case == 0 {
            assert_eq!(proof_values_digest(&b, &hand), "1cdc0f8b80fc489114463f5b524ce0871912b467794a52b89d3297bdc2f28a12");
        }
        if case == 5 {
            // The published JPEG is the rotated, tone-mapped and requantized image.
            let pub_jpeg = crate::hop3_proof::decode_canonical_baseline_jpeg(&b.jpeg).unwrap();
            assert_eq!((pub_jpeg.coeffs.width, pub_jpeg.coeffs.height), (32, 48));
            let ChainHop3Desc::Division(desc) = &d.hop3 else { panic!() };
            assert_eq!(pub_jpeg.qtables, *desc.q_out());
            // Tampered orientation (same geometry) and tone reject.
            for (orient, t) in [
                (zkd_jpeg_core::Orientation::Rot270, tone),
                (zkd_jpeg_core::Orientation::Rot90, zkd_jpeg_core::LinearTone { gain_num_luma: 10, ..tone }),
            ] {
                let mut bad = b.clone();
                let ChainHop3Desc::Division(Hop2DivDesc::OrientTone { orient: o, tone: tn, .. }) = &mut bad.descs.hop3 else { panic!() };
                (*o, *tn) = (orient, t);
                assert!(!verify_chain(&p, &bad, 4), "tampered Hop 3 orientation or tone");
            }
        }
        if case == 6 {
            let mut bad = b.clone();
            let ChainHop2Desc::Division(Hop2DivDesc::OrientTone { orient, .. }) = &mut bad.descs.hop2 else { panic!() };
            *orient = zkd_jpeg_core::Orientation::Transverse;
            assert!(!verify_chain(&p, &bad, 4), "tampered Hop 2 orientation");
        }
        if case == 2 {
            let ChainHop2Desc::Division(div_desc) = &d.hop2 else { panic!() };
            let div_prof = p.hop2_div.as_ref().unwrap();
            let frame = zkd_dng_core::BayerFrame { samples: &samples, width: 64, height: h, cfa: d.develop.cfa, bits: 14 };
            let rgb = zkd_dng_core::develop(&frame, &d.develop).unwrap();
            let (input, _) = p.hop1.dct_operator(&d.dct).unwrap().encode_with_remainders(&rgb).unwrap();
            let input_commit = div_prof.in_commit.commit(&input, Some(&[0x33; 64]), 4).unwrap();
            let (output, mut rem) = div_prof.operator(div_desc).unwrap().apply_with_remainders(&input).unwrap();
            let output_commit = div_prof.out_commit.commit(&output, Some(&[0x44; 64]), 4).unwrap();
            assert!(input_commit.u == b.u_1);
            assert!(output_commit.u == b.u_2);
            let modulus = u64::from(div_desc.q_out().luma[0]);
            rem[0][0] = (rem[0][0] + 1) % modulus;
            let binds = chain_bindings(p.mode, &b.camera, &d, &b.u_1, &b.u_2, &b.digests().unwrap());
            let mut rng = Shake256Rng::from_seed(b"chain-bad-remainder", &[7; 64]);
            if let Ok(proof) = crate::hop2_div::prove_hop2_div_with_witness(
                div_prof, &binds[1], &input_commit, &input, &output_commit, &rem, div_desc,
                Some(&[0x33; 64]), Some(&[0x44; 64]), &mut rng, 4,
            ) {
                assert!(!crate::hop2_div::verify_hop2_div(div_prof, &binds[1], &b.u_1, &b.u_2, div_desc, &proof, 4));
            }
        }
        let mut bad = b.clone();
        match &mut bad.hop3 {
            ChainHop3Proof::Division(Hop3DivProof::Zk(z)) => z.u_rem[0].0[0] = z.u_rem[0].0[0].add(crate::field::F::ONE),
            _ => if let ChainHop2Proof::Division(Hop2DivProof::Zk(z)) = &mut bad.hop2 { z.u_rem[0].0[0] = z.u_rem[0].0[0].add(crate::field::F::ONE) } else { panic!() },
        }
        assert!(!verify_chain(&p, &bad, 4), "tampered remainder commitment");
        let mut bad = b.clone();
        match &mut bad.descs.hop3 {
            ChainHop3Desc::Division(Hop2DivDesc::Requantize { q_out, .. } | Hop2DivDesc::Downscale2x { q_out, .. } | Hop2DivDesc::OrientTone { q_out, .. }) => *q_out = q50.clone(),
            ChainHop3Desc::Selection(Hop3SelDesc::Identity { qtables, .. }) => *qtables = if case == 3 { q50.clone() } else { q75.clone() },
            _ => panic!(),
        }
        if case == 0 || case == 4 { if let ChainHop3Desc::Division(Hop2DivDesc::Requantize { q_out, .. }) = &mut bad.descs.hop3 { *q_out = q75; } }
        assert!(!verify_chain(&p, &bad, 4), "wrong output tables");
    }

    #[test]
    fn chain_div_crop_requant() { division_chain_case(0); }
    #[test]
    fn chain_div_redact_downscale() { division_chain_case(1); }
    #[test]
    fn chain_div_requant_sel() { division_chain_case(2); }
    #[test]
    fn chain_div_downscale_sel() { division_chain_case(3); }
    #[test]
    fn chain_div_requant_requant() { division_chain_case(4); }
    #[test]
    fn chain_div_crop_orient_tone() { division_chain_case(5); }
    #[test]
    fn chain_div_orient_sel() { division_chain_case(6); }

    #[test]
    fn chain_metadata_binding() {
        use zkd_jpeg_core::MetadataSegment;
        let d = descs();
        let prof = ChainProfiles::derive(W, H, &d).unwrap();
        let samples = frame();
        let metadata = vec![
            MetadataSegment { marker: 1, payload: b"Exif\0\0test".to_vec() },
            MetadataSegment { marker: 2, payload: b"ICC_PROFILE\0\x01\x01profile".to_vec() },
            MetadataSegment { marker: 13, payload: b"Photoshop 3.0\0iptc".to_vec() },
        ];
        let (bundle, _) = prove_chain(&prof, &d, &secrets(&samples), &[7; 64], 4,
            ProveTweaks { metadata: metadata.clone(), ..Default::default() }).unwrap();
        let decoded = crate::hop3_proof::decode_canonical_baseline_jpeg(&bundle.jpeg).unwrap();
        assert_eq!(decoded.metadata, metadata);
        assert!(verify_chain(&prof, &bundle, 4));
        let bytes = bundle.to_bytes().unwrap();
        assert!(verify_chain(&prof, &ChainBundle::from_bytes(&bytes).unwrap(), 4));
        let mut swapped = bundle.clone();
        swapped.jpeg[30] ^= 1;
        assert!(crate::hop3_proof::decode_canonical_baseline_jpeg(&swapped.jpeg).is_ok());
        assert!(!verify_chain(&prof, &swapped, 4));
    }

    #[test]
    fn chain_bundle_codec_roundtrip() {
        let d = descs();
        let prof = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        let samples = frame();
        let (bundle, _) = prove_chain(&prof, &d, &secrets(&samples), &[7u8; 64], 8, ProveTweaks::default()).expect("chain proof");
        let bytes = bundle.to_bytes().unwrap();
        // Both terminal modes are representable by each proof encoding.
        let (ChainHop2Proof::Selection(Hop2Proof::Zk(mut h2)), ChainHop3Proof::Selection(Hop3SelProof::Zk(mut h3))) = (bundle.hop2.clone(), bundle.hop3.clone()) else { panic!("expected zero-knowledge proofs") };
        std::mem::swap(&mut h2.terminal, &mut h3.terminal);
        let h2_bytes = encode_hop2(&Hop2Proof::Zk(h2)).unwrap();
        let h3_bytes = encode_hop3(&Hop3SelProof::Zk(h3)).unwrap();
        assert_eq!(encode_hop2(&decode_hop2(&h2_bytes).unwrap()).unwrap(), h2_bytes);
        assert_eq!(encode_hop3(&decode_hop3(&h3_bytes).unwrap()).unwrap(), h3_bytes);
        let decoded = ChainBundle::from_bytes(&bytes).expect("decode bundle");
        assert_eq!(decoded.to_bytes().unwrap(), bytes);
        assert!(verify_chain(&prof, &decoded, 4));
        for field in 0..4 {
            let mut bad = decoded.clone();
            match field {
                0 => bad.descs.develop.black[0] += 1,
                1 => bad.descs.develop.white -= 1,
                2 => bad.descs.develop.cfa = zkd_dng_core::CfaPhase::Bggr,
                _ => bad.descs.develop.bits -= 1,
            }
            assert!(!verify_chain(&prof, &bad, 4), "changed camera metadata field {field}");
            assert!(ChainBundle::from_bytes(&bad.to_bytes_with_profile(&prof).unwrap()).is_none());
        }
        let mut bad = decoded.clone();
        bad.camera.message.u0[0].0[0] = bad.camera.message.u0[0].0[0].add(crate::field::F::ONE);
        assert!(!bad.camera.verify(), "signature must bind the camera commitment");
        assert!(!verify_chain(&prof, &bad, 4));
        assert!(ChainBundle::from_bytes(&bad.to_bytes_with_profile(&prof).unwrap()).is_none());
        let (_, sk) = mldsa::keypair_from_seed(&[0x5c; 32]);
        let signature_on_other_u0 = bad.camera.message.sign_deterministic(&sk);
        let mut bad = decoded.clone();
        bad.camera.sig = signature_on_other_u0;
        assert!(!verify_chain(&prof, &bad, 4), "signature over another commitment");
        let mut noncanonical = decoded.clone();
        noncanonical.jpeg.splice(2..2, [0xff, 0xfe, 0, 4, b'h', b'i']);
        assert!(!verify_chain(&prof, &noncanonical, 4));
        assert!(ChainBundle::from_bytes(&noncanonical.to_bytes().unwrap()).is_none());
        for end in [0, 1, bytes.len()/2, bytes.len()-1] {
            assert!(ChainBundle::from_bytes(&bytes[..end]).is_none());
        }
        let mut bad_length = bytes.clone();
        bad_length[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(ChainBundle::from_bytes(&bad_length).is_none());
        let mut bad_message = bytes.clone();
        bad_message[8] ^= 1;
        assert!(ChainBundle::from_bytes(&bad_message).is_none());
        let mut extended=bytes;
        extended.push(0);
        assert!(ChainBundle::from_bytes(&extended).is_none());
    }

    /// The chain with the ring-negacyclic first-fold JL verifies under its own profiles only.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow; run with --features slow-tests")]
    fn three_hop_chain_64x48_ring_jl() {
        // Ring-negacyclic JL on the first fold of every hop (profile switch, dense projection).
        crate::fold::set_jl_tower(false);
        crate::fold::set_ring_jl_first_fold(true);
        let d = descs();
        let ring = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        crate::fold::set_ring_jl_first_fold(false);
        let dense = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        assert!(ring.hop2.schedule.levels[0].zk_config.as_ref().unwrap().jl_ring);
        assert!(!dense.hop2.schedule.levels[0].zk_config.as_ref().unwrap().jl_ring);
        let samples = frame();
        let sec = secrets(&samples);
        let (b, _) = prove_chain(&ring, &d, &sec, &[7u8; 64], 8, ProveTweaks::default()).expect("honest chain");
        assert!(verify_chain(&ring, &b, 4), "ring-JL bundle must verify under the ring profiles");
        assert!(!verify_chain(&dense, &b, 4), "ring-JL bundle must reject under the dense profiles");
        let bytes = b.to_bytes_with_profile(&ring).unwrap();
        crate::fold::set_ring_jl_first_fold(true);
        let decoded = ChainBundle::decode(&bytes);
        crate::fold::set_ring_jl_first_fold(false);
        assert!(decoded.is_some_and(|(b2, p2)| verify_chain(&p2, &b2, 1)), "decoded under the ring setting");
        assert!(ChainBundle::from_bytes(&bytes).is_none(), "decoded under the dense setting");
    }

    /// The chain with the block-reused committed projection on the first two folds of every hop
    /// verifies under its own profiles only.
    #[test]
    fn three_hop_chain_64x48_jl_tower() {
        crate::fold::set_jl_tower(true);
        let d = descs();
        let tower = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        crate::fold::set_jl_tower(false);
        let dense = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        for lvl in 0..2 {
            assert!(tower.hop2.schedule.levels[lvl].zk_config.as_ref().unwrap().jl_tower);
            assert!(!dense.hop2.schedule.levels[lvl].zk_config.as_ref().unwrap().jl_tower);
        }
        assert!(!tower.hop2.schedule.levels[2].zk_config.as_ref().unwrap().jl_tower);
        let samples = frame();
        let sec = secrets(&samples);
        let (b, _) = prove_chain(&tower, &d, &sec, &[7u8; 64], 8, ProveTweaks::default()).expect("honest chain");
        assert!(verify_chain(&tower, &b, 4), "tower bundle must verify under the tower profiles");
        assert!(!verify_chain(&dense, &b, 4), "tower bundle must reject under the dense profiles");
        let bytes = b.to_bytes_with_profile(&tower).unwrap();
        crate::fold::set_jl_tower(true);
        let decoded = ChainBundle::decode(&bytes);
        crate::fold::set_jl_tower(false);
        assert!(decoded.is_some_and(|(b2, p2)| verify_chain(&p2, &b2, 1)), "decoded under the tower setting");
        assert!(ChainBundle::from_bytes(&bytes).is_none(), "decoded under the dense setting");
    }

    /// Bayer 64x48 -> development + uplink DCT -> Hop 2 crop -> Hop 3 public JPEG with the
    /// Star-S2 tail; one public terminal; byte-identical bundles under a fixed seed; negative
    /// cases for a tampered upstream header, a swapped hand-off witness, a wrong digest order,
    /// a removed hop and a tampered folded first message.
    #[test]
    fn three_hop_chain_64x48_star_tail() {
        let d = descs();
        let prof = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        let samples = frame();
        let sec = secrets(&samples);
        let (b, handoff) = prove_chain(&prof, &d, &sec, &[7u8; 64], 8, ProveTweaks::default()).expect("honest chain");
        assert!(verify_chain(&prof, &b, 4), "honest three-hop bundle must verify");
        let bytes = b.to_bytes().unwrap();
        let mut hand = 0usize;
        for w in &handoff.witnesses {
            hand += w.z_s.len() + w.z_rt.len() + w.z_mu.len() + w.z_rmu.len();
        }
        eprintln!("chain bundle bytes={} handoff rings={}", bytes.len(), hand);

        // Determinism under a fixed seed (different thread count).
        let (b2, _) = prove_chain(&prof, &d, &sec, &[7u8; 64], 3, ProveTweaks::default()).unwrap();
        assert_eq!(b2.to_bytes().unwrap(), bytes, "bundle bytes must be deterministic");

        // Only the Hop 3 terminal carries responses.
        if let ChainHop3Proof::Selection(Hop3SelProof::Zk(z3)) = &b.hop3 {
            assert!(z3.terminal.folded.is_none() && !z3.terminal.z_s.is_empty());
        }
        let ChainHop2Proof::Selection(Hop2Proof::Zk(z2)) = &b.hop2 else { panic!() };
        assert!(z2.terminal.folded.is_some() && z2.terminal.z_s.is_empty());

        // Tampered upstream header.
        let mut t = b.clone();
        if let ChainHop2Proof::Selection(Hop2Proof::Zk(z)) = &mut t.hop2 {
            z.folds[0].u1[0].0[0] = z.folds[0].u1[0].0[0].add(crate::field::F::ONE);
        }
        assert!(!verify_chain(&prof, &t, 4), "tampered Hop 2 header must reject");
        let mut t = b.clone();
        {
            let z = t.hop1.body.zk.as_mut().unwrap();
            let f = z.terminal.folded.as_mut().unwrap();
            f.v_mu.0[0] = f.v_mu.0[0].add(crate::field::F::ONE);
        }
        assert!(!verify_chain(&prof, &t, 4), "tampered folded first message must reject");
        // Hop 1's DCT block and the coefficient commitment are bound to the chain.
        let mut t1 = b.clone();
        t1.hop1.dct.as_mut().unwrap().v_out[0].0[0] = t1.hop1.dct.as_ref().unwrap().v_out[0].0[0].add(crate::field::F::ONE);
        assert!(!verify_chain(&prof, &t1, 4), "tampered Hop 1 DCT block must reject");
        let mut t2 = b.clone();
        t2.u_1[0].0[0] = t2.u_1[0].0[0].add(crate::field::F::ONE);
        assert!(!verify_chain(&prof, &t2, 4), "other coefficient commitment must reject");

        // A verifier key (full, partial, empty) gives the same outcomes and statements.
        let full = ChainVerifierKey::build(&prof, &b, usize::MAX / 2, 4).expect("key from an honest bundle");
        assert_eq!(full.bytes, full.full_bytes(), "an unbounded key holds every matrix");
        let part = ChainVerifierKey::build(&prof, &b, full.bytes / 3, 1).unwrap();
        assert!(part.bytes <= full.bytes / 3 && part.bytes > 0);
        let plain = verify_chain_detailed(&prof, &b, 4).unwrap();
        for key in [&full, &part, &ChainVerifierKey::default()] {
            let r = verify_chain_detailed_with_key(&prof, &b, 2, Some(key)).expect("honest bundle with a key");
            assert!(r.statements == plain.statements);
            assert!(verify_chain_detailed_with_key(&prof, &t, 2, Some(key)).is_none(), "tampered bundle with a key");
        }
        assert!(ChainVerifierKey::build(&prof, &t, 1 << 20, 1).is_none());

        // Swapped hand-off witness: the native check fails, and a forced proof is rejected.
        let dig = b.digests().unwrap();
        let binds = chain_bindings(prof.mode, &b.camera, &b.descs, &b.u_1, &b.u_2, &dig);
        let view = UpstreamView {
            camera: &b.camera,
            descs: &b.descs,
            hop1: &b.hop1,
            u_1: &b.u_1,
            hop2: Some((&b.hop2, &b.u_2)),
        };
        let sts = upstream_statements(&prof, &view, &binds, None, 4, None).unwrap();
        let mut sw = handoff.witnesses.clone();
        sw.swap(0, 1);
        let (tail, _) = prof.tail_for(&sts).unwrap();
        assert!(TailMergeProver { shape: &tail.shape, statements: &sts, witnesses: &handoff.witnesses }.check_handoffs(4));
        assert!(!TailMergeProver { shape: &tail.shape, statements: &sts, witnesses: &sw }.check_handoffs(4));
        assert!(upstream_statements(&prof, &view, &binds, Some(&sw), 4, None).is_none());
        let bad_sw = prove_chain(&prof, &d, &sec, &[7u8; 64], 8, ProveTweaks { swap_handoff: true, ..Default::default() });
        assert!(bad_sw.is_err() || !verify_chain(&prof, &bad_sw.unwrap().0, 4), "swapped hand-off must reject");

        // Wrong digest order in Hop 3's binding.
        let (bad_ord, _) =
            prove_chain(&prof, &d, &sec, &[7u8; 64], 8, ProveTweaks { reverse_digests: true, ..Default::default() })
                .unwrap();
        assert!(!verify_chain(&prof, &bad_ord, 4), "wrong digest order must reject");

        // Masked responses of another Hop 2 proof with the same shape: the merged rows fail.
        let bad_f = prove_chain(&prof, &d, &sec, &[7u8; 64], 8, ProveTweaks { foreign_hop2_witness: true, ..Default::default() });
        assert!(bad_f.is_err() || !verify_chain(&prof, &bad_f.unwrap().0, 4), "foreign hand-off witness must reject");

        // Size accounting.
        let (tail0, _) = prof.tail_for(&sts).unwrap();
        let sz = chain_size(&prof, &b, &sts, Some(&tail0)).unwrap();
        assert_eq!(sz.handoff, sz.handoff_hop1 + sz.handoff_hop2);
        assert_eq!(bytes.len() - b.non_proof_framing_bytes(), sz.total);
        eprintln!("{sz:?}");
        let ChainHop3Proof::Selection(Hop3SelProof::Zk(z3)) = &b.hop3 else { panic!() };
        let (tl, tb) = tail0.terminal_shape().unwrap();
        let _ = tl;
        let zt = tail0.schedule.zk_terminal.as_ref().unwrap();
        let jl = crate::jl::BimodalJlParams::try_new(tail0.schedule.levels.last().unwrap().beta_out, zt.jl_gamma_num, zt.jl_gamma_den).unwrap();
        assert_eq!(z3.terminal.serialized_bytes(&jl, &tb), sz.terminal);
        assert!(tail0.nowrap_checks().unwrap().iter().all(|c| c.ok()));

        // Removed hop: Hop 3 checked against Hop 1 alone (input u_1, one upstream terminal).
        let view1 = UpstreamView { hop2: None, ..view };
        let sts1 = upstream_statements(&prof, &view1, &binds, None, 4, None).unwrap();
        let (tail1, star1) = prof.tail_for(&sts1).unwrap();
        let (ChainHop3Desc::Selection(d), ChainHop3Proof::Selection(p)) = (&b.descs.hop3, &b.hop3) else { panic!() };
        let ok = TailMergeVerifier { shape: &tail1.shape, statements: &sts1 }.with_hook(|hook| {
            crate::hop3_proof::verify_hop3_sel_with_merge(&star1, &binds[2], &b.u_1, d, &b.jpeg, p, 4, Some(hook))
        });
        assert!(!ok, "a chain with Hop 2 removed must reject");
    }

    /// Parallel Hop 1 output witness (`DevelopOp::witness` + table lookup) matches
    /// `zkd_dng_core::develop` under `DevelopOp::out_index` across crop, overlapping redaction
    /// boxes, and partial MCUs, and `encode_mcu_major_packed_par` matches `encode_with_remainders`
    /// and `HopCommitProfile::planes_encode`.
    #[test]
    fn hop1_output_witness_matches_reference_geometries() {
        use crate::dct_proof::DctOp;
        use crate::develop::DevelopOp;
        use zkd_dng_core::{compile, BayerFrame, CropRect, RedactionBox, Table};

        let base = dev_desc();
        let kernels = compile(&base).unwrap();
        let tbl = Table::build(&base, &kernels).unwrap();
        let fill_a = [
            tbl.entries[tbl.size() / 8],
            tbl.entries[tbl.size() / 2],
            tbl.entries[tbl.size() * 7 / 8],
        ];
        let fill_b = [
            tbl.entries[tbl.size() * 3 / 4],
            tbl.entries[tbl.size() / 4],
            tbl.entries[0],
        ];

        let mut cropped = dev_desc();
        cropped.crop = Some(CropRect { x: 8, y: 4, width: 64, height: 48 });

        let mut redacted = dev_desc();
        redacted.cfa = CfaPhase::Grbg;
        redacted.redactions = vec![
            RedactionBox { x: 4, y: 6, width: 28, height: 22, fill: fill_a },
            RedactionBox { x: 20, y: 14, width: 30, height: 26, fill: fill_b },
        ];

        let mut partial_mcu = dev_desc();
        partial_mcu.cfa = CfaPhase::Gbrg;
        partial_mcu.crop = Some(CropRect { x: 6, y: 2, width: 74, height: 58 });
        partial_mcu.redactions = vec![RedactionBox { x: 10, y: 12, width: 25, height: 19, fill: fill_a }];

        let cases = [
            (96usize, 72usize, cropped, true),
            (80, 64, redacted, true),
            (90, 70, partial_mcu, false),
        ];

        for (ci, (fw, fh, desc, whole_mcu)) in cases.iter().enumerate() {
            let cam = DevelopCamera::derived(*fw, *fh, 12, 5, true);
            let op = DevelopOp::new(desc, *fw, *fh, &cam.profile.params).unwrap();
            let mut x = 0xD1B5_4A32_D192_ED03u64 ^ (ci as u64);
            let samples: Vec<u16> = (0..fw * fh)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 16_384) as u16
                })
                .collect();
            let bf = BayerFrame { samples: &samples, width: *fw, height: *fh, cfa: desc.cfa, bits: 14 };
            let rgb = zkd_dng_core::develop(&bf, desc).unwrap();

            for th in [1usize, 4, 16] {
                let (_, _, w1, mult) =
                    crate::develop_proof::compute_develop_witness(&op, &samples, th).unwrap();
                assert_eq!(w1.len(), rgb.len());
                assert_eq!(mult.iter().sum::<u64>(), w1.len() as u64);
                for oy in 0..op.out_h {
                    for ox in 0..op.out_w {
                        for c in 0..3 {
                            assert_eq!(
                                w1[op.out_index(ox, oy, c)],
                                rgb[(oy * op.out_w + ox) * 3 + c],
                                "case={ci} th={th} pixel=({ox},{oy},{c})"
                            );
                        }
                    }
                }
                if *whole_mcu {
                    let dct = DctDesc::from_quality(op.out_w, op.out_h, 75).unwrap();
                    let out_cp = HopCommitProfile::derive(op.out_w, op.out_h, true).unwrap();
                    let dop = DctOp::with_output(&dct, &out_cp).unwrap();
                    let (c_ref, rem_ref) = dop.encode_with_remainders(&rgb).unwrap();
                    let (rem_planes_ref, _) = dop
                        .pack_remainders(&rem_ref, 64, dop.num_blocks.div_ceil(64), th)
                        .unwrap();
                    let (c_par, rem_planes_par) = dop.encode_mcu_major_packed_par(&w1, th).unwrap();
                    assert_eq!(c_par, c_ref, "case={ci} th={th} DCT coeffs");
                    assert_eq!(rem_planes_par, rem_planes_ref, "case={ci} th={th} DCT rem planes");
                    let u1 = out_cp.commit(&c_par, Some(&[0x33; 64]), th).unwrap();
                    assert!(out_cp.planes_encode(&c_par, &u1.packed_planes, th).unwrap());
                    let mut bad = c_par.clone();
                    bad.blocks[0][0] = if bad.blocks[0][0] == 0 { 1 } else { 0 };
                    assert!(!out_cp.planes_encode(&bad, &u1.packed_planes, th).unwrap());
                }
            }
        }
    }

    /// Compact bundle wire codec matches `chain_size(..).total` on the proof part (excluding
    /// `non_proof_framing_bytes`), round-trips cleanly, splits hand-off into Hop 1 and Hop 2, and
    /// rejects corrupted or non-canonical encodings during decoding.
    #[test]
    fn chain_compact_wire_size_and_canonical_rejection() {
        let d = descs();
        let prof = ChainProfiles::derive(W, H, &d).expect("chain profiles");
        let samples = frame();
        let (b, _) = prove_chain(&prof, &d, &secrets(&samples), &[7u8; 64], 4, ProveTweaks::default())
            .expect("honest star chain");
        let report = verify_chain_detailed(&prof, &b, 4).expect("verify star chain");
        let tail = report.tail.as_ref().expect("star tail");
        let sz = chain_size(&prof, &b, &report.statements, Some(tail)).expect("chain size");

        // Split hand-off fields sum to total hand-off and match each upstream terminal individually.
        let z0 = folded_terminal_sizes(
            &report.statements[0].params,
            report.statements[0].layout.n_in,
            report.statements[0].beta_in,
        )
        .unwrap()
        .2;
        let z2 = folded_terminal_sizes(
            &report.statements[1].params,
            report.statements[1].layout.n_in,
            report.statements[1].beta_in,
        )
        .unwrap()
        .2;
        assert_eq!(sz.handoff_hop1, z0);
        assert_eq!(sz.handoff_hop2, z2);
        assert_eq!(sz.handoff, z0 + z2);
        assert!(sz.handoff_hop1 > 0 && sz.handoff_hop2 > 0);

        // (a) Serialized proof part length == chain_size(..).total byte-for-byte.
        let bytes = b.to_bytes().expect("compact encode");
        assert_eq!(bytes, b.to_bytes_with_profile(&prof).unwrap());
        let proof_part_len = bytes.len() - b.non_proof_framing_bytes();
        assert_eq!(proof_part_len, sz.total, "compact proof part must equal chain_size.total");

        // (b) Round-trip.
        let (decoded, decoded_prof) = ChainBundle::decode(&bytes).expect("decode compact bundle");
        assert_eq!(decoded_prof.mode, ChainMode::Star);
        assert!(verify_chain(&decoded_prof, &decoded, 4));
        assert_eq!(decoded.to_bytes_with_profile(&decoded_prof).unwrap(), bytes);

        // (c) Corrupted and non-canonical encodings rejected by `ChainBundle::decode`.
        let desc_len = b.encoded_descriptors().len();
        let mode_off = sz.camera;
        let proof_off = sz.camera + 1 + 4 + desc_len;

        // 1. Invalid mode tag.
        for bad_tag in [2u8, 255u8] {
            let mut bad = bytes.clone();
            bad[mode_off] = bad_tag;
            assert!(ChainBundle::decode(&bad).is_none(), "invalid mode tag {bad_tag} must reject");
        }

        // 2. Non-canonical Rq limb (>= P) inside u_1.
        let u1_off = proof_off + sz.hop1;
        let mut bad_limb = bytes.clone();
        bad_limb[u1_off..u1_off + 8].copy_from_slice(&crate::field::P.to_le_bytes());
        assert!(ChainBundle::decode(&bad_limb).is_none(), "non-canonical Rq limb >= P must reject");

        // 3. Out-of-range packed signed value in Hop 1 folded terminal's `p_jl`:
        //    overwrite the first B-bit entry with 0, which decodes to -2^(B-1) < -b_p_inf.
        let st0 = &report.statements[0];
        let fold0 = folded_terminal_sizes(&st0.params, st0.layout.n_in, st0.beta_in).unwrap().1;
        let hop1_term_off = proof_off + sz.hop1 - fold0;
        let hop1_pjl_off = hop1_term_off + 3 * st0.params.kappa_term * D * 8;
        let jl0 = crate::jl::BimodalJlParams::try_new(
            st0.beta_in,
            st0.params.jl_gamma_num,
            st0.params.jl_gamma_den,
        )
        .unwrap();
        let b_pjl = crate::codec::signed_bit_width(jl0.b_p_inf);
        assert!(jl0.b_p_inf < (1u64 << (b_pjl - 1)), "cap leaves sentinel code 0 out of range");
        let mut bad_pjl = bytes.clone();
        for bit in 0..b_pjl {
            bad_pjl[hop1_pjl_off + bit / 8] &= !(1u8 << (bit % 8));
        }
        assert!(ChainBundle::decode(&bad_pjl).is_none(), "out-of-range p_jl must reject");

        // 4. Out-of-range packed signed value in Hop 3 public terminal's `z_s`:
        //    clear the first B-bit entry to 0 -> -2^(B-1) < -b_inf_s.
        let (tl3, tb3) = tail.terminal_shape().unwrap();
        let zt3 = tail.schedule.zk_terminal.as_ref().unwrap();
        let hop3_term_off = proof_off + sz.hop1 + sz.hop1_commitments + sz.hop2 + sz.u_2
            + sz.hop3_root + sz.hop3_folds_1_5 + sz.tail_folds_6_7;
        let z_s_bytes = crate::codec::signed_packed_bytes(tl3.m_term * D, tb3.b_inf_s).unwrap();
        let z_rt_bytes = crate::codec::signed_packed_bytes(tl3.m_bt * D, tb3.b_inf_rt).unwrap();
        let z_mu_bytes = crate::codec::signed_packed_bytes(tl3.mu_hat_len * D, tb3.b_inf_mu).unwrap();
        let z_rmu_bytes = crate::codec::signed_packed_bytes(tl3.m_bmu * D, tb3.b_inf_rmu).unwrap();
        let tail_resp_bytes = z_s_bytes + z_rt_bytes + D + z_mu_bytes + z_rmu_bytes;
        let z_s_off = hop3_term_off + sz.terminal - tail_resp_bytes;
        let c_off = z_s_off - 3 * D;
        let b_zs = crate::codec::signed_bit_width(tb3.b_inf_s);
        assert!(tb3.b_inf_s < (1u64 << (b_zs - 1)), "z_s cap leaves sentinel code 0 out of range");
        let mut bad_zs = bytes.clone();
        for bit in 0..b_zs {
            bad_zs[z_s_off + bit / 8] &= !(1u8 << (bit % 8));
        }
        assert!(ChainBundle::decode(&bad_zs).is_none(), "out-of-range z_s must reject");

        // 5. Non-certified challenge coefficient (`3`) in Hop 3 terminal `c[0]`.
        let mut bad_chal = bytes.clone();
        bad_chal[c_off] = 3u8;
        assert!(ChainBundle::decode(&bad_chal).is_none(), "non-certified challenge must reject");

        // 6. Truncated and trailing-byte buffers.
        assert!(ChainBundle::decode(&bytes[..bytes.len() - 1]).is_none());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(ChainBundle::decode(&extra).is_none());
        let _ = zt3;
    }

    /// Three-terminal commit-and-prove chain (`ChainMode::CommitAndProve`) on 64x48: proves and
    /// verifies with independent public terminals and zero hand-off, matches `chain_size` against
    /// the compact serialized length, enforces domain separation from `Star`, and rejects tampered
    /// Hop 1, Hop 2, and Hop 3 proofs.
    #[test]
    fn three_hop_chain_64x48_commit_and_prove() {
        let d = descs();
        let prof = ChainProfiles::derive_with_mode(W, H, &d, ChainMode::CommitAndProve)
            .expect("commit-and-prove profiles");
        let star_prof = ChainProfiles::derive_with_mode(W, H, &d, ChainMode::Star)
            .expect("star profiles");
        let samples = frame();
        let sec = secrets(&samples);

        let (b, handoff) = prove_chain(&prof, &d, &sec, &[7u8; 64], 4, ProveTweaks::default())
            .expect("commit-and-prove chain");
        assert!(handoff.witnesses.is_empty(), "CommitAndProve has no private hand-off");
        assert_eq!(b.mode(), Some(ChainMode::CommitAndProve));

        // All three hops carry full public terminals.
        let z1 = b.hop1.body.zk.as_ref().unwrap();
        assert!(z1.terminal.folded.is_none() && !z1.terminal.z_s.is_empty());
        let ChainHop2Proof::Selection(Hop2Proof::Zk(z2)) = &b.hop2 else { panic!() };
        assert!(z2.terminal.folded.is_none() && !z2.terminal.z_s.is_empty());
        let ChainHop3Proof::Selection(Hop3SelProof::Zk(z3)) = &b.hop3 else { panic!() };
        assert!(z3.terminal.folded.is_none() && !z3.terminal.z_s.is_empty());
        assert_eq!(z3.folds.len(), prof.hop3.schedule.levels.len());

        // Verification and detailed report.
        let rep = verify_chain_detailed(&prof, &b, 4).expect("CommitAndProve bundle must verify");
        assert!(rep.tail.is_none() && rep.statements.is_empty());

        // Determinism across thread counts.
        let (b_1t, _) = prove_chain(&prof, &d, &sec, &[7u8; 64], 1, ProveTweaks::default()).unwrap();
        let bytes = b.to_bytes().expect("compact encode CommitAndProve");
        assert_eq!(b_1t.to_bytes().unwrap(), bytes, "CommitAndProve must be deterministic across threads");

        // Size function matches serialized proof-part length byte-for-byte.
        let sz = chain_size(&prof, &b, &rep.statements, rep.tail.as_ref()).expect("CommitAndProve size");
        assert_eq!(sz.tail_folds_6_7, 0);
        assert_eq!(sz.handoff, 0);
        assert_eq!(sz.handoff_hop1, 0);
        assert_eq!(sz.handoff_hop2, 0);
        assert_eq!(bytes.len() - b.non_proof_framing_bytes(), sz.total);

        // Round-trip through compact wire format.
        let (dec, dec_prof) = ChainBundle::decode(&bytes).expect("decode CommitAndProve");
        assert_eq!(dec_prof.mode, ChainMode::CommitAndProve);
        assert!(verify_chain(&dec_prof, &dec, 4));
        assert!(ChainBundle::from_bytes(&bytes).is_some());

        // Tampered Hop 1, Hop 2, and Hop 3 proofs must each reject.
        let mut bad1 = b.clone();
        bad1.hop1.body.zk.as_mut().unwrap().folds[0].u1[0].0[0] =
            bad1.hop1.body.zk.as_ref().unwrap().folds[0].u1[0].0[0].add(crate::field::F::ONE);
        assert!(!verify_chain(&prof, &bad1, 4), "tampered Hop 1 proof must reject");

        let mut bad2 = b.clone();
        if let ChainHop2Proof::Selection(Hop2Proof::Zk(z)) = &mut bad2.hop2 {
            z.folds[0].u1[0].0[0] = z.folds[0].u1[0].0[0].add(crate::field::F::ONE);
        }
        assert!(!verify_chain(&prof, &bad2, 4), "tampered Hop 2 proof must reject");

        let mut bad3 = b.clone();
        if let ChainHop3Proof::Selection(Hop3SelProof::Zk(z)) = &mut bad3.hop3 {
            z.folds[0].u1[0].0[0] = z.folds[0].u1[0].0[0].add(crate::field::F::ONE);
        }
        assert!(!verify_chain(&prof, &bad3, 4), "tampered Hop 3 proof must reject");

        // Domain separation between Star and CommitAndProve bindings and cross-mode rejection.
        let dig = b.digests().unwrap();
        let b_star_binds = chain_bindings(ChainMode::Star, &b.camera, &b.descs, &b.u_1, &b.u_2, &dig);
        let b_cp_binds = chain_bindings(ChainMode::CommitAndProve, &b.camera, &b.descs, &b.u_1, &b.u_2, &dig);
        for hop in 0..3 {
            assert_ne!(b_star_binds[hop], b_cp_binds[hop], "hop {} bindings must be domain-separated", hop + 1);
        }
        assert!(!verify_chain(&star_prof, &b, 4), "CommitAndProve bundle must reject under Star profiles");
        let (b_star, _) = prove_chain(&star_prof, &d, &sec, &[7u8; 64], 4, ProveTweaks::default()).unwrap();
        assert!(!verify_chain(&prof, &b_star, 4), "Star bundle must reject under CommitAndProve profiles");

        // Division Hop 3 (requantize q75 -> q50) in CommitAndProve mode.
        let q75 = QuantTables::from_quality(75).unwrap();
        let q50 = QuantTables::from_quality(50).unwrap();
        let d_div = ChainDescs {
            develop: dev_desc(),
            dct: DctDesc::from_quality(W, H, 75).unwrap(),
            hop2: ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: W, in_height: H, rect: McuRect::new(0, 0, 3, 2) }),
            hop3: ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: 48, height: 32, q_in: q75, q_out: q50 }),
        };
        let p_div = ChainProfiles::derive_with_mode(W, H, &d_div, ChainMode::CommitAndProve)
            .expect("CommitAndProve division profiles");
        let (b_div, h_div) = prove_chain(&p_div, &d_div, &sec, &[7u8; 64], 4, ProveTweaks::default())
            .expect("CommitAndProve division chain");
        assert!(h_div.witnesses.is_empty());
        let rep_div = verify_chain_detailed(&p_div, &b_div, 4).expect("verify CommitAndProve division");
        let sz_div = chain_size(&p_div, &b_div, &rep_div.statements, rep_div.tail.as_ref()).unwrap();
        let bytes_div = b_div.to_bytes().unwrap();
        assert_eq!(bytes_div.len() - b_div.non_proof_framing_bytes(), sz_div.total);
        assert!(ChainBundle::from_bytes(&bytes_div).is_some());
    }
}
