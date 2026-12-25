//! Zero-knowledge fractional-sum GKR and the GKR-LogUp lookup argument.
//!
//! # Statement
//!
//! For hidden image keys `x_y`, hidden image values `w_y` (`y < M`), a public table
//! `T[0..N)` and hidden multiplicities `m_t`, the argument shows
//!
//! `sum_{y < M} 1 / (gamma - x_y - eta * w_y) == sum_{t < N} m_t / (gamma - t - eta * T[t])`
//!
//! for verifier challenges `(gamma, eta)` squeezed after every witness vector and every mask
//! has been committed. Both sides are fractional-sum trees (the image tree is padded on the right
//! with `0 / 1` leaves) reduced by a layered GKR protocol.
//!
//! # Hiding
//!
//! Every value that depends on the witness is either one-time padded or masked:
//! - roots and child evaluations are sent as Schnorr responses `z = delta + chi * v`, where the
//!   pads `delta` were committed before `(gamma, eta)`;
//! - each layer sum-check is Libra-masked by a committed [`CubicUniSumMask4`] and carries the
//!   parent pads as a constant term;
//! - the products of a layer (`p_L q_R`, `p_R q_L`, `q_L q_R`) and the root cross product are
//!   proved by Schnorr product tuples `(C_0, C_1)` whose committed masks `(mu_0, mu_1)` make the
//!   first messages uniform.
//!
//! The verifier performs no witness-dependent equality check itself. It returns
//! [`LinearClaim`]s over the committed mask vector and over multilinear evaluations of the
//! committed witness vectors. The caller must discharge all of them with a hiding
//! commit-and-prove system ([`HidingCommitment`]); the leaf evaluations are never revealed.
//!
//! # Transcript order
//!
//! The caller absorbs all commitments first. [`prove_zk_lookup`] and [`verify_zk_lookup`] then:
//! 1. squeeze `(gamma, eta)` under [`GAMMA_ETA_LABEL`];
//! 2. absorb the root tuple `(C_0, C_1)`, squeeze nonzero `chi_root` ([`ROOT_CHI_LABEL`]), absorb
//!    the four padded roots `(P_img, Q_img, P_tab, Q_tab)`;
//! 3. for the image tree and then the table tree, for each layer from the root (parent dimension
//!    `d = 0`) to the leaves (`d = ell - 1`): squeeze `alpha` ([`ALPHA_LABEL`]); if `d > 0`,
//!    absorb the mask sum `G`, squeeze nonzero `rho` ([`RHO_LABEL`]) and run `d` cubic rounds
//!    (absorb `[h(0), h(1), h(2), h(3)]`, squeeze a coordinate under [`ROUND_LABEL`]); absorb the
//!    three tuples `(C_0, C_1)`; squeeze nonzero `chi` ([`CHI_LABEL`]); absorb the four padded
//!    children `(p_L, p_R, q_L, q_R)`; squeeze the child coordinate `beta` ([`CHILD_LABEL`]).

use crate::fext::Fq4;
use crate::sumcheck_ext::{eval_deg3_ext, sample_fq4_from_rng, CubicUniSumMask4, Transcript};
use crate::zk::ZkRng;

/// Label of the joint LogUp challenge `(gamma, eta)`.
pub const GAMMA_ETA_LABEL: &[u8] = b"zkdrk-gkr-gamma-eta";
/// Label of the root-equality Schnorr challenge.
pub const ROOT_CHI_LABEL: &[u8] = b"zkdrk-gkr-root-chi";
/// Label of the per-layer numerator/denominator combiner.
pub const ALPHA_LABEL: &[u8] = b"zkdrk-gkr-alpha";
/// Label of the per-layer Libra mask blending challenge.
pub const RHO_LABEL: &[u8] = b"zkdrk-gkr-rho";
/// Label of a sum-check round coordinate.
pub const ROUND_LABEL: &[u8] = b"zkdrk-gkr-round";
/// Label of the per-layer Schnorr product challenge.
pub const CHI_LABEL: &[u8] = b"zkdrk-gkr-chi";
/// Label of the child interpolation coordinate.
pub const CHILD_LABEL: &[u8] = b"zkdrk-gkr-child";

/// Largest supported image tree depth (`M <= 2^27`).
pub const MAX_IMAGE_VARS: usize = 27;
/// Largest supported table tree depth (`N <= 2^20`).
pub const MAX_TABLE_VARS: usize = 20;

/// Bytes of one serialized extension-field element.
pub const FQ4_BYTES: usize = 32;

/// A fraction represented without computing an inverse.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fraction {
    pub numerator: Fq4,
    pub denominator: Fq4,
}

impl Fraction {
    /// The fraction zero, also used for padding.
    pub const ZERO: Self = Self {
        numerator: Fq4::ZERO,
        denominator: Fq4::ONE,
    };

    /// Combine two fractions. This remains meaningful when a denominator is zero.
    pub fn combine(self, rhs: Self) -> Self {
        Self {
            numerator: self.numerator * rhs.denominator + rhs.numerator * self.denominator,
            denominator: self.denominator * rhs.denominator,
        }
    }
}

/// Compute the root of an ordered fractional-sum tree, padding on the right
/// with zero fractions. Uses logarithmic working memory and no inversions.
///
/// The input iterator must yield exactly `len` fractions. Returns `None` if
/// the length is zero, cannot be padded to a power of two, or does not match.
pub fn fraction_root<I: IntoIterator<Item = Fraction>>(leaves: I, len: usize) -> Option<Fraction> {
    let padded = len.checked_next_power_of_two()?;
    if len == 0 {
        return None;
    }
    let mut iter = leaves.into_iter();
    let mut stack: Vec<Option<Fraction>> = vec![None; padded.trailing_zeros() as usize + 1];
    for i in 0..padded {
        let mut node = if i < len {
            iter.next()?
        } else {
            Fraction::ZERO
        };
        let mut level = 0;
        while let Some(left) = stack[level].take() {
            node = left.combine(node);
            level += 1;
        }
        stack[level] = Some(node);
    }
    if iter.next().is_some() {
        return None;
    }
    stack.last().copied().flatten()
}

/// Encode a multiplicity into three unsigned base-512 limbs.
///
/// This is an encoding, not a range proof. Values at least 512^3 are rejected.
pub fn encode_multiplicity(value: u64) -> Option<[u16; 3]> {
    if value >= (1 << 27) {
        return None;
    }
    Some([
        (value & 511) as u16,
        ((value >> 9) & 511) as u16,
        (value >> 18) as u16,
    ])
}

fn lerp(a: Fq4, b: Fq4, r: Fq4) -> Fq4 {
    a + r * (b - a)
}

fn eq_eval(a: &[Fq4], b: &[Fq4]) -> Fq4 {
    a.iter().zip(b).fold(Fq4::ONE, |v, (&x, &y)| {
        v * ((Fq4::ONE - x) * (Fq4::ONE - y) + x * y)
    })
}

fn eq_table(point: &[Fq4]) -> Vec<Fq4> {
    let mut table = Vec::with_capacity(1usize << point.len());
    table.push(Fq4::ONE);
    for &r in point.iter().rev() {
        let len = table.len();
        table.resize(2 * len, Fq4::ZERO);
        for i in (0..len).rev() {
            let v = table[i];
            let vr = v * r;
            table[2 * i] = v - vr;
            table[2 * i + 1] = vr;
        }
    }
    table
}

fn pow2(k: usize) -> Fq4 {
    Fq4::from_u64(1u64 << k)
}

/// Maximum constant-value run count evaluated via [`mle_eval_runs`] before falling back to dense
/// `eq_table` evaluation. Any monotone 8-bit table (`0..=255`) has at most 256 runs.
const MLE_MAX_RUNS: usize = 512;

/// Minimum slice length for attempting constant-run MLE evaluation.
const MLE_RUN_MIN_LEN: usize = 64;

#[inline]
fn prefix_eval_precomp(len: usize, point: &[Fq4], omz: &[Fq4]) -> Fq4 {
    let ell = point.len();
    if len == 0 {
        return Fq4::ZERO;
    }
    if ell < usize::BITS as usize && len >= (1usize << ell) {
        return Fq4::ONE;
    }
    let tz = len.trailing_zeros() as usize;
    let mut acc = Fq4::ZERO;
    let mut above = Fq4::ONE;
    for i in (tz + 1..ell).rev() {
        if (len >> i) & 1 == 1 {
            acc = acc + above * omz[i];
            above = above * point[i];
        } else {
            above = above * omz[i];
        }
    }
    acc + above * omz[tz]
}

/// Evaluate `mle_eval(values, point)` over constant-value runs `[a, b)` when `values` decomposes
/// into at most [`MLE_MAX_RUNS`] runs, returning `None` if `values` has more runs.
fn mle_eval_runs(values: &[Fq4], point: &[Fq4]) -> Option<Fq4> {
    let n = values.len();
    if n == 0 {
        return Some(Fq4::ZERO);
    }
    let mut runs = [(0usize, Fq4::ZERO); MLE_MAX_RUNS];
    let mut run_cnt = 0usize;
    let mut start = 0usize;
    while start < n {
        if run_cnt == MLE_MAX_RUNS {
            return None;
        }
        let cur = values[start];
        let c0 = cur.c0.c0.0;
        let rest = &values[start + 1..];
        let adv = rest
            .iter()
            .position(|v| v.c0.c0.0 != c0 || *v != cur)
            .unwrap_or(rest.len());
        let end = start + 1 + adv;
        runs[run_cnt] = (end, cur);
        run_cnt += 1;
        start = end;
    }

    let ell = point.len();
    let mut omz = [Fq4::ZERO; usize::BITS as usize];
    for (i, &zi) in point.iter().enumerate() {
        omz[i] = Fq4::ONE - zi;
    }

    let mut small_acc = crate::fext::Fq4Acc::ZERO;
    let mut ext_acc = <Fq4 as crate::fext::ExtField>::ProdAcc::default();
    let mut has_ext = false;
    let mut cached_pref: Option<(usize, Fq4)> = Some((0, Fq4::ZERO));
    let mut a = 0usize;
    for &(b, v) in &runs[..run_cnt] {
        if !v.is_zero() {
            let pa = match cached_pref {
                Some((pos, val)) if pos == a => val,
                _ => prefix_eval_precomp(a, point, &omz[..ell]),
            };
            let pb = prefix_eval_precomp(b, point, &omz[..ell]);
            cached_pref = Some((b, pb));
            let w = pb - pa;
            if v.c0.c1.0 == 0 && v.c1.c0.0 == 0 && v.c1.c1.0 == 0 && v.c0.c0.0 < (1 << 20) {
                small_acc.mac_small(w, v.c0.c0.0);
            } else {
                crate::fext::ExtProdAcc::mac(&mut ext_acc, v, w);
                has_ext = true;
            }
        }
        a = b;
    }
    let res = small_acc.reduce();
    Some(if has_ext {
        res + crate::fext::ExtProdAcc::reduce(ext_acc)
    } else {
        res
    })
}

fn mle_eval_dense(values: &[Fq4], point: &[Fq4]) -> Fq4 {
    if values.is_empty() {
        return Fq4::ZERO;
    }
    let weights = eq_table(point);
    let mut acc = <Fq4 as crate::fext::ExtField>::ProdAcc::default();
    for (&v, &w) in values.iter().zip(&weights) {
        crate::fext::ExtProdAcc::mac(&mut acc, v, w);
    }
    crate::fext::ExtProdAcc::reduce(acc)
}

/// Multilinear extension of `values`, zero-padded to `2^point.len()` entries, at `point`
/// (coordinates in least-significant-bit-first order). Returns `None` if `values` is too long.
pub fn mle_eval(values: &[Fq4], point: &[Fq4]) -> Option<Fq4> {
    if point.len() >= usize::BITS as usize || values.len() > (1usize << point.len()) {
        return None;
    }
    if values.len() >= MLE_RUN_MIN_LEN {
        if let Some(v) = mle_eval_runs(values, point) {
            return Some(v);
        }
    }
    Some(mle_eval_dense(values, point))
}

/// Multilinear extension of the indicator `[y < len]` over `{0,1}^point.len()` in `O(ell)`.
pub fn prefix_indicator_eval(len: usize, point: &[Fq4]) -> Fq4 {
    let ell = point.len();
    if len == 0 {
        return Fq4::ZERO;
    }
    if ell < usize::BITS as usize && len >= (1usize << ell) {
        return Fq4::ONE;
    }
    // Sum over the most significant bit i where y has 0 and `len` has 1, with y agreeing with
    // `len` above i and free below i; bits below `len.trailing_zeros()` are 0 and do not contribute.
    let tz = len.trailing_zeros() as usize;
    let mut acc = Fq4::ZERO;
    let mut above = Fq4::ONE;
    for i in (tz + 1..ell).rev() {
        let zi = point[i];
        if (len >> i) & 1 == 1 {
            acc = acc + above * (Fq4::ONE - zi);
            above = above * zi;
        } else {
            above = above * (Fq4::ONE - zi);
        }
    }
    acc + above * (Fq4::ONE - point[tz])
}

fn tree_vars(len: usize) -> Option<usize> {
    Some(len.checked_next_power_of_two()?.trailing_zeros() as usize)
}

// ---------------------------------------------------------------------------------------------
// Commitment interface and linear claims
// ---------------------------------------------------------------------------------------------

/// A committed vector referenced by a [`LinearClaim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Oracle {
    /// The mask vector of [`ZkLookupMasks::scalars`] (the GKR part of the algebraic-mask
    /// commitment).
    Masks,
    /// Image keys `x_y` (`y < M`), zero-padded to the image tree size.
    ImageKeys,
    /// Image values `w_y` (`y < M`), zero-padded to the image tree size.
    ImageValues,
    /// Table multiplicities `m_t` (`t < N`).
    Multiplicities,
}

/// One value per [`Oracle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Oracles<T> {
    pub masks: T,
    pub image_keys: T,
    pub image_values: T,
    pub multiplicities: T,
}

impl<T> Oracles<T> {
    /// Access the entry of `oracle`.
    pub fn get(&self, oracle: Oracle) -> &T {
        match oracle {
            Oracle::Masks => &self.masks,
            Oracle::ImageKeys => &self.image_keys,
            Oracle::ImageValues => &self.image_values,
            Oracle::Multiplicities => &self.multiplicities,
        }
    }
}

/// A hidden multilinear evaluation `coeff * v~(point)` of a committed vector `v`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MleTerm {
    pub oracle: Oracle,
    /// Coordinates in least-significant-bit-first order.
    pub point: Vec<Fq4>,
    pub coeff: Fq4,
}

/// Origin of a [`LinearClaim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimKind {
    /// Root cross-product check `P_img Q_tab - P_tab Q_img = 0`.
    RootEquality,
    /// Final check of the layer whose parent point has `parent_vars` coordinates.
    Layer { tree: Tree, parent_vars: usize },
    /// Image leaf numerator: the padding indicator.
    ImageNumerator,
    /// Image leaf denominator `gamma - x~ - eta * w~` (with `1` on padding).
    ImageDenominator,
    /// Table leaf numerator `m~`.
    TableNumerator,
    /// Table leaf denominator `gamma - t~ - eta * T~` (public).
    TableDenominator,
}

/// The two fractional-sum trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tree {
    Image,
    Table,
}

/// A linear relation on committed data that the caller must prove in zero knowledge:
///
/// `sum_{(i, c) in masks} c * s[i] + sum_{e in evaluations} e.coeff * e.oracle~(e.point) == rhs`,
///
/// where `s` is the committed mask vector. Coefficients and `rhs` are public.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearClaim {
    pub kind: ClaimKind,
    pub masks: Vec<(usize, Fq4)>,
    pub evaluations: Vec<MleTerm>,
    pub rhs: Fq4,
}

impl LinearClaim {
    /// Check the claim against explicit openings. This reveals the openings and is meant for
    /// explicit-opening test commitments and debugging; production callers prove the claim.
    pub fn holds(&self, openings: &Oracles<&[Fq4]>) -> bool {
        let masks = openings.masks;
        let mut lhs = Fq4::ZERO;
        for &(i, c) in &self.masks {
            let Some(&s) = masks.get(i) else {
                return false;
            };
            lhs = lhs + c * s;
        }
        for e in &self.evaluations {
            let Some(v) = mle_eval(openings.get(e.oracle), &e.point) else {
                return false;
            };
            lhs = lhs + e.coeff * v;
        }
        lhs == self.rhs
    }
}

/// Hiding commit-and-prove interface required by the GKR-LogUp argument.
///
/// `commit` must be hiding and binding for the whole vector and its length. The scheme must be
/// able to prove, in zero knowledge, any batch of [`LinearClaim`]s about its committed vectors:
/// linear combinations of committed scalars with public coefficients, plus multilinear
/// evaluations of committed vectors at public points. In the lattice instantiation the mask
/// vector is the GKR block of the algebraic-mask commitment, each claim is compiled to
/// constant-term rows of the root relation, and an [`MleTerm`] is the hidden evaluation
/// opening of the corresponding witness commitment.
pub trait HidingCommitment {
    type Commitment: Clone;
    type Opening;
    type Discharge;

    /// Commit to `values` with fresh hiding randomness.
    fn commit(&self, values: &[Fq4], rng: &mut impl ZkRng) -> (Self::Commitment, Self::Opening);

    /// Absorb a commitment under `label`.
    fn absorb(&self, label: &[u8], commitment: &Self::Commitment, tr: &mut Transcript);

    /// Prove that the committed vectors satisfy every claim.
    fn prove_claims(
        &self,
        openings: &Oracles<&Self::Opening>,
        claims: &[LinearClaim],
        tr: &mut Transcript,
        rng: &mut impl ZkRng,
    ) -> Self::Discharge;

    /// Verify a discharge proof for `claims` against the commitments.
    fn verify_claims(
        &self,
        commitments: &Oracles<&Self::Commitment>,
        claims: &[LinearClaim],
        discharge: &Self::Discharge,
        tr: &mut Transcript,
    ) -> bool;
}

// ---------------------------------------------------------------------------------------------
// Mask layout
// ---------------------------------------------------------------------------------------------

/// Offsets of one layer's masks in the mask vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayerSlots {
    /// Libra cubic mask (`1 + 3 d` scalars), present iff `d > 0`.
    mask: usize,
    /// Schnorr product masks `[mu_0, mu_1]` for the tuples `p_L q_R`, `p_R q_L`, `q_L q_R`.
    mu: usize,
    /// Child pads for `[p_L, p_R, q_L, q_R]`.
    delta: usize,
}

/// Number of mask scalars, equal to the number of wire scalars, of a layer whose parent point
/// has `d` coordinates.
pub const fn layer_scalars(d: usize) -> usize {
    if d == 0 {
        10
    } else {
        11 + 3 * d
    }
}

/// Root pads `[P_img, Q_img, P_tab, Q_tab]` occupy `0..4` and the root Schnorr masks
/// `[mu_0, mu_1]` occupy `4..6`.
const ROOT_SCALARS: usize = 6;
const ROOT_MU: usize = 4;

fn layout(image_vars: usize, table_vars: usize) -> (Vec<LayerSlots>, Vec<LayerSlots>, usize) {
    let mut next = ROOT_SCALARS;
    let mut tree = |vars: usize| {
        (0..vars)
            .map(|d| {
                let mask = next;
                let mu = mask + if d == 0 { 0 } else { 1 + 3 * d };
                let delta = mu + 6;
                next = delta + 4;
                LayerSlots { mask, mu, delta }
            })
            .collect::<Vec<_>>()
    };
    let image = tree(image_vars);
    let table = tree(table_vars);
    (image, table, next)
}

/// Total mask scalars (and wire scalars) for trees of the given depths.
pub fn lookup_scalars(image_vars: usize, table_vars: usize) -> usize {
    ROOT_SCALARS
        + (0..image_vars).map(layer_scalars).sum::<usize>()
        + (0..table_vars).map(layer_scalars).sum::<usize>()
}

/// Serialized proof size in bytes for `M = image_len`, `N = table_len`.
pub fn zk_lookup_proof_bytes(image_len: usize, table_len: usize) -> Option<usize> {
    Some(FQ4_BYTES * lookup_scalars(tree_vars(image_len)?, tree_vars(table_len)?))
}

/// All one-time pads, Libra masks and Schnorr masks of one lookup proof. These scalars must be
/// committed (hidden) before `(gamma, eta)` is squeezed and used for one proof only.
///
/// Layout: root pads `[P_img, Q_img, P_tab, Q_tab]`, root Schnorr masks `[mu_0, mu_1]`; then for
/// the image tree followed by the table tree, for each layer from the root (`d = 0`) to the
/// leaves: the cubic mask `[c_0, c_{0,1}, c_{0,2}, c_{0,3}, ...]` if `d > 0`, the Schnorr masks
/// `[mu_0, mu_1]` of the three product tuples, and the child pads `[p_L, p_R, q_L, q_R]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkLookupMasks {
    image_vars: usize,
    table_vars: usize,
    scalars: Vec<Fq4>,
}

impl ZkLookupMasks {
    /// Sample uniform masks for an image of `image_len` entries and a table of `table_len`.
    pub fn sample(rng: &mut impl ZkRng, image_len: usize, table_len: usize) -> Option<Self> {
        let (image_vars, table_vars) = check_lengths(image_len, table_len)?;
        let n = lookup_scalars(image_vars, table_vars);
        let scalars = (0..n).map(|_| sample_fq4_from_rng(rng)).collect();
        Some(Self {
            image_vars,
            table_vars,
            scalars,
        })
    }

    /// Rebuild from explicit scalars in the layout order.
    pub fn from_scalars(image_len: usize, table_len: usize, scalars: Vec<Fq4>) -> Option<Self> {
        let (image_vars, table_vars) = check_lengths(image_len, table_len)?;
        if scalars.len() != lookup_scalars(image_vars, table_vars)
            || scalars.iter().any(|s| !s.is_canonical())
        {
            return None;
        }
        Some(Self {
            image_vars,
            table_vars,
            scalars,
        })
    }

    /// The scalars to commit, in layout order.
    pub fn scalars(&self) -> &[Fq4] {
        &self.scalars
    }
}

fn check_lengths(image_len: usize, table_len: usize) -> Option<(usize, usize)> {
    if image_len == 0
        || image_len > (1 << MAX_IMAGE_VARS)
        || table_len == 0
        || !table_len.is_power_of_two()
        || table_len > (1 << MAX_TABLE_VARS)
    {
        return None;
    }
    Some((tree_vars(image_len)?, tree_vars(table_len)?))
}

// ---------------------------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------------------------

/// One masked GKR layer, ordered from the root towards the leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkGkrLayer {
    /// Libra mask sum `G`; present iff the parent point is nonempty.
    pub mask_sum: Option<Fq4>,
    /// Masked cubic round polynomials as evaluations at `0, 2, 3`.
    pub rounds: Vec<[Fq4; 3]>,
    /// Schnorr first messages `[C_0, C_1]` for `p_L q_R`, `p_R q_L`, `q_L q_R`.
    pub products: [[Fq4; 2]; 3],
    /// Padded children `[p_L, p_R, q_L, q_R]` as responses `delta + chi * v`.
    pub children: [Fq4; 4],
}

/// A zero-knowledge GKR-LogUp proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkLookupProof {
    /// Root-equality Schnorr first messages `[C_0, C_1]`.
    pub root_product: [Fq4; 2],
    /// Padded roots `[P_img, Q_img, P_tab, Q_tab]` as responses `delta + chi_root * v`.
    pub roots: [Fq4; 4],
    pub image: Vec<ZkGkrLayer>,
    pub table: Vec<ZkGkrLayer>,
}

impl ZkLookupProof {
    /// All wire scalars in transcript order.
    pub fn to_scalars(&self) -> Vec<Fq4> {
        let mut out = Vec::new();
        out.extend(self.root_product);
        out.extend(self.roots);
        for layer in self.image.iter().chain(&self.table) {
            out.extend(layer.mask_sum);
            for r in &layer.rounds {
                out.extend(r);
            }
            for p in &layer.products {
                out.extend(p);
            }
            out.extend(layer.children);
        }
        out
    }

    /// Canonical serialized size in bytes (32 bytes per scalar, no framing).
    pub fn serialized_bytes(&self) -> usize {
        FQ4_BYTES * self.to_scalars().len()
    }
}

/// Verifier output: the claims to discharge and the public challenges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZkLookupClaims {
    pub gamma: Fq4,
    pub eta: Fq4,
    /// Image leaf point `z_gkr` (least-significant-bit first).
    pub image_point: Vec<Fq4>,
    /// Table leaf point `z_tab` (least-significant-bit first).
    pub table_point: Vec<Fq4>,
    /// Root, image layers, table layers, then the four leaf claims.
    pub claims: Vec<LinearClaim>,
    /// Every squeezed challenge in transcript order.
    pub challenges: Vec<Fq4>,
}

/// A value known to the verifier as `hat`, whose true value is `hat - sum c * s[i]`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Masked {
    hat: Fq4,
    pad: Vec<(usize, Fq4)>,
}

impl Masked {
    fn pad_value(&self, s: &[Fq4]) -> Fq4 {
        self.pad
            .iter()
            .fold(Fq4::ZERO, |acc, &(i, c)| acc + c * s[i])
    }
}

/// Inputs of the tuple `j`, as indices into `[p_L, p_R, q_L, q_R]`.
const TUPLES: [(usize, usize); 3] = [(0, 3), (1, 2), (2, 3)];

fn absorb_all(tr: &mut Transcript, values: &[Fq4]) {
    for &v in values {
        tr.absorb_ext(v);
    }
}

/// Response-derived claims shared by prover and verifier after a layer's children.
#[allow(clippy::too_many_arguments)]
fn finish_layer(
    tree: Tree,
    d: usize,
    slots: &LayerSlots,
    alpha: Fq4,
    rho: Fq4,
    eq: Fq4,
    e: Fq4,
    point: &[Fq4],
    chi: Fq4,
    beta: Fq4,
    products: &[[Fq4; 2]; 3],
    z: &[Fq4; 4],
    p: &Masked,
    q: &Masked,
) -> (LinearClaim, Masked, Masked) {
    let chi_inv = chi.inv();
    let chi_inv2 = chi_inv * chi_inv;
    let weights = [Fq4::ONE, Fq4::ONE, alpha];
    let mut rhs = Fq4::ZERO - e;
    let mut masks = Vec::new();
    for (j, (&(a, b), &c)) in TUPLES.iter().zip(&weights).enumerate() {
        let r = z[a] * z[b] - products[j][0] - chi * products[j][1];
        rhs = rhs + eq * chi_inv2 * c * r;
        masks.push((slots.mu + 2 * j, eq * chi_inv2 * c));
        masks.push((slots.mu + 2 * j + 1, eq * chi_inv * c));
    }
    let scale = pow2(d).inv();
    masks.extend(p.pad.iter().map(|&(i, c)| (i, Fq4::ZERO - scale * c)));
    masks.extend(
        q.pad
            .iter()
            .map(|&(i, c)| (i, Fq4::ZERO - scale * alpha * c)),
    );
    if d > 0 {
        for (k, w) in CubicUniSumMask4::eval_weights(point)
            .into_iter()
            .enumerate()
        {
            masks.push((slots.mask + k, Fq4::ZERO - rho * w));
        }
    }
    let claim = LinearClaim {
        kind: ClaimKind::Layer {
            tree,
            parent_vars: d,
        },
        masks,
        evaluations: Vec::new(),
        rhs,
    };
    let child = |l: usize, r: usize| Masked {
        hat: lerp(z[l], z[r], beta) * chi_inv,
        pad: vec![
            (slots.delta + l, (Fq4::ONE - beta) * chi_inv),
            (slots.delta + r, beta * chi_inv),
        ],
    };
    (claim, child(0, 1), child(2, 3))
}

fn root_claim(chi: Fq4, product: &[Fq4; 2], z: &[Fq4; 4]) -> (LinearClaim, [Masked; 4]) {
    let r = z[0] * z[3] - z[2] * z[1] - product[0] - chi * product[1];
    let claim = LinearClaim {
        kind: ClaimKind::RootEquality,
        masks: vec![(ROOT_MU, Fq4::ONE), (ROOT_MU + 1, chi)],
        evaluations: Vec::new(),
        rhs: r,
    };
    let chi_inv = chi.inv();
    let roots = std::array::from_fn(|i| Masked {
        hat: z[i] * chi_inv,
        pad: vec![(i, chi_inv)],
    });
    (claim, roots)
}

/// Leaf claims of both trees. Image leaves at padded positions `y >= M` have numerator `0` (the
/// public indicator `1_{y < M}`) and the denominator `1 - x_y - eta w_y` read from the committed
/// key and value vectors (the denominator claim is `gamma ind(z) + (1 - ind(z)) - x~(z) -
/// eta w~(z)`). The caller must make every padded denominator nonzero, otherwise a zero factor
/// would zero the image root: for keys and values in `F_q` and `eta` outside `F_q` it suffices
/// that the padded keys satisfy `x_y != 1`.
#[allow(clippy::too_many_arguments)]
fn leaf_claims(
    image_len: usize,
    table: &[Fq4],
    gamma: Fq4,
    eta: Fq4,
    image_point: &[Fq4],
    table_point: &[Fq4],
    image: [Masked; 2],
    tab: [Masked; 2],
) -> [LinearClaim; 4] {
    let ind = prefix_indicator_eval(image_len, image_point);
    let [ip, iq] = image;
    let [tp, tq] = tab;
    let index = table_point
        .iter()
        .enumerate()
        .fold(Fq4::ZERO, |acc, (i, &z)| acc + pow2(i) * z);
    let values = mle_eval(table, table_point).unwrap_or(Fq4::ZERO);
    let mle = |oracle, point: &[Fq4], coeff| MleTerm {
        oracle,
        point: point.to_vec(),
        coeff,
    };
    [
        LinearClaim {
            kind: ClaimKind::ImageNumerator,
            masks: ip.pad,
            evaluations: Vec::new(),
            rhs: ip.hat - ind,
        },
        LinearClaim {
            kind: ClaimKind::ImageDenominator,
            masks: iq.pad,
            evaluations: vec![
                mle(Oracle::ImageKeys, image_point, Fq4::ZERO - Fq4::ONE),
                mle(Oracle::ImageValues, image_point, Fq4::ZERO - eta),
            ],
            rhs: iq.hat - gamma * ind - (Fq4::ONE - ind),
        },
        LinearClaim {
            kind: ClaimKind::TableNumerator,
            masks: tp.pad,
            evaluations: vec![mle(Oracle::Multiplicities, table_point, Fq4::ONE)],
            rhs: tp.hat,
        },
        LinearClaim {
            kind: ClaimKind::TableDenominator,
            masks: tq.pad,
            evaluations: Vec::new(),
            rhs: tq.hat - (gamma - index - eta * values),
        },
    ]
}

// ---------------------------------------------------------------------------------------------
// Prover
// ---------------------------------------------------------------------------------------------

/// Hidden lookup witness.
#[derive(Clone, Copy, Debug)]
pub struct LookupWitness<'a> {
    /// Image keys `x_y`, `y < M` (in Hop 1 the table index `t_y`).
    pub keys: &'a [Fq4],
    /// Image values `w_y`, `y < M`.
    pub values: &'a [Fq4],
    /// Multiplicities `m_t`, `t < N`.
    pub multiplicities: &'a [Fq4],
}

fn build_tree(leaves: Vec<Fraction>) -> Vec<Vec<Fraction>> {
    let mut tree = vec![leaves];
    while tree[tree.len() - 1].len() > 1 {
        let parent = tree[tree.len() - 1]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| c[0].combine(c[1]))
            .collect();
        tree.push(parent);
    }
    tree
}

/// Evaluations at `0..4` of the Libra mask's round polynomial in round `i` of a `d`-round
/// sum-check, given `prefix = c_0 + sum_{j < i} g_j(r_j)` and `suffix = sum_{j > i} (c_{j,1} +
/// c_{j,2} + c_{j,3})`.
fn mask_round(d: usize, i: usize, c: [Fq4; 3], prefix: Fq4, suffix: Fq4) -> [Fq4; 4] {
    let scale = pow2(d - 1 - i);
    let tail = if i + 1 < d {
        pow2(d - 2 - i) * suffix
    } else {
        Fq4::ZERO
    };
    std::array::from_fn(|t| {
        let t = Fq4::from_u64(t as u64);
        let t2 = t * t;
        scale * (prefix + c[0] * t + c[1] * t2 + c[2] * t2 * t) + tail
    })
}

struct TreeOutput {
    layers: Vec<ZkGkrLayer>,
    claims: Vec<LinearClaim>,
    point: Vec<Fq4>,
    p: Masked,
    q: Masked,
}

fn prove_tree(
    tree_kind: Tree,
    tree: &[Vec<Fraction>],
    slots: &[LayerSlots],
    s: &[Fq4],
    mut p: Masked,
    mut q: Masked,
    tr: &mut Transcript,
    challenges: &mut Vec<Fq4>,
) -> TreeOutput {
    let mut point: Vec<Fq4> = Vec::new();
    let mut layers = Vec::with_capacity(slots.len());
    let mut claims = Vec::with_capacity(slots.len());
    for (d, (child_layer, slot)) in tree[..tree.len() - 1].iter().rev().zip(slots).enumerate() {
        debug_assert_eq!(point.len(), d);
        let alpha = tr.challenge_fq4(ALPHA_LABEL);
        challenges.push(alpha);
        let pad = p.pad_value(s) + alpha * q.pad_value(s);
        let mut arrays: [Vec<Fq4>; 5] = [
            Vec::with_capacity(1 << d),
            Vec::with_capacity(1 << d),
            Vec::with_capacity(1 << d),
            Vec::with_capacity(1 << d),
            eq_table(&point),
        ];
        for c in child_layer.as_chunks::<2>().0 {
            arrays[0].push(c[0].numerator);
            arrays[1].push(c[1].numerator);
            arrays[2].push(c[0].denominator);
            arrays[3].push(c[1].denominator);
        }
        let mut rounds = Vec::with_capacity(d);
        let mut r_point = Vec::with_capacity(d);
        let (mask_sum, rho, running) = if d > 0 {
            let mask = CubicUniSumMask4::from_scalars(&s[slot.mask..slot.mask + 1 + 3 * d])
                .expect("mask layout");
            let g = mask.total_sum();
            tr.absorb_ext(g);
            let rho = tr.challenge_fq4_nonzero(RHO_LABEL);
            challenges.push(rho);
            let mut prefix = mask.c0;
            let mut suffix = mask.coeffs[1..]
                .iter()
                .fold(Fq4::ZERO, |a, c| a + c[0] + c[1] + c[2]);
            let mut running = p.hat + alpha * q.hat + rho * g;
            let mut half = Fq4::ONE;
            for i in 0..d {
                let mut f = [Fq4::ZERO; 4];
                for k in 0..arrays[0].len() / 2 {
                    for (t, out) in f.iter_mut().enumerate() {
                        let t = Fq4::from_u64(t as u64);
                        let v = arrays.each_ref().map(|a| lerp(a[2 * k], a[2 * k + 1], t));
                        *out = *out + v[4] * (v[0] * v[3] + v[1] * v[2] + alpha * v[2] * v[3]);
                    }
                }
                half = half * pow2(1).inv();
                let c = mask.coeffs[i];
                let g_ev = mask_round(d, i, c, prefix, suffix);
                let h: [Fq4; 4] = std::array::from_fn(|t| f[t] + pad * half + rho * g_ev[t]);
                debug_assert_eq!(h[0] + h[1], running);
                tr.absorb_cubic_round_poly_ext(&h);
                let r = tr.challenge_fq4(ROUND_LABEL);
                challenges.push(r);
                running = eval_deg3_ext(&h, r);
                rounds.push([h[0], h[2], h[3]]);
                r_point.push(r);
                prefix = prefix + c[0] * r + c[1] * r * r + c[2] * r * r * r;
                if i + 1 < d {
                    let n = mask.coeffs[i + 1];
                    suffix = suffix - n[0] - n[1] - n[2];
                }
                for array in &mut arrays {
                    for k in 0..array.len() / 2 {
                        array[k] = lerp(array[2 * k], array[2 * k + 1], r);
                    }
                    array.truncate(array.len() / 2);
                }
            }
            (Some(g), rho, running)
        } else {
            (None, Fq4::ZERO, p.hat + alpha * q.hat)
        };
        let v = [arrays[0][0], arrays[1][0], arrays[2][0], arrays[3][0]];
        let eq = eq_eval(&point, &r_point);
        let delta: [Fq4; 4] = std::array::from_fn(|i| s[slot.delta + i]);
        let products: [[Fq4; 2]; 3] = std::array::from_fn(|j| {
            let (a, b) = TUPLES[j];
            [
                delta[a] * delta[b] - s[slot.mu + 2 * j],
                v[a] * delta[b] + v[b] * delta[a] - s[slot.mu + 2 * j + 1],
            ]
        });
        for pr in &products {
            absorb_all(tr, pr);
        }
        let chi = tr.challenge_fq4_nonzero(CHI_LABEL);
        challenges.push(chi);
        let children: [Fq4; 4] = std::array::from_fn(|i| delta[i] + chi * v[i]);
        absorb_all(tr, &children);
        let beta = tr.challenge_fq4(CHILD_LABEL);
        challenges.push(beta);
        let (claim, np, nq) = finish_layer(
            tree_kind, d, slot, alpha, rho, eq, running, &r_point, chi, beta, &products, &children,
            &p, &q,
        );
        r_point.insert(0, beta);
        point = r_point;
        p = np;
        q = nq;
        claims.push(claim);
        layers.push(ZkGkrLayer {
            mask_sum,
            rounds,
            products,
            children,
        });
    }
    TreeOutput {
        layers,
        claims,
        point,
        p,
        q,
    }
}

/// Produce a zero-knowledge GKR-LogUp proof.
///
/// Precondition: the caller has committed the witness vectors and `masks.scalars()` with a
/// [`HidingCommitment`] and absorbed every commitment into `tr`; this function squeezes
/// `(gamma, eta)` first. The prover does not check that the witness is a valid lookup: on an
/// invalid witness it still returns a proof whose claims are false.
///
/// Returns the wire proof and the same [`ZkLookupClaims`] the verifier derives. Returns `None`
/// on malformed lengths, non-canonical inputs, or masks of the wrong shape.
pub fn prove_zk_lookup(
    table: &[Fq4],
    witness: &LookupWitness<'_>,
    masks: &ZkLookupMasks,
    tr: &mut Transcript,
) -> Option<(ZkLookupProof, ZkLookupClaims)> {
    prove_zk_lookup_with_eta(table, witness, masks, tr, None)
}

/// Squeeze `(gamma, eta)`; with a public `eta` only `gamma` is squeezed.
fn squeeze_gamma_eta(tr: &mut Transcript, eta: Option<Fq4>) -> (Fq4, Fq4) {
    match eta {
        None => {
            let v = tr.challenge_vec_ext::<Fq4>(GAMMA_ETA_LABEL, 2);
            (v[0], v[1])
        }
        Some(e) => (tr.challenge_vec_ext::<Fq4>(GAMMA_ETA_LABEL, 1)[0], e),
    }
}

/// [`prove_zk_lookup`] with an optional public value combiner `eta`.
///
/// A public `eta` outside `F_q` (for example [`PACKED_ETA`]) is sound without any range
/// condition when every key and value is a base-field element: `{1, eta}` is then `F_q`-linearly
/// independent and `x + eta w` determines `(x, w)`. A public base-field `eta` determines `(x, w)`
/// only through integer lifting: the caller must prove every value in `[0, V)` and every key in
/// `[0, K)` with `eta >= K` and `K + eta V < q`.
pub fn prove_zk_lookup_with_eta(
    table: &[Fq4],
    witness: &LookupWitness<'_>,
    masks: &ZkLookupMasks,
    tr: &mut Transcript,
    eta: Option<Fq4>,
) -> Option<(ZkLookupProof, ZkLookupClaims)> {
    let image_len = witness.keys.len();
    let (image_vars, table_vars) = check_lengths(image_len, table.len())?;
    if witness.values.len() != image_len
        || witness.multiplicities.len() != table.len()
        || masks.image_vars != image_vars
        || masks.table_vars != table_vars
        || witness
            .keys
            .iter()
            .chain(witness.values)
            .chain(witness.multiplicities)
            .chain(table)
            .any(|v| !v.is_canonical())
    {
        return None;
    }
    let s = masks.scalars();
    let (image_slots, table_slots, _) = layout(image_vars, table_vars);
    let (gamma, eta) = squeeze_gamma_eta(tr, eta);
    let mut challenges = vec![gamma, eta];

    let mut image_leaves: Vec<Fraction> = witness
        .keys
        .iter()
        .zip(witness.values)
        .map(|(&x, &w)| Fraction {
            numerator: Fq4::ONE,
            denominator: gamma - x - eta * w,
        })
        .collect();
    image_leaves.resize(1 << image_vars, Fraction::ZERO);
    let table_leaves = table
        .iter()
        .zip(witness.multiplicities)
        .enumerate()
        .map(|(t, (&value, &m))| Fraction {
            numerator: m,
            denominator: gamma - Fq4::from_u64(t as u64) - eta * value,
        })
        .collect();
    let image_tree = build_tree(image_leaves);
    let table_tree = build_tree(table_leaves);
    let ri = image_tree[image_vars][0];
    let rt = table_tree[table_vars][0];
    let v = [ri.numerator, ri.denominator, rt.numerator, rt.denominator];
    let delta: [Fq4; 4] = std::array::from_fn(|i| s[i]);
    let root_product = [
        delta[0] * delta[3] - delta[2] * delta[1] - s[ROOT_MU],
        v[0] * delta[3] + v[3] * delta[0] - v[2] * delta[1] - v[1] * delta[2] - s[ROOT_MU + 1],
    ];
    absorb_all(tr, &root_product);
    let chi = tr.challenge_fq4_nonzero(ROOT_CHI_LABEL);
    challenges.push(chi);
    let roots: [Fq4; 4] = std::array::from_fn(|i| delta[i] + chi * v[i]);
    absorb_all(tr, &roots);
    let (root, [pi, qi, pt, qt]) = root_claim(chi, &root_product, &roots);

    let img = prove_tree(
        Tree::Image,
        &image_tree,
        &image_slots,
        s,
        pi,
        qi,
        tr,
        &mut challenges,
    );
    let tab = prove_tree(
        Tree::Table,
        &table_tree,
        &table_slots,
        s,
        pt,
        qt,
        tr,
        &mut challenges,
    );
    let leaves = leaf_claims(
        image_len,
        table,
        gamma,
        eta,
        &img.point,
        &tab.point,
        [img.p, img.q],
        [tab.p, tab.q],
    );
    let mut claims = vec![root];
    claims.extend(img.claims);
    claims.extend(tab.claims);
    claims.extend(leaves);
    Some((
        ZkLookupProof {
            root_product,
            roots,
            image: img.layers,
            table: tab.layers,
        },
        ZkLookupClaims {
            gamma,
            eta,
            image_point: img.point,
            table_point: tab.point,
            claims,
            challenges,
        },
    ))
}

/// Bit position of the value in a packed image key: `k = x | (w << PACKED_VALUE_SHIFT)` with the
/// key `x < 2^PACKED_VALUE_SHIFT` and the byte value `w < 2^8`.
pub const PACKED_VALUE_SHIFT: u32 = 24;

/// Public value combiner of packed lookups: `u`, the generator of the quadratic subfield
/// `F_{q^2} = F_q[u]`. Since `{1, u}` is an `F_q`-basis of `F_{q^2}`, `x + u w = x' + u w'` for
/// `x, w, x', w' in F_q` forces `x = x'` and `w = w'`: the pair `(x, w)` is encoded injectively
/// without any range condition on `x` or `w`, and every key lies in `F_{q^2}`.
pub const PACKED_ETA: Fq4 = Fq4::U;

/// Image witness with packed keys `k_y = x_y | (w_y << PACKED_VALUE_SHIFT)`; the image leaf is
/// `1 / (gamma - x_y - u w_y)` ([`PACKED_ETA`]).
#[derive(Clone, Copy, Debug)]
pub struct PackedLookupWitness<'a> {
    /// Packed keys `k_y`, `y < M`.
    pub keys: &'a [u32],
    /// Leaf keys replaced by arbitrary field elements at single positions: the leaf at `y` is
    /// `1 / (gamma - k)`.
    pub key_overrides: &'a [(usize, Fq4)],
    /// Multiplicities `m_t`, `t < N`.
    pub multiplicities: &'a [u64],
}

/// Unpacked key and value of a packed image key.
#[inline]
pub fn unpack_key(k: u32) -> (u64, u64) {
    (u64::from(k & ((1 << PACKED_VALUE_SHIFT) - 1)), u64::from(k >> PACKED_VALUE_SHIFT))
}

/// [`prove_zk_lookup_with_eta`] for packed keys under the public combiner [`PACKED_ETA`], with the
/// streaming multithreaded tree prover: the proof and the claims are those of the unpacked
/// witness `(x, w)`. Working memory is chosen from the image size (`2^22` entries up to 96M keys,
/// `2^21` above; `ZKD_GKR_CAP_LOG` overrides the exponent, and the proof does not depend on it).
pub fn prove_zk_lookup_packed(
    table: &[Fq4],
    witness: &PackedLookupWitness<'_>,
    masks: &ZkLookupMasks,
    tr: &mut Transcript,
    threads: usize,
) -> Option<(ZkLookupProof, ZkLookupClaims)> {
    let cap_log = std::env::var("ZKD_GKR_CAP_LOG")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&c: &usize| (10..=26).contains(&c))
        .unwrap_or_else(|| stream::default_cap_log(witness.keys.len()));
    prove_zk_lookup_packed_with_cap(table, witness, masks, tr, threads, cap_log)
}

/// Compute the root of the power-of-two table fraction tree without allocating stored levels, so
/// `table_tree` is constructed only after `image_tree` has been proved and dropped.
fn table_root_streaming(
    table: &[Fq4],
    multiplicities: &[u64],
    gamma: Fq4,
    eta: Fq4,
    table_vars: usize,
    threads: usize,
) -> Fraction {
    debug_assert_eq!(table.len(), 1usize << table_vars);
    let split_vars = if threads > 1 && table_vars >= 8 { 6 } else { 0 };
    let chunks = 1usize << split_vars;
    let sub_vars = table_vars - split_vars;
    let chunk_len = 1usize << sub_vars;
    let sub_roots = crate::pool::par_map_range(threads, chunks, |clo, chi| {
        let mut out = Vec::with_capacity(chi - clo);
        for c in clo..chi {
            let base = c * chunk_len;
            let mut stack = [None::<Fraction>; usize::BITS as usize];
            for off in 0..chunk_len {
                let t = base + off;
                let mut node = Fraction {
                    numerator: Fq4::from_u64(multiplicities[t]),
                    denominator: gamma - Fq4::from_u64(t as u64) - eta * table[t],
                };
                let mut lvl = 0;
                while let Some(left) = stack[lvl].take() {
                    node = left.combine(node);
                    lvl += 1;
                }
                stack[lvl] = Some(node);
            }
            out.push(stack[sub_vars].expect("power-of-two subtree"));
        }
        out
    });
    fraction_root(sub_roots.into_iter().flatten(), chunks).expect("non-empty power-of-two table")
}

/// [`prove_zk_lookup_packed`] with sum-check arrays capped at `2^cap_log` entries.
pub fn prove_zk_lookup_packed_with_cap(
    table: &[Fq4],
    witness: &PackedLookupWitness<'_>,
    masks: &ZkLookupMasks,
    tr: &mut Transcript,
    threads: usize,
    cap_log: usize,
) -> Option<(ZkLookupProof, ZkLookupClaims)> {
    let image_len = witness.keys.len();
    let (image_vars, table_vars) = check_lengths(image_len, table.len())?;
    let mut overrides = witness.key_overrides.to_vec();
    overrides.sort_by_key(|o| o.0);
    if witness.multiplicities.len() != table.len()
        || masks.image_vars != image_vars
        || masks.table_vars != table_vars
        || overrides.iter().any(|&(y, k)| y >= image_len || !k.is_canonical())
        || table.iter().any(|v| !v.is_canonical())
        || witness.multiplicities.iter().any(|&m| m >= crate::field::P)
    {
        return None;
    }
    // A later override of the same position wins, as in the unpacked witness.
    overrides.reverse();
    overrides.dedup_by_key(|o| o.0);
    overrides.reverse();
    let threads = threads.max(1);
    let cap_log = cap_log.max(1);
    let s = masks.scalars();
    let (image_slots, table_slots, _) = layout(image_vars, table_vars);
    let (gamma, eta) = squeeze_gamma_eta(tr, Some(PACKED_ETA));
    let mut challenges = vec![gamma, eta];

    let build_t0 = crate::clock::Instant::now();
    let mut image_tree = stream::StreamTree::image(
        stream::ImageLeaves { keys: witness.keys, overrides: &overrides, gamma },
        image_vars,
        cap_log,
        threads,
    );
    let image_build_s = build_t0.elapsed().as_secs_f64();
    let ri = image_tree.root();
    let rt = table_root_streaming(table, witness.multiplicities, gamma, eta, table_vars, threads);
    let v = [ri.numerator, ri.denominator, rt.numerator, rt.denominator];
    let delta: [Fq4; 4] = std::array::from_fn(|i| s[i]);
    let root_product = [
        delta[0] * delta[3] - delta[2] * delta[1] - s[ROOT_MU],
        v[0] * delta[3] + v[3] * delta[0] - v[2] * delta[1] - v[1] * delta[2] - s[ROOT_MU + 1],
    ];
    absorb_all(tr, &root_product);
    let chi = tr.challenge_fq4_nonzero(ROOT_CHI_LABEL);
    challenges.push(chi);
    let roots: [Fq4; 4] = std::array::from_fn(|i| delta[i] + chi * v[i]);
    absorb_all(tr, &roots);
    let (root, [pi, qi, pt, qt]) = root_claim(chi, &root_product, &roots);
    let img = stream::prove_tree_stream(
        Tree::Image, &mut image_tree, &image_slots, s, pi, qi, tr, &mut challenges, cap_log, threads,
    );
    drop(image_tree);
    let tab_t0 = crate::clock::Instant::now();
    let table_leaves: Vec<Fraction> = table
        .iter()
        .zip(witness.multiplicities)
        .enumerate()
        .map(|(t, (&value, &m))| Fraction {
            numerator: Fq4::from_u64(m),
            denominator: gamma - Fq4::from_u64(t as u64) - eta * value,
        })
        .collect();
    let mut table_tree = stream::StreamTree::stored(table_leaves, threads);
    debug_assert_eq!(table_tree.root(), rt);
    if std::env::var("ZKD_GKR_PROFILE").is_ok_and(|v| v == "1") {
        eprintln!(
            "gkr_build s={:.4} image={image_build_s:.4}",
            image_build_s + tab_t0.elapsed().as_secs_f64()
        );
    }
    let tab = stream::prove_tree_stream(
        Tree::Table, &mut table_tree, &table_slots, s, pt, qt, tr, &mut challenges, cap_log, threads,
    );
    let leaves = leaf_claims(
        image_len,
        table,
        gamma,
        eta,
        &img.point,
        &tab.point,
        [img.p, img.q],
        [tab.p, tab.q],
    );
    let mut claims = vec![root];
    claims.extend(img.claims);
    claims.extend(tab.claims);
    claims.extend(leaves);
    Some((
        ZkLookupProof { root_product, roots, image: img.layers, table: tab.layers },
        ZkLookupClaims { gamma, eta, image_point: img.point, table_point: tab.point, claims, challenges },
    ))
}

// ---------------------------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn verify_tree(
    tree_kind: Tree,
    layers: &[ZkGkrLayer],
    slots: &[LayerSlots],
    mut p: Masked,
    mut q: Masked,
    tr: &mut Transcript,
    challenges: &mut Vec<Fq4>,
) -> Option<TreeOutput> {
    if layers.len() != slots.len() {
        return None;
    }
    let mut point: Vec<Fq4> = Vec::new();
    let mut claims = Vec::with_capacity(layers.len());
    for (d, (layer, slot)) in layers.iter().zip(slots).enumerate() {
        if layer.rounds.len() != d || layer.mask_sum.is_some() != (d > 0) {
            return None;
        }
        let alpha = tr.challenge_fq4(ALPHA_LABEL);
        challenges.push(alpha);
        let mut running = p.hat + alpha * q.hat;
        let mut rho = Fq4::ZERO;
        let mut r_point = Vec::with_capacity(d);
        if let Some(g) = layer.mask_sum {
            tr.absorb_ext(g);
            rho = tr.challenge_fq4_nonzero(RHO_LABEL);
            challenges.push(rho);
            running = running + rho * g;
            for round in &layer.rounds {
                let h = [round[0], running - round[0], round[1], round[2]];
                tr.absorb_cubic_round_poly_ext(&h);
                let r = tr.challenge_fq4(ROUND_LABEL);
                challenges.push(r);
                running = eval_deg3_ext(&h, r);
                r_point.push(r);
            }
        }
        for pr in &layer.products {
            absorb_all(tr, pr);
        }
        let chi = tr.challenge_fq4_nonzero(CHI_LABEL);
        challenges.push(chi);
        absorb_all(tr, &layer.children);
        let beta = tr.challenge_fq4(CHILD_LABEL);
        challenges.push(beta);
        let eq = eq_eval(&point, &r_point);
        let (claim, np, nq) = finish_layer(
            tree_kind,
            d,
            slot,
            alpha,
            rho,
            eq,
            running,
            &r_point,
            chi,
            beta,
            &layer.products,
            &layer.children,
            &p,
            &q,
        );
        r_point.insert(0, beta);
        point = r_point;
        p = np;
        q = nq;
        claims.push(claim);
    }
    Some(TreeOutput {
        layers: Vec::new(),
        claims,
        point,
        p,
        q,
    })
}

/// Verify the wire part of a zero-knowledge GKR-LogUp proof.
///
/// Precondition: `tr` has absorbed the same commitments, in the same order, as the prover's.
/// Success only means the proof is well formed; the lookup holds once every returned claim has
/// been discharged against the commitments (see [`HidingCommitment::verify_claims`]).
pub fn verify_zk_lookup(
    table: &[Fq4],
    image_len: usize,
    proof: &ZkLookupProof,
    tr: &mut Transcript,
) -> Option<ZkLookupClaims> {
    verify_zk_lookup_with_eta(table, image_len, proof, tr, None)
}

/// [`verify_zk_lookup`] with an optional public value combiner `eta`.
pub fn verify_zk_lookup_with_eta(
    table: &[Fq4],
    image_len: usize,
    proof: &ZkLookupProof,
    tr: &mut Transcript,
    eta: Option<Fq4>,
) -> Option<ZkLookupClaims> {
    let (image_vars, table_vars) = check_lengths(image_len, table.len())?;
    if table.iter().any(|v| !v.is_canonical())
        || proof.to_scalars().iter().any(|v| !v.is_canonical())
    {
        return None;
    }
    let (image_slots, table_slots, _) = layout(image_vars, table_vars);
    let (gamma, eta) = squeeze_gamma_eta(tr, eta);
    let mut challenges = vec![gamma, eta];
    absorb_all(tr, &proof.root_product);
    let chi = tr.challenge_fq4_nonzero(ROOT_CHI_LABEL);
    challenges.push(chi);
    absorb_all(tr, &proof.roots);
    let (root, [pi, qi, pt, qt]) = root_claim(chi, &proof.root_product, &proof.roots);
    let img = verify_tree(
        Tree::Image,
        &proof.image,
        &image_slots,
        pi,
        qi,
        tr,
        &mut challenges,
    )?;
    let tab = verify_tree(
        Tree::Table,
        &proof.table,
        &table_slots,
        pt,
        qt,
        tr,
        &mut challenges,
    )?;
    let leaves = leaf_claims(
        image_len,
        table,
        gamma,
        eta,
        &img.point,
        &tab.point,
        [img.p, img.q],
        [tab.p, tab.q],
    );
    let mut claims = vec![root];
    claims.extend(img.claims);
    claims.extend(tab.claims);
    claims.extend(leaves);
    Some(ZkLookupClaims {
        gamma,
        eta,
        image_point: img.point,
        table_point: tab.point,
        claims,
        challenges,
    })
}

// ---------------------------------------------------------------------------------------------
// Simulator
// ---------------------------------------------------------------------------------------------

/// Simulate the wire proof without any witness.
///
/// Every wire scalar of an honest proof is uniform and independent of the witness: roots and
/// children are padded by fresh committed pads, product first messages by fresh Schnorr masks,
/// and the mask sum and round polynomials (whose `h(1)` is not sent) by the Libra mask, for any
/// nonzero `rho`. The simulator therefore samples them uniformly. The linear claims derived
/// from a simulated proof are discharged by the commitment scheme's own simulator.
pub fn simulate_zk_lookup(
    image_len: usize,
    table_len: usize,
    rng: &mut impl ZkRng,
) -> Option<ZkLookupProof> {
    let (image_vars, table_vars) = check_lengths(image_len, table_len)?;
    let mut u = || sample_fq4_from_rng(rng);
    let root_product = [u(), u()];
    let roots = [u(), u(), u(), u()];
    let mut tree = |vars: usize| {
        (0..vars)
            .map(|d| ZkGkrLayer {
                mask_sum: (d > 0).then(&mut u),
                rounds: (0..d).map(|_| [u(), u(), u()]).collect(),
                products: [[u(), u()], [u(), u()], [u(), u()]],
                children: [u(), u(), u(), u()],
            })
            .collect::<Vec<_>>()
    };
    let image = tree(image_vars);
    let table = tree(table_vars);
    Some(ZkLookupProof {
        root_product,
        roots,
        image,
        table,
    })
}

// ---------------------------------------------------------------------------------------------
// Committed wrapper
// ---------------------------------------------------------------------------------------------

/// Transcript labels of the lookup commitments, in absorption order. In Hop 1 these positions
/// are taken by `u_w1`, the remainder commitment that determines the implicit keys, `u_m`, and
/// `u_alg_1`, interleaved with the other Hop 1 commitments as fixed by the protocol.
pub const COMMITMENT_LABELS: [&[u8]; 4] = [b"u_w1", b"u_key", b"u_m", b"u_alg_1"];

/// Absorb the four lookup commitments in the fixed order of [`COMMITMENT_LABELS`].
pub fn absorb_lookup_commitments<H: HidingCommitment>(
    scheme: &H,
    commitments: &Oracles<H::Commitment>,
    tr: &mut Transcript,
) {
    scheme.absorb(COMMITMENT_LABELS[0], &commitments.image_values, tr);
    scheme.absorb(COMMITMENT_LABELS[1], &commitments.image_keys, tr);
    scheme.absorb(COMMITMENT_LABELS[2], &commitments.multiplicities, tr);
    scheme.absorb(COMMITMENT_LABELS[3], &commitments.masks, tr);
}

/// A committed lookup proof: commitments, wire proof, and the discharge of every claim.
pub struct CommittedLookupProof<H: HidingCommitment> {
    pub commitments: Oracles<H::Commitment>,
    pub proof: ZkLookupProof,
    pub discharge: H::Discharge,
}

/// Commit witness and masks, absorb the commitments, prove, and discharge all claims.
pub fn prove_committed_lookup<H: HidingCommitment>(
    scheme: &H,
    table: &[Fq4],
    witness: &LookupWitness<'_>,
    tr: &mut Transcript,
    rng: &mut impl ZkRng,
) -> Option<CommittedLookupProof<H>> {
    let masks = ZkLookupMasks::sample(rng, witness.keys.len(), table.len())?;
    let (cv, ov) = scheme.commit(witness.values, rng);
    let (ck, ok) = scheme.commit(witness.keys, rng);
    let (cm, om) = scheme.commit(witness.multiplicities, rng);
    let (ca, oa) = scheme.commit(masks.scalars(), rng);
    let commitments = Oracles {
        masks: ca,
        image_keys: ck,
        image_values: cv,
        multiplicities: cm,
    };
    absorb_lookup_commitments(scheme, &commitments, tr);
    let (proof, claims) = prove_zk_lookup(table, witness, &masks, tr)?;
    let openings = Oracles {
        masks: &oa,
        image_keys: &ok,
        image_values: &ov,
        multiplicities: &om,
    };
    let discharge = scheme.prove_claims(&openings, &claims.claims, tr, rng);
    Some(CommittedLookupProof {
        commitments,
        proof,
        discharge,
    })
}

/// Verify a committed lookup proof.
pub fn verify_committed_lookup<H: HidingCommitment>(
    scheme: &H,
    table: &[Fq4],
    image_len: usize,
    proof: &CommittedLookupProof<H>,
    tr: &mut Transcript,
) -> bool {
    absorb_lookup_commitments(scheme, &proof.commitments, tr);
    let Some(claims) = verify_zk_lookup(table, image_len, &proof.proof, tr) else {
        return false;
    };
    let c = &proof.commitments;
    let refs = Oracles {
        masks: &c.masks,
        image_keys: &c.image_keys,
        image_values: &c.image_values,
        multiplicities: &c.multiplicities,
    };
    scheme.verify_claims(&refs, &claims.claims, &proof.discharge, tr)
}

mod stream;
pub use stream::A64GkrMode;

#[path = "gkr_logup/bench_support.rs"]
pub mod gkr_bench;

#[cfg(test)]
mod tests;
