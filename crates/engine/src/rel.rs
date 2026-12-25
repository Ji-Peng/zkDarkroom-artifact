//! Structured linear relations over `R_q = Z_q[X]/(X^64 + 1)` with Euclidean witness norm bounds.
//!
//! A `LinearRelation` specifies:
//! - `num_vars`: witness length `N` in ring elements (`y: &[[i16; 64]]`),
//! - `beta_l2`: Euclidean norm bound `||y||_2 <= beta_l2`,
//! - `rows`: full-ring linear equations `<row_k, y> == rhs_k` in `R_q`,
//! - `ct_rows`: constant-term linear equations `ct(<ct_row_j, y>) == rhs_j` in `F_q`.
//!
//! Each row is represented as a sum of compact `RowTerm` operators (dense scaled blocks,
//! streaming AES-128-CTR PRG matrix rows, and gadget-weighted digit blocks) so recursive
//! commitment and cross-term relations avoid materializing public matrices in memory.

use crate::bridge::{conjugate_fq4, Rq4};
use crate::decomp;
use crate::fext::Fq4;
use crate::field::{F, P};
use crate::jl::{self, JL_LIFTS, JL_ZK_RINGS};
use crate::mac16::{Mac16Acc, RqNtt, RqNttAcc};
use crate::prg::Aes128Key;
use crate::ring::{reduce_u128, splitmix64, Rq, D};
use crate::sumcheck_ext::{
    eq_table_ext, CubicUniSumMask4, ExactNormZkFinalClaim, QuadSchnorrLinearClaim4,
};
use crate::xof::Shake256;
pub use crate::shared_agg::ExtraNttTerm;
use std::sync::atomic::{AtomicU64, Ordering};
use crate::clock::Instant;

#[path = "l0_kernels.rs"]
pub(crate) mod l0_kernels;
#[doc(hidden)]
pub use l0_kernels::l0_bench;

/// Whether Level-0 aggregation and projection should follow the baseline pre-SIMD execution flow
/// (true on macOS AArch64 targets without `cfg(zkd_slow_mul64)` unless an explicit `ZKD_A64_L0_*`
/// override is set).
#[inline]
pub(crate) fn use_legacy_l0_flow() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        l0_kernels::a64_l0_legacy_flow()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether verifier/upstream block-reused NTT aggregation folds `c_ntt` directly into `phi_c`.
#[inline]
pub(crate) fn use_folded_phi_c_agg() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        !l0_kernels::a64_l0_legacy_flow() && l0_kernels::a64_l0_folded_phic()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        true
    }
}

/// Representation in which a public PRG lattice matrix is sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatrixDomain {
    /// Coefficient-domain sampling (`expand_ring_elt`); used by camera (Hop 0) commitment matrices.
    Coeff,
    /// Evaluation-domain (incomplete NTT / CRT-slot) sampling (`expand_rq_ntt`); used by hop-proof
    /// public matrices.
    Ntt,
}

impl MatrixDomain {
    /// Derive and expand the AES-128 key for a 64-bit matrix seed in this domain.
    #[inline]
    pub fn key_from_seed(self, seed: u64) -> Aes128Key {
        match self {
            MatrixDomain::Coeff => Aes128Key::from_seed(seed),
            MatrixDomain::Ntt => Aes128Key::from_seed_ntt(seed),
        }
    }

    /// Derive and expand the AES-128 key for a 256-bit matrix seed in this domain.
    #[inline]
    pub fn key_from_seed_256(self, seed: &[u8; 32]) -> Aes128Key {
        match self {
            MatrixDomain::Coeff => Aes128Key::from_seed_256(seed),
            MatrixDomain::Ntt => Aes128Key::from_seed_256_ntt(seed),
        }
    }

    /// Expand matrix entry `(row, col)` into evaluation (`RqNtt`) form.
    #[inline(always)]
    pub fn expand_ntt(self, key: &Aes128Key, row: usize, col: usize) -> RqNtt {
        match self {
            MatrixDomain::Coeff => {
                let rq = key.expand_ring_elt(row, col);
                if use_legacy_l0_flow() {
                    RqNtt::forward(&rq)
                } else {
                    l0_kernels::rq_forward(&rq)
                }
            }
            MatrixDomain::Ntt => key.expand_rq_ntt(row, col),
        }
    }

    /// Expand matrix entry `(row, col)` directly into `dst` in evaluation (`RqNtt`) form.
    #[inline(always)]
    pub fn expand_ntt_into(self, key: &Aes128Key, row: usize, col: usize, dst: &mut RqNtt) {
        match self {
            MatrixDomain::Coeff => {
                let mut rq = Rq::zero();
                key.expand_ring_elt_into(row, col, &mut rq);
                *dst = if use_legacy_l0_flow() {
                    RqNtt::forward(&rq)
                } else {
                    l0_kernels::rq_forward(&rq)
                };
            }
            MatrixDomain::Ntt => key.expand_rq_ntt_into(row, col, dst),
        }
    }

    /// Expand matrix entry `(row, col)` into coefficient (`Rq`) form.
    #[inline(always)]
    pub fn expand_rq(self, key: &Aes128Key, row: usize, col: usize) -> Rq {
        match self {
            MatrixDomain::Coeff => key.expand_ring_elt(row, col),
            MatrixDomain::Ntt => key.expand_rq_ntt(row, col).inverse(),
        }
    }
}

/// Derive a deterministic 64-bit AES-128-CTR matrix seed for `(pp_seed, level, role)` via
/// `SHAKE256("zkdrk-matrix-seed-v2" || pp_seed || [level] || (role.len() as u64).to_le_bytes() || role)`.
pub fn derive_matrix_seed(pp_seed: &[u8; 32], level: u8, role: &[u8]) -> u64 {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-matrix-seed-v2");
    xof.absorb(pp_seed);
    xof.absorb(&[level]);
    xof.absorb(&(role.len() as u64).to_le_bytes());
    xof.absorb(role);
    let mut buf = [0u8; 8];
    xof.squeeze(&mut buf);
    u64::from_le_bytes(buf)
}

/// Derive a deterministic 64-bit AES-128-CTR NTT-domain matrix seed for `(pp_seed, level, role)` via
/// `SHAKE256("zkdrk-matrix-seed-ntt-v1" || pp_seed || [level] || (role.len() as u64).to_le_bytes() || role)`.
pub fn derive_matrix_seed_ntt(pp_seed: &[u8; 32], level: u8, role: &[u8]) -> u64 {
    if let Some(shared) = shared_role(level, role, SHARED_ROLES_64) {
        let b = shared_matrix_seed(shared, 8);
        return u64::from_le_bytes(b[..8].try_into().expect("eight bytes"));
    }
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-matrix-seed-ntt-v1");
    xof.absorb(pp_seed);
    xof.absorb(&[level]);
    xof.absorb(&(role.len() as u64).to_le_bytes());
    xof.absorb(role);
    let mut buf = [0u8; 8];
    xof.squeeze(&mut buf);
    u64::from_le_bytes(buf)
}

/// Derive a deterministic 256-bit AES-128-CTR matrix seed for `(pp_seed, level, role)` via
/// `SHAKE256("zkdrk-matrix-seed-256-v1" || pp_seed || [level] || (role.len() as u64).to_le_bytes() || role)`.
///
/// Feeds `prg::Aes128Key::from_seed_256` (which derives the 128-bit AES key via SHAKE256)
/// without truncating the matrix seed to 64 bits.
pub fn derive_matrix_seed_256(pp_seed: &[u8; 32], level: u8, role: &[u8]) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-matrix-seed-256-v1");
    xof.absorb(pp_seed);
    xof.absorb(&[level]);
    xof.absorb(&(role.len() as u64).to_le_bytes());
    xof.absorb(role);
    let mut buf = [0u8; 32];
    xof.squeeze(&mut buf);
    buf
}

/// Derive a deterministic 256-bit AES-128-CTR NTT-domain matrix seed for `(pp_seed, level, role)` via
/// `SHAKE256("zkdrk-matrix-seed-256-ntt-v1" || pp_seed || [level] || (role.len() as u64).to_le_bytes() || role)`.
///
/// Feeds `prg::Aes128Key::from_seed_256_ntt` without truncating the matrix seed to 64 bits.
pub fn derive_matrix_seed_256_ntt(pp_seed: &[u8; 32], level: u8, role: &[u8]) -> [u8; 32] {
    if let Some(shared) = shared_role(level, role, SHARED_ROLES_256) {
        return shared_matrix_seed(shared, 32);
    }
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-matrix-seed-256-ntt-v1");
    xof.absorb(pp_seed);
    xof.absorb(&[level]);
    xof.absorb(&(role.len() as u64).to_le_bytes());
    xof.absorb(role);
    let mut buf = [0u8; 32];
    xof.squeeze(&mut buf);
    buf
}

thread_local! {
    static SHARED_MATRICES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Profile switch (default on): the public matrices of all hop commitments and root-relation
/// objects built on this thread afterwards are prefixes of one fixed matrix per role (inner,
/// outer, outer blinding, partial evaluation, evaluation blinding), so the aggregation of a root
/// relation can use rank-one challenges (see [`crate::shared_agg`]). Off derives one matrix per
/// object from its own parameter seed. Prover and verifier must derive their profiles under the
/// same setting; the root level header binds it into the transcript.
pub fn set_shared_matrices(on: bool) {
    SHARED_MATRICES.with(|f| f.set(on));
}

/// Current setting of [`set_shared_matrices`] on this thread.
pub fn shared_matrices_enabled() -> bool {
    SHARED_MATRICES.with(|f| f.get())
}

/// Role of a shared public matrix (one matrix per role; every object uses a prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SharedMatrixRole {
    /// Inner commitment matrix `A`.
    Inner = 0,
    /// Outer commitment matrix `B`.
    Outer = 1,
    /// Blinding matrix of an outer commitment.
    OuterBlind = 2,
    /// Partial-evaluation commitment matrix `D`.
    Eval = 3,
    /// Blinding matrix of a partial-evaluation commitment.
    EvalBlind = 4,
}

/// Level-0 roles with 64-bit seeds that use the shared matrices.
pub const SHARED_ROLES_64: &[(&[u8], SharedMatrixRole)] = {
    use SharedMatrixRole::*;
    &[
        (b"hop_A", Inner), (b"rgb_A", Inner), (b"ed_Arem", Inner), (b"ed_Aw1", Inner),
        (b"ed_Aremd", Inner), (b"dct_Arem", Inner), (b"hop2_Arem", Inner), (b"hop3_Arem", Inner),
        (b"hop_B", Outer), (b"rgb_B", Outer), (b"ed_Brem", Outer), (b"ed_Bw1", Outer),
        (b"ed_Bremd", Outer), (b"dct_Brem", Outer), (b"hop2_Brem", Outer), (b"hop3_Brem", Outer),
        (b"ed_Dw", Eval), (b"ed_Drem", Eval), (b"dct_Dw", Eval), (b"dct_Dout", Eval),
        (b"dct_Drem", Eval), (b"hop2_Din", Eval), (b"hop2_Dout", Eval), (b"hop2_div_Din", Eval),
        (b"hop2_div_Dout", Eval), (b"hop2_div_Drem", Eval), (b"hop3_sel_Din", Eval),
        (b"hop3_div_Din", Eval), (b"hop3_div_Drem", Eval),
    ]
};

/// Level-0 roles with 256-bit seeds (zero-knowledge objects) that use the shared matrices.
pub const SHARED_ROLES_256: &[(&[u8], SharedMatrixRole)] = {
    use SharedMatrixRole::*;
    &[
        (b"cam_Bv_blind", OuterBlind), (b"zk_ed_Bw1_blind", OuterBlind),
        (b"zk_ed_Brem_blind", OuterBlind), (b"zk_ed_Bremd_blind", OuterBlind),
        (b"zk_dct_Brem_blind", OuterBlind), (b"zk_hop2_div_Brem_blind", OuterBlind),
        (b"zk_hop3_div_Brem_blind", OuterBlind),
        (b"zk_ed_Dw1", Eval), (b"zk_ed_Drem", Eval), (b"zk_ed_Dw", Eval), (b"zk_ed_Dalg", Eval),
        (b"zk_ed_Dout", Eval), (b"zk_ed_Dremd", Eval), (b"zk_ed_Dalgd", Eval),
        (b"zk_dct_Dw", Eval), (b"zk_dct_Dout", Eval), (b"zk_dct_Drem", Eval),
        (b"zk_dct_Dalg", Eval), (b"zk_hop2_Din", Eval), (b"zk_hop2_Dout", Eval),
        (b"zk_hop2_Dalg", Eval), (b"zk_hop2_div_Din", Eval), (b"zk_hop2_div_Dout", Eval),
        (b"zk_hop2_div_Drem", Eval), (b"zk_hop2_div_Dalg", Eval), (b"zk_hop3_sel_Din", Eval),
        (b"zk_hop3_sel_Dalg", Eval), (b"zk_hop3_div_Din", Eval), (b"zk_hop3_div_Drem", Eval),
        (b"zk_hop3_div_Dalg", Eval),
        (b"zk_ed_Dw1_blind", EvalBlind), (b"zk_ed_Drem_blind", EvalBlind),
        (b"zk_ed_Dw_blind", EvalBlind), (b"zk_ed_Dalg_blind", EvalBlind),
        (b"zk_ed_Dout_blind", EvalBlind), (b"zk_ed_Dremd_blind", EvalBlind),
        (b"zk_ed_Dalgd_blind", EvalBlind), (b"zk_dct_Dw_blind", EvalBlind),
        (b"zk_dct_Dout_blind", EvalBlind), (b"zk_dct_Drem_blind", EvalBlind),
        (b"zk_dct_Dalg_blind", EvalBlind), (b"zk_hop2_Din_blind", EvalBlind),
        (b"zk_hop2_Dout_blind", EvalBlind), (b"zk_hop2_Dalg_blind", EvalBlind),
        (b"zk_hop2_div_Din_blind", EvalBlind), (b"zk_hop2_div_Dout_blind", EvalBlind),
        (b"zk_hop2_div_Drem_blind", EvalBlind), (b"zk_hop2_div_Dalg_blind", EvalBlind),
        (b"zk_hop3_sel_Din_blind", EvalBlind), (b"zk_hop3_sel_Dalg_blind", EvalBlind),
        (b"zk_hop3_div_Din_blind", EvalBlind), (b"zk_hop3_div_Drem_blind", EvalBlind),
        (b"zk_hop3_div_Dalg_blind", EvalBlind),
    ]
};

fn shared_role(level: u8, role: &[u8], table: &[(&[u8], SharedMatrixRole)]) -> Option<SharedMatrixRole> {
    if level != 0 || !shared_matrices_enabled() {
        return None;
    }
    table.iter().find(|(r, _)| *r == role).map(|&(_, s)| s)
}

/// Seed of the shared matrix of `role` with `len`-byte seeds:
/// `SHAKE256("zkdrk-shared-matrix-v1" || [len] || [role])`.
fn shared_matrix_seed(role: SharedMatrixRole, len: u8) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.absorb(b"zkdrk-shared-matrix-v1");
    xof.absorb(&[len, role as u8]);
    let mut buf = [0u8; 32];
    xof.squeeze(&mut buf);
    buf
}

/// Derive and expand the AES-128-CTR round keys for `(pp_seed, level, role)` directly from its
/// 256-bit SHAKE256 matrix seed.
pub fn derive_matrix_key_256(pp_seed: &[u8; 32], level: u8, role: &[u8]) -> Aes128Key {
    Aes128Key::from_seed_256(&derive_matrix_seed_256(pp_seed, level, role))
}

/// Base-field linear weights `[w0, w1, w2, w3]` such that for any `x = x0 + x1*u + x2*v + x3*uv`
/// in `F_{q^4} = F_q[u, v] / (u^2 - 3, v^2 - u)`, the `limb`-th base coordinate of `e * x`
/// (`limb in 0..4` for basis `(1, u, v, uv)`) equals `w0*x0 + w1*x1 + w2*x2 + w3*x3`.
#[inline]
pub fn fq4_limb_weights(e: Fq4, limb: u8) -> [F; 4] {
    let [e0, e1, e2, e3] = e.to_base_coeffs();
    match limb {
        0 => [e0, e1.mul_eta(), e3.mul_eta(), e2.mul_eta()],
        1 => [e1, e0, e2, e3.mul_eta()],
        2 => [e2, e3.mul_eta(), e0, e1.mul_eta()],
        3 => [e3, e2, e1, e0],
        other => panic!("Fq4 limb index {other} out of range (expected 0..4)"),
    }
}

/// Multiplicative identity `1 + 0*X + ... + 0*X^{D-1}` in `R_q`.
#[inline]
pub fn rq_one() -> Rq {
    let mut coeffs = [F::ZERO; D];
    coeffs[0] = F::ONE;
    Rq(coeffs)
}

/// Returns `true` iff every coefficient of `r` is canonical (`< P`).
#[inline]
pub fn is_canonical_rq(r: &Rq) -> bool {
    r.0.iter().all(|c| c.is_canonical())
}

/// Negate a ring element coefficient-wise in `R_q`.
#[inline]
pub fn neg_rq(r: &Rq) -> Rq {
    let mut out = [F::ZERO; D];
    for k in 0..D {
        out[k] = r.0[k].neg();
    }
    Rq(out)
}

/// Scale a ring element coefficient-wise by a base-field scalar `s in F_q`.
#[inline]
pub fn scale_rq(r: &Rq, s: F) -> Rq {
    if s == F::ONE {
        return *r;
    }
    if s == F::ZERO {
        return Rq::zero();
    }
    let mut out = [F::ZERO; D];
    for k in 0..D {
        out[k] = r.0[k].mul(s);
    }
    Rq(out)
}

/// Convert a signed `i64` to its canonical residue in `F_q`.
#[inline]
pub fn i64_to_f(v: i64) -> F {
    if v >= 0 {
        F::from_u64(v as u64)
    } else {
        F::from_u64(v.unsigned_abs()).neg()
    }
}

/// Convert a signed `i32` to its canonical residue in `F_q`.
#[inline]
pub fn i32_to_f(v: i32) -> F {
    if v >= 0 {
        F(v as u64)
    } else {
        F(P - (v.unsigned_abs() as u64))
    }
}

/// Lift a signed `i32` polynomial to `R_q`.
#[inline]
pub fn i32_poly_to_rq(poly: &[i32; D]) -> Rq {
    let mut coeffs = [F::ZERO; D];
    for k in 0..D {
        coeffs[k] = i32_to_f(poly[k]);
    }
    Rq(coeffs)
}

/// Recompose a slice of signed `i32` digit polynomials `[d_0, d_1, ...]` in base `b = 2^log_base`
/// into `sum_i d_i * b^i` in `R_q`.
pub fn recompose_i32(digits: &[[i32; D]], log_base: u32) -> Rq {
    assert!(
        (1..64).contains(&log_base),
        "log_base must be in 1..64, got {log_base}"
    );
    let base_f = F::from_u64(1u64 << log_base);
    let mut out = [F::ZERO; D];
    for digit_poly in digits.iter().rev() {
        for k in 0..D {
            out[k] = out[k].mul(base_f).add(i32_to_f(digit_poly[k]));
        }
    }
    Rq(out)
}

/// Upper-triangular pair index `(i, j)` (`0 <= i <= j < r`) in row-major order.
#[inline]
pub fn pair_index(r: usize, i: usize, j: usize) -> usize {
    debug_assert!(i <= j && j < r);
    i * (2 * r - i + 1) / 2 + (j - i)
}

/// Number of `F_{q^4}` scalars packed into one 64-coefficient ring element (`64 / 4 = 16`).
pub const FQ4_PER_RING: usize = D / 4;

const _: () = assert!(FQ4_PER_RING * 4 == D);

/// Number of ring elements required to pack `num_scalars` `F_{q^4}` scalars (`ceil(num_scalars / 16)`).
#[inline]
pub const fn packed_fq4_rings(num_scalars: usize) -> usize {
    num_scalars.div_ceil(FQ4_PER_RING)
}

/// Pack `F_{q^4}` scalars into `ceil(scalars.len() / 16)` ring elements (4 consecutive base-field
/// limbs per scalar, zero-padding any trailing unused slots in the final ring element).
pub fn pack_fq4_scalars(scalars: &[Fq4]) -> Vec<Rq> {
    let n_rings = packed_fq4_rings(scalars.len());
    let mut rings = vec![Rq::zero(); n_rings];
    for (idx, &s) in scalars.iter().enumerate() {
        debug_assert!(s.is_canonical(), "non-canonical Fq4 scalar in pack_fq4_scalars");
        let r = idx / FQ4_PER_RING;
        let k0 = (idx % FQ4_PER_RING) * 4;
        let limbs = s.to_base_coeffs();
        rings[r].0[k0..k0 + 4].copy_from_slice(&limbs);
    }
    rings
}

/// Unpack `num_scalars` `F_{q^4}` scalars from packed ring elements produced by [`pack_fq4_scalars`].
pub fn unpack_fq4_scalars(rings: &[Rq], num_scalars: usize) -> Vec<Fq4> {
    assert!(
        rings.len() >= packed_fq4_rings(num_scalars),
        "packed ring slice too short for {num_scalars} Fq4 scalars"
    );
    let mut out = Vec::with_capacity(num_scalars);
    for idx in 0..num_scalars {
        let r = idx / FQ4_PER_RING;
        let k0 = (idx % FQ4_PER_RING) * 4;
        let c = &rings[r].0;
        out.push(Fq4::from_base_coeffs(c[k0], c[k0 + 1], c[k0 + 2], c[k0 + 3]));
    }
    out
}

/// Monomial `m(X) in R_q = F_q[X]/(X^64 + 1)` such that for every polynomial
/// `p(X) = sum_{j=0}^{63} p_j X^j`, the constant term satisfies `ct(m(X) * p(X)) == scale * p[coeff_idx]`.
///
/// Explicitly: `scale * 1` for `coeff_idx == 0`, and `-scale * X^{64 - coeff_idx}` for
/// `1 <= coeff_idx < 64` (since `X^{64} == -1`).
#[inline]
pub fn coeff_extract_monomial(coeff_idx: usize, scale: F) -> Rq {
    assert!(coeff_idx < D, "coeff_idx {coeff_idx} out of range (expected 0..{D})");
    if scale == F::ZERO {
        return Rq::zero();
    }
    let mut coeffs = [F::ZERO; D];
    if coeff_idx == 0 {
        coeffs[0] = scale;
    } else {
        coeffs[D - coeff_idx] = scale.neg();
    }
    Rq(coeffs)
}

/// Public layout describing a contiguous block of `F_{q^4}` scalars packed into ring elements
/// and gadget-decomposed inside a witness vector.
///
/// The block starts at witness ring index `offset` (containing `digits`-element decompositions
/// of consecutive packed ring elements in base `2^log_base`), with the logical scalar slice
/// starting at scalar index `scalar_base` within the packed block and spanning `num_scalars`
/// `F_{q^4}` scalars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedFq4GadgetSpec {
    /// Starting ring-element offset in the witness of ring 0 of the packed gadget block.
    pub offset: usize,
    /// Balanced gadget log-base `log_2(b)` in `1..=16`.
    pub log_base: u32,
    /// Balanced digit count per packed ring element.
    pub digits: usize,
    /// First logical `F_{q^4}` scalar index within the packed block (`0` for standalone blocks;
    /// nonzero when sharing a multi-purpose packed commitment such as `u_alg`).
    pub scalar_base: usize,
    /// Number of logical `F_{q^4}` scalars addressed by this spec.
    pub num_scalars: usize,
}

impl PackedFq4GadgetSpec {
    /// Total number of packed ring elements covered up through `scalar_base + num_scalars`.
    #[inline]
    pub fn total_rings(&self) -> Option<usize> {
        let end_scalar = self.scalar_base.checked_add(self.num_scalars)?;
        Some(packed_fq4_rings(end_scalar))
    }

    /// Check that all gadget digit positions referenced by this spec lie within `0..num_vars`.
    pub fn in_bounds(&self, num_vars: usize) -> bool {
        if !(1..=16).contains(&self.log_base) || self.digits == 0 {
            return false;
        }
        let Some(n_rings) = self.total_rings() else {
            return false;
        };
        let Some(total_digits) = n_rings.checked_mul(self.digits) else {
            return false;
        };
        self.offset
            .checked_add(total_digits)
            .is_some_and(|end| end <= num_vars)
    }
}

/// Build a single `RowTerm::GadgetWeighted` whose constant term on a witness equals the `limb`-th
/// base-field coordinate (`limb in 0..4`) of `sum_{(local_idx, coeff)} coeff * s[local_idx]` for
/// `F_{q^4}` scalars `s` packed according to `spec`.
///
/// Weights targeting the same packed ring element are combined into one `(ring_off, Rq)` entry
/// using exact coefficient-extracting monomials.
pub fn gadget_weighted_packed_fq4_term(
    spec: &PackedFq4GadgetSpec,
    terms: &[(usize, Fq4)],
    limb: u8,
) -> RowTerm {
    assert!(limb < 4, "Fq4 limb index {limb} out of range (expected 0..4)");
    assert!(spec.digits >= 1, "spec.digits must be >= 1");

    let mut by_ring: Vec<(usize, Rq)> = Vec::new();
    for &(local_idx, coeff) in terms {
        assert!(
            local_idx < spec.num_scalars,
            "local scalar index {local_idx} out of range (num_scalars = {})",
            spec.num_scalars
        );
        if coeff == Fq4::ZERO {
            continue;
        }
        let abs_idx = spec.scalar_base + local_idx;
        let ring_idx = abs_idx / FQ4_PER_RING;
        let slot_base = (abs_idx % FQ4_PER_RING) * 4;
        let w = fq4_limb_weights(coeff, limb);

        let dst = if let Some(pos) = by_ring.iter().position(|&(r, _)| r == ring_idx) {
            &mut by_ring[pos].1
        } else {
            by_ring.push((ring_idx, Rq::zero()));
            &mut by_ring.last_mut().unwrap().1
        };
        for a in 0..4 {
            if w[a] == F::ZERO {
                continue;
            }
            let k = slot_base + a;
            if k == 0 {
                dst.0[0] = dst.0[0].add(w[a]);
            } else {
                dst.0[D - k] = dst.0[D - k].sub(w[a]);
            }
        }
    }

    by_ring.sort_unstable_by_key(|&(r, _)| r);
    let entries: Vec<(usize, Rq)> = by_ring
        .into_iter()
        .filter(|(_, rq)| *rq != Rq::zero())
        .map(|(ring_idx, rq)| (spec.offset + ring_idx * spec.digits, rq))
        .collect();

    RowTerm::GadgetWeighted {
        log_base: spec.log_base,
        digits: spec.digits,
        entries,
    }
}

/// Build the 4 base-field `RowTerm::MleEvalFq4` terms (`limb = 0..4`) whose constant terms on a
/// witness slice `y[offset .. offset + len]` equal the 4 base-field limbs of
/// `scale_fq4 * Y~(sigma)`, where `sigma` has length `ell >= 6` and `64 * len <= 2^ell`.
pub fn build_mle_eval_ct_terms(
    sigma: &[Fq4],
    scale_fq4: Fq4,
    offset: usize,
    len: usize,
) -> [RowTerm; 4] {
    assert!(
        sigma.len() >= 6 && sigma.len() < usize::BITS as usize,
        "sigma length {} must lie in [6, usize::BITS)",
        sigma.len()
    );
    let rho_in = sigma[6..].to_vec();
    let cap = 1usize << rho_in.len();
    assert!(
        len <= cap,
        "witness ring length {len} exceeds 2^(sigma.len() - 6) = {cap}"
    );

    let e_coeff_vec = eq_table_ext(&sigma[..6]);
    let mut e_coeff = [Fq4::ZERO; D];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g_arr = conjugate_fq4(&e_coeff);
    let mut g_c = [[F::ZERO; D]; 4];
    for k in 0..D {
        let limbs = g_arr[k].to_base_coeffs();
        for s in 0..4 {
            g_c[s][k] = limbs[s];
        }
    }
    let g_scaled = Rq4 {
        c: [Rq(g_c[0]), Rq(g_c[1]), Rq(g_c[2]), Rq(g_c[3])],
    }
    .scale_fq4(scale_fq4);

    std::array::from_fn(|limb| RowTerm::MleEvalFq4 {
        g: g_scaled,
        rho_in: rho_in.clone(),
        limb: limb as u8,
        offset,
        len,
        scale: F::ONE,
    })
}

/// Compile the 8 base-field constant-term rows (`2` `F_{q^4}` equations) enforcing a 3-scalar
/// bimodal JL sign Schnorr proof `ct(G(b_hat))^2 == 1 (mod q)`:
/// - Rows `0..4`: `mu_{b,0} + chi * mu_{b,1} == claim.quad_rhs`
/// - Rows `4..8`: `delta_b + chi * ct(G(b_hat)) == claim.bind_rhs`
///
/// Expects `sign_mask_spec` to address the 3 packed `F_{q^4}` scalars `[delta_b, mu_{b,0}, mu_{b,1}]`
/// and `b_hat_offset` to point at the `digits`-element base-`2^log_base` decomposition of `b`.
pub fn sign_schnorr_ct_rows(
    b_hat_offset: usize,
    sign_mask_spec: &PackedFq4GadgetSpec,
    log_base: u32,
    digits: usize,
    claim: &QuadSchnorrLinearClaim4,
) -> [CtRow; 8] {
    assert_eq!(
        sign_mask_spec.num_scalars, 3,
        "sign_mask_spec must address exactly 3 Fq4 scalars [delta_b, mu_b0, mu_b1]"
    );
    let quad_rhs = claim.quad_rhs.to_base_coeffs();
    let bind_rhs = claim.bind_rhs.to_base_coeffs();
    let chi_limbs = claim.chi.to_base_coeffs();

    std::array::from_fn(|idx| {
        if idx < 4 {
            let limb = idx as u8;
            let mask_term = gadget_weighted_packed_fq4_term(
                sign_mask_spec,
                &[(1, Fq4::ONE), (2, claim.chi)],
                limb,
            );
            CtRow::new(vec![mask_term], quad_rhs[idx])
        } else {
            let limb = (idx - 4) as u8;
            let delta_term =
                gadget_weighted_packed_fq4_term(sign_mask_spec, &[(0, Fq4::ONE)], limb);
            let mut terms = vec![delta_term];
            let chi_l = chi_limbs[idx - 4];
            if chi_l != F::ZERO {
                terms.push(RowTerm::GadgetScalarWeighted {
                    log_base,
                    digits,
                    entries: vec![(b_hat_offset, chi_l)],
                });
            }
            CtRow::new(terms, bind_rhs[idx - 4])
        }
    })
}

/// Compile the 8 base-field constant-term rows (`2` `F_{q^4}` equations) enforcing the linearized
/// final claim of exact-norm cubic `SC_norm` + 3-scalar `Y`-Schnorr on a witness of length
/// `witness_len` ring elements:
/// - Rows `0..4`: `mu_{Y,0} + chi * mu_{Y,1} - chi^2 * rho * g_norm(sigma) == claim.schnorr.quad_rhs`
/// - Rows `4..8`: `delta_Y + chi * Y~(sigma) == claim.schnorr.bind_rhs`
///
/// Expects `norm_mask_spec` to address the `4 + 3 * sigma.len()` packed `F_{q^4}` scalars
/// `[g_norm.to_scalars() || delta_Y, mu_{Y,0}, mu_{Y,1}]`.
pub fn exact_norm_schnorr_ct_rows(
    witness_len: usize,
    norm_mask_spec: &PackedFq4GadgetSpec,
    claim: &ExactNormZkFinalClaim,
) -> [CtRow; 8] {
    let g_weights = CubicUniSumMask4::eval_weights(&claim.sumcheck.sigma);
    let g_len = g_weights.len();
    assert_eq!(
        norm_mask_spec.num_scalars,
        g_len + 3,
        "norm_mask_spec must address (1 + 3*ell) + 3 = {} Fq4 scalars",
        g_len + 3
    );

    let neg_chi_sq_rho = claim.schnorr.chi_sq.mul(claim.sumcheck.rho).neg();
    let mut quad_scalars = Vec::with_capacity(g_len + 2);
    for (t, &wt) in g_weights.iter().enumerate() {
        quad_scalars.push((t, neg_chi_sq_rho.mul(wt)));
    }
    quad_scalars.push((g_len + 1, Fq4::ONE)); // mu_{Y,0}
    quad_scalars.push((g_len + 2, claim.schnorr.chi)); // mu_{Y,1}

    let quad_rhs = claim.schnorr.quad_rhs.to_base_coeffs();
    let bind_rhs = claim.schnorr.bind_rhs.to_base_coeffs();
    let mle_terms =
        build_mle_eval_ct_terms(&claim.sumcheck.sigma, claim.schnorr.chi, 0, witness_len);

    std::array::from_fn(|idx| {
        if idx < 4 {
            let limb = idx as u8;
            let term = gadget_weighted_packed_fq4_term(norm_mask_spec, &quad_scalars, limb);
            CtRow::new(vec![term], quad_rhs[idx])
        } else {
            let l = idx - 4;
            let delta_term =
                gadget_weighted_packed_fq4_term(norm_mask_spec, &[(g_len, Fq4::ONE)], l as u8);
            CtRow::new(vec![delta_term, mle_terms[l].clone()], bind_rhs[l])
        }
    })
}

/// Build the ZK fold diagonal-and-lift-sum ring row (Row 4a) across chunks `i in [0, r)`:
///
/// `sum_{i=0}^{r-1} G(h_hat_{ii}) + sum_{k=0}^{2} lift_alphas[k] * (<Omega_k, G(y_jl_hat)>`
/// `+ G(g_lift_hat_k) - lift_sign_scalars[k] * G(b_hat)) == b_agg`.
#[allow(clippy::too_many_arguments)]
pub fn build_zk_fold_row4a(
    r: usize,
    log_base: u32,
    digits: usize,
    h_off: usize,
    y_jl_off: usize,
    g_lift_off: usize,
    b_hat_off: usize,
    lift_alphas: &[Rq; JL_LIFTS],
    lift_omegas_rq: &[[Rq; JL_ZK_RINGS]; JL_LIFTS],
    lift_sign_scalars: &[F; JL_LIFTS],
    b_agg: Rq,
) -> LinearRow {
    let one = rq_one();
    let mut entries = Vec::with_capacity(r + JL_ZK_RINGS + JL_LIFTS + 1);

    // 1. Diagonal cross-terms sum_{i=0}^{r-1} G(h_hat_{ii}).
    for i in 0..r {
        entries.push((h_off + pair_index(r, i, i) * digits, one));
    }

    let lift_alphas_ntt: [RqNtt; JL_LIFTS] = std::array::from_fn(|k| RqNtt::forward(&lift_alphas[k]));

    // 2. JL mask lift terms sum_{k=0}^2 alpha_{K+k} * <Omega_k, G(y_jl_hat)>.
    for u in 0..JL_ZK_RINGS {
        let mut acc = RqNttAcc::new();
        for k in 0..JL_LIFTS {
            acc.mac(&lift_alphas_ntt[k], &RqNtt::forward(&lift_omegas_rq[k][u]));
        }
        let weight = acc.finish_rq();
        if weight != Rq::zero() {
            entries.push((y_jl_off + u * digits, weight));
        }
    }

    // 3. Constant-term lift masks sum_{k=0}^2 alpha_{K+k} * G(g_lift_hat_k).
    for k in 0..JL_LIFTS {
        if lift_alphas[k] != Rq::zero() {
            entries.push((g_lift_off + k * digits, lift_alphas[k]));
        }
    }

    // 4. Lift-sign term -sum_{k=0}^2 (<omega_k, p_JL> * alpha_{K+k}) * G(b_hat).
    let mut sign_weight = Rq::zero();
    for k in 0..JL_LIFTS {
        let scaled = scale_rq(&lift_alphas[k], lift_sign_scalars[k].neg());
        sign_weight = sign_weight.add(&scaled);
    }
    if sign_weight != Rq::zero() {
        entries.push((b_hat_off, sign_weight));
    }

    LinearRow::new(
        vec![RowTerm::GadgetWeighted { log_base, digits, entries }],
        b_agg,
    )
}

/// Row 4a of a block-reused projection level:
///
/// `sum_{i<r} G(h_hat_{ii}) + sum_{k<3} alpha_k (G(g_lift_hat_k)`
/// `- sum_{b,u} gamma_{k,b} Omega_k[u] P_{b,u}) == b_agg`, where `P_{b,u} = p_lo + 256 p_mid +
/// 65536 p_top` at ring `8 b + u` of the committed digit planes.
#[allow(clippy::too_many_arguments)]
pub fn build_zk_fold_row4a_tower(
    r: usize,
    log_base: u32,
    digits: usize,
    h_off: usize,
    g_lift_off: usize,
    planes: (usize, usize, usize),
    lift_alphas: &[Rq; JL_LIFTS],
    omega_rings: &[[Rq; JL_ZK_RINGS]; JL_LIFTS],
    gammas: &[Vec<F>; JL_LIFTS],
    b_agg: Rq,
) -> LinearRow {
    let one = rq_one();
    let (top_off, mid_off, lo_off) = planes;
    let mut entries = Vec::with_capacity(r + JL_LIFTS);
    for i in 0..r {
        entries.push((h_off + pair_index(r, i, i) * digits, one));
    }
    for k in 0..JL_LIFTS {
        if lift_alphas[k] != Rq::zero() {
            entries.push((g_lift_off + k * digits, lift_alphas[k]));
        }
    }
    let ao: [[RqNtt; JL_ZK_RINGS]; JL_LIFTS] = std::array::from_fn(|k| {
        let a = RqNtt::forward(&lift_alphas[k]);
        std::array::from_fn(|u| a.mul(&RqNtt::forward(&omega_rings[k][u])))
    });
    let n_blocks = gammas[0].len();
    let s_mid = F(256);
    let s_top = F(65_536);
    let mut plane_entries = Vec::with_capacity(3 * n_blocks * JL_ZK_RINGS);
    for b in 0..n_blocks {
        for u in 0..JL_ZK_RINGS {
            let mut acc = RqNtt::zero();
            for k in 0..JL_LIFTS {
                add_rq_ntt(&mut acc, &ao[k][u].scale(gammas[k][b]));
            }
            let w = neg_rq(&acc.inverse());
            if w == Rq::zero() {
                continue;
            }
            let ring = b * JL_ZK_RINGS + u;
            plane_entries.push((top_off + ring, scale_rq(&w, s_top)));
            plane_entries.push((mid_off + ring, scale_rq(&w, s_mid)));
            plane_entries.push((lo_off + ring, w));
        }
    }
    LinearRow::new(
        vec![
            RowTerm::GadgetWeighted { log_base, digits, entries },
            RowTerm::GadgetWeighted { log_base: jl::JL_TOWER_LOG_BASE, digits: 1, entries: plane_entries },
        ],
        b_agg,
    )
}

/// Build the folded quadratic cross-term check ring row (Row 4b) across chunks `i in [0, r)`:
///
/// `sum_{i=0}^{r-1} c_i * <phi_i, z> - sum_{i=0}^{r-1} c_i^2 * G(h_hat_{ii})`
/// `- sum_{0 <= i < j < r} c_i * c_j * G(h_hat_{ij}) == 0`.
#[allow(clippy::too_many_arguments)]
pub fn build_zk_fold_row4b(
    r: usize,
    log_base: u32,
    digits: usize,
    z0_off: usize,
    split_z1: Option<(usize, i64)>,
    h_off: usize,
    phi_c: Vec<Rq>,
    c_rq: &[Rq],
) -> LinearRow {
    assert_eq!(c_rq.len(), r, "c_rq length must equal chunk count r");
    let c_ntt: Vec<RqNtt> = c_rq.iter().map(RqNtt::forward).collect();
    let h_count = r * (r + 1) / 2;
    let mut cross_entries = Vec::with_capacity(h_count);
    for i in 0..r {
        let c_sq_neg = neg_rq(&c_ntt[i].mul(&c_ntt[i]).inverse());
        cross_entries.push((h_off + pair_index(r, i, i) * digits, c_sq_neg));
        for j in (i + 1)..r {
            let c_ij_neg = neg_rq(&c_ntt[i].mul(&c_ntt[j]).inverse());
            cross_entries.push((h_off + pair_index(r, i, j) * digits, c_ij_neg));
        }
    }

    let mut terms = Vec::with_capacity(2);
    if let Some((z1_off, bz)) = split_z1 {
        terms.push(RowTerm::DenseScaledSplit {
            offset0: z0_off,
            offset1: z1_off,
            scale1: i64_to_f(bz),
            coeffs: phi_c,
        });
    } else {
        terms.push(RowTerm::DenseScaled {
            offset: z0_off,
            scale: F::ONE,
            coeffs: phi_c,
        });
    }
    terms.push(RowTerm::GadgetWeighted {
        log_base,
        digits,
        entries: cross_entries,
    });
    LinearRow::new(terms, Rq::zero())
}

/// Accumulate the negacyclic product `a * s` (with signed `s: &[i16; D]`) into delayed-reduction
/// 128-bit positive and negative lanes.
///
/// Each call adds at most `64 * 32768 * (P - 1) < 2^85` per lane, so up to `2^43` ring products
/// can be summed before calling `reduce_pos_neg_into`.
#[inline]
pub fn mac_signed_i16_lazy_acc(
    a: &Rq,
    s: &[i16; D],
    pos: &mut [u128; D],
    neg: &mut [u128; D],
) {
    for i in 0..D {
        let ai = a.0[i].0;
        if ai == 0 {
            continue;
        }
        let split = D - i;
        for j in 0..split {
            let sj = s[j];
            if sj > 0 {
                pos[i + j] += crate::field::mul_wide(ai, sj as u64);
            } else if sj < 0 {
                neg[i + j] += crate::field::mul_wide(ai, sj.unsigned_abs() as u64);
            }
        }
        for j in split..D {
            let sj = s[j];
            if sj > 0 {
                neg[j - split] += crate::field::mul_wide(ai, sj as u64);
            } else if sj < 0 {
                pos[j - split] += crate::field::mul_wide(ai, sj.unsigned_abs() as u64);
            }
        }
    }
}

/// Reduce accumulated `(pos, neg)` 128-bit lanes modulo `P` and add `(pos - neg)` into `acc`.
#[inline]
pub fn reduce_pos_neg_into(pos: &[u128; D], neg: &[u128; D], acc: &mut [F; D]) {
    for k in 0..D {
        let p = reduce_u128(pos[k]);
        let n = reduce_u128(neg[k]);
        acc[k] = acc[k].add(p).sub(n);
    }
}

/// Exact ring inner product `<row, y>` for `row: &[Rq]` and signed witness `y: &[[i16; D]]`,
/// using `Mac16Acc` lazy-reduction signed-`i16` multiply-accumulate.
pub fn inner_product_rq_i16(row: &[Rq], y: &[[i16; D]]) -> Rq {
    assert_eq!(row.len(), y.len(), "inner product lengths must match");
    let mut acc = Mac16Acc::new();
    for (a, s) in row.iter().zip(y.iter()) {
        acc.mac_i16(a, s);
    }
    acc.finish()
}

/// Integer ceiling square root `ceil(sqrt(x))` for `x: u128`.
#[inline]
pub fn ceil_isqrt(x: u128) -> u128 {
    let r = x.isqrt();
    if r * r < x {
        r + 1
    } else {
        r
    }
}

/// A structured linear operator acting on a witness slice `y: &[[i16; D]]`.
#[derive(Clone, PartialEq, Eq)]
pub enum RowTerm {
    /// Dense vector `coeffs` acting on `y[offset .. offset + coeffs.len()]`, scaled by `scale`.
    DenseScaled {
        offset: usize,
        scale: F,
        coeffs: Vec<Rq>,
    },
    /// Paired dense vector `coeffs` acting on `y[offset0 .. offset0 + len] + scale1 * y[offset1 .. offset1 + len]`,
    /// avoiding duplicate storage and duplicate ring multiplications across split responses `(z0, z1)`.
    DenseScaledSplit {
        offset0: usize,
        offset1: usize,
        scale1: F,
        coeffs: Vec<Rq>,
    },
    /// Streaming AES-128-CTR PRG matrix row `(seed, row_idx, col = 0..len)` acting on
    /// `y[offset .. offset + len]`, scaled by `scale`.
    PrgMatrixRow {
        seed: u64,
        domain: MatrixDomain,
        row_idx: usize,
        offset: usize,
        len: usize,
        scale: F,
    },
    /// Paired streaming AES-128-CTR PRG matrix row `(seed, row_idx, col = 0..len)` acting on
    /// `y[offset0 .. offset0 + len] + scale1 * y[offset1 .. offset1 + len]`, expanding the
    /// PRG matrix and multiplying by `alpha` once instead of twice.
    PrgMatrixRowSplit {
        seed: u64,
        domain: MatrixDomain,
        row_idx: usize,
        offset0: usize,
        offset1: usize,
        len: usize,
        scale1: F,
    },
    /// Sparse gadget-recomposed block: sums `weight * G_{2^log_base, digits}(y[off..off+digits])`
    /// over all `(off, weight)` pairs in `entries`.
    GadgetWeighted {
        log_base: u32,
        digits: usize,
        entries: Vec<(usize, Rq)>,
    },
    /// Sparse gadget-recomposed block with base-field scalar weights:
    /// sums `scalar * G_{2^log_base, digits}(y[off..off+digits])` over `(off, scalar)` in `entries`.
    GadgetScalarWeighted {
        log_base: u32,
        digits: usize,
        entries: Vec<(usize, F)>,
    },
    /// Implicit rank-1 quartic field-to-ring evaluation vector of length `m = 2^{rho_in.len()}`:
    /// entry `j in 0..m` is `scale * (eq(rho_in, j) * g)_{limb}` where `g = conjugate_fq4(eq(rho_coeff))`.
    /// Stored in `O(log m)` memory; evaluates and aggregates in `O(sqrt(m))` working memory
    /// with only 4 ring multiplications regardless of `m`.
    TensorEvalFq4 {
        g: Rq4,
        rho_in: Vec<Fq4>,
        limb: u8,
        offset: usize,
        scale: F,
    },
    /// Paired implicit rank-1 quartic field-to-ring evaluation vector acting on
    /// `y[offset0 .. offset0 + m] + scale1 * y[offset1 .. offset1 + m]`.
    TensorEvalFq4Split {
        g: Rq4,
        rho_in: Vec<Fq4>,
        limb: u8,
        offset0: usize,
        offset1: usize,
        scale1: F,
    },
    /// Streaming AES-128-CTR PRG matrix row keyed directly from a 256-bit SHAKE256 seed
    /// (`row_idx, col = 0..len`) acting on `y[offset .. offset + len]`, scaled by `scale`.
    PrgMatrixRow256 {
        seed: [u8; 32],
        domain: MatrixDomain,
        row_idx: usize,
        offset: usize,
        len: usize,
        scale: F,
    },
    /// Paired streaming AES-128-CTR PRG matrix row keyed from a 256-bit SHAKE256 seed acting on
    /// `y[offset0 .. offset0 + len] + scale1 * y[offset1 .. offset1 + len]`.
    PrgMatrixRowSplit256 {
        seed: [u8; 32],
        domain: MatrixDomain,
        row_idx: usize,
        offset0: usize,
        offset1: usize,
        len: usize,
        scale1: F,
    },
    /// Implicit rank-1 quartic field-to-ring evaluation vector truncated to `len <= 2^{rho_in.len()}`
    /// active ring elements (zero-padded beyond `len`), supporting arbitrary non-power-of-two witness
    /// lengths in `O(log len)` storage.
    MleEvalFq4 {
        g: Rq4,
        rho_in: Vec<Fq4>,
        limb: u8,
        offset: usize,
        len: usize,
        scale: F,
    },
}

/// Extract the `limb`-th component of `z_acc * g` in `R_{F_{q^4}}` using 4 ring multiplications.
fn extract_rq4_prod_limb(z_acc: &Rq4, g: &Rq4, limb: u8) -> Rq {
    let mul_eta_rq = |r: &Rq| -> Rq {
        let mut out = [F::ZERO; D];
        for k in 0..D {
            out[k] = r.0[k].mul_eta();
        }
        Rq(out)
    };
    let z = &z_acc.c;
    match limb {
        0 => {
            let t0 = z[0].mul(&g.c[0]);
            let t1 = z[1].mul(&g.c[1]);
            let t2 = z[2].mul(&g.c[3]);
            let t3 = z[3].mul(&g.c[2]);
            t0.add(&mul_eta_rq(&t1.add(&t2).add(&t3)))
        }
        1 => {
            let t0 = z[0].mul(&g.c[1]);
            let t1 = z[1].mul(&g.c[0]);
            let t2 = z[2].mul(&g.c[2]);
            let t3 = mul_eta_rq(&z[3].mul(&g.c[3]));
            t0.add(&t1).add(&t2).add(&t3)
        }
        2 => {
            let t0 = z[0].mul(&g.c[2]);
            let t2 = z[2].mul(&g.c[0]);
            let t13 = z[1].mul(&g.c[3]).add(&z[3].mul(&g.c[1]));
            t0.add(&t2).add(&mul_eta_rq(&t13))
        }
        3 => {
            let t0 = z[0].mul(&g.c[3]);
            let t1 = z[1].mul(&g.c[2]);
            let t2 = z[2].mul(&g.c[1]);
            let t3 = z[3].mul(&g.c[0]);
            t0.add(&t1).add(&t2).add(&t3)
        }
        other => panic!("TensorEvalFq4 limb {other} out of range (expected 0..4)"),
    }
}

/// Evaluate `Z = sum_{j=0}^{len-1} eq(rho_in, j) * y[offset + j]` in `R_{F_{q^4}}` using split eq tables,
/// supporting arbitrary `len <= eq_lo.len() * eq_hi.len()` for signed `i16` witnesses.
fn eval_tensor_z_acc_bounded(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    y: &[[i16; D]],
    offset: usize,
    len: usize,
) -> Rq4 {
    let mut z_acc = Rq4::zero();
    for (hi, &eh) in eq_hi.iter().enumerate() {
        let base_j = hi << lo_bits;
        if base_j >= len {
            break;
        }
        let active_lo = (len - base_j).min(eq_lo.len());
        let mut pos = [[0u128; D]; 4];
        let mut neg = [[0u128; D]; 4];
        for (lo, &el) in eq_lo[..active_lo].iter().enumerate() {
            let coeffs = el.to_base_coeffs();
            let s = &y[offset + base_j + lo];
            for a in 0..4 {
                let ea = coeffs[a].0 as u128;
                if ea == 0 {
                    continue;
                }
                for k in 0..D {
                    let sk = s[k];
                    if sk > 0 {
                        pos[a][k] += ea * (sk as u128);
                    } else if sk < 0 {
                        neg[a][k] += ea * (sk.unsigned_abs() as u128);
                    }
                }
            }
        }
        let mut blk = [[F::ZERO; D]; 4];
        for a in 0..4 {
            reduce_pos_neg_into(&pos[a], &neg[a], &mut blk[a]);
        }
        let blk_rq4 = Rq4 { c: [Rq(blk[0]), Rq(blk[1]), Rq(blk[2]), Rq(blk[3])] };
        z_acc = z_acc.add(&blk_rq4.scale_fq4(eh));
    }
    z_acc
}

/// Evaluate `Z = sum_{j=0}^{len-1} eq(rho_in, j) * y[offset + j]` in `R_{F_{q^4}}` for signed `i32` witnesses.
fn eval_tensor_z_acc_bounded_i32(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    y: &[[i32; D]],
    offset: usize,
    len: usize,
) -> Rq4 {
    let mut z_acc = Rq4::zero();
    for (hi, &eh) in eq_hi.iter().enumerate() {
        let base_j = hi << lo_bits;
        if base_j >= len {
            break;
        }
        let active_lo = (len - base_j).min(eq_lo.len());
        let mut pos = [[0u128; D]; 4];
        let mut neg = [[0u128; D]; 4];
        for (lo, &el) in eq_lo[..active_lo].iter().enumerate() {
            let coeffs = el.to_base_coeffs();
            let s = &y[offset + base_j + lo];
            for a in 0..4 {
                let ea = coeffs[a].0 as u128;
                if ea == 0 {
                    continue;
                }
                for k in 0..D {
                    let sk = s[k];
                    if sk > 0 {
                        pos[a][k] += ea * (sk as u128);
                    } else if sk < 0 {
                        neg[a][k] += ea * (sk.unsigned_abs() as u128);
                    }
                }
            }
        }
        let mut blk = [[F::ZERO; D]; 4];
        for a in 0..4 {
            reduce_pos_neg_into(&pos[a], &neg[a], &mut blk[a]);
        }
        let blk_rq4 = Rq4 { c: [Rq(blk[0]), Rq(blk[1]), Rq(blk[2]), Rq(blk[3])] };
        z_acc = z_acc.add(&blk_rq4.scale_fq4(eh));
    }
    z_acc
}

/// Evaluate `Z = sum_{j=0}^{m-1} eq(rho_in, j) * y[offset + j]` in `R_{F_{q^4}}` using split eq tables.
fn eval_tensor_z_acc(eq_lo: &[Fq4], eq_hi: &[Fq4], lo_bits: usize, y: &[[i16; D]], offset: usize) -> Rq4 {
    eval_tensor_z_acc_bounded(eq_lo, eq_hi, lo_bits, y, offset, eq_lo.len() * eq_hi.len())
}

impl RowTerm {
    /// Evaluate this operator on `y` and accumulate the result into `acc`.
    pub fn eval_into(&self, y: &[[i16; D]], acc: &mut [F; D]) {
        match self {
            RowTerm::DenseScaled { offset, scale, coeffs } => {
                if *scale == F::ZERO || coeffs.is_empty() {
                    return;
                }
                let slice = &y[*offset..*offset + coeffs.len()];
                let mut m = Mac16Acc::new();
                for (a, s) in coeffs.iter().zip(slice.iter()) {
                    m.mac_i16(a, s);
                }
                let scaled = scale_rq(&m.finish(), *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                if coeffs.is_empty() {
                    return;
                }
                let s0 = &y[*offset0..*offset0 + coeffs.len()];
                let s1 = &y[*offset1..*offset1 + coeffs.len()];
                let mut m0 = Mac16Acc::new();
                let mut m1 = Mac16Acc::new();
                let use_s1 = *scale1 != F::ZERO;
                for (col, a) in coeffs.iter().enumerate() {
                    m0.mac_i16(a, &s0[col]);
                    if use_s1 {
                        m1.mac_i16(a, &s1[col]);
                    }
                }
                let mut sum = m0.finish();
                if use_s1 {
                    sum = sum.add(&scale_rq(&m1.finish(), *scale1));
                }
                for k in 0..D {
                    acc[k] = acc[k].add(sum.0[k]);
                }
            }
            RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let key = domain.key_from_seed(*seed);
                let slice = &y[*offset..*offset + *len];
                let sum = match domain {
                    MatrixDomain::Coeff => {
                        let mut m = Mac16Acc::new();
                        for (col, s) in slice.iter().enumerate() {
                            let a = key.expand_ring_elt(*row_idx, col);
                            m.mac_i16(&a, s);
                        }
                        m.finish()
                    }
                    MatrixDomain::Ntt => {
                        let mut m = RqNttAcc::new();
                        for (col, s) in slice.iter().enumerate() {
                            let a_ntt = key.expand_rq_ntt(*row_idx, col);
                            m.mac(&a_ntt, &RqNtt::forward_i16(s));
                        }
                        m.finish_rq()
                    }
                };
                let scaled = scale_rq(&sum, *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let key = domain.key_from_seed(*seed);
                let s0 = &y[*offset0..*offset0 + *len];
                let s1 = &y[*offset1..*offset1 + *len];
                let use_s1 = *scale1 != F::ZERO;
                let (r0, r1) = match domain {
                    MatrixDomain::Coeff => {
                        let mut m0 = Mac16Acc::new();
                        let mut m1 = Mac16Acc::new();
                        for col in 0..*len {
                            let a = key.expand_ring_elt(*row_idx, col);
                            m0.mac_i16(&a, &s0[col]);
                            if use_s1 {
                                m1.mac_i16(&a, &s1[col]);
                            }
                        }
                        (m0.finish(), if use_s1 { m1.finish() } else { Rq::zero() })
                    }
                    MatrixDomain::Ntt => {
                        let mut m0 = RqNttAcc::new();
                        let mut m1 = RqNttAcc::new();
                        for col in 0..*len {
                            let a_ntt = key.expand_rq_ntt(*row_idx, col);
                            m0.mac(&a_ntt, &RqNtt::forward_i16(&s0[col]));
                            if use_s1 {
                                m1.mac(&a_ntt, &RqNtt::forward_i16(&s1[col]));
                            }
                        }
                        (m0.finish_rq(), if use_s1 { m1.finish_rq() } else { Rq::zero() })
                    }
                };
                let mut sum = r0;
                if use_s1 {
                    sum = sum.add(&scale_rq(&r1, *scale1));
                }
                for k in 0..D {
                    acc[k] = acc[k].add(sum.0[k]);
                }
            }
            RowTerm::GadgetWeighted { log_base, digits, entries } => {
                for &(chunk_off, ref weight) in entries {
                    let rec = decomp::recompose(&y[chunk_off..chunk_off + *digits], *log_base);
                    weight.mac_into(&rec, acc);
                }
            }
            RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                for &(chunk_off, scalar) in entries {
                    if scalar == F::ZERO {
                        continue;
                    }
                    let rec = decomp::recompose(&y[chunk_off..chunk_off + *digits], *log_base);
                    for k in 0..D {
                        acc[k] = acc[k].add(rec.0[k].mul(scalar));
                    }
                }
            }
            RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                if *scale == F::ZERO {
                    return;
                }
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let z_acc = eval_tensor_z_acc(&eq_lo, &eq_hi, lo_bits, y, *offset);
                let partial = extract_rq4_prod_limb(&z_acc, g, *limb);
                let scaled = scale_rq(&partial, *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let mut z_acc = eval_tensor_z_acc(&eq_lo, &eq_hi, lo_bits, y, *offset0);
                if *scale1 != F::ZERO {
                    let z1 = eval_tensor_z_acc(&eq_lo, &eq_hi, lo_bits, y, *offset1);
                    let z1_scaled = Rq4 {
                        c: [
                            scale_rq(&z1.c[0], *scale1),
                            scale_rq(&z1.c[1], *scale1),
                            scale_rq(&z1.c[2], *scale1),
                            scale_rq(&z1.c[3], *scale1),
                        ],
                    };
                    z_acc = z_acc.add(&z1_scaled);
                }
                let partial = extract_rq4_prod_limb(&z_acc, g, *limb);
                for k in 0..D {
                    acc[k] = acc[k].add(partial.0[k]);
                }
            }
            RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let key = domain.key_from_seed_256(seed);
                let slice = &y[*offset..*offset + *len];
                let sum = match domain {
                    MatrixDomain::Coeff => {
                        let mut m = Mac16Acc::new();
                        for (col, s) in slice.iter().enumerate() {
                            let a = key.expand_ring_elt(*row_idx, col);
                            m.mac_i16(&a, s);
                        }
                        m.finish()
                    }
                    MatrixDomain::Ntt => {
                        let mut m = RqNttAcc::new();
                        for (col, s) in slice.iter().enumerate() {
                            let a_ntt = key.expand_rq_ntt(*row_idx, col);
                            m.mac(&a_ntt, &RqNtt::forward_i16(s));
                        }
                        m.finish_rq()
                    }
                };
                let scaled = scale_rq(&sum, *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let key = domain.key_from_seed_256(seed);
                let s0 = &y[*offset0..*offset0 + *len];
                let s1 = &y[*offset1..*offset1 + *len];
                let use_s1 = *scale1 != F::ZERO;
                let (r0, r1) = match domain {
                    MatrixDomain::Coeff => {
                        let mut m0 = Mac16Acc::new();
                        let mut m1 = Mac16Acc::new();
                        for col in 0..*len {
                            let a = key.expand_ring_elt(*row_idx, col);
                            m0.mac_i16(&a, &s0[col]);
                            if use_s1 {
                                m1.mac_i16(&a, &s1[col]);
                            }
                        }
                        (m0.finish(), if use_s1 { m1.finish() } else { Rq::zero() })
                    }
                    MatrixDomain::Ntt => {
                        let mut m0 = RqNttAcc::new();
                        let mut m1 = RqNttAcc::new();
                        for col in 0..*len {
                            let a_ntt = key.expand_rq_ntt(*row_idx, col);
                            m0.mac(&a_ntt, &RqNtt::forward_i16(&s0[col]));
                            if use_s1 {
                                m1.mac(&a_ntt, &RqNtt::forward_i16(&s1[col]));
                            }
                        }
                        (m0.finish_rq(), if use_s1 { m1.finish_rq() } else { Rq::zero() })
                    }
                };
                let mut sum = r0;
                if use_s1 {
                    sum = sum.add(&scale_rq(&r1, *scale1));
                }
                for k in 0..D {
                    acc[k] = acc[k].add(sum.0[k]);
                }
            }
            RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let z_acc = eval_tensor_z_acc_bounded(&eq_lo, &eq_hi, lo_bits, y, *offset, *len);
                let partial = extract_rq4_prod_limb(&z_acc, g, *limb);
                let scaled = scale_rq(&partial, *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
        }
    }

    /// Evaluate this operator on a signed `i32` witness `y` and accumulate the result into `acc`.
    pub fn eval_into_i32(&self, y: &[[i32; D]], acc: &mut [F; D]) {
        match self {
            RowTerm::DenseScaled { offset, scale, coeffs } => {
                if *scale == F::ZERO || coeffs.is_empty() {
                    return;
                }
                let slice = &y[*offset..*offset + coeffs.len()];
                let mut m = RqNttAcc::new();
                for (a, s) in coeffs.iter().zip(slice.iter()) {
                    m.mac(&RqNtt::forward(a), &RqNtt::forward(&i32_poly_to_rq(s)));
                }
                let scaled = scale_rq(&m.finish_rq(), *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                if coeffs.is_empty() {
                    return;
                }
                let s0 = &y[*offset0..*offset0 + coeffs.len()];
                let s1 = &y[*offset1..*offset1 + coeffs.len()];
                let mut m0 = RqNttAcc::new();
                let mut m1 = RqNttAcc::new();
                let use_s1 = *scale1 != F::ZERO;
                for (col, a) in coeffs.iter().enumerate() {
                    let a_ntt = RqNtt::forward(a);
                    m0.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(&s0[col])));
                    if use_s1 {
                        m1.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(&s1[col])));
                    }
                }
                let mut sum = m0.finish_rq();
                if use_s1 {
                    sum = sum.add(&scale_rq(&m1.finish_rq(), *scale1));
                }
                for k in 0..D {
                    acc[k] = acc[k].add(sum.0[k]);
                }
            }
            RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let key = domain.key_from_seed(*seed);
                let slice = &y[*offset..*offset + *len];
                let mut m = RqNttAcc::new();
                for (col, s) in slice.iter().enumerate() {
                    let a_ntt = domain.expand_ntt(&key, *row_idx, col);
                    m.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(s)));
                }
                let scaled = scale_rq(&m.finish_rq(), *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let key = domain.key_from_seed(*seed);
                let s0 = &y[*offset0..*offset0 + *len];
                let s1 = &y[*offset1..*offset1 + *len];
                let mut m0 = RqNttAcc::new();
                let mut m1 = RqNttAcc::new();
                let use_s1 = *scale1 != F::ZERO;
                for col in 0..*len {
                    let a_ntt = domain.expand_ntt(&key, *row_idx, col);
                    m0.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(&s0[col])));
                    if use_s1 {
                        m1.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(&s1[col])));
                    }
                }
                let mut sum = m0.finish_rq();
                if use_s1 {
                    sum = sum.add(&scale_rq(&m1.finish_rq(), *scale1));
                }
                for k in 0..D {
                    acc[k] = acc[k].add(sum.0[k]);
                }
            }
            RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let key = domain.key_from_seed_256(seed);
                let slice = &y[*offset..*offset + *len];
                let mut m = RqNttAcc::new();
                for (col, s) in slice.iter().enumerate() {
                    let a_ntt = domain.expand_ntt(&key, *row_idx, col);
                    m.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(s)));
                }
                let scaled = scale_rq(&m.finish_rq(), *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let key = domain.key_from_seed_256(seed);
                let s0 = &y[*offset0..*offset0 + *len];
                let s1 = &y[*offset1..*offset1 + *len];
                let mut m0 = RqNttAcc::new();
                let mut m1 = RqNttAcc::new();
                let use_s1 = *scale1 != F::ZERO;
                for col in 0..*len {
                    let a_ntt = domain.expand_ntt(&key, *row_idx, col);
                    m0.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(&s0[col])));
                    if use_s1 {
                        m1.mac(&a_ntt, &RqNtt::forward(&i32_poly_to_rq(&s1[col])));
                    }
                }
                let mut sum = m0.finish_rq();
                if use_s1 {
                    sum = sum.add(&scale_rq(&m1.finish_rq(), *scale1));
                }
                for k in 0..D {
                    acc[k] = acc[k].add(sum.0[k]);
                }
            }
            RowTerm::GadgetWeighted { log_base, digits, entries } => {
                for &(chunk_off, ref weight) in entries {
                    let rec = recompose_i32(&y[chunk_off..chunk_off + *digits], *log_base);
                    weight.mac_into(&rec, acc);
                }
            }
            RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                for &(chunk_off, scalar) in entries {
                    if scalar == F::ZERO {
                        continue;
                    }
                    let rec = recompose_i32(&y[chunk_off..chunk_off + *digits], *log_base);
                    for k in 0..D {
                        acc[k] = acc[k].add(rec.0[k].mul(scalar));
                    }
                }
            }
            RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                if *scale == F::ZERO {
                    return;
                }
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let len = 1usize << ell_m;
                let z_acc = eval_tensor_z_acc_bounded_i32(&eq_lo, &eq_hi, lo_bits, y, *offset, len);
                let partial = extract_rq4_prod_limb(&z_acc, g, *limb);
                let scaled = scale_rq(&partial, *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
            RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let len = 1usize << ell_m;
                let mut z_acc =
                    eval_tensor_z_acc_bounded_i32(&eq_lo, &eq_hi, lo_bits, y, *offset0, len);
                if *scale1 != F::ZERO {
                    let z1 =
                        eval_tensor_z_acc_bounded_i32(&eq_lo, &eq_hi, lo_bits, y, *offset1, len);
                    let z1_scaled = Rq4 {
                        c: [
                            scale_rq(&z1.c[0], *scale1),
                            scale_rq(&z1.c[1], *scale1),
                            scale_rq(&z1.c[2], *scale1),
                            scale_rq(&z1.c[3], *scale1),
                        ],
                    };
                    z_acc = z_acc.add(&z1_scaled);
                }
                let partial = extract_rq4_prod_limb(&z_acc, g, *limb);
                for k in 0..D {
                    acc[k] = acc[k].add(partial.0[k]);
                }
            }
            RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let z_acc = eval_tensor_z_acc_bounded_i32(&eq_lo, &eq_hi, lo_bits, y, *offset, *len);
                let partial = extract_rq4_prod_limb(&z_acc, g, *limb);
                let scaled = scale_rq(&partial, *scale);
                for k in 0..D {
                    acc[k] = acc[k].add(scaled.0[k]);
                }
            }
        }
    }

    /// Accumulate `alpha * row_term` (ring multiplication by `alpha in R_q`) into `phi`.
    pub fn accumulate_scaled_into(&self, alpha: &Rq, phi: &mut [Rq]) {
        match self {
            RowTerm::DenseScaled { offset, scale, coeffs } => {
                if *scale == F::ZERO || coeffs.is_empty() {
                    return;
                }
                let a_ntt = RqNtt::forward(&scale_rq(alpha, *scale));
                for (j, c) in coeffs.iter().enumerate() {
                    let prod = a_ntt.mul(&RqNtt::forward(c)).inverse();
                    for k in 0..D {
                        phi[*offset + j].0[k] = phi[*offset + j].0[k].add(prod.0[k]);
                    }
                }
            }
            RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                if coeffs.is_empty() {
                    return;
                }
                let a_ntt = RqNtt::forward(alpha);
                let use_s1 = *scale1 != F::ZERO;
                for (j, c) in coeffs.iter().enumerate() {
                    let prod = a_ntt.mul(&RqNtt::forward(c)).inverse();
                    for k in 0..D {
                        phi[*offset0 + j].0[k] = phi[*offset0 + j].0[k].add(prod.0[k]);
                    }
                    if use_s1 {
                        let prod1 = scale_rq(&prod, *scale1);
                        for k in 0..D {
                            phi[*offset1 + j].0[k] = phi[*offset1 + j].0[k].add(prod1.0[k]);
                        }
                    }
                }
            }
            RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let a_ntt = RqNtt::forward(&scale_rq(alpha, *scale));
                let key = domain.key_from_seed(*seed);
                for col in 0..*len {
                    let elt_ntt = domain.expand_ntt(&key, *row_idx, col);
                    let prod = a_ntt.mul(&elt_ntt).inverse();
                    for k in 0..D {
                        phi[*offset + col].0[k] = phi[*offset + col].0[k].add(prod.0[k]);
                    }
                }
            }
            RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let a_ntt = RqNtt::forward(alpha);
                let key = domain.key_from_seed(*seed);
                let use_s1 = *scale1 != F::ZERO;
                for col in 0..*len {
                    let elt_ntt = domain.expand_ntt(&key, *row_idx, col);
                    let prod = a_ntt.mul(&elt_ntt).inverse();
                    for k in 0..D {
                        phi[*offset0 + col].0[k] = phi[*offset0 + col].0[k].add(prod.0[k]);
                    }
                    if use_s1 {
                        let prod1 = scale_rq(&prod, *scale1);
                        for k in 0..D {
                            phi[*offset1 + col].0[k] = phi[*offset1 + col].0[k].add(prod1.0[k]);
                        }
                    }
                }
            }
            RowTerm::GadgetWeighted { log_base, digits, entries } => {
                let base_f = F::from_u64(1u64 << *log_base);
                let a_ntt = RqNtt::forward(alpha);
                for &(chunk_off, ref weight) in entries {
                    let mut term = a_ntt.mul(&RqNtt::forward(weight)).inverse();
                    for d in 0..*digits {
                        for k in 0..D {
                            phi[chunk_off + d].0[k] = phi[chunk_off + d].0[k].add(term.0[k]);
                        }
                        if d + 1 < *digits {
                            term = scale_rq(&term, base_f);
                        }
                    }
                }
            }
            RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                let base_f = F::from_u64(1u64 << *log_base);
                for &(chunk_off, scalar) in entries {
                    if scalar == F::ZERO {
                        continue;
                    }
                    let mut s = scalar;
                    for d in 0..*digits {
                        for k in 0..D {
                            phi[chunk_off + d].0[k] =
                                phi[chunk_off + d].0[k].add(alpha.0[k].mul(s));
                        }
                        if d + 1 < *digits {
                            s = s.mul(base_f);
                        }
                    }
                }
            }
            RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                if *scale == F::ZERO {
                    return;
                }
                let a_scaled = scale_rq(alpha, *scale);
                let ag = [
                    a_scaled.mul(&g.c[0]),
                    a_scaled.mul(&g.c[1]),
                    a_scaled.mul(&g.c[2]),
                    a_scaled.mul(&g.c[3]),
                ];
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                for (hi, &eh) in eq_hi.iter().enumerate() {
                    let base_j = *offset + (hi << lo_bits);
                    for (lo, &el) in eq_lo.iter().enumerate() {
                        let ej = eh.mul(el);
                        let w = fq4_limb_weights(ej, *limb);
                        let dst = &mut phi[base_j + lo].0;
                        for k in 0..D {
                            let v = w[0]
                                .mul(ag[0].0[k])
                                .add(w[1].mul(ag[1].0[k]))
                                .add(w[2].mul(ag[2].0[k]))
                                .add(w[3].mul(ag[3].0[k]));
                            dst[k] = dst[k].add(v);
                        }
                    }
                }
            }
            RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                let ag = [
                    alpha.mul(&g.c[0]),
                    alpha.mul(&g.c[1]),
                    alpha.mul(&g.c[2]),
                    alpha.mul(&g.c[3]),
                ];
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let use_s1 = *scale1 != F::ZERO;
                for (hi, &eh) in eq_hi.iter().enumerate() {
                    let base = hi << lo_bits;
                    for (lo, &el) in eq_lo.iter().enumerate() {
                        let j = base + lo;
                        let ej = eh.mul(el);
                        let w = fq4_limb_weights(ej, *limb);
                        let mut v = [F::ZERO; D];
                        for k in 0..D {
                            v[k] = w[0]
                                .mul(ag[0].0[k])
                                .add(w[1].mul(ag[1].0[k]))
                                .add(w[2].mul(ag[2].0[k]))
                                .add(w[3].mul(ag[3].0[k]));
                            phi[*offset0 + j].0[k] = phi[*offset0 + j].0[k].add(v[k]);
                        }
                        if use_s1 {
                            for k in 0..D {
                                phi[*offset1 + j].0[k] =
                                    phi[*offset1 + j].0[k].add(v[k].mul(*scale1));
                            }
                        }
                    }
                }
            }
            RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let a_ntt = RqNtt::forward(&scale_rq(alpha, *scale));
                let key = domain.key_from_seed_256(seed);
                for col in 0..*len {
                    let elt_ntt = domain.expand_ntt(&key, *row_idx, col);
                    let prod = a_ntt.mul(&elt_ntt).inverse();
                    for k in 0..D {
                        phi[*offset + col].0[k] = phi[*offset + col].0[k].add(prod.0[k]);
                    }
                }
            }
            RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let a_ntt = RqNtt::forward(alpha);
                let key = domain.key_from_seed_256(seed);
                let use_s1 = *scale1 != F::ZERO;
                for col in 0..*len {
                    let elt_ntt = domain.expand_ntt(&key, *row_idx, col);
                    let prod = a_ntt.mul(&elt_ntt).inverse();
                    for k in 0..D {
                        phi[*offset0 + col].0[k] = phi[*offset0 + col].0[k].add(prod.0[k]);
                    }
                    if use_s1 {
                        let prod1 = scale_rq(&prod, *scale1);
                        for k in 0..D {
                            phi[*offset1 + col].0[k] = phi[*offset1 + col].0[k].add(prod1.0[k]);
                        }
                    }
                }
            }
            RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                if *scale == F::ZERO || *len == 0 {
                    return;
                }
                let a_scaled = scale_rq(alpha, *scale);
                let ag = [
                    a_scaled.mul(&g.c[0]),
                    a_scaled.mul(&g.c[1]),
                    a_scaled.mul(&g.c[2]),
                    a_scaled.mul(&g.c[3]),
                ];
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                for (hi, &eh) in eq_hi.iter().enumerate() {
                    let base_j = hi << lo_bits;
                    if base_j >= *len {
                        break;
                    }
                    let active_lo = (*len - base_j).min(eq_lo.len());
                    for (lo, &el) in eq_lo[..active_lo].iter().enumerate() {
                        let ej = eh.mul(el);
                        let w = fq4_limb_weights(ej, *limb);
                        let dst = &mut phi[*offset + base_j + lo].0;
                        for k in 0..D {
                            let v = w[0]
                                .mul(ag[0].0[k])
                                .add(w[1].mul(ag[1].0[k]))
                                .add(w[2].mul(ag[2].0[k]))
                                .add(w[3].mul(ag[3].0[k]));
                            dst[k] = dst[k].add(v);
                        }
                    }
                }
            }
        }
    }

    /// Accumulate `alpha * row_term` directly in NTT domain for sparse gadget terms.
    /// `phi_ntt[i]` holds column `w0 + i`; columns outside the slice are skipped.
    fn accumulate_gadget_scaled_into_ntt(&self, alpha_ntt: &RqNtt, phi_ntt: &mut [RqNtt], w0: usize) {
        let n = phi_ntt.len();
        let in_window = |c: usize| c >= w0 && c - w0 < n;
        match self {
            RowTerm::GadgetWeighted { log_base, digits, entries } => {
                let base_f = F::from_u64(1u64 << *log_base);
                for &(chunk_off, ref weight) in entries {
                    if !(0..*digits).any(|d| in_window(chunk_off + d)) {
                        continue;
                    }
                    let mut term = alpha_ntt.mul(&RqNtt::forward(weight));
                    for d in 0..*digits {
                        if in_window(chunk_off + d) {
                            add_rq_ntt(&mut phi_ntt[chunk_off + d - w0], &term);
                        }
                        if d + 1 < *digits {
                            term = term.scale(base_f);
                        }
                    }
                }
            }
            RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                let base_f = F::from_u64(1u64 << *log_base);
                for &(chunk_off, scalar) in entries {
                    if scalar == F::ZERO {
                        continue;
                    }
                    let mut s = scalar;
                    for d in 0..*digits {
                        if in_window(chunk_off + d) {
                            add_rq_ntt(&mut phi_ntt[chunk_off + d - w0], &alpha_ntt.scale(s));
                        }
                        if d + 1 < *digits {
                            s = s.mul(base_f);
                        }
                    }
                }
            }
            _ => unreachable!("accumulate_gadget_scaled_into_ntt called on non-gadget RowTerm"),
        }
    }

    /// Accumulate `w * row_term` (base-field scalar multiplication by `w in F_q`) into `phi`.
    pub fn accumulate_scalar_into(&self, w: F, phi: &mut [Rq]) {
        if w == F::ZERO {
            return;
        }
        match self {
            RowTerm::DenseScaled { offset, scale, coeffs } => {
                let s = w.mul(*scale);
                if s == F::ZERO {
                    return;
                }
                for (j, c) in coeffs.iter().enumerate() {
                    for k in 0..D {
                        phi[*offset + j].0[k] = phi[*offset + j].0[k].add(s.mul(c.0[k]));
                    }
                }
            }
            RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                let s1 = w.mul(*scale1);
                let use_s1 = s1 != F::ZERO;
                for (j, c) in coeffs.iter().enumerate() {
                    for k in 0..D {
                        phi[*offset0 + j].0[k] = phi[*offset0 + j].0[k].add(w.mul(c.0[k]));
                    }
                    if use_s1 {
                        for k in 0..D {
                            phi[*offset1 + j].0[k] = phi[*offset1 + j].0[k].add(s1.mul(c.0[k]));
                        }
                    }
                }
            }
            RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                let s = w.mul(*scale);
                if s == F::ZERO {
                    return;
                }
                let key = domain.key_from_seed(*seed);
                for col in 0..*len {
                    let elt = domain.expand_rq(&key, *row_idx, col);
                    for k in 0..D {
                        phi[*offset + col].0[k] = phi[*offset + col].0[k].add(s.mul(elt.0[k]));
                    }
                }
            }
            RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                let s1 = w.mul(*scale1);
                let use_s1 = s1 != F::ZERO;
                let key = domain.key_from_seed(*seed);
                for col in 0..*len {
                    let elt = domain.expand_rq(&key, *row_idx, col);
                    for k in 0..D {
                        phi[*offset0 + col].0[k] = phi[*offset0 + col].0[k].add(w.mul(elt.0[k]));
                    }
                    if use_s1 {
                        for k in 0..D {
                            phi[*offset1 + col].0[k] =
                                phi[*offset1 + col].0[k].add(s1.mul(elt.0[k]));
                        }
                    }
                }
            }
            RowTerm::GadgetWeighted { log_base, digits, entries } => {
                let base_f = F::from_u64(1u64 << *log_base);
                for &(chunk_off, ref weight) in entries {
                    let mut s = w;
                    for d in 0..*digits {
                        for k in 0..D {
                            phi[chunk_off + d].0[k] =
                                phi[chunk_off + d].0[k].add(s.mul(weight.0[k]));
                        }
                        if d + 1 < *digits {
                            s = s.mul(base_f);
                        }
                    }
                }
            }
            RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                let base_f = F::from_u64(1u64 << *log_base);
                for &(chunk_off, scalar) in entries {
                    let mut s = w.mul(scalar);
                    if s == F::ZERO {
                        continue;
                    }
                    for d in 0..*digits {
                        phi[chunk_off + d].0[0] = phi[chunk_off + d].0[0].add(s);
                        if d + 1 < *digits {
                            s = s.mul(base_f);
                        }
                    }
                }
            }
            RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                let s = w.mul(*scale);
                if s == F::ZERO {
                    return;
                }
                let sg = [
                    scale_rq(&g.c[0], s),
                    scale_rq(&g.c[1], s),
                    scale_rq(&g.c[2], s),
                    scale_rq(&g.c[3], s),
                ];
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                for (hi, &eh) in eq_hi.iter().enumerate() {
                    let base_j = *offset + (hi << lo_bits);
                    for (lo, &el) in eq_lo.iter().enumerate() {
                        let ej = eh.mul(el);
                        let lw = fq4_limb_weights(ej, *limb);
                        let dst = &mut phi[base_j + lo].0;
                        for k in 0..D {
                            let v = lw[0]
                                .mul(sg[0].0[k])
                                .add(lw[1].mul(sg[1].0[k]))
                                .add(lw[2].mul(sg[2].0[k]))
                                .add(lw[3].mul(sg[3].0[k]));
                            dst[k] = dst[k].add(v);
                        }
                    }
                }
            }
            RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                let sg = [
                    scale_rq(&g.c[0], w),
                    scale_rq(&g.c[1], w),
                    scale_rq(&g.c[2], w),
                    scale_rq(&g.c[3], w),
                ];
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                let use_s1 = *scale1 != F::ZERO;
                for (hi, &eh) in eq_hi.iter().enumerate() {
                    let base = hi << lo_bits;
                    for (lo, &el) in eq_lo.iter().enumerate() {
                        let j = base + lo;
                        let ej = eh.mul(el);
                        let lw = fq4_limb_weights(ej, *limb);
                        let mut v = [F::ZERO; D];
                        for k in 0..D {
                            v[k] = lw[0]
                                .mul(sg[0].0[k])
                                .add(lw[1].mul(sg[1].0[k]))
                                .add(lw[2].mul(sg[2].0[k]))
                                .add(lw[3].mul(sg[3].0[k]));
                            phi[*offset0 + j].0[k] = phi[*offset0 + j].0[k].add(v[k]);
                        }
                        if use_s1 {
                            for k in 0..D {
                                phi[*offset1 + j].0[k] =
                                    phi[*offset1 + j].0[k].add(v[k].mul(*scale1));
                            }
                        }
                    }
                }
            }
            RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                let s = w.mul(*scale);
                if s == F::ZERO || *len == 0 {
                    return;
                }
                let key = domain.key_from_seed_256(seed);
                for col in 0..*len {
                    let elt = domain.expand_rq(&key, *row_idx, col);
                    for k in 0..D {
                        phi[*offset + col].0[k] = phi[*offset + col].0[k].add(s.mul(elt.0[k]));
                    }
                }
            }
            RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
                if *len == 0 {
                    return;
                }
                let s1 = w.mul(*scale1);
                let use_s1 = s1 != F::ZERO;
                let key = domain.key_from_seed_256(seed);
                for col in 0..*len {
                    let elt = domain.expand_rq(&key, *row_idx, col);
                    for k in 0..D {
                        phi[*offset0 + col].0[k] = phi[*offset0 + col].0[k].add(w.mul(elt.0[k]));
                    }
                    if use_s1 {
                        for k in 0..D {
                            phi[*offset1 + col].0[k] =
                                phi[*offset1 + col].0[k].add(s1.mul(elt.0[k]));
                        }
                    }
                }
            }
            RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                let s = w.mul(*scale);
                if s == F::ZERO || *len == 0 {
                    return;
                }
                let sg = [
                    scale_rq(&g.c[0], s),
                    scale_rq(&g.c[1], s),
                    scale_rq(&g.c[2], s),
                    scale_rq(&g.c[3], s),
                ];
                let ell_m = rho_in.len();
                let lo_bits = ell_m / 2;
                let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
                for (hi, &eh) in eq_hi.iter().enumerate() {
                    let base_j = hi << lo_bits;
                    if base_j >= *len {
                        break;
                    }
                    let active_lo = (*len - base_j).min(eq_lo.len());
                    for (lo, &el) in eq_lo[..active_lo].iter().enumerate() {
                        let ej = eh.mul(el);
                        let lw = fq4_limb_weights(ej, *limb);
                        let dst = &mut phi[*offset + base_j + lo].0;
                        for k in 0..D {
                            let v = lw[0]
                                .mul(sg[0].0[k])
                                .add(lw[1].mul(sg[1].0[k]))
                                .add(lw[2].mul(sg[2].0[k]))
                                .add(lw[3].mul(sg[3].0[k]));
                            dst[k] = dst[k].add(v);
                        }
                    }
                }
            }
        }
    }

    /// Verify that all witness index ranges referenced by this term lie within `0..num_vars`.
    pub fn in_bounds(&self, num_vars: usize) -> bool {
        match self {
            RowTerm::DenseScaled { offset, coeffs, .. } => {
                offset.checked_add(coeffs.len()).is_some_and(|end| end <= num_vars)
            }
            RowTerm::DenseScaledSplit { offset0, offset1, coeffs, .. } => {
                let len = coeffs.len();
                offset0.checked_add(len).is_some_and(|end| end <= num_vars)
                    && offset1.checked_add(len).is_some_and(|end| end <= num_vars)
            }
            RowTerm::PrgMatrixRow { offset, len, .. }
            | RowTerm::PrgMatrixRow256 { offset, len, .. } => {
                offset.checked_add(*len).is_some_and(|end| end <= num_vars)
            }
            RowTerm::PrgMatrixRowSplit { offset0, offset1, len, .. }
            | RowTerm::PrgMatrixRowSplit256 { offset0, offset1, len, .. } => {
                offset0.checked_add(*len).is_some_and(|end| end <= num_vars)
                    && offset1.checked_add(*len).is_some_and(|end| end <= num_vars)
            }
            RowTerm::GadgetWeighted { digits, entries, .. } => {
                *digits > 0
                    && entries.iter().all(|&(off, _)| {
                        off.checked_add(*digits).is_some_and(|end| end <= num_vars)
                    })
            }
            RowTerm::GadgetScalarWeighted { digits, entries, .. } => {
                *digits > 0
                    && entries.iter().all(|&(off, _)| {
                        off.checked_add(*digits).is_some_and(|end| end <= num_vars)
                    })
            }
            RowTerm::TensorEvalFq4 { rho_in, limb, offset, .. } => {
                if *limb >= 4 || rho_in.len() >= usize::BITS as usize {
                    return false;
                }
                let len = 1usize << rho_in.len();
                offset.checked_add(len).is_some_and(|end| end <= num_vars)
            }
            RowTerm::TensorEvalFq4Split { rho_in, limb, offset0, offset1, .. } => {
                if *limb >= 4 || rho_in.len() >= usize::BITS as usize {
                    return false;
                }
                let len = 1usize << rho_in.len();
                offset0.checked_add(len).is_some_and(|end| end <= num_vars)
                    && offset1.checked_add(len).is_some_and(|end| end <= num_vars)
            }
            RowTerm::MleEvalFq4 { rho_in, limb, offset, len, .. } => {
                if *limb >= 4 || rho_in.len() >= usize::BITS as usize {
                    return false;
                }
                let cap = 1usize << rho_in.len();
                *len <= cap && offset.checked_add(*len).is_some_and(|end| end <= num_vars)
            }
        }
    }
}

/// Full-ring linear constraint `<row, y> == rhs` in `R_q`.
#[derive(Clone, PartialEq, Eq)]
pub struct LinearRow {
    pub terms: Vec<RowTerm>,
    pub rhs: Rq,
}

impl LinearRow {
    /// Construct a structured row from explicit `RowTerm`s and `rhs`.
    pub fn new(terms: Vec<RowTerm>, rhs: Rq) -> Self {
        Self { terms, rhs }
    }

    /// Construct a dense row `<coeffs, y> == rhs` starting at witness offset `0`.
    pub fn dense(coeffs: Vec<Rq>, rhs: Rq) -> Self {
        Self {
            terms: vec![RowTerm::DenseScaled { offset: 0, scale: F::ONE, coeffs }],
            rhs,
        }
    }

    /// Evaluate `<self, y>` in `R_q`.
    pub fn eval(&self, y: &[[i16; D]]) -> Rq {
        let mut acc = [F::ZERO; D];
        for term in &self.terms {
            term.eval_into(y, &mut acc);
        }
        Rq(acc)
    }

    /// Evaluate `<self, y>` in `R_q` on a signed `i32` witness.
    pub fn eval_i32(&self, y: &[[i32; D]]) -> Rq {
        let mut acc = [F::ZERO; D];
        for term in &self.terms {
            term.eval_into_i32(y, &mut acc);
        }
        Rq(acc)
    }

    /// Accumulate `alpha * self` into `phi`.
    pub fn accumulate_scaled_into(&self, alpha: &Rq, phi: &mut [Rq]) {
        for term in &self.terms {
            term.accumulate_scaled_into(alpha, phi);
        }
    }
}

/// Constant-term linear constraint `ct(<row, y>) == rhs` in `F_q`.
#[derive(Clone, PartialEq, Eq)]
pub struct CtRow {
    pub terms: Vec<RowTerm>,
    pub rhs: F,
}

impl CtRow {
    /// Construct a structured constant-term row from `RowTerm`s and scalar `rhs`.
    pub fn new(terms: Vec<RowTerm>, rhs: F) -> Self {
        Self { terms, rhs }
    }

    /// Construct a dense constant-term row `ct(<coeffs, y>) == rhs`.
    pub fn dense(coeffs: Vec<Rq>, rhs: F) -> Self {
        Self {
            terms: vec![RowTerm::DenseScaled { offset: 0, scale: F::ONE, coeffs }],
            rhs,
        }
    }

    /// Evaluate `ct(<self, y>)` in `F_q`.
    pub fn eval_ct(&self, y: &[[i16; D]]) -> F {
        let mut acc = [F::ZERO; D];
        for term in &self.terms {
            term.eval_into(y, &mut acc);
        }
        acc[0]
    }

    /// Evaluate `ct(<self, y>)` in `F_q` on a signed `i32` witness.
    pub fn eval_ct_i32(&self, y: &[[i32; D]]) -> F {
        let mut acc = [F::ZERO; D];
        for term in &self.terms {
            term.eval_into_i32(y, &mut acc);
        }
        acc[0]
    }

    /// Accumulate `w * self` (scalar `w in F_q`) into `phi`.
    pub fn accumulate_scalar_into(&self, w: F, phi: &mut [Rq]) {
        for term in &self.terms {
            term.accumulate_scalar_into(w, phi);
        }
    }
}

/// Exact residue `2^64 mod P = 2^32 + 31`.
const REL_EPSILON: u64 = (1u64 << 32) + 31;
/// Exact residue `2^128 mod P = (2^32 + 31)^2 mod P = 63 * 2^32 + 992`.
const REL_EPSILON_SQ_MOD_P: u128 = 63 * (1u128 << 32) + 992;

/// Exact modular reduction of `lo + hi * 2^128` modulo `P` when `hi <= 15`.
#[inline(always)]
fn reduce_u192_small_hi(lo: u128, hi: u64) -> F {
    debug_assert!(hi <= 15);
    let t = (lo as u64 as u128)
        + (lo >> 64) * (REL_EPSILON as u128)
        + (hi as u128) * REL_EPSILON_SQ_MOD_P;
    let t2 = (t as u64 as u128) + (t >> 64) * (REL_EPSILON as u128);
    let (r, carry) = (t2 as u64).overflowing_add(((t2 >> 64) as u64) * REL_EPSILON);
    let r = if carry { r + REL_EPSILON } else { r };
    F(if r >= P { r - P } else { r })
}

/// Exact 4-term base-field dot product `a0*b0 + a1*b1 + a2*b2 + a3*b3 mod P` with one reduction.
#[inline(always)]
fn dot4_mod_p(a0: F, b0: F, a1: F, b1: F, a2: F, b2: F, a3: F, b3: F) -> F {
    let mut lo = crate::field::mul_wide(a0.0, b0.0);
    let mut hi = 0u64;
    let (s, c) = lo.overflowing_add(crate::field::mul_wide(a1.0, b1.0));
    lo = s;
    hi += c as u64;
    let (s, c) = lo.overflowing_add(crate::field::mul_wide(a2.0, b2.0));
    lo = s;
    hi += c as u64;
    let (s, c) = lo.overflowing_add(crate::field::mul_wide(a3.0, b3.0));
    lo = s;
    hi += c as u64;
    reduce_u192_small_hi(lo, hi)
}

/// 64-byte-aligned 52-bit radix split of 4 ring elements (`g = g_lo + g_hi * 2^52`) for AVX-512IFMA.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct GSplitIfma {
    lo: [[u64; D]; 4],
    hi: [[u64; D]; 4],
}

#[cfg(target_arch = "x86_64")]
impl GSplitIfma {
    fn from_rq_arr(polys: &[Rq; 4]) -> Self {
        const MASK52: u64 = (1u64 << 52) - 1;
        let mut lo = [[0u64; D]; 4];
        let mut hi = [[0u64; D]; 4];
        for c in 0..4 {
            for k in 0..D {
                let v = polys[c].0[k].0;
                lo[c][k] = v & MASK52;
                hi[c][k] = v >> 52;
            }
        }
        Self { lo, hi }
    }

    fn from_ntt_arr(polys: &[RqNtt; 4]) -> Self {
        const MASK52: u64 = (1u64 << 52) - 1;
        let mut lo = [[0u64; D]; 4];
        let mut hi = [[0u64; D]; 4];
        for c in 0..4 {
            for k in 0..D {
                let v = polys[c].0[k].0;
                lo[c][k] = v & MASK52;
                hi[c][k] = v >> 52;
            }
        }
        Self { lo, hi }
    }
}

/// Add `rhs` into `dst` coefficient-wise in NTT domain.
#[inline]
pub(crate) fn add_rq_ntt(dst: &mut RqNtt, rhs: &RqNtt) {
    for k in 0..D {
        dst.0[k] = dst.0[k].add(rhs.0[k]);
    }
}

/// Powers `base^d` (`d < digits`) of the gadget base `2^log_base` in `F_q`.
fn gadget_base_powers(log_base: u32, digits: usize) -> Vec<F> {
    let base = F::from_u64(1u64 << log_base);
    let mut pows = Vec::with_capacity(digits);
    let mut p = F::ONE;
    for _ in 0..digits {
        pows.push(p);
        p = p.mul(base);
    }
    pows
}

/// Chunk-folded row weights of gadget terms: for each `(w, term)`, the first chunk index `i_0`
/// reached by the term's columns inside the window `[w0, w1)` and the products `c_ntt[i] * w`
/// for the chunks from `i_0` to the last one reached (empty when no column is in the window).
fn gadget_folded_weights(
    terms: &[(RqNtt, &RowTerm)],
    c_ntt: &[RqNtt],
    m: usize,
    w0: usize,
    w1: usize,
    threads: usize,
) -> Vec<(usize, Vec<RqNtt>)> {
    let span = |term: &RowTerm| -> Option<(usize, usize)> {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        let mut add = |off: usize, digits: usize| {
            let (a, b) = (off.max(w0), (off + digits).min(w1));
            if a < b {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        };
        match term {
            RowTerm::GadgetWeighted { digits, entries, .. } => {
                entries.iter().for_each(|&(off, _)| add(off, *digits));
            }
            RowTerm::GadgetScalarWeighted { digits, entries, .. } => {
                entries.iter().filter(|e| e.1 != F::ZERO).for_each(|&(off, _)| add(off, *digits));
            }
            _ => unreachable!("gadget_folded_weights called on a non-gadget RowTerm"),
        }
        (lo < hi).then(|| (lo / m, (hi - 1) / m))
    };
    let one = |t: usize| -> (usize, Vec<RqNtt>) {
        let (w, term) = &terms[t];
        match span(term) {
            Some((i_lo, i_hi)) => (
                i_lo,
                c_ntt[i_lo..=i_hi]
                    .iter()
                    .map(|c| {
                        l0_kernels::mac_slices_ntt(core::slice::from_ref(c), core::slice::from_ref(w))
                    })
                    .collect(),
            ),
            None => (0, Vec::new()),
        }
    };
    if threads <= 1 || terms.len() < 4 {
        (0..terms.len()).map(one).collect()
    } else {
        crate::pool::par_map(threads, terms.len(), one)
    }
}

/// Add the gadget terms `terms` (row weight `w`, term) of a chunk-folded aggregation into the
/// evaluation-form columns `j_lo..j_lo + acc.len()` of `phi_c`: relation column `col` inside the
/// window `[w0, w1)` contributes `c_{col / m} * w * (its gadget coefficient)` to column
/// `col % m`. `weights` holds the products `c_i * w` from [`gadget_folded_weights`], so a
/// weighted entry costs one ring product per chunk it reaches (the digit factors `base^d` are
/// base-field scalings) and a scalar entry only base-field scalings. The evaluation form of an
/// entry's ring weight is reused when the previous weighted term carries the same weight at the
/// same entry position (the rows of one commitment share their chunk weights).
fn accumulate_gadget_terms_folded(
    terms: &[(RqNtt, &RowTerm)],
    weights: &[(usize, Vec<RqNtt>)],
    m: usize,
    acc: &mut [RqNtt],
    j_lo: usize,
    w0: usize,
    w1: usize,
) {
    let j_hi = j_lo + acc.len();
    let owned = |col: usize| col >= w0 && col < w1 && (j_lo..j_hi).contains(&(col % m));
    // Per entry position: (index of the term whose weight it holds, that weight's NTT form).
    let mut w_cache: Vec<Option<(usize, RqNtt)>> = Vec::new();
    let mut prev_weighted: Option<usize> = None;
    for (t, ((_, term), (i_base, ca))) in terms.iter().zip(weights).enumerate() {
        if ca.is_empty() {
            continue;
        }
        match term {
            RowTerm::GadgetWeighted { log_base, digits, entries } => {
                let pows = gadget_base_powers(*log_base, *digits);
                let prev_entries = prev_weighted.and_then(|p| match terms[p].1 {
                    RowTerm::GadgetWeighted { entries, .. } => Some(entries),
                    _ => None,
                });
                if w_cache.len() < entries.len() {
                    w_cache.resize(entries.len(), None);
                }
                for (e, (chunk_off, weight)) in entries.iter().enumerate() {
                    let chunk_off = *chunk_off;
                    if chunk_off + *digits <= w0 || chunk_off >= w1 {
                        continue;
                    }
                    let mut cur_i = usize::MAX;
                    let mut prod = RqNtt::zero();
                    for (d, pow) in pows.iter().enumerate() {
                        let col = chunk_off + d;
                        if !owned(col) {
                            continue;
                        }
                        let i = col / m;
                        if i != cur_i {
                            let w_ntt = match w_cache[e] {
                                Some((tc, v)) if tc == t => v,
                                Some((tc, v))
                                    if Some(tc) == prev_weighted
                                        && prev_entries
                                            .and_then(|pe| pe.get(e))
                                            .is_some_and(|x| x.1 == *weight) =>
                                {
                                    v
                                }
                                _ => l0_kernels::rq_forward(weight),
                            };
                            w_cache[e] = Some((t, w_ntt));
                            prod = l0_kernels::mac_slices_ntt(
                                core::slice::from_ref(&ca[i - i_base]),
                                core::slice::from_ref(&w_ntt),
                            );
                            cur_i = i;
                        }
                        l0_kernels::add_scaled_rq_ntt(&mut acc[col % m - j_lo], &prod, *pow);
                    }
                }
                prev_weighted = Some(t);
            }
            RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                let pows = gadget_base_powers(*log_base, *digits);
                for &(chunk_off, scalar) in entries {
                    if scalar == F::ZERO || chunk_off + *digits <= w0 || chunk_off >= w1 {
                        continue;
                    }
                    for (d, pow) in pows.iter().enumerate() {
                        let col = chunk_off + d;
                        if owned(col) {
                            l0_kernels::add_scaled_rq_ntt(
                                &mut acc[col % m - j_lo],
                                &ca[col / m - i_base],
                                scalar.mul(*pow),
                            );
                        }
                    }
                }
            }
            _ => unreachable!("accumulate_gadget_terms_folded called on a non-gadget RowTerm"),
        }
    }
}

/// Collapse `sum_{l=0..3} beta[l] * sum_{c=0..3} fq4_limb_weights(e, l)[c] * g.c[c]` into 4 fixed
/// NTT-domain ring elements `[P0, P1, P2, P3]` such that the expression in NTT domain equals
/// `e0*P0 + e1*P1 + e2*P2 + e3*P3` for every `e = (e0, e1, e2, e3) in F_{q^4}`.
fn collapse_fq4_limb_polys_ntt(g: &Rq4, beta_ntt: &[RqNtt; 4]) -> [RqNtt; 4] {
    let g_ntt = [
        RqNtt::forward(&g.c[0]),
        RqNtt::forward(&g.c[1]),
        RqNtt::forward(&g.c[2]),
        RqNtt::forward(&g.c[3]),
    ];
    let eta = F::ONE.mul_eta();
    let b_eta0 = beta_ntt[0].scale(eta);
    let b_eta1 = beta_ntt[1].scale(eta);
    let b_eta2 = beta_ntt[2].scale(eta);

    // P0 (coeff of e0): b0*g0 + b1*g1 + b2*g2 + b3*g3
    let mut a0 = RqNttAcc::new();
    a0.mac(&beta_ntt[0], &g_ntt[0]);
    a0.mac(&beta_ntt[1], &g_ntt[1]);
    a0.mac(&beta_ntt[2], &g_ntt[2]);
    a0.mac(&beta_ntt[3], &g_ntt[3]);

    // P1 (coeff of e1): eta*b0*g1 + b1*g0 + eta*b2*g3 + b3*g2
    let mut a1 = RqNttAcc::new();
    a1.mac(&b_eta0, &g_ntt[1]);
    a1.mac(&beta_ntt[1], &g_ntt[0]);
    a1.mac(&b_eta2, &g_ntt[3]);
    a1.mac(&beta_ntt[3], &g_ntt[2]);

    // P2 (coeff of e2): eta*b0*g3 + b1*g2 + b2*g0 + b3*g1
    let mut a2 = RqNttAcc::new();
    a2.mac(&b_eta0, &g_ntt[3]);
    a2.mac(&beta_ntt[1], &g_ntt[2]);
    a2.mac(&beta_ntt[2], &g_ntt[0]);
    a2.mac(&beta_ntt[3], &g_ntt[1]);

    // P3 (coeff of e3): eta*b0*g2 + eta*b1*g3 + eta*b2*g1 + b3*g0
    let mut a3 = RqNttAcc::new();
    a3.mac(&b_eta0, &g_ntt[2]);
    a3.mac(&b_eta1, &g_ntt[3]);
    a3.mac(&b_eta2, &g_ntt[1]);
    a3.mac(&beta_ntt[3], &g_ntt[0]);

    [a0.finish_ntt(), a1.finish_ntt(), a2.finish_ntt(), a3.finish_ntt()]
}

/// Collapse `sum_{l=0..3} beta[l] * sum_{c=0..3} fq4_limb_weights(e, l)[c] * g.c[c]` into 4 fixed
/// ring elements `[P0, P1, P2, P3]` such that the expression equals
/// `e0*P0 + e1*P1 + e2*P2 + e3*P3` for every `e = (e0, e1, e2, e3) in F_{q^4}`.
fn collapse_fq4_limb_polys(g: &Rq4, beta_ntt: &[RqNtt; 4]) -> [Rq; 4] {
    collapse_fq4_limb_polys_ntt(g, beta_ntt).map(|p| p.inverse())
}

/// Precomputed 4-polynomial table for `dst += e0*P0 + e1*P1 + e2*P2 + e3*P3` with optional
/// AVX-512IFMA 52-bit or AArch64 NEON 22-bit split representation.
struct CollapsedPoly4 {
    raw: [[u64; D]; 4],
    #[cfg(target_arch = "x86_64")]
    ifma: Option<GSplitIfma>,
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    neon_u22: Option<Box<l0_kernels::neon_u22::GSplitNeonU22>>,
}

impl CollapsedPoly4 {
    fn from_rq_arr(polys: &[Rq; 4]) -> Self {
        let mut raw = [[0u64; D]; 4];
        for c in 0..4 {
            for k in 0..D {
                raw[c][k] = polys[c].0[k].0;
            }
        }
        #[cfg(target_arch = "x86_64")]
        let ifma = if crate::simd::ifma_allowed() {
            Some(GSplitIfma::from_rq_arr(polys))
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let neon_u22 = if !use_legacy_l0_flow()
            && l0_kernels::a64_l0_poly4() == l0_kernels::A64L0Poly4::NeonU22
        {
            Some(Box::new(l0_kernels::neon_u22::GSplitNeonU22::from_rq_arr(polys)))
        } else {
            None
        };
        Self {
            raw,
            #[cfg(target_arch = "x86_64")]
            ifma,
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            neon_u22,
        }
    }

    fn from_ntt_arr(polys: &[RqNtt; 4]) -> Self {
        let mut raw = [[0u64; D]; 4];
        for c in 0..4 {
            for k in 0..D {
                raw[c][k] = polys[c].0[k].0;
            }
        }
        #[cfg(target_arch = "x86_64")]
        let ifma = if crate::simd::ifma_allowed() {
            Some(GSplitIfma::from_ntt_arr(polys))
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let neon_u22 = if !use_legacy_l0_flow()
            && l0_kernels::a64_l0_poly4() == l0_kernels::A64L0Poly4::NeonU22
        {
            Some(Box::new(l0_kernels::neon_u22::GSplitNeonU22::from_ntt_arr(polys)))
        } else {
            None
        };
        Self {
            raw,
            #[cfg(target_arch = "x86_64")]
            ifma,
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            neon_u22,
        }
    }

    #[inline(always)]
    fn mac_scalar_into(&self, dst: &mut [F; D], e: [F; 4]) {
        let w0 = e[0].0;
        let w1 = e[1].0;
        let w2 = e[2].0;
        let w3 = e[3].0;
        let g0 = &self.raw[0];
        let g1 = &self.raw[1];
        let g2 = &self.raw[2];
        let g3 = &self.raw[3];
        for k in 0..D {
            let mut lo = dst[k].0 as u128;
            let mut hi = 0u64;
            let (s, c) = lo.overflowing_add(crate::field::mul_wide(w0, g0[k]));
            lo = s;
            hi += c as u64;
            let (s, c) = lo.overflowing_add(crate::field::mul_wide(w1, g1[k]));
            lo = s;
            hi += c as u64;
            let (s, c) = lo.overflowing_add(crate::field::mul_wide(w2, g2[k]));
            lo = s;
            hi += c as u64;
            let (s, c) = lo.overflowing_add(crate::field::mul_wide(w3, g3[k]));
            lo = s;
            hi += c as u64;
            dst[k] = reduce_u192_small_hi(lo, hi);
        }
    }

    /// Accumulate `eq(rho_in, j_lo + off) * P[0..4]` into `dst[off]` for `off in 0..dst.len()`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_range(
        &self,
        eq_lo: &[Fq4],
        eq_hi: &[Fq4],
        lo_bits: usize,
        mask_lo: usize,
        j_lo: usize,
        dst: &mut [Rq],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::ifma_allowed() {
            if let Some(ref g_split) = self.ifma {
                // SAFETY: `crate::simd::ifma_allowed()` verified AVX-512F + AVX-512IFMA support.
                unsafe {
                    mac_collapsed_range_ifma(eq_lo, eq_hi, lo_bits, mask_lo, g_split, j_lo, dst);
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
            unsafe {
                mac_collapsed_range_avx2(eq_lo, eq_hi, lo_bits, mask_lo, &self.raw, j_lo, dst);
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(ref g_neon) = self.neon_u22 {
            for (off, d) in dst.iter_mut().enumerate() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                g_neon.mac_into(&mut d.0, [e0.0, e1.0, e2.0, e3.0]);
            }
            return;
        }
        if l0_kernels::has_fast_mac4_rq() {
            for (off, d) in dst.iter_mut().enumerate() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                l0_kernels::mac4_rq_into(&mut d.0, [e0.0, e1.0, e2.0, e3.0], &self.raw);
            }
            return;
        }
        for (off, d) in dst.iter_mut().enumerate() {
            let j = j_lo + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            self.mac_scalar_into(&mut d.0, ej.to_base_coeffs());
        }
    }

    /// Accumulate `eq(rho_in, j_lo + off) * P0` into `c0[off]` and `eq * P1` into `c1[off]`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_split_range(
        &self,
        other: &CollapsedPoly4,
        eq_lo: &[Fq4],
        eq_hi: &[Fq4],
        lo_bits: usize,
        mask_lo: usize,
        j_lo: usize,
        c0: &mut [Rq],
        c1: &mut [Rq],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::ifma_allowed() {
            if let (Some(ref g0), Some(ref g1)) = (&self.ifma, &other.ifma) {
                // SAFETY: `crate::simd::ifma_allowed()` verified AVX-512F + AVX-512IFMA support.
                unsafe {
                    mac_collapsed_split_range_ifma(
                        eq_lo, eq_hi, lo_bits, mask_lo, g0, g1, j_lo, c0, c1,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
            unsafe {
                mac_collapsed_split_range_avx2(
                    eq_lo, eq_hi, lo_bits, mask_lo, &self.raw, &other.raw, j_lo, c0, c1,
                );
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let (Some(ref g0), Some(ref g1)) = (&self.neon_u22, &other.neon_u22) {
            for off in 0..c0.len() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                g0.mac_split_into(g1, &mut c0[off].0, &mut c1[off].0, [e0.0, e1.0, e2.0, e3.0]);
            }
            return;
        }
        if l0_kernels::has_fast_mac4_rq() {
            for off in 0..c0.len() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                let w = [e0.0, e1.0, e2.0, e3.0];
                l0_kernels::mac4_rq_into(&mut c0[off].0, w, &self.raw);
                l0_kernels::mac4_rq_into(&mut c1[off].0, w, &other.raw);
            }
            return;
        }
        for off in 0..c0.len() {
            let j = j_lo + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            let e = ej.to_base_coeffs();
            self.mac_scalar_into(&mut c0[off].0, e);
            other.mac_scalar_into(&mut c1[off].0, e);
        }
    }

    /// Accumulate `eq(rho_in, j_lo + off) * P_ntt[0..4]` into NTT-domain `dst[off]`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_range_ntt(
        &self,
        eq_lo: &[Fq4],
        eq_hi: &[Fq4],
        lo_bits: usize,
        mask_lo: usize,
        j_lo: usize,
        dst: &mut [RqNtt],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::ifma_allowed() {
            if let Some(ref g_split) = self.ifma {
                // SAFETY: `crate::simd::ifma_allowed()` verified AVX-512F + AVX-512IFMA support.
                unsafe {
                    mac_collapsed_range_ifma_ntt(eq_lo, eq_hi, lo_bits, mask_lo, g_split, j_lo, dst);
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
            unsafe {
                mac_collapsed_range_avx2_ntt(eq_lo, eq_hi, lo_bits, mask_lo, &self.raw, j_lo, dst);
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(ref g_neon) = self.neon_u22 {
            for (off, d) in dst.iter_mut().enumerate() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                g_neon.mac_into(&mut d.0, [e0.0, e1.0, e2.0, e3.0]);
            }
            return;
        }
        if l0_kernels::has_fast_mac4_rq() {
            for (off, d) in dst.iter_mut().enumerate() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                l0_kernels::mac4_rq_into(&mut d.0, [e0.0, e1.0, e2.0, e3.0], &self.raw);
            }
            return;
        }
        for (off, d) in dst.iter_mut().enumerate() {
            let j = j_lo + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            self.mac_scalar_into(&mut d.0, ej.to_base_coeffs());
        }
    }

    /// Accumulate `eq(rho_in, j_lo + off) * P0_ntt` into `c0[off]` and `eq * P1_ntt` into `c1[off]`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_split_range_ntt(
        &self,
        other: &CollapsedPoly4,
        eq_lo: &[Fq4],
        eq_hi: &[Fq4],
        lo_bits: usize,
        mask_lo: usize,
        j_lo: usize,
        c0: &mut [RqNtt],
        c1: &mut [RqNtt],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::ifma_allowed() {
            if let (Some(ref g0), Some(ref g1)) = (&self.ifma, &other.ifma) {
                // SAFETY: `crate::simd::ifma_allowed()` verified AVX-512F + AVX-512IFMA support.
                unsafe {
                    mac_collapsed_split_range_ifma_ntt(
                        eq_lo, eq_hi, lo_bits, mask_lo, g0, g1, j_lo, c0, c1,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
            unsafe {
                mac_collapsed_split_range_avx2_ntt(
                    eq_lo, eq_hi, lo_bits, mask_lo, &self.raw, &other.raw, j_lo, c0, c1,
                );
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let (Some(ref g0), Some(ref g1)) = (&self.neon_u22, &other.neon_u22) {
            for off in 0..c0.len() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                g0.mac_split_into(g1, &mut c0[off].0, &mut c1[off].0, [e0.0, e1.0, e2.0, e3.0]);
            }
            return;
        }
        if l0_kernels::has_fast_mac4_rq() {
            for off in 0..c0.len() {
                let j = j_lo + off;
                let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                let w = [e0.0, e1.0, e2.0, e3.0];
                l0_kernels::mac4_rq_into(&mut c0[off].0, w, &self.raw);
                l0_kernels::mac4_rq_into(&mut c1[off].0, w, &other.raw);
            }
            return;
        }
        for off in 0..c0.len() {
            let j = j_lo + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            let e = ej.to_base_coeffs();
            self.mac_scalar_into(&mut c0[off].0, e);
            other.mac_scalar_into(&mut c1[off].0, e);
        }
    }

    fn accumulate_full_eq_ntt(&self, eq_slice: &[Fq4], dst: &mut [RqNtt]) {
        #[cfg(all(target_arch = "x86_64", not(feature = "no-avx512")))]
        if crate::simd::ifma_allowed() {
            if let Some(ref g_split) = self.ifma {
                // SAFETY: `crate::simd::ifma_allowed()` verified AVX-512F + AVX-512IFMA support.
                unsafe {
                    mac_collapsed_full_ifma_ntt(eq_slice, g_split, dst);
                }
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
            unsafe {
                mac_collapsed_full_avx2_ntt(eq_slice, &self.raw, dst);
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if let Some(ref g_neon) = self.neon_u22 {
            for (d, &ej) in dst.iter_mut().zip(eq_slice.iter()) {
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                g_neon.mac_into(&mut d.0, [e0.0, e1.0, e2.0, e3.0]);
            }
            return;
        }
        if l0_kernels::has_fast_mac4_rq() {
            for (d, &ej) in dst.iter_mut().zip(eq_slice.iter()) {
                let [e0, e1, e2, e3] = ej.to_base_coeffs();
                l0_kernels::mac4_rq_into(&mut d.0, [e0.0, e1.0, e2.0, e3.0], &self.raw);
            }
            return;
        }
        for (d, &ej) in dst.iter_mut().zip(eq_slice.iter()) {
            self.mac_scalar_into(&mut d.0, ej.to_base_coeffs());
        }
    }
}

/// Accumulate `dst[k] = (dst[k] + sum_{c=0..4} w[c] * g_raw[c][k]) mod P` for all `k in 0..64`
/// using 4-lane AVX2 `vpmuludq` 4-limb deferred accumulation and a single canonical reduction
/// mod `P = 2^64 - (2^32 + 31)`. Bit-identical to scalar `F_P`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mac4_rq_avx2(dst: &mut [F; D], w: [u64; 4], g_raw: &[[u64; D]; 4]) {
    use crate::sc2_avx2::{avx2_mac_4limb, reduce4_f4, Fq4x4Consts};
    use core::arch::x86_64::*;

    const MASK32: u64 = 0xFFFF_FFFF;
    let consts = Fq4x4Consts::new();
    let m = consts.mask32;
    let z = _mm256_setzero_si256();

    let dst_ptr = dst.as_mut_ptr() as *mut u64;
    let gps = [
        g_raw[0].as_ptr(),
        g_raw[1].as_ptr(),
        g_raw[2].as_ptr(),
        g_raw[3].as_ptr(),
    ];

    for off in (0..D).step_by(4) {
        let dv = _mm256_loadu_si256(dst_ptr.add(off) as *const __m256i);
        let mut r0 = _mm256_and_si256(dv, m);
        let mut r1 = _mm256_srli_epi64::<32>(dv);
        let mut r2 = z;
        let mut r3 = z;

        for c in 0..4 {
            let wc = w[c];
            let wl = _mm256_set1_epi64x((wc & MASK32) as i64);
            let wh = _mm256_set1_epi64x((wc >> 32) as i64);
            let x = _mm256_loadu_si256(gps[c].add(off) as *const __m256i);
            let xh = _mm256_srli_epi64::<32>(x);
            avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, x, xh, wl, wh, m);
        }

        _mm256_storeu_si256(
            dst_ptr.add(off) as *mut __m256i,
            reduce4_f4(r0, r1, r2, r3, &consts),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mac_collapsed_full_avx2_ntt(
    eq_slice: &[Fq4],
    g_raw: &[[u64; D]; 4],
    dst: &mut [RqNtt],
) {
    for (d, &ej) in dst.iter_mut().zip(eq_slice.iter()) {
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        mac4_rq_avx2(&mut d.0, [e0.0, e1.0, e2.0, e3.0], g_raw);
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "no-avx512")))]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_collapsed_full_ifma_ntt(
    eq_slice: &[Fq4],
    g_split: &GSplitIfma,
    dst: &mut [RqNtt],
) {
    for (d, &ej) in dst.iter_mut().zip(eq_slice.iter()) {
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        mac4_rq_ifma(&mut d.0, [e0.0, e1.0, e2.0, e3.0], g_split);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mac_collapsed_range_avx2(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g_raw: &[[u64; D]; 4],
    j_lo: usize,
    dst: &mut [Rq],
) {
    for (off, d) in dst.iter_mut().enumerate() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        mac4_rq_avx2(&mut d.0, [e0.0, e1.0, e2.0, e3.0], g_raw);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_collapsed_split_range_avx2(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g0: &[[u64; D]; 4],
    g1: &[[u64; D]; 4],
    j_lo: usize,
    c0: &mut [Rq],
    c1: &mut [Rq],
) {
    for off in 0..c0.len() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        let w = [e0.0, e1.0, e2.0, e3.0];
        mac4_rq_avx2(&mut c0[off].0, w, g0);
        mac4_rq_avx2(&mut c1[off].0, w, g1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mac_collapsed_range_avx2_ntt(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g_raw: &[[u64; D]; 4],
    j_lo: usize,
    dst: &mut [RqNtt],
) {
    for (off, d) in dst.iter_mut().enumerate() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        mac4_rq_avx2(&mut d.0, [e0.0, e1.0, e2.0, e3.0], g_raw);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mac_collapsed_split_range_avx2_ntt(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g0: &[[u64; D]; 4],
    g1: &[[u64; D]; 4],
    j_lo: usize,
    c0: &mut [RqNtt],
    c1: &mut [RqNtt],
) {
    for off in 0..c0.len() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        let w = [e0.0, e1.0, e2.0, e3.0];
        mac4_rq_avx2(&mut c0[off].0, w, g0);
        mac4_rq_avx2(&mut c1[off].0, w, g1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_mle_range_avx2(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    limb_weights: &[[F; 4]; JL_LIFTS],
    active_lifts: &[bool; JL_LIFTS],
    g_raw: &[[u64; D]; 4],
    j_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
) {
    let count = dst0.len();
    for off in 0..count {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        let e1_3 = e1.mul_eta();
        let e2_3 = e2.mul_eta();
        let e3_3 = e3.mul_eta();

        let dsts: [&mut [F; D]; JL_LIFTS] =
            [&mut dst0[off].0, &mut dst1[off].0, &mut dst2[off].0];
        for l_idx in 0..JL_LIFTS {
            if !active_lifts[l_idx] {
                continue;
            }
            let [s0, s1, s2, s3] = limb_weights[l_idx];
            let w = [
                dot4_mod_p(s0, e0, s1, e1, s2, e2, s3, e3).0,
                dot4_mod_p(s0, e1_3, s1, e0, s2, e3_3, s3, e2).0,
                dot4_mod_p(s0, e3_3, s1, e2, s2, e0, s3, e1).0,
                dot4_mod_p(s0, e2_3, s1, e3_3, s2, e1_3, s3, e0).0,
            ];
            mac4_rq_avx2(dsts[l_idx], w, g_raw);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_collapsed_range_ifma_ntt(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g_split: &GSplitIfma,
    j_lo: usize,
    dst: &mut [RqNtt],
) {
    for (off, d) in dst.iter_mut().enumerate() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        mac4_rq_ifma(&mut d.0, [e0.0, e1.0, e2.0, e3.0], g_split);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_collapsed_split_range_ifma_ntt(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g0: &GSplitIfma,
    g1: &GSplitIfma,
    j_lo: usize,
    c0: &mut [RqNtt],
    c1: &mut [RqNtt],
) {
    for off in 0..c0.len() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        let w = [e0.0, e1.0, e2.0, e3.0];
        mac4_rq_ifma(&mut c0[off].0, w, g0);
        mac4_rq_ifma(&mut c1[off].0, w, g1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_collapsed_range_ifma(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g_split: &GSplitIfma,
    j_lo: usize,
    dst: &mut [Rq],
) {
    for (off, d) in dst.iter_mut().enumerate() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        mac4_rq_ifma(&mut d.0, [e0.0, e1.0, e2.0, e3.0], g_split);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mac_collapsed_split_range_ifma(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    g0: &GSplitIfma,
    g1: &GSplitIfma,
    j_lo: usize,
    c0: &mut [Rq],
    c1: &mut [Rq],
) {
    for off in 0..c0.len() {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        let w = [e0.0, e1.0, e2.0, e3.0];
        mac4_rq_ifma(&mut c0[off].0, w, g0);
        mac4_rq_ifma(&mut c1[off].0, w, g1);
    }
}

/// Accumulate `dst[k] = (dst[k] + sum_{c=0..4} w[c] * g[c][k]) mod P` for all `k in 0..64`
/// using 8-way AVX-512IFMA (`vpmadd52luq` / `vpmadd52huq`), bit-identical to scalar `F_P`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn mac4_rq_ifma(dst: &mut [F; D], w: [u64; 4], g: &GSplitIfma) {
    use core::arch::x86_64::*;

    const MASK52: u64 = (1u64 << 52) - 1;
    // Exact residue 2^104 mod P = (1 << 45) + 7936 (< 2^46 < 2^52).
    const K104: u64 = (1u64 << 45) + 7936;

    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(REL_EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_zero = _mm512_setzero_si512();
    let v_one = _mm512_set1_epi64(1);

    let wl0 = _mm512_set1_epi64((w[0] & MASK52) as i64);
    let wh0 = _mm512_set1_epi64((w[0] >> 52) as i64);
    let wl1 = _mm512_set1_epi64((w[1] & MASK52) as i64);
    let wh1 = _mm512_set1_epi64((w[1] >> 52) as i64);
    let wl2 = _mm512_set1_epi64((w[2] & MASK52) as i64);
    let wh2 = _mm512_set1_epi64((w[2] >> 52) as i64);
    let wl3 = _mm512_set1_epi64((w[3] & MASK52) as i64);
    let wh3 = _mm512_set1_epi64((w[3] >> 52) as i64);

    let dst_ptr = dst.as_mut_ptr() as *mut u64;
    for blk in 0..(D / 8) {
        let off = blk * 8;
        let dv = _mm512_loadu_si512(dst_ptr.add(off) as *const __m512i);
        let mut acc0 = _mm512_and_si512(dv, v_mask52);
        let mut acc1 = _mm512_srli_epi64::<52>(dv);
        let mut acc2 = v_zero;

        let gl0 = _mm512_load_si512(g.lo[0].as_ptr().add(off) as *const __m512i);
        let gh0 = _mm512_load_si512(g.hi[0].as_ptr().add(off) as *const __m512i);
        acc0 = _mm512_madd52lo_epu64(acc0, gl0, wl0);
        acc1 = _mm512_madd52hi_epu64(acc1, gl0, wl0);
        acc1 = _mm512_madd52lo_epu64(acc1, gl0, wh0);
        acc2 = _mm512_madd52hi_epu64(acc2, gl0, wh0);
        acc1 = _mm512_madd52lo_epu64(acc1, gh0, wl0);
        acc2 = _mm512_madd52hi_epu64(acc2, gh0, wl0);
        acc2 = _mm512_madd52lo_epu64(acc2, gh0, wh0);

        let gl1 = _mm512_load_si512(g.lo[1].as_ptr().add(off) as *const __m512i);
        let gh1 = _mm512_load_si512(g.hi[1].as_ptr().add(off) as *const __m512i);
        acc0 = _mm512_madd52lo_epu64(acc0, gl1, wl1);
        acc1 = _mm512_madd52hi_epu64(acc1, gl1, wl1);
        acc1 = _mm512_madd52lo_epu64(acc1, gl1, wh1);
        acc2 = _mm512_madd52hi_epu64(acc2, gl1, wh1);
        acc1 = _mm512_madd52lo_epu64(acc1, gh1, wl1);
        acc2 = _mm512_madd52hi_epu64(acc2, gh1, wl1);
        acc2 = _mm512_madd52lo_epu64(acc2, gh1, wh1);

        let gl2 = _mm512_load_si512(g.lo[2].as_ptr().add(off) as *const __m512i);
        let gh2 = _mm512_load_si512(g.hi[2].as_ptr().add(off) as *const __m512i);
        acc0 = _mm512_madd52lo_epu64(acc0, gl2, wl2);
        acc1 = _mm512_madd52hi_epu64(acc1, gl2, wl2);
        acc1 = _mm512_madd52lo_epu64(acc1, gl2, wh2);
        acc2 = _mm512_madd52hi_epu64(acc2, gl2, wh2);
        acc1 = _mm512_madd52lo_epu64(acc1, gh2, wl2);
        acc2 = _mm512_madd52hi_epu64(acc2, gh2, wl2);
        acc2 = _mm512_madd52lo_epu64(acc2, gh2, wh2);

        let gl3 = _mm512_load_si512(g.lo[3].as_ptr().add(off) as *const __m512i);
        let gh3 = _mm512_load_si512(g.hi[3].as_ptr().add(off) as *const __m512i);
        acc0 = _mm512_madd52lo_epu64(acc0, gl3, wl3);
        acc1 = _mm512_madd52hi_epu64(acc1, gl3, wl3);
        acc1 = _mm512_madd52lo_epu64(acc1, gl3, wh3);
        acc2 = _mm512_madd52hi_epu64(acc2, gl3, wh3);
        acc1 = _mm512_madd52lo_epu64(acc1, gh3, wl3);
        acc2 = _mm512_madd52hi_epu64(acc2, gh3, wl3);
        acc2 = _mm512_madd52lo_epu64(acc2, gh3, wh3);

        // Fold acc2 * 2^104 ≡ acc2 * K104 (mod P) into (acc0, acc1).
        acc0 = _mm512_madd52lo_epu64(acc0, acc2, v_k104);
        acc1 = _mm512_madd52hi_epu64(acc1, acc2, v_k104);

        // Recombine into lo64 + hi * 2^64 (hi < 2^44 < 2^52).
        acc1 = _mm512_add_epi64(acc1, _mm512_srli_epi64::<52>(acc0));
        let lo64 = _mm512_or_si512(
            _mm512_and_si512(acc0, v_mask52),
            _mm512_slli_epi64::<52>(acc1),
        );
        let hi = _mm512_srli_epi64::<12>(acc1);

        // Fold hi * EPSILON = f_lo + f_hi * 2^52 (exact; f_hi < 2^25).
        let f_lo = _mm512_madd52lo_epu64(v_zero, hi, v_eps);
        let f_hi = _mm512_madd52hi_epu64(v_zero, hi, v_eps);
        let t1 = _mm512_or_si512(f_lo, _mm512_slli_epi64::<52>(f_hi));
        let s1 = _mm512_add_epi64(lo64, t1);
        let c1 = _mm512_cmplt_epu64_mask(s1, lo64);

        let c_hi0 = _mm512_srli_epi64::<12>(f_hi);
        let c_add = _mm512_mask_add_epi64(c_hi0, c1, c_hi0, v_one); // <= 2^13
        let c_fold = _mm512_sub_epi64(
            _mm512_add_epi64(_mm512_slli_epi64::<32>(c_add), _mm512_slli_epi64::<5>(c_add)),
            c_add,
        );
        let s2 = _mm512_add_epi64(s1, c_fold);
        let c2 = _mm512_cmplt_epu64_mask(s2, s1);
        let s3 = _mm512_mask_add_epi64(s2, c2, s2, v_eps);
        let ge_p = _mm512_cmpge_epu64_mask(s3, v_p);
        let res = _mm512_mask_sub_epi64(s3, ge_p, s3, v_p);
        _mm512_storeu_si512(dst_ptr.add(off) as *mut __m512i, res);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn accumulate_mle_range_ifma(
    eq_lo: &[Fq4],
    eq_hi: &[Fq4],
    lo_bits: usize,
    mask_lo: usize,
    limb_weights: &[[F; 4]; JL_LIFTS],
    active_lifts: &[bool; JL_LIFTS],
    g_split: &GSplitIfma,
    j_lo: usize,
    dst0: &mut [Rq],
    dst1: &mut [Rq],
    dst2: &mut [Rq],
) {
    let count = dst0.len();
    for off in 0..count {
        let j = j_lo + off;
        let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
        let [e0, e1, e2, e3] = ej.to_base_coeffs();
        let e1_3 = e1.mul_eta();
        let e2_3 = e2.mul_eta();
        let e3_3 = e3.mul_eta();

        let dsts: [&mut [F; D]; JL_LIFTS] =
            [&mut dst0[off].0, &mut dst1[off].0, &mut dst2[off].0];
        for l_idx in 0..JL_LIFTS {
            if !active_lifts[l_idx] {
                continue;
            }
            let [s0, s1, s2, s3] = limb_weights[l_idx];
            let w = [
                dot4_mod_p(s0, e0, s1, e1, s2, e2, s3, e3).0,
                dot4_mod_p(s0, e1_3, s1, e0, s2, e3_3, s3, e2).0,
                dot4_mod_p(s0, e3_3, s1, e2, s2, e0, s3, e1).0,
                dot4_mod_p(s0, e2_3, s1, e3_3, s2, e1_3, s3, e0).0,
            ];
            mac4_rq_ifma(dsts[l_idx], w, g_split);
        }
    }
}

/// Accumulate a fused 4-limb `MleEvalFq4` group across all 3 lifts in parallel over columns
/// `offset .. offset + len`.
///
/// For each lift `k in 0..3`, `limb_weights[k][l]` is the combined scalar weight on limb `l in 0..4`.
/// Algebraically and bit-identically equivalent to summing the 4 per-limb `MleEvalFq4` scalar
/// accumulations into each lift vector.
fn accumulate_mle_group_into_three_lifts_par(
    g: &Rq4,
    rho_in: &[Fq4],
    offset: usize,
    len: usize,
    limb_weights: &[[F; 4]; JL_LIFTS],
    lifts: &mut [Vec<Rq>; JL_LIFTS],
    threads: usize,
) {
    if len == 0 {
        return;
    }
    let active_lifts: [bool; JL_LIFTS] = std::array::from_fn(|k| {
        limb_weights[k].iter().any(|&w| w != F::ZERO)
    });
    if !active_lifts.iter().any(|&a| a) {
        return;
    }

    let ell_m = rho_in.len();
    let lo_bits = ell_m / 2;
    let mask_lo = (1usize << lo_bits) - 1;
    let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
    let eq_hi = eq_table_ext(&rho_in[lo_bits..]);

    let [l0, l1, l2] = lifts;
    let s0 = &mut l0[offset..offset + len];
    let s1 = &mut l1[offset..offset + len];
    let s2 = &mut l2[offset..offset + len];
    let workers = threads.max(1).min(len.div_ceil(32).max(1));

    #[cfg(target_arch = "x86_64")]
    if crate::simd::ifma_allowed() {
        const MASK52: u64 = (1u64 << 52) - 1;
        let mut g_split = GSplitIfma { lo: [[0u64; D]; 4], hi: [[0u64; D]; 4] };
        for c in 0..4 {
            for k in 0..D {
                let v = g.c[c].0[k].0;
                g_split.lo[c][k] = v & MASK52;
                g_split.hi[c][k] = v >> 52;
            }
        }
        if workers <= 1 || len < 64 {
            // SAFETY: AVX-512F + AVX-512IFMA support was detected above.
            unsafe {
                accumulate_mle_range_ifma(
                    &eq_lo, &eq_hi, lo_bits, mask_lo, limb_weights, &active_lifts, &g_split, 0, s0,
                    s1, s2,
                );
            }
            return;
        }
        let chunk = crate::pool::split_len(len, workers);
        let eq_lo_ref = &eq_lo;
        let eq_hi_ref = &eq_hi;
        let g_ref = &g_split;
        let active_ref = &active_lifts;
        let items: Vec<(&mut [Rq], &mut [Rq], &mut [Rq])> = s0
            .chunks_mut(chunk)
            .zip(s1.chunks_mut(chunk))
            .zip(s2.chunks_mut(chunk))
            .map(|((c0, c1), c2)| (c0, c1, c2))
            .collect();
        crate::pool::par_for_each(workers, items, |idx, (c0, c1, c2)| {
            let j_lo = idx * chunk;
            // SAFETY: AVX-512F + AVX-512IFMA support was detected above.
            unsafe {
                accumulate_mle_range_ifma(
                    eq_lo_ref, eq_hi_ref, lo_bits, mask_lo, limb_weights, active_ref, g_ref, j_lo,
                    c0, c1, c2,
                );
            }
        });
        return;
    }

    let mut g_raw = [[0u64; D]; 4];
    for c in 0..4 {
        for k in 0..D {
            g_raw[c][k] = g.c[c].0[k].0;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        if workers <= 1 || len < 64 {
            // SAFETY: AVX2 availability was detected above.
            unsafe {
                accumulate_mle_range_avx2(
                    &eq_lo, &eq_hi, lo_bits, mask_lo, limb_weights, &active_lifts, &g_raw, 0, s0,
                    s1, s2,
                );
            }
            return;
        }
        let chunk = crate::pool::split_len(len, workers);
        let eq_lo_ref = &eq_lo;
        let eq_hi_ref = &eq_hi;
        let g_ref = &g_raw;
        let active_ref = &active_lifts;
        let items: Vec<(&mut [Rq], &mut [Rq], &mut [Rq])> = s0
            .chunks_mut(chunk)
            .zip(s1.chunks_mut(chunk))
            .zip(s2.chunks_mut(chunk))
            .map(|((c0, c1), c2)| (c0, c1, c2))
            .collect();
        crate::pool::par_for_each(workers, items, |idx, (c0, c1, c2)| {
            let j_lo = idx * chunk;
            // SAFETY: AVX2 availability was detected above.
            unsafe {
                accumulate_mle_range_avx2(
                    eq_lo_ref, eq_hi_ref, lo_bits, mask_lo, limb_weights, active_ref, g_ref, j_lo,
                    c0, c1, c2,
                );
            }
        });
        return;
    }

    let process_range = |j_lo: usize, dst0: &mut [Rq], dst1: &mut [Rq], dst2: &mut [Rq]| {
        let count = dst0.len();
        let g0 = &g_raw[0];
        let g1 = &g_raw[1];
        let g2 = &g_raw[2];
        let g3 = &g_raw[3];
        for off in 0..count {
            let j = j_lo + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            let [e0, e1, e2, e3] = ej.to_base_coeffs();
            let e1_3 = e1.mul_eta();
            let e2_3 = e2.mul_eta();
            let e3_3 = e3.mul_eta();

            let dsts: [&mut [F; D]; JL_LIFTS] =
                [&mut dst0[off].0, &mut dst1[off].0, &mut dst2[off].0];
            for l_idx in 0..JL_LIFTS {
                if !active_lifts[l_idx] {
                    continue;
                }
                let [s0, s1, s2, s3] = limb_weights[l_idx];
                let w0 = dot4_mod_p(s0, e0, s1, e1, s2, e2, s3, e3).0;
                let w1 = dot4_mod_p(s0, e1_3, s1, e0, s2, e3_3, s3, e2).0;
                let w2 = dot4_mod_p(s0, e3_3, s1, e2, s2, e0, s3, e1).0;
                let w3 = dot4_mod_p(s0, e2_3, s1, e3_3, s2, e1_3, s3, e0).0;
                let dst = &mut *dsts[l_idx];
                for k in 0..D {
                    let mut lo = dst[k].0 as u128;
                    let mut hi = 0u64;
                    let (s, c) = lo.overflowing_add(crate::field::mul_wide(w0, g0[k]));
                    lo = s;
                    hi += c as u64;
                    let (s, c) = lo.overflowing_add(crate::field::mul_wide(w1, g1[k]));
                    lo = s;
                    hi += c as u64;
                    let (s, c) = lo.overflowing_add(crate::field::mul_wide(w2, g2[k]));
                    lo = s;
                    hi += c as u64;
                    let (s, c) = lo.overflowing_add(crate::field::mul_wide(w3, g3[k]));
                    lo = s;
                    hi += c as u64;
                    dst[k] = reduce_u192_small_hi(lo, hi);
                }
            }
        }
    };

    if workers <= 1 || len < 64 {
        process_range(0, s0, s1, s2);
        return;
    }

    let chunk = crate::pool::split_len(len, workers);
    let proc_ref = &process_range;
    let items: Vec<(&mut [Rq], &mut [Rq], &mut [Rq])> = s0
        .chunks_mut(chunk)
        .zip(s1.chunks_mut(chunk))
        .zip(s2.chunks_mut(chunk))
        .map(|((c0, c1), c2)| (c0, c1, c2))
        .collect();
    crate::pool::par_for_each(workers, items, |idx, (c0, c1, c2)| {
        proc_ref(idx * chunk, c0, c1, c2);
    });
}

/// Accumulate `sum_i ct_weights[k][i] * ct_rows[i]` into `lifts[k]` for all `k in 0..3`,
/// fusing `MleEvalFq4` terms sharing `(g, rho_in, offset, len)` across all 4 limbs and all 3 lifts
/// in one column-parallel pass (bit-identical to per-lift `CtRow::accumulate_scalar_into`).
pub fn accumulate_ct_rows_into_lifts_with_threads(
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    lifts: &mut [Vec<Rq>; JL_LIFTS],
    threads: usize,
) {
    if ct_rows.is_empty() {
        return;
    }
    struct MleGroup<'a> {
        g: &'a Rq4,
        rho_in: &'a [Fq4],
        offset: usize,
        len: usize,
        limb_weights: [[F; 4]; JL_LIFTS],
    }

    let mut mle_groups: Vec<MleGroup<'_>> = Vec::new();
    for (row_idx, ct_row) in ct_rows.iter().enumerate() {
        for term in &ct_row.terms {
            if let RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } = term {
                if *scale == F::ZERO || *len == 0 {
                    continue;
                }
                let grp = if let Some(pos) = mle_groups.iter().position(|grp| {
                    grp.offset == *offset
                        && grp.len == *len
                        && grp.rho_in == rho_in.as_slice()
                        && grp.g == g
                }) {
                    &mut mle_groups[pos]
                } else {
                    mle_groups.push(MleGroup {
                        g,
                        rho_in: rho_in.as_slice(),
                        offset: *offset,
                        len: *len,
                        limb_weights: [[F::ZERO; 4]; JL_LIFTS],
                    });
                    mle_groups.last_mut().unwrap()
                };
                for k in 0..JL_LIFTS {
                    let s = ct_weights[k][row_idx].mul(*scale);
                    if s != F::ZERO {
                        grp.limb_weights[k][*limb as usize] =
                            grp.limb_weights[k][*limb as usize].add(s);
                    }
                }
            } else {
                for k in 0..JL_LIFTS {
                    let w = ct_weights[k][row_idx];
                    if w != F::ZERO {
                        term.accumulate_scalar_into(w, &mut lifts[k]);
                    }
                }
            }
        }
    }

    for grp in &mle_groups {
        accumulate_mle_group_into_three_lifts_par(
            grp.g,
            grp.rho_in,
            grp.offset,
            grp.len,
            &grp.limb_weights,
            lifts,
            threads,
        );
    }
}

/// Prover lifts of the ring-negacyclic JL projection: the three lift vectors
/// ([`jl::ring_three_lifts_with_threads`]) plus `ct_rows`, in NTT form, and
/// `b_in[k] = <lifts[k], y>`.
pub(crate) fn ring_lifts_ntt_and_inner(
    seeds: &[[u8; 32]; jl::JL_MAPS],
    omegas: &[[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS],
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    y_ntt: &[RqNtt],
    threads: usize,
) -> ([Vec<RqNtt>; JL_LIFTS], [Rq; JL_LIFTS], FusedProverLiftTimings) {
    let n = y_ntt.len();
    let t0 = Instant::now();
    let mut lifts = jl::ring_three_lifts_with_threads(seeds, omegas, n, threads);
    let jl_lifts_map_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    accumulate_ct_rows_into_lifts_with_threads(ct_rows, ct_weights, &mut lifts, threads);
    let jl_lifts_ct_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let lifts_ntt: [Vec<RqNtt>; JL_LIFTS] = std::array::from_fn(|k| {
        let src = &lifts[k];
        crate::pool::par_map_range(threads.max(1), n, |lo, hi| src[lo..hi].iter().map(RqNtt::forward).collect::<Vec<_>>())
            .into_iter()
            .flatten()
            .collect()
    });
    let b_in: [Rq; JL_LIFTS] = std::array::from_fn(|k| {
        let l = &lifts_ntt[k];
        let parts = crate::pool::par_map_range(threads.max(1), n, |lo, hi| {
            let mut acc = RqNttAcc::new();
            for j in lo..hi {
                acc.mac(&l[j], &y_ntt[j]);
            }
            acc.finish_rq()
        });
        parts.into_iter().fold(Rq::zero(), |a, b| a.add(&b))
    });
    let b_in_s = t2.elapsed().as_secs_f64();
    (
        lifts_ntt,
        b_in,
        FusedProverLiftTimings { lifts_prep_s: 0.0, lifts_alloc_s: 0.0, jl_lifts_map_s, jl_lifts_ct_s, b_in_s },
    )
}

/// Per-phase wall-clock timings returned by [`build_three_lifts_ntt_and_inner_with_threads`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FusedProverLiftTimings {
    pub lifts_prep_s: f64,
    pub lifts_alloc_s: f64,
    pub jl_lifts_map_s: f64,
    pub jl_lifts_ct_s: f64,
    pub b_in_s: f64,
}

/// Fused prover pass that expands both JL projection maps into three lift vectors, accumulates
/// `ct_rows`, forward-NTTs all three lifts into `lifts_ntt`, and computes
/// `b_in[k] = <lifts[k], y>` against precomputed `y_ntt` in a single L2-tiled parallel pass
/// (eliminating two 60 MB DRAM passes and all redundant forward NTTs in downstream aggregation).
#[allow(clippy::too_many_arguments)]
pub fn build_three_lifts_ntt_and_inner_with_threads(
    seeds: &[[u8; 32]; jl::JL_MAPS],
    nonces: [u8; jl::JL_MAPS],
    omegas: &[[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS],
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    y_ntt: &[RqNtt],
    threads: usize,
) -> ([Vec<RqNtt>; JL_LIFTS], [Rq; JL_LIFTS], FusedProverLiftTimings) {
    fused_three_lifts_ntt_and_inner(
        &LiftMap::Dense { expander: Box::new(jl::ThreeLiftExpander::new(seeds, nonces, omegas)), seeds, nonces, omegas },
        ct_rows,
        ct_weights,
        y_ntt,
        threads,
        true,
    )
}

/// Map part of the three prover lift vectors, expanded column by column inside the fused pass.
pub(crate) enum LiftMap<'a> {
    /// Dense JL maps from their seeds.
    Dense {
        expander: Box<jl::ThreeLiftExpander>,
        seeds: &'a [[u8; 32]; jl::JL_MAPS],
        nonces: [u8; jl::JL_MAPS],
        omegas: &'a [[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS],
    },
    /// Block-reused projection: `lift_k[j] = gamma_{k, j / B} L_k[j mod B]`.
    Tower { block_lifts: &'a [Vec<Rq>; JL_LIFTS], gammas: &'a [Vec<F>; JL_LIFTS] },
}

impl LiftMap<'_> {
    /// Columns `col_lo .. col_lo + dst0.len()` of the three lifts.
    fn fill(&self, col_lo: usize, dst: [&mut [Rq]; JL_LIFTS], scratch: &mut jl::ThreeLiftScratch) {
        match self {
            LiftMap::Dense { expander, .. } => {
                let [d0, d1, d2] = dst;
                expander.fill_slice(col_lo, d0, d1, d2, scratch);
            }
            LiftMap::Tower { block_lifts, gammas } => {
                for (k, d) in dst.into_iter().enumerate() {
                    for (u, o) in d.iter_mut().enumerate() {
                        let j = col_lo + u;
                        *o = scale_rq(&block_lifts[k][j % jl::JL_TOWER_BLOCK], gammas[k][j / jl::JL_TOWER_BLOCK]);
                    }
                }
            }
        }
    }

    /// All `n` columns of the three lifts (map part only).
    fn materialize(&self, n: usize, threads: usize) -> [Vec<Rq>; JL_LIFTS] {
        match self {
            LiftMap::Dense { seeds, nonces, omegas, .. } => {
                jl::aggregate_two_maps_three_lifts_with_threads(seeds, *nonces, omegas, n, threads)
            }
            LiftMap::Tower { block_lifts, gammas } => jl::tower_three_lifts_with_threads(block_lifts, gammas, n, threads),
        }
    }
}

/// Prover lifts of the block-reused projection (`lift_k[j] = gamma_{k, j / B} L_k[j mod B]`
/// plus `ct_rows`) and their inner products with `y` in one fused tiled pass: the
/// coefficient-domain lifts are never stored, and their NTT forms only with `store` (otherwise
/// the returned vectors are empty and only the inner products are computed).
pub(crate) fn tower_lifts_ntt_and_inner_fused(
    block_lifts: &[Vec<Rq>; JL_LIFTS],
    gammas: &[Vec<F>; JL_LIFTS],
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    y_ntt: &[RqNtt],
    threads: usize,
    store: bool,
) -> ([Vec<RqNtt>; JL_LIFTS], [Rq; JL_LIFTS], FusedProverLiftTimings) {
    fused_three_lifts_ntt_and_inner(
        &LiftMap::Tower { block_lifts, gammas },
        ct_rows,
        ct_weights,
        y_ntt,
        threads,
        store,
    )
}

/// Exact accumulator of `sum_i w_i y_i` over field scalars `w_i` and rings `y_i` with `i16`
/// coefficients. With `w = 2^32 w_hi + w_lo` and the offset coefficient `v = y + 2^15 < 2^16`,
/// every partial product is below `2^48`, so `2^16` terms fit the 64-bit lanes between flushes;
/// the offset is removed through the running sum of the `w_i`.
#[derive(Clone)]
struct SmallRingAcc {
    lo: [u64; D],
    hi: [u64; D],
    w_sum: F,
    pending: u32,
    acc: [F; D],
}

impl SmallRingAcc {
    fn new() -> Self {
        Self { lo: [0; D], hi: [0; D], w_sum: F::ZERO, pending: 0, acc: [F::ZERO; D] }
    }

    #[inline(always)]
    fn add(&mut self, w: F, y: &[i16; D]) {
        let (w_lo, w_hi) = (w.0 & 0xFFFF_FFFF, w.0 >> 32);
        for ((lo, hi), &c) in self.lo.iter_mut().zip(self.hi.iter_mut()).zip(y.iter()) {
            let v = ((c as u16) ^ 0x8000) as u64;
            *lo += w_lo * v;
            *hi += w_hi * v;
        }
        self.w_sum = self.w_sum.add(w);
        self.pending += 1;
        if self.pending == 1 << 16 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        let two32 = F(1 << 32);
        let off = self.w_sum.mul(F(1 << 15));
        for c in 0..D {
            let v = F::from_u64(self.hi[c]).mul(two32).add(F::from_u64(self.lo[c])).sub(off);
            self.acc[c] = self.acc[c].add(v);
        }
        self.lo = [0; D];
        self.hi = [0; D];
        self.w_sum = F::ZERO;
        self.pending = 0;
    }

    fn finish(&mut self) -> Rq {
        self.flush();
        Rq(self.acc)
    }
}

/// `sum_i s_i v_i` for field scalars `s_i` and rings `v_i`.
fn lin_comb4(s: [F; 4], v: [&Rq; 4]) -> Rq {
    let mut out = [F::ZERO; D];
    for (c, o) in out.iter_mut().enumerate() {
        *o = s[0].mul(v[0].0[c]).add(s[1].mul(v[1].0[c])).add(s[2].mul(v[2].0[c])).add(s[3].mul(v[3].0[c]));
    }
    Rq(out)
}

/// The inner products `b_in[k] = <lift_k, y>` of [`tower_lifts_ntt_and_inner_fused`] without
/// forming the lifts or transforming any witness column. By linearity, the block-reused part
/// `lift_k[j] = gamma_{k, j / B} L_k[j mod B]` contributes `sum_{i < B} L_k[i] Y_k[i]` with
/// `Y_k[i] = sum_b gamma_{k, b} y[b B + i]`; a multilinear constant-term group (`g_c` rings,
/// weights `w_{k, c}(j)` linear in the base coefficients `e_d(j)` of `eq(rho_in, j)`) contributes
/// `sum_c g_c W_{k, c}`, where `W_{k, c}` is the same linear form of
/// `E_d = sum_j e_d(j) y[offset + j]`; gadget terms touch single columns. Every sum is exact modulo `q`, so the result equals
/// the column-by-column inner product. `None` when a constant-term row holds a term other than
/// multilinear and gadget terms.
pub(crate) fn tower_lifts_inner_from_coeffs(
    block_lifts: &[Vec<Rq>; JL_LIFTS],
    gammas: &[Vec<F>; JL_LIFTS],
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    y: &[[i16; D]],
    threads: usize,
) -> Option<([Rq; JL_LIFTS], FusedProverLiftTimings)> {
    let n = y.len();
    if n == 0 {
        return Some(([Rq::zero(); JL_LIFTS], FusedProverLiftTimings::default()));
    }
    let t_prep = Instant::now();
    let terms = collect_ct_lift_terms(ct_rows, ct_weights)?;
    let bw = jl::JL_TOWER_BLOCK;
    let width = n.min(bw);
    let n_blocks = n.div_ceil(bw);
    assert!(
        block_lifts.iter().all(|l| l.len() >= width) && gammas.iter().all(|g| g.len() >= n_blocks),
        "tower lift tables do not cover the witness"
    );

    struct Group<'a> {
        lo: usize,
        hi: usize,
        lo_bits: usize,
        mask_lo: usize,
        eq_lo: Vec<Fq4>,
        eq_hi: Vec<Fq4>,
        limb_weights: [[F; 4]; JL_LIFTS],
        g: &'a Rq4,
    }
    let groups: Vec<Group<'_>> = terms
        .mle
        .iter()
        .filter(|grp| grp.offset < n && grp.len > 0)
        .filter(|grp| grp.limb_weights.iter().flatten().any(|&w| w != F::ZERO))
        .map(|grp| {
            let lo_bits = grp.rho_in.len() / 2;
            Group {
                lo: grp.offset,
                hi: (grp.offset + grp.len).min(n),
                lo_bits,
                mask_lo: (1usize << lo_bits) - 1,
                eq_lo: eq_table_ext(&grp.rho_in[..lo_bits]),
                eq_hi: eq_table_ext(&grp.rho_in[lo_bits..]),
                limb_weights: grp.limb_weights,
                g: grp.g,
            }
        })
        .collect();
    let lifts_prep_s = t_prep.elapsed().as_secs_f64();

    // One pass over `y`: workers own ranges of block positions `i`, visit every block for a tile
    // of positions at a time (the tile's accumulators stay in cache) and transform only the
    // `3 B` collapsed rings.
    const TILE: usize = 32;
    let t_pass = Instant::now();
    let parts = crate::pool::par_map_range(threads.max(1), width.div_ceil(TILE), |t0, t1| {
        let mut es: Vec<[SmallRingAcc; 4]> =
            groups.iter().map(|_| std::array::from_fn(|_| SmallRingAcc::new())).collect();
        let mut ys = vec![SmallRingAcc::new(); TILE * JL_LIFTS];
        let mut accs: [RqNttAcc; JL_LIFTS] = std::array::from_fn(|_| RqNttAcc::new());
        for t in t0..t1 {
            let i0 = t * TILE;
            let i1 = (i0 + TILE).min(width);
            for b in 0..n_blocks {
                let g_b = [gammas[0][b], gammas[1][b], gammas[2][b]];
                let base = b * bw;
                for i in i0..i1 {
                    let col = base + i;
                    if col >= n {
                        break;
                    }
                    let yc = &y[col];
                    let slot = &mut ys[(i - i0) * JL_LIFTS..(i - i0 + 1) * JL_LIFTS];
                    for (acc, &g) in slot.iter_mut().zip(&g_b) {
                        acc.add(g, yc);
                    }
                    for (grp, e) in groups.iter().zip(es.iter_mut()) {
                        if col < grp.lo || col >= grp.hi {
                            continue;
                        }
                        let j = col - grp.lo;
                        let ej = grp.eq_hi[j >> grp.lo_bits].mul(grp.eq_lo[j & grp.mask_lo]);
                        for (acc, ed) in e.iter_mut().zip(ej.to_base_coeffs()) {
                            acc.add(ed, yc);
                        }
                    }
                }
            }
            for i in i0..i1 {
                for (k, acc) in accs.iter_mut().enumerate() {
                    let yk = ys[(i - i0) * JL_LIFTS + k].finish();
                    acc.mac(&RqNtt::forward(&block_lifts[k][i]), &RqNtt::forward(&yk));
                }
            }
            ys.iter_mut().for_each(|a| *a = SmallRingAcc::new());
        }
        let e_out: Vec<[Rq; 4]> = es.iter_mut().map(|e| std::array::from_fn(|d| e[d].finish())).collect();
        (std::array::from_fn::<RqNtt, JL_LIFTS, _>(|k| accs[k].finish_ntt()), e_out)
    });
    let jl_lifts_map_s = t_pass.elapsed().as_secs_f64();

    let t_bin = Instant::now();
    let mut sums = [[F::ZERO; D]; JL_LIFTS];
    let mut e_tot: Vec<[Rq; 4]> = vec![[Rq::zero(); 4]; groups.len()];
    for (p, e_part) in &parts {
        for k in 0..JL_LIFTS {
            for c in 0..D {
                sums[k][c] = sums[k][c].add(p[k].0[c]);
            }
        }
        for (tot, part) in e_tot.iter_mut().zip(e_part) {
            for d in 0..4 {
                tot[d] = tot[d].add(&part[d]);
            }
        }
    }
    let mut accs: [RqNttAcc; JL_LIFTS] = std::array::from_fn(|_| RqNttAcc::new());
    for (grp, e) in groups.iter().zip(&e_tot) {
        let eta = |r: &Rq| Rq(std::array::from_fn(|c| r.0[c].mul_eta()));
        let (h1, h2, h3) = (eta(&e[1]), eta(&e[2]), eta(&e[3]));
        let g_ntt: [RqNtt; 4] = std::array::from_fn(|c| RqNtt::forward(&grp.g.c[c]));
        for (k, acc) in accs.iter_mut().enumerate() {
            let s = grp.limb_weights[k];
            if s.iter().all(|&w| w == F::ZERO) {
                continue;
            }
            let w = [
                lin_comb4(s, [&e[0], &e[1], &e[2], &e[3]]),
                lin_comb4(s, [&h1, &e[0], &h3, &e[2]]),
                lin_comb4(s, [&h3, &e[2], &e[0], &e[1]]),
                lin_comb4(s, [&h2, &h3, &h1, &e[0]]),
            ];
            for (gc, wc) in g_ntt.iter().zip(&w) {
                acc.mac(gc, &RqNtt::forward(wc));
            }
        }
    }
    for (col, vals) in terms.sparse_rings.iter().filter(|e| e.0 < n) {
        let yn = RqNtt::forward_i16(&y[*col]);
        for (acc, v) in accs.iter_mut().zip(vals) {
            acc.mac(&RqNtt::forward(v), &yn);
        }
    }
    let mut scalar_accs: [SmallRingAcc; JL_LIFTS] = std::array::from_fn(|_| SmallRingAcc::new());
    for (col, vals) in terms.sparse_scalars.iter().filter(|e| e.0 < n) {
        for (acc, &v) in scalar_accs.iter_mut().zip(vals) {
            acc.add(v, &y[*col]);
        }
    }
    let b_in: [Rq; JL_LIFTS] = std::array::from_fn(|k| {
        let rest = accs[k].finish_ntt();
        let mut tot = sums[k];
        for (t, r) in tot.iter_mut().zip(rest.0) {
            *t = t.add(r);
        }
        RqNtt(tot).inverse().add(&scalar_accs[k].finish())
    });
    let b_in_s = t_bin.elapsed().as_secs_f64();
    Some((
        b_in,
        FusedProverLiftTimings { lifts_prep_s, lifts_alloc_s: 0.0, jl_lifts_map_s, jl_lifts_ct_s: 0.0, b_in_s },
    ))
}

/// Multilinear constant-term group of the prover lifts: the rows sharing `(g, rho_in, offset,
/// len)`, with their weights per lift and limb.
struct CtMleGroup<'a> {
    g: &'a Rq4,
    rho_in: &'a [Fq4],
    offset: usize,
    len: usize,
    limb_weights: [[F; 4]; JL_LIFTS],
}

/// Constant-term rows weighted into the three prover lifts: multilinear groups, and the gadget
/// terms as column-sorted sparse full-ring and constant-coefficient entries.
struct CtLiftTerms<'a> {
    mle: Vec<CtMleGroup<'a>>,
    sparse_rings: Vec<(usize, [Rq; JL_LIFTS])>,
    sparse_scalars: Vec<(usize, [F; JL_LIFTS])>,
}

/// Collect the lift terms of `ct_rows` weighted by `ct_weights`; `None` when a row holds a term
/// other than multilinear and gadget terms.
fn collect_ct_lift_terms<'a>(ct_rows: &'a [CtRow], ct_weights: &[&[F]; JL_LIFTS]) -> Option<CtLiftTerms<'a>> {
    let mut mle_keys: Vec<CtMleGroup<'a>> = Vec::new();
    let mut sparse_ring_cols: Vec<(usize, [Rq; JL_LIFTS])> = Vec::new();
    let mut raw_scalar_gadgets = Vec::new();
    let mut has_exotic = false;

    for (row_idx, ct_row) in ct_rows.iter().enumerate() {
        for term in &ct_row.terms {
            match term {
                RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                    if *scale == F::ZERO || *len == 0 {
                        continue;
                    }
                    let grp = if let Some(pos) = mle_keys.iter().position(|grp| {
                        grp.offset == *offset
                            && grp.len == *len
                            && grp.rho_in == rho_in.as_slice()
                            && grp.g == g
                    }) {
                        &mut mle_keys[pos]
                    } else {
                        mle_keys.push(CtMleGroup {
                            g,
                            rho_in: rho_in.as_slice(),
                            offset: *offset,
                            len: *len,
                            limb_weights: [[F::ZERO; 4]; JL_LIFTS],
                        });
                        mle_keys.last_mut().unwrap()
                    };
                    for k in 0..JL_LIFTS {
                        let s = ct_weights[k][row_idx].mul(*scale);
                        if s != F::ZERO {
                            grp.limb_weights[k][*limb as usize] =
                                grp.limb_weights[k][*limb as usize].add(s);
                        }
                    }
                }
                RowTerm::GadgetWeighted { log_base, digits, entries } => {
                    let base_f = F::from_u64(1u64 << *log_base);
                    for &(chunk_off, ref weight) in entries {
                        let mut s = [
                            ct_weights[0][row_idx],
                            ct_weights[1][row_idx],
                            ct_weights[2][row_idx],
                        ];
                        for d in 0..*digits {
                            let mut vals = [Rq::zero(); JL_LIFTS];
                            let mut any = false;
                            for k in 0..JL_LIFTS {
                                if s[k] != F::ZERO {
                                    vals[k] = scale_rq(weight, s[k]);
                                    any = true;
                                }
                            }
                            if any {
                                sparse_ring_cols.push((chunk_off + d, vals));
                            }
                            if d + 1 < *digits {
                                for sk in &mut s {
                                    *sk = sk.mul(base_f);
                                }
                            }
                        }
                    }
                }
                RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
                    // Store compact `(chunk_off, log_base, digits, [F; 3])` entries (40 B)
                    // instead of expanding `digits` full `[Rq; 3]` entries (1,544 B each)
                    // across every row before merging.
                    for &(chunk_off, scalar) in entries {
                        if scalar == F::ZERO {
                            continue;
                        }
                        let s = [
                            ct_weights[0][row_idx].mul(scalar),
                            ct_weights[1][row_idx].mul(scalar),
                            ct_weights[2][row_idx].mul(scalar),
                        ];
                        if s[0] != F::ZERO || s[1] != F::ZERO || s[2] != F::ZERO {
                            raw_scalar_gadgets.push((chunk_off, *log_base, *digits, s));
                        }
                    }
                }
                _ => {
                    has_exotic = true;
                    break;
                }
            }
        }
        if has_exotic {
            break;
        }
    }
    if has_exotic {
        return None;
    }

    // Sort and merge sparse full-ring gadget entries by column index.
    sparse_ring_cols.sort_unstable_by_key(|&(col, _)| col);
    let mut merged_sparse_rings: Vec<(usize, [Rq; JL_LIFTS])> =
        Vec::with_capacity(sparse_ring_cols.len());
    for (col, vals) in sparse_ring_cols {
        if let Some(last) = merged_sparse_rings.last_mut() {
            if last.0 == col {
                for k in 0..JL_LIFTS {
                    last.1[k] = last.1[k].add(&vals[k]);
                }
                continue;
            }
        }
        merged_sparse_rings.push((col, vals));
    }

    // Collapse duplicate scalar gadgets before expanding digits, then sort and merge by column.
    let merged_sparse_scalars: Vec<(usize, [F; JL_LIFTS])> = if raw_scalar_gadgets.is_empty() {
        Vec::new()
    } else {
        raw_scalar_gadgets.sort_unstable_by_key(|&(off, lb, dg, _)| (off, lb, dg));
        let mut merged_raw: Vec<(usize, _, usize, [F; JL_LIFTS])> =
            Vec::with_capacity(raw_scalar_gadgets.len());
        let mut expanded_cap = 0usize;
        for (off, lb, dg, s) in raw_scalar_gadgets {
            if let Some(last) = merged_raw.last_mut() {
                if last.0 == off && last.1 == lb && last.2 == dg {
                    for k in 0..JL_LIFTS {
                        last.3[k] = last.3[k].add(s[k]);
                    }
                    continue;
                }
            }
            expanded_cap += dg;
            merged_raw.push((off, lb, dg, s));
        }
        let mut sparse_scalar_cols: Vec<(usize, [F; JL_LIFTS])> = Vec::with_capacity(expanded_cap);
        for (chunk_off, log_base, digits, mut s) in merged_raw {
            if s[0] == F::ZERO && s[1] == F::ZERO && s[2] == F::ZERO {
                continue;
            }
            let base_f = F::from_u64(1u64 << log_base);
            for d in 0..digits {
                sparse_scalar_cols.push((chunk_off + d, s));
                if d + 1 < digits {
                    for sk in &mut s {
                        *sk = sk.mul(base_f);
                    }
                }
            }
        }
        sparse_scalar_cols.sort_unstable_by_key(|&(col, _)| col);
        let mut merged: Vec<(usize, [F; JL_LIFTS])> = Vec::with_capacity(sparse_scalar_cols.len());
        for (col, vals) in sparse_scalar_cols {
            if let Some(last) = merged.last_mut() {
                if last.0 == col {
                    for k in 0..JL_LIFTS {
                        last.1[k] = last.1[k].add(vals[k]);
                    }
                    continue;
                }
            }
            merged.push((col, vals));
        }
        merged
    };
    Some(CtLiftTerms { mle: mle_keys, sparse_rings: merged_sparse_rings, sparse_scalars: merged_sparse_scalars })
}

fn fused_three_lifts_ntt_and_inner(
    source: &LiftMap<'_>,
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    y_ntt: &[RqNtt],
    threads: usize,
    store: bool,
) -> ([Vec<RqNtt>; JL_LIFTS], [Rq; JL_LIFTS], FusedProverLiftTimings) {
    let n = y_ntt.len();
    if n == 0 {
        return (
            [Vec::new(), Vec::new(), Vec::new()],
            [Rq::zero(); JL_LIFTS],
            FusedProverLiftTimings::default(),
        );
    }

    let t_prep = Instant::now();

    // Partition ct_rows into grouped MleEvalFq4 terms and sparse gadget column contributions.
    // Any exotic non-MLE, non-gadget term falls back cleanly to the general two-pass path.
    struct MlePrep {
        offset: usize,
        len: usize,
        lo_bits: usize,
        mask_lo: usize,
        eq_lo: Vec<Fq4>,
        eq_hi: Vec<Fq4>,
        limb_weights: [[F; 4]; JL_LIFTS],
        active_lifts: [bool; JL_LIFTS],
        g_raw: [[u64; D]; 4],
        #[cfg(target_arch = "x86_64")]
        g_ifma: Option<GSplitIfma>,
    }

    let Some(CtLiftTerms {
        mle: mle_keys,
        sparse_rings: merged_sparse_rings,
        sparse_scalars: merged_sparse_scalars,
    }) = collect_ct_lift_terms(ct_rows, ct_weights)
    else {
        let lifts_prep_s = t_prep.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut lifts_phi = source.materialize(n, threads);
        let jl_lifts_map_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        accumulate_ct_rows_into_lifts_with_threads(ct_rows, ct_weights, &mut lifts_phi, threads);
        let jl_lifts_ct_s = t1.elapsed().as_secs_f64();
        let t_alloc = Instant::now();
        let (mut out0, mut out1, mut out2) = (
            crate::pool::alloc_uninit_vec::<RqNtt>(n),
            crate::pool::alloc_uninit_vec::<RqNtt>(n),
            crate::pool::alloc_uninit_vec::<RqNtt>(n),
        );
        let lifts_alloc_s = t_alloc.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let mut a0 = RqNttAcc::new();
        let mut a1 = RqNttAcc::new();
        let mut a2 = RqNttAcc::new();
        for col in 0..n {
            let n0 = RqNtt::forward(&lifts_phi[0][col]);
            let n1 = RqNtt::forward(&lifts_phi[1][col]);
            let n2 = RqNtt::forward(&lifts_phi[2][col]);
            a0.mac(&n0, &y_ntt[col]);
            a1.mac(&n1, &y_ntt[col]);
            a2.mac(&n2, &y_ntt[col]);
            out0[col].write(n0);
            out1[col].write(n1);
            out2[col].write(n2);
        }
        // SAFETY: Every `col` in `0..n` was unconditionally written above.
        let [out0, out1, out2] = unsafe {
            [
                crate::pool::assume_init_vec(out0),
                crate::pool::assume_init_vec(out1),
                crate::pool::assume_init_vec(out2),
            ]
        };
        let b_in = [a0.finish_rq(), a1.finish_rq(), a2.finish_rq()];
        let b_in_s = t2.elapsed().as_secs_f64();
        return (
            [out0, out1, out2],
            b_in,
            FusedProverLiftTimings {
                lifts_prep_s,
                lifts_alloc_s,
                jl_lifts_map_s,
                jl_lifts_ct_s,
                b_in_s,
            },
        );
    };

    let mle_preps: Vec<MlePrep> = mle_keys
        .into_iter()
        .filter_map(|grp| {
            let active_lifts: [bool; JL_LIFTS] =
                std::array::from_fn(|k| grp.limb_weights[k].iter().any(|&w| w != F::ZERO));
            if !active_lifts.iter().any(|&a| a) {
                return None;
            }
            let lo_bits = grp.rho_in.len() / 2;
            let mask_lo = (1usize << lo_bits) - 1;
            let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
            let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
            let mut g_raw = [[0u64; D]; 4];
            for c in 0..4 {
                for k in 0..D {
                    g_raw[c][k] = grp.g.c[c].0[k].0;
                }
            }
            #[cfg(target_arch = "x86_64")]
            let g_ifma = if crate::simd::ifma_allowed() {
                Some(GSplitIfma::from_rq_arr(&grp.g.c))
            } else {
                None
            };
            Some(MlePrep {
                offset: grp.offset,
                len: grp.len,
                lo_bits,
                mask_lo,
                eq_lo,
                eq_hi,
                limb_weights: grp.limb_weights,
                active_lifts,
                g_raw,
                #[cfg(target_arch = "x86_64")]
                g_ifma,
            })
        })
        .collect();

    let lifts_prep_s = t_prep.elapsed().as_secs_f64();
    let t_alloc = Instant::now();
    // Without `store` only the inner products are kept; the lifts go through a per-tile buffer.
    let n_out = if store { n } else { 0 };
    let (mut out0, mut out1, mut out2) = (
        crate::pool::alloc_uninit_vec::<RqNtt>(n_out),
        crate::pool::alloc_uninit_vec::<RqNtt>(n_out),
        crate::pool::alloc_uninit_vec::<RqNtt>(n_out),
    );
    let lifts_alloc_s = t_alloc.elapsed().as_secs_f64();

    const PROVER_FUSED_BLOCK: usize = 32;
    let map_ns = AtomicU64::new(0);
    let ct_ns = AtomicU64::new(0);
    let bin_ns = AtomicU64::new(0);
    let t_wall = Instant::now();

    let run_chunk = |col_lo: usize,
                     y_sl: &[RqNtt],
                     o0: &mut [core::mem::MaybeUninit<RqNtt>],
                     o1: &mut [core::mem::MaybeUninit<RqNtt>],
                     o2: &mut [core::mem::MaybeUninit<RqNtt>]|
     -> [RqNtt; JL_LIFTS] {
        let len = y_sl.len();
        let keep = !o0.is_empty();
        let mut tile = [[core::mem::MaybeUninit::new(RqNtt::zero()); PROVER_FUSED_BLOCK]; JL_LIFTS];
        let mut scratch = jl::ThreeLiftScratch::new_boxed();
        let mut jl_buf = [[Rq::zero(); PROVER_FUSED_BLOCK]; JL_LIFTS];
        let mut a0 = RqNttAcc::new();
        let mut a1 = RqNttAcc::new();
        let mut a2 = RqNttAcc::new();
        let mut sp_ring_idx = merged_sparse_rings.partition_point(|&(c, _)| c < col_lo);
        let mut sp_scal_idx = merged_sparse_scalars.partition_point(|&(c, _)| c < col_lo);
        let mut loc_map_ns = 0u64;
        let mut loc_ct_ns = 0u64;
        let mut loc_bin_ns = 0u64;

        let mut off = 0usize;
        while off < len {
            let blen = (len - off).min(PROVER_FUSED_BLOCK);
            let col_base = col_lo + off;
            let col_end = col_base + blen;

            let t0 = Instant::now();
            {
                let [j0, j1, j2] = &mut jl_buf;
                source.fill(col_base, [&mut j0[..blen], &mut j1[..blen], &mut j2[..blen]], &mut scratch);
            }
            let t1 = Instant::now();

            for grp in &mle_preps {
                let s = col_base.max(grp.offset);
                let e = col_end.min(grp.offset + grp.len);
                if s >= e {
                    continue;
                }
                let b_lo = s - col_base;
                let b_hi = e - col_base;
                let j_lo = s - grp.offset;
                let [j0, j1, j2] = &mut jl_buf;
                #[cfg(target_arch = "x86_64")]
                if crate::simd::ifma_allowed() {
                    if let Some(ref g_split) = grp.g_ifma {
                        // SAFETY: `crate::simd::ifma_allowed()` verified AVX-512F + AVX-512IFMA support.
                        unsafe {
                            accumulate_mle_range_ifma(
                                &grp.eq_lo,
                                &grp.eq_hi,
                                grp.lo_bits,
                                grp.mask_lo,
                                &grp.limb_weights,
                                &grp.active_lifts,
                                g_split,
                                j_lo,
                                &mut j0[b_lo..b_hi],
                                &mut j1[b_lo..b_hi],
                                &mut j2[b_lo..b_hi],
                            );
                        }
                        continue;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_allowed() {
                    // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
                    unsafe {
                        accumulate_mle_range_avx2(
                            &grp.eq_lo,
                            &grp.eq_hi,
                            grp.lo_bits,
                            grp.mask_lo,
                            &grp.limb_weights,
                            &grp.active_lifts,
                            &grp.g_raw,
                            j_lo,
                            &mut j0[b_lo..b_hi],
                            &mut j1[b_lo..b_hi],
                            &mut j2[b_lo..b_hi],
                        );
                    }
                    continue;
                }
                let fast_mac4 = l0_kernels::has_fast_mac4_rq();
                let g0 = &grp.g_raw[0];
                let g1 = &grp.g_raw[1];
                let g2 = &grp.g_raw[2];
                let g3 = &grp.g_raw[3];
                for u in 0..(b_hi - b_lo) {
                    let j = j_lo + u;
                    let ej = grp.eq_hi[j >> grp.lo_bits].mul(grp.eq_lo[j & grp.mask_lo]);
                    let [e0, e1, e2, e3] = ej.to_base_coeffs();
                    let e1_3 = e1.mul_eta();
                    let e2_3 = e2.mul_eta();
                    let e3_3 = e3.mul_eta();
                    let dsts = [&mut j0[b_lo + u].0, &mut j1[b_lo + u].0, &mut j2[b_lo + u].0];
                    for l_idx in 0..JL_LIFTS {
                        if !grp.active_lifts[l_idx] {
                            continue;
                        }
                        let [s0, s1, s2, s3] = grp.limb_weights[l_idx];
                        let w0 = dot4_mod_p(s0, e0, s1, e1, s2, e2, s3, e3).0;
                        let w1 = dot4_mod_p(s0, e1_3, s1, e0, s2, e3_3, s3, e2).0;
                        let w2 = dot4_mod_p(s0, e3_3, s1, e2, s2, e0, s3, e1).0;
                        let w3 = dot4_mod_p(s0, e2_3, s1, e3_3, s2, e1_3, s3, e0).0;
                        let dst = &mut *dsts[l_idx];
                        if fast_mac4 {
                            l0_kernels::mac4_rq_into(dst, [w0, w1, w2, w3], &grp.g_raw);
                        } else {
                            for k in 0..D {
                                let mut lo = dst[k].0 as u128;
                                let mut hi = 0u64;
                                let (sv, c) = lo.overflowing_add(crate::field::mul_wide(w0, g0[k]));
                                lo = sv;
                                hi += c as u64;
                                let (sv, c) = lo.overflowing_add(crate::field::mul_wide(w1, g1[k]));
                                lo = sv;
                                hi += c as u64;
                                let (sv, c) = lo.overflowing_add(crate::field::mul_wide(w2, g2[k]));
                                lo = sv;
                                hi += c as u64;
                                let (sv, c) = lo.overflowing_add(crate::field::mul_wide(w3, g3[k]));
                                lo = sv;
                                hi += c as u64;
                                dst[k] = reduce_u192_small_hi(lo, hi);
                            }
                        }
                    }
                }
            }
            while sp_ring_idx < merged_sparse_rings.len()
                && merged_sparse_rings[sp_ring_idx].0 < col_end
            {
                let b_idx = merged_sparse_rings[sp_ring_idx].0 - col_base;
                for k in 0..JL_LIFTS {
                    jl_buf[k][b_idx] = jl_buf[k][b_idx].add(&merged_sparse_rings[sp_ring_idx].1[k]);
                }
                sp_ring_idx += 1;
            }
            while sp_scal_idx < merged_sparse_scalars.len()
                && merged_sparse_scalars[sp_scal_idx].0 < col_end
            {
                let b_idx = merged_sparse_scalars[sp_scal_idx].0 - col_base;
                let vals = merged_sparse_scalars[sp_scal_idx].1;
                for k in 0..JL_LIFTS {
                    jl_buf[k][b_idx].0[0] = jl_buf[k][b_idx].0[0].add(vals[k]);
                }
                sp_scal_idx += 1;
            }
            let t2 = Instant::now();

            let [t0b, t1b, t2b] = &mut tile;
            let (d0, d1, d2) = if keep {
                (&mut o0[off..off + blen], &mut o1[off..off + blen], &mut o2[off..off + blen])
            } else {
                (&mut t0b[..blen], &mut t1b[..blen], &mut t2b[..blen])
            };
            for u in 0..blen {
                d0[u].write(RqNtt::forward(&jl_buf[0][u]));
                d1[u].write(RqNtt::forward(&jl_buf[1][u]));
                d2[u].write(RqNtt::forward(&jl_buf[2][u]));
            }
            // SAFETY: All `blen` elements of `d0`, `d1`, `d2` were just initialized above.
            let (o0_blk, o1_blk, o2_blk) = unsafe {
                (
                    core::slice::from_raw_parts(d0.as_ptr() as *const RqNtt, blen),
                    core::slice::from_raw_parts(d1.as_ptr() as *const RqNtt, blen),
                    core::slice::from_raw_parts(d2.as_ptr() as *const RqNtt, blen),
                )
            };
            let y_blk = &y_sl[off..off + blen];
            a0.mac_slice(o0_blk, y_blk);
            a1.mac_slice(o1_blk, y_blk);
            a2.mac_slice(o2_blk, y_blk);
            let t3 = Instant::now();

            loc_map_ns += t1.duration_since(t0).as_nanos() as u64;
            loc_ct_ns += t2.duration_since(t1).as_nanos() as u64;
            loc_bin_ns += t3.duration_since(t2).as_nanos() as u64;
            off += blen;
        }

        map_ns.fetch_add(loc_map_ns, Ordering::Relaxed);
        ct_ns.fetch_add(loc_ct_ns, Ordering::Relaxed);
        bin_ns.fetch_add(loc_bin_ns, Ordering::Relaxed);
        [a0.finish_ntt(), a1.finish_ntt(), a2.finish_ntt()]
    };

    let workers = threads.max(1).min(n);
    let b_in = if workers <= 1 || n < 128 {
        let p = run_chunk(0, y_ntt, &mut out0, &mut out1, &mut out2);
        [p[0].inverse(), p[1].inverse(), p[2].inverse()]
    } else {
        let chunk = crate::pool::split_len(n, workers);
        let run_ref = &run_chunk;
        type Item<'b> = (
            &'b [RqNtt],
            &'b mut [core::mem::MaybeUninit<RqNtt>],
            &'b mut [core::mem::MaybeUninit<RqNtt>],
            &'b mut [core::mem::MaybeUninit<RqNtt>],
        );
        let items: Vec<Item<'_>> = if store {
            y_ntt
                .chunks(chunk)
                .zip(out0.chunks_mut(chunk))
                .zip(out1.chunks_mut(chunk))
                .zip(out2.chunks_mut(chunk))
                .map(|(((y_sl, s0), s1), s2)| (y_sl, s0, s1, s2))
                .collect()
        } else {
            y_ntt.chunks(chunk).map(|y_sl| (y_sl, Default::default(), Default::default(), Default::default())).collect()
        };
        let partials: Vec<[RqNtt; JL_LIFTS]> =
            crate::pool::par_map_items(workers, items, |idx, (y_sl, s0, s1, s2)| {
                run_ref(idx * chunk, y_sl, s0, s1, s2)
            });
        let mut sums = [[F::ZERO; D]; JL_LIFTS];
        for p in &partials {
            for k in 0..JL_LIFTS {
                for c in 0..D {
                    sums[k][c] = sums[k][c].add(p[k].0[c]);
                }
            }
        }
        [
            RqNtt(sums[0]).inverse(),
            RqNtt(sums[1]).inverse(),
            RqNtt(sums[2]).inverse(),
        ]
    };

    // SAFETY: Every column `0..n` in `out0`, `out1`, `out2` was unconditionally written by `run_chunk`.
    let [out0, out1, out2] = unsafe {
        [
            crate::pool::assume_init_vec(out0),
            crate::pool::assume_init_vec(out1),
            crate::pool::assume_init_vec(out2),
        ]
    };

    let wall_s = t_wall.elapsed().as_secs_f64();
    let m_ns = map_ns.load(Ordering::Relaxed) as f64;
    let c_ns = ct_ns.load(Ordering::Relaxed) as f64;
    let b_ns = bin_ns.load(Ordering::Relaxed) as f64;
    let tot_ns = (m_ns + c_ns + b_ns).max(1.0);
    let timings = FusedProverLiftTimings {
        lifts_prep_s,
        lifts_alloc_s,
        jl_lifts_map_s: wall_s * (m_ns / tot_ns),
        jl_lifts_ct_s: wall_s * (c_ns / tot_ns),
        b_in_s: wall_s * (b_ns / tot_ns),
    };
    ([out0, out1, out2], b_in, timings)
}

/// Split-buffer variant of [`accumulate_ct_rows_into_lifts_with_threads`] where logical witness
/// indices `0..split_at` map to `lifts_lo` and `split_at..split_at + aux_len` map to `lifts_hi`.
///
/// Used by the Level-7 amortized terminal to accumulate `SC_norm^(6)` `MleEvalFq4` terms directly
/// into `lifts_y6` and gadget mask terms directly into `lifts_aux` without temporary buffers.
pub fn accumulate_ct_rows_split_into_lifts_with_threads(
    ct_rows: &[CtRow],
    ct_weights: &[&[F]; JL_LIFTS],
    lifts_lo: &mut [Vec<Rq>; JL_LIFTS],
    lifts_hi: &mut [Vec<Rq>; JL_LIFTS],
    split_at: usize,
    threads: usize,
) {
    if ct_rows.is_empty() {
        return;
    }
    struct MleGroup<'a> {
        g: &'a Rq4,
        rho_in: &'a [Fq4],
        offset: usize,
        len: usize,
        limb_weights: [[F; 4]; JL_LIFTS],
    }

    let mut mle_lo_groups: Vec<MleGroup<'_>> = Vec::new();
    let mut fallback_indices: Vec<(usize, &RowTerm)> = Vec::new();

    for (row_idx, ct_row) in ct_rows.iter().enumerate() {
        for term in &ct_row.terms {
            match term {
                RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale }
                    if offset.checked_add(*len).is_some_and(|end| end <= split_at) =>
                {
                    if *scale == F::ZERO || *len == 0 {
                        continue;
                    }
                    let grp = if let Some(pos) = mle_lo_groups.iter().position(|grp| {
                        grp.offset == *offset
                            && grp.len == *len
                            && grp.rho_in == rho_in.as_slice()
                            && grp.g == g
                    }) {
                        &mut mle_lo_groups[pos]
                    } else {
                        mle_lo_groups.push(MleGroup {
                            g,
                            rho_in: rho_in.as_slice(),
                            offset: *offset,
                            len: *len,
                            limb_weights: [[F::ZERO; 4]; JL_LIFTS],
                        });
                        mle_lo_groups.last_mut().unwrap()
                    };
                    for k in 0..JL_LIFTS {
                        let s = ct_weights[k][row_idx].mul(*scale);
                        if s != F::ZERO {
                            grp.limb_weights[k][*limb as usize] =
                                grp.limb_weights[k][*limb as usize].add(s);
                        }
                    }
                }
                RowTerm::GadgetWeighted { log_base, digits, entries }
                    if entries.iter().all(|&(off, _)| off >= split_at) =>
                {
                    let base_f = F::from_u64(1u64 << *log_base);
                    for k in 0..JL_LIFTS {
                        let w = ct_weights[k][row_idx];
                        if w == F::ZERO {
                            continue;
                        }
                        for &(chunk_off, ref weight) in entries {
                            let local_off = chunk_off - split_at;
                            let mut s = w;
                            for d in 0..*digits {
                                for c in 0..D {
                                    lifts_hi[k][local_off + d].0[c] =
                                        lifts_hi[k][local_off + d].0[c].add(s.mul(weight.0[c]));
                                }
                                if d + 1 < *digits {
                                    s = s.mul(base_f);
                                }
                            }
                        }
                    }
                }
                RowTerm::GadgetScalarWeighted { log_base, digits, entries }
                    if entries.iter().all(|&(off, _)| off >= split_at) =>
                {
                    let base_f = F::from_u64(1u64 << *log_base);
                    for k in 0..JL_LIFTS {
                        let w = ct_weights[k][row_idx];
                        if w == F::ZERO {
                            continue;
                        }
                        for &(chunk_off, scalar) in entries {
                            let local_off = chunk_off - split_at;
                            let mut s = w.mul(scalar);
                            if s == F::ZERO {
                                continue;
                            }
                            for d in 0..*digits {
                                lifts_hi[k][local_off + d].0[0] =
                                    lifts_hi[k][local_off + d].0[0].add(s);
                                if d + 1 < *digits {
                                    s = s.mul(base_f);
                                }
                            }
                        }
                    }
                }
                other => {
                    fallback_indices.push((row_idx, other));
                }
            }
        }
    }

    for grp in &mle_lo_groups {
        accumulate_mle_group_into_three_lifts_par(
            grp.g,
            grp.rho_in,
            grp.offset,
            grp.len,
            &grp.limb_weights,
            lifts_lo,
            threads,
        );
    }

    if !fallback_indices.is_empty() {
        let hi_len = lifts_hi[0].len();
        for k in 0..JL_LIFTS {
            let mut tmp = vec![Rq::zero(); split_at + hi_len];
            for &(row_idx, term) in &fallback_indices {
                let w = ct_weights[k][row_idx];
                if w != F::ZERO {
                    term.accumulate_scalar_into(w, &mut tmp);
                }
            }
            for col in 0..split_at {
                if tmp[col] != Rq::zero() {
                    lifts_lo[k][col] = lifts_lo[k][col].add(&tmp[col]);
                }
            }
            for col in 0..hi_len {
                if tmp[split_at + col] != Rq::zero() {
                    lifts_hi[k][col] = lifts_hi[k][col].add(&tmp[split_at + col]);
                }
            }
        }
    }
}

/// Pre-expanded column-major NTT cache for a streaming PRG matrix `(seed, rows x total_cols)`.
///
/// Stores the prefix `col in 0..cached_cols` in column-major order (`data[col * rows + row]`)
/// so column-wise relation aggregation streams contiguous memory without AES-CTR expansion or
/// forward NTT calls.
#[derive(Clone)]
pub struct CachedNttMatrix {
    pub seed: u64,
    pub domain: MatrixDomain,
    pub rows: usize,
    pub total_cols: usize,
    pub cached_cols: usize,
    pub data: Vec<RqNtt>,
}

impl CachedNttMatrix {
    /// Look up the precomputed `RqNtt` entry at `(row_idx, col)` if cached.
    #[inline(always)]
    pub fn get(&self, row_idx: usize, col: usize) -> Option<&RqNtt> {
        if col < self.cached_cols && row_idx < self.rows {
            Some(&self.data[col * self.rows + row_idx])
        } else {
            None
        }
    }

    /// Heap bytes occupied by the cached `RqNtt` entries.
    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<RqNtt>()
    }
}

/// Pre-expanded row-major NTT cache for the terminal inner commitment matrix `A_term`.
///
/// Stores `col in 0..cached_cols` per row (`data[row * cached_cols + col]`) so row-wise
/// `A_term * z_term` verification streams contiguous slices.
#[derive(Clone)]
pub struct CachedRowMajorMatrix {
    pub seed: u64,
    pub domain: MatrixDomain,
    pub rows: usize,
    pub total_cols: usize,
    pub cached_cols: usize,
    pub data: Vec<RqNtt>,
}

impl CachedRowMajorMatrix {
    /// Contiguous cached prefix `0..cached_cols` for `row_idx`.
    #[inline(always)]
    pub fn row_slice(&self, row_idx: usize) -> &[RqNtt] {
        let base = row_idx * self.cached_cols;
        &self.data[base..base + self.cached_cols]
    }

    /// Heap bytes occupied by the cached `RqNtt` entries.
    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<RqNtt>()
    }
}

/// Pre-expanded column-major NTT cache for a 256-bit-seeded streaming PRG matrix
/// `(seed, rows x total_cols)`.
///
/// Stores the prefix `col in 0..cached_cols` in column-major order (`data[col * rows + row]`)
/// so column-wise relation aggregation streams contiguous memory without AES-CTR expansion or
/// forward NTT calls.
#[derive(Clone)]
pub struct CachedNttMatrix256 {
    pub seed: [u8; 32],
    pub domain: MatrixDomain,
    pub rows: usize,
    pub total_cols: usize,
    pub cached_cols: usize,
    pub data: Vec<RqNtt>,
}

impl CachedNttMatrix256 {
    /// Look up the precomputed `RqNtt` entry at `(row_idx, col)` if cached.
    #[inline(always)]
    pub fn get(&self, row_idx: usize, col: usize) -> Option<&RqNtt> {
        if col < self.cached_cols && row_idx < self.rows {
            Some(&self.data[col * self.rows + row_idx])
        } else {
            None
        }
    }

    /// Heap bytes occupied by the cached `RqNtt` entries.
    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<RqNtt>()
    }
}

/// Pre-expanded row-major NTT cache for a 256-bit-seeded terminal commitment matrix
/// (`A_term`, `E_term`, `D_term`, or `E_{D,term}`).
///
/// Stores `col in 0..cached_cols` per row (`data[row * cached_cols + col]`) so row-wise
/// terminal verification streams contiguous slices.
#[derive(Clone)]
pub struct CachedRowMajorMatrix256 {
    pub seed: [u8; 32],
    pub domain: MatrixDomain,
    pub rows: usize,
    pub total_cols: usize,
    pub cached_cols: usize,
    pub data: Vec<RqNtt>,
}

impl CachedRowMajorMatrix256 {
    /// Contiguous cached prefix `0..cached_cols` for `row_idx`.
    #[inline(always)]
    pub fn row_slice(&self, row_idx: usize) -> &[RqNtt] {
        let base = row_idx * self.cached_cols;
        &self.data[base..base + self.cached_cols]
    }

    /// Heap bytes occupied by the cached `RqNtt` entries.
    #[inline]
    pub fn data_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<RqNtt>()
    }
}

/// Reusable cache of pre-expanded `Aes128Key` round keys and precomputed `RqNtt` matrix entries
/// (for both 64-bit and 256-bit PRG matrix seeds) accelerating verification without changing any
/// algebraic output.
#[derive(Clone, Default)]
pub struct PrgMatrixCache {
    pub keys: Vec<((u64, MatrixDomain), Aes128Key)>,
    pub keys_256: Vec<(([u8; 32], MatrixDomain), Aes128Key)>,
    pub col_major: Vec<CachedNttMatrix>,
    pub col_major_256: Vec<CachedNttMatrix256>,
    pub term_a: Option<CachedRowMajorMatrix>,
    pub row_major_256: Vec<CachedRowMajorMatrix256>,
    pub total_entries: usize,
    pub cached_entries: usize,
}

impl PrgMatrixCache {
    /// Look up a pre-expanded `Aes128Key` by 64-bit PRG matrix seed and sampling domain.
    #[inline]
    pub fn get_key(&self, seed: u64, domain: MatrixDomain) -> Option<Aes128Key> {
        self.keys
            .iter()
            .find(|&&((s, d), _)| s == seed && d == domain)
            .map(|&(_, k)| k)
    }

    /// Look up a pre-expanded `Aes128Key` by 256-bit PRG matrix seed and sampling domain.
    #[inline]
    pub fn get_key_256(&self, seed: &[u8; 32], domain: MatrixDomain) -> Option<Aes128Key> {
        self.keys_256
            .iter()
            .find(|((s, d), _)| s == seed && *d == domain)
            .map(|&(_, k)| k)
    }

    /// Intern and return the expanded `Aes128Key` for a 64-bit PRG matrix seed and domain.
    pub fn intern_key(&mut self, seed: u64, domain: MatrixDomain) -> Aes128Key {
        if let Some(k) = self.get_key(seed, domain) {
            return k;
        }
        let k = domain.key_from_seed(seed);
        self.keys.push(((seed, domain), k));
        k
    }

    /// Intern and return the expanded `Aes128Key` for a 256-bit PRG matrix seed and domain.
    pub fn intern_key_256(&mut self, seed: &[u8; 32], domain: MatrixDomain) -> Aes128Key {
        if let Some(k) = self.get_key_256(seed, domain) {
            return k;
        }
        let k = domain.key_from_seed_256(seed);
        self.keys_256.push(((*seed, domain), k));
        k
    }

    /// Look up a column-major cached NTT matrix by 64-bit PRG seed and sampling domain.
    #[inline]
    pub fn get_col_major(&self, seed: u64, domain: MatrixDomain) -> Option<&CachedNttMatrix> {
        self.col_major
            .iter()
            .find(|m| m.seed == seed && m.domain == domain)
    }

    /// Look up a column-major cached NTT matrix by 256-bit PRG seed and sampling domain.
    #[inline]
    pub fn get_col_major_256(
        &self,
        seed: &[u8; 32],
        domain: MatrixDomain,
    ) -> Option<&CachedNttMatrix256> {
        self.col_major_256
            .iter()
            .find(|m| &m.seed == seed && m.domain == domain)
    }

    /// Look up the row-major cached non-ZK terminal matrix if its seed and domain match.
    #[inline]
    pub fn get_term_a(&self, seed: u64, domain: MatrixDomain) -> Option<&CachedRowMajorMatrix> {
        self.term_a
            .as_ref()
            .filter(|m| m.seed == seed && m.domain == domain)
    }

    /// Look up a row-major cached NTT matrix by 256-bit PRG seed and sampling domain.
    #[inline]
    pub fn get_row_major_256(
        &self,
        seed: &[u8; 32],
        domain: MatrixDomain,
    ) -> Option<&CachedRowMajorMatrix256> {
        self.row_major_256
            .iter()
            .find(|m| &m.seed == seed && m.domain == domain)
    }

    /// Total heap bytes owned by this cache (keys, metadata vectors, and cached NTT entries).
    pub fn heap_bytes(&self) -> usize {
        let keys_b = self.keys.len() * std::mem::size_of::<((u64, MatrixDomain), Aes128Key)>();
        let keys256_b =
            self.keys_256.len() * std::mem::size_of::<(([u8; 32], MatrixDomain), Aes128Key)>();
        let col_meta_b = self.col_major.len() * std::mem::size_of::<CachedNttMatrix>();
        let col256_meta_b = self.col_major_256.len() * std::mem::size_of::<CachedNttMatrix256>();
        let row256_meta_b =
            self.row_major_256.len() * std::mem::size_of::<CachedRowMajorMatrix256>();
        keys_b + keys256_b + col_meta_b + col256_meta_b + row256_meta_b + self.matrix_data_bytes()
    }

    /// Total bytes occupied solely by cached `RqNtt` matrix entries.
    pub fn matrix_data_bytes(&self) -> usize {
        let col_data_b: usize = self.col_major.iter().map(CachedNttMatrix::data_bytes).sum();
        let col256_data_b: usize = self
            .col_major_256
            .iter()
            .map(CachedNttMatrix256::data_bytes)
            .sum();
        let term_data_b = self.term_a.as_ref().map_or(0, CachedRowMajorMatrix::data_bytes);
        let row256_data_b: usize = self
            .row_major_256
            .iter()
            .map(CachedRowMajorMatrix256::data_bytes)
            .sum();
        col_data_b + col256_data_b + term_data_b + row256_data_b
    }
}

/// Seed of a public PRG matrix referenced by relation rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrgSeed {
    Seed64(u64),
    Seed256([u8; 32]),
}

/// Shape `rows x cols` of a public PRG matrix as read by the rows of one relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrgMatrixSpec {
    pub seed: PrgSeed,
    pub domain: MatrixDomain,
    pub rows: usize,
    pub cols: usize,
}

thread_local! {
    static SPEC_RECORDER: std::cell::RefCell<Option<Vec<PrgMatrixSpec>>> =
        const { std::cell::RefCell::new(None) };
}

/// Start recording, on this thread, the public matrices of every relation the zero-knowledge
/// fold verifier aggregates (see [`take_recorded_matrix_specs`]).
pub fn start_recording_matrix_specs() {
    SPEC_RECORDER.with(|r| *r.borrow_mut() = Some(Vec::new()));
}

/// Matrices recorded since [`start_recording_matrix_specs`] (merged by seed, first-seen order);
/// stops recording.
pub fn take_recorded_matrix_specs() -> Vec<PrgMatrixSpec> {
    SPEC_RECORDER.with(|r| r.borrow_mut().take().unwrap_or_default())
}

/// Record the matrices of `rel` if this thread is recording.
pub(crate) fn record_matrix_specs(rel: &LinearRelation) {
    SPEC_RECORDER.with(|r| {
        if let Some(out) = r.borrow_mut().as_mut() {
            for spec in rel.prg_matrix_specs() {
                merge_spec(out, spec);
            }
        }
    });
}

fn merge_spec(out: &mut Vec<PrgMatrixSpec>, spec: PrgMatrixSpec) {
    match out
        .iter_mut()
        .find(|s| s.seed == spec.seed && s.domain == spec.domain)
    {
        Some(s) => {
            s.rows = s.rows.max(spec.rows);
            s.cols = s.cols.max(spec.cols);
        }
        None => out.push(spec),
    }
}

impl LinearRelation {
    /// Public PRG matrices read by the rows of this relation (rows up to the largest row index,
    /// columns up to the longest row segment), merged by `(seed, domain)`.
    pub fn prg_matrix_specs(&self) -> Vec<PrgMatrixSpec> {
        let mut out = Vec::new();
        for row in &self.rows {
            for term in &row.terms {
                let spec = match term {
                    RowTerm::PrgMatrixRow { seed, domain, row_idx, len, .. }
                    | RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, len, .. } => PrgMatrixSpec {
                        seed: PrgSeed::Seed64(*seed),
                        domain: *domain,
                        rows: row_idx + 1,
                        cols: *len,
                    },
                    RowTerm::PrgMatrixRow256 { seed, domain, row_idx, len, .. }
                    | RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, len, .. } => {
                        PrgMatrixSpec {
                            seed: PrgSeed::Seed256(*seed),
                            domain: *domain,
                            rows: row_idx + 1,
                            cols: *len,
                        }
                    }
                    _ => continue,
                };
                merge_spec(&mut out, spec);
            }
        }
        out
    }
}

impl LinearRelation {
    /// Public PRG matrix entries the verifier expands for this relation (one per entry of every
    /// PRG row term; a split term reads its entries once) and the number of witness ring
    /// elements.
    pub fn prg_entry_count(&self) -> (u64, u64) {
        let mut entries = 0u64;
        for row in &self.rows {
            for term in &row.terms {
                match term {
                    RowTerm::PrgMatrixRow { len, .. }
                    | RowTerm::PrgMatrixRowSplit { len, .. }
                    | RowTerm::PrgMatrixRow256 { len, .. }
                    | RowTerm::PrgMatrixRowSplit256 { len, .. } => entries += *len as u64,
                    _ => {}
                }
            }
        }
        (entries, self.num_vars as u64)
    }
}

impl PrgMatrixCache {
    /// Whether a column-major cache for `(seed, domain)` is present.
    pub fn has_matrix(&self, seed: &PrgSeed, domain: MatrixDomain) -> bool {
        match seed {
            PrgSeed::Seed64(s) => self.get_col_major(*s, domain).is_some(),
            PrgSeed::Seed256(s) => self.get_col_major_256(s, domain).is_some(),
        }
    }

    /// Expand the column prefix of `spec` that fits in `max_bytes` into a column-major `RqNtt`
    /// cache (entries equal the streamed ones) and return the bytes used; a matrix already
    /// present or a budget below one column adds nothing.
    pub fn add_matrix(&mut self, spec: &PrgMatrixSpec, max_bytes: usize, threads: usize) -> usize {
        let col_bytes = spec.rows * std::mem::size_of::<RqNtt>();
        if self.has_matrix(&spec.seed, spec.domain) || col_bytes == 0 {
            return 0;
        }
        let cols = spec.cols.min(max_bytes / col_bytes);
        if cols == 0 {
            return 0;
        }
        self.total_entries += spec.rows * spec.cols;
        self.cached_entries += spec.rows * cols;
        match spec.seed {
            PrgSeed::Seed64(seed) => {
                let key = self.intern_key(seed, spec.domain);
                let data = expand_col_major_ntt_par(&key, spec.domain, spec.rows, cols, threads);
                self.col_major.push(CachedNttMatrix {
                    seed,
                    domain: spec.domain,
                    rows: spec.rows,
                    total_cols: spec.cols,
                    cached_cols: cols,
                    data,
                });
            }
            PrgSeed::Seed256(seed) => {
                let key = self.intern_key_256(&seed, spec.domain);
                let data = expand_col_major_ntt_par(&key, spec.domain, spec.rows, cols, threads);
                self.col_major_256.push(CachedNttMatrix256 {
                    seed,
                    domain: spec.domain,
                    rows: spec.rows,
                    total_cols: spec.cols,
                    cached_cols: cols,
                    data,
                });
            }
        }
        cols * col_bytes
    }
}

/// Expand `rows x cached_cols` PRG matrix entries in column-major NTT order (`data[col * rows + row]`)
/// using up to `threads` workers.
pub fn expand_col_major_ntt_par(
    key: &Aes128Key,
    domain: MatrixDomain,
    rows: usize,
    cached_cols: usize,
    threads: usize,
) -> Vec<RqNtt> {
    let total = rows * cached_cols;
    if total == 0 {
        return Vec::new();
    }
    let mut data = vec![RqNtt::zero(); total];
    let workers = threads.max(1).min(cached_cols);
    if workers <= 1 || total < 128 {
        match domain {
            MatrixDomain::Ntt => {
                for col in 0..cached_cols {
                    let base = col * rows;
                    for row in 0..rows {
                        data[base + row] = key.expand_rq_ntt(row, col);
                    }
                }
            }
            MatrixDomain::Coeff => {
                for col in 0..cached_cols {
                    let base = col * rows;
                    for row in 0..rows {
                        data[base + row] = RqNtt::forward(&key.expand_ring_elt(row, col));
                    }
                }
            }
        }
        return data;
    }
    let cols_per = crate::pool::split_len(cached_cols, workers);
    crate::pool::par_chunks_mut(workers, &mut data, cols_per * rows, |idx, dst| {
        let col_lo = idx * cols_per;
        let local_cols = dst.len() / rows;
        match domain {
            MatrixDomain::Ntt => {
                for off_col in 0..local_cols {
                    let col = col_lo + off_col;
                    let base = off_col * rows;
                    for row in 0..rows {
                        dst[base + row] = key.expand_rq_ntt(row, col);
                    }
                }
            }
            MatrixDomain::Coeff => {
                for off_col in 0..local_cols {
                    let col = col_lo + off_col;
                    let base = off_col * rows;
                    for row in 0..rows {
                        dst[base + row] = RqNtt::forward(&key.expand_ring_elt(row, col));
                    }
                }
            }
        }
    });
    data
}

/// Expand `rows x cached_cols` PRG matrix entries in row-major NTT order (`data[row * cached_cols + col]`)
/// using up to `threads` workers.
pub fn expand_row_major_ntt_par(
    key: &Aes128Key,
    domain: MatrixDomain,
    rows: usize,
    cached_cols: usize,
    threads: usize,
) -> Vec<RqNtt> {
    let total = rows * cached_cols;
    if total == 0 {
        return Vec::new();
    }
    let mut data = vec![RqNtt::zero(); total];
    let workers = threads.max(1).min(total);
    if workers <= 1 || total < 128 {
        match domain {
            MatrixDomain::Ntt => {
                for row in 0..rows {
                    let base = row * cached_cols;
                    for col in 0..cached_cols {
                        data[base + col] = key.expand_rq_ntt(row, col);
                    }
                }
            }
            MatrixDomain::Coeff => {
                for row in 0..rows {
                    let base = row * cached_cols;
                    for col in 0..cached_cols {
                        data[base + col] = RqNtt::forward(&key.expand_ring_elt(row, col));
                    }
                }
            }
        }
        return data;
    }
    let chunk = crate::pool::split_len(total, workers);
    crate::pool::par_chunks_mut(workers, &mut data, chunk, |idx, dst| {
        let flat_lo = idx * chunk;
        match domain {
            MatrixDomain::Ntt => {
                for (off, slot) in dst.iter_mut().enumerate() {
                    let flat = flat_lo + off;
                    let row = flat / cached_cols;
                    let col = flat % cached_cols;
                    *slot = key.expand_rq_ntt(row, col);
                }
            }
            MatrixDomain::Coeff => {
                for (off, slot) in dst.iter_mut().enumerate() {
                    let flat = flat_lo + off;
                    let row = flat / cached_cols;
                    let col = flat % cached_cols;
                    *slot = RqNtt::forward(&key.expand_ring_elt(row, col));
                }
            }
        }
    });
    data
}

/// Sum PRG matrix entries `sum_{col=col_start..col_end} M[row, col]` for each `row in 0..rows`.
///
/// For `MatrixDomain::Ntt`, accumulates directly in the evaluation domain and applies a single
/// inverse NTT per row at the end (using linearity of the NTT).
fn prg_row_sums_range_par(
    key: &Aes128Key,
    domain: MatrixDomain,
    rows: usize,
    col_start: usize,
    col_end: usize,
    threads: usize,
) -> Vec<Rq> {
    if rows == 0 || col_start >= col_end {
        return vec![Rq::zero(); rows];
    }
    let len = col_end - col_start;
    let workers = threads.max(1);
    if workers <= 1 || len < 256 {
        let mut out = Vec::with_capacity(rows);
        for a in 0..rows {
            let mut sum = [F::ZERO; D];
            match domain {
                MatrixDomain::Ntt => {
                    for col in col_start..col_end {
                        let elt = key.expand_rq_ntt(a, col);
                        for k in 0..D {
                            sum[k] = sum[k].add(elt.0[k]);
                        }
                    }
                    out.push(RqNtt(sum).inverse());
                }
                MatrixDomain::Coeff => {
                    for col in col_start..col_end {
                        let elt = key.expand_ring_elt(a, col);
                        for k in 0..D {
                            sum[k] = sum[k].add(elt.0[k]);
                        }
                    }
                    out.push(Rq(sum));
                }
            }
        }
        return out;
    }

    let col_tiles = workers.div_ceil(rows).min(len);
    let total_tasks = rows * col_tiles;
    let tile_len = len.div_ceil(col_tiles);
    let partials: Vec<[F; D]> = crate::pool::par_map(workers, total_tasks, |task| {
        let a = task / col_tiles;
        let t = task % col_tiles;
        let lo = col_start + t * tile_len;
        let hi = (lo + tile_len).min(col_end);
        let mut sum = [F::ZERO; D];
        match domain {
            MatrixDomain::Ntt => {
                for col in lo..hi {
                    let elt = key.expand_rq_ntt(a, col);
                    for k in 0..D {
                        sum[k] = sum[k].add(elt.0[k]);
                    }
                }
            }
            MatrixDomain::Coeff => {
                for col in lo..hi {
                    let elt = key.expand_ring_elt(a, col);
                    for k in 0..D {
                        sum[k] = sum[k].add(elt.0[k]);
                    }
                }
            }
        }
        sum
    });

    let mut out = vec![Rq::zero(); rows];
    for a in 0..rows {
        let mut acc = [F::ZERO; D];
        for t in 0..col_tiles {
            let p = &partials[a * col_tiles + t];
            for k in 0..D {
                acc[k] = acc[k].add(p[k]);
            }
        }
        out[a] = match domain {
            MatrixDomain::Ntt => RqNtt(acc).inverse(),
            MatrixDomain::Coeff => Rq(acc),
        };
    }
    out
}

/// Fused pass computing BOTH column-major `RqNtt` entries for `col in 0..cached_cols` AND
/// full row sums `sum_{col=0..total_cols} M[row, col]` without expanding any entry twice.
pub fn expand_col_major_ntt_and_row_sums_par(
    key: &Aes128Key,
    domain: MatrixDomain,
    rows: usize,
    total_cols: usize,
    cached_cols: usize,
    threads: usize,
) -> (Vec<RqNtt>, Vec<Rq>) {
    let cached_cols = cached_cols.min(total_cols);
    if rows == 0 {
        return (Vec::new(), Vec::new());
    }
    if cached_cols == 0 {
        let sums = prg_row_sums_range_par(key, domain, rows, 0, total_cols, threads);
        return (Vec::new(), sums);
    }

    let total_cached = rows * cached_cols;
    let mut data = vec![RqNtt::zero(); total_cached];
    let workers = threads.max(1).min(cached_cols);
    let mut row_sums = if workers <= 1 || total_cached < 128 {
        let mut sums = vec![[F::ZERO; D]; rows];
        match domain {
            MatrixDomain::Ntt => {
                for col in 0..cached_cols {
                    let base = col * rows;
                    for row in 0..rows {
                        let elt = key.expand_rq_ntt(row, col);
                        for k in 0..D {
                            sums[row][k] = sums[row][k].add(elt.0[k]);
                        }
                        data[base + row] = elt;
                    }
                }
                sums.into_iter().map(|s| RqNtt(s).inverse()).collect::<Vec<_>>()
            }
            MatrixDomain::Coeff => {
                for col in 0..cached_cols {
                    let base = col * rows;
                    for row in 0..rows {
                        let elt = key.expand_ring_elt(row, col);
                        for k in 0..D {
                            sums[row][k] = sums[row][k].add(elt.0[k]);
                        }
                        data[base + row] = RqNtt::forward(&elt);
                    }
                }
                sums.into_iter().map(Rq).collect::<Vec<_>>()
            }
        }
    } else {
        let cols_per = crate::pool::split_len(cached_cols, workers);
        let items: Vec<&mut [RqNtt]> = data.chunks_mut(cols_per * rows).collect();
        let partials: Vec<Vec<[F; D]>> = crate::pool::par_map_items(workers, items, |idx, dst| {
            let col_lo = idx * cols_per;
            let local_cols = dst.len() / rows;
            let mut sums = vec![[F::ZERO; D]; rows];
            match domain {
                MatrixDomain::Ntt => {
                    for off_col in 0..local_cols {
                        let col = col_lo + off_col;
                        let base = off_col * rows;
                        for row in 0..rows {
                            let elt = key.expand_rq_ntt(row, col);
                            for k in 0..D {
                                sums[row][k] = sums[row][k].add(elt.0[k]);
                            }
                            dst[base + row] = elt;
                        }
                    }
                }
                MatrixDomain::Coeff => {
                    for off_col in 0..local_cols {
                        let col = col_lo + off_col;
                        let base = off_col * rows;
                        for row in 0..rows {
                            let elt = key.expand_ring_elt(row, col);
                            for k in 0..D {
                                sums[row][k] = sums[row][k].add(elt.0[k]);
                            }
                            dst[base + row] = RqNtt::forward(&elt);
                        }
                    }
                }
            }
            sums
        });
        let mut sums = vec![[F::ZERO; D]; rows];
        for p in &partials {
            for row in 0..rows {
                for k in 0..D {
                    sums[row][k] = sums[row][k].add(p[row][k]);
                }
            }
        }
        match domain {
            MatrixDomain::Ntt => sums.into_iter().map(|s| RqNtt(s).inverse()).collect::<Vec<_>>(),
            MatrixDomain::Coeff => sums.into_iter().map(Rq).collect::<Vec<_>>(),
        }
    };

    if cached_cols < total_cols {
        let tail_sums = prg_row_sums_range_par(key, domain, rows, cached_cols, total_cols, threads);
        for row in 0..rows {
            row_sums[row] = row_sums[row].add(&tail_sums[row]);
        }
    }
    (data, row_sums)
}

/// Linear-and-norm witness relation over `R_q^{num_vars}`:
/// `||y||_2 <= beta_l2`, `<row_k, y> == rhs_k` for all `rows`, and
/// `ct(<ct_row_j, y>) == ct_rhs_j` for all `ct_rows`.
#[derive(Clone, PartialEq, Eq)]
pub struct LinearRelation {
    pub num_vars: usize,
    pub beta_l2: u64,
    pub rows: Vec<LinearRow>,
    pub ct_rows: Vec<CtRow>,
}

fn absorb_rq_digest(xof: &mut Shake256, r: &Rq) {
    for c in &r.0 {
        xof.absorb(&c.0.to_le_bytes());
    }
}

fn absorb_fq4_digest(xof: &mut Shake256, x: Fq4) {
    for c in x.to_base_coeffs() {
        xof.absorb(&c.0.to_le_bytes());
    }
}

fn absorb_row_term_digest(xof: &mut Shake256, term: &RowTerm) {
    match term {
        RowTerm::DenseScaled { offset, scale, coeffs } => {
            xof.absorb(&[0u8]);
            xof.absorb(&(*offset as u64).to_le_bytes());
            xof.absorb(&scale.0.to_le_bytes());
            xof.absorb(&(coeffs.len() as u64).to_le_bytes());
            for c in coeffs {
                absorb_rq_digest(xof, c);
            }
        }
        RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
            xof.absorb(&[1u8]);
            xof.absorb(&(*offset0 as u64).to_le_bytes());
            xof.absorb(&(*offset1 as u64).to_le_bytes());
            xof.absorb(&scale1.0.to_le_bytes());
            xof.absorb(&(coeffs.len() as u64).to_le_bytes());
            for c in coeffs {
                absorb_rq_digest(xof, c);
            }
        }
        RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
            let tag = match domain {
                MatrixDomain::Coeff => 2u8,
                MatrixDomain::Ntt => 11u8,
            };
            xof.absorb(&[tag]);
            xof.absorb(&seed.to_le_bytes());
            xof.absorb(&(*row_idx as u64).to_le_bytes());
            xof.absorb(&(*offset as u64).to_le_bytes());
            xof.absorb(&(*len as u64).to_le_bytes());
            xof.absorb(&scale.0.to_le_bytes());
        }
        RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
            let tag = match domain {
                MatrixDomain::Coeff => 3u8,
                MatrixDomain::Ntt => 12u8,
            };
            xof.absorb(&[tag]);
            xof.absorb(&seed.to_le_bytes());
            xof.absorb(&(*row_idx as u64).to_le_bytes());
            xof.absorb(&(*offset0 as u64).to_le_bytes());
            xof.absorb(&(*offset1 as u64).to_le_bytes());
            xof.absorb(&(*len as u64).to_le_bytes());
            xof.absorb(&scale1.0.to_le_bytes());
        }
        RowTerm::GadgetWeighted { log_base, digits, entries } => {
            xof.absorb(&[4u8]);
            xof.absorb(&log_base.to_le_bytes());
            xof.absorb(&(*digits as u64).to_le_bytes());
            xof.absorb(&(entries.len() as u64).to_le_bytes());
            for (off, w) in entries {
                xof.absorb(&(*off as u64).to_le_bytes());
                absorb_rq_digest(xof, w);
            }
        }
        RowTerm::GadgetScalarWeighted { log_base, digits, entries } => {
            xof.absorb(&[5u8]);
            xof.absorb(&log_base.to_le_bytes());
            xof.absorb(&(*digits as u64).to_le_bytes());
            xof.absorb(&(entries.len() as u64).to_le_bytes());
            for &(off, s) in entries {
                xof.absorb(&(off as u64).to_le_bytes());
                xof.absorb(&s.0.to_le_bytes());
            }
        }
        RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
            xof.absorb(&[6u8]);
            for c in &g.c {
                absorb_rq_digest(xof, c);
            }
            xof.absorb(&(rho_in.len() as u64).to_le_bytes());
            for &r in rho_in {
                absorb_fq4_digest(xof, r);
            }
            xof.absorb(&[*limb]);
            xof.absorb(&(*offset as u64).to_le_bytes());
            xof.absorb(&scale.0.to_le_bytes());
        }
        RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
            xof.absorb(&[7u8]);
            for c in &g.c {
                absorb_rq_digest(xof, c);
            }
            xof.absorb(&(rho_in.len() as u64).to_le_bytes());
            for &r in rho_in {
                absorb_fq4_digest(xof, r);
            }
            xof.absorb(&[*limb]);
            xof.absorb(&(*offset0 as u64).to_le_bytes());
            xof.absorb(&(*offset1 as u64).to_le_bytes());
            xof.absorb(&scale1.0.to_le_bytes());
        }
        RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
            let tag = match domain {
                MatrixDomain::Coeff => 8u8,
                MatrixDomain::Ntt => 13u8,
            };
            xof.absorb(&[tag]);
            xof.absorb(seed);
            xof.absorb(&(*row_idx as u64).to_le_bytes());
            xof.absorb(&(*offset as u64).to_le_bytes());
            xof.absorb(&(*len as u64).to_le_bytes());
            xof.absorb(&scale.0.to_le_bytes());
        }
        RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
            let tag = match domain {
                MatrixDomain::Coeff => 9u8,
                MatrixDomain::Ntt => 14u8,
            };
            xof.absorb(&[tag]);
            xof.absorb(seed);
            xof.absorb(&(*row_idx as u64).to_le_bytes());
            xof.absorb(&(*offset0 as u64).to_le_bytes());
            xof.absorb(&(*offset1 as u64).to_le_bytes());
            xof.absorb(&(*len as u64).to_le_bytes());
            xof.absorb(&scale1.0.to_le_bytes());
        }
        RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
            xof.absorb(&[10u8]);
            for c in &g.c {
                absorb_rq_digest(xof, c);
            }
            xof.absorb(&(rho_in.len() as u64).to_le_bytes());
            for &r in rho_in {
                absorb_fq4_digest(xof, r);
            }
            xof.absorb(&[*limb]);
            xof.absorb(&(*offset as u64).to_le_bytes());
            xof.absorb(&(*len as u64).to_le_bytes());
            xof.absorb(&scale.0.to_le_bytes());
        }
    }
}

impl LinearRelation {
    /// Canonical 32-byte SHAKE256 digest binding the complete incoming relation: witness dimension,
    /// Euclidean norm bound, every full-ring row (all structured term parameters, coefficients, and
    /// RHS), and every constant-term row (all structured terms and RHS).
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut xof = Shake256::new();
        xof.absorb(b"zkdrk-linear-relation-digest-v2");
        xof.absorb(&(self.num_vars as u64).to_le_bytes());
        xof.absorb(&self.beta_l2.to_le_bytes());

        xof.absorb(&(self.rows.len() as u64).to_le_bytes());
        for row in &self.rows {
            xof.absorb(&(row.terms.len() as u64).to_le_bytes());
            for term in &row.terms {
                absorb_row_term_digest(&mut xof, term);
            }
            absorb_rq_digest(&mut xof, &row.rhs);
        }

        xof.absorb(&(self.ct_rows.len() as u64).to_le_bytes());
        for ct_row in &self.ct_rows {
            xof.absorb(&(ct_row.terms.len() as u64).to_le_bytes());
            for term in &ct_row.terms {
                absorb_row_term_digest(&mut xof, term);
            }
            xof.absorb(&ct_row.rhs.0.to_le_bytes());
        }

        let mut out = [0u8; 32];
        xof.squeeze(&mut out);
        out
    }

    /// Check all linear equations (both ring rows and constant-term rows) ignoring the norm bound.
    pub fn check_linear_only(&self, y: &[[i16; D]]) -> bool {
        if y.len() != self.num_vars {
            return false;
        }
        for row in &self.rows {
            if !row.terms.iter().all(|t| t.in_bounds(self.num_vars)) {
                return false;
            }
            if row.eval(y) != row.rhs {
                return false;
            }
        }
        for ct_row in &self.ct_rows {
            if !ct_row.terms.iter().all(|t| t.in_bounds(self.num_vars)) {
                return false;
            }
            if ct_row.eval_ct(y) != ct_row.rhs {
                return false;
            }
        }
        true
    }

    /// Check that `y` has length `num_vars`, satisfies `||y||_2 <= beta_l2`, and satisfies every
    /// ring row and constant-term row of `self`.
    pub fn check_witness(&self, y: &[[i16; D]]) -> bool {
        if y.len() != self.num_vars {
            return false;
        }
        let max_sq = (self.beta_l2 as u128)
            .checked_mul(self.beta_l2 as u128)
            .expect("beta_l2^2 overflowed u128");
        if jl::witness_l2_sq(y) > max_sq {
            return false;
        }
        self.check_linear_only(y)
    }

    /// Check all linear equations (both ring rows and constant-term rows) on a signed `i32`
    /// witness ignoring the norm bound.
    pub fn check_linear_only_i32(&self, y: &[[i32; D]]) -> bool {
        if y.len() != self.num_vars {
            return false;
        }
        for row in &self.rows {
            if !row.terms.iter().all(|t| t.in_bounds(self.num_vars)) {
                return false;
            }
            if row.eval_i32(y) != row.rhs {
                return false;
            }
        }
        for ct_row in &self.ct_rows {
            if !ct_row.terms.iter().all(|t| t.in_bounds(self.num_vars)) {
                return false;
            }
            if ct_row.eval_ct_i32(y) != ct_row.rhs {
                return false;
            }
        }
        true
    }

    /// Check that a signed `i32` witness `y` has length `num_vars`, satisfies `||y||_2 <= beta_l2`,
    /// and satisfies every ring row and constant-term row of `self`.
    pub fn check_witness_i32(&self, y: &[[i32; D]]) -> bool {
        if y.len() != self.num_vars {
            return false;
        }
        let max_sq = (self.beta_l2 as u128)
            .checked_mul(self.beta_l2 as u128)
            .expect("beta_l2^2 overflowed u128");
        if jl::witness_l2_sq_i32(y) > max_sq {
            return false;
        }
        self.check_linear_only_i32(y)
    }
}

/// Per-phase wall-clock breakdown returned by
/// [`LinearRelation::aggregate_with_fused_jl_and_ct_rows_with_cache`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FusedVerifyAggTimings {
    pub jl_lifts_map_s: f64,
    pub jl_lifts_ct_s: f64,
    pub agg_s: f64,
}

/// Whether every term of `ct_rows` is a multilinear-evaluation or gadget term (the terms the
/// evaluation-form fused aggregation handles).
pub fn ct_rows_support_ntt(ct_rows: &[CtRow]) -> bool {
    ct_rows.iter().flat_map(|r| r.terms.iter()).all(|t| {
        matches!(
            t,
            RowTerm::MleEvalFq4 { .. } | RowTerm::GadgetWeighted { .. } | RowTerm::GadgetScalarWeighted { .. }
        )
    })
}

/// Lift generator of the fused verifier aggregation.
#[derive(Clone, Copy)]
enum FusedLifts<'a> {
    /// Dense two-map projection, expanded per column.
    Dense(&'a jl::ThreeLiftExpander),
    /// Block-reused projection: per-column NTT tables of the single block map and per-block
    /// lift weights.
    Tower(&'a TowerLiftTables),
}

/// Verifier tables of the block-reused projection: `block_ntt[k][j]` is the NTT image of the
/// lift `L_k[j]` of the single block map (`j < min(num_vars, JL_TOWER_BLOCK)`), and lift `k`
/// weights block `b` by `gammas[k][b]`.
pub struct TowerLiftTables {
    pub block_ntt: [Vec<RqNtt>; JL_LIFTS],
    pub gammas: [Vec<F>; JL_LIFTS],
}

impl TowerLiftTables {
    /// Expand the block map's lifts for a witness of `n` ring elements.
    pub fn new(
        seeds: &[[u8; 32]; jl::JL_MAPS],
        omegas: &[[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS],
        gammas: [Vec<F>; JL_LIFTS],
        n: usize,
        threads: usize,
    ) -> Self {
        let lifts = jl::tower_block_lifts(seeds, omegas, n.min(jl::JL_TOWER_BLOCK), threads);
        Self::from_block_lifts(&lifts, gammas, threads)
    }

    /// Tables from the block map's lifts (as from [`jl::tower_block_lifts`]).
    pub fn from_block_lifts(block_lifts: &[Vec<Rq>; JL_LIFTS], gammas: [Vec<F>; JL_LIFTS], threads: usize) -> Self {
        let legacy = use_legacy_l0_flow();
        let block_ntt = std::array::from_fn(|k| {
            let src = &block_lifts[k];
            if !legacy {
                return l0_kernels::forward_rq_slice_par(src, threads);
            }
            crate::pool::par_map_range(threads.max(1), src.len(), |lo, hi| {
                src[lo..hi].iter().map(RqNtt::forward).collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect()
        });
        Self { block_ntt, gammas }
    }
}

enum LiftSource<'a> {
    Rq(&'a [Vec<Rq>; JL_LIFTS]),
    Ntt(&'a [Vec<RqNtt>; JL_LIFTS]),
    FusedJl {
        expander: FusedLifts<'a>,
        ct_rows: &'a [CtRow],
        ct_weights: &'a [&'a [F]; JL_LIFTS],
    },
}

impl LinearRelation {
    /// Aggregate all `rows` of `self` together with the three lifted projection rows
    /// `(lifts_phi[0..3], lifts_b[0..3])` using ring challenges `alpha[0..rows.len() + 3]`,
    /// parallelized across column ranges with at most `threads` worker threads in `O(num_vars)`
    /// memory (bit-identical to single-threaded execution).
    pub fn aggregate_with_lifts_with_threads(
        &self,
        lifts_phi: &[Vec<Rq>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
        threads: usize,
    ) -> (Vec<Vec<Rq>>, Rq) {
        self.aggregate_with_lifts_with_cache(lifts_phi, lifts_b, alpha, r, m, None, threads)
    }

    /// Aggregate all `rows` of `self` together with pre-transformed NTT lift vectors
    /// `(lifts_ntt[0..3], lifts_b[0..3])`, reusing the NTT domain representation computed during
    /// `b_lifts` without recomputing `RqNtt::forward` for every lift column.
    pub fn aggregate_with_lifts_ntt_with_threads(
        &self,
        lifts_ntt: &[Vec<RqNtt>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
        threads: usize,
    ) -> (Vec<Vec<Rq>>, Rq) {
        self.aggregate_core(
            LiftSource::Ntt(lifts_ntt),
            &[],
            lifts_b,
            alpha,
            r,
            m,
            None,
            threads,
            None,
        )
    }

    /// Aggregate all `rows` of `self` together with pre-transformed NTT lift vectors
    /// `(lifts_ntt[0..3], lifts_b[0..3])`, returning flat `phi: Vec<Rq>` of length `self.num_vars`
    /// without allocating or copying `r` chunks of width `m`.
    pub fn aggregate_with_lifts_ntt_flat_with_threads(
        &self,
        lifts_ntt: &[Vec<RqNtt>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        threads: usize,
    ) -> (Vec<Rq>, Rq) {
        self.aggregate_core_flat(
            LiftSource::Ntt(lifts_ntt),
            &[],
            lifts_b,
            alpha,
            None,
            threads,
            None,
        )
    }

    /// Aggregate all `rows` of `self` together with pre-transformed NTT lift vectors
    /// `(lifts_ntt[0..3], lifts_b[0..3])`, keeping the aggregated row `phi` directly in flat
    /// `Vec<RqNtt>` form of length `self.num_vars` (eliminating `num_vars` INTTs, the chunk copy,
    /// and downstream forward NTTs in cross-terms).
    pub fn aggregate_with_lifts_ntt_to_ntt_with_threads(
        &self,
        lifts_ntt: &[Vec<RqNtt>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        threads: usize,
    ) -> (Vec<RqNtt>, Rq) {
        self.aggregate_core_ntt(
            LiftSource::Ntt(lifts_ntt),
            &[],
            lifts_b,
            alpha,
            None,
            threads,
        )
    }

    /// Aggregate all `rows` of `self` together with coefficient-domain lift vectors
    /// `(lifts_phi[0..3], lifts_b[0..3])`, keeping `phi` directly in flat `Vec<RqNtt>` form of
    /// length `self.num_vars`.
    pub fn aggregate_with_lifts_to_ntt_with_threads(
        &self,
        lifts_phi: &[Vec<Rq>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        threads: usize,
    ) -> (Vec<RqNtt>, Rq) {
        self.aggregate_core_ntt(
            LiftSource::Rq(lifts_phi),
            &[],
            lifts_b,
            alpha,
            None,
            threads,
        )
    }

    /// Verifier-side fused aggregation: streams JL lift expansion directly from
    /// `(jl_seeds, jl_nonces, omegas)` in L1/L2 tiles and collapses all `ct_rows` `MleEvalFq4`
    /// terms across all 3 lifts and 4 limbs into a single 4-`Rq` `mac4_rq_ifma` pass directly
    /// into `phi`, eliminating the `3 * num_vars` lift allocation and DRAM traffic while
    /// producing bit-identical `(phi_chunks, b_agg)`.
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_with_fused_jl_and_ct_rows_with_cache(
        &self,
        jl_seeds: &[[u8; 32]; jl::JL_MAPS],
        jl_nonces: [u8; jl::JL_MAPS],
        omegas: &[[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS],
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
        cache: Option<&PrgMatrixCache>,
        threads: usize,
        timings: Option<&mut FusedVerifyAggTimings>,
    ) -> (Vec<Vec<Rq>>, Rq) {
        let t_prep = Instant::now();
        let expander = jl::ThreeLiftExpander::new(jl_seeds, jl_nonces, omegas);
        let prep_map_s = t_prep.elapsed().as_secs_f64();
        let mut local_t = FusedVerifyAggTimings::default();
        let want_t = timings.is_some();
        let res = self.aggregate_core(
            LiftSource::FusedJl { expander: FusedLifts::Dense(&expander), ct_rows, ct_weights },
            &[],
            lifts_b,
            alpha,
            r,
            m,
            cache,
            threads,
            if want_t { Some(&mut local_t) } else { None },
        );
        if let Some(out_t) = timings {
            local_t.jl_lifts_map_s += prep_map_s;
            *out_t = local_t;
        }
        res
    }

    /// Verifier-side fused aggregation for the block-reused projection: the lift of column `j`
    /// is `gamma_{k, j / B} L_k[j mod B]`, read from `tables` (no per-column expansion or NTT),
    /// with the `ct_rows` collapsed as in the dense fused path.
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_with_tower_lifts_and_ct_rows_with_cache(
        &self,
        tables: &TowerLiftTables,
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
        extra: &[ExtraNttTerm<'_>],
        cache: Option<&PrgMatrixCache>,
        threads: usize,
        timings: Option<&mut FusedVerifyAggTimings>,
    ) -> (Vec<Vec<Rq>>, Rq) {
        self.aggregate_core(
            LiftSource::FusedJl { expander: FusedLifts::Tower(tables), ct_rows, ct_weights },
            extra,
            lifts_b,
            alpha,
            r,
            m,
            cache,
            threads,
            timings,
        )
    }

    /// Prover-side [`Self::aggregate_with_tower_lifts_and_ct_rows_with_cache`] with flat output
    /// (`phi` of length `num_vars`, coefficient form), plus evaluation-form `extra` terms.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn aggregate_with_tower_lifts_flat_with_threads(
        &self,
        tables: &TowerLiftTables,
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        extra: &[ExtraNttTerm<'_>],
        threads: usize,
    ) -> (Vec<Rq>, Rq) {
        self.aggregate_core_flat(
            LiftSource::FusedJl { expander: FusedLifts::Tower(tables), ct_rows, ct_weights },
            extra,
            lifts_b,
            alpha,
            None,
            threads,
            None,
        )
    }

    /// Aggregated right-hand side `sum_r alpha_r b_r + sum_k alpha_{rows + k} lifts_b[k]` (the
    /// `b_agg` of every aggregation entry point).
    pub fn aggregate_rhs(&self, lifts_b: &[Rq; JL_LIFTS], alpha: &[Rq]) -> Rq {
        assert_eq!(alpha.len(), self.rows.len() + JL_LIFTS, "alpha length must equal rows.len() + {JL_LIFTS}");
        let mut acc = RqNttAcc::new();
        for (row, a) in self.rows.iter().zip(alpha) {
            acc.mac(&RqNtt::forward(a), &RqNtt::forward(&row.rhs));
        }
        for k in 0..JL_LIFTS {
            acc.mac(&RqNtt::forward(&alpha[self.rows.len() + k]), &RqNtt::forward(&lifts_b[k]));
        }
        acc.finish_rq()
    }

    /// Verifier-side fused aggregation for the block-reused projection in evaluation form:
    /// [`Self::aggregate_with_tower_lifts_and_ct_rows_with_cache`] without the per-column inverse
    /// transform (`phi` in NTT form, flat, length `num_vars`, or the columns `[w0, w1)` of
    /// `window`). Constant-term rows may hold only
    /// multilinear and gadget terms (see [`ct_rows_support_ntt`]).
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_with_tower_lifts_and_ct_rows_to_ntt(
        &self,
        tables: &TowerLiftTables,
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        extra: &[ExtraNttTerm<'_>],
        window: Option<(usize, usize)>,
        threads: usize,
    ) -> (Vec<RqNtt>, Rq) {
        self.aggregate_core_ntt(
            LiftSource::FusedJl { expander: FusedLifts::Tower(tables), ct_rows, ct_weights },
            extra,
            lifts_b,
            alpha,
            window,
            threads,
        )
    }

    /// Aggregate `self` together with block-reused tower lifts, constant-term rows, and evaluation-
    /// form `extra` terms, folding chunks `i in 0..r` with challenges `c_ntt[0..r]` directly into
    /// `phi_c: Vec<Rq>` of length `m` without materializing the `r * m` intermediate `phi_ntt`.
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c(
        &self,
        tables: &TowerLiftTables,
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        extra: &[ExtraNttTerm<'_>],
        c_ntt: &[RqNtt],
        r: usize,
        m: usize,
        window: Option<(usize, usize)>,
        threads: usize,
    ) -> (Vec<Rq>, Rq) {
        if use_legacy_l0_flow() {
            let (w0, _) = window.unwrap_or((0, self.num_vars));
            let (pn, b) = self.aggregate_with_tower_lifts_and_ct_rows_to_ntt(
                tables, ct_rows, ct_weights, lifts_b, alpha, extra, window, threads,
            );
            let mut acc = vec![RqNtt::zero(); m];
            let mut touched = vec![false; m];
            for (k, v) in pn.iter().enumerate() {
                let col = w0 + k;
                let (i, j) = (col / m, col % m);
                if i < r {
                    add_rq_ntt(&mut acc[j], &c_ntt[i].mul(v));
                    touched[j] = true;
                }
            }
            let phi_c = acc
                .iter()
                .zip(&touched)
                .map(|(a, &t)| if t { a.inverse() } else { Rq::zero() })
                .collect();
            return (phi_c, b);
        }
        self.aggregate_to_folded_phi_c_inner(
            FusedLifts::Tower(tables),
            ct_rows,
            ct_weights,
            lifts_b,
            alpha,
            extra,
            c_ntt,
            r,
            m,
            window,
            threads,
        )
    }

    /// Aggregate `self` together with dense fused JL lifts and constant-term rows, folding chunks
    /// `i in 0..r` with challenges `c_ntt[0..r]` directly into `phi_c: Vec<Rq>` of length `m`
    /// without intermediate per-column INTT/NTT round-trips (L1..L6 verifier path).
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_with_fused_jl_and_ct_rows_to_folded_phi_c(
        &self,
        jl_seeds: &[[u8; 32]; jl::JL_MAPS],
        jl_nonces: [u8; jl::JL_MAPS],
        omegas: &[[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS],
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        c_ntt: &[RqNtt],
        r: usize,
        m: usize,
        threads: usize,
    ) -> (Vec<Rq>, Rq) {
        let expander = jl::ThreeLiftExpander::new(jl_seeds, jl_nonces, omegas);
        self.aggregate_to_folded_phi_c_inner(
            FusedLifts::Dense(&expander),
            ct_rows,
            ct_weights,
            lifts_b,
            alpha,
            &[],
            c_ntt,
            r,
            m,
            None,
            threads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn aggregate_to_folded_phi_c_inner(
        &self,
        lifts: FusedLifts<'_>,
        ct_rows: &[CtRow],
        ct_weights: &[&[F]; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        extra: &[ExtraNttTerm<'_>],
        c_ntt: &[RqNtt],
        r: usize,
        m: usize,
        window: Option<(usize, usize)>,
        threads: usize,
    ) -> (Vec<Rq>, Rq) {
        let (w0, w1) = window.unwrap_or((0, self.num_vars));
        assert!(w0 <= w1 && w1 <= self.num_vars, "aggregation window out of range");
        assert_eq!(
            alpha.len(),
            self.rows.len() + JL_LIFTS,
            "alpha length must equal rows.len() + {JL_LIFTS}"
        );
        assert_eq!(c_ntt.len(), r, "c_ntt length must equal r");
        assert!(
            extra.iter().all(|t| t.offset + t.coeffs.len() <= self.num_vars),
            "extra term out of range"
        );
        if let FusedLifts::Tower(tables) = lifts {
            let n_blocks = tables.gammas[0].len();
            assert!(
                tables.gammas.iter().all(|g| g.len() == n_blocks)
                    && n_blocks * jl::JL_TOWER_BLOCK >= self.num_vars
                    && tables
                        .block_ntt
                        .iter()
                        .all(|v| v.len() >= self.num_vars.min(jl::JL_TOWER_BLOCK)),
                "tower lift tables do not cover num_vars"
            );
        }

        let alpha_ntt = l0_kernels::forward_rq_slice_par(alpha, threads);
        let mut b_owned: Vec<(&RqNtt, RqNtt)> = Vec::with_capacity(self.rows.len() + JL_LIFTS);
        for (row, a_ntt) in self.rows.iter().zip(alpha_ntt.iter()) {
            b_owned.push((a_ntt, l0_kernels::rq_forward(&row.rhs)));
        }
        for k in 0..JL_LIFTS {
            b_owned.push((
                &alpha_ntt[self.rows.len() + k],
                l0_kernels::rq_forward(&lifts_b[k]),
            ));
        }
        let b_agg = l0_kernels::mac_refs_and_owned_rq(&[], &b_owned);

        if m == 0 || w0 == w1 || r == 0 {
            return (vec![Rq::zero(); m], b_agg);
        }
        assert!(r * m >= w1, "r * m must cover aggregation window");
        let t_folded_setup = Instant::now();

        let rq_mul = |a: &RqNtt, b: &RqNtt| {
            l0_kernels::mac_slices_ntt(core::slice::from_ref(a), core::slice::from_ref(b))
        };

        let num_rows = self.rows.len();
        #[cfg(target_arch = "x86_64")]
        let use_avx2_opt = l0_kernels::avx2_l0_opt_enabled();

        let chunk_bounds: Vec<(usize, usize)> = (0..r)
            .map(|i| {
                let c_lo = (i * m).max(w0);
                let c_hi = ((i + 1) * m).min(w1);
                if c_lo >= c_hi { (0, 0) } else { (c_lo - i * m, c_hi - i * m) }
            })
            .collect();

        let dense_ca_ntt: Vec<[RqNtt; JL_LIFTS]> = match lifts {
            FusedLifts::Dense(_) => (0..r)
                .map(|i| std::array::from_fn(|k| rq_mul(&c_ntt[i], &alpha_ntt[num_rows + k])))
                .collect(),
            FusedLifts::Tower(_) => Vec::new(),
        };
        #[cfg(target_arch = "x86_64")]
        let dense_ca_prep: Vec<[l0_kernels::x86_avx2::PreppedNttAvx2; JL_LIFTS]> =
            if use_avx2_opt && matches!(lifts, FusedLifts::Dense(_)) {
                dense_ca_ntt
                    .iter()
                    .map(|row| {
                        std::array::from_fn(|k| {
                            l0_kernels::x86_avx2::PreppedNttAvx2::from_ntt(&row[k])
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };

        #[cfg(target_arch = "x86_64")]
        let tower_cag_by_i: Vec<(usize, usize, usize, Vec<[RqNtt; JL_LIFTS]>)> =
            if !use_avx2_opt {
                if let FusedLifts::Tower(tables) = lifts {
                    let n_blocks = tables.gammas[0].len();
                    let tower_ag: Vec<[RqNtt; JL_LIFTS]> = (0..n_blocks)
                        .map(|b| {
                            std::array::from_fn(|k| {
                                l0_kernels::rq_ntt_scale(
                                    &alpha_ntt[num_rows + k],
                                    tables.gammas[k][b],
                                )
                            })
                        })
                        .collect();
                    (0..r)
                        .map(|i| {
                            let c_lo = (i * m).max(w0);
                            let c_hi = ((i + 1) * m).min(w1);
                            if c_lo >= c_hi {
                                return (0, 0, 0, Vec::new());
                            }
                            let j_lo = c_lo - i * m;
                            let j_hi = c_hi - i * m;
                            let blk_lo = c_lo / jl::JL_TOWER_BLOCK;
                            let blk_hi = (c_hi - 1) / jl::JL_TOWER_BLOCK;
                            let entries = (blk_lo..=blk_hi)
                                .map(|blk| {
                                    std::array::from_fn(|k| rq_mul(&c_ntt[i], &tower_ag[blk][k]))
                                })
                                .collect();
                            (j_lo, j_hi, blk_lo, entries)
                        })
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        #[cfg(target_arch = "x86_64")]
        let avx2_tower_comb3: Option<(Vec<(usize, usize)>, Vec<[RqNtt; JL_LIFTS]>)> =
            if use_avx2_opt {
                if let FusedLifts::Tower(tables) = lifts {
                    let b_len = self.num_vars.min(jl::JL_TOWER_BLOCK);
                    let lift_workers = threads.max(1).min(b_len.div_ceil(64).max(1));
                    let a_lift = if lift_workers <= 1 || b_len < 128 {
                        (0..b_len)
                            .map(|bj| {
                                std::array::from_fn(|k| {
                                    rq_mul(&alpha_ntt[num_rows + k], &tables.block_ntt[k][bj])
                                })
                            })
                            .collect()
                    } else {
                        crate::pool::par_map_range(lift_workers, b_len, |lo, hi| {
                            (lo..hi)
                                .map(|bj| {
                                    std::array::from_fn(|k| {
                                        rq_mul(&alpha_ntt[num_rows + k], &tables.block_ntt[k][bj])
                                    })
                                })
                                .collect::<Vec<_>>()
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    };
                    Some((chunk_bounds.clone(), a_lift))
                } else {
                    None
                }
            } else {
                None
            };

        // Non-x86: pre-multiply `alpha_ntt[num_rows + k] * block_ntt[k][bj]` once across the
        // `<= 2048` block entries, then combine the 3 lifts per `(i, j)` by scalar `gammas[k][blk]`
        // before multiplying once by `c_ntt[i]` (cutting tower ring MACs by 3x).
        #[cfg(not(target_arch = "x86_64"))]
        let (tower_bounds_by_i, a_lift_ntt): (Vec<(usize, usize)>, Vec<[RqNtt; JL_LIFTS]>) =
            if let FusedLifts::Tower(tables) = lifts {
                let b_len = self.num_vars.min(jl::JL_TOWER_BLOCK);
                let lift_workers = threads.max(1).min(b_len.div_ceil(64).max(1));
                let a_lift = if lift_workers <= 1 || b_len < 128 {
                    (0..b_len)
                        .map(|bj| {
                            std::array::from_fn(|k| {
                                rq_mul(&alpha_ntt[num_rows + k], &tables.block_ntt[k][bj])
                            })
                        })
                        .collect()
                } else {
                    crate::pool::par_map_range(lift_workers, b_len, |lo, hi| {
                        (lo..hi)
                            .map(|bj| {
                                std::array::from_fn(|k| {
                                    rq_mul(&alpha_ntt[num_rows + k], &tables.block_ntt[k][bj])
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                };
                (chunk_bounds.clone(), a_lift)
            } else {
                (Vec::new(), Vec::new())
            };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PrgSeedKey {
            Seed64(u64, MatrixDomain),
            Seed256([u8; 32], MatrixDomain),
        }
        let mut prg_seeds: Vec<PrgSeedKey> = Vec::new();
        let mut prg_keys: Vec<Aes128Key> = Vec::new();
        let mut intern_key = |seed: PrgSeedKey| -> usize {
            if let Some(pos) = prg_seeds.iter().position(|&s| s == seed) {
                pos
            } else {
                let pos = prg_seeds.len();
                prg_seeds.push(seed);
                let key = match seed {
                    PrgSeedKey::Seed64(s, domain) => domain.key_from_seed(s),
                    PrgSeedKey::Seed256(s, domain) => domain.key_from_seed_256(&s),
                };
                prg_keys.push(key);
                pos
            }
        };

        struct PrgDesc {
            key_idx: usize,
            domain: MatrixDomain,
            row_idx: usize,
            offset: usize,
            len: usize,
            a_ntt: RqNtt,
        }
        struct DenseDesc<'a> {
            offset: usize,
            coeffs: &'a [Rq],
            a_ntt: RqNtt,
        }
        struct MleAccumKey<'a> {
            g: &'a Rq4,
            rho_in: &'a [Fq4],
            offset: usize,
            len: usize,
            beta_ntt: [RqNtt; 4],
        }
        struct SplitPrgGroup {
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            rows: Vec<(usize, MatrixDomain, usize, RqNtt)>,
        }
        struct SplitDenseDesc<'a> {
            offset0: usize,
            offset1: usize,
            scale1: F,
            coeffs: &'a [Rq],
            a_ntt: RqNtt,
        }
        struct SplitTensorKey<'a> {
            g: &'a Rq4,
            rho_in: &'a [Fq4],
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            beta_ntt: [RqNtt; 4],
        }

        let mut prg_terms: Vec<PrgDesc> = Vec::new();
        let mut dense_terms: Vec<DenseDesc<'_>> = Vec::new();
        let mut mle_keys: Vec<MleAccumKey<'_>> = Vec::new();
        let mut split_prg_groups: Vec<SplitPrgGroup> = Vec::new();
        let mut split_dense_terms: Vec<SplitDenseDesc<'_>> = Vec::new();
        let mut split_tensor_keys: Vec<SplitTensorKey<'_>> = Vec::new();
        let mut gadget_terms: Vec<(usize, &RowTerm)> = Vec::new();

        for (r_idx, row) in self.rows.iter().enumerate() {
            let a_ntt_base = alpha_ntt[r_idx];
            for term in &row.terms {
                match term {
                    RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed64(*seed, *domain));
                            prg_terms.push(PrgDesc {
                                key_idx,
                                domain: *domain,
                                row_idx: *row_idx,
                                offset: *offset,
                                len: *len,
                                a_ntt: l0_kernels::rq_ntt_scale(&a_ntt_base, *scale),
                            });
                        }
                    }
                    RowTerm::PrgMatrixRowSplit {
                        seed,
                        domain,
                        row_idx,
                        offset0,
                        offset1,
                        len,
                        scale1,
                    } => {
                        if *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed64(*seed, *domain));
                            if let Some(grp) = split_prg_groups.iter_mut().find(|g| {
                                g.offset0 == *offset0
                                    && g.offset1 == *offset1
                                    && g.len == *len
                                    && g.scale1 == *scale1
                            }) {
                                grp.rows.push((key_idx, *domain, *row_idx, a_ntt_base));
                            } else {
                                split_prg_groups.push(SplitPrgGroup {
                                    offset0: *offset0,
                                    offset1: *offset1,
                                    len: *len,
                                    scale1: *scale1,
                                    rows: vec![(key_idx, *domain, *row_idx, a_ntt_base)],
                                });
                            }
                        }
                    }
                    RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed256(*seed, *domain));
                            prg_terms.push(PrgDesc {
                                key_idx,
                                domain: *domain,
                                row_idx: *row_idx,
                                offset: *offset,
                                len: *len,
                                a_ntt: l0_kernels::rq_ntt_scale(&a_ntt_base, *scale),
                            });
                        }
                    }
                    RowTerm::PrgMatrixRowSplit256 {
                        seed,
                        domain,
                        row_idx,
                        offset0,
                        offset1,
                        len,
                        scale1,
                    } => {
                        if *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed256(*seed, *domain));
                            if let Some(grp) = split_prg_groups.iter_mut().find(|g| {
                                g.offset0 == *offset0
                                    && g.offset1 == *offset1
                                    && g.len == *len
                                    && g.scale1 == *scale1
                            }) {
                                grp.rows.push((key_idx, *domain, *row_idx, a_ntt_base));
                            } else {
                                split_prg_groups.push(SplitPrgGroup {
                                    offset0: *offset0,
                                    offset1: *offset1,
                                    len: *len,
                                    scale1: *scale1,
                                    rows: vec![(key_idx, *domain, *row_idx, a_ntt_base)],
                                });
                            }
                        }
                    }
                    RowTerm::DenseScaled { offset, scale, coeffs } => {
                        if *scale != F::ZERO && !coeffs.is_empty() {
                            dense_terms.push(DenseDesc {
                                offset: *offset,
                                coeffs: coeffs.as_slice(),
                                a_ntt: l0_kernels::rq_ntt_scale(&a_ntt_base, *scale),
                            });
                        }
                    }
                    RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                        if !coeffs.is_empty() {
                            split_dense_terms.push(SplitDenseDesc {
                                offset0: *offset0,
                                offset1: *offset1,
                                scale1: *scale1,
                                coeffs: coeffs.as_slice(),
                                a_ntt: a_ntt_base,
                            });
                        }
                    }
                    RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                        if *scale != F::ZERO {
                            let len = 1usize << rho_in.len();
                            let w_ntt = l0_kernels::rq_ntt_scale(&a_ntt_base, *scale);
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                grp.offset == *offset
                                    && grp.len == len
                                    && grp.rho_in == rho_in.as_slice()
                                    && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey {
                                    g,
                                    rho_in: rho_in.as_slice(),
                                    offset: *offset,
                                    len,
                                    beta_ntt,
                                });
                            }
                        }
                    }
                    RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                        let len = 1usize << rho_in.len();
                        if let Some(grp) = split_tensor_keys.iter_mut().find(|grp| {
                            grp.offset0 == *offset0
                                && grp.offset1 == *offset1
                                && grp.len == len
                                && grp.scale1 == *scale1
                                && grp.rho_in == rho_in.as_slice()
                                && grp.g == g
                        }) {
                            add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &a_ntt_base);
                        } else {
                            let mut beta_ntt = [RqNtt::zero(); 4];
                            beta_ntt[*limb as usize] = a_ntt_base;
                            split_tensor_keys.push(SplitTensorKey {
                                g,
                                rho_in: rho_in.as_slice(),
                                offset0: *offset0,
                                offset1: *offset1,
                                len,
                                scale1: *scale1,
                                beta_ntt,
                            });
                        }
                    }
                    RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let w_ntt = l0_kernels::rq_ntt_scale(&a_ntt_base, *scale);
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                grp.offset == *offset
                                    && grp.len == *len
                                    && grp.rho_in == rho_in.as_slice()
                                    && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey {
                                    g,
                                    rho_in: rho_in.as_slice(),
                                    offset: *offset,
                                    len: *len,
                                    beta_ntt,
                                });
                            }
                        }
                    }
                    RowTerm::GadgetWeighted { .. } | RowTerm::GadgetScalarWeighted { .. } => {
                        gadget_terms.push((r_idx, term));
                    }
                }
            }
        }

        let mut ct_extra_terms: Vec<(RqNtt, &RowTerm)> = Vec::new();
        for (row_idx, ct_row) in ct_rows.iter().enumerate() {
            let mut gamma_ntt: Option<RqNtt> = None;
            for term in &ct_row.terms {
                match term {
                    RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                        if *scale == F::ZERO || *len == 0 {
                            continue;
                        }
                        let mut w_ntt = RqNtt::zero();
                        for k in 0..JL_LIFTS {
                            let s = ct_weights[k][row_idx].mul(*scale);
                            if s != F::ZERO {
                                add_rq_ntt(
                                    &mut w_ntt,
                                    &l0_kernels::rq_ntt_scale(&alpha_ntt[num_rows + k], s),
                                );
                            }
                        }
                        if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                            grp.offset == *offset
                                && grp.len == *len
                                && grp.rho_in == rho_in.as_slice()
                                && grp.g == g
                        }) {
                            add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                        } else {
                            let mut beta_ntt = [RqNtt::zero(); 4];
                            beta_ntt[*limb as usize] = w_ntt;
                            mle_keys.push(MleAccumKey {
                                g,
                                rho_in: rho_in.as_slice(),
                                offset: *offset,
                                len: *len,
                                beta_ntt,
                            });
                        }
                    }
                    RowTerm::GadgetWeighted { .. } | RowTerm::GadgetScalarWeighted { .. } => {
                        let g_ntt = *gamma_ntt.get_or_insert_with(|| {
                            let mut acc = RqNtt::zero();
                            for k in 0..JL_LIFTS {
                                let w = ct_weights[k][row_idx];
                                if w != F::ZERO {
                                    add_rq_ntt(
                                        &mut acc,
                                        &l0_kernels::rq_ntt_scale(&alpha_ntt[num_rows + k], w),
                                    );
                                }
                            }
                            acc
                        });
                        ct_extra_terms.push((g_ntt, term));
                    }
                    _ => panic!(
                        "aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c: unsupported ct_row term"
                    ),
                }
            }
        }

        let for_each_piece = |src_off: usize,
                              src_len: usize,
                              f: &mut dyn FnMut(usize, usize, usize, usize)| {
            let s0 = src_off.max(w0);
            let s1 = (src_off + src_len).min(w1);
            let mut cur = s0;
            while cur < s1 {
                let i = cur / m;
                let chunk_end = ((i + 1) * m).min(s1);
                let sub_len = chunk_end - cur;
                let j_lo = cur - i * m;
                let local_off = cur - src_off;
                f(i, j_lo, local_off, sub_len);
                cur = chunk_end;
            }
        };

        struct FoldedPrgPiece {
            key_idx: usize,
            domain: MatrixDomain,
            row_idx: usize,
            j_lo: usize,
            local_off: usize,
            len: usize,
            ca_ntt: RqNtt,
        }
        struct BaseMle {
            lo_bits: usize,
            mask_lo: usize,
            eq_lo: Vec<Fq4>,
            eq_hi: Vec<Fq4>,
            eq_full: Option<Vec<Fq4>>,
        }
        struct FoldedMlePiece {
            base_idx: usize,
            j_lo: usize,
            local_off: usize,
            len: usize,
            polys: CollapsedPoly4,
        }

        let mut folded_extra: Vec<ExtraNttTerm<'_>> = Vec::with_capacity(extra.len() * 2);
        for t in extra {
            for_each_piece(t.offset, t.coeffs.len(), &mut |i, j_lo, local_off, sub_len| {
                folded_extra.push(ExtraNttTerm {
                    offset: j_lo,
                    coeffs: &t.coeffs[local_off..local_off + sub_len],
                    a_ntt: rq_mul(&c_ntt[i], &t.a_ntt),
                });
            });
        }

        let mut folded_prg: Vec<FoldedPrgPiece> = Vec::with_capacity(prg_terms.len() * 2);
        for t in &prg_terms {
            for_each_piece(t.offset, t.len, &mut |i, j_lo, local_off, sub_len| {
                folded_prg.push(FoldedPrgPiece {
                    key_idx: t.key_idx,
                    domain: t.domain,
                    row_idx: t.row_idx,
                    j_lo,
                    local_off,
                    len: sub_len,
                    ca_ntt: rq_mul(&c_ntt[i], &t.a_ntt),
                });
            });
        }

        let mut folded_dense: Vec<DenseDesc<'_>> = Vec::with_capacity(dense_terms.len() * 2);
        for t in &dense_terms {
            for_each_piece(t.offset, t.coeffs.len(), &mut |i, j_lo, local_off, sub_len| {
                folded_dense.push(DenseDesc {
                    offset: j_lo,
                    coeffs: &t.coeffs[local_off..local_off + sub_len],
                    a_ntt: rq_mul(&c_ntt[i], &t.a_ntt),
                });
            });
        }

        let (base_mles, folded_mles) = {
            struct RawPieceSpec {
                base_idx: usize,
                i: usize,
                j_lo: usize,
                local_off: usize,
                len: usize,
                p_arr: [RqNtt; 4],
            }
            let mut base_mles: Vec<BaseMle> =
                Vec::with_capacity(mle_keys.len() + split_tensor_keys.len());
            let mut specs: Vec<RawPieceSpec> = Vec::new();
            for grp in mle_keys {
                let lo_bits = grp.rho_in.len() / 2;
                let mask_lo = (1usize << lo_bits) - 1;
                let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
                let base_idx = base_mles.len();
                base_mles.push(BaseMle { lo_bits, mask_lo, eq_lo, eq_hi, eq_full: None });
                let p_arr = collapse_fq4_limb_polys_ntt(grp.g, &grp.beta_ntt);
                for_each_piece(grp.offset, grp.len, &mut |i, j_lo, local_off, sub_len| {
                    specs.push(RawPieceSpec { base_idx, i, j_lo, local_off, len: sub_len, p_arr });
                });
            }
            for grp in split_tensor_keys {
                let base_idx = base_mles.len();
                // Materialize `eq_table_ext(grp.rho_in)` once so `(offset0, offset1)` share
                // every `Fq4` evaluation instead of recomputing `eq_hi * eq_lo` twice.
                let use_full = grp.scale1 != F::ZERO && grp.rho_in.len() <= 16;
                if use_full {
                    base_mles.push(BaseMle {
                        lo_bits: 0,
                        mask_lo: 0,
                        eq_lo: Vec::new(),
                        eq_hi: Vec::new(),
                        eq_full: Some(crate::scq::eq_table_prefix_par(
                            grp.rho_in,
                            1usize << grp.rho_in.len(),
                            threads,
                        )),
                    });
                } else {
                    let lo_bits = grp.rho_in.len() / 2;
                    let mask_lo = (1usize << lo_bits) - 1;
                    let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
                    let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
                    base_mles.push(BaseMle { lo_bits, mask_lo, eq_lo, eq_hi, eq_full: None });
                }
                let p0_arr = collapse_fq4_limb_polys_ntt(grp.g, &grp.beta_ntt);
                for_each_piece(grp.offset0, grp.len, &mut |i, j_lo, local_off, sub_len| {
                    specs.push(RawPieceSpec {
                        base_idx,
                        i,
                        j_lo,
                        local_off,
                        len: sub_len,
                        p_arr: p0_arr,
                    });
                });
                if grp.scale1 != F::ZERO {
                    let p1_arr: [RqNtt; 4] =
                        std::array::from_fn(|u| l0_kernels::rq_ntt_scale(&p0_arr[u], grp.scale1));
                    for_each_piece(grp.offset1, grp.len, &mut |i, j_lo, local_off, sub_len| {
                        specs.push(RawPieceSpec {
                            base_idx,
                            i,
                            j_lo,
                            local_off,
                            len: sub_len,
                            p_arr: p1_arr,
                        });
                    });
                }
            }
            let spec_workers = threads.max(1).min(specs.len().max(1));
            let folded_mles: Vec<FoldedMlePiece> = if spec_workers <= 1 || specs.len() < 8 {
                specs
                    .iter()
                    .map(|sp| {
                        let pf = std::array::from_fn(|u| rq_mul(&c_ntt[sp.i], &sp.p_arr[u]));
                        FoldedMlePiece {
                            base_idx: sp.base_idx,
                            j_lo: sp.j_lo,
                            local_off: sp.local_off,
                            len: sp.len,
                            polys: CollapsedPoly4::from_ntt_arr(&pf),
                        }
                    })
                    .collect()
            } else {
                crate::pool::par_map_range(spec_workers, specs.len(), |lo, hi| {
                    specs[lo..hi]
                        .iter()
                        .map(|sp| {
                            let pf = std::array::from_fn(|u| rq_mul(&c_ntt[sp.i], &sp.p_arr[u]));
                            FoldedMlePiece {
                                base_idx: sp.base_idx,
                                j_lo: sp.j_lo,
                                local_off: sp.local_off,
                                len: sp.len,
                                polys: CollapsedPoly4::from_ntt_arr(&pf),
                            }
                        })
                        .collect::<Vec<_>>()
                })
                .into_iter()
                .flatten()
                .collect()
            };
            (base_mles, folded_mles)
        };

        #[cfg(target_arch = "x86_64")]
        let prepped_avx2 = if use_avx2_opt {
            use l0_kernels::x86_avx2::PreppedNttAvx2;
            let c_prep: Vec<PreppedNttAvx2> = c_ntt.iter().map(PreppedNttAvx2::from_ntt).collect();
            let extra_prep: Vec<PreppedNttAvx2> =
                folded_extra.iter().map(|t| PreppedNttAvx2::from_ntt(&t.a_ntt)).collect();
            let prg_prep: Vec<PreppedNttAvx2> =
                folded_prg.iter().map(|t| PreppedNttAvx2::from_ntt(&t.ca_ntt)).collect();
            let dense_prep: Vec<PreppedNttAvx2> =
                folded_dense.iter().map(|t| PreppedNttAvx2::from_ntt(&t.a_ntt)).collect();
            Some((c_prep, extra_prep, prg_prep, dense_prep))
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let prepped_u22 = if l0_kernels::a64_l0_use_prepped_u22() {
            use l0_kernels::neon_u22::PreppedNttU22;
            let c_prep: Vec<PreppedNttU22> = c_ntt.iter().map(PreppedNttU22::from_ntt).collect();
            let extra_prep: Vec<PreppedNttU22> =
                folded_extra.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let prg_prep: Vec<PreppedNttU22> =
                folded_prg.iter().map(|t| PreppedNttU22::from_ntt(&t.ca_ntt)).collect();
            let dense_prep: Vec<PreppedNttU22> =
                folded_dense.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            Some((c_prep, extra_prep, prg_prep, dense_prep))
        } else {
            None
        };
        let setup_s = t_folded_setup.elapsed().as_secs_f64();
        crate::vtime::add("folded_setup", setup_s);
        let t_folded_main = Instant::now();

        let mut phi_c_ntt_uninit = crate::pool::alloc_uninit_vec::<RqNtt>(m);
        let workers = threads.max(1).min(m);

        const FOLDED_L1_SUBTILE: usize = 64;
        let run_folded_slice =
            |j_tile_lo: usize, dst_slice: &mut [core::mem::MaybeUninit<RqNtt>]| {
                let j_tile_hi = j_tile_lo + dst_slice.len();
                let active_prg: Vec<(usize, &FoldedPrgPiece)> = folded_prg
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.j_lo < j_tile_hi && t.j_lo + t.len > j_tile_lo)
                    .collect();
                let active_dense: Vec<(usize, &DenseDesc<'_>)> = folded_dense
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < j_tile_hi && t.offset + t.coeffs.len() > j_tile_lo)
                    .collect();
                let active_extra: Vec<(usize, &ExtraNttTerm<'_>)> = folded_extra
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < j_tile_hi && t.offset + t.coeffs.len() > j_tile_lo)
                    .collect();
                let active_mles: Vec<&FoldedMlePiece> = folded_mles
                    .iter()
                    .filter(|t| t.j_lo < j_tile_hi && t.j_lo + t.len > j_tile_lo)
                    .collect();

                #[cfg(target_arch = "x86_64")]
                let mut prep_refs_avx2: Vec<(&l0_kernels::x86_avx2::PreppedNttAvx2, &RqNtt)> =
                    if prepped_avx2.is_some() {
                        Vec::with_capacity(active_extra.len())
                    } else {
                        Vec::new()
                    };
                #[cfg(target_arch = "x86_64")]
                let mut prep_owned_avx2: Vec<(&l0_kernels::x86_avx2::PreppedNttAvx2, RqNtt)> =
                    if prepped_avx2.is_some() {
                        Vec::with_capacity(active_prg.len() + active_dense.len() + r)
                    } else {
                        Vec::new()
                    };
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                let mut prep_refs: Vec<(&l0_kernels::neon_u22::PreppedNttU22, &RqNtt)> =
                    if prepped_u22.is_some() {
                        Vec::with_capacity(active_extra.len())
                    } else {
                        Vec::new()
                    };
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                let mut prep_owned: Vec<(&l0_kernels::neon_u22::PreppedNttU22, RqNtt)> =
                    if prepped_u22.is_some() {
                        Vec::with_capacity(active_prg.len() + active_dense.len() + r)
                    } else {
                        Vec::new()
                    };

                let mut refs_buf: Vec<(&RqNtt, &RqNtt)> =
                    Vec::with_capacity(active_extra.len() + r * JL_LIFTS);
                let mut owned_buf: Vec<(&RqNtt, RqNtt)> =
                    Vec::with_capacity(active_prg.len() + active_dense.len() + r);

                let mut scratch_opt: Option<Box<jl::ThreeLiftScratch>> = None;
                for (sub_idx, sub_slice) in dst_slice.chunks_mut(FOLDED_L1_SUBTILE).enumerate() {
                    let sub_lo = j_tile_lo + sub_idx * FOLDED_L1_SUBTILE;
                    let sub_hi = sub_lo + sub_slice.len();
                    for (off, dst) in sub_slice.iter_mut().enumerate() {
                        let j = sub_lo + off;

                        #[cfg(target_arch = "x86_64")]
                        if let Some((ref c_prep, ref extra_prep, ref prg_prep, ref dense_prep)) =
                            prepped_avx2
                        {
                            prep_refs_avx2.clear();
                            prep_owned_avx2.clear();
                            for &(idx, t) in &active_prg {
                                if j >= t.j_lo && j < t.j_lo + t.len {
                                    prep_owned_avx2.push((
                                        &prg_prep[idx],
                                        t.domain.expand_ntt(
                                            &prg_keys[t.key_idx],
                                            t.row_idx,
                                            t.local_off + (j - t.j_lo),
                                        ),
                                    ));
                                }
                            }
                            for &(idx, t) in &active_dense {
                                if j >= t.offset && j < t.offset + t.coeffs.len() {
                                    prep_owned_avx2.push((
                                        &dense_prep[idx],
                                        l0_kernels::rq_forward(&t.coeffs[j - t.offset]),
                                    ));
                                }
                            }
                            for &(idx, t) in &active_extra {
                                if j >= t.offset && j < t.offset + t.coeffs.len() {
                                    prep_refs_avx2.push((&extra_prep[idx], &t.coeffs[j - t.offset]));
                                }
                            }
                            if let (
                                FusedLifts::Tower(tables),
                                Some((ref tower_bounds, ref a_lift)),
                            ) = (lifts, &avx2_tower_comb3)
                            {
                                for (i, &(ij_lo, ij_hi)) in tower_bounds.iter().enumerate() {
                                    if j >= ij_lo && j < ij_hi {
                                        let col = i * m + j;
                                        let (blk, bj) =
                                            (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                        let g = [
                                            tables.gammas[0][blk].0,
                                            tables.gammas[1][blk].0,
                                            tables.gammas[2][blk].0,
                                        ];
                                        // SAFETY: `use_avx2_opt` verified AVX2 support.
                                        let t_ntt = unsafe {
                                            l0_kernels::x86_avx2::comb3_rq_ntt_avx2(g, &a_lift[bj])
                                        };
                                        prep_owned_avx2.push((&c_prep[i], t_ntt));
                                    }
                                }
                            }
                            // SAFETY: `use_avx2_opt` verified AVX2 support.
                            dst.write(unsafe {
                                l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(
                                    &prep_refs_avx2,
                                    &prep_owned_avx2,
                                )
                            });
                            continue;
                        }

                        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                        if let Some((ref c_prep, ref extra_prep, ref prg_prep, ref dense_prep)) =
                            prepped_u22
                        {
                            prep_refs.clear();
                            prep_owned.clear();
                            for &(idx, t) in &active_prg {
                                if j >= t.j_lo && j < t.j_lo + t.len {
                                    prep_owned.push((
                                        &prg_prep[idx],
                                        t.domain.expand_ntt(
                                            &prg_keys[t.key_idx],
                                            t.row_idx,
                                            t.local_off + (j - t.j_lo),
                                        ),
                                    ));
                                }
                            }
                            for &(idx, t) in &active_dense {
                                if j >= t.offset && j < t.offset + t.coeffs.len() {
                                    prep_owned.push((
                                        &dense_prep[idx],
                                        l0_kernels::rq_forward(&t.coeffs[j - t.offset]),
                                    ));
                                }
                            }
                            for &(idx, t) in &active_extra {
                                if j >= t.offset && j < t.offset + t.coeffs.len() {
                                    prep_refs.push((&extra_prep[idx], &t.coeffs[j - t.offset]));
                                }
                            }
                            if let FusedLifts::Tower(tables) = lifts {
                                for (i, &(ij_lo, ij_hi)) in tower_bounds_by_i.iter().enumerate() {
                                    if j >= ij_lo && j < ij_hi {
                                        let col = i * m + j;
                                        let (blk, bj) =
                                            (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                        let g = [
                                            tables.gammas[0][blk].0,
                                            tables.gammas[1][blk].0,
                                            tables.gammas[2][blk].0,
                                        ];
                                        // SAFETY: NEON is baseline on little-endian `aarch64`.
                                        let t_ntt = unsafe {
                                            l0_kernels::neon::comb3_rq_ntt_neon(
                                                g,
                                                &a_lift_ntt[bj],
                                            )
                                        };
                                        prep_owned.push((&c_prep[i], t_ntt));
                                    }
                                }
                            }
                            dst.write(l0_kernels::neon_u22::mac_prepped_refs_owned(
                                &prep_refs,
                                &prep_owned,
                            ));
                            continue;
                        }

                        refs_buf.clear();
                        owned_buf.clear();
                        for &(_, t) in &active_prg {
                            if j >= t.j_lo && j < t.j_lo + t.len {
                                owned_buf.push((
                                    &t.ca_ntt,
                                    t.domain.expand_ntt(
                                        &prg_keys[t.key_idx],
                                        t.row_idx,
                                        t.local_off + (j - t.j_lo),
                                    ),
                                ));
                            }
                        }
                        for &(_, t) in &active_dense {
                            if j >= t.offset && j < t.offset + t.coeffs.len() {
                                owned_buf.push((
                                    &t.a_ntt,
                                    l0_kernels::rq_forward(&t.coeffs[j - t.offset]),
                                ));
                            }
                        }
                        for &(_, t) in &active_extra {
                            if j >= t.offset && j < t.offset + t.coeffs.len() {
                                refs_buf.push((&t.a_ntt, &t.coeffs[j - t.offset]));
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        if let FusedLifts::Tower(tables) = lifts {
                            for (i, &(ij_lo, ij_hi, blk_lo, ref entries)) in
                                tower_cag_by_i.iter().enumerate()
                            {
                                if j >= ij_lo && j < ij_hi {
                                    let col = i * m + j;
                                    let (blk, bj) =
                                        (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                    let cag = &entries[blk - blk_lo];
                                    for k in 0..JL_LIFTS {
                                        refs_buf.push((&cag[k], &tables.block_ntt[k][bj]));
                                    }
                                }
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        if let FusedLifts::Tower(tables) = lifts {
                            for (i, &(ij_lo, ij_hi)) in tower_bounds_by_i.iter().enumerate() {
                                if j >= ij_lo && j < ij_hi {
                                    let col = i * m + j;
                                    let (blk, bj) =
                                        (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                    let mut t_ntt = l0_kernels::rq_ntt_scale(
                                        &a_lift_ntt[bj][0],
                                        tables.gammas[0][blk],
                                    );
                                    for k in 1..JL_LIFTS {
                                        let gk = tables.gammas[k][blk];
                                        if gk != F::ZERO {
                                            add_rq_ntt(
                                                &mut t_ntt,
                                                &l0_kernels::rq_ntt_scale(&a_lift_ntt[bj][k], gk),
                                            );
                                        }
                                    }
                                    owned_buf.push((&c_ntt[i], t_ntt));
                                }
                            }
                        }
                        dst.write(l0_kernels::mac_refs_and_owned_ntt(&refs_buf, &owned_buf));
                    }

                    // SAFETY: Every element of `sub_slice` was initialized above.
                    let sub_init: &mut [RqNtt] = unsafe {
                        core::slice::from_raw_parts_mut(
                            sub_slice.as_mut_ptr() as *mut RqNtt,
                            sub_slice.len(),
                        )
                    };
                    if let FusedLifts::Dense(expander) = lifts {
                        let scratch =
                            scratch_opt.get_or_insert_with(jl::ThreeLiftScratch::new_boxed);
                        let mut j0 = [Rq::zero(); 32];
                        let mut j1 = [Rq::zero(); 32];
                        let mut j2 = [Rq::zero(); 32];
                        for (i, &(ij_lo, ij_hi)) in chunk_bounds.iter().enumerate() {
                            let s0 = sub_lo.max(ij_lo);
                            let s1 = sub_hi.min(ij_hi);
                            let mut cur = s0;
                            while cur < s1 {
                                let blen = (s1 - cur).min(32);
                                expander.fill_slice(
                                    i * m + cur,
                                    &mut j0[..blen],
                                    &mut j1[..blen],
                                    &mut j2[..blen],
                                    scratch,
                                );
                                let dst_base = cur - sub_lo;
                                for u in 0..blen {
                                    let b3 = [
                                        l0_kernels::rq_forward(&j0[u]),
                                        l0_kernels::rq_forward(&j1[u]),
                                        l0_kernels::rq_forward(&j2[u]),
                                    ];
                                    #[cfg(target_arch = "x86_64")]
                                    let prod = if !dense_ca_prep.is_empty() {
                                        // SAFETY: `use_avx2_opt` verified AVX2 support.
                                        unsafe {
                                            l0_kernels::x86_avx2::mac_prepped_slices_avx2(
                                                &dense_ca_prep[i],
                                                &b3,
                                            )
                                        }
                                    } else {
                                        l0_kernels::mac_slices_ntt(&dense_ca_ntt[i], &b3)
                                    };
                                    #[cfg(not(target_arch = "x86_64"))]
                                    let prod = l0_kernels::mac_slices_ntt(&dense_ca_ntt[i], &b3);
                                    add_rq_ntt(&mut sub_init[dst_base + u], &prod);
                                }
                                cur += blen;
                            }
                        }
                    }
                    for t in &active_mles {
                        let start = sub_lo.max(t.j_lo);
                        let end = sub_hi.min(t.j_lo + t.len);
                        if start < end {
                            let base = &base_mles[t.base_idx];
                            let j_off = t.local_off + (start - t.j_lo);
                            let dst_sub = &mut sub_init[(start - sub_lo)..(end - sub_lo)];
                            if let Some(ref eq_full) = base.eq_full {
                                t.polys.accumulate_full_eq_ntt(&eq_full[j_off..j_off + dst_sub.len()], dst_sub);
                                continue;
                            }
                            t.polys.accumulate_range_ntt(
                                &base.eq_lo,
                                &base.eq_hi,
                                base.lo_bits,
                                base.mask_lo,
                                j_off,
                                dst_sub,
                            );
                        }
                    }
                }
            };

        if workers <= 1 || m < 128 {
            for (tile_idx, phi_tile) in phi_c_ntt_uninit.chunks_mut(256).enumerate() {
                run_folded_slice(tile_idx * 256, phi_tile);
            }
        } else {
            let tile_len = 256usize.min(m.div_ceil(workers)).max(1);
            let n_buckets = crate::pool::split_parts(m.div_ceil(tile_len), workers);
            let mut buckets: Vec<Vec<(usize, &mut [core::mem::MaybeUninit<RqNtt>])>> =
                (0..n_buckets).map(|_| Vec::new()).collect();
            for (tile_idx, phi_tile) in phi_c_ntt_uninit.chunks_mut(tile_len).enumerate() {
                buckets[tile_idx % n_buckets].push((tile_idx * tile_len, phi_tile));
            }
            let run_ref = &run_folded_slice;
            let non_empty: Vec<Vec<(usize, &mut [core::mem::MaybeUninit<RqNtt>])>> =
                buckets.into_iter().filter(|b| !b.is_empty()).collect();
            crate::pool::par_for_each(workers, non_empty, |_, tiles| {
                for (j_lo, phi_tile) in tiles {
                    run_ref(j_lo, phi_tile);
                }
            });
        }
        // SAFETY: Pass 1 wrote every slot `0..m` of `phi_c_ntt_uninit`.
        let mut phi_c_ntt = unsafe { crate::pool::assume_init_vec(phi_c_ntt_uninit) };
        crate::vtime::add("folded_main", t_folded_main.elapsed().as_secs_f64());
        let t_folded_tail = Instant::now();

        // Tail pass. The split PRG row combinations `v_u = sum_rows a_row * S[row][u]` are formed
        // once per column `u` (in parallel), then every output column `j` collects its split
        // PRG, split dense and gadget contributions from the worker that owns `j`, with the
        // chunk challenges pre-multiplied into the per-term weights, and is inverted there.
        let in_win_col = |col: usize| col >= w0 && col < w1;
        let split_prg_v: Vec<Vec<RqNtt>> = split_prg_groups
            .iter()
            .map(|grp| {
                let a_vec: Vec<RqNtt> = grp.rows.iter().map(|&(_, _, _, a_ntt)| a_ntt).collect();
                #[cfg(target_arch = "x86_64")]
                let a_prep_avx2: Option<Vec<l0_kernels::x86_avx2::PreppedNttAvx2>> =
                    if use_avx2_opt {
                        Some(
                            a_vec
                                .iter()
                                .map(l0_kernels::x86_avx2::PreppedNttAvx2::from_ntt)
                                .collect(),
                        )
                    } else {
                        None
                    };
                let use_s1 = grp.scale1 != F::ZERO;
                let range = |u_lo: usize, u_hi: usize| -> Vec<RqNtt> {
                    let mut b_buf = Vec::with_capacity(grp.rows.len());
                    (u_lo..u_hi)
                        .map(|u| {
                            if !in_win_col(grp.offset0 + u) && !(use_s1 && in_win_col(grp.offset1 + u)) {
                                return RqNtt::zero();
                            }
                            b_buf.clear();
                            for &(key_idx, domain, row_idx, _) in &grp.rows {
                                b_buf.push(domain.expand_ntt(&prg_keys[key_idx], row_idx, u));
                            }
                            #[cfg(target_arch = "x86_64")]
                            if let Some(ref ap) = a_prep_avx2 {
                                // SAFETY: `use_avx2_opt` verified AVX2 support.
                                return unsafe {
                                    l0_kernels::x86_avx2::mac_prepped_slices_avx2(ap, &b_buf)
                                };
                            }
                            l0_kernels::mac_slices_ntt(&a_vec, &b_buf)
                        })
                        .collect()
                };
                if threads <= 1 || grp.len < 128 {
                    range(0, grp.len)
                } else {
                    crate::pool::par_map_range(threads, grp.len, range).into_iter().flatten().collect()
                }
            })
            .collect();
        let split_prg_cs1: Vec<Vec<RqNtt>> = split_prg_groups
            .iter()
            .map(|grp| {
                if grp.scale1 == F::ZERO {
                    Vec::new()
                } else {
                    c_ntt.iter().map(|c| l0_kernels::rq_ntt_scale(c, grp.scale1)).collect()
                }
            })
            .collect();
        // Per split dense term and chunk `i`: `(c_i * a, c_i * scale1 * a)`.
        let split_dense_ca: Vec<(Vec<RqNtt>, Vec<RqNtt>)> = split_dense_terms
            .iter()
            .map(|d| {
                let ca0 = c_ntt.iter().map(|c| rq_mul(c, &d.a_ntt)).collect();
                let ca1 = if d.scale1 == F::ZERO {
                    Vec::new()
                } else {
                    let a1 = l0_kernels::rq_ntt_scale(&d.a_ntt, d.scale1);
                    c_ntt.iter().map(|c| rq_mul(c, &a1)).collect()
                };
                (ca0, ca1)
            })
            .collect();
        let gadget_all: Vec<(RqNtt, &RowTerm)> = gadget_terms
            .iter()
            .map(|&(r_idx, term)| (alpha_ntt[r_idx], term))
            .chain(ct_extra_terms.iter().copied())
            .collect();
        let gadget_weights = gadget_folded_weights(&gadget_all, c_ntt, m, w0, w1, threads);

        let short_window = w1 - w0 < m;
        let tail_slice = |j_lo: usize, acc: &mut [RqNtt], out: &mut [core::mem::MaybeUninit<Rq>]| {
            let j_hi = j_lo + acc.len();
            let owned = |col: usize| in_win_col(col) && (j_lo..j_hi).contains(&(col % m));
            for (g, grp) in split_prg_groups.iter().enumerate() {
                let use_s1 = grp.scale1 != F::ZERO;
                for (u, v) in split_prg_v[g].iter().enumerate() {
                    let (col0, col1) = (grp.offset0 + u, grp.offset1 + u);
                    if owned(col0) {
                        add_rq_ntt(&mut acc[col0 % m - j_lo], &rq_mul(&c_ntt[col0 / m], v));
                    }
                    if use_s1 && owned(col1) {
                        add_rq_ntt(&mut acc[col1 % m - j_lo], &rq_mul(&split_prg_cs1[g][col1 / m], v));
                    }
                }
            }
            for (d, (ca0, ca1)) in split_dense_terms.iter().zip(&split_dense_ca) {
                let use_s1 = d.scale1 != F::ZERO;
                for (u, coeff) in d.coeffs.iter().enumerate() {
                    let (col0, col1) = (d.offset0 + u, d.offset1 + u);
                    let in0 = owned(col0);
                    let in1 = use_s1 && owned(col1);
                    if !in0 && !in1 {
                        continue;
                    }
                    let v = l0_kernels::rq_forward(coeff);
                    if in0 {
                        add_rq_ntt(&mut acc[col0 % m - j_lo], &rq_mul(&ca0[col0 / m], &v));
                    }
                    if in1 {
                        add_rq_ntt(&mut acc[col1 % m - j_lo], &rq_mul(&ca1[col1 / m], &v));
                    }
                }
            }
            accumulate_gadget_terms_folded(&gadget_all, &gadget_weights, m, acc, j_lo, w0, w1);
            for (off, o) in out.iter_mut().enumerate() {
                let j = j_lo + off;
                let in_win =
                    !short_window || chunk_bounds.iter().any(|&(ij_lo, ij_hi)| j >= ij_lo && j < ij_hi);
                if in_win {
                    o.write(l0_kernels::rq_inverse(&acc[off]));
                } else {
                    o.write(Rq::zero());
                }
            }
        };
        let mut phi_c_uninit = crate::pool::alloc_uninit_vec::<Rq>(m);
        if workers <= 1 || m < 128 {
            tail_slice(0, &mut phi_c_ntt, &mut phi_c_uninit);
        } else {
            let chunk = crate::pool::split_len(m, workers);
            let items: Vec<(usize, &mut [RqNtt], &mut [core::mem::MaybeUninit<Rq>])> = phi_c_ntt
                .chunks_mut(chunk)
                .zip(phi_c_uninit.chunks_mut(chunk))
                .enumerate()
                .map(|(t, (a, o))| (t * chunk, a, o))
                .collect();
            crate::pool::par_for_each(workers, items, |_, (j_lo, a, o)| tail_slice(j_lo, a, o));
        }
        // SAFETY: Every slot `0..m` of `phi_c_uninit` was initialized above.
        let phi_c = unsafe { crate::pool::assume_init_vec(phi_c_uninit) };
        crate::vtime::add("folded_tail", t_folded_tail.elapsed().as_secs_f64());
        (phi_c, b_agg)
    }

    /// Aggregate all `rows` of `self` together with the three lifted projection rows, optionally
    /// reusing pre-expanded `Aes128Key` round keys and precomputed column-major `RqNtt` matrix
    /// entries from `cache` (bit-identical to streaming execution).
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_with_lifts_with_cache(
        &self,
        lifts_phi: &[Vec<Rq>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
        cache: Option<&PrgMatrixCache>,
        threads: usize,
    ) -> (Vec<Vec<Rq>>, Rq) {
        self.aggregate_core(
            LiftSource::Rq(lifts_phi),
            &[],
            lifts_b,
            alpha,
            r,
            m,
            cache,
            threads,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn aggregate_core(
        &self,
        lift_src: LiftSource<'_>,
        extra: &[ExtraNttTerm<'_>],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
        cache: Option<&PrgMatrixCache>,
        threads: usize,
        mut out_timings: Option<&mut FusedVerifyAggTimings>,
    ) -> (Vec<Vec<Rq>>, Rq) {
        assert!(r >= 1, "chunk count r must be >= 1");
        assert!(
            r.checked_mul(m).is_some_and(|cap| cap >= self.num_vars),
            "r * m ({r} * {m}) must cover num_vars ({})",
            self.num_vars
        );
        let (phi, b_agg) = self.aggregate_core_flat(
            lift_src,
            extra,
            lifts_b,
            alpha,
            cache,
            threads,
            out_timings.as_deref_mut(),
        );
        // Partition into `r` chunks of width `m`, leaving padded indices `[num_vars, r * m)` zero.
        let t_part = Instant::now();
        let mut chunks = Vec::with_capacity(r);
        for i in 0..r {
            let lo = i * m;
            let mut ch = vec![Rq::zero(); m];
            if lo < self.num_vars {
                let hi = (lo + m).min(self.num_vars);
                ch[..(hi - lo)].copy_from_slice(&phi[lo..hi]);
            }
            chunks.push(ch);
        }
        let part_s = t_part.elapsed().as_secs_f64();
        if let Some(ot) = out_timings {
            ot.agg_s += part_s;
        }
        (chunks, b_agg)
    }

    #[allow(clippy::too_many_arguments)]
    fn aggregate_core_flat(
        &self,
        lift_src: LiftSource<'_>,
        extra: &[ExtraNttTerm<'_>],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        cache: Option<&PrgMatrixCache>,
        threads: usize,
        out_timings: Option<&mut FusedVerifyAggTimings>,
    ) -> (Vec<Rq>, Rq) {
        let t_setup = Instant::now();
        assert_eq!(
            alpha.len(),
            self.rows.len() + JL_LIFTS,
            "alpha length must equal rows.len() + {JL_LIFTS}"
        );
        match lift_src {
            LiftSource::Rq(lifts_phi) => {
                for (k, lift) in lifts_phi.iter().enumerate() {
                    assert_eq!(
                        lift.len(),
                        self.num_vars,
                        "lift vector {k} length must equal num_vars"
                    );
                }
            }
            LiftSource::Ntt(lifts_ntt) => {
                for (k, lift) in lifts_ntt.iter().enumerate() {
                    assert_eq!(
                        lift.len(),
                        self.num_vars,
                        "lift NTT vector {k} length must equal num_vars"
                    );
                }
            }
            LiftSource::FusedJl { .. } => {}
        }

        assert!(
            extra.is_empty() || matches!(lift_src, LiftSource::FusedJl { .. }),
            "extra evaluation-form terms need the fused lift source"
        );
        assert!(
            extra.iter().all(|t| t.offset + t.coeffs.len() <= self.num_vars),
            "extra term out of range"
        );
        let legacy = use_legacy_l0_flow();
        let alpha_ntt: Vec<RqNtt> = if legacy {
            alpha.iter().map(RqNtt::forward).collect()
        } else {
            l0_kernels::forward_rq_slice_par(alpha, threads)
        };
        // Block-reused projection: `alpha_k * gamma_{k,b}` per lift and block.
        let tower_ag: Vec<[RqNtt; JL_LIFTS]> = match lift_src {
            LiftSource::FusedJl { expander: FusedLifts::Tower(tb), .. } => {
                let n_blocks = tb.gammas[0].len();
                assert!(
                    tb.gammas.iter().all(|g| g.len() == n_blocks)
                        && n_blocks * jl::JL_TOWER_BLOCK >= self.num_vars
                        && tb.block_ntt.iter().all(|v| v.len() >= self.num_vars.min(jl::JL_TOWER_BLOCK)),
                    "tower lift tables do not cover num_vars"
                );
                (0..n_blocks)
                    .map(|b| {
                        std::array::from_fn(|k| {
                            if legacy {
                                alpha_ntt[self.rows.len() + k].scale(tb.gammas[k][b])
                            } else {
                                l0_kernels::rq_ntt_scale(&alpha_ntt[self.rows.len() + k], tb.gammas[k][b])
                            }
                        })
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        let tower_ag = &tower_ag;

        let b_agg = if legacy {
            let mut b_agg_acc = RqNttAcc::new();
            for (row, a_ntt) in self.rows.iter().zip(alpha_ntt.iter()) {
                b_agg_acc.mac(a_ntt, &RqNtt::forward(&row.rhs));
            }
            for k in 0..JL_LIFTS {
                b_agg_acc.mac(&alpha_ntt[self.rows.len() + k], &RqNtt::forward(&lifts_b[k]));
            }
            b_agg_acc.finish_rq()
        } else {
            let mut owned: Vec<(&RqNtt, RqNtt)> = Vec::with_capacity(self.rows.len() + JL_LIFTS);
            for (row, a_ntt) in self.rows.iter().zip(alpha_ntt.iter()) {
                owned.push((a_ntt, l0_kernels::rq_forward(&row.rhs)));
            }
            for k in 0..JL_LIFTS {
                owned.push((&alpha_ntt[self.rows.len() + k], l0_kernels::rq_forward(&lifts_b[k])));
            }
            l0_kernels::mac_refs_and_owned_rq(&[], &owned)
        };

        // Intern one Aes128Key per unique PRG seed (64-bit or 256-bit) so worker threads never
        // re-run key expansion.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PrgSeedKey {
            Seed64(u64, MatrixDomain),
            Seed256([u8; 32], MatrixDomain),
        }
        let mut prg_seeds: Vec<PrgSeedKey> = Vec::new();
        let mut prg_keys: Vec<Aes128Key> = Vec::new();
        let mut intern_key = |seed: PrgSeedKey| -> usize {
            if let Some(pos) = prg_seeds.iter().position(|&s| s == seed) {
                pos
            } else {
                let pos = prg_seeds.len();
                prg_seeds.push(seed);
                let key = match seed {
                    PrgSeedKey::Seed64(s, domain) => cache
                        .and_then(|c| c.get_key(s, domain))
                        .unwrap_or_else(|| domain.key_from_seed(s)),
                    PrgSeedKey::Seed256(s, domain) => cache
                        .and_then(|c| c.get_key_256(&s, domain))
                        .unwrap_or_else(|| domain.key_from_seed_256(&s)),
                };
                prg_keys.push(key);
                pos
            }
        };

        #[derive(Clone, Copy)]
        struct CachedColView<'c> {
            rows: usize,
            cached_cols: usize,
            data: &'c [RqNtt],
        }
        impl<'c> CachedColView<'c> {
            #[inline(always)]
            fn from_u64(m: &'c CachedNttMatrix) -> Self {
                Self { rows: m.rows, cached_cols: m.cached_cols, data: &m.data }
            }
            #[inline(always)]
            fn from_256(m: &'c CachedNttMatrix256) -> Self {
                Self { rows: m.rows, cached_cols: m.cached_cols, data: &m.data }
            }
            #[inline(always)]
            fn get(&self, row_idx: usize, col: usize) -> Option<&'c RqNtt> {
                if col < self.cached_cols && row_idx < self.rows {
                    Some(&self.data[col * self.rows + row_idx])
                } else {
                    None
                }
            }
        }

        struct PrgDesc<'c> {
            key_idx: usize,
            domain: MatrixDomain,
            cached: Option<CachedColView<'c>>,
            row_idx: usize,
            offset: usize,
            len: usize,
            a_ntt: RqNtt,
        }
        struct DenseDesc<'a> {
            offset: usize,
            coeffs: &'a [Rq],
            a_ntt: RqNtt,
        }
        struct MleAccumKey<'a> {
            g: &'a Rq4,
            rho_in: &'a [Fq4],
            offset: usize,
            len: usize,
            is_ct: bool,
            beta_ntt: [RqNtt; 4],
        }
        struct CollapsedMleDesc {
            offset: usize,
            len: usize,
            is_ct: bool,
            lo_bits: usize,
            mask_lo: usize,
            eq_lo: Vec<Fq4>,
            eq_hi: Vec<Fq4>,
            polys: CollapsedPoly4,
        }
        struct SplitPrgGroup<'c> {
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            rows: Vec<(usize, MatrixDomain, Option<CachedColView<'c>>, usize, RqNtt)>,
        }
        struct SplitDenseDesc<'a> {
            offset0: usize,
            offset1: usize,
            scale1: F,
            coeffs: &'a [Rq],
            a_ntt: RqNtt,
        }
        struct SplitTensorKey<'a> {
            g: &'a Rq4,
            rho_in: &'a [Fq4],
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            beta_ntt: [RqNtt; 4],
        }
        struct CollapsedSplitTensorDesc {
            offset0: usize,
            offset1: usize,
            len: usize,
            lo_bits: usize,
            mask_lo: usize,
            eq_lo: Vec<Fq4>,
            eq_hi: Vec<Fq4>,
            polys0: CollapsedPoly4,
            polys1: Option<CollapsedPoly4>,
        }

        let mut prg_terms: Vec<PrgDesc<'_>> = Vec::new();
        let mut dense_terms: Vec<DenseDesc<'_>> = Vec::new();
        let mut mle_keys: Vec<MleAccumKey<'_>> = Vec::new();
        let mut split_prg_groups: Vec<SplitPrgGroup<'_>> = Vec::new();
        let mut split_dense_terms: Vec<SplitDenseDesc<'_>> = Vec::new();
        let mut split_tensor_keys: Vec<SplitTensorKey<'_>> = Vec::new();
        let mut gadget_terms: Vec<(usize, &RowTerm)> = Vec::new();
        let mut ct_extra_terms: Vec<(Rq, &RowTerm)> = Vec::new();

        let num_rows = self.rows.len();

        for (r_idx, row) in self.rows.iter().enumerate() {
            let a_ntt_base = alpha_ntt[r_idx];
            for term in &row.terms {
                match term {
                    RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed64(*seed, *domain));
                            let cached = cache
                                .and_then(|c| c.get_col_major(*seed, *domain))
                                .map(CachedColView::from_u64);
                            prg_terms.push(PrgDesc {
                                key_idx,
                                domain: *domain,
                                cached,
                                row_idx: *row_idx,
                                offset: *offset,
                                len: *len,
                                a_ntt: a_ntt_base.scale(*scale),
                            });
                        }
                    }
                    RowTerm::PrgMatrixRowSplit {
                        seed,
                        domain,
                        row_idx,
                        offset0,
                        offset1,
                        len,
                        scale1,
                    } => {
                        if *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed64(*seed, *domain));
                            let cached = cache
                                .and_then(|c| c.get_col_major(*seed, *domain))
                                .map(CachedColView::from_u64);
                            if let Some(grp) = split_prg_groups.iter_mut().find(|g| {
                                g.offset0 == *offset0
                                    && g.offset1 == *offset1
                                    && g.len == *len
                                    && g.scale1 == *scale1
                            }) {
                                grp.rows.push((key_idx, *domain, cached, *row_idx, a_ntt_base));
                            } else {
                                split_prg_groups.push(SplitPrgGroup {
                                    offset0: *offset0,
                                    offset1: *offset1,
                                    len: *len,
                                    scale1: *scale1,
                                    rows: vec![(key_idx, *domain, cached, *row_idx, a_ntt_base)],
                                });
                            }
                        }
                    }
                    RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed256(*seed, *domain));
                            let cached = cache
                                .and_then(|c| c.get_col_major_256(seed, *domain))
                                .map(CachedColView::from_256);
                            prg_terms.push(PrgDesc {
                                key_idx,
                                domain: *domain,
                                cached,
                                row_idx: *row_idx,
                                offset: *offset,
                                len: *len,
                                a_ntt: a_ntt_base.scale(*scale),
                            });
                        }
                    }
                    RowTerm::PrgMatrixRowSplit256 {
                        seed,
                        domain,
                        row_idx,
                        offset0,
                        offset1,
                        len,
                        scale1,
                    } => {
                        if *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed256(*seed, *domain));
                            let cached = cache
                                .and_then(|c| c.get_col_major_256(seed, *domain))
                                .map(CachedColView::from_256);
                            if let Some(grp) = split_prg_groups.iter_mut().find(|g| {
                                g.offset0 == *offset0
                                    && g.offset1 == *offset1
                                    && g.len == *len
                                    && g.scale1 == *scale1
                            }) {
                                grp.rows.push((key_idx, *domain, cached, *row_idx, a_ntt_base));
                            } else {
                                split_prg_groups.push(SplitPrgGroup {
                                    offset0: *offset0,
                                    offset1: *offset1,
                                    len: *len,
                                    scale1: *scale1,
                                    rows: vec![(key_idx, *domain, cached, *row_idx, a_ntt_base)],
                                });
                            }
                        }
                    }
                    RowTerm::DenseScaled { offset, scale, coeffs } => {
                        if *scale != F::ZERO && !coeffs.is_empty() {
                            dense_terms.push(DenseDesc {
                                offset: *offset,
                                coeffs: coeffs.as_slice(),
                                a_ntt: a_ntt_base.scale(*scale),
                            });
                        }
                    }
                    RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                        if !coeffs.is_empty() {
                            split_dense_terms.push(SplitDenseDesc {
                                offset0: *offset0,
                                offset1: *offset1,
                                scale1: *scale1,
                                coeffs: coeffs.as_slice(),
                                a_ntt: a_ntt_base,
                            });
                        }
                    }
                    RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                        if *scale != F::ZERO {
                            let len = 1usize << rho_in.len();
                            let w_ntt = a_ntt_base.scale(*scale);
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                !grp.is_ct
                                    && grp.offset == *offset
                                    && grp.len == len
                                    && grp.rho_in == rho_in.as_slice()
                                    && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey {
                                    g,
                                    rho_in: rho_in.as_slice(),
                                    offset: *offset,
                                    len,
                                    is_ct: false,
                                    beta_ntt,
                                });
                            }
                        }
                    }
                    RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                        let len = 1usize << rho_in.len();
                        if let Some(grp) = split_tensor_keys.iter_mut().find(|grp| {
                            grp.offset0 == *offset0
                                && grp.offset1 == *offset1
                                && grp.len == len
                                && grp.scale1 == *scale1
                                && grp.rho_in == rho_in.as_slice()
                                && grp.g == g
                        }) {
                            add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &a_ntt_base);
                        } else {
                            let mut beta_ntt = [RqNtt::zero(); 4];
                            beta_ntt[*limb as usize] = a_ntt_base;
                            split_tensor_keys.push(SplitTensorKey {
                                g,
                                rho_in: rho_in.as_slice(),
                                offset0: *offset0,
                                offset1: *offset1,
                                len,
                                scale1: *scale1,
                                beta_ntt,
                            });
                        }
                    }
                    RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let w_ntt = a_ntt_base.scale(*scale);
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                !grp.is_ct
                                    && grp.offset == *offset
                                    && grp.len == *len
                                    && grp.rho_in == rho_in.as_slice()
                                    && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey {
                                    g,
                                    rho_in: rho_in.as_slice(),
                                    offset: *offset,
                                    len: *len,
                                    is_ct: false,
                                    beta_ntt,
                                });
                            }
                        }
                    }
                    RowTerm::GadgetWeighted { .. } | RowTerm::GadgetScalarWeighted { .. } => {
                        gadget_terms.push((r_idx, term));
                    }
                }
            }
        }

        // In FusedJl mode, collapse ct_rows MleEvalFq4 terms across all 3 lifts & 4 limbs into
        // single 4-Rq CollapsedMleDesc entries, and collect non-MLE ct_rows terms with their
        // combined ring weight `sum_k w_{k,i} * alpha[num_rows + k]`.
        if let LiftSource::FusedJl { ct_rows, ct_weights, .. } = lift_src {
            for (row_idx, ct_row) in ct_rows.iter().enumerate() {
                let mut gamma_rq: Option<Rq> = None;
                for term in &ct_row.terms {
                    if let RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } = term {
                        if *scale == F::ZERO || *len == 0 {
                            continue;
                        }
                        let mut w_ntt = RqNtt::zero();
                        for k in 0..JL_LIFTS {
                            let s = ct_weights[k][row_idx].mul(*scale);
                            if s != F::ZERO {
                                add_rq_ntt(&mut w_ntt, &alpha_ntt[num_rows + k].scale(s));
                            }
                        }
                        if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                            grp.is_ct
                                && grp.offset == *offset
                                && grp.len == *len
                                && grp.rho_in == rho_in.as_slice()
                                && grp.g == g
                        }) {
                            add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                        } else {
                            let mut beta_ntt = [RqNtt::zero(); 4];
                            beta_ntt[*limb as usize] = w_ntt;
                            mle_keys.push(MleAccumKey {
                                g,
                                rho_in: rho_in.as_slice(),
                                offset: *offset,
                                len: *len,
                                is_ct: true,
                                beta_ntt,
                            });
                        }
                    } else {
                        let g_rq = *gamma_rq.get_or_insert_with(|| {
                            let mut acc = Rq::zero();
                            for k in 0..JL_LIFTS {
                                let w = ct_weights[k][row_idx];
                                if w != F::ZERO {
                                    acc = acc.add(&scale_rq(&alpha[num_rows + k], w));
                                }
                            }
                            acc
                        });
                        if g_rq != Rq::zero() {
                            ct_extra_terms.push((g_rq, term));
                        }
                    }
                }
            }
        }

        let collapsed_mles: Vec<CollapsedMleDesc> = mle_keys
            .into_iter()
            .map(|grp| {
                let lo_bits = grp.rho_in.len() / 2;
                let mask_lo = (1usize << lo_bits) - 1;
                let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
                let p_arr = collapse_fq4_limb_polys(grp.g, &grp.beta_ntt);
                CollapsedMleDesc {
                    offset: grp.offset,
                    len: grp.len,
                    is_ct: grp.is_ct,
                    lo_bits,
                    mask_lo,
                    eq_lo,
                    eq_hi,
                    polys: CollapsedPoly4::from_rq_arr(&p_arr),
                }
            })
            .collect();

        let collapsed_split_tensors: Vec<CollapsedSplitTensorDesc> = split_tensor_keys
            .into_iter()
            .map(|grp| {
                let lo_bits = grp.rho_in.len() / 2;
                let mask_lo = (1usize << lo_bits) - 1;
                let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
                let p0_arr = collapse_fq4_limb_polys(grp.g, &grp.beta_ntt);
                let polys1 = if grp.scale1 != F::ZERO {
                    let p1_arr = std::array::from_fn(|c| scale_rq(&p0_arr[c], grp.scale1));
                    Some(CollapsedPoly4::from_rq_arr(&p1_arr))
                } else {
                    None
                };
                CollapsedSplitTensorDesc {
                    offset0: grp.offset0,
                    offset1: grp.offset1,
                    len: grp.len,
                    lo_bits,
                    mask_lo,
                    eq_lo,
                    eq_hi,
                    polys0: CollapsedPoly4::from_rq_arr(&p0_arr),
                    polys1,
                }
            })
            .collect();

        let mut phi_uninit = crate::pool::alloc_uninit_vec::<Rq>(self.num_vars);
        #[cfg(target_arch = "x86_64")]
        let x86_tower_lift: Option<Vec<[RqNtt; JL_LIFTS]>> = if !legacy
            && self.num_vars >= 4 * jl::JL_TOWER_BLOCK
            && l0_kernels::avx2_l0_opt_enabled()
        {
            if let LiftSource::FusedJl { expander: FusedLifts::Tower(tb), .. } = lift_src {
                let b_len = self.num_vars.min(jl::JL_TOWER_BLOCK);
                let lift_workers = threads.max(1).min(b_len.div_ceil(128).max(1));
                let rq_mul = |a: &RqNtt, b: &RqNtt| {
                    l0_kernels::mac_slices_ntt(core::slice::from_ref(a), core::slice::from_ref(b))
                };
                let v = if lift_workers <= 1 || b_len < 256 {
                    (0..b_len)
                        .map(|bj| {
                            std::array::from_fn(|k| {
                                rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                            })
                        })
                        .collect()
                } else {
                    crate::pool::par_map_range(lift_workers, b_len, |lo, hi| {
                        (lo..hi)
                            .map(|bj| {
                                std::array::from_fn(|k| {
                                    rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                };
                Some(v)
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let a64_tower_lift: Option<Vec<[RqNtt; JL_LIFTS]>> = if !legacy
            && self.num_vars >= 4 * jl::JL_TOWER_BLOCK
            && l0_kernels::a64_l0_tower_comb3()
            && l0_kernels::a64_l0_poly4() != l0_kernels::A64L0Poly4::Scalar
        {
            if let LiftSource::FusedJl { expander: FusedLifts::Tower(tb), .. } = lift_src {
                let b_len = self.num_vars.min(jl::JL_TOWER_BLOCK);
                let lift_workers = threads.max(1).min(b_len.div_ceil(128).max(1));
                let rq_mul = |a: &RqNtt, b: &RqNtt| {
                    l0_kernels::mac_slices_ntt(core::slice::from_ref(a), core::slice::from_ref(b))
                };
                let v = if lift_workers <= 1 || b_len < 256 {
                    (0..b_len)
                        .map(|bj| {
                            std::array::from_fn(|k| {
                                rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                            })
                        })
                        .collect()
                } else {
                    crate::pool::par_map_range(lift_workers, b_len, |lo, hi| {
                        (lo..hi)
                            .map(|bj| {
                                std::array::from_fn(|k| {
                                    rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                };
                Some(v)
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let a64_prepped = if !legacy && l0_kernels::a64_l0_use_prepped_u22() {
            use l0_kernels::neon_u22::PreppedNttU22;
            let prg_p: Vec<PreppedNttU22> =
                prg_terms.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let dense_p: Vec<PreppedNttU22> =
                dense_terms.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let extra_p: Vec<PreppedNttU22> =
                extra.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let lift_p: [PreppedNttU22; JL_LIFTS] =
                std::array::from_fn(|k| PreppedNttU22::from_ntt(&alpha_ntt[num_rows + k]));
            let tower_p: Vec<[PreppedNttU22; JL_LIFTS]> = if a64_tower_lift.is_none() {
                tower_ag
                    .iter()
                    .map(|ag| std::array::from_fn(|k| PreppedNttU22::from_ntt(&ag[k])))
                    .collect()
            } else {
                Vec::new()
            };
            Some((prg_p, dense_p, extra_p, lift_p, tower_p))
        } else {
            None
        };
        #[cfg(target_arch = "x86_64")]
        let x86_prepped = if !legacy && l0_kernels::avx2_l0_opt_enabled() {
            use l0_kernels::x86_avx2::PreppedNttAvx2;
            let prg_p: Vec<PreppedNttAvx2> =
                prg_terms.iter().map(|t| PreppedNttAvx2::from_ntt(&t.a_ntt)).collect();
            let dense_p: Vec<PreppedNttAvx2> =
                dense_terms.iter().map(|t| PreppedNttAvx2::from_ntt(&t.a_ntt)).collect();
            let extra_p: Vec<PreppedNttAvx2> =
                extra.iter().map(|t| PreppedNttAvx2::from_ntt(&t.a_ntt)).collect();
            let lift_p: [PreppedNttAvx2; JL_LIFTS] =
                std::array::from_fn(|k| PreppedNttAvx2::from_ntt(&alpha_ntt[num_rows + k]));
            let tower_p: Vec<[PreppedNttAvx2; JL_LIFTS]> = if x86_tower_lift.is_none() {
                tower_ag
                    .iter()
                    .map(|ag| std::array::from_fn(|k| PreppedNttAvx2::from_ntt(&ag[k])))
                    .collect()
            } else {
                Vec::new()
            };
            Some((prg_p, dense_p, extra_p, lift_p, tower_p))
        } else {
            None
        };
        let setup_s = t_setup.elapsed().as_secs_f64();
        let workers = threads.max(1).min(self.num_vars.max(1));

        let want_t = out_timings.is_some();
        let p1_map_ns = AtomicU64::new(0);
        let p1_ct_ns = AtomicU64::new(0);
        let p1_agg_ns = AtomicU64::new(0);
        let t_p1 = Instant::now();

        // Pass 1: Column-parallel NTT accumulation for PrgMatrixRow, DenseScaled, lifts,
        // and collapsed non-split TensorEvalFq4 / MleEvalFq4 (one INTT per column).
        const FUSED_BLOCK: usize = 32;
        let run_col_slice = |col_lo: usize,
                             phi_slice: &mut [core::mem::MaybeUninit<Rq>],
                             scratch_opt: &mut Option<Box<jl::ThreeLiftScratch>>,
                             a_buf: &mut Vec<RqNtt>,
                             b_buf: &mut Vec<RqNtt>| {
            let col_hi = col_lo + phi_slice.len();
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if !legacy && (a64_prepped.is_some() || a64_tower_lift.is_some()) {
                let act_prg: Vec<(usize, &PrgDesc<'_>)> = prg_terms
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < col_hi && t.offset + t.len > col_lo)
                    .collect();
                let act_dense: Vec<(usize, &DenseDesc<'_>)> = dense_terms
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                    .collect();
                let act_extra: Vec<(usize, &ExtraNttTerm<'_>)> = extra
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                    .collect();
                let mut h_refs: Vec<(&RqNtt, &l0_kernels::neon_u22::PreppedNttU22, &RqNtt)> =
                    Vec::with_capacity(act_extra.len() + act_prg.len() + JL_LIFTS);
                let mut h_owned: Vec<(&RqNtt, &l0_kernels::neon_u22::PreppedNttU22, RqNtt)> =
                    Vec::with_capacity(act_prg.len() + act_dense.len() + JL_LIFTS);
                let mut u_refs: Vec<(&RqNtt, &RqNtt)> =
                    Vec::with_capacity(act_extra.len() + act_prg.len() + JL_LIFTS);
                let mut u_owned: Vec<(&RqNtt, RqNtt)> =
                    Vec::with_capacity(act_prg.len() + act_dense.len() + JL_LIFTS);

                match lift_src {
                    LiftSource::FusedJl { expander, .. } => {
                        let scratch =
                            scratch_opt.get_or_insert_with(jl::ThreeLiftScratch::new_boxed);
                        let mut jl_buf = [[Rq::zero(); FUSED_BLOCK]; JL_LIFTS];
                        let mut loc_map_ns = 0u64;
                        let mut loc_ct_ns = 0u64;
                        let mut loc_agg_ns = 0u64;

                        let mut off = 0usize;
                        while off < phi_slice.len() {
                            let blen = (phi_slice.len() - off).min(FUSED_BLOCK);
                            let col_base = col_lo + off;
                            let col_end = col_base + blen;

                            let t0 = if want_t { Some(Instant::now()) } else { None };
                            if let FusedLifts::Dense(expander) = expander {
                                let [j0, j1, j2] = &mut jl_buf;
                                expander.fill_slice(
                                    col_base,
                                    &mut j0[..blen],
                                    &mut j1[..blen],
                                    &mut j2[..blen],
                                    scratch,
                                );
                            }
                            let t1 = if want_t { Some(Instant::now()) } else { None };

                            for u in 0..blen {
                                let col = col_base + u;
                                if let Some((ref prg_p, ref dense_p, ref extra_p, ref lift_p, ref tower_p)) = a64_prepped {
                                    h_refs.clear();
                                    h_owned.clear();
                                    for &(idx, t) in &act_prg {
                                        if col >= t.offset && col < t.offset + t.len {
                                            let local_col = col - t.offset;
                                            if let Some(ntt) =
                                                t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                            {
                                                h_refs.push((&t.a_ntt, &prg_p[idx], ntt));
                                            } else {
                                                let mut elt = RqNtt::zero();
                                                t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, local_col, &mut elt);
                                                h_owned.push((&t.a_ntt, &prg_p[idx], elt));
                                            }
                                        }
                                    }
                                    for &(idx, t) in &act_dense {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            h_owned.push((
                                                &t.a_ntt,
                                                &dense_p[idx],
                                                l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                            ));
                                        }
                                    }
                                    for &(idx, t) in &act_extra {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            h_refs.push((&t.a_ntt, &extra_p[idx], &t.coeffs[col - t.offset]));
                                        }
                                    }
                                    match expander {
                                        FusedLifts::Dense(_) => {
                                            for k in 0..JL_LIFTS {
                                                h_owned.push((
                                                    &alpha_ntt[num_rows + k],
                                                    &lift_p[k],
                                                    l0_kernels::rq_forward(&jl_buf[k][u]),
                                                ));
                                            }
                                            phi_slice[off + u].write(l0_kernels::mac_hybrid_rq(&h_refs, &h_owned));
                                        }
                                        FusedLifts::Tower(tb) => {
                                            let (blk, j) = (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                            if let Some(ref a_lift) = a64_tower_lift {
                                                let g = [
                                                    tb.gammas[0][blk].0,
                                                    tb.gammas[1][blk].0,
                                                    tb.gammas[2][blk].0,
                                                ];
                                                let ntt_val = if h_refs.is_empty() && h_owned.is_empty() {
                                                    // SAFETY: NEON is baseline on little-endian `aarch64`.
                                                    unsafe { l0_kernels::neon::comb3_rq_ntt_neon(g, &a_lift[j]) }
                                                } else {
                                                    let mut base = l0_kernels::mac_hybrid_ntt(&h_refs, &h_owned);
                                                    // SAFETY: NEON is baseline on little-endian `aarch64`.
                                                    unsafe { l0_kernels::neon::mac3_rq_ntt_neon(&mut base.0, g, &a_lift[j]) };
                                                    base
                                                };
                                                phi_slice[off + u].write(l0_kernels::rq_inverse(&ntt_val));
                                            } else {
                                                for k in 0..JL_LIFTS {
                                                    h_refs.push((&tower_ag[blk][k], &tower_p[blk][k], &tb.block_ntt[k][j]));
                                                }
                                                phi_slice[off + u].write(l0_kernels::mac_hybrid_rq(&h_refs, &h_owned));
                                            }
                                        }
                                    }
                                } else {
                                    // `a64_tower_lift` active without `a64_prepped` (e.g. `ZKD_A64_L0_MAC=kara_reg`).
                                    let FusedLifts::Tower(tb) = expander else { unreachable!() };
                                    let a_lift = a64_tower_lift.as_ref().unwrap();
                                    u_refs.clear();
                                    u_owned.clear();
                                    for &(_, t) in &act_prg {
                                        if col >= t.offset && col < t.offset + t.len {
                                            let local_col = col - t.offset;
                                            if let Some(ntt) =
                                                t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                            {
                                                u_refs.push((&t.a_ntt, ntt));
                                            } else {
                                                let mut elt = RqNtt::zero();
                                                t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, local_col, &mut elt);
                                                u_owned.push((&t.a_ntt, elt));
                                            }
                                        }
                                    }
                                    for &(_, t) in &act_dense {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            u_owned.push((
                                                &t.a_ntt,
                                                l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                            ));
                                        }
                                    }
                                    for &(_, t) in &act_extra {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            u_refs.push((&t.a_ntt, &t.coeffs[col - t.offset]));
                                        }
                                    }
                                    let (blk, j) = (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                    let g = [
                                        tb.gammas[0][blk].0,
                                        tb.gammas[1][blk].0,
                                        tb.gammas[2][blk].0,
                                    ];
                                    let ntt_val = if u_refs.is_empty() && u_owned.is_empty() {
                                        unsafe { l0_kernels::neon::comb3_rq_ntt_neon(g, &a_lift[j]) }
                                    } else {
                                        let mut base = l0_kernels::mac_refs_and_owned_ntt(&u_refs, &u_owned);
                                        unsafe { l0_kernels::neon::mac3_rq_ntt_neon(&mut base.0, g, &a_lift[j]) };
                                        base
                                    };
                                    phi_slice[off + u].write(l0_kernels::rq_inverse(&ntt_val));
                                }
                            }
                            let t2 = if want_t { Some(Instant::now()) } else { None };

                            // SAFETY: All `blen` slots in `phi_slice[off..off + blen]` were just written.
                            let blk_init: &mut [Rq] = unsafe {
                                core::slice::from_raw_parts_mut(
                                    phi_slice.as_mut_ptr().add(off) as *mut Rq,
                                    blen,
                                )
                            };
                            for t in &collapsed_mles {
                                let start = col_base.max(t.offset);
                                let end = col_end.min(t.offset + t.len);
                                if start < end {
                                    let t_m0 = if want_t && !t.is_ct { Some(Instant::now()) } else { None };
                                    t.polys.accumulate_range(
                                        &t.eq_lo,
                                        &t.eq_hi,
                                        t.lo_bits,
                                        t.mask_lo,
                                        start - t.offset,
                                        &mut blk_init[(start - col_base)..(end - col_base)],
                                    );
                                    if let Some(tm) = t_m0 {
                                        let d = tm.elapsed().as_nanos() as u64;
                                        loc_agg_ns += d;
                                        loc_ct_ns = loc_ct_ns.saturating_sub(d);
                                    }
                                }
                            }
                            if let (Some(a), Some(b), Some(c)) = (t0, t1, t2) {
                                let d_end = Instant::now();
                                loc_map_ns += b.duration_since(a).as_nanos() as u64;
                                loc_agg_ns += c.duration_since(b).as_nanos() as u64;
                                loc_ct_ns += d_end.duration_since(c).as_nanos() as u64;
                            }
                            off += blen;
                        }
                        if want_t {
                            p1_map_ns.fetch_add(loc_map_ns, Ordering::Relaxed);
                            p1_agg_ns.fetch_add(loc_agg_ns, Ordering::Relaxed);
                            p1_ct_ns.fetch_add(loc_ct_ns, Ordering::Relaxed);
                        }
                        return;
                    }
                    LiftSource::Rq(lifts_phi) => {
                        let (ref prg_p, ref dense_p, _, ref lift_p, _) = *a64_prepped.as_ref().unwrap();
                        for (off, dst) in phi_slice.iter_mut().enumerate() {
                            let col = col_lo + off;
                            h_refs.clear();
                            h_owned.clear();
                            for &(idx, t) in &act_prg {
                                if col >= t.offset && col < t.offset + t.len {
                                    let local_col = col - t.offset;
                                    if let Some(ntt) =
                                        t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                    {
                                        h_refs.push((&t.a_ntt, &prg_p[idx], ntt));
                                    } else {
                                        let mut elt = RqNtt::zero();
                                        t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, local_col, &mut elt);
                                        h_owned.push((&t.a_ntt, &prg_p[idx], elt));
                                    }
                                }
                            }
                            for &(idx, t) in &act_dense {
                                if col >= t.offset && col < t.offset + t.coeffs.len() {
                                    h_owned.push((
                                        &t.a_ntt,
                                        &dense_p[idx],
                                        l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                    ));
                                }
                            }
                            for k in 0..JL_LIFTS {
                                h_owned.push((
                                    &alpha_ntt[num_rows + k],
                                    &lift_p[k],
                                    l0_kernels::rq_forward(&lifts_phi[k][col]),
                                ));
                            }
                            dst.write(l0_kernels::mac_hybrid_rq(&h_refs, &h_owned));
                        }
                    }
                    LiftSource::Ntt(lifts_ntt) => {
                        let (ref prg_p, ref dense_p, _, ref lift_p, _) = *a64_prepped.as_ref().unwrap();
                        for (off, dst) in phi_slice.iter_mut().enumerate() {
                            let col = col_lo + off;
                            h_refs.clear();
                            h_owned.clear();
                            for &(idx, t) in &act_prg {
                                if col >= t.offset && col < t.offset + t.len {
                                    let local_col = col - t.offset;
                                    if let Some(ntt) =
                                        t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                    {
                                        h_refs.push((&t.a_ntt, &prg_p[idx], ntt));
                                    } else {
                                        let mut elt = RqNtt::zero();
                                        t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, local_col, &mut elt);
                                        h_owned.push((&t.a_ntt, &prg_p[idx], elt));
                                    }
                                }
                            }
                            for &(idx, t) in &act_dense {
                                if col >= t.offset && col < t.offset + t.coeffs.len() {
                                    h_owned.push((
                                        &t.a_ntt,
                                        &dense_p[idx],
                                        l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                    ));
                                }
                            }
                            for k in 0..JL_LIFTS {
                                h_refs.push((&alpha_ntt[num_rows + k], &lift_p[k], &lifts_ntt[k][col]));
                            }
                            dst.write(l0_kernels::mac_hybrid_rq(&h_refs, &h_owned));
                        }
                    }
                }
                let phi_init: &mut [Rq] = unsafe {
                    core::slice::from_raw_parts_mut(
                        phi_slice.as_mut_ptr() as *mut Rq,
                        phi_slice.len(),
                    )
                };
                for t in &collapsed_mles {
                    let start = col_lo.max(t.offset);
                    let end = col_hi.min(t.offset + t.len);
                    if start < end {
                        t.polys.accumulate_range(
                            &t.eq_lo,
                            &t.eq_hi,
                            t.lo_bits,
                            t.mask_lo,
                            start - t.offset,
                            &mut phi_init[(start - col_lo)..(end - col_lo)],
                        );
                    }
                }
                return;
            }
            let active_prg: Vec<(usize, &PrgDesc<'_>)> = prg_terms
                .iter()
                .enumerate()
                .filter(|(_, t)| t.offset < col_hi && t.offset + t.len > col_lo)
                .collect();
            let active_dense: Vec<(usize, &DenseDesc<'_>)> = dense_terms
                .iter()
                .enumerate()
                .filter(|(_, t)| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                .collect();
            let active_extra: Vec<(usize, &ExtraNttTerm<'_>)> = extra
                .iter()
                .enumerate()
                .filter(|(_, t)| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                .collect();
            let mut refs_buf: Vec<(&RqNtt, &RqNtt)> =
                Vec::with_capacity(active_extra.len() + active_prg.len() + JL_LIFTS);
            let mut owned_buf: Vec<(&RqNtt, RqNtt)> =
                Vec::with_capacity(active_prg.len() + active_dense.len() + JL_LIFTS);
            #[cfg(target_arch = "x86_64")]
            let mut prep_refs_x86: Vec<(&l0_kernels::x86_avx2::PreppedNttAvx2, &RqNtt)> =
                if x86_prepped.is_some() {
                    Vec::with_capacity(active_extra.len() + active_prg.len() + JL_LIFTS)
                } else {
                    Vec::new()
                };
            #[cfg(target_arch = "x86_64")]
            let mut prep_owned_x86: Vec<(&l0_kernels::x86_avx2::PreppedNttAvx2, RqNtt)> =
                if x86_prepped.is_some() {
                    Vec::with_capacity(active_prg.len() + active_dense.len() + JL_LIFTS)
                } else {
                    Vec::new()
                };

            match lift_src {
                LiftSource::FusedJl { expander, .. } => {
                    let scratch =
                        scratch_opt.get_or_insert_with(jl::ThreeLiftScratch::new_boxed);
                    let mut jl_buf = [[Rq::zero(); FUSED_BLOCK]; JL_LIFTS];
                    let mut loc_map_ns = 0u64;
                    let mut loc_ct_ns = 0u64;
                    let mut loc_agg_ns = 0u64;

                    let mut off = 0usize;
                    while off < phi_slice.len() {
                        let blen = (phi_slice.len() - off).min(FUSED_BLOCK);
                        let col_base = col_lo + off;
                        let col_end = col_base + blen;

                        let t0 = if want_t { Some(Instant::now()) } else { None };
                        if let FusedLifts::Dense(expander) = expander {
                            let [j0, j1, j2] = &mut jl_buf;
                            expander.fill_slice(
                                col_base,
                                &mut j0[..blen],
                                &mut j1[..blen],
                                &mut j2[..blen],
                                scratch,
                            );
                        }
                        let t1 = if want_t { Some(Instant::now()) } else { None };

                        for u in 0..blen {
                            let col = col_base + u;
                            if !legacy {
                                #[cfg(target_arch = "x86_64")]
                                if let Some((
                                    ref prg_p,
                                    ref dense_p,
                                    ref extra_p,
                                    ref lift_p,
                                    ref tower_p,
                                )) = x86_prepped
                                {
                                    prep_refs_x86.clear();
                                    prep_owned_x86.clear();
                                    for &(idx, t) in &active_prg {
                                        if col >= t.offset && col < t.offset + t.len {
                                            let local_col = col - t.offset;
                                            if let Some(ntt) =
                                                t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                            {
                                                prep_refs_x86.push((&prg_p[idx], ntt));
                                            } else {
                                                prep_owned_x86.push((
                                                    &prg_p[idx],
                                                    t.domain.expand_ntt(
                                                        &prg_keys[t.key_idx],
                                                        t.row_idx,
                                                        local_col,
                                                    ),
                                                ));
                                            }
                                        }
                                    }
                                    for &(idx, t) in &active_dense {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            prep_owned_x86.push((
                                                &dense_p[idx],
                                                l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                            ));
                                        }
                                    }
                                    for &(idx, t) in &active_extra {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            prep_refs_x86.push((
                                                &extra_p[idx],
                                                &t.coeffs[col - t.offset],
                                            ));
                                        }
                                    }
                                    let ntt_val = match expander {
                                        FusedLifts::Dense(_) => {
                                            for k in 0..JL_LIFTS {
                                                prep_owned_x86.push((
                                                    &lift_p[k],
                                                    l0_kernels::rq_forward(&jl_buf[k][u]),
                                                ));
                                            }
                                            // SAFETY: `x86_prepped` verified AVX2 support.
                                            unsafe {
                                                l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(
                                                    &prep_refs_x86,
                                                    &prep_owned_x86,
                                                )
                                            }
                                        }
                                        FusedLifts::Tower(tb) => {
                                            let (blk, j) =
                                                (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                            if let Some(ref a_lift) = x86_tower_lift {
                                                let g = [
                                                    tb.gammas[0][blk].0,
                                                    tb.gammas[1][blk].0,
                                                    tb.gammas[2][blk].0,
                                                ];
                                                if prep_refs_x86.is_empty()
                                                    && prep_owned_x86.is_empty()
                                                {
                                                    // SAFETY: `x86_tower_lift` verified AVX2 support.
                                                    unsafe {
                                                        l0_kernels::x86_avx2::comb3_rq_ntt_avx2(
                                                            g, &a_lift[j],
                                                        )
                                                    }
                                                } else {
                                                    // SAFETY: `x86_prepped` verified AVX2 support.
                                                    let mut base = unsafe {
                                                        l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(
                                                            &prep_refs_x86,
                                                            &prep_owned_x86,
                                                        )
                                                    };
                                                    // SAFETY: `x86_tower_lift` verified AVX2 support.
                                                    unsafe {
                                                        l0_kernels::x86_avx2::mac3_rq_ntt_avx2(
                                                            &mut base.0,
                                                            g,
                                                            &a_lift[j],
                                                        );
                                                    }
                                                    base
                                                }
                                            } else {
                                                for k in 0..JL_LIFTS {
                                                    prep_refs_x86.push((
                                                        &tower_p[blk][k],
                                                        &tb.block_ntt[k][j],
                                                    ));
                                                }
                                                // SAFETY: `x86_prepped` verified AVX2 support.
                                                unsafe {
                                                    l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(
                                                        &prep_refs_x86,
                                                        &prep_owned_x86,
                                                    )
                                                }
                                            }
                                        }
                                    };
                                    phi_slice[off + u].write(l0_kernels::rq_inverse(&ntt_val));
                                    continue;
                                }
                                refs_buf.clear();
                                owned_buf.clear();
                                for &(_, t) in &active_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        let local_col = col - t.offset;
                                        if let Some(ntt) =
                                            t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                        {
                                            refs_buf.push((&t.a_ntt, ntt));
                                        } else {
                                            owned_buf.push((
                                                &t.a_ntt,
                                                t.domain.expand_ntt(
                                                    &prg_keys[t.key_idx],
                                                    t.row_idx,
                                                    local_col,
                                                ),
                                            ));
                                        }
                                    }
                                }
                                for &(_, t) in &active_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for &(_, t) in &active_extra {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        refs_buf.push((&t.a_ntt, &t.coeffs[col - t.offset]));
                                    }
                                }
                                match expander {
                                    FusedLifts::Dense(_) => {
                                        for k in 0..JL_LIFTS {
                                            owned_buf.push((
                                                &alpha_ntt[num_rows + k],
                                                l0_kernels::rq_forward(&jl_buf[k][u]),
                                            ));
                                        }
                                    }
                                    FusedLifts::Tower(tb) => {
                                        let (blk, j) =
                                            (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                        #[cfg(target_arch = "x86_64")]
                                        if let Some(ref a_lift) = x86_tower_lift {
                                            let g = [
                                                tb.gammas[0][blk].0,
                                                tb.gammas[1][blk].0,
                                                tb.gammas[2][blk].0,
                                            ];
                                            let ntt_val = if refs_buf.is_empty() && owned_buf.is_empty() {
                                                // SAFETY: `x86_tower_lift` verified AVX2 support.
                                                unsafe {
                                                    l0_kernels::x86_avx2::comb3_rq_ntt_avx2(g, &a_lift[j])
                                                }
                                            } else {
                                                let mut base = l0_kernels::mac_refs_and_owned_ntt(
                                                    &refs_buf, &owned_buf,
                                                );
                                                // SAFETY: `x86_tower_lift` verified AVX2 support.
                                                unsafe {
                                                    l0_kernels::x86_avx2::mac3_rq_ntt_avx2(
                                                        &mut base.0,
                                                        g,
                                                        &a_lift[j],
                                                    );
                                                }
                                                base
                                            };
                                            phi_slice[off + u].write(l0_kernels::rq_inverse(&ntt_val));
                                            continue;
                                        }
                                        for k in 0..JL_LIFTS {
                                            refs_buf.push((&tower_ag[blk][k], &tb.block_ntt[k][j]));
                                        }
                                    }
                                }
                                phi_slice[off + u]
                                    .write(l0_kernels::mac_refs_and_owned_rq(&refs_buf, &owned_buf));
                                continue;
                            }
                            let mut acc = RqNttAcc::new();
                            a_buf.clear();
                            b_buf.clear();
                            for &(_, t) in &active_prg {
                                if col >= t.offset && col < t.offset + t.len {
                                    let local_col = col - t.offset;
                                    a_buf.push(t.a_ntt);
                                    if let Some(ntt) =
                                        t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                    {
                                        b_buf.push(*ntt);
                                    } else {
                                        b_buf.push(t.domain.expand_ntt(
                                            &prg_keys[t.key_idx],
                                            t.row_idx,
                                            local_col,
                                        ));
                                    }
                                }
                            }
                            for &(_, t) in &active_dense {
                                if col >= t.offset && col < t.offset + t.coeffs.len() {
                                    a_buf.push(t.a_ntt);
                                    b_buf.push(RqNtt::forward(&t.coeffs[col - t.offset]));
                                }
                            }
                            for &(_, t) in &active_extra {
                                if col >= t.offset && col < t.offset + t.coeffs.len() {
                                    a_buf.push(t.a_ntt);
                                    b_buf.push(t.coeffs[col - t.offset]);
                                }
                            }
                            match expander {
                                FusedLifts::Dense(_) => {
                                    for k in 0..JL_LIFTS {
                                        a_buf.push(alpha_ntt[num_rows + k]);
                                        b_buf.push(RqNtt::forward(&jl_buf[k][u]));
                                    }
                                }
                                FusedLifts::Tower(tb) => {
                                    let (blk, j) = (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                    for k in 0..JL_LIFTS {
                                        a_buf.push(tower_ag[blk][k]);
                                        b_buf.push(tb.block_ntt[k][j]);
                                    }
                                }
                            }
                            acc.mac_slice(a_buf, b_buf);
                            phi_slice[off + u].write(acc.finish_rq());
                        }
                        let t2 = if want_t { Some(Instant::now()) } else { None };

                        // SAFETY: All `blen` slots in `phi_slice[off..off + blen]` were just written.
                        let blk_init: &mut [Rq] = unsafe {
                            core::slice::from_raw_parts_mut(
                                phi_slice.as_mut_ptr().add(off) as *mut Rq,
                                blen,
                            )
                        };
                        for t in &collapsed_mles {
                            let start = col_base.max(t.offset);
                            let end = col_end.min(t.offset + t.len);
                            if start < end {
                                let t_m0 = if want_t && !t.is_ct { Some(Instant::now()) } else { None };
                                t.polys.accumulate_range(
                                    &t.eq_lo,
                                    &t.eq_hi,
                                    t.lo_bits,
                                    t.mask_lo,
                                    start - t.offset,
                                    &mut blk_init[(start - col_base)..(end - col_base)],
                                );
                                if let Some(tm) = t_m0 {
                                    let d = tm.elapsed().as_nanos() as u64;
                                    loc_agg_ns += d;
                                    loc_ct_ns = loc_ct_ns.saturating_sub(d);
                                }
                            }
                        }
                        if let (Some(a), Some(b), Some(c)) = (t0, t1, t2) {
                            let d_end = Instant::now();
                            loc_map_ns += b.duration_since(a).as_nanos() as u64;
                            loc_agg_ns += c.duration_since(b).as_nanos() as u64;
                            loc_ct_ns += d_end.duration_since(c).as_nanos() as u64;
                        }
                        off += blen;
                    }
                    if want_t {
                        p1_map_ns.fetch_add(loc_map_ns, Ordering::Relaxed);
                        p1_agg_ns.fetch_add(loc_agg_ns, Ordering::Relaxed);
                        p1_ct_ns.fetch_add(loc_ct_ns, Ordering::Relaxed);
                    }
                }
                LiftSource::Rq(lifts_phi) => {
                    for (off, dst) in phi_slice.iter_mut().enumerate() {
                        let col = col_lo + off;
                        if !legacy {
                            #[cfg(target_arch = "x86_64")]
                            if let Some((ref prg_p, ref dense_p, _, ref lift_p, _)) = x86_prepped {
                                prep_refs_x86.clear();
                                prep_owned_x86.clear();
                                for &(idx, t) in &active_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        let local_col = col - t.offset;
                                        if let Some(ntt) =
                                            t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                        {
                                            prep_refs_x86.push((&prg_p[idx], ntt));
                                        } else {
                                            prep_owned_x86.push((
                                                &prg_p[idx],
                                                t.domain.expand_ntt(
                                                    &prg_keys[t.key_idx],
                                                    t.row_idx,
                                                    local_col,
                                                ),
                                            ));
                                        }
                                    }
                                }
                                for &(idx, t) in &active_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        prep_owned_x86.push((
                                            &dense_p[idx],
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for k in 0..JL_LIFTS {
                                    prep_owned_x86.push((
                                        &lift_p[k],
                                        l0_kernels::rq_forward(&lifts_phi[k][col]),
                                    ));
                                }
                                // SAFETY: `x86_prepped` verified AVX2 support.
                                let ntt_val = unsafe {
                                    l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(
                                        &prep_refs_x86,
                                        &prep_owned_x86,
                                    )
                                };
                                dst.write(l0_kernels::rq_inverse(&ntt_val));
                                continue;
                            }
                            refs_buf.clear();
                            owned_buf.clear();
                            for &(_, t) in &active_prg {
                                if col >= t.offset && col < t.offset + t.len {
                                    let local_col = col - t.offset;
                                    if let Some(ntt) =
                                        t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                    {
                                        refs_buf.push((&t.a_ntt, ntt));
                                    } else {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            t.domain.expand_ntt(
                                                &prg_keys[t.key_idx],
                                                t.row_idx,
                                                local_col,
                                            ),
                                        ));
                                    }
                                }
                            }
                            for &(_, t) in &active_dense {
                                if col >= t.offset && col < t.offset + t.coeffs.len() {
                                    owned_buf.push((
                                        &t.a_ntt,
                                        l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                    ));
                                }
                            }
                            for k in 0..JL_LIFTS {
                                owned_buf.push((
                                    &alpha_ntt[num_rows + k],
                                    l0_kernels::rq_forward(&lifts_phi[k][col]),
                                ));
                            }
                            dst.write(l0_kernels::mac_refs_and_owned_rq(&refs_buf, &owned_buf));
                            continue;
                        }
                        let mut acc = RqNttAcc::new();
                        a_buf.clear();
                        b_buf.clear();
                        for &(_, t) in &active_prg {
                            if col >= t.offset && col < t.offset + t.len {
                                let local_col = col - t.offset;
                                a_buf.push(t.a_ntt);
                                if let Some(ntt) =
                                    t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                {
                                    b_buf.push(*ntt);
                                } else {
                                    b_buf.push(t.domain.expand_ntt(
                                        &prg_keys[t.key_idx],
                                        t.row_idx,
                                        local_col,
                                    ));
                                }
                            }
                        }
                        for &(_, t) in &active_dense {
                            if col >= t.offset && col < t.offset + t.coeffs.len() {
                                a_buf.push(t.a_ntt);
                                b_buf.push(RqNtt::forward(&t.coeffs[col - t.offset]));
                            }
                        }
                        for k in 0..JL_LIFTS {
                            a_buf.push(alpha_ntt[num_rows + k]);
                            b_buf.push(RqNtt::forward(&lifts_phi[k][col]));
                        }
                        acc.mac_slice(a_buf, b_buf);
                        dst.write(acc.finish_rq());
                    }
                    // SAFETY: Every element of `phi_slice` was written by the loop above.
                    let phi_init: &mut [Rq] = unsafe {
                        core::slice::from_raw_parts_mut(
                            phi_slice.as_mut_ptr() as *mut Rq,
                            phi_slice.len(),
                        )
                    };
                    for t in &collapsed_mles {
                        let start = col_lo.max(t.offset);
                        let end = col_hi.min(t.offset + t.len);
                        if start < end {
                            t.polys.accumulate_range(
                                &t.eq_lo,
                                &t.eq_hi,
                                t.lo_bits,
                                t.mask_lo,
                                start - t.offset,
                                &mut phi_init[(start - col_lo)..(end - col_lo)],
                            );
                        }
                    }
                }
                LiftSource::Ntt(lifts_ntt) => {
                    for (off, dst) in phi_slice.iter_mut().enumerate() {
                        let col = col_lo + off;
                        if !legacy {
                            #[cfg(target_arch = "x86_64")]
                            if let Some((ref prg_p, ref dense_p, _, ref lift_p, _)) = x86_prepped {
                                prep_refs_x86.clear();
                                prep_owned_x86.clear();
                                for &(idx, t) in &active_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        let local_col = col - t.offset;
                                        if let Some(ntt) =
                                            t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                        {
                                            prep_refs_x86.push((&prg_p[idx], ntt));
                                        } else {
                                            prep_owned_x86.push((
                                                &prg_p[idx],
                                                t.domain.expand_ntt(
                                                    &prg_keys[t.key_idx],
                                                    t.row_idx,
                                                    local_col,
                                                ),
                                            ));
                                        }
                                    }
                                }
                                for &(idx, t) in &active_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        prep_owned_x86.push((
                                            &dense_p[idx],
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for k in 0..JL_LIFTS {
                                    prep_refs_x86.push((&lift_p[k], &lifts_ntt[k][col]));
                                }
                                // SAFETY: `x86_prepped` verified AVX2 support.
                                let ntt_val = unsafe {
                                    l0_kernels::x86_avx2::mac_prepped_refs_owned_avx2(
                                        &prep_refs_x86,
                                        &prep_owned_x86,
                                    )
                                };
                                dst.write(l0_kernels::rq_inverse(&ntt_val));
                                continue;
                            }
                            refs_buf.clear();
                            owned_buf.clear();
                            for &(_, t) in &active_prg {
                                if col >= t.offset && col < t.offset + t.len {
                                    let local_col = col - t.offset;
                                    if let Some(ntt) =
                                        t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                    {
                                        refs_buf.push((&t.a_ntt, ntt));
                                    } else {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            t.domain.expand_ntt(
                                                &prg_keys[t.key_idx],
                                                t.row_idx,
                                                local_col,
                                            ),
                                        ));
                                    }
                                }
                            }
                            for &(_, t) in &active_dense {
                                if col >= t.offset && col < t.offset + t.coeffs.len() {
                                    owned_buf.push((
                                        &t.a_ntt,
                                        l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                    ));
                                }
                            }
                            for k in 0..JL_LIFTS {
                                refs_buf.push((&alpha_ntt[num_rows + k], &lifts_ntt[k][col]));
                            }
                            dst.write(l0_kernels::mac_refs_and_owned_rq(&refs_buf, &owned_buf));
                            continue;
                        }
                        let mut acc = RqNttAcc::new();
                        a_buf.clear();
                        b_buf.clear();
                        for &(_, t) in &active_prg {
                            if col >= t.offset && col < t.offset + t.len {
                                let local_col = col - t.offset;
                                a_buf.push(t.a_ntt);
                                if let Some(ntt) =
                                    t.cached.and_then(|mat| mat.get(t.row_idx, local_col))
                                {
                                    b_buf.push(*ntt);
                                } else {
                                    b_buf.push(t.domain.expand_ntt(
                                        &prg_keys[t.key_idx],
                                        t.row_idx,
                                        local_col,
                                    ));
                                }
                            }
                        }
                        for &(_, t) in &active_dense {
                            if col >= t.offset && col < t.offset + t.coeffs.len() {
                                a_buf.push(t.a_ntt);
                                b_buf.push(RqNtt::forward(&t.coeffs[col - t.offset]));
                            }
                        }
                        for k in 0..JL_LIFTS {
                            a_buf.push(alpha_ntt[num_rows + k]);
                            b_buf.push(lifts_ntt[k][col]);
                        }
                        acc.mac_slice(a_buf, b_buf);
                        dst.write(acc.finish_rq());
                    }
                    // SAFETY: Every element of `phi_slice` was written by the loop above.
                    let phi_init: &mut [Rq] = unsafe {
                        core::slice::from_raw_parts_mut(
                            phi_slice.as_mut_ptr() as *mut Rq,
                            phi_slice.len(),
                        )
                    };
                    for t in &collapsed_mles {
                        let start = col_lo.max(t.offset);
                        let end = col_hi.min(t.offset + t.len);
                        if start < end {
                            t.polys.accumulate_range(
                                &t.eq_lo,
                                &t.eq_hi,
                                t.lo_bits,
                                t.mask_lo,
                                start - t.offset,
                                &mut phi_init[(start - col_lo)..(end - col_lo)],
                            );
                        }
                    }
                }
            }
        };

        if workers <= 1 || self.num_vars < 128 {
            let mut scratch_opt = None;
            let mut a_buf = Vec::new();
            let mut b_buf = Vec::new();
            if legacy {
                run_col_slice(0, &mut phi_uninit, &mut scratch_opt, &mut a_buf, &mut b_buf);
            } else {
                for (tile_idx, phi_tile) in phi_uninit.chunks_mut(256).enumerate() {
                    run_col_slice(
                        tile_idx * 256,
                        phi_tile,
                        &mut scratch_opt,
                        &mut a_buf,
                        &mut b_buf,
                    );
                }
            }
        } else {
            // Distribute 256-column tiles round-robin so heterogeneous root blocks (PRG-heavy
            // commitment slices vs lift-only response slices) balance evenly across threads
            // with zero extra memory and bit-identical output.
            let tile_len = 256usize.min(self.num_vars.div_ceil(workers)).max(1);
            let n_buckets = crate::pool::split_parts(self.num_vars.div_ceil(tile_len), workers);
            let mut buckets: Vec<Vec<(usize, &mut [core::mem::MaybeUninit<Rq>])>> =
                (0..n_buckets).map(|_| Vec::new()).collect();
            for (tile_idx, phi_tile) in phi_uninit.chunks_mut(tile_len).enumerate() {
                buckets[tile_idx % n_buckets].push((tile_idx * tile_len, phi_tile));
            }
            let run_ref = &run_col_slice;
            let non_empty: Vec<Vec<(usize, &mut [core::mem::MaybeUninit<Rq>])>> =
                buckets.into_iter().filter(|b| !b.is_empty()).collect();
            crate::pool::par_for_each(workers, non_empty, |_, tiles| {
                let mut scratch_opt = None;
                let mut a_buf = Vec::new();
                let mut b_buf = Vec::new();
                for (col_lo, phi_tile) in tiles {
                    run_ref(col_lo, phi_tile, &mut scratch_opt, &mut a_buf, &mut b_buf);
                }
            });
        }
        // SAFETY: Pass 1 wrote every slot `0..self.num_vars` of `phi_uninit`.
        let mut phi = unsafe { crate::pool::assume_init_vec(phi_uninit) };
        let pass1_wall_s = t_p1.elapsed().as_secs_f64();

        // Helper to apply a paired `(offset0, offset1, len, scale1)` kernel in parallel when
        // the two destination ranges are disjoint, falling back cleanly if they overlap.
        fn apply_split_pair<FCompute>(
            phi: &mut [Rq],
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            threads: usize,
            compute_col: FCompute,
        ) where
            FCompute: Fn(usize, &mut Vec<RqNtt>) -> Rq + Sync,
        {
            let use_s1 = scale1 != F::ZERO;
            let disjoint = offset0 + len <= offset1 || offset1 + len <= offset0;
            let workers = threads.max(1).min(len.max(1));
            if !disjoint || workers <= 1 || len < 64 {
                let mut b_buf = Vec::new();
                for j in 0..len {
                    let v = compute_col(j, &mut b_buf);
                    for k in 0..D {
                        phi[offset0 + j].0[k] = phi[offset0 + j].0[k].add(v.0[k]);
                    }
                    if use_s1 {
                        let v1 = scale_rq(&v, scale1);
                        for k in 0..D {
                            phi[offset1 + j].0[k] = phi[offset1 + j].0[k].add(v1.0[k]);
                        }
                    }
                }
                return;
            }
            let (s0, s1) = if offset0 < offset1 {
                let (left, right) = phi.split_at_mut(offset1);
                (&mut left[offset0..offset0 + len], &mut right[..len])
            } else {
                let (left, right) = phi.split_at_mut(offset0);
                (&mut right[..len], &mut left[offset1..offset1 + len])
            };
            let chunk = crate::pool::split_len(len, workers);
            let compute_ref = &compute_col;
            let items: Vec<(&mut [Rq], &mut [Rq])> =
                s0.chunks_mut(chunk).zip(s1.chunks_mut(chunk)).collect();
            crate::pool::par_for_each(workers, items, |idx, (c0, c1)| {
                let base = idx * chunk;
                let mut b_buf = Vec::new();
                for off in 0..c0.len() {
                    let v = compute_ref(base + off, &mut b_buf);
                    for k in 0..D {
                        c0[off].0[k] = c0[off].0[k].add(v.0[k]);
                    }
                    if use_s1 {
                        let v1 = scale_rq(&v, scale1);
                        for k in 0..D {
                            c1[off].0[k] = c1[off].0[k].add(v1.0[k]);
                        }
                    }
                }
            });
        }

        // Pass 2: Paired split-response groups (PRG, Dense, Collapsed Tensor) evaluated once per column.
        let t_p2 = Instant::now();
        let prg_keys_ref = &prg_keys;
        for grp in &split_prg_groups {
            let rows_ref = &grp.rows;
            let a_vec: Vec<RqNtt> = rows_ref.iter().map(|&(_, _, _, _, a_ntt)| a_ntt).collect();
            let a_ref = &a_vec;
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            let a_prep: Option<Vec<l0_kernels::neon_u22::PreppedNttU22>> =
                if !legacy && l0_kernels::a64_l0_use_prepped_u22() && grp.len >= 16 {
                    Some(a_vec.iter().map(l0_kernels::neon_u22::PreppedNttU22::from_ntt).collect())
                } else {
                    None
                };
            apply_split_pair(
                &mut phi,
                grp.offset0,
                grp.offset1,
                grp.len,
                grp.scale1,
                threads,
                |j, b_buf| {
                    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                    if !legacy {
                        if b_buf.len() < rows_ref.len() {
                            b_buf.resize(rows_ref.len(), RqNtt::zero());
                        }
                        for (slot, &(key_idx, domain, cached, row_idx, _)) in
                            b_buf.iter_mut().zip(rows_ref.iter())
                        {
                            if let Some(ntt) = cached.and_then(|mat| mat.get(row_idx, j)) {
                                *slot = *ntt;
                            } else {
                                domain.expand_ntt_into(&prg_keys_ref[key_idx], row_idx, j, slot);
                            }
                        }
                        return l0_kernels::mac_hybrid_slice_rq(
                            a_ref,
                            a_prep.as_deref(),
                            &b_buf[..rows_ref.len()],
                        );
                    }
                    b_buf.clear();
                    for &(key_idx, domain, cached, row_idx, _) in rows_ref {
                        if let Some(ntt) = cached.and_then(|mat| mat.get(row_idx, j)) {
                            b_buf.push(*ntt);
                        } else {
                            b_buf.push(domain.expand_ntt(&prg_keys_ref[key_idx], row_idx, j));
                        }
                    }
                    if !legacy {
                        return l0_kernels::mac_slices_rq(a_ref, b_buf);
                    }
                    let mut acc = RqNttAcc::new();
                    acc.mac_slice(a_ref, b_buf);
                    acc.finish_rq()
                },
            );
        }
        for d in &split_dense_terms {
            apply_split_pair(
                &mut phi,
                d.offset0,
                d.offset1,
                d.coeffs.len(),
                d.scale1,
                threads,
                |j, _| d.a_ntt.mul(&RqNtt::forward(&d.coeffs[j])).inverse(),
            );
        }
        for t in &collapsed_split_tensors {
            if let Some(ref p1) = t.polys1 {
                let disjoint = t.offset0 + t.len <= t.offset1 || t.offset1 + t.len <= t.offset0;
                let split_workers = threads.max(1).min(t.len.div_ceil(32).max(1));
                if !disjoint || split_workers <= 1 || t.len < 64 {
                    if disjoint {
                        let (s0, s1) = if t.offset0 < t.offset1 {
                            let (left, right) = phi.split_at_mut(t.offset1);
                            (&mut left[t.offset0..t.offset0 + t.len], &mut right[..t.len])
                        } else {
                            let (left, right) = phi.split_at_mut(t.offset0);
                            (&mut right[..t.len], &mut left[t.offset1..t.offset1 + t.len])
                        };
                        t.polys0.accumulate_split_range(
                            p1, &t.eq_lo, &t.eq_hi, t.lo_bits, t.mask_lo, 0, s0, s1,
                        );
                    } else {
                        for j in 0..t.len {
                            let ej = t.eq_hi[j >> t.lo_bits].mul(t.eq_lo[j & t.mask_lo]);
                            let e = ej.to_base_coeffs();
                            t.polys0.mac_scalar_into(&mut phi[t.offset0 + j].0, e);
                            p1.mac_scalar_into(&mut phi[t.offset1 + j].0, e);
                        }
                    }
                } else {
                    let (s0, s1) = if t.offset0 < t.offset1 {
                        let (left, right) = phi.split_at_mut(t.offset1);
                        (&mut left[t.offset0..t.offset0 + t.len], &mut right[..t.len])
                    } else {
                        let (left, right) = phi.split_at_mut(t.offset0);
                        (&mut right[..t.len], &mut left[t.offset1..t.offset1 + t.len])
                    };
                    let chunk = t.len.div_ceil(split_workers);
                    let eq_lo = &t.eq_lo;
                    let eq_hi = &t.eq_hi;
                    let lo_bits = t.lo_bits;
                    let mask_lo = t.mask_lo;
                    let p0 = &t.polys0;
                    let items: Vec<(&mut [Rq], &mut [Rq])> =
                        s0.chunks_mut(chunk).zip(s1.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(split_workers, items, |idx, (c0, c1)| {
                        p0.accumulate_split_range(
                            p1,
                            eq_lo,
                            eq_hi,
                            lo_bits,
                            mask_lo,
                            idx * chunk,
                            c0,
                            c1,
                        );
                    });
                }
            } else {
                let s0 = &mut phi[t.offset0..t.offset0 + t.len];
                let split_workers = threads.max(1).min(t.len.div_ceil(32).max(1));
                if split_workers <= 1 || t.len < 64 {
                    t.polys0.accumulate_range(
                        &t.eq_lo, &t.eq_hi, t.lo_bits, t.mask_lo, 0, s0,
                    );
                } else {
                    let chunk = t.len.div_ceil(split_workers);
                    let eq_lo = &t.eq_lo;
                    let eq_hi = &t.eq_hi;
                    let lo_bits = t.lo_bits;
                    let mask_lo = t.mask_lo;
                    let p0 = &t.polys0;
                    crate::pool::par_chunks_mut(split_workers, s0, chunk, |idx, c0| {
                        p0.accumulate_range(
                            eq_lo,
                            eq_hi,
                            lo_bits,
                            mask_lo,
                            idx * chunk,
                            c0,
                        );
                    });
                }
            }
        }

        // Pass 3: Sparse gadget terms on the full buffer (and any non-MLE ct_rows terms).
        for (r_idx, term) in gadget_terms {
            term.accumulate_scaled_into(&alpha[r_idx], &mut phi);
        }
        let pass23_agg_s = t_p2.elapsed().as_secs_f64();

        let t_ct_extra = Instant::now();
        for (gamma_rq, term) in ct_extra_terms {
            term.accumulate_scaled_into(&gamma_rq, &mut phi);
        }
        let ct_extra_s = t_ct_extra.elapsed().as_secs_f64();

        if let Some(ot) = out_timings {
            let m_ns = p1_map_ns.load(Ordering::Relaxed) as f64;
            let c_ns = p1_ct_ns.load(Ordering::Relaxed) as f64;
            let a_ns = p1_agg_ns.load(Ordering::Relaxed) as f64;
            let tot_ns = (m_ns + c_ns + a_ns).max(1.0);
            ot.jl_lifts_map_s = pass1_wall_s * (m_ns / tot_ns);
            ot.jl_lifts_ct_s = pass1_wall_s * (c_ns / tot_ns) + ct_extra_s;
            ot.agg_s = setup_s + pass1_wall_s * (a_ns / tot_ns) + pass23_agg_s;
        }
        (phi, b_agg)
    }

    /// Flat NTT-domain prover aggregation: accumulates all `rows` and lifts directly into
    /// `phi_ntt: Vec<RqNtt>` of length `self.num_vars`, batching per-column PRG/dense/lift MACs
    /// through `RqNttAcc::mac_slice` so accumulators remain register-resident and zero INTTs are
    /// executed on `phi`.
    #[allow(clippy::too_many_arguments)]
    fn aggregate_core_ntt(
        &self,
        lift_src: LiftSource<'_>,
        extra: &[ExtraNttTerm<'_>],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        window: Option<(usize, usize)>,
        threads: usize,
    ) -> (Vec<RqNtt>, Rq) {
        // Columns `[w0, w1)` of `phi` (all columns by default); `phi[i]` is column `w0 + i`.
        let (w0, w1) = window.unwrap_or((0, self.num_vars));
        assert!(w0 <= w1 && w1 <= self.num_vars, "aggregation window out of range");
        let full = w0 == 0 && w1 == self.num_vars;
        let wl = w1 - w0;
        assert_eq!(
            alpha.len(),
            self.rows.len() + JL_LIFTS,
            "alpha length must equal rows.len() + {JL_LIFTS}"
        );
        match lift_src {
            LiftSource::Rq(lifts_phi) => {
                for (k, lift) in lifts_phi.iter().enumerate() {
                    assert_eq!(
                        lift.len(),
                        self.num_vars,
                        "lift vector {k} length must equal num_vars"
                    );
                }
            }
            LiftSource::Ntt(lifts_ntt) => {
                for (k, lift) in lifts_ntt.iter().enumerate() {
                    assert_eq!(
                        lift.len(),
                        self.num_vars,
                        "lift NTT vector {k} length must equal num_vars"
                    );
                }
            }
            LiftSource::FusedJl { expander, .. } => {
                assert!(
                    matches!(expander, FusedLifts::Tower(_)),
                    "aggregate_core_ntt supports the block-reused fused lifts only"
                );
            }
        }
        assert!(
            extra.is_empty() || matches!(lift_src, LiftSource::FusedJl { .. }),
            "extra evaluation-form terms need the fused lift source"
        );
        assert!(
            extra.iter().all(|t| t.offset + t.coeffs.len() <= self.num_vars),
            "extra term out of range"
        );

        let t_ntt_setup = Instant::now();
        let legacy = use_legacy_l0_flow();
        let alpha_ntt: Vec<RqNtt> = if legacy {
            alpha.iter().map(RqNtt::forward).collect()
        } else {
            l0_kernels::forward_rq_slice_par(alpha, threads)
        };
        // Block-reused projection: `alpha_k * gamma_{k,b}` per lift and block.
        let tower_ag: Vec<[RqNtt; JL_LIFTS]> = match lift_src {
            LiftSource::FusedJl { expander: FusedLifts::Tower(tb), .. } => {
                let n_blocks = tb.gammas[0].len();
                assert!(
                    tb.gammas.iter().all(|g| g.len() == n_blocks)
                        && n_blocks * jl::JL_TOWER_BLOCK >= self.num_vars
                        && tb.block_ntt.iter().all(|v| v.len() >= self.num_vars.min(jl::JL_TOWER_BLOCK)),
                    "tower lift tables do not cover num_vars"
                );
                (0..n_blocks)
                    .map(|b| {
                        std::array::from_fn(|k| {
                            if legacy {
                                alpha_ntt[self.rows.len() + k].scale(tb.gammas[k][b])
                            } else {
                                l0_kernels::rq_ntt_scale(&alpha_ntt[self.rows.len() + k], tb.gammas[k][b])
                            }
                        })
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        let tower_ag = &tower_ag;

        let b_agg = if legacy {
            let mut b_agg_acc = RqNttAcc::new();
            for (row, a_ntt) in self.rows.iter().zip(alpha_ntt.iter()) {
                b_agg_acc.mac(a_ntt, &RqNtt::forward(&row.rhs));
            }
            for k in 0..JL_LIFTS {
                b_agg_acc.mac(&alpha_ntt[self.rows.len() + k], &RqNtt::forward(&lifts_b[k]));
            }
            b_agg_acc.finish_rq()
        } else {
            let mut owned: Vec<(&RqNtt, RqNtt)> = Vec::with_capacity(self.rows.len() + JL_LIFTS);
            for (row, a_ntt) in self.rows.iter().zip(alpha_ntt.iter()) {
                owned.push((a_ntt, l0_kernels::rq_forward(&row.rhs)));
            }
            for k in 0..JL_LIFTS {
                owned.push((&alpha_ntt[self.rows.len() + k], l0_kernels::rq_forward(&lifts_b[k])));
            }
            l0_kernels::mac_refs_and_owned_rq(&[], &owned)
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PrgSeedKey {
            Seed64(u64, MatrixDomain),
            Seed256([u8; 32], MatrixDomain),
        }
        let mut prg_seeds: Vec<PrgSeedKey> = Vec::new();
        let mut prg_keys: Vec<Aes128Key> = Vec::new();
        let mut intern_key = |seed: PrgSeedKey| -> usize {
            if let Some(pos) = prg_seeds.iter().position(|&s| s == seed) {
                pos
            } else {
                let pos = prg_seeds.len();
                prg_seeds.push(seed);
                let key = match seed {
                    PrgSeedKey::Seed64(s, domain) => domain.key_from_seed(s),
                    PrgSeedKey::Seed256(s, domain) => domain.key_from_seed_256(&s),
                };
                prg_keys.push(key);
                pos
            }
        };

        struct PrgDesc {
            key_idx: usize,
            domain: MatrixDomain,
            row_idx: usize,
            offset: usize,
            len: usize,
            a_ntt: RqNtt,
        }
        struct DenseDesc<'a> {
            offset: usize,
            coeffs: &'a [Rq],
            a_ntt: RqNtt,
        }
        struct MleAccumKey<'a> {
            g: &'a Rq4,
            rho_in: &'a [Fq4],
            offset: usize,
            len: usize,
            beta_ntt: [RqNtt; 4],
        }
        struct CollapsedMleDesc {
            offset: usize,
            len: usize,
            lo_bits: usize,
            mask_lo: usize,
            eq_lo: Vec<Fq4>,
            eq_hi: Vec<Fq4>,
            polys: CollapsedPoly4,
        }
        struct SplitPrgGroup {
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            rows: Vec<(usize, MatrixDomain, usize, RqNtt)>,
        }
        struct SplitDenseDesc<'a> {
            offset0: usize,
            offset1: usize,
            scale1: F,
            coeffs: &'a [Rq],
            a_ntt: RqNtt,
        }
        struct SplitTensorKey<'a> {
            g: &'a Rq4,
            rho_in: &'a [Fq4],
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            beta_ntt: [RqNtt; 4],
        }
        struct CollapsedSplitTensorDesc {
            offset0: usize,
            offset1: usize,
            len: usize,
            lo_bits: usize,
            mask_lo: usize,
            eq_lo: Vec<Fq4>,
            eq_hi: Vec<Fq4>,
            polys0: CollapsedPoly4,
            polys1: Option<CollapsedPoly4>,
        }

        let mut prg_terms: Vec<PrgDesc> = Vec::new();
        let mut dense_terms: Vec<DenseDesc<'_>> = Vec::new();
        let mut mle_keys: Vec<MleAccumKey<'_>> = Vec::new();
        let mut split_prg_groups: Vec<SplitPrgGroup> = Vec::new();
        let mut split_dense_terms: Vec<SplitDenseDesc<'_>> = Vec::new();
        let mut split_tensor_keys: Vec<SplitTensorKey<'_>> = Vec::new();
        let mut gadget_terms: Vec<(usize, &RowTerm)> = Vec::new();

        let num_rows = self.rows.len();

        for (r_idx, row) in self.rows.iter().enumerate() {
            let a_ntt_base = alpha_ntt[r_idx];
            for term in &row.terms {
                match term {
                    RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed64(*seed, *domain));
                            prg_terms.push(PrgDesc {
                                key_idx,
                                domain: *domain,
                                row_idx: *row_idx,
                                offset: *offset,
                                len: *len,
                                a_ntt: a_ntt_base.scale(*scale),
                            });
                        }
                    }
                    RowTerm::PrgMatrixRowSplit {
                        seed,
                        domain,
                        row_idx,
                        offset0,
                        offset1,
                        len,
                        scale1,
                    } => {
                        if *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed64(*seed, *domain));
                            if let Some(grp) = split_prg_groups.iter_mut().find(|g| {
                                g.offset0 == *offset0
                                    && g.offset1 == *offset1
                                    && g.len == *len
                                    && g.scale1 == *scale1
                            }) {
                                grp.rows.push((key_idx, *domain, *row_idx, a_ntt_base));
                            } else {
                                split_prg_groups.push(SplitPrgGroup {
                                    offset0: *offset0,
                                    offset1: *offset1,
                                    len: *len,
                                    scale1: *scale1,
                                    rows: vec![(key_idx, *domain, *row_idx, a_ntt_base)],
                                });
                            }
                        }
                    }
                    RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed256(*seed, *domain));
                            prg_terms.push(PrgDesc {
                                key_idx,
                                domain: *domain,
                                row_idx: *row_idx,
                                offset: *offset,
                                len: *len,
                                a_ntt: a_ntt_base.scale(*scale),
                            });
                        }
                    }
                    RowTerm::PrgMatrixRowSplit256 {
                        seed,
                        domain,
                        row_idx,
                        offset0,
                        offset1,
                        len,
                        scale1,
                    } => {
                        if *len > 0 {
                            let key_idx = intern_key(PrgSeedKey::Seed256(*seed, *domain));
                            if let Some(grp) = split_prg_groups.iter_mut().find(|g| {
                                g.offset0 == *offset0
                                    && g.offset1 == *offset1
                                    && g.len == *len
                                    && g.scale1 == *scale1
                            }) {
                                grp.rows.push((key_idx, *domain, *row_idx, a_ntt_base));
                            } else {
                                split_prg_groups.push(SplitPrgGroup {
                                    offset0: *offset0,
                                    offset1: *offset1,
                                    len: *len,
                                    scale1: *scale1,
                                    rows: vec![(key_idx, *domain, *row_idx, a_ntt_base)],
                                });
                            }
                        }
                    }
                    RowTerm::DenseScaled { offset, scale, coeffs } => {
                        if *scale != F::ZERO && !coeffs.is_empty() {
                            dense_terms.push(DenseDesc {
                                offset: *offset,
                                coeffs: coeffs.as_slice(),
                                a_ntt: a_ntt_base.scale(*scale),
                            });
                        }
                    }
                    RowTerm::DenseScaledSplit { offset0, offset1, scale1, coeffs } => {
                        if !coeffs.is_empty() {
                            split_dense_terms.push(SplitDenseDesc {
                                offset0: *offset0,
                                offset1: *offset1,
                                scale1: *scale1,
                                coeffs: coeffs.as_slice(),
                                a_ntt: a_ntt_base,
                            });
                        }
                    }
                    RowTerm::TensorEvalFq4 { g, rho_in, limb, offset, scale } => {
                        if *scale != F::ZERO {
                            let len = 1usize << rho_in.len();
                            let w_ntt = a_ntt_base.scale(*scale);
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                grp.offset == *offset
                                    && grp.len == len
                                    && grp.rho_in == rho_in.as_slice()
                                    && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey {
                                    g,
                                    rho_in: rho_in.as_slice(),
                                    offset: *offset,
                                    len,
                                    beta_ntt,
                                });
                            }
                        }
                    }
                    RowTerm::TensorEvalFq4Split { g, rho_in, limb, offset0, offset1, scale1 } => {
                        let len = 1usize << rho_in.len();
                        if let Some(grp) = split_tensor_keys.iter_mut().find(|grp| {
                            grp.offset0 == *offset0
                                && grp.offset1 == *offset1
                                && grp.len == len
                                && grp.scale1 == *scale1
                                && grp.rho_in == rho_in.as_slice()
                                && grp.g == g
                        }) {
                            add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &a_ntt_base);
                        } else {
                            let mut beta_ntt = [RqNtt::zero(); 4];
                            beta_ntt[*limb as usize] = a_ntt_base;
                            split_tensor_keys.push(SplitTensorKey {
                                g,
                                rho_in: rho_in.as_slice(),
                                offset0: *offset0,
                                offset1: *offset1,
                                len,
                                scale1: *scale1,
                                beta_ntt,
                            });
                        }
                    }
                    RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                        if *scale != F::ZERO && *len > 0 {
                            let w_ntt = a_ntt_base.scale(*scale);
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                grp.offset == *offset
                                    && grp.len == *len
                                    && grp.rho_in == rho_in.as_slice()
                                    && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey {
                                    g,
                                    rho_in: rho_in.as_slice(),
                                    offset: *offset,
                                    len: *len,
                                    beta_ntt,
                                });
                            }
                        }
                    }
                    RowTerm::GadgetWeighted { .. } | RowTerm::GadgetScalarWeighted { .. } => {
                        gadget_terms.push((r_idx, term));
                    }
                }
            }
        }

        // Fused lifts: the constant-term rows join the collapsed multilinear terms (weights
        // `sum_k w_{k,i} alpha_k`); their gadget terms are applied in pass 3.
        let mut ct_extra_terms: Vec<(RqNtt, &RowTerm)> = Vec::new();
        if let LiftSource::FusedJl { ct_rows, ct_weights, .. } = lift_src {
            for (row_idx, ct_row) in ct_rows.iter().enumerate() {
                let mut gamma_ntt: Option<RqNtt> = None;
                for term in &ct_row.terms {
                    match term {
                        RowTerm::MleEvalFq4 { g, rho_in, limb, offset, len, scale } => {
                            if *scale == F::ZERO || *len == 0 {
                                continue;
                            }
                            let mut w_ntt = RqNtt::zero();
                            for k in 0..JL_LIFTS {
                                let s = ct_weights[k][row_idx].mul(*scale);
                                if s != F::ZERO {
                                    add_rq_ntt(&mut w_ntt, &alpha_ntt[num_rows + k].scale(s));
                                }
                            }
                            if let Some(grp) = mle_keys.iter_mut().find(|grp| {
                                grp.offset == *offset && grp.len == *len && grp.rho_in == rho_in.as_slice() && grp.g == g
                            }) {
                                add_rq_ntt(&mut grp.beta_ntt[*limb as usize], &w_ntt);
                            } else {
                                let mut beta_ntt = [RqNtt::zero(); 4];
                                beta_ntt[*limb as usize] = w_ntt;
                                mle_keys.push(MleAccumKey { g, rho_in: rho_in.as_slice(), offset: *offset, len: *len, beta_ntt });
                            }
                        }
                        RowTerm::GadgetWeighted { .. } | RowTerm::GadgetScalarWeighted { .. } => {
                            let g_ntt = *gamma_ntt.get_or_insert_with(|| {
                                let mut acc = RqNtt::zero();
                                for k in 0..JL_LIFTS {
                                    let w = ct_weights[k][row_idx];
                                    if w != F::ZERO {
                                        add_rq_ntt(&mut acc, &alpha_ntt[num_rows + k].scale(w));
                                    }
                                }
                                acc
                            });
                            ct_extra_terms.push((g_ntt, term));
                        }
                        _ => panic!("aggregate_core_ntt: unsupported constant-term row term"),
                    }
                }
            }
        }

        let collapsed_mles: Vec<CollapsedMleDesc> = mle_keys
            .into_iter()
            .map(|grp| {
                let lo_bits = grp.rho_in.len() / 2;
                let mask_lo = (1usize << lo_bits) - 1;
                let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
                let p_arr = collapse_fq4_limb_polys_ntt(grp.g, &grp.beta_ntt);
                CollapsedMleDesc {
                    offset: grp.offset,
                    len: grp.len,
                    lo_bits,
                    mask_lo,
                    eq_lo,
                    eq_hi,
                    polys: CollapsedPoly4::from_ntt_arr(&p_arr),
                }
            })
            .collect();

        let collapsed_split_tensors: Vec<CollapsedSplitTensorDesc> = split_tensor_keys
            .into_iter()
            .map(|grp| {
                let lo_bits = grp.rho_in.len() / 2;
                let mask_lo = (1usize << lo_bits) - 1;
                let eq_lo = eq_table_ext(&grp.rho_in[..lo_bits]);
                let eq_hi = eq_table_ext(&grp.rho_in[lo_bits..]);
                let p0_arr = collapse_fq4_limb_polys_ntt(grp.g, &grp.beta_ntt);
                let polys1 = if grp.scale1 != F::ZERO {
                    let p1_arr = std::array::from_fn(|c| p0_arr[c].scale(grp.scale1));
                    Some(CollapsedPoly4::from_ntt_arr(&p1_arr))
                } else {
                    None
                };
                CollapsedSplitTensorDesc {
                    offset0: grp.offset0,
                    offset1: grp.offset1,
                    len: grp.len,
                    lo_bits,
                    mask_lo,
                    eq_lo,
                    eq_hi,
                    polys0: CollapsedPoly4::from_ntt_arr(&p0_arr),
                    polys1,
                }
            })
            .collect();

        let mut phi_ntt_uninit = crate::pool::alloc_uninit_vec::<RqNtt>(wl);
        #[cfg(target_arch = "x86_64")]
        let x86_tower_lift: Option<Vec<[RqNtt; JL_LIFTS]>> = if !legacy
            && wl >= 4 * jl::JL_TOWER_BLOCK
            && l0_kernels::avx2_l0_opt_enabled()
        {
            if let LiftSource::FusedJl { expander: FusedLifts::Tower(tb), .. } = lift_src {
                let b_len = self.num_vars.min(jl::JL_TOWER_BLOCK);
                let lift_workers = threads.max(1).min(b_len.div_ceil(128).max(1));
                let rq_mul = |a: &RqNtt, b: &RqNtt| {
                    l0_kernels::mac_slices_ntt(core::slice::from_ref(a), core::slice::from_ref(b))
                };
                let v = if lift_workers <= 1 || b_len < 256 {
                    (0..b_len)
                        .map(|bj| {
                            std::array::from_fn(|k| {
                                rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                            })
                        })
                        .collect()
                } else {
                    crate::pool::par_map_range(lift_workers, b_len, |lo, hi| {
                        (lo..hi)
                            .map(|bj| {
                                std::array::from_fn(|k| {
                                    rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                };
                Some(v)
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let a64_tower_lift: Option<Vec<[RqNtt; JL_LIFTS]>> = if !legacy
            && wl >= 4 * jl::JL_TOWER_BLOCK
            && l0_kernels::a64_l0_tower_comb3()
            && l0_kernels::a64_l0_poly4() != l0_kernels::A64L0Poly4::Scalar
        {
            if let LiftSource::FusedJl { expander: FusedLifts::Tower(tb), .. } = lift_src {
                let b_len = self.num_vars.min(jl::JL_TOWER_BLOCK);
                let lift_workers = threads.max(1).min(b_len.div_ceil(128).max(1));
                let rq_mul = |a: &RqNtt, b: &RqNtt| {
                    l0_kernels::mac_slices_ntt(core::slice::from_ref(a), core::slice::from_ref(b))
                };
                let v = if lift_workers <= 1 || b_len < 256 {
                    (0..b_len)
                        .map(|bj| {
                            std::array::from_fn(|k| {
                                rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                            })
                        })
                        .collect()
                } else {
                    crate::pool::par_map_range(lift_workers, b_len, |lo, hi| {
                        (lo..hi)
                            .map(|bj| {
                                std::array::from_fn(|k| {
                                    rq_mul(&alpha_ntt[num_rows + k], &tb.block_ntt[k][bj])
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .into_iter()
                    .flatten()
                    .collect()
                };
                Some(v)
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        let a64_prepped = if !legacy && l0_kernels::a64_l0_use_prepped_u22() {
            use l0_kernels::neon_u22::PreppedNttU22;
            let prg_p: Vec<PreppedNttU22> =
                prg_terms.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let dense_p: Vec<PreppedNttU22> =
                dense_terms.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let extra_p: Vec<PreppedNttU22> =
                extra.iter().map(|t| PreppedNttU22::from_ntt(&t.a_ntt)).collect();
            let lift_p: [PreppedNttU22; JL_LIFTS] =
                std::array::from_fn(|k| PreppedNttU22::from_ntt(&alpha_ntt[num_rows + k]));
            let tower_p: Vec<[PreppedNttU22; JL_LIFTS]> = if a64_tower_lift.is_none() {
                tower_ag
                    .iter()
                    .map(|ag| std::array::from_fn(|k| PreppedNttU22::from_ntt(&ag[k])))
                    .collect()
            } else {
                Vec::new()
            };
            Some((prg_p, dense_p, extra_p, lift_p, tower_p))
        } else {
            None
        };
        crate::vtime::add("ntt_agg_setup", t_ntt_setup.elapsed().as_secs_f64());
        let t_ntt_p1 = Instant::now();
        let workers = threads.max(1).min(self.num_vars.max(1));

        // Pass 1: Column-parallel batched NTT accumulation (zero INTTs on phi).
        const NTT_L1_SUBTILE: usize = 64;
        let run_col_slice = |col_lo: usize,
                             phi_slice: &mut [core::mem::MaybeUninit<RqNtt>],
                             a_buf: &mut Vec<RqNtt>,
                             b_buf: &mut Vec<RqNtt>| {
            let col_hi = col_lo + phi_slice.len();
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if !legacy && (a64_prepped.is_some() || a64_tower_lift.is_some()) {
                let act_prg: Vec<(usize, &PrgDesc)> = prg_terms
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < col_hi && t.offset + t.len > col_lo)
                    .collect();
                let act_dense: Vec<(usize, &DenseDesc<'_>)> = dense_terms
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                    .collect();
                let act_extra: Vec<(usize, &ExtraNttTerm<'_>)> = extra
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                    .collect();
                let active_mles: Vec<&CollapsedMleDesc> = collapsed_mles
                    .iter()
                    .filter(|t| t.offset < col_hi && t.offset + t.len > col_lo)
                    .collect();
                let mut h_refs: Vec<(&RqNtt, &l0_kernels::neon_u22::PreppedNttU22, &RqNtt)> =
                    Vec::with_capacity(act_extra.len() + JL_LIFTS);
                let mut h_owned: Vec<(&RqNtt, &l0_kernels::neon_u22::PreppedNttU22, RqNtt)> =
                    Vec::with_capacity(act_prg.len() + act_dense.len() + JL_LIFTS);
                let mut u_refs: Vec<(&RqNtt, &RqNtt)> =
                    Vec::with_capacity(act_extra.len() + JL_LIFTS);
                let mut u_owned: Vec<(&RqNtt, RqNtt)> =
                    Vec::with_capacity(act_prg.len() + act_dense.len() + JL_LIFTS);

                for (sub_idx, phi_sub) in phi_slice.chunks_mut(NTT_L1_SUBTILE).enumerate() {
                    let sub_lo = col_lo + sub_idx * NTT_L1_SUBTILE;
                    let sub_hi = sub_lo + phi_sub.len();
                    match lift_src {
                        LiftSource::Ntt(lifts_ntt) => {
                            let (ref prg_p, ref dense_p, _, ref lift_p, _) = *a64_prepped.as_ref().unwrap();
                            for (off, dst) in phi_sub.iter_mut().enumerate() {
                                let col = sub_lo + off;
                                h_refs.clear();
                                h_owned.clear();
                                for &(idx, t) in &act_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        let mut elt = RqNtt::zero();
                                        t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, col - t.offset, &mut elt);
                                        h_owned.push((&t.a_ntt, &prg_p[idx], elt));
                                    }
                                }
                                for &(idx, t) in &act_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        h_owned.push((
                                            &t.a_ntt,
                                            &dense_p[idx],
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for k in 0..JL_LIFTS {
                                    h_refs.push((&alpha_ntt[num_rows + k], &lift_p[k], &lifts_ntt[k][col]));
                                }
                                dst.write(l0_kernels::mac_hybrid_ntt(&h_refs, &h_owned));
                            }
                        }
                        LiftSource::Rq(lifts_phi) => {
                            let (ref prg_p, ref dense_p, _, ref lift_p, _) = *a64_prepped.as_ref().unwrap();
                            for (off, dst) in phi_sub.iter_mut().enumerate() {
                                let col = sub_lo + off;
                                h_owned.clear();
                                for &(idx, t) in &act_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        let mut elt = RqNtt::zero();
                                        t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, col - t.offset, &mut elt);
                                        h_owned.push((&t.a_ntt, &prg_p[idx], elt));
                                    }
                                }
                                for &(idx, t) in &act_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        h_owned.push((
                                            &t.a_ntt,
                                            &dense_p[idx],
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for k in 0..JL_LIFTS {
                                    h_owned.push((
                                        &alpha_ntt[num_rows + k],
                                        &lift_p[k],
                                        l0_kernels::rq_forward(&lifts_phi[k][col]),
                                    ));
                                }
                                dst.write(l0_kernels::mac_hybrid_ntt(&[], &h_owned));
                            }
                        }
                        LiftSource::FusedJl { expander, .. } => {
                            let FusedLifts::Tower(tb) = expander else { unreachable!() };
                            if let Some((ref prg_p, ref dense_p, ref extra_p, _, ref tower_p)) = a64_prepped {
                                for (off, dst) in phi_sub.iter_mut().enumerate() {
                                    let col = sub_lo + off;
                                    h_refs.clear();
                                    h_owned.clear();
                                    for &(idx, t) in &act_prg {
                                        if col >= t.offset && col < t.offset + t.len {
                                            let mut elt = RqNtt::zero();
                                            t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, col - t.offset, &mut elt);
                                            h_owned.push((&t.a_ntt, &prg_p[idx], elt));
                                        }
                                    }
                                    for &(idx, t) in &act_dense {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            h_owned.push((
                                                &t.a_ntt,
                                                &dense_p[idx],
                                                l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                            ));
                                        }
                                    }
                                    for &(idx, t) in &act_extra {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            h_refs.push((&t.a_ntt, &extra_p[idx], &t.coeffs[col - t.offset]));
                                        }
                                    }
                                    let (blk, j) = (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                    if let Some(ref a_lift) = a64_tower_lift {
                                        let g = [
                                            tb.gammas[0][blk].0,
                                            tb.gammas[1][blk].0,
                                            tb.gammas[2][blk].0,
                                        ];
                                        if h_refs.is_empty() && h_owned.is_empty() {
                                            dst.write(unsafe {
                                                l0_kernels::neon::comb3_rq_ntt_neon(g, &a_lift[j])
                                            });
                                        } else {
                                            let mut base = l0_kernels::mac_hybrid_ntt(&h_refs, &h_owned);
                                            unsafe {
                                                l0_kernels::neon::mac3_rq_ntt_neon(&mut base.0, g, &a_lift[j]);
                                            }
                                            dst.write(base);
                                        }
                                    } else {
                                        for k in 0..JL_LIFTS {
                                            h_refs.push((&tower_ag[blk][k], &tower_p[blk][k], &tb.block_ntt[k][j]));
                                        }
                                        dst.write(l0_kernels::mac_hybrid_ntt(&h_refs, &h_owned));
                                    }
                                }
                            } else {
                                let a_lift = a64_tower_lift.as_ref().unwrap();
                                for (off, dst) in phi_sub.iter_mut().enumerate() {
                                    let col = sub_lo + off;
                                    u_refs.clear();
                                    u_owned.clear();
                                    for &(_, t) in &act_prg {
                                        if col >= t.offset && col < t.offset + t.len {
                                            let mut elt = RqNtt::zero();
                                            t.domain.expand_ntt_into(&prg_keys[t.key_idx], t.row_idx, col - t.offset, &mut elt);
                                            u_owned.push((&t.a_ntt, elt));
                                        }
                                    }
                                    for &(_, t) in &act_dense {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            u_owned.push((
                                                &t.a_ntt,
                                                l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                            ));
                                        }
                                    }
                                    for &(_, t) in &act_extra {
                                        if col >= t.offset && col < t.offset + t.coeffs.len() {
                                            u_refs.push((&t.a_ntt, &t.coeffs[col - t.offset]));
                                        }
                                    }
                                    let (blk, j) = (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                    let g = [
                                        tb.gammas[0][blk].0,
                                        tb.gammas[1][blk].0,
                                        tb.gammas[2][blk].0,
                                    ];
                                    if u_refs.is_empty() && u_owned.is_empty() {
                                        dst.write(unsafe {
                                            l0_kernels::neon::comb3_rq_ntt_neon(g, &a_lift[j])
                                        });
                                    } else {
                                        let mut base = l0_kernels::mac_refs_and_owned_ntt(&u_refs, &u_owned);
                                        unsafe {
                                            l0_kernels::neon::mac3_rq_ntt_neon(&mut base.0, g, &a_lift[j]);
                                        }
                                        dst.write(base);
                                    }
                                }
                            }
                        }
                    }

                    // SAFETY: Every element of `phi_sub` was initialized above.
                    let sub_init: &mut [RqNtt] = unsafe {
                        core::slice::from_raw_parts_mut(
                            phi_sub.as_mut_ptr() as *mut RqNtt,
                            phi_sub.len(),
                        )
                    };
                    for t in &active_mles {
                        let start = sub_lo.max(t.offset);
                        let end = sub_hi.min(t.offset + t.len);
                        if start < end {
                            t.polys.accumulate_range_ntt(
                                &t.eq_lo,
                                &t.eq_hi,
                                t.lo_bits,
                                t.mask_lo,
                                start - t.offset,
                                &mut sub_init[(start - sub_lo)..(end - sub_lo)],
                            );
                        }
                    }
                }
                return;
            }
            let active_prg: Vec<&PrgDesc> = prg_terms
                .iter()
                .filter(|t| t.offset < col_hi && t.offset + t.len > col_lo)
                .collect();
            let active_dense: Vec<&DenseDesc<'_>> = dense_terms
                .iter()
                .filter(|t| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                .collect();
            let active_extra: Vec<&ExtraNttTerm<'_>> = extra
                .iter()
                .filter(|t| t.offset < col_hi && t.offset + t.coeffs.len() > col_lo)
                .collect();

            if !legacy {
                let active_mles: Vec<&CollapsedMleDesc> = collapsed_mles
                    .iter()
                    .filter(|t| t.offset < col_hi && t.offset + t.len > col_lo)
                    .collect();
                let mut refs_buf: Vec<(&RqNtt, &RqNtt)> =
                    Vec::with_capacity(active_extra.len() + JL_LIFTS);
                let mut owned_buf: Vec<(&RqNtt, RqNtt)> =
                    Vec::with_capacity(active_prg.len() + active_dense.len() + JL_LIFTS);

                for (sub_idx, phi_sub) in phi_slice.chunks_mut(NTT_L1_SUBTILE).enumerate() {
                    let sub_lo = col_lo + sub_idx * NTT_L1_SUBTILE;
                    let sub_hi = sub_lo + phi_sub.len();
                    match lift_src {
                        LiftSource::Ntt(lifts_ntt) => {
                            for (off, dst) in phi_sub.iter_mut().enumerate() {
                                let col = sub_lo + off;
                                refs_buf.clear();
                                owned_buf.clear();
                                for t in &active_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            t.domain.expand_ntt(
                                                &prg_keys[t.key_idx],
                                                t.row_idx,
                                                col - t.offset,
                                            ),
                                        ));
                                    }
                                }
                                for t in &active_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for k in 0..JL_LIFTS {
                                    refs_buf.push((&alpha_ntt[num_rows + k], &lifts_ntt[k][col]));
                                }
                                dst.write(l0_kernels::mac_refs_and_owned_ntt(
                                    &refs_buf, &owned_buf,
                                ));
                            }
                        }
                        LiftSource::Rq(lifts_phi) => {
                            for (off, dst) in phi_sub.iter_mut().enumerate() {
                                let col = sub_lo + off;
                                owned_buf.clear();
                                for t in &active_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            t.domain.expand_ntt(
                                                &prg_keys[t.key_idx],
                                                t.row_idx,
                                                col - t.offset,
                                            ),
                                        ));
                                    }
                                }
                                for t in &active_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for k in 0..JL_LIFTS {
                                    owned_buf.push((
                                        &alpha_ntt[num_rows + k],
                                        l0_kernels::rq_forward(&lifts_phi[k][col]),
                                    ));
                                }
                                dst.write(l0_kernels::mac_refs_and_owned_ntt(&[], &owned_buf));
                            }
                        }
                        LiftSource::FusedJl { expander, .. } => {
                            let FusedLifts::Tower(tb) = expander else { unreachable!() };
                            for (off, dst) in phi_sub.iter_mut().enumerate() {
                                let col = sub_lo + off;
                                refs_buf.clear();
                                owned_buf.clear();
                                for t in &active_prg {
                                    if col >= t.offset && col < t.offset + t.len {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            t.domain.expand_ntt(
                                                &prg_keys[t.key_idx],
                                                t.row_idx,
                                                col - t.offset,
                                            ),
                                        ));
                                    }
                                }
                                for t in &active_dense {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        owned_buf.push((
                                            &t.a_ntt,
                                            l0_kernels::rq_forward(&t.coeffs[col - t.offset]),
                                        ));
                                    }
                                }
                                for t in &active_extra {
                                    if col >= t.offset && col < t.offset + t.coeffs.len() {
                                        refs_buf.push((&t.a_ntt, &t.coeffs[col - t.offset]));
                                    }
                                }
                                let (blk, j) =
                                    (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                                #[cfg(target_arch = "x86_64")]
                                if let Some(ref a_lift) = x86_tower_lift {
                                    let g = [
                                        tb.gammas[0][blk].0,
                                        tb.gammas[1][blk].0,
                                        tb.gammas[2][blk].0,
                                    ];
                                    if refs_buf.is_empty() && owned_buf.is_empty() {
                                        // SAFETY: `x86_tower_lift` verified AVX2 support.
                                        dst.write(unsafe {
                                            l0_kernels::x86_avx2::comb3_rq_ntt_avx2(g, &a_lift[j])
                                        });
                                    } else {
                                        let mut base = l0_kernels::mac_refs_and_owned_ntt(
                                            &refs_buf, &owned_buf,
                                        );
                                        // SAFETY: `x86_tower_lift` verified AVX2 support.
                                        unsafe {
                                            l0_kernels::x86_avx2::mac3_rq_ntt_avx2(
                                                &mut base.0,
                                                g,
                                                &a_lift[j],
                                            );
                                        }
                                        dst.write(base);
                                    }
                                    continue;
                                }
                                for k in 0..JL_LIFTS {
                                    refs_buf.push((&tower_ag[blk][k], &tb.block_ntt[k][j]));
                                }
                                dst.write(l0_kernels::mac_refs_and_owned_ntt(
                                    &refs_buf, &owned_buf,
                                ));
                            }
                        }
                    }

                    // SAFETY: Every element of `phi_sub` was initialized above.
                    let sub_init: &mut [RqNtt] = unsafe {
                        core::slice::from_raw_parts_mut(
                            phi_sub.as_mut_ptr() as *mut RqNtt,
                            phi_sub.len(),
                        )
                    };
                    for t in &active_mles {
                        let start = sub_lo.max(t.offset);
                        let end = sub_hi.min(t.offset + t.len);
                        if start < end {
                            t.polys.accumulate_range_ntt(
                                &t.eq_lo,
                                &t.eq_hi,
                                t.lo_bits,
                                t.mask_lo,
                                start - t.offset,
                                &mut sub_init[(start - sub_lo)..(end - sub_lo)],
                            );
                        }
                    }
                }
                return;
            }

            match lift_src {
                LiftSource::Ntt(lifts_ntt) => {
                    for (off, dst) in phi_slice.iter_mut().enumerate() {
                        let col = col_lo + off;
                        a_buf.clear();
                        b_buf.clear();
                        for t in &active_prg {
                            if col >= t.offset && col < t.offset + t.len {
                                a_buf.push(t.a_ntt);
                                b_buf.push(t.domain.expand_ntt(
                                    &prg_keys[t.key_idx],
                                    t.row_idx,
                                    col - t.offset,
                                ));
                            }
                        }
                        for t in &active_dense {
                            if col >= t.offset && col < t.offset + t.coeffs.len() {
                                a_buf.push(t.a_ntt);
                                b_buf.push(RqNtt::forward(&t.coeffs[col - t.offset]));
                            }
                        }
                        for k in 0..JL_LIFTS {
                            a_buf.push(alpha_ntt[num_rows + k]);
                            b_buf.push(lifts_ntt[k][col]);
                        }
                        let mut acc = RqNttAcc::new();
                        acc.mac_slice(a_buf, b_buf);
                        dst.write(acc.finish_ntt());
                    }
                }
                LiftSource::Rq(lifts_phi) => {
                    for (off, dst) in phi_slice.iter_mut().enumerate() {
                        let col = col_lo + off;
                        a_buf.clear();
                        b_buf.clear();
                        for t in &active_prg {
                            if col >= t.offset && col < t.offset + t.len {
                                a_buf.push(t.a_ntt);
                                b_buf.push(t.domain.expand_ntt(
                                    &prg_keys[t.key_idx],
                                    t.row_idx,
                                    col - t.offset,
                                ));
                            }
                        }
                        for t in &active_dense {
                            if col >= t.offset && col < t.offset + t.coeffs.len() {
                                a_buf.push(t.a_ntt);
                                b_buf.push(RqNtt::forward(&t.coeffs[col - t.offset]));
                            }
                        }
                        for k in 0..JL_LIFTS {
                            a_buf.push(alpha_ntt[num_rows + k]);
                            b_buf.push(RqNtt::forward(&lifts_phi[k][col]));
                        }
                        let mut acc = RqNttAcc::new();
                        acc.mac_slice(a_buf, b_buf);
                        dst.write(acc.finish_ntt());
                    }
                }
                LiftSource::FusedJl { expander, .. } => {
                    let FusedLifts::Tower(tb) = expander else { unreachable!() };
                    for (off, dst) in phi_slice.iter_mut().enumerate() {
                        let col = col_lo + off;
                        a_buf.clear();
                        b_buf.clear();
                        for t in &active_prg {
                            if col >= t.offset && col < t.offset + t.len {
                                a_buf.push(t.a_ntt);
                                b_buf.push(t.domain.expand_ntt(
                                    &prg_keys[t.key_idx],
                                    t.row_idx,
                                    col - t.offset,
                                ));
                            }
                        }
                        for t in &active_dense {
                            if col >= t.offset && col < t.offset + t.coeffs.len() {
                                a_buf.push(t.a_ntt);
                                b_buf.push(RqNtt::forward(&t.coeffs[col - t.offset]));
                            }
                        }
                        for t in &active_extra {
                            if col >= t.offset && col < t.offset + t.coeffs.len() {
                                a_buf.push(t.a_ntt);
                                b_buf.push(t.coeffs[col - t.offset]);
                            }
                        }
                        let (blk, j) = (col / jl::JL_TOWER_BLOCK, col % jl::JL_TOWER_BLOCK);
                        for k in 0..JL_LIFTS {
                            a_buf.push(tower_ag[blk][k]);
                            b_buf.push(tb.block_ntt[k][j]);
                        }
                        let mut acc = RqNttAcc::new();
                        acc.mac_slice(a_buf, b_buf);
                        dst.write(acc.finish_ntt());
                    }
                }
            }

            // SAFETY: Every element of `phi_slice` was written by the match arm above.
            let phi_init: &mut [RqNtt] = unsafe {
                core::slice::from_raw_parts_mut(
                    phi_slice.as_mut_ptr() as *mut RqNtt,
                    phi_slice.len(),
                )
            };
            for t in &collapsed_mles {
                let start = col_lo.max(t.offset);
                let end = col_hi.min(t.offset + t.len);
                if start < end {
                    t.polys.accumulate_range_ntt(
                        &t.eq_lo,
                        &t.eq_hi,
                        t.lo_bits,
                        t.mask_lo,
                        start - t.offset,
                        &mut phi_init[(start - col_lo)..(end - col_lo)],
                    );
                }
            }
        };

        if workers <= 1 || wl < 128 {
            let mut a_buf = Vec::new();
            let mut b_buf = Vec::new();
            if legacy {
                run_col_slice(w0, &mut phi_ntt_uninit, &mut a_buf, &mut b_buf);
            } else {
                for (tile_idx, phi_tile) in phi_ntt_uninit.chunks_mut(256).enumerate() {
                    run_col_slice(w0 + tile_idx * 256, phi_tile, &mut a_buf, &mut b_buf);
                }
            }
        } else {
            let tile_len = 256usize.min(wl.div_ceil(workers)).max(1);
            let n_buckets = crate::pool::split_parts(wl.div_ceil(tile_len), workers);
            let mut buckets: Vec<Vec<(usize, &mut [core::mem::MaybeUninit<RqNtt>])>> =
                (0..n_buckets).map(|_| Vec::new()).collect();
            for (tile_idx, phi_tile) in phi_ntt_uninit.chunks_mut(tile_len).enumerate() {
                buckets[tile_idx % n_buckets].push((w0 + tile_idx * tile_len, phi_tile));
            }
            let run_ref = &run_col_slice;
            let non_empty: Vec<Vec<(usize, &mut [core::mem::MaybeUninit<RqNtt>])>> =
                buckets.into_iter().filter(|b| !b.is_empty()).collect();
            crate::pool::par_for_each(workers, non_empty, |_, tiles| {
                let mut a_buf = Vec::new();
                let mut b_buf = Vec::new();
                for (col_lo, phi_tile) in tiles {
                    run_ref(col_lo, phi_tile, &mut a_buf, &mut b_buf);
                }
            });
        }
        // SAFETY: Pass 1 wrote every slot `0..wl` of `phi_ntt_uninit`.
        let mut phi_ntt = unsafe { crate::pool::assume_init_vec(phi_ntt_uninit) };
        crate::vtime::add("ntt_agg_pass1", t_ntt_p1.elapsed().as_secs_f64());
        let t_ntt_p2 = Instant::now();

        // Helper for Pass-2 paired split-response terms directly in NTT domain.
        #[allow(clippy::too_many_arguments)]
        fn apply_split_pair_ntt<FCompute>(
            phi: &mut [RqNtt],
            w0: usize,
            offset0: usize,
            offset1: usize,
            len: usize,
            scale1: F,
            threads: usize,
            compute_col: FCompute,
        ) where
            FCompute: Fn(usize, &mut Vec<RqNtt>) -> RqNtt + Sync,
        {
            let use_s1 = scale1 != F::ZERO;
            if w0 != 0 || offset0.max(offset1) + len > phi.len() {
                // Window: only the targets inside `[w0, w0 + phi.len())`.
                let wl = phi.len();
                let inside = |t: usize| t >= w0 && t < w0 + wl;
                let mut b_buf = Vec::new();
                for j in 0..len {
                    let (in0, in1) = (inside(offset0 + j), use_s1 && inside(offset1 + j));
                    if !in0 && !in1 {
                        continue;
                    }
                    let v = compute_col(j, &mut b_buf);
                    if in0 {
                        add_rq_ntt(&mut phi[offset0 + j - w0], &v);
                    }
                    if in1 {
                        add_rq_ntt(&mut phi[offset1 + j - w0], &v.scale(scale1));
                    }
                }
                return;
            }
            let disjoint = offset0 + len <= offset1 || offset1 + len <= offset0;
            let workers = threads.max(1).min(len.max(1));
            if !disjoint || workers <= 1 || len < 64 {
                let mut b_buf = Vec::new();
                for j in 0..len {
                    let v = compute_col(j, &mut b_buf);
                    add_rq_ntt(&mut phi[offset0 + j], &v);
                    if use_s1 {
                        add_rq_ntt(&mut phi[offset1 + j], &v.scale(scale1));
                    }
                }
                return;
            }
            let (s0, s1) = if offset0 < offset1 {
                let (left, right) = phi.split_at_mut(offset1);
                (&mut left[offset0..offset0 + len], &mut right[..len])
            } else {
                let (left, right) = phi.split_at_mut(offset0);
                (&mut right[..len], &mut left[offset1..offset1 + len])
            };
            let chunk = crate::pool::split_len(len, workers);
            let compute_ref = &compute_col;
            let items: Vec<(&mut [RqNtt], &mut [RqNtt])> =
                s0.chunks_mut(chunk).zip(s1.chunks_mut(chunk)).collect();
            crate::pool::par_for_each(workers, items, |idx, (c0, c1)| {
                let base = idx * chunk;
                let mut b_buf = Vec::new();
                for off in 0..c0.len() {
                    let v = compute_ref(base + off, &mut b_buf);
                    add_rq_ntt(&mut c0[off], &v);
                    if use_s1 {
                        add_rq_ntt(&mut c1[off], &v.scale(scale1));
                    }
                }
            });
        }

        // Pass 2: Paired split-response groups (PRG, Dense, Collapsed Tensor) in NTT domain.
        let prg_keys_ref = &prg_keys;
        for grp in &split_prg_groups {
            let rows_ref = &grp.rows;
            let a_vec: Vec<RqNtt> = rows_ref.iter().map(|&(_, _, _, a_ntt)| a_ntt).collect();
            let a_ref = &a_vec;
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            let a_prep: Option<Vec<l0_kernels::neon_u22::PreppedNttU22>> =
                if !legacy && l0_kernels::a64_l0_use_prepped_u22() && grp.len >= 16 {
                    Some(a_vec.iter().map(l0_kernels::neon_u22::PreppedNttU22::from_ntt).collect())
                } else {
                    None
                };
            apply_split_pair_ntt(
                &mut phi_ntt,
                w0,
                grp.offset0,
                grp.offset1,
                grp.len,
                grp.scale1,
                threads,
                |j, b_buf| {
                    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                    if !legacy {
                        if b_buf.len() < rows_ref.len() {
                            b_buf.resize(rows_ref.len(), RqNtt::zero());
                        }
                        for (slot, &(key_idx, domain, row_idx, _)) in
                            b_buf.iter_mut().zip(rows_ref.iter())
                        {
                            domain.expand_ntt_into(&prg_keys_ref[key_idx], row_idx, j, slot);
                        }
                        return l0_kernels::mac_hybrid_slice_ntt(
                            a_ref,
                            a_prep.as_deref(),
                            &b_buf[..rows_ref.len()],
                        );
                    }
                    b_buf.clear();
                    for &(key_idx, domain, row_idx, _) in rows_ref {
                        b_buf.push(domain.expand_ntt(&prg_keys_ref[key_idx], row_idx, j));
                    }
                    if !legacy {
                        return l0_kernels::mac_slices_ntt(a_ref, b_buf);
                    }
                    let mut acc = RqNttAcc::new();
                    acc.mac_slice(a_ref, b_buf);
                    acc.finish_ntt()
                },
            );
        }
        for d in &split_dense_terms {
            apply_split_pair_ntt(
                &mut phi_ntt,
                w0,
                d.offset0,
                d.offset1,
                d.coeffs.len(),
                d.scale1,
                threads,
                |j, _| d.a_ntt.mul(&RqNtt::forward(&d.coeffs[j])),
            );
        }
        for t in collapsed_split_tensors.iter().filter(|_| !full) {
            let targets = [(t.offset0, Some(&t.polys0)), (t.offset1, t.polys1.as_ref())];
            for (off, polys) in targets {
                let Some(polys) = polys else { continue };
                let (j0, j1) = (w0.saturating_sub(off).min(t.len), w1.saturating_sub(off).min(t.len));
                if j0 < j1 {
                    polys.accumulate_range_ntt(
                        &t.eq_lo, &t.eq_hi, t.lo_bits, t.mask_lo, j0,
                        &mut phi_ntt[off + j0 - w0..off + j1 - w0],
                    );
                }
            }
        }
        for t in collapsed_split_tensors.iter().filter(|_| full) {
            if let Some(ref p1) = t.polys1 {
                let disjoint = t.offset0 + t.len <= t.offset1 || t.offset1 + t.len <= t.offset0;
                let split_workers = threads.max(1).min(t.len.div_ceil(32).max(1));
                if !disjoint || split_workers <= 1 || t.len < 64 {
                    if disjoint {
                        let (s0, s1) = if t.offset0 < t.offset1 {
                            let (left, right) = phi_ntt.split_at_mut(t.offset1);
                            (&mut left[t.offset0..t.offset0 + t.len], &mut right[..t.len])
                        } else {
                            let (left, right) = phi_ntt.split_at_mut(t.offset0);
                            (&mut right[..t.len], &mut left[t.offset1..t.offset1 + t.len])
                        };
                        t.polys0.accumulate_split_range_ntt(
                            p1, &t.eq_lo, &t.eq_hi, t.lo_bits, t.mask_lo, 0, s0, s1,
                        );
                    } else {
                        for j in 0..t.len {
                            let ej = t.eq_hi[j >> t.lo_bits].mul(t.eq_lo[j & t.mask_lo]);
                            let e = ej.to_base_coeffs();
                            t.polys0.mac_scalar_into(&mut phi_ntt[t.offset0 + j].0, e);
                            p1.mac_scalar_into(&mut phi_ntt[t.offset1 + j].0, e);
                        }
                    }
                } else {
                    let (s0, s1) = if t.offset0 < t.offset1 {
                        let (left, right) = phi_ntt.split_at_mut(t.offset1);
                        (&mut left[t.offset0..t.offset0 + t.len], &mut right[..t.len])
                    } else {
                        let (left, right) = phi_ntt.split_at_mut(t.offset0);
                        (&mut right[..t.len], &mut left[t.offset1..t.offset1 + t.len])
                    };
                    let chunk = t.len.div_ceil(split_workers);
                    let eq_lo = &t.eq_lo;
                    let eq_hi = &t.eq_hi;
                    let lo_bits = t.lo_bits;
                    let mask_lo = t.mask_lo;
                    let p0 = &t.polys0;
                    let items: Vec<(&mut [RqNtt], &mut [RqNtt])> =
                        s0.chunks_mut(chunk).zip(s1.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(split_workers, items, |idx, (c0, c1)| {
                        p0.accumulate_split_range_ntt(
                            p1,
                            eq_lo,
                            eq_hi,
                            lo_bits,
                            mask_lo,
                            idx * chunk,
                            c0,
                            c1,
                        );
                    });
                }
            } else {
                let s0 = &mut phi_ntt[t.offset0..t.offset0 + t.len];
                let split_workers = threads.max(1).min(t.len.div_ceil(32).max(1));
                if split_workers <= 1 || t.len < 64 {
                    t.polys0.accumulate_range_ntt(
                        &t.eq_lo, &t.eq_hi, t.lo_bits, t.mask_lo, 0, s0,
                    );
                } else {
                    let chunk = t.len.div_ceil(split_workers);
                    let eq_lo = &t.eq_lo;
                    let eq_hi = &t.eq_hi;
                    let lo_bits = t.lo_bits;
                    let mask_lo = t.mask_lo;
                    let p0 = &t.polys0;
                    crate::pool::par_chunks_mut(split_workers, s0, chunk, |idx, c0| {
                        p0.accumulate_range_ntt(
                            eq_lo,
                            eq_hi,
                            lo_bits,
                            mask_lo,
                            idx * chunk,
                            c0,
                        );
                    });
                }
            }
        }

        // Pass 3: Sparse gadget terms directly in NTT domain.
        for (r_idx, term) in gadget_terms {
            term.accumulate_gadget_scaled_into_ntt(&alpha_ntt[r_idx], &mut phi_ntt, w0);
        }
        crate::vtime::add("ntt_agg_pass2", t_ntt_p2.elapsed().as_secs_f64());
        for (g_ntt, term) in ct_extra_terms {
            term.accumulate_gadget_scaled_into_ntt(&g_ntt, &mut phi_ntt, w0);
        }

        (phi_ntt, b_agg)
    }

    /// Aggregate all `rows` of `self` together with the three lifted projection rows
    /// `(lifts_phi[0..3], lifts_b[0..3])` using ring challenges `alpha[0..rows.len() + 3]`,
    /// returning `(phi_chunks, b_agg)` partitioned into `r` chunks of width `m` with strict
    /// zeros on the padded tail `[num_vars, r * m)`.
    pub fn aggregate_with_lifts(
        &self,
        lifts_phi: &[Vec<Rq>; JL_LIFTS],
        lifts_b: &[Rq; JL_LIFTS],
        alpha: &[Rq],
        r: usize,
        m: usize,
    ) -> (Vec<Vec<Rq>>, Rq) {
        self.aggregate_with_lifts_with_threads(lifts_phi, lifts_b, alpha, r, m, 1)
    }

    /// Generate a deterministic random satisfiable dense `LinearRelation` and witness `y`
    /// with coefficients uniform in `[-coeff_bound, coeff_bound]` and exact `beta_l2 = ceil(||y||_2)`.
    pub fn random_satisfiable(
        num_vars: usize,
        num_ring_rows: usize,
        num_ct_rows: usize,
        coeff_bound: i16,
        seed: u64,
    ) -> (Self, Vec<[i16; D]>) {
        Self::random_satisfiable_structured(
            num_vars,
            0,
            num_ring_rows,
            num_ct_rows,
            coeff_bound,
            seed,
        )
    }

    /// Generate a deterministic random satisfiable `LinearRelation` combining streaming PRG matrix
    /// rows, dense ring rows, and dense constant-term rows, along with a satisfying witness `y`.
    pub fn random_satisfiable_structured(
        num_vars: usize,
        num_prg_rows: usize,
        num_dense_rows: usize,
        num_ct_rows: usize,
        coeff_bound: i16,
        seed: u64,
    ) -> (Self, Vec<[i16; D]>) {
        assert!(coeff_bound >= 0, "coeff_bound must be non-negative");
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let span = 2 * (coeff_bound as u64) + 1;

        let y: Vec<[i16; D]> = (0..num_vars)
            .map(|_| {
                let mut poly = [0i16; D];
                for c in &mut poly {
                    *c = ((splitmix64(&mut st) % span) as i64 - (coeff_bound as i64)) as i16;
                }
                poly
            })
            .collect();

        let beta_l2 = ceil_isqrt(jl::witness_l2_sq(&y)) as u64;
        let mut rows = Vec::with_capacity(num_prg_rows + num_dense_rows);

        if num_prg_rows > 0 {
            let prg_seed = splitmix64(&mut st);
            for row_idx in 0..num_prg_rows {
                let term = RowTerm::PrgMatrixRow {
                    seed: prg_seed,
                    domain: MatrixDomain::Ntt,
                    row_idx,
                    offset: 0,
                    len: num_vars,
                    scale: F::ONE,
                };
                let mut rhs = [F::ZERO; D];
                term.eval_into(&y, &mut rhs);
                rows.push(LinearRow::new(vec![term], Rq(rhs)));
            }
        }

        for _ in 0..num_dense_rows {
            let coeffs: Vec<Rq> = (0..num_vars).map(|_| random_rq(&mut st)).collect();
            let rhs = inner_product_rq_i16(&coeffs, &y);
            rows.push(LinearRow::dense(coeffs, rhs));
        }

        let mut ct_rows = Vec::with_capacity(num_ct_rows);
        for _ in 0..num_ct_rows {
            let coeffs: Vec<Rq> = (0..num_vars).map(|_| random_rq(&mut st)).collect();
            let rhs = inner_product_rq_i16(&coeffs, &y).0[0];
            ct_rows.push(CtRow::dense(coeffs, rhs));
        }

        let rel = LinearRelation { num_vars, beta_l2, rows, ct_rows };
        (rel, y)
    }
}

/// Sample a deterministic uniform ring element using SplitMix64 (for synthetic test fixtures).
fn random_rq(state: &mut u64) -> Rq {
    let mut coeffs = [F::ZERO; D];
    for c in &mut coeffs {
        *c = F::from_u64(splitmix64(state));
    }
    Rq(coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_signed_i16_mac_matches_schoolbook() {
        let mut st = 0x1111_2222_3333_4444u64;
        for _ in 0..64 {
            let a = random_rq(&mut st);
            let mut s = [0i16; D];
            for c in &mut s {
                *c = splitmix64(&mut st) as i16;
            }
            let mut pos = [0u128; D];
            let mut neg = [0u128; D];
            mac_signed_i16_lazy_acc(&a, &s, &mut pos, &mut neg);
            let mut lazy = [F::ZERO; D];
            reduce_pos_neg_into(&pos, &neg, &mut lazy);

            let mut schoolbook = [F::ZERO; D];
            a.mac_into(&decomp::i16_poly_to_rq(&s), &mut schoolbook);
            assert_eq!(lazy, schoolbook);
        }

        // Extreme i16::MIN and i16::MAX across 64 summed ring elements.
        let row: Vec<Rq> = (0..64).map(|_| random_rq(&mut st)).collect();
        let mut y = vec![[i16::MIN; D]; 64];
        for i in (1..64).step_by(2) {
            y[i] = [i16::MAX; D];
        }
        let fast = inner_product_rq_i16(&row, &y);
        let mut exact = [F::ZERO; D];
        for (a, s) in row.iter().zip(y.iter()) {
            a.mac_into(&decomp::i16_poly_to_rq(s), &mut exact);
        }
        assert_eq!(fast.0, exact);
    }

    #[test]
    fn structured_terms_match_dense_expansion() {
        let mut st = 0xA5A5_5A5A_1234_5678u64;
        let num_vars = 30usize;
        let y: Vec<[i16; D]> = (0..num_vars)
            .map(|_| {
                let mut p = [0i16; D];
                for c in &mut p {
                    *c = ((splitmix64(&mut st) % 2049) as i64 - 1024) as i16;
                }
                p
            })
            .collect();

        let seed = 0xBEEF_0001u64;
        let scale_prg = F::from_u64(1024);
        let scale_dense = F::from_u64(550);
        let dense_vec: Vec<Rq> = (0..6).map(|_| random_rq(&mut st)).collect();
        let w0 = random_rq(&mut st);
        let w1 = random_rq(&mut st);

        let terms = vec![
            RowTerm::PrgMatrixRow {
                seed,
                domain: MatrixDomain::Coeff,
                row_idx: 3,
                offset: 0,
                len: 10,
                scale: scale_prg,
            },
            RowTerm::DenseScaled {
                offset: 10,
                scale: scale_dense,
                coeffs: dense_vec.clone(),
            },
            RowTerm::GadgetWeighted {
                log_base: decomp::INTERNAL_LOG_BASE,
                digits: decomp::INTERNAL_DIGITS,
                entries: vec![(16, w0), (22, w1)],
            },
        ];

        // Build explicit dense vector equivalent to the sum of all three structured terms.
        let mut dense_full = vec![Rq::zero(); num_vars];
        let key = Aes128Key::from_seed(seed);
        for col in 0..10 {
            dense_full[col] = scale_rq(&key.expand_ring_elt(3, col), scale_prg);
        }
        for j in 0..6 {
            dense_full[10 + j] = scale_rq(&dense_vec[j], scale_dense);
        }
        let base_f = F::from_u64(1u64 << decomp::INTERNAL_LOG_BASE);
        for &(off, weight) in &[(16usize, w0), (22usize, w1)] {
            let mut pow = F::ONE;
            for d in 0..decomp::INTERNAL_DIGITS {
                dense_full[off + d] = scale_rq(&weight, pow);
                pow = pow.mul(base_f);
            }
        }

        // 1. Direct evaluation must match dense inner product.
        let row = LinearRow::new(terms.clone(), Rq::zero());
        assert_eq!(row.eval(&y).0, inner_product_rq_i16(&dense_full, &y).0);

        // 2. Ring-scaled accumulation must match dense alpha * row.
        let alpha = random_rq(&mut st);
        let mut phi_struct = vec![Rq::zero(); num_vars];
        row.accumulate_scaled_into(&alpha, &mut phi_struct);
        let mut phi_dense = vec![Rq::zero(); num_vars];
        for col in 0..num_vars {
            phi_dense[col] = alpha.mul(&dense_full[col]);
        }
        for col in 0..num_vars {
            assert_eq!(phi_struct[col].0, phi_dense[col].0, "scaled col={col}");
        }

        // 3. Scalar-weighted accumulation must match dense w * row.
        let w = F::from_u64(splitmix64(&mut st));
        let ct_row = CtRow::new(terms, F::ZERO);
        let mut ct_struct = vec![Rq::zero(); num_vars];
        ct_row.accumulate_scalar_into(w, &mut ct_struct);
        for col in 0..num_vars {
            assert_eq!(ct_struct[col].0, scale_rq(&dense_full[col], w).0, "scalar col={col}");
        }
    }

    #[test]
    fn random_satisfiable_passes_and_detects_tamper() {
        let (rel, y) = LinearRelation::random_satisfiable(32, 5, 3, 256, 0x1234_5678);
        assert!(rel.check_witness(&y));

        // Mutating a single coefficient breaks linear checks.
        let mut y_bad = y.clone();
        y_bad[7][19] = y_bad[7][19].wrapping_add(1);
        assert!(!rel.check_witness(&y_bad));

        // Mutating a single ring-row RHS fails check_witness.
        let mut rel_bad_rhs = rel.clone();
        rel_bad_rhs.rows[2].rhs.0[11] = rel_bad_rhs.rows[2].rhs.0[11].add(F::ONE);
        assert!(!rel_bad_rhs.check_witness(&y));

        // Mutating a single ct-row RHS fails check_witness.
        let mut rel_bad_ct = rel.clone();
        rel_bad_ct.ct_rows[1].rhs = rel_bad_ct.ct_rows[1].rhs.add(F::ONE);
        assert!(!rel_bad_ct.check_witness(&y));

        // Tightening beta_l2 below ||y||_2 fails check_witness while check_linear_only still holds.
        let mut rel_tight = rel.clone();
        rel_tight.beta_l2 -= 1;
        assert!(rel_tight.check_linear_only(&y));
        assert!(!rel_tight.check_witness(&y));

        // Wrong witness length is rejected.
        assert!(!rel.check_witness(&y[..y.len() - 1]));
    }

    #[test]
    fn aggregate_with_lifts_preserves_inner_product_and_zero_pads_tail() {
        let (rel, y) =
            LinearRelation::random_satisfiable_structured(37, 4, 3, 0, 512, 0xCAFE_BABE);
        assert!(rel.check_witness(&y));

        let mut st = 0x7777_8888_9999_AAAAu64;
        let lifts_phi: [Vec<Rq>; JL_LIFTS] = [
            (0..rel.num_vars).map(|_| random_rq(&mut st)).collect(),
            (0..rel.num_vars).map(|_| random_rq(&mut st)).collect(),
            (0..rel.num_vars).map(|_| random_rq(&mut st)).collect(),
        ];
        let lifts_b: [Rq; JL_LIFTS] = [
            inner_product_rq_i16(&lifts_phi[0], &y),
            inner_product_rq_i16(&lifts_phi[1], &y),
            inner_product_rq_i16(&lifts_phi[2], &y),
        ];
        let alpha: Vec<Rq> = (0..rel.rows.len() + JL_LIFTS)
            .map(|_| random_rq(&mut st))
            .collect();

        let r = 5usize;
        let m = rel.num_vars.div_ceil(r); // 8, so r * m = 40 (3 padded tail slots)
        let (chunks, b_agg) = rel.aggregate_with_lifts(&lifts_phi, &lifts_b, &alpha, r, m);
        assert_eq!(chunks.len(), r);
        assert!(chunks.iter().all(|c| c.len() == m));

        // Tail slots 37, 38, 39 must be identically zero.
        for idx in rel.num_vars..(r * m) {
            assert_eq!(chunks[idx / m][idx % m].0, Rq::zero().0, "tail slot {idx} not zero");
        }

        // Check sum_i <chunks[i], s_i> == b_agg.
        let mut lhs = [F::ZERO; D];
        for i in 0..r {
            let lo = i * m;
            let hi = (lo + m).min(rel.num_vars);
            if lo < hi {
                let part = inner_product_rq_i16(&chunks[i][..(hi - lo)], &y[lo..hi]);
                for k in 0..D {
                    lhs[k] = lhs[k].add(part.0[k]);
                }
            }
        }
        assert_eq!(lhs, b_agg.0);
    }

    #[test]
    fn tensor_eval_fq4_and_gadget_scalar_match_dense_bridge() {
        use crate::bridge::{build_ring_eval_vectors_fq4, conjugate_fq4};

        let mut st = 0x3141_5926_5358_9793u64;
        let ell_m = 4usize; // m = 16
        let m = 1usize << ell_m;
        let r = 5usize;
        let ell_r = 3usize;
        let rho: Vec<Fq4> = (0..(6 + ell_m + ell_r))
            .map(|_| {
                Fq4::from_base_coeffs(
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                )
            })
            .collect();

        let (bout, bins) = build_ring_eval_vectors_fq4(&rho, m, r);
        let e_coeff_vec = eq_table_ext(&rho[0..6]);
        let mut e_coeff = [Fq4::ZERO; D];
        e_coeff.copy_from_slice(&e_coeff_vec);
        let g_arr = conjugate_fq4(&e_coeff);
        let mut g_c = [[F::ZERO; D]; 4];
        for k in 0..D {
            let c = g_arr[k].to_base_coeffs();
            for s in 0..4 {
                g_c[s][k] = c[s];
            }
        }
        let g_rq4 = Rq4 { c: [Rq(g_c[0]), Rq(g_c[1]), Rq(g_c[2]), Rq(g_c[3])] };

        let num_vars = 2 * m + 8 * r;
        let y: Vec<[i16; D]> = (0..num_vars)
            .map(|_| {
                let mut p = [0i16; D];
                for c in &mut p {
                    *c = ((splitmix64(&mut st) % 1025) as i64 - 512) as i16;
                }
                p
            })
            .collect();

        let alpha = random_rq(&mut st);
        let w_scalar = F::from_u64(splitmix64(&mut st));
        let scale = F::from_u64(1024);

        // Verify TensorEvalFq4 against dense `bins[limb]` for all 4 limbs.
        for limb in 0..4u8 {
            let term = RowTerm::TensorEvalFq4 {
                g: g_rq4,
                rho_in: rho[6..6 + ell_m].to_vec(),
                limb,
                offset: 0,
                scale,
            };
            assert!(term.in_bounds(num_vars));
            let dense = RowTerm::DenseScaled {
                offset: 0,
                scale,
                coeffs: bins[limb as usize].clone(),
            };

            let mut ev_t = [F::ZERO; D];
            let mut ev_d = [F::ZERO; D];
            term.eval_into(&y, &mut ev_t);
            dense.eval_into(&y, &mut ev_d);
            assert_eq!(ev_t, ev_d, "TensorEvalFq4 eval mismatch limb={limb}");

            let mut phi_t = vec![Rq::zero(); num_vars];
            let mut phi_d = vec![Rq::zero(); num_vars];
            term.accumulate_scaled_into(&alpha, &mut phi_t);
            dense.accumulate_scaled_into(&alpha, &mut phi_d);
            for col in 0..num_vars {
                assert_eq!(phi_t[col].0, phi_d[col].0, "scaled limb={limb} col={col}");
            }

            let mut sc_t = vec![Rq::zero(); num_vars];
            let mut sc_d = vec![Rq::zero(); num_vars];
            term.accumulate_scalar_into(w_scalar, &mut sc_t);
            dense.accumulate_scalar_into(w_scalar, &mut sc_d);
            for col in 0..num_vars {
                assert_eq!(sc_t[col].0, sc_d[col].0, "scalar limb={limb} col={col}");
            }
        }

        // Verify GadgetScalarWeighted matches GadgetWeighted with scalar * 1_Rq weights.
        let scalars: Vec<(usize, F)> = (0..r)
            .map(|i| (2 * m + i * 8, fq4_limb_weights(bout[i], 2)[i % 4]))
            .collect();
        let rq_entries: Vec<(usize, Rq)> = scalars
            .iter()
            .map(|&(off, s)| (off, scale_rq(&rq_one(), s)))
            .collect();
        let g_scalar = RowTerm::GadgetScalarWeighted { log_base: 8, digits: 8, entries: scalars };
        let g_rq = RowTerm::GadgetWeighted { log_base: 8, digits: 8, entries: rq_entries };
        assert!(g_scalar.in_bounds(num_vars));

        let mut ev_s = [F::ZERO; D];
        let mut ev_r = [F::ZERO; D];
        g_scalar.eval_into(&y, &mut ev_s);
        g_rq.eval_into(&y, &mut ev_r);
        assert_eq!(ev_s, ev_r);

        let mut phi_s = vec![Rq::zero(); num_vars];
        let mut phi_r = vec![Rq::zero(); num_vars];
        g_scalar.accumulate_scaled_into(&alpha, &mut phi_s);
        g_rq.accumulate_scaled_into(&alpha, &mut phi_r);
        for col in 0..num_vars {
            assert_eq!(phi_s[col].0, phi_r[col].0);
        }

        let mut sw_s = vec![Rq::zero(); num_vars];
        let mut sw_r = vec![Rq::zero(); num_vars];
        g_scalar.accumulate_scalar_into(w_scalar, &mut sw_s);
        g_rq.accumulate_scalar_into(w_scalar, &mut sw_r);
        for col in 0..num_vars {
            assert_eq!(sw_s[col].0, sw_r[col].0);
        }

        // Verify derive_matrix_seed domain separation.
        let pp = [0xABu8; 32];
        assert_ne!(derive_matrix_seed(&pp, 0, b"cam_A0"), derive_matrix_seed(&pp, 0, b"cam_Bv"));
        assert_ne!(derive_matrix_seed(&pp, 0, b"cam_A0"), derive_matrix_seed(&pp, 1, b"cam_A0"));
    }

    #[test]
    fn split_row_terms_match_paired_single_terms_identically() {
        use crate::bridge::conjugate_fq4;

        let mut st = 0x5151_6262_7373_8484u64;
        let m = 32usize;
        let num_vars = 2 * m + 16;
        let scale1 = i64_to_f(1024);

        let y: Vec<[i16; D]> = (0..num_vars)
            .map(|_| {
                let mut p = [0i16; D];
                for c in &mut p {
                    *c = ((splitmix64(&mut st) % 2049) as i32 - 1024) as i16;
                }
                p
            })
            .collect();

        let dense_coeffs: Vec<Rq> = (0..m).map(|_| random_rq(&mut st)).collect();
        let rho_coeff: Vec<Fq4> = (0..6)
            .map(|_| {
                Fq4::from_base_coeffs(
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                )
            })
            .collect();
        let rho_in: Vec<Fq4> = (0..5)
            .map(|_| {
                Fq4::from_base_coeffs(
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                )
            })
            .collect();
        let e_coeff_vec = eq_table_ext(&rho_coeff);
        let mut e_coeff = [Fq4::ZERO; D];
        e_coeff.copy_from_slice(&e_coeff_vec);
        let g_arr = conjugate_fq4(&e_coeff);
        let mut g_c = [[F::ZERO; D]; 4];
        for k in 0..D {
            let limbs = g_arr[k].to_base_coeffs();
            for s in 0..4 {
                g_c[s][k] = limbs[s];
            }
        }
        let g = Rq4 { c: [Rq(g_c[0]), Rq(g_c[1]), Rq(g_c[2]), Rq(g_c[3])] };

        let rel_split = LinearRelation {
            num_vars,
            beta_l2: 1_000_000,
            rows: vec![
                LinearRow::new(
                    vec![RowTerm::PrgMatrixRowSplit {
                        seed: 0xAA01,
                        domain: MatrixDomain::Ntt,
                        row_idx: 0,
                        offset0: 8,
                        offset1: 8 + m,
                        len: m,
                        scale1,
                    }],
                    random_rq(&mut st),
                ),
                LinearRow::new(
                    vec![RowTerm::PrgMatrixRowSplit {
                        seed: 0xAA01,
                        domain: MatrixDomain::Ntt,
                        row_idx: 1,
                        offset0: 8,
                        offset1: 8 + m,
                        len: m,
                        scale1,
                    }],
                    random_rq(&mut st),
                ),
                LinearRow::new(
                    vec![RowTerm::DenseScaledSplit {
                        offset0: 8,
                        offset1: 8 + m,
                        scale1,
                        coeffs: dense_coeffs.clone(),
                    }],
                    random_rq(&mut st),
                ),
                LinearRow::new(
                    vec![RowTerm::TensorEvalFq4Split {
                        g,
                        rho_in: rho_in.clone(),
                        limb: 2,
                        offset0: 8,
                        offset1: 8 + m,
                        scale1,
                    }],
                    random_rq(&mut st),
                ),
            ],
            ct_rows: Vec::new(),
        };

        let rel_pair = LinearRelation {
            num_vars,
            beta_l2: 1_000_000,
            rows: vec![
                LinearRow::new(
                    vec![
                        RowTerm::PrgMatrixRow {
                            seed: 0xAA01,
                            domain: MatrixDomain::Ntt,
                            row_idx: 0,
                            offset: 8,
                            len: m,
                            scale: F::ONE,
                        },
                        RowTerm::PrgMatrixRow {
                            seed: 0xAA01,
                            domain: MatrixDomain::Ntt,
                            row_idx: 0,
                            offset: 8 + m,
                            len: m,
                            scale: scale1,
                        },
                    ],
                    rel_split.rows[0].rhs,
                ),
                LinearRow::new(
                    vec![
                        RowTerm::PrgMatrixRow {
                            seed: 0xAA01,
                            domain: MatrixDomain::Ntt,
                            row_idx: 1,
                            offset: 8,
                            len: m,
                            scale: F::ONE,
                        },
                        RowTerm::PrgMatrixRow {
                            seed: 0xAA01,
                            domain: MatrixDomain::Ntt,
                            row_idx: 1,
                            offset: 8 + m,
                            len: m,
                            scale: scale1,
                        },
                    ],
                    rel_split.rows[1].rhs,
                ),
                LinearRow::new(
                    vec![
                        RowTerm::DenseScaled {
                            offset: 8,
                            scale: F::ONE,
                            coeffs: dense_coeffs.clone(),
                        },
                        RowTerm::DenseScaled {
                            offset: 8 + m,
                            scale: scale1,
                            coeffs: dense_coeffs,
                        },
                    ],
                    rel_split.rows[2].rhs,
                ),
                LinearRow::new(
                    vec![
                        RowTerm::TensorEvalFq4 {
                            g,
                            rho_in: rho_in.clone(),
                            limb: 2,
                            offset: 8,
                            scale: F::ONE,
                        },
                        RowTerm::TensorEvalFq4 {
                            g,
                            rho_in,
                            limb: 2,
                            offset: 8 + m,
                            scale: scale1,
                        },
                    ],
                    rel_split.rows[3].rhs,
                ),
            ],
            ct_rows: Vec::new(),
        };

        // 1. Row evaluation equivalence.
        for (rs, rp) in rel_split.rows.iter().zip(rel_pair.rows.iter()) {
            assert_eq!(rs.eval(&y).0, rp.eval(&y).0);
            let alpha = random_rq(&mut st);
            let mut phi_s = vec![Rq::zero(); num_vars];
            let mut phi_p = vec![Rq::zero(); num_vars];
            rs.accumulate_scaled_into(&alpha, &mut phi_s);
            rp.accumulate_scaled_into(&alpha, &mut phi_p);
            for col in 0..num_vars {
                assert_eq!(phi_s[col].0, phi_p[col].0);
            }
            let w = F::from_u64(splitmix64(&mut st));
            let mut sw_s = vec![Rq::zero(); num_vars];
            let mut sw_p = vec![Rq::zero(); num_vars];
            for term in &rs.terms {
                term.accumulate_scalar_into(w, &mut sw_s);
            }
            for term in &rp.terms {
                term.accumulate_scalar_into(w, &mut sw_p);
            }
            for col in 0..num_vars {
                assert_eq!(sw_s[col].0, sw_p[col].0);
            }
        }

        // 2. Full aggregate_with_lifts_with_threads equivalence across thread counts (1 vs 4).
        let lifts_phi = [
            (0..num_vars).map(|_| random_rq(&mut st)).collect::<Vec<_>>(),
            (0..num_vars).map(|_| random_rq(&mut st)).collect::<Vec<_>>(),
            (0..num_vars).map(|_| random_rq(&mut st)).collect::<Vec<_>>(),
        ];
        let lifts_b = [random_rq(&mut st), random_rq(&mut st), random_rq(&mut st)];
        let alpha: Vec<Rq> = (0..rel_split.rows.len() + JL_LIFTS)
            .map(|_| random_rq(&mut st))
            .collect();

        let (ch_s1, b_s1) =
            rel_split.aggregate_with_lifts_with_threads(&lifts_phi, &lifts_b, &alpha, 4, 20, 1);
        let (ch_s4, b_s4) =
            rel_split.aggregate_with_lifts_with_threads(&lifts_phi, &lifts_b, &alpha, 4, 20, 4);
        let (ch_p4, b_p4) =
            rel_pair.aggregate_with_lifts_with_threads(&lifts_phi, &lifts_b, &alpha, 4, 20, 4);

        assert_eq!(b_s1.0, b_s4.0);
        assert_eq!(b_s1.0, b_p4.0);
        for i in 0..4 {
            for j in 0..20 {
                assert_eq!(ch_s1[i][j].0, ch_s4[i][j].0);
                assert_eq!(ch_s1[i][j].0, ch_p4[i][j].0);
            }
        }
    }

    #[test]
    fn derive_matrix_seed_256_domain_separation_and_aes_key() {
        let pp_a = [0xABu8; 32];
        let mut pp_b = pp_a;
        pp_b[0] ^= 0x01;

        let s0 = derive_matrix_seed_256(&pp_a, 0, b"cam_Bv_blind");
        let s1 = derive_matrix_seed_256(&pp_a, 0, b"cam_Bv");
        let s2 = derive_matrix_seed_256(&pp_a, 1, b"cam_Bv_blind");
        let s3 = derive_matrix_seed_256(&pp_b, 0, b"cam_Bv_blind");

        // Deterministic and separated across pp_seed, level, and role.
        assert_eq!(s0, derive_matrix_seed_256(&pp_a, 0, b"cam_Bv_blind"));
        assert_ne!(s0, s1);
        assert_ne!(s0, s2);
        assert_ne!(s0, s3);

        // Domain-separated from the legacy 64-bit matrix seed.
        let legacy = derive_matrix_seed(&pp_a, 0, b"cam_Bv_blind");
        assert_ne!(u64::from_le_bytes(s0[..8].try_into().unwrap()), legacy);

        // Feeds AES-128-CTR keys via SHAKE256 consistently with prg::Aes128Key::from_seed_256.
        let k_rel = derive_matrix_key_256(&pp_a, 0, b"cam_Bv_blind");
        let k_prg = Aes128Key::from_seed_256(&s0);
        let r0 = k_rel.expand_ring_elt(3, 5);
        let r1 = k_prg.expand_ring_elt(3, 5);
        assert_eq!(r0.0, r1.0);
        assert!(is_canonical_rq(&r0));
        assert_ne!(r0.0, derive_matrix_key_256(&pp_a, 0, b"cam_Bv").expand_ring_elt(3, 5).0);
    }

    #[test]
    fn monomial_packed_fq4_gadget_extracts_all_limbs_and_matches_dense() {
        let mut st = 0x2468_ACE0_1357_9BDFu64;
        let rand_fq4 = |s: &mut u64| -> Fq4 {
            Fq4::from_base_coeffs(
                F::from_u64(splitmix64(s)),
                F::from_u64(splitmix64(s)),
                F::from_u64(splitmix64(s)),
                F::from_u64(splitmix64(s)),
            )
        };

        // 1. Single-coefficient monomial extraction across all 64 polynomial positions.
        let p = random_rq(&mut st);
        for k in 0..D {
            let scale = F::from_u64(splitmix64(&mut st));
            let m = coeff_extract_monomial(k, scale);
            let prod = m.mul(&p);
            assert_eq!(prod.0[0], scale.mul(p.0[k]), "monomial coeff extraction failed at k={k}");
        }

        // 2. Multi-ring packed Fq4 scalars (25 scalars across 2 ring elements, with nonzero scalar_base).
        let total_scalars = 35usize;
        let scalar_base = 7usize;
        let local_scalars = 25usize;
        let all_scalars: Vec<Fq4> = (0..total_scalars).map(|_| rand_fq4(&mut st)).collect();
        let packed_rings = pack_fq4_scalars(&all_scalars);
        assert_eq!(packed_rings.len(), packed_fq4_rings(total_scalars));
        assert_eq!(unpack_fq4_scalars(&packed_rings, total_scalars), all_scalars);

        let log_base = 8u32;
        let digits = 8usize;
        let offset = 5usize;
        let mut y: Vec<[i16; D]> = vec![[0i16; D]; offset];
        for ring in &packed_rings {
            y.extend_from_slice(&decomp::dig_balanced(ring, log_base, digits));
        }
        let num_vars = y.len();
        let y_i32: Vec<[i32; D]> = y.iter().map(|p| p.map(|v| v as i32)).collect();

        let spec = PackedFq4GadgetSpec {
            offset,
            log_base,
            digits,
            scalar_base,
            num_scalars: local_scalars,
        };
        assert!(spec.in_bounds(num_vars));

        let weights: Vec<(usize, Fq4)> = (0..local_scalars)
            .map(|i| (i, rand_fq4(&mut st)))
            .collect();
        let expected_sum = weights.iter().fold(Fq4::ZERO, |acc, &(i, c)| {
            acc.add(c.mul(all_scalars[scalar_base + i]))
        });
        let expected_limbs = expected_sum.to_base_coeffs();

        let alpha = random_rq(&mut st);
        let w_scalar = F::from_u64(splitmix64(&mut st));
        for limb in 0..4u8 {
            let term = gadget_weighted_packed_fq4_term(&spec, &weights, limb);
            assert!(term.in_bounds(num_vars));

            let ct_row = CtRow::new(vec![term.clone()], expected_limbs[limb as usize]);
            assert_eq!(ct_row.eval_ct(&y), expected_limbs[limb as usize], "i16 limb={limb}");
            assert_eq!(ct_row.eval_ct_i32(&y_i32), expected_limbs[limb as usize], "i32 limb={limb}");

            // Compare accumulate_scalar_into and accumulate_scaled_into against direct evaluation.
            let mut phi_sc = vec![Rq::zero(); num_vars];
            term.accumulate_scalar_into(w_scalar, &mut phi_sc);
            assert_eq!(
                inner_product_rq_i16(&phi_sc, &y).0[0],
                w_scalar.mul(expected_limbs[limb as usize]),
                "scalar acc limb={limb}"
            );

            let mut phi_rq = vec![Rq::zero(); num_vars];
            term.accumulate_scaled_into(&alpha, &mut phi_rq);
            let mut direct_eval = [F::ZERO; D];
            term.eval_into(&y, &mut direct_eval);
            assert_eq!(
                inner_product_rq_i16(&phi_rq, &y).0,
                alpha.mul(&Rq(direct_eval)).0,
                "scaled acc limb={limb}"
            );
        }
    }

    #[test]
    fn mle_eval_fq4_and_schnorr_ct_rows_and_zk_row4_builders() {
        use crate::sumcheck_ext::{
            append_norm_slack_i16, exact_norm_num_vars, mle_eval_i16_rings_fq4,
            mle_eval_i32_rings_fq4, prove_exact_norm_zk_i16, prove_sign_schnorr,
            verify_exact_norm_zk, verify_sign_schnorr, QuadSchnorrMask4, Transcript,
        };
        use crate::zk::Shake256Rng;

        let mut st = 0x55AA_1122_3344_7788u64;
        let mut rng = Shake256Rng::from_seed(b"rel-zk-builders", &crate::zk::test_seed(b"test-seed"));

        // 1. MleEvalFq4 over non-power-of-two lengths (1, 7, 29, 64) for both i16 and i32.
        for &len in &[1usize, 7, 29, 64] {
            let ell = exact_norm_num_vars(len);
            let y16: Vec<[i16; D]> = (0..len)
                .map(|_| {
                    let mut p = [0i16; D];
                    for c in &mut p {
                        *c = ((splitmix64(&mut st) % 2001) as i64 - 1000) as i16;
                    }
                    p
                })
                .collect();
            let y32: Vec<[i32; D]> = (0..len)
                .map(|_| {
                    let mut p = [0i32; D];
                    for c in &mut p {
                        *c = ((splitmix64(&mut st) % 4_000_001) as i64 - 2_000_000) as i32;
                    }
                    p
                })
                .collect();
            let sigma: Vec<Fq4> = (0..ell)
                .map(|_| {
                    Fq4::from_base_coeffs(
                        F::from_u64(splitmix64(&mut st)),
                        F::from_u64(splitmix64(&mut st)),
                        F::from_u64(splitmix64(&mut st)),
                        F::from_u64(splitmix64(&mut st)),
                    )
                })
                .collect();
            let scale = Fq4::from_base_coeffs(
                F::from_u64(splitmix64(&mut st)),
                F::from_u64(splitmix64(&mut st)),
                F::from_u64(splitmix64(&mut st)),
                F::from_u64(splitmix64(&mut st)),
            );

            let expected16 = scale.mul(mle_eval_i16_rings_fq4(&y16, ell, &sigma)).to_base_coeffs();
            let expected32 = scale.mul(mle_eval_i32_rings_fq4(&y32, ell, &sigma)).to_base_coeffs();
            let terms = build_mle_eval_ct_terms(&sigma, scale, 0, len);
            let w_sc = F::from_u64(splitmix64(&mut st));
            for limb in 0..4 {
                assert!(terms[limb].in_bounds(len));
                let mut acc16 = [F::ZERO; D];
                terms[limb].eval_into(&y16, &mut acc16);
                assert_eq!(acc16[0], expected16[limb], "MleEvalFq4 i16 len={len} limb={limb}");

                let mut acc32 = [F::ZERO; D];
                terms[limb].eval_into_i32(&y32, &mut acc32);
                assert_eq!(acc32[0], expected32[limb], "MleEvalFq4 i32 len={len} limb={limb}");

                let mut phi = vec![Rq::zero(); len];
                terms[limb].accumulate_scalar_into(w_sc, &mut phi);
                assert_eq!(
                    inner_product_rq_i16(&phi, &y16).0[0],
                    w_sc.mul(expected16[limb]),
                    "MleEvalFq4 scalar acc len={len} limb={limb}"
                );
            }
        }

        // 2. Sign Schnorr 8 ct_rows completeness + wrong-sign rejection.
        let log_base = 11u32;
        let digits = 6usize;
        for sign in [-1i8, 1i8] {
            let sign_mask = QuadSchnorrMask4::sample_uniform(&mut rng);
            let mut tr_p = Transcript::new(b"test-sign-ct");
            let (s_proof, _) = prove_sign_schnorr(sign, &sign_mask, &mut tr_p);
            let mut tr_v = Transcript::new(b"test-sign-ct");
            let claim = verify_sign_schnorr(&s_proof, &mut tr_v).expect("sign schnorr verifies");

            let mut b_rq = Rq::zero();
            b_rq.0[0] = i64_to_f(sign as i64);
            let b_hat = decomp::dig_balanced(&b_rq, log_base, digits);
            let mask_rq = pack_fq4_scalars(&sign_mask.to_scalars());
            let mask_hat = decomp::dig_balanced(&mask_rq[0], log_base, digits);

            let mut w_vec = Vec::new();
            w_vec.extend_from_slice(&b_hat);
            w_vec.extend_from_slice(&mask_hat);
            let spec = PackedFq4GadgetSpec {
                offset: digits,
                log_base,
                digits,
                scalar_base: 0,
                num_scalars: 3,
            };
            let ct_rows = sign_schnorr_ct_rows(0, &spec, log_base, digits, &claim);
            let rel_s = LinearRelation {
                num_vars: w_vec.len(),
                beta_l2: 100_000,
                rows: Vec::new(),
                ct_rows: ct_rows.to_vec(),
            };
            assert!(rel_s.check_witness(&w_vec), "sign={sign} must satisfy 8 ct_rows");
            let w_i32: Vec<[i32; D]> = w_vec.iter().map(|p| p.map(|v| v as i32)).collect();
            assert!(rel_s.check_witness_i32(&w_i32));

            // Flipping sign in witness must fail binding ct_rows.
            let mut bad_w = w_vec.clone();
            let mut neg_b = Rq::zero();
            neg_b.0[0] = i64_to_f((-sign) as i64);
            let neg_b_hat = decomp::dig_balanced(&neg_b, log_base, digits);
            bad_w[..digits].copy_from_slice(&neg_b_hat);
            assert!(!rel_s.check_linear_only(&bad_w), "flipped sign must fail ct_rows");
        }

        // 3. Exact-norm SC_norm + Y-Schnorr 8 ct_rows completeness + tamper rejection.
        let body_rings = 9usize;
        let ell_norm = exact_norm_num_vars(body_rings + 1 + 4 * digits);
        let mask_rings = packed_fq4_rings(4 + 3 * ell_norm);
        let n_total = body_rings + mask_rings * digits + 1;
        assert!(n_total * D <= (1usize << ell_norm));

        let cubic_mask = CubicUniSumMask4::sample_uniform(&mut rng, ell_norm);
        let y_schnorr_mask = QuadSchnorrMask4::sample_uniform(&mut rng);
        let mut norm_scalars = cubic_mask.to_scalars();
        norm_scalars.extend_from_slice(&y_schnorr_mask.to_scalars());
        let packed_norm = pack_fq4_scalars(&norm_scalars);

        let mut y_body: Vec<[i16; D]> = (0..body_rings)
            .map(|_| {
                let mut p = [0i16; D];
                for c in &mut p {
                    *c = ((splitmix64(&mut st) % 257) as i64 - 128) as i16;
                }
                p
            })
            .collect();
        let norm_off = y_body.len();
        for ring in &packed_norm {
            y_body.extend_from_slice(&decomp::dig_balanced(ring, log_base, digits));
        }
        let beta = ceil_isqrt(jl::witness_l2_sq(&y_body)) as u64 + 100;
        let y_full = append_norm_slack_i16(&y_body, beta).expect("slack fits");
        assert_eq!(y_full.len(), n_total);

        let mut tr_np = Transcript::new(b"test-norm-ct");
        let (n_proof, _, _) =
            prove_exact_norm_zk_i16(&y_full, ell_norm, beta, &cubic_mask, &y_schnorr_mask, &mut tr_np);
        let mut tr_nv = Transcript::new(b"test-norm-ct");
        let n_claim =
            verify_exact_norm_zk(&n_proof, y_full.len(), ell_norm, beta, &mut tr_nv).unwrap();

        let norm_spec = PackedFq4GadgetSpec {
            offset: norm_off,
            log_base,
            digits,
            scalar_base: 0,
            num_scalars: 4 + 3 * ell_norm,
        };
        let norm_ct_rows = exact_norm_schnorr_ct_rows(y_full.len(), &norm_spec, &n_claim);
        let rel_n = LinearRelation {
            num_vars: y_full.len(),
            beta_l2: beta,
            rows: Vec::new(),
            ct_rows: norm_ct_rows.to_vec(),
        };
        assert!(rel_n.check_witness(&y_full), "honest witness must satisfy 8 SC_norm ct_rows");

        let mut y_tampered = y_full.clone();
        y_tampered[0][3] = y_tampered[0][3].wrapping_add(1);
        assert!(!rel_n.check_linear_only(&y_tampered), "mutated witness must fail SC_norm ct_rows");

        // 4. PrgMatrixRow256 / PrgMatrixRowSplit256 equivalence with dense & multithreaded aggregation.
        let seed256 = derive_matrix_seed_256(&[0x33u8; 32], 2, b"test_256");
        let key256 = Aes128Key::from_seed_256(&seed256);
        let m_len = 12usize;
        let y256: Vec<[i16; D]> = (0..2 * m_len)
            .map(|_| {
                let mut p = [0i16; D];
                for c in &mut p {
                    *c = ((splitmix64(&mut st) % 513) as i64 - 256) as i16;
                }
                p
            })
            .collect();
        let dense_cols: Vec<Rq> = (0..m_len).map(|c| key256.expand_ring_elt(1, c)).collect();
        let scale1 = i64_to_f(512);
        let r_prg = LinearRow::new(
            vec![RowTerm::PrgMatrixRowSplit256 {
                seed: seed256,
                domain: MatrixDomain::Coeff,
                row_idx: 1,
                offset0: 0,
                offset1: m_len,
                len: m_len,
                scale1,
            }],
            Rq::zero(),
        );
        let r_den = LinearRow::new(
            vec![RowTerm::DenseScaledSplit {
                offset0: 0,
                offset1: m_len,
                scale1,
                coeffs: dense_cols,
            }],
            Rq::zero(),
        );
        assert_eq!(r_prg.eval(&y256).0, r_den.eval(&y256).0);
        let y256_i32: Vec<[i32; D]> = y256.iter().map(|p| p.map(|v| v as i32)).collect();
        assert_eq!(r_prg.eval_i32(&y256_i32).0, r_den.eval_i32(&y256_i32).0);

        let lifts_phi = [
            vec![Rq::zero(); 2 * m_len],
            vec![Rq::zero(); 2 * m_len],
            vec![Rq::zero(); 2 * m_len],
        ];
        let lifts_b = [Rq::zero(); JL_LIFTS];
        let alpha_agg: Vec<Rq> = (0..1 + JL_LIFTS).map(|_| random_rq(&mut st)).collect();
        let rel_p = LinearRelation {
            num_vars: 2 * m_len,
            beta_l2: 100_000,
            rows: vec![r_prg],
            ct_rows: Vec::new(),
        };
        let rel_d = LinearRelation {
            num_vars: 2 * m_len,
            beta_l2: 100_000,
            rows: vec![r_den],
            ct_rows: Vec::new(),
        };
        let (ch_p1, b_p1) = rel_p.aggregate_with_lifts_with_threads(&lifts_phi, &lifts_b, &alpha_agg, 3, 8, 1);
        let (ch_p4, b_p4) = rel_p.aggregate_with_lifts_with_threads(&lifts_phi, &lifts_b, &alpha_agg, 3, 8, 4);
        let (ch_d4, b_d4) = rel_d.aggregate_with_lifts_with_threads(&lifts_phi, &lifts_b, &alpha_agg, 3, 8, 4);
        assert_eq!(b_p1.0, b_p4.0);
        assert_eq!(b_p1.0, b_d4.0);
        for i in 0..3 {
            for j in 0..8 {
                assert_eq!(ch_p1[i][j].0, ch_p4[i][j].0);
                assert_eq!(ch_p1[i][j].0, ch_d4[i][j].0);
            }
        }

        // 5. Row 4a (diagonal + lift + lift-sign) and Row 4b (quadratic cross-term check) builders.
        let r = 3usize;
        let m = 4usize;
        let h_count = r * (r + 1) / 2;
        let phi_chunks: Vec<Vec<Rq>> = (0..r)
            .map(|_| (0..m).map(|_| random_rq(&mut st)).collect())
            .collect();
        let s_chunks: Vec<Vec<[i16; D]>> = (0..r)
            .map(|_| {
                (0..m)
                    .map(|_| {
                        let mut p = [0i16; D];
                        for c in &mut p {
                            *c = ((splitmix64(&mut st) % 257) as i64 - 128) as i16;
                        }
                        p
                    })
                    .collect()
            })
            .collect();
        let mut h_polys = vec![Rq::zero(); h_count];
        for i in 0..r {
            h_polys[pair_index(r, i, i)] = inner_product_rq_i16(&phi_chunks[i], &s_chunks[i]);
            for j in (i + 1)..r {
                let a = inner_product_rq_i16(&phi_chunks[i], &s_chunks[j]);
                let b = inner_product_rq_i16(&phi_chunks[j], &s_chunks[i]);
                h_polys[pair_index(r, i, j)] = a.add(&b);
            }
        }
        let c_rq: Vec<Rq> = (0..r)
            .map(|_| {
                let mut coeffs = [F::ZERO; D];
                for k in 0..D {
                    let v = ((splitmix64(&mut st) % 3) as i64) - 1;
                    coeffs[k] = i64_to_f(v);
                }
                Rq(coeffs)
            })
            .collect();
        // z = sum_i c_i * s_i in R_q (here kept small in i32 directly).
        let mut z_i32 = vec![[0i32; D]; m];
        for col in 0..m {
            let mut acc_rq = Rq::zero();
            for i in 0..r {
                acc_rq = acc_rq.add(&c_rq[i].mul(&decomp::i16_poly_to_rq(&s_chunks[i][col])));
            }
            for k in 0..D {
                z_i32[col][k] = decomp::center_lift(acc_rq.0[k]) as i32;
            }
        }
        let mut phi_c = vec![Rq::zero(); m];
        for i in 0..r {
            for col in 0..m {
                phi_c[col] = phi_c[col].add(&c_rq[i].mul(&phi_chunks[i][col]));
            }
        }

        let lift_alphas: [Rq; JL_LIFTS] = [
            random_rq(&mut st),
            random_rq(&mut st),
            random_rq(&mut st),
        ];
        let lift_omegas_rq: [[Rq; JL_ZK_RINGS]; JL_LIFTS] = std::array::from_fn(|_| {
            std::array::from_fn(|_| random_rq(&mut st))
        });
        let lift_sign_scalars: [F; JL_LIFTS] = [
            F::from_u64(splitmix64(&mut st)),
            F::from_u64(splitmix64(&mut st)),
            F::from_u64(splitmix64(&mut st)),
        ];
        let y_jl_rings: [Rq; JL_ZK_RINGS] = std::array::from_fn(|_| random_rq(&mut st));
        let g_lift_rings: [Rq; JL_LIFTS] = std::array::from_fn(|_| random_rq(&mut st));
        let mut b_ring = Rq::zero();
        b_ring.0[0] = i64_to_f(-1);

        let mut b_agg = Rq::zero();
        for i in 0..r {
            b_agg = b_agg.add(&h_polys[pair_index(r, i, i)]);
        }
        for k in 0..JL_LIFTS {
            let mut inner = g_lift_rings[k];
            for u in 0..JL_ZK_RINGS {
                inner = inner.add(&lift_omegas_rq[k][u].mul(&y_jl_rings[u]));
            }
            inner = inner.sub(&scale_rq(&b_ring, lift_sign_scalars[k]));
            b_agg = b_agg.add(&lift_alphas[k].mul(&inner));
        }

        let z0_off = 0usize;
        let y_jl_off = m;
        let g_lift_off = y_jl_off + JL_ZK_RINGS * digits;
        let b_hat_off = g_lift_off + JL_LIFTS * digits;
        let h_off = b_hat_off + digits;
        let mut w_row4: Vec<[i32; D]> = z_i32.clone();
        for ring in &y_jl_rings {
            for d in decomp::dig_balanced(ring, log_base, digits) {
                w_row4.push(d.map(|v| v as i32));
            }
        }
        for ring in &g_lift_rings {
            for d in decomp::dig_balanced(ring, log_base, digits) {
                w_row4.push(d.map(|v| v as i32));
            }
        }
        for d in decomp::dig_balanced(&b_ring, log_base, digits) {
            w_row4.push(d.map(|v| v as i32));
        }
        for h_poly in &h_polys {
            for d in decomp::dig_balanced(h_poly, log_base, digits) {
                w_row4.push(d.map(|v| v as i32));
            }
        }

        let row4a = build_zk_fold_row4a(
            r,
            log_base,
            digits,
            h_off,
            y_jl_off,
            g_lift_off,
            b_hat_off,
            &lift_alphas,
            &lift_omegas_rq,
            &lift_sign_scalars,
            b_agg,
        );
        let row4b = build_zk_fold_row4b(r, log_base, digits, z0_off, None, h_off, phi_c, &c_rq);
        let rel4 = LinearRelation {
            num_vars: w_row4.len(),
            beta_l2: 10_000_000,
            rows: vec![row4a, row4b],
            ct_rows: Vec::new(),
        };
        assert!(rel4.check_witness_i32(&w_row4), "Row 4a and 4b must accept honest witness");

        // Flipping b_hat from -1 to +1 must violate Row 4a.
        let mut w_bad_sign = w_row4.clone();
        let mut b_pos = Rq::zero();
        b_pos.0[0] = F::ONE;
        for (idx, d) in decomp::dig_balanced(&b_pos, log_base, digits).into_iter().enumerate() {
            w_bad_sign[b_hat_off + idx] = d.map(|v| v as i32);
        }
        assert!(!rel4.check_linear_only_i32(&w_bad_sign), "flipped lift sign must fail Row 4a");

        // Mutating z_i32 must violate Row 4b.
        let mut w_bad_z = w_row4;
        w_bad_z[0][0] += 1;
        assert!(!rel4.check_linear_only_i32(&w_bad_z), "mutated z must fail Row 4b");
    }

    #[test]
    fn prg_matrix_cache_256_full_partial_and_key_only_match_streaming() {
        let mut st = 0xCACE_2560_1122_3344u64;
        let seed_a = derive_matrix_seed_256(&[0xA5u8; 32], 1, b"zk_cache_A");
        let seed_b = derive_matrix_seed_256(&[0xA5u8; 32], 1, b"zk_cache_B");
        let m_len = 19usize;
        let b_len = 13usize;
        let num_vars = 2 * m_len + b_len;
        let rows_a = 3usize;
        let rows_b = 2usize;

        let mut rows = Vec::new();
        for a in 0..rows_a {
            rows.push(LinearRow::new(
                vec![RowTerm::PrgMatrixRowSplit256 {
                    seed: seed_a,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset0: 0,
                    offset1: m_len,
                    len: m_len,
                    scale1: i64_to_f(1024),
                }],
                random_rq(&mut st),
            ));
        }
        for b in 0..rows_b {
            rows.push(LinearRow::new(
                vec![RowTerm::PrgMatrixRow256 {
                    seed: seed_b,
                    domain: MatrixDomain::Ntt,
                    row_idx: b,
                    offset: 2 * m_len,
                    len: b_len,
                    scale: F::from_u64(7),
                }],
                random_rq(&mut st),
            ));
        }
        let rel = LinearRelation {
            num_vars,
            beta_l2: 100_000,
            rows,
            ct_rows: Vec::new(),
        };
        let lifts_phi: [Vec<Rq>; JL_LIFTS] =
            std::array::from_fn(|_| (0..num_vars).map(|_| random_rq(&mut st)).collect());
        let lifts_b: [Rq; JL_LIFTS] = std::array::from_fn(|_| random_rq(&mut st));
        let alpha: Vec<Rq> = (0..rel.rows.len() + JL_LIFTS)
            .map(|_| random_rq(&mut st))
            .collect();

        let (ref_chunks, ref_b) =
            rel.aggregate_with_lifts_with_cache(&lifts_phi, &lifts_b, &alpha, 3, 18, None, 1);

        // Full, partial (half columns cached), and key-only caches must all match streaming bit-for-bit.
        for (cached_a, cached_b) in [(m_len, b_len), (m_len / 2, b_len / 2), (0, 0)] {
            let mut cache = PrgMatrixCache::default();
            let key_a = cache.intern_key_256(&seed_a, MatrixDomain::Ntt);
            let key_b = cache.intern_key_256(&seed_b, MatrixDomain::Ntt);
            assert!(cache.get_key_256(&seed_a, MatrixDomain::Ntt).is_some());
            assert!(cache.get_key_256(&seed_b, MatrixDomain::Ntt).is_some());
            if cached_a > 0 {
                let data = expand_col_major_ntt_par(&key_a, MatrixDomain::Ntt, rows_a, cached_a, 2);
                cache.cached_entries += data.len();
                cache.col_major_256.push(CachedNttMatrix256 {
                    seed: seed_a,
                    domain: MatrixDomain::Ntt,
                    rows: rows_a,
                    total_cols: m_len,
                    cached_cols: cached_a,
                    data,
                });
            }
            if cached_b > 0 {
                let data = expand_col_major_ntt_par(&key_b, MatrixDomain::Ntt, rows_b, cached_b, 2);
                cache.cached_entries += data.len();
                cache.col_major_256.push(CachedNttMatrix256 {
                    seed: seed_b,
                    domain: MatrixDomain::Ntt,
                    rows: rows_b,
                    total_cols: b_len,
                    cached_cols: cached_b,
                    data,
                });
            }
            cache.total_entries = rows_a * m_len + rows_b * b_len;
            assert!(cache.heap_bytes() >= cache.matrix_data_bytes());

            for threads in [1usize, 4usize] {
                let (chunks, b_agg) = rel.aggregate_with_lifts_with_cache(
                    &lifts_phi,
                    &lifts_b,
                    &alpha,
                    3,
                    18,
                    Some(&cache),
                    threads,
                );
                assert_eq!(b_agg.0, ref_b.0);
                for i in 0..3 {
                    for j in 0..18 {
                        assert_eq!(
                            chunks[i][j].0, ref_chunks[i][j].0,
                            "mismatch at cached=({cached_a},{cached_b}) threads={threads} ({i},{j})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn avx512_ifma_and_fallback_dispatch_match() {
        let has_ifma = crate::simd::with_no_avx512_env(None, crate::simd::ifma_allowed);
        if !has_ifma {
            return;
        }
        let mut st = 0x51D0_1F1A_0003u64;
        let rand_fq4 = |s: &mut u64| {
            Fq4::from_base_coeffs(
                F::from_u64(splitmix64(s)),
                F::from_u64(splitmix64(s)),
                F::from_u64(splitmix64(s)),
                F::from_u64(splitmix64(s)),
            )
        };

        // 1. CollapsedPoly4::accumulate_range and accumulate_split_range.
        let polys0: [Rq; 4] = std::array::from_fn(|_| random_rq(&mut st));
        let polys1: [Rq; 4] = std::array::from_fn(|_| random_rq(&mut st));
        let cp0_v = crate::simd::with_no_avx512_env(None, || CollapsedPoly4::from_rq_arr(&polys0));
        let cp1_v = crate::simd::with_no_avx512_env(None, || CollapsedPoly4::from_rq_arr(&polys1));
        let cp0_fb =
            crate::simd::with_no_avx512_env(Some("1"), || CollapsedPoly4::from_rq_arr(&polys0));
        let cp1_fb =
            crate::simd::with_no_avx512_env(Some("1"), || CollapsedPoly4::from_rq_arr(&polys1));
        #[cfg(target_arch = "x86_64")]
        {
            assert!(cp0_v.ifma.is_some());
            assert!(cp0_fb.ifma.is_none());
        }

        let rho_in: Vec<Fq4> = (0..6).map(|_| rand_fq4(&mut st)).collect();
        let lo_bits = rho_in.len() / 2;
        let mask_lo = (1usize << lo_bits) - 1;
        let eq_lo = eq_table_ext(&rho_in[..lo_bits]);
        let eq_hi = eq_table_ext(&rho_in[lo_bits..]);
        let len = 37usize;
        let init: Vec<Rq> = (0..len).map(|_| random_rq(&mut st)).collect();

        let (mut dst_v, mut dst_fb, mut dst_sc) = (init.clone(), init.clone(), init.clone());
        crate::simd::with_no_avx512_env(None, || {
            cp0_v.accumulate_range(&eq_lo, &eq_hi, lo_bits, mask_lo, 5, &mut dst_v);
        });
        crate::simd::with_no_avx512_env(Some("1"), || {
            cp0_fb.accumulate_range(&eq_lo, &eq_hi, lo_bits, mask_lo, 5, &mut dst_fb);
        });
        for (off, d) in dst_sc.iter_mut().enumerate() {
            let j = 5 + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            cp0_fb.mac_scalar_into(&mut d.0, ej.to_base_coeffs());
        }
        assert!(dst_v == dst_sc && dst_fb == dst_sc, "CollapsedPoly4::accumulate_range mismatch");

        let (mut s0_v, mut s1_v) = (init.clone(), init.clone());
        let (mut s0_fb, mut s1_fb) = (init.clone(), init.clone());
        let (mut s0_sc, mut s1_sc) = (init.clone(), init.clone());
        crate::simd::with_no_avx512_env(None, || {
            cp0_v.accumulate_split_range(
                &cp1_v, &eq_lo, &eq_hi, lo_bits, mask_lo, 3, &mut s0_v, &mut s1_v,
            );
        });
        crate::simd::with_no_avx512_env(Some("1"), || {
            cp0_fb.accumulate_split_range(
                &cp1_fb, &eq_lo, &eq_hi, lo_bits, mask_lo, 3, &mut s0_fb, &mut s1_fb,
            );
        });
        for off in 0..len {
            let j = 3 + off;
            let ej = eq_hi[j >> lo_bits].mul(eq_lo[j & mask_lo]);
            let e = ej.to_base_coeffs();
            cp0_fb.mac_scalar_into(&mut s0_sc[off].0, e);
            cp1_fb.mac_scalar_into(&mut s1_sc[off].0, e);
        }
        assert!(
            s0_v == s0_sc && s1_v == s1_sc && s0_fb == s0_sc && s1_fb == s1_sc,
            "CollapsedPoly4::accumulate_split_range mismatch"
        );

        // 2. accumulate_mle_group_into_three_lifts_par.
        let g = Rq4 { c: polys0 };
        let limb_weights: [[F; 4]; JL_LIFTS] =
            std::array::from_fn(|_| std::array::from_fn(|_| F::from_u64(splitmix64(&mut st))));
        let n = 48usize;
        let mut lifts_v: [Vec<Rq>; JL_LIFTS] =
            std::array::from_fn(|_| (0..n).map(|_| random_rq(&mut st)).collect());
        let mut lifts_fb = lifts_v.clone();
        crate::simd::with_no_avx512_env(None, || {
            accumulate_mle_group_into_three_lifts_par(&g, &rho_in, 4, len, &limb_weights, &mut lifts_v, 1);
        });
        crate::simd::with_no_avx512_env(Some("1"), || {
            accumulate_mle_group_into_three_lifts_par(&g, &rho_in, 4, len, &limb_weights, &mut lifts_fb, 1);
        });
        for k in 0..JL_LIFTS {
            assert!(lifts_v[k] == lifts_fb[k], "accumulate_mle_group mismatch k={k}");
        }

        // 3. build_three_lifts_ntt_and_inner_with_threads (fuses JL AVX-512 + MLE IFMA).
        let seeds = [[0x41u8; 32], [0x42u8; 32]];
        let nonces = [0u8, 1u8];
        let omegas: [[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS] = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| F::from_u64(splitmix64(&mut st))))
        });
        let ct_rows: Vec<CtRow> = (0..4u8)
            .map(|limb| {
                CtRow::new(
                    vec![RowTerm::MleEvalFq4 {
                        g,
                        rho_in: rho_in.clone(),
                        limb,
                        offset: 4,
                        len,
                        scale: F::from_u64(splitmix64(&mut st)),
                    }],
                    F::ZERO,
                )
            })
            .collect();
        let w0: Vec<F> = (0..ct_rows.len()).map(|_| F::from_u64(splitmix64(&mut st))).collect();
        let w1: Vec<F> = (0..ct_rows.len()).map(|_| F::from_u64(splitmix64(&mut st))).collect();
        let w2: Vec<F> = (0..ct_rows.len()).map(|_| F::from_u64(splitmix64(&mut st))).collect();
        let ct_weights = [w0.as_slice(), w1.as_slice(), w2.as_slice()];
        let y_ntt: Vec<RqNtt> = (0..n).map(|_| RqNtt::forward(&random_rq(&mut st))).collect();

        let (ntt_v, b_v, _) = crate::simd::with_no_avx512_env(None, || {
            build_three_lifts_ntt_and_inner_with_threads(
                &seeds, nonces, &omegas, &ct_rows, &ct_weights, &y_ntt, 1,
            )
        });
        let (ntt_fb, b_fb, _) = crate::simd::with_no_avx512_env(Some("1"), || {
            build_three_lifts_ntt_and_inner_with_threads(
                &seeds, nonces, &omegas, &ct_rows, &ct_weights, &y_ntt, 1,
            )
        });
        for k in 0..JL_LIFTS {
            assert_eq!(b_v[k].0, b_fb[k].0, "fused prover b_in mismatch k={k}");
            for col in 0..n {
                assert_eq!(ntt_v[k][col].0, ntt_fb[k][col].0, "fused prover ntt mismatch k={k} col={col}");
            }
        }
    }

    #[test]
    fn aggregate_to_ntt_matches_chunked_aggregate_exact() {
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let n = 160usize;
        let r = 4usize;
        let m = 44usize; // r * m = 176 > n (tests trailing partial chunk)

        let g = Rq4 { c: std::array::from_fn(|_| random_rq(&mut st)) };
        let rho_in: Vec<Fq4> = (0..5)
            .map(|_| {
                Fq4::from_base_coeffs(
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                    F::from_u64(splitmix64(&mut st)),
                )
            })
            .collect();
        let dense_c: Vec<Rq> = (0..24).map(|_| random_rq(&mut st)).collect();
        let dense_split_c: Vec<Rq> = (0..20).map(|_| random_rq(&mut st)).collect();
        let seed256 = [0x5Au8; 32];

        let rows = vec![
            LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRow {
                        seed: 0x1111,
                        domain: MatrixDomain::Ntt,
                        row_idx: 0,
                        offset: 0,
                        len: 80,
                        scale: F::from_u64(7),
                    },
                    RowTerm::PrgMatrixRow256 {
                        seed: seed256,
                        domain: MatrixDomain::Ntt,
                        row_idx: 2,
                        offset: 40,
                        len: 90,
                        scale: F::ONE,
                    },
                    RowTerm::DenseScaled {
                        offset: 10,
                        scale: F::from_u64(13),
                        coeffs: dense_c,
                    },
                ],
                random_rq(&mut st),
            ),
            LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRowSplit {
                        seed: 0x2222,
                        domain: MatrixDomain::Coeff,
                        row_idx: 1,
                        offset0: 0,
                        offset1: 64,
                        len: 48,
                        scale1: F::from_u64(256),
                    },
                    RowTerm::PrgMatrixRowSplit256 {
                        seed: seed256,
                        domain: MatrixDomain::Ntt,
                        row_idx: 0,
                        offset0: 12,
                        offset1: 96,
                        len: 40,
                        scale1: F::from_u64(1024),
                    },
                    RowTerm::DenseScaledSplit {
                        offset0: 5,
                        offset1: 110,
                        scale1: F::from_u64(19),
                        coeffs: dense_split_c,
                    },
                ],
                random_rq(&mut st),
            ),
            LinearRow::new(
                vec![
                    RowTerm::TensorEvalFq4 {
                        g,
                        rho_in: rho_in.clone(),
                        limb: 1,
                        offset: 8,
                        scale: F::from_u64(5),
                    },
                    RowTerm::MleEvalFq4 {
                        g,
                        rho_in: rho_in.clone(),
                        limb: 2,
                        offset: 50,
                        len: 29,
                        scale: F::from_u64(11),
                    },
                    RowTerm::TensorEvalFq4Split {
                        g,
                        rho_in,
                        limb: 3,
                        offset0: 16,
                        offset1: 100,
                        scale1: F::from_u64(256),
                    },
                ],
                random_rq(&mut st),
            ),
            LinearRow::new(
                vec![
                    RowTerm::GadgetWeighted {
                        log_base: 8,
                        digits: 4,
                        entries: vec![(3, random_rq(&mut st)), (140, random_rq(&mut st))],
                    },
                    RowTerm::GadgetScalarWeighted {
                        log_base: 8,
                        digits: 3,
                        entries: vec![(12, F::from_u64(99)), (150, F::from_u64(777))],
                    },
                ],
                random_rq(&mut st),
            ),
        ];

        let rel = LinearRelation { num_vars: n, beta_l2: 1_000_000, rows, ct_rows: Vec::new() };
        let lifts_phi: [Vec<Rq>; JL_LIFTS] =
            std::array::from_fn(|_| (0..n).map(|_| random_rq(&mut st)).collect());
        let lifts_ntt: [Vec<RqNtt>; JL_LIFTS] =
            std::array::from_fn(|k| lifts_phi[k].iter().map(RqNtt::forward).collect());
        let lifts_b: [Rq; JL_LIFTS] = std::array::from_fn(|_| random_rq(&mut st));
        let alpha: Vec<Rq> = (0..rel.rows.len() + JL_LIFTS).map(|_| random_rq(&mut st)).collect();

        let (ref_chunks, ref_b) =
            rel.aggregate_with_lifts_ntt_with_threads(&lifts_ntt, &lifts_b, &alpha, r, m, 1);

        for &th in &[1usize, 4, 16] {
            let (got_ntt, got_b) =
                rel.aggregate_with_lifts_ntt_to_ntt_with_threads(&lifts_ntt, &lifts_b, &alpha, th);
            assert!(got_b == ref_b, "b_agg mismatch (ntt) th={th}");
            assert_eq!(got_ntt.len(), n);
            for col in 0..n {
                assert!(
                    got_ntt[col].inverse() == ref_chunks[col / m][col % m],
                    "phi_ntt mismatch (ntt) col={col} th={th}"
                );
            }

            let (got_ntt2, got_b2) =
                rel.aggregate_with_lifts_to_ntt_with_threads(&lifts_phi, &lifts_b, &alpha, th);
            assert!(got_b2 == ref_b, "b_agg mismatch (rq) th={th}");
            for col in 0..n {
                assert_eq!(
                    got_ntt2[col].0, got_ntt[col].0,
                    "phi_ntt mismatch (rq vs ntt) col={col} th={th}"
                );
            }
        }
    }

    #[test]
    fn lifts_alloc_par_and_compact_prep_match_legacy_exact() {
        let mut st = 0x7711_2233_4455_6677u64;
        let random_f = |s: &mut u64| -> F {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            F::from_u64(*s)
        };
        let n = 193usize;
        let r = 7usize;
        let m = 28usize;

        let seeds = [[0x11u8; 32], [0x22u8; 32]];
        let nonces = [3u8, 7u8];
        let omegas: [[[F; jl::JL_ROWS]; jl::JL_MAPS]; JL_LIFTS] =
            std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| random_f(&mut st))));
        let g = Rq4 { c: std::array::from_fn(|_| random_rq(&mut st)) };
        let rho_in: Vec<Fq4> = (0..8)
            .map(|_| {
                Fq4::from_base_coeffs(
                    random_f(&mut st),
                    random_f(&mut st),
                    random_f(&mut st),
                    random_f(&mut st),
                )
            })
            .collect();

        // Include overlapping GadgetScalarWeighted (same & different offsets/bases/digits),
        // overlapping GadgetWeighted on the same columns, and MleEvalFq4 terms.
        let ct_rows = vec![
            CtRow::new(
                vec![
                    RowTerm::GadgetScalarWeighted {
                        log_base: 8,
                        digits: 4,
                        entries: vec![(0, random_f(&mut st)), (20, random_f(&mut st)), (150, F::ZERO)],
                    },
                    RowTerm::GadgetWeighted {
                        log_base: 8,
                        digits: 3,
                        entries: vec![(1, random_rq(&mut st)), (22, random_rq(&mut st))],
                    },
                ],
                random_f(&mut st),
            ),
            CtRow::new(
                vec![
                    RowTerm::GadgetScalarWeighted {
                        log_base: 8,
                        digits: 4,
                        entries: vec![(0, random_f(&mut st)), (20, random_f(&mut st))],
                    },
                    RowTerm::GadgetScalarWeighted {
                        log_base: 11,
                        digits: 3,
                        entries: vec![(2, random_f(&mut st)), (21, random_f(&mut st))],
                    },
                ],
                random_f(&mut st),
            ),
            CtRow::new(
                vec![RowTerm::MleEvalFq4 {
                    g,
                    rho_in: rho_in.clone(),
                    limb: 0,
                    offset: 0,
                    len: n,
                    scale: random_f(&mut st),
                }],
                random_f(&mut st),
            ),
            CtRow::new(
                vec![RowTerm::MleEvalFq4 {
                    g,
                    rho_in: rho_in.clone(),
                    limb: 2,
                    offset: 0,
                    len: n,
                    scale: random_f(&mut st),
                }],
                random_f(&mut st),
            ),
        ];
        let w_vecs: [Vec<F>; JL_LIFTS] =
            std::array::from_fn(|_| (0..ct_rows.len()).map(|_| random_f(&mut st)).collect());
        let ct_weights: [&[F]; JL_LIFTS] = [&w_vecs[0], &w_vecs[1], &w_vecs[2]];
        let y_ntt: Vec<RqNtt> = (0..n).map(|_| RqNtt::forward(&random_rq(&mut st))).collect();

        let mut ref_lifts_rq = jl::aggregate_two_maps_three_lifts_with_threads(
            &seeds,
            nonces,
            &omegas,
            n,
            1,
        );
        accumulate_ct_rows_into_lifts_with_threads(&ct_rows, &ct_weights, &mut ref_lifts_rq, 1);
        let ref_lifts: [Vec<RqNtt>; JL_LIFTS] = std::array::from_fn(|k| {
            ref_lifts_rq[k].iter().map(RqNtt::forward).collect()
        });
        let ref_b: [Rq; JL_LIFTS] = std::array::from_fn(|k| {
            let mut acc = RqNttAcc::new();
            acc.mac_slice(&ref_lifts[k], &y_ntt);
            acc.finish_rq()
        });
        for &th in &[1usize, 4] {
            let (got_lifts, got_b, _) = build_three_lifts_ntt_and_inner_with_threads(
                &seeds,
                nonces,
                &omegas,
                &ct_rows,
                &ct_weights,
                &y_ntt,
                th,
            );
            assert!(got_b == ref_b, "b_in mismatch th={th}");
            for k in 0..JL_LIFTS {
                for col in 0..n {
                    assert_eq!(
                        got_lifts[k][col].0, ref_lifts[k][col].0,
                        "lift mismatch k={k} col={col} th={th}"
                    );
                }
            }
        }

        // Compare chunked, flat, and NTT aggregation representations against coefficient lifts.
        let rel = LinearRelation {
            num_vars: n,
            beta_l2: 1_000_000,
            rows: vec![
                LinearRow::new(
                    vec![
                        RowTerm::PrgMatrixRow {
                            seed: 0x3344,
                            domain: MatrixDomain::Ntt,
                            row_idx: 0,
                            offset: 0,
                            len: 100,
                            scale: F::ONE,
                        },
                        RowTerm::MleEvalFq4 {
                            g,
                            rho_in: rho_in.clone(),
                            limb: 1,
                            offset: 10,
                            len: 120,
                            scale: random_f(&mut st),
                        },
                    ],
                    random_rq(&mut st),
                ),
                LinearRow::new(
                    vec![
                        RowTerm::PrgMatrixRowSplit {
                            seed: 0x5566,
                            domain: MatrixDomain::Ntt,
                            row_idx: 2,
                            offset0: 0,
                            offset1: 96,
                            len: 64,
                            scale1: F::from_u64(256),
                        },
                        RowTerm::TensorEvalFq4Split {
                            g,
                            rho_in: rho_in[..6].to_vec(),
                            limb: 3,
                            offset0: 8,
                            offset1: 112,
                            scale1: F::from_u64(512),
                        },
                    ],
                    random_rq(&mut st),
                ),
            ],
            ct_rows: Vec::new(),
        };
        let alpha: Vec<Rq> = (0..rel.rows.len() + JL_LIFTS).map(|_| random_rq(&mut st)).collect();
        let (ref_chunks, ref_bagg) =
            rel.aggregate_with_lifts_with_cache(&ref_lifts_rq, &ref_b, &alpha, r, m, None, 1);
        for &th in &[1usize, 4] {
            let (got_chunks, got_bagg) =
                rel.aggregate_with_lifts_ntt_with_threads(&ref_lifts, &ref_b, &alpha, r, m, th);
            assert!(got_bagg == ref_bagg, "b_agg mismatch th={th}");
            assert!(got_chunks == ref_chunks, "chunks mismatch th={th}");

            let (got_flat, got_flat_b) =
                rel.aggregate_with_lifts_ntt_flat_with_threads(&ref_lifts, &ref_b, &alpha, th);
            assert!(got_flat_b == ref_bagg, "flat b_agg mismatch th={th}");
            assert_eq!(got_flat.len(), n);
            for col in 0..n {
                assert!(
                    got_flat[col] == ref_chunks[col / m][col % m],
                    "flat phi mismatch col={col} th={th}"
                );
            }

            let (par_ntt, par_bagg_ntt) =
                rel.aggregate_with_lifts_ntt_to_ntt_with_threads(&ref_lifts, &ref_b, &alpha, th);
            assert!(par_bagg_ntt == ref_bagg, "b_agg_ntt mismatch th={th}");
            for col in 0..n {
                assert_eq!(
                    par_ntt[col].inverse().0, got_flat[col].0,
                    "phi_ntt mismatch col={col} th={th}"
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // Stress-test `mac4_rq_avx2` directly against `mac_scalar_into` on extreme and random inputs.
            let edges = [
                0u64,
                1,
                2,
                31,
                (1u64 << 32) - 1,
                1u64 << 32,
                (1u64 << 32) + 31,
                P - 2,
                P - 1,
            ];
            let mut g_edge = [[0u64; D]; 4];
            let mut dst_edge = [F::ZERO; D];
            for k in 0..D {
                dst_edge[k] = F(edges[k % edges.len()]);
                for c in 0..4 {
                    g_edge[c][k] = edges[(k + c * 3) % edges.len()];
                }
            }
            let poly_edge = CollapsedPoly4 { raw: g_edge, ifma: None };
            for &w0 in &edges {
                let w = [F(w0), F(P - 1), F(P - 1), F(edges[(w0 as usize) % edges.len()])];
                let mut ref_dst = dst_edge;
                let mut avx_dst = dst_edge;
                poly_edge.mac_scalar_into(&mut ref_dst, w);
                // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
                unsafe { mac4_rq_avx2(&mut avx_dst, [w[0].0, w[1].0, w[2].0, w[3].0], &g_edge) };
                assert_eq!(avx_dst, ref_dst, "mac4_rq_avx2 edge mismatch w0={w0}");
            }
            for trial in 0..32 {
                let g_rand = [
                    random_rq(&mut st).0.map(|f| f.0),
                    random_rq(&mut st).0.map(|f| f.0),
                    random_rq(&mut st).0.map(|f| f.0),
                    random_rq(&mut st).0.map(|f| f.0),
                ];
                let poly_rand = CollapsedPoly4 { raw: g_rand, ifma: None };
                let w = [
                    random_f(&mut st),
                    random_f(&mut st),
                    random_f(&mut st),
                    random_f(&mut st),
                ];
                let init = random_rq(&mut st).0;
                let mut ref_dst = init;
                let mut avx_dst = init;
                poly_rand.mac_scalar_into(&mut ref_dst, w);
                // SAFETY: `crate::simd::avx2_allowed()` verified AVX2 support.
                unsafe { mac4_rq_avx2(&mut avx_dst, [w[0].0, w[1].0, w[2].0, w[3].0], &g_rand) };
                assert_eq!(avx_dst, ref_dst, "mac4_rq_avx2 rand mismatch trial={trial}");
            }
        }
    }

    /// The collapsed inner products of the block-reused prover lifts equal the column-by-column
    /// inner products of the fused pass, for witnesses below and above one block, extreme and
    /// sparse coefficients, multilinear groups that end before, at or past the witness end, and
    /// gadget entries inside and outside it.
    #[test]
    fn tower_lifts_inner_from_coeffs_matches_fused() {
        let mut st = 0x7A11_3C0D_E5F0_9B21u64;
        let rand_f = |st: &mut u64| F::from_u64(splitmix64(st));
        let rand_fq4 = |st: &mut u64| {
            Fq4::from_base_coeffs(rand_f(st), rand_f(st), rand_f(st), rand_f(st))
        };
        let bw = jl::JL_TOWER_BLOCK;
        for (case, &n) in [1usize, 37, bw, bw + 1, 2 * bw + 37].iter().enumerate() {
            let width = n.min(bw);
            let n_blocks = n.div_ceil(bw);
            let block_lifts: [Vec<Rq>; JL_LIFTS] =
                std::array::from_fn(|_| (0..width).map(|_| random_rq(&mut st)).collect());
            let gammas: [Vec<F>; JL_LIFTS] = std::array::from_fn(|k| {
                (0..n_blocks).map(|b| if k == 1 && b == 0 { F::ZERO } else { rand_f(&mut st) }).collect()
            });
            let y: Vec<[i16; D]> = (0..n)
                .map(|j| match (j + case) % 5 {
                    0 => [i16::MAX; D],
                    1 => [i16::MIN; D],
                    2 => [0; D],
                    3 => std::array::from_fn(|c| if c % 7 == 0 { (splitmix64(&mut st) as i16) | 1 } else { 0 }),
                    _ => std::array::from_fn(|_| splitmix64(&mut st) as i16),
                })
                .collect();
            let mut ct_rows = Vec::new();
            for &(offset, len, rho_len) in &[(0usize, n, 13usize), (n / 3, n / 2 + 1, 12), (n.saturating_sub(5), 40, 6)] {
                let g = Rq4 { c: std::array::from_fn(|_| random_rq(&mut st)) };
                let rho_in: Vec<Fq4> = (0..rho_len).map(|_| rand_fq4(&mut st)).collect();
                for limb in 0..4u8 {
                    ct_rows.push(CtRow::new(
                        vec![RowTerm::MleEvalFq4 { g, rho_in: rho_in.clone(), limb, offset, len, scale: rand_f(&mut st) }],
                        F::ZERO,
                    ));
                }
            }
            let gadget_cols = [0usize, n / 2, n.saturating_sub(1), n + 3];
            ct_rows.push(CtRow::new(
                vec![RowTerm::GadgetWeighted {
                    log_base: 4,
                    digits: 2,
                    entries: gadget_cols.iter().map(|&c| (c, random_rq(&mut st))).collect(),
                }],
                F::ZERO,
            ));
            ct_rows.push(CtRow::new(
                vec![RowTerm::GadgetScalarWeighted {
                    log_base: 8,
                    digits: 3,
                    entries: gadget_cols.iter().map(|&c| (c, rand_f(&mut st))).collect(),
                }],
                F::ZERO,
            ));
            let ws: [Vec<F>; JL_LIFTS] = std::array::from_fn(|k| {
                (0..ct_rows.len()).map(|r| if k == 2 && r % 3 == 0 { F::ZERO } else { rand_f(&mut st) }).collect()
            });
            let ct_weights = [ws[0].as_slice(), ws[1].as_slice(), ws[2].as_slice()];
            let y_ntt: Vec<RqNtt> = y.iter().map(RqNtt::forward_i16).collect();
            for threads in [1usize, 3] {
                let (_, want, _) =
                    tower_lifts_ntt_and_inner_fused(&block_lifts, &gammas, &ct_rows, &ct_weights, &y_ntt, threads, false);
                let (got, _) =
                    tower_lifts_inner_from_coeffs(&block_lifts, &gammas, &ct_rows, &ct_weights, &y, threads)
                        .expect("multilinear and gadget rows");
                for k in 0..JL_LIFTS {
                    assert_eq!(got[k].0, want[k].0, "n={n} threads={threads} k={k}");
                }
            }
        }
        let exotic = vec![CtRow::new(vec![RowTerm::DenseScaled { offset: 0, scale: F::ONE, coeffs: vec![Rq::zero(); 2] }], F::ZERO)];
        let w = vec![F::ONE];
        let bl: [Vec<Rq>; JL_LIFTS] = std::array::from_fn(|_| vec![Rq::zero(); 4]);
        let gm: [Vec<F>; JL_LIFTS] = std::array::from_fn(|_| vec![F::ONE]);
        assert!(tower_lifts_inner_from_coeffs(&bl, &gm, &exotic, &[&w, &w, &w], &[[1i16; D]; 4], 1).is_none());
    }
}
