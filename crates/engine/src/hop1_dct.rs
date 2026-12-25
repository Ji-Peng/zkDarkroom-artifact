//! Uplink DCT block of a Hop 1 root relation: the quantized DCT coefficients of the developed
//! image `w_1`, proved inside the development root relation and reading `w_1` from the same byte
//! commitment `u_{w_1}` that the tone-table lookup reads.
//!
//! For every MCU `m` and frequency `f` the relation is
//!
//! ```text
//! K Q_f c_{m,f} + rem_{m,f} - S_f = (M_mcu w_{1,m})_f,   rem_{m,f} in [0, K Q_f),
//! ```
//!
//! with the coefficients `c` as 11 binary planes in the output commitment `u_1` (Booleanity and the
//! weighted value by `SC2_out`) and the remainders as weighted binary planes in `u_{rem,dct}`
//! (`SC2_rem`). The linear side reduces by `SC1` over the bytes of `w_1` in MCU-major order to one
//! hidden evaluation `w_1~(sigma_d)`, which is a second opening point of `u_{w_1}`: its partial
//! evaluations get their own commitment `v_{w_1}'` and tensor rows, and share the inner
//! commitments, the Stage-1 challenges and the response `z_{w_1}` with the lookup's opening at the
//! image point. One extracted opening of `u_{w_1}` therefore answers both the lookup and the DCT.
//!
//! The block appends to the development witness `Y_0` (after its slack ring) the output block,
//! the second partial evaluations, the remainder block, the DCT masks `u_{alg,dct}`, and one
//! slack ring per trailing norm segment. The Level-0 norm check is segmented: the camera opening, the development blocks,
//! the output block and the DCT blocks each have their own bound, so the instances of the camera
//! and output commitments (whose ranks are fixed by other parties) see only their own block.

use crate::challenge::Challenge;
use crate::compress::{
    build_g_rq4, mul_by_center_ones, ZkByteParams, ZkByteRootConfig, ZkByteRootLayout,
    BYTE_DIGITS, BYTE_LOG_BASE, ROOT_BLIND_BITS,
};
use crate::decomp;
use crate::fext::Fq4;
use crate::field::{F, P};
use crate::hop2::HOP_COEFF_PLANES;
use crate::hop2_proof::{hop_block_norm_sq_pub, push_hop_block_rows_pub};
use crate::rangeproof::{nu_bits_schnorr_split_ct_rows, NuBitsSchnorrSplitClaim4};
use crate::rel::{
    fq4_limb_weights, gadget_weighted_packed_fq4_term, i64_to_f, neg_rq, packed_fq4_rings, CtRow,
    LinearRow, MatrixDomain, PackedFq4GadgetSpec, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{eq_table_ext, NormSegment, NormSegments, UniSumMask4};
use crate::zk;

/// Parameters of the uplink DCT block of a Hop 1 root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkDctRootConfig {
    /// Output commitment `u_1`: 11 binary coefficient planes of `r_plane` chunks each, blinded
    /// by `B_{1,blind}` (seed `out_seed_b_blind`) with the output's own blinding vector.
    pub out: ZkByteParams,
    pub out_r_plane: usize,
    pub out_seed_b_blind: [u8; 32],
    pub kappa_dout: usize,
    pub split_base_out: i64,
    /// Weighted remainder planes `u_{rem,dct}` (`l_rem` planes of `rem_r_plane` chunks).
    pub rem: ZkByteParams,
    pub rem_r_plane: usize,
    pub l_rem: usize,
    pub kappa_drem: usize,
    pub split_base_rem: i64,
    /// Rank of the DCT mask commitment `u_{alg,dct}`.
    pub kappa_alg: usize,
    /// `SC1` variables over the bytes of `w_1` (the opening point length of `u_{w_1}`).
    pub ell_d: usize,
    /// `SC2` variables over the coefficient planes.
    pub ell_q: usize,
    pub seed_dout_256: [u8; 32],
    pub seed_dout_blind_256: [u8; 32],
    pub seed_brem_blind_256: [u8; 32],
    pub seed_drem_256: [u8; 32],
    pub seed_drem_blind_256: [u8; 32],
    pub seed_dalg_256: [u8; 32],
    pub seed_dalg_blind_256: [u8; 32],
    /// Level-0 segment bounds, indexed by the `SEG_*` constants: camera opening, development
    /// blocks, the four parts of the output block (`(t, w_hat)`, `z_0`, `z_1`, blinding), DCT
    /// blocks.
    pub seg_beta: [u64; HOP1_SEGMENTS],
}

/// Number of Level-0 norm segments of a Hop 1 root witness.
pub const HOP1_SEGMENTS: usize = 7;
/// Segment of the camera opening.
pub const SEG_CAM: usize = 0;
/// Segment of the development blocks (camera end to the development slack ring).
pub const SEG_DEV: usize = 1;
/// Segment of `(t, w_hat)` of the output opening.
pub const SEG_OUT_TW: usize = 2;
/// Segment of the low half `z_0` of the output opening's split response.
pub const SEG_OUT_Z0: usize = 3;
/// Segment of the high half `z_1` of the output opening's split response.
pub const SEG_OUT_Z1: usize = 4;
/// Segment of the output opening's blinding vectors.
pub const SEG_OUT_R: usize = 5;
/// Segment of the DCT blocks (second opening of `u_{w_1}`, remainder planes, masks).
pub const SEG_DCT: usize = 6;
/// Slack rings after the DCT block (every segment except the development one, whose slack ring
/// is the development layout's own).
const DCT_SLACKS: usize = HOP1_SEGMENTS - 1;

/// Witness offsets of the uplink DCT block inside a Hop 1 root witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkDctRootLayout {
    pub out_t_off: usize,
    pub out_t_len: usize,
    pub out_w_off: usize,
    pub out_w_len: usize,
    pub out_z0_off: usize,
    pub out_z1_off: usize,
    pub r_out_off: usize,
    pub m_out_blind: usize,
    pub r_vout_off: usize,
    pub m_vout_blind: usize,
    /// Partial evaluations of `u_{w_1}` at the DCT point and their blinding vector.
    pub w1b_off: usize,
    pub w1b_len: usize,
    pub r_vw1b_off: usize,
    pub m_vw1b_blind: usize,
    pub rem_t_off: usize,
    pub rem_t_len: usize,
    pub rem_w_off: usize,
    pub rem_w_len: usize,
    pub rem_z0_off: usize,
    pub rem_z1_off: usize,
    pub r_brem_off: usize,
    pub m_brem_blind: usize,
    pub r_vrem_off: usize,
    pub m_vrem_blind: usize,
    pub m_alg_off: usize,
    pub m_alg_rings: usize,
    pub m_alg_hat_len: usize,
    pub r_alg_off: usize,
    pub m_alg_blind: usize,
    pub sc1_mask_scalars: usize,
    pub sc2_base: usize,
    pub sc2_scalars: usize,
    pub k_alg: usize,
    /// `HOP1_SEGMENTS - 1` slack rings: camera, the four output parts, DCT.
    pub slack_off: usize,
    pub end: usize,
}

impl ZkDctRootLayout {
    /// Layout of the block starting at witness offset `start`, with the second opening of the
    /// byte commitment (`w1_r` chunks, partial-evaluation rank `w1_kappa_d`, blinding radix
    /// `w1_blind_bits_v`).
    pub fn compute(
        start: usize,
        cfg: &ZkDctRootConfig,
        w1_r: usize,
        w1_kappa_d: usize,
        w1_blind_bits_v: u32,
    ) -> Option<Self> {
        let (po, pr) = (&cfg.out, &cfg.rem);
        let ok_rank = |k: usize| (1..=crate::fold::MAX_LEVEL_RANK).contains(&k);
        if !po.m.is_power_of_two()
            || !pr.m.is_power_of_two()
            || po.r != HOP_COEFF_PLANES.checked_mul(cfg.out_r_plane)?
            || pr.r != cfg.l_rem.checked_mul(cfg.rem_r_plane)?
            || cfg.l_rem == 0
            || cfg.l_rem > 64
            || ![po.kappa, po.kappa2, pr.kappa, pr.kappa2, cfg.kappa_dout, cfg.kappa_drem, cfg.kappa_alg]
                .into_iter()
                .all(ok_rank)
        {
            return None;
        }
        let out_t_off = start;
        let out_t_len = BYTE_DIGITS.checked_mul(po.kappa)?.checked_mul(po.r)?;
        let out_w_off = out_t_off.checked_add(out_t_len)?;
        let out_w_len = 4 * BYTE_DIGITS * po.r;
        let out_z0_off = out_w_off.checked_add(out_w_len)?;
        let out_z1_off = out_z0_off.checked_add(po.m)?;
        let r_out_off = out_z1_off.checked_add(po.m)?;
        let m_out_blind = zk::cam_blind_cols(po.kappa2);
        let r_vout_off = r_out_off.checked_add(m_out_blind)?;
        let m_vout_blind = zk::crt_blind_cols(cfg.kappa_dout, ROOT_BLIND_BITS);
        let w1b_off = r_vout_off.checked_add(m_vout_blind)?;
        let w1b_len = 4 * BYTE_DIGITS * w1_r;
        let r_vw1b_off = w1b_off.checked_add(w1b_len)?;
        let m_vw1b_blind = zk::crt_blind_cols(w1_kappa_d, w1_blind_bits_v);
        let rem_t_off = r_vw1b_off.checked_add(m_vw1b_blind)?;
        let rem_t_len = BYTE_DIGITS.checked_mul(pr.kappa)?.checked_mul(pr.r)?;
        let rem_w_off = rem_t_off.checked_add(rem_t_len)?;
        let rem_w_len = 4 * BYTE_DIGITS * pr.r;
        let rem_z0_off = rem_w_off.checked_add(rem_w_len)?;
        let rem_z1_off = rem_z0_off.checked_add(pr.m)?;
        let r_brem_off = rem_z1_off.checked_add(pr.m)?;
        let m_brem_blind = zk::crt_blind_cols(pr.kappa2, ROOT_BLIND_BITS);
        let r_vrem_off = r_brem_off.checked_add(m_brem_blind)?;
        let m_vrem_blind = zk::crt_blind_cols(cfg.kappa_drem, ROOT_BLIND_BITS);
        let m_alg_off = r_vrem_off.checked_add(m_vrem_blind)?;
        let sc1_mask_scalars = 1 + 2 * cfg.ell_d;
        let sc2_scalars = 4 + 3 * cfg.ell_q + HOP_COEFF_PLANES + cfg.l_rem;
        let k_alg = sc1_mask_scalars + sc2_scalars;
        let m_alg_rings = packed_fq4_rings(k_alg);
        let m_alg_hat_len = BYTE_DIGITS * m_alg_rings;
        let r_alg_off = m_alg_off.checked_add(m_alg_hat_len)?;
        let m_alg_blind = zk::crt_blind_cols(cfg.kappa_alg, ROOT_BLIND_BITS);
        let slack_off = r_alg_off.checked_add(m_alg_blind)?;
        let end = slack_off.checked_add(DCT_SLACKS)?;
        Some(Self {
            out_t_off,
            out_t_len,
            out_w_off,
            out_w_len,
            out_z0_off,
            out_z1_off,
            r_out_off,
            m_out_blind,
            r_vout_off,
            m_vout_blind,
            w1b_off,
            w1b_len,
            r_vw1b_off,
            m_vw1b_blind,
            rem_t_off,
            rem_t_len,
            rem_w_off,
            rem_w_len,
            rem_z0_off,
            rem_z1_off,
            r_brem_off,
            m_brem_blind,
            r_vrem_off,
            m_vrem_blind,
            m_alg_off,
            m_alg_rings,
            m_alg_hat_len,
            r_alg_off,
            m_alg_blind,
            sc1_mask_scalars,
            sc2_base: sc1_mask_scalars,
            sc2_scalars,
            k_alg,
            slack_off,
            end,
        })
    }

    /// Rings of the block (independent of its start).
    pub fn block_len(&self) -> usize {
        self.end - self.out_t_off
    }

    /// End of the output block (start of the DCT segment).
    pub fn out_end(&self) -> usize {
        self.w1b_off
    }

    fn spec(&self, base: usize, n: usize) -> PackedFq4GadgetSpec {
        PackedFq4GadgetSpec {
            offset: self.m_alg_off,
            log_base: BYTE_LOG_BASE,
            digits: BYTE_DIGITS,
            scalar_base: base,
            num_scalars: n,
        }
    }

    /// All DCT mask scalars.
    pub fn alg_spec(&self) -> PackedFq4GadgetSpec {
        self.spec(0, self.k_alg)
    }

    /// `[delta_dct, g_sc2, nu masks]`.
    pub fn sc2_spec(&self) -> PackedFq4GadgetSpec {
        self.spec(self.sc2_base, self.sc2_scalars)
    }

    /// Level-0 norm segments of the whole Hop 1 witness: the camera opening `[0, cam_end)`, the
    /// development blocks `[cam_end, dev_slack)` (slack `dev_slack`, the development layout's own
    /// slack ring), the output block in four parts and the DCT blocks. The output response halves
    /// have their own bounds so that the two-sided binding radius of `u_1`'s inner matrix depends
    /// on them alone.
    pub fn norm_segments(&self, cam_end: usize, dev_slack: usize, beta: &[u64; HOP1_SEGMENTS]) -> NormSegments {
        let seg = |body_off: usize, end: usize, slack_idx: usize, beta: u64| NormSegment {
            body_off,
            body_len: end - body_off,
            slack_idx,
            beta,
        };
        NormSegments {
            num_ring_elems: self.end,
            segs: vec![
                seg(0, cam_end, self.slack_off, beta[SEG_CAM]),
                seg(cam_end, dev_slack, dev_slack, beta[SEG_DEV]),
                seg(self.out_t_off, self.out_z0_off, self.slack_off + 1, beta[SEG_OUT_TW]),
                seg(self.out_z0_off, self.out_z1_off, self.slack_off + 2, beta[SEG_OUT_Z0]),
                seg(self.out_z1_off, self.r_out_off, self.slack_off + 3, beta[SEG_OUT_Z1]),
                seg(self.r_out_off, self.out_end(), self.slack_off + 4, beta[SEG_OUT_R]),
                seg(self.w1b_off, self.slack_off, self.slack_off + 5, beta[SEG_DCT]),
            ],
        }
    }
}

/// Worst-case squared norms `(output block parts, DCT blocks)` of the block (the rules of the
/// development root: centered digits, worst-case split responses, uniform blinding vectors); the
/// output parts are `[(t, w_hat), z_0, z_1, blinding]`.
pub fn dct_block_norms_sq(cfg: &ZkDctRootConfig, lay: &ZkDctRootLayout, w1: &ZkByteRootConfig) -> ([u128; 4], u128) {
    let pcs = crate::hop2_proof::root_per_coeff_sq();
    let d = D as u128;
    let half = 1u128 << (ROOT_BLIND_BITS - 1);
    let out = crate::hop2_proof::hop_block_parts_sq(&cfg.out.to_params(), cfg.split_base_out, lay.m_out_blind, lay.m_vout_blind, pcs);
    let half_v = 1u128 << (w1.blind_bits_v - 1);
    let w1b = (lay.w1b_len as u128) * d * pcs / BYTE_DIGITS as u128 + (lay.m_vw1b_blind as u128) * d * half_v * half_v;
    let rem = hop_block_norm_sq_pub(&cfg.rem.to_params(), cfg.split_base_rem, 0, lay.m_vrem_blind, pcs)
        + (lay.m_brem_blind as u128) * d * half * half;
    let alg = (lay.m_alg_rings as u128) * d * pcs + (lay.m_alg_blind as u128) * d * half * half;
    (out, w1b + rem + alg)
}

/// Public inputs of the uplink DCT block of a Hop 1 root relation.
pub struct ZkDctRelationInputs<'a> {
    pub u_out: &'a [Rq],
    pub v_out: &'a [Rq],
    pub c_out: &'a [Challenge],
    pub u_rem: &'a [Rq],
    pub v_rem: &'a [Rq],
    pub c_rem: &'a [Challenge],
    pub sigma_dct: &'a [Fq4],
    pub rho_dct: Fq4,
    pub nu_dct: &'a NuBitsSchnorrSplitClaim4,
    pub u_alg: &'a [Rq],
    /// Second opening of `u_{w_1}`: partial-evaluation commitment and point `sigma_d` (the final
    /// point of the DCT `SC1`).
    pub v_w1b: &'a [Rq],
    pub sigma_d: &'a [Fq4],
    /// DCT `SC1` final claim: `q~(sigma_d)`, the mask combiner and the final value.
    pub q_val: Fq4,
    pub rho_sc1: Fq4,
    pub e_final: Fq4,
}

/// Append the rows of the uplink DCT block. `w1`/`w1_lay` and `c_w1` are the byte commitment of
/// the development root and its Stage-1 challenges (shared by both opening points).
#[allow(clippy::too_many_arguments)]
pub fn push_dct_rows(
    rows: &mut Vec<LinearRow>,
    ct_rows: &mut Vec<CtRow>,
    cfg: &ZkDctRootConfig,
    lay: &ZkDctRootLayout,
    w1: &ZkByteRootConfig,
    w1_lay: &ZkByteRootLayout,
    c_w1: &[Challenge],
    inp: &ZkDctRelationInputs<'_>,
    threads: usize,
) {
    let po = cfg.out.to_params();
    let pr = cfg.rem.to_params();
    assert_eq!(inp.u_out.len(), po.kappa2, "u_out length");
    assert_eq!(inp.v_out.len(), cfg.kappa_dout, "v_out length");
    assert_eq!(inp.u_rem.len(), pr.kappa2, "u_rem length");
    assert_eq!(inp.v_rem.len(), cfg.kappa_drem, "v_rem length");
    assert_eq!(inp.u_alg.len(), cfg.kappa_alg, "u_alg length");
    assert_eq!(inp.v_w1b.len(), w1.kappa_d, "v_w1b length");
    assert_eq!(inp.sigma_d.len(), cfg.ell_d, "sigma_d length");
    assert_eq!(inp.sigma_dct.len(), cfg.ell_q, "sigma_dct length");
    assert_eq!(c_w1.len(), w1.params.r, "c_w1 length");

    // Output block: B_1 t + B_{1,blind} r_1 = u_1, D_out w_hat + D_{out,blind} r = v_out,
    // A_1 z = sum c G(t), tensor rows at sigma_dct.
    push_hop_block_rows_pub(
        rows, &po, cfg.out_r_plane, HOP_COEFF_PLANES, lay.out_t_off, lay.out_t_len, lay.out_w_off,
        lay.out_w_len, lay.out_z0_off, lay.out_z1_off, lay.r_out_off, lay.m_out_blind, lay.r_vout_off,
        lay.m_vout_blind, cfg.kappa_dout, cfg.split_base_out, Some(cfg.out_seed_b_blind), 0,
        cfg.seed_dout_256, cfg.seed_dout_blind_256, inp.u_out, inp.v_out, None, inp.sigma_dct,
        inp.nu_dct.eta_a, inp.c_out, true, threads,
    );

    // Second opening of u_{w_1} at sigma_d: D_{w1} w_hat' + D_{w1,blind} r' = v_{w1}', and
    // <z_{w1}, a(sigma_d)> - sum_i c_i G(w_hat'[s, i]) = -(sum_i c_i) 128 g.c[s] on the shared
    // response z_{w1} of the development root.
    for a in 0..w1.kappa_d {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    domain: MatrixDomain::Ntt,
                    seed: w1.seed_d_256,
                    row_idx: a,
                    offset: lay.w1b_off,
                    len: lay.w1b_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    domain: MatrixDomain::Ntt,
                    seed: w1.seed_d_blind_256,
                    row_idx: a,
                    offset: lay.r_vw1b_off,
                    len: lay.m_vw1b_blind,
                    scale: F::ONE,
                },
            ],
            inp.v_w1b[a],
        ));
    }
    let pb = &w1.params;
    let ell_m_b = pb.m.trailing_zeros() as usize;
    let c_b: Vec<Rq> = c_w1.iter().map(Challenge::to_rq).collect();
    let sum_c_b = c_b.iter().fold(Rq::zero(), |acc, c| acc.add(c));
    let neg_sum_c_b = neg_rq(&sum_c_b);
    let g_b = build_g_rq4(&inp.sigma_d[0..6]);
    let point_in = inp.sigma_d[6..6 + ell_m_b].to_vec();
    let bz_b = i64_to_f(w1.split_base);
    for s in 0..4 {
        let entries: Vec<(usize, Rq)> = (0..pb.r)
            .map(|i| (lay.w1b_off + (s * pb.r + i) * BYTE_DIGITS, neg_rq(&c_b[i])))
            .collect();
        rows.push(LinearRow::new(
            vec![
                RowTerm::TensorEvalFq4Split {
                    g: g_b,
                    rho_in: point_in.clone(),
                    limb: s as u8,
                    offset0: w1_lay.z0_off,
                    offset1: w1_lay.z1_off,
                    scale1: bz_b,
                },
                RowTerm::GadgetWeighted { log_base: BYTE_LOG_BASE, digits: BYTE_DIGITS, entries },
            ],
            neg_sum_c_b.mul(&mul_by_center_ones(&g_b.c[s])),
        ));
    }

    // Remainder block.
    push_hop_block_rows_pub(
        rows, &pr, cfg.rem_r_plane, cfg.l_rem, lay.rem_t_off, lay.rem_t_len, lay.rem_w_off,
        lay.rem_w_len, lay.rem_z0_off, lay.rem_z1_off, lay.r_brem_off, lay.m_brem_blind,
        lay.r_vrem_off, lay.m_vrem_blind, cfg.kappa_drem, cfg.split_base_rem,
        Some(cfg.seed_brem_blind_256), 0, cfg.seed_drem_256, cfg.seed_drem_blind_256, inp.u_rem,
        inp.v_rem, None, inp.sigma_dct, inp.nu_dct.eta_b, inp.c_rem, true, threads,
    );

    // Mask commitment: D_alg m_hat + D_{alg,blind} r = u_{alg,dct}.
    for a in 0..cfg.kappa_alg {
        rows.push(LinearRow::new(
            vec![
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_dalg_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: lay.m_alg_off,
                    len: lay.m_alg_hat_len,
                    scale: F::ONE,
                },
                RowTerm::PrgMatrixRow256 {
                    seed: cfg.seed_dalg_blind_256,
                    domain: MatrixDomain::Ntt,
                    row_idx: a,
                    offset: lay.r_alg_off,
                    len: lay.m_alg_blind,
                    scale: F::ONE,
                },
            ],
            inp.u_alg[a],
        ));
    }

    // SC1 final claim (4 constant-term rows): q~(sigma_d) w_1~(sigma_d) + rho g_sc1(sigma_d)
    // + 2^{-ell_d} delta_dct = e_final, with w_1~(sigma_d) = <w', bout(sigma_d)>
    // on the second partial evaluations.
    let alg_spec = lay.alg_spec();
    let sc1_w = UniSumMask4::eval_weights(inp.sigma_d);
    let link = Fq4::from_base(F(P.div_ceil(2)).pow(cfg.ell_d as u64));
    let mut mask_terms: Vec<(usize, Fq4)> =
        sc1_w.iter().enumerate().map(|(i, &w)| (i, inp.rho_sc1.mul(w))).collect();
    mask_terms.push((lay.sc2_base, link));
    let bout = &eq_table_ext(&inp.sigma_d[6 + ell_m_b..])[..pb.r];
    let e_limbs = inp.e_final.to_base_coeffs();
    for s in 0..4 {
        let mut entries = Vec::with_capacity(4 * pb.r);
        for (i, &bo) in bout.iter().enumerate() {
            let lw = fq4_limb_weights(inp.q_val.mul(bo), s as u8);
            for (a, &w) in lw.iter().enumerate() {
                if w != F::ZERO {
                    entries.push((lay.w1b_off + (a * pb.r + i) * BYTE_DIGITS, w));
                }
            }
        }
        ct_rows.push(CtRow::new(
            vec![
                RowTerm::GadgetScalarWeighted { log_base: BYTE_LOG_BASE, digits: BYTE_DIGITS, entries },
                gadget_weighted_packed_fq4_term(&alg_spec, &mask_terms, s as u8),
            ],
            e_limbs[s],
        ));
    }
    ct_rows.extend_from_slice(&nu_bits_schnorr_split_ct_rows(
        lay.out_w_off, po.m, cfg.out_r_plane, HOP_COEFF_PLANES,
        lay.rem_w_off, pr.m, cfg.rem_r_plane, cfg.l_rem,
        BYTE_LOG_BASE, BYTE_DIGITS, inp.sigma_dct, inp.rho_dct, &lay.sc2_spec(), inp.nu_dct,
    ));
}

// ------------------------------------------------------------------------------------------------
// Prover and verifier steps of the block
// ------------------------------------------------------------------------------------------------

use crate::compress::{
    absorb_rq_slice_labeled, commit_i16_256_ntt_par,
    squeeze_stage1_challenges_labeled, ProveError,
};
use crate::dct_proof::{open_col_masks_w_evals, DctOp, DctSc1Source, MCU_BLK_VARS};
use crate::hop2::HopCommitment;
use crate::rangeproof::{
    prove_nu_bits_schnorr_split, verify_nu_bits_schnorr_split, NuBitsSchnorrMask4,
    NuBitsSchnorrProof4,
};
use crate::rel::pack_fq4_scalars;
use crate::sumcheck_ext::{
    prove_masked_block_weighted_sc2_slices_ext, prove_masked_sc1_source, sample_fq4_from_rng,
    verify_masked_fused_range_cubic_ext, verify_masked_sc1_ext, CubicUniSumMask4, MaskedSc1Proof4,
    MaskedSc2Proof4, Transcript,
};
use crate::zk::ZkRng;

/// Published part of the uplink DCT block of a Hop 1 proof.
#[derive(Clone, PartialEq, Eq)]
pub struct DctBlockProof {
    /// Commitment to the weighted remainder planes.
    pub u_rem: Vec<Rq>,
    /// Commitment to the DCT masks.
    pub u_alg: Vec<Rq>,
    /// Batched `SC2` over all `11 + l_rem` output and remainder bit planes.
    pub sc2: MaskedSc2Proof4,
    /// Split-commitment `nu_bits` Schnorr proof for `sc2`.
    pub nu: NuBitsSchnorrProof4,
    pub sc1: MaskedSc1Proof4,
    /// Partial-evaluation commitments: `u_{w_1}` at the DCT point, the output planes, the
    /// remainder planes.
    pub v_w1: Vec<Rq>,
    pub v_out: Vec<Rq>,
    pub v_rem: Vec<Rq>,
}

impl DctBlockProof {
    /// Serialized size in bytes (rings of 512 B, `F_{q^4}` scalars of 32 B).
    pub fn serialized_bytes(&self) -> usize {
        let rings = self.u_rem.len() + self.u_alg.len() + self.v_w1.len() + self.v_out.len() + self.v_rem.len();
        let sc2 = 2 + 3 * self.sc2.round_polys.len();
        let nu = 2 + self.nu.z_nu.len();
        let scalars = sc2 + nu + 1 + 2 * self.sc1.round_polys.len();
        rings * D * 8 + scalars * 32
    }

    fn rings(&self) -> impl Iterator<Item = &Rq> {
        self.u_rem.iter().chain(&self.u_alg).chain(&self.v_w1).chain(&self.v_out).chain(&self.v_rem)
    }
}

const U_REM_LABEL: &[u8] = b"zk-hop1-dct-u-rem";
const U_ALG_LABEL: &[u8] = b"zk-hop1-dct-u-alg";
const V_W1_LABEL: &[u8] = b"zk-hop1-dct-v-w1";
const V_OUT_LABEL: &[u8] = b"zk-hop1-dct-v-out";
const V_REM_LABEL: &[u8] = b"zk-hop1-dct-v-rem";

/// Absorb the statement part of the block (descriptor, dimensions, output commitment).
pub fn absorb_statement(tr: &mut Transcript, cfg: &ZkDctRootConfig, op: &DctOp, u_out: &[Rq]) {
    op.absorb(tr);
    tr.absorb_u64(b"hop1_ell_d", cfg.ell_d as u64);
    tr.absorb_u64(b"hop1_ell_q", cfg.ell_q as u64);
    absorb_rq_slice_labeled(tr, b"zk-hop1-u-1", u_out);
}

/// Bytes of an MCU-major image as an interleaved raster image (`width`, `height` multiples of 16).
pub fn mcu_major_to_raster(w: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; 3 * width * height];
    let mcu_cols = width / 16;
    for (y, row) in out.chunks_mut(3 * width).enumerate() {
        let (mr, py) = (y / 16, y % 16);
        for mc in 0..mcu_cols {
            let src = crate::dct_proof::MCU_WORDS * D * (mr * mcu_cols + mc) + 48 * py;
            row[48 * mc..48 * mc + 48].copy_from_slice(&w[src..src + 48]);
        }
    }
    out
}

/// Prover state of the block from the commitment phase to the root witness.
pub struct DctBlockProver<'a> {
    cfg: &'a ZkDctRootConfig,
    lay: &'a ZkDctRootLayout,
    op: &'a DctOp,
    out: &'a HopCommitment,
    out_seed: &'a [u8; zk::SECRET_SEED_BYTES],
    rem_packed: Vec<Vec<u64>>,
    rem_col_masks: Vec<u64>,
    pub u_rem: Vec<Rq>,
    t_rem: Vec<Vec<Rq>>,
    r_brem: Vec<[i16; D]>,
    sc1_mask: crate::sumcheck_ext::UniSumMask4,
    delta_dct: Fq4,
    sc2_mask: CubicUniSumMask4,
    nu_mask: NuBitsSchnorrMask4,
    m_alg_hat: Vec<[i16; D]>,
    r_alg: Vec<[i16; D]>,
    pub u_alg: Vec<Rq>,
}

/// Sum-check outputs of the block (prover side).
pub struct DctBlockSumchecks {
    pub sc2: crate::sumcheck_ext::MaskedSc2ProverOutput,
    pub nu: NuBitsSchnorrProof4,
    pub nu_claim: NuBitsSchnorrSplitClaim4,
    pub sc1: crate::sumcheck_ext::MaskedSc1ProverOutput,
}

/// Stage-1 decomposed witnesses and blinding vectors of the DCT block before matrix commitment.
pub(crate) struct DctStage1Prepared {
    pub w_hat_w1: Vec<[i16; D]>,
    pub r_vw1: Vec<[i16; D]>,
    pub w_hat_out: Vec<[i16; D]>,
    pub r_vout: Vec<[i16; D]>,
    pub w_hat_rem: Vec<[i16; D]>,
    pub r_vrem: Vec<[i16; D]>,
}

impl Drop for DctStage1Prepared {
    fn drop(&mut self) {
        zk::zeroize_i16_polys(&mut self.r_vw1);
        zk::zeroize_i16_polys(&mut self.r_vout);
        zk::zeroize_i16_polys(&mut self.r_vrem);
    }
}

/// Stage-1 material of the block.
pub struct DctBlockStage1 {
    pub v_w1: Vec<Rq>,
    pub v_out: Vec<Rq>,
    pub v_rem: Vec<Rq>,
    w_hat_w1: Vec<[i16; D]>,
    r_vw1: Vec<[i16; D]>,
    w_hat_out: Vec<[i16; D]>,
    r_vout: Vec<[i16; D]>,
    w_hat_rem: Vec<[i16; D]>,
    r_vrem: Vec<[i16; D]>,
    pub c_out: Vec<Challenge>,
    pub c_rem: Vec<Challenge>,
    z_out: Vec<[i64; D]>,
    z_rem: Vec<[i64; D]>,
}

impl<'a> DctBlockProver<'a> {
    /// Commit the remainder planes of the DCT of `w` (MCU-major input bytes) and the DCT masks.
    /// `out` must commit the coefficients of the same image.
    #[allow(clippy::too_many_arguments)]
    pub fn commit<R: ZkRng>(
        cfg: &'a ZkDctRootConfig,
        lay: &'a ZkDctRootLayout,
        op: &'a DctOp,
        out: &'a HopCommitment,
        out_seed: &'a [u8; zk::SECRET_SEED_BYTES],
        w: &[u8],
        rng: &mut R,
        threads: usize,
    ) -> Result<Self, ProveError> {
        let sp = crate::vtime::span("dctc_encode");
        let (coeffs, rem_packed) = op
            .encode_mcu_major_packed_par(w, threads)
            .map_err(|_| ProveError::InvalidInput("DCT input out of range"))?;
        sp.stop();
        Self::commit_encoded(cfg, lay, op, out, out_seed, coeffs, rem_packed, rng, threads)
    }

    /// Commit from pre-encoded DCT `(coeffs, rem_packed)` without re-encoding the image.
    /// `coeffs` is verified against `out` in debug builds and dropped immediately before the
    /// remainder commitment so it does not overlap the lookup or sum-check working sets.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_encoded<R: ZkRng>(
        cfg: &'a ZkDctRootConfig,
        lay: &'a ZkDctRootLayout,
        op: &'a DctOp,
        out: &'a HopCommitment,
        out_seed: &'a [u8; zk::SECRET_SEED_BYTES],
        coeffs: zkd_jpeg_core::Coeffs,
        rem_packed: Vec<Vec<u64>>,
        rng: &mut R,
        threads: usize,
    ) -> Result<Self, ProveError> {
        let pr = cfg.rem.to_params();
        let sp = crate::vtime::span("dctc_encode");
        if out.u.len() != cfg.out.kappa2 {
            return Err(ProveError::InvalidInput("output commitment does not match the DCT of the image"));
        }
        #[cfg(debug_assertions)]
        {
            let out_cp = crate::hop2::HopCommitProfile {
                width: op.desc.width,
                height: op.desc.height,
                m: cfg.out.m,
                r_plane: cfg.out_r_plane,
                params: cfg.out.to_params(),
                seed_b_blind: Some(cfg.out_seed_b_blind),
                zk: true,
                commit_seed: [0; 32],
                digest: [0; 32],
            };
            let same = out_cp
                .planes_encode(&coeffs, &out.packed_planes, threads)
                .map_err(|_| ProveError::InvalidInput("DCT coefficients"))?;
            debug_assert!(same, "output commitment does not match the DCT of the image");
        }
        drop(coeffs);
        sp.stop();
        let sp = crate::vtime::span("dctc_rem_commit");
        let rem_col_masks =
            crate::rangeproof::build_col_masks_from_packed_planes(&rem_packed, pr.m, cfg.rem_r_plane, threads);
        // The planes are rebuilt from the column masks for the sum-checks (not held through the
        // lookup).
        drop(rem_packed);
        let rem_packed = Vec::new();
        let (mut u_rem, t_rem, _, _) =
            crate::greyhound::commit_bits_col_masks_ntt_with_timings(&pr, &rem_col_masks, threads);
        let r_brem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_brem_blind);
        let ub = commit_i16_256_ntt_par(&cfg.seed_brem_blind_256, pr.kappa2, &r_brem, threads);
        for (dst, b) in u_rem.iter_mut().zip(&ub) {
            *dst = dst.add(b);
        }
        sp.stop();
        let sc1_mask = UniSumMask4::sample_uniform(rng, cfg.ell_d);
        let delta_dct = sample_fq4_from_rng(rng);
        let sc2_mask = CubicUniSumMask4::sample_uniform(rng, cfg.ell_q);
        let nu_mask = NuBitsSchnorrMask4::sample_uniform(rng, HOP_COEFF_PLANES + cfg.l_rem);
        let mut alg = Vec::with_capacity(lay.m_alg_rings * (D / 4));
        alg.extend_from_slice(&sc1_mask.to_scalars());
        alg.push(delta_dct);
        alg.extend_from_slice(&sc2_mask.to_scalars());
        alg.extend_from_slice(&nu_mask.to_scalars());
        if alg.len() != lay.k_alg {
            return Err(ProveError::InvalidInput("DCT mask layout mismatch"));
        }
        while alg.len() < lay.m_alg_rings * (D / 4) {
            alg.push(sample_fq4_from_rng(rng));
        }
        let mut m_alg_hat = Vec::with_capacity(lay.m_alg_hat_len);
        for e in &pack_fq4_scalars(&alg) {
            m_alg_hat.extend_from_slice(&decomp::dig_balanced(e, BYTE_LOG_BASE, BYTE_DIGITS));
        }
        let r_alg = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_alg_blind);
        let mut u_alg = commit_i16_256_ntt_par(&cfg.seed_dalg_256, cfg.kappa_alg, &m_alg_hat, threads);
        let ub = commit_i16_256_ntt_par(&cfg.seed_dalg_blind_256, cfg.kappa_alg, &r_alg, threads);
        for (dst, b) in u_alg.iter_mut().zip(&ub) {
            *dst = dst.add(b);
        }
        Ok(Self {
            cfg,
            lay,
            op,
            out,
            out_seed,
            rem_packed,
            rem_col_masks,
            u_rem,
            t_rem,
            r_brem,
            sc1_mask,
            delta_dct,
            sc2_mask,
            nu_mask,
            m_alg_hat,
            r_alg,
            u_alg,
        })
    }

    /// Absorb the block's pre-challenge commitments.
    pub fn absorb_commitments(&self, tr: &mut Transcript) {
        absorb_rq_slice_labeled(tr, U_REM_LABEL, &self.u_rem);
        absorb_rq_slice_labeled(tr, U_ALG_LABEL, &self.u_alg);
    }

    /// Batched `SC2` (`out` + `rem`) and the DCT `SC1` over the input bytes `w` (MCU-major, at
    /// least `768 N_mcu` and at most `2^ell_d` bytes).
    pub fn prove_sumchecks(&mut self, tr: &mut Transcript, w: &[u8], threads: usize) -> DctBlockSumchecks {
        let (cfg, op) = (self.cfg, self.op);
        let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
        let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
        let sp = crate::vtime::span("dcts_weights");
        let block_weights = op.build_block_weights_par(&rho_mcu, &rho_blk, threads);
        sp.stop();
        let sp = crate::vtime::span("dcts_planes");
        if self.rem_packed.is_empty() {
            self.rem_packed =
                crate::rangeproof::planes_from_col_masks(&self.rem_col_masks, cfg.rem.m, cfg.rem_r_plane, cfg.l_rem, op.num_blocks, threads);
        }
        sp.stop();
        let sp = crate::vtime::span("dcts_sc2");
        let mut planes_refs: Vec<&[u64]> = Vec::with_capacity(HOP_COEFF_PLANES + cfg.l_rem);
        for p in &self.out.packed_planes {
            planes_refs.push(p.as_slice());
        }
        for p in &self.rem_packed {
            planes_refs.push(p.as_slice());
        }
        let mut weights: Vec<[[u64; 64]; 2]> = Vec::with_capacity(HOP_COEFF_PLANES + cfg.l_rem);
        weights.extend_from_slice(&op.out_freq_weights);
        weights.extend_from_slice(&op.rem_freq_weights);
        let tau = tr.challenge_vec_fq4(b"tau_dct", cfg.ell_q);
        let gamma = tr.challenge_fq4(b"gamma_dct");
        let beta = tr.challenge_fq4(b"beta_dct");
        let sc2 = prove_masked_block_weighted_sc2_slices_ext(
            &planes_refs, op.num_blocks, cfg.ell_q, &weights, &rho_blk[..6], &block_weights, &tau,
            gamma, beta, &self.sc2_mask, self.delta_dct, tr, threads,
        );
        let (a, b) = DctOp::weighted_nu_quad_coeffs(
            op.num_blocks, &weights, &rho_blk[..6], &block_weights, &tau, &sc2.sigma, gamma, beta,
        );
        let (nu, nu_claim) = prove_nu_bits_schnorr_split(
            &a, &b, &sc2.nu_bits, HOP_COEFF_PLANES, sc2.e_final, &self.nu_mask, tr,
        );
        drop(planes_refs);
        drop(block_weights);
        self.rem_packed = Vec::new();
        sp.stop();
        let sp = crate::vtime::span("dcts_sc1_src");
        let mut src = DctSc1Source::new(op, w, &rho_mcu, &rho_blk, cfg.ell_d, threads);
        sp.stop();
        let sp = crate::vtime::span("dcts_sc1");
        let sc1 = prove_masked_sc1_source(cfg.ell_d, &mut src, &self.sc1_mask, self.delta_dct, tr);
        sp.stop();
        DctBlockSumchecks { sc2, nu, nu_claim, sc1 }
    }

    /// Decompose the DCT Stage-1 partial evaluations and sample `(r_vw1, r_vout, r_vrem)` in the
    /// canonical RNG order so their commitments can be batched with the development Stage-1
    /// commitments.
    pub(crate) fn stage1_prepare<R: ZkRng>(
        &self,
        sc: &DctBlockSumchecks,
        w1: &ZkByteRootConfig,
        w_evals_w1: &[Vec<Rq>; 4],
        rng: &mut R,
        threads: usize,
    ) -> Result<DctStage1Prepared, ProveError> {
        let (cfg, lay) = (self.cfg, self.lay);
        let po = cfg.out.to_params();
        let pr = cfg.rem.to_params();
        let w_hat_w1 = crate::e2e::decompose_w_evals_balanced_par(w_evals_w1, threads)
            .ok_or(ProveError::RootCompleteness)?;
        let r_vw1 = zk::sample_crt_blinding_i16(rng, w1.blind_bits_v, lay.m_vw1b_blind);
        let ev_out = open_col_masks_w_evals(
            &po, cfg.out_r_plane, HOP_COEFF_PLANES, &sc.sc2.sigma, sc.nu_claim.eta_a, &self.out.col_masks, threads,
        );
        let w_hat_out = crate::e2e::decompose_w_evals_balanced_par(&ev_out, threads)
            .ok_or(ProveError::RootCompleteness)?;
        let r_vout = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vout_blind);
        let ev_rem = open_col_masks_w_evals(
            &pr, cfg.rem_r_plane, cfg.l_rem, &sc.sc2.sigma, sc.nu_claim.eta_b, &self.rem_col_masks, threads,
        );
        let w_hat_rem = crate::e2e::decompose_w_evals_balanced_par(&ev_rem, threads)
            .ok_or(ProveError::RootCompleteness)?;
        let r_vrem = zk::sample_crt_blinding_i16(rng, ROOT_BLIND_BITS, lay.m_vrem_blind);
        Ok(DctStage1Prepared { w_hat_w1, r_vw1, w_hat_out, r_vout, w_hat_rem, r_vrem })
    }

    /// Assemble [`DctBlockStage1`] from prepared Stage-1 witnesses and their batched commitments.
    pub(crate) fn stage1_finish(
        mut prep: DctStage1Prepared,
        v_w1: Vec<Rq>,
        v_out: Vec<Rq>,
        v_rem: Vec<Rq>,
    ) -> DctBlockStage1 {
        DctBlockStage1 {
            v_w1,
            v_out,
            v_rem,
            w_hat_w1: core::mem::take(&mut prep.w_hat_w1),
            r_vw1: core::mem::take(&mut prep.r_vw1),
            w_hat_out: core::mem::take(&mut prep.w_hat_out),
            r_vout: core::mem::take(&mut prep.r_vout),
            w_hat_rem: core::mem::take(&mut prep.w_hat_rem),
            r_vrem: core::mem::take(&mut prep.r_vrem),
            c_out: Vec::new(),
            c_rem: Vec::new(),
            z_out: Vec::new(),
            z_rem: Vec::new(),
        }
    }

    /// Fold the Stage-1 responses `(z_out, z_rem)` once `(c_out, c_rem)` are squeezed.
    pub(crate) fn fold_stage1_responses(&self, st: &mut DctBlockStage1, threads: usize) {
        let po = self.cfg.out.to_params();
        let pr = self.cfg.rem.to_params();
        st.z_out = crate::e2e::fold_stage1_bits_col_masks_par(
            &self.out.col_masks, po.m, po.r, &st.c_out, false, true, threads,
        );
        st.z_rem = crate::e2e::fold_stage1_bits_col_masks_par(
            &self.rem_col_masks, pr.m, pr.r, &st.c_rem, false, true, threads,
        );
    }

    /// Write the DCT root-witness body and reserve trailing segment slack slots directly into
    /// `y0_buf` in parallel.
    pub(crate) fn write_witness_body(
        &self,
        st: &mut DctBlockStage1,
        y0_buf: &mut crate::e2e::ParWitnessBuf,
        threads: usize,
    ) -> Result<usize, ProveError> {
        let (cfg, lay) = (self.cfg, self.lay);
        if y0_buf.len() != lay.out_t_off {
            return Err(ProveError::InvalidInput("Hop 1 root witness layout mismatch"));
        }
        if st.z_out.is_empty() && st.z_rem.is_empty() {
            self.fold_stage1_responses(st, threads);
        }
        y0_buf
            .write_centered_u8_digits(&self.out.t, threads)
            .ok_or(ProveError::RootCompleteness)?;
        y0_buf.write_slice(&st.w_hat_out, threads);
        y0_buf
            .write_split_z(&st.z_out, cfg.split_base_out, threads)
            .ok_or(ProveError::RootCompleteness)?;
        st.z_out = Vec::new();
        let mut r_out = zk::sample_cam_blinding(self.out_seed, lay.m_out_blind);
        y0_buf.write_slice(&r_out, threads);
        zk::zeroize_i16_polys(&mut r_out);
        y0_buf.write_slice(&st.r_vout, threads);
        y0_buf.write_slice(&st.w_hat_w1, threads);
        y0_buf.write_slice(&st.r_vw1, threads);
        y0_buf
            .write_centered_u8_digits(&self.t_rem, threads)
            .ok_or(ProveError::RootCompleteness)?;
        y0_buf.write_slice(&st.w_hat_rem, threads);
        y0_buf
            .write_split_z(&st.z_rem, cfg.split_base_rem, threads)
            .ok_or(ProveError::RootCompleteness)?;
        st.z_rem = Vec::new();
        y0_buf.write_slice(&self.r_brem, threads);
        y0_buf.write_slice(&st.r_vrem, threads);
        y0_buf.write_slice(&self.m_alg_hat, threads);
        y0_buf.write_slice(&self.r_alg, threads);
        if y0_buf.len() != lay.slack_off {
            return Err(ProveError::InvalidInput("Hop 1 root witness layout mismatch"));
        }
        let slack_idx = y0_buf.reserve_zero_slots(DCT_SLACKS);
        Ok(slack_idx)
    }

    /// Populate all seven Hop 1 Level-0 segment slack rings in `y0` in parallel.
    pub(crate) fn fill_segment_slacks(
        &self,
        y0: &mut [[i16; D]],
        cam_end: usize,
        dev_slack_idx: usize,
        dct_slack_idx: usize,
        threads: usize,
    ) -> Result<(), ProveError> {
        let (cfg, lay) = (self.cfg, self.lay);
        let slack = |body: &[[i16; D]], beta: u64| {
            crate::e2e::build_norm_slack_ring_i16_par(body, beta, threads)
                .ok_or(ProveError::RootCompleteness)
        };
        let dev = slack(&y0[cam_end..dev_slack_idx], cfg.seg_beta[SEG_DEV])?;
        let slacks = [
            slack(&y0[..cam_end], cfg.seg_beta[SEG_CAM])?,
            slack(&y0[lay.out_t_off..lay.out_z0_off], cfg.seg_beta[SEG_OUT_TW])?,
            slack(&y0[lay.out_z0_off..lay.out_z1_off], cfg.seg_beta[SEG_OUT_Z0])?,
            slack(&y0[lay.out_z1_off..lay.r_out_off], cfg.seg_beta[SEG_OUT_Z1])?,
            slack(&y0[lay.r_out_off..lay.out_end()], cfg.seg_beta[SEG_OUT_R])?,
            slack(&y0[lay.w1b_off..lay.slack_off], cfg.seg_beta[SEG_DCT])?,
        ];
        y0[dev_slack_idx] = dev;
        y0[dct_slack_idx..dct_slack_idx + DCT_SLACKS].copy_from_slice(&slacks);
        Ok(())
    }

    /// The published part of the block.
    pub fn proof(&self, sc: &DctBlockSumchecks, st: &DctBlockStage1) -> DctBlockProof {
        DctBlockProof {
            u_rem: self.u_rem.clone(),
            u_alg: self.u_alg.clone(),
            sc2: sc.sc2.proof.clone(),
            nu: sc.nu.clone(),
            sc1: sc.sc1.proof.clone(),
            v_w1: st.v_w1.clone(),
            v_out: st.v_out.clone(),
            v_rem: st.v_rem.clone(),
        }
    }
}

impl Drop for DctBlockProver<'_> {
    fn drop(&mut self) {
        zk::zeroize_i16_polys(&mut self.r_brem);
        zk::zeroize_i16_polys(&mut self.r_alg);
        zk::zeroize_i16_polys(&mut self.m_alg_hat);
    }
}

impl Drop for DctBlockStage1 {
    fn drop(&mut self) {
        zk::zeroize_i16_polys(&mut self.r_vw1);
        zk::zeroize_i16_polys(&mut self.r_vout);
        zk::zeroize_i16_polys(&mut self.r_vrem);
    }
}

/// Absorb the block's partial-evaluation commitments.
pub fn absorb_stage1(tr: &mut Transcript, v_w1: &[Rq], v_out: &[Rq], v_rem: &[Rq]) {
    absorb_rq_slice_labeled(tr, V_W1_LABEL, v_w1);
    absorb_rq_slice_labeled(tr, V_OUT_LABEL, v_out);
    absorb_rq_slice_labeled(tr, V_REM_LABEL, v_rem);
}

/// Squeeze the block's Stage-1 challenges `(c_out, c_rem)` (after the development challenges).
pub fn squeeze_stage1(tr: &mut Transcript, cfg: &ZkDctRootConfig) -> (Vec<Challenge>, Vec<Challenge>) {
    let c_out = squeeze_stage1_challenges_labeled(tr, b"hop1_dct_c_out", cfg.out.r);
    let c_rem = squeeze_stage1_challenges_labeled(tr, b"hop1_dct_c_rem", cfg.rem.r);
    (c_out, c_rem)
}

/// Verifier claims of the block's sum-checks.
pub struct DctBlockClaims {
    pub sigma_dct: Vec<Fq4>,
    pub rho_dct: Fq4,
    pub nu_dct: NuBitsSchnorrSplitClaim4,
    pub sigma_d: Vec<Fq4>,
    pub q_val: Fq4,
    pub rho_sc1: Fq4,
    pub e_final: Fq4,
}

/// Shape checks of a published block.
pub fn check_shape(cfg: &ZkDctRootConfig, w1: &ZkByteRootConfig, p: &DctBlockProof) -> bool {
    p.u_rem.len() == cfg.rem.kappa2
        && p.u_alg.len() == cfg.kappa_alg
        && p.v_w1.len() == w1.kappa_d
        && p.v_out.len() == cfg.kappa_dout
        && p.v_rem.len() == cfg.kappa_drem
        && p.nu.z_nu.len() == HOP_COEFF_PLANES + cfg.l_rem
        && p.rings().all(crate::rel::is_canonical_rq)
}

/// Verify the block's sum-checks (after its commitments were absorbed with the development
/// commitments) and return the claims for the root relation. All operator evaluations are
/// succinct: block class sums and the MCU-major `q~` by division transducers.
pub fn verify_sumchecks(
    tr: &mut Transcript,
    cfg: &ZkDctRootConfig,
    op: &DctOp,
    p: &DctBlockProof,
) -> Option<DctBlockClaims> {
    let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
    let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
    let total_planes = HOP_COEFF_PLANES + cfg.l_rem;
    let mut weights: Vec<[[u64; 64]; 2]> = Vec::with_capacity(total_planes);
    weights.extend_from_slice(&op.out_freq_weights);
    weights.extend_from_slice(&op.rem_freq_weights);
    let tau = tr.challenge_vec_fq4(b"tau_dct", cfg.ell_q);
    let gamma = tr.challenge_fq4(b"gamma_dct");
    let beta = tr.challenge_fq4(b"beta_dct");
    let claim = verify_masked_fused_range_cubic_ext(&p.sc2, cfg.ell_q, total_planes, tr)?;
    let (a, b) = op.kron_nu_quad_coeffs(&weights, &rho_mcu, &rho_blk, &tau, &claim.sigma, gamma, beta);
    let nu_dct = verify_nu_bits_schnorr_split(&p.nu, &a, &b, HOP_COEFF_PLANES, claim.e_final, tr)?;
    let required = claim.s_rem_hat.sub(op.eval_offset(&rho_mcu, &rho_blk));
    let sc1 = verify_masked_sc1_ext(&p.sc1, cfg.ell_d, required, tr)?;
    let q_val = op.eval_q_at_mcu_major(&rho_mcu, &rho_blk, &sc1.sigma);
    Some(DctBlockClaims {
        sigma_dct: claim.sigma,
        rho_dct: claim.rho,
        nu_dct,
        sigma_d: sc1.sigma,
        q_val,
        rho_sc1: sc1.rho,
        e_final: sc1.e_final,
    })
}

impl DctBlockClaims {
    /// Root-relation inputs of the block.
    pub fn inputs<'a>(
        &'a self,
        u_out: &'a [Rq],
        p: &'a DctBlockProof,
        c_out: &'a [Challenge],
        c_rem: &'a [Challenge],
    ) -> ZkDctRelationInputs<'a> {
        ZkDctRelationInputs {
            u_out,
            v_out: &p.v_out,
            c_out,
            u_rem: &p.u_rem,
            v_rem: &p.v_rem,
            c_rem,
            sigma_dct: &self.sigma_dct,
            rho_dct: self.rho_dct,
            nu_dct: &self.nu_dct,
            u_alg: &p.u_alg,
            v_w1b: &p.v_w1,
            sigma_d: &self.sigma_d,
            q_val: self.q_val,
            rho_sc1: self.rho_sc1,
            e_final: self.e_final,
        }
    }
}

impl DctBlockSumchecks {
    /// Prover-side claims (the same values the verifier recomputes).
    pub fn claims(&self) -> DctBlockClaims {
        DctBlockClaims {
            sigma_dct: self.sc2.sigma.clone(),
            rho_dct: self.sc2.rho,
            nu_dct: self.nu_claim,
            sigma_d: self.sc1.sigma.clone(),
            q_val: self.sc1.q_t_eval,
            rho_sc1: self.sc1.rho,
            e_final: self.sc1.e_final,
        }
    }
}
