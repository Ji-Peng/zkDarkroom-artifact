//! Star tail merge of upstream folded terminals into the fold schedule of the final hop.
//!
//! Every earlier hop `h < H` ends in a folded-header terminal: its header is public and its masked
//! responses `(z_s, z_rt, z_mu, z_rmu)` travel privately to the final hop. The final hop runs
//! Folds 1..5 on its own relation, then appends to `Y_5`, for every upstream hop:
//!
//! - the balanced base-`2^12` limbs of the four responses (`k` limbs per vector, the smallest
//!   `k` whose top limb fits `i16` under the verified `15 sigma` caps), and
//! - one binary slack ring per limb block,
//!
//! and appends the upstream hop's ring rows (`kappa_term + kappa_mu + 1`, recomposing the limbs
//! with the gadget `(1, 2^12, 2^24)`) to `R_5`. The next level proves one exact norm per segment
//! (`Y_5` and every limb block) with the segmented exact-norm sum-check, after which a split
//! Fold 6, an unsplit Fold 7 and a public Level-8 terminal finish the proof. The public proof
//! carries one masked terminal witness for all hops.
//!
//! The JL no-wrap rule bounds every level's incoming norm: `beta_in <= 4.67e6` (threshold
//! `2e9`) for fold levels, and `beta_in <= 1.44e7` (raised threshold `4e9`) for the Level-8
//! terminal of this tail.

use crate::challenge::CHALLENGE_OP_NORM_MAX;
use crate::field::F;
use crate::fold::{
    FoldChallenge, LevelParams, Schedule, TerminalMode, TerminalParams, ZkFoldedTerminalStatement,
    ZkMaskedTerminalWitness, ZkProverMerge, ZkTerminalBounds, ZkTerminalContext, ZkTerminalLayout,
    ZkTerminalParams, ZkVerifierMerge, ZK_TERM_CHUNKS,
};
use crate::profile::MsisInstance;
use crate::profile_builder::msis_instance_passes;
use crate::rel::{LinearRelation, LinearRow, MatrixDomain, RowTerm};
use crate::ring::D;
use crate::sumcheck_ext::{
    exact_norm_num_vars, NormSegment, NormSegments, Transcript, MAX_SEGMENT_BETA,
};

/// Limb base exponent: limbs are balanced base `2^12`.
pub const LIMB_LOG_BASE: u32 = 12;
/// Limb base `2^12`.
pub const LIMB_BASE: i64 = 1 << LIMB_LOG_BASE;
/// Fold level after which upstream terminals are merged.
pub const STAR_MERGE_AFTER_LEVEL: usize = 5;
/// Largest incoming norm of a level under the JL no-wrap threshold `2e9`.
pub const JL_NOWRAP_MAX_BETA: u64 = 4_670_000;
/// Largest incoming norm of the last tail level under the raised threshold `4e9`.
pub const JL_NOWRAP_MAX_BETA_RAISED: u64 = 14_400_000;
/// Relative no-wrap margin a tail design keeps at every level when one exists: a design at the
/// edge of the limit would fail on any later growth of an upstream terminal.
pub const TAIL_MIN_NOWRAP_MARGIN: f64 = 0.05;

const MERGE_DOMAIN: &[u8] = b"zkdrk-star-s2-merge-v1";

/// Limb plan of one upstream folded terminal, in the vector order `(z_s, z_rt, z_mu, z_rmu)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LimbPlan {
    /// Ring lengths `(m_term, m_bt, mu_hat_len, m_bmu)`.
    pub lens: [usize; 4],
    /// Limb counts `k` per vector.
    pub limbs: [usize; 4],
    /// Euclidean cap of every limb block, vector-major then limb order.
    pub caps: Vec<u64>,
    /// Recomposed Euclidean bounds `B_eff = sum_d 2^(12 d) cap_d` per vector.
    pub b_eff: [u128; 4],
    /// Largest top-limb magnitude per vector under the `15 sigma` caps.
    pub top_inf: [u64; 4],
}

fn ceil_sqrt_u128(x: u128) -> u128 {
    let r = x.isqrt();
    if r * r == x {
        r
    } else {
        r + 1
    }
}

impl LimbPlan {
    /// Limb plan of a terminal with layout `layout` and caps `bounds`.
    pub fn from_terminal(layout: &ZkTerminalLayout, bounds: &ZkTerminalBounds) -> Option<Self> {
        let lens = [layout.m_term, layout.m_bt, layout.mu_hat_len, layout.m_bmu];
        let l2 = [bounds.b_z_s, bounds.b_z_rt, bounds.b_z_mu, bounds.b_z_rmu];
        let inf = [bounds.b_inf_s, bounds.b_inf_rt, bounds.b_inf_mu, bounds.b_inf_rmu];
        let half = (LIMB_BASE / 2) as u128;
        let mut limbs = [0usize; 4];
        let mut caps = Vec::new();
        let mut b_eff = [0u128; 4];
        let mut top_inf = [0u64; 4];
        for v in 0..4 {
            // Smallest k whose top limb fits i16: |top| <= (inf + sum_{d<k-1} 2048 * 4096^d) / 4096^(k-1).
            let mut k = 1usize;
            let top = loop {
                let mut low_sum = 0u128;
                for d in 0..k - 1 {
                    low_sum += half << (LIMB_LOG_BASE as usize * d);
                }
                let t = (inf[v] as u128 + low_sum) >> (LIMB_LOG_BASE as usize * (k - 1));
                if t <= i16::MAX as u128 {
                    break t;
                }
                k += 1;
                if k > 4 {
                    return None;
                }
            };
            limbs[v] = k;
            top_inf[v] = top as u64;
            let low_cap = ceil_sqrt_u128(half * half * (D * lens[v]) as u128);
            let mut eff = 0u128;
            let mut acc = l2[v] as u128;
            for d in 0..k - 1 {
                caps.push(low_cap as u64);
                eff += low_cap << (LIMB_LOG_BASE as usize * d);
                acc += low_cap << (LIMB_LOG_BASE as usize * d);
            }
            let shift = LIMB_LOG_BASE as usize * (k - 1);
            let top_cap = acc.div_ceil(1u128 << shift);
            caps.push(top_cap as u64);
            eff += top_cap << shift;
            b_eff[v] = eff;
        }
        if caps.iter().any(|&c| c == 0 || c >= MAX_SEGMENT_BETA) {
            return None;
        }
        Some(Self { lens, limbs, caps, b_eff, top_inf })
    }

    /// Number of limb blocks (one segment each).
    pub fn num_blocks(&self) -> usize {
        self.limbs.iter().sum()
    }

    /// Ring elements added to the merged witness (limb blocks plus one slack ring per block).
    pub fn rings(&self) -> usize {
        (0..4).map(|v| self.limbs[v] * self.lens[v]).sum::<usize>() + self.num_blocks()
    }

    /// Ring offset (relative to the hop's base) of limb `d` of vector `v`.
    fn block_offset(&self, v: usize, d: usize) -> usize {
        let mut off = 0;
        for u in 0..v {
            off += self.limbs[u] * self.lens[u];
        }
        off + d * self.lens[v]
    }
}

/// Balanced base-`2^12` limbs of `z`: `z = sum_d 2^(12 d) z_d` with `z_d in [-2048, 2047]` for
/// `d < k - 1`. Returns `None` if the top limb does not fit `i16`.
pub fn limb_decompose(z: &[[i64; D]], k: usize) -> Option<Vec<Vec<[i16; D]>>> {
    let mut out = vec![vec![[0i16; D]; z.len()]; k];
    for (i, poly) in z.iter().enumerate() {
        for (c, &v) in poly.iter().enumerate() {
            let mut rest = v;
            for (d, block) in out.iter_mut().enumerate() {
                if d + 1 == k {
                    block[i][c] = i16::try_from(rest).ok()?;
                } else {
                    let low = ((rest % LIMB_BASE) + LIMB_BASE + LIMB_BASE / 2) % LIMB_BASE - LIMB_BASE / 2;
                    block[i][c] = low as i16;
                    rest = (rest - low) / LIMB_BASE;
                }
            }
        }
    }
    Some(out)
}

/// Shape of the merged witness seen by Fold 6 of the final hop.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TailMergeShape {
    /// Ring length and norm bound of `Y_5` (including its slack ring).
    pub n5: usize,
    pub beta5: u64,
    pub plans: Vec<LimbPlan>,
    pub n_merged: usize,
    pub segments: NormSegments,
    pub beta_tot: u64,
}

impl TailMergeShape {
    /// Layout `[Y_5 | for each hop: limb blocks, slack rings]`.
    pub fn new(n5: usize, beta5: u64, plans: &[LimbPlan]) -> Option<Self> {
        if n5 < 2 || beta5 == 0 || beta5 >= MAX_SEGMENT_BETA {
            return None;
        }
        let mut segs = vec![NormSegment { body_off: 0, body_len: n5 - 1, slack_idx: n5 - 1, beta: beta5 }];
        let mut base = n5;
        for p in plans {
            let blocks = p.num_blocks();
            let body_rings = p.rings() - blocks;
            let mut b = 0usize;
            for v in 0..4 {
                for d in 0..p.limbs[v] {
                    segs.push(NormSegment {
                        body_off: base + p.block_offset(v, d),
                        body_len: p.lens[v],
                        slack_idx: base + body_rings + b,
                        beta: p.caps[b],
                    });
                    b += 1;
                }
            }
            base += p.rings();
        }
        let segments = NormSegments { num_ring_elems: base, segs };
        if !segments.is_valid() {
            return None;
        }
        let beta_tot = segments.beta_total();
        Some(Self { n5, beta5, plans: plans.to_vec(), n_merged: base, segments, beta_tot })
    }

    /// Ring offset of upstream hop `j`'s block area in the merged witness.
    fn hop_base(&self, j: usize) -> usize {
        self.n5 + self.plans[..j].iter().map(LimbPlan::rings).sum::<usize>()
    }

    /// The ring rows of upstream statement `j` acting on its limb blocks.
    fn rows_for(&self, j: usize, st: &ZkFoldedTerminalStatement) -> Vec<LinearRow> {
        let p = &self.plans[j];
        let base = self.hop_base(j);
        let scale = |d: usize| F::from_u64(1u64 << (LIMB_LOG_BASE as usize * d));
        let prg_terms = |seed: &[u8; 32], row: usize, v: usize| -> Vec<RowTerm> {
            (0..p.limbs[v])
                .map(|d| RowTerm::PrgMatrixRow256 {
                    seed: *seed,
                    domain: MatrixDomain::Ntt,
                    row_idx: row,
                    offset: base + p.block_offset(v, d),
                    len: p.lens[v],
                    scale: scale(d),
                })
                .collect()
        };
        let mut rows = Vec::with_capacity(st.num_rows());
        let prm = &st.params;
        for (a, rhs) in st.rhs_t().into_iter().enumerate() {
            let mut terms = prg_terms(&prm.seed_a_term_256, a, 0);
            terms.extend(prg_terms(&prm.seed_e_term_256, a, 1));
            rows.push(LinearRow::new(terms, rhs));
        }
        for (a, rhs) in st.rhs_mu().into_iter().enumerate() {
            let mut terms = prg_terms(&prm.seed_d_term_256, a, 2);
            terms.extend(prg_terms(&prm.seed_e_d_term_256, a, 3));
            rows.push(LinearRow::new(terms, rhs));
        }
        let psi = st.cross_row_z_mu();
        let phi_c = st.cross_row_z_s();
        let mut terms = Vec::new();
        for d in 0..p.limbs[2] {
            terms.push(RowTerm::DenseScaled {
                offset: base + p.block_offset(2, d),
                scale: scale(d),
                coeffs: psi.clone(),
            });
        }
        for d in 0..p.limbs[0] {
            terms.push(RowTerm::DenseScaled {
                offset: base + p.block_offset(0, d),
                scale: scale(d),
                coeffs: phi_c.clone(),
            });
        }
        rows.push(LinearRow::new(terms, st.rhs_v()));
        rows
    }

    /// Extend `R_5` with the upstream rows, after binding the statements to the transcript.
    fn merged_relation(
        &self,
        rel5: &LinearRelation,
        statements: &[ZkFoldedTerminalStatement],
        tr: &mut Transcript,
    ) -> Option<LinearRelation> {
        if statements.len() != self.plans.len()
            || rel5.num_vars != self.n5
            || rel5.beta_l2 != self.beta5
        {
            return None;
        }
        absorb_merge_statements(tr, statements);
        let mut rows = rel5.rows.clone();
        for (j, st) in statements.iter().enumerate() {
            if LimbPlan::from_terminal(&st.layout, &st.bounds).as_ref() != Some(&self.plans[j]) {
                return None;
            }
            rows.extend(self.rows_for(j, st));
        }
        Some(LinearRelation {
            num_vars: self.n_merged,
            beta_l2: self.beta_tot,
            rows,
            ct_rows: rel5.ct_rows.clone(),
        })
    }

    /// Merged witness `[Y_5 | limbs, slacks per hop]` with every slack filled.
    fn merged_witness(&self, y5: &[[i16; D]], witnesses: &[ZkMaskedTerminalWitness]) -> Option<Vec<[i16; D]>> {
        if y5.len() != self.n5 || witnesses.len() != self.plans.len() {
            return None;
        }
        let mut y = Vec::with_capacity(self.n_merged);
        y.extend_from_slice(y5);
        for (p, w) in self.plans.iter().zip(witnesses) {
            let vecs = [&w.z_s, &w.z_rt, &w.z_mu, &w.z_rmu];
            for v in 0..4 {
                if vecs[v].len() != p.lens[v] {
                    return None;
                }
                for block in limb_decompose(vecs[v], p.limbs[v])? {
                    y.extend_from_slice(&block);
                }
            }
            y.extend(std::iter::repeat_n([0i16; D], p.num_blocks()));
        }
        self.segments.fill_slacks_i16(&mut y)?;
        Some(y)
    }
}

fn absorb_merge_statements(tr: &mut Transcript, statements: &[ZkFoldedTerminalStatement]) {
    tr.absorb_bytes(b"zk-star-merge", MERGE_DOMAIN);
    tr.absorb_u64(b"num_upstream", statements.len() as u64);
    for st in statements {
        let mut buf = Vec::new();
        for r in st.rhs_t().iter().chain(st.rhs_mu().iter()).chain(std::iter::once(&st.rhs_v())) {
            for c in &r.0 {
                buf.extend_from_slice(&c.0.to_le_bytes());
            }
        }
        for c in st.c.iter().chain(std::iter::once(&st.d_term)) {
            buf.extend_from_slice(&c.to_transcript_bytes());
        }
        tr.absorb_bytes(b"upstream_rows", &buf);
    }
}

/// Prover input of the tail merge: the statements recovered by natively verifying the upstream
/// hops and their private masked responses.
pub struct TailMergeProver<'a> {
    pub shape: &'a TailMergeShape,
    pub statements: &'a [ZkFoldedTerminalStatement],
    pub witnesses: &'a [ZkMaskedTerminalWitness],
}

impl TailMergeProver<'_> {
    /// Check every hand-off witness against its statement (the native upstream check).
    pub fn check_handoffs(&self, threads: usize) -> bool {
        self.statements.len() == self.witnesses.len()
            && self.statements.iter().zip(self.witnesses).all(|(s, w)| s.check_witness(w, threads))
    }

    /// Run `f` with the fold-driver merge hook of this tail.
    pub fn with_hook<T>(&self, f: impl FnOnce(&ZkProverMerge<'_>) -> T) -> T {
        let apply = |rel5: &LinearRelation, y5: &[[i16; D]], tr: &mut Transcript| {
            let rel = self.shape.merged_relation(rel5, self.statements, tr)?;
            let y = self.shape.merged_witness(y5, self.witnesses)?;
            Some((rel, y, self.shape.segments.clone()))
        };
        f(&ZkProverMerge { after_level: STAR_MERGE_AFTER_LEVEL, apply: &apply })
    }
}

/// Verifier input of the tail merge: the statements recovered from the upstream headers.
pub struct TailMergeVerifier<'a> {
    pub shape: &'a TailMergeShape,
    pub statements: &'a [ZkFoldedTerminalStatement],
}

impl TailMergeVerifier<'_> {
    /// Run `f` with the fold-driver merge hook of this tail.
    pub fn with_hook<T>(&self, f: impl FnOnce(&ZkVerifierMerge<'_>) -> T) -> T {
        let apply = |rel5: &LinearRelation, tr: &mut Transcript| {
            let rel = self.shape.merged_relation(rel5, self.statements, tr)?;
            Some((rel, self.shape.segments.clone()))
        };
        f(&ZkVerifierMerge { after_level: STAR_MERGE_AFTER_LEVEL, apply: &apply })
    }
}

/// Free choices of the Star-S2 tail: Fold 6 (split base 512), Fold 7 (unsplit) and the Level-8
/// terminal ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StarTailDesign {
    pub r6: usize,
    pub ranks6: (usize, usize, usize),
    pub r7: usize,
    pub ranks7: (usize, usize, usize),
    pub kappa_term: usize,
    pub kappa_mu: usize,
}

impl Default for StarTailDesign {
    fn default() -> Self {
        Self { r6: 6, ranks6: (15, 5, 5), r7: 4, ranks7: (13, 8, 8), kappa_term: 28, kappa_mu: 17 }
    }
}

/// Registered Star-S2 tail of a final hop: the full schedule (Folds 1..7 and the Level-8 public
/// terminal) and the merge shape.
#[derive(Clone, Debug)]
pub struct StarTailProfile {
    pub schedule: Schedule,
    pub shape: TailMergeShape,
    pub design: StarTailDesign,
    pub n_0: usize,
    pub beta_0: u64,
    pub ell_norm_0: usize,
}

/// One row of the JL no-wrap check: level (`8` = terminal), incoming norm and its limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoWrapCheck {
    pub level: usize,
    pub beta_in: u64,
    pub limit: u64,
}

impl NoWrapCheck {
    pub fn ok(&self) -> bool {
        self.beta_in <= self.limit
    }
}

/// Terminal layout and caps of a standard ZK schedule run from `(n_0, beta_0)`.
pub fn terminal_shape(schedule: &Schedule, n_0: usize, beta_0: u64) -> Option<(usize, u64, ZkTerminalLayout, ZkTerminalBounds)> {
    let zt = schedule.zk_terminal.as_ref()?;
    let n_fin = schedule.checked_final_witness_len(n_0)?;
    let beta_fin = schedule.final_beta(beta_0);
    Some((n_fin, beta_fin, zt.checked_layout(n_fin)?, zt.checked_bounds(n_fin, beta_fin)?))
}

/// JL no-wrap checks of the fold levels of a standard ZK schedule entered with norm `beta_0`
/// (threshold `2e9`).
pub fn fold_nowrap_checks(schedule: &Schedule, beta_0: u64) -> Vec<NoWrapCheck> {
    let mut out = Vec::new();
    let mut beta = beta_0;
    for (i, lvl) in schedule.levels.iter().enumerate() {
        out.push(NoWrapCheck { level: i + 1, beta_in: beta, limit: JL_NOWRAP_MAX_BETA });
        beta = lvl.beta_out;
    }
    out
}

/// JL no-wrap check of a folded upstream terminal (threshold `2e9`, augmented witness norm).
pub fn terminal_nowrap_check(st: &ZkFoldedTerminalStatement, level: usize) -> NoWrapCheck {
    NoWrapCheck { level, beta_in: st.bounds.beta_6_tot, limit: JL_NOWRAP_MAX_BETA }
}

fn zk_level(seed: &[u8; 32], level: u8, r: usize, ranks: (usize, usize, usize), split: Option<i64>) -> LevelParams {
    let (log_base, digits, blind, has_next, out_i32) = match split {
        Some(_) => (11, 6, 8, true, false),
        None => (13, 5, 13, false, true),
    };
    LevelParams::zk_level(
        seed, level, r, ranks.0, ranks.1, ranks.2, log_base, digits, split, blind, false, has_next, out_i32, 1,
    )
}

impl StarTailProfile {
    /// Build the tail of a final hop whose own standard ZK schedule is `base` (root witness
    /// `(n_0, beta_0, ell_norm_0)`), merging upstream terminals with limb plans `plans`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        base: &Schedule,
        n_0: usize,
        beta_0: u64,
        ell_norm_0: usize,
        plans: &[LimbPlan],
        design: StarTailDesign,
        pp_seed: &[u8; 32],
        total_hops: u32,
    ) -> Option<Self> {
        if !base.zk || base.levels.len() < STAR_MERGE_AFTER_LEVEL {
            return None;
        }
        let op = CHALLENGE_OP_NORM_MAX;
        let mut levels: Vec<LevelParams> = base.levels[..STAR_MERGE_AFTER_LEVEL].to_vec();
        let mut ell = None;
        let mut shape = None;
        for _ in 0..4 {
            levels[STAR_MERGE_AFTER_LEVEL - 1].zk_config.as_mut()?.next_norm_num_vars = ell;
            let (mut n, mut beta) = (n_0, beta_0);
            for lvl in levels.iter_mut() {
                let next_n = lvl.zk_layout(n)?.num_vars;
                lvl.beta_out = lvl.deterministic_beta_out_zk(n, beta, op);
                n = next_n;
                beta = lvl.beta_out;
            }
            let sh = TailMergeShape::new(n, beta, plans)?;
            let need = exact_norm_num_vars(sh.n_merged);
            let done = ell == Some(need);
            ell = Some(need);
            shape = Some(sh);
            if done {
                break;
            }
        }
        let shape = shape?;
        if ell != Some(exact_norm_num_vars(shape.n_merged)) {
            return None;
        }
        let mut l6 = zk_level(pp_seed, 6, design.r6, design.ranks6, Some(512));
        l6.beta_out = l6.deterministic_beta_out_zk(shape.n_merged, shape.beta_tot, op);
        let n6 = l6.zk_layout(shape.n_merged)?.num_vars;
        let mut l7 = zk_level(pp_seed, 7, design.r7, design.ranks7, None);
        l7.beta_out = l7.deterministic_beta_out_zk(n6, l6.beta_out, op);
        levels.push(l6);
        levels.push(l7);
        let mut zt = ZkTerminalParams::default_r3(pp_seed, 8, design.kappa_term, design.kappa_mu);
        zt.blind_bits_mu = 10;
        zt.ctx = Some(ZkTerminalContext::public(total_hops, total_hops));
        let schedule = Schedule {
            zk: true,
            levels,
            terminal: TerminalParams {
                r_term: ZK_TERM_CHUNKS,
                kappa_term: design.kappa_term,
                seed_a: 0,
                beta_term_2: 1,
                beta_term_inf: 1,
            },
            terminal_mode: TerminalMode::ZkAmortized,
            zk_terminal: Some(zt),
        };
        schedule.is_valid_zk().then_some(Self { schedule, shape, design, n_0, beta_0, ell_norm_0 })
    }

    /// `(n_in, beta_in)` of every fold level (`1..=7`) and of the terminal (index 7).
    fn walk(&self) -> Option<Vec<(usize, u64)>> {
        let mut out = Vec::new();
        let (mut n, mut beta) = (self.n_0, self.beta_0);
        for (i, lvl) in self.schedule.levels.iter().enumerate() {
            if i == STAR_MERGE_AFTER_LEVEL {
                n = self.shape.n_merged;
                beta = self.shape.beta_tot;
            }
            out.push((n, beta));
            n = lvl.zk_layout(n)?.num_vars;
            beta = lvl.beta_out;
        }
        out.push((n, beta));
        Some(out)
    }

    /// Terminal layout and caps of the Level-8 terminal.
    pub fn terminal_shape(&self) -> Option<(ZkTerminalLayout, ZkTerminalBounds)> {
        let &(n, beta) = self.walk()?.last()?;
        let zt = self.schedule.zk_terminal.as_ref()?;
        Some((zt.checked_layout(n)?, zt.checked_bounds(n, beta)?))
    }

    /// JL no-wrap checks of Folds 1..7 (threshold `2e9`) and of the Level-8 terminal (raised
    /// threshold `4e9`, on the augmented terminal witness norm).
    pub fn nowrap_checks(&self) -> Option<Vec<NoWrapCheck>> {
        let w = self.walk()?;
        let mut out: Vec<NoWrapCheck> = w[..w.len() - 1]
            .iter()
            .enumerate()
            .map(|(i, &(_, b))| NoWrapCheck { level: i + 1, beta_in: b, limit: JL_NOWRAP_MAX_BETA })
            .collect();
        let (_, tb) = self.terminal_shape()?;
        out.push(NoWrapCheck { level: w.len(), beta_in: tb.beta_6_tot, limit: JL_NOWRAP_MAX_BETA_RAISED });
        Some(out)
    }

    /// Serialized bytes of Folds 1..7 and of the Level-8 terminal proof.
    pub fn expected_bytes(&self) -> Option<(usize, usize)> {
        let w = self.walk()?;
        let mut folds = 0usize;
        let mut ell = self.ell_norm_0;
        for (i, lvl) in self.schedule.levels.iter().enumerate() {
            let (n, beta) = w[i];
            folds += crate::fold::ZkLevelProof::checked_expected_bytes(lvl, beta, ell)?;
            let lay = lvl.zk_layout(n)?;
            if let Some(next) = lay.next_norm_num_vars {
                ell = next;
            }
        }
        let &(n, beta) = w.last()?;
        let term = self.schedule.zk_terminal.as_ref()?.checked_expected_proof_bytes(n, beta)?;
        Some((folds, term))
    }

    /// Module-SIS instances of the tail (Folds 6, 7 and the Level-8 terminal) and of every
    /// upstream terminal under the segmented limb bounds.
    pub fn msis_instances(&self, upstream_ranks: &[(usize, usize)]) -> Option<Vec<MsisInstance>> {
        let op = CHALLENGE_OP_NORM_MAX as f64;
        let w = self.walk()?;
        let mut out = Vec::new();
        for (i, lvl) in self.schedule.levels.iter().enumerate().skip(STAR_MERGE_AFTER_LEVEL) {
            let l = i + 1;
            let (n, beta_prev) = w[i];
            let fl = lvl.zk_layout(n)?;
            let b_out = lvl.beta_out as f64;
            let z_ext = match lvl.split_base {
                Some(bz) => (1.0 + (bz as f64).powi(2)).sqrt() * b_out,
                None => b_out,
            };
            out.push(MsisInstance {
                name: format!("tail_fold{l}_A"),
                rank: lvl.kappa_a,
                width: fl.m,
                l2_radius: (8.0 * op * z_ext).max(2.0 * z_ext + 4.0 * op * beta_prev as f64).ceil(),
            });
            let outer = (2.0 * b_out).ceil();
            out.push(MsisInstance {
                name: format!("tail_fold{l}_B|B_blind"),
                rank: lvl.kappa_b,
                width: fl.u1_msg_len + fl.r_b_len,
                l2_radius: outer,
            });
            out.push(MsisInstance {
                name: format!("tail_fold{l}_D|D_blind"),
                rank: lvl.kappa_d,
                width: fl.h_hat_len + fl.r_d_len,
                l2_radius: outer,
            });
        }
        let zt = self.schedule.zk_terminal.as_ref()?;
        let (tl, tb) = self.terminal_shape()?;
        out.push(MsisInstance {
            name: "tail_term_A|E".into(),
            rank: zt.kappa_term,
            width: tl.m_term + tl.m_bt,
            l2_radius: (8.0 * op * (tb.b_z_s as f64).hypot(tb.b_z_rt as f64)).ceil(),
        });
        out.push(MsisInstance {
            name: "tail_term_D|ED".into(),
            rank: zt.kappa_mu,
            width: tl.mu_hat_len + tl.m_bmu,
            l2_radius: (8.0 * op * (tb.b_z_mu as f64).hypot(tb.b_z_rmu as f64)).ceil(),
        });
        if upstream_ranks.len() != self.shape.plans.len() {
            return None;
        }
        for (h, (p, &(kt, km))) in self.shape.plans.iter().zip(upstream_ranks).enumerate() {
            out.push(MsisInstance {
                name: format!("up{}_term_A|E_seg", h + 1),
                rank: kt,
                width: p.lens[0] + p.lens[1],
                l2_radius: (8.0 * op * (p.b_eff[0] as f64).hypot(p.b_eff[1] as f64)).ceil(),
            });
            out.push(MsisInstance {
                name: format!("up{}_term_D|ED_seg", h + 1),
                rank: km,
                width: p.lens[2] + p.lens[3],
                l2_radius: (8.0 * op * (p.b_eff[2] as f64).hypot(p.b_eff[3] as f64)).ceil(),
            });
        }
        Some(out)
    }

    /// Branching product `B_tail = 2^3 (1 + 2 r_6)(1 + 2 r_7)(1 + 2 r_term) 2` of the tail's
    /// extraction stages (three checkpoints).
    pub fn b_tail(&self) -> u64 {
        let r_term = ZK_TERM_CHUNKS as u64;
        8 * (1 + 2 * self.design.r6 as u64) * (1 + 2 * self.design.r7 as u64) * (1 + 2 * r_term) * 2
    }

    /// Derive the tail: for every arity pair `(r_6, r_7)` with `r_6 <= 6` (the bound that keeps
    /// the split Fold-6 digits in `i16`), raise the ranks behind failing Module-SIS instances
    /// until all pass and keep the smallest tail that satisfies the JL no-wrap rule with at least
    /// [`TAIL_MIN_NOWRAP_MARGIN`] relative margin at every level (the smallest tail that
    /// satisfies the rule at all if none has that margin).
    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        base: &Schedule,
        n_0: usize,
        beta_0: u64,
        ell_norm_0: usize,
        plans: &[LimbPlan],
        upstream_ranks: &[(usize, usize)],
        pp_seed: &[u8; 32],
        total_hops: u32,
    ) -> Result<Self, String> {
        // (meets the margin, bytes) ordered lexicographically: margin first, then size.
        let mut best: Option<((bool, std::cmp::Reverse<usize>), Self)> = None;
        let mut last_err = String::from("no tail design");
        // The spec point (6, 4) comes first, so ties keep it (larger no-wrap margin at Level 8).
        for r6 in [6usize, 5] {
            for r7 in [4usize, 3, 5, 6] {
                let start = StarTailDesign { r6, r7, ..StarTailDesign::default() };
                match Self::derive_from(base, n_0, beta_0, ell_norm_0, plans, upstream_ranks, pp_seed, total_hops, start) {
                    Ok(p) => {
                        let bytes = p.expected_bytes().map_or(usize::MAX, |(f, t)| f + t);
                        let margin = p.nowrap_checks().is_some_and(|cs| {
                            cs.iter().all(|c| c.beta_in as f64 <= (1.0 - TAIL_MIN_NOWRAP_MARGIN) * c.limit as f64)
                        });
                        let key = (margin, std::cmp::Reverse(bytes));
                        if best.as_ref().is_none_or(|(b, _)| key > *b) {
                            best = Some((key, p));
                        }
                    }
                    Err(e) => last_err = e,
                }
            }
        }
        best.map(|(_, p)| p).ok_or(last_err)
    }

    /// Rank search of [`Self::derive`] from the starting design `start`.
    #[allow(clippy::too_many_arguments)]
    pub fn derive_from(
        base: &Schedule,
        n_0: usize,
        beta_0: u64,
        ell_norm_0: usize,
        plans: &[LimbPlan],
        upstream_ranks: &[(usize, usize)],
        pp_seed: &[u8; 32],
        total_hops: u32,
        start: StarTailDesign,
    ) -> Result<Self, String> {
        let mut design = start;
        for _ in 0..256 {
            let prof = Self::build(base, n_0, beta_0, ell_norm_0, plans, design, pp_seed, total_hops)
                .ok_or("tail schedule does not assemble")?;
            let fails: Vec<MsisInstance> = prof
                .msis_instances(upstream_ranks)
                .ok_or("tail instances undefined")?
                .into_iter()
                .filter(|i| !msis_instance_passes(i))
                .collect();
            if fails.is_empty() {
                let bad: Vec<String> = prof
                    .nowrap_checks()
                    .ok_or("tail walk undefined")?
                    .into_iter()
                    .filter(|c| !c.ok())
                    .map(|c| format!("level {} beta_in {} > {}", c.level, c.beta_in, c.limit))
                    .collect();
                if !bad.is_empty() {
                    return Err(format!("JL no-wrap rule fails: {}", bad.join(", ")));
                }
                return Ok(prof);
            }
            for f in fails {
                let name = f.name.as_str();
                let slot = if name.starts_with("tail_fold6_A") {
                    &mut design.ranks6.0
                } else if name.starts_with("tail_fold6_B") {
                    &mut design.ranks6.1
                } else if name.starts_with("tail_fold6_D") {
                    &mut design.ranks6.2
                } else if name.starts_with("tail_fold7_A") {
                    &mut design.ranks7.0
                } else if name.starts_with("tail_fold7_B") {
                    &mut design.ranks7.1
                } else if name.starts_with("tail_fold7_D") {
                    &mut design.ranks7.2
                } else if name.starts_with("tail_term_A") {
                    &mut design.kappa_term
                } else if name.starts_with("tail_term_D") {
                    &mut design.kappa_mu
                } else {
                    return Err(format!("{name} fails the Module-SIS gate (upstream rank)"));
                };
                *slot += 1;
                if *slot > 64 {
                    return Err(format!("{name}: rank cap reached"));
                }
            }
        }
        Err("rank search did not converge".into())
    }
}

/// Zero a masked witness in place (hand-off disposal after publishing).
pub fn zeroize_witness(w: &mut ZkMaskedTerminalWitness) {
    for v in [&mut w.z_s, &mut w.z_rt, &mut w.z_mu, &mut w.z_rmu] {
        for p in v.iter_mut() {
            *p = [0i64; D];
        }
        v.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limb_decompose_round_trips_and_respects_ranges() {
        let vals = [0i64, 1, -1, 2047, -2048, 2048, -2049, 123_456_789, -98_765_432_109, 35_000_000_000];
        let z: Vec<[i64; D]> = vals.iter().map(|&v| [v; D]).collect();
        let k = 3;
        let limbs = limb_decompose(&z, k).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            let mut acc = 0i64;
            for (d, block) in limbs.iter().enumerate() {
                let c = block[i][0] as i64;
                if d + 1 < k {
                    assert!((-2048..=2047).contains(&c));
                }
                acc += c << (12 * d);
            }
            assert_eq!(acc, v);
        }
        assert!(limb_decompose(&[[1i64 << 40; D]], 2).is_none());
    }

}
