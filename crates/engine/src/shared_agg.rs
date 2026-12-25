//! Rank-one aggregation challenges for relations whose commitment rows read prefixes of shared
//! public matrices.
//!
//! A fold level aggregates the rows `M_r Y = b_r` of its incoming relation with ring challenges
//! `alpha_r`. When several committed objects read prefixes of the same public matrix `S`
//! (see [`crate::rel::set_shared_matrices`]), the challenge of row `a` of object `o` can be
//! taken as `alpha_{o,a} = gamma_o * beta_a`, with one uniform `gamma_o` per object and one
//! uniform `beta_a` per matrix row index. The verifier then computes the weighted row sums
//! `V_k = sum_{a < k} beta_a S[a]` once per matrix and prefix rank `k` and scales them by
//! `gamma_o` per object, instead of multiplying every entry of every object by its own challenge.
//!
//! Soundness: the plan below maps the rows it covers injectively to pairs `(object, row index)`,
//! all other rows keep independent uniform challenges. If some row residual `E_r` is nonzero in
//! a slot of the incomplete NTT (a field `F_{q^4}`), then either it is an independent row
//! (the aggregate vanishes in that slot with probability `q^-4`), or for its row index `a` the
//! sum `sum_o gamma_o E_{o,a}` vanishes in that slot with probability at most `q^-4` over
//! `gamma_o`, and otherwise the aggregate vanishes with probability at most `q^-4` over `beta_a`.
//! The aggregation error is therefore at most `2 q^-4` instead of `q^-4`.

use crate::field::F;
use crate::mac16::{RqNtt, RqNttAcc};
use crate::prg::Aes128Key;
use crate::rel::{LinearRelation, MatrixDomain, PrgMatrixCache, RowTerm};
use crate::ring::Rq;
use std::collections::HashMap;

/// Public matrix referenced by a PRG row term.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrgKey {
    Seed64(u64, MatrixDomain),
    Seed256([u8; 32], MatrixDomain),
}

impl PrgKey {
    fn aes_key(&self, cache: Option<&PrgMatrixCache>) -> Aes128Key {
        match *self {
            PrgKey::Seed64(s, d) => cache.and_then(|c| c.get_key(s, d)).unwrap_or_else(|| d.key_from_seed(s)),
            PrgKey::Seed256(s, d) => {
                cache.and_then(|c| c.get_key_256(&s, d)).unwrap_or_else(|| d.key_from_seed_256(&s))
            }
        }
    }

    fn domain(&self) -> MatrixDomain {
        match *self {
            PrgKey::Seed64(_, d) | PrgKey::Seed256(_, d) => d,
        }
    }
}

/// Shape of a PRG row term without its row index: matrix, witness offsets, length and scale
/// (`off1 = usize::MAX` for an unsplit term; `scale` is `scale1` of a split term).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TermShape {
    pub key: PrgKey,
    pub off0: usize,
    pub off1: usize,
    pub len: usize,
    pub scale: u64,
}

/// `(shape, row index)` of a PRG row term, or `None` for any other term.
pub fn prg_term_parts(term: &RowTerm) -> Option<(TermShape, usize)> {
    let (key, row_idx, off0, off1, len, scale) = match term {
        RowTerm::PrgMatrixRow { seed, domain, row_idx, offset, len, scale } => {
            (PrgKey::Seed64(*seed, *domain), *row_idx, *offset, usize::MAX, *len, *scale)
        }
        RowTerm::PrgMatrixRowSplit { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
            (PrgKey::Seed64(*seed, *domain), *row_idx, *offset0, *offset1, *len, *scale1)
        }
        RowTerm::PrgMatrixRow256 { seed, domain, row_idx, offset, len, scale } => {
            (PrgKey::Seed256(*seed, *domain), *row_idx, *offset, usize::MAX, *len, *scale)
        }
        RowTerm::PrgMatrixRowSplit256 { seed, domain, row_idx, offset0, offset1, len, scale1 } => {
            (PrgKey::Seed256(*seed, *domain), *row_idx, *offset0, *offset1, *len, *scale1)
        }
        _ => return None,
    };
    Some((TermShape { key, off0, off1, len, scale: scale.0 }, row_idx))
}

/// Assignment of the rows of a relation to rank-one challenge slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankOnePlan {
    /// Per row: `Some((group, row index))` for a rank-one row, `None` for an independent row.
    pub slots: Vec<Option<(u32, u32)>>,
    /// Shapes of the PRG terms of each group (identical for all rows of the group).
    pub group_shapes: Vec<Vec<TermShape>>,
    /// Number of row-index challenges (`1 + ` the largest row index of a rank-one row).
    pub n_classes: usize,
    /// Number of rows with an independent challenge.
    pub n_indep: usize,
    /// Rows that read the same row of one public matrix in two terms (the matrix would then
    /// act on two witness blocks with identical columns, which voids binding; such a relation
    /// is refused).
    pub repeated: usize,
}

impl RankOnePlan {
    /// Plan for `rel`: a row whose PRG terms all have the same row index `a` joins the group of
    /// rows with the same list of term shapes, at slot `a`; a row without PRG terms, with
    /// mixed row indices, or whose slot is taken already gets an independent challenge.
    pub fn for_relation(rel: &LinearRelation) -> Self {
        let mut groups: HashMap<Vec<TermShape>, u32> = HashMap::new();
        let mut group_shapes: Vec<Vec<TermShape>> = Vec::new();
        let mut taken: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        let mut slots = Vec::with_capacity(rel.rows.len());
        let mut n_classes = 0usize;
        let mut n_indep = 0usize;
        let mut repeated = 0usize;
        for row in &rel.rows {
            let mut shapes: Vec<TermShape> = Vec::new();
            let mut idx: Option<usize> = None;
            let mut mixed = false;
            let mut rows_read: Vec<(PrgKey, usize)> = Vec::new();
            for term in &row.terms {
                if let Some((sh, a)) = prg_term_parts(term) {
                    if rows_read.contains(&(sh.key, a)) {
                        repeated += 1;
                    }
                    rows_read.push((sh.key, a));
                    shapes.push(sh);
                    match idx {
                        None => idx = Some(a),
                        Some(b) if b != a => mixed = true,
                        _ => {}
                    }
                }
            }
            let slot = match idx {
                Some(a) if !mixed && a < u32::MAX as usize => {
                    let next = group_shapes.len() as u32;
                    let g = *groups.entry(shapes.clone()).or_insert_with(|| {
                        group_shapes.push(shapes);
                        next
                    });
                    taken.insert((g, a as u32)).then_some((g, a as u32))
                }
                _ => None,
            };
            match slot {
                Some((_, a)) => n_classes = n_classes.max(a as usize + 1),
                None => n_indep += 1,
            }
            slots.push(slot);
        }
        Self { slots, group_shapes, n_classes, n_indep, repeated }
    }

    /// Number of object challenges.
    pub fn n_groups(&self) -> usize {
        self.group_shapes.len()
    }

    /// Materialise `alpha` (rows, then `extra` trailing independent challenges) from the object
    /// challenges `gamma`, the row-index challenges `beta` and the independent challenges `indep`
    /// (`n_indep + extra` of them, in row order, trailing ones last).
    pub fn materialize(&self, gamma: &[Rq], beta: &[Rq], indep: &[Rq]) -> Vec<Rq> {
        assert!(gamma.len() == self.n_groups() && beta.len() == self.n_classes && indep.len() >= self.n_indep);
        let mut out = Vec::with_capacity(self.slots.len() + indep.len() - self.n_indep);
        let mut it = indep.iter();
        for slot in &self.slots {
            out.push(match slot {
                Some((g, a)) => gamma[*g as usize].mul(&beta[*a as usize]),
                None => *it.next().expect("independent challenge"),
            });
        }
        out.extend(it.copied());
        out
    }
}

/// Factors of rank-one aggregation challenges (see [`RankOnePlan::materialize`]).
#[derive(Clone)]
pub struct RankOneFactors {
    pub plan: RankOnePlan,
    pub gamma: Vec<Rq>,
    pub beta: Vec<Rq>,
}

/// One extra aggregation term in evaluation form: `phi[offset + j] += a_ntt * coeffs[j]`.
#[derive(Clone, Copy)]
pub struct ExtraNttTerm<'a> {
    pub offset: usize,
    pub coeffs: &'a [RqNtt],
    pub a_ntt: RqNtt,
}

/// Verifier precomputation of the rank-one rows: the relation without the PRG terms of the
/// covered groups, the weighted row sums `V_k` of the shared matrices, and the terms that add
/// `gamma_o V_k` at the object offsets.
pub struct SharedRowSums {
    pub residual: LinearRelation,
    sums: Vec<Vec<RqNtt>>,
    terms: Vec<(usize, usize, usize, RqNtt)>,
    /// Matrix entries expanded for the weighted row sums.
    pub entries: u64,
}

impl SharedRowSums {
    /// Build the precomputation for `rel` (aggregated with the materialised challenges of
    /// `factors`). A group is covered when its rows hold the row indices `0..k` exactly. With a
    /// column `window` `[w0, w1)` the row sums are computed only where a term reaches it.
    pub fn build(
        rel: &LinearRelation,
        factors: &RankOneFactors,
        window: Option<(usize, usize)>,
        cache: Option<&PrgMatrixCache>,
        threads: usize,
    ) -> Self {
        let plan = &factors.plan;
        let n_groups = plan.n_groups();
        let mut rows_of: Vec<Vec<u32>> = vec![Vec::new(); n_groups];
        for (g, a) in plan.slots.iter().flatten() {
            rows_of[*g as usize].push(*a);
        }
        let covered: Vec<Option<usize>> = rows_of
            .iter_mut()
            .map(|v| {
                v.sort_unstable();
                (!v.is_empty() && v.iter().enumerate().all(|(i, &a)| a as usize == i)).then_some(v.len())
            })
            .collect();

        // Needed prefixes per matrix: rank k -> longest length; with a window, the columns a
        // term maps into it.
        let mut needs: HashMap<PrgKey, Vec<(usize, usize)>> = HashMap::new();
        let mut masks: HashMap<PrgKey, Vec<bool>> = HashMap::new();
        for (g, shapes) in plan.group_shapes.iter().enumerate() {
            let Some(k) = covered[g] else { continue };
            for sh in shapes {
                let v = needs.entry(sh.key).or_default();
                match v.iter_mut().find(|(kk, _)| *kk == k) {
                    Some(e) => e.1 = e.1.max(sh.len),
                    None => v.push((k, sh.len)),
                }
                if let Some((w0, w1)) = window {
                    let m = masks.entry(sh.key).or_default();
                    for off in [sh.off0, sh.off1].into_iter().filter(|&o| o != usize::MAX) {
                        let (j0, j1) = (w0.saturating_sub(off).min(sh.len), w1.saturating_sub(off).min(sh.len));
                        if m.len() < j1 {
                            m.resize(j1, false);
                        }
                        m[j0..j1.max(j0)].iter_mut().for_each(|x| *x = true);
                    }
                }
            }
        }
        let legacy = crate::rel::use_legacy_l0_flow();
        let beta_ntt: Vec<RqNtt> = if legacy {
            factors.beta.iter().map(RqNtt::forward).collect()
        } else {
            factors.beta.iter().map(crate::rel::l0_kernels::rq_forward).collect()
        };
        let mut keys: Vec<PrgKey> = needs.keys().copied().collect();
        keys.sort_by_key(|k| format!("{k:?}"));
        let mut sums: Vec<Vec<RqNtt>> = Vec::new();
        let mut index: HashMap<(PrgKey, usize), usize> = HashMap::new();
        let mut entries = 0u64;
        for key in keys {
            let mut nd = needs.remove(&key).expect("key");
            nd.sort_unstable();
            let aes = key.aes_key(cache);
            let cached = cache.and_then(|c| match key {
                PrgKey::Seed64(s, d) => c.get_col_major(s, d).map(|m| (m.rows, m.cached_cols, &m.data[..])),
                PrgKey::Seed256(s, d) => c.get_col_major_256(&s, d).map(|m| (m.rows, m.cached_cols, &m.data[..])),
            });
            let max_len = nd.iter().map(|x| x.1).max().unwrap_or(0);
            let mask = window.map(|_| masks.remove(&key).unwrap_or_default());
            let wanted = |j: usize| mask.as_ref().is_none_or(|m| m.get(j).copied().unwrap_or(false));
            for j in (0..max_len).filter(|&j| wanted(j)) {
                entries += nd.iter().filter(|x| x.1 > j).map(|x| x.0).max().unwrap_or(0) as u64;
            }
            let out = weighted_prefix_sums(&aes, key.domain(), cached, &beta_ntt, &nd, mask.as_deref(), threads);
            for ((k, _), v) in nd.iter().zip(out) {
                index.insert((key, *k), sums.len());
                sums.push(v);
            }
        }

        let gamma_ntt: Vec<RqNtt> = if legacy {
            factors.gamma.iter().map(RqNtt::forward).collect()
        } else {
            factors.gamma.iter().map(crate::rel::l0_kernels::rq_forward).collect()
        };
        let mut terms = Vec::new();
        for (g, shapes) in plan.group_shapes.iter().enumerate() {
            let Some(k) = covered[g] else { continue };
            for sh in shapes {
                let vi = index[&(sh.key, k)];
                let s = F(sh.scale);
                let scaled = if legacy {
                    gamma_ntt[g].scale(s)
                } else {
                    crate::rel::l0_kernels::rq_ntt_scale(&gamma_ntt[g], s)
                };
                if sh.off1 == usize::MAX {
                    terms.push((sh.off0, vi, sh.len, scaled));
                } else {
                    terms.push((sh.off0, vi, sh.len, gamma_ntt[g]));
                    terms.push((sh.off1, vi, sh.len, scaled));
                }
            }
        }

        let mut residual = rel.clone();
        for (row, slot) in residual.rows.iter_mut().zip(&plan.slots) {
            if let Some((g, _)) = slot {
                if covered[*g as usize].is_some() {
                    row.terms.retain(|t| prg_term_parts(t).is_none());
                }
            }
        }
        Self { residual, sums, terms, entries }
    }

    /// The extra terms in evaluation form.
    pub fn extra_terms(&self) -> Vec<ExtraNttTerm<'_>> {
        self.terms
            .iter()
            .filter(|t| t.2 > 0)
            .map(|&(offset, vi, len, a_ntt)| ExtraNttTerm { offset, coeffs: &self.sums[vi][..len], a_ntt })
            .collect()
    }
}

/// `V_k[j] = sum_{a < k} beta_a S[a][j]` for every `(k, len)` of `needs` (sorted by `k`) and
/// `j < len`, in evaluation form.
fn weighted_prefix_sums(
    key: &Aes128Key,
    domain: MatrixDomain,
    cached: Option<(usize, usize, &[RqNtt])>,
    beta_ntt: &[RqNtt],
    needs: &[(usize, usize)],
    mask: Option<&[bool]>,
    threads: usize,
) -> Vec<Vec<RqNtt>> {
    let legacy = crate::rel::use_legacy_l0_flow();
    let max_len = needs.iter().map(|x| x.1).max().unwrap_or(0);
    let max_k = needs.iter().map(|x| x.0).max().unwrap_or(0);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let beta_prepped: Option<Vec<crate::rel::l0_kernels::neon_u22::PreppedNttU22>> = if !legacy
        && crate::rel::l0_kernels::a64_l0_use_prepped_u22()
    {
        Some(
            beta_ntt[..max_k.min(beta_ntt.len())]
                .iter()
                .map(crate::rel::l0_kernels::neon_u22::PreppedNttU22::from_ntt)
                .collect(),
        )
    } else {
        None
    };
    #[cfg(target_arch = "x86_64")]
    let beta_prepped_avx2: Option<Vec<crate::rel::l0_kernels::x86_avx2::PreppedNttAvx2>> =
        if !legacy && crate::rel::l0_kernels::avx2_l0_opt_enabled() && needs.len() <= 16 {
            Some(
                beta_ntt[..max_k.min(beta_ntt.len())]
                    .iter()
                    .map(crate::rel::l0_kernels::x86_avx2::PreppedNttAvx2::from_ntt)
                    .collect(),
            )
        } else {
            None
        };
    let fill_entry = |a: usize, j: usize, dst: &mut RqNtt| {
        if let Some((rows, cols, data)) = cached {
            if a < rows && j < cols {
                *dst = data[j * rows + a];
                return;
            }
        }
        domain.expand_ntt_into(key, a, j, dst);
    };
    let column = |j: usize, b_buf: &mut Vec<RqNtt>, out: &mut [RqNtt]| {
        if mask.is_some_and(|m| !m.get(j).copied().unwrap_or(false)) {
            return;
        }
        let kmax = needs.iter().filter(|x| x.1 > j).map(|x| x.0).max().unwrap_or(0);
        if !legacy {
            if b_buf.len() < kmax {
                b_buf.resize(kmax, RqNtt::zero());
            }
            for (a, slot) in b_buf.iter_mut().enumerate().take(kmax) {
                fill_entry(a, j, slot);
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if let Some(ref prepped) = beta_prepped {
                if kmax > 0 && kmax <= crate::rel::l0_kernels::neon_u22_chunk_limit() && needs.len() <= 16 {
                    // SAFETY: NEON is baseline on little-endian `aarch64`; `kmax` and `needs.len()` checked above.
                    unsafe {
                        crate::rel::l0_kernels::neon_u22::prefix_sums_prepped_neon_u22(
                            &beta_ntt[..kmax],
                            &prepped[..kmax],
                            &b_buf[..kmax],
                            needs,
                            j,
                            out,
                        );
                    }
                    return;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(ref prepped) = beta_prepped_avx2 {
                if kmax > 0 {
                    // SAFETY: `avx2_l0_opt_enabled()` checked AVX2 and `needs.len() <= 16`.
                    unsafe {
                        crate::rel::l0_kernels::x86_avx2::prefix_sums_prepped_avx2(
                            &prepped[..kmax],
                            &b_buf[..kmax],
                            needs,
                            j,
                            out,
                        );
                    }
                    return;
                }
            }
            crate::rel::l0_kernels::prefix_sums_ntt(beta_ntt, &b_buf[..kmax], needs, j, out);
            return;
        }
        b_buf.clear();
        for a in 0..kmax {
            let mut tmp = RqNtt::zero();
            fill_entry(a, j, &mut tmp);
            b_buf.push(tmp);
        }
        let mut acc = RqNttAcc::new();
        let mut done = 0usize;
        for (i, &(k, len)) in needs.iter().enumerate() {
            if k > kmax {
                break;
            }
            if k > done {
                acc.mac_slice(&beta_ntt[done..k], &b_buf[done..k]);
                done = k;
            }
            if len > j {
                out[i] = acc.finish_ntt();
            }
        }
    };
    let nn = needs.len();
    let workers = threads.max(1).min(max_len.max(1));
    // Each worker writes its column range of every output vector directly (no column-major
    // scratch and no transposition pass); a column without entries stays zero.
    let mut out_vecs: Vec<Vec<core::mem::MaybeUninit<RqNtt>>> =
        needs.iter().map(|&(_, len)| crate::pool::alloc_uninit_vec::<RqNtt>(len)).collect();
    let chunk = if workers <= 1 || max_len < 256 { max_len.max(1) } else { crate::pool::split_len(max_len, workers) };
    let n_parts = max_len.div_ceil(chunk);
    let mut parts: Vec<Vec<&mut [core::mem::MaybeUninit<RqNtt>]>> =
        (0..n_parts).map(|_| Vec::with_capacity(nn)).collect();
    for v in out_vecs.iter_mut() {
        let mut it = v.chunks_mut(chunk);
        for part in parts.iter_mut() {
            part.push(it.next().unwrap_or_default());
        }
    }
    let run = |p: usize, mut slices: Vec<&mut [core::mem::MaybeUninit<RqNtt>]>| {
        let mut b_buf = vec![RqNtt::zero(); max_k];
        let mut col_out = vec![RqNtt::zero(); nn];
        let lo = p * chunk;
        for j in lo..(lo + chunk).min(max_len) {
            col_out.fill(RqNtt::zero());
            column(j, &mut b_buf, &mut col_out);
            for (sl, v) in slices.iter_mut().zip(&col_out) {
                if let Some(dst) = sl.get_mut(j - lo) {
                    dst.write(*v);
                }
            }
        }
    };
    if n_parts <= 1 {
        if let Some(sl) = parts.pop() {
            run(0, sl);
        }
    } else {
        crate::pool::par_for_each(workers, parts, run);
    }
    out_vecs
        .into_iter()
        // SAFETY: the parts cover `0..len` of every output vector and each slot was written.
        .map(|v| unsafe { crate::pool::assume_init_vec(v) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rel::LinearRow;
    use crate::ring::{splitmix64, D};

    fn rand_rq(state: &mut u64) -> Rq {
        let mut c = [F::ZERO; D];
        for x in &mut c {
            *x = F::from_u64(splitmix64(state));
        }
        Rq(c)
    }

    /// Objects with different ranks, widths, split inner rows, blinding terms and gadget-like
    /// dense terms, two of them reading the same shared matrices, plus rows without matrices.
    fn toy_relation(state: &mut u64) -> LinearRelation {
        let (sa, sb) = (0x5a5a_u64, 0xb1b1_u64);
        let sblind = [7u8; 32];
        let mut rows = Vec::new();
        // (offset, kappa, len) of three objects reading A (split) and B (+ blinding).
        for &(off, kappa, len, kb, tl) in &[(0usize, 5usize, 40usize, 3usize, 30usize), (200, 3, 64, 2, 17), (400, 5, 10, 3, 30)] {
            for a in 0..kappa {
                rows.push(LinearRow::new(
                    vec![
                        RowTerm::PrgMatrixRowSplit {
                            seed: sa,
                            domain: MatrixDomain::Ntt,
                            row_idx: a,
                            offset0: off,
                            offset1: off + len,
                            len,
                            scale1: F::from_u64(1 << 20),
                        },
                        RowTerm::DenseScaled { offset: off + 2 * len, scale: F::ONE, coeffs: vec![rand_rq(state); 3] },
                    ],
                    rand_rq(state),
                ));
            }
            for a in 0..kb {
                rows.push(LinearRow::new(
                    vec![
                        RowTerm::PrgMatrixRow { seed: sb, domain: MatrixDomain::Ntt, row_idx: a, offset: off + 150, len: tl, scale: F::ONE },
                        RowTerm::PrgMatrixRow256 { seed: sblind, domain: MatrixDomain::Ntt, row_idx: a, offset: off + 190, len: 5, scale: F::from_u64(3) },
                    ],
                    rand_rq(state),
                ));
            }
        }
        // A group with a gap in its row indices (not covered) and a repeated slot.
        for &a in &[0usize, 2, 2] {
            rows.push(LinearRow::new(
                vec![RowTerm::PrgMatrixRow { seed: sb, domain: MatrixDomain::Ntt, row_idx: a, offset: 600, len: 9, scale: F::ONE }],
                rand_rq(state),
            ));
        }
        rows.push(LinearRow::dense(vec![rand_rq(state); 4], rand_rq(state)));
        LinearRelation { num_vars: 700, beta_l2: 1, rows, ct_rows: Vec::new() }
    }

    #[test]
    fn shared_row_sums_match_entrywise_aggregation() {
        let mut st = 0x1234_u64;
        let rel = toy_relation(&mut st);
        let plan = RankOnePlan::for_relation(&rel);
        assert_eq!(plan.repeated, 0);
        assert_eq!(plan.n_groups(), 7);
        assert_eq!(plan.n_classes, 5);
        assert_eq!(plan.n_indep, 2, "repeated slot and the dense row");
        let gamma: Vec<Rq> = (0..plan.n_groups()).map(|_| rand_rq(&mut st)).collect();
        let beta: Vec<Rq> = (0..plan.n_classes).map(|_| rand_rq(&mut st)).collect();
        let indep: Vec<Rq> = (0..plan.n_indep + 3).map(|_| rand_rq(&mut st)).collect();
        let alpha = plan.materialize(&gamma, &beta, &indep);
        assert_eq!(alpha.len(), rel.rows.len() + 3);
        let factors = RankOneFactors { plan, gamma, beta };

        let mut direct = vec![Rq::zero(); rel.num_vars];
        for (row, a) in rel.rows.iter().zip(&alpha) {
            row.accumulate_scaled_into(a, &mut direct);
        }
        for threads in [1, 3] {
            let sh = SharedRowSums::build(&rel, &factors, None, None, threads);
            let mut got = vec![Rq::zero(); rel.num_vars];
            for (row, a) in sh.residual.rows.iter().zip(&alpha) {
                row.accumulate_scaled_into(a, &mut got);
            }
            for t in sh.extra_terms() {
                for (j, c) in t.coeffs.iter().enumerate() {
                    got[t.offset + j] = got[t.offset + j].add(&t.a_ntt.mul(c).inverse());
                }
            }
            assert!(got == direct, "threads {threads}");
            // The two uncovered rows keep their matrix terms.
            let kept = sh.residual.rows.iter().filter(|r| r.terms.iter().any(|t| prg_term_parts(t).is_some())).count();
            assert_eq!(kept, 3);
            assert!(sh.entries < rel.prg_entry_count().0);
        }
    }

    /// The evaluation-form tower aggregation (with weighted row sums) equals the coefficient
    /// one (entry by entry), constant-term rows included.
    #[test]
    fn tower_aggregation_in_evaluation_form_matches_coefficient_form() {
        use crate::bridge::Rq4;
        use crate::fext::Fq4;
        use crate::jl::{JL_LIFTS, JL_TOWER_BLOCK};
        use crate::rel::{CtRow, TowerLiftTables};
        let mut st = 0x77_u64;
        let mut rel = toy_relation(&mut st);
        rel.num_vars = 2 * JL_TOWER_BLOCK + 300;
        rel.rows.push(LinearRow::new(
            vec![RowTerm::GadgetWeighted { log_base: 8, digits: 3, entries: vec![(1000, rand_rq(&mut st)), (2100, rand_rq(&mut st))] }],
            rand_rq(&mut st),
        ));
        let fq4 = |st: &mut u64| Fq4::from_u64(splitmix64(st)).add(Fq4::V.mul_f(F::from_u64(splitmix64(st))));
        let g = Rq4 { c: [rand_rq(&mut st), rand_rq(&mut st), rand_rq(&mut st), rand_rq(&mut st)] };
        let rho: Vec<Fq4> = (0..11).map(|_| fq4(&mut st)).collect();
        let ct_rows: Vec<CtRow> = (0..4u8)
            .map(|limb| {
                CtRow::new(
                    vec![
                        RowTerm::MleEvalFq4 { g, rho_in: rho.clone(), limb, offset: 3000, len: 1300, scale: F::from_u64(5) },
                        RowTerm::GadgetScalarWeighted { log_base: 8, digits: 3, entries: vec![(50, F::from_u64(9 + limb as u64))] },
                    ],
                    F::ZERO,
                )
            })
            .collect();
        let ct_w: Vec<Vec<F>> = (0..JL_LIFTS).map(|_| (0..4).map(|_| F::from_u64(splitmix64(&mut st))).collect()).collect();
        let ct_w_slices: [&[F]; JL_LIFTS] = [&ct_w[0], &ct_w[1], &ct_w[2]];
        let n_blocks = rel.num_vars.div_ceil(JL_TOWER_BLOCK);
        let tables = TowerLiftTables {
            block_ntt: std::array::from_fn(|_| (0..JL_TOWER_BLOCK).map(|_| RqNtt::forward(&rand_rq(&mut st))).collect()),
            gammas: std::array::from_fn(|_| (0..n_blocks).map(|_| F::from_u64(splitmix64(&mut st))).collect()),
        };
        let lifts_b: [Rq; JL_LIFTS] = std::array::from_fn(|_| rand_rq(&mut st));
        let plan = RankOnePlan::for_relation(&rel);
        let gamma: Vec<Rq> = (0..plan.n_groups()).map(|_| rand_rq(&mut st)).collect();
        let beta: Vec<Rq> = (0..plan.n_classes).map(|_| rand_rq(&mut st)).collect();
        let indep: Vec<Rq> = (0..plan.n_indep + JL_LIFTS).map(|_| rand_rq(&mut st)).collect();
        let alpha = plan.materialize(&gamma, &beta, &indep);
        let factors = RankOneFactors { plan, gamma, beta };
        let (m, r) = (1000usize, rel.num_vars.div_ceil(1000));
        let (chunks, b_ref) = rel.aggregate_with_tower_lifts_and_ct_rows_with_cache(
            &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha, r, m, &[], None, 1, None,
        );
        let flat: Vec<Rq> = chunks.concat()[..rel.num_vars].to_vec();
        for threads in [1, 4] {
            let sh = SharedRowSums::build(&rel, &factors, None, None, threads);
            let extra = sh.extra_terms();
            let (pn, b) = sh.residual.aggregate_with_tower_lifts_and_ct_rows_to_ntt(
                &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha, &extra, None, threads,
            );
            assert!(b == b_ref);
            assert!(pn.iter().map(RqNtt::inverse).collect::<Vec<_>>() == flat, "threads {threads}");
            let (ch2, b2) = sh.residual.aggregate_with_tower_lifts_and_ct_rows_with_cache(
                &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha, r, m, &extra, None, threads, None,
            );
            assert!(b2 == b_ref && ch2 == chunks, "coefficient form with extra terms, threads {threads}");
            // Prover flat aggregation: weighted row sums against entry by entry.
            let (pf_ref, bf_ref) = rel.aggregate_with_tower_lifts_flat_with_threads(
                &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha, &[], threads,
            );
            let (pf, bf) = sh.residual.aggregate_with_tower_lifts_flat_with_threads(
                &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha, &extra, threads,
            );
            assert!(bf_ref == b_ref && bf == b_ref, "prover flat rhs, threads {threads}");
            assert!(pf_ref == flat && pf == flat, "prover flat aggregate, threads {threads}");
        }
        // Column windows (boundaries inside split, gadget and multilinear blocks) give the
        // matching slices of the aggregate.
        let cuts = [0usize, 37, 205, 1001, 3001, 3500, rel.num_vars];
        for w in cuts.windows(2) {
            let win = Some((w[0], w[1]));
            let sh = SharedRowSums::build(&rel, &factors, win, None, 1);
            let extra = sh.extra_terms();
            let (pn, b) = sh.residual.aggregate_with_tower_lifts_and_ct_rows_to_ntt(
                &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha, &extra, win, 1,
            );
            assert!(b == b_ref && pn.len() == w[1] - w[0]);
            assert!(pn.iter().map(RqNtt::inverse).collect::<Vec<_>>() == flat[w[0]..w[1]], "window {w:?}");
        }

        // Direct folded `phi_c` aggregation (full and windowed) matches folding `chunks` with `c_ntt`.
        let mut rel_full = rel.clone();
        let rho_sp: Vec<Fq4> = (0..9).map(|_| fq4(&mut st)).collect();
        rel_full.rows.push(LinearRow::new(
            vec![
                RowTerm::DenseScaledSplit {
                    offset0: 950,
                    offset1: 2950,
                    scale1: F::from_u64(7),
                    coeffs: (0..120).map(|_| rand_rq(&mut st)).collect(),
                },
                RowTerm::TensorEvalFq4 {
                    g,
                    rho_in: rho_sp.clone(),
                    limb: 1,
                    offset: 800,
                    scale: F::from_u64(3),
                },
                RowTerm::TensorEvalFq4Split {
                    g,
                    rho_in: rho_sp,
                    limb: 2,
                    offset0: 1500,
                    offset1: 2800,
                    scale1: F::from_u64(11),
                },
            ],
            rand_rq(&mut st),
        ));
        // Gadget rows of one commitment: the rows share their chunk weights entry by entry
        // (one entry differs), entries cross the chunk boundaries at 1000 and 2000, and a
        // scalar row repeats the offsets with zero and nonzero scalars.
        let shared_w: Vec<Rq> = (0..3).map(|_| rand_rq(&mut st)).collect();
        for a in 0..3usize {
            let mut entries: Vec<(usize, Rq)> =
                (0..3).map(|e| (998 - a + e * 500, shared_w[e])).collect();
            if a == 1 {
                entries[1].1 = rand_rq(&mut st);
            }
            rel_full.rows.push(LinearRow::new(
                vec![RowTerm::GadgetWeighted { log_base: 8, digits: 4, entries }],
                rand_rq(&mut st),
            ));
            rel_full.rows.push(LinearRow::new(
                vec![RowTerm::GadgetScalarWeighted {
                    log_base: 12,
                    digits: 5,
                    entries: vec![(1997 + a, F::from_u64(17 + a as u64)), (3000, F::ZERO), (998, F(crate::field::P - 1))],
                }],
                rand_rq(&mut st),
            ));
        }
        let plan_f = RankOnePlan::for_relation(&rel_full);
        let gamma_f: Vec<Rq> = (0..plan_f.n_groups()).map(|_| rand_rq(&mut st)).collect();
        let beta_f: Vec<Rq> = (0..plan_f.n_classes).map(|_| rand_rq(&mut st)).collect();
        let indep_f: Vec<Rq> = (0..plan_f.n_indep + JL_LIFTS).map(|_| rand_rq(&mut st)).collect();
        let alpha_f = plan_f.materialize(&gamma_f, &beta_f, &indep_f);
        let factors_f = RankOneFactors { plan: plan_f, gamma: gamma_f, beta: beta_f };
        let c_rq: Vec<Rq> = (0..r).map(|_| rand_rq(&mut st)).collect();
        let c_ntt: Vec<RqNtt> = c_rq.iter().map(RqNtt::forward).collect();

        let (chunks_f, b_want) = rel_full.aggregate_with_tower_lifts_and_ct_rows_with_cache(
            &tables, &ct_rows, &ct_w_slices, &lifts_b, &alpha_f, r, m, &[], None, 1, None,
        );
        let mut want_phi_c = vec![Rq::zero(); m];
        for (i, ch) in chunks_f.iter().enumerate() {
            for j in 0..m {
                want_phi_c[j] = want_phi_c[j].add(&c_rq[i].mul(&ch[j]));
            }
        }
        for threads in [1, 4] {
            let sh = SharedRowSums::build(&rel_full, &factors_f, None, None, threads);
            let extra = sh.extra_terms();
            let (got_phi_c, got_b) = sh
                .residual
                .aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c(
                    &tables,
                    &ct_rows,
                    &ct_w_slices,
                    &lifts_b,
                    &alpha_f,
                    &extra,
                    &c_ntt,
                    r,
                    m,
                    None,
                    threads,
                );
            assert!(got_b == b_want && got_phi_c == want_phi_c, "folded phi_c threads={threads}");

            let (got_unshared, got_b_unshared) = rel_full
                .aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c(
                    &tables,
                    &ct_rows,
                    &ct_w_slices,
                    &lifts_b,
                    &alpha_f,
                    &[],
                    &c_ntt,
                    r,
                    m,
                    None,
                    threads,
                );
            assert!(
                got_b_unshared == b_want && got_unshared == want_phi_c,
                "folded unshared threads={threads}"
            );
        }
        let mut win_sum = vec![Rq::zero(); m];
        for w in cuts.windows(2) {
            let win = Some((w[0], w[1]));
            let sh = SharedRowSums::build(&rel_full, &factors_f, win, None, 2);
            let extra = sh.extra_terms();
            let (part, got_b) = sh
                .residual
                .aggregate_with_tower_lifts_and_ct_rows_to_folded_phi_c(
                    &tables,
                    &ct_rows,
                    &ct_w_slices,
                    &lifts_b,
                    &alpha_f,
                    &extra,
                    &c_ntt,
                    r,
                    m,
                    win,
                    2,
                );
            assert!(got_b == b_want && part.len() == m);
            for j in 0..m {
                win_sum[j] = win_sum[j].add(&part[j]);
            }
        }
        assert!(win_sum == want_phi_c, "windowed folded phi_c sum");
    }

    /// Weighted prefix sums of a wide matrix (parallel column ranges, masked columns, several
    /// prefix ranks and lengths) equal the entry-by-entry sums.
    #[test]
    fn weighted_prefix_sums_match_entrywise() {
        let mut st = 0x9e37_u64;
        let key = MatrixDomain::Ntt.key_from_seed(0x77aa);
        let beta: Vec<RqNtt> = (0..7).map(|_| RqNtt::forward(&rand_rq(&mut st))).collect();
        let needs = [(2usize, 700usize), (5, 300), (7, 1100)];
        let mask: Vec<bool> = (0..1000).map(|j| j % 7 != 3 && !(400..450).contains(&j)).collect();
        for masked in [false, true] {
            let m = masked.then_some(mask.as_slice());
            let mut want: Vec<Vec<RqNtt>> = needs.iter().map(|&(_, len)| vec![RqNtt::zero(); len]).collect();
            for (i, &(k, len)) in needs.iter().enumerate() {
                for j in 0..len {
                    if m.is_some_and(|m| !m.get(j).copied().unwrap_or(false)) {
                        continue;
                    }
                    let mut acc = RqNttAcc::new();
                    for (a, b) in beta.iter().enumerate().take(k) {
                        acc.mac(b, &MatrixDomain::Ntt.expand_ntt(&key, a, j));
                    }
                    want[i][j] = acc.finish_ntt();
                }
            }
            for threads in [1usize, 3, 8] {
                let got = weighted_prefix_sums(&key, MatrixDomain::Ntt, None, &beta, &needs, m, threads);
                assert!(got == want, "masked={masked} threads={threads}");
            }
        }
    }

    #[test]
    fn repeated_matrix_row_is_counted() {
        let t = |off| RowTerm::PrgMatrixRow { seed: 1, domain: MatrixDomain::Ntt, row_idx: 0, offset: off, len: 4, scale: F::ONE };
        let rel = LinearRelation {
            num_vars: 16,
            beta_l2: 1,
            rows: vec![LinearRow::new(vec![t(0), t(8)], Rq::zero())],
            ct_rows: Vec::new(),
        };
        assert_eq!(RankOnePlan::for_relation(&rel).repeated, 1);
    }

    #[test]
    fn large_tower_and_split_prg_aggregation_matches_reference() {
        use crate::jl::{JL_LIFTS, JL_TOWER_BLOCK};
        use crate::rel::TowerLiftTables;
        let mut st = 0x4242_9999_u64;
        let num_vars = 4 * JL_TOWER_BLOCK + 137;
        let mut rows = Vec::new();
        for r_idx in 0..6usize {
            rows.push(LinearRow::new(
                vec![
                    RowTerm::PrgMatrixRowSplit {
                        seed: 9001,
                        domain: MatrixDomain::Ntt,
                        row_idx: r_idx,
                        offset0: 128,
                        offset1: 4400,
                        len: 48,
                        scale1: F::from_u64(13),
                    },
                    RowTerm::PrgMatrixRow {
                        seed: 777,
                        domain: MatrixDomain::Ntt,
                        row_idx: r_idx,
                        offset: 2000,
                        len: 40,
                        scale: F::from_u64(3),
                    },
                ],
                rand_rq(&mut st),
            ));
        }
        let rel = LinearRelation { num_vars, beta_l2: 1, rows, ct_rows: Vec::new() };
        let n_blocks = num_vars.div_ceil(JL_TOWER_BLOCK);
        let tables = TowerLiftTables {
            block_ntt: std::array::from_fn(|_| {
                (0..JL_TOWER_BLOCK).map(|_| RqNtt::forward(&rand_rq(&mut st))).collect()
            }),
            gammas: std::array::from_fn(|_| {
                (0..n_blocks).map(|_| F::from_u64(splitmix64(&mut st))).collect()
            }),
        };
        let lifts_b: [Rq; JL_LIFTS] = std::array::from_fn(|_| rand_rq(&mut st));
        let alpha: Vec<Rq> = (0..rel.rows.len() + JL_LIFTS).map(|_| rand_rq(&mut st)).collect();
        let ct_w_slices: [&[F]; JL_LIFTS] = [&[], &[], &[]];

        let mut want = vec![Rq::zero(); num_vars];
        for (row, a) in rel.rows.iter().zip(&alpha) {
            row.accumulate_scaled_into(a, &mut want);
        }
        let alpha_lift_ntt: [RqNtt; JL_LIFTS] =
            std::array::from_fn(|k| RqNtt::forward(&alpha[rel.rows.len() + k]));
        for col in 0..num_vars {
            let (blk, j) = (col / JL_TOWER_BLOCK, col % JL_TOWER_BLOCK);
            let mut acc = RqNtt::zero();
            for k in 0..JL_LIFTS {
                let term = alpha_lift_ntt[k]
                    .scale(tables.gammas[k][blk])
                    .mul(&tables.block_ntt[k][j]);
                for c in 0..crate::ring::D {
                    acc.0[c] = acc.0[c].add(term.0[c]);
                }
            }
            want[col] = want[col].add(&acc.inverse());
        }

        for threads in [1, 4] {
            let (pn, _) = rel.aggregate_with_tower_lifts_and_ct_rows_to_ntt(
                &tables,
                &[],
                &ct_w_slices,
                &lifts_b,
                &alpha,
                &[],
                None,
                threads,
            );
            assert!(
                pn.iter().map(RqNtt::inverse).collect::<Vec<_>>() == want,
                "ntt threads={threads}"
            );
            let (chunks, _) = rel.aggregate_with_tower_lifts_and_ct_rows_with_cache(
                &tables,
                &[],
                &ct_w_slices,
                &lifts_b,
                &alpha,
                9,
                1000,
                &[],
                None,
                threads,
                None,
            );
            assert!(chunks.concat()[..num_vars] == want, "flat threads={threads}");
        }
    }
}
