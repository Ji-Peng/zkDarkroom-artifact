use super::*;
use crate::xof::Shake256;
use crate::zk::Shake256Rng;

const DOMAIN: &[u8] = b"gkr-zk-test";

/// Explicit-opening hash commitment. Binding in the random-oracle model, but its discharge
/// reveals every opening, so it is for functional tests only.
struct ExplicitCommitment;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Opening {
    values: Vec<Fq4>,
    blinding: [u8; 32],
}

fn hash_commit(values: &[Fq4], blinding: &[u8; 32]) -> [u8; 32] {
    let mut h = Shake256::new();
    h.absorb(b"test-only-hiding-commitment");
    h.absorb(&(values.len() as u64).to_le_bytes());
    h.absorb(blinding);
    for v in values {
        h.absorb(&v.to_bytes());
    }
    let mut out = [0; 32];
    h.squeeze(&mut out);
    out
}

impl HidingCommitment for ExplicitCommitment {
    type Commitment = [u8; 32];
    type Opening = Opening;
    type Discharge = Oracles<Opening>;

    fn commit(&self, values: &[Fq4], rng: &mut impl ZkRng) -> ([u8; 32], Opening) {
        let mut blinding = [0; 32];
        rng.fill_bytes(&mut blinding);
        (
            hash_commit(values, &blinding),
            Opening {
                values: values.to_vec(),
                blinding,
            },
        )
    }

    fn absorb(&self, label: &[u8], c: &[u8; 32], tr: &mut Transcript) {
        tr.absorb_bytes(label, c);
    }

    fn prove_claims(
        &self,
        o: &Oracles<&Opening>,
        _: &[LinearClaim],
        _: &mut Transcript,
        _: &mut impl ZkRng,
    ) -> Oracles<Opening> {
        Oracles {
            masks: o.masks.clone(),
            image_keys: o.image_keys.clone(),
            image_values: o.image_values.clone(),
            multiplicities: o.multiplicities.clone(),
        }
    }

    fn verify_claims(
        &self,
        c: &Oracles<&[u8; 32]>,
        claims: &[LinearClaim],
        d: &Oracles<Opening>,
        _: &mut Transcript,
    ) -> bool {
        let ok = |c: &[u8; 32], o: &Opening| hash_commit(&o.values, &o.blinding) == *c;
        ok(c.masks, &d.masks)
            && ok(c.image_keys, &d.image_keys)
            && ok(c.image_values, &d.image_values)
            && ok(c.multiplicities, &d.multiplicities)
            && failing_claims(claims, d).is_empty()
    }
}

fn failing_claims(claims: &[LinearClaim], d: &Oracles<Opening>) -> Vec<ClaimKind> {
    let refs = Oracles {
        masks: &d.masks.values[..],
        image_keys: &d.image_keys.values[..],
        image_values: &d.image_values.values[..],
        multiplicities: &d.multiplicities.values[..],
    };
    claims
        .iter()
        .filter(|c| !c.holds(&refs))
        .map(|c| c.kind)
        .collect()
}

fn rng(tag: u64) -> Shake256Rng {
    Shake256Rng::from_seed_with_counter(b"gkr-zk-test-rng", &[7; 64], tag)
}

fn fq(v: &[u64]) -> Vec<Fq4> {
    v.iter().map(|&x| Fq4::from_u64(x)).collect()
}

/// A lookup instance: table, keys, values, multiplicities.
struct Instance {
    table: Vec<Fq4>,
    keys: Vec<Fq4>,
    values: Vec<Fq4>,
    m: Vec<Fq4>,
}

impl Instance {
    fn honest(table: &[u64], keys: &[u64]) -> Self {
        let mut m = vec![0u64; table.len()];
        for &k in keys {
            m[k as usize] += 1;
        }
        Self {
            table: fq(table),
            keys: fq(keys),
            values: keys
                .iter()
                .map(|&k| Fq4::from_u64(table[k as usize]))
                .collect(),
            m: fq(&m),
        }
    }

    fn witness(&self) -> LookupWitness<'_> {
        LookupWitness {
            keys: &self.keys,
            values: &self.values,
            multiplicities: &self.m,
        }
    }
}

fn small() -> Instance {
    Instance::honest(&[5, 9, 3, 4], &[0, 1, 1])
}

/// Low-level run: commit witness and the given masks, absorb in the fixed order, prove.
struct Run {
    commitments: Oracles<[u8; 32]>,
    openings: Oracles<Opening>,
    proof: ZkLookupProof,
    claims: ZkLookupClaims,
}

fn run_with(inst: &Instance, masks: &ZkLookupMasks, committed_masks: &[Fq4], tag: u64) -> Run {
    let scheme = ExplicitCommitment;
    let mut r = rng(tag ^ 0xabcd);
    let (cv, ov) = scheme.commit(&inst.values, &mut r);
    let (ck, ok) = scheme.commit(&inst.keys, &mut r);
    let (cm, om) = scheme.commit(&inst.m, &mut r);
    let (ca, oa) = scheme.commit(committed_masks, &mut r);
    let commitments = Oracles {
        masks: ca,
        image_keys: ck,
        image_values: cv,
        multiplicities: cm,
    };
    let mut tr = Transcript::new(DOMAIN);
    absorb_lookup_commitments(&scheme, &commitments, &mut tr);
    let (proof, claims) = prove_zk_lookup(&inst.table, &inst.witness(), masks, &mut tr).unwrap();
    Run {
        commitments,
        openings: Oracles {
            masks: oa,
            image_keys: ok,
            image_values: ov,
            multiplicities: om,
        },
        proof,
        claims,
    }
}

fn run(inst: &Instance, tag: u64) -> Run {
    let masks = ZkLookupMasks::sample(&mut rng(tag), inst.keys.len(), inst.table.len()).unwrap();
    run_with(inst, &masks, masks.scalars(), tag)
}

/// Verifier side of [`run`]: absorb the commitments, verify the wire proof.
fn verify_run(
    inst: &Instance,
    commitments: &Oracles<[u8; 32]>,
    proof: &ZkLookupProof,
) -> Option<ZkLookupClaims> {
    let mut tr = Transcript::new(DOMAIN);
    absorb_lookup_commitments(&ExplicitCommitment, commitments, &mut tr);
    verify_zk_lookup(&inst.table, inst.keys.len(), proof, &mut tr)
}

fn accepts(inst: &Instance, r: &Run) -> bool {
    match verify_run(inst, &r.commitments, &r.proof) {
        Some(claims) => {
            let c = &r.commitments;
            let refs = Oracles {
                masks: &c.masks,
                image_keys: &c.image_keys,
                image_values: &c.image_values,
                multiplicities: &c.multiplicities,
            };
            ExplicitCommitment.verify_claims(
                &refs,
                &claims.claims,
                &r.openings,
                &mut Transcript::new(b"unused"),
            )
        }
        None => false,
    }
}

fn scalars_mut(p: &mut ZkLookupProof) -> Vec<&mut Fq4> {
    let mut out: Vec<&mut Fq4> = Vec::new();
    out.extend(p.root_product.iter_mut());
    out.extend(p.roots.iter_mut());
    for layer in p.image.iter_mut().chain(p.table.iter_mut()) {
        out.extend(layer.mask_sum.iter_mut());
        for r in layer.rounds.iter_mut() {
            out.extend(r.iter_mut());
        }
        for pr in layer.products.iter_mut() {
            out.extend(pr.iter_mut());
        }
        out.extend(layer.children.iter_mut());
    }
    out
}

#[test]
fn gkr_zk_lookup_honest_committed_roundtrip() {
    let cases: Vec<(Vec<u64>, Vec<u64>)> = vec![
        (vec![5], vec![0]),
        (vec![5, 9, 3, 4], vec![0, 1, 1]),
        (vec![5, 9, 3, 4], vec![3, 3, 2, 0, 1]),
        (
            (0..256).map(|i| (i * 37 + 11) % 256).collect(),
            (0..1000).map(|i| (i * i + 3 * i) % 256).collect(),
        ),
        (
            (0..64).map(|i| i % 7).collect(),
            (0..4096).map(|i| (i * 13) % 64).collect(),
        ),
    ];
    for (tag, (table, keys)) in cases.iter().enumerate() {
        let inst = Instance::honest(table, keys);
        let scheme = ExplicitCommitment;
        let mut r = rng(tag as u64);
        let mut tr = Transcript::new(DOMAIN);
        let proof =
            prove_committed_lookup(&scheme, &inst.table, &inst.witness(), &mut tr, &mut r).unwrap();
        let mut vt = Transcript::new(DOMAIN);
        assert!(verify_committed_lookup(
            &scheme,
            &inst.table,
            keys.len(),
            &proof,
            &mut vt
        ));
        // Prover and verifier transcripts end in the same state.
        assert_eq!(tr.challenge_fq4(b"end"), vt.challenge_fq4(b"end"));
        assert_eq!(
            Some(proof.proof.serialized_bytes()),
            zk_lookup_proof_bytes(keys.len(), table.len())
        );
        assert_eq!(
            proof.discharge.masks.values.len() * FQ4_BYTES,
            proof.proof.serialized_bytes()
        );
    }
}

#[test]
fn gkr_zk_prover_claims_match_verifier_and_leaf_claims_are_hidden_mle_terms() {
    let inst = Instance::honest(&[5, 9, 3, 4, 1, 1, 2, 8], &[7, 0, 1, 1, 6]);
    let r = run(&inst, 1);
    let claims = verify_run(&inst, &r.commitments, &r.proof).unwrap();
    assert_eq!(claims, r.claims);
    assert_eq!(claims.claims.len(), 1 + 3 + 3 + 4);
    assert!(failing_claims(&claims.claims, &r.openings).is_empty());
    let leaves = &claims.claims[claims.claims.len() - 4..];
    let kinds: Vec<_> = leaves.iter().map(|c| c.kind).collect();
    assert_eq!(
        kinds,
        [
            ClaimKind::ImageNumerator,
            ClaimKind::ImageDenominator,
            ClaimKind::TableNumerator,
            ClaimKind::TableDenominator
        ]
    );
    let oracles: Vec<Vec<Oracle>> = leaves
        .iter()
        .map(|c| c.evaluations.iter().map(|e| e.oracle).collect())
        .collect();
    assert_eq!(
        oracles,
        [
            vec![],
            vec![Oracle::ImageKeys, Oracle::ImageValues],
            vec![Oracle::Multiplicities],
            vec![]
        ]
    );
    assert_eq!(leaves[1].evaluations[0].point, claims.image_point);
    assert_eq!(leaves[2].evaluations[0].point, claims.table_point);
    // Every mask scalar is referenced by some claim.
    let mut used = vec![false; r.openings.masks.values.len()];
    for c in &claims.claims {
        for &(i, coeff) in &c.masks {
            used[i] |= coeff != Fq4::ZERO;
        }
    }
    assert!(used.iter().all(|&u| u));

    // A wrong key opening falsifies only the image denominator claim.
    let mut d = r.openings.clone();
    d.image_keys.values[2] = d.image_keys.values[2] + Fq4::ONE;
    assert_eq!(
        failing_claims(&claims.claims, &d),
        [ClaimKind::ImageDenominator]
    );
    let mut d = r.openings.clone();
    d.multiplicities.values[0] = d.multiplicities.values[0] + Fq4::ONE;
    assert_eq!(
        failing_claims(&claims.claims, &d),
        [ClaimKind::TableNumerator]
    );
}

#[test]
fn gkr_zk_rejects_wrong_lookup() {
    let table = [5, 9, 3, 4];
    // Value does not match the table entry at its key.
    let mut inst = Instance::honest(&table, &[0, 1, 2]);
    inst.values[2] = Fq4::from_u64(9);
    assert!(!accepts(&inst, &run(&inst, 2)));
    // Key outside the table.
    let mut inst = Instance::honest(&table, &[0, 1, 2]);
    inst.keys[1] = Fq4::from_u64(7);
    inst.values[1] = Fq4::ZERO;
    assert!(!accepts(&inst, &run(&inst, 3)));
    // The failure is caught by the root equality claim.
    let r = run(&inst, 3);
    assert_eq!(
        failing_claims(&r.claims.claims, &r.openings),
        [ClaimKind::RootEquality]
    );
    assert!(accepts(&small(), &run(&small(), 4)));
}

#[test]
fn gkr_zk_rejects_wrong_multiplicity() {
    let mut inst = small();
    inst.m[0] = inst.m[0] + Fq4::ONE;
    assert!(!accepts(&inst, &run(&inst, 5)));
    let mut inst = small();
    inst.m.swap(1, 2);
    assert!(!accepts(&inst, &run(&inst, 6)));
    let mut inst = small();
    inst.m[3] = Fq4::ZERO - Fq4::ONE;
    assert!(!accepts(&inst, &run(&inst, 7)));
}

#[test]
fn gkr_zk_rejects_tampered_masks_and_wire() {
    let inst = Instance::honest(&[5, 9, 3, 4], &[0, 1, 1, 3, 2]);
    let masks = ZkLookupMasks::sample(&mut rng(8), 5, 4).unwrap();
    let honest = run_with(&inst, &masks, masks.scalars(), 8);
    assert!(accepts(&inst, &honest));
    // The prover uses masks that differ from the committed ones in any single position.
    for k in 0..masks.scalars().len() {
        let mut s = masks.scalars().to_vec();
        s[k] = s[k] + Fq4::ONE;
        let used = ZkLookupMasks::from_scalars(5, 4, s).unwrap();
        let r = run_with(&inst, &used, masks.scalars(), 8);
        assert!(!accepts(&inst, &r), "mask {k} tampering accepted");
    }
    // Any single wire scalar is altered after proving.
    let n = honest.proof.to_scalars().len();
    for k in 0..n {
        let mut p = honest.proof.clone();
        let mut s = scalars_mut(&mut p);
        *s[k] = *s[k] + Fq4::ONE;
        let r = Run {
            commitments: honest.commitments.clone(),
            openings: honest.openings.clone(),
            proof: p,
            claims: honest.claims.clone(),
        };
        assert!(!accepts(&inst, &r), "wire scalar {k} tampering accepted");
    }
    // A forged mask commitment fails the opening check.
    let mut r = run_with(&inst, &masks, masks.scalars(), 8);
    r.commitments.masks[0] ^= 1;
    assert!(!accepts(&inst, &r));
}

#[test]
fn gkr_zk_rejects_reordered_transcript() {
    let inst = Instance::honest(&[5, 9, 3, 4], &[0, 1, 1, 3]);
    let scheme = ExplicitCommitment;
    let r = run(&inst, 9);
    assert!(accepts(&inst, &r));
    let check = |tr: &mut Transcript, proof: &ZkLookupProof| {
        verify_zk_lookup(&inst.table, inst.keys.len(), proof, tr)
            .map(|c| failing_claims(&c.claims, &r.openings).is_empty())
            .unwrap_or(false)
    };
    // Verifier absorbs the commitments in another order.
    let c = &r.commitments;
    let mut tr = Transcript::new(DOMAIN);
    scheme.absorb(COMMITMENT_LABELS[2], &c.multiplicities, &mut tr);
    scheme.absorb(COMMITMENT_LABELS[0], &c.image_values, &mut tr);
    scheme.absorb(COMMITMENT_LABELS[1], &c.image_keys, &mut tr);
    scheme.absorb(COMMITMENT_LABELS[3], &c.masks, &mut tr);
    assert!(!check(&mut tr, &r.proof));
    // Swapping the two trees (same shape here) breaks the claims.
    let mut swapped = r.proof.clone();
    std::mem::swap(&mut swapped.image, &mut swapped.table);
    let mut tr = Transcript::new(DOMAIN);
    absorb_lookup_commitments(&scheme, c, &mut tr);
    assert!(!check(&mut tr, &swapped));
    // A prover that squeezes (gamma, eta) before binding `u_m` and the masks cannot pass a
    // verifier that follows the fixed order.
    let masks = ZkLookupMasks::sample(&mut rng(10), 4, 4).unwrap();
    let mut tr = Transcript::new(DOMAIN);
    scheme.absorb(COMMITMENT_LABELS[0], &c.image_values, &mut tr);
    scheme.absorb(COMMITMENT_LABELS[1], &c.image_keys, &mut tr);
    let (late, _) = prove_zk_lookup(&inst.table, &inst.witness(), &masks, &mut tr).unwrap();
    let mut tr = Transcript::new(DOMAIN);
    absorb_lookup_commitments(&scheme, c, &mut tr);
    assert!(!check(&mut tr, &late));
}

#[test]
fn gkr_zk_rejects_malformed_shapes() {
    let inst = small();
    let r = run(&inst, 11);
    let bad = |f: &dyn Fn(&mut ZkLookupProof)| {
        let mut p = r.proof.clone();
        f(&mut p);
        verify_run(&inst, &r.commitments, &p).is_none()
    };
    assert!(bad(&|p| {
        p.image.pop();
    }));
    assert!(bad(&|p| p.image[0].mask_sum = Some(Fq4::ONE)));
    assert!(bad(&|p| p.image[1].mask_sum = None));
    assert!(bad(&|p| {
        p.table[1].rounds.pop();
    }));
    assert!(bad(&|p| p.roots[0] = Fq4::from_base_coeffs(
        crate::field::F(u64::MAX),
        crate::field::F(0),
        crate::field::F(0),
        crate::field::F(0)
    )));
    assert!(
        verify_zk_lookup(&inst.table[..3], 3, &r.proof, &mut Transcript::new(DOMAIN)).is_none()
    );
    assert!(verify_zk_lookup(&inst.table, 0, &r.proof, &mut Transcript::new(DOMAIN)).is_none());
    assert!(ZkLookupMasks::sample(&mut rng(0), 3, 3).is_none());
}

/// Replays the specified transcript order with literal labels, independently of the verifier.
#[test]
fn gkr_zk_transcript_order_matches_spec() {
    let inst = Instance::honest(&[5, 9, 3, 4], &[0, 1, 1, 3, 2]);
    let r = run(&inst, 12);
    let claims = verify_run(&inst, &r.commitments, &r.proof).unwrap();
    let c = &r.commitments;
    let p = &r.proof;
    let mut tr = Transcript::new(DOMAIN);
    tr.absorb_bytes(b"u_w1", &c.image_values);
    tr.absorb_bytes(b"u_key", &c.image_keys);
    tr.absorb_bytes(b"u_m", &c.multiplicities);
    tr.absorb_bytes(b"u_alg_1", &c.masks);
    let mut expected = tr.challenge_vec_ext::<Fq4>(b"zkdrk-gkr-gamma-eta", 2);
    for &v in &p.root_product {
        tr.absorb_ext(v);
    }
    let chi = tr.challenge_fq4_nonzero(b"zkdrk-gkr-root-chi");
    expected.push(chi);
    for &v in &p.roots {
        tr.absorb_ext(v);
    }
    for (tree, roots) in [(&p.image, [0, 1]), (&p.table, [2, 3])] {
        let mut hat = [p.roots[roots[0]] * chi.inv(), p.roots[roots[1]] * chi.inv()];
        for (d, layer) in tree.iter().enumerate() {
            let alpha = tr.challenge_fq4(b"zkdrk-gkr-alpha");
            expected.push(alpha);
            assert_eq!(layer.mask_sum.is_some(), d > 0);
            assert_eq!(layer.rounds.len(), d);
            if let Some(g) = layer.mask_sum {
                tr.absorb_ext(g);
                let rho = tr.challenge_fq4_nonzero(b"zkdrk-gkr-rho");
                expected.push(rho);
                let mut running = hat[0] + alpha * hat[1] + rho * g;
                for h in &layer.rounds {
                    let full = [h[0], running - h[0], h[1], h[2]];
                    tr.absorb_cubic_round_poly_ext(&full);
                    let x = tr.challenge_fq4(b"zkdrk-gkr-round");
                    expected.push(x);
                    running = eval_deg3_ext(&full, x);
                }
            }
            for pr in &layer.products {
                tr.absorb_ext(pr[0]);
                tr.absorb_ext(pr[1]);
            }
            let chi = tr.challenge_fq4_nonzero(b"zkdrk-gkr-chi");
            expected.push(chi);
            for &v in &layer.children {
                tr.absorb_ext(v);
            }
            let beta = tr.challenge_fq4(b"zkdrk-gkr-child");
            expected.push(beta);
            let z = layer.children;
            hat = [
                lerp(z[0], z[1], beta) * chi.inv(),
                lerp(z[2], z[3], beta) * chi.inv(),
            ];
        }
    }
    assert_eq!(claims.challenges, expected);
    let mut vt = Transcript::new(DOMAIN);
    absorb_lookup_commitments(&ExplicitCommitment, c, &mut vt);
    verify_zk_lookup(&inst.table, 5, p, &mut vt).unwrap();
    assert_eq!(tr.challenge_fq4(b"end"), vt.challenge_fq4(b"end"));
    // Wire order equals absorption order.
    let mut wire = p.root_product.to_vec();
    wire.extend(p.roots);
    for layer in p.image.iter().chain(&p.table) {
        wire.extend(layer.mask_sum);
        wire.extend(layer.rounds.iter().flatten());
        wire.extend(layer.products.iter().flatten());
        wire.extend(layer.children);
    }
    assert_eq!(wire, p.to_scalars());
}

/// Distinguishing statistics for the view of one proof: bucketed wire scalars and the wire
/// values with their Schnorr challenge removed.
fn probes(p: &ZkLookupProof, challenges: &[Fq4]) -> Vec<u8> {
    let mut out: Vec<Fq4> = p.to_scalars();
    // Challenge order: gamma, eta, chi_root, then per layer alpha, [rho, rounds], chi, beta.
    let mut idx = 2;
    let chi_root = challenges[idx];
    idx += 1;
    out.extend(p.roots.iter().map(|&z| z * chi_root.inv()));
    for layer in p.image.iter().chain(&p.table) {
        idx += 1;
        if let Some(g) = layer.mask_sum {
            let rho = challenges[idx];
            idx += 1 + layer.rounds.len();
            out.push(g * rho);
            out.extend(layer.rounds.iter().flatten().map(|&h| h * rho.inv()));
        }
        let chi = challenges[idx];
        idx += 2;
        out.extend(layer.children.iter().map(|&z| z * chi.inv()));
    }
    assert_eq!(idx, challenges.len());
    out.iter().map(|v| v.to_bytes()[0] & 7).collect()
}

/// Plug-in distinguisher: does the de-padded root ratio equal the LogUp sum under `inst`?
fn guesses_witness(p: &ZkLookupProof, claims: &ZkLookupClaims, inst: &Instance) -> bool {
    let sum = inst
        .keys
        .iter()
        .zip(&inst.values)
        .fold(Fq4::ZERO, |a, (&x, &w)| {
            a + (claims.gamma - x - claims.eta * w).inv()
        });
    p.roots[0] == sum * p.roots[1]
}

fn histogram(rows: &[Vec<u8>]) -> Vec<[u32; 8]> {
    let mut h = vec![[0u32; 8]; rows[0].len()];
    for row in rows {
        for (hp, &b) in h.iter_mut().zip(row) {
            hp[b as usize] += 1;
        }
    }
    h
}

/// Two-sample chi-square statistic summed over all probes, with its degrees of freedom.
fn chi2_two_sample(a: &[[u32; 8]], b: &[[u32; 8]]) -> (f64, f64) {
    let mut stat = 0.0;
    let mut df = 0.0;
    for (ha, hb) in a.iter().zip(b) {
        for k in 0..8 {
            let (x, y) = (f64::from(ha[k]), f64::from(hb[k]));
            if x + y > 0.0 {
                stat += (x - y) * (x - y) / (x + y);
            }
        }
        df += 7.0;
    }
    (stat, df)
}

fn within(stat: f64, df: f64) -> bool {
    stat < df + 6.0 * (2.0 * df).sqrt()
}

#[test]
fn gkr_zk_transcript_distribution_is_witness_independent() {
    const RUNS: u64 = 1500;
    let a = Instance::honest(&[5, 9, 3, 4], &[0, 1, 1]);
    let b = Instance::honest(&[5, 9, 3, 4], &[3, 3, 2]);
    let collect = |inst: &Instance, base: u64, zero_pads: bool| {
        let mut rows = Vec::new();
        let mut guesses = [0u32; 2];
        for i in 0..RUNS {
            let tag = base + i;
            let mut masks = ZkLookupMasks::sample(&mut rng(tag), 3, 4).unwrap();
            if zero_pads {
                let (img, tab, _) = layout(2, 2);
                for k in 0..4 {
                    masks.scalars[k] = Fq4::ZERO;
                }
                for slot in img.iter().chain(&tab) {
                    for k in 0..4 {
                        masks.scalars[slot.delta + k] = Fq4::ZERO;
                    }
                }
            }
            let r = run_with(inst, &masks, &masks.scalars, tag);
            let claims = verify_run(inst, &r.commitments, &r.proof).unwrap();
            if !zero_pads {
                assert!(failing_claims(&claims.claims, &r.openings).is_empty());
            }
            rows.push(probes(&r.proof, &claims.challenges));
            guesses[0] += u32::from(guesses_witness(&r.proof, &claims, &a));
            guesses[1] += u32::from(guesses_witness(&r.proof, &claims, &b));
        }
        (histogram(&rows), guesses)
    };
    let (ha, ga) = collect(&a, 0, false);
    let (hb, gb) = collect(&b, 1 << 32, false);
    // Simulated views: simulated proof against commitments to zero vectors.
    let mut rows = Vec::new();
    let mut gs = [0u32; 2];
    let zero = Instance {
        table: a.table.clone(),
        keys: vec![Fq4::ZERO; 3],
        values: vec![Fq4::ZERO; 3],
        m: vec![Fq4::ZERO; 4],
    };
    for i in 0..RUNS {
        let mut r = rng((2 << 32) + i);
        let proof = simulate_zk_lookup(3, 4, &mut r).unwrap();
        let scheme = ExplicitCommitment;
        let commitments = Oracles {
            masks: scheme
                .commit(&vec![Fq4::ZERO; lookup_scalars(2, 2)], &mut r)
                .0,
            image_keys: scheme.commit(&zero.keys, &mut r).0,
            image_values: scheme.commit(&zero.values, &mut r).0,
            multiplicities: scheme.commit(&zero.m, &mut r).0,
        };
        let claims = verify_run(&zero, &commitments, &proof).unwrap();
        rows.push(probes(&proof, &claims.challenges));
        gs[0] += u32::from(guesses_witness(&proof, &claims, &a));
        gs[1] += u32::from(guesses_witness(&proof, &claims, &b));
    }
    let hs = histogram(&rows);
    for (x, y) in [(&ha, &hb), (&ha, &hs), (&hb, &hs)] {
        let (stat, df) = chi2_two_sample(x, y);
        assert!(within(stat, df), "chi2 {stat:.1} df {df}");
    }
    // The plug-in distinguisher never fires on real or simulated views.
    assert_eq!((ga, gb, gs), ([0, 0], [0, 0], [0, 0]));

    // Control: without the one-time pads the same distinguisher identifies the witness, so the
    // test has power against unmasked transcripts.
    let (_, ga0) = collect(&a, 3 << 32, true);
    let (_, gb0) = collect(&b, 4 << 32, true);
    assert_eq!(ga0, [RUNS as u32, 0]);
    assert_eq!(gb0, [0, RUNS as u32]);
}

#[test]
fn gkr_zk_simulated_proofs_are_well_formed() {
    for (m, n) in [(1, 1), (3, 4), (5, 4), (1000, 256)] {
        let p = simulate_zk_lookup(m, n, &mut rng(m as u64)).unwrap();
        assert_eq!(Some(p.serialized_bytes()), zk_lookup_proof_bytes(m, n));
        let table = vec![Fq4::ONE; n];
        assert!(verify_zk_lookup(&table, m, &p, &mut Transcript::new(DOMAIN)).is_some());
    }
}

#[test]
fn gkr_zk_proof_size_ledger() {
    assert_eq!(layer_scalars(0) * FQ4_BYTES, 320);
    for d in 1..27 {
        assert_eq!(layer_scalars(d) * FQ4_BYTES, 352 + 96 * d);
    }
    let image: usize = (0..27).map(layer_scalars).sum();
    let table: usize = (0..17).map(layer_scalars).sum();
    assert_eq!((image * 32, table * 32), (43_168, 19_008));
    assert_eq!(lookup_scalars(27, 17), 1949);
    assert_eq!(zk_lookup_proof_bytes(90_000_000, 1 << 17), Some(62_368));
    let (_, _, len) = layout(27, 17);
    assert_eq!(len, 1949);
}

#[test]
fn gkr_prefix_indicator_and_mle_eval() {
    let point = fq(&[3, 7, 11, 13]);
    for len in 0..=17 {
        let ind: Vec<_> = (0..16)
            .map(|y| if y < len { Fq4::ONE } else { Fq4::ZERO })
            .collect();
        assert_eq!(
            prefix_indicator_eval(len, &point),
            mle_eval(&ind, &point).unwrap()
        );
    }
    assert!(mle_eval(&[Fq4::ONE; 3], &point[..1]).is_none());
    let table = fq(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let v = mle_eval(&table, &point[..3]).unwrap();
    assert_eq!(
        v,
        point[0] + Fq4::from_u64(2) * point[1] + Fq4::from_u64(4) * point[2]
    );
}

#[test]
fn gkr_fraction_root_matches_direct_sum() {
    let gamma = Fq4::from_u64(100);
    for len in 1..30 {
        let leaves: Vec<_> = (0..len)
            .map(|i| Fraction {
                numerator: Fq4::from_u64((i % 4) as u64),
                denominator: gamma - Fq4::from_u64(i as u64),
            })
            .collect();
        let root = fraction_root(leaves.iter().copied(), len).unwrap();
        let direct = leaves
            .iter()
            .fold(Fq4::ZERO, |s, f| s + f.numerator * f.denominator.inv());
        assert_eq!(root.numerator * root.denominator.inv(), direct);
    }
    assert!(fraction_root([], 0).is_none());
    assert!(fraction_root([Fraction::ZERO], 2).is_none());
    assert!(fraction_root([Fraction::ZERO; 2], 1).is_none());
    let zero = Fraction {
        numerator: Fq4::ONE,
        denominator: Fq4::ZERO,
    };
    assert_eq!(fraction_root([zero, Fraction::ZERO], 2).unwrap(), zero);
}

#[test]
fn gkr_multiplicity_encoding_boundaries() {
    for value in [0, 1, 511, 512, 90_000_000, (1 << 27) - 1] {
        let [a, b, c] = encode_multiplicity(value).unwrap();
        assert_eq!(
            u64::from(a) + (u64::from(b) << 9) + (u64::from(c) << 18),
            value
        );
    }
    assert!(encode_multiplicity(1 << 27).is_none());
}

#[test]
fn gkr_streaming_prover_matches_reference() {
    // (image length, table vars, cap_log, threads): caps from 1 force streaming rounds and
    // implicit levels on every layer. Case 2 holds one value off the table, case 3 two key
    // overrides (one repeated), case 6 keys and values drawn over the whole packed range; cases 8
    // to 10 materialize the lowest layers after few streaming rounds.
    for (case, &(m, tv, cap, threads)) in [
        (1usize, 1usize, 1usize, 1usize),
        (5, 2, 1, 2),
        (1000, 4, 3, 3),
        (4096, 6, 4, 4),
        (3000, 3, 20, 2),
        (21000, 5, 6, 5),
        (9000, 7, 5, 4),
        (70000, 8, 9, 6),
        (60000, 7, 11, 4),
        (100000, 6, 12, 8),
        (60000, 7, 10, 3),
    ]
    .iter()
    .enumerate()
    {
        let n = 1usize << tv;
        let mut x = rng(900 + case as u64);
        let table: Vec<Fq4> = (0..n).map(|_| Fq4::from_u64(u64::from(x.next_u32() % 256))).collect();
        let mut keys = Vec::with_capacity(m);
        let mut mult = vec![0u64; n];
        for _ in 0..m {
            let (t, w) = if case == 6 {
                (x.next_u32() % (1 << PACKED_VALUE_SHIFT), x.next_u32() % 256)
            } else {
                let t = x.next_u32() as usize % n;
                mult[t] += 1;
                let w = if case == 2 && keys.len() == 7 { 3 } else { table[t].to_base_coeffs()[0].0 as u32 };
                (t as u32, w)
            };
            keys.push(t | (w << PACKED_VALUE_SHIFT));
        }
        let overrides = if case == 3 {
            vec![(17usize, Fq4::from_u64(5).inv()), (9, Fq4::from_u64(2)), (17, Fq4::from_u64(7))]
        } else {
            Vec::new()
        };
        let masks = ZkLookupMasks::sample(&mut x, m, n).unwrap();
        let mut tr_a = Transcript::new(b"stream-eq");
        let (pa, ca) = prove_zk_lookup_packed_with_cap(
            &table,
            &PackedLookupWitness { keys: &keys, key_overrides: &overrides, multiplicities: &mult },
            &masks,
            &mut tr_a,
            threads,
            cap,
        )
        .unwrap();
        let mut fk: Vec<Fq4> = Vec::with_capacity(m);
        let mut fv: Vec<Fq4> = Vec::with_capacity(m);
        for &k in &keys {
            let (kx, kw) = unpack_key(k);
            fk.push(Fq4::from_u64(kx));
            fv.push(Fq4::from_u64(kw));
        }
        for &(y, k) in &overrides {
            fk[y] = k;
            fv[y] = Fq4::ZERO;
        }
        let fm: Vec<Fq4> = mult.iter().map(|&v| Fq4::from_u64(v)).collect();
        let mut tr_b = Transcript::new(b"stream-eq");
        let (pb, cb) = prove_zk_lookup_with_eta(
            &table,
            &LookupWitness { keys: &fk, values: &fv, multiplicities: &fm },
            &masks,
            &mut tr_b,
            Some(PACKED_ETA),
        )
        .unwrap();
        assert_eq!(pa, pb, "case {case}: proofs");
        assert_eq!(ca, cb, "case {case}: claims");
        assert_eq!(tr_a.challenge_fq4(b"end"), tr_b.challenge_fq4(b"end"), "case {case}: transcript");
        let mut tr_v = Transcript::new(b"stream-eq");
        let cv = verify_zk_lookup_with_eta(&table, m, &pa, &mut tr_v, Some(PACKED_ETA)).unwrap();
        assert_eq!(cv, ca, "case {case}: verifier claims");
    }
}

#[test]
fn gkr_cap_selection_and_padded_prefix_storage_match() {
    assert_eq!(stream::default_cap_log(35_904_000), 22);
    assert_eq!(stream::default_cap_log(89_856_000), 22);
    assert_eq!(stream::default_cap_log(96_000_000), 22);
    assert_eq!(stream::default_cap_log(96_000_001), 21);
    // Exercise non-power-of-two lengths (just above a power of two, ~50% padding) across
    // default `prove_zk_lookup_packed` (`cap_log = 22`) and small caps (`cap_log = 2, 5`).
    for &(m, tv, threads) in &[(3usize, 2usize, 1usize), (17, 4, 2), (4100, 6, 4)] {
        let n = 1usize << tv;
        let mut x = rng(1200 + m as u64);
        let table: Vec<Fq4> = (0..n).map(|_| Fq4::from_u64(u64::from(x.next_u32() % 256))).collect();
        let mut keys = Vec::with_capacity(m);
        let mut mult = vec![0u64; n];
        for _ in 0..m {
            let t = x.next_u32() as usize % n;
            mult[t] += 1;
            let w = table[t].to_base_coeffs()[0].0 as u32;
            keys.push(t as u32 | (w << PACKED_VALUE_SHIFT));
        }
        let masks = ZkLookupMasks::sample(&mut x, m, n).unwrap();
        let wit = PackedLookupWitness { keys: &keys, key_overrides: &[], multiplicities: &mult };

        let mut tr_def = Transcript::new(b"cap-eq");
        let (p_def, c_def) = prove_zk_lookup_packed(&table, &wit, &masks, &mut tr_def, threads).unwrap();
        let end_def = tr_def.challenge_fq4(b"end");

        for cap in [2usize, 5, 21, 22] {
            let mut tr_c = Transcript::new(b"cap-eq");
            let (p_c, c_c) =
                prove_zk_lookup_packed_with_cap(&table, &wit, &masks, &mut tr_c, threads, cap).unwrap();
            assert_eq!(p_c, p_def, "m={m} cap={cap}: proof");
            assert_eq!(c_c, c_def, "m={m} cap={cap}: claims");
            assert_eq!(tr_c.challenge_fq4(b"end"), end_def);
        }
    }
}

#[test]
fn gkr_fused_stream_materialize_matches_unfused() {
    // Compare fused last-streamed-round materialization against separate materialization at every
    // round and final child opening across implicit levels 0..=4, odd/padded prefixes, overrides,
    // and multiple thread counts.
    for &(m, vars, cap_log, threads) in &[
        (37usize, 6usize, 2usize, 1usize),
        (515, 10, 4, 3),
        (4113, 13, 6, 4),
        (8205, 14, 8, 8),
    ] {
        let mut x = rng(1500 + m as u64);
        let keys: Vec<u32> = (0..m)
            .map(|_| {
                let k = x.next_u32() % (1 << PACKED_VALUE_SHIFT);
                let w = x.next_u32() % 256;
                k | (w << PACKED_VALUE_SHIFT)
            })
            .collect();
        let overrides = vec![(0usize, Fq4::from_u64(19)), (m / 2, Fq4::from_u64(7).inv())];
        let mut tr = Transcript::new(b"fuse-eq");
        let gamma = tr.challenge_fq4(b"gamma");
        let tree = stream::StreamTree::image(
            stream::ImageLeaves { keys: &keys, overrides: &overrides, gamma },
            vars,
            cap_log,
            threads,
        );
        for d in (cap_log + 1)..vars {
            let z: Vec<Fq4> = (0..d).map(|_| tr.challenge_fq4(b"z")).collect();
            let alpha = tr.challenge_fq4(b"alpha");
            let mut lp_fused = stream::LayerProver::new(&tree, &z, cap_log, threads);
            lp_fused.fuse = true;
            let mut lp_sep = stream::LayerProver::new(&tree, &z, cap_log, threads);
            lp_sep.fuse = false;

            // Compute initial sum `f(0) + f(1)` from `lp_sep` with `known_sum` bypassed by taking
            // `f_0 + f_1` from the reference polynomial or running with a fresh claim: run one
            // unfused probe with `z_probe` or recover initial claim from `lp_sep` at `z = 0`?
            // Easier: `f(0) + f(1)` at round 0 equals `P_parent + alpha * Q_parent` when `z` is
            // evaluated on the tree, or we can set `z[0] = Fq4::ZERO` in one case and also check
            // exact equality with true parent claim!
            let mut parent = Vec::with_capacity(1 << d);
            for idx in 0..(1 << d) {
                let level = vars - d - 1;
                let combine_sub = |first_leaf: usize, cnt: usize| -> Fraction {
                    let mut leaves = Vec::with_capacity(cnt);
                    for y in first_leaf..first_leaf + cnt {
                        let ov = overrides.iter().rfind(|&&(oy, _)| oy == y).map(|o| o.1);
                        let f = if y >= m {
                            Fraction::ZERO
                        } else if let Some(k) = ov {
                            Fraction { numerator: Fq4::ONE, denominator: gamma - k }
                        } else {
                            let (kx, kw) = unpack_key(keys[y]);
                            Fraction {
                                numerator: Fq4::ONE,
                                denominator: gamma - Fq4::from_u64(kx) - PACKED_ETA * Fq4::from_u64(kw),
                            }
                        };
                        leaves.push(f);
                    }
                    let mut cur = leaves;
                    while cur.len() > 1 {
                        cur = cur.as_chunks::<2>().0.iter().map(|c| c[0].combine(c[1])).collect();
                    }
                    cur[0]
                };
                let c0 = combine_sub((2 * idx) << level, 1 << level);
                let c1 = combine_sub((2 * idx + 1) << level, 1 << level);
                parent.push(c0.combine(c1));
            }
            let p_vals: Vec<Fq4> = parent.iter().map(|f| f.numerator).collect();
            let q_vals: Vec<Fq4> = parent.iter().map(|f| f.denominator).collect();
            let mut claim = mle_eval(&p_vals, &z).unwrap() + alpha * mle_eval(&q_vals, &z).unwrap();

            for round in 0..d {
                let f_fused = lp_fused.round(alpha, claim);
                let f_sep = lp_sep.round(alpha, claim);
                assert_eq!(f_fused, f_sep, "m={m} d={d} round={round}: round poly");
                assert_eq!(f_fused[0] + f_fused[1], claim, "m={m} d={d} round={round}: sum01");
                let r = tr.challenge_fq4(b"r");
                claim = eval_deg3_ext(&f_fused, r);
                lp_fused.bind(r);
                lp_sep.bind(r);
            }
            assert_eq!(lp_fused.values(), lp_sep.values(), "m={m} d={d}: values");
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn gkr_a64_modes_produce_identical_proofs_and_claims() {
    // Exercise every AArch64 GKR kernel mode (`Scalar`, `Ilp`, `Neon`) end-to-end across stored
    // levels, implicit levels 0..=5, `stream_round0_poly`, multi-round `stream_round`, fused
    // last-round materialization, overrides, non-power-of-two key counts, and multiple threads.
    for &(m, tv, cap_log, threads) in &[
        (37usize, 4usize, 2usize, 1usize),
        (521, 5, 3, 2),
        (2061, 6, 4, 4),
    ] {
        let n = 1usize << tv;
        let mut x = rng(1800 + m as u64);
        let table: Vec<Fq4> = (0..n)
            .map(|i| {
                if i == 0 {
                    Fq4::from_base_coeffs(
                        crate::field::F(crate::field::P - 1),
                        crate::field::F::ZERO,
                        crate::field::F::ZERO,
                        crate::field::F::ZERO,
                    )
                } else {
                    Fq4::from_u64(u64::from(x.next_u32() % 256))
                }
            })
            .collect();
        let mut keys = Vec::with_capacity(m);
        let mut overrides = Vec::new();
        let mut mult = vec![0u64; n];
        for y in 0..m {
            let t = if y % 9 == 0 { 0 } else { 1 + (x.next_u32() as usize % (n - 1)) };
            mult[t] += 1;
            if t == 0 {
                keys.push(0);
                overrides.push((y, Fq4::from_u64(0) + PACKED_ETA * table[0]));
            } else {
                let w = table[t].to_base_coeffs()[0].0 as u32;
                keys.push((t as u32) | (w << PACKED_VALUE_SHIFT));
            }
        }
        let masks = ZkLookupMasks::sample(&mut x, m, n).unwrap();
        let wit = PackedLookupWitness { keys: &keys, key_overrides: &overrides, multiplicities: &mult };

        let run_mode = |mode: stream::A64GkrMode| {
            stream::with_test_a64_mode(mode, || {
                let mut tr = Transcript::new(b"a64-mode-eq");
                let (p, c) =
                    prove_zk_lookup_packed_with_cap(&table, &wit, &masks, &mut tr, threads, cap_log)
                        .unwrap();
                let end = tr.challenge_fq4(b"end");
                (p, c, end)
            })
        };

        let (p_sc, c_sc, end_sc) = run_mode(stream::A64GkrMode::Scalar);
        let (p_ilp, c_ilp, end_ilp) = run_mode(stream::A64GkrMode::Ilp);
        let (p_neon, c_neon, end_neon) = run_mode(stream::A64GkrMode::Neon);

        assert_eq!(p_ilp, p_sc, "m={m} cap={cap_log}: ilp proof");
        assert_eq!(c_ilp, c_sc, "m={m} cap={cap_log}: ilp claims");
        assert_eq!(end_ilp, end_sc, "m={m} cap={cap_log}: ilp transcript");
        assert_eq!(p_neon, p_sc, "m={m} cap={cap_log}: neon proof");
        assert_eq!(c_neon, c_sc, "m={m} cap={cap_log}: neon claims");
        assert_eq!(end_neon, end_sc, "m={m} cap={cap_log}: neon transcript");

        let mut tr_v = Transcript::new(b"a64-mode-eq");
        let cv = verify_zk_lookup_with_eta(&table, m, &p_sc, &mut tr_v, Some(PACKED_ETA)).unwrap();
        assert_eq!(cv, c_sc, "m={m} cap={cap_log}: verifier claims");
    }
}

#[test]
fn gkr_capped_staging_buffers_match_unbounded_and_respect_cap() {
    // Exercise capped staging where `2 * len > (1 << cap_log)` (`b_cap < len`, `s1 < s2 < len`,
    // straddling `s1` within an `h` block, overrides in both staged and unstaged regions, and
    // multi-layer `LayerBufs` reuse without exceeding `len + b_cap`), plus `table_vars >= 8`
    // parallel streaming `table_root_streaming`.
    for &(m, tv, cap_log, threads) in &[
        (45usize, 4usize, 4usize, 1usize),
        (560, 8, 8, 3),
        (2816, 9, 10, 4),
    ] {
        let vars = m.next_power_of_two().trailing_zeros() as usize;
        let n = 1usize << tv;
        let mut x = rng(5100 + m as u64);
        let table: Vec<Fq4> = (0..n).map(|i| Fq4::from_u64((i * 7 % 256) as u64)).collect();
        let mut keys = Vec::with_capacity(m);
        let mut mult = vec![0u64; n];
        let mut unp_keys = Vec::with_capacity(m);
        let mut unp_vals = Vec::with_capacity(m);
        for y in 0..m {
            let t = (y * 13 + x.next_u32() as usize) % n;
            mult[t] += 1;
            let w = table[t].to_base_coeffs()[0].0 as u32;
            keys.push((t as u32) | (w << PACKED_VALUE_SHIFT));
            unp_keys.push(Fq4::from_u64(t as u64));
            unp_vals.push(table[t]);
        }
        // Override one key in the early staged prefix and one near the unstaged tail.
        let ov_pos = m - 3;
        let ov_t = 0usize;
        let (old_t, _) = unpack_key(keys[ov_pos]);
        mult[old_t as usize] -= 1;
        mult[ov_t] += 1;
        unp_keys[ov_pos] = Fq4::from_u64(ov_t as u64);
        unp_vals[ov_pos] = table[ov_t];
        let overrides = vec![(ov_pos, Fq4::from_u64(ov_t as u64) + PACKED_ETA * table[ov_t])];

        let masks = ZkLookupMasks::sample(&mut x, m, n).unwrap();
        let wit_packed = PackedLookupWitness {
            keys: &keys,
            key_overrides: &overrides,
            multiplicities: &mult,
        };
        let mult_fq4: Vec<Fq4> = mult.iter().map(|&c| Fq4::from_u64(c)).collect();
        let wit_ref = LookupWitness {
            keys: &unp_keys,
            values: &unp_vals,
            multiplicities: &mult_fq4,
        };

        let mut tr_cap = Transcript::new(b"cap-stage-eq");
        let (p_cap, c_cap) =
            prove_zk_lookup_packed_with_cap(&table, &wit_packed, &masks, &mut tr_cap, threads, cap_log)
                .unwrap();
        let end_cap = tr_cap.challenge_fq4(b"end");

        let mut tr_big = Transcript::new(b"cap-stage-eq");
        let (p_big, c_big) = prove_zk_lookup_packed_with_cap(
            &table,
            &wit_packed,
            &masks,
            &mut tr_big,
            threads,
            vars,
        )
        .unwrap();
        let end_big = tr_big.challenge_fq4(b"end");

        let mut tr_ref = Transcript::new(b"cap-stage-eq");
        let (p_ref, c_ref) =
            prove_zk_lookup_with_eta(&table, &wit_ref, &masks, &mut tr_ref, Some(PACKED_ETA))
                .unwrap();
        let end_ref = tr_ref.challenge_fq4(b"end");

        assert_eq!(p_cap, p_ref, "m={m} cap={cap_log}: proof vs ref");
        assert_eq!(c_cap, c_ref, "m={m} cap={cap_log}: claims vs ref");
        assert_eq!(end_cap, end_ref, "m={m} cap={cap_log}: transcript vs ref");
        assert_eq!(p_cap, p_big, "m={m} cap={cap_log}: proof vs uncapped");
        assert_eq!(c_cap, c_big, "m={m} cap={cap_log}: claims vs uncapped");
        assert_eq!(end_cap, end_big, "m={m} cap={cap_log}: transcript vs uncapped");

        // Verify `LayerBufs` total capacity across all layers stays bounded by `max_len + b_cap`
        // (and strictly below `2 * max_len` whenever `max_len > (1 << cap_log) * 2 / 3`).
        let mut tr_b = Transcript::new(b"cap-buf-bound");
        let gamma = tr_b.challenge_fq4(b"g");
        let tree = stream::StreamTree::image(
            stream::ImageLeaves { keys: &keys, overrides: &overrides, gamma },
            vars,
            cap_log,
            threads,
        );
        let cap_entries = 1usize << cap_log;
        let max_len = m.div_ceil(1usize << (vars - cap_log));
        let max_b = cap_entries.saturating_sub(max_len).max(max_len.div_ceil(2)).min(max_len);
        let ceiling = max_len + max_b;
        let mut bufs = stream::LayerBufs::default();
        for d in 1..vars {
            let mut z0: Vec<Fq4> = (0..d).map(|_| tr_b.challenge_fq4(b"z")).collect();
            let alpha = tr_b.challenge_fq4(b"a");
            // Set `z0[0] = 0` so `known_sum` is false on round 0 and all rounds run directly.
            z0[0] = Fq4::ZERO;
            let mut lp_u = stream::LayerProver::new(&tree, &z0, cap_log, threads);
            lp_u.fuse = false;
            let mut lp_f = stream::LayerProver::with_bufs(&tree, &z0, cap_log, threads, bufs);
            lp_f.fuse = true;
            let mut sum01 = Fq4::ZERO;
            for r_idx in 0..d {
                let fu = lp_u.round(alpha, sum01);
                if r_idx == 0 {
                    sum01 = fu[0] + fu[1];
                }
                let ff = lp_f.round(alpha, sum01);
                assert_eq!(ff, fu, "m={m} d={d} r={r_idx}: round");
                let (ca, cb) = lp_f.buf_capacities();
                assert!(
                    ca + cb <= ceiling,
                    "m={m} d={d} r={r_idx}: ca={ca} + cb={cb} > ceiling={ceiling} (max_len={max_len}, max_b={max_b})"
                );
                let r = tr_b.challenge_fq4(b"r");
                sum01 = eval_deg3_ext(&ff, r);
                lp_u.bind(r);
                lp_f.bind(r);
                let (ca2, cb2) = lp_f.buf_capacities();
                assert!(
                    ca2 + cb2 <= ceiling,
                    "m={m} d={d} r={r_idx} post-bind: ca={ca2} + cb={cb2} > ceiling={ceiling}"
                );
            }
            assert_eq!(lp_f.values(), lp_u.values(), "m={m} d={d}: values");
            bufs = lp_f.into_bufs();
        }
        let (final_ca, final_cb) = bufs.capacities();
        assert!(
            final_ca + final_cb < 2 * max_len,
            "m={m}: expected strictly < 2*max_len={}, got {}",
            2 * max_len,
            final_ca + final_cb
        );
    }
}

#[test]
fn gkr_table_mle_runs_matches_dense_reference() {
    let p_max = crate::field::P - 1;
    let top = Fq4::from_base_coeffs(
        crate::field::F(p_max),
        crate::field::F(p_max),
        crate::field::F(p_max),
        crate::field::F(p_max),
    );
    let mut tr = Transcript::new(b"mle-runs-test");

    let naive_mle = |values: &[Fq4], point: &[Fq4]| -> Fq4 {
        let mut weights = vec![Fq4::ONE];
        for &r in point.iter().rev() {
            let mut next = Vec::with_capacity(weights.len() * 2);
            for v in weights {
                next.push(v * (Fq4::ONE - r));
                next.push(v * r);
            }
            weights = next;
        }
        values.iter().zip(weights).fold(Fq4::ZERO, |acc, (&v, w)| acc + v * w)
    };

    // 1. Realistic 2^17 = 131,072 monotone 8-bit tone table (256 runs over 0..=255).
    {
        let ell = 17usize;
        let n = 1usize << ell;
        let mut table = Vec::with_capacity(n);
        for t in 0..n {
            // Non-uniform S-curve-like monotone mapping into 0..=255.
            let num = (t * 256) / n;
            table.push(Fq4::from_u64(num.min(255) as u64));
        }
        for mode in 0..3 {
            let point: Vec<Fq4> = (0..ell)
                .map(|i| match mode {
                    0 => if i % 2 == 0 { top } else { Fq4::ZERO },
                    1 => if i % 3 == 0 { Fq4::ONE } else { tr.challenge_fq4(b"p") },
                    _ => tr.challenge_fq4(b"p"),
                })
                .collect();
            let got_runs = mle_eval_runs(&table, &point).expect("256 runs <= MLE_MAX_RUNS");
            let got_pub = mle_eval(&table, &point).unwrap();
            let want = mle_eval_dense(&table, &point);
            assert_eq!(got_runs, want, "17-bit monotone table mode={mode}");
            assert_eq!(got_pub, want, "17-bit pub mle_eval mode={mode}");
            assert!(got_runs.is_canonical());
        }
    }

    // 2. Worst-case `P - 1` extension-field runs, zero gaps, constant, all-zero, non-power-of-two,
    //    and exact `MLE_MAX_RUNS` boundary (`511`, `512`, `513` runs).
    for ell in [0usize, 6, 10] {
        let cap = 1usize << ell;
        let point: Vec<Fq4> = (0..ell)
            .map(|i| if i == 0 { top } else { tr.challenge_fq4(b"pt") })
            .collect();
        for len in [0usize, 1, cap / 2, cap.saturating_sub(1), cap] {
            if len > cap {
                continue;
            }
            // All-zero, constant `top`, and alternating zero/ext runs.
            let all_zero = vec![Fq4::ZERO; len];
            assert_eq!(mle_eval(&all_zero, &point).unwrap(), naive_mle(&all_zero, &point));

            let all_top = vec![top; len];
            assert_eq!(mle_eval(&all_top, &point).unwrap(), naive_mle(&all_top, &point));

            let gapped: Vec<Fq4> = (0..len)
                .map(|i| match (i / 7) % 4 {
                    0 => Fq4::ZERO,
                    1 => top,
                    2 => Fq4::from_u64(255),
                    _ => PACKED_ETA * Fq4::from_u64(19),
                })
                .collect();
            let want = naive_mle(&gapped, &point);
            assert_eq!(mle_eval(&gapped, &point).unwrap(), want, "gapped ell={ell} len={len}");
            if len <= MLE_MAX_RUNS {
                assert_eq!(mle_eval_runs(&gapped, &point), Some(want));
            }
        }
    }

    // Boundary check at `MLE_MAX_RUNS - 1`, `MLE_MAX_RUNS`, and `MLE_MAX_RUNS + 1` runs.
    let ell = 11usize;
    let point: Vec<Fq4> = (0..ell).map(|_| tr.challenge_fq4(b"b")).collect();
    for num_runs in [MLE_MAX_RUNS - 1, MLE_MAX_RUNS, MLE_MAX_RUNS + 1] {
        let mut vec_runs = Vec::with_capacity(num_runs * 3);
        for r in 0..num_runs {
            let v = if r % 2 == 0 { Fq4::from_u64((r % 256) as u64) } else { top - Fq4::from_u64(r as u64) };
            vec_runs.extend([v, v, v]);
        }
        let want = naive_mle(&vec_runs, &point);
        let got_runs = mle_eval_runs(&vec_runs, &point);
        if num_runs <= MLE_MAX_RUNS {
            assert_eq!(got_runs, Some(want), "num_runs={num_runs} should use runs");
        } else {
            assert_eq!(got_runs, None, "num_runs={num_runs} should fall back");
        }
        assert_eq!(mle_eval(&vec_runs, &point).unwrap(), want, "mle_eval fallback num_runs={num_runs}");
    }
}





