use super::*;
use crate::bayer::BayerLimbLayout;
use crate::compress::{center_u8_digits, packed_as_flat_bytes, split_z_vec};
use crate::develop::{eval_mle_u32, DevelopSc1};
use crate::sumcheck_ext::{
    build_norm_slack_ring_i16, eq_table_ext, prove_masked_sc1_source, prove_masked_sc1_table_ext,
};
use zkd_dng_core::{
    develop, linear, BayerFrame, CfaPhase, CropRect, RedactionBox, SiteKind, ToneParams, TonePoint,
    DEFAULT_KERNEL_SHIFT, TONE_POINT_MAX,
};

const PHASES: [CfaPhase; 4] = [
    CfaPhase::Rggb,
    CfaPhase::Grbg,
    CfaPhase::Gbrg,
    CfaPhase::Bggr,
];

pub(super) fn descriptor(cfa: CfaPhase, kernel_shift: u8) -> DevDescriptor {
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
        kernel_shift,
        crop: None,
        redactions: Vec::new(),
        tone: ToneParams {
            exposure_ev_hundredths: 35,
            curve: vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 1_500, y: 1_250 },
                TonePoint { x: 5_000, y: 5_000 },
                TonePoint { x: 8_500, y: 8_850 },
                TonePoint {
                    x: TONE_POINT_MAX,
                    y: TONE_POINT_MAX,
                },
            ],
        },
        output_bits: 8,
    }
}

/// Descriptor with an even crop and two overlapping redaction boxes (black and the fill of a
/// mid-range table entry).
pub(super) fn edited_descriptor(cfa: CfaPhase, w: usize, h: usize) -> DevDescriptor {
    let mut d = descriptor(cfa, DEFAULT_KERNEL_SHIFT);
    let (cw, ch) = (w - 16, h - 16);
    d.crop = Some(CropRect {
        x: 6,
        y: 10,
        width: cw,
        height: ch,
    });
    let table = zkd_dng_core::Table::from_descriptor(&d).unwrap();
    let mid = table.entries[(table.hi - table.lo) as usize / 3];
    d.redactions = vec![
        RedactionBox {
            x: 3,
            y: 5,
            width: cw / 3,
            height: ch / 3,
            fill: [0, 0, 0],
        },
        RedactionBox {
            x: cw / 4,
            y: ch / 4,
            width: cw / 3,
            height: ch / 4,
            fill: [mid, 0, mid],
        },
    ];
    d
}

/// Lookup key `x + u w` of an image entry.
pub(super) fn image_key(x: u64, w: F) -> Fq4 {
    Fq4::from_u64(x).add(gkr_logup::PACKED_ETA.mul_f(w))
}

pub(super) fn frame(w: usize, h: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..w * h)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 97 {
                0 => 16_383,
                1 => 0,
                _ => (x % 16_384) as u16,
            }
        })
        .collect()
}

fn camera_for(w: usize, h: usize, desc: &DevDescriptor) -> (DevelopCamera, DevelopProfile) {
    let mut why = String::new();
    for kappa in 12..=16 {
        for kappa2 in 5..=8 {
            let cam = DevelopCamera::derived(w, h, kappa, kappa2, true);
            match DevelopProfile::for_descriptor(&cam, desc) {
                Ok(p) => return (cam, p),
                Err(e) => why = e,
            }
        }
    }
    panic!("no development profile for {w}x{h}: {why}");
}

#[test]
fn develop_relation_matches_dng_core() {
    let (w, h) = (64, 48);
    for (i, &cfa) in PHASES.iter().enumerate() {
        for desc in [descriptor(cfa, DEFAULT_KERNEL_SHIFT), edited_descriptor(cfa, w, h)] {
            let samples = frame(w, h, 11 + i as u64);
            let cam = DevelopCamera::derived(w, h, 12, 5, true);
            let op = DevelopOp::new(&desc, w, h, &cam.profile.params).unwrap();
            let (t, rem) = op.witness(&samples, 3).unwrap();
            let bf = BayerFrame {
                samples: &samples,
                width: w,
                height: h,
                cfa,
                bits: 14,
            };
            let lin = linear(&bf, &op.kernels).unwrap();
            let dev = develop(&bf, &desc).unwrap();
            assert_eq!(lin.data.len(), t.len());
            for oy in 0..op.out_h {
                for ox in 0..op.out_w {
                    for c in 0..3 {
                        let y = op.out_index(ox, oy, c);
                        let yr = 3 * (oy * op.out_w + ox) + c;
                        if op.box_at(ox, oy).is_none() {
                            assert_eq!(
                                i64::from(t[y]) + op.kernels.lo,
                                lin.data[yr],
                                "x_lin at {y}"
                            );
                        }
                        assert!(u64::from(rem[y]) < op.divisor());
                        let lhs = op.divisor() as i64 * i64::from(t[y]) + rem[y] as i64
                            - op.offset_at(ox, oy, c);
                        // (T b)_y recomputed from the linear image: D * x_lin + rem - S.
                        if op.box_at(ox, oy).is_none() {
                            let p = CfaPhase::pos(op.crop_y + oy, op.crop_x + ox);
                            let tb = op.divisor() as i64 * lin.data[yr] + rem[y] as i64
                                - op.kernels.offsets[p][c];
                            assert_eq!(lhs, tb);
                        } else {
                            assert_eq!(lhs, 0);
                        }
                    }
                }
            }
            assert_eq!(dev.len(), t.len());
            for oy in 0..op.out_h {
                for ox in 0..op.out_w {
                    for c in 0..3 {
                        let ty = t[op.out_index(ox, oy, c)];
                        assert!((ty as usize) < op.table_size());
                        assert_eq!(
                            op.table.entries[ty as usize],
                            dev[3 * (oy * op.out_w + ox) + c],
                            "table lookup reproduces develop() at ({ox}, {oy}, {c})"
                        );
                    }
                }
            }
        }
    }
}

/// The output order is a bijection onto `[0, M)`; with a width that is a multiple of 16 every
/// full MCU is 768 consecutive values (12 ring words), in raster pixel order with interleaved
/// channels, and MCUs follow in raster order.
#[test]
fn develop_output_order_is_mcu_major() {
    let cam = DevelopCamera::derived(80, 72, 12, 5, true);
    for (w, h) in [(80usize, 72usize), (64, 48), (38, 22), (16, 16), (50, 33)] {
        let mut d = descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
        d.crop = Some(CropRect { x: 0, y: 0, width: w, height: h });
        let op = DevelopOp::new(&d, 80, 72, &cam.profile.params).unwrap();
        let mut seen = vec![false; op.output_len()];
        for oy in 0..h {
            for ox in 0..w {
                for c in 0..3 {
                    let y = op.out_index(ox, oy, c);
                    assert!(!seen[y], "{w}x{h}: index {y} reused");
                    seen[y] = true;
                    if w % 16 == 0 && oy < h / 16 * 16 {
                        let mcu = (oy / 16) * (w / 16) + ox / 16;
                        assert_eq!(y, 768 * mcu + 48 * (oy % 16) + 3 * (ox % 16) + c);
                    }
                }
            }
        }
        assert!(seen.iter().all(|&b| b), "{w}x{h}: every index used");
    }
}

#[test]
fn develop_operator_tables_are_consistent() {
    let (w, h) = (64, 48);
    let desc = edited_descriptor(CfaPhase::Gbrg, w, h);
    let samples = frame(w, h, 5);
    let cam = DevelopCamera::derived(w, h, 12, 5, true);
    let pv = &cam.profile.params;
    let op = DevelopOp::new(&desc, w, h, pv).unwrap();
    // Limb placement follows the registered column-major layout.
    for s in [0usize, 31, 32, 33, 1000, w * h - 1] {
        let (ring, k) = op.sample_ring_pos(s);
        let (chunk, col) = BayerLimbLayout::ColumnMajorLoHi.witness_position(2 * s / D, pv.r);
        assert_eq!((ring, k), (chunk * pv.m + col, (2 * s) % D));
    }
    let f = op.pack_limbs(&samples).unwrap();
    assert!(op.pack_limbs_par(&samples, 3).unwrap() == f);
    let flat = packed_as_flat_bytes(&f);
    let (t, rem) = op.witness(&samples, 2).unwrap();
    let m_w = op.output_len();
    let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
    let ell_v =
        6 + pv.m.trailing_zeros() as usize + pv.r.next_power_of_two().trailing_zeros() as usize;
    let mut x = Shake256::new();
    x.absorb(b"develop-operator-test");
    let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut x)).collect();
    let sigma: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut x)).collect();
    let q = op.build_q_table(&rho, ell_v, 3);
    // sum_j q_j b_j = D t~(rho) + rem~(rho) - S'~(rho).
    let mut lhs = Fq4::ZERO;
    for (j, &qj) in q.iter().enumerate() {
        if j < flat.len() && flat[j] != 0 {
            lhs = lhs.add(qj.mul_f(F::from_u64(u64::from(flat[j]))));
        }
    }
    let s_eval = op.eval_offset(&rho, 2);
    let rhs = eval_mle_u32(&t, &rho)
        .mul_f(F::from_u64(op.divisor()))
        .add(eval_mle_u32(&rem, &rho))
        .sub(s_eval);
    assert_eq!(lhs, rhs);
    // Verifier evaluations agree with the prover's tables.
    let eq_s = eq_table_ext(&sigma);
    let mut q_at = Fq4::ZERO;
    for (j, &qj) in q.iter().enumerate() {
        q_at = q_at.add(qj.mul(eq_s[j]));
    }
    let (q_eval, s_eval2) = op.eval_q_and_offset(&rho, &sigma, 3);
    assert_eq!(q_eval, q_at);
    assert_eq!(s_eval2, s_eval);
    // The streaming SC1 reproduces the dense-table SC1 transcript and output.
    for threads in [1, 3] {
        let mask = UniSumMask4::sample_uniform(&mut Shake256Rng::from_seed(b"sc1-mask", &[1u8; 64]), ell_v);
        let link = Fq4::from_u64(12345);
        let mut tr_a = Transcript::new(b"sc1-eq");
        let a = prove_masked_sc1_table_ext(q.clone(), flat, &mask, link, &mut tr_a, threads);
        let mut tr_b = Transcript::new(b"sc1-eq");
        let mut src = DevelopSc1::new(&op, &f, &rho, ell_v, threads);
        let b = prove_masked_sc1_source(ell_v, &mut src, &mask, link, &mut tr_b);
        assert!(a.proof == b.proof && a.sigma == b.sigma && a.e_final == b.e_final && a.rho == b.rho);
        assert_eq!((a.q_t_eval, a.v_eval, a.mask_eval), (b.q_t_eval, b.v_eval, b.mask_eval));
        assert_eq!(tr_a.challenge_fq4(b"end"), tr_b.challenge_fq4(b"end"));
    }
}

#[test]
fn develop_rejects_inadmissible_descriptors() {
    let (w, h) = (64, 48);
    let cam = DevelopCamera::derived(w, h, 12, 5, true);
    let mut d = descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    d.crop = Some(CropRect {
        x: 1,
        y: 0,
        width: 16,
        height: 16,
    });
    assert!(
        DevelopOp::new(&d, w, h, &cam.profile.params).is_err(),
        "odd crop offset"
    );
    let mut d = descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    d.redactions = vec![RedactionBox {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
        fill: [255, 255, 255],
    }];
    let t = zkd_dng_core::Table::from_descriptor(&d).unwrap();
    if t.find_preimage(255).is_none() {
        assert!(matches!(
            DevelopOp::new(&d, w, h, &cam.profile.params),
            Err(DevelopError::UnrepresentableFill { .. })
        ));
    }
    assert!(DevelopOp::new(
        &descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT),
        4000,
        3000,
        &cam.profile.params
    )
    .is_err());
}

struct Case {
    profile: DevelopProfile,
    desc: DevDescriptor,
    samples: Vec<u16>,
    u_0: Vec<Rq>,
    seed: [u8; zk::SECRET_SEED_BYTES],
}

const BINDING: [u8; 64] = [7u8; 64];

fn case(w: usize, h: usize, desc: DevDescriptor, frame_seed: u64) -> Case {
    let (cam, profile) = camera_for(w, h, &desc);
    let op = profile.operator(&desc).unwrap();
    let samples = frame(w, h, frame_seed);
    let seed = [frame_seed as u8; zk::SECRET_SEED_BYTES];
    let (u_0, _) = cam.commit(&op, &samples, Some(&seed), 4).unwrap();
    Case {
        profile,
        desc,
        samples,
        u_0,
        seed,
    }
}

fn prove_case(c: &Case, tamper: Option<WitnessTamper<'_>>) -> Option<DevelopProof> {
    let mut rng = Shake256Rng::from_seed(b"develop-test-rng", &[3u8; 64]);
    prove_develop_inner(
        &c.profile, &BINDING, &c.u_0, &c.samples, &c.desc, &c.seed, &mut rng, 4, None, tamper,
    )
    .ok()
    .map(|(p, _)| p)
}

fn verifies(c: &Case, proof: &DevelopProof) -> bool {
    verify_develop(&c.profile, &BINDING, &c.u_0, &c.desc, proof, 4).0
}

fn honest_round_trip(c: &Case) -> DevelopProof {
    let proof = prove_case(c, None).expect("honest proof");
    assert!(
        verifies(c, &proof),
        "{}: honest proof verifies",
        c.profile.name
    );
    proof
}

fn rejects(c: &Case, tamper: WitnessTamper<'_>) -> bool {
    !prove_case(c, Some(tamper)).is_some_and(|p| verifies(c, &p))
}

fn negative_cases(c: &Case, proof: &DevelopProof) {
    let name = &c.profile.name;
    let n_t = c.profile.table_len;
    let d = 1u64 << c.profile.kernel_shift;
    // A wrong tone-table output for one pixel.
    let wrong_w = |w: &mut DevelopWitness| {
        let y = w.w1.len() / 2;
        w.w1[y] ^= 1;
    };
    assert!(rejects(c, &wrong_w), "{name}: wrong table output");
    // A wrong multiplicity (one count moved to another table entry).
    let wrong_m = |w: &mut DevelopWitness| {
        let a = w.mult.iter().position(|&m| m > 0).unwrap();
        w.mult[a] -= 1;
        let n = w.mult.len();
        w.mult[(a + 1) % n] += 1;
    };
    assert!(rejects(c, &wrong_m), "{name}: wrong multiplicity");
    // A linear value outside the table: the remainder moves by one, so the implicit key
    // t_y - 1/D is no table index; the prover uses that key in the lookup.
    let off_table = move |w: &mut DevelopWitness| {
        let y = w.rem.iter().position(|&r| u64::from(r) + 1 < d).unwrap();
        w.rem[y] += 1;
        let key = image_key(u64::from(w.t[y]), F::from_u64(u64::from(w.w1[y])))
            .sub(Fq4::from_u64(d).inv());
        w.key_overrides.push((y, key));
    };
    let _ = n_t;
    assert!(
        rejects(c, &off_table),
        "{name}: linear value outside the table"
    );
    // Committed image entry off its lookup value (the lookup keeps the table output).
    let shifted = |w: &mut DevelopWitness| {
        let y = w.w1.len() / 5;
        w.w1_shift.push((y, 1));
    };
    assert!(rejects(c, &shifted), "{name}: committed image differs from the lookup value");
    // A nonzero committed entry in the padding of `u_{w_1}` (beyond the M outputs), where the
    // lookup reads the padded leaf `0 / (1 - x_y - u w_y)`.
    let bc = c.profile.w1_config().unwrap();
    if D * bc.params.m * bc.params.r > c.profile.out_len {
        let m_out = c.profile.out_len;
        let pad = move |w: &mut DevelopWitness| w.w1_shift.push((m_out, 5));
        assert!(rejects(c, &pad), "{name}: nonzero padded image entry");
    }
    // Entries outside [0, 255] in both the commitment and the lookup key: `T[t] + 256` and
    // `-1`, each consistent between `u_{w_1}` and the lookup.
    for (frac, target) in [(7usize, Some(256i64)), (3, None)] {
        let out_of_range = move |w: &mut DevelopWitness| {
            let y = w.w1.len() / frac;
            let v = i64::from(w.w1[y]);
            let s = target.unwrap_or(-1 - v);
            w.w1_shift.push((y, s));
            let value = crate::rel::i64_to_f(v + s);
            w.key_overrides.push((y, image_key(u64::from(w.t[y]), value)));
        };
        assert!(rejects(c, &out_of_range), "{name}: image entry outside the byte range");
    }
    // One flipped remainder bit with the lookup keys kept.
    let flip = |w: &mut DevelopWitness| {
        let y = w.rem.len() / 3;
        w.rem[y] ^= 1 << 3;
    };
    assert!(rejects(c, &flip), "{name}: changed remainder bit");
    // Tampered GKR layers and roots.
    let mut p2 = proof.clone();
    p2.lookup.image[2].children[1] = p2.lookup.image[2].children[1].add(Fq4::ONE);
    assert!(!verifies(c, &p2), "{name}: tampered image layer");
    let mut p3 = proof.clone();
    let last = p3.lookup.table.len() - 1;
    p3.lookup.table[last].rounds[0][1] = p3.lookup.table[last].rounds[0][1].add(Fq4::ONE);
    assert!(!verifies(c, &p3), "{name}: tampered table round");
    let mut p4 = proof.clone();
    p4.lookup.roots[0] = p4.lookup.roots[0].add(Fq4::ONE);
    assert!(!verifies(c, &p4), "{name}: tampered root");
    // Delegated evaluation of q~(sigma): a wrong claimed value, a tampered round, a removed proof.
    if let Some(q) = &proof.scq {
        let mut p5 = proof.clone();
        p5.scq.as_mut().unwrap().q_val = q.q_val.add(Fq4::ONE);
        assert!(!verifies(c, &p5), "{name}: wrong q value");
        let mut p6 = proof.clone();
        p6.scq.as_mut().unwrap().rounds_m[0][0] = q.rounds_m[0][0].add(Fq4::ONE);
        assert!(!verifies(c, &p6), "{name}: tampered SC_m round");
        let mut p7 = proof.clone();
        p7.scq = None;
        assert!(!verifies(c, &p7), "{name}: missing delegated evaluation");
    }
    // Wrong descriptor at verification.
    let mut d2 = c.desc.clone();
    d2.wb_gains[1] += 1;
    assert!(
        !verify_develop(&c.profile, &BINDING, &c.u_0, &d2, proof, 4).0,
        "{name}: wrong descriptor"
    );
    let mut d3 = c.desc.clone();
    d3.tone.exposure_ev_hundredths += 5;
    assert!(
        !verify_develop(&c.profile, &BINDING, &c.u_0, &d3, proof, 4).0,
        "{name}: wrong tone curve"
    );
    // Proof for a frame other than the committed one, and a wrong capture binding.
    let other = case(
        c.profile.camera.width,
        c.profile.camera.height,
        c.desc.clone(),
        999,
    );
    assert!(
        !verify_develop(&c.profile, &BINDING, &other.u_0, &c.desc, proof, 4).0,
        "{name}: other frame"
    );
    assert!(
        !verify_develop(&c.profile, &[8u8; 64], &c.u_0, &c.desc, proof, 4).0,
        "{name}: binding"
    );
}

#[test]
fn develop_proof_64x48_all_phases() {
    for (i, &cfa) in PHASES.iter().enumerate() {
        let desc = if i % 2 == 0 {
            descriptor(cfa, DEFAULT_KERNEL_SHIFT)
        } else {
            edited_descriptor(cfa, 64, 48)
        };
        let c = case(64, 48, desc, 21 + i as u64);
        let proof = honest_round_trip(&c);
        if i < 2 {
            negative_cases(&c, &proof);
        }
    }
}

#[test]
fn develop_proof_256x192_all_phases() {
    for (i, &cfa) in PHASES.iter().enumerate() {
        let desc = if i < 2 {
            descriptor(cfa, DEFAULT_KERNEL_SHIFT)
        } else {
            edited_descriptor(cfa, 256, 192)
        };
        let c = case(256, 192, desc, 41 + i as u64);
        let proof = honest_round_trip(&c);
        if i == 3 {
            negative_cases(&c, &proof);
        }
    }
}

/// The ring-negacyclic first-fold JL (profile switch) proves and verifies; a proof under one
/// setting is rejected under the other.
#[test]
fn develop_proof_ring_jl_switch() {
    crate::fold::set_jl_tower(false);
    crate::fold::set_ring_jl_first_fold(true);
    let ring = case(64, 48, descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT), 51);
    crate::fold::set_ring_jl_first_fold(false);
    let dense = case(64, 48, descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT), 51);
    assert!(ring.profile.edit.schedule.levels[0].zk_config.as_ref().unwrap().jl_ring);
    let p = prove_case(&ring, None).expect("ring-JL proof");
    assert!(verifies(&ring, &p), "ring-JL proof verifies");
    assert!(!verify_develop(&dense.profile, &BINDING, &dense.u_0, &dense.desc, &p, 4).0);
    let q = prove_case(&dense, None).expect("dense proof");
    assert!(verifies(&dense, &q));
    assert!(!verify_develop(&ring.profile, &BINDING, &ring.u_0, &ring.desc, &q, 4).0);
}

#[test]
fn develop_proof_is_deterministic_and_sized() {
    let c = case(64, 48, descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT), 77);
    let p1 = prove_case(&c, None).unwrap();
    let p2 = prove_case(&c, None).unwrap();
    assert!(p1 == p2, "same seed, same proof");
    let mut rng = Shake256Rng::from_seed(b"develop-test-rng", &[4u8; 64]);
    let (p3, _) = prove_develop(
        &c.profile, &BINDING, &c.u_0, &c.samples, &c.desc, &c.seed, &mut rng, 4,
    )
    .unwrap();
    assert!(
        p1.lookup.roots != p3.lookup.roots,
        "padded roots change with the prover randomness"
    );
    assert!(verifies(&c, &p3));
    let (total, lookup, b) = p3.size(&c.profile);
    assert_eq!(total, lookup + b.total_bytes);
    assert_eq!(
        Some(lookup - p3.w1.serialized_bytes() - p3.scq.as_ref().map_or(0, |q| q.serialized_bytes())),
        gkr_logup::zk_lookup_proof_bytes(c.profile.out_len, c.profile.table_len)
    );
    assert!(c.profile.beta_0() > 0);
}

/// Development profiles with the developed-image commitment pass the Module-SIS gate, keep the
/// root norm within the camera's budget, and open `u_{w_1}` at the image point (small frames and
/// the registered 12 MP and 30 MP cameras at the default kernel shift).
#[test]
fn develop_profiles_with_image_commitment_pass_the_gate() {
    let mut cases: Vec<(DevelopCamera, DevelopProfile)> = vec![
        camera_for(64, 48, &descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT)),
        camera_for(256, 192, &edited_descriptor(CfaPhase::Gbrg, 256, 192)),
    ];
    for b in [
        crate::bayer::BayerCameraProfile::bayer_12mp_zk(),
        crate::bayer::BayerCameraProfile::bayer_30mp_zk(),
    ] {
        let cam = DevelopCamera::from_bayer(&b);
        let desc = descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
        let p = DevelopProfile::for_descriptor(&cam, &desc).expect("registered camera profile");
        assert!(p.beta_0() <= b.root_beta0_budget(), "{}: root norm within the camera budget", p.name);
        eprintln!(
            "develop_profile {} w0={} budget={} n0={} w1={:?}",
            p.name,
            p.beta_0(),
            b.root_beta0_budget(),
            ZkEditRootLayout::from_config(
                &cam.profile.params,
                p.edit.params_rem.as_ref(),
                p.edit.r_plane,
                p.edit.l_planes,
                &p.edit.root_cfg
            )
            .unwrap()
            .num_vars,
            p.w1_config().map(|b| (b.params.m, b.params.r, b.params.kappa, b.params.kappa2, b.kappa_d, b.split_base)),
        );
        cases.push((cam, p));
    }
    for (_, p) in &cases {
        assert!(crate::profile_builder::msis_gate_failures(&p.edit).is_empty(), "{}: gate", p.name);
        let weakest = p
            .edit
            .msis_instances()
            .into_iter()
            .filter_map(|i| {
                let e = crate::profile::estimate_msis_core_svp(
                    i.rank,
                    D,
                    crate::profile::msis_modulus_log2(),
                    i.l2_radius.log2(),
                    None,
                )?;
                Some((e.b, i.name, i.rank, i.l2_radius))
            })
            .min_by_key(|e| e.0);
        eprintln!("develop_msis {} weakest={weakest:?}", p.name);
        let (_, ell_w) = p.geometry().expect("geometry");
        let bc = p.w1_config().expect("image commitment");
        assert!(D * bc.params.m * bc.params.r >= p.out_len);
        assert!(
            6 + bc.params.m.trailing_zeros() as usize
                + bc.params.r.next_power_of_two().trailing_zeros() as usize
                <= ell_w
        );
        assert_eq!(p.edit.l_planes, p.kernel_shift as usize, "{}: remainder planes follow d", p.name);
    }
}

/// SHAKE256 digest of the full wire content of a development proof: the lookup scalars, then
/// the serialized compressed body.
fn proof_digest(c: &Case, proof: &DevelopProof) -> String {
    let mut xof = crate::xof::Shake256::new();
    xof.absorb(b"zkdrk-develop-proof-digest-v1");
    for s in proof.lookup.to_scalars() {
        xof.absorb(&s.to_bytes());
    }
    for e in proof.w1.u_w1.iter().chain(&proof.w1.v_w1) {
        for x in e.0 {
            xof.absorb(&x.0.to_le_bytes());
        }
    }
    xof.absorb(&proof.body.to_bytes(&c.profile.edit));
    if let Some(q) = &proof.scq {
        for v in [q.q_val, q.a_val, q.f_val] {
            xof.absorb(&v.to_bytes());
        }
        for r in q.rounds_s.iter().chain(&q.rounds_f).chain(&q.rounds_m).flatten() {
            xof.absorb(&r.to_bytes());
        }
    }
    let mut d = [0u8; 32];
    xof.squeeze(&mut d);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Fixed-seed proofs at 256 x 192 are byte-identical to pinned digests at every thread count.
#[test]
fn develop_proof_256x192_golden_digest() {
    const GOLDEN: [&str; 2] = [
        "f90b81607dcceeb2449da6e7bb6eb126d94cdf1e17601ba0ed4485f38516e98e",
        "ca9a29f828c993df6c2900f1856306a624197d6c4bf1fd448e7b7e05ff9ee172",
    ];
    let cases = [
        case(256, 192, descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT), 41),
        case(256, 192, edited_descriptor(CfaPhase::Gbrg, 256, 192), 43),
    ];
    let mut mismatches = 0usize;
    for (i, c) in cases.iter().enumerate() {
        for th in [1usize, 4, 16] {
            let mut rng = Shake256Rng::from_seed(b"develop-golden-rng", &[0x6Du8; 64]);
            let (proof, _) = prove_develop(
                &c.profile, &BINDING, &c.u_0, &c.samples, &c.desc, &c.seed, &mut rng, th,
            )
            .expect("honest proof");
            if th == 4 {
                assert!(verifies(c, &proof), "golden proof {i} verifies");
            }
            let hex = proof_digest(c, &proof);
            if hex != GOLDEN[i] {
                eprintln!(
                    "GOLDEN-MISMATCH develop_proof_256x192_golden_digest case={i} threads={th} expected={} actual={hex}",
                    GOLDEN[i]
                );
                mismatches += 1;
            }
        }
    }
    assert_eq!(mismatches, 0, "development proof digests changed");
}

/// The gathered sum-check weights equal the scattered ones (all phases, crop and redaction).
#[test]
fn q_samples_gather_matches_scatter() {
    let (w, h) = (96, 70);
    for (i, &cfa) in PHASES.iter().enumerate() {
        for desc in [descriptor(cfa, DEFAULT_KERNEL_SHIFT), edited_descriptor(cfa, w, h)] {
            let cam = DevelopCamera::derived(w, h, 12, 5, true);
            let op = DevelopOp::new(&desc, w, h, &cam.profile.params).unwrap();
            let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
            let mut x = Shake256::new();
            x.absorb(&[i as u8]);
            let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut x)).collect();
            let want = op.build_q_samples_scatter(&rho, 3);
            for th in [1, 5] {
                assert!(op.build_q_samples_gather(&rho, th) == want, "phase {i} threads {th}");
            }
            assert!(op.build_q_samples_gather_tiled(&rho, 4, 3, 7) == want, "phase {i} small tiles");
        }
    }
}

/// The tiled verifier evaluation equals the row-cached one (all phases, crop and redaction).
#[test]
fn eval_q_tiled_matches_rowcache() {
    let (w, h) = (96, 70);
    for (i, &cfa) in PHASES.iter().enumerate() {
        for desc in [descriptor(cfa, DEFAULT_KERNEL_SHIFT), edited_descriptor(cfa, w, h)] {
            let cam = DevelopCamera::derived(w, h, 12, 5, true);
            let pv = &cam.profile.params;
            let op = DevelopOp::new(&desc, w, h, pv).unwrap();
            let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
            let ell_v = 6
                + pv.m.trailing_zeros() as usize
                + pv.r.next_power_of_two().trailing_zeros() as usize;
            let mut x = Shake256::new();
            x.absorb(&[i as u8, 9]);
            let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut x)).collect();
            let sigma: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut x)).collect();
            let want = op.eval_q_and_offset_rowcache(&rho, &sigma, 3);
            assert!(op.eval_q_and_offset_tiled(&rho, &sigma, 4, 32, 512) == want, "phase {i}");
            assert!(op.eval_q_and_offset_tiled(&rho, &sigma, 3, 3, 7) == want, "phase {i} small");
        }
    }
}

/// The division-transducer offset evaluator equals the linear scan on random points for every
/// CFA phase, crops of several widths, and overlapping, border-touching and out-of-frame boxes.
#[test]
fn develop_offset_transducer_matches_linear_scan() {
    let (w, h) = (64, 48);
    let cam = DevelopCamera::derived(w, h, 12, 5, true);
    let pv = &cam.profile.params;
    let mut x = Shake256::new();
    x.absorb(b"develop-offset-transducer");
    for (i, &cfa) in PHASES.iter().enumerate() {
        let base = edited_descriptor(cfa, w, h);
        let fills = [base.redactions[0].fill, base.redactions[1].fill];
        let mut cases = vec![base.clone()];
        let mut d = base.clone();
        d.crop = None;
        d.redactions.clear();
        cases.push(d);
        let mut d = base.clone();
        d.crop = None;
        d.redactions = vec![
            RedactionBox { x: 0, y: 0, width: w, height: 3, fill: fills[1] },
            RedactionBox { x: w - 5, y: 7, width: 40, height: 100, fill: fills[0] },
            RedactionBox { x: 10, y: 20, width: 1, height: 1, fill: fills[1] },
            RedactionBox { x: 9, y: 19, width: 5, height: 5, fill: fills[0] },
            RedactionBox { x: 70, y: 60, width: 5, height: 5, fill: fills[0] },
        ];
        cases.push(d);
        let mut d = base.clone();
        d.crop = Some(CropRect { x: 2 * i, y: 4, width: 38, height: 22 });
        cases.push(d);
        for d in &cases {
            let op = DevelopOp::new(d, w, h, pv).unwrap();
            let ell_w = op.output_len().next_power_of_two().trailing_zeros() as usize;
            for extra in [0, 2] {
                let rho: Vec<Fq4> = (0..ell_w + extra).map(|_| Fq4::sample_uniform(&mut x)).collect();
                assert_eq!(op.eval_offset(&rho, 1), op.eval_offset_linear(&rho, 2), "{cfa:?} {:?}", d.crop);
            }
        }
    }
}

/// `DevelopCamera::commit` (parallel limb packing, CRT2 inner commitments, outer commitment and
/// optional zero-knowledge blinding) produces the exact `(u_0, t)` of `op.pack_limbs` plus
/// `greyhound::commit_with_threads` at 1 and 16 threads on a small frame and the registered 12 MP
/// and 30 MP camera profiles.
#[test]
fn develop_camera_commit_matches_commit_with_threads() {
    let desc = descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    let seed = [0x5Au8; zk::SECRET_SEED_BYTES];

    let small_plain = DevelopCamera::derived(64, 48, 12, 5, false);
    let small_samples = frame(64, 48, 0x1234);
    let small_op = DevelopOp::new(&desc, 64, 48, &small_plain.profile.params).unwrap();
    let f_plain = small_op.pack_limbs(&small_samples).unwrap();
    let (want_u_plain, want_t_plain) =
        greyhound::commit_with_threads(&small_plain.profile.params, &f_plain, 4);
    for th in [1usize, 16] {
        let (u, t) = small_plain.commit(&small_op, &small_samples, None, th).unwrap();
        assert!(u == want_u_plain && t == want_t_plain, "small non-ZK threads={th}");
    }

    let cameras = [
        ("small_zk", DevelopCamera::derived(64, 48, 12, 5, true)),
        ("12mp_zk", DevelopCamera::from_bayer(&crate::bayer::BayerCameraProfile::bayer_12mp_zk())),
        ("30mp_zk", DevelopCamera::from_bayer(&crate::bayer::BayerCameraProfile::bayer_30mp_zk())),
    ];
    for (idx, (label, cam)) in cameras.iter().enumerate() {
        let samples = frame(cam.width, cam.height, 0xBEEF_0000 + idx as u64);
        let op = DevelopOp::new(&desc, cam.width, cam.height, &cam.profile.params).unwrap();
        let pv = &cam.profile.params;
        let f_ref = op.pack_limbs(&samples).unwrap();
        let (mut want_u, want_t) = greyhound::commit_with_threads(pv, &f_ref, 16);
        let sb = cam.profile.seed_b_blind.expect("ZK camera seed_b_blind");
        let r_cam = zk::sample_cam_blinding(&seed, cam.profile.blind_cols());
        let ub = commit_i16_256_par(&sb, pv.kappa2, &r_cam, 16);
        for (dst, b) in want_u.iter_mut().zip(ub.iter()) {
            *dst = dst.add(b);
        }
        for th in [1usize, 16] {
            let (u, t) = cam.commit(&op, &samples, Some(&seed), th).unwrap();
            assert!(u == want_u, "{label} threads={th}: outer commitment mismatch");
            assert!(t == want_t, "{label} threads={th}: inner commitments mismatch");
        }
    }
}

/// Parallel `ParWitnessBuf`, `build_norm_slack_ring_i16_par`, and `commit_blinded_ntt_256_batch_par`
/// match the scalar reference helpers bit for bit across random, boundary (`P - 1`, `i16::MIN`,
/// `i16::MAX`), odd-tail, and invalid-input cases at 1, 4 and 16 threads.
#[test]
fn par_root_witness_and_stage1_batch_match_reference() {
    use crate::field::P;

    let mut x = 0x7F4A_7C15_9E37_79B9u64;
    let mut next_u64 = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };

    // Include random rings, all-zero rings, and worst-case all-(P - 1) rings; odd r = 37.
    let kappa = 6usize;
    let r = 37usize;
    let t: Vec<Vec<Rq>> = (0..r)
        .map(|i| {
            (0..kappa)
                .map(|j| {
                    if i == 0 && j == 0 {
                        Rq([F::ZERO; D])
                    } else if i + 1 == r && j + 1 == kappa {
                        Rq([F(P - 1); D])
                    } else {
                        Rq(std::array::from_fn(|_| F(next_u64() % P)))
                    }
                })
                .collect()
        })
        .collect();
    let want_t_c = center_u8_digits(&t).unwrap();

    let split_base = 2048i64;
    let max_z = split_base * i64::from(i16::MAX) + ((split_base - 1) / 2);
    let min_z = split_base * i64::from(i16::MIN) - (split_base / 2);
    let m_z = 517usize;
    let z: Vec<[i64; D]> = (0..m_z)
        .map(|j| {
            if j == 0 {
                [max_z; D]
            } else if j == 1 {
                [min_z; D]
            } else {
                std::array::from_fn(|_| ((next_u64() % 2_000_001) as i64) - 1_000_000)
            }
        })
        .collect();
    let (want_z0, want_z1) = split_z_vec(&z, split_base).unwrap();

    // Large slice (> 4096 rings) with i16::MIN and i16::MAX to exercise multi-chunk L2 norm sum.
    let mid_len = 5_003usize;
    let mid: Vec<[i16; D]> = (0..mid_len)
        .map(|j| match j {
            0 => [i16::MIN; D],
            1 => [i16::MAX; D],
            _ => std::array::from_fn(|_| next_u64() as i16),
        })
        .collect();

    let mut want_body = Vec::new();
    want_body.extend_from_slice(&want_t_c);
    want_body.extend_from_slice(&mid);
    want_body.extend_from_slice(&want_z0);
    want_body.extend_from_slice(&want_z1);
    let beta = 20_000_000u64;
    let want_slack = build_norm_slack_ring_i16(&want_body, beta).unwrap();

    for th in [1usize, 4, 16] {
        let mut buf = e2e::ParWitnessBuf::with_len(want_body.len() + 1);
        buf.write_centered_u8_digits(&t, th).unwrap();
        buf.write_slice(&mid, th);
        buf.write_split_z(&z, split_base, th).unwrap();
        let si = buf.reserve_zero_slots(1);
        let mut got = buf.finish();
        got[si] = e2e::build_norm_slack_ring_i16_par(&got[..si], beta, th).unwrap();
        assert_eq!(&got[..si], want_body.as_slice(), "witness body mismatch at threads={th}");
        assert_eq!(got[si], want_slack, "norm slack mismatch at threads={th}");
        assert!(e2e::build_norm_slack_ring_i16_par(&got[..si], 1, th).is_none());
    }

    // Rejection of ragged/non-canonical `t` and out-of-range `z`.
    let mut bad_t = t.clone();
    bad_t[r / 2][kappa / 2].0[D - 1] = F(P);
    let mut buf = e2e::ParWitnessBuf::with_len(want_t_c.len());
    assert!(buf.write_centered_u8_digits(&bad_t, 4).is_none());
    let mut bad_z = z.clone();
    bad_z[m_z / 2][0] = max_z + 1;
    let mut buf = e2e::ParWitnessBuf::with_len(2 * m_z);
    assert!(buf.write_split_z(&bad_z, split_base, 4).is_none());

    // Batched Stage-1 commitments vs individual `commit_i16_256_ntt_par` across varied shapes.
    let s1 = [0x11u8; 32];
    let s2 = [0x22u8; 32];
    let s3 = [0x33u8; 32];
    let s4 = [0x44u8; 32];
    let r_short: Vec<[i16; D]> = (0..69).map(|_| std::array::from_fn(|_| (next_u64() % 9) as i16 - 4)).collect();
    let w_odd: Vec<[i16; D]> = (0..613).map(|i| if i == 0 { [i16::MIN + 1; D] } else { [i16::MAX; D] }).collect();
    let jobs = [
        e2e::BlindedNttCommitJob { seed: &s1, seed_blind: &s2, rows: 6, w_hat: &mid[..1027], r_blind: &r_short },
        e2e::BlindedNttCommitJob { seed: &s3, seed_blind: &s4, rows: 6, w_hat: &w_odd, r_blind: &r_short[..17] },
        e2e::BlindedNttCommitJob { seed: &s2, seed_blind: &s1, rows: 5, w_hat: &[], r_blind: &r_short },
    ];
    let want_batch: Vec<Vec<Rq>> = jobs
        .iter()
        .map(|j| {
            let mut u = commit_i16_256_ntt_par(j.seed, j.rows, j.w_hat, 1);
            let ub = commit_i16_256_ntt_par(j.seed_blind, j.rows, j.r_blind, 1);
            for (d, b) in u.iter_mut().zip(ub.iter()) {
                *d = d.add(b);
            }
            u
        })
        .collect();
    for th in [1usize, 4, 16] {
        assert!(e2e::commit_blinded_ntt_256_batch_par(&jobs, th) == want_batch, "batch threads={th}");
    }
}
