//! Hop 1 proofs: the development relation and the uplink DCT in one relation sharing the byte
//! commitment `u_{w_1}`.

use super::tests::{descriptor, edited_descriptor, frame};
use super::*;
use crate::dct_proof::{DctSc1Source, MCU_BLK_VARS};
use crate::sumcheck_ext::prove_masked_sc1_table_ext;
use zkd_dng_core::{BayerFrame, CfaPhase, DEFAULT_KERNEL_SHIFT};
use zkd_jpeg_core::MCU_INPUT_LEN;

const BINDING: [u8; 64] = [9u8; 64];

struct Hop1Case {
    profile: DevelopProfile,
    desc: DevDescriptor,
    dct: DctDesc,
    samples: Vec<u16>,
    rgb: Vec<u8>,
    u_0: Vec<Rq>,
    seed: [u8; zk::SECRET_SEED_BYTES],
    out_seed: [u8; zk::SECRET_SEED_BYTES],
    out: HopCommitment,
}

/// Interleaved raster bytes as MCU-major bytes (inverse of `mcu_major_to_raster`).
fn raster_to_mcu_major(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; rgb.len()];
    let mcu_cols = width / 16;
    for (y, row) in rgb.chunks(3 * width).enumerate().take(height) {
        let (mr, py) = (y / 16, y % 16);
        for mc in 0..mcu_cols {
            let dst = MCU_INPUT_LEN * (mr * mcu_cols + mc) + 48 * py;
            out[dst..dst + 48].copy_from_slice(&row[48 * mc..48 * mc + 48]);
        }
    }
    out
}

fn output_commit(p: &DevelopProfile, dct: &DctDesc, rgb: &[u8], seed: &[u8; zk::SECRET_SEED_BYTES]) -> HopCommitment {
    let op = p.dct_operator(dct).expect("DCT operator");
    let (c, _) = op.encode_with_remainders(rgb).expect("DCT");
    p.dct.as_ref().unwrap().out_commit.commit(&c, Some(seed), 4).expect("output commitment")
}

fn hop1_case(w: usize, h: usize, desc: DevDescriptor, quality: u8, frame_seed: u64) -> Hop1Case {
    let probe = DevelopCamera::derived(w, h, 12, 5, true);
    let op0 = DevelopOp::new(&desc, w, h, &probe.profile.params).unwrap();
    let dct = DctDesc::from_quality(op0.out_w, op0.out_h, quality).unwrap();
    let mut found = None;
    let mut why = String::new();
    'outer: for kappa in 12..=16 {
        for kappa2 in 5..=8 {
            let cam = DevelopCamera::derived(w, h, kappa, kappa2, true);
            match DevelopProfile::for_descriptors(&cam, &desc, &dct) {
                Ok(p) => {
                    found = Some((cam, p));
                    break 'outer;
                }
                Err(e) => why = e,
            }
        }
    }
    let (cam, profile) = found.unwrap_or_else(|| panic!("no Hop 1 profile for {w}x{h}: {why}"));
    let op = profile.operator(&desc).unwrap();
    let samples = frame(w, h, frame_seed);
    let seed = [frame_seed as u8; zk::SECRET_SEED_BYTES];
    let out_seed = [frame_seed as u8 ^ 0x5A; zk::SECRET_SEED_BYTES];
    let (u_0, _) = cam.commit(&op, &samples, Some(&seed), 4).unwrap();
    let bf = BayerFrame { samples: &samples, width: w, height: h, cfa: desc.cfa, bits: 14 };
    let rgb = zkd_dng_core::develop(&bf, &desc).unwrap();
    let out = output_commit(&profile, &dct, &rgb, &out_seed);
    Hop1Case { profile, desc, dct, samples, rgb, u_0, seed, out_seed, out }
}

fn prove(c: &Hop1Case, out: &HopCommitment, tamper: Option<WitnessTamper<'_>>, threads: usize) -> Option<DevelopProof> {
    let mut rng = Shake256Rng::from_seed(b"hop1-test-rng", &[5u8; 64]);
    let inputs = Hop1DctInputs { desc: &c.dct, out, out_blind_seed: &c.out_seed };
    prove_develop_inner(
        &c.profile, &BINDING, &c.u_0, &c.samples, &c.desc, &c.seed, &mut rng, threads, Some(inputs), tamper,
    )
    .ok()
    .map(|(p, _)| p)
}

fn verifies(c: &Hop1Case, u_1: &[Rq], proof: &DevelopProof) -> bool {
    verify_hop1(&c.profile, &BINDING, &c.u_0, &c.desc, &c.dct, u_1, proof, 4, None).0
}

/// The succinct MCU-major evaluation of the DCT weights equals the dense table's multilinear
/// extension (padded point lengths, partial MCU counts).
#[test]
fn dct_eval_q_mcu_major_matches_table() {
    let mut rng = Shake256Rng::from_seed(b"hop1-eval-q", &[1u8; 64]);
    for (w, h) in [(16usize, 16usize), (64, 48), (80, 32), (48, 112)] {
        let dct = DctDesc::from_quality(w, h, 75).unwrap();
        let out = HopCommitProfile::derive(w, h, true).unwrap();
        let op = DctOp::with_output(&dct, &out).unwrap();
        let n = op.num_mcus * MCU_INPUT_LEN;
        for extra in 0..3 {
            let ell = n.next_power_of_two().trailing_zeros() as usize + extra;
            let rho_mcu: Vec<Fq4> = (0..op.ell_mcu).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let rho_blk: Vec<Fq4> = (0..MCU_BLK_VARS).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let sigma: Vec<Fq4> = (0..ell).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let q = op.build_q_table_mcu_major(&rho_mcu, &rho_blk, ell);
            let eq = eq_table_ext(&sigma);
            let dense = q.iter().zip(&eq).fold(Fq4::ZERO, |a, (&x, &e)| a.add(x.mul(e)));
            assert_eq!(op.eval_q_at_mcu_major(&rho_mcu, &rho_blk, &sigma), dense, "{w}x{h} ell {ell}");
        }
    }
}

/// The streaming DCT `SC1` prover produces the same proof, point and finals as the dense table
/// prover.
#[test]
fn dct_sc1_source_matches_table_prover() {
    let mut rng = Shake256Rng::from_seed(b"hop1-sc1-source", &[2u8; 64]);
    for (w, h, pad) in [(64usize, 48usize, 0usize), (48, 32, 700), (96, 16, 64)] {
        let dct = DctDesc::from_quality(w, h, 85).unwrap();
        let out = HopCommitProfile::derive(w, h, true).unwrap();
        let op = DctOp::with_output(&dct, &out).unwrap();
        let n = op.num_mcus * MCU_INPUT_LEN;
        let bytes: Vec<u8> = (0..n + pad).map(|i| (i * 37 % 251) as u8).collect();
        let ell = bytes.len().next_power_of_two().trailing_zeros() as usize;
        let rho_mcu: Vec<Fq4> = (0..op.ell_mcu).map(|_| sample_fq4_from_rng(&mut rng)).collect();
        let rho_blk: Vec<Fq4> = (0..MCU_BLK_VARS).map(|_| sample_fq4_from_rng(&mut rng)).collect();
        let mask = UniSumMask4::sample_uniform(&mut rng, ell);
        let delta = sample_fq4_from_rng(&mut rng);
        let mut t1 = Transcript::new(b"hop1-sc1-eq");
        let mut t2 = Transcript::new(b"hop1-sc1-eq");
        let q = op.build_q_table_mcu_major(&rho_mcu, &rho_blk, ell);
        let mut padded = bytes.clone();
        padded.resize(1 << ell, 0);
        let a = prove_masked_sc1_table_ext(q, &padded, &mask, delta, &mut t1, 3);
        let mut src = DctSc1Source::new(&op, &bytes, &rho_mcu, &rho_blk, ell, 3);
        let b = prove_masked_sc1_source(ell, &mut src, &mask, delta, &mut t2);
        assert!(a.proof == b.proof, "{w}x{h}: same rounds");
        assert_eq!(a.sigma, b.sigma);
        assert_eq!((a.q_t_eval, a.v_eval, a.e_final), (b.q_t_eval, b.v_eval, b.e_final));
        assert_eq!(b.q_t_eval, op.eval_q_at_mcu_major(&rho_mcu, &rho_blk, &b.sigma));
    }
}

fn hop1_negative_cases(c: &Hop1Case, proof: &DevelopProof) {
    let name = &c.profile.name;
    let (w1, h1) = (c.dct.width, c.dct.height);
    // A DCT input that differs from the committed developed image in one byte, with an output
    // commitment to the DCT of that input: the DCT block is consistent for the forged input, the
    // lookup for the committed image.
    let mcu = raster_to_mcu_major(&c.rgb, w1, h1);
    for pos in [mcu.len() / 3, 5] {
        let mut forged = mcu.clone();
        forged[pos] = forged[pos].wrapping_add(97);
        let raster = crate::hop1_dct::mcu_major_to_raster(&forged, w1, h1);
        let out_f = output_commit(&c.profile, &c.dct, &raster, &c.out_seed);
        let fz = forged.clone();
        let tamper = move |wt: &mut DevelopWitness| wt.dct_input = Some(fz.clone());
        let p = prove(c, &out_f, Some(&tamper), 4);
        assert!(
            !p.is_some_and(|p| verifies(c, &out_f.u, &p)),
            "{name}: DCT input differs from the committed image at {pos}"
        );
    }
    // The development witness changed (one table output) while the DCT keeps the honest image.
    let wrong_w = |wt: &mut DevelopWitness| {
        let y = wt.w1.len() / 2;
        wt.dct_input = Some(wt.w1.clone());
        wt.w1[y] ^= 1;
    };
    assert!(!prove(c, &c.out, Some(&wrong_w), 4).is_some_and(|p| verifies(c, &c.out.u, &p)), "{name}: lookup image differs");
    // Wrong output commitment at verification (DCT of another image).
    let mut other = c.rgb.clone();
    other[7] ^= 0x40;
    let out_o = output_commit(&c.profile, &c.dct, &other, &c.out_seed);
    if out_o.u != c.out.u {
        assert!(!verifies(c, &out_o.u, proof), "{name}: other output commitment");
    }
    // Wrong quantization tables at verification (same plane count).
    let other_q = (50..=98u8)
        .filter_map(|q| DctDesc::from_quality(w1, h1, q).ok())
        .find(|d| d.qtables != c.dct.qtables && d.rem_planes().ok() == c.dct.rem_planes().ok())
        .expect("other tables with the same plane count");
    assert!(
        !verify_hop1(&c.profile, &BINDING, &c.u_0, &c.desc, &other_q, &c.out.u, proof, 4, None).0,
        "{name}: other quantization tables"
    );
    // Tampered DCT block fields.
    let mut p1 = proof.clone();
    p1.dct.as_mut().unwrap().sc1.round_polys[1][0] = p1.dct.as_ref().unwrap().sc1.round_polys[1][0].add(Fq4::ONE);
    assert!(!verifies(c, &c.out.u, &p1), "{name}: DCT SC1 round");
    let mut p2 = proof.clone();
    p2.dct.as_mut().unwrap().sc2.s_rem_hat = p2.dct.as_ref().unwrap().sc2.s_rem_hat.add(Fq4::ONE);
    assert!(!verifies(c, &c.out.u, &p2), "{name}: SC2 claim");
    let mut p2a = proof.clone();
    p2a.dct.as_mut().unwrap().nu.z_nu[0] = p2a.dct.as_ref().unwrap().nu.z_nu[0].add(Fq4::ONE);
    assert!(!verifies(c, &c.out.u, &p2a), "{name}: SC2 nu out binding");
    let mut p2b = proof.clone();
    let rem_idx = crate::hop2::HOP_COEFF_PLANES;
    p2b.dct.as_mut().unwrap().nu.z_nu[rem_idx] =
        p2b.dct.as_ref().unwrap().nu.z_nu[rem_idx].add(Fq4::ONE);
    assert!(!verifies(c, &c.out.u, &p2b), "{name}: SC2 nu rem binding");
    let mut p3 = proof.clone();
    p3.dct.as_mut().unwrap().v_w1[0].0[0] = p3.dct.as_ref().unwrap().v_w1[0].0[0].add(F::ONE);
    assert!(!verifies(c, &c.out.u, &p3), "{name}: second partial-evaluation commitment");
    // The DCT block removed, and the development-only verifier on a Hop 1 proof.
    let mut p4 = proof.clone();
    p4.dct = None;
    assert!(!verifies(c, &c.out.u, &p4), "{name}: missing DCT block");
    assert!(!verify_develop(&c.profile, &BINDING, &c.u_0, &c.desc, proof, 4).0, "{name}: development verifier");
}

#[test]
fn hop1_proof_64x48_and_crop() {
    let cases = [
        hop1_case(64, 48, descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT), 75, 21),
        hop1_case(112, 80, edited_descriptor(CfaPhase::Grbg, 112, 80), 90, 23),
    ];
    for c in &cases {
        let p = prove(c, &c.out, None, 4).expect("honest Hop 1 proof");
        assert!(verifies(c, &c.out.u, &p), "{}: honest proof verifies", c.profile.name);
        let (total, header, b) = p.size(&c.profile);
        assert_eq!(total, header + b.total_bytes);
        eprintln!(
            "hop1_case {} n0={} w0={} seg={:?} bytes={total}",
            c.profile.name,
            c.profile.edit.root_cfg.zk_cfg.as_ref().unwrap().dct.map(|_| 0).unwrap_or(0)
                + ZkEditRootLayout::from_config(
                    &c.profile.camera.profile.params,
                    c.profile.edit.params_rem.as_ref(),
                    c.profile.edit.r_plane,
                    c.profile.edit.l_planes,
                    &c.profile.edit.root_cfg
                )
                .unwrap()
                .num_vars,
            c.profile.beta_0(),
            c.profile.dct_config().unwrap().seg_beta,
        );
        hop1_negative_cases(c, &p);
    }
}

/// Same seed, same proof at 1, 4 and 16 threads, and the digest of the full wire content.
#[test]
fn hop1_proof_256x192_golden_digest() {
    const GOLDEN: &str = "769c7273831f28cd8943463a8320d52e5acaa5d01eacd7c80626df5d737654a7";
    let c = hop1_case(256, 192, descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT), 75, 41);
    let mut digests = Vec::new();
    for th in [1usize, 4, 16] {
        let mut rng = Shake256Rng::from_seed(b"hop1-golden-rng", &[0x6Du8; 64]);
        let inputs = Hop1DctInputs { desc: &c.dct, out: &c.out, out_blind_seed: &c.out_seed };
        let (p, _) = prove_hop1(&c.profile, &BINDING, &c.u_0, &c.samples, &c.desc, inputs, &c.seed, &mut rng, th)
            .expect("honest Hop 1 proof");
        if th == 4 {
            assert!(verifies(&c, &c.out.u, &p));
        }
        let bytes = crate::multihop::encode_develop(&p).expect("encoding");
        let mut xof = crate::xof::Shake256::new();
        xof.absorb(b"zkdrk-hop1-proof-digest-v1");
        xof.absorb(&bytes);
        let mut d = [0u8; 32];
        xof.squeeze(&mut d);
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        eprintln!("hop1_golden threads={th} digest={hex}");
        digests.push(hex);
    }
    assert!(digests.iter().all(|d| *d == digests[0]), "thread-count independence");
    assert_eq!(digests[0], GOLDEN, "Hop 1 proof digest changed");
}

/// Hop 1 profiles of the registered 12 MP and 30 MP cameras (developed image cropped to whole
/// MCUs, Q75 at `k = 16`): every Module-SIS instance passes the gate and the camera segment stays
/// within the camera's budget.
#[test]
fn hop1_profiles_pass_the_gate() {
    for b in [
        crate::bayer::BayerCameraProfile::bayer_12mp_zk(),
        crate::bayer::BayerCameraProfile::bayer_30mp_zk(),
    ] {
        let cam = DevelopCamera::from_bayer(&b);
        let mut desc = descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
        let (w1, h1) = (b.width / 16 * 16, b.height / 16 * 16);
        desc.crop = Some(zkd_dng_core::CropRect { x: 0, y: 0, width: w1, height: h1 });
        let dct = DctDesc::from_quality(w1, h1, 75).unwrap();
        let p = DevelopProfile::for_descriptors(&cam, &desc, &dct).expect("registered Hop 1 profile");
        let dc = p.dct_config().unwrap();
        assert!(dc.seg_beta[0] <= b.root_beta0_budget(), "{}: camera segment within the budget", p.name);
        assert!(crate::profile_builder::msis_gate_failures(&p.edit).is_empty(), "{}: gate", p.name);
        let lay = ZkEditRootLayout::from_config(
            &cam.profile.params,
            p.edit.params_rem.as_ref(),
            p.edit.r_plane,
            p.edit.l_planes,
            &p.edit.root_cfg,
        )
        .unwrap();
        let mut inst: Vec<(usize, String, usize, f64)> = p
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
            .collect();
        inst.sort_by_key(|e| e.0);
        let s = &p.edit.schedule;
        eprintln!(
            "hop1_profile {} n0={} w0={} seg={:?} budget={} ell_norm_0={} dct=(kappa_dout {}, rem {:?} {}x{} l {}, kappa_drem {}, kappa_alg {}) arities={:?} ranks={:?} term=({}, {})",
            p.name,
            lay.num_vars,
            p.beta_0(),
            dc.seg_beta,
            b.root_beta0_budget(),
            lay.ell_norm_0,
            dc.kappa_dout,
            (dc.rem.kappa, dc.rem.kappa2),
            dc.rem.m,
            dc.rem.r,
            dc.l_rem,
            dc.kappa_drem,
            dc.kappa_alg,
            s.levels.iter().map(|l| l.r).collect::<Vec<_>>(),
            s.levels.iter().map(|l| (l.kappa_a, l.kappa_b, l.kappa_d)).collect::<Vec<_>>(),
            s.zk_terminal.as_ref().map_or(0, |t| t.kappa_term),
            s.zk_terminal.as_ref().map_or(0, |t| t.kappa_mu),
        );
        for (blk, name, rank, rad) in inst.iter().take(8) {
            eprintln!("hop1_msis {} name={name} rank={rank} radius={rad:.0} block={blk}", p.name);
        }
        for (blk, name, ..) in inst.iter().filter(|e| e.1.starts_with("cam_") || e.1.starts_with("out_")) {
            eprintln!("hop1_msis_fixed {} name={name} block={blk}", p.name);
        }
    }
}
