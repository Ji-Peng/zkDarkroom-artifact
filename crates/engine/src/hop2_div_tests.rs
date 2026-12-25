use super::*;
use zkd_jpeg_core::{
    downscale_2x, encode_coeffs, orient_tone_requantize, requantize, DownscaleOperator, LinearTone,
    Orientation, QuantTables,
};

const DIV_BINDING: [u8; 64] = [0xA5u8; 64];

fn synth_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rgb.push(((x * 233 / width.max(1) + y * 83 / height.max(1) + (s as usize & 31)) & 255) as u8);
            rgb.push((((x * 5 + y * 7) + ((s >> 8) as usize & 31)) & 255) as u8);
            rgb.push((255usize.saturating_sub(y * 170 / height.max(1)) ^ ((s >> 16) as usize & 31)) as u8);
        }
    }
    rgb
}

fn synth_coeffs(width: usize, height: usize, quality: u8, seed: u64) -> Coeffs {
    let rgb = synth_rgb(width, height, seed);
    let qt = QuantTables::from_quality(quality).unwrap();
    encode_coeffs(&rgb, width, height, &qt).unwrap()
}

fn run_div_case(desc: Hop2DivDesc, zk: bool, seed: u64) -> (Hop2DivProfile, HopCommitment, Coeffs, HopCommitment, Coeffs, Hop2DivProof) {
    let (iw, ih) = desc.in_dims();
    let (ow, oh) = desc.out_dims();
    let l_rem = desc.rem_planes().unwrap();
    let in_cp = HopCommitProfile::derive(iw, ih, zk).unwrap();
    let out_cp = HopCommitProfile::derive(ow, oh, zk).unwrap();
    let profile = Hop2DivProfile::derive(&in_cp, &out_cp, l_rem).expect("div profile");
    let in_coeffs = synth_coeffs(iw, ih, 90, seed);
    let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
    let out_seed = zk.then_some([(seed.wrapping_add(31)) as u8; zk::SECRET_SEED_BYTES]);
    let in_commit = in_cp.commit(&in_coeffs, in_seed.as_ref(), 4).unwrap();
    let mut rng = Shake256Rng::from_seed(b"hop2-div-rng", &[0x44u8; 64]);

    let (out_coeffs, out_commit, proof) = prove_hop2_div(
        &profile,
        &DIV_BINDING,
        &in_commit,
        &in_coeffs,
        &desc,
        in_seed.as_ref(),
        out_seed.as_ref(),
        &mut rng,
        4,
    )
    .expect("honest prove_hop2_div must succeed");

    assert!(
        verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &out_commit.u, &desc, &proof, 4),
        "{}: honest proof must verify",
        profile.name
    );

    // Output equals zkd-jpeg-core bit-for-bit.
    match &desc {
        Hop2DivDesc::Requantize { q_in, q_out, .. } => {
            assert_eq!(out_coeffs, requantize(&in_coeffs, q_in, q_out).unwrap().coeffs);
        }
        Hop2DivDesc::Downscale2x { scale_shift, q_in, q_out, .. } => {
            let expected = DownscaleOperator::new(*scale_shift)
                .unwrap()
                .downscale_2x(&in_coeffs, q_in, q_out)
                .unwrap()
                .coeffs;
            assert_eq!(out_coeffs, expected);
            if *scale_shift == zkd_jpeg_core::DEFAULT_SCALE_SHIFT {
                assert_eq!(out_coeffs, downscale_2x(&in_coeffs, q_in, q_out).unwrap().coeffs);
            }
        }
        Hop2DivDesc::OrientTone { orient, tone, q_in, q_out, .. } => {
            let expected = orient_tone_requantize(&in_coeffs, *orient, tone, q_in, q_out).unwrap();
            assert_eq!(out_coeffs, expected.coeffs);
            assert_eq!((out_coeffs.width, out_coeffs.height), (ow, oh));
        }
    }

    (profile, in_commit, in_coeffs, out_commit, out_coeffs, proof)
}

#[test]
fn hop2_requantize_64x64_and_256x192() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let q50 = QuantTables::from_quality(50).unwrap();

    for (w, h, zk, seed) in [(64, 64, false, 101u64), (64, 64, true, 102), (256, 192, true, 103)] {
        let desc = Hop2DivDesc::Requantize { width: w, height: h, q_in: q90.clone(), q_out: q75.clone() };
        let (profile, in_commit, in_coeffs, out_commit, out_coeffs, proof) = run_div_case(desc.clone(), zk, seed);

        // Negative checks on 64x64 ZK and non-ZK:
        if w == 64 {
            let op = profile.operator(&desc).unwrap();
            let (_, rems) = op.apply_with_remainders(&in_coeffs).unwrap();
            let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
            let out_seed = zk.then_some([(seed.wrapping_add(31)) as u8; zk::SECRET_SEED_BYTES]);

            // 1. One changed output coefficient rejects.
            let mut bad_out = out_coeffs.clone();
            bad_out.blocks[5][0] = if bad_out.blocks[5][0] < COEFF_MAX {
                bad_out.blocks[5][0] + 1
            } else {
                bad_out.blocks[5][0] - 1
            };
            let bad_commit = profile.out_commit.commit(&bad_out, out_seed.as_ref(), 4).unwrap();
            let mut rng = Shake256Rng::from_seed(b"hop2-div-neg", &[7u8; 64]);
            if let Ok(bad_pf) = prove_hop2_div_with_witness(
                &profile, &DIV_BINDING, &in_commit, &in_coeffs, &bad_commit, &rems, &desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
            ) {
                assert!(
                    !verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &bad_commit.u, &desc, &bad_pf, 4),
                    "{}: changed output coeff must reject",
                    profile.name
                );
            }

            // 2. Wrong descriptor (different Q_out) rejects.
            let wrong_desc = Hop2DivDesc::Requantize { width: w, height: h, q_in: q90.clone(), q_out: q50.clone() };
            assert!(
                !verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &out_commit.u, &wrong_desc, &proof, 4),
                "{}: wrong Q_out must reject",
                profile.name
            );
        }

        for inst in profile.msis_instances() {
            assert!(msis_instance_passes(&inst), "requant MSIS failed on {}", inst.name);
        }
    }
}

#[test]
fn hop2_downscale2x_64x64_and_256x192() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let q85 = QuantTables::from_quality(85).unwrap();

    for (w, h, shift, zk, seed) in [
        (64, 64, 12u32, false, 201u64),
        (64, 64, 16u32, true, 202),
        (256, 192, 12u32, true, 203),
    ] {
        let desc = Hop2DivDesc::Downscale2x {
            in_width: w,
            in_height: h,
            scale_shift: shift,
            q_in: q90.clone(),
            q_out: q75.clone(),
        };
        let (profile, in_commit, in_coeffs, out_commit, out_coeffs, proof) = run_div_case(desc.clone(), zk, seed);

        if w == 64 && zk {
            let op = profile.operator(&desc).unwrap();
            let (_, rems) = op.apply_with_remainders(&in_coeffs).unwrap();
            let in_seed = Some([seed as u8; zk::SECRET_SEED_BYTES]);
            let out_seed = Some([(seed.wrapping_add(31)) as u8; zk::SECRET_SEED_BYTES]);

            // 1. One changed output coefficient rejects.
            let mut bad_out = out_coeffs.clone();
            bad_out.blocks[2][9] = if bad_out.blocks[2][9] < COEFF_MAX {
                bad_out.blocks[2][9] + 1
            } else {
                bad_out.blocks[2][9] - 1
            };
            let bad_commit = profile.out_commit.commit(&bad_out, out_seed.as_ref(), 4).unwrap();
            let mut rng = Shake256Rng::from_seed(b"hop2-ds-neg", &[8u8; 64]);
            if let Ok(bad_pf) = prove_hop2_div_with_witness(
                &profile, &DIV_BINDING, &in_commit, &in_coeffs, &bad_commit, &rems, &desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
            ) {
                assert!(
                    !verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &bad_commit.u, &desc, &bad_pf, 4),
                    "{}: changed downscaled coeff must reject",
                    profile.name
                );
            }

            // 2. Wrong descriptor (different Q_out) rejects.
            let wrong_desc = Hop2DivDesc::Downscale2x {
                in_width: w,
                in_height: h,
                scale_shift: shift,
                q_in: q90.clone(),
                q_out: q85.clone(),
            };
            assert!(
                !verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &out_commit.u, &wrong_desc, &proof, 4),
                "{}: wrong downscale descriptor must reject",
                profile.name
            );
        }

        for inst in profile.msis_instances() {
            assert!(msis_instance_passes(&inst), "downscale MSIS failed on {}", inst.name);
        }
        let sz = profile.expected_proof_size().unwrap();
        assert_eq!(sz.total_bytes, sz.header_bytes + sz.stage2_bytes);
    }
}

#[test]
fn hop2_div_admissibility_remainder_tamper_and_profile_sizes() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let q100 = QuantTables::from_quality(100).unwrap();

    // 1. Inadmissible descriptors reject.
    let cp64 = HopCommitProfile::derive(64, 64, false).unwrap();
    let cp48 = HopCommitProfile::derive(48, 48, false).unwrap();
    // Q_out finer than Q_in (Q75 -> Q90) fails completeness guard.
    assert!(Hop2DivOp::new(
        &Hop2DivDesc::Requantize { width: 64, height: 64, q_in: q75.clone(), q_out: q90.clone() },
        &cp64,
        &cp64,
    )
    .is_err());
    // Q100 has max(Q'_f) = 1 -> 0 remainder planes, rejected by D_div > 1 path.
    assert!(Hop2DivOp::new(
        &Hop2DivDesc::Requantize { width: 64, height: 64, q_in: q100.clone(), q_out: q100.clone() },
        &cp64,
        &cp64,
    )
    .is_err());
    // 48x48 is not a multiple of 32 -> rejected for 2x downscale.
    let cp32 = HopCommitProfile::derive(32, 32, false).unwrap();
    assert!(Hop2DivOp::new(
        &Hop2DivDesc::Downscale2x {
            in_width: 48,
            in_height: 48,
            scale_shift: 12,
            q_in: q90.clone(),
            q_out: q75.clone(),
        },
        &cp48,
        &cp32,
    )
    .is_err());

    // 2. Tampered remainder (still within [0, Q'_f), wrong value) rejects in ZK.
    let desc = Hop2DivDesc::Requantize { width: 64, height: 64, q_in: q90.clone(), q_out: q75.clone() };
    let l_rem = desc.rem_planes().unwrap();
    let cp64_zk = HopCommitProfile::derive(64, 64, true).unwrap();
    let prof = Hop2DivProfile::derive(&cp64_zk, &cp64_zk, l_rem).unwrap();
    let op = prof.operator(&desc).unwrap();
    let in_coeffs = synth_coeffs(64, 64, 90, 303);
    let in_seed = [33u8; zk::SECRET_SEED_BYTES];
    let out_seed = [44u8; zk::SECRET_SEED_BYTES];
    let in_commit = cp64_zk.commit(&in_coeffs, Some(&in_seed), 4).unwrap();
    let (out_coeffs, mut bad_rems) = op.apply_with_remainders(&in_coeffs).unwrap();
    let out_commit = cp64_zk.commit(&out_coeffs, Some(&out_seed), 4).unwrap();
    let q0 = u64::from(q75.luma[0]);
    bad_rems[0][0] = (bad_rems[0][0] + 1) % q0;
    let mut rng = Shake256Rng::from_seed(b"hop2-rem-tamper", &[9u8; 64]);
    if let Ok(pf) = prove_hop2_div_with_witness(
        &prof, &DIV_BINDING, &in_commit, &in_coeffs, &out_commit, &bad_rems, &desc, Some(&in_seed), Some(&out_seed), &mut rng, 4,
    ) {
        assert!(
            !verify_hop2_div(&prof, &DIV_BINDING, &in_commit.u, &out_commit.u, &desc, &pf, 4),
            "tampered remainder must reject"
        );
    }

    // 3. Measure exact profile parameters, W_0, N_0, and serialized proof sizes across resolutions.
    let cp_256 = HopCommitProfile::derive(256, 192, true).unwrap();
    let cp_160 = HopCommitProfile::derive(160, 128, true).unwrap();
    let cp_128 = HopCommitProfile::derive(128, 96, true).unwrap();
    let cp_12mp = HopCommitProfile::derive(4000, 3008, true).unwrap();
    let cp_12mp_crop = HopCommitProfile::derive(2000, 1504, true).unwrap();
    let cp_30mp = HopCommitProfile::derive(6000, 5008, true).unwrap();
    let cp_30mp_crop = HopCommitProfile::derive(3008, 2512, true).unwrap();

    for (label, cin, cout) in [
        ("sel_64x64_zk", &cp64_zk, &cp64_zk),
        ("sel_256x192_crop_zk", &cp_256, &cp_160),
        ("sel_12mp_full_zk", &cp_12mp, &cp_12mp),
        ("sel_12mp_crop_zk", &cp_12mp, &cp_12mp_crop),
        ("sel_30mp_full_zk", &cp_30mp, &cp_30mp),
        ("sel_30mp_crop_zk", &cp_30mp, &cp_30mp_crop),
    ] {
        let p = crate::hop2_proof::Hop2Profile::derive(cin, cout).unwrap();
        let sz = p.expected_proof_size().unwrap();
        eprintln!(
            "HOP2_PROFILE {label}: in=({},{}) out=({},{}) N0={} W0={} hdr={} stage2={} total={}",
            cin.m, cin.params.r, cout.m, cout.params.r, p.layout.num_vars, p.beta_0(), sz.header_bytes, sz.stage2_bytes, sz.total_bytes
        );
    }

    for (label, cin, cout, l_r) in [
        ("req_64x64_q75_zk", &cp64_zk, &cp64_zk, 6usize),
        ("req_256x192_q75_zk", &cp_256, &cp_256, 6usize),
        ("ds2x_256x192_k12_q75_zk", &cp_256, &cp_128, 18usize),
        ("req_12mp_q75_zk", &cp_12mp, &cp_12mp, 6usize),
        ("ds2x_12mp_k12_q75_zk", &cp_12mp, &cp_12mp_crop, 18usize),
    ] {
        let p = Hop2DivProfile::derive(cin, cout, l_r).unwrap();
        let sz = p.expected_proof_size().unwrap();
        eprintln!(
            "HOP2_DIV_PROFILE {label}: l_rem={l_r} rem=({},{}) N0={} W0={} hdr={} stage2={} total={}",
            p.rem_params.m, p.rem_params.r, p.layout.num_vars, p.beta_0(), sz.header_bytes, sz.stage2_bytes, sz.total_bytes
        );
    }
}

/// The division-transducer evaluators equal the block-enumerating ones on random points.
#[test]
fn hop2_div_transducers_match_linear_scans() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let mut tr = Transcript::new(b"hop2-div-transducers");
    let tone = LinearTone { gain_num_luma: 9, gain_num_chroma: 11, gain_den: 8, dc_offset_luma: 12 };
    let mut descs = vec![
        Hop2DivDesc::Requantize { width: 64, height: 64, q_in: q90.clone(), q_out: q75.clone() },
        Hop2DivDesc::Requantize { width: 112, height: 48, q_in: q90.clone(), q_out: q75.clone() },
        Hop2DivDesc::Downscale2x { in_width: 128, in_height: 96, scale_shift: 12, q_in: q90.clone(), q_out: q75.clone() },
    ];
    for (i, orient) in ORIENTATIONS.into_iter().enumerate() {
        let (in_width, in_height) = if i % 2 == 0 { (112, 48) } else { (48, 80) };
        descs.push(Hop2DivDesc::OrientTone { in_width, in_height, orient, tone, q_in: q90.clone(), q_out: q75.clone() });
    }
    for desc in descs {
        let (iw, ih) = desc.in_dims();
        let (ow, oh) = desc.out_dims();
        let in_cp = HopCommitProfile::derive(iw, ih, true).unwrap();
        let out_cp = HopCommitProfile::derive(ow, oh, true).unwrap();
        let op = Hop2DivOp::new(&desc, &in_cp, &out_cp).unwrap();
        let ell_out = (op.out_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        let ell_in = (op.in_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        for extra in 0..2 {
            let rho = tr.challenge_vec_fq4(b"rho", ell_out + extra);
            let sigma = tr.challenge_vec_fq4(b"sigma", ell_in + extra);
            assert_eq!(op.eval_offset(&rho), op.eval_offset_linear(&rho));
            assert_eq!(op.eval_q_and_offset(&rho, &sigma), op.eval_q_and_offset_linear(&rho, &sigma));
            let s2 = tr.challenge_vec_fq4(b"s2", rho.len());
            let fw = &op.rem_freq_weights;
            assert_eq!(
                crate::sumcheck_ext::eval_freq_weights_at(op.out_blocks, fw, &rho, &s2),
                crate::sumcheck_ext::eval_freq_weights_at_linear(op.out_blocks, fw, &rho, &s2)
            );
        }
    }
}

#[test]
fn downscale_rejects_out_of_range_output() {
    let q_in = QuantTables::from_quality(50).unwrap();
    let q_out = QuantTables::from_quality(100).unwrap();
    let desc = Hop2DivDesc::Downscale2x {
        in_width: 64, in_height: 64, scale_shift: 16, q_in, q_out,
    };
    let input = HopCommitProfile::derive(64, 64, true).unwrap();
    let output = HopCommitProfile::derive(32, 32, true).unwrap();
    let op = Hop2DivOp::new(&desc, &input, &output).unwrap();
    let mut coeffs = synth_coeffs(64, 64, 50, 1);
    for block in &mut coeffs.blocks {
        *block = [0; 64];
        block[0] = 1023;
    }
    assert!(matches!(op.apply_with_remainders(&coeffs), Err(Hop2Error::CoeffOutOfRange { .. })));
    let op3 = crate::hop3_proof::Hop3DivOp::new(&desc, &input).unwrap();
    assert!(op3.apply_with_remainders(&coeffs).is_err());

    let mut bad = desc;
    if let Hop2DivDesc::Downscale2x { scale_shift, .. } = &mut bad {
        *scale_shift = u32::MAX;
    }
    assert!(bad.rem_planes().is_err());
}

const ORIENTATIONS: [Orientation; 8] = [
    Orientation::Identity,
    Orientation::FlipH,
    Orientation::FlipV,
    Orientation::Rot180,
    Orientation::Transpose,
    Orientation::Rot90,
    Orientation::Rot270,
    Orientation::Transverse,
];

/// Every orientation proves and verifies as a lossless transform (`Q' = Q_in` transposed with the
/// axes, identity tone), and the output is the exact signed permutation of the input.
#[test]
fn hop2_orient_tone_lossless_all_orientations() {
    let q90 = QuantTables::from_quality(90).unwrap();
    for (i, orient) in ORIENTATIONS.into_iter().enumerate() {
        let desc = Hop2DivDesc::OrientTone {
            in_width: 48,
            in_height: 32,
            orient,
            tone: LinearTone::identity(),
            q_in: q90.clone(),
            q_out: q90.oriented(orient),
        };
        // ZK for every orientation, plus the transparent path on two of them.
        for zk in [true, false] {
            if !zk && i % 4 != 1 {
                continue;
            }
            let (profile, _, in_coeffs, _, out_coeffs, _) = run_div_case(desc.clone(), zk, 700 + i as u64);
            let op = profile.operator(&desc).unwrap();
            let om = op.orient.as_ref().unwrap();
            assert_eq!((out_coeffs.width, out_coeffs.height), orient.out_dims(48, 32));
            for (j, blk) in out_coeffs.blocks.iter().enumerate() {
                for f in 0..64 {
                    let (sf, sign) = orient.source_freq(f);
                    assert_eq!(blk[f], i16::from(sign) * in_coeffs.blocks[om.src_block(j)][sf]);
                }
            }
        }
    }
}

fn orient_tone_negatives(desc: &Hop2DivDesc, zk: bool, seed: u64) {
    let Hop2DivDesc::OrientTone { in_width, in_height, orient, tone, q_in, q_out } = desc.clone() else {
        panic!("orient-tone descriptor expected")
    };
    let (profile, in_commit, in_coeffs, out_commit, out_coeffs, proof) = run_div_case(desc.clone(), zk, seed);
    let reject = |d: &Hop2DivDesc, what: &str| {
        assert!(!verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &out_commit.u, d, &proof, 4), "{what} must reject");
    };
    // 1. Another orientation with the same output geometry.
    let other = match orient {
        Orientation::Rot90 => Orientation::Rot270,
        Orientation::Rot270 => Orientation::Rot90,
        Orientation::Transpose => Orientation::Transverse,
        Orientation::Transverse => Orientation::Transpose,
        Orientation::Identity => Orientation::FlipH,
        Orientation::FlipH => Orientation::FlipV,
        Orientation::FlipV => Orientation::Rot180,
        Orientation::Rot180 => Orientation::Identity,
    };
    reject(&Hop2DivDesc::OrientTone { in_width, in_height, orient: other, tone, q_in: q_in.clone(), q_out: q_out.clone() }, "tampered orientation");
    // 2. Tampered tone: luma gain, chroma gain, and offset (same denominator, same L_rem).
    for t in [
        LinearTone { gain_num_luma: tone.gain_num_luma + 1, ..tone },
        LinearTone { gain_num_chroma: tone.gain_num_chroma + 1, ..tone },
        LinearTone { dc_offset_luma: tone.dc_offset_luma + 1, ..tone },
    ] {
        reject(&Hop2DivDesc::OrientTone { in_width, in_height, orient, tone: t, q_in: q_in.clone(), q_out: q_out.clone() }, "tampered tone");
    }
    // 3. Wrong output tables with the same remainder plane count.
    let mut wrong_q = q_out.clone();
    wrong_q.luma[5] += 1;
    wrong_q.chroma[9] -= 1;
    let wrong_desc = Hop2DivDesc::OrientTone { in_width, in_height, orient, tone, q_in: q_in.clone(), q_out: wrong_q };
    assert_eq!(wrong_desc.rem_planes().unwrap(), desc.rem_planes().unwrap());
    reject(&wrong_desc, "wrong Q_out");

    let op = profile.operator(desc).unwrap();
    let (_, rems) = op.apply_with_remainders(&in_coeffs).unwrap();
    let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
    let out_seed = zk.then_some([(seed.wrapping_add(31)) as u8; zk::SECRET_SEED_BYTES]);
    // 4. One changed output coefficient (still in range) rejects.
    let mut bad_out = out_coeffs.clone();
    bad_out.blocks[3][1] = if bad_out.blocks[3][1] < COEFF_MAX { bad_out.blocks[3][1] + 1 } else { bad_out.blocks[3][1] - 1 };
    let bad_commit = profile.out_commit.commit(&bad_out, out_seed.as_ref(), 4).unwrap();
    let mut rng = Shake256Rng::from_seed(b"hop2-orient-neg", &[5u8; 64]);
    if let Ok(pf) = prove_hop2_div_with_witness(
        &profile, &DIV_BINDING, &in_commit, &in_coeffs, &bad_commit, &rems, desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
    ) {
        assert!(!verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &bad_commit.u, desc, &pf, 4), "changed output must reject");
    }
    // 5. One changed remainder (still below its modulus) rejects.
    let mut bad_rems = rems.clone();
    let modulus = u64::from(tone.gain_den) * u64::from(q_out.luma[0]);
    bad_rems[0][0] = (bad_rems[0][0] + 1) % modulus;
    if let Ok(pf) = prove_hop2_div_with_witness(
        &profile, &DIV_BINDING, &in_commit, &in_coeffs, &out_commit, &bad_rems, desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
    ) {
        assert!(!verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &out_commit.u, desc, &pf, 4), "changed remainder must reject");
    }
    // 6. The honest witness still verifies after the rejected attempts.
    assert!(verify_hop2_div(&profile, &DIV_BINDING, &in_commit.u, &out_commit.u, desc, &proof, 4));
}

/// Brightness, contrast and saturation with rotation and requantization; tampered descriptors,
/// outputs and remainders reject.
#[test]
fn hop2_orient_tone_brightness_contrast_saturation() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    // Contrast 9/8 on luma, saturation 11/8 on chroma, brightness +12 luma levels.
    let tone = LinearTone { gain_num_luma: 9, gain_num_chroma: 11, gain_den: 8, dc_offset_luma: 12 };
    let rot = Hop2DivDesc::OrientTone { in_width: 64, in_height: 48, orient: Orientation::Rot90, tone, q_in: q90.clone(), q_out: q75.clone() };
    assert_eq!(rot.out_dims(), (48, 64));
    assert_eq!(rot.rem_planes().unwrap(), plane_count(8 * u64::from(q75.max_entry())).unwrap());
    orient_tone_negatives(&rot, true, 811);
    orient_tone_negatives(&rot, false, 812);
    // Darkening with desaturation on a mirror.
    let dark = LinearTone { gain_num_luma: 3, gain_num_chroma: 1, gain_den: 4, dc_offset_luma: -20 };
    orient_tone_negatives(
        &Hop2DivDesc::OrientTone { in_width: 48, in_height: 32, orient: Orientation::Transverse, tone: dark, q_in: q90.clone(), q_out: q75.clone() },
        true,
        813,
    );
}

/// Descriptor admissibility, out-of-range outputs and the proof size against `Requantize`.
#[test]
fn hop2_orient_tone_admissibility_and_size() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let cp_in = HopCommitProfile::derive(64, 48, true).unwrap();
    let cp_rot = HopCommitProfile::derive(48, 64, true).unwrap();
    let desc = |orient, tone| Hop2DivDesc::OrientTone { in_width: 64, in_height: 48, orient, tone, q_in: q90.clone(), q_out: q75.clone() };
    let id = LinearTone::identity();
    // Output geometry must be the oriented input geometry.
    assert!(Hop2DivOp::new(&desc(Orientation::Rot90, id), &cp_in, &cp_rot).is_ok());
    assert!(Hop2DivOp::new(&desc(Orientation::Rot90, id), &cp_in, &cp_in).is_err());
    assert!(Hop2DivOp::new(&desc(Orientation::FlipV, id), &cp_in, &cp_rot).is_err());
    // Invalid tone parameters.
    for bad in [
        LinearTone { gain_den: 0, ..id },
        LinearTone { gain_den: 65, gain_num_luma: 65, gain_num_chroma: 65, dc_offset_luma: 0 },
        LinearTone { gain_num_luma: 5, ..id },
        LinearTone { dc_offset_luma: 256, ..id },
        LinearTone { gain_num_luma: 0, ..id },
        LinearTone { gain_num_luma: 0, gain_num_chroma: 0, ..id },
    ] {
        assert!(desc(Orientation::Identity, bad).rem_planes().is_err());
        assert!(Hop2DivOp::new(&desc(Orientation::Identity, bad), &cp_in, &cp_in).is_err());
    }
    // Full desaturation (zero chroma gain) is admissible.
    let gray = LinearTone { gain_num_chroma: 0, ..id };
    assert!(Hop2DivOp::new(&desc(Orientation::Identity, gray), &cp_in, &cp_in).is_ok());
    // A strong gain onto a finer table leaves the baseline range: proving fails cleanly.
    let hot = Hop2DivDesc::OrientTone {
        in_width: 64,
        in_height: 48,
        orient: Orientation::Rot180,
        tone: LinearTone { gain_num_luma: 4, gain_num_chroma: 4, gain_den: 1, dc_offset_luma: 255 },
        q_in: q75.clone(),
        q_out: q90.clone(),
    };
    let prof = Hop2DivProfile::derive(&cp_in, &cp_in, hot.rem_planes().unwrap()).unwrap();
    let mut coeffs = synth_coeffs(64, 48, 75, 9);
    coeffs.blocks[7][0] = 1000;
    let op = prof.operator(&hot).unwrap();
    assert!(matches!(
        op.apply_with_remainders(&coeffs),
        Err(Hop2Error::Jpeg(zkd_jpeg_core::JpegCoreError::CoeffOutOfRange { .. }))
    ));
    assert!(crate::hop3_proof::Hop3DivOp::new(&hot, &cp_in).unwrap().apply_with_remainders(&coeffs).is_err());
    let in_commit = cp_in.commit(&coeffs, Some(&[1; zk::SECRET_SEED_BYTES]), 4).unwrap();
    let mut rng = Shake256Rng::from_seed(b"hop2-orient-hot", &[3u8; 64]);
    assert!(prove_hop2_div(&prof, &DIV_BINDING, &in_commit, &coeffs, &hot, Some(&[1; zk::SECRET_SEED_BYTES]), Some(&[2; zk::SECRET_SEED_BYTES]), &mut rng, 4).is_err());

    // Proof size: the same profile as `Requantize` when `K = 1`, and `log2 K` more remainder
    // planes otherwise.
    for (label, w, h) in [("64x48", 64usize, 48usize), ("12mp", 4000, 3008), ("30mp", 6000, 5008)] {
        let cin = HopCommitProfile::derive(w, h, true).unwrap();
        let cout = HopCommitProfile::derive(h, w, true).unwrap();
        let req = Hop2DivDesc::Requantize { width: w, height: h, q_in: q90.clone(), q_out: q75.clone() };
        let rot = Hop2DivDesc::OrientTone { in_width: w, in_height: h, orient: Orientation::Rot90, tone: id, q_in: q90.clone(), q_out: q75.clone() };
        let rot8 = Hop2DivDesc::OrientTone {
            in_width: w,
            in_height: h,
            orient: Orientation::Rot90,
            tone: LinearTone { gain_num_luma: 9, gain_num_chroma: 11, gain_den: 8, dc_offset_luma: 12 },
            q_in: q90.clone(),
            q_out: q75.clone(),
        };
        let size = |cout: &HopCommitProfile, d: &Hop2DivDesc| {
            let p = Hop2DivProfile::derive(&cin, cout, d.rem_planes().unwrap()).unwrap();
            p.operator(d).unwrap();
            for inst in p.msis_instances() {
                assert!(msis_instance_passes(&inst), "{label}: MSIS failed on {}", inst.name);
            }
            p.expected_proof_size().unwrap().total_bytes
        };
        // `K = 64` onto a coarse table (`max Q' = 255`) needs the largest remainder width.
        let rot64 = Hop2DivDesc::OrientTone {
            in_width: w,
            in_height: h,
            orient: Orientation::Rot90,
            tone: LinearTone { gain_num_luma: 200, gain_num_chroma: 37, gain_den: 64, dc_offset_luma: -9 },
            q_in: q90.clone(),
            q_out: QuantTables::from_quality(10).unwrap(),
        };
        assert_eq!(rot64.rem_planes().unwrap(), 14);
        let s_rot64 = size(&cout, &rot64);
        let (s_req, s_rot, s_rot8) = (size(&cin, &req), size(&cout, &rot), size(&cout, &rot8));
        assert!(s_rot64 >= s_rot8);
        eprintln!("HOP2_ORIENT_SIZE {label}: requantize={s_req} orient_k1={s_rot} orient_k8={s_rot8} (L_rem {} / {})", req.rem_planes().unwrap(), rot8.rem_planes().unwrap());
        assert_eq!(rot.rem_planes().unwrap(), req.rem_planes().unwrap());
        assert!(s_rot8 >= s_rot);
    }
}

/// Mode 7 must keep every AC output in the baseline range `[-1023, 1023]`: doubling an AC input
/// of -512 gives -1024, which the honest Hop 2 prover refuses. A DC output of -1024 is valid.
#[test]
fn hop2_orient_tone_rejects_ac_minus_1024() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let cp = HopCommitProfile::derive(64, 48, true).unwrap();
    let tone = LinearTone { gain_num_luma: 2, gain_num_chroma: 2, gain_den: 1, dc_offset_luma: 0 };
    let desc = Hop2DivDesc::OrientTone { in_width: 64, in_height: 48, orient: Orientation::Identity, tone, q_in: q90.clone(), q_out: q90.clone() };
    let prof = Hop2DivProfile::derive(&cp, &cp, desc.rem_planes().unwrap()).unwrap();
    let op = prof.operator(&desc).unwrap();
    let mut coeffs = Coeffs::zeroed(64, 48).unwrap();
    coeffs.blocks[0][0] = -512;
    coeffs.blocks[4][0] = -512;
    let (out, _) = op.apply_with_remainders(&coeffs).unwrap();
    assert_eq!((out.blocks[0][0], out.blocks[4][0]), (-1024, -1024));

    coeffs.blocks[3][1] = -512;
    assert!(matches!(
        orient_tone_requantize(&coeffs, Orientation::Identity, &tone, &q90, &q90),
        Err(zkd_jpeg_core::JpegCoreError::CoeffOutOfRange { value: -1024, .. })
    ));
    assert!(matches!(
        op.apply_with_remainders_par(&coeffs, 3),
        Err(Hop2Error::Jpeg(zkd_jpeg_core::JpegCoreError::CoeffOutOfRange { value: -1024, .. }))
    ));
    assert!(crate::hop3_proof::Hop3DivOp::new(&desc, &cp).unwrap().apply_with_remainders(&coeffs).is_err());
    let seed = [5u8; zk::SECRET_SEED_BYTES];
    let in_commit = cp.commit(&coeffs, Some(&seed), 4).unwrap();
    let mut rng = Shake256Rng::from_seed(b"hop2-orient-ac-range", &[6u8; 64]);
    assert!(prove_hop2_div(&prof, &DIV_BINDING, &in_commit, &coeffs, &desc, Some(&seed), Some(&[7; zk::SECRET_SEED_BYTES]), &mut rng, 4).is_err());
}

/// `eq` table built bit by bit: entry `x` is `prod_i (x_i ? r_i : 1 - r_i)` with `x_0` the least
/// significant bit, truncated to `len` entries.
fn naive_eq(r: &[Fq4], len: usize) -> Vec<Fq4> {
    (0..len)
        .map(|x| {
            r.iter().enumerate().fold(Fq4::ONE, |acc, (i, &ri)| {
                acc.mul(if (x >> i) & 1 == 1 { ri } else { Fq4::ONE.sub(ri) })
            })
        })
        .collect()
}

/// The verifier's evaluation of the mode-7 operator MLE and of its shifted constant agree with a
/// dense matrix built only from the public reference map `orient_tone_source_map`, for every
/// orientation on non-square MCU grids, at random points with and without extra variables.
#[test]
fn orient_tone_operator_matches_dense_reference_matrix() {
    let q_in = QuantTables::from_quality(85).unwrap();
    let q_out = QuantTables::from_quality(60).unwrap();
    let tones = [
        LinearTone { gain_num_luma: 9, gain_num_chroma: 11, gain_den: 8, dc_offset_luma: 12 },
        LinearTone { gain_num_luma: 3, gain_num_chroma: 0, gain_den: 4, dc_offset_luma: -20 },
        LinearTone { gain_num_luma: 11, gain_num_chroma: 5, gain_den: 3, dc_offset_luma: 7 },
    ];
    let mut tr = Transcript::new(b"orient-tone-dense-reference");
    for (gi, (w, h)) in [(48usize, 32usize), (16, 48), (64, 16)].into_iter().enumerate() {
        let tone = tones[gi];
        let src = Coeffs::zeroed(w, h).unwrap();
        let n = src.blocks.len() * 64;
        let k = i64::from(tone.gain_den);
        for orient in ORIENTATIONS {
            // Dense operator `M[x_out][x_in]` and per-row constant, from the reference map alone.
            let mut m = vec![0i64; n * n];
            let mut s_const = vec![0i64; n];
            for blk in 0..src.blocks.len() {
                let comp = blk % 6;
                let gain = i64::from(if comp < 4 { tone.gain_num_luma } else { tone.gain_num_chroma });
                for f in 0..64 {
                    let (sb, sf, sign) = zkd_jpeg_core::orient_tone_source_map(&src, orient, blk, f).unwrap();
                    let wt = gain * i64::from(sign) * i64::from(q_in.for_block(comp)[sf]);
                    let row = blk * 64 + f;
                    m[row * n + sb * 64 + sf] += wt;
                    let d = k * i64::from(q_out.for_block(comp)[f]);
                    let off = if comp < 4 && f == 0 { 8 * k * i64::from(tone.dc_offset_luma) } else { 0 };
                    s_const[row] = d / 2 + 1024 * (d - wt) + off;
                }
            }
            // With a nonzero gain the map is a signed weighted permutation: one entry per column.
            if tone.gain_num_chroma != 0 {
                for col in 0..n {
                    assert_eq!((0..n).filter(|&row| m[row * n + col] != 0).count(), 1, "{orient:?} column {col}");
                }
            }

            let desc = Hop2DivDesc::OrientTone { in_width: w, in_height: h, orient, tone, q_in: q_in.clone(), q_out: q_out.clone() };
            let (ow, oh) = desc.out_dims();
            let in_cp = HopCommitProfile::derive(w, h, true).unwrap();
            let out_cp = HopCommitProfile::derive(ow, oh, true).unwrap();
            let op2 = Hop2DivOp::new(&desc, &in_cp, &out_cp).unwrap();
            let op3 = crate::hop3_proof::Hop3DivOp::new(&desc, &in_cp).unwrap();
            let ell = n.next_power_of_two().trailing_zeros() as usize;
            for extra in 0..3 {
                let rho = tr.challenge_vec_fq4(b"rho", ell + extra);
                let sigma = tr.challenge_vec_fq4(b"sigma", ell + extra);
                let (eq_r, eq_s) = (naive_eq(&rho, n), naive_eq(&sigma, n));
                let mut q_ref = Fq4::ZERO;
                let mut s_ref = Fq4::ZERO;
                for row in 0..n {
                    let mut inner = Fq4::ZERO;
                    for (col, &e) in eq_s.iter().enumerate() {
                        let v = m[row * n + col];
                        if v != 0 {
                            inner = inner.add(e.mul_f(i64_to_f(v)));
                        }
                    }
                    q_ref = q_ref.add(eq_r[row].mul(inner));
                    s_ref = s_ref.add(eq_r[row].mul_f(i64_to_f(s_const[row])));
                }
                assert_eq!(op2.eval_q_and_offset(&rho, &sigma), (q_ref, s_ref), "Hop 2 {orient:?} {w}x{h} extra {extra}");
                assert_eq!(op3.eval_q_and_offset(&rho, &sigma), (q_ref, s_ref), "Hop 3 {orient:?} {w}x{h} extra {extra}");
            }
        }
    }
}

/// The largest tone denominator `K = 64` onto a coarse table (`L_rem = 14`) proves and verifies.
#[test]
fn hop2_orient_tone_den64_proves() {
    let desc = Hop2DivDesc::OrientTone {
        in_width: 48,
        in_height: 32,
        orient: Orientation::Rot270,
        tone: LinearTone { gain_num_luma: 150, gain_num_chroma: 40, gain_den: 64, dc_offset_luma: -9 },
        q_in: QuantTables::from_quality(90).unwrap(),
        q_out: QuantTables::from_quality(10).unwrap(),
    };
    assert_eq!(desc.rem_planes().unwrap(), 14);
    let (profile, ..) = run_div_case(desc, true, 961);
    assert_eq!(profile.l_rem, 14);
}
