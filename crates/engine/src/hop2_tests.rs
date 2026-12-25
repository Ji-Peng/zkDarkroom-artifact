use super::*;
use crate::hop2::{COEFF_MAX, COEFF_MIN, COEFF_OFFSET, HOP_COEFF_PLANES, HOP_DEFAULT_KAPPA, HOP_DEFAULT_KAPPA2};
use crate::sumcheck_ext::eq_table_ext;
use zkd_jpeg_core::{
    crop_mcu, encode_coeffs, pixelate_blocks, pixelate_mcu, redact_mcu, Coeffs, McuRect,
    QuantTables, MCU_BLOCKS,
};

const TEST_BINDING: [u8; 64] = [0x5Au8; 64];

/// Generate deterministic synthetic RGB image (`width * height * 3`) with gradients, sinusoidal
/// texture, and deterministic pseudo-random variation exercising all DCT frequencies.
fn synthetic_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let r = ((x * 251 / width.max(1) + y * 97 / height.max(1) + (state as usize & 31))
                & 255) as u8;
            let g = (((x * 3 + y * 5) + ((state >> 8) as usize & 47)) & 255) as u8;
            let b = ((255usize.saturating_sub(x * 180 / width.max(1))
                + ((state >> 16) as usize & 31))
                & 255) as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    rgb
}

/// Encode a synthetic RGB image into quantized 4:2:0 DCT coefficients using `zkd-jpeg-core`.
fn synthetic_coeffs(width: usize, height: usize, quality: u8, seed: u64) -> Coeffs {
    let rgb = synthetic_rgb(width, height, seed);
    let qt = QuantTables::from_quality(quality).unwrap();
    encode_coeffs(&rgb, width, height, &qt).unwrap()
}

struct Hop2TestCase {
    profile: Hop2Profile,
    desc: Hop2Desc,
    in_coeffs: Coeffs,
    in_commit: HopCommitment,
    in_seed: Option<[u8; zk::SECRET_SEED_BYTES]>,
    out_seed: Option<[u8; zk::SECRET_SEED_BYTES]>,
}

fn make_case(desc: Hop2Desc, zk: bool, seed: u64) -> Hop2TestCase {
    let (in_w, in_h) = desc.in_dims();
    let (out_w, out_h) = desc.out_dims();
    let in_cp = HopCommitProfile::derive(in_w, in_h, zk).expect("in commit profile");
    let out_cp = HopCommitProfile::derive(out_w, out_h, zk).expect("out commit profile");
    let profile = Hop2Profile::derive(&in_cp, &out_cp).expect("hop2 profile");
    let in_coeffs = synthetic_coeffs(in_w, in_h, 75, seed);
    let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
    let out_seed = zk.then_some([(seed.wrapping_add(17)) as u8; zk::SECRET_SEED_BYTES]);
    let in_commit = in_cp.commit(&in_coeffs, in_seed.as_ref(), 4).expect("commit in");
    Hop2TestCase {
        profile,
        desc,
        in_coeffs,
        in_commit,
        in_seed,
        out_seed,
    }
}

fn run_honest(tc: &Hop2TestCase) -> (Coeffs, HopCommitment, Hop2Proof) {
    let mut rng = Shake256Rng::from_seed(b"hop2-test-rng", &[0x11u8; 64]);
    let (out_coeffs, out_commit, proof, _) = prove_hop2(
        &tc.profile,
        &TEST_BINDING,
        &tc.in_commit,
        &tc.in_coeffs,
        &tc.desc,
        tc.in_seed.as_ref(),
        tc.out_seed.as_ref(),
        &mut rng,
        4,
    )
    .expect("honest prove_hop2 must succeed");

    let (ok, _) = verify_hop2(
        &tc.profile,
        &TEST_BINDING,
        &tc.in_commit.u,
        &out_commit.u,
        &tc.desc,
        &proof,
        4,
    );
    assert!(ok, "{}: honest proof must verify", tc.profile.name);

    let expected = tc.desc.apply(&tc.in_coeffs).unwrap();
    assert_eq!(out_coeffs, expected, "{}: output must match zkd-jpeg-core exactly", tc.profile.name);
    (out_coeffs, out_commit, proof)
}

fn assert_tampered_output_rejects(tc: &Hop2TestCase, bad_out: &Coeffs, label: &str) {
    let bad_commit = tc
        .profile
        .out_commit
        .commit(bad_out, tc.out_seed.as_ref(), 4)
        .expect("commit bad_out");
    let mut rng = Shake256Rng::from_seed(b"hop2-test-rng", &[0x22u8; 64]);
    let res = prove_hop2_with_output(
        &tc.profile,
        &TEST_BINDING,
        &tc.in_commit,
        &tc.in_coeffs,
        &bad_commit,
        bad_out,
        &tc.desc,
        tc.in_seed.as_ref(),
        tc.out_seed.as_ref(),
        &mut rng,
        4,
    );
    if let Ok((proof, _)) = res {
        let (ok, _) = verify_hop2(
            &tc.profile,
            &TEST_BINDING,
            &tc.in_commit.u,
            &bad_commit.u,
            &tc.desc,
            &proof,
            4,
        );
        assert!(!ok, "{}: {label} must reject", tc.profile.name);
    }
}

fn bump_coeff(c: i16) -> i16 {
    if c < COEFF_MAX {
        c + 1
    } else {
        c - 1
    }
}

#[test]
fn hop2_packing_and_selection_match_jpeg_core() {
    let (w, h) = (64, 64);
    let src = synthetic_coeffs(w, h, 75, 101);
    let cp_in = HopCommitProfile::derive(w, h, false).unwrap();
    let (planes, _) = cp_in.pack_coeffs(&src, 2).unwrap();
    assert_eq!(planes.len(), HOP_COEFF_PLANES);
    // Recompose every coefficient from the 11 binary planes.
    for (blk_idx, blk) in src.blocks.iter().enumerate() {
        for (f, &orig) in blk.iter().enumerate() {
            let mut shifted = 0i32;
            for l in 0..HOP_COEFF_PLANES {
                shifted |= (((planes[l][blk_idx] >> f) & 1) as i32) << l;
            }
            assert_eq!(shifted - COEFF_OFFSET, i32::from(orig));
        }
    }

    let mut mask = vec![false; src.blocks.len()];
    for i in (0..mask.len()).step_by(5) {
        mask[i] = true;
    }
    let descs = [
        Hop2Desc::Crop {
            in_width: w,
            in_height: h,
            rect: McuRect::new(1, 1, 2, 3),
        },
        Hop2Desc::Redact {
            width: w,
            height: h,
            boxes: vec![McuRect::new(0, 1, 2, 2), McuRect::new(1, 2, 2, 2)],
        },
        Hop2Desc::PixelateMcu {
            width: w,
            height: h,
            boxes: vec![McuRect::new(1, 0, 2, 2)],
        },
        Hop2Desc::PixelateBlocks {
            width: w,
            height: h,
            block_mask: mask.clone(),
        },
    ];

    let mut xof = Shake256::new();
    xof.absorb(b"hop2-operator-consistency");

    for desc in &descs {
        let (ow, oh) = desc.out_dims();
        let cp_out = HopCommitProfile::derive(ow, oh, false).unwrap();
        let op = Hop2SelOp::new(desc, &cp_in, &cp_out).unwrap();
        let out = desc.apply(&src).unwrap();

        // Cross-check directly against zkd-jpeg-core edit functions.
        match desc {
            Hop2Desc::Crop { rect, .. } => assert_eq!(out, crop_mcu(&src, *rect).unwrap()),
            Hop2Desc::Redact { boxes, .. } => assert_eq!(out, redact_mcu(&src, boxes).unwrap()),
            Hop2Desc::PixelateMcu { boxes, .. } => {
                assert_eq!(out, pixelate_mcu(&src, boxes).unwrap())
            }
            Hop2Desc::PixelateBlocks { block_mask, .. } => {
                assert_eq!(out, pixelate_blocks(&src, block_mask).unwrap())
            }
        }

        let ell_in = cp_in.ell_plane();
        let ell_out = cp_out.ell_plane();
        let rho_w: Vec<Fq4> = (0..ell_out).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let sigma_in: Vec<Fq4> = (0..ell_in).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let eta_plane = Fq4::sample_uniform(&mut xof);

        let q = op.build_q_table(&rho_w, ell_in);
        let b_fold = op.build_folded_input(&src, eta_plane, ell_in).unwrap();
        let s_out = op.eval_folded_output(&out, &rho_w, eta_plane).unwrap();
        let (q_eval, z_eval) = op.eval_q_and_zero(&rho_w, &sigma_in);
        assert_eq!(z_eval, op.eval_zero(&rho_w));

        // Inner-product identity: <q, b_fold> + eta^10 * z_zero~(rho_w) == S_out.
        let mut lhs = Fq4::ZERO;
        for (qj, bj) in q.iter().zip(b_fold.iter()) {
            lhs = lhs.add(qj.mul(*bj));
        }
        let rhs = s_out.sub(eta_pow_10(eta_plane).mul(z_eval));
        assert_eq!(lhs, rhs, "selection sum identity failed for mode {}", op.edit_mode_tag);

        // Fast block-factored q_eval matches dense <q, eq(sigma_in)>.
        let eq_s = eq_table_ext(&sigma_in);
        let mut q_dense = Fq4::ZERO;
        for (qj, es) in q.iter().zip(eq_s.iter()) {
            q_dense = q_dense.add(qj.mul(*es));
        }
        assert_eq!(q_eval, q_dense, "block-factored q_eval mismatch for mode {}", op.edit_mode_tag);
    }
}

#[test]
fn hop2_rejects_inadmissible_inputs() {
    assert!(HopCommitProfile::derive(60, 64, false).is_err(), "non-multiple-of-16 width");
    assert!(
        Hop2Desc::Crop {
            in_width: 64,
            in_height: 64,
            rect: McuRect::new(2, 2, 3, 2),
        }
        .validate()
        .is_err(),
        "crop out of bounds"
    );
    assert!(
        Hop2Desc::Crop {
            in_width: 64,
            in_height: 64,
            rect: McuRect::new(0, 0, 0, 2),
        }
        .validate()
        .is_err(),
        "empty crop"
    );
    assert!(
        Hop2Desc::PixelateBlocks {
            width: 64,
            height: 64,
            block_mask: vec![false; 10],
        }
        .validate()
        .is_err(),
        "wrong block_mask length"
    );

    let cp = HopCommitProfile::derive(64, 64, false).unwrap();
    let mut c_hi = Coeffs::zeroed(64, 64).unwrap();
    c_hi.blocks[0][0] = COEFF_MAX + 1;
    assert!(matches!(
        cp.pack_coeffs(&c_hi, 1),
        Err(Hop2Error::CoeffOutOfRange { value: 1024, .. })
    ));
    let mut c_lo = Coeffs::zeroed(64, 64).unwrap();
    c_lo.blocks[3][7] = COEFF_MIN - 1;
    assert!(matches!(
        cp.pack_coeffs(&c_lo, 1),
        Err(Hop2Error::CoeffOutOfRange { value: -1025, .. })
    ));
}

#[test]
fn hop2_crop_64x64_and_256x192() {
    let cases = [
        (
            Hop2Desc::Crop {
                in_width: 64,
                in_height: 64,
                rect: McuRect::new(1, 1, 2, 3),
            },
            false,
            11u64,
        ),
        (
            Hop2Desc::Crop {
                in_width: 64,
                in_height: 64,
                rect: McuRect::new(1, 1, 2, 3),
            },
            true,
            12u64,
        ),
        (
            Hop2Desc::Crop {
                in_width: 256,
                in_height: 192,
                rect: McuRect::new(3, 2, 10, 8),
            },
            false,
            13u64,
        ),
        (
            Hop2Desc::Crop {
                in_width: 256,
                in_height: 192,
                rect: McuRect::new(3, 2, 10, 8),
            },
            true,
            14u64,
        ),
    ];

    for (idx, (desc, zk, seed)) in cases.into_iter().enumerate() {
        let tc = make_case(desc.clone(), zk, seed);
        let (out_coeffs, out_commit, proof) = run_honest(&tc);

        // Run negative checks on 64x64 (both plain & ZK) and 256x192 ZK.
        if idx == 0 || idx == 1 || idx == 3 {
            // 1. One changed output coefficient rejects.
            let mut bad = out_coeffs.clone();
            let mid = bad.blocks.len() / 2;
            bad.blocks[mid][7] = bump_coeff(bad.blocks[mid][7]);
            assert_tampered_output_rejects(&tc, &bad, "changed output coeff");

            // 2. Output taken from a shifted block outside the crop selection rejects.
            let wrong_crop = match &desc {
                Hop2Desc::Crop { in_width, in_height, rect } => Hop2Desc::Crop {
                    in_width: *in_width,
                    in_height: *in_height,
                    rect: McuRect::new(0, 0, rect.mcu_w, rect.mcu_h),
                },
                _ => unreachable!(),
            };
            let shifted_out = wrong_crop.apply(&tc.in_coeffs).unwrap();
            assert_ne!(shifted_out, out_coeffs);
            assert_tampered_output_rejects(&tc, &shifted_out, "block outside crop selection");

            // 3. Wrong descriptor at verification rejects.
            let (ok_wrong_desc, _) = verify_hop2(
                &tc.profile,
                &TEST_BINDING,
                &tc.in_commit.u,
                &out_commit.u,
                &wrong_crop,
                &proof,
                4,
            );
            assert!(!ok_wrong_desc, "{}: wrong crop descriptor must reject", tc.profile.name);

            // 4. Wrong binding rejects.
            let (ok_bind, _) = verify_hop2(
                &tc.profile,
                &[0x99u8; 64],
                &tc.in_commit.u,
                &out_commit.u,
                &desc,
                &proof,
                4,
            );
            assert!(!ok_bind, "{}: wrong binding must reject", tc.profile.name);
        }
    }
}

#[test]
fn hop2_redact_64x64_and_256x192() {
    let cases = [
        (
            Hop2Desc::Redact {
                width: 64,
                height: 64,
                boxes: vec![McuRect::new(1, 1, 2, 2)],
            },
            false,
            21u64,
        ),
        (
            Hop2Desc::Redact {
                width: 64,
                height: 64,
                boxes: vec![McuRect::new(1, 1, 2, 2), McuRect::new(0, 2, 2, 2)],
            },
            true,
            22u64,
        ),
        (
            Hop2Desc::Redact {
                width: 256,
                height: 192,
                boxes: vec![McuRect::new(4, 3, 6, 5)],
            },
            false,
            23u64,
        ),
        (
            Hop2Desc::Redact {
                width: 256,
                height: 192,
                boxes: vec![McuRect::new(4, 3, 6, 5), McuRect::new(2, 1, 3, 4)],
            },
            true,
            24u64,
        ),
    ];

    for (idx, (desc, zk, seed)) in cases.into_iter().enumerate() {
        let tc = make_case(desc.clone(), zk, seed);
        let (out_coeffs, out_commit, proof) = run_honest(&tc);

        if idx == 0 || idx == 1 || idx == 3 {
            // 1. One changed output coefficient inside a redacted MCU rejects.
            let mut bad_inside = out_coeffs.clone();
            let red_mcu = match &desc {
                Hop2Desc::Redact { boxes, .. } => {
                    boxes[0].mcu_y * out_coeffs.mcu_cols + boxes[0].mcu_x
                }
                _ => unreachable!(),
            };
            bad_inside.blocks[red_mcu * MCU_BLOCKS][0] = 1;
            assert_tampered_output_rejects(&tc, &bad_inside, "non-zero coeff inside redacted MCU");

            // 2. Modified block outside the redaction selection rejects (MCU (0, 0) is unredacted).
            let mut bad_outside = out_coeffs.clone();
            bad_outside.blocks[0][3] = bump_coeff(bad_outside.blocks[0][3]);
            assert_tampered_output_rejects(&tc, &bad_outside, "modified block outside redaction");

            // 3. Wrong descriptor (different redaction box) rejects.
            let wrong_desc = Hop2Desc::Redact {
                width: out_coeffs.width,
                height: out_coeffs.height,
                boxes: vec![McuRect::new(0, 0, 1, 1)],
            };
            let (ok_wrong, _) = verify_hop2(
                &tc.profile,
                &TEST_BINDING,
                &tc.in_commit.u,
                &out_commit.u,
                &wrong_desc,
                &proof,
                4,
            );
            assert!(!ok_wrong, "{}: wrong redaction descriptor must reject", tc.profile.name);
        }
    }
}

#[test]
fn hop2_pixelate_64x64_and_256x192() {
    // Build a sparse 8x8 block mask selecting individual Y/Cb/Cr blocks inside 64x64 and 256x192.
    let mut mask_64 = vec![false; (64 / 16) * (64 / 16) * MCU_BLOCKS];
    mask_64[7] = true; // Y01 of MCU (0, 1)
    mask_64[10] = true; // Cb of MCU (0, 1)
    mask_64[35] = true; // Cr of MCU (1, 1)

    let mut mask_256 = vec![false; (256 / 16) * (192 / 16) * MCU_BLOCKS];
    for i in (12..mask_256.len()).step_by(17) {
        mask_256[i] = true;
    }

    let cases = [
        (
            Hop2Desc::PixelateMcu {
                width: 64,
                height: 64,
                boxes: vec![McuRect::new(1, 1, 2, 2)],
            },
            false,
            31u64,
        ),
        (
            Hop2Desc::PixelateMcu {
                width: 64,
                height: 64,
                boxes: vec![McuRect::new(1, 1, 2, 2)],
            },
            true,
            32u64,
        ),
        (
            Hop2Desc::PixelateBlocks {
                width: 64,
                height: 64,
                block_mask: mask_64.clone(),
            },
            false,
            33u64,
        ),
        (
            Hop2Desc::PixelateBlocks {
                width: 64,
                height: 64,
                block_mask: mask_64,
            },
            true,
            34u64,
        ),
        (
            Hop2Desc::PixelateBlocks {
                width: 256,
                height: 192,
                block_mask: mask_256,
            },
            true,
            35u64,
        ),
    ];

    for (idx, (desc, zk, seed)) in cases.into_iter().enumerate() {
        let tc = make_case(desc.clone(), zk, seed);
        let (out_coeffs, out_commit, proof) = run_honest(&tc);

        if idx == 1 || idx == 3 || idx == 4 {
            let sel_blk = match &desc {
                Hop2Desc::PixelateMcu { boxes, .. } => {
                    (boxes[0].mcu_y * out_coeffs.mcu_cols + boxes[0].mcu_x) * MCU_BLOCKS
                }
                Hop2Desc::PixelateBlocks { block_mask, .. } => {
                    block_mask.iter().position(|&b| b).unwrap()
                }
                _ => unreachable!(),
            };

            // 1. Non-zero AC coefficient left in a pixelated block rejects.
            let mut bad_ac = out_coeffs.clone();
            bad_ac.blocks[sel_blk][5] = 1;
            assert_tampered_output_rejects(&tc, &bad_ac, "non-zero AC in pixelated block");

            // 2. Changed DC coefficient in a pixelated block rejects.
            let mut bad_dc = out_coeffs.clone();
            bad_dc.blocks[sel_blk][0] = bump_coeff(bad_dc.blocks[sel_blk][0]);
            assert_tampered_output_rejects(&tc, &bad_dc, "changed DC in pixelated block");

            // 3. Modified block outside the pixelation selection rejects (block 0 is unselected).
            let mut bad_outside = out_coeffs.clone();
            bad_outside.blocks[0][2] = bump_coeff(bad_outside.blocks[0][2]);
            assert_tampered_output_rejects(&tc, &bad_outside, "modified block outside pixelation");

            // 4. Wrong descriptor (different mask/box) rejects.
            let wrong_desc = match &desc {
                Hop2Desc::PixelateMcu { width, height, .. } => Hop2Desc::PixelateMcu {
                    width: *width,
                    height: *height,
                    boxes: vec![McuRect::new(0, 0, 1, 1)],
                },
                Hop2Desc::PixelateBlocks { width, height, block_mask } => {
                    let mut m2 = block_mask.clone();
                    m2[0] = !m2[0];
                    Hop2Desc::PixelateBlocks {
                        width: *width,
                        height: *height,
                        block_mask: m2,
                    }
                }
                _ => unreachable!(),
            };
            let (ok_wrong, _) = verify_hop2(
                &tc.profile,
                &TEST_BINDING,
                &tc.in_commit.u,
                &out_commit.u,
                &wrong_desc,
                &proof,
                4,
            );
            assert!(!ok_wrong, "{}: wrong pixelation descriptor must reject", tc.profile.name);
        }
    }
}

#[test]
fn hop2_zk_hides_claim_and_profile_msis_gate() {
    let desc = Hop2Desc::Redact {
        width: 64,
        height: 64,
        boxes: vec![McuRect::new(1, 1, 2, 2)],
    };
    let tc = make_case(desc.clone(), true, 77);
    let mut rng1 = Shake256Rng::from_seed(b"hop2-zk-rng", &[1u8; 64]);
    let mut rng2 = Shake256Rng::from_seed(b"hop2-zk-rng", &[2u8; 64]);
    let (_, out_commit, p1, _) = prove_hop2(
        &tc.profile,
        &TEST_BINDING,
        &tc.in_commit,
        &tc.in_coeffs,
        &desc,
        tc.in_seed.as_ref(),
        tc.out_seed.as_ref(),
        &mut rng1,
        4,
    )
    .unwrap();
    let (_, _, p2, _) = prove_hop2(
        &tc.profile,
        &TEST_BINDING,
        &tc.in_commit,
        &tc.in_coeffs,
        &desc,
        tc.in_seed.as_ref(),
        tc.out_seed.as_ref(),
        &mut rng2,
        4,
    )
    .unwrap();

    let (Hop2Proof::Zk(z1), Hop2Proof::Zk(z2)) = (&p1, &p2) else {
        panic!("expected ZK proofs");
    };
    assert_ne!(z1.s_out_hat, z2.s_out_hat, "padded claim must vary with prover randomness");
    assert!(verify_hop2(&tc.profile, &TEST_BINDING, &tc.in_commit.u, &out_commit.u, &desc, &p1, 4).0);
    assert!(verify_hop2(&tc.profile, &TEST_BINDING, &tc.in_commit.u, &out_commit.u, &desc, &p2, 4).0);

    // Tampered s_out_hat must reject.
    let mut bad_zk = z1.as_ref().clone();
    bad_zk.s_out_hat = bad_zk.s_out_hat.add(Fq4::ONE);
    assert!(!verify_hop2(
        &tc.profile,
        &TEST_BINDING,
        &tc.in_commit.u,
        &out_commit.u,
        &desc,
        &Hop2Proof::Zk(Box::new(bad_zk)),
        4,
    )
    .0);

    // Every MSIS instance of the profile passes the beta_SVP >= 500 gate, and proof sizes resolve.
    for inst in tc.profile.msis_instances() {
        assert!(msis_instance_passes(&inst), "MSIS gate failed on {}: {inst:?}", inst.name);
    }
    let sz = tc.profile.expected_proof_size().expect("expected proof size");
    assert_eq!(sz.total_bytes, sz.header_bytes + sz.stage2_bytes);

    // Check canonical 12 MP (4000x3008 MCU-aligned) and 30 MP (6000x5008 MCU-aligned) layouts & gate.
    let cp_30 = HopCommitProfile::derive(6000, 5008, true).unwrap();
    assert_eq!((cp_30.m, cp_30.params.r), (32_768, 242));
    assert_eq!((cp_30.params.kappa, cp_30.params.kappa2), (12, 6));
    assert_eq!(cp_30.blind_cols(), 197);

    let cp_12 = HopCommitProfile::derive(4000, 3008, true).unwrap();
    let p_12 = Hop2Profile::derive(&cp_12, &cp_12).expect("12 MP Hop 2 ZK profile must pass gate");
    for inst in p_12.msis_instances() {
        assert!(msis_instance_passes(&inst), "12 MP MSIS failed on {}", inst.name);
    }
}

/// The coefficients read back from a commitment's bit planes equal the committed ones, including
/// the extreme values, at 1 and 3 threads; the planes check accepts exactly the committed planes.
#[test]
fn hop_commitment_unpacks_its_coefficients() {
    let (w, h) = (96, 64);
    let mut src = synthetic_coeffs(w, h, 75, 7);
    src.blocks[0][0] = COEFF_MIN;
    src.blocks[1][63] = COEFF_MAX;
    let cp = HopCommitProfile::derive(w, h, true).unwrap();
    let c = cp.commit(&src, Some(&[3u8; 64]), 2).unwrap();
    for threads in [1, 3] {
        assert_eq!(c.unpack_coeffs(w, h, threads).unwrap(), src);
    }
    assert!(c.unpack_coeffs(w, h + 16, 1).is_err());
    // The block-by-block plane check agrees with the packed planes and catches a flipped bit.
    assert!(cp.planes_encode(&src, &c.packed_planes, 3).unwrap());
    let mut bad = c.packed_planes.clone();
    bad[10][5] ^= 1 << 17;
    assert!(!cp.planes_encode(&src, &bad, 3).unwrap());
    assert!(!cp.planes_encode(&src, &c.packed_planes[..10], 1).unwrap());
}

/// The canonical hop commitment keeps inner rank 12 up to 30 MP, where its two-sided binding
/// instance passes the gate, and raises the rank for larger frames (48 MP needs 13); in every case
/// the chosen rank is the smallest that passes.
#[test]
fn hop_commit_rank_follows_two_sided_gate() {
    use crate::profile::{estimate_msis_core_svp, msis_modulus_log2};
    for (w, h, want) in [(256, 192, 12), (2000, 1504, 12), (3008, 2512, 12), (4000, 2992, 12), (6000, 4992, 12), (8000, 6000, 13)] {
        let cp = HopCommitProfile::derive(w, h, true).unwrap();
        assert_eq!(cp.params.kappa, want, "{w}x{h}");
        let inst = cp.output_binding_instance();
        assert!(msis_instance_passes(&inst), "{w}x{h}: two-sided instance passes");
        if want > HOP_DEFAULT_KAPPA {
            let lower = HopCommitProfile::derive_with_ranks(w, h, want - 1, HOP_DEFAULT_KAPPA2, true).unwrap();
            assert!(!msis_instance_passes(&lower.output_binding_instance()), "{w}x{h}: rank {} fails", want - 1);
        }
        let b = estimate_msis_core_svp(inst.rank, D, msis_modulus_log2(), inst.l2_radius.log2(), None).unwrap().b;
        eprintln!("hop_commit {w}x{h} m={} r={} kappa={} z_bounds={:?} radius={:.4e} block={b}", cp.m, cp.params.r, inst.rank, cp.z_segment_bounds(), inst.l2_radius);
    }
}

/// The structured selection evaluators equal the block-enumerating ones on random points for
/// crops at every border, overlapping, nested, full-width and full-frame boxes, and block masks.
#[test]
fn hop2_selection_transducers_match_linear_scans() {
    let (w, h) = (128usize, 96usize);
    let in_cp = HopCommitProfile::derive(w, h, true).unwrap();
    let mut descs = Vec::new();
    for (x, y, cw, ch) in [(0, 0, 8, 6), (1, 2, 3, 2), (5, 0, 3, 6), (0, 4, 8, 2), (2, 1, 2, 3), (6, 4, 2, 2)] {
        descs.push(Hop2Desc::Crop { in_width: w, in_height: h, rect: McuRect::new(x, y, cw, ch) });
    }
    let box_sets = [
        vec![McuRect::new(1, 1, 3, 2)],
        vec![McuRect::new(0, 0, 8, 1), McuRect::new(5, 2, 3, 4), McuRect::new(6, 3, 1, 1)],
        vec![McuRect::new(0, 0, 8, 6)],
        vec![McuRect::new(2, 1, 2, 4), McuRect::new(3, 2, 3, 1), McuRect::new(0, 5, 8, 1)],
        vec![McuRect::new(7, 0, 1, 6), McuRect::new(0, 0, 1, 6)],
        vec![],
    ];
    for boxes in &box_sets {
        descs.push(Hop2Desc::Redact { width: w, height: h, boxes: boxes.clone() });
        descs.push(Hop2Desc::PixelateMcu { width: w, height: h, boxes: boxes.clone() });
    }
    let n_blocks = (w / 16) * (h / 16) * MCU_BLOCKS;
    descs.push(Hop2Desc::PixelateBlocks {
        width: w,
        height: h,
        block_mask: (0..n_blocks).map(|i| (i * 7919) % 5 < 2).collect(),
    });
    let mut tr = Transcript::new(b"hop2-selection-transducers");
    for desc in &descs {
        let (ow, oh) = desc.out_dims();
        let out_cp = HopCommitProfile::derive(ow, oh, true).unwrap();
        let op = Hop2SelOp::new(desc, &in_cp, &out_cp).unwrap();
        let ell_out = (op.out_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        let ell_in = (op.in_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        for extra in 0..3 {
            let rho = tr.challenge_vec_fq4(b"rho", ell_out + extra);
            let sigma = tr.challenge_vec_fq4(b"sigma", ell_in + (2 - extra));
            assert_eq!(op.eval_zero(&rho), op.eval_zero_linear(&rho), "{desc:?} eval_zero");
            assert_eq!(
                op.eval_q_and_zero(&rho, &sigma),
                op.eval_q_and_zero_linear(&rho, &sigma),
                "{desc:?} eval_q_and_zero"
            );
        }
    }
}

/// The sparse folded-output evaluation equals the coefficient-by-coefficient one.
#[test]
fn hop2_sparse_folded_output_matches_linear_scan() {
    let mut tr = Transcript::new(b"hop2-sparse-output");
    for (w, h, q) in [(64usize, 64usize, 75u8), (128, 96, 95), (48, 32, 30)] {
        let cp = HopCommitProfile::derive(w, h, true).unwrap();
        let desc = Hop2Desc::Redact { width: w, height: h, boxes: vec![McuRect::new(0, 0, 1, 1)] };
        let op = Hop2SelOp::new(&desc, &cp, &cp).unwrap();
        let coeffs = synthetic_coeffs(w, h, q, 7);
        let ell = (op.out_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        for extra in 0..2 {
            let rho = tr.challenge_vec_fq4(b"rho", ell + extra);
            let eta = tr.challenge_fq4(b"eta");
            let want = op.eval_folded_output_linear(&coeffs, &rho, eta).unwrap();
            assert_eq!(op.eval_folded_output(&coeffs, &rho, eta).unwrap(), want);
            assert_eq!(op.eval_folded_output_par(&coeffs, &rho, eta, 3).unwrap(), want);
        }
    }
}

/// The streaming selection `SC1` gives the same masked proof, point and finals as the explicit
/// `q_sel` and `b_fold` tables (crop, redaction, both pixelations, every edit with DC-only
/// blocks; one and several threads).
#[test]
fn hop2_streaming_sel_sc1_matches_tables() {
    use crate::hop2::SelSc1;
    use crate::sumcheck_ext::{prove_masked_sc1_fq4_tables_ext, prove_masked_sc1_source, UniSumMask4};
    let (w, h) = (128usize, 96usize);
    let in_cp = HopCommitProfile::derive(w, h, true).unwrap();
    let n_blocks = (w / 16) * (h / 16) * MCU_BLOCKS;
    let boxes = vec![McuRect::new(2, 1, 2, 4), McuRect::new(3, 2, 3, 1)];
    let descs = [
        Hop2Desc::Crop { in_width: w, in_height: h, rect: McuRect::new(1, 2, 3, 2) },
        Hop2Desc::Crop { in_width: w, in_height: h, rect: McuRect::new(0, 0, 1, 1) },
        Hop2Desc::Redact { width: w, height: h, boxes: boxes.clone() },
        Hop2Desc::PixelateMcu { width: w, height: h, boxes },
        Hop2Desc::PixelateBlocks { width: w, height: h, block_mask: (0..n_blocks).map(|i| (i * 7919) % 5 < 2).collect() },
    ];
    let coeffs = synthetic_coeffs(w, h, 90, 3);
    let mut seed_tr = Transcript::new(b"hop2-sel-sc1-stream");
    for desc in &descs {
        let (ow, oh) = desc.out_dims();
        let out_cp = HopCommitProfile::derive(ow, oh, true).unwrap();
        let op = Hop2SelOp::new(desc, &in_cp, &out_cp).unwrap();
        let ell_out = (op.out_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        let ell_in = (op.in_blocks * 64).next_power_of_two().trailing_zeros() as usize + 1;
        let rho = seed_tr.challenge_vec_fq4(b"rho", ell_out);
        let eta = seed_tr.challenge_fq4(b"eta");
        let delta = seed_tr.challenge_fq4(b"delta");
        let mut rng = Shake256Rng::from_seed(b"hop2-sel-sc1-mask", &[3u8; 64]);
        let mask = UniSumMask4::sample_uniform(&mut rng, ell_in);
        let mut tr_a = Transcript::new(b"sel-sc1");
        let want = prove_masked_sc1_fq4_tables_ext(
            op.build_q_table(&rho, ell_in),
            op.build_folded_input(&coeffs, eta, ell_in).unwrap(),
            &mask,
            delta,
            &mut tr_a,
            3,
        );
        for th in [1usize, 5] {
            let mut tr_b = Transcript::new(b"sel-sc1");
            let mut src = SelSc1::new(&op, &coeffs, &rho, eta, ell_in, th).unwrap();
            let got = prove_masked_sc1_source(ell_in, &mut src, &mask, delta, &mut tr_b);
            assert!(got.proof == want.proof, "{desc:?} proof");
            assert!(got.sigma == want.sigma && got.rho == want.rho && got.e_final == want.e_final, "{desc:?} point");
            assert!(got.q_t_eval == want.q_t_eval && got.v_eval == want.v_eval, "{desc:?} finals");
            assert!(got.mask_eval == want.mask_eval, "{desc:?} mask");
        }
    }
}
