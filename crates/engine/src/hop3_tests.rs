use super::*;
use crate::dct_proof::{prove_dct, verify_dct, DctDesc, DctProfile, RgbCommitProfile};
use crate::rangeproof::build_col_masks_from_packed_planes;
use zkd_jpeg_core::{
    crop_mcu, downscale_2x, encode_coeffs, pixelate_blocks, pixelate_mcu, redact_mcu, requantize,
    write_baseline_jpeg, DownscaleOperator, McuRect, QuantTables,
};

const HOP3_BINDING: [u8; 64] = [0xC3u8; 64];

fn synth_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rgb.push(((x * 239 / width.max(1) + y * 89 / height.max(1) + (s as usize & 31)) & 255) as u8);
            rgb.push((((x * 3 + y * 9) + ((s >> 8) as usize & 31)) & 255) as u8);
            rgb.push((255usize.saturating_sub(y * 179 / height.max(1)) ^ ((s >> 16) as usize & 31)) as u8);
        }
    }
    rgb
}

fn synth_coeffs(width: usize, height: usize, quality: u8, seed: u64) -> Coeffs {
    let rgb = synth_rgb(width, height, seed);
    let qt = QuantTables::from_quality(quality).unwrap();
    encode_coeffs(&rgb, width, height, &qt).unwrap()
}

#[test]
fn hop3_jpeg_ref_canonical_roundtrip_and_rejection() {
    for (w, h, q, seed) in [(64usize, 64usize, 75u8, 11u64), (256, 192, 90, 22)] {
        let qt = QuantTables::from_quality(q).unwrap();
        let coeffs = synth_coeffs(w, h, q, seed);
        let jpeg = write_baseline_jpeg(&coeffs, &qt).unwrap();

        let decoded = decode_canonical_baseline_jpeg(&jpeg).expect("canonical JPEG must decode");
        assert_eq!(decoded.coeffs, coeffs);
        assert_eq!(decoded.qtables, qt);
        assert_eq!(decoded.restart_interval, 0);

        // Full RGB decode through jpeg-ref succeeds with matching dimensions.
        let rgb_out = jpeg_ref::decode(&jpeg).expect("jpeg-ref RGB decode must succeed");
        assert_eq!(rgb_out.width as usize, w);
        assert_eq!(rgb_out.height as usize, h);
        assert_eq!(rgb_out.data.len(), w * h * 3);

        // Trailing bytes after EOI must reject.
        let mut trailing = jpeg.clone();
        trailing.push(0x00);
        assert!(matches!(
            decode_canonical_baseline_jpeg(&trailing),
            Err(Hop3Error::NonCanonicalJpeg(_))
        ));

        // Truncated JPEG must reject.
        assert!(decode_canonical_baseline_jpeg(&jpeg[..jpeg.len() - 4]).is_err());
    }
}

#[test]
fn hop3_identity_and_sel_edits_64x64_and_256x192() {
    let q75 = QuantTables::from_quality(75).unwrap();
    let q85 = QuantTables::from_quality(85).unwrap();

    // 1. End-to-end DCT -> Hop 3 Identity at 64x64 ZK (verifies seamless 11-plane handoff).
    {
        let w = 64usize;
        let h = 64usize;
        let rgb = synth_rgb(w, h, 301);
        let dct_desc = DctDesc::from_quality(w, h, 75).unwrap();
        let rgb_cp = RgbCommitProfile::derive(w, h, true).unwrap();
        let hop_cp = HopCommitProfile::derive(w, h, true).unwrap();
        let dct_prof = DctProfile::derive(&rgb_cp, &hop_cp, dct_desc.rem_planes().unwrap()).unwrap();
        let hop3_prof = Hop3SelProfile::derive(&hop_cp).unwrap();

        let w_seed = [0x21u8; zk::SECRET_SEED_BYTES];
        let u1_seed = [0x42u8; zk::SECRET_SEED_BYTES];
        let rgb_commit = rgb_cp.commit(&rgb, Some(&w_seed), 4).unwrap();
        let mut rng = Shake256Rng::from_seed(b"dct-to-hop3-rng", &[0x19u8; 64]);

        let (c1, u1_commit, dct_pf) = prove_dct(
            &dct_prof, &HOP3_BINDING, &rgb_commit, &rgb, &dct_desc, Some(&w_seed), Some(&u1_seed),
            &mut rng, 4,
        )
        .unwrap();
        assert!(verify_dct(&dct_prof, &HOP3_BINDING, &rgb_commit.u, &u1_commit.u, &dct_desc, &dct_pf, 4));

        let id_desc = Hop3SelDesc::Identity { width: w, height: h, qtables: q75.clone() };
        let (jpeg, out_c, h3_pf) = prove_hop3_sel(
            &hop3_prof, &HOP3_BINDING, &u1_commit, &c1, &id_desc, Some(&u1_seed), &mut rng, 4,
        )
        .unwrap();
        assert_eq!(out_c, c1);
        assert!(verify_hop3_sel(&hop3_prof, &HOP3_BINDING, &u1_commit.u, &id_desc, &jpeg, &h3_pf, 4));
        assert_eq!(decode_canonical_baseline_jpeg(&jpeg).unwrap().coeffs, c1);
    }

    // 2. Identity, Crop, Redact, PixelateMcu, PixelateBlocks at 64x64 and 256x192 (non-ZK and ZK).
    let mut blk_mask_64 = vec![false; 4 * 4 * MCU_BLOCKS];
    blk_mask_64[0] = true;
    blk_mask_64[17] = true;
    blk_mask_64[70] = true;

    let cases: Vec<(Hop3SelDesc, bool, u64)> = vec![
        (Hop3SelDesc::Identity { width: 64, height: 64, qtables: q75.clone() }, false, 401),
        (Hop3SelDesc::Identity { width: 256, height: 192, qtables: q75.clone() }, false, 407),
        (Hop3SelDesc::Identity { width: 256, height: 192, qtables: q75.clone() }, true, 402),
        (
            Hop3SelDesc::Crop {
                in_width: 256,
                in_height: 192,
                rect: McuRect::new(2, 1, 10, 8),
                qtables: q75.clone(),
            },
            true,
            403,
        ),
        (
            Hop3SelDesc::Redact {
                width: 64,
                height: 64,
                boxes: vec![McuRect::new(1, 1, 2, 2)],
                qtables: q75.clone(),
            },
            true,
            404,
        ),
        (
            Hop3SelDesc::PixelateMcu {
                width: 64,
                height: 64,
                boxes: vec![McuRect::new(0, 2, 3, 2)],
                qtables: q75.clone(),
            },
            false,
            405,
        ),
        (
            Hop3SelDesc::PixelateBlocks {
                width: 64,
                height: 64,
                block_mask: blk_mask_64,
                qtables: q75.clone(),
            },
            true,
            406,
        ),
    ];

    for (desc, zk, seed) in cases {
        let (iw, ih) = desc.in_dims();
        let in_cp = HopCommitProfile::derive(iw, ih, zk).unwrap();
        let prof = Hop3SelProfile::derive(&in_cp).unwrap();
        for inst in prof.msis_instances() {
            assert!(msis_instance_passes(&inst), "{}: MSIS failed on {}", prof.name, inst.name);
        }
        let in_coeffs = synth_coeffs(iw, ih, 75, seed);
        let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
        let in_commit = in_cp.commit(&in_coeffs, in_seed.as_ref(), 4).unwrap();
        let mut rng = Shake256Rng::from_seed(b"hop3-sel-rng", &[0x55u8; 64]);

        let (jpeg, out_coeffs, pf) = prove_hop3_sel(
            &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &desc, in_seed.as_ref(), &mut rng, 4,
        )
        .expect("honest Hop 3 sel must succeed");
        assert!(verify_hop3_sel(&prof, &HOP3_BINDING, &in_commit.u, &desc, &jpeg, &pf, 4));

        // Decoded JPEG matches zkd-jpeg-core edit bit-for-bit.
        let decoded = decode_canonical_baseline_jpeg(&jpeg).unwrap();
        let expected = match &desc {
            Hop3SelDesc::Identity { .. } => in_coeffs.clone(),
            Hop3SelDesc::Crop { rect, .. } => crop_mcu(&in_coeffs, *rect).unwrap(),
            Hop3SelDesc::Redact { boxes, .. } => redact_mcu(&in_coeffs, boxes).unwrap(),
            Hop3SelDesc::PixelateMcu { boxes, .. } => pixelate_mcu(&in_coeffs, boxes).unwrap(),
            Hop3SelDesc::PixelateBlocks { block_mask, .. } => {
                pixelate_blocks(&in_coeffs, block_mask).unwrap()
            }
        };
        assert_eq!(out_coeffs, expected);
        assert_eq!(decoded.coeffs, expected);

        // Negatives on 64x64 cases:
        if iw == 64 {
            // 1. One changed coefficient in public JPEG rejects (even with freshly re-run prover).
            let mut bad_c = out_coeffs.clone();
            bad_c.blocks[0][0] = if bad_c.blocks[0][0] < COEFF_MAX {
                bad_c.blocks[0][0] + 1
            } else {
                bad_c.blocks[0][0] - 1
            };
            let bad_jpeg = write_baseline_jpeg(&bad_c, desc.qtables()).unwrap();
            assert!(!verify_hop3_sel(&prof, &HOP3_BINDING, &in_commit.u, &desc, &bad_jpeg, &pf, 4));
            if let Ok(bad_pf) = prove_hop3_sel_against_jpeg(
                &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &desc, &bad_jpeg, in_seed.as_ref(),
                &mut rng, 4, None,
            ) {
                assert!(
                    !verify_hop3_sel(&prof, &HOP3_BINDING, &in_commit.u, &desc, &bad_jpeg, &bad_pf, 4),
                    "changed JPEG coeff must reject"
                );
            }

            // 2. Wrong quality table in public JPEG rejects.
            let wrong_q_jpeg = write_baseline_jpeg(&out_coeffs, &q85).unwrap();
            assert!(!verify_hop3_sel(&prof, &HOP3_BINDING, &in_commit.u, &desc, &wrong_q_jpeg, &pf, 4));
        }
    }
}

#[test]
fn hop3_div_requantize_and_downscale2x_64x64_and_256x192() {
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let q85 = QuantTables::from_quality(85).unwrap();

    for (desc, zk, seed) in [
        (
            Hop3DivDesc::Requantize { width: 64, height: 64, q_in: q90.clone(), q_out: q75.clone() },
            false,
            501u64,
        ),
        (
            Hop3DivDesc::Requantize { width: 64, height: 64, q_in: q90.clone(), q_out: q75.clone() },
            true,
            502,
        ),
        (
            Hop3DivDesc::Requantize { width: 256, height: 192, q_in: q90.clone(), q_out: q75.clone() },
            true,
            503,
        ),
        (
            Hop3DivDesc::Downscale2x {
                in_width: 64,
                in_height: 64,
                scale_shift: 16,
                q_in: q90.clone(),
                q_out: q75.clone(),
            },
            true,
            504,
        ),
        (
            Hop3DivDesc::Downscale2x {
                in_width: 256,
                in_height: 192,
                scale_shift: 12,
                q_in: q90.clone(),
                q_out: q75.clone(),
            },
            true,
            505,
        ),
    ] {
        let (iw, ih) = desc.in_dims();
        let (ow, oh) = desc.out_dims();
        let l_rem = desc.rem_planes().unwrap();
        let in_cp = HopCommitProfile::derive(iw, ih, zk).unwrap();
        let prof = Hop3DivProfile::derive(&in_cp, ow, oh, l_rem).unwrap();
        for inst in prof.msis_instances() {
            assert!(msis_instance_passes(&inst), "{}: MSIS failed on {}", prof.name, inst.name);
        }

        let in_coeffs = synth_coeffs(iw, ih, 90, seed);
        let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
        let in_commit = in_cp.commit(&in_coeffs, in_seed.as_ref(), 4).unwrap();
        let mut rng = Shake256Rng::from_seed(b"hop3-div-rng", &[0x66u8; 64]);

        let (jpeg, out_coeffs, pf) = prove_hop3_div(
            &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &desc, in_seed.as_ref(), &mut rng, 4,
        )
        .expect("honest Hop 3 div must succeed");
        assert!(verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &jpeg, &pf, 4));

        // Decoded JPEG matches zkd-jpeg-core bit-for-bit.
        let decoded = decode_canonical_baseline_jpeg(&jpeg).unwrap();
        let expected = match &desc {
            Hop2DivDesc::Requantize { q_in, q_out, .. } => requantize(&in_coeffs, q_in, q_out).unwrap().coeffs,
            Hop2DivDesc::OrientTone { orient, tone, q_in, q_out, .. } => {
                zkd_jpeg_core::orient_tone_requantize(&in_coeffs, *orient, tone, q_in, q_out).unwrap().coeffs
            }
            Hop2DivDesc::Downscale2x { scale_shift, q_in, q_out, .. } => {
                let c = DownscaleOperator::new(*scale_shift)
                    .unwrap()
                    .downscale_2x(&in_coeffs, q_in, q_out)
                    .unwrap()
                    .coeffs;
                if *scale_shift == zkd_jpeg_core::DEFAULT_SCALE_SHIFT {
                    assert_eq!(c, downscale_2x(&in_coeffs, q_in, q_out).unwrap().coeffs);
                }
                c
            }
        };
        assert_eq!(out_coeffs, expected);
        assert_eq!(decoded.coeffs, expected);

        // Negatives on 64x64 ZK Requantize (covers coeff, rem bit, top-plane overflow, wrong Q_out):
        if iw == 64 && zk && matches!(desc, Hop2DivDesc::Requantize { .. }) {
            let op = prof.operator(&desc).unwrap();
            let pr = &prof.rem_params;
            let (_, rems) = op.apply_with_remainders(&in_coeffs).unwrap();
            let (rem_packed, rem_masks) =
                op.pack_remainders(&rems, pr.m, prof.r_plane_rem, 4).unwrap();

            // 1. One changed coefficient in public JPEG rejects.
            let mut bad_c = out_coeffs.clone();
            bad_c.blocks[1][2] += 1;
            let bad_jpeg = write_baseline_jpeg(&bad_c, desc.q_out()).unwrap();
            if let Ok(bad_pf) = prove_hop3_div_with_packed_witness(
                &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &rem_packed, &rem_masks, &desc,
                &bad_jpeg, in_seed.as_ref(), &mut rng, 4,
            ) {
                assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &bad_jpeg, &bad_pf, 4));
            }

            // 2. One changed remainder bit rejects.
            let mut flip_packed = rem_packed.clone();
            flip_packed[0][0] ^= 1u64 << 3;
            let flip_masks =
                build_col_masks_from_packed_planes(&flip_packed, pr.m, prof.r_plane_rem, 4);
            if let Ok(bad_pf) = prove_hop3_div_with_packed_witness(
                &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &flip_packed, &flip_masks, &desc,
                &jpeg, in_seed.as_ref(), &mut rng, 4,
            ) {
                assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &jpeg, &bad_pf, 4));
            }

            // 3. Top-plane remainder overflow test (Q75 luma[1] = 6, non-power-of-two, rem' = rem + 6):
            let q1 = u64::from(q75.luma[1]);
            let mut ov_c = out_coeffs.clone();
            ov_c.blocks[0][1] -= 1;
            let ov_jpeg = write_baseline_jpeg(&ov_c, desc.q_out()).unwrap();
            let rem_ov = rems[0][1] + q1;
            let mut ov_packed = rem_packed.clone();
            for j in 0..l_rem {
                let bit = (rem_ov >> j) & 1;
                ov_packed[j][0] = (ov_packed[j][0] & !(1u64 << 1)) | (bit << 1);
            }
            let ov_masks = build_col_masks_from_packed_planes(&ov_packed, pr.m, prof.r_plane_rem, 4);
            if let Ok(bad_pf) = prove_hop3_div_with_packed_witness(
                &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &ov_packed, &ov_masks, &desc,
                &ov_jpeg, in_seed.as_ref(), &mut rng, 4,
            ) {
                assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &ov_jpeg, &bad_pf, 4));
            }

            // 4. Wrong quality table rejects (Q85 also has L_rem = 6).
            let wrong_desc =
                Hop3DivDesc::Requantize { width: 64, height: 64, q_in: q90.clone(), q_out: q85.clone() };
            assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &wrong_desc, &jpeg, &pf, 4));
        }
    }
}

#[test]
fn hop3_profile_sizes_and_msis_across_resolutions() {
    for (label, w, h, zk) in [
        ("hop3_sel_64x64_plain", 64usize, 64usize, false),
        ("hop3_sel_64x64_zk", 64, 64, true),
        ("hop3_sel_256x192_zk", 256, 192, true),
        ("hop3_sel_12mp_zk", 4000, 3008, true),
        ("hop3_sel_30mp_zk", 6000, 5008, true),
    ] {
        let cp = HopCommitProfile::derive(w, h, zk).unwrap();
        let prof = Hop3SelProfile::derive(&cp).expect(label);
        for inst in prof.msis_instances() {
            assert!(msis_instance_passes(&inst), "{label}: MSIS failed on {}", inst.name);
        }
        let sz = prof.expected_proof_size().unwrap();
        eprintln!(
            "HOP3_SEL_PROFILE {label}: in=({},{}) N0={} W0={} hdr={} stage2={} total={}",
            cp.m, cp.params.r, prof.layout.num_vars, prof.beta_0(), sz.header_bytes, sz.stage2_bytes, sz.total_bytes
        );
    }

    for (label, iw, ih, ow, oh, l_rem, zk) in [
        ("hop3_req_64x64_q75_zk", 64usize, 64usize, 64usize, 64usize, 6usize, true),
        ("hop3_req_256x192_q75_zk", 256, 192, 256, 192, 6, true),
        ("hop3_ds2x_256x192_k12_q75_zk", 256, 192, 128, 96, 18, true),
        ("hop3_ds2x_12mp_k16_q75_zk", 4000, 3008, 2000, 1504, 22, true),
        ("hop3_ds2x_30mp_k16_q75_zk", 6016, 5024, 3008, 2512, 22, true),
    ] {
        let cp = HopCommitProfile::derive(iw, ih, zk).unwrap();
        let prof = Hop3DivProfile::derive(&cp, ow, oh, l_rem).expect(label);
        for inst in prof.msis_instances() {
            assert!(msis_instance_passes(&inst), "{label}: MSIS failed on {}", inst.name);
        }
        let sz = prof.expected_proof_size().unwrap();
        eprintln!(
            "HOP3_DIV_PROFILE {label}: in=({},{}) rem=({},{},L={}) N0={} W0={} hdr={} stage2={} total={}",
            cp.m, cp.params.r, prof.rem_params.m, prof.rem_params.r, l_rem,
            prof.layout.num_vars, prof.beta_0(), sz.header_bytes, sz.stage2_bytes, sz.total_bytes
        );
    }
}

/// The structured Hop 3 evaluators (identity, crop, boxes; requantization and downscale offsets)
/// equal the block-enumerating ones on random points.
#[test]
fn hop3_transducers_match_linear_scans() {
    let q75 = QuantTables::from_quality(75).unwrap();
    let q90 = QuantTables::from_quality(90).unwrap();
    let (w, h) = (128usize, 96usize);
    let in_cp = HopCommitProfile::derive(w, h, true).unwrap();
    let boxes = vec![McuRect::new(1, 1, 3, 2), McuRect::new(2, 2, 6, 4)];
    let n_blocks = (w / 16) * (h / 16) * 6;
    let mut tr = Transcript::new(b"hop3-transducers");
    for desc in [
        Hop3SelDesc::Identity { width: w, height: h, qtables: q75.clone() },
        Hop3SelDesc::Crop { in_width: w, in_height: h, rect: McuRect::new(3, 1, 4, 5), qtables: q75.clone() },
        Hop3SelDesc::Redact { width: w, height: h, boxes: boxes.clone(), qtables: q75.clone() },
        Hop3SelDesc::PixelateMcu { width: w, height: h, boxes: boxes.clone(), qtables: q75.clone() },
        Hop3SelDesc::PixelateBlocks {
            width: w,
            height: h,
            block_mask: (0..n_blocks).map(|i| i % 3 == 1).collect(),
            qtables: q75.clone(),
        },
    ] {
        let op = Hop3SelOp::new(&desc, &in_cp).unwrap();
        let ell_in = (op.sel.in_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        for extra in 0..2 {
            let rho = tr.challenge_vec_fq4(b"rho", op.ell_out + extra);
            let sigma = tr.challenge_vec_fq4(b"sigma", ell_in + 1 - extra);
            assert_eq!(op.sel.eval_zero(&rho), op.sel.eval_zero_linear(&rho), "{desc:?}");
            assert_eq!(op.sel.eval_q_and_zero(&rho, &sigma), op.sel.eval_q_and_zero_linear(&rho, &sigma), "{desc:?}");
        }
    }
    let tone = zkd_jpeg_core::LinearTone { gain_num_luma: 7, gain_num_chroma: 5, gain_den: 4, dc_offset_luma: -3 };
    for desc in [
        Hop3DivDesc::Requantize { width: w, height: h, q_in: q90.clone(), q_out: q75.clone() },
        Hop3DivDesc::Downscale2x { in_width: w, in_height: h, scale_shift: 12, q_in: q90.clone(), q_out: q75.clone() },
        Hop3DivDesc::OrientTone { in_width: w, in_height: h, orient: zkd_jpeg_core::Orientation::Rot90, tone, q_in: q90.clone(), q_out: q75.clone() },
        Hop3DivDesc::OrientTone { in_width: w, in_height: h, orient: zkd_jpeg_core::Orientation::FlipV, tone, q_in: q90.clone(), q_out: q75.clone() },
    ] {
        let op = Hop3DivOp::new(&desc, &in_cp).unwrap();
        let ell_out = (op.out_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        let ell_in = (op.in_blocks * 64).next_power_of_two().trailing_zeros() as usize;
        let rho = tr.challenge_vec_fq4(b"rho", ell_out);
        let sigma = tr.challenge_vec_fq4(b"sigma", ell_in);
        assert_eq!(op.eval_offset(&rho), op.eval_offset_linear(&rho));
        assert_eq!(op.eval_q_and_offset(&rho, &sigma), op.eval_q_and_offset_linear(&rho, &sigma));
    }
}

#[test]
fn hop3_rejects_noncanonical_jpeg_encodings() {
    let (width, height) = (64, 64);
    let qt = QuantTables::from_quality(75).unwrap();
    let coeffs = Coeffs::zeroed(width, height).unwrap();
    let cp = HopCommitProfile::derive(width, height, false).unwrap();
    let profile = Hop3SelProfile::derive(&cp).unwrap();
    let commitment = cp.commit(&coeffs, None, 4).unwrap();
    let desc = Hop3SelDesc::Identity { width, height, qtables: qt.clone() };
    let mut rng = Shake256Rng::from_seed(b"canonical-jpeg-test", &[0x31; 64]);
    let (jpeg, _, proof) = prove_hop3_sel(
        &profile, &HOP3_BINDING, &commitment, &coeffs, &desc, None, &mut rng, 4,
    ).unwrap();
    assert!(verify_hop3_sel(&profile, &HOP3_BINDING, &commitment.u, &desc, &jpeg, &proof, 4));

    let mut com = jpeg.clone();
    com.splice(2..2, [0xff, 0xfe, 0x00, 0x04, b'h', b'i']);
    let mut app1 = jpeg.clone();
    app1.splice(2..2, [0xff, 0xe1, 0x00, 0x04, b'h', b'i']);
    let mut fill = jpeg.clone();
    fill.insert(2, 0xff);
    let restart = zkd_jpeg_core::write_baseline_jpeg_with_restart(&coeffs, &qt, 1).unwrap();

    // The first all-zero luminance block uses ZRL before EOB. All remaining blocks use EOB.
    let mut bits = String::new();
    for mcu in 0..coeffs.mcu_count() {
        for block in 0..4 {
            bits.push_str("00"); // Luminance DC category zero.
            if mcu == 0 && block == 0 {
                bits.push_str("11111111001"); // Luminance ZRL.
            }
            bits.push_str("1010"); // Luminance EOB.
        }
        bits.push_str("00000000"); // Two chrominance blocks, each DC zero and EOB.
    }
    while !bits.len().is_multiple_of(8) {
        bits.push('1');
    }
    let mut ecs = Vec::new();
    for chunk in bits.as_bytes().as_chunks::<8>().0 {
        let byte = chunk.iter().fold(0u8, |v, bit| (v << 1) | (bit - b'0'));
        ecs.push(byte);
        if byte == 0xff {
            ecs.push(0);
        }
    }
    let parsed = jpeg_ref::parse::parse_jpeg(&jpeg).unwrap();
    let mut zrl = jpeg.clone();
    zrl.splice(parsed.ecs_range, ecs);

    for (name, variant) in [("COM", com), ("APP1", app1), ("fill", fill), ("restart", restart), ("ZRL", zrl)] {
        let parsed = jpeg_ref::parse::parse_jpeg(&variant).unwrap();
        let decoded = jpeg_ref::entropy::decode_ecs_blocks(&variant, &parsed).unwrap();
        assert_eq!(Coeffs::from_zigzag_blocks(width, height, &decoded.blocks).unwrap(), coeffs, "{name}");
        assert!(decode_canonical_baseline_jpeg(&variant).is_err(), "{name}");
        assert!(!verify_hop3_sel(&profile, &HOP3_BINDING, &commitment.u, &desc, &variant, &proof, 4), "{name}");
    }
}

#[test]
fn metadata_canonical_placement_and_limits() {
    use zkd_jpeg_core::{MetadataSegment, write_baseline_jpeg_with_metadata};
    let qt = QuantTables::from_quality(75).unwrap();
    let coeffs = synth_coeffs(16, 16, 75, 11);
    let old = write_baseline_jpeg(&coeffs, &qt).unwrap();
    assert_eq!(old, write_baseline_jpeg_with_metadata(&coeffs, &qt, &[]).unwrap());
    assert!(decode_canonical_baseline_jpeg(&old).unwrap().metadata.is_empty());
    let segments = vec![MetadataSegment { marker: 1, payload: vec![7, 8] }, MetadataSegment { marker: 2, payload: vec![9] }, MetadataSegment { marker: 13, payload: vec![10] }];
    let jpeg = write_baseline_jpeg_with_metadata(&coeffs, &qt, &segments).unwrap();
    assert_eq!(decode_canonical_baseline_jpeg(&jpeg).unwrap().metadata, segments);
    let mut late = old.clone();
    late.splice(89..89, [0xff, 0xe1, 0, 4, 7, 8]);
    assert!(decode_canonical_baseline_jpeg(&late).is_err());
    assert!(write_baseline_jpeg_with_metadata(&coeffs, &qt, &[MetadataSegment { marker: 1, payload: vec![0; 65_534] }]).is_err());
    assert!(write_baseline_jpeg_with_metadata(&coeffs, &qt, &[MetadataSegment { marker: 3, payload: vec![] }]).is_err());
    let largest = [MetadataSegment { marker: 2, payload: vec![0; 65_533] }];
    assert_eq!(decode_canonical_baseline_jpeg(&write_baseline_jpeg_with_metadata(&coeffs, &qt, &largest).unwrap()).unwrap().metadata, largest);
}

/// `Exif\0\0` payload with a TIFF header and an IFD0 holding a `Make` entry and, if given, an
/// orientation entry (`SHORT`, count 1).
fn exif_payload(big: bool, orientation: Option<u16>) -> Vec<u8> {
    let w16 = |v: u16| if big { v.to_be_bytes() } else { v.to_le_bytes() };
    let w32 = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
    let mut entries = vec![(0x010fu16, 2u16, 4u32, 0x4142u16)];
    entries.extend(orientation.map(|v| (0x0112, 3, 1, v)));
    let mut out = b"Exif\0\0".to_vec();
    out.extend_from_slice(if big { b"MM" } else { b"II" });
    out.extend_from_slice(&w16(42));
    out.extend_from_slice(&w32(8));
    out.extend_from_slice(&w16(entries.len() as u16));
    for (tag, ty, n, value) in entries {
        out.extend_from_slice(&w16(tag));
        out.extend_from_slice(&w16(ty));
        out.extend_from_slice(&w32(n));
        out.extend_from_slice(&w16(value));
        out.extend_from_slice(&[0, 0]);
    }
    out.extend_from_slice(&w32(0));
    out
}

/// Published metadata may not set a display orientation other than the identity: the decoder
/// (and so every verifier) rejects such a file, the writer and the provers refuse to emit it, and
/// a proof made against such a statement does not verify. ICC profiles are not interpreted.
#[test]
fn metadata_display_orientation_policy() {
    use zkd_jpeg_core::{write_baseline_jpeg_with_metadata, MetadataSegment};
    let (width, height) = (32, 16);
    let qt = QuantTables::from_quality(75).unwrap();
    let coeffs = synth_coeffs(width, height, 75, 23);
    let plain = write_baseline_jpeg(&coeffs, &qt).unwrap();
    // Insert the segments after `SOI || APP0`, where the canonical writer places them.
    let splice = |segments: &[MetadataSegment]| {
        let mut jpeg = plain.clone();
        let mut at = 20;
        for seg in segments {
            let mut bytes = vec![0xff, 0xe0 + seg.marker];
            bytes.extend_from_slice(&((seg.payload.len() + 2) as u16).to_be_bytes());
            bytes.extend_from_slice(&seg.payload);
            let n = bytes.len();
            jpeg.splice(at..at, bytes);
            at += n;
        }
        jpeg
    };
    let app = |marker: u8, payload: Vec<u8>| MetadataSegment { marker, payload };
    let xmp = |value: &str| {
        let mut p = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:Description tiff:Orientation=\"".to_vec();
        p.extend_from_slice(value.as_bytes());
        p.extend_from_slice(b"\"/></x:xmpmeta>");
        p
    };
    let rotated_le = exif_payload(false, Some(6));
    // The orientation tag follows the `Make` entry at bytes 28..30 of the payload.
    let accepted: Vec<Vec<MetadataSegment>> = vec![
        vec![],
        vec![app(1, exif_payload(false, Some(1)))],
        vec![app(1, exif_payload(true, Some(1)))],
        vec![app(1, exif_payload(false, None)), app(13, b"Photoshop 3.0\0iptc".to_vec())],
        vec![app(1, exif_payload(true, None))],
        vec![app(1, rotated_le[..28].to_vec())],
        vec![app(1, xmp("1"))],
        vec![app(1, b"Exif\0\0test".to_vec())],
        vec![app(2, [&b"ICC_PROFILE\0\x01\x01"[..], &exif_payload(false, Some(6))].concat())],
    ];
    let rejected: Vec<Vec<MetadataSegment>> = vec![
        vec![app(1, exif_payload(false, Some(2)))],
        vec![app(1, exif_payload(true, Some(2)))],
        vec![app(1, exif_payload(true, Some(8)))],
        vec![app(1, exif_payload(false, Some(1))), app(1, exif_payload(false, Some(3)))],
        vec![app(1, rotated_le[..30].to_vec())],
        vec![app(1, rotated_le[..rotated_le.len() - 6].to_vec())],
        vec![app(1, xmp("6"))],
        vec![app(1, exif_payload(false, Some(1))), app(1, xmp("2"))],
    ];
    for segments in &accepted {
        let jpeg = splice(segments);
        assert_eq!(write_baseline_jpeg_with_metadata(&coeffs, &qt, segments).unwrap(), jpeg);
        assert_eq!(decode_canonical_baseline_jpeg(&jpeg).unwrap().metadata, *segments);
        assert_eq!(decode_canonical_baseline_jpeg_ref(&jpeg).unwrap().metadata, *segments);
    }
    for segments in &rejected {
        let jpeg = splice(segments);
        assert!(write_baseline_jpeg_with_metadata(&coeffs, &qt, segments).is_err());
        assert!(matches!(decode_canonical_baseline_jpeg(&jpeg), Err(Hop3Error::NonCanonicalJpeg(_))));
        assert!(decode_canonical_baseline_jpeg_ref(&jpeg).is_err());
    }

    // End to end at Hop 3: a proof bound to an orientation-changing statement does not verify,
    // and the prover refuses to make one.
    let cp = HopCommitProfile::derive(width, height, false).unwrap();
    let profile = Hop3SelProfile::derive(&cp).unwrap();
    let commitment = cp.commit(&coeffs, None, 4).unwrap();
    let desc = Hop3SelDesc::Identity { width, height, qtables: qt.clone() };
    for (segments, accept) in [(accepted[2].clone(), true), (rejected[0].clone(), false)] {
        let mut rng = Shake256Rng::from_seed(b"metadata-orientation", &[0x5a; 64]);
        let digest = compute_pub_jpeg_statement_digest(&coeffs, &qt, &segments);
        let proof = prove_hop3_sel_against_statement(
            &profile, &HOP3_BINDING, &commitment, &coeffs, &desc, &qt, (width, height), &digest, None, &mut rng, 4, None,
        )
        .unwrap();
        let jpeg = splice(&segments);
        assert_eq!(verify_hop3_sel(&profile, &HOP3_BINDING, &commitment.u, &desc, &jpeg, &proof, 4), accept);
        let mut rng = Shake256Rng::from_seed(b"metadata-orientation", &[0x5b; 64]);
        let made = prove_hop3_sel_with_metadata(&profile, &HOP3_BINDING, &commitment, &coeffs, &desc, None, &mut rng, 4, None, &segments);
        assert_eq!(made.is_ok(), accept);
        if let Ok((bytes, _, proof)) = made {
            assert_eq!(bytes, jpeg);
            assert!(verify_hop3_sel(&profile, &HOP3_BINDING, &commitment.u, &desc, &bytes, &proof, 4));
        }
    }
}

/// Hop 3 orientation with a tone map: the public JPEG has the oriented geometry and the output
/// tables, and tampered descriptors or JPEG coefficients reject.
#[test]
fn hop3_div_orient_tone() {
    use zkd_jpeg_core::{LinearTone, Orientation};
    let q90 = QuantTables::from_quality(90).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let tone = LinearTone { gain_num_luma: 9, gain_num_chroma: 11, gain_den: 8, dc_offset_luma: 12 };
    for (orient, tone, q_out, zk, seed) in [
        (Orientation::Rot90, tone, q75.clone(), true, 901u64),
        (Orientation::Transpose, LinearTone::identity(), q90.oriented(Orientation::Transpose), true, 902),
        (Orientation::Rot180, tone, q75.clone(), false, 903),
    ] {
        let desc = Hop3DivDesc::OrientTone { in_width: 64, in_height: 48, orient, tone, q_in: q90.clone(), q_out: q_out.clone() };
        let (ow, oh) = desc.out_dims();
        let in_cp = HopCommitProfile::derive(64, 48, zk).unwrap();
        let prof = Hop3DivProfile::derive(&in_cp, ow, oh, desc.rem_planes().unwrap()).unwrap();
        for inst in prof.msis_instances() {
            assert!(msis_instance_passes(&inst), "{}: MSIS failed on {}", prof.name, inst.name);
        }
        let in_coeffs = synth_coeffs(64, 48, 90, seed);
        let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
        let in_commit = in_cp.commit(&in_coeffs, in_seed.as_ref(), 4).unwrap();
        let mut rng = Shake256Rng::from_seed(b"hop3-orient-rng", &[0x67u8; 64]);
        let (jpeg, out_coeffs, pf) =
            prove_hop3_div(&prof, &HOP3_BINDING, &in_commit, &in_coeffs, &desc, in_seed.as_ref(), &mut rng, 4)
                .expect("honest Hop 3 orient-tone must succeed");
        assert!(verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &jpeg, &pf, 4));
        let expected = zkd_jpeg_core::orient_tone_requantize(&in_coeffs, orient, &tone, &q90, &q_out).unwrap().coeffs;
        let decoded = decode_canonical_baseline_jpeg(&jpeg).unwrap();
        assert_eq!(out_coeffs, expected);
        assert_eq!(decoded.coeffs, expected);
        assert_eq!((decoded.coeffs.width, decoded.coeffs.height), (ow, oh));
        assert_eq!(decoded.qtables, q_out);
        if orient == Orientation::Transpose {
            // Lossless: dequantized coefficients are a signed permutation of the input.
            let op = prof.operator(&desc).unwrap();
            let om = op.orient.as_ref().unwrap();
            for (j, blk) in expected.blocks.iter().enumerate() {
                for f in 0..64 {
                    assert_eq!(blk[f], in_coeffs.blocks[om.src_block(j)][orient.source_freq(f).0]);
                }
            }
        }
        // Tampered orientation (same geometry), tone and output tables reject.
        let other = if orient.swaps_axes() { Orientation::Transverse } else { Orientation::Identity };
        let other = if other == orient { Orientation::Rot270 } else { other };
        for bad in [
            Hop3DivDesc::OrientTone { in_width: 64, in_height: 48, orient: other, tone, q_in: q90.clone(), q_out: q_out.clone() },
            Hop3DivDesc::OrientTone { in_width: 64, in_height: 48, orient, tone: LinearTone { dc_offset_luma: tone.dc_offset_luma - 1, ..tone }, q_in: q90.clone(), q_out: q_out.clone() },
            Hop3DivDesc::OrientTone { in_width: 64, in_height: 48, orient, tone: LinearTone { gain_num_chroma: tone.gain_num_chroma + 1, ..tone }, q_in: q90.clone(), q_out: q_out.clone() },
        ] {
            assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &bad, &jpeg, &pf, 4), "{bad:?}");
        }
        // One changed JPEG coefficient rejects, also with a fresh proof over the bad output.
        let op = prof.operator(&desc).unwrap();
        let pr = &prof.rem_params;
        let (_, rems) = op.apply_with_remainders(&in_coeffs).unwrap();
        let (rem_packed, rem_masks) = op.pack_remainders(&rems, pr.m, prof.r_plane_rem, 4).unwrap();
        let mut bad_c = out_coeffs.clone();
        bad_c.blocks[2][3] += if bad_c.blocks[2][3] < COEFF_MAX { 1 } else { -1 };
        let bad_jpeg = write_baseline_jpeg(&bad_c, &q_out).unwrap();
        assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &bad_jpeg, &pf, 4));
        if let Ok(bad_pf) = prove_hop3_div_with_packed_witness(
            &prof, &HOP3_BINDING, &in_commit, &in_coeffs, &rem_packed, &rem_masks, &desc, &bad_jpeg, in_seed.as_ref(), &mut rng, 4,
        ) {
            assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &bad_jpeg, &bad_pf, 4));
        }
    }
}

/// Hop 3 grayscale through the tone map: chroma gain `0` zeroes every Cb/Cr coefficient, which a
/// baseline decoder renders as `Cb = Cr = 128`, so every pixel has `R = G = B = Y`. With unit luma
/// gain and unchanged tables the luma blocks pass through exactly.
#[test]
fn hop3_div_orient_grayscale() {
    use zkd_jpeg_core::{LinearTone, Orientation};
    let q90 = QuantTables::from_quality(90).unwrap();
    let gray = LinearTone { gain_num_luma: 1, gain_num_chroma: 0, gain_den: 1, dc_offset_luma: 0 };
    for (orient, zk, seed) in [(Orientation::Identity, true, 911u64), (Orientation::Rot90, false, 912)] {
        let q_out = q90.oriented(orient);
        let desc = Hop3DivDesc::OrientTone { in_width: 64, in_height: 48, orient, tone: gray, q_in: q90.clone(), q_out: q_out.clone() };
        let (ow, oh) = desc.out_dims();
        let in_cp = HopCommitProfile::derive(64, 48, zk).unwrap();
        let prof = Hop3DivProfile::derive(&in_cp, ow, oh, desc.rem_planes().unwrap()).unwrap();
        let in_coeffs = synth_coeffs(64, 48, 90, seed);
        let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
        let in_commit = in_cp.commit(&in_coeffs, in_seed.as_ref(), 4).unwrap();
        let mut rng = Shake256Rng::from_seed(b"hop3-gray-rng", &[0x47u8; 64]);
        let (jpeg, _, pf) =
            prove_hop3_div(&prof, &HOP3_BINDING, &in_commit, &in_coeffs, &desc, in_seed.as_ref(), &mut rng, 4)
                .expect("honest Hop 3 grayscale must succeed");
        assert!(verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &desc, &jpeg, &pf, 4));
        let decoded = decode_canonical_baseline_jpeg(&jpeg).unwrap();
        let op = prof.operator(&desc).unwrap();
        let om = op.orient.as_ref().unwrap();
        for (j, blk) in decoded.coeffs.blocks.iter().enumerate() {
            if j % zkd_jpeg_core::MCU_BLOCKS >= 4 {
                assert!(blk.iter().all(|&c| c == 0), "chroma block {j} not neutral");
            } else {
                for f in 0..64 {
                    let (sf, sign) = orient.source_freq(f);
                    let src = in_coeffs.blocks[om.src_block(j)][sf];
                    assert_eq!(i32::from(blk[f]), i32::from(sign) * i32::from(src), "luma block {j} f {f}");
                }
            }
        }
        // Declaring colour (chroma gain 1) for the grayscale output rejects.
        let colour = Hop3DivDesc::OrientTone {
            in_width: 64, in_height: 48, orient, tone: LinearTone { gain_num_chroma: 1, ..gray }, q_in: q90.clone(), q_out,
        };
        assert!(!verify_hop3_div(&prof, &HOP3_BINDING, &in_commit.u, &colour, &jpeg, &pf, 4));
    }
}
