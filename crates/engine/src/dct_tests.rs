use super::*;
use crate::rangeproof::build_col_masks_from_packed_planes;
use zkd_jpeg_core::{encode_coeffs, write_baseline_jpeg, McuOperator, QuantTables};

const DCT_BINDING: [u8; 64] = [0x5Au8; 64];

fn synth_rgb(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rgb.push(((x * 227 / width.max(1) + y * 97 / height.max(1) + (s as usize & 31)) & 255) as u8);
            rgb.push((((x * 5 + y * 11) + ((s >> 8) as usize & 31)) & 255) as u8);
            rgb.push((255usize.saturating_sub(y * 163 / height.max(1)) ^ ((s >> 16) as usize & 31)) as u8);
        }
    }
    rgb
}

#[test]
fn dct_kronecker_operator_and_plane_counts() {
    // 1. Verify weighted remainder plane counts L per IJG quality at k = 12 (default) and k = 16.
    let expected_k16 = [(50u8, 23usize), (75, 22), (85, 22), (90, 21), (95, 20), (98, 19), (100, 16)];
    for (q, l_exp) in expected_k16 {
        let d12 = DctDesc::from_quality(64, 64, q).unwrap();
        assert_eq!(d12.rem_planes().unwrap(), l_exp - 4, "Q{q} k=12 plane count");
        let d16 = DctDesc::from_quality_with_shift(64, 64, 16, q).unwrap();
        assert_eq!(d16.rem_planes().unwrap(), l_exp, "Q{q} k=16 plane count");
    }

    // 2. Verify weighted planes reject rem == K * Q_f for every frequency at Q75, default k = 12.
    let qt75 = QuantTables::from_quality(75).unwrap();
    let k12 = 1u64 << zkd_jpeg_core::DEFAULT_SCALE_SHIFT;
    let l75 = DctDesc::from_quality(64, 64, 75).unwrap().rem_planes().unwrap();
    for f in 0..MCU_COEFFS {
        let qf = u64::from(qt75.for_mcu_coeff(f));
        assert!(decompose_remainder(k12 * qf - 1, k12, qf, l75).is_ok());
        assert!(decompose_remainder(k12 * qf, k12, qf, l75).is_err());
    }

    // 3. Verify Kronecker v_mcu matches dense M_mcu^T * eq(rho_blk), eval_q_at matches dense
    //    <q_table, eq(sigma_w)>, and S_in == S_out + S_rem - S_tilde_off at 64x64 and 256x192.
    for (w, h, seed) in [(64usize, 64usize, 11u64), (256, 192, 22)] {
        let desc = DctDesc::from_quality(w, h, 75).unwrap();
        let in_cp = RgbCommitProfile::derive(w, h, false).unwrap();
        let out_cp = HopCommitProfile::derive(w, h, false).unwrap();
        let op = DctOp::new(&desc, &in_cp, &out_cp).unwrap();

        let mut tr = Transcript::new(b"dct-kronecker-check");
        let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
        let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
        let sigma_w = tr.challenge_vec_fq4(b"sigma_w", in_cp.ell_v());

        // Compare fast v_mcu against dense 384x768 transpose.
        let v_fast = op.compute_v_mcu(&rho_blk);
        let eq_blk = eq_table_ext(&rho_blk);
        let mut v_dense = [Fq4::ZERO; MCU_INPUT_LEN];
        for row in 0..MCU_COEFFS {
            let eb = eq_blk[row];
            for col in 0..MCU_INPUT_LEN {
                let e = op.mcu_op.entry(row, col);
                if e != 0 {
                    v_dense[col] = v_dense[col].add(eb.mul_f(i64_to_f(i64::from(e))));
                }
            }
        }
        assert_eq!(v_fast, v_dense, "{w}x{h}: compute_v_mcu must match dense transpose");

        // Compare eval_q_at against dense <q_table, eq(sigma_w)>.
        let q_tab = op.build_q_table(&rho_mcu, &rho_blk, in_cp.ell_v());
        let eq_sig = eq_table_ext(&sigma_w);
        let mut q_dense = Fq4::ZERO;
        for (qv, ev) in q_tab.iter().zip(eq_sig.iter()) {
            q_dense = q_dense.add(qv.mul(*ev));
        }
        let q_fast = op.eval_q_at(&rho_mcu, &rho_blk, &sigma_w, in_cp.params.m);
        assert_eq!(q_fast, q_dense, "{w}x{h}: eval_q_at must match dense inner product");

        // Verify algebraic identity: <q_tab, rgb> == S_out + S_rem - S_tilde_off.
        let rgb = synth_rgb(w, h, seed);
        let (coeffs, rems) = op.encode_with_remainders(&rgb).unwrap();
        assert_eq!(coeffs, encode_coeffs(&rgb, w, h, &desc.qtables).unwrap());

        let mut s_in = Fq4::ZERO;
        for (i, &b) in rgb.iter().enumerate() {
            if b != 0 {
                s_in = s_in.add(q_tab[i].mul_f(F::from_u64(u64::from(b))));
            }
        }
        let bw = op.build_block_weights(&rho_mcu, &rho_blk);
        let eq_freq = eq_table_ext(&rho_blk[..6]);
        let mut s_out = Fq4::ZERO;
        let mut s_rem = Fq4::ZERO;
        for blk in 0..op.num_blocks {
            let qt = desc.qtables.for_block(blk % MCU_BLOCKS);
            let mut b_out = Fq4::ZERO;
            let mut b_rem = Fq4::ZERO;
            for f in 0..64 {
                let d_f = op.mcu_op.scale() * u64::from(qt[f]);
                let shifted = (i32::from(coeffs.blocks[blk][f]) + COEFF_OFFSET) as u64;
                b_out = b_out.add(eq_freq[f].mul_f(F::from_u64(d_f * shifted)));
                b_rem = b_rem.add(eq_freq[f].mul_f(F::from_u64(rems[blk][f])));
            }
            s_out = s_out.add(bw[blk].mul(b_out));
            s_rem = s_rem.add(bw[blk].mul(b_rem));
        }
        let s_off = op.eval_offset(&rho_mcu, &rho_blk);
        assert_eq!(s_in, s_out.add(s_rem).sub(s_off), "{w}x{h}: Kronecker DCT identity mismatch");
    }
}

#[test]
fn dct_proof_64x64_and_256x192_nonzk_and_zk() {
    for (w, h, shift, quality, zk, seed) in [
        (64usize, 64usize, 16u32, 75u8, false, 101u64),
        (64, 64, 16, 75, true, 102),
        (64, 64, 12, 90, true, 103),
        (256, 192, 16, 75, false, 104),
        (256, 192, 16, 75, true, 105),
    ] {
        let desc = DctDesc::from_quality_with_shift(w, h, shift, quality).unwrap();
        let l_rem = desc.rem_planes().unwrap();
        let in_cp = RgbCommitProfile::derive(w, h, zk).unwrap();
        let out_cp = HopCommitProfile::derive(w, h, zk).unwrap();
        let profile = DctProfile::derive(&in_cp, &out_cp, l_rem).expect("DCT profile");

        for inst in profile.msis_instances() {
            assert!(msis_instance_passes(&inst), "{}: MSIS failed on {}", profile.name, inst.name);
        }

        let rgb = synth_rgb(w, h, seed);
        let in_seed = zk.then_some([seed as u8; zk::SECRET_SEED_BYTES]);
        let out_seed = zk.then_some([(seed.wrapping_add(47)) as u8; zk::SECRET_SEED_BYTES]);
        let in_commit = in_cp.commit(&rgb, in_seed.as_ref(), 4).unwrap();
        let mut rng = Shake256Rng::from_seed(b"dct-honest-rng", &[0x22u8; 64]);

        let (coeffs, out_commit, proof) = prove_dct(
            &profile,
            &DCT_BINDING,
            &in_commit,
            &rgb,
            &desc,
            in_seed.as_ref(),
            out_seed.as_ref(),
            &mut rng,
            4,
        )
        .expect("honest prove_dct must succeed");

        assert!(
            verify_dct(&profile, &DCT_BINDING, &in_commit.u, &out_commit.u, &desc, &proof, 4),
            "{}: honest DCT proof must accept",
            profile.name
        );

        // Output equals zkd-jpeg-core exactly.
        let expected = McuOperator::new(shift).unwrap().encode_coeffs(&rgb, w, h, &desc.qtables).unwrap();
        assert_eq!(coeffs, expected, "{}: coeffs must match McuOperator::encode_coeffs", profile.name);
        if shift == DEFAULT_SCALE_SHIFT {
            assert_eq!(coeffs, encode_coeffs(&rgb, w, h, &desc.qtables).unwrap());
        }

        // Also check JPEG round-trip through jpeg-ref for the 256x192 ZK output.
        if w == 256 && zk {
            let jpeg_bytes = write_baseline_jpeg(&coeffs, &desc.qtables).unwrap();
            let decoded = crate::hop3_proof::decode_canonical_baseline_jpeg(&jpeg_bytes).unwrap();
            assert_eq!(decoded.coeffs, coeffs);
            assert_eq!(decoded.qtables, desc.qtables);
        }
    }
}

#[test]
fn dct_negative_tests_coeff_rem_top_plane_and_quality() {
    for zk in [false, true] {
        let w = 64usize;
        let h = 64usize;
        let desc = DctDesc::from_quality(w, h, 75).unwrap();
        let l_rem = desc.rem_planes().unwrap();
        assert_eq!(l_rem, 18);
        let in_cp = RgbCommitProfile::derive(w, h, zk).unwrap();
        let out_cp = HopCommitProfile::derive(w, h, zk).unwrap();
        let profile = DctProfile::derive(&in_cp, &out_cp, l_rem).unwrap();
        let op = profile.operator(&desc).unwrap();
        let pr = &profile.rem_params;

        let rgb = synth_rgb(w, h, if zk { 202 } else { 201 });
        let in_seed = zk.then_some([0x11u8; zk::SECRET_SEED_BYTES]);
        let out_seed = zk.then_some([0x33u8; zk::SECRET_SEED_BYTES]);
        let in_commit = in_cp.commit(&rgb, in_seed.as_ref(), 4).unwrap();
        let (coeffs, rems) = op.encode_with_remainders(&rgb).unwrap();
        let out_commit = out_cp.commit(&coeffs, out_seed.as_ref(), 4).unwrap();
        let (rem_packed, rem_col_masks) =
            op.pack_remainders(&rems, pr.m, profile.r_plane_rem, 4).unwrap();

        let mut rng = Shake256Rng::from_seed(b"dct-neg-rng", &[0x77u8; 64]);
        let honest_pf = prove_dct_with_packed_witness(
            &profile, &DCT_BINDING, &in_commit, &out_commit, &rem_packed, &rem_col_masks, &desc,
            in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
        )
        .unwrap();
        assert!(verify_dct(&profile, &DCT_BINDING, &in_commit.u, &out_commit.u, &desc, &honest_pf, 4));

        // 1. One changed output coefficient rejects.
        let mut bad_coeffs = coeffs.clone();
        bad_coeffs.blocks[3][1] = if bad_coeffs.blocks[3][1] < COEFF_MAX {
            bad_coeffs.blocks[3][1] + 1
        } else {
            bad_coeffs.blocks[3][1] - 1
        };
        let bad_out_commit = out_cp.commit(&bad_coeffs, out_seed.as_ref(), 4).unwrap();
        if let Ok(bad_pf) = prove_dct_with_packed_witness(
            &profile, &DCT_BINDING, &in_commit, &bad_out_commit, &rem_packed, &rem_col_masks,
            &desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
        ) {
            assert!(
                !verify_dct(&profile, &DCT_BINDING, &in_commit.u, &bad_out_commit.u, &desc, &bad_pf, 4),
                "zk={zk}: changed coefficient must reject"
            );
        }

        // 2. One changed remainder bit rejects.
        let mut bad_rem_packed = rem_packed.clone();
        bad_rem_packed[0][2] ^= 1u64 << 5;
        let bad_rem_masks =
            build_col_masks_from_packed_planes(&bad_rem_packed, pr.m, profile.r_plane_rem, 4);
        if let Ok(bad_pf) = prove_dct_with_packed_witness(
            &profile, &DCT_BINDING, &in_commit, &out_commit, &bad_rem_packed, &bad_rem_masks,
            &desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
        ) {
            assert!(
                !verify_dct(&profile, &DCT_BINDING, &in_commit.u, &out_commit.u, &desc, &bad_pf, 4),
                "zk={zk}: changed remainder bit must reject"
            );
        }

        // 3. Remainder exceeding K * Q_f - 1 (top-plane test):
        //    At Q75, luma freq 1 has Q_1 = 6 (non-power-of-two), K * Q_1 = 6 * 65536 = 393,216,
        //    L_1 = 19, top weight = 393,216 - 262,144 = 131,072, so max weighted sum is 393,215.
        //    Try to cheat by replacing c -> c - 1 and packing rem' = rem + K * Q_1 (>= K * Q_1)
        //    using standard binary bits into the L = 22 bit-planes.
        let blk = 0usize;
        let freq = 1usize;
        let q1 = u64::from(desc.qtables.luma[freq]);
        assert!(!q1.is_power_of_two(), "Q75 luma[1] = 6 is non-power-of-two");
        let k_q1 = desc.scale() * q1;
        let mut overflow_coeffs = coeffs.clone();
        overflow_coeffs.blocks[blk][freq] -= 1;
        let overflow_out_commit = out_cp.commit(&overflow_coeffs, out_seed.as_ref(), 4).unwrap();
        let rem_overflow = rems[blk][freq] + k_q1;
        assert!(rem_overflow >= k_q1 && rem_overflow < (1u64 << l_rem));
        let mut overflow_packed = rem_packed.clone();
        for j in 0..l_rem {
            let bit = (rem_overflow >> j) & 1;
            overflow_packed[j][blk] = (overflow_packed[j][blk] & !(1u64 << freq)) | (bit << freq);
        }
        let overflow_masks =
            build_col_masks_from_packed_planes(&overflow_packed, pr.m, profile.r_plane_rem, 4);
        if let Ok(bad_pf) = prove_dct_with_packed_witness(
            &profile, &DCT_BINDING, &in_commit, &overflow_out_commit, &overflow_packed,
            &overflow_masks, &desc, in_seed.as_ref(), out_seed.as_ref(), &mut rng, 4,
        ) {
            assert!(
                !verify_dct(
                    &profile, &DCT_BINDING, &in_commit.u, &overflow_out_commit.u, &desc, &bad_pf, 4
                ),
                "zk={zk}: remainder exceeding K*Q_f - 1 (top-plane test) must reject"
            );
        }

        // 4. Wrong quality table rejects (Q85 shares L = 22 with Q75; Q90 has L = 21).
        let wrong_q85 = DctDesc::from_quality(w, h, 85).unwrap();
        assert_eq!(wrong_q85.rem_planes().unwrap(), l_rem);
        assert!(
            !verify_dct(&profile, &DCT_BINDING, &in_commit.u, &out_commit.u, &wrong_q85, &honest_pf, 4),
            "zk={zk}: wrong quality table Q85 (same L=22) must reject"
        );
        let wrong_q90 = DctDesc::from_quality(w, h, 90).unwrap();
        assert!(
            !verify_dct(&profile, &DCT_BINDING, &in_commit.u, &out_commit.u, &wrong_q90, &honest_pf, 4),
            "zk={zk}: wrong quality table Q90 must reject"
        );

        // 5. Modified RGB input commitment rejects.
        let mut bad_rgb = rgb.clone();
        bad_rgb[0] ^= 1;
        let bad_in_commit = in_cp.commit(&bad_rgb, in_seed.as_ref(), 4).unwrap();
        assert!(
            !verify_dct(&profile, &DCT_BINDING, &bad_in_commit.u, &out_commit.u, &desc, &honest_pf, 4),
            "zk={zk}: modified RGB commitment must reject"
        );
    }
}

#[test]
fn dct_profile_sizes_and_msis_across_resolutions() {
    for (label, w, h, quality, zk) in [
        ("dct_64x64_q75_plain", 64usize, 64usize, 75u8, false),
        ("dct_64x64_q75_zk", 64, 64, 75, true),
        ("dct_256x192_q75_zk", 256, 192, 75, true),
        ("dct_12mp_q75_zk", 4000, 3008, 75, true),
        ("dct_12mp_q95_zk", 4000, 3008, 95, true),
        ("dct_30mp_q75_zk", 6000, 5008, 75, true),
    ] {
        let desc = DctDesc::from_quality(w, h, quality).unwrap();
        let l_rem = desc.rem_planes().unwrap();
        let in_cp = RgbCommitProfile::derive(w, h, zk).unwrap();
        let out_cp = HopCommitProfile::derive(w, h, zk).unwrap();
        let prof = DctProfile::derive(&in_cp, &out_cp, l_rem).expect(label);
        for inst in prof.msis_instances() {
            assert!(msis_instance_passes(&inst), "{label}: MSIS failed on {}", inst.name);
        }
        let sz = prof.expected_proof_size().unwrap();
        eprintln!(
            "DCT_PROFILE {label}: w=({},{},k={},k2={},sb={}) out=({},{}) rem=({},{},L={},k={},k2={}) N0={} W0={} hdr={} stage2={} total={}",
            in_cp.params.m, in_cp.params.r, in_cp.params.kappa, in_cp.params.kappa2, prof.root_cfg.split_base_w,
            out_cp.m, out_cp.params.r,
            prof.rem_params.m, prof.rem_params.r, l_rem, prof.rem_params.kappa, prof.rem_params.kappa2,
            prof.layout.num_vars, prof.beta_0(), sz.header_bytes, sz.stage2_bytes, sz.total_bytes
        );
    }
}

/// The transducer and phase-table evaluators equal the block-enumerating ones on random points
/// for widths of every 64-byte phase pattern.
#[test]
fn dct_succinct_evaluators_match_linear_scans() {
    for (w, h) in [(16usize, 16usize), (48, 32), (80, 48), (112, 64), (176, 16), (256, 192)] {
        let desc = DctDesc::from_quality(w, h, 75).unwrap();
        let in_cp = RgbCommitProfile::derive(w, h, true).unwrap();
        let out_cp = HopCommitProfile::derive(w, h, true).unwrap();
        let op = DctOp::new(&desc, &in_cp, &out_cp).unwrap();
        let mut tr = Transcript::new(b"dct-succinct-check");
        for _ in 0..2 {
            let rho_mcu = tr.challenge_vec_fq4(b"rho_mcu", op.ell_mcu);
            let rho_blk = tr.challenge_vec_fq4(b"rho_blk", MCU_BLK_VARS);
            let sigma_w = tr.challenge_vec_fq4(b"sigma_w", in_cp.ell_v());
            let ell_w = (op.num_blocks * 64).next_power_of_two().trailing_zeros() as usize;
            let sigma = tr.challenge_vec_fq4(b"sigma", ell_w + 1);
            let tau = tr.challenge_vec_fq4(b"tau", ell_w + 1);
            let (gamma, beta) = (tr.challenge_fq4(b"gamma"), tr.challenge_fq4(b"beta"));
            assert_eq!(
                op.eval_q_at(&rho_mcu, &rho_blk, &sigma_w, in_cp.params.m),
                op.eval_q_at_linear(&rho_mcu, &rho_blk, &sigma_w, in_cp.params.m),
                "{w}x{h} eval_q_at"
            );
            assert_eq!(
                op.eval_offset(&rho_mcu, &rho_blk),
                op.eval_offset_linear(&rho_mcu, &rho_blk),
                "{w}x{h} eval_offset"
            );
            let bw = op.build_block_weights(&rho_mcu, &rho_blk);
            for fw in [&op.out_freq_weights, &op.rem_freq_weights] {
                let want = DctOp::weighted_nu_quad_coeffs(
                    op.num_blocks, fw, &rho_blk[..6], &bw, &tau, &sigma, gamma, beta,
                );
                let got = op.kron_nu_quad_coeffs(fw, &rho_mcu, &rho_blk, &tau, &sigma, gamma, beta);
                assert_eq!(got, want, "{w}x{h} SC2 coefficients");
            }
        }
    }
}
