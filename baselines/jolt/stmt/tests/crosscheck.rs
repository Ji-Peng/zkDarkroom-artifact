//! Offline cross-check tests verifying that the Jolt guest statement logic (`zkd-jolt-stmt`)
//! matches `zkd-dng-core::develop` and `zkd-jpeg-core::encode_coeffs` bit-for-bit without
//! building Jolt.

use zkd_bayer::{BayerFrame as ZkdbFrame, Cfa};
use zkd_dng_core::{
    BayerFrame, CfaPhase, CropRect, DEFAULT_KERNEL_SHIFT, RedactionBox, develop,
};
use zkd_jolt_stmt::dct::{DctStatement, execute_dct_streaming, hash_coeffs, run_dct_guest};
use zkd_jolt_stmt::dng::{
    DngStatement, default_daylight_descriptor, execute_dng_with_output, pack_bayer_samples,
    run_dng_guest,
};
use zkd_jolt_stmt::sha256::Sha256;
use zkd_jolt_stmt::{StmtError, bind_output_digest, hash_bytes};
use zkd_jpeg_core::{
    DEFAULT_SCALE_SHIFT, McuOperator, QuantTables, encode_coeffs, encode_coeffs_with_remainders,
};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn cfa_to_phase(cfa: Cfa) -> CfaPhase {
    match cfa {
        Cfa::Rggb => CfaPhase::Rggb,
        Cfa::Grbg => CfaPhase::Grbg,
        Cfa::Gbrg => CfaPhase::Gbrg,
        Cfa::Bggr => CfaPhase::Bggr,
    }
}

#[test]
fn sha256_matches_fips_180_4_vectors() {
    assert_eq!(
        hex(&hash_bytes::<Sha256>(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(&hash_bytes::<Sha256>(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(&hash_bytes::<Sha256>(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    let million_a = vec![b'a'; 1_000_000];
    assert_eq!(
        hex(&hash_bytes::<Sha256>(&million_a)),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn guest_dng_matches_workspace_develop_across_cfas_and_crops() {
    for (seed, w, h, crop, redactions) in [
        (
            1u64,
            64usize,
            48usize,
            Some(CropRect {
                x: 16,
                y: 12,
                width: 32,
                height: 24,
            }),
            vec![RedactionBox {
                x: 4,
                y: 4,
                width: 8,
                height: 8,
                fill: [128, 128, 128],
            }],
        ),
        (
            7u64,
            96usize,
            64usize,
            Some(CropRect {
                x: 16,
                y: 16,
                width: 48,
                height: 32,
            }),
            Vec::new(),
        ),
        (42u64, 32usize, 32usize, None, Vec::new()),
    ] {
        let base = ZkdbFrame::synthetic(w as u32, h as u32, seed).expect("synthetic");
        // Exercise all 4 CFA phases via even/odd 1-pixel crop offsets on a padded frame.
        let padded = ZkdbFrame::synthetic((w + 2) as u32, (h + 2) as u32, seed).expect("padded");
        for (ox, oy) in [(0u32, 0), (1, 0), (0, 1), (1, 1)] {
            let f = if ox == 0 && oy == 0 {
                base.clone()
            } else {
                padded.crop(ox, oy, w as u32, h as u32).expect("phase crop")
            };
            let cfa = cfa_to_phase(f.cfa);
            let desc = default_daylight_descriptor(
                cfa,
                f.bits,
                f.black,
                f.white,
                crop,
                redactions.clone(),
            );
            assert_eq!(desc.kernel_shift, DEFAULT_KERNEL_SHIFT);

            // Reference workspace output.
            let ref_frame = BayerFrame {
                samples: &f.data,
                width: f.width as usize,
                height: f.height as usize,
                cfa,
                bits: f.bits,
            };
            let ref_rgb = develop(&ref_frame, &desc).expect("workspace develop");

            // Guest statement + execution.
            let witness = pack_bayer_samples(&f.data);
            let stmt = DngStatement {
                input_digest: hash_bytes::<Sha256>(&witness),
                width: f.width as usize,
                height: f.height as usize,
                desc,
            };
            let stmt_bytes = stmt.to_bytes();
            assert_eq!(DngStatement::from_bytes(&stmt_bytes).expect("roundtrip"), stmt);

            let (guest_rgb, guest_bound) =
                execute_dng_with_output::<Sha256>(&stmt_bytes, &witness).expect("guest dng");
            assert_eq!(guest_rgb, ref_rgb, "pixel mismatch for seed={seed} cfa={cfa:?}");

            let want_bound =
                bind_output_digest::<Sha256>(&stmt_bytes, &hash_bytes::<Sha256>(&ref_rgb));
            assert_eq!(guest_bound, want_bound);
            assert_eq!(run_dng_guest::<Sha256>(&stmt_bytes, &witness), want_bound);

            // Tampered witness must fail commitment verification.
            let mut bad_witness = witness.clone();
            bad_witness[0] ^= 1;
            assert_eq!(
                execute_dng_with_output::<Sha256>(&stmt_bytes, &bad_witness),
                Err(StmtError::InputDigestMismatch)
            );
        }
    }
}

#[test]
fn guest_dct_matches_workspace_encode_coeffs_across_qualities_and_scales() {
    // Develop a synthetic Bayer frame to produce realistic 8-bit sRGB input (Hop 1 -> Hop 3).
    let bayer = ZkdbFrame::synthetic(64, 48, 99).expect("synthetic");
    let desc = default_daylight_descriptor(
        cfa_to_phase(bayer.cfa),
        bayer.bits,
        bayer.black,
        bayer.white,
        None,
        Vec::new(),
    );
    let ref_frame = BayerFrame {
        samples: &bayer.data,
        width: 64,
        height: 48,
        cfa: CfaPhase::Rggb,
        bits: 14,
    };
    let rgb = develop(&ref_frame, &desc).expect("develop");

    for scale_shift in [8u32, 12, DEFAULT_SCALE_SHIFT] {
        let op = McuOperator::new(scale_shift).expect("op");
        for quality in [50u8, 75, 95, 100] {
            let qtables = QuantTables::from_quality(quality).expect("qt");

            let ref_coeffs = op
                .encode_coeffs(&rgb, 64, 48, &qtables)
                .expect("workspace encode_coeffs");
            if scale_shift == DEFAULT_SCALE_SHIFT {
                let top = encode_coeffs(&rgb, 64, 48, &qtables).expect("top encode_coeffs");
                assert_eq!(top, ref_coeffs);
                let with_rem = encode_coeffs_with_remainders(&rgb, 64, 48, &qtables)
                    .expect("with_remainders");
                assert_eq!(with_rem.coeffs, ref_coeffs);
            }

            let stmt = DctStatement {
                input_digest: hash_bytes::<Sha256>(&rgb),
                width: 64,
                height: 48,
                scale_shift,
                qtables,
            };
            let stmt_bytes = stmt.to_bytes();
            assert_eq!(DctStatement::from_bytes(&stmt_bytes).expect("roundtrip"), stmt);

            let (guest_out_digest, guest_bound) =
                execute_dct_streaming::<Sha256>(&stmt_bytes, &rgb).expect("guest dct");
            let want_out_digest = hash_coeffs::<Sha256>(&ref_coeffs.blocks);
            let want_bound = bind_output_digest::<Sha256>(&stmt_bytes, &want_out_digest);

            assert_eq!(
                guest_out_digest, want_out_digest,
                "coeff digest mismatch for k={scale_shift} Q={quality}"
            );
            assert_eq!(guest_bound, want_bound);
            assert_eq!(run_dct_guest::<Sha256>(&stmt_bytes, &rgb), want_bound);

            // Tampered RGB input must fail commitment verification.
            let mut bad_rgb = rgb.clone();
            bad_rgb[17] ^= 1;
            assert_eq!(
                execute_dct_streaming::<Sha256>(&stmt_bytes, &bad_rgb),
                Err(StmtError::InputDigestMismatch)
            );
        }
    }
}

#[test]
fn nostd_dct_basis_constants_match_std_f64_bit_exact() {
    use std::f64::consts::PI;

    let inv_sqrt8_std = 1.0_f64 / 8.0_f64.sqrt();
    assert_eq!(inv_sqrt8_std.to_bits(), 0x3fd6_a09e_667f_3bcc);

    let expected_bits: [u64; 7] = [
        0x3fdf_6297_cff7_5cb0,
        0x3fdd_906b_cf32_8d46,
        0x3fda_9b66_290e_a1a3,
        0x3fd6_a09e_667f_3bcd,
        0x3fd1_c73b_39ae_68c9,
        0x3fc8_7de2_a6ae_a964,
        0x3fb8_f8b8_3c69_a60d,
    ];
    for (idx, &want) in expected_bits.iter().enumerate() {
        let m = (idx + 1) as f64;
        let got = (0.5_f64 * (m * PI / 16.0_f64).cos()).to_bits();
        assert_eq!(got, want, "cos constant mismatch at m={}", idx + 1);
    }

    // Cross-check the no_std McuOperator matrix bit-for-bit against std f64::sqrt/cos/round
    // across every valid scale shift k in 1..=24.
    let mut dct_std = [[0.0_f64; 8]; 8];
    for r in 0..8 {
        dct_std[0][r] = inv_sqrt8_std;
    }
    let mut cos_std = [0.0_f64; 8];
    for m in 1..8 {
        cos_std[m] = 0.5_f64 * ((m as f64) * PI / 16.0_f64).cos();
    }
    for u in 1..8 {
        for r in 0..8 {
            let m = ((2 * r + 1) * u) % 32;
            dct_std[u][r] = if m < 8 {
                cos_std[m]
            } else if m == 8 || m == 24 {
                0.0
            } else if m < 16 {
                -cos_std[16 - m]
            } else if m < 24 {
                -cos_std[m - 16]
            } else {
                cos_std[32 - m]
            };
        }
    }
    let y_w = [0.299_f64, 0.587, 0.114];
    let cb_w = [-0.299 / 1.772 * 0.25, -0.587 / 1.772 * 0.25, 0.5 * 0.25];
    let cr_w = [0.5 * 0.25, -0.587 / 1.402 * 0.25, -0.114 / 1.402 * 0.25];

    for k in 1u32..=24 {
        let op = McuOperator::new(k).unwrap();
        let scale_f64 = (1u64 << k) as f64;
        for u in 0..8 {
            for v in 0..8 {
                let freq = u * 8 + v;
                for r in 0..8 {
                    for c in 0..8 {
                        let basis = dct_std[u][r] * dct_std[v][c];
                        let y_col = (r * 16 + c) * 3;
                        let c_col = ((2 * r) * 16 + (2 * c)) * 3;
                        for ch in 0..3 {
                            assert_eq!(
                                op.entry(freq, y_col + ch),
                                (scale_f64 * y_w[ch] * basis).round() as i32,
                                "Y mismatch k={k} freq={freq} r={r} c={c} ch={ch}"
                            );
                            assert_eq!(
                                op.entry(4 * 64 + freq, c_col + ch),
                                (scale_f64 * cb_w[ch] * basis).round() as i32,
                                "Cb mismatch k={k} freq={freq} r={r} c={c} ch={ch}"
                            );
                            assert_eq!(
                                op.entry(5 * 64 + freq, c_col + ch),
                                (scale_f64 * cr_w[ch] * basis).round() as i32,
                                "Cr mismatch k={k} freq={freq} r={r} c={c} ch={ch}"
                            );
                        }
                    }
                }
            }
        }
    }
}
