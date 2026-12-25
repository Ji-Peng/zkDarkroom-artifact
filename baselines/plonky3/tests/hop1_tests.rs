//! Integration, bit-for-bit cross-check, zero-knowledge, and negative tests for the Plonky3
//! Hop 1 baseline (`dng` and `hop1`, committed-output default and `--output-hash` ablation).
//!
//! All tests run at tiny frame sizes (`64x64` and `128x96`) so they complete quickly locally.

use p3_field::PrimeCharacteristicRing;
use zkd_bayer::BayerFrame as ZkdbFrame;
use zkd_dng_core::{BayerFrame, CfaPhase, CropRect, RedactionBox, develop};
use zkd_p3_baseline::airs::{
    BAYER_LANES, BAYER_MAIN_WIDTH, CHROMA_COL_QUANT_CB_START, CHROMA_MAIN_WIDTH,
    LUMA_COL_QUANT_START, LUMA_MAIN_WIDTH,
};
use zkd_p3_baseline::prover::build_airs;
use zkd_p3_baseline::{
    DctPublicSpec, DngPublicSpec, Hop1Options, Hop1Setup, MAX_AIR_HEIGHT, StatementMode, Val,
    build_witness, cfa_to_phase, default_daylight_descriptor, deserialize_proof,
    headline_hop1_redactions, make_zk_config, make_zk_config_seeded, mcu_aligned_full_crop,
    prove_hop1, security_summary, serialize_proof, verify_hop1_committed, verify_hop1_with_dct,
    verify_hop1_with_rgb,
};

fn build_synthetic(
    w: usize,
    h: usize,
    seed: u64,
    crop: Option<CropRect>,
    redactions: Vec<RedactionBox>,
) -> (ZkdbFrame, DngPublicSpec, Vec<u8>) {
    let zkdb = ZkdbFrame::synthetic(w as u32, h as u32, seed).expect("synthetic Bayer frame");
    let cfa = cfa_to_phase(zkdb.cfa);
    let desc = default_daylight_descriptor(cfa, zkdb.bits, zkdb.black, zkdb.white, crop, redactions);
    let ref_frame = BayerFrame {
        samples: &zkdb.data,
        width: w,
        height: h,
        cfa,
        bits: zkdb.bits,
    };
    let ref_rgb = develop(&ref_frame, &desc).expect("zkd_dng_core::develop");
    let spec = DngPublicSpec::compile(w, h, desc).expect("DngPublicSpec::compile");
    (zkdb, spec, ref_rgb)
}

#[test]
fn security_parameters_meet_100_bit_floor() {
    let sec = security_summary();
    assert!(
        sec.conjectured_fri_bits >= 100,
        "conjectured FRI security must be >= 100 bits, got {}",
        sec.conjectured_fri_bits
    );
    assert!(sec.num_random_codewords >= 4);
    assert!(sec.salt_elems >= 4);
}

#[test]
fn crosscheck_hop1_64x64_full_committed() {
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(64, 64, 1, None, Vec::new());
    let opts = Hop1Options::default(); // mode=Hop1, output_hash=false, Q75, k=16
    let config = make_zk_config_seeded(101);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup");
    let witness = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);

    assert_eq!(witness.rgb_out, ref_rgb);
    let dct = setup.dct_spec.as_ref().expect("dct_spec");
    let ref_enc = dct
        .operator
        .encode_coeffs_with_remainders(&ref_rgb, dct.width, dct.height, &dct.qtables)
        .expect("jpeg-core encode");
    assert_eq!(
        witness.dct_blocks.as_ref().unwrap(),
        &ref_enc.coeffs.blocks,
        "64x64 full Hop 1 DCT coefficients must match zkd-jpeg-core bit-for-bit"
    );
    assert_eq!(
        witness.dct_remainders.as_ref().unwrap(),
        &ref_enc.remainders,
        "64x64 full Hop 1 DCT remainders must match zkd-jpeg-core bit-for-bit"
    );

    let proof = prove_hop1(&config, &setup, &witness).expect("prove");
    let raw = serialize_proof(&proof).expect("serialize");
    let proof_rt = deserialize_proof(&raw).expect("deserialize");
    verify_hop1_committed(&config, &setup, &proof_rt).expect("verify");
}

#[test]
fn crosscheck_hop1_64x64_mcu_crop_and_redactions() {
    let crop = Some(CropRect {
        x: 16,
        y: 16,
        width: 32,
        height: 32,
    });
    let redactions = vec![
        RedactionBox {
            x: 0,
            y: 0,
            width: 8,
            height: 6,
            fill: [17, 128, 240],
        },
        RedactionBox {
            x: 4,
            y: 4,
            width: 10,
            height: 8,
            fill: [0, 0, 0],
        },
    ];
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(64, 64, 7, crop, redactions);
    let opts = Hop1Options::default();
    let config = make_zk_config_seeded(102);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup");
    let witness = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);

    assert_eq!(witness.rgb_out, ref_rgb);
    let dct = setup.dct_spec.as_ref().expect("dct_spec");
    let ref_enc = dct
        .operator
        .encode_coeffs_with_remainders(&ref_rgb, dct.width, dct.height, &dct.qtables)
        .expect("jpeg-core encode");
    assert_eq!(witness.dct_blocks.as_ref().unwrap(), &ref_enc.coeffs.blocks);
    assert_eq!(witness.dct_remainders.as_ref().unwrap(), &ref_enc.remainders);

    let proof = prove_hop1(&config, &setup, &witness).expect("prove");
    verify_hop1_committed(&config, &setup, &proof).expect("verify");
}

#[test]
fn crosscheck_hop1_128x96_mcu_crop() {
    let crop = Some(CropRect {
        x: 16,
        y: 16,
        width: 96,
        height: 64,
    });
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(128, 96, 42, crop, Vec::new());
    let opts = Hop1Options::default();
    let config = make_zk_config_seeded(103);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup");
    let witness = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);

    assert_eq!(witness.rgb_out, ref_rgb);
    let dct = setup.dct_spec.as_ref().expect("dct_spec");
    let ref_enc = dct
        .operator
        .encode_coeffs_with_remainders(&ref_rgb, dct.width, dct.height, &dct.qtables)
        .expect("jpeg-core encode");
    assert_eq!(witness.dct_blocks.as_ref().unwrap(), &ref_enc.coeffs.blocks);
    assert_eq!(witness.dct_remainders.as_ref().unwrap(), &ref_enc.remainders);

    let proof = prove_hop1(&config, &setup, &witness).expect("prove");
    let raw = serialize_proof(&proof).expect("serialize");
    let proof_rt = deserialize_proof(&raw).expect("deserialize");
    verify_hop1_committed(&config, &setup, &proof_rt).expect("verify");
}

#[test]
fn crosscheck_dng_64x64_committed_and_hashed() {
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(64, 64, 9, None, Vec::new());

    // Default committed output (OutputHashAir disabled).
    let opts_comm = Hop1Options {
        mode: StatementMode::Dng,
        output_hash: false,
        ..Hop1Options::default()
    };
    let config = make_zk_config_seeded(104);
    let setup_comm = Hop1Setup::new(&config, &dng_spec, opts_comm).expect("setup comm");
    assert_eq!(setup_comm.airs.len(), 4);
    let wit_comm = build_witness(&dng_spec, None, opts_comm, &zkdb.data);
    assert_eq!(wit_comm.rgb_out, ref_rgb);
    let proof_comm = prove_hop1(&config, &setup_comm, &wit_comm).expect("prove comm");
    verify_hop1_committed(&config, &setup_comm, &proof_comm).expect("verify comm");

    // Ablation with OutputHashAir enabled.
    let opts_hash = Hop1Options {
        mode: StatementMode::Dng,
        output_hash: true,
        ..Hop1Options::default()
    };
    let setup_hash = Hop1Setup::new(&config, &dng_spec, opts_hash).expect("setup hash");
    assert_eq!(setup_hash.airs.len(), 5);
    let wit_hash = build_witness(&dng_spec, None, opts_hash, &zkdb.data);
    let proof_hash = prove_hop1(&config, &setup_hash, &wit_hash).expect("prove hash");
    verify_hop1_with_rgb(&config, &setup_hash, &wit_hash.rgb_out, &proof_hash)
        .expect("verify hash");
}

#[test]
fn negative_flipped_bayer_sample() {
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(64, 64, 11, None, Vec::new());
    let opts = Hop1Options::default();
    let config = make_zk_config_seeded(201);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup");

    // Direct witness tampering: flip one Bayer sample in BayerInputAir while keeping DevelopAir fixed.
    let mut tampered = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);
    let idx = 32 * 64 + 32;
    let bayer_cell = (idx / BAYER_LANES) * BAYER_MAIN_WIDTH + (idx % BAYER_LANES);
    tampered.traces[0].values[bayer_cell] += Val::ONE;

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let p = prove_hop1(&config, &setup, &tampered).expect("prove tampered bayer");
        verify_hop1_committed(&config, &setup, &p)
    }));
    match res {
        Err(_) => {}
        Ok(verify_res) => assert!(
            verify_res.is_err(),
            "flipped Bayer sample in trace must fail verification"
        ),
    }

    // Also verify flipped Bayer input fails against original output in hashed DNG mode.
    let opts_hash = Hop1Options {
        mode: StatementMode::Dng,
        output_hash: true,
        ..Hop1Options::default()
    };
    let setup_hash = Hop1Setup::new(&config, &dng_spec, opts_hash).expect("setup hash");
    let mut bad_samples = zkdb.data.clone();
    bad_samples[idx] ^= 1 << 10;
    let bad_wit = build_witness(&dng_spec, None, opts_hash, &bad_samples);
    assert_ne!(bad_wit.rgb_out, ref_rgb);
    let bad_proof = prove_hop1(&config, &setup_hash, &bad_wit).expect("prove flipped input");
    assert!(
        verify_hop1_with_rgb(&config, &setup_hash, &ref_rgb, &bad_proof).is_err(),
        "proof of flipped Bayer sample must fail verification against original RGB"
    );
}

#[test]
fn negative_flipped_tone_table_entry() {
    let (zkdb, dng_spec, _ref_rgb) = build_synthetic(64, 64, 12, None, Vec::new());
    let opts = Hop1Options::default();
    let config = make_zk_config_seeded(202);
    let honest_setup = Hop1Setup::new(&config, &dng_spec, opts).expect("honest setup");
    let witness = build_witness(&dng_spec, honest_setup.dct_spec.as_ref(), opts, &zkdb.data);
    let proof = prove_hop1(&config, &honest_setup, &witness).expect("prove");

    // Flip an actively used entry of ToneTableAir and rebuild verifier setup.
    let mut tampered_spec = dng_spec;
    let active_t = (0..tampered_spec.table.entries.len())
        .find(|&t| witness.traces[2].values[t] != Val::ZERO)
        .expect("at least one active tone table entry");
    tampered_spec.table.entries[active_t] ^= 1;

    let tampered_setup = Hop1Setup::new(&config, &tampered_spec, opts).expect("tampered setup");
    assert!(
        verify_hop1_committed(&config, &tampered_setup, &proof).is_err(),
        "flipped tone-table entry must fail verification"
    );
}

#[test]
fn negative_flipped_dct_coefficient_and_remainder() {
    let (zkdb, dng_spec, _ref_rgb) = build_synthetic(64, 64, 13, None, Vec::new());
    let opts = Hop1Options::default();
    let config = make_zk_config_seeded(203);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup");
    let luma_idx = setup.luma_air_index().unwrap();
    let chroma_idx = setup.chroma_air_index().unwrap();

    // 1. Flip a quantized luma DCT coefficient (q_shifted) on drain row 16 (block 0, freq 0).
    let mut bad_coeff = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);
    let row = 16usize;
    bad_coeff.traces[luma_idx].values[row * LUMA_MAIN_WIDTH + LUMA_COL_QUANT_START] += Val::ONE;
    let res_coeff = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let p = prove_hop1(&config, &setup, &bad_coeff).expect("prove bad coeff");
        verify_hop1_committed(&config, &setup, &p)
    }));
    match res_coeff {
        Err(_) => {}
        Ok(verify_res) => assert!(
            verify_res.is_err(),
            "flipped DCT coefficient must fail verification"
        ),
    }

    // 2. Flip a chroma DCT remainder (r_lo14) on drain row 16 (MCU 0, Cb freq 0).
    let mut bad_rem = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);
    bad_rem.traces[chroma_idx].values[row * CHROMA_MAIN_WIDTH + CHROMA_COL_QUANT_CB_START + 1] +=
        Val::ONE;
    let res_rem = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let p = prove_hop1(&config, &setup, &bad_rem).expect("prove bad rem");
        verify_hop1_committed(&config, &setup, &p)
    }));
    match res_rem {
        Err(_) => {}
        Ok(verify_res) => assert!(
            verify_res.is_err(),
            "flipped DCT remainder must fail verification"
        ),
    }

    // 3. Also verify flipped DCT coefficient in public-hash ablation mode.
    let opts_hash = Hop1Options {
        mode: StatementMode::Hop1,
        output_hash: true,
        ..Hop1Options::default()
    };
    let setup_hash = Hop1Setup::new(&config, &dng_spec, opts_hash).expect("setup hash");
    let wit_hash = build_witness(&dng_spec, setup_hash.dct_spec.as_ref(), opts_hash, &zkdb.data);
    let proof_hash = prove_hop1(&config, &setup_hash, &wit_hash).expect("prove hash");
    let mut bad_blocks = wit_hash.dct_blocks.clone().unwrap();
    bad_blocks[0][0] = bad_blocks[0][0].wrapping_add(1);
    assert!(
        verify_hop1_with_dct(&config, &setup_hash, &bad_blocks, &proof_hash).is_err(),
        "flipped public DCT coefficient must fail verification"
    );
}

#[test]
fn negative_flipped_output_byte_and_proof_byte() {
    let (zkdb, dng_spec, _ref_rgb) = build_synthetic(64, 64, 14, None, Vec::new());
    let opts_hash = Hop1Options {
        mode: StatementMode::Dng,
        output_hash: true,
        ..Hop1Options::default()
    };
    let config = make_zk_config_seeded(204);
    let setup_hash = Hop1Setup::new(&config, &dng_spec, opts_hash).expect("setup hash");
    let wit = build_witness(&dng_spec, None, opts_hash, &zkdb.data);
    let proof = prove_hop1(&config, &setup_hash, &wit).expect("prove");

    // Flip 1 output RGB byte -> verification fails.
    let mut bad_rgb = wit.rgb_out.clone();
    let mid = bad_rgb.len() / 2;
    bad_rgb[mid] ^= 1;
    assert!(
        verify_hop1_with_rgb(&config, &setup_hash, &bad_rgb, &proof).is_err(),
        "flipped output RGB byte must fail verification"
    );

    // Flip 1 byte in serialized proof that still deserializes -> verification fails.
    let raw = serialize_proof(&proof).expect("serialize");
    let mut checked = false;
    for offset in (0..raw.len()).step_by(17) {
        let mut flipped = raw.clone();
        flipped[offset] ^= 0x01;
        if let Ok(bad_proof) = deserialize_proof(&flipped) {
            assert!(
                verify_hop1_with_rgb(&config, &setup_hash, &wit.rgb_out, &bad_proof).is_err(),
                "proof with flipped byte at offset {offset} must fail verification"
            );
            checked = true;
            break;
        }
    }
    assert!(
        checked,
        "expected at least one flipped proof byte to deserialize and fail verification"
    );
}

#[test]
fn zk_lookup_terminals_are_masked_hop1() {
    let (zkdb, dng_spec, _ref_rgb) = build_synthetic(64, 64, 15, None, Vec::new());
    let opts = Hop1Options::default();
    let cfg1 = make_zk_config();
    let cfg2 = make_zk_config();
    let setup1 = Hop1Setup::new(&cfg1, &dng_spec, opts).expect("setup1");
    let setup2 = Hop1Setup::new(&cfg2, &dng_spec, opts).expect("setup2");
    let witness = build_witness(&dng_spec, setup1.dct_spec.as_ref(), opts, &zkdb.data);

    let p1 = prove_hop1(&cfg1, &setup1, &witness).expect("prove1");
    let p2 = prove_hop1(&cfg2, &setup2, &witness).expect("prove2");
    verify_hop1_committed(&cfg1, &setup1, &p1).expect("verify1");
    verify_hop1_committed(&cfg2, &setup2, &p2).expect("verify2");

    assert_eq!(p1.lookup_terminals.len(), 6);
    assert!(p1.lookup_terminals.iter().all(Option::is_some));
    let t1: Vec<_> = p1
        .lookup_terminals
        .iter()
        .map(|t| t.as_ref().map(|x| x.0))
        .collect();
    let t2: Vec<_> = p2
        .lookup_terminals
        .iter()
        .map(|t| t.as_ref().map(|x| x.0))
        .collect();
    assert_ne!(
        t1, t2,
        "masked lookup terminals must differ across independent ZK runs"
    );
}

#[test]
fn crosscheck_hop1_64x64_multi_strip_develop() {
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(64, 64, 19, None, Vec::new());
    // 64 scanlines x 68 steps = 4352 rows; cap at 2048 -> 3 DevelopAir strips.
    let opts = Hop1Options {
        max_develop_height: 2048,
        ..Hop1Options::default()
    };
    let config = make_zk_config_seeded(301);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup multi-strip");
    assert_eq!(setup.num_develop_strips, 3);
    assert_eq!(setup.airs.len(), 8);

    let witness = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);
    assert_eq!(witness.rgb_out, ref_rgb);
    let dct = setup.dct_spec.as_ref().expect("dct_spec");
    let ref_enc = dct
        .operator
        .encode_coeffs_with_remainders(&ref_rgb, dct.width, dct.height, &dct.qtables)
        .expect("jpeg-core encode");
    assert_eq!(witness.dct_blocks.as_ref().unwrap(), &ref_enc.coeffs.blocks);
    assert_eq!(witness.dct_remainders.as_ref().unwrap(), &ref_enc.remainders);

    let proof = prove_hop1(&config, &setup, &witness).expect("prove multi-strip");
    verify_hop1_committed(&config, &setup, &proof).expect("verify multi-strip");

    // Flip one developed RGB value in the second DevelopAir strip (AIR index 2) -> must fail.
    let mut bad = witness;
    bad.traces[2].values[4 * 34 + 31] += Val::ONE;
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let p = prove_hop1(&config, &setup, &bad).expect("prove tampered strip");
        verify_hop1_committed(&config, &setup, &p)
    }));
    match res {
        Err(_) => {}
        Ok(verify_res) => assert!(
            verify_res.is_err(),
            "tampered multi-strip DevelopAir trace must fail verification"
        ),
    }
}

#[test]
fn crosscheck_hop1_non_mcu_multiple_trimmed() {
    let crop = mcu_aligned_full_crop(72, 70);
    assert_eq!(
        crop,
        Some(CropRect {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        })
    );
    let (zkdb, dng_spec, ref_rgb) = build_synthetic(72, 70, 23, crop, Vec::new());
    let opts = Hop1Options::default();
    let config = make_zk_config_seeded(302);
    let setup = Hop1Setup::new(&config, &dng_spec, opts).expect("setup trimmed");
    let witness = build_witness(&dng_spec, setup.dct_spec.as_ref(), opts, &zkdb.data);

    assert_eq!(witness.rgb_out, ref_rgb);
    let dct = setup.dct_spec.as_ref().expect("dct_spec");
    assert_eq!((dct.width, dct.height), (64, 64));
    let ref_enc = dct
        .operator
        .encode_coeffs_with_remainders(&ref_rgb, dct.width, dct.height, &dct.qtables)
        .expect("jpeg-core encode");
    assert_eq!(witness.dct_blocks.as_ref().unwrap(), &ref_enc.coeffs.blocks);
    assert_eq!(witness.dct_remainders.as_ref().unwrap(), &ref_enc.remainders);

    let proof = prove_hop1(&config, &setup, &witness).expect("prove trimmed");
    verify_hop1_committed(&config, &setup, &proof).expect("verify trimmed");
}

#[test]
fn layout_12mp_and_30mp_fit_babybear_two_adicity() {
    assert_eq!(MAX_AIR_HEIGHT, 1 << 24);

    let cases: &[(&str, usize, usize, Option<CropRect>, bool)] = &[
        (
            "3mp-crop",
            2000,
            1504,
            Some(CropRect {
                x: 496,
                y: 368,
                width: 1008,
                height: 752,
            }),
            false,
        ),
        ("3mp-full", 2000, 1504, mcu_aligned_full_crop(2000, 1504), false),
        (
            "12mp-crop",
            4000,
            3000,
            Some(CropRect {
                x: 992,
                y: 752,
                width: 2000,
                height: 1504,
            }),
            false,
        ),
        ("12mp-full", 4000, 3000, mcu_aligned_full_crop(4000, 3000), true),
        (
            "30mp-crop",
            6000,
            5000,
            Some(CropRect {
                x: 1488,
                y: 1248,
                width: 2992,
                height: 2496,
            }),
            false,
        ),
        ("30mp-full", 6000, 5000, mcu_aligned_full_crop(6000, 5000), true),
    ];

    for &(name, w, h, crop, use_headline_redaction) in cases {
        let redactions = if use_headline_redaction {
            headline_hop1_redactions(w, h)
        } else {
            Vec::new()
        };
        if use_headline_redaction {
            assert_eq!(redactions.len(), 1, "{name} should have 1 headline redaction");
        }
        let desc = default_daylight_descriptor(
            CfaPhase::Rggb,
            14,
            [512, 513, 512, 511],
            16_383,
            crop,
            redactions,
        );
        let dng_spec = DngPublicSpec::compile(w, h, desc).expect("compile DngPublicSpec");
        let dct_spec = DctPublicSpec::compile(dng_spec.crop.width, dng_spec.crop.height, 75, 16)
            .expect("compile DctPublicSpec");
        let opts = Hop1Options::default();
        let airs = build_airs(&dng_spec, Some(&dct_spec), opts);
        for (i, air) in airs.iter().enumerate() {
            let th = air.trace_height();
            assert!(
                th <= MAX_AIR_HEIGHT,
                "{name}: AIR {i} height {th} exceeds BabyBear hiding-FRI cap {MAX_AIR_HEIGHT}"
            );
        }
        if name == "12mp-full" {
            assert_eq!((dng_spec.crop.width, dng_spec.crop.height), (4000, 2992));
            assert_eq!(airs.len(), 6);
            assert_eq!(airs[0].trace_height(), 1 << 22);
            assert_eq!(airs[1].trace_height(), 1 << 24);
        } else if name == "30mp-full" {
            assert_eq!((dng_spec.crop.width, dng_spec.crop.height), (6000, 4992));
            // 2 DevelopAir strips -> 7 AIRs total.
            assert_eq!(airs.len(), 7);
            assert_eq!(airs[0].trace_height(), 1 << 23);
            assert_eq!(airs[1].trace_height(), 1 << 24);
            assert_eq!(airs[2].trace_height(), 1 << 24);
            assert_eq!(airs[5].trace_height(), 1 << 23); // DctLumaAir
            assert_eq!(airs[6].trace_height(), 1 << 21); // DctChromaAir
        }
    }
}
