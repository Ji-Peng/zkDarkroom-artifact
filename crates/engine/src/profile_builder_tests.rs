//! Tests for the deterministic profile builder.

use super::*;
use crate::compress::{
    commit_camera_for_profile_with_seed_and_threads, prove_edit_compressed_with_blinding,
    verify_edit_compressed,
};
use crate::e2e::pack_image;
use crate::mldsa;
use crate::profile::{registered_edit_profile, REGISTERED_EDIT_PROFILE_IDS};
use crate::zk;
use std::time::Instant;

fn descs(w: usize, h: usize) -> Vec<(&'static str, EditDesc)> {
    let (cw, ch) = (w / 2, h / 2);
    vec![
        ("crop", EditDesc::Crop { w_in: w, h_in: h, channels: 3, x0: w / 4, y0: h / 4, cw, ch }),
        ("redact", EditDesc::redact_mid_grey(w, h, 3, w / 3, h / 3, w / 4, h / 4)),
        ("gray", EditDesc::Grayscale { w_in: w, h_in: h }),
        ("blur", EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 }),
        ("down2x", EditDesc::Downscale2x { w_in: w & !1, h_in: h & !1, channels: 3 }),
        (
            "resize",
            EditDesc::Resize { w_in: w, h_in: h, channels: 3, w_out: w * 5 / 8, h_out: h * 5 / 8 },
        ),
    ]
}

fn min_block(p: &EditProfile) -> usize {
    p.msis_instances()
        .iter()
        .map(|i| {
            estimate_msis_core_svp(i.rank, D, msis_modulus_log2(), i.l2_radius.log2(), None)
                .map_or(0, |e| e.b)
        })
        .min()
        .unwrap_or(0)
}

#[test]
fn camera_layout_rule_reproduces_registered_tiers() {
    assert_eq!(camera_layout_for_input(6000 * 5000 * 3), Some((8192, 172)));
    assert_eq!(camera_layout_for_input(4000 * 3000 * 3), Some((4096, 138)));
    assert_eq!(camera_layout_for_input(2048 * 1536 * 3), Some((1024, 144)));
    for (w, h, cam, cam_zk) in [
        (6000, 5000, CameraProfile::hc_30mp(), CameraProfile::hc_cam_30mp_zk()),
        (4000, 3000, CameraProfile::hc_12mp(), CameraProfile::hc_cam_12mp_zk()),
        (2048, 1536, CameraProfile::hc_3mp(), CameraProfile::hc_cam_3mp_zk()),
    ] {
        assert_eq!(camera_profile_for_geometry(w, h, 3, false), Some(cam));
        assert_eq!(camera_profile_for_geometry(w, h, 3, true), Some(cam_zk));
    }
    for bytes in [1usize, 63, 64, 100_000, 921_600, 37_601_280, 180_195_840] {
        let (m, r) = camera_layout_for_input(bytes).unwrap();
        assert!(is_canonical_camera_layout(m, r), "{bytes}: ({m}, {r})");
        assert!(D * m * r >= bytes);
    }
}

/// On the reference geometries the statement-level entry point returns exactly the registered
/// profiles, for any crop or redaction rectangle (the rectangle is part of the public statement,
/// not of the profile), and every registered design rebuilds its registered profile.
#[test]
fn reference_geometries_select_registered_profiles() {
    for &id in REGISTERED_EDIT_PROFILE_IDS {
        let reg = registered_edit_profile(id).unwrap();
        let (w, h) = match reg.camera.params.m {
            8192 => (6000, 5000),
            4096 => (4000, 3000),
            _ => (2048, 1536),
        };
        let desc = match reg.edit_kind {
            EditKind::Crop => {
                EditDesc::Crop { w_in: w, h_in: h, channels: 3, x0: 7, y0: 3, cw: 333, ch: 17 }
            }
            EditKind::Redact => EditDesc::redact_mid_grey(w, h, 3, 1, 2, 77, 55),
            EditKind::CropRedact => {
                EditDesc::crop_redact_mid_grey(w, h, 3, 16, 16, 640, 480, 8, 8, 64, 32)
            }
            EditKind::Grayscale => EditDesc::Grayscale { w_in: w, h_in: h },
            EditKind::BoxBlur => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
            EditKind::Downscale2x => EditDesc::Downscale2x { w_in: w, h_in: h, channels: 3 },
            EditKind::Develop => unreachable!("no registered development profile"),
            EditKind::Resize => {
                let (wo, ho) = if w == 2048 { (1024, 768) } else { (1920, 1080) };
                EditDesc::Resize { w_in: w, h_in: h, channels: 3, w_out: wo, h_out: ho }
            }
        };
        let got = edit_profile_for_geometry(&desc, reg.is_zk()).expect("profile");
        assert_eq!(got, reg, "{id:?}");
        let design = registered_design(id).unwrap();
        assert_eq!(build_edit_profile(&design).unwrap(), reg);
    }
}

/// Derived profiles for non-tier geometries pass the Module-SIS gate, are canonical (trusted),
/// and reject tampering. Prints derivation time and expected proof size, and the size of the
/// rule-derived design on each reference geometry next to the frozen profile.
#[test]
fn derived_profiles_pass_gate_and_are_canonical() {
    for (w, h) in [(640usize, 480usize), (4032, 3024), (4080, 3072), (9504, 6320)] {
        for zk in [false, true] {
            for (name, desc) in descs(w, h) {
                let t0 = Instant::now();
                let p = edit_profile_for_geometry(&desc, zk).unwrap_or_else(|| {
                    let cam = camera_profile_for_geometry(w, h, 3, zk);
                    let why = cam.map(|c| {
                        derive_design_explained(
                            &c,
                            EditKind::from_desc(&desc),
                            rem_layout_for_desc(&desc).flatten(),
                        )
                        .err()
                    });
                    panic!("no profile for {name} {w}x{h} zk={zk}: {why:?}")
                });
                let derive_s = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let again = edit_profile_for_geometry(&desc, zk).unwrap();
                let cached_s = t1.elapsed().as_secs_f64();
                assert_eq!(p, again);
                assert!(p.validate(&desc), "{name} {w}x{h} zk={zk}");
                assert!(p.is_registered() && p.camera.is_registered());
                assert!(msis_gate_failures(&p).is_empty());
                let size = p.expected_proof_size(&desc).unwrap().total_bytes;
                let ar: Vec<usize> = p.schedule.levels.iter().map(|l| l.r).collect();
                eprintln!(
                    "DERIVED {name} {w}x{h} zk={zk} id={:?} cam={:?} m={} r={} k=({},{}) rem={:?} sb={} arities={ar:?} min_b={} bytes={size} derive_s={derive_s:.4} cached_s={cached_s:.6}",
                    p.id,
                    p.camera.id,
                    p.camera.params.m,
                    p.camera.params.r,
                    p.camera.params.kappa,
                    p.camera.params.kappa2,
                    p.rem_layout(),
                    p.root_cfg.split_base_v,
                    min_block(&p),
                );
                if matches!(p.id, ProfileId::DerivedEdit | ProfileId::DerivedEditZk) {
                    let mut bad = p.clone();
                    bad.schedule.levels[0].kappa_a += 1;
                    assert!(!bad.is_registered());
                    let mut bad = p.clone();
                    bad.edit_seed[0] ^= 1;
                    assert!(!bad.is_registered());
                }
            }
        }
    }
    // Rule-derived designs on the reference geometries, next to the frozen profiles.
    for (w, h) in [(6000usize, 5000usize), (4000, 3000), (2048, 1536)] {
        for zk in [false, true] {
            for (name, desc) in descs(w, h) {
                let reg = edit_profile_for_geometry(&desc, zk).unwrap();
                let rem = canonical_rem_layout(&reg.camera, &desc).unwrap();
                let d = derive_design(&reg.camera, EditKind::from_desc(&desc), rem).unwrap();
                let p = build_edit_profile(&d).unwrap();
                assert!(msis_gate_failures(&p).is_empty());
                eprintln!(
                    "RULE_VS_FROZEN {name} {w}x{h} zk={zk} frozen_id={:?} frozen_bytes={} rule_bytes={} frozen_rem={:?} rule_rem={:?} frozen_sb={} rule_sb={} rule_sched={:?}",
                    reg.id,
                    reg.expected_proof_size(&desc).unwrap().total_bytes,
                    p.expected_proof_size(&desc).unwrap().total_bytes,
                    reg.rem_layout(),
                    p.rem_layout(),
                    reg.root_cfg.split_base_v,
                    p.root_cfg.split_base_v,
                    d.schedule,
                );
            }
        }
    }
}

/// Re-shaping a seeded schedule equals assembling the schedule from scratch.
#[test]
fn reshaped_schedules_equal_fresh_schedules() {
    for zk in [false, true] {
        for (_, desc) in descs(4080, 3072) {
            let p = edit_profile_for_geometry(&desc, zk).unwrap();
            let cam = p.camera.clone();
            let rem = canonical_rem_layout(&cam, &desc).unwrap();
            let d = derive_design(&cam, EditKind::from_desc(&desc), rem).unwrap();
            let root = build_root(&d).unwrap();
            let template = build_schedule(&d, root.n_0, root.cfg.beta_0).unwrap();
            let n = schedule_arities(&d.schedule).len();
            for trial in 0..20usize {
                let ar: Vec<usize> = (0..n).map(|l| 2 + (trial * 7 + l * 13) % 40).collect();
                let fresh = build_schedule(
                    &ProfileDesign { schedule: with_arities(&d.schedule, &ar), ..d.clone() },
                    root.n_0,
                    root.cfg.beta_0,
                );
                let reshaped =
                    template.with_level_shapes(&shapes(zk, &ar), root.n_0, root.cfg.beta_0);
                assert_eq!(fresh, reshaped, "zk={zk} arities={ar:?}");
            }
        }
    }
}

/// Prove and verify on derived profiles end to end; the verifier re-derives the profile from the
/// signed camera message and the edit description only.
#[test]
fn derived_profiles_prove_and_verify_end_to_end() {
    let (pk, sk) = mldsa::keypair_from_seed(&[0x42u8; mldsa::SEED_BYTES]);
    for zk in [false, true] {
        for (name, desc) in descs(640, 480) {
            let p = edit_profile_for_geometry(&desc, zk).unwrap();
            assert!(matches!(
                p.camera.id,
                CameraProfileId::DerivedCamera | CameraProfileId::DerivedCameraZk
            ));
            let n = desc.input_len().unwrap();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
            let v: Vec<u8> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) as u8
                })
                .collect();
            let f = pack_image(&v, &p.camera.params);
            let blind = zk.then_some([0x5Au8; zk::SECRET_SEED_BYTES]);
            let (u_v, t_v) =
                commit_camera_for_profile_with_seed_and_threads(&p.camera, &f, blind.as_ref(), 4);
            let msg = CameraSignedMsg::from_edit_profile(&p, &desc, u_v.clone());
            let sig = msg.sign_deterministic(&sk);
            let (w, proof) = prove_edit_compressed_with_blinding(
                &p,
                &f,
                &u_v,
                &t_v,
                blind.as_ref(),
                &pk,
                &sig,
                &desc,
            )
            .unwrap_or_else(|e| panic!("prove {name} zk={zk}: {e:?}"));
            assert_eq!(w, desc.apply(&v).0, "{name}: public output must be the canonical edit");
            let bytes = proof.to_bytes(&p);
            assert_eq!(bytes.len(), p.expected_proof_size(&desc).unwrap().total_bytes);
            let vp = edit_profile_for_statement(&msg, &desc).expect("statement profile");
            assert_eq!(vp, p);
            assert!(verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w, &bytes), "{name} zk={zk}");
            let mut w_bad = w.clone();
            w_bad[0] ^= 1;
            assert!(!verify_edit_compressed(&vp, &msg, &pk, &sig, &desc, &w_bad, &bytes));
            eprintln!("E2E_DERIVED {name} zk={zk} id={:?} bytes={} ok", p.id, bytes.len());
        }
    }
}
