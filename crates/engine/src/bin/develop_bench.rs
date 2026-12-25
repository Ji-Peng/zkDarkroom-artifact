//! RAW development benchmark: zero-knowledge proofs and verifications of the development
//! relation (fused linear kernel and tone-table lookup) over a synthetic 14-bit Bayer frame
//! committed by the camera.
//!
//! Env: `DEV_W`, `DEV_H` (frame size, default 4000 x 3000; the registered 12 MP and 30 MP Bayer
//! camera profiles are used at their geometries, a derived limb camera otherwise), `DEV_D`
//! (kernel shift, default 10), `DEV_THREADS` (default 8),
//! `DEV_CROP=1` (shared benchmark crop and redaction box at 12 MP and 30 MP), `BENCH_REPS`
//! (proofs after one warm-up, default 1). Each variable can also be passed as an argument
//! `w=4000 h=3000 d=10 threads=16 crop=0`; `profile_only=1` stops after the profile lines;
//! `hop1=1` proves the Hop 1 relation instead (development and the uplink DCT at Q75 of the
//! developed image, cropped to whole MCUs when no crop is given, in one proof).
//!
//! Prints `key=value` lines: profile, root norm `W_0` and the camera budget, per-phase prover and
//! verifier times, proof size by component, and the resident-set high-water mark (`VmHWM`).

use std::time::Instant;
use zkd_dng_core::{
    CfaPhase, CropRect, DevDescriptor, RedactionBox, SiteKind, ToneParams, TonePoint,
    TONE_POINT_MAX,
};
use zkd_engine::bayer::BayerCameraProfile;
use zkd_engine::dct_proof::DctDesc;
use zkd_engine::develop_proof::{
    prove_develop, prove_hop1, verify_develop, verify_hop1, DevelopCamera, DevelopProfile,
    Hop1DctInputs,
};
use zkd_engine::zk::Shake256Rng;

/// Value of `key` from a `key=value` command-line argument (lower-case key without the `DEV_`
/// prefix), else from the environment, else `d`.
fn env_usize(k: &str, d: usize) -> usize {
    let short = k.trim_start_matches("DEV_").to_ascii_lowercase();
    for a in std::env::args().skip(1) {
        if let Some((key, v)) = a.split_once('=') {
            if key == short {
                return v.parse().expect("numeric argument");
            }
        }
    }
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn rss_kib() -> usize {
    zkd_engine::multihop::procmem::rss_kib()
}

fn hwm_kib() -> usize {
    zkd_engine::multihop::procmem::hwm_kib()
}

fn descriptor(w: usize, h: usize, d: u8, crop: bool) -> DevDescriptor {
    let cfa = CfaPhase::Rggb;
    let mut wb_gains = [256u32; 4];
    for (pos, g) in wb_gains.iter_mut().enumerate() {
        *g = match cfa.site_at_pos(pos) {
            SiteKind::R => 525,
            SiteKind::Gr | SiteKind::Gb => 256,
            SiteKind::B => 397,
        };
    }
    let (crop_rect, boxes) = match (crop, w, h) {
        (true, 4000, 3000) => (
            Some(CropRect {
                x: 992,
                y: 752,
                width: 2000,
                height: 1504,
            }),
            vec![RedactionBox {
                x: 1360 - 992,
                y: 1024 - 752,
                width: 1264,
                height: 944,
                fill: [0; 3],
            }],
        ),
        (true, 6000, 5000) => (
            Some(CropRect {
                x: 1488,
                y: 1248,
                width: 3008,
                height: 2512,
            }),
            vec![RedactionBox {
                x: 2048 - 1488,
                y: 1712 - 1248,
                width: 1904,
                height: 1584,
                fill: [0; 3],
            }],
        ),
        _ => (None, Vec::new()),
    };
    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains,
        wb_shift: 8,
        color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
        matrix_shift: 10,
        kernel_shift: d,
        crop: crop_rect,
        redactions: boxes,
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

fn main() {
    let w = env_usize("DEV_W", 4000);
    let h = env_usize("DEV_H", 3000);
    let d = env_usize("DEV_D", usize::from(zkd_dng_core::DEFAULT_KERNEL_SHIFT)) as u8;
    let zk = true;
    let threads = env_usize("DEV_THREADS", 8);
    let reps = env_usize("BENCH_REPS", 1);
    let hop1 = env_usize("DEV_HOP1", 0) == 1;
    let mut desc = descriptor(w, h, d, env_usize("DEV_CROP", 0) == 1);
    if hop1 && desc.crop.is_none() && (!w.is_multiple_of(16) || !h.is_multiple_of(16)) {
        desc.crop = Some(CropRect { x: 0, y: 0, width: w / 16 * 16, height: h / 16 * 16 });
    }
    let (ow, oh) = desc.crop.map_or((w, h), |c| (c.width, c.height));
    let dct = hop1.then(|| DctDesc::from_quality(ow, oh, 75).expect("DCT descriptor"));
    let derive = |cam: &DevelopCamera| match &dct {
        Some(dd) => DevelopProfile::for_descriptors(cam, &desc, dd),
        None => DevelopProfile::for_descriptor(cam, &desc),
    };

    let registered = match (w, h, zk) {
        (4000, 3000, true) => Some(BayerCameraProfile::bayer_12mp_zk()),
        (6000, 5000, true) => Some(BayerCameraProfile::bayer_30mp_zk()),
        _ => None,
    };
    let t0 = Instant::now();
    let (camera, profile) = match &registered {
        Some(b) => {
            let cam = DevelopCamera::from_bayer(b);
            println!("camera=registered budget_w0={}", b.root_beta0_budget());
            let p = derive(&cam).unwrap_or_else(|e| panic!("profile: {e}"));
            (cam, p)
        }
        None => {
            let mut found = None;
            'o: for kappa in 12..=16 {
                for kappa2 in 5..=8 {
                    let cam = DevelopCamera::derived(w, h, kappa, kappa2, zk);
                    if let Ok(p) = derive(&cam) {
                        println!("camera=derived kappa={kappa} kappa2={kappa2}");
                        found = Some((cam, p));
                        break 'o;
                    }
                }
            }
            found.expect("no development profile")
        }
    };
    let pv = &camera.profile.params;
    println!(
        "profile={} derive_s={:.3}",
        profile.name,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "w={w} h={h} d={d} threads={threads} m_v={} r_v={} kappa={} kappa2={} out_len={} table_len={} w0={}",
        pv.m, pv.r, pv.kappa, pv.kappa2, profile.out_len, profile.table_len, profile.beta_0()
    );
    if zkd_engine::multihop::procmem::peak_mode() != "phase" {
        println!("peak_mode={}", zkd_engine::multihop::procmem::peak_mode());
    }
    println!(
        "rem_layout m_rem={} r_plane={} l_planes={}",
        profile.edit.params_rem.as_ref().unwrap().m,
        profile.edit.r_plane,
        profile.edit.l_planes
    );
    if let Some(l) = zkd_engine::compress::ZkEditRootLayout::from_config(
        pv,
        profile.edit.params_rem.as_ref(),
        profile.edit.r_plane,
        profile.edit.l_planes,
        &profile.edit.root_cfg,
    ) {
        println!("root n0={} ell_norm_0={}", l.num_vars, l.ell_norm_0);
    }
    if let Some(bc) = profile.edit.root_cfg.zk_cfg.as_ref().and_then(|z| z.w1.as_ref()) {
        println!(
            "w1_layout m={} r={} kappa={} kappa2={} kappa_d={} split_base={}",
            bc.params.m, bc.params.r, bc.params.kappa, bc.params.kappa2, bc.kappa_d, bc.split_base
        );
    }
    if let Some(dc) = profile.dct_config() {
        println!(
            "hop1 seg_beta={:?} kappa_dout={} rem=({},{},{}x{}) l_rem={} kappa_drem={} kappa_alg={} arities={:?}",
            dc.seg_beta, dc.kappa_dout, dc.rem.kappa, dc.rem.kappa2, dc.rem.m, dc.rem.r, dc.l_rem,
            dc.kappa_drem, dc.kappa_alg,
            profile.edit.schedule.levels.iter().map(|l| l.r).collect::<Vec<_>>()
        );
    }
    if env_usize("DEV_PROFILE_ONLY", 0) == 1 {
        return;
    }

    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let samples: Vec<u16> = (0..w * h)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let base = 600 + ((i % w) * 9000 / w) as u64 + ((i / w) * 5000 / h) as u64;
            (base + x % 512).min(16_383) as u16
        })
        .collect();
    let op = profile.operator(&desc).unwrap();
    let seed = [5u8; 64];
    let t0 = Instant::now();
    let (u_0, _) = camera.commit(&op, &samples, Some(&seed), threads).unwrap();
    println!("camera_commit_s={:.3}", t0.elapsed().as_secs_f64());
    drop(op);
    let out_seed = [6u8; 64];
    let out = dct.as_ref().map(|dd| {
        let t0 = Instant::now();
        let bf = zkd_dng_core::BayerFrame { samples: &samples, width: w, height: h, cfa: desc.cfa, bits: 14 };
        let rgb = zkd_dng_core::develop(&bf, &desc).expect("reference development");
        let dop = profile.dct_operator(dd).expect("DCT operator");
        let (c, _) = dop.encode_with_remainders(&rgb).expect("DCT");
        let o = profile.dct.as_ref().unwrap().out_commit.commit(&c, Some(&out_seed), threads).expect("u_1");
        println!("output_commit_s={:.3}", t0.elapsed().as_secs_f64());
        o
    });
    let binding = [1u8; 64];
    let rss0 = rss_kib();

    for rep in 0..=reps {
        let mut rng = Shake256Rng::from_seed(b"develop-bench", &[rep as u8; 64]);
        let t0 = Instant::now();
        let (proof, tm) = match (&dct, &out) {
            (Some(dd), Some(o)) => {
                let inputs = Hop1DctInputs { desc: dd, out: o, out_blind_seed: &out_seed };
                prove_hop1(&profile, &binding, &u_0, &samples, &desc, inputs, &seed, &mut rng, threads)
            }
            _ => prove_develop(&profile, &binding, &u_0, &samples, &desc, &seed, &mut rng, threads),
        }
        .expect("prove");
        let prove_s = t0.elapsed().as_secs_f64();
        let (ok, vt) = match (&dct, &out) {
            (Some(dd), Some(o)) => {
                verify_hop1(&profile, &binding, &u_0, &desc, dd, &o.u, &proof, threads, None)
            }
            _ => verify_develop(&profile, &binding, &u_0, &desc, &proof, threads),
        };
        assert!(ok, "verification failed");
        let (total, lookup_bytes, b) = proof.size(&profile);
        let tag = if rep == 0 { "warmup" } else { "run" };
        println!(
            "{tag} rep={rep} prove_s={prove_s:.3} witness_s={:.3} rem_commit_s={:.3} alg_commit_s={:.3} gkr_s={:.3} sc2_s={:.3} q_table_s={:.3} sc1_s={:.3} stage1_s={:.3} root_s={:.3} folds_s={:.3} terminal_s={:.3} dct_commit_s={:.3} dct_sumcheck_s={:.3} peak_table_mib={:.1}",
            tm.witness_s, tm.rem_commit_s, tm.alg_commit_s, tm.gkr_s, tm.sc2_s, tm.q_table_s, tm.sc1_s, tm.stage1_s, tm.root_s,
            tm.folds_s, tm.terminal_s, tm.dct_commit_s, tm.dct_sumcheck_s, tm.peak_table_bytes as f64 / 1048576.0
        );
        println!(
            "{tag} rep={rep} verify_s={:.3} v_compile_s={:.3} v_gkr_s={:.3} v_sc2_s={:.3} v_sc1_s={:.3} v_eval_q_s={:.3} v_root_s={:.3} v_folds_s={:.3} v_dct_s={:.3}",
            vt.total_s, vt.compile_s, vt.gkr_s, vt.sc2_s, vt.sc1_s, vt.eval_q_s, vt.root_s, vt.folds_s, vt.dct_s
        );
        println!(
            "RESULT prove_s={prove_s:.3} verify_s={:.3} proof_bytes={total} w0={} gkr_s={:.3} sc1_s={:.3} q_table_s={:.3} folds_s={:.3} terminal_s={:.3} v_eval_q_s={:.3}",
            vt.total_s, profile.beta_0(), tm.gkr_s, tm.sc1_s, tm.q_table_s, tm.folds_s, tm.terminal_s, vt.eval_q_s
        );
        println!(
            "{tag} rep={rep} proof_bytes={total} lookup={} w1={} u_alg={} u_rem={} sc2={} nu_bits={} sc1={} v_w={} y_v={} v_rem={} y_rem={} folds={} terminal={} sc_norm={}",
            lookup_bytes - proof.w1.serialized_bytes(), proof.w1.serialized_bytes(),
            b.u_alg_bytes, b.u_rem_bytes, b.sc2_bytes, b.nu_bits_bytes, b.sc1_bytes, b.v_w_bytes,
            b.y_v_bytes, b.v_rem_bytes, b.y_rem_bytes, b.folds_bytes, b.terminal_bytes, b.sc_norm_bytes
        );
    }
    println!(
        "rss_before_prove_mib={:.1} vm_hwm_mib={:.1}",
        rss0 as f64 / 1024.0,
        hwm_kib() as f64 / 1024.0
    );
}
