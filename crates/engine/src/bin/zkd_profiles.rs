//! Export and derive Zkd edit profiles.
//!
//! Usage:
//! - `zkd_profiles dump` prints every registered profile as JSON (design choices, derived
//!   bounds, the quantities that enter the knowledge-error ledger, and every Module-SIS instance
//!   with its radius).
//! - `zkd_profiles derive <W> <H> <edit> [zk] [K=V ...]` derives the profile for one public
//!   statement (edit `crop`, `redact`, `crop_redact`, `gray`, `blur`, `resize`, `downscale2x`;
//!   keys `x0 y0 cw ch rw rh bx by out_w out_h`) and prints its JSON plus derivation timings.
//! - `zkd_profiles vk [names...]` builds the reusable verifier key of each registered profile
//!   (all when no name is given) and prints its size and build time.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use zkd_engine::compress::{ZkEditRootLayout, VerifierKey};
use zkd_engine::edit::EditDesc;
use zkd_engine::profile::{
    estimate_msis_core_svp, msis_modulus_log2, registered_edit_profile, EditKind, EditProfile,
    ProfileId, REGISTERED_EDIT_PROFILE_IDS,
};
use zkd_engine::profile_builder;
use zkd_engine::ring::D;

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn ceil_log2(x: usize) -> usize {
    x.max(1).next_power_of_two().trailing_zeros() as usize
}

/// Reference statement of a registered profile (the benchmark geometry of its tier).
fn reference_desc(p: &EditProfile) -> EditDesc {
    let (w, h) = match p.camera.params.m {
        8192 => (6000, 5000),
        4096 => (4000, 3000),
        _ => (2048, 1536),
    };
    let (crop, boxr, crop_box) = match (w, h) {
        (6000, 5000) => ((1488, 1248, 3008, 2512), (2048, 1712, 1904, 1584), (560, 464, 1904, 1584)),
        (4000, 3000) => ((992, 752, 2000, 1504), (1360, 1024, 1264, 944), (368, 272, 1264, 944)),
        _ => ((512, 384, 1024, 768), (704, 528, 640, 480), (192, 144, 640, 480)),
    };
    match p.edit_kind {
        EditKind::Crop => EditDesc::Crop {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: crop.0,
            y0: crop.1,
            cw: crop.2,
            ch: crop.3,
        },
        EditKind::Redact => EditDesc::redact_mid_grey(w, h, 3, boxr.0, boxr.1, boxr.2, boxr.3),
        EditKind::CropRedact => EditDesc::crop_redact_mid_grey(
            w, h, 3, crop.0, crop.1, crop.2, crop.3, crop_box.0, crop_box.1, crop_box.2, crop_box.3,
        ),
        EditKind::Grayscale => EditDesc::Grayscale { w_in: w, h_in: h },
        EditKind::BoxBlur => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
        EditKind::Downscale2x => EditDesc::Downscale2x { w_in: w, h_in: h, channels: 3 },
        EditKind::Develop => unreachable!("development profiles carry no edit descriptor"),
        EditKind::Resize => {
            let (wo, ho) = if w == 2048 { (1024, 768) } else { (1920, 1080) };
            EditDesc::Resize { w_in: w, h_in: h, channels: 3, w_out: wo, h_out: ho }
        }
    }
}

fn kind_name(k: EditKind) -> &'static str {
    match k {
        EditKind::Crop => "crop",
        EditKind::Grayscale => "gray",
        EditKind::BoxBlur => "blur",
        EditKind::Resize => "resize",
        EditKind::Redact => "redact",
        EditKind::CropRedact => "crop_redact",
        EditKind::Downscale2x => "downscale2x",
        EditKind::Develop => "develop",
    }
}

fn profile_json(p: &EditProfile, desc: &EditDesc) -> String {
    let pv = &p.camera.params;
    let mut o = String::new();
    let ell_v = 6 + pv.m.trailing_zeros() as usize + ceil_log2(pv.r);
    let out_len = desc.output_len().unwrap_or(0);
    let base_ell_w = ceil_log2(out_len);
    let (ell_w_ref, ell_w_max) = match p.rem_layout() {
        Some(rl) => {
            let min_rem = 6 + rl.m_rem.trailing_zeros() as usize + ceil_log2(rl.r_plane);
            (base_ell_w.max(min_rem), min_rem)
        }
        None => (base_ell_w, ell_v),
    };
    let _ = write!(
        o,
        "{{\"name\":\"{}\",\"id\":{},\"kind\":\"{}\",\"zk\":{},\"edit_digest\":\"{}\",\"camera_digest\":\"{}\",",
        p.id.name(),
        p.id as u8,
        kind_name(p.edit_kind),
        p.is_zk(),
        hex(&p.edit_digest),
        hex(&p.camera.camera_digest)
    );
    let _ = write!(
        o,
        "\"camera\":{{\"id\":{},\"m\":{},\"r\":{},\"kappa\":{},\"kappa2\":{},\"m_cam_blind\":{}}},",
        p.camera.id as u8,
        pv.m,
        pv.r,
        pv.kappa,
        pv.kappa2,
        p.camera.blind_cols()
    );
    match (&p.params_rem, p.rem_layout(), p.root_cfg.rem) {
        (Some(pr), Some(rl), Some(rc)) => {
            let _ = write!(
                o,
                "\"rem\":{{\"m_rem\":{},\"r_plane\":{},\"l_planes\":{},\"r_rem\":{},\"kappa_rem\":{},\"kappa_brem\":{},\"kappa_drem\":{},\"split_base\":{}}},",
                rl.m_rem, rl.r_plane, rl.l_planes, pr.r, pr.kappa, pr.kappa2, rc.kappa_drem, rc.split_base
            );
        }
        _ => o.push_str("\"rem\":null,"),
    }
    let (n_0, ell_norm_0) = if p.is_zk() {
        let lay = ZkEditRootLayout::from_config(
            pv,
            p.params_rem.as_ref(),
            p.r_plane,
            p.l_planes,
            &p.root_cfg,
        )
        .expect("ZK root layout");
        (lay.num_vars, p.root_cfg.zk_cfg.as_ref().map_or(0, |z| z.ell_norm_0))
    } else {
        (
            zkd_engine::compress::edit_root_witness_len(
                pv.kappa,
                pv.r,
                pv.m,
                p.params_rem.as_ref().map(|pr| (pr.kappa, pr.r, pr.m)),
            ),
            0,
        )
    };
    let _ = write!(
        o,
        "\"root\":{{\"n_0\":{},\"beta_0\":{},\"split_base_v\":{},\"kappa_dw\":{},\"kappa_alg\":{},\"ell_norm_0\":{}}},",
        n_0,
        p.root_cfg.beta_0,
        p.root_cfg.split_base_v,
        p.root_cfg.kappa_dw,
        p.root_cfg.zk_cfg.as_ref().map_or(0, |z| z.kappa_alg),
        ell_norm_0
    );
    o.push_str("\"levels\":[");
    let mut n_cur = n_0;
    let mut ell_norms = vec![ell_norm_0];
    for (i, l) in p.schedule.levels.iter().enumerate() {
        let next_norm = if p.is_zk() {
            let lay = l.zk_layout(n_cur).expect("ZK fold layout");
            n_cur = lay.num_vars;
            lay.next_norm_num_vars
        } else {
            n_cur = l.next_witness_len(n_cur);
            None
        };
        if let Some(e) = next_norm {
            ell_norms.push(e);
        }
        let _ = write!(
            o,
            "{}{{\"r\":{},\"kappa_a\":{},\"kappa_b\":{},\"kappa_d\":{},\"split_base\":{},\"digit_log_base\":{},\"digits\":{},\"beta_out\":{},\"n_out\":{}}}",
            if i > 0 { "," } else { "" },
            l.r,
            l.kappa_a,
            l.kappa_b,
            l.kappa_d,
            l.split_base.unwrap_or(0),
            l.digit_log_base,
            l.digits,
            l.beta_out,
            n_cur
        );
    }
    o.push_str("],");
    if p.is_zk() {
        let zt = p.schedule.zk_terminal.as_ref().expect("ZK terminal");
        let lay = zt.checked_layout(n_cur).expect("ZK terminal layout");
        ell_norms.push(lay.ell_norm_6);
        let _ = write!(
            o,
            "\"terminal\":{{\"r_term\":{},\"kappa_term\":{},\"kappa_mu\":{},\"m_term\":{}}},",
            zt.r_term, zt.kappa_term, zt.kappa_mu, lay.m_term
        );
    } else {
        let t = &p.schedule.terminal;
        let _ = write!(
            o,
            "\"terminal\":{{\"r_term\":{},\"kappa_term\":{},\"beta_term_2\":{},\"beta_term_inf\":{},\"m_term\":{}}},",
            t.r_term,
            t.kappa_term,
            t.beta_term_2,
            t.beta_term_inf,
            t.chunk_width(n_cur)
        );
    }
    let _ = write!(
        o,
        "\"ell_norms\":{:?},\"ell_v\":{},\"ell_w_ref\":{},\"ell_w_max\":{},\"ref_desc\":\"{:?}\",\"proof_bytes_ref\":{},",
        ell_norms,
        ell_v,
        ell_w_ref,
        ell_w_max,
        desc,
        p.expected_proof_size(desc).map_or(0, |s| s.total_bytes)
    );
    o.push_str("\"msis\":[");
    let logq = msis_modulus_log2();
    for (i, inst) in p.msis_instances().iter().enumerate() {
        let b = estimate_msis_core_svp(inst.rank, D, logq, inst.l2_radius.log2(), None)
            .map_or(0, |e| e.b);
        let _ = write!(
            o,
            "{}{{\"name\":\"{}\",\"rank\":{},\"width\":{},\"l2_radius\":{:.0},\"b_rust\":{}}}",
            if i > 0 { "," } else { "" },
            inst.name,
            inst.rank,
            inst.width,
            inst.l2_radius,
            b
        );
    }
    o.push_str("]}");
    o
}

fn parse_desc(args: &[String]) -> (EditDesc, bool) {
    let w: usize = args[0].parse().expect("W");
    let h: usize = args[1].parse().expect("H");
    let edit = args[2].as_str();
    let mut zk = false;
    let mut kv: HashMap<String, usize> = HashMap::new();
    for a in &args[3..] {
        if a == "zk" {
            zk = true;
        } else if let Some((k, v)) = a.split_once('=') {
            kv.insert(k.to_string(), v.parse().expect("integer value"));
        }
    }
    let g = |k: &str, d: usize| kv.get(k).copied().unwrap_or(d);
    let desc = match edit {
        "crop" => EditDesc::Crop {
            w_in: w,
            h_in: h,
            channels: 3,
            x0: g("x0", w / 4),
            y0: g("y0", h / 4),
            cw: g("cw", w / 2),
            ch: g("ch", h / 2),
        },
        "redact" => EditDesc::redact_mid_grey(
            w,
            h,
            3,
            g("x0", w / 4),
            g("y0", h / 4),
            g("rw", w / 2),
            g("rh", h / 2),
        ),
        "crop_redact" => EditDesc::crop_redact_mid_grey(
            w,
            h,
            3,
            g("x0", w / 4),
            g("y0", h / 4),
            g("cw", w / 2),
            g("ch", h / 2),
            g("bx", w / 8),
            g("by", h / 8),
            g("rw", w / 4),
            g("rh", h / 4),
        ),
        "gray" => EditDesc::Grayscale { w_in: w, h_in: h },
        "blur" => EditDesc::BoxBlur { w_in: w, h_in: h, channels: 3 },
        "downscale2x" => EditDesc::Downscale2x { w_in: w, h_in: h, channels: 3 },
        "resize" => EditDesc::Resize {
            w_in: w,
            h_in: h,
            channels: 3,
            w_out: g("out_w", 1920),
            h_out: g("out_h", 1080),
        },
        other => panic!("unknown edit {other}"),
    };
    (desc, zk)
}

fn main() {
    // `ZKD_PROFILES_ARGS` supplies the arguments when the binary runs under a harness that
    // cannot pass command-line arguments.
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        if let Ok(s) = std::env::var("ZKD_PROFILES_ARGS") {
            args = s.split_whitespace().map(str::to_string).collect();
        }
    }
    match args.first().map(String::as_str) {
        Some("dump") | None => {
            let rows: Vec<String> = REGISTERED_EDIT_PROFILE_IDS
                .iter()
                .map(|&id| {
                    let p = registered_edit_profile(id).unwrap();
                    profile_json(&p, &reference_desc(&p))
                })
                .collect();
            println!("[\n{}\n]", rows.join(",\n"));
        }
        Some("derive") => {
            assert!(args.len() >= 4, "usage: zkd_profiles derive <W> <H> <edit> [zk] [K=V ...]");
            let (desc, zk) = parse_desc(&args[1..]);
            let t0 = Instant::now();
            let p = profile_builder::edit_profile_for_geometry(&desc, zk).unwrap_or_else(|| {
                let (w, h, c) = desc.input_dims();
                let why = profile_builder::camera_profile_for_geometry(w, h, c, zk)
                    .ok_or_else(|| "no camera profile for this geometry".to_string())
                    .and_then(|cam| {
                        profile_builder::derive_design_explained(
                            &cam,
                            EditKind::from_desc(&desc),
                            profile_builder::rem_layout_for_desc(&desc).flatten(),
                        )
                        .map(|_| ())
                    });
                panic!("no profile admits {desc:?}: {why:?}")
            });
            let derive_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let again = profile_builder::edit_profile_for_geometry(&desc, zk).unwrap();
            let cached_s = t1.elapsed().as_secs_f64();
            assert!(again == p && p.validate(&desc));
            let t2 = Instant::now();
            let vk = VerifierKey::new(&p);
            let vk_s = t2.elapsed().as_secs_f64();
            eprintln!(
                "DERIVE profile={} camera_id={:?} derive_s={derive_s:.4} cached_s={cached_s:.6} vk_bytes={} vk_build_s={vk_s:.4} gate_failures={}",
                p.id.name(),
                p.camera.id,
                vk.size_bytes(),
                profile_builder::msis_gate_failures(&p).len()
            );
            println!("{}", profile_json(&p, &desc));
        }
        Some("vk") => {
            let names: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            println!("profile,zk,vk_bytes,vk_build_s,profile_build_s");
            for &id in REGISTERED_EDIT_PROFILE_IDS {
                if !names.is_empty() && !names.contains(&id.name()) {
                    continue;
                }
                let t0 = Instant::now();
                let p = registered_edit_profile(id).unwrap();
                let build_s = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let vk = VerifierKey::new(&p);
                let vk_s = t1.elapsed().as_secs_f64();
                println!("{},{},{},{vk_s:.4},{build_s:.6}", id.name(), p.is_zk(), vk.size_bytes());
            }
        }
        Some(other) => {
            let _ = ProfileId::InsecureTestOnly;
            panic!("unknown command {other}; use dump | derive | vk")
        }
    }
}
