//! Three-hop chain benchmark: Bayer frame -> development and uplink DCT (Hop 1) -> MCU crop
//! (Hop 2) -> public baseline JPEG with the Star-S2 tail (Hop 3).
//!
//! Arguments `key=value`: `w`, `h` (Bayer frame, default 4000 x 3000; the developed image is
//! cropped to a multiple of 16 rows), `mode=star|chain3` (default `star`; `chain3` runs three
//! independent public-terminal proofs with no tail merge or private hand-off), `zkdb=path` (14-bit Bayer frame; overrides `w` and `h`), `hop1_box=x,y,w,h` (neutral-gray fill) (black pixel-domain redaction in developed-image coordinates),
//! `hop2=crop|redact|requant|downscale|orient`, `hop3=sel|requant|downscale|orient`, `q=75`
//! (target JPEG quality for requantization; `orient` publishes with these tables transposed with
//! the axes), `orient=rot90` (one of `identity`, `fliph`, `flipv`, `rot180`, `transpose`, `rot90`,
//! `rot270`, `transverse`) and `tone=num_y,num_c,den,offset` (linear tone of `orient`; default
//! `1,1,1,0`), and `crop=x,y,w,h` (Hop 2 rectangle in MCUs, default the shared
//! 12 MP or 30 MP crop), `jl=dense` (public masked JL projection on every fold instead of the default block-reused committed projection on the first two folds), `jl=ring` (dense, with the ring-negacyclic JL on the first fold of every hop), `threads` (prover, default 8), `vthreads` (verifier, default 1),
//! `reps` (verifications after one warm-up, default 5), `vkey_mb` (comma-separated budgets in MiB:
//! after the runs without a key, repeat the verifications with a verifier key of each budget).
//!
//! `rss_sample_ms` (default 5; 0 turns it off) samples the resident set during the prover so each
//! phase's peak also covers pages released without updating the kernel's high-water mark.
//!
//! `prove_only=1` skips the verifier runs and the size report.
//!
//! Prints `key=value` lines: profile and tail parameters, prover time (total, per hop and per
//! phase), per-hop memory (resident set at the start of each phase and the phase's own peak,
//! with the high-water mark reset at every phase), verifier time (median), proof size by
//! component (compact wire codec), Module-SIS rows of every hop profile and of the tail, JL no-wrap checks, and the
//! resident-set high-water mark. The `RESULT` lines carry the prover phases as `p_*` keys.

#[path = "common/zkdb.rs"]
mod zkdb;
#[path = "common/orient_args.rs"]
mod orient_args;

use std::time::Instant;
use zkd_dng_core::{CfaPhase, CropRect, DevDescriptor, RedactionBox, SiteKind, ToneParams, TonePoint, TONE_POINT_MAX};
use zkd_engine::bayer_signer::{BayerCaptureMeta, CfaPhase as CameraCfaPhase};
use zkd_engine::dct_proof::DctDesc;
use zkd_engine::hop2::Hop2Desc;
use zkd_engine::hop2_div::Hop2DivDesc;
use zkd_engine::hop3_proof::Hop3SelDesc;
use zkd_engine::multihop::{
    chain_size, prove_chain_report, verify_chain_detailed_with_key, ChainDescs, ChainHop2Desc, ChainHop3Desc, ChainMode, ChainProfiles, ChainSecrets,
    ChainVerifierKey, ProveTweaks,
};
use zkd_engine::profile_builder::msis_instance_passes;
use zkd_engine::profile::{estimate_msis_core_svp, msis_modulus_log2};
use zkd_engine::ring::D;
use zkd_engine::vtime;
use zkd_jpeg_core::{McuRect, QuantTables};

#[cfg(feature = "mem-trace")]
#[global_allocator]
static ALLOC: zkd_engine::memtrace::Tracker = zkd_engine::memtrace::Tracker;

fn arg(k: &str) -> Option<String> {
    std::env::args().skip(1).find_map(|a| a.split_once('=').filter(|(key, _)| *key == k).map(|(_, v)| v.to_string()))
}

fn arg_usize(k: &str, d: usize) -> usize {
    arg(k).map(|v| v.parse().expect("numeric argument")).unwrap_or(d)
}

fn dev_desc(w: usize, h: usize) -> DevDescriptor {
    let cfa = CfaPhase::Rggb;
    let mut wb_gains = [256u32; 4];
    for (pos, g) in wb_gains.iter_mut().enumerate() {
        *g = match cfa.site_at_pos(pos) {
            SiteKind::R => 525,
            SiteKind::Gr | SiteKind::Gb => 256,
            SiteKind::B => 397,
        };
    }
    let h16 = h / 16 * 16;
    let redactions = arg("hop1_box").map(|value| {
        let coords: Vec<usize> = value.split(',').map(|v| v.parse().expect("numeric hop1_box coordinate")).collect();
        let [x, y, width, height]: [usize; 4] = coords.try_into().expect("hop1_box must be x,y,w,h");
        vec![RedactionBox { x, y, width, height, fill: [128; 3] }]
    }).unwrap_or_default();
    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains,
        wb_shift: 8,
        color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
        matrix_shift: 10,
        kernel_shift: zkd_dng_core::DEFAULT_KERNEL_SHIFT,
        crop: (h16 != h || !w.is_multiple_of(16)).then_some(CropRect { x: 0, y: 0, width: w / 16 * 16, height: h16 }),
        redactions,
        tone: ToneParams {
            exposure_ev_hundredths: 35,
            curve: vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 1_500, y: 1_250 },
                TonePoint { x: 5_000, y: 5_000 },
                TonePoint { x: 8_500, y: 8_850 },
                TonePoint { x: TONE_POINT_MAX, y: TONE_POINT_MAX },
            ],
        },
        output_bits: 8,
    }
}

fn vm_hwm_kib() -> usize {
    zkd_engine::multihop::procmem::hwm_kib()
}

fn main() {
    let input = arg("zkdb").map(|path| zkdb::Input::read(&path).expect("read zkdb input"));
    let w = input.as_ref().map_or_else(|| arg_usize("w", 4000), |i| i.frame.width as usize);
    let h = input.as_ref().map_or_else(|| arg_usize("h", 3000), |i| i.frame.height as usize);
    assert!(w >= 32 && h >= 32 && w.is_multiple_of(2) && h.is_multiple_of(2), "dimensions must be even and at least 32 for the chain edits");
    let threads = arg_usize("threads", 8);
    let vthreads = arg_usize("vthreads", 1);
    let reps = arg_usize("reps", 5);
    let (w1, h1) = (w / 16 * 16, h / 16 * 16);
    let crop: Vec<usize> = match arg("crop") {
        Some(c) => c.split(',').map(|x| x.parse().unwrap()).collect(),
        None if w == 4000 => vec![62, 47, 125, 94],
        None if w == 6000 => vec![93, 78, 188, 157],
        None => vec![0, 0, (w1 / 16).max(2) - 1, (h1 / 16).max(2) - 1],
    };
    let mode_arg = arg("mode").unwrap_or_else(|| "star".to_string());
    let mode = match mode_arg.as_str() {
        "star" => ChainMode::Star,
        "chain3" => ChainMode::CommitAndProve,
        _ => panic!("unsupported mode: {mode_arg} (expected star or chain3)"),
    };
    let hop2_edit = arg("hop2").unwrap_or_else(|| "crop".to_string());
    let hop3_edit = arg("hop3").unwrap_or_else(|| "sel".to_string());
    let quality = u8::try_from(arg_usize("q", 75)).expect("q must be a JPEG quality");
    let target = QuantTables::from_quality(quality).expect("q must be in 1..=100");
    let q75 = QuantTables::from_quality(75).unwrap();
    let rect = McuRect::new(crop[0], crop[1], crop[2], crop[3]);
    let hop2 = match hop2_edit.as_str() {
        "crop" => ChainHop2Desc::Selection(Hop2Desc::Crop { in_width: w1, in_height: h1, rect }),
        "redact" => ChainHop2Desc::Selection(Hop2Desc::Redact { width: w1, height: h1, boxes: vec![rect] }),
        "requant" => ChainHop2Desc::Division(Hop2DivDesc::Requantize { width: w1, height: h1, q_in: q75.clone(), q_out: target.clone() }),
        "downscale" => ChainHop2Desc::Division(Hop2DivDesc::Downscale2x { in_width: w1, in_height: h1, scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT, q_in: q75.clone(), q_out: q75.clone() }),
        "orient" => ChainHop2Desc::Division(orient_args::orient_desc(w1, h1, arg("orient").as_deref(), arg("tone").as_deref(), &q75, &target)),
        _ => panic!("unsupported hop2 edit: {hop2_edit}"),
    };
    if let ChainHop2Desc::Selection(d) = &hop2 { d.validate().expect("Hop 2 edit geometry is incompatible with the input frame"); }
    let (w2, h2) = hop2.out_dims();
    let q2 = match &hop2 { ChainHop2Desc::Selection(_) => q75.clone(), ChainHop2Desc::Division(d) => d.q_out().clone() };
    let hop3 = match hop3_edit.as_str() {
        "sel" => ChainHop3Desc::Selection(Hop3SelDesc::Identity { width: w2, height: h2, qtables: q2 }),
        "requant" => ChainHop3Desc::Division(Hop2DivDesc::Requantize { width: w2, height: h2, q_in: q2, q_out: target }),
        "downscale" => ChainHop3Desc::Division(Hop2DivDesc::Downscale2x { in_width: w2, in_height: h2, scale_shift: zkd_jpeg_core::DEFAULT_SCALE_SHIFT, q_in: q2.clone(), q_out: q2 }),
        "orient" => ChainHop3Desc::Division(orient_args::orient_desc(w2, h2, arg("orient").as_deref(), arg("tone").as_deref(), &q2, &target)),
        _ => panic!("unsupported hop3 edit: {hop3_edit}"),
    };
    let (ow, oh) = match &hop3 { ChainHop3Desc::Selection(d) => d.out_dims(), ChainHop3Desc::Division(d) => d.out_dims() };
    let mut develop = dev_desc(w, h);
    if let Some(input) = &input { input.apply(&mut develop).expect("zkdb descriptor metadata"); }
    let descs = ChainDescs {
        develop,
        dct: DctDesc::from_quality(w1, h1, 75).unwrap(),
        hop2, hop3,
    };
    println!("edits mode={mode_arg} hop1_box={:?} hop2={hop2_edit} hop2_rect={rect:?} hop3={hop3_edit} q={quality} orient={} tone={}", descs.develop.redactions, arg("orient").unwrap_or_else(|| "rot90".into()), arg("tone").unwrap_or_else(|| "1,1,1,0".into()));
    println!("geometry bayer={w}x{h} developed={w1}x{h1} published={ow}x{oh}");
    if zkd_engine::multihop::procmem::peak_mode() != "phase" {
        println!("peak_mode={}", zkd_engine::multihop::procmem::peak_mode());
    }
    let t = Instant::now();
    zkd_engine::fold::set_ring_jl_first_fold(arg("jl").as_deref() == Some("ring"));
    zkd_engine::fold::set_jl_tower(!matches!(arg("jl").as_deref(), Some("dense") | Some("ring")));
    zkd_engine::rel::set_shared_matrices(arg("shared").as_deref() != Some("0"));
    zkd_engine::fold::set_shared_rows(arg("shared_rows").as_deref() != Some("0"));
    zkd_engine::fold::set_verifier_ntt_agg(arg("ntt_agg").as_deref() != Some("0"));
    let prof = ChainProfiles::derive_with_mode(w, h, &descs, mode).expect("chain profiles");
    println!("profiles_s={:.3}", t.elapsed().as_secs_f64());
    let sched_list: Vec<(&str, &zkd_engine::fold::Schedule)> = if mode == ChainMode::CommitAndProve {
        let h3_sched = prof.hop3_div.as_ref().map_or(&prof.hop3.schedule, |p| &p.schedule);
        vec![("hop1", &prof.hop1.edit.schedule), ("hop2", &prof.hop2.schedule), ("hop3", h3_sched)]
    } else {
        vec![("hop1", &prof.hop1.edit.schedule), ("hop2", &prof.hop2.schedule)]
    };
    for (name, sched) in sched_list {
        let levels: Vec<String> = sched
            .levels
            .iter()
            .map(|l| {
                let tower = l.zk_config.as_ref().is_some_and(|c| c.jl_tower);
                format!("r={} ranks=({},{},{}) split={:?} beta_out={}{}", l.r, l.kappa_a, l.kappa_b, l.kappa_d, l.split_base, l.beta_out, if tower { " tower" } else { "" })
            })
            .collect();
        println!("sched hop={name} {}", levels.join(" | "));
    }
    for (hop, inst) in prof.msis_instances() {
        let e = estimate_msis_core_svp(inst.rank, D, msis_modulus_log2(), inst.l2_radius.log2(), None);
        println!(
            "msis hop={hop} name={} rank={} width={} radius={:.4e} block={} pass={}",
            inst.name, inst.rank, inst.width, inst.l2_radius, e.map_or(0, |e| e.b), msis_instance_passes(&inst)
        );
    }
    if arg("profile_only").is_some() {
        return;
    }

    let mut x = 0x9E37_79B9u64;
    let synthetic: Vec<u16> = input.as_ref().map_or_else(|| (0..w * h)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 16_384) as u16
        })
        .collect(), |_| Vec::new());
    let samples = input.as_ref().map_or(synthetic.as_slice(), |i| i.frame.data.as_slice());
    let sec = ChainSecrets { samples, camera_meta: input.as_ref().map_or_else(|| BayerCaptureMeta { cfa: CameraCfaPhase::from_u8(descs.develop.cfa as u8).unwrap(), bits: descs.develop.bits, black: descs.develop.black, white: descs.develop.white, as_shot_neutral: [1.0; 3], color_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] }, |i| i.meta.clone()), camera_key_seed: [0x5C; 32], seeds: [[0x11; 64], [0x33; 64], [0x44; 64]] };
    let t = Instant::now();
    vtime::start();
    let rss_sample_ms = arg_usize("rss_sample_ms", 5) as u64;
    let metadata = arg("meta").map(|path| vec![zkd_jpeg_core::MetadataSegment { marker: 1, payload: std::fs::read(path).expect("read metadata") }]).unwrap_or_default();
    let tweaks = ProveTweaks { metadata, reset_peak: true, rss_sample_ms, hop1_timings: true, ..Default::default() };
    let (b, _handoff, rep) = prove_chain_report(&prof, &descs, &sec, &[7u8; 64], threads, tweaks).expect("chain prover");
    let rows = vtime::take();
    let prove_s = t.elapsed().as_secs_f64();
    println!("prove_chain_s={prove_s:.3} prove_threads={threads}");
    let mib = |k: usize| k as f64 / 1024.0;
    for p in &rep.phases {
        println!(
            "prove_phase name={} s={:.3} rss_start_mib={:.1} peak_mib={:.1}",
            p.name,
            p.secs,
            mib(p.rss_start_kib),
            mib(p.peak_kib)
        );
    }
    for (name, secs) in &rep.hop1_subphases {
        println!("chain-subphase hop1-{name} {secs:.6}");
    }
    let mut line = format!("RESULT prove_s={prove_s:.4}");
    for hop in ["camera", "hop1", "hop2", "hop3"] {
        println!(
            "prove_hop name={hop} s={:.3} rss_start_mib={:.1} peak_mib={:.1}",
            rep.secs(hop),
            mib(rep.rss_start_kib(hop)),
            mib(rep.peak_kib(hop))
        );
        line.push_str(&format!(
            " p_{hop}_s={:.4} p_{hop}_peak_mib={:.1} p_{hop}_rss0_mib={:.1}",
            rep.secs(hop),
            mib(rep.peak_kib(hop)),
            mib(rep.rss_start_kib(hop))
        ));
    }
    for (k, v) in &rows {
        line.push_str(&format!(" p_{k}={v:.5}"));
    }
    println!("{line}");
    if arg_usize("prove_only", 0) == 1 {
        println!("vm_hwm_kib={}", vm_hwm_kib());
        return;
    }

    // Verifier configurations: no key, then one key per listed budget.
    let budgets: Vec<Option<usize>> = std::iter::once(None)
        .chain(arg("vkey_mb").into_iter().flat_map(|l| {
            l.split(',').map(|mb| Some(mb.parse::<usize>().expect("numeric vkey_mb"))).collect::<Vec<_>>()
        }))
        .collect();
    let mut report = None;
    for budget in budgets {
        let key = budget.map(|mb| {
            let t = Instant::now();
            let k = ChainVerifierKey::build(&prof, &b, mb << 20, vthreads).expect("verifier key");
            println!(
                "vkey_budget_mib={mb} vkey_build_s={:.3} vkey_mib={:.1} vkey_full_mib={:.1} matrices={}",
                t.elapsed().as_secs_f64(),
                k.bytes as f64 / 1048576.0,
                k.full_bytes() as f64 / 1048576.0,
                k.specs.len()
            );
            k
        });
        let mut times = Vec::new();
        let mut phases: Vec<(String, Vec<f64>)> = Vec::new();
        for i in 0..=reps {
            vtime::start();
            let t = Instant::now();
            let r = verify_chain_detailed_with_key(&prof, &b, vthreads, key.as_ref()).expect("bundle must verify");
            let total = t.elapsed().as_secs_f64();
            let rows = vtime::take();
            if i > 0 {
                times.push((total, r.upstream_s, r.hop3_s));
                for (k, v) in rows {
                    match phases.iter_mut().find(|(n, _)| *n == k) {
                        Some(p) => p.1.push(v),
                        None => phases.push((k, vec![v])),
                    }
                }
            }
            report = Some(r);
        }
        drop(key);
        times.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let med = times[times.len() / 2];
        let tag = budget.map_or(String::new(), |mb| format!("k{mb}_"));
        println!(
            "verify_threads={vthreads} {tag}verify_median_s={:.4} upstream_s={:.4} hop3_tail_s={:.4} reps={reps}",
            med.0, med.1, med.2
        );
        // Median of every verifier phase (seconds); keys are `component_phase`, prefixed by the
        // key budget for runs with a verifier key.
        let mut line = format!("RESULT {tag}verify_s={:.5} {tag}upstream_s={:.5} {tag}hop3_s={:.5}", med.0, med.1, med.2);
        for (k, mut v) in phases {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            line.push_str(&format!(" {tag}v_{k}={:.5}", v[v.len() / 2]));
        }
        println!("{line}");
    }

    let r = report.unwrap();
    let sz = chain_size(&prof, &b, &r.statements, r.tail.as_ref()).expect("sizes");
    println!(
        "size camera={} hop1={} hop1_commitments={} hop2={} u_2={} hop3_root={} hop3_folds_1_5={} tail_folds_6_7={} terminal={} total={} handoff_hop1={} handoff_hop2={} handoff={}",
        sz.camera, sz.hop1, sz.hop1_commitments, sz.hop2, sz.u_2, sz.hop3_root, sz.hop3_folds_1_5, sz.tail_folds_6_7, sz.terminal, sz.total, sz.handoff_hop1, sz.handoff_hop2, sz.handoff
    );
    if let Some(tail) = &r.tail {
        let d = tail.design;
        println!(
            "tail n5={} beta5={} n_merged={} beta_tot={} segments={} r6={} ranks6={:?} r7={} ranks7={:?} kappa_term={} kappa_mu={} b_tail={}",
            tail.shape.n5, tail.shape.beta5, tail.shape.n_merged, tail.shape.beta_tot, tail.shape.segments.segs.len(),
            d.r6, d.ranks6, d.r7, d.ranks7, d.kappa_term, d.kappa_mu, tail.b_tail()
        );
        for (i, p) in tail.shape.plans.iter().enumerate() {
            println!("limbs up{} lens={:?} k={:?} top_inf={:?} caps={:?} b_eff={:?}", i + 1, p.lens, p.limbs, p.top_inf, p.caps, p.b_eff);
        }
        let ranks: Vec<(usize, usize)> = r.statements.iter().map(|s| (s.params.kappa_term, s.params.kappa_mu)).collect();
        for inst in tail.msis_instances(&ranks).unwrap() {
            let e = estimate_msis_core_svp(inst.rank, D, msis_modulus_log2(), inst.l2_radius.log2(), None);
            println!(
                "msis hop=tail name={} rank={} width={} radius={:.4e} block={} pass={}",
                inst.name, inst.rank, inst.width, inst.l2_radius, e.map_or(0, |e| e.b), msis_instance_passes(&inst)
            );
        }
        for c in tail.nowrap_checks().unwrap() {
            println!(
                "nowrap level={} beta_in={} limit={} margin={:.4} ok={}",
                c.level,
                c.beta_in,
                c.limit,
                1.0 - c.beta_in as f64 / c.limit as f64,
                c.ok()
            );
        }
    }
    for (name, c) in prof.fold_nowrap_checks() {
        println!("nowrap hop={name} level={} beta_in={} limit={} ok={}", c.level, c.beta_in, c.limit, c.ok());
    }
    for (i, st) in r.statements.iter().enumerate() {
        let c = zkd_engine::star_tail::terminal_nowrap_check(st, 7);
        println!("nowrap up{}_terminal beta_tot={} limit={} ok={}", i + 1, c.beta_in, c.limit, c.ok());
    }
    println!("vm_hwm_kib={}", vm_hwm_kib());
}
