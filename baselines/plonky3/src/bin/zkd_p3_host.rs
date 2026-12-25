//! Plonky3 zero-knowledge baseline host for Hop 1 (RAW Bayer development + uplink DCT).
//!
//! Usage:
//!   zkd-p3-host [--stmt <hop1|dng>]
//!               [--output-hash]
//!               [--quality 1..=100]
//!               [--scale-shift 16]
//!               [--w W --h H | --size <smoke|0.25mp|1mp|3mp|12mp|30mp|WxH> | --zkdb PATH]
//!               [--seed U64]
//!               [--crop x,y,w,h | --no-crop]
//!               [--redact x,y,w,h[,r,g,b]]
//!               [--redact-default]
//!               [--threads N]
//!               [--timings]
//!               [--isa LABEL] [--cores N] [--rep N] [--src-version STR]
//!               [--proof-out PATH]
//!               [--deterministic]

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL_ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use std::fs::File;
use std::time::Instant;

use p3_field::PrimeField32;
use zkd_bayer::BayerFrame as ZkdbFrame;
use zkd_dng_core::{BayerFrame, CropRect, RedactionBox, develop};
use zkd_jpeg_core::DEFAULT_SCALE_SHIFT;
use zkd_p3_baseline::{
    DEFAULT_UPLINK_QUALITY, DngPublicSpec, Hop1Options, Hop1Setup, MAX_AIR_HEIGHT, PLONKY3_COMMIT,
    StatementMode, Val, build_witness, cfa_to_phase, default_daylight_descriptor,
    deserialize_proof, digest_to_hex, headline_hop1_redactions, make_zk_config,
    make_zk_config_seeded, mcu_aligned_full_crop, prove_hop1, security_summary, serialize_proof,
    verify_hop1_committed, verify_hop1_with_dct, verify_hop1_with_rgb,
};

/// Read peak resident set size (`VmHWM`) in KiB from `/proc/self/status` on Linux.
fn peak_rss_kib() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(kb) = tok.parse::<u64>()
        {
            return kb;
        }
    }
    0
}

fn default_quarter_crop(w: usize, h: usize) -> Option<CropRect> {
    let cx = ((w / 4) / 16) * 16;
    let cy = ((h / 4) / 16) * 16;
    let cw = ((w / 2) / 16) * 16;
    let ch = ((h / 2) / 16) * 16;
    if cw > 0 && ch > 0 && cx + cw <= w && cy + ch <= h {
        Some(CropRect {
            x: cx,
            y: cy,
            width: cw,
            height: ch,
        })
    } else {
        None
    }
}

fn parse_size_preset(spec: &str) -> (usize, usize, Option<CropRect>) {
    match spec.to_ascii_lowercase().as_str() {
        "smoke" | "tiny" => (
            64,
            64,
            Some(CropRect {
                x: 16,
                y: 16,
                width: 32,
                height: 32,
            }),
        ),
        "0.25mp" | "0.25" => (
            576,
            432,
            Some(CropRect {
                x: 144,
                y: 112,
                width: 288,
                height: 208,
            }),
        ),
        "1mp" | "1" => (
            1152,
            864,
            Some(CropRect {
                x: 288,
                y: 208,
                width: 576,
                height: 432,
            }),
        ),
        "3mp" | "3" => (
            2000,
            1504,
            Some(CropRect {
                x: 496,
                y: 368,
                width: 1008,
                height: 752,
            }),
        ),
        "12mp" | "12" => (
            4000,
            3000,
            Some(CropRect {
                x: 992,
                y: 752,
                width: 2000,
                height: 1504,
            }),
        ),
        "30mp" | "30" => (
            6000,
            5000,
            Some(CropRect {
                x: 1488,
                y: 1248,
                width: 2992,
                height: 2496,
            }),
        ),
        other => {
            let (ws, hs) = other
                .split_once('x')
                .or_else(|| other.split_once('X'))
                .expect("size must be smoke|0.25mp|1mp|3mp|12mp|30mp or WxH");
            let w: usize = ws.parse().expect("invalid width");
            let h: usize = hs.parse().expect("invalid height");
            (w, h, default_quarter_crop(w, h))
        }
    }
}

fn parse_crop(spec: &str) -> CropRect {
    let parts: Vec<usize> = spec
        .split(',')
        .map(|v| v.parse().expect("invalid crop coordinate"))
        .collect();
    assert_eq!(parts.len(), 4, "--crop expects x,y,w,h");
    CropRect {
        x: parts[0],
        y: parts[1],
        width: parts[2],
        height: parts[3],
    }
}

fn parse_redaction(spec: &str) -> RedactionBox {
    let parts: Vec<usize> = spec
        .split(',')
        .map(|v| v.parse().expect("invalid redaction field"))
        .collect();
    match parts.len() {
        4 => RedactionBox {
            x: parts[0],
            y: parts[1],
            width: parts[2],
            height: parts[3],
            fill: [128, 128, 128],
        },
        7 => RedactionBox {
            x: parts[0],
            y: parts[1],
            width: parts[2],
            height: parts[3],
            fill: [
                u8::try_from(parts[4]).expect("r in 0..=255"),
                u8::try_from(parts[5]).expect("g in 0..=255"),
                u8::try_from(parts[6]).expect("b in 0..=255"),
            ],
        },
        _ => panic!("--redact expects x,y,w,h or x,y,w,h,r,g,b (got {spec})"),
    }
}

fn commitment_hex(cap: &[[Val; 8]]) -> String {
    let mut out = String::with_capacity(64);
    if let Some(first) = cap.first() {
        for v in first {
            for byte in v.as_canonical_u32().to_le_bytes() {
                out.push_str(&format!("{byte:02x}"));
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .map(|i| args.get(i + 1).expect("missing argument value").clone())
    };
    let has = |k: &str| args.iter().any(|a| a == k);

    let timings = has("--timings");
    if timings {
        zkd_p3_baseline::timing::PhaseTimerSubscriber::install(tracing::Level::DEBUG);
    }

    let mode = match get("--stmt").as_deref().unwrap_or("hop1") {
        "hop1" => StatementMode::Hop1,
        "dng" => StatementMode::Dng,
        other => panic!("--stmt must be hop1 or dng (got {other})"),
    };
    let output_hash = has("--output-hash");
    let quality: u8 = get("--quality")
        .map(|s| s.parse().expect("invalid --quality"))
        .unwrap_or(DEFAULT_UPLINK_QUALITY);
    let scale_shift: u32 = get("--scale-shift")
        .map(|s| s.parse().expect("invalid --scale-shift"))
        .unwrap_or(DEFAULT_SCALE_SHIFT);

    let seed: u64 = get("--seed")
        .map(|s| s.parse().expect("invalid --seed"))
        .unwrap_or(1);
    let threads_arg: usize = get("--threads")
        .map(|s| s.parse().expect("invalid --threads"))
        .or_else(|| {
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or(0);
    if threads_arg > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads_arg)
            .build_global()
            .expect("configure rayon thread pool");
    }
    let threads = rayon::current_num_threads();

    let no_crop = has("--no-crop");
    let redact_default = has("--redact-default");
    let explicit_crop = get("--crop").map(|s| parse_crop(&s));
    let mut redactions = Vec::new();
    for i in 0..args.len() {
        if args[i] == "--redact" {
            let spec = args.get(i + 1).expect("missing --redact value");
            redactions.push(parse_redaction(spec));
        }
    }

    let isa = get("--isa").unwrap_or_else(|| "native".to_string());
    let cores: usize = get("--cores")
        .map(|s| s.parse().expect("invalid --cores"))
        .unwrap_or(0);
    let rep: usize = get("--rep")
        .map(|s| s.parse().expect("invalid --rep"))
        .unwrap_or(1);
    let src_version = get("--src-version").unwrap_or_else(|| PLONKY3_COMMIT.to_string());
    let deterministic = has("--deterministic");

    // Load a `.zkdb` frame or synthesize a deterministic 14-bit Bayer frame.
    let (zkdb, preset_crop) = if let Some(path) = get("--zkdb") {
        let f = File::open(&path).expect("open --zkdb");
        let frame = ZkdbFrame::read(f).expect("read --zkdb");
        let c = default_quarter_crop(frame.width as usize, frame.height as usize);
        (frame, c)
    } else if let (Some(ws), Some(hs)) = (get("--w"), get("--h")) {
        let w: usize = ws.parse().expect("invalid --w");
        let h: usize = hs.parse().expect("invalid --h");
        let frame = ZkdbFrame::synthetic(w as u32, h as u32, seed).expect("synthetic Bayer frame");
        (frame, None)
    } else {
        let size_spec = get("--size").unwrap_or_else(|| "smoke".to_string());
        let (w, h, c) = parse_size_preset(&size_spec);
        let frame = ZkdbFrame::synthetic(w as u32, h as u32, seed).expect("synthetic Bayer frame");
        (frame, c)
    };

    let w = zkdb.width as usize;
    let h = zkdb.height as usize;
    let is_full_frame = no_crop || (explicit_crop.is_none() && preset_crop.is_none());
    let raw_crop = if no_crop {
        None
    } else {
        explicit_crop.or(preset_crop)
    };
    let crop = match (mode, raw_crop) {
        (StatementMode::Hop1, None) => mcu_aligned_full_crop(w, h),
        (_, c) => c,
    };
    if redact_default && is_full_frame && redactions.is_empty() {
        redactions = headline_hop1_redactions(w, h);
    }
    let cfa = cfa_to_phase(zkdb.cfa);
    let desc = default_daylight_descriptor(cfa, zkdb.bits, zkdb.black, zkdb.white, crop, redactions);

    // Native reference check via `zkd_dng_core::develop`.
    let ref_frame = BayerFrame {
        samples: &zkdb.data,
        width: w,
        height: h,
        cfa,
        bits: zkdb.bits,
    };
    let ref_rgb = develop(&ref_frame, &desc).expect("native develop");

    let dng_spec = DngPublicSpec::compile(w, h, desc).expect("compile DNG public spec");
    let options = Hop1Options {
        mode,
        output_hash,
        quality,
        scale_shift,
        max_develop_height: MAX_AIR_HEIGHT,
    };
    let config = if deterministic {
        make_zk_config_seeded(seed)
    } else {
        make_zk_config()
    };

    let t_setup = Instant::now();
    let setup = Hop1Setup::new(&config, &dng_spec, options).expect("Hop1Setup::new");
    let setup_s = t_setup.elapsed().as_secs_f64();
    if timings {
        eprintln!("[phase] setup (preprocessed commit): {:.2} ms", setup_s * 1_000.0);
    }

    let t_wit = Instant::now();
    let witness = build_witness(&dng_spec, setup.dct_spec.as_ref(), options, &zkdb.data);
    let witness_s = t_wit.elapsed().as_secs_f64();
    if timings {
        eprintln!("[phase] trace generation: {:.2} ms", witness_s * 1_000.0);
    }

    assert_eq!(
        witness.rgb_out, ref_rgb,
        "Plonky3 witness RGB output differs from zkd-dng-core::develop"
    );
    if let (Some(dct), Some(got_blocks), Some(got_rems)) = (
        setup.dct_spec.as_ref(),
        witness.dct_blocks.as_ref(),
        witness.dct_remainders.as_ref(),
    ) {
        let ref_enc = dct
            .operator
            .encode_coeffs_with_remainders(&ref_rgb, dct.width, dct.height, &dct.qtables)
            .expect("native encode_coeffs_with_remainders");
        assert_eq!(
            got_blocks, &ref_enc.coeffs.blocks,
            "Plonky3 DCT quantized blocks differ from zkd-jpeg-core"
        );
        assert_eq!(
            got_rems, &ref_enc.remainders,
            "Plonky3 DCT remainders differ from zkd-jpeg-core"
        );
    }

    let t_prove = Instant::now();
    let proof = prove_hop1(&config, &setup, &witness).expect("prove_hop1");
    let prove_s = t_prove.elapsed().as_secs_f64();

    let proof_raw = serialize_proof(&proof).expect("serialize proof");
    let proof_bytes = proof_raw.len() as u64;
    if let Some(path) = get("--proof-out") {
        std::fs::write(&path, &proof_raw).expect("write --proof-out");
    }
    let proof_rt = deserialize_proof(&proof_raw).expect("deserialize proof");

    let t_verify = Instant::now();
    if output_hash {
        match mode {
            StatementMode::Dng => {
                verify_hop1_with_rgb(&config, &setup, &witness.rgb_out, &proof_rt)
                    .expect("verify_hop1_with_rgb failed");
            }
            StatementMode::Hop1 => {
                let blocks = witness.dct_blocks.as_ref().expect("dct_blocks");
                verify_hop1_with_dct(&config, &setup, blocks, &proof_rt)
                    .expect("verify_hop1_with_dct failed");
            }
        }
    } else {
        verify_hop1_committed(&config, &setup, &proof_rt).expect("verify_hop1_committed failed");
    }
    let verify_s = t_verify.elapsed().as_secs_f64();

    let rss_kib = peak_rss_kib();
    let digest_hex = match witness.output_digest {
        Some(d) => digest_to_hex(&d),
        None => commitment_hex(proof_rt.commitments.main.as_ref()),
    };
    let crop_tag = if is_full_frame { "full" } else { "crop" };
    let hash_tag = if output_hash { "-hash" } else { "" };
    let statement_name = match mode {
        StatementMode::Dng => format!("dng-{crop_tag}{hash_tag}"),
        StatementMode::Hop1 => format!("hop1-q{quality}-{crop_tag}{hash_tag}"),
    };
    let size_mp = (w * h) as f64 / 1_000_000.0;
    let total_prove_s = witness_s + prove_s;
    let sec = security_summary();

    println!(
        "RESULT system=plonky3-zk stmt={} w={w} h={h} witness_s={witness_s:.6} prove_s={prove_s:.6} verify_s={verify_s:.6} proof_bytes={proof_bytes} setup_s={setup_s:.6} peak_rss_kib={rss_kib} threads={threads} fri_bits={} output_hash={output_hash}",
        mode.as_str(),
        sec.conjectured_fri_bits
    );
    println!(
        "CSV,plonky3,zk,hop1,{statement_name},{size_mp:.3},{w},{h},{isa},{cores},{threads},{rep},{setup_s:.6},{total_prove_s:.6},{verify_s:.6},{proof_bytes},{rss_kib},{digest_hex},{src_version}"
    );
}
