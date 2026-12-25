//! Jolt zero-knowledge baseline host for zkDarkroom Hop 1 (DNG development) and Hop 3 (JPEG DCT).
//!
//! Usage:
//!   zkd-jolt-host --hop <dng|dct>
//!                 [--zkdb PATH | --size <smoke|0.25mp|1mp|3mp|12mp|WxH>]
//!                 [--seed U64]
//!                 [--crop x,y,w,h | --no-crop]
//!                 [--quality 1..=100]
//!                 [--scale-shift 1..=24]
//!                 [--analyze]
//!                 [--proof-out PATH]
//!                 [--target-dir PATH]
//!                 [--isa LABEL] [--cores N] [--threads N] [--rep N] [--src-version STR]
//!
//! With `--features zk` (enabled by default), proofs use Jolt's BlindFold zero-knowledge layer
//! over Dory PCS, and the input image is passed as `UntrustedAdvice`.
//!
//! Prints structured `RESULT ...` lines and a single `CSV,...` line reporting prove time,
//! verify time, proof size, and peak RSS (`VmHWM` on Linux).

use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

use jolt_sdk::UntrustedAdvice;
use zkd_bayer::{BayerFrame as ZkdbFrame, Cfa};
use zkd_dng_core::{BayerFrame, CfaPhase, CropRect, develop};
use zkd_jolt_stmt::dct::{DctStatement, hash_coeffs};
use zkd_jolt_stmt::dng::{DngStatement, default_daylight_descriptor, pack_bayer_samples};
use zkd_jolt_stmt::sha256::Sha256;
use zkd_jolt_stmt::{bind_output_digest, hash_bytes};
use zkd_jpeg_core::{DEFAULT_SCALE_SHIFT, McuOperator, QuantTables};

const JOLT_COMMIT: &str = "fe1cc674aa40a6036ff7310ee2344644bb45093a";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hop {
    Dng,
    Dct,
}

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

/// Read peak resident set size (`VmHWM`) in KiB from `/proc/self/status` on Linux.
fn peak_rss_kib() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kb) = tok.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}

fn parse_size_preset(spec: &str, hop: Hop) -> (usize, usize, Option<CropRect>) {
    match spec.to_ascii_lowercase().as_str() {
        "smoke" | "tiny" => (
            64,
            48,
            Some(CropRect {
                x: 16,
                y: 12,
                width: 32,
                height: 24,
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
        "12mp" | "12" => match hop {
            Hop::Dng => (
                4000,
                3000,
                Some(CropRect {
                    x: 992,
                    y: 752,
                    width: 2000,
                    height: 1504,
                }),
            ),
            // 4:2:0 JPEG requires width and height to be multiples of 16.
            Hop::Dct => (4000, 3008, None),
        },
        other => {
            let (ws, hs) = other
                .split_once('x')
                .or_else(|| other.split_once('X'))
                .expect("size must be smoke|0.25mp|1mp|3mp|12mp or WxH");
            let w: usize = ws.parse().expect("invalid width");
            let h: usize = hs.parse().expect("invalid height");
            let cx = ((w / 4) / 16) * 16;
            let cy = ((h / 4) / 16) * 16;
            let cw = ((w / 2) / 16).max(1) * 16;
            let ch = ((h / 2) / 16).max(1) * 16;
            let crop = if cx + cw <= w && cy + ch <= h {
                Some(CropRect {
                    x: cx,
                    y: cy,
                    width: cw,
                    height: ch,
                })
            } else {
                None
            };
            (w, h, crop)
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

pub fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let has = |k: &str| args.iter().any(|a| a == k);

    let hop = match get("--hop").as_deref().unwrap_or("dng") {
        "dng" | "hop1" => Hop::Dng,
        "dct" | "hop3" => Hop::Dct,
        other => panic!("--hop must be dng or dct (got {other})"),
    };
    let seed: u64 = get("--seed")
        .map(|s| s.parse().expect("invalid --seed"))
        .unwrap_or(1);
    let quality: u8 = get("--quality")
        .map(|s| s.parse().expect("invalid --quality"))
        .unwrap_or(75);
    let scale_shift: u32 = get("--scale-shift")
        .map(|s| s.parse().expect("invalid --scale-shift"))
        .unwrap_or(DEFAULT_SCALE_SHIFT);
    let analyze_only = has("--analyze");
    let no_crop = has("--no-crop");
    let explicit_crop = get("--crop").map(|s| parse_crop(&s));

    let isa = get("--isa").unwrap_or_else(|| "native".to_string());
    let cores: usize = get("--cores")
        .map(|s| s.parse().expect("invalid --cores"))
        .unwrap_or(0);
    let threads: usize = get("--threads")
        .map(|s| s.parse().expect("invalid --threads"))
        .or_else(|| {
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or(0);
    let rep: usize = get("--rep")
        .map(|s| s.parse().expect("invalid --rep"))
        .unwrap_or(1);
    let src_version = get("--src-version").unwrap_or_else(|| JOLT_COMMIT.to_string());

    // Load a `.zkdb` frame or synthesize a deterministic 14-bit Bayer frame.
    let (zkdb, preset_crop) = if let Some(path) = get("--zkdb") {
        let f = File::open(&path).expect("open --zkdb");
        let frame = ZkdbFrame::read(f).expect("read --zkdb");
        let c = default_quarter_crop(frame.width as usize, frame.height as usize);
        (frame, c)
    } else {
        let size_spec = get("--size").unwrap_or_else(|| "0.25mp".to_string());
        let (w, h, c) = parse_size_preset(&size_spec, hop);
        let frame = ZkdbFrame::synthetic(w as u32, h as u32, seed).expect("synthetic Bayer frame");
        (frame, c)
    };

    let target_dir = get("--target-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("zkd-jolt-guest-targets"));
    let variant = if cfg!(feature = "zk") { "zk" } else { "plain" };

    match hop {
        Hop::Dng => {
            let crop = if no_crop {
                None
            } else {
                explicit_crop.or(preset_crop)
            };
            let w = zkdb.width as usize;
            let h = zkdb.height as usize;
            let cfa = cfa_to_phase(zkdb.cfa);
            let desc = default_daylight_descriptor(
                cfa,
                zkdb.bits,
                zkdb.black,
                zkdb.white,
                crop,
                Vec::new(),
            );

            // Native reference check via `zkd_dng_core::develop`.
            let ref_frame = BayerFrame {
                samples: &zkdb.data,
                width: w,
                height: h,
                cfa,
                bits: zkdb.bits,
            };
            let ref_rgb = develop(&ref_frame, &desc).expect("native develop");
            let witness = pack_bayer_samples(&zkdb.data);
            let in_digest = hash_bytes::<Sha256>(&witness);
            let stmt = DngStatement {
                input_digest: in_digest,
                width: w,
                height: h,
                desc,
            };
            let stmt_bytes = stmt.to_bytes();
            let out_digest = hash_bytes::<Sha256>(&ref_rgb);
            let want = bind_output_digest::<Sha256>(&stmt_bytes, &out_digest);

            let statement_name = if crop.is_some() { "dng-crop" } else { "dng-full" };
            let size_mp = (w * h) as f64 / 1_000_000.0;
            println!(
                "RESULT statement hop=dng statement={statement_name} width={w} height={h} input_bytes={} input_sha256={} expected_output={} zk={}",
                witness.len(),
                hex(&in_digest),
                hex(&want),
                cfg!(feature = "zk"),
            );

            if analyze_only {
                let t = Instant::now();
                let summary =
                    guest_dng::analyze_develop_bayer(stmt_bytes, UntrustedAdvice::new(witness));
                println!(
                    "RESULT execute hop=dng width={w} height={h} cycles={} trace_s={:.3}",
                    summary.trace_len(),
                    t.elapsed().as_secs_f64()
                );
                return;
            }

            let t = Instant::now();
            let mut program = guest_dng::compile_develop_bayer(&target_dir.to_string_lossy());
            let shared = guest_dng::preprocess_shared_develop_bayer(&mut program)
                .expect("preprocess_shared_develop_bayer");
            let prover_pp = guest_dng::preprocess_prover_develop_bayer(shared);
            let verifier_pp =
                guest_dng::verifier_preprocessing_from_prover_develop_bayer(&prover_pp);
            let prove = guest_dng::build_prover_develop_bayer(program, prover_pp);
            let verify = guest_dng::build_verifier_develop_bayer(verifier_pp);
            let setup_s = t.elapsed().as_secs_f64();
            println!("RESULT setup hop=dng setup_s={setup_s:.3}");

            let t = Instant::now();
            let (output, proof, io) = prove(stmt_bytes.clone(), UntrustedAdvice::new(witness));
            let prove_s = t.elapsed().as_secs_f64();
            assert_eq!(output, want, "guest-dng output differs from zkd-dng-core::develop");

            let proof_path = get("--proof-out")
                .unwrap_or_else(|| format!("/tmp/zkd-jolt-dng-{}.proof", std::process::id()));
            jolt_sdk::serialize_and_print_size("Proof", &proof_path, &proof)
                .expect("serialize proof");
            let proof_bytes = std::fs::metadata(&proof_path).unwrap().len();

            let t = Instant::now();
            verify(stmt_bytes, output, io.panic, proof).expect("proof verification failed");
            let verify_s = t.elapsed().as_secs_f64();
            let rss_kib = peak_rss_kib();
            let digest_hex = hex(&output);

            println!(
                "RESULT prove mode=jolt-{variant} hop=dng setup_s={setup_s:.3} prove_s={prove_s:.3} verify_s={verify_s:.3} proof_bytes={proof_bytes} peak_rss_kib={rss_kib}"
            );
            println!(
                "CSV,jolt,{variant},hop1,{statement_name},{size_mp:.3},{w},{h},{isa},{cores},{threads},{rep},{setup_s:.6},{prove_s:.6},{verify_s:.6},{proof_bytes},{rss_kib},{digest_hex},{src_version}"
            );
        }
        Hop::Dct => {
            // Trim input dimensions down to multiples of 16 if loaded from an arbitrary .zkdb.
            let w = (zkdb.width as usize / 16) * 16;
            let h = (zkdb.height as usize / 16) * 16;
            assert!(w >= 16 && h >= 16, "frame dimensions must be >= 16 for Hop 3");
            let crop_align = if w == zkdb.width as usize && h == zkdb.height as usize {
                None
            } else {
                Some(CropRect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                })
            };

            let cfa = cfa_to_phase(zkdb.cfa);
            let desc = default_daylight_descriptor(
                cfa,
                zkdb.bits,
                zkdb.black,
                zkdb.white,
                crop_align,
                Vec::new(),
            );
            let bayer_frame = BayerFrame {
                samples: &zkdb.data,
                width: zkdb.width as usize,
                height: zkdb.height as usize,
                cfa,
                bits: zkdb.bits,
            };
            let rgb = develop(&bayer_frame, &desc).expect("prepare RGB from Bayer");
            let qtables = QuantTables::from_quality(quality).expect("quant tables");

            // Native reference check via `zkd_jpeg_core::McuOperator::encode_coeffs`.
            let op = McuOperator::new(scale_shift).expect("McuOperator::new");
            let ref_coeffs = op
                .encode_coeffs(&rgb, w, h, &qtables)
                .expect("native encode_coeffs");
            let in_digest = hash_bytes::<Sha256>(&rgb);
            let stmt = DctStatement {
                input_digest: in_digest,
                width: w,
                height: h,
                scale_shift,
                qtables,
            };
            let stmt_bytes = stmt.to_bytes();
            let out_digest = hash_coeffs::<Sha256>(&ref_coeffs.blocks);
            let want = bind_output_digest::<Sha256>(&stmt_bytes, &out_digest);

            let statement_name = format!("dct-q{quality}-k{scale_shift}");
            let size_mp = (w * h) as f64 / 1_000_000.0;
            println!(
                "RESULT statement hop=dct statement={statement_name} width={w} height={h} input_bytes={} input_sha256={} expected_output={} zk={}",
                rgb.len(),
                hex(&in_digest),
                hex(&want),
                cfg!(feature = "zk"),
            );

            if analyze_only {
                let t = Instant::now();
                let summary =
                    guest_dct::analyze_encode_jpeg_dct(stmt_bytes, UntrustedAdvice::new(rgb));
                println!(
                    "RESULT execute hop=dct width={w} height={h} cycles={} trace_s={:.3}",
                    summary.trace_len(),
                    t.elapsed().as_secs_f64()
                );
                return;
            }

            let t = Instant::now();
            let mut program = guest_dct::compile_encode_jpeg_dct(&target_dir.to_string_lossy());
            let shared = guest_dct::preprocess_shared_encode_jpeg_dct(&mut program)
                .expect("preprocess_shared_encode_jpeg_dct");
            let prover_pp = guest_dct::preprocess_prover_encode_jpeg_dct(shared);
            let verifier_pp =
                guest_dct::verifier_preprocessing_from_prover_encode_jpeg_dct(&prover_pp);
            let prove = guest_dct::build_prover_encode_jpeg_dct(program, prover_pp);
            let verify = guest_dct::build_verifier_encode_jpeg_dct(verifier_pp);
            let setup_s = t.elapsed().as_secs_f64();
            println!("RESULT setup hop=dct setup_s={setup_s:.3}");

            let t = Instant::now();
            let (output, proof, io) = prove(stmt_bytes.clone(), UntrustedAdvice::new(rgb));
            let prove_s = t.elapsed().as_secs_f64();
            assert_eq!(output, want, "guest-dct output differs from zkd-jpeg-core::encode_coeffs");

            let proof_path = get("--proof-out")
                .unwrap_or_else(|| format!("/tmp/zkd-jolt-dct-{}.proof", std::process::id()));
            jolt_sdk::serialize_and_print_size("Proof", &proof_path, &proof)
                .expect("serialize proof");
            let proof_bytes = std::fs::metadata(&proof_path).unwrap().len();

            let t = Instant::now();
            verify(stmt_bytes, output, io.panic, proof).expect("proof verification failed");
            let verify_s = t.elapsed().as_secs_f64();
            let rss_kib = peak_rss_kib();
            let digest_hex = hex(&output);

            println!(
                "RESULT prove mode=jolt-{variant} hop=dct setup_s={setup_s:.3} prove_s={prove_s:.3} verify_s={verify_s:.3} proof_bytes={proof_bytes} peak_rss_kib={rss_kib}"
            );
            println!(
                "CSV,jolt,{variant},hop3,{statement_name},{size_mp:.3},{w},{h},{isa},{cores},{threads},{rep},{setup_s:.6},{prove_s:.6},{verify_s:.6},{proof_bytes},{rss_kib},{digest_hex},{src_version}"
            );
        }
    }
}
