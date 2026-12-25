//! Emit the canonical baseline JPEG published by Hop 3 without generating ZK proofs.
//!
//! Runs the exact deterministic Hop 1 -> Hop 2 -> Hop 3 image/coefficient pipeline used by
//! `chain_bench` (or full-frame Hop 1 + DCT encoding when `--mode full` is selected) and writes
//! the resulting canonical ITU-T T.81 Annex K baseline JPEG to `--out`.

#[path = "common/zkdb.rs"]
mod zkdb;
mod fidelity_support;

use fidelity_support::{make_synthetic_frame, typical_daylight_descriptor};
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use zkd_dng_core::{
    develop, BayerFrame, CfaPhase, CropRect, DevDescriptor, RedactionBox, SiteKind, ToneParams,
    TonePoint, DEFAULT_KERNEL_SHIFT, OUTPUT_BITS, TONE_POINT_MAX,
};
use zkd_jpeg_core::{
    crop_mcu, requantize, write_baseline_jpeg_with_metadata, McuOperator, McuRect, QuantTables,
    DEFAULT_SCALE_SHIFT,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Chain,
    Full,
}

#[derive(Clone, Debug)]
enum Source {
    Zkdb(String),
    SynthBayer { w: usize, h: usize, seed: u64 },
    SynthScene { w: usize, h: usize, seed: u64 },
}

fn chain_dev_desc(w: usize, h: usize, redactions: Vec<RedactionBox>) -> DevDescriptor {
    let cfa = CfaPhase::Rggb;
    let mut wb_gains = [256u32; 4];
    for (pos, g) in wb_gains.iter_mut().enumerate() {
        *g = match cfa.site_at_pos(pos) {
            SiteKind::R => 525,
            SiteKind::Gr | SiteKind::Gb => 256,
            SiteKind::B => 397,
        };
    }
    let w16 = w / 16 * 16;
    let h16 = h / 16 * 16;
    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains,
        wb_shift: 8,
        color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
        matrix_shift: 10,
        kernel_shift: DEFAULT_KERNEL_SHIFT,
        crop: (w16 != w || h16 != h).then_some(CropRect {
            x: 0,
            y: 0,
            width: w16,
            height: h16,
        }),
        redactions,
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
        output_bits: OUTPUT_BITS,
    }
}

fn headline_hop1_redactions(w: usize, h: usize) -> Vec<RedactionBox> {
    match (w, h) {
        (4000, 3000) => vec![RedactionBox {
            x: 1360,
            y: 1024,
            width: 1264,
            height: 944,
            fill: [128; 3],
        }],
        (6000, 5000) => vec![RedactionBox {
            x: 2048,
            y: 1712,
            width: 1904,
            height: 1584,
            fill: [128; 3],
        }],
        _ => Vec::new(),
    }
}

fn headline_hop2_crop(w: usize, h: usize) -> McuRect {
    let (w1, h1) = (w / 16 * 16, h / 16 * 16);
    if w == 4000 && h == 3000 {
        McuRect::new(62, 47, 125, 94)
    } else if w == 6000 && h == 5000 {
        McuRect::new(93, 78, 188, 157)
    } else {
        McuRect::new(0, 0, (w1 / 16).max(2) - 1, (h1 / 16).max(2) - 1)
    }
}

fn emit_jpeg(
    source: &Source,
    mode: Mode,
    quality: u8,
) -> Result<(Vec<u8>, usize, usize, usize, usize), Box<dyn Error>> {
    let q75 = QuantTables::from_quality(75)?;
    let q_out = QuantTables::from_quality(quality)?;

    let (samples, mut desc, w, h) = match source {
        Source::Zkdb(path) => {
            let input = zkdb::Input::read(path)?;
            let _ = &input.meta;
            let w = input.frame.width as usize;
            let h = input.frame.height as usize;
            let redactions = match mode {
                Mode::Chain => headline_hop1_redactions(w, h),
                Mode::Full => Vec::new(),
            };
            let mut desc = chain_dev_desc(w, h, redactions);
            input
                .apply(&mut desc)
                .map_err(|e| format!("apply zkdb metadata: {e}"))?;
            (input.frame.data, desc, w, h)
        }
        Source::SynthBayer { w, h, seed } => {
            let frame = zkd_bayer::BayerFrame::synthetic(*w as u32, *h as u32, *seed)?;
            let redactions = match mode {
                Mode::Chain => headline_hop1_redactions(*w, *h),
                Mode::Full => Vec::new(),
            };
            let mut desc = chain_dev_desc(*w, *h, redactions);
            desc.black = frame.black;
            desc.white = frame.white;
            desc.wb_gains = [256; 4];
            desc.color_matrix = [[1024, 0, 0], [0, 1024, 0], [0, 0, 1024]];
            (frame.data, desc, *w, *h)
        }
        Source::SynthScene { w, h, seed } => {
            let samples = make_synthetic_frame(*w, *h, CfaPhase::Rggb, 14, *seed);
            let mut desc = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
            let (w16, h16) = (*w / 16 * 16, *h / 16 * 16);
            if w16 != *w || h16 != *h {
                desc.crop = Some(CropRect {
                    x: 0,
                    y: 0,
                    width: w16,
                    height: h16,
                });
            }
            if mode == Mode::Chain {
                desc.redactions = headline_hop1_redactions(*w, *h);
            }
            (samples, desc, *w, *h)
        }
    };

    if w < 32 || h < 32 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err("dimensions must be even and at least 32x32".into());
    }
    let (w1, h1) = (w / 16 * 16, h / 16 * 16);
    if desc.crop.is_none() && (w1 != w || h1 != h) {
        desc.crop = Some(CropRect {
            x: 0,
            y: 0,
            width: w1,
            height: h1,
        });
    }

    let frame = BayerFrame {
        samples: &samples,
        width: w,
        height: h,
        cfa: desc.cfa,
        bits: desc.bits,
    };
    let rgb = develop(&frame, &desc)?;
    let op = McuOperator::new(DEFAULT_SCALE_SHIFT)?;

    let (coeffs_out, out_w, out_h) = match mode {
        Mode::Chain => {
            let c1 = op.encode_coeffs(&rgb, w1, h1, &q75)?;
            let rect = headline_hop2_crop(w, h);
            let c2 = crop_mcu(&c1, rect)?;
            let c3 = requantize(&c2, &q75, &q_out)?.coeffs;
            let (ow, oh) = (c3.width, c3.height);
            (c3, ow, oh)
        }
        Mode::Full => {
            let c1 = op.encode_coeffs(&rgb, w1, h1, &q_out)?;
            let (ow, oh) = (c1.width, c1.height);
            (c1, ow, oh)
        }
    };

    let jpeg = write_baseline_jpeg_with_metadata(&coeffs_out, &q_out, &[])?;
    Ok((jpeg, w, h, out_w, out_h))
}

fn usage() -> ! {
    eprintln!(
        "Usage: eval_jpeg_emit (--zkdb <path> | --synth-bayer <W> <H> | --synth-scene <W> <H>) \
         --out <path.jpg> [--mode chain|full] [--quality <1..100>] [--seed <u64>]"
    );
    std::process::exit(2);
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut zkdb_path: Option<String> = None;
    let mut synth_bayer: Option<(usize, usize)> = None;
    let mut synth_scene: Option<(usize, usize)> = None;
    let mut seed: Option<u64> = None;
    let mut mode = Mode::Chain;
    let mut quality: u8 = 75;
    let mut out_path: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--zkdb" => zkdb_path = Some(args.next().ok_or("--zkdb requires a path")?),
            "--synth-bayer" => {
                let w: usize = args.next().ok_or("--synth-bayer requires W H")?.parse()?;
                let h: usize = args.next().ok_or("--synth-bayer requires W H")?.parse()?;
                synth_bayer = Some((w, h));
            }
            "--synth-scene" => {
                let w: usize = args.next().ok_or("--synth-scene requires W H")?.parse()?;
                let h: usize = args.next().ok_or("--synth-scene requires W H")?.parse()?;
                synth_scene = Some((w, h));
            }
            "--seed" => seed = Some(args.next().ok_or("--seed requires u64")?.parse()?),
            "--mode" => {
                mode = match args.next().as_deref() {
                    Some("chain") => Mode::Chain,
                    Some("full") => Mode::Full,
                    _ => return Err("--mode expects chain or full".into()),
                };
            }
            "--quality" => {
                quality = args
                    .next()
                    .ok_or("--quality requires an integer in 1..=100")?
                    .parse()?;
            }
            "--out" => {
                out_path = Some(PathBuf::from(args.next().ok_or("--out requires a path")?));
            }
            "-h" | "--help" => usage(),
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let source = match (zkdb_path, synth_bayer, synth_scene) {
        (Some(p), None, None) => Source::Zkdb(p),
        (None, Some((w, h)), None) => Source::SynthBayer {
            w,
            h,
            seed: seed.unwrap_or(1),
        },
        (None, None, Some((w, h))) => Source::SynthScene {
            w,
            h,
            seed: seed.unwrap_or(0x2026_0512_0384),
        },
        _ => return Err("specify exactly one of --zkdb, --synth-bayer, or --synth-scene".into()),
    };
    let out_path = out_path.ok_or("--out is required")?;

    let (jpeg, in_w, in_h, out_w, out_h) = emit_jpeg(&source, mode, quality)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&out_path, &jpeg)?;

    let mode_str = match mode {
        Mode::Chain => "chain",
        Mode::Full => "full",
    };
    println!("mode={mode_str}");
    println!("in_width={in_w}");
    println!("in_height={in_h}");
    println!("out_width={out_w}");
    println!("out_height={out_h}");
    println!("quality={quality}");
    println!("canonical_bytes={}", jpeg.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitted_chain_jpeg_decodes_as_canonical() {
        let src = Source::SynthScene {
            w: 64,
            h: 48,
            seed: 0x2026_0512_0384,
        };
        let (jpeg, in_w, in_h, out_w, out_h) = emit_jpeg(&src, Mode::Chain, 75).unwrap();
        assert_eq!((in_w, in_h), (64, 48));
        assert_eq!((out_w, out_h), (48, 32));
        let decoded = zkd_engine::hop3_proof::decode_canonical_baseline_jpeg(&jpeg).unwrap();
        assert_eq!((decoded.coeffs.width, decoded.coeffs.height), (out_w, out_h));
    }
}
