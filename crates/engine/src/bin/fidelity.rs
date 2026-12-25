mod fidelity_support;

use fidelity_support::{make_synthetic_frame, typical_daylight_descriptor};
use std::{
    error::Error,
    fs::File,
    io::{self, Write},
    path::Path,
};
use zkd_dng_core::{BayerFrame, CfaPhase, CropRect, DevDescriptor, TonePoint, TONE_POINT_MAX};
use zkd_jpeg_core::{
    encode_coeffs_f64, psnr_rgb, write_baseline_jpeg, McuOperator, QuantTables, DEFAULT_SCALE_SHIFT,
};

fn metrics(got: &[u8], reference: &[f64]) -> (f64, u8, usize) {
    let rounded: Vec<u8> = reference
        .iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect();
    let diffs: Vec<u8> = got
        .iter()
        .zip(&rounded)
        .map(|(&a, &b)| a.abs_diff(b))
        .collect();
    (
        psnr_rgb(got, &rounded),
        diffs.iter().copied().max().unwrap_or(0),
        diffs.iter().filter(|&&d| d != 0).count(),
    )
}

fn row(
    out: &mut impl Write,
    section: &str,
    scene: &str,
    width: usize,
    height: usize,
    param: u32,
    name: &str,
    value: impl std::fmt::Display,
) -> io::Result<()> {
    let scene = format!("\"{}\"", scene.replace('"', "\"\""));
    writeln!(
        out,
        "{section},{scene},{width},{height},{param},{name},{value}"
    )
}

fn run_scene(
    out: &mut impl Write,
    name: &str,
    frame: &BayerFrame<'_>,
    desc: &DevDescriptor,
) -> Result<(), Box<dyn Error>> {
    let (w, h) = desc
        .crop
        .map_or((frame.width, frame.height), |c| (c.width, c.height));
    let reference = zkd_dng_core::develop_f64(frame, desc)?;
    let mut developed = Vec::new();
    for d in [8, 10, 12, 16] {
        let mut current = desc.clone();
        current.kernel_shift = d;
        let img = zkd_dng_core::develop(frame, &current)?;
        let (psnr, max_err, differing) = metrics(&img, &reference);
        row(out, "dng", name, w, h, d.into(), "psnr_db", psnr)?;
        row(out, "dng", name, w, h, d.into(), "max_err", max_err)?;
        row(
            out,
            "dng",
            name,
            w,
            h,
            d.into(),
            "differing_channels",
            differing,
        )?;
        row(
            out,
            "dng",
            name,
            w,
            h,
            d.into(),
            "total_channels",
            img.len(),
        )?;
        if d == 10 {
            developed = img;
        }
    }
    let qt = QuantTables::from_quality(75)?;
    let baseline = encode_coeffs_f64(&developed, w, h, &qt)?;
    let float_dec = jpeg_ref::decode(&write_baseline_jpeg(&baseline, &qt)?)?;
    let float_psnr = psnr_rgb(&developed, &float_dec.data);
    for k in [8, 10, 12, 14, 16] {
        let coeffs = McuOperator::new(k)?.encode_coeffs(&developed, w, h, &qt)?;
        let decoded = jpeg_ref::decode(&write_baseline_jpeg(&coeffs, &qt)?)?;
        let psnr = psnr_rgb(&developed, &decoded.data);
        let differences: Vec<i32> = coeffs
            .blocks
            .iter()
            .flatten()
            .zip(baseline.blocks.iter().flatten())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .collect();
        row(out, "jpeg", name, w, h, k, "integer_psnr_db", psnr)?;
        row(out, "jpeg", name, w, h, k, "float_psnr_db", float_psnr)?;
        row(
            out,
            "jpeg",
            name,
            w,
            h,
            k,
            "delta_psnr_db",
            psnr - float_psnr,
        )?;
        row(
            out,
            "jpeg",
            name,
            w,
            h,
            k,
            "differing_coeffs",
            differences.iter().filter(|&&d| d != 0).count(),
        )?;
        row(
            out,
            "jpeg",
            name,
            w,
            h,
            k,
            "total_coeffs",
            differences.len(),
        )?;
        row(
            out,
            "jpeg",
            name,
            w,
            h,
            k,
            "max_coeff_diff",
            differences.iter().max().unwrap_or(&0),
        )?;
        if k == DEFAULT_SCALE_SHIFT {
            row(out, "jpeg", name, w, h, k, "production", 1)?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut paths = Vec::new();
    let mut small = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sizes" => match args.next().as_deref() {
                Some("small") => small = true,
                _ => return Err("--sizes expects small".into()),
            },
            "--zkdb" => paths.push(args.next().ok_or("--zkdb requires a path")?),
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    let (w, h) = if small { (64, 48) } else { (512, 384) };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "section,scene,width,height,param,value_name,value")?;
    for name in ["daylight", "tungsten", "12-bit"] {
        let (cfa, bits, seed) = if name == "12-bit" {
            (CfaPhase::Gbrg, 12, 0x1212_3434)
        } else {
            (CfaPhase::Rggb, 14, 0x2026_0512_0384)
        };
        let samples = make_synthetic_frame(w, h, cfa, bits, seed);
        let frame = BayerFrame {
            samples: &samples,
            width: w,
            height: h,
            cfa,
            bits,
        };
        let mut desc = typical_daylight_descriptor(cfa, 10);
        if name == "tungsten" {
            desc.wb_gains = [346, 256, 256, 730];
            desc.tone.exposure_ev_hundredths = -45;
            desc.tone.curve = vec![
                TonePoint { x: 0, y: 0 },
                TonePoint { x: 2000, y: 1500 },
                TonePoint { x: 5000, y: 5200 },
                TonePoint { x: 8000, y: 8700 },
                TonePoint {
                    x: TONE_POINT_MAX,
                    y: TONE_POINT_MAX,
                },
            ];
        } else if name == "12-bit" {
            desc.bits = 12;
            desc.black = [128, 128, 129, 127];
            desc.white = 4095;
            desc.tone.exposure_ev_hundredths = 100;
        }
        run_scene(&mut out, name, &frame, &desc)?;
    }
    for path in paths {
        let input = zkd_bayer::BayerFrame::read(File::open(&path)?)?;
        let (w, h) = (input.width as usize, input.height as usize);
        if w < 16 || h < 16 {
            return Err("corpus dimensions must be at least 16x16".into());
        }
        let cfa = match input.cfa {
            zkd_bayer::Cfa::Rggb => CfaPhase::Rggb,
            zkd_bayer::Cfa::Grbg => CfaPhase::Grbg,
            zkd_bayer::Cfa::Gbrg => CfaPhase::Gbrg,
            zkd_bayer::Cfa::Bggr => CfaPhase::Bggr,
        };
        let frame = BayerFrame {
            samples: &input.data,
            width: w,
            height: h,
            cfa,
            bits: input.bits,
        };
        let mut desc = typical_daylight_descriptor(cfa, 10);
        desc.bits = input.bits;
        desc.black = input.black;
        desc.white = input.white;
        if w % 16 != 0 || h % 16 != 0 {
            desc.crop = Some(CropRect {
                x: 0,
                y: 0,
                width: w / 16 * 16,
                height: h / 16 * 16,
            });
        }
        let stem = Path::new(&path)
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("corpus path has no file name")?;
        let name = format!("corpus:{stem}");
        run_scene(&mut out, &name, &frame, &desc)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fidelity_daylight_d10() {
        let (w, h) = (64, 48);
        let cfa = CfaPhase::Rggb;
        let samples = make_synthetic_frame(w, h, cfa, 14, 0x2026_0512_0384);
        let frame = BayerFrame {
            samples: &samples,
            width: w,
            height: h,
            cfa,
            bits: 14,
        };
        let desc = typical_daylight_descriptor(cfa, 10);
        let mut csv = Vec::new();
        run_scene(&mut csv, "daylight", &frame, &desc).unwrap();
        let csv = String::from_utf8(csv).unwrap();
        let psnr: f64 = csv
            .lines()
            .find(|line| line.starts_with("dng,\"daylight\",64,48,10,psnr_db,"))
            .unwrap()
            .rsplit(',')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let reference = zkd_dng_core::develop_f64(&frame, &desc).unwrap();
        let got = zkd_dng_core::develop(&frame, &desc).unwrap();
        let sse: f64 = got
            .iter()
            .zip(reference)
            .map(|(&g, r)| {
                let diff = f64::from(g) - r.round().clamp(0.0, 255.0);
                diff * diff
            })
            .sum();
        let expected = 10.0 * (255.0_f64 * 255.0 * got.len() as f64 / sse).log10();
        assert!((psnr - expected).abs() < 0.01);
        assert!((psnr - 58.99).abs() < 0.01);
        let samples = make_synthetic_frame(512, 384, cfa, 14, 0x2026_0512_0384);
        let frame = BayerFrame {
            samples: &samples,
            width: 512,
            height: 384,
            cfa,
            bits: 14,
        };
        let reference = zkd_dng_core::develop_f64(&frame, &desc).unwrap();
        let got = zkd_dng_core::develop(&frame, &desc).unwrap();
        assert!((metrics(&got, &reference).0 - 58.53).abs() < 0.01);
        assert!(psnr >= 50.0);
    }
}
