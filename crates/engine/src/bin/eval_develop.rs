//! Deterministic RAW development helper for external-developer fidelity evaluation.
//!
//! Reads a `.zkdb` Bayer frame, constructs the repository's standard real-data development
//! descriptor (matching `chain_bench`), runs both the deterministic integer developer
//! (`zkd_dng_core::develop`) and the floating-point reference (`zkd_dng_core::develop_f64`),
//! and optionally writes:
//!   - `--int-rgb <path>`: raw interleaved 8-bit RGB (`W * H * 3` bytes) from integer development
//!   - `--f64-rgb <path>`: raw interleaved 8-bit RGB (`W * H * 3` bytes) from float64 reference
//!   - `--tone-lut16 <path>`: 65,536-byte LUT applying the compiled integer `Table`
//!     (exposure, cubic Hermite tone curve, sRGB OETF) to linear 16-bit channel samples
//!
//! Prints `key=value` metadata and integer-vs-float64 fidelity metrics to stdout.

#[path = "common/zkdb.rs"]
mod zkdb;

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use zkd_dng_core::{
    compile, develop_f64, develop_with_compiled, BayerFrame, CfaPhase, CropRect, DevDescriptor,
    SiteKind, Table, ToneParams, TonePoint, DEFAULT_KERNEL_SHIFT, OUTPUT_BITS, TONE_POINT_MAX,
};
use zkd_jpeg_core::psnr_rgb;

fn base_descriptor(w: usize, h: usize, kernel_shift: u8, crop16: bool) -> DevDescriptor {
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
    let crop = (crop16 && (w16 != w || h16 != h)).then_some(CropRect {
        x: 0,
        y: 0,
        width: w16,
        height: h16,
    });
    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains,
        wb_shift: 8,
        color_matrix: [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]],
        matrix_shift: 10,
        kernel_shift,
        crop,
        redactions: Vec::new(),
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

/// Build a 65,536-entry LUT mapping linear 16-bit sRGB `[0, 65535]` through the exact compiled
/// integer `Table` (exposure gain, cubic Hermite tone curve, and IEC 61966-2-1 sRGB OETF).
fn build_linear16_tone_lut(table: &Table, white_range: i64) -> Result<Vec<u8>, Box<dyn Error>> {
    let wr = u128::try_from(white_range)?;
    let mut lut = Vec::with_capacity(65_536);
    for p in 0u128..=65_535 {
        let x_lin = ((p * wr + 32_767) / 65_535) as i64;
        let clamped = x_lin.clamp(table.lo, table.hi);
        lut.push(table.lookup(clamped)?);
    }
    Ok(lut)
}

fn cfa_name(cfa: CfaPhase) -> &'static str {
    match cfa {
        CfaPhase::Rggb => "RGGB",
        CfaPhase::Grbg => "GRBG",
        CfaPhase::Gbrg => "GBRG",
        CfaPhase::Bggr => "BGGR",
    }
}

fn usage() -> ! {
    eprintln!(
        "Usage: eval_develop --zkdb <path> [--int-rgb <path>] [--f64-rgb <path>] \
         [--tone-lut16 <path>] [--kernel-shift <d>] [--no-crop16]"
    );
    std::process::exit(2);
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut zkdb_path: Option<String> = None;
    let mut int_rgb_path: Option<PathBuf> = None;
    let mut f64_rgb_path: Option<PathBuf> = None;
    let mut tone_lut_path: Option<PathBuf> = None;
    let mut kernel_shift: u8 = DEFAULT_KERNEL_SHIFT;
    let mut crop16 = true;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--zkdb" => zkdb_path = Some(args.next().ok_or("--zkdb requires a path")?),
            "--int-rgb" => {
                int_rgb_path = Some(PathBuf::from(args.next().ok_or("--int-rgb requires a path")?))
            }
            "--f64-rgb" => {
                f64_rgb_path = Some(PathBuf::from(args.next().ok_or("--f64-rgb requires a path")?))
            }
            "--tone-lut16" => {
                tone_lut_path = Some(PathBuf::from(
                    args.next().ok_or("--tone-lut16 requires a path")?,
                ))
            }
            "--kernel-shift" => {
                kernel_shift = args
                    .next()
                    .ok_or("--kernel-shift requires an integer")?
                    .parse()?;
            }
            "--no-crop16" => crop16 = false,
            "-h" | "--help" => usage(),
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let zkdb_path = zkdb_path.ok_or("--zkdb is required")?;
    let input = zkdb::Input::read(&zkdb_path)?;
    let _ = &input.meta;
    let in_w = input.frame.width as usize;
    let in_h = input.frame.height as usize;

    let mut desc = base_descriptor(in_w, in_h, kernel_shift, crop16);
    input.apply(&mut desc).map_err(|e| format!("apply zkdb metadata: {e}"))?;

    let frame = BayerFrame {
        samples: &input.frame.data,
        width: in_w,
        height: in_h,
        cfa: desc.cfa,
        bits: desc.bits,
    };

    let kernels = compile(&desc)?;
    let table = Table::build(&desc, &kernels)?;
    let int_rgb = develop_with_compiled(&frame, &kernels, &table)?;
    let ref_f64 = develop_f64(&frame, &desc)?;
    let f64_rgb: Vec<u8> = ref_f64
        .iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect();

    let (out_w, out_h) = desc.crop.map_or((in_w, in_h), |c| (c.width, c.height));
    let psnr = psnr_rgb(&int_rgb, &f64_rgb);
    let mut max_err = 0u8;
    let mut differing = 0usize;
    for (&a, &b) in int_rgb.iter().zip(&f64_rgb) {
        let d = a.abs_diff(b);
        if d != 0 {
            differing += 1;
            max_err = max_err.max(d);
        }
    }

    if let Some(path) = int_rgb_path {
        fs::write(path, &int_rgb)?;
    }
    if let Some(path) = f64_rgb_path {
        fs::write(path, &f64_rgb)?;
    }
    let white_range = desc.white_range()?;
    if let Some(path) = tone_lut_path {
        let lut = build_linear16_tone_lut(&table, white_range)?;
        fs::write(path, &lut)?;
    }

    let mat_flat: Vec<String> = desc
        .color_matrix
        .iter()
        .flatten()
        .map(|v| v.to_string())
        .collect();

    println!("in_width={in_w}");
    println!("in_height={in_h}");
    println!("width={out_w}");
    println!("height={out_h}");
    println!("cfa={}", cfa_name(desc.cfa));
    println!("bits={}", desc.bits);
    println!(
        "black={},{},{},{}",
        desc.black[0], desc.black[1], desc.black[2], desc.black[3]
    );
    println!("white={}", desc.white);
    println!("white_range={white_range}");
    println!(
        "wb_gains={},{},{},{}",
        desc.wb_gains[0], desc.wb_gains[1], desc.wb_gains[2], desc.wb_gains[3]
    );
    println!("wb_shift={}", desc.wb_shift);
    println!("color_matrix={}", mat_flat.join(","));
    println!("matrix_shift={}", desc.matrix_shift);
    println!("kernel_shift={}", desc.kernel_shift);
    println!(
        "exposure_ev_hundredths={}",
        desc.tone.exposure_ev_hundredths
    );
    println!("table_lo={}", table.lo);
    println!("table_hi={}", table.hi);
    println!("ours_vs_f64_psnr_db={psnr:.6}");
    println!("ours_vs_f64_max_err={max_err}");
    println!("ours_vs_f64_differing_channels={differing}");
    println!("total_channels={}", int_rgb.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear16_lut_is_monotone_and_bounded() {
        let desc = base_descriptor(64, 48, DEFAULT_KERNEL_SHIFT, true);
        let kernels = compile(&desc).unwrap();
        let table = Table::build(&desc, &kernels).unwrap();
        let lut = build_linear16_tone_lut(&table, desc.white_range().unwrap()).unwrap();
        assert_eq!(lut.len(), 65_536);
        assert_eq!(lut[0], 0);
        assert_eq!(lut[65_535], 255);
        for w in lut.windows(2) {
            assert!(w[0] <= w[1], "tone LUT must be non-decreasing");
        }
    }
}
