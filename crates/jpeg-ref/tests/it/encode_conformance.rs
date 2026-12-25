use std::fs;
use std::path::PathBuf;
use std::process::Command;

use jpeg_ref::RgbImage;
use jpeg_ref::encode::{encode_mcu_420, encode_mcu_422, encode_rgb_blocks};
use jpeg_ref::entropy;
use jpeg_ref::fdct::{fdct_and_quantize, fdct_islow, quantize_coeff};
use jpeg_ref::parse::{self, Sampling};

fn pixel10_path() -> PathBuf {
    let dir = std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("ZKD_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/real"));
    dir.join("pixel10-1.jpg")
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn temp_path(prefix: &str, ext: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("jpeg_ref_enc_{prefix}_{pid}_{id}.{ext}"))
}

/// Encode raw RGB (or L) bytes using Pillow with optimize=False and return the JPEG bytes.
fn encode_with_pillow(
    width: u32,
    height: u32,
    mode: &str,
    raw: &[u8],
    subsampling: Option<&str>,
    quality: Option<u8>,
    qtables: Option<&[[u16; 64]]>,
    force_no_simd: bool,
) -> Vec<u8> {
    let in_path = temp_path("in", "raw");
    let out_path = temp_path("out", "jpg");
    fs::write(&in_path, raw).expect("write raw input");

    let sub_arg = subsampling.unwrap_or("none");
    let q_arg = quality.map_or_else(|| "none".to_string(), |q| q.to_string());
    let qt_arg = match qtables {
        Some(tabs) => {
            let parts: Vec<String> = tabs
                .iter()
                .map(|t| {
                    let nums: Vec<String> = t.iter().map(|v| v.to_string()).collect();
                    format!("[{}]", nums.join(","))
                })
                .collect();
            format!("[{}]", parts.join(","))
        }
        None => "none".to_string(),
    };

    let script = r#"
import ast, sys
from PIL import Image

w, h = int(sys.argv[1]), int(sys.argv[2])
mode = sys.argv[3]
sub = sys.argv[4]
q = sys.argv[5]
qt = sys.argv[6]
in_path, out_path = sys.argv[7], sys.argv[8]

data = open(in_path, "rb").read()
im = Image.frombytes(mode, (w, h), data)
kwargs = {"format": "JPEG", "optimize": False, "progressive": False}
if qt != "none":
    kwargs["qtables"] = ast.literal_eval(qt)
else:
    kwargs["quality"] = int(q)
if sub != "none":
    sub_map = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}
    kwargs["subsampling"] = sub_map[sub]
im.save(out_path, **kwargs)
"#;

    let mut cmd = Command::new("python3");
    cmd.arg("-c")
        .arg(script)
        .arg(width.to_string())
        .arg(height.to_string())
        .arg(mode)
        .arg(sub_arg)
        .arg(q_arg)
        .arg(qt_arg)
        .arg(&in_path)
        .arg(&out_path);
    if force_no_simd {
        cmd.env("JSIMD_FORCENONE", "1");
    } else {
        cmd.env_remove("JSIMD_FORCENONE");
    }

    let status = cmd.status().expect("invoke python3/Pillow");
    let _ = fs::remove_file(&in_path);
    assert!(status.success(), "Pillow save failed");
    let bytes = fs::read(&out_path).expect("read JPEG output");
    let _ = fs::remove_file(&out_path);
    bytes
}

fn verify_rgb_against_pillow(label: &str, img: &RgbImage, sub_str: &str, sampling: Sampling, quality: u8) {
    let jpeg_simd = encode_with_pillow(
        img.width,
        img.height,
        "RGB",
        &img.data,
        Some(sub_str),
        Some(quality),
        None,
        false,
    );
    let parsed = parse::parse_jpeg(&jpeg_simd)
        .unwrap_or_else(|e| panic!("{label}: parse Pillow JPEG failed: {e}"));
    assert_eq!(parsed.sof.sampling, sampling);
    let decoded = entropy::decode_ecs(&jpeg_simd, &parsed)
        .unwrap_or_else(|e| panic!("{label}: decode_ecs failed: {e}"));

    let y_qid = parsed.sof.components[0].quant_table_id as usize;
    let c_qid = parsed.sof.components[1].quant_table_id as usize;
    let y_dqt = &parsed.dqt[y_qid].as_ref().unwrap().values_zigzag;
    let c_dqt = &parsed.dqt[c_qid].as_ref().unwrap().values_zigzag;

    let got_blocks = encode_rgb_blocks(img, sampling, y_dqt, c_dqt);
    assert_eq!(
        got_blocks.len(),
        decoded.blocks.len(),
        "{label}: block count mismatch"
    );

    let mut diff_count = 0usize;
    let mut first_diff = None;
    for (bi, (got, exp)) in got_blocks.iter().zip(decoded.blocks.iter()).enumerate() {
        if got != exp {
            for z in 0..64 {
                if got[z] != exp[z] {
                    diff_count += 1;
                    if first_diff.is_none() {
                        first_diff = Some((bi, z, got[z], exp[z]));
                    }
                }
            }
        }
    }
    assert_eq!(
        diff_count, 0,
        "{label}: {diff_count} coefficient mismatches vs Pillow (first: {first_diff:?})"
    );
}

fn make_random_rgb(w: u32, h: u32, seed: u64) -> RgbImage {
    let mut rng = SplitMix64::new(seed);
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for b in &mut data {
        *b = rng.next_u8();
    }
    RgbImage {
        width: w,
        height: h,
        data,
    }
}

fn make_natural_like_rgb(w: u32, h: u32) -> RgbImage {
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64;
            let fy = y as f64;
            let r = (128.0 + 90.0 * (fx * 0.07).sin() * (fy * 0.05).cos() + 30.0 * ((fx + fy) * 0.13).sin())
                .round()
                .clamp(0.0, 255.0) as u8;
            let g = (120.0 + 80.0 * (fx * 0.04 + 0.5).cos() + 45.0 * (fy * 0.08).sin())
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = (135.0 + 70.0 * ((fx - fy) * 0.06).cos() + 40.0 * (fy * 0.11).cos())
                .round()
                .clamp(0.0, 255.0) as u8;
            data.push(r);
            data.push(g);
            data.push(b);
        }
    }
    RgbImage {
        width: w,
        height: h,
        data,
    }
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow; run with --features slow-tests")]
fn encode_random_and_natural_bit_exact_vs_pillow() {
    let sizes = [
        (1, 1),
        (2, 3),
        (7, 9),
        (8, 8),
        (9, 9),
        (10, 12),
        (15, 17),
        (16, 16),
        (17, 19),
        (24, 24),
        (31, 33),
        (37, 53),
        (38, 54),
        (64, 48),
        (80, 64),
    ];
    let qualities = [50u8, 75, 95];
    let samplings = [("4:2:0", Sampling::Yuv420), ("4:2:2", Sampling::Yuv422)];

    for (idx, &(w, h)) in sizes.iter().enumerate() {
        let rand_img = make_random_rgb(w, h, 0xE4C0_0000 ^ (idx as u64));
        let nat_img = make_natural_like_rgb(w, h);
        for &(sub_str, samp) in &samplings {
            for &q in &qualities {
                verify_rgb_against_pillow(
                    &format!("rand_{w}x{h}_{sub_str}_q{q}"),
                    &rand_img,
                    sub_str,
                    samp,
                    q,
                );
                verify_rgb_against_pillow(
                    &format!("nat_{w}x{h}_{sub_str}_q{q}"),
                    &nat_img,
                    sub_str,
                    samp,
                    q,
                );
            }
        }
    }
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow; run with --features slow-tests")]
fn encode_all_q_1_to_255_and_ties_bit_exact_vs_pillow() {
    // Grayscale mode isolates level-shift + FDCT + quantization directly against libjpeg-turbo
    // (both default AVX2 SIMD reciprocal path and pure C exact-division path).
    let mut rng = SplitMix64::new(0x51A1_CAFE_1234);

    // 4 batches x 64 table entries cover every Q in 1..=255.
    // 16x16 blocks = 256 blocks per batch (128x128 image), including extreme 0/255 patterns,
    // constant blocks (hitting exact halfway ties for DC), and random blocks.
    let w = 128usize;
    let h = 128usize;
    let mut raw = vec![0u8; w * h];
    for by in 0..16 {
        for bx in 0..16 {
            let bidx = by * 16 + bx;
            for r in 0..8 {
                for c in 0..8 {
                    let v = if bidx < 128 {
                        // Constant blocks covering values 0..127 and 128..255 in pairs.
                        if bidx < 64 {
                            (bidx * 4) as u8
                        } else if bidx < 96 {
                            // High-contrast 0/255 patterns targeting large AC magnitudes.
                            let pat = bidx - 64;
                            let bit = (((r >> (pat & 3)) ^ (c >> ((pat >> 2) & 3))) & 1) != 0;
                            if bit ^ ((pat & 16) != 0) { 255 } else { 0 }
                        } else {
                            // Exact +/-4*Q tie hunting on DC: fill block with mostly 128 +/- k.
                            let delta = ((bidx - 96) as i32) - 16;
                            (128 + delta).clamp(0, 255) as u8
                        }
                    } else {
                        rng.next_u8()
                    };
                    raw[(by * 8 + r) * w + (bx * 8 + c)] = v;
                }
            }
        }
    }

    // Track exact halfway tie hits encountered across all batches.
    let mut pos_ties = 0usize;
    let mut neg_ties = 0usize;

    for batch in 0..4 {
        let mut qtab_nat = [1u16; 64];
        for i in 0..64 {
            qtab_nat[i] = ((batch * 64 + i + 1).min(255)) as u16;
        }
        // Pillow expects qtables in natural 8x8 order (or JPEG writes them in zig-zag).
        // Parse the actual DQT back from the encoded JPEG to avoid any ordering assumption.
        let jpeg_simd = encode_with_pillow(
            w as u32,
            h as u32,
            "L",
            &raw,
            None,
            None,
            Some(&[qtab_nat]),
            false,
        );
        let jpeg_c = encode_with_pillow(
            w as u32,
            h as u32,
            "L",
            &raw,
            None,
            None,
            Some(&[qtab_nat]),
            true,
        );
        assert_eq!(
            jpeg_simd, jpeg_c,
            "batch {batch}: libjpeg-turbo SIMD differed from JSIMD_FORCENONE=1"
        );

        let parsed = parse::parse_jpeg(&jpeg_simd).expect("parse grayscale JPEG");
        let decoded = entropy::decode_ecs(&jpeg_simd, &parsed).expect("decode grayscale ECS");
        let dqt_zz = &parsed.dqt[0].as_ref().unwrap().values_zigzag;

        for by in 0..16 {
            for bx in 0..16 {
                let mut blk = [0u8; 64];
                for r in 0..8 {
                    let src = (by * 8 + r) * w + bx * 8;
                    blk[r * 8..r * 8 + 8].copy_from_slice(&raw[src..src + 8]);
                }
                let dct = fdct_islow(&blk);
                let got = fdct_and_quantize(&blk, dqt_zz);
                let exp = decoded.blocks[by * 16 + bx];
                assert_eq!(
                    got, exp,
                    "batch {batch} block ({bx},{by}) mismatch vs Pillow"
                );
                for z in 0..64 {
                    let nat = jpeg_ref::idct::ZIGZAG_TO_NATURAL[z];
                    let d = dct[nat];
                    let q = dqt_zz[z] as i32;
                    let qval = 8 * q;
                    let half = 4 * q;
                    if d > 0 && (d - half) >= 0 && (d - half) % qval == 0 {
                        pos_ties += 1;
                    }
                    if d < 0 && (-d - half) >= 0 && (-d - half) % qval == 0 {
                        neg_ties += 1;
                    }
                }
            }
        }
    }

    assert!(
        pos_ties > 0 && neg_ties > 0,
        "expected both positive and negative exact halfway ties (got pos={pos_ties}, neg={neg_ties})"
    );

    // Exhaustive check of ties for DC across Q=1..=255:
    // A block of all 128 except `k` pixels set to 129 (or 127) has exact DC = +k (or -k).
    // Test exact ties d = +/-4*Q, d = +/-(4*Q - 1), d = +/-(4*Q + 1), d = +/-12*Q for Q=1..=255!
    // Max |DC| for 8-bit block is 8192 (all 0) / 8128 (all 255), covering 4*Q <= 1020 and 12*Q <= 3060!
    let make_block_with_dc = |target_dc: i32| -> [u8; 64] {
        // Construct an 8x8 block whose sum of (x - 128) equals target_dc.
        let mut blk = [128u8; 64];
        let mut rem = target_dc;
        for px in &mut blk {
            if rem > 0 {
                let step = rem.min(127);
                *px = (128 + step) as u8;
                rem -= step;
            } else if rem < 0 {
                let step = (-rem).min(128);
                *px = (128 - step) as u8;
                rem += step;
            }
        }
        assert_eq!(rem, 0);
        blk
    };

    for q in 1u16..=255 {
        let q_i = q as i32;
        let targets = [
            0,
            4 * q_i - 1,
            4 * q_i,
            4 * q_i + 1,
            -(4 * q_i - 1),
            -(4 * q_i),
            -(4 * q_i + 1),
            12 * q_i - 1,
            12 * q_i,
            12 * q_i + 1,
            -(12 * q_i - 1),
            -(12 * q_i),
            -(12 * q_i + 1),
            -8192,
            8128,
        ];
        // Pack 15 blocks into a 120x8 grayscale image.
        let mut img_bytes = vec![0u8; targets.len() * 8 * 8];
        for (bi, &t) in targets.iter().enumerate() {
            let blk = make_block_with_dc(t);
            assert_eq!(fdct_islow(&blk)[0], t);
            for r in 0..8 {
                for c in 0..8 {
                    img_bytes[r * (targets.len() * 8) + bi * 8 + c] = blk[r * 8 + c];
                }
            }
        }
        let qtab = [q; 64];
        let jpeg_simd = encode_with_pillow(
            (targets.len() * 8) as u32,
            8,
            "L",
            &img_bytes,
            None,
            None,
            Some(&[qtab]),
            false,
        );
        let parsed = parse::parse_jpeg(&jpeg_simd).expect("parse tie JPEG");
        let decoded = entropy::decode_ecs(&jpeg_simd, &parsed).expect("decode tie ECS");
        for (bi, &t) in targets.iter().enumerate() {
            let got = quantize_coeff(t, q);
            let exp = decoded.blocks[bi][0];
            assert_eq!(
                got, exp,
                "tie/boundary mismatch at Q={q}, dct_dc={t}: ref={got}, pillow={exp}"
            );
        }
    }
}

#[test]
fn encode_real_pixel10_512x512_bit_exact_vs_pillow() {
    let path = pixel10_path();
    if !path.is_file() {
        eprintln!("skipping real corpus encode test: {} not present", path.display());
        return;
    }

    let orig_bytes = fs::read(&path).expect("read pixel10-1.jpg");
    let full_rgb = jpeg_ref::decode(&orig_bytes).expect("decode pixel10-1.jpg");
    assert!(full_rgb.width >= 512 && full_rgb.height >= 512);

    // Crop a 512x512 region from the interior (offset 256, 256 for varied real texture).
    let crop_w = 512usize;
    let crop_h = 512usize;
    let x0 = (full_rgb.width as usize / 4).min(full_rgb.width as usize - crop_w);
    let y0 = (full_rgb.height as usize / 4).min(full_rgb.height as usize - crop_h);
    let mut crop_data = Vec::with_capacity(crop_w * crop_h * 3);
    for r in 0..crop_h {
        let src = ((y0 + r) * (full_rgb.width as usize) + x0) * 3;
        crop_data.extend_from_slice(&full_rgb.data[src..src + crop_w * 3]);
    }
    let crop = RgbImage {
        width: crop_w as u32,
        height: crop_h as u32,
        data: crop_data,
    };

    for &(sub_str, samp) in &[("4:2:0", Sampling::Yuv420), ("4:2:2", Sampling::Yuv422)] {
        for &q in &[50u8, 75, 95] {
            verify_rgb_against_pillow(
                &format!("pixel10_512x512_{sub_str}_q{q}"),
                &crop,
                sub_str,
                samp,
                q,
            );
        }
    }

    // Also verify single-MCU helpers match full-image encode_rgb_blocks on MCU (0, 0).
    let jpeg = encode_with_pillow(512, 512, "RGB", &crop.data, Some("4:2:0"), Some(75), None, false);
    let parsed = parse::parse_jpeg(&jpeg).expect("parse");
    let decoded = entropy::decode_ecs(&jpeg, &parsed).expect("decode");
    let y_dqt = &parsed.dqt[0].as_ref().unwrap().values_zigzag;
    let c_dqt = &parsed.dqt[1].as_ref().unwrap().values_zigzag;

    let mut mcu_rgb_420 = [[0u8; 3]; 256];
    for r in 0..16 {
        for c in 0..16 {
            let src = (r * 512 + c) * 3;
            mcu_rgb_420[r * 16 + c] = [crop.data[src], crop.data[src + 1], crop.data[src + 2]];
        }
    }
    let got_420 = encode_mcu_420(&mcu_rgb_420, y_dqt, c_dqt);
    assert_eq!(&got_420[..], &decoded.blocks[..6]);

    let jpeg422 = encode_with_pillow(512, 512, "RGB", &crop.data, Some("4:2:2"), Some(75), None, false);
    let parsed422 = parse::parse_jpeg(&jpeg422).expect("parse 422");
    let decoded422 = entropy::decode_ecs(&jpeg422, &parsed422).expect("decode 422");
    let mut mcu_rgb_422 = [[0u8; 3]; 128];
    for r in 0..8 {
        for c in 0..16 {
            let src = (r * 512 + c) * 3;
            mcu_rgb_422[r * 16 + c] = [crop.data[src], crop.data[src + 1], crop.data[src + 2]];
        }
    }
    let got_422 = encode_mcu_422(&mcu_rgb_422, y_dqt, c_dqt);
    assert_eq!(&got_422[..], &decoded422.blocks[..4]);
}
