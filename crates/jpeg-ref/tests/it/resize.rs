//! The reference downscale (`jpeg_ref::resize`): the dequantization range of the real corpus,
//! the per-block fancy upsampling against the whole-plane one, and the composed pipeline
//! against a pipeline built from Pillow (libjpeg-turbo) and numpy.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use jpeg_ref::encode::encode_rgb_blocks_tables;
use jpeg_ref::entropy::decode_ecs;
use jpeg_ref::parse::{Sampling, parse_jpeg};
use jpeg_ref::resize::{
    IDCT_IN_MAX, IDCT_IN_MIN, check_dequant_range, component_tables, dequantize_natural, downscale_box, resize_blocks,
    resize_box, resize_jpeg, upsample_h2v2_tile, upsample_h2v2_tile_clamped,
};
use jpeg_ref::upsample::upsample_h2v2_fancy;
use jpeg_ref::{JpegError, UpsampleMode, decode, reconstruct_rgb};

fn corpus_dir() -> PathBuf {
    std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("JPEG_CORPUS"))
        .or_else(|_| std::env::var("ZKD_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/real"))
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("jpeg_ref_resize_{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn python(script: &str, args: &[String]) -> String {
    let out = Command::new("python3").args(["-I", "-c", script]).args(args).output().expect("run python3");
    assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// The dequantized coefficients of every real corpus file lie in the 12-bit IDCT input range.
/// Prints the measured range per file (the 4:2:0 ones are the resize's targets; the others
/// are reported too).
#[test]
fn corpus_dequant_range() {
    let dir = corpus_dir();
    let Ok(rd) = fs::read_dir(&dir) else {
        eprintln!("corpus directory {} absent: skipped", dir.display());
        return;
    };
    let mut files: Vec<_> = rd.map(|e| e.unwrap().path()).collect();
    files.sort();
    assert!(!files.is_empty());
    for path in files {
        let bytes = fs::read(&path).unwrap();
        let parsed = match parse_jpeg(&bytes) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{}: not parsed ({e})", path.display());
                continue;
            }
        };
        let decoded = decode_ecs(&bytes, &parsed).expect("decode");
        let tables = component_tables(&parsed).unwrap();
        let per_mcu: Vec<usize> = parsed
            .sos
            .components
            .iter()
            .flat_map(|sc| {
                let c = &parsed.sof.components[sc.sof_index];
                std::iter::repeat_n(sc.sof_index, c.h_sampling as usize * c.v_sampling as usize)
            })
            .collect();
        let (mut lo, mut hi, mut qmax) = (0i32, 0i32, 0u16);
        let (mut ac_max, mut dc_lo, mut dc_hi) = (0i32, 0i32, 0i32);
        for (i, b) in decoded.blocks.iter().enumerate() {
            let q = &tables[per_mcu[i % per_mcu.len()]];
            let d = dequantize_natural(b, q);
            lo = lo.min(*d.iter().min().unwrap());
            hi = hi.max(*d.iter().max().unwrap());
            qmax = qmax.max(*q.iter().max().unwrap());
            ac_max = ac_max.max(b[1..].iter().map(|&c| (c as i32).abs()).max().unwrap());
            dc_lo = dc_lo.min(b[0] as i32);
            dc_hi = dc_hi.max(b[0] as i32);
        }
        eprintln!(
            "{}: {}x{} {:?}, {} blocks, dequantized [{lo}, {hi}], max Q {qmax}, quantized DC [{dc_lo}, {dc_hi}], max |AC| {ac_max}",
            path.file_name().unwrap().to_string_lossy(),
            parsed.sof.width,
            parsed.sof.height,
            parsed.sof.sampling,
            decoded.blocks.len()
        );
        assert!(lo >= IDCT_IN_MIN && hi <= IDCT_IN_MAX, "{} leaves the 12-bit IDCT input range", path.display());
        check_dequant_range(&parsed, &decoded.blocks).expect("range check");
    }
}

/// `upsample_h2v2_tile` with a clamped 10x10 neighbourhood equals the whole-plane fancy
/// upsampling on every block, borders and corners included.
#[test]
fn tile_upsampling_matches_plane() {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for (cw, ch) in [(16usize, 16usize), (24, 16), (32, 40)] {
        let plane: Vec<u8> = (0..cw * ch).map(|_| next() as u8).collect();
        let up = upsample_h2v2_fancy(&plane, cw, 2 * cw, 2 * ch);
        for my in 0..ch / 8 {
            for mx in 0..cw / 8 {
                let tile: [[u8; 10]; 10] = std::array::from_fn(|ty| {
                    std::array::from_fn(|tx| {
                        let y = (8 * my + ty) as isize - 1;
                        let x = (8 * mx + tx) as isize - 1;
                        let y = y.clamp(0, ch as isize - 1) as usize;
                        let x = x.clamp(0, cw as isize - 1) as usize;
                        plane[y * cw + x]
                    })
                });
                let got = upsample_h2v2_tile(&tile);
                for r in 0..16 {
                    for c in 0..16 {
                        assert_eq!(got[r * 16 + c], up[(16 * my + r) * 2 * cw + 16 * mx + c], "({mx},{my}) at ({c},{r})");
                    }
                }
            }
        }
    }

    // Partial source MCU grids (including 40x24 -> cw=20,ch=12, 24x40 -> 12x20, 56x72 -> 28x36,
    // 80x60 -> 40x30, odd chroma sizes, and cw <= 2 fallback): fill a padded MCU plane with
    // random bytes (so padding samples outside cw x ch hold arbitrary values), supply raw block
    // bytes + raw edge-word neighbours (and arbitrary values in unused right/bottom halos), and
    // verify `upsample_h2v2_tile_clamped` matches `upsample_h2v2_fancy` on every true pixel.
    for (cw, ch) in [(20usize, 12usize), (12, 20), (28, 36), (40, 30), (21, 13), (3, 1), (2, 5), (1, 1)] {
        let (mcols, mrows) = (cw.div_ceil(8), ch.div_ceil(8));
        let (stride, ph) = (8 * mcols, 8 * mrows);
        let plane: Vec<u8> = (0..stride * ph).map(|_| next() as u8).collect();
        let up = upsample_h2v2_fancy(&plane, stride, 2 * cw, 2 * ch);
        let replicate = cw <= 2;
        for my in 0..mrows {
            for mx in 0..mcols {
                let cw_mcu = (cw - 8 * mx).min(8);
                let ch_mcu = (ch - 8 * my).min(8);
                let raw_at = |x: isize, y: isize| -> u8 {
                    let x = x.clamp(0, stride as isize - 1) as usize;
                    let y = y.clamp(0, ph as isize - 1) as usize;
                    plane[y * stride + x]
                };
                let mut tile: [[u8; 10]; 10] = std::array::from_fn(|ty| {
                    std::array::from_fn(|tx| raw_at(8 * mx as isize + tx as isize - 1, 8 * my as isize + ty as isize - 1))
                });
                // Scramble unused right/bottom halos when partial, confirming they never matter.
                if cw_mcu < 8 {
                    for ty in 0..10 {
                        tile[ty][9] = next() as u8;
                    }
                }
                if ch_mcu < 8 {
                    for tx in 0..10 {
                        tile[9][tx] = next() as u8;
                    }
                }
                let got = upsample_h2v2_tile_clamped(&tile, cw_mcu, ch_mcu, replicate);
                for r in 0..(2 * ch_mcu) {
                    for c in 0..(2 * cw_mcu) {
                        assert_eq!(
                            got[r * 16 + c],
                            up[(16 * my + r) * 2 * cw + 16 * mx + c],
                            "cw={cw} ch={ch} MCU ({mx},{my}) at ({c},{r})"
                        );
                    }
                }
            }
        }
    }
}

/// A Pillow 4:2:0 JPEG of `w x h` at `quality` (the synthetic family of the proof tests).
fn pillow_jpeg(w: u32, h: u32, quality: u32) -> Vec<u8> {
    let out = tmp(&format!("src_{w}x{h}_q{quality}.jpg"));
    let script = r#"
import sys, random
from PIL import Image
w, h, q, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
random.seed(11)
img = Image.new('RGB', (w, h))
px = img.load()
for y in range(h):
    for x in range(w):
        if (x // 24 + y // 24) % 3 == 0:
            px[x, y] = (90, 140, 200)
            continue
        base = ((x * 7 + y * 3) % 256, (x * x + y) % 256, (y * 5 + x) % 256)
        n = random.randint(-60, 60) if random.random() < 0.25 else 0
        if x % 13 == 0:
            n += 70
        px[x, y] = tuple(max(0, min(255, c + n)) for c in base)
img.save(out, 'JPEG', quality=q, subsampling=2, optimize=False)
"#;
    // Tests run concurrently and several generate the same file: write a private copy and
    // rename it into place, so a reader never sees a partly written file (the content is
    // deterministic, so every writer publishes the same bytes).
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let part = out.with_extension(format!("{n}.part.jpg"));
    python(script, &[w.to_string(), h.to_string(), quality.to_string(), part.to_string_lossy().into_owned()]);
    fs::rename(&part, &out).unwrap();
    fs::read(&out).unwrap()
}

/// The Pillow/numpy pipeline: Pillow (libjpeg-turbo) decodes `src` to RGB, numpy box-filters
/// by 2 with `(a + b + c + d + 2) >> 2`, Pillow encodes the result at 4:2:0 with the source's
/// quantization tables (`qtables=src.quantization`, `optimize=False`). Writes the decoded RGB,
/// the filtered RGB and the re-encoded JPEG next to `src`.
fn pillow_pipeline(src: &Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // Per-call names: concurrent tests run this on the same source.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (dec, boxed, enc) =
        (src.with_extension(format!("{n}.dec.rgb")), src.with_extension(format!("{n}.box.rgb")), src.with_extension(format!("{n}.out.jpg")));
    let script = r#"
import sys
import numpy as np
from PIL import Image
src, dec, boxed, enc = sys.argv[1:5]
im = Image.open(src)
assert im.mode == 'RGB' and im.layers == 3
a = np.asarray(im.convert('RGB'), dtype=np.uint16)
open(dec, 'wb').write(a.astype(np.uint8).tobytes())
s = a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]
b = ((s + 2) >> 2).astype(np.uint8)
open(boxed, 'wb').write(b.tobytes())
Image.fromarray(b, 'RGB').save(enc, 'JPEG', qtables=im.quantization, subsampling=2, optimize=False)
"#;
    python(script, &[src, &dec, &boxed, &enc].map(|p| p.to_string_lossy().into_owned()));
    (fs::read(dec).unwrap(), fs::read(boxed).unwrap(), fs::read(enc).unwrap())
}

/// The DQT segments of a file, in order.
fn dqt_segments(bytes: &[u8]) -> Vec<Vec<u8>> {
    let parsed = parse_jpeg(bytes).unwrap();
    parsed.segments.iter().filter(|s| s.marker == 0xDB).map(|s| bytes[s.offset..s.offset + 2 + s.length].to_vec()).collect()
}

/// `resize_box(src, 2)` equals the Pillow/numpy pipeline stage by stage:
/// - the decoded source RGB equals Pillow's decode;
/// - the box-filtered RGB equals numpy's;
/// - Pillow's re-encoded file carries the source's DQT bytes, and its quantized coefficients
///   (read with `jpeg_ref`'s entropy decoder) equal the reference's output blocks.
#[test]
fn resize_matches_pillow_pipeline() {
    for (w, h, q) in [
        (64u32, 64u32, 75u32),
        (128, 96, 75),
        (256, 256, 75),
        (96, 64, 50),
        (64, 128, 95),
        (160, 96, 90),
        (48, 48, 75),
        (32, 48, 75),
        (48, 32, 75),
        (80, 112, 75),
        (40, 24, 75),
        (24, 40, 75),
        (56, 72, 75),
        (80, 60, 75),
        (80, 60, 90),
        (42, 26, 75),
        (18, 30, 85),
        (4, 4, 75),
        (2, 6, 75),
    ] {
        let bytes = pillow_jpeg(w, h, q);
        let src = tmp(&format!("src_{w}x{h}_q{q}.jpg"));
        let (dec, boxed, enc) = pillow_pipeline(&src);
        let r = resize_box(&bytes, 2).expect("reference resize");
        assert_eq!(r.source_rgb.data, dec, "{w}x{h} q{q}: decoded RGB differs from Pillow");
        assert_eq!(r.rgb.data, boxed, "{w}x{h} q{q}: box filter differs from numpy");
        assert_eq!((r.rgb.width, r.rgb.height), (w / 2, h / 2));
        assert_eq!(dqt_segments(&enc), dqt_segments(&bytes), "{w}x{h} q{q}: Pillow did not keep the tables");
        let parsed = parse_jpeg(&enc).unwrap();
        assert_eq!((parsed.sof.width as u32, parsed.sof.height as u32), (w / 2, h / 2));
        let pillow_blocks = decode_ecs(&enc, &parsed).unwrap().blocks;
        assert_eq!(pillow_blocks.len(), r.blocks.len());
        let diff = pillow_blocks.iter().zip(&r.blocks).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{w}x{h} q{q}: {diff} output blocks differ from Pillow's encode");
        eprintln!("{w}x{h} q{q}: {} output blocks bit-exact (decode, box, encode)", r.blocks.len());
        // The filter alone, against the same numpy rule.
        assert_eq!(downscale_box(&r.source_rgb, 2).data, boxed);
    }
}

/// Partial source and/or output MCU sizes (`48x48`, `32x48`, `48x32`, `80x112`, `40x24`,
/// `24x40`, `56x72`, `80x60`, `42x26`, `18x30`, `4x4`): `resize_jpeg` writes a baseline JPEG
/// whose frame header carries the true `(w / 2) x (h / 2)` dimensions and whose blocks match
/// both direct stage-by-stage computation and Pillow / libjpeg-turbo; decoding the produced file
/// with `jpeg_ref::decode` matches direct reconstruction of those blocks and Pillow's decode.
#[test]
fn resize_partial_mcu_files_roundtrip() {
    for (w, h) in [
        (48u32, 48u32),
        (32, 48),
        (48, 32),
        (80, 112),
        (40, 24),
        (24, 40),
        (56, 72),
        (80, 60),
        (42, 26),
        (18, 30),
        (4, 4),
    ] {
        let bytes = pillow_jpeg(w, h, 75);
        let src_path = tmp(&format!("src_{w}x{h}_q75.jpg"));
        let (_, _, pillow_enc) = pillow_pipeline(&src_path);

        let src_parsed = parse_jpeg(&bytes).expect("parse source");
        let t = component_tables(&src_parsed).expect("source DQT");
        let direct_src_rgb = decode(&bytes).expect("decode source");
        let direct_box_rgb = downscale_box(&direct_src_rgb, 2);
        let direct_blocks = encode_rgb_blocks_tables(&direct_box_rgb, Sampling::Yuv420, &t[0], &t[1], &t[2]);

        let out_file = resize_jpeg(&bytes, 2).expect("resize_jpeg");
        let out_parsed = parse_jpeg(&out_file).expect("parse resized JPEG");
        assert_eq!((out_parsed.sof.width as u32, out_parsed.sof.height as u32), (w / 2, h / 2));
        assert_eq!(out_parsed.sof.mcu_cols, (w as usize / 2).div_ceil(16));
        assert_eq!(out_parsed.sof.mcu_rows, (h as usize / 2).div_ceil(16));

        let out_decoded_ecs = decode_ecs(&out_file, &out_parsed).expect("decode resized ECS");
        assert_eq!(out_decoded_ecs.blocks, direct_blocks, "{w}x{h}: file blocks differ from direct computation");

        let decoded_rgb = decode(&out_file).expect("reference decode of produced file");
        assert_eq!((decoded_rgb.width, decoded_rgb.height), (w / 2, h / 2));
        let direct_reconstructed =
            reconstruct_rgb(&out_parsed, &direct_blocks, UpsampleMode::Fancy).expect("direct reconstruct_rgb");
        assert_eq!(decoded_rgb, direct_reconstructed, "{w}x{h}: decoded file differs from direct reconstruction");

        let pillow_parsed = parse_jpeg(&pillow_enc).expect("parse Pillow output");
        let pillow_blocks = decode_ecs(&pillow_enc, &pillow_parsed).expect("decode Pillow ECS").blocks;
        assert_eq!(out_decoded_ecs.blocks, pillow_blocks, "{w}x{h}: blocks differ from Pillow");
        assert_eq!(decoded_rgb, decode(&pillow_enc).expect("decode Pillow output"));
        eprintln!(
            "{w}x{h} -> {}x{}: {} B file, {} MCUs ({}x{}), {} blocks bit-exact",
            w / 2,
            h / 2,
            out_file.len(),
            out_parsed.sof.mcu_count,
            out_parsed.sof.mcu_cols,
            out_parsed.sof.mcu_rows,
            out_decoded_ecs.blocks.len()
        );
    }
}

/// Padding blocks in partial source MCUs do not affect `resize_blocks`: altering dummy luma
/// blocks beyond `(w, h)` within the 12-bit dequantization range leaves `source_rgb`, `rgb`, and
/// `blocks` bit-identical.
#[test]
fn resize_ignores_source_padding_blocks() {
    for (w, h) in [(40u32, 24u32), (24, 40), (56, 72)] {
        let bytes = pillow_jpeg(w, h, 75);
        let parsed = parse_jpeg(&bytes).unwrap();
        let mut blocks = decode_ecs(&bytes, &parsed).unwrap().blocks;
        let baseline = resize_blocks(&parsed, &blocks, 2).unwrap();
        let (mcols, mrows) = (parsed.sof.mcu_cols, parsed.sof.mcu_rows);
        // Rightmost MCU column has w_src = 8 (Y01, Y11 are padding); bottommost MCU row has
        // h_src = 8 (Y10, Y11 are padding). Perturb every such padding block within range.
        for my in 0..mrows {
            for mx in 0..mcols {
                let m = my * mcols + mx;
                if mx + 1 == mcols {
                    blocks[6 * m + 1][1] ^= 7;
                    blocks[6 * m + 3][2] ^= 5;
                }
                if my + 1 == mrows {
                    blocks[6 * m + 2][1] ^= 6;
                    blocks[6 * m + 3][0] = 0;
                }
            }
        }
        let perturbed = resize_blocks(&parsed, &blocks, 2).unwrap();
        assert_eq!(perturbed, baseline, "{w}x{h}: source padding block altered the resize output");
    }
}

/// The rule and range checks: a 4:2:2 source, odd dimensions, unsupported factor, and a file
/// whose quantization table was edited so that a dequantized DC value leaves 12 bits.
#[test]
fn resize_rejects() {
    let ok = pillow_jpeg(64, 64, 75);
    assert!(resize_box(&pillow_jpeg(40, 64, 75), 2).is_ok());
    assert!(resize_box(&pillow_jpeg(64, 50, 75), 2).is_ok());
    assert!(matches!(resize_box(&pillow_jpeg(41, 24, 75), 2), Err(JpegError::EditRule(_))));
    assert!(matches!(resize_box(&pillow_jpeg(40, 25, 75), 2), Err(JpegError::EditRule(_))));
    assert!(matches!(resize_box(&pillow_jpeg(37, 53, 75), 2), Err(JpegError::EditRule(_))));
    assert!(matches!(resize_box(&pillow_jpeg(1, 2, 75), 2), Err(JpegError::EditRule(_))));
    assert!(matches!(resize_box(&pillow_jpeg(2, 1, 75), 2), Err(JpegError::EditRule(_))));
    assert!(matches!(resize_box(&ok, 3), Err(JpegError::EditRule(_))));
    // Raise the luma table's DC entry to 255: a DC of magnitude above 8 then leaves the range.
    let parsed = parse_jpeg(&ok).unwrap();
    let dqt = parsed.segments.iter().find(|s| s.marker == 0xDB).unwrap();
    let mut bad = ok.clone();
    let id_byte = dqt.offset + 4;
    assert_eq!(bad[id_byte] & 0xF0, 0, "8-bit table");
    bad[id_byte + 1] = 255;
    let blocks = decode_ecs(&bad, &parse_jpeg(&bad).unwrap()).unwrap().blocks;
    assert!(blocks.iter().step_by(6).any(|b| (b[0] as i32).abs() * 255 > IDCT_IN_MAX));
    assert!(matches!(resize_box(&bad, 2), Err(JpegError::DequantRange { zigzag: 0, .. })));
}

/// Resizing a baseline JPEG that carries one or more `DRI` (`0xFFDD`) segments produces a
/// canonical baseline JPEG without `DRI` or `RST0..RST7` markers whose blocks match `resize_box`.
#[test]
fn resize_jpeg_strips_dri_from_dri_source() {
    let base = pillow_jpeg(64, 48, 80);
    let base_parsed = parse_jpeg(&base).unwrap();
    let base_blocks = decode_ecs(&base, &base_parsed).unwrap().blocks;

    for dri_list in [&[1u16][..], &[5u16, 2u16][..]] {
        let mut src = vec![0xFF, 0xD8];
        for &ri in dri_list {
            src.extend([0xFF, 0xDD, 0x00, 0x04]);
            src.extend(ri.to_be_bytes());
        }
        src.extend_from_slice(&base[2..base_parsed.ecs_range.start]);
        let mut skel = src.clone();
        skel.extend([0xFF, 0xD9]);
        let skel_parsed = parse_jpeg(&skel).unwrap();
        assert_eq!(skel_parsed.restart_interval, *dri_list.last().unwrap());

        let enc = jpeg_ref::entropy::encode_tokens(
            &base_blocks,
            &jpeg_ref::entropy::EncodeTables::from_parsed(&skel_parsed),
        )
        .unwrap();
        assert!(!enc.restart_byte_offsets.is_empty());
        src.extend(jpeg_ref::entropy::restuff_ecs(&enc.bytes, &enc.restart_byte_offsets));
        src.extend([0xFF, 0xD9]);

        let expected = resize_box(&src, 2).unwrap();
        let out_bytes = resize_jpeg(&src, 2).expect("resize_jpeg on DRI source");
        let out_parsed = parse_jpeg(&out_bytes).expect("parse resized output");
        assert_eq!(out_parsed.restart_interval, 0, "resized output must strip DRI");
        assert!(
            !out_parsed.segments.iter().any(|s| s.marker == 0xDD),
            "resized output must not contain any DRI segment"
        );
        let out_ecs = decode_ecs(&out_bytes, &out_parsed).expect("decode resized ECS");
        assert!(out_ecs.destuffed.restart_markers.is_empty(), "resized ECS must contain no RST markers");
        assert_eq!(out_ecs.blocks, expected.blocks);
    }
}

#[test]
fn resize_rejects_permuted_sos_component_order() {
    use jpeg_ref::entropy::{EncodeTables, encode_tokens, restuff_ecs};
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS,
    };
    use jpeg_ref::resize::{check_resize_rules, write_resized_jpeg};

    let build_permuted = |sos_comps: [(u8, u8); 3]| -> Vec<u8> {
        let mut jpg = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 8u8), (1u8, 8u8)] {
            jpg.extend([0xFF, 0xDB, 0x00, 67, id]);
            jpg.extend([val; 64]);
        }
        jpg.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            jpg.extend([0xFF, 0xC4]);
            jpg.extend(len.to_be_bytes());
            jpg.push(tc_th);
            jpg.extend_from_slice(bits);
            jpg.extend_from_slice(vals);
        }
        jpg.extend([
            0xFF,
            0xDA,
            0x00,
            12,
            3,
            sos_comps[0].0,
            sos_comps[0].1,
            sos_comps[1].0,
            sos_comps[1].1,
            sos_comps[2].0,
            sos_comps[2].1,
            0x00,
            0x3F,
            0x00,
        ]);
        let mut skel = jpg.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let blocks = vec![[0i16; 64]; 6];
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        jpg.extend(restuff_ecs(&enc.bytes, &[]));
        jpg.extend([0xFF, 0xD9]);
        jpg
    };

    let good_ref = resize_box(&pillow_jpeg(16, 16, 80), 2).unwrap();
    for sos_perm in [
        [(1u8, 0x00u8), (3, 0x11), (2, 0x11)], // [Y, Cr, Cb]
        [(2u8, 0x00u8), (1, 0x11), (3, 0x11)], // [Cb, Y, Cr]
    ] {
        let jpg = build_permuted(sos_perm);
        let parsed = parse_jpeg(&jpg).expect("valid permuted-SOS JPEG parses");
        assert!(!parsed.is_pure_annex_k());
        assert!(matches!(check_resize_rules(&parsed, 2), Err(JpegError::EditRule(_))));
        assert!(matches!(resize_box(&jpg, 2), Err(JpegError::EditRule(_))));
        assert!(matches!(resize_jpeg(&jpg, 2), Err(JpegError::EditRule(_))));
        assert!(matches!(
            write_resized_jpeg(&jpg, &parsed, &good_ref),
            Err(JpegError::EditRule(_))
        ));
    }
}
