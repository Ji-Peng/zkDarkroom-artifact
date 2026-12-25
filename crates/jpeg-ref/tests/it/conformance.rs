use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use jpeg_ref::colour::YccRgbTables;
use jpeg_ref::entropy::{self, EncodeTables};
use jpeg_ref::error::JpegError;
use jpeg_ref::idct;
use jpeg_ref::parse::{self, DhtTable, Sampling, TableClass};
use jpeg_ref::upsample::{self, UpsampleMode};

fn corpus_dir() -> PathBuf {
    std::env::var("CORPUS_DIR")
        .or_else(|_| std::env::var("ZKD_CORPUS_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/real"))
}

/// Run Pillow's exact decode command to produce raw RGB bytes for `jpeg_path`.
fn decode_with_pillow(jpeg_path: &Path) -> Vec<u8> {
    let out_path = temp_path("pillow_out", "rgb");
    let script = concat!(
        "import sys; from PIL import Image; ",
        "im = Image.open(sys.argv[1]); ",
        "im.draft(None, None); ",
        "open(sys.argv[2], 'wb').write(im.convert('RGB').tobytes())"
    );
    let status = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(jpeg_path)
        .arg(&out_path)
        .status()
        .expect("failed to invoke python3 with Pillow");
    assert!(
        status.success(),
        "Pillow decode failed for {}",
        jpeg_path.display()
    );
    let bytes = fs::read(&out_path).expect("failed to read Pillow output");
    let _ = fs::remove_file(&out_path);
    bytes
}

/// Generate a synthetic JPEG using Pillow with deterministic high-frequency + gradient content.
fn generate_pillow_jpeg(
    width: u32,
    height: u32,
    mode: &str,
    subsampling: &str,
    quality: u8,
    progressive: bool,
) -> Vec<u8> {
    let out_path = temp_path("synth", "jpg");
    let script = r#"
import sys
from PIL import Image

w, h = int(sys.argv[1]), int(sys.argv[2])
mode = sys.argv[3]
subsampling = sys.argv[4]
quality = int(sys.argv[5])
progressive = sys.argv[6] == "1"
out_path = sys.argv[7]

if mode == "L":
    im = Image.new("L", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            v = ((x * 7 + y * 13 + ((x ^ y) * 3)) ^ ((x * y) & 0x55)) & 0xFF
            px[x, y] = v
    im.save(out_path, format="JPEG", quality=quality, progressive=progressive)
else:
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            r = (x * 11 + y * 5 + ((x ^ y) * 7)) & 0xFF
            g = (x * 3 + y * 17 + ((x & y) * 9)) & 0xFF
            b = (255 - ((x * 13 + y * 7 + (x | y)) & 0xFF)) & 0xFF
            px[x, y] = (r, g, b)
    sub_map = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}
    im.save(
        out_path,
        format="JPEG",
        quality=quality,
        subsampling=sub_map[subsampling],
        progressive=progressive,
    )
"#;
    let status = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(width.to_string())
        .arg(height.to_string())
        .arg(mode)
        .arg(subsampling)
        .arg(quality.to_string())
        .arg(if progressive { "1" } else { "0" })
        .arg(&out_path)
        .status()
        .expect("failed to invoke python3 to generate synthetic JPEG");
    assert!(status.success(), "Pillow synthetic JPEG generation failed");
    let bytes = fs::read(&out_path).expect("failed to read generated JPEG");
    let _ = fs::remove_file(&out_path);
    bytes
}

fn temp_path(prefix: &str, ext: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("jpeg_ref_{prefix}_{pid}_{id}.{ext}"))
}

/// Re-package an existing baseline JPEG with a DRI restart interval by re-encoding its
/// quantized coefficients with `encode_tokens` + `restuff_ecs`.
fn repackage_with_restart_interval(orig_bytes: &[u8], restart_interval: u16) -> Vec<u8> {
    let parsed = parse::parse_jpeg(orig_bytes).expect("parse original JPEG");
    let decoded = entropy::decode_ecs(orig_bytes, &parsed).expect("decode original ECS");

    let sos_seg = parsed
        .segments
        .iter()
        .find(|s| s.marker == 0xDA)
        .expect("SOS segment");

    let mut tables = EncodeTables::from_parsed(&parsed);
    tables.restart_interval = restart_interval;
    let encoded = entropy::encode_tokens(&decoded.blocks, &tables).expect("re-encode with DRI");
    let new_ecs = entropy::restuff_ecs(&encoded.bytes, &encoded.restart_byte_offsets);

    let mut out = Vec::with_capacity(orig_bytes.len() + 64);
    // Everything before SOS
    out.extend_from_slice(&orig_bytes[..sos_seg.offset]);
    // Insert DRI marker segment: FF DD 00 04 <hi> <lo>
    out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
    out.extend_from_slice(&restart_interval.to_be_bytes());
    // Original SOS marker segment
    let sos_end = parsed.ecs_range.start;
    out.extend_from_slice(&orig_bytes[sos_seg.offset..sos_end]);
    // Re-encoded ECS with RSTn markers
    out.extend_from_slice(&new_ecs);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Verify that every token's bit_offset, code_bits/code_len, and amplitude_bits/amplitude_len
/// exactly match the bits stored in `destuffed.bytes`.
fn verify_token_bit_offsets(decoded: &entropy::DecodedEntropy) {
    let bytes = &decoded.destuffed.bytes;
    let read_bits = |bit_off: usize, len: u8| -> u16 {
        let mut val = 0u16;
        for i in 0..(len as usize) {
            let pos = bit_off + i;
            let b = bytes[pos / 8];
            let bit = (b >> (7 - (pos % 8))) & 1;
            val = (val << 1) | (bit as u16);
        }
        val
    };

    for tok in &decoded.tokens {
        let got_code = read_bits(tok.bit_offset, tok.code_len);
        assert_eq!(
            got_code, tok.code_bits,
            "code bits mismatch at bit_offset {}",
            tok.bit_offset
        );
        if tok.amplitude_len > 0 {
            let got_amp = read_bits(tok.bit_offset + tok.code_len as usize, tok.amplitude_len);
            assert_eq!(
                got_amp, tok.amplitude_bits,
                "amplitude bits mismatch at bit_offset {}",
                tok.bit_offset
            );
        }
    }
}

/// Assert bit-exact round-trip from coefficients -> destuffed bitstream -> restuffed ECS.
fn assert_ecs_roundtrip(label: &str, jpeg_bytes: &[u8]) {
    let parsed = parse::parse_jpeg(jpeg_bytes)
        .unwrap_or_else(|e| panic!("{label}: parse failed: {e}"));
    let decoded = entropy::decode_ecs(jpeg_bytes, &parsed)
        .unwrap_or_else(|e| panic!("{label}: decode_ecs failed: {e}"));

    verify_token_bit_offsets(&decoded);

    let tables = EncodeTables::from_parsed(&parsed);
    let encoded = entropy::encode_tokens(&decoded.blocks, &tables)
        .unwrap_or_else(|e| panic!("{label}: encode_tokens failed: {e}"));
    let restuffed = entropy::restuff_ecs(&encoded.bytes, &encoded.restart_byte_offsets);
    let orig_ecs = &jpeg_bytes[parsed.ecs_range.clone()];

    assert_eq!(
        restuffed.len(),
        orig_ecs.len(),
        "{label}: restuffed ECS length {} != original ECS length {}",
        restuffed.len(),
        orig_ecs.len()
    );
    if restuffed != orig_ecs {
        let first_diff = restuffed
            .iter()
            .zip(orig_ecs.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{label}: restuffed ECS differs from original at byte {first_diff} (got 0x{:02X}, expected 0x{:02X})",
            restuffed[first_diff], orig_ecs[first_diff]
        );
    }
}

/// Compare decoded RGB bytes against Pillow and produce a detailed diagnostic on mismatch.
fn assert_bit_exact_vs_pillow(label: &str, jpeg_bytes: &[u8], existing_path: Option<&Path>) {
    let owned_tmp;
    let path = match existing_path {
        Some(p) => p,
        None => {
            owned_tmp = temp_path("cmp", "jpg");
            fs::write(&owned_tmp, jpeg_bytes).expect("write temp jpeg");
            &owned_tmp
        }
    };

    let expected = decode_with_pillow(path);
    if existing_path.is_none() {
        let _ = fs::remove_file(path);
    }

    let img = jpeg_ref::decode(jpeg_bytes)
        .unwrap_or_else(|e| panic!("{label}: jpeg_ref::decode failed: {e}"));

    assert_eq!(
        img.data.len(),
        expected.len(),
        "{label}: RGB length mismatch (got {}, expected {})",
        img.data.len(),
        expected.len()
    );

    if img.data != expected {
        let mut max_diff = [0u8; 3];
        let mut diff_pixels = 0usize;
        let mut first_mismatch = None;
        let w = img.width as usize;

        for (pidx, (a, b)) in img.data.as_chunks::<3>().0.iter().zip(expected.as_chunks::<3>().0).enumerate() {
            if a != b {
                diff_pixels += 1;
                for c in 0..3 {
                    let d = a[c].abs_diff(b[c]);
                    if d > max_diff[c] {
                        max_diff[c] = d;
                    }
                }
                if first_mismatch.is_none() {
                    let x = pidx % w;
                    let y = pidx / w;
                    first_mismatch = Some((x, y, [a[0], a[1], a[2]], [b[0], b[1], b[2]]));
                }
            }
        }

        panic!(
            "{label}: NOT bit-exact vs Pillow! diff_pixels={diff_pixels}/{}, max_per_channel_diff={max_diff:?}, first_mismatch={first_mismatch:?}",
            (img.width as usize) * (img.height as usize)
        );
    }
}

#[test]
fn synthetic_bit_exact_and_roundtrip() {
    let cases = [
        // (width, height, mode, sampling, quality)
        (64, 48, "RGB", "4:2:0", 50),
        (64, 48, "RGB", "4:2:0", 75),
        (64, 48, "RGB", "4:2:0", 95),
        (64, 48, "RGB", "4:2:2", 75),
        (64, 48, "RGB", "4:4:4", 75),
        (64, 48, "L", "grayscale", 75),
        // Odd and non-MCU-aligned dimensions
        (37, 53, "RGB", "4:2:0", 50),
        (37, 53, "RGB", "4:2:0", 75),
        (37, 53, "RGB", "4:2:0", 95),
        (37, 53, "RGB", "4:2:2", 50),
        (37, 53, "RGB", "4:2:2", 75),
        (37, 53, "RGB", "4:2:2", 95),
        (37, 53, "RGB", "4:4:4", 75),
        (37, 53, "L", "grayscale", 75),
        // Even but non-MCU-aligned (tests right/bottom edge clamping in fancy upsampling)
        (38, 54, "RGB", "4:2:0", 75),
        (38, 54, "RGB", "4:2:2", 75),
        // Tiny edge cases (downsampled_width <= 2 fallback and boundary at width=5,6)
        (1, 1, "RGB", "4:2:0", 75),
        (2, 3, "RGB", "4:2:0", 75),
        (2, 3, "RGB", "4:2:2", 75),
        (3, 4, "RGB", "4:2:0", 95),
        (4, 4, "RGB", "4:2:0", 95),
        (4, 4, "RGB", "4:2:2", 95),
        (5, 4, "RGB", "4:2:0", 95),
        (5, 4, "RGB", "4:2:2", 95),
        (6, 2, "RGB", "4:2:0", 95),
        (9, 9, "RGB", "4:2:0", 95),
    ];

    for (w, h, mode, sub, q) in cases {
        let label = format!("synth_{w}x{h}_{mode}_{sub}_q{q}");
        let jpeg = generate_pillow_jpeg(w, h, mode, sub, q, false);
        assert_ecs_roundtrip(&label, &jpeg);
        assert_bit_exact_vs_pillow(&label, &jpeg, None);
    }
}

#[test]
fn synthetic_restart_intervals_bit_exact_and_roundtrip() {
    let cases = [
        (37, 53, "RGB", "4:2:0", 75, 3u16),
        (37, 53, "RGB", "4:2:2", 75, 5u16),
        (64, 48, "RGB", "4:2:0", 95, 4u16), // evenly divides mcu_count = 12
        (64, 48, "RGB", "4:4:4", 50, 7u16),
        (37, 53, "L", "grayscale", 75, 9u16), // > 8 restart markers (wraps RST7 -> RST0)
    ];

    for (w, h, mode, sub, q, ri) in cases {
        let base = generate_pillow_jpeg(w, h, mode, sub, q, false);
        let with_dri = repackage_with_restart_interval(&base, ri);
        let parsed = parse::parse_jpeg(&with_dri).expect("parse DRI JPEG");
        assert_eq!(parsed.restart_interval, ri);

        let label = format!("synth_dri{ri}_{w}x{h}_{mode}_{sub}_q{q}");
        assert_ecs_roundtrip(&label, &with_dri);
        assert_bit_exact_vs_pillow(&label, &with_dri, None);
    }
}

#[test]
fn corpus_real_bit_exact_and_roundtrip() {
    let dir = corpus_dir();
    if !dir.is_dir() {
        eprintln!("skipping corpus_real test: directory {} not present", dir.display());
        return;
    }

    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read corpus dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("jpg") | Some("jpeg")
            )
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no JPEG files found in {}", dir.display());

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let data = fs::read(path).expect("read corpus file");

        assert_ecs_roundtrip(&name, &data);
        assert_bit_exact_vs_pillow(&name, &data, Some(path));
    }
}

#[test]
fn rejects_unsupported_formats() {
    // 1. Progressive JPEG (SOF2) generated by Pillow.
    let prog = generate_pillow_jpeg(32, 32, "RGB", "4:2:0", 75, true);
    let err = jpeg_ref::decode(&prog).expect_err("progressive JPEG must be rejected");
    assert!(
        matches!(err, JpegError::UnsupportedFrame { marker: 0xC2, .. }),
        "expected SOF2 UnsupportedFrame, got {err:?}"
    );

    // 2. Arithmetic coding (SOF9).
    let arith_sof9 = [
        0xFF, 0xD8, 0xFF, 0xC9, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        0xFF, 0xD9,
    ];
    let err = parse::parse_jpeg(&arith_sof9).expect_err("SOF9 arithmetic must be rejected");
    assert!(
        matches!(err, JpegError::UnsupportedFrame { marker: 0xC9, .. }),
        "expected SOF9 UnsupportedFrame, got {err:?}"
    );

    // 3. Arithmetic coding DAC marker (0xFF 0xCC).
    let arith_dac = [0xFF, 0xD8, 0xFF, 0xCC, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xD9];
    let err = parse::parse_jpeg(&arith_dac).expect_err("DAC marker must be rejected");
    assert!(
        matches!(err, JpegError::UnsupportedFrame { marker: 0xCC, .. }),
        "expected DAC UnsupportedFrame, got {err:?}"
    );

    // 4. 12-bit precision in SOF0.
    let twelve_bit = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x0C, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        0xFF, 0xD9,
    ];
    let err = parse::parse_jpeg(&twelve_bit).expect_err("12-bit SOF0 must be rejected");
    assert_eq!(err, JpegError::UnsupportedPrecision(12));

    // 5. Multi-scan JPEG (duplicate SOS before EOI).
    let single = generate_pillow_jpeg(16, 16, "L", "grayscale", 75, false);
    let parsed = parse::parse_jpeg(&single).expect("parse single-scan");
    let mut multi = single[..parsed.eoi_offset].to_vec();
    let sos_seg = parsed.segments.iter().find(|s| s.marker == 0xDA).unwrap();
    // Append a second SOS + minimal ECS + EOI.
    multi.extend_from_slice(&single[sos_seg.offset..parsed.ecs_range.start]);
    multi.push(0x00);
    multi.extend_from_slice(&[0xFF, 0xD9]);
    let err = parse::parse_jpeg(&multi).expect_err("multi-scan JPEG must be rejected");
    assert!(
        matches!(err, JpegError::UnsupportedScan(_)),
        "expected UnsupportedScan for multi-scan, got {err:?}"
    );
}

#[test]
fn unit_primitives_and_options() {
    // Amplitude round-trip across full 8-bit DC diff range [-2047, 2047].
    for v in -2047i16..=2047 {
        let (nbits, bits) = entropy::encode_amplitude(v);
        assert_eq!(entropy::extend_amplitude(bits, nbits), v);
    }

    // Annex K detection check on standard Pillow output.
    let jpeg = generate_pillow_jpeg(32, 32, "RGB", "4:2:0", 75, false);
    let parsed = parse::parse_jpeg(&jpeg).expect("parse");
    assert_eq!(parsed.sof.sampling, Sampling::Yuv420);
    assert!(parsed.all_dht_annex_k_default());
    assert!(DhtTable::check_annex_k(
        TableClass::Dc,
        0,
        &parse::ANNEX_K_DC_LUMINANCE_BITS,
        &parse::ANNEX_K_DC_LUMINANCE_VALS
    ));

    // IDCT constant DC block check: DC = 0 -> all 128; DC = 8*10 = 80 -> all 138.
    let mut blk = [0i16; 64];
    let q = [1u16; 64];
    assert_eq!(idct::dequantize_and_idct(&blk, &q), [128u8; 64]);
    blk[0] = 80;
    assert_eq!(idct::dequantize_and_idct(&blk, &q), [138u8; 64]);

    // Upsample replicate option produces valid image of same dimensions.
    let img_rep = jpeg_ref::decode_with_options(&jpeg, UpsampleMode::Replicate).expect("decode replicate");
    assert_eq!((img_rep.width, img_rep.height), (32, 32));
    assert_eq!(img_rep.data.len(), 32 * 32 * 3);

    // Upsample h2v1 replicate sanity check.
    let c = vec![10u8, 20, 30];
    assert_eq!(upsample::upsample_h2v1_replicate(&c, 3, 5, 1), vec![10, 10, 20, 20, 30]);

    // Neutral YCbCr -> RGB (cb=128, cr=128 => r=g=b=y).
    let ycc = YccRgbTables::new();
    for y in 0u8..=255 {
        assert_eq!(ycc.ycc_to_rgb(y, 128, 128), [y, y, y]);
    }
}
