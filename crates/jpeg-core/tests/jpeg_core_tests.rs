use std::f64::consts::PI;

use jpeg_ref::UpsampleMode;
use jpeg_ref::entropy as ref_entropy;
use jpeg_ref::parse::{self as ref_parse, Sampling};
use zkd_jpeg_core::{
    Coeffs, DownscaleOperator, JpegCoreError, MCU_BLOCKS, MCU_COEFFS, MCU_INPUT_LEN, McuOperator,
    McuRect, QuantTables, crop_mcu, decompose_remainder, downscale_2x, encode_coeffs,
    encode_coeffs_f64, encode_coeffs_with_remainders, mcu_plane_weights, pixelate_blocks,
    pixelate_mcu, plane_count, psnr_rgb, recompose_remainder, redact_mcu, requantize,
    weighted_planes, weighted_planes_padded, write_baseline_jpeg,
    write_baseline_jpeg_with_restart,
};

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

/// Deterministic textured natural-like synthetic RGB image combining smooth gradients,
/// sinusoids, sharp geometric shapes, color patches, and subtle pseudo-random grain.
fn make_synthetic_image(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut rgb = vec![0u8; width * height * 3];

    for y in 0..height {
        let yf = y as f64 / (height as f64);
        for x in 0..width {
            let xf = x as f64 / (width as f64);

            // Smooth color gradient + multi-frequency waves.
            let mut r = 120.0 + 70.0 * xf + 35.0 * (2.0 * PI * 3.0 * xf + 1.5 * yf).sin();
            let mut g = 110.0 + 60.0 * yf + 40.0 * (2.0 * PI * (2.0 * xf - 4.0 * yf)).cos();
            let mut b = 130.0 - 50.0 * xf + 45.0 * (2.0 * PI * 5.0 * yf).sin();

            // Sharp high-contrast geometric edge block in the upper-left quadrant.
            if x >= width / 8 && x < width * 3 / 8 && y >= height / 8 && y < height * 3 / 8 {
                let checker = ((x / 5) ^ (y / 5)) & 1;
                if checker == 0 {
                    r = 235.0;
                    g = 40.0;
                    b = 55.0;
                } else {
                    r = 25.0;
                    g = 210.0;
                    b = 225.0;
                }
            }

            // Diagonal luminance ramp patch.
            if x >= width / 2 && y >= height / 2 {
                let ramp = (((x - width / 2) + (y - height / 2)) as f64)
                    / ((width / 2 + height / 2) as f64);
                r = 20.0 + 215.0 * ramp;
                g = 30.0 + 200.0 * ramp;
                b = 40.0 + 190.0 * ramp;
            }

            // Fine pseudo-random grain (+/- 6).
            let grain_r = ((rng.next_u8() % 13) as f64) - 6.0;
            let grain_g = ((rng.next_u8() % 13) as f64) - 6.0;
            let grain_b = ((rng.next_u8() % 13) as f64) - 6.0;

            let idx = (y * width + x) * 3;
            rgb[idx] = (r + grain_r).round().clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = (g + grain_g).round().clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = (b + grain_b).round().clamp(0.0, 255.0) as u8;
        }
    }

    rgb
}

#[test]
fn mcu_operator_bounds_symmetry_and_dense_matrix() {
    let op = McuOperator::default_scale();
    assert_eq!(op.scale_shift(), 12);
    assert_eq!(op.scale(), 4_096);

    // Known exact max |M_mcu| at K = 2^16: round(65536 * 0.587 * 0.25 * cos^2(pi/16)) = 9251.
    let op16 = McuOperator::new(16).unwrap();
    assert_eq!(op16.max_abs_entry(), 9251);
    let q75 = QuantTables::from_quality(75).unwrap();
    let max_q75_16 = op16.max_abs_output_with_qtables(&q75);
    let max_worst_16 = op16.max_abs_output_worst_case();
    assert!(max_q75_16 > 65_000_000 && max_q75_16 < 75_000_000);
    assert!(max_worst_16 > 70_000_000 && max_worst_16 < 80_000_000);
    assert_eq!(op.max_abs_entry(), 578);
    let max_q75 = op.max_abs_output_with_qtables(&q75);
    let max_worst = op.max_abs_output_worst_case();
    assert!(max_q75 > 4_000_000 && max_q75 < 5_000_000);
    assert!(max_worst > 4_300_000 && max_worst < 5_300_000);

    // Dense matrix consistency with entry(row, col).
    let dense = op.to_dense_matrix();
    assert_eq!(dense.len(), MCU_COEFFS * MCU_INPUT_LEN);
    for row in 0..MCU_COEFFS {
        for col in 0..MCU_INPUT_LEN {
            assert_eq!(dense[row * MCU_INPUT_LEN + col], op.entry(row, col));
        }
    }

    // Verify exact zero per-channel row sum for every AC frequency across k in {8, 12, 16}.
    for k in [8u32, 12, 16] {
        let op_k = McuOperator::new(k).unwrap();
        for blk in 0..MCU_BLOCKS {
            for freq in 1..64usize {
                let row = blk * 64 + freq;
                let mut ch_sum = [0i64; 3];
                for p in 0..256 {
                    for ch in 0..3 {
                        ch_sum[ch] += i64::from(op_k.entry(row, p * 3 + ch));
                    }
                }
                assert_eq!(
                    ch_sum,
                    [0, 0, 0],
                    "non-zero AC row sum for k={k}, blk={blk}, freq={freq}"
                );
            }
        }
    }

    // At k=16, neutral gray (128, 128, 128) must produce exact zero after level shift.
    let gray_mcu = [128u8; MCU_INPUT_LEN];
    let raw = op.apply_mcu(&gray_mcu);
    for blk in 0..MCU_BLOCKS {
        for freq in 0..64 {
            let shifted = raw[blk * 64 + freq] + op.level_shift(blk, freq);
            assert_eq!(shifted, 0, "gray MCU not exact zero at blk={blk}, freq={freq}");
        }
    }

    // Invalid scale shifts are rejected.
    assert!(matches!(
        McuOperator::new(0),
        Err(JpegCoreError::InvalidScaleShift { shift: 0 })
    ));
    assert!(matches!(
        McuOperator::new(25),
        Err(JpegCoreError::InvalidScaleShift { shift: 25 })
    ));
}

#[test]
fn mcu_operator_fast_matches_dense_bit_exact() {
    let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);

    for k in [8u32, 12, 16, 20] {
        let op = McuOperator::new(k).unwrap();

        // Corner cases: all 0, all 128, all 255, single-channel saturated, checkerboard.
        let mut special_mcus = vec![[0u8; MCU_INPUT_LEN], [128u8; MCU_INPUT_LEN], [255u8; MCU_INPUT_LEN]];
        for ch in 0..3 {
            let mut m = [0u8; MCU_INPUT_LEN];
            for p in 0..256 {
                m[p * 3 + ch] = 255;
            }
            special_mcus.push(m);
        }
        let mut checker = [0u8; MCU_INPUT_LEN];
        for y in 0..16 {
            for x in 0..16 {
                let v = if ((x + y) & 1) == 0 { 255 } else { 0 };
                let idx = (y * 16 + x) * 3;
                checker[idx] = v;
                checker[idx + 1] = 255 - v;
                checker[idx + 2] = v;
            }
        }
        special_mcus.push(checker);

        for mcu in &special_mcus {
            assert_eq!(op.apply_mcu(mcu), op.apply_mcu_dense(mcu));
        }

        // 64 random MCUs per scale shift.
        for _ in 0..64 {
            let mut mcu = [0u8; MCU_INPUT_LEN];
            for b in &mut mcu {
                *b = rng.next_u8();
            }
            assert_eq!(
                op.apply_mcu(&mcu),
                op.apply_mcu_dense(&mcu),
                "fast vs dense mismatch at k={k}"
            );
        }
    }
}

#[test]
fn encode_coeffs_quantization_identity_and_validation() {
    let rgb = make_synthetic_image(64, 48, 0xCAFE_BABE);

    for k in [8u32, 12, 16] {
        let op = McuOperator::new(k).unwrap();
        let k_scale = op.scale();

        for quality in [1u8, 50, 75, 95, 100] {
            let qt = QuantTables::from_quality(quality).unwrap();
            let encoded = op.encode_coeffs_with_remainders(&rgb, 64, 48, &qt).unwrap();
            let (common_l, weights) = mcu_plane_weights(k_scale, &qt).unwrap();

            assert_eq!(encoded.coeffs.mcu_cols, 4);
            assert_eq!(encoded.coeffs.mcu_rows, 3);
            assert_eq!(encoded.coeffs.blocks.len(), 4 * 3 * MCU_BLOCKS);
            assert_eq!(encoded.remainders.len(), encoded.coeffs.blocks.len());

            // Verify exact quantization-interval identity on every single MCU and coefficient.
            let mut mcu_buf = [0u8; MCU_INPUT_LEN];
            for mr in 0..3 {
                for mc in 0..4 {
                    for r in 0..16 {
                        let src = ((mr * 16 + r) * 64 + mc * 16) * 3;
                        mcu_buf[r * 48..r * 48 + 48].copy_from_slice(&rgb[src..src + 48]);
                    }
                    let raw = op.apply_mcu_dense(&mcu_buf);
                    let mcu_idx = mr * 4 + mc;
                    for blk in 0..MCU_BLOCKS {
                        let qtab = qt.for_block(blk);
                        let q_blk = &encoded.coeffs.blocks[mcu_idx * MCU_BLOCKS + blk];
                        let r_blk = &encoded.remainders[mcu_idx * MCU_BLOCKS + blk];
                        for freq in 0..64 {
                            let row = blk * 64 + freq;
                            let q_val = qtab[freq];
                            let step = (k_scale * u64::from(q_val)) as i64;
                            let s = op.offset(blk, freq, q_val);
                            let q = i64::from(q_blk[freq]);
                            let rem = r_blk[freq];
                            assert!(rem < step as u64);
                            assert_eq!(step * q + (rem as i64) - s, raw[row]);

                            // Verify weighted-plane decomposition on the first MCU.
                            if mcu_idx == 0 {
                                let bits = decompose_remainder(rem, k_scale, u64::from(q_val), common_l)
                                    .unwrap();
                                assert_eq!(recompose_remainder(&bits, &weights[row]).unwrap(), rem);
                            }
                        }
                    }
                }
            }
        }
    }

    // Solid gray 128 encodes to exact all-zero coefficients across qualities.
    let gray = vec![128u8; 32 * 32 * 3];
    for quality in [1u8, 50, 75, 100] {
        let qt = QuantTables::from_quality(quality).unwrap();
        let encoded = encode_coeffs_with_remainders(&gray, 32, 32, &qt).unwrap();
        assert_eq!(encoded.coeffs, Coeffs::zeroed(32, 32).unwrap());
        assert_eq!(encoded.coeffs, encode_coeffs(&gray, 32, 32, &qt).unwrap());
        // Remainder for exact zero equals K * Q_f / 2 everywhere.
        for (idx, r_blk) in encoded.remainders.iter().enumerate() {
            let qtab = qt.for_block(idx % MCU_BLOCKS);
            for f in 0..64 {
                assert_eq!(r_blk[f], (1u64 << (zkd_jpeg_core::DEFAULT_SCALE_SHIFT - 1)) * u64::from(qtab[f]));
            }
        }
    }

    // Dimension and buffer validation.
    let qt = QuantTables::from_quality(75).unwrap();
    assert!(matches!(
        encode_coeffs(&[0u8; 15 * 16 * 3], 15, 16, &qt),
        Err(JpegCoreError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        encode_coeffs(&[], 0, 16, &qt),
        Err(JpegCoreError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        encode_coeffs(&[0u8; 100], 16, 16, &qt),
        Err(JpegCoreError::BufferLengthMismatch { .. })
    ));
}

#[test]
fn weighted_planes_exhaustive_and_large_moduli() {
    // Exhaustive enumeration of all 2^{L_f} bit patterns for every modulus M in 1..=1024.
    for m in 1u64..=1024 {
        let weights = weighted_planes(1, m).unwrap();
        let l_f = plane_count(m).unwrap();
        assert_eq!(weights.len(), l_f);

        let mut seen = vec![false; m as usize];
        let total_patterns = 1usize << l_f;
        for mask in 0..total_patterns {
            let mut sum = 0u64;
            for (j, &w) in weights.iter().enumerate() {
                if ((mask >> j) & 1) != 0 {
                    sum += w;
                }
            }
            assert!(
                sum < m,
                "modulus {m}: mask {mask:#b} produced out-of-range sum {sum}"
            );
            seen[sum as usize] = true;
        }
        assert!(
            seen.iter().all(|&x| x),
            "modulus {m}: representable set missed at least one value in [0, {m})"
        );

        // Verify canonical decomposition + padded recomposition for every r in [0, m).
        let padded_l = l_f + 3;
        let padded = weighted_planes_padded(1, m, padded_l).unwrap();
        assert_eq!(&padded[l_f..], &[0, 0, 0]);
        for r in 0..m {
            let bits = decompose_remainder(r, 1, m, padded_l).unwrap();
            assert_eq!(&bits[l_f..], &[0, 0, 0]);
            assert_eq!(recompose_remainder(&bits, &padded).unwrap(), r);
        }
    }

    // Factored small moduli K * Q_f (e.g., K=16, Q_f in 1..=64).
    for q_f in 1u64..=64 {
        let k = 16u64;
        let m = k * q_f;
        let weights = weighted_planes(k, q_f).unwrap();
        assert_eq!(weights, weighted_planes(1, m).unwrap());
    }

    // Large realistic moduli (K = 2^16, Q_f in {1, 16, 61, 99, 255}).
    let k = 1u64 << 16;
    for q_f in [1u64, 16, 61, 99, 255] {
        let m = k * q_f;
        let padded = weighted_planes_padded(k, q_f, 24).unwrap();
        let l_f = plane_count(m).unwrap();
        let half = 1u64 << (l_f - 1);
        for &r in &[0, 1, half - 1, half, m - 2, m - 1] {
            let bits = decompose_remainder(r, k, q_f, 24).unwrap();
            assert_eq!(recompose_remainder(&bits, &padded).unwrap(), r);
        }
        assert!(matches!(
            decompose_remainder(m, k, q_f, 24),
            Err(JpegCoreError::RemainderOutOfRange { .. })
        ));
    }
}

#[test]
fn crop_and_redaction_commute_with_decode() {
    let width = 128usize;
    let height = 96usize;
    let rgb = make_synthetic_image(width, height, 0xA1B2_C3D4);
    let qt = QuantTables::from_quality(75).unwrap();
    let coeffs = encode_coeffs(&rgb, width, height, &qt).unwrap();

    let full_jpeg = write_baseline_jpeg(&coeffs, &qt).unwrap();
    let full_dec_rep = jpeg_ref::decode_with_options(&full_jpeg, UpsampleMode::Replicate).unwrap();
    let full_dec_fancy = jpeg_ref::decode_with_options(&full_jpeg, UpsampleMode::Fancy).unwrap();

    // --- 1. MCU-aligned crop ---
    let rect = McuRect::new(2, 1, 4, 3); // pixels [32..96) x [16..64)
    let cropped_coeffs = crop_mcu(&coeffs, rect).unwrap();
    assert_eq!(cropped_coeffs.width, 64);
    assert_eq!(cropped_coeffs.height, 48);

    // Commutes bit-exactly with encoding the cropped RGB pixels directly.
    let mut cropped_rgb = vec![0u8; 64 * 48 * 3];
    for y in 0..48 {
        let src = ((16 + y) * width + 32) * 3;
        let dst = y * 64 * 3;
        cropped_rgb[dst..dst + 64 * 3].copy_from_slice(&rgb[src..src + 64 * 3]);
    }
    assert_eq!(
        cropped_coeffs,
        encode_coeffs(&cropped_rgb, 64, 48, &qt).unwrap()
    );

    // Commutes pixel-for-pixel with decode under UpsampleMode::Replicate.
    let crop_jpeg = write_baseline_jpeg(&cropped_coeffs, &qt).unwrap();
    let crop_dec_rep = jpeg_ref::decode_with_options(&crop_jpeg, UpsampleMode::Replicate).unwrap();
    for y in 0..48 {
        for x in 0..64 {
            let c_idx = (y * 64 + x) * 3;
            let f_idx = ((16 + y) * width + (32 + x)) * 3;
            assert_eq!(
                &crop_dec_rep.data[c_idx..c_idx + 3],
                &full_dec_rep.data[f_idx..f_idx + 3],
                "crop replicate mismatch at ({x}, {y})"
            );
        }
    }

    // Under UpsampleMode::Fancy, interior pixels (>= 1 px from cropped borders) match exactly.
    let crop_dec_fancy = jpeg_ref::decode_with_options(&crop_jpeg, UpsampleMode::Fancy).unwrap();
    for y in 1..47 {
        for x in 1..63 {
            let c_idx = (y * 64 + x) * 3;
            let f_idx = ((16 + y) * width + (32 + x)) * 3;
            assert_eq!(
                &crop_dec_fancy.data[c_idx..c_idx + 3],
                &full_dec_fancy.data[f_idx..f_idx + 3],
                "crop fancy interior mismatch at ({x}, {y})"
            );
        }
    }

    // --- 2. MCU-aligned redaction (fill 128 = all-zero MCU) ---
    let redact_boxes = [McuRect::new(1, 2, 2, 2), McuRect::new(5, 1, 2, 1)];
    let redacted_coeffs = redact_mcu(&coeffs, &redact_boxes).unwrap();

    // Commutes bit-exactly with redacting RGB pixels to (128, 128, 128) before encoding.
    let mut redacted_rgb = rgb.clone();
    for rect in &redact_boxes {
        for y in (rect.mcu_y * 16)..((rect.mcu_y + rect.mcu_h) * 16) {
            for x in (rect.mcu_x * 16)..((rect.mcu_x + rect.mcu_w) * 16) {
                let idx = (y * width + x) * 3;
                redacted_rgb[idx] = 128;
                redacted_rgb[idx + 1] = 128;
                redacted_rgb[idx + 2] = 128;
            }
        }
    }
    assert_eq!(
        redacted_coeffs,
        encode_coeffs(&redacted_rgb, width, height, &qt).unwrap()
    );

    // Commutes pixel-for-pixel with decode under UpsampleMode::Replicate.
    let redact_jpeg = write_baseline_jpeg(&redacted_coeffs, &qt).unwrap();
    let redact_dec_rep =
        jpeg_ref::decode_with_options(&redact_jpeg, UpsampleMode::Replicate).unwrap();
    for y in 0..height {
        let mr = y / 16;
        for x in 0..width {
            let mc = x / 16;
            let idx = (y * width + x) * 3;
            let in_box = redact_boxes.iter().any(|r| r.contains(mr, mc));
            if in_box {
                assert_eq!(&redact_dec_rep.data[idx..idx + 3], &[128, 128, 128]);
            } else {
                assert_eq!(
                    &redact_dec_rep.data[idx..idx + 3],
                    &full_dec_rep.data[idx..idx + 3]
                );
            }
        }
    }
}

#[test]
fn pixelation_exact_in_coeff_domain_and_block_uniform_decode() {
    let width = 64usize;
    let height = 64usize;
    let rgb = make_synthetic_image(width, height, 0x55AA_33CC);
    let qt = QuantTables::from_quality(75).unwrap();
    let coeffs = encode_coeffs(&rgb, width, height, &qt).unwrap();

    let pix_box = McuRect::new(1, 1, 2, 2);
    let pixelated = pixelate_mcu(&coeffs, &[pix_box]).unwrap();

    for mr in 0..coeffs.mcu_rows {
        for mc in 0..coeffs.mcu_cols {
            for b in 0..MCU_BLOCKS {
                let orig = coeffs.block(mr, mc, b);
                let out = pixelated.block(mr, mc, b);
                if pix_box.contains(mr, mc) {
                    assert_eq!(out[0], orig[0], "DC must be preserved");
                    assert!(out[1..].iter().all(|&v| v == 0), "AC must be zeroed");
                } else {
                    assert_eq!(out, orig, "unselected MCU must be unchanged");
                }
            }
        }
    }

    // pixelate_blocks matches pixelate_mcu for the same block selection mask.
    let mut mask = vec![false; coeffs.blocks.len()];
    for mr in 0..coeffs.mcu_rows {
        for mc in 0..coeffs.mcu_cols {
            if pix_box.contains(mr, mc) {
                let base = coeffs.mcu_index(mr, mc) * MCU_BLOCKS;
                for b in 0..MCU_BLOCKS {
                    mask[base + b] = true;
                }
            }
        }
    }
    assert_eq!(pixelated, pixelate_blocks(&coeffs, &mask).unwrap());

    // Decoding under Replicate yields uniform RGB within each 8x8 sub-block of pixelated MCUs,
    // and identical pixels outside pixelated MCUs.
    let orig_dec = jpeg_ref::decode_with_options(
        &write_baseline_jpeg(&coeffs, &qt).unwrap(),
        UpsampleMode::Replicate,
    )
    .unwrap();
    let pix_dec = jpeg_ref::decode_with_options(
        &write_baseline_jpeg(&pixelated, &qt).unwrap(),
        UpsampleMode::Replicate,
    )
    .unwrap();

    for mr in 0..coeffs.mcu_rows {
        for mc in 0..coeffs.mcu_cols {
            if pix_box.contains(mr, mc) {
                for by in 0..2 {
                    for bx in 0..2 {
                        let y0 = mr * 16 + by * 8;
                        let x0 = mc * 16 + bx * 8;
                        let p0 = (y0 * width + x0) * 3;
                        let expected = &pix_dec.data[p0..p0 + 3];
                        for dy in 0..8 {
                            for dx in 0..8 {
                                let p = ((y0 + dy) * width + (x0 + dx)) * 3;
                                assert_eq!(&pix_dec.data[p..p + 3], expected);
                            }
                        }
                    }
                }
            } else {
                for dy in 0..16 {
                    for dx in 0..16 {
                        let p = ((mr * 16 + dy) * width + (mc * 16 + dx)) * 3;
                        assert_eq!(&pix_dec.data[p..p + 3], &orig_dec.data[p..p + 3]);
                    }
                }
            }
        }
    }
}

#[test]
fn requantization_exact_identity_and_roundtrip() {
    let rgb = make_synthetic_image(64, 64, 0xFACE_B00C);
    let q95 = QuantTables::from_quality(95).unwrap();
    let q75 = QuantTables::from_quality(75).unwrap();
    let q50 = QuantTables::from_quality(50).unwrap();
    let q100 = QuantTables::from_quality(100).unwrap();

    let c95 = encode_coeffs(&rgb, 64, 64, &q95).unwrap();

    // Identity requantization Q -> Q leaves coefficients unchanged.
    let id = requantize(&c95, &q95, &q95).unwrap();
    assert_eq!(id.coeffs, c95);

    // Check exact equation Q'_f c' + rem - floor(Q'_f / 2) == Q_f c for multiple targets.
    for q_out in [&q75, &q50, &q100] {
        let req = requantize(&c95, &q95, q_out).unwrap();
        assert_eq!(req.coeffs.blocks.len(), c95.blocks.len());
        assert_eq!(req.remainders.len(), c95.blocks.len());

        let (common_l, weights) = mcu_plane_weights(1, q_out).unwrap();
        assert!(common_l <= 8);

        for (idx, ((c_old, c_new), rem_blk)) in c95
            .blocks
            .iter()
            .zip(req.coeffs.blocks.iter())
            .zip(req.remainders.iter())
            .enumerate()
        {
            let b = idx % MCU_BLOCKS;
            let q_in_tab = q95.for_block(b);
            let q_out_tab = q_out.for_block(b);
            for f in 0..64 {
                let qf = i64::from(q_in_tab[f]);
                let qpf = i64::from(q_out_tab[f]);
                let s_prime = qpf / 2;
                let rem = rem_blk[f];
                assert!(rem < qpf as u64);
                assert_eq!(
                    qpf * i64::from(c_new[f]) + (rem as i64) - s_prime,
                    qf * i64::from(c_old[f])
                );

                // Weighted-plane decomposition on the first MCU.
                if idx < MCU_BLOCKS {
                    let bits = decompose_remainder(rem, 1, qpf as u64, common_l).unwrap();
                    assert_eq!(
                        recompose_remainder(&bits, &weights[b * 64 + f]).unwrap(),
                        rem
                    );
                }
            }
        }

        // Serializes and round-trips through jpeg-ref cleanly.
        let bytes = write_baseline_jpeg(&req.coeffs, q_out).unwrap();
        let parsed = ref_parse::parse_jpeg(&bytes).unwrap();
        let decoded = ref_entropy::decode_ecs(&bytes, &parsed).unwrap();
        assert_eq!(
            Coeffs::from_zigzag_blocks(64, 64, &decoded.blocks).unwrap(),
            req.coeffs
        );
    }

    // Requantized Q95 -> Q75 decoded image stays very close to direct Q75 encoding,
    // and Q100 -> Q75 is even closer (single coarse quantization step).
    let req75 = requantize(&c95, &q95, &q75).unwrap();
    let direct75 = encode_coeffs(&rgb, 64, 64, &q75).unwrap();
    let img_req = jpeg_ref::decode(&write_baseline_jpeg(&req75.coeffs, &q75).unwrap()).unwrap();
    let img_dir = jpeg_ref::decode(&write_baseline_jpeg(&direct75, &q75).unwrap()).unwrap();
    let psnr95 = psnr_rgb(&img_req.data, &img_dir.data);
    assert!(
        psnr95 > 38.0,
        "requantized Q95->Q75 vs direct PSNR too low: {psnr95:.2} dB"
    );

    let c100 = encode_coeffs(&rgb, 64, 64, &q100).unwrap();
    let req100 = requantize(&c100, &q100, &q75).unwrap();
    let img_req100 = jpeg_ref::decode(&write_baseline_jpeg(&req100.coeffs, &q75).unwrap()).unwrap();
    let psnr100 = psnr_rgb(&img_req100.data, &img_dir.data);
    assert!(
        psnr100 > 44.0 && psnr100 > psnr95,
        "requantized Q100->Q75 vs direct PSNR too low: {psnr100:.2} dB (Q95->Q75 was {psnr95:.2} dB)"
    );
}

#[test]
fn downscale_2x_exact_identity_fast_vs_dense_and_linearity() {
    let mut rng = SplitMix64::new(0x0BAD_F00D_1357_2468);

    // 1. Verify fast vs dense bit-identity of DownscaleOperator across k in {8, 12, 16}.
    for k in [8u32, 12, 16] {
        let op = DownscaleOperator::new(k).unwrap();
        let dense = op.to_dense_matrix();
        assert_eq!(dense.len(), 64 * 256);
        for out_f in 0..64 {
            for sub in 0..4 {
                for in_f in 0..64 {
                    assert_eq!(dense[out_f * 256 + sub * 64 + in_f], op.entry(out_f, sub, in_f));
                }
            }
        }
        for _ in 0..32 {
            let mut deq = [[0i64; 64]; 4];
            for sub in 0..4 {
                for f in 0..64 {
                    deq[sub][f] = ((rng.next_u64() % 2048) as i64) - 1024;
                }
            }
            assert_eq!(op.apply_4blocks(&deq), op.apply_4blocks_dense(&deq));
        }
    }

    // 2. Verify exact quantization-interval identity on 128x128 -> 64x64 downscale.
    let rgb = make_synthetic_image(128, 128, 0xD00D_F00D);
    let q_in = QuantTables::from_quality(85).unwrap();
    let q_out = QuantTables::from_quality(75).unwrap();
    let src = encode_coeffs(&rgb, 128, 128, &q_in).unwrap();

    let ds_op = DownscaleOperator::default_scale();
    let ds = downscale_2x(&src, &q_in, &q_out).unwrap();
    assert_eq!(ds.coeffs.width, 64);
    assert_eq!(ds.coeffs.height, 64);
    assert_eq!(ds.coeffs.mcu_cols, 4);
    assert_eq!(ds.coeffs.mcu_rows, 4);

    let (common_l, weights) = mcu_plane_weights(ds_op.scale(), &q_out).unwrap();
    for omr in 0..4 {
        for omc in 0..4 {
            let m00 = src.mcu(2 * omr, 2 * omc);
            let m01 = src.mcu(2 * omr, 2 * omc + 1);
            let m10 = src.mcu(2 * omr + 1, 2 * omc);
            let m11 = src.mcu(2 * omr + 1, 2 * omc + 1);
            let inputs: [[&[i16; 64]; 4]; MCU_BLOCKS] = [
                [&m00[0], &m00[1], &m00[2], &m00[3]],
                [&m01[0], &m01[1], &m01[2], &m01[3]],
                [&m10[0], &m10[1], &m10[2], &m10[3]],
                [&m11[0], &m11[1], &m11[2], &m11[3]],
                [&m00[4], &m01[4], &m10[4], &m11[4]],
                [&m00[5], &m01[5], &m10[5], &m11[5]],
            ];
            let out_mcu_idx = omr * 4 + omc;
            for b in 0..MCU_BLOCKS {
                let q_in_tab = q_in.for_block(b);
                let q_out_tab = q_out.for_block(b);
                let mut deq = [[0i64; 64]; 4];
                for sub in 0..4 {
                    for f in 0..64 {
                        deq[sub][f] = i64::from(inputs[b][sub][f]) * i64::from(q_in_tab[f]);
                    }
                }
                let raw = ds_op.apply_4blocks_dense(&deq);
                let c_blk = &ds.coeffs.blocks[out_mcu_idx * MCU_BLOCKS + b];
                let r_blk = &ds.remainders[out_mcu_idx * MCU_BLOCKS + b];
                for f in 0..64 {
                    let qpf = q_out_tab[f];
                    let step = (ds_op.scale() * u64::from(qpf)) as i64;
                    let s_prime = ds_op.offset(qpf);
                    let rem = r_blk[f];
                    assert!(rem < step as u64);
                    assert_eq!(step * i64::from(c_blk[f]) + (rem as i64) - s_prime, raw[f]);

                    if out_mcu_idx == 0 {
                        let bits =
                            decompose_remainder(rem, ds_op.scale(), u64::from(qpf), common_l)
                                .unwrap();
                        assert_eq!(
                            recompose_remainder(&bits, &weights[b * 64 + f]).unwrap(),
                            rem
                        );
                    }
                }
            }
        }
    }

    // 3. Linearity check against spatial 2x2 box averaging at Q = 1 (near-lossless).
    let q1 = QuantTables::from_quality(100).unwrap();
    let src_q1 = encode_coeffs(&rgb, 128, 128, &q1).unwrap();
    let ds_q1 = downscale_2x(&src_q1, &q1, &q1).unwrap();

    let mut box_rgb = vec![0u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 0..64 {
            for ch in 0..3 {
                let s = u32::from(rgb[((2 * y) * 128 + (2 * x)) * 3 + ch])
                    + u32::from(rgb[((2 * y) * 128 + (2 * x + 1)) * 3 + ch])
                    + u32::from(rgb[((2 * y + 1) * 128 + (2 * x)) * 3 + ch])
                    + u32::from(rgb[((2 * y + 1) * 128 + (2 * x + 1)) * 3 + ch]);
                box_rgb[(y * 64 + x) * 3 + ch] = ((s + 2) / 4) as u8;
            }
        }
    }
    let ref_ds = encode_coeffs(&box_rgb, 64, 64, &q1).unwrap();
    let dec_ds = jpeg_ref::decode(&write_baseline_jpeg(&ds_q1.coeffs, &q1).unwrap()).unwrap();
    let dec_ref = jpeg_ref::decode(&write_baseline_jpeg(&ref_ds, &q1).unwrap()).unwrap();
    let psnr = psnr_rgb(&dec_ds.data, &dec_ref.data);
    assert!(
        psnr > 48.0,
        "DCT-domain downscale vs spatial 2x2 box filter PSNR too low: {psnr:.2} dB"
    );

    // 4. All-zero (gray 128) input downscales to exact all-zero output.
    let zero_src = Coeffs::zeroed(64, 64).unwrap();
    let zero_ds = downscale_2x(&zero_src, &q_in, &q_out).unwrap();
    assert_eq!(zero_ds.coeffs, Coeffs::zeroed(32, 32).unwrap());

    // 5. Non-multiple-of-32 dimensions are rejected.
    let odd_mcu = Coeffs::zeroed(48, 32).unwrap();
    assert!(matches!(
        downscale_2x(&odd_mcu, &q_in, &q_out),
        Err(JpegCoreError::InvalidDimensions { .. })
    ));
}

#[test]
fn baseline_jpeg_writer_roundtrip_and_float_decode_agreement() {
    let width = 128usize;
    let height = 96usize;
    let rgb = make_synthetic_image(width, height, 0x0102_0304);

    for quality in [50u8, 75, 95, 100] {
        let qt = QuantTables::from_quality(quality).unwrap();
        let coeffs = encode_coeffs(&rgb, width, height, &qt).unwrap();

        for restart_interval in [0u16, 7] {
            let jpeg_bytes =
                write_baseline_jpeg_with_restart(&coeffs, &qt, restart_interval).unwrap();
            let parsed = ref_parse::parse_jpeg(&jpeg_bytes).unwrap();
            assert!(parsed.saw_jfif);
            assert!(parsed.is_pure_annex_k());
            assert_eq!(parsed.trailing_bytes, 0);
            assert_eq!(parsed.sof.sampling, Sampling::Yuv420);
            assert_eq!(parsed.sof.width as usize, width);
            assert_eq!(parsed.sof.height as usize, height);
            assert_eq!(parsed.restart_interval, restart_interval);
            assert_eq!(parsed.dqt[0].as_ref().unwrap().values_zigzag, qt.luma_zigzag());
            assert_eq!(
                parsed.dqt[1].as_ref().unwrap().values_zigzag,
                qt.chroma_zigzag()
            );

            // Entropy round-trip: exact same quantized coefficients.
            let decoded = ref_entropy::decode_ecs(&jpeg_bytes, &parsed).unwrap();
            let rt_coeffs = Coeffs::from_zigzag_blocks(width, height, &decoded.blocks).unwrap();
            assert_eq!(rt_coeffs, coeffs);
        }
    }

    // Compare jpeg-ref decoded pixels (Replicate) against a straightforward float IDCT + YCbCr->RGB.
    let qt75 = QuantTables::from_quality(75).unwrap();
    let coeffs = encode_coeffs(&rgb, width, height, &qt75).unwrap();
    let jpeg_bytes = write_baseline_jpeg(&coeffs, &qt75).unwrap();
    let dec = jpeg_ref::decode_with_options(&jpeg_bytes, UpsampleMode::Replicate).unwrap();
    let float_dec = decode_coeffs_f64_replicate(&coeffs, &qt75);

    let mut max_diff = 0u8;
    for (&a, &b) in dec.data.iter().zip(float_dec.iter()) {
        max_diff = max_diff.max(a.abs_diff(b));
    }
    assert!(
        max_diff <= 3,
        "jpeg-ref vs float reference decode differed by {max_diff} > 3"
    );

    // Reject baseline out-of-range AC coefficient (|ac| > 1023) and DC diff (|diff| > 2047).
    let mut bad_ac = Coeffs::zeroed(16, 16).unwrap();
    bad_ac.blocks[0][1] = 1024;
    assert!(matches!(
        write_baseline_jpeg(&bad_ac, &qt75),
        Err(JpegCoreError::CoeffOutOfRange { .. })
    ));

    let mut bad_dc = Coeffs::zeroed(32, 16).unwrap();
    bad_dc.blocks[0][0] = -1500;
    bad_dc.blocks[1][0] = 1500; // diff = 3000 > 2047
    assert!(matches!(
        write_baseline_jpeg(&bad_dc, &qt75),
        Err(JpegCoreError::CoeffOutOfRange { .. })
    ));
}

/// Straightforward floating-point 4:2:0 IDCT + replicate upsample + BT.601 YCbCr -> RGB.
fn decode_coeffs_f64_replicate(coeffs: &Coeffs, qt: &QuantTables) -> Vec<u8> {
    let mut c = [[0.0_f64; 8]; 8];
    let inv_sqrt8 = 1.0_f64 / 8.0_f64.sqrt();
    for r in 0..8 {
        c[0][r] = inv_sqrt8;
    }
    for u in 1..8 {
        for r in 0..8 {
            c[u][r] = 0.5_f64 * (((2 * r + 1) * u) as f64 * PI / 16.0_f64).cos();
        }
    }

    let idct_2d = |blk: &[i16; 64], qtab: &[u16; 64]| -> [f64; 64] {
        let mut deq = [0.0_f64; 64];
        for f in 0..64 {
            deq[f] = f64::from(blk[f]) * f64::from(qtab[f]);
        }
        let mut tmp = [0.0_f64; 64];
        for r in 0..8 {
            for v in 0..8 {
                let mut sum = 0.0_f64;
                for u in 0..8 {
                    sum += c[u][r] * deq[u * 8 + v];
                }
                tmp[r * 8 + v] = sum;
            }
        }
        let mut out = [0.0_f64; 64];
        for r in 0..8 {
            for col in 0..8 {
                let mut sum = 0.0_f64;
                for v in 0..8 {
                    sum += tmp[r * 8 + v] * c[v][col];
                }
                out[r * 8 + col] = (sum + 128.0_f64).round().clamp(0.0, 255.0);
            }
        }
        out
    };

    let mut rgb = vec![0u8; coeffs.width * coeffs.height * 3];
    for mr in 0..coeffs.mcu_rows {
        for mc in 0..coeffs.mcu_cols {
            let mcu = coeffs.mcu(mr, mc);
            let mut y_blks = [[0.0_f64; 64]; 4];
            for b in 0..4 {
                y_blks[b] = idct_2d(&mcu[b], &qt.luma);
            }
            let cb_blk = idct_2d(&mcu[4], &qt.chroma);
            let cr_blk = idct_2d(&mcu[5], &qt.chroma);

            for dy in 0..16 {
                let py = mr * 16 + dy;
                for dx in 0..16 {
                    let px = mc * 16 + dx;
                    let yb = (dy / 8) * 2 + (dx / 8);
                    let yv = y_blks[yb][(dy % 8) * 8 + (dx % 8)];
                    let cbv = cb_blk[(dy / 2) * 8 + (dx / 2)] - 128.0_f64;
                    let crv = cr_blk[(dy / 2) * 8 + (dx / 2)] - 128.0_f64;

                    let r = (yv + 1.402_f64 * crv).round().clamp(0.0, 255.0) as u8;
                    let g = (yv - 0.344136286_f64 * cbv - 0.714136286_f64 * crv)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let b = (yv + 1.772_f64 * cbv).round().clamp(0.0, 255.0) as u8;

                    let idx = (py * coeffs.width + px) * 3;
                    rgb[idx] = r;
                    rgb[idx + 1] = g;
                    rgb[idx + 2] = b;
                }
            }
        }
    }
    rgb
}

/// Smooth natural-photo-like synthetic RGB image (multi-scale smooth gradients, radial blobs,
/// and gentle shading, no sharp chroma checkerboards).
fn make_smooth_image(width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let yf = (y as f64) / (height as f64);
        for x in 0..width {
            let xf = (x as f64) / (width as f64);
            let dx = xf - 0.35;
            let dy = yf - 0.45;
            let blob = (-18.0 * (dx * dx + dy * dy)).exp();
            let r = 90.0 + 85.0 * xf + 55.0 * blob + 18.0 * (2.0 * PI * (2.0 * xf + yf)).sin();
            let g = 105.0 + 70.0 * yf + 35.0 * blob + 15.0 * (2.0 * PI * (xf - 2.0 * yf)).cos();
            let b = 135.0 - 60.0 * xf + 40.0 * (1.0 - yf) + 12.0 * (2.0 * PI * 3.0 * yf).sin();
            let idx = (y * width + x) * 3;
            rgb[idx] = r.round().clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

#[test]
fn fidelity_psnr_and_coeff_diff_across_scales() {
    let width = 256usize;
    let height = 256usize;
    let textured = make_synthetic_image(width, height, 0x2026_0075);
    let smooth = make_smooth_image(width, height);
    let mut rng = SplitMix64::new(0x9999_8888_7777_6666);
    let noise: Vec<u8> = (0..width * height * 3).map(|_| rng.next_u8()).collect();

    let qt75 = QuantTables::from_quality(75).unwrap();

    for (label, rgb) in [
        ("textured", &textured),
        ("smooth", &smooth),
        ("noise", &noise),
    ] {
        let ref_coeffs = encode_coeffs_f64(rgb, width, height, &qt75).unwrap();
        let ref_jpeg = write_baseline_jpeg(&ref_coeffs, &qt75).unwrap();
        let ref_dec = jpeg_ref::decode(&ref_jpeg).unwrap();
        let psnr_ref = psnr_rgb(rgb, &ref_dec.data);
        let total_coeffs = (ref_coeffs.blocks.len() * 64) as f64;

        println!("\n=== Fidelity Report ({label}, 256x256, Q=75) ===");
        println!("Float reference PSNR: {psnr_ref:.4} dB");
        for k in [8u32, 10, 12, 14, 16] {
            let op = McuOperator::new(k).unwrap();
            let coeffs = op.encode_coeffs(rgb, width, height, &qt75).unwrap();
            let jpeg = write_baseline_jpeg(&coeffs, &qt75).unwrap();
            let dec = jpeg_ref::decode(&jpeg).unwrap();
            let psnr_int = psnr_rgb(rgb, &dec.data);

            let mut diff_count = 0usize;
            let mut max_coeff_diff = 0i32;
            for (a, b) in coeffs.blocks.iter().zip(ref_coeffs.blocks.iter()) {
                for f in 0..64 {
                    let d = (i32::from(a[f]) - i32::from(b[f])).abs();
                    if d > 0 {
                        diff_count += 1;
                        max_coeff_diff = max_coeff_diff.max(d);
                    }
                }
            }
            let share = (diff_count as f64) / total_coeffs;
            println!(
                "k={k:2}: max|M|={:5}, max|Mw+S|(Q75)={:10}, max|Mw+S|(worst)={:10}, \
                 PSNR={psnr_int:.4} dB (delta={:+.5} dB), coeff_diff={diff_count}/{total_coeffs:.0} ({:.4}%), max_diff={max_coeff_diff}",
                op.max_abs_entry(),
                op.max_abs_output_with_qtables(&qt75),
                op.max_abs_output_worst_case(),
                psnr_int - psnr_ref,
                share * 100.0
            );

            if k == 16 {
                assert!(
                    (psnr_int - psnr_ref).abs() < 0.1,
                    "{label} k=16 PSNR delta {:.4} dB exceeded 0.1 dB",
                    (psnr_int - psnr_ref).abs()
                );
                assert!(max_coeff_diff <= 1);
            }
        }
    }

    // Print DC weight sum exactness across k in {8, 10, 12, 14, 16}.
    println!("\n=== DC Weight Sum Exactness ===");
    for k in [8u32, 10, 12, 14, 16] {
        let op = McuOperator::new(k).unwrap();
        let y_dc_pix: i64 = (0..3).map(|ch| i64::from(op.entry(0, ch))).sum();
        let cb_dc_pix: i64 = (0..3).map(|ch| i64::from(op.entry(256, ch))).sum();
        let cr_dc_pix: i64 = (0..3).map(|ch| i64::from(op.entry(320, ch))).sum();
        let target_y = (op.scale() / 8) as i64;
        println!(
            "k={k:2}: Y_dc_pixel_sum={y_dc_pix} (target {target_y}, err={}), Cb_dc_pixel_sum={cb_dc_pix}, Cr_dc_pixel_sum={cr_dc_pix}, max_row_l1={}",
            y_dc_pix - target_y,
            op.max_row_l1()
        );
    }

    // Print plane counts per quality and DownscaleOperator bounds for documentation.
    println!("\n=== Plane Counts per Quality ===");
    for quality in [50u8, 75, 85, 90, 95, 98, 100] {
        let qt = QuantTables::from_quality(quality).unwrap();
        let mut cols = Vec::new();
        for k in [8u32, 12, 16] {
            let k_scale = 1u64 << k;
            let (common_l, _) = mcu_plane_weights(k_scale, &qt).unwrap();
            let active_sum: usize = (0..MCU_COEFFS)
                .map(|f| plane_count(k_scale * u64::from(qt.for_mcu_coeff(f))).unwrap())
                .sum();
            let avg_l = (active_sum as f64) / (MCU_COEFFS as f64);
            cols.push(format!("k={k}:L={common_l}(avg {avg_l:.2})"));
        }
        let req_l = plane_count(u64::from(qt.max_entry())).unwrap();
        println!(
            "Q={quality:3} (minQ={:2}, maxQ={:3}): {} | requant L={req_l}",
            qt.min_entry(),
            qt.max_entry(),
            cols.join(" | ")
        );
    }

    println!("\n=== DownscaleOperator Bounds ===");
    for k in [8u32, 12, 16] {
        let ds = DownscaleOperator::new(k).unwrap();
        println!(
            "k={k:2}: max|R_int|={}, max_row_l1={}",
            ds.max_abs_entry(),
            ds.max_row_l1()
        );
    }
}
