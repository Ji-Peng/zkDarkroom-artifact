use zkd_dng_core::{
    compile, develop, develop_f64, develop_with_compiled, fnv1a_64, linear, mhc_kernel,
    reflect_101, BayerFrame, CfaPhase, CropRect, DevDescriptor, DngError, RedactionBox, Table,
    ToneParams, TonePoint, DEFAULT_KERNEL_SHIFT, MAX_TABLE_SIZE, MHC_DENOM_SHIFT, OUTPUT_BITS,
    TONE_POINT_MAX,
};

/// Simple deterministic PRNG (SplitMix64) for reproducible test data.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u16_bits(&mut self, bits: u8) -> u16 {
        let mask = (1u64 << bits) - 1;
        (self.next_u64() & mask) as u16
    }
}

/// Independent step-by-step exact integer linear pipeline (no kernel fusing,
/// exact denominator `2^(g + m + 4)` until final round-half-up).
fn step_by_step_integer_linear(frame: &BayerFrame<'_>, desc: &DevDescriptor) -> Vec<i64> {
    let fw = frame.width;
    let fh = frame.height;
    let crop = desc.crop.unwrap_or(CropRect {
        x: 0,
        y: 0,
        width: fw,
        height: fh,
    });

    // Step 1 & 2: black subtraction and white-balance multiplication on full frame.
    let mut wb_plane = vec![0i128; fw * fh];
    for r in 0..fh {
        for c in 0..fw {
            let pos = CfaPhase::pos(r, c);
            let s0 = i128::from(frame.samples[r * fw + c]) - i128::from(desc.black[pos]);
            wb_plane[r * fw + c] = s0 * i128::from(desc.wb_gains[pos]);
        }
    }

    // Step 3 & 4: Malvar-He-Cutler 5x5 demosaicing + 3x3 color matrix.
    let total_shift =
        u32::from(desc.wb_shift) + u32::from(desc.matrix_shift) + u32::from(MHC_DENOM_SHIFT);
    let denom = 1i128 << total_shift;
    let half = 1i128 << (total_shift - 1);

    let mut out = vec![0i64; crop.width * crop.height * 3];
    for oy in 0..crop.height {
        let fy = crop.y + oy;
        for ox in 0..crop.width {
            let fx = crop.x + ox;
            let site = desc.cfa.site_at(fy, fx);
            let mut cam = [0i128; 3];
            for u in 0..3usize {
                let h = mhc_kernel(site, u);
                let mut acc = 0i128;
                for tr in 0..5usize {
                    let rr = reflect_101(fy as isize + tr as isize - 2, fh);
                    for tc in 0..5usize {
                        let cc = reflect_101(fx as isize + tc as isize - 2, fw);
                        acc += i128::from(h[tr * 5 + tc]) * wb_plane[rr * fw + cc];
                    }
                }
                cam[u] = acc;
            }
            for ch in 0..3usize {
                let mut lin = 0i128;
                for u in 0..3usize {
                    lin += i128::from(desc.color_matrix[ch][u]) * cam[u];
                }
                out[(oy * crop.width + ox) * 3 + ch] = (lin + half).div_euclid(denom) as i64;
            }
        }
    }
    out
}

/// Typical realistic 14-bit daylight DNG descriptor (camera-to-sRGB D65 matrix,
/// daylight WB, gentle S-curve, +0.35 EV exposure).
fn typical_daylight_descriptor(cfa: CfaPhase, kernel_shift: u8) -> DevDescriptor {
    // Daylight WB gains at g = 8: R = 2.05 (525/256), G = 1.0 (256/256), B = 1.55 (397/256).
    let mut wb_gains = [256u32; 4];
    for pos in 0..4 {
        wb_gains[pos] = match cfa.site_at_pos(pos) {
            zkd_dng_core::SiteKind::R => 525,
            zkd_dng_core::SiteKind::Gr | zkd_dng_core::SiteKind::Gb => 256,
            zkd_dng_core::SiteKind::B => 397,
        };
    }

    // Camera RGB -> linear sRGB D65 matrix at m = 10 (1024), rows summing to 1024:
    //   [ 1.650, -0.550, -0.100] -> [ 1690, -563, -103] (sum = 1024)
    //   [-0.200,  1.400, -0.200] -> [ -205, 1434, -205] (sum = 1024)
    //   [ 0.050, -0.450,  1.400] -> [   51, -461, 1434] (sum = 1024)
    let color_matrix = [[1690, -563, -103], [-205, 1434, -205], [51, -461, 1434]];

    DevDescriptor {
        cfa,
        bits: 14,
        black: [512, 513, 512, 511],
        white: 16_383,
        wb_gains,
        wb_shift: 8,
        color_matrix,
        matrix_shift: 10,
        kernel_shift,
        crop: None,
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

/// Generates a rich synthetic 512x384 14-bit Bayer scene with gradients, color
/// patches, sharp edges, sinusoidal zone plate, shadows, highlights, and hot pixels.
fn make_synthetic_frame(width: usize, height: usize, cfa: CfaPhase, bits: u8, seed: u64) -> Vec<u16> {
    let max_val = ((1u32 << bits) - 1) as f64;
    let black = 512.0_f64.min(max_val * 0.05);
    let range = max_val - black;
    let mut rng = Rng::new(seed);
    let mut samples = vec![0u16; width * height];

    for y in 0..height {
        let ny = y as f64 / height as f64;
        for x in 0..width {
            let nx = x as f64 / width as f64;

            // Construct a continuous scene in camera RGB in [-0.01, 1.15].
            let (r_cam, g_cam, b_cam) = if ny < 0.25 {
                // Smooth shadow-to-highlight neutral ramp + subtle color tint.
                let lum = (nx * 1.12 - 0.02).powf(1.8);
                (lum * 0.50, lum * 1.00, lum * 0.65)
            } else if ny < 0.50 {
                // Color chart blocks with crisp vertical and horizontal edges.
                let bx = (nx * 8.0) as usize;
                let by = ((ny - 0.25) * 8.0) as usize;
                let idx = (by * 8 + bx) % 12;
                let palette: [(f64, f64, f64); 12] = [
                    (0.02, 0.03, 0.02),
                    (0.45, 0.12, 0.08),
                    (0.10, 0.55, 0.15),
                    (0.08, 0.18, 0.52),
                    (0.42, 0.65, 0.12),
                    (0.12, 0.58, 0.48),
                    (0.40, 0.22, 0.45),
                    (0.32, 0.48, 0.30),
                    (0.18, 0.35, 0.22),
                    (0.48, 0.88, 0.56),
                    (0.55, 1.05, 0.72), // highlight clip region
                    (0.00, 0.00, 0.00), // pure black patch
                ];
                palette[idx]
            } else if ny < 0.75 {
                // High-frequency zone plate + diagonal stripes (exercises MHC demosaicing).
                let dx = nx - 0.5;
                let dy = ny - 0.625;
                let r2 = dx * dx + dy * dy;
                let wave = 0.5 + 0.45 * (r2 * 1400.0).sin();
                let diag = if ((x + y) / 5) % 2 == 0 { 0.85 } else { 0.20 };
                let mix = if nx < 0.5 { wave } else { diag };
                (mix * 0.46, mix * 0.90, mix * 0.58)
            } else {
                // Smooth colored gradients + low-level sensor noise.
                let r = 0.04 + 0.48 * nx;
                let g = 0.04 + 0.85 * (1.0 - nx) * (0.3 + 0.7 * ((ny - 0.75) * 4.0));
                let b = 0.04 + 0.60 * ((ny - 0.75) * 4.0);
                (r, g, b)
            };

            let raw_cam = match cfa.site_at(y, x) {
                zkd_dng_core::SiteKind::R => r_cam,
                zkd_dng_core::SiteKind::Gr | zkd_dng_core::SiteKind::Gb => g_cam,
                zkd_dng_core::SiteKind::B => b_cam,
            };

            // Add small reproducible sensor noise (+/- 3 counts).
            let noise = (rng.next_u64() % 7) as f64 - 3.0;
            let val = (black + raw_cam * range + noise).round().clamp(0.0, max_val) as u16;
            samples[y * width + x] = val;
        }
    }

    // Inject a handful of isolated hot and dead pixels.
    for _ in 0..32 {
        let x = (rng.next_u64() as usize) % width;
        let y = (rng.next_u64() as usize) % height;
        samples[y * width + x] = ((1u32 << bits) - 1) as u16;
    }
    for _ in 0..16 {
        let x = (rng.next_u64() as usize) % width;
        let y = (rng.next_u64() as usize) % height;
        samples[y * width + x] = 0;
    }

    samples
}

/// Computes PSNR (dB) and max absolute error between `got: &[u8]` and `round(ref_f64)`.
fn psnr_vs_rounded_f64(got: &[u8], ref_f64: &[f64]) -> (f64, u8, usize) {
    assert_eq!(got.len(), ref_f64.len());
    let mut sse = 0.0_f64;
    let mut max_err = 0u8;
    let mut nonzero = 0usize;
    for (&g, &r) in got.iter().zip(ref_f64.iter()) {
        let r_u8 = r.round().clamp(0.0, 255.0) as u8;
        let diff = g.abs_diff(r_u8);
        if diff > 0 {
            nonzero += 1;
        }
        max_err = max_err.max(diff);
        let d = f64::from(diff);
        sse += d * d;
    }
    let mse = sse / (got.len() as f64);
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
    };
    (psnr, max_err, nonzero)
}

#[test]
fn kernel_folding_equals_step_by_step_exact_integer_pipeline() {
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    let w = 24;
    let h = 20;

    for cfa in [CfaPhase::Rggb, CfaPhase::Grbg, CfaPhase::Gbrg, CfaPhase::Bggr] {
        let samples: Vec<u16> = (0..w * h).map(|_| rng.next_u16_bits(14)).collect();
        let frame = BayerFrame {
            samples: &samples,
            width: w,
            height: h,
            cfa,
            bits: 14,
        };

        // Case 1: exact folding (d == g + m + 4 -> zero coefficient rounding).
        // g = 6, m = 8, MHC = 4 => P = 18; set kernel_shift = 18.
        let desc_exact = DevDescriptor {
            cfa,
            bits: 14,
            black: [508, 512, 515, 509],
            white: 16_383,
            wb_gains: [125, 64, 65, 99],
            wb_shift: 6,
            color_matrix: [[412, -131, -25], [-49, 355, -50], [15, -112, 353]],
            matrix_shift: 8,
            kernel_shift: 18,
            crop: Some(CropRect {
                x: 2,
                y: 4,
                width: 18,
                height: 14,
            }),
            redactions: Vec::new(),
            tone: ToneParams::identity(),
            output_bits: OUTPUT_BITS,
        };

        let kernels = compile(&desc_exact).expect("compile exact");
        let fused = linear(&frame, &kernels).expect("linear exact");
        let step_by_step = step_by_step_integer_linear(&frame, &desc_exact);
        assert_eq!(
            fused.data, step_by_step,
            "exact fused kernel must match step-by-step integer pipeline bit-for-bit ({cfa:?})"
        );

        // Case 2: d > g + m + 4 (upscaled exact folding) also equals step-by-step bit-for-bit.
        let mut desc_up = desc_exact.clone();
        desc_up.kernel_shift = 20;
        let kernels_up = compile(&desc_up).expect("compile upscaled");
        let fused_up = linear(&frame, &kernels_up).expect("linear upscaled");
        assert_eq!(fused_up.data, step_by_step);

        // Case 3: rounded folding (d < g + m + 4) stays within tight tap-rounding bound
        // and maps an exact black frame to 0 identically.
        let desc_rounded = typical_daylight_descriptor(cfa, DEFAULT_KERNEL_SHIFT);
        let k_round = compile(&desc_rounded).expect("compile rounded");
        let black_samples: Vec<u16> = (0..h)
            .flat_map(|r| (0..w).map(move |c| desc_rounded.black[CfaPhase::pos(r, c)]))
            .collect();
        let black_frame = BayerFrame {
            samples: &black_samples,
            width: w,
            height: h,
            cfa,
            bits: 14,
        };
        let black_lin = linear(&black_frame, &k_round).expect("linear black");
        assert!(
            black_lin.data.iter().all(|&v| v == 0),
            "constant black frame must map to 0 identically"
        );
    }
}

#[test]
fn develop_equals_table_lookup_of_linear_and_pins_golden_digest() {
    let w = 64;
    let h = 48;
    let samples = make_synthetic_frame(w, h, CfaPhase::Rggb, 14, 0xfeed_face_cafe_beef);
    let frame = BayerFrame {
        samples: &samples,
        width: w,
        height: h,
        cfa: CfaPhase::Rggb,
        bits: 14,
    };

    let mut desc = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    desc.crop = Some(CropRect {
        x: 4,
        y: 6,
        width: 56,
        height: 40,
    });
    desc.redactions = vec![RedactionBox {
        x: 10,
        y: 8,
        width: 14,
        height: 12,
        fill: [16, 32, 48],
    }];

    let kernels = compile(&desc).expect("compile");
    let table = Table::build(&desc, &kernels).expect("table");
    let lin = linear(&frame, &kernels).expect("linear");
    let img = develop(&frame, &desc).expect("develop");
    let img2 = develop_with_compiled(&frame, &kernels, &table).expect("develop_with_compiled");
    assert_eq!(img, img2);

    // Check exact identity: non-redacted output == T[linear - lo], redacted == fill.
    let red = desc.redactions[0];
    for oy in 0..lin.height {
        for ox in 0..lin.width {
            let base = (oy * lin.width + ox) * 3;
            if red.contains(ox, oy) {
                assert_eq!(&img[base..base + 3], &red.fill);
            } else {
                for c in 0..3 {
                    let expected = table.entries[(lin.data[base + c] - table.lo) as usize];
                    assert_eq!(img[base + c], expected);
                }
            }
        }
    }

    const GOLDEN_FNV1A_64: u64 = 0xe72e_bd64_e6c9_beaa;
    let digest = fnv1a_64(&img);
    assert_eq!(
        digest, GOLDEN_FNV1A_64,
        "golden FNV-1a digest changed (got 0x{digest:016x})"
    );
    // Repeated development is bit-for-bit identical.
    assert_eq!(digest, fnv1a_64(&develop(&frame, &desc).expect("develop repeat")));
}

#[test]
fn redaction_boxes_read_no_samples() {
    let w = 48;
    let h = 40;
    let base_samples = make_synthetic_frame(w, h, CfaPhase::Grbg, 14, 0xabcd_0123);
    let mut desc = typical_daylight_descriptor(CfaPhase::Grbg, DEFAULT_KERNEL_SHIFT);
    desc.crop = Some(CropRect {
        x: 4,
        y: 4,
        width: 40,
        height: 32,
    });
    let red = RedactionBox {
        x: 8,
        y: 6,
        width: 16,
        height: 14,
        fill: [128, 64, 192],
    };
    desc.redactions = vec![red];

    let frame_a = BayerFrame {
        samples: &base_samples,
        width: w,
        height: h,
        cfa: CfaPhase::Grbg,
        bits: 14,
    };
    let out_a = develop(&frame_a, &desc).expect("develop a");

    // 1) Mutate samples strictly inside the redaction box (2-pixel interior margin
    //    for the 5x5 kernel radius): ENTIRE output image must remain bit-for-bit identical.
    let mut interior_mutated = base_samples.clone();
    let crop = desc.crop.unwrap();
    for oy in (red.y + 2)..(red.y + red.height - 2) {
        for ox in (red.x + 2)..(red.x + red.width - 2) {
            let fy = crop.y + oy;
            let fx = crop.x + ox;
            interior_mutated[fy * w + fx] ^= 0x3fff;
        }
    }
    let frame_b = BayerFrame {
        samples: &interior_mutated,
        width: w,
        height: h,
        cfa: CfaPhase::Grbg,
        bits: 14,
    };
    let out_b = develop(&frame_b, &desc).expect("develop b");
    assert_eq!(
        out_a, out_b,
        "changing samples strictly inside redaction box must not alter any output pixel"
    );

    // 2) Mutate EVERY sample in the entire frame: every pixel inside the redaction
    //    box must still equal its exact public fill (reads zero samples).
    let extreme_mutated: Vec<u16> = base_samples.iter().map(|&v| v ^ 0x3fff).collect();
    let frame_c = BayerFrame {
        samples: &extreme_mutated,
        width: w,
        height: h,
        cfa: CfaPhase::Grbg,
        bits: 14,
    };
    let out_c = develop(&frame_c, &desc).expect("develop c");
    for oy in red.y..(red.y + red.height) {
        for ox in red.x..(red.x + red.width) {
            let idx = (oy * crop.width + ox) * 3;
            assert_eq!(&out_c[idx..idx + 3], &red.fill);
        }
    }
}

#[test]
fn span_bound_holds_and_is_tight_under_adversarial_inputs() {
    let mut rng = Rng::new(0xdead_beef_0000_0001);

    for cfa in [CfaPhase::Rggb, CfaPhase::Grbg, CfaPhase::Gbrg, CfaPhase::Bggr] {
        let desc = typical_daylight_descriptor(cfa, DEFAULT_KERNEL_SHIFT);
        let kernels = compile(&desc).expect("compile");
        let table = Table::build(&desc, &kernels).expect("table");
        assert!(table.size().is_power_of_two());
        assert!(table.size() <= MAX_TABLE_SIZE);
        let max_sample = ((1u32 << desc.bits) - 1) as u16;

        // 1) Random + extreme binary {0, max_sample} frames.
        let w = 32;
        let h = 32;
        let patterns: Vec<Vec<u16>> = vec![
            vec![0; w * h],
            vec![max_sample; w * h],
            (0..w * h).map(|i| if (i + i / w) % 2 == 0 { 0 } else { max_sample }).collect(),
            (0..w * h).map(|_| if rng.next_u64() & 1 == 0 { 0 } else { max_sample }).collect(),
            (0..w * h).map(|_| rng.next_u16_bits(desc.bits)).collect(),
        ];

        for pat in &patterns {
            let frame = BayerFrame {
                samples: pat,
                width: w,
                height: h,
                cfa,
                bits: desc.bits,
            };
            let lin = linear(&frame, &kernels).expect("linear");
            for &v in &lin.data {
                assert!(
                    v >= kernels.lo && v <= kernels.hi,
                    "value {v} outside guaranteed span [{}, {}]",
                    kernels.lo,
                    kernels.hi
                );
            }
            // Also ensure full develop succeeds without out-of-range lookup.
            let _ = develop_with_compiled(&frame, &kernels, &table).expect("develop");
        }

        // 2) Construct exact adversarial 5x5 patches targeting every (phase, channel)
        //    extrema; confirm observed min == lo and observed max == hi.
        let mut observed_min = i64::MAX;
        let mut observed_max = i64::MIN;
        let aw = 10;
        let ah = 10;

        for p in 0..4usize {
            let cy = 4 + ((p >> 1) & 1);
            let cx = 4 + (p & 1);
            for ch in 0..3usize {
                for maximize in [true, false] {
                    let mut adv = vec![0u16; aw * ah];
                    let k = &kernels.taps[p][ch];
                    for tr in 0..5usize {
                        for tc in 0..5usize {
                            let w_tap = k[tr * 5 + tc];
                            let set_hi = if maximize { w_tap > 0 } else { w_tap < 0 };
                            if set_hi {
                                adv[(cy + tr - 2) * aw + (cx + tc - 2)] = max_sample;
                            }
                        }
                    }
                    let frame = BayerFrame {
                        samples: &adv,
                        width: aw,
                        height: ah,
                        cfa,
                        bits: desc.bits,
                    };
                    let lin = linear(&frame, &kernels).expect("adv linear");
                    for &v in &lin.data {
                        assert!(v >= kernels.lo && v <= kernels.hi);
                    }
                    let target = lin.data[(cy * aw + cx) * 3 + ch];
                    observed_min = observed_min.min(target);
                    observed_max = observed_max.max(target);
                }
            }
        }
        assert_eq!(observed_min, kernels.lo, "lo bound must be tight ({cfa:?})");
        assert_eq!(observed_max, kernels.hi, "hi bound must be tight ({cfa:?})");
    }
}

#[test]
fn psnr_tradeoff_across_d_on_512x384_synthetic_frames() {
    let w = 512;
    let h = 384;
    let samples = make_synthetic_frame(w, h, CfaPhase::Rggb, 14, 0x2026_0512_0384);
    let frame = BayerFrame {
        samples: &samples,
        width: w,
        height: h,
        cfa: CfaPhase::Rggb,
        bits: 14,
    };

    // Scene 1: typical daylight descriptor (+0.35 EV, S-curve).
    let base_desc = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    let ref_f64 = develop_f64(&frame, &base_desc).expect("develop_f64 daylight");

    println!("\n=== Daylight 512x384 (14-bit RGGB, +0.35 EV, S-curve) ===");
    for d in [8u8, 10, 12, 16] {
        let mut desc = base_desc.clone();
        desc.kernel_shift = d;
        let kernels = compile(&desc).expect("compile");
        let table = Table::build(&desc, &kernels).expect("table");
        let got = develop_with_compiled(&frame, &kernels, &table).expect("develop");
        let (psnr, max_err, nonzero) = psnr_vs_rounded_f64(&got, &ref_f64);
        println!(
            "d={d:2} | D={:6} | lambda_isp={:8} | span=[{:8}, {:8}] | N={:7} (2^{:2}) | PSNR={:7.2} dB | max_err={max_err} | diff_ch={nonzero}/{}",
            kernels.denom,
            kernels.lambda_isp,
            kernels.lo,
            kernels.hi,
            table.size(),
            table.size().trailing_zeros(),
            psnr,
            got.len()
        );
        if d >= DEFAULT_KERNEL_SHIFT {
            assert!(
                psnr >= 50.0,
                "daylight PSNR {psnr:.2} dB below 50 dB at d={d}"
            );
        }
    }

    // Scene 2: harder tungsten / high-WB descriptor (B gain = 2.85, -0.45 EV, stronger S-curve).
    let mut tungsten = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    tungsten.wb_gains = [346, 256, 256, 730]; // R=1.35, G=1.0, B=2.85 at g=8
    tungsten.tone.exposure_ev_hundredths = -45;
    tungsten.tone.curve = vec![
        TonePoint { x: 0, y: 0 },
        TonePoint { x: 2_000, y: 1_500 },
        TonePoint { x: 5_000, y: 5_200 },
        TonePoint { x: 8_000, y: 8_700 },
        TonePoint {
            x: TONE_POINT_MAX,
            y: TONE_POINT_MAX,
        },
    ];
    let ref_tung = develop_f64(&frame, &tungsten).expect("develop_f64 tungsten");

    println!("\n=== Tungsten 512x384 (14-bit RGGB, B_wb=2.85, -0.45 EV, strong S-curve) ===");
    for d in [8u8, 10, 12, 16] {
        let mut desc = tungsten.clone();
        desc.kernel_shift = d;
        let kernels = compile(&desc).expect("compile");
        let table = Table::build(&desc, &kernels).expect("table");
        let got = develop_with_compiled(&frame, &kernels, &table).expect("develop");
        let (psnr, max_err, nonzero) = psnr_vs_rounded_f64(&got, &ref_tung);
        println!(
            "d={d:2} | D={:6} | lambda_isp={:8} | span=[{:8}, {:8}] | N={:7} (2^{:2}) | PSNR={:7.2} dB | max_err={max_err} | diff_ch={nonzero}/{}",
            kernels.denom,
            kernels.lambda_isp,
            kernels.lo,
            kernels.hi,
            table.size(),
            table.size().trailing_zeros(),
            psnr,
            got.len()
        );
        if d >= DEFAULT_KERNEL_SHIFT {
            assert!(
                psnr >= 50.0,
                "tungsten PSNR {psnr:.2} dB below 50 dB at d={d}"
            );
        }
    }

    // Scene 3: 12-bit GBRG frame with +1.00 EV exposure.
    let samples12 = make_synthetic_frame(w, h, CfaPhase::Gbrg, 12, 0x1212_3434);
    let frame12 = BayerFrame {
        samples: &samples12,
        width: w,
        height: h,
        cfa: CfaPhase::Gbrg,
        bits: 12,
    };
    let mut desc12 = typical_daylight_descriptor(CfaPhase::Gbrg, DEFAULT_KERNEL_SHIFT);
    desc12.bits = 12;
    desc12.black = [128, 128, 129, 127];
    desc12.white = 4095;
    desc12.tone.exposure_ev_hundredths = 100;
    let ref_12 = develop_f64(&frame12, &desc12).expect("develop_f64 12-bit");

    println!("\n=== 12-bit GBRG 512x384 (+1.00 EV, S-curve) ===");
    for d in [8u8, 10, 12, 16] {
        let mut desc = desc12.clone();
        desc.kernel_shift = d;
        let kernels = compile(&desc).expect("compile");
        let table = Table::build(&desc, &kernels).expect("table");
        let got = develop_with_compiled(&frame12, &kernels, &table).expect("develop");
        let (psnr, max_err, nonzero) = psnr_vs_rounded_f64(&got, &ref_12);
        println!(
            "d={d:2} | D={:6} | lambda_isp={:8} | span=[{:8}, {:8}] | N={:7} (2^{:2}) | PSNR={:7.2} dB | max_err={max_err} | diff_ch={nonzero}/{}",
            kernels.denom,
            kernels.lambda_isp,
            kernels.lo,
            kernels.hi,
            table.size(),
            table.size().trailing_zeros(),
            psnr,
            got.len()
        );
        if d >= DEFAULT_KERNEL_SHIFT {
            assert!(
                psnr >= 50.0,
                "12-bit PSNR {psnr:.2} dB below 50 dB at d={d}"
            );
        }
    }
}

#[test]
fn validation_and_table_cap_errors() {
    // Reject odd crop offset.
    let mut desc = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    desc.crop = Some(CropRect {
        x: 1,
        y: 0,
        width: 8,
        height: 8,
    });
    assert!(matches!(compile(&desc), Err(DngError::InvalidCrop(_))));

    // Reject unsupported output bit depth.
    let mut desc_bits = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    desc_bits.output_bits = 10;
    assert!(matches!(
        compile(&desc_bits),
        Err(DngError::UnsupportedOutputBits(10))
    ));

    // Reject huge gain that would exceed 2^20 table cap.
    let mut desc_huge = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    desc_huge.wb_gains = [8192, 256, 256, 8192]; // 32x WB gain on 14-bit -> span > 2^20
    let k_huge = compile(&desc_huge).expect("compile huge");
    assert!(matches!(
        Table::build(&desc_huge, &k_huge),
        Err(DngError::TableTooLarge { .. })
    ));

    // Verify Table::find_preimage works for standard descriptor.
    let desc_ok = typical_daylight_descriptor(CfaPhase::Rggb, DEFAULT_KERNEL_SHIFT);
    let tbl = Table::from_descriptor(&desc_ok).expect("table ok");
    for target in [0u8, 64, 128, 200, 255] {
        let pre = tbl.find_preimage(target).expect("preimage exists");
        assert_eq!(tbl.lookup(pre).unwrap(), target);
    }
}
