use zkd_dng_core::{CfaPhase, DevDescriptor, ToneParams, TonePoint, OUTPUT_BITS, TONE_POINT_MAX};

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
}

pub fn typical_daylight_descriptor(cfa: CfaPhase, kernel_shift: u8) -> DevDescriptor {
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
pub fn make_synthetic_frame(
    width: usize,
    height: usize,
    cfa: CfaPhase,
    bits: u8,
    seed: u64,
) -> Vec<u16> {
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
            let val = (black + raw_cam * range + noise)
                .round()
                .clamp(0.0, max_val) as u16;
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
