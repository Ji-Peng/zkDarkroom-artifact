//! Fixed-point YCbCr -> RGB conversion matching libjpeg / libjpeg-turbo `jdcolor.c`.
//!
//! Uses `SCALEBITS = 16`, `ONE_HALF = 1 << 15`, and the exact lookup-table formulas from
//! `build_ycc_rgb_table` and `ycc_rgb_convert` in `jdcolor.c`:
//! - `FIX(1.40200) = 91881`
//! - `FIX(1.77200) = 116130`
//! - `FIX(0.71414) = 46802`
//! - `FIX(0.34414) = 22554`

pub const SCALEBITS: u32 = 16;
pub const ONE_HALF: i32 = 1 << (SCALEBITS - 1); // 32768

/// Fixed-point multipliers `floor(c * 2^16 + 0.5)` matching `jdcolor.c`.
pub const FIX_1_40200: i32 = 91881;
pub const FIX_1_77200: i32 = 116130;
pub const FIX_0_71414: i32 = 46802;
pub const FIX_0_34414: i32 = 22554;

/// Precomputed lookup tables matching libjpeg's `build_ycc_rgb_table`.
#[derive(Debug, Clone)]
pub struct YccRgbTables {
    /// `Cr_r_tab[cr] = (FIX(1.40200) * (cr - 128) + ONE_HALF) >> 16`
    pub cr_r: [i32; 256],
    /// `Cb_b_tab[cb] = (FIX(1.77200) * (cb - 128) + ONE_HALF) >> 16`
    pub cb_b: [i32; 256],
    /// `Cr_g_tab[cr] = (-FIX(0.71414)) * (cr - 128)` (unshifted, 16 fractional bits)
    pub cr_g: [i32; 256],
    /// `Cb_g_tab[cb] = (-FIX(0.34414)) * (cb - 128) + ONE_HALF` (unshifted, includes rounding bias)
    pub cb_g: [i32; 256],
}

impl YccRgbTables {
    pub const fn new() -> Self {
        let mut cr_r = [0i32; 256];
        let mut cb_b = [0i32; 256];
        let mut cr_g = [0i32; 256];
        let mut cb_g = [0i32; 256];

        let mut i = 0usize;
        while i < 256 {
            let x = (i as i32) - 128;
            cr_r[i] = (FIX_1_40200 * x + ONE_HALF) >> SCALEBITS;
            cb_b[i] = (FIX_1_77200 * x + ONE_HALF) >> SCALEBITS;
            cr_g[i] = (-FIX_0_71414) * x;
            cb_g[i] = (-FIX_0_34414) * x + ONE_HALF;
            i += 1;
        }

        Self {
            cr_r,
            cb_b,
            cr_g,
            cb_g,
        }
    }

    /// Convert a single `(y, cb, cr)` pixel to `(r, g, b)` using exact `jdcolor.c` arithmetic.
    #[inline]
    pub fn ycc_to_rgb(&self, y: u8, cb: u8, cr: u8) -> [u8; 3] {
        let y_i = y as i32;
        let r = (y_i + self.cr_r[cr as usize]).clamp(0, 255) as u8;
        let g = (y_i + ((self.cb_g[cb as usize] + self.cr_g[cr as usize]) >> SCALEBITS))
            .clamp(0, 255) as u8;
        let b = (y_i + self.cb_b[cb as usize]).clamp(0, 255) as u8;
        [r, g, b]
    }
}

impl Default for YccRgbTables {
    fn default() -> Self {
        Self::new()
    }
}

/// Convert equal-sized `Y`, `Cb`, `Cr` planes into interleaved `RGB` bytes (`len == 3 * y.len()`).
pub fn ycc_planes_to_rgb(y: &[u8], cb: &[u8], cr: &[u8]) -> Vec<u8> {
    assert_eq!(y.len(), cb.len());
    assert_eq!(y.len(), cr.len());

    let tables = YccRgbTables::new();
    let mut rgb = vec![0u8; y.len() * 3];

    for i in 0..y.len() {
        let [r, g, b] = tables.ycc_to_rgb(y[i], cb[i], cr[i]);
        let dst = i * 3;
        rgb[dst] = r;
        rgb[dst + 1] = g;
        rgb[dst + 2] = b;
    }

    rgb
}

/// Expand a single grayscale luminance plane to interleaved RGB bytes (`[y, y, y]`).
pub fn grayscale_plane_to_rgb(y: &[u8]) -> Vec<u8> {
    let mut rgb = vec![0u8; y.len() * 3];
    for (i, &v) in y.iter().enumerate() {
        let dst = i * 3;
        rgb[dst] = v;
        rgb[dst + 1] = v;
        rgb[dst + 2] = v;
    }
    rgb
}
