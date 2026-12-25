//! Fixed-point RGB -> YCbCr conversion matching libjpeg / libjpeg-turbo `jccolor.c`.
//!
//! Uses `SCALEBITS = 16`, `ONE_HALF = 1 << 15`, `CBCR_OFFSET = 128 << 16`, and the exact
//! lookup-table formulas from `rgb_ycc_start` and `rgb_ycc_convert` in `jccolor.c`:
//! - `Y  = ( 19595*R + 38470*G +  7471*B + 32768) >> 16`
//! - `Cb = (-11059*R - 21709*G + 32768*B + 8421375) >> 16`  (`8421375 = (128 << 16) + 32768 - 1`)
//! - `Cr = ( 32768*R - 27439*G -  5329*B + 8421375) >> 16`
//!
//! Every output channel lies strictly in `[0, 255]` for all `R, G, B in [0, 255]`, so no
//! post-shift clamping is needed.

pub const SCALEBITS: u32 = 16;
pub const ONE_HALF: i32 = 1 << (SCALEBITS - 1); // 32768
pub const CBCR_OFFSET: i32 = 128 << SCALEBITS; // 8388608

/// Fixed-point multipliers `floor(c * 2^16 + 0.5)` matching `jccolor.c`.
pub const FIX_0_29900: i32 = 19595;
pub const FIX_0_58700: i32 = 38470;
pub const FIX_0_11400: i32 = 7471;
pub const FIX_0_16874: i32 = 11059;
pub const FIX_0_33126: i32 = 21709;
pub const FIX_0_50000: i32 = 32768;
pub const FIX_0_41869: i32 = 27439;
pub const FIX_0_08131: i32 = 5329;

/// Precomputed lookup tables matching libjpeg's `rgb_ycc_start`.
#[derive(Debug, Clone)]
pub struct RgbYccTables {
    pub r_y: [i32; 256],
    pub g_y: [i32; 256],
    pub b_y: [i32; 256],
    pub r_cb: [i32; 256],
    pub g_cb: [i32; 256],
    pub b_cb: [i32; 256],
    pub r_cr: [i32; 256],
    pub g_cr: [i32; 256],
    pub b_cr: [i32; 256],
}

impl RgbYccTables {
    pub const fn new() -> Self {
        let mut r_y = [0i32; 256];
        let mut g_y = [0i32; 256];
        let mut b_y = [0i32; 256];
        let mut r_cb = [0i32; 256];
        let mut g_cb = [0i32; 256];
        let mut b_cb = [0i32; 256];
        let mut r_cr = [0i32; 256];
        let mut g_cr = [0i32; 256];
        let mut b_cr = [0i32; 256];

        let mut i = 0usize;
        while i < 256 {
            let x = i as i32;
            r_y[i] = FIX_0_29900 * x;
            g_y[i] = FIX_0_58700 * x;
            b_y[i] = FIX_0_11400 * x + ONE_HALF;
            r_cb[i] = (-FIX_0_16874) * x;
            g_cb[i] = (-FIX_0_33126) * x;
            // B_CB_OFF and R_CR_OFF share the exact same table in jccolor.c, with ONE_HALF - 1
            // so the maximum value (255 * 32768 + CBCR_OFFSET + 32767) >> 16 stays 255.
            b_cb[i] = FIX_0_50000 * x + CBCR_OFFSET + ONE_HALF - 1;
            r_cr[i] = FIX_0_50000 * x + CBCR_OFFSET + ONE_HALF - 1;
            g_cr[i] = (-FIX_0_41869) * x;
            b_cr[i] = (-FIX_0_08131) * x;
            i += 1;
        }

        Self {
            r_y,
            g_y,
            b_y,
            r_cb,
            g_cb,
            b_cb,
            r_cr,
            g_cr,
            b_cr,
        }
    }

    /// Convert a single `(r, g, b)` pixel to `[y, cb, cr]` using exact `jccolor.c` arithmetic.
    #[inline]
    pub fn rgb_to_ycc(&self, r: u8, g: u8, b: u8) -> [u8; 3] {
        let ri = r as usize;
        let gi = g as usize;
        let bi = b as usize;
        let y = ((self.r_y[ri] + self.g_y[gi] + self.b_y[bi]) >> SCALEBITS) as u8;
        let cb = ((self.r_cb[ri] + self.g_cb[gi] + self.b_cb[bi]) >> SCALEBITS) as u8;
        let cr = ((self.r_cr[ri] + self.g_cr[gi] + self.b_cr[bi]) >> SCALEBITS) as u8;
        [y, cb, cr]
    }
}

impl Default for RgbYccTables {
    fn default() -> Self {
        Self::new()
    }
}

/// Convert interleaved RGB bytes (`len == 3 * width * height`) into separate `Y`, `Cb`, `Cr` planes.
pub fn rgb_to_ycc_planes(rgb: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(rgb.len() % 3, 0);
    let n = rgb.len() / 3;
    let tables = RgbYccTables::new();
    let mut y = vec![0u8; n];
    let mut cb = vec![0u8; n];
    let mut cr = vec![0u8; n];

    for i in 0..n {
        let src = i * 3;
        let [yv, cbv, crv] = tables.rgb_to_ycc(rgb[src], rgb[src + 1], rgb[src + 2]);
        y[i] = yv;
        cb[i] = cbv;
        cr[i] = crv;
    }

    (y, cb, cr)
}
