use zkd_engine::xof::Shake256;
use std::{io, path::Path};
use zkd_bayer::BayerFrame;
use zkd_dng_core::{CfaPhase, DevDescriptor, SiteKind};
use zkd_engine::bayer_signer::{BayerCaptureMeta, CfaPhase as CameraCfaPhase};

pub struct Input {
    pub frame: BayerFrame,
    pub meta: BayerCaptureMeta,
}

impl Input {
    pub fn read(path: &str) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let frame = BayerFrame::read(bytes.as_slice())?;
        if frame.bits != 14 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the chain prover currently supports only 14-bit Bayer frames"));
        }
        if frame.width < 32 || frame.height < 32 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Bayer dimensions must be even and at least 32 for the chain edits"));
        }
        let meta = BayerCaptureMeta {
            cfa: CameraCfaPhase::from_u8(frame.cfa as u8).unwrap(),
            bits: frame.bits, black: frame.black, white: frame.white,
            as_shot_neutral: frame.as_shot_neutral,
            color_matrix: frame.color_matrix.map(|value| if value == 0.0 { 0.0 } else { value }),
        };
        let name = Path::new(path).file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "zkdb path has no file name"))?.to_string_lossy();
        let mut xof = Shake256::new();
        xof.absorb(&bytes);
        let mut digest = [0u8; 32];
        xof.squeeze(&mut digest);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        println!("input zkdb={name} shake256={hex}");
        Ok(Self { frame, meta })
    }

    pub fn apply(&self, desc: &mut DevDescriptor) -> Result<(), &'static str> {
        let frame = &self.frame;
        desc.cfa = CfaPhase::from_u8(frame.cfa as u8).unwrap();
        desc.bits = frame.bits;
        desc.black = frame.black;
        desc.white = frame.white;
        for pos in 0..4 {
            let channel = match desc.cfa.site_at_pos(pos) { SiteKind::R => 0, SiteKind::Gr | SiteKind::Gb => 1, SiteKind::B => 2 };
            let value = ((1u64 << desc.wb_shift) as f64 / frame.as_shot_neutral[channel]).round();
            if !value.is_finite() || value < 1.0 || value > u32::MAX as f64 { return Err("white balance cannot be represented in the descriptor"); }
            desc.wb_gains[pos] = value as u32;
        }
        for row in 0..3 {
            for col in 0..3 {
                let value = (frame.color_matrix[3 * row + col] * (1u64 << desc.matrix_shift) as f64).round();
                if !value.is_finite() || value < i32::MIN as f64 || value > i32::MAX as f64 { return Err("color matrix cannot be represented in the descriptor"); }
                desc.color_matrix[row][col] = value as i32;
            }
        }
        Ok(())
    }
}
