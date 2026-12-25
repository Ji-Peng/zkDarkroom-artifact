//! Validated Bayer frames and the ZKDB interchange format.
use std::io::{self, BufReader, BufWriter, Read, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cfa {
    Rggb = 0,
    Grbg = 1,
    Gbrg = 2,
    Bggr = 3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BayerFrame {
    pub cfa: Cfa,
    pub bits: u8,
    pub width: u32,
    pub height: u32,
    pub black: [u16; 4],
    pub white: u16,
    pub as_shot_neutral: [f64; 3],
    pub color_matrix: [f64; 9],
    pub data: Vec<u16>,
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
impl BayerFrame {
    pub fn validate(&self) -> io::Result<()> {
        if !matches!(self.bits, 12 | 14)
            || self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(2)
            || !self.height.is_multiple_of(2)
        {
            return Err(invalid("invalid bit depth or dimensions"));
        }
        let count = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| invalid("dimensions overflow"))?;
        let limit = 1u32 << self.bits;
        if self.data.len() != count
            || self.white == 0
            || u32::from(self.white) >= limit
            || self.black.iter().any(|&b| b >= self.white)
            || self.data.iter().any(|&v| u32::from(v) >= limit)
        {
            return Err(invalid("invalid sample count or levels"));
        }
        if self
            .as_shot_neutral
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
            || self.color_matrix.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid floating-point metadata"));
        }
        Ok(())
    }
    pub fn write(&self, out: impl Write) -> io::Result<()> {
        self.validate()?;
        let mut out = BufWriter::new(out);
        out.write_all(b"ZKDB")?;
        out.write_all(&1u16.to_le_bytes())?;
        out.write_all(&[self.cfa as u8, self.bits])?;
        for v in [self.width, self.height] {
            out.write_all(&v.to_le_bytes())?;
        }
        for v in self.black {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&self.white.to_le_bytes())?;
        out.write_all(&0u16.to_le_bytes())?;
        for v in self.as_shot_neutral.into_iter().chain(self.color_matrix) {
            out.write_all(&v.to_le_bytes())?;
        }
        for v in &self.data {
            out.write_all(&v.to_le_bytes())?;
        }
        out.flush()
    }
    pub fn read(input: impl Read) -> io::Result<Self> {
        let mut input = BufReader::new(input);
        let mut header = [0u8; 124];
        input.read_exact(&mut header)?;
        if &header[..4] != b"ZKDB"
            || u16::from_le_bytes([header[4], header[5]]) != 1
            || header[26..28] != [0, 0]
        {
            return Err(invalid("invalid header"));
        }
        let cfa = match header[6] {
            0 => Cfa::Rggb,
            1 => Cfa::Grbg,
            2 => Cfa::Gbrg,
            3 => Cfa::Bggr,
            _ => return Err(invalid("invalid CFA")),
        };
        let u16at = |i| u16::from_le_bytes([header[i], header[i + 1]]);
        let u32at = |i| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let f64at = |i| f64::from_le_bytes(header[i..i + 8].try_into().unwrap());
        let width = u32at(8);
        let height = u32at(12);
        if width == 0
            || height == 0
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || !matches!(header[7], 12 | 14)
        {
            return Err(invalid("invalid dimensions or bits"));
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| invalid("dimensions overflow"))?;
        // Read incrementally: a forged huge header must not force a huge allocation.
        let mut data = Vec::new();
        for _ in 0..count {
            let mut b = [0; 2];
            input.read_exact(&mut b)?;
            data.push(u16::from_le_bytes(b));
        }
        let mut extra = [0];
        if input.read(&mut extra)? != 0 {
            return Err(invalid("trailing data"));
        }
        let frame = Self {
            cfa,
            bits: header[7],
            width,
            height,
            black: std::array::from_fn(|i| u16at(16 + 2 * i)),
            white: u16at(24),
            as_shot_neutral: std::array::from_fn(|i| f64at(28 + 8 * i)),
            color_matrix: std::array::from_fn(|i| f64at(52 + 8 * i)),
            data,
        };
        frame.validate()?;
        Ok(frame)
    }
    /// Crop to even dimensions; odd offsets change the CFA phase and black-level order.
    pub fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> io::Result<Self> {
        self.validate()?;
        if width == 0
            || height == 0
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || x.checked_add(width).is_none_or(|n| n > self.width)
            || y.checked_add(height).is_none_or(|n| n > self.height)
        {
            return Err(invalid("invalid crop"));
        }
        let phase = (x as u8 & 1) | ((y as u8 & 1) << 1);
        let cfa = match self.cfa as u8 ^ phase {
            0 => Cfa::Rggb,
            1 => Cfa::Grbg,
            2 => Cfa::Gbrg,
            _ => Cfa::Bggr,
        };
        let black = std::array::from_fn(|i| self.black[i ^ usize::from(phase)]);
        let mut data = Vec::with_capacity(width as usize * height as usize);
        for row in y..y + height {
            let start = row as usize * self.width as usize + x as usize;
            data.extend_from_slice(&self.data[start..start + width as usize]);
        }
        Ok(Self {
            cfa,
            width,
            height,
            black,
            data,
            bits: self.bits,
            white: self.white,
            as_shot_neutral: self.as_shot_neutral,
            color_matrix: self.color_matrix,
        })
    }
    /// A deterministic 14-bit RGGB test image; see tools/corpus/synth.py.
    pub fn synthetic(width: u32, height: u32, seed: u64) -> io::Result<Self> {
        if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(invalid("invalid dimensions"));
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| invalid("dimensions overflow"))?;
        let mut state = seed;
        let mut data = Vec::with_capacity(count);
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^= z >> 31;
                let mut value = 64
                    + (u64::from(x) * 7000 / u64::from(width - 1)
                        + u64::from(y) * 4000 / u64::from(height - 1)) as u16
                    + (z % 64) as u16;
                if x >= width / 2 {
                    value += 2500;
                }
                if y < height / 4 && x < width / 4 {
                    value = 2048;
                }
                if y >= height / 4 * 3 + (height % 4) * 3 / 4 && x < width / 4 {
                    value = 64;
                }
                if y < height / 4 && x >= width / 4 * 3 + (width % 4) * 3 / 4 {
                    value = 16383;
                }
                if z.is_multiple_of(997) {
                    value = 16383;
                }
                data.push(value);
            }
        }
        let frame = Self {
            cfa: Cfa::Rggb,
            bits: 14,
            width,
            height,
            black: [64; 4],
            white: 16383,
            as_shot_neutral: [1.0; 3],
            color_matrix: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            data,
        };
        frame.validate()?;
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    #[test]
    fn round_trip_and_synthetic_digest() {
        let frame = BayerFrame::synthetic(64, 48, 1).unwrap();
        let mut bytes = Vec::new();
        frame.write(&mut bytes).unwrap();
        assert_eq!(BayerFrame::read(bytes.as_slice()).unwrap(), frame);
        let mut hash = Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        hash.stdin.take().unwrap().write_all(&bytes).unwrap();
        let result = hash.wait_with_output().unwrap();
        assert!(result.status.success());
        assert_eq!(
            &String::from_utf8(result.stdout).unwrap()[..64],
            "c9ce7c1b62ad85305b11602753c7d42c274a9b1e9fb21f00d8fa8ed4e8688f63"
        );
    }
    #[test]
    fn rejects_malformed() {
        let frame = BayerFrame::synthetic(4, 4, 3).unwrap();
        let mut bytes = Vec::new();
        frame.write(&mut bytes).unwrap();
        for (index, value) in [(0, 0), (4, 2), (6, 4), (7, 13), (8, 3), (26, 1), (125, 255)] {
            let mut bad = bytes.clone();
            bad[index] = value;
            assert!(BayerFrame::read(bad.as_slice()).is_err(), "offset {index}");
        }
        assert!(BayerFrame::read(&bytes[..bytes.len() - 1]).is_err());
        bytes.push(0);
        assert!(BayerFrame::read(bytes.as_slice()).is_err());
    }
    #[test]
    fn crop_phase_and_black_levels() {
        let mut f = BayerFrame::synthetic(8, 8, 0).unwrap();
        f.black = [1, 2, 3, 4];
        for (x, y, cfa, black) in [
            (0, 0, Cfa::Rggb, [1, 2, 3, 4]),
            (1, 0, Cfa::Grbg, [2, 1, 4, 3]),
            (0, 1, Cfa::Gbrg, [3, 4, 1, 2]),
            (1, 1, Cfa::Bggr, [4, 3, 2, 1]),
        ] {
            let c = f.crop(x, y, 4, 4).unwrap();
            assert_eq!(c.cfa, cfa);
            assert_eq!(c.black, black);
            assert_eq!(c.data[0], f.data[(y * 8 + x) as usize]);
        }
        assert!(f.crop(7, 0, 4, 4).is_err());
    }
}
