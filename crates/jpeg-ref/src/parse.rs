use std::fmt;
use std::ops::Range;

use crate::error::JpegError;

/// ITU-T T.81 Table K.3: Luminance DC Huffman table (class 0, id 0).
pub const ANNEX_K_DC_LUMINANCE_BITS: [u8; 16] =
    [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
pub const ANNEX_K_DC_LUMINANCE_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// ITU-T T.81 Table K.4: Chrominance DC Huffman table (class 0, id 1).
pub const ANNEX_K_DC_CHROMINANCE_BITS: [u8; 16] =
    [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
pub const ANNEX_K_DC_CHROMINANCE_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// ITU-T T.81 Table K.5: Luminance AC Huffman table (class 1, id 0).
pub const ANNEX_K_AC_LUMINANCE_BITS: [u8; 16] =
    [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
pub const ANNEX_K_AC_LUMINANCE_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// ITU-T T.81 Table K.6: Chrominance AC Huffman table (class 1, id 1).
pub const ANNEX_K_AC_CHROMINANCE_BITS: [u8; 16] =
    [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
pub const ANNEX_K_AC_CHROMINANCE_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
    0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
    0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// A JPEG marker segment recorded during marker walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// Marker code byte `XX` in `0xFF 0xXX`.
    pub marker: u8,
    /// Byte offset of the marker's `0xFF` prefix in the input buffer.
    pub offset: usize,
    /// Value of the 16-bit segment length field (includes the 2 length bytes),
    /// or `0` for standalone markers without a length field (SOI, EOI, RSTn, TEM).
    pub length: usize,
}

/// Supported component subsampling layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampling {
    /// 1 component, 1x1 sampling.
    Grayscale,
    /// 3 components YCbCr with sampling (1x1, 1x1, 1x1).
    Yuv444,
    /// 3 components YCbCr with sampling (2x1, 1x1, 1x1).
    Yuv422,
    /// 3 components YCbCr with sampling (2x2, 1x1, 1x1).
    Yuv420,
}

impl fmt::Display for Sampling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Sampling::Grayscale => f.write_str("grayscale"),
            Sampling::Yuv444 => f.write_str("4:4:4"),
            Sampling::Yuv422 => f.write_str("4:2:2"),
            Sampling::Yuv420 => f.write_str("4:2:0"),
        }
    }
}

/// Colour space inferred for a 3-component baseline JPEG using `libjpeg`'s
/// `default_decompress_parms` (`jdapimin.c`) marker and component-ID rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpegColorSpace {
    YCbCr,
    Rgb,
    Ycck,
    Unknown(u8),
}

/// Infer the 3-component colour space following `libjpeg` (`jdapimin.c` `default_decompress_parms`):
/// 1. `JFIF` `APP0` present -> [`JpegColorSpace::YCbCr`];
/// 2. else `Adobe` `APP14` present -> `0` = [`JpegColorSpace::Rgb`], `1` = [`JpegColorSpace::YCbCr`],
///    `2` = [`JpegColorSpace::Ycck`], any other code = [`JpegColorSpace::Unknown`];
/// 3. else `SOF0` component IDs `(1, 2, 3)` -> [`JpegColorSpace::YCbCr`],
///    `('R', 'G', 'B')` -> [`JpegColorSpace::Rgb`], otherwise -> [`JpegColorSpace::YCbCr`].
pub fn infer_3comp_color_space(
    saw_jfif: bool,
    adobe_transform: Option<u8>,
    component_ids: [u8; 3],
) -> JpegColorSpace {
    if saw_jfif {
        JpegColorSpace::YCbCr
    } else if let Some(t) = adobe_transform {
        match t {
            0 => JpegColorSpace::Rgb,
            1 => JpegColorSpace::YCbCr,
            2 => JpegColorSpace::Ycck,
            other => JpegColorSpace::Unknown(other),
        }
    } else {
        match component_ids {
            [1, 2, 3] => JpegColorSpace::YCbCr,
            [b'R', b'G', b'B'] => JpegColorSpace::Rgb,
            _ => JpegColorSpace::YCbCr,
        }
    }
}

/// Per-component frame parameters from SOF0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SofComponent {
    pub id: u8,
    pub h_sampling: u8,
    pub v_sampling: u8,
    pub quant_table_id: u8,
}

/// Frame header parameters from SOF0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SofParams {
    pub precision: u8,
    pub width: u16,
    pub height: u16,
    pub components: Vec<SofComponent>,
    pub sampling: Sampling,
    pub max_h_sampling: u8,
    pub max_v_sampling: u8,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    pub mcu_count: usize,
    pub blocks_per_mcu: usize,
}

/// An 8-bit quantization table stored in zig-zag order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DqtTable {
    pub id: u8,
    pub values_zigzag: [u16; 64],
}

/// Huffman table class (DC = 0, AC = 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableClass {
    Dc = 0,
    Ac = 1,
}

/// A Huffman table parsed from a DHT marker segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DhtTable {
    pub class: TableClass,
    pub id: u8,
    /// Number of Huffman codes of each bit length `1..=16`.
    pub bits: [u8; 16],
    /// Symbol values ordered by ascending code length.
    pub huffval: Vec<u8>,
    /// True iff this table matches the ITU-T T.81 Annex K default for its `(class, id)`.
    pub is_annex_k_default: bool,
}

impl DhtTable {
    /// Checks whether `(class, id, bits, huffval)` equals the corresponding Annex K default table.
    pub fn check_annex_k(class: TableClass, id: u8, bits: &[u8; 16], huffval: &[u8]) -> bool {
        match (class, id) {
            (TableClass::Dc, 0) => {
                bits == &ANNEX_K_DC_LUMINANCE_BITS && huffval == ANNEX_K_DC_LUMINANCE_VALS
            }
            (TableClass::Dc, 1) => {
                bits == &ANNEX_K_DC_CHROMINANCE_BITS && huffval == ANNEX_K_DC_CHROMINANCE_VALS
            }
            (TableClass::Ac, 0) => {
                bits == &ANNEX_K_AC_LUMINANCE_BITS && huffval == ANNEX_K_AC_LUMINANCE_VALS
            }
            (TableClass::Ac, 1) => {
                bits == &ANNEX_K_AC_CHROMINANCE_BITS && huffval == ANNEX_K_AC_CHROMINANCE_VALS
            }
            _ => false,
        }
    }
}

/// Per-component scan selector from SOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SosComponent {
    pub id: u8,
    /// Index of this component in `SofParams::components`.
    pub sof_index: usize,
    pub dc_table_id: u8,
    pub ac_table_id: u8,
}

/// Start-of-Scan parameters from SOS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SosParams {
    pub components: Vec<SosComponent>,
    pub ss: u8,
    pub se: u8,
    pub ah: u8,
    pub al: u8,
}

/// Parsed structure of a single-scan baseline sequential JPEG file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedJpeg {
    pub segments: Vec<Segment>,
    pub sof: SofParams,
    pub dqt: [Option<DqtTable>; 4],
    pub dht_dc: [Option<DhtTable>; 4],
    pub dht_ac: [Option<DhtTable>; 4],
    pub dht_tables: Vec<DhtTable>,
    pub restart_interval: u16,
    /// True iff a valid `JFIF\0` `APP0` (`0xFF 0xE0`, payload length `>= 14`) marker was present.
    pub saw_jfif: bool,
    /// Optional Adobe `APP14` colour transform code (`1` = YCbCr, `0` = RGB, `2` = YCCK).
    pub adobe_transform: Option<u8>,
    pub sos: SosParams,
    /// Byte range `[start..end)` of the entropy-coded segment (including any embedded RSTn markers).
    pub ecs_range: Range<usize>,
    /// Byte offset of the EOI (`0xFF 0xD9`) marker.
    pub eoi_offset: usize,
    /// Number of bytes after the 2-byte EOI marker.
    pub trailing_bytes: usize,
}

impl ParsedJpeg {
    /// Returns true if at least one DHT table was present and every DHT table
    /// matches its Annex K default table.
    pub fn all_dht_annex_k_default(&self) -> bool {
        !self.dht_tables.is_empty() && self.dht_tables.iter().all(|t| t.is_annex_k_default)
    }

    /// Returns true iff the header defines the exact four ITU-T T.81 Annex K default tables
    /// `(Dc, 0), (Dc, 1), (Ac, 0), (Ac, 1)` once each (with no unreferenced or overwritten `DHT`
    /// entries) and the three-component `SOS` scan selects `(0, 0), (1, 1), (1, 1)` in frame order.
    pub fn is_pure_annex_k(&self) -> bool {
        self.dht_tables.len() == 4
            && self.all_dht_annex_k_default()
            && self.dht_dc[0].is_some()
            && self.dht_dc[1].is_some()
            && self.dht_dc[2].is_none()
            && self.dht_dc[3].is_none()
            && self.dht_ac[0].is_some()
            && self.dht_ac[1].is_some()
            && self.dht_ac[2].is_none()
            && self.dht_ac[3].is_none()
            && self.sos.components.len() == 3
            && self.sos.components.iter().enumerate().all(|(i, sc)| {
                sc.sof_index == i
                    && (sc.dc_table_id, sc.ac_table_id) == if i == 0 { (0, 0) } else { (1, 1) }
            })
    }
}

fn read_u16_be(data: &[u8], offset: usize, ctx: &'static str) -> Result<u16, JpegError> {
    if offset.checked_add(2).is_none_or(|end| end > data.len()) {
        return Err(JpegError::UnexpectedEof(ctx));
    }
    Ok(u16::from_be_bytes([data[offset], data[offset + 1]]))
}

fn describe_unsupported_sof(marker: u8) -> &'static str {
    match marker {
        0xC1 => "extended sequential DCT (SOF1) is not supported",
        0xC2 => "progressive DCT (SOF2) is not supported",
        0xC3 => "lossless sequential (SOF3) is not supported",
        0xC5 => "differential sequential DCT (SOF5) is not supported",
        0xC6 => "differential progressive DCT (SOF6) is not supported",
        0xC7 => "differential lossless (SOF7) is not supported",
        0xC9 => "arithmetic-coded extended sequential DCT (SOF9) is not supported",
        0xCA => "arithmetic-coded progressive DCT (SOF10) is not supported",
        0xCB => "arithmetic-coded lossless (SOF11) is not supported",
        0xCD => "arithmetic-coded differential sequential DCT (SOF13) is not supported",
        0xCE => "arithmetic-coded differential progressive DCT (SOF14) is not supported",
        0xCF => "arithmetic-coded differential lossless (SOF15) is not supported",
        _ => "unsupported SOF marker",
    }
}

/// Walk JPEG markers and parse headers for a baseline sequential single-scan JPEG.
pub fn parse_jpeg(data: &[u8]) -> Result<ParsedJpeg, JpegError> {
    if data.len() < 2 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(JpegError::MissingSoi);
    }

    let mut segments = vec![Segment {
        marker: 0xD8,
        offset: 0,
        length: 0,
    }];

    let mut pos: usize = 2;
    let mut sof: Option<SofParams> = None;
    let mut dqt: [Option<DqtTable>; 4] = [None, None, None, None];
    let mut dht_dc: [Option<DhtTable>; 4] = [None, None, None, None];
    let mut dht_ac: [Option<DhtTable>; 4] = [None, None, None, None];
    let mut dht_tables: Vec<DhtTable> = Vec::new();
    let mut restart_interval: u16 = 0;
    let mut sos: Option<SosParams> = None;
    let mut ecs_range: Option<Range<usize>> = None;
    let mut eoi_offset: Option<usize> = None;
    let mut saw_jfif = false;
    let mut adobe_transform: Option<u8> = None;

    while pos < data.len() {
        // JPEG allows arbitrary 0xFF fill bytes before a marker byte.
        if data[pos] != 0xFF {
            return Err(JpegError::InvalidMarker {
                offset: pos,
                detail: format!("expected 0xFF marker prefix, found 0x{:02X}", data[pos]),
            });
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            return Err(JpegError::UnexpectedEof("marker code"));
        }
        let marker = data[pos];
        let marker_offset = pos - 1;
        pos += 1;

        if marker == 0x00 {
            return Err(JpegError::InvalidMarker {
                offset: marker_offset,
                detail: "unexpected stuffed byte 0xFF 0x00 outside entropy-coded segment".into(),
            });
        }

        // EOI terminates the JPEG image.
        if marker == 0xD9 {
            segments.push(Segment {
                marker,
                offset: marker_offset,
                length: 0,
            });
            eoi_offset = Some(marker_offset);
            break;
        }

        // Standalone markers with no length field.
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            segments.push(Segment {
                marker,
                offset: marker_offset,
                length: 0,
            });
            continue;
        }

        if marker == 0xD8 {
            return Err(JpegError::InvalidMarker {
                offset: marker_offset,
                detail: "unexpected second SOI marker".into(),
            });
        }

        // Read 2-byte segment length (includes the 2 length bytes themselves).
        let seg_len = read_u16_be(data, pos, "segment length")? as usize;
        if seg_len < 2 {
            return Err(JpegError::InvalidMarker {
                offset: marker_offset,
                detail: format!("marker 0xFF{marker:02X} has invalid length {seg_len} < 2"),
            });
        }
        if seg_len > data.len() - pos {
            return Err(JpegError::UnexpectedEof("marker segment payload"));
        }
        let payload = &data[pos + 2..pos + seg_len];
        segments.push(Segment {
            marker,
            offset: marker_offset,
            length: seg_len,
        });
        pos += seg_len;

        match marker {
            // Baseline sequential DCT (SOF0)
            0xC0 => {
                if sof.is_some() {
                    return Err(JpegError::InvalidMarker {
                        offset: marker_offset,
                        detail: "duplicate SOF0 marker".into(),
                    });
                }
                sof = Some(parse_sof0(payload)?);
            }
            // Reject non-baseline SOF markers (progressive, arithmetic, lossless, extended).
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(JpegError::UnsupportedFrame {
                    marker,
                    description: describe_unsupported_sof(marker),
                });
            }
            // Define Arithmetic Coding conditioning (DAC)
            0xCC => {
                return Err(JpegError::UnsupportedFrame {
                    marker,
                    description: "arithmetic coding (DAC marker) is not supported",
                });
            }
            // Define Quantization Table(s)
            0xDB => {
                parse_dqt(payload, &mut dqt)?;
            }
            // Define Huffman Table(s)
            0xC4 => {
                parse_dht(payload, &mut dht_dc, &mut dht_ac, &mut dht_tables)?;
            }
            // Define Restart Interval
            0xDD => {
                if payload.len() != 2 {
                    return Err(JpegError::InvalidDri(format!(
                        "expected 2-byte payload, found {} bytes",
                        payload.len()
                    )));
                }
                restart_interval = u16::from_be_bytes([payload[0], payload[1]]);
            }
            // JFIF APP0 marker (`examine_app0` in libjpeg `jdmarker.c`: >= 14 bytes starting with "JFIF\0")
            0xE0 => {
                if payload.len() >= 14 && &payload[0..5] == b"JFIF\0" {
                    saw_jfif = true;
                }
            }
            // Adobe APP14 marker (`examine_app14` in libjpeg `jdmarker.c`)
            0xEE => {
                if payload.starts_with(b"Adobe") {
                    if payload.len() < 12 {
                        return Err(JpegError::InvalidMarker {
                            offset: marker_offset,
                            detail: format!(
                                "truncated Adobe APP14 segment ({} bytes, expected >= 12)",
                                payload.len()
                            ),
                        });
                    }
                    let t = payload[11];
                    if adobe_transform.is_some_and(|prev| prev != t) {
                        return Err(JpegError::UnsupportedColorSpace(
                            "conflicting Adobe APP14 colour transform flags".into(),
                        ));
                    }
                    adobe_transform = Some(t);
                }
            }
            // Start of Scan
            0xDA => {
                if sos.is_some() {
                    return Err(JpegError::UnsupportedScan(
                        "multi-scan JPEG is not supported".into(),
                    ));
                }
                let frame = sof.as_ref().ok_or(JpegError::MissingSof)?;
                let scan = parse_sos(payload, frame)?;
                sos = Some(scan);

                // Scan forward through the entropy-coded segment until a non-stuffed,
                // non-restart marker is encountered.
                let ecs_start = pos;
                let ecs_end = find_ecs_end(data, ecs_start)?;
                ecs_range = Some(ecs_start..ecs_end);
                pos = ecs_end;
            }
            // APPn, COM, and other auxiliary markers are skipped.
            _ => {}
        }
    }

    let sof = sof.ok_or(JpegError::MissingSof)?;
    let sos = sos.ok_or(JpegError::MissingSos)?;
    let ecs_range = ecs_range.ok_or(JpegError::MissingSos)?;
    let eoi_offset = eoi_offset.ok_or(JpegError::MissingEoi)?;

    if sof.components.len() == 3 {
        let ids = [sof.components[0].id, sof.components[1].id, sof.components[2].id];
        let color_space = infer_3comp_color_space(saw_jfif, adobe_transform, ids);
        if color_space != JpegColorSpace::YCbCr {
            return Err(JpegError::UnsupportedColorSpace(format!(
                "3-component JPEG colour space is {color_space:?} (saw_jfif={saw_jfif}, adobe_transform={adobe_transform:?}, ids={ids:?}); expected YCbCr"
            )));
        }
    }

    // Verify all referenced quantization and Huffman tables exist.
    for comp in &sof.components {
        if comp.quant_table_id >= 4 || dqt[comp.quant_table_id as usize].is_none() {
            return Err(JpegError::MissingTable {
                kind: "DQT",
                id: comp.quant_table_id,
            });
        }
    }
    for comp in &sos.components {
        if comp.dc_table_id >= 4 || dht_dc[comp.dc_table_id as usize].is_none() {
            return Err(JpegError::MissingTable {
                kind: "DC DHT",
                id: comp.dc_table_id,
            });
        }
        if comp.ac_table_id >= 4 || dht_ac[comp.ac_table_id as usize].is_none() {
            return Err(JpegError::MissingTable {
                kind: "AC DHT",
                id: comp.ac_table_id,
            });
        }
    }

    let trailing_bytes = data.len() - (eoi_offset + 2);

    Ok(ParsedJpeg {
        segments,
        sof,
        dqt,
        dht_dc,
        dht_ac,
        dht_tables,
        restart_interval,
        saw_jfif,
        adobe_transform,
        sos,
        ecs_range,
        eoi_offset,
        trailing_bytes,
    })
}

fn parse_sof0(payload: &[u8]) -> Result<SofParams, JpegError> {
    if payload.len() < 6 {
        return Err(JpegError::UnexpectedEof("SOF0 header"));
    }
    let precision = payload[0];
    if precision != 8 {
        return Err(JpegError::UnsupportedPrecision(precision));
    }
    let height = u16::from_be_bytes([payload[1], payload[2]]);
    let width = u16::from_be_bytes([payload[3], payload[4]]);
    let num_components = payload[5];

    if width == 0 || height == 0 {
        return Err(JpegError::UnsupportedScan(
            "zero width or height (DNL) is not supported".into(),
        ));
    }
    if num_components != 1 && num_components != 3 {
        return Err(JpegError::UnsupportedComponentCount(num_components));
    }
    if payload.len() != 6 + 3 * (num_components as usize) {
        return Err(JpegError::InvalidMarker {
            offset: 0,
            detail: format!(
                "SOF0 payload length {} does not match {} components",
                payload.len(),
                num_components
            ),
        });
    }

    let mut components = Vec::with_capacity(num_components as usize);
    let mut max_h = 0u8;
    let mut max_v = 0u8;

    for i in 0..(num_components as usize) {
        let base = 6 + 3 * i;
        let id = payload[base];
        let hv = payload[base + 1];
        let h_sampling = hv >> 4;
        let v_sampling = hv & 0x0F;
        let quant_table_id = payload[base + 2];
        if h_sampling == 0 || v_sampling == 0 {
            return Err(JpegError::UnsupportedSampling(vec![(h_sampling, v_sampling)]));
        }
        if components.iter().any(|c: &SofComponent| c.id == id) {
            return Err(JpegError::InvalidMarker {
                offset: 0,
                detail: format!("duplicate component id {id} in SOF0"),
            });
        }
        max_h = max_h.max(h_sampling);
        max_v = max_v.max(v_sampling);
        components.push(SofComponent {
            id,
            h_sampling,
            v_sampling,
            quant_table_id,
        });
    }

    let factors: Vec<(u8, u8)> = components
        .iter()
        .map(|c| (c.h_sampling, c.v_sampling))
        .collect();

    let sampling = match factors.as_slice() {
        [(1, 1)] => Sampling::Grayscale,
        [(1, 1), (1, 1), (1, 1)] => Sampling::Yuv444,
        [(2, 1), (1, 1), (1, 1)] => Sampling::Yuv422,
        [(2, 2), (1, 1), (1, 1)] => Sampling::Yuv420,
        _ => return Err(JpegError::UnsupportedSampling(factors)),
    };

    let mcu_w = (max_h as usize) * 8;
    let mcu_h = (max_v as usize) * 8;
    let mcu_cols = (width as usize).div_ceil(mcu_w);
    let mcu_rows = (height as usize).div_ceil(mcu_h);
    let mcu_count = mcu_cols * mcu_rows;
    let blocks_per_mcu: usize = components
        .iter()
        .map(|c| (c.h_sampling as usize) * (c.v_sampling as usize))
        .sum();

    Ok(SofParams {
        precision,
        width,
        height,
        components,
        sampling,
        max_h_sampling: max_h,
        max_v_sampling: max_v,
        mcu_cols,
        mcu_rows,
        mcu_count,
        blocks_per_mcu,
    })
}

fn parse_dqt(payload: &[u8], dqt: &mut [Option<DqtTable>; 4]) -> Result<(), JpegError> {
    let mut i = 0usize;
    if payload.is_empty() {
        return Err(JpegError::InvalidDqt("empty DQT segment".into()));
    }
    while i < payload.len() {
        let pq_tq = payload[i];
        i += 1;
        let precision = pq_tq >> 4;
        let id = pq_tq & 0x0F;
        if precision != 0 {
            return Err(JpegError::InvalidDqt(format!(
                "16-bit quantization table (Pq={precision}) is not supported in 8-bit baseline"
            )));
        }
        if id >= 4 {
            return Err(JpegError::InvalidDqt(format!(
                "quantization table id {id} out of range 0..=3"
            )));
        }
        if i + 64 > payload.len() {
            return Err(JpegError::InvalidDqt("truncated 8-bit quantization table".into()));
        }
        let mut values_zigzag = [0u16; 64];
        for (dst, &src) in values_zigzag.iter_mut().zip(&payload[i..i + 64]) {
            if src == 0 {
                return Err(JpegError::InvalidDqt(
                    "quantization table entry must be non-zero".into(),
                ));
            }
            *dst = src as u16;
        }
        i += 64;
        dqt[id as usize] = Some(DqtTable { id, values_zigzag });
    }
    Ok(())
}

fn parse_dht(
    payload: &[u8],
    dht_dc: &mut [Option<DhtTable>; 4],
    dht_ac: &mut [Option<DhtTable>; 4],
    dht_tables: &mut Vec<DhtTable>,
) -> Result<(), JpegError> {
    let mut i = 0usize;
    if payload.is_empty() {
        return Err(JpegError::InvalidDht("empty DHT segment".into()));
    }
    while i < payload.len() {
        let tc_th = payload[i];
        i += 1;
        let tc = tc_th >> 4;
        let id = tc_th & 0x0F;
        let class = match tc {
            0 => TableClass::Dc,
            1 => TableClass::Ac,
            _ => {
                return Err(JpegError::InvalidDht(format!(
                    "invalid table class {tc} (expected 0 or 1)"
                )));
            }
        };
        if id >= 4 {
            return Err(JpegError::InvalidDht(format!(
                "Huffman table id {id} out of range 0..=3"
            )));
        }
        if i + 16 > payload.len() {
            return Err(JpegError::InvalidDht("truncated BITS array".into()));
        }
        let mut bits = [0u8; 16];
        bits.copy_from_slice(&payload[i..i + 16]);
        i += 16;

        let total_symbols: usize = bits.iter().map(|&b| b as usize).sum();
        if total_symbols > 256 {
            return Err(JpegError::InvalidDht(format!(
                "Huffman table has {total_symbols} symbols (> 256)"
            )));
        }
        if i + total_symbols > payload.len() {
            return Err(JpegError::InvalidDht("truncated HUFFVAL array".into()));
        }
        let huffval = payload[i..i + total_symbols].to_vec();
        i += total_symbols;

        let is_annex_k_default = DhtTable::check_annex_k(class, id, &bits, &huffval);
        let table = DhtTable {
            class,
            id,
            bits,
            huffval,
            is_annex_k_default,
        };

        dht_tables.push(table.clone());
        match class {
            TableClass::Dc => dht_dc[id as usize] = Some(table),
            TableClass::Ac => dht_ac[id as usize] = Some(table),
        }
    }
    Ok(())
}

fn parse_sos(payload: &[u8], sof: &SofParams) -> Result<SosParams, JpegError> {
    if payload.is_empty() {
        return Err(JpegError::UnexpectedEof("SOS header"));
    }
    let ns = payload[0] as usize;
    if ns != sof.components.len() {
        return Err(JpegError::UnsupportedScan(format!(
            "scan has {ns} components, expected single interleaved scan with all {} frame components",
            sof.components.len()
        )));
    }
    if payload.len() != 1 + 2 * ns + 3 {
        return Err(JpegError::UnsupportedScan(format!(
            "SOS payload length {} does not match {ns} components",
            payload.len()
        )));
    }

    let mut components = Vec::with_capacity(ns);
    let mut seen = vec![false; sof.components.len()];

    for i in 0..ns {
        let cs = payload[1 + 2 * i];
        let td_ta = payload[2 + 2 * i];
        let dc_table_id = td_ta >> 4;
        let ac_table_id = td_ta & 0x0F;
        let sof_index = sof
            .components
            .iter()
            .position(|c| c.id == cs)
            .ok_or_else(|| {
                JpegError::UnsupportedScan(format!("SOS references unknown component id {cs}"))
            })?;
        if seen[sof_index] {
            return Err(JpegError::UnsupportedScan(format!(
                "duplicate component id {cs} in SOS"
            )));
        }
        seen[sof_index] = true;
        components.push(SosComponent {
            id: cs,
            sof_index,
            dc_table_id,
            ac_table_id,
        });
    }

    let ss = payload[1 + 2 * ns];
    let se = payload[2 + 2 * ns];
    let ah_al = payload[3 + 2 * ns];
    let ah = ah_al >> 4;
    let al = ah_al & 0x0F;

    if ss != 0 || se != 63 || ah != 0 || al != 0 {
        return Err(JpegError::UnsupportedScan(format!(
            "non-baseline spectral/approximation parameters Ss={ss}, Se={se}, Ah={ah}, Al={al}"
        )));
    }

    Ok(SosParams {
        components,
        ss,
        se,
        ah,
        al,
    })
}

/// Locate the end of the entropy-coded segment starting at `start`.
/// Stuffed `0xFF 0x00` bytes and restart markers `0xFF 0xD0..=0xD7` (with optional `0xFF` fill)
/// remain inside the ECS range; the first other marker terminates the ECS.
fn find_ecs_end(data: &[u8], start: usize) -> Result<usize, JpegError> {
    let mut i = start;
    while i < data.len() {
        if data[i] == 0xFF {
            let ff_start = i;
            let mut j = i + 1;
            while j < data.len() && data[j] == 0xFF {
                j += 1;
            }
            if j >= data.len() {
                return Err(JpegError::UnexpectedEof("entropy-coded segment"));
            }
            let next = data[j];
            if next == 0x00 {
                // Byte-stuffed literal 0xFF. (Multiple 0xFF before 0x00 is malformed,
                // but advancing past 0x00 preserves marker walk.)
                i = j + 1;
                continue;
            }
            if (0xD0..=0xD7).contains(&next) {
                // Restart marker inside the ECS.
                i = j + 1;
                continue;
            }
            // Any other marker ends the ECS right before its 0xFF prefix.
            return Ok(ff_start);
        }
        i += 1;
    }
    Err(JpegError::MissingEoi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_skeleton_with_dqt(q0: u8, q63: u8) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        out.extend([0xFF, 0xDB, 0x00, 67, 0x00]);
        let mut q = [16u8; 64];
        q[0] = q0;
        q[63] = q63;
        out.extend(q);
        out.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0]);
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            out.extend([0xFF, 0xC4]);
            out.extend(len.to_be_bytes());
            out.push(tc_th);
            out.extend_from_slice(bits);
            out.extend_from_slice(vals);
        }
        out.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00]);
        out.extend([0xFF, 0xD9]);
        out
    }

    #[test]
    fn parse_dqt_rejects_zero_entry() {
        assert!(parse_jpeg(&minimal_skeleton_with_dqt(16, 16)).is_ok());
        assert!(matches!(
            parse_jpeg(&minimal_skeleton_with_dqt(0, 16)),
            Err(JpegError::InvalidDqt(_))
        ));
        assert!(matches!(
            parse_jpeg(&minimal_skeleton_with_dqt(16, 0)),
            Err(JpegError::InvalidDqt(_))
        ));
    }

    #[test]
    fn component_tables_rejects_zero_or_oversized_entry() {
        let mut parsed = parse_jpeg(&minimal_skeleton_with_dqt(16, 16)).unwrap();
        parsed.dqt[0].as_mut().unwrap().values_zigzag[5] = 0;
        assert!(matches!(
            crate::resize::component_tables(&parsed),
            Err(JpegError::InvalidDqt(_))
        ));
        parsed.dqt[0].as_mut().unwrap().values_zigzag[5] = 256;
        assert!(matches!(
            crate::resize::component_tables(&parsed),
            Err(JpegError::InvalidDqt(_))
        ));
    }
}
