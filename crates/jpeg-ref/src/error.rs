use std::fmt;

/// Errors returned while parsing, entropy-decoding, or reconstructing a baseline JPEG image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JpegError {
    UnexpectedEof(&'static str),
    MissingSoi,
    MissingSof,
    MissingSos,
    MissingEoi,
    InvalidMarker {
        offset: usize,
        detail: String,
    },
    UnsupportedFrame {
        marker: u8,
        description: &'static str,
    },
    UnsupportedPrecision(u8),
    UnsupportedComponentCount(u8),
    UnsupportedSampling(Vec<(u8, u8)>),
    UnsupportedScan(String),
    UnsupportedColorSpace(String),
    InvalidDqt(String),
    InvalidDht(String),
    InvalidDri(String),
    MissingTable {
        kind: &'static str,
        id: u8,
    },
    HuffmanDecode {
        bit_offset: usize,
        detail: String,
    },
    RestartMarkerMismatch {
        expected: u8,
        found: Option<u8>,
        byte_offset: usize,
    },
    EncodeError(String),
    /// A dequantized coefficient lies outside the inverse DCT's input range.
    DequantRange {
        block: usize,
        zigzag: usize,
        value: i32,
    },
    /// The image does not satisfy the preconditions of a pixel-domain edit.
    EditRule(String),
}

impl fmt::Display for JpegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JpegError::UnexpectedEof(ctx) => write!(f, "unexpected end of file while reading {ctx}"),
            JpegError::MissingSoi => write!(f, "missing SOI marker (0xFF 0xD8) at start of stream"),
            JpegError::MissingSof => write!(f, "missing SOF0 frame header before SOS"),
            JpegError::MissingSos => write!(f, "missing SOS scan header"),
            JpegError::MissingEoi => write!(f, "missing EOI marker (0xFF 0xD9)"),
            JpegError::InvalidMarker { offset, detail } => {
                write!(f, "invalid marker at offset {offset}: {detail}")
            }
            JpegError::UnsupportedFrame {
                marker,
                description,
            } => write!(f, "unsupported frame marker 0xFF{marker:02X}: {description}"),
            JpegError::UnsupportedPrecision(p) => {
                write!(f, "unsupported sample precision {p}-bit (only 8-bit baseline is supported)")
            }
            JpegError::UnsupportedComponentCount(n) => {
                write!(f, "unsupported component count {n} (only 1 or 3 components supported)")
            }
            JpegError::UnsupportedSampling(factors) => {
                write!(f, "unsupported chroma sampling factors: {factors:?}")
            }
            JpegError::UnsupportedScan(msg) => write!(f, "unsupported scan configuration: {msg}"),
            JpegError::UnsupportedColorSpace(msg) => write!(f, "unsupported color space: {msg}"),
            JpegError::InvalidDqt(msg) => write!(f, "invalid DQT segment: {msg}"),
            JpegError::InvalidDht(msg) => write!(f, "invalid DHT segment: {msg}"),
            JpegError::InvalidDri(msg) => write!(f, "invalid DRI segment: {msg}"),
            JpegError::MissingTable { kind, id } => {
                write!(f, "referenced {kind} table id {id} was not defined")
            }
            JpegError::HuffmanDecode { bit_offset, detail } => {
                write!(f, "Huffman decode error at destuffed bit {bit_offset}: {detail}")
            }
            JpegError::RestartMarkerMismatch {
                expected,
                found,
                byte_offset,
            } => match found {
                Some(m) => write!(
                    f,
                    "restart marker mismatch at byte {byte_offset}: expected 0xFF{expected:02X}, found 0xFF{m:02X}"
                ),
                None => write!(
                    f,
                    "missing restart marker 0xFF{expected:02X} at byte {byte_offset}"
                ),
            },
            JpegError::EncodeError(msg) => write!(f, "entropy encoding error: {msg}"),
            JpegError::DequantRange { block, zigzag, value } => write!(
                f,
                "dequantized coefficient {value} (block {block}, zig-zag slot {zigzag}) outside the IDCT input range"
            ),
            JpegError::EditRule(msg) => write!(f, "edit precondition: {msg}"),
        }
    }
}

impl std::error::Error for JpegError {}
