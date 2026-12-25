//! Shared `no_std` statements for the Jolt zkVM baseline.
//!
//! Both Jolt guest crates (`guest-dng` and `guest-dct`) and the host binary share this crate so
//! the statement encoding, input commitment check, exact arithmetic, and output digest binding
//! are identical on host and guest.

#![no_std]

extern crate alloc;

pub mod dct;
pub mod dng;
pub mod sha256;

use core::fmt;

/// Streaming SHA-256 abstraction so guests use Jolt's `jolt-inlines-sha2` while host code and
/// offline cross-check tests use the self-contained pure-Rust [`sha256::Sha256`].
pub trait Hasher {
    fn new() -> Self;
    fn update(&mut self, data: &[u8]);
    fn finalize(self) -> [u8; 32];
}

/// Errors returned while decoding or executing a baseline statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StmtError {
    MalformedStatement(&'static str),
    InputDigestMismatch,
    InvalidWitnessLength { expected: usize, actual: usize },
    Dng(zkd_dng_core::DngError),
    Jpeg(zkd_jpeg_core::JpegCoreError),
    RemainderOutOfRange,
}

impl fmt::Display for StmtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedStatement(msg) => write!(f, "malformed statement: {msg}"),
            Self::InputDigestMismatch => write!(f, "private witness digest does not match committed input_digest"),
            Self::InvalidWitnessLength { expected, actual } => {
                write!(f, "witness byte length mismatch: expected {expected}, got {actual}")
            }
            Self::Dng(e) => write!(f, "dng error: {e}"),
            Self::Jpeg(e) => write!(f, "jpeg error: {e}"),
            Self::RemainderOutOfRange => write!(f, "quantization remainder out of [0, K * Q_f)"),
        }
    }
}

impl core::error::Error for StmtError {}

impl From<zkd_dng_core::DngError> for StmtError {
    fn from(e: zkd_dng_core::DngError) -> Self {
        Self::Dng(e)
    }
}

impl From<zkd_jpeg_core::JpegCoreError> for StmtError {
    fn from(e: zkd_jpeg_core::JpegCoreError) -> Self {
        Self::Jpeg(e)
    }
}

/// Compute `H(stmt_bytes || out_digest)` binding the public statement and output digest.
pub fn bind_output_digest<H: Hasher>(stmt_bytes: &[u8], out_digest: &[u8; 32]) -> [u8; 32] {
    let mut h = H::new();
    h.update(stmt_bytes);
    h.update(out_digest);
    h.finalize()
}

/// Compute `H(data)` in one shot.
pub fn hash_bytes<H: Hasher>(data: &[u8]) -> [u8; 32] {
    let mut h = H::new();
    h.update(data);
    h.finalize()
}
