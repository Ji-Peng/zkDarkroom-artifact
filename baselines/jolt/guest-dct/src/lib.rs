//! Jolt RV64IMAC guest for Hop 3 (exact integer JPEG forward transform and quantization).
//!
//! Public input: serialized `DctStatement` (committed SHA-256 input digest, geometry, scale shift,
//! quantization tables).
//! Private input: interleaved 8-bit RGB buffer as `UntrustedAdvice` (hidden under BlindFold in
//! `--features zk` builds).
//! Public output: `SHA-256(stmt || SHA-256(quantized_coeffs_le))` using Jolt's SHA-2 inlines.

#![cfg_attr(feature = "guest", no_std)]

extern crate alloc;

use alloc::vec::Vec;
use core::ops::Deref;
use zkd_jolt_stmt::Hasher;

struct Sha(jolt_inlines_sha2::Sha256);

impl Hasher for Sha {
    fn new() -> Self {
        Sha(jolt_inlines_sha2::Sha256::new())
    }

    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    fn finalize(self) -> [u8; 32] {
        self.0.finalize()
    }
}

#[jolt::provable(
    max_input_size = 4096,
    max_output_size = 64,
    max_untrusted_advice_size = 4194304,
    heap_size = 67108864,
    stack_size = 1048576,
    max_trace_length = 1073741824
)]
fn encode_jpeg_dct(stmt: Vec<u8>, rgb: jolt::UntrustedAdvice<Vec<u8>>) -> [u8; 32] {
    zkd_jolt_stmt::dct::run_dct_guest::<Sha>(&stmt, rgb.deref())
}
