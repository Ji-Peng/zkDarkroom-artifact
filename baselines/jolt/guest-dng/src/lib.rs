//! Jolt RV64IMAC guest for Hop 1 (exact integer 14-bit Bayer RAW development).
//!
//! Public input: serialized `DngStatement` (committed SHA-256 input digest, geometry, descriptor).
//! Private input: packed little-endian `u16` Bayer samples as `UntrustedAdvice` (hidden under
//! BlindFold in `--features zk` builds).
//! Public output: `SHA-256(stmt || SHA-256(rgb_out))` using Jolt's SHA-2 inlines.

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
fn develop_bayer(stmt: Vec<u8>, bayer_le: jolt::UntrustedAdvice<Vec<u8>>) -> [u8; 32] {
    zkd_jolt_stmt::dng::run_dng_guest::<Sha>(&stmt, bayer_le.deref())
}
