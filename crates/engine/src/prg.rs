//! Cryptographic PRG (AES-128-CTR and AES-256-CTR) for expanding public Ajtai commitment
//! matrices and Fiat-Shamir Johnson--Lindenstrauss projection maps on the fly.
//!
//! Each public commitment matrix seed is mapped once to a 128-bit AES key via
//! `SHAKE256("zkdrk-matrix-key" || seed.to_le_bytes())[..16]` (or `"zkdrk-matrix-key-256-v1"` for
//! 256-bit matrix seeds) and its expanded round keys are cached in a small thread-local table.
//! Fiat-Shamir Johnson--Lindenstrauss projection maps expand via 14-round AES-256-CTR keyed by a
//! 256-bit key derived from SHAKE256 (`Aes256Key`).
//!
//! Counter block layout (128-bit little-endian, 16 bytes):
//! - bytes  0..4 : `row` as `u32` (little-endian)
//! - bytes  4..8 : `col` as `u32` (little-endian)
//! - bytes  8..12: low 32 bits of `block_idx` as `u32` (little-endian)
//! - bytes 12..16: high 32 bits of `block_idx` as `u32` (little-endian, `0` for `block_idx < 2^32`)
//!
//! Each AES-128 block yields two 64-bit little-endian candidates (`bytes[0..8]` and
//! `bytes[8..16]`). The common path generates blocks `0..32` (64 candidates) with interleaved
//! AES rounds (VAES-512 32-way, VAES-256 16-way, AES-NI 8-way on x86_64, ARMv8 AES 4-way on
//! aarch64) and checks that every candidate lies strictly below `q = field::P = 2^64 - 2^32 - 31`.
//! Any rejected slot (`>= q`) is replaced in ascending slot order from subsequent blocks
//! `32, 33, ...`, yielding an exact uniform distribution over `[0, q)^D`.

use crate::field::{F, P};
use crate::mac16::RqNtt;
use crate::ring::{Rq, D};
use crate::xof::Shake256;
#[cfg(any(all(target_arch = "x86_64", test), target_arch = "aarch64"))]
use core::mem::MaybeUninit;
use std::cell::RefCell;

const _: () = assert!(D == 64);
const _: () = assert!(
    core::mem::size_of::<[F; D]>() == core::mem::size_of::<[u64; D]>()
        && core::mem::align_of::<F>() == core::mem::align_of::<u64>()
);

const INITIAL_BLOCKS: usize = D / 2;
const KEY_CACHE_CAP: usize = 8;
const KEY_DOMAIN: &[u8] = b"zkdrk-matrix-key";
const KEY_DOMAIN_256: &[u8] = b"zkdrk-matrix-key-256-v1";
const KEY_DOMAIN_NTT: &[u8] = b"zkdrk-matrix-key-ntt-v1";
const KEY_DOMAIN_256_NTT: &[u8] = b"zkdrk-matrix-key-256-ntt-v1";

/// FIPS-197 forward AES S-box.
const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

/// AES-128 round constants.
const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// Multiply by `x` in GF(2^8) modulo `x^8 + x^4 + x^3 + x + 1`.
const fn xtime(a: u8) -> u8 {
    let shifted = a << 1;
    if (a & 0x80) != 0 {
        shifted ^ 0x1b
    } else {
        shifted
    }
}

/// Build one AES encryption T-table (SubBytes + MixColumns) rotated by `rot` bits.
const fn make_te(rot: u32) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let s = SBOX[i];
        let s2 = xtime(s);
        let s3 = s2 ^ s;
        table[i] = u32::from_be_bytes([s2, s, s, s3]).rotate_right(rot);
        i += 1;
    }
    table
}

const TE0: [u32; 256] = make_te(0);
const TE1: [u32; 256] = make_te(8);
const TE2: [u32; 256] = make_te(16);
const TE3: [u32; 256] = make_te(24);

#[inline(always)]
fn sub_word(w: u32) -> u32 {
    let b = w.to_be_bytes();
    u32::from_be_bytes([
        SBOX[b[0] as usize],
        SBOX[b[1] as usize],
        SBOX[b[2] as usize],
        SBOX[b[3] as usize],
    ])
}

/// Derive the 128-bit AES key for a matrix seed:
/// `SHAKE256("zkdrk-matrix-key" || seed.to_le_bytes())[..16]`.
// Matrix entries are public, so AES-128 with a public key is a PRG for public randomness.
pub fn derive_key(seed: u64) -> [u8; 16] {
    let mut xof = Shake256::new();
    xof.absorb(KEY_DOMAIN);
    xof.absorb(&seed.to_le_bytes());
    let mut key = [0u8; 16];
    xof.squeeze(&mut key);
    key
}

/// Derive a 128-bit AES key from a 256-bit public matrix seed via SHAKE256:
/// `SHAKE256("zkdrk-matrix-key-256-v1" || seed)[..16]`.
pub fn derive_key_256(seed: &[u8; 32]) -> [u8; 16] {
    let mut xof = Shake256::new();
    xof.absorb(KEY_DOMAIN_256);
    xof.absorb(seed);
    let mut key = [0u8; 16];
    xof.squeeze(&mut key);
    key
}

/// Derive a domain-separated 128-bit AES key for NTT-domain sampling from a 64-bit matrix seed:
/// `SHAKE256("zkdrk-matrix-key-ntt-v1" || seed.to_le_bytes())[..16]`.
pub fn derive_key_ntt(seed: u64) -> [u8; 16] {
    let mut xof = Shake256::new();
    xof.absorb(KEY_DOMAIN_NTT);
    xof.absorb(&seed.to_le_bytes());
    let mut key = [0u8; 16];
    xof.squeeze(&mut key);
    key
}

/// Derive a domain-separated 128-bit AES key for NTT-domain sampling from a 256-bit matrix seed:
/// `SHAKE256("zkdrk-matrix-key-256-ntt-v1" || seed)[..16]`.
pub fn derive_key_256_ntt(seed: &[u8; 32]) -> [u8; 16] {
    let mut xof = Shake256::new();
    xof.absorb(KEY_DOMAIN_256_NTT);
    xof.absorb(seed);
    let mut key = [0u8; 16];
    xof.squeeze(&mut key);
    key
}

/// Build the 128-bit little-endian counter block for `(row, col, block_idx)`.
///
/// Layout: `row (u32 LE) || col (u32 LE) || block_idx_lo (u32 LE) || block_idx_hi (u32 LE)`.
#[inline(always)]
pub fn counter_block(row: u32, col: u32, block_idx: u64) -> [u8; 16] {
    let mut block = [0u8; 16];
    block[0..4].copy_from_slice(&row.to_le_bytes());
    block[4..8].copy_from_slice(&col.to_le_bytes());
    block[8..16].copy_from_slice(&block_idx.to_le_bytes());
    block
}

/// Block cipher of the WebAssembly host, an optional fast path for hosts with hardware AES.
///
/// The host imports `env.host_aes_ecb(key, key_len, blocks, n) -> i32`, which encrypts `n`
/// 16-byte blocks in place under the 16- or 32-byte AES key and returns `1`. It is used only after
/// [`host::set_enabled`]; otherwise the portable tables run. Both give the same bytes.
#[cfg(target_arch = "wasm32")]
pub mod host {
    use std::sync::atomic::{AtomicBool, Ordering};

    #[link(wasm_import_module = "env")]
    extern "C" {
        fn host_aes_ecb(key: *const u8, key_len: usize, blocks: *mut u8, n: usize) -> i32;
    }

    static ON: AtomicBool = AtomicBool::new(false);

    /// Route AES through the host import (`true`) or the portable tables (`false`).
    pub fn set_enabled(on: bool) {
        ON.store(on, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn enabled() -> bool {
        ON.load(Ordering::Relaxed)
    }

    /// Encrypt the 16-byte blocks of `blocks` in place under `key`.
    pub(crate) fn ecb(key: &[u8], blocks: &mut [u8]) {
        debug_assert!(blocks.len().is_multiple_of(16));
        // SAFETY: both pointers address valid linear memory of the stated lengths.
        let ok = unsafe { host_aes_ecb(key.as_ptr(), key.len(), blocks.as_mut_ptr(), blocks.len() / 16) };
        assert_eq!(ok, 1, "host AES import failed");
    }

    /// Fill `out` with the encryptions of the counter blocks `(row_start + i, col, 0)`.
    pub(crate) fn ctr_rows(key: &[u8], row_start: u32, col: u32, out: &mut [u8]) {
        for (i, chunk) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            *chunk = super::counter_block(row_start + i as u32, col, 0);
        }
        ecb(key, out);
    }
}

/// Whether the hardware AES back end (AES-NI or ARMv8 AES) is used. Setting the environment
/// variable `ZKD_NO_AES_CE=1` forces the portable path, which models a camera CPU without
/// the ARMv8 Cryptography Extension.
#[inline]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn aes_hw() -> bool {
    static HW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HW.get_or_init(|| {
        if std::env::var_os("ZKD_NO_AES_CE").is_some_and(|v| v == "1") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("aes")
        }
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("aes")
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            false
        }
    })
}

/// Whether 512-bit AVX-512 VAES is available and allowed (not disabled by `ZKD_NO_AES_CE=1`,
/// `ZKD_NO_AVX512=1`, or an AVX2-tier/no-AVX-512 build).
#[cfg(target_arch = "x86_64")]
#[inline]
fn vaes512_hw() -> bool {
    aes_hw() && crate::simd::vaes512_allowed()
}

/// Whether 256-bit YMM VAES is available and allowed (honoring `ZKD_NO_AES_CE=1`,
/// independent of the AVX-512 gate so AVX2-tier CPUs with VAES remain enabled).
#[cfg(target_arch = "x86_64")]
#[inline]
fn vaes256_hw() -> bool {
    aes_hw() && crate::simd::vaes256_allowed()
}

/// Expanded AES-128 round keys for hardware and portable back ends.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Aes128Key {
    rk: [[u8; 16]; 11],
    rk_words: [[u32; 4]; 11],
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    bs_rk: [[bitslice::Lane128; 8]; 11],
}

impl Aes128Key {
    const ZERO: Self = Self {
        rk: [[0u8; 16]; 11],
        rk_words: [[0u32; 4]; 11],
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        bs_rk: [[bitslice::Lane128::ZERO; 8]; 11],
    };

    /// Expand a 128-bit AES key into 11 round keys (FIPS-197 Section 5.2).
    pub fn new(key: [u8; 16]) -> Self {
        let mut w = [0u32; 44];
        for (i, word) in w.iter_mut().enumerate().take(4) {
            let off = i * 4;
            *word = u32::from_be_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
        }
        for i in 4..44 {
            let mut temp = w[i - 1];
            if i % 4 == 0 {
                temp = sub_word(temp.rotate_left(8)) ^ (u32::from(RCON[i / 4 - 1]) << 24);
            }
            w[i] = w[i - 4] ^ temp;
        }

        let mut rk = [[0u8; 16]; 11];
        let mut rk_words = [[0u32; 4]; 11];
        for r in 0..11 {
            let base = r * 4;
            let words = [w[base], w[base + 1], w[base + 2], w[base + 3]];
            rk_words[r] = words;
            for j in 0..4 {
                rk[r][j * 4..j * 4 + 4].copy_from_slice(&words[j].to_be_bytes());
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let bs_rk = bitslice::expand_round_keys::<11>(&rk);
        Self {
            rk,
            rk_words,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            bs_rk,
        }
    }

    /// Derive the key for `seed` via SHAKE256 and expand its AES-128 round keys.
    pub fn from_seed(seed: u64) -> Self {
        Self::new(derive_key(seed))
    }

    /// Derive the key for a 256-bit `seed` via SHAKE256 and expand its AES-128 round keys.
    pub fn from_seed_256(seed: &[u8; 32]) -> Self {
        Self::new(derive_key_256(seed))
    }

    /// Derive the NTT-domain key for `seed` via SHAKE256 and expand its AES-128 round keys.
    pub fn from_seed_ntt(seed: u64) -> Self {
        Self::new(derive_key_ntt(seed))
    }

    /// Derive the NTT-domain key for a 256-bit `seed` via SHAKE256 and expand its AES-128 round keys.
    pub fn from_seed_256_ntt(seed: &[u8; 32]) -> Self {
        Self::new(derive_key_256_ntt(seed))
    }

    /// Encrypt one 128-bit block using the fastest available back end.
    #[inline]
    pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        #[cfg(target_arch = "x86_64")]
        if aes_hw() {
            // SAFETY: AES-NI support was detected above.
            return unsafe { encrypt_block_aesni(&self.rk, block) };
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above.
            return unsafe { encrypt_block_aarch64(&self.rk, block) };
        }
        #[cfg(target_arch = "wasm32")]
        if host::enabled() {
            let mut b = block;
            host::ecb(&self.rk[0], &mut b);
            return b;
        }
        self.encrypt_block_portable(block)
    }

    /// Portable constant-table (T-table) AES-128 single-block encryption.
    #[inline]
    pub fn encrypt_block_portable(&self, block: [u8; 16]) -> [u8; 16] {
        let rk = &self.rk_words;
        let mut s0 = u32::from_be_bytes([block[0], block[1], block[2], block[3]]) ^ rk[0][0];
        let mut s1 = u32::from_be_bytes([block[4], block[5], block[6], block[7]]) ^ rk[0][1];
        let mut s2 = u32::from_be_bytes([block[8], block[9], block[10], block[11]]) ^ rk[0][2];
        let mut s3 = u32::from_be_bytes([block[12], block[13], block[14], block[15]]) ^ rk[0][3];

        for round in &rk[1..10] {
            let t0 = TE0[(s0 >> 24) as usize]
                ^ TE1[((s1 >> 16) & 0xff) as usize]
                ^ TE2[((s2 >> 8) & 0xff) as usize]
                ^ TE3[(s3 & 0xff) as usize]
                ^ round[0];
            let t1 = TE0[(s1 >> 24) as usize]
                ^ TE1[((s2 >> 16) & 0xff) as usize]
                ^ TE2[((s3 >> 8) & 0xff) as usize]
                ^ TE3[(s0 & 0xff) as usize]
                ^ round[1];
            let t2 = TE0[(s2 >> 24) as usize]
                ^ TE1[((s3 >> 16) & 0xff) as usize]
                ^ TE2[((s0 >> 8) & 0xff) as usize]
                ^ TE3[(s1 & 0xff) as usize]
                ^ round[2];
            let t3 = TE0[(s3 >> 24) as usize]
                ^ TE1[((s0 >> 16) & 0xff) as usize]
                ^ TE2[((s1 >> 8) & 0xff) as usize]
                ^ TE3[(s2 & 0xff) as usize]
                ^ round[3];
            s0 = t0;
            s1 = t1;
            s2 = t2;
            s3 = t3;
        }

        let r10 = &rk[10];
        let t0 = ((SBOX[(s0 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s1 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s2 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s3 & 0xff) as usize] as u32);
        let t1 = ((SBOX[(s1 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s2 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s3 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s0 & 0xff) as usize] as u32);
        let t2 = ((SBOX[(s2 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s3 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s0 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s1 & 0xff) as usize] as u32);
        let t3 = ((SBOX[(s3 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s0 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s1 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s2 & 0xff) as usize] as u32);

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(t0 ^ r10[0]).to_be_bytes());
        out[4..8].copy_from_slice(&(t1 ^ r10[1]).to_be_bytes());
        out[8..12].copy_from_slice(&(t2 ^ r10[2]).to_be_bytes());
        out[12..16].copy_from_slice(&(t3 ^ r10[3]).to_be_bytes());
        out
    }

    /// Generate the initial 64 little-endian `u64` candidates from blocks `0..32` directly into
    /// `dst` (`64` `u64` slots) using the fastest available back end.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `D` (`64`) `u64` values.
    #[inline]
    unsafe fn ctr_32_into(&self, row: u32, col: u32, dst: *mut u64) {
        #[cfg(target_arch = "x86_64")]
        {
            if vaes512_hw() {
                ctr_32_vaes_into(&self.rk, row, col, dst);
                return;
            }
            if vaes256_hw() {
                ctr_16_vaes256(&self.rk, row, col, 0, dst);
                ctr_16_vaes256(&self.rk, row, col, 16, dst.add(32));
                return;
            }
            if aes_hw() {
                ctr_8_aesni(&self.rk, row, col, 0, dst);
                ctr_8_aesni(&self.rk, row, col, 8, dst.add(16));
                ctr_8_aesni(&self.rk, row, col, 16, dst.add(32));
                ctr_8_aesni(&self.rk, row, col, 24, dst.add(48));
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            if cfg!(target_endian = "little")
                && crate::rel::l0_kernels::a64_l0_aes()
                    == crate::rel::l0_kernels::A64L0Aes::EightWay
            {
                ctr_32_aarch64_into(&self.rk, row, col, dst);
                return;
            }
            let arr = ctr_32_aarch64(&self.rk, row, col);
            core::ptr::copy_nonoverlapping(arr.as_ptr(), dst, D);
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if host::enabled() {
            if cfg!(target_endian = "little") {
                let bytes = core::slice::from_raw_parts_mut(dst as *mut u8, 16 * INITIAL_BLOCKS);
                for (b, chunk) in bytes.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    *chunk = counter_block(row, col, b as u64);
                }
                host::ecb(&self.rk[0], bytes);
                return;
            }
            let mut buf = [0u8; 16 * INITIAL_BLOCKS];
            for (b, chunk) in buf.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                *chunk = counter_block(row, col, b as u64);
            }
            host::ecb(&self.rk[0], &mut buf);
            for i in 0..D {
                dst.add(i)
                    .write(u64::from_le_bytes(buf[8 * i..8 * i + 8].try_into().unwrap()));
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            bitslice::ctr_32_into_128(&self.bs_rk, row, col, dst);
            return;
        }
        #[allow(unreachable_code)]
        self.ctr_32_portable_into(row, col, dst);
    }

    /// Generate the initial 64 little-endian `u64` candidates from blocks `0..32` using the
    /// fastest available back end.
    #[inline]
    fn ctr_32(&self, row: u32, col: u32) -> [u64; D] {
        let mut out = core::mem::MaybeUninit::<[u64; D]>::uninit();
        // SAFETY: `out` has room for `D` `u64`s and `ctr_32_into` initializes all `D` elements.
        unsafe {
            self.ctr_32_into(row, col, out.as_mut_ptr() as *mut u64);
            out.assume_init()
        }
    }

    /// Portable constant-table generator for blocks `0..32`, precomputing the constant Round-0,
    /// Round-1, and Round-2 state components shared across all 32 counter blocks `(row, col, 0..32)`.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `D` (`64`) `u64` values.
    #[inline]
    unsafe fn ctr_32_portable_into(&self, row: u32, col: u32, dst: *mut u64) {
        let rk = &self.rk_words;
        // Counter block `(row, col, b)` for `b < 32` in big-endian `u32` words:
        // `[row.swap_bytes(), col.swap_bytes(), (b as u32) << 24, 0]`.
        let s0_0 = row.swap_bytes() ^ rk[0][0];
        let s1_0 = col.swap_bytes() ^ rk[0][1];
        let s2_base = rk[0][2];
        let s3_0 = rk[0][3];

        // After Round 1, `s0`, `s1`, and `s3` are identical across all `b in 0..32`, and `s2`
        // varies only via `TE0[(b as usize) ^ s2_top]`.
        let r1 = &rk[1];
        let r1_s0 = TE0[(s0_0 >> 24) as usize]
            ^ TE1[((s1_0 >> 16) & 0xff) as usize]
            ^ TE2[((s2_base >> 8) & 0xff) as usize]
            ^ TE3[(s3_0 & 0xff) as usize]
            ^ r1[0];
        let r1_s1 = TE0[(s1_0 >> 24) as usize]
            ^ TE1[((s2_base >> 16) & 0xff) as usize]
            ^ TE2[((s3_0 >> 8) & 0xff) as usize]
            ^ TE3[(s0_0 & 0xff) as usize]
            ^ r1[1];
        let r1_s2_tail = TE1[((s3_0 >> 16) & 0xff) as usize]
            ^ TE2[((s0_0 >> 8) & 0xff) as usize]
            ^ TE3[(s1_0 & 0xff) as usize]
            ^ r1[2];
        let r1_s3 = TE0[(s3_0 >> 24) as usize]
            ^ TE1[((s0_0 >> 16) & 0xff) as usize]
            ^ TE2[((s1_0 >> 8) & 0xff) as usize]
            ^ TE3[(s2_base & 0xff) as usize]
            ^ r1[3];
        let s2_top = (s2_base >> 24) as usize;

        // Round 2 therefore needs only 4 T-table lookups on `s2` instead of 16.
        let r2 = &rk[2];
        let r2_b0 = TE0[(r1_s0 >> 24) as usize]
            ^ TE1[((r1_s1 >> 16) & 0xff) as usize]
            ^ TE3[(r1_s3 & 0xff) as usize]
            ^ r2[0];
        let r2_b1 = TE0[(r1_s1 >> 24) as usize]
            ^ TE2[((r1_s3 >> 8) & 0xff) as usize]
            ^ TE3[(r1_s0 & 0xff) as usize]
            ^ r2[1];
        let r2_b2 = TE1[((r1_s3 >> 16) & 0xff) as usize]
            ^ TE2[((r1_s0 >> 8) & 0xff) as usize]
            ^ TE3[(r1_s1 & 0xff) as usize]
            ^ r2[2];
        let r2_b3 = TE0[(r1_s3 >> 24) as usize]
            ^ TE1[((r1_s0 >> 16) & 0xff) as usize]
            ^ TE2[((r1_s1 >> 8) & 0xff) as usize]
            ^ r2[3];

        let r10 = &rk[10];
        for b in 0..INITIAL_BLOCKS {
            let r1_s2 = TE0[b ^ s2_top] ^ r1_s2_tail;
            let mut s0 = r2_b0 ^ TE2[((r1_s2 >> 8) & 0xff) as usize];
            let mut s1 = r2_b1 ^ TE1[((r1_s2 >> 16) & 0xff) as usize];
            let mut s2 = r2_b2 ^ TE0[(r1_s2 >> 24) as usize];
            let mut s3 = r2_b3 ^ TE3[(r1_s2 & 0xff) as usize];

            for round in &rk[3..10] {
                let t0 = TE0[(s0 >> 24) as usize]
                    ^ TE1[((s1 >> 16) & 0xff) as usize]
                    ^ TE2[((s2 >> 8) & 0xff) as usize]
                    ^ TE3[(s3 & 0xff) as usize]
                    ^ round[0];
                let t1 = TE0[(s1 >> 24) as usize]
                    ^ TE1[((s2 >> 16) & 0xff) as usize]
                    ^ TE2[((s3 >> 8) & 0xff) as usize]
                    ^ TE3[(s0 & 0xff) as usize]
                    ^ round[1];
                let t2 = TE0[(s2 >> 24) as usize]
                    ^ TE1[((s3 >> 16) & 0xff) as usize]
                    ^ TE2[((s0 >> 8) & 0xff) as usize]
                    ^ TE3[(s1 & 0xff) as usize]
                    ^ round[2];
                let t3 = TE0[(s3 >> 24) as usize]
                    ^ TE1[((s0 >> 16) & 0xff) as usize]
                    ^ TE2[((s1 >> 8) & 0xff) as usize]
                    ^ TE3[(s2 & 0xff) as usize]
                    ^ round[3];
                s0 = t0;
                s1 = t1;
                s2 = t2;
                s3 = t3;
            }

            let t0 = (((SBOX[(s0 >> 24) as usize] as u32) << 24)
                | ((SBOX[((s1 >> 16) & 0xff) as usize] as u32) << 16)
                | ((SBOX[((s2 >> 8) & 0xff) as usize] as u32) << 8)
                | (SBOX[(s3 & 0xff) as usize] as u32))
                ^ r10[0];
            let t1 = (((SBOX[(s1 >> 24) as usize] as u32) << 24)
                | ((SBOX[((s2 >> 16) & 0xff) as usize] as u32) << 16)
                | ((SBOX[((s3 >> 8) & 0xff) as usize] as u32) << 8)
                | (SBOX[(s0 & 0xff) as usize] as u32))
                ^ r10[1];
            let t2 = (((SBOX[(s2 >> 24) as usize] as u32) << 24)
                | ((SBOX[((s3 >> 16) & 0xff) as usize] as u32) << 16)
                | ((SBOX[((s0 >> 8) & 0xff) as usize] as u32) << 8)
                | (SBOX[(s1 & 0xff) as usize] as u32))
                ^ r10[2];
            let t3 = (((SBOX[(s3 >> 24) as usize] as u32) << 24)
                | ((SBOX[((s0 >> 16) & 0xff) as usize] as u32) << 16)
                | ((SBOX[((s1 >> 8) & 0xff) as usize] as u32) << 8)
                | (SBOX[(s2 & 0xff) as usize] as u32))
                ^ r10[3];

            dst.add(2 * b)
                .write((t0.swap_bytes() as u64) | ((t1.swap_bytes() as u64) << 32));
            dst.add(2 * b + 1)
                .write((t2.swap_bytes() as u64) | ((t3.swap_bytes() as u64) << 32));
        }
    }

    /// Portable constant-table generator for blocks `0..32`.
    #[cfg(test)]
    fn ctr_32_portable(&self, row: u32, col: u32) -> [u64; D] {
        let mut out = [0u64; D];
        // SAFETY: `out` has `D` valid `u64` slots.
        unsafe { self.ctr_32_portable_into(row, col, out.as_mut_ptr()) };
        out
    }

    /// Fill `out` with consecutive AES-128-CTR blocks for `(row_start + i, col, 0)` using the
    /// fastest available back end (AES-NI 8-way, ARMv8 AES 4-way, or portable T-table).
    ///
    /// Panics if `out.len()` is not a multiple of 16 or if the row range overflows `u32`.
    #[inline]
    pub fn ctr_rows_bytes(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        let num_blocks = out.len() / 16;
        if num_blocks == 0 {
            return;
        }
        let last_offset = u32::try_from(num_blocks - 1)
            .expect("ctr_rows_bytes block count exceeds u32::MAX");
        assert!(
            row_start.checked_add(last_offset).is_some(),
            "ctr_rows_bytes row index overflows u32"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if vaes512_hw() {
                // SAFETY: AVX-512F + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes(&self.rk, row_start, col, out) };
                return;
            }
            if vaes256_hw() {
                // SAFETY: AVX2 + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes256(&self.rk, row_start, col, out) };
                return;
            }
            if aes_hw() {
                // SAFETY: AES-NI support was detected above, `out.len()` is a multiple of 16,
                // and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_aesni(&self.rk, row_start, col, out) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above, `out.len()` is a multiple of 16,
            // and `row_start + num_blocks - 1 <= u32::MAX`.
            unsafe { ctr_rows_bytes_aarch64(&self.rk, row_start, col, out) };
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if host::enabled() {
            host::ctr_rows(&self.rk[0], row_start, col, out);
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let done = bitslice::ctr_rows_bytes_128(&self.bs_rk, row_start, col, out);
            if done < out.len() {
                self.ctr_rows_bytes_portable(row_start + (done / 16) as u32, col, &mut out[done..]);
            }
            return;
        }
        #[allow(unreachable_code)]
        self.ctr_rows_bytes_portable(row_start, col, out);
    }

    /// Portable constant-table generator for consecutive row counter blocks `(row_start + i, col, 0)`.
    pub fn ctr_rows_bytes_portable(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        for (i, chunk) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let offset = u32::try_from(i).expect("ctr_rows_bytes block count exceeds u32::MAX");
            let row = row_start
                .checked_add(offset)
                .expect("ctr_rows_bytes row index overflows u32");
            let ct = self.encrypt_block_portable(counter_block(row, col, 0));
            chunk.copy_from_slice(&ct);
        }
    }

    /// Expand one uniform ring element in `R_q` for matrix coordinates `(row, col)`.
    #[inline]
    pub fn expand_ring_elt(&self, row: usize, col: usize) -> Rq {
        let mut out = Rq::zero();
        self.expand_ring_elt_into(row, col, &mut out);
        out
    }

    /// Expand one uniform ring element in `R_q` directly into `dst` without intermediate stack copies.
    #[inline]
    pub fn expand_ring_elt_into(&self, row: usize, col: usize, dst: &mut Rq) {
        let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
        let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
        // SAFETY: `dst.0` is `[F; D]` which has identical size and alignment to `[u64; D]`.
        unsafe {
            let ptr = dst.0.as_mut_ptr() as *mut u64;
            self.ctr_32_into(row_u32, col_u32, ptr);
            let buf = &mut *(ptr as *mut [u64; D]);
            if !all_below_p(buf) {
                let mut extra = ExtraCandidates::new(self, row_u32, col_u32);
                replace_rejected(buf, &mut || extra.next());
            }
        }
    }

    /// Expand one uniform ring element directly in the incomplete NTT (CRT-slot) domain
    /// for matrix coordinates `(row, col)`.
    ///
    /// Maps the AES-128-CTR stream with exact rejection sampling into `[0, P)` for every slot
    /// coordinate, matching [`Self::expand_ring_elt`] without applying a forward NTT.
    #[inline]
    pub fn expand_rq_ntt(&self, row: usize, col: usize) -> RqNtt {
        let mut out = core::mem::MaybeUninit::<RqNtt>::uninit();
        // SAFETY: `expand_rq_ntt_raw` initializes all `D` field elements of `out`.
        unsafe {
            self.expand_rq_ntt_raw(row, col, out.as_mut_ptr() as *mut u64);
            out.assume_init()
        }
    }

    /// Expand one uniform evaluation-domain ring element directly into `dst`.
    #[inline]
    pub fn expand_rq_ntt_into(&self, row: usize, col: usize, dst: &mut RqNtt) {
        // SAFETY: `dst.0` is `[F; D]` which has identical size and alignment to `[u64; D]`.
        unsafe {
            self.expand_rq_ntt_raw(row, col, dst.0.as_mut_ptr() as *mut u64);
        }
    }

    #[inline]
    unsafe fn expand_rq_ntt_raw(&self, row: usize, col: usize, dst: *mut u64) {
        let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
        let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
        self.ctr_32_into(row_u32, col_u32, dst);
        let buf = &mut *(dst as *mut [u64; D]);
        if !all_below_p(buf) {
            let mut extra = ExtraCandidates::new(self, row_u32, col_u32);
            replace_rejected(buf, &mut || extra.next());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aesni(rk: &[[u8; 16]; 11], block: [u8; 16]) -> [u8; 16] {
    use core::arch::x86_64::*;

    let mut s = _mm_xor_si128(
        _mm_loadu_si128(block.as_ptr() as *const __m128i),
        _mm_loadu_si128(rk[0].as_ptr() as *const __m128i),
    );
    for round_key in &rk[1..10] {
        s = _mm_aesenc_si128(s, _mm_loadu_si128(round_key.as_ptr() as *const __m128i));
    }
    s = _mm_aesenclast_si128(s, _mm_loadu_si128(rk[10].as_ptr() as *const __m128i));

    let mut out = [0u8; 16];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, s);
    out
}

/// Encrypt 8 independent counter blocks starting at `base_block` with interleaved AES-NI rounds
/// and store the 16 resulting little-endian `u64` candidates into `dst`.
///
/// Kept out of line so register allocation sees exactly 8 live AES states (`xmm0..xmm7`) with
/// zero spills and emits 8-way interleaved `aesenc` rounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline(never)]
unsafe fn ctr_8_aesni(
    rk: &[[u8; 16]; 11],
    row: u32,
    col: u32,
    base_block: u32,
    dst: *mut u64,
) {
    use core::arch::x86_64::*;

    let c0 = _mm_set_epi32(0, base_block as i32, col as i32, row as i32);
    let step1 = _mm_set_epi32(0, 1, 0, 0);
    let step2 = _mm_set_epi32(0, 2, 0, 0);
    let step4 = _mm_set_epi32(0, 4, 0, 0);
    let c1 = _mm_add_epi32(c0, step1);
    let c2 = _mm_add_epi32(c0, step2);
    let c3 = _mm_add_epi32(c1, step2);
    let c4 = _mm_add_epi32(c0, step4);
    let c5 = _mm_add_epi32(c1, step4);
    let c6 = _mm_add_epi32(c2, step4);
    let c7 = _mm_add_epi32(c3, step4);

    let k0 = _mm_loadu_si128(rk[0].as_ptr() as *const __m128i);
    let mut s0 = _mm_xor_si128(c0, k0);
    let mut s1 = _mm_xor_si128(c1, k0);
    let mut s2 = _mm_xor_si128(c2, k0);
    let mut s3 = _mm_xor_si128(c3, k0);
    let mut s4 = _mm_xor_si128(c4, k0);
    let mut s5 = _mm_xor_si128(c5, k0);
    let mut s6 = _mm_xor_si128(c6, k0);
    let mut s7 = _mm_xor_si128(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm_loadu_si128(round_key.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, kr);
        s1 = _mm_aesenc_si128(s1, kr);
        s2 = _mm_aesenc_si128(s2, kr);
        s3 = _mm_aesenc_si128(s3, kr);
        s4 = _mm_aesenc_si128(s4, kr);
        s5 = _mm_aesenc_si128(s5, kr);
        s6 = _mm_aesenc_si128(s6, kr);
        s7 = _mm_aesenc_si128(s7, kr);
    }

    let k10 = _mm_loadu_si128(rk[10].as_ptr() as *const __m128i);
    s0 = _mm_aesenclast_si128(s0, k10);
    s1 = _mm_aesenclast_si128(s1, k10);
    s2 = _mm_aesenclast_si128(s2, k10);
    s3 = _mm_aesenclast_si128(s3, k10);
    s4 = _mm_aesenclast_si128(s4, k10);
    s5 = _mm_aesenclast_si128(s5, k10);
    s6 = _mm_aesenclast_si128(s6, k10);
    s7 = _mm_aesenclast_si128(s7, k10);

    // x86_64 is little-endian, so storing each 128-bit ciphertext block into two u64 slots
    // yields the exact two little-endian 64-bit candidates.
    _mm_storeu_si128(dst as *mut __m128i, s0);
    _mm_storeu_si128(dst.add(2) as *mut __m128i, s1);
    _mm_storeu_si128(dst.add(4) as *mut __m128i, s2);
    _mm_storeu_si128(dst.add(6) as *mut __m128i, s3);
    _mm_storeu_si128(dst.add(8) as *mut __m128i, s4);
    _mm_storeu_si128(dst.add(10) as *mut __m128i, s5);
    _mm_storeu_si128(dst.add(12) as *mut __m128i, s6);
    _mm_storeu_si128(dst.add(14) as *mut __m128i, s7);
}

/// Generate 32 AES-128-CTR blocks (64 little-endian `u64` candidates) on x86_64 AES-NI,
/// interleaving 8 independent blocks per batch to keep the AES pipeline saturated.
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "aes")]
unsafe fn ctr_32_aesni(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    ctr_8_aesni(rk, row, col, 0, dst);
    ctr_8_aesni(rk, row, col, 8, dst.add(16));
    ctr_8_aesni(rk, row, col, 16, dst.add(32));
    ctr_8_aesni(rk, row, col, 24, dst.add(48));
    // SAFETY: All 64 u64 slots (4 batches of 16 u64s) were written above.
    out.assume_init()
}

/// Encrypt 8 independent counter blocks `(row_base + 0..8, col, 0)` with interleaved AES-NI
/// rounds and store the 128 raw ciphertext bytes into `dst`.
///
/// Kept out of line so register allocation sees exactly 8 live AES states (`xmm0..xmm7`) with
/// zero spills and emits 8-way interleaved `aesenc` rounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline(never)]
unsafe fn ctr_8_rows_aesni(rk: &[[u8; 16]; 11], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c0 = _mm_set_epi32(0, 0, col as i32, row_base as i32);
    let step1 = _mm_set_epi32(0, 0, 0, 1);
    let step2 = _mm_set_epi32(0, 0, 0, 2);
    let step4 = _mm_set_epi32(0, 0, 0, 4);
    let c1 = _mm_add_epi32(c0, step1);
    let c2 = _mm_add_epi32(c0, step2);
    let c3 = _mm_add_epi32(c1, step2);
    let c4 = _mm_add_epi32(c0, step4);
    let c5 = _mm_add_epi32(c1, step4);
    let c6 = _mm_add_epi32(c2, step4);
    let c7 = _mm_add_epi32(c3, step4);

    let k0 = _mm_loadu_si128(rk[0].as_ptr() as *const __m128i);
    let mut s0 = _mm_xor_si128(c0, k0);
    let mut s1 = _mm_xor_si128(c1, k0);
    let mut s2 = _mm_xor_si128(c2, k0);
    let mut s3 = _mm_xor_si128(c3, k0);
    let mut s4 = _mm_xor_si128(c4, k0);
    let mut s5 = _mm_xor_si128(c5, k0);
    let mut s6 = _mm_xor_si128(c6, k0);
    let mut s7 = _mm_xor_si128(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm_loadu_si128(round_key.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, kr);
        s1 = _mm_aesenc_si128(s1, kr);
        s2 = _mm_aesenc_si128(s2, kr);
        s3 = _mm_aesenc_si128(s3, kr);
        s4 = _mm_aesenc_si128(s4, kr);
        s5 = _mm_aesenc_si128(s5, kr);
        s6 = _mm_aesenc_si128(s6, kr);
        s7 = _mm_aesenc_si128(s7, kr);
    }

    let k10 = _mm_loadu_si128(rk[10].as_ptr() as *const __m128i);
    s0 = _mm_aesenclast_si128(s0, k10);
    s1 = _mm_aesenclast_si128(s1, k10);
    s2 = _mm_aesenclast_si128(s2, k10);
    s3 = _mm_aesenclast_si128(s3, k10);
    s4 = _mm_aesenclast_si128(s4, k10);
    s5 = _mm_aesenclast_si128(s5, k10);
    s6 = _mm_aesenclast_si128(s6, k10);
    s7 = _mm_aesenclast_si128(s7, k10);

    _mm_storeu_si128(dst as *mut __m128i, s0);
    _mm_storeu_si128(dst.add(16) as *mut __m128i, s1);
    _mm_storeu_si128(dst.add(32) as *mut __m128i, s2);
    _mm_storeu_si128(dst.add(48) as *mut __m128i, s3);
    _mm_storeu_si128(dst.add(64) as *mut __m128i, s4);
    _mm_storeu_si128(dst.add(80) as *mut __m128i, s5);
    _mm_storeu_si128(dst.add(96) as *mut __m128i, s6);
    _mm_storeu_si128(dst.add(112) as *mut __m128i, s7);
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` on x86_64 AES-NI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aesni(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 128 <= out.len() {
        ctr_8_rows_aesni(rk, row, col, ptr.add(off));
        off += 128;
        row = row.wrapping_add(8);
    }
    while off < out.len() {
        let ct = encrypt_block_aesni(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// Encrypt 16 independent counter blocks starting at `base_block` with 8-YMM interleaved 256-bit
/// VAES rounds and store the 32 resulting little-endian `u64` candidates into `dst`.
///
/// Kept out of line so register allocation holds all 8 YMM AES states (`ymm0..ymm7`) without
/// spilling and emits VEX-encoded 256-bit `vaesenc` instructions without any AVX-512 state.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline(never)]
unsafe fn ctr_16_vaes256(
    rk: &[[u8; 16]; 11],
    row: u32,
    col: u32,
    base_block: u32,
    dst: *mut u64,
) {
    use core::arch::x86_64::*;

    let r = row as i32;
    let c = col as i32;
    let b0 = base_block as i32;
    let b1 = base_block.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, b1, c, r, 0, b0, c, r);
    let step2 = _mm256_set_epi32(0, 2, 0, 0, 0, 2, 0, 0);
    let step4 = _mm256_set_epi32(0, 4, 0, 0, 0, 4, 0, 0);
    let step8 = _mm256_set_epi32(0, 8, 0, 0, 0, 8, 0, 0);

    let c1 = _mm256_add_epi32(c0, step2);
    let c2 = _mm256_add_epi32(c0, step4);
    let c3 = _mm256_add_epi32(c1, step4);
    let c4 = _mm256_add_epi32(c0, step8);
    let c5 = _mm256_add_epi32(c1, step8);
    let c6 = _mm256_add_epi32(c2, step8);
    let c7 = _mm256_add_epi32(c3, step8);

    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm256_xor_si256(c0, k0);
    let mut s1 = _mm256_xor_si256(c1, k0);
    let mut s2 = _mm256_xor_si256(c2, k0);
    let mut s3 = _mm256_xor_si256(c3, k0);
    let mut s4 = _mm256_xor_si256(c4, k0);
    let mut s5 = _mm256_xor_si256(c5, k0);
    let mut s6 = _mm256_xor_si256(c6, k0);
    let mut s7 = _mm256_xor_si256(c7, k0);

    for round_key in &rk[1..10] {
        let kr =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm256_aesenc_epi128(s0, kr);
        s1 = _mm256_aesenc_epi128(s1, kr);
        s2 = _mm256_aesenc_epi128(s2, kr);
        s3 = _mm256_aesenc_epi128(s3, kr);
        s4 = _mm256_aesenc_epi128(s4, kr);
        s5 = _mm256_aesenc_epi128(s5, kr);
        s6 = _mm256_aesenc_epi128(s6, kr);
        s7 = _mm256_aesenc_epi128(s7, kr);
    }

    let k10 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm256_aesenclast_epi128(s0, k10);
    s1 = _mm256_aesenclast_epi128(s1, k10);
    s2 = _mm256_aesenclast_epi128(s2, k10);
    s3 = _mm256_aesenclast_epi128(s3, k10);
    s4 = _mm256_aesenclast_epi128(s4, k10);
    s5 = _mm256_aesenclast_epi128(s5, k10);
    s6 = _mm256_aesenclast_epi128(s6, k10);
    s7 = _mm256_aesenclast_epi128(s7, k10);

    _mm256_storeu_si256(dst as *mut __m256i, s0);
    _mm256_storeu_si256(dst.add(4) as *mut __m256i, s1);
    _mm256_storeu_si256(dst.add(8) as *mut __m256i, s2);
    _mm256_storeu_si256(dst.add(12) as *mut __m256i, s3);
    _mm256_storeu_si256(dst.add(16) as *mut __m256i, s4);
    _mm256_storeu_si256(dst.add(20) as *mut __m256i, s5);
    _mm256_storeu_si256(dst.add(24) as *mut __m256i, s6);
    _mm256_storeu_si256(dst.add(28) as *mut __m256i, s7);
}

/// Generate all 32 AES-128-CTR blocks (`64` little-endian `u64` candidates) using two 8-YMM
/// (16-block) interleaved 256-bit VAES passes.
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,vaes")]
unsafe fn ctr_32_vaes256(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    ctr_16_vaes256(rk, row, col, 0, dst);
    ctr_16_vaes256(rk, row, col, 16, dst.add(32));
    // SAFETY: All 64 u64 slots (two 16-block batches) were written above.
    out.assume_init()
}

/// Encrypt 16 consecutive row counter blocks `(row_base + 0..16, col, 0)` with 8-YMM interleaved
/// 256-bit VAES rounds and store the 256 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline(never)]
unsafe fn ctr_16_rows_vaes256(rk: &[[u8; 16]; 11], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let r0 = row_base as i32;
    let r1 = row_base.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, 0, c, r1, 0, 0, c, r0);
    let step2 = _mm256_set_epi32(0, 0, 0, 2, 0, 0, 0, 2);
    let step4 = _mm256_set_epi32(0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm256_set_epi32(0, 0, 0, 8, 0, 0, 0, 8);

    let c1 = _mm256_add_epi32(c0, step2);
    let c2 = _mm256_add_epi32(c0, step4);
    let c3 = _mm256_add_epi32(c1, step4);
    let c4 = _mm256_add_epi32(c0, step8);
    let c5 = _mm256_add_epi32(c1, step8);
    let c6 = _mm256_add_epi32(c2, step8);
    let c7 = _mm256_add_epi32(c3, step8);

    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm256_xor_si256(c0, k0);
    let mut s1 = _mm256_xor_si256(c1, k0);
    let mut s2 = _mm256_xor_si256(c2, k0);
    let mut s3 = _mm256_xor_si256(c3, k0);
    let mut s4 = _mm256_xor_si256(c4, k0);
    let mut s5 = _mm256_xor_si256(c5, k0);
    let mut s6 = _mm256_xor_si256(c6, k0);
    let mut s7 = _mm256_xor_si256(c7, k0);

    for round_key in &rk[1..10] {
        let kr =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm256_aesenc_epi128(s0, kr);
        s1 = _mm256_aesenc_epi128(s1, kr);
        s2 = _mm256_aesenc_epi128(s2, kr);
        s3 = _mm256_aesenc_epi128(s3, kr);
        s4 = _mm256_aesenc_epi128(s4, kr);
        s5 = _mm256_aesenc_epi128(s5, kr);
        s6 = _mm256_aesenc_epi128(s6, kr);
        s7 = _mm256_aesenc_epi128(s7, kr);
    }

    let k10 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm256_aesenclast_epi128(s0, k10);
    s1 = _mm256_aesenclast_epi128(s1, k10);
    s2 = _mm256_aesenclast_epi128(s2, k10);
    s3 = _mm256_aesenclast_epi128(s3, k10);
    s4 = _mm256_aesenclast_epi128(s4, k10);
    s5 = _mm256_aesenclast_epi128(s5, k10);
    s6 = _mm256_aesenclast_epi128(s6, k10);
    s7 = _mm256_aesenclast_epi128(s7, k10);

    _mm256_storeu_si256(dst as *mut __m256i, s0);
    _mm256_storeu_si256(dst.add(32) as *mut __m256i, s1);
    _mm256_storeu_si256(dst.add(64) as *mut __m256i, s2);
    _mm256_storeu_si256(dst.add(96) as *mut __m256i, s3);
    _mm256_storeu_si256(dst.add(128) as *mut __m256i, s4);
    _mm256_storeu_si256(dst.add(160) as *mut __m256i, s5);
    _mm256_storeu_si256(dst.add(192) as *mut __m256i, s6);
    _mm256_storeu_si256(dst.add(224) as *mut __m256i, s7);
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` using 256-bit VAES
/// (16 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes256(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 256 <= out.len() {
        ctr_16_rows_vaes256(rk, row, col, ptr.add(off));
        off += 256;
        row = row.wrapping_add(16);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni(rk, row, col, &mut out[off..]);
    }
}

/// Generate all 32 AES-128-CTR blocks (`64` little-endian `u64` candidates) in a single
/// 8-ZMM (32-block) interleaved AVX-512 VAES pass directly into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes")]
#[inline(never)]
unsafe fn ctr_32_vaes_into(rk: &[[u8; 16]; 11], row: u32, col: u32, dst: *mut u64) {
    use core::arch::x86_64::*;

    let r = row as i32;
    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 3, c, r,
        0, 2, c, r,
        0, 1, c, r,
        0, 0, c, r,
    );
    let step4 = _mm512_set_epi32(0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0);
    let step8 = _mm512_set_epi32(0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0);
    let step16 = _mm512_set_epi32(0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k10 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k10);
    s1 = _mm512_aesenclast_epi128(s1, k10);
    s2 = _mm512_aesenclast_epi128(s2, k10);
    s3 = _mm512_aesenclast_epi128(s3, k10);
    s4 = _mm512_aesenclast_epi128(s4, k10);
    s5 = _mm512_aesenclast_epi128(s5, k10);
    s6 = _mm512_aesenclast_epi128(s6, k10);
    s7 = _mm512_aesenclast_epi128(s7, k10);

    _mm512_storeu_si512(dst as *mut __m512i, s0);
    _mm512_storeu_si512(dst.add(8) as *mut __m512i, s1);
    _mm512_storeu_si512(dst.add(16) as *mut __m512i, s2);
    _mm512_storeu_si512(dst.add(24) as *mut __m512i, s3);
    _mm512_storeu_si512(dst.add(32) as *mut __m512i, s4);
    _mm512_storeu_si512(dst.add(40) as *mut __m512i, s5);
    _mm512_storeu_si512(dst.add(48) as *mut __m512i, s6);
    _mm512_storeu_si512(dst.add(56) as *mut __m512i, s7);
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx512f,vaes")]
unsafe fn ctr_32_vaes(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    let mut out = MaybeUninit::<[u64; D]>::uninit();
    ctr_32_vaes_into(rk, row, col, out.as_mut_ptr() as *mut u64);
    out.assume_init()
}

/// Encrypt 32 consecutive row counter blocks `(row_base + 0..32, col, 0)` with 8-ZMM interleaved
/// AVX-512 VAES rounds and store the 512 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes")]
#[inline(never)]
unsafe fn ctr_32_rows_vaes(rk: &[[u8; 16]; 11], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 0, c, row_base.wrapping_add(3) as i32,
        0, 0, c, row_base.wrapping_add(2) as i32,
        0, 0, c, row_base.wrapping_add(1) as i32,
        0, 0, c, row_base as i32,
    );
    let step4 = _mm512_set_epi32(0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm512_set_epi32(0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8);
    let step16 = _mm512_set_epi32(0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k10 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k10);
    s1 = _mm512_aesenclast_epi128(s1, k10);
    s2 = _mm512_aesenclast_epi128(s2, k10);
    s3 = _mm512_aesenclast_epi128(s3, k10);
    s4 = _mm512_aesenclast_epi128(s4, k10);
    s5 = _mm512_aesenclast_epi128(s5, k10);
    s6 = _mm512_aesenclast_epi128(s6, k10);
    s7 = _mm512_aesenclast_epi128(s7, k10);

    _mm512_storeu_si512(dst as *mut __m512i, s0);
    _mm512_storeu_si512(dst.add(64) as *mut __m512i, s1);
    _mm512_storeu_si512(dst.add(128) as *mut __m512i, s2);
    _mm512_storeu_si512(dst.add(192) as *mut __m512i, s3);
    _mm512_storeu_si512(dst.add(256) as *mut __m512i, s4);
    _mm512_storeu_si512(dst.add(320) as *mut __m512i, s5);
    _mm512_storeu_si512(dst.add(384) as *mut __m512i, s6);
    _mm512_storeu_si512(dst.add(448) as *mut __m512i, s7);
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` using AVX-512 VAES
/// (32 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 512 <= out.len() {
        ctr_32_rows_vaes(rk, row, col, ptr.add(off));
        off += 512;
        row = row.wrapping_add(32);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni(rk, row, col, &mut out[off..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aarch64(rk: &[[u8; 16]; 11], block: [u8; 16]) -> [u8; 16] {
    use core::arch::aarch64::*;

    // ARMv8 AESE performs AddRoundKey before ShiftRows and SubBytes, so rounds 0..9 apply
    // AESE(s, k[r]) followed by AESMC, round 9 applies AESE(s, k[9]), and the final step XORs k[10].
    let mut s = vld1q_u8(block.as_ptr());
    for round_key in &rk[..9] {
        let kr = vld1q_u8(round_key.as_ptr());
        s = vaesmcq_u8(vaeseq_u8(s, kr));
    }
    s = vaeseq_u8(s, vld1q_u8(rk[9].as_ptr()));
    s = veorq_u8(s, vld1q_u8(rk[10].as_ptr()));

    let mut out = [0u8; 16];
    vst1q_u8(out.as_mut_ptr(), s);
    out
}

/// Generate 32 AES-128-CTR blocks (`64` little-endian `u64` candidates) directly into `dst` on
/// little-endian `aarch64` AES using 8-way interleaved rounds with counters built in registers.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_32_aarch64_into(rk: &[[u8; 16]; 11], row: u32, col: u32, dst: *mut u64) {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
    ];

    let base = vreinterpretq_u32_u8(vld1q_u8(counter_block(row, col, 0).as_ptr()));
    let dst_u8 = dst as *mut u8;
    for batch in 0..4u32 {
        let blk0 = batch * 8;
        let mut s: [uint8x16_t; 8] = core::array::from_fn(|i| {
            vreinterpretq_u8_u32(vsetq_lane_u32::<2>(blk0 + i as u32, base))
        });
        for &kr in &k[..9] {
            s[0] = vaesmcq_u8(vaeseq_u8(s[0], kr));
            s[1] = vaesmcq_u8(vaeseq_u8(s[1], kr));
            s[2] = vaesmcq_u8(vaeseq_u8(s[2], kr));
            s[3] = vaesmcq_u8(vaeseq_u8(s[3], kr));
            s[4] = vaesmcq_u8(vaeseq_u8(s[4], kr));
            s[5] = vaesmcq_u8(vaeseq_u8(s[5], kr));
            s[6] = vaesmcq_u8(vaeseq_u8(s[6], kr));
            s[7] = vaesmcq_u8(vaeseq_u8(s[7], kr));
        }
        let byte_off = (batch as usize) * 128;
        for (i, si) in s.iter().enumerate() {
            vst1q_u8(
                dst_u8.add(byte_off + 16 * i),
                veorq_u8(vaeseq_u8(*si, k[9]), k[10]),
            );
        }
    }
}

/// Generate 32 AES-128-CTR blocks (64 little-endian `u64` candidates) on aarch64 AES,
/// interleaving 4 independent blocks per batch while keeping AESE+AESMC pairs adjacent for
/// macro-op fusion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_32_aarch64(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
    ];

    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    for batch in 0..8 {
        let base = (batch * 4) as u64;
        let b0 = counter_block(row, col, base);
        let b1 = counter_block(row, col, base + 1);
        let b2 = counter_block(row, col, base + 2);
        let b3 = counter_block(row, col, base + 3);

        let mut s0 = vld1q_u8(b0.as_ptr());
        let mut s1 = vld1q_u8(b1.as_ptr());
        let mut s2 = vld1q_u8(b2.as_ptr());
        let mut s3 = vld1q_u8(b3.as_ptr());

        for &kr in &k[..9] {
            s0 = vaesmcq_u8(vaeseq_u8(s0, kr));
            s1 = vaesmcq_u8(vaeseq_u8(s1, kr));
            s2 = vaesmcq_u8(vaeseq_u8(s2, kr));
            s3 = vaesmcq_u8(vaeseq_u8(s3, kr));
        }

        s0 = vaeseq_u8(s0, k[9]);
        s1 = vaeseq_u8(s1, k[9]);
        s2 = vaeseq_u8(s2, k[9]);
        s3 = vaeseq_u8(s3, k[9]);

        s0 = veorq_u8(s0, k[10]);
        s1 = veorq_u8(s1, k[10]);
        s2 = veorq_u8(s2, k[10]);
        s3 = veorq_u8(s3, k[10]);

        let mut ct = [[0u8; 16]; 4];
        vst1q_u8(ct[0].as_mut_ptr(), s0);
        vst1q_u8(ct[1].as_mut_ptr(), s1);
        vst1q_u8(ct[2].as_mut_ptr(), s2);
        vst1q_u8(ct[3].as_mut_ptr(), s3);

        let off = batch * 8;
        for (j, block) in ct.iter().enumerate() {
            dst.add(off + 2 * j)
                .write(u64::from_le_bytes(block[0..8].try_into().unwrap()));
            dst.add(off + 2 * j + 1)
                .write(u64::from_le_bytes(block[8..16].try_into().unwrap()));
        }
    }

    // SAFETY: All 64 u64 slots (8 batches of 8 u64s) were written above.
    out.assume_init()
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` on aarch64 AES,
/// interleaving 4 independent blocks per batch while keeping AESE+AESMC pairs adjacent for
/// macro-op fusion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aarch64(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
    ];

    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    #[cfg(target_endian = "little")]
    if crate::rel::l0_kernels::a64_l0_aes() == crate::rel::l0_kernels::A64L0Aes::EightWay {
        let base = vreinterpretq_u32_u8(vld1q_u8(counter_block(0, col, 0).as_ptr()));
        while off + 128 <= out.len() {
            let mut s: [uint8x16_t; 8] = core::array::from_fn(|i| {
                vreinterpretq_u8_u32(vsetq_lane_u32::<0>(row.wrapping_add(i as u32), base))
            });
            for &kr in &k[..9] {
                s[0] = vaesmcq_u8(vaeseq_u8(s[0], kr));
                s[1] = vaesmcq_u8(vaeseq_u8(s[1], kr));
                s[2] = vaesmcq_u8(vaeseq_u8(s[2], kr));
                s[3] = vaesmcq_u8(vaeseq_u8(s[3], kr));
                s[4] = vaesmcq_u8(vaeseq_u8(s[4], kr));
                s[5] = vaesmcq_u8(vaeseq_u8(s[5], kr));
                s[6] = vaesmcq_u8(vaeseq_u8(s[6], kr));
                s[7] = vaesmcq_u8(vaeseq_u8(s[7], kr));
            }
            for (i, si) in s.iter().enumerate() {
                vst1q_u8(ptr.add(off + 16 * i), veorq_u8(vaeseq_u8(*si, k[9]), k[10]));
            }
            off += 128;
            row = row.wrapping_add(8);
        }
    }
    while off + 64 <= out.len() {
        let b0 = counter_block(row, col, 0);
        let b1 = counter_block(row + 1, col, 0);
        let b2 = counter_block(row + 2, col, 0);
        let b3 = counter_block(row + 3, col, 0);

        let mut s0 = vld1q_u8(b0.as_ptr());
        let mut s1 = vld1q_u8(b1.as_ptr());
        let mut s2 = vld1q_u8(b2.as_ptr());
        let mut s3 = vld1q_u8(b3.as_ptr());

        for &kr in &k[..9] {
            s0 = vaesmcq_u8(vaeseq_u8(s0, kr));
            s1 = vaesmcq_u8(vaeseq_u8(s1, kr));
            s2 = vaesmcq_u8(vaeseq_u8(s2, kr));
            s3 = vaesmcq_u8(vaeseq_u8(s3, kr));
        }

        s0 = vaeseq_u8(s0, k[9]);
        s1 = vaeseq_u8(s1, k[9]);
        s2 = vaeseq_u8(s2, k[9]);
        s3 = vaeseq_u8(s3, k[9]);

        s0 = veorq_u8(s0, k[10]);
        s1 = veorq_u8(s1, k[10]);
        s2 = veorq_u8(s2, k[10]);
        s3 = veorq_u8(s3, k[10]);

        vst1q_u8(ptr.add(off), s0);
        vst1q_u8(ptr.add(off + 16), s1);
        vst1q_u8(ptr.add(off + 32), s2);
        vst1q_u8(ptr.add(off + 48), s3);

        off += 64;
        row = row.wrapping_add(4);
    }

    while off < out.len() {
        let ct = encrypt_block_aarch64(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// Micro-benchmark entry point comparing 4-way vs 8-way AES-128-CTR on AArch64 (`kernel_bench`).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[doc(hidden)]
pub fn bench_a64_aes_ctr(reps: usize, key: &Aes128Key) {
    use std::hint::black_box;
    use std::time::Instant;
    if !aes_hw() {
        return;
    }
    let best_ns = |mut f: Box<dyn FnMut()>| -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t0 = Instant::now();
            f();
            best = best.min(t0.elapsed().as_nanos() as f64);
        }
        best
    };
    let n = 8192u32;
    let mut buf = [0u64; D];
    let ns4 = best_ns(Box::new(|| {
        for col in 0..n {
            // SAFETY: `aes_hw()` verified AES support above.
            black_box(unsafe { ctr_32_aarch64(&key.rk, 0, col) });
        }
    }));
    let ns8 = best_ns(Box::new(|| {
        for col in 0..n {
            // SAFETY: `aes_hw()` verified AES support and `buf` holds `D` `u64`s.
            unsafe { ctr_32_aarch64_into(&key.rk, 0, col, buf.as_mut_ptr()) };
            black_box(&buf);
        }
    }));
    println!(
        "KB l0_aes128_ctr32 4way_ns={:.1} 8way_ns={:.1}",
        ns4 / n as f64,
        ns8 / n as f64
    );
}

/// Expanded AES-256 round keys (14 rounds, 15 round keys) for hardware and portable back ends.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Aes256Key {
    rk: [[u8; 16]; 15],
    rk_words: [[u32; 4]; 15],
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    bs_rk: [[bitslice::Lane128; 8]; 15],
}

impl Aes256Key {
    /// The 15 expanded round keys in byte form (for kernels that inline the AES rounds).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn round_keys(&self) -> &[[u8; 16]; 15] {
        &self.rk
    }

    /// Whether [`Aes256Key::ctr_rows_bytes`] runs on 256-bit VAES on this host, so a caller may
    /// inline the same rounds (honours `ZKD_NO_AES_CE=1` and never implies AVX-512).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn vaes256_ctr_available() -> bool {
        vaes256_hw()
    }

    /// Expand a 256-bit AES key into 15 round keys (FIPS-197 Section 5.2, `Nk = 8, Nr = 14`).
    pub fn new(key: [u8; 32]) -> Self {
        let mut w = [0u32; 60];
        for (i, word) in w.iter_mut().enumerate().take(8) {
            let off = i * 4;
            *word = u32::from_be_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
        }
        for i in 8..60 {
            let mut temp = w[i - 1];
            if i % 8 == 0 {
                temp = sub_word(temp.rotate_left(8)) ^ (u32::from(RCON[i / 8 - 1]) << 24);
            } else if i % 8 == 4 {
                temp = sub_word(temp);
            }
            w[i] = w[i - 8] ^ temp;
        }

        let mut rk = [[0u8; 16]; 15];
        let mut rk_words = [[0u32; 4]; 15];
        for r in 0..15 {
            let base = r * 4;
            let words = [w[base], w[base + 1], w[base + 2], w[base + 3]];
            rk_words[r] = words;
            for j in 0..4 {
                rk[r][j * 4..j * 4 + 4].copy_from_slice(&words[j].to_be_bytes());
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let bs_rk = bitslice::expand_round_keys::<15>(&rk);
        Self {
            rk,
            rk_words,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            bs_rk,
        }
    }

    /// Encrypt one 128-bit block with AES-256 using the fastest available back end.
    #[inline]
    pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        #[cfg(target_arch = "x86_64")]
        if aes_hw() {
            // SAFETY: AES-NI support was detected above.
            return unsafe { encrypt_block_aesni_256(&self.rk, block) };
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above.
            return unsafe { encrypt_block_aarch64_256(&self.rk, block) };
        }
        #[cfg(target_arch = "wasm32")]
        if host::enabled() {
            let mut b = block;
            host::ecb(&self.raw_key(), &mut b);
            return b;
        }
        self.encrypt_block_portable(block)
    }

    /// The 256-bit key (the first two round keys).
    #[cfg(target_arch = "wasm32")]
    fn raw_key(&self) -> [u8; 32] {
        let mut k = [0u8; 32];
        k[..16].copy_from_slice(&self.rk[0]);
        k[16..].copy_from_slice(&self.rk[1]);
        k
    }

    /// Portable constant-table (T-table) AES-256 single-block encryption (14 rounds).
    #[inline]
    pub fn encrypt_block_portable(&self, block: [u8; 16]) -> [u8; 16] {
        let rk = &self.rk_words;
        let mut s0 = u32::from_be_bytes([block[0], block[1], block[2], block[3]]) ^ rk[0][0];
        let mut s1 = u32::from_be_bytes([block[4], block[5], block[6], block[7]]) ^ rk[0][1];
        let mut s2 = u32::from_be_bytes([block[8], block[9], block[10], block[11]]) ^ rk[0][2];
        let mut s3 = u32::from_be_bytes([block[12], block[13], block[14], block[15]]) ^ rk[0][3];

        for round in &rk[1..14] {
            let t0 = TE0[(s0 >> 24) as usize]
                ^ TE1[((s1 >> 16) & 0xff) as usize]
                ^ TE2[((s2 >> 8) & 0xff) as usize]
                ^ TE3[(s3 & 0xff) as usize]
                ^ round[0];
            let t1 = TE0[(s1 >> 24) as usize]
                ^ TE1[((s2 >> 16) & 0xff) as usize]
                ^ TE2[((s3 >> 8) & 0xff) as usize]
                ^ TE3[(s0 & 0xff) as usize]
                ^ round[1];
            let t2 = TE0[(s2 >> 24) as usize]
                ^ TE1[((s3 >> 16) & 0xff) as usize]
                ^ TE2[((s0 >> 8) & 0xff) as usize]
                ^ TE3[(s1 & 0xff) as usize]
                ^ round[2];
            let t3 = TE0[(s3 >> 24) as usize]
                ^ TE1[((s0 >> 16) & 0xff) as usize]
                ^ TE2[((s1 >> 8) & 0xff) as usize]
                ^ TE3[(s2 & 0xff) as usize]
                ^ round[3];
            s0 = t0;
            s1 = t1;
            s2 = t2;
            s3 = t3;
        }

        let r14 = &rk[14];
        let t0 = ((SBOX[(s0 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s1 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s2 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s3 & 0xff) as usize] as u32);
        let t1 = ((SBOX[(s1 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s2 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s3 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s0 & 0xff) as usize] as u32);
        let t2 = ((SBOX[(s2 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s3 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s0 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s1 & 0xff) as usize] as u32);
        let t3 = ((SBOX[(s3 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s0 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s1 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s2 & 0xff) as usize] as u32);

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(t0 ^ r14[0]).to_be_bytes());
        out[4..8].copy_from_slice(&(t1 ^ r14[1]).to_be_bytes());
        out[8..12].copy_from_slice(&(t2 ^ r14[2]).to_be_bytes());
        out[12..16].copy_from_slice(&(t3 ^ r14[3]).to_be_bytes());
        out
    }

    /// Fill `out` with consecutive AES-256-CTR blocks for `(row_start + i, col, 0)` using the
    /// fastest available back end (AVX-512 VAES 32-way, VAES-256 16-way, AES-NI 8-way, ARMv8 AES
    /// 4-way, or portable T-table).
    ///
    /// Panics if `out.len()` is not a multiple of 16 or if the row range overflows `u32`.
    #[inline]
    pub fn ctr_rows_bytes(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        let num_blocks = out.len() / 16;
        if num_blocks == 0 {
            return;
        }
        let last_offset = u32::try_from(num_blocks - 1)
            .expect("ctr_rows_bytes block count exceeds u32::MAX");
        assert!(
            row_start.checked_add(last_offset).is_some(),
            "ctr_rows_bytes row index overflows u32"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if vaes512_hw() {
                // SAFETY: AVX-512F + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes_256(&self.rk, row_start, col, out) };
                return;
            }
            if vaes256_hw() {
                // SAFETY: AVX2 + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes256_256(&self.rk, row_start, col, out) };
                return;
            }
            if aes_hw() {
                // SAFETY: AES-NI support was detected above, `out.len()` is a multiple of 16,
                // and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_aesni_256(&self.rk, row_start, col, out) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above, `out.len()` is a multiple of 16,
            // and `row_start + num_blocks - 1 <= u32::MAX`.
            unsafe { ctr_rows_bytes_aarch64_256(&self.rk, row_start, col, out) };
            return;
        }
        #[cfg(target_arch = "wasm32")]
        if host::enabled() {
            host::ctr_rows(&self.raw_key(), row_start, col, out);
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let done = bitslice::ctr_rows_bytes_256(&self.bs_rk, row_start, col, out);
            if done < out.len() {
                self.ctr_rows_bytes_portable(row_start + (done / 16) as u32, col, &mut out[done..]);
            }
            return;
        }
        #[allow(unreachable_code)]
        self.ctr_rows_bytes_portable(row_start, col, out);
    }

    /// Portable constant-table AES-256-CTR generator for consecutive row counter blocks
    /// `(row_start + i, col, 0)`.
    pub fn ctr_rows_bytes_portable(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        let num_blocks = out.len() / 16;
        if num_blocks == 0 {
            return;
        }
        let last_off = u32::try_from(num_blocks - 1).expect("ctr_rows_bytes block count exceeds u32::MAX");
        assert!(
            row_start.checked_add(last_off).is_some(),
            "ctr_rows_bytes row index overflows u32"
        );
        let rk = &self.rk_words;
        let s1_0 = col.swap_bytes() ^ rk[0][1];
        let s2_0 = rk[0][2];
        let s3_0 = rk[0][3];

        // Precompute the `col`- and `block_idx = 0`-dependent Round-1 terms once across the entire
        // row stream, and recompute the upper-byte `row` terms only when `(row >> 8)` advances.
        let r1 = &rk[1];
        let r2 = &rk[2];
        let r14 = &rk[14];
        let c_r1_0 = TE1[((s1_0 >> 16) & 0xff) as usize]
            ^ TE2[((s2_0 >> 8) & 0xff) as usize]
            ^ TE3[(s3_0 & 0xff) as usize]
            ^ r1[0];
        let c_r1_1 = TE0[(s1_0 >> 24) as usize]
            ^ TE1[((s2_0 >> 16) & 0xff) as usize]
            ^ TE2[((s3_0 >> 8) & 0xff) as usize]
            ^ r1[1];
        let c_r1_2 = TE0[(s2_0 >> 24) as usize]
            ^ TE1[((s3_0 >> 16) & 0xff) as usize]
            ^ TE3[(s1_0 & 0xff) as usize]
            ^ r1[2];
        let c_r1_3 = TE0[(s3_0 >> 24) as usize]
            ^ TE2[((s1_0 >> 8) & 0xff) as usize]
            ^ TE3[(s2_0 & 0xff) as usize]
            ^ r1[3];

        let chunks = out.as_chunks_mut::<16>().0;
        let mut idx = 0usize;
        while idx < num_blocks {
            let row0 = row_start + idx as u32;
            let page_rem = (256usize - ((row0 & 0xff) as usize)).min(num_blocks - idx);
            let s0_base = (row0 & !0xff).swap_bytes() ^ rk[0][0];
            let s0_top = (s0_base >> 24) as usize;
            let r1_s1 = c_r1_1 ^ TE3[(s0_base & 0xff) as usize];
            let r1_s2 = c_r1_2 ^ TE2[((s0_base >> 8) & 0xff) as usize];
            let r1_s3 = c_r1_3 ^ TE1[((s0_base >> 16) & 0xff) as usize];

            let r2_b0 = TE1[((r1_s1 >> 16) & 0xff) as usize]
                ^ TE2[((r1_s2 >> 8) & 0xff) as usize]
                ^ TE3[(r1_s3 & 0xff) as usize]
                ^ r2[0];
            let r2_b1 = TE0[(r1_s1 >> 24) as usize]
                ^ TE1[((r1_s2 >> 16) & 0xff) as usize]
                ^ TE2[((r1_s3 >> 8) & 0xff) as usize]
                ^ r2[1];
            let r2_b2 = TE0[(r1_s2 >> 24) as usize]
                ^ TE1[((r1_s3 >> 16) & 0xff) as usize]
                ^ TE3[(r1_s1 & 0xff) as usize]
                ^ r2[2];
            let r2_b3 = TE0[(r1_s3 >> 24) as usize]
                ^ TE2[((r1_s1 >> 8) & 0xff) as usize]
                ^ TE3[(r1_s2 & 0xff) as usize]
                ^ r2[3];

            for step in 0..page_rem {
                let low_b = ((row0 as usize) + step) & 0xff;
                let r1_s0 = TE0[low_b ^ s0_top] ^ c_r1_0;
                let mut s0 = r2_b0 ^ TE0[(r1_s0 >> 24) as usize];
                let mut s1 = r2_b1 ^ TE3[(r1_s0 & 0xff) as usize];
                let mut s2 = r2_b2 ^ TE2[((r1_s0 >> 8) & 0xff) as usize];
                let mut s3 = r2_b3 ^ TE1[((r1_s0 >> 16) & 0xff) as usize];

                for round in &rk[3..14] {
                    let t0 = TE0[(s0 >> 24) as usize]
                        ^ TE1[((s1 >> 16) & 0xff) as usize]
                        ^ TE2[((s2 >> 8) & 0xff) as usize]
                        ^ TE3[(s3 & 0xff) as usize]
                        ^ round[0];
                    let t1 = TE0[(s1 >> 24) as usize]
                        ^ TE1[((s2 >> 16) & 0xff) as usize]
                        ^ TE2[((s3 >> 8) & 0xff) as usize]
                        ^ TE3[(s0 & 0xff) as usize]
                        ^ round[1];
                    let t2 = TE0[(s2 >> 24) as usize]
                        ^ TE1[((s3 >> 16) & 0xff) as usize]
                        ^ TE2[((s0 >> 8) & 0xff) as usize]
                        ^ TE3[(s1 & 0xff) as usize]
                        ^ round[2];
                    let t3 = TE0[(s3 >> 24) as usize]
                        ^ TE1[((s0 >> 16) & 0xff) as usize]
                        ^ TE2[((s1 >> 8) & 0xff) as usize]
                        ^ TE3[(s2 & 0xff) as usize]
                        ^ round[3];
                    s0 = t0;
                    s1 = t1;
                    s2 = t2;
                    s3 = t3;
                }

                let t0 = ((SBOX[(s0 >> 24) as usize] as u32) << 24)
                    | ((SBOX[((s1 >> 16) & 0xff) as usize] as u32) << 16)
                    | ((SBOX[((s2 >> 8) & 0xff) as usize] as u32) << 8)
                    | (SBOX[(s3 & 0xff) as usize] as u32);
                let t1 = ((SBOX[(s1 >> 24) as usize] as u32) << 24)
                    | ((SBOX[((s2 >> 16) & 0xff) as usize] as u32) << 16)
                    | ((SBOX[((s3 >> 8) & 0xff) as usize] as u32) << 8)
                    | (SBOX[(s0 & 0xff) as usize] as u32);
                let t2 = ((SBOX[(s2 >> 24) as usize] as u32) << 24)
                    | ((SBOX[((s3 >> 16) & 0xff) as usize] as u32) << 16)
                    | ((SBOX[((s0 >> 8) & 0xff) as usize] as u32) << 8)
                    | (SBOX[(s1 & 0xff) as usize] as u32);
                let t3 = ((SBOX[(s3 >> 24) as usize] as u32) << 24)
                    | ((SBOX[((s0 >> 16) & 0xff) as usize] as u32) << 16)
                    | ((SBOX[((s1 >> 8) & 0xff) as usize] as u32) << 8)
                    | (SBOX[(s2 & 0xff) as usize] as u32);

                let chunk = &mut chunks[idx + step];
                chunk[0..4].copy_from_slice(&(t0 ^ r14[0]).to_be_bytes());
                chunk[4..8].copy_from_slice(&(t1 ^ r14[1]).to_be_bytes());
                chunk[8..12].copy_from_slice(&(t2 ^ r14[2]).to_be_bytes());
                chunk[12..16].copy_from_slice(&(t3 ^ r14[3]).to_be_bytes());
            }
            idx += page_rem;
        }
    }

    /// Apply standard NIST SP 800-38A big-endian 128-bit incrementing AES-256-CTR keystream XOR
    /// in place over `data`, starting from `initial_counter`.
    pub fn ctr_xor_be(&self, initial_counter: [u8; 16], data: &mut [u8]) {
        let mut ctr = u128::from_be_bytes(initial_counter);
        for chunk in data.chunks_mut(16) {
            let ks = self.encrypt_block(ctr.to_be_bytes());
            for (d, &k) in chunk.iter_mut().zip(ks.iter()) {
                *d ^= k;
            }
            ctr = ctr.wrapping_add(1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aesni_256(rk: &[[u8; 16]; 15], block: [u8; 16]) -> [u8; 16] {
    use core::arch::x86_64::*;

    let mut s = _mm_xor_si128(
        _mm_loadu_si128(block.as_ptr() as *const __m128i),
        _mm_loadu_si128(rk[0].as_ptr() as *const __m128i),
    );
    for round_key in &rk[1..14] {
        s = _mm_aesenc_si128(s, _mm_loadu_si128(round_key.as_ptr() as *const __m128i));
    }
    s = _mm_aesenclast_si128(s, _mm_loadu_si128(rk[14].as_ptr() as *const __m128i));

    let mut out = [0u8; 16];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, s);
    out
}

/// Encrypt 8 independent counter blocks `(row_base + 0..8, col, 0)` with 14-round interleaved
/// AES-NI rounds and store the 128 raw ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline(never)]
unsafe fn ctr_8_rows_aesni_256(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c0 = _mm_set_epi32(0, 0, col as i32, row_base as i32);
    let step1 = _mm_set_epi32(0, 0, 0, 1);
    let step2 = _mm_set_epi32(0, 0, 0, 2);
    let step4 = _mm_set_epi32(0, 0, 0, 4);
    let c1 = _mm_add_epi32(c0, step1);
    let c2 = _mm_add_epi32(c0, step2);
    let c3 = _mm_add_epi32(c1, step2);
    let c4 = _mm_add_epi32(c0, step4);
    let c5 = _mm_add_epi32(c1, step4);
    let c6 = _mm_add_epi32(c2, step4);
    let c7 = _mm_add_epi32(c3, step4);

    let k0 = _mm_loadu_si128(rk[0].as_ptr() as *const __m128i);
    let mut s0 = _mm_xor_si128(c0, k0);
    let mut s1 = _mm_xor_si128(c1, k0);
    let mut s2 = _mm_xor_si128(c2, k0);
    let mut s3 = _mm_xor_si128(c3, k0);
    let mut s4 = _mm_xor_si128(c4, k0);
    let mut s5 = _mm_xor_si128(c5, k0);
    let mut s6 = _mm_xor_si128(c6, k0);
    let mut s7 = _mm_xor_si128(c7, k0);

    for round_key in &rk[1..14] {
        let kr = _mm_loadu_si128(round_key.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, kr);
        s1 = _mm_aesenc_si128(s1, kr);
        s2 = _mm_aesenc_si128(s2, kr);
        s3 = _mm_aesenc_si128(s3, kr);
        s4 = _mm_aesenc_si128(s4, kr);
        s5 = _mm_aesenc_si128(s5, kr);
        s6 = _mm_aesenc_si128(s6, kr);
        s7 = _mm_aesenc_si128(s7, kr);
    }

    let k14 = _mm_loadu_si128(rk[14].as_ptr() as *const __m128i);
    s0 = _mm_aesenclast_si128(s0, k14);
    s1 = _mm_aesenclast_si128(s1, k14);
    s2 = _mm_aesenclast_si128(s2, k14);
    s3 = _mm_aesenclast_si128(s3, k14);
    s4 = _mm_aesenclast_si128(s4, k14);
    s5 = _mm_aesenclast_si128(s5, k14);
    s6 = _mm_aesenclast_si128(s6, k14);
    s7 = _mm_aesenclast_si128(s7, k14);

    _mm_storeu_si128(dst as *mut __m128i, s0);
    _mm_storeu_si128(dst.add(16) as *mut __m128i, s1);
    _mm_storeu_si128(dst.add(32) as *mut __m128i, s2);
    _mm_storeu_si128(dst.add(48) as *mut __m128i, s3);
    _mm_storeu_si128(dst.add(64) as *mut __m128i, s4);
    _mm_storeu_si128(dst.add(80) as *mut __m128i, s5);
    _mm_storeu_si128(dst.add(96) as *mut __m128i, s6);
    _mm_storeu_si128(dst.add(112) as *mut __m128i, s7);
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` on x86_64 AES-NI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aesni_256(rk: &[[u8; 16]; 15], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 128 <= out.len() {
        ctr_8_rows_aesni_256(rk, row, col, ptr.add(off));
        off += 128;
        row = row.wrapping_add(8);
    }
    while off < out.len() {
        let ct = encrypt_block_aesni_256(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// Encrypt 16 consecutive row counter blocks `(row_base + 0..16, col, 0)` with 14-round 8-YMM
/// interleaved 256-bit VAES rounds (no AVX-512 state) and store 256 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline(never)]
unsafe fn ctr_16_rows_vaes256_256(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let r0 = row_base as i32;
    let r1 = row_base.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, 0, c, r1, 0, 0, c, r0);
    let step2 = _mm256_set_epi32(0, 0, 0, 2, 0, 0, 0, 2);
    let step4 = _mm256_set_epi32(0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm256_set_epi32(0, 0, 0, 8, 0, 0, 0, 8);

    let c1 = _mm256_add_epi32(c0, step2);
    let c2 = _mm256_add_epi32(c0, step4);
    let c3 = _mm256_add_epi32(c1, step4);
    let c4 = _mm256_add_epi32(c0, step8);
    let c5 = _mm256_add_epi32(c1, step8);
    let c6 = _mm256_add_epi32(c2, step8);
    let c7 = _mm256_add_epi32(c3, step8);

    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm256_xor_si256(c0, k0);
    let mut s1 = _mm256_xor_si256(c1, k0);
    let mut s2 = _mm256_xor_si256(c2, k0);
    let mut s3 = _mm256_xor_si256(c3, k0);
    let mut s4 = _mm256_xor_si256(c4, k0);
    let mut s5 = _mm256_xor_si256(c5, k0);
    let mut s6 = _mm256_xor_si256(c6, k0);
    let mut s7 = _mm256_xor_si256(c7, k0);

    for round_key in &rk[1..14] {
        let kr =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm256_aesenc_epi128(s0, kr);
        s1 = _mm256_aesenc_epi128(s1, kr);
        s2 = _mm256_aesenc_epi128(s2, kr);
        s3 = _mm256_aesenc_epi128(s3, kr);
        s4 = _mm256_aesenc_epi128(s4, kr);
        s5 = _mm256_aesenc_epi128(s5, kr);
        s6 = _mm256_aesenc_epi128(s6, kr);
        s7 = _mm256_aesenc_epi128(s7, kr);
    }

    let k14 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[14].as_ptr() as *const __m128i));
    s0 = _mm256_aesenclast_epi128(s0, k14);
    s1 = _mm256_aesenclast_epi128(s1, k14);
    s2 = _mm256_aesenclast_epi128(s2, k14);
    s3 = _mm256_aesenclast_epi128(s3, k14);
    s4 = _mm256_aesenclast_epi128(s4, k14);
    s5 = _mm256_aesenclast_epi128(s5, k14);
    s6 = _mm256_aesenclast_epi128(s6, k14);
    s7 = _mm256_aesenclast_epi128(s7, k14);

    _mm256_storeu_si256(dst as *mut __m256i, s0);
    _mm256_storeu_si256(dst.add(32) as *mut __m256i, s1);
    _mm256_storeu_si256(dst.add(64) as *mut __m256i, s2);
    _mm256_storeu_si256(dst.add(96) as *mut __m256i, s3);
    _mm256_storeu_si256(dst.add(128) as *mut __m256i, s4);
    _mm256_storeu_si256(dst.add(160) as *mut __m256i, s5);
    _mm256_storeu_si256(dst.add(192) as *mut __m256i, s6);
    _mm256_storeu_si256(dst.add(224) as *mut __m256i, s7);
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` using 256-bit VAES
/// (16 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes256_256(
    rk: &[[u8; 16]; 15],
    row_start: u32,
    col: u32,
    out: &mut [u8],
) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 256 <= out.len() {
        ctr_16_rows_vaes256_256(rk, row, col, ptr.add(off));
        off += 256;
        row = row.wrapping_add(16);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni_256(rk, row, col, &mut out[off..]);
    }
}

/// Encrypt 32 consecutive row counter blocks `(row_base + 0..32, col, 0)` with 14-round 8-ZMM
/// interleaved AVX-512 VAES rounds and store the 512 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes")]
#[inline(never)]
unsafe fn ctr_32_rows_vaes_256(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 0, c, row_base.wrapping_add(3) as i32,
        0, 0, c, row_base.wrapping_add(2) as i32,
        0, 0, c, row_base.wrapping_add(1) as i32,
        0, 0, c, row_base as i32,
    );
    let step4 = _mm512_set_epi32(0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm512_set_epi32(0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8);
    let step16 = _mm512_set_epi32(0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..14] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k14 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[14].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k14);
    s1 = _mm512_aesenclast_epi128(s1, k14);
    s2 = _mm512_aesenclast_epi128(s2, k14);
    s3 = _mm512_aesenclast_epi128(s3, k14);
    s4 = _mm512_aesenclast_epi128(s4, k14);
    s5 = _mm512_aesenclast_epi128(s5, k14);
    s6 = _mm512_aesenclast_epi128(s6, k14);
    s7 = _mm512_aesenclast_epi128(s7, k14);

    _mm512_storeu_si512(dst as *mut __m512i, s0);
    _mm512_storeu_si512(dst.add(64) as *mut __m512i, s1);
    _mm512_storeu_si512(dst.add(128) as *mut __m512i, s2);
    _mm512_storeu_si512(dst.add(192) as *mut __m512i, s3);
    _mm512_storeu_si512(dst.add(256) as *mut __m512i, s4);
    _mm512_storeu_si512(dst.add(320) as *mut __m512i, s5);
    _mm512_storeu_si512(dst.add(384) as *mut __m512i, s6);
    _mm512_storeu_si512(dst.add(448) as *mut __m512i, s7);
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` using AVX-512 VAES
/// (32 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes_256(rk: &[[u8; 16]; 15], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 512 <= out.len() {
        ctr_32_rows_vaes_256(rk, row, col, ptr.add(off));
        off += 512;
        row = row.wrapping_add(32);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni_256(rk, row, col, &mut out[off..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aarch64_256(rk: &[[u8; 16]; 15], block: [u8; 16]) -> [u8; 16] {
    use core::arch::aarch64::*;

    // ARMv8 AESE performs AddRoundKey before ShiftRows and SubBytes, so rounds 0..13 apply
    // AESE(s, k[r]) followed by AESMC, round 13 applies AESE(s, k[13]), and the final step XORs
    // k[14].
    let mut s = vld1q_u8(block.as_ptr());
    for round_key in &rk[..13] {
        let kr = vld1q_u8(round_key.as_ptr());
        s = vaesmcq_u8(vaeseq_u8(s, kr));
    }
    s = vaeseq_u8(s, vld1q_u8(rk[13].as_ptr()));
    s = veorq_u8(s, vld1q_u8(rk[14].as_ptr()));

    let mut out = [0u8; 16];
    vst1q_u8(out.as_mut_ptr(), s);
    out
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` on aarch64 AES,
/// interleaving 8 (then 4) independent blocks per batch while keeping AESE+AESMC pairs adjacent
/// for macro-op fusion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aarch64_256(
    rk: &[[u8; 16]; 15],
    row_start: u32,
    col: u32,
    out: &mut [u8],
) {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
        vld1q_u8(rk[11].as_ptr()),
        vld1q_u8(rk[12].as_ptr()),
        vld1q_u8(rk[13].as_ptr()),
        vld1q_u8(rk[14].as_ptr()),
    ];

    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();

    // Eight blocks per batch with the counters built in registers: cores with several AES
    // pipes (Apple performance cores) need more than four blocks in flight to keep them busy.
    let base = vreinterpretq_u32_u8(vld1q_u8(counter_block(0, col, 0).as_ptr()));
    while off + 128 <= out.len() {
        let mut s: [uint8x16_t; 8] = core::array::from_fn(|i| {
            vreinterpretq_u8_u32(vsetq_lane_u32::<0>(row.wrapping_add(i as u32), base))
        });
        for &kr in &k[..13] {
            s[0] = vaesmcq_u8(vaeseq_u8(s[0], kr));
            s[1] = vaesmcq_u8(vaeseq_u8(s[1], kr));
            s[2] = vaesmcq_u8(vaeseq_u8(s[2], kr));
            s[3] = vaesmcq_u8(vaeseq_u8(s[3], kr));
            s[4] = vaesmcq_u8(vaeseq_u8(s[4], kr));
            s[5] = vaesmcq_u8(vaeseq_u8(s[5], kr));
            s[6] = vaesmcq_u8(vaeseq_u8(s[6], kr));
            s[7] = vaesmcq_u8(vaeseq_u8(s[7], kr));
        }
        for (i, si) in s.iter().enumerate() {
            vst1q_u8(ptr.add(off + 16 * i), veorq_u8(vaeseq_u8(*si, k[13]), k[14]));
        }
        off += 128;
        row = row.wrapping_add(8);
    }

    while off + 64 <= out.len() {
        let b0 = counter_block(row, col, 0);
        let b1 = counter_block(row + 1, col, 0);
        let b2 = counter_block(row + 2, col, 0);
        let b3 = counter_block(row + 3, col, 0);

        let mut s0 = vld1q_u8(b0.as_ptr());
        let mut s1 = vld1q_u8(b1.as_ptr());
        let mut s2 = vld1q_u8(b2.as_ptr());
        let mut s3 = vld1q_u8(b3.as_ptr());

        for &kr in &k[..13] {
            s0 = vaesmcq_u8(vaeseq_u8(s0, kr));
            s1 = vaesmcq_u8(vaeseq_u8(s1, kr));
            s2 = vaesmcq_u8(vaeseq_u8(s2, kr));
            s3 = vaesmcq_u8(vaeseq_u8(s3, kr));
        }

        s0 = vaeseq_u8(s0, k[13]);
        s1 = vaeseq_u8(s1, k[13]);
        s2 = vaeseq_u8(s2, k[13]);
        s3 = vaeseq_u8(s3, k[13]);

        s0 = veorq_u8(s0, k[14]);
        s1 = veorq_u8(s1, k[14]);
        s2 = veorq_u8(s2, k[14]);
        s3 = veorq_u8(s3, k[14]);

        vst1q_u8(ptr.add(off), s0);
        vst1q_u8(ptr.add(off + 16), s1);
        vst1q_u8(ptr.add(off + 32), s2);
        vst1q_u8(ptr.add(off + 48), s3);

        off += 64;
        row = row.wrapping_add(4);
    }

    while off < out.len() {
        let ct = encrypt_block_aarch64_256(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// On-demand AES-128-CTR candidate stream starting at block 32 for the rare rejection path.
struct ExtraCandidates<'a> {
    key: &'a Aes128Key,
    row: u32,
    col: u32,
    next_block: u64,
    pending: Option<u64>,
}

impl<'a> ExtraCandidates<'a> {
    #[inline(always)]
    fn new(key: &'a Aes128Key, row: u32, col: u32) -> Self {
        Self {
            key,
            row,
            col,
            next_block: INITIAL_BLOCKS as u64,
            pending: None,
        }
    }

    fn next(&mut self) -> u64 {
        if let Some(hi) = self.pending.take() {
            return hi;
        }
        let ct = self
            .key
            .encrypt_block(counter_block(self.row, self.col, self.next_block));
        self.next_block += 1;
        let lo = u64::from_le_bytes(ct[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(ct[8..16].try_into().unwrap());
        self.pending = Some(hi);
        lo
    }
}

/// Convert 64 initial 64-bit candidates plus an overflow stream into an `Rq` element with every
/// coefficient strictly below `field::P` (exact rejection sampling).
///
/// When all 64 initial candidates are `< P`, `extra_candidates` is never called. Otherwise, each
/// rejected slot (`>= P`) is replaced in ascending index order by the next candidate `< P` pulled
/// from `extra_candidates`.
/// Check whether all 64 `u64` candidates in `buf` are strictly below `field::P`.
#[inline]
fn all_below_p(buf: &[u64; D]) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    if crate::simd::avx512_allowed() {
        // SAFETY: AVX-512F verified above; `buf` holds 64 `u64`s.
        return unsafe { all_below_p_avx512(buf) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: AVX2 verified above; `buf` holds 64 `u64`s.
        return unsafe { all_below_p_avx2(buf) };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is baseline on little-endian `aarch64`; `buf` holds 64 `u64`s.
        return unsafe { all_below_p_neon(buf) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if crate::mac16::wasm_simd_enabled() {
        return all_below_p_wasm(buf);
    }
    #[allow(unreachable_code)]
    {
        let mut any_rejected = false;
        for &v in buf {
            any_rejected |= v >= P;
        }
        !any_rejected
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn all_below_p_avx512(buf: &[u64; D]) -> bool {
    use core::arch::x86_64::*;
    let v_p = _mm512_set1_epi64(P as i64);
    let ptr = buf.as_ptr();
    let mut mask = 0u8;
    for k in (0..D).step_by(8) {
        let v = _mm512_loadu_si512(ptr.add(k) as *const __m512i);
        mask |= _mm512_cmpge_epu64_mask(v, v_p);
    }
    mask == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn all_below_p_avx2(buf: &[u64; D]) -> bool {
    use core::arch::x86_64::*;
    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    let ptr = buf.as_ptr();
    let mut acc = _mm256_setzero_si256();
    for k in (0..D).step_by(4) {
        let v = _mm256_loadu_si256(ptr.add(k) as *const __m256i);
        acc = _mm256_or_si256(
            acc,
            _mm256_cmpgt_epi64(_mm256_xor_si256(v, v_sign), v_pm1_sign),
        );
    }
    _mm256_testz_si256(acc, acc) == 1
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn all_below_p_neon(buf: &[u64; D]) -> bool {
    use core::arch::aarch64::*;
    let v_p = vdupq_n_u64(P);
    let ptr = buf.as_ptr();
    let mut acc = vdupq_n_u64(0);
    for k in (0..D).step_by(2) {
        let v = vld1q_u64(ptr.add(k));
        acc = vorrq_u64(acc, vcgeq_u64(v, v_p));
    }
    vmaxvq_u32(vreinterpretq_u32_u64(acc)) == 0
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn all_below_p_wasm(buf: &[u64; D]) -> bool {
    use core::arch::wasm32::*;
    let sign = u64x2_splat(1u64 << 63);
    let pm1_sign = u64x2_splat((P - 1) ^ (1u64 << 63));
    let ptr = buf.as_ptr();
    let mut acc = u64x2_splat(0);
    // SAFETY: `buf` holds 64 consecutive `u64`s.
    unsafe {
        for k in (0..D).step_by(2) {
            let v = v128_load(ptr.add(k) as *const v128);
            acc = v128_or(acc, i64x2_gt(v128_xor(v, sign), pm1_sign));
        }
    }
    !v128_any_true(acc)
}

#[inline]
pub(crate) fn candidates_to_rq<I>(mut initial: [u64; D], mut extra_candidates: I) -> Rq
where
    I: FnMut() -> u64,
{
    if !all_below_p(&initial) {
        replace_rejected(&mut initial, &mut extra_candidates);
    }
    let mut out = [F::ZERO; D];
    for i in 0..D {
        out[i] = F(initial[i]);
    }
    Rq(out)
}

#[cold]
#[inline(never)]
fn replace_rejected<I>(buf: &mut [u64; D], extra_candidates: &mut I)
where
    I: FnMut() -> u64,
{
    for slot in buf.iter_mut() {
        if *slot >= P {
            loop {
                let v = extra_candidates();
                if v < P {
                    *slot = v;
                    break;
                }
            }
        }
    }
}

/// Small per-thread cache mapping matrix seeds to expanded AES-128 round keys.
struct KeyCache {
    len: usize,
    next_evict: usize,
    seeds: [u64; KEY_CACHE_CAP],
    keys: [Aes128Key; KEY_CACHE_CAP],
}

impl KeyCache {
    const fn new() -> Self {
        Self {
            len: 0,
            next_evict: 0,
            seeds: [0u64; KEY_CACHE_CAP],
            keys: [Aes128Key::ZERO; KEY_CACHE_CAP],
        }
    }

    #[inline]
    fn get_or_insert_with(&mut self, seed: u64, build: fn(u64) -> Aes128Key) -> &Aes128Key {
        for i in 0..self.len {
            if self.seeds[i] == seed {
                return &self.keys[i];
            }
        }
        let slot = if self.len < KEY_CACHE_CAP {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = self.next_evict;
            self.next_evict = (self.next_evict + 1) % KEY_CACHE_CAP;
            s
        };
        self.seeds[slot] = seed;
        self.keys[slot] = build(seed);
        &self.keys[slot]
    }
}

thread_local! {
    static KEY_CACHE: RefCell<KeyCache> = const { RefCell::new(KeyCache::new()) };
    static KEY_CACHE_NTT: RefCell<KeyCache> = const { RefCell::new(KeyCache::new()) };
}

/// Deterministically expand one public ring element for `(seed, row, col)` using AES-128-CTR
/// with a thread-local round-key cache.
#[inline]
pub fn public_ring_elt(seed: u64, row: usize, col: usize) -> Rq {
    let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
    let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
    KEY_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let key = cache.get_or_insert_with(seed, Aes128Key::from_seed);
        let initial = key.ctr_32(row_u32, col_u32);
        let mut extra = ExtraCandidates::new(key, row_u32, col_u32);
        candidates_to_rq(initial, || extra.next())
    })
}

/// Deterministically expand one public ring element for a 256-bit SHAKE256-keyed matrix seed.
#[inline]
pub fn public_ring_elt_256(seed: &[u8; 32], row: usize, col: usize) -> Rq {
    Aes128Key::from_seed_256(seed).expand_ring_elt(row, col)
}

/// Deterministically expand one public ring element directly in the incomplete NTT (CRT-slot)
/// domain for `(seed, row, col)` using the domain-separated NTT key schedule and a thread-local
/// round-key cache.
#[inline]
pub fn expand_rq_ntt(seed: u64, row: usize, col: usize) -> RqNtt {
    let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
    let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
    KEY_CACHE_NTT.with(|cache| {
        let mut cache = cache.borrow_mut();
        let key = cache.get_or_insert_with(seed, Aes128Key::from_seed_ntt);
        let initial = key.ctr_32(row_u32, col_u32);
        let mut extra = ExtraCandidates::new(key, row_u32, col_u32);
        RqNtt(candidates_to_rq(initial, || extra.next()).0)
    })
}

/// Deterministically expand one public ring element directly in the incomplete NTT (CRT-slot)
/// domain for a 256-bit SHAKE256-keyed matrix seed.
#[inline]
pub fn expand_rq_ntt_256(seed: &[u8; 32], row: usize, col: usize) -> RqNtt {
    Aes128Key::from_seed_256_ntt(seed).expand_rq_ntt(row, col)
}

/// Eight-way bitsliced AES-128 and AES-256 encryption using WebAssembly `simd128` vectors.
///
/// Packs 8 independent 128-bit blocks across 8 bit-planes `q[0..8]` (`q[0]` = LSB, `q[7]` = MSB),
/// where byte `4 * r + c` of `q[b]` holds bit `b` of AES state byte `(row = r, col = c)` for all
/// 8 blocks (`block k` in bit `k`). In this layout:
/// - `SubBytes` evaluates all 128 S-boxes in parallel via the Boyar--Peralta depth-16 circuit
///   (32 ANDs + 83 XORs, with the `0x63` affine constant folded into the pre-bitsliced round keys);
/// - `ShiftRows` is one `i8x16.shuffle` per bit-plane;
/// - `MixColumns` uses vertical `i32x4.shuffle` rotations across the 4 rows;
/// - 8x8 bit transposition uses 64-bit vector shifts (`psrlq`/`psllq` on x86_64 JITs).
#[cfg(any(all(target_arch = "wasm32", target_feature = "simd128"), test))]
mod bitslice {
    use super::counter_block;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::*;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    pub(super) struct Lane128(v128);

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(super) struct Lane128([u8; 16]);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    impl Lane128 {
        pub(super) const ZERO: Self = Self(u64x2(0, 0));

        #[inline(always)]
        fn splat_u8(b: u8) -> Self {
            Self(u8x16_splat(b))
        }

        #[inline(always)]
        fn from_bytes(b: [u8; 16]) -> Self {
            // SAFETY: `b` is a valid 16-byte array on stack.
            Self(unsafe { v128_load(b.as_ptr() as *const v128) })
        }

        #[inline(always)]
        unsafe fn store_unaligned(self, dst: *mut u8) {
            v128_store(dst as *mut v128, self.0);
        }

        #[inline(always)]
        fn xor(self, rhs: Self) -> Self {
            Self(v128_xor(self.0, rhs.0))
        }

        #[inline(always)]
        fn and(self, rhs: Self) -> Self {
            Self(v128_and(self.0, rhs.0))
        }

        #[inline(always)]
        fn shr_u64(self, n: u32) -> Self {
            Self(u64x2_shr(self.0, n))
        }

        #[inline(always)]
        fn shl_u64(self, n: u32) -> Self {
            Self(i64x2_shl(self.0, n))
        }

        #[inline(always)]
        fn bit_mask_u8(self, bit: u32) -> Self {
            let shifted = if bit == 7 {
                self.0
            } else {
                i8x16_shl(self.0, 7 - bit)
            };
            Self(i8x16_shr(shifted, 7))
        }

        #[inline(always)]
        fn transpose_4x4(self) -> Self {
            Self(i8x16_shuffle::<0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15>(
                self.0, self.0,
            ))
        }

        #[inline(always)]
        fn shift_rows(self) -> Self {
            Self(i8x16_shuffle::<0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14>(
                self.0, self.0,
            ))
        }

        #[inline(always)]
        fn rot_row_1(self) -> Self {
            Self(i32x4_shuffle::<1, 2, 3, 0>(self.0, self.0))
        }

        #[inline(always)]
        fn rot_row_2(self) -> Self {
            Self(i32x4_shuffle::<2, 3, 0, 1>(self.0, self.0))
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    impl Lane128 {
        pub(super) const ZERO: Self = Self([0u8; 16]);

        #[inline(always)]
        fn splat_u8(b: u8) -> Self {
            Self([b; 16])
        }

        #[inline(always)]
        fn from_bytes(b: [u8; 16]) -> Self {
            Self(b)
        }

        #[inline(always)]
        unsafe fn store_unaligned(self, dst: *mut u8) {
            core::ptr::copy_nonoverlapping(self.0.as_ptr(), dst, 16);
        }

        #[inline(always)]
        fn xor(self, rhs: Self) -> Self {
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = self.0[i] ^ rhs.0[i];
            }
            Self(out)
        }

        #[inline(always)]
        fn and(self, rhs: Self) -> Self {
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = self.0[i] & rhs.0[i];
            }
            Self(out)
        }

        #[inline(always)]
        fn shr_u64(self, n: u32) -> Self {
            let lo = u64::from_le_bytes(self.0[0..8].try_into().unwrap()) >> n;
            let hi = u64::from_le_bytes(self.0[8..16].try_into().unwrap()) >> n;
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&lo.to_le_bytes());
            out[8..16].copy_from_slice(&hi.to_le_bytes());
            Self(out)
        }

        #[inline(always)]
        fn shl_u64(self, n: u32) -> Self {
            let lo = u64::from_le_bytes(self.0[0..8].try_into().unwrap()) << n;
            let hi = u64::from_le_bytes(self.0[8..16].try_into().unwrap()) << n;
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&lo.to_le_bytes());
            out[8..16].copy_from_slice(&hi.to_le_bytes());
            Self(out)
        }

        #[inline(always)]
        fn bit_mask_u8(self, bit: u32) -> Self {
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = if ((self.0[i] >> bit) & 1) != 0 { 0xFF } else { 0x00 };
            }
            Self(out)
        }

        #[inline(always)]
        fn transpose_4x4(self) -> Self {
            const IDX: [usize; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = self.0[IDX[i]];
            }
            Self(out)
        }

        #[inline(always)]
        fn shift_rows(self) -> Self {
            const IDX: [usize; 16] = [0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14];
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = self.0[IDX[i]];
            }
            Self(out)
        }

        #[inline(always)]
        fn rot_row_1(self) -> Self {
            let mut out = [0u8; 16];
            out[0..12].copy_from_slice(&self.0[4..16]);
            out[12..16].copy_from_slice(&self.0[0..4]);
            Self(out)
        }

        #[inline(always)]
        fn rot_row_2(self) -> Self {
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&self.0[8..16]);
            out[8..16].copy_from_slice(&self.0[0..8]);
            Self(out)
        }
    }

    /// Pre-bitslice all `NR_PLUS_1` round keys. For rounds `1..NR_PLUS_1`, XOR `0x63` into every
    /// byte so the 4 S-box affine NOT gates are absorbed into AddRoundKey (invariant under
    /// ShiftRows and MixColumns since `MixColumns(0x63) == 0x63`).
    pub(super) fn expand_round_keys<const N: usize>(rk: &[[u8; 16]; N]) -> [[Lane128; 8]; N] {
        let mut out = [[Lane128::ZERO; 8]; N];
        for r in 0..N {
            let mut rm = [0u8; 16];
            let c = if r == 0 { 0x00 } else { 0x63 };
            for row in 0..4 {
                for col in 0..4 {
                    rm[4 * row + col] = rk[r][4 * col + row] ^ c;
                }
            }
            let lane = Lane128::from_bytes(rm);
            for b in 0..8 {
                out[r][b] = lane.bit_mask_u8(b as u32);
            }
        }
        out
    }

    /// Involution 8x8 bit-matrix transpose applied across all 16 byte positions in parallel.
    #[inline(always)]
    fn transpose_8x8(v: &mut [Lane128; 8]) {
        let m55 = Lane128::splat_u8(0x55);
        for &(i, j) in &[(0usize, 1usize), (2, 3), (4, 5), (6, 7)] {
            let t = v[i].shr_u64(1).xor(v[j]).and(m55);
            v[j] = v[j].xor(t);
            v[i] = v[i].xor(t.shl_u64(1));
        }
        let m33 = Lane128::splat_u8(0x33);
        for &(i, j) in &[(0usize, 2usize), (1, 3), (4, 6), (5, 7)] {
            let t = v[i].shr_u64(2).xor(v[j]).and(m33);
            v[j] = v[j].xor(t);
            v[i] = v[i].xor(t.shl_u64(2));
        }
        let m0f = Lane128::splat_u8(0x0F);
        for &(i, j) in &[(0usize, 4usize), (1, 5), (2, 6), (3, 7)] {
            let t = v[i].shr_u64(4).xor(v[j]).and(m0f);
            v[j] = v[j].xor(t);
            v[i] = v[i].xor(t.shl_u64(4));
        }
    }

    /// Boyar--Peralta depth-16 AES S-box without the final 4 NOTs (`output = SBOX(x) ^ 0x63`).
    #[inline(always)]
    fn sub_bytes_no_const(q: &mut [Lane128; 8]) {
        let x0 = q[7];
        let x1 = q[6];
        let x2 = q[5];
        let x3 = q[4];
        let x4 = q[3];
        let x5 = q[2];
        let x6 = q[1];
        let x7 = q[0];

        // Top linear transform.
        let y14 = x3.xor(x5);
        let y13 = x0.xor(x6);
        let y9 = x0.xor(x3);
        let y8 = x0.xor(x5);
        let t0 = x1.xor(x2);
        let y1 = t0.xor(x7);
        let y4 = y1.xor(x3);
        let y12 = y13.xor(y14);
        let y2 = y1.xor(x0);
        let y5 = y1.xor(x6);
        let y3 = y5.xor(y8);
        let t1 = x4.xor(y12);
        let y15 = t1.xor(x5);
        let y20 = t1.xor(x1);
        let y6 = y15.xor(x7);
        let y10 = y15.xor(t0);
        let y11 = y20.xor(y9);
        let y7 = x7.xor(y11);
        let y17 = y10.xor(y11);
        let y19 = y10.xor(y8);
        let y16 = t0.xor(y11);
        let y21 = y13.xor(y16);
        let y18 = x0.xor(y16);

        // Middle non-linear transform (32 ANDs).
        let t2 = y12.and(y15);
        let t3 = y3.and(y6);
        let t4 = t3.xor(t2);
        let t5 = y4.and(x7);
        let t6 = t5.xor(t2);
        let t7 = y13.and(y16);
        let t8 = y5.and(y1);
        let t9 = t8.xor(t7);
        let t10 = y2.and(y7);
        let t11 = t10.xor(t7);
        let t12 = y9.and(y11);
        let t13 = y14.and(y17);
        let t14 = t13.xor(t12);
        let t15 = y8.and(y10);
        let t16 = t15.xor(t12);
        let t17 = t4.xor(t14);
        let t18 = t6.xor(t16);
        let t19 = t9.xor(t14);
        let t20 = t11.xor(t16);
        let t21 = t17.xor(y20);
        let t22 = t18.xor(y19);
        let t23 = t19.xor(y21);
        let t24 = t20.xor(y18);
        let t25 = t21.xor(t22);
        let t26 = t21.and(t23);
        let t27 = t24.xor(t26);
        let t28 = t25.and(t27);
        let t29 = t28.xor(t22);
        let t30 = t23.xor(t24);
        let t31 = t22.xor(t26);
        let t32 = t31.and(t30);
        let t33 = t32.xor(t24);
        let t34 = t23.xor(t33);
        let t35 = t27.xor(t33);
        let t36 = t24.and(t35);
        let t37 = t36.xor(t34);
        let t38 = t27.xor(t36);
        let t39 = t29.and(t38);
        let t40 = t25.xor(t39);
        let t41 = t40.xor(t37);
        let t42 = t29.xor(t33);
        let t43 = t29.xor(t40);
        let t44 = t33.xor(t37);
        let t45 = t42.xor(t41);
        let z0 = t44.and(y15);
        let z1 = t37.and(y6);
        let z2 = t33.and(x7);
        let z3 = t43.and(y16);
        let z4 = t40.and(y1);
        let z5 = t29.and(y7);
        let z6 = t42.and(y11);
        let z7 = t45.and(y17);
        let z8 = t41.and(y10);
        let z9 = t44.and(y12);
        let z10 = t37.and(y3);
        let z11 = t33.and(y4);
        let z12 = t43.and(y13);
        let z13 = t40.and(y5);
        let z14 = t29.and(y2);
        let z15 = t42.and(y9);
        let z16 = t45.and(y14);
        let z17 = t41.and(y8);

        // Bottom linear transform (omitting the 4 NOTs folded into the round keys).
        let t46 = z15.xor(z16);
        let t47 = z10.xor(z11);
        let t48 = z5.xor(z13);
        let t49 = z9.xor(z10);
        let t50 = z2.xor(z12);
        let t51 = z2.xor(z5);
        let t52 = z7.xor(z8);
        let t53 = z0.xor(z3);
        let t54 = z6.xor(z7);
        let t55 = z16.xor(z17);
        let t56 = z12.xor(t48);
        let t57 = t50.xor(t53);
        let t58 = z4.xor(t46);
        let t59 = z3.xor(t54);
        let t60 = t46.xor(t57);
        let t61 = z14.xor(t57);
        let t62 = t52.xor(t58);
        let t63 = t49.xor(t58);
        let t64 = z4.xor(t59);
        let t65 = t61.xor(t62);
        let t66 = z1.xor(t63);
        let s0 = t59.xor(t63);
        let s6 = t56.xor(t62);
        let s7 = t48.xor(t60);
        let t67 = t64.xor(t65);
        let s3 = t53.xor(t66);
        let s4 = t51.xor(t66);
        let s5 = t47.xor(t65);
        let s1 = t64.xor(s3);
        let s2 = t55.xor(t67);

        q[7] = s0;
        q[6] = s1;
        q[5] = s2;
        q[4] = s3;
        q[3] = s4;
        q[2] = s5;
        q[1] = s6;
        q[0] = s7;
    }

    #[inline(always)]
    fn shift_rows(q: &mut [Lane128; 8]) {
        for plane in q.iter_mut() {
            *plane = plane.shift_rows();
        }
    }

    #[inline(always)]
    fn mix_columns(q: &mut [Lane128; 8]) {
        let mut r1 = [Lane128::ZERO; 8];
        let mut a = [Lane128::ZERO; 8];
        let mut s123 = [Lane128::ZERO; 8];
        for b in 0..8 {
            r1[b] = q[b].rot_row_1();
            a[b] = q[b].xor(r1[b]);
            s123[b] = r1[b].xor(a[b].rot_row_2());
        }
        let a7 = a[7];
        q[0] = a7.xor(s123[0]);
        q[1] = a[0].xor(a7).xor(s123[1]);
        q[2] = a[1].xor(s123[2]);
        q[3] = a[2].xor(a7).xor(s123[3]);
        q[4] = a[3].xor(a7).xor(s123[4]);
        q[5] = a[4].xor(s123[5]);
        q[6] = a[5].xor(s123[6]);
        q[7] = a[6].xor(s123[7]);
    }

    #[inline(always)]
    fn add_round_key(q: &mut [Lane128; 8], rk: &[Lane128; 8]) {
        for b in 0..8 {
            q[b] = q[b].xor(rk[b]);
        }
    }

    /// Run rounds `1..=NR` on an already Round-0-whitened bitsliced state, then unpack and store
    /// the 8 ciphertext blocks (`128` bytes) to `dst`.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `128` bytes.
    #[inline(never)]
    unsafe fn encrypt_8_rounds_and_store<const N: usize>(
        mut q: [Lane128; 8],
        bs_rk: &[[Lane128; 8]; N],
        dst: *mut u8,
    ) {
        for r in 1..(N - 1) {
            sub_bytes_no_const(&mut q);
            shift_rows(&mut q);
            mix_columns(&mut q);
            add_round_key(&mut q, &bs_rk[r]);
        }
        sub_bytes_no_const(&mut q);
        shift_rows(&mut q);
        add_round_key(&mut q, &bs_rk[N - 1]);

        transpose_8x8(&mut q);
        for (k, lane) in q.iter().enumerate() {
            lane.transpose_4x4().store_unaligned(dst.add(16 * k));
        }
    }

    /// Build the bitsliced state for 8 arbitrary 16-byte plaintext blocks XORed with `bs_rk[0]`.
    #[inline]
    fn pack_8_blocks(blocks: &[[u8; 16]; 8], rk0: &[Lane128; 8]) -> [Lane128; 8] {
        let mut q = [Lane128::ZERO; 8];
        for k in 0..8 {
            q[k] = Lane128::from_bytes(blocks[k]).transpose_4x4();
        }
        transpose_8x8(&mut q);
        add_round_key(&mut q, rk0);
        q
    }

    /// Build the bitsliced state for `(row, col, 0..8)` XORed with `rk0` in ~26 vector ops.
    #[inline(always)]
    fn pack_ctr_base_8(row: u32, col: u32, rk0: &[Lane128; 8]) -> [Lane128; 8] {
        let r = row.to_le_bytes();
        let c = col.to_le_bytes();
        let hdr = Lane128::from_bytes([
            r[0], c[0], 0, 0, r[1], c[1], 0, 0, r[2], c[2], 0, 0, r[3], c[3], 0, 0,
        ]);
        let mut q = [Lane128::ZERO; 8];
        for b in 0..8 {
            q[b] = hdr.bit_mask_u8(b as u32).xor(rk0[b]);
        }
        q[0] = q[0].xor(Lane128::from_bytes([
            0, 0, 0xAA, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]));
        q[1] = q[1].xor(Lane128::from_bytes([
            0, 0, 0xCC, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]));
        q[2] = q[2].xor(Lane128::from_bytes([
            0, 0, 0xF0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]));
        q
    }

    /// Build the bitsliced state for 8 aligned row counter blocks `(row_base + 0..8, col, 0)`
    /// where `(row_base & 7) == 0`, XORed with `rk0`.
    #[inline(always)]
    fn pack_aligned_rows_8(row_base: u32, col: u32, rk0: &[Lane128; 8]) -> [Lane128; 8] {
        debug_assert_eq!(row_base & 7, 0);
        let r = row_base.to_le_bytes();
        let c = col.to_le_bytes();
        let hdr = Lane128::from_bytes([
            r[0], c[0], 0, 0, r[1], c[1], 0, 0, r[2], c[2], 0, 0, r[3], c[3], 0, 0,
        ]);
        let mut q = [Lane128::ZERO; 8];
        for b in 0..8 {
            q[b] = hdr.bit_mask_u8(b as u32).xor(rk0[b]);
        }
        q[0] = q[0].xor(Lane128::from_bytes([
            0xAA, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]));
        q[1] = q[1].xor(Lane128::from_bytes([
            0xCC, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]));
        q[2] = q[2].xor(Lane128::from_bytes([
            0xF0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]));
        q
    }

    /// Encrypt blocks `(row, col, 0..32)` under AES-128 and store the 64 little-endian `u64`
    /// candidates directly into `dst`.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `64` `u64` values (`512` bytes).
    pub(super) unsafe fn ctr_32_into_128(
        bs_rk: &[[Lane128; 8]; 11],
        row: u32,
        col: u32,
        dst: *mut u64,
    ) {
        let base_q = pack_ctr_base_8(row, col, &bs_rk[0]);
        let flip_b2 = Lane128::from_bytes([0, 0, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let dst_u8 = dst as *mut u8;

        // Batch 0: blocks 0..8
        encrypt_8_rounds_and_store(base_q, bs_rk, dst_u8);

        // Batch 1: blocks 8..16 (bit 3 of byte 2 flipped)
        let mut q1 = base_q;
        q1[3] = q1[3].xor(flip_b2);
        encrypt_8_rounds_and_store(q1, bs_rk, dst_u8.add(128));

        // Batch 2: blocks 16..24 (bit 4 of byte 2 flipped)
        let mut q2 = base_q;
        q2[4] = q2[4].xor(flip_b2);
        encrypt_8_rounds_and_store(q2, bs_rk, dst_u8.add(256));

        // Batch 3: blocks 24..32 (bits 3 and 4 of byte 2 flipped)
        let mut q3 = q1;
        q3[4] = q3[4].xor(flip_b2);
        encrypt_8_rounds_and_store(q3, bs_rk, dst_u8.add(384));
    }

    /// Encrypt full 8-block batches of `(row_start + i, col, 0)` into `out` and return the number
    /// of bytes written (`(out.len() / 128) * 128`).
    fn ctr_rows_bytes_generic<const N: usize>(
        bs_rk: &[[Lane128; 8]; N],
        row_start: u32,
        col: u32,
        out: &mut [u8],
    ) -> usize {
        let mut off = 0usize;
        let mut row = row_start;
        let ptr = out.as_mut_ptr();
        while off + 128 <= out.len() {
            let q = if (row & 7) == 0 {
                pack_aligned_rows_8(row, col, &bs_rk[0])
            } else {
                let blocks: [[u8; 16]; 8] =
                    core::array::from_fn(|k| counter_block(row.wrapping_add(k as u32), col, 0));
                pack_8_blocks(&blocks, &bs_rk[0])
            };
            // SAFETY: `off + 128 <= out.len()`, so `ptr.add(off)` has room for 128 bytes.
            unsafe { encrypt_8_rounds_and_store(q, bs_rk, ptr.add(off)) };
            off += 128;
            row = row.wrapping_add(8);
        }
        off
    }

    pub(super) fn ctr_rows_bytes_128(
        bs_rk: &[[Lane128; 8]; 11],
        row_start: u32,
        col: u32,
        out: &mut [u8],
    ) -> usize {
        ctr_rows_bytes_generic(bs_rk, row_start, col, out)
    }

    pub(super) fn ctr_rows_bytes_256(
        bs_rk: &[[Lane128; 8]; 15],
        row_start: u32,
        col: u32,
        out: &mut [u8],
    ) -> usize {
        ctr_rows_bytes_generic(bs_rk, row_start, col, out)
    }

    /// Encrypt 8 arbitrary blocks for FIPS-197 KAT verification.
    #[cfg(test)]
    pub(super) fn encrypt_8_blocks_test<const N: usize>(
        bs_rk: &[[Lane128; 8]; N],
        blocks: &[[u8; 16]; 8],
    ) -> [[u8; 16]; 8] {
        let q = pack_8_blocks(blocks, &bs_rk[0]);
        let mut out = [[0u8; 16]; 8];
        // SAFETY: `out` is 128 contiguous bytes.
        unsafe { encrypt_8_rounds_and_store(q, bs_rk, out.as_mut_ptr() as *mut u8) };
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // FIPS-197 Appendix C.1 (AES-128) test vector.
    const FIPS_C1_KEY: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ];
    const FIPS_C1_PT: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    const FIPS_C1_CT: [u8; 16] = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
        0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];

    // FIPS-197 Appendix B (AES-128) test vector.
    const FIPS_B_KEY: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    const FIPS_B_PT: [u8; 16] = [
        0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d,
        0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34,
    ];
    const FIPS_B_CT: [u8; 16] = [
        0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb,
        0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a, 0x0b, 0x32,
    ];

    #[test]
    fn fips197_kats_all_backends() {
        let k_c1 = Aes128Key::new(FIPS_C1_KEY);
        assert_eq!(k_c1.encrypt_block_portable(FIPS_C1_PT), FIPS_C1_CT);
        assert_eq!(k_c1.encrypt_block(FIPS_C1_PT), FIPS_C1_CT);

        let k_b = Aes128Key::new(FIPS_B_KEY);
        assert_eq!(k_b.encrypt_block_portable(FIPS_B_PT), FIPS_B_CT);
        assert_eq!(k_b.encrypt_block(FIPS_B_PT), FIPS_B_CT);

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            // SAFETY: AES-NI support was detected above.
            unsafe {
                assert_eq!(encrypt_block_aesni(&k_c1.rk, FIPS_C1_PT), FIPS_C1_CT);
                assert_eq!(encrypt_block_aesni(&k_b.rk, FIPS_B_PT), FIPS_B_CT);
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: ARMv8 AES support was detected above.
            unsafe {
                assert_eq!(encrypt_block_aarch64(&k_c1.rk, FIPS_C1_PT), FIPS_C1_CT);
                assert_eq!(encrypt_block_aarch64(&k_b.rk, FIPS_B_PT), FIPS_B_CT);
            }
        }
    }

    #[test]
    fn backends_agree_on_blocks_and_ctr32() {
        let seeds = [0u64, 1, 42, 0xC0FFEE, u64::MAX];
        let coords = [
            (0u32, 0u32),
            (0, 1),
            (1, 0),
            (17, 123_456),
            (u32::MAX, 0),
            (0, u32::MAX),
            (u32::MAX, u32::MAX),
        ];

        for &seed in &seeds {
            let key = Aes128Key::from_seed(seed);
            for &(row, col) in &coords {
                for blk in [0u64, 1, 7, 31, 32, 33, (1u64 << 32) + 5] {
                    let pt = counter_block(row, col, blk);
                    let expected = key.encrypt_block_portable(pt);
                    assert_eq!(key.encrypt_block(pt), expected);

                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("aes") {
                        // SAFETY: AES-NI support was detected above.
                        let got = unsafe { encrypt_block_aesni(&key.rk, pt) };
                        assert_eq!(got, expected);
                    }

                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("aes") {
                        // SAFETY: ARMv8 AES support was detected above.
                        let got = unsafe { encrypt_block_aarch64(&key.rk, pt) };
                        assert_eq!(got, expected);
                    }
                }

                let expected_32 = key.ctr_32_portable(row, col);
                assert_eq!(key.ctr_32(row, col), expected_32);

                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("aes") {
                    // SAFETY: AES-NI support was detected above.
                    let got_32 = unsafe { ctr_32_aesni(&key.rk, row, col) };
                    assert_eq!(got_32, expected_32);
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::vaes256_allowed() {
                    // SAFETY: AVX2 + VAES + AES-NI support was verified above.
                    let got_32 = unsafe { ctr_32_vaes256(&key.rk, row, col) };
                    assert_eq!(got_32, expected_32);
                }

                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("aes") {
                    // SAFETY: ARMv8 AES support was detected above.
                    let got_32 = unsafe { ctr_32_aarch64(&key.rk, row, col) };
                    assert_eq!(got_32, expected_32);
                }
            }
        }
    }

    #[test]
    fn ctr_rows_bytes_agrees_across_backends_and_lengths() {
        let key = Aes128Key::from_seed(0x51E1_E001);
        let cases: &[(u32, u32, usize)] = &[
            (0, 0, 0),
            (0, 0, 1),
            (0, 7, 3),
            (0, 7, 4),
            (0, 7, 7),
            (0, 7, 8),
            (0, 7, 9),
            (0, 7, 15),
            (0, 7, 16),
            (0, 7, 17),
            (0, 7, 31),
            (0, 7, 32),
            (0, 7, 33),
            (0, 123_456, 256),
            (u32::MAX, u32::MAX, 1),
            (u32::MAX - 7, 42, 8),
            (u32::MAX - 8, u32::MAX, 9),
            (u32::MAX - 15, 42, 16),
            (u32::MAX - 16, u32::MAX, 17),
        ];

        for &(row_start, col, num_blocks) in cases {
            let len = num_blocks * 16;
            let mut expected = vec![0u8; len];
            for i in 0..num_blocks {
                let ct = key.encrypt_block_portable(counter_block(row_start + i as u32, col, 0));
                expected[i * 16..(i + 1) * 16].copy_from_slice(&ct);
            }

            let mut got_port = vec![0u8; len];
            key.ctr_rows_bytes_portable(row_start, col, &mut got_port);
            assert_eq!(got_port, expected);

            let mut got_disp = vec![0u8; len];
            key.ctr_rows_bytes(row_start, col, &mut got_disp);
            assert_eq!(got_disp, expected);

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("aes") {
                let mut got_hw = vec![0u8; len];
                // SAFETY: AES-NI support was detected above and len is a multiple of 16.
                unsafe { ctr_rows_bytes_aesni(&key.rk, row_start, col, &mut got_hw) };
                assert_eq!(got_hw, expected);
            }

            #[cfg(target_arch = "x86_64")]
            if crate::simd::vaes256_allowed() {
                let mut got_hw = vec![0u8; len];
                // SAFETY: AVX2 + VAES + AES-NI support was verified above and len is a multiple of 16.
                unsafe { ctr_rows_bytes_vaes256(&key.rk, row_start, col, &mut got_hw) };
                assert_eq!(got_hw, expected);
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("aes") {
                let mut got_hw = vec![0u8; len];
                // SAFETY: ARMv8 AES support was detected above and len is a multiple of 16.
                unsafe { ctr_rows_bytes_aarch64(&key.rk, row_start, col, &mut got_hw) };
                assert_eq!(got_hw, expected);
            }
        }
    }

    #[test]
    fn key_derivation_layout_cache_and_distinctness() {
        for seed in [0u64, 1, 0xC0FFEE, 0x0123_4567_89ab_cdef, u64::MAX] {
            let mut input = Vec::with_capacity(24);
            input.extend_from_slice(b"zkdrk-matrix-key");
            input.extend_from_slice(&seed.to_le_bytes());
            let mut xof = Shake256::new();
            xof.absorb(&input);
            let mut expected = [0u8; 16];
            xof.squeeze(&mut expected);
            assert_eq!(derive_key(seed), expected);
        }
        assert_ne!(derive_key(0), derive_key(1));

        let blk = counter_block(0x0102_0304, 0x0506_0708, 0x090a_0b0c_0d0e_0f10);
        assert_eq!(
            blk,
            [
                0x04, 0x03, 0x02, 0x01,
                0x08, 0x07, 0x06, 0x05,
                0x10, 0x0f, 0x0e, 0x0d,
                0x0c, 0x0b, 0x0a, 0x09,
            ]
        );

        // Test seed 0 first on a fresh thread so an empty cache slot cannot alias seed 0.
        let from_fresh_thread = std::thread::spawn(|| public_ring_elt(0, 3, 7))
            .join()
            .unwrap();
        let uncached_zero = Aes128Key::from_seed(0).expand_ring_elt(3, 7);
        assert_eq!(from_fresh_thread.0, uncached_zero.0);
        assert_eq!(public_ring_elt(0, 3, 7).0, uncached_zero.0);
        assert_eq!(crate::ring::public_ring_elt(0, 3, 7).0, uncached_zero.0);

        // Touch more than KEY_CACHE_CAP distinct seeds to exercise eviction, then re-query.
        let baseline: Vec<Rq> = (0..(KEY_CACHE_CAP as u64 + 6))
            .map(|s| public_ring_elt(s, 5, 11))
            .collect();
        for (i, &expected) in baseline.iter().enumerate() {
            let s = i as u64;
            assert_eq!(public_ring_elt(s, 5, 11).0, expected.0);
            assert_eq!(Aes128Key::from_seed(s).expand_ring_elt(5, 11).0, expected.0);
        }

        // Coefficients strictly < P and pairwise distinct across (seed, row, col).
        let mut seen = Vec::new();
        for seed in [0u64, 42, 0xC0FFEE] {
            for row in 0..8usize {
                for col in 0..8usize {
                    let elt = public_ring_elt(seed, row, col);
                    for c in elt.0 {
                        assert!(c.0 < P, "coefficient {} >= P", c.0);
                    }
                    seen.push(elt);
                }
            }
        }
        for i in 0..seen.len() {
            for j in (i + 1)..seen.len() {
                assert_ne!(seen[i].0, seen[j].0, "collision between entries {i} and {j}");
            }
        }
    }

    #[test]
    fn rejection_sampling_and_extra_candidates() {
        // 1. Common path: all 64 candidates strictly below P; overflow stream must not be called.
        let mut all_valid = [0u64; D];
        for (i, slot) in all_valid.iter_mut().enumerate() {
            *slot = if i == D - 1 { P - 1 } else { i as u64 * 17 };
        }
        let rq = candidates_to_rq(all_valid, || panic!("overflow should not be called"));
        for (got, &expected) in rq.0.iter().zip(all_valid.iter()) {
            assert_eq!(*got, F(expected));
        }

        // 2. Selective rejections at slots 0, 31, and 63, with rejected values in the overflow too.
        let mut mixed = all_valid;
        mixed[0] = P;
        mixed[31] = P + 1;
        mixed[63] = u64::MAX;
        let overflow = [P, u64::MAX, 111, P + 42, 222, P, P + 7, 333, 999];
        let mut idx = 0usize;
        let rq_mixed = candidates_to_rq(mixed, || {
            let v = overflow[idx];
            idx += 1;
            v
        });
        assert_eq!(idx, 8);
        for (i, (&got, &orig)) in rq_mixed.0.iter().zip(all_valid.iter()).enumerate() {
            assert!(got.0 < P);
            match i {
                0 => assert_eq!(got, F(111)),
                31 => assert_eq!(got, F(222)),
                63 => assert_eq!(got, F(333)),
                _ => assert_eq!(got, F(orig)),
            }
        }

        // 3. Every initial candidate rejected.
        let all_bad = [u64::MAX; D];
        let mut step = 0u64;
        let rq_all_bad = candidates_to_rq(all_bad, || {
            let cur = step;
            step += 1;
            if cur.is_multiple_of(2) {
                P + (cur / 2)
            } else {
                (cur / 2) * 3 + 1
            }
        });
        assert_eq!(step, (D as u64) * 2);
        for i in 0..D {
            assert_eq!(rq_all_bad.0[i], F((i as u64) * 3 + 1));
            assert!(rq_all_bad.0[i].0 < P);
        }

        // 4. ExtraCandidates stream matches blocks 32 onward and integrates with candidates_to_rq.
        let key = Aes128Key::from_seed(0xBEEF);
        let (row, col) = (4u32, 9u32);
        let mut extra = ExtraCandidates::new(&key, row, col);
        for blk in 32u64..36 {
            let ct = key.encrypt_block(counter_block(row, col, blk));
            let lo = u64::from_le_bytes(ct[0..8].try_into().unwrap());
            let hi = u64::from_le_bytes(ct[8..16].try_into().unwrap());
            assert_eq!(extra.next(), lo);
            assert_eq!(extra.next(), hi);
        }
        let mut initial = key.ctr_32(row, col);
        for v in &mut initial {
            if *v >= P {
                *v = 0;
            }
        }
        initial[2] = P;
        initial[59] = u64::MAX;
        let mut extra_e2e = ExtraCandidates::new(&key, row, col);
        let rq = candidates_to_rq(initial, || extra_e2e.next());
        let b32 = key.encrypt_block(counter_block(row, col, 32));
        let b32_lo = u64::from_le_bytes(b32[0..8].try_into().unwrap());
        let b32_hi = u64::from_le_bytes(b32[8..16].try_into().unwrap());
        if b32_lo < P && b32_hi < P {
            assert_eq!(rq.0[2], F(b32_lo));
            assert_eq!(rq.0[59], F(b32_hi));
        }
        for c in rq.0 {
            assert!(c.0 < P);
        }
    }

    #[test]
    fn derive_key_256_and_ring_expansion_match_shake256() {
        let seed_a = [0x11u8; 32];
        let mut seed_b = seed_a;
        seed_b[31] ^= 1;

        let mut xof = Shake256::new();
        xof.absorb(KEY_DOMAIN_256);
        xof.absorb(&seed_a);
        let mut expected_key = [0u8; 16];
        xof.squeeze(&mut expected_key);

        assert_eq!(derive_key_256(&seed_a), expected_key);
        assert_ne!(derive_key_256(&seed_a), derive_key_256(&seed_b));

        let key = Aes128Key::from_seed_256(&seed_a);
        let elt = public_ring_elt_256(&seed_a, 2, 7);
        assert_eq!(elt.0, key.expand_ring_elt(2, 7).0);
        assert_ne!(elt.0, public_ring_elt_256(&seed_b, 2, 7).0);
        assert!(elt.0.iter().all(|c| c.0 < P));
    }

    #[test]
    fn expand_rq_ntt_range_determinism_and_domain_separation() {
        // 64-bit seed: SHAKE256 key derivation, thread-local cache, bounds, and domain separation.
        for seed in [0u64, 1, 42, 0xC0FFEE, u64::MAX] {
            let mut xof = Shake256::new();
            xof.absorb(KEY_DOMAIN_NTT);
            xof.absorb(&seed.to_le_bytes());
            let mut expected_key = [0u8; 16];
            xof.squeeze(&mut expected_key);
            assert_eq!(derive_key_ntt(seed), expected_key);
            assert_ne!(derive_key_ntt(seed), derive_key(seed));
        }

        // Fresh thread for seed 0 verifies cache initialization cannot alias seed 0.
        let fresh = std::thread::spawn(|| expand_rq_ntt(0, 3, 7)).join().unwrap();
        let uncached = Aes128Key::from_seed_ntt(0).expand_rq_ntt(3, 7);
        assert_eq!(fresh.0, uncached.0);
        assert_eq!(expand_rq_ntt(0, 3, 7).0, uncached.0);

        // Cache eviction + determinism across repeated queries.
        let baseline: Vec<RqNtt> = (0..(KEY_CACHE_CAP as u64 + 6))
            .map(|s| expand_rq_ntt(s, 5, 11))
            .collect();
        for (i, &expected) in baseline.iter().enumerate() {
            let s = i as u64;
            let got = expand_rq_ntt(s, 5, 11);
            assert_eq!(got.0, expected.0);
            assert_eq!(Aes128Key::from_seed_ntt(s).expand_rq_ntt(5, 11).0, expected.0);
        }

        // Every slot lies in [0, P), distinct across (seed, row, col), and differs from the
        // coefficient sampler's NTT image (and raw coefficients).
        let mut seen = Vec::new();
        for seed in [0u64, 7, 0xDEAD_BEEF] {
            for row in 0..4usize {
                for col in 0..4usize {
                    let ntt = expand_rq_ntt(seed, row, col);
                    assert!(ntt.0.iter().all(|c| c.0 < P), "slot coordinate >= P");
                    let coeff = public_ring_elt(seed, row, col);
                    let coeff_ntt = RqNtt::forward(&coeff);
                    assert_ne!(ntt.0, coeff_ntt.0, "NTT expansion must differ from forward(coeff)");
                    assert_ne!(ntt.0, coeff.0, "NTT expansion must be key-domain separated");
                    assert_eq!(RqNtt::forward(&ntt.inverse()).0, ntt.0);
                    seen.push(ntt);
                }
            }
        }
        for i in 0..seen.len() {
            for j in (i + 1)..seen.len() {
                assert_ne!(seen[i].0, seen[j].0, "collision between NTT entries {i} and {j}");
            }
        }

        // 256-bit seed: SHAKE256 key derivation, bounds, determinism, and domain separation.
        let seed_a = [0x37u8; 32];
        let mut seed_b = seed_a;
        seed_b[0] ^= 1;
        let mut xof = Shake256::new();
        xof.absorb(KEY_DOMAIN_256_NTT);
        xof.absorb(&seed_a);
        let mut expected_key_256 = [0u8; 16];
        xof.squeeze(&mut expected_key_256);
        assert_eq!(derive_key_256_ntt(&seed_a), expected_key_256);
        assert_ne!(derive_key_256_ntt(&seed_a), derive_key_256(&seed_a));

        let ntt_a = expand_rq_ntt_256(&seed_a, 2, 9);
        assert!(ntt_a.0.iter().all(|c| c.0 < P));
        assert_eq!(ntt_a.0, Aes128Key::from_seed_256_ntt(&seed_a).expand_rq_ntt(2, 9).0);
        assert_ne!(ntt_a.0, expand_rq_ntt_256(&seed_b, 2, 9).0);
        assert_ne!(ntt_a.0, RqNtt::forward(&public_ring_elt_256(&seed_a, 2, 9)).0);
    }

    #[test]
    fn vaes512_and_fallback_dispatch_match() {
        let has_vaes512 = crate::simd::with_no_avx512_env(None, crate::simd::vaes512_allowed);
        if !has_vaes512 {
            return;
        }
        let key = Aes128Key::from_seed(0x51E1_E512);
        for &(row, col) in &[(0u32, 0u32), (7, 42), (u32::MAX, 11)] {
            let v_ctr = crate::simd::with_no_avx512_env(None, || key.ctr_32(row, col));
            let fb_ctr = crate::simd::with_no_avx512_env(Some("1"), || key.ctr_32(row, col));
            assert_eq!(v_ctr, fb_ctr);
            assert_eq!(v_ctr, key.ctr_32_portable(row, col));

            let v_elt =
                crate::simd::with_no_avx512_env(None, || key.expand_ring_elt(row as usize, col as usize));
            let fb_elt = crate::simd::with_no_avx512_env(Some("1"), || {
                key.expand_ring_elt(row as usize, col as usize)
            });
            assert_eq!(v_elt.0, fb_elt.0);
        }
        // Cover below, at, and above the 16-block (VAES-256) and 32-block (VAES-512) strides.
        for &num_blocks in &[0usize, 1, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
            let mut v_out = vec![0u8; num_blocks * 16];
            let mut fb_out = vec![0u8; num_blocks * 16];
            crate::simd::with_no_avx512_env(None, || key.ctr_rows_bytes(13, 99, &mut v_out));
            crate::simd::with_no_avx512_env(Some("1"), || key.ctr_rows_bytes(13, 99, &mut fb_out));
            assert_eq!(v_out, fb_out, "VAES-512 vs fallback mismatch at blocks={num_blocks}");
        }

        let key256 = Aes256Key::new([0x5Au8; 32]);
        for &num_blocks in &[0usize, 1, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
            let mut v_out = vec![0u8; num_blocks * 16];
            let mut fb_out = vec![0u8; num_blocks * 16];
            crate::simd::with_no_avx512_env(None, || key256.ctr_rows_bytes(13, 99, &mut v_out));
            crate::simd::with_no_avx512_env(Some("1"), || key256.ctr_rows_bytes(13, 99, &mut fb_out));
            assert_eq!(
                v_out, fb_out,
                "AES-256 VAES-512 vs fallback mismatch at blocks={num_blocks}"
            );
        }
    }

    // FIPS-197 Appendix C.3 (AES-256) test vector.
    const FIPS_C3_KEY: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    ];
    const FIPS_C3_PT: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    const FIPS_C3_CT: [u8; 16] = [
        0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf,
        0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
    ];

    // NIST SP 800-38A Appendix F.5.5 (CTR-AES256.Encrypt) test vector.
    const SP800_38A_F55_KEY: [u8; 32] = [
        0x60, 0x3d, 0xeb, 0x10, 0x15, 0xca, 0x71, 0xbe,
        0x2b, 0x73, 0xae, 0xf0, 0x85, 0x7d, 0x77, 0x81,
        0x1f, 0x35, 0x2c, 0x07, 0x3b, 0x61, 0x08, 0xd7,
        0x2d, 0x98, 0x10, 0xa3, 0x09, 0x14, 0xdf, 0xf4,
    ];
    const SP800_38A_F55_IV: [u8; 16] = [
        0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
        0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
    ];
    const SP800_38A_F55_PT: [u8; 64] = [
        0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96,
        0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93, 0x17, 0x2a,
        0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c,
        0x9e, 0xb7, 0x6f, 0xac, 0x45, 0xaf, 0x8e, 0x51,
        0x30, 0xc8, 0x1c, 0x46, 0xa3, 0x5c, 0xe4, 0x11,
        0xe5, 0xfb, 0xc1, 0x19, 0x1a, 0x0a, 0x52, 0xef,
        0xf6, 0x9f, 0x24, 0x45, 0xdf, 0x4f, 0x9b, 0x17,
        0xad, 0x2b, 0x41, 0x7b, 0xe6, 0x6c, 0x37, 0x10,
    ];
    const SP800_38A_F55_CT: [u8; 64] = [
        0x60, 0x1e, 0xc3, 0x13, 0x77, 0x57, 0x89, 0xa5,
        0xb7, 0xa7, 0xf5, 0x04, 0xbb, 0xf3, 0xd2, 0x28,
        0xf4, 0x43, 0xe3, 0xca, 0x4d, 0x62, 0xb5, 0x9a,
        0xca, 0x84, 0xe9, 0x90, 0xca, 0xca, 0xf5, 0xc5,
        0x2b, 0x09, 0x30, 0xda, 0xa2, 0x3d, 0xe9, 0x4c,
        0xe8, 0x70, 0x17, 0xba, 0x2d, 0x84, 0x98, 0x8d,
        0xdf, 0xc9, 0xc5, 0x8d, 0xb6, 0x7a, 0xad, 0xa6,
        0x13, 0xc2, 0xdd, 0x08, 0x45, 0x79, 0x41, 0xa6,
    ];

    #[test]
    fn aes256_fips197_c3_and_sp800_38a_f55_all_backends() {
        // 1. FIPS-197 Appendix C.3 single-block AES-256 vector.
        let k_c3 = Aes256Key::new(FIPS_C3_KEY);
        assert_eq!(k_c3.encrypt_block_portable(FIPS_C3_PT), FIPS_C3_CT);
        assert_eq!(k_c3.encrypt_block(FIPS_C3_PT), FIPS_C3_CT);

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            // SAFETY: AES-NI support was detected above.
            let got = unsafe { encrypt_block_aesni_256(&k_c3.rk, FIPS_C3_PT) };
            assert_eq!(got, FIPS_C3_CT);
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: ARMv8 AES support was detected above.
            let got = unsafe { encrypt_block_aarch64_256(&k_c3.rk, FIPS_C3_PT) };
            assert_eq!(got, FIPS_C3_CT);
        }

        // 2. NIST SP 800-38A Appendix F.5.5 4-block AES-256-CTR vector.
        let k_ctr = Aes256Key::new(SP800_38A_F55_KEY);
        let mut buf = SP800_38A_F55_PT;
        k_ctr.ctr_xor_be(SP800_38A_F55_IV, &mut buf);
        assert_eq!(buf, SP800_38A_F55_CT);

        // Verify each SP 800-38A counter block independently across portable and hardware paths.
        let base_ctr = u128::from_be_bytes(SP800_38A_F55_IV);
        for blk_idx in 0..4usize {
            let ctr_blk = base_ctr.wrapping_add(blk_idx as u128).to_be_bytes();
            let ks_port = k_ctr.encrypt_block_portable(ctr_blk);
            let ks_disp = k_ctr.encrypt_block(ctr_blk);
            assert_eq!(ks_disp, ks_port);

            let mut expected_ks = [0u8; 16];
            for j in 0..16 {
                expected_ks[j] =
                    SP800_38A_F55_PT[blk_idx * 16 + j] ^ SP800_38A_F55_CT[blk_idx * 16 + j];
            }
            assert_eq!(ks_port, expected_ks, "SP 800-38A F.5.5 keystream mismatch at blk {blk_idx}");

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("aes") {
                // SAFETY: AES-NI support was detected above.
                let ks_hw = unsafe { encrypt_block_aesni_256(&k_ctr.rk, ctr_blk) };
                assert_eq!(ks_hw, expected_ks);
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("aes") {
                // SAFETY: ARMv8 AES support was detected above.
                let ks_hw = unsafe { encrypt_block_aarch64_256(&k_ctr.rk, ctr_blk) };
                assert_eq!(ks_hw, expected_ks);
            }
        }
    }

    #[test]
    fn aes256_ctr_rows_bytes_agrees_across_backends_and_lengths() {
        let keys = [Aes256Key::new(FIPS_C3_KEY), Aes256Key::new(SP800_38A_F55_KEY)];
        let cases: &[(u32, u32, usize)] = &[
            (0, 0, 0),
            (0, 0, 1),
            (0, 7, 3),
            (0, 7, 4),
            (0, 7, 7),
            (0, 7, 8),
            (0, 7, 9),
            (0, 7, 15),
            (0, 7, 16),
            (0, 7, 17),
            (0, 7, 31),
            (0, 7, 32),
            (0, 7, 33),
            (0, 123_456, 256),
            (u32::MAX, u32::MAX, 1),
            (u32::MAX - 7, 42, 8),
            (u32::MAX - 8, u32::MAX, 9),
            (u32::MAX - 15, 42, 16),
            (u32::MAX - 16, u32::MAX, 17),
            (u32::MAX - 31, 42, 32),
            (u32::MAX - 32, u32::MAX, 33),
        ];

        for key in &keys {
            for &(row_start, col, num_blocks) in cases {
                let len = num_blocks * 16;
                let mut expected = vec![0u8; len];
                for i in 0..num_blocks {
                    let ct = key.encrypt_block_portable(counter_block(row_start + i as u32, col, 0));
                    expected[i * 16..(i + 1) * 16].copy_from_slice(&ct);
                }

                let mut got_port = vec![0u8; len];
                key.ctr_rows_bytes_portable(row_start, col, &mut got_port);
                assert_eq!(got_port, expected);

                let mut got_disp = vec![0u8; len];
                key.ctr_rows_bytes(row_start, col, &mut got_disp);
                assert_eq!(got_disp, expected);

                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("aes") {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: AES-NI support was detected above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_aesni_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::vaes256_allowed() {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: AVX2 + VAES + AES-NI support was verified above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_vaes256_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::vaes512_allowed() {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: AVX-512F + VAES + AES-NI support was verified above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_vaes_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }

                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("aes") {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: ARMv8 AES support was detected above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_aarch64_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_prg_ctr_local() {
        use std::hint::black_box;
        use std::time::Instant;

        let key = Aes128Key::from_seed(0x51E1_EBEC);
        let key256 = Aes256Key::new(FIPS_C3_KEY);
        let n_ctr32 = 200_000usize;
        let n_cols = 40_000usize; // 4096 B each = 163.84 MB
        let mut buf = [0u8; 4096];

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for i in 0..n_ctr32 {
                let r = unsafe { ctr_32_aesni(&key.rk, (i & 15) as u32, i as u32) };
                acc ^= r[0];
            }
            let dt_aesni = t0.elapsed().as_secs_f64();
            black_box(acc);

            let t0 = Instant::now();
            for i in 0..n_cols {
                unsafe { ctr_rows_bytes_aesni(&key.rk, 0, i as u32, &mut buf) };
                black_box(buf[0]);
            }
            let dt_rows_aesni = t0.elapsed().as_secs_f64();

            let t0 = Instant::now();
            for i in 0..n_cols {
                unsafe { ctr_rows_bytes_aesni_256(&key256.rk, 0, i as u32, &mut buf) };
                black_box(buf[0]);
            }
            let dt_rows_aesni_256 = t0.elapsed().as_secs_f64();

            eprintln!(
                "prg ctr_32       aes128 aesni  : {:.2} ms ({:.1} ns/elt, {:.2} GB/s)",
                dt_aesni * 1e3,
                dt_aesni * 1e9 / n_ctr32 as f64,
                (n_ctr32 as f64 * 512.0) / dt_aesni / 1e9,
            );
            eprintln!(
                "prg ctr_rows     aes128 aesni  : {:.2} ms ({:.1} ns/4KB, {:.2} GB/s)",
                dt_rows_aesni * 1e3,
                dt_rows_aesni * 1e9 / n_cols as f64,
                (n_cols as f64 * 4096.0) / dt_rows_aesni / 1e9,
            );
            eprintln!(
                "prg ctr_rows     aes256 aesni  : {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aes128)",
                dt_rows_aesni_256 * 1e3,
                dt_rows_aesni_256 * 1e9 / n_cols as f64,
                (n_cols as f64 * 4096.0) / dt_rows_aesni_256 / 1e9,
                dt_rows_aesni_256 / dt_rows_aesni,
            );

            if crate::simd::vaes256_allowed() {
                let mut acc = 0u64;
                let t0 = Instant::now();
                for i in 0..n_ctr32 {
                    let r = unsafe { ctr_32_vaes256(&key.rk, (i & 15) as u32, i as u32) };
                    acc ^= r[0];
                }
                let dt_v256 = t0.elapsed().as_secs_f64();
                black_box(acc);

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes256(&key.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v256 = t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes256_256(&key256.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v256_256 = t0.elapsed().as_secs_f64();

                eprintln!(
                    "prg ctr_32       aes128 vaes256: {:.2} ms ({:.1} ns/elt, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_v256 * 1e3,
                    dt_v256 * 1e9 / n_ctr32 as f64,
                    (n_ctr32 as f64 * 512.0) / dt_v256 / 1e9,
                    dt_aesni / dt_v256,
                );
                eprintln!(
                    "prg ctr_rows     aes128 vaes256: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_rows_v256 * 1e3,
                    dt_rows_v256 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v256 / 1e9,
                    dt_rows_aesni / dt_rows_v256,
                );
                eprintln!(
                    "prg ctr_rows     aes256 vaes256: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aes128)",
                    dt_rows_v256_256 * 1e3,
                    dt_rows_v256_256 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v256_256 / 1e9,
                    dt_rows_v256_256 / dt_rows_v256,
                );
            }

            if crate::simd::vaes512_allowed() {
                let mut acc = 0u64;
                let t0 = Instant::now();
                for i in 0..n_ctr32 {
                    let r = unsafe { ctr_32_vaes(&key.rk, (i & 15) as u32, i as u32) };
                    acc ^= r[0];
                }
                let dt_v512 = t0.elapsed().as_secs_f64();
                black_box(acc);

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes(&key.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v512 = t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes_256(&key256.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v512_256 = t0.elapsed().as_secs_f64();

                eprintln!(
                    "prg ctr_32       aes128 vaes512: {:.2} ms ({:.1} ns/elt, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_v512 * 1e3,
                    dt_v512 * 1e9 / n_ctr32 as f64,
                    (n_ctr32 as f64 * 512.0) / dt_v512 / 1e9,
                    dt_aesni / dt_v512,
                );
                eprintln!(
                    "prg ctr_rows     aes128 vaes512: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_rows_v512 * 1e3,
                    dt_rows_v512 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v512 / 1e9,
                    dt_rows_aesni / dt_rows_v512,
                );
                eprintln!(
                    "prg ctr_rows     aes256 vaes512: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aes128)",
                    dt_rows_v512_256 * 1e3,
                    dt_rows_v512_256 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v512_256 / 1e9,
                    dt_rows_v512_256 / dt_rows_v512,
                );
            }
        }
    }

    #[test]
    fn bitsliced_aes128_and_aes256_kats_and_differential() {
        // 1. FIPS-197 Appendix C.1 & B (AES-128) and Appendix C.3 (AES-256) in 8-block batches
        //    with distinct neighboring blocks so lane cross-talk would be caught immediately.
        let k_c1 = Aes128Key::new(FIPS_C1_KEY);
        let mut pts_128 = [[0u8; 16]; 8];
        pts_128[0] = FIPS_C1_PT;
        pts_128[1] = [0x00; 16];
        pts_128[2] = [0xFF; 16];
        pts_128[3] = FIPS_B_PT;
        for b in 4..8 {
            pts_128[b] = counter_block(b as u32 * 997, 0xDEAD_BEEF, b as u64);
        }
        let cts_c1 = bitslice::encrypt_8_blocks_test(&bitslice::expand_round_keys::<11>(&k_c1.rk), &pts_128);
        assert_eq!(cts_c1[0], FIPS_C1_CT);
        for b in 0..8 {
            assert_eq!(cts_c1[b], k_c1.encrypt_block_portable(pts_128[b]), "c1 lane {b}");
        }

        let k_b = Aes128Key::new(FIPS_B_KEY);
        let cts_b = bitslice::encrypt_8_blocks_test(&bitslice::expand_round_keys::<11>(&k_b.rk), &pts_128);
        assert_eq!(cts_b[3], FIPS_B_CT);
        for b in 0..8 {
            assert_eq!(cts_b[b], k_b.encrypt_block_portable(pts_128[b]), "b lane {b}");
        }

        let k_c3 = Aes256Key::new(FIPS_C3_KEY);
        let mut pts_256 = pts_128;
        pts_256[5] = FIPS_C3_PT;
        let cts_c3 = bitslice::encrypt_8_blocks_test(&bitslice::expand_round_keys::<15>(&k_c3.rk), &pts_256);
        assert_eq!(cts_c3[5], FIPS_C3_CT);
        for b in 0..8 {
            assert_eq!(cts_c3[b], k_c3.encrypt_block_portable(pts_256[b]), "c3 lane {b}");
        }

        // 2. Differential test on `ctr_32_into_128` across seeds and boundary coordinates.
        for &seed in &[0u64, 1, 42, 0xC0FFEE, u64::MAX] {
            let key = Aes128Key::from_seed(seed);
            for &(row, col) in &[
                (0u32, 0u32),
                (1, 0),
                (0, 1),
                (17, 123_456),
                (u32::MAX, 0),
                (0, u32::MAX),
                (u32::MAX, u32::MAX),
            ] {
                let mut got = [0u64; D];
                // SAFETY: `got` holds `D` `u64`s.
                unsafe { bitslice::ctr_32_into_128(&bitslice::expand_round_keys::<11>(&key.rk), row, col, got.as_mut_ptr()) };
                let exp = key.ctr_32_portable(row, col);
                assert_eq!(got, exp, "ctr_32 mismatch seed={seed} row={row} col={col}");
            }
        }

        // 3. Differential test on `ctr_rows_bytes_128` and `ctr_rows_bytes_256` across aligned,
        //    unaligned, boundary-wrap, and JL-sized (512 blocks) lengths.
        let key128 = Aes128Key::from_seed(0x51E1_E001);
        let key256 = Aes256Key::new(SP800_38A_F55_KEY);
        let cases: &[(u32, u32, usize)] = &[
            (0, 0, 0),
            (0, 0, 1),
            (0, 7, 7),
            (0, 7, 8),
            (0, 7, 9),
            (3, 7, 8),
            (5, 7, 17),
            (0, 123_456, 32),
            (248, 13, 16),
            (250, 13, 16),
            (255, 9, 8),
            (0, 999, 256),
            (256, 42, 256),
            (0, 999, 512),
            (u32::MAX - 7, 42, 8),
            (u32::MAX - 8, u32::MAX, 9),
            (u32::MAX - 15, 0, 16),
        ];
        for &(row_start, col, num_blocks) in cases {
            let len = num_blocks * 16;

            let mut exp128 = vec![0u8; len];
            key128.ctr_rows_bytes_portable(row_start, col, &mut exp128);
            let mut got128 = vec![0u8; len];
            let done128 = bitslice::ctr_rows_bytes_128(&bitslice::expand_round_keys::<11>(&key128.rk), row_start, col, &mut got128);
            if done128 < len {
                key128.ctr_rows_bytes_portable(
                    row_start + (done128 / 16) as u32,
                    col,
                    &mut got128[done128..],
                );
            }
            assert_eq!(got128, exp128, "aes128 ctr_rows mismatch ({row_start}, {col}, {num_blocks})");

            let mut exp256 = vec![0u8; len];
            key256.ctr_rows_bytes_portable(row_start, col, &mut exp256);
            let mut got256 = vec![0u8; len];
            let done256 = bitslice::ctr_rows_bytes_256(&bitslice::expand_round_keys::<15>(&key256.rk), row_start, col, &mut got256);
            if done256 < len {
                key256.ctr_rows_bytes_portable(
                    row_start + (done256 / 16) as u32,
                    col,
                    &mut got256[done256..],
                );
            }
            assert_eq!(got256, exp256, "aes256 ctr_rows mismatch ({row_start}, {col}, {num_blocks})");
        }
    }
}
