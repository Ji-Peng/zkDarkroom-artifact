//! FIPS 204 ML-DSA-65 (`DILITHIUM_MODE=3`) post-quantum digital signatures.
//!
//! Wraps vendored C/assembly ML-DSA-65 implementations with a small safe Rust API and zero
//! external crate dependencies:
//! - `vendor/mldsa/avx2/` (`pq-crystals/dilithium`) on `x86_64` builds with `avx2` enabled;
//! - `vendor/mldsa/aarch64/` (`pq-code-package/mldsa-native`) on little-endian `aarch64` builds
//!   by default (disable with `ZKD_MLDSA_REF=1`);
//! - `vendor/mldsa/ref/` (`pq-crystals/dilithium` portable C) elsewhere.

#[cfg(any(not(mldsa_neon), test))]
use std::cell::Cell;
use std::cell::RefCell;
use std::fmt;
use std::io::Read;

/// ML-DSA-65 public key length in bytes (FIPS 204 Table 2).
pub const PUBLIC_KEY_BYTES: usize = 1952;
/// ML-DSA-65 secret key length in bytes (FIPS 204 Table 2).
pub const SECRET_KEY_BYTES: usize = 4032;
/// ML-DSA-65 signature length in bytes (FIPS 204 Table 2).
pub const SIGNATURE_BYTES: usize = 3309;
/// ML-DSA-65 key-generation seed length (`xi`) in bytes.
pub const SEED_BYTES: usize = 32;
/// Maximum FIPS 204 pure ML-DSA context string length in bytes.
pub const MAX_CTX_BYTES: usize = 255;

/// Fixed FIPS 204 domain-separation context string for Zkd camera commitment signatures.
pub const CAMERA_SIG_CTX: &[u8] = b"zkdrk-camera-commit-v1";

const _: () = {
    assert!(PUBLIC_KEY_BYTES == 1952);
    assert!(SECRET_KEY_BYTES == 4032);
    assert!(SIGNATURE_BYTES == 3309);
    assert!(SEED_BYTES == 32);
    assert!(CAMERA_SIG_CTX.len() <= MAX_CTX_BYTES);
};

#[cfg(not(mldsa_neon))]
extern "C" {
    #[cfg_attr(mldsa_avx2, link_name = "pqcrystals_dilithium3_avx2_keypair")]
    #[cfg_attr(not(mldsa_avx2), link_name = "pqcrystals_dilithium3_ref_keypair")]
    fn mldsa65_keypair(pk: *mut u8, sk: *mut u8) -> i32;

    #[cfg_attr(mldsa_avx2, link_name = "pqcrystals_dilithium3_avx2_signature")]
    #[cfg_attr(not(mldsa_avx2), link_name = "pqcrystals_dilithium3_ref_signature")]
    fn mldsa65_signature(
        sig: *mut u8,
        siglen: *mut usize,
        m: *const u8,
        mlen: usize,
        ctx: *const u8,
        ctxlen: usize,
        sk: *const u8,
    ) -> i32;

    #[cfg_attr(mldsa_avx2, link_name = "pqcrystals_dilithium3_avx2_signature_internal")]
    #[cfg_attr(not(mldsa_avx2), link_name = "pqcrystals_dilithium3_ref_signature_internal")]
    fn mldsa65_signature_internal(
        sig: *mut u8,
        siglen: *mut usize,
        m: *const u8,
        mlen: usize,
        pre: *const u8,
        prelen: usize,
        rnd: *const u8,
        sk: *const u8,
    ) -> i32;

    #[cfg_attr(mldsa_avx2, link_name = "pqcrystals_dilithium3_avx2_verify")]
    #[cfg_attr(not(mldsa_avx2), link_name = "pqcrystals_dilithium3_ref_verify")]
    fn mldsa65_verify(
        sig: *const u8,
        siglen: usize,
        m: *const u8,
        mlen: usize,
        ctx: *const u8,
        ctxlen: usize,
        pk: *const u8,
    ) -> i32;
}

#[cfg(mldsa_neon)]
extern "C" {
    #[link_name = "zkd_mldsa65_neon_keypair"]
    fn mldsa65_neon_keypair(pk: *mut u8, sk: *mut u8) -> i32;

    #[link_name = "zkd_mldsa65_neon_keypair_internal"]
    fn mldsa65_neon_keypair_internal(pk: *mut u8, sk: *mut u8, seed: *const u8) -> i32;

    #[link_name = "zkd_mldsa65_neon_signature"]
    fn mldsa65_neon_signature(
        sig: *mut u8,
        m: *const u8,
        mlen: usize,
        ctx: *const u8,
        ctxlen: usize,
        sk: *const u8,
    ) -> i32;

    #[link_name = "zkd_mldsa65_neon_signature_internal"]
    fn mldsa65_neon_signature_internal(
        sig: *mut u8,
        m: *const u8,
        mlen: usize,
        pre: *const u8,
        prelen: usize,
        rnd: *const u8,
        sk: *const u8,
        externalmu: i32,
    ) -> i32;

    #[link_name = "zkd_mldsa65_neon_verify"]
    fn mldsa65_neon_verify(
        sig: *const u8,
        m: *const u8,
        mlen: usize,
        ctx: *const u8,
        ctxlen: usize,
        pk: *const u8,
    ) -> i32;
}

thread_local! {
    #[cfg(any(not(mldsa_neon), test))]
    static KEYGEN_SEED_OVERRIDE: Cell<Option<[u8; SEED_BYTES]>> = const { Cell::new(None) };
    static URANDOM: RefCell<Option<std::fs::File>> = const { RefCell::new(None) };
}

#[cfg(any(not(mldsa_neon), test))]
struct SeedOverrideGuard;

#[cfg(any(not(mldsa_neon), test))]
impl Drop for SeedOverrideGuard {
    fn drop(&mut self) {
        KEYGEN_SEED_OVERRIDE.with(|cell| {
            if let Some(mut seed) = cell.take() {
                crate::zk::zeroize_bytes(&mut seed);
            }
        });
    }
}

/// Crate-prefixed randomness entry point linked by all vendored ML-DSA-65 C backends.
///
/// Serves a thread-local 32-byte seed when seeded key generation uses the override hook and reads
/// from `/dev/urandom` for all other calls (randomized key generation and hedged signing).
///
/// # Safety
///
/// `out` must be valid for writes of `outlen` bytes (the C backends pass their own buffers).
#[no_mangle]
pub unsafe extern "C" fn zkd_mldsa_randombytes(out: *mut u8, outlen: usize) {
    if outlen == 0 {
        return;
    }
    assert!(!out.is_null(), "zkd_mldsa_randombytes called with null pointer");
    let dst = std::slice::from_raw_parts_mut(out, outlen);

    #[cfg(any(not(mldsa_neon), test))]
    {
        let used_override = KEYGEN_SEED_OVERRIDE.with(|cell| {
            if let Some(mut seed) = cell.take() {
                assert_eq!(
                    dst.len(),
                    SEED_BYTES,
                    "seeded keygen expected {SEED_BYTES}-byte zkd_mldsa_randombytes request, got {}",
                    dst.len()
                );
                dst.copy_from_slice(&seed);
                crate::zk::zeroize_bytes(&mut seed);
                true
            } else {
                false
            }
        });
        if used_override {
            return;
        }
    }

    URANDOM.with(|cell| {
        let mut guard = cell.borrow_mut();
        let file = guard.get_or_insert_with(|| {
            std::fs::File::open("/dev/urandom").expect("failed to open /dev/urandom")
        });
        file.read_exact(dst)
            .expect("failed to read randomness from /dev/urandom");
    });
}

#[inline]
fn safe_c_ptr(slice: &[u8]) -> *const u8 {
    static DUMMY: [u8; 1] = [0];
    if slice.is_empty() {
        DUMMY.as_ptr()
    } else {
        slice.as_ptr()
    }
}

/// Name of the compiled C/assembly backend (`"avx2"`, `"neon"`, or `"ref"`).
#[inline]
pub const fn backend_name() -> &'static str {
    if cfg!(mldsa_avx2) {
        "avx2"
    } else if cfg!(mldsa_neon) {
        "neon"
    } else {
        "ref"
    }
}

/// ML-DSA-65 public key (`1952` bytes).
#[derive(Clone, PartialEq, Eq)]
#[repr(transparent)]
pub struct PublicKey(pub [u8; PUBLIC_KEY_BYTES]);

impl PublicKey {
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.0
    }

    #[inline]
    pub const fn from_bytes(bytes: [u8; PUBLIC_KEY_BYTES]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn try_from_slice(slice: &[u8]) -> Option<Self> {
        let bytes: [u8; PUBLIC_KEY_BYTES] = slice.try_into().ok()?;
        Some(Self(bytes))
    }
}

impl fmt::Debug for PublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PublicKey({PUBLIC_KEY_BYTES}B, {:02x}{:02x}{:02x}{:02x}..)",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

/// ML-DSA-65 secret key (`4032` bytes). Zeroized on drop.
#[derive(Clone, PartialEq, Eq)]
#[repr(transparent)]
pub struct SecretKey(pub [u8; SECRET_KEY_BYTES]);

impl SecretKey {
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; SECRET_KEY_BYTES] {
        &self.0
    }

    #[inline]
    pub const fn from_bytes(bytes: [u8; SECRET_KEY_BYTES]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn try_from_slice(slice: &[u8]) -> Option<Self> {
        let bytes: [u8; SECRET_KEY_BYTES] = slice.try_into().ok()?;
        Some(Self(bytes))
    }
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        for byte in &mut self.0 {
            unsafe {
                std::ptr::write_volatile(byte, 0);
            }
        }
    }
}

impl fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SecretKey({SECRET_KEY_BYTES}B, <redacted>)")
    }
}

/// ML-DSA-65 detached signature (`3309` bytes).
#[derive(Clone, PartialEq, Eq)]
#[repr(transparent)]
pub struct Signature(pub [u8; SIGNATURE_BYTES]);

impl Signature {
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; SIGNATURE_BYTES] {
        &self.0
    }

    #[inline]
    pub const fn from_bytes(bytes: [u8; SIGNATURE_BYTES]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn try_from_slice(slice: &[u8]) -> Option<Self> {
        let bytes: [u8; SIGNATURE_BYTES] = slice.try_into().ok()?;
        Some(Self(bytes))
    }
}

impl fmt::Debug for Signature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Signature({SIGNATURE_BYTES}B, {:02x}{:02x}{:02x}{:02x}..)",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

/// Generate a fresh ML-DSA-65 keypair using OS randomness (`/dev/urandom`).
pub fn keypair() -> (PublicKey, SecretKey) {
    let mut pk = [0u8; PUBLIC_KEY_BYTES];
    let mut sk = [0u8; SECRET_KEY_BYTES];
    #[cfg(mldsa_neon)]
    let ret = unsafe { mldsa65_neon_keypair(pk.as_mut_ptr(), sk.as_mut_ptr()) };
    #[cfg(not(mldsa_neon))]
    let ret = unsafe { mldsa65_keypair(pk.as_mut_ptr(), sk.as_mut_ptr()) };
    assert_eq!(ret, 0, "ML-DSA-65 keypair generation failed");
    (PublicKey(pk), SecretKey(sk))
}

/// Deterministically derive an ML-DSA-65 keypair from a 32-byte FIPS 204 seed `xi`.
pub fn keypair_from_seed(seed: &[u8; SEED_BYTES]) -> (PublicKey, SecretKey) {
    let mut pk = [0u8; PUBLIC_KEY_BYTES];
    let mut sk = [0u8; SECRET_KEY_BYTES];

    #[cfg(mldsa_neon)]
    {
        let ret = unsafe {
            mldsa65_neon_keypair_internal(pk.as_mut_ptr(), sk.as_mut_ptr(), seed.as_ptr())
        };
        assert_eq!(ret, 0, "ML-DSA-65 seeded keypair generation failed");
    }

    #[cfg(not(mldsa_neon))]
    {
        KEYGEN_SEED_OVERRIDE.with(|cell| cell.set(Some(*seed)));
        let _guard = SeedOverrideGuard;

        let ret = unsafe { mldsa65_keypair(pk.as_mut_ptr(), sk.as_mut_ptr()) };
        assert_eq!(ret, 0, "ML-DSA-65 seeded keypair generation failed");
        assert!(
            KEYGEN_SEED_OVERRIDE.with(|cell| cell.get().is_none()),
            "seeded keygen did not consume seed"
        );
    }

    (PublicKey(pk), SecretKey(sk))
}

/// Sign `msg` under FIPS 204 context string `ctx` using hedged (randomized) ML-DSA-65.
///
/// Panics if `ctx.len() > MAX_CTX_BYTES` (255).
pub fn sign(sk: &SecretKey, msg: &[u8], ctx: &[u8]) -> Signature {
    assert!(
        ctx.len() <= MAX_CTX_BYTES,
        "ML-DSA-65 context length {} exceeds maximum {MAX_CTX_BYTES}",
        ctx.len()
    );
    let mut sig = [0u8; SIGNATURE_BYTES];

    #[cfg(mldsa_neon)]
    {
        let ret = unsafe {
            mldsa65_neon_signature(
                sig.as_mut_ptr(),
                safe_c_ptr(msg),
                msg.len(),
                safe_c_ptr(ctx),
                ctx.len(),
                sk.0.as_ptr(),
            )
        };
        assert_eq!(ret, 0, "ML-DSA-65 signing failed");
    }

    #[cfg(not(mldsa_neon))]
    {
        let mut siglen: usize = 0;
        let ret = unsafe {
            mldsa65_signature(
                sig.as_mut_ptr(),
                &mut siglen,
                safe_c_ptr(msg),
                msg.len(),
                safe_c_ptr(ctx),
                ctx.len(),
                sk.0.as_ptr(),
            )
        };
        assert_eq!(ret, 0, "ML-DSA-65 signing failed");
        assert_eq!(siglen, SIGNATURE_BYTES, "unexpected ML-DSA-65 signature length");
    }

    Signature(sig)
}

/// Sign `msg` under FIPS 204 context string `ctx` using deterministic ML-DSA-65 (`rnd = 0^32`).
///
/// Panics if `ctx.len() > MAX_CTX_BYTES` (255).
pub fn sign_deterministic(sk: &SecretKey, msg: &[u8], ctx: &[u8]) -> Signature {
    assert!(
        ctx.len() <= MAX_CTX_BYTES,
        "ML-DSA-65 context length {} exceeds maximum {MAX_CTX_BYTES}",
        ctx.len()
    );
    let mut pre = [0u8; 2 + MAX_CTX_BYTES];
    pre[0] = 0;
    pre[1] = ctx.len() as u8;
    pre[2..2 + ctx.len()].copy_from_slice(ctx);
    let rnd = [0u8; 32];

    let mut sig = [0u8; SIGNATURE_BYTES];

    #[cfg(mldsa_neon)]
    {
        let ret = unsafe {
            mldsa65_neon_signature_internal(
                sig.as_mut_ptr(),
                safe_c_ptr(msg),
                msg.len(),
                pre.as_ptr(),
                2 + ctx.len(),
                rnd.as_ptr(),
                sk.0.as_ptr(),
                0,
            )
        };
        assert_eq!(ret, 0, "ML-DSA-65 deterministic signing failed");
    }

    #[cfg(not(mldsa_neon))]
    {
        let mut siglen: usize = 0;
        let ret = unsafe {
            mldsa65_signature_internal(
                sig.as_mut_ptr(),
                &mut siglen,
                safe_c_ptr(msg),
                msg.len(),
                pre.as_ptr(),
                2 + ctx.len(),
                rnd.as_ptr(),
                sk.0.as_ptr(),
            )
        };
        assert_eq!(ret, 0, "ML-DSA-65 deterministic signing failed");
        assert_eq!(siglen, SIGNATURE_BYTES, "unexpected ML-DSA-65 signature length");
    }

    Signature(sig)
}

/// Verify an ML-DSA-65 signature over `msg` under FIPS 204 context string `ctx`.
///
/// Returns `false` if `ctx.len() > MAX_CTX_BYTES` (255) or if verification fails.
pub fn verify(pk: &PublicKey, msg: &[u8], ctx: &[u8], sig: &Signature) -> bool {
    if ctx.len() > MAX_CTX_BYTES {
        return false;
    }

    #[cfg(mldsa_neon)]
    let ret = unsafe {
        mldsa65_neon_verify(
            sig.0.as_ptr(),
            safe_c_ptr(msg),
            msg.len(),
            safe_c_ptr(ctx),
            ctx.len(),
            pk.0.as_ptr(),
        )
    };

    #[cfg(not(mldsa_neon))]
    let ret = unsafe {
        mldsa65_verify(
            sig.0.as_ptr(),
            SIGNATURE_BYTES,
            safe_c_ptr(msg),
            msg.len(),
            safe_c_ptr(ctx),
            ctx.len(),
            pk.0.as_ptr(),
        )
    };

    ret == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xof::Shake128;

    fn decode_hex_32(hex: &str) -> [u8; 32] {
        assert_eq!(hex.len(), 64);
        let bytes = hex.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (bytes[2 * i] as char).to_digit(16).unwrap() as u8;
            let lo = (bytes[2 * i + 1] as char).to_digit(16).unwrap() as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    fn shake128_32(data: &[u8]) -> [u8; 32] {
        let mut xof = Shake128::new();
        xof.absorb(data);
        let mut out = [0u8; 32];
        xof.squeeze(&mut out);
        out
    }

    #[test]
    fn mldsa65_sign_verify_round_trip() {
        assert_eq!(std::mem::size_of::<PublicKey>(), PUBLIC_KEY_BYTES);
        assert_eq!(std::mem::size_of::<SecretKey>(), SECRET_KEY_BYTES);
        assert_eq!(std::mem::size_of::<Signature>(), SIGNATURE_BYTES);

        let seed = [0x42u8; SEED_BYTES];
        let (pk, sk) = keypair_from_seed(&seed);
        let (pk2, sk2) = keypair_from_seed(&seed);
        assert_eq!(pk, pk2);
        assert_eq!(sk, sk2);

        let msg = b"zkd camera commitment payload";
        let sig_hedged = sign(&sk, msg, CAMERA_SIG_CTX);
        assert!(verify(&pk, msg, CAMERA_SIG_CTX, &sig_hedged));

        let sig_det1 = sign_deterministic(&sk, msg, CAMERA_SIG_CTX);
        let sig_det2 = sign_deterministic(&sk, msg, CAMERA_SIG_CTX);
        assert_eq!(sig_det1, sig_det2);
        assert!(verify(&pk, msg, CAMERA_SIG_CTX, &sig_det1));

        // Empty message and empty context, plus max-length 255-byte context.
        let sig_empty = sign(&sk, b"", b"");
        assert!(verify(&pk, b"", b"", &sig_empty));
        let max_ctx = [0x5Au8; MAX_CTX_BYTES];
        let sig_max_ctx = sign_deterministic(&sk, msg, &max_ctx);
        assert!(verify(&pk, msg, &max_ctx, &sig_max_ctx));

        // Oversized context is rejected by verify.
        let oversized_ctx = [0x5Au8; MAX_CTX_BYTES + 1];
        assert!(!verify(&pk, msg, &oversized_ctx, &sig_max_ctx));

        // Randomized OS keypair round trip.
        let (rpk, rsk) = keypair();
        let rsig = sign(&rsk, msg, CAMERA_SIG_CTX);
        assert!(verify(&rpk, msg, CAMERA_SIG_CTX, &rsig));
        assert!(!verify(&pk, msg, CAMERA_SIG_CTX, &rsig));
    }

    #[test]
    fn mldsa65_flipped_bit_in_msg_ctx_sig_or_pk_rejected() {
        let (pk, sk) = keypair_from_seed(&[0x19u8; SEED_BYTES]);
        let msg = b"canonical camera signed message for flip tests";
        let ctx = CAMERA_SIG_CTX;
        let sig = sign_deterministic(&sk, msg, ctx);
        assert!(verify(&pk, msg, ctx, &sig));

        // Flip bits in message (first, middle, last byte).
        for &pos in &[0usize, msg.len() / 2, msg.len() - 1] {
            let mut bad_msg = msg.to_vec();
            bad_msg[pos] ^= 0x01;
            assert!(!verify(&pk, &bad_msg, ctx, &sig), "accepted flipped msg byte {pos}");
        }

        // Flip bits in context, plus wrong/empty context.
        for &pos in &[0usize, ctx.len() / 2, ctx.len() - 1] {
            let mut bad_ctx = ctx.to_vec();
            bad_ctx[pos] ^= 0x80;
            assert!(!verify(&pk, msg, &bad_ctx, &sig), "accepted flipped ctx byte {pos}");
        }
        assert!(!verify(&pk, msg, b"", &sig));

        // Flip bits across c_tilde, z, and hint sections of the signature.
        for &pos in &[0usize, 47, 48, 1600, SIGNATURE_BYTES - 62, SIGNATURE_BYTES - 1] {
            let mut bad_sig = sig.clone();
            bad_sig.0[pos] ^= 0x01;
            assert!(!verify(&pk, msg, ctx, &bad_sig), "accepted flipped sig byte {pos}");
        }

        // Flip bits in public key (rho and t1).
        for &pos in &[0usize, 32, PUBLIC_KEY_BYTES - 1] {
            let mut bad_pk = pk.clone();
            bad_pk.0[pos] ^= 0x01;
            assert!(!verify(&bad_pk, msg, ctx, &sig), "accepted flipped pk byte {pos}");
        }
    }

    #[test]
    fn mldsa65_nist_acvp_fips204_keygen_kat() {
        // NIST ACVP-Server ML-DSA-keyGen-FIPS204 (parameterSet = ML-DSA-65, tgId = 2, tcId = 26).
        let seed = decode_hex_32(
            "A991FD42B071D49C48AE3E75C647459E0DAAD1E1BA356A04801912D3294BCFF8",
        );
        let expected_pk_shake128 = decode_hex_32(
            "77fd9bfca52a317e5ab9ea669cf127ea594cf51876f123f9c96b3f0074460810",
        );
        let expected_sk_shake128 = decode_hex_32(
            "0e27a62509242a548a72379cdec0b5998d2dbb1ddde05a14b757074361416556",
        );

        let (pk, sk) = keypair_from_seed(&seed);
        assert_eq!(shake128_32(pk.as_bytes()), expected_pk_shake128);
        assert_eq!(shake128_32(sk.as_bytes()), expected_sk_shake128);

        // Sanity-check signing and verifying with the ACVP-derived keypair.
        let sig = sign_deterministic(&sk, b"fips204-kat-check", CAMERA_SIG_CTX);
        assert!(verify(&pk, b"fips204-kat-check", CAMERA_SIG_CTX, &sig));
    }

    #[test]
    fn mldsa65_camera_signed_msg_and_verifier_gate() {
        use crate::edit::EditDesc;
        use crate::field::{F, P};
        use crate::profile::{CameraProfile, CameraSignedMsg, ProfileId, registered_edit_profile};
        use crate::ring::Rq;

        let (pk, sk) = keypair_from_seed(&[0x77u8; SEED_BYTES]);
        let cam = CameraProfile::hc_3mp();
        let u_v = vec![Rq::zero(); cam.params.kappa2];
        let msg = CameraSignedMsg::from_camera_profile(&cam, 64, 48, 3, u_v);
        let sig = msg.sign(&sk);
        assert!(msg.verify(&pk, &sig));

        // Mutating any metadata field or non-canonical u_v fails verification without panicking.
        let mut bad_w = msg.clone();
        bad_w.width += 1;
        assert!(!bad_w.verify(&pk, &sig));

        let mut non_canon = msg.clone();
        non_canon.u_v[0].0[0] = F(P);
        assert!(!non_canon.verify(&pk, &sig));

        // Authenticated verifier rejects a bad signature immediately before decoding proof bytes.
        let prof = registered_edit_profile(ProfileId::HonestCameraCrop3Mp).unwrap();
        let desc = EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 0, y0: 0, cw: 16, ch: 16 };
        let mut flipped = sig.clone();
        flipped.0[0] ^= 1;
        let (ok, timings) = crate::compress::verify_edit_compressed_with_timings(
            &prof,
            &msg,
            &pk,
            &flipped,
            &desc,
            &[],
            &[],
            1,
        );
        assert!(!ok);
        assert!(timings.sig_verify_s >= 0.0);
        assert_eq!(timings.decode_s, 0.0);
    }

    #[cfg(mldsa_neon)]
    #[test]
    fn mldsa65_neon_matches_ref_differential() {
        extern "C" {
            #[link_name = "pqcrystals_dilithium3_ref_keypair"]
            fn ref_keypair(pk: *mut u8, sk: *mut u8) -> i32;

            #[link_name = "pqcrystals_dilithium3_ref_signature_internal"]
            fn ref_signature_internal(
                sig: *mut u8,
                siglen: *mut usize,
                m: *const u8,
                mlen: usize,
                pre: *const u8,
                prelen: usize,
                rnd: *const u8,
                sk: *const u8,
            ) -> i32;

            #[link_name = "pqcrystals_dilithium3_ref_verify"]
            fn ref_verify(
                sig: *const u8,
                siglen: usize,
                m: *const u8,
                mlen: usize,
                ctx: *const u8,
                ctxlen: usize,
                pk: *const u8,
            ) -> i32;
        }

        assert_eq!(backend_name(), "neon");

        let mut urandom =
            std::fs::File::open("/dev/urandom").expect("failed to open /dev/urandom");
        let mut fill_random = |buf: &mut [u8]| {
            urandom
                .read_exact(buf)
                .expect("failed to read randomness from /dev/urandom");
        };

        // Cover boundary message/context lengths alongside randomized sizes.
        let fixed_cases: &[(usize, usize)] = &[
            (0, 0),
            (0, MAX_CTX_BYTES),
            (1, 0),
            (32, CAMERA_SIG_CTX.len()),
            (136, 1),
            (255, 255),
            (2624, CAMERA_SIG_CTX.len()),
            (4096, 64),
        ];

        const TOTAL_CASES: usize = 32;
        for case_idx in 0..TOTAL_CASES {
            let mut seed = [0u8; SEED_BYTES];
            let mut rnd = [0u8; 32];
            fill_random(&mut seed);
            fill_random(&mut rnd);

            let (mlen, ctxlen) = if case_idx < fixed_cases.len() {
                fixed_cases[case_idx]
            } else {
                let mut len_bytes = [0u8; 3];
                fill_random(&mut len_bytes);
                let ml = (u16::from_le_bytes([len_bytes[0], len_bytes[1]]) as usize) % 2049;
                let cl = len_bytes[2] as usize;
                (ml, cl)
            };

            let mut msg = vec![0u8; mlen];
            fill_random(&mut msg);
            let mut ctx = vec![0u8; ctxlen];
            if case_idx == 3 || case_idx == 6 {
                ctx.copy_from_slice(CAMERA_SIG_CTX);
            } else {
                fill_random(&mut ctx);
            }

            // 1. Keygen byte-identity: NEON keypair_from_seed vs ref keypair.
            let (pk_neon, sk_neon) = keypair_from_seed(&seed);
            let mut pk_ref = [0u8; PUBLIC_KEY_BYTES];
            let mut sk_ref = [0u8; SECRET_KEY_BYTES];
            {
                KEYGEN_SEED_OVERRIDE.with(|cell| cell.set(Some(seed)));
                let _guard = SeedOverrideGuard;
                let ret = unsafe { ref_keypair(pk_ref.as_mut_ptr(), sk_ref.as_mut_ptr()) };
                assert_eq!(ret, 0, "ref keypair failed on case {case_idx}");
                assert!(
                    KEYGEN_SEED_OVERRIDE.with(|cell| cell.get().is_none()),
                    "ref keypair did not consume seed override"
                );
            }
            assert_eq!(pk_neon.as_bytes(), &pk_ref, "pk mismatch on case {case_idx}");
            assert_eq!(sk_neon.as_bytes(), &sk_ref, "sk mismatch on case {case_idx}");

            let mut pre = [0u8; 2 + MAX_CTX_BYTES];
            pre[0] = 0;
            pre[1] = ctx.len() as u8;
            pre[2..2 + ctx.len()].copy_from_slice(&ctx);
            let prelen = 2 + ctx.len();

            // 2. Deterministic signing (rnd = 0^32) byte-identity.
            let sig_det_neon = sign_deterministic(&sk_neon, &msg, &ctx);
            let mut sig_det_ref = [0u8; SIGNATURE_BYTES];
            let mut siglen_ref: usize = 0;
            let zero_rnd = [0u8; 32];
            let ret = unsafe {
                ref_signature_internal(
                    sig_det_ref.as_mut_ptr(),
                    &mut siglen_ref,
                    safe_c_ptr(&msg),
                    msg.len(),
                    pre.as_ptr(),
                    prelen,
                    zero_rnd.as_ptr(),
                    sk_ref.as_ptr(),
                )
            };
            assert_eq!(ret, 0, "ref deterministic sign failed on case {case_idx}");
            assert_eq!(siglen_ref, SIGNATURE_BYTES);
            assert_eq!(
                sig_det_neon.as_bytes(),
                &sig_det_ref,
                "deterministic signature mismatch on case {case_idx}"
            );

            // 3. Fixed non-zero rnd (hedged) signing byte-identity.
            let mut sig_rnd_neon = [0u8; SIGNATURE_BYTES];
            let ret_neon = unsafe {
                mldsa65_neon_signature_internal(
                    sig_rnd_neon.as_mut_ptr(),
                    safe_c_ptr(&msg),
                    msg.len(),
                    pre.as_ptr(),
                    prelen,
                    rnd.as_ptr(),
                    sk_neon.as_bytes().as_ptr(),
                    0,
                )
            };
            assert_eq!(ret_neon, 0, "neon fixed-rnd sign failed on case {case_idx}");

            let mut sig_rnd_ref = [0u8; SIGNATURE_BYTES];
            let mut siglen_rnd_ref: usize = 0;
            let ret_ref = unsafe {
                ref_signature_internal(
                    sig_rnd_ref.as_mut_ptr(),
                    &mut siglen_rnd_ref,
                    safe_c_ptr(&msg),
                    msg.len(),
                    pre.as_ptr(),
                    prelen,
                    rnd.as_ptr(),
                    sk_ref.as_ptr(),
                )
            };
            assert_eq!(ret_ref, 0, "ref fixed-rnd sign failed on case {case_idx}");
            assert_eq!(siglen_rnd_ref, SIGNATURE_BYTES);
            assert_eq!(
                sig_rnd_neon, sig_rnd_ref,
                "fixed-rnd signature mismatch on case {case_idx}"
            );

            // 4. Cross-verification and tamper rejection.
            assert!(verify(&pk_neon, &msg, &ctx, &Signature(sig_rnd_ref)));
            let vret_ref = unsafe {
                ref_verify(
                    sig_rnd_neon.as_ptr(),
                    SIGNATURE_BYTES,
                    safe_c_ptr(&msg),
                    msg.len(),
                    safe_c_ptr(&ctx),
                    ctx.len(),
                    pk_ref.as_ptr(),
                )
            };
            assert_eq!(vret_ref, 0, "ref verify rejected neon signature on case {case_idx}");

            let mut bad_sig = sig_rnd_neon;
            bad_sig[(case_idx * 97) % SIGNATURE_BYTES] ^= 0x01;
            assert!(!verify(&pk_neon, &msg, &ctx, &Signature(bad_sig)));
        }
    }
}
