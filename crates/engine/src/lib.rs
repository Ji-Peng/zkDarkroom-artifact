//! Zkd: post-quantum image-edit provenance with streaming Ajtai commitments.
//!
//! Dependency-free Rust crate so the artifact builds offline. Modules:
//! - `field`:        prime field `F_q`, `q = 2^64 - 2^32 - 31`.
//! - `fext`:         extension tower `F_{q^2}` and `F_{q^4}` over `F_q`.
//! - `ring`:         negacyclic ring `R_q = Z_q[X]/(X^D + 1)`, `D = 64`.
//! - `simd`:         compile-time and runtime SIMD tier dispatch policy (`ZKD_NO_AVX512`).
//! - `xof`:          dependency-free SHAKE256 (Keccak-f[1600]) sponge.
//! - `prg`:          AES-128-CTR PRG for public commitment matrices and AES-256-CTR for JL maps.
//! - `mac16`:        signed-`i16` MAC, incomplete NTT, and 2-prime CRT-NTT kernels.
//! - `bayer`:        camera commitment profiles over 7-bit limbs of 14-bit Bayer samples.
//! - `bayer_signer`: streaming Bayer camera signer and its canonical signed capture message.
//! - `mldsa`:        FIPS 204 ML-DSA-65 signatures (vendored `pq-crystals/dilithium`).
//! - `codec`:        canonical byte and bit-packing codec for field, ring, and signed vectors.
//! - `decomp`:       balanced digit decomposition and two-part integer splitting.
//! - `challenge`:    certified challenge sampler and honest-response tail bounds.
//! - `jl`:           streaming modular Johnson--Lindenstrauss projection and row aggregation.
//! - `mle_fst`:      exact multilinear sums over structured index maps by finite-state transducers.
//! - `greyhound`:    two-level Ajtai commitment and square-root amortized opening.
//! - `signer`:       streaming and frame-resident camera Ajtai commitment signers.
//! - `edit`:         canonical image edits (`Crop`, `Grayscale`, `BoxBlur`, `Resize`, `Redact`, `CropRedact`).
//! - `bridge`:       `F_{q^4}` field-to-ring evaluation bridge.
//! - `rangeproof`:   compact bit-plane decomposition and remainder range proofs.
//! - `sumcheck_ext`: extension-field degree-2 and cubic range sum-check provers/verifiers.
//! - `e2e`:          uncompressed end-to-end edit proof helpers and reference prover/verifier.
//! - `rel`:          structured linear relations over `R_q` with Euclidean witness norm bounds.
//! - `fold`:         linear-only recursive folding steps and simultaneous terminal opening.
//! - `profile`:      registered production camera/edit profiles and signed camera messages.
//! - `profile_builder`: deterministic profile builder (registered designs, derived profiles for any geometry).
//! - `vtime`:        opt-in per-thread phase timers for verifier profiling.
//! - `compress`:     compressed end-to-end edit prover, verifier, and reusable `VerifierKey`.
//! - `zk`:           zero-knowledge randomness, exact discrete Gaussian/Bernoulli samplers,
//!   rejection-sampling tests, and statistical-hiding blinding samplers.

pub mod bayer;
pub mod bayer_signer;
pub mod bridge;
pub mod challenge;
pub mod codec;
mod clock;
pub mod desc_codec;
pub mod compress;
pub mod dct_proof;
pub mod decomp;
pub mod develop;
pub mod develop_proof;
pub mod e2e;
pub mod edit;
pub mod fext;
pub mod field;
pub mod fold;
pub mod gkr_logup;
pub mod greyhound;
pub mod hop1_dct;
pub mod hop2;
pub mod hop2_div;
pub mod hop2_proof;
pub mod hop3_proof;
pub mod jl;
pub mod mac16;
#[cfg(any(feature = "mem-trace", test))]
pub mod memtrace;
pub mod mldsa;
pub mod mle_fst;
pub mod multihop;
pub mod pool;
pub mod prg;
pub mod profile;
pub mod profile_builder;
pub mod rangeproof;
pub mod rel;
pub mod shared_agg;
pub mod scq;
pub mod ring;
#[cfg(target_arch = "x86_64")]
pub(crate) mod sc2_avx2;
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
pub(crate) mod sc2_avx512;
pub mod signer;
pub mod star_tail;
pub mod simd;
pub mod sumcheck_ext;
pub mod vtime;
pub mod xof;
pub mod zk;
