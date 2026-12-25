//! Cryptographic configuration for the Plonky3 zero-knowledge Hop 1 baseline.
//!
//! Uses BabyBear (`p = 2^31 - 2^27 + 1 = 2,013,265,921`, two-adicity `27`), a degree-4 binomial
//! extension field (`~123.6`-bit challenge space), width-16 Poseidon2 Merkle commitments with
//! leaf salting (`MerkleTreeHidingMmcs`), and hiding FRI (`HidingFriPcs`).

use p3_baby_bear::{BabyBear, Poseidon2BabyBear, default_babybear_poseidon2_16};
use p3_batch_stark::StarkGenericConfig;
use p3_challenger::DuplexChallenger;
use p3_commit::ExtensionMmcs;
use p3_dft::Radix2DitParallel;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing, PrimeField32, TwoAdicField};
use p3_fri::{FriParameters, HidingFriPcs};
use p3_merkle_tree::MerkleTreeHidingMmcs;
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_uni_stark::StarkConfig;
use rand::SeedableRng;
use rand::rngs::{StdRng, SysRng};

/// Pinned Plonky3 commit carrying PR #2591 (masked cross-AIR LogUp terminals under hiding PCS).
pub const PLONKY3_COMMIT: &str = "62b250308b405e4a03181f0884d55b504d1657f3";

/// Base field: BabyBear (`p = 2^31 - 2^27 + 1 = 2,013,265,921`, `TWO_ADICITY = 27`).
pub type Val = BabyBear;

/// Prime modulus of [`Val`] (`2,013,265,921`).
pub const FIELD_MODULUS: u32 = Val::ORDER_U32;

/// Challenge extension field: degree-4 binomial extension (~123.6-bit field size).
pub type Challenge = BinomialExtensionField<Val, 4>;

/// Width-16 Poseidon2 permutation over BabyBear.
pub type Perm = Poseidon2BabyBear<16>;

/// Leaf hasher: overwrite sponge with rate 8, capacity 8, output 8 elements (~247 bits).
pub type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;

/// Internal Merkle node compression: 2-to-1 truncated width-16 Poseidon2 permutation.
pub type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;

/// Number of field elements per Merkle digest (`8 * 30.91 ~ 247` bits).
pub const DIGEST_ELEMS: usize = 8;

/// Number of random salt elements appended to each Merkle leaf (`4 * 30.91 ~ 123.6` bits).
pub const SALT_ELEMS: usize = 4;

/// Number of random codewords added by `HidingFriPcs` (`>= Challenge::DIMENSION = 4`).
pub const NUM_RANDOM_CODEWORDS: usize = 4;

/// FRI log2 blowup factor (`2` => rate `1/4`).
pub const FRI_LOG_BLOWUP: usize = 2;

/// Number of FRI queries (`2 * 50 + 16 = 116` bits conjectured ethSTARK soundness).
pub const FRI_NUM_QUERIES: usize = 50;

/// Proof-of-work grinding bits before FRI query sampling.
pub const FRI_QUERY_POW_BITS: usize = 16;

/// Log2 length of the terminal FRI polynomial.
pub const FRI_LOG_FINAL_POLY_LEN: usize = 0;

/// Maximum FRI folding arity (log2; `2` = 4-ary folding, halving FRI commit Merkle layers
/// while preserving the exact ethSTARK conjectured soundness bound).
pub const FRI_MAX_LOG_ARITY: usize = 2;

/// Merkle tree cap height (`2^4 = 16` digests = 512 bytes), shortening query paths by 4 levels
/// without reducing collision or hiding security.
pub const MERKLE_CAP_HEIGHT: usize = 4;

/// Minimum trace height enforced across all AIRs so the `HidingFriPcs` budget
/// `N >= 2 * (num_queries + Challenge::DIMENSION * num_opening_points)` always holds.
pub const MIN_TRACE_HEIGHT: usize = 256;

/// Maximum trace height per AIR instance under `HidingFriPcs` (`is_zk = 1`) and `FRI_LOG_BLOWUP`:
/// `2^(Val::TWO_ADICITY - 1 - FRI_LOG_BLOWUP) = 2^(27 - 1 - 2) = 2^24 = 16,777,216`.
pub const MAX_AIR_HEIGHT: usize = 1usize << (Val::TWO_ADICITY - 1 - FRI_LOG_BLOWUP);

/// Hiding MMCS for base-field trace matrices.
pub type ValMmcs = MerkleTreeHidingMmcs<
    <Val as Field>::Packing,
    <Val as Field>::Packing,
    MyHash,
    MyCompress,
    StdRng,
    2,
    DIGEST_ELEMS,
    SALT_ELEMS,
>;

/// Hiding MMCS for extension-field FRI oracle layers.
pub type ChallengeMmcs = ExtensionMmcs<Val, Challenge, ValMmcs>;

/// Duplex Poseidon2 Fiat-Shamir challenger.
pub type Challenger = DuplexChallenger<Val, Perm, 16, 8>;

/// Parallel radix-2 DIT DFT over BabyBear.
pub type Dft = Radix2DitParallel<Val>;

/// Hiding FRI polynomial commitment scheme.
pub type Pcs = HidingFriPcs<Val, Dft, ValMmcs, ChallengeMmcs, StdRng>;

/// Full zero-knowledge STARK configuration.
pub type ZkStarkConfig = StarkConfig<Pcs, Challenge, Challenger>;

/// Summary of the active FRI security parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecuritySummary {
    pub log_blowup: usize,
    pub num_queries: usize,
    pub query_pow_bits: usize,
    pub conjectured_fri_bits: usize,
    pub num_random_codewords: usize,
    pub salt_elems: usize,
    pub digest_elems: usize,
}

/// Returns the static security parameter summary for [`make_zk_config`].
pub const fn security_summary() -> SecuritySummary {
    SecuritySummary {
        log_blowup: FRI_LOG_BLOWUP,
        num_queries: FRI_NUM_QUERIES,
        query_pow_bits: FRI_QUERY_POW_BITS,
        conjectured_fri_bits: FRI_LOG_BLOWUP * FRI_NUM_QUERIES + FRI_QUERY_POW_BITS,
        num_random_codewords: NUM_RANDOM_CODEWORDS,
        salt_elems: SALT_ELEMS,
        digest_elems: DIGEST_ELEMS,
    }
}

/// Build the zero-knowledge STARK configuration seeded from the OS CSPRNG.
pub fn make_zk_config() -> ZkStarkConfig {
    let mmcs_rng = StdRng::try_from_rng(&mut SysRng).expect("OS CSPRNG for hiding MMCS");
    let pcs_rng = StdRng::try_from_rng(&mut SysRng).expect("OS CSPRNG for hiding FRI PCS");
    make_zk_config_with_rngs(mmcs_rng, pcs_rng)
}

/// Build the zero-knowledge STARK configuration with explicit RNGs (for reproducible tests).
pub fn make_zk_config_seeded(seed: u64) -> ZkStarkConfig {
    let mmcs_rng = StdRng::seed_from_u64(seed ^ 0x51a7_9e37_79b9_7f4a);
    let pcs_rng = StdRng::seed_from_u64(seed ^ 0x9e37_79b9_7f4a_7c15);
    make_zk_config_with_rngs(mmcs_rng, pcs_rng)
}

fn make_zk_config_with_rngs(mmcs_rng: StdRng, pcs_rng: StdRng) -> ZkStarkConfig {
    let perm = default_babybear_poseidon2_16();
    let hash = MyHash::new(perm.clone());
    let compress = MyCompress::new(perm.clone());
    let val_mmcs = ValMmcs::new(hash, compress, MERKLE_CAP_HEIGHT, mmcs_rng);
    let challenge_mmcs = ChallengeMmcs::new(val_mmcs.clone());
    let dft = Dft::default();
    let fri_params = FriParameters {
        log_blowup: FRI_LOG_BLOWUP,
        log_final_poly_len: FRI_LOG_FINAL_POLY_LEN,
        max_log_arity: FRI_MAX_LOG_ARITY,
        num_queries: FRI_NUM_QUERIES,
        batch_proof_of_work_bits: 0,
        commit_proof_of_work_bits: 0,
        query_proof_of_work_bits: FRI_QUERY_POW_BITS,
        mmcs: challenge_mmcs,
    };
    debug_assert_eq!(
        fri_params.conjectured_soundness_bits(),
        security_summary().conjectured_fri_bits
    );
    let pcs = Pcs::new(dft, val_mmcs, fri_params, NUM_RANDOM_CODEWORDS, pcs_rng);
    let challenger = Challenger::new(perm);
    let cfg = StarkConfig::new(pcs, challenger);
    debug_assert_eq!(cfg.is_zk(), 1);
    cfg
}

/// Convert an arbitrary signed `i128` into BabyBear modulo `p`.
#[inline]
pub fn i128_to_val(v: i128) -> Val {
    const P: i128 = FIELD_MODULUS as i128;
    let r = v.rem_euclid(P) as u64;
    Val::from_u64(r)
}

/// Convert a signed `i64` into BabyBear modulo `p`.
#[inline]
pub fn i64_to_val(v: i64) -> Val {
    i128_to_val(i128::from(v))
}
