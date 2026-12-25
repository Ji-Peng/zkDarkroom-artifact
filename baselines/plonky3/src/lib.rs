//! Hand-written zero-knowledge post-quantum Plonky3 baseline for Hop 1 (RAW development + uplink DCT).
//!
//! Proves the exact `zkd-dng-core` integer RAW development pipeline (12 fused 5x5 kernels,
//! reflect-101 borders, even-offset crop, redaction boxes, Euclidean division by `2^shift`,
//! and nonlinear tone/sRGB table lookup) and the exact `zkd-jpeg-core::McuOperator` uplink 4:2:0
//! 8x8 DCT + Euclidean quantization using `p3-batch-stark` with cross-AIR LogUp lookups,
//! `HidingFriPcs`, `MerkleTreeHidingMmcs`, and masked LogUp terminals over BabyBear.

pub mod airs;
pub mod config;
pub mod prover;
pub mod statement;
pub mod timing;

pub use config::{
    FIELD_MODULUS, MAX_AIR_HEIGHT, PLONKY3_COMMIT, SecuritySummary, Val, ZkStarkConfig,
    make_zk_config, make_zk_config_seeded, security_summary,
};
pub use prover::{
    Hop1BatchProof, Hop1Options, Hop1Setup, Hop1Witness, StatementMode, build_witness,
    deserialize_proof, prove_hop1, serialize_proof, verify_hop1_committed, verify_hop1_with_dct,
    verify_hop1_with_digest, verify_hop1_with_rgb,
};
pub use statement::{
    DEFAULT_UPLINK_QUALITY, DctPublicSpec, DngPublicSpec, cfa_to_phase,
    default_daylight_descriptor, digest_to_hex, hash_field_elements, hash_rgb_output,
    headline_hop1_redactions, mcu_aligned_full_crop, resolve_crop,
};
