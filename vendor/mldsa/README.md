# Vendored ML-DSA-65 (FIPS 204) C/Assembly Sources

Vendored unchanged from the official `pq-crystals/dilithium` repository:

- Upstream repository: `https://github.com/pq-crystals/dilithium`
- Upstream commit: `d35ba3fe5449bee3e6d43e1f296c3ca818bd36be`
- Standard: FIPS 204 ML-DSA-65 (`DILITHIUM_MODE=3`, public key 1952 B, secret key 4032 B, signature 3309 B, pure ML-DSA with context string `ctx` up to 255 B)
- License: Public Domain (CC0-1.0) or Apache-2.0 or GPL-2.0 (see `LICENSE`)

## Contents

- `ref/` — Portable C reference implementation from `pq-crystals/dilithium` (compiled on non-AVX2 `x86_64`, other architectures, and `aarch64` when `ZKD_MLDSA_REF=1`).
- `avx2/` — x86_64 AVX2 C + assembly implementation from `pq-crystals/dilithium` (compiled automatically by `build.rs` when `target_arch = "x86_64"` and `target_feature` includes `avx2`, e.g., `RUSTFLAGS="-C target-cpu=znver5"` or `native`). Upstream symlinks into `../ref/` were dereferenced so `avx2/` is self-contained.
- `aarch64/` — AArch64 NEON C + assembly implementation from `pq-code-package/mldsa-native` `v2.0.0` (compiled automatically by `build.rs` on little-endian `aarch64` unless `ZKD_MLDSA_REF=1`). See `aarch64/README.md` and `aarch64/LICENSE`.
- `randombytes.c` is intentionally omitted; `src/mldsa.rs` provides the crate-prefixed `zkd_mldsa_randombytes` symbol directly from Rust (`/dev/urandom`, with a thread-local seed hook for `keypair_from_seed`).
