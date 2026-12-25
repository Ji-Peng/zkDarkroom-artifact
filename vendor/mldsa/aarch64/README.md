# Vendored ML-DSA-65 (FIPS 204) AArch64 NEON Backend (`mldsa-native`)

Vendored from `pq-code-package/mldsa-native`:

- Upstream repository: `https://github.com/pq-code-package/mldsa-native`
- Upstream release tag: `v2.0.0`
- Upstream commit: `834a90d5e846ffa1e1611bd24e160bb2e9b86d35`
- Standard: FIPS 204 final ML-DSA-65 (`MLD_CONFIG_PARAMETER_SET=65`, public key 1952 B, secret key 4032 B, signature 3309 B, pure ML-DSA with context string `ctx` up to 255 B, `0x00 || len(ctx) || ctx` prefix, 64-byte `tr`, `mu = H(tr || M')`, hedged signing with 32-byte `rnd`, deterministic signing with `rnd = 0^32`)
- License: `Apache-2.0 OR ISC OR MIT` (see `LICENSE`)

## Vendored Scope

Only the files needed for ML-DSA-65 (`K=6, L=5, ETA=4, GAMMA1=2^19, GAMMA2=(q-1)/32`) with the AArch64 NEON arithmetic backend (NTT/INTT, pointwise Montgomery multiply/accumulate for `L=5`, `caddq`, `chknorm`, `decompose_32`, `use_hint_32`, `polyz_unpack_19`, `rej_uniform`, `rej_uniform_eta4`) and the AArch64 native FIPS-202 backend (ARMv8.0-A scalar `x1` + NEON/scalar hybrid `x4` by default on Cortex-A35/Neoverse-N1; optional ARMv8.4-A `FEAT_SHA3` variants automatically selected only if the C compiler defines `__ARM_FEATURE_SHA3`) are included. Non-AArch64 backends (`x86_64`, `armv81m`), proofs, tests, and ML-DSA-44/87-only assembly units are omitted.

## Local Integration Files (No Upstream Patches)

All files under `src/` and `mldsa_native.h` are unchanged from upstream `v2.0.0` without modification. Two small integration files configure the build through upstream's supported `MLD_CONFIG_FILE` and SCU mechanism:

- `zkd_mldsa65_config.h`: fixes `MLD_CONFIG_PARAMETER_SET=65`, sets `MLD_CONFIG_NAMESPACE_PREFIX=zkd_mldsa65_neon` so symbols cannot collide with `vendor/mldsa/ref` (`pqcrystals_dilithium3_ref_*`), enables the AArch64 NEON arithmetic and FIPS-202 backends, marks internal C helpers/tables `static`, and bridges `MLD_CONFIG_CUSTOM_RANDOMBYTES` to Zkd's `void zkd_mldsa_randombytes(uint8_t *, size_t)` defined in `src/mldsa.rs`.
- `zkd_mldsa65_scu.c`: single compilation unit including the ML-DSA-65 + AArch64 C sources and asserting at compile time that both `MLD_ARITH_BACKEND_AARCH64` and `MLD_USE_NATIVE_FIPS202_X4` are active.
