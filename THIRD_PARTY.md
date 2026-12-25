# Third-Party Components

The core Rust workspace (`Cargo.toml`, `Cargo.lock`, `crates/{bayer,dng-core,engine,jpeg-core,jpeg-ref,verifier-wasm}`) has **zero external Rust crate dependencies**. Every vendored source tree and every third-party repository, crate, tool, or dataset fetched by the optional baseline and corpus scripts is listed below.

## Vendored Sources

| Component | Upstream | Version / Commit | Licence | Path Used |
| --- | --- | --- | --- | --- |
| `pq-crystals/dilithium` (FIPS 204 ML-DSA-65 C reference and x86-64 AVX2) | `https://github.com/pq-crystals/dilithium` | `d35ba3fe5449bee3e6d43e1f296c3ca818bd36be` | Public Domain (CC0-1.0) OR Apache-2.0 OR GPL-2.0 (`vendor/mldsa/LICENSE`) | `vendor/mldsa/ref/`, `vendor/mldsa/avx2/`, built by `crates/engine/build.rs` |
| `pq-code-package/mldsa-native` (FIPS 204 ML-DSA-65 AArch64 NEON) | `https://github.com/pq-code-package/mldsa-native` | `v2.0.0` (`834a90d5e846ffa1e1611bd24e160bb2e9b86d35`) | Apache-2.0 OR ISC OR MIT (`vendor/mldsa/aarch64/LICENSE`, per-file SPDX headers) | `vendor/mldsa/aarch64/`, built by `crates/engine/build.rs` |

## Fetched Baseline Systems

These repositories are cloned on demand by the baseline scripts in `baselines/` and are not redistributed inside this repository.

| Component | Upstream | Version / Commit | Licence | Path Used |
| --- | --- | --- | --- | --- |
| VerITAS (Mode 1 and Mode 2) | `https://github.com/zk-VerITAS/VerITAS` | `9947301146297c883e3c515c367e264eaee24178` | None stated upstream (fetch only; never redistributed) | `baselines/veritas-mode1/reproduce.sh`, `baselines/veritas-mode2/reproduce.sh` |
| HyperVerITAS | `https://github.com/glgreiner/HyperVerITAS` | `915c48a29252067121832ea9c51fdaff5ec9a961` | MIT | `baselines/hyperveritas/reproduce.sh` |
| TilesProof (`Privacy-PreservingProofs4EditedPhotos`) | `https://github.com/pierpaolodm/Privacy-PreservingProofs4EditedPhotos` | `da4d23d70475b48ad134b0cfa40b70d643f65e81` | None stated upstream (fetch only; never redistributed) | `baselines/tilesproof/reproduce.sh` |
| VIMz | `https://github.com/zero-savvy/vimz` (branch `pets-2025-artifact`) | `9505c178cd7767bdbd74857617a6968df699d8de` | MIT | `baselines/vimz/reproduce.sh` |
| Jolt (`jolt-sdk`, `jolt-inlines-sha2`, `jolt` CLI) | `https://github.com/a16z/jolt` | `fe1cc674aa40a6036ff7310ee2344644bb45093a` (v0.1.0) | MIT OR Apache-2.0 | `baselines/jolt/reproduce.sh`, `baselines/jolt/{host,guest-dng,guest-dct}/Cargo.toml` |
| Arkworks Algebra fork (`ark-ff`, `ark-ec`, `ark-serialize`, `ark-bn254`, `jolt-optimizations`) | `https://github.com/a16z/arkworks-algebra` (branch `dev/twist-shout`) | `b8f0f5129501c42c8a934f4832746d335c8f8ca1` (v0.5.0) | MIT OR Apache-2.0 | `baselines/jolt/Cargo.toml`, `baselines/jolt/Cargo.lock` |
| Allocative fork | `https://github.com/facebookexperimental/allocative` | `85b773d85d526d068ce94724ff7a7b81203fc95e` (v0.3.6 in lockfile) | MIT OR Apache-2.0 | `baselines/jolt/Cargo.toml`, `baselines/jolt/Cargo.lock` |

## Top-Level Cargo Dependencies of Baseline Helper Workspaces

The root workspace `Cargo.lock` contains only local workspace crates. The two standalone Rust sub-workspaces under `baselines/` declare the following direct crates.io dependencies (full transitive graphs are pinned in their respective `Cargo.lock` files):

| Crate | Version (Lockfile) | Licence | Path Used |
| --- | --- | --- | --- |
| `ark-ff` | `0.4.2` | MIT OR Apache-2.0 | `baselines/native-poseidon/Cargo.toml`, `baselines/native-poseidon/Cargo.lock` |
| `ark-bn254` | `0.4.0` | MIT OR Apache-2.0 | `baselines/native-poseidon/Cargo.toml`, `baselines/native-poseidon/Cargo.lock` |
| `ark-pallas` | `0.4.0` | MIT OR Apache-2.0 | `baselines/native-poseidon/Cargo.toml`, `baselines/native-poseidon/Cargo.lock` |
| `serde_json` | `1.0.154` | MIT OR Apache-2.0 | `baselines/native-poseidon/Cargo.toml`, `baselines/native-poseidon/Cargo.lock` |
| `serde` | `1.0.229` | MIT OR Apache-2.0 | `baselines/jolt/{guest-dng,guest-dct}/Cargo.toml`, `baselines/jolt/Cargo.lock` |
| `tracing` | `0.1.44` | MIT | `baselines/jolt/host/Cargo.toml`, `baselines/jolt/Cargo.lock` |
| `tracing-subscriber` | `0.3.23` | MIT | `baselines/jolt/host/Cargo.toml`, `baselines/jolt/Cargo.lock` |

## Fetched Baseline Build Tools, Libraries, and Setup Files

| Component | Source | Version / Pin | Licence | Path Used |
| --- | --- | --- | --- | --- |
| `circom` | `https://github.com/iden3/circom` | `v2.2.3` (TilesProof), `v2.2.1` (VIMz) | GPL-3.0 | `baselines/tilesproof/reproduce.sh`, `baselines/vimz/reproduce.sh` |
| `circomlib` / `circomlibjs` | npm registry | `circomlib@2.0.5`, `circomlibjs@0.1.7` | GPL-3.0 | `baselines/tilesproof/reproduce.sh`, `baselines/vimz/reproduce.sh`, `baselines/native-poseidon/dump_constants.mjs` |
| `snarkjs` | npm registry | `0.7.6` | GPL-3.0 | `baselines/tilesproof/reproduce.sh` |
| `rapidsnark` (optional) | `https://github.com/iden3/rapidsnark` | upstream default branch (optional accelerator) | GPL-3.0 | `baselines/tilesproof/reproduce.sh` |
| Perpetual Powers of Tau (`ppot_0080_21.ptau`) | PSE / Hermez trusted setup | `pot28_0080/ppot_0080_21.ptau` | Public Domain (CC0) | `baselines/tilesproof/reproduce.sh` |
| Node.js (legacy baseline runtime) | `https://nodejs.org/dist/` | `v16.20.2` | MIT | `baselines/tilesproof/reproduce.sh`, `baselines/vimz/reproduce.sh` |
| NASM | `https://www.nasm.us/` | `2.16.03` | BSD-2-Clause | `baselines/vimz/reproduce.sh` |
| `nlohmann/json` | `https://github.com/nlohmann/json` | `v3.11.3` | MIT | `baselines/vimz/reproduce.sh` |
| System OpenSSL and Python `cryptography` | OS / Python environment | system version | Apache-2.0 / BSD-3-Clause | `baselines/c2pa-stock/c2pa_stock.py`, `baselines/c2pa-stock/reproduce.sh` |
| Python `numpy`, `Pillow`, `rawpy`, `tomli` (optional) | PyPI | unpinned (optional tests, corpus, and baselines) | BSD-3-Clause / HPND / MIT / MIT | `baselines/hyperveritas/reproduce.sh`, `baselines/tilesproof/reproduce.sh`, `tools/corpus/`, JPEG tests |
| `playwright-core` (optional) | npm / user-supplied `PLAYWRIGHT_CORE` | user-installed | Apache-2.0 | `repro/wasm/browser.mjs` |

## Optional External Test Corpus

| Component | Source | Version / Verification | Licence | Path Used |
| --- | --- | --- | --- | --- |
| Six 14-bit DNG raw photographs (Pentax K-1 Mark II, Leica CL, Ricoh GR III, Pentax K-1, Leica Q2, Sigma fp L) | `https://raw.pixls.us/` | Individual SHA-256 digests in `corpus/manifest.toml` | CC0-1.0 | `corpus/manifest.toml`, `tools/corpus/fetch.py` (fetched on demand; not stored in the repository) |
