# Jolt Zero-Knowledge Baseline

Same-statement general-purpose zkVM baseline using **Jolt** (`a16z/jolt`) with **BlindFold** zero-knowledge enabled (`--features zk` over Dory PCS).

## Pinned Versions

| Component | Repository | Commit | Licence |
|---|---|---|---|
| Jolt (`jolt-sdk`, `jolt-inlines-sha2`, `jolt` CLI) | `https://github.com/a16z/jolt` | `fe1cc674aa40a6036ff7310ee2344644bb45093a` | MIT OR Apache-2.0 |
| Arkworks fork (`dev/twist-shout`) | `https://github.com/a16z/arkworks-algebra` | `b8f0f5129501c42c8a934f4832746d335c8f8ca1` | MIT OR Apache-2.0 |
| Allocative fork | `https://github.com/facebookexperimental/allocative` | `85b773d85d526d068ce94724ff7a7b81203fc95e` | MIT OR Apache-2.0 |
| Rust toolchain | `rust-toolchain.toml` | `1.99.1` (`riscv32imac-unknown-none-elf`, `riscv64imac-unknown-none-elf`) | — |

## Layout

- `stmt/`: Zero-dependency `no_std + alloc` crate defining the public statements (`DngStatement`, `DctStatement`), binary codecs, pure-Rust SHA-256, and exact guest entrypoints shared with the workspace crates (`zkd-dng-core` and `zkd-jpeg-core`, compiled with `default-features = false`). Also holds offline cross-check tests (`tests/crosscheck.rs`).
- `guest-dng/`: Jolt RV64IMAC guest for **Hop 1** (`zkd-dng-core::develop` with fused 5x5 kernels, reflect-101 borders, crop, redactions, and pure-integer tone/sRGB table lookup on a SHA-256-committed 14-bit Bayer frame passed as `UntrustedAdvice`).
- `guest-dct/`: Jolt RV64IMAC guest for **Hop 3** (`zkd-jpeg-core::McuOperator` exact integer RGB-to-YCbCr 4:2:0 + 6x 8x8 DCT + Euclidean quantization and remainder bounds on a SHA-256-committed 8-bit RGB frame passed as `UntrustedAdvice`).
- `host/`: Host binary (`zkd-jolt-host`) that loads a `.zkdb` frame or generates a deterministic seeded synthetic frame, verifies native agreement, runs Jolt setup/prove/verify with BlindFold ZK enabled by default, and prints `RESULT` and `CSV,...` lines.
- `reproduce.sh`: Fetches Jolt at the pinned commit, builds the host with recorded flags, pins cores via `tools/ccd_pin.sh`, runs requested sizes (default `0.25mp 1mp`; `12mp` optional), and writes `results/baselines/jolt-dng.csv` and `results/baselines/jolt-dct.csv`.

## Offline Cross-Check Test (No Jolt Build Required)

```bash
cargo test --manifest-path baselines/jolt/stmt/Cargo.toml
```

## Running the Baseline

```bash
# Default sizes (0.25 MP and 1 MP) on 8 cores / 16 threads in one CCD:
bash baselines/jolt/reproduce.sh

# Cycle-count analysis only (fast, no proving):
MODE=analyze bash baselines/jolt/reproduce.sh 0.25mp 1mp

# Optional 12 MP run (requires >= 1 TB RAM for proving):
ALLOW_LARGE=1 bash baselines/jolt/reproduce.sh 0.25mp 1mp 12mp

# Single invocation on a real .zkdb file:
./baseline-work/jolt/target/jolt-zk/release/zkd-jolt-host \
  --hop dng --zkdb path/to/frame.zkdb --crop 992,752,2000,1504
```

## Notes

- Input and output commitments inside the guests use SHA-256 accelerated with `jolt-inlines-sha2` (the fastest native hash inside Jolt).
- Jolt with BlindFold over Dory (BN254) provides pre-quantum zero-knowledge proofs, unlike zkDarkroom's post-quantum lattice construction.
- `4000x3000` (12 MP) is not divisible by 16 in height; for Hop 3 full-frame `12mp` uses `4000x3008`, while the `3mp` preset (`2000x1504`) matches the exact cropped output size of 12 MP Hop 1.
