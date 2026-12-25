# zkDarkroom Artifact

Artifact of the paper *zkDarkroom: Verifiable RAW Development, Multi-Hop Redaction, and Lossy Delivery for Photojournalism* by Jipeng Zhang and Jiaheng Zhang (National University of Singapore), IACR Cryptology ePrint Archive [2026/3561](https://eprint.iacr.org/2026/3561). Citation metadata: [CITATION.cff](CITATION.cff).

**zkDarkroom** is a post-quantum, camera-to-browser image provenance system over 14-bit Bayer RAW captures. A resource-constrained camera commits to and signs raw Bayer sensor data in constant working memory without JPEG decoding; an editor proves zero-knowledge RAW development (demosaicing, color transform, exposure, tone curve, and uplink DCT) in seconds under 2 GiB of RAM; subsequent hops perform private bounded multi-hop edits (`H <= 3`) without in-circuit hashing or exposing upstream pixels; and the final hop produces a standard baseline JPEG verified natively or inside a WebAssembly SIMD128 browser engine.

The core Rust workspace has zero third-party crate dependencies and relies only on vendored FIPS 204 ML-DSA-65 C/assembly sources.

## Claims and Artifact Mapping

| Claim | Summary | Script / Command | Output (fresh / reference) | Pass Criterion |
| --- | --- | --- | --- | --- |
| **C1** | Camera commits to 14-bit Bayer data in constant memory (~2 s at 30 MP on 4x Cortex-A35, no JPEG decode) | `repro/full.sh --exp camera`, `tools/bayer_camera_bench.sh`, `tools/project_camera.py` | `results/csv/camera.csv` (`results/reference/camera.csv`, `results/bayer_camera_n1.csv`) | Commitment and signature byte counts exact; time within +-15% on reference CPU; signer heap within bound |
| **C2** | Zero-knowledge DNG development (fused 5x5 kernel + 16,384-entry tone/sRGB table, GKR-LogUp) in seconds with < 2 GiB RAM | `repro/full.sh --exp hop1` (and Hop 1 inside `repro/full.sh --exp e2e`) | `results/csv/hops.csv`, `results/csv/e2e.csv` (`results/reference/hops-*.csv`; same-statement Plonky3 baseline `plonky3-hop1-x86.csv`) | Proof size exact; time within +-15%; RSS within +-10% and < 2 GiB at 30 MP |
| **C3** | Private bounded relay (`H <= 3`), no in-circuit hashing, upstream pixels hidden, soundness checks reject tampering | `repro/full.sh --exp e2e`, `cargo test --profile ci --locked` | `results/csv/e2e.csv` (`results/reference/hops-*.csv`), test suite output | Proof size exact; time/RSS within tolerance; all unit, integration, and negative tests pass |
| **C4** | Baseline JPEG output proved at Hop 3; browser/Node WebAssembly SIMD128 verifier accepts the same bundle | `repro/full.sh --exp e2e`, `repro/wasm/verify.mjs`, `repro/wasm/verify_parallel.mjs`, `repro/wasm/browser.mjs` | `results/csv/e2e.csv`, Wasm logs (`results/reference/wasm.csv`, `phone-wasm.csv`, `laptop-wasm.csv`) | Native and Wasm accept the same proofs; Wasm time within +-20%; RSS within +-10% |
| **C5** | Three-hop folded proof size (~0.6-0.8 MB) and end-to-end prover/verifier cost across tiers | `repro/run_all.sh --full` (`repro/full.sh --exp e2e`) | `results/csv/e2e.csv`, `results/csv/proofsize.csv` (`results/reference/hops-*.csv`, `results/reference/ledger.csv`; lattice PCS comparison `lattice-pcs-x86.csv`) | All proof-component byte counts exact; time within +-15%; RSS within +-10% |
| **C6** | Near-linear scaling in pixel count ({1, 3, 12, 30} MP) and core count ({1, 2, 4, 8, 16} cores) | `repro/full.sh --exp scaling --sizes "1mp 3mp 12mp 30mp"` | `results/csv/scaling.csv` (`results/reference/scaling.csv`) | Proof sizes exact; times within +-15% on reference CPU and near-linear scaling preserved |

The quick check (`repro/quick.sh`, below) exercises every claim functionally at 1 MP on any hardware: it runs the camera, all three hops, the native and WebAssembly verifiers, the rejection and zero-knowledge tests, and compares the byte-exact values (proof, commitment and signature sizes) with the reference. The time, memory and scaling criteria of C1, C2, C5 and C6 need the full mode on the reference hardware.

Post-quantum Module-SIS parameter estimates can be recomputed directly with `python3 -I tools/msis_estimate.py`.

## Requirements

### Hardware

| Mode | Minimum Cores | Minimum RAM | Disk | Notes |
| --- | --- | --- | --- | --- |
| Quick (`--quick`) | 4 (x86-64 AVX2 or ARM64) | 8 GB | 5 GB | About 13 minutes including builds (measured), under 30 minutes in any case; needs Node 18+ and `clang` for the WebAssembly step (skipped otherwise) |
| Full, one tier (`--full`) | 8 physical cores (16 for 16-core scaling rows) | 16 GB | 20 GB | Pinned to one L3 cache domain via `repro/lib/ccd_pin.sh` |
| Baselines, reduced | 16 cores | 64 GB | 100 GB | Excludes high-RAM full-resolution baseline rows |
| Baselines, full | 32+ cores | 1 TB (for VerITAS Mode 2 / large Jolt); 128 GB for the rest | 500 GB | See `baselines/` |

Reference measurements shipped in `results/reference/` were collected on the following CPU platforms:

- **AMD EPYC 9755** (Zen 5, 8 physical cores / 16 threads pinned in one L3 domain): AVX-512 tier (`hops-x86-avx512.csv`), ISA-capped AVX2 comparison (`hops-x86-avx2.csv`), AVX-512 and AVX2 pixel/core scaling (`scaling.csv`), WebAssembly verification (`wasm.csv`), and editor/PCS/Plonky3 baselines (`baselines-editor-x86.csv`, `lattice-pcs-x86.csv`, `plonky3-hop1-x86.csv`).
- **AMD EPYC 7763** (Zen 3, 8 physical cores / 16 threads pinned in one L3 domain): AVX2 tier (`hops-zen3-avx2.csv`).
- **Arm Neoverse-N1** (8 cores / 8 threads for editor tier; 4 pinned cores at 3.0 GHz for camera measurement and projection): ARM editor tier (`hops-arm.csv`), camera reference (`results/bayer_camera_n1.csv`), and camera baselines (`camera-baselines-arm.csv`).
- **Cortex-A35 board RK3308B** (4 cores, 512 MB RAM): direct on-device camera measurements (`camera.csv`, `camera-baselines-board.csv`, `ct-camera-a35.csv`).
- **Consumer browser verifier devices**: Intel Core Ultra 5 228V laptop in Edge (`laptop-wasm.csv`) and Pixel 10 / Pixel 8a phones in Chrome (`phone-wasm.csv`).

### OS and Software

- **OS**: Linux (x86-64 or ARM64) with Bash, `taskset`, and GNU `/usr/bin/time`.
- **Rust toolchain**: pinned by `rust-toolchain.toml` (`1.99.1`, `profile = "minimal"`, target `wasm32-unknown-unknown`). All build commands pass `--locked` against the committed `Cargo.lock`.
- **C compiler**: system `cc` (GCC or Clang) to compile the vendored ML-DSA-65 C and assembly sources in `vendor/mldsa/`.
- **Python**: Python 3.10 or newer. All `repro/` scripts use only the Python standard library (`python3 -I`).
- **Optional**:
  - Clang with WebAssembly support (`CC_wasm32_unknown_unknown`), `ar`, and Node.js (plus Playwright for headless Chromium) for the WebAssembly verifier in `repro/wasm/`.
  - Python `Pillow` and `NumPy` for optional JPEG conformance tests, plus `rawpy` (and `tomli` on Python 3.10) for fetching and converting optional real 14-bit DNG frames (`tools/corpus/README.md`, `ZKD_CORPUS_DIR`).

## Getting Started

### 1. Build and Test

```bash
cargo build --release --locked
cargo test --profile ci --locked
```

Some JPEG conformance tests invoke Python with `Pillow` and `NumPy` and are skipped when those modules are missing (the quick check, including its rejection tests, does not need them); optional real-image tests read `ZKD_CORPUS_DIR` when set.

The default run uses reduced sample counts for the statistical zero-knowledge and soundness checks and skips a few slow variants. The full suite (200-sample indistinguishability tests, 3 MP verifier-key differentials, alternative JL and matrix modes, exhaustive encoder conformance) runs with:

```bash
cargo test --profile ci --locked --workspace --features zkd-engine/slow-tests,jpeg-ref/slow-tests
```

### 2. Quick Mode (Under 30 Minutes)

Run the end-to-end kick-the-tires check:

```bash
bash repro/run_all.sh --quick
```

This invokes `repro/quick.sh`. It picks the build tier from the CPU flags (`repro/lib/detect_tier.sh`: `avx512`, `avx2`, or `portable` for any x86-64 CPU with AVX2/BMI2/ADX; `arm` or `arm-generic` on AArch64) and then runs ten steps:

1. Builds `bayer_camera_bench`, `develop_bench`, `chain_bench`, and `bundle_gen` with `--locked`.
2. Runs the 12 MP streaming Bayer camera signer (AES Crypto Extensions and portable AES).
3. Runs Hop 1 RAW development at 1 MP (`1280x800`).
4. Runs the 3-hop chain at 1 MP (Hop 3 requantizes to quality 75, the headline configuration).
5. Builds the engine unit tests and runs 15 rejection tests (forged signature bit, tampered hop header, swapped hand-off witness, removed hop, shifted quantized coefficient, remainder outside its interval, non-canonical JPEG entropy encoding, tampered sum-check and GKR transcripts, and others).
6. Runs 4 zero-knowledge statistical tests (witness-independence of masked transcripts, camera blinding indistinguishability).
7. Builds `verifier-wasm` (SIMD128), verifies the 1 MP bundle in Node with one thread and with a worker pool, and checks that a bundle with one flipped byte is rejected. This step is reported as SKIP, with the reason, if Node 18 or newer, a WebAssembly-capable `clang`, `ar`, or the `wasm32-unknown-unknown` Rust target is missing.
8. Aggregates the CSV rows into `results/csv/summary.csv`.
9. Generates `results/generated/numbers.tex`.
10. Compares the byte-exact outputs with `results/reference/`.

It prints a PASS/FAIL/SKIP table. Use `--size tiny` (`256x256`) or `--size 0.25mp` (`512x512`) for a faster smoke run. Exit status is `0` if and only if no check fails (skipped checks do not fail the run). Each run clears `results/csv/*.csv` first (`--keep-csv` appends instead).

Measured on a 4-core allocation of an Intel Xeon Gold 6230 (2 physical cores with SMT, 8 GB cgroup limit, no AVX-512 IFMA, so the `portable` tier; fresh checkout, empty `target/`): the whole command takes **13 min 8 s**, of which 3 min 39 s build the benchmarks, 4 min 50 s build and run the rejection tests, and 2 min 51 s build the WebAssembly verifier. The Node verification itself took about 75 s over its four runs on that machine (hardware dependent: about 17 s on a recent desktop core). The peak resident set of any process is **2.3 GiB** (the compiler); the proving benchmarks peak at 0.65 GiB. A machine with four physical cores finishes sooner.

On four Arm Neoverse-N1 cores (`arm` tier, 8 GB) the same command takes **23 min 2 s** (build 374 s, rejection tests including their build 677 s, WebAssembly build 189 s, one-thread Wasm verification 22.6 s) with a 2.8 GiB peak, all checks passing. That leaves little margin below 30 minutes on slower Arm boards; `--skip-tests` and `--skip-wasm` (forwarded by `run_all.sh --quick`) skip the unit-test and WebAssembly steps, which then show as SKIP.

Expected output summary (timings vary with hardware):

```text
================ zkDarkroom QUICK SUMMARY ================
CHECK                        STATUS DETAILS
---------------------------- ------ ----------------------------------------
build_release_locked         PASS   4 binaries (...s)
hop0_camera_12mp_ce          PASS   total=...s (...s)
hop0_camera_12mp_noce        PASS   total=...s (...s)
hop1_develop_1mp             PASS   prove_s=... verify_s=... (...s)
e2e_chain_1mp                PASS   prove_chain_s=... verify_s=... proof_total=755501 (...s)
negative_tests               PASS   15 passed (...s)
zk_smoke_tests               PASS   4 passed (...s)
wasm_build                   PASS   verifier_wasm.wasm + ... B bundle (...s)
wasm_verify_1thread          PASS   median_ms=... (...s)
wasm_verify_workers          PASS   workers 1,4 accept, same decision as 1 thread (...s)
wasm_rejects_tampered        PASS   flipped byte rejected
collect_results              PASS   wrote ... summary rows ...
make_paper_numbers           PASS   wrote ... active keys to results/generated/numbers.tex ...
check_expected_exact         PASS   (18/18 exact values equal the reference)
==========================================================
wall time: ... s
OVERALL: PASS (14 checks passed, 0 skipped)
```

`make_paper_numbers` reports most paper keys as missing data in quick mode (for example `4/818 active keys`); this is expected, since the 1 MP quick run produces only a few of the measurements behind the paper, and the step passes as long as the generator runs. `check_expected_exact` runs `python3 -I repro/check_expected.py --exact-only`. Quick mode runs at reduced size on arbitrary hardware, so this check compares only the values that do not depend on either: proof, commitment, and digest bytes (camera commitment and signature sizes, and the 1 MP three-hop proof with its per-component sizes). Rows match on hop, statement, frame size, and phase, ignoring tier, core count, and variant. It applies no time or memory tolerances, and it skips allocator high-water rows. The ISA-tier and timing comparisons of the next sections need the full mode on the reference hardware.

### Docker (Clean-Room Build)

`docker/Dockerfile` builds a clean-room image: Ubuntu 24.04 pinned by digest, the pinned Rust toolchain with its `wasm32-unknown-unknown` target, `build-essential`, GNU `time`, Python 3, Clang and `llvm-ar` for the WebAssembly step, and Node.js 26 LTS (checksums verified). The image compiles the workspace with `--locked` and runs as a non-root user; the workspace has no third-party crates, so `cargo` works offline in the container. From the repository root:

```bash
docker build -t zkdarkroom -f docker/Dockerfile .
docker run --rm -it --cpuset-cpus=0-3 zkdarkroom repro/quick.sh
```

The image build takes 20-25 minutes on a desktop x86-64 machine (most of it compiles the workspace and the WebAssembly verifier) and produces a 2.1 GB image. In the container, `quick.sh` rebuilds the benchmark and test binaries with the flags of the detected tier and reuses the prebuilt WebAssembly verifier; on an Intel Core i7-11700K (`avx512` tier) on four cores the whole run took 8-8.5 minutes (build about 234 s, rejection tests including their build about 220 s), all 14 checks passing. `--cpuset-cpus=0-3` restricts the container to four CPUs, and `quick.sh` derives its thread count from them; `--cpus=4` would only cap CPU time and leave the thread count at the host's. Drop `-it` when running without a terminal (for example from a script or CI job). To keep the logs, CSV files and generated numbers, mount a host directory and point `quick.sh` at it (build with `--build-arg UID=$(id -u) --build-arg GID=$(id -g)` so the container user can write to it):

```bash
mkdir -p quick-out
docker run --rm -it --cpuset-cpus=0-3 -v "$PWD/quick-out:/artifact/quick-out" zkdarkroom \
  repro/quick.sh --out-dir quick-out/raw --csv-dir quick-out/csv --gen-dir quick-out/generated
```

`--build-arg WITH_TEX=1` also installs TeX Live for the results PDF in `repro/latex/`; `quick.sh` does not need it. Docker does not expose core pinning or frequency control, so the container is meant for the quick mode and for functional checks; the timed full mode runs on the host.

### 3. Supported Multi-Hop Edits and Quick CLI Example

`chain_bench` and `bundle_gen` support the following edits across the three-hop chain:

- **Hop 1 (RAW development)**: demosaicing, white balance, color transform, exposure, tone curve, optional pixel-domain redaction (`hop1_box=x,y,w,h`), and uplink DCT.
- **Hop 2 (private coefficient-domain edits)**: MCU-aligned crop (`hop2=crop`), MCU redaction (`hop2=redact`), requantization (`hop2=requant`), `2x` DCT-domain downscale (`hop2=downscale`), and orientation + linear tone + requantization (`hop2=orient`).
- **Hop 3 (public baseline JPEG output)**: identity selection (`hop3=sel`), requantization (`hop3=requant`), `2x` DCT-domain downscale (`hop3=downscale`), and orientation + linear tone + requantization (`hop3=orient`).

The `orient` edit is a divisor-bearing coefficient-domain transform usable at Hop 2 and Hop 3. It applies any of the 8 MCU-aligned lossless JPEG orientations (`orient=identity|fliph|flipv|rot180|transpose|rot90|rot270|transverse`, default `rot90`) together with an unclamped coefficient-domain linear tone map (`tone=num_y,num_c,den,offset`, default `1,1,1,0`, setting luma contrast `num_y/den`, chroma saturation `num_c/den`, and luma brightness `offset` with `1 <= den <= 64`, `1 <= num_y <= 4 * den`, `0 <= num_c <= 4 * den`, `|offset| <= 255`) and requantization. The output quantization tables are the `q=` tables transposed along with the axes, so setting `q=` equal to the input quality with identity tone (`1,1,1,0`) yields a lossless rotation. Every output coefficient must stay in the baseline JPEG range (DC in `[-1024, 1023]`, AC in `[-1023, 1023]`); otherwise the prover stops with an out-of-range error.

Kick-the-tires `chain_bench` run at `256x256` with Hop 3 orientation, linear tone, and requantization:

```bash
cargo run --release --locked -p zkd-engine --bin chain_bench -- \
  w=256 h=256 hop3=orient orient=rot90 tone=9,8,8,4 q=75 threads=4 vthreads=1 reps=1
```

## Full Mode per Tier

`repro/run_all.sh --full` wraps `repro/full.sh`, which runs 5 timed repetitions after warm-up pinned to 8 physical cores inside one L3 domain (and 4 cores for the camera signer). `repro/full.sh` runs the headline chain with the redaction box, crop and requantization to quality 75; on a 16-thread AVX-512 node a single repetition at 12 and 30 MP reproduces the frozen proof sizes (769,749 B and 775,621 B, and every per-component size in `hops-x86-avx512.csv`). Select the ISA tier with `--tier`:

```bash
# AVX-512 tier (e.g., AMD EPYC 9755)
bash repro/run_all.sh --full --tier avx512

# AVX2 tier (e.g., AMD EPYC 7763, or AVX2-capped build on AMD EPYC 9755)
bash repro/run_all.sh --full --tier avx2

# ARM64 tier (e.g., Arm Neoverse-N1)
bash repro/run_all.sh --full --tier arm --smt off

# Scaling sweep across resolutions and core counts
bash repro/run_all.sh --full --tier avx512 --exp scaling --sizes "1mp 3mp 12mp 30mp"
```

Individual experiments can be selected with `--exp camera`, `--exp hop1`, `--exp e2e`, or `--exp scaling` (comma-separated). Use `--dry-run` to inspect planned commands without building or running benchmarks.

Additional platform harnesses:

- **Camera matrix and Cortex-A35 projection**: `tools/bayer_camera_bench.sh` (direct 4-core / 1-core matrix on Arm Neoverse-N1 or Cortex-A35 board RK3308B) and `python3 -I tools/project_camera.py` (Cortex-A35 projection from Arm Neoverse-N1 timings).
- **WebAssembly verifier**: see [repro/wasm/README.md](repro/wasm/README.md) for building `verifier-wasm` (`wasm32-unknown-unknown` with `+simd128`) and timing single-thread Node.js, worker-pool Node.js, and headless Chromium verification.

## Results Layout

```text
results/
  bayer_camera_n1.csv          # Reference Arm Neoverse-N1 Bayer camera timings
  expected/
    tolerances.toml            # Metric tolerances used by repro/check_expected.py
  reference/                   # Frozen reference CSVs backing the paper numbers
    camera.csv                 # Cortex-A35 board RK3308B camera measurements
    hops-x86-avx512.csv        # AMD EPYC 9755 (AVX-512) 12/30 MP 3-hop chain
    hops-x86-avx2.csv          # AMD EPYC 9755 (AVX2-capped) 12/30 MP 3-hop chain
    hops-zen3-avx2.csv         # AMD EPYC 7763 (AVX2) 12/30 MP 3-hop chain
    hops-arm.csv               # Arm Neoverse-N1 12/30 MP 3-hop chain
    m4pro-measured.csv         # Supplementary archival Apple M4 Pro rows (earlier build, not in paper)
    m4pro-projected.csv        # Supplementary archival M4 Pro projection from Neoverse-N1 (not in paper)
    scaling.csv                # Pixel (1-30 MP) and core (1-16C) scaling on AMD EPYC 9755 (AVX-512 and AVX2)
    wasm.csv                   # Node.js and Chromium Wasm SIMD128 verification
    real-data.csv              # Real CC0 DNG crops next to synthetic frames of the same size
    fidelity.csv               # Integer pipeline vs floating-point reference
    fidelity-libraw.csv        # Integer pipeline vs LibRaw on the real corpus
    jpeg-huffman.csv           # Canonical Annex K vs optimized Huffman file size
    ct-camera.csv              # Camera kernel timing test and object-code scan (Neoverse-N1)
    ct-camera-a35.csv          # Camera kernel timing test on the Cortex-A35 board
    params.csv                 # Module-SIS and security parameters (repro/security_params.py)
    camera-baselines-arm.csv   # Arm Neoverse-N1 camera baselines and A35 projections
    camera-baselines-board.csv # Camera baselines measured on the Cortex-A35 board
    baselines-editor-x86.csv   # AMD EPYC 9755 editor baselines
    baselines-reported.csv     # Author-reported numbers of baselines without public code
    laptop-wasm.csv            # Browser verification on a consumer laptop (Edge, Web Workers)
    phone-wasm.csv             # Browser verification on two Android phones (Chrome, Web Workers)
    lattice-pcs-x86.csv        # Lattice polynomial-commitment comparison (AMD EPYC 9755)
    plonky3-hop1-x86.csv       # Plonky3 ZK STARK baseline for the Hop 1 statement (AMD EPYC 9755)
    ledger.csv                 # Commit-and-prove 3-hop proof-size accounting (cross-check of the measured chain3 mode)
  csv/                         # Generated fresh unified CSVs (git-ignored)
  raw/                         # Generated raw logs and sysinfo.txt (git-ignored)
  generated/                   # Generated numbers.tex (git-ignored)
  paper-results.pdf            # Standalone compiled tables and scaling figure (git-ignored)
```

Unified CSV files share an 18-column schema:

```text
system,variant,hop,statement,size_mp,width,height,isa,cores,threads,phase,rep,seconds,peak_rss_kib,proof_bytes,comm_bytes,digest,src_version
```

Validate freshly produced CSVs in `results/csv/` against `results/reference/`:

```bash
python3 -I repro/check_expected.py --csv-dir results/csv --ref-dir results/reference
```

Tolerances in `results/expected/tolerances.toml` (the default mode of `check_expected.py`, used on the reference hardware and tier) require exact matches on proof bytes, commitment bytes, and digests (baselines with run-to-run varying proofs use a median band: 1% for TilesProof, 5% for VerITAS Mode 2), +-15% on native and camera timings (+-20% on Wasm timings), and +-10% on peak RSS.

## Expected Run Times

| Workload | Reference Hardware | Approximate Wall Time |
| --- | --- | --- |
| `--from-reference` (regenerate `numbers.tex`) | Any Linux host | < 5 s |
| `--quick` (builds, 12 MP camera, 1 MP Hop 1 and 3-hop chain, rejection and ZK tests, Node Wasm verification, exact-size check) | 4 cores, 8 GB RAM | about 13 min (measured: 13 min 8 s on a 4-thread Xeon Gold 6230 allocation) |
| `--full --tier avx512` (12/30 MP, 5 reps) | AMD EPYC 9755 (8C/16T) | ~1-3 h |
| `--full --tier avx2` (12/30 MP, 5 reps) | AMD EPYC 7763 (8C/16T) | ~2-4 h |
| `--full --tier arm` (12/30 MP, 5 reps) | Arm Neoverse-N1 (8C/8T) | ~3-5 h |
| Camera matrix (12/30 MP, CE + no-CE, 5 reps) | Cortex-A35 board RK3308B (4C) | ~5 min |
| Wasm SIMD128 verifier (12/30 MP, Node + Chromium) | AMD EPYC 9755 | ~15 min |
| Baselines (reduced / full) | 16-32+ cores, 64 GB-1 TB RAM | ~8 h / 2-4 days |

## How Numbers Reach the Paper

Every quantitative result in the paper is generated programmatically from CSV data through `repro/paper_numbers.toml`:

```text
results/reference/*.csv  (or fresh results/csv/*.csv)
        |
        v
repro/make_paper_numbers.py  (+ repro/paper_numbers.toml)
        |
        v
results/generated/numbers.tex  (\expandafter\def\csname gen@<key>\endcsname{<value>})
```

To regenerate `results/generated/numbers.tex` directly from the shipped reference CSVs without running benchmarks (and compile the standalone `results/paper-results.pdf` via `repro/latex/paper-results.tex` when `latexmk` is installed):

```bash
bash repro/run_all.sh --from-reference
bash repro/run_all.sh --pdf   # rebuild only results/paper-results.pdf
```

To check that a paper's generated numbers file is in exact sync with `results/reference/`:

```bash
bash repro/check_paper_sync.sh path/to/paper_generated_numbers.tex
```

See [repro/README.md](repro/README.md) for detailed documentation of all reproduction and verification scripts.

## Baselines

Scripts and pinned upstream commits for all prior-system comparisons live in `baselines/`:

- **Camera baselines** (VerITAS Mode 1/2, HyperVerITAS, TilesProof, VIMz native Poseidon, Stock C2PA): see [baselines/camera/README.md](baselines/camera/README.md) and `baselines/camera/run_all.sh`.
- **Editor baselines** (HyperVerITAS, VerITAS Mode 1/2, TilesProof, VIMz): `baselines/run_editor.sh` and `baselines/<system>/reproduce.sh`.
- **Same-statement Plonky3 ZK STARK baseline** (Hop 1 RAW development): see [baselines/plonky3/README.md](baselines/plonky3/README.md) and `baselines/plonky3/reproduce.sh`.
- **Lattice PCS baselines** (Greyhound, Akita): `baselines/lattice-pcs/reproduce.sh`.
- **Same-statement Jolt zkVM baseline** (Hop 1 DNG development and Hop 3 JPEG DCT with BlindFold ZK): see [baselines/jolt/README.md](baselines/jolt/README.md) and `baselines/jolt/reproduce.sh`.

## Citation

Citation metadata for this artifact is in [CITATION.cff](CITATION.cff).

## Licence

This workspace is dual-licensed under **MIT OR Apache-2.0**; see [LICENSE](LICENSE). Vendored and fetched third-party components carry their own licences; see [THIRD_PARTY.md](THIRD_PARTY.md).
