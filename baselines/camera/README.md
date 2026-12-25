# Camera baselines

Run on Linux with four available physical cores, sufficient memory and disk, and the required toolchains:

```sh
baselines/camera/run_all.sh 0-3 12MP 30MP
```

The first argument is a `taskset` CPU list containing exactly four CPUs; subsequent arguments are sizes. Defaults are 12MP and 30MP. The runner builds and runs each camera step, saves logs in `results/raw/camera-baselines/`, and writes `results/csv/camera-baselines-arm.csv`. Set `BASE_WORK` to choose the scratch directory (default: the system temporary directory), `TCPU=neoverse-n1` for the reference build, and `CAM_PERF=1` if perf counters are accessible. `CAM_WARMUP` and `CAM_REPS` default to 1 and 5. Builds use release mode; VerITAS and HyperVerITAS use Rust nightly-2026-05-22, and the native hash uses stable Rust and locked dependencies. Node.js, npm, Python, taskset, GNU time, Python cryptography, and network access are needed. HyperVerITAS also needs Python venv, NumPy and Pillow. Upstream checkouts and dependencies are fetched on first use. Stock C2PA uses the installed Python cryptography/OpenSSL; record its version for comparisons.

The harness times the camera computation, excluding input generation, and reports the median and maximum process RSS, including input. Optional perf counters cover the whole process. `tools/project_camera.py` supplies scalar and NEON projection ratios; the CSV retains the source schema. The reference CSV in `results/reference/` preserves the original measurements. Performance and crypto-extension availability depend on the machine. Mode 2 can require tens of GiB of memory.

| System | Pinned upstream commit | Camera step |
| --- | --- | --- |
| VerITAS Mode 1 and Mode 2 | `9947301146297c883e3c515c367e264eaee24178` | LCG hash and Poseidon (1 and 4 threads); FRI commitment |
| HyperVerITAS | `915c48a29252067121832ea9c51fdaff5ec9a961` | Brakedown commitment |
| TilesProof | `da4d23d70475b48ad134b0cfa40b70d643f65e81` | Node and native Poseidon tile hash |
| VIMz | `9505c178cd7767bdbd74857617a6968df699d8de` | Native Poseidon image hash |
| Stock C2PA | system OpenSSL | SHA-256 and ECDSA P-256 |

Upstreams are `https://github.com/zk-VerITAS/VerITAS`, `https://github.com/glgreiner/HyperVerITAS`, `https://github.com/pierpaolodm/Privacy-PreservingProofs4EditedPhotos`, and `https://github.com/zero-savvy/vimz`. The VIMz pin is on `pets-2025-artifact`. Native Poseidon uses circomlibjs 0.1.7 for constants and checks its output against circomlibjs before timing. HyperVerITAS requires powers of two: 8.4MP and 16.8MP bracket 12MP, while 30MP is padded to 2^25 pixels. TilesProof uses approximately 12.04MP and 30.43MP of tiles; Mode 2's 30MP case uses approximately 33MP. C2PA hashes buffers sized to representative quality-90 JPEGs; it does not encode a JPEG or construct a complete C2PA manifest.

## Measuring on the camera board

The camera steps of the systems that fit 512 MB (VerITAS Mode 1 with 1 and 4 threads, the TilesProof and VIMz native ports, stock C2PA with and without the ARMv8 crypto extensions) can also be measured directly on a 4x Cortex-A35 board instead of being projected. Cross-build static aarch64 binaries with `-C target-cpu=cortex-a35 -C target-feature=+crt-static` (never on the board), copy them over, run the same camera commands under `camera_lib.sh` (`taskset -c 0-3`, performance governor, one warm-up, median of 5; 30 MP runs longer than ten minutes use a median of 3), and summarize the `CAMRUN` lines with:

```sh
python3 -I baselines/camera/camera_board_csv.py --out results/reference/camera-baselines-board.csv LOG...
```

The board CSV has the columns `system, phase, size, measured, board_seconds, board_rss_kb, ipc, fits_512mb, n1_rss_kb, note`. Stock C2PA falls back to `ctypes` on the system libcrypto when python3-cryptography is missing. The inputs are the same frames as the camera rows (hash-of-JPEG statements use buffers sized to the q90 JPEG of the same frame). The upstream Node.js TilesProof camera step needs more than ten minutes per 12 MP run and is not measured on the board. VerITAS Mode 2 and HyperVerITAS exceed the board memory (see `n1_rss_kb`) and are recorded as `measured = no`.
