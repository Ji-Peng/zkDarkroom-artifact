# Artifact Reproduction Pipeline (`repro/`)

This directory contains the portable reproduction, validation, and paper-number generation scripts for **zkDarkroom**. All scripts run on standard Linux x86-64 or ARM64 hosts using only Bash, Python 3.10+ (standard library only, `python3 -I`), Rust (`--locked`), and GNU `/usr/bin/time`.

## Entry Point (`repro/run_all.sh`)

`repro/run_all.sh` dispatches between the artifact modes:

```bash
bash repro/run_all.sh --quick           # kick-the-tires check via repro/quick.sh (< 30 min)
bash repro/run_all.sh --full            # full benchmark suite via repro/full.sh
bash repro/run_all.sh --from-reference  # regenerate numbers.tex and build results/paper-results.pdf (if latexmk is on PATH)
bash repro/run_all.sh --pdf             # build standalone results/paper-results.pdf from repro/latex/paper-results.tex
```

Any additional flags passed with `--quick` or `--full` are forwarded directly to `repro/quick.sh` or `repro/full.sh`. The standalone LaTeX results document (`repro/latex/paper-results.tex`, float numbering in `repro/latex/paper_map.toml`) compiles to `results/paper-results.pdf` via `repro/latex/latexmkrc`.

## Quick Start (`repro/quick.sh`)

Run the quick verification suite on small sizes (`<= 1 MP` for development and 3-hop chain, plus the 12 MP streaming camera check):

```bash
bash repro/quick.sh
```

Options:

```bash
bash repro/quick.sh --size tiny --reps 1      # 256x256 smoke run (seconds)
bash repro/quick.sh --size 0.25mp --reps 1    # 512x512 run
bash repro/quick.sh --size 1mp --threads 8    # default 1280x800 quick run
bash repro/quick.sh --dry-run                 # print commands without executing
```

`quick.sh` chooses the build tier from the CPU flags (`repro/lib/detect_tier.sh`; `--tier` overrides), builds the release binaries (`--locked`), runs `bayer_camera_bench`, `develop_bench`, and `chain_bench` (Hop 3 requantizing to quality 75) under `/usr/bin/time -v`, clears and rewrites the unified CSV rows in `results/csv/` (`--keep-csv` appends), aggregates them into `results/csv/summary.csv`, generates `results/generated/numbers.tex`, runs `check_expected.py --exact-only` against `results/reference/`, and prints a PASS/FAIL table. Further steps build and run 15 engine rejection tests and 4 zero-knowledge statistical tests, and verify a 1 MP bundle with `verifier-wasm` in Node (one thread, a worker pool, and a tampered bundle that must be rejected; SKIP with a reason if Node 18+, a wasm-capable `clang`, or the wasm32 Rust target is absent). It finishes in about 13 minutes on four threads, including all builds.

To exercise alternative Hop 2/Hop 3 edits directly (including `hop2=orient` or `hop3=orient` for MCU-aligned orientation + linear tone + requantization with `orient=<name>` and `tone=num_y,num_c,den,offset`), invoke `chain_bench` or `bundle_gen` directly; for example, a small `256x256` smoke run:

```bash
cargo run --release --locked -p zkd-engine --bin chain_bench -- \
  w=256 h=256 hop3=orient orient=rot90 tone=9,8,8,4 q=75 threads=4 vthreads=1 reps=1
```

## Full Reproduction (`repro/full.sh`)

Run the full headline suite (12 MP and 30 MP, 5 timed repetitions after warm-up, pinned to 8 physical cores inside one L3 cache domain):

```bash
bash repro/full.sh
```

Common subsets and overrides:

```bash
bash repro/full.sh --tier avx2 --sizes 12mp --reps 3
bash repro/full.sh --exp camera --camera-sizes "12mp 30mp"
bash repro/full.sh --exp hop1,e2e --sizes "12mp 30mp" --threads 16 --vthreads 1
bash repro/full.sh --exp scaling --sizes "1mp 3mp 12mp 30mp"
bash repro/full.sh --clean                    # clear results/csv/*.csv first
bash repro/full.sh --dry-run                  # inspect planned commands
```

For browser and Node.js WebAssembly SIMD128 verification, see [repro/wasm/README.md](wasm/README.md).

## Expected-Result Verification (`repro/check_expected.py`)

Compare freshly generated CSVs in `results/csv/` against the frozen reference set in `results/reference/` using the per-metric tolerances in `results/expected/tolerances.toml` (time +-15% native and camera, +-20% Wasm; RSS +-10%; proof bytes, commitment bytes, and digests exact):

```bash
python3 -I repro/check_expected.py --csv-dir results/csv --ref-dir results/reference
```

With `--exact-only`, rows are matched ignoring variant, tier, cores, and threads, and only proof, commitment, and digest bytes are compared (no times, no memory); this is what quick mode uses, because its sizes and hardware differ from the reference. Add `--verbose` to display every individual metric check, or `--ref-file <name.csv>` to pin comparison against a specific reference file (for example, `hops-zen3-avx2.csv` vs `hops-x86-avx2.csv`). Exits non-zero on any failure or if no row groups overlap.

## Post-Processing and Paper Sync

All benchmark scripts append rows to `results/csv/*.csv` (`camera.csv`, `hops.csv`, `e2e.csv`, `proofsize.csv`, `scaling.csv`) in one 18-column schema:

```text
system,variant,hop,statement,size_mp,width,height,isa,cores,threads,phase,rep,seconds,peak_rss_kib,proof_bytes,comm_bytes,digest,src_version
```

- **Aggregate statistics** (medians, min/max, peak RSS max, exact proof-byte consistency):

  ```bash
  python3 -I repro/collect_results.py --csv-dir results/csv --out results/csv/summary.csv
  ```

- **Generate LaTeX macros** (`\expandafter\def\csname gen@<key>\endcsname{<value>}`):

  ```bash
  python3 -I repro/make_paper_numbers.py \
    --map repro/paper_numbers.toml \
    --csv-dir results/csv \
    --out results/generated/numbers.tex
  ```

  Add `--isa avx512` (or `avx2`, `arm`) when `results/csv/` contains multiple ISA tiers, and `--strict` to fail if any active entry in `paper_numbers.toml` has no matching rows. Missing active keys and commented `# TODO:` entries are always listed on stderr.

- **Check paper synchronization** (`repro/check_paper_sync.sh`):

  Regenerate `numbers.tex` from `results/reference/` into a temporary directory and diff it against the paper's copy (exits non-zero on any difference):

  ```bash
  bash repro/check_paper_sync.sh path/to/paper_generated_numbers.tex
  ```

- **Source archive packaging and leak scan** (`tools/make-archive.sh`):

  Packages `git archive HEAD` into a deterministic `.tar.gz` after scanning for home paths, e-mail addresses, IPv4 addresses, private-key headers, `.env` files, files over 5 MB, and any optional `$DENYLIST` regex file.

## Helpers (`repro/lib/`)

- `repro/lib/detect_tier.sh`: prints the most capable build tier the CPU supports (`avx512`, `avx2`, `portable`, `arm`, `arm-generic`); a tier is chosen only if every compile-time feature of its flag set is present, since a CPU with AVX-512 but without IFMA (Skylake-X, Cascade Lake) would otherwise fail with an illegal instruction.
- `repro/lib/sysinfo.sh`: records CPU model/flags, L3 topology, SMT, governor, frequency snapshots, boost state, kernel, `rustc -vV`, sanitized `RUSTFLAGS`, and source digest into `results/raw/<run>/sysinfo.txt` (never logs hostname, username, or absolute paths).
- `repro/lib/ccd_pin.sh`: pins a command via `taskset` to `N` physical cores from the largest available L3 cache domain (`--smt on|off`, `--print`).
- `repro/lib/parse_bench.py`: parses `bayer_camera_bench`, `develop_bench`, and `chain_bench` logs together with `/usr/bin/time -v` RSS output into unified CSV rows.

## Additional Evaluations (`tools/eval/`)

Standalone scripts under `tools/eval/` (see [tools/eval/README.md](../tools/eval/README.md) and pinned Python 3.12 requirements in [tools/eval/requirements.txt](../tools/eval/requirements.txt)) write CSV summaries under `results/`:

- `tools/eval/fidelity_libraw.py`: compares zkDarkroom's deterministic RAW development (`eval_develop`) against its float64 reference and LibRaw (`rawpy`) in both 8-bit sRGB and tone-curve-matched modes (`results/fidelity_libraw.csv`).
- `tools/eval/jpeg_huffman_overhead.py`: measures canonical Annex K vs optimized Huffman JPEG size overhead on the real corpus and synthetic 12/30 MP frames emitted via `eval_jpeg_emit` (`results/jpeg_huffman_overhead.csv`).
- `tools/eval/ct_camera.sh`: runs `tools/ct_scan.py` on AArch64 camera commitment kernel symbols and the dudect-style Welch t-test binary `eval_ct_camera` (`results/ct_camera.csv`).
