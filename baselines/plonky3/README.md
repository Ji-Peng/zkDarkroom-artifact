# Plonky3 Zero-Knowledge Baseline (Hop 1: RAW Development + Uplink DCT)

Hand-written, post-quantum, zero-knowledge multi-AIR STARK baseline for the full Hop 1 pipeline:

1. **RAW development (`zkd-dng-core`):** 12 fused 5x5 integer kernels, reflect-101 borders, even-offset cropping, solid redaction boxes, Euclidean division by `2^shift`, and pure-integer tone/sRGB table lookup.
2. **Uplink DCT & quantization (`zkd-jpeg-core::McuOperator`):** fused BT.601 RGB-to-YCbCr, 4:2:0 chroma box averaging, orthonormal 8x8 Type-II DCTs (`scale_shift = 16`, Q75 default), and Euclidean division by `D_f = 2^16 * Q_f` with exact remainder range checks.

By default (`--output-hash` off), the developed output stays hidden inside the hiding FRI main-trace commitment (matching a hidden Hop 1 output commitment). Passing `--output-hash` adds `OutputHashAir` (a degree-2 BabyBear Poseidon2-16 overwrite sponge) as an ablation exposing an 8-element public output digest.

Full-frame Hop 1 runs (`--no-crop`) trim non-MCU-multiple sensor sizes to the largest `(16x16)`-aligned crop anchored at `(0, 0)` (`4000x3000 -> 4000x2992`, `6000x5000 -> 6000x4992`).

## Pinned Dependencies

| Component | Repository | Commit | Licence |
|---|---|---|---|
| Plonky3 (`p3-batch-stark`, `p3-lookup`, `p3-fri`, `p3-merkle-tree`, `p3-baby-bear`, ...) | `https://github.com/Plonky3/Plonky3` | `62b250308b405e4a03181f0884d55b504d1657f3` | MIT OR Apache-2.0 |
| Rust toolchain | `rust-toolchain.toml` | `1.99.1` | — |

Commit `62b250308b405e4a03181f0884d55b504d1657f3` (Plonky3 PR `#2591`, directly atop `main` commit `0d803737b681774186cd283b1fd2d8e493655c82`) provides:

1. Cross-AIR LogUp lookups in `p3-batch-stark` + `p3-lookup`.
2. Hiding polynomial commitments via `HidingFriPcs` (`fri/src/hiding_pcs.rs`) and leaf-salted Merkle commitments via `MerkleTreeHidingMmcs` (`merkle-tree/src/hiding_mmcs.rs`).
3. Uniform zero-sum masking of per-AIR LogUp accumulators and published `BatchProof::lookup_terminals` under `HidingFriPcs` (`batch-stark/src/prover.rs::accumulator_offsets`, `lookup/src/logup.rs::offset_accumulator` / `masked_terminal`, `batch-stark/src/transcript.rs::permutation_phase`).

## Cryptographic Configuration & FRI Security

- **Base field:** `BabyBear` ($p = 2^{31} - 2^{27} + 1 = 2{,}013{,}265{,}921$, two-adicity `27`).
- **Extension field:** `BinomialExtensionField<BabyBear, 4>` ($\approx 123.6$-bit challenge field).
- **Hash & Merkle tree:** Width-16 Poseidon2 over BabyBear (`default_babybear_poseidon2_16`, $x^7$ S-box, $R_F = 8, R_P = 13$), `PaddingFreeSponge<Perm, 16, 8, 8>`, `TruncatedPermutation<Perm, 2, 8, 16>`, `MerkleTreeHidingMmcs` with `DIGEST_ELEMS = 8` ($\approx 247$-bit digests), `SALT_ELEMS = 4` ($\approx 123.6$-bit per-leaf hiding salt), `cap_height = 4` (16-digest cap, 512 bytes).
- **Hiding FRI parameters:**
  - `log_blowup = 2` (Reed-Solomon rate $\rho = 1/4$)
  - `num_queries = 50`
  - `query_proof_of_work_bits = 16`
  - `log_final_poly_len = 0`, `max_log_arity = 2` (4-ary FRI folding)
  - `num_random_codewords = 4` ($\ge \text{Challenge::DIMENSION} = 4$)
- **Conjectured FRI soundness (ethSTARK):**
  $$\text{log\_blowup} \times \text{num\_queries} + \text{query\_proof\_of\_work\_bits} = 2 \times 50 + 16 = 116\text{ bits} \ge 100\text{ bits}.$$
- **Per-AIR trace height bounds:**
  - Minimum `MIN_TRACE_HEIGHT = 256` satisfies the `HidingFriPcs` hiding budget $N \ge 2(\text{num\_queries} + 4 \cdot \text{num\_opening\_points}) = 116$.
  - Maximum `MAX_AIR_HEIGHT = 2^{27 - 1 - 2} = 2^{24} = 16{,}777{,}216` accommodates ZK domain doubling (`is_zk = 1`) and `log_blowup = 2` inside BabyBear's `2^27` two-adic subgroup. Packing `BayerInputAir` 4-wide (`2^23` at 30 MP) and automatically splitting `DevelopAir` into horizontal scanline strips (`2` strips of `2^24` at 30 MP full frame) keeps every AIR within `2^24` up to 30 MP full frame (`6000x5000 -> 6000x4992`).

## Multi-AIR Layout

Every AIR maintains maximum constraint degree `2`, so under `is_zk = 1` every AIR uses `log_num_quotient_chunks = 1` (4 committed quotient chunks) and fits cleanly inside `log_blowup = 2`.

| AIR | Included In | Height | Main Cols | Prep Cols | Periodic Cols (Period 16) | Role & Buses |
|---|---|---|---:|---:|---:|---|
| `BayerInputAir` | `dng`, `hop1` | `max(ceil(W*H / 4), 256).next_pow2()` | 8 | 5 | 0 | Committed 14-bit Bayer sensor frame packed 4 samples/row (`2^22` at 12 MP, `2^23` at 30 MP). Provides `(sample_idx, b_val)` on `bayer`; checks `b_val < 2^bits` on `range_bayer`. |
| `DevelopAir` (1+ strips) | `dng`, `hop1` | `<= 2^24` per strip (`1` strip `<= 12 MP`, `2` strips at `30 MP` full) | 34 | 16 | 0 | 4-step scanline warmup + horizontal 5-tap reflect-101 shift register; 12 fused 5x5 kernels, Euclidean division by `2^shift`, solid redactions. Queries `bayer` (5), `range_rem` (3), `tone` (3); emits `(pixel_idx, r, g, b)` on `rgb` when `hop1`. |
| `ToneTableAir` | `dng`, `hop1` | `max(table.size() / 16, 256)` | 16 | 18 | 0 | Public tone/sRGB table from `zkd-dng-core::Table` packed 16 entries/row (`2^14` rows for a `2^18` table). Provides `tone`. |
| `RangeTableAir` | `dng`, `hop1` | `4,096` (`2^12`) | 8 | 9 | 0 | Shared `[0, 2^14)` range table packed 4 entries/row. Provides `range_bayer` (`[0, 2^bits)`) and `range_rem` (`[0, 2^shift)`). |
| `DctLumaAir` | `hop1` | `max((4 * N_mcu + 1) * 16, 256).next_pow2()` | 160 | 7 | 209 | Exact symmetry-factored BT.601 Y + 8x8 DCT + Euclidean quantization (`4` blocks/MCU, `16` rows/block, `4` coeffs drained/row; `2^23` at 30 MP). Pulls `rgb` (4/row); checks `r_lo14`, `q_shifted`, `span_q - q_shifted` on `range_bayer` and `r_q`, `Q_f - 1 - r_q` on `range_rem`. |
| `DctChromaAir` | `hop1` | `max((N_mcu + 1) * 16, 256).next_pow2()` | 344 | 20 | 409 | Exact 4:2:0 box-sum + symmetry-factored BT.601 Cb & Cr + 8x8 DCT + quantization in parallel (`16` rows/MCU, `8` coeffs drained/row; `2^21` at 30 MP). Pulls `rgb` (16/row); checks remainders and coefficient bounds on `range_bayer` and `range_rem`. |
| `OutputHashAir` | `--output-hash` only | `max(ceil(N_out / 8), 256).next_pow2()` | 580 | 9 | 0 | Optional ablation: degree-2 BabyBear Poseidon2-16 overwrite sponge hashing RGB (`dng`) or shifted DCT coefficients (`hop1`) into 8 public values. |

## Building & Running

```bash
# Run integration, bit-for-bit cross-check, multi-strip, ZK terminal masking, and negative tests:
RUSTFLAGS="-C target-cpu=native" cargo test --release --manifest-path baselines/plonky3/Cargo.toml --test hop1_tests -- --test-threads=1

# Build and run the host binary on a synthetic frame (default: --stmt hop1, hidden committed output):
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path baselines/plonky3/Cargo.toml --bin zkd-p3-host
./target/release/zkd-p3-host --stmt hop1 --w 64 --h 64 --seed 1 --threads 4 --timings

# Benchmark reproduction script (0.25 MP, 1 MP, 3 MP; 12 MP and 30 MP gated by ALLOW_LARGE=1):
bash baselines/plonky3/reproduce.sh 0.25mp 1mp 3mp
ALLOW_LARGE=1 bash baselines/plonky3/reproduce.sh 12mp 30mp
ALLOW_LARGE=1 NO_CROP=1 REDACT_DEFAULT=1 bash baselines/plonky3/reproduce.sh 12mp 30mp
```

The host prints a structured `RESULT system=plonky3-zk stmt=<hop1|dng> ...` line and a `CSV,...` line matching the `baselines/jolt` schema (`setup_s`, `prove_s = witness_s + prove_s`, `verify_s`, `proof_bytes`, `peak_rss_kib`, `digest`, `src_version`).
