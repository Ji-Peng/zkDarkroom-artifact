# WebAssembly chain verifier

Install the pinned Rust toolchain and its `wasm32-unknown-unknown` target, and install
Clang with WebAssembly support and an archive tool. The portable ML-DSA implementation
is compiled from the vendored C sources. Set `CC_wasm32_unknown_unknown` and
`AR_wasm32_unknown_unknown` if the tools are not named `clang` and `ar`.

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --locked --target wasm32-unknown-unknown -p verifier-wasm
cargo run --release --locked -p zkd-engine --bin bundle_gen -- /tmp/bundle.bin
node repro/wasm/verify.mjs "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/verifier_wasm.wasm" /tmp/bundle.bin 5
```

If `CARGO_TARGET_DIR` is unset, use `target` in its place. The harness reports the
median end-to-end time, including decoding and profile derivation, and the phase times
from the last verification. It exits with status 1 when verification rejects. The
verifier imports `env.monotonic_now_ms`, which must return monotonic milliseconds, and
`env.host_aes_ecb(key, key_len, blocks, n)`, an optional block cipher used only after the
host calls the export `set_host_aes(1)`: it encrypts `n` 16-byte blocks of linear memory in
place under the 16- or 32-byte AES key and returns 1. With `--host-aes` the harness supplies it
from Node's OpenSSL (hardware AES where available); without the flag the verifier uses its
portable AES and the import is a stub. Both settings produce the same accept/reject result.
The timing buffer returned by `timings_ptr` and `timings_len` is valid until the next
verification. The API uses one verifier thread and scalar implementations where no
wasm-specific kernel is available.

For larger experiments, pass the desired width and height to `bundle_gen`, for example
`bundle_gen /tmp/bundle-12mp.bin 4000 3000 hop1_box=1360,1024,1264,944 hop3=requant q=75`
(redaction box at Hop 1; Hop 2 crops to the shared rectangle by default at 4000x3000 and
6000x5000; `crop=mx,my,mw,mh` sets another one in MCUs). Proving at 12 or 30 MP takes a few
minutes and several GiB of memory.

The harness flags `--no-shared` (bundle proved with `bundle_gen ... shared=0`), `--entrywise`
and `--coeff-agg` select the per-object public matrices and the previous aggregation paths of
the verifier; the decision is the same.

## Parallel verification in workers

The verification splits into jobs over one decoded bundle: windows of the Level-0 aggregation
of each hop, the two upstream hops (each with its summed windows; each returns its
folded-terminal statement), and the final hop, which runs up to the tail merge without the
upstream statements and finishes with both of them on the same worker. The bundle is accepted
exactly when every job accepts, which is the single-thread decision. The module needs neither
shared memory nor threads; each worker holds its own instance.

- `jobs.mjs`: the jobs over one instance (exports `load_bundle`, `job_window`, `job_upstream`,
  `job_final_begin`, `job_final_finish`, `output_ptr`, `output_len`).
- `worker.js`: the worker; the same file runs as a Node worker thread and as a browser module
  worker (messages `init`, `load`, `job`).
- `parallel.mjs`: the scheduler over a pool of workers, shared by both front ends.
- `verify_parallel.mjs`: Node front end, `node repro/wasm/verify_parallel.mjs verifier.wasm
  bundle.bin [iterations] [--workers=1,2,4,8] [--parts=a,b,c] [--trace]`; it compares every
  decision with the single-thread one and reports the median wall-clock time, bundle loading
  included.
- `index.html`: browser front end. Serve this directory over HTTP with `verifier_wasm.wasm`
  and `bundle.bin` next to it (or pick the files); `?auto=1&single=1&reps=3&workers=1,2,4,8`
  runs without interaction and leaves the results in `window.verifyResults`.
- `browser.mjs`: headless timing of `index.html` with Playwright,
  `PLAYWRIGHT_CORE=/path/to/node_modules/playwright-core node repro/wasm/browser.mjs
  verifier.wasm bundle.bin [reps] [--workers=1,2,4,8]`.
