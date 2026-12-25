import { readFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import { createCipheriv } from 'node:crypto';

const args = process.argv.slice(2);
const hostAes = args.includes('--host-aes');
const ringJl = args.includes('--ring-jl');
const jlTower = !args.includes('--jl-dense') && !args.includes('--ring-jl');
const scalarMac = args.includes('--scalar-mac');
const sharedOff = args.includes('--no-shared');
const sharedRowsOff = args.includes('--entrywise');
const coeffAgg = args.includes('--coeff-agg');
const [wasmPath, bundlePath, countArg = '5'] = args.filter((a) => !a.startsWith('--'));
const count = Number(countArg);
if (!wasmPath || !bundlePath || !Number.isSafeInteger(count) || count < 1) {
  console.error('Usage: node repro/wasm/verify.mjs verifier.wasm bundle.bin [iterations] [--host-aes] [--ring-jl] [--jl-dense] [--scalar-mac] [--no-shared] [--entrywise] [--coeff-agg]');
  process.exit(2);
}
const wasm = await readFile(wasmPath);
const bundle = await readFile(bundlePath);
// Optional host block cipher (`--host-aes`): AES-128/256 in ECB mode over blocks prepared by
// the verifier, with one cipher object per key.
const ciphers = new Map();
let memoryRef;
function hostAesEcb(keyPtr, keyLen, blocksPtr, n) {
  const mem = new Uint8Array(memoryRef.buffer);
  const key = Buffer.from(mem.subarray(keyPtr, keyPtr + keyLen));
  const id = key.toString('latin1');
  let cipher = ciphers.get(id);
  if (!cipher) {
    cipher = createCipheriv(keyLen === 16 ? 'aes-128-ecb' : 'aes-256-ecb', key, null);
    cipher.setAutoPadding(false);
    ciphers.set(id, cipher);
  }
  const len = 16 * n;
  mem.set(cipher.update(mem.subarray(blocksPtr, blocksPtr + len)), blocksPtr);
  return 1;
}
const { instance } = await WebAssembly.instantiate(wasm, {
  env: {
    monotonic_now_ms: () => performance.now(),
    host_aes_ecb: hostAes ? hostAesEcb : () => 0,
  },
});
const { memory, bundle_alloc, bundle_free, verify_bundle, timings_ptr, timings_len, set_host_aes, set_ring_jl, set_jl_tower, set_simd_mac, mac_selftest, aes_selftest, set_shared_matrices, set_shared_rows, set_ntt_agg } = instance.exports;
memoryRef = memory;
set_host_aes(hostAes ? 1 : 0);
set_ring_jl(ringJl ? 1 : 0);
set_jl_tower(jlTower ? 1 : 0);
set_simd_mac(scalarMac ? 0 : 1);
set_shared_matrices(sharedOff ? 0 : 1);
set_shared_rows(sharedRowsOff ? 0 : 1);
set_ntt_agg(coeffAgg ? 0 : 1);
if (mac_selftest(7) !== 1 || mac_selftest(12345) !== 1) {
  console.error('slot accumulator self-test failed');
  process.exit(1);
}
if (typeof aes_selftest === 'function' && aes_selftest(7) !== 1) {
  console.error('AES PRG self-test failed');
  process.exit(1);
}
const ptr = bundle_alloc(bundle.length);
new Uint8Array(memory.buffer, ptr, bundle.length).set(bundle);
const times = [];
let result;
try {
  for (let i = 0; i < count; i++) {
    const start = performance.now();
    const current = verify_bundle(ptr, bundle.length);
    times.push(performance.now() - start);
    if (result !== undefined && result !== current) throw new Error('inconsistent verification results');
    result = current;
  }
} finally {
  bundle_free(ptr, bundle.length);
}
times.sort((a, b) => a - b);
const mid = Math.floor(count / 2);
const median = count % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2;
console.log(`result=${result === 1 ? 'accept' : 'reject'} median_ms=${median.toFixed(3)} iterations=${count} host_aes=${hostAes ? 1 : 0} ring_jl=${ringJl ? 1 : 0} jl_tower=${jlTower ? 1 : 0} simd_mac=${scalarMac ? 0 : 1} shared=${sharedOff ? 0 : 1} shared_rows=${sharedRowsOff ? 0 : 1} ntt_agg=${coeffAgg ? 0 : 1}`);
const timings = new TextDecoder().decode(new Uint8Array(memory.buffer, timings_ptr(), timings_len()));
if (timings) console.log(`last_run_phases_seconds:\n${timings.trimEnd()}`);
process.exitCode = result === 1 ? 0 : 1;
