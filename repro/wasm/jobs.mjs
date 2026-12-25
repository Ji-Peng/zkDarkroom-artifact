// Verifier jobs over one WebAssembly instance (Node and browsers). Every job copies its input
// into linear memory, runs one export and copies the output back out.

export async function instantiate(module) {
  let memory;
  const imports = {
    env: {
      monotonic_now_ms: () => performance.now(),
      // Host block cipher stub: the portable AES of the module is used.
      host_aes_ecb: () => 0,
    },
  };
  const instance = module instanceof WebAssembly.Module
    ? await WebAssembly.instantiate(module, imports)
    : (await WebAssembly.instantiate(module, imports)).instance;
  const x = instance.exports;
  memory = x.memory;
  if (x.mac_selftest(7) !== 1 || x.mac_selftest(12345) !== 1) throw new Error('slot accumulator self-test failed');
  if (typeof x.aes_selftest === 'function' && x.aes_selftest(7) !== 1) throw new Error('AES PRG self-test failed');

  const withInput = (bytes, f) => {
    const n = bytes ? bytes.byteLength : 0;
    const ptr = n ? x.bundle_alloc(n) : 0;
    try {
      if (n) new Uint8Array(memory.buffer, ptr, n).set(new Uint8Array(bytes));
      return f(ptr, n);
    } finally {
      if (n) x.bundle_free(ptr, n);
    }
  };
  const output = () => new Uint8Array(memory.buffer, x.output_ptr(), x.output_len()).slice().buffer;
  const phases = () => new TextDecoder().decode(new Uint8Array(memory.buffer, x.timings_ptr(), x.timings_len()));

  return {
    exports: x,
    // Single-threaded verification of a whole bundle (1 accept, 0 reject).
    verify(bundle) {
      return withInput(bundle, (p, n) => x.verify_bundle(p, n));
    },
    load(bundle) {
      return withInput(bundle, (p, n) => x.load_bundle(p, n)) === 1;
    },
    loadPrefix(prefix) {
      const fn = typeof x.load_bundle_prefix === 'function' ? x.load_bundle_prefix : x.load_bundle;
      return withInput(prefix, (p, n) => fn(p, n)) === 1;
    },
    proofPrefixLen() {
      return typeof x.bundle_proof_prefix_len === 'function' ? x.bundle_proof_prefix_len() : 0;
    },
    memoryBytes() {
      return memory.buffer.byteLength;
    },
    hopWeights() {
      if (typeof x.hop_l0_weight !== 'function') return [0, 0, 0];
      return [x.hop_l0_weight(1), x.hop_l0_weight(2), x.hop_l0_weight(3)];
    },
    // Run one job; returns { ok, out, phases }.
    run(job) {
      let ok;
      switch (job.kind) {
        case 'window': ok = x.job_window(job.hop, job.part, job.parts); break;
        case 'upstream': ok = withInput(job.input, (p, n) => x.job_upstream(job.hop, p, n)); break;
        case 'final_begin': ok = withInput(job.input, (p, n) => x.job_final_begin(p, n)); break;
        case 'final_finish': ok = withInput(job.input, (p, n) => x.job_final_finish(p, n)); break;
        default: throw new Error(`unknown job ${job.kind}`);
      }
      return { ok: ok === 1, out: output(), phases: phases() };
    },
  };
}

// Canonical SOI + JFIF 1.01 APP0 header starting every published baseline JPEG.
const CANONICAL_SOI_APP0 = [
  0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46,
  0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
];

// Fast hint for the proof-prefix byte length before `[u32 LE jpeg_len][jpeg_bytes]`.
// Validated canonically by both the Hop 3 full decode and the Hop 1/2 prefix decode; any
// mismatch falls back cleanly to the exact offset reported by the Hop 3 worker.
export function hintProofPrefixLen(bundle) {
  const u8 = new Uint8Array(bundle);
  const n = u8.length;
  if (n < 26 || u8[n - 2] !== 0xff || u8[n - 1] !== 0xd9) return null;
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  for (let pos = 4; pos + 22 <= n; pos++) {
    if (u8[pos] !== 0xff || u8[pos + 1] !== 0xd8 || u8[pos + 2] !== 0xff || u8[pos + 3] !== 0xe0) {
      continue;
    }
    let match = true;
    for (let k = 4; k < CANONICAL_SOI_APP0.length; k++) {
      if (u8[pos + k] !== CANONICAL_SOI_APP0[k]) { match = false; break; }
    }
    if (match && dv.getUint32(pos - 4, true) === n - pos) {
      return pos - 4;
    }
  }
  return null;
}

// Concatenate window outputs (each already length-prefixed) for an upstream or final job.
export function concatBuffers(buffers) {
  const total = buffers.reduce((s, b) => s + b.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const b of buffers) { out.set(new Uint8Array(b), off); off += b.byteLength; }
  return out.buffer;
}

// Two statements, each prefixed by its little-endian u64 length.
export function packStatements(sts) {
  const parts = [];
  for (const s of sts) {
    const len = new Uint8Array(8);
    new DataView(len.buffer).setBigUint64(0, BigInt(s.byteLength), true);
    parts.push(len.buffer, s);
  }
  return concatBuffers(parts);
}
