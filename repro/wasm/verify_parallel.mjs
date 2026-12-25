// Node harness: verify a bundle with 1, 2, 4, 8 worker threads and compare with the
// single-thread decision.
// Usage: node repro/wasm/verify_parallel.mjs verifier.wasm bundle.bin [iterations] [--workers=1,2,4,8] [--parts=a,b,c] [--trace]
import { readFile } from 'node:fs/promises';
import { Worker } from 'node:worker_threads';
import { instantiate } from './jobs.mjs';
import { pool, initPool, loadPool, verifyParallel, defaultParts } from './parallel.mjs';

const args = process.argv.slice(2);
const opt = (k) => args.find((a) => a.startsWith(`--${k}=`))?.split('=')[1];
const [wasmPath, bundlePath, countArg = '3'] = args.filter((a) => !a.startsWith('--'));
const count = Number(countArg);
if (!wasmPath || !bundlePath || !Number.isSafeInteger(count) || count < 1) {
  console.error('Usage: node repro/wasm/verify_parallel.mjs verifier.wasm bundle.bin [iterations] [--workers=1,2,4,8] [--parts=a,b,c] [--trace] [--no-single]');
  process.exit(2);
}
const counts = (opt('workers') || '1,2,4,8').split(',').map(Number);
const fixedParts = opt('parts')?.split(',').map(Number);
const module = await WebAssembly.compile(await readFile(wasmPath));
const bundle = new Uint8Array(await readFile(bundlePath)).buffer;
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

let single = null;
if (!args.includes('--no-single')) {
  const v = await instantiate(module);
  const t = performance.now();
  single = v.verify(bundle);
  console.log(`single result=${single === 1 ? 'accept' : 'reject'} ms=${(performance.now() - t).toFixed(1)}`);
}
let mismatch = false;
for (const n of counts) {
  const t0 = performance.now();
  const ws = Array.from({ length: n }, () => {
    const w = new Worker(new URL('./worker.js', import.meta.url));
    const adapter = { postMessage: (m, t) => w.postMessage(m, t), onmessage: null };
    w.on('message', (d) => adapter.onmessage && adapter.onmessage(d));
    w.on('error', (e) => { console.error(e); process.exit(1); });
    return { w, adapter };
  });
  const slots = pool(ws.map((x) => x.adapter));
  await initPool(slots, module);
  const tInit = performance.now() - t0;
  let parts = fixedParts || defaultParts(n);
  const jpegWorkers = fixedParts ? Math.max(1, fixedParts[2] || 1) : null;
  const times = [];
  const loads = [];
  let res;
  for (let i = 0; i < count; i++) {
    const tl = performance.now();
    if (!(await loadPool(slots, bundle, jpegWorkers))) throw new Error('bundle does not decode');
    const lms = performance.now() - tl;
    parts = fixedParts || defaultParts(n, slots.hopWeights);
    res = await verifyParallel(slots, parts);
    loads.push(lms);
    times.push(lms + res.ms);
    if (single !== null && (res.accept ? 1 : 0) !== single) mismatch = true;
  }
  const mb = (b) => (b / (1024 * 1024)).toFixed(1);
  const totalWasmMem = res.workerMemBytes.reduce((a, b) => a + b, 0);
  const perWorkerMem = res.workerMemBytes.map(mb).join(',');
  const rssMb = mb(process.memoryUsage().rss);
  console.log(`workers=${n} parts=${parts.join(',')} result=${res.accept ? 'accept' : 'reject'} median_ms=${median(times).toFixed(1)} load_ms=${median(loads).toFixed(1)} init_ms=${tInit.toFixed(1)} wasm_mem_mb=${mb(totalWasmMem)}[${perWorkerMem}] rss_mb=${rssMb} iterations=${count}`);
  if (args.includes('--trace')) {
    for (const t of res.trace) console.log(`  w${t.worker} ${t.kind}${t.hop ? ` hop${t.hop}` : ''}${t.part !== undefined && t.kind === 'window' ? ` part${t.part}` : ''} start=${(t.start ?? 0).toFixed(0)} ms=${(t.ms ?? 0).toFixed(0)} mem_mb=${mb(t.memBytes || 0)} ok=${t.ok}`);
  }
  await Promise.all(ws.map((x) => x.w.terminate()));
}
if (mismatch) { console.error('parallel decision differs from the single-thread decision'); process.exit(1); }
