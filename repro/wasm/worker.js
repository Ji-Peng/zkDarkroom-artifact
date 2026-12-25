// Verifier worker: the same file runs as a Node worker thread and as a browser module worker.
// Messages: {op:'init', module} -> {op:'ready'}; {op:'load', bundle} -> {op:'loaded', ok, ms};
// {op:'job', id, job} -> {op:'done', id, ok, out, ms, phases} (out is transferred).
import { instantiate } from './jobs.mjs';

let post;
let listen;
if (typeof self === 'undefined' || typeof self.postMessage !== 'function') {
  const { parentPort } = await import('node:worker_threads');
  post = (m, t) => parentPort.postMessage(m, t);
  listen = (f) => parentPort.on('message', f);
} else {
  post = (m, t) => self.postMessage(m, t);
  listen = (f) => { self.onmessage = (e) => f(e.data); };
}

let v;
listen(async (msg) => {
  try {
    if (msg.op === 'init') {
      v = await instantiate(msg.module);
      post({ op: 'ready' });
    } else if (msg.op === 'load') {
      const t = performance.now();
      const ok = msg.mode === 'prefix' ? v.loadPrefix(msg.bundle) : v.load(msg.bundle);
      post({
        op: 'loaded',
        ok,
        ms: performance.now() - t,
        weights: ok ? v.hopWeights() : [0, 0, 0],
        proofPrefixLen: ok ? v.proofPrefixLen() : 0,
        memBytes: v.memoryBytes(),
      });
    } else if (msg.op === 'job') {
      const t = performance.now();
      const r = v.run(msg.job);
      post({ op: 'done', id: msg.id, ok: r.ok, out: r.out, ms: performance.now() - t, phases: r.phases, memBytes: v.memoryBytes() }, [r.out]);
    }
  } catch (e) {
    post({ op: 'error', id: msg.id, error: String(e && e.stack || e) });
  }
});
