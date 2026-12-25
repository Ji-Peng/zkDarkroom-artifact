// Parallel chain verification over a pool of workers (Node worker threads or browser Web
// Workers running worker.js). The jobs are: windows of the Level-0 aggregation of each hop,
// the two upstream hops (each with its summed windows, returning its statement), and the final
// hop split at the tail merge (begin, then finish with both statements on the same worker).
// The chain is accepted exactly when every job accepts, which is the single-thread decision.
import { concatBuffers, hintProofPrefixLen, packStatements } from './jobs.mjs';

// Wrap a worker-like object ({postMessage, onmessage}) into request/response promises.
export function pool(workers) {
  const slots = workers.map((w, i) => {
    const s = { w, i, busy: false, wait: new Map(), next: 0 };
    w.onmessage = (data) => {
      const key = data.op === 'done' || data.op === 'error' ? data.id : data.op;
      const r = s.wait.get(key);
      if (r) { s.wait.delete(key); data.op === 'error' ? r.reject(new Error(data.error)) : r.resolve(data); }
    };
    s.call = (msg, key, transfer) => new Promise((resolve, reject) => {
      s.wait.set(key, { resolve, reject });
      w.postMessage(msg, transfer || []);
    });
    return s;
  });
  return slots;
}

export async function initPool(slots, module) {
  await Promise.all(slots.map((s) => s.call({ op: 'init', module }, 'ready')));
}

export async function loadPool(slots, bundle, jpegWorkers = null) {
  const n = slots.length;
  const jpegCount = Math.min(n, Math.max(1, jpegWorkers ?? (n === 1 ? 1 : (n >= 10 ? 2 : 1))));
  const firstJpegSlot = n - jpegCount;
  for (const s of slots) {
    s.hasJpeg = s.i >= firstJpegSlot;
    s.memBytes = 0;
    s.peakMemBytes = 0;
  }
  const sendLoad = (s, buf, mode) =>
    s.call({ op: 'load', bundle: buf, mode }, 'loaded', [buf]).then((r) => {
      if (r.memBytes) {
        s.memBytes = r.memBytes;
        s.peakMemBytes = Math.max(s.peakMemBytes, r.memBytes);
      }
      return r;
    });

  let ok = false;
  let jpegReply = null;
  if (jpegCount === n) {
    const rs = await Promise.all(slots.map((s) => sendLoad(s, bundle.slice(0), 'full')));
    ok = rs.every((r) => r.ok);
    jpegReply = rs[0];
  } else {
    const hint = hintProofPrefixLen(bundle);
    const jpegSlots = slots.filter((s) => s.hasJpeg);
    const prefixSlots = slots.filter((s) => !s.hasJpeg);
    if (hint !== null) {
      const [jrs, prs] = await Promise.all([
        Promise.all(jpegSlots.map((s) => sendLoad(s, bundle.slice(0), 'full'))),
        Promise.all(prefixSlots.map((s) => sendLoad(s, bundle.slice(0, hint), 'prefix'))),
      ]);
      jpegReply = jrs[0];
      const jpegOk = jrs.every((r) => r.ok);
      const exactPrefix = jpegOk ? jpegReply.proofPrefixLen : 0;
      if (!jpegOk) {
        ok = false;
      } else if (exactPrefix === hint && prs.every((r) => r.ok)) {
        ok = true;
      } else if (exactPrefix > 0 && exactPrefix <= bundle.byteLength) {
        // Fallback when the fast hint did not match the exact decoded proof-prefix boundary.
        const retry = await Promise.all(
          prefixSlots.map((s) => sendLoad(s, bundle.slice(0, exactPrefix), 'prefix')),
        );
        ok = retry.every((r) => r.ok);
      }
    } else {
      const jrs = await Promise.all(jpegSlots.map((s) => sendLoad(s, bundle.slice(0), 'full')));
      jpegReply = jrs[0];
      if (jrs.every((r) => r.ok) && jpegReply.proofPrefixLen > 0) {
        const exactPrefix = jpegReply.proofPrefixLen;
        const prs = await Promise.all(
          prefixSlots.map((s) => sendLoad(s, bundle.slice(0, exactPrefix), 'prefix')),
        );
        ok = prs.every((r) => r.ok);
      }
    }
  }
  slots.hopWeights = ok && jpegReply && Array.isArray(jpegReply.weights) ? jpegReply.weights : [0, 0, 0];
  slots.proofPrefixLen = ok && jpegReply ? jpegReply.proofPrefixLen : 0;
  return ok;
}

// Cost-weighted Level-0 window split `[p1, p2, p3]` for `n` workers using the loaded bundle's
// relative Level-0 hop weights `[w1, w2, w3]` (any valid choice gives the exact same decision).
// Keeps workers saturated across Hop 1 and Hop 2 (and Hop 3 at higher worker counts) without
// oversubscribing Hop 1 pre-Level-0 overhead when few workers are available.
export function defaultParts(n, weights = null) {
  if (n <= 2) return [0, 0, 0];
  const valid = Array.isArray(weights) && weights.length === 3 && weights[0] > 0;
  const [w1, w2, w3] = valid ? weights : [305368, 87837, 54226];
  if (n === 3) return [2, 0, 0];
  if (n <= 6) {
    const p2 = n >= 4 && w2 > 0 ? Math.min(3, Math.max(2, Math.round((n * w2) / (w1 + w2)))) : 0;
    return [n, p2, 0];
  }
  // Reserve one worker for `final_begin` (or split Hop 3 when `n >= 10` and Hop 3 is heavy),
  // and allocate the remaining workers between Hop 1 and Hop 2 proportionally to their L0 weights.
  const p3 = n >= 10 && w3 * 3 >= w1 ? 2 : 0;
  const budget = Math.max(2, n - (p3 > 0 ? p3 : 1));
  const total12 = w1 + w2;
  let p2 = w2 > 0 ? Math.max(2, Math.round((budget * w2) / total12)) : 0;
  let p1 = Math.max(2, budget - p2);
  if (p2 === 1) { p2 = 0; p1 = budget; }
  return [p1, p2, p3];
}

// Verify the loaded bundle on `slots`; `parts[h]` windows for hop h + 1 (0: no windows, the
// hop aggregates its own Level 0). Returns { accept, ms, trace }.
export async function verifyParallel(slots, parts = defaultParts(slots.length, slots.hopWeights)) {
  const t0 = performance.now();
  const trace = [];
  const jobs = [];
  const add = (j) => { j.id = jobs.length; j.deps = j.deps || []; jobs.push(j); return j; };
  const win = [[], [], []];
  const n = slots.length;
  const fitAll = parts[0] + parts[1] + (parts[2] || 1) <= n;
  for (let h = 0; h < 3; h++) {
    // Launch lower-index windows first (`part = 0` carries dense camera/commitment columns).
    // When all initial windows fit on idle workers, launch Hop 1 and Hop 2 windows together at t=0.
    const prio = h === 0 ? 1 : (h === 1 ? (fitAll ? 1 : 3) : (fitAll ? 2 : 4));
    for (let p = 0; p < parts[h]; p++) {
      win[h].push(add({ kind: 'window', hop: h + 1, part: p, parts: parts[h], prio }));
    }
  }
  const u1 = add({ kind: 'upstream', hop: 1, deps: win[0], prio: 1 });
  const u2 = add({ kind: 'upstream', hop: 2, deps: win[1], prio: 2 });
  const fb = add({ kind: 'final_begin', deps: win[2], prio: fitAll ? 2 : 3 });
  const ff = add({ kind: 'final_finish', deps: [u1, u2, fb], prio: 0, sameAs: fb });
  const inputOf = (j) => {
    if (j.kind === 'upstream' || j.kind === 'final_begin') return j.deps.length ? concatBuffers(j.deps.map((d) => d.out)) : null;
    if (j.kind === 'final_finish') return packStatements([u1.out, u2.out]);
    return null;
  };
  let accept = true;
  let failed = null;
  const needsJpeg = (j) => j.hop === 3 || j.kind === 'final_begin' || j.kind === 'final_finish';
  const hasPrefixOnly = slots.some((s) => !s.hasJpeg);
  await new Promise((resolve) => {
    let running = 0;
    const done = () => jobs.every((j) => j.finished);
    const pump = () => {
      if (failed || done()) { if (running === 0) resolve(); return; }
      for (const s of slots) {
        if (s.busy) continue;
        const ready = jobs
          .filter((j) => !j.started && j.deps.every((d) => d.finished)
            && (!j.sameAs || j.sameAs.slot === s)
            && (!needsJpeg(j) || s.hasJpeg))
          .sort((a, b) => {
            if (hasPrefixOnly && s.hasJpeg) {
              const aj = needsJpeg(a) ? 0 : 1;
              const bj = needsJpeg(b) ? 0 : 1;
              if (aj !== bj) return aj - bj;
            }
            return a.prio - b.prio || a.id - b.id;
          });
        const j = ready[0];
        if (!j) continue;
        j.started = true; j.slot = s; s.busy = true; running++;
        const input = inputOf(j);
        const ts = performance.now() - t0;
        const msg = { op: 'job', id: `j${j.id}`, job: { kind: j.kind, hop: j.hop || 0, part: j.part || 0, parts: j.parts || 0, input } };
        s.call(msg, `j${j.id}`, input ? [input] : []).then((r) => {
          if (r.memBytes) {
            s.memBytes = r.memBytes;
            s.peakMemBytes = Math.max(s.peakMemBytes || 0, r.memBytes);
          }
          j.out = r.out; j.finished = true; s.busy = false; running--;
          trace.push({ kind: j.kind, hop: j.hop, part: j.part, worker: s.i, start: ts, ms: r.ms, ok: r.ok, memBytes: r.memBytes || 0 });
          if (!r.ok) { accept = false; failed = j; }
          pump();
        }, (e) => { failed = j; accept = false; s.busy = false; running--; trace.push({ kind: j.kind, error: String(e) }); pump(); });
      }
      if (running === 0 && !done()) { accept = false; failed = failed || 'stalled'; resolve(); }
    };
    pump();
  });
  return {
    accept,
    ms: performance.now() - t0,
    trace,
    workerMemBytes: slots.map((s) => s.peakMemBytes || 0),
  };
}
