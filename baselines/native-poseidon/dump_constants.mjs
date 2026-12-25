// Dump circomlib's optimized Poseidon constants (C, S, M, P) for the widths used by the
// camera hashers as decimal strings: t = 3 (Poseidon(2)) and t = 17 (Poseidon(16)).
// Usage: node dump_constants.mjs <path to circomlibjs> > constants.json
import { pathToFileURL } from "url";
import path from "path";
const root = process.argv[2];
const mod = await import(pathToFileURL(path.join(root, "src", "poseidon_constants_opt.js")).href);
const c = mod.default;
const dec = (x) => (Array.isArray(x) ? x.map(dec) : BigInt(x).toString());
const out = {};
for (const t of [3, 17]) {
  out[`t${t}`] = { C: dec(c.C[t - 2]), S: dec(c.S[t - 2]), M: dec(c.M[t - 2]), P: dec(c.P[t - 2]) };
}
process.stdout.write(JSON.stringify(out));
