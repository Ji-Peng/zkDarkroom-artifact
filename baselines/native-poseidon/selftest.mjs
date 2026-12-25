// Reference digests from circomlibjs (BN254) for the native implementation's self-test.
// Usage: node selftest.mjs <path to circomlibjs>
import { createRequire } from "module";
const require = createRequire(import.meta.url);
const { buildPoseidon } = require(process.argv[2]);
const p = await buildPoseidon();
const F = p.F;
const p16 = Array.from({ length: 16 }, (_, i) => BigInt(i + 1));
console.log(`P2=${F.toObject(p([1n, 2n]))}`);
console.log(`P16=${F.toObject(p(p16))}`);
