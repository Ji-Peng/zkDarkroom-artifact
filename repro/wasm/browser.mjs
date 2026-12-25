// Headless-browser timing of index.html: serves this directory, the verifier module and a
// bundle over HTTP on localhost and opens the page in Chromium (Playwright).
// Usage: PLAYWRIGHT_CORE=/path/to/node_modules/playwright-core node repro/wasm/browser.mjs verifier.wasm bundle.bin [reps] [--workers=1,2,4,8]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const [wasmPath, bundlePath, reps = '1'] = args.filter((a) => !a.startsWith('--'));
const workers = args.find((a) => a.startsWith('--workers='))?.split('=')[1] || '1,2,4,8';
if (!wasmPath || !bundlePath || !process.env.PLAYWRIGHT_CORE) {
  console.error('Usage: PLAYWRIGHT_CORE=/path/to/playwright-core node repro/wasm/browser.mjs verifier.wasm bundle.bin [reps] [--workers=1,2,4,8]');
  process.exit(2);
}
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_CORE);
const here = dirname(fileURLToPath(import.meta.url));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://localhost').pathname;
  const file = path === '/verifier_wasm.wasm' ? wasmPath : path === '/bundle.bin' ? bundlePath : join(here, path === '/' ? 'index.html' : path.slice(1));
  try {
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': types[file.slice(file.lastIndexOf('.'))] || 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404); res.end();
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const browser = await chromium.launch({ headless: true });
const page = await browser.newPage();
page.on('console', (m) => console.log(`page: ${m.text()}`));
await page.goto(`http://127.0.0.1:${port}/index.html?auto=1&single=1&reps=${reps}&workers=${workers}`);
const results = await page.waitForFunction(() => window.verifyResults, null, { timeout: 0, polling: 1000 }).then((h) => h.jsonValue());
console.log(`browser=${browser.version()} ${JSON.stringify(results)}`);
await browser.close();
server.close();
if (results.error || (results.single && results.runs.some((r) => r.accept !== results.single.accept))) process.exit(1);
