#!/usr/bin/env node
// Headless screenshots with the installed Google Chrome, safe to run many at once (each run is its own browser).
//
//   node tools/shot.mjs --url https://example.org --out /abs/out.png
//   node tools/shot.mjs --serve web --path colosseum/index.html --out shots/a.png --w 390 --h 844 --dpr 2
//
// Options
//   --url <url>          Page to open. Or use --serve + --path for local files (ES modules need http).
//   --serve <dir>        Serve this folder on a free local port for the length of the run.
//   --path <rel>         Path under --serve to open (default index.html).
//   --out <png>          Where the final screenshot goes.
//   --w / --h / --dpr    Viewport (default 1280 x 800 at 1x).
//   --full               Capture the whole scrolling page.
//   --wait <ms>          Extra settle time after load (default 1200).
//   --selector <css>     Wait for this element before the settle time.
//   --timeout <ms>       Navigation timeout (default 45000).
//   --actions <json>     Steps run in order before the final screenshot, e.g.
//                        '[{"drag":[200,400,320,380]},{"wait":400},{"click":[195,420]},{"shot":"shots/b.png"}]'
//                        Step kinds: click [x,y] · move [x,y] (the mouse, without a click) · drag [x1,y1,x2,y2] · wheel [x,y,deltaY] · key "ArrowRight"
//                        · wait ms · eval "js" · shot "file.png" · clickSel "css" · text "css" (prints innerText)
//                        · until "js" (waits until the expression is true, 20 s at most) · tap [x,y] (a touch, on phone widths)
//   --quiet              Do not print the page's console output.
import { chromium } from 'playwright-core';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const opt = {};
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (!a.startsWith('--')) continue;
  const key = a.slice(2);
  const next = args[i + 1];
  if (next === undefined || next.startsWith('--')) opt[key] = true;
  else {
    opt[key] = next;
    i++;
  }
}
if (!opt.out || (!opt.url && !opt.serve)) {
  console.error('usage: node tools/shot.mjs (--url <url> | --serve <dir> [--path <rel>]) --out <png> [--w 1280 --h 800 --dpr 1 --full --wait 1200 --actions <json>]');
  process.exit(2);
}

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.webp': 'image/webp', '.svg': 'image/svg+xml', '.glb': 'model/gltf-binary', '.gltf': 'model/gltf+json', '.bin': 'application/octet-stream',
  '.hdr': 'application/octet-stream', '.exr': 'application/octet-stream', '.ktx2': 'image/ktx2', '.wasm': 'application/wasm',
  '.woff2': 'font/woff2', '.mp4': 'video/mp4', '.webm': 'video/webm', '.txt': 'text/plain; charset=utf-8', '.md': 'text/plain; charset=utf-8',
};

function serve(root) {
  const base = path.resolve(root);
  const server = http.createServer((req, res) => {
    let rel = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (rel.endsWith('/')) rel += 'index.html';
    const file = path.join(base, rel);
    if (!file.startsWith(base)) return res.writeHead(403).end();
    fs.readFile(file, (err, buf) => {
      if (err) return res.writeHead(404).end('not found');
      res.writeHead(200, { 'content-type': TYPES[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'cache-control': 'no-store' });
      res.end(buf);
    });
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

const num = (v, d) => (v === undefined || v === true ? d : Number(v));
const ensureDir = (f) => fs.mkdirSync(path.dirname(path.resolve(f)), { recursive: true });

let server = null;
let url = opt.url;
if (opt.serve) {
  server = await serve(opt.serve);
  url = `http://127.0.0.1:${server.address().port}/${(opt.path === undefined || opt.path === true ? 'index.html' : opt.path).replace(/^\//, '')}`;
}

// At most SHOT_SLOTS (default 4) browsers at once across every run on this machine: each one holds GPU memory.
const lockDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '.locks', 'chrome');
const slots = Number(process.env.SHOT_SLOTS ?? 4);
let slot = null;
const alive = (pid) => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};
async function takeSlot() {
  fs.mkdirSync(lockDir, { recursive: true });
  const giveUp = Date.now() + 10 * 60 * 1000;
  while (Date.now() < giveUp) {
    for (let i = 1; i <= slots; i++) {
      const dir = path.join(lockDir, `slot-${i}`);
      try {
        fs.mkdirSync(dir);
        fs.writeFileSync(path.join(dir, 'pid'), String(process.pid));
        return dir;
      } catch {
        // Taken. Free it if its owner is gone (a killed run leaves its folder behind).
        try {
          if (!alive(Number(fs.readFileSync(path.join(dir, 'pid'), 'utf8')))) fs.rmSync(dir, { recursive: true, force: true });
        } catch {
          try {
            if (Date.now() - fs.statSync(dir).mtimeMs > 120000) fs.rmSync(dir, { recursive: true, force: true });
          } catch {}
        }
      }
    }
    await new Promise((r) => setTimeout(r, 300 + (process.pid % 400)));
  }
  return null; // waited ten minutes: go ahead anyway rather than fail the caller
}
const freeSlot = () => slot && fs.rmSync(slot, { recursive: true, force: true });
process.on('exit', freeSlot);
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => process.exit(143));
slot = await takeSlot();

const launch = () =>
  chromium.launch({
    channel: 'chrome',
    headless: true,
    args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--hide-scrollbars'],
  });
// Open the page. When the machine is very busy a fresh browser can stall before the page even starts
// loading, so a stalled try is thrown away and repeated with a new browser (three tries in all).
async function open() {
  const timeout = num(opt.timeout, 45000);
  for (let attempt = 1; ; attempt++) {
    const browser = await launch();
    try {
      const context = await browser.newContext({
        viewport: { width: num(opt.w, 1280), height: num(opt.h, 800) },
        deviceScaleFactor: num(opt.dpr, 1),
        hasTouch: num(opt.w, 1280) < 768,
        isMobile: num(opt.w, 1280) < 768,
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
      });
      const page = await context.newPage();
      const log = [];
      if (!opt.quiet) {
        page.on('console', (m) => {
          if (m.type() === 'error' || m.type() === 'warning') log.push(`[page ${m.type()}] ${m.text().slice(0, 400)}`);
        });
        page.on('pageerror', (e) => log.push(`[page exception] ${String(e).slice(0, 600)}`));
        page.on('requestfailed', (r) => log.push(`[request failed] ${r.url().slice(0, 200)} ${r.failure()?.errorText ?? ''}`));
      }
      await page.goto(url, { waitUntil: 'load', timeout: attempt < 3 ? Math.min(timeout, 30000) : timeout });
      for (const line of log.splice(0)) console.log(line);
      log.push = (line) => console.log(line); // from here on, print as it happens
      return { browser, page };
    } catch (e) {
      await browser.close().catch(() => {});
      if (attempt >= 3) throw e;
      console.error(`the browser stalled opening the page (try ${attempt} of 3); trying again`);
    }
  }
}
let failed = false;
let browser = null;
try {
  const opened = await open();
  browser = opened.browser;
  const page = opened.page;
  if (opt.selector && opt.selector !== true) await page.waitForSelector(opt.selector, { timeout: 20000 });
  await page.waitForTimeout(num(opt.wait, 1200));

  const steps = opt.actions && opt.actions !== true ? JSON.parse(opt.actions) : [];
  for (const s of steps) {
    if (s.click) await page.mouse.click(s.click[0], s.click[1]);
    else if (s.move) await page.mouse.move(s.move[0], s.move[1], { steps: 4 });
    else if (s.clickSel) await page.click(s.clickSel);
    else if (s.drag) {
      const [x1, y1, x2, y2] = s.drag;
      await page.mouse.move(x1, y1);
      await page.mouse.down();
      for (let i = 1; i <= 12; i++) await page.mouse.move(x1 + ((x2 - x1) * i) / 12, y1 + ((y2 - y1) * i) / 12);
      await page.mouse.up();
    } else if (s.wheel) {
      await page.mouse.move(s.wheel[0], s.wheel[1]);
      await page.mouse.wheel(0, s.wheel[2]);
    } else if (s.key) await page.keyboard.press(s.key);
    else if (s.wait) await page.waitForTimeout(s.wait);
    else if (s.until) await page.waitForFunction(s.until, null, { timeout: 20000, polling: 100 });
    else if (s.tap) await page.touchscreen.tap(s.tap[0], s.tap[1]);
    else if (s.eval) console.log(`[eval] ${JSON.stringify(await page.evaluate(s.eval))}`);
    else if (s.text) console.log(`[text ${s.text}] ${(await page.locator(s.text).first().innerText()).slice(0, 2000)}`);
    else if (s.shot) {
      ensureDir(s.shot);
      await page.screenshot({ path: s.shot });
      console.log(`saved ${s.shot}`);
    }
  }
  ensureDir(opt.out);
  await page.screenshot({ path: opt.out, fullPage: Boolean(opt.full) });
  console.log(`saved ${opt.out} (${url})`);
} catch (e) {
  failed = true;
  console.error(`shot failed: ${String(e).slice(0, 800)}`);
} finally {
  await browser?.close().catch(() => {});
  server?.close();
}
process.exit(failed ? 1 : 0);
