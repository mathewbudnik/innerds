#!/usr/bin/env node
// A short looping clip of a subject's page: the model turns, lifts apart, turns on, and closes again.
//   node tools/clip.mjs <subject> [--out shots/<subject>/clip.gif] [--w 420] [--h 620] [--frames 96] [--fps 20] [--swing 30] [--bare]
// --swing <deg>: sway that far to either side of the opening view instead of turning all the way round
// (for a model whose lift is meant to be read from the front).
// Frames are captured one by one from the real viewer (headless Chrome), then joined by the system's ffmpeg.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const subject = argv[0];
const opt = {};
for (let i = 1; i < argv.length; i++) if (argv[i].startsWith('--')) opt[argv[i].slice(2)] = argv[i + 1]?.startsWith('--') || argv[i + 1] === undefined ? true : argv[++i];
if (!subject) {
  console.error('usage: node tools/clip.mjs <subject> [--out file.gif] [--w 420] [--h 620] [--frames 96] [--fps 20] [--swing 30] [--bare]');
  process.exit(2);
}
const W = Number(opt.w ?? 420);
const H = Number(opt.h ?? 620);
const FRAMES = Number(opt.frames ?? 96);
const SWING = opt.swing ? (Number(opt.swing) * Math.PI) / 180 : 0;
const FPS = Number(opt.fps ?? 20);
const out = path.resolve(opt.out ?? path.join(ROOT, 'shots', subject, 'clip.gif'));

const web = path.join(ROOT, 'web');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.glb': 'model/gltf-binary', '.woff2': 'font/woff2', '.jpg': 'image/jpeg', '.png': 'image/png' };
const server = http.createServer((req, res) => {
  let rel = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (rel.endsWith('/')) rel += 'index.html';
  const file = path.join(web, rel);
  if (!file.startsWith(web) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));

const frames = fs.mkdtempSync(path.join(os.tmpdir(), 'clip-'));
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--hide-scrollbars'] });
try {
  // Reduced motion makes every change land at once, so each frame shows exactly the state set for it.
  const context = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2, reducedMotion: 'reduce', hasTouch: true, isMobile: true });
  const page = await context.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/${subject}/index.html?still${opt.bare ? '&bare' : ''}`, { waitUntil: 'load', timeout: 60000 });
  await page.waitForSelector('.ex[data-ready]', { timeout: 60000 });
  await page.waitForFunction('window.__explorer.state().settled', null, { timeout: 30000 });
  await page.waitForTimeout(500); // the "Loading" line fades out
  // Where the view has turned to by the time t (0 to 1) of the loop.
  const turned = (t) => (SWING ? SWING * Math.sin(Math.PI * 2 * t) : Math.PI * 2 * t);
  for (let i = 0; i < FRAMES; i++) {
    const t = i / FRAMES;
    // Closed, opening at an even pace (each stage of the lift has its own gentle start and stop), open, closing.
    const lift = t < 0.2 ? 0 : t < 0.5 ? (t - 0.2) / 0.3 : t < 0.78 ? 1 : 1 - (t - 0.78) / 0.22;
    await page.evaluate(
      async ([lift, step]) => {
        const x = window.__explorer;
        const { camera, controls, invalidate } = x.three;
        const range = document.querySelector('.ex-slide input');
        if (range) range.value = String(Math.round(lift * Number(range.max))); // the knob goes where a finger would have put it
        x.setExplode(lift, lift > 0);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const off = camera.position.clone().sub(controls.target);
        off.applyAxisAngle(new off.constructor(0, 1, 0), step);
        camera.position.copy(controls.target).add(off);
        controls.update();
        invalidate();
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      },
      [lift, turned((i + 1) / FRAMES) - turned(t)],
    );
    await page.screenshot({ path: path.join(frames, `f${String(i).padStart(4, '0')}.png`) });
  }
} finally {
  await browser.close().catch(() => {});
  server.close();
}
fs.mkdirSync(path.dirname(out), { recursive: true });
const filter = `fps=${FPS},scale=${W}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle`;
execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', path.join(frames, 'f%04d.png'), '-vf', filter, '-loop', '0', out]);
fs.rmSync(frames, { recursive: true, force: true });
console.log(`saved ${path.relative(ROOT, out)} (${(fs.statSync(out).size / 1e6).toFixed(1)} MB, ${FRAMES} frames at ${FPS} fps)`);
