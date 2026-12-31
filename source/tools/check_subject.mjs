#!/usr/bin/env node
// Check one subject page end to end, the same way every time.
//
//   node tools/check_subject.mjs <subject>            e.g. colosseum (the folder web/colosseum)
//   node tools/check_subject.mjs <subject> --no-browser   only the file checks
//   node tools/check_subject.mjs <subject> --no-pictures  every check, but no picture is written (body, female, male)
//
// It reads web/<subject>/manifest.json and model.glb, opens the page in headless Chrome at phone and
// desktop sizes, and writes
//   shots/<subject>/*.png        the standard screenshots (default, a part selected, lifted apart, lists, lenses,
//                                every system of a body, every part that opens a model of its own)
//   shots/<subject>/report.json  every check and number
// It prints FAIL lines (must fix), WARN lines (look at them) and the numbers, and exits 1 if anything failed.
import { chromium } from 'playwright-core';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const subject = process.argv[2];
const noBrowser = process.argv.includes('--no-browser');
const noPictures = process.argv.includes('--no-pictures');
if (!subject || subject.startsWith('--')) {
  console.error('usage: node tools/check_subject.mjs <subject> [--no-browser]');
  process.exit(2);
}
const dir = path.join(ROOT, 'web', subject);
const outDir = path.join(ROOT, 'shots', subject);
fs.mkdirSync(outDir, { recursive: true });

const fails = [];
const warns = [];
const info = {};
const fail = (m) => fails.push(m);
const warn = (m) => warns.push(m);

// Budgets. A phone on mobile data is the target; these keep a page quick to open and smooth to turn.
// A warning starts at the ceiling of the phone budget in research/playbooks/web-delivery.md (section 4.3);
// a failure is several times past it.
const LIMIT = {
  glbWarn: 3e6, glbFail: 12e6,
  trianglesWarn: 150e3, trianglesFail: 500e3,
  drawsWarn: 100, drawsFail: 300,
  textureWarn: 2048, textureFail: 4096,
};
// A body holds many systems and shows one at a time, so what counts is what one view draws. Its limits are what
// tools/pace.mjs measured at a steady 60 frames a second with the processor slowed four times, and some room.
const BODY = { glbWarn: 7e6, glbFail: 12e6, trianglesWarn: 1.1e6, trianglesFail: 1.6e6, drawsWarn: 650, drawsFail: 900 };
const STATUS = new Set(['survives', 'reconstruction', 'schematic', 'approximate', 'partial', 'false-colour']);
const TONE = new Set(['neutral', 'agx', 'aces', 'none']);
const ICONS = new Set(['ticket', 'route', 'layers', 'list']);

// ------------------------------------------------------------------ manifest
let manifest = null;
try {
  manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
} catch (e) {
  fail(`manifest.json cannot be read: ${e.message}`);
}
const partIds = new Set();
const systemIds = new Set((manifest?.systems ?? []).map((x) => x.id));
if (systemIds.size) Object.assign(LIMIT, BODY);
if (manifest) {
  for (const key of ['id', 'title', 'blurb', 'model', 'scale']) if (!manifest[key]) fail(`manifest: "${key}" is missing`);
  // A mock-up is a first look made before the real model: it may go without the date its facts were checked.
  if (!manifest.checked) (manifest.mockup ? warn : fail)(`manifest: "checked" is missing${manifest.mockup ? ' (a mock-up: its notes must say what has not been checked)' : ''}`);
  if (manifest.id && manifest.id !== subject) warn(`manifest: id "${manifest.id}" differs from the folder name "${subject}"`);
  if (!manifest.category) warn('manifest: no "category" (the front-page shelf)');
  if (manifest.checked && !/^\d{4}-\d{2}-\d{2}$/.test(manifest.checked)) fail(`manifest: "checked" must be a date like 2026-12-23`);
  if (manifest.toneMapping && !TONE.has(manifest.toneMapping)) fail(`manifest: toneMapping "${manifest.toneMapping}" is not one of ${[...TONE].join(', ')}`);
  const sources = new Map();
  for (const s of manifest.sources ?? []) {
    if (!s.id || !s.title) fail(`source ${JSON.stringify(s).slice(0, 80)}: needs an id and a title`);
    if (sources.has(s.id)) fail(`source ${s.id}: listed twice`);
    if (!s.licence) fail(`source ${s.id}: no licence given`);
    if (!s.url) warn(`source ${s.id}: no url`);
    else if (!/^https:\/\//.test(s.url)) fail(`source ${s.id}: url must start with https://`);
    sources.set(s.id, s);
  }
  if (!sources.size) fail('manifest: no sources');
  const used = new Set();
  const cite = (id, where) => {
    if (!id) return fail(`${where}: no source`);
    if (!sources.has(id)) return fail(`${where}: source "${id}" is not in the sources list`);
    used.add(id);
  };
  const groups = new Set((manifest.groups ?? []).map((g) => g.id));
  for (const g of manifest.groups ?? []) if (!g.id || !g.name) fail(`group ${JSON.stringify(g)}: needs an id and a name`);
  for (const x of manifest.systems ?? []) {
    if (!x.id || !x.name) fail(`system ${JSON.stringify(x).slice(0, 80)}: needs an id and a name`);
    for (const key of ['also', 'through']) for (const id of x[key] ?? []) if (!systemIds.has(id) && !(key === 'through' && (manifest.parts ?? []).some((p) => p.id === id))) fail(`system ${x.id}: "${key}" names "${id}", which is not a system${key === 'through' ? ' or a part' : ''}`);
    if (!(manifest.parts ?? []).some((p) => p.systems?.includes(x.id))) fail(`system ${x.id}: no part belongs to it`);
  }
  if (systemIds.size !== (manifest.systems ?? []).length) fail('manifest: two systems share an id');
  if (manifest.home && !systemIds.has(manifest.home)) fail(`manifest: home "${manifest.home}" is not a system`);
  if (!Array.isArray(manifest.parts) || !manifest.parts.length) fail('manifest: no parts');
  const silent = []; // parts without a summary, and so without a source
  for (const p of manifest.parts ?? []) {
    const at = `part ${p.id ?? '?'}`;
    if (!p.id || !p.name) fail(`${at}: needs an id and a name`);
    if (partIds.has(p.id)) fail(`${at}: listed twice`);
    partIds.add(p.id);
    if (groups.size && !groups.has(p.group)) fail(`${at}: group "${p.group}" is not in groups`);
    // In a body, a part without a status is as the source body has it.
    if (p.status ? !STATUS.has(p.status) : !systemIds.size) fail(`${at}: status "${p.status}" is not one of ${[...STATUS].join(', ')}`);
    if (systemIds.size && !p.systems?.length) fail(`${at}: belongs to no system`);
    for (const id of p.systems ?? []) if (!systemIds.has(id)) fail(`${at}: "${id}" is not a system`);
    if (p.open && !fs.existsSync(path.resolve(dir, p.open))) fail(`${at}: opens "${p.open}", which does not exist`);
    if (p.openAt && !(p.openAt.scale > 0 && p.openAt.offset?.length === 3 && p.openAt.offset.every(Number.isFinite))) fail(`${at}: openAt needs a scale and an offset [x, y, z]`);
    if (!p.summary) silent.push(p.id);
    else if (p.summary.length > 420) warn(`${at}: summary is ${p.summary.length} characters; a sheet reads best under 300`);
    if (p.summary && !p.facts?.length && !p.sources?.length) fail(`${at}: nothing cites a source (give facts with sources, or "sources" behind the summary)`);
    for (const f of p.facts ?? []) {
      if (!f.label || f.value === undefined || f.value === '') fail(`${at}: a fact needs a label and a value (${JSON.stringify(f).slice(0, 80)})`);
      cite(f.source, `${at}, fact "${f.label}"`);
    }
    for (const id of p.sources ?? []) cite(id, `${at}, sources`);
    if (p.explode && !(Array.isArray(p.explode) && p.explode.length === 3 && p.explode.every(Number.isFinite))) fail(`${at}: explode must be [x, y, z]`);
  }
  if (silent.length) (manifest.mockup ? warn : fail)(`${silent.length} of ${partIds.size} parts have no summary: ${silent.slice(0, 12).join(', ')}${silent.length > 12 ? ' ...' : ''}`);
  for (const p of manifest.points ?? []) {
    const at = `point ${p.id ?? '?'}`;
    if (!p.id || !p.name) fail(`${at}: needs an id and a name`);
    if (partIds.has(p.id)) fail(`${at}: a part has the same id`);
    if (!(p.at?.length === 3 && p.at.every(Number.isFinite))) fail(`${at}: "at" must be [x, y, z]`);
    if (p.on && !partIds.has(p.on)) fail(`${at}: lies on "${p.on}", which is not in parts`);
    if (!p.facts?.length && !p.sources?.length) fail(`${at}: nothing cites a source`);
    for (const f of p.facts ?? []) cite(f.source, `${at}, fact "${f.label}"`);
    for (const id of p.sources ?? []) cite(id, `${at}, sources`);
  }
  for (const c of manifest.cards ?? []) {
    for (const f of c.facts ?? []) cite(f.source, `card ${c.id}, fact "${f.label}"`);
    for (const id of c.sources ?? []) cite(id, `card ${c.id}`);
  }
  if (subject === 'body') for (const t of JSON.parse(fs.readFileSync(path.join(ROOT, 'web/study.json'), 'utf8')).terms ?? []) cite(t.source, `term "${t.word}"`);
  for (const lens of manifest.lenses ?? []) {
    const at = `lens ${lens.id ?? '?'}`;
    if (!lens.id || !lens.name) fail(`${at}: needs an id and a name`);
    if (!lens.checked || !/^\d{4}-\d{2}-\d{2}$/.test(lens.checked)) fail(`${at}: needs a "checked" date`);
    if (lens.icon && !ICONS.has(lens.icon)) fail(`${at}: icon "${lens.icon}" is not one of ${[...ICONS].join(', ')}`);
    if (!lens.options?.length) fail(`${at}: no options`);
    for (const o of lens.options ?? []) {
      const oat = `${at}, option ${o.id ?? '?'}`;
      if (!o.id || !o.name) fail(`${oat}: needs an id and a name`);
      cite(o.source, oat);
      for (const id of o.parts ?? []) if (!partIds.has(id)) fail(`${oat}: part "${id}" is not in parts`);
      for (const f of o.facts ?? []) cite(f.source, `${oat}, fact "${f.label}"`);
      if (o.url && !/^https:\/\//.test(o.url)) fail(`${oat}: url must start with https://`);
    }
  }
  for (const text of [...(manifest.notes ?? []), ...(manifest.parts ?? []).map((p) => p.note ?? '')]) for (const id of text.match(/\b[A-Z]\d+\b/g) ?? []) if (sources.has(id)) used.add(id); // named in a note, as in "(source S3)"
  for (const text of manifest.notes ?? []) for (const [, letter, a, b] of text.matchAll(/\b([A-Z])(\d+) to \1(\d+)\b/g)) for (let i = +a; i <= +b; i++) used.add(letter + i); // "sources T1 to T92"
  for (const g of manifest.groups ?? []) for (const id of [...(g.view?.on ?? []), ...(g.view?.names ?? [])]) if (!partIds.has(id)) fail(`group ${g.id}: its view names "${id}", which is not in parts`);
  for (const system of manifest.systems ?? []) for (const door of system.doors ?? []) {
    if (!door.id || !door.name) fail(`system ${system.id}: a door needs an id and a name`);
    if (!door.open || !fs.existsSync(path.resolve(dir, door.open))) fail(`system ${system.id}: its door opens "${door.open}", which does not exist`);
  }
  if (manifest.threads && !fs.existsSync(path.resolve(dir, manifest.threads.file))) fail(`manifest: threads file "${manifest.threads.file}" does not exist`);
  for (const id of sources.keys()) if (!used.has(id)) warn(`source ${id}: nothing cites it (fine for lighting and textures; otherwise remove it)`);
  if (manifest.environment && !fs.existsSync(path.resolve(dir, manifest.environment))) fail(`manifest: environment file "${manifest.environment}" does not exist`);
  info.parts = partIds.size;
  info.facts = (manifest.parts ?? []).reduce((n, p) => n + (p.facts?.length ?? 0), 0);
  info.sources = sources.size;
}
for (const f of ['index.html', 'poster.jpg']) if (!fs.existsSync(path.join(dir, f))) (f === 'index.html' ? fail : warn)(`${f} is missing`);

// ------------------------------------------------------------------ model file
function imageSize(buf, mime) {
  try {
    if (mime === 'image/png') return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
    if (mime === 'image/jpeg') {
      let i = 2;
      while (i < buf.length) {
        if (buf[i] !== 0xff) return null;
        const marker = buf[i + 1];
        const len = buf.readUInt16BE(i + 2);
        if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5)];
        i += 2 + len;
      }
    }
    if (mime === 'image/webp') {
      const kind = buf.toString('ascii', 12, 16);
      if (kind === 'VP8X') return [1 + buf.readUIntLE(24, 3), 1 + buf.readUIntLE(27, 3)];
      if (kind === 'VP8 ') return [buf.readUInt16LE(26) & 0x3fff, buf.readUInt16LE(28) & 0x3fff];
      if (kind === 'VP8L') {
        const b = buf.readUInt32LE(21);
        return [(b & 0x3fff) + 1, ((b >> 14) & 0x3fff) + 1];
      }
    }
    if (mime === 'image/ktx2') return [buf.readUInt32LE(20), buf.readUInt32LE(24)];
  } catch {}
  return null;
}
const modelPath = manifest?.model ? path.resolve(dir, manifest.model) : path.join(dir, 'model.glb');
if (!fs.existsSync(modelPath)) fail(`${path.basename(modelPath)} is missing`);
else {
  const glb = fs.readFileSync(modelPath);
  info.glbBytes = glb.length;
  if (glb.length > LIMIT.glbFail) fail(`model is ${(glb.length / 1e6).toFixed(1)} MB; the limit is ${LIMIT.glbFail / 1e6} MB`);
  else if (glb.length > LIMIT.glbWarn) warn(`model is ${(glb.length / 1e6).toFixed(1)} MB; aim under ${LIMIT.glbWarn / 1e6} MB`);
  if (glb.toString('ascii', 0, 4) !== 'glTF') fail('model is not a binary glTF (.glb) file');
  else {
    const jsonLength = glb.readUInt32LE(12);
    const gltf = JSON.parse(glb.toString('utf8', 20, 20 + jsonLength));
    const binStart = 20 + jsonLength + 8;
    const meshTriangles = (gltf.meshes ?? []).map((m) =>
      m.primitives.reduce((n, pr) => {
        if ((pr.mode ?? 4) !== 4) return n;
        const acc = gltf.accessors[pr.indices ?? pr.attributes.POSITION];
        return n + acc.count / 3;
      }, 0),
    );
    let triangles = 0;
    let draws = 0;
    const inModel = new Set();
    const untagged = [];
    const walk = (index, inherited) => {
      const node = gltf.nodes[index];
      const part = node.extras?.part ?? inherited;
      if (node.extras?.part) inModel.add(node.extras.part);
      if (node.mesh !== undefined) {
        triangles += meshTriangles[node.mesh];
        draws += gltf.meshes[node.mesh].primitives.length;
        if (!part) untagged.push(node.name ?? `node ${index}`);
      }
      for (const child of node.children ?? []) walk(child, part);
    };
    for (const scene of gltf.scenes ?? []) for (const n of scene.nodes ?? []) walk(n, undefined);
    info.triangles = Math.round(triangles);
    info.drawCalls = draws;
    info.materials = gltf.materials?.length ?? 0;
    info.meshes = gltf.meshes?.length ?? 0;
    info.extensionsUsed = gltf.extensionsUsed ?? [];
    if (triangles > LIMIT.trianglesFail) fail(`model has ${Math.round(triangles).toLocaleString()} triangles; the limit is ${LIMIT.trianglesFail.toLocaleString()}`);
    else if (triangles > LIMIT.trianglesWarn) warn(`model has ${Math.round(triangles).toLocaleString()} triangles; aim under ${LIMIT.trianglesWarn.toLocaleString()}`);
    // A body never draws all it holds at once: each of its views is counted in the browser, below.
    if (draws > LIMIT.drawsFail && !systemIds.size) fail(`model needs ${draws} draw calls; the limit is ${LIMIT.drawsFail} (join objects that share a material and a part)`);
    else if (draws > LIMIT.drawsWarn) warn(`model needs ${draws} draw calls; aim under ${LIMIT.drawsWarn} (join objects that share a material and a part)`);
    // Parts named by "nodes" in the manifest are matched in the browser check; here only the "part" properties.
    const byNodes = new Set((manifest?.parts ?? []).filter((p) => p.nodes).map((p) => p.id));
    for (const id of inModel) if (manifest && !partIds.has(id)) fail(`model: objects carry part "${id}", which the manifest does not describe`);
    for (const id of partIds) if (!inModel.has(id) && !byNodes.has(id) && !(gltf.nodes ?? []).some((n) => n.name === id)) fail(`manifest: part "${id}" has no object in the model`);
    if (untagged.length) info.untappable = untagged.slice(0, 40);
    const images = [];
    for (const [i, im] of (gltf.images ?? []).entries()) {
      let size = null;
      let bytes = null;
      if (im.bufferView !== undefined) {
        const view = gltf.bufferViews[im.bufferView];
        const data = glb.subarray(binStart + (view.byteOffset ?? 0), binStart + (view.byteOffset ?? 0) + view.byteLength);
        bytes = view.byteLength;
        size = imageSize(data, im.mimeType);
      } else if (im.uri && !im.uri.startsWith('data:')) fail(`model: image ${i} is an outside file (${im.uri}); export with the images packed in the .glb`);
      images.push({ name: im.name ?? `image ${i}`, type: im.mimeType, size, bytes });
      const big = size ? Math.max(...size) : 0;
      if (big > LIMIT.textureFail) fail(`model: texture "${im.name ?? i}" is ${size.join(' x ')}; the limit is ${LIMIT.textureFail}`);
      else if (big > LIMIT.textureWarn) warn(`model: texture "${im.name ?? i}" is ${size.join(' x ')}; aim for ${LIMIT.textureWarn} or less`);
    }
    info.textures = images;
    info.textureBytes = images.reduce((n, im) => n + (im.bytes ?? 0), 0);
    for (const m of gltf.materials ?? []) {
      const pbr = m.pbrMetallicRoughness ?? {};
      if (!pbr.baseColorTexture && !pbr.baseColorFactor && !m.extensions) warn(`model: material "${m.name}" has no colour or texture (default white)`);
    }
  }
}

// ------------------------------------------------------------------ the page, in a browser
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.svg': 'image/svg+xml',
  '.glb': 'model/gltf-binary', '.hdr': 'application/octet-stream', '.exr': 'application/octet-stream', '.ktx2': 'image/ktx2', '.wasm': 'application/wasm', '.woff2': 'font/woff2',
};
function serve(root) {
  const server = http.createServer((req, res) => {
    let rel = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (rel.endsWith('/')) rel += 'index.html';
    const file = path.join(root, rel);
    if (!file.startsWith(root)) return res.writeHead(403).end();
    fs.readFile(file, (err, buf) => {
      if (err) return res.writeHead(404).end('not found');
      res.writeHead(200, { 'content-type': TYPES[path.extname(file).toLowerCase()] ?? 'application/octet-stream', 'cache-control': 'no-store' });
      res.end(buf);
    });
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

// The same queue tools/shot.mjs uses: at most SHOT_SLOTS browsers at once on this machine.
const lockDir = path.join(ROOT, '.locks', 'chrome');
let slot = null;
async function takeSlot() {
  fs.mkdirSync(lockDir, { recursive: true });
  const slots = Number(process.env.SHOT_SLOTS ?? 4);
  const giveUp = Date.now() + 10 * 60 * 1000;
  const alive = (pid) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };
  while (Date.now() < giveUp) {
    for (let i = 1; i <= slots; i++) {
      const d = path.join(lockDir, `slot-${i}`);
      try {
        fs.mkdirSync(d);
        fs.writeFileSync(path.join(d, 'pid'), String(process.pid));
        return d;
      } catch {
        try {
          if (!alive(Number(fs.readFileSync(path.join(d, 'pid'), 'utf8')))) fs.rmSync(d, { recursive: true, force: true });
        } catch {
          try {
            if (Date.now() - fs.statSync(d).mtimeMs > 120000) fs.rmSync(d, { recursive: true, force: true });
          } catch {}
        }
      }
    }
    await new Promise((r) => setTimeout(r, 300 + (process.pid % 400)));
  }
  return null;
}
process.on('exit', () => slot && fs.rmSync(slot, { recursive: true, force: true }));
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => process.exit(143));

async function browse() {
  slot = await takeSlot();
  const server = await serve(path.join(ROOT, 'web'));
  const url = `http://127.0.0.1:${server.address().port}/${subject}/index.html?still`;
  const go = async (page) => {
    // A very busy machine can stall a navigation before it starts; try again rather than fail the subject.
    for (let attempt = 1; ; attempt++) {
      try {
        await page.goto(url, { waitUntil: 'load', timeout: 30000 });
        break;
      } catch (e) {
        if (attempt >= 3) throw e;
      }
    }
    await page.waitForSelector('.ex[data-ready]', { timeout: 60000 });
  };
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--hide-scrollbars'] });
  const settled = 'window.__explorer && window.__explorer.state().settled';
  try {
    const lookAt = async (size) => {
      const phone = size.name === 'phone';
      const context = await browser.newContext({ viewport: { width: size.width, height: size.height }, deviceScaleFactor: size.dpr, hasTouch: phone, isMobile: phone });
      const page = await context.newPage();
      const problems = [];
      page.on('console', (m) => {
        if (m.type() === 'error') problems.push(`console error: ${m.text().slice(0, 300)}`);
        else if (m.type() === 'warning') warns.push(`${size.name}: console warning: ${m.text().slice(0, 300)}`);
      });
      page.on('pageerror', (e) => problems.push(`exception: ${String(e).slice(0, 300)}`));
      page.on('requestfailed', (r) => problems.push(`request failed: ${r.url().slice(0, 160)}`));
      page.on('response', (r) => r.status() >= 400 && problems.push(`${r.status()} for ${r.url().slice(0, 160)}`));
      const shot = async (name) => {
        await page.waitForFunction(settled, null, { timeout: 30000, polling: 100 });
        await page.waitForTimeout(250);
        if (noPictures) return;
        const file = path.join(outDir, `${size.name}-${name}.png`);
        // A busy GPU can stall one capture; try once more before calling it a failure.
        await page.screenshot({ path: file, timeout: 45000 }).catch(() => page.screenshot({ path: file, timeout: 90000 }));
      };
      const started = Date.now();
      try {
        await go(page);
        info[`${size.name}ReadyMs`] = Date.now() - started;
        await shot('1-default');
        // A model whose light went missing (a failed bake) is drawn black, and nothing else here would notice.
        const blackShare = () =>
          page.evaluate(() => {
            const { renderer, scene, camera } = window.__explorer.three;
            renderer.render(scene, camera);
            const c = Object.assign(document.createElement('canvas'), { width: 240, height: 240 });
            const x = c.getContext('2d');
            x.fillStyle = 'rgb(255 0 255)';
            x.fillRect(0, 0, 240, 240);
            x.drawImage(renderer.domElement, 0, 0, 240, 240);
            const d = x.getImageData(0, 0, 240, 240).data;
            let [drawn, black] = [0, 0];
            for (let i = 0; i < d.length; i += 4) {
              if ([0, 1, 2].every((k) => Math.abs(d[i + k] - d[k]) < 3)) continue; // the stage, as in the corner
              drawn++;
              if (Math.max(d[i], d[i + 1], d[i + 2]) < 9) black++;
            }
            return drawn ? black / drawn : 0;
          });
        const notBlack = (share, where) => {
          (info.black ??= {})[where] = Number(share.toFixed(3));
          if (share > 0.4) fail(`${where}: ${Math.round(share * 100)} percent of what is drawn is black`);
        };
        notBlack(await blackShare(), `${size.name} opening view`);
        const state = await page.evaluate(() => window.__explorer.state());
        if (phone) info.page = { meshes: state.meshes, triangles: state.triangles, drawCalls: state.drawCalls, textures: state.textures };
        for (const id of state.partsMissingFromModel) fail(`page: part "${id}" is in the manifest but nothing in the model matches it`);
        for (const id of state.partsMissingFromManifest) fail(`page: the model has part "${id}" but the manifest does not describe it`);

        // Every part: selectable, and its middle lands on screen once the camera has gone to it.
        const ids = manifest?.parts?.map((p) => p.id) ?? [];
        const offscreen = [];
        const hidden = [];
        const restless = [];
        const quick = await browser.newContext({ viewport: { width: size.width, height: size.height }, hasTouch: phone, isMobile: phone, reducedMotion: 'reduce' }); // no camera moves to wait for
        const quickPage = await quick.newPage();
        quickPage.on('pageerror', (e) => problems.push(`exception while selecting parts: ${String(e).slice(0, 300)}`));
        await go(quickPage);
        for (let from = 0; from < ids.length; from += 100) {
          const seen = await quickPage.evaluate(async (some) => {
            const x = window.__explorer;
            const out = [];
            for (const id of some) {
              x.select(id);
              const until = performance.now() + 5000;
              while (!x.state().settled && performance.now() < until) await new Promise(requestAnimationFrame);
              const xy = x.screenOf(id);
              out.push({ id, xy, hit: xy ? x.partAt(xy[0], xy[1]) : null, s: x.state().selected, settled: x.state().settled });
            }
            return out;
          }, ids.slice(from, from + 100));
          for (const at of seen) {
            if (at.s !== at.id) fail(`page (${size.name}): part "${at.id}" could not be selected`);
            if (!at.settled) restless.push(at.id);
            if (!at.xy || at.xy[0] < 0 || at.xy[0] > size.width || at.xy[1] < 0 || at.xy[1] > size.height) offscreen.push(at.id);
            else if (at.hit !== at.id) hidden.push(at.id);
          }
        }
        await quick.close();
        if (restless.length) fail(`page (${size.name}): the view does not come to rest on: ${restless.join(', ')}`);
        if (offscreen.length) fail(`page (${size.name}): after selecting, these parts are off screen: ${offscreen.join(', ')}`);
        if (phone && hidden.length) info.partsCoveredAtTheirMiddle = hidden; // not wrong (rings, inner parts), but worth a look
        if (ids.length) {
          await page.evaluate((x) => window.__explorer.select(x), ids[0]);
          await shot('2-selected');
          await page.evaluate(() => window.__explorer.back());
        }
        // A real tap on the middle of the picture must select something or nothing, never throw.
        await page.waitForFunction(settled, null, { timeout: 30000, polling: 100 });
        if (phone) await page.touchscreen.tap(size.width / 2, size.height / 2);
        else await page.mouse.click(size.width / 2, size.height / 2);
        await page.waitForTimeout(300);
        await page.waitForFunction(settled, null, { timeout: 30000, polling: 100 });
        info[`${size.name}TapInTheMiddleSelects`] = await page.evaluate(() => window.__explorer.state().selected);
        await page.evaluate(() => window.__explorer.resetView());
        await page.waitForTimeout(700);

        await page.evaluate(() => window.__explorer.setExplode(1));
        await shot('3-lifted');
        await page.evaluate(() => window.__explorer.setExplode(0));
        await page.evaluate(() => window.__explorer.showParts());
        await shot('4-parts');
        await page.evaluate(() => window.__explorer.showAbout());
        await shot('5-about');
        let n = 6;
        for (const lens of manifest?.lenses ?? []) {
          await page.evaluate(([a, b]) => window.__explorer.lens(a, b), [lens.id, lens.options?.[0]?.id]);
          await shot(`${n++}-lens-${lens.id}`);
        }
        await page.evaluate(() => window.__explorer.back());

        // Every system of a body, and every part with a model of its own: in, and back out.
        const draws = {};
        for (const x of manifest?.systems ?? []) {
          if (x.id !== manifest.home) await page.evaluate((id) => window.__explorer.system(id), x.id);
          await shot(`system-${x.id}`);
          draws[x.id] = await page.evaluate(() => window.__explorer.state().drawCalls);
          notBlack(await blackShare(), `${size.name} system ${x.id}`);
          if (x.id !== manifest.home) await page.evaluate(() => window.__explorer.resetView());
          await page.waitForTimeout(700);
        }
        if (phone && systemIds.size) {
          info.drawCallsBySystem = draws;
          for (const [id, count] of Object.entries(draws)) if (count > LIMIT.drawsWarn) (count > LIMIT.drawsFail ? fail : warn)(`system ${id} needs ${count} draw calls; ${count > LIMIT.drawsFail ? `the limit is ${LIMIT.drawsFail}` : `aim under ${LIMIT.drawsWarn}`}`);
        }
        for (const p of (manifest?.parts ?? []).filter((x) => x.open)) {
          await page.evaluate((id) => (window.__explorer.select(id), window.__explorer.enter(id)), p.id);
          await shot(`in-${p.id}`);
          const inner = await page.evaluate(() => ({ ...window.__explorer.state(), title: document.title }));
          if (inner.parts === state.parts) fail(`page (${size.name}): "${p.id}" did not open its own model`);
          for (const id of [...inner.partsMissingFromModel, ...inner.partsMissingFromManifest]) fail(`page (${size.name}): inside "${p.id}", part "${id}" is in the model or the manifest but not in both`);
          await page.locator('.ex-leave').click();
          await page.waitForFunction(() => document.querySelectorAll('canvas').length === 1, null, { timeout: 15000 });
          await shot(`out-of-${p.id}`);
          const back = await page.evaluate(() => window.__explorer.state());
          if (back.parts !== state.parts) fail(`page (${size.name}): coming back out of "${p.id}" did not return to the whole`);
        }

        // Text must not spill out of the sheet or the pills.
        const spill = await page.evaluate(() =>
          [...document.querySelectorAll('.ex-bar-apart, .ex-row, .ex-sheet h2')].filter((n) => n.scrollWidth > n.clientWidth + 1 && getComputedStyle(n).overflowX === 'visible').map((n) => n.textContent.trim().slice(0, 40)),
        );
        if (spill.length) warn(`page (${size.name}): text wider than its box: ${[...new Set(spill)].join(' | ')}`);
      } catch (e) {
        fail(`page (${size.name}): ${String(e).slice(0, 300)}`);
      }
      for (const p of new Set(problems)) fail(`page (${size.name}): ${p}`);
      await context.close();
    };
    await Promise.all([lookAt({ name: 'phone', width: 390, height: 844, dpr: 2 }), lookAt({ name: 'desktop', width: 1280, height: 800, dpr: 1 })]);
  } finally {
    await browser.close();
    server.close();
  }
}
if (!noBrowser && manifest && fs.existsSync(path.join(dir, 'index.html')) && fs.existsSync(modelPath)) await browse();

// ------------------------------------------------------------------ report
const report = { subject, ok: fails.length === 0, fails, warns: [...new Set(warns)], info };
fs.writeFileSync(path.join(outDir, 'report.json'), JSON.stringify(report, null, 2));
for (const f of fails) console.log(`FAIL  ${f}`);
for (const w of report.warns) console.log(`WARN  ${w}`);
const mb = (n) => (n === undefined ? '?' : `${(n / 1e6).toFixed(2)} MB`);
console.log(
  `INFO  parts ${info.parts ?? '?'} · facts ${info.facts ?? '?'} · sources ${info.sources ?? '?'} · model ${mb(info.glbBytes)} (textures ${mb(info.textureBytes)}) · ` +
    `${(info.triangles ?? 0).toLocaleString()} triangles · ${info.drawCalls ?? '?'} draw calls · ${info.materials ?? '?'} materials · ` +
    `ready in ${info.phoneReadyMs ?? '?'} ms (phone), ${info.desktopReadyMs ?? '?'} ms (desktop)`,
);
console.log(`${report.ok ? 'PASS' : 'FAIL'}  ${subject}: ${fails.length} failed, ${report.warns.length} warnings. Screenshots and report.json in shots/${subject}/`);
process.exit(report.ok ? 0 : 1);
