#!/usr/bin/env node
// Find out for every part of every quiz set (web/study.json) from which side it lies free on a phone of 390 by 844, and whether a tap
// can reach it there. Writes web/quiz.json, which web/kit/quiz.js reads: { set: { part: [azimuth, elevation, stop, frame] } }. The stop
// is how many stages of the pulling apart lay the part free, 0 where it does so in the whole. The frame is how much of the set is in
// sight while one looks for it: "set" all of it, "side" one side of the body, "region" one region of that
// side. On the body a part is only shown from a side on which it lies near the skin and not behind bones, though the quiz draws those as
// glass: the muscles of the back from behind, the breastbone from in front. Without a frame no tap reaches the part, or it or its place to tap is less than 24 px across: then the quiz only asks for its name.
// What it finds is then asked and tapped on every size of SIZES too, and must do on all of them.
//   node tools/check_quiz.mjs [page or set ...]      as in web/study.json, else all; the server of tools/serve.mjs must run
//     --body <folder>   the folder of the body's page under web (default body)
//     --check           write nothing: only tap every part that the file says can be found
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const file = path.join(root, 'web/quiz.json');
const args = process.argv.slice(2);
const option = (name, or) => (args.includes(name) ? args.splice(args.indexOf(name), 2)[1] : or);
const body = option('--body', 'body');
const only = args.includes('--check');
const study = JSON.parse(fs.readFileSync(path.join(root, 'web/study.json'), 'utf8'));
const asked = args.filter((a) => !a.startsWith('--'));
const points = new Set(JSON.parse(fs.readFileSync(path.join(root, 'web', body, 'manifest.json'), 'utf8')).points.map((p) => p.id.replace(/(^|-)(left|right)-/, '$1')));
const named_only = (s) => s.page === 'body' && s.ids.every((id) => points.has(id)); // joints, landmarks: a point is only asked by name, from its own side
const todo = study.sets.filter((s) => !named_only(s) && (!asked.length || asked.includes(s.page) || asked.includes(s.id)));
const pages = [...new Set(todo.map((s) => s.page))];

const LEAST = 24; // px across that a part, and the place where a tap reaches it, must be
const SIZES = [[390, 844, LEAST - 2], [390, 664, 16], [360, 640, 16], [1440, 900, LEAST - 2]]; // width, height, and the least px there: on a small phone one can zoom in
const TWICE = 420; // ms: so long the quiz takes no answer
const EASY = 40; // px: from here on the best of the sides is good enough
const SIDES = [[0, 0], [180, 0], [90, 0], [-90, 0]]; // as in the pad of view.js
const OFF = 20; // how much worse than the best side another may be: mm of flesh and percent behind bone, taken together
const TIPS = [[0, 60], [0, -60], [180, -60]]; // hands and feet are looked at from above and below too

/** In the page. For each part of a set, how deep it lies on each side: mm to the skin and percent behind bone, taken together, and a little more for the back and most for any other side, so that of two that are as good the front comes first. */
async function depths([set, sides]) {
  const THREE = await import('three');
  const parts = [...window.__explorer.atlas.parts.values()];
  const skin = parts.find((p) => p.ghost).meshes;
  const bones = parts.filter((p) => p.own.includes('skeletal'));
  const ray = new THREE.Raycaster();
  return window.__sets.find((list) => list[0].set.id === set)[0].set.items.map(({ pair }) => sides.map(([azimuth, elevation]) => {
    const part = (azimuth < 0 && azimuth > -180 && pair[1]) || pair[0]; // as faced() in quiz.js
    const wall = bones.filter((b) => !part.kin.includes(b)).flatMap((b) => b.meshes);
    const way = new THREE.Vector3().setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - elevation), THREE.MathUtils.degToRad(azimuth));
    const spots = []; // [mm to the skin, area], from triangles spread over the part, for a thin tendon has as many points as a thick belly
    let [all, behind] = [0, 0];
    const tri = new THREE.Triangle();
    for (const mesh of part.meshes) {
      const { index, attributes } = mesh.geometry;
      const n = index.count / 3;
      for (let i = 0; i < n; i += Math.ceil((n * part.meshes.length) / 200)) {
        tri.setFromAttributeAndIndices(attributes.position, ...[0, 1, 2].map((k) => index.getX(3 * i + k)));
        const area = tri.getArea();
        ray.set(tri.getMidpoint(new THREE.Vector3()).applyMatrix4(mesh.matrixWorld), way);
        spots.push([1000 * (ray.intersectObjects(skin, false).at(-1)?.distance ?? 0), area]);
        all += area;
        if (ray.intersectObjects(wall, false).length) behind += area;
      }
    }
    let sum = 0;
    const [near] = spots.sort((a, b) => a[0] - b[0]).find(([, area]) => (sum += area) >= all / 4); // the near quarter, for a part has a thickness of its own
    return near + (100 * behind) / all + (elevation || Math.abs(azimuth) % 180 ? 25 : azimuth ? 10 : 0);
  }));
}

/** In the page. Where a tap reaches each part of the question on show: a picture with one color for each part, read back. */
async function measure() {
  const THREE = await import('three');
  const { atlas } = window.__explorer;
  const { renderer, scene, camera } = atlas.three;
  const [W, H] = [innerWidth, innerHeight];
  const items = window.__question.set.items;
  const members = items.flatMap((item, i) => item.pair.map((p) => ({ i, p })));
  const mine = new Set(members.flatMap(({ p }) => p.kin));
  for (const id of atlas.state.only.ids) if (!mine.has(atlas.parts.get(id))) members.push({ i: -1, p: { id, kin: [atlas.parts.get(id)] } }); // the rest of an organ: it takes taps, but is no answer
  const LAYER = 7;
  const target = new THREE.WebGLRenderTarget(W, H);
  const pixels = new Uint8Array(W * H * 4);
  const label = new Int16Array(W * H).fill(-1);
  const mask = camera.layers.mask;
  const { background, environment } = scene;
  const color = renderer.getClearColor(new THREE.Color());
  const alpha = renderer.getClearAlpha();
  const draw = (clear) => {
    const undo = [];
    members.forEach(({ p }, n) => {
      for (const q of p.kin) for (const mesh of q.meshes) {
        if (!mesh.visible || Boolean(mesh.userData.clear && q.lift <= 0.5) !== clear) continue;
        const { material } = mesh;
        undo.push(() => ((mesh.material = material), mesh.layers.disable(LAYER)));
        mesh.material = new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB((n + 1) / 255, 0, 0, THREE.LinearSRGBColorSpace), side: [material].flat()[0].side, toneMapped: false });
        mesh.layers.enable(LAYER);
      }
    });
    camera.layers.set(LAYER);
    scene.background = scene.environment = null;
    renderer.setRenderTarget(target);
    renderer.setClearColor(0, 1);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
    renderer.setRenderTarget(null);
    renderer.setClearColor(color, alpha);
    Object.assign(scene, { background, environment });
    camera.layers.mask = mask;
    for (const back of undo) back();
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const n = pixels[4 * ((H - 1 - y) * W + x)] - 1;
      if (n >= 0 && label[y * W + x] < 0) label[y * W + x] = n;
    }
  };
  draw(false);
  draw(true);
  target.dispose();
  atlas.three.invalidate();
  const seen = members.map(() => 0);
  const box = members.map(() => [W, H, 0, 0]);
  const boxes = [...atlas.root.querySelectorAll('.ex-box')].filter((b) => !b.inert).map((b) => b.getBoundingClientRect()).filter((r) => r.width);
  const covered = new Uint8Array(W * H);
  for (const r of boxes) for (let y = Math.max(0, Math.floor(r.top)); y < Math.min(H, r.bottom); y++) for (let x = Math.max(0, Math.floor(r.left)); x < Math.min(W, r.right); x++) covered[y * W + x] = 1;
  label.forEach((n, i) => {
    if (n < 0 || covered[i]) return;
    const [x, y, b] = [i % W, Math.floor(i / W), box[n]];
    seen[n]++;
    box[n] = [Math.min(b[0], x), Math.min(b[1], y), Math.max(b[2], x), Math.max(b[3], y)];
  });
  // Beside the model a tap takes the part whose middle is within 22 px, else what lies within 12 px (pickAt, and quiz.js).
  const sweep = (value, step) => {
    // two passes over the picture, each pixel from its neighbors: near enough to true distances
    const from = (i, j, d) => step(i, j, d);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (x) from(i, i - 1, 1);
      if (y) from(i, i - W, 1);
      if (x && y) from(i, i - W - 1, Math.SQRT2);
      if (x < W - 1 && y) from(i, i - W + 1, Math.SQRT2);
    }
    for (let y = H - 1; y >= 0; y--) for (let x = W - 1; x >= 0; x--) {
      const i = y * W + x;
      if (x < W - 1) from(i, i + 1, 1);
      if (y < H - 1) from(i, i + W, 1);
      if (x < W - 1 && y < H - 1) from(i, i + W + 1, Math.SQRT2);
      if (x && y < H - 1) from(i, i + W - 1, Math.SQRT2);
    }
    return value;
  };
  const zone = Int16Array.from(label);
  const away = Float32Array.from(label, (n) => (n < 0 ? 1e9 : 0));
  sweep(away, (i, j, d) => {
    if (away[j] + d < away[i]) [away[i], zone[i]] = [away[j] + d, zone[j]];
  });
  const middles = members.map(({ p }) => atlas.screenOf(p.id));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (covered[i]) zone[i] = -2;
    else if (label[i] < 0) {
      let least = 22;
      let near = -1;
      middles.forEach((m, n) => {
        const d = m ? Math.hypot(m[0] - x, m[1] - y) : 1e9;
        if (d < least) [least, near] = [d, n];
      });
      if (near >= 0) zone[i] = near;
      else if (away[i] > 12) zone[i] = -1;
    }
  }
  const inner = Float32Array.from(zone, (n, i) => (i % W === 0 || i % W === W - 1 || i < W || i >= W * (H - 1) ? 0.5 : 1e9));
  sweep(inner, (i, j, d) => {
    const next = zone[i] !== zone[j] ? d / 2 : inner[j] + d;
    if (next < inner[i]) inner[i] = next;
  });
  const best = members.map(() => ({ d: 0, x: 0, y: 0 }));
  zone.forEach((n, i) => {
    if (n >= 0 && 2 * inner[i] > best[n].d) best[n] = { d: 2 * inner[i], x: i % W, y: Math.floor(i / W) };
  });
  return items.map((item, i) => {
    const mine = members.flatMap((m, n) => (m.i === i ? [{ ...best[n], d: Math.min(Math.round(best[n].d), Math.max(box[n][2] - box[n][0], box[n][3] - box[n][1]) + 1), seen: seen[n] }] : []));
    return mine.reduce((a, b) => (b.d > a.d ? b : a));
  });
}

const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--hide-scrollbars'] });
const result = {};
const faults = [];
let [found, named] = [0, 0];
for (const name of pages) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, reducedMotion: 'reduce' });
  const page = await context.newPage();
  page.on('pageerror', (e) => faults.push(`${name}: ${e}`));
  const start = Object.fromEntries(study.sets.map((s) => [s.id, Object.fromEntries(s.ids.map((id) => [id, [0, 0, 0, 'set']]))]));
  if (!only) await page.route('**/quiz.json', (route) => route.fulfill({ json: start }));
  await page.goto(`http://localhost:4173/${name === 'body' ? body : name}/?still`);
  const settled = () => page.waitForFunction(() => window.__explorer?.state().settled, null, { timeout: 90000 });
  await settled();
  await page.evaluate(async () => (window.__sets = await window.__explorer.atlas.steps.quiz.all()));
  /** Put one question on the page: a part of a set to find, seen from a side in a frame. */
  const put = async (s, id, azimuth, elevation, stop, frame) => {
    await page.evaluate(([s, id, azimuth, elevation, stop, frame]) => {
      const q = window.__sets.find((list) => list[0].set.id === s).find((q) => q.item.id === id);
      Object.assign(q.item, { stop, frame, side: { azimuth, elevation } });
      window.__question = q;
      return window.__explorer.atlas.steps.quiz.start('', [{ ...q, kind: 'find' }]);
    }, [s, id, azimuth, elevation, stop, frame]);
    await page.waitForTimeout(40);
    await settled();
    return page.evaluate(measure);
  };

  for (const set of todo.filter((s) => s.page === name)) {
    const items = await page.evaluate((s) => {
      const { atlas } = window.__explorer;
      const { set } = window.__sets.find((list) => list[0].set.id === s)[0];
      return set.items.map((item) => {
        const [p] = item.pair;
        const stops = [0, ...atlas.stages().map((x) => x.to)].flatMap((e, stop) => (atlas.wayOf(p, e)[1] < 1 ? [stop] : [])); // where it is there, and has not made way for another
        return { id: item.id, name: item.name, region: item.region, pair: item.pair.length > 1, stop: item.stop, frame: item.frame, side: item.side, view: p.view, stops };
      });
    }, set.id);
    const views = {};
    const ways = new Map(); // of each part: how it may be shown, the best first
    if (!only) {
      const { camera } = JSON.parse(fs.readFileSync(path.join(root, 'web', name === 'body' ? body : name, 'manifest.json'), 'utf8'));
      const as = (v) => (v ? [[Math.round(v.azimuth), Math.round(v.elevation)]] : []);
      const hidden = (t, list) => list.some((o) => o.frame === t.frame && o.fits && 4 * t.seen < o.seen); // from another side that will do one sees much more of it
      // The parts to start with are for somebody who knows the body from the front: that side does, unless another shows much more of the part.
      const opening = (t, _, list) => set.id === 'start' && String(t.side) === String(SIDES[0]) && t.fits && t.d >= LEAST && !hidden(t, list);
      // How deep each part lies on a side, 0 on an organ page; and whether that side will do.
      const seenFrom = [...SIDES, ...TIPS, ...items.flatMap((i) => as(i.view))];
      const deep = name === 'body' ? await page.evaluate(depths, [set.id, seenFrom]) : null;
      const depth = (i, side) => deep?.[items.indexOf(i)][seenFrom.findIndex((s) => String(s) === String(side))] ?? 0;
      const least = new Map(items.map((i) => [i.id, Math.min(...[...SIDES, ...(['hand', 'foot'].includes(i.region) ? TIPS : [])].map((side) => depth(i, side)))]));
      const fits = (i, side) => depth(i, side) <= least.get(i.id) + OFF;
      const longest = (list) => list.reduce((a, b) => (b.name.length > a.name.length ? b : a));
      const tried = new Map(items.map((item) => [item.id, []]));
      const turns = await page.evaluate(() => [null, ...window.__explorer.atlas.stages().map((x) => x.view)]);
      for (const stop of turns.keys()) {
        const here = items.filter((i) => i.stops.includes(stop));
        const limbs = here.every((i) => i.pair);
        const frames = [['set', here]];
        if (name === 'body') {
          if (limbs) frames.push(['side', here]);
          for (const region of new Set(here.map((i) => i.region))) frames.push(['region', here.filter((i) => i.region === region)]);
        }
        for (const [frame, shown] of frames) {
          const left = shown.filter((i) => !tried.get(i.id).some(set.id === 'start' ? opening : (t) => t.d >= LEAST && t.fits)); // what a wider frame shows well enough stays with that one
          if (!left.length) continue;
          const tips = ['hand', 'foot'].includes(left[0].region) && left.every((i) => i.region === left[0].region) ? TIPS : [];
          const plain = [...(name === 'body' ? [] : [...as(turns[stop]), ...as(camera)]), ...SIDES];
          const sides = [...plain, ...tips, ...left.flatMap((i) => as(i.view))];
          const each = [...new Map(sides.map((s) => [String(s), s])).values()];
          const got = [];
          for (const side of each) got.push([side, await put(set.id, longest(left).id, ...side, stop, frame)]);
          for (const i of left) for (const [side, spots] of got) tried.get(i.id).push({ ...spots[items.indexOf(i)], side, depth: depth(i, side), fits: fits(i, side), plain: plain.some((s) => String(s) === String(side)), stop, frame });
        }
      }
      for (const item of items) {
        const list = tried.get(item.id);
        const all = list.filter((t) => t.d >= LEAST && t.fits && !(deep && hidden(t, list))).sort((a, b) => a.depth - b.depth);
        const plain = all.filter((t) => t.plain);
        const good = plain.length ? plain : all; // one of the four sides, or the one the page opens from, before any between them
        const best = good.find((t) => t.d >= EASY) ?? good.reduce((a, b) => (b.d > a.d ? b : a), good[0]);
        const free = list.reduce((a, b) => (b.depth < a.depth || (b.depth === a.depth && b.seen > 1.3 * a.seen) ? b : a));
        const order = [...new Set([...list.filter(opening), ...(best ? [best] : []), ...good.sort((a, b) => b.d - a.d), ...all.sort((a, b) => b.d - a.d)])];
        ways.set(item.id, order.map((t) => [...t.side, t.stop, t.frame]));
        views[item.id] = [...free.side, free.stop];
        if (!best) console.log(`  ${set.id}/${item.id}: only by name, ${Math.max(0, ...list.filter((t) => t.fits).map((t) => t.d))} px at most`);
      }
    } else for (const item of items) {
      views[item.id] = [item.side.azimuth, item.side.elevation, item.stop];
      ways.set(item.id, item.frame ? [[...views[item.id], item.frame]] : []);
    }

    // Then as a learner does it, on every size: a part is asked for and tapped, and where that fails, the next way to see it is tried.
    let left = items.filter((i) => ways.get(i.id).length);
    for (let way = 0; left.length; way++) {
      const failed = new Map();
      for (const [width, height, least] of SIZES) {
        await page.setViewportSize({ width, height });
        await page.waitForTimeout(100);
        for (const item of left.filter((i) => !failed.has(i.id))) {
          const began = Date.now();
          const spot = (await put(set.id, item.id, ...ways.get(item.id)[way]))[items.indexOf(item)];
          await page.waitForTimeout(Math.max(0, TWICE + began - Date.now()));
          await page.touchscreen.tap(spot.x, spot.y);
          const says = await page.waitForFunction(() => document.querySelector('.ex[data-quiz="told"] .ex-quiz-low')?.innerText, null, { timeout: 2000 }).then((h) => h.jsonValue()).catch(() => 'nothing happened');
          if (spot.d >= least && says.replace(/\n+/g, '\n').startsWith(`Right\n${item.name}\n`)) continue;
          failed.set(item.id, `${set.id}/${item.id}: ${width} by ${height}, a tap at ${spot.x}, ${spot.y} (${spot.d} px) gave "${says.split('\n').join(' ').slice(-110)}"`);
        }
      }
      for (const { id } of left) if (!failed.has(id)) views[id] = ways.get(id)[way];
      left = left.filter(({ id }) => {
        if (failed.has(id) && !ways.get(id)[way + 1]) only ? faults.push(failed.get(id)) : console.log(`  only by name: ${failed.get(id)}`);
        return failed.has(id) && ways.get(id)[way + 1];
      });
    }
    await page.setViewportSize({ width: SIZES[0][0], height: SIZES[0][1] });
    result[set.id] = views;
    const n = Object.values(views).filter((v) => v[3]).length;
    found += n;
    named += items.length - n;
    console.log(`${set.id}: ${n} of ${items.length} to find; ${['set', 'side', 'region'].map((f) => `${f} ${Object.values(views).filter((v) => v[3] === f).length}`).join(', ')}; pulled apart ${Object.values(views).filter((v) => v[2]).length}`);
  }
  await context.close();
}
await browser.close();
if (!only) {
  const old = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {}; // read only now: another run may have written it
  const all = Object.fromEntries(study.sets.map((s) => [s.id, named_only(s) ? {} : (result[s.id] ?? old[s.id] ?? {})]));
  fs.writeFileSync(file, `{\n${Object.entries(all).map(([id, views]) => `${JSON.stringify(id)}: ${JSON.stringify(views)}`).join(',\n')}\n}\n`);
}
console.log(`${found} parts to find and to name, ${named} only to name.`);
for (const f of faults) console.log('FAULT', f);
process.exitCode = faults.length && only ? 1 : 0;
