// The home page: a layer of words over the atlas of the body. The body stands behind them, framed as in cutout.webp, and behind the body the name. Explore takes
// them away and the address becomes body/, so that nothing is loaded twice; going back brings them again. Until the model is here,
// or if it never comes, the picture and the plain links do the same.
import { Vector3 } from 'three';
import { HOME, read } from './atlas.js';
import { mountExplorer } from './explorer.js';

const BODY = new URL('body/', HOME);
const SCALE = { radius: 9, h: 0.488, flat: [0, 0] }; // metres: half the height that cutout.webp shows, less the frame's own margin
const UPPER = { ...SCALE, center: new Vector3(0, 1.184, 0.1) }; // head to hips, the camera of cutout.webp
const LOWER = { ...SCALE, center: new Vector3(0, 0.4, 0.1) }; // the knees
const FRONT = { azimuth: 0, elevation: 0 };
const LINGER = 90; // ms the light stays on its way from one name to the next

const app = document.getElementById('app');
const layer = document.querySelector('.hm');
const word = document.querySelector('.hm-word');
const stage = layer.querySelector('.hm-stage');
const start = layer.querySelector('[data-explore]');
const title = document.title;
let atlas = null; // there once the model is
let away = false; // the words are gone: one is in the atlas

for (const link of document.querySelectorAll('link[rel~="icon"], link[rel="apple-touch-icon"], link[rel="manifest"]')) link.href = link.href; // in full, since the address of the page changes under them
const mounted = mountExplorer(app, new URL('manifest.json', BODY).href);

// What the words leave free for the body, told to the frame as blocks that take something from each edge of the stage.
const rooms = ['top', 'bottom', 'left', 'right'].map((edge) => {
  const block = document.createElement('div');
  block.className = `hm-room hm-${edge}`;
  block.dataset.clear = edge;
  return block;
});
app.append(...rooms);
const measure = () => {
  const { offsetLeft: x, offsetTop: y, offsetWidth: w, offsetHeight: h } = stage;
  const free = [y - 8, app.clientHeight - y - h - 8, x - 16, app.clientWidth - x - w - 16]; // the frame adds these gaps itself
  rooms.forEach((block, i) => block.style.setProperty(i < 2 ? 'height' : 'width', `${Math.max(0, free[i])}px`));
};
measure();
addEventListener('resize', measure);

/** Frame the body; "still": at once, without a way there. */
const frame = (room, from = FRONT, still = false) => {
  atlas.look(null, from, { given: room });
  if (!still) return;
  const { target, distance } = atlas.bound();
  atlas.three.controls.target.copy(target);
  atlas.three.camera.position.setFromSphericalCoords(distance, Math.PI / 2, (from.azimuth * Math.PI) / 180).add(target);
  atlas.look(null, from, { given: room });
};
/** Under the words the body only turns: up and down scroll the page, a tap opens the part. */
const under = (yes) => {
  const { controls, renderer } = atlas.three;
  controls.enableZoom = controls.enablePan = !yes;
  controls.minPolarAngle = yes ? Math.PI / 2 : 0;
  controls.maxPolarAngle = yes ? Math.PI / 2 : Math.PI;
  renderer.domElement.tabIndex = yes ? -1 : 0;
  atlas.nameOnly(yes ? [] : null);
  atlas.taps(yes ? (id) => id && enter(id) : null);
};
const show = (yes) => {
  away = !yes;
  app.toggleAttribute('data-home', yes);
  for (const one of [layer, word]) one.toggleAttribute('data-off', !yes);
  layer.inert = !yes;
  app.role = yes ? null : 'main';
  if (yes) document.title = title;
  else if (atlas) document.title = atlas.manifest.title;
};

function explore(id = null) {
  const held = layer.contains(document.activeElement);
  dark();
  show(false);
  if (!atlas) return;
  under(false);
  if (id) atlas.select(id);
  else atlas.look(null, atlas.manifest.camera);
  if (held) atlas.three.renderer.domElement.focus({ preventScroll: true });
}
function enter(id) {
  history.pushState(null, '', BODY);
  explore(id);
}
function home() {
  const held = app.contains(document.activeElement);
  show(true);
  if (held) start.focus({ preventScroll: true });
  if (!atlas) return;
  atlas.reset();
  under(true);
  measure();
  frame(UPPER);
}

const plain = (e) => e.button === 0 && !(e.metaKey || e.ctrlKey || e.shiftKey || e.altKey);
start.addEventListener('click', (e) => {
  if (!plain(e)) return;
  e.preventDefault();
  enter();
});
app.addEventListener('click', async (e) => {
  if (e.target.closest?.('a')?.href !== HOME || !atlas || !plain(e)) return;
  e.preventDefault();
  atlas.reset();
  await atlas.still(); // else the steps of what was open stay before the home, and going back would only use them up
  history.pushState(null, '', HOME);
  home();
});
addEventListener('popstate', () => {
  const body = location.pathname === BODY.pathname;
  if (body === away) return; // a step within the atlas
  if (body ? location.search : app.inert) location.reload(); // to a part one had chosen, or out of an organ that lies over the body
  else if (body) explore();
  else home();
});
// The keys of the atlas rest as long as the words are there.
addEventListener('keydown', (e) => !away && e.stopPropagation(), true);

// ---- the organs: pointing at a name lights that organ in the body ----
let sets = {}; // word group: its parts
const knee = layer.querySelector('[href="knee/"]'); // below the frame: the camera goes there
let lit = null; // the name that is lit
let timer = 0;
const light = (link) => {
  clearTimeout(timer);
  if (!atlas || away || lit === link) return;
  if (lit === knee || link === knee) frame(link === knee ? LOWER : UPPER, atlas.side());
  lit = link;
  const parts = atlas.membersOf(link.dataset.lights.split(' ').flatMap((id) => sets[id] ?? id));
  atlas.isolate(parts.some((p) => p.ghost) ? null : parts.map((p) => p.id)); // the skin is seen as an outline around everything
  atlas.paint(Object.fromEntries(parts.map((p) => [p.id, 'lit'])));
};
const dark = () => {
  clearTimeout(timer);
  if (!lit) return;
  atlas.isolate(null);
  atlas.paint(null);
  if (!away && lit === knee) frame(UPPER, atlas.side());
  lit = null;
};
for (const link of layer.querySelectorAll('[data-lights]')) {
  link.addEventListener('pointerenter', (e) => e.pointerType !== 'touch' && light(link));
  link.addEventListener('focus', () => link.matches(':focus-visible') && light(link));
  for (const end of ['pointerleave', 'blur']) link.addEventListener(end, () => (timer = setTimeout(dark, LINGER)));
}
addEventListener('pagehide', dark);

mounted.then(async (explorer) => {
  if (!explorer) return;
  atlas = explorer.atlas;
  atlas.on('resize', () => !away && frame(UPPER, atlas.side(), true));
  atlas.three.scene.background = null; // the name stands behind the body
  if (away) return show(false);
  under(true);
  frame(UPPER, FRONT, true);
  requestAnimationFrame(() => requestAnimationFrame(() => (stage.dataset.live = ''))); // the picture goes once the body has been drawn behind it
  sets = Object.fromEntries((await read('study.json')).groups.map((g) => [g.id, g.ids]));
});
