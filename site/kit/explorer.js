// The explorer: one lit, textured model on a dark stage. Spin it, pull it apart, tap a part to read about it.
// A page gives it a manifest (see MANIFEST.md) and a .glb exported from Blender. This file holds the model, the camera, what is on
// show, and the frame of the interface: bar, strip, sheet. The pieces in that frame are files of their own (see HOOKS.md).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { amend, tissue } from './tissue.js';
import { raycast, treeOf } from './rays.js';
import { DEEP, measure, threads } from './threads.js';
import { HOME, LICENCES, NAME, STATUS, day, el, hueOf, icon, lower, read, stem, store } from './atlas.js';
import { mountSystems } from './systems.js';
import { mountMore } from './more.js';
import { mountWay, stateIn } from './way.js';
import { mountSearch } from './search.js';
import { mountView } from './view.js';
import { mountPart } from './part.js';
import { mountApart } from './apart.js';
import { mountQuiz } from './quiz.js';
import { mountSports } from './sports.js';

const DRACO_PATH = new URL('../vendor/three/examples/jsm/libs/draco/gltf/', import.meta.url).href;
const TONE = { agx: THREE.AgXToneMapping, neutral: THREE.NeutralToneMapping, aces: THREE.ACESFilmicToneMapping, none: THREE.NoToneMapping };
const SLOP = 6; // px a press may move and still be a tap
const POSTER = 0.92; // the share of its height that the model fills on a poster (with "bare")
const LIGHT_MS = 400; // how long the model waits for its light picture before it is shown in the light of a plain room
const LABEL_LOOKS = 4; // how many spots of a part are tried for its name; each try is a ray through the whole model
const LABEL_GAP = 4; // px kept clear between two names
const CONTEXT = 0.25; // a chosen part is framed no tighter than this share of the whole model, so its surroundings say where it is
const STAGE_MS = 450; // how long one stage takes when the lift plays by itself
const DIM = 0.62; // how much the rest of the model darkens around a selection
const WIDE = matchMedia('(min-width: 760px), (min-width: 560px) and (max-height: 499.98px)'); // the layout of a computer: a wide window, or a phone on its side
const MIDDLE = 1100; // px: from this width on, the model stands in the middle of the window, over the bar
const GAP = [8, 16]; // px between the model and a block above or below it, and one beside it
const COVER = 0.62; // the largest share of a phone's height a sheet may take from the model
const EDGE = 2; // px width of the outline around what is selected
const GLIDE = 0.08; // the share of a turn's leftover speed spent each sixtieth of a second
const ZOOM = 0.72; // one step nearer leaves this share of the distance
const HEIGHTS = 24; // how many levels a model's outline is measured at
const MEASURED = 40000; // vertices looked at to measure it; with more than that, an even selection
const [SLIDE, EASE] = [360, 'cubic-bezier(0.32, 0.72, 0, 1)']; // how a sheet moves, in ms: --sheet-ms and --ease of the stylesheet
const FADE_MS = 240; // how long a system takes to appear or clear away
const GLASS_MS = 320; // how long a part takes to turn to glass, or back
const GLOW_MS = 110; // how long the part under the mouse takes to light up, or to go out again
const GLOW = { tint: 0.8, base: 0.1, light: 1.7, edge: 0.75 }; // how far its colour goes toward the accent, how bright that is in the dark and in the light, how strong its outline is
const SIGHTS = 48; // rays cast at a chosen part to find what stands in front of it
const BESIDE = 0.09; // what lies this near to a landmark is seen with it, as a share of what the view takes in: 2 cm on a body
const SPARE = 0.25; // the share of it that may stay hidden before something in front turns to glass
const DISSOLVE = 0.2; // the share of a stage in which a piece fades out or in: half faded, it is a screen of dots, which one should see for a moment only
const NEAR = 1.7; // a chosen part stands this many times farther away than would just fit it
const LARGE = 0.4; // on a computer, a part that takes this share of the model leaves all of it in view; a smaller one is gone up to
const NAMED = 9; // px: how large on screen (as a radius) a part marked for a label must be to get its name
const UNNAMED = 44; // px: the same for all the other parts, which get their names as the viewer comes closer
const LONG = 40; // letters: a longer name would lie over half the model, so it stands there only where it is asked for
const NAMES = [8, 14, 150000]; // how many names a computer's window has at least and at most, and px of the window for each
const BONES = 'skeletal'; // the system that stands around a part shown alone, as thin glass
const STRIPS = ['failed', 'apart', 'alone', 'hidden', 'hint']; // what the strip can hold; the first of these that has something to say is on show
const { damp, clamp, degToRad, radToDeg, smoothstep } = THREE.MathUtils;

/** Blender is Z up, glTF and three.js are Y up: (x, y, z) becomes (x, z, -y). */
const fromBlender = ([x, y, z]) => new THREE.Vector3(x, z, -y);

/**
 * Show the model a manifest describes in `root`.
 * `inside` is given when this explorer opens over another one, to look into one of its parts:
 *   { pose(): the outer camera, taken over at the moment of crossing; follow(time, pose): draw the outer one
 *     along with this one during the crossing; leave(): go back; label: where back leads; open(page, params): go to
 *     another model; params: what to show at first; progress(share): how much has loaded }
 */
export async function mountExplorer(root, manifestUrl, inside = null) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const asked = new URLSearchParams(location.search);
  for (const [word, value] of [...asked]) asked.set(word, value.toLowerCase().trim().replace(/[^a-z0-9]+$/, '')); // capitals, or a space or full stop copied along
  const query = inside ? new URLSearchParams(inside.params) : asked.has('in') ? stateIn(asked, false) : asked; // with "in", what is on show is said of the inner model
  const gone = new AbortController(); // lets go of everything outside the root when the explorer is taken down
  const bare = query.has('bare'); // the model alone, for posters and review pictures

  // ---------------------------------------------------------------- the frame of the interface
  // Every block that lies over the model is an "ex-box": no name goes under it. "data-clear" says which edge of the
  // stage it takes from the model, on a phone and on a computer ("bottom right"), or one word for both.
  root.classList.add('ex');
  if (bare) root.dataset.bare = '';
  const stageEl = el('div', { class: 'ex-stage' });
  const labelsEl = el('div', { class: 'ex-labels', 'aria-hidden': 'true' });
  const spotEl = el('div', { class: 'ex-label', 'aria-hidden': 'true', 'data-off': '' }); // where a chosen point lies: a joint, a landmark
  const tagEl = el('div', { class: 'ex-tag', 'aria-hidden': 'true', 'data-off': '' }); // the name of what is under the mouse
  const loadedEl = el('span', { 'aria-hidden': 'true' });
  const soonEl = el('b'); // what has been chosen already, and has to wait for the model
  const statusEl = el('div', { class: 'ex-status', role: 'status', 'data-unsure': '' }, 'Loading the model', loadedEl, el('i'), soonEl);
  const lostEl = el('div', { class: 'ex-status ex-lost', role: 'alert' }); // says so when the browser has taken the picture away
  const posterEl = root.querySelector('.ex-poster'); // the page brings a picture of the model, to look at until the model is there
  const liveEl = el('div', { class: 'ex-live', 'aria-live': 'polite' });
  const barButton = (name, picture, word, onclick) => el('button', { class: `ex-bar-${name}`, type: 'button', onclick }, icon(picture), el('span', {}, word));
  /** The places in the frame that the pieces fill. */
  const slots = {
    search: el('div', { class: 'ex-field' }),
    more: el('button', { class: 'ex-box ex-more', type: 'button' }),
    panel: el('div', { class: 'ex-box ex-panel', 'data-clear': '- left' }),
    view: el('div', { class: 'ex-box ex-view' }),
    systems: barButton('systems', 'layers', 'Systems'),
    apart: barButton('apart', 'apart', 'Pull apart'),
    quiz: barButton('quiz', 'quiz', 'Quiz'),
  };
  const topEl = el('div', { class: 'ex-top', 'data-clear': 'top -' }, el('div', { class: 'ex-box ex-find' }, el('a', { class: 'ex-home', href: HOME, title: `${NAME}, home`, 'aria-label': `${NAME}, home` }, el('b', {}, 'In')), slots.search), slots.more);
  const calledEl = el('p', { class: 'ex-called', 'data-clear': 'top -', 'aria-hidden': 'true' }); // which model this is, on a phone, where the list of layers is shut
  const stripEl = el('div', { class: 'ex-box ex-strip', 'data-off': '' });
  const barEl = el('div', { class: 'ex-box ex-bar', 'data-clear': 'bottom' }, slots.systems, slots.apart, slots.quiz, barButton('reset', '<path d="M19.933 13.041a8 8 0 1 1 -9.925 -8.788c3.899 -1 7.935 1.007 9.425 4.747"/><path d="M20 4v5h-5"/>', 'Reset', () => atlas.reset()));
  const headingId = `ex-sheet-title${inside ? '-inside' : ''}`;
  const sheetEl = el('section', { class: 'ex-box ex-sheet', tabindex: '-1', 'aria-labelledby': headingId });
  stripEl.inert = sheetEl.inert = true;
  root.addEventListener('touchstart', () => {}, { passive: true, signal: gone.signal }); // without it Safari on a phone does not show a press
  root.replaceChildren(...(posterEl ? [posterEl] : []), stageEl, labelsEl, spotEl, topEl, calledEl, slots.panel, slots.view, stripEl, barEl, statusEl, lostEl, sheetEl, tagEl, liveEl);

  const fail = (message, error) => {
    statusEl.replaceChildren(message, el('button', { class: 'ex-word', type: 'button', onclick: () => location.reload() }, 'Try again'));
    barEl.hidden = slots.panel.hidden = slots.view.hidden = true; // nothing there works without the model
    topEl.hidden = !manifest;
    if (manifest) statusEl.firstChild.after('The search still finds its parts and their facts. ');
    console.error(message, error ?? '');
    if (inside) gone.abort();
    else if (manifest) readOnly();
    return null;
  };

  let manifest;
  try {
    const response = await fetch(manifestUrl);
    if (!response.ok) throw new Error(`${response.status} for ${manifestUrl}`);
    manifest = await response.json();
  } catch (e) {
    return fail('Could not load this model. ', e);
  }
  const loaded = (share, text) => {
    statusEl.toggleAttribute('data-unsure', !share);
    statusEl.style.setProperty('--p', share ?? 0);
    loadedEl.textContent = text;
  };
  const base = new URL(manifestUrl, location.href);
  if (manifest.accent) root.style.setProperty('--accent', manifest.accent);
  const accent = new THREE.Color(manifest.accent ?? '#7fbad9');
  const TONES = { right: accent, lit: accent.clone(), wrong: new THREE.Color('#f0a63c'), rest: new THREE.Color('#8b8b92') }; // what paint() can do to a part
  const groups = manifest.groups ?? [];
  const groupOf = new Map(groups.map((g, i) => [g.id, { ...g, index: i }]));
  const sourceOf = new Map((manifest.sources ?? []).map((s) => [s.id, s]));
  const lenses = manifest.lenses ?? [];
  const systems = manifest.systems ?? [];
  const systemOf = new Map(systems.map((s) => [s.id, s]));
  const home = systemOf.has(manifest.home) ? manifest.home : null; // the opening picture, where it is a choice of the parts; without one, everything shows
  const whole = home ?? 'all';
  // A system can have doors: ways into models of their own that are no part of this one, such as a woman's organs in a man's body.
  const doors = new Map(systems.flatMap((s) => (s.doors ?? []).map((door) => [door.id, { ...door, of: s.id }])));
  const pageTitle = document.title;
  if (!('home' in root.dataset)) document.title = manifest.title; // under the words of the home page it keeps theirs
  root.prepend(el('h1', { class: 'ex-live' }, manifest.title));
  const modelName = manifest.title.replace(/^(the|an?) /i, '').replace(/^human /i, '').replace(/^./, (c) => c.toUpperCase());
  /** The systems a part belongs to; a stretch of the aorta that keeps the kidneys company belongs where the aorta does. */
  const systemsOf = (p) => (parts.get(p?.standsFor) ?? p)?.own ?? [];
  /** The color of a part: of the page that is about it, else on the body of its system, else of the page one is on. */
  const hueFor = (p) => hueOf(p?.open?.split('/').at(-2) === p?.id ? p?.id : null, ...(manifest.id === 'body' ? systemsOf(p) : []), manifest.id);
  root.dataset.hue = hueOf(manifest.id);
  if (manifest.id !== 'body') calledEl.textContent = modelName;

  const parts = new Map();
  const points = (manifest.points ?? []).map(({ at, system, ...p }) => ({ ...p, point: at, systems: [system].flat().filter(Boolean) })); // joints, landmarks and spaces: parts without a shape
  for (const p of [...(manifest.parts ?? []), ...points]) parts.set(p.id, { ...p, own: (p.systems ?? []).filter((id) => id !== home), objects: [], meshes: [], cleared: groupOf.get(p.group)?.appears ? 1 : 0, seen: 1, glass: 0, glow: { value: 0 }, cover: { value: 1 }, dim: { value: 1 }, wash: { value: new THREE.Vector4() } });
  // A part cut open so that one can look in is still one thing: its pieces go by one name and light up together.
  const mainOf = (p) => parts.get(p.pieceOf) ?? p;
  for (const p of parts.values()) (mainOf(p).kin ??= []).push(p);
  for (const p of parts.values()) p.kin = mainOf(p).kin;
  const study = points.some((p) => p.shows) ? read('study.json').catch(() => null) : null; // the word groups: which parts make up a joint, or stand around a space

  // In a body most parts come in pairs: they are listed by their name, with the side after it.
  const SIDE = /\b(left|right) /i;
  const capital = (t) => t[0].toUpperCase() + t.slice(1);
  const sideless = (p) => (systems.length ? capital(p.name.replace(SIDE, '')) : p.name);
  const sideName = (p) => (systems.length ? (SIDE.exec(p.name)?.[1].toLowerCase() ?? null) : null);
  /** A part's name in a line of its own, or in the middle of a sentence: without the side and without the other name in brackets. */
  const plain = (p) => sideless(p).replace(/ \(.+\)$/, '');
  const midway = (p) => lower(plain(p));
  /** What to call a part where nothing else says which one is meant: in a body the side goes without saying, but the two ventricles of a heart are two things. */
  const called = (p) => (home ? plain(p) : p.name.replace(/ \(.+\)$/, ''));
  /** Where a part belongs, in words: its systems, first the one that gives it its color, else the group it lifts with. */
  const whereOf = (p) => (systems.length ? systemsOf(p).toSorted((a, b) => (hueOf(b) === hueFor(p)) - (hueOf(a) === hueFor(p))).map((id) => systemOf.get(id)?.title ?? systemOf.get(id)?.name).filter(Boolean).join(', ') : groupOf.get(mainOf(p).group)?.name);
  /** Of a part in pieces, only the main one is listed. */
  const listed = (list) => list.filter((p) => mainOf(p) === p || !list.includes(mainOf(p)));

  // ---------------------------------------------------------------- state, and what is on show
  const state = {
    selected: null, // part id
    lens: null, // { lens, option } while a lens (blood, feeling) is showing
    on: new Set([whole]), // the systems on show; `whole` among them stands for the opening picture
    off: new Set(), // the systems taken out of that picture, or out of the glass that stands around
    hidden: new Set(), // parts put away one by one, the last one last
    only: null, // { ids, around, part, title, group, list } while nothing but these parts shows, with the bones around them as glass or not; part: the one shown alone; group: the word group shown alone; list: the parts a link asks for
    paint: null, // Map of part id to "right", "wrong" or "rest" while parts are painted
    names: true, // names on the model
    named: null, // a Set of part ids while only these have their names
    quiet: false, // the frame is out of sight, for a quiz
    sheet: null,
    explode: 0, // asked for
    e: 0, // shown
    play: null, // { from, to, start, ms } while the lift plays by itself to where it was asked to go
    stage: -1, // the stage of the lift on show
    dim: 0,
    fine: 0, // how much of the threads shows
    goal: null, // { target, distance } the camera is easing to
    follow: false, // the camera keeps all of it in view while the lift plays
    near: false, // the camera has gone to a chosen part
    turned: false, // the viewer has turned or moved the model since the camera last went to a side of its own
    shift: new THREE.Vector2(),
    shiftGoal: new THREE.Vector2(),
  };

  // Which parts are there to be seen, and which of those are glass: only a rim of light, so that one looks
  // through them. A system shows its own parts; the systems it names in "also" are switched on along with it. Parts of the
  // systems or single parts it names in "through", and ghosts (a body's skin), stand around them as glass that cannot be tapped.
  // A part of two systems shows as long as one of them does. A ghost is solid only while its system is on show by itself.
  // Anything in front of the chosen part is glass too, for as long as it is chosen. The chosen part is solid.
  const own = (p) => {
    if (p.point && parts.has(p.on)) return own(parts.get(p.on)); // a point is there while its bone is
    if (state.hidden.has(mainOf(p).id)) return false;
    if (parts.get(state.selected)?.about?.has(p.id)) return true; // what makes up the chosen joint or space is there, whatever is on show
    if (state.only) return state.only.ids.has(p.id);
    const inOne = p.own.some((id) => state.on.has(id) && !systemOf.get(id)?.through?.includes(p.id)); // a layer may look through a piece of its own, such as the front half of a cut kidney
    if (p.ghost) return inOne && state.on.size === 1;
    return inOne || (state.on.has(whole) && (!home || p.systems?.includes(home)) && !takenOut(p));
  };
  const takenOut = (p) => p.own.length > 0 && p.own.every((id) => state.off.has(id));
  const around = (p) => {
    if (state.hidden.has(mainOf(p).id) || takenOut(p)) return false;
    if (state.only) return state.only.around && (p.own.includes(BONES) || (Boolean(p.ghost) && !home));
    if (p.ghost) return true;
    return [...state.on].some((id) => systemOf.get(id)?.through?.some((x) => x === p.id || p.own.includes(x)));
  };
  const shown = (p) => own(p) || around(p);
  const members = (id) => [...parts.values()].filter((p) => (home ? p.own[0] === id : p.own.includes(id)));
  const outline = new Set(systems.filter((s) => members(s.id).length && members(s.id).every((p) => p.ghost)).map((s) => s.id)); // the skin: its eye is about the glass that stands around
  const inWhole = new Set(systems.filter((s) => members(s.id).some((p) => !p.ghost && (!home || p.systems.includes(home)))).map((s) => s.id));
  /** Is this system's eye open? It tells what is there to see, whichever way it got there. */
  const eye = (id) => state.on.has(id) || (!state.off.has(id) && (outline.has(id) || (state.on.has(whole) && inWhole.has(id))));
  const solidOn = () => systems.filter((s) => s.id !== home && !outline.has(s.id) && eye(s.id)).map((s) => s.id);
  /** The one name for what is on show: the whole, or a system with what comes along with it. null for a choice of one's own. */
  const named = () => {
    if (state.on.has(whole)) return state.on.size === 1 && ![...state.off].some((id) => inWhole.has(id)) ? whole : null;
    return [...state.on].find((id) => {
      const all = new Set([id, ...(systemOf.get(id).also ?? [])]);
      return all.size === state.on.size && [...all].every((x) => state.on.has(x));
    }) ?? null;
  };
  for (const p of parts.values()) p.atHome = shown(p) ? 1 : 0;
  // What the address asks for is there from the first picture on.
  const idsIn = (key, known) => (query.get(key) ?? '').split(',').filter((id) => known.has(id));
  const askedOn = idsIn('on', new Set([whole, ...systemOf.keys()]));
  if (askedOn.length) state.on = new Set(askedOn);
  for (const id of idsIn('off', systemOf)) state.off.add(id);
  for (const id of idsIn('hide', parts)) state.hidden.add(id);
  const askedOnly = parts.get(query.get(query.get('only') === '1' ? 'part' : 'only'));
  const aloneOf = (p) => ({ ids: new Set(p.kin.map((q) => q.id)), around: true, part: mainOf(p).id });
  if (askedOnly) state.only = aloneOf(askedOnly);
  const few = idsIn('only', parts); // a list of parts, such as ?only=liver,stomach,pancreas
  if (!askedOnly && few.length) {
    const called = few.map((id) => lower(parts.get(id).short ?? parts.get(id).name));
    const title = called.length > 3 ? `these ${called.length} parts` : new Intl.ListFormat('en').format(called);
    state.only = { ids: new Set(few.flatMap((id) => parts.get(id).kin.map((q) => q.id))), around: true, list: few, title };
  }

  // Events: "change" (something about what is on show or open is different; once for all changes made at one go), "ready",
  // "frame" (a picture has been drawn), "rest" (the view has come to rest), "stage" (the lift is in another stage), "resize".
  const heard = new Map();
  const on = (name, fn) => heard.set(name, [...(heard.get(name) ?? []), fn]);
  const emit = (name) => heard.get(name)?.forEach((fn) => fn());
  let changing = false;
  let stirred = 0; // when the parts were last looked over, one by one, for what fades in or out; 0: do it with the next frame
  const changed = () => {
    stirred = 0;
    if (changing) return;
    changing = true;
    queueMicrotask(() => {
      changing = false;
      if (!gone.signal.aborted) emit('change');
    });
  };
  let hovered = null; // the part under the mouse, which a click would choose
  let glowing = null; // the one that lights up for it
  let front = new Set(); // ids of the parts standing in front of the chosen one
  let taps = null; // who gets the taps on the model instead of the sheet, such as the quiz; false: nobody, and nothing lights up under the mouse
  let dirty = true;
  const invalidate = () => (dirty = true);

  // ---------------------------------------------------------------- strip, sheet, live region
  let view = [Math.max(1, root.clientWidth), Math.max(1, root.clientHeight)];
  const wide = () => WIDE.matches;
  const clicks = () => wide() && matchMedia('(hover: hover)').matches; // with a mouse: a phone on its side is tapped
  const free = { w: 1, h: 1 }; // the share of the view left clear of the blocks around the model
  /** Keep the model in the part of the stage that the blocks around it leave free. */
  const refit = () => {
    if (!stands) view = [Math.max(1, root.clientWidth), Math.max(1, root.clientHeight)];
    const edge = { top: 0, bottom: 0, left: 0, right: 0 };
    for (const node of root.querySelectorAll('[data-clear]')) {
      const words = node.dataset.clear.split(' ');
      const at = words[wide() ? words.length - 1 : 0];
      if (!(at in edge) || !node.offsetHeight) continue;
      const [x, y] = [node.offsetLeft, node.offsetTop];
      const taken = { top: y + node.offsetHeight + GAP[0], bottom: Math.min(view[1] - y, view[1] * COVER) + GAP[0], left: x + node.offsetWidth + GAP[1], right: view[0] - x + GAP[1] };
      edge[at] = Math.max(edge[at], taken[at]);
    }
    if (wide() && !bare) edge.top = Math.max(edge.top, 24);
    if (wide() && 'clear' in sheetEl.dataset && !['quiz', 'sports'].includes(state.sheet) && topEl.offsetHeight && !slots.panel.offsetHeight) edge.top = Math.max(edge.top, topEl.offsetTop + topEl.offsetHeight + GAP[0]); // the model stands beside the sheet, right under the search
    if (!edge.right && view[0] >= MIDDLE && !state.near) edge.right = edge.left; // seen from near, it would reach under the systems
    for (const [at, px] of Object.entries(edge)) root.style.setProperty(`--free-${at}`, `${px}px`); // for what the stylesheet puts there: the picture and the line while the model loads
    state.shiftGoal.set((edge.right - edge.left) / 2, (edge.bottom - edge.top) / 2);
    free.w = 1 - (edge.left + edge.right) / view[0];
    free.h = bare ? POSTER : 1 - (edge.top + edge.bottom) / view[1];
    invalidate();
  };

  /** What a sheet lies over is out of reach for the keys too: on a phone the bar and the strip, else each button of the bar that it hides. */
  const cover = () => {
    barEl.inert = Boolean(state.sheet) && !wide();
    stripEl.inert = barEl.inert || 'off' in stripEl.dataset;
    const low = state.sheet && sheetEl.offsetTop + sheetEl.offsetHeight > barEl.offsetTop + barEl.offsetHeight / 2;
    for (const b of barEl.children) b.inert = Boolean(low) && sheetEl.offsetLeft < barEl.offsetLeft + b.offsetLeft + b.offsetWidth / 2;
  };
  new ResizeObserver(cover).observe(sheetEl);
  /** Give the focus to `node`, or to the model if that is no longer there: lost, it would begin again at the top of the page. */
  const hand = (node) => {
    node?.focus({ preventScroll: true });
    if (!node || document.activeElement !== node) (root.querySelector('canvas') ?? slots.more).focus({ preventScroll: true });
  };

  const strips = new Map();
  /** Say something in the strip over the bar, or stop saying it (null). The model makes room for it, but not when a part is hidden: then the view stays. */
  const strip = (kind, content = null) => {
    if (content) strips.set(kind, [content].flat());
    else strips.delete(kind);
    const held = stripEl.contains(document.activeElement) ? document.activeElement : null;
    const now = STRIPS.find((k) => strips.has(k));
    if (now) {
      const nodes = strips.get(now);
      if (nodes.length !== stripEl.childNodes.length || nodes.some((n, i) => n !== stripEl.childNodes[i])) stripEl.replaceChildren(...nodes);
      stripEl.dataset.strip = now;
    }
    stripEl.toggleAttribute('data-off', !now);
    cover();
    if (held && (stripEl.inert || document.activeElement !== held)) hand(stripEl.inert ? null : held);
    const clear = now && now !== 'hidden';
    if (clear === 'clear' in stripEl.dataset) return;
    if (clear) stripEl.dataset.clear = 'bottom';
    else delete stripEl.dataset.clear;
    refit();
  };
  const word = (text, onclick) => el('button', { class: 'ex-word', type: 'button', onclick }, text);

  /** Tell what has changed to those who cannot see it. */
  const say = (text) => {
    liveEl.textContent = '';
    requestAnimationFrame(() => (liveEl.textContent = text));
  };

  // One sheet at a time. "over": it lies over the model for a moment, which stays where it is; otherwise the model moves out of its way.
  // "frame": all that is on show is brought into the room that is left, and when the sheet closes the view is as it was.
  let opener = null; // what had the focus when the sheet opened
  let trail = []; // the sheets a link was tapped in, the last one last: going back leads through them
  let coming = null; // the trail of the sheet that a link is about to open
  let before = null; // the view that comes back then: { target, distance, clear: what the view block took of the room }
  let fitWas = 0; // how far away the whole just fitted before the sheet opened
  let resized = false; // the window has changed its shape since
  const unframe = () => {
    if (!before) return;
    state.goal = { target: before.target, distance: before.distance };
    slots.view.dataset.clear = before.clear;
    before = null;
  };
  /** On a phone a block at the bottom edge that has just changed its height goes there from where its top edge was seen, instead of jumping. */
  const glide = (node, top) => {
    node.gliding?.cancel();
    const from = top - (root.getBoundingClientRect().bottom - node.offsetHeight);
    if (!wide() && !reduced && Math.abs(from) >= 1) node.gliding = node.animate({ transform: [`translateY(${from}px)`, 'none'] }, { duration: SLIDE, easing: EASE });
  };
  const FIELDS = new Set(['part', 'group', 'quiz', 'sports']); // the sheets whose head is a field of color
  const openSheet = (kind, { title, sub, body, foot, over = false, frame = false, fit, hue }) => {
    if (!state.sheet) [fitWas, resized] = [stands ? fitDistance(restSphere, elevationNow()) : 0, false];
    [trail, coming] = [coming ?? [], null];
    if (!frame) unframe();
    else if (stands) before ??= { ...bound(), clear: slots.view.dataset.clear };
    hovered = null; // the row the mouse was on goes
    const { top } = sheetEl.getBoundingClientRect();
    for (const step of [steps.search, steps.pad]) if (step.open()) step.close();
    const active = document.activeElement;
    const byKey = root.contains(active) && active.closest('a, button, input, [tabindex="-1"]'); // not the stage: whoever steers the model by keys goes on doing so
    if (!sheetEl.contains(active)) opener = root.contains(active) ? active : null;
    sheetEl.replaceChildren(
      el('div', { class: 'ex-grab' }),
      el(
        'div',
        { class: 'ex-sheet-head' },
        el('div', {}, el('h2', { id: headingId }, title), sub ? el('p', { class: 'ex-sub' }, sub) : null),
        el('button', { class: 'ex-round', type: 'button', 'aria-label': 'Close', onclick: () => back() }, icon('close')),
      ),
      el('div', { class: 'ex-sheet-body' }, body),
      ...(foot ? [el('div', { class: 'ex-sheet-foot' }, foot)] : []),
    );
    state.sheet = kind;
    root.dataset.sheet = kind;
    sheetEl.dataset.hue = hue ?? hueOf(kind, manifest.id);
    sheetEl.toggleAttribute('data-field', FIELDS.has(kind));
    Object.assign(sheetEl.style, { height: '', maxHeight: '', transitionDuration: '' });
    fit?.();
    if (top < root.clientHeight) glide(sheetEl, top); // seen already
    sheetEl.inert = false;
    cover();
    if (over || (frame && !stands)) delete sheetEl.dataset.clear;
    else sheetEl.dataset.clear = 'bottom right';
    if (byKey) sheetEl.focus({ preventScroll: true });
    refit();
    if (before) state.goal = overview();
    changed();
  };
  const closeSheet = () => {
    hovered = null;
    trail = [];
    const inHand = sheetEl.contains(document.activeElement);
    const stayed = before || !('clear' in sheetEl.dataset); // the view is to be as it was
    if (!wide()) {
      const { top } = sheetEl.getBoundingClientRect();
      Object.assign(sheetEl.style, { height: `${sheetEl.offsetHeight}px`, maxHeight: 'none' }); // it leaves as high as it stood
      if (sheetEl.gliding?.playState === 'running') { // closed on its way: it leaves from where it is
        sheetEl.gliding.cancel();
        Object.assign(sheetEl.style, { transition: 'none', transform: `translateY(${top - (root.getBoundingClientRect().bottom - sheetEl.offsetHeight)}px)` });
        sheetEl.getBoundingClientRect();
        Object.assign(sheetEl.style, { transition: '', transform: '' });
      }
    }
    state.sheet = null;
    delete root.dataset.sheet;
    delete sheetEl.dataset.clear;
    sheetEl.inert = true;
    cover();
    if (inHand) hand(opener);
    unframe();
    refit();
    if (resized && fitWas && stayed && !state.quiet) { // as large a share of the model as before, in the window as it is now
      const { target, distance } = bound();
      state.goal = { target, distance: (distance * fitDistance(restSphere, elevationNow())) / fitWas };
    }
    resized = false;
    changed();
  };
  // On a phone the sheet can be pulled down by its handle or heading to close it.
  const pull = { id: null, y: 0, dy: 0, moves: [] };
  sheetEl.addEventListener('pointerdown', (e) => {
    if (wide() || reduced || !e.target.closest('.ex-grab, .ex-sheet-head') || e.target.closest('button, a')) return;
    const dy = Math.max(0, sheetEl.getBoundingClientRect().top - (root.getBoundingClientRect().bottom - sheetEl.offsetHeight)); // taken hold of while it is on its way: from there
    Object.assign(pull, { id: e.pointerId, y: e.clientY - dy, dy, moves: [] });
    sheetEl.setPointerCapture(e.pointerId);
    sheetEl.gliding?.cancel();
    Object.assign(sheetEl.style, { transition: 'none', transform: `translateY(${dy}px)` });
  });
  sheetEl.addEventListener('pointermove', (e) => {
    if (e.pointerId !== pull.id) return;
    const dy = Math.max(0, e.clientY - pull.y);
    pull.dy = dy;
    pull.moves.push({ t: e.timeStamp, dy });
    sheetEl.style.transform = `translateY(${dy}px)`;
  });
  const drop = (e) => {
    if (e.pointerId !== pull.id) return;
    pull.id = null;
    sheetEl.style.transition = '';
    const last = pull.moves.filter((m) => e.timeStamp - m.t < 80); // held still before it was let go, it has no speed
    const v = last.length > 1 ? (last.at(-1).dy - last[0].dy) / Math.max(1, last.at(-1).t - last[0].t) : 0; // px a ms
    if (e.type === 'pointerup' && (v > 0.5 || (pull.dy > 90 && v > -0.1))) {
      if (v > 0.5) sheetEl.style.transitionDuration = `${Math.round(clamp((2.25 * (sheetEl.offsetHeight - pull.dy)) / v, 180, SLIDE))}ms`; // it goes on as fast as the finger went: 2.25 is how steeply EASE begins
      back();
    }
    sheetEl.style.transform = '';
  };
  sheetEl.addEventListener('pointerup', drop);
  sheetEl.addEventListener('pointercancel', drop);

  /** Going back closes the first of these that is open. Each piece says here how. */
  const shut = { open: () => false, close() {} };
  const steps = {
    search: { ...shut }, pad: { ...shut },
    link: { open: () => trail.length > 0, close: () => retrace(), depth: () => trail.length }, // back to the sheet the link was tapped in
    sports: { ...shut }, sheet: { open: () => Boolean(state.sheet), close: () => back() }, quiz: { ...shut }, apart: { ...shut },
    only: { open: () => !state.quiet && Boolean(state.only?.part || state.only?.title), close: () => alone(null) }, // one part or a word group alone
  };
  const stepBack = (names = stands ? Object.keys(steps) : ['search', 'pad', 'sheet']) => {
    const step = names.map((name) => steps[name]).find((s) => s.open());
    step?.close();
    return Boolean(step);
  };
  /** Close the sheet: from a chosen part back to the lens it was found in, else to the model. The view stays. */
  const back = () => {
    if (state.selected) return select(null);
    state.lens = null;
    closeSheet();
    if (stands) relight();
  };

  /** Follow a link in a sheet: `go` opens another part or group. Going back leads to this sheet again, with what was on show. */
  const leap = async (go) => {
    const body = sheetEl.querySelector('.ex-sheet-body');
    const from = { kind: state.sheet, part: state.selected, on: new Set(state.on), off: new Set(state.off), only: state.only, view: bound(), nodes: [...sheetEl.childNodes], scroll: body.scrollTop, high: sheetEl.style.maxHeight, hue: sheetEl.dataset.hue };
    coming = [...trail, from];
    await go();
    coming = null;
  };
  /** Back to the sheet the last link was tapped in, as it was left. */
  const retrace = () => {
    const from = trail.at(-1);
    const rest = trail.slice(0, -1);
    letGo();
    Object.assign(state, { on: from.on, off: from.off, only: from.only });
    coming = rest;
    const { top } = sheetEl.getBoundingClientRect();
    if (from.part) select(from.part, { focus: false });
    else openSheet(from.kind, { title: '' });
    sheetEl.replaceChildren(...from.nodes);
    sheetEl.style.maxHeight = from.high;
    sheetEl.querySelector('.ex-rest')?.fit?.(); // the window may have another shape by now
    glide(sheetEl, top);
    sheetEl.dataset.hue = from.hue;
    sheetEl.querySelector('.ex-sheet-body').scrollTop = from.scroll;
    refresh();
    state.near = Boolean(from.part);
    refit();
    const { target, distance, azimuth, elevation } = from.view;
    swing({ target, position: sideOf(azimuth, elevation, distance).add(target) });
  };

  // The strip says what has been put away, and brings it back.
  const goneEl = el('b');
  const goneRow = [goneEl, word('Undo', () => undo()), word('Show all', () => showAll())];
  const aloneEl = el('b');
  const aloneRow = [aloneEl, word('Show the rest', () => alone(null))];
  const tellHidden = () => {
    if (state.hidden.size) goneEl.textContent = state.hidden.size > 1 ? `${state.hidden.size} hidden` : `${called(parts.get([...state.hidden][0]))} hidden`;
    strip('hidden', state.hidden.size ? goneRow : null);
    const p = parts.get(state.only?.part);
    const only = p ? lower(called(p)) : state.only?.title;
    if (only) aloneEl.textContent = `Only ${only}`;
    const less = [...state.hidden].some((id) => state.only?.ids.has(id)); // of a group a part has been put away: first that can be undone
    strip('alone', only && !less ? aloneRow : null);
  };
  on('change', tellHidden);
  const hintRow = [el('span', {}), word('OK', () => hint(false))];
  /** The first visit: how one gets about. Gone at the first touch of the model, and for good. */
  const hint = (show) => {
    if (show) hintRow[0].textContent = clicks() ? 'Drag to turn. Scroll to zoom. Click any part.' : 'Drag to turn. Pinch to zoom. Tap any part.';
    if (!show && strips.has('hint')) store.set('hint', true);
    strip('hint', show ? hintRow : null);
  };

  // ---------------------------------------------------------------- what the pieces get
  let stands = false; // the model has arrived
  let eager = null; // the last part chosen before that: { id, how }
  let within = null; // the explorer open over this one: { box, api (null while it loads), part, button, from: where to see this one from again }
  const groupsOf = new Map(); // of the word groups on this page: the ids in each
  const ready = new Promise((done) => on('ready', done));
  /** Called before the model has arrived, it waits for it. */
  const late = (fn) => (...args) => (stands ? fn(...args) : void ready.then(() => fn(...args)));
  const atlas = {
    root, slots, manifest, query, reduced, inside, signal: gone.signal, ready, wide, clicks, on, changed, state,
    page: manifest.id, modelName, parts, systems, systemOf, sourceOf, lenses, doors, home, whole,
    // names
    plain, midway, sideName, whereOf, listed,
    // what is on show
    membersOf, bound: () => bound(), solid: own, eye, solidOn, named, hueFor,
    select: (id, how) => (stands ? select(id, how) : early(id, how)), hide: late(hide), undo: late(undo), showAll: late(showAll), alone: late(alone), isolate: late(isolate),
    system: late(showSystem), toggle: late(toggleSystem), lens: late(showLens), reset: late(resetView),
    // light and names on the model
    paint: late(paint), names: late(showNames), nameOnly: late(nameOnly), hover: (id) => (hovered = id), taps: (fn) => (taps = fn), quiet: late(quiet),
    // the camera
    viewWords: () => viewWords(), look: late(look), uncover: late(uncover), turnTo: late(turnTo), turnBy: late(turnBy), zoom: late(zoom), side,
    goTo: late(({ target, distance, azimuth, elevation }) => swing({ target, position: sideOf(azimuth, elevation, distance).add(target) })), // back to a view that bound() gave
    // the lift
    lost: false, // true once it is clear that the model will not come: then its texts can still be read
    /** While the model is on its way: say that what has been chosen opens then. */
    soon: (name) => !stands && state.sheet !== 'part' && soonEl.replaceChildren(`${name} opens when the model is here.`),
    early: () => (!stands && state.sheet === 'part' ? eager?.id : null), // the part whose sheet is open before the model is here
    stages: () => (stands ? stages : []), wayOf: (p, e) => wayOf(p, e), setExplode: late(setExplode), layOut: late(layOut),
    // where things are on the screen
    free: () => [free.w * view[0], free.h * view[1]], onScreen: (world) => onScreen(world), screenOf: (id) => screenOf(id), pickAt: (x, y) => pickAt(x, y),
    // the frame
    openSheet, closeSheet, glide, leap: (go) => (stands ? leap(go) : go()), strip, word, say, hint, refit, steps, stepBack,
    more: [], // rows for the More sheet: functions that give a row, or null
    address: {}, // more to say in the address: { name: () => value or null }
    // rows that several sheets use
    factRow, pickRow, sourceTile,
    // other models
    enter: late(enter), open: late(open), pageUrl,
    three: {}, // renderer, scene, camera, controls, model, invalidate: there from "ready" on
  };
  slots.reset = barEl.lastChild;
  const way = mountWay(atlas); // gives atlas.link(), and keeps the address and the back button in step
  atlas.still = way.still;
  for (const mount of [mountSystems, mountMore, mountSearch, mountView, mountPart, mountApart, mountQuiz, mountSports]) mount(atlas);
  if (manifest.id && manifest.id !== 'body') slots.search.before(el('button', { class: 'ex-leave', type: 'button', 'aria-label': 'Body', onclick: () => (inside ? inside.leave() : location.assign(pageUrl('body'))) }, icon('back'), el('span', {}, 'Body')));
  if (!store.get('hint')) hint(true);
  tellHidden();
  // Going back works from here on, also while the model is on its way.
  addEventListener('keydown', (e) => e.key === 'Escape' && !root.inert && !within?.api && !stepBack() && (within ? stay() : stands && inside?.leave()), { signal: gone.signal });
  if (!inside) addEventListener('popstate', () => (stands ? goneBack() : way.stepped()), { signal: gone.signal });
  addEventListener('resize', () => !stands && refit(), { signal: gone.signal });
  refit();
  if (!inside && !bare && parts.has(query.get('part'))) early(query.get('part'));

  /** The facts are here before the model: the sheet of a part opens at once, and the part is chosen when the model has come. */
  function early(id, how) {
    if (!parts.has(id)) return state.sheet === 'part' ? closeSheet() : undefined;
    eager = { id, how };
    soonEl.replaceChildren();
    openSheet('part', atlas.partSheet(parts.get(id)));
    say(parts.get(id).name);
  }
  /** Now it is chosen on the model too; its sheet stays as it is, unfolded or scrolled. */
  function catchUp() {
    const [nodes, high, held] = [[...sheetEl.childNodes], sheetEl.style.maxHeight, document.activeElement];
    const { scrollTop } = sheetEl.querySelector('.ex-sheet-body');
    const { top } = sheetEl.getBoundingClientRect();
    select(eager.id, eager.how);
    if (parts.get(eager.id).shows) return; // what makes up a joint is known only now
    const acts = sheetEl.querySelector('.ex-sheet-body > .ex-acts'); // Alone, Hide and Look inside came with the model
    const fresh = sheetEl.style.maxHeight;
    sheetEl.replaceChildren(...nodes);
    sheetEl.style.maxHeight = high && fresh;
    const body = sheetEl.querySelector('.ex-sheet-body');
    if (acts) body.prepend(acts);
    body.scrollTop = scrollTop && scrollTop + (acts ? body.children[1].offsetTop - acts.offsetTop : 0); // what one is reading stays where it is
    glide(sheetEl, top); // not from the height of the fresh sheet
    if (sheetEl.contains(held)) held.focus({ preventScroll: true });
    refit();
  }

  /** Without the model its parts can still be found and read about, and the way to the other models is open. */
  function readOnly() {
    let shows = atlas.early();
    atlas.lost = true;
    strip('hint');
    atlas.leap = (go) => go();
    atlas.select = (id) => {
      if (!parts.has(id)) return;
      shows = id;
      openSheet('part', atlas.partSheet(parts.get(id)));
      say(parts.get(id).name);
    };
    atlas.address.part = () => (state.sheet === 'part' ? shows : null);
    atlas.open = async (page, params) => {
      await way.still();
      location.assign(pageUrl(page, params));
    };
    if (shows) atlas.select(shows); // its sheet again, now without what needs the model
    else if (query.get('part') && !parts.has(query.get('part'))) atlas.astray('part', query.get('part'));
    else if (query.get('group')) atlas.showGroup(query.get('group'));
  }

  // ---------------------------------------------------------------- renderer and scene
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (e) {
    return fail('This browser has 3D graphics (WebGL) switched off, so the model cannot be shown here. ', e);
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = TONE[manifest.toneMapping ?? 'neutral'] ?? THREE.NeutralToneMapping;
  renderer.toneMappingExposure = manifest.exposure ?? 1;
  stageEl.append(renderer.domElement);
  // A phone short of memory, or a driver that starts anew, takes the picture away. Nearly always it comes back within a moment, but then nothing has asked for it to be drawn.
  const tellLost = () => {
    const lost = stands && renderer.getContext().isContextLost();
    if (gone.signal.aborted || lost === 'lost' in root.dataset) return;
    root.toggleAttribute('data-lost', lost);
    lostEl.replaceChildren(...(lost ? ['The picture was lost. It should be back in a moment. ', el('button', { class: 'ex-word', type: 'button', onclick: () => location.reload() }, 'Try again')] : []));
  };
  renderer.domElement.addEventListener('webglcontextlost', tellLost);
  renderer.domElement.addEventListener('webglcontextrestored', () => {
    if (plainRoom) roomLight();
    renderer.shadowMap.needsUpdate = true;
    invalidate();
    tellLost();
  });
  renderer.domElement.setAttribute('role', 'img');
  renderer.domElement.setAttribute('aria-label', `${manifest.title}: a 3D model. The search field finds every part of it.`);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(getComputedStyle(root).getPropertyValue('--bg').trim() || '#121214');
  const camera = new THREE.PerspectiveCamera(inside?.pose().fov ?? manifest.camera?.fov ?? 28, 1, 0.01, 1000);

  // The light picture is as heavy as a small model. It is asked for when the model has come over the line, and is there, on a line that is not slow, before
  // the model is unpacked; else the model stands in the light of a plain room till it comes.
  let plainRoom = false;
  function roomLight() {
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();
    plainRoom = true;
  }
  let light = null;
  const lightUp = () => (light ??= manifest.environment ? new HDRLoader().loadAsync(new URL(manifest.environment, base).href).then((env) => {
    env.mapping = THREE.EquirectangularReflectionMapping;
    scene.environment = env;
    plainRoom = false;
    invalidate();
  }, (e) => console.warn('The environment map failed to load; using the built-in room light.', e)) : Promise.resolve());
  scene.environmentIntensity = manifest.environmentIntensity ?? 1;
  if (manifest.environmentRotation) scene.environmentRotation.y = degToRad(manifest.environmentRotation);
  // An optional sun: a directional light, with shadows if asked for. Azimuth is measured like the camera's,
  // from the front of the model (Blender's -Y) round towards its right (+X); elevation is up from the horizon.
  // With "follow" it is measured from the viewer instead, and there are no shadows.
  let sun = null;
  if (manifest.keyLight) {
    const k = manifest.keyLight;
    sun = new THREE.DirectionalLight(k.color ?? '#ffffff', k.intensity ?? 2);
    sun.layers.enable(1); // it is there in the outline's pass too: a light that comes and goes between two passes makes three.js look up every shader anew
    sun.userData.direction = new THREE.Vector3().setFromSphericalCoords(1, degToRad(90 - (k.elevation ?? 45)), degToRad(k.azimuth ?? 40));
    if (k.shadow && !k.follow) {
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.autoUpdate = false; // redrawn only when parts move
      sun.castShadow = true;
      sun.shadow.mapSize.setScalar(Math.min(k.shadowMap ?? 2048, renderer.capabilities.maxTextureSize));
      sun.shadow.radius = k.softness ?? 2;
      sun.shadow.intensity = typeof k.shadow === 'number' ? k.shadow : 1;
    }
    if (k.follow) scene.add(camera.add(sun, sun.target)); // it goes along with the viewer, like a lamp held over the shoulder
    else scene.add(sun, sun.target);
  }

  // ---------------------------------------------------------------- the model
  const loader = new GLTFLoader();
  const draco = new DRACOLoader().setDecoderPath(DRACO_PATH).preload(); // along with the model, not after it
  loader.setDRACOLoader(draco);
  loader.setMeshoptDecoder(MeshoptDecoder);
  let gltf;
  try {
    gltf = await new Promise((resolve, reject) =>
      loader.load(new URL(manifest.model, base).href, resolve, (e) => {
        const share = e.total ? e.loaded / e.total : null; // not every server says how much there is
        if (share === 1) lightUp();
        loaded(share, `: ${share ? `${Math.round(100 * share)}%` : `${(e.loaded / 1e6).toFixed(1)} MB`}`);
        inside?.progress(share, loadedEl.textContent);
      }, reject),
    );
  } catch (e) {
    renderer.setAnimationLoop(null);
    renderer.dispose();
    renderer.forceContextLoss(); // browsers allow only a few of these at once
    return fail('Could not load this model. ', e);
  }
  draco.dispose(); // the decoder's workers are not needed again
  await Promise.race([lightUp(), new Promise((done) => setTimeout(done, LIGHT_MS))]);
  if (!scene.environment) roomLight();
  const model = gltf.scene;
  scene.add(model);
  model.updateMatrixWorld(true);

  // Which part a node belongs to: the "part" property it was given in Blender, else the node names the
  // manifest lists for a part ("pier-*" matches a prefix), else a node named like the part. Outermost wins.
  const nameOf = (o) => o.userData?.name ?? o.name;
  const matchers = [...parts.values()].flatMap((p) =>
    (p.nodes ?? []).map((n) => (n.endsWith('*') ? { part: p, test: (s) => s.startsWith(n.slice(0, -1)) } : { part: p, test: (s) => s === n })),
  );
  const partFor = (o) => parts.get(o.userData.part) ?? matchers.find((m) => m.test(nameOf(o)))?.part ?? parts.get(nameOf(o));
  const allMeshes = [];
  const unlisted = new Set();
  model.traverse((o) => {
    if (!o.userData.partId) {
      const part = partFor(o);
      if (part) {
        part.objects.push(o);
        o.traverse((c) => (c.userData.partId = part.id));
      } else if (o.userData.part) unlisted.add(o.userData.part);
    }
    if (o.isMesh) allMeshes.push(o);
  });
  for (const mesh of allMeshes) parts.get(mesh.userData.partId)?.meshes.push(mesh);
  // While the parts lie together they keep light from each other: worked into the model ("_near"), let go as they part.
  // What lies "within" others, such as the back of an eye behind its pupil, stays dark until one of those leaves it.
  const parted = allMeshes.length && allMeshes.every((mesh) => mesh.geometry.attributes._near) ? { value: 0 } : null;
  const lightOf = new Map();
  for (const p of parts.values()) {
    if (!parted || !p.within) continue;
    p.parted = { value: 0 };
    for (const mesh of p.meshes) lightOf.set((mesh.material = mesh.material.clone()), p.parted);
  }
  if (manifest.tissue) for (const material of new Set(allMeshes.map((mesh) => mesh.material))) tissue(material, manifest.tissue, lightOf.get(material) ?? parted);
  for (const mesh of allMeshes) {
    mesh.userData.orig = mesh.material;
    mesh.userData.clear = mesh.material.transparent === true;
    mesh.raycast = raycast;
  }
  for (const p of parts.values()) p.clear = p.meshes.length > 0 && p.meshes.every((mesh) => mesh.userData.clear);
  const pickable = allMeshes.filter((m) => m.userData.partId);
  // A point is a part without a shape: a joint, a landmark on a bone, or a space between parts. It is a spot of the part it is "on", and moves with it.
  for (const p of parts.values()) {
    const mesh = p.point && parts.get(p.on)?.meshes[0];
    if (mesh) p.spot = { mesh, local: mesh.worldToLocal(fromBlender(p.point)), world: new THREE.Vector3(), far: 0 };
  }
  const missing = [...parts.values()].filter((p) => !p.objects.length && !p.spot).map((p) => p.id);
  if (missing.length) console.warn(`Parts in the manifest with nothing in the model: ${missing.join(', ')}`);
  if (unlisted.size) console.warn(`Parts in the model that the manifest does not describe: ${[...unlisted].join(', ')}`);

  // Fine branches come in a file of their own, once the page stands, and show with their system or their own part (threads.js).
  const fine = [];
  let fineLate = Boolean(manifest.threads);
  const growThreads = async () => {
    const file = await loader.loadAsync(new URL(manifest.threads.file, base).href);
    file.scene.updateMatrixWorld(true);
    file.scene.traverse((o) => {
      const p = o.isLineSegments && parts.get(o.userData.part);
      if (!p?.meshes.length) return;
      const own = { cover: { value: 0 }, chosen: { value: 0 }, dim: p.dim, accent: { value: accent } };
      const mesh = threads(o, p.meshes[0].userData.orig, own);
      Object.assign(mesh.userData, { part: p, own, inner: o.userData.inner });
      fine.push(mesh);
    });
    if (fine.length) model.add(...fine);
  };

  const boxOf = (objects) => {
    const box = new THREE.Box3();
    for (const o of objects) box.expandByObject(o);
    return box;
  };
  const sphereOf = (objects) => boxOf(objects).getBoundingSphere(new THREE.Sphere());
  /** Where a part is, as a ball around it; for a point, the spot itself. */
  const placeOf = (p) => (p.spot ? new THREE.Sphere(p.spot.mesh.localToWorld(p.spot.local.clone()), 0) : sphereOf(p.objects));
  /**
   * The room some meshes take up about their middle, vertex by vertex: the smallest ball there (radius), and
   * their outline as they turn about the upright axis: how far out they reach (reach) at each of a number of
   * heights between -h and h. The outline fits a standing figure much better than the ball does.
   */
  const roomOf = (meshes) => {
    if (!meshes.length) return restSphere; // every part has been put away
    const box = boxOf(meshes);
    const center = box.getCenter(new THREE.Vector3());
    const v = new THREE.Vector3();
    const h = (box.max.y - box.min.y) / 2;
    const reach = new Array(HEIGHTS).fill(0);
    const step = Math.ceil(meshes.reduce((n, mesh) => n + mesh.geometry.attributes.position.count, 0) / MEASURED);
    let far = 0;
    for (const mesh of meshes) {
      const at = mesh.geometry.attributes.position;
      for (let i = 0; i < at.count; i += step) {
        v.fromBufferAttribute(at, i).applyMatrix4(mesh.matrixWorld).sub(center);
        far = Math.max(far, v.lengthSq());
        const level = clamp(Math.floor((v.y / h + 1) * 0.5 * HEIGHTS), 0, HEIGHTS - 1) || 0;
        reach[level] = Math.max(reach[level], v.x * v.x + v.z * v.z);
      }
    }
    return { center, radius: Math.sqrt(far), h, reach: reach.map(Math.sqrt) };
  };
  /** The meshes that take up room: not those of a group that has cleared away, unless that leaves none. */
  const standing = (meshes) => {
    const left = meshes.filter((mesh) => {
      const p = parts.get(mesh.userData.partId);
      return !(p?.cleared >= 1);
    });
    return left.length ? left : meshes;
  };
  const wholeSphere = () => roomOf(standing(allMeshes));
  const restSphere = wholeSphere();
  const size = boxOf([model]).getSize(new THREE.Vector3());

  // Where each piece goes when the model is lifted apart: its own vector (from the manifest, or the
  // "explode" property set in Blender), otherwise its level times a step straight up.
  const liftStep = (manifest.liftStep ?? 0.3) * (size.y || restSphere.radius);
  const explodeScale = manifest.explodeScale ?? 1;
  const broad = stageEl.clientWidth > 1.2 * stageEl.clientHeight; // room to lay the pieces out sideways
  let stages = [];
  let span = 1; // of one stage
  let stageOf = new Map();
  let spheres = [restSphere];
  let widest = restSphere.radius;
  let outermost = restSphere.radius;
  let liftMs = STAGE_MS;
  let laid = null; // the plan the model is laid out by, if it is not the manifest's
  /**
   * Work out the lift. Without a plan it is the one the manifest describes. A plan is another way to take the whole apart, all in
   * one stage: { offset: (part) => THREE.Vector3 in metres and three.js axes, or null to stay; ms: how long it takes; room: (e) => the room it takes
   * then, { center, radius, h, flat: [half its width, half its depth] }, or null to have it measured; kin: (part) => the parts that light up together }.
   * To be laid out while the model is whole.
   */
  function layOut(plan = null) {
    const movingLevels = new Set();
    liftMs = plan?.ms ?? STAGE_MS;
    laid = plan;
    for (const p of parts.values()) {
      p.level = plan ? 0 : (groupOf.get(p.group)?.index ?? 0);
      const { appears, fade } = groupOf.get(p.group) ?? {};
      p.comes = Boolean(appears); // it is not there before its stage, or before that of the group named here, such as an enlarged detail
      p.birth = groupOf.get(appears)?.index ?? p.level; // the stage in which it comes
      p.fades = appears === true || Boolean(fade); // it comes or clears away where it is, instead of moving
      p.lift = 0; // how far its stage has come; p.cleared, how far it has cleared away
      p.carrier = parts.get(p.rides); // the part it lies in: it goes along with that one, and on by itself when its own stage comes
      if (p.fades) movingLevels.add(p.level);
      p.moves = p.objects.map((o) => {
        const own = plan ? null : p.fades ? [0, 0, 0] : ((broad ? p.explodeWide : null) ?? p.explode ?? o.userData.explode);
        const offset = plan ? (plan.offset(p) ?? new THREE.Vector3()) : Array.isArray(own) ? fromBlender(own).multiplyScalar(explodeScale) : new THREE.Vector3(0, p.level * liftStep, 0);
        if (offset.length() > restSphere.radius * 1e-4) movingLevels.add(p.level);
        const rest = o.position.clone();
        const [axis, degrees, hinge] = p.turn ?? []; // it swings on a hinge while it goes, like the cover of a book
        const swings = p.turn && { axis: fromBlender(axis).normalize(), angle: degToRad(degrees), hinge: fromBlender(hinge) };
        const [along, left, foot] = p.squeeze ?? []; // it shortens while it goes, like a spring: the axis, the share of its length that is left, the point that stays
        const shrinks = p.squeeze && { by: new THREE.Vector3(...fromBlender(along).normalize().toArray().map((x) => Math.abs(x) * (left - 1))), foot: fromBlender(foot), size: o.scale.clone() };
        return { o, rest, still: o.quaternion.clone(), away: o.parent.worldToLocal(o.parent.localToWorld(rest.clone()).add(offset)), swings, shrinks };
      });
    }
    // The lift plays in stages, one for each group that moves, starting with the last group listed (the top,
    // or the outside). One stage at a time: wherever the slider stops between two stages, everything so far
    // is fully out and nothing else has stirred.
    stages = [...movingLevels].sort((a, b) => b - a).map((level) => ({ level, name: plan ? '' : (groups[level]?.name ?? ''), view: plan ? null : groups[level]?.view }));
    span = 1 / Math.max(stages.length, 1);
    stages.forEach((s, k) => {
      s.from = k * span;
      s.to = k === stages.length - 1 ? 1 : s.from + span;
    });
    stageOf = new Map(stages.map((s) => [s.level, s]));
    // The room the model needs is measured halfway through each stage and at its end, where the lift comes to rest.
    spheres = [restSphere];
    for (let i = 1, n = 2 * Math.max(stages.length, 1); i <= n; i++) {
      placeParts(i / n);
      spheres.push(wholeSphere());
    }
    widest = Math.max(...spheres.map((sphere) => sphere.radius));
    outermost = Math.max(...spheres.map((sphere) => sphere.radius + sphere.center.distanceTo(restSphere.center)));
    placeParts(0);
    if (stands) {
      setLimits();
      changed();
    }
  }
  /** Which stage the lift is in at e: the first one not yet all the way out. -1 when nothing is lifted. */
  const stageAt = (e) => (e > 0 ? stages.findIndex((s) => s.to >= e - 1e-3) : -1);
  /** How far a part has come out in its own stage, and how far it has cleared away. */
  const wayOf = (p, e) => {
    const through = (stage, share = 1) => (stage ? smoothstep(e, stage.from, share < 1 ? stage.from + share * span : stage.to) : 0);
    const own = stageOf.get(p.level);
    const local = through(own);
    const heir = stageOf.get(groupOf.get(groupOf.get(p.group)?.clears)?.index); // the stage of the group it makes way for
    return [local, Math.max(p.comes ? 1 - through(stageOf.get(p.birth), 2 * DISSOLVE) : p.fades && own ? smoothstep(e, own.to - DISSOLVE * span, own.to) : 0, through(heir, DISSOLVE))];
  };
  const placeParts = (e) => {
    for (const p of parts.values()) {
      const [local, cleared] = wayOf(p, e);
      p.lift = local;
      p.cleared = cleared;
      for (const m of p.moves) {
        m.o.position.lerpVectors(m.rest, m.away, local);
        m.o.quaternion.copy(m.still);
        if (m.shrinks) {
          const { by, foot, size } = m.shrinks;
          const step = by.clone().multiplyScalar(local);
          m.o.scale.copy(size).multiply(step.clone().addScalar(1));
          m.o.position.add(m.rest.clone().sub(foot).multiply(step));
        }
        if (!m.swings) continue;
        const { axis, angle, hinge } = m.swings;
        const turn = new THREE.Quaternion().setFromAxisAngle(axis, angle * local);
        m.o.quaternion.premultiply(turn);
        const arm = m.rest.clone().sub(hinge);
        m.o.position.sub(arm).add(arm.applyQuaternion(turn));
      }
    }
    for (const p of parts.values()) {
      if (!p.carrier) continue;
      const { o, rest, still } = p.carrier.moves[0];
      const spun = o.quaternion.clone().multiply(still.clone().invert());
      for (const m of p.moves) {
        m.o.position.sub(rest).applyQuaternion(spun).add(o.position);
        m.o.quaternion.premultiply(spun);
      }
    }
    model.updateMatrixWorld(true);
    renderer.shadowMap.needsUpdate = true;
  };
  const fading = groups.some((g) => g.fade || g.appears || g.clears);
  layOut();

  if (sun && sun.parent === camera) sun.position.copy(sun.userData.direction);
  else if (sun) {
    // Stand the sun off the model and, for shadows, make its view just hold the model at its most spread out.
    const reach = Math.max(spheres.at(-1).radius + spheres.at(-1).center.distanceTo(restSphere.center), restSphere.radius);
    sun.target.position.copy(restSphere.center);
    sun.position.copy(restSphere.center).addScaledVector(sun.userData.direction, reach * 3);
    if (sun.castShadow) {
      const cam = sun.shadow.camera;
      cam.left = cam.bottom = -reach;
      cam.right = cam.top = reach;
      cam.near = reach * 1.5;
      cam.far = reach * 4.5;
      cam.updateProjectionMatrix();
      const texel = (2 * reach) / sun.shadow.mapSize.x;
      sun.shadow.normalBias = texel * 1.5;
      sun.shadow.bias = -0.0002;
      for (const mesh of allMeshes) {
        mesh.castShadow = mesh.userData.castShadow !== false;
        mesh.receiveShadow = true;
      }
      renderer.shadowMap.needsUpdate = true;
    }
  }

  // ---------------------------------------------------------------- camera
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = GLIDE;
  controls.rotateSpeed = 0.85;
  controls.zoomSpeed = 0.9;
  controls.zoomToCursor = true;
  controls.autoRotate = !reduced && !inside && manifest.autoRotate !== false && !query.has('still');
  controls.autoRotateSpeed = 0.45;
  if (manifest.ground) controls.maxPolarAngle = degToRad(88);

  const smallestPart = Math.min(restSphere.radius, ...[...parts.values()].filter((p) => p.objects.length).map((p) => sphereOf(p.objects).radius));
  /** How far back the camera must be, looking from this high up, for a room to fit the clear part of the view. */
  const fitDistance = ({ radius, h, reach, between, flat }, elevation = 0) => {
    if (between) {
      const [a, b, k] = between;
      return fitDistance(a, elevation) * (1 - k) + fitDistance(b, elevation) * k;
    }
    const t = Math.tan(degToRad(camera.fov) / 2);
    const high = t * free.h;
    const wide = Math.atan(t * camera.aspect * free.w);
    if (flat) return Math.max(h / high, flat[0] / Math.tan(wide)) * 1.04 + flat[1]; // laid out to face the viewer, it does not turn
    const ball = radius / Math.sin(Math.min(Math.atan(high), wide));
    if (!reach) return ball * 1.04;
    const [c, s] = [Math.cos(elevation), Math.sin(elevation)];
    let turning = 0;
    reach.forEach((r, i) => {
      const y = i < HEIGHTS / 2 ? (2 * i / HEIGHTS - 1) * h : (2 * (i + 1) / HEIGHTS - 1) * h; // the outer edge of the level
      const [near, away] = [Math.abs(y * c - r * s) / high + r * c + y * s, Math.abs(y * c + r * s) / high - r * c + y * s];
      turning = Math.max(turning, near, away, r / Math.sin(wide) + y * s);
    });
    return Math.min(ball, turning) * 1.04;
  };
  /** How high the camera stands now, as an angle above the horizon. */
  const elevationNow = () => Math.asin(clamp((camera.position.y - controls.target.y) / Math.max(camera.position.distanceTo(controls.target), 1e-9), -1, 1));
  const setLimits = () => {
    // Far enough to hold the lifted-apart model in the least room it will ever have: beside or above an open sheet.
    const t = Math.tan(degToRad(camera.fov) / 2);
    const least = Math.min(Math.atan(t * (wide() ? 1 - 132 / view[1] : 0.36 - 68 / view[1])), Math.atan(t * camera.aspect * (wide() ? Math.max(0.4, 1 - 672 / view[0]) : 1)));
    const far = (widest / Math.sin(least)) * 1.04;
    // Close enough to see the smallest part properly, however large the whole is.
    controls.minDistance = clamp(smallestPart * 1.5, restSphere.radius * 0.02, restSphere.radius * 0.3);
    controls.maxDistance = far * 1.25;
    controls.cursor.copy(restSphere.center);
    controls.maxTargetRadius = widest * 1.5;
    camera.near = controls.minDistance / 10;
    camera.far = far * 3;
    camera.updateProjectionMatrix();
  };

  // ---------------------------------------------------------------- state and animation
  let turning = 0; // counts the camera's swings; the last one that has ended is "landed"
  let landed = 0;
  const sphereAt = (e) => {
    const x = clamp(e, 0, 1) * (spheres.length - 1);
    const i = Math.min(Math.floor(x), spheres.length - 2);
    const [a, b, k] = [spheres[i], spheres[i + 1], x - i];
    return { center: a.center.clone().lerp(b.center, k), radius: a.radius + (b.radius - a.radius) * k, between: [a, b, k] };
  };
  /** The room taken up by what is on show, the system in view if there is one, else everything: where the lift is going, or at `e` on its way. */
  const roomNow = (e = state.explode) => {
    const set = e > 0 && laid?.room?.(e);
    if (set) return set;
    const all = named() === whole && !state.only && !state.hidden.size;
    const at = stageAt(e);
    const stop = all && at === stageAt(state.explode) && at + 1 !== atlas.liftTo && stages[at]?.to - e < 1e-3 && stages[at]; // between two stops, and where the button leads, all that lies there counts
    const on = stop && stop.view?.on?.some((id) => parts.get(id)?.level === stop.level) && stop.view.on; // else the parts this stop is about, if its group names them; not if what has just come off is none of them: called "Atria", a stop has to show them
    if (all && !on) return sphereAt(e);
    placeParts(e);
    const room = roomOf(standing((on ? on.map((id) => parts.get(id)) : [...parts.values()].filter((p) => shown(p) && !isScenery(p))).flatMap((p) => p.meshes)));
    placeParts(state.e);
    return room;
  };
  /** Would a room, seen from this far, reach under the view block? It turns about its middle, so its widest side counts. */
  const reachesBlock = (room, distance, elevation) => {
    if (room.between) {
      const [a, b, k] = room.between;
      return (k < 1 && reachesBlock(a, distance, elevation)) || (k > 0 && reachesBlock(b, distance, elevation));
    }
    const { offsetLeft: left, offsetTop: top, offsetHeight: high } = slots.view;
    const px = view[1] / 2 / Math.tan(degToRad(camera.fov) / 2) / distance; // of one metre
    const [x, y] = [view[0] / 2 - state.shiftGoal.x, view[1] / 2 - state.shiftGoal.y];
    const dip = Math.sin(Math.abs(elevation)) / 2; // seen from above, the near side stands lower
    const over = (r, low, up) => x + r * px > left - GAP[0] && y - (low - r * dip) * px > top && y - up * px < top + high;
    if (room.flat) return over(room.flat[0], (room.corner ?? 0) - room.h, room.h);
    if (!room.reach) return over(room.radius, -room.radius, room.radius);
    return room.reach.some((r, i) => r && over(r, (2 * i / HEIGHTS - 1) * room.h, (2 * (i + 1) / HEIGHTS - 1) * room.h));
  };
  /** Before a room is framed. On a phone it stays clear of the view block: where it would reach under it, it goes beside or above it, whichever leaves it larger. */
  const makeRoom = (room, elevation) => {
    state.near = false;
    const block = slots.view;
    const distances = ['-', 'right', 'bottom'].map((edge) => {
      block.dataset.clear = `${edge} -`;
      refit();
      return edge === '-' && block.offsetHeight && !wide() && reachesBlock(room, fitDistance(room, elevation), elevation) ? Infinity : fitDistance(room, elevation);
    });
    const best = distances.indexOf(Math.min(...distances));
    block.dataset.clear = `${['-', 'right', 'bottom'][best]} -`;
    refit();
  };
  const goalFor = (room) => ({ target: room.center, distance: fitDistance(room, elevationNow()) });
  const overview = () => {
    const room = roomNow();
    makeRoom(room, elevationNow());
    return goalFor(room);
  };

  const isScenery = (p) => !own(p) && !litParts()?.has(p.id);
  /** While lifted apart: the side of the last stage so far that has parts on show. A system whose own stage names none is seen from the side all pieces are laid out for. */
  const sideApart = () => {
    const last = stages.slice(0, stageAt(state.explode) + 1).findLast((s) => [...parts.values()].some((p) => p.level === s.level && own(p)));
    return last?.view ?? (state.on.has(whole) ? null : manifest.apartView);
  };
  const showsFine = () => state.on.has(manifest.threads?.system) && !(laid && state.explode); // the threads stay where they are, so they are not there while the rest is laid out
  // What lies on a part or in it goes along with it, unless the chosen one lies in there too.
  const lensGlass = (p) => Boolean((state.selected ? parts.get(state.selected)?.view : state.lens?.option)?.through?.some((x) => x === p.id || p.own.includes(x))); // what the view of the chosen part, or an option of a lens, looks through
  const isGlass = (p, lit = litParts()) => Boolean(p) && !lit?.has(p.id) && (lensGlass(p) || front.has(p.on ?? p.id) || !own(p) || (Boolean(p.carrier) && front.has(p.carrier.id) && parts.get(state.selected)?.carrier !== p.carrier));

  // A selection dims everything else and draws an outline round the chosen parts; a system that is not on
  // show dissolves. For both, each part has a twin of its material that draws the same picture darker, by an
  // amount worked into its shader just before the colour is written (base colour, reflections and glow all go
  // down together), and leaves out a growing share of its pixels. (Turning down a material's own colour or
  // envMapIntensity does not dim it: three.js r188 ignores the latter under scene.environment.)
  const twins = new Map();
  const twinOf = (mat, p) => {
    const key = `${mat.uuid} ${p?.id}`;
    let t = twins.get(key);
    if (!t) {
      t = mat.clone();
      Object.assign(t, { onBeforeCompile: mat.onBeforeCompile, customProgramCacheKey: mat.customProgramCacheKey }); // clone() leaves these behind
      amend(t, 'twin', (shader) => {
        shader.uniforms.exDim = p?.dim ?? sceneryDim;
        shader.uniforms.exCover = p?.cover ?? { value: 1 };
        shader.uniforms.exWash = p?.wash ?? { value: new THREE.Vector4() };
        shader.uniforms.exGlow = p?.glow ?? { value: 0 };
        shader.uniforms.exAccent = { value: accent };
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nuniform float exDim;\nuniform float exCover;\nuniform vec4 exWash;\nuniform float exGlow;\nuniform vec3 exAccent;')
          .replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\nif (exCover < fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715))))) discard;')
          .replace('#include <opaque_fragment>', `outgoingLight = (exWash.a < 0.0 ? outgoingLight * mix(vec3(1.0), exWash.rgb, -exWash.a) : mix(outgoingLight, exWash.rgb * pow(min(dot(outgoingLight, vec3(0.2126, 0.7152, 0.0722)), 1.0), 0.6 / max(exWash.a, 1.0)), min(exWash.a, 1.0))) * exDim;\noutgoingLight = mix(outgoingLight, exAccent * (${GLOW.base.toFixed(3)} + ${GLOW.light.toFixed(3)} * max(outgoingLight.r, max(outgoingLight.g, outgoingLight.b))), exGlow * ${GLOW.tint.toFixed(3)});\n#include <opaque_fragment>`);
      });
      twins.set(key, t);
    }
    return t;
  };
  const twinsOf = (mesh) => {
    const p = parts.get(mesh.userData.partId);
    return Array.isArray(mesh.userData.orig) ? mesh.userData.orig.map((m) => twinOf(m, p)) : twinOf(mesh.userData.orig, p);
  };
  const sceneryDim = { value: 1 };
  const dimmed = { id: 'dimmed', dim: sceneryDim, cover: { value: 1 }, wash: { value: new THREE.Vector4(0, 0, 0, 0) }, glow: { value: 0 } }; // stands for every part that is only darkened: they share one material
  const glass = new THREE.ShaderMaterial({
    uniforms: { color: { value: new THREE.Color(manifest.ghostColor ?? '#9cc3d8').convertLinearToSRGB() }, strength: { value: 0 } },
    vertexShader: 'varying vec3 n; varying vec3 v; void main() { vec4 p = modelViewMatrix * vec4(position, 1.0); n = normalMatrix * normal; v = -p.xyz; gl_Position = projectionMatrix * p; }',
    fragmentShader: 'uniform vec3 color; uniform float strength; varying vec3 n; varying vec3 v; void main() { gl_FragColor = vec4(color, strength * pow(1.0 - abs(dot(normalize(n), normalize(v))), 2.4)); }',
    transparent: true,
    depthWrite: false,
  });
  const glassOf = (p) => (p.shell ??= glass.clone()); // its own copy, for its own strength
  /** The parts to keep lit: the selected one (for a joint its bones and ligaments, for a space what it holds, for a landmark the bone it is on), else the painted ones, else whatever the open lens option covers. */
  const litParts = () => {
    const p = parts.get(state.selected);
    if (p?.lights) return state.only ? p.about : p.lights; // shown by itself, a space needs its borders
    if (p) return new Set((p.spot ? parts.get(p.on) : p).kin.map((q) => q.id));
    if (state.paint) return new Set(state.paint.keys());
    return state.lens?.option ? new Set(state.lens.option.parts ?? []) : null;
  };
  let lit = null; // the last set of lit parts: it stays outlined while the dimming eases away
  let wash = null; // the colour a lens option gives its parts, such as red and blue for the blood, if it has one
  let tinted = false; // that colour is the surface's own, lighter or darker than the model's, instead of a light on it
  let painted = null; // the last paint, kept like the light
  const hue = { value: accent.clone().convertLinearToSRGB() }; // of the outline
  /** Give every mesh the material its state calls for. Its own material is used whenever nothing is being done to it. */
  const dress = () => {
    const down = 1 - DIM * state.dim;
    const chosen = litParts();
    const bare = ![...parts.values()].some((p) => p.meshes.length && !p.ghost && own(p) && p.cleared < 1);
    const tints = state.on.size === 1 && !state.only && !painted && !wash ? systemOf.get([...state.on][0])?.tints : null; // the colors by which a layer shown by itself tells its parts apart
    for (const p of parts.values()) {
      const color = TONES[painted?.get(p.id)] ?? (lit?.has(p.id) ? wash : null);
      p.dim.value = (lit?.has(p.id) ? 1 : down) * (1 + ((laid?.bright ?? 1) - 1) * state.e);
      p.wash.value.set(...(color ?? accent).toArray(), color ? (color === TONES.rest ? 1 : color === TONES.lit ? 2 : tinted && color === wash ? -1 : 0.7) * state.dim : 0); // gray leaves nothing of a part's own color, nor does 2, which is brighter where the part is dark; below 0 it is a factor
      if (tints?.[p.id]) p.wash.value.set(...new THREE.Color(tints[p.id]).toArray(), 0.55);
      // Turning to glass, a part first dissolves and then its rim lights up.
      // What has cleared away comes back when it is chosen (and then hides what lies in it), or when nothing else is on show.
      // Not the pieces of a cut part that is still in one: they have yet to come.
      const early = p.comes && mainOf(p) !== p && mainOf(p).cleared < 1;
      const cleared = chosen?.has(p.carrier?.id) ? 1 : !early && (chosen?.has(p.id) || bare) ? 0 : p.cleared;
      p.cover.value = p.seen * clamp(1 - 2 * p.glass, 0, 1) * (1 - cleared);
      if (p.glass > 0.5) glassOf(p).uniforms.strength.value = (p.ghost ? 0.6 : front.has(p.id) ? 0.42 : state.only ? 0.6 : 0.3) * (2 * p.glass - 1) * p.seen * (1 - 0.5 * state.dim) * (1 + p.glow.value);
    }
    sceneryDim.value = down;
    // Light gets in as soon as something has moved out of the way, turned to glass to show what lies behind it, or left the picture.
    if (parted) {
      const gone = (p) => (own(p) ? Math.max(p.clear ? 0 : p.glass, p.comes ? 0 : p.cleared) : p.atHome - p.seen); // clear stuff never kept it out
      const moved = (p) => p.moves[0].o.position.clone().sub(p.moves[0].rest);
      parted.value = Math.max(smoothstep(state.e, 0, span / 3), ...[...parts.values()].map(gone));
      for (const p of parts.values()) {
        if (p.parted) p.parted.value = Math.max(...p.within.map((id) => Math.max(gone(parts.get(id)), smoothstep(moved(p).distanceTo(moved(parts.get(id))), 0, restSphere.radius / 4))));
      }
    }
    for (const mesh of allMeshes) {
      const p = parts.get(mesh.userData.partId);
      const on = !lit || lit.has(p?.id);
      const orig = mesh.userData.orig;
      const plain = (on || state.dim === 0) && (!p || (p.dim.value <= 1 && p.cover.value === 1 && p.wash.value.w === 0 && p.glow.value === 0));
      mesh.visible = !p || (p.seen > 0 && (p.cover.value > 0 || p.glass > 0.5));
      mesh.material = p?.glass > 0.5 ? glassOf(p) : plain ? orig : p && !Array.isArray(orig) && p.dim.value === down && p.cover.value === 1 && p.wash.value.w === 0 && p.glow.value === 0 ? twinOf(orig, dimmed) : twinsOf(mesh);
      mesh.layers.set(0);
      if (((lit && on && state.dim > 0) || p?.glow.value > 0) && (!p?.unlined || (state.lens?.option && !state.lens.option.through))) mesh.layers.enable(1); // layer 1 is what the outline is drawn from; round every twig of a chosen tree it would hide the tree, but in a lens it is what shows through
    }
    for (const mesh of fine) {
      const { part: p, own } = mesh.userData;
      own.accent.value = TONES[painted?.get(p.id)] ?? accent;
      own.chosen.value = Math.max(lit?.has(p.id) ? 0.75 * state.dim : 0, 0.6 * p.glow.value);
      own.cover.value = p.cover.value * Math.max(state.fine, own.chosen.value);
      mesh.visible = own.cover.value > 0;
    }
    invalidate();
  };
  const relight = () => {
    if (litParts()) {
      lit = litParts();
      painted = state.paint;
      const { lens, option } = state.lens ?? {};
      wash = !state.selected && option?.color ? new THREE.Color(option.color) : null;
      const own = lens?.options.find((o) => o.id === lens.tone)?.color; // the option that is the model as it is
      tinted = Boolean(wash && own);
      hue.value.copy((!tinted && wash) || accent).convertLinearToSRGB();
      if (tinted) wash = new THREE.Color(...wash.toArray().map((x, i) => x / new THREE.Color(own).toArray()[i]));
    }
    dress();
  };

  for (const p of parts.values()) {
    p.seen = shown(p) ? 1 : 0;
    p.glass = isGlass(p) ? 1 : 0;
  }
  dress();

  // The outline: the lit parts drawn flat into a mask (through whatever stands in front, so a hidden part
  // still shows where it is), then the mask's edge laid over the picture in the accent colour. The mask's
  // red holds what is chosen, its green what is under the mouse, its blue what is painted as wrong.
  const mask = new THREE.WebGLRenderTarget(1, 1, { samples: 4, depthBuffer: false });
  const maskMaterial = new THREE.ShaderMaterial({
    uniforms: { paint: { value: new THREE.Vector3() } },
    vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform vec3 paint; void main() { gl_FragColor = vec4(paint, 1.0); }',
    side: THREE.DoubleSide,
    depthTest: false,
    depthWrite: false,
    blending: THREE.CustomBlending,
    blendEquation: THREE.MaxEquation,
  });
  maskMaterial.onBeforeRender = (r, s, c, g, mesh) => {
    const p = parts.get(mesh.userData.partId);
    const tone = painted?.get(p?.id);
    maskMaterial.uniforms.paint.value.set(lit && (!p || lit.has(p.id)) && (!tone || tone === 'right') ? 1 : 0, p?.glow.value ?? 0, tone === 'wrong' ? 1 : 0);
    maskMaterial.uniformsNeedUpdate = true;
  };
  const edge = new THREE.Mesh(
    new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)),
    new THREE.ShaderMaterial({
      uniforms: { mask: { value: mask.texture }, step: { value: new THREE.Vector2() }, color: hue, second: { value: TONES.wrong.clone().convertLinearToSRGB() }, strength: { value: 0 } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: `
        uniform sampler2D mask; uniform vec2 step; uniform vec3 color; uniform vec3 second; uniform float strength; varying vec2 vUv;
        void main() {
          vec3 inside = texture2D(mask, vUv).rgb;
          vec3 around = vec3(0.0);
          for (int i = 0; i < 16; i++) {
            float a = float(i) * 0.3926991;
            vec2 d = vec2(cos(a), sin(a)) * step;
            around = max(around, max(texture2D(mask, vUv + d).rgb, texture2D(mask, vUv + d * 0.5).rgb));
          }
          vec3 rim = clamp(around - inside, 0.0, 1.0) * vec3(strength, ${GLOW.edge}, strength);
          float good = max(rim.x, rim.y);
          gl_FragColor = vec4(rim.z > good ? second : color, max(good, rim.z));
        }`,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    }),
  );
  edge.frustumCulled = false;
  const flat = new THREE.Camera();
  const drawOutline = () => {
    const background = scene.background;
    scene.background = null;
    scene.overrideMaterial = maskMaterial;
    camera.layers.set(1);
    renderer.setRenderTarget(mask);
    renderer.setClearColor(0x000000, 1);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.setClearColor(0x000000, 0); // a scene without a background, as on the home page, lets through what lies behind it
    renderer.setRenderTarget(null);
    camera.layers.set(0);
    scene.overrideMaterial = null;
    scene.background = background;
    edge.material.uniforms.strength.value = state.dim;
    const auto = renderer.autoClear;
    renderer.autoClear = false;
    renderer.render(edge, flat);
    renderer.autoClear = auto;
  };

  // Names pinned to parts, as on a map: the parts the manifest marks come first, in its order, and the rest
  // get theirs as the viewer comes close enough for them to be large on screen. A name sits on a spot of its
  // own part that is in plain view, on the side facing the viewer, clear of the names already placed. It is
  // left out when no such spot turns up in a few tries or when the screen has its fill. Where they go is
  // worked out when the view comes to rest; while it moves they are out of sight.
  /** Some points of a part's surface, spread over its vertices. */
  const spotsOf = (meshes, most) => {
    const step = Math.max(1, Math.ceil(meshes.reduce((n, m) => n + m.geometry.attributes.position.count, 0) / most));
    return meshes.flatMap((mesh) => {
      const at = mesh.geometry.attributes.position;
      return Array.from({ length: Math.ceil(at.count / step) }, (_, i) => ({ mesh, local: new THREE.Vector3().fromBufferAttribute(at, i * step), world: new THREE.Vector3(), far: 0 }));
    });
  };
  /** `most` spots spread evenly over the surface, however unevenly its points lie. */
  const spotsOver = (meshes, most) => {
    const tri = new THREE.Triangle();
    const tiles = meshes.flatMap((mesh) => {
      const { index, attributes } = mesh.geometry;
      return Array.from({ length: (index ?? attributes.position).count / 3 }, (_, t) => ({ mesh, at: [0, 1, 2].map((k) => (index ? index.getX(3 * t + k) : 3 * t + k)) }));
    });
    const corners = ({ mesh, at }) => tri.setFromAttributeAndIndices(mesh.geometry.attributes.position, ...at);
    let sum = 0;
    const upTo = tiles.map((tile) => (sum += corners(tile).getArea()));
    let t = 0;
    return Array.from({ length: most }, (_, i) => {
      while (upTo[t] < ((i + 0.5) / most) * sum) t++;
      let [u, w] = [(0.5 + i * 0.7548776662) % 1, (0.5 + i * 0.569840291) % 1]; // a different place in every triangle
      if (u + w > 1) [u, w] = [1 - u, 1 - w];
      corners(tiles[t]);
      const local = tri.a.clone().multiplyScalar(1 - u - w).addScaledVector(tri.b, u).addScaledVector(tri.c, w);
      return { mesh: tiles[t].mesh, local, world: new THREE.Vector3(), far: 0 };
    });
  };
  const labels = [...parts.values()]
    .filter((p) => p.meshes.length && !p.ghost)
    .map((p) => ({ p, radius: sphereOf(p.objects).radius, spots: null, spot: null, shown: false, node: el('div', { class: 'ex-label' }, typeof p.label === 'string' ? p.label : (p.short ?? p.name)) })); // on the page only while in sight: Safari keeps a layer for each, and nine hundred of them slow down every tap
  /** What to look at for a part: all its pieces while they stand together, else the one in hand; and never closer than leaves some of its surroundings in view. */
  const framed = (p) => {
    const least = sphereAt(state.explode).radius * (manifest.context ?? CONTEXT);
    if (p.spot) return { center: placeOf(p).center, radius: least };
    const [one, all] = [[p], p.kin.filter((q) => q === p || (q.cleared < 1 && shown(q)))].map((pieces) => sphereOf(pieces.flatMap((q) => q.objects)));
    const { center, radius } = all.radius > 2 * Math.max(one.radius, least) ? one : all;
    return { center, radius: Math.max(radius, least) };
  };
  /** What one sees along a line of sight: clear stuff in its place, such as a cornea, gives way to what lies behind it. */
  const firstSeen = (hits) => hits.find((h) => !h.object.userData.clear || parts.get(h.object.userData.partId).lift > 0.5) ?? hits[0];
  /** The tappable meshes in view; glass is left out. */
  const solidMeshes = (now = litParts()) => pickable.filter((m) => m.visible && !isGlass(parts.get(m.userData.partId), now));
  const sight = new THREE.Raycaster();
  /** Of a joint or a space: spots on what makes it up, near the point itself. */
  const sightsAt = (p) => {
    const { center, radius } = framed(p);
    const close = (p.sights ??= spotsOver([...p.lights].flatMap((id) => parts.get(id).meshes), 40 * SIGHTS)).filter((s) => s.world.copy(s.local).applyMatrix4(s.mesh.matrixWorld).distanceTo(center) < radius);
    const step = Math.ceil(close.length / SIGHTS);
    return step ? close.filter((_, i) => i % step === 0) : [p.spot];
  };
  /** Of a landmark: the point itself, then spots on its bone close around it, for a dot in a pinhole says little. */
  const sightsBy = (p, bone) => {
    const { center, radius } = framed(p);
    const close = (p.sights ??= spotsOver(bone, 40 * SIGHTS)).filter((s) => s.world.copy(s.local).applyMatrix4(s.mesh.matrixWorld).distanceTo(center) < radius * BESIDE);
    return [p.spot, ...close.filter((_, i) => i % Math.ceil(close.length / SIGHTS) === 0)];
  };
  /** The parts to look through for a good view of one part from `eye`, as few as will do. Clear stuff in its place hides nothing, but goes with the rest. */
  const inFrontOf = (p, eye, spare = SPARE) => {
    const bone = p.kind === 'landmark' ? parts.get(p.on) : null;
    const others = pickable.filter((m) => {
      const o = parts.get(m.userData.partId);
      return !p.kin.includes(o) && o.on !== p.id && (p.lights ? !p.lights.has(o.id) : p.on !== o.id && !bone?.kin.includes(o)) && own(o) && o.cleared < 1;
    });
    const mine = p.lights ? [...p.lights].flatMap((id) => parts.get(id).meshes) : bone ? bone.kin.flatMap((q) => q.meshes) : p.meshes;
    const clear = new Set();
    const spots = p.lights ? sightsAt(p) : bone ? sightsBy(p, mine) : (p.sights ??= p.spot ? [p.spot] : spotsOver(p.meshes, SIGHTS));
    let hidden = spots.map((s) => {
      s.world.copy(s.local).applyMatrix4(s.mesh.matrixWorld);
      sight.far = Infinity;
      sight.set(eye, s.world.clone().sub(eye).normalize());
      sight.far = sight.intersectObjects(mine, false)[0]?.distance ?? s.world.distanceTo(eye); // the side of it that faces the eye
      const ids = new Set();
      for (const { object } of sight.intersectObjects(others, false)) {
        const o = parts.get(object.userData.partId);
        (o.clear && o.lift <= 0.5 ? clear : ids).add(o.on ?? o.id);
      }
      return [...ids];
    });
    sight.far = Infinity;
    const through = new Set(bone ? hidden[0] : []);
    while ((hidden = hidden.filter((ids) => ids.some((id) => !through.has(id)))).length > spots.length * spare) {
      const counts = new Map();
      for (const id of hidden.flat()) if (!through.has(id)) counts.set(id, (counts.get(id) ?? 0) + 1);
      through.add([...counts].reduce((a, b) => (b[1] > a[1] ? b : a))[0]);
    }
    return through.size ? new Set([...through, ...clear]) : through;
  };
  const spotAt = new THREE.Vector3();
  const onScreen = (world) => {
    spotAt.copy(world).project(camera);
    return [(spotAt.x * 0.5 + 0.5) * view[0], (-spotAt.y * 0.5 + 0.5) * view[1], spotAt.z];
  };
  const middleSpot = (spots) => {
    const mid = spots.reduce((sum, s) => sum.add(s.world), new THREE.Vector3()).divideScalar(spots.length);
    return spots.reduce((best, s) => (s.world.distanceToSquared(mid) < best.world.distanceToSquared(mid) ? s : best));
  };
  /** How much surface a part has: of the parts that lie in one piece of a model pulled apart, the largest gives it its name. A vessel is long, but has little. */
  const areaOf = (l) => (l.area ??= l.p.meshes.reduce((sum, { geometry: { index, attributes } }) => {
    const tri = new THREE.Triangle();
    const count = (index ?? attributes.position).count / 3;
    const step = Math.ceil(count / 2000); // so many of its triangles tell it well enough
    for (let i = 0; i < count; i += step) sum += step * tri.setFromAttributeAndIndices(attributes.position, ...[0, 1, 2].map((k) => (index ? index.getX(3 * i + k) : 3 * i + k))).getArea();
    return sum;
  }, 0));
  /** What has gone the same way lies together in one piece. */
  const pieceOf = ({ moves: [{ o, rest }] }) => o.position.clone().sub(rest).toArray().map((x) => (x / restSphere.radius).toFixed(3)).join();
  const aimLabels = () => {
    const placed = [];
    const taken = [...root.querySelectorAll('.ex-box')].filter((box) => !box.inert).map((box) => box.getBoundingClientRect()).map((r) => [r.left - root.offsetLeft, r.top, r.right - root.offsetLeft, r.bottom]); // no name goes under the buttons
    const lit = state.lens?.option?.parts; // while a path is lit, only what lies on it has a name, and all of that
    const apart = state.explode > 0 && !laid && !state.named && !lit; // the model in its own pieces: here every piece has a name first
    const room = wide() ? clamp(Math.round((view[0] * view[1]) / NAMES[2]), NAMES[0], NAMES[1]) : 5;
    const most = state.named ? Infinity : !state.names ? 0 : lit || state.only?.list ? Infinity : apart ? room + (wide() ? 6 : 5) : room;
    const solid = solidMeshes();
    const scale = view[1] / 2 / Math.tan(degToRad(camera.fov) / 2);
    for (const l of labels) {
      l.shown = false;
      l.px = shown(l.p) && !isGlass(l.p) ? (l.radius * scale) / sphereOf(l.p.objects).center.distanceTo(camera.position) : 0;
    }
    const first = state.only?.list ?? stages[state.stage]?.view?.names ?? []; // those a link or a stop of the lift asks for come before all others
    const guest = (p) => p.standsFor || (!state.on.has(whole) && p.own.length && !state.on.has(p.own[0])); // in a system, what is shown there only for company
    const turn = (l) => (first.includes(l.p.id) ? first.indexOf(l.p.id) - first.length : guest(l.p) ? 2 : l.p.label ? 0 : 1);
    const wrong = (id) => state.paint?.get(id) === 'wrong';
    const through = (id) => wrong(id) || state.paint?.get(id) === 'right' || lit?.includes(id); // its outline shines through whatever stands before it, and so does its name
    const wanted = labels.filter((l) => l.px > (through(l.p.id) ? 0 : turn(l) < 1 || state.named ? NAMED : turn(l) === 1 && !state.on.has(whole) ? UNNAMED / 2 : UNNAMED) && (!state.named || state.named.has(l.p.id)) && (!lit || (lit.includes(l.p.id) && l.p.cover.value > 0 && !(mainOf(l.p) !== l.p && lit.includes(mainOf(l.p).id)))) && (l.p.label !== false || state.explode > 0 || lit) && (l.p.label || state.named || lit || l.node.textContent.length <= LONG));
    if (state.named) wanted.sort((a, b) => [...state.named].indexOf(a.p.id) - [...state.named].indexOf(b.p.id));
    else if (lit) wanted.sort((a, b) => a.px - b.px); // the small ones have the fewest places for a name
    else wanted.sort((a, b) => turn(a) - turn(b) || (turn(a) < 1 ? 0 : b.px - a.px)); // the marked ones stay in the manifest's order
    // Pulled apart, each piece first gets the name of its main part, or of the next one if there is no place for that, the largest piece first; what is left goes to the parts in it.
    const pieces = new Map();
    if (apart) for (const l of [...wanted, ...labels.filter((l) => l.px > NAMED && !wanted.includes(l))]) pieces.set(pieceOf(l.p), [...(pieces.get(pieceOf(l.p)) ?? []), l]);
    const largest = (list) => Math.max(...list.map(areaOf));
    const heads = [...pieces.values()].sort((a, b) => largest(b) - largest(a)).flatMap((list) => {
      const least = 0.4 * largest(list); // of the large ones the first in line, so the funnel of a kidney before its cups
      return [...list.filter((l) => areaOf(l) >= least), ...list.filter((l) => areaOf(l) < least).sort((a, b) => areaOf(b) - areaOf(a))].slice(0, 3).map((l) => ({ l, list }));
    });
    for (const { l, list } of [...heads, ...wanted.map((l) => ({ l }))]) {
      if (placed.length >= (list && most ? Infinity : most)) break;
      if (l.shown || list?.some((o) => o.shown)) continue;
      if (!list && wanted.some((o) => o.shown && o.node.textContent === l.node.textContent)) continue; // two halves of one part need one name, as long as they are together
      l.spots ??= spotsOf(l.p.meshes, 300);
      for (const s of l.spots) s.far = s.world.copy(s.local).applyMatrix4(s.mesh.matrixWorld).distanceToSquared(camera.position);
      const nearest = [...l.spots].sort((a, b) => a.far - b.far);
      const sixth = Math.ceil(l.spots.length / 6);
      const facing = nearest.slice(0, through(l.p.id) ? undefined : sixth);
      if (!l.w) {
        labelsEl.append(l.node); // to be measured
        [l.w, l.h] = [l.node.offsetWidth, l.node.offsetHeight];
      }
      // In order of preference: the middle of the side facing the viewer, the rest of that side from its
      // middle outwards, the part's own middle. A spot is looked at only if the name has room there.
      const first = laid && state.explode ? facing.reduce((a, b) => (b.world.y > a.world.y ? b : a)) : middleSpot(facing); // laid out, the pieces are small: the name stands above its own
      const rest = facing.filter((s) => s !== first).sort((a, b) => a.world.distanceToSquared(first.world) - b.world.distanceToSquared(first.world));
      const stand = (spots, looks, low = false, side = 0) => {
        for (const spot of spots) {
          const [x, y, z] = onScreen(spot.world);
          const reach = l.w / 2; // no farther to one side: the dot lies under the end of the name
          const aside = list ? clamp(x + side * reach, l.w / 2 + 1, view[0] - l.w / 2 - 1) - x : 0;
          const left = x + aside - l.w / 2;
          const rect = low ? [left, y - 3, left + l.w, y + l.h + 6] : [left, y - l.h - 6, left + l.w, y + 3];
          if (z >= 1 || Math.abs(aside) > reach || rect[0] < 0 || rect[1] < 0 || rect[2] > view[0] || rect[3] > view[1]) continue;
          if ([...taken, ...placed].some((r) => rect[0] < r[2] + LABEL_GAP && r[0] < rect[2] + LABEL_GAP && rect[1] < r[3] + LABEL_GAP && r[1] < rect[3] + LABEL_GAP)) continue;
          if (--looks < 0) return false;
          sight.set(camera.position, spotAt.copy(spot.world).sub(camera.position).normalize());
          const hits = wrong(l.p.id) ? null : sight.intersectObjects(solid, false);
          if (!through(l.p.id) && firstSeen(hits)?.object.userData.partId !== l.p.id) continue;
          if (hits?.some((h) => wrong(h.object.userData.partId) && wanted.some((o) => o.shown && o.p.id === h.object.userData.partId))) continue; // there one would take it for the name of the missed part
          Object.assign(l, { spot, low, aside, shown: true });
          placed.push(rect);
          return true;
        }
        return false;
      };
      const over = [first, ...rest, middleSpot(l.spots), ...(list || state.only?.list ? nearest.slice(sixth) : [])];
      if (stand(over, (state.only?.list ? Infinity : list ? 6 : l.p.label ? 3 : 1) * LABEL_LOOKS) || !list) continue;
      // No room over the middle of a piece: then under it, and then to one side.
      const under = nearest.slice(0, 3 * sixth).sort((a, b) => a.world.y - b.world.y).filter((_, i) => i % 3 === 0);
      [[under, true, 0], [over, false, 1], [over, false, -1], [under, true, 1], [under, true, -1]].some(([spots, low, side]) => stand(spots, 3 * LABEL_LOOKS, low, side));
    }
    for (const l of labels) {
      if (!l.shown) {
        l.node.remove();
        continue;
      }
      if (!l.node.isConnected) labelsEl.append(l.node);
      l.node.toggleAttribute('data-low', Boolean(l.low));
      l.node.style.setProperty('--aside', `${l.aside ?? 0}px`);
    }
    placeLabels();
  };
  const pin = (node, spot, low = false, aside = 0) => {
    const [x, y] = onScreen(spot.world.copy(spot.local).applyMatrix4(spot.mesh.matrixWorld));
    node.style.transform = `translate(${(x + aside).toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, ${low ? '6px' : 'calc(-100% - 6px)'})`;
  };
  const placeLabels = () => {
    for (const l of labels) if (l.shown) pin(l.node, l.spot, l.low, l.aside);
    const point = parts.get(state.selected);
    spotEl.toggleAttribute('data-off', !point?.spot);
    if (!point?.spot) return;
    spotEl.textContent = plain(point);
    pin(spotEl, point.spot);
  };
  /** The part whose name stands at a point of the page, if names are in sight. */
  const nameAt = (x, y) => {
    if ('selected' in root.dataset || 'unsettled' in root.dataset) return null;
    return labels.find((l) => {
      if (!l.shown) return false;
      const r = l.node.getBoundingClientRect();
      return x >= r.left - LABEL_GAP && x <= r.right + LABEL_GAP && y >= r.top - LABEL_GAP && y <= r.bottom;
    })?.p.id;
  };
  document.fonts?.ready.then(() => {
    for (const l of labels) l.w = l.h = undefined; // measured again in the real font
    root.dataset.unsettled = '';
  });

  const applyShift = () => {
    if (state.shift.lengthSq() < 0.01) camera.clearViewOffset();
    else camera.setViewOffset(view[0], view[1], state.shift.x, state.shift.y, view[0], view[1]);
  };
  const resize = () => {
    const was = stands && !state.sheet && !state.quiet && fitDistance(restSphere, elevationNow());
    if (state.sheet) resized = true;
    const r = stageEl.getBoundingClientRect();
    view = [Math.max(1, r.width), Math.max(1, r.height)];
    renderer.setSize(view[0], view[1], false);
    const ratio = renderer.getPixelRatio();
    mask.setSize(Math.round(view[0] * ratio), Math.round(view[1] * ratio));
    edge.material.uniforms.step.value.set(EDGE / view[0], EDGE / view[1]);
    for (const l of labels) l.w = l.h = undefined; // the names grow with the window
    measure(camera, view[1]);
    camera.aspect = view[0] / view[1];
    if (wide() && state.sheet === 'systems') closeSheet(); // there the systems are always in sight
    cover();
    refit();
    setLimits();
    if (was) { // in a window of another shape as large a share of the model is seen
      const k = fitDistance(restSphere, elevationNow()) / was;
      camera.position.sub(controls.target).multiplyScalar(k).add(controls.target);
      if (state.goal) state.goal.distance *= k;
    }
    state.shift.copy(state.shiftGoal);
    applyShift();
    root.dataset.unsettled = '';
    emit('resize');
    if (!stands) return;
    renderer.render(scene, camera); // a canvas is empty after a change of size, and would be shown so for one picture
    if (state.dim > 0) drawOutline();
    placeLabels();
  };

  const timer = new THREE.Timer();
  timer.connect(document);
  const near = (a, b, eps = 1e-3) => Math.abs(a - b) < eps;
  const hover = { x: 0, y: 0, on: false, pending: false };
  /** Light up the part a click would choose here, and name it beside the mouse. */
  const pointAt = (id) => {
    const p = parts.get(state.selected)?.kin.includes(parts.get(id)) ? null : parts.get(id);
    hovered = p?.id ?? null;
    renderer.domElement.style.cursor = p ? 'pointer' : 'grab';
    if (p) [tagEl.textContent, tagEl.dataset.hue] = [p.name, hueFor(p)];
    tagEl.toggleAttribute('data-off', !p || state.quiet);
  };
  const lastEye = new THREE.Vector3();
  const unsorted = [...new Set(pickable.map((m) => m.geometry))];
  let held = false; // a finger or the mouse button is down on the model
  const grip = new THREE.Vector3(); // where the camera stood then
  let partner = null; // during a crossing, the other explorer: it is drawn along with this one, from the same spot
  const frame = (time) => {
    timer.update(time);
    const dt = Math.min(timer.getDelta(), 0.05);
    let moving = false;

    if (state.e !== state.explode) {
      const play = state.play;
      if (play) {
        // Playing by itself: every stage gets its time (its gentle start and stop come from placeParts).
        const u = clamp((performance.now() - play.start) / play.ms, 0, 1);
        state.e = u === 1 ? play.to : play.from + (play.to - play.from) * u;
        if (state.follow && !state.selected) state.goal = goalFor(roomNow(state.e));
        if (u === 1) state.follow = false;
      } else {
        // Under the finger: keep up with it.
        state.e = reduced || near(state.e, state.explode) ? state.explode : damp(state.e, state.explode, 25, dt);
      }
      placeParts(state.e);
      if (fading || parted) dress();
      if (state.stage !== stageAt(state.e)) {
        state.stage = stageAt(state.e);
        emit('stage');
        // Turn to what this stage lays open, unless the lift is only passing through on its way further out.
        const side = sideApart();
        if (side && stageAt(state.explode) === state.stage) {
          state.owed = Boolean(state.selected); // with a part in hand the turn waits until it is let go
          if (!state.owed && state.sliding) state.turns = side; // once the finger lifts
          else if (!state.owed) swing(viewFrom(side.azimuth, side.elevation));
        }
      }
      // A selected part is carried along; the camera goes with it.
      if (state.selected) state.goal = { target: framed(parts.get(state.selected)).center, distance: state.goal?.distance ?? camera.position.distanceTo(controls.target) };
      moving = true;
    }
    const dimGoal = litParts() ? 1 : 0;
    let changed = false;
    if (state.dim !== dimGoal) {
      state.dim = reduced || near(state.dim, dimGoal, 0.01) ? dimGoal : damp(state.dim, dimGoal, 14, dt);
      if (state.dim === 0) lit = painted = null;
      changed = true;
    }
    const fineGoal = showsFine() ? 1 : 0;
    if (state.fine !== fineGoal) {
      state.fine = reduced ? fineGoal : clamp(state.fine + ((fineGoal ? 1 : -1) * dt * 1000) / FADE_MS, 0, 1);
      changed = true;
    }
    // While nothing changes there is no need to ask that of nine hundred parts sixty times a second; four times is for what comes unannounced.
    const all = dirty || moving || changed || hovered !== glowing || time - stirred > 250 ? [...parts.values()] : [];
    if (all.length) [stirred, glowing] = [time, hovered];
    const now = litParts();
    for (const p of all) {
      const [seen, glazed] = [shown(p) ? 1 : 0, isGlass(p, now) ? 1 : 0];
      if (p.seen === seen && p.glass === glazed) continue;
      p.seen = reduced ? seen : clamp(p.seen + ((seen ? 1 : -1) * dt * 1000) / FADE_MS, 0, 1);
      p.glass = reduced ? glazed : clamp(p.glass + ((glazed ? 1 : -1) * dt * 1000) / GLASS_MS, 0, 1);
      renderer.shadowMap.needsUpdate = true;
      changed = true;
    }
    let relit = changed;
    const lies = taps === false ? null : parts.get(hovered);
    const [under, chosen] = [(lies && state.explode > 0 && laid?.kin?.(lies)) || lies?.kin, parts.get(state.selected)?.kin];
    for (const p of all) {
      const glow = under?.includes(p) && under !== chosen ? 1 : 0;
      if (p.glow.value === glow) continue;
      p.glow.value = reduced ? glow : clamp(p.glow.value + ((glow ? 1 : -1) * dt * 1000) / GLOW_MS, 0, 1);
      relit = true;
    }
    if (relit) {
      dress();
      stirred = 0;
    }
    if (changed) moving = true;
    if (!state.shift.equals(state.shiftGoal)) {
      if (reduced || state.shift.distanceToSquared(state.shiftGoal) < 0.05) state.shift.copy(state.shiftGoal);
      else state.shift.set(damp(state.shift.x, state.shiftGoal.x, 9, dt), damp(state.shift.y, state.shiftGoal.y, 9, dt));
      applyShift();
      moving = true;
    }
    if (state.goal) {
      const g = state.goal;
      const offset = camera.position.clone().sub(controls.target);
      const k = reduced ? 1 : 1 - Math.exp((state.follow ? -12 : -9) * dt);
      const want = clamp(g.distance, controls.minDistance, controls.maxDistance);
      controls.target.lerp(g.target, k);
      offset.setLength(offset.length() + (want - offset.length()) * k);
      camera.position.copy(controls.target).add(offset);
      const eps = restSphere.radius * 2e-3;
      if (state.e === state.explode && controls.target.distanceTo(g.target) < eps && near(offset.length(), want, eps)) state.goal = null;
      moving = true;
    }
    if (hover.pending || (hover.on && !held && 'unsettled' in root.dataset)) {
      hover.pending = false;
      pointAt(pickAt(hover.x, hover.y));
    }
    controls.dampingFactor = 1 - Math.pow(1 - GLIDE, dt * 60); // the same glide whatever the screen's refresh rate
    const turned = controls.update(dt);
    // At rest: nothing easing, no finger down, and the camera creeping by less than about half a pixel a frame.
    const resting = !moving && !held && turning === landed && camera.position.distanceTo(lastEye) < 5e-4 * Math.max(1, dt * 60) * camera.position.distanceTo(controls.target) && !unsorted.length;
    lastEye.copy(camera.position);
    if (!resting) {
      if (!('unsettled' in root.dataset)) root.dataset.unsettled = '';
    } else if ('unsettled' in root.dataset) {
      delete root.dataset.unsettled;
      if (state.selected) {
        front = inFrontOf(parts.get(state.selected), camera.position);
        dirty = true;
        stirred = 0;
      }
      if (!state.selected) aimLabels(); // they are out of sight then
      emit('rest');
    }
    if (turned || moving || dirty) {
      dirty = false;
      // Begin to see just short of the model. Depth is told apart ever more coarsely behind the near plane, and with
      // that plane at the eye's own tip, a muscle lying on a bone would flicker through it from across the room.
      const short = camera.position.distanceTo(restSphere.center) - outermost * 1.05;
      const from = manifest.ground ? controls.minDistance / 10 : Math.max(controls.minDistance / 10, short * 0.8);
      if (Math.abs(from / camera.near - 1) > 0.05) {
        camera.near = from;
        camera.updateProjectionMatrix();
      }
      renderer.render(scene, camera);
      if (state.dim > 0 || relit || hovered) drawOutline();
      placeLabels();
      emit('frame');
    }
    if (!held) for (const end = performance.now() + (moving || turned ? 4 : 12); unsorted.length && performance.now() < end; ) treeOf(unsorted.pop()); // for the first rays, a little in every frame
    partner?.follow(time, pose());
  };

  // ---------------------------------------------------------------- rows that several sheets use
  function sourceTile(ids, heading = 'Sources') {
    const list = ids.map((id) => sourceOf.get(id)).filter(Boolean);
    if (!list.length) return null;
    return el(
      'div',
      { class: 'ex-tile' },
      el('p', { class: 'ex-tile-title' }, heading),
      list.map((s) =>
        el(
          'div',
          { class: 'ex-source' },
          el('b', {}, s.id),
          s.url ? el('a', { class: 'ex-link', href: s.url, target: '_blank', rel: 'noopener noreferrer' }, s.title) : s.title,
          s.licence || s.credit ? el('div', {}, [s.credit, s.licence].filter(Boolean).join(' · ')) : null,
        ),
      ),
    );
  }
  function factRow(f) {
    return el('div', { class: 'ex-row' }, el('span', {}, f.label), el('span', {}, f.value, f.source ? el('sup', {}, f.source) : null));
  }
  function partRow(p) {
    const side = home && sideName(p);
    const about = STATUS[p.status] ?? (p.open ? 'Look inside' : systems.length ? '' : (groupOf.get(p.group)?.name ?? ''));
    return el('button', { class: 'ex-row', type: 'button', 'data-part': p.id, onclick: () => atlas.select(p.id), onpointerenter: (e) => e.pointerType !== 'touch' && (hovered = p.id), onpointerleave: () => (hovered = null) }, el('span', {}, home ? sideless(p) : p.name), el('span', {}, [side && capital(side), about].filter(Boolean).join(' · ')));
  }
  function pickRow(name, detail, onclick, key) {
    return el('button', { class: 'ex-row', type: 'button', 'data-option': key ?? '', onclick }, el('span', {}, name), el('span', {}, detail ?? ''));
  }

  /** A lens is another way to read the model: the way of the blood, of a sound. Choosing an option lights its parts. */
  function showLens(lens, option = null) {
    letGo();
    if (lens.options.some((o) => o.parts?.some((id) => parts.has(id) && !shown(parts.get(id))))) showSystem(whole, false); // the path runs through parts that are put away
    state.lens = { lens, option };
    controls.autoRotate = false;
    relight();
    if (!option) {
      openSheet('lens', {
        title: lens.name,
        sub: lens.intro,
        body: [
          el('div', { class: 'ex-tile' }, lens.options.map((o) => pickRow(o.name, o.detail, () => showLens(lens, o), o.id))),
          lens.checked ? el('p', { class: 'ex-note' }, `Checked ${day(lens.checked)}.`, lens.note ? ` ${lens.note}` : '') : lens.note ? el('p', { class: 'ex-note' }, lens.note) : null,
          sourceTile([...new Set(lens.options.map((o) => o.source).filter(Boolean))]),
        ],
      });
      state.goal = overview();
      return;
    }
    const at = lens.options.indexOf(option) + 1;
    const series = lens.series ?? /^1\. /.test(lens.options[0].name); // numbered, they are steps
    const next = at < (series === true ? Infinity : series) ? lens.options[at] : null; // of a way told step by step
    const last = series && at > 1 && at <= (series === true ? Infinity : series) ? lens.options[at - 2] : null;
    const included = listed((option.parts ?? []).map((id) => parts.get(id)).filter(Boolean));
    openSheet('lens', {
      title: option.name,
      sub: [option.detail, lens.checked ? `checked ${day(lens.checked)}` : null].filter(Boolean).join(' · '),
      body: [
        option.summary ? el('p', { class: 'ex-text' }, option.summary) : null,
        option.facts?.length ? el('div', { class: 'ex-tile' }, option.facts.map(factRow)) : null,
        included.length ? el('div', { class: 'ex-tile' }, el('p', { class: 'ex-tile-title' }, lens.partsTitle ?? 'Includes'), included.map(partRow)) : null,
        option.url ? el('p', { class: 'ex-note' }, el('a', { class: 'ex-link', href: option.url, target: '_blank', rel: 'noopener noreferrer' }, option.urlLabel ?? 'Official page')) : null,
        el('div', { class: 'ex-tile' }, next ? pickRow(`Next: ${next.name}`, '', () => showLens(lens, next)) : null, last ? pickRow(`Previous: ${last.name}`, '', () => showLens(lens, last)) : null, pickRow(`Back to ${lens.name.toLowerCase()}`, '', () => showLens(lens, null))),
        sourceTile([...new Set([option.source, ...(option.facts ?? []).map((f) => f.source)].filter(Boolean))]),
      ],
    });
    state.goal = overview();
  }

  // ---------------------------------------------------------------- choosing a part, putting parts away
  /** The parts a word group stands for on one side ("left", "right") and in the middle, or on both (null); its ids are written without the side. */
  function membersOf(ids, side = null) {
    return ids.flatMap((id) => (parts.has(id) ? [parts.get(id)] : [...parts.values()].filter((p) => stem(p.id) === id && (!side || sideName(p) === side)))).flatMap((p) => p.kin);
  }
  let amid = null; // what was on show before a landmark brought up the bones; it comes back when that is let go
  /** Before a joint or a space is chosen: "about", what makes it up, and "lights", what of that is lit: all of a joint; of a space what it holds, for the muscles and bones around it are only its borders. */
  function gather(p) {
    if (p.about || !p.spot || !['joint', 'space'].includes(p.kind)) return;
    const members = p.shows && membersOf(groupsOf.get(p.shows) ?? [], sideName(p));
    const at = placeOf(p).center;
    const far = (q) => Math.min(...spotsOf(q.meshes, 4000).map((s) => s.world.copy(s.local).applyMatrix4(s.mesh.matrixWorld).distanceTo(at)));
    // A joint without a group: the two bones that lie nearest to it.
    const made = members?.length ? members : p.kind === 'joint' ? [...parts.values()].filter((q) => q.own.includes(BONES) && q.meshes.length && q.facts?.some((f) => f.label === 'Meets')).map((q) => [far(q), q]).sort((a, b) => a[0] - b[0]).slice(0, 2).map(([, q]) => q) : [];
    if (!made.length) return;
    const held = made.filter((q) => p.holds?.includes(stem(q.id)) || !q.own.some((id) => id === BONES || id === 'muscular'));
    p.about = new Set(made.map((q) => q.id));
    p.lights = p.kind === 'space' && held.length ? new Set(held.map((q) => q.id)) : p.about;
  }
  /** Let go of the chosen part, without closing its sheet or moving the camera. */
  function letGo() {
    if (!state.selected) return;
    state.selected = null;
    front = new Set();
    delete root.dataset.selected;
    changed();
  }
  function select(id, { focus = true } = {}) {
    const p = id ? parts.get(id) : null;
    if ((id && !p) || (p?.id ?? null) === state.selected) return;
    controls.autoRotate = false;
    if (p) {
      gather(p);
      state.hidden.delete(mainOf(p.point ? (parts.get(p.on) ?? p) : p).id);
      if (!shown(p)) state.only = null;
      if (focus && p.kind === 'landmark' && p.own[0] === BONES && state.on.has(whole) && !state.only && !state.lens && !takenOut(p)) {
        // A mark on a bone is seen among the bones. Glass one has put away, such as the skin, stays away.
        const was = { on: new Set(state.on), off: new Set(state.off) };
        const away = [...state.off].filter((x) => outline.has(x));
        showSystem(BONES, false);
        for (const x of away) state.off.add(x);
        amid = was;
      }
      if (!shown(p) && !(p.about && state.on.has(whole))) {
        // Its system comes on: by itself in place of the opening picture, else along with what one has chosen to see.
        if (state.on.has(whole) && !takenOut(p)) showSystem(p.own[0], false);
        else toggleSystem(p.own[0]);
      }
      state.selected = p.id;
      root.dataset.selected = p.id;
      if (p.comes && wayOf(p, state.explode)[1] === 1) setExplode(stageOf.get(p.birth).to); // a detail that is not there yet, or has made way for the next: on to its own stop
      openSheet('part', atlas.partSheet(p));
      if (focus && (p.objects.length || p.spot)) {
        placeParts(state.explode); // looked at where the lift is going, not where it has got to
        let s = framed(p);
        const all = overview();
        const large = wide() && !p.comes && !p.unlined && fitDistance(s) > LARGE * all.distance && s.center.distanceTo(all.target) < roomNow().radius; // at the stop of a detail "all" is that detail, and a part of the rest lies outside it
        const distance = large ? all.distance : clamp(fitDistance(s) * (p.comes || p.unlined ? 1.1 : NEAR), controls.minDistance, Math.max(all.distance, fitDistance(s)));
        if (large) s = { center: all.target };
        const eye = camera.position.clone().sub(controls.target).setLength(distance).add(s.center);
        front = inFrontOf(p, eye);
        // Hidden from here, it may lie free on another side: go round to that one. A point is always looked at from its own side.
        const round = (p.point || front.size) && p.view && (p.kind === 'landmark' || !state.explode) ? sideOf(p.view.azimuth, p.view.elevation, distance).add(s.center) : null;
        const there = round && inFrontOf(p, round);
        if (there && (p.point || there.size < front.size || p.own.includes('muscular'))) { // a deep muscle is known from its own side, however much lies over it there
          front = there;
          swing({ target: s.center, position: round });
        } else state.goal = { target: s.center, distance };
        placeParts(state.e);
        state.near = !large;
      }
      say(p.name);
    } else {
      letGo();
      if (amid && named() === BONES) Object.assign(state, amid);
      amid = null;
      root.dataset.unsettled = ''; // the names are placed again
      if (state.lens) return showLens(state.lens.lens, state.lens.option);
      closeSheet();
      const side = state.owed && state.explode > 0 && sideApart();
      state.owed = false;
      if (side) swing(viewFrom(side.azimuth, side.elevation));
    }
    relight();
    changed();
  }
  /** Put a part away. What lies under it can be tapped at once; the view stays. */
  function hide(id = state.selected) {
    const p = parts.get(id);
    if (!p?.objects.length) return;
    const main = mainOf(p);
    state.hidden.delete(main.id);
    state.hidden.add(main.id);
    if (state.only?.part && state.only.ids.has(main.id)) state.only = null;
    if (parts.get(state.selected)?.kin.includes(main)) {
      letGo();
      state.lens = null;
      closeSheet();
    }
    say(`${main.name} hidden`);
    refresh();
  }
  function undo() {
    const last = parts.get([...state.hidden].at(-1));
    if (!last) return;
    state.hidden.delete(last.id);
    say(`${last.name} shown`);
    refresh();
  }
  function showAll() {
    state.hidden.clear();
    say('All parts shown');
    refresh();
  }
  /** Only this part, with the bones as glass around it; again, or with null, the rest comes back. */
  function alone(id = state.selected) {
    const p = parts.get(id);
    const main = p && mainOf(p);
    if (p && !p.objects.length) return;
    state.only = !p || state.only?.part === main.id ? null : aloneOf(p);
    if (state.only) state.hidden.delete(main.id);
    say(state.only ? `Only ${lower(called(main))}` : 'All parts shown');
    refresh();
    if (!state.selected) state.goal = overview();
  }
  /** Nothing but these parts, with the bones as glass around them or not; null ends it. With a title the strip says so: "Only hamstrings". */
  function isolate(ids, { around = true, part = null, title, group, list } = {}) {
    state.only = ids && { ids: new Set(ids), around, part, title, group, list };
    refresh();
  }
  /** What is on show has changed: let go of what no longer is, and dress every part anew. */
  function refresh() {
    controls.autoRotate = false;
    if (state.selected && !shown(parts.get(state.selected))) {
      letGo();
      state.lens = null;
      closeSheet();
    }
    relight();
    tellHidden(); // before the camera is told where to go: the strip takes some of the room
    changed();
  }

  // ---------------------------------------------------------------- systems
  /** The choice of systems has changed: whatever was chosen another way gives way to it. */
  function newChoice() {
    amid = null;
    state.only = null;
    if (state.lens && !state.selected) closeSheet();
    state.lens = null;
    refresh();
  }
  /** One system alone, with what belongs to it; the same one again, or null: the whole. */
  function showSystem(id, frame = true, turn = frame) {
    id ??= whole;
    if (id !== whole && !systemOf.has(id)) return;
    const again = named() === id && !state.only;
    state.on = new Set(again || id === whole ? [whole] : [id, ...(systemOf.get(id).also ?? [])]);
    state.off.clear();
    newChoice();
    if (frame) say(state.on.has(whole) ? (systemOf.get(whole)?.name ?? 'Everything shown') : `Only ${systemOf.get(id).title ?? systemOf.get(id).name}`);
    if (state.selected) return;
    const best = state.on.has(whole) ? null : systemOf.get(named())?.view; // the side this system is best seen from; the whole stays as it stands
    const side = turn && (state.explode > 0 ? (sideApart() ?? best) : best);
    if (side) swing(viewFrom(side.azimuth, side.elevation));
    else if (frame) state.goal = overview();
  }
  /** Add a system to what is on show, or take it away. Without the last one the whole comes back. */
  function toggleSystem(id) {
    if (state.only) return alone(null); // the eyes tell of what was on show before: that comes back, and nothing else changes
    const open = eye(id);
    if (open) {
      state.on.delete(id);
      state.off.add(id);
    } else {
      state.off.delete(id);
      if (!eye(id)) state.on.add(id);
    }
    if (!solidOn().length && !(state.on.size === 1 && outline.has([...state.on][0]))) {
      state.on = new Set([whole]);
      state.off.clear();
    }
    newChoice();
    say(open && eye(id) ? (systemOf.get(whole)?.name ?? 'Everything shown') : `${systemOf.get(id).title ?? systemOf.get(id).name} ${eye(id) ? 'on' : 'off'}`);
  }

  // ---------------------------------------------------------------- light and names
  /** Paint parts: a Map or an object of part id to "right" (blue), "lit" (blue with nothing of its own color), "wrong" (amber) or "rest" (gray); null wipes it off. The rest of the model darkens. */
  function paint(tones) {
    state.paint = tones && new Map(tones instanceof Map ? tones : Object.entries(tones));
    if (state.paint) for (const [id, tone] of [...state.paint]) for (const q of parts.get(id)?.kin ?? []) state.paint.set(q.id, tone);
    relight();
    changed();
  }
  function showNames(yes) {
    state.names = yes;
    root.dataset.unsettled = ''; // they are placed when the view comes to rest
    changed();
  }
  /** Names for these parts only, as many as there is room for, the first ones first; an empty list: none; null: as always. */
  function nameOnly(ids) {
    state.named = ids && new Set(ids);
    root.dataset.unsettled = '';
    changed();
  }
  /** Take the frame out of sight (search, systems, bar, the name beside the mouse); the view and the strip stay. */
  function quiet(yes) {
    state.quiet = yes;
    root.toggleAttribute('data-quiet', yes);
    if (yes) pointAt(null);
    refit();
    changed();
  }

  // ---------------------------------------------------------------- the lift
  /** How far apart, 0 to 1. Asked for outright, the lift plays there a stage at a time; under the finger ("sliding") it follows. */
  function setExplode(v, sliding = false) {
    state.explode = clamp(Number(v) || 0, 0, 1);
    const stretch = Math.abs(state.explode - state.e) / span;
    state.play = sliding || reduced || !stretch ? null : { from: state.e, to: state.explode, start: performance.now(), ms: liftMs * Math.max(stretch, 0.4) };
    controls.autoRotate = false;
    if (!state.selected) state.goal = overview(); // frame the whole of it at the size it is about to be
    state.follow = Boolean(state.play); // playing by itself, it takes the camera along
    state.sliding = sliding;
    if (!sliding && state.turns) {
      const side = state.explode > 0 && !state.selected && state.turns;
      state.turns = null;
      if (side) swing(viewFrom(side.azimuth, side.elevation));
    }
    invalidate();
    changed();
  }

  // ---------------------------------------------------------------- the camera's ways
  const sideOf = (azimuth, elevation, distance) => new THREE.Vector3().setFromSphericalCoords(distance, degToRad(90 - elevation), degToRad(azimuth));
  /** Everything on show, framed from a side given in degrees. */
  const viewFrom = (azimuth, elevation) => {
    const s = roomNow();
    makeRoom(s, degToRad(elevation));
    const d = fitDistance(s, degToRad(elevation));
    return { target: s.center, position: sideOf(azimuth, elevation, d).add(s.center), distance: d, all: true };
  };
  const openingView = (apart = false) => {
    const side = (apart && manifest.apartView) || parts.get(state.only?.part)?.view || systemOf.get(named())?.view || systemOf.get(whole)?.view || manifest.camera;
    const asked = (word, else_) => (query.get(word) && Number.isFinite(Number(query.get(word))) ? Number(query.get(word)) : else_);
    return viewFrom(asked('az', side?.azimuth ?? 35), asked('el', side?.elevation ?? 20));
  };
  /** Everything back in place: whole, nothing chosen, nothing open. */
  function putBack() {
    trail = [];
    for (const step of Object.values(steps)) while (step.open()) step.close();
    letGo();
    if (state.sheet) closeSheet();
    state.on = new Set([whole]);
    state.off.clear();
    state.hidden.clear();
    if (state.explode) setExplode(0);
    newChoice();
  }
  function resetView() {
    putBack();
    swing(openingView());
    say('Back to the opening view');
  }
  let heading = null; // the side the last swing is going to
  /** Bring the camera round to a place, turning about the model rather than passing through it. */
  function swing(o) {
    state.turned = false;
    const along = state.follow && Boolean(o.all); // the lift sees to the distance: the camera only turns
    state.follow = along;
    state.goal = null;
    const from = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    const fromTarget = controls.target.clone();
    const to = new THREE.Spherical().setFromVector3(o.position.clone().sub(o.target));
    heading = { azimuth: radToDeg(to.theta), elevation: 90 - radToDeg(to.phi), target: o.target.clone(), distance: to.radius };
    to.theta = from.theta + THREE.MathUtils.euclideanModulo(to.theta - from.theta + Math.PI, 2 * Math.PI) - Math.PI; // the short way round
    const start = performance.now();
    const run = ++turning;
    root.dataset.unsettled = '';
    const step = () => {
      if (run !== turning) return;
      const t = reduced ? 1 : clamp((performance.now() - start) / 520, 0, 1);
      const k = 1 - Math.pow(1 - t, 3);
      const [radius, phi, theta] = ['radius', 'phi', 'theta'].map((x) => from[x] + (to[x] - from[x]) * k);
      const far = along ? camera.position.distanceTo(controls.target) : radius;
      if (!along) controls.target.lerpVectors(fromTarget, o.target, k);
      // Swing the direction round and ease the distance, so the model never rushes at the viewer.
      camera.position.setFromSphericalCoords(far, phi, theta).add(controls.target);
      invalidate();
      if (t < 1) return requestAnimationFrame(step);
      landed = run;
      if (along && !state.selected) state.goal = goalFor(roomNow());
    };
    step();
  }
  /** The side the viewer sees: azimuth 0 is the front, 90 the body's own left, 180 the back, -90 its right; elevation is up from the horizon. */
  function side() {
    if (!stands) return { azimuth: manifest.camera?.azimuth ?? 35, elevation: manifest.camera?.elevation ?? 20 };
    const at = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    return { azimuth: radToDeg(at.theta), elevation: 90 - radToDeg(at.phi) };
  }
  /** Where the camera is, or is on its way to. */
  const bound = () => (turning !== landed ? heading : { ...side(), target: state.goal?.target ?? controls.target.clone(), distance: state.goal?.distance ?? camera.position.distanceTo(controls.target) });
  /** Go round to a side; what one looks at, and how near, stays. */
  function turnTo(azimuth, elevation) {
    const { target, distance } = bound();
    controls.autoRotate = false;
    swing({ target, position: sideOf(azimuth, clamp(elevation, -88, 88), distance).add(target) });
    turned();
  }
  function turnBy(azimuth, elevation) {
    const now = bound();
    turnTo(now.azimuth + azimuth, now.elevation + elevation);
  }
  /** Nearer by so many steps, or farther by a negative number. */
  function zoom(steps) {
    const now = bound();
    if (turning !== landed) landed = ++turning;
    controls.autoRotate = state.follow = false;
    state.goal = { target: now.target, distance: clamp(now.distance * ZOOM ** steps, controls.minDistance, controls.maxDistance) };
    turned();
  }
  /** The viewer has turned or moved the model: from now until the camera next goes to a side of its own, the address says where it stands. */
  function turned() {
    state.turned = true;
    emit('turned');
  }
  /** The distance at which the model at rest would just fit the bare window: the same share of it is seen from a link in a window of another shape. */
  const fitBare = (elevation) => {
    const was = [free.w, free.h];
    [free.w, free.h] = [1, 1];
    const distance = fitDistance(restSphere, degToRad(elevation));
    [free.w, free.h] = was;
    return distance;
  };
  /** The camera in words for the address: azimuth, elevation, distance; then the point looked at, where that is not the middle of the model. */
  const viewWords = () => {
    if (!state.turned || state.quiet) return null;
    const { azimuth, elevation, target, distance } = bound();
    const at = target.clone().sub(restSphere.center).divideScalar(restSphere.radius);
    return [azimuth.toFixed(1), elevation.toFixed(1), (distance / fitBare(elevation)).toFixed(3), ...(at.length() > 0.01 ? at.toArray().map((x) => x.toFixed(3)) : [])].map(Number).join();
  };
  const lookFrom = (words) => {
    const [azimuth, elevation, far, ...at] = words.split(',').map(Number);
    if (![azimuth, elevation, far, ...at].every(Number.isFinite) || !(far > 0) || ![0, 3].includes(at.length)) return;
    const target = at.length ? new THREE.Vector3(...at).clampLength(0, controls.maxTargetRadius / restSphere.radius).multiplyScalar(restSphere.radius).add(restSphere.center) : restSphere.center.clone();
    controls.autoRotate = false;
    swing({ target, position: sideOf(azimuth, clamp(elevation, -88, 88), clamp(far * fitBare(elevation), controls.minDistance, controls.maxDistance)).add(target) });
    turned();
  };
  /** Frame these parts, or everything on show (null), from a side in degrees or from the one it is seen from now. "wide": with some of what lies around them; "given": a room of one's own instead. */
  function look(ids = null, from = null, { wide = false, given = null } = {}) {
    placeParts(state.explode);
    const meshes = ids?.flatMap((id) => parts.get(id)?.kin.flatMap((q) => q.meshes) ?? []) ?? [];
    const spot = parts.get(ids?.[0])?.spot && framed(parts.get(ids[0])); // of points the first one counts
    const room = given ?? (spot || (meshes.length ? roomOf(meshes) : roomNow()));
    placeParts(state.e);
    const least = sphereAt(state.explode).radius * (manifest.context ?? CONTEXT);
    const { center, ...size } = room.radius < least ? { center: room.center, radius: least } : room;
    const to = from ?? bound();
    makeRoom(size, degToRad(to.elevation));
    const fits = fitDistance(size, degToRad(to.elevation));
    const distance = wide ? Math.max(fits, Math.min(fits * NEAR, fitDistance(roomNow(), degToRad(to.elevation)))) : fits;
    controls.autoRotate = false;
    swing({ target: center, position: sideOf(to.azimuth, to.elevation, distance).add(center), all: !spot && !meshes.length });
  }

  /** What stands before a part, from where the camera is or is going, turns to glass, as it does for a chosen one; null ends it. "all": everything that hides any of it. */
  function uncover(id, { all = false } = {}) {
    const p = parts.get(id);
    const { azimuth, elevation, distance, target } = bound();
    front = p ? inFrontOf(p, sideOf(azimuth, elevation, distance).add(target), all ? 0 : SPARE) : new Set();
    invalidate();
  }

  // ---------------------------------------------------------------- into a part, and back out
  // A part with a model of its own (made in the same coordinates) is looked into without leaving the scene:
  // a second explorer opens over this one, takes over the camera, and fades in while this one rests.
  // Where that model is made in other coordinates, "openAt" { scale, offset } says how it fits in here.
  const insideOf = (id) => parts.get(id) ?? doors.get(id);
  const fitted = ({ openAt: { scale = 1, offset = [0, 0, 0] } = {} }) => {
    const middle = fromBlender(offset);
    const by = (move) => (from) => ({ ...from, position: move(from.position.clone()), target: move(from.target.clone()) });
    return { outward: by((v) => v.multiplyScalar(scale).add(middle)), inward: by((v) => v.sub(middle).divideScalar(scale)) };
  };
  const pose = () => ({ fov: camera.fov, position: camera.position.clone(), target: controls.target.clone(), shift: state.shift.clone() });
  const takePose = (from) => {
    camera.position.copy(from.position);
    controls.target.copy(from.target);
    state.shift.copy(from.shift);
    applyShift();
    controls.update();
  };
  /** Draw this explorer as its partner is drawn: same moment, same spot. */
  const follow = (time, from) => {
    if (root.hasAttribute('data-resting')) return;
    takePose(from);
    state.shiftGoal.copy(state.shift);
    state.goal = null;
    dirty = true;
    frame(time);
  };
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  /** Into a part or through a door, by its id. "button" fills up while the other model loads; "params" say what to show there (the words of the address). */
  async function enter(id, { past = true, button = statusEl, params = {} } = {}) {
    const p = insideOf(id);
    if (within || inside || !p?.open) return;
    const box = el('main', { class: 'ex-within' });
    const mine = (within = { box, api: null, part: p, button });
    root.querySelector('.ex-failed')?.remove();
    strip('failed');
    root.dataset.entering = '';
    loaded(0, '');
    statusEl.hidden = button !== statusEl;
    button.setAttribute('aria-busy', 'true');
    root.after(box);
    const { inward, outward } = fitted(p);
    const api = await mountExplorer(box, new URL(p.open, base).href, { pose: () => inward(pose()), follow: (time, from) => follow(time, outward(from)), leave: goBack, open, params, progress(share, text) {
      button.style.setProperty('--p', share ?? 0);
      if (within === mine) loaded(share, text);
    } });
    if (!api || within !== mine) {
      // It could not be loaded, or was not waited for.
      api?.dispose();
      box.remove();
      if (within === mine) {
        stay();
        const why = navigator.onLine ? 'Could not load this model.' : 'No internet, and this close-up has not been opened on this computer before.';
        const told = el('p', { class: 'ex-note ex-failed', role: 'alert' }, `${why}${navigator.onLine ? ' Try again.' : ''}`);
        if (button === statusEl) strip('failed', [el('span', {}, why), navigator.onLine ? word('Try again', () => enter(id, { past, params })) : '', word('Close', () => strip('failed', null))]);
        else (button.closest('.ex-acts') ?? button).after(told);
      }
      if (!within) [window.__explorer, document.title] = [publicApi, manifest.title];
      return;
    }
    delete root.dataset.entering;
    button.removeAttribute('aria-busy');
    statusEl.hidden = true;
    if (root.contains(document.activeElement)) (box.querySelector('.ex-sheet:not([inert])') ?? box.querySelector('canvas')).focus({ preventScroll: true });
    const { target, distance, azimuth, elevation } = bound();
    Object.assign(within, { api, from: { target, position: sideOf(azimuth, elevation, distance).add(target) } });
    renderer.setAnimationLoop(null); // from here on it is drawn by the other one's frames
    if (past) {
      const url = new URL(location.href);
      url.search = stateIn(url.searchParams, false);
      url.searchParams.set('in', p.id);
      for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v);
      history.pushState({ within: p.id }, '', url);
    }
    await wait(reduced ? 0 : 450); // the time the crossing takes in the stylesheet
    if (within?.api !== api) return;
    rest(true);
  }
  /** Not in after all: what was on its way is let go. */
  function stay() {
    const { box, button } = within;
    within = null;
    [window.__explorer, document.title] = [publicApi, manifest.title];
    box.remove();
    delete root.dataset.entering;
    button.removeAttribute('aria-busy');
    statusEl.hidden = true;
  }
  /** Out again: as the browser's back button does it, or straight out if this was opened by a link to the part. */
  function goBack() {
    if (history.state?.within) return history.go(-1 - Number(history.state.step ?? 0)); // past the steps that what is open in there has taken
    const url = new URL(location.href);
    url.search = stateIn(url.searchParams, false);
    url.searchParams.delete('in');
    history.replaceState(null, '', url);
    exit();
  }
  /** Where another page of the atlas lies, by its id ("heart", or "body"). */
  function pageUrl(page, params = {}) {
    const url = new URL(`../${page}/`, base);
    for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v);
    return url.href;
  }
  /** Show another model: through a door or a part of the body that leads there, else as a page of its own. params: { part: id }, the words of the address. */
  async function open(page, params = {}) {
    await way.still(); // the search or sheet this was chosen in has closed
    if (inside && page !== manifest.id) return inside.open(page, params);
    if (within && !within.api) return; // one is on its way already
    const door = [...doors.values(), ...parts.values()].find((x) => x.open && new URL(x.open, base).pathname.split('/').at(-2) === page);
    if (within) {
      const { box } = within;
      goBack();
      while (box.isConnected) await wait(50);
    }
    if (page === manifest.id) return params.part ? select(params.part) : params.group ? atlas.showGroup(params.group) : params.sheet === 'terms' ? atlas.terms() : resetView();
    if (door) return enter(door.id, { params });
    location.assign(pageUrl(page, params));
  }
  async function exit() {
    const { box, api, part, from } = within ?? {};
    if (!api) return;
    within = null;
    const { inward, outward } = fitted(part);
    await api.fold();
    takePose(outward(api.pose()));
    state.shiftGoal.copy(state.shift);
    api.cross();
    partner = { follow: (time, from) => api.follow(time, inward(from)) };
    rest(false);
    if (state.sheet && !state.selected) back();
    if (store.get('hint')) hint(false); // read in there
    refit();
    swing(from); // as it was left, with the sheet it was opened from
    box.dataset.leaving = '';
    window.__explorer = publicApi;
    document.title = manifest.title;
    root.querySelector('canvas')?.focus?.();
    await wait(reduced ? 0 : 320);
    partner = null;
    api.dispose();
    box.remove();
  }
  /** While another explorer covers this one it draws nothing and takes no input. */
  const rest = (on) => {
    root.inert = on;
    root.toggleAttribute('data-resting', on);
    renderer.setAnimationLoop(on ? null : frame);
    if (!on) invalidate();
  };
  const goneBack = () => {
    const url = new URLSearchParams(location.search);
    if (within && !within.api) stay(); // back, or its sheet closed, while it was loading
    if (within?.api && url.get('in') !== within.part.id) exit();
    else if (within?.api) within.api.stepped();
    else if (url.has('in')) enter(url.get('in'), { past: false, params: stateIn(url, true) });
    else way.stepped();
  };

  // ---------------------------------------------------------------- pointer: tap to pick
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  function partAt(clientX, clientY) {
    return hitAt(clientX, clientY)?.object.userData.partId ?? null;
  }
  function hitAt(clientX, clientY) {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    // Solid parts first, then the glass ones in front of a chosen part; never the glass that only stands around.
    const seen = pickable.filter((m) => m.visible && !isScenery(parts.get(m.userData.partId)));
    return firstSeen(raycaster.intersectObjects(seen.filter((m) => !isGlass(parts.get(m.userData.partId))), false)) ?? raycaster.intersectObjects(seen, false)[0];
  }
  /** Where a part's middle is on screen, in CSS px. */
  function screenOf(id) {
    const p = parts.get(id);
    return p?.objects.length || p?.spot ? (middleOf(p)?.map(Math.round) ?? null) : null;
  }
  const middleOf = (p) => {
    const c = placeOf(p).center.project(camera);
    const r = renderer.domElement.getBoundingClientRect();
    return c.z < 1 ? [r.left + (c.x * 0.5 + 0.5) * r.width, r.top + (-c.y * 0.5 + 0.5) * r.height] : null;
  };
  /** The thread that a tap means: the nearest one within a fingertip that lies before `hit`. Before a solid part the tap has to come closer: within 1.5 mm of the body, and less where that part lies right behind the thread, or the brain could not be opened any more. */
  const threadAt = (x, y, hit) => {
    let best = null;
    let least = 1;
    const wall = hit ? -hit.point.clone().applyMatrix4(camera.matrixWorldInverse).z : Infinity;
    const r = renderer.domElement.getBoundingClientRect();
    const see = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const near = 0.0015 * camera.projectionMatrix.elements[5] * r.height / 2; // px, one metre away
    const v = new THREE.Vector4();
    const key = [...see.elements, r.width, r.height].join();
    for (const mesh of fine) {
      if (!mesh.visible || isScenery(mesh.userData.part) || (mesh.userData.inner && !mesh.userData.own.chosen.value && camera.position.distanceTo(controls.target) > (DEEP[0] + DEEP[1]) / 2)) continue;
      const { points, part } = mesh.userData;
      const at = (mesh.userData.at ??= new Float32Array(points.length)); // px from the corner of the canvas, and metres away: found again only when the view has changed
      for (let i = 0; mesh.userData.key !== key && i < points.length; i += 3) {
        v.set(points[i], points[i + 1], points[i + 2], 1).applyMatrix4(see);
        at[i] = ((v.x / v.w) * 0.5 + 0.5) * r.width;
        at[i + 1] = (0.5 - (v.y / v.w) * 0.5) * r.height;
        at[i + 2] = v.w;
      }
      mesh.userData.key = key;
      const { array } = mesh.geometry.index;
      for (let s = 0; s < array.length; s += 6) {
        const i = (array[s] / 2) * 3;
        const j = (array[s + 2] / 2) * 3;
        if (Math.min(at[i + 2], at[j + 2]) < camera.near) continue; // behind the viewer
        const ax = at[i] + r.left - x;
        const ay = at[i + 1] + r.top - y;
        const dx = at[j] - at[i];
        const dy = at[j + 1] - at[i + 1];
        const k = clamp(-(ax * dx + ay * dy) / (dx * dx + dy * dy || 1), 0, 1);
        const far = at[i + 2] + k * (at[j + 2] - at[i + 2]);
        const d = Math.hypot(ax + k * dx, ay + k * dy) / (hit ? Math.min(14, near / far) * clamp((wall - far) / 0.04, 0, 1) : 14);
        if (d < least) [best, least] = [part.id, d];
      }
    }
    return best;
  };
  /** A small part is hard to hit, so a tap that misses everything takes the part whose middle is within a fingertip. */
  const partNear = (x, y) => {
    let best = null;
    let reach = 22;
    for (const p of parts.values()) {
      const at = p.objects.length && shown(p) && !isScenery(p) && p.cover.value > 0 ? middleOf(p) : null; // not what has yet to come or has cleared away
      const d = at ? Math.hypot(at[0] - x, at[1] - y) : Infinity;
      if (d < reach) [best, reach] = [p.id, d];
    }
    return best;
  };
  /** What a tap or a click at a point of the page chooses, and so what the mouse lights up there. */
  const pickAt = (x, y) => {
    const hit = hitAt(x, y);
    return atlas.pointAt?.(x, y) ?? nameAt(x, y) ?? threadAt(x, y, hit) ?? hit?.object.userData.partId ?? partNear(x, y);
  };
  const press = { id: null, x: 0, y: 0, t: 0, many: false, count: 0 };
  renderer.domElement.addEventListener('pointerdown', (e) => {
    press.count++;
    press.many = press.count > 1;
    if (press.count === 1) Object.assign(press, { id: e.pointerId, x: e.clientX, y: e.clientY, t: e.timeStamp });
  });
  const release = (e) => {
    press.count = Math.max(0, press.count - 1);
    const still = e.type === 'pointerup' && e.pointerId === press.id && !press.many && Math.hypot(e.clientX - press.x, e.clientY - press.y) <= SLOP && e.timeStamp - press.t <= 600;
    const id = still && pickAt(e.clientX, e.clientY);
    hint(false); // only now: the model moves into the room the tip leaves
    if (!still) return;
    if (!wide() && steps.pad.open()) steps.pad.close(); // it lies over the model there
    else if (taps) taps(id, e.clientX, e.clientY);
    else if (taps === false) return;
    else if (id) select(id);
    else stepBack(['search', 'pad', 'sheet']);
  };
  renderer.domElement.addEventListener('pointerup', release);
  renderer.domElement.addEventListener('pointercancel', release);
  const hoverEnd = () => {
    hover.on = hover.pending = false;
    pointAt(null);
  };
  renderer.domElement.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch') return;
    if (e.buttons !== 0) return Math.hypot(e.clientX - press.x, e.clientY - press.y) > SLOP ? hoverEnd() : undefined; // the model is being turned
    Object.assign(hover, { x: e.clientX, y: e.clientY, on: true, pending: true });
    const [right, low] = [e.clientX > view[0] - 270, e.clientY > view[1] - 70]; // near these edges the name goes on the other side of the mouse
    tagEl.style.transform = `translate(${e.clientX + (right ? -12 : 16)}px, ${e.clientY + (low ? -12 : 18)}px) translate(${right ? '-100%' : '0'}, ${low ? '-100%' : '0'})`;
  });
  renderer.domElement.addEventListener('pointerleave', hoverEnd);
  controls.addEventListener('start', () => {
    state.goal = null;
    state.follow = false;
    landed = ++turning;
    controls.autoRotate = false;
    held = true;
    grip.copy(camera.position);
  });
  controls.addEventListener('end', () => {
    held = false;
    if (camera.position.distanceTo(grip) > 5e-3 * camera.position.distanceTo(controls.target)) turned(); // more than the tremor of a tap
  });
  renderer.domElement.addEventListener('wheel', () => hint(false), { passive: true });
  controls.addEventListener('change', invalidate); // the wheel and a pinch move the camera between frames
  const watcher = new ResizeObserver(() => {
    const [r, now] = [stageEl.getBoundingClientRect(), renderer.getSize(new THREE.Vector2())];
    if (Math.max(1, r.width) !== now.x || Math.max(1, r.height) !== now.y) resize(); // not at its first look: that would undo the hand-over from the picture
  });
  watcher.observe(stageEl);

  // ---------------------------------------------------------------- go
  resize();
  const opening = () => openingView(Number(query.get('explode') ?? query.get('apart')) > 0); // a link to the model taken apart shows it from the side meant for that
  let o = opening();
  controls.target.copy(o.target);
  camera.position.copy(o.position);
  state.shift.copy(state.shiftGoal);
  applyShift();
  if (inside) {
    takePose(inside.pose());
    state.goal = overview();
  }
  const settle = () => {
    // The model settles in: it takes the place of its picture, just as large, and goes to its own from there. Without one, or seen from another side, the camera eases the last tenth of the way.
    const r = posterEl?.getBoundingClientRect();
    const { azimuth = 35, elevation = 20 } = systemOf.get(whole)?.view ?? manifest.camera ?? {};
    let start = o.distance * 1.1;
    if (r && posterEl.naturalWidth && o.position.clone().sub(o.target).angleTo(sideOf(azimuth, elevation, 1)) < 0.01) {
      const was = [free.w, free.h, camera.aspect];
      [free.w, free.h, camera.aspect] = [1, POSTER, r.width / r.height];
      start = (fitDistance(restSphere, elevationNow()) * view[1]) / r.height;
      [free.w, free.h, camera.aspect] = was;
      state.shift.set(view[0] / 2 - (r.left - root.offsetLeft + r.width / 2), view[1] / 2 - (r.top + r.height / 2));
      applyShift();
      stageEl.style.transition = 'none';
    }
    camera.position.sub(o.target).setLength(start).add(o.target);
    state.goal = { target: o.target.clone(), distance: o.distance };
    controls.update();
  };
  controls.update();
  Object.assign(atlas.three, { renderer, scene, camera, controls, model, invalidate });
  for (const g of (await study)?.groups ?? []) if ((g.page ?? 'body') === manifest.id) groupsOf.set(g.id, g.ids);
  // Build the shaders before the first frame, so the model does not appear and then hitch; those for fading and
  // dimming too, so that the first tap does not either.
  if (renderer.extensions.has('KHR_parallel_shader_compile')) {
    for (const mesh of allMeshes) mesh.material = twinsOf(mesh);
    await renderer.compileAsync(scene, camera);
    dress();
    await renderer.compileAsync(scene, camera);
    // What the first tap draws, drawn once out of sight: the outline, the glass, and all but the chosen part darkened.
    await renderer.compileAsync(new THREE.Scene().add(new THREE.Mesh(edge.geometry, glass), new THREE.Mesh(edge.geometry, edge.material)), camera);
    for (const mesh of allMeshes) {
      mesh.material = Array.isArray(mesh.userData.orig) ? twinsOf(mesh) : twinOf(mesh.userData.orig, dimmed);
      mesh.layers.enable(1);
    }
    renderer.render(scene, camera);
    drawOutline();
    dress();
  }
  if (!inside) { // the window may have been turned meanwhile
    o = opening();
    camera.position.sub(controls.target).setLength(o.distance).add(o.target);
    controls.target.copy(o.target);
  }
  if (!inside && !reduced && !query.has('still')) settle(); // only now: the picture has been moving meanwhile
  renderer.setAnimationLoop(frame);
  stands = true;
  if (query.has('explode')) setExplode(query.get('explode'));
  const [askedSystem, askedPart, askedLens] = ['system', 'part', 'lens'].map((word) => query.get(word));
  if (askedSystem) askedSystem === whole || systemOf.has(askedSystem) ? showSystem(askedSystem, true, !query.has('az')) : atlas.astray('system', askedSystem);
  if (eager) state.sheet === 'part' && catchUp(); // closed again meanwhile, it stays closed
  else if (askedPart) parts.has(askedPart) ? select(askedPart) : atlas.astray('part', askedPart);
  else if (askedLens) {
    const lens = lenses.find((l) => l.id === askedLens);
    if (lens) showLens(lens, lens.options.find((x) => x.id === query.get('option')) ?? null);
    else atlas.astray('lens', askedLens);
  } else if (query.get('sheet') === 'parts') steps.search.show?.();
  else if (query.get('sheet') === 'about') atlas.about();
  else if (query.get('sheet') === 'terms') atlas.terms();
  emit('ready');
  if (inside) {
    takePose(inside.pose()); // it may have been turned while this was loading
    state.goal = overview();
    partner = inside;
  }
  if (query.get('view')) {
    // A word group and the pulling apart lead the camera to a side of their own: the one asked for comes after that, unless the viewer has turned the model meanwhile.
    let due = true;
    const arrive = () => {
      if (!due || state.e !== state.explode) return;
      due = false;
      if (!state.turned) lookFrom(query.get('view'));
    };
    Promise.resolve(atlas.opening).catch(() => {}).then(() => {
      on('rest', arrive);
      arrive();
    });
  }
  root.dataset.ready = '';
  if (posterEl) wait(stageEl.style.transition ? 60 : 400).then(() => posterEl.remove()); // a moment after the first picture, or once the stage has faded in over it
  tellLost();
  soonEl.replaceChildren();
  say([`${manifest.title} is ready`, parts.get(state.selected)?.name ?? strips.get('failed')?.[0].textContent].filter(Boolean).join('. '));
  wait(200).then(() => (statusEl.hidden = !statusEl.hasAttribute('aria-busy'))); // once it has faded, as long as no other model is on its way
  changed();
  if (fineLate) {
    growThreads()
      .catch((e) => console.warn('No fine branches:', e))
      .finally(() => {
        fineLate = false;
        dress();
      });
  }
  invalidate();

  // On paper: the model on white with the names it has on the screen, then what the open sheet says, then where it comes from. The rest is in the stylesheet.
  const paper = [el('div', { class: 'ex-paper', 'aria-hidden': 'true' }), el('p', { class: 'ex-paper', 'aria-hidden': 'true' })];
  root.append(...paper);
  addEventListener('beforeprint', () => {
    if (root.inert) return;
    const { background } = scene;
    scene.background = null;
    renderer.render(scene, camera);
    if (state.dim > 0) drawOutline();
    scene.background = background;
    invalidate();
    const [left, right, top, bottom] = ['left', 'right', 'top', 'bottom'].map((at) => parseFloat(root.style.getPropertyValue(`--free-${at}`)) || 0);
    const scale = renderer.getPixelRatio();
    const picture = el('canvas', { width: (view[0] - left - right) * scale, height: (view[1] - top - bottom) * scale });
    const pen = picture.getContext('2d');
    pen.scale(scale, scale);
    pen.translate(-left, -top);
    pen.drawImage(renderer.domElement, 0, 0, view[0], view[1]);
    Object.assign(pen, { textAlign: 'center', textBaseline: 'middle', lineJoin: 'round', lineWidth: 4, strokeStyle: '#fff' });
    const away = getComputedStyle(labelsEl).opacity === '0'; // while a part is chosen
    for (const node of root.querySelectorAll('.ex-label:not([data-off]), .ex-point:not([data-off]) > span')) {
      const { font, visibility } = getComputedStyle(node);
      if (visibility === 'hidden' || (away && labelsEl.contains(node))) continue;
      const r = node.getBoundingClientRect();
      const [x, y] = [r.left + r.width / 2, r.top + r.height / 2];
      pen.font = font;
      pen.strokeText(node.textContent, x, y);
      pen.fillText(node.textContent, x, y);
      if (labelsEl.contains(node)) pen.fillRect(x - 2 - (parseFloat(node.style.getPropertyValue('--aside')) || 0), 'low' in node.dataset ? r.top - 8 : r.bottom + 4, 4, 4); // the place it means
    }
    paper[0].replaceChildren(el('p', {}, modelName), picture);
    paper[1].textContent = `${NAME}, ${location.href}. Printed ${day(new Date())}. Made with help from AI tools; not yet reviewed by an anatomist. Credits and licenses: ${LICENCES}`;
  }, { signal: gone.signal });

  const publicApi = {
    atlas, // for tests that need more than what stands here
    select,
    system: showSystem,
    toggle: toggleSystem,
    hide,
    undo,
    showAll,
    alone,
    enter,
    open,
    pose,
    follow,
    /** Stop drawing by itself: from now on it is drawn along with its partner. */
    cross() {
      partner = null;
      renderer.setAnimationLoop(null);
    },
    /** Put everything back in place, before going back out: whole, nothing chosen. */
    async fold() {
      const [apart, at] = [state.e, pose()];
      putBack();
      landed = ++turning;
      takePose(at); // the camera stays: it is about to be handed over
      state.goal = null;
      if (!reduced) await wait(Math.min(700, apart * STAGE_MS * stages.length + 160));
    },
    dispose() {
      gone.abort();
      watcher.disconnect();
      renderer.setAnimationLoop(null);
      controls.dispose();
      for (const mesh of allMeshes) mesh.geometry.dispose();
      mask.dispose();
      renderer.dispose();
      renderer.forceContextLoss(); // browsers allow only a few of these at once
      root.replaceChildren();
      if (!inside) document.title = pageTitle;
    },
    setExplode,
    showParts: () => steps.search.show?.(),
    showAbout: () => atlas.about(),
    resetView,
    back,
    stepped: () => way.stepped(),
    lens(lensId, optionId) {
      const lens = lenses.find((l) => l.id === lensId);
      if (lens) showLens(lens, lens.options.find((x) => x.id === optionId) ?? null);
    },
    /** Where a part's middle is on screen, in CSS px: for tests that tap it. */
    screenOf(id) {
      return screenOf(id);
    },
    partAt,
    pickAt,
    three: { renderer, scene, camera, controls, model, invalidate },
    state: () => ({
      selected: state.selected,
      explode: Number(state.e.toFixed(3)),
      stage: state.stage,
      stages: stages.map((stage) => stage.name),
      sheet: state.sheet,
      system: named(),
      on: [...state.on],
      off: [...state.off],
      hidden: [...state.hidden],
      only: state.only?.part ?? null,
      open: Object.keys(steps).find((name) => steps[name].open()) ?? null, // what going back would close
      within: within?.api ? within.part.id : null,
      lens: state.lens ? [state.lens.lens.id, state.lens.option?.id ?? null] : null,
      glass: [...parts.values()].filter((p) => isGlass(p) && shown(p)).map((p) => p.id),
      settled: !state.goal && turning === landed && [...parts.values()].every((p) => p.seen === (shown(p) ? 1 : 0) && p.glass === (isGlass(p) ? 1 : 0)) && state.e === state.explode && state.shift.equals(state.shiftGoal) && !fineLate && state.fine === (showsFine() ? 1 : 0) && !('unsettled' in root.dataset),
      parts: parts.size,
      partsMissingFromModel: missing,
      partsMissingFromManifest: [...unlisted],
      meshes: allMeshes.length,
      triangles: Math.round(allMeshes.reduce((n, m) => n + (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3, 0)),
      drawCalls: renderer.info.render.calls,
      textures: renderer.info.memory.textures,
    }),
  };
  window.__explorer = publicApi;
  if (!inside && asked.get('in')) insideOf(asked.get('in'))?.open ? enter(asked.get('in'), { past: false, params: stateIn(asked, true) }) : atlas.astray('in', asked.get('in'));
  return publicApi;
}
