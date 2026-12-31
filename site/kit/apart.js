// Pull apart. An organ page has stages of its own: a slider in the strip with a tick where each stage ends, and buttons from
// stop to stop. The body is laid out here: all of it as one figure for each system, or one system as its parts, each moved
// straight out from the middle of its region (study.json) as far as it takes to lie free, with a line back to its place.
import * as THREE from 'three';
import { el, icon, read, stem } from './atlas.js';

const FINE = 1000;
const OUT_MS = 1100; // from whole to all the way out
const LINE = '#8fa9b5'; // from a part back to its place
const DEEPER = 2.5; // how much farther from each other the parts lie from front to back, for whoever turns them
// The grid on which it is worked out which place is free: metres a cell, cells across and up, the middle line, the soles.
const CELL = 0.01;
const [ACROSS, UP] = [800, 900];
const [MID, FLOOR] = [ACROSS / 2, UP / 3];
// How the parts of a system spread in a wide window and on a phone: how far out from the middle of their region they want to go
// at least, and how dear a way sideways is for them (in a limb, in the trunk) and for a whole region, one way up or down being 1.
const SPREAD = { wide: { out: 1.7, limb: 0.15, trunk: 0.12, side: 0.2 }, narrow: { out: 1.2, limb: 0.4, trunk: 0.12, side: 2 } };
// The regions from the chest outward: the one each hangs on, and whether it may move up from there (1), down (-1) or either way (0).
const BODY = [['chest', null, 0], ['neck', 'chest', 1], ['head', 'neck', 1], ['abdomen', 'chest', -1], ['pelvis', 'abdomen', -1], ['shoulder', 'chest', 0], ['arm', 'shoulder', -1], ['forearm', 'arm', -1], ['hand', 'forearm', -1], ['thigh', 'pelvis', -1], ['knee', 'thigh', -1], ['leg', 'knee', -1], ['foot', 'leg', -1]];
/** Of organ pages: how many stages lay the organ itself in pieces, where the button stops; what comes after are enlarged samples. For a manifest without "liftTo". */
const LIFT_TO = { knee: 4, ear: 1, pancreas: 4, stomach: 5, liver: 3, lungs: 1, 'lymph-node': 4 };
const THIN = ['nervous', 'circulatory', 'lymphatic']; // systems of thin threads: their parts shine brighter, the farther apart they are
const MANY = 150; // so many parts are but splinters on a phone when all the way apart: there the button stops half way
const STRIP = 60; // px the strip takes from the model once it is there
const { clamp, lerp, smoothstep } = THREE.MathUtils;

export function mountApart(atlas) {
  const { root, slots, steps, manifest, state, parts, systems, systemOf, home, query } = atlas;
  const button = slots.apart;
  button.hidden = !manifest.groups?.length && !home;
  atlas.liftTo = manifest.liftTo ?? LIFT_TO[manifest.id];
  let ready = false;
  let stops = [0, 1];
  let sliding = false; // under the finger; dragged to nothing, it closes once the finger lifts
  let laid = null; // on the body: how it is laid out now, by figures() or pieces()
  let waiting = false; // pressed before the model is there
  let next = null; // on the body: how far apart to go again once it is together, when what is on show has changed

  const range = el('input', { type: 'range', min: '0', max: String(FINE), 'aria-label': 'How far apart' });
  const ticks = el('div', { class: 'ex-ticks', 'aria-hidden': 'true' });
  const name = el('span', { class: 'ex-stop' });
  /** To where the slider or a button asks for; not while the body is laid out anew. */
  const go = (to, sliding) => {
    if (next !== null) return;
    atlas.setExplode(to, sliding);
    if (!sliding) announce(to);
  };
  /** How far apart that is, in words: the stop of an organ, the share of a body. */
  const saying = (to) => {
    const stages = atlas.stages();
    const i = stages.findIndex((s) => s.to >= to - 1e-3);
    if (!to) return 'Put back';
    if (!laid && stages[i]?.name) return `${stages[i].name}, ${i + 1} of ${stages.length}`;
    return `${laid ? `${laid.figures ? 'The systems side by side' : laid.title}, ` : ''}${Math.round(to * 100)} percent apart`;
  };
  const announce = (to) => document.activeElement !== range && atlas.say(saying(to)); // the slider tells its own value
  const step = (by) => land(by > 0 ? (stops.find((at) => at > state.explode + 1e-3) ?? 1) : (stops.findLast((at) => at < state.explode - 1e-3) ?? 0));
  /** To a stop; to the last one back together, as "Put back" does it, for the view to come back too. */
  const land = (to) => (to || home ? go(to) : pull(false));
  const row = [
    el('button', { class: 'ex-word', type: 'button', 'aria-label': 'One step back together', onclick: () => step(-1) }, icon('minus')),
    el('div', { class: 'ex-slide' }, name, ticks, range),
    el('button', { class: 'ex-word', type: 'button', 'aria-label': 'One step further apart', onclick: () => step(1) }, icon('plus')),
  ];
  // Beside the slider there is room for one word more: to bring back what is put away, or all but the part or word group shown alone.
  const undo = atlas.word('Undo', () => atlas.undo());
  const rest = atlas.word('Show the rest', () => atlas.alone(null));
  range.addEventListener('input', () => {
    if (next !== null) return;
    sliding = true;
    go(Number(range.value) / FINE, true);
  });
  range.addEventListener('change', () => {
    // Let go beside a stop, or while something is still dissolving, it lands on the stop.
    sliding = false;
    const v = Number(range.value) / FINE;
    const stop = stops.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a));
    const dissolving = [...parts.values()].some((p) => atlas.wayOf(p, v)[1] % 1);
    land(dissolving || Math.abs(stop - v) < 0.02 ? stop : v);
  });
  range.addEventListener('keydown', (e) => {
    const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (!by && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    if (by) step(by);
    else land(e.key === 'End' ? 1 : 0);
  });

  let from = manifest.camera ?? {}; // the side the whole was seen from
  /** Apart (all the way, or to the stop "liftTo"), turning to the side it is best seen from ("apartView"), or whole again, as it was seen before. */
  const pull = (yes) => {
    if (yes && !open()) from = atlas.side();
    if (home && yes) return out();
    if (home) {
      together();
      if (!state.selected) atlas.look(null, from);
      return announce(0);
    }
    go(yes ? (stops[atlas.liftTo] ?? 1) : 0);
    const side = yes ? manifest.apartView : from;
    if (side && !state.selected) atlas.look(null, { azimuth: side.azimuth ?? 35, elevation: side.elevation ?? 20 });
  };
  const open = () => state.explode > 0 || sliding || next !== null;
  steps.apart = { open, close: () => pull(false) };
  button.addEventListener('click', () => {
    if (steps.pad.open()) steps.pad.close(); // it would lie over the pieces
    if (ready) return pull(!open());
    waiting = !waiting;
    tell();
  });

  const tell = () => {
    const on = open();
    button.lastChild.textContent = on ? 'Put back' : 'Pull apart';
    button.toggleAttribute('data-on', on || waiting);
    button.setAttribute('aria-busy', String(waiting));
    if (!sliding) range.value = String(Math.round((state.explode || 1) * FINE));
    row[1].style.setProperty('--f', String(Number(range.value) / FINE));
    range.setAttribute('aria-valuetext', saying(Number(range.value) / FINE));
    const stages = atlas.stages();
    const now = stages[state.stage];
    name.textContent = laid?.title ?? (now?.name ? `${now.name}, ${state.stage + 1} of ${stages.length}` : '');
    if (!on && row.some((node) => node.contains(document.activeElement))) button.focus();
    atlas.strip('apart', on ? [...row, ...(state.only?.part || state.only?.title ? [rest] : state.hidden.size ? [undo] : [])] : null);
  };
  atlas.on('change', tell);
  atlas.on('stage', tell);
  atlas.address.apart = () => (state.explode ? String(Number(state.explode.toFixed(3))) : null);
  atlas.on('ready', () => {
    const stages = atlas.stages();
    button.hidden = !stages.length && !home;
    stops = home ? [0, 0.25, 0.5, 0.75, 1] : [0, ...stages.map((s) => s.to)];
    if (!home) ticks.append(...stops.slice(1, -1).map((at) => el('i', { style: `--at:${at}` })));
    ready = true;
    const pressed = waiting;
    waiting = false;
    if (pressed) return pull(true);
    if (!query.has('apart')) return;
    if (home) atlas.opening = Promise.resolve(atlas.opening).then(() => out(Number(query.get('apart')) || 1));
    else if (stages.length) atlas.setExplode(query.get('apart'));
  });
  if (!home) return;

  // ---------------------------------------------------------------- the body
  atlas.on('ready', () => read('study.json').catch(() => {})); // so that it is there at the first press
  const figs = root.insertBefore(el('div', { class: 'ex-figs' }), slots.view);
  const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
  const solids = [...parts.values()].filter((p) => !p.point && !p.ghost);
  const skin = [...parts.values()].find((p) => p.ghost);
  let glass = null; // of the outline round every figure
  const boxOf = (p) => p.objects.reduce((box, o) => box.expandByObject(o), new THREE.Box3());

  /** All systems side by side, each a whole figure with its name. They keep facing the viewer: turned, each turns about itself. */
  function figures() {
    const { scene, camera, controls, renderer } = atlas.three;
    const list = systems.filter((s) => s.id !== home && atlas.eye(s.id));
    const box = boxOf(skin);
    const [size, middle] = [box.getSize(V()), box.getCenter(V())];
    const lanes = Math.min(list.length, atlas.wide() ? 6 : 4);
    const [across, down] = atlas.free();
    // On a phone the view block stands in the corner at the bottom right: the last row leaves that place free, and on a short one, where the block is higher than a row, all rows but the first.
    const short = !atlas.wide() && slots.view.offsetHeight > (down - STRIP) / Math.ceil(list.length / lanes);
    const later = short ? lanes - 1 : lanes;
    const rows = 1 + Math.ceil((list.length - lanes) / later);
    // One cell is a figure with its name under it. In width the cells fill the room the page leaves, so that the names have theirs.
    const h = size.y * 1.13;
    const w = clamp((((across * 0.96) / (down - STRIP)) * rows * h) / lanes, size.x * 1.06, size.x * 2.6);
    const cells = new Map(list.map((s, i) => {
      const at = i < lanes ? 0 : 1 + Math.floor((i - lanes) / later);
      const inRow = atlas.wide() ? Math.min(lanes, list.length - at * lanes) : lanes; // on a phone every row starts at the left
      return [s.id, { id: s.id, name: s.name, x: ((at ? (i - lanes) % later : i) - (inRow - 1) / 2) * w, y: ((rows - 1) / 2 - at) * h, offset: V(), kin: [] }];
    }));
    const cellOf = (p) => cells.get(p.own.find((id) => cells.has(id)));
    const all = [...solids, skin].filter((p) => p.meshes.length && cellOf(p));
    for (const p of all) cellOf(p).kin.push(p);

    // A part of two systems stands in both figures, and round every figure is the outline of the body.
    const copies = [];
    const copy = (p, material, cell) => {
      for (const mesh of p.meshes) {
        const twin = new THREE.Mesh(mesh.geometry, material ?? mesh.userData.orig);
        twin.matrixAutoUpdate = false;
        copies.push({ p, cell, twin, rest: mesh.matrixWorld.clone() });
        scene.add(twin);
      }
    };
    for (const p of all) for (const id of p.own) if (cells.has(id) && cells.get(id) !== cellOf(p)) copy(p, null, cells.get(id));
    glass ??= skin.shell?.clone();
    if (glass) for (const cell of cells.values()) if (!skin.own.includes(cell.id)) copy(skin, glass, cell);

    const lift = () => all[0].lift;
    const face = () => {
      const turn = Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z);
      for (const c of cells.values()) c.offset.set(Math.cos(turn) * c.x, c.y, -Math.sin(turn) * c.x);
    };
    const place = () => {
      face();
      for (const p of all) {
        for (const m of p.moves) {
          m.away.copy(m.rest).add(cellOf(p).offset);
          m.o.position.lerpVectors(m.rest, m.away, p.lift);
        }
      }
    };
    face();
    for (const cell of cells.values()) {
      cell.node = el('button', { class: 'ex-fig', type: 'button', onclick: () => enter(cell.id) }, cell.name);
      figs.append(cell.node);
    }
    const press = [0, 0]; // where the finger or the mouse went down
    const pressed = (e) => ([press[0], press[1]] = [e.offsetX, e.offsetY]);
    /** A tap on a figure, or between its bones. */
    const tap = () => {
      for (const cell of cells.values()) {
        const at = middle.clone().add(cell.offset);
        const [x, y] = atlas.onScreen(at);
        const meter = Math.abs(atlas.onScreen(at.setY(at.y + 1))[1] - y);
        if (Math.abs(press[0] - x) < (w / 2) * meter && Math.abs(press[1] - y) < (h / 2) * meter) return enter(cell.id);
      }
    };
    // The skin is solid in its own figure only: on the way out it would hide all the others.
    let skinned = null;
    const dress = () => {
      if (skinned === state.e > 0.6) return;
      skinned = state.e > 0.6;
      atlas.isolate(all.filter((p) => p !== skin || skinned).map((p) => p.id), { around: false });
    };
    return {
      figures: true,
      title: `${atlas.clicks() ? 'Click' : 'Tap'} a system to see it alone`,
      plan: {
        ms: OUT_MS,
        offset: (p) => cellOf(p)?.offset,
        kin: (p) => cellOf(p)?.kin,
        room(e) {
          const k = smoothstep(e, 0, 1);
          const [wide, high] = [lerp(size.x, lanes * w, k), lerp(size.y, rows * h, k)];
          return { center: middle.clone(), radius: Math.hypot(wide, high) / 2, h: high / 2, flat: [wide / 2, size.z / 2], corner: lerp(size.y, (short ? rows - 1 : list.length % lanes ? 1 : 0) * h, k) }; // corner: how high the rows stand that leave the view block its place
        },
      },
      start() {
        controls.addEventListener('change', place);
        renderer.domElement.addEventListener('pointerdown', pressed, true);
        scene.onBeforeRender = () => {
          for (const { p, cell, twin, rest } of copies) {
            twin.matrix.makeTranslation(cell.offset.clone().multiplyScalar(lift())).multiply(rest);
            twin.matrixWorld.copy(twin.matrix);
            twin.visible = p === skin || p.seen === 1;
          }
          if (glass) glass.uniforms.strength.value = 0.5 * smoothstep(lift(), 0.1, 0.7);
        };
        atlas.nameOnly([]);
        atlas.taps(tap);
        dress();
      },
      frame() {
        if (!laid.freed) dress();
        figs.style.opacity = smoothstep(lift(), 0.7, 1);
        for (const { node, offset } of cells.values()) {
          const foot = middle.clone().addScaledVector(offset, lift());
          const [x, y] = atlas.onScreen(foot.setY(foot.y - size.y / 2));
          node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -24px)`;
        }
      },
      free() {
        figs.inert = true;
        atlas.taps(null);
        atlas.nameOnly(null);
        if (!state.only?.part) atlas.isolate(null);
      },
      end() {
        controls.removeEventListener('change', place);
        renderer.domElement.removeEventListener('pointerdown', pressed, true);
        for (const { twin } of copies) scene.remove(twin);
        figs.replaceChildren();
        figs.inert = false;
      },
    };
  }

  // ---- one system, or one word group, part by part
  /** Which region a part lies in; a region with two sides counts as two. */
  const regionsOf = ({ list, of }) => {
    const region = new Map(Object.entries(of).flatMap(([id, ids]) => ids.map((x) => [x, id])));
    const sided = new Set(list.filter((r) => r.sides).map((r) => r.id));
    return (p) => {
      const id = region.get(p.id) ?? region.get(stem(p.id)); // written without the side
      return sided.has(id) ? `${id}-${/(^|-)left-/.test(p.id) ? 'left' : 'right'}` : id;
    };
  };

  /** One system, or the word group on show (no id): its parts move out of the middle of their region until each lies free, with a line back to its place. */
  function pieces(id, regionOf) {
    const { scene } = atlas.three;
    const group = id ? null : state.only;
    const mine = (p) => (group ? group.ids.has(p.id) : p.own.includes(id));
    const solid = (p) => (group ? mine(p) : p.own.some((x) => state.on.has(x)));
    const glass = (p) => !group && [...state.on].some((x) => systemOf.get(x)?.through?.some((y) => y === p.id || p.own.includes(y)));
    const { layout, room } = pack(solids.filter((p) => p.meshes.length && (solid(p) || glass(p))), mine, solid, regionOf); // hidden ones too: they may come back
    const moved = [...layout.values()].filter((l) => mine(l.p));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(moved.flatMap((l) => [...l.center, ...l.center]), 3));
    geometry.setAttribute('way', new THREE.Float32BufferAttribute(moved.flatMap((l) => [...l.shift, ...l.offset]), 3));
    const lines = new THREE.LineSegments(geometry, new THREE.ShaderMaterial({
      uniforms: { k: { value: 0 }, color: { value: new THREE.Color(LINE).convertLinearToSRGB() } },
      vertexShader: 'attribute vec3 way; uniform float k; void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position + way * k, 1.0); }',
      fragmentShader: 'uniform vec3 color; uniform float k; void main() { gl_FragColor = vec4(color, 0.2 * k); }',
      transparent: true,
      depthWrite: false,
    }));
    lines.frustumCulled = false;
    const change = () => {
      geometry.setIndex(moved.flatMap(({ p }, i) => (atlas.solid(p) ? [2 * i, 2 * i + 1] : [])));
      atlas.three.invalidate();
    };
    return {
      title: group ? group.title[0].toUpperCase() + group.title.slice(1) : (systemOf.get(id).title ?? systemOf.get(id).name),
      many: moved.length > MANY,
      plan: { ms: OUT_MS, bright: (id ? THIN.includes(id) : moved.every((l) => THIN.includes(l.p.own[0]))) ? 2 : 1, offset: (p) => layout.get(p.id)?.offset, room: (e) => (state.only?.part ? null : room(smoothstep(e, 0, 1))) },
      start() {
        change();
        scene.add(lines);
        scene.onBeforeRender = () => {
          const { lift } = moved[0].p;
          lines.material.uniforms.k.value = lift;
          if (skin.shell) skin.shell.uniforms.strength.value = 0.6 * (1 - smoothstep(lift, 0, 0.35)); // the outline of the body, which the parts leave
        };
      },
      change,
      end() {
        scene.remove(lines);
        geometry.dispose();
        lines.material.dispose();
      },
    };
  }

  /** The cells of the grid that a part covers, seen from the front, as numbers x + y * ACROSS. The body stands in the middle, its soles at a third of the height. */
  const cellsOf = (p) => {
    const cells = new Set();
    const v = V();
    for (const mesh of p.meshes) {
      const at = mesh.geometry.attributes.position;
      for (let i = 0; i < at.count; i++) {
        v.fromBufferAttribute(at, i).applyMatrix4(mesh.matrixWorld);
        cells.add(Math.round(v.x / CELL) + MID + (Math.round(v.y / CELL) + FLOOR) * ACROSS);
      }
    }
    return [...cells];
  };
  const things = new Map(); // of every part looked at so far
  const thingOf = (p) => {
    if (!things.has(p.id)) {
      const cells = cellsOf(p);
      const box = boxOf(p);
      const mid = [0, 0];
      for (const c of cells) {
        mid[0] += (c % ACROSS) / cells.length;
        mid[1] += Math.floor(c / ACROSS) / cells.length;
      }
      things.set(p.id, { p, cells, mid, tall: box.max.y - box.min.y, center: V((mid[0] - MID) * CELL, (mid[1] - FLOOR) * CELL, box.getCenter(V()).z) });
    }
    return { ...things.get(p.id), at: null };
  };
  /** Steps on the grid, the nearest first; x and y say how dear a step sideways or up is. */
  const known = new Map();
  const waysOut = (far, x, y, by = 2) => {
    const key = [far, x, y, by].join();
    if (known.has(key)) return known.get(key);
    const ways = [];
    for (let b = -far; b <= far; b += by) for (let a = -far; a <= far; a += by) ways.push([a, b, a * a * x + b * b * y]);
    known.set(key, ways.sort((a, b) => a[2] - b[2]));
    return ways;
  };
  const ring = (n) => Array.from({ length: (2 * n + 1) ** 2 }, (_, i) => (i % (2 * n + 1)) - n + (Math.floor(i / (2 * n + 1)) - n) * ACROSS);
  /** Take a place on the grid, with some air around it. */
  const take = (grid, cells, [x, y], air) => {
    for (const c of cells) for (const d of air) grid[c + x + y * ACROSS + d] = 1;
  };
  /** Is this place free, but for a share of the part that may lie over or under others? */
  const isFree = (grid, cells, [x, y], share) => {
    let left = cells.length * share;
    for (const c of cells) if (grid[c + x + y * ACROSS] && --left < 0) return false;
    return true;
  };
  const other = (id) => id.replace(/(^|-)(left|right)(?=-|$)/, (_, dash, side) => `${dash}${side === 'left' ? 'right' : 'left'}`);

  /**
   * Where every part of a system goes, worked out on a grid seen from the front: { layout: Map of id to { p, center, shift, offset },
   * room(k) }. shift: how far its region goes; offset: how far it goes itself, that included. What is shown for company only
   * (the bones among muscles) keeps its place in its region.
   */
  function pack(shown, mine, solid, regionOf) {
    const spread = SPREAD[atlas.wide() ? 'wide' : 'narrow'];
    const alone = !shown.some((p) => solid(p) && !mine(p)); // no company: the parts keep their height in the region
    const blocks = new Map();
    for (const p of shown) {
      const id = regionOf(p);
      if (!blocks.has(id)) blocks.set(id, { id, things: [], at: [0, 0] });
      blocks.get(id).things.push(thingOf(p));
    }
    const [limb, trunk, column] = [waysOut(90, spread.limb, 1), waysOut(90, spread.trunk, 1), waysOut(90, 6, 1, 1)];
    const air = ring(1);

    // Each region by itself: every part takes the nearest free place, out from the middle. Pairs mirror each other.
    const solve = (b) => {
      const grid = new Uint8Array(ACROSS * UP);
      const sided = /-(left|right)$/.test(b.id);
      const all = b.things.reduce((n, t) => n + t.cells.length, 0);
      b.mid = [0, 1].map((k) => b.things.reduce((n, t) => n + (t.mid[k] * t.cells.length) / all, 0));
      if (!sided) b.mid[0] = MID;
      const byId = new Map(b.things.map((t) => [t.p.id, t]));
      for (const t of b.things) {
        if (mine(t.p) && solid(t.p)) continue;
        t.at = [0, 0];
        if (solid(t.p)) take(grid, t.cells, t.at, air);
      }
      const pairOf = (t) => (sided || other(t.p.id) === t.p.id ? null : byId.get(other(t.p.id)));
      const central = (t) => !sided && !pairOf(t) && Math.abs(t.mid[0] - MID) < 3;
      const small = (t) => central(t) && t.tall < 0.12; // a vertebra and the like: they stay in line, one over the other
      const todo = b.things.filter((t) => !t.at);
      const isVertebra = (t) => small(t) && /^(atlas|axis)$|vertebra$/.test(t.p.id);
      const spine = todo.filter(isVertebra).sort((a, c) => a.mid[1] - c.mid[1]); // from below upward, before all else
      const order = [...spine, ...todo.filter((t) => central(t) && !isVertebra(t)).sort((a, c) => a.tall - c.tall), ...todo.filter((t) => !central(t)).sort((a, c) => c.cells.length - a.cells.length)];
      const taller = !alone ? 0.4 : todo.some((t) => t.p.id.includes('vertebra')) ? 1.5 : 1.15;
      let below = -Infinity; // the height of the vertebra placed last: the next one goes over it, in one column
      for (const t of order) {
        if (t.at) continue;
        const pair = pairOf(t);
        const middle = central(t);
        const side = Math.sign(t.mid[0] - MID);
        const want = [middle ? 0 : Math.round((t.mid[0] - b.mid[0]) * (spread.out - 1)), Math.round((t.mid[1] - b.mid[1]) * (taller - 1))];
        const least = pair ? 2 : Math.abs(t.mid[0] - MID) / 2;
        const keeps = !sided && !small(t) && Math.abs(t.mid[0] - MID) > 0.5; // to its own side of the middle line: the liver stays on the right
        const share = small(t) ? 0.25 : 0.08;
        const way = (small(t) ? column : sided ? limb : trunk).find(([x, y]) => {
          const at = [want[0] + x, want[1] + y];
          if (isVertebra(t) && (x || t.mid[1] + at[1] <= below)) return false;
          if (keeps && (t.mid[0] + at[0] - MID) * side < least) return false;
          return isFree(grid, t.cells, at, share) && (!pair || isFree(grid, pair.cells, [-at[0], at[1]], share));
        }) ?? [0, 0];
        t.at = [want[0] + way[0], want[1] + way[1]];
        if (isVertebra(t)) below = t.mid[1] + t.at[1];
        take(grid, t.cells, t.at, air);
        if (pair) take(grid, pair.cells, (pair.at = [-t.at[0], t.at[1]]), air);
      }
    };
    const isRight = (b) => b.id.endsWith('-right');
    for (const b of blocks.values()) if (!isRight(b)) solve(b);
    for (const b of blocks.values()) {
      if (!isRight(b)) continue;
      const pattern = new Map(blocks.get(other(b.id))?.things.map((t) => [other(t.p.id), t.at]));
      if (b.things.every((t) => pattern.has(t.p.id))) for (const t of b.things) t.at = [-pattern.get(t.p.id)[0], pattern.get(t.p.id)[1]];
      else solve(b);
    }

    // Then the regions move apart like the limbs of a jointed doll, from the chest outward.
    const grid = new Uint8Array(ACROSS * UP);
    const [updown, sideways] = [Array.from({ length: 601 }, (_, i) => [0, (i % 2 ? -1 : 1) * Math.ceil(i / 2)]), waysOut(260, spread.side, 1)];
    const cover = (b) => [...new Set(b.things.filter((t) => solid(t.p)).flatMap((t) => t.cells.map((c) => c + t.at[0] + t.at[1] * ACROSS)))];
    const gone = {};
    for (const [id, from, way] of BODY) {
      const [b, pair] = [blocks.get(id) ?? blocks.get(`${id}-left`), blocks.get(`${id}-right`)];
      const want = (gone[id] = gone[from] ?? [0, 0]);
      if (!b) continue;
      const [cells, more] = [cover(b), pair ? cover(pair) : []];
      const least = cells.reduce((n, c) => Math.min(n, c % ACROSS), ACROSS) - MID;
      const [x, y] = (pair ? sideways : updown).find(([x, y]) => {
        const at = [want[0] + x, want[1] + y];
        if (y * way < 0 || (pair && (x < 0 || least + at[0] < 2))) return false;
        return isFree(grid, cells, at, 0) && isFree(grid, more, [-at[0], at[1]], 0.02);
      }) ?? [0, 0];
      b.at = gone[id] = [want[0] + x, want[1] + y];
      take(grid, cells, b.at, ring(3));
      if (pair) take(grid, more, (pair.at = [-b.at[0], b.at[1]]), ring(3));
    }

    const layout = new Map();
    const [whole, apart] = [new THREE.Box2(), new THREE.Box2()];
    const at = new THREE.Vector2();
    for (const b of blocks.values()) {
      const shift = V(b.at[0] * CELL, b.at[1] * CELL);
      for (const { p, cells, center, at: [x, y] } of b.things) {
        const offset = V(x * CELL, y * CELL, mine(p) ? center.z * (DEEPER - 1) : 0).add(shift);
        layout.set(p.id, { p, center, shift, offset });
        if (!solid(p)) continue;
        for (const c of cells) {
          whole.expandByPoint(at.set(((c % ACROSS) - MID) * CELL, (Math.floor(c / ACROSS) - FLOOR) * CELL));
          apart.expandByPoint(at.add(offset));
        }
      }
    }
    const room = (k) => {
      const [low, high] = [whole.min.clone().lerp(apart.min, k), whole.max.clone().lerp(apart.max, k)];
      const size = high.clone().sub(low);
      return { center: V((low.x + high.x) / 2, (low.y + high.y) / 2), radius: size.length() / 2, h: size.y / 2, flat: [size.x / 2, 0.2] };
    };
    return { layout, room };
  }

  // ---- laying out, and putting back
  const choice = () => `${[...state.on]} ${[...state.off]} ${state.only?.group ?? ''}`;
  async function out(to) {
    const { regions } = await read('study.json');
    if (laid) return again(to);
    const [id, second] = atlas.named() === home ? [] : [atlas.named() ?? atlas.solidOn()[0], atlas.named() ? null : atlas.solidOn()[1]];
    if (state.only?.group) laid = pieces(null, regionsOf(regions));
    else if (id && !second) laid = pieces(id, regionsOf(regions));
    else {
      atlas.select(null);
      root.setAttribute('data-figures', ''); // makes room on a phone on its side
      atlas.refit();
      laid = figures();
    }
    Object.assign(laid, { choice: choice(), wide: atlas.wide() });
    atlas.layOut(laid.plan);
    laid.start();
    go(to ?? (laid.many && !atlas.wide() ? 0.5 : 1));
    tell(); // first the room the strip takes, then the camera
    // It is laid out to be seen from the front, or from the back if that is nearer.
    if (!state.selected) atlas.look(null, { azimuth: Math.abs(atlas.bound().azimuth) > 90 ? 180 : 0, elevation: manifest.camera.elevation });
  }
  /** On the way back the model belongs to the rest of the page again. */
  function free() {
    if (laid.freed) return;
    laid.freed = true;
    laid.free?.();
    root.removeAttribute('data-figures');
  }
  /** Together, and then apart another way: as far as `to`, or as far as the button goes. */
  function again(to) {
    next = to;
    free();
    atlas.setExplode(0);
  }
  function together() {
    next = null;
    if (state.explode) atlas.setExplode(0);
    if (!laid) return;
    free();
    atlas.strip('apart', null);
    if (!state.selected) atlas.look();
  }
  /** One of the figures: that system alone, and together. */
  function enter(id) {
    atlas.system(id);
    together();
  }
  atlas.on('change', () => {
    if (!laid || laid.freed) return;
    if (!open()) return together();
    laid.change?.();
    const found = laid.figures && parts.get(state.selected);
    if (found) enter(found.own[0]); // by the search
    else if (laid.choice === choice()) return;
    else if (laid.figures && ![null, home].includes(atlas.named())) together();
    else again();
  });
  atlas.on('frame', () => {
    if (!laid) return;
    laid.frame?.();
    if (state.e || state.explode || sliding || !laid.freed) return;
    laid.end();
    laid = null;
    atlas.three.scene.onBeforeRender = () => {};
    if (next === null) return atlas.three.invalidate();
    const to = next;
    next = null;
    out(to);
  });
  atlas.on('change', () => (figs.inert = Boolean(state.sheet) && !atlas.wide())); // on a phone the sheet lies over the names
  atlas.on('resize', () => laid && !laid.freed && laid.wide !== atlas.wide() && again(1)); // the phone has been turned
  slots.quiz.addEventListener('click', () => open() && together(), true);
}
