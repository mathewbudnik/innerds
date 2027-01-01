// The quiz: parts to find on the model, to name, and to say a fact about. What is asked is put together on the sheet of quizmake.js, from
// the sets in web/study.json; every question keeps the set it comes from, which is what stands around it on the stage. From which side
// a part lies free, and whether a tap can reach it at all, stands in web/quiz.json, written by tools/check_quiz.mjs.
// Which facts are asked, and what may stand beside the right answer, stands in web/quizfacts.json, written by tools/build_quizfacts.mjs.
// What one knows is kept in this browser (store, "quiz"): { page: { part: { find: [right, day], name: [right, day], "a fact's label": [right, day], step, due } } },
// with what the quiz last started was made of (store, "quizmix"): { page: its word in the address }. A round that runs is kept for this tab
// alone (sessionStorage), so that after a reload one can go on with it.
import { Box3, EdgesGeometry, LineBasicMaterial, LineSegments, MathUtils, Raycaster, Vector3 } from 'three';
import { NAME, copy, day, el, icon, lower, read, stem, store } from './atlas.js';
import { mountMaker } from './quizmake.js';

const ROUND = 10; // questions, when one looks again at what is due
const BETWEEN = 2; // other questions before a missed one comes back
const EXTRA = 5; // the most that come back in one round
const UNNAMED = { 'nerves-cranial': ['eye-socket-nerves'] }; // three nerves in one shape, a part of the trigeminal among them: no one name is right
const TALL = 0.8; // of the height of the body: a set that reaches this far is shown with the whole figure
const DAYS = [1, 3, 7, 21]; // until a part is asked again, longer each time it was right
const SPOTS = 120; // of a part, looked at to see how much of it lies free
const HIDDEN = 0.4; // what hides more than this share of what is asked does not stand around it
const TWICE = 400; // ms: a second press this soon was meant for what stood there before
const FINGER = [[3, 12], [6, 24], [9, 24], [12, 36]].flatMap(([r, n]) => Array.from({ length: n }, (_, k) => [r * Math.cos((2 * Math.PI * k) / n), r * Math.sin((2 * Math.PI * k) / n)])); // px: a tap beside the model takes what lies this near, looked for on four rings, about every 2 px, for the thinnest nerves are no wider
/** The one fact told after an answer: the first of these that the part has, else the first sentence about it. */
const FACT = ['Action', 'Meets', 'Moves', 'Joins', 'Supplies', 'Feeds', 'Drains', 'Takes in', 'Feels'];
/** How a fact is asked for. The labels are those of the manifest. */
const ASKS = {
  Nerve: (x) => `Which nerve supplies ${x}?`,
  'Starts at': (x) => `What is the origin of ${x}?`,
  'Ends at': (x) => `What is the insertion of ${x}?`,
  Moves: (x, p) => (p.own.includes('muscular') ? `What is the action of ${x}?` : `What is moved by ${x}?`),
  Feels: (x) => `What is felt through ${x}?`,
  Supplies: (x) => `What is supplied by ${x}?`,
  Drains: (x) => `What is drained by ${x}?`,
};

const the = (t) => (/\d[ab]?$/.test(t) ? lower(t) : `the ${lower(t)}`); // "segment 4a", "the tibia"
const today = () => Math.floor((Date.now() - new Date().getTimezoneOffset() * 6e4) / 864e5);

export function mountQuiz(atlas) {
  const { root, slots, steps, state, parts, manifest } = atlas;

  // ---------------------------------------------------------------- the sets of this page
  let sets = null;
  let maker = null; // the sheet, and what is chosen on it
  let facts = {}; // { part: { label: [parts whose value may stand as a wrong answer] } }
  const load = async () => {
    const [study, views, asks] = await Promise.all([read('study.json'), read('quiz.json'), manifest.id === 'body' ? read('quizfacts.json') : {}]);
    if (sets) return;
    facts = asks;
    const regionOf = new Map(Object.entries(study.regions.of).flatMap(([region, ids]) => ids.map((id) => [id, region])));
    const all = [...parts.values()].filter((p) => !p.pieceOf && !p.standsFor);
    const byStem = new Map();
    for (const p of all) byStem.set(stem(p.id), [...(byStem.get(stem(p.id)) ?? []), p]);
    sets = study.sets.filter((s) => s.page === manifest.id).map((s) => ({
      ...s,
      items: s.ids.map((id) => {
        const pair = parts.has(id) ? [parts.get(id)] : [...(byStem.get(id) ?? [])].sort((a, b) => a.id.localeCompare(b.id)); // the left one first
        const full = pair[0].name.replace(/ \(.+\)$/, '');
        const name = pair.length > 1 ? full.replace(/, (left|right) half$/i, '').replace(/\b(left|right) /i, '') : full;
        // stop: how many stages of the pulling apart lay it free. frame: how much of the set is in sight while one looks for it; without one it can only be named.
        // A point is seen from its own side, and only to be named.
        const { view } = pair[0];
        const [azimuth, elevation, stop, frame] = (!pair[0].point && views[s.id]?.[id]) || [view?.azimuth ?? 0, view?.elevation ?? 0, 0];
        return { id, pair, stop, frame, unnamed: UNNAMED[s.id]?.includes(id), side: { azimuth, elevation }, name: name[0].toUpperCase() + name.slice(1), region: regionOf.get(stem(pair[0].on && pair[0].point ? pair[0].on : id)) };
      }),
    }));
    // What one can choose: on the body the systems and a short set to start with, on an organ's page its sets.
    const systems = manifest.id === 'body' ? manifest.systems.map((s) => ({ id: s.id, title: s.name, sets: sets.filter((x) => x.systems[0] === s.id && x.id !== 'start') })).filter((t) => t.sets.length) : [];
    const topics = systems.length ? [...sets.filter((s) => s.id === 'start'), null].flatMap((s) => (s ? [{ id: s.id, title: 'First 20 parts', sets: [s] }] : systems.filter((t) => t.id !== atlas.whole))) : sets.map((s) => ({ id: s.id, title: s.title, sets: [s] }));
    maker = mountMaker(atlas, {
      topics,
      regions: manifest.id === 'body' ? study.regions.list : [],
      groups: study.groups.filter((g) => (g.page ?? 'body') === manifest.id).map((g) => ({ title: g.title, words: g.words, ids: [...new Set(g.ids.flatMap((id) => [id, stem(id), `left-${id}`, `right-${id}`].filter((x) => sets.some((s) => s.ids.includes(x)))))] })),
      kinds: ['find', 'name', ...(Object.keys(facts).length ? ['fact'] : [])],
      knows,
      ready: patient,
      questionsOf: (list, ask, which) => list.flatMap(({ set, item }) => questions(set, [item], ask)).filter((q) => which === 'all' || (which === 'new' ? !kept(q.item)?.[keyOf(q)] : missed(q))),
      start: (name, list, most) => start(name, choose(list, most)),
      look,
      show,
      resume: () => {
        const last = broken();
        return last && patient(last.queue[last.at].back ? 'Go on with what you missed' : `Go on with question ${last.at + 1} of ${last.queue.filter((q) => !q.back).length}`, () => {
          ({ round, repeated } = last);
          enter('ask');
          [title, queue, at] = [last.title, last.queue, last.at];
          onStage = null;
          ask();
        }, true);
      },
      due: (lead) => {
        const list = again();
        return list.length ? patient(`${list.length} ${list.length > 1 ? 'parts' : 'part'} to look at again`, () => start('Parts to look at again', choose(list.flatMap(({ set, item }) => {
          const all = questions(set, [item], ['find', 'name', 'fact']).filter((q) => q.kind !== 'fact' || kept(item)[q.label]);
          return all.some(missed) ? all.filter(missed) : all;
        }), list.length)), lead) : null;
      },
      note: () => `${rule()} No timer. ${store.refused ? 'Results are not kept in this browser.' : 'Results stay in this browser.'}`,
    });
  };

  // ---------------------------------------------------------------- what one knows
  const kept = (item) => store.get('quiz')?.[manifest.id]?.[item.id];
  const knows = (item) => Boolean((item.unnamed || kept(item)?.name?.[0]) && (!item.frame || kept(item)?.find?.[0]));
  /** What makes a part count as known. */
  const rule = () => 'A part counts as known once you have named it, and found it where it can be tapped. One you missed stays missed until you get it right on a later day.';
  const isDue = (item) => kept(item)?.due <= today();
  const keyOf = (q) => q.label ?? q.kind;
  const missed = (q) => kept(q.item)?.[keyOf(q)]?.[0] === 0;
  const record = ({ item, ...q }, right) => {
    const all = store.get('quiz') ?? {};
    const r = ((all[manifest.id] ??= {})[item.id] ??= {});
    const [was, on] = r[keyOf(q)] ?? [];
    if (!(right && was === 0 && on === today())) r[keyOf(q)] = [right ? 1 : 0, today()]; // repeated a moment later, it is not known yet
    if (!right || !r.due || r.due <= today()) {
      r.step = right && r.due ? Math.min(r.step + 1, DAYS.length - 1) : 0;
      r.due = today() + DAYS[r.step];
    }
    store.set('quiz', all);
  };

  // ---------------------------------------------------------------- which questions
  const questions = (set, items = set.items, ask = ['find', 'name']) => {
    const has = new Set(ask);
    return items.flatMap((item) => [
      ...(has.has('find') && item.frame ? [{ set, item, kind: 'find' }] : []),
      ...(has.has('name') && !item.unnamed ? [{ set, item, kind: 'name' }] : []),
      ...(has.has('fact') ? Object.keys(facts[item.id] ?? {}).map((label) => ({ set, item, kind: 'fact', label })) : []),
    ]);
  };
  /** Due first, or missed before today, then what was never asked, then what was known longest ago; in any order among equals. */
  const rank = (q) => {
    const r = kept(q.item);
    if (isDue(q.item) || (missed(q) && r[keyOf(q)][1] < today())) return 0;
    if (!r) return 1;
    if (missed(q)) return 2; // today: there is a button of its own to repeat these
    return r[keyOf(q)] ? 3 + r[keyOf(q)][1] : 2;
  };
  /** The kinds in turn, and no part twice as long as there are others. */
  const choose = (from, most = ROUND) => {
    const left = from.map((q) => [rank(q) + Math.random() / 2, q]).sort((a, b) => a[0] - b[0]).map(([, q]) => q);
    const kinds = ['find', 'name', 'fact'].filter((k) => from.some((q) => q.kind === k));
    const out = [];
    const used = new Set();
    while (out.length < most && left.length) {
      const kind = kinds[out.length % kinds.length];
      const lately = out.slice(-BETWEEN).map((o) => o.item);
      const fresh = (q) => !used.has(q.item);
      let at = -1;
      for (const fits of [(q) => q.kind === kind && fresh(q), fresh, (q) => !lately.includes(q.item), () => true]) if (at < 0) at = left.findIndex(fits);
      const [q] = left.splice(at, 1);
      used.add(q.item);
      out.push(q);
    }
    return out;
  };
  /** Parts of any set of this page whose day has come, ten at most. */
  const again = () => {
    const seen = new Set();
    return sets.flatMap((set) => set.items.filter((item) => isDue(item) && !seen.has(item.id) && seen.add(item.id)).map((item) => ({ set, item }))).slice(0, ROUND);
  };

  // ---------------------------------------------------------------- the model
  const middles = new Map();
  const middle = (p) => {
    if (p.spot) return p.spot.mesh.localToWorld(p.spot.local.clone());
    if (!middles.has(p)) middles.set(p, p.objects.reduce((box, o) => box.expandByObject(o), new Box3()).getCenter(new Vector3()));
    return middles.get(p);
  };
  /** Take the model as far apart as a question needs, without playing every stage on the way. */
  const lift = (stop) => atlas.setExplode(atlas.stages()[stop - 1]?.to ?? 0, true);
  /** What there is to see of a part: itself, or the bone a point is on. */
  const solid = (p) => (p.point ? parts.get(p.on) : p);
  const idsOf = (items) => items.flatMap(({ pair }) => pair.flatMap((p) => solid(p).kin.map((q) => q.id)));
  /** Of a pair, the one that lies free from there: the right one from the body's right side, else the left one. */
  const faced = ({ pair }, { azimuth }) => (azimuth < 0 && azimuth > -180 && pair[1]) || pair[0];
  /** A set that reaches over the whole body is framed with all of the skeleton, though that is only glass: else it would lose its feet. */
  const figureOf = (items) => {
    if (manifest.id !== 'body') return null;
    const bones = [...parts.values()].filter((p) => p.own.includes('skeletal') && p.meshes.length);
    const high = (objects) => objects.reduce((box, o) => box.expandByObject(o), new Box3()).getSize(new Vector3()).y;
    const ids = idsOf(items);
    return high(ids.flatMap((id) => parts.get(id).objects)) < TALL * high(bones.flatMap((p) => p.objects)) ? null : [...ids, ...bones.map((p) => p.id)];
  };
  /** What to frame while one looks for a part: all of its set, or one side of the body, or there only the region it lies in. */
  const frameOf = (items, frame, region, side) => (frame === 'set' ? figureOf(items) : items.filter((i) => frame === 'side' || i.region === region).map((i) => solid(faced(i, side)).id));
  /** For all of a set: the frame, and the side and the stop that suit the most of the parts it is about, or the side the page opens from if it suits half as many. */
  const viewOf = (items, about) => {
    const list = about.map((i) => [i.side.azimuth, i.side.elevation, i.stop]);
    const count = (x) => list.filter((y) => String(y) === String(x)).length;
    const best = list.reduce((a, b) => (count(b) > count(a) ? b : a));
    const { azimuth: a, elevation: e } = manifest.camera;
    const first = list.find((x) => (manifest.id === 'body' ? !x[0] && !x[1] : x[0] === Math.round(a) && x[1] === Math.round(e)));
    const [azimuth, elevation, stop] = first && 2 * count(first) >= count(best) ? first : best;
    const side = { azimuth, elevation };
    return [frameOf(items, items.every((i) => i.pair.length > 1) ? 'side' : 'set', null, side), side, stop];
  };
  let onStage = null; // what isolate() has made of the set, to see whether it still stands
  // On the page of an organ the rest of it stands around the set, so that it is not an organ with holes, but is no answer.
  const ray = new Raycaster();
  /** The spots of a part that one sees from where the camera is going, or stands, past these meshes. */
  const freeSpots = (p, meshes) => {
    const { azimuth, elevation, distance, target } = atlas.bound();
    ray.ray.origin.setFromSphericalCoords(distance, MathUtils.degToRad(90 - elevation), MathUtils.degToRad(azimuth)).add(target);
    const step = Math.ceil(p.meshes.reduce((n, m) => n + m.geometry.attributes.position.count, 0) / SPOTS);
    return p.meshes.flatMap((mesh) => {
      const at = mesh.geometry.attributes.position;
      return Array.from({ length: Math.ceil(at.count / step) }, (_, i) => ({ mesh, local: new Vector3().fromBufferAttribute(at, i * step) }));
    }).filter((s) => !between(s, meshes));
  };
  const worldOf = ({ mesh, local }) => mesh.localToWorld(local.clone());
  const between = (spot, meshes) => {
    const way = worldOf(spot).sub(ray.ray.origin);
    ray.far = way.length() * 0.998;
    ray.ray.direction.copy(way.normalize());
    return ray.intersectObjects(meshes, false).some((h) => !h.object.userData.clear);
  };
  const meshesOf = (ids) => [...ids].flatMap((id) => (atlas.wayOf(parts.get(id), state.explode)[1] < 1 ? parts.get(id).meshes : []));
  /** What else of the organ is drawn: all of it, but for single parts of the layers the set is from that hide most of what it is about. Where a layer of its own does, only the layers of the set are, for a gap in it would point to the answer, and what lies in it would hang in the air. */
  const restOf = (items, about) => {
    if (manifest.id === 'body') return [];
    const mine = new Set(idsOf(items));
    const layers = new Set([...mine].flatMap((id) => parts.get(id).own));
    const shells = new Set([...mine].flatMap((id) => parts.get(id).within ?? [])); // a lobe is its segments once more
    const rest = [...parts.values()].filter((p) => !p.ghost && !mine.has(p.id) && !shells.has(p.id) && meshesOf([p.id]).length);
    const spots = about.flatMap((i) => freeSpots(faced(i, atlas.bound()), meshesOf(mine)));
    const hides = (list) => {
      const meshes = meshesOf(list.map((p) => p.id));
      return spots.filter((s) => between(s, meshes)).length > HIDDEN * spots.length;
    };
    const near = rest.filter((p) => p.own.some((id) => layers.has(id)) && !hides([p]));
    const far = rest.filter((p) => !p.own.some((id) => layers.has(id)));
    return [...near, ...(hides(far) ? [] : far)].map((p) => p.id);
  };
  let due = false; // the lift is on its way: once it is there, one sees what hides what
  /** Put a set on the stage, look at it, and let the rest of the organ stand around it: the ids of that. */
  const stand = (items, about, look) => {
    if (onStage && state.only === onStage) atlas.isolate(null);
    atlas.isolate(idsOf(items));
    onStage = state.only;
    look();
    due = state.e !== state.explode;
    const rest = due ? [] : restOf(items, about);
    if (!rest.length) return rest;
    atlas.isolate([...onStage.ids, ...rest]);
    onStage = state.only;
    return rest;
  };
  // Segments lie flush in one smooth surface: while one is asked for, and on the result, thin lines show where each of them ends.
  let borders = null;
  const showBorders = (yes) => {
    if (yes && !borders) {
      const material = new LineBasicMaterial({ transparent: true, opacity: 0.7 });
      borders = [...parts.values()].filter((p) => p.own.includes('segments')).flatMap((p) => p.meshes).map((mesh) => {
        const lines = new LineSegments(new EdgesGeometry(mesh.geometry, 40), material);
        mesh.add(lines);
        return lines;
      });
    }
    for (const lines of borders ?? []) lines.visible = yes;
  };
  const seeThrough = (id) => atlas.uncover(id, { all: true }); // everything that lies before the part turns to glass, not only what hides most of it
  let aim = () => {}; // brings the camera to where it belongs now
  let clear = null; // the part to be seen through whatever stands before it
  const light = (tones, id = null) => {
    clear = id;
    // The bone of a point is lit as it is, and the point is a dot on it, in the color of the answer.
    const dots = Object.entries(tones ?? {}).filter(([x]) => parts.get(x).point);
    atlas.paint(tones && { ...Object.fromEntries(dots.map(([x]) => [solid(parts.get(x)).id, 'plain'])), ...Object.fromEntries(Object.entries(tones).filter(([x]) => !parts.get(x).point)) });
    mark(dots);
  };
  const dotsEl = root.querySelector('.ex-labels').insertAdjacentElement('afterend', el('div', { class: 'ex-quiz-dots', 'aria-hidden': 'true' }));
  let marks = []; // the points that are lit: { p, node }
  const mark = (dots) => {
    pinned(dots.map(([id, tone]) => ({ p: parts.get(id), node: el('i', { 'data-tone': tone }), sign: el('div') })));
  };
  const pinned = (list) => {
    marks = list;
    dotsEl.replaceChildren(...marks.map((m) => m.node), ...marks.map((m) => m.sign)); // the names after all the dots, so that none lies over a name
    place();
  };
  /** With its name, once that may be told. */
  const place = () => {
    const taken = []; // where names stand already: the next one there is left out
    for (const { p, node, sign, spot, called } of marks) {
      const [x, y] = atlas.onScreen(spot ? worldOf(spot) : middle(p));
      node.style.transform = sign.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
      const name = called ?? (state.named?.has(p.id) ? (p.short ?? atlas.plain(p)) : '');
      if (sign.textContent !== name) sign.replaceChildren(...(name ? [el('span', { class: 'ex-label' }, name)] : []));
      const [span] = sign.children;
      if (!span) continue;
      const half = span.offsetWidth / 2;
      const mid = Math.max(half + 8, Math.min(x, root.clientWidth - half - 8)); // not over the edge of the screen
      span.style.marginLeft = `${(mid - x).toFixed(1)}px`;
      const over = taken.some((o) => Math.abs(o.x - mid) < o.half + half && Math.abs(o.y - y) < span.offsetHeight);
      span.style.visibility = over ? 'hidden' : '';
      if (!over) taken.push({ x: mid, y, half });
    }
  };
  atlas.on('frame', place);
  atlas.on('rest', () => {
    if (!phase) return;
    if (due) aim();
    else if (clear) seeThrough(clear);
    else if (phase === 'end') nameSeen();
  });
  atlas.on('stage', () => phase && queueMicrotask(() => aim())); // after the turn the frame makes there

  // ---------------------------------------------------------------- the blocks
  // On a phone a slim bar at the top and a panel at the bottom; beside the model both stand in one panel at the right, which stays there
  // from the choosing to the result, so that the model does not move about.
  const countEl = el('span');
  const barEl = el('i');
  const taskEl = el('div', { class: 'ex-quiz-task' });
  const topEl = el('div', { class: 'ex-box ex-quiz-top', 'data-clear': 'top -' }, countEl, taskEl, el('button', { class: 'ex-round', type: 'button', 'aria-label': 'End the quiz', onclick: () => leave() }, icon('close')), barEl);
  const lowEl = el('div', { class: 'ex-box ex-quiz-low', 'data-clear': 'bottom -' });
  const sideEl = el('div', { class: 'ex-quiz-side', hidden: true, 'data-clear': '- right' }, topEl, lowEl);
  root.append(sideEl);
  // At the end of a round, what the colors on the model mean.
  dotsEl.after(el('div', { class: 'ex-box ex-quiz-key' }, ...[['right', 'Right'], ['wrong', 'Missed'], ['rest', 'Not asked']].map(([tone, name]) => el('span', { 'data-tone': tone }, name))));
  let since = 0; // when the panel last changed
  const tooSoon = () => performance.now() - since < TWICE;
  lowEl.addEventListener('click', (e) => tooSoon() && e.stopPropagation(), true);
  atlas.on('resize', () => {
    if (!phase) return;
    atlas.refit();
    if (phase !== 'end' || !state.selected) aim(); // the phone has been turned; the sheet of a part stays open, and closing it aims anew
  });
  /** The question, as a heading that can hold the focus, and what else there is to say about it. */
  const heading = (text, more = '') => [el('b', { class: 'ex-quiz-ask', tabindex: '-1' }, text), more ? el('span', { class: 'ex-quiz-hint' }, more) : null].filter(Boolean);
  /** Fill the bar and the panel; whoever goes by keys goes on from `next`. */
  const low = (kind, task, nodes, next) => {
    const active = document.activeElement;
    const lost = !active?.checkVisibility() || active === document.body || active.closest('[inert]') || sideEl.contains(active);
    if (kind !== 'look' || root.dataset.quiz !== 'look') since = performance.now(); // from part to part one may go fast
    root.dataset.quiz = kind;
    const top = sideEl.hidden ? root.clientHeight : lowEl.getBoundingClientRect().top;
    sideEl.hidden = !nodes;
    taskEl.replaceChildren(...task);
    const foot = nodes?.at(-1)?.tagName === 'BUTTON' ? nodes.at(-1) : null; // the way on: always in sight, under what may have to be scrolled
    lowEl.replaceChildren(...[nodes?.length > (foot ? 1 : 0) ? el('div', { class: 'ex-quiz-body' }, foot ? nodes.slice(0, -1) : nodes) : null, foot].filter(Boolean));
    lowEl.querySelector('[data-tone="right"]')?.scrollIntoView({ block: 'nearest' }); // in a low window
    if (lost) next?.focus({ preventScroll: true });
    if (nodes) atlas.glide(lowEl, top);
    atlas.refit();
  };
  /** Up to four answers in one list; once it is told, with a tick or a cross. */
  const rows = (list) => el('div', { class: 'ex-quiz-rows' }, list.map(({ text, tone, onclick }) => {
    const sign = { right: [icon('tick'), el('span', { class: 'ex-quiz-sr' }, 'Right answer')], wrong: [icon('close'), el('span', { class: 'ex-quiz-sr' }, 'Your answer')] }[tone];
    return onclick ? el('button', { type: 'button', onclick }, el('span', {}, text)) : el('p', { 'data-tone': tone ?? 'rest' }, el('span', {}, text), sign);
  }));

  // ---------------------------------------------------------------- a round
  let phase = null; // "look" at the parts first, "ask", "told", "end"
  let queue = [];
  let at = 0;
  let title = '';
  let before = null; // what was on show, to go back to

  const enter = (now) => {
    const inHand = document.activeElement?.closest('.ex-sheet');
    while (state.sheet) steps.sheet.close();
    if (inHand) document.activeElement?.blur(); // so that the question takes the focus
    if (!phase) {
      if (steps.apart.open()) steps.apart.close();
      show(null);
      before = { side: atlas.side(), hidden: [...state.hidden], only: state.only?.part, group: atlas.address.group(), lone: state.only };
      if (state.hidden.size) atlas.showAll();
    }
    phase = now;
    atlas.quiet(true);
  };
  /** Out of the quiz; once something was answered, by way of the results. */
  const leave = () => {
    const done = ['ask', 'told'].includes(phase) ? queue.filter((q) => 'right' in q) : [];
    if (!done.length) return close();
    queue = done;
    end();
  };
  function close() {
    const inHand = phase === 'end' || sideEl.contains(document.activeElement);
    phase = null;
    showBorders(false);
    delete root.dataset.quiz;
    sideEl.hidden = true;
    if (state.sheet) steps.sheet.close();
    atlas.taps(null);
    light(null);
    atlas.uncover(null);
    atlas.nameOnly(null);
    atlas.quiet(false);
    atlas.isolate(null);
    if (before.only) atlas.alone(before.only);
    else if (before.lone?.list) atlas.isolate([...before.lone.ids], before.lone); // a few parts from a link
    for (const id of before.hidden) atlas.hide(id);
    if (state.explode) atlas.setExplode(0);
    aim = () => {};
    if (before.group) atlas.showGroup(before.group, before.side);
    else atlas.look(null, before.side);
    if (inHand) slots.quiz.focus({ preventScroll: true });
  }
  steps.quiz = {
    open: () => phase !== null,
    close: leave,
    // for tools/check_quiz.mjs, which asks for every part of every set
    start: (name, list) => start(name, list),
    all: async () => (await load(), sets.map((set) => questions(set))),
    // for tools/check_quizmake.mjs
    maker: async () => (await load(), { maker, choose, values, facts: sets.flatMap((set) => questions(set, set.items, ['fact'])) }),
  };

  // The round that runs, for this tab: after a reload the sheet offers to go on with it.
  const KEPT = `atlas.round.${manifest.id}`;
  const keep = (yes) => {
    try {
      if (yes) sessionStorage.setItem(KEPT, JSON.stringify({ title, round, repeated, queue: queue.map(({ set, item, ...q }) => ({ ...q, set: set.id, item: item.id })) }));
      else sessionStorage.removeItem(KEPT);
    } catch {} // then it is lost with a reload, as before
  };
  const broken = () => {
    try {
      const last = JSON.parse(sessionStorage.getItem(KEPT));
      const queue = last.queue.map((q) => {
        const set = sets.find((s) => s.id === q.set);
        return { ...q, set, item: set.items.find((i) => i.id === q.item) };
      });
      const at = queue.findIndex((q) => !('right' in q));
      return at > 0 && queue.every((q) => q.item) ? { ...last, queue, at } : null; // nothing answered yet: nothing is lost
    } catch {
      return null;
    }
  };

  let given = []; // the answers one can choose from: { item, text }
  let repeated = false; // only what was missed in the round before
  let round = null; // the name of the quiz that was put together, while it runs
  function start(name, list) {
    if (!list.length) return;
    if (name !== 'Parts to look at again') store.set('quizmix', { ...store.get('quizmix'), [manifest.id]: maker.written() });
    round = name === 'Parts to look at again' ? null : name;
    repeated = false;
    enter('ask');
    [title, queue, at] = [name, list, 0];
    onStage = null;
    ask();
  }
  function ask() {
    phase = 'ask';
    const { set, item, kind, label } = queue[at];
    const p = faced(item, item.side);
    const find = kind === 'find';
    const fact = kind === 'fact';
    const asked = queue.filter((q) => !q.back).length;
    countEl.textContent = queue[at].back ? `Again, ${at + 1 - asked} of ${queue.length - asked}` : `${at + 1} of ${asked}`;
    barEl.style.setProperty('--p', Math.min(1, (at + 1) / asked));
    const question = find ? `${atlas.clicks() ? 'Click' : 'Tap'} ${the(item.name)}` : fact ? ASKS[label](the(item.name), p) : 'What is this?';
    const hint = find && item.pair.length > 1 ? 'Either side is right.' : '';
    given = find ? [] : fact ? values(item, label) : names(set, item).map((x) => ({ item: x, text: x.name }));
    const asks = heading(question, hint);
    low('ask', find ? asks : [], find ? [el('button', { class: 'ex-word', type: 'button', onclick: () => tell(false) }, 'Show me')] : [...asks, rows(given.map((x) => ({ text: x.text, onclick: () => tell(x.item === item, x.item) })))], asks[0]);
    atlas.nameOnly(fact ? [p.id] : []);
    light(find ? null : { [p.id]: 'right' }, find ? null : p.id);
    atlas.taps(find && tapped);
    showBorders(find && p.own.includes('segments'));
    lift(item.stop);
    aim = () => {
      stand(set.items, [item], () => (find ? atlas.look(frameOf(set.items, item.frame, item.region, item.side), item.side) : atlas.look([p.id], item.side, { wide: true }))); // with enough around it to tell where it is
      seeThrough(clear);
    };
    aim();
    atlas.say(`${question} ${hint}`);
    atlas.changed();
  }
  /** Four names: the right one and its nearest neighbors in the set, in any order. */
  const names = (set, item) => {
    const here = middle(item.pair[0]);
    const near = (x) => middle(x.pair[0]).distanceTo(here);
    const other = (x) => Number(x.pair[0].kind !== item.pair[0].kind); // a joint among joints
    const others = set.items.filter((x) => x.name !== item.name && !x.unnamed).sort((a, b) => other(a) - other(b) || near(a) - near(b)).slice(0, 3);
    return [item, ...others].map((x) => [Math.random(), x]).sort((a, b) => a[0] - b[0]).map(([, x]) => x);
  };
  const valueOf = (p, label) => p.facts.find((f) => f.label === label).value;
  /** Four answers to a question about a fact: its own and three that are true of other parts, of the nearest four, in any order. */
  const values = (item, label) => {
    const mixed = (list) => list.map((x) => [Math.random(), x]).sort((a, b) => a[0] - b[0]).map(([, x]) => x);
    const others = mixed(facts[item.id][label].slice(0, 4)).slice(0, 3).map((id) => sets.flatMap((s) => s.items).find((i) => i.id === id));
    return mixed([item, ...others]).map((x) => ({ item: x, text: valueOf(x.pair[0], label) }));
  };
  /** A tap in a Find question. Beside the model it takes what lies within a fingertip, for nerves and vessels are thin. */
  const tapped = (id, x, y) => {
    if (tooSoon()) return;
    const { set, item } = queue[at];
    const partOf = (id) => id && parts.get(parts.get(id).pieceOf ?? id);
    const inSet = (p) => p && set.items.find((i) => i.pair.includes(p));
    let p = partOf(id);
    // Beside it, a branch that is not in the quiz must not swallow the tap. On such a part only what is asked counts from beside, for nobody should be told of a part one did not tap.
    for (const [dx, dy] of FINGER) {
      if (inSet(p)) break;
      const near = partOf(atlas.pickAt(x + dx, y + dy));
      if (!id || inSet(near) === item) p = near;
    }
    const hit = inSet(p);
    if (hit) return tell(hit.name === item.name, hit, p);
    if (!p) return;
    const hint = taskEl.querySelector('.ex-quiz-hint') ?? taskEl.appendChild(el('span', { class: 'ex-quiz-hint' }));
    hint.textContent = sets.some((s) => s.items.some((i) => i.pair.includes(p))) ? 'That part belongs to another group.' : 'That part is not in this quiz.';
    atlas.say(hint.textContent);
  };

  const factOf = (p) => {
    const f = FACT.map((label) => p.facts?.find((x) => x.label === label)).find(Boolean);
    if (!f) return p.summary?.match(/^.*?[.!?](?=\s|$)/)?.[0] ?? '';
    return `${f.label === 'Moves' && p.own.includes('muscular') ? 'Action' : f.label}: ${lower(f.value)}.`;
  };
  /** The answer: `other` is what was tapped or chosen, `spot` the very part that was tapped; "Show me" has neither. */
  function tell(right, other = null, spot = other && faced(other, queue[at].item.side)) {
    if (phase !== 'ask') return;
    phase = 'told';
    showBorders(false);
    const q = queue[at];
    const { item } = q;
    q.right = right;
    record(q, right);
    const again = !right && queue.length - 1 - at >= BETWEEN && queue.filter((x) => x.back).length < EXTRA;
    if (again) queue.push({ set: q.set, item, kind: q.kind, label: q.label, back: true }); // after all the others
    const fact = q.kind === 'fact';
    const p = fact ? faced(item, item.side) : right && spot ? spot : (item.pair.find((x) => spot && atlas.sideName(x) === atlas.sideName(spot)) ?? faced(item, item.side)); // on the side that was tapped
    const last = at + 1 === queue.length;
    const next = el('button', { class: 'ex-act ex-go', type: 'button', onclick: () => (++at < queue.length ? ask() : end()) }, last ? 'See the result' : 'Next');
    const left = queue.length - at - 1; // once only those that come back are left, one may stop here
    const stop = !last && queue[at + 1].back ? el('p', { class: 'ex-quiz-why ex-quiz-stop' }, `${q.back ? '' : 'That was the last new question. '}${left} you missed ${left > 1 ? 'come' : 'comes'} again. `, atlas.word('See the result now', end)) : null;
    const label = { 'Starts at': 'Origin', 'Ends at': 'Insertion', Moves: p.own.includes('muscular') ? 'Action' : 'Moves' }[q.label] ?? q.label;
    const list = q.kind === 'find'
      ? [...(!right && other ? [{ text: other.name, tone: 'wrong' }] : []), { text: item.name, tone: 'right' }]
      : given.map((x) => ({ text: x.text, tone: x.item === item ? 'right' : x.item === other ? 'wrong' : undefined }));
    const verdict = right ? 'Right' : other ? (q.kind === 'find' ? `You ${atlas.clicks() ? 'clicked' : 'tapped'} ${the(other.name)}` : 'Not right') : 'Here it is';
    keep(true);
    const why = fact ? (!right && other ? `Your answer belongs to ${the(other.name)}.` : '') : factOf(p);
    if (steps.pad.open()) steps.pad.close(); // the answer takes its place
    low('told', [], [...heading(verdict, fact ? `${item.name}, ${lower(label)}` : ''), rows(list), why ? el('p', { class: 'ex-quiz-why' }, why) : null, again && !stop ? el('p', { class: 'ex-quiz-why' }, 'You will be asked this one again.') : null, stop, next].filter(Boolean), next);
    const lit = right || !other || fact ? [p.id] : [p.id, spot.id];
    light({ ...(lit[1] && { [lit[1]]: 'wrong' }), [p.id]: 'right' }, p.id);
    atlas.nameOnly(lit);
    atlas.taps(false);
    due = false;
    aim = () => {
      atlas.look(lit, right ? null : item.side);
      seeThrough(p.id);
    };
    aim();
    atlas.say(`${verdict}. ${item.name}. ${fact ? `${label}: ${valueOf(p, q.label)}. ` : ''}${why}`);
    atlas.changed();
  }

  // ---------------------------------------------------------------- the end of a round
  function end() {
    phase = 'end';
    keep(false);
    low('end', [], null);
    atlas.taps(null);
    const first = queue.filter((q) => !q.back);
    const from = [...new Set(first.map((q) => q.set))];
    const items = around(first);
    const tone = (item) => {
      const asked = first.filter((q) => q.item === item);
      return !asked.length ? 'rest' : asked.every((q) => q.right) ? 'right' : 'wrong';
    };
    atlas.uncover(null);
    const [missed, right] = ['wrong', 'right'].map((x) => items.filter((i) => tone(i) === x));
    const [frame, side, stop] = viewOf(items, missed.length ? missed : right);
    told = [...missed, ...right];
    atlas.nameOnly(told.map((i) => faced(i, side)).filter((p) => p.point).map((p) => p.id));
    results();
    // A missed point is a dot: a tap by it or on its name opens the point, not the bone it is on.
    atlas.taps((id, x, y) => {
      const [far, near] = marks.filter(({ p }) => p.point).map(({ p }) => { const [a, b] = atlas.onScreen(middle(p)); return [Math.hypot(a + root.offsetLeft - x, b - y), p.id]; }).sort((a, b) => a[0] - b[0])[0] ?? [];
      const named = marks.find(({ sign }) => {
        const name = sign.firstChild;
        const r = name && !name.style.visibility ? name.getBoundingClientRect() : null;
        return r && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
      });
      const to = named?.p.id ?? (far < 22 ? near : id);
      if (to) atlas.select(to);
      else atlas.stepBack(['search', 'pad', 'sheet']);
    });
    lift(stop);
    aim = () => {
      const rest = stand(items, missed.length ? missed : right, () => atlas.look(frame, side));
      showBorders(items.some((i) => i.pair[0].own.includes('segments'))); // two missed ones side by side have one color
      light({ ...Object.fromEntries(rest.map((id) => [id, 'rest'])), ...Object.fromEntries(items.flatMap((item) => item.pair.map((p) => [p.id, tone(item)]))) });
    };
    aim();
  }
  let told = []; // what was asked in the round that is over, the missed parts first
  /** Their names, each on a spot in plain view that has room for it. What lies hidden from here has its name in the list alone. */
  const nameSeen = () => {
    const meshes = meshesOf(onStage.ids);
    const list = told.map((i) => [i, faced(i, atlas.side())]).filter(([, p]) => !p.point).map(([i, p]) => ({ p, called: p.short ?? i.name, spots: freeSpots(p, meshes), node: el('i', { 'data-tone': 'name' }), sign: el('div', {}, el('span', { class: 'ex-label' }, p.short ?? i.name)) })).filter((m) => m.spots.length > 1);
    dotsEl.append(...list.map((m) => m.sign)); // to be measured
    const taken = [...root.querySelectorAll('.ex-box')].filter((box) => !box.inert).map((box) => box.getBoundingClientRect()).map((r) => [r.left - root.offsetLeft, r.top, r.right - root.offsetLeft, r.bottom]);
    for (const m of list) {
      const [w, h] = [m.sign.firstChild.offsetWidth / 2 + 2, m.sign.firstChild.offsetHeight + 13];
      const mid = m.spots.reduce((sum, s) => sum.add(worldOf(s)), new Vector3()).divideScalar(m.spots.length);
      m.spot = m.spots.map((s) => [worldOf(s).distanceTo(mid), s]).sort((a, b) => a[0] - b[0]).map(([, s]) => s).find((s) => {
        const [x, y] = atlas.onScreen(worldOf(s));
        const rect = [x - w, y - h, x + w, y + 5];
        if (rect[0] < 4 || rect[1] < 4 || rect[2] > root.clientWidth - 4 || rect[3] > root.clientHeight || taken.some((r) => rect[0] < r[2] && r[0] < rect[2] && rect[1] < r[3] && r[1] < rect[3])) return false;
        return taken.push(rect);
      });
    }
    pinned([...marks.filter((m) => m.p.point), ...list.filter((m) => m.spot)]);
  };
  /** What the results show: all of the set, or of several sets only what was asked, for they would hide each other. */
  const around = (list) => (list.every((q) => q.set === list[0].set) ? list[0].set.items : [...new Set(list.map((q) => q.item))]);
  function results() {
    const first = queue.filter((q) => !q.back);
    const missed = first.filter((q) => !q.right);
    const next = title === round ? choose(maker.questions(), maker.many()) : [];
    const pool = maker.chosen();
    const names = [...new Set(missed.map((q) => q.item))];
    const right = first.length - missed.length;
    const repeat = missed.length ? button(`Repeat the ${missed.length === 1 ? 'question' : `${missed.length} questions`} you missed`, () => (start(title, missed.map(({ set, item, kind, label }) => ({ set, item, kind, label }))), (repeated = true)), true) : null;
    const more = next.length ? button(next.length > 1 ? `Next ${next.length} questions` : 'Next question', () => start(title, next), !repeat) : null;
    if (repeat && more) more.className = 'ex-word';
    // Plain text for the clipboard, to paste wherever one likes; nothing is sent from here.
    const copied = atlas.word('Copy result', async () => {
      const lost = missed.map((q) => `${q.item.name}${q.label ? ` (${q.label.toLowerCase()})` : ''}`);
      const text = [`${NAME} quiz: ${title}${repeated ? ' (only what was missed before)' : ''}`, `${right} of ${first.length} right the first time`, `Missed: ${[...new Set(lost)].join(', ') || 'none'}`, day(new Date()), title === round ? maker.address() : ''].filter(Boolean).join('\n');
      copied.textContent = (await copy(text)) ? 'Copied' : 'Not copied';
      setTimeout(() => (copied.textContent = 'Copy result'), 1500);
    });
    atlas.openSheet('quiz', {
      title: [`${right} of ${first.length}`, el('span', {}, ' right the first time')],
      sub: `${title}${repeated ? ', only what you missed' : ''}`,
      body: [
        names.length ? el('p', { class: 'ex-tick-head' }, 'You missed') : null,
        names.length ? el('div', { class: 'ex-quiz-rows', role: 'group', 'aria-label': 'Missed' }, names.map((item) => el('button', { type: 'button', onclick: () => atlas.select(faced(item, item.side).id) }, el('span', {}, item.name), icon('into')))) : null,
        el('p', { class: 'ex-note' }, `${atlas.clicks() ? 'Click' : 'Tap'} a part to read about it.${next.length && !maker.factsOnly() ? ` You know ${pool.filter(({ item }) => knows(item)).length} of the ${pool.length} parts in this quiz. ${rule()}` : ''}`),
      ],
      foot: el('div', { class: 'ex-quiz-foot' }, repeat ?? more ?? button('Done', close, true), el('div', { class: 'ex-quiz-also' }, repeat ? more : null, atlas.word('Change the quiz', () => {
        const { lone, group } = before;
        before.group = null;
        close();
        if (group) atlas.isolate([...lone.ids], lone); // to come back to once the sheet is closed
        slots.quiz.focus({ preventScroll: true });
        maker.sheet();
      }), copied)),
    });
    if (!document.activeElement?.closest('.ex-sheet')) root.querySelector('.ex-sheet').focus({ preventScroll: true }); // the button that led here is gone
    atlas.say(`${right} of ${first.length} right the first time`);
  }
  // From a part's sheet one comes back to the results; closing those ends the quiz.
  let was = null; // the sheet that was open
  atlas.on('change', () => {
    if (phase === 'end' && state.selected) showBorders(false); // what lies before it is glass
    if (phase === 'end' && !state.sheet) {
      if (was === 'quiz') close();
      else {
        results();
        aim();
      }
    }
    was = state.sheet;
  });

  // ---------------------------------------------------------------- before a round
  const button = (text, onclick, go = false) => el('button', { class: go ? 'ex-act ex-go' : 'ex-act', type: 'button', onclick }, text);
  // Pressed before the model is here, a button says so and waits. Whatever is opened or pressed meanwhile ends the waiting.
  let waiting = null; // { node, text, go }
  const giveUp = () => {
    if (waiting) waiting.node.textContent = waiting.text;
    waiting = null;
  };
  const patient = (text, go, blue) => {
    const node = button(text, () => {
      if (atlas.three.scene) return go();
      waiting = { node, text: node.textContent, go };
      node.textContent = 'Starting when the model is here';
      atlas.say(node.textContent);
    }, blue);
    return node;
  };
  root.addEventListener('click', giveUp, true);
  atlas.on('change', () => (state.sheet !== 'quiz' || steps.search.open()) && giveUp());
  atlas.on('ready', () => {
    const go = waiting?.go;
    giveUp();
    go?.();
  });
  // Beside the sheet the model shows what is ticked, the rest as glass; without the sheet it is as it was.
  let shown = null; // { was: what stood alone before, only: what this has made of it }
  const show = (items, whole = false) => {
    if (!items || whole || !atlas.wide()) {
      const last = shown;
      shown = null;
      if (!last || state.only !== last.only) return;
      const id = state.selected; // a part tapped on the model meanwhile: it opens among what was on show before
      if (id) atlas.select(null);
      atlas.isolate(last.was && [...last.was.ids], last.was ?? {});
      if (id) atlas.select(id);
      else if (last.view && !phase) state.goal = last.view;
      return;
    }
    if (phase || !atlas.three.scene) return;
    const { was, view } = shown ?? { was: state.only };
    atlas.isolate(idsOf(items));
    shown = { was, view, only: state.only };
    // Looked at from near, what is ticked may lie outside the picture.
    const [w, h] = [root.clientWidth - root.querySelector('.ex-sheet').offsetWidth, root.clientHeight];
    const inView = items.filter((i) => {
      const [x, y] = atlas.onScreen(middle(solid(faced(i, atlas.side()))));
      return x > 0 && x < w && y > 0 && y < h;
    });
    if (2 * inView.length >= items.length) return;
    const { camera, controls } = atlas.three;
    shown.view ??= { target: controls.target.clone(), distance: camera.position.distanceTo(controls.target) };
    atlas.look(null, atlas.side());
  };
  atlas.on('change', () => shown && !phase && state.sheet !== 'quiz' && show(null));
  atlas.on('ready', () => state.sheet === 'quiz' && !phase && maker && maker.preview());
  // A phone turned, or a window made wide or narrow: the sheet is laid out anew.
  let wasWide = atlas.wide();
  atlas.on('resize', () => {
    if (wasWide === atlas.wide()) return;
    wasWide = atlas.wide();
    if (state.sheet === 'quiz' && !phase && maker) maker.sheet();
  });

  // The quiz fits what is on show, and with everything on show it is the last one started, until one has been put together; that one stands as long as the same is on show.
  let made = null; // what was on show when the sheet was last open
  const onShow = () => [...state.on].join();
  const sheet = (text) => {
    const read = text && maker.readFrom(text);
    const all = state.on.has(atlas.whole) || manifest.id !== 'body';
    if (!read && made !== onShow() && !(all && maker.readFrom(store.get('quizmix')?.[manifest.id] ?? ''))) maker.topic(all ? [] : atlas.named() ? [atlas.named()] : atlas.solidOn());
    made = onShow();
    if (state.selected) atlas.select(null);
    maker.sheet();
  };

  // The chosen parts one by one, before any is asked.
  function look(name, list) {
    enter('look');
    title = name;
    queue = list;
    onStage = null;
    step(0);
  }
  function step(i) {
    at = (i + queue.length) % queue.length;
    const { set, item } = queue[at];
    const p = faced(item, item.side);
    countEl.textContent = `${at + 1} of ${queue.length}`;
    barEl.style.setProperty('--p', (at + 1) / queue.length);
    const next = el('button', { class: 'ex-act', type: 'button', onclick: () => step(at + 1) }, 'Next');
    low('look', [], [...heading(item.name, factOf(p)), el('div', { class: 'ex-quiz-pair' }, el('button', { class: 'ex-act', type: 'button', onclick: () => step(at - 1) }, 'Previous'), next), button('Start the questions', () => start(title, choose(maker.questions(), maker.many())), true)], next);
    atlas.nameOnly([p.id]);
    light({ [p.id]: 'right' }, p.id);
    atlas.taps((id) => {
      const q = id && parts.get(parts.get(id).pieceOf ?? id);
      const other = queue.findIndex(({ item }) => item.pair.includes(q));
      if (other >= 0) step(other);
    });
    lift(item.stop);
    aim = () => {
      stand(set.items, [item], () => atlas.look([p.id], item.side));
      seeThrough(p.id);
    };
    aim();
    atlas.say(`${item.name}. ${factOf(p)}`);
    atlas.changed();
  }

  const open = async (id) => {
    try {
      await load();
    } catch (e) {
      console.error('The quiz could not be loaded.', e);
      return atlas.openSheet('quiz', { title: 'Quiz', sub: 'The quiz could not be loaded. Close this and try again.', over: true, body: [] });
    }
    sheet(id);
  };
  slots.quiz.addEventListener('click', () => open());
  atlas.quiz = open; // with these parts, written as in the address
  atlas.on('ready', () => atlas.query.has('quiz') && open(atlas.query.get('quiz')));
  atlas.address.quiz = () => {
    return (phase ? round !== null || phase === 'look' : state.sheet === 'quiz') && maker ? maker.written() || null : null;
  };

  atlas.more.push(() => {
    if (!Object.keys(store.get('quiz') ?? {}).length) return null;
    let sure = false;
    const row = atlas.pickRow('Clear my quiz results', '', () => {
      if (sure) (store.set('quiz', undefined), store.set('quizmix', undefined), keep(false));
      row.lastChild.textContent = sure ? 'Cleared' : 'Tap again to clear them';
      row.disabled = sure;
      sure = true;
    });
    return row;
  });
}
