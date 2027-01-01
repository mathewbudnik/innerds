// Sports, on the page of the body: the muscles at work in a sport stand solid on the glass skeleton, and numbered discs lie on the areas
// that are most often injured. The panel beside or under it is that of the quiz. Everything it says stands in web/sports.json, made by
// tools/build_sports.py; every text there has its source. What is open stands in the address:
//   ?sport   ?sport=soccer   &count=men   &area=knee   &open=acl     the list ~ a sport ~ whose injuries ~ an area ~ the row that is open
import { el, icon, lower, read, stem } from './atlas.js';

const BONES = 'skeletal';
const RANK = ['1st', '2nd', '3rd', '4th', '5th', '6th'];
const APART = 31; // px at least between the middles of two discs, 26 wide and each with a ring of 2; the chosen one is 6 wider
const EDGE = 16; // px at least from the middle of a disc to the edge of the stage
const FRONT = { azimuth: 0, elevation: 0 }; // all discs lie on the front
const BACK = { azimuth: 180, elevation: 0 };
// Rows of which one muscle lies under another, or whose text tells of one side: on the right side what covers it turns to glass, or all are seen from the other side.
const SEEN = { 'running-muscle-stance-gluteals': { clear: 'right-gluteus-minimus' }, 'swim-muscle-entry': { clear: 'right-rhomboid-major' }, 'swim-muscle-pull': { from: BACK }, mtss: { from: { azimuth: -150, elevation: 0 } } }; // shin splints: the inner back edge of the left tibia
const PULL = 40; // px: from here on a pull at the head of the panel counts, on a phone
const TOLD = [['signs', 'Signs'], ['grade', 'How serious it can be']]; // of an injury, where a source says it
const slug = (area) => lower(area).replaceAll(' ', '-');

export function mountSports(atlas) {
  if (atlas.manifest.id !== 'body') return;
  const { root, slots, steps, state, parts } = atlas;
  const sheetEl = root.querySelector('.ex-sheet');
  const button = el('button', { class: 'ex-bar-sports', type: 'button', onclick: () => open() }, icon('running'), el('span', {}, 'Sports'));
  slots.reset.before(button);
  const layer = el('div', { class: 'ex-discs', role: 'group', 'aria-label': 'Most often injured, on the body', hidden: true });
  root.querySelector('.ex-labels').after(layer);

  let data = null; // web/sports.json
  let groups = null; // the word groups: a fact may name one in place of its parts
  let at = null; // what is open: {} the list, { sport, count, row: the area, open: id of the row that is open }
  let before = null; // the body as it was, to give back
  let was = null; // the sheet that was open last

  const load = async () => {
    const [sports, study] = await Promise.all([read('sports.json'), read('study.json')]);
    groups = new Map(study.groups.filter((g) => (g.page ?? 'body') === 'body').map((g) => [g.id, g.ids]));
    data = sports;
  };
  const partsOf = (ids) => [...new Set(ids.flatMap((id) => atlas.membersOf(groups.get(id) ?? [id])))];
  const factIds = (facts) => facts.flatMap((id) => data.facts[id].ids);
  const injuriesIn = (row, sport) => (row.guest ? [row.guest] : data.injuries.filter((i) => i.area[sport.id] === row.area));
  /** An injury of this sport, or one its texts lead to though none of its areas has it (concussion in soccer). */
  const injuryOf = (id, sport) => data.injuries.find((i) => i.id === id && (i.area[sport.id] || sport.about.some((f) => data.facts[f].to?.row === id)));

  // ---------------------------------------------------------------- numbers
  /** A share in whole percent, unless another row would look the same and is not. */
  const value = ({ value: n }, { unit, rows }) => {
    if (unit === 'rate') return n.toFixed(1);
    return rows.some((r) => r.value !== n && Math.round(r.value) === Math.round(n)) ? String(n) : String(Math.round(n));
  };
  const told = (row, count, percent = '%') => (count.unit === 'rate' ? `${value(row, count)} injuries per 1,000 hours` : `${value(row, count)}${percent} of injuries`);
  const spoken = (row, count) => `${row.area}, ${RANK[count.rows.indexOf(row)]}, ${told(row, count, ' percent')}`;

  // ---------------------------------------------------------------- the panel
  const head = (text, more) => el('h3', { class: 'ex-tick-head' }, el('span', {}, text), more ? el('span', {}, more) : null);
  /** The sources of one view, numbered as they come up in it: cite(id) is the number behind a text, of several "1, 2"; cite.list() what stands at the end. */
  const citing = () => {
    const cited = [];
    const cite = (ids) => el('sup', {}, [ids].flat().map((id) => {
      if (!cited.includes(id)) cited.push(id);
      return cited.indexOf(id) + 1;
    }).join(', '));
    cite.list = () => [head('Sources'), cited.map((id, i) => {
      const s = data.sources[id];
      return el('div', { class: 'ex-source' }, el('b', {}, String(i + 1)), el('a', { class: 'ex-link', href: s.url, target: '_blank', rel: 'noopener noreferrer' }, s.title), el('div', {}, `${s.authors}. ${s.journal}, ${s.year}`));
    })];
    return cite;
  };
  const says = (id, cite) => {
    const { text, list, source, to } = data.facts[id];
    const go = to && el('a', { class: 'ex-link', href: atlas.pageUrl('body', { sport: at.sport.id, open: to.row }), onclick: (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return; // in a tab of its own
      e.preventDefault();
      open(at.sport.id, { count: at.count.id, row: to.row });
    } }, to.text);
    return [el('p', { class: 'ex-text' }, text, cite(source), go ? [' ', go] : null), list ? el('ul', { class: 'ex-text' }, list.map((x) => el('li', {}, x))) : null];
  };
  /** Before all else that is told of an injury. */
  const help = (ids, cite) => el('div', { class: 'ex-sports-help' }, el('h4', {}, 'When to get help'), ids.map((id) => says(id, cite)));
  const LEARNING = 'For learning, not for diagnosis or treatment.';
  /** Rows that open in place, one at a time: [{ id, title, body }]. */
  const folds = (list) => el('div', { class: 'ex-quiz-rows ex-sports-folds' }, list.flatMap(({ id, title, more, body }) => [
    el('button', { type: 'button', 'data-fold': id, 'aria-expanded': String(at.open === id), onclick: () => unfold(at.open === id ? null : id) }, el('span', {}, title, more ? el('small', {}, more) : null), icon('into')),
    el('div', { hidden: at.open !== id }, body),
  ]));
  /** Bring the open row into sight, its name before all. */
  const reveal = () => {
    const row = sheetEl.querySelector('[aria-expanded="true"]');
    if (row) for (const node of [row.nextSibling, row]) node.scrollIntoView({ block: 'nearest' });
  };
  const unfold = (id) => {
    at.open = id;
    bare();
    for (const row of sheetEl.querySelectorAll('[data-fold]')) {
      const on = row.dataset.fold === id;
      row.setAttribute('aria-expanded', String(on));
      row.nextSibling.hidden = !on;
    }
    reveal();
    stage();
    atlas.changed(); // the address
  };

  const listOf = () => ({
    title: 'Sports',
    body: el('div', { class: 'ex-quiz-rows ex-sports-list' }, data.sports.map((s) => el('button', { type: 'button', 'data-id': s.id, onclick: () => go({ sport: s, count: s.counts[0] }) }, icon(s.id), el('span', {}, s.title), icon('into')))),
  });
  const sportOf = ({ sport, count }) => {
    const cite = citing();
    const most = Math.max(...count.rows.map((r) => r.value));
    const level = count.rows.filter((r, i) => i && r.value === count.rows[i - 1].value).map((r) => `${count.rows[count.rows.indexOf(r) - 1].area} is level with ${lower(r.area)}. `);
    return {
      title: sport.title,
      body: [
        sport.counts.length > 1 ? el('div', { class: 'ex-sports-tabs', role: 'group', 'aria-label': 'Whose injuries' }, sport.counts.map((c) => el('button', { type: 'button', 'data-id': c.id, 'aria-pressed': String(c === count), onclick: () => go({ sport, count: c }, c.id) }, c.label))) : null,
        el('p', { class: 'ex-sports-who' }, count.who, cite(count.source)),
        head('Most often injured', count.unit === 'rate' ? 'Per 1,000 hours' : 'Share of injuries'),
        el('div', { class: 'ex-sports-rank' }, count.rows.map((row, i) => el('button', { type: 'button', 'data-id': slug(row.area), 'aria-label': `${spoken(row, count)}${injuriesIn(row, sport).length ? '' : row.care ? ', when to get help' : ''}`, onclick: () => go({ sport, count, row }), onpointerenter: (e) => e.pointerType !== 'touch' && light(row), onpointerleave: () => light(null) },
          el('b', { class: 'ex-disc' }, String(i + 1)), el('span', {}, row.area, !injuriesIn(row, sport).length && row.care ? el('small', {}, 'When to get help') : null), el('i', { style: `width:${(100 * row.value) / most}%` }), el('span', {}, `${value(row, count)}${count.unit === 'rate' ? '' : '%'}`), icon('into')))),
        el('p', { class: 'ex-note' }, `${level.join('')}The numbers lie on the left side of the body and count both sides.`),
        head('Muscles at work'),
        folds(sport.muscles.map((id) => ({ id, title: data.facts[id].title, body: says(id, cite) }))),
        head('How often'),
        sport.about.map((id) => [data.facts[id].title === 'How often' ? null : el('h4', {}, data.facts[id].title), says(id, cite)]),
        cite.list(),
        atlas.word('Quiz me on these parts', () => {
          const ids = new Set(atlas.listed(partsOf(factIds(sport.muscles))).map((p) => stem(p.id)));
          close();
          atlas.quiz([...ids].join());
        }),
      ],
    };
  };
  const areaOf = ({ sport, count, row }) => {
    const cite = citing();
    const injuries = injuriesIn(row, sport);
    const links = (ids) => [...new Map(atlas.listed(partsOf(ids)).map((p) => [stem(p.id), p]).reverse()).values()].reverse(); // of a pair the left one, where the disc is
    return {
      title: row.area,
      sub: row.guest ? null : `${count.label}, ${told(row, count)}`,
      body: [
        row.guest ? null : says(row.fact, cite),
        row.care ? help(row.care, cite) : null,
        injuries.length ? [head('Injuries'), folds(injuries.map((injury) => ({ id: injury.id, title: injury.title, more: injury.medical, body: [
          help(injury.care, cite), el('p', { class: 'ex-note' }, LEARNING),
          el('h4', {}, 'What it is'), injury.what.map((id) => says(id, cite)),
          el('h4', {}, 'How it happens'), injury.how.map((id) => says(id, cite)),
          TOLD.map(([key, name]) => injury[key].length ? [el('h4', {}, name), injury[key].map((id) => says(id, cite))] : null),
          row.guest ? null : [el('h4', {}, 'How often'), injury.share[sport.id].map((id) => says(id, cite))],
          el('h4', {}, 'Structures'), el('p', { class: 'ex-text' }, links(injury.ids).map((p, i) => [i ? ', ' : '', atlas.wayTo(p, i ? atlas.midway(p) : atlas.plain(p))]), injury.beside.length ? ['. Beside it on the left leg: ', links(injury.beside).map((p, i) => [i ? ', ' : '', atlas.wayTo(p, atlas.midway(p))])] : null),
        ] })))] : el('p', { class: 'ex-note' }, 'The model shows where this area is. Single injuries are not described for it.'),
        el('p', { class: 'ex-note' }, `${LEARNING} Put together from the sources below, not reviewed by a physician. If you are worried about an injury, see a doctor.`),
        cite.list(),
      ],
    };
  };

  /** Lay out the panel for what is open; `focus` is the data-id of what has the focus then, else the panel itself has it. */
  const show = (focus) => {
    root.dataset.sports = at.row ? 'area' : at.sport ? 'sport' : 'list';
    if (!state.quiet) atlas.quiet(true);
    tall(false);
    const { title, sub, body } = at.row ? areaOf(at) : at.sport ? sportOf(at) : listOf();
    atlas.openSheet('sports', { title, sub, body: el('div', { class: 'ex-sports' }, body), over: !at.sport && !atlas.wide() });
    if (at.sport) sheetEl.querySelector('.ex-sheet-head').prepend(el('button', { class: 'ex-sports-back', type: 'button', 'aria-label': `Back to ${at.row ? lower(at.sport.title) : 'all sports'}`, onclick: up }, icon('back'), at.row ? at.sport.title : null));
    sheetEl.focus({ preventScroll: true });
    if (focus) sheetEl.querySelector(`[data-id="${focus}"]`)?.focus();
    reveal();
    marks();
    stage();
  };
  let left = 0; // how far the panel of a sport was scrolled when one of its areas was opened
  const go = (next, focus) => {
    const back = at?.row && !next.row && next.sport === at.sport;
    if (at?.sport && !at.row) left = sheetEl.querySelector('.ex-sheet-body').scrollTop;
    else if (!back) left = 0;
    at = next;
    bare();
    show(focus);
    if (back) sheetEl.querySelector('.ex-sheet-body').scrollTop = left;
  };
  /** One step back: from an area to its sport, from a sport to the list. */
  const up = () => (at.row ? go({ sport: at.sport, count: at.count }, slug(at.row.area)) : at.sport ? go({}, at.sport.id) : close());

  // On a phone the head of the panel is pulled up to make it tall, and down again; pulled down from there it closes, as any sheet does.
  const pull = { id: null, y: 0, grab: false };
  const tall = (on) => {
    const { top } = sheetEl.getBoundingClientRect();
    sheetEl.toggleAttribute('data-tall', on);
    if (state.sheet) atlas.glide(sheetEl, top); // closed, it comes up as any sheet does
  };
  const pulls = (e) => state.sheet === 'sports' && at?.sport && !atlas.wide() && e.target.closest('.ex-grab, .ex-sheet-head') && !e.target.closest('button, a');
  root.addEventListener('pointerdown', (e) => {
    if (!pulls(e)) return;
    Object.assign(pull, { id: e.pointerId, y: e.clientY, grab: Boolean(e.target.closest('.ex-grab')) });
    if (sheetEl.hasAttribute('data-tall')) e.stopPropagation(); // else the frame would close it
  }, true);
  for (const kind of ['pointerup', 'pointercancel']) root.addEventListener(kind, (e) => {
    if (e.pointerId !== pull.id) return;
    pull.id = null;
    const by = e.clientY - pull.y;
    if (kind === 'pointercancel') return;
    if (Math.abs(by) < 6 && pull.grab) tall(!sheetEl.hasAttribute('data-tall'));
    else if (by < -PULL) tall(true);
    else if (by > PULL && sheetEl.hasAttribute('data-tall')) tall(false);
  }, true);

  // ---------------------------------------------------------------- the body
  let aim = () => {}; // brings the camera to where it belongs now
  const bones = () => [...parts.values()].filter((p) => p.own.includes(BONES) && p.meshes.length).map((p) => p.id);
  /** What was hidden in the sheet of a part stays hidden until something else is opened here. */
  const bare = () => before && state.hidden.size && atlas.showAll();
  /** What is open stands solid on the glass skeleton; without a sport the body is as it was. */
  const stage = () => {
    const { sport, row, open } = at;
    if (!sport) return giveBack();
    if (!before) {
      before = { view: atlas.bound(), only: state.only, hidden: [...state.hidden], off: state.off };
      state.off = new Set([...state.off].filter((id) => id !== BONES)); // they are the glass around it
      atlas.nameOnly([]);
      if (state.hidden.size) atlas.showAll();
      atlas.taps((id) => (id ? atlas.leap(() => atlas.select(id)) : atlas.stepBack(state.sheet === 'sports' ? ['pad'] : ['pad', 'link'])));
    }
    const injury = row && (open ? injuryOf(open, sport) : row.guest);
    // Bursae are only drawn where an injury names them: at the knee they would lie as dark drops on the ligaments.
    const hurt = row ? injuriesIn(row, sport).flatMap((i) => i.ids) : [];
    const lit = partsOf(injury ? injury.ids : factIds(row ? [row.fact] : open ? [open] : sport.muscles)).filter((p) => !p.id.endsWith('-bursa') || hurt.includes(p.id));
    const beside = row && open ? injuryOf(open, sport).beside : [];
    atlas.isolate([...lit.map((p) => p.id), ...beside]);
    atlas.paint(row && open ? Object.fromEntries(lit.map((p) => [p.id, 'right'])) : null);
    const near = lit.filter((p) => atlas.sideName(p) !== 'right');
    const { clear, from } = SEEN[open] ?? {};
    const behind = near.filter((p) => Math.cos((p.view?.azimuth ?? 0) * Math.PI / 180) < 0).length >= near.length / 2;
    const side = !open ? FRONT : (from ?? (row ? near.find((p) => p.view)?.view ?? FRONT : behind ? BACK : FRONT));
    aim = () => atlas.look(row && open ? [near[0].id] : row || open ? (clear ? lit : near).map((p) => p.id) : bones(), side, { wide: true }); // an injury: its first structure, the patella and not the whole femur
    aim();
    atlas.uncover(beside.length ? near[0].id : clear);
  };
  const giveBack = () => {
    if (!before) return;
    const { view, only, hidden, off } = before;
    before = null;
    state.off = off;
    atlas.taps(null);
    atlas.nameOnly(null);
    atlas.paint(null);
    atlas.uncover(null);
    if (state.hidden.size) atlas.showAll();
    atlas.isolate(only && [...only.ids], only ?? {});
    for (const id of hidden) atlas.hide(id);
    atlas.goTo(view);
  };
  const close = () => {
    at = null;
    delete root.dataset.sports;
    atlas.quiet(false);
    if (state.sheet) atlas.closeSheet();
    marks();
    giveBack();
    button.focus({ preventScroll: true });
  };

  // ---------------------------------------------------------------- the numbered discs
  let discs = []; // { row, node }
  const marks = () => {
    discs = (at?.count?.rows ?? []).map((row, i) => ({ row, node: el('button', { type: 'button', 'aria-label': `${spoken(row, at.count)}${row === at.row ? ', selected' : ''}`, 'data-on': row === at.row, onclick: () => go({ sport: at.sport, count: at.count, row }), onpointerenter: (e) => e.pointerType !== 'touch' && light(row), onpointerleave: () => light(null) }, el('b', { class: 'ex-disc' }, String(i + 1))) }));
    layer.replaceChildren(...discs.map((d) => d.node));
    place();
  };
  /** The mouse on a row lights its disc, and the other way round. */
  const light = (row) => {
    for (const d of discs) d.node.toggleAttribute('data-lit', d.row === row);
    for (const node of sheetEl.querySelectorAll('.ex-sports-rank > button')) node.toggleAttribute('data-lit', Boolean(row) && node.dataset.id === slug(row.area));
  };
  const place = () => {
    if (!discs.length || !atlas.three.scene) return;
    const [w, h] = atlas.wide() ? [sheetEl.offsetLeft, root.clientHeight] : [root.clientWidth, sheetEl.offsetTop];
    const spots = discs.map(({ row }) => atlas.screenOf(row.spot)).map((s) => s && [s[0] - root.offsetLeft, s[1]]).map((s) => (s && s[0] > 0 && s[1] > 0 && s[0] < w && s[1] < h ? s : null)); // null: out of the picture
    // Two that would lie over one another move apart, each by half, and none over the edge.
    const there = spots.flatMap((s, i) => (s ? [[s, discs[i].row === at.row ? 3 : 0]] : []));
    for (let n = 0, moved = true; moved && n < 200; n++) {
      moved = false;
      for (const [s] of there) [s[0], s[1]] = [Math.max(EDGE, Math.min(s[0], w - EDGE)), Math.max(EDGE, Math.min(s[1], h - EDGE))];
      there.forEach(([a, more], i) => there.slice(0, i).forEach(([b, other]) => {
        const [x, y] = [a[0] - b[0], a[1] - b[1]];
        const [far, least] = [Math.hypot(x, y), APART + more + other];
        if (far >= least) return;
        const by = (least + 0.5 - far) / 2 / (far || 1);
        const [dx, dy] = far ? [x * by, y * by] : [0, least / 2];
        [a[0], a[1], b[0], b[1]] = [a[0] + dx, a[1] + dy, b[0] - dx, b[1] - dy];
        moved = true;
      }));
    }
    layer.toggleAttribute('data-away', Math.cos(atlas.side().azimuth * Math.PI / 180) < 0); // seen from behind, the spots face away
    discs.forEach(({ node }, i) => {
      node.style.visibility = spots[i] ? '' : 'hidden';
      if (spots[i]) node.style.transform = `translate(${spots[i].map((v) => `${v.toFixed(1)}px`).join()})`;
    });
  };
  atlas.on('frame', place);

  // ---------------------------------------------------------------- the frame
  atlas.on('change', () => {
    layer.hidden = !at?.sport || state.sheet !== 'sports' || Boolean(at.open); // none lies over what an open row tells of
    if (state.sheet) was = state.sheet;
    // Closed by its cross, the panel gives the body back; the sheet of a part leads back to the panel. Not at once: a link may be on its way to another sheet.
    else if (at) setTimeout(() => at && !state.sheet && (was === 'sports' ? close() : show()));
  });
  let wasWide = atlas.wide();
  atlas.on('resize', () => {
    const turned = wasWide !== atlas.wide();
    wasWide = atlas.wide();
    if (!at || state.sheet !== 'sports') return;
    if (turned) show(); // the phone has been turned
    else {
      atlas.refit();
      if (at.sport) aim();
    }
  });
  steps.sports = { open: () => at !== null, close: () => up(), depth: () => (at.row ? 2 : at.sport ? 1 : 0) }; // the list is the step of the sheet
  atlas.address.sport = () => at && (at.sport?.id ?? true);
  atlas.address.count = () => (at?.sport && at.count !== at.sport.counts[0] ? at.count.id : null);
  atlas.address.area = () => at?.row && slug(at.row.area);
  atlas.address.open = () => at?.open;

  /** The list, a sport, or in it an area or an injury, which stands in its area. */
  const open = async (id, { count, area, row } = {}) => {
    try {
      await load();
    } catch (e) {
      console.error('The sports could not be loaded.', e);
      return atlas.openSheet('sports', { title: 'Sports', sub: 'The sports could not be loaded. Close this and try again.', over: true, body: [] });
    }
    if (!atlas.three.scene) {
      atlas.soon('Sports');
      await atlas.ready;
    }
    while (state.sheet) steps.sheet.close();
    if (steps.apart.open()) steps.apart.close();
    const sport = data.sports.find((s) => s.id === id);
    if (!sport) return go({});
    const counts = sport.counts.find((c) => c.id === count) ?? sport.counts[0];
    const injury = injuryOf(row, sport);
    const its = injury && !injury.area[id] ? { area: Object.values(injury.area)[0], guest: injury } : counts.rows.find((r) => (injury ? r.area === injury.area[id] : slug(r.area) === area));
    go({ sport, count: counts, row: its, open: injury || (!its && sport.muscles.includes(row)) ? row : null });
  };
  atlas.sports = open;
  /** The injuries that name this part, on either side: [{ sport, row, title }], each once, in the first sport that has it. */
  atlas.sports.of = async (id) => {
    await load();
    return data.injuries.filter((i) => partsOf(i.ids).some((p) => stem(p.id) === stem(id))).map((i) => ({ sport: Object.keys(i.area)[0], row: i.id, title: i.title }));
  };
  /** What the search finds here: the sports, and every injury once for each sport it stands in; for words that mean something near it, under a name that says so (alsoFind). */
  atlas.sports.names = async () => {
    await load();
    return data.sports.flatMap((s) => [{ id: s.id, name: s.title, same: s.same ?? [], where: 'Sport' }, ...data.injuries.filter((i) => i.area[s.id]).flatMap((i) => [{ name: i.title, words: i.same }, ...(i.alsoFind ?? [])].map(({ name, words }) => ({ id: s.id, row: i.id, name, same: words, where: `Injury, ${lower(s.title)}` })))]);
  };
  atlas.on('ready', async () => {
    const { query } = atlas;
    if (!query.has('sport')) return;
    const part = query.get('part');
    await open(query.get('sport'), { count: query.get('count'), area: query.get('area'), row: query.get('open') });
    if (at?.sport && parts.has(part)) atlas.leap(() => atlas.select(part)); // a link from the sheet of a part that was opened here
  });
}
