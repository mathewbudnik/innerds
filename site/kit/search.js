// Search: every part, word group and model of the whole atlas, whatever is on show. The list comes from web/search.json, which
// tools/build_search.mjs writes and then tries with every word of tools/check_words.py, through the same find() as here.
import { el, hueOf, icon, lower, most, read, sought, stem } from './atlas.js';

// ---------------------------------------------------------------- finding, without a page: the build uses it too
const SMALL = ['of', 'the', 'a', 'and']; // words that do not count
const KIND = { Muscular: 'muscle', Skeletal: 'bone' }; // "deltoid muscle": said along with a name, it says no more than the system
const COUNT = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth']; // ribs, vertebrae and rays stand in this order, not by the alphabet
const COUNTED = ['rib', 'toe', 'metatarsal', 'metacarpal', 'vertebra', 'vertebrae', 'nerve', 'cn']; // a number beside one of these counts them: "rib 5" is the fifth rib
const ROMAN = ['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii'];
const SURE = 4; // letters typed before something not drawn is spoken of
const NEAR = 8; // most rows for a word that is spelled another way
/** Of the words that lead to a part of the body ("in"), those that are no piece of it: everyday or other names for all of it, and the place it is at. */
const NO_PIECE = new RegExp([
  /^(muscles?|(deep )?veins?|nerves?|arteries|ligaments?|discs?|cartilages|membrane|bursa|lymph nodes|joint capsule|small (deep )?(muscles|branches)|venous sinuses|chambers|menisci|crown|bridge|tip|cruciate ligament) (of|for|in|above|below|between|along)\b/,
  /^(outer|inner|external|underarm|leg|arm|chest|pelvic|wrist|ankle) (ears?|meniscus|lymph .+|bands?.*)$/,
  /\b(calf|cheek|chin|heart|breathing|forehead|eyelid|winking|lip|jaw|chewing|shoulder|shin|smiling|temple|rib) muscles?$/,
  /\b(nose|coccygeal|tail|elbow|forehead) bone$/,
  /^(big toe|heel|shin|temple|chin|forehead|abs|anus|lips|nostrils|palate|roof of the mouth|perineum|earlobe|integument|back passage|blind gut|funny bone|tailbone|floating rib|adam's apple|lower neck arteries|muscle bands of the colon)$/,
  /^(crossed ligaments|semilunar cartilages|syndesmosis|high ankle sprain|(anterior|posterior) inferior tibiofibular ligament|dorsal sacroiliac ligament|round ligament of the femur|ligamentum flavum|lateral collateral ligament of the elbow|triangular fibrocartilage complex|distal radioulnar joint|hip capsule|subdeltoid bursa|housemaid's knee)$/,
  /^(first|second) (cervical vertebra|cranial nerve)$|^(cranial nerve|cn) ii?$|^(all|pll|ucl|lucl|tfcc)$|^(brain stem|smell nerve|nerve of sight|olfactory nerve|caval vein|celiac artery|celiac gangli.+|kidney (artery|vein)|gonadal .+|internal spermatic artery|testicles?|testis|sperm ducts|vas deferens|ductus deferens|levator ani and coccygeus|longus colli and longus capitis|tear gland and ducts)$/,
  /^(gallstones|hormones|adrenaline|stomach acid|(digestive )?enzymes|absorption|pee|urine|back pain|(slipped|herniated) disc)$/,
].map((r) => r.source).join('|'), 'i');

const singular = (w) => (w.endsWith('ies') ? `${w.slice(0, -3)}y` : /[^sui]s$/.test(w) ? w.slice(0, -1) : w); // nerves, arteries; not meniscus, pelvis
export function pieces(text) {
  const all = text.toLowerCase().replaceAll(/['’]/g, '').match(/[a-z0-9]+/g) ?? [];
  const rest = all.filter((w) => !SMALL.includes(w));
  return rest.length ? rest : all;
}
/** What is typed, with "5th", or a 5 beside something that is counted, written as in the names. */
const typedPieces = (text) => {
  const all = pieces(text);
  const counted = all.some((w) => COUNTED.includes(singular(w)));
  return all.map((w) => {
    const n = /^\d+(st|nd|rd|th)$/.test(w) || (counted && /^\d+$/.test(w)) ? parseInt(w, 10) : 0;
    if (all.includes('cn')) return ROMAN[n - 1] ?? w;
    return (all.includes('toe') && { 1: 'great', 5: 'little' }[n]) || (COUNT[n - 1] ?? w);
  });
};
const same = (a, b) => singular(a) === singular(b);
const begins = (typed, w) => w.startsWith(typed) || same(typed, w);

/** All that can be found, from web/search.json: parts, groups and models, each with everything it is called. */
export function entriesOf({ models, parts, groups, terms = [] }) {
  const saying = (text, how) => ({ text, how, words: pieces(text), joined: pieces(text).join('') });
  const entry = (it, page, kind, name, others, inside, where = '') => ({ ...it, page, kind, name, order: name.replace(/^\w+/, (w) => (COUNT.includes(w.toLowerCase()) ? String(COUNT.indexOf(w.toLowerCase()) + 10) : w)), where, extra: KIND[where.split(', ')[0]], says: [saying(name, 'name'), ...others.map((t) => saying(t, 'same')), ...inside.map((t) => saying(t, 'in'))] });
  const whereOf = new Map(Object.entries(parts).flatMap(([page, list]) => list.flatMap((p) => [p.id ?? p.left, stem(p.id ?? p.left)].map((id) => [`${page}/${id}`, p.where]))));
  return [
    ...Object.entries(parts).flatMap(([page, list]) => list.map((p) => entry(p, page, 'part', p.name, p.same ?? [], p.in ?? [], p.where))),
    ...groups.map((g) => entry(g, g.page ?? 'body', 'group', g.title, g.words, [], whereOf.get(`${g.page ?? 'body'}/${g.ids[0]}`))),
    ...models.map((m) => entry(m, m.page, 'model', m.name, [m.title], [])),
    ...terms.map((t) => entry(t, 'body', 'term', t.word, [], [])),
  ];
}

/** How well a name fits what is typed: 0 is the same, more is worse, Infinity not at all. Whole words before beginnings of words, the name before other names. */
function fit(typed, says, main) {
  const { words, joined, how } = says;
  const [other, text] = [how === 'name' ? 0 : how === 'same' ? 1 : 2, typed.join('')];
  if (joined === text) return other / 10;
  if (words.length === typed.length && typed.every((t, i) => same(t, words[i]))) return other / 10 + 0.05; // one and many
  const whole = typed.every((t) => words.some((w) => same(t, w))) ? 0 : 2;
  const late = other && 3 + other * 2;
  if (joined.startsWith(text) && begins(typed[0], words[0])) return 1 + whole + late;
  if (typed.every((t) => words.some((w) => begins(t, w)))) return 2 + whole + late;
  if (other && typed.every((t) => words.some((w) => begins(t, w)) || main.some((w) => begins(t, w)))) return 9 + other;
  return Infinity;
}

/** How many letters are wrong, up to `most`: one missing, one too many, another one, or two the other way round. What the word goes on with counts half a letter. */
function slips(typed, w, most) {
  let [last, row] = [[], Array.from({ length: w.length + 1 }, (_, i) => i)];
  for (let i = 1; i <= typed.length; i++) {
    const next = [i];
    for (let k = 1; k <= w.length; k++) {
      next[k] = Math.min(row[k] + 1, next[k - 1] + 1, row[k - 1] + (typed[i - 1] === w[k - 1] ? 0 : 1));
      if (i > 1 && k > 1 && typed[i - 1] === w[k - 2] && typed[i - 2] === w[k - 1]) next[k] = Math.min(next[k], last[k - 2] + 1);
    }
    [last, row] = [row, next];
  }
  const n = Math.min(row[w.length], Math.min(...row) + 0.5);
  return Math.floor(n) <= most ? n : Infinity;
}

/**
 * What a text finds, best first: { hits: [{ entry, says }], close }. "close": nothing is called that, but these are spelled nearly so,
 * or fit a part of what was typed. "says" is the name that fits. "here" is the page one is on: at equal fit its own come first, then the body's, and groups before single parts.
 */
export function find(entries, text, here = 'body') {
  const typed = typedPieces(text);
  const unsided = typed.filter((t) => t !== 'left' && t !== 'right');
  const rank = (list, measure) => {
    const hits = [];
    for (const entry of list) {
      let best = { score: Infinity };
      for (const says of entry.says) {
        const fits = measure(entry, says);
        const score = fits < 1 || here === 'body' || entry.page === here ? fits : fits + 2; // inside an organ, what would lead out of it stands lower
        if (score < best.score) best = { entry, says, score };
      }
      if (best.entry) hits.push(best);
    }
    const near = ({ entry }) => (entry.page === here ? 0 : entry.page === 'body' ? 1 : 2) + ({ group: -0.5, model: 0.5, sport: 0.7 }[entry.kind] ?? 0);
    const titled = ({ entry }) => (unsided.some((t) => entry.says[0].words.some((w) => same(t, w))) ? 0 : 1); // "groin pain": the groin strain before what else hurts there
    return hits.sort((a, b) => a.score - b.score || near(a) - near(b) || titled(a) - titled(b) || a.entry.order.localeCompare(b.entry.order));
  };
  const all = (words, sided) =>
    rank(entries, (entry, says) => {
      const now = entry.left || entry.kind === 'group' ? sided : words; // of a pair the side says which one, not what
      if (!now.length) return Infinity;
      const short = now.length > 1 && entry.extra ? now.filter((w) => !same(w, entry.extra)) : now;
      const score = fit(now, says, entry.says[0].words);
      return short.length && short.length < now.length ? Math.min(score, fit(short, says, entry.says[0].words) + 0.3) : score;
    });
  const hits = all(typed, unsided);
  // "hormones": the system that is plainly called so, the hormone glands, before the single glands that the word leads to.
  const plain = hits[0]?.says.how === 'in' && hits[0].score < 1 ? hits.findIndex(({ entry, says }) => entry.kind === 'system' && typed.every((t) => says.words.some((w) => same(t, w)))) : -1;
  if (plain > 0) hits.unshift(...hits.splice(plain, 1));
  if (hits.length || !typed.length) return { hits, close: false };

  const allowed = (t) => (t.length < 4 ? 0 : t.length < 7 ? 1 : 2);
  const words = unsided.length ? unsided : typed;
  const slip = new Map(words.map((t) => [t, new Map()]));
  const off = (t, w) => {
    const known = slip.get(t);
    if (!known.has(w)) known.set(w, begins(t, w) ? 0 : slips(t, w, allowed(t)));
    return known.get(w);
  };
  const spelled = rank(entries, (entry, says) => words.reduce((sum, t) => sum + Math.min(...says.words.map((w) => off(t, w))), 0) + (says.how === 'name' ? 0 : 0.2));
  const good = spelled.filter((h) => h.score < spelled[0].score + 1);
  if (good.length) return { hits: good.slice(0, NEAR), close: true };
  const known = words.filter((t) => t.length > 2 && all([t], [t]).length);
  return { hits: known.length && known.length < words.length ? all(known, known).slice(0, NEAR) : [], close: true };
}

/** What to say of things that are looked for but not drawn ("not_drawn" in study.json), found by the beginnings of words as all else is, once each word of it is begun. */
export function notDrawn(list, text) {
  const typed = pieces(text);
  const long = typed.join('').length >= SURE;
  return list?.find(({ words }) => words.some((w) => {
    const says = pieces(w);
    const meant = (t, x) => (long ? begins(t, x) : t === x);
    return typed.length > 0 && typed.every((t) => says.some((x) => meant(t, x))) && says.every((x) => typed.some((t) => meant(t, x))); // "nerve" alone is not yet "pectoral nerve"
  }))?.text;
}

// ---------------------------------------------------------------- the field and its list
let index = null; // made once, for a model and for the ones opened inside it
const load = async () => {
  const [data, { terms, not_drawn: missing }] = await Promise.all([read('search.json'), read('study.json')]);
  return (index ??= { ...data, missing, entries: entriesOf({ ...data, terms }) });
};

export function mountSearch(atlas) {
  const { root, slots, steps, manifest, parts, systems, home, state, signal } = atlas;
  const here = manifest.id;
  const id = `ex-hits${atlas.inside ? '-inside' : ''}`;
  const input = el('input', {
    class: 'ex-query', type: 'search', placeholder: here === 'body' ? 'Find any part or organ' : 'Find a part', 'aria-label': 'Find any part or organ',
    role: 'combobox', 'aria-haspopup': 'grid', 'aria-controls': id, 'aria-expanded': 'false', 'aria-autocomplete': 'list',
    autocomplete: 'off', autocapitalize: 'off', autocorrect: 'off', spellcheck: 'false', enterkeyhint: 'search',
  });
  const note = el('p', { class: 'ex-note ex-hits-note', hidden: true });
  const grid = el('div', { id, role: 'grid', 'aria-label': 'Parts and organs' });
  const hits = el('div', { class: 'ex-box ex-hits', hidden: true }, note, grid);
  slots.search.append(icon('search'), input);
  root.append(hits);
  let data = null;
  let known = new Set(); // the names of the parts of the body, and their other names

  // ---- choosing
  /** The parts an id without its side stands for. */
  const partsOf = (id) => (parts.has(id) ? [parts.get(id)] : [...parts.values()].filter((p) => stem(p.id) === id));
  const centerOf = ({ meshes: [mesh], spot }) => {
    if (spot) return spot.mesh.localToWorld(spot.local.clone());
    if (!mesh.geometry.boundingSphere) mesh.geometry.computeBoundingSphere();
    return mesh.localToWorld(mesh.geometry.boundingSphere.center.clone());
  };
  /** Which of a pair the name alone means: the side that was typed, else the one nearer to the viewer; seen from the middle, the one on show. */
  const sideFor = (entry) => {
    const said = pieces(input.value).find((w) => w === 'left' || w === 'right');
    if (said) return said;
    const [left, right] = [parts.get(entry.left), parts.get(entry.right)];
    if (entry.page !== here || !left || !right) return 'left';
    const { camera } = atlas.three;
    if (camera && (left.meshes.length || left.spot) && (right.meshes.length || right.spot)) {
      const [l, r] = [left, right].map((p) => centerOf(p).distanceTo(camera.position));
      if (Math.abs(l - r) > 0.01 * Math.min(l, r)) return l < r ? 'left' : 'right';
    }
    return !atlas.solid(left) && atlas.solid(right) ? 'right' : 'left';
  };
  /** Does this word stand for a piece of a part of the body that has no shape and no point of its own? Of a point the words are only what lies near it. */
  const isPiece = ({ page, kind, where, name }, says) => {
    if (page !== 'body' || kind !== 'part' || says?.how !== 'in' || / (at|on) the /.test(where) || known.has(says.text.toLowerCase()) || NO_PIECE.test(says.text)) return false;
    const bag = (text) => pieces(text).map(singular).filter((w) => w !== 'bone').sort().join(' ');
    return bag(says.text) !== bag(name); // "gemellus superior", "testicular vein"
  };
  const choose = (entry, side, says) => {
    const part = entry.id ?? entry[side ?? sideFor(entry)];
    const piece = isPiece(entry, says);
    Object.assign(sought, { id: piece ? part : null, word: says?.text });
    steps.search.close();
    if (entry.kind === 'model') entry.page === here ? atlas.about() : atlas.open(entry.page);
    else if (entry.kind === 'term') return entry.page === here ? atlas.terms(entry.word) : atlas.open(entry.page, { sheet: 'terms' });
    else if (entry.kind === 'sport') atlas.sports(entry.id, { row: entry.row });
    else if (entry.kind === 'system') atlas.named() !== entry.id && atlas.system(entry.id);
    else if (entry.kind === 'group') entry.page === here ? atlas.showGroup(entry.id) : atlas.open(entry.page, { group: entry.id });
    else if (entry.page === here) piece && state.selected === part ? atlas.openSheet('part', atlas.partSheet(parts.get(part))) : atlas.select(part);
    else atlas.open(entry.page, { part });
    atlas.soon(entry.name);
  };
  /** The address asks for something that is not here (`word`: part, group, system, lens, in): the model that has it opens, else the strip says so. */
  atlas.astray = async (word, asked) => {
    const { entries } = await load().catch(() => ({ entries: [] }));
    const kind = word === 'group' ? 'group' : word === 'part' ? 'part' : null;
    const idIn = (e, same) => [e.id, e.left, e.right].find((x) => x && same(x));
    const far = ({ page }) => (page === here ? 0 : page === 'body' ? 1 : 2);
    const near = entries.filter((e) => e.kind === kind).sort((a, b) => far(a) - far(b));
    const [entry, found] = [(x) => x === asked, (x) => stem(x) === stem(asked)].flatMap((same) => near.map((e) => [e, idIn(e, same)])).find(([, x]) => x) ?? [];
    atlas.unsay(word);
    if (found && entry.page === here) return kind === 'part' ? atlas.select(found) : atlas.showGroup(found);
    const params = { [kind]: found };
    // Into an organ of the body without leaving the scene; else in place of this page, for the wrong address would only lead on again.
    if (found) return atlas.inside || (home && !atlas.lost) ? atlas.open(entry.page, params) : location.replace(atlas.pageUrl(entry.page, params));
    const text = `The ${kind === 'part' ? 'part' : 'view'} in this link is not here.`;
    const done = () => atlas.strip('failed');
    atlas.strip('failed', [el('span', {}, text), atlas.word('Search', () => {
      done();
      input.focus();
      steps.search.show();
    }), atlas.word('Close', done)]);
    atlas.say(text);
  };

  // ---- a word group: only its parts, with their names, till the rest is asked for again
  let shows = null; // state.only while it is a word group
  /** The side to see it from: an organ from its own first side, a body from behind if the group lies behind the bones at its height, else from the front. */
  const sideOfGroup = (members) => {
    if (!home) return manifest.camera ?? null;
    const bones = [...parts.values()].filter((p) => p.own.includes('skeletal') && p.meshes.length).map((p) => ({ at: centerOf(p), r: p.meshes[0].geometry.boundingSphere.radius }));
    let depth = 0;
    for (const p of members.filter((q) => q.meshes.length)) {
      const at = centerOf(p);
      const beside = bones.filter((b) => Math.abs(b.at.y - at.y) < b.r);
      if (beside.length) depth += at.z - beside.reduce((sum, b) => sum + b.at.z, 0) / beside.length;
    }
    return { azimuth: depth < 0 ? 180 : 0, elevation: manifest.camera?.elevation ?? 0 };
  };
  /** Is the way from the left ones to the right ones longer than one side of them is large, as from hand to hand? Then both in one picture are specks at its edges. */
  const farApart = (members) => {
    const [left, right] = ['left', 'right'].map((side) => members.filter((p) => atlas.sideName(p) === side).flatMap((p) => p.meshes).map((mesh) => {
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      return mesh.geometry.boundingBox.clone().applyMatrix4(mesh.matrixWorld);
    }).reduce((all, box) => all?.union(box) ?? box, null));
    return Boolean(left && right) && left.min.x - right.max.x > left.min.distanceTo(left.max);
  };
  /** `from`: the side to see it from, if it is not the group's own. "left-knee-joint" is that group on one side only. Asked for from the sheet of the joint or space it belongs to, sheet and view stay. */
  atlas.showGroup = async (groupId, from = null) => {
    const { groups } = await load();
    if (!atlas.lost) await atlas.ready;
    const named = (id) => groups.find((g) => g.id === id && (g.page ?? 'body') === here);
    const [, side, rest] = (!named(groupId) && /^(left|right)-(.+)$/.exec(groupId)) || [];
    const found = named(rest ?? groupId);
    if (!found) return atlas.astray('group', groupId);
    if (atlas.lost) {
      const its = atlas.membersOf(found.ids, side);
      atlas.showCard(found, its);
      return atlas.say(found.title);
    }
    if ('figures' in root.dataset) steps.apart.close(); // the body stands there as one figure for each system
    const members = atlas.membersOf(found.ids, side);
    const ids = members.map((p) => p.id);
    const chosen = ids.includes(state.selected) || parts.get(state.selected)?.shows === found.id; // a link to one part of the group
    if (!chosen) while (state.sheet) steps.sheet.close(); // from a part back to the lens it was found in, and out of that too
    const small = members.find((p) => p.comes && atlas.wayOf(p, state.explode)[1] === 1); // it is there only at its own stop
    if (small) atlas.setExplode(atlas.stages().find((s) => s.level === small.birth).to);
    atlas.isolate(ids, { title: lower(found.title), group: groupId });
    follow();
    if (!chosen) atlas.showCard(found, members); // before the camera: the card takes room
    // Of a joint what holds it is framed, not its bones from end to end.
    const joint = [...parts.values()].some((p) => p.kind === 'joint' && p.shows === found.id);
    const held = joint ? members.filter((p) => !p.facts?.some((f) => f.label === 'Meets')).map((p) => p.id) : [];
    const seen = held.length ? held : ids;
    const near = !side && farApart(members) ? seen.filter((id) => atlas.sideName(parts.get(id)) === 'left') : [];
    if (!chosen) atlas.look(near.length ? near : seen, from ?? (small ? null : found.view ?? sideOfGroup(members)));
    atlas.say(`Only ${lower(found.title)}`);
  };
  atlas.address.group = () => state.only?.group ?? null;
  /** The names go along with the group, whichever way it comes or goes. */
  const follow = () => {
    const now = state.only?.group ? state.only : null;
    if (now === shows) return;
    if (now) {
      atlas.nameOnly([...now.ids]);
      now.names = state.named;
    } else {
      if (state.named === shows.names) atlas.nameOnly(null);
      if (state.sheet === 'group') atlas.closeSheet();
    }
    shows = now;
  };
  atlas.on('change', follow);
  atlas.on('ready', () => {
    if (atlas.query.get('sheet') === 'parts' && matchMedia('(hover: hover)').matches) input.focus({ preventScroll: true }); // come here to look something up: type at once; on a phone the keys would cover the list
    if (atlas.query.get('group')) atlas.opening = atlas.showGroup(atlas.query.get('group')).then(() => atlas.query.has('apart') && atlas.closeSheet()); // the pulling apart waits for it, and needs the room of the card
    else load().catch(() => {}); // the picture is there: now the list is no longer in its way
  });

  // ---- the list
  let cells = []; // of each row, what can be chosen in it
  let active = null; // [row, cell] the arrow keys have come to
  let first = null; // the first of what was found: Enter takes it, unless the arrow keys have gone on. Null when nothing fits
  const point = (at) => {
    if (active) cells[active[0]]?.[active[1]]?.setAttribute('aria-selected', 'false');
    active = at;
    first?.toggleAttribute('data-next', !at);
    const cell = at && cells[at[0]][at[1]];
    if (!cell) return input.removeAttribute('aria-activedescendant');
    cell.setAttribute('aria-selected', 'true');
    input.setAttribute('aria-activedescendant', cell.id);
    cell.scrollIntoView({ block: 'nearest' });
  };
  const cell = (entry, side, { says, ...attrs }, ...kids) => {
    const lit = () => entry.kind === 'part' && entry.page === here && atlas.hover(entry.id ?? entry[side ?? sideFor(entry)]);
    return el('button', { type: 'button', role: 'gridcell', tabindex: '-1', 'aria-selected': 'false', onclick: () => choose(entry, side, says), onpointerenter: (e) => e.pointerType !== 'touch' && lit(), onpointerleave: () => atlas.hover(null), ...attrs }, kids);
  };
  const row = (...items) => {
    items.forEach((c, k) => (c.id = `${id}-${cells.length}-${k}`));
    cells.push(items);
    return el('div', { class: 'ex-hit', role: 'row' }, items);
  };
  const nameOf = new Map(); // of each page, what its model is called
  const opens = ({ page }) => page !== here && `in the model of the ${lower(nameOf.get(page) ?? 'body')}`;
  const about = (entry, says) => {
    const word = !says || says.how === 'name' ? null : entry.kind === 'group' || says.how === 'in' ? `“${says.text}”` : says.text; // in quotes: a word that leads here, but no other name for it
    const where = entry.kind === 'model' ? (entry.page === here ? 'About this model' : 'A model to look inside') : entry.kind === 'term' ? entry.text : entry.kind === 'system' ? 'Only this system' : entry.kind === 'group' ? `${entry.ids.length} ${entry.ids.length > 1 ? 'parts' : 'part'}` : opens(entry) ? null : entry.where;
    const line = [entry.kind === 'model' ? null : word, where, entry.kind === 'model' ? null : opens(entry)].filter(Boolean).join(', ');
    return line[0].toUpperCase() + line.slice(1);
  };
  /** The color of a hit, that of the panel it opens; a group goes with most of its parts, as its panel does. */
  const hue = (entry) => {
    const own = entry.ids?.map((id) => data.parts.body.find((p) => stem(p.id ?? p.left) === id)).filter(Boolean) ?? [entry];
    return most((own.length ? own : [entry]).map((p) => hueOf(entry.kind, entry.kind === 'system' ? entry.id : null, ...(p.hue ?? []), entry.page)));
  };
  const hitRow = (entry, says) =>
    row(
      cell(entry, null, { class: 'ex-hit-name', says, 'data-hue': hue(entry) }, el('b', {}, entry.name), el('span', {}, about(entry, says)), entry.kind === 'model' ? icon('into') : null),
      ...(entry.left ? ['left', 'right'].map((side) => cell(entry, side, { says, class: 'ex-hit-side', 'data-hue': hue(entry), 'aria-label': `${side === 'left' ? 'Left' : 'Right'} side, ${lower(entry.name)}` }, side[0].toUpperCase())) : []),
    );
  const block = (title, rows, attrs = {}) => el('div', { role: 'rowgroup', 'aria-label': title, ...attrs }, title ? el('p', { class: 'ex-tile-title', 'aria-hidden': 'true' }, title) : null, rows);
  /** Nothing typed: the models to look inside, then the parts of this one. */
  const everything = () => {
    const models = data.entries.filter((e) => e.kind === 'model' && e.page !== here);
    const inTwos = models.filter((_, i) => i % 2 === 0).map((m, i) => row(...models.slice(2 * i, 2 * i + 2).map((x) => cell(x, null, { class: 'ex-hit-model', 'data-hue': hue(x) }, x.name))));
    return [block('Look inside', inTwos, { class: 'ex-hit-models' }), block('All parts, A to Z', data.entries.filter((e) => e.kind === 'part' && e.page === here).map((e) => hitRow(e)))];
  };
  let failed = false; // the list could not be loaded
  let telling = 0;
  const tell = (text) => {
    clearTimeout(telling);
    telling = setTimeout(() => steps.search.open() && atlas.say(text), 700); // once the typing pauses
  };
  const fill = () => {
    cells = [];
    first = null;
    point(null);
    atlas.hover(null);
    const text = input.value.trim();
    note.replaceChildren();
    if (!data) {
      grid.replaceChildren();
      note.append(failed ? 'The list could not be loaded. Close the search and try again.' : 'Loading the list');
    } else if (!pieces(text).length) grid.replaceChildren(...everything());
    else {
      const { hits: found, close } = find(data.entries, text, here);
      const missing = notDrawn(data.missing, text);
      if (missing) note.append(missing, ...(close && found.length ? [' Close to it:'] : []));
      else if (close) note.append('Nothing called ', el('em', {}, text), found.length ? '. Close to it:' : '. Try a shorter word, or choose from the list.');
      grid.replaceChildren(...(found.length ? [block(null, found.map((h) => hitRow(h.entry, h.says)))] : everything()));
      first = found.length ? cells[0][0] : null;
      first?.toggleAttribute('data-next', true);
      tell([note.textContent, close ? null : `${found.length} found`].filter(Boolean).join(' '));
    }
    note.hidden = !note.hasChildNodes();
    hits.scrollTop = 0;
  };
  const ask = () =>
    load().then(
      async (list) => {
        const sports = (!atlas.lost && (await atlas.sports?.names().catch(() => null))) || []; // on the body: the sports, and the injuries in them
        if (data) return;
        for (const m of list.models) nameOf.set(m.page, m.name);
        const own = home && !atlas.lost ? systems.filter((s) => s.id !== home).map((s) => ({ id: s.id, page: here, kind: 'system', name: s.title ?? s.name, order: s.name, says: [s.title ?? s.name, s.plain].filter(Boolean).map((text, i) => ({ text, how: i ? 'same' : 'name', words: pieces(text), joined: pieces(text).join('') })) })) : [];
        const said = sports.map((s) => ({ ...s, page: here, kind: 'sport', order: s.name, says: [s.name, s.same].flat().filter(Boolean).map((text, i) => ({ text, how: i ? 'same' : 'name', words: pieces(text), joined: pieces(text).join('') })) }));
        data = { ...list, entries: [...list.entries, ...own, ...said] };
        known = new Set(list.parts.body.flatMap((p) => [p.name, ...(p.same ?? [])]).map((t) => t.toLowerCase()));
        if (steps.search.open()) fill();
      },
      () => {
        failed = true;
        if (!steps.search.open()) return;
        fill();
        tell(note.textContent);
      },
    );

  // ---- opening and closing
  /** On a phone the list ends above the keyboard. */
  const fitKeys = () => hits.style.setProperty('--keys', `${Math.max(0, Math.round(root.clientHeight - (visualViewport?.height ?? root.clientHeight) * (visualViewport?.scale ?? 1)))}px`);
  const close = () => {
    hits.hidden = true;
    input.value = '';
    input.setAttribute('aria-expanded', 'false');
    first = null;
    point(null);
    cells = [];
    grid.replaceChildren();
    atlas.hover(null);
    atlas.searching(false);
  };
  steps.search = {
    open: () => !hits.hidden,
    show() {
      if (!hits.hidden) return;
      hits.hidden = false;
      input.setAttribute('aria-expanded', 'true');
      fitKeys();
      failed = false;
      fill();
      ask();
      atlas.searching(true);
    },
    close() {
      input.blur();
      close();
    },
  };
  input.addEventListener('click', steps.search.show);
  input.addEventListener('input', () => (hits.hidden ? steps.search.show() : fill()));
  input.addEventListener('keydown', (e) => {
    if (e.isComposing) return;
    const open = !hits.hidden;
    if (e.key === 'Escape' && open) {
      // The focus stays in the field, so that one can go on from there by keyboard.
      e.preventDefault();
      e.stopPropagation();
      close();
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) return steps.search.show();
      if (!cells.length) return;
      const step = e.key === 'ArrowDown' ? 1 : -1;
      const to = (active ? active[0] : step > 0 ? -1 : cells.length) + step;
      if (to < 0 || to >= cells.length) return point(null); // back in the field
      point([to, Math.min(active?.[1] ?? 0, cells[to].length - 1)]);
    } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && active) {
      e.preventDefault();
      point([active[0], Math.min(Math.max(active[1] + (e.key === 'ArrowRight' ? 1 : -1), 0), cells[active[0]].length - 1)]);
    } else if (e.key === 'Enter' && open) {
      e.preventDefault();
      const pick = active ? cells[active[0]][active[1]] : first;
      if (!pick) return;
      // Whoever chooses by key goes on by key: in the sheet if one opens, and from there back to the top; else at the model.
      slots.more.focus({ preventScroll: true });
      pick.click();
      setTimeout(() => !state.sheet && document.activeElement === slots.more && root.querySelector('canvas')?.focus({ preventScroll: true }), 300); // a card opens a moment later
    }
  });
  globalThis.visualViewport?.addEventListener('resize', fitKeys, { signal });
  addEventListener('keydown', (e) => {
    if (e.key !== '/' || root.inert || state.quiet || e.target.closest?.('input, textarea') || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    input.focus();
    steps.search.show();
  }, { signal });
}
