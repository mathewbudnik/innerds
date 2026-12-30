// The sheet a quiz is put together on: what it asks about (whole systems, sets, single parts, body regions, in any mix), how it asks and
// how much. What is chosen stands in the address as one word, so a quiz can be sent on as a link:
//   ?quiz=nervous,muscles-thigh,-sartorius~head,neck~name,fact~20~missed     what ~ where ~ how it asks ~ how many ~ which of them
// Anything left out at the end is as at the start: everywhere, find and name, ten, all.
import { HOME, copy, el, icon, lower, read } from './atlas.js';

export const KINDS = ['find', 'name', 'fact'];
const ASK = [['find,name', 'Find and name'], ['find', 'Find only'], ['name', 'Name only'], ['fact', 'Facts only'], ['find,fact', 'Find and facts'], ['name,fact', 'Name and facts'], ['find,name,fact', 'All three']];
const MANY = [[10, '10'], [20, '20'], [40, '40'], [0, 'All']];
const WHICH = [['all', 'All parts'], ['missed', 'Missed'], ['new', 'New']];
const START = { ask: ['find', 'name'], many: 10, which: 'all' };

/** topics: [{ id, title, sets }], regions: [{ id, name }]. A part that stands in two sets is chosen in both or in neither. */
export function mountMaker(atlas, { topics, regions, knows, ready, questionsOf, start, look, due, kinds, note, show }) {
  const slots = topics.flatMap((t) => t.sets.flatMap((s) => s.items.map((item) => ({ topic: t, set: s, item }))));
  const idsOf = (list) => list.map((x) => x.item.id);
  const every = new Set(idsOf(slots));
  const of = new Map([...topics.map((t) => [t.id, idsOf(slots.filter((x) => x.topic === t))]), ...topics.flatMap((t) => t.sets.map((s) => [s.id, s.items.map((i) => i.id)]))]);
  const fresh = () => ({ picked: new Set(), where: new Set(), ask: new Set(START.ask), many: START.many, which: START.which });
  let mix = fresh();
  let offered = ''; // "all" or "start": what is chosen was only offered, or is simply everything, and the next tick takes its place
  // A part of two systems makes only one of them look half ticked: the one it was ticked in, else the first.
  const home = new Map();
  for (const { topic, item } of slots) if (topic.id !== 'start' && !home.has(item.id)) home.set(item.id, topic.id);
  let via = new Map(); // part: the topic it was ticked in
  const inTopic = (id) => via.get(id) ?? home.get(id) ?? 'start';

  // ---------------------------------------------------------------- the word in the address
  const short20 = () => of.get('start');
  const same = (a, b) => String([...a].sort()) === String([...b].sort());
  const whole = (ids) => ids.every((id) => mix.picked.has(id));
  const written = () => {
    if (!mix.picked.size) return '';
    const left = new Set(mix.picked);
    const out = [];
    const not = [];
    if (whole([...every])) return tail('all');
    const take = (word, ids) => (out.push(word), ids.forEach((id) => left.delete(id)));
    for (const t of topics) if (whole(of.get(t.id))) take(t.id, of.get(t.id));
    for (const s of topics.flatMap((t) => t.sets)) {
      const ids = of.get(s.id);
      const here = ids.filter((id) => left.has(id));
      const gone = ids.filter((id) => !mix.picked.has(id));
      if (here.length && gone.length < ids.length / 3) (take(s.id, ids), not.push(...gone.map((id) => `-${id}`)));
    }
    return tail([...out, ...left, ...new Set(not)].join());
  };
  const tail = (what) => {
    const words = [what, [...mix.where].join(), same(mix.ask, START.ask) ? '' : [...mix.ask].join(), mix.many === START.many ? '' : mix.many || 'all', mix.which === START.which ? '' : mix.which];
    while (!words.at(-1)) words.pop();
    return words.join('~');
  };
  /** Take up what an address says. False if nothing in it is known here. */
  const readFrom = (text) => {
    const [what = '', where = '', ask = '', many = '', which = ''] = text.split('~');
    const next = fresh();
    const from = new Map();
    for (const w of what.split(',')) {
      const topic = topics.find((t) => t.id === w || t.sets.some((x) => x.id === w))?.id;
      for (const id of w === 'all' ? every : (of.get(w) ?? (every.has(w) ? [w] : []))) {
        next.picked.add(id);
        if (topic && !from.has(id)) from.set(id, topic);
      }
    }
    for (const w of what.split(',')) if (w[0] === '-') next.picked.delete(w.slice(1));
    if (!next.picked.size) return false;
    next.where = new Set(where.split(',').filter((id) => regions.some((r) => r.id === id)));
    const asks = ask.split(',').filter((k) => kinds.includes(k));
    if (asks.length) next.ask = new Set(asks);
    if (many === 'all') next.many = 0;
    else if (MANY.some(([n]) => n && String(n) === many)) next.many = Number(many);
    if (WHICH.some(([id]) => id === which)) next.which = which;
    mix = next;
    via = from;
    offered = topics.length === 1 ? '' : whole([...every]) ? 'all' : short20() && same(mix.picked, short20()) ? 'start' : '';
    return true;
  };

  // ---------------------------------------------------------------- what is asked
  /** The parts that are chosen, each once, in the first of its sets that has a hand in it. */
  const chosen = () => {
    const seen = new Set();
    // Among its neighbors, not among the first 20, unless those are the quiz.
    const short = of.get('start');
    const from = short && !same(mix.picked, short) ? [...slots].sort((a, b) => (a.set.id === 'start') - (b.set.id === 'start')) : slots;
    return from.filter(({ item }) => mix.picked.has(item.id) && (!mix.where.size || mix.where.has(item.region)) && !seen.has(item.id) && seen.add(item.id));
  };
  const questions = () => questionsOf(chosen(), mix.ask, mix.which);
  const named = () => {
    if (whole([...every])) return topics.length > 1 ? 'Everything' : topics[0].title;
    const full = topics.filter((t) => whole(of.get(t.id)));
    const sets = topics.filter((t) => !full.includes(t)).flatMap((t) => t.sets).filter((s) => whole(of.get(s.id)));
    const names = [...full, ...sets].map((x) => x.title);
    const covered = new Set([...full, ...sets].flatMap((x) => of.get(x.id)));
    return names.length && names.length < 3 && [...mix.picked].every((id) => covered.has(id)) ? names.map((name, i) => (i ? lower(name) : name)).join(' and ') : 'Your quiz';
  };

  // ---------------------------------------------------------------- the sheet
  // One column to tick, as in the custom puzzles of chess.com: everything on top, one's own score at the right, a few menus above, one
  // button below. What a row holds opens under it. Beside the model it shows there what is ticked.
  const itemOf = new Map(slots.map(({ item }) => [item.id, item]));
  const opened = new Set(); // the rows that are open, for the next time
  /** Tell the model what is ticked. */
  const preview = () => show(chosen().map(({ item }) => item), offered === 'all' && !mix.where.size);
  function sheet() {
    const all = [...every];
    let paints = [];
    const paint = () => {
      paints = paints.filter(([node]) => node.isConnected || !node.dataset.shown); // those of a search that is over
      for (const [node, how] of paints) (how(), (node.dataset.shown = ''));
      atlas.changed(); // the address
      preview();
    };
    /** The rows that `make` gives, when the row over them is first opened. */
    const opener = (key, title, make, more) => {
      const inside = el('div', { class: 'ex-tick-in', role: 'group', 'aria-label': title, hidden: true });
      const node = el('button', { class: more ? 'ex-tick ex-tick-more' : 'ex-tick-open', type: 'button', 'aria-expanded': 'false', 'aria-label': more ? null : `What is in ${title}`, onclick: () => turn(inside.hidden, true) }, more, icon('into'));
      const turn = (on, now) => {
        if (on && !inside.childElementCount) inside.append(...make());
        inside.hidden = !on;
        node.setAttribute('aria-expanded', String(on));
        opened[on ? 'add' : 'delete'](key);
        if (now) paint();
      };
      if (opened.has(key)) turn(true);
      return [node, inside];
    };
    /** A row to tick. `under` is the topic it stands in, `make` the rows inside it. */
    const tick = (title, ids, { under = '', sub = '', key, make, score = ids.length > 1 } = {}) => {
      const blank = () => offered && offered !== under; // what was only offered is ticked in one place
      const box = el('input', { type: 'checkbox', onchange: () => {
        if (blank()) (mix.picked.clear(), via.clear());
        const on = blank() || !whole(ids);
        for (const id of ids) {
          if (on && under && under !== 'all' && !mix.picked.has(id)) via.set(id, under);
          if (!on) via.delete(id);
          mix.picked[on ? 'add' : 'delete'](id);
        }
        offered = on && ids === all && topics.length > 1 ? 'all' : '';
        paint();
      } });
      const says = score ? el('i') : null;
      const [open, inside] = make ? opener(key, title, make) : [];
      const row = el('div', { class: 'ex-tick' }, el('label', {}, box, el('span', {}, title, sub ? el('small', {}, sub) : null), says), open ?? el('span', { class: 'ex-tick-open' }));
      paints.push([row, () => {
        const full = !blank() && whole(ids);
        box.checked = full;
        box.indeterminate = !full && !blank() && ids.length > 1 && ids.some((id) => mix.picked.has(id) && inTopic(id) === under);
        if (says) says.textContent = `${ids.filter((id) => knows(itemOf.get(id))).length} of ${ids.length}`;
      }]);
      return [row, inside].filter(Boolean);
    };
    const partsOf = (s, under) => s.items.flatMap((i) => tick(i.name, [i.id], { under }));
    const topicRow = (t) => {
      const ids = of.get(t.id);
      const make = () => (t.sets.length === 1 ? partsOf(t.sets[0], t.id) : t.sets.flatMap((s) => tick(s.title, of.get(s.id), { under: t.id, key: s.id, make: () => partsOf(s, t.id) })));
      return tick(t.title, ids, { under: t.id, key: t.id, make });
    };

    const menu = (title, list, get, set) => {
      const node = el('select', { onchange: () => (set(node.value), paint()) }, list.map(([value, text]) => el('option', { value }, text)));
      paints.push([node, () => (node.value = get())]);
      return el('label', { class: 'ex-menu' }, el('span', {}, title), node);
    };
    const ways = ASK.filter(([k]) => k.split(',').every((x) => kinds.includes(x)));
    const menus = el('div', { class: 'ex-menus' },
      menu('Ask me to', ways, () => KINDS.filter((k) => mix.ask.has(k)).join(), (v) => (mix.ask = new Set(v.split(',')))),
      menu('Questions', MANY.map(([n, text]) => [String(n), text]), () => String(mix.many), (v) => (mix.many = Number(v))),
      menu('Include', WHICH, () => mix.which, (v) => (mix.which = v)));

    const byEnter = (e) => e.key === 'Enter' && e.target.type === 'checkbox' && go.click(); // as in any form: no need to go through the whole list
    const list = el('div', { onkeydown: byEnter });
    const clearWord = (e) => {
      if (e.key !== 'Escape' || !field.value) return;
      e.stopPropagation(); // the word first, then the sheet
      e.preventDefault();
      field.value = '';
      field.dispatchEvent(new Event('input'));
      field.focus();
    };
    const found = el('div', { hidden: true, onkeydown: (e) => (byEnter(e), clearWord(e)) });
    const field = el('input', { type: 'search', placeholder: 'Find a part', 'aria-label': 'Find a part for the quiz', autocomplete: 'off', onkeydown: clearWord, oninput: () => {
      const words = field.value.toLowerCase().split(/\s+/).filter(Boolean);
      const seen = new Set();
      const hits = !words.length ? [] : slots.filter(({ topic, item }) => (topic.id !== 'start' || !home.has(item.id)) && !seen.has(item.id) && seen.add(item.id) && words.every((w) => ` ${[item.name, ...(item.pair[0].also ?? [])].join(' ').toLowerCase()}`.includes(` ${w}`)));
      found.hidden = !words.length;
      list.hidden = Boolean(words.length);
      found.replaceChildren(...(hits.length ? hits.slice(0, 40).flatMap(({ set, item }) => tick(item.name, [item.id], { sub: set.title })) : words.length ? [el('p', { class: 'ex-note' }, 'No such part in the quiz.')] : []));
      paint();
    } });

    if (topics.length > 1) list.append(...tick('Everything', all, { under: 'all' }));
    list.append(...topics.flatMap(topicRow));
    if (regions.length) {
      const says = el('i');
      const [open, inside] = opener('where', 'Body region', () => [null, ...regions].map((r) => {
        const box = el('input', { type: 'checkbox', onchange: () => {
          if (!r) mix.where.clear();
          else if (!mix.where.delete(r.id)) mix.where.add(r.id);
          paint();
        } });
        const row = el('div', { class: 'ex-tick' }, el('label', {}, box, el('span', {}, r?.name ?? 'Whole body')));
        paints.push([row, () => (box.checked = r ? mix.where.has(r.id) : !mix.where.size)]);
        return row;
      }), [el('span', {}, 'Body region'), says]);
      paints.push([open, () => (says.textContent = mix.where.size > 1 ? `${mix.where.size} regions` : regions.find((r) => mix.where.has(r.id))?.name ?? 'Whole body')]);
      list.append(open, inside);
    }
    const others = atlas.manifest.id === 'body' ? 'Brain, heart and other organs' : 'Body and other organs';
    read('subjects.json').then(({ subjects }) => {
      const short = (t) => t.replace(/^The (human )?/, '').replace(/^./, (c) => c.toUpperCase());
      const [open, inside] = opener('organs', others, () => subjects.filter((s) => s.id !== atlas.manifest.id).map((s) => el('a', { class: 'ex-tick', href: new URL(`${s.id}/?quiz`, HOME).href }, el('span', {}, short(s.title)), icon('into'))), el('span', {}, others));
      list.append(open, inside);
    }).catch(() => {}); // then there is no way to them from here

    const go = ready('', () => start(named(), questions(), mix.many || Infinity), true);
    const first = ready('Look first', () => {
      const asked = new Set(questions().map((q) => q.item));
      look(named(), chosen().filter(({ item }) => asked.has(item)));
    });
    first.className = 'ex-word';
    const link = el('button', { class: 'ex-word', type: 'button', onclick: async () => {
      link.textContent = (await copy(new URL(`?quiz=${written()}`, location.href).href)) ? 'Copied' : 'Not copied';
      setTimeout(() => (link.textContent = 'Copy link'), 1500);
    } }, 'Copy link');
    const says = el('p', { class: 'ex-quiz-says', role: 'status' });
    paints.push([says, () => {
      const picked = chosen();
      const asked = questions();
      const n = asked.length;
      const items = new Set(asked.map((q) => q.item)).size;
      const place = mix.where.size > 1 ? ` in ${mix.where.size} regions` : mix.where.size ? ` in ${regions.find((r) => mix.where.has(r.id)).name.toLowerCase()}` : '';
      const left = { missed: 'that you missed', new: 'that you have not been asked yet' }[mix.which] ?? 'can be asked this way';
      const ask = mix.many ? Math.min(mix.many, n) : n;
      go.textContent = ask ? `Start ${ask} ${ask > 1 ? 'questions' : 'question'}` : mix.picked.size ? 'Nothing to ask here' : 'Tick what to ask about';
      go.disabled = !ask;
      first.disabled = !n;
      link.disabled = !mix.picked.size;
      says.textContent = !picked.length ? (mix.picked.size ? 'None of these parts are in that region.' : 'Nothing is ticked yet.') : !n ? questionsOf(picked, mix.ask, 'all').length && { missed: 'You have not missed any of these.', new: 'You have been asked all of these.' }[mix.which] || 'There are no such questions about these parts.' : items < picked.length ? `${items} of ${picked.length} ticked parts${place} ${left}.` : `${items} ${items > 1 ? 'parts' : 'part'} ticked${place}.`;
    }]);

    atlas.openSheet('quiz', {
      title: 'Quiz',
      over: !atlas.wide(),
      body: [
        due(),
        menus,
        el('label', { class: 'ex-tick-find' }, icon('search'), field),
        el('p', { class: 'ex-tick-head', 'aria-hidden': 'true' }, el('span', {}, 'Parts'), el('span', {}, 'You know')),
        found,
        list,
        el('p', { class: 'ex-note' }, note()),
      ],
      foot: el('div', { class: 'ex-quiz-foot' }, says, go, el('div', { class: 'ex-quiz-also' }, first, link)),
    });
    paint();
  }

  return {
    // for tools/check_quizmake.mjs
    every, picked: () => mix.picked, set: (change) => Object.assign(mix, change),
    sheet, preview, written, readFrom, chosen, questions, named,
    /** Choose one topic afresh, and leave how it asks as it was. */
    topic: (ids) => {
      const known = ids.filter((id) => of.has(id));
      mix.picked = new Set(known.length ? known.flatMap((id) => of.get(id)) : short20() ?? every);
      via = new Map(known.flatMap((t) => of.get(t).map((id) => [id, topics.find((x) => x.id === t || x.sets.some((y) => y.id === t)).id])));
      if (!known.length) for (const id of mix.picked) via.set(id, short20() ? 'start' : home.get(id));
      mix.where.clear();
      offered = known.length || topics.length === 1 ? '' : short20() ? 'start' : 'all';
    },
    factsOnly: () => same(mix.ask, ['fact']),
    many: () => mix.many || Infinity,
  };
}
