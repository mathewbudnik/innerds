// The sheet of a chosen part: its name, what one can do with it, the core facts of its kind in a fixed order, and under "More facts" the
// rest, the sources and two copy buttons. And the points of the chosen part, joints, landmarks and spaces, as small dots on the model.
import { Raycaster } from 'three';
import { ABOUT, NAME, STATUS, copy, day, el, lower, read, stem } from './atlas.js';

/** The core rows of each kind of part, in order. Of the labels in one row the first that the part has is taken; all others go under "More facts". */
const CORE = {
  muscle: [['Origin', 'Starts at'], ['Insertion', 'Ends at', 'Attaches'], ['Action', 'Moves'], ['Nerve']],
  bone: [['Meets'], ['Type']], // and the points that lie on it
  joint: [['Type'], ['Bones', 'Meets'], ['Moves', 'Movement'], ['Held by']],
  space: [['Borders'], ['Holds']],
  ligament: [['Joins', 'Runs between'], ['Limits', 'Holds against'], ['Often hurt by']],
  nerve: [['Comes from'], ['Moves'], ['Feels'], ['If hurt', 'If injured']],
  artery: [['Comes from', 'Starts at'], ['Branches', 'Ends as'], ['Supplies', 'Feeds'], ['Pulse']],
  vein: [['Drains', 'Takes in'], ['Ends in', 'Ends as', 'Becomes', 'Ends at']],
};
/** On a muscle the word of the exam stands first and the plain one under it. */
const EXAM = { 'Starts at': ['Origin', 'starts at'], 'Ends at': ['Insertion', 'ends at'], Attaches: ['Insertion', 'ends at'], Moves: ['Action', 'moves'], Nerve: ['Nerve', 'supply'], Origin: ['Origin', 'starts at'], Insertion: ['Insertion', 'ends at'], Action: ['Action', 'moves'] };
/** Other labels that say more in two words: what is told, and when it was measured. */
const TWO = { 'Wall after death': ['Wall thickness', 'after death'], 'Ring after death': ['Ring', 'after death'], 'Size after death': ['Size', 'after death'], 'Width after death': ['Width', 'after death'] };
/** What the word beside the name means, told at a tap. */
const MEANS = {
  Survives: 'This stands today as it is shown.',
  Reconstruction: 'The shape was rebuilt from published evidence.',
  Schematic: 'The shape is simplified.',
  Approximate: 'The size or the place does not come from a measured drawing.',
  'Partly modeled': 'A piece of this shape was added or redrawn by us. The note says which.',
  'False color': 'The color only tells the parts apart.',
};
/** "Iliofemoral, pubofemoral and ischiofemoral ligaments": names that share their last words. */
const SHARED = /((?:[\w-]+, )*[\w-]+) and [\w-]+((?: [\w-]+)?) (ligament|nerve|arterie|vein|muscle)s\b/gi;
const ONE = { arterie: 'artery' };
const FEW = 3; // an organ, or a part with fewer than two core rows, shows its first facts up to this many
/** Before the name of a part these words mean another one: the deep femoral artery is not the femoral artery. */
const OTHER = /\b(deep|superficial|anterior|posterior|lateral|medial|common|internal|external|superior|inferior|middle|greater|lesser|accessory|recurrent|transverse) $/i;
const FINGER = 22; // px: a dot is as easy to hit as this
const BEHIND = 0.04; // a point is out of sight when its own part covers it by more than this share of the part's size

/** What kind of part this is, by its own word, its name, its facts and its system; null for an organ. */
const kindOf = (p) => {
  if (p.kind) return p.kind;
  const has = (...labels) => labels.filter((l) => p.facts?.some((f) => f.label === l)).length;
  if (/ligament|menisc|articular disc|interosseous membrane/i.test(p.name)) return 'ligament';
  if (/\bnerves?\b|plexus/i.test(p.name) || has('Feels')) return 'nerve';
  if (/\barter(y|ies)\b|\baorta\b|\btrunks?\b/i.test(p.name)) return 'artery';
  if (/\bveins?\b|\bvena\b|\bvenous\b/i.test(p.name)) return 'vein';
  if (p.own.includes('muscular') || has('Starts at', 'Ends at', 'Attaches', 'Moves', 'Nerve') > 1) return 'muscle';
  return p.own.includes('skeletal') || has('Meets') ? 'bone' : null;
};

export function mountPart(atlas) {
  const { root, state, parts, lenses, manifest, reduced, home } = atlas;
  const sheet = root.querySelector('.ex-sheet');

  // ---------------------------------------------------------------- names in a text that are parts of their own
  /** Every name, in small letters, to the parts that go by it: one, or a left and a right one. */
  const byName = new Map();
  for (const p of atlas.listed([...parts.values()])) {
    if (p.standsFor || p.ghost) continue;
    for (const name of new Set([atlas.plain(p), ...(p.also ?? [])].map((t) => t.toLowerCase()))) byName.set(name, [...(byName.get(name) ?? []), p]);
  }
  const pattern = (words) => {
    const quoted = [...words].sort((a, b) => b.length - a.length).map((name) => name.replace(/[^\w\s]/g, '\\$&'));
    return quoted.length ? new RegExp(`(?<![\\w-])(?:(left|right) )?(${quoted.join('|')})s?(?![\\w-]| (?:nerve|plate|shaped|ligament)\\b)`, 'gi') : null;
  };
  const names = pattern(byName.keys());
  /** "Radial collateral ligament" of the elbow: at a joint its own ligaments need no more than that. */
  const byShort = new Map();
  for (const [name, list] of byName) {
    const short = /^(.+ ligament) of the /.exec(name)?.[1];
    if (short && !byName.has(short)) byShort.set(short, [...(byShort.get(short) ?? []), ...list]);
  }
  const atJoint = pattern([...byName.keys(), ...byShort.keys()]);
  /** Words that only the search knows for a nerve, such as the name of one of its branches: in the row Nerve of a muscle they lead to that nerve. */
  const byWord = new Map();
  let nerves = names;
  if (home) read('study.json').then(({ words }) => {
    for (const p of atlas.listed([...parts.values()]).filter((q) => kindOf(q) === 'nerve')) {
      const { same = [], in: inside = [] } = words.body?.[p.id] ?? words.body?.[stem(p.id)] ?? {};
      for (const word of new Set([...same, ...inside, ...(p.find ?? [])].map((t) => t.toLowerCase()))) if (/nerve|branch|division|plexus/.test(word) && !byName.has(word)) byWord.set(word, [...(byWord.get(word) ?? []), p]);
    }
    for (const [word, list] of byWord) if (new Set(list.map((p) => stem(p.id))).size > 1) byWord.delete(word); // of two nerves: neither
    nerves = pattern([...byName.keys(), ...byWord.keys()]);
  }, () => {});
  /** A link to another part. */
  const wayTo = (p, text) =>
    el(
      'a',
      {
        class: 'ex-name',
        href: atlas.pageUrl(manifest.id, { part: p.id }),
        onclick: (e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey) return; // in a tab of its own
          e.preventDefault();
          atlas.leap(() => atlas.select(p.id));
          sheet.focus({ preventScroll: true });
        },
        onpointerenter: (e) => e.pointerType !== 'touch' && atlas.hover(p.id),
        onpointerleave: () => atlas.hover(null),
      },
      el('span', {}, text),
    );
  atlas.wayTo = wayTo;
  /** A link to a muscle group. */
  const wayToGroup = (card, text) =>
    el('a', { class: 'ex-name', href: atlas.pageUrl(manifest.id, { group: card.id }), onclick: (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      atlas.leap(() => {
        atlas.select(null);
        return atlas.showGroup(card.id);
      });
    } }, el('span', {}, text));
  /** The link in the sheet of a joint or a space: only what makes it up, on its side; the sheet stays. The same again: the rest. */
  const onlyThese = (p) => {
    const ligament = [...parts.values()].some((q) => p.about?.has(q.id) && /ligament/i.test(q.name));
    const text = p.kind === 'space' ? 'Show only its borders and contents' : ligament ? 'Show only its bones and ligaments' : 'Show only its bones';
    const group = [atlas.sideName(p), p.shows].filter(Boolean).join('-');
    return el('a', { class: 'ex-name', href: atlas.pageUrl(manifest.id, { part: p.id, group }), 'data-only': group, 'data-text': text, onclick: (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      if (state.only?.group === group) atlas.alone(null);
      else atlas.showGroup(group);
    } }, el('span', {}, text));
  };
  /** The first names of a list that shares its last words, each with the place it stands at: only the last one stands there in full. */
  const shared = (text, joint) => [
    ...[...text.matchAll(/([\w-]+) artery and (vein)\b/gi)].flatMap((m) => (byName.has(`${m[1]} vein`.toLowerCase()) ? [Object.assign(['vein', undefined, `${m[1]} vein`], { index: m.index + m[0].length - 4 })] : [])),
    ...[...text.matchAll(SHARED)].flatMap((m) => {
      let at = m.index;
      return m[1].split(', ').flatMap((name) => {
        const index = at;
        at += name.length + 2;
        const kind = ONE[m[3].toLowerCase()] ?? m[3];
        const whole = [`${name}${m[2]} ${kind}`, `${name} ${kind}`].map((t) => t.toLowerCase()).find((t) => byName.has(t) || (joint && byShort.has(t)));
        return whole ? [Object.assign([name, undefined, whole], { index })] : [];
      });
    }),
  ];
  /** A text of the part `from` with links to the parts it names: on the same side, or for a part in the middle to the one that is there to be seen. */
  const linked = (text, from, known = from.kind === 'joint' ? atJoint : names) => {
    const out = [];
    const done = new Set([...from.kin, ...atlas.listed(from.kin)]);
    let at = 0;
    const found = known ? [...shared(text, from.kind === 'joint'), ...text.matchAll(known)].sort((a, b) => a.index - b.index || b[0].length - a[0].length) : [];
    for (const m of found) {
      if (m.index < at) continue;
      const pair = byName.get(m[2].toLowerCase()) ?? (from.kind === 'joint' ? byShort.get(m[2].toLowerCase()) : null) ?? byWord.get(m[2].toLowerCase());
      const side = m[1]?.toLowerCase() ?? atlas.sideName(from) ?? atlas.sideName(parts.get(from.on) ?? from);
      // Only in a body are left and right the same thing twice; in a heart "the ventricle" may be either, so it stays plain text.
      const p = pair.find((q) => atlas.sideName(q) === side) ?? (m[1] ? null : (pair.find((q) => !atlas.sideName(q)) ?? (side || !atlas.home ? null : (pair.find(atlas.solid) ?? pair[0]))));
      if (!p || (kindOf(from) === 'ligament' && p.own.includes('muscular'))) continue; // the deltoid of the ankle is a ligament
      if (from.kind === 'joint' && from.shows && kindOf(p) === 'ligament' && !from.about?.has(p.id)) continue; // that of another joint
      if (done.has(p) || pair.some((q) => from.kin.includes(q)) || OTHER.test(text.slice(0, m.index))) continue;
      done.add(p);
      out.push(text.slice(at, m.index), wayTo(p, m[0]));
      at = m.index + m[0].length;
    }
    return [...out, text.slice(at)];
  };

  // ---------------------------------------------------------------- the card of a muscle group, from "cards" in the manifest
  const cards = manifest.cards ?? [];
  const NOBODY = { id: '', name: '', kin: [], own: [] }; // a card speaks for both sides
  const cardsOf = (p) => cards.filter((c) => c.ids.includes(stem(p.id)));
  /** Open the card of the word group with this id; false if it has none. */
  atlas.showCard = (id, members) => {
    const card = cards.find((c) => c.id === id);
    if (!card) return false;
    const its = [...new Map(atlas.listed(members).map((p) => [stem(p.id), p])).values()]; // of a pair one is enough
    atlas.openSheet('group', {
      title: card.title,
      sub: card.kind ?? `Muscle group, ${its.length} ${its.length === 1 ? 'muscle' : 'muscles'} on each side`,
      body: [
        el('div', { class: 'ex-tile' }, card.facts.map((f) => row([f.label], linked(f.value, NOBODY, f.label === 'Nerve' ? nerves : names), f.source))),
        el('div', { class: 'ex-tile' }, el('p', { class: 'ex-tile-title' }, card.kind ? 'Parts' : 'Muscles'), its.map((p) => atlas.pickRow(atlas.plain(p), '', () => atlas.leap(() => atlas.select(p.id)), p.id))),
        atlas.sourceTile([...new Set(card.facts.map((f) => f.source))]),
        el('div', { class: 'ex-acts' }, copyButton('Copy link', atlas.link)),
      ],
    });
    return true;
  };

  // ---------------------------------------------------------------- the sheet
  const row = ([word, plain], value, source) => el('div', { class: 'ex-row ex-fact' }, el('span', {}, word, plain ? el('small', {}, plain) : null), el('span', {}, value, source ? el('sup', {}, source) : null));
  const pointsOn = (p) => [...parts.values()].filter((q) => q.point && p.kin.some((r) => r.id === q.on));
  const brief = (p) => p.short ?? atlas.plain(p); // beside its bone a point needs no "of the femur"
  const pointRow = (word, points) => (points.length ? row([word], points.map((q, i) => [i ? ', ' : '', wayTo(q, i ? lower(brief(q)) : brief(q))])) : null);

  const copyButton = (name, text) => {
    const button = el('button', {
      class: 'ex-act',
      type: 'button',
      onclick: async () => {
        const done = await copy(text());
        button.textContent = done ? 'Copied' : 'Could not copy';
        atlas.say(button.textContent);
        setTimeout(() => (button.textContent = name), 2000);
      },
    }, name);
    return button;
  };
  const citation = (p) =>
    [p.name, NAME, manifest.checked && `Facts of this page last compared with their sources ${day(manifest.checked)}`, atlas.pageUrl(manifest.id, { part: p.id }), `Opened ${day(new Date())}`]
      .filter(Boolean)
      .map((t) => `${t}.`)
      .join(' ');

  /** What the sheet of this part holds; the frame opens it when the part is chosen. */
  atlas.partSheet = (p) => {
    const facts = p.facts ?? [];
    const kind = kindOf(p);
    const core = (CORE[kind] ?? []).flatMap((labels) => {
      const label = labels.find((l) => facts.some((f) => f.label === l));
      return facts.filter((f) => f.label === label);
    });
    if (core.length < 2) core.push(...facts.filter((f) => !core.includes(f)).slice(0, FEW - core.length));
    const rest = facts.filter((f) => !core.includes(f));
    const factRow = (f) => row((kind === 'muscle' && EXAM[f.label]) || TWO[f.label] || [f.label], linked(f.value, p, kind === 'muscle' && f.label === 'Nerve' ? nerves : undefined), f.source);
    const points = pointsOn(p);
    const groups = cardsOf(p);
    const groupRow = groups.length ? row(['Group'], groups.map((c, i) => [i ? ', ' : '', wayToGroup(c, i ? lower(c.title) : c.title)])) : null;
    const rows = [...core.map(factRow), groupRow, p.shows ? row(['Parts'], onlyThese(p)) : null, pointRow('Joints', points.filter((q) => q.kind === 'joint')), pointRow('Landmarks', points.filter((q) => q.kind === 'landmark')), pointRow('Spaces', points.filter((q) => q.kind === 'space'))].filter(Boolean);
    const reach = lenses.map((lens) => ({ lens, options: lens.options.filter((o) => p.kin.some((q) => o.parts?.includes(q.id))) })).filter((r) => r.options.length);
    // An organ says first what it is, and a muscle without a row for it what it does; all others tell that under "More facts".
    const text = (words) => (words ? el('p', { class: 'ex-text' }, words) : null);
    const silent = kind === 'muscle' && !core.some((f) => EXAM[f.label]?.[0] === 'Action');
    const first = !rows.length || silent ? p.summary : kind ? null : p.summary?.match(/^.*?[.!?](?=\s|$)/)?.[0];
    const cited = [...new Set([...facts.map((f) => f.source), ...(p.sources ?? [])].filter(Boolean))];

    const more = el(
      'div',
      { class: 'ex-rest', hidden: true },
      text(p.summary?.slice(first?.length ?? 0).trim()),
      rest.length ? el('div', { class: 'ex-tile' }, rest.map(factRow)) : null,
      reach.map(({ lens, options }) => el('div', { class: 'ex-tile' }, el('p', { class: 'ex-tile-title' }, lens.reachTitle ?? lens.name), options.map((o) => atlas.pickRow(o.name, o.detail, () => atlas.lens(lens, o), o.id)))),
      p.note && !p.wrong ? el('p', { class: 'ex-note' }, p.note) : null,
      atlas.sourceTile(cited),
      el('div', { class: 'ex-acts' }, copyButton('Copy link', atlas.link), copyButton('Copy citation', () => citation(p))),
      el('p', { class: 'ex-note' }, el('a', { class: 'ex-link', href: `${ABOUT}?${new URLSearchParams({ page: manifest.id, part: p.id, name: p.name })}#report` }, 'Report an error')),
    );
    const unfold = el('button', {
      class: 'ex-unfold',
      type: 'button',
      'aria-expanded': 'false',
      onclick: () => {
        const from = sheet.offsetHeight;
        more.hidden = !more.hidden;
        fit();
        unfold.textContent = more.hidden ? 'More facts' : 'Fewer facts';
        unfold.setAttribute('aria-expanded', String(!more.hidden));
        if (!reduced) sheet.animate({ height: [`${from}px`, `${sheet.offsetHeight}px`], maxHeight: ['none', 'none'] }, { duration: 320, easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)' });
      },
    }, 'More facts');

    /** Folded, the sheet ends between two rows, never in the middle of a fact; the rest is there by scrolling, or under "More facts". */
    const fit = () => {
      sheet.style.maxHeight = '';
      if (!more.hidden) return;
      const body = more.parentNode;
      body.scrollTop = 0;
      const { bottom } = body.getBoundingClientRect();
      const cut = [...body.querySelectorAll('.ex-core > .ex-fact')].find((r, i) => i && r.getBoundingClientRect().bottom > bottom + 1);
      if (cut) sheet.style.maxHeight = `${Math.min(root.clientHeight - 48, Math.round(sheet.offsetHeight - (bottom - cut.getBoundingClientRect().top)))}px`; // the first fact in full, as far as the window goes
    };

    const host = parts.get(p.on);
    const status = STATUS[p.status];
    const means = status ? el('span', { class: 'ex-also', role: 'status', hidden: true }, MEANS[status]) : null;
    return {
      title: [p.name, status ? el('button', { class: 'ex-chip', type: 'button', 'aria-expanded': 'false', onclick: (e) => {
        means.hidden = !means.hidden;
        e.currentTarget.setAttribute('aria-expanded', String(!means.hidden));
      } }, status) : null],
      sub: [
        p.point && host ? [{ joint: 'Joint at the ', space: 'Space at the ' }[p.kind] ?? 'Landmark on the ', wayTo(host, atlas.midway(host))] : [atlas.whereOf(p), p.kicker].filter(Boolean).join(' · '),
        p.also?.length ? el('span', { class: 'ex-also' }, `Also called ${p.also.join(', ')}`) : null,
        means,
      ],
      body: [
        p.objects.length
          ? el(
              'div',
              { class: 'ex-acts' },
              el('button', { class: 'ex-act ex-alone', type: 'button', 'aria-pressed': 'false', onclick: () => atlas.alone(p.id) }, 'Alone'),
              el('button', { class: 'ex-act', type: 'button', onclick: () => atlas.hide(p.id) }, 'Hide'),
              p.open && !atlas.inside ? el('button', { class: 'ex-act ex-go', type: 'button', onclick: (e) => atlas.enter(p.id, { button: e.currentTarget }) }, 'Look inside') : null,
            )
          : null,
        text(first),
        p.wrong ? el('p', { class: 'ex-note' }, p.note) : null, // a shape known to be off says so at once
        rows.length ? el('div', { class: 'ex-tile ex-core' }, rows) : null,
        more,
      ],
      foot: unfold,
      fit,
    };
  };

  // ---------------------------------------------------------------- the points of the chosen part, on the model
  const layer = el('div', { class: 'ex-points', 'aria-hidden': 'true' }); // the sheet names them too, as links
  root.querySelector('.ex-labels').after(layer);
  const ray = new Raycaster();
  let host = null; // the part whose points are there
  let dots = []; // { p, node, name, w, h, full: the width of its name when chosen, at: [x, y] or null, far, box: of the name or null }

  const show = () => {
    const chosen = parts.get(state.selected);
    const now = state.quiet ? null : (parts.get(chosen?.point ? chosen.on : null) ?? chosen ?? null);
    if (now !== host) {
      host = now;
      dots = (host ? pointsOn(host) : []).filter((p) => p.spot).map((p) => {
        const name = el('span', {}, brief(p));
        return { p, name, node: el('div', { class: 'ex-point' }, name), at: null, box: null };
      });
      layer.replaceChildren(...dots.map((d) => d.node));
      for (const d of dots) {
        d.name.textContent = atlas.plain(d.p);
        d.full = d.name.offsetWidth;
        d.name.textContent = brief(d.p);
        [d.w, d.h] = [d.name.offsetWidth, d.name.offsetHeight];
      }
    }
    dots.sort((a, b) => (b.p === chosen) - (a.p === chosen)); // the chosen one has its dot and name from the frame; here it only keeps its place clear
    place();
  };
  /** Behind its own part a point is out of sight. A joint and a space lie between parts, so they always show. */
  const covered = ({ spot, kind }, world) => {
    if (kind !== 'landmark') return false;
    const { camera } = atlas.three;
    spot.mesh.geometry.boundingSphere ?? spot.mesh.geometry.computeBoundingSphere();
    ray.set(camera.position, world.clone().sub(camera.position).normalize());
    const hit = ray.intersectObjects(host.kin.flatMap((q) => q.meshes), false)[0];
    return Boolean(hit) && hit.distance < world.distanceTo(camera.position) - BEHIND * spot.mesh.geometry.boundingSphere.radius;
  };
  const place = () => {
    if (!dots.length || !atlas.three.camera) return;
    for (const d of dots) {
      const world = d.p.spot.mesh.localToWorld(d.p.spot.local.clone());
      const [x, y, z] = atlas.onScreen(world);
      d.at = z < 1 && (d.p.id === state.selected || !covered(d.p, world)) ? [x, y] : null;
      d.far = z;
    }
    // On a bone in the middle of the body, a pair seen from the side lies one behind the other: the far one gives way.
    for (const d of dots) {
      const twin = d.at && d.p.id !== state.selected && dots.find((o) => o !== d && o.at && stem(o.p.id) === stem(d.p.id));
      if (twin && twin.far < d.far && Math.hypot(twin.at[0] - d.at[0], twin.at[1] - d.at[1]) < 20) d.at = null;
    }
    const side = atlas.sideName(parts.get(state.selected) ?? {});
    const taken = dots.filter((d) => d.at).map(({ at: [x, y] }) => [x - 5, y - 5, 10, 10]); // no name goes over a dot
    for (const d of dots) {
      const chosen = d.p.id === state.selected;
      const [x, y] = d.at ?? [];
      // Its name goes above it, or below, or nowhere if both places are taken.
      const w = chosen ? d.full : d.w;
      const left = Math.max(4, Math.min(x - w / 2, root.clientWidth - w - 4)); // not over the edge of the screen
      const other = side && ![side, undefined, null].includes(atlas.sideName(d.p)); // with a left one chosen, the right ones are dots only
      const spots = d.at && (chosen || (state.names && !other)) ? [[left, y - d.h - 6], [left, y + 8]] : [];
      const where = spots.findIndex(([l, t]) => chosen || !taken.some((o) => l < o[0] + o[2] && o[0] < l + w && t < o[1] + o[3] && o[1] < t + d.h));
      d.box = where < 0 ? null : [...spots[where], w, d.h];
      if (d.box) taken.push(d.box);
      d.node.toggleAttribute('data-off', !d.at || chosen);
      d.node.dataset.name = ['above', 'below'][where] ?? 'none';
      if (!d.at) continue;
      d.node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
      d.name.style.left = `${(left - x + 4).toFixed(1)}px`; // from the corner of the dot
    }
  };
  atlas.on('frame', place);

  /** The point whose dot or name a tap there would choose. The frame asks this before it looks for a shape. */
  atlas.pointAt = (x, y) => {
    let best = null;
    let reach = FINGER;
    for (const { p, at, box } of dots) {
      if (!at || p.id === state.selected) continue;
      const d = box && x >= box[0] && x <= box[0] + box[2] && y >= box[1] && y <= box[1] + box[3] ? 0 : Math.hypot(at[0] - x, at[1] - y);
      if (d < reach) [best, reach] = [p.id, d];
    }
    return best;
  };
  const light = (id) => {
    for (const d of dots) d.node.toggleAttribute('data-lit', d.p.id === id);
  };
  root.querySelector('.ex-stage').addEventListener('pointermove', (e) => e.pointerType !== 'touch' && light(e.buttons ? null : atlas.pointAt(e.clientX, e.clientY)));

  atlas.on('change', () => {
    show();
    const only = root.querySelector('[data-only]');
    if (only) only.firstChild.textContent = state.only?.group === only.dataset.only ? 'Show the rest' : only.dataset.text;
    root.querySelector('.ex-alone')?.setAttribute('aria-pressed', String(Boolean(state.only?.part) && state.only.ids.has(state.selected)));
  });
}
