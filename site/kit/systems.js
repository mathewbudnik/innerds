// The systems of a body, or the layers of an organ: one row for each, its name to see it alone, its eye to add it or take it away.
// On a computer the list is always in sight; on a phone it is a sheet, opened from the bar.
import { el, hueOf, icon, lower } from './atlas.js';

export function mountSystems(atlas) {
  const { root, slots, systems, systemOf, lenses, doors, home, whole, state } = atlas;
  const word = home ? 'Systems' : 'Layers';
  const rows = systems.filter((s) => s.id !== home);
  const button = slots.systems.querySelector('span');
  button.textContent = word;
  if (!rows.length && !lenses.length) return (slots.systems.hidden = slots.panel.hidden = true);

  const choose = (id) => {
    if (!atlas.wide()) atlas.closeSheet();
    atlas.system(id);
  };
  const list = () => [
    el('div', { class: 'ex-sys', 'data-system': whole, 'data-hue': home ? '' : hueOf(atlas.page) }, el('button', { class: 'ex-sys-name', type: 'button', onclick: () => choose(whole) }, systemOf.get(home)?.name ?? atlas.modelName ?? 'All')),
    ...rows.flatMap((s) => [
      el(
        'div',
        { class: 'ex-sys', 'data-system': s.id, 'data-hue': hueOf(home ? s.id : null, atlas.page) },
        el('button', { class: 'ex-sys-name', type: 'button', onclick: () => choose(s.id) }, s.name, s.plain ? el('small', {}, s.plain) : null),
        el('button', { class: 'ex-eye', type: 'button', 'aria-label': `Show ${s.name}`, onclick: () => atlas.toggle(s.id) }),
      ),
      ...[...doors.values()].filter((door) => door.of === s.id).map((door) => el('button', { class: 'ex-sys ex-door', type: 'button', 'data-door': door.id, onclick: (e) => atlas.enter(door.id, { button: e.currentTarget }) }, el('span', {}, door.name), icon('into'))),
    ]),
    ...lenses.map((lens) => el('button', { class: 'ex-sys ex-door', type: 'button', 'data-lens': lens.id, onclick: () => atlas.lens(lens) }, el('span', {}, lens.name), icon('into'))),
  ];

  const tell = () => {
    const name = atlas.named();
    // One part or a word group stands alone: the list waits, and no name in it is what is on show.
    for (const box of root.querySelectorAll('.ex-panel, .ex-sys-grid')) box.toggleAttribute('data-alone', Boolean(state.only));
    const solid = atlas.solidOn();
    const shown = atlas.systems.filter((s) => s.id !== whole && atlas.eye(s.id)).length; // with the skin, which solidOn() leaves out: as many as eyes stand open
    button.textContent = name === whole ? word : (systemOf.get(name ?? (solid.length === 1 ? solid[0] : null))?.name ?? `${shown} ${word.toLowerCase()}`);
    slots.systems.setAttribute('aria-label', button.textContent === word ? word : `${word}: ${button.textContent}`);
    for (const row of root.querySelectorAll('.ex-sys[data-system]')) {
      const id = row.dataset.system;
      row.firstChild.setAttribute('aria-pressed', String(id === name && !state.only && !state.lens));
      if (id === whole) continue;
      const open = atlas.eye(id);
      row.toggleAttribute('data-shut', !open);
      if (row.lastChild.getAttribute('aria-pressed') !== String(open)) {
        row.lastChild.setAttribute('aria-pressed', String(open));
        row.lastChild.replaceChildren(icon(open ? 'eye' : 'eye-off'));
        const { name: short, title } = systemOf.get(id);
        row.lastChild.title = `${open ? 'Hide' : 'Show'} ${title ? `the ${lower(title)}` : lower(short)}`;
      }
    }
    for (const door of root.querySelectorAll('[data-door]')) door.hidden = !state.on.has(doors.get(door.dataset.door).of);
    for (const lens of root.querySelectorAll('.ex-sys[data-lens]')) lens.setAttribute('aria-pressed', String(state.lens?.lens.id === lens.dataset.lens));
  };
  atlas.on('change', tell);

  const help = (word) => el('p', { class: 'ex-note' }, `${word} a name to see it alone. ${word} an eye to add it or take it away.`);
  slots.panel.append(...list(), help(atlas.clicks() ? 'Click' : 'Tap'));
  // In a low window the list goes on below its edge: it fades there as long as more follows.
  const follows = () => slots.panel.toggleAttribute('data-more', slots.panel.scrollTop + slots.panel.clientHeight < slots.panel.scrollHeight - 4);
  slots.panel.addEventListener('scroll', follows, { passive: true });
  new ResizeObserver(follows).observe(slots.panel);
  slots.panel.setAttribute('role', 'group');
  slots.panel.setAttribute('aria-label', word);
  slots.systems.addEventListener('click', () => {
    atlas.openSheet('systems', { title: word, frame: true, body: [el('div', { class: 'ex-sys-grid' }, list()), help('Tap')] });
    tell();
  });
  tell();
}
