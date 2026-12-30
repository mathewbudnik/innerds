// The systems of a body, or the layers of an organ: one row for each, its name to see it alone, its eye to add it or take it away.
// On a computer the list is always in sight; on a phone it is a sheet, opened from the bar.
import { el, icon } from './atlas.js';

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
    el('div', { class: 'ex-sys', 'data-system': whole }, el('button', { class: 'ex-sys-name', type: 'button', onclick: () => choose(whole) }, systemOf.get(home)?.name ?? 'All')),
    ...rows.flatMap((s) => [
      el(
        'div',
        { class: 'ex-sys', 'data-system': s.id },
        el('button', { class: 'ex-sys-name', type: 'button', onclick: () => choose(s.id) }, s.name),
        el('button', { class: 'ex-eye', type: 'button', 'aria-label': `Show ${s.name}`, onclick: () => atlas.toggle(s.id) }),
      ),
      ...[...doors.values()].filter((door) => door.of === s.id).map((door) => el('button', { class: 'ex-sys ex-door', type: 'button', 'data-door': door.id, onclick: (e) => atlas.enter(door.id, { button: e.currentTarget }) }, el('span', {}, door.name), icon('into'))),
    ]),
    ...lenses.map((lens) => el('button', { class: 'ex-sys ex-door', type: 'button', 'data-lens': lens.id, onclick: () => atlas.lens(lens) }, el('span', {}, lens.name), icon('into'))),
  ];

  const tell = () => {
    const name = atlas.named();
    const solid = atlas.solidOn();
    button.textContent = name === whole ? word : (systemOf.get(name ?? (solid.length === 1 ? solid[0] : null))?.name ?? `${solid.length} ${word.toLowerCase()}`);
    slots.systems.setAttribute('aria-label', button.textContent === word ? word : `${word}: ${button.textContent}`);
    for (const row of root.querySelectorAll('.ex-sys[data-system]')) {
      const id = row.dataset.system;
      row.firstChild.setAttribute('aria-pressed', String(id === name));
      if (id === whole) continue;
      const open = atlas.eye(id);
      row.toggleAttribute('data-shut', !open);
      if (row.lastChild.getAttribute('aria-pressed') !== String(open)) {
        row.lastChild.setAttribute('aria-pressed', String(open));
        row.lastChild.replaceChildren(icon(open ? 'eye' : 'eye-off'));
      }
    }
    for (const door of root.querySelectorAll('[data-door]')) door.hidden = !state.on.has(doors.get(door.dataset.door).of);
    for (const lens of root.querySelectorAll('.ex-sys[data-lens]')) lens.setAttribute('aria-pressed', String(state.lens?.lens.id === lens.dataset.lens));
  };
  atlas.on('change', tell);

  slots.panel.append(...list());
  slots.panel.setAttribute('role', 'group');
  slots.panel.setAttribute('aria-label', word);
  slots.systems.addEventListener('click', () => {
    atlas.openSheet('systems', { title: word, over: true, body: [el('div', { class: 'ex-sys-grid' }, list()), el('p', { class: 'ex-note' }, 'Tap a name to see it alone. Tap an eye to add it or take it away.')] });
    tell();
  });
  tell();
}
