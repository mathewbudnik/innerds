// More: about the atlas and its sources, all models, names on or off, a link to what is on show, keys and gestures.
import { ABOUT, HOME, LICENCES, NAME, copy, day, el, icon, read } from './atlas.js';

const TERMS = 'Words for position and movement';

export function mountMore(atlas) {
  const { root, slots, steps, manifest, parts, sourceOf, state, home } = atlas;
  const row = (name, detail, onclick, attrs = {}) => el('button', { class: 'ex-row', type: 'button', 'data-option': '', onclick, ...attrs }, el('span', {}, name), el('span', {}, detail));

  // The words of study.json, on the body's page, where their sources stand.
  let words = [];
  const known = home ? read('study.json').then(({ terms = [] }) => (words = terms), () => {}) : null;
  /** The sheet of them; found by the search, it opens at that word. */
  atlas.terms = async (word) => {
    await known;
    if (!words.length) return;
    atlas.openSheet('terms', {
      title: TERMS,
      over: true,
      body: [
        el('div', { class: 'ex-tile' }, words.map((t) => el('div', { class: 'ex-row ex-fact', 'data-word': t.word }, el('span', {}, t.word), el('span', {}, t.text, t.source ? el('sup', {}, t.source) : null)))),
        atlas.sourceTile([...new Set(words.map((t) => t.source))]),
      ],
    });
    const at = [...root.querySelectorAll('[data-word]')].find((r) => r.dataset.word === word);
    at?.scrollIntoView({ block: 'center' });
    at?.setAttribute('data-lit', '');
  };

  const show = () => {
    const names = row('Names on the model', state.names ? 'On' : 'Off', () => {
      atlas.names(!state.names);
      names.setAttribute('aria-checked', String(state.names));
      names.lastChild.textContent = state.names ? 'On' : 'Off';
    }, { role: 'switch', 'aria-checked': String(state.names) });
    const link = row('Copy link to this view', '', async () => {
      const done = await copy(atlas.link());
      link.lastChild.textContent = done ? 'Copied' : 'Copy it from the address bar';
      atlas.say(done ? 'Link copied' : 'The link could not be copied');
    });
    atlas.openSheet('more', {
      title: NAME,
      sub: ['Free. No account. Every fact names its source, and every size measured on the model says so.', el('span', { class: 'ex-also' }, 'The texts were made with AI tools. A second AI reader compared most of the facts with their sources. No anatomist has reviewed the atlas yet. ', el('a', { class: 'ex-link', href: `${ABOUT}#who` }, 'Who makes it'))],
      over: true,
      body: el(
        'div',
        { class: 'ex-tile' },
        el('a', { class: 'ex-row', href: HOME, 'data-option': '' }, el('span', {}, 'Home'), el('span', {}, icon('home'))),
        row('About this model', icon('into'), atlas.about),
        el('a', { class: 'ex-row', href: ABOUT, 'data-option': '' }, el('span', {}, 'About the atlas'), el('span', {}, icon('into'))),
        atlas.lost ? null : names,
        link,
        words.length ? row(TERMS, icon('into'), () => atlas.terms()) : null,
        row('Help: keys and gestures', icon('into'), keys),
        atlas.more.map((extra) => extra()),
      ),
    });
  };

  /** A text in which every address is a link. */
  const linked = (words) => words.split(/(https?:\/\/\S*[^\s.,;:)])/).map((t, i) => (i % 2 ? el('a', { class: 'ex-link', href: t, target: '_blank', rel: 'noopener noreferrer' }, t) : t));

  atlas.about = () => {
    const facts = [
      manifest.scale ? { label: 'Scale', value: manifest.scale } : null,
      manifest.checked ? { label: 'Second reading', value: `Most facts, by an AI reader; last on ${day(manifest.checked)}` } : null,
      { label: 'Parts', value: String([...parts.values()].filter((p) => !p.standsFor && !p.pieceOf && !p.point).length) },
    ].filter(Boolean);
    atlas.openSheet('about', {
      title: manifest.title,
      sub: manifest.kicker,
      over: true,
      body: [
        manifest.blurb ? el('p', { class: 'ex-text' }, manifest.blurb) : null,
        el('div', { class: 'ex-tile' }, facts.map(atlas.factRow)),
        (manifest.notes ?? []).map((n) => el('p', { class: 'ex-note' }, n)),
        manifest.credits?.length ? el('div', { class: 'ex-tile' }, el('p', { class: 'ex-tile-title' }, 'Credits'), manifest.credits.map((c) => el('div', { class: 'ex-source' }, linked(c))),
              el('div', { class: 'ex-source' }, el('a', { class: 'ex-link', href: 'https://creativecommons.org/licenses/by/4.0/', target: '_blank', rel: 'noopener noreferrer' }, 'The license CC BY 4.0 in full')),
              el('div', { class: 'ex-source' }, el('a', { class: 'ex-link', href: LICENCES }, 'All credits and licenses, what has been checked and what is wrong'))) : null,
        atlas.sourceTile([...sourceOf.keys()]),
      ],
    });
  };

  const table = (title, lines) => el('div', { class: 'ex-tile' }, el('p', { class: 'ex-tile-title' }, title), lines.map(([label, value]) => atlas.factRow({ label, value })));
  const keys = () =>
    atlas.openSheet('keys', {
      title: 'Help: keys and gestures',
      over: true,
      body: [
        table('Touch', [['Turn', 'Drag'], ['Zoom', 'Pinch'], ['Move', 'Drag with two fingers'], ['Read about a part', 'Tap it']]),
        table('Mouse', [['Turn', 'Drag'], ['Zoom', 'Scroll'], ['Move', 'Drag with the right button'], ['Read about a part', 'Click it']]),
        table('Keys, once the model has the focus', [['Turn', 'Arrows'], ['Zoom', '+ and −'], ['Hide the part', 'H'], ['Only this part', 'A'], ['Undo', 'U'], ['Reset', '0']]),
        table('Keys, anywhere', [['Search', '/'], ['Undo', 'Ctrl or Cmd Z'], ['Go back', 'Esc']]),
        el('div', { class: 'ex-tile' }, row('Show the first tip again', '', () => {
          atlas.closeSheet();
          atlas.hint(true);
        })),
      ],
    });

  // While one is searching, the same button closes the search.
  const face = (searching) => {
    slots.more.replaceChildren(icon(searching ? 'close' : 'more'));
    slots.more.title = searching ? 'Close the search' : 'More';
    slots.more.setAttribute('aria-label', slots.more.title);
  };
  atlas.searching = (yes) => {
    root.toggleAttribute('data-search', yes);
    face(yes);
    atlas.changed();
  };
  slots.more.addEventListener('click', () => (steps.search.open() ? steps.search.close() : show()));
  face(false);
}
